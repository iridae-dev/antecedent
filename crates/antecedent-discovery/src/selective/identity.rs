//! Canonical identities of the inputs a discovery stage depends on.
//!
//! Every digest is a length-delimited [`CanonicalWriter`] stream under a versioned domain
//! tag. Floats enter as bit patterns. Nothing is derived from `Debug` or from any text
//! formatting of a value. Stable caller labels and object addresses do not prove unchanged
//! content, so the data identity is the content of the columns the search reads.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CanonicalWriter, ScalarType, ValueType, VariableId, to_hex};
use antecedent_data::{
    OwnedColumnarStorage, SamplingRegularity, TableView, TabularData, TimeSeriesData,
};

use crate::error::DiscoveryError;

/// Version word written into every selective-discovery identity.
///
/// The version is unchanged since identities were introduced: later inputs (split exclusions,
/// mask and weights in a split receipt, background knowledge in a result) enter an identity
/// only when present, so an identity derived without them is the one derived before they existed.
pub const SELECTIVE_IDENTITY_VERSION: u64 = 1;

const COLUMN_TAG: &str = "antecedent.selective_discovery.column.v1";
const DATA_TAG: &str = "antecedent.selective_discovery.data.v1";

/// One 32-byte BLAKE3 identity.
pub type Digest = [u8; 32];

/// Digest of one column's values as bit patterns, in row order.
#[must_use]
pub fn column_digest(values: &[f64]) -> Digest {
    let bytes = values.iter().copied().map(f64::to_le_bytes).collect::<Vec<_>>().into_flattened();
    CanonicalWriter::digest_bytes(COLUMN_TAG, &bytes)
}

/// Lowercase hex of a digest.
#[must_use]
pub fn digest_hex(digest: &Digest) -> String {
    to_hex(digest)
}

/// Parse 64 lowercase hex characters.
#[must_use]
pub fn digest_from_hex(text: &str) -> Option<Digest> {
    antecedent_core::digest_from_lower_hex(text)
}

fn scalar_tag(scalar: ScalarType) -> u64 {
    match scalar {
        ScalarType::Float64 => 0,
        ScalarType::Float32 => 1,
        ScalarType::Int64 => 2,
        ScalarType::Int32 => 3,
    }
}

/// `(tag, width, element)` of a value type, for identity streams.
fn value_type_words(value_type: &ValueType) -> (u64, u64, u64) {
    match value_type {
        ValueType::Continuous => (0, 0, 0),
        ValueType::Count => (1, 0, 0),
        ValueType::Binary => (2, 0, 0),
        ValueType::Categorical => (3, 0, 0),
        ValueType::Ordinal => (4, 0, 0),
        ValueType::Unspecified => (5, 0, 0),
        ValueType::Vector { width, element } => (6, u64::from(width.get()), scalar_tag(*element)),
    }
}

/// What a stage depends on in the data: row count, the searched columns' content and types,
/// the analysis mask and weights, and (temporal) the sampling index.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DataIdentity {
    /// Rows (static) or time points (temporal).
    pub rows: u64,
    /// Searched variables in search order with the content digest of each column.
    pub columns: Vec<(VariableId, Digest)>,
    /// Digest of everything above plus types, names, mask, weights and sampling index.
    pub digest: Digest,
}

impl DataIdentity {
    /// Variables whose content differs from `other`, ascending; empty when the digests of
    /// every shared column agree. A variable present in only one side is reported too.
    #[must_use]
    pub fn changed_variables(&self, other: &Self) -> Vec<VariableId> {
        let mut changed = Vec::new();
        for (variable, digest) in &self.columns {
            match other.columns.iter().find(|(v, _)| v == variable) {
                Some((_, theirs)) if theirs == digest => {}
                _ => changed.push(*variable),
            }
        }
        for (variable, _) in &other.columns {
            if !self.columns.iter().any(|(v, _)| v == variable) {
                changed.push(*variable);
            }
        }
        changed.sort_unstable();
        changed.dedup();
        changed
    }
}

fn identity_of<T: TableView>(
    view: &T,
    storage: &OwnedColumnarStorage,
    variables: &[VariableId],
    sampling: Option<(u64, u64, u64)>,
) -> Result<DataIdentity, DiscoveryError> {
    let schema = view.schema();
    let rows = view.row_count();
    let mut columns = Vec::with_capacity(variables.len());
    let mut described = Vec::with_capacity(variables.len());
    for &variable in variables {
        let spec = schema
            .variables()
            .get(variable.raw() as usize)
            .filter(|spec| spec.id == variable)
            .ok_or_else(|| DiscoveryError::data_msg("variable is not in the data schema"))?;
        let values = view.float64_values(variable).map_err(DiscoveryError::from)?;
        if values.len() != rows {
            return Err(DiscoveryError::data_msg("column length differs from the row count"));
        }
        let digest = column_digest(&values);
        described.push((variable, spec.name.clone(), value_type_words(&spec.value_type), digest));
        columns.push((variable, digest));
    }
    let mut writer = CanonicalWriter::new(DATA_TAG);
    writer.word(SELECTIVE_IDENTITY_VERSION).word(rows as u64);
    writer.ordered_items(&described, |w, (variable, name, (tag, width, element), digest)| {
        w.word(u64::from(variable.raw()))
            .text(name)
            .word(*tag)
            .word(*width)
            .word(*element)
            .bytes(digest);
    });
    match storage.analysis_mask() {
        Some(mask) => {
            let bits: Vec<u8> = (0..mask.len()).map(|i| u8::from(mask.is_valid(i))).collect();
            writer.word(1).bytes(&bits);
        }
        None => {
            writer.word(0);
        }
    }
    match storage.weights() {
        Some(weights) => {
            writer.word(1).word(weights.len() as u64);
            writer.bytes(&column_digest(weights));
        }
        None => {
            writer.word(0);
        }
    }
    match sampling {
        Some((kind, interval, length)) => {
            writer.word(1).word(kind).word(interval).word(length);
        }
        None => {
            writer.word(0);
        }
    }
    Ok(DataIdentity { rows: rows as u64, columns, digest: writer.finish() })
}

/// Identity of a static table over `variables` (search order).
///
/// # Errors
///
/// A variable that is not in the schema or a column that is not numeric.
pub fn static_data_identity(
    data: &TabularData,
    variables: &[VariableId],
) -> Result<DataIdentity, DiscoveryError> {
    identity_of(data, data.storage(), variables, None)
}

/// Identity of a time series over `variables` (search order), including the sampling index.
///
/// # Errors
///
/// A variable that is not in the schema or a column that is not numeric.
pub fn temporal_data_identity(
    data: &TimeSeriesData,
    variables: &[VariableId],
) -> Result<DataIdentity, DiscoveryError> {
    let index = data.time_index();
    let (kind, interval) = match index.regularity {
        SamplingRegularity::Regular { interval_ns } => (1, interval_ns),
        SamplingRegularity::Irregular => (2, 0),
    };
    identity_of(data, data.storage(), variables, Some((kind, interval, index.length as u64)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fa7_static_identity_binds_columns_rows_mask_and_weights() {
        use antecedent_data::{OwnedColumnarStorage, ValidityBitmap};
        use std::sync::Arc;
        let table = |x: &[f64], y: &[f64], keep: u8, weights: Vec<f64>| {
            let plain = TabularData::from_f64_columns([("x", x), ("y", y)]).unwrap();
            let storage = plain.storage();
            let mask = ValidityBitmap::from_bytes(vec![keep], 2).unwrap();
            TabularData::new(
                OwnedColumnarStorage::try_new(
                    storage.schema().clone(),
                    storage.columns().to_vec(),
                    Some(mask),
                    Some(Arc::from(weights)),
                )
                .unwrap(),
            )
        };
        let variants = [
            table(&[1.0, 2.0], &[3.0, 4.0], 1, vec![0.25, 0.75]),
            table(&[2.0, 1.0], &[4.0, 3.0], 2, vec![0.75, 0.25]),
            table(&[2.0, 1.0], &[3.0, 4.0], 1, vec![0.25, 0.75]),
            table(&[1.0, 2.0], &[3.0, 4.0], 2, vec![0.25, 0.75]),
            table(&[1.0, 2.0], &[3.0, 4.0], 1, vec![0.75, 0.25]),
        ];
        let variables = [VariableId::from_raw(0), VariableId::from_raw(1)];
        for (i, a) in variants.iter().enumerate() {
            for (j, b) in variants.iter().enumerate() {
                assert_eq!(
                    static_data_identity(a, &variables).unwrap().digest
                        == static_data_identity(b, &variables).unwrap().digest,
                    i == j
                );
            }
        }
        assert_ne!(
            static_data_identity(&variants[0], &variables).unwrap().digest,
            static_data_identity(&variants[0], &[variables[1], variables[0]]).unwrap().digest
        );
    }

    #[test]
    fn search_identity_separates_ordered_inputs_from_changed_column_content() {
        let ids = [0, 1, 2].map(VariableId::from_raw);
        let mut selections = vec![vec![]];
        for _ in 0..3 {
            let previous = std::mem::take(&mut selections);
            selections.push(vec![]);
            for prefix in previous {
                for variable in ids {
                    let mut next = prefix.clone();
                    next.push(variable);
                    selections.push(next);
                }
            }
        }
        let x = [0.0_f64, 1.0];
        let y = [2.0_f64, 3.0];
        let z = [4.0_f64, 5.0];
        let mut observed = Vec::new();
        // Keep the scientific inputs, before encoding, as the equality oracle.
        for (names, data) in [
            (["x", "y", "z"], [x, y, z]),
            (["y", "x", "z"], [x, y, z]),
            (["x", "y", "z"], [y, x, z]),
            (["y", "x", "z"], [y, x, z]),
            (["x", "y", "z"], [x, x, z]),
            (["x", "y", "z"], [[-0.0, 1.0], y, z]),
            (["x", "y", "z"], [x, y, [5.0, 4.0]]),
        ] {
            let columns = std::array::from_fn::<_, 3, _>(|i| (names[i], data[i].as_slice()));
            let table = TabularData::from_f64_columns(columns).unwrap();
            let [fast, slow] =
                [1, 2].map(|step| TimeSeriesData::from_f64_columns(columns, step).unwrap());
            let irregular = TimeSeriesData::try_new(
                table.storage().clone(),
                antecedent_data::TimeIndex { regularity: SamplingRegularity::Irregular, length: 2 },
            )
            .unwrap();
            let series = [fast, slow, irregular];
            let missing = [ids[1], VariableId::from_raw(3)];
            assert!(static_data_identity(&table, &missing).is_err());
            for ts in &series {
                assert!(temporal_data_identity(ts, &missing).is_err());
            }
            for selection in &selections {
                let key: Vec<_> = selection
                    .iter()
                    .map(|&id| {
                        let i = id.raw() as usize;
                        (id, names[i], data[i].map(f64::to_bits))
                    })
                    .collect();
                let plain = static_data_identity(&table, selection).unwrap();
                assert_eq!(plain.columns.iter().map(|c| c.0).collect::<Vec<_>>(), *selection);
                observed.push((key.clone(), None, plain));
                for (i, ts) in series.iter().enumerate() {
                    observed.push((
                        key.clone(),
                        Some(i),
                        temporal_data_identity(ts, selection).unwrap(),
                    ));
                }
            }
        }
        for (i, (left, sampling, a)) in observed.iter().enumerate() {
            for (right, other_sampling, b) in &observed[..=i] {
                assert_eq!(
                    a.digest == b.digest,
                    left == right && sampling == other_sampling,
                    "search identity mismatch: {left:?} at {sampling:?} versus {right:?} at {other_sampling:?}"
                );
                // Membership or bitwise content changes affect the per-variable
                // report. Names, search order, repetitions and sampling do not.
                let changed: Vec<_> = ids
                    .iter()
                    .copied()
                    .filter(|id| {
                        let first = left.iter().find(|row| row.0 == *id).map(|row| row.2);
                        let second = right.iter().find(|row| row.0 == *id).map(|row| row.2);
                        first != second
                    })
                    .collect();
                assert_eq!(a.changed_variables(b), changed);
                assert_eq!(b.changed_variables(a), changed);
            }
        }
    }

    #[test]
    fn column_digest_is_bit_exact_and_order_sensitive() {
        let a = column_digest(&[1.0, 2.0, 3.0]);
        assert_eq!(a, column_digest(&[1.0, 2.0, 3.0]));
        assert_ne!(a, column_digest(&[3.0, 2.0, 1.0]));
        assert_ne!(column_digest(&[0.0]), column_digest(&[-0.0]));
        assert_ne!(column_digest(&[1.0]), column_digest(&[1.0, 1.0]));
    }

    #[test]
    fn hex_round_trips_and_refuses_uppercase_or_short_text() {
        let digest = column_digest(&[0.5]);
        let text = digest_hex(&digest);
        assert_eq!(digest_from_hex(&text), Some(digest));
        assert_eq!(digest_from_hex(&text.to_ascii_uppercase()), None);
        assert_eq!(digest_from_hex("abc"), None);
    }
}
