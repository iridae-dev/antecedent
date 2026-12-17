//! Observation and data-snapshot identity wire forms.
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    CausalSchema, Deserialize, DistributionFactorLawsWire, IDENTITY_FORMAT, IdentityDomain,
    IoError, PayloadDigestWire, SchemaWire, SemanticDigest, Serialize, digest_wire, schema_to_wire,
};

/// Observation-contract payload (schema only; not row contents).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ObservationIdentityWire {
    /// Identity format.
    pub format: u16,
    /// Schema.
    pub schema: SchemaWire,
    /// Observation tags with their variable arguments, sorted and deduplicated.
    pub observation: Vec<String>,
}

/// Observation-contract payload for digest and durable rehash.
///
/// Tags are a set: they are sorted and deduplicated. Each tag carries its
/// variable arguments (for example `independent_given:0,2`), so assumptions
/// that differ only in their conditioning set are distinct.
#[must_use]
pub fn observation_identity_wire(
    schema: &CausalSchema,
    observation: impl IntoIterator<Item = impl Into<String>>,
) -> ObservationIdentityWire {
    let observation: Vec<String> =
        antecedent_core::canonical_order::set(observation.into_iter().map(Into::into).collect());
    ObservationIdentityWire { format: IDENTITY_FORMAT, schema: schema_to_wire(schema), observation }
}

impl ObservationIdentityWire {
    /// Whether the tags are in the form [`observation_identity_wire`] builds: strictly
    /// ascending, so sorted and without a repeated tag.
    #[must_use]
    pub fn is_canonical(&self) -> bool {
        antecedent_core::canonical_order::is_set(&self.observation)
    }
}

/// Ordered storage partition in a data snapshot.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct DataPartitionIdentityWire {
    /// Digest from `OwnedColumnarStorage::content_digest` (storage encoding v1).
    pub content: [u8; 32],
    /// Row count for this partition.
    pub row_count: u64,
    /// Panel unit label; absent for tabular/series/environment partitions.
    pub unit_id: Option<u32>,
    /// Sampling regularity for this partition, when temporal.
    pub regularity: Option<String>,
}

/// Fixed interference network and realized assignment bound with the data.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct InterferenceSnapshotWire {
    /// Unit table content partition.
    pub units: DataPartitionIdentityWire,
    /// Edges `(from, to, weight bits)` in `(from, to)` order.
    pub edges: PayloadDigestWire,
    /// Realized binary assignment in unit-row order.
    pub assignment: PayloadDigestWire,
}

/// Participant labels bound to the rows of a data snapshot: the row count, a digest of the
/// distinct labels in first-seen order, and a digest of every row's label code. Labels that
/// differ in text or in row assignment give another digest.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ParticipantBindingWire {
    /// Rows labelled.
    pub rows: u64,
    /// Digest (hex) of the distinct labels in first-seen order.
    pub labels: String,
    /// Digest (hex) of the per-row label codes.
    pub codes: String,
}

impl ParticipantBindingWire {
    /// The binding a table's declared unit key states.
    #[must_use]
    pub fn from_unit_key(key: &antecedent_data::UnitKey) -> Self {
        Self {
            rows: u64::try_from(key.rows()).unwrap_or(u64::MAX),
            labels: key.labels_digest().to_owned(),
            codes: key.codes_digest().to_owned(),
        }
    }

    /// Whether `key` is the unit assignment this binding declares.
    #[must_use]
    pub fn names(&self, key: &antecedent_data::UnitKey) -> bool {
        *self == Self::from_unit_key(key)
    }
}

/// A declared missing-data policy that differs from the route's default, with the covariates
/// of its observation model. Identifies how the analysed rows were chosen or weighted.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct MissingPolicyWire {
    /// Policy name (`error`, `complete_case`, `inverse_probability`, `balanced_panel`,
    /// `available_case`).
    pub policy: String,
    /// Names of the observation-model covariates (inverse probability) or of the auxiliary
    /// variables of the imputation model (multiple imputation), in declared order.
    pub covariates: Vec<String>,
    /// The imputation specification of a multiple-imputation policy. Absent for every other
    /// policy, so their digests are unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub imputation: Option<ImputationSpecWire>,
}

#[allow(clippy::trivially_copy_pass_by_ref, reason = "serde skip predicates take a reference")]
const fn imputation_replicates_unset(replicates: &u32) -> bool {
    *replicates == 0
}

/// The declared inputs of a multiple-imputation analysis: each enters the data-snapshot
/// identity, so two analyses that differ in any of them are different claims.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ImputationSpecWire {
    /// Imputation model (`chained_equations`, `joint_normal`).
    pub model: String,
    /// Number of completed tables.
    pub imputations: u32,
    /// Sweeps per completed table.
    pub iterations: u32,
    /// Seed of the keyed random streams.
    pub seed: u64,
    /// Declared missingness mechanism (`missing_at_random`).
    pub assumption: String,
    /// Sampling unit the parameter draws resample (`row`, `group`).
    pub unit: String,
    /// Bootstrap replicates run inside each completed table by an estimator with no analytic
    /// variance. Absent when zero, so earlier digests are unchanged.
    #[serde(default, skip_serializing_if = "imputation_replicates_unset")]
    pub bootstrap_replicates: u32,
    /// Digest (hex) of the model and design assumptions the imputation rests on: the model,
    /// tables, sweeps, seed, missingness assumption, resampling unit, declared sampling design,
    /// the neighbouring steps of a series and every variable's kind and imputed-cell count.
    /// Absent on older artifacts, and when the data cannot be imputed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assumptions_digest: Option<String>,
    /// Explicit model-column domains; absent for legacy inferred domains.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub domains: Vec<(String, String)>,
}

/// Data-snapshot payload binding contents and ordered unit/environment partitions.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DataSnapshotIdentityWire {
    /// Identity format.
    pub format: u16,
    /// Observation digest.
    pub observation: [u8; 32],
    /// `tabular`, `series`, or `panel`.
    pub modality: String,
    /// Sampling regularity label, when temporal.
    pub regularity: Option<String>,
    /// Row or time-step count.
    pub row_count: u64,
    /// Unit count for panels; `None` for tabular/series.
    pub unit_count: Option<u64>,
    /// Ordered partitions, including content, masks, weights, and temporal metadata.
    pub partitions: Vec<DataPartitionIdentityWire>,
    /// Interference network and assignment, when the study carries one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interference: Option<InterferenceSnapshotWire>,
    /// Portable finite-discrete provider tables for checked distribution or scalar
    /// functional replay. Bound to this data snapshot and absent on older artifacts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distribution_factor_laws: Option<DistributionFactorLawsWire>,
    /// Portable outcome-regression moments for the checked linear-Gaussian
    /// natural direct effect. Older artifacts omit them and remain readable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nested_counterfactual_fit: Option<NestedCounterfactualFitWire>,
    /// Portable moments for replaying checked static linear adjustment when its
    /// fit and uncertainty contract is inside the supported replay subset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_fit_moments: Option<LinearFitMomentsWire>,
    /// Portable cross-product moments for replaying the point estimate of a checked
    /// instrumental-variable or front-door linear fit. Absent on older artifacts and on
    /// routes that do not replay from moments, whose digests are unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cross_product_moments: Option<CrossProductMomentsWire>,
    /// Native data preparation provenance, absent for ordinary inputs and older artifacts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preparation: Option<PreparationLineageWire>,
    /// Participant labels bound to the rows, when the study declares them. Absent on older
    /// artifacts and on studies without participants, whose digests are unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub participants: Option<ParticipantBindingWire>,
    /// Missing-data policy, when the study declares one that differs from its route's default.
    /// Absent on older artifacts and on studies that keep the default, whose digests are
    /// unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<MissingPolicyWire>,
    /// Declared sampling design (`snake_case` name), when the study declares one. Absent on
    /// older artifacts and on studies that declare none, whose digests are unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling_design: Option<String>,
}

/// Source snapshot and native preparation identity retained by a prepared data table.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PreparationLineageWire {
    /// Original declared source snapshot.
    pub source_snapshot: String,
    /// Native preparation content identity.
    pub preparation_identity: String,
    /// Authority of the lineage declaration; current intake is caller-attested.
    pub authority: String,
    /// Caller-attested preparation declaration, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declaration: Option<String>,
}

/// Sufficient statistics for replaying a checked homoskedastic OLS fit.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LinearFitMomentsWire {
    /// Wire format.
    pub format: u16,
    /// Number of complete-case rows.
    pub complete_case_rows: u64,
    /// Number of ordered design columns.
    pub columns: u32,
    /// Row-major `X'X`.
    pub gram: Vec<f64>,
    /// `X'Y` in design order.
    pub outcome_cross: Vec<f64>,
    /// `Y'Y`.
    pub outcome_square: f64,
}

/// Column marker of the constant column in [`CrossProductMomentsWire::columns`].
pub const CROSS_PRODUCT_INTERCEPT: u32 = u32::MAX;

/// Cross-product moments `V'V` of the complete-case columns a checked IV or front-door fit
/// reads, the outcome last.
///
/// Every column is a variable id, or [`CROSS_PRODUCT_INTERCEPT`] for the constant. IV carries
/// `[1, adjustment..., instrument..., treatment, outcome]`; front-door carries
/// `[1, treatment, mediators..., outcome]`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CrossProductMomentsWire {
    /// Wire format.
    pub format: u16,
    /// Number of complete-case rows.
    pub complete_case_rows: u64,
    /// Column identities, in order; the last column is the outcome.
    pub columns: Vec<u32>,
    /// Row-major `V'V`, `columns.len()` squared entries.
    pub gram: Vec<f64>,
}

/// Sufficient statistics for the ordered design `[intercept, treatment, mediator]`.
/// These are bound to the data snapshot, rather than the causal program.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct NestedCounterfactualFitWire {
    /// Wire format.
    pub format: u16,
    /// Number of complete rows used by the outcome regression.
    pub complete_case_rows: u64,
    /// Row-major `X'X` for the three design columns.
    pub gram: [f64; 9],
    /// `X'Y` in design order.
    pub outcome_cross: [f64; 3],
}

/// Digest a data snapshot identity.
///
/// # Errors
///
/// CBOR encode failure.
pub fn data_snapshot_digest(wire: &DataSnapshotIdentityWire) -> Result<SemanticDigest, IoError> {
    if let Some(prep) = &wire.preparation
        && (prep.authority != "caller_attested"
            || prep.source_snapshot.trim().is_empty()
            || prep.source_snapshot.len() > 1024
            || prep.preparation_identity.len() != 64
            || !prep
                .preparation_identity
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            || prep.declaration.as_ref().is_some_and(|s| s.len() > 65_536))
    {
        return Err(IoError::ManifestMismatch { message: "invalid preparation lineage" });
    }
    digest_wire(IdentityDomain::DataSnapshot, wire)
}

/// Digest subject-major longitudinal observations for a preparation binding.
/// # Errors
/// Invalid dimensions, nonfinite probabilities or serialization failure.
pub fn longitudinal_history_digest(
    periods: usize,
    subject_ids: &[String],
    actions: &[bool],
    probabilities: &[f64],
) -> Result<String, IoError> {
    if periods == 0
        || subject_ids.is_empty()
        || actions.len() != probabilities.len()
        || subject_ids.len().checked_mul(periods) != Some(actions.len())
        || probabilities.iter().any(|p| !p.is_finite())
    {
        return Err(IoError::Convert("invalid longitudinal history dimensions".into()));
    }
    stream_json_digest(&LongitudinalHistoryDigest {
        actions,
        periods,
        probabilities,
        subject_ids,
        version: 1,
    })
}

// Field order is the existing JSON object's canonical key order. Serializing borrowed
// slices avoids allocating a Value for every cell or a second full JSON buffer.
#[derive(Serialize)]
struct LongitudinalHistoryDigest<'a> {
    actions: &'a [bool],
    periods: usize,
    probabilities: &'a [f64],
    subject_ids: &'a [String],
    version: u8,
}

#[derive(Serialize)]
struct LongitudinalObservationDigest<'a> {
    censoring_probabilities: &'a [f64],
    kind: &'static str,
    observation_history: Option<&'a [bool]>,
    outcome_observed: &'a [bool],
    periods: usize,
    subject_ids: &'a [String],
    version: u8,
}

fn stream_json_digest(body: &impl Serialize) -> Result<String, IoError> {
    use std::io::Write;
    let mut hasher = blake3::Hasher::new();
    {
        let mut writer = std::io::BufWriter::new(&mut hasher);
        serde_json::to_writer(&mut writer, body).map_err(|e| IoError::Convert(e.to_string()))?;
        writer.flush().map_err(|e| IoError::Convert(e.to_string()))?;
    }
    Ok(hasher.finalize().to_hex().to_string())
}

/// Digest the observation process of subject-major longitudinal histories: the
/// declared probability of remaining observed at each decision, whether each
/// subject's terminal outcome was observed and, when given, whether the subject
/// was still observed at each decision.
/// # Errors
/// Invalid dimensions, nonfinite probabilities or serialization failure.
pub fn longitudinal_observation_digest(
    periods: usize,
    subject_ids: &[String],
    censoring_probabilities: &[f64],
    outcome_observed: &[bool],
    observation_history: Option<&[bool]>,
) -> Result<String, IoError> {
    let cells = subject_ids.len().checked_mul(periods);
    if periods == 0
        || subject_ids.is_empty()
        || cells != Some(censoring_probabilities.len())
        || outcome_observed.len() != subject_ids.len()
        || observation_history.is_some_and(|history| Some(history.len()) != cells)
        || censoring_probabilities.iter().any(|p| !p.is_finite())
    {
        return Err(IoError::Convert("invalid longitudinal observation dimensions".into()));
    }
    stream_json_digest(&LongitudinalObservationDigest {
        censoring_probabilities,
        kind: "observation",
        observation_history,
        outcome_observed,
        periods,
        subject_ids,
        version: 1,
    })
}

/// Whether the declared observation process of a longitudinal query equals the one
/// bound by a temporal-panel preparation. An empty `observation_history` is absent.
#[doc(hidden)]
#[must_use]
pub fn temporal_observation_binding_matches(
    binding: &serde_json::Value,
    periods: usize,
    subject_ids: &[String],
    censoring_probabilities: &[f64],
    outcome_observed: &[bool],
    observation_history: &[bool],
) -> bool {
    let Some(bound) = binding["observation_digest"].as_str() else {
        return outcome_observed.iter().all(|value| *value)
            && censoring_probabilities.iter().all(|value| value.to_bits() == 1.0_f64.to_bits())
            && observation_history.iter().all(|value| *value);
    };
    let Ok(digest) = longitudinal_observation_digest(
        periods,
        subject_ids,
        censoring_probabilities,
        outcome_observed,
        None,
    ) else {
        return false;
    };
    let history_ok = observation_history.is_empty()
        || longitudinal_observation_digest(
            periods,
            subject_ids,
            censoring_probabilities,
            outcome_observed,
            Some(observation_history),
        )
        .is_ok_and(|digest| {
            binding["observation_history_digest"].as_str() == Some(digest.as_str())
        });
    digest == bound && history_ok
}

/// Whether a survival query reads exactly the columns of a prepared survival
/// projection, with follow-up inside the declared cutoff and no delayed entry.
#[doc(hidden)]
#[must_use]
pub fn temporal_survival_binding_matches(
    declaration: &serde_json::Value,
    duration: &str,
    event: &str,
    treatment: &str,
    tau: f64,
    delayed_entry: bool,
) -> bool {
    let binding = &declaration["survival"];
    !delayed_entry
        && binding["duration_column"].as_str() == Some(duration)
        && binding["event_column"].as_str() == Some(event)
        && binding["treatment_column"].as_str() == Some(treatment)
        && binding["max_follow_up"].as_f64().is_some_and(|limit| tau <= limit)
}

/// Whether a sequential contrast reads exactly the columns of a prepared
/// two-decision projection: baseline covariates observed before the first
/// decision and intermediate covariates observed between the decisions.
#[doc(hidden)]
#[must_use]
pub fn temporal_sequential_binding_matches(
    declaration: &serde_json::Value,
    outcome: &str,
    first_treatment: &str,
    second_treatment: &str,
    baseline: &[&str],
    intermediate: &[&str],
) -> bool {
    let binding = &declaration["sequential"];
    let names = |key: &str| -> Vec<&str> {
        binding[key]
            .as_array()
            .map(|values| values.iter().filter_map(serde_json::Value::as_str).collect())
            .unwrap_or_default()
    };
    let (declared_baseline, declared_intermediate) = (names("baseline"), names("intermediate"));
    declaration["outcome"].as_str() == Some(outcome)
        && binding["first_column"].as_str() == Some(first_treatment)
        && binding["second_column"].as_str() == Some(second_treatment)
        && baseline.iter().all(|name| declared_baseline.contains(name))
        && intermediate.iter().all(|name| declared_intermediate.contains(name))
}

#[cfg(test)]
mod longitudinal_digest_tests {
    use super::*;

    #[test]
    fn streamed_panel_digests_match_existing_wire_bytes() {
        let ids = [String::from("a\n\""), String::from("β")];
        let probabilities = [-0.0, 0.125, f64::MIN_POSITIVE, f64::from_bits(1)];
        let actions = [true, false, false, true];
        let observed = [true, false];
        let legacy = |value| antecedent_core::blake3_hex(&serde_json::to_vec(&value).unwrap());
        let history = serde_json::json!({
            "version": 1, "periods": 2, "subject_ids": ids,
            "actions": actions, "probabilities": probabilities,
        });
        assert_eq!(
            longitudinal_history_digest(2, &ids, &actions, &probabilities).unwrap(),
            legacy(history)
        );
        for observation_history in [None, Some(actions.as_slice())] {
            let observation = serde_json::json!({
                "version": 1, "kind": "observation", "periods": 2, "subject_ids": ids,
                "censoring_probabilities": probabilities, "outcome_observed": observed,
                "observation_history": observation_history,
            });
            assert_eq!(
                longitudinal_observation_digest(
                    2,
                    &ids,
                    &probabilities,
                    &observed,
                    observation_history
                )
                .unwrap(),
                legacy(observation)
            );
        }
    }
}
