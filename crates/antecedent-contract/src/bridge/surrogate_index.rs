//! A surrogate index over one or more continuous surrogates.
//!
//! The index is ordinary least squares of the long-term outcome on the surrogates, fitted on
//! the validation rows. Standing comes only from the ledger: the validation source must be
//! known and disjoint from the fit source. A shared observation, or an overlap the ledger
//! cannot decide, leaves the fitted coefficients in place and withholds standing.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::CanonicalWriter;

use crate::evidence_ledger::{EvidenceLedger, LedgerError, Overlap, SourceId};

/// Whether the index may stand as validated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SurrogateIndexStanding {
    /// The ledger reports the validation source disjoint from the fit source.
    DisjointValidation,
    /// The ledger reports shared observations or cannot decide the overlap.
    Withheld {
        /// The overlap the ledger reported.
        overlap: Overlap,
    },
}

/// Fitted index: an intercept, one slope per surrogate, and the standing of that fit.
#[derive(Clone, Debug, PartialEq)]
pub struct SurrogateIndex {
    // Bind decisions to the original coefficients, standing and ledger sources.
    fitted_identity: String,
    /// Outcome at the origin of the surrogate space.
    pub intercept: f64,
    /// One slope per surrogate, in the order supplied.
    pub slopes: Vec<f64>,
    /// Rows used to fit the index.
    pub validation_rows: u32,
    /// Smallest value of each surrogate in the validation rows.
    pub surrogate_min: Vec<f64>,
    /// Largest value of each surrogate in the validation rows.
    pub surrogate_max: Vec<f64>,
    /// Standing of the fit.
    pub standing: SurrogateIndexStanding,
}

impl SurrogateIndex {
    /// The index at `surrogates`, one value per fitted slope.
    ///
    /// # Errors
    /// A length that is not the fitted surrogate count, a non-finite value, or a value
    /// outside the validation range of its surrogate.
    pub fn predict(&self, surrogates: &[f64]) -> Result<f64, SurrogateIndexError> {
        if surrogates.len() != self.slopes.len()
            || self.surrogate_min.len() != surrogates.len()
            || self.surrogate_max.len() != surrogates.len()
        {
            return Err(SurrogateIndexError::Shape);
        }
        let mut value = self.intercept;
        for (index, (observed, slope)) in surrogates.iter().zip(&self.slopes).enumerate() {
            if !observed.is_finite() {
                return Err(SurrogateIndexError::Shape);
            }
            let low = self.surrogate_min[index];
            let high = self.surrogate_max[index];
            if *observed < low || *observed > high {
                return Err(SurrogateIndexError::OutsideValidationRange);
            }
            value += slope * observed;
        }
        value.is_finite().then_some(value).ok_or(SurrogateIndexError::Shape)
    }

    /// Identity of this index together with the fit and validation sources it was stood on.
    #[must_use]
    pub fn identity(&self, fit: SourceId, validation: SourceId) -> String {
        let mut writer = CanonicalWriter::new(INDEX_TAG);
        writer
            .real(self.intercept)
            .reals(&self.slopes)
            .reals(&self.surrogate_min)
            .reals(&self.surrogate_max)
            .word(u64::from(self.validation_rows))
            .text(&fit.to_hex())
            .text(&validation.to_hex());
        match self.standing {
            SurrogateIndexStanding::DisjointValidation => {
                writer.text("disjoint");
            }
            SurrogateIndexStanding::Withheld { overlap: Overlap::Independent } => {
                writer.text("withheld-independent");
            }
            SurrogateIndexStanding::Withheld {
                overlap: Overlap::SharedObservations { shared },
            } => {
                writer.text("shared").word(shared);
            }
            SurrogateIndexStanding::Withheld { overlap: Overlap::Unknown { reason } } => {
                writer.text("unknown").text(reason);
            }
        }
        writer.finish_hex()
    }

    /// Record the decision to take `action` when the index at `surrogates` reaches `threshold`.
    ///
    /// A withheld index still produces a record. `validated` is true only when the index
    /// stood on disjoint validation.
    ///
    /// # Errors
    /// The prediction is refused, the action name is empty, the threshold is not finite,
    /// or the fitted index or its evidence sources changed.
    pub fn decide(
        &self,
        fit: SourceId,
        validation: SourceId,
        action: &str,
        threshold: f64,
        surrogates: &[f64],
    ) -> Result<SurrogateIndexDecision, SurrogateIndexError> {
        if action.is_empty() || !threshold.is_finite() {
            return Err(SurrogateIndexError::Shape);
        }
        let index_identity = self.identity(fit, validation);
        if index_identity != self.fitted_identity {
            return Err(SurrogateIndexError::Record);
        }
        let prediction = self.predict(surrogates)?;
        let mut record = SurrogateIndexDecision {
            index_identity,
            fit: fit.to_hex(),
            validation: validation.to_hex(),
            action: action.to_owned(),
            threshold,
            prediction,
            clears_threshold: prediction >= threshold,
            validated: self.standing == SurrogateIndexStanding::DisjointValidation,
            identity: String::new(),
        };
        record.identity = record.computed_identity();
        Ok(record)
    }
}

/// A decision taken from a surrogate index: the prediction, the threshold, and whether the
/// index stood on disjoint validation.
#[derive(Clone, Debug, PartialEq)]
pub struct SurrogateIndexDecision {
    /// Identity of the index, the fit source and the validation source.
    pub index_identity: String,
    /// Fit source, hex.
    pub fit: String,
    /// Validation source, hex.
    pub validation: String,
    /// Name of the action this record decides.
    pub action: String,
    /// Predicted long-term outcome the action must reach.
    pub threshold: f64,
    /// Index prediction at the surrogates the decision was taken on.
    pub prediction: f64,
    /// Whether `prediction` is at least `threshold`.
    pub clears_threshold: bool,
    /// Whether the index stood on validation disjoint from the fit.
    pub validated: bool,
    /// Identity of this record.
    pub identity: String,
}

impl SurrogateIndexDecision {
    /// Bytes a consumer can read back with [`Self::consume`].
    #[must_use]
    pub fn store(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        push_str(&mut bytes, STORE_MAGIC);
        push_str(&mut bytes, &self.index_identity);
        push_str(&mut bytes, &self.fit);
        push_str(&mut bytes, &self.validation);
        push_str(&mut bytes, &self.action);
        push_f64(&mut bytes, self.threshold);
        push_f64(&mut bytes, self.prediction);
        bytes.push(u8::from(self.clears_threshold));
        bytes.push(u8::from(self.validated));
        push_str(&mut bytes, &self.identity);
        bytes
    }

    /// Read a record written by [`Self::store`].
    ///
    /// # Errors
    /// Truncated or foreign bytes, or bytes whose identity is not the record they carry.
    pub fn consume(bytes: &[u8]) -> Result<Self, SurrogateIndexError> {
        let mut cursor = Cursor::new(bytes);
        if cursor.string()? != STORE_MAGIC {
            return Err(SurrogateIndexError::Record);
        }
        let record = Self {
            index_identity: cursor.string()?,
            fit: cursor.string()?,
            validation: cursor.string()?,
            action: cursor.string()?,
            threshold: cursor.real()?,
            prediction: cursor.real()?,
            clears_threshold: cursor.flag()?,
            validated: cursor.flag()?,
            identity: cursor.string()?,
        };
        if cursor.remaining() != 0
            || !record.prediction.is_finite()
            || !record.threshold.is_finite()
            || record.action.is_empty()
            || record.clears_threshold != (record.prediction >= record.threshold)
            || SourceId::from_hex(&record.fit).is_none()
            || SourceId::from_hex(&record.validation).is_none()
            || record.identity != record.computed_identity()
        {
            return Err(SurrogateIndexError::Record);
        }
        Ok(record)
    }

    fn computed_identity(&self) -> String {
        let mut writer = CanonicalWriter::new(DECISION_TAG);
        writer
            .text(&self.index_identity)
            .text(&self.fit)
            .text(&self.validation)
            .text(&self.action)
            .real(self.threshold)
            .real(self.prediction)
            .presence(self.clears_threshold)
            .presence(self.validated);
        writer.finish_hex()
    }
}

const INDEX_TAG: &str = "antecedent.surrogate_index.v1";
const DECISION_TAG: &str = "antecedent.surrogate_index.decision.v1";
const STORE_MAGIC: &str = "antecedent.surrogate_index.decision.v1";

/// Why an index was not fitted or could not be read.
#[derive(Clone, Debug, PartialEq)]
pub enum SurrogateIndexError {
    /// The columns are empty, misaligned, or not finite.
    Shape,
    /// The validation design does not determine a unique index.
    Singular,
    /// A surrogate value is outside the range the validation covered.
    OutsideValidationRange,
    /// The ledger refused a source.
    Ledger(LedgerError),
    /// The decision record is not the one that was stored.
    Record,
}

/// Fit the index and take its standing from the ledger overlap of `fit` and `validation`.
///
/// `surrogates` are columns of equal length, and `outcome` has that length. Those rows are
/// the validation sample. The ledger sources name the fit and the validation; the standing
/// is `DisjointValidation` only when [`EvidenceLedger::overlap`] reports
/// [`Overlap::Independent`].
///
/// # Errors
/// A malformed sample, a singular design, or a source the ledger does not hold.
pub fn fit_surrogate_index(
    surrogates: &[&[f64]],
    outcome: &[f64],
    ledger: &EvidenceLedger,
    fit: SourceId,
    validation: SourceId,
) -> Result<SurrogateIndex, SurrogateIndexError> {
    let columns = surrogates.len();
    let rows = outcome.len();
    if columns == 0 || rows == 0 || surrogates.iter().any(|column| column.len() != rows) {
        return Err(SurrogateIndexError::Shape);
    }
    if outcome.iter().any(|value| !value.is_finite())
        || surrogates.iter().any(|column| column.iter().any(|value| !value.is_finite()))
    {
        return Err(SurrogateIndexError::Shape);
    }
    let width = columns + 1;
    if rows < width {
        return Err(SurrogateIndexError::Singular);
    }
    ledger.require_usable(fit).map_err(SurrogateIndexError::Ledger)?;
    let source = ledger.require_usable(validation).map_err(SurrogateIndexError::Ledger)?;
    if source.effective.known().is_some_and(|ids| ids.len() != rows) {
        return Err(SurrogateIndexError::Shape);
    }
    let validation_rows = u32::try_from(rows).map_err(|_| SurrogateIndexError::Shape)?;
    let mut triangular = vec![0.0; width.checked_mul(width).ok_or(SurrogateIndexError::Shape)?];
    let mut right = vec![0.0; width];
    let mut surrogate_min = Vec::with_capacity(columns);
    let mut surrogate_max = Vec::with_capacity(columns);
    let mut centers = Vec::with_capacity(columns);
    let mut scales = Vec::with_capacity(columns);
    // Translate before forming products so a large offset cannot erase
    // within-column variation. Keep each predictor in [-1, 1].
    for column in surrogates {
        let low = column.iter().copied().fold(f64::INFINITY, f64::min);
        let high = column.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if low >= high {
            return Err(SurrogateIndexError::Singular);
        }
        let center = low.midpoint(high);
        centers.push(center);
        scales.push((high - center).max(center - low));
        surrogate_min.push(low);
        surrogate_max.push(high);
    }
    let mut point = vec![1.0; width];
    for row in 0..rows {
        point[0] = 1.0;
        for (column, values) in surrogates.iter().enumerate() {
            point[column + 1] = (values[row] - centers[column]) / scales[column];
        }
        append_observation(&mut triangular, &mut right, &mut point, outcome[row]);
    }
    back_substitute(&triangular, &mut right, rows)?;
    let mut intercept = right[0];
    let mut slopes = right.split_off(1);
    for ((slope, scale), center) in slopes.iter_mut().zip(scales).zip(centers) {
        *slope /= scale;
        intercept -= *slope * center;
    }
    if !intercept.is_finite() || slopes.iter().any(|slope| !slope.is_finite()) {
        return Err(SurrogateIndexError::Singular);
    }
    let overlap = ledger.overlap(fit, validation).map_err(SurrogateIndexError::Ledger)?;
    let standing = match overlap {
        Overlap::Independent => SurrogateIndexStanding::DisjointValidation,
        other => SurrogateIndexStanding::Withheld { overlap: other },
    };
    let mut index = SurrogateIndex {
        fitted_identity: String::new(),
        intercept,
        slopes,
        validation_rows,
        surrogate_min,
        surrogate_max,
        standing,
    };
    index.fitted_identity = index.identity(fit, validation);
    Ok(index)
}

fn push_str(bytes: &mut Vec<u8>, text: &str) {
    let raw = text.as_bytes();
    bytes.extend_from_slice(&u32::try_from(raw.len()).unwrap_or(u32::MAX).to_le_bytes());
    bytes.extend_from_slice(raw);
}

fn push_f64(bytes: &mut Vec<u8>, value: f64) {
    bytes.extend_from_slice(&value.to_bits().to_le_bytes());
}

struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.at)
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], SurrogateIndexError> {
        let end = self.at.checked_add(len).ok_or(SurrogateIndexError::Record)?;
        let slice = self.bytes.get(self.at..end).ok_or(SurrogateIndexError::Record)?;
        self.at = end;
        Ok(slice)
    }

    fn string(&mut self) -> Result<String, SurrogateIndexError> {
        let len = u32::from_le_bytes(self.take(4)?.try_into().unwrap()) as usize;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| SurrogateIndexError::Record)
    }

    fn real(&mut self) -> Result<f64, SurrogateIndexError> {
        let bits = u64::from_le_bytes(self.take(8)?.try_into().unwrap());
        Ok(f64::from_bits(bits))
    }

    fn flag(&mut self) -> Result<bool, SurrogateIndexError> {
        match self.take(1)?[0] {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(SurrogateIndexError::Record),
        }
    }
}

// Update the thin QR factorization with one row using Givens rotations.
// Only R and Q' y survive each update. Forming X' X would square the
// condition number and can erase independent variation near collinearity.
fn append_observation(r: &mut [f64], qty: &mut [f64], row: &mut [f64], mut y: f64) {
    let width = row.len();
    for (i, (upper, rhs)) in r.chunks_exact_mut(width).zip(qty).enumerate() {
        let below = row[i];
        if below == 0.0 {
            continue;
        }
        let norm = upper[i].hypot(below);
        let (cos, sin) = (upper[i] / norm, below / norm);
        upper[i] = norm;
        for (a, b) in upper[i + 1..].iter_mut().zip(&mut row[i + 1..]) {
            (*a, *b) = (cos * *a + sin * *b, cos * *b - sin * *a);
        }
        (*rhs, y) = (cos * *rhs + sin * y, cos * y - sin * *rhs);
    }
}

fn back_substitute(r: &[f64], rhs: &mut [f64], rows: usize) -> Result<(), SurrogateIndexError> {
    let width = rhs.len();
    // With scaled predictors, the intercept has the largest column norm.
    let cutoff = f64::EPSILON * rows as f64 * r[0].abs();
    for (i, row) in r.chunks_exact(width).enumerate().rev() {
        if row[i].abs() <= cutoff {
            return Err(SurrogateIndexError::Singular);
        }
        let contribution = row[i + 1..].iter().zip(&rhs[i + 1..]).map(|(x, b)| x * b).sum::<f64>();
        rhs[i] = (rhs[i] - contribution) / row[i];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evidence_ledger::{EvidenceLedger, ObservationId, SourceDeclaration, SourceKind};

    fn observations(range: std::ops::Range<u32>) -> Vec<ObservationId> {
        range.map(|i| ObservationId::from_key("unit", &i.to_le_bytes())).collect()
    }

    fn source(ledger: &mut EvidenceLedger, label: &str, rows: std::ops::Range<u32>) -> SourceId {
        ledger
            .add_source(
                SourceDeclaration::new(label, SourceKind::ObservationSet)
                    .with_observations(observations(rows)),
            )
            .unwrap()
    }

    #[test]
    fn one_surrogate_matches_the_line_and_stands_only_when_validation_is_disjoint() {
        let surrogate = [0.0, 1.0, 2.0, 3.0];
        let outcome = [1.0, 3.0, 5.0, 7.0];
        let mut ledger = EvidenceLedger::new();
        let fit = source(&mut ledger, "fit", 0..4);
        let validation = source(&mut ledger, "validation", 4..8);
        let index = fit_surrogate_index(&[&surrogate], &outcome, &ledger, fit, validation).unwrap();
        assert!((index.intercept - 1.0).abs() < 1e-12);
        assert!((index.slopes[0] - 2.0).abs() < 1e-12);
        assert_eq!(index.standing, SurrogateIndexStanding::DisjointValidation);
        assert!((index.predict(&[1.5]).unwrap() - 4.0).abs() < 1e-12);

        let shared = source(&mut ledger, "shared validation", 2..6);
        let withheld = fit_surrogate_index(&[&surrogate], &outcome, &ledger, fit, shared).unwrap();
        assert!((withheld.slopes[0] - 2.0).abs() < 1e-12);
        assert!(matches!(
            withheld.standing,
            SurrogateIndexStanding::Withheld { overlap: Overlap::SharedObservations { shared: 2 } }
        ));
    }

    #[test]
    fn shifted_and_small_predictors_keep_their_variation() {
        let mut ledger = EvidenceLedger::new();
        let fit = source(&mut ledger, "fit", 0..4);
        let validation = source(&mut ledger, "validation", 4..8);
        let outcome = [1.0, 3.0, 5.0, 7.0];
        for (offset, scale) in [(1e10, 1.0), (0.0, 1e-12)] {
            let x = [0.0, 1.0, 2.0, 3.0].map(|v| offset + scale * v);
            let index = fit_surrogate_index(&[&x], &outcome, &ledger, fit, validation).unwrap();
            assert!((index.predict(&[x[2]]).unwrap() - 5.0).abs() < 1e-5);
        }
        let x = [0.0, 1.0, 2.0, 3.0];
        let index = fit_surrogate_index(&[&x], &outcome, &ledger, fit, validation).unwrap();
        assert!(index.decide(validation, fit, "act", 1.0, &[1.0]).is_err());
        assert!(fit_surrogate_index(&[&x[..3]], &outcome[..3], &ledger, fit, validation).is_err());
        ledger.withdraw_source(validation, "retired").unwrap();
        assert!(fit_surrogate_index(&[&x], &outcome, &ledger, fit, validation).is_err());
    }

    #[test]
    fn thin_qr_resolves_small_independent_variation_and_refuses_aliases() {
        let mut ledger = EvidenceLedger::new();
        let fit = source(&mut ledger, "fit", 0..6);
        let validation = source(&mut ledger, "validation", 6..12);
        let x = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0];
        let mut z = x;
        for (i, value) in z.iter_mut().enumerate() {
            *value += if i % 2 == 0 { 1e-10 } else { -1e-10 };
        }
        let y: [f64; 6] = std::array::from_fn(|i| 2.0 + 3.0 * x[i] - 4.0 * z[i]);
        for (columns, slopes) in [([&x[..], &z[..]], [3.0, -4.0]), ([&z[..], &x[..]], [-4.0, 3.0])]
        {
            let index = fit_surrogate_index(&columns, &y, &ledger, fit, validation).unwrap();
            for (actual, expected) in index.slopes.iter().zip(slopes) {
                assert!((actual - expected).abs() < 1e-4);
            }
        }
        let alias = x.map(|v| 5.0 - 2.0 * v);
        assert_eq!(
            fit_surrogate_index(&[&x, &alias], &y, &ledger, fit, validation),
            Err(SurrogateIndexError::Singular)
        );
    }

    #[test]
    fn several_surrogates_recover_the_hand_fit() {
        let first = [0.0, 1.0, 2.0, 3.0];
        let second = [1.0, 0.0, 1.0, 0.0];
        let outcome = [4.0, 3.0, 8.0, 7.0];
        let mut ledger = EvidenceLedger::new();
        let fit = source(&mut ledger, "fit", 0..2);
        let validation = source(&mut ledger, "validation", 2..6);
        let index =
            fit_surrogate_index(&[&first, &second], &outcome, &ledger, fit, validation).unwrap();
        assert!((index.intercept - 1.0).abs() < 1e-9);
        assert!((index.slopes[0] - 2.0).abs() < 1e-9);
        assert!((index.slopes[1] - 3.0).abs() < 1e-9);
        assert_eq!(index.standing, SurrogateIndexStanding::DisjointValidation);
        assert!(index.predict(&[2.0, 2.0]).is_err());
    }

    #[test]
    fn fitted_index_binds_coordinate_slopes_bounds_and_source_roles() {
        let x = [0.0, 1.0, 2.0, 3.0];
        let z = [10.0, 20.0, 10.0, 20.0];
        let y = [31.0, 63.0, 35.0, 67.0]; // 1 + 2*x + 3*z
        let mut ledger = EvidenceLedger::new();
        let fit = source(&mut ledger, "fit", 0..4);
        let validation = source(&mut ledger, "validation", 4..8);
        let other_validation = source(&mut ledger, "other validation", 8..12);
        let shared = source(&mut ledger, "shared validation", 2..6);
        let original = fit_surrogate_index(&[&x, &z], &y, &ledger, fit, validation).unwrap();
        let reversed = fit_surrogate_index(&[&z, &x], &y, &ledger, fit, validation).unwrap();
        let other = fit_surrogate_index(&[&x, &z], &y, &ledger, fit, other_validation).unwrap();
        let withheld = fit_surrogate_index(&[&x, &z], &y, &ledger, fit, shared).unwrap();
        for (index, input) in [
            (&original, [2.0, 10.0]),
            (&reversed, [10.0, 2.0]),
            (&other, [2.0, 10.0]),
            (&withheld, [2.0, 10.0]),
        ] {
            assert!((index.predict(&input).unwrap() - 35.0).abs() < 1e-10);
        }
        assert!((original.slopes[0] - 2.0).abs() < 1e-10);
        assert!((original.slopes[1] - 3.0).abs() < 1e-10);
        assert!((reversed.slopes[0] - 3.0).abs() < 1e-10);
        assert!((reversed.slopes[1] - 2.0).abs() < 1e-10);
        assert_eq!(original.surrogate_min, [0.0, 10.0]);
        assert_eq!(original.surrogate_max, [3.0, 20.0]);
        assert_eq!(reversed.surrogate_min, [10.0, 0.0]);
        assert_eq!(reversed.surrogate_max, [20.0, 3.0]);
        let identity = original.identity(fit, validation);
        assert_ne!(identity, reversed.identity(fit, validation));
        assert_ne!(identity, other.identity(fit, other_validation));
        assert_ne!(identity, withheld.identity(fit, shared));
        assert!(original.decide(validation, fit, "act", 35.0, &[2.0, 10.0]).is_err());
        assert!(original.decide(fit, other_validation, "act", 35.0, &[2.0, 10.0]).is_err());
        let valid = original.decide(fit, validation, "act", 34.0, &[2.0, 10.0]).unwrap();
        assert!(valid.validated && valid.clears_threshold);
        assert_eq!(SurrogateIndexDecision::consume(&valid.store()).unwrap(), valid);
        let open = withheld.decide(fit, shared, "act", 34.0, &[2.0, 10.0]).unwrap();
        assert!(!open.validated && open.clears_threshold);
        for changed in [
            {
                let mut index = original.clone();
                index.slopes.swap(0, 1);
                index
            },
            {
                let mut index = original.clone();
                index.surrogate_min.swap(0, 1);
                index
            },
            {
                let mut index = original.clone();
                index.surrogate_max.swap(0, 1);
                index
            },
        ] {
            assert_ne!(changed.identity(fit, validation), identity);
            assert_eq!(
                changed.decide(fit, validation, "act", 34.0, &[2.0, 10.0]),
                Err(SurrogateIndexError::Record)
            );
        }
    }

    #[test]
    fn a_decision_record_is_stored_and_consumed() {
        let surrogate = [0.0, 1.0, 2.0, 3.0];
        let outcome = [1.0, 3.0, 5.0, 7.0];
        let mut ledger = EvidenceLedger::new();
        let fit = source(&mut ledger, "fit", 0..4);
        let validation = source(&mut ledger, "validation", 4..8);
        let index = fit_surrogate_index(&[&surrogate], &outcome, &ledger, fit, validation).unwrap();
        let decision = index.decide(fit, validation, "continue", 4.0, &[1.5]).unwrap();
        assert!(decision.clears_threshold && decision.validated);
        let stored = decision.store();
        assert_eq!(SurrogateIndexDecision::consume(&stored).unwrap(), decision);
        let mut tampered = stored.clone();
        let last = tampered.len() - 1;
        tampered[last] ^= 0x01;
        assert!(SurrogateIndexDecision::consume(&tampered).is_err());

        let shared = source(&mut ledger, "shared validation", 2..6);
        let withheld = fit_surrogate_index(&[&surrogate], &outcome, &ledger, fit, shared).unwrap();
        let open = withheld.decide(fit, shared, "continue", 4.0, &[1.5]).unwrap();
        assert!(!open.validated);
        assert_eq!(SurrogateIndexDecision::consume(&open.store()).unwrap(), open);
    }
}
