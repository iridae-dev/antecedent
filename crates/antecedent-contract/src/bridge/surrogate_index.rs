//! A surrogate index over one or more continuous surrogates.
//!
//! The index is ordinary least squares of the long-term outcome on the surrogates, fitted on
//! the validation rows. Standing comes only from the ledger: the validation source must be
//! known and disjoint from the fit source. A shared observation, or an overlap the ledger
//! cannot decide, leaves the fitted coefficients in place and withholds standing.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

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
        if surrogates.len() != self.slopes.len() {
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
        Ok(value)
    }
}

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
    let mut normal = vec![0.0; width * width];
    let mut right = vec![0.0; width];
    let mut surrogate_min = vec![f64::INFINITY; columns];
    let mut surrogate_max = vec![f64::NEG_INFINITY; columns];
    for row in 0..rows {
        let mut point = Vec::with_capacity(width);
        point.push(1.0);
        for (column, value) in surrogates.iter().enumerate() {
            let observed = value[row];
            surrogate_min[column] = surrogate_min[column].min(observed);
            surrogate_max[column] = surrogate_max[column].max(observed);
            point.push(observed);
        }
        let response = outcome[row];
        for i in 0..width {
            right[i] += point[i] * response;
            for j in 0..width {
                normal[i * width + j] += point[i] * point[j];
            }
        }
    }
    let coefficients = solve(&mut normal, &mut right, width)?;
    let overlap = ledger.overlap(fit, validation).map_err(SurrogateIndexError::Ledger)?;
    let standing = match overlap {
        Overlap::Independent => SurrogateIndexStanding::DisjointValidation,
        other => SurrogateIndexStanding::Withheld { overlap: other },
    };
    Ok(SurrogateIndex {
        intercept: coefficients[0],
        slopes: coefficients[1..].to_vec(),
        validation_rows: u32::try_from(rows).unwrap_or(u32::MAX),
        surrogate_min,
        surrogate_max,
        standing,
    })
}

fn solve(
    normal: &mut [f64],
    right: &mut [f64],
    width: usize,
) -> Result<Vec<f64>, SurrogateIndexError> {
    for column in 0..width {
        let mut pivot = column;
        let mut best = normal[column * width + column].abs();
        for row in column + 1..width {
            let magnitude = normal[row * width + column].abs();
            if magnitude > best {
                best = magnitude;
                pivot = row;
            }
        }
        if best <= f64::EPSILON {
            return Err(SurrogateIndexError::Singular);
        }
        if pivot != column {
            for entry in 0..width {
                normal.swap(column * width + entry, pivot * width + entry);
            }
            right.swap(column, pivot);
        }
        let scale = normal[column * width + column];
        for entry in column..width {
            normal[column * width + entry] /= scale;
        }
        right[column] /= scale;
        for row in 0..width {
            if row == column {
                continue;
            }
            let factor = normal[row * width + column];
            for entry in column..width {
                let reduced = normal[row * width + entry] - factor * normal[column * width + entry];
                normal[row * width + entry] = reduced;
            }
            right[row] -= factor * right[column];
        }
    }
    Ok(right.to_vec())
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
}
