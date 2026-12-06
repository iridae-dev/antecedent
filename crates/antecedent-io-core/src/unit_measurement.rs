//! What the measurement records say about the published products of one evidence unit
//! (ADR 0045).
//!
//! Every result reads its measurement here, from the unit it ran under: the products the unit
//! declares and the assay that measures each (`data/measurement_standing.rs`), whether that
//! assay's record is current (`data/unit_support_status.json`), and what the record measured
//! (`data/coverage_records.json`). All three are generated from the records by
//! `scripts/generate_support_matrix_docs.py`; nothing here is written by hand, and no family
//! computes its own.
//!
//! A measurement annotates a result. It refuses nothing: a result that a release build
//! returns is verified, and what its measurement says is reported beside it.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt;

use crate::coverage_records_data::{CoverageGridPoint, CoverageRecord, RecordScoring};
use crate::unit_calibration::PerformanceEvidence;

/// What a measurement record scored.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum MeasurementKind {
    /// Two-sided interval coverage at a nominal level over repeated synthetic datasets.
    IntervalCoverage,
    /// One-sided coverage of a bound held to a floor.
    OneSidedCoverage,
    /// A success rate against synthetic truth held to a target: point or effect recovery,
    /// planted-graph recovery, decision correctness.
    SuccessRate,
    /// One exact comparison of the published values with hand-computed or fixture values.
    ExactAgreement,
}

impl MeasurementKind {
    /// The stable spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IntervalCoverage => "interval_coverage",
            Self::OneSidedCoverage => "one_sided_coverage",
            Self::SuccessRate => "success_rate",
            Self::ExactAgreement => "exact_agreement",
        }
    }

    fn of(record: &CoverageRecord, scoring: RecordScoring) -> Self {
        if scoring.role == "exact_fixture" {
            Self::ExactAgreement
        } else if record.interval_method.is_empty() || record.interval_method == "none" {
            Self::SuccessRate
        } else if scoring.role == "one_sided" {
            Self::OneSidedCoverage
        } else {
            Self::IntervalCoverage
        }
    }
}

impl fmt::Display for MeasurementKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Whether the record of one assay is current for the code that ran.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum MeasurementCurrency {
    /// A record measured the current code.
    Current,
    /// A record exists, but the code it measured has changed since; the measurement is owed
    /// again.
    OwedAfterChange,
    /// No record has measured this assay yet.
    NotMeasured,
}

impl MeasurementCurrency {
    /// The stable spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Current => "current",
            Self::OwedAfterChange => "owed_after_change",
            Self::NotMeasured => "not_measured",
        }
    }

    const fn of(evidence: PerformanceEvidence) -> Self {
        match evidence {
            PerformanceEvidence::Current => Self::Current,
            PerformanceEvidence::Flagged => Self::OwedAfterChange,
            PerformanceEvidence::AssaySpecific
            | PerformanceEvidence::Owed
            | PerformanceEvidence::NotApplicable => Self::NotMeasured,
        }
    }
}

impl fmt::Display for MeasurementCurrency {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Why a result carries no current measurement.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum NotMeasuredReason {
    /// The unit publishes a product whose measurement no record has made yet.
    NotMeasuredYet,
    /// Every return of the unit is a decision, a derivation or a receipt with no computed value
    /// to score.
    PublishesNoProduct,
    /// Records measured the unit's products, but the code they measured has changed since.
    OwedAfterCodeChange,
    /// The result was decided under no evidence unit, so no record can speak for it.
    NoEvidenceUnit,
}

impl NotMeasuredReason {
    /// The stable spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotMeasuredYet => "not_measured_yet",
            Self::PublishesNoProduct => "publishes_no_product",
            Self::OwedAfterCodeChange => "owed_after_code_change",
            Self::NoEvidenceUnit => "no_evidence_unit",
        }
    }
}

impl fmt::Display for NotMeasuredReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One assay of one published product: what it measures, what it is held to, what it measured
/// and whether that is current.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProductMeasurement {
    product: &'static str,
    record_id: &'static str,
    currency: MeasurementCurrency,
    record: Option<(&'static CoverageRecord, RecordScoring)>,
}

impl ProductMeasurement {
    /// The published product, as the unit's declaration names it. For an assay declared
    /// outside any named product, the functional its record scored, or else the assay id.
    #[must_use]
    pub fn product(&self) -> &'static str {
        self.product
    }

    /// The id of the measurement record that measures this product.
    #[must_use]
    pub fn record_id(&self) -> &'static str {
        self.record_id
    }

    /// Whether the record is current, owed again after a code change, or not made yet.
    #[must_use]
    pub const fn currency(&self) -> MeasurementCurrency {
        self.currency
    }

    /// Whether the record measured the current code.
    #[must_use]
    pub const fn is_current(&self) -> bool {
        matches!(self.currency, MeasurementCurrency::Current)
    }

    /// What the record scored; `None` until a record exists.
    #[must_use]
    pub fn kind(&self) -> Option<MeasurementKind> {
        self.record.map(|(record, scoring)| MeasurementKind::of(record, scoring))
    }

    /// The level or rate the product is held to: the nominal coverage of an interval, the
    /// target of a one-sided rate, 1 for an exact comparison. `None` until a record exists.
    #[must_use]
    pub fn target(&self) -> Option<f64> {
        self.record.map(|(record, scoring)| {
            if scoring.role == "exact_fixture" {
                1.0
            } else {
                scoring.one_sided.map_or(record.nominal, |(_, target)| target)
            }
        })
    }

    /// What the record measured: achieved coverage, success rate or agreement (1 when the
    /// exact comparison held). `None` until a record exists.
    #[must_use]
    pub fn measured(&self) -> Option<f64> {
        self.record.map(|(record, _)| record.observed)
    }

    /// Monte Carlo standard error of [`Self::measured`].
    #[must_use]
    pub fn monte_carlo_error(&self) -> Option<f64> {
        self.record.map(|(record, _)| record.mcse)
    }

    /// Replicates the record pooled (1 for an exact comparison).
    #[must_use]
    pub fn replicates(&self) -> Option<u32> {
        self.record.map(|(record, _)| record.replicates)
    }

    /// The sample-size grid the record measured at, each point with its own measured value and
    /// replicates. Empty until a record exists.
    #[must_use]
    pub fn grid(&self) -> &'static [CoverageGridPoint] {
        self.record.map_or(&[], |(record, _)| record.grid)
    }

    /// The smallest and largest row count the record measured.
    #[must_use]
    pub fn measured_rows(&self) -> Option<(u64, u64)> {
        self.record.map(|(record, _)| (record.n_min, record.n_max))
    }

    /// The data dependence the record measured under (`iid`, a cluster or serial structure).
    #[must_use]
    pub fn dependence(&self) -> Option<&'static str> {
        self.record.map(|(record, _)| record.dependence).filter(|dependence| !dependence.is_empty())
    }

    /// Whether the record measured the product below its target at a stated boundary.
    #[must_use]
    pub fn below_target(&self) -> Option<bool> {
        self.record.map(|(record, _)| record.boundary)
    }

    /// The commit the record was measured at.
    #[must_use]
    pub fn measured_at(&self) -> Option<&'static str> {
        self.record.map(|(record, _)| record.calibration_sha).filter(|sha| !sha.is_empty())
    }
}

/// What the measurement records say about the products of the unit a result ran under.
///
/// Read with [`Measurement::of_unit`]; results return it from `measurement()`.
#[derive(Clone, Debug, PartialEq)]
pub struct Measurement {
    unit: Option<String>,
    products: Vec<ProductMeasurement>,
    reason: Option<NotMeasuredReason>,
}

impl Measurement {
    /// The measurement of the unit `id` of kind `kind` (`matrix`, `construction`, `graphless`
    /// or `capability`, with its `assurance/unit_index.json` record id).
    #[must_use]
    pub fn of_unit(kind: &str, id: &str) -> Self {
        let unit = format!("{kind}:{id}");
        if crate::release_standing::publishes_no_product(kind, id) {
            return Self {
                unit: Some(unit),
                products: Vec::new(),
                reason: Some(NotMeasuredReason::PublishesNoProduct),
            };
        }
        let mut products: Vec<ProductMeasurement> =
            crate::unit_calibration::performance_assays(kind, id)
                .into_iter()
                .flatten()
                .map(|(assay, evidence)| {
                    let record = crate::coverage_records_data::record_with_scoring(assay);
                    let product = crate::release_standing::assay_product(assay)
                        .or_else(|| record.map(|(record, _)| record.functional))
                        .filter(|product| !product.is_empty())
                        .unwrap_or(assay.as_str());
                    ProductMeasurement {
                        product,
                        record_id: assay.as_str(),
                        currency: MeasurementCurrency::of(*evidence),
                        record,
                    }
                })
                .collect();
        products.sort_by(|a, b| (a.product, a.record_id).cmp(&(b.product, b.record_id)));
        let reason = if products.iter().any(ProductMeasurement::is_current) {
            None
        } else if products.iter().any(|product| {
            product.currency == MeasurementCurrency::OwedAfterChange || product.record.is_some()
        }) {
            Some(NotMeasuredReason::OwedAfterCodeChange)
        } else {
            Some(NotMeasuredReason::NotMeasuredYet)
        };
        Self { unit: Some(unit), products, reason }
    }

    /// The measurement of a result decided under no evidence unit.
    #[must_use]
    pub const fn without_unit() -> Self {
        Self { unit: None, products: Vec::new(), reason: Some(NotMeasuredReason::NoEvidenceUnit) }
    }

    /// The unit the result ran under, `<kind>:<record id>`.
    #[must_use]
    pub fn unit(&self) -> Option<&str> {
        self.unit.as_deref()
    }

    /// One row per assay of each published product, ordered by product and record id.
    #[must_use]
    pub fn products(&self) -> &[ProductMeasurement] {
        &self.products
    }

    /// The assays of the product `product`.
    pub fn product(&self, product: &str) -> impl Iterator<Item = &ProductMeasurement> + '_ {
        let product = product.to_owned();
        self.products.iter().filter(move |row| row.product == product)
    }

    /// Why no product carries a current measurement; `None` when at least one does.
    #[must_use]
    pub const fn not_measured_reason(&self) -> Option<NotMeasuredReason> {
        self.reason
    }

    /// Whether at least one published product carries a current measurement.
    #[must_use]
    pub const fn is_measured(&self) -> bool {
        self.reason.is_none()
    }

    /// Whether every published product carries a current measurement.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        !self.products.is_empty() && self.products.iter().all(ProductMeasurement::is_current)
    }
}

impl fmt::Display for Measurement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.unit {
            Some(unit) => write!(f, "measurement of {unit}")?,
            None => f.write_str("measurement")?,
        }
        if let Some(reason) = self.reason {
            write!(f, ": {reason}")?;
        }
        for row in &self.products {
            write!(f, "\n  {} [{}] {}", row.product, row.record_id, row.currency)?;
            if let (Some(kind), Some(target), Some(measured)) =
                (row.kind(), row.target(), row.measured())
            {
                write!(f, ": {kind} {measured} against {target}")?;
                if let Some(replicates) = row.replicates() {
                    write!(f, " over {replicates} replicates")?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_result_without_a_unit_states_why_it_has_no_measurement() {
        let measurement = Measurement::without_unit();
        assert_eq!(measurement.unit(), None);
        assert!(measurement.products().is_empty());
        assert_eq!(measurement.not_measured_reason(), Some(NotMeasuredReason::NoEvidenceUnit));
        assert!(!measurement.is_measured());
    }

    #[test]
    fn an_unknown_unit_is_not_measured_yet() {
        let measurement = Measurement::of_unit("capability", "no.such.unit");
        assert_eq!(measurement.unit(), Some("capability:no.such.unit"));
        assert!(measurement.products().is_empty());
        assert_eq!(measurement.not_measured_reason(), Some(NotMeasuredReason::NotMeasuredYet));
        assert!(!measurement.is_complete());
    }

    #[test]
    fn every_declared_assay_reports_the_product_its_unit_declares() {
        let Some((key, assays)) = crate::unit_calibration::first_performance_assays() else {
            return;
        };
        let (kind, id) = key.split_once(':').expect("kind:id");
        let measurement = Measurement::of_unit(kind, id);
        assert_eq!(measurement.products().len(), assays.len());
        for row in measurement.products() {
            assert!(assays.contains_key(row.record_id()));
            if let Some(product) = crate::release_standing::assay_product(row.record_id()) {
                assert_eq!(row.product(), product);
            }
            if row.kind().is_none() {
                assert!(row.grid().is_empty());
                assert_eq!(row.measured(), None);
            }
        }
        assert!(measurement.is_measured() || measurement.not_measured_reason().is_some());
    }
}
