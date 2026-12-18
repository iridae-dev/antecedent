//! What the measurement records say about the published products of one evidence unit.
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

/// Whether the run lay inside the design a record measured.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum DesignMembership {
    /// Every observable the assay varied lies inside its measured range.
    Inside,
    /// An observable of the run lies outside the measured range; `observable` names it.
    Outside {
        /// The observable that put the run outside the design.
        observable: String,
    },
    /// Membership depends on a realised observable (effective sample size, evidence
    /// probability, weights) that only the run knows. A prepared trail carries this; the
    /// result's trail replaces it.
    DeterminedAtRun,
}

impl DesignMembership {
    /// The stable spelling.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Inside => "inside",
            Self::Outside { .. } => "outside",
            Self::DeterminedAtRun => "determined_at_run",
        }
    }
}

/// How an operation treats the error it receives from the operations before it.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ErrorTreatment {
    /// Adds no error and passes the incoming error unchanged.
    Exact,
    /// Passes the incoming error at a factor of at most one and adds its own.
    NonExpansive,
    /// Multiplies the incoming error by a factor greater than one.
    Amplifying {
        /// The factor, or `None` while it is determined at run.
        factor: Option<f64>,
        /// The run-time quantities the factor is evaluated at.
        quantities: Vec<String>,
    },
    /// Takes its own record under its premise whatever came before it (a conformal
    /// interval). The upstream error is shown in the trail and is not added.
    Reset,
    /// The operation states no claim about incoming error.
    NoErrorClaim,
}

impl ErrorTreatment {
    /// The stable spelling.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::NonExpansive => "non_expansive",
            Self::Amplifying { .. } => "amplifying",
            Self::Reset => "reset",
            Self::NoErrorClaim => "no_error_claim",
        }
    }
}

/// A bound on the total variation distance between a computed law and the ideal law, with the
/// exceedance and confidence the bound holds at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ErrorBound {
    error: f64,
    exceedance: f64,
    confidence: f64,
}

impl ErrorBound {
    /// A bound `error` that holds at exceedance `exceedance` and confidence `confidence`.
    #[must_use]
    pub const fn new(error: f64, exceedance: f64, confidence: f64) -> Self {
        Self { error, exceedance, confidence }
    }

    /// The bound on the total variation distance.
    #[must_use]
    pub const fn error(&self) -> f64 {
        self.error
    }

    /// The exceedance the records state for the error.
    #[must_use]
    pub const fn exceedance(&self) -> f64 {
        self.exceedance
    }

    /// The confidence the bound holds with.
    #[must_use]
    pub const fn confidence(&self) -> f64 {
        self.confidence
    }
}

/// Why no composed error is returned. The trail is returned in every case.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum ComposedErrorReason {
    /// An operation has no current total-variation record at its input shape.
    NoRecord,
    /// An observable of the run is outside a record's range, or a premise it names is not
    /// declared.
    OutsideDesign,
    /// A conditioning or reweighting step has no factor.
    NoConditioningFactor,
    /// The statement is not one the carried bound covers.
    StatementNotCovered,
}

impl ComposedErrorReason {
    /// The stable spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NoRecord => "no_record",
            Self::OutsideDesign => "outside_design",
            Self::NoConditioningFactor => "no_conditioning_factor",
            Self::StatementNotCovered => "statement_not_covered",
        }
    }
}

impl fmt::Display for ComposedErrorReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The error of a composition, derived from the records of its operations, or the reason none
/// is returned. The trail never depends on it, and it is a bound derived from the records, not
/// a calibration of the composition.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ComposedError {
    /// The bound on the law the plan computed, with its confidences.
    Bound(ErrorBound),
    /// No bound is returned; the result stands with its trail.
    NotReturned {
        /// Which of the four reasons applies.
        reason: ComposedErrorReason,
        /// The operation that caused it.
        operation: String,
        /// The quantity that caused it, where one is named.
        quantity: Option<String>,
    },
}

/// The records of one unit: what a single-operation measurement states.
#[derive(Clone, Debug, PartialEq)]
struct UnitRecords {
    unit: Option<String>,
    products: Vec<ProductMeasurement>,
    reason: Option<NotMeasuredReason>,
}

static NO_UNIT_RECORDS: UnitRecords = UnitRecords {
    unit: None,
    products: Vec::new(),
    reason: Some(NotMeasuredReason::NoEvidenceUnit),
};

impl UnitRecords {
    fn of_unit(kind: &str, id: &str) -> Self {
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

    fn is_complete(&self) -> bool {
        !self.products.is_empty() && self.products.iter().all(ProductMeasurement::is_current)
    }

    fn write_to(&self, f: &mut fmt::Formatter<'_>, indent: &str) -> fmt::Result {
        match &self.unit {
            Some(unit) => write!(f, "measurement of {unit}")?,
            None => f.write_str("measurement")?,
        }
        if let Some(reason) = self.reason {
            write!(f, ": {reason}")?;
        }
        for row in &self.products {
            write!(f, "\n{indent}  {} [{}] {}", row.product, row.record_id, row.currency)?;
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

/// One operation of a measurement trail: the operation's own measurement record read at its
/// own input shape, whether the run was inside the record's design, and how the operation
/// treats the error it receives.
///
/// An entry reports the operation's own record. It says nothing about the operations around it.
#[derive(Clone, Debug, PartialEq)]
pub struct TrailEntry {
    operation: Option<String>,
    records: UnitRecords,
    design: Option<DesignMembership>,
    treatment: ErrorTreatment,
    running: Option<ErrorBound>,
}

impl TrailEntry {
    /// The entry of the operation `operation` that ran under the unit `id` of kind `kind` (as
    /// in [`Measurement::of_unit`]).
    #[must_use]
    pub fn of_unit(operation: impl Into<String>, kind: &str, id: &str) -> Self {
        Self::from_records(Some(operation.into()), UnitRecords::of_unit(kind, id))
    }

    /// The entry of the operation `operation` that carries the records `measurement` states for
    /// its terminal entry. Design membership, error treatment and running bound are not carried.
    #[must_use]
    pub fn from_measurement(operation: impl Into<String>, measurement: &Measurement) -> Self {
        Self::from_records(Some(operation.into()), measurement.terminal().clone())
    }

    fn from_records(operation: Option<String>, records: UnitRecords) -> Self {
        Self {
            operation,
            records,
            design: None,
            treatment: ErrorTreatment::NoErrorClaim,
            running: None,
        }
    }

    /// States whether the run was inside the record's design.
    #[must_use]
    pub fn with_design(mut self, design: DesignMembership) -> Self {
        self.design = Some(design);
        self
    }

    /// States how the operation treats incoming error.
    #[must_use]
    pub fn with_treatment(mut self, treatment: ErrorTreatment) -> Self {
        self.treatment = treatment;
        self
    }

    /// States the running bound after the operation.
    #[must_use]
    pub fn with_running_bound(mut self, bound: ErrorBound) -> Self {
        self.running = Some(bound);
        self
    }

    /// The operation (route or program cell name); `None` for the entry of a single-operation
    /// measurement.
    #[must_use]
    pub fn operation(&self) -> Option<&str> {
        self.operation.as_deref()
    }

    /// The unit the operation ran under, `<kind>:<record id>`.
    #[must_use]
    pub fn unit(&self) -> Option<&str> {
        self.records.unit.as_deref()
    }

    /// One row per assay of each published product, ordered by product and record id.
    #[must_use]
    pub fn products(&self) -> &[ProductMeasurement] {
        &self.records.products
    }

    /// The assays of the product `product`.
    pub fn product(&self, product: &str) -> impl Iterator<Item = &ProductMeasurement> + '_ {
        let product = product.to_owned();
        self.records.products.iter().filter(move |row| row.product == product)
    }

    /// Why no product of this operation carries a current measurement; `None` when one does.
    #[must_use]
    pub const fn not_measured_reason(&self) -> Option<NotMeasuredReason> {
        self.records.reason
    }

    /// Whether at least one product of this operation carries a current measurement.
    #[must_use]
    pub const fn is_measured(&self) -> bool {
        self.records.reason.is_none()
    }

    /// Whether every product of this operation carries a current measurement.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.records.is_complete()
    }

    /// Whether the run was inside the record's design; `None` when the entry does not state it.
    #[must_use]
    pub const fn design(&self) -> Option<&DesignMembership> {
        self.design.as_ref()
    }

    /// How the operation treats incoming error.
    #[must_use]
    pub const fn treatment(&self) -> &ErrorTreatment {
        &self.treatment
    }

    /// The running bound after the operation, where the composition rule gives one.
    #[must_use]
    pub const fn running_bound(&self) -> Option<ErrorBound> {
        self.running
    }
}

/// What the measurement records say about the operations a result ran.
///
/// A measurement is a trail of per-operation entries ([`TrailEntry`]); a result of a single
/// operation carries a trail of one entry. The trail reports the records of the operations and
/// no calibration of their composition: an operation's record describes that operation at its
/// own design, and says nothing about the composition unless [`Measurement::composed_error`]
/// returns a bound derived from those records.
///
/// For a trail of one entry every accessor reads that entry. For a longer trail, [`unit`],
/// [`products`] and [`product`] read the terminal entry (the operation that produced the
/// published statement), [`not_measured_reason`] is the reason of the first entry that has one,
/// and [`is_measured`] and [`is_complete`] hold when they hold for every entry. [`entries`]
/// lists them all.
///
/// Read with [`Measurement::of_unit`]; results return it from `measurement()`.
///
/// [`unit`]: Measurement::unit
/// [`products`]: Measurement::products
/// [`product`]: Measurement::product
/// [`not_measured_reason`]: Measurement::not_measured_reason
/// [`is_measured`]: Measurement::is_measured
/// [`is_complete`]: Measurement::is_complete
/// [`entries`]: Measurement::entries
#[derive(Clone, Debug, PartialEq)]
pub struct Measurement {
    entries: Vec<TrailEntry>,
    composed: Option<ComposedError>,
}

impl Measurement {
    /// The measurement of the unit `id` of kind `kind` (`matrix`, `construction`, `graphless`
    /// or `capability`, with its `assurance/unit_index.json` record id), as a trail of one entry.
    #[must_use]
    pub fn of_unit(kind: &str, id: &str) -> Self {
        Self::single(UnitRecords::of_unit(kind, id))
    }

    /// The measurement of a result decided under no evidence unit.
    #[must_use]
    pub fn without_unit() -> Self {
        Self::single(NO_UNIT_RECORDS.clone())
    }

    /// The trail of the operations a composed result ran, in the order they ran, with the
    /// composed error or the reason none is returned. An empty `entries` is the measurement of a
    /// result decided under no evidence unit.
    #[must_use]
    pub fn from_entries(entries: Vec<TrailEntry>, composed: Option<ComposedError>) -> Self {
        if entries.is_empty() {
            return Self { composed, ..Self::without_unit() };
        }
        Self { entries, composed }
    }

    fn single(records: UnitRecords) -> Self {
        Self { entries: vec![TrailEntry::from_records(None, records)], composed: None }
    }

    fn terminal(&self) -> &UnitRecords {
        self.entries.last().map_or(&NO_UNIT_RECORDS, |entry| &entry.records)
    }

    /// The entries of the trail, in the order the operations ran; one for a single operation.
    #[must_use]
    pub fn entries(&self) -> &[TrailEntry] {
        &self.entries
    }

    /// The composed error of the trail, or the reason none is returned; `None` for a trail
    /// that states neither (every single-operation measurement).
    #[must_use]
    pub const fn composed_error(&self) -> Option<&ComposedError> {
        self.composed.as_ref()
    }

    /// The unit the result ran under, `<kind>:<record id>`; for a longer trail, the terminal
    /// entry's.
    #[must_use]
    pub fn unit(&self) -> Option<&str> {
        self.terminal().unit.as_deref()
    }

    /// One row per assay of each published product, ordered by product and record id; for a
    /// longer trail, the terminal entry's.
    #[must_use]
    pub fn products(&self) -> &[ProductMeasurement] {
        &self.terminal().products
    }

    /// The assays of the product `product` (of the terminal entry for a longer trail).
    pub fn product(&self, product: &str) -> impl Iterator<Item = &ProductMeasurement> + '_ {
        let product = product.to_owned();
        self.terminal().products.iter().filter(move |row| row.product == product)
    }

    /// Why no product carries a current measurement; `None` when at least one does. For a
    /// longer trail, the reason of the first entry that has one.
    #[must_use]
    pub fn not_measured_reason(&self) -> Option<NotMeasuredReason> {
        self.entries.iter().find_map(|entry| entry.records.reason)
    }

    /// Whether at least one published product carries a current measurement; for a longer
    /// trail, whether that holds for every entry.
    #[must_use]
    pub fn is_measured(&self) -> bool {
        self.not_measured_reason().is_none()
    }

    /// Whether every published product carries a current measurement; for a longer trail,
    /// whether that holds for every entry.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.entries.iter().all(|entry| entry.records.is_complete())
    }
}

impl fmt::Display for Measurement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let [entry] = self.entries.as_slice()
            && self.composed.is_none()
            && entry.operation.is_none()
            && entry.design.is_none()
            && entry.treatment == ErrorTreatment::NoErrorClaim
            && entry.running.is_none()
        {
            return entry.records.write_to(f, "");
        }
        write!(
            f,
            "measurement trail of {} operations (each entry is that operation's own record; \
             the composition is not calibrated)",
            self.entries.len()
        )?;
        for entry in &self.entries {
            f.write_str("\n  ")?;
            if let Some(operation) = &entry.operation {
                write!(f, "{operation}: ")?;
            }
            entry.records.write_to(f, "  ")?;
            if let Some(design) = &entry.design {
                write!(f, "\n    design: {}", design.as_str())?;
                if let DesignMembership::Outside { observable } = design {
                    write!(f, " ({observable})")?;
                }
            }
            write!(f, "\n    incoming error: {}", entry.treatment.as_str())?;
            if let ErrorTreatment::Amplifying { factor, quantities } = &entry.treatment {
                match factor {
                    Some(factor) => write!(f, " by {factor}")?,
                    None => f.write_str(" by a factor determined at run")?,
                }
                if !quantities.is_empty() {
                    write!(f, " at {}", quantities.join(", "))?;
                }
            }
            if let Some(bound) = entry.running {
                write!(f, "\n    running bound: {}", bound.error)?;
            }
        }
        match &self.composed {
            Some(ComposedError::Bound(bound)) => write!(
                f,
                "\n  composed error: {} (exceedance {}, confidence {})",
                bound.error, bound.exceedance, bound.confidence
            )?,
            Some(ComposedError::NotReturned { reason, operation, quantity }) => {
                write!(f, "\n  composed error not returned: {reason} at {operation}")?;
                if let Some(quantity) = quantity {
                    write!(f, " ({quantity})")?;
                }
            }
            None => {}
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

    #[test]
    fn a_single_operation_is_a_trail_of_one_entry_that_reads_as_before() {
        let measurement = Measurement::of_unit("capability", "no.such.unit");
        assert_eq!(measurement.entries().len(), 1);
        let entry = &measurement.entries()[0];
        assert_eq!(entry.operation(), None);
        assert_eq!(entry.unit(), measurement.unit());
        assert_eq!(entry.products(), measurement.products());
        assert_eq!(entry.not_measured_reason(), measurement.not_measured_reason());
        assert_eq!(entry.design(), None);
        assert_eq!(entry.treatment(), &ErrorTreatment::NoErrorClaim);
        assert_eq!(measurement.composed_error(), None);
        assert_eq!(
            measurement.to_string(),
            "measurement of capability:no.such.unit: not_measured_yet"
        );
        assert_eq!(Measurement::without_unit().to_string(), "measurement: no_evidence_unit");
    }

    #[test]
    fn a_composed_trail_lists_each_operation_and_reads_its_terminal_entry() {
        let source = TrailEntry::of_unit("source", "capability", "no.such.source")
            .with_design(DesignMembership::Inside)
            .with_treatment(ErrorTreatment::NonExpansive)
            .with_running_bound(ErrorBound::new(0.02, 0.05, 0.95));
        let terminal = TrailEntry::of_unit("condition", "capability", "no.such.condition")
            .with_design(DesignMembership::Outside { observable: "sample size".to_owned() })
            .with_treatment(ErrorTreatment::Amplifying {
                factor: None,
                quantities: vec!["evidence probability".to_owned()],
            });
        let measurement = Measurement::from_entries(
            vec![source, terminal],
            Some(ComposedError::NotReturned {
                reason: ComposedErrorReason::OutsideDesign,
                operation: "condition".to_owned(),
                quantity: Some("sample size".to_owned()),
            }),
        );
        assert_eq!(measurement.entries().len(), 2);
        assert_eq!(measurement.unit(), Some("capability:no.such.condition"));
        assert_eq!(measurement.entries()[0].operation(), Some("source"));
        assert_eq!(
            measurement.entries()[0].running_bound(),
            Some(ErrorBound::new(0.02, 0.05, 0.95))
        );
        assert!(!measurement.is_measured());
        assert!(!measurement.is_complete());
        let text = measurement.to_string();
        assert!(text.contains("source: measurement of capability:no.such.source"));
        assert!(text.contains("incoming error: amplifying by a factor determined at run"));
        assert!(text.contains("design: outside (sample size)"));
        assert!(text.contains("composed error not returned: outside_design at condition"));
        assert!(text.contains("the composition is not calibrated"));
    }

    #[test]
    fn a_prepared_trail_marks_what_only_the_run_determines() {
        let entry = TrailEntry::of_unit("weight", "capability", "no.such.unit")
            .with_design(DesignMembership::DeterminedAtRun)
            .with_treatment(ErrorTreatment::Amplifying { factor: None, quantities: Vec::new() });
        assert_eq!(entry.design(), Some(&DesignMembership::DeterminedAtRun));
        assert_eq!(entry.treatment().as_str(), "amplifying");
        let measurement = Measurement::from_entries(vec![entry], None);
        assert_eq!(measurement.composed_error(), None);
        assert!(measurement.to_string().contains("determined at run"));
    }

    #[test]
    fn an_empty_trail_is_the_measurement_of_no_unit() {
        let measurement = Measurement::from_entries(Vec::new(), None);
        assert_eq!(measurement.not_measured_reason(), Some(NotMeasuredReason::NoEvidenceUnit));
        assert_eq!(measurement.entries().len(), 1);
    }
}
