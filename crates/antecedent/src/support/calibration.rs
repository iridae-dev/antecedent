//! The measurement of a result's evidence unit ([`antecedent_io_core::unit_measurement`]),
//! and the calibration state the deprecated accessors still report
//! ([`antecedent_io_core::unit_calibration`]).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

pub use antecedent_io_core::coverage_records_data::CoverageGridPoint as MeasuredGridPoint;
pub use antecedent_io_core::unit_calibration::{NOT_MEASURED, PerformanceEvidence};
pub use antecedent_io_core::unit_measurement::{
    ComposedError, ComposedErrorReason, DesignMembership, ErrorBound, ErrorTreatment, Measurement,
    MeasurementCurrency, MeasurementKind, NotMeasuredReason, ProductMeasurement, TrailEntry,
};

use super::unit::{UnitId, UnitRef};

/// What the measurement records say about the products of `unit`.
#[must_use]
pub fn unit_measurement(unit: &UnitRef) -> Measurement {
    Measurement::of_unit(unit.kind(), &unit.record_id())
}

/// The measurement of a result decided under `unit`, or of one decided under none.
#[must_use]
pub(crate) fn measurement_of(unit: Option<&UnitRef>) -> Measurement {
    unit.map_or_else(Measurement::without_unit, unit_measurement)
}

/// The measurement of the capability unit `unit`.
#[must_use]
pub(crate) fn capability_measurement(unit: UnitId) -> Measurement {
    Measurement::of_unit("capability", unit.as_str())
}

/// The measurement of a result its publisher `unit` produced live; a replayed or consumed
/// result has no publisher and so no evidence unit.
#[must_use]
pub(crate) fn publication_measurement(unit: Option<UnitId>) -> Measurement {
    unit.map_or_else(Measurement::without_unit, capability_measurement)
}

/// The measurement of the capability unit the compiled route `route` runs under, by its
/// `PlanRoute::as_str` name; a route bound to no unit has none.
#[must_use]
pub(crate) fn route_measurement(route: &str) -> Measurement {
    super::units_generated::unit_of(route)
        .map_or_else(Measurement::without_unit, capability_measurement)
}

/// The calibration state of `unit`.
#[must_use]
pub fn unit_calibration(unit: &UnitRef) -> &'static str {
    antecedent_io_core::unit_calibration::unit(unit.kind(), &unit.record_id())
}

/// The current performance evidence for this unit's declared product.
#[must_use]
pub fn unit_performance_evidence(unit: &UnitRef) -> PerformanceEvidence {
    antecedent_io_core::unit_calibration::unqualified_performance_evidence(
        unit.kind(),
        &unit.record_id(),
    )
}

/// The calibration state of the capability unit `id`.
#[must_use]
pub(crate) fn capability_calibration(id: &str) -> &'static str {
    antecedent_io_core::unit_calibration::capability(id)
}

/// The calibration state of the capability unit the compiled route `route` runs under, by its
/// `PlanRoute::as_str` name; `not_measured` for a route that runs under no capability unit.
#[must_use]
pub(crate) fn route_calibration(route: &str) -> &'static str {
    super::units_generated::unit_of(route)
        .map_or(super::NOT_MEASURED, |unit| capability_calibration(unit.as_str()))
}
