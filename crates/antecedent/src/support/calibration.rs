//! The calibration state of a result's evidence unit ([`antecedent_io_core::unit_calibration`]).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

pub use antecedent_io_core::unit_calibration::{NOT_MEASURED, PerformanceEvidence};

use super::unit::UnitRef;

/// The calibration state of `unit`.
#[must_use]
pub fn unit_calibration(unit: &UnitRef) -> &'static str {
    antecedent_io_core::unit_calibration::unit(unit.kind(), &unit.record_id())
}

/// The current performance evidence for this unit's declared product.
#[must_use]
pub fn unit_performance_evidence(unit: &UnitRef) -> PerformanceEvidence {
    antecedent_io_core::unit_calibration::performance_evidence(unit.kind(), &unit.record_id())
}

/// The calibration state of one prospective direct producer.
#[doc(hidden)]
#[must_use]
pub fn direct_unit_calibration(id: &str) -> &'static str {
    antecedent_io_core::unit_calibration::unit("direct", id)
}

/// Current performance evidence for one direct producer.
#[doc(hidden)]
#[must_use]
pub fn direct_unit_performance_evidence(id: &str) -> PerformanceEvidence {
    antecedent_io_core::unit_calibration::performance_evidence("direct", id)
}

/// The calibration state of the capability unit `id`.
#[must_use]
pub(crate) fn capability_calibration(id: &str) -> &'static str {
    antecedent_io_core::unit_calibration::capability(id)
}
