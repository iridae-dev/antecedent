//! The calibration key of a composed interval, and its resolution against the
//! shipped coverage records.
//!
//! A composed interval is supported only by a coverage record the registry
//! holds for exactly its composed coordinate and construction. The caller
//! supplies no record: the key is derived from the sealed claim, and the
//! resolver answers whether a currently attesting record governs it. The
//! calibration harness binds the same key, so a record describes exactly the
//! construction a claim reports.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_contract::PropagationDependence;
use antecedent_core::CalibrationBasis;
use antecedent_io::calibration::{
    CalibrationBasisWire, CalibrationKeyWire, CalibrationScopeWire, calibration_slot,
};

/// Query axis of every composed-interval record.
pub const COMPOSED_QUERY: &str = "ComposedQuantity";
/// Nominal level the composed constructions are measured at.
pub const COMPOSED_LEVEL: f64 = 0.95;

/// The stable label of a dependence declaration in the calibration key.
#[must_use]
pub fn dependence_label(dependence: &PropagationDependence) -> &'static str {
    match dependence {
        PropagationDependence::DeclaredIndependent => "declared_independent_distinct_evidence",
        PropagationDependence::Covariance { .. } => "supplied_covariance",
        PropagationDependence::AlignedJointLaw => "aligned_joint_law",
        _ => "other",
    }
}

/// The calibration key of a composed interval: the coordinate (operation,
/// route and input roles) is the functional, the route the estimator and the
/// construction the interval method. `evidence_rows` is the declared sample
/// size of the least-supported input's evidence.
#[must_use]
pub fn composed_basis(
    coordinate_id: &str,
    route: &str,
    dependence: &PropagationDependence,
    construction: &str,
    evidence_rows: u64,
) -> CalibrationBasis {
    let a = |text: &str| Arc::<str>::from(text);
    CalibrationBasis::new(
        [
            a(COMPOSED_QUERY),
            a("NotApplicable"),
            a("fixed"),
            a("composed_estimates"),
            a("Frequentist"),
            a(&format!("joint_law.{route}")),
            a(construction),
            a(""),
            a(dependence_label(dependence)),
            a(""),
            a(coordinate_id),
        ],
        COMPOSED_LEVEL,
        a("point"),
        evidence_rows,
        None,
        None,
        0.0,
    )
    .with_validation("not_applicable")
}

/// What the registry says about a composed key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Resolution {
    /// No record measured this construction at this level and size.
    NoRecord,
    /// A record matches but does not attest (boundary, outside its range or
    /// no longer current): its identity and the reason.
    NotAttesting {
        /// Record identity.
        record_id: String,
        /// Why it does not attest.
        reason: String,
    },
    /// A currently attesting record governs the key.
    Calibrated {
        /// Record identity.
        record_id: String,
    },
}

/// The calibration slot of a composed key against the shipped records.
#[must_use]
pub fn slot(basis: &CalibrationBasis) -> antecedent_io::contract_section::CalibrationSlotWire {
    calibration_slot(&wire_of(basis))
}

pub(crate) fn slot_for(
    owner: &str,
    basis: &CalibrationBasis,
) -> antecedent_io::contract_section::CalibrationSlotWire {
    antecedent_io::calibration::capability_interval_slot(owner, &wire_of(basis))
}

fn wire_of(basis: &CalibrationBasis) -> CalibrationBasisWire {
    CalibrationBasisWire {
        key: CalibrationKeyWire {
            validation: basis.validation.to_string(),
            query: basis.query.to_string(),
            graph_class: basis.graph_class.to_string(),
            structure: basis.structure.to_string(),
            modality: basis.modality.to_string(),
            inference: basis.inference.to_string(),
            estimator: basis.estimator.to_string(),
            interval_method: basis.interval_method.to_string(),
            se_kind: basis.se_kind.to_string(),
            dependence: basis.dependence.to_string(),
            posterior: basis.posterior.to_string(),
            functional: basis.functional.to_string(),
            level: basis.level,
            identification: basis.identification.to_string(),
        },
        scope: CalibrationScopeWire {
            row_count: basis.row_count,
            replicates_ok: basis.replicates_ok,
            posterior_draws: basis.posterior_draws,
            unidentified_mass: basis.unidentified_mass,
        },
    }
}

/// Resolve a key against the shipped records.
#[must_use]
pub fn resolve(basis: &CalibrationBasis) -> Resolution {
    resolution(slot(basis))
}

pub(crate) fn resolve_for(owner: &str, basis: &CalibrationBasis) -> Resolution {
    resolution(slot_for(owner, basis))
}

fn resolution(slot: antecedent_io::contract_section::CalibrationSlotWire) -> Resolution {
    match (slot.status.as_str(), slot.record_id) {
        ("calibrated", Some(record_id)) => Resolution::Calibrated { record_id },
        (_, Some(record_id)) => Resolution::NotAttesting {
            record_id,
            reason: slot.reason.unwrap_or_else(|| "record_not_attesting".to_owned()),
        },
        _ => Resolution::NoRecord,
    }
}

#[cfg(test)]
mod standing_tests {
    use super::{resolve, slot};
    use crate::analysis::joint_law_composed_basis::composed_basis;
    use antecedent_contract::PropagationDependence;

    #[test]
    fn an_unmeasured_composed_key_is_not_calibrated_at_any_row_count() {
        let small = composed_basis(
            "coordinate.unmeasured",
            "route",
            &PropagationDependence::DeclaredIndependent,
            "wald",
            100,
        );
        let large = composed_basis(
            "coordinate.unmeasured",
            "route",
            &PropagationDependence::DeclaredIndependent,
            "wald",
            100_000,
        );
        assert_ne!(slot(&small).status.as_str(), "calibrated");
        assert_eq!(resolve(&small), super::Resolution::NoRecord);
        assert_eq!(resolve(&large), super::Resolution::NoRecord);
        assert_ne!(slot(&small).basis, slot(&large).basis);
    }

    #[test]
    fn slot_and_resolve_do_not_borrow_a_shipped_record_or_a_mass() {
        use antecedent_io::calibration::{CONSTRUCTION_NOT_MEASURED, NO_INTERVAL_REPORTED};
        // This coordinate is a shipped composed-quantity record
        // (`joint_law.aligned_joint_law`, horizon block bootstrap, 80 to 320 rows).
        // `slot` and `resolve` have no publication owner, so that record does not
        // calibrate them at the measured size or past it.
        let shipped = composed_basis(
            "contrast|aligned_joint_law|estimate,estimate|horizons=1,2",
            "aligned_joint_law",
            &PropagationDependence::AlignedJointLaw,
            "horizon_block_bootstrap_fixed_b",
            80,
        );
        let past = composed_basis(
            "contrast|aligned_joint_law|estimate,estimate|horizons=1,2",
            "aligned_joint_law",
            &PropagationDependence::AlignedJointLaw,
            "horizon_block_bootstrap_fixed_b",
            100_000,
        );
        for basis in [&shipped, &past] {
            let read = slot(basis);
            assert_eq!(read.status.as_str(), "not_measured");
            assert_eq!(read.reason.as_deref(), Some(CONSTRUCTION_NOT_MEASURED));
            assert_eq!(read.record_id, None);
            assert_eq!(resolve(basis), super::Resolution::NoRecord);
        }
        // A common shift of unidentified mass does not create a record. The
        // matcher tolerance is not reached because no record is consulted.
        let mut heavy = shipped.clone();
        heavy.unidentified_mass = 1.0;
        assert_eq!(resolve(&heavy), resolve(&shipped));
        assert_eq!(slot(&heavy).status.as_str(), "not_measured");
        // No interval method is a refusal, not an unmeasured construction that
        // a later record could fill.
        let none = composed_basis(
            "contrast|aligned_joint_law|estimate,estimate|horizons=1,2",
            "aligned_joint_law",
            &PropagationDependence::AlignedJointLaw,
            "none",
            80,
        );
        let withheld = slot(&none);
        assert_eq!(withheld.status.as_str(), "not_measured");
        assert_eq!(withheld.reason.as_deref(), Some(NO_INTERVAL_REPORTED));
        assert_eq!(resolve(&none), super::Resolution::NoRecord);
        assert_ne!(resolve(&none), super::Resolution::Calibrated { record_id: String::new() });
    }
}
