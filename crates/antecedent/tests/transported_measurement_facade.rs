//! A measurement model carried to another population under a declared invariance premise:
//! corrected prevalence against the inverted misclassification algebra, the typed receipt and
//! identity, the existing artifact of the re-bound model, fresh re-derivation, and the named
//! refusal of every unmet premise.
//!
//! Oracle. For a binary indicator with sensitivity `Se`, specificity `Sp` and observed positive
//! fraction `p*`, `pi = (p* + Sp - 1) / (Se + Sp - 1)` and its delta-method variance is
//! `(p*(1 - p*)/n + (1 - pi)^2 Var(Sp) + pi^2 Var(Se)) / (Se + Sp - 1)^2`. The carried
//! parameters are the source population's, so the transported value is that algebra at the
//! source's rates and the target's observed positives: `(0.52 + 0.8 - 1) / 0.7 = 0.32 / 0.7`
//! for `Se = 0.9`, `Sp = 0.8`, 520 of 1000; a model established for the target is used as is.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(deprecated, reason = "exercises the deprecated direct facade path")]

use antecedent::analysis::transported_measurement::{
    PopulationErrorStructure, TransportBasis, transport_measurement_estimate,
};
use antecedent::{MeasurementAnalysisBinding, MeasurementInput};
use antecedent_core::ExecutionContext;
use antecedent_core::measurement_model::{
    ArmBinding, BinaryArmRates, ErrorStructure, MeasurementBinding, MeasurementKind,
    MeasurementModel, MeasurementParameters, MeasurementRoute, MeasurementVariable,
    ParameterEvidence, RepresentationVersion,
};

const EVENTS: u64 = 520;
const UNITS: u64 = 1000;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(3)
}

fn scalar() -> RepresentationVersion {
    RepresentationVersion { coordinate_system_id: "scalar".into(), version: 1 }
}

fn model(population: &str, se: f64, sp: f64) -> MeasurementModel {
    MeasurementModel {
        model_id: format!("screen-{population}"),
        route: MeasurementRoute::BinaryMisclassification,
        indicator: MeasurementVariable {
            id: "schema:flag".into(),
            kind: MeasurementKind::NoisyMisclassified,
            units: "binary".into(),
        },
        construct: MeasurementVariable {
            id: "construct:disease".into(),
            kind: MeasurementKind::LatentScientific,
            units: "binary".into(),
        },
        binding: MeasurementBinding {
            population_id: population.into(),
            regime_id: "observational".into(),
            arm: ArmBinding::AllArms,
        },
        structure: ErrorStructure::NonDifferential,
        parameters: MeasurementParameters::Binary {
            rates: vec![BinaryArmRates {
                arm_id: None,
                sensitivity: se,
                specificity: sp,
                sensitivity_variance: 1e-4,
                specificity_variance: 4e-4,
            }],
            min_youden: 0.1,
        },
        representation: scalar(),
        evidence: ParameterEvidence::ValidationSample {
            sample_id: format!("val-{population}"),
            units: 500,
        },
    }
}

fn binding(population: &str, regime: &str) -> MeasurementAnalysisBinding {
    MeasurementAnalysisBinding {
        construct_id: "construct:disease".into(),
        population_id: population.into(),
        regime_id: regime.into(),
        arm_id: None,
        representation: scalar(),
        representation_mapping: None,
        assumed_structure: ErrorStructure::NonDifferential,
    }
}

fn data() -> MeasurementInput {
    MeasurementInput::BinaryPrevalence { events: EVENTS, total: UNITS }
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!((actual - expected).abs() < tolerance, "actual={actual}, expected={expected}");
}

#[test]
fn a_model_established_for_the_target_borrows_nothing() {
    antecedent::evidence_unit!("capability", "transport.measurement_model");
    let models = [model("clinic_a", 0.9, 0.8), model("clinic_b", 0.7, 0.95)];
    let differential = PopulationErrorStructure::Differential { declarer: "analyst".into() };
    let result = transport_measurement_estimate(
        &models,
        Some(&differential),
        binding("clinic_b", "observational"),
        data(),
        None,
        &ctx(),
    )
    .unwrap();
    close(result.point(), 0.47 / 0.65, 1e-12);
    assert!(!result.carried());
    assert!(matches!(result.receipt().basis, TransportBasis::DifferentialEstablished { .. }));
    assert!(result.assumptions().is_empty());
}
