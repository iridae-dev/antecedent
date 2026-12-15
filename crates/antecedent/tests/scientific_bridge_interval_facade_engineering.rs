//! Engineering tests of the surface `scientific_bridge_interval_facade.rs` covers. `scientific_bridge_interval_facade.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::{PreparedScientificBridge, ScientificBridgeRefusal};
use antecedent_contract::bridge::{
    AssumptionKind, BridgeAssumption, BridgeContract, BridgeEndpoint, BridgeKind, BridgeMapping,
    BridgeScope, BridgeSource, QuantityClass, TrialEffectPair, TrialLevelValidation, ValueKind,
};
use antecedent_contract::{
    ClaimDomains, ClaimEnvelope, ClaimKind, DomainStatus, QuantityRole, ReasoningView,
    ScientificQuantity, SlotAvailability,
};
use antecedent_core::measurement_model::{
    ArmBinding, BinaryArmRates, ErrorStructure, MeasurementBinding, MeasurementKind,
    MeasurementModel, MeasurementParameters, MeasurementRoute, MeasurementVariable,
    ParameterEvidence, RepresentationVersion,
};
use antecedent_core::{ContractIdentities, SemanticDigest};
use antecedent_io::bridge_interval::construct_bridged_claim_interval;
use antecedent_io_core::contract_section::CalibrationStatus;

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

fn close(left: f64, right: f64, tolerance: f64) -> bool {
    (left - right).abs() <= tolerance
}

fn quantity(
    variable: &str,
    units: &str,
    functional: &str,
    population: &str,
    regime: &str,
) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: units.into(),
        population_id: population.into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: functional.into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn claim(value: f64, units: &str) -> ClaimEnvelope {
    ClaimEnvelope::new(
        digest(1),
        ContractIdentities::new(
            digest(10),
            digest(11),
            Some(digest(12)),
            Some(digest(13)),
            digest(14),
            digest(15),
            digest(16),
        ),
        ClaimKind::Point,
        Some(value),
        Some(Arc::from(units)),
        ReasoningView::new(
            SlotAvailability::unavailable("fixture"),
            SlotAvailability::unavailable("fixture"),
            SlotAvailability::unavailable("fixture"),
            SlotAvailability::unavailable("fixture"),
        ),
        ClaimDomains::new(
            DomainStatus::Identified,
            DomainStatus::Supported,
            DomainStatus::Evaluated,
        ),
        None,
        [Arc::<str>::from("prior:p0")],
    )
}

fn surrogate_contract() -> BridgeContract {
    let trials = [(0.0, 0.1), (0.5, 0.5), (1.0, 0.9), (1.5, 1.5)]
        .into_iter()
        .map(|(surrogate_effect, terminal_effect)| TrialEffectPair {
            surrogate_effect,
            terminal_effect,
        })
        .collect();
    BridgeContract {
        kind: BridgeKind::SurrogateTerminalOutcome,
        source: BridgeEndpoint {
            quantity: quantity(
                "trial:biomarker",
                "mmol_per_l",
                "average_effect",
                "adults",
                "do(t=1)",
            ),
            class: QuantityClass::SurrogateEndpoint,
        },
        target: BridgeEndpoint {
            quantity: quantity(
                "trial:survival",
                "log_hazard",
                "average_effect",
                "adults",
                "do(t=1)",
            ),
            class: QuantityClass::TerminalOutcome,
        },
        source_value: ValueKind::Mean,
        target_value: ValueKind::Mean,
        evidence_scope: BridgeScope { population_id: "adults".into(), regime_id: "do(t=1)".into() },
        mapping: BridgeMapping::TrialLevelLinear(TrialLevelValidation {
            trials,
            min_trials: 4,
            min_r_squared: 0.9,
        }),
        assumptions: vec![BridgeAssumption {
            id: "validation".into(),
            kind: AssumptionKind::SurrogateValidation,
            statement: "the surrogate is validated at the trial level".into(),
            evidence: Some("meta-analysis:ckd-2024".into()),
        }],
        transport: None,

        mapping_uncertainty: None,
        source_dependence: None,
        estimand_bridge: None,
    }
}

fn affine_contract() -> BridgeContract {
    BridgeContract {
        kind: BridgeKind::PreferenceRealizedBehavior,
        source: BridgeEndpoint {
            quantity: quantity("survey:intent", "probability", "uptake", "panel", "observational"),
            class: QuantityClass::StatedPreference,
        },
        target: BridgeEndpoint {
            quantity: quantity(
                "behavior:uptake",
                "probability",
                "uptake",
                "panel",
                "observational",
            ),
            class: QuantityClass::RealizedBehavior,
        },
        source_value: ValueKind::Mean,
        target_value: ValueKind::Mean,
        evidence_scope: BridgeScope {
            population_id: "panel".into(),
            regime_id: "observational".into(),
        },
        mapping: BridgeMapping::Affine { intercept: 0.1, slope: 0.6 },
        assumptions: vec![BridgeAssumption {
            id: "linkage".into(),
            kind: AssumptionKind::BehavioralLinkage,
            statement: "stated intent maps to uptake by the declared line".into(),
            evidence: Some("linkage-study:2023".into()),
        }],
        transport: None,

        mapping_uncertainty: None,
        source_dependence: None,
        estimand_bridge: None,
    }
}

fn correction_contract() -> BridgeContract {
    let model = MeasurementModel {
        model_id: "screening-flag".into(),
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
            population_id: "clinic-a".into(),
            regime_id: "observational".into(),
            arm: ArmBinding::AllArms,
        },
        structure: ErrorStructure::NonDifferential,
        parameters: MeasurementParameters::Binary {
            rates: vec![BinaryArmRates {
                arm_id: None,
                sensitivity: 0.9,
                specificity: 0.8,
                sensitivity_variance: 0.0004,
                specificity_variance: 0.0004,
            }],
            min_youden: 0.1,
        },
        representation: RepresentationVersion { coordinate_system_id: "scalar".into(), version: 1 },
        evidence: ParameterEvidence::ValidationSample {
            sample_id: "validation-sample".into(),
            units: 400,
        },
    };
    BridgeContract {
        kind: BridgeKind::LatentMeasuredOutcome,
        source: BridgeEndpoint {
            quantity: quantity(
                "schema:flag",
                "probability",
                "prevalence",
                "clinic-a",
                "observational",
            ),
            class: QuantityClass::MeasuredOutcome,
        },
        target: BridgeEndpoint {
            quantity: quantity(
                "construct:disease",
                "probability",
                "prevalence",
                "clinic-a",
                "observational",
            ),
            class: QuantityClass::LatentConstruct,
        },
        source_value: ValueKind::Mean,
        target_value: ValueKind::Mean,
        evidence_scope: BridgeScope {
            population_id: "clinic-a".into(),
            regime_id: "observational".into(),
        },
        assumptions: vec![BridgeAssumption::for_measurement_model("flag-model", &model)],
        mapping: BridgeMapping::MeasurementCorrection(Box::new(model)),
        transport: None,

        mapping_uncertainty: None,
        source_dependence: None,
        estimand_bridge: None,
    }
}

fn derive(
    contract: &BridgeContract,
    value: f64,
    units: &str,
    standard_error: Option<f64>,
) -> antecedent::analysis::scientific_bridge::ScientificBridgeResult {
    let envelope = claim(value, units);
    let source = BridgeSource { claim: &envelope, quantity: &contract.source.quantity };
    PreparedScientificBridge::prepare(contract.clone())
        .expect("supported")
        .derive_with_standard_error_in(
            &source,
            standard_error,
            &antecedent_core::ExecutionContext::for_tests(0),
        )
        .expect("derived")
}

fn refusal(
    result: Result<impl std::fmt::Debug, ScientificBridgeRefusal>,
) -> ScientificBridgeRefusal {
    result.expect_err("the request must be refused")
}

#[test]
fn a_trial_level_prediction_interval_matches_the_hand_computed_variance_and_t_quantile() {
    let contract = surrogate_contract();
    let result = derive(&contract, 0.8, "mmol_per_l", Some(0.1));
    let built = construct_bridged_claim_interval(result.bridged(), Some(0.1), 0.95).expect("built");
    let expected_sd = (0.006_f64 * 1.252 + 0.92_f64 * 0.92 * 0.01).sqrt();
    let half = 4.302_653 * expected_sd;
    assert!(close(built.interval.value, 0.796, 1e-12));
    assert!(
        close(built.interval.standard_error, expected_sd, 1e-9),
        "{}",
        built.interval.standard_error
    );
    assert!(close(built.interval.lower, 0.796 - half, 1e-4), "{}", built.interval.lower);
    assert!(close(built.interval.upper, 0.796 + half, 1e-4), "{}", built.interval.upper);
    assert_eq!(built.interval.degrees_of_freedom, Some(2.0));
    assert!(built.interval.coverage_record.is_empty(), "construction is not support");
    // The record's scope is the number of validation trials.
    assert_eq!(built.basis.scope.row_count, 4);
    assert_eq!(built.basis.key.estimator, "scientific_bridge_trial_level_linear");
}

#[test]
fn an_affine_map_transforms_the_declared_source_interval_exactly() {
    let contract = affine_contract();
    let result = derive(&contract, 0.5, "probability", Some(0.05));
    let interval = result
        .bridged_interval_in(0.95, &antecedent_core::ExecutionContext::for_tests(0))
        .expect("an exact transform needs no record");
    let half = 1.959_964 * 0.6 * 0.05;
    assert!(close(interval.value, 0.4, 1e-12));
    assert!(close(interval.lower, 0.4 - half, 1e-5));
    assert!(close(interval.upper, 0.4 + half, 1e-5));
    assert_eq!(interval.supported_by, "exact_transform_of_declared_source_interval");
    assert!(interval.coverage_record.is_empty());
}

#[test]
fn a_correction_propagates_the_source_and_both_rate_variances_by_the_delta_method() {
    let contract = correction_contract();
    let result = derive(&contract, 0.31, "probability", Some(0.02));
    let built =
        construct_bridged_claim_interval(result.bridged(), Some(0.02), 0.95).expect("built");
    let p = 11.0_f64 / 70.0;
    let variance = (0.02_f64 * 0.02 + p * p * 0.0004 + (1.0 - p) * (1.0 - p) * 0.0004) / 0.49;
    assert!(close(built.interval.value, p, 1e-12));
    assert!(close(built.interval.standard_error, variance.sqrt(), 1e-9));
    assert!(close(built.interval.lower, p - 1.959_964 * variance.sqrt(), 1e-5));
    assert!(close(built.interval.upper, p + 1.959_964 * variance.sqrt(), 1e-5));
    assert_eq!(built.basis.scope.row_count, 400, "the stated validation units");
}

#[test]
fn an_interval_without_the_source_standard_error_is_refused_with_its_remedy() {
    let contract = affine_contract();
    let result = derive(&contract, 0.5, "probability", None);
    let refused =
        refusal(result.bridged_interval_in(0.95, &antecedent_core::ExecutionContext::for_tests(0)));
    assert_eq!(refused.code, antecedent_core::reason_code!("required_option_missing"));
    assert_eq!(
        refused.detail,
        antecedent_core::reason_details::scientific_bridge::INTERVAL_SOURCE_UNCERTAINTY_REQUIRED
    );
    assert!(refused.remedy.is_some());
}

#[test]
fn an_unscoped_request_a_posterior_and_an_not_measured_level_stay_refused() {
    let contract = surrogate_contract();
    let result = derive(&contract, 0.8, "mmol_per_l", Some(0.1));
    assert_eq!(
        refusal(result.interval()).detail,
        antecedent_core::reason_details::scientific_bridge::INTERVAL_NOT_SUPPORTED,
        "an unscoped request"
    );
    // No record measures the trial-level construction at level 0.8: the interval is reported
    // with a calibration that is not `calibrated`.
    let reported = result
        .bridged_interval_in(0.8, &antecedent_core::ExecutionContext::for_tests(0))
        .expect("reported at a not_measured level");
    assert_ne!(reported.calibration.status, CalibrationStatus::Calibrated);
    // A level outside (0, 1) has no interval at all.
    assert_eq!(
        refusal(result.bridged_interval_in(1.5, &antecedent_core::ExecutionContext::for_tests(0)))
            .detail,
        antecedent_core::reason_details::scientific_bridge::INTERVAL_SCOPE_OUTSIDE_MEASURED
    );
}

#[test]
fn construct_refuses_an_unscoped_error_an_outside_level_and_an_unmeasured_rate_scale() {
    use antecedent_io::bridge_interval::BRIDGE_INTERVAL_MAX_RATE_SD;
    let contract = affine_contract();
    let result = derive(&contract, 0.5, "probability", Some(0.05));
    let unscoped = construct_bridged_claim_interval(result.bridged(), None, 0.95)
        .expect_err("no source standard error");
    assert_eq!(unscoped.code, antecedent_core::reason_code!("required_option_missing"));
    assert_eq!(
        unscoped.detail,
        antecedent_core::reason_details::scientific_bridge::INTERVAL_SOURCE_UNCERTAINTY_REQUIRED
    );
    let outside = construct_bridged_claim_interval(result.bridged(), Some(0.05), 1.5)
        .expect_err("level outside (0, 1)");
    assert_eq!(
        outside.detail,
        antecedent_core::reason_details::scientific_bridge::INTERVAL_SCOPE_OUTSIDE_MEASURED
    );
    let posterior =
        result.bridged().request_interval().expect_err("a posterior is not this interval");
    assert_eq!(
        posterior.detail,
        antecedent_core::reason_details::scientific_bridge::INTERVAL_NOT_SUPPORTED
    );

    let built =
        construct_bridged_claim_interval(result.bridged(), Some(0.05), 0.95).expect("built");
    assert_eq!(built.interval.calibration.status, CalibrationStatus::NotMeasured);
    assert_eq!(built.interval.calibration.reason.as_deref(), Some("not_resolved"));
    let scaled =
        construct_bridged_claim_interval(result.bridged(), Some(0.10), 0.95).expect("scaled error");
    assert_eq!(scaled.interval.calibration.status, built.interval.calibration.status);
    let width = built.interval.upper - built.interval.lower;
    let scaled_width = scaled.interval.upper - scaled.interval.lower;
    assert!(close(scaled_width, width * 2.0, 1e-9));
    assert!(construct_bridged_claim_interval(result.bridged(), Some(-0.05), 0.95).is_err());

    let correction = correction_contract();
    let inside = derive(&correction, 0.31, "probability", Some(0.02));
    let inside_built =
        construct_bridged_claim_interval(inside.bridged(), Some(0.02), 0.95).expect("inside rates");
    assert!(!inside_built.basis.key.estimator.contains("rates_outside_measured_range"));
    let mut crossed = correction_contract();
    {
        let BridgeMapping::MeasurementCorrection(model) = &mut crossed.mapping else {
            panic!("correction");
        };
        let MeasurementParameters::Binary { rates, .. } = &mut model.parameters else {
            panic!("binary");
        };
        let scale =
            (BRIDGE_INTERVAL_MAX_RATE_SD / rates[0].sensitivity_variance.sqrt()).powi(2) + 1.0;
        rates[0].sensitivity_variance *= scale;
        rates[0].specificity_variance *= scale;
        assert!(rates[0].sensitivity_variance.sqrt() > BRIDGE_INTERVAL_MAX_RATE_SD);
    }
    let assumptions = if let BridgeMapping::MeasurementCorrection(model) = &crossed.mapping {
        vec![BridgeAssumption::for_measurement_model("flag-model", model)]
    } else {
        panic!("correction");
    };
    crossed.assumptions = assumptions;
    let outside_rates = derive(&crossed, 0.31, "probability", Some(0.02));
    let outside_built = construct_bridged_claim_interval(outside_rates.bridged(), Some(0.02), 0.95)
        .expect("crossed rate scale is still an interval");
    assert!(outside_built.basis.key.estimator.contains("rates_outside_measured_range"));
    assert_ne!(outside_built.basis.key.estimator, inside_built.basis.key.estimator);
}

#[test]
fn rates_declared_without_a_validation_sample_are_outside_the_measured_scope() {
    let mut contract = correction_contract();
    if let BridgeMapping::MeasurementCorrection(model) = &mut contract.mapping {
        model.evidence = ParameterEvidence::Declared { declarer: "lab".into() };
        contract.assumptions = vec![BridgeAssumption::for_measurement_model("flag-model", model)];
    }
    let result = derive(&contract, 0.31, "probability", Some(0.02));
    let refused =
        refusal(result.bridged_interval_in(0.95, &antecedent_core::ExecutionContext::for_tests(0)));
    assert_eq!(
        refused.detail,
        antecedent_core::reason_details::scientific_bridge::INTERVAL_SCOPE_OUTSIDE_MEASURED
    );
}
