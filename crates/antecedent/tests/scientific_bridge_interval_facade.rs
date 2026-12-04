//! The interval of a bridged value: hand-computed oracles, the refusals, and the
//! absence of support where no coverage record measured the construction.
//!
//! Oracles that are not the code under test:
//!
//! * four validation trials `(0, 0.1), (0.5, 0.5), (1, 0.9), (1.5, 1.5)`: slope `0.92`,
//!   intercept `0.06`, residuals `0.04, -0.02, -0.08, 0.06`, residual variance
//!   `0.012 / 2 = 0.006`, `xbar = 0.75`, `Sxx = 1.25`. A source value `0.8` with standard
//!   error `0.1` has leverage `1/4 + 0.05^2 / 1.25 = 0.252`, variance
//!   `0.006 * 1.252 + 0.92^2 * 0.01 = 0.0159752`, so a half width of `t_{2, 0.975} sd`
//!   with `t = 4.302653`;
//! * a declared affine map `0.1 + 0.6 x` of a source value `0.5` with standard error
//!   `0.05` is `0.4 +- 1.959964 * 0.6 * 0.05`;
//! * the Rogan-Gladen correction of a recorded `0.31` under sensitivity 0.9 and
//!   specificity 0.8 is `11/70`; with source standard error `0.02` and rate variances
//!   `0.0004` the delta-method variance is
//!   `(0.0004 + (11/70)^2 0.0004 + (59/70)^2 0.0004) / 0.7^2`.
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
use antecedent_io_core::calibration::{
    CalibrationBasisWire, RECORD_NOT_ATTESTING, calibration_slot, calibration_slot_in,
    record_attests_current_code,
};
use antecedent_io_core::contract_section::{CalibrationSlotWire, CalibrationStatus};
use antecedent_io_core::coverage_records_data::{CoverageRecord, RECORDS};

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
        .derive_with_standard_error(&source, standard_error)
        .expect("derived")
}

/// A synthetic coverage record carrying the construction `basis` reports, measured over
/// `measured` rows. It exercises matching and scope independently of the shipped records,
/// which measurement earns: the explicit-table resolver treats it as attesting for test
/// purposes only and it can never publish an interval.
fn fixture_record(basis: &CalibrationBasisWire, measured: (u64, u64)) -> CoverageRecord {
    let text = |value: &str| -> &'static str { Box::leak(value.to_owned().into_boxed_str()) };
    let key = &basis.key;
    CoverageRecord {
        // A schema-2 record names its validation (and a structure other than the fixed graph)
        // in its id.
        id: text(&format!(
            "cov.bridged_claim_interval.{}.fixture{}.v2_validation_{}",
            key.interval_method,
            if matches!(key.structure.as_str(), "accepted" | "graph_posterior") {
                format!(".v2_structure_{}", key.structure)
            } else {
                String::new()
            },
            key.validation
        )),
        validation_schema: 2,
        validation: text(&key.validation),
        query: text(&key.query),
        graph_class: text(&key.graph_class),
        structure: text(&key.structure),
        modality: text(&key.modality),
        inference: text(&key.inference),
        estimator: text(&key.estimator),
        interval_method: text(&key.interval_method),
        se_kind: text(&key.se_kind),
        dependence: text(&key.dependence),
        posterior: text(&key.posterior),
        functional: text(&key.functional),
        identification: text(&key.identification),
        nominal: key.level,
        n_min: measured.0,
        n_max: measured.1,
        replicates_min: 0,
        posterior_draws_min: 0,
        unidentified_mass_max: 0.0,
        observed: key.level,
        mcse: 0.001,
        replicates: 10_000,
        boundary: false,
        grid: &[],
        confirmation: &[],
        confirmed_passing_range: None,
        dgp: "synthetic",
        test: "synthetic",
        calibration_sha: "fixture",
    }
}

// Exercise matching against a fixture record measured over `measured`; the production
// resolver and facade must then agree with the actual governing record, when the shipped
// records hold one, and otherwise report the construction not measured.
fn checked_bridge_slot(
    basis: &CalibrationBasisWire,
    expected_method: &str,
    measured: (u64, u64),
) -> CalibrationSlotWire {
    assert_eq!(basis.key.interval_method, expected_method);
    let fixture = fixture_record(basis, measured);
    let fixture_slot = calibration_slot_in(basis, &[fixture]);
    assert_eq!(fixture_slot.status, CalibrationStatus::Calibrated, "{fixture_slot:?}");
    assert_eq!(fixture_slot.record_id.as_deref(), Some(fixture.id));
    assert_eq!(fixture_slot.calibration_sha.as_deref(), Some("fixture"));
    let live = calibration_slot(basis);
    let Some(id) = live.record_id.as_deref() else {
        assert_eq!(live.status, CalibrationStatus::NotMeasured, "{live:?}");
        assert!(
            !RECORDS.iter().any(|record| record.interval_method == expected_method
                && record.estimator == basis.key.estimator),
            "a shipped record of the construction must govern it"
        );
        return live;
    };
    assert!(id.contains(expected_method), "{id}");
    let record = RECORDS.iter().find(|record| record.id == id).expect("record in snapshot");
    if record_attests_current_code(record) {
        assert_eq!(live.status, CalibrationStatus::Calibrated);
        assert!(live.calibration_sha.as_deref().is_some_and(|sha| !sha.is_empty()));
    } else {
        assert_eq!(live.status, CalibrationStatus::OutsideMeasuredScope);
        assert_eq!(live.reason.as_deref(), Some(RECORD_NOT_ATTESTING));
    }
    live
}

/// A construction no shipped record measures is reported, annotated `not_measured`;
/// calibration never refuses it.
fn assert_not_measured(
    reported: Result<antecedent_io::bridge_interval::BridgedClaimInterval, ScientificBridgeRefusal>,
) {
    let interval = reported.expect("the interval is reported whatever its calibration");
    assert!(interval.lower < interval.upper);
    assert_eq!(interval.calibration.status, CalibrationStatus::NotMeasured);
}

/// A construction whose record does not attest the current code is reported, annotated
/// `outside_measured_scope` with `coverage_record_not_attesting`; calibration never refuses it.
fn assert_not_attesting(
    reported: Result<antecedent_io::bridge_interval::BridgedClaimInterval, ScientificBridgeRefusal>,
) {
    let interval = reported.expect("the interval is reported whatever its calibration");
    assert!(interval.lower < interval.upper);
    assert_ne!(interval.calibration.status, CalibrationStatus::Calibrated);
    assert_eq!(
        interval.calibration.reason.as_deref(),
        Some(antecedent_io_core::calibration::RECORD_NOT_ATTESTING)
    );
}

/// The publication a live slot that is not calibrated allows: reported, unmeasured or not
/// attesting.
fn assert_uncalibrated(
    slot: &CalibrationSlotWire,
    reported: Result<antecedent_io::bridge_interval::BridgedClaimInterval, ScientificBridgeRefusal>,
) {
    if slot.status == CalibrationStatus::NotMeasured {
        assert_not_measured(reported);
    } else {
        assert_not_attesting(reported);
    }
}

#[test]
fn a_correction_inside_a_measured_record_is_published_bound_to_it() {
    // Rates estimated from a stated validation sample of 400 units (measured: 100 to 400),
    // Youden 0.7, rate standard errors 0.02, level 0.95.
    let contract = correction_contract();
    let result = derive(&contract, 0.31, "probability", Some(0.02));
    let built =
        construct_bridged_claim_interval(result.bridged(), Some(0.02), 0.95).expect("built");
    let slot = checked_bridge_slot(&built.basis, "normal_delta_method_clipped", (100, 400));
    let publication = result.bridged_interval(0.95);
    if slot.status != CalibrationStatus::Calibrated {
        assert_uncalibrated(&slot, publication);
        return;
    }
    let interval = publication.expect("attesting record publishes");
    assert_eq!(Some(interval.coverage_record.as_str()), slot.record_id.as_deref());
    assert_eq!(Some(interval.calibration_sha.as_str()), slot.calibration_sha.as_deref());
    let p = 11.0_f64 / 70.0;
    assert!(close(interval.value, p, 1e-12));
    assert!(interval.lower < p && p < interval.upper);
    assert_eq!(interval.supported_by, "coverage_record");
    assert!(
        interval.coverage_record.starts_with("cov.bridged_claim_interval."),
        "{}",
        interval.coverage_record
    );
    assert!(!interval.calibration_sha.is_empty());
    assert!(interval.assumptions.contains("unresolved obligations"));
}

#[test]
fn a_trial_level_prediction_interval_inside_a_measured_record_is_published_bound_to_it() {
    // Twenty validation trials (measured: 15 to 40) on a noisy line.
    let trials: Vec<TrialEffectPair> = (0..20)
        .map(|i| {
            let x = 0.5 + 1.5 * f64::from(i) / 19.0;
            TrialEffectPair {
                surrogate_effect: x,
                terminal_effect: 0.1 + 0.9 * x + 0.1 * f64::from(i).sin(),
            }
        })
        .collect();
    let mut contract = surrogate_contract();
    if let BridgeMapping::TrialLevelLinear(validation) = &mut contract.mapping {
        validation.trials = trials;
        validation.min_trials = 4;
        validation.min_r_squared = 0.5;
    }
    let result = derive(&contract, 1.2, "mmol_per_l", Some(0.1));
    let built = construct_bridged_claim_interval(result.bridged(), Some(0.1), 0.95).expect("built");
    let slot = checked_bridge_slot(&built.basis, "student_t_prediction_interval", (15, 40));
    let publication = result.bridged_interval(0.95);
    if slot.status != CalibrationStatus::Calibrated {
        assert_uncalibrated(&slot, publication);
        return;
    }
    let interval = publication.expect("attesting record publishes");
    assert_eq!(Some(interval.coverage_record.as_str()), slot.record_id.as_deref());
    assert_eq!(Some(interval.calibration_sha.as_str()), slot.calibration_sha.as_deref());
    assert!(interval.lower < interval.value && interval.value < interval.upper);
    assert_eq!(interval.mapping.as_str(), "trial_level_linear");
    assert_eq!(interval.supported_by, "coverage_record");
    assert_eq!(interval.degrees_of_freedom, Some(18.0));
    assert!(interval.coverage_record.contains("student_t_prediction_interval"));
}
