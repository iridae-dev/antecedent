//! Repeated-sampling coverage of the interval of a bridged value.
//!
//! The interval carries the source estimate's declared standard error through the
//! bridge's mapping together with the mapping's own estimation uncertainty. Two
//! mappings estimate something and are measured; an identity or declared affine map is
//! an exact monotone transform of the source interval and has nothing to measure.
//!
//! * `surrogate_terminal_outcome` (trial-level least-squares line): `k` validation
//!   trials with surrogate effects `x_i ~ U(0.5, 2.0)` and terminal effects
//!   `0.1 + 0.9 x_i + 0.15 e_i` (the contract treats the trial effects as exact points).
//!   A new trial has true surrogate effect `x ~ U(0.9, 1.6)`, true terminal effect
//!   `0.1 + 0.9 x + 0.15 e`, and the source claim reports `x + 0.1 z`. The scored
//!   interval is the prediction interval for that new trial's terminal effect. `k` is
//!   `grid_n(20)`: 15, 20 and 40 trials (the short-series grid of the shared harness).
//! * `latent_measured_outcome` (binary-misclassification correction): sensitivity 0.9 and
//!   specificity 0.8 estimated from `m` validation units each, `m = grid_n(200)`: 100,
//!   200 and 400; a recorded prevalence from 1000 units. The scored interval is the
//!   delta-method interval of the latent prevalence (clipped to `[0, 1]`).
//!
//! Boundaries (recorded under their own functional, never gating a route): a latent
//! prevalence of 0.02, where the corrected value sits at the edge of its parameter space
//! and the clipped interval is one-sided; and a validation set whose Youden index is
//! small is outside the measured scope and refused, so is not a coverage cell.
//!
//! The trial-level and correction cells score `construct_bridged_claim_interval`, the
//! unsupported construction, and every replicate is bound under the key it builds, the key the
//! public `bridged_claim_interval` resolves a record with. The affine cell scores the interval
//! `ScientificBridgeResult::bridged_interval` publishes, owned by `scientific_bridge.interval`;
//! the trial-refit percentile cells score the compiled route that
//! `scientific_bridge.distribution_bridges` publishes.
//!
//! Ignored tests run via `assurance/measurement.sh` (release build).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::neg_cmp_op_on_partial_ord, reason = "a NaN rate must fail the range test")]
#![allow(clippy::float_cmp, reason = "the declared level and replayed values are compared exactly")]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "bounded simulation sizes and small indices"
)]

mod common;

use std::sync::Arc;

use antecedent::PreparedScientificBridge;
use antecedent_contract::bridge::{
    AssumptionKind, BridgeAssumption, BridgeContract, BridgeEndpoint, BridgeKind, BridgeMapping,
    BridgeScope, BridgeSource, QuantityClass, TrialEffectPair, TrialLevelValidation, ValueKind,
    derive_bridged_claim,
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
use common::calibration::{
    Construction, CoverageTally, RecordKey, ScopeFacts, gaussian, grid_n, grid_seed,
    map_replicates, n_sim, stream_seed, uniform,
};

const LEVEL: f64 = 0.95;
const SOURCE_SE_TRIAL: f64 = 0.1;
const SOURCE_UNITS: usize = 1000;

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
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

fn surrogate_contract(trials: Vec<TrialEffectPair>) -> BridgeContract {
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
            min_trials: 3,
            min_r_squared: 0.3,
        }),
        assumptions: vec![BridgeAssumption {
            id: "validation".into(),
            kind: AssumptionKind::SurrogateValidation,
            statement: "the surrogate is validated at the trial level".into(),
            evidence: Some("meta-analysis:fixture".into()),
        }],
        transport: None,

        mapping_uncertainty: None,
        source_dependence: None,
        estimand_bridge: None,
    }
}

fn correction_contract(
    sensitivity: f64,
    specificity: f64,
    validation_units: u64,
) -> BridgeContract {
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
                sensitivity,
                specificity,
                sensitivity_variance: sensitivity * (1.0 - sensitivity) / validation_units as f64,
                specificity_variance: specificity * (1.0 - specificity) / validation_units as f64,
            }],
            min_youden: 0.1,
        },
        representation: RepresentationVersion { coordinate_system_id: "scalar".into(), version: 1 },
        evidence: ParameterEvidence::ValidationSample {
            sample_id: "validation-sample".into(),
            units: validation_units,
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

struct Scored {
    construction: Construction,
    scope: ScopeFacts,
    interval: (f64, f64),
    truth: f64,
}

fn score_contract(
    contract: &BridgeContract,
    source_value: f64,
    source_units: &str,
    standard_error: f64,
    truth: f64,
    functional_suffix: &str,
) -> Option<Scored> {
    let envelope = claim(source_value, source_units);
    let source = BridgeSource { claim: &envelope, quantity: &contract.source.quantity };
    let bridged = derive_bridged_claim(contract, &source).ok()?;
    let built = construct_bridged_claim_interval(&bridged, Some(standard_error), LEVEL).ok()?;
    let key = built.basis.key;
    Some(Scored {
        construction: Construction {
            query: key.query,
            graph_class: key.graph_class,
            structure: key.structure,
            modality: key.modality,
            inference: key.inference,
            estimator: key.estimator,
            interval_method: key.interval_method,
            se_kind: key.se_kind,
            dependence: key.dependence,
            posterior: key.posterior,
            functional: format!("{}{functional_suffix}", key.functional),
            identification: key.identification,
            reported_level: key.level,
            unit: None,
        },
        scope: ScopeFacts {
            row_count: built.basis.scope.row_count,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        interval: (built.interval.lower, built.interval.upper),
        truth,
    })
}

/// Score the interval the public `ScientificBridgeResult::bridged_interval` publishes.
///
/// The claim is derived through `PreparedScientificBridge` and the scored endpoints are the
/// published ones; the construction key is the basis the same derived claim builds, and the
/// published endpoints must equal that construction's, so the key names what was published.
/// The attempt is owned by `scientific_bridge.interval`, the unit that publishes it.
fn score_published_contract(
    contract: &BridgeContract,
    source_value: f64,
    source_units: &str,
    standard_error: f64,
    truth: f64,
) -> Option<Scored> {
    let envelope = claim(source_value, source_units);
    let source = BridgeSource { claim: &envelope, quantity: &contract.source.quantity };
    let result = PreparedScientificBridge::prepare(contract.clone())
        .ok()?
        .derive_with_standard_error(&source, Some(standard_error))
        .ok()?;
    let published = result.bridged_interval(LEVEL).ok()?;
    let built =
        construct_bridged_claim_interval(result.bridged(), Some(standard_error), LEVEL).ok()?;
    assert!(
        published.lower == built.interval.lower && published.upper == built.interval.upper,
        "the published interval is the construction its basis key names",
    );
    let key = built.basis.key;
    Some(Scored {
        construction: Construction {
            query: key.query,
            graph_class: key.graph_class,
            structure: key.structure,
            modality: key.modality,
            inference: key.inference,
            estimator: key.estimator,
            interval_method: key.interval_method,
            se_kind: key.se_kind,
            dependence: key.dependence,
            posterior: key.posterior,
            functional: key.functional,
            identification: key.identification,
            reported_level: key.level,
            unit: Some("capability\tscientific_bridge.interval".to_owned()),
        },
        scope: ScopeFacts {
            row_count: built.basis.scope.row_count,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        interval: (published.lower, published.upper),
        truth,
    })
}

fn trial_level_replicate(trials: usize, seed: u64) -> Option<Scored> {
    let mut noise = gaussian(seed);
    let mut unit = uniform(seed, 1);
    let (alpha, beta, tau) = (0.1, 0.9, 0.15);
    let pairs: Vec<TrialEffectPair> = (0..trials)
        .map(|_| {
            let x = 0.5 + 1.5 * unit();
            TrialEffectPair {
                surrogate_effect: x,
                terminal_effect: alpha + beta * x + tau * noise(),
            }
        })
        .collect();
    let x_true = 0.9 + 0.7 * unit();
    let theta = alpha + beta * x_true + tau * noise();
    let x_hat = x_true + SOURCE_SE_TRIAL * noise();
    score_contract(&surrogate_contract(pairs), x_hat, "mmol_per_l", SOURCE_SE_TRIAL, theta, "")
}

fn binomial(unit: &mut impl FnMut() -> f64, n: usize, p: f64) -> f64 {
    (0..n).filter(|_| unit() < p).count() as f64 / n as f64
}

fn correction_replicate(
    validation_units: usize,
    prevalence: f64,
    functional_suffix: &str,
    seed: u64,
) -> Option<Scored> {
    let (sensitivity, specificity) = (0.9_f64, 0.8_f64);
    let mut unit = uniform(seed, 2);
    let sensitivity_hat = binomial(&mut unit, validation_units, sensitivity);
    let specificity_hat = binomial(&mut unit, validation_units, specificity);
    let recorded_rate = sensitivity * prevalence + (1.0 - specificity) * (1.0 - prevalence);
    let recorded = binomial(&mut unit, SOURCE_UNITS, recorded_rate);
    let source_se = (recorded * (1.0 - recorded) / SOURCE_UNITS as f64).sqrt();
    if !(source_se > 0.0) {
        return None;
    }
    score_contract(
        &correction_contract(sensitivity_hat, specificity_hat, validation_units as u64),
        recorded,
        "probability",
        source_se,
        prevalence,
        functional_suffix,
    )
}

fn run(
    test: &'static str,
    dgp: &'static str,
    interval_method: &'static str,
    base: u64,
    replicate: impl Fn(u64) -> Option<Scored> + Sync,
    boundary: bool,
    product: Option<&'static str>,
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp, interval: interval_method }, LEVEL)
            .measures("capability", "scientific_bridge.interval");
    if let Some(product) = product {
        tally = tally.for_product(product);
    }
    let scored = map_replicates(n_sim(), |r| replicate(stream_seed(grid_seed(base), r)));
    for outcome in scored {
        match outcome {
            Some(one) => {
                tally.bind_validation(&one.construction, one.scope, "not_applicable");
                tally.record(Some(one.interval), one.truth);
            }
            None => tally.skip(),
        }
    }
    if boundary {
        tally.emit_named_boundary();
    } else {
        tally.assert();
    }
}

#[test]
#[ignore = "calibration: run only at the final measurement step"]
fn surrogate_trial_level_prediction_interval_l95() {
    let trials = grid_n(20);
    run(
        "surrogate_trial_level_prediction_interval_l95",
        "linear_trial_level_relation_residual_sd_0_15_new_trial_source_se_0_1",
        "student_t_prediction_interval",
        0x6b00_0000,
        |seed| trial_level_replicate(trials, seed),
        false,
        None,
    );
}

#[test]
#[ignore = "calibration: run only at the final measurement step"]
fn latent_measured_correction_prevalence_0_2_l95() {
    let units = grid_n(200);
    run(
        "latent_measured_correction_prevalence_0_2_l95",
        "binary_misclassification_se_0_9_sp_0_8_estimated_from_validation_sample_prevalence_0_2",
        "normal_delta_method_clipped",
        0x6c00_0000,
        |seed| correction_replicate(units, 0.2, "", seed),
        false,
        None,
    );
}

#[test]
#[ignore = "calibration: run only at the final measurement step"]
fn latent_measured_correction_prevalence_0_5_l95() {
    let units = grid_n(200);
    run(
        "latent_measured_correction_prevalence_0_5_l95",
        "binary_misclassification_se_0_9_sp_0_8_estimated_from_validation_sample_prevalence_0_5",
        "normal_delta_method_clipped",
        0x6d00_0000,
        |seed| correction_replicate(units, 0.5, "", seed),
        false,
        None,
    );
}

#[test]
#[ignore = "calibration: run only at the final measurement step"]
fn latent_measured_correction_low_prevalence_boundary_l95() {
    let units = grid_n(200);
    run(
        "latent_measured_correction_low_prevalence_boundary_l95",
        "binary_misclassification_se_0_9_sp_0_8_estimated_from_validation_sample_prevalence_0_02",
        "normal_delta_method_clipped",
        0x6e00_0000,
        |seed| correction_replicate(units, 0.02, ";boundary=low_prevalence", seed),
        true,
        None,
    );
}

// Each simulation redraws both the trial-level association and the source observations.
// Shared evidence uses the actual validation trials for both fits. In the independent
// study the source distribution has a different center and an independent random stream.
fn score_trial_bootstrap(shared: bool, n: usize, seed: u64) -> Option<Scored> {
    use antecedent_contract::bridge::SourceMappingDependence;
    use antecedent_io::bridge_trial_interval::{
        TrialBridgeExperiment, TrialBridgeReleaseDesign, TrialMeanStudy,
    };
    let mut noise = gaussian(seed);
    let mut validation = uniform(seed, 1);
    let mut external = uniform(seed, 2);
    let (intercept, slope) = (0.1, 0.9);
    let pairs = (0..n)
        .map(|_| {
            let x = 2. * validation() - 1.;
            TrialEffectPair {
                surrogate_effect: x,
                terminal_effect: intercept + slope * x + 0.35 * noise(),
            }
        })
        .collect();
    let mut contract = surrogate_contract(pairs);
    contract.source_value = ValueKind::Bootstrap;
    contract.target_value = ValueKind::Bootstrap;
    if let BridgeMapping::TrialLevelLinear(v) = &mut contract.mapping {
        v.min_r_squared = 0.;
    }
    let (study, dependence, mu) = if shared {
        (
            TrialMeanStudy::Shared,
            SourceMappingDependence::SharedTrialMean { evidence: "meta-analysis:fixture".into() },
            0.,
        )
    } else {
        let observations = (0..n).map(|_| external() - 0.25).collect();
        (
            TrialMeanStudy::Independent {
                study_id: "external".into(),
                surrogate_effects: observations,
            },
            SourceMappingDependence::Independent {
                evidence: "independently generated external source trials".into(),
            },
            0.25,
        )
    };
    contract.source_dependence = Some(dependence);
    let experiment = TrialBridgeExperiment {
        contract,
        study,
        level: LEVEL,
        replicates: 399,
        seed: stream_seed(seed, 10),
        release_design: Some(if shared {
            TrialBridgeReleaseDesign::SharedUniformGaussianV1
        } else {
            TrialBridgeReleaseDesign::IndependentShiftedUniformV1
        }),
    };
    let built = experiment.construct(&antecedent_core::ExecutionContext::for_tests(seed)).ok()?;
    let key = built.basis.key;
    Some(Scored {
        construction: Construction {
            query: key.query,
            graph_class: key.graph_class,
            structure: key.structure,
            modality: key.modality,
            inference: key.inference,
            estimator: key.estimator,
            interval_method: key.interval_method,
            se_kind: key.se_kind,
            dependence: key.dependence,
            posterior: key.posterior,
            functional: key.functional,
            identification: key.identification,
            reported_level: key.level,
            unit: None,
        },
        scope: ScopeFacts {
            row_count: built.basis.scope.row_count,
            replicates_ok: built.basis.scope.replicates_ok,
            posterior_draws: None,
            unidentified_mass: 0.,
        },
        interval: (built.endpoints[0], built.endpoints[1]),
        truth: intercept + slope * mu,
    })
}

#[test]
fn trial_bridge_scoring_binds_shared_sample_truth_and_scope() {
    for n in [40, 80, 160] {
        let scored = score_trial_bootstrap(true, n, 0x6b10_0000).unwrap();
        assert!((scored.truth - 0.1).abs() < 1e-14);
        assert_eq!(scored.construction.dependence, "shared_trial_mean");
        assert!(
            scored
                .construction
                .functional
                .starts_with("release_design=shared_uniform_gaussian_v1;")
        );
        assert_eq!(scored.scope.row_count, n as u64);
        assert_eq!(scored.scope.replicates_ok, Some(399));
        assert_eq!(scored.construction.reported_level, 0.95);
        assert!(
            scored.interval.0.is_finite()
                && scored.interval.0 < scored.interval.1
                && scored.interval.1.is_finite()
        );
    }
}

#[test]
fn trial_bridge_scoring_binds_independent_source_truth_and_scope() {
    for n in [40, 80, 160] {
        let scored = score_trial_bootstrap(false, n, 0x6b20_0000).unwrap();
        assert!((scored.truth - 0.325).abs() < 1e-14);
        assert_eq!(scored.construction.dependence, "independent_trial_mean");
        assert!(
            scored
                .construction
                .functional
                .starts_with("release_design=independent_shifted_uniform_v1;")
        );
        assert_eq!(scored.scope.row_count, n as u64);
        assert_eq!(scored.scope.replicates_ok, Some(399));
        assert_eq!(scored.construction.reported_level, 0.95);
        assert!(
            scored.interval.0.is_finite()
                && scored.interval.0 < scored.interval.1
                && scored.interval.1.is_finite()
        );
    }
}

#[doc = "antecedent-calibration-group 1834 grid"]
#[doc = "antecedent-calibration-assay capability:scientific_bridge.distribution_bridges scientific_bridge.distribution_bridges.trial_refit_interval cov.trial_bridge_percentile_interval.not_applicable.frequentist.trial_pairs_percentile_type7.l95.shared_evidence_trial_bridge_percentile_interval_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "calibration: run only at the final measurement step"]
fn shared_evidence_trial_bridge_percentile_interval_l95() {
    // The trial-refit percentile interval is published by the compiled
    // `trial_bridge_confidence_interval` route of `scientific_bridge.distribution_bridges`,
    // so this assay scores that route and credits that unit.
    let n = grid_n(80);
    run_distribution_bridge(
        "shared_evidence_trial_bridge_percentile_interval_l95",
        "paired_validation_trials_uniform_surrogate_gaussian_terminal_residual_same_sample_mean",
        "cov.trial_bridge_percentile_interval.not_applicable.frequentist.trial_pairs_percentile_type7.l95.shared_evidence_trial_bridge_percentile_interval_l95.v2_validation_not_applicable",
        0x6b10_0000,
        |seed| score_compiled_trial_bridge(true, n, seed),
    );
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

#[doc = "antecedent-calibration-group 1979 grid"]
#[doc = "antecedent-calibration-assay capability:scientific_bridge.interval scientific_bridge.interval.exact_transform cov.bridged_claim_interval.not_applicable.frequentist.normal_exact_transform.l95.affine_bridge_interval_contains_the_fixture_value.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn affine_bridge_interval_contains_the_fixture_value() {
    // The source estimate is drawn afresh in every replicate, `x ~ N(0.5, 0.05^2)` with its
    // declared standard error 0.05, so the affine image of its normal interval covers the
    // mapped truth `0.1 + 0.6 * 0.5 = 0.4` at the source interval's nominal 0.95. Scoring the
    // one fixed fixture every replicate would cover always and fail the precision ceiling.
    // The scored interval is the one `ScientificBridgeResult::bridged_interval` publishes.
    run(
        "affine_bridge_interval_contains_the_fixture_value",
        "affine_0_1_plus_0_6_x_of_0_5_se_0_05",
        "normal_exact_transform",
        0x6b30_0000,
        |seed| {
            let mut noise = gaussian(seed);
            let source = 0.5 + 0.05 * noise();
            score_published_contract(&affine_contract(), source, "probability", 0.05, 0.4)
        },
        false,
        Some("scientific_bridge.interval.exact_transform"),
    );
}

#[doc = "antecedent-calibration-group 1835 grid"]
#[doc = "antecedent-calibration-assay capability:scientific_bridge.distribution_bridges scientific_bridge.distribution_bridges.trial_refit_interval cov.trial_bridge_percentile_interval.not_applicable.frequentist.trial_pairs_percentile_type7.l95.independent_studies_trial_bridge_percentile_interval_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "calibration: run only at the final measurement step"]
fn independent_studies_trial_bridge_percentile_interval_l95() {
    // The trial-refit percentile interval is published by the compiled
    // `trial_bridge_confidence_interval` route of `scientific_bridge.distribution_bridges`,
    // so this assay scores that route and credits that unit.
    let n = grid_n(80);
    run_distribution_bridge(
        "independent_studies_trial_bridge_percentile_interval_l95",
        "validation_trials_uniform_surrogate_gaussian_terminal_residual_independent_shifted_source_mean",
        "cov.trial_bridge_percentile_interval.not_applicable.frequentist.trial_pairs_percentile_type7.l95.independent_studies_trial_bridge_percentile_interval_l95.v2_validation_not_applicable",
        0x6b20_0000,
        |seed| score_compiled_trial_bridge(false, n, seed),
    );
}

/// The same whole-trial experiment as [`score_trial_bootstrap`], reached through
/// the compiled `trial_bridge_confidence_interval` route that
/// `scientific_bridge.distribution_bridges` publishes.
fn score_compiled_trial_bridge(shared: bool, n: usize, seed: u64) -> Option<Scored> {
    use antecedent::analysis::kernel_programs::bridge_images::{
        BridgeImageRequest, BridgeImageResult, TrialBridgeExperiment, TrialBridgeReleaseDesign,
        TrialMeanStudy,
    };
    use antecedent_contract::bridge::SourceMappingDependence;
    let mut noise = gaussian(seed);
    let mut validation = uniform(seed, 1);
    let mut external = uniform(seed, 2);
    let (intercept, slope) = (0.1, 0.9);
    let pairs = (0..n)
        .map(|_| {
            let x = 2. * validation() - 1.;
            TrialEffectPair {
                surrogate_effect: x,
                terminal_effect: intercept + slope * x + 0.35 * noise(),
            }
        })
        .collect();
    let mut contract = surrogate_contract(pairs);
    contract.source_value = ValueKind::Bootstrap;
    contract.target_value = ValueKind::Bootstrap;
    if let BridgeMapping::TrialLevelLinear(v) = &mut contract.mapping {
        v.min_r_squared = 0.;
    }
    let (study, dependence, mu) = if shared {
        (
            TrialMeanStudy::Shared,
            SourceMappingDependence::SharedTrialMean { evidence: "meta-analysis:fixture".into() },
            0.,
        )
    } else {
        let observations = (0..n).map(|_| external() - 0.25).collect();
        (
            TrialMeanStudy::Independent {
                study_id: "external".into(),
                surrogate_effects: observations,
            },
            SourceMappingDependence::Independent {
                evidence: "independently generated external source trials".into(),
            },
            0.25,
        )
    };
    contract.source_dependence = Some(dependence);
    let experiment = TrialBridgeExperiment {
        contract,
        study,
        level: LEVEL,
        replicates: 399,
        seed: stream_seed(seed, 10),
        release_design: Some(if shared {
            TrialBridgeReleaseDesign::SharedUniformGaussianV1
        } else {
            TrialBridgeReleaseDesign::IndependentShiftedUniformV1
        }),
    };
    let ctx = antecedent_core::ExecutionContext::for_tests(seed);
    let request = BridgeImageRequest::TrialConfidence(Box::new(experiment));
    let program = antecedent::Study::compile_bridge_image(request, &ctx).ok()?;
    // `execute` publishes `scientific_bridge.distribution_bridges` and annotates the interval
    // with the coverage record of its design; calibration never withholds it.
    let result = program.execute(&ctx).ok()?;
    let BridgeImageResult::TrialConfidence(result) = result else {
        return None;
    };
    let built = result.interval;
    let key = built.basis.key;
    Some(Scored {
        construction: Construction {
            query: key.query,
            graph_class: key.graph_class,
            structure: key.structure,
            modality: key.modality,
            inference: key.inference,
            estimator: key.estimator,
            interval_method: key.interval_method,
            se_kind: key.se_kind,
            dependence: key.dependence,
            posterior: key.posterior,
            functional: key.functional,
            identification: key.identification,
            reported_level: key.level,
            unit: Some("capability\tscientific_bridge.distribution_bridges".to_owned()),
        },
        scope: ScopeFacts {
            row_count: built.basis.scope.row_count,
            replicates_ok: built.basis.scope.replicates_ok,
            posterior_draws: None,
            unidentified_mass: 0.,
        },
        interval: (built.endpoints[0], built.endpoints[1]),
        truth: intercept + slope * mu,
    })
}

fn run_distribution_bridge(
    test: &'static str,
    dgp: &'static str,
    cov: &str,
    base: u64,
    replicate: impl Fn(u64) -> Option<Scored> + Sync,
) {
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp, interval: "trial_pairs_percentile_type7" },
        LEVEL,
    )
    .measures("capability", "scientific_bridge.distribution_bridges")
    .for_product("scientific_bridge.distribution_bridges.trial_refit_interval");
    let scored = map_replicates(n_sim(), |r| replicate(stream_seed(grid_seed(base), r)));
    for outcome in scored {
        match outcome {
            Some(one) => {
                tally.bind_validation(&one.construction, one.scope, "not_applicable");
                tally.record(Some(one.interval), one.truth);
            }
            None => tally.skip(),
        }
    }
    if let Some(id) = tally.record_id() {
        assert_eq!(id, cov);
    }
    tally.assert();
}

#[doc = "antecedent-calibration-group 2296 grid"]
#[doc = "antecedent-calibration-assay capability:scientific_bridge.distribution_bridges scientific_bridge.distribution_bridges.trial_refit_interval cov.trial_bridge_percentile_interval.not_applicable.frequentist.trial_pairs_percentile_type7.l95.shared_evidence_compiled_trial_bridge_interval_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn shared_evidence_compiled_trial_bridge_interval_l95() {
    let n = grid_n(80);
    run_distribution_bridge(
        "shared_evidence_compiled_trial_bridge_interval_l95",
        "paired_validation_trials_uniform_surrogate_gaussian_terminal_residual_same_sample_mean",
        "cov.trial_bridge_percentile_interval.not_applicable.frequentist.trial_pairs_percentile_type7.l95.shared_evidence_compiled_trial_bridge_interval_l95.v2_validation_not_applicable",
        0x6b14_0000,
        |seed| score_compiled_trial_bridge(true, n, seed),
    );
}

#[doc = "antecedent-calibration-group 2297 grid"]
#[doc = "antecedent-calibration-assay capability:scientific_bridge.distribution_bridges scientific_bridge.distribution_bridges.trial_refit_interval cov.trial_bridge_percentile_interval.not_applicable.frequentist.trial_pairs_percentile_type7.l95.independent_studies_compiled_trial_bridge_interval_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn independent_studies_compiled_trial_bridge_interval_l95() {
    let n = grid_n(80);
    run_distribution_bridge(
        "independent_studies_compiled_trial_bridge_interval_l95",
        "validation_trials_uniform_surrogate_gaussian_terminal_residual_independent_shifted_source_mean",
        "cov.trial_bridge_percentile_interval.not_applicable.frequentist.trial_pairs_percentile_type7.l95.independent_studies_compiled_trial_bridge_interval_l95.v2_validation_not_applicable",
        0x6b24_0000,
        |seed| score_compiled_trial_bridge(false, n, seed),
    );
}
