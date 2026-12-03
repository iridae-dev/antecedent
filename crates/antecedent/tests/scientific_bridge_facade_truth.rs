//! The scientific bridge facade publishes the kernel checks' independent truths.
//!
//! * A bridge of draws prepared and derived through the facade
//!   (`PreparedScientificBridgeDistribution`) and handed to the propagation chain as a
//!   measurement-mapping stage reproduces its own bridged claim, and a downstream exponential
//!   utility is the mean of the utility of each joint draw, computed here from the mapped
//!   column, not the utility of the mean. Fixture: the source grid, uncertain affine map,
//!   declared slope-source covariance 0.02, seed 21 and chain seed 17 of
//!   `a_bridge_is_a_measurement_mapping_stage_and_a_chain_propagates_it_jointly` in
//!   `crates/antecedent-io-core/src/bridge_distribution_tests.rs`.
//! * A bridge of draws is checked against the closed-form law of `a + b X` for an exact affine
//!   map, an uncertain affine map and one with a declared slope-source covariance, on a normal
//!   source grid (mean 1, sd 0.3): exact map mean `0.5 + 2 mu` and variance `4 V` with the
//!   quantiles mapped pointwise; uncertain map mean 2.5 and variance `0.04 + 4.04 V`; with
//!   covariance `c = 0.02`, mean `2.5 + c` and variance `0.04 + 4.04 V + 2 mu b c + c^2`
//!   (`V` the source variance computed here). Monte Carlo tolerances are six standard errors
//!   on the mean and ten percent on the variance.
//! * The published interval of a Rogan-Gladen correction (and of its forward map), through
//!   `ScientificBridgeResult::bridged_interval`, has the value and the delta-method variance of
//!   the frozen exact-rational reference `typed_bridges_reference.txt` read by
//!   `rogan_gladen_inversion_and_forward_map_match_the_exact_reference_with_rate_variances`, and
//!   its endpoints are the clipped normal interval around them.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::cast_precision_loss, reason = "row counts are small integers")]

use std::sync::Arc;

use antecedent::PreparedScientificBridge;
use antecedent::analysis::propagation_chain::{
    ChainOpWire, ChainReading, ChainStageWire, ChainUnaryWire, PropagationChain, StageKind,
    TableConstruction,
};
use antecedent::analysis::scientific_bridge::PreparedScientificBridgeDistribution;
use antecedent_contract::bridge::{
    AssumptionKind, BridgeAssumption, BridgeContract, BridgeEndpoint, BridgeKind, BridgeMapping,
    BridgeScope, BridgeSource, MappingUncertainty, QuantityClass, SourceMappingDependence,
    ValueKind,
};
use antecedent_contract::dependence::DependenceStatus;
use antecedent_contract::{
    ClaimDomains, ClaimEnvelope, ClaimKind, DomainStatus, QuantityRole, ReasoningView,
    ScientificQuantity, SlotAvailability,
};
use antecedent_core::measurement_model::{
    ArmBinding, BinaryArmRates, ErrorStructure, MeasurementBinding, MeasurementKind,
    MeasurementModel, MeasurementParameters, MeasurementRoute, MeasurementVariable,
    ParameterEvidence, RepresentationVersion,
};
use antecedent_core::{ContractIdentities, ExecutionContext, SemanticDigest};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;
use antecedent_stats::normal_ppf;

const REFERENCE: &str =
    include_str!("../../antecedent-contract/tests/oracle_data/typed_bridges_reference.txt");

/// The stride of the kernel fixture's independent partner column.
const STRIDE: usize = 24_989;

fn quantity_in(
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

fn quantity(variable: &str, units: &str) -> ScientificQuantity {
    quantity_in(variable, units, "average_effect", "adults", "do(t=1)")
}

// ---------------------------------------------------------------------------
// A bridge of draws as a chain stage
// ---------------------------------------------------------------------------

fn normal_grid(rows: usize, mean: f64, sd: f64) -> Vec<f64> {
    (0..rows).map(|i| mean + sd * normal_ppf((i as f64 + 0.5) / rows as f64)).collect()
}

fn posterior_table(source: &[f64]) -> DistributionArtifact {
    let rows = source.len();
    let grid = normal_grid(rows, 0.2, 0.3);
    let partner: Vec<f64> = (0..rows).map(|i| grid[(i * STRIDE) % rows]).collect();
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::CausalFunctionalPosterior,
        &[quantity("trial:biomarker", "mmol_per_l"), quantity("trial:cost", "usd")],
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "study-1".into(),
            provider_id: "posterior.provider".into(),
            rng_id: "seed:11".into(),
            snapshot_id: "snapshot-1".into(),
            causal_contract_id: "contract-1".into(),
        },
    )
    .expect("identity");
    let mut draws = Vec::with_capacity(rows * 2);
    for (a, b) in source.iter().zip(&partner) {
        draws.push(*a);
        draws.push(*b);
    }
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [rows, 2],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::NotMeasured,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .expect("table")
}

fn uncertain_affine(covariance: f64) -> BridgeContract {
    BridgeContract {
        kind: BridgeKind::SurrogateTerminalOutcome,
        source: BridgeEndpoint {
            quantity: quantity("trial:biomarker", "mmol_per_l"),
            class: QuantityClass::SurrogateEndpoint,
        },
        target: BridgeEndpoint {
            quantity: quantity("trial:survival", "log_hazard"),
            class: QuantityClass::TerminalOutcome,
        },
        source_value: ValueKind::Posterior,
        target_value: ValueKind::Posterior,
        evidence_scope: BridgeScope { population_id: "adults".into(), regime_id: "do(t=1)".into() },
        mapping: BridgeMapping::Affine { intercept: 0.5, slope: 2.0 },
        assumptions: vec![BridgeAssumption {
            id: "validation".into(),
            kind: AssumptionKind::SurrogateValidation,
            statement: "the surrogate is validated at the trial level".into(),
            evidence: Some("meta-analysis:ckd-2024".into()),
        }],
        transport: None,
        mapping_uncertainty: Some(MappingUncertainty {
            id: "calibration-fit".into(),
            intercept_variance: 0.01,
            slope_variance: 0.04,
            intercept_slope_covariance: -0.005,
        }),
        source_dependence: Some(SourceMappingDependence::SlopeCovariance {
            covariance,
            evidence: "shared-sample".into(),
        }),
        estimand_bridge: None,
    }
}

fn near(got: f64, want: f64, tolerance: f64) {
    assert!((got - want).abs() <= tolerance, "{got} vs {want} (tolerance {tolerance})");
}

#[test]
fn a_derived_bridge_of_draws_is_a_chain_stage_whose_utility_is_the_mean_utility_of_the_joint_draws()
{
    antecedent::evidence_unit!("capability", "propagation_chain.sampling_distribution_bridge");
    let source = normal_grid(4_001, 1.0, 0.3);
    let result = PreparedScientificBridgeDistribution::prepare(uncertain_affine(0.02))
        .expect("an uncertain affine bridge of posterior draws is prepared")
        .derive(&posterior_table(&source), None, 21)
        .expect("bridge");
    let parts = result.chain_stage("terminal").expect("an affine bridge is a stage");
    assert_eq!(parts.sources.len(), 3);
    let stages = vec![
        parts.stage.clone(),
        ChainStageWire::new(
            "utility",
            StageKind::DecisionUtility,
            &["terminal"],
            ChainOpWire::unary(ChainUnaryWire::exponential_utility(1.0)),
        ),
    ];
    let draft = PropagationChain::draft(
        TableConstruction::JointDraws,
        ChainReading::Spread,
        "utility",
        parts.sources.clone(),
        stages,
    );
    let chain =
        PropagationChain::seal(draft, &ExecutionContext::for_tests(17)).expect("a supported chain");
    let stage = chain.stage("terminal").expect("stage");
    let utility = chain.answer().expect("utility");

    // The stage reproduces the bridged claim: same rows, same coefficients.
    let rows = source.len() as f64;
    // Closed form for `0.5 + b X` with slope-source covariance 0.02: mean 2.52, variance
    // 0.04 + 4.04 V + 0.08 + 0.0004 (V = 0.09 up to the grid), within Monte Carlo tolerance.
    let source_variance = population_variance(&source);
    let want_mean = 2.5 + 0.02;
    let want_variance = 0.04 + 4.04 * source_variance + 0.08 + 0.0004;
    near(stage.value("mean").unwrap(), want_mean, 6.0 * (want_variance / rows).sqrt());
    near(
        stage.value("variance").unwrap(),
        want_variance * rows / (rows - 1.0),
        0.1 * want_variance,
    );
    // The utility is the mean of the utility of each joint draw, not the utility of the mean.
    let mapped = result.bridged().mapped_column();
    let expectation: f64 = mapped.iter().map(|y| 1.0 - (-y).exp()).sum::<f64>() / rows;
    near(utility.value("mean").unwrap(), expectation, 1e-9);
    let of_the_mean = 1.0 - (-result.mean()).exp();
    assert!((expectation - of_the_mean).abs() > 1e-3, "{expectation} vs {of_the_mean}");

    // The declared dependence reaches the chain as a shared factor.
    let plan = chain.plan().expect("plan");
    let stage_plan = plan.stage("terminal").expect("stage plan");
    assert_eq!(stage_plan.sources.len(), 3);
    assert_eq!(stage_plan.dependence.as_ref().map(|d| d.status), Some(DependenceStatus::Dependent));
}

fn population_variance(values: &[f64]) -> f64 {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n
}

fn mean_of(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

#[test]
fn a_derived_bridge_of_draws_matches_the_closed_form_law_of_the_affine_map() {
    let source = normal_grid(4_001, 1.0, 0.3);
    let rows = source.len() as f64;
    let source_mean = mean_of(&source);
    let source_variance = population_variance(&source);
    let derive = |contract: BridgeContract| {
        let result = PreparedScientificBridgeDistribution::prepare(contract)
            .expect("prepared")
            .derive(&posterior_table(&source), None, 21)
            .expect("bridge");
        antecedent::evidence_unit!("capability", "propagation_chain.sampling_distribution_bridge");
        result
    };

    // Exact affine map Y = 0.5 + 2 X: mean 0.5 + 2 mu, variance 4 V, each draw and so each
    // quantile mapped pointwise.
    let mut exact_contract = uncertain_affine(0.02);
    exact_contract.mapping_uncertainty = None;
    exact_contract.source_dependence = None;
    let exact = derive(exact_contract);
    near(exact.mean(), 0.5 + 2.0 * source_mean, 1e-9);
    near(exact.variance(), 4.0 * source_variance, 1e-9);
    let mapped = exact.bridged().mapped_column();
    assert_eq!(mapped.len(), source.len());
    for (y, x) in mapped.iter().zip(&source) {
        near(*y, 0.5 + 2.0 * x, 1e-12);
    }
    // Median 0.5 + 2 (1) = 2.5 and the 97.5% point 0.5 + 2 (1 + 0.3 * 1.959964) = 3.6776.
    let mut sorted = mapped.to_vec();
    sorted.sort_by(f64::total_cmp);
    near(sorted[2_000], 2.5, 1e-9);
    near(sorted[3_900], 0.5 + 2.0 * (1.0 + 0.3 * 1.959_964), 0.02);

    // Uncertain coefficients, independent of the source: E = 2.5, and
    // Var = 0.01 + 0.04 + 4 V - 0.01 + 0.04 V = 0.04 + 4.04 V.
    // The route requires the dependence to be stated whenever the map is uncertain, so the
    // disjointness of the source estimate and the mapping evidence is declared.
    let mut independent_contract = uncertain_affine(0.02);
    independent_contract.source_dependence =
        Some(SourceMappingDependence::Independent { evidence: "disjoint-samples".into() });
    let independent = derive(independent_contract);
    let independent_variance = 0.04 + 4.04 * source_variance;
    near(independent.mean(), 2.5, 6.0 * (independent_variance / rows).sqrt());
    near(independent.variance(), independent_variance, 0.1 * independent_variance);

    // A declared slope-source covariance c adds c to the mean and 2 mu b c + c^2 to the
    // variance: 0.08 + 0.0004 here.
    let dependent = derive(uncertain_affine(0.02));
    let dependent_variance = independent_variance + 0.08 + 0.0004;
    near(dependent.mean(), 2.5 + 0.02, 6.0 * (dependent_variance / rows).sqrt());
    near(dependent.variance(), dependent_variance, 0.1 * dependent_variance);
}

// ---------------------------------------------------------------------------
// The published interval of a measurement correction
// ---------------------------------------------------------------------------

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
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

fn model(sens: f64, spec: f64, var_se: f64, var_sp: f64) -> MeasurementModel {
    MeasurementModel {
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
                sensitivity: sens,
                specificity: spec,
                sensitivity_variance: var_se,
                specificity_variance: var_sp,
            }],
            min_youden: 0.1,
        },
        representation: RepresentationVersion { coordinate_system_id: "scalar".into(), version: 1 },
        evidence: ParameterEvidence::ValidationSample {
            sample_id: "validation".into(),
            units: 400,
        },
    }
}

fn correction(
    model: MeasurementModel,
    source: (QuantityClass, ScientificQuantity),
    target: (QuantityClass, ScientificQuantity),
) -> BridgeContract {
    BridgeContract {
        kind: BridgeKind::LatentMeasuredOutcome,
        source: BridgeEndpoint { quantity: source.1, class: source.0 },
        target: BridgeEndpoint { quantity: target.1, class: target.0 },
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
        source_dependence: Some(SourceMappingDependence::Independent {
            evidence: "disjoint".into(),
        }),
        estimand_bridge: None,
    }
}

fn num(fields: &[&str], at: usize) -> f64 {
    fields[at].parse().unwrap_or_else(|_| panic!("field {at} of {fields:?}"))
}

/// The relative tolerance of the kernel check, with its absolute floor.
fn close(got: f64, want: f64, rel: f64, what: &str) {
    assert!((got - want).abs() <= rel * want.abs() + 1e-15, "{what}: got {got} want {want}");
}

/// Publish the 95% interval of the bridged value and check it against the reference value and
/// delta-method variance: the standard error is the reference's square root, and the endpoints
/// are the normal interval around the reference value clipped to [0, 1].
fn check_interval(
    contract: &BridgeContract,
    q: f64,
    se: f64,
    value: f64,
    variance: f64,
    what: &str,
) {
    let envelope = claim(q, "probability");
    let source = BridgeSource { claim: &envelope, quantity: &contract.source.quantity };
    let result = PreparedScientificBridge::prepare(contract.clone())
        .expect("a measurement correction is supported")
        .derive_with_standard_error(&source, Some(se))
        .expect("derived");
    let interval = result.bridged_interval(0.95).expect("the interval is published");
    close(interval.value, value, 1e-12, &format!("{what} value"));
    close(
        interval.standard_error * interval.standard_error,
        variance,
        1e-9,
        &format!("{what} variance"),
    );
    assert_eq!(interval.construction, "normal_delta_method_clipped");
    assert!((interval.level - 0.95).abs() < 1e-15);
    let z = 1.959_963_984_540_054;
    let sd = variance.sqrt();
    near(interval.lower, (value - z * sd).max(0.0), 1e-9);
    near(interval.upper, (value + z * sd).min(1.0), 1e-9);
}

#[test]
fn published_correction_intervals_carry_the_exact_reference_value_and_delta_variance() {
    antecedent::evidence_unit!("capability", "propagation_chain.scientific_bridge_interval");
    let rows: Vec<Vec<&str>> = REFERENCE
        .lines()
        .filter(|line| line.starts_with("correction"))
        .map(|line| line.split_whitespace().collect())
        .collect();
    assert!(rows.len() >= 4, "the frozen reference lists the correction designs");
    for f in rows {
        let name = f[1];
        let (sens, spec, vse, vsp) = (num(&f, 2), num(&f, 3), num(&f, 4), num(&f, 5));
        let (q, se) = (num(&f, 6), num(&f, 7));
        let measured =
            quantity_in("schema:flag", "probability", "prevalence", "clinic-a", "observational");
        let latent = quantity_in(
            "construct:disease",
            "probability",
            "prevalence",
            "clinic-a",
            "observational",
        );
        let backward = correction(
            model(sens, spec, vse, vsp),
            (QuantityClass::MeasuredOutcome, measured.clone()),
            (QuantityClass::LatentConstruct, latent.clone()),
        );
        check_interval(&backward, q, se, num(&f, 8), num(&f, 9), &format!("{name} inversion"));
        let forward = correction(
            model(sens, spec, vse, vsp),
            (QuantityClass::LatentConstruct, latent),
            (QuantityClass::MeasuredOutcome, measured),
        );
        check_interval(&forward, q, se, num(&f, 10), num(&f, 11), &format!("{name} forward"));
    }
}
