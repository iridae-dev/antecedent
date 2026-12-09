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
//! * The discretized linear-Gaussian bridge of a three-variable chain at four equal-probability
//!   levels against the closed-form quartile grid of each Gaussian marginal, and its compiled
//!   contrast against the discretized law written out here from normal cell probabilities.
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
        .derive_in(
            &posterior_table(&source),
            None,
            21,
            &antecedent_core::ExecutionContext::for_tests(0),
        )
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
            .derive_in(
                &posterior_table(&source),
                None,
                21,
                &antecedent_core::ExecutionContext::for_tests(0),
            )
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
    let mut sorted = mapped.clone();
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
        .derive_with_standard_error_in(
            &source,
            Some(se),
            &antecedent_core::ExecutionContext::for_tests(0),
        )
        .expect("derived");
    let interval = result
        .bridged_interval_in(0.95, &antecedent_core::ExecutionContext::for_tests(0))
        .expect("the interval is published");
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

// -- structural.discretized_linear_gaussian_bridge ---------------------------------------------

/// The upper quartile of the standard normal, `z_0.75`.
const Z_QUARTILE: f64 = 0.674_489_750_196_081_7;

/// Standard normal density.
fn std_normal_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

/// Standard normal distribution function by Marsaglia's series
/// `1/2 + phi(x) (x + x^3/3 + x^5/(3 5) + ...)`, whose terms are all of one sign, so the
/// absolute error stays at rounding (the series stops once a term is below a unit roundoff of
/// the sum); beyond nine standard deviations the tail is below 1e-18.
fn std_normal_cdf(x: f64) -> f64 {
    if x < -9.0 {
        return 0.0;
    }
    if x > 9.0 {
        return 1.0;
    }
    let (mut sum, mut term, square) = (x, x, x * x);
    let mut odd = 1.0;
    loop {
        odd += 2.0;
        term *= square / odd;
        sum += term;
        if term.abs() <= f64::EPSILON * sum.abs() {
            break;
        }
    }
    0.5 + sum * std_normal_pdf(x)
}

/// Interior quartile edges and conditional cell means of `N(mean, sd^2)` at four
/// equal-probability cells: `mean + sd n (phi(z_j) - phi(z_{j+1}))` with `n = 4`.
fn quartile_grid(mean: f64, sd: f64) -> ([f64; 3], [f64; 4]) {
    let edges = [mean - sd * Z_QUARTILE, mean, mean + sd * Z_QUARTILE];
    let boundary =
        [0.0, std_normal_pdf(Z_QUARTILE), std_normal_pdf(0.0), std_normal_pdf(Z_QUARTILE), 0.0];
    let values = [0, 1, 2, 3].map(|j| mean + sd * 4.0 * (boundary[j] - boundary[j + 1]));
    (edges, values)
}

/// Probability of each of the four cells cut at `edges` under `N(mean, sigma^2)`.
fn cell_masses(edges: &[f64; 3], mean: f64, sigma: f64) -> [f64; 4] {
    let cdf = edges.map(|e| std_normal_cdf((e - mean) / sigma));
    [cdf[0], cdf[1] - cdf[0], cdf[2] - cdf[1], 1.0 - cdf[2]]
}

fn chain_descriptor(
    variable: &str,
    intercept: f64,
    sigma: f64,
    parents: &[(&str, f64)],
) -> antecedent_model::compose::MechanismDescriptor {
    use antecedent_model::compose::{
        Domain, MechanismContext, MechanismDescriptor, MechanismForm, MechanismOrigin,
        MechanismProvenance, ParentBinding,
    };
    MechanismDescriptor {
        variable: variable.into(),
        form: MechanismForm::LinearGaussian {
            intercept,
            sigma,
            coefficients: parents
                .iter()
                .map(|(name, coefficient)| ((*name).to_owned(), *coefficient))
                .collect(),
        },
        parents: parents
            .iter()
            .map(|(name, _)| ParentBinding {
                variable: (*name).to_owned(),
                units: "u".into(),
                transform: "identity".into(),
                domain: Domain::Real,
            })
            .collect(),
        conditioning_set: parents.iter().map(|(name, _)| (*name).to_owned()).collect(),
        output_units: "u".into(),
        output_transform: "identity".into(),
        output_support: Domain::Real,
        context: MechanismContext { population: "pop".into(), regime: "observational".into() },
        provenance: MechanismProvenance {
            origin: MechanismOrigin::Fitted,
            artifact_id: format!("fit:{variable}"),
            evidence_id: format!("data:{variable}"),
        },
        latents: Vec::new(),
        uncertainty: None,
    }
}

/// `X = 1 + 2 e`, `M = 0.5 + 2 X + e`, `Y = -1 + 0.5 X + 3 M + 0.5 e`.
fn gaussian_chain_spec() -> antecedent_model::compose::ComposedModelSpec {
    use antecedent_model::compose::{ComposedModelSpec, MechanismContext, PosteriorDependence};
    let mechanisms = vec![
        chain_descriptor("X", 1.0, 2.0, &[]),
        chain_descriptor("M", 0.5, 1.0, &[("X", 2.0)]),
        chain_descriptor("Y", -1.0, 0.5, &[("X", 0.5), ("M", 3.0)]),
    ];
    let mut edges = Vec::new();
    for mechanism in &mechanisms {
        for parent in &mechanism.parents {
            edges.push((parent.variable.clone(), mechanism.variable.clone()));
        }
    }
    ComposedModelSpec {
        target: MechanismContext { population: "pop".into(), regime: "observational".into() },
        mechanisms,
        edges,
        invariances: Vec::new(),
        selection_diagrams: Vec::new(),
        dependence: PosteriorDependence::Unknown,
        admit_declared_mechanisms: false,
    }
}

/// The compiled discretized linear-Gaussian bridge of the chain `X = 1 + 2 e`,
/// `M = 0.5 + 2 X + e`, `Y = -1 + 0.5 X + 3 M + 0.5 e` at four equal-probability levels has,
/// for every variable, the interior edges `mu + sd (-z, 0, z)` (`z` the upper normal quartile)
/// and cell values `mu + 4 sd (phi(z_j) - phi(z_{j+1}))` of its closed-form marginal
/// (`N(1, 4)`, `N(2.5, 17)`, `N(7, 178.25)`), to 1e-11. Its compiled top-minus-bottom contrast
/// `E[Y | do(X = x_3)] - E[Y | do(X = x_0)]` and both arm means equal, to 1e-10, the discretized
/// law written out here: `M`'s row `N(0.5 + 2 x_j, 1)` and `Y`'s row
/// `N(-1 + 0.5 x_j + 3 m_k, 0.25)` integrated over the cells by a series normal distribution
/// function independent of the library's, then summed against the cell values. The closed form
/// `0.5 + 6.5 x_j` and the computed error bound covering the discretization error are checked
/// alongside.
#[test]
fn the_compiled_discretized_bridge_equals_the_closed_form_gaussian_cell_law() {
    use antecedent::Study;
    use antecedent::analysis::discretized_composition::{
        DiscreteArm, DiscreteContrast, DiscretizationMethod, DiscretizationPlan,
    };
    let ctx = ExecutionContext::for_tests(1);
    let spec = gaussian_chain_spec();
    let variables = vec!["X".to_owned(), "M".to_owned(), "Y".to_owned()];
    let levels =
        DiscretizationPlan::uniform(DiscretizationMethod::EqualProbabilityQuantile, &variables, 4);
    let bridge = Study::compile_discretized_linear_gaussian_from_spec(&spec, &levels, &ctx)
        .expect("the bridge compiles")
        .execute(&ctx)
        .expect("the discretized bridge");
    antecedent::evidence_unit!("capability", "structural.discretized_linear_gaussian_bridge");

    // Observational marginals of the chain: Y = 0.5 + 6.5 X + 3 e_M + 0.5 e_Y.
    let marginals = [("X", 1.0, 2.0), ("M", 2.5, 17.0_f64.sqrt()), ("Y", 7.0, 178.25_f64.sqrt())];
    let mut grids = Vec::new();
    for (variable, mean, sd) in marginals {
        let (edges, values) = quartile_grid(mean, sd);
        let got_edges = bridge.cell_edges(variable).expect("edges");
        let got_values = bridge.level_values(variable).expect("values");
        assert_eq!(got_edges.len(), 3);
        assert_eq!(got_values.len(), 4);
        for (got, want) in got_edges.iter().zip(&edges).chain(got_values.iter().zip(&values)) {
            assert!((got - want).abs() <= 1e-11, "{variable}: {got} vs {want}");
        }
        grids.push((edges, values));
    }
    let (x_values, (m_edges, m_values), (y_edges, y_values)) = (grids[0].1, grids[1], grids[2]);

    // E[Y | do(X = x_j)] in the discretized law.
    let arm_mean = |j: usize| -> f64 {
        let x = x_values[j];
        let m_masses = cell_masses(&m_edges, 0.5 + 2.0 * x, 1.0);
        m_masses
            .iter()
            .zip(&m_values)
            .map(|(p_m, m)| {
                let y_masses = cell_masses(&y_edges, -1.0 + 0.5 * x + 3.0 * m, 0.5);
                p_m * y_masses.iter().zip(&y_values).map(|(p_y, y)| p_y * y).sum::<f64>()
            })
            .sum()
    };
    let contrast = DiscreteContrast {
        outcome: "Y".into(),
        arms: vec![
            DiscreteArm { weight: 1.0, interventions: vec![("X".into(), 3)] },
            DiscreteArm { weight: -1.0, interventions: vec![("X".into(), 0)] },
        ],
    };
    let published = Study::compile_discretized_mean_contrast(&bridge, &contrast, &ctx)
        .expect("the contrast compiles")
        .execute(&ctx)
        .expect("the discretized contrast");
    let (top, bottom) = (arm_mean(3), arm_mean(0));
    assert_eq!(published.arms.len(), 2);
    for (arm, (j, hand)) in published.arms.iter().zip([(3, top), (0, bottom)]) {
        assert!((arm.discretized_mean - hand).abs() <= 1e-10, "{} vs {hand}", arm.discretized_mean);
        assert!((arm.closed_form_mean - (0.5 + 6.5 * x_values[j])).abs() <= 1e-10);
    }
    assert!(
        (published.value - (top - bottom)).abs() <= 1e-10,
        "{} vs {}",
        published.value,
        top - bottom
    );
    assert!((published.closed_form - 6.5 * (x_values[3] - x_values[0])).abs() <= 1e-10);
    assert!((top - bottom - published.closed_form).abs() <= published.error_bound + 1e-10);
}
