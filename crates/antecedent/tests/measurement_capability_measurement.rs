//! Measurement assays for the `measurement.*` capabilities that publish a product and had no
//! source assay.
//!
//! * Pooled differential transport: six sources validated at sensitivity 0.9 and specificity
//!   0.85 exactly and a target recording 375 positives of 1000. The recorded rate is
//!   `0.9 p + 0.15 (1 - p)`, so the corrected prevalence is `(0.375 - 0.15) / 0.75 = 0.3`.
//! * Continuous SIMEX: `X ~ N(0, 1)`, `W = X + N(0, 0.25)`, `Y = 1 + 2 X + N(0, 0.25)`. The
//!   naive slope is attenuated to 1.6 and the corrected coefficient is the generating 2.
//! * Measured-exposure structure effect: a misclassified exposure, the pooled structure
//!   posterior and a kernel-weighted target population; the truth is the closed-form
//!   kernel-weighted mean of the planted modified effect `1.5 + 0.5 z` on the planted rows.
//!
//! Ignored tests run via `assurance/measurement.sh`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]
#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "small fixture sizes; each product keeps its declared law in one test"
)]

mod common;

use std::sync::Arc;

use antecedent::analysis::compiled_measurement_transport::PooledDifferentialTransportRequest;
use antecedent::analysis::continuous_measurement::{
    ContinuousCorrectionSpec, CorrectionMethod, ErrorLocation, OutcomeLink, SimexExtrapolant,
};
use antecedent::discovery::{BayesianDiscoverParams, EdgePriors, GraphPrior, SoftTiers};
use antecedent::estimate::measurement::{ExposureErrorDeclaration, ExposureMeasurement, RatePair};
use antecedent::inference::{AlphaCriterion, AlphaSelectionOptions, KernelFamily, TransportKernel};
use antecedent::measured_exposure::{MeasuredColumns, MeasuredExposureRequest};
use antecedent::{
    AverageEffectQuery, ContinuousErrorInput, DiscoverySpec, MeasurementAnalysisBinding,
    MeasurementInput, OutcomePriorSelection, RefuteSuite, Study, StudyBuilder,
    WeightedTargetDeclaration,
};
use antecedent_core::measurement_model::{
    ArmBinding, ErrorStructure, MeasurementBinding, MeasurementKind, MeasurementModel,
    MeasurementParameters, MeasurementRoute, MeasurementVariable, ParameterEvidence,
    RepresentationVersion,
};
use antecedent_core::{CausalRng, ExecutionContext, VariableId};
use antecedent_estimate::AipwAte;
use antecedent_estimate::measurement_transport_pooled::PopulationValidation;
use antecedent_prob::{
    ExternalPriorSource, ExternalPriorWeight, GaussianCoefficientPrior, PriorSet, PriorSpec,
};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts, gaussian, uniform};

const LEVEL: f64 = 0.95;

/// Score one exact fixture of `unit`'s `product` and fail it on a miss.
fn score(
    unit: &str,
    product: &'static str,
    test: &'static str,
    query: &str,
    rows: u64,
    values: &[f64],
    passed: bool,
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "known_truth", interval: "none" }, LEVEL)
            .labelled("known_truth")
            .measures("capability", unit)
            .for_product(product);
    tally.bind_validation(
        &Construction {
            query: query.into(),
            graph_class: "NotApplicable".into(),
            structure: "fixed".into(),
            modality: "tabular".into(),
            inference: "Frequentist".into(),
            estimator: String::new(),
            interval_method: "none".into(),
            se_kind: String::new(),
            dependence: "iid".into(),
            posterior: String::new(),
            functional: String::new(),
            identification: "point".into(),
            reported_level: LEVEL,
            unit: Some(format!("capability\t{unit}")),
        },
        ScopeFacts {
            row_count: rows,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values.to_vec(), passed);
    tally.assert_exact_fixture("within_the_declared_tolerance_of_the_known_truth");
}

// ---------------------------------------------------------------------------------------------
// Pooled differential transport
// ---------------------------------------------------------------------------------------------

#[doc = "antecedent-measurement-group 2318 once"]
#[doc = "antecedent-measurement-assay capability:structural.pooled_differential_transport measurement.model_contract.pooled_differential_not_measured cov.pooled_differential_prevalence.not_applicable.frequentist.none.l95.pooled_differential_prevalence_matches_the_closed_form.v2_validation_not_applicable.known_truth"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn pooled_differential_prevalence_matches_the_closed_form() {
    // Every source has 180 of 200 true positives and 170 of 200 true negatives coded right:
    // sensitivity 0.9 and specificity 0.85 with no between-population spread. The target records
    // 375 positives of 1000, the rate a prevalence of 0.3 produces under those error rates.
    let test = "pooled_differential_prevalence_matches_the_closed_form";
    let truth = (0.375 - (1.0 - 0.85)) / (0.9 + 0.85 - 1.0);
    let sources: Vec<PopulationValidation> = (0..6)
        .map(|k| PopulationValidation {
            population: format!("source-{k}"),
            true_positive: 180,
            false_negative: 20,
            true_negative: 170,
            false_positive: 30,
        })
        .collect();
    let run = antecedent::analysis::compiled_measurement_transport::CompiledPooledDifferentialTransport::compile(
        PooledDifferentialTransportRequest::new(sources, "target", 375, 1000, 4000),
    )
    .unwrap_or_else(|error| panic!("{test}: {error}"))
    .execute(&ExecutionContext::for_tests(3))
    .unwrap_or_else(|error| panic!("{test}: {error}"));
    let prevalence = run.correction.prevalence;
    let (lower, upper) = run.correction.interval;
    let passed = (prevalence - truth).abs() <= 0.03 && lower <= truth && truth <= upper;
    assert!(passed, "{test}: prevalence {prevalence} in [{lower}, {upper}] against {truth}");
    score(
        "structural.pooled_differential_transport",
        "measurement.model_contract.pooled_differential_not_measured",
        test,
        "PooledDifferentialPrevalence",
        1000,
        &[prevalence, lower, upper, truth],
        passed,
    );
}

// ---------------------------------------------------------------------------------------------
// Continuous SIMEX
// ---------------------------------------------------------------------------------------------

fn normal(rng: &mut CausalRng) -> f64 {
    let u1 = 1.0 - rng.next_f64();
    let u2 = rng.next_f64();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn scalar() -> RepresentationVersion {
    RepresentationVersion { coordinate_system_id: "scalar".into(), version: 1 }
}

fn classical_model() -> MeasurementModel {
    MeasurementModel {
        model_id: "calibration-continuous".into(),
        route: MeasurementRoute::ClassicalContinuousError,
        indicator: MeasurementVariable {
            id: "schema:indicator".into(),
            kind: MeasurementKind::NoisyMisclassified,
            units: "unit".into(),
        },
        construct: MeasurementVariable {
            id: "construct:latent".into(),
            kind: MeasurementKind::LatentScientific,
            units: "unit".into(),
        },
        binding: MeasurementBinding {
            population_id: "cohort".into(),
            regime_id: "observational".into(),
            arm: ArmBinding::AllArms,
        },
        structure: ErrorStructure::NonDifferential,
        parameters: MeasurementParameters::ClassicalError {
            error_variance: 0.25,
            error_variance_standard_error: 0.0,
            min_reliability: 0.1,
        },
        representation: scalar(),
        evidence: ParameterEvidence::Declared { declarer: "test".into() },
    }
}

#[doc = "antecedent-measurement-group 2319 once"]
#[doc = "antecedent-measurement-assay capability:design_based.continuous_simex measurement.continuous_simex.point cov.continuous_measurement_correction.not_applicable.frequentist.none.l95.simex_recovers_the_generating_slope.v2_validation_not_applicable.known_truth"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn simex_recovers_the_generating_slope() {
    // Reliability 1 / 1.25 attenuates the naive slope to 1.6; the quadratic SIMEX extrapolation
    // to the zero-error limit recovers the generating coefficient 2 within 0.15.
    let test = "simex_recovers_the_generating_slope";
    let n = 2000;
    let mut rng = CausalRng::from_seed(42);
    let (mut y, mut w) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for _ in 0..n {
        let x = normal(&mut rng);
        w.push(x + 0.5 * normal(&mut rng));
        y.push(1.0 + 2.0 * x + 0.5 * normal(&mut rng));
    }
    let ctx = ExecutionContext::for_tests(1);
    let binding = MeasurementAnalysisBinding {
        construct_id: "construct:latent".into(),
        population_id: "cohort".into(),
        regime_id: "observational".into(),
        arm_id: None,
        representation: scalar(),
        representation_mapping: None,
        assumed_structure: ErrorStructure::NonDifferential,
    };
    let prepared = StudyBuilder::measurement_model(
        classical_model(),
        binding,
        MeasurementInput::ClassicalLinear {
            outcome: y.clone(),
            regressor: w.clone(),
            covariates: Vec::new(),
            covariate_count: 0,
            replicate_counts: None,
        },
        None,
        &ctx,
    )
    .unwrap_or_else(|error| panic!("{test}: {error:?}"));
    let estimate = prepared
        .estimate_continuous(
            ContinuousErrorInput {
                outcome: y,
                regressor: w,
                covariates: Vec::new(),
                covariate_count: 0,
                replicate_values: None,
                replicate_counts: None,
                spec: ContinuousCorrectionSpec {
                    location: ErrorLocation::Treatment,
                    link: OutcomeLink::Identity,
                    method: CorrectionMethod::Simex {
                        lambdas: vec![0.5, 1.0, 1.5, 2.0],
                        replicates: 10,
                        extrapolant: SimexExtrapolant::Quadratic,
                    },
                    bootstrap_replicates: 50,
                    seed: 31,
                },
            },
            &ctx,
        )
        .unwrap_or_else(|error| panic!("{test}: {error:?}"));
    let point = estimate.point();
    let naive = estimate.naive_point().unwrap_or(f64::NAN);
    let passed = (point - 2.0).abs() < 0.15
        && (naive - 1.6).abs() < 0.1
        && &*estimate.record().functional_id
            == "linear_coefficient.simex.quadratic_extrapolation_limit";
    assert!(passed, "{test}: corrected {point}, naive {naive}");
    score(
        "design_based.continuous_simex",
        "measurement.continuous_simex.point",
        test,
        "ContinuousMeasurementCorrection",
        n as u64,
        &[point, naive],
        passed,
    );
}

// ---------------------------------------------------------------------------------------------
// Measured-exposure structure effect
// ---------------------------------------------------------------------------------------------

const ROWS: usize = 4_000;
const VALIDATION_ROWS: usize = 800;
const DRAWS: usize = 8;
const SENSITIVITY: f64 = 0.85;
const SPECIFICITY: f64 = 0.9;
/// The tolerance on the population effect, in effect units.
const TOLERANCE: f64 = 0.35;
const CENTRE: f64 = 1.0;
const BANDWIDTH: f64 = 0.6;

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn three() -> Vec<VariableId> {
    vec![v(0), v(1), v(2)]
}

fn expit(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

/// The planted modified effect.
fn tau(z: f64) -> f64 {
    1.5 + 0.5 * z
}

fn flag(value: bool) -> f64 {
    f64::from(u8::from(value))
}

struct Planted {
    z: Vec<f64>,
    recorded: Vec<bool>,
    y: Vec<f64>,
    validation: (u64, u64, u64, u64),
}

fn plant(seed: u64) -> Planted {
    let mut normal = gaussian(seed);
    let mut next = uniform(seed, 1);
    let z: Vec<f64> = (0..ROWS).map(|_| normal()).collect();
    let x: Vec<bool> = z.iter().map(|&zi| next() < expit(0.6 * zi)).collect();
    let y: Vec<f64> = (0..ROWS)
        .map(|i| 1.0 + 0.5 * z[i] + f64::from(u8::from(x[i])) * tau(z[i]) + 0.5 * normal())
        .collect();
    let recorded: Vec<bool> =
        x.iter().map(|&xi| if xi { next() < SENSITIVITY } else { next() >= SPECIFICITY }).collect();
    let (mut tp, mut fnn, mut tn, mut fp) = (0_u64, 0_u64, 0_u64, 0_u64);
    for i in 0..VALIDATION_ROWS {
        let truly = i % 2 == 0;
        let coded = if truly { next() < SENSITIVITY } else { next() >= SPECIFICITY };
        match (truly, coded) {
            (true, true) => tp += 1,
            (true, false) => fnn += 1,
            (false, false) => tn += 1,
            (false, true) => fp += 1,
        }
    }
    Planted { z, recorded, y, validation: (tp, fnn, tn, fp) }
}

fn kernel() -> TransportKernel {
    TransportKernel::new(KernelFamily::Gaussian, BANDWIDTH).unwrap()
}

fn target() -> WeightedTargetDeclaration {
    WeightedTargetDeclaration::kernel(kernel(), vec![v(0)], vec![CENTRE], None).unwrap()
}

/// The kernel-weighted mean of the planted `tau` on the rows, weights from the rows' distances.
fn closed_form_truth(planted: &Planted) -> f64 {
    let distances: Vec<f64> = planted.z.iter().map(|z| (z - CENTRE).abs()).collect();
    let weights = kernel().weights(&distances).unwrap();
    let mass: f64 = weights.iter().sum();
    weights.iter().zip(&planted.z).map(|(w, z)| w * tau(*z)).sum::<f64>() / mass
}

fn structure_params() -> BayesianDiscoverParams {
    let tiers: Vec<Arc<[VariableId]>> =
        vec![Arc::from(vec![v(0)]), Arc::from(vec![v(1)]), Arc::from(vec![v(2)])];
    let prior = GraphPrior::uniform()
        .with_edge_priors(EdgePriors::new(vec![
            (v(1), v(2), 0.5),
            (v(2), v(1), 0.02),
            (v(1), v(0), 0.02),
            (v(2), v(0), 0.02),
        ]))
        .with_soft_tiers(SoftTiers::with_log_penalty(tiers, 2.0));
    BayesianDiscoverParams { prior, ..BayesianDiscoverParams::default() }
}

fn gaussian_prior(mean: Vec<f64>, variance: Vec<f64>) -> PriorSet {
    let mut prior = PriorSet::new();
    prior.push(PriorSpec::GaussianCoefficients(GaussianCoefficientPrior {
        mean: Arc::from(mean),
        variance: Arc::from(variance),
    }));
    prior
}

fn external(id: &str, mean: [f64; 2], variance: [f64; 2]) -> ExternalPriorSource {
    ExternalPriorSource {
        id: Arc::from(id),
        prior: gaussian_prior(mean.to_vec(), variance.to_vec()),
        weight: ExternalPriorWeight::power(1.0).unwrap(),
        ess: None,
    }
}

fn prior_selection() -> OutcomePriorSelection {
    OutcomePriorSelection::new(
        vec![
            external("registry-a", [1.6, 0.7], [0.6, 0.5]),
            external("trial-b", [1.9, 0.8], [0.8, 0.6]),
        ],
        gaussian_prior(vec![0.0; 2], vec![100.0; 2]),
        vec![Arc::<str>::from("intercept"), Arc::<str>::from("coef_z")],
        AlphaSelectionOptions::new(AlphaCriterion::EmpiricalBayes),
    )
    .unwrap()
}

#[doc = "antecedent-measurement-group 2320 once"]
#[doc = "antecedent-measurement-assay capability:design_based.measured_exposure_structure_effect measurement.measured_exposure_structure_effect.point cov.measured_exposure_structure_effect.not_applicable.frequentist.none.l95.structure_pooled_effect_matches_the_kernel_weighted_truth.v2_validation_not_applicable.known_truth"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn structure_pooled_effect_matches_the_kernel_weighted_truth() {
    let test = "structure_pooled_effect_matches_the_kernel_weighted_truth";
    let (pooled, truth, unanswered) = antecedent::support::caller_thread()
        .stack_size(64 * 1024 * 1024)
        .spawn(|| {
            let planted = plant(2_026);
            let truth = closed_form_truth(&planted);
            let (tp, fnn, tn, fp) = planted.validation;
            let declaration = ExposureMeasurement::Misclassified {
                recorded: planted.recorded.clone(),
                error: ExposureErrorDeclaration::Shared(
                    RatePair::validated(tp, fnn, tn, fp).unwrap(),
                ),
                min_youden: 0.1,
            };
            let columns = MeasuredColumns::new(
                vec!["z".into(), "x".into(), "y".into()],
                vec![
                    planted.z.clone(),
                    planted.recorded.iter().copied().map(flag).collect(),
                    planted.y.clone(),
                ],
            )
            .unwrap();
            let measured = StudyBuilder::measured_exposure(
                &declaration,
                columns,
                MeasuredExposureRequest {
                    exposure: "x".into(),
                    outcome: "y".into(),
                    covariates: vec!["z".into()],
                    draws: DRAWS,
                    seed: 31,
                },
                &ExecutionContext::for_tests(31),
            )
            .unwrap();
            let spec = DiscoverySpec::exact_dag_posterior(structure_params());
            let selection = prior_selection();
            let chain = measured
                .estimate_over_structures(
                    &spec,
                    &three(),
                    &ExecutionContext::for_tests(32),
                    |table, accepted| {
                        Study::tabular(table.clone())
                            .accepted_graph_posterior(accepted.clone())
                            .estimator(AipwAte::new().with_bootstrap_replicates(0))
                            .outcome_prior_selection(selection.clone())
                            .refute(RefuteSuite::None)
                            .weighted_target(target())
                            .query(AverageEffectQuery::binary_ate(v(1), v(2)))
                            .build()?
                            .run(&ExecutionContext::for_tests(33))
                    },
                )
                .unwrap();
            (chain.effect.pooled.point, truth, chain.unanswered_mass)
        })
        .unwrap()
        .join()
        .unwrap();
    let passed = (pooled - truth).abs() < TOLERANCE && unanswered < 0.05;
    assert!(passed, "{test}: pooled {pooled} against the closed-form {truth}");
    score(
        "design_based.measured_exposure_structure_effect",
        "measurement.measured_exposure_structure_effect.point",
        test,
        "MeasuredExposureStructureEffect",
        ROWS as u64,
        &[pooled, truth, unanswered],
        passed,
    );
}
