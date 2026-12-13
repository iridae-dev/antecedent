//! Facade truth of the measurement-error capabilities: each test runs the public route a user
//! reaches (`StudyBuilder::measurement_model`, the compiled exposure-measurement programs and
//! `antecedent::analysis::compiled_measurement_transport::CompiledPooledDifferentialTransport::compile`) on the fixture of the unit's kernel check and
//! asserts the published value against the same independent truth.
//!
//! The truths are the kernels' own: the misclassification algebra
//! `p* = Se pi + (1 - Sp)(1 - pi)` and its hand delta-method variance, the closed-form
//! attenuation factor of a simulated linear model, the balanced replicate ICC, the exact class
//! summaries of a confusion model, the conjugate normal posterior of a latent regressor
//! combined by Rubin's rules, the planted case-control exposure shares, the Berkson structure
//! of calibrated probabilities, a planted detection function and a planted latent-class model.
//! Tolerances are the kernel tests'.
//!
//! The routes return plain data, so each test names its unit with `evidence_unit!`; the
//! compiled programs also name their unit in the plan view, which is asserted.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::needless_range_loop,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "simulation fixtures index parallel columns by row; counts are small"
)]

use antecedent::analysis::compiled_measurement_transport::PooledDifferentialTransportRequest;
use antecedent::analysis::kernel_programs::exposure_measurement::{
    DetectionColumns, RepeatCodings, SoftExposureColumns, SoftExposureMethod,
};
use antecedent::analysis::transported_measurement::PopulationValidation;
use antecedent::planner::PlanView;
use antecedent::{
    CategoricalTarget, MeasurementAnalysisBinding, MeasurementDetail, MeasurementEstimate,
    MeasurementInput, Study, StudyBuilder,
};
use antecedent_contract::{
    ExternalCapability, ExternalPosteriorKind, ExternalScientificObject, ExternalTrustState,
    PosteriorProviderContract, ProviderObjectIdentity, QuantityRole, ScientificQuantity,
};
use antecedent_core::measurement_model::{
    ArmBinding, BinaryArmRates, ErrorStructure, MeasurementBinding, MeasurementKind,
    MeasurementModel, MeasurementParameters, MeasurementRoute, MeasurementVariable,
    ParameterEvidence, ParameterUncertainty, PosteriorReference, RepresentationVersion,
};
use antecedent_core::{CausalRng, ExecutionContext};
use antecedent_estimate::measurement::PosteriorCombination;
use antecedent_stats::measurement_error::{
    BinaryErrorRates, DetectionAdjusted, DetectionDeclaration, DetectionFunction,
    ExposureErrorStructure, ExposureOutcomeCounts, FalsePositiveRate, LatentClassConstraints,
    LatentClassSettings, ObservedClassSummary,
};

/// The standard normal 97.5% quantile.
const Z_975: f64 = 1.959_963_984_540_054;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

fn normal(rng: &mut CausalRng) -> f64 {
    let u1 = 1.0 - rng.next_f64();
    let u2 = rng.next_f64();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn assert_plan_unit(view: &PlanView, unit: &str) {
    let support = view.unit_support().expect("the route is bound to its capability record");
    assert_eq!(support.unit(), unit);
}

/// The published Wald interval is `point -/+ z * standard_error`.
fn assert_wald(interval: (f64, f64), point: f64, se: f64) {
    let half = Z_975 * se;
    assert!(close(interval.0, point - half, 1e-9), "{interval:?}");
    assert!(close(interval.1, point + half, 1e-9), "{interval:?}");
}

// ---------------------------------------------------------------------------
// Declared measurement models (StudyBuilder::measurement_model)
// ---------------------------------------------------------------------------

fn scalar() -> RepresentationVersion {
    RepresentationVersion { coordinate_system_id: "scalar".into(), version: 1 }
}

fn binding() -> MeasurementAnalysisBinding {
    MeasurementAnalysisBinding {
        construct_id: "construct:latent".into(),
        population_id: "cohort".into(),
        regime_id: "observational".into(),
        arm_id: None,
        representation: scalar(),
        representation_mapping: None,
        assumed_structure: ErrorStructure::NonDifferential,
    }
}

fn variable(id: &str, kind: MeasurementKind) -> MeasurementVariable {
    MeasurementVariable { id: id.into(), kind, units: "unit".into() }
}

fn model(
    route: MeasurementRoute,
    indicator_kind: MeasurementKind,
    parameters: MeasurementParameters,
) -> MeasurementModel {
    MeasurementModel {
        model_id: "facade-truth-model".into(),
        route,
        indicator: variable("schema:indicator", indicator_kind),
        construct: variable("construct:latent", MeasurementKind::LatentScientific),
        binding: MeasurementBinding {
            population_id: "cohort".into(),
            regime_id: "observational".into(),
            arm: ArmBinding::AllArms,
        },
        structure: ErrorStructure::NonDifferential,
        parameters,
        representation: scalar(),
        evidence: ParameterEvidence::Declared { declarer: "test".into() },
    }
}

fn estimate(
    m: MeasurementModel,
    input: MeasurementInput,
    provider: Option<(&ExternalScientificObject, &ExternalTrustState)>,
) -> MeasurementEstimate {
    StudyBuilder::measurement_model(m, binding(), input, provider, &ctx())
        .unwrap()
        .estimate(&ctx())
        .unwrap()
}

#[test]
fn published_binary_prevalence_inverts_the_misclassification_algebra() {
    antecedent::evidence_unit!("capability", "propagation_chain.binary_misclassification");
    // pi = 0.3, Se = 0.9, Sp = 0.8: p* = 0.27 + 0.14 = 0.41.
    let m = model(
        MeasurementRoute::BinaryMisclassification,
        MeasurementKind::NoisyMisclassified,
        MeasurementParameters::Binary {
            rates: vec![BinaryArmRates {
                arm_id: None,
                sensitivity: 0.9,
                specificity: 0.8,
                sensitivity_variance: 0.0001,
                specificity_variance: 0.0004,
            }],
            min_youden: 0.1,
        },
    );
    let e = estimate(m, MeasurementInput::BinaryPrevalence { events: 410, total: 1000 }, None);
    assert!(close(e.point(), 0.3, 1e-12), "{}", e.point());
    assert!(close(e.naive_point().unwrap(), 0.41, 1e-15));
    // Hand delta method: sampling p*(1 - p*)/n plus the rate terms (1 - pi)^2 Var(Sp) and
    // pi^2 Var(Se), all over J^2 = 0.49.
    let expected = (0.41 * 0.59 / 1000.0 + 0.49 * 0.0004 + 0.09 * 0.0001) / 0.49;
    let se = e.standard_error().unwrap();
    assert!(close(se * se, expected, 1e-12), "{}", se * se);
    let rate_part = e
        .record()
        .variance_components
        .iter()
        .find(|c| c.name == "sensitivity_specificity_uncertainty")
        .unwrap();
    assert!(close(rate_part.variance, (0.49 * 0.0004 + 0.09 * 0.0001) / 0.49, 1e-12));
    assert_eq!(e.parameter_uncertainty(), ParameterUncertainty::Propagated);
    assert_eq!(e.route(), MeasurementRoute::BinaryMisclassification);
    assert_wald(e.interval(0.95).unwrap(), e.point(), se);
}

/// `X ~ N(0,1)`, `Z = 0.5 X + N(0,1)`, `W = X + N(0, 0.6)`, `Y = 1 + 2 X + 0.5 Z + N(0,1)`.
fn classical_world(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut rng = CausalRng::from_seed(seed);
    let (mut y, mut w, mut z) =
        (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    for _ in 0..n {
        let x = normal(&mut rng);
        let zi = 0.5 * x + normal(&mut rng);
        w.push(x + 0.6_f64.sqrt() * normal(&mut rng));
        y.push(1.0 + 2.0 * x + 0.5 * zi + normal(&mut rng));
        z.push(zi);
    }
    (y, w, z)
}

#[test]
fn published_classical_correction_recovers_the_coefficient_the_naive_fit_attenuates() {
    antecedent::evidence_unit!("capability", "propagation_chain.classical_measurement_error");
    let (y, w, z) = classical_world(20_000, 424_242);
    let m = model(
        MeasurementRoute::ClassicalContinuousError,
        MeasurementKind::NoisyMisclassified,
        MeasurementParameters::ClassicalError {
            error_variance: 0.6,
            error_variance_standard_error: 0.0,
            min_reliability: 0.1,
        },
    );
    let e = estimate(
        m,
        MeasurementInput::ClassicalLinear {
            outcome: y,
            regressor: w,
            covariates: z,
            covariate_count: 1,
            replicate_counts: None,
        },
        None,
    );
    // Predeclared: within 4 reported standard errors of the planted 2.
    let se = e.standard_error().unwrap();
    assert!((e.point() - 2.0).abs() < 4.0 * se, "{} se {se}", e.point());
    assert!(se < 0.08, "se {se}");
    // Closed-form attenuation: Var(X | Z) = 1 - 0.25 / 1.25 = 0.8, lambda = 0.8 / 1.4.
    let lambda = 0.8 / 1.4;
    let MeasurementDetail::Linear(effect) = e.detail() else {
        panic!("the classical route reports its linear effect");
    };
    let naive = e.naive_point().unwrap();
    let naive_se = effect.fit.naive_covariance[effect.fit.dim + 1].sqrt();
    assert!((naive - 2.0 * lambda).abs() < 4.0 * naive_se, "naive {naive}");
    assert!(close(effect.fit.reliability, lambda, 0.02), "{}", effect.fit.reliability);
    assert!((2.0 - naive) > 10.0 * naive_se);
    assert_eq!(e.route(), MeasurementRoute::ClassicalContinuousError);
    assert_eq!(e.parameter_uncertainty(), ParameterUncertainty::DeclaredExact);
}

#[test]
fn published_repeated_measurements_estimate_the_icc_and_recover_the_coefficient() {
    antecedent::evidence_unit!("capability", "propagation_chain.repeated_measurement_error");
    // X ~ N(0,1), replicates W_ij = X_i + N(0, 0.5): ICC = 1 / 1.5.
    let mut rng = CausalRng::from_seed(2024);
    let (mut y, mut counts, mut values) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..6_000 {
        let x = normal(&mut rng);
        y.push(1.0 + 1.5 * x + normal(&mut rng));
        let k = 2 + u32::from(i % 2 == 1);
        counts.push(k);
        for _ in 0..k {
            values.push(x + 0.5_f64.sqrt() * normal(&mut rng));
        }
    }
    let m = model(
        MeasurementRoute::RepeatedMeasurements,
        MeasurementKind::NoisyMisclassified,
        MeasurementParameters::Repeated { min_replicated_units: 50, min_reliability: 0.1 },
    );
    let e = estimate(
        m,
        MeasurementInput::RepeatedLinear {
            outcome: y,
            replicate_values: values,
            replicate_counts: counts,
            covariates: vec![],
            covariate_count: 0,
        },
        None,
    );
    let MeasurementDetail::Linear(effect) = e.detail() else {
        panic!("the repeated route reports its linear effect");
    };
    let components = effect.components.as_ref().unwrap();
    assert!(close(components.intraclass_correlation, 1.0 / 1.5, 0.03));
    assert!(close(components.within_variance, 0.5, 0.03));
    let se = e.standard_error().unwrap();
    assert!((e.point() - 1.5).abs() < 4.0 * se, "{} se {se}", e.point());
    assert!(e.naive_point().unwrap() < 1.5 - 5.0 * se);
    assert_eq!(e.parameter_uncertainty(), ParameterUncertainty::Propagated);
}

#[test]
fn published_categorical_inversion_recovers_proportions_and_outcome_means() {
    antecedent::evidence_unit!(
        "capability",
        "propagation_chain.probabilistic_categorical_measurement"
    );
    // Rows are the observed label, columns the true category.
    let c = [0.8, 0.1, 0.0, 0.1, 0.8, 0.2, 0.1, 0.1, 0.8];
    let pi = [0.5, 0.3, 0.2];
    let mu = [1.0, 2.0, 4.0];
    let m = model(
        MeasurementRoute::ProbabilisticCategorical,
        MeasurementKind::ProbabilisticFeatureAssignment,
        MeasurementParameters::Categorical {
            levels: vec!["low".into(), "mid".into(), "high".into()],
            confusion: c.to_vec(),
            column_counts: Some(vec![400, 400, 400]),
            max_condition: 50.0,
        },
    );
    // Exact class summaries: p*_j = sum_t C[j][t] pi_t, ybar_j = sum_t C[j][t] pi_t mu_t / p*_j.
    let n = 10_000.0;
    let classes: Vec<ObservedClassSummary> = (0..3)
        .map(|j| {
            let p: f64 = (0..3).map(|t| c[j * 3 + t] * pi[t]).sum();
            let ybar: f64 = (0..3).map(|t| c[j * 3 + t] * pi[t] * mu[t]).sum::<f64>() / p;
            ObservedClassSummary { count: (p * n).round() as u64, mean: ybar, variance: 1.0 }
        })
        .collect();
    let run = |target: CategoricalTarget| {
        estimate(
            m.clone(),
            MeasurementInput::Categorical { classes: classes.clone(), target },
            None,
        )
    };
    for (level, truth) in [("low", 0.5), ("mid", 0.3), ("high", 0.2)] {
        let e = run(CategoricalTarget::Proportion(level.into()));
        assert!(close(e.point(), truth, 1e-9), "{level}: {}", e.point());
        assert!(e.standard_error().unwrap() > 0.0);
    }
    let contrast =
        run(CategoricalTarget::OutcomeContrast { first: "high".into(), second: "low".into() });
    assert!(close(contrast.point(), 3.0, 1e-6), "{}", contrast.point());
    // The observed-label contrast is attenuated.
    assert!(contrast.naive_point().unwrap() < 2.5);
    assert!(contrast.standard_error().unwrap() > 0.0);
    assert_eq!(contrast.parameter_uncertainty(), ParameterUncertainty::Propagated);
}

fn provider_object() -> ExternalScientificObject {
    ExternalScientificObject::Posterior(PosteriorProviderContract {
        identity: ProviderObjectIdentity {
            provider_id: "vendor".into(),
            object_id: "latent-1".into(),
            version_id: "v3".into(),
            snapshot_id: "snap".into(),
            request_id: "req-1".into(),
        },
        kind: ExternalPosteriorKind::Parameter,
        quantities: vec![ScientificQuantity {
            variable_id: "construct:latent".into(),
            variable_name: "latent".into(),
            role: QuantityRole::Covariate,
            units: "unit".into(),
            population_id: "cohort".into(),
            regime_id: "observational".into(),
            horizon: 0,
            functional_id: "value".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        }],
        capabilities: vec![ExternalCapability::Sample, ExternalCapability::Mean],
    })
}

#[test]
fn published_outcome_conditioned_draws_combine_by_rubins_rules_and_recover_the_slope() {
    antecedent::evidence_unit!(
        "capability",
        "propagation_chain.external_latent_posterior_measurement"
    );
    // X ~ N(0,1), W = X + N(0,1), Y = 1 + 2 X + N(0,1); the posterior of X given (W, Y) has
    // precision 1 + 1 + 4 = 6 and mean (W + 2 (Y - 1)) / 6.
    let (n, draws) = (3_000, 30);
    let mut rng = CausalRng::from_seed(77);
    let (mut y, mut w) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for _ in 0..n {
        let x = normal(&mut rng);
        w.push(x + normal(&mut rng));
        y.push(1.0 + 2.0 * x + normal(&mut rng));
    }
    let mut conditional = vec![0.0; n * draws];
    for s in 0..draws {
        for i in 0..n {
            // The kernel fixture also draws the marginal posterior first on the same stream.
            let _marginal = w[i] / 2.0 + 0.5_f64.sqrt() * normal(&mut rng);
            let mean = (w[i] + 2.0 * (y[i] - 1.0)) / 6.0;
            conditional[s * n + i] = mean + (1.0_f64 / 6.0).sqrt() * normal(&mut rng);
        }
    }
    let m = model(
        MeasurementRoute::ExternalLatentPosterior,
        MeasurementKind::LearnedVectorRepresentation,
        MeasurementParameters::ExternalPosterior {
            reference: PosteriorReference {
                provider_id: "vendor".into(),
                object_id: "latent-1".into(),
                version_id: "v3".into(),
                snapshot_id: "snap".into(),
                request_id: "req-1".into(),
            },
            conditioned_on_outcome: true,
            min_draws: 20,
        },
    );
    let object = provider_object();
    let attested = ExternalTrustState::attest(&object, "vendor").unwrap();
    let e = estimate(
        m,
        MeasurementInput::LatentPosterior {
            outcome: y,
            draws: conditional,
            draw_count: draws,
            covariates: vec![],
            covariate_count: 0,
        },
        Some((&object, &attested)),
    );
    let MeasurementDetail::PosteriorLinear(effect) = e.detail() else {
        panic!("the posterior route reports its linear effect");
    };
    assert_eq!(effect.combination, PosteriorCombination::MultipleImputation);
    let se = e.standard_error().unwrap();
    assert!((e.point() - 2.0).abs() < 4.0 * se + 0.02, "{} se {se}", e.point());
    assert_eq!(e.parameter_uncertainty(), ParameterUncertainty::Propagated);
    let names: Vec<&str> = e.record().variance_components.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["within_imputation", "between_imputation"]);
    assert!(effect.imputations.as_ref().unwrap().between[3] > 0.0);
}

// ---------------------------------------------------------------------------
// Pooled differential transport (the measurement-model contract's publisher)
// ---------------------------------------------------------------------------

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
fn published_pooled_transport_of_invariant_sources_inverts_the_misclassification_algebra() {
    antecedent::evidence_unit!("capability", "structural.pooled_differential_transport");
    // Three sources with identical validation counts: Se about 0.9, Sp about 0.8. Identical
    // logits give a Paule-Mandel between-population variance of zero in every draw, so the
    // pooled rates are the Haldane-corrected source rates and the corrected prevalence is the
    // Rogan-Gladen inversion of the recorded share at those rates.
    let source = |population: &str| PopulationValidation {
        population: population.to_owned(),
        true_positive: 900,
        false_negative: 100,
        true_negative: 800,
        false_positive: 200,
    };
    let sources = vec![source("north"), source("south"), source("west")];
    let compiled = antecedent::analysis::compiled_measurement_transport::CompiledPooledDifferentialTransport::compile(
        PooledDifferentialTransportRequest::new(sources, "target", 4_100, 10_000, 4_000),
    )
    .unwrap();
    assert_plan_unit(&compiled.plan_view(), "structural.pooled_differential_transport");
    let run = compiled.execute(&ExecutionContext::for_tests(3)).unwrap();
    let c = &run.correction;

    let (se_logit, se_var) = ((900.5_f64 / 100.5).ln(), 1.0 / 900.5 + 1.0 / 100.5);
    let (sp_logit, sp_var) = ((800.5_f64 / 200.5).ln(), 1.0 / 800.5 + 1.0 / 200.5);
    assert!(close(c.sensitivity.mean_logit, se_logit, 1e-12), "{}", c.sensitivity.mean_logit);
    assert!(close(c.specificity.mean_logit, sp_logit, 1e-12), "{}", c.specificity.mean_logit);
    assert!(close(c.sensitivity.mean_variance, se_var / 3.0, 1e-12));
    assert!(close(c.specificity.mean_variance, sp_var / 3.0, 1e-12));
    assert!(c.sensitivity.between_population_variance.abs() < 1e-12);
    assert!(c.specificity.between_population_variance.abs() < 1e-12);
    assert_eq!(c.discarded_draws, 0);

    // Rogan-Gladen at the pooled rates and the recorded share's posterior mean (x+1)/(n+2).
    let (se, sp) = (sigmoid(se_logit), sigmoid(sp_logit));
    let recorded = 4_101.0 / 10_002.0;
    let truth = (recorded + sp - 1.0) / (se + sp - 1.0);
    // Tolerance: 4 Monte Carlo standard errors of the draw mean, plus 1e-3 for the second-order
    // (Jensen) gap between the mean of the nonlinear draws and the inversion at the means.
    let draws = c.draws.len() as f64;
    let mean = c.draws.iter().sum::<f64>() / draws;
    let sd = (c.draws.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (draws - 1.0)).sqrt();
    assert!(close(mean, c.prevalence, 1e-12));
    assert!(
        (c.prevalence - truth).abs() < 4.0 * sd / draws.sqrt() + 1e-3,
        "{} vs {truth}",
        c.prevalence
    );
    assert!(c.interval.0 < truth && truth < c.interval.1, "{:?}", c.interval);
}

// ---------------------------------------------------------------------------
// Compiled exposure-measurement programs
// ---------------------------------------------------------------------------

fn rates(se: f64, sp: f64) -> BinaryErrorRates {
    BinaryErrorRates::new(se, sp, 0.0, 0.0).unwrap()
}

#[test]
fn published_outcome_specific_rates_recover_the_planted_exposure_odds_ratio() {
    antecedent::evidence_unit!("capability", "associational.exposure_misclassification_correction");
    // Cases Se 0.9 / Sp 0.8, controls Se 0.7 / Sp 0.95; true exposure shares 0.4 and 0.2, so
    // the recorded shares are exactly 0.48 and 0.18.
    let counts = ExposureOutcomeCounts {
        exposed_cases: 480,
        cases: 1000,
        exposed_controls: 180,
        controls: 1000,
    };
    let structure =
        ExposureErrorStructure::ByOutcome { controls: rates(0.7, 0.95), cases: rates(0.9, 0.8) };
    let compiled =
        Study::compile_exposure_misclassification(counts, structure, 0.1, &ctx()).unwrap();
    assert_plan_unit(&compiled.plan_view(), "associational.exposure_misclassification_correction");
    let out = compiled.correct(&ctx()).unwrap();
    let fit = &out.association;
    assert!(close(fit.prevalence_cases, 0.4, 1e-12));
    assert!(close(fit.prevalence_controls, 0.2, 1e-12));
    assert!(close(fit.log_odds_ratio, (8.0_f64 / 3.0).ln(), 1e-12));
    assert!(close(fit.odds_ratio, 8.0 / 3.0, 1e-12));
    assert!(fit.differential);
    let naive = (0.48_f64 / 0.52).ln() - (0.18_f64 / 0.82).ln();
    assert!(close(fit.naive_log_odds_ratio.unwrap(), naive, 1e-12));
    // Hand sampling variance: g_y^2 p_y (1 - p_y) / (n J_y^2), g = 1 / (pi (1 - pi)).
    let g1 = 1.0 / (0.4 * 0.6);
    let g0 = 1.0 / (0.2 * 0.8);
    let expected = g1 * g1 * 0.48 * 0.52 / 1000.0 / (0.7 * 0.7)
        + g0 * g0 * 0.18 * 0.82 / 1000.0 / (0.65 * 0.65);
    assert!(close(fit.variance_sampling, expected, 1e-12), "{fit:?}");
    assert!(fit.variance_rates.abs() < 1e-300);
    // The published estimate is the corrected log odds ratio with that variance.
    let published = &out.estimate;
    assert!(close(published.point, (8.0_f64 / 3.0).ln(), 1e-12));
    let se = published.standard_error.unwrap();
    assert!(close(se * se, expected, 1e-12));
    assert_wald(published.wald_interval(0.95).unwrap(), published.point, se);
}

fn uniform_stream(seed: u64) -> impl FnMut() -> f64 {
    let mut rng = CausalRng::from_seed(seed);
    move || rng.next_f64()
}

fn normal_from(next: &mut impl FnMut() -> f64) -> f64 {
    let u1 = 1.0 - next();
    let u2 = next();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

#[test]
fn published_soft_exposure_substitution_recovers_the_coefficient_where_a_draw_does_not() {
    antecedent::evidence_unit!("capability", "associational.soft_exposure_correction");
    // q ~ U(0.05, 0.95), X ~ Bernoulli(q), Y = 1 + 2 X + 0.5 Z + N(0, 1): Berkson structure, so
    // the slope on the calibrated probability q is the slope on the exposure.
    let mut next = uniform_stream(17);
    let (mut y, mut q, mut z) = (vec![], vec![], vec![]);
    for _ in 0..60_000 {
        let qi = 0.05 + 0.9 * next();
        let xi = if next() < qi { 1.0 } else { 0.0 };
        let zi = normal_from(&mut next);
        y.push(1.0 + 2.0 * xi + 0.5 * zi + normal_from(&mut next));
        q.push(qi);
        z.push(zi);
    }
    let run = |probability: Vec<f64>| {
        let compiled = Study::compile_soft_exposure_effect(
            SoftExposureColumns {
                outcome: y.clone(),
                probability,
                covariates: z.clone(),
                covariate_count: 1,
            },
            SoftExposureMethod::PosteriorMean,
            &ctx(),
        )
        .unwrap();
        assert_plan_unit(&compiled.plan_view(), "associational.soft_exposure_correction");
        compiled.correct(&ctx()).unwrap()
    };
    let fit = run(q.clone());
    assert!(close(fit.coefficients[1], 2.0, 0.08), "{:?}", fit.coefficients);
    assert!(close(fit.estimate.point, fit.coefficients[1], 0.0));
    let se = fit.estimate.standard_error.unwrap();
    assert_wald(fit.estimate.wald_interval(0.95).unwrap(), fit.estimate.point, se);
    // The same regression on one 0/1 draw given q alone is attenuated.
    let mut next = uniform_stream(99);
    let draw: Vec<f64> = q.iter().map(|qi| if next() < *qi { 1.0 } else { 0.0 }).collect();
    let attenuated = run(draw);
    assert!(attenuated.coefficients[1] < 1.5, "{:?}", attenuated.coefficients);
}

#[test]
fn published_declared_detection_function_recovers_the_planted_prevalence() {
    antecedent::evidence_unit!(
        "capability",
        "associational.detection_dependent_prevalence_correction"
    );
    // d(c) = 0.4, 0.6, 0.8, 1.0 at c = 0..=3; prevalence 0.3 gives 120, 180, 240, 300
    // detections of 1000 at each covariate value.
    let (mut detected, mut covariate) = (Vec::new(), Vec::new());
    for (c, hits) in [120_usize, 180, 240, 300].into_iter().enumerate() {
        for k in 0..1000 {
            detected.push(k < hits);
            covariate.push(c as f64);
        }
    }
    let compiled = Study::compile_detection_dependent_prevalence(
        DetectionColumns { detected, covariate },
        DetectionDeclaration::Full(DetectionFunction::Table {
            knots: vec![0.0, 3.0],
            values: vec![0.4, 1.0],
        }),
        FalsePositiveRate::NONE,
        0.1,
        &ctx(),
    )
    .unwrap();
    assert_plan_unit(
        &compiled.plan_view(),
        "associational.detection_dependent_prevalence_correction",
    );
    let out = compiled.correct(&ctx()).unwrap();
    let DetectionAdjusted::Point(point) = &out.adjusted else {
        panic!("a fully declared function gives a point");
    };
    assert!(close(point.prevalence, 0.3, 1e-12));
    assert!(close(point.observed_rate, 0.21, 1e-12));
    assert!(close(point.mean_detection, 0.7, 1e-12));
    // Hand Bernoulli variance: sum p_i (1 - p_i) / G^2 with p_i = 0.3 d_i, G = 2800.
    let by_hand: f64 =
        [0.4, 0.6, 0.8, 1.0].iter().map(|d| 1000.0 * (0.3 * d) * (1.0 - 0.3 * d)).sum::<f64>()
            / (2800.0 * 2800.0);
    assert!(close(point.variance_sampling, by_hand, 1e-15), "{point:?}");
    assert!(point.variance_parameters.abs() < 1e-300);
    let published = out.estimate.as_ref().expect("a point carries its estimate");
    assert!(close(published.point, 0.3, 1e-12));
    let se = published.standard_error.unwrap();
    assert_wald(published.wald_interval(0.95).unwrap(), published.point, se);
}

#[test]
fn published_three_binary_codings_recover_the_planted_latent_class_model() {
    antecedent::evidence_unit!("capability", "associational.repeat_codings_latent_class");
    let pi = [0.7, 0.3];
    let (se, sp) = ([0.9, 0.8, 0.85], [0.95, 0.9, 0.85]);
    // Expected pattern counts of 60 000 units under the planted model, rounded.
    let (mut codings, mut units) = (Vec::<u8>::new(), 0_usize);
    for pattern in 0..8_usize {
        let digits: Vec<usize> = (0..3).map(|c| (pattern >> (2 - c)) & 1).collect();
        let probability: f64 = (0..2)
            .map(|level| {
                pi[level]
                    * (0..3)
                        .map(|k| {
                            let present = if level == 1 { se[k] } else { 1.0 - sp[k] };
                            if digits[k] == 1 { present } else { 1.0 - present }
                        })
                        .product::<f64>()
            })
            .sum();
        for _ in 0..(60_000.0 * probability).round() as usize {
            codings.extend(digits.iter().map(|d| *d as u8));
            units += 1;
        }
    }
    let compiled = Study::compile_repeat_codings(
        RepeatCodings {
            codings: codings.clone(),
            units,
            coding_count: 3,
            categories: 2,
            latent_levels: 2,
        },
        LatentClassConstraints::default(),
        LatentClassSettings::default(),
        &ctx(),
    )
    .unwrap();
    assert_plan_unit(&compiled.plan_view(), "associational.repeat_codings_latent_class");
    let fit = compiled.fit(&ctx()).unwrap();
    assert!(fit.identification.kruskal);
    assert!(close(fit.prevalence[1], 0.3, 2e-3), "{:?}", fit.prevalence);
    for k in 0..3 {
        assert!(close(fit.response_of(k, 1, 1), se[k], 3e-3), "se {k}");
        assert!(close(fit.response_of(k, 0, 0), sp[k], 3e-3), "sp {k}");
    }
    let errors = fit.standard_errors.as_ref().expect("the score matrix is invertible");
    assert!(errors.prevalence[1] > 0.0 && errors.prevalence[1] < 0.01);
    let all_ones = (0..units).find(|i| codings[i * 3..i * 3 + 3] == [1, 1, 1]).unwrap();
    assert!(fit.posterior[all_ones * 2 + 1] > 0.9);
}
