//! Corrected functionals under declared measurement models, against
//! independent truth.
//!
//! Every value asserted here has an oracle that is not the code under test:
//! the closed-form attenuation factor `lambda = Var(X | Z) / (Var(X | Z) +
//! Var(U))` of a simulated DGP with a known coefficient, the exact algebra of
//! misclassification (`p* = Se pi + (1 - Sp)(1 - pi)`), and the conjugate
//! normal posterior of a latent regressor. Simulations use fixed seeds and
//! predeclared tolerances written in terms of the reported standard error.

#![allow(
    clippy::needless_range_loop,
    reason = "simulation fixtures index parallel columns by row and draw"
)]

use antecedent_core::measurement_model::{
    ArmBinding, BinaryArmRates, DifferentialAxis, ErrorStructure, MeasurementBinding,
    MeasurementInference, MeasurementKind, MeasurementModel, MeasurementParameters,
    MeasurementRoute, MeasurementVariable, ParameterEvidence, ParameterUncertainty,
    PosteriorReference, RepresentationVersion,
};
use antecedent_core::{CausalRng, ExecutionContext};
use antecedent_estimate::measurement::{
    CategoricalFunctional, DataBinding, LinearMeasuredData, PosteriorCombination,
    PosteriorLinearData, RiskDifferenceInput, correct_binary_prevalence,
    correct_binary_risk_difference, correct_categorical, correct_classical_linear_effect,
    correct_latent_posterior_linear_effect, correct_repeated_linear_effect,
};
use antecedent_stats::measurement_error::{ObservedClassSummary, TwoByTwoCounts};

fn normal(rng: &mut CausalRng) -> f64 {
    let u1 = 1.0 - rng.next_f64();
    let u2 = rng.next_f64();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn scalar() -> RepresentationVersion {
    RepresentationVersion { coordinate_system_id: "scalar".into(), version: 1 }
}

fn data_binding() -> DataBinding {
    DataBinding {
        population_id: "cohort".into(),
        regime_id: "observational".into(),
        arm_id: None,
        representation: scalar(),
    }
}

fn variable(id: &str, kind: MeasurementKind) -> MeasurementVariable {
    MeasurementVariable { id: id.into(), kind, units: "unit".into() }
}

fn model(
    route: MeasurementRoute,
    indicator_kind: MeasurementKind,
    structure: ErrorStructure,
    parameters: MeasurementParameters,
) -> MeasurementModel {
    MeasurementModel {
        model_id: "test-model".into(),
        route,
        indicator: variable("schema:indicator", indicator_kind),
        construct: variable("construct:latent", MeasurementKind::LatentScientific),
        binding: MeasurementBinding {
            population_id: "cohort".into(),
            regime_id: "observational".into(),
            arm: ArmBinding::AllArms,
        },
        structure,
        parameters,
        representation: scalar(),
        evidence: ParameterEvidence::Declared { declarer: "test".into() },
    }
}

fn classical_model(error_variance: f64, standard_error: f64) -> MeasurementModel {
    model(
        MeasurementRoute::ClassicalContinuousError,
        MeasurementKind::NoisyMisclassified,
        ErrorStructure::NonDifferential,
        MeasurementParameters::ClassicalError {
            error_variance,
            error_variance_standard_error: standard_error,
            min_reliability: 0.1,
        },
    )
}

fn binary_rates(arm: Option<&str>, se: f64, sp: f64, vse: f64, vsp: f64) -> BinaryArmRates {
    BinaryArmRates {
        arm_id: arm.map(str::to_owned),
        sensitivity: se,
        specificity: sp,
        sensitivity_variance: vse,
        specificity_variance: vsp,
    }
}

fn binary_model(rates: Vec<BinaryArmRates>, structure: ErrorStructure) -> MeasurementModel {
    model(
        MeasurementRoute::BinaryMisclassification,
        MeasurementKind::NoisyMisclassified,
        structure,
        MeasurementParameters::Binary { rates, min_youden: 0.1 },
    )
}

/// `X ~ N(0,1)`, `Z = 0.5 X + N(0,1)`, `W = X + N(0, 0.6)`,
/// `Y = 1 + 2 X + 0.5 Z + N(0,1)`.
struct Simulated {
    y: Vec<f64>,
    w: Vec<f64>,
    z: Vec<f64>,
}

fn simulate(n: usize, seed: u64) -> Simulated {
    let mut rng = CausalRng::from_seed(seed);
    let mut y = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    let mut z = Vec::with_capacity(n);
    for _ in 0..n {
        let x = normal(&mut rng);
        let zi = 0.5 * x + normal(&mut rng);
        w.push(x + 0.6_f64.sqrt() * normal(&mut rng));
        y.push(1.0 + 2.0 * x + 0.5 * zi + normal(&mut rng));
        z.push(zi);
    }
    Simulated { y, w, z }
}

fn linear_data(sim: &Simulated) -> LinearMeasuredData<'_> {
    LinearMeasuredData {
        outcome: &sim.y,
        regressor: &sim.w,
        covariates: &sim.z,
        covariate_count: 1,
        replicate_counts: None,
    }
}

// ---------------------------------------------------------------------------
// Classical continuous error
// ---------------------------------------------------------------------------

#[test]
fn classical_error_recovers_the_coefficient_and_the_naive_fit_is_attenuated() {
    let sim = simulate(20_000, 424_242);
    let m = classical_model(0.6, 0.0);
    let result =
        correct_classical_linear_effect(&m, &data_binding(), &linear_data(&sim), &ctx()).unwrap();
    let se = result.record.standard_error.unwrap();
    // Predeclared: the corrected coefficient is within 4 reported standard errors of 2.
    assert!((result.record.point - 2.0).abs() < 4.0 * se, "{} se {se}", result.record.point);
    assert!(se < 0.08, "se {se}");
    // Closed-form attenuation: Var(X | Z) = 1 - 0.25 / 1.25 = 0.8, lambda = 0.8 / 1.4.
    let lambda = 0.8 / 1.4;
    let naive = result.record.naive_point.unwrap();
    let naive_se = result.fit.naive_covariance[result.fit.dim + 1].sqrt();
    assert!((naive - 2.0 * lambda).abs() < 4.0 * naive_se, "naive {naive}");
    assert!((result.fit.reliability - lambda).abs() < 0.02, "{}", result.fit.reliability);
    // The naive estimate is demonstrably biased: far from truth in its own SEs.
    assert!((2.0 - naive) > 10.0 * naive_se);
    assert_eq!(result.record.model_identity, m.identities().model);
    assert_eq!(result.record.route, MeasurementRoute::ClassicalContinuousError);
    assert_eq!(result.record.inference, MeasurementInference::UncalibratedStandardError);
    assert_eq!(result.record.parameter_uncertainty, ParameterUncertainty::DeclaredExact);
    assert!(!result.record.has_interval());
}

// ---------------------------------------------------------------------------
// Repeated measurements
// ---------------------------------------------------------------------------

#[test]
fn repeated_measurements_estimate_the_icc_and_recover_the_coefficient() {
    // X ~ N(0,1), replicates W_ij = X_i + N(0, 0.5): ICC = 1 / 1.5.
    let n = 6_000;
    let mut rng = CausalRng::from_seed(2024);
    let mut y = Vec::new();
    let mut counts = Vec::new();
    let mut values = Vec::new();
    for i in 0..n {
        let x = normal(&mut rng);
        y.push(1.0 + 1.5 * x + normal(&mut rng));
        let k = 2 + u32::from(i % 2 == 1); // 2 or 3 replicates
        counts.push(k);
        for _ in 0..k {
            values.push(x + 0.5_f64.sqrt() * normal(&mut rng));
        }
    }
    let m = model(
        MeasurementRoute::RepeatedMeasurements,
        MeasurementKind::NoisyMisclassified,
        ErrorStructure::NonDifferential,
        MeasurementParameters::Repeated { min_replicated_units: 50, min_reliability: 0.1 },
    );
    let result =
        correct_repeated_linear_effect(&m, &data_binding(), &y, &values, &counts, &[], 0, &ctx())
            .unwrap();
    let components = result.components.as_ref().unwrap();
    assert!((components.intraclass_correlation - 1.0 / 1.5).abs() < 0.03);
    assert!((components.within_variance - 0.5).abs() < 0.03);
    let se = result.record.standard_error.unwrap();
    assert!((result.record.point - 1.5).abs() < 4.0 * se, "{} se {se}", result.record.point);
    // Mean of 2.5 replicates still attenuates: the naive slope is below truth.
    assert!(result.record.naive_point.unwrap() < 1.5 - 5.0 * se);
    assert_eq!(result.record.parameter_uncertainty, ParameterUncertainty::Propagated);
}

// ---------------------------------------------------------------------------
// Binary misclassification
// ---------------------------------------------------------------------------

#[test]
fn binary_prevalence_inverts_the_misclassification_algebra() {
    // pi = 0.3, Se = 0.9, Sp = 0.8: p* = 0.27 + 0.14 = 0.41.
    let m = binary_model(
        vec![binary_rates(None, 0.9, 0.8, 0.0001, 0.0004)],
        ErrorStructure::NonDifferential,
    );
    let result = correct_binary_prevalence(&m, &data_binding(), 410, 1000, &ctx()).unwrap();
    assert!((result.record.point - 0.3).abs() < 1e-12);
    assert!((result.record.naive_point.unwrap() - 0.41).abs() < 1e-15);
    let expect = (0.41 * 0.59 / 1000.0 + 0.49 * 0.0004 + 0.09 * 0.0001) / 0.49;
    let se = result.record.standard_error.unwrap();
    assert!((se * se - expect).abs() < 1e-12);
    // The variance carries the sensitivity/specificity uncertainty.
    let rate_part = result
        .record
        .variance_components
        .iter()
        .find(|c| c.name == "sensitivity_specificity_uncertainty")
        .unwrap();
    assert!((rate_part.variance - (0.49 * 0.0004 + 0.09 * 0.0001) / 0.49).abs() < 1e-12);
    assert_eq!(result.record.parameter_uncertainty, ParameterUncertainty::Propagated);
}

#[test]
fn binary_risk_difference_recovers_truth_and_pooling_differential_error_fails() {
    // Exposed arm: Se 0.9 / Sp 0.8; unexposed: Se 0.7 / Sp 0.95; truth 0.4 vs 0.2.
    // Observed 0.9*0.4 + 0.2*0.6 = 0.48 and 0.7*0.2 + 0.05*0.8 = 0.18.
    let table = TwoByTwoCounts {
        exposed_events: 480,
        exposed_total: 1000,
        unexposed_events: 180,
        unexposed_total: 1000,
    };
    let input =
        RiskDifferenceInput { exposed_arm_id: "treated", unexposed_arm_id: "control", table };
    let differential = binary_model(
        vec![
            binary_rates(Some("treated"), 0.9, 0.8, 0.0, 0.0),
            binary_rates(Some("control"), 0.7, 0.95, 0.0, 0.0),
        ],
        ErrorStructure::Differential(DifferentialAxis::Arm),
    );
    let right =
        correct_binary_risk_difference(&differential, &data_binding(), &input, &ctx()).unwrap();
    assert!(right.differential);
    assert!((right.record.point - 0.2).abs() < 1e-12);
    assert!((right.record.naive_point.unwrap() - 0.3).abs() < 1e-12);

    // The non-differential route with the treated arm's rates applied to both
    // arms is a different, wrong answer: it is never reached from the
    // differential model, and run explicitly it misses the truth.
    let pooled =
        binary_model(vec![binary_rates(None, 0.9, 0.8, 0.0, 0.0)], ErrorStructure::NonDifferential);
    let wrong = correct_binary_risk_difference(&pooled, &data_binding(), &input, &ctx()).unwrap();
    assert!(!wrong.differential);
    assert!((wrong.record.point - 0.3 / 0.7).abs() < 1e-12);
    assert!((wrong.record.point - 0.2).abs() > 0.2);
    assert_ne!(right.record.model_identity, wrong.record.model_identity);

    // An arm the differential model has no rates for refuses; it never falls
    // back to another arm's rates.
    let unknown =
        RiskDifferenceInput { exposed_arm_id: "treated", unexposed_arm_id: "placebo", table };
    let err = correct_binary_risk_difference(&differential, &data_binding(), &unknown, &ctx())
        .unwrap_err();
    assert_eq!(err.detail, antecedent_core::reason_details::measurement_model::ARM_MISMATCH);
}

// ---------------------------------------------------------------------------
// Probabilistic categorical
// ---------------------------------------------------------------------------

#[test]
fn categorical_inversion_recovers_proportions_and_outcome_means() {
    // Rows are the observed label, columns the true category.
    let c = vec![
        0.8, 0.1, 0.0, //
        0.1, 0.8, 0.2, //
        0.1, 0.1, 0.8,
    ];
    let pi = [0.5, 0.3, 0.2];
    let mu = [1.0, 2.0, 4.0];
    let m = model(
        MeasurementRoute::ProbabilisticCategorical,
        MeasurementKind::ProbabilisticFeatureAssignment,
        ErrorStructure::NonDifferential,
        MeasurementParameters::Categorical {
            levels: vec!["low".into(), "mid".into(), "high".into()],
            confusion: c.clone(),
            column_counts: Some(vec![400, 400, 400]),
            max_condition: 50.0,
        },
    );
    // Exact class summaries from the algebra: p*_j = sum_t C[j][t] pi_t and
    // ybar_j = sum_t C[j][t] pi_t mu_t / p*_j; n = 10 000.
    let n = 10_000.0;
    let classes: Vec<ObservedClassSummary> = (0..3)
        .map(|j| {
            let p: f64 = (0..3).map(|t| c[j * 3 + t] * pi[t]).sum();
            let ybar: f64 = (0..3).map(|t| c[j * 3 + t] * pi[t] * mu[t]).sum::<f64>() / p;
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "the rounded expected count is a small non-negative integer by construction"
            )]
            let count = (p * n).round() as u64;
            ObservedClassSummary { count, mean: ybar, variance: 1.0 }
        })
        .collect();
    let out = correct_categorical(&m, &data_binding(), &classes, &ctx()).unwrap();
    for (level, truth) in [("low", 0.5), ("mid", 0.3), ("high", 0.2)] {
        let (value, _, variance) =
            out.functional(&CategoricalFunctional::Proportion(level)).unwrap();
        assert!((value - truth).abs() < 1e-9, "{level}: {value}");
        assert!(variance > 0.0);
    }
    let (contrast, naive, var) = out
        .functional(&CategoricalFunctional::OutcomeContrast { first: "high", second: "low" })
        .unwrap();
    assert!((contrast - 3.0).abs() < 1e-6, "{contrast}");
    // The observed-label contrast is attenuated: 3.125 - 1.1 ...
    assert!(naive < 2.5, "{naive}");
    assert!(var > 0.0);
    let record = out
        .record(&CategoricalFunctional::OutcomeContrast { first: "high", second: "low" })
        .unwrap();
    assert_eq!(record.parameter_uncertainty, ParameterUncertainty::Propagated);
    assert_eq!(record.model_identity, m.identities().model);
    let unknown = out.functional(&CategoricalFunctional::Proportion("absent")).unwrap_err();
    assert_eq!(unknown.code, "invalid_argument");
    assert_eq!(unknown.detail, antecedent_core::reason_details::measurement_model::UNKNOWN_LEVEL);

    // A confusion matrix worse conditioned than declared refuses.
    let singular = model(
        MeasurementRoute::ProbabilisticCategorical,
        MeasurementKind::ProbabilisticFeatureAssignment,
        ErrorStructure::NonDifferential,
        MeasurementParameters::Categorical {
            levels: vec!["a".into(), "b".into()],
            confusion: vec![0.5, 0.5, 0.5, 0.5],
            column_counts: None,
            max_condition: 100.0,
        },
    );
    let two = [
        ObservedClassSummary { count: 50, mean: 0.0, variance: 1.0 },
        ObservedClassSummary { count: 50, mean: 0.0, variance: 1.0 },
    ];
    let err = correct_categorical(&singular, &data_binding(), &two, &ctx()).unwrap_err();
    assert_eq!(
        err.detail,
        antecedent_core::reason_details::measurement_model::CONFUSION_ILL_CONDITIONED
    );
}

// ---------------------------------------------------------------------------
// External latent posterior
// ---------------------------------------------------------------------------

fn posterior_model(conditioned: bool) -> MeasurementModel {
    model(
        MeasurementRoute::ExternalLatentPosterior,
        MeasurementKind::LearnedVectorRepresentation,
        ErrorStructure::NonDifferential,
        MeasurementParameters::ExternalPosterior {
            reference: PosteriorReference {
                provider_id: "vendor".into(),
                object_id: "latent-1".into(),
                version_id: "v3".into(),
                snapshot_id: "snap".into(),
                request_id: "req-1".into(),
            },
            conditioned_on_outcome: conditioned,
            min_draws: 20,
        },
    )
}

/// `X ~ N(0,1)`, `W = X + N(0,1)`, `Y = 1 + 2 X + N(0,1)`; returns outcome and
/// the posterior of `X` given `W` alone (mean `W / 2`, variance 1/2) and given
/// `(W, Y)` (precision 1 + 1 + 4 = 6).
fn posterior_world(n: usize, draws: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut rng = CausalRng::from_seed(seed);
    let mut y = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    for _ in 0..n {
        let x = normal(&mut rng);
        w.push(x + normal(&mut rng));
        y.push(1.0 + 2.0 * x + normal(&mut rng));
    }
    let mut marginal = vec![0.0; n * draws];
    let mut conditional = vec![0.0; n * draws];
    for s in 0..draws {
        for i in 0..n {
            marginal[s * n + i] = w[i] / 2.0 + 0.5_f64.sqrt() * normal(&mut rng);
            let mean = (w[i] + 2.0 * (y[i] - 1.0)) / 6.0;
            conditional[s * n + i] = mean + (1.0_f64 / 6.0).sqrt() * normal(&mut rng);
        }
    }
    (y, marginal, conditional)
}

#[test]
fn posterior_mean_substitution_recovers_the_slope_that_a_single_draw_attenuates() {
    let n = 4_000;
    let draws = 100;
    let (y, marginal, _) = posterior_world(n, draws, 31);
    let m = posterior_model(false);
    let data = PosteriorLinearData {
        outcome: &y,
        draws: &marginal,
        draw_count: draws,
        covariates: &[],
        covariate_count: 0,
    };
    let result =
        correct_latent_posterior_linear_effect(&m, &data_binding(), &data, &ctx()).unwrap();
    assert_eq!(result.combination, PosteriorCombination::PosteriorMeanSubstitution);
    let se = result.record.standard_error.unwrap();
    // Predeclared: 4 SE plus 0.03 for the finite-draw (v / S) attenuation.
    assert!((result.record.point - 2.0).abs() < 4.0 * se + 0.03, "{}", result.record.point);
    // The provider's own parameter uncertainty is not representable here.
    assert_eq!(result.record.parameter_uncertainty, ParameterUncertainty::NotPropagated);
    // One draw regressed on is Berkson-noised: slope about 2 * 0.5 / (0.5 + 0.5).
    let single = PosteriorLinearData {
        outcome: &y,
        draws: &marginal[..n],
        draw_count: 1,
        covariates: &[],
        covariate_count: 0,
    };
    let one = antecedent_stats::measurement_error::LinearMoments::accumulate(
        &antecedent_stats::measurement_error::LinearErrorData {
            y: single.outcome,
            w: single.draws,
            covariates: &[],
            covariate_count: 0,
            replicate_counts: None,
        },
        &antecedent_stats::measurement_error::ErrorVariance::known(0.0, 0.0).unwrap(),
        0.0,
    )
    .unwrap()
    .solve()
    .unwrap();
    assert!(one.naive_coefficients[1] < 1.2, "{}", one.naive_coefficients[1]);

    // Fewer draws than declared refuses.
    let few = PosteriorLinearData { draw_count: 10, draws: &marginal[..10 * n], ..data };
    let err =
        correct_latent_posterior_linear_effect(&m, &data_binding(), &few, &ctx()).unwrap_err();
    assert_eq!(err.detail, antecedent_core::reason_details::measurement_model::INSUFFICIENT_DRAWS);
}

#[test]
fn outcome_conditioned_draws_combine_by_rubins_rules() {
    let n = 3_000;
    let draws = 30;
    let (y, _, conditional) = posterior_world(n, draws, 77);
    let m = posterior_model(true);
    let data = PosteriorLinearData {
        outcome: &y,
        draws: &conditional,
        draw_count: draws,
        covariates: &[],
        covariate_count: 0,
    };
    let result =
        correct_latent_posterior_linear_effect(&m, &data_binding(), &data, &ctx()).unwrap();
    assert_eq!(result.combination, PosteriorCombination::MultipleImputation);
    let se = result.record.standard_error.unwrap();
    assert!((result.record.point - 2.0).abs() < 4.0 * se + 0.02, "{} se {se}", result.record.point);
    assert_eq!(result.record.parameter_uncertainty, ParameterUncertainty::Propagated);
    let names: Vec<&str> =
        result.record.variance_components.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["within_imputation", "between_imputation"]);
    assert!(result.imputations.as_ref().unwrap().between[3] > 0.0);
}

// ---------------------------------------------------------------------------
// Negatives: kind, binding, representation, route, structure
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Artifact: independent replay and semantic mutation
// ---------------------------------------------------------------------------

