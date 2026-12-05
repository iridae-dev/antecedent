//! Entry points of the model, estimation, probability, attribution and discovery crates refuse
//! malformed input with the typed reason their documentation names.
//!
//! Every case states its rule from the entry's `# Errors` section (a posterior needs
//! `successes <= trials`, a power-prior discount lies in `[0, 1]`, a transport diagram query
//! names distinct source and target populations, per-population discovery needs two distinctly
//! labelled populations with their own rows, a local callback model needs unique mechanism
//! identities and in-range reads) and checks it on a constructed input. A valid control that
//! differs in that one value is accepted, and every expected number is derived by hand from the
//! stated model.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    deprecated,
    clippy::too_many_lines,
    reason = "the deprecated direct entries are the subject; the shared fixtures serve several cases"
)]

use std::sync::Arc;

use antecedent_attribution::AttributionError;
use antecedent_attribution::intrinsic_influence::{
    IntrinsicInfluenceQuery, NoiseIndependence, intrinsic_influence_with_temporal_runs,
};
use antecedent_core::{
    AverageEffectQuery, ConditionalEffectQuery, DistributionAvailability, EvidenceCatalog,
    EvidenceKind, EvidenceRegime, ExecutionContext, KernelPolicy, Lag, MediationContrast,
    MediationQuery, RegimeId, RegimeKind, SearchLimits, TargetPopulation, Value, VariableDomain,
    VariableId,
};
use antecedent_data::{LaggedColumn, TabularData, TimeSeriesData};
use antecedent_discovery::selective::populations::{PerPopulationDiscovery, PopulationRows};
use antecedent_discovery::selective::{CiTestSpec, StaticAlgorithm, StaticDiscoveryContract};
use antecedent_estimate::overlap::OverlapPolicy;
use antecedent_estimate::transport_scenarios::{PreparedScenarioSet, prepare_transport_scenarios};
use antecedent_estimate::{
    ConditionalLinearAdjustment, EstimationError, TemporalLinearPredictor,
    TemporalMediationEstimator,
};
use antecedent_expr::{
    Assignment, CausalExprArena, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits,
    ExactTransportData, ExprId, IdentifiedEstimand, InterventionAssignment, LawTolerance,
};
use antecedent_graph::{Admg, Dag, DenseNodeId, SelectionDiagram};
use antecedent_identify::sid::scenarios::{
    ScenarioCoordinate, TransportScenario, TransportScenarioSet, decide_transport_scenarios,
};
use antecedent_identify::{
    ClassicalTransportQuery, ClassicalTransportResult, IdentificationError, SidLimits,
};
use antecedent_model::local_cyclic::{LocalCyclicMechanism, LocalCyclicModel, LocalCyclicPolicy};
use antecedent_model::nonlinear_equilibrium::{Clamp, EquilibriumError};
use antecedent_model::{
    CompiledCausalModel, MechanismRegistry, ModelError, NodeFamilyConstraint, SelectionOptions,
    SelectionPolicy, WeightingDoSampler,
};
use antecedent_prob::{
    BetaBinomialPosterior, BetaHyperparameters, BetaSource, GammaHyperparameters,
    GammaPoissonPosterior, GammaSource, ProbError,
};

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn node(raw: u32) -> DenseNodeId {
    DenseNodeId::from_raw(raw)
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

/// A small deterministic generator of standard normal draws.
struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f64 {
        self.0 =
            self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let top = u32::try_from(self.0 >> 40).expect("a 24-bit value");
        (f64::from(top) + 0.5) / f64::from(1u32 << 24)
    }

    fn normal(&mut self) -> f64 {
        let (u, w) = (self.unit(), self.unit());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * w).cos()
    }
}

// -- conjugate count posteriors ---------------------------------------------------------------

/// A posterior of counts needs a valid prior and counts that exist: successes within trials, at
/// least one Poisson count, one exposure per count, each exposure positive, and a total that
/// fits `u64`. The valid inputs give the closed-form conjugate update.
#[test]
fn s8_count_posteriors_refuse_invalid_priors_and_counts() {
    let prior = BetaHyperparameters { alpha: 2.0, beta: 3.0 };
    assert_eq!(
        BetaBinomialPosterior::new(prior, 5, 4),
        Err(ProbError::Shape { message: "successes must not exceed trials" })
    );
    for (alpha, beta) in [(0.0, 3.0), (2.0, -1.0), (f64::NAN, 3.0), (2.0, f64::INFINITY)] {
        assert_eq!(
            BetaBinomialPosterior::new(BetaHyperparameters { alpha, beta }, 1, 2),
            Err(ProbError::InvalidPrior { message: "Beta shapes must be finite and > 0" }),
            "alpha {alpha}, beta {beta}"
        );
    }
    // Control: Beta(2, 3) after 7 successes in 20 trials is Beta(2 + 7, 3 + 13).
    let beta_posterior = BetaBinomialPosterior::new(prior, 7, 20).expect("valid counts");
    assert_eq!(beta_posterior.prior(), prior);
    assert_eq!(beta_posterior.posterior(), BetaHyperparameters { alpha: 9.0, beta: 16.0 });

    let gamma_prior = GammaHyperparameters { shape: 1.5, rate: 0.5 };
    assert_eq!(
        GammaPoissonPosterior::from_counts(gamma_prior, &[], None),
        Err(ProbError::Shape { message: "a Poisson rate needs at least one count" })
    );
    assert_eq!(
        GammaPoissonPosterior::from_counts(gamma_prior, &[1, 2, 3], Some(&[1.0, 1.0])),
        Err(ProbError::Shape { message: "exposures length must match counts" })
    );
    for exposure in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            GammaPoissonPosterior::from_counts(gamma_prior, &[1, 2], Some(&[1.0, exposure])),
            Err(ProbError::InvalidPrior { message: "Poisson exposures must be finite and > 0" }),
            "exposure {exposure}"
        );
    }
    assert_eq!(
        GammaPoissonPosterior::from_counts(gamma_prior, &[u64::MAX, 1], None),
        Err(ProbError::Shape { message: "total count overflows u64" })
    );
    assert_eq!(
        GammaPoissonPosterior::from_totals(gamma_prior, 4, -1.0),
        Err(ProbError::InvalidPrior { message: "Poisson total exposure must be finite and >= 0" })
    );
    // Control: Gamma(1.5, 0.5) after counts 2, 3, 5 over unit exposures is
    // Gamma(1.5 + 10, 0.5 + 3).
    let gamma_posterior =
        GammaPoissonPosterior::from_counts(gamma_prior, &[2, 3, 5], None).expect("valid counts");
    assert_eq!(gamma_posterior.prior(), gamma_prior);
    assert_eq!(gamma_posterior.posterior(), GammaHyperparameters { shape: 11.5, rate: 3.5 });
}

/// A power prior discounts the source counts by `alpha` in `[0, 1]` and needs a valid base and
/// source counts that exist. The valid discount is the stated linear update of the base.
#[test]
fn s8_power_prior_sources_refuse_out_of_range_discounts_and_invalid_sources() {
    let beta = BetaSource {
        base: BetaHyperparameters { alpha: 1.0, beta: 1.0 },
        successes: 4,
        trials: 10,
    };
    for alpha in [1.5, -0.1, f64::NAN, f64::INFINITY] {
        assert_eq!(
            beta.power_prior(alpha),
            Err(ProbError::InvalidPrior { message: "alpha must be finite and in [0, 1]" }),
            "alpha {alpha}"
        );
    }
    let more_successes = BetaSource { successes: 11, ..beta };
    assert_eq!(
        more_successes.power_prior(0.5),
        Err(ProbError::Shape { message: "source successes must not exceed trials" })
    );
    let bad_base = BetaSource { base: BetaHyperparameters { alpha: 0.0, beta: 1.0 }, ..beta };
    assert_eq!(
        bad_base.power_prior(0.5),
        Err(ProbError::InvalidPrior { message: "Beta shapes must be finite and > 0" })
    );
    // Control: Beta(1 + 0.5 * 4, 1 + 0.5 * 6).
    assert_eq!(beta.power_prior(0.5), Ok(BetaHyperparameters { alpha: 3.0, beta: 4.0 }));

    let gamma = GammaSource {
        base: GammaHyperparameters { shape: 2.0, rate: 1.0 },
        total_count: 6,
        exposure: 4.0,
    };
    for alpha in [2.0, -1.0, f64::NAN] {
        assert_eq!(
            gamma.power_prior(alpha),
            Err(ProbError::InvalidPrior { message: "alpha must be finite and in [0, 1]" }),
            "alpha {alpha}"
        );
    }
    let negative_exposure = GammaSource { exposure: -1.0, ..gamma };
    assert_eq!(
        negative_exposure.power_prior(0.5),
        Err(ProbError::InvalidPrior { message: "source exposure must be finite and >= 0" })
    );
    // Control: Gamma(2 + 0.25 * 6, 1 + 0.25 * 4).
    assert_eq!(gamma.power_prior(0.25), Ok(GammaHyperparameters { shape: 3.5, rate: 2.0 }));
}

// -- conditional linear adjustment ------------------------------------------------------------

/// The interaction fit needs effect modifiers, an explicit overlap override, distinct treatment
/// levels and an adjustment-shaped estimand; a modifier set is refused as an empty one.
#[test]
fn s8_conditional_linear_adjustment_refuses_missing_modifiers_and_equal_levels() {
    let n = 100usize;
    let treatment: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
    let modifier: Vec<f64> = (0..n).map(|i| (i % 5) as f64).collect();
    let outcome: Vec<f64> = (0..n)
        .map(|i| {
            2.0 * treatment[i]
                + modifier[i]
                + 0.5 * treatment[i] * modifier[i]
                + 0.01 * (1.7 * i as f64).sin()
        })
        .collect();
    let data = TabularData::from_f64_columns([
        ("t", treatment.as_slice()),
        ("y", outcome.as_slice()),
        ("w", modifier.as_slice()),
    ])
    .expect("a three-column table");
    let estimand = IdentifiedEstimand::backdoor(
        "backdoor.adjustment",
        Arc::<[VariableId]>::from(Vec::new()),
        ExprId::from_raw(0),
    );
    let estimator = ConditionalLinearAdjustment::new();

    // No modifier: refused with the registered code before any column is read.
    let plain = AverageEffectQuery::binary_ate(v(0), v(1));
    let error = estimator.estimate_ate(&data, &estimand, &plain).expect_err("no modifiers");
    assert_eq!(error.reason_code(), Some("required_option_missing"));
    // Equal levels have no contrast.
    let equal = AverageEffectQuery::with_levels(v(0), v(1), 1.0, 1.0).with_effect_modifiers(Arc::<
        [VariableId],
    >::from(
        vec![v(2)],
    ));
    let error = estimator.estimate_ate(&data, &estimand, &equal).expect_err("equal levels");
    assert!(
        matches!(&error, EstimationError::Unsupported { message }
            if *message == "active and control treatment levels must differ"),
        "{error:?}"
    );
    // An estimand that is not adjustment shaped.
    let frontdoor = IdentifiedEstimand::backdoor(
        "iv.wald",
        Arc::<[VariableId]>::from(Vec::new()),
        ExprId::from_raw(0),
    );
    let modified =
        AverageEffectQuery::binary_ate(v(0), v(1))
            .with_effect_modifiers(Arc::<[VariableId]>::from(vec![v(2)]));
    let error =
        estimator.estimate_ate(&data, &frontdoor, &modified).expect_err("not adjustment shaped");
    assert!(matches!(error, EstimationError::IncompatibleEstimand { .. }), "{error:?}");
    // The wrapped query needs a modifier, and the route needs the explicit overlap override.
    assert!(matches!(
        ConditionalEffectQuery::try_new(plain).err(),
        Some(antecedent_core::QueryError::EmptyEffectModifiers)
    ));
    let conditional = ConditionalEffectQuery::try_new(modified.clone()).expect("one modifier");
    let propensity = ConditionalLinearAdjustment::new().with_overlap(OverlapPolicy::Default);
    let error = propensity
        .estimate(&data, &estimand, &conditional, &ExecutionContext::production_default(0))
        .expect_err("overlap policy other than the override");
    assert!(matches!(error, EstimationError::Overlap { .. }), "{error:?}");
    assert_eq!(error.reason_code(), Some("required_option_missing"));

    // Control: y = 2 t + w + 0.5 t w, so the effect at the observed modifiers is
    // 2 + 0.5 * mean(w) = 3 (w cycles 0..4 over 100 rows, mean 2).
    let (estimate, _, _) =
        estimator.estimate_ate(&data, &estimand, &modified).expect("a valid conditional fit");
    assert!((estimate.ate - 3.0).abs() < 0.05, "ate {}", estimate.ate);
}

// -- temporal linear prediction ---------------------------------------------------------------

fn lagged(variable: u32, lag: u32) -> LaggedColumn {
    LaggedColumn { variable: v(variable), lag: Lag::from_raw(lag) }
}

/// The lagged linear predictor refuses a collinear design, a held variable outside the fitted
/// columns and a non-finite level; with a well-posed design it recovers the exact line.
#[test]
fn s8_temporal_linear_predictor_refuses_degenerate_designs_and_unfitted_holds() {
    let n = 60usize;
    let x: Vec<f64> = (0..n).map(|i| ((i * 37) % 101) as f64 / 10.0).collect();
    let mut y = vec![0.0; n];
    for t in 1..n {
        y[t] = 1.0 + 2.0 * x[t - 1];
    }
    let constant = vec![3.0; n];
    let series = TimeSeriesData::from_f64_columns(
        [("x", x.as_slice()), ("y", y.as_slice()), ("c", constant.as_slice())],
        1,
    )
    .expect("a regular series");
    let policy = KernelPolicy::default_policy();

    // A constant lagged column is collinear with the intercept.
    let error = TemporalLinearPredictor::fit(&series, v(1), vec![lagged(2, 1)], &policy)
        .expect_err("a constant parent column");
    assert_eq!(error.reason_code(), Some("design_rank_deficient"), "{error:?}");

    // Control: y_t = 1 + 2 x_{t-1} is recovered exactly.
    let predictor = TemporalLinearPredictor::fit(&series, v(1), vec![lagged(0, 1)], &policy)
        .expect("a well-posed design");
    assert!((predictor.coefficients[0] - 1.0).abs() < 1e-6);
    assert!((predictor.coefficients[1] - 2.0).abs() < 1e-6);
    let held = predictor.predict_conditional(&series, v(0), 3.0, &policy).expect("a valid hold");
    assert!(!held.is_empty());
    assert!(held.iter().all(|value| (value - 7.0).abs() < 1e-6));

    // A variable that is not one of the fitted columns would be silently ignored: refused.
    let error = predictor
        .predict_conditional(&series, v(2), 3.0, &policy)
        .expect_err("a held variable outside the fitted columns");
    assert!(
        error.to_string().contains("held variable is not one of the predictor's lagged columns"),
        "{error}"
    );
    for level in [f64::NAN, f64::INFINITY] {
        let error = predictor
            .predict_conditional(&series, v(0), level, &policy)
            .expect_err("a non-finite level");
        assert!(error.to_string().contains("prediction level must be finite"), "{error}");
    }
}

// -- temporal mediation -----------------------------------------------------------------------

/// `t -> m -> y` with `m_i = 0.8 t_{i-1}` and `y_i = 0.25 t_{i-1} + 0.55 m_i`, plus small
/// deterministic oscillations: the mediated effect is `0.8 * 0.55 = 0.44`, the direct effect
/// `0.25` and the total `0.69`.
fn mediated_series(n: usize) -> (TimeSeriesData, MediationQuery, IdentifiedEstimand) {
    let mut t = vec![0.0; n];
    let mut m = vec![0.0; n];
    let mut y = vec![0.0; n];
    for (i, value) in t.iter_mut().enumerate() {
        *value = (0.071 * i as f64).sin() + 0.35 * (0.137 * i as f64).cos();
    }
    for i in 1..n {
        m[i] = 0.8 * t[i - 1] + 0.12 * (0.43 * i as f64).sin();
        y[i] = 0.25 * t[i - 1] + 0.55 * m[i] + 0.09 * (0.29 * i as f64).cos();
    }
    let data = TimeSeriesData::from_f64_columns(
        [("t", t.as_slice()), ("m", m.as_slice()), ("y", y.as_slice())],
        1,
    )
    .expect("a regular series");
    let query = MediationQuery::binary(v(0), v(2), [v(1)], MediationContrast::Mediated);
    let mut arena = CausalExprArena::new();
    let functional = arena.temporal_mediation_ate(
        query.treatment,
        query.outcome,
        &query.mediators,
        Value::f64(1.0),
        Value::f64(0.0),
    );
    let estimand = IdentifiedEstimand::temporal_mediation(
        "temporal_mediation.mediated",
        Arc::clone(&query.mediators),
        functional,
    );
    (data, query, estimand)
}

/// The temporal mediation estimator refuses a natural contrast without the alias option, equal
/// treatment levels, a non-observed-population target, a repeated mediator, a query without
/// mediators and an estimand of another method; the valid fit recovers the decomposition.
#[test]
fn s8_temporal_mediation_estimator_refuses_unsupported_contrasts_and_estimands() {
    let (data, query, estimand) = mediated_series(300);
    let estimator = TemporalMediationEstimator::new();

    let mut natural = query.clone();
    natural.contrast = MediationContrast::NaturalIndirect;
    let error = estimator.estimate(&data, &estimand, &natural, &ctx()).expect_err("no alias");
    assert_eq!(error.reason_code(), Some("required_option_missing"));
    // The alias option admits it.
    TemporalMediationEstimator::new()
        .with_allow_natural_controlled_alias(true)
        .estimate(&data, &estimand, &natural, &ctx())
        .expect("the declared alias");

    let mut equal = query.clone();
    equal.active = equal.control.clone();
    let error = estimator.estimate(&data, &estimand, &equal, &ctx()).expect_err("equal levels");
    assert!(
        matches!(&error, EstimationError::Unsupported { message }
            if *message == "active and control treatment levels must differ"),
        "{error:?}"
    );

    let mut treated = query.clone();
    treated.target_population = TargetPopulation::Treated;
    let error = estimator
        .estimate_with_extras(&data, &estimand, &treated, &[], &ctx())
        .expect_err("a sub-population target");
    assert!(matches!(error, EstimationError::TargetPopulation), "{error:?}");

    let repeated = IdentifiedEstimand::temporal_mediation(
        "temporal_mediation.mediated",
        Arc::<[VariableId]>::from(vec![v(1), v(1)]),
        estimand.functional,
    );
    let error = estimator
        .estimate_with_adjustment(&data, &repeated, &query, &[], &[], &ctx())
        .expect_err("a repeated mediator");
    assert!(
        matches!(&error, EstimationError::Unsupported { message }
            if message.contains("at least one mediator, each named once")),
        "{error:?}"
    );

    let mut no_mediators = query.clone();
    no_mediators.mediators = Arc::from(Vec::new());
    let error = estimator
        .estimate(&data, &estimand, &no_mediators, &ctx())
        .expect_err("a query without mediators");
    assert!(matches!(error, EstimationError::Query(_)), "{error:?}");

    let other_method = IdentifiedEstimand::backdoor(
        "backdoor.adjustment",
        Arc::<[VariableId]>::from(Vec::new()),
        estimand.functional,
    );
    let error = estimator
        .estimate(&data, &other_method, &query, &ctx())
        .expect_err("an estimand of another method");
    assert!(matches!(error, EstimationError::IncompatibleEstimand { .. }), "{error:?}");

    // Control: mediated 0.8 * 0.55, direct 0.25, total their sum.
    let estimate = estimator.estimate(&data, &estimand, &query, &ctx()).expect("a valid fit");
    let (total, direct, mediated) = (
        estimate.total.expect("a total"),
        estimate.direct.expect("a direct effect"),
        estimate.mediated.expect("a mediated effect"),
    );
    assert!((mediated - 0.44).abs() < 0.05, "mediated {mediated}");
    assert!((direct - 0.25).abs() < 0.05, "direct {direct}");
    assert!((total - (direct + mediated)).abs() < 1e-9, "total {total}");
}

/// The effect surface and the gap-window selection of the temporal mediation estimator carry
/// the estimator's refusals; the surface of a valid fit has all three components.
#[test]
fn s8_temporal_mediation_surface_and_window_selection_refuse_invalid_queries() {
    let (data, query, estimand) = mediated_series(300);
    let estimator = TemporalMediationEstimator::new();

    let mut natural = query.clone();
    natural.contrast = MediationContrast::NaturalDirect;
    let error = estimator.effect_surface(&data, &estimand, &natural, &ctx()).expect_err("no alias");
    assert_eq!(error.reason_code(), Some("required_option_missing"));

    let mut treated = query.clone();
    treated.target_population = TargetPopulation::Treated;
    let error = estimator
        .window_selection(&data, &estimand, &treated, &[], &ctx())
        .err()
        .expect("a sub-population target");
    assert!(matches!(error, EstimationError::TargetPopulation), "{error:?}");

    let repeated = IdentifiedEstimand::temporal_mediation(
        "temporal_mediation.mediated",
        Arc::<[VariableId]>::from(vec![v(1), v(1)]),
        estimand.functional,
    );
    let error = estimator
        .window_selection(&data, &repeated, &query, &[], &ctx())
        .err()
        .expect("a repeated mediator");
    assert!(matches!(error, EstimationError::Unsupported { .. }), "{error:?}");

    // Control: a complete series has its intact windows, and the surface is total = direct +
    // mediated with mediated 0.8 * 0.55.
    estimator
        .window_selection(&data, &estimand, &query, &[], &ctx())
        .expect("a valid gap-window selection");
    let surface =
        estimator.effect_surface(&data, &estimand, &query, &ctx()).expect("a valid surface");
    assert!((surface.mediated - 0.44).abs() < 0.05, "mediated {}", surface.mediated);
    assert!((surface.total - (surface.direct + surface.mediated)).abs() < 1e-9);
    assert_eq!(surface.conditional, None);
}

// -- transport scenario sets ------------------------------------------------------------------

const Z: u32 = 0;
const X: u32 = 1;
const Y: u32 = 2;

/// Source experiment `P(z, y | do(x = 1))` and target observational joint `P(z, x, y)`.
const SOURCE: [f64; 4] = [0.32, 0.08, 0.12, 0.48];
const TARGET: [f64; 8] = [0.3, 0.15, 0.2, 0.1, 0.05, 0.05, 0.05, 0.1];

fn scenario(name: &str, selections: &[u32]) -> TransportScenario {
    let mut graph = Admg::with_variables(3);
    for (a, b) in [(Z, X), (Z, Y), (X, Y)] {
        graph.insert_directed(node(a), node(b)).expect("an acyclic edge");
    }
    graph.insert_bidirected(node(X), node(Y)).expect("a bidirected edge");
    let selections = selections.iter().copied().map(v).collect::<Vec<_>>();
    TransportScenario {
        name: Arc::from(name),
        diagram: SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from(selections))
            .expect("a selection diagram"),
        weight: None,
        coordinates: [(Z, "z"), (X, "x"), (Y, "y")]
            .into_iter()
            .map(|(id, name)| ScenarioCoordinate {
                variable: v(id),
                name: Arc::from(name),
                domain: VariableDomain::Binary,
                unit: None,
            })
            .collect(),
    }
}

fn regime(id: u32, population: &str, interventions: &[u32], measured: &[u32]) -> EvidenceRegime {
    EvidenceRegime::try_new(
        RegimeId::from_raw(id),
        if interventions.is_empty() { RegimeKind::Observational } else { RegimeKind::Experimental },
        EvidenceKind::Available,
        interventions.iter().copied().map(v).collect::<Vec<_>>(),
        [],
        measured.iter().copied().map(v).collect::<Vec<_>>(),
        population,
        DistributionAvailability::Joint,
    )
    .expect("a regime")
}

fn axis(variable: u32, second: f64) -> DiscreteAxis {
    DiscreteAxis { variable: v(variable), values: Arc::from([Value::f64(0.0), Value::f64(second)]) }
}

/// The two laws over a `z` axis whose second value is `z_second`.
fn laws(z_second: f64) -> ExactTransportData {
    let source = ExactDiscreteLaw::try_new(
        "source",
        RegimeId::from_raw(1),
        [InterventionAssignment::concrete(v(X), Value::f64(1.0))],
        [axis(Z, z_second), axis(Y, 1.0)],
        SOURCE,
        "trial",
        LawTolerance::default(),
    )
    .expect("a source law");
    let target = ExactDiscreteLaw::try_new(
        "target",
        RegimeId::from_raw(0),
        [],
        [axis(Z, z_second), axis(X, 1.0), axis(Y, 1.0)],
        TARGET,
        "target",
        LawTolerance::default(),
    )
    .expect("a target law");
    ExactTransportData::try_new(vec![source, target], 1000).expect("compatible laws")
}

fn prepared_scenarios() -> PreparedScenarioSet {
    let set = TransportScenarioSet::try_new(vec![
        scenario("standardize", &[Z]),
        scenario("direct", &[]),
        scenario("outcome_shift", &[Y]),
        scenario("on_treatment", &[X]),
    ])
    .expect("a scenario set");
    let query = ClassicalTransportQuery {
        outcomes: Arc::from([v(Y)]),
        treatments: Arc::from([v(X)]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };
    let catalog = EvidenceCatalog::try_new(
        [],
        vec![regime(1, "source", &[X], &[Z, Y]), regime(0, "target", &[], &[Z, X, Y])],
        [],
        None,
    )
    .expect("a catalog");
    let decision = decide_transport_scenarios(
        &set,
        &query,
        &catalog,
        SearchLimits { operations: 100_000, depth: 256 },
        &ctx(),
    )
    .expect("a decision");
    prepare_transport_scenarios(
        decision,
        laws(1.0),
        Assignment::from_pairs([(v(X), Value::f64(1.0))]),
        ExactEvaluationLimits::default(),
        &ctx(),
    )
    .expect("a prepared scenario set")
}

/// New laws are checked against the set's shared coordinate schema: a law whose axis holds a
/// value outside a binary coordinate's domain is refused as a schema mismatch, and the
/// refreshed valid laws evaluate to the hand-derived envelope.
#[test]
fn s8_prepared_scenario_set_refresh_refuses_laws_outside_the_shared_schema() {
    let prepared: PreparedScenarioSet = prepared_scenarios();
    let error = prepared.refresh(laws(2.0), &ctx()).expect_err("a value outside the binary domain");
    assert_eq!(error.reason_code(), Some("schema_mismatch"), "{error}");
    assert!(error.to_string().contains("outside its declared"), "{error}");

    // Control: the same laws within the domain. Selection on z standardizes,
    // 0.75 * 0.2 + 0.25 * 0.8 = 0.35; the direct reading is 0.08 + 0.48 = 0.56.
    let refreshed = prepared.refresh(laws(1.0), &ctx()).expect("laws within the schema");
    let report = refreshed.evaluate(&ctx()).expect("an evaluation");
    let envelope = report.envelope.as_ref().expect("an envelope over identified scenarios");
    let mean = &envelope.means[0];
    assert!((mean.lower - 0.35).abs() < 1e-12, "lower {}", mean.lower);
    assert!((mean.upper - 0.56).abs() < 1e-12, "upper {}", mean.upper);
}

// -- shared fitted chain ----------------------------------------------------------------------

/// `x -> m -> y` with `m = 2 x + 0.3 e` and `y = 3 m + 0.3 e'`.
fn chain_data(n: usize) -> TabularData {
    let mut rng = Lcg(77);
    let x: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
    let m: Vec<f64> = x.iter().map(|x| 2.0 * x + 0.3 * rng.normal()).collect();
    let y: Vec<f64> = m.iter().map(|m| 3.0 * m + 0.3 * rng.normal()).collect();
    TabularData::from_f64_columns([("x", x.as_slice()), ("m", m.as_slice()), ("y", y.as_slice())])
        .expect("a three-column table")
}

fn chain_graph() -> Dag {
    let mut graph = Dag::with_variables(3);
    graph.insert_directed(node(0), node(1)).expect("an acyclic edge");
    graph.insert_directed(node(1), node(2)).expect("an acyclic edge");
    graph
}

fn fitted_chain(data: &TabularData) -> CompiledCausalModel {
    let compiled = CompiledCausalModel::compile(chain_graph()).expect("a DAG compiles");
    let (store, _) = MechanismRegistry::standard()
        .assign_and_fit(&compiled, data, SelectionPolicy::BestScore)
        .expect("a linear chain fits");
    compiled.with_mechanisms(store)
}

// -- fitted model simulation ------------------------------------------------------------------

/// The weighting do-sampler needs the treatment in the model, a non-negative matching window
/// and at least one unit at the do-value; a cancelled run stops. The control averages the
/// matched outcomes.
#[test]
fn s8_weighting_do_sampler_refuses_unmodelled_treatment_and_unmatched_levels() {
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(node(0), node(1)).expect("an acyclic edge");
    let model = CompiledCausalModel::compile(graph).expect("a DAG compiles");
    let x = [0.0, 1.0, 0.0, 1.0, 1.0];
    let y = [1.0, 3.0, 2.0, 5.0, 7.0];
    let data = TabularData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())])
        .expect("a two-column table");
    let sampler = WeightingDoSampler::new(v(0), v(1));

    // Control: the three rows with x = 1 have outcomes 3, 5, 7, whose mean is 5.
    let result = sampler.estimate(&model, &data, 1.0, &ctx()).expect("a matched do-value");
    assert_eq!(result.values.len(), 3);
    assert!((WeightingDoSampler::weighted_mean(&result) - 5.0).abs() < 1e-12);

    let error = sampler.estimate(&model, &data, 2.0, &ctx()).expect_err("no unit at the value");
    assert!(
        matches!(&error, ModelError::Numerical { message }
            if message.contains("no observational units match do-value")),
        "{error:?}"
    );
    let error = WeightingDoSampler::new(v(0), v(1))
        .with_root_match_tolerance(-1.0)
        .estimate(&model, &data, 1.0, &ctx())
        .expect_err("a negative matching window");
    assert!(
        matches!(&error, ModelError::Numerical { message }
            if message.contains("root match tolerance must be finite and >= 0")),
        "{error:?}"
    );
    let error = WeightingDoSampler::new(v(9), v(1))
        .estimate(&model, &data, 1.0, &ctx())
        .expect_err("a treatment outside the model");
    assert!(
        matches!(&error, ModelError::Shape { message } if message == "treatment not in model"),
        "{error:?}"
    );
    let cancelled = ctx();
    cancelled.cancellation.cancel();
    let error = sampler.estimate(&model, &data, 1.0, &cancelled).expect_err("a cancelled context");
    assert!(matches!(error, ModelError::Cancelled), "{error:?}");
}

// -- mechanism registry and path attribution --------------------------------------------------

/// The mechanism registry stops at the first poll when asked to cancel, refuses a constraint on
/// a variable the model lacks and two constraints on one variable; the fitted chain then feeds
/// path decomposition, which refuses an unknown outcome and sources one of which is an
/// ancestor of another, and reports the path product `2 * 3` of the fitted chain.
#[test]
fn s8_mechanism_registry_and_path_decomposition_refuse_inconsistent_requests() {
    let data = chain_data(200);
    let compiled = CompiledCausalModel::compile(chain_graph()).expect("a DAG compiles");
    let registry = MechanismRegistry::standard();

    let error = registry
        .assign_and_fit_polled(&compiled, &data, SelectionPolicy::BestScore, &|| true)
        .err()
        .expect("a polled stop");
    assert!(matches!(error, ModelError::Cancelled), "{error:?}");

    let unknown = SelectionOptions {
        constraints: vec![(v(9), NodeFamilyConstraint::default())],
        ..SelectionOptions::default()
    };
    let error = registry
        .assign_and_fit_with(&compiled, &data, SelectionPolicy::BestScore, &unknown)
        .err()
        .expect("a constraint on a variable outside the model");
    assert!(
        matches!(&error, ModelError::InvalidSelection { message }
            if message.contains("is not in the model")),
        "{error:?}"
    );
    let twice = SelectionOptions {
        constraints: vec![
            (v(0), NodeFamilyConstraint::default()),
            (v(0), NodeFamilyConstraint::default()),
        ],
        ..SelectionOptions::default()
    };
    let error = registry
        .assign_and_fit_with(&compiled, &data, SelectionPolicy::BestScore, &twice)
        .err()
        .expect("two constraints on one variable");
    assert!(
        matches!(&error, ModelError::InvalidSelection { message }
            if message.contains("has more than one constraint")),
        "{error:?}"
    );

    // Control: the unconstrained fit assigns a mechanism to each of the three nodes.
    let (store, assignments) = registry
        .assign_and_fit(&compiled, &data, SelectionPolicy::BestScore)
        .expect("a linear chain fits");
    assert_eq!(assignments.len(), 3);
    let model = compiled.with_mechanisms(store);

    let error = antecedent::gcm::path_decompose(&model, &[v(0)], v(9), 10, 8, &ctx())
        .err()
        .expect("an outcome outside the model");
    assert!(
        matches!(&error, AttributionError::MissingVariable { kind, id }
            if *kind == "outcome" && *id == v(9)),
        "{error:?}"
    );
    let error = antecedent::gcm::path_decompose(&model, &[v(0), v(1)], v(2), 10, 8, &ctx())
        .err()
        .expect("one source is an ancestor of the other");
    assert!(matches!(error, AttributionError::Unsupported { .. }), "{error:?}");

    // Control: x -> m -> y with slopes 2 and 3 has the single path product 6.
    let result = antecedent::gcm::path_decompose(&model, &[v(0)], v(2), 10, 8, &ctx())
        .expect("a valid decomposition");
    assert_eq!(result.path_breakdown.len(), 1);
    assert!((result.total_change - 6.0).abs() < 0.2, "total {}", result.total_change);
}

// -- intrinsic influence ----------------------------------------------------------------------

/// Intrinsic influence refuses an undeclared noise independence, settings that give no
/// simulation error, and a bootstrap of temporal runs without a block refit law; a declared
/// Markovian chain attributes the variance of its outcome to the noise terms of all three
/// variables.
#[test]
fn s8_intrinsic_influence_with_temporal_runs_refuses_invalid_declarations() {
    let data = chain_data(200);
    let model = fitted_chain(&data);
    let query = IntrinsicInfluenceQuery::new(v(2)).with_simulation(16, 4, 2);

    let error = intrinsic_influence_with_temporal_runs(
        &model,
        NoiseIndependence::Undeclared,
        None,
        &query,
        None,
        None,
        &ctx(),
    )
    .err()
    .expect("no noise independence declaration");
    assert!(
        error.to_string().contains(
            antecedent_core::reason_details::intrinsic_influence::NOISE_INDEPENDENCE_UNDECLARED
        ),
        "{error}"
    );

    // A replicate count of one has no simulation error.
    let one_replicate = IntrinsicInfluenceQuery::new(v(2)).with_simulation(16, 4, 1);
    let error = intrinsic_influence_with_temporal_runs(
        &model,
        NoiseIndependence::Declared,
        None,
        &one_replicate,
        None,
        None,
        &ctx(),
    )
    .err()
    .expect("a single replicate batch");
    let rendered = error.to_string();
    assert!(
        rendered.contains(antecedent_core::reason_details::intrinsic_influence::INVALID_SETTINGS),
        "{rendered}"
    );
    assert!(rendered.contains("must each be at least 2"), "{rendered}");

    // A bootstrap over temporal runs needs a block refit law; the default is a row bootstrap.
    let runs = [0..100usize, 100..200usize];
    let row_bootstrap = query.clone().with_fit_bootstrap(10);
    let error = intrinsic_influence_with_temporal_runs(
        &model,
        NoiseIndependence::Declared,
        Some(&data),
        &row_bootstrap,
        Some(&runs),
        None,
        &ctx(),
    )
    .err()
    .expect("temporal runs with a row bootstrap");
    assert!(
        matches!(&error, AttributionError::InvalidInput { message }
            if *message == "temporal runs require a temporal block refit law"),
        "{error:?}"
    );

    // Control: a declared Markovian chain has one noise source per variable.
    let result = intrinsic_influence_with_temporal_runs(
        &model,
        NoiseIndependence::Declared,
        None,
        &query,
        None,
        None,
        &ctx(),
    )
    .expect("a declared Markovian chain");
    assert_eq!(result.sources.len(), 3);
    assert_eq!(result.target, v(2));
}

// -- local cyclic callbacks -------------------------------------------------------------------

/// `f(x) = intercept + weights . x` over the declared reads, with its own derivative list.
struct Affine {
    id: &'static str,
    reads: Vec<usize>,
    intercept: f64,
    weights: Vec<f64>,
    gradient: Vec<f64>,
}

impl Affine {
    fn new(id: &'static str, reads: &[usize], intercept: f64, weights: &[f64]) -> Box<Self> {
        Box::new(Self {
            id,
            reads: reads.to_vec(),
            intercept,
            weights: weights.to_vec(),
            gradient: weights.to_vec(),
        })
    }
}

impl LocalCyclicMechanism for Affine {
    fn id(&self) -> &str {
        self.id
    }

    fn reads(&self) -> &[usize] {
        &self.reads
    }

    fn evaluate(&self, inputs: &[f64]) -> Result<(f64, Vec<f64>), EquilibriumError> {
        let value =
            self.intercept + inputs.iter().zip(&self.weights).map(|(x, w)| x * w).sum::<f64>();
        Ok((value, self.gradient.clone()))
    }
}

fn invalid(message: &str) -> EquilibriumError {
    EquilibriumError::Invalid(message.to_owned())
}

/// `x0 = 1 + 0.2 x0 + 0.4 x1` and `x1 = 0.5 x0`, with additive noise.
fn feedback() -> LocalCyclicModel {
    LocalCyclicModel {
        mechanisms: vec![
            Affine::new("a", &[0, 1], 1.0, &[0.2, 0.4]),
            Affine::new("b", &[0], 0.0, &[0.5]),
        ],
    }
}

/// A local callback model needs unique mechanism identities and in-range, non-repeating reads,
/// finite inputs of the model's size, a valid policy, distinct in-range clamps and callbacks
/// whose derivatives match their reads. The valid feedback model abduces and solves to the
/// hand-derived values.
#[test]
fn s8_local_cyclic_model_refuses_malformed_callbacks_inputs_and_clamps() {
    let policy = LocalCyclicPolicy::default();
    let zeros = [0.0, 0.0];

    let duplicate = LocalCyclicModel {
        mechanisms: vec![Affine::new("a", &[0], 0.0, &[0.5]), Affine::new("a", &[0], 0.0, &[0.5])],
    };
    assert_eq!(
        duplicate.solve(&zeros, &[], &zeros, policy, &ctx()).err(),
        Some(invalid("local mechanism identity/reads"))
    );
    let out_of_range = LocalCyclicModel {
        mechanisms: vec![Affine::new("a", &[5], 0.0, &[0.5]), Affine::new("b", &[], 0.0, &[])],
    };
    assert_eq!(
        out_of_range.abduce(&zeros, policy, &ctx()).err(),
        Some(invalid("local mechanism identity/reads"))
    );
    let repeated_read = LocalCyclicModel {
        mechanisms: vec![
            Affine::new("a", &[0, 0], 0.0, &[0.1, 0.1]),
            Affine::new("b", &[], 0.0, &[]),
        ],
    };
    assert_eq!(
        repeated_read.abduce(&zeros, policy, &ctx()).err(),
        Some(invalid("local mechanism identity/reads"))
    );

    let model = feedback();
    // Inputs of another size than the model, and non-finite values.
    assert_eq!(
        model.solve(&[0.0], &[], &zeros, policy, &ctx()).err(),
        Some(invalid("local solve inputs/policy"))
    );
    assert_eq!(
        model.solve(&zeros, &[], &[f64::NAN, 0.0], policy, &ctx()).err(),
        Some(invalid("local solve inputs/policy"))
    );
    assert_eq!(
        model
            .solve(&zeros, &[], &zeros, LocalCyclicPolicy { tolerance: 0.0, ..policy }, &ctx())
            .err(),
        Some(invalid("local solve inputs/policy"))
    );
    assert_eq!(
        model
            .solve(&zeros, &[], &zeros, LocalCyclicPolicy { max_iterations: 0, ..policy }, &ctx())
            .err(),
        Some(invalid("local solve inputs/policy"))
    );
    // A clamp on a variable twice, outside the model, or at a non-finite value.
    for clamps in [
        vec![Clamp { variable: 0, value: 1.0 }, Clamp { variable: 0, value: 2.0 }],
        vec![Clamp { variable: 2, value: 1.0 }],
        vec![Clamp { variable: 1, value: f64::INFINITY }],
    ] {
        assert_eq!(
            model.solve(&zeros, &clamps, &zeros, policy, &ctx()).err(),
            Some(invalid("local clamp"))
        );
    }
    // A factual state of another size or with a non-finite value.
    assert_eq!(
        model.abduce(&[0.3], policy, &ctx()).err(),
        Some(invalid("local factual state/policy"))
    );
    assert_eq!(
        model.abduce(&[0.3, f64::NAN], policy, &ctx()).err(),
        Some(invalid("local factual state/policy"))
    );
    assert_eq!(
        model.abduce(&[0.3, 0.7], LocalCyclicPolicy { max_evaluations: 0, ..policy }, &ctx()).err(),
        Some(invalid("local factual state/policy"))
    );
    // A callback that reports one derivative for two reads.
    let mut malformed = Affine::new("a", &[0], 1.0, &[0.5]);
    malformed.gradient = Vec::new();
    let broken = LocalCyclicModel { mechanisms: vec![malformed, Affine::new("b", &[], 0.0, &[])] };
    assert_eq!(
        broken.solve(&zeros, &[], &zeros, policy, &ctx()).err(),
        Some(invalid("local callback returned nonfinite value or malformed derivatives"))
    );

    // Control: noise is the factual state less the callbacks at it,
    // 0.3 - (1 + 0.2 * 0.3 + 0.4 * 0.7) = -1.04 and 0.7 - 0.5 * 0.3 = 0.55; with no noise the
    // fixed point solves x0 = 1 + 0.2 x0 + 0.2 x0, so x0 = 1 / 0.6 and x1 = x0 / 2.
    let noise = model.abduce(&[0.3, 0.7], policy, &ctx()).expect("a valid factual state");
    assert!((noise[0] + 1.04).abs() < 1e-12 && (noise[1] - 0.55).abs() < 1e-12, "{noise:?}");
    let solved = model.solve(&zeros, &[], &zeros, policy, &ctx()).expect("a convergent model");
    assert!((solved.values[0] - 1.0 / 0.6).abs() < 1e-9);
    assert!((solved.values[1] - 0.5 / 0.6).abs() < 1e-9);
}

// -- per-population discovery -----------------------------------------------------------------

/// `a -> c <- b`, `c -> d` with the `a -> c` coefficient `a_to_c`.
fn collider_table(n: usize, seed: u64, a_to_c: f64) -> TabularData {
    let mut rng = Lcg(seed);
    let (mut c0, mut c1, mut c2, mut c3) = (vec![], vec![], vec![], vec![]);
    for _ in 0..n {
        let a = rng.normal();
        let b = rng.normal();
        let c = a_to_c * a + 0.9 * b + 0.5 * rng.normal();
        let d = 0.9 * c + 0.5 * rng.normal();
        c0.push(a);
        c1.push(b);
        c2.push(c);
        c3.push(d);
    }
    TabularData::from_f64_columns([
        ("a", c0.as_slice()),
        ("b", c1.as_slice()),
        ("c", c2.as_slice()),
        ("d", c3.as_slice()),
    ])
    .expect("a four-column table")
}

const DISCOVERY_SEED: u64 = 20_240_611;

fn discovery_contract() -> StaticDiscoveryContract {
    let mut contract = StaticDiscoveryContract::new(
        StaticAlgorithm::Pc,
        (0..4).map(v).collect(),
        CiTestSpec::named("parcorr"),
        DISCOVERY_SEED,
    );
    contract.constraints.alpha = 0.01;
    contract.fdr = None;
    contract
}

/// Per-population discovery needs two populations, each labelled and distinct, declares no
/// pooled search, and refuses populations holding content-identical rows; a refused request
/// retains nothing, and the valid request reports every population.
#[test]
fn s8_per_population_discovery_refuses_pooled_or_unlabelled_populations() {
    use antecedent_core::reason_details::selective_discovery as detail;

    let north = collider_table(300, 101, 0.9);
    let south = collider_table(300, 202, 0.0);
    let ctx = ExecutionContext::for_tests(DISCOVERY_SEED);
    let mut driver = PerPopulationDiscovery::new();
    let rows = |label_a: &'static str, label_b: &'static str| {
        [
            PopulationRows { population: label_a, data: &north },
            PopulationRows { population: label_b, data: &south },
        ]
    };

    let one = [PopulationRows { population: "north", data: &north }];
    let error = driver.run(&discovery_contract(), &one, &ctx).err().expect("one population");
    assert_eq!(error.code(), Some("invalid_argument"));
    assert_eq!(error.detail(), Some(detail::POPULATIONS_MISSING));

    let error = driver
        .run(&discovery_contract(), &rows("north", "north"), &ctx)
        .err()
        .expect("a repeated label");
    assert_eq!(error.detail(), Some(detail::POPULATION_REPEATED));

    let error =
        driver.run(&discovery_contract(), &rows("north", "  "), &ctx).err().expect("a blank label");
    assert_eq!(error.detail(), Some(detail::POPULATION_MISSING));

    let mut pooled = discovery_contract();
    pooled.additional_populations.push("extra".to_owned());
    let error = driver.run(&pooled, &rows("north", "south"), &ctx).err().expect("a pooled search");
    assert_eq!(error.code(), Some("route_not_supported"));
    assert_eq!(error.detail(), Some(detail::POOLED_POPULATION_SEARCH));

    let duplicated = [
        PopulationRows { population: "north", data: &north },
        PopulationRows { population: "relabelled", data: &north },
    ];
    let error = driver.run(&discovery_contract(), &duplicated, &ctx).err().expect("identical rows");
    assert_eq!(error.detail(), Some(detail::POOLED_POPULATION_DATA));

    // Nothing was retained by any refused request.
    assert!(driver.report().is_none());
    assert!(driver.adapter("north").is_none());

    // Control: two labelled populations with their own rows are discovered separately.
    let report = driver
        .run(&discovery_contract(), &rows("north", "south"), &ctx)
        .expect("two populations with their own rows");
    let labels: Vec<&str> = report.populations.iter().map(|p| p.population.as_str()).collect();
    assert_eq!(labels, ["north", "south"]);
    assert!(driver.report().is_some());
}

// -- classical transport identification -------------------------------------------------------

fn transport_diagram() -> SelectionDiagram {
    let mut graph = Admg::with_variables(2);
    graph.insert_directed(node(0), node(1)).expect("an acyclic edge");
    SelectionDiagram::try_new(graph, Vec::<VariableId>::new()).expect("a selection diagram")
}

fn transport_query(
    outcomes: &[u32],
    treatments: &[u32],
    source: &str,
    target: &str,
) -> ClassicalTransportQuery {
    ClassicalTransportQuery {
        outcomes: outcomes.iter().copied().map(v).collect(),
        treatments: treatments.iter().copied().map(v).collect(),
        source: Arc::from(source),
        target: Arc::from(target),
    }
}

/// A classical transport query names outcomes, distinct treatments and distinct source and
/// target populations, all variables of the diagram, with no outcome also intervened on. The
/// unconfounded effect of `x` on `y` is identified from the target alone.
#[test]
fn s8_classical_transport_identification_refuses_malformed_queries() {
    let diagram = transport_diagram();
    let limits = SidLimits::default();
    let run = |query: &ClassicalTransportQuery| {
        antecedent::identify::identify_classical_transport(&diagram, query, limits, &ctx())
    };
    let invalid_query = |query: &ClassicalTransportQuery, expected: &str| {
        let error = run(query).err().expect("a malformed query");
        assert!(
            matches!(&error, IdentificationError::InvalidInput { message }
                if message.starts_with("transport.invalid_query") && message.contains(expected)),
            "{expected}: {error:?}"
        );
    };

    invalid_query(&transport_query(&[1], &[0], "source", "source"), "invalid classical");
    invalid_query(&transport_query(&[], &[0], "source", "target"), "invalid classical");
    invalid_query(&transport_query(&[1], &[0], "", "target"), "invalid classical");
    invalid_query(&transport_query(&[1], &[0, 0], "source", "target"), "duplicate");
    invalid_query(&transport_query(&[1], &[1], "source", "target"), "overlap");
    let error = run(&transport_query(&[9], &[0], "source", "target")).err().expect("unknown id");
    assert!(matches!(error, IdentificationError::UnknownVariable { .. }), "{error:?}");

    // Control: with no confounding and no selection, P(y | do(x)) is identified.
    let result = run(&transport_query(&[1], &[0], "source", "target")).expect("a valid query");
    assert!(matches!(result, ClassicalTransportResult::Identified(_)));
}
