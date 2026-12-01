//! Engineering tests of the surface `calibration_backlog.rs` covers. `calibration_backlog.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

mod common;

use std::sync::Arc;

use antecedent::{AcceptedGraph, BayesianConfig, InferenceMode, RefuteSuite, Study, StudyResult};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, ContinuousDomain, ExecutionContext, GridSpec, Intervention,
    Lag, MediationContrast, MediationQuery, ResponseFunctional, ResponseQuery, ResponseUncertainty,
    TemporalPolicy, TemporalResponseSpec, Value, VariableId,
};
use antecedent_data::{TableView, TabularData, TimeSeriesData};
use antecedent_graph::{
    Admg, DenseNodeId, Endpoint, MarkedEdge, MiddleMark, Pag, TemporalCpdag,
    TieredBackground, WithinTier,
};
use common::calibration::{
    gaussian, grid_n,
};
use common::calibration_bind::constructions;
use common::fixtures::{self, mediation_cpdag_two, mediation_series};
use common::reported::{
    posterior_pair, response_band, response_scalar,
};

const MEDIATION_N: usize = 160;
const P_Y1_DO_T1: f64 = 0.57;

fn bayes() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::laplace())
}

fn mediation_query(contrast: MediationContrast) -> CausalQuery {
    CausalQuery::Mediation(
        MediationQuery::binary(
            VariableId::from_raw(0),
            VariableId::from_raw(2),
            [VariableId::from_raw(1)],
            contrast,
        )
        .with_horizons(vec![1])
        .unwrap(),
    )
}

fn intervention_query() -> CausalQuery {
    CausalQuery::Response(ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: VariableId::from_raw(2),
        interventions: Arc::from([Intervention::set(VariableId::from_raw(0), Value::f64(1.0))]),
    }))
}

fn scored_column(result: &StudyResult) -> Option<usize> {
    let posterior = result.posterior.as_ref()?;
    Some(posterior.effect_column().unwrap_or(0))
}

fn posterior_intervals(result: &StudyResult) -> [Option<(f64, f64)>; 2] {
    scored_column(result).map_or([None, None], |column| posterior_pair(result, column))
}

fn assert_posterior_quantile(study: &Study, result: &StudyResult) {
    let contract = study.inspect().expect("inspect");
    let reported = constructions(&contract, result);
    let methods: Vec<&str> =
        reported.iter().map(|(construction, _, _)| construction.interval_method.as_str()).collect();
    assert!(
        methods.contains(&"posterior_quantile"),
        "the execution reported {methods:?}, not posterior_quantile"
    );
}

/// A published interval must sit on the derived truth: within twice its own half-width of the
/// midpoint (about 3.9 standard errors at the 95% level), so an unadjusted or biased estimate
/// that merely produces some interval fails.
fn assert_on_truth(label: &str, lower: f64, upper: f64, truth: f64) {
    let (mid, half) = (f64::midpoint(lower, upper), (upper - lower) / 2.0);
    assert!(half > 0.0, "{label}: degenerate interval [{lower}, {upper}]");
    assert!(
        (mid - truth).abs() <= 2.0 * half,
        "{label}: interval [{lower}, {upper}] is not centred on the derived truth {truth}"
    );
}

fn uniform(seed: u64) -> impl FnMut() -> f64 {
    common::calibration::uniform(seed, 0xF0_0D00_0F0D)
}

fn frontdoor_data(n: usize, seed: u64) -> TabularData {
    let mut u01 = uniform(seed);
    let (mut t, mut m, mut y) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let u = f64::from(u01() < 0.5);
        t[i] = f64::from(u01() < 0.3 + 0.4 * u);
        m[i] = f64::from(u01() < 0.2 + 0.6 * t[i]);
        y[i] = f64::from(u01() < 0.1 + 0.4 * m[i] + 0.3 * u);
    }
    TabularData::from_f64_columns([("t", t.as_slice()), ("m", m.as_slice()), ("y", y.as_slice())])
        .unwrap()
}

fn frontdoor_admg() -> Admg {
    let mut graph = Admg::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
    graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
    graph
}

fn run_mediation(
    kappa: f64,
    n: usize,
    accepted: bool,
    suite: RefuteSuite,
    seed: u64,
) -> Option<(Study, StudyResult)> {
    run_mediation_contrast(kappa, n, MediationContrast::Mediated, accepted, suite, seed)
}

fn run_mediation_contrast(
    kappa: f64,
    n: usize,
    contrast: MediationContrast,
    accepted: bool,
    suite: RefuteSuite,
    seed: u64,
) -> Option<(Study, StudyResult)> {
    let data = mediation_series(n, kappa, seed);
    let builder = Study::series(data);
    let builder = if accepted {
        builder.graph(AcceptedGraph::temporal_cpdag(mediation_cpdag_two()).ok()?)
    } else {
        builder.graph(mediation_cpdag_two())
    };
    let study =
        builder.query(mediation_query(contrast)).inference(bayes()).refute(suite).build().ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

fn run_intervention(
    n: usize,
    accepted: bool,
    suite: RefuteSuite,
    seed: u64,
) -> Option<(Study, StudyResult)> {
    let data = frontdoor_data(n, seed);
    let builder = Study::tabular(data);
    let builder = if accepted {
        builder.graph(AcceptedGraph::from(frontdoor_admg()))
    } else {
        builder.graph(frontdoor_admg())
    };
    let study =
        builder.query(intervention_query()).inference(bayes()).refute(suite).build().ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

fn same_interval<R>(run: R, intervals: [Option<(f64, f64)>; 2])
where
    R: Fn(bool, RefuteSuite) -> Option<(Study, StudyResult)>,
{
    for (accepted, suite) in
        [(true, RefuteSuite::None), (false, RefuteSuite::Cheap), (false, RefuteSuite::Full)]
    {
        let (_, other) = run(accepted, suite).expect("supported coordinate");
        assert_eq!(posterior_intervals(&other), intervals, "accepted={accepted} {suite:?}");
    }
}

fn publishes_mediation(kappa: f64, seed: u64) {
    let n = grid_n(MEDIATION_N) / 2;
    let (study, result) =
        run_mediation(kappa, n, false, RefuteSuite::None, seed).expect("mediation runs");
    assert_posterior_quantile(&study, &result);
    let intervals = posterior_intervals(&result);
    let (lower, upper) = intervals[0].expect("agreeing completions publish the posterior");
    assert_on_truth("mediated effect", lower, upper, fixtures::mediation_truth());
    same_interval(|accepted, suite| run_mediation(kappa, n, accepted, suite, seed), intervals);
}

#[test]
fn temporal_cpdag_mediation_bayesian_confounded_publishes_posterior_quantile() {
    publishes_mediation(fixtures::MED_KAPPA, 0x110_0411);
}

#[test]
fn temporal_cpdag_mediation_bayesian_unconfounded_publishes_posterior_quantile() {
    publishes_mediation(0.0, 0x110_0412);
}

#[test]
fn intervention_response_admg_bayesian_publishes_posterior_quantile() {
    let n = 400;
    let seed = 0x110_0413;
    let (study, result) =
        run_intervention(n, false, RefuteSuite::None, seed).expect("intervention runs");
    assert_eq!(result.logical_plan.estimator.as_deref(), Some("functional.effect"));
    assert_posterior_quantile(&study, &result);
    let intervals = posterior_intervals(&result);
    let (lower, upper) = intervals[0].expect("the intervention publishes the posterior");
    assert_on_truth("P(Y=1 | do(T=1))", lower, upper, P_Y1_DO_T1);
    same_interval(|accepted, suite| run_intervention(n, accepted, suite, seed), intervals);
}

const PAG_GRID: [f64; 5] = [-1.0, -0.5, 0.0, 0.5, 1.0];
const ADMG_CURVE: [f64; 2] = [0.0, 1.0];
const ADMG_CURVE_TRUTH: [f64; 2] = [0.33, 0.57];

fn d(i: u32) -> DenseNodeId {
    DenseNodeId::from_raw(i)
}

fn assert_interval_method(study: &Study, result: &StudyResult, method: &str) {
    let contract = study.inspect().expect("inspect");
    let reported = constructions(&contract, result);
    let methods: Vec<&str> =
        reported.iter().map(|(construction, _, _)| construction.interval_method.as_str()).collect();
    assert!(methods.contains(&method), "the execution reported {methods:?}, not {method}");
}

fn pag_data(n: usize, seed: u64) -> TabularData {
    let mut g = common::calibration::gaussian(seed);
    let (mut t, mut y, mut z, mut r) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        z[i] = g();
        r[i] = g();
        t[i] = 0.5 * z[i] + 0.4 * r[i] + g();
        y[i] = 1.0 + 2.0 * t[i] + 0.8 * z[i] + g();
    }
    TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
        ("r", r.as_slice()),
    ])
    .unwrap()
}

fn agreeing_pag() -> Pag {
    let mut pag = Pag::with_variables(4);
    for (a, b, at_a, at_b) in [
        (3, 0, Endpoint::Circle, Endpoint::Arrow),
        (2, 0, Endpoint::Circle, Endpoint::Arrow),
        (2, 1, Endpoint::Tail, Endpoint::Arrow),
        (0, 1, Endpoint::Tail, Endpoint::Arrow),
    ] {
        pag.insert_marked(MarkedEdge { a: d(a), b: d(b), at_a, at_b, middle: MiddleMark::Empty })
            .unwrap();
    }
    pag
}

fn pag_level_query(level: f64) -> ResponseQuery {
    ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: VariableId::from_raw(1),
        interventions: Arc::from([Intervention::set(VariableId::from_raw(0), Value::f64(level))]),
    })
}

fn pag_curve_query() -> ResponseQuery {
    ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(PAG_GRID.to_vec().into()),
        ),
    })
}

fn run_pag(
    query: ResponseQuery,
    n: usize,
    accepted: bool,
    seed: u64,
) -> Option<(Study, StudyResult)> {
    let data = pag_data(n, seed);
    let builder = Study::tabular(data);
    let builder = if accepted {
        builder.graph(AcceptedGraph::from(agreeing_pag()))
    } else {
        builder.graph(agreeing_pag())
    };
    let study = builder
        .query(CausalQuery::Response(query))
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .build()
        .ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

fn admg_curve_query() -> ResponseQuery {
    ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(2),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(ADMG_CURVE.to_vec().into()),
        ),
    })
}

fn run_admg_curve(n: usize, accepted: bool, seed: u64) -> Option<(Study, StudyResult)> {
    let data = frontdoor_data(n, seed);
    let builder = Study::tabular(data);
    let builder = if accepted {
        builder.graph(AcceptedGraph::from(frontdoor_admg()))
    } else {
        builder.graph(frontdoor_admg())
    };
    let study = builder
        .query(CausalQuery::Response(admg_curve_query()))
        .inference(bayes())
        .refute(RefuteSuite::None)
        .build()
        .ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

#[test]
fn intervention_response_pag_frequentist_publishes_analytic_se() {
    let seed = 0x110_0420;
    let (study, result) =
        run_pag(pag_level_query(1.0), 800, false, seed).expect("pag intervention runs");
    assert_eq!(result.logical_plan.estimator.as_deref(), Some("response.intervention_gcomp"));
    assert_interval_method(&study, &result, "analytic_se");
    let interval = response_scalar(&result);
    // y = 1 + 2 t + 0.8 z + e with z mean zero: E[Y | do(t = 1)] = 3.
    let (lower, upper, ..) = interval.expect("scalar interval");
    assert_on_truth("E[Y | do(t=1)]", lower, upper, 3.0);
    let (_, accepted) = run_pag(pag_level_query(1.0), 800, true, seed).expect("accepted pag");
    assert_eq!(response_scalar(&accepted), interval);
}

#[test]
fn response_curve_pag_frequentist_publishes_analytic_se() {
    let seed = 0x110_0421;
    let (study, result) = run_pag(pag_curve_query(), 800, false, seed).expect("pag curve runs");
    assert_eq!(result.logical_plan.estimator.as_deref(), Some("response.kennedy_dr"));
    assert_interval_method(&study, &result, "analytic_se");
    let band = response_band(&result).expect("pointwise band");
    assert_eq!(band.0.len(), PAG_GRID.len());
    for (i, dose) in PAG_GRID.iter().enumerate() {
        assert_on_truth(&format!("E[Y | do(t={dose})]"), band.0[i], band.1[i], 1.0 + 2.0 * dose);
    }
    let (_, accepted) = run_pag(pag_curve_query(), 800, true, seed).expect("accepted pag");
    assert_eq!(response_band(&accepted), Some(band));
}

#[test]
fn response_curve_admg_bayesian_publishes_posterior_quantile() {
    let seed = 0x110_0422;
    let (study, result) = run_admg_curve(400, false, seed).expect("admg curve runs");
    assert_eq!(result.logical_plan.estimator.as_deref(), Some("functional.effect"));
    assert_interval_method(&study, &result, "posterior_quantile");
    let band = response_band(&result).expect("pointwise credible band");
    assert_eq!(band.0.len(), ADMG_CURVE.len());
    for (i, truth) in ADMG_CURVE_TRUTH.iter().enumerate() {
        assert_on_truth("front-door curve", band.0[i], band.1[i], *truth);
    }
    let (_, accepted) = run_admg_curve(400, true, seed).expect("accepted admg");
    assert_eq!(response_band(&accepted), Some(band));
}

// ---------------------------------------------------------------------------
// Frequentist ADMG general-ID Response twins of the Bayesian ADMG tests above.
// `.inference(Frequentist)` + `.bootstrap_replicates(199)` routes the general-ID
// front-door Response through `FunctionalEffect::estimate`, publishing a normal
// interval from the 199-replicate front-door plug-in bootstrap SE. The reported
// interval method is `bootstrap_se` (estimator `functional.effect`), a third,
// distinct interval method beside the Bayesian `posterior_quantile` and the PAG
// `analytic_se` cells.
//
// Truth derivations (both from `frontdoor_data`, the binary front door
// T -> M -> Y with the T <-> Y bidirected confounder; identical to the Bayesian
// twins' constants). The front-door functional is
//   E[Y | do(T=t)] = sum_m P(M=m | T=t) * sum_{t'} P(T=t') * E[Y | M=m, T=t'].
// Evaluated on the population CPTs of `frontdoor_data` it is 0.33 at t=0 and 0.57
// at t=1 (`ADMG_CURVE_TRUTH`); the scalar `InterventionResponse` at t=1 is
// `P_Y1_DO_T1 = 0.57`. These are the same values `pag_admg_numeric_pins.rs`
// pins the plug-in against and that the Bayesian coverage twins record.
// ---------------------------------------------------------------------------

const UNKNOWN_TRUTH: [f64; 2] = [1.0, -1.0];

fn unknown_data(n: usize, seed: u64) -> TabularData {
    let mut noise = gaussian(seed);
    let (mut era, mut t, mut m, mut y) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        era[i] = noise();
        t[i] = 0.8 * era[i] + noise();
        m[i] = t[i] + 0.2 * era[i] + 0.5 * noise();
        y[i] = -t[i] + 2.0 * m[i] + 0.2 * era[i] + noise();
    }
    TabularData::from_f64_columns([
        ("era", era.as_slice()),
        ("t", t.as_slice()),
        ("m", m.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap()
}

fn run_unknown(n: usize, seed: u64) -> Option<(Study, StudyResult)> {
    let data = unknown_data(n, seed);
    let schema = data.schema().clone();
    let background = TieredBackground::from_named(
        &schema,
        &[vec!["era"], vec!["t", "m"], vec!["y"]],
        WithinTier::Unknown,
    )
    .ok()?;
    let query = AverageEffectQuery::binary_ate(schema.id_of("t").ok()?, schema.id_of("y").ok()?);
    let study = Study::tabular(data)
        .tiered_background(background)
        .ok()?
        .query(query)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

/// Joint coverage as one interval of the summed band width: truth `0` lies
/// inside exactly when both scenario truths lie in their max-t bands.
fn joint_band_interval(result: &StudyResult) -> Option<(f64, f64)> {
    let bands = result.estimate().as_effect().unwrap().scenarios.intervals.as_ref()?;
    if bands.len() != UNKNOWN_TRUTH.len() {
        return None;
    }
    let covered =
        bands.iter().zip(UNKNOWN_TRUTH).all(|(&(lo, hi), truth)| lo <= truth && truth <= hi);
    let width = bands.iter().map(|(lo, hi)| hi - lo).sum::<f64>();
    Some(if covered { (-width / 2.0, width / 2.0) } else { (1.0, 1.0 + width) })
}

#[test]
fn average_effect_unknown_publishes_simultaneous_band() {
    let (study, result) = run_unknown(400, 0x110_0430).expect("unknown orientation runs");
    assert_eq!(result.logical_plan.estimator.as_deref(), Some("linear.adjustment.ate"));
    assert_interval_method(&study, &result, "simultaneous_band");
    // Both scenario truths lie inside their simultaneous bands: the joint interval is the
    // covered branch, which brackets zero.
    let (lower, upper) = joint_band_interval(&result).expect("two scenario bands");
    assert!(
        lower < 0.0 && 0.0 < upper,
        "scenario truths {UNKNOWN_TRUTH:?} not covered: [{lower}, {upper}]"
    );
}

fn temporal_response(horizons: &[u32]) -> TemporalResponseSpec {
    TemporalResponseSpec::new(horizons.to_vec(), TemporalPolicy::pulse(-1), None).unwrap()
}

/// Series DGP for the temporal-class fixtures: `z ~ N(0,1)`, `w = 0.4 z + eps`,
/// `t = 0.5 z + 0.4 w + eps`, `y[s] = 1 + 2 t[s-1] + 0.8 z[s-1] + eps`. `t` has
/// two contemporaneous parents, the confounder `z` (also a parent of `y`) and
/// `w` (a child of `z`, no path to `y`); `w`'s arrowhead into `t` with no
/// adjacency to `y` is the visibility witness that makes the lag-1 `t -> y`
/// edge visible under a PAG, mirroring the static `agreeing_pag`'s `r`.
fn agreeing_temporal_series(n: usize, seed: u64) -> TimeSeriesData {
    const BURN: usize = 10;
    let len = n + BURN;
    let mut noise = gaussian(seed);
    let (mut t, mut y, mut z, mut w) =
        (vec![0.0; len], vec![0.0; len], vec![0.0; len], vec![0.0; len]);
    for s in 0..len {
        z[s] = noise();
        w[s] = 0.4 * z[s] + noise();
        t[s] = 0.5 * z[s] + 0.4 * w[s] + noise();
        let (t_lag, z_lag) = if s == 0 { (0.0, 0.0) } else { (t[s - 1], z[s - 1]) };
        y[s] = 1.0 + 2.0 * t_lag + 0.8 * z_lag + noise();
    }
    TimeSeriesData::from_f64_columns(
        [("t", &t[BURN..]), ("y", &y[BURN..]), ("z", &z[BURN..]), ("w", &w[BURN..])],
        1,
    )
    .unwrap()
}

/// `Z@-1 -> T@-1`, `W@-1 -> T@-1`, `Z@-1 -> Y`, `T@-1 -> Y`, `W@-1 — Z@-1`.
/// `W@-1` is the second parent of `T@-1` the DGP gives it (`t = 0.5 z + 0.4 w`)
/// and is not adjacent to `Y`. Both orientations of the ambiguous `W@-1 — Z@-1`
/// edge leave `Z@-1` a non-collider on the only backdoor path, so both adjust
/// `{Z@-1}` and share one band.
fn agreeing_temporal_cpdag() -> TemporalCpdag {
    let mut graph = TemporalCpdag::empty();
    let t1 = graph.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = graph.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let z1 = graph.add_lagged(VariableId::from_raw(2), Lag::from_raw(1)).unwrap();
    let w1 = graph.add_lagged(VariableId::from_raw(3), Lag::from_raw(1)).unwrap();
    graph.insert_directed(z1, t1).unwrap();
    graph.insert_directed(w1, t1).unwrap();
    graph.insert_directed(z1, y0).unwrap();
    graph.insert_directed(t1, y0).unwrap();
    graph.insert_undirected(w1, z1).unwrap();
    graph
}

fn disagreeing_temporal_cpdag() -> TemporalCpdag {
    let mut graph = TemporalCpdag::empty();
    let t1 = graph.add_lagged(VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = graph.add_lagged(VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let z1 = graph.add_lagged(VariableId::from_raw(2), Lag::from_raw(1)).unwrap();
    graph.insert_directed(z1, y0).unwrap();
    graph.insert_directed(t1, y0).unwrap();
    graph.insert_undirected(z1, t1).unwrap();
    graph
}

fn temporal_intervention() -> ResponseQuery {
    ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: VariableId::from_raw(1),
        interventions: Arc::from([Intervention::set(VariableId::from_raw(0), Value::f64(1.0))]),
    })
    .with_temporal(temporal_response(&[1]))
}

fn temporal_curve() -> ResponseQuery {
    ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(Arc::from([0.0, 1.0])),
        ),
    })
    .with_temporal(temporal_response(&[1]))
}

fn run_temporal_class(
    data: TimeSeriesData,
    graph: impl antecedent::IntoGraphInput,
    query: ResponseQuery,
    inference: InferenceMode,
    replicates: u32,
    seed: u64,
) -> (Study, StudyResult) {
    let study = Study::series(data)
        .graph(graph)
        .query(CausalQuery::Response(query))
        .inference(inference)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(replicates)
        .build()
        .unwrap();
    let result = study.run(&ExecutionContext::for_tests(seed)).unwrap();
    (study, result)
}

fn temporal_bayes() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(400).prior_scale(8.0))
}

/// The adjusted g-formula value of the lag-1 dose `a` on `agreeing_temporal_series`, computed
/// independently of the product: ordinary least squares of `y[s]` on `(1, t[s-1], z[s-1])` over
/// `s = 1..n`, evaluated at `t = a` and the empirical mean of `z[s-1]`. Every completion of the
/// class adjusts `{Z@-1}`, so each completion's value is this one. Returns the value and the
/// textbook standard error `sqrt(sigma^2 x0' (X'X)^-1 x0)` of the fitted value.
fn lagged_ols_value(data: &TimeSeriesData, dose: f64) -> (f64, f64) {
    let column = |index: u32| -> Vec<f64> {
        let antecedent_data::ColumnView::Float64(column) =
            data.column(VariableId::from_raw(index)).expect("column")
        else {
            panic!("float column");
        };
        column.values.to_vec()
    };
    let (t, y, z) = (column(0), column(1), column(2));
    let rows = t.len() - 1;
    let design = |row: usize| [1.0, t[row], z[row]];
    let mut xtx = [[0.0_f64; 3]; 3];
    let mut xty = [0.0_f64; 3];
    for row in 0..rows {
        let x = design(row);
        for i in 0..3 {
            for j in 0..3 {
                xtx[i][j] += x[i] * x[j];
            }
            xty[i] += x[i] * y[row + 1];
        }
    }
    let solve = |rhs: [f64; 3]| -> [f64; 3] {
        let mut a = [[0.0_f64; 4]; 3];
        for i in 0..3 {
            a[i][..3].copy_from_slice(&xtx[i]);
            a[i][3] = rhs[i];
        }
        for col in 0..3 {
            let pivot =
                (col..3).max_by(|&p, &q| a[p][col].abs().total_cmp(&a[q][col].abs())).unwrap();
            a.swap(col, pivot);
            for r in 0..3 {
                if r != col {
                    let f = a[r][col] / a[col][col];
                    for c in col..4 {
                        a[r][c] -= f * a[col][c];
                    }
                }
            }
        }
        [a[0][3] / a[0][0], a[1][3] / a[1][1], a[2][3] / a[2][2]]
    };
    let beta = solve(xty);
    let rss: f64 = (0..rows)
        .map(|row| {
            let x = design(row);
            (y[row + 1] - beta[0] - beta[1] * x[1] - beta[2] * x[2]).powi(2)
        })
        .sum();
    let sigma2 = rss / (rows as f64 - 3.0);
    let z_bar = z[..rows].iter().sum::<f64>() / rows as f64;
    let x0 = [1.0, dose, z_bar];
    let v = solve(x0);
    let leverage: f64 = x0.iter().zip(v).map(|(a, b)| a * b).sum();
    (beta[0] + beta[1] * dose + beta[2] * z_bar, (sigma2 * leverage).sqrt())
}

#[test]
fn agreeing_temporal_cpdag_publishes_shared_band() {
    let data = agreeing_temporal_series(80, 0x110_0440);
    let (study, result) = run_temporal_class(
        data,
        agreeing_temporal_cpdag(),
        temporal_intervention(),
        InferenceMode::Frequentist,
        19,
        0x110_0440,
    );
    assert_interval_method(&study, &result, "circular_block_se");
    let response = result.response().expect("class response");
    assert!(matches!(response.uncertainty, ResponseUncertainty::PointwiseBand { .. }));
    let atoms: Vec<_> = result
        .structural_response
        .as_ref()
        .expect("atoms")
        .atoms
        .iter()
        .filter(|atom| atom.value.is_some())
        .collect();
    assert!(atoms.len() >= 2, "both orientations evaluate");
    // Independent completion value: E[Y | do(T@-1 = 1)] adjusting {Z@-1}. The DGP gives
    // 1 + 2 + 0.8 E[z] = 3 up to the sample mean of z; the least-squares g-formula on this very
    // series is the finite-sample value both completions must publish, and the band is centred on
    // it (a normal band `value +- 1.96 se`) with an `se` of the same order as the textbook one
    // (the 19-replicate circular block bootstrap estimates it: observed ratio 1.46, so the window is a factor of two).
    let (reference, textbook_se) = lagged_ols_value(&agreeing_temporal_series(80, 0x110_0440), 1.0);
    assert!((reference - 3.0).abs() < 0.5, "the g-formula {reference} recovers the structural 3");
    for atom in &atoms {
        let antecedent_core::ResponseValue::Surface { mean, .. } = atom.value.as_ref().unwrap()
        else {
            panic!("a surface value");
        };
        assert!((mean[0] - reference).abs() < 1e-6, "{} vs {reference}", mean[0]);
    }
    let ResponseUncertainty::PointwiseBand { lower, upper, level, .. } = &response.uncertainty
    else {
        unreachable!()
    };
    assert!((level - 0.95).abs() < 1e-12);
    assert!(
        (f64::midpoint(lower[0], upper[0]) - reference).abs() < 1e-6,
        "band centred on the value"
    );
    let ratio = (upper[0] - lower[0]) / (2.0 * 1.959_963_984_540_054) / textbook_se;
    assert!((0.5..2.0).contains(&ratio), "bootstrap se / textbook se = {ratio}");
    assert!(
        atoms.iter().all(|atom| atom.response.as_ref().is_some_and(|response| {
            response.uncertainty == atoms[0].response.as_ref().unwrap().uncertainty
        })),
        "completions share one band"
    );

    let (study, result) = run_temporal_class(
        agreeing_temporal_series(80, 0x110_0441),
        agreeing_temporal_cpdag(),
        temporal_intervention(),
        temporal_bayes(),
        0,
        0x110_0441,
    );
    assert_interval_method(&study, &result, "posterior_quantile");
    // The credible band holds the independent least-squares value (the conjugate posterior
    // mean shrinks it by the weak prior only).
    let (reference, _) = lagged_ols_value(&agreeing_temporal_series(80, 0x110_0441), 1.0);
    let (lower, upper, _) = response_band(&result).expect("posterior band");
    assert!(lower[0] < reference && reference < upper[0], "{lower:?} {upper:?} vs {reference}");
    assert!(upper[0] - lower[0] < 3.0, "a credible band of ordinary width: {lower:?} {upper:?}");

    let (study, result) = run_temporal_class(
        agreeing_temporal_series(80, 0x110_0442),
        agreeing_temporal_cpdag(),
        temporal_curve(),
        InferenceMode::Frequentist,
        19,
        0x110_0442,
    );
    assert_interval_method(&study, &result, "circular_block_se");
    match response_band(&result) {
        Some((lower, upper, _)) => {
            assert_eq!(lower.len(), 2);
            let data = agreeing_temporal_series(80, 0x110_0442);
            for (index, dose) in [0.0, 1.0].into_iter().enumerate() {
                let (reference, _) = lagged_ols_value(&data, dose);
                assert!(
                    (f64::midpoint(lower[index], upper[index]) - reference).abs() < 1e-6,
                    "curve band at dose {dose} is centred on the independent value {reference}"
                );
            }
        }
        None => panic!("the shared curve band is pointwise"),
    }

    let (_, result) = run_temporal_class(
        agreeing_temporal_series(80, 0x110_0443),
        disagreeing_temporal_cpdag(),
        temporal_intervention(),
        InferenceMode::Frequentist,
        19,
        0x110_0443,
    );
    assert!(matches!(
        result.response().map(|response| &response.uncertainty),
        Some(ResponseUncertainty::None)
    ));
}

// ---------------------------------------------------------------------------
// TemporalCpdag accepted twins (runtime structure is "fixed", as for explicit;
// the accepted graph wraps the same agreeing completion set).
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// TemporalPag explicit + accepted twins (agreeing_temporal_pag collapses the
// completion set to one shared band, the analog of agreeing_temporal_cpdag).
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Genuine single-atom (weight [1.0]) temporal class graph-posterior response.
// The `.graph_posterior` construction makes the facade report structure
// "graph_posterior"; the single fully-identified atom publishes the atom's own
// band (temporal_class_posterior_response.rs: uncertainty = first.uncertainty
// when weighted.len() == 1). Atom kind decides the reported TemporalCpdag /
// TemporalPag class. Truth is the same adjusted-{Z@-1} level as the explicit
// graphs.
// ---------------------------------------------------------------------------

