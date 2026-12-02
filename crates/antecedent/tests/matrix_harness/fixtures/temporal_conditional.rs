//! Conditional pulse and conditional sustained effects of a stationary temporal template, on a
//! `TemporalDag`, `TemporalCpdag` and `TemporalPag`.
//!
//! * `temporal.linear.adjustment`: the law of
//!   `assurance/verification/conformance/estimate/temporal_conditional_refuter_states`,
//!   `x_t = a r_t + e_t`, `w_t ~ Bernoulli(p)`, `y_t = b x_(t-1) + c w_t + d x_(t-1) w_t + s u_t`:
//!   the slope of the pulse at the modifier is `b + d w`, so the effect marginal over the
//!   modifier is `b + d p`. Each case also runs a second series in which the modifier tracks the
//!   treatment's variance, where a fit that drops the modifier converges to a different number,
//!   so a route that drops the modifier fails. Factored from
//!   `temporal_conditional_validation_truth.rs`. The posterior of atoms of the class is a single
//!   atom of that class, so the mixed value is the marginal conditional effect and no mass is
//!   lost; the unvalidated tier of a class posterior serves the same design (the effect
//!   assertion does not depend on the suite).
//! * `temporal.sequential.gcomp` on a multi-step schedule: the modifier-averaged effect
//!   `1 + 3 mean(w) + 0.5` of a heterogeneous law on a fixed `TemporalDag`, factored from
//!   `temporal_sequential_gcomp_multistep_known_truth.rs`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "test scaffolding builds deterministic series and compares closed-form constants"
)]

use antecedent::support::{SupportGraphClass as G, SupportQuery as Q};
use antecedent::{
    AcceptedGraph, BayesianConfig, EstimatorId, InferenceMode, RefuteSuite, Study, StudyBuilder,
    StudyResult,
};
use antecedent_core::{
    CausalQuery, ExecutionContext, Lag, TemporalEffectQuery, TemporalPolicy, VariableId,
};
use antecedent_data::TimeSeriesData;
use antecedent_discovery::adjacency_mask::set_edge;
use antecedent_discovery::{GraphPosterior, GraphPosteriorAtomKind, SamplingSummary};
use antecedent_graph::{TemporalCpdag, TemporalDag, TemporalPag, ensure_lagged};
use antecedent_prob::InferenceDiagnostics;

use crate::matrix_harness::{Case, Run};

const FIXTURE: &str = include_str!(
    "../../../../../assurance/verification/conformance/estimate/temporal_conditional_refuter_states/expected.json"
);
const N: usize = 800;

struct Truth {
    effect: f64,
    tolerance: f64,
    null: f64,
    stability: f64,
    law: serde_json::Value,
    document: serde_json::Value,
}

fn load_truth() -> Truth {
    let document: serde_json::Value = serde_json::from_str(FIXTURE).unwrap();
    let tolerance = |key: &str| document["tolerance"][key].as_f64().unwrap();
    Truth {
        effect: document["marginal_effect"].as_f64().unwrap(),
        tolerance: tolerance("effect"),
        null: tolerance("null_refuter"),
        stability: tolerance("stability_refuter"),
        law: document["law"].clone(),
        document,
    }
}

fn var(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

struct Stream(u64);

impl Stream {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        (bits as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// Columns `x, y, w, r`.
fn series(truth: &Truth) -> TimeSeriesData {
    let law = |key: &str| truth.law[key].as_f64().unwrap();
    let mut stream = Stream(77);
    let r: Vec<f64> = (0..N).map(|_| stream.normal()).collect();
    let w: Vec<f64> =
        (0..N).map(|_| f64::from(stream.uniform() < law("modifier_probability"))).collect();
    let mut x = vec![0.0; N];
    let mut y = vec![0.0; N];
    for t in 0..N {
        x[t] = law("treatment_loading") * r[t] + stream.normal();
    }
    for t in 1..N {
        y[t] = law("slope") * x[t - 1]
            + law("modifier_main") * w[t]
            + law("interaction") * x[t - 1] * w[t]
            + law("noise_sd") * stream.normal();
    }
    TimeSeriesData::from_f64_columns(
        [("x", x.as_slice()), ("y", y.as_slice()), ("w", w.as_slice()), ("r", r.as_slice())],
        1,
    )
    .unwrap()
}

/// `Phi^{-1}(0.8)`: `P(|r| > C) = 0.4`, the law's modifier probability.
const MODERATED_CUTOFF: f64 = 0.841_621_233_572_914_4;

/// The no-interaction limit on [`series_moderated`]. With `w_t = 1{|r_{t-1}| > C}`, a least
/// squares fit of `y_t` on `x_{t-1}` and `w_t` without their product converges to the
/// variance-weighted slope `b + d P(w=1) V1 / (P(w=1) V1 + P(w=0) V0)`, where
/// `Vw = Var(x | w) = a^2 E[r^2 | w] + 1`. For a standard normal truncated at `|r| > C`,
/// `E[r^2 | |r| > C] = 1 + C phi(C) / (1 - Phi(C)) = 1 + 0.841621 * 0.279962 / 0.2 = 2.178109`,
/// and `E[r^2 | |r| <= C] = (1 - 0.4 * 2.178109) / 0.6 = 0.214594`. With `a = 0.8`:
/// `V1 = 2.393990`, `V0 = 1.137340`, weight `0.957596 / (0.957596 + 0.682404) = 0.583900`, so
/// the limit is `1.5 + 0.8 * 0.583900 = 1.967120`, against the marginal conditional effect
/// `1.5 + 0.8 * 0.4 = 1.82`.
const NO_INTERACTION_EFFECT: f64 = 1.967_120;

/// The law with the modifier tracking the treatment's variance: `x_t = a r_t + e_t`,
/// `w_t = 1{|r_{t-1}| > C}` (so `P(w = 1) = p`) and the same outcome equation. Conditioning on
/// the declared modifier blocks `x_{t-1} <- r_{t-1} -> w_t -> y_t`, so the conditional effect at
/// `w` is `b + d w` and the marginal one `b + d p`; `Var(x_{t-1} | w_t)` differs between the
/// levels, so a no-interaction fit converges to [`NO_INTERACTION_EFFECT`].
fn series_moderated(truth: &Truth, seed: u64) -> TimeSeriesData {
    let law = |key: &str| truth.law[key].as_f64().unwrap();
    assert!((law("modifier_probability") - 0.4).abs() < 1e-12, "the cutoff is Phi^-1(0.8)");
    let mut stream = Stream(seed);
    let before = stream.normal();
    let r: Vec<f64> = (0..N).map(|_| stream.normal()).collect();
    let w: Vec<f64> = (0..N)
        .map(|t| f64::from((if t == 0 { before } else { r[t - 1] }).abs() > MODERATED_CUTOFF))
        .collect();
    let mut x = vec![0.0; N];
    let mut y = vec![0.0; N];
    for t in 0..N {
        x[t] = law("treatment_loading") * r[t] + stream.normal();
    }
    for t in 1..N {
        y[t] = law("slope") * x[t - 1]
            + law("modifier_main") * w[t]
            + law("interaction") * x[t - 1] * w[t]
            + law("noise_sd") * stream.normal();
    }
    TimeSeriesData::from_f64_columns(
        [("x", x.as_slice()), ("y", y.as_slice()), ("w", w.as_slice()), ("r", r.as_slice())],
        1,
    )
    .unwrap()
}

/// The effect on [`series_moderated`] is the marginal conditional effect, which a fit that
/// drops the modifier does not reach.
fn assert_moderated(result: &StudyResult, truth: &Truth) {
    assert!(
        (NO_INTERACTION_EFFECT - truth.effect).abs() > 1.4 * truth.tolerance,
        "the moderated series separates the conditional effect from a no-interaction fit"
    );
    let (low, high) = effect_ends(result);
    assert!(
        (low - truth.effect).abs() < truth.tolerance
            && (high - truth.effect).abs() < truth.tolerance,
        "effect [{low}, {high}] on the moderated series vs marginal conditional effect {} (a \
         no-interaction fit gives {NO_INTERACTION_EFFECT})",
        truth.effect
    );
}

fn dag() -> TemporalDag {
    let mut graph = TemporalDag::empty();
    let x1 = ensure_lagged(&mut graph, var(0), Lag::from_raw(1)).unwrap();
    let y0 = ensure_lagged(&mut graph, var(1), Lag::CONTEMPORANEOUS).unwrap();
    let w0 = ensure_lagged(&mut graph, var(2), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(x1, y0).unwrap();
    graph.insert_directed(w0, y0).unwrap();
    graph
}

/// `r[t-1] -> x[t-1] -> y[t] <- w[t]`: the arrowhead into the lagged treatment makes `x -> y`
/// visible in every completion.
fn pag() -> TemporalPag {
    let mut graph = TemporalPag::empty();
    let r1 = graph.add_lagged(var(3), Lag::from_raw(1)).unwrap();
    let x1 = graph.add_lagged(var(0), Lag::from_raw(1)).unwrap();
    let y0 = graph.add_lagged(var(1), Lag::CONTEMPORANEOUS).unwrap();
    let w0 = graph.add_lagged(var(2), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(r1, x1).unwrap();
    graph.insert_directed(x1, y0).unwrap();
    graph.insert_directed(w0, y0).unwrap();
    graph
}

fn query(sustained: bool) -> CausalQuery {
    let base = TemporalEffectQuery::pulse(var(0), var(1), 1.0)
        .with_horizon_steps(1)
        .with_max_history_lag(Some(1))
        .with_effect_modifiers([var(2)]);
    CausalQuery::TemporalEffect(if sustained {
        base.with_policy(TemporalPolicy::sustained(-1, -1))
    } else {
        base.with_policy(TemporalPolicy::pulse(-1))
    })
}

fn bayesian() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(64).prior_scale(1_000.0))
}

fn inference_name(case: &Case) -> &'static str {
    if case.bayesian() { "Bayesian" } else { "Frequentist" }
}

fn suite_name(suite: RefuteSuite) -> &'static str {
    match suite {
        RefuteSuite::Cheap => "cheap",
        RefuteSuite::Full => "full",
        _ => "none",
    }
}

/// One-atom posterior over `(x, y, w, r)`: `w_t -> y_t`, `r_t -> x_t` and the lag-1 edge
/// `x -> y`; the arrowhead into `x` makes the lagged treatment visible to a PAG atom.
fn posterior(kind: GraphPosteriorAtomKind) -> GraphPosterior {
    let n = 4;
    let contemporaneous =
        set_edge(set_edge(0, n, 2, 1, true), n, 3, 0, true).to_word().expect("one word");
    GraphPosterior::from_atoms(
        n,
        vec![1.0],
        vec![contemporaneous],
        vec![0.0; n * n],
        vec![0.0; n * n],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("temporal_conditional_validation_truth"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(kind)
    .with_lagged_marginals(1, vec![0.0; n * n])
    .unwrap()
    .with_lag_masks(vec![1_u64 << 1])
    .unwrap()
}

/// The case's structure over `data`, with the case's inference and the harness-set suite left to
/// the caller.
fn structure(case: &Case, data: TimeSeriesData) -> Result<StudyBuilder, String> {
    let base = Study::series(data);
    if case.graph_posterior() {
        let kind = match case.graph_class() {
            G::TemporalDag => GraphPosteriorAtomKind::Dag,
            G::TemporalCpdag => GraphPosteriorAtomKind::Cpdag,
            G::TemporalPag => GraphPosteriorAtomKind::Pag,
            _ => return Err(case.no_design()),
        };
        return Ok(base.graph_posterior(posterior(kind)));
    }
    Ok(match (case.graph_class(), case.accepted()) {
        (G::TemporalDag, false) => base.graph(dag()),
        (G::TemporalDag, true) => base.graph(AcceptedGraph::from(dag())),
        (G::TemporalCpdag, false) => base.graph(TemporalCpdag::from_temporal_dag(&dag())),
        (G::TemporalCpdag, true) => {
            base.graph(AcceptedGraph::from(TemporalCpdag::from_temporal_dag(&dag())))
        }
        (G::TemporalPag, false) => base.graph(pag()),
        (G::TemporalPag, true) => base.graph(AcceptedGraph::temporal_pag(pag())),
        _ => return Err(case.no_design()),
    })
}

fn effect_ends(result: &StudyResult) -> (f64, f64) {
    let ate = result.estimate().as_effect().unwrap().ate;
    if ate.is_finite() {
        return (ate, ate);
    }
    let set = result
        .structural_response
        .as_ref()
        .and_then(|mixture| mixture.identified_set.as_ref())
        .expect("an identified set");
    (set.lower[0], set.upper[0])
}

fn bare(name: &str) -> &str {
    match name.strip_prefix("completion.") {
        Some(rest) => rest.split_once('.').map_or(rest, |(_, bare)| bare),
        None => name,
    }
}

fn assert_cell(result: &StudyResult, case: &Case, truth: &Truth) {
    let (low, high) = effect_ends(result);
    assert!(
        (low - truth.effect).abs() < truth.tolerance
            && (high - truth.effect).abs() < truth.tolerance,
        "effect [{low}, {high}] vs marginal conditional effect {}",
        truth.effect
    );
    if case.suite() == RefuteSuite::None {
        return;
    }
    let contract = &truth.document["refuter_contract"];
    let wanted = contract[inference_name(case)][suite_name(case.suite())].as_array().unwrap();
    for name in wanted {
        let name = name.as_str().unwrap();
        assert!(
            result.refutations.iter().any(|report| bare(report.refuter.as_ref()) == name),
            "refuter {name} did not run"
        );
    }
    let listed = |key: &str, name: &str| {
        contract[key].as_array().unwrap().iter().any(|entry| entry.as_str() == Some(name))
    };
    for report in &result.refutations {
        let name = bare(report.refuter.as_ref());
        assert!(
            report.passed,
            "{name} flags the clean law ({} vs {})",
            report.original_ate, report.refuted_ate
        );
        if listed("null_expected", name) {
            assert!(
                report.refuted_ate.abs() < truth.null,
                "{name} must sit at the null 0, got {}",
                report.refuted_ate
            );
        }
        if listed("original_expected", name) {
            assert!(
                (report.refuted_ate - report.original_ate).abs() < truth.stability,
                "{name} moved the effect from {} to {}",
                report.original_ate,
                report.refuted_ate
            );
        }
    }
}

/// The conditional pulse and conditional sustained cases of a class.
pub fn prepare(case: &Case) -> Result<Run, String> {
    let sustained = match case.query() {
        Q::TemporalConditionalPulse => false,
        Q::TemporalConditionalSustained => true,
        _ => return Err(case.no_design()),
    };
    match case.estimator {
        EstimatorId::TemporalLinearAdjustment => marginal(case, sustained),
        EstimatorId::TemporalSequentialGcomp if case.graph_class() == G::TemporalDag => {
            modifier_averaged(case)
        }
        _ => Err(case.no_design()),
    }
}

fn marginal(case: &Case, sustained: bool) -> Result<Run, String> {
    let truth = load_truth();
    let inference = if case.bayesian() { bayesian() } else { InferenceMode::Frequentist };
    let builder = structure(case, series(&truth))?
        .query(query(sustained))
        .inference(inference.clone())
        .bootstrap_replicates(0);
    let case = *case;
    Ok(Run::new(builder, 13, move |_, result| {
        let truth = load_truth();
        assert_cell(result, &case, &truth);
        // The same study on the series whose modifier tracks the treatment's variance.
        let moderated = series_moderated(&truth, 79);
        let again = structure(&case, moderated)
            .unwrap()
            .query(query(sustained))
            .inference(inference)
            .refute(case.suite())
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .run(&ExecutionContext::for_tests(13))
            .unwrap();
        assert_moderated(&again, &truth);
        if case.graph_posterior() {
            let mixture = result.structural_response.as_ref().expect("atom mixture");
            assert!(mixture.unidentified_mass.abs() < 1e-12);
        }
    }))
}

// ---------------------------------------------------------------------------
// temporal.sequential.gcomp: the modifier-averaged multi-step effect on a fixed TemporalDag.
// ---------------------------------------------------------------------------

const FREQUENTIST_TOLERANCE: f64 = 1e-8;
const BAYESIAN_BOUND: f64 = 0.02;

/// `t` cycles `-2..2`; the modifier `w_i = 0.8 + 0.6 t_{i-1} + c_i` with `c` cycling over a
/// symmetric grid; `y_i = t_{i-1} + 0.5 t_{i-2} + 3 t_{i-1} w_i (+ disturbance)`. Columns
/// `t, y, w`. The modifier is heterogeneous: the effect of the first lag is `1 + 3 w`; the
/// sustained effect over lags `-2..-1` averaged over the modifier is `1 + 3 mean(w) + 0.5`.
fn modifier_series(disturbance: f64) -> (TimeSeriesData, f64) {
    let n = 250usize;
    let t: Vec<f64> = (0..n).map(|i| [-2.0, -1.0, 0.0, 1.0, 2.0][i % 5]).collect();
    let mut w = vec![0.0; n];
    let mut y = vec![0.0; n];
    let pattern = [1.0, -1.0, 0.5, -0.5, 0.0];
    for i in 2..n {
        let noise = [-1.5, -0.5, 0.5, 1.5][i % 4];
        w[i] = 0.8 + 0.6 * t[i - 1] + noise;
        y[i] = t[i - 1] + 0.5 * t[i - 2] + 3.0 * t[i - 1] * w[i] + disturbance * pattern[i % 5];
    }
    let mean_w = w[2..].iter().sum::<f64>() / (n - 2) as f64;
    let data = TimeSeriesData::from_f64_columns(
        [("t", t.as_slice()), ("y", y.as_slice()), ("w", w.as_slice())],
        1,
    )
    .unwrap();
    (data, 1.0 + 3.0 * mean_w + 0.5)
}

fn modifier_graph() -> TemporalDag {
    let mut graph = TemporalDag::empty();
    let t1 = ensure_lagged(&mut graph, var(0), Lag::from_raw(1)).unwrap();
    let t2 = ensure_lagged(&mut graph, var(0), Lag::from_raw(2)).unwrap();
    let y0 = ensure_lagged(&mut graph, var(1), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(t1, y0).unwrap();
    graph.insert_directed(t2, y0).unwrap();
    graph
}

fn sequential_inference(bayesian: bool) -> InferenceMode {
    if bayesian {
        InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(100).prior_scale(1_000.0))
    } else {
        InferenceMode::Frequentist
    }
}

fn modifier_study(
    data: &TimeSeriesData,
    accepted: bool,
    modified: bool,
    bayesian: bool,
) -> StudyBuilder {
    let base = Study::series(data.clone());
    let base = if accepted {
        base.graph(AcceptedGraph::from(modifier_graph()))
    } else {
        base.graph(modifier_graph())
    };
    let plain = TemporalEffectQuery::sustained(var(0), var(1), 0, 1.0)
        .with_policy(TemporalPolicy::sustained(-2, -1));
    let query = if modified { plain.with_effect_modifiers([var(2)]) } else { plain };
    base.query(CausalQuery::TemporalEffect(query))
        .estimator(EstimatorId::TemporalSequentialGcomp)
        .inference(sequential_inference(bayesian))
        .bootstrap_replicates(0)
}

/// Posterior mean for a Bayesian result, else the point estimate.
fn mean_of(result: &StudyResult, bayesian: bool) -> f64 {
    if bayesian
        && let Some(posterior) = &result.posterior
        && let Some(column) = posterior.effect_column()
    {
        return posterior.summaries.mean[column];
    }
    result.estimate().as_effect().unwrap().ate
}

fn modifier_averaged(case: &Case) -> Result<Run, String> {
    let bayesian = case.bayesian();
    let (disturbance, tolerance) =
        if bayesian { (0.02, BAYESIAN_BOUND) } else { (0.0, FREQUENTIST_TOLERANCE) };
    let (data, expected) = modifier_series(disturbance);
    let builder = modifier_study(&data, case.accepted(), true, bayesian);
    let accepted = case.accepted();
    Ok(Run::new(builder, 32, move |_, result| {
        let value = mean_of(result, bayesian);
        assert!((value - expected).abs() < tolerance, "{value} vs modifier-averaged {expected}");
        // The result is the effect averaged over the modifier, which the interaction makes
        // differ from the unmodified sustained effect by more than 0.5.
        let plain = modifier_study(&data, accepted, false, bayesian)
            .refute(RefuteSuite::None)
            .build()
            .unwrap()
            .run(&ExecutionContext::for_tests(32))
            .unwrap();
        let plain = mean_of(&plain, bayesian);
        assert!(
            (value - plain).abs() > 0.5,
            "{value} does not differ from the plain sustained {plain}"
        );
    }))
}
