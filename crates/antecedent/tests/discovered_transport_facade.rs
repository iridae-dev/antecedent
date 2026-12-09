//! Transport across a discovered equivalence class, from data through the facade.
//!
//! Hand oracles: a d-separation oracle over a declared DAG makes PC return exactly that DAG's
//! CPDAG. The chain `0 - 1 - 2` has no v-structure, so its class holds the three DAGs that
//! create no collider; the collider `0 -> 2 <- 1` is compelled and is its own class. The
//! structural verdicts per member are the ones the structural identifier fixes for the same
//! DAGs and the same query (see the identify crate's discovered-transport tests).

#![allow(deprecated, reason = "exercises the deprecated direct facade path")]

use std::sync::Arc;

use antecedent::analysis::discovered_transport::{EnvelopeStatus, discover_and_transport};
use antecedent::analysis::discovered_transport_estimate::{
    AnswerKind, TransportEvidence, estimate_discovered_transport,
    verify_discovered_transport_estimate,
};
use antecedent::analysis::discovered_transport_temporal::{
    TemporalClass, TemporalHorizon, estimate_discovered_temporal_transport,
    transport_temporal_class,
};
use antecedent_core::{
    ContinuousDomain, ExecutionContext, GridSpec, Lag, ResponseFunctional, ResponseQuery,
    TransportQuery, VariableId,
};
use antecedent_data::TabularData;
use antecedent_discovery::selective::{CiTestSpec, StaticAlgorithm, StaticDiscoveryContract};
use antecedent_graph::TemporalDag;
use antecedent_stats::{
    CiBatchRequest, CiBatchResult, CiResult, CiWorkspace, ConditionalIndependenceTest,
    PreparedCiTest, StatsError,
};

const SEED: u64 = 4_417;

// -- oracle ---------------------------------------------------------------------------------------

/// d-separation by moralization of the ancestral set (independent of the library's graphs).
fn d_separated(parents: &[Vec<usize>], x: usize, y: usize, z: &[usize]) -> bool {
    let n = parents.len();
    let mut ancestral = vec![false; n];
    let mut stack: Vec<usize> = vec![x, y];
    stack.extend_from_slice(z);
    for &s in &stack {
        ancestral[s] = true;
    }
    while let Some(v) = stack.pop() {
        for &p in &parents[v] {
            if !ancestral[p] {
                ancestral[p] = true;
                stack.push(p);
            }
        }
    }
    let mut adj = vec![vec![false; n]; n];
    for v in 0..n {
        if !ancestral[v] {
            continue;
        }
        for &p in &parents[v] {
            adj[v][p] = true;
            adj[p][v] = true;
            for &q in &parents[v] {
                if p != q {
                    adj[p][q] = true;
                    adj[q][p] = true;
                }
            }
        }
    }
    let mut seen = vec![false; n];
    let mut frontier = vec![x];
    seen[x] = true;
    while let Some(v) = frontier.pop() {
        if v == y {
            return false;
        }
        for u in 0..n {
            if adj[v][u] && ancestral[u] && !seen[u] && !z.contains(&u) {
                seen[u] = true;
                frontier.push(u);
            }
        }
    }
    true
}

struct DsepOracle {
    parents: Vec<Vec<usize>>,
}

impl ConditionalIndependenceTest for DsepOracle {
    fn test_batch(
        &self,
        prepared: &PreparedCiTest,
        request: &CiBatchRequest<'_>,
        _workspace: &mut CiWorkspace,
        _ctx: &ExecutionContext,
    ) -> Result<CiBatchResult, StatsError> {
        prepared.ensure_compatible(request)?;
        let results = request
            .queries
            .iter()
            .map(|q| {
                let z = &request.z_flat[q.z_start..q.z_start + q.z_len];
                let separated = d_separated(&self.parents, q.x, q.y, z);
                CiResult {
                    statistic: if separated { 0.0 } else { 1.0 },
                    p_value: if separated { 1.0 } else { 0.0 },
                    df: 0.0,
                    ci: None,
                }
            })
            .collect();
        Ok(CiBatchResult { results })
    }
}

// -- data and declarations --------------------------------------------------------------------------

struct Lcg(u64);

impl Lcg {}

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn vars(n: u32) -> Vec<VariableId> {
    (0..n).map(VariableId::from_raw).collect()
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(SEED)
}

// -- envelopes from data ----------------------------------------------------------------------------

// -- refusals and partial results ----------------------------------------------------------------

// -- estimates across a class, against enumerated truth ------------------------------------------------

impl Lcg {
    fn uniform(&mut self) -> f64 {
        self.0 =
            self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (f64::from(u32::try_from(self.0 >> 40).unwrap()) + 0.5) / f64::from(1u32 << 24)
    }

    fn bernoulli(&mut self, p: f64) -> f64 {
        f64::from(u8::from(self.uniform() < p))
    }
}

/// An oracle contract over the first `observed` variables of a DAG that also has latent ones.
fn latent_contract(
    algorithm: StaticAlgorithm,
    label: &str,
    parents: Vec<Vec<usize>>,
    observed: u32,
) -> StaticDiscoveryContract {
    let mut contract = StaticDiscoveryContract::new(
        algorithm,
        vars(observed),
        CiTestSpec::declared(label, Arc::new(DsepOracle { parents })),
        SEED,
    );
    contract.fdr = None;
    contract
}

/// `x -> y <- z <- {c, d}`, `y -> r`, `z -> q`, and a latent `L` with `L -> w` and `L -> y`.
/// Variables: x0 y1 z2 c3 d4 w5 q6 r7 (latent 8).
fn latent_parents() -> Vec<Vec<usize>> {
    vec![vec![], vec![0, 2, 8], vec![3, 4], vec![], vec![], vec![8], vec![2], vec![1], vec![]]
}

const Y_BASE: f64 = 0.1;

/// `P(y = 1 | x, z, L)`.
fn p_y(x: f64, z: f64, l: f64) -> f64 {
    Y_BASE + 0.3 * x + 0.2 * z + 0.2 * l + 0.15 * x * z
}

/// `P(z = 1 | c, d)` in the source and in the target: the mechanism of `z` is what differs.
fn p_z(c: f64, d: f64, target: bool) -> f64 {
    if target { 0.85 - 0.3 * c - 0.3 * d } else { 0.15 + 0.3 * c + 0.3 * d }
}

/// Rows of the study; the treatment is randomized in both populations.
fn study_table(rows: usize, target: bool, seed: u64) -> TabularData {
    let mut rng = Lcg(seed);
    let mut columns = vec![Vec::with_capacity(rows); 8];
    for _ in 0..rows {
        let (c, d, l, x) =
            (rng.bernoulli(0.5), rng.bernoulli(0.5), rng.bernoulli(0.5), rng.bernoulli(0.5));
        let z = rng.bernoulli(p_z(c, d, target));
        let w = rng.bernoulli(0.2 + 0.6 * l);
        let y = rng.bernoulli(p_y(x, z, l));
        let q = rng.bernoulli(0.1 + 0.7 * z);
        let r = rng.bernoulli(0.2 + 0.6 * y);
        for (column, value) in columns.iter_mut().zip([x, y, z, c, d, w, q, r]) {
            column.push(value);
        }
    }
    let names: Vec<String> = (0..8).map(|i| format!("v{i}")).collect();
    TabularData::from_f64_columns(
        names.iter().map(String::as_str).zip(columns.iter().map(Vec::as_slice)),
    )
    .unwrap()
}

/// `E*[y | do(x = a)]` by enumerating the target population's structural model.
fn target_truth(a: f64) -> f64 {
    let mut total = 0.0;
    for c in [0.0, 1.0] {
        for d in [0.0, 1.0] {
            for l in [0.0, 1.0] {
                for z in [0.0, 1.0] {
                    let pz = p_z(c, d, true);
                    let weight = 0.125 * if z > 0.5 { pz } else { 1.0 - pz };
                    total += weight * p_y(a, z, l);
                }
            }
        }
    }
    total
}

fn effect_query() -> TransportQuery {
    TransportQuery::new(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: v(1),
            treatment: ContinuousDomain::new(v(0), GridSpec::Values(Arc::from([0.0, 1.0]))),
        }),
        "trial",
        "clinic",
        [v(0)],
    )
}

#[test]
fn an_identified_pag_class_is_estimated_and_covers_the_enumerated_truth() {
    antecedent::evidence_unit!("capability", "design_based.discovered_static_transport_estimate");
    antecedent::evidence_unit!("capability", "design_based.discovered_static_transport_estimate");
    let fci = latent_contract(StaticAlgorithm::Fci, "dsep:latent:fci", latent_parents(), 8);
    let source = study_table(30_000, false, 11);
    let target = study_table(30_000, true, 12);
    let run = discover_and_transport(&fci, &source, &[v(2)], &effect_query(), 256, &ctx()).unwrap();
    let report = run.transport.unwrap();
    let envelope = report.envelope();
    // Latent confounding is enumerated: some members carry the bidirected edge, some do not.
    assert!(envelope.members().iter().any(|m| m.bidirected_edges.contains(&(v(1), v(5)))));
    assert!(envelope.members().iter().any(|m| m.directed_edges.contains(&(v(5), v(1)))));
    assert_eq!(envelope.status(), EnvelopeStatus::IdentifiedInEveryMember);

    let evidence = TransportEvidence::new(&source, &target);
    let estimate =
        estimate_discovered_transport(&report, &effect_query(), &evidence, &ctx()).unwrap();
    let answer = estimate.answer();
    // Observed error <= 0.0093; the untransported (source) answer is 0.02 to 0.035 away.
    let tolerance = 0.014;
    for (level, truth) in answer.levels.iter().zip([target_truth(0.0), target_truth(1.0)]) {
        assert!(
            level.low - tolerance <= truth && truth <= level.high + tolerance,
            "{level:?} vs {truth}"
        );
    }
    let (low, high) = answer.contrast.unwrap();
    let truth = target_truth(1.0) - target_truth(0.0);
    assert!(low - tolerance <= truth && truth <= high + tolerance, "{low} {high} vs {truth}");
    // A structural range is a labelled statement with no interval; a point has one level value.
    match answer.kind {
        AnswerKind::Point => {
            assert!(answer.levels.iter().all(|l| (l.high - l.low) < 1e-9));
        }
        AnswerKind::StructuralRange => {
            assert_eq!(answer.interval_reason, Some("structural_range_has_no_interval"));
        }
    }

    // The exported artifact replays: every member grid consumes and the answer recomputes.
    let bytes = estimate.export().unwrap();
    let replayed = verify_discovered_transport_estimate(
        &bytes,
        antecedent_expr::ExactEvaluationLimits::default(),
        &ctx(),
    )
    .unwrap();
    assert_eq!(&replayed.answer.levels, &answer.levels);
    assert_eq!(&replayed.report_identity, report.identity());
}

// -- temporal ----------------------------------------------------------------------------------------

/// `y_t <- x_{t-1}, z_{t-1}` and an autoregressive `z`; `z` is selected. Variables x0 y1 z2.
fn temporal_template() -> TemporalDag {
    let mut graph = TemporalDag::empty();
    let x1 = graph.add_lagged(v(0), Lag::from_raw(1)).unwrap();
    let y0 = graph.add_lagged(v(1), Lag::from_raw(0)).unwrap();
    let z1 = graph.add_lagged(v(2), Lag::from_raw(1)).unwrap();
    let z0 = graph.add_lagged(v(2), Lag::from_raw(0)).unwrap();
    for (from, to) in [(x1, y0), (z1, y0), (z1, z0)] {
        graph.insert_directed(from, to).unwrap();
    }
    graph
}

fn p_y_lagged(x: f64, z: f64) -> f64 {
    0.1 + 0.4 * x + 0.3 * z + 0.1 * x * z
}

fn series_table(steps: usize, target: bool, seed: u64) -> TabularData {
    let mut rng = Lcg(seed);
    let (mut xs, mut ys, mut zs): (Vec<f64>, Vec<f64>, Vec<f64>) =
        (vec![0.0], vec![0.0], vec![0.0]);
    for t in 1..steps {
        let pz = if target { 0.6 - 0.4 * zs[t - 1] } else { 0.2 + 0.5 * zs[t - 1] };
        zs.push(rng.bernoulli(pz));
        xs.push(rng.bernoulli(0.5));
        ys.push(rng.bernoulli(p_y_lagged(xs[t - 1], zs[t - 1])));
    }
    TabularData::from_f64_columns([
        ("v0", xs.as_slice()),
        ("v1", ys.as_slice()),
        ("v2", zs.as_slice()),
    ])
    .unwrap()
}

#[test]
fn a_lagged_class_is_estimated_at_the_declared_horizon_against_the_stationary_truth() {
    antecedent::evidence_unit!("capability", "temporal.discovered_temporal_transport_estimate");
    antecedent::evidence_unit!("capability", "temporal.discovered_temporal_transport_estimate");
    let template = temporal_template();
    let horizon = TemporalHorizon { horizon_steps: 1, history: None };
    let report = transport_temporal_class(
        TemporalClass::Dag(&template),
        0,
        horizon,
        &[v(2)],
        &effect_query(),
        64,
    )
    .unwrap();
    assert_eq!(report.envelope().status(), EnvelopeStatus::IdentifiedInEveryMember);
    assert_eq!(report.envelope().horizon_steps(), 1);
    assert_eq!(report.envelope().max_lag(), 1);
    let source = series_table(40_000, false, 41);
    let target = series_table(40_000, true, 42);
    let estimate = estimate_discovered_temporal_transport(
        &report,
        &effect_query(),
        &TransportEvidence::new(&source, &target),
        &ctx(),
    )
    .unwrap();
    // The target chain's stationary law: pi = 0.6 - 0.4 pi.
    let pi = 0.6 / 1.4;
    let truth = |a: f64| (1.0 - pi) * p_y_lagged(a, 0.0) + pi * p_y_lagged(a, 1.0);
    // Observed error <= 0.0025; the untransported answer is 0.009 to 0.011 away.
    let tolerance = 0.006;
    for (level, expected) in estimate.answer().levels.iter().zip([truth(0.0), truth(1.0)]) {
        assert!(
            level.low - tolerance <= expected && expected <= level.high + tolerance,
            "{level:?} vs {expected}"
        );
    }
    assert_eq!(estimate.answer().kind, AnswerKind::Point);

    // Windows overlap, so an interval comes from the circular block bootstrap and is labelled
    // as not_measured; the point answer is unchanged by asking for it.
    let mut with_interval = TransportEvidence::new(&source, &target);
    with_interval.bootstrap_replicates = 200;
    let bootstrapped =
        estimate_discovered_temporal_transport(&report, &effect_query(), &with_interval, &ctx())
            .unwrap();
    assert_eq!(bootstrapped.answer().levels, estimate.answer().levels);
    let interval = bootstrapped.answer().interval.expect("a block-bootstrap interval");
    assert_eq!(interval.calibration, "not_bound_to_this_execution");
    assert!(interval.low < interval.high && interval.high - interval.low < 0.1, "{interval:?}");

    let bytes = estimate.export().unwrap();
    verify_discovered_transport_estimate(
        &bytes,
        antecedent_expr::ExactEvaluationLimits::default(),
        &ctx(),
    )
    .unwrap();
}

// -- discovery from data, then transport --------------------------------------------------------------

/// `x -> y <- z <- {c, d}` with strong effects, so FCI with the G-squared test recovers the
/// skeleton and the colliders at this size. Variables: x0 y1 z2 c3 d4. The mechanism of `z`
/// differs between the populations.
fn strong_effects_table(rows: usize, target: bool, seed: u64) -> TabularData {
    let mut rng = Lcg(seed);
    let mut columns = vec![Vec::with_capacity(rows); 5];
    for _ in 0..rows {
        let (x, c, d) = (rng.bernoulli(0.5), rng.bernoulli(0.5), rng.bernoulli(0.5));
        let pz = if target { 0.95 - 0.4 * c - 0.4 * d } else { 0.1 + 0.4 * c + 0.4 * d };
        let z = rng.bernoulli(pz);
        let y = rng.bernoulli(0.05 + 0.4 * x + 0.35 * z + 0.1 * x * z);
        for (column, value) in columns.iter_mut().zip([x, y, z, c, d]) {
            column.push(value);
        }
    }
    let names: Vec<String> = (0..5).map(|i| format!("v{i}")).collect();
    TabularData::from_f64_columns(
        names.iter().map(String::as_str).zip(columns.iter().map(Vec::as_slice)),
    )
    .unwrap()
}

#[test]
fn fci_on_simulated_rows_then_transport_recovers_the_enumerated_target_effect() {
    antecedent::evidence_unit!("capability", "design_based.discovered_static_transport_estimate");
    antecedent::evidence_unit!("capability", "design_based.discovered_static_transport_estimate");
    let source = strong_effects_table(20_000, false, 71);
    let target = strong_effects_table(20_000, true, 72);
    let mut fci = StaticDiscoveryContract::new(
        StaticAlgorithm::Fci,
        vars(5),
        CiTestSpec::named("gsquared"),
        SEED,
    );
    fci.fdr = None;
    fci.constraints.alpha = 0.001;
    let run = discover_and_transport(&fci, &source, &[v(2)], &effect_query(), 256, &ctx()).unwrap();
    assert_eq!(run.outcome.structure.class().as_str(), "pag");
    let report = run.transport.unwrap();
    // The collider at z puts an arrowhead into z from both causes, so z -> y is visible and the
    // class is identified in every member.
    assert_eq!(report.envelope().status(), EnvelopeStatus::IdentifiedInEveryMember);
    let estimate = estimate_discovered_transport(
        &report,
        &effect_query(),
        &TransportEvidence::new(&source, &target),
        &ctx(),
    )
    .unwrap();
    // E*[y | do(x = a)] = 0.05 + 0.4 a + (0.35 + 0.1 a) E*[z], with E*[z] = 0.95 - 0.4 = 0.55 (the source has 0.5, so an
    // untransported answer is off by 0.05 * (0.35 + 0.1 a)).
    let truth = |a: f64| 0.05 + 0.4 * a + (0.35 + 0.1 * a) * 0.55;
    for (level, expected) in estimate.answer().levels.iter().zip([truth(0.0), truth(1.0)]) {
        assert!(
            level.low - 0.01 <= expected && expected <= level.high + 0.01,
            "{level:?} vs {expected}"
        );
    }
}
