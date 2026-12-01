//! Selective discovery against independent oracles.
//!
//! Three kinds of check, kept apart on purpose:
//!
//! * **Known-graph oracle.** A d-separation oracle over a hand-written DAG drives PC; the
//!   asserted CPDAG is the one worked out by hand (v-structure, then Meek rule 1). This
//!   checks the adapter wiring against a result that does not come from the library.
//! * **Algorithmic match.** A selective run must equal a full run of the same request on a
//!   fresh adapter, bit for bit, through the result identity and the per-edge evidence bits.
//!   This is a statement about reuse, not about recovery.
//! * **Work accounting.** Counters are asserted from what the algorithm did.
//!
//! No test here asserts, or could assert, that a discovered graph is the true graph.

use std::sync::Arc;

use antecedent_core::{ExecutionContext, Lag, VariableId};
use antecedent_data::{TabularData, TimeSeriesData};
use antecedent_discovery::constraints::CiMaskType;
use antecedent_discovery::result::LaggedLink;
use antecedent_discovery::selective::{
    CiTestSpec, DiscoveryOutcome, DiscoveryStage, Mark, NativeResult,
    StageDecision, StaticAlgorithm, StaticDiscoveryContract, StaticSelectiveDiscovery,
    TemporalAlgorithm, TemporalDiscoveryContract, TemporalSelectiveDiscovery, WorkUnits,
    request_selection_diagram,
};
use antecedent_stats::{
    CiBatchRequest, CiBatchResult, CiResult, CiWorkspace, ConditionalIndependenceTest,
    PreparedCiTest, StatsError,
};

const SEED: u64 = 20_240_611;

// -- independent oracles -------------------------------------------------------------------

/// d-separation in a known DAG by the moralization criterion (Lauritzen et al. 1990):
/// `x ⊥ y | z` iff `x` and `y` are disconnected in the moral graph of the ancestral set of
/// `{x, y} ∪ z` after removing `z`. Written independently of the library's graph code.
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
    let blocked = |v: usize| z.contains(&v);
    let mut seen = vec![false; n];
    let mut frontier = vec![x];
    seen[x] = true;
    while let Some(v) = frontier.pop() {
        if v == y {
            return false;
        }
        for u in 0..n {
            if adj[v][u] && ancestral[u] && !seen[u] && !blocked(u) {
                seen[u] = true;
                frontier.push(u);
            }
        }
    }
    true
}

struct DsepOracle {
    parents: Vec<Vec<usize>>,
    /// DAG node of each column position.
    nodes: Vec<usize>,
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
        let mut results = Vec::new();
        for q in request.queries {
            let z: Vec<usize> = request.z_flat[q.z_start..q.z_start + q.z_len]
                .iter()
                .map(|&c| self.nodes[c])
                .collect();
            let separated = d_separated(&self.parents, self.nodes[q.x], self.nodes[q.y], &z);
            results.push(CiResult {
                statistic: if separated { 0.0 } else { 1.0 },
                p_value: if separated { 1.0 } else { 0.0 },
                df: 0.0,
                ci: None,
            });
        }
        Ok(CiBatchResult { results })
    }
}

// -- data ----------------------------------------------------------------------------------

struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f64 {
        self.0 =
            self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let top = u32::try_from(self.0 >> 40).unwrap();
        (f64::from(top) + 0.5) / f64::from(1u32 << 24)
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.unit(), self.unit());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

/// `0 → 2 ← 1`, `2 → 3`.
fn collider_table(n: usize, seed: u64) -> TabularData {
    let mut rng = Lcg(seed);
    let (mut c0, mut c1, mut c2, mut c3) = (vec![], vec![], vec![], vec![]);
    for _ in 0..n {
        let a = rng.normal();
        let b = rng.normal();
        let c = 0.8 * a + 0.8 * b + 0.6 * rng.normal();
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
    .unwrap()
}

fn vars(order: &[u32]) -> Vec<VariableId> {
    order.iter().copied().map(VariableId::from_raw).collect()
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(SEED)
}

fn pc_contract(order: &[u32], test: &str) -> StaticDiscoveryContract {
    StaticDiscoveryContract::new(StaticAlgorithm::Pc, vars(order), CiTestSpec::named(test), SEED)
}

fn full_static(
    contract: &StaticDiscoveryContract,
    data: &TabularData,
) -> (DiscoveryOutcome, WorkUnits) {
    let mut adapter = StaticSelectiveDiscovery::new();
    let report = adapter.run(contract, data, &ctx()).unwrap();
    (adapter.outcome().unwrap().clone(), report.work)
}

/// Per-edge evidence bits of a static PC outcome, for bit-for-bit comparison.
fn evidence_bits(outcome: &DiscoveryOutcome) -> Vec<(LaggedLink, u64, u64, Option<u64>)> {
    let links = match &outcome.native {
        NativeResult::StaticCpdag(r) => r.evidence.links.to_vec(),
        NativeResult::StaticPag(r) => r.evidence.links.to_vec(),
        NativeResult::TemporalDag(r) => r.evidence.links.to_vec(),
        NativeResult::TemporalCpdag(r) => r.evidence.links.to_vec(),
        _ => unreachable!("every native result of this crate is listed"),
    };
    let mut bits: Vec<_> = links
        .into_iter()
        .map(|l| {
            (
                l.link,
                l.statistic.to_bits(),
                l.p_value.to_bits(),
                l.adjusted_p_value.map(f64::to_bits),
            )
        })
        .collect();
    bits.sort_by_key(|b| b.0);
    bits
}

fn assert_algorithmic_match(selective: &DiscoveryOutcome, full: &DiscoveryOutcome) {
    assert_eq!(selective.result_identity, full.result_identity);
    assert_eq!(selective.structure_identity, full.structure_identity);
    assert_eq!(selective.structure, full.structure);
    assert_eq!(evidence_bits(selective), evidence_bits(full));
    assert_eq!(selective.diagnostics, full.diagnostics);
}

// -- known-graph oracle ----------------------------------------------------------------------

#[test]
fn oracle_chain_stays_an_equivalence_class_with_two_unresolved_edges() {
    // 0 -> 1 -> 2: no v-structure, so the CPDAG is undirected.
    let data = collider_table(40, 2);
    let oracle = DsepOracle { parents: vec![vec![], vec![0], vec![1]], nodes: vec![0, 1, 2] };
    let mut contract = StaticDiscoveryContract::new(
        StaticAlgorithm::Pc,
        vars(&[0, 1, 2]),
        CiTestSpec::declared("dsep-oracle:chain", Arc::new(oracle)),
        SEED,
    );
    contract.fdr = None;
    let (outcome, _) = full_static(&contract, &data);
    let unresolved = outcome.structure.unresolved_edges();
    assert_eq!(unresolved.len(), 2);
    assert!(unresolved.iter().all(|u| u.reason == "undirected_in_equivalence_class"));
    assert!(!outcome.structure.is_fully_directed());
}

// -- selective vs full -----------------------------------------------------------------------

#[test]
fn repeated_request_is_pure_reuse_with_no_executed_work() {
    let data = collider_table(300, 11);
    let contract = pc_contract(&[0, 1, 2, 3], "parcorr");
    let mut adapter = StaticSelectiveDiscovery::new();
    let first = adapter.run(&contract, &data, &ctx()).unwrap();
    assert!(first.work.ci_tests_attempted > 0);
    assert_eq!(first.work.ci_tests_attempted, first.work.ci_tests_completed);
    assert!(first.work.ci_tests_attempted >= first.work.ci_tests_consumed);
    assert!(first.work.search_passes >= 1);
    let before = adapter.outcome().unwrap().result_identity;
    let retained = adapter.retained_statistics();
    let second = adapter.run(&contract, &data, &ctx()).unwrap();
    assert!(second.plan.is_pure_reuse());
    assert!(second.work.is_pure_reuse());
    assert!(!second.outcome_changed);
    assert_eq!(adapter.outcome().unwrap().result_identity, before);
    assert_eq!(adapter.retained_statistics(), retained);
}

#[test]
fn threshold_change_reruns_decisions_over_retained_statistics_and_matches_a_full_run() {
    let data = collider_table(300, 12);
    let mut adapter = StaticSelectiveDiscovery::new();
    let mut loose = pc_contract(&[0, 1, 2, 3], "parcorr");
    loose.constraints.alpha = 0.2;
    adapter.run(&loose, &data, &ctx()).unwrap();

    let mut strict = loose.clone();
    strict.constraints.alpha = 0.01;
    let report = adapter.run(&strict, &data, &ctx()).unwrap();
    assert!(report.plan.decision(DiscoveryStage::Statistics).is_reused());
    assert_eq!(
        report.plan.decision(DiscoveryStage::Search),
        &StageDecision::Recomputed { because: vec!["thresholds"] }
    );
    let (full, full_work) = full_static(&strict, &data);
    assert_algorithmic_match(adapter.outcome().unwrap(), &full);
    assert!(report.work.ci_tests_reused > 0, "no statistic was reused");
    assert!(report.work.ci_tests_attempted < full_work.ci_tests_attempted);
    assert_eq!(report.work.ci_tests_consumed, full_work.ci_tests_consumed);
}

#[test]
fn background_knowledge_change_reuses_statistics_and_matches_a_full_run() {
    let data = collider_table(300, 13);
    let mut adapter = StaticSelectiveDiscovery::new();
    let open = pc_contract(&[0, 1, 2, 3], "parcorr");
    adapter.run(&open, &data, &ctx()).unwrap();

    let mut knowledge = open.clone();
    knowledge.constraints.forbidden = Arc::from([
        LaggedLink {
            source: VariableId::from_raw(0),
            source_lag: Lag::CONTEMPORANEOUS,
            target: VariableId::from_raw(3),
            target_lag: Lag::CONTEMPORANEOUS,
        },
        LaggedLink {
            source: VariableId::from_raw(3),
            source_lag: Lag::CONTEMPORANEOUS,
            target: VariableId::from_raw(0),
            target_lag: Lag::CONTEMPORANEOUS,
        },
    ]);
    let report = adapter.run(&knowledge, &data, &ctx()).unwrap();
    assert!(report.plan.decision(DiscoveryStage::Statistics).is_reused());
    assert_eq!(
        report.plan.decision(DiscoveryStage::Search),
        &StageDecision::Recomputed { because: vec!["background_knowledge"] }
    );
    let (full, full_work) = full_static(&knowledge, &data);
    assert_algorithmic_match(adapter.outcome().unwrap(), &full);
    assert!(report.work.ci_tests_attempted < full_work.ci_tests_attempted);
}

#[test]
fn permuted_variable_order_and_a_changed_ci_test_match_full_runs() {
    let data = collider_table(300, 14);
    let mut adapter = StaticSelectiveDiscovery::new();
    adapter.run(&pc_contract(&[0, 1, 2, 3], "parcorr"), &data, &ctx()).unwrap();

    let permuted = pc_contract(&[3, 1, 0, 2], "parcorr");
    let report = adapter.run(&permuted, &data, &ctx()).unwrap();
    assert!(!report.plan.decision(DiscoveryStage::Statistics).is_reused());
    let (full, _) = full_static(&permuted, &data);
    assert_algorithmic_match(adapter.outcome().unwrap(), &full);

    let other_test = pc_contract(&[3, 1, 0, 2], "robust_parcorr");
    let report = adapter.run(&other_test, &data, &ctx()).unwrap();
    match report.plan.decision(DiscoveryStage::Statistics) {
        StageDecision::Recomputed { because } => assert!(because.contains(&"ci_test")),
        StageDecision::Reused => panic!("a different test must not reuse statistics"),
    }
    assert_eq!(report.work.ci_tests_reused, 0);
    let (full, _) = full_static(&other_test, &data);
    assert_algorithmic_match(adapter.outcome().unwrap(), &full);
}

#[test]
fn permutation_test_statistics_reuse_matches_a_full_run() {
    // A stochastic null: the p-value is a function of (seed, query), which the coordinate
    // includes. Reuse must reproduce a full run exactly.
    let data = collider_table(120, 15);
    let mut loose = pc_contract(&[0, 1, 2, 3], "knn_dependence");
    loose.constraints.significance =
        antecedent_stats::SignificanceMethod::BlockShuffle { replicates: 99, block_size: 1 };
    loose.constraints.alpha = 0.1;
    loose.constraints.max_cond_size = 1;
    loose.fdr = None;
    let mut adapter = StaticSelectiveDiscovery::new();
    adapter.run(&loose, &data, &ctx()).unwrap();
    let mut strict = loose.clone();
    strict.constraints.alpha = 0.05;
    let report = adapter.run(&strict, &data, &ctx()).unwrap();
    assert!(report.plan.decision(DiscoveryStage::Statistics).is_reused());
    let (full, _) = full_static(&strict, &data);
    assert_algorithmic_match(adapter.outcome().unwrap(), &full);
}

// -- cache, identity and atomicity ------------------------------------------------------------

// -- transport under graph uncertainty ----------------------------------------------------------

// -- portable state ---------------------------------------------------------------------------------

// -- temporal ---------------------------------------------------------------------------------------

/// `x_t = 0.5 x_{t-1} + e`, `y_t = 0.7 x_{t-1} + 0.3 y_{t-1} + e`, `z` white noise.
fn temporal_series(n: usize, seed: u64, missing: &[usize]) -> TimeSeriesData {
    let mut rng = Lcg(seed);
    let (mut x, mut y, mut z) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for t in 1..n {
        x[t] = 0.5 * x[t - 1] + rng.normal();
        y[t] = 0.7 * x[t - 1] + 0.3 * y[t - 1] + 0.7 * rng.normal();
        z[t] = rng.normal();
    }
    for &t in missing {
        y[t] = f64::NAN;
    }
    TimeSeriesData::from_f64_columns(
        [("x", x.as_slice()), ("y", y.as_slice()), ("z", z.as_slice())],
        1,
    )
    .unwrap()
}

fn pcmci_contract() -> TemporalDiscoveryContract {
    let mut contract = TemporalDiscoveryContract::new(
        TemporalAlgorithm::Pcmci,
        vars(&[0, 1, 2]),
        CiTestSpec::named("parcorr"),
        SEED,
    );
    contract.constraints.temporal.max_lag = Lag::from_raw(2);
    contract.constraints.temporal.min_lag = Lag::from_raw(1);
    contract.constraints.alpha = 0.001;
    contract
}

fn full_temporal(
    contract: &TemporalDiscoveryContract,
    data: &TimeSeriesData,
) -> (DiscoveryOutcome, WorkUnits) {
    let mut adapter = TemporalSelectiveDiscovery::new();
    let report = adapter.run(contract, data, &ctx()).unwrap();
    (adapter.outcome().unwrap().clone(), report.work)
}

#[test]
fn temporal_threshold_lag_and_mask_changes_match_full_runs() {
    let data = temporal_series(300, 52, &[40, 41, 120, 200]);
    let mut adapter = TemporalSelectiveDiscovery::new();
    let base = pcmci_contract();
    adapter.run(&base, &data, &ctx()).unwrap();

    // Threshold: statistics reused.
    let mut tighter = base.clone();
    tighter.constraints.alpha = 0.0001;
    let report = adapter.run(&tighter, &data, &ctx()).unwrap();
    assert!(report.plan.decision(DiscoveryStage::Statistics).is_reused());
    let (full, _) = full_temporal(&tighter, &data);
    assert_algorithmic_match(adapter.outcome().unwrap(), &full);

    // Minimum lag with the same frame depth: statistics still reused.
    let mut min_lag = tighter.clone();
    min_lag.constraints.temporal.min_lag = Lag::from_raw(2);
    let report = adapter.run(&min_lag, &data, &ctx()).unwrap();
    assert!(report.plan.decision(DiscoveryStage::Statistics).is_reused());
    let (full, _) = full_temporal(&min_lag, &data);
    assert_algorithmic_match(adapter.outcome().unwrap(), &full);

    // Maximum lag changes the lagged frame: nothing is reused, and the result is a full run's.
    let mut longer = min_lag.clone();
    longer.constraints.temporal.max_lag = Lag::from_raw(3);
    let report = adapter.run(&longer, &data, &ctx()).unwrap();
    match report.plan.decision(DiscoveryStage::Statistics) {
        StageDecision::Recomputed { because } => assert!(because.contains(&"frame_depth")),
        StageDecision::Reused => panic!("a new lag frame must not reuse statistics"),
    }
    let (full, _) = full_temporal(&longer, &data);
    assert_algorithmic_match(adapter.outcome().unwrap(), &full);

    // Mask type changes which rows each test sees.
    let mut masked = longer.clone();
    masked.constraints.mask_type = CiMaskType::Y;
    let report = adapter.run(&masked, &data, &ctx()).unwrap();
    match report.plan.decision(DiscoveryStage::Statistics) {
        StageDecision::Recomputed { because } => assert!(because.contains(&"mask")),
        StageDecision::Reused => panic!("a new mask type must not reuse statistics"),
    }
    let (full, _) = full_temporal(&masked, &data);
    assert_algorithmic_match(adapter.outcome().unwrap(), &full);
}

#[test]
fn exhausted_search_bound_is_preserved_identically_by_selective_and_full_runs() {
    // A Possible-D-Sep budget of zero nodes cannot expand any node. Whatever the algorithm
    // does with that (a typed failure or a recorded diagnostic), a selective run must do
    // exactly the same as a full run.
    let data = collider_table(200, 61);
    let mut contract = StaticDiscoveryContract::new(
        StaticAlgorithm::Fci,
        vars(&[0, 1, 2, 3]),
        CiTestSpec::named("parcorr"),
        SEED,
    );
    contract.possible_d_sep_max_nodes = 0;
    contract.discriminating_path_budget.max_paths_per_edge = 1;
    contract.discriminating_path_budget.max_len = 3;
    let mut selective = StaticSelectiveDiscovery::new();
    let mut warm = contract.clone();
    warm.possible_d_sep_max_nodes = 1_000;
    warm.discriminating_path_budget =
        antecedent_discovery::discriminating_paths::DiscriminatingPathBudget::default();
    selective.run(&warm, &data, &ctx()).unwrap();
    let from_retained = selective.run(&contract, &data, &ctx());
    let mut fresh = StaticSelectiveDiscovery::new();
    let from_scratch = fresh.run(&contract, &data, &ctx());
    match (from_retained, from_scratch) {
        (Ok(_), Ok(_)) => {
            assert_algorithmic_match(selective.outcome().unwrap(), fresh.outcome().unwrap());
            let outcome = fresh.outcome().unwrap();
            // The bound's exhaustion is a recorded fact, and a transport request sees it.
            if outcome.search_incomplete {
                let refusal = request_selection_diagram(outcome, &[]).unwrap_err();
                assert_eq!(
                    refusal.detail,
                    antecedent_core::reason_details::selective_discovery::SEARCH_INCOMPLETE
                );
            }
        }
        (Err(a), Err(b)) => assert_eq!(a, b),
        (a, b) => panic!("selective and full disagree: {a:?} vs {b:?}"),
    }
}

// -- background knowledge --------------------------------------------------------------------

fn contemp(source: u32, target: u32) -> LaggedLink {
    LaggedLink {
        source: VariableId::from_raw(source),
        source_lag: Lag::CONTEMPORANEOUS,
        target: VariableId::from_raw(target),
        target_lag: Lag::CONTEMPORANEOUS,
    }
}

/// `0 -> 1 -> 2` as a d-separation oracle: no v-structure, so PC returns the undirected chain.
fn chain_contract(algorithm: StaticAlgorithm) -> StaticDiscoveryContract {
    let oracle = DsepOracle { parents: vec![vec![], vec![0], vec![1]], nodes: vec![0, 1, 2] };
    let mut contract = StaticDiscoveryContract::new(
        algorithm,
        vars(&[0, 1, 2]),
        CiTestSpec::declared("dsep-oracle:chain", Arc::new(oracle)),
        SEED,
    );
    contract.fdr = None;
    contract
}

/// The marks `(at a, at b)` of the edge between variables `a < b`, if it is in the structure.
fn marks(outcome: &DiscoveryOutcome, a: u32, b: u32) -> Option<(Mark, Mark)> {
    outcome
        .structure
        .edges()
        .iter()
        .find(|e| (e.a.variable, e.b.variable) == (a, b))
        .map(|e| (e.at_a, e.at_b))
}

#[test]
fn a_required_link_orients_the_chain_and_meek_propagates_it() {
    let data = collider_table(40, 70);
    let (plain, _) = full_static(&chain_contract(StaticAlgorithm::Pc), &data);
    assert_eq!(marks(&plain, 0, 1), Some((Mark::Tail, Mark::Tail)));

    let mut contract = chain_contract(StaticAlgorithm::Pc);
    contract.constraints.required = Arc::from([contemp(0, 1)]);
    let (outcome, _) = full_static(&contract, &data);
    // 0 -> 1 is stated; 0 and 2 are non-adjacent, so Meek rule 1 gives 1 -> 2.
    assert_eq!(marks(&outcome, 0, 1), Some((Mark::Tail, Mark::Arrow)));
    assert_eq!(marks(&outcome, 1, 2), Some((Mark::Tail, Mark::Arrow)));
    assert!(outcome.structure.is_fully_directed());
    assert_ne!(outcome.structure_identity, plain.structure_identity);
}

// -- background knowledge in PCMCI+ -------------------------------------------------------------

