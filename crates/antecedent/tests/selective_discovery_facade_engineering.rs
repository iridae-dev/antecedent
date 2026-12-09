//! Engineering tests of the surface `selective_discovery_facade.rs` covers. `selective_discovery_facade.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

use std::sync::Arc;

use antecedent::analysis::selective_discovery::{
    CiTestSpec, DataIdentity, DeclaredCompletion, DiscoveryClaimKeys, DiscoveryOutcome,
    DiscoverySnapshot, StageInputs, StaticAlgorithm, StaticDiscoveryContract,
    StaticSelectiveDiscovery, add_discovery_claims, discovered_structure_refusal,
    request_selection_diagram, revalidate_after_discovery,
};
use antecedent_contract::composition_verification::{
    CompositionGraph, CompositionNode, DependencyKind, NodeKind, Revalidation, WithdrawalKind,
};
use antecedent_core::{ExecutionContext, SemanticDigest, VariableId};
use antecedent_data::TabularData;
use antecedent_discovery::selective::{
    FixedKind, FixedStatement, ScopeJustification, ScopeReceipt, ScopedDiscoveryContract,
    run_scoped_static_kernel,
};
use antecedent_io::selective_discovery_artifact::SelectiveDiscoveryArtifact;
use antecedent_stats::{
    CiBatchRequest, CiBatchResult, CiResult, CiWorkspace, ConditionalIndependenceTest,
    PreparedCiTest, StatsError,
};

const SEED: u64 = 99_173;

// -- oracle ------------------------------------------------------------------------------------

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

// -- data ----------------------------------------------------------------------------------------

struct Lcg(u64);

impl Lcg {
    fn normal(&mut self) -> f64 {
        let mut unit = || {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (f64::from(u32::try_from(self.0 >> 40).unwrap()) + 0.5) / f64::from(1u32 << 24)
        };
        let (u, v) = (unit(), unit());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

fn table(n: usize, seed: u64) -> TabularData {
    let mut rng = Lcg(seed);
    let (mut a, mut b, mut c, mut d) = (vec![], vec![], vec![], vec![]);
    for _ in 0..n {
        let (x, y) = (rng.normal(), rng.normal());
        let z = 0.8 * x + 0.8 * y + 0.6 * rng.normal();
        let w = 0.9 * z + 0.5 * rng.normal();
        a.push(x);
        b.push(y);
        c.push(z);
        d.push(w);
    }
    TabularData::from_f64_columns([
        ("a", a.as_slice()),
        ("b", b.as_slice()),
        ("c", c.as_slice()),
        ("d", d.as_slice()),
    ])
    .unwrap()
}

fn vars(n: u32) -> Vec<VariableId> {
    (0..n).map(VariableId::from_raw).collect()
}

fn oracle_contract(label: &str, parents: Vec<Vec<usize>>, n: u32) -> StaticDiscoveryContract {
    let mut contract = StaticDiscoveryContract::new(
        StaticAlgorithm::Pc,
        vars(n),
        CiTestSpec::declared(label, Arc::new(DsepOracle { parents })),
        SEED,
    );
    contract.fdr = None;
    contract
}

fn collider() -> StaticDiscoveryContract {
    oracle_contract("dsep:collider", vec![vec![], vec![], vec![0, 1], vec![2]], 4)
}

fn chain() -> StaticDiscoveryContract {
    oracle_contract("dsep:chain", vec![vec![], vec![0], vec![1], vec![2]], 4)
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(SEED)
}

struct Run {
    inputs: StageInputs,
    data: DataIdentity,
    outcome: DiscoveryOutcome,
}

fn run(contract: &StaticDiscoveryContract, data: &TabularData) -> Run {
    let mut adapter = StaticSelectiveDiscovery::new();
    adapter.run_kernel(contract, data, &ctx()).unwrap();
    Run {
        inputs: adapter.inputs().unwrap().clone(),
        data: adapter.data_identity().unwrap().clone(),
        outcome: adapter.outcome().unwrap().clone(),
    }
}

// -- stage planner --------------------------------------------------------------------------------

// -- claim graph ----------------------------------------------------------------------------------------

fn claim_graph(run: &Run, completion: Option<&DeclaredCompletion>) -> CompositionGraph {
    let mut graph = CompositionGraph::new();
    let snapshot = DiscoverySnapshot {
        inputs: &run.inputs,
        data: &run.data,
        outcome: &run.outcome,
        completion,
    };
    let keys: DiscoveryClaimKeys =
        add_discovery_claims(&mut graph, "discovery", &snapshot).unwrap();
    let d = |b: u8| SemanticDigest::from_bytes([b; 32]);
    graph.add_node(CompositionNode::new("identification", NodeKind::Claim, d(1))).unwrap();
    graph.add_node(CompositionNode::new("fit", NodeKind::LedgerResult, d(2))).unwrap();
    graph.add_node(CompositionNode::new("transport", NodeKind::TransportedResult, d(3))).unwrap();
    graph.add_node(CompositionNode::new("decision", NodeKind::Decision, d(4))).unwrap();
    let anchor = keys.downstream_anchor().to_owned();
    graph.add_edge("identification", &anchor, DependencyKind::StructuralDerivation).unwrap();
    graph.add_edge("fit", "identification", DependencyKind::StructuralDerivation).unwrap();
    graph.add_edge("fit", &keys.data, DependencyKind::Data).unwrap();
    graph.add_edge("transport", "fit", DependencyKind::Data).unwrap();
    graph.add_edge("decision", "transport", DependencyKind::Data).unwrap();
    graph
}

const DOWNSTREAM: [&str; 4] = ["identification", "fit", "transport", "decision"];

#[test]
fn an_exhausted_search_bound_withdraws_every_downstream_claim() {
    let data = table(40, 8);
    let complete = run(&collider(), &data);
    let before = claim_graph(&complete, None);
    let mut bounded = run(&collider(), &data);
    bounded.outcome.search_incomplete = true;
    bounded.outcome.bounded_search_receipts =
        vec![("fci.discriminating_path_budget".to_owned(), "exhausted on 2 edges".to_owned())];
    let after = claim_graph(&bounded, None);
    let node = after.node("discovery.graph").unwrap();
    assert!(node.assumptions.iter().any(|a| a.starts_with("bounded_search:")));
    let result = revalidate_after_discovery(&before, &after).unwrap();
    for key in ["discovery.graph"].into_iter().chain(DOWNSTREAM) {
        let claim = result.claim(key).unwrap();
        assert_eq!(claim.class, Revalidation::Withdrawn, "{key}");
        assert!(claim.withdrawn_for(WithdrawalKind::Support), "{key}");
    }
}

// -- evidence ledger --------------------------------------------------------------------------------------

// -- transport ------------------------------------------------------------------------------------------------

#[test]
fn a_discovered_structure_transport_request_returns_the_unresolved_edges() {
    let data = table(40, 9);
    let class = run(&chain(), &data);
    let refusal =
        request_selection_diagram(&class.outcome, &[VariableId::from_raw(2)]).unwrap_err();
    let external = discovered_structure_refusal(&refusal);
    external.validate().unwrap();
    assert_eq!(external.code, "discovered_structure_unresolved");
    assert_eq!(
        external.detail,
        antecedent_core::reason_details::selective_discovery::UNRESOLVED_STRUCTURE
    );
    let offending = external.offending.as_deref().unwrap();
    assert_eq!(offending.split(';').count(), 3);
    assert!(offending.contains("undirected_in_equivalence_class"));
    assert!(external.remedy.unwrap().contains("not computed across an equivalence class"));
}

// -- fresh process ------------------------------------------------------------------------------------------------

#[test]
fn a_fresh_process_resumes_from_the_artifact_only_with_the_raw_data() {
    let data = table(250, 10);
    let contract = StaticDiscoveryContract::new(
        StaticAlgorithm::Pc,
        vars(4),
        CiTestSpec::named("parcorr"),
        SEED,
    );
    let mut producer = StaticSelectiveDiscovery::new();
    producer.run_kernel(&contract, &data, &ctx()).unwrap();
    let state = producer.export_state().unwrap();
    let bytes = SelectiveDiscoveryArtifact::to_bytes(&state, "run-0001").unwrap();
    let retained =
        SelectiveDiscoveryArtifact::from_bytes(&bytes, None).unwrap().identity().to_owned();

    // Fresh consumer: bytes and retained identity only, then the raw data.
    let artifact = SelectiveDiscoveryArtifact::from_bytes(&bytes, Some(&retained)).unwrap();
    let missing =
        StaticSelectiveDiscovery::resume_kernel(&contract, None, artifact.state(), &ctx());
    assert_eq!(
        missing.unwrap_err().detail(),
        Some(antecedent_core::reason_details::selective_discovery::RAW_DATA_MISSING)
    );
    let (resumed, report) =
        StaticSelectiveDiscovery::resume_kernel(&contract, Some(&data), artifact.state(), &ctx())
            .unwrap();
    assert_eq!(report.work.ci_tests_attempted, 0);
    assert_eq!(
        resumed.outcome().unwrap().result_identity,
        producer.outcome().unwrap().result_identity
    );

    // Different raw data of the same shape: refused, not resumed.
    let other = table(250, 11);
    let err =
        StaticSelectiveDiscovery::resume_kernel(&contract, Some(&other), artifact.state(), &ctx())
            .unwrap_err();
    assert_eq!(
        err.detail(),
        Some(antecedent_core::reason_details::selective_discovery::DATA_MISMATCH)
    );

    // A semantic mutation, resealed so the container is consistent: each statistic is a valid
    // statistic, and the replay reaches another graph than the recorded one.
    let mut edited_state = state.clone();
    for receipt in &mut edited_state.receipts {
        receipt.p_value = 1.0;
    }
    edited_state.reseal();
    let edited_bytes = SelectiveDiscoveryArtifact::to_bytes(&edited_state, "run-0001").unwrap();
    let edited = SelectiveDiscoveryArtifact::from_bytes(&edited_bytes, None).unwrap();
    let err =
        StaticSelectiveDiscovery::resume_kernel(&contract, Some(&data), edited.state(), &ctx())
            .unwrap_err();
    assert_eq!(
        err.detail(),
        Some(antecedent_core::reason_details::selective_discovery::REPLAY_DIVERGED)
    );
    // And a consumer that retained the identity refuses the resealed artifact outright.
    assert!(SelectiveDiscoveryArtifact::from_bytes(&edited_bytes, Some(&retained)).is_err());
}

// -- scoped search ---------------------------------------------------------------------------------

fn assumed(a: u32, b: u32, kind: FixedKind) -> FixedStatement {
    FixedStatement {
        a: VariableId::from_raw(a),
        b: VariableId::from_raw(b),
        kind,
        justification: ScopeJustification::Assumption("declared".into()),
    }
}

fn collider_scope() -> ScopeReceipt {
    // a -> c <- b, c -> d; the scope affects d and fixes the pairs among a, b and c.
    ScopeReceipt::new(
        &vars(4),
        vec![VariableId::from_raw(3)],
        vec![
            assumed(0, 1, FixedKind::Absent { separating_set: Some(vec![]) }),
            assumed(0, 2, FixedKind::Present),
            assumed(1, 2, FixedKind::Present),
        ],
    )
    .unwrap()
}

fn marked(outcome: &DiscoveryOutcome) -> Vec<(u32, u32, String, String)> {
    outcome
        .structure
        .edges()
        .iter()
        .map(|e| (e.a.variable, e.b.variable, format!("{:?}", e.at_a), format!("{:?}", e.at_b)))
        .collect()
}

#[test]
fn a_scoped_oracle_search_equals_the_full_oracle_search_and_runs_fewer_tests() {
    let data = table(50, 1);
    let mut adapter = StaticSelectiveDiscovery::new();
    let full = adapter.run_kernel(&collider(), &data, &ctx()).unwrap();
    let scoped = ScopedDiscoveryContract { contract: collider(), scope: collider_scope() };
    let (outcome, report) = run_scoped_static_kernel(&scoped, &data, &ctx()).unwrap();
    assert_eq!(marked(&outcome), marked(adapter.outcome().unwrap()));
    assert!(report.work.ci_tests_attempted < full.work.ci_tests_attempted);
}

#[test]
fn a_scoped_search_is_deterministic_and_its_scope_changes_the_identity() {
    let data = table(50, 1);
    let scoped = ScopedDiscoveryContract { contract: collider(), scope: collider_scope() };
    let (first, _) = run_scoped_static_kernel(&scoped, &data, &ctx()).unwrap();
    let (second, _) = run_scoped_static_kernel(&scoped, &data, &ctx()).unwrap();
    assert_eq!(first.result_identity, second.result_identity);
    let other = ScopeReceipt::new(
        &vars(4),
        vec![VariableId::from_raw(3)],
        vec![assumed(0, 2, FixedKind::Present)],
    )
    .unwrap();
    assert_ne!(other.identity(), collider_scope().identity());
    // The order the statements are given in does not change the receipt.
    let reordered = ScopeReceipt::new(
        &vars(4),
        vec![VariableId::from_raw(3)],
        vec![
            assumed(2, 1, FixedKind::Present),
            assumed(2, 0, FixedKind::Present),
            assumed(1, 0, FixedKind::Absent { separating_set: Some(vec![]) }),
        ],
    )
    .unwrap();
    assert_eq!(reordered.identity(), collider_scope().identity());
}

#[test]
fn a_malformed_scope_is_refused_by_name() {
    use antecedent_core::reason_details::selective_discovery as detail;
    let id = VariableId::from_raw;
    let refused = |affected: Vec<VariableId>, fixed: Vec<FixedStatement>| {
        ScopeReceipt::new(&vars(4), affected, fixed).unwrap_err().detail()
    };
    assert_eq!(refused(vec![], vec![]), Some(detail::SCOPE_EMPTY));
    assert_eq!(refused(vec![id(9)], vec![]), Some(detail::SCOPE_UNKNOWN_VARIABLE));
    assert_eq!(
        refused(vec![id(3)], vec![assumed(0, 9, FixedKind::Present)]),
        Some(detail::SCOPE_UNKNOWN_VARIABLE)
    );
    assert_eq!(
        refused(vec![id(3)], vec![assumed(0, 3, FixedKind::Present)]),
        Some(detail::SCOPE_FIXED_CONTRADICTION)
    );
    assert_eq!(
        refused(
            vec![id(3)],
            vec![
                assumed(0, 1, FixedKind::Present),
                assumed(1, 0, FixedKind::Absent { separating_set: None })
            ]
        ),
        Some(detail::SCOPE_FIXED_CONTRADICTION)
    );
    for set in [vec![id(0)], vec![id(2), id(2)], vec![id(9)]] {
        assert_eq!(
            refused(
                vec![id(3)],
                vec![assumed(0, 1, FixedKind::Absent { separating_set: Some(set) })]
            ),
            Some(detail::SCOPE_SEPARATION_INVALID)
        );
    }
}

#[test]
fn a_scope_that_contradicts_the_contracts_own_knowledge_is_refused() {
    use antecedent_core::reason_details::selective_discovery as detail;
    let mut contract = collider();
    contract.constraints.max_parents = Some(2);
    let scoped = ScopedDiscoveryContract { contract, scope: collider_scope() };
    let error = run_scoped_static_kernel(&scoped, &table(50, 1), &ctx()).unwrap_err();
    assert_eq!(error.detail(), Some(detail::SCOPE_FIXED_CONTRADICTION));
}

#[test]
fn a_false_fixed_pair_changes_the_scoped_structure() {
    let data = table(50, 1);
    // Fixing the true edge a - c absent removes it from the result.
    let false_scope = ScopeReceipt::new(
        &vars(4),
        vec![VariableId::from_raw(3)],
        vec![
            assumed(0, 1, FixedKind::Absent { separating_set: Some(vec![]) }),
            assumed(0, 2, FixedKind::Absent { separating_set: Some(vec![]) }),
            assumed(1, 2, FixedKind::Present),
        ],
    )
    .unwrap();
    let true_run = ScopedDiscoveryContract { contract: collider(), scope: collider_scope() };
    let false_run = ScopedDiscoveryContract { contract: collider(), scope: false_scope };
    let (kept, _) = run_scoped_static_kernel(&true_run, &data, &ctx()).unwrap();
    let (dropped, _) = run_scoped_static_kernel(&false_run, &data, &ctx()).unwrap();
    assert_ne!(marked(&kept), marked(&dropped));
    assert!(marked(&kept).iter().any(|e| (e.0, e.1) == (0, 2)));
    assert!(!marked(&dropped).iter().any(|e| (e.0, e.1) == (0, 2)));
}

#[test]
fn the_order_of_fixed_statements_does_not_change_the_scoped_search() {
    let data = table(50, 1);
    let reordered = ScopeReceipt::new(
        &vars(4),
        vec![VariableId::from_raw(3)],
        vec![
            assumed(1, 2, FixedKind::Present),
            assumed(0, 2, FixedKind::Present),
            assumed(0, 1, FixedKind::Absent { separating_set: Some(vec![]) }),
        ],
    )
    .unwrap();
    let first = ScopedDiscoveryContract { contract: collider(), scope: collider_scope() };
    let second = ScopedDiscoveryContract { contract: collider(), scope: reordered };
    let (a, _) = run_scoped_static_kernel(&first, &data, &ctx()).unwrap();
    let (b, _) = run_scoped_static_kernel(&second, &data, &ctx()).unwrap();
    assert_eq!(a.result_identity, b.result_identity);
}
