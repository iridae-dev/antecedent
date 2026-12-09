//! Hand-derived oracles for the scoped static search.
//!
//! The generating structure over four variables is `v0 -> v1 -> v2 <- v3`: edges `v0 - v1`,
//! `v1 - v2` and `v3 - v2`. The pair `v1, v3` is unshielded with `v2` between them and the
//! empty set separates it, so the collider `v1 -> v2 <- v3` is compelled; `v0 - v1` stays
//! undirected. A scope that affects `v3` fixes the three pairs among `v0, v1, v2`: `v0 - v1` and
//! `v1 - v2` present, `v0, v2` absent with separating set `{v1}`. Only the pairs `v0 v3`,
//! `v1 v3` and `v2 v3` are searched: `C(4,2) - C(3,2) = 3` tests at depth zero against `6` for
//! the full search.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::selective_discovery::{
    FixedKind, FixedStatement, ScopeJustification, ScopeReceipt, ScopedDiscoveryContract,
    check_scope_independence, scoped_static_search,
};
use antecedent::{EvidenceLedgerSession, StudyBuilder};
use antecedent_contract::evidence_ledger::{
    ObservationId, SourceDeclaration, SourceId, SourceKind,
};
use antecedent_core::reason_details::selective_discovery as detail;
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_discovery::selective::{
    CiTestSpec, Mark, StaticAlgorithm, StaticDiscoveryContract, StaticSelectiveDiscovery,
};

const SEED: u64 = 4_242;
const ROWS: usize = 4_000;
const REASON: &str = "verification: earn through assurance/verification/verification_records.py";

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

/// `v0 -> v1 -> v2 <- v3`.
fn table() -> TabularData {
    let mut rng = Lcg(11);
    let (mut a, mut b, mut c, mut d) = (vec![], vec![], vec![], vec![]);
    for _ in 0..ROWS {
        let v0 = rng.normal();
        let v1 = 0.8 * v0 + 0.6 * rng.normal();
        let v3 = rng.normal();
        let v2 = 0.7 * v1 + 0.7 * v3 + 0.5 * rng.normal();
        a.push(v0);
        b.push(v1);
        c.push(v2);
        d.push(v3);
    }
    TabularData::from_f64_columns([("v0", &a[..]), ("v1", &b[..]), ("v2", &c[..]), ("v3", &d[..])])
        .unwrap()
}

fn id(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn contract(max_cond: usize) -> StaticDiscoveryContract {
    let mut contract = StaticDiscoveryContract::new(
        StaticAlgorithm::Pc,
        (0..4).map(id).collect(),
        CiTestSpec::named("parcorr"),
        SEED,
    );
    contract.fdr = None;
    contract.constraints.alpha = 0.001;
    contract.constraints.max_cond_size = max_cond;
    contract
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(SEED)
}

fn assumed(a: u32, b: u32, kind: FixedKind) -> FixedStatement {
    FixedStatement {
        a: id(a),
        b: id(b),
        kind,
        justification: ScopeJustification::Assumption("declared by the analyst".into()),
    }
}

/// The three pairs among `v0, v1, v2`, as the generating structure has them.
fn true_scope() -> ScopeReceipt {
    ScopeReceipt::new(
        &(0..4).map(id).collect::<Vec<_>>(),
        vec![id(3)],
        vec![
            assumed(0, 1, FixedKind::Present),
            assumed(1, 2, FixedKind::Present),
            assumed(0, 2, FixedKind::Absent { separating_set: Some(vec![id(1)]) }),
        ],
    )
    .unwrap()
}

type Edge = (u32, u32, Mark, Mark);

fn edges(outcome: &antecedent_discovery::selective::DiscoveryOutcome) -> Vec<Edge> {
    outcome.structure.edges().iter().map(|e| (e.a.variable, e.b.variable, e.at_a, e.at_b)).collect()
}

fn full(max_cond: usize) -> (antecedent_discovery::selective::DiscoveryOutcome, u64) {
    let mut adapter = StaticSelectiveDiscovery::new();
    let report = adapter.run_kernel(&contract(max_cond), &table(), &ctx()).unwrap();
    (adapter.outcome().unwrap().clone(), report.work.ci_tests_attempted)
}

fn scoped(
    scope: ScopeReceipt,
    max_cond: usize,
) -> (antecedent_discovery::selective::DiscoveryOutcome, u64) {
    let result = scoped_static_search(
        &ScopedDiscoveryContract { contract: contract(max_cond), scope },
        &table(),
        &ctx(),
    )
    .unwrap();
    (result.outcome, result.report.work.ci_tests_attempted)
}

/// the class `v0 - v1`, `v1 -> v2`, `v3 -> v2` derived by hand; the scoped result equals the full one
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_scoped_oracle_search_equals_the_full_search_restricted_to_the_scope() {
    antecedent::evidence_unit!("capability", "discovery.scoped_static_search");
    let _ = REASON;
    let (full_outcome, _) = full(3);
    let (scoped_outcome, _) = scoped(true_scope(), 3);
    let planted: Vec<Edge> = vec![
        (0, 1, Mark::Tail, Mark::Tail),
        (1, 2, Mark::Tail, Mark::Arrow),
        (2, 3, Mark::Arrow, Mark::Tail),
    ];
    assert_eq!(edges(&full_outcome), planted);
    // The edges with an affected endpoint, then the whole structure.
    let touching = |list: Vec<Edge>| -> Vec<Edge> {
        list.into_iter().filter(|(a, b, _, _)| *a == 3 || *b == 3).collect()
    };
    assert_eq!(touching(edges(&scoped_outcome)), touching(edges(&full_outcome)));
    assert_eq!(edges(&scoped_outcome), planted);
}

/// 6 pairs searched in full at depth zero, 3 under a scope that affects one of four variables
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_scoped_search_runs_the_hand_counted_number_of_depth_zero_tests() {
    antecedent::evidence_unit!("capability", "discovery.scoped_static_search");
    let (_, full_tests) = full(0);
    let (_, scoped_tests) = scoped(true_scope(), 0);
    assert_eq!(full_tests, 6, "C(4,2)");
    assert_eq!(scoped_tests, 3, "C(4,2) - C(3,2)");
}

/// fixing the true edge v1 - v2 absent removes it from the result; the full search keeps it
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_false_fixed_statement_is_reported_not_honoured() {
    antecedent::evidence_unit!("capability", "discovery.scoped_static_search");
    let scope = ScopeReceipt::new(
        &(0..4).map(id).collect::<Vec<_>>(),
        vec![id(3)],
        vec![
            assumed(0, 1, FixedKind::Present),
            assumed(1, 2, FixedKind::Absent { separating_set: Some(vec![]) }),
            assumed(0, 2, FixedKind::Absent { separating_set: Some(vec![id(1)]) }),
        ],
    )
    .unwrap();
    let (full_outcome, _) = full(3);
    let (scoped_outcome, _) = scoped(scope.clone(), 3);
    assert_ne!(edges(&scoped_outcome), edges(&full_outcome));
    assert!(edges(&full_outcome).iter().any(|e| (e.0, e.1) == (1, 2)));
    assert!(!edges(&scoped_outcome).iter().any(|e| (e.0, e.1) == (1, 2)));
    // The assertion is carried by the receipt and reported as an assertion.
    assert_eq!(scope.assumptions().count(), 3);
    assert!(scope.ledger_sources().is_empty());
}

/// without a separating set for v0, v2 the triple v0 - v1 - v2 is left unresolved, never a collider
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_fixed_absent_pair_without_a_separating_set_leaves_its_triples_unresolved() {
    antecedent::evidence_unit!("capability", "discovery.scoped_static_search");
    let scope = ScopeReceipt::new(
        &(0..4).map(id).collect::<Vec<_>>(),
        vec![id(3)],
        vec![
            assumed(0, 1, FixedKind::Present),
            assumed(1, 2, FixedKind::Present),
            assumed(0, 2, FixedKind::Absent { separating_set: None }),
        ],
    )
    .unwrap();
    let (known, _) = scoped(true_scope(), 3);
    let (unknown, _) = scoped(scope, 3);
    let at_v1 = |outcome: &antecedent_discovery::selective::DiscoveryOutcome| {
        edges(outcome).into_iter().find(|e| (e.0, e.1) == (0, 1)).map(|e| e.3)
    };
    // With the set known, v1 is a non-collider on v0 - v1 - v2: no arrowhead at v1.
    assert_eq!(at_v1(&known), Some(Mark::Tail));
    // Without it the triple is not defaulted to a collider.
    assert_ne!(at_v1(&unknown), Some(Mark::Arrow));
    assert!(unknown.structure.unresolved_edges().len() >= known.structure.unresolved_edges().len());
}

fn add(ledger: &mut EvidenceLedgerSession, label: &str, rows: std::ops::Range<u64>) -> SourceId {
    ledger
        .add_source(
            SourceDeclaration::new(label, SourceKind::ObservationSet)
                .with_observations(rows.map(|i| ObservationId::from_key("unit", &i.to_le_bytes()))),
        )
        .unwrap()
}

/// a source sharing rows with the data, one that is disjoint, and one with unknown rows
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_justification_from_the_same_rows_is_refused() {
    antecedent::evidence_unit!("capability", "discovery.scoped_static_search");
    let mut ledger = StudyBuilder::evidence_ledger();
    let data = add(&mut ledger, "rows the search reads", 0..100);
    let overlapping = add(&mut ledger, "earlier discovery on shared rows", 50..150);
    let disjoint = add(&mut ledger, "an earlier study", 200..300);
    let unknown = ledger
        .add_source(SourceDeclaration::new("rows never listed", SourceKind::ObservationSet))
        .unwrap();
    let scope_of = |source: SourceId| {
        ScopeReceipt::new(
            &(0..4).map(id).collect::<Vec<_>>(),
            vec![id(3)],
            vec![FixedStatement {
                a: id(0),
                b: id(1),
                kind: FixedKind::Present,
                justification: ScopeJustification::LedgerSource(*source.digest().as_bytes()),
            }],
        )
        .unwrap()
    };
    let refusal = |source: SourceId| {
        check_scope_independence(&scope_of(source), &[data], &ledger).unwrap_err().detail()
    };
    assert_eq!(refusal(overlapping), Some(detail::KNOWLEDGE_FROM_SAME_DATA));
    assert_eq!(refusal(data), Some(detail::KNOWLEDGE_FROM_SAME_DATA));
    assert_eq!(refusal(unknown), Some(detail::KNOWLEDGE_OVERLAP_UNDECIDABLE));
    check_scope_independence(&scope_of(disjoint), &[data], &ledger).unwrap();

    // The independent source justifies the whole scope the search then runs under: the
    // admitted scope drives the compiled search to the same structure as the analyst's scope.
    let justified = |a: u32, b: u32, kind: FixedKind| FixedStatement {
        a: id(a),
        b: id(b),
        kind,
        justification: ScopeJustification::LedgerSource(*disjoint.digest().as_bytes()),
    };
    let admitted = ScopeReceipt::new(
        &(0..4).map(id).collect::<Vec<_>>(),
        vec![id(3)],
        vec![
            justified(0, 1, FixedKind::Present),
            justified(1, 2, FixedKind::Present),
            justified(0, 2, FixedKind::Absent { separating_set: Some(vec![id(1)]) }),
        ],
    )
    .unwrap();
    check_scope_independence(&admitted, &[data], &ledger).unwrap();
    let (searched, _) = scoped(admitted, 3);
    let (assumed_scope, _) = scoped(true_scope(), 3);
    assert_eq!(edges(&searched), edges(&assumed_scope));
}
