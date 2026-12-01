//! Transport under graph uncertainty against hand-enumerated equivalence classes.
//!
//! The oracle is the enumeration of the Markov equivalence class by hand (a chain of three
//! variables has exactly three DAGs: no orientation of its two edges creates a collider) and
//! the structural verdicts the transport identifier's own unit tests fix for the same DAGs
//! with the same query.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{
    ContinuousDomain, GridSpec, Lag, ResponseFunctional, ResponseQuery, TransportQuery, VariableId,
};
use antecedent_graph::{Cpdag, DenseNodeId, Pag, TemporalCpdag};
use antecedent_identify::TransportFormula;
use antecedent_identify::discovered_transport::{
    DiscoveredTransportRequest, EnvelopeStatus, MemberVerdict,
    PagTransportRequest, transport_across_class, transport_across_pag,
};
use antecedent_identify::discovered_transport_temporal::{
    LaggedEdge, TemporalClass, TemporalTransportRequest, transport_across_temporal_class,
};

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn d(raw: u32) -> DenseNodeId {
    DenseNodeId::from_raw(raw)
}

/// `P(v2 | do(v0))` from an experiment on `v0`.
fn query() -> TransportQuery {
    TransportQuery::new(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: v(2),
            treatment: ContinuousDomain::new(v(0), GridSpec::Values(Arc::from([0.0, 1.0]))),
        }),
        "trial",
        "target",
        [v(0)],
    )
}

fn chain(n: u32) -> Cpdag {
    let mut class = Cpdag::with_variables(n);
    for i in 0..n - 1 {
        class.insert_undirected(d(i), d(i + 1)).unwrap();
    }
    class
}

fn request<'a>(class: &'a Cpdag, targets: &'a [VariableId]) -> DiscoveredTransportRequest<'a> {
    DiscoveredTransportRequest {
        class,
        selection_targets: targets,
        exhausted_search_bounds: 0,
        member_bound: 64,
    }
}

#[test]
fn member_bound_stops_the_enumeration_and_no_every_member_statement_is_made() {
    // A chain of four variables has four members (one per choice of the source of the chain).
    let class = chain(4);
    let targets = [v(1)];
    let unbounded = transport_across_class(&request(&class, &targets), &query()).unwrap();
    assert_eq!(unbounded.members().len(), 4);
    assert!(unbounded.enumeration_complete());

    let mut bounded_request = request(&class, &targets);
    bounded_request.member_bound = 2;
    let bounded = transport_across_class(&bounded_request, &query()).unwrap();
    assert_eq!(bounded.members().len(), 2);
    assert!(!bounded.enumeration_complete());
    assert_eq!(bounded.status(), EnvelopeStatus::Partial);
    assert_eq!(bounded.member_bound(), 2);
}

/// `E[outcome | do(treatment)]` from an experiment on `treatment`.
fn effect_query(outcome: u32, treatment: u32) -> TransportQuery {
    TransportQuery::new(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: v(outcome),
            treatment: ContinuousDomain::new(v(treatment), GridSpec::Values(Arc::from([0.0, 1.0]))),
        }),
        "trial",
        "target",
        [v(treatment)],
    )
}

fn pag_request<'a>(class: &'a Pag, targets: &'a [VariableId]) -> PagTransportRequest<'a> {
    PagTransportRequest {
        class,
        selection_targets: targets,
        exhausted_search_bounds: 0,
        member_bound: 64,
        completion_operations: antecedent_graph::DEFAULT_COMPLETION_OPERATIONS,
    }
}

fn kind(formula: &TransportFormula) -> &'static str {
    match formula {
        TransportFormula::Direct(_) => "direct",
        TransportFormula::Standardize { .. } => "standardize",
        TransportFormula::RecursiveFactorization { .. } => "recursive_factorization",
    }
}

/// `x o-> y <-o z` with `z` selected: `z -> y` and `z <-> y` are both completions. Where `z`
/// is a cause of `y` it can also share a latent cause with it (the edge is not visible), and
/// shifting the mechanism of a confounded cause moves the outcome law in a way no standardizer
/// captures. Where `z` only shares a cause with `y`, the shift never reaches the outcome.
#[test]
fn pag_members_disagree_when_a_selected_cause_may_share_a_latent_cause_with_the_outcome() {
    let mut class = Pag::with_variables(3);
    class.insert_circle_arrow(d(0), d(1)).unwrap();
    class.insert_circle_arrow(d(2), d(1)).unwrap();
    let targets = [v(2)];
    let envelope =
        transport_across_pag(&pag_request(&class, &targets), &effect_query(1, 0)).unwrap();

    assert_eq!(envelope.members().len(), 4);
    assert_eq!(envelope.status(), EnvelopeStatus::MembersDisagree);
    assert!(!envelope.formulas_agree());
    for member in envelope.members() {
        let z_is_a_cause = member.directed_edges.contains(&(v(2), v(1)));
        match (&member.verdict, z_is_a_cause) {
            (MemberVerdict::NotCertified { .. }, true) => {}
            // Where the treatment does not reach the outcome the intervention is irrelevant, and
            // the target's outcome law answers it whatever the selected cause does.
            (MemberVerdict::Identified { formula, rule }, true)
                if rule == "transport.sid.treatment_irrelevant" =>
            {
                assert_eq!(kind(formula), "direct");
                assert!(!member.directed_edges.contains(&(v(0), v(1))));
            }
            (MemberVerdict::Identified { formula, rule }, false) => {
                assert_eq!(kind(formula), "direct");
                assert!(
                    rule == "transport.sid.direct" || rule == "transport.sid.treatment_irrelevant",
                    "{rule}"
                );
            }
            other => panic!("{other:?}"),
        }
    }
}

fn temporal_request<'a>(
    class: TemporalClass<'a>,
    targets: &'a [VariableId],
    horizon_steps: u32,
) -> TemporalTransportRequest<'a> {
    TemporalTransportRequest {
        class,
        selection_targets: targets,
        exhausted_search_bounds: 0,
        member_bound: 64,
        completion_operations: antecedent_graph::DEFAULT_COMPLETION_OPERATIONS,
        horizon_steps,
        history: None,
    }
}

#[test]
fn a_temporal_cpdag_orients_contemporaneous_edges_both_ways_and_keeps_lagged_edges_forward() {
    // `a_t - b_t` is undirected: two completions, one per direction, the same at every slice.
    // `c_{t-1} -> a_t` is lagged and so stays forward in time; orienting `b_t -> a_t` would
    // create the collider `c_{t-1} -> a_t <- b_t` the class does not have, so only `a -> b`
    // completes it.
    let mut free = TemporalCpdag::empty();
    let a0 = free.add_lagged(v(0), Lag::from_raw(0)).unwrap();
    let b0 = free.add_lagged(v(1), Lag::from_raw(0)).unwrap();
    free.insert_undirected(a0, b0).unwrap();
    let envelope = transport_across_temporal_class(
        &temporal_request(TemporalClass::Cpdag(&free), &[], 0),
        &effect_query(1, 0),
    )
    .unwrap();
    assert_eq!(envelope.members().len(), 2);
    assert!(envelope.enumeration_complete());
    let oriented: Vec<Vec<(VariableId, VariableId)>> = envelope
        .members()
        .iter()
        .map(|m| m.directed_edges.iter().map(|e| (e.from, e.to)).collect())
        .collect();
    assert!(oriented.contains(&vec![(v(0), v(1))]));
    assert!(oriented.contains(&vec![(v(1), v(0))]));
    assert_eq!(envelope.unresolved().len(), 1);
    assert_eq!(envelope.unresolved()[0].reason, "undirected_in_equivalence_class");

    let mut shielded = TemporalCpdag::empty();
    let c1 = shielded.add_lagged(v(2), Lag::from_raw(1)).unwrap();
    let a0 = shielded.add_lagged(v(0), Lag::from_raw(0)).unwrap();
    let b0 = shielded.add_lagged(v(1), Lag::from_raw(0)).unwrap();
    shielded.insert_directed(c1, a0).unwrap();
    shielded.insert_undirected(a0, b0).unwrap();
    let envelope = transport_across_temporal_class(
        &temporal_request(TemporalClass::Cpdag(&shielded), &[], 0),
        &effect_query(1, 0),
    )
    .unwrap();
    assert_eq!(envelope.members().len(), 1);
    let member = &envelope.members()[0];
    assert!(member.directed_edges.contains(&LaggedEdge { from: v(2), to: v(0), lag: 1 }));
    assert!(member.directed_edges.contains(&LaggedEdge { from: v(0), to: v(1), lag: 0 }));
}

