//! Claim-level invalidation graph: classification of downstream claims
//! against hand-computable dependency graphs, calibration inheritance,
//! lineage and shared-data views, and order invariance.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use antecedent_contract::composition_verification::{
    CalibrationDeclaration, CalibrationState, CompositionGraph, CompositionNode, CompositionView,
    DependencyKind, GraphError, GraphRevalidation, NodeKind, NumericalCause, NumericalReason,
    ObservedEffect, PriorAuthority, TrustStanding, ViewError, ledger_effects,
    revalidate, shared_data_relations,
};
use antecedent_contract::evidence_ledger::{
    CombinationRequest, EvidenceLedger, ObservationId, PoolingDependence, Revalidation,
    SourceDeclaration, SourceKind, SynthesisOperation,
};
use antecedent_core::{CancellationToken, SemanticDigest};

fn d(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

#[derive(Clone)]
struct Params {
    cohort: u8,
    result: u8,
    trust: TrustStanding,
    target_unsupported: bool,
    result_calibration: CalibrationDeclaration,
}

fn params() -> Params {
    Params {
        cohort: 1,
        result: 30,
        trust: TrustStanding::Held,
        target_unsupported: false,
        result_calibration: CalibrationDeclaration::Held { record: d(90), coordinate: d(100) },
    }
}

fn node(key: &str, kind: NodeKind, id: u8) -> CompositionNode {
    CompositionNode::new(key, kind, d(id))
}

/// ```text
/// cohort ──data──► measurement ──model_version──► mechanisms ──structural──► result
///    │  ▲provider_trust                              ▲                       │ │
///    └─────evidence────────────────────────────────┘     cohort─data──►────┘ │
///                                                        result ─data/calibration─► reported_effect ─data─► decision
///                                                        result ─data─► transported ◄─support─ target
/// sibling_data ─data─► sibling_claim
/// ```
fn build(p: &Params) -> CompositionGraph {
    let mut g = CompositionGraph::new();
    let mut add = |n: CompositionNode| g.add_node(n).expect("node is accepted");
    add(node("cohort", NodeKind::CohortSource, p.cohort));
    add(node("indicator_provider", NodeKind::ExternalProvider, 50).with_trust(p.trust));
    add(node("measurement", NodeKind::MeasurementModel, 10)
        .with_structure(d(11))
        .with_representation("measurement_model/1")
        .with_assumptions(vec!["nondifferential error".to_owned()]));
    add(node("mechanisms", NodeKind::MechanismComposition, 20)
        .with_structure(d(21))
        .with_assumptions(vec!["causal sufficiency".to_owned()]));
    add(node("result", NodeKind::LedgerResult, p.result)
        .with_structure(d(31))
        .with_coordinate(d(100))
        .with_calibration(p.result_calibration.clone()));
    let target = node("target", NodeKind::TargetPopulation, 60);
    add(if p.target_unsupported {
        target.with_unsupported(vec!["income above 200k".to_owned()])
    } else {
        target
    });
    add(node("reported_effect", NodeKind::Claim, 40).with_coordinate(d(100)).with_calibration(
        CalibrationDeclaration::Inherited {
            from: "result".to_owned(),
            record: d(90),
            coordinate: d(100),
        },
    ));
    add(node("transported", NodeKind::TransportedResult, 70)
        .with_coordinate(d(101))
        .with_transformation("transport_to_target")
        .with_assumptions(vec!["s-admissible adjustment set".to_owned()]));
    add(node("decision", NodeKind::Decision, 80));
    add(node("sibling_data", NodeKind::Data, 200));
    add(node("sibling_claim", NodeKind::Claim, 201));
    let mut edge = |down: &str, up: &str, kind| g.add_edge(down, up, kind).expect("edge");
    edge("measurement", "cohort", DependencyKind::Data);
    edge("measurement", "indicator_provider", DependencyKind::ProviderTrust);
    edge("mechanisms", "measurement", DependencyKind::ModelVersion);
    edge("mechanisms", "cohort", DependencyKind::Evidence);
    edge("result", "mechanisms", DependencyKind::StructuralDerivation);
    edge("result", "cohort", DependencyKind::Data);
    edge("reported_effect", "result", DependencyKind::Data);
    edge("reported_effect", "result", DependencyKind::Calibration);
    edge("transported", "result", DependencyKind::Data);
    edge("transported", "target", DependencyKind::Support);
    edge("decision", "reported_effect", DependencyKind::Data);
    edge("sibling_claim", "sibling_data", DependencyKind::Data);
    g
}

fn no_effects() -> BTreeMap<String, ObservedEffect> {
    BTreeMap::new()
}

fn keys(r: &GraphRevalidation, class: Revalidation) -> Vec<&str> {
    r.keys_of(class)
}

#[test]
fn a_change_leaves_the_sibling_valid_and_recomputes_every_dependent() {
    let before = build(&params());
    let after = build(&Params { cohort: 2, ..params() });
    let r = revalidate(&before, &after, &no_effects()).expect("revalidate");
    assert_eq!(
        keys(&r, Revalidation::Recompute),
        vec![
            "cohort",
            "decision",
            "measurement",
            "mechanisms",
            "reported_effect",
            "result",
            "transported"
        ]
    );
    assert_eq!(
        keys(&r, Revalidation::StillValid),
        vec!["indicator_provider", "sibling_claim", "sibling_data", "target"]
    );
    assert!(keys(&r, Revalidation::Withdrawn).is_empty());
    // numerical invalidation only: no support is withdrawn and none is retained for old numbers
    for key in keys(&r, Revalidation::Recompute) {
        let claim = r.claim(key).expect("claim");
        assert!(claim.withdrawals.is_empty(), "{key}");
        assert_eq!(claim.authority, PriorAuthority::NotRetained, "{key}");
        assert!(claim.numerical.iter().all(|reason| reason.origin == "cohort"), "{key}");
    }
    // a refusal names the changed origin and does not call it a withdrawal
    let refusal = r.require_valid("decision").expect_err("stale decision");
    assert_eq!(refusal.code, "claim_revalidation_required");
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::composition_verification::RECOMPUTE_REQUIRED
    );
    assert_eq!(refusal.expected.as_deref(), Some("origin cohort"));
}

#[test]
fn reusing_a_structural_derivation_after_data_replacement_keeps_no_fit_authority() {
    let before = build(&params());
    let after = build(&Params { cohort: 2, ..params() });
    let r = revalidate(&before, &after, &no_effects()).expect("revalidate");
    let result = r.claim("result").expect("claim");
    // the structure of mechanisms is unchanged, but the result recomputes
    assert!(result.numerical.contains(&NumericalReason {
        origin: "cohort".to_owned(),
        via: Some(("mechanisms".to_owned(), DependencyKind::StructuralDerivation)),
        cause: NumericalCause::StructureReusedFitNotRetained,
    }));
    assert!(result.numerical.contains(&NumericalReason {
        origin: "cohort".to_owned(),
        via: Some(("cohort".to_owned(), DependencyKind::Data)),
        cause: NumericalCause::IdentityChanged,
    }));
    assert_eq!(result.class, Revalidation::Recompute);
    assert_eq!(result.authority, PriorAuthority::NotRetained);
}

// -- observed effects: ledger, plan, freshness -----------------------------------------------------

fn obs(range: std::ops::Range<u32>) -> Vec<ObservationId> {
    range.map(|i| ObservationId::from_key("cohort", &i.to_le_bytes())).collect()
}

fn pool(
    label: &str,
    sources: &[antecedent_contract::evidence_ledger::SourceId],
) -> CombinationRequest {
    CombinationRequest {
        label: label.to_owned(),
        operation: SynthesisOperation::StatisticalPooling {
            sources: sources.to_vec(),
            dependence: PoolingDependence::Independent,
        },
        replaces: None,
    }
}

#[test]
fn ledger_standings_drive_the_graph_classification() {
    let mut ledger = EvidenceLedger::new();
    let mut source = |label: &str, range| {
        ledger
            .add_source(
                SourceDeclaration::new(label, SourceKind::ObservationSet)
                    .with_observations(obs(range)),
            )
            .expect("source")
    };
    let (s1, s2, s3) = (source("s1", 0..10), source("s2", 10..20), source("s3", 20..30));
    let r_12 = ledger.combine(pool("s1_s2", &[s1, s2])).expect("pool");
    let r_23 = ledger.combine(pool("s2_s3", &[s2, s3])).expect("pool");
    let r_all = ledger.combine(pool("all", &[s1, s2, s3])).expect("pool");

    let mut g = CompositionGraph::new();
    for (key, kind, id) in [
        ("pooled_12", NodeKind::LedgerResult, 1),
        ("pooled_23", NodeKind::LedgerResult, 2),
        ("pooled_all", NodeKind::LedgerResult, 3),
        ("decision_12", NodeKind::Decision, 4),
        ("decision_23", NodeKind::Decision, 5),
        ("decision_all", NodeKind::Decision, 6),
    ] {
        g.add_node(node(key, kind, id)).expect("node");
    }
    for (down, up) in
        [("decision_12", "pooled_12"), ("decision_23", "pooled_23"), ("decision_all", "pooled_all")]
    {
        g.add_edge(down, up, DependencyKind::Evidence).expect("edge");
    }
    let bindings = [("pooled_12", r_12), ("pooled_23", r_23), ("pooled_all", r_all)];
    let fresh = ledger_effects(&ledger, &bindings).expect("effects");
    assert!(fresh.is_empty());

    ledger.withdraw_source(s1, "consent withdrawn").expect("withdraw");
    let effects = ledger_effects(&ledger, &bindings).expect("effects");
    let r = revalidate(&g, &g, &effects).expect("revalidate");
    // pooling s1 and s2 loses a member of two; three studies minus one recompute; one untouched
    assert_eq!(r.claim("pooled_12").expect("c").class, Revalidation::Withdrawn);
    assert_eq!(r.claim("decision_12").expect("c").class, Revalidation::Withdrawn);
    assert_eq!(r.claim("pooled_all").expect("c").class, Revalidation::Recompute);
    assert_eq!(r.claim("decision_all").expect("c").class, Revalidation::Recompute);
    assert_eq!(r.claim("pooled_23").expect("c").class, Revalidation::StillValid);
    assert_eq!(r.claim("decision_23").expect("c").class, Revalidation::StillValid);
    // the graph agrees with the ledger's own classification of the results
    for (key, id) in bindings {
        assert_eq!(r.claim(key).expect("c").class, ledger.standing(id).expect("standing"), "{key}");
    }
}

// -- lineage ---------------------------------------------------------------------------------------

#[test]
fn the_view_reports_lineage_boundaries_versions_and_unsupported_coordinates() {
    let g = build(&Params { target_unsupported: true, ..params() });
    let r = revalidate(&g, &g, &no_effects()).expect("revalidate");
    let view = CompositionView::of(&g, &r, "transported", &[]).expect("view");
    let upstream: Vec<&str> = view.upstream.iter().map(|e| e.key.as_str()).collect();
    assert_eq!(
        upstream,
        vec!["cohort", "indicator_provider", "measurement", "mechanisms", "result", "target"]
    );
    assert_eq!(view.claim.key, "transported");
    assert_eq!(
        view.transformations.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(),
        vec!["measurement_model", "mechanism_composition", "transport_to_target"]
    );
    assert_eq!(
        view.assumptions.iter().map(|a| a.statement.as_str()).collect::<Vec<_>>(),
        vec!["nondifferential error", "causal sufficiency", "s-admissible adjustment set"]
    );
    assert_eq!(view.versions(), vec![("measurement", "measurement_model/1")]);
    assert_eq!(view.unsupported.len(), 1);
    assert_eq!(view.unsupported[0].node, "target");
    assert_eq!(view.unsupported[0].coordinate, "income above 200k");
    // sibling claims are not in the lineage
    assert!(view.upstream.iter().all(|e| !e.key.starts_with("sibling")));
    // the calibration trail names where the record came from
    let reported = CompositionView::of(&g, &r, "reported_effect", &[]).expect("view");
    assert_eq!(reported.claim.calibration.state, CalibrationState::Inherited);
    assert_eq!(reported.claim.calibration.from.as_deref(), Some("result"));
    assert!(matches!(
        CompositionView::of(&g, &r, "absent", &[]),
        Err(ViewError::Graph(GraphError::UnknownNode(key))) if key == "absent"
    ));
}

#[test]
fn shared_data_comes_from_the_ledger_overlap_and_unknown_is_never_independent() {
    let mut ledger = EvidenceLedger::new();
    let a = ledger
        .add_source(
            SourceDeclaration::new("a", SourceKind::ObservationSet).with_observations(obs(0..100)),
        )
        .expect("a");
    let b = ledger
        .add_source(
            SourceDeclaration::new("b", SourceKind::ObservationSet).with_observations(obs(50..150)),
        )
        .expect("b");
    let c = ledger
        .add_source(
            SourceDeclaration::new("c", SourceKind::ObservationSet)
                .with_observations(obs(200..210)),
        )
        .expect("c");
    let vendor = ledger
        .add_source(SourceDeclaration::new("vendor", SourceKind::ExternalClaim))
        .expect("vendor");
    let mut g = CompositionGraph::new();
    for (key, source) in [("na", a), ("nb", b), ("nc", c), ("nv", vendor)] {
        g.add_node(node(key, NodeKind::CohortSource, 1).with_evidence(vec![source])).expect("node");
    }
    g.add_node(node("pooled", NodeKind::LedgerResult, 9)).expect("node");
    for up in ["na", "nb", "nc", "nv"] {
        g.add_edge("pooled", up, DependencyKind::Evidence).expect("edge");
    }
    let cancel = CancellationToken::new();
    let relations = shared_data_relations(&g, &ledger, &cancel).expect("relations");
    let listed: Vec<(&str, &str, &str, u64)> = relations
        .iter()
        .map(|r| (r.first.as_str(), r.second.as_str(), r.relation, r.shared_observations))
        .collect();
    // rows 50..100 are shared by a and b; c is disjoint from both; the vendor's rows are unknown
    assert_eq!(
        listed,
        vec![
            ("na", "nb", "shared_data", 50),
            ("na", "nv", "unknown_dependence", 0),
            ("nb", "nv", "unknown_dependence", 0),
            ("nc", "nv", "unknown_dependence", 0),
        ]
    );
    let r = revalidate(&g, &g, &no_effects()).expect("revalidate");
    let view = CompositionView::of(&g, &r, "pooled", &relations).expect("view");
    assert_eq!(view.shared_data.len(), 4);
    assert_eq!(view.evidence.len(), 4);

    cancel.cancel();
    assert_eq!(shared_data_relations(&g, &ledger, &cancel), Err(ViewError::Cancelled));
}

// -- declaration checks and order invariance ----------------------------------------------------------

