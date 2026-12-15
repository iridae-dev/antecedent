//! Engineering tests of the surface `composition_verification_facade.rs` covers. `composition_verification_facade.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use antecedent::analysis::composition_verification::{
    CalibrationDeclaration, CalibrationState, ClaimStanding, CompositionGraph, CompositionNode,
    CompositionVerification, DependencyKind, NodeKind, NumericalCause, ObservedEffect,
    PriorAuthority, Revalidation, WithdrawalKind, consume_composition_verification_artifact,
    freshness_effects, invalidation_effects, ledger_effects, query_revalidation, stage_effects,
    stage_node, stage_node_with_standing,
};
use std::sync::Arc;

use antecedent_contract::evidence_ledger::{
    CombinationRequest, EvidenceLedger, ObservationId, PoolingDependence, SourceDeclaration,
    SourceKind, SynthesisOperation,
};
use antecedent_contract::{
    ClaimDomains, ClaimEnvelope, ClaimKind, DomainStatus, ReasoningView, SlotAvailability,
};
use antecedent_core::recalc::{
    CalibrationInput, RecalcCapabilities, RecalcPlan, RetargetSupport, Stage, StageIdentities,
    StageIdentity,
};
use antecedent_core::{
    CancellationToken, ContractIdentities, QueryId, SemanticDigest, StateVersion,
};
use antecedent_state::{InvalidationLog, InvalidationTarget};

const STAGES: [Stage; 15] = [
    Stage::Graph,
    Stage::Query,
    Stage::Regime,
    Stage::Evidence,
    Stage::SourcePopulation,
    Stage::TargetPopulation,
    Stage::DataSnapshot,
    Stage::RowDesign,
    Stage::TreatmentGrid,
    Stage::LearnerFoldsRng,
    Stage::Utility,
    Stage::Identification,
    Stage::ScoreArtifact,
    Stage::Law,
    Stage::Decision,
];

fn identities(versions: &BTreeMap<Stage, &str>) -> StageIdentities {
    let mut ids = StageIdentities::new();
    for stage in STAGES {
        let version = versions.get(&stage).copied().unwrap_or("v1");
        ids.set(stage, StageIdentity::of(&stage.label(), &[version.as_bytes()]));
    }
    ids
}

fn plan(previous: &StageIdentities, requested: &StageIdentities) -> RecalcPlan {
    RecalcPlan::plan(
        previous,
        requested,
        &RecalcCapabilities::in_process(RetargetSupport::Supported),
    )
}

fn d(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

fn fixture_claim() -> ClaimEnvelope {
    ClaimEnvelope::new(
        d(1),
        ContractIdentities::new(d(10), d(11), Some(d(12)), Some(d(13)), d(14), d(15), d(16)),
        ClaimKind::Point,
        Some(0.5),
        Some(Arc::from("units")),
        ReasoningView::new(
            SlotAvailability::unavailable("fixture"),
            SlotAvailability::unavailable("fixture"),
            SlotAvailability::unavailable("fixture"),
            SlotAvailability::unavailable("fixture"),
        ),
        ClaimDomains::new(
            DomainStatus::Identified,
            DomainStatus::Supported,
            DomainStatus::Evaluated,
        ),
        Some(d(77)),
        [Arc::<str>::from("prior:p0")],
    )
}

/// data -> `score_fit` (structure: identification) -> law (target support) -> decision.
fn composition(plan: &RecalcPlan, law_calibration: CalibrationDeclaration) -> CompositionGraph {
    let mut g = CompositionGraph::new();
    let node = |key, kind, stage| stage_node(key, kind, plan, stage).expect("stage in plan");
    let identification = node("identification", NodeKind::Claim, Stage::Identification);
    let structure = identification.identity;
    g.add_node(identification).expect("node");
    g.add_node(node("data", NodeKind::Data, Stage::DataSnapshot)).expect("node");
    g.add_node(node("target", NodeKind::TargetPopulation, Stage::TargetPopulation)).expect("node");
    let target_identity = g.node("target").expect("target").identity;
    g.add_node(
        node("score_fit", NodeKind::LedgerResult, Stage::ScoreArtifact).with_structure(structure),
    )
    .expect("node");
    g.add_node(
        node("law", NodeKind::TransportedResult, Stage::Law)
            .with_coordinate(target_identity)
            .with_calibration(law_calibration),
    )
    .expect("node");
    g.add_node(node("decision", NodeKind::Decision, Stage::Decision)).expect("node");
    g.add_edge("score_fit", "identification", DependencyKind::StructuralDerivation).expect("edge");
    g.add_edge("score_fit", "data", DependencyKind::Data).expect("edge");
    g.add_edge("law", "score_fit", DependencyKind::Data).expect("edge");
    g.add_edge("law", "target", DependencyKind::Support).expect("edge");
    g.add_edge("decision", "law", DependencyKind::Data).expect("edge");
    g
}

const BINDINGS: [(&str, Stage); 5] = [
    ("identification", Stage::Identification),
    ("data", Stage::DataSnapshot),
    ("score_fit", Stage::ScoreArtifact),
    ("law", Stage::Law),
    ("decision", Stage::Decision),
];

#[test]
fn replacing_the_data_snapshot_recomputes_the_fit_and_keeps_no_old_authority() {
    let base = BTreeMap::new();
    let mut changed = BTreeMap::new();
    changed.insert(Stage::DataSnapshot, "v2");
    let (previous_ids, requested_ids) = (identities(&base), identities(&changed));
    let requested = plan(&previous_ids, &requested_ids);
    let previous_plan = plan(&previous_ids, &previous_ids);
    // planner oracle
    assert_eq!(requested.status(Stage::Identification).expect("status").tag(), "reused");
    for stage in [Stage::ScoreArtifact, Stage::Law, Stage::Decision] {
        assert_eq!(requested.status(stage).expect("status").tag(), "recomputed", "{stage}");
    }

    let before = composition(&previous_plan, CalibrationDeclaration::PointOnly);
    let after = composition(&requested, CalibrationDeclaration::PointOnly);
    let effects = stage_effects(&requested, &BINDINGS);
    let verification =
        CompositionVerification::verify(Some(&before), &after, &effects, None).expect("verify");
    let r = verification.revalidation();
    assert_eq!(r.keys_of(Revalidation::Recompute), vec!["data", "decision", "law", "score_fit"]);
    assert_eq!(r.keys_of(Revalidation::StillValid), vec!["identification", "target"]);
    // the structural derivation was reused; the fit and its uncertainty were not retained
    let fit = verification.classify("score_fit").expect("claim");
    assert!(fit.numerical.iter().any(|n| n.cause == NumericalCause::StructureReusedFitNotRetained));
    let refusal = verification.require_valid("decision").expect_err("stale");
    assert_eq!(refusal.code, "claim_revalidation_required");
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::composition_verification::RECOMPUTE_REQUIRED
    );
    assert!(refusal.remedy.is_some());
    assert!(verification.require_valid("identification").is_ok());
}

#[test]
fn a_declared_record_that_names_no_attesting_registry_record_reads_as_required() {
    use antecedent::analysis::composition_verification::{
        registry_record_attests, registry_record_identity, registry_resolved_calibration,
        unresolved_registry_calibrations,
    };
    let base = BTreeMap::new();
    let ids = identities(&base);
    let current = plan(&ids, &ids);
    let target =
        stage_node("target", NodeKind::TargetPopulation, &current, Stage::TargetPopulation)
            .expect("target")
            .identity;
    // A producer's invented digest names no shipped record.
    let invented = CalibrationDeclaration::Held { record: d(90), coordinate: target };
    let named = registry_record_identity("cov.screening");
    let inherited = CalibrationDeclaration::Inherited {
        from: "score_fit".into(),
        record: d(90),
        coordinate: target,
    };
    assert!(!registry_record_attests(&d(90)));
    assert!(!registry_record_attests(&registry_record_identity("cov.no_such_record")));
    assert!(!registry_record_attests(&named));
    assert_eq!(registry_resolved_calibration(&invented), CalibrationDeclaration::Required);
    assert_eq!(registry_resolved_calibration(&inherited), CalibrationDeclaration::Required);
    assert_eq!(
        registry_resolved_calibration(&CalibrationDeclaration::Held {
            record: named,
            coordinate: target
        }),
        CalibrationDeclaration::Required
    );
    assert_eq!(
        registry_resolved_calibration(&CalibrationDeclaration::PointOnly),
        CalibrationDeclaration::PointOnly
    );
    assert_eq!(
        registry_resolved_calibration(&CalibrationDeclaration::Required),
        CalibrationDeclaration::Required
    );
    assert_ne!(
        registry_resolved_calibration(&CalibrationDeclaration::PointOnly),
        CalibrationDeclaration::Required
    );

    let graph = composition(&current, invented);
    assert_eq!(unresolved_registry_calibrations(&graph), vec!["law".to_owned()]);
    let plain =
        CompositionVerification::verify(None, &graph, &BTreeMap::new(), None).expect("declared");
    let declared = plain.classify("law").expect("claim");
    assert_eq!(declared.class, Revalidation::StillValid);
    assert_eq!(declared.calibration.state, CalibrationState::Held);
    assert_eq!(
        plain.classify("decision").expect("decision").calibration.state,
        CalibrationState::NotApplicable
    );
    let resolved =
        CompositionVerification::verify_against_registry(None, &graph, &BTreeMap::new(), None)
            .expect("resolved");
    let required = resolved.classify("law").expect("claim");
    assert_eq!(required.class, Revalidation::StillValid);
    assert_eq!(required.calibration.state, CalibrationState::Required);
    assert!(required.calibration.newly_required);
    assert_eq!(required.calibration.detail, Some("no_record"));
    assert!(resolved.require_valid("law").is_ok());
    assert_eq!(
        resolved.classify("decision").expect("decision").calibration.state,
        CalibrationState::NotApplicable
    );
    assert_eq!(
        resolved.classify("score_fit").expect("fit").calibration.state,
        CalibrationState::NotApplicable
    );
}

#[test]
fn a_fresh_consumer_replays_the_export_and_refuses_tampering() {
    let base = BTreeMap::new();
    let mut changed = BTreeMap::new();
    changed.insert(Stage::DataSnapshot, "v2");
    let (previous_ids, requested_ids) = (identities(&base), identities(&changed));
    let requested = plan(&previous_ids, &requested_ids);
    let previous_plan = plan(&previous_ids, &previous_ids);
    let before = composition(&previous_plan, CalibrationDeclaration::PointOnly);
    let after = composition(&requested, CalibrationDeclaration::PointOnly);
    let effects = stage_effects(&requested, &BINDINGS);
    let verification =
        CompositionVerification::verify(Some(&before), &after, &effects, None).expect("verify");
    let bytes = verification.export("composition-facade").expect("export");

    let consumed = consume_composition_verification_artifact(&bytes, Some(verification.identity()))
        .expect("consume");
    assert_eq!(consumed.identity(), verification.identity());
    assert_eq!(consumed.revalidation(), verification.revalidation());
    // the decision rests on the law, the score fit, the identification, the data and the target
    assert_eq!(consumed.view("decision").expect("view").upstream.len(), 5);
    assert!(consumed.require_valid("decision").is_err());

    let mut flipped = bytes.clone();
    let middle = flipped.len() / 2;
    flipped[middle] ^= 0xff;
    let tampered = consume_composition_verification_artifact(&flipped, None).expect_err("tampered");
    assert_eq!(tampered.code, "invalid_argument");
    assert_eq!(
        tampered.detail,
        antecedent_core::reason_details::composition_verification::ARTIFACT_INVALID
    );
    for offset in [0, bytes.len() / 4, 3 * bytes.len() / 4, bytes.len() - 1] {
        let mut other = bytes.clone();
        other[offset] ^= 0x01;
        assert!(consume_composition_verification_artifact(&other, None).is_err(), "byte {offset}");
    }
    let stale = consumed.require_valid("decision").expect_err("recompute");
    assert_eq!(
        stale.detail,
        antecedent_core::reason_details::composition_verification::RECOMPUTE_REQUIRED
    );
    let other_identity = "0".repeat(64);
    let wrong = consume_composition_verification_artifact(&bytes, Some(other_identity.as_str()))
        .expect_err("retained identity");
    assert_eq!(
        wrong.detail,
        antecedent_core::reason_details::composition_verification::IDENTITY_MISMATCH
    );
    assert!(wrong.remedy.is_some());
}

#[test]
fn invalidation_log_and_claim_freshness_drive_the_classification() {
    let mut g = CompositionGraph::new();
    for (key, kind, id) in [
        ("query_result", NodeKind::LedgerResult, 1),
        ("model", NodeKind::MechanismComposition, 2),
        ("report", NodeKind::Claim, 3),
        ("other_report", NodeKind::Claim, 4),
    ] {
        g.add_node(CompositionNode::new(key, kind, d(id))).expect("node");
    }
    g.add_edge("report", "query_result", DependencyKind::Data).expect("edge");
    g.add_edge("other_report", "model", DependencyKind::ModelVersion).expect("edge");

    let mut log = InvalidationLog::new();
    log.push(
        StateVersion::from_raw(3),
        InvalidationTarget::QueryResult(QueryId::from_raw(7)),
        "new rows arrived",
    );
    let bindings = [
        ("query_result", InvalidationTarget::QueryResult(QueryId::from_raw(7))),
        ("model", InvalidationTarget::Model(antecedent_core::ModelId::from_raw(1))),
    ];
    // before the entry: nothing; after it: the bound query result recomputes, the model does not
    assert!(invalidation_effects(&log, StateVersion::from_raw(3), &bindings).is_empty());
    assert_eq!(
        query_revalidation(&log, QueryId::from_raw(7), StateVersion::from_raw(3)),
        Revalidation::StillValid
    );
    let effects = invalidation_effects(&log, StateVersion::from_raw(2), &bindings);
    assert_eq!(
        query_revalidation(&log, QueryId::from_raw(7), StateVersion::from_raw(2)),
        Revalidation::Recompute
    );
    assert_eq!(effects.keys().map(String::as_str).collect::<Vec<_>>(), vec!["query_result"]);
    let verification =
        CompositionVerification::verify(Some(&g), &g, &effects, None).expect("verify");
    assert_eq!(verification.classify("report").expect("c").class, Revalidation::Recompute);
    assert_eq!(verification.classify("other_report").expect("c").class, Revalidation::StillValid);

    // a withdrawn claim withdraws what is built on it; an offline receiver learns nothing
    let claim = fixture_claim();
    let withdrawn = claim.freshness(None, None, None, true, true);
    let offline = claim.freshness(None, None, None, false, true);
    // a snapshot that no longer matches asks for recomputation, not withdrawal
    let moved_on = claim.freshness(None, Some(d(200)), None, false, true);
    assert!(matches!(
        ObservedEffect::from_freshness(&moved_on),
        Some(ObservedEffect::Recomputed { .. })
    ));
    let effects = freshness_effects(&[("model", &withdrawn), ("query_result", &offline)]);
    assert_eq!(effects.len(), 1);
    assert!(matches!(effects.get("model"), Some(ObservedEffect::Withdrawn { .. })));
    let verification =
        CompositionVerification::verify(Some(&g), &g, &effects, None).expect("verify");
    assert_eq!(verification.classify("other_report").expect("c").class, Revalidation::Withdrawn);
    assert_eq!(verification.classify("report").expect("c").class, Revalidation::StillValid);
    let refusal = verification.require_valid("other_report").expect_err("withdrawn");
    assert_eq!(refusal.code, "claim_support_withdrawn");
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::composition_verification::INPUT_RETIRED
    );
}

#[test]
fn a_claim_older_than_the_trimmed_audit_trail_is_refused_not_reported_unchanged() {
    let target = InvalidationTarget::QueryResult(QueryId::from_raw(7));
    let mut log = InvalidationLog::new();
    for version in 1..=200 {
        log.push(StateVersion::from_raw(version), target.clone(), "new rows arrived");
    }
    log.trim_audit(50);
    let through = log.pruned_through().expect("the trail was trimmed");
    let bindings = [("query_result", target.clone())];

    let refused = invalidation_effects(&log, StateVersion::from_raw(1), &bindings);
    match refused.get("query_result") {
        Some(ObservedEffect::Refused { detail }) => {
            assert!(detail.contains(&log.pruned_head().to_hex()), "{detail}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }

    let answered = invalidation_effects(&log, through, &bindings);
    assert!(matches!(answered.get("query_result"), Some(ObservedEffect::Recomputed { .. })));
    assert_eq!(
        query_revalidation(&log, QueryId::from_raw(7), StateVersion::from_raw(1)),
        Revalidation::Recompute,
        "the staleness index still answers for any version"
    );
}

fn obs(range: std::ops::Range<u32>) -> Vec<ObservationId> {
    range.map(|i| ObservationId::from_key("cohort", &i.to_le_bytes())).collect()
}

#[test]
fn the_ledger_supplies_standings_overlap_and_a_state_the_consumer_checks() {
    let mut ledger = EvidenceLedger::new();
    let mut add = |label: &str, range| {
        ledger
            .add_source(
                SourceDeclaration::new(label, SourceKind::ObservationSet)
                    .with_observations(obs(range)),
            )
            .expect("source")
    };
    let (s1, s2, s3) = (add("s1", 0..10), add("s2", 5..15), add("s3", 20..30));
    let pooled = |sources: &[_]| CombinationRequest {
        label: "pooled".to_owned(),
        operation: SynthesisOperation::StatisticalPooling {
            sources: sources.to_vec(),
            dependence: PoolingDependence::Independent,
        },
        replaces: None,
    };
    let r_13 = ledger.combine(pooled(&[s1, s3])).expect("pool");

    let mut g = CompositionGraph::new();
    for (key, kind, id, sources) in [
        ("study_1", NodeKind::CohortSource, 1, vec![s1]),
        ("study_2", NodeKind::CohortSource, 2, vec![s2]),
        ("study_3", NodeKind::CohortSource, 3, vec![s3]),
    ] {
        g.add_node(CompositionNode::new(key, kind, d(id)).with_evidence(sources)).expect("node");
    }
    g.add_node(CompositionNode::new("pooled_13", NodeKind::LedgerResult, d(4))).expect("node");
    g.add_node(CompositionNode::new("decision", NodeKind::Decision, d(5))).expect("node");
    g.add_node(CompositionNode::new("overlap_check", NodeKind::Claim, d(6))).expect("node");
    g.add_edge("overlap_check", "study_1", DependencyKind::Evidence).expect("edge");
    g.add_edge("overlap_check", "study_2", DependencyKind::Evidence).expect("edge");
    g.add_edge("pooled_13", "study_1", DependencyKind::Evidence).expect("edge");
    g.add_edge("pooled_13", "study_3", DependencyKind::Evidence).expect("edge");
    g.add_edge("decision", "pooled_13", DependencyKind::Data).expect("edge");

    let cancel = CancellationToken::new();
    let effects = ledger_effects(&ledger, &[("pooled_13", r_13)]).expect("effects");
    assert!(effects.is_empty());
    let verification =
        CompositionVerification::verify(None, &g, &effects, Some((&ledger, &cancel))).expect("v");
    let view = verification.view("decision").expect("view");
    // study_2 is not in the decision's lineage, so the overlap with study_1 is not either
    assert!(view.shared_data.is_empty());
    assert_eq!(view.evidence.len(), 2);
    // rows 5..10 are shared by study_1 and study_2
    let overlap = verification.view("overlap_check").expect("view");
    assert_eq!(overlap.shared_data.len(), 1);
    assert_eq!(
        (overlap.shared_data[0].relation, overlap.shared_data[0].shared_observations),
        ("shared_data", 5)
    );

    let bytes = verification.export("composition-ledger").expect("export");
    let consumed = consume_composition_verification_artifact(&bytes, None).expect("consume");
    consumed.verify_ledger(&ledger, &cancel).expect("same ledger state");
    // after a withdrawal the consumer's ledger is at another state than the one declared
    ledger.withdraw_source(s1, "consent withdrawn").expect("withdraw");
    let refusal = consumed.verify_ledger(&ledger, &cancel).expect_err("moved");
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::composition_verification::LEDGER_MISMATCH
    );
    // classification of the new standing: the pooled result of two now has one member
    let effects = ledger_effects(&ledger, &[("pooled_13", r_13)]).expect("effects");
    let moved = CompositionVerification::verify(Some(&g), &g, &effects, Some((&ledger, &cancel)))
        .expect("verify");
    assert_eq!(moved.classify("pooled_13").expect("c").class, Revalidation::Withdrawn);
    assert_eq!(moved.classify("decision").expect("c").class, Revalidation::Withdrawn);
    assert_eq!(moved.classify("study_3").expect("c").class, Revalidation::StillValid);
}

/// The law, stated with the calibration record the plan's calibration input names.
fn calibrated_composition(plan: &RecalcPlan, record: u8) -> CompositionGraph {
    let g = composition(plan, CalibrationDeclaration::PointOnly);
    let target = g.node("target").expect("target").identity;
    let law = stage_node_with_standing(
        "law",
        NodeKind::TransportedResult,
        plan,
        Stage::Law,
        ClaimStanding::native_point().with_calibration(CalibrationDeclaration::Held {
            record: d(record),
            coordinate: target,
        }),
    )
    .expect("law in plan")
    .with_coordinate(target);
    // rebuild with the stated standing: nodes are immutable once added
    let mut out = CompositionGraph::new();
    for node in g.nodes().filter(|n| n.key != "law") {
        out.add_node(node.clone()).expect("node");
    }
    out.add_node(law).expect("node");
    for edge in g.edges() {
        out.add_edge(&edge.downstream, &edge.upstream, edge.kind).expect("edge");
    }
    out
}

fn calibrated(record: Option<(u8, u8)>) -> (StageIdentities, StageIdentities) {
    let mut previous = identities(&BTreeMap::new());
    previous.set_calibration(&CalibrationInput::Held {
        record: StageIdentity::of("record", &[&[90]]),
        coordinate: StageIdentity::of("coordinate", &[&[100]]),
    });
    let mut requested = identities(&BTreeMap::new());
    if let Some((record, coordinate)) = record {
        requested.set_calibration(&CalibrationInput::Held {
            record: StageIdentity::of("record", &[&[record]]),
            coordinate: StageIdentity::of("coordinate", &[&[coordinate]]),
        });
    }
    (previous, requested)
}

#[test]
fn a_re_measured_calibration_record_recomputes_the_law_and_leaves_the_fit_valid() {
    let (previous_ids, requested_ids) = calibrated(Some((91, 100)));
    let requested = plan(&previous_ids, &requested_ids);
    let previous_plan = plan(&previous_ids, &previous_ids);
    assert_eq!(requested.revalidation(Stage::Law), Some(Revalidation::Recompute));
    assert_eq!(requested.revalidation(Stage::ScoreArtifact), Some(Revalidation::StillValid));
    let before = calibrated_composition(&previous_plan, 90);
    let after = calibrated_composition(&requested, 91);
    let effects = stage_effects(&requested, &BINDINGS);
    let verification =
        CompositionVerification::verify(Some(&before), &after, &effects, None).expect("verify");
    let law = verification.classify("law").expect("c");
    assert_eq!(law.class, Revalidation::Recompute);
    assert_eq!(law.authority, PriorAuthority::NotRetained);
    assert_eq!(law.calibration.state, CalibrationState::Held);
    assert!(!law.calibration.newly_required);
    assert!(!law.withdrawn_for(WithdrawalKind::Calibration));
    let decision = verification.classify("decision").expect("c");
    assert_eq!(decision.class, Revalidation::Recompute);
    assert_eq!(decision.calibration.state, CalibrationState::NotApplicable);
    let fit = verification.classify("score_fit").expect("c");
    assert_eq!(fit.class, Revalidation::StillValid);
    assert_eq!(fit.authority, PriorAuthority::Retained);
    assert_eq!(fit.calibration.state, CalibrationState::NotApplicable);
    assert_eq!(verification.classify("data").expect("c").class, Revalidation::StillValid);
}

#[test]
fn a_calibration_input_that_is_gone_withdraws_the_law_and_the_decision() {
    let (previous_ids, requested_ids) = calibrated(None);
    let requested = plan(&previous_ids, &requested_ids);
    let previous_plan = plan(&previous_ids, &previous_ids);
    assert_eq!(requested.revalidation(Stage::Law), Some(Revalidation::Withdrawn));
    assert_eq!(requested.revalidation(Stage::Decision), Some(Revalidation::Withdrawn));
    // the stage statuses read as withdrawals too, never as recomputations
    let observed = stage_effects(&requested, &BINDINGS);
    for key in ["law", "decision"] {
        assert!(matches!(observed.get(key), Some(ObservedEffect::Withdrawn { .. })), "{key}");
    }
    // the plan's class is adapted into the claim graph as an observed effect
    let mut effects = BTreeMap::new();
    for (key, stage) in [("law", Stage::Law), ("decision", Stage::Decision)] {
        let class = requested.revalidation(stage).expect("stage");
        if let Some(effect) = ObservedEffect::from_revalidation(class, format!("plan:{stage}")) {
            effects.insert(key.to_owned(), effect);
        }
    }
    let before = calibrated_composition(&previous_plan, 90);
    let after = calibrated_composition(&previous_plan, 90);
    let verification =
        CompositionVerification::verify(Some(&before), &after, &effects, None).expect("verify");
    assert_eq!(verification.classify("law").expect("c").class, Revalidation::Withdrawn);
    assert_eq!(verification.classify("decision").expect("c").class, Revalidation::Withdrawn);
    assert_eq!(verification.classify("score_fit").expect("c").class, Revalidation::StillValid);
}

#[test]
fn a_removed_premise_withdraws_a_bound_result_and_data_only_recomputes_it() {
    use antecedent_core::recalc::{ChangeKind, StageIdentity as Id};
    use antecedent_state::ChangedInput;
    let at = |n| StateVersion::from_raw(n);
    let report = InvalidationTarget::QueryResult(QueryId::from_raw(7));
    let other = InvalidationTarget::QueryResult(QueryId::from_raw(8));
    let bound = [("report", report.clone()), ("other", other)];
    let data = |change| ChangedInput {
        stage: Stage::DataSnapshot,
        change,
        identity: Id::of("data", &[b"1"]),
    };
    let removed = ChangedInput {
        stage: Stage::Graph,
        change: ChangeKind::Removed,
        identity: Id::of("constraint", &[b"c1"]),
    };

    assert!(invalidation_effects(&InvalidationLog::new(), at(1), &bound).is_empty());

    let mut log = InvalidationLog::new();
    log.push_input(at(2), report.clone(), "append_data", data(ChangeKind::Modified));
    let effects = invalidation_effects(&log, at(1), &bound);
    match effects.get("report") {
        Some(ObservedEffect::Recomputed { cause }) => {
            assert!(cause.contains("invalidation.at_version:2:"), "{cause}");
            assert!(cause.contains("data_snapshot"), "{cause}");
        }
        other => panic!("modified data recomputes the bound query, got {other:?}"),
    }
    assert!(effects.get("other").is_none());
    assert_eq!(query_revalidation(&log, QueryId::from_raw(7), at(1)), Revalidation::Recompute);
    assert_eq!(query_revalidation(&log, QueryId::from_raw(8), at(1)), Revalidation::StillValid);

    log.push_input(at(3), report.clone(), "add_data", data(ChangeKind::Added));
    assert!(matches!(
        invalidation_effects(&log, at(2), &bound).get("report"),
        Some(ObservedEffect::Recomputed { .. })
    ));

    log.push_input(at(4), InvalidationTarget::AllResults, "remove_constraint", removed.clone());
    log.push_input(
        at(5),
        InvalidationTarget::AllResults,
        "append_data",
        data(ChangeKind::Modified),
    );
    let effects = invalidation_effects(&log, at(1), &bound);
    assert!(matches!(effects.get("report"), Some(ObservedEffect::Withdrawn { .. })));
    assert!(matches!(effects.get("other"), Some(ObservedEffect::Withdrawn { .. })));
    assert_eq!(query_revalidation(&log, QueryId::from_raw(7), at(1)), Revalidation::Withdrawn);
    assert!(matches!(
        invalidation_effects(&log, at(4), &bound).get("report"),
        Some(ObservedEffect::Recomputed { .. })
    ));
    assert_eq!(query_revalidation(&log, QueryId::from_raw(7), at(5)), Revalidation::StillValid);

    let mut trimmed = InvalidationLog::new();
    trimmed.push_input(at(1), report.clone(), "append_data", data(ChangeKind::Modified));
    trimmed.push_input(at(2), report.clone(), "append_data", data(ChangeKind::Modified));
    trimmed.push_input(at(3), report, "remove_constraint", removed);
    trimmed.trim_audit(1);
    let refused = invalidation_effects(&trimmed, at(0), &bound);
    for key in ["report", "other"] {
        match refused.get(key) {
            Some(ObservedEffect::Refused { detail }) => {
                assert!(detail.contains("trimmed"), "{key}: {detail}");
            }
            other => panic!("{key} must be refused when the log was trimmed, got {other:?}"),
        }
    }
    let through = trimmed.pruned_through().expect("trimmed");
    assert!(matches!(
        invalidation_effects(&trimmed, through, &bound).get("report"),
        Some(ObservedEffect::Withdrawn { .. })
    ));
    assert!(invalidation_effects(&trimmed, through, &bound).get("other").is_none());
}

fn standing_node(key: &str, kind: NodeKind, byte: u8) -> CompositionNode {
    CompositionNode::new(key, kind, d(byte))
}

#[test]
fn composition_establishes_only_the_standing_the_nodes_declare() {
    let coordinate = d(4);
    let record = d(5);

    let mut held = CompositionGraph::new();
    held.add_node(
        standing_node("law", NodeKind::TransportedResult, 1)
            .with_coordinate(coordinate)
            .with_calibration(CalibrationDeclaration::Held { record, coordinate }),
    )
    .expect("node");
    let established =
        CompositionVerification::verify(Some(&held), &held, &BTreeMap::new(), None).expect("held");
    let law = established.classify("law").expect("law");
    assert_eq!(law.class, Revalidation::StillValid);
    assert_eq!(law.authority, PriorAuthority::Retained);
    assert_eq!(law.calibration.state, CalibrationState::Held);
    assert!(!law.calibration.newly_required);
    assert!(law.withdrawals.is_empty());

    let mut point = CompositionGraph::new();
    point.add_node(standing_node("fit", NodeKind::LedgerResult, 2)).expect("node");
    let retained = CompositionVerification::verify(Some(&point), &point, &BTreeMap::new(), None)
        .expect("point");
    let fit = retained.classify("fit").expect("fit");
    assert_eq!(fit.class, Revalidation::StillValid);
    assert_eq!(fit.authority, PriorAuthority::Retained);
    assert_eq!(fit.calibration.state, CalibrationState::NotApplicable);

    let mut inherited = CompositionGraph::new();
    inherited
        .add_node(standing_node("fit", NodeKind::LedgerResult, 2).with_coordinate(coordinate))
        .expect("node");
    inherited
        .add_node(
            standing_node("law", NodeKind::TransportedResult, 1)
                .with_coordinate(coordinate)
                .with_calibration(CalibrationDeclaration::Inherited {
                    from: "fit".into(),
                    record,
                    coordinate,
                }),
        )
        .expect("node");
    inherited.add_edge("law", "fit", DependencyKind::Calibration).expect("edge");
    let reduced =
        CompositionVerification::verify(Some(&inherited), &inherited, &BTreeMap::new(), None)
            .expect("inherited");
    let law = reduced.classify("law").expect("law");
    assert_eq!(law.calibration.state, CalibrationState::Lost);
    assert_eq!(law.calibration.detail, Some("upstream_calibration_not_held"));
    assert!(law.calibration.newly_required);
    assert_ne!(law.calibration.state, CalibrationState::Held);
    assert_ne!(law.calibration.state, CalibrationState::Inherited);
    assert!(reduced.require_valid("law").is_ok());
    assert_eq!(
        reduced.classify("fit").expect("fit").calibration.state,
        CalibrationState::NotApplicable
    );
    assert_eq!(reduced.classify("fit").expect("fit").class, Revalidation::StillValid);

    let mut trust = CompositionGraph::new();
    trust
        .add_node(
            standing_node("provider", NodeKind::Claim, 6)
                .with_standing(ClaimStanding::undeclared()),
        )
        .expect("node");
    trust.add_node(standing_node("decision", NodeKind::Decision, 7)).expect("node");
    trust.add_edge("decision", "provider", DependencyKind::Data).expect("edge");
    let refused = CompositionVerification::verify(Some(&trust), &trust, &BTreeMap::new(), None)
        .expect("trust");
    let provider = refused.classify("provider").expect("provider");
    assert_eq!(provider.class, Revalidation::Withdrawn);
    assert!(provider.withdrawn_for(WithdrawalKind::ProviderTrust));
    assert_eq!(provider.calibration.state, CalibrationState::Required);
    assert_ne!(provider.calibration.state, CalibrationState::Held);
    let decision = refused.classify("decision").expect("decision");
    assert_eq!(decision.class, Revalidation::Withdrawn);
    assert!(decision.withdrawn_for(WithdrawalKind::ProviderTrust));
    assert_eq!(decision.calibration.state, CalibrationState::NotApplicable);
    assert!(refused.require_valid("decision").is_err());
}

#[test]
fn unsupported_population_withdraws_inherited_calibration() {
    let coordinate = d(4);
    let record = d(5);
    let mut support = CompositionGraph::new();
    support
        .add_node(
            standing_node("population", NodeKind::TargetPopulation, 8)
                .with_coordinate(coordinate)
                .with_unsupported(vec!["children".into()])
                .with_calibration(CalibrationDeclaration::Held { record, coordinate }),
        )
        .expect("node");
    support
        .add_node(
            standing_node("law", NodeKind::TransportedResult, 9)
                .with_coordinate(coordinate)
                .with_calibration(CalibrationDeclaration::Inherited {
                    from: "population".into(),
                    record,
                    coordinate,
                }),
        )
        .expect("node");
    support.add_edge("law", "population", DependencyKind::Calibration).expect("edge");
    support.add_edge("law", "population", DependencyKind::Support).expect("edge");
    let unsupported =
        CompositionVerification::verify(Some(&support), &support, &BTreeMap::new(), None)
            .expect("support");
    let population = unsupported.classify("population").expect("population");
    assert_eq!(population.class, Revalidation::Withdrawn);
    assert!(population.withdrawn_for(WithdrawalKind::Support));
    let law = unsupported.classify("law").expect("law");
    assert_eq!(law.class, Revalidation::Withdrawn);
    assert!(law.withdrawn_for(WithdrawalKind::Support));
    assert_eq!(law.calibration.state, CalibrationState::Lost);
    assert_eq!(law.calibration.detail, Some("upstream_calibration_not_held"));
    assert_ne!(law.calibration.state, CalibrationState::Inherited);
    assert_ne!(law.calibration.state, CalibrationState::Held);
}
