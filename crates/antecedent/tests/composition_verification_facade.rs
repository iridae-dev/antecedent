//! Facade integration of composition verification: the classification is built
//! on the stage planner, the invalidation log, claim freshness and the evidence
//! ledger, and a fresh consumer replays the exported verification.
//!
//! Hand oracles (planner dependency rules, retarget supported): replacing the
//! data snapshot recomputes the score artifact, the law and the decision and
//! leaves identification reused; changing the target population recomputes the
//! law and the decision and leaves the score artifact reused.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use antecedent::analysis::composition_verification::{
    CalibrationDeclaration, CalibrationState, CompositionGraph, CompositionVerification,
    DependencyKind, NodeKind, PriorAuthority, Revalidation, WithdrawalKind, stage_effects,
    stage_node,
};

use antecedent_core::SemanticDigest;
use antecedent_core::recalc::{
    RecalcCapabilities, RecalcPlan, RetargetSupport, Stage, StageIdentities, StageIdentity,
};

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
fn a_target_change_recomputes_the_law_and_never_inherits_its_calibration() {
    let base = BTreeMap::new();
    let mut changed = BTreeMap::new();
    changed.insert(Stage::TargetPopulation, "v2");
    let (previous_ids, requested_ids) = (identities(&base), identities(&changed));
    let previous_plan = plan(&previous_ids, &previous_ids);
    let requested = plan(&previous_ids, &requested_ids);
    assert_eq!(requested.status(Stage::ScoreArtifact).expect("status").tag(), "reused");
    assert_eq!(requested.status(Stage::Law).expect("status").tag(), "recomputed");

    // the law held a record established for the previous target population
    let previous_target =
        stage_node("target", NodeKind::TargetPopulation, &previous_plan, Stage::TargetPopulation)
            .expect("target")
            .identity;
    let held = CalibrationDeclaration::Held { record: d(90), coordinate: previous_target };
    let before = composition(&previous_plan, held.clone());
    let retained = CompositionVerification::verify(Some(&before), &before, &BTreeMap::new(), None)
        .expect("retained");
    let held_law = retained.classify("law").expect("law");
    assert_eq!(held_law.class, Revalidation::StillValid);
    assert_eq!(held_law.authority, PriorAuthority::Retained);
    assert_eq!(held_law.calibration.state, CalibrationState::Held);
    assert!(!held_law.calibration.newly_required);
    assert_eq!(
        retained.classify("decision").expect("decision").calibration.state,
        CalibrationState::NotApplicable
    );
    assert_eq!(
        retained.classify("score_fit").expect("fit").calibration.state,
        CalibrationState::NotApplicable
    );

    let after = composition(&requested, held);
    let effects = stage_effects(&requested, &BINDINGS);
    let verification =
        CompositionVerification::verify(Some(&before), &after, &effects, None).expect("verify");
    let law = verification.classify("law").expect("claim");
    assert_eq!(law.class, Revalidation::Withdrawn);
    assert_eq!(law.authority, PriorAuthority::NotRetained);
    assert_eq!(law.calibration.state, CalibrationState::Lost);
    assert_eq!(law.calibration.detail, Some("coordinate_mismatch"));
    assert!(law.calibration.from.is_none());
    assert!(law.calibration.newly_required);
    assert!(law.withdrawn_for(WithdrawalKind::Calibration));
    assert!(!law.withdrawn_for(WithdrawalKind::Support));
    assert!(!law.withdrawn_for(WithdrawalKind::ProviderTrust));
    let refusal = verification.require_valid("law").expect_err("refused");
    assert_eq!(refusal.code, "claim_revalidation_required");
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::composition_verification::RECOMPUTE_REQUIRED
    );
    // the score artifact and identification do not depend on the target
    let fit = verification.classify("score_fit").expect("c");
    assert_eq!(fit.class, Revalidation::StillValid);
    assert_eq!(fit.authority, PriorAuthority::Retained);
    assert_eq!(fit.calibration.state, CalibrationState::NotApplicable);
    // the decision rests on a law that must be recomputed; the lost record does not
    // become its calibration, and its point value is not withdrawn
    let decision = verification.classify("decision").expect("c");
    assert_eq!(decision.class, Revalidation::Recompute);
    assert_eq!(decision.calibration.state, CalibrationState::NotApplicable);
    assert!(!decision.withdrawn_for(WithdrawalKind::Calibration));
}
