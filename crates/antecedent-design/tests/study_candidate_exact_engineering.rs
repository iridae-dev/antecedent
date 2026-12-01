//! Engineering tests of the surface `study_candidate_exact.rs` covers. `study_candidate_exact.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{
    DistributionAvailability, EvidenceKind, InterventionAssignment, RegimeKind, Value, VariableId,
};
use antecedent_design::{
    DurableStudyCandidate, ExpectedEvidence, StudyCostDeclaration, StudyKind, UnitRules,
};

const A: u32 = 0;
const Y: u32 = 1;
const Z: u32 = 2;

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn vars(raw: &[u32]) -> Arc<[VariableId]> {
    raw.iter().copied().map(v).collect::<Vec<_>>().into()
}

fn level(variable: u32, value: f64) -> Arc<[InterventionAssignment]> {
    Arc::from([InterventionAssignment { variable: v(variable), value: Value::f64(value) }])
}

fn evidence(level_value: f64, measured: &[u32], joint: bool) -> ExpectedEvidence {
    ExpectedEvidence {
        population: Arc::from("T"),
        interventions: vars(&[A]),
        intervention_values: level(A, level_value),
        conditioned_on: Arc::from([]),
        measured: vars(measured),
        distribution: if joint {
            DistributionAvailability::Joint
        } else {
            DistributionAvailability::SeparateMarginals { variables: vars(measured) }
        },
    }
}

/// Candidate C of the frozen fixture: joint (Y, Z) under do(A = 1) in population
/// T with n = 100 and cost 10 USD.
fn candidate_c() -> DurableStudyCandidate {
    DurableStudyCandidate {
        label: Arc::from("trial-1"),
        kind: StudyKind::Experiment,
        population: Arc::from("T"),
        interventions: vars(&[A]),
        measured: vars(&[Y, Z]),
        joint_measurement: true,
        sample_size: 100,
        recruitment: Arc::from("randomized recruitment at three sites"),
        timing: Arc::from("12 week follow-up"),
        unit_rules: UnitRules {
            unit: Arc::from("patient"),
            cluster: Some(Arc::from("site")),
            whole_cluster_sampling: true,
        },
        cost: StudyCostDeclaration { units: 10, unit_label: Arc::from("USD"), sample_budget: 100 },
        feasible: true,
        feasibility_notes: Arc::from([Arc::from("treatment is manipulable")]),
        expected_evidence: Arc::from([evidence(1.0, &[Y, Z], true)]),
        external_provider: None,
    }
}

#[test]
fn identity_ignores_order_and_label_but_tracks_every_declared_semantic() {
    let base = candidate_c();
    let mut reordered = base.clone();
    reordered.label = Arc::from("renamed");
    reordered.measured = vars(&[Z, Y]);
    reordered.expected_evidence = Arc::from([evidence(1.0, &[Z, Y], true)]);
    assert_eq!(base.semantic_id(), reordered.semantic_id());
    let mut bigger = base.clone();
    bigger.sample_size = 101;
    let mut dearer = base.clone();
    dearer.cost.units = 11;
    let mut other_level = base.clone();
    other_level.expected_evidence = Arc::from([evidence(0.0, &[Y, Z], true)]);
    for changed in [&bigger, &dearer, &other_level] {
        assert_ne!(base.semantic_id(), changed.semantic_id());
    }
    // The proposed regime of the one expected law: experimental, proposed, tied to the id.
    let regimes = base.proposed_regimes(7).unwrap();
    assert_eq!(regimes.len(), 1);
    assert_eq!(regimes[0].kind, RegimeKind::Experimental);
    assert_eq!(regimes[0].evidence_kind, EvidenceKind::Proposed);
    assert_eq!(regimes[0].study.as_deref(), Some(&*base.semantic_id()));
}

#[test]
fn a_joint_claim_without_joint_measurement_is_refused() {
    let mut c = candidate_c();
    c.joint_measurement = false;
    let error = c.validate().unwrap_err();
    assert_eq!(error.detail, antecedent_core::reason_details::study_candidate::WRONG_CONTRACT);
}
