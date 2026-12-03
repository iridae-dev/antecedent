//! Surrogate experiments repair a z-transport contract only as a joint law
//! at the checked population and intervention level.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::repair::{
    DurableStudyCandidate, ExpectedEvidence, RepairClassification, RepairLimits, RepairObjective,
    StudyCostDeclaration, StudyKind, UnitRules, ZTransportRepairFamily, repair_contract,
    unresolved_obligations,
};
use antecedent_core::{
    DistributionAvailability, Environment, EvidenceCatalog, ExecutionContext,
    InterventionAssignment, SearchLimits, Value, VariableCoordinate, VariableDomain, VariableId,
};
use antecedent_design::{ZTransportFailureSnapshot, snapshot_z_transport_failure};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_identify::{SidLimits, ZTransportQuery};
use std::sync::Arc;

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}
fn vars(raw: &[u32]) -> Arc<[VariableId]> {
    raw.iter().copied().map(v).collect::<Vec<_>>().into()
}
fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(101)
}

fn snapshot() -> ZTransportFailureSnapshot {
    // Registered surrogate: W→Z→X→Y, W→Y, W↔Y, Z↔Y, Z↔X.
    // An experiment on Z breaks its confounding; a joint over W,X,Y is needed
    // to recover the X response. Separate marginals cannot supply this law.
    let mut graph = Admg::with_variables(4);
    for (a, b) in [(0, 1), (1, 2), (2, 3), (0, 3)] {
        graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    for (a, b) in [(0, 3), (1, 3), (1, 2)] {
        graph.insert_bidirected(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    let diagram = SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap();
    let query = ZTransportQuery {
        outcomes: vars(&[3]),
        treatments: vars(&[2]),
        controllable: vars(&[1]),
        experiment_assignment: Arc::from([InterventionAssignment {
            variable: v(1),
            value: Value::Bool(false),
        }]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };
    // Intentionally noncanonical insertion order also exercises portable replay.
    let environments = ["target", "source"].map(|name| {
        Environment::try_new(
            name,
            (0..4)
                .map(|raw| VariableCoordinate {
                    variable: v(raw),
                    domain: VariableDomain::Binary,
                    unit: None,
                })
                .collect::<Vec<_>>(),
            [],
        )
        .unwrap()
    });
    let catalog = EvidenceCatalog::try_new(environments, [], [], None).unwrap();
    snapshot_z_transport_failure(&diagram, &query, &catalog, SidLimits::default(), &ctx()).unwrap()
}

fn experiment(label: &str, population: &str, level: bool, joint: bool) -> DurableStudyCandidate {
    DurableStudyCandidate {
        label: Arc::from(label),
        kind: StudyKind::Experiment,
        population: Arc::from(population),
        interventions: vars(&[1]),
        measured: vars(&[0, 2, 3]),
        joint_measurement: joint,
        sample_size: 200,
        recruitment: Arc::from("consecutive"),
        timing: Arc::from("baseline"),
        unit_rules: UnitRules {
            unit: Arc::from("patient"),
            cluster: None,
            whole_cluster_sampling: false,
        },
        cost: StudyCostDeclaration { units: 10, unit_label: Arc::from("USD"), sample_budget: 200 },
        feasible: true,
        feasibility_notes: Arc::from([]),
        external_provider: None,
        expected_evidence: Arc::from([ExpectedEvidence {
            population: Arc::from(population),
            interventions: vars(&[1]),
            intervention_values: Arc::from([InterventionAssignment {
                variable: v(1),
                value: Value::Bool(level),
            }]),
            conditioned_on: Arc::from([]),
            measured: vars(&[0, 2, 3]),
            distribution: if joint {
                DistributionAvailability::Joint
            } else {
                DistributionAvailability::SeparateMarginals { variables: vars(&[0, 2, 3]) }
            },
        }]),
    }
}

#[test]
fn public_obligations_drive_z_transport_repair_and_preserve_proof_leaves() {
    antecedent::evidence_unit!("capability", "design_based.caller_repair_ranking");
    let family = ZTransportRepairFamily::try_new(snapshot(), SidLimits::default()).unwrap();
    let obligations = unresolved_obligations(&family);
    assert!(!obligations.is_empty());
    assert!(obligations.iter().all(|o| o.provenance.family.as_ref() == "z_transport"
        && o.provenance.proof_step.as_deref().is_some_and(|step| step.starts_with("leaf:"))));
    let correct = experiment("correct", "source", false, true);
    let wrong_population = experiment("target-experiment", "target", false, true);
    let wrong_level = experiment("wrong-level", "source", true, true);
    let separate = experiment("marginals", "source", false, false);
    let candidates = [correct.clone(), wrong_population, wrong_level, separate];
    let report = repair_contract(
        &family,
        &candidates,
        RepairObjective::MinimizeCost,
        RepairLimits {
            search: SearchLimits { operations: 100, depth: 1 },
            ..RepairLimits::default()
        },
        &ctx(),
    )
    .unwrap();
    let sufficient = report.best().unwrap();
    assert_eq!(sufficient.candidates, vec![correct.semantic_id()]);
    assert_eq!(sufficient.classification, RepairClassification::VerifiedSufficient);
    assert!(sufficient.unmet.is_empty());
    let proof = sufficient.derivation.as_ref().unwrap();
    assert_eq!(proof.checker, "z_transport.catalog");
    assert!(proof.verified);
    for obligation in obligations {
        assert!(proof.steps.contains(&obligation.provenance.proof_step.unwrap().to_string()));
    }
    assert_eq!(
        report
            .outcomes
            .iter()
            .filter(|o| o.classification == RepairClassification::VerifiedSufficient)
            .count(),
        1
    );
    for candidate in &candidates[1..] {
        let refused =
            report.outcomes.iter().find(|o| o.candidates == vec![candidate.semantic_id()]).unwrap();
        assert_eq!(refused.classification, RepairClassification::Insufficient);
        assert!(!refused.reasons.is_empty());
        assert!(refused.derivation.is_none());
    }
}
