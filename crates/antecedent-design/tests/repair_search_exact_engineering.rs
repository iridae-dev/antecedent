//! Engineering tests of the surface `repair_search_exact.rs` covers. `repair_search_exact.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{DistributionAvailability, ExecutionContext, VariableId};
use antecedent_design::{
    BackdoorRepairFamily, DurableStudyCandidate, ExpectedEvidence, RepairConsumeLimits,
    RepairFamilyRef, RepairLimits, RepairObjective, RepairReportArtifact, StudyCostDeclaration,
    StudyKind, UnitRules, repair,
};
use antecedent_graph::{Dag, DenseNodeId};

const T: u32 = 0;
const Y: u32 = 1;
const Z1: u32 = 2;
const Z2: u32 = 3;
const W: u32 = 4;
const D: u32 = 5;

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn vars(raw: &[u32]) -> Arc<[VariableId]> {
    raw.iter().copied().map(v).collect::<Vec<_>>().into()
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn dag6() -> Dag {
    let mut graph = Dag::with_variables(6);
    for (from, to) in [(Z1, T), (Z1, Y), (Z2, T), (Z2, Y), (T, Y), (W, Z1), (T, D)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    graph
}

fn backdoor_family() -> BackdoorRepairFamily {
    BackdoorRepairFamily::try_new(dag6(), v(T), v(Y), "pop", [v(T), v(Y)], &[]).unwrap()
}

fn study(
    label: &str,
    kind: StudyKind,
    population: &str,
    interventions: &[u32],
    measured: &[u32],
    joint: bool,
    units: u64,
) -> DurableStudyCandidate {
    DurableStudyCandidate {
        label: Arc::from(label),
        kind,
        population: Arc::from(population),
        interventions: vars(interventions),
        measured: vars(measured),
        joint_measurement: joint,
        sample_size: 200,
        recruitment: Arc::from("consecutive recruitment"),
        timing: Arc::from("baseline"),
        unit_rules: UnitRules {
            unit: Arc::from("patient"),
            cluster: None,
            whole_cluster_sampling: false,
        },
        cost: StudyCostDeclaration { units, unit_label: Arc::from("USD"), sample_budget: 200 },
        feasible: true,
        feasibility_notes: Arc::from([]),
        expected_evidence: Arc::from([ExpectedEvidence {
            population: Arc::from(population),
            interventions: vars(interventions),
            intervention_values: Arc::from([]),
            conditioned_on: Arc::from([]),
            measured: vars(measured),
            distribution: if joint {
                DistributionAvailability::Joint
            } else {
                DistributionAvailability::SeparateMarginals { variables: vars(measured) }
            },
        }]),
        external_provider: None,
    }
}

fn observation(label: &str, measured: &[u32], units: u64) -> DurableStudyCandidate {
    study(label, StudyKind::Observation, "pop", &[], measured, true, units)
}

fn candidates() -> Vec<DurableStudyCandidate> {
    let mut full = observation("full", &[T, Y, Z1, Z2, W, D], 30);
    full.cost.sample_budget = 100;
    vec![
        full,
        observation("minimal", &[T, Y, Z1, Z2], 20),
        observation("cheap", &[T, Y, Z1], 5),
        observation("decoy", &[T, Y, W, D], 1),
    ]
}

fn artifact_for(objective: RepairObjective) -> (RepairReportArtifact, Vec<DurableStudyCandidate>) {
    let family = backdoor_family();
    let cands = candidates();
    let report = repair(&family, &cands, objective, RepairLimits::default(), &ctx()).unwrap();
    let artifact =
        RepairReportArtifact::build(RepairFamilyRef::Backdoor(&family), &cands, &report).unwrap();
    (artifact, cands)
}

#[test]
fn the_stored_costs_of_the_best_subsets_are_the_declared_sums() {
    let (artifact, _) = artifact_for(RepairObjective::MinimizeCost);
    let report = artifact.consume(RepairConsumeLimits::default(), &ctx()).unwrap();
    assert_eq!(report.best().unwrap().cost_units, 20);
    let (artifact, _) = artifact_for(RepairObjective::MinimizeSampleBudget);
    let report = artifact.consume(RepairConsumeLimits::default(), &ctx()).unwrap();
    assert_eq!(report.best().unwrap().sample_budget, 100);
}
