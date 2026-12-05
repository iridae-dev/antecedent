//! Fixed repair ranking.
//!
//! On the registered surrogate, the joint source experiment is the only
//! sufficient candidate. A one-operation budget leaves one candidate
//! unevaluated, and the receipt counts match that stop.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::analysis::repair::{
    DurableStudyCandidate, ExpectedEvidence, RepairClassification, RepairLimits, RepairObjective,
    StudyCostDeclaration, StudyKind, UnitRules, ZTransportRepairFamily, repair_contract,
};
use antecedent_core::{
    DistributionAvailability, Environment, EvidenceCatalog, ExecutionContext,
    InterventionAssignment, SearchLimits, SearchStop, Value, VariableCoordinate, VariableDomain,
    VariableId,
};
use antecedent_design::{ZTransportFailureSnapshot, snapshot_z_transport_failure};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_identify::{SidLimits, ZTransportQuery};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates};

const LEVEL: f64 = 0.95;

fn variable(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn variables(raw: &[u32]) -> Arc<[VariableId]> {
    raw.iter().copied().map(variable).collect::<Vec<_>>().into()
}

fn context() -> ExecutionContext {
    ExecutionContext::for_tests(101)
}

fn snapshot() -> ZTransportFailureSnapshot {
    let mut graph = Admg::with_variables(4);
    for (from, to) in [(0, 1), (1, 2), (2, 3), (0, 3)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    for (from, to) in [(0, 3), (1, 3), (1, 2)] {
        graph.insert_bidirected(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    let diagram = SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap();
    let query = ZTransportQuery {
        outcomes: variables(&[3]),
        treatments: variables(&[2]),
        controllable: variables(&[1]),
        experiment_assignment: Arc::from([InterventionAssignment {
            variable: variable(1),
            value: Value::Bool(false),
        }]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };
    let environments = ["target", "source"].map(|name| {
        Environment::try_new(
            name,
            (0..4)
                .map(|raw| VariableCoordinate {
                    variable: variable(raw),
                    domain: VariableDomain::Binary,
                    unit: None,
                })
                .collect::<Vec<_>>(),
            [],
        )
        .unwrap()
    });
    let catalog = EvidenceCatalog::try_new(environments, [], [], None).unwrap();
    snapshot_z_transport_failure(&diagram, &query, &catalog, SidLimits::default(), &context())
        .unwrap()
}

fn experiment(label: &str, population: &str, level: bool, joint: bool) -> DurableStudyCandidate {
    DurableStudyCandidate {
        label: Arc::from(label),
        kind: StudyKind::Experiment,
        population: Arc::from(population),
        interventions: variables(&[1]),
        measured: variables(&[0, 2, 3]),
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
            interventions: variables(&[1]),
            intervention_values: Arc::from([InterventionAssignment {
                variable: variable(1),
                value: Value::Bool(level),
            }]),
            conditioned_on: Arc::from([]),
            measured: variables(&[0, 2, 3]),
            distribution: if joint {
                DistributionAvailability::Joint
            } else {
                DistributionAvailability::SeparateMarginals { variables: variables(&[0, 2, 3]) }
            },
        }]),
    }
}

fn flag(held: bool) -> f64 {
    f64::from(held)
}

/// Ranking flags, then the one-operation stop counts.
fn ranking_flags() -> Vec<f64> {
    let family = ZTransportRepairFamily::try_new(snapshot(), SidLimits::default()).unwrap();
    let correct = experiment("correct", "source", false, true);
    let candidates = [
        correct.clone(),
        experiment("target-experiment", "target", false, true),
        experiment("wrong-level", "source", true, true),
        experiment("marginals", "source", false, false),
    ];
    let limits = RepairLimits {
        search: SearchLimits { operations: 100, depth: 1 },
        ..RepairLimits::default()
    };
    let report =
        repair_contract(&family, &candidates, RepairObjective::MinimizeCost, limits, &context())
            .unwrap();
    let best = report.best().unwrap();
    let sufficient = report
        .outcomes
        .iter()
        .filter(|outcome| outcome.classification == RepairClassification::VerifiedSufficient)
        .count();
    let others_insufficient = candidates[1..].iter().all(|candidate| {
        report
            .outcomes
            .iter()
            .find(|outcome| outcome.candidates == vec![candidate.semantic_id()])
            .is_some_and(|outcome| outcome.classification == RepairClassification::Insufficient)
    });
    let stopped = repair_contract(
        &family,
        &[experiment("first", "source", true, true), experiment("second", "source", false, true)],
        RepairObjective::MinimizeCost,
        RepairLimits {
            search: SearchLimits { operations: 1, depth: 1 },
            ..RepairLimits::default()
        },
        &context(),
    )
    .unwrap();
    let stop = stopped.receipt.stop.as_ref().unwrap();
    let unevaluated = stopped
        .outcomes
        .iter()
        .filter(|outcome| outcome.classification == RepairClassification::Unevaluated)
        .count();
    vec![
        flag(best.candidates == vec![correct.semantic_id()]),
        flag(best.classification == RepairClassification::VerifiedSufficient),
        flag(sufficient == 1),
        flag(others_insufficient),
        flag(stop.stop == SearchStop::Operations),
        flag(stopped.receipt.operations_consumed == 1),
        flag(stopped.receipt.unevaluated_total == 1),
        flag(stop.explored == stopped.receipt.explored),
        flag(stop.unevaluated == stopped.receipt.unevaluated),
        flag(unevaluated == 1),
    ]
}

#[allow(
    clippy::float_cmp,
    reason = "This fixture compares exact levels, retained fields, or arithmetic identities."
)]
#[doc = "antecedent-measurement-group 2029 once"]
#[doc = "antecedent-measurement-assay capability:design_based.caller_repair_ranking design.caller_repair_ranking.product.1 cov.repair_ranking.not_applicable.frequentist.none.l95.joint_experiment_ranks_first.v2_validation_not_applicable.enumeration"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_experiment_ranks_first() {
    let test = "joint_experiment_ranks_first";
    let unit = "design_based.caller_repair_ranking";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "registered_surrogate", interval: "none" },
        LEVEL,
    )
    .labelled("enumeration")
    .measures("capability", unit)
    .for_product("design.caller_repair_ranking.product.1");
    let construction = Construction {
        query: "RepairRanking".into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: String::new(),
        interval_method: "none".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let scope = ScopeFacts {
        row_count: 4,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    for returned in map_replicates(1, |_| ranking_flags()) {
        let matched = returned.len() == 10 && returned.iter().all(|flag| *flag == 1.0);
        assert!(matched, "enumeration: {returned:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("matches_the_enumerated_ranking_and_stop");
}
