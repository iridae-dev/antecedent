// SPDX-License-Identifier: MIT OR Apache-2.0

use super::facade;
use antecedent_core::{
    DistributionAvailability, EvidenceCatalog, EvidenceKind, EvidenceRegime, ExecutionContext,
    RegimeId, RegimeKind, SearchLimits, Value, VariableDomain, VariableId,
};
use antecedent_expr::{
    Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, ExactTransportData,
    InterventionAssignment, LawTolerance,
};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_identify::ClassicalTransportQuery;
use antecedent_identify::sid::scenarios::{
    ScenarioCoordinate, TransportScenario, TransportScenarioSet,
};
use facade::StudyBuilder;
use std::sync::Arc;

// ---- scenario sets (fixture of tests/transport_scenarios.rs) ---------------------------------

pub(super) const Z: u32 = 0;
pub(super) const X: u32 = 1;
pub(super) const Y: u32 = 2;
/// Source `do(x = 1)` over `(z, y)`: `P_s(z = 1) = 0.6`, `P_s(y = 1 | z) = 0.2, 0.8`.
const SOURCE: [f64; 4] = [0.32, 0.08, 0.12, 0.48];
/// Target observational `(z, x, y)` with `P*(z = 1) = 0.25`.
const TARGET: [f64; 8] = [0.3, 0.15, 0.2, 0.1, 0.05, 0.05, 0.05, 0.1];

pub(super) fn v(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

pub(super) fn scenario(name: &str, selections: &[u32]) -> TransportScenario {
    let mut graph = Admg::with_variables(3);
    for (a, b) in [(Z, X), (Z, Y), (X, Y)] {
        graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    graph.insert_bidirected(DenseNodeId::from_raw(X), DenseNodeId::from_raw(Y)).unwrap();
    let selections = selections.iter().copied().map(v).collect::<Vec<_>>();
    TransportScenario {
        name: Arc::from(name),
        diagram: SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from(selections)).unwrap(),
        weight: None,
        coordinates: [(Z, "z"), (X, "x"), (Y, "y")]
            .into_iter()
            .map(|(id, name)| ScenarioCoordinate {
                variable: v(id),
                name: Arc::from(name),
                domain: VariableDomain::Binary,
                unit: None,
            })
            .collect(),
    }
}

fn regime(id: u32, population: &str, interventions: &[u32], measured: &[u32]) -> EvidenceRegime {
    EvidenceRegime::try_new(
        RegimeId::from_raw(id),
        if interventions.is_empty() { RegimeKind::Observational } else { RegimeKind::Experimental },
        EvidenceKind::Available,
        interventions.iter().copied().map(v).collect::<Vec<_>>(),
        [],
        measured.iter().copied().map(v).collect::<Vec<_>>(),
        population,
        DistributionAvailability::Joint,
    )
    .unwrap()
}

fn axis(variable: u32) -> DiscreteAxis {
    DiscreteAxis { variable: v(variable), values: Arc::from([Value::f64(0.0), Value::f64(1.0)]) }
}

pub(super) fn laws(source: [f64; 4]) -> ExactTransportData {
    let law = |population, regime, interventions: Vec<InterventionAssignment>, axes, p: &[f64]| {
        ExactDiscreteLaw::try_new(
            population,
            RegimeId::from_raw(regime),
            interventions,
            axes,
            p.to_vec(),
            population,
            LawTolerance::default(),
        )
        .unwrap()
    };
    ExactTransportData::try_new(
        vec![
            law(
                "source",
                1,
                vec![InterventionAssignment::concrete(v(X), Value::f64(1.0))],
                vec![axis(Z), axis(Y)],
                &source,
            ),
            law("target", 0, Vec::new(), vec![axis(Z), axis(X), axis(Y)], &TARGET),
        ],
        1000,
    )
    .unwrap()
}

pub(super) fn prepare_scenarios(
    ctx: &ExecutionContext,
    scenarios: Vec<TransportScenario>,
) -> facade::PreparedTransportScenarios {
    let set = TransportScenarioSet::try_new(scenarios).unwrap();
    let catalog = EvidenceCatalog::try_new(
        [],
        vec![regime(1, "source", &[X], &[Z, Y]), regime(0, "target", &[], &[Z, X, Y])],
        [],
        None,
    )
    .unwrap();
    StudyBuilder::transport_scenarios(
        &set,
        ClassicalTransportQuery {
            outcomes: Arc::from([v(Y)]),
            treatments: Arc::from([v(X)]),
            source: Arc::from("source"),
            target: Arc::from("target"),
        },
        facade::EvidenceSearch {
            catalog,
            budget: SearchLimits { operations: 100_000, depth: 256 },
        },
        laws(SOURCE),
        Assignment::from_pairs([(v(X), Value::f64(1.0))]),
        ExactEvaluationLimits::default(),
        ctx,
    )
    .unwrap()
}
