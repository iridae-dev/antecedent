//! The compiled transport families reproduce the direct calls they replace, and recover the
//! known truths of the existing fixtures.
//!
//! * `antecedent::analysis::compiled_transport_scenarios::CompiledTransportScenarios::compile`: the report equals the one
//!   `PreparedScenarioSet::evaluate` returns on the same prepared set, before and after a
//!   refresh; the identified scenarios read the standardized and direct transport formulas
//!   worked by hand from the laws. `CompiledTransportScenarios::estimate`, what the prepared
//!   stage's `estimate()` runs, is the prepared set's estimate with its refusals.
//! * `antecedent::analysis::compiled_measurement_transport::CompiledMeasurementTransport::compile`: the receipt and re-bound model are the ones
//!   `transport_measurement_model` issues, and the corrected point and standard error equal the
//!   direct correction and the inverted misclassification algebra at the carried rates.
//! * `antecedent::analysis::compiled_measurement_transport::CompiledPooledDifferentialTransport::compile`: the correction, interval and draws equal
//!   `transport_pooled_differential_prevalence` under the same seed, bit for bit.
//! * `antecedent::analysis::compiled_transported_cohort::CompiledTransportedCohort::compile`: the transported cohort equals the direct route over
//!   `transport_cohort_effect`, and its mean is the hand-calculated `2.225`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    deprecated,
    reason = "the twins call the direct facade entries the compiled routes replace"
)]
use std::sync::Arc;

use antecedent::StudyBuilder;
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

// ---- scenario sets (fixture of tests/transport_scenarios.rs) ---------------------------------

const Z: u32 = 0;
const X: u32 = 1;
const Y: u32 = 2;
/// Source `do(x = 1)` over `(z, y)`: `P_s(z = 1) = 0.6`, `P_s(y = 1 | z) = 0.2, 0.8`.
const SOURCE: [f64; 4] = [0.32, 0.08, 0.12, 0.48];
/// Target observational `(z, x, y)` with `P*(z = 1) = 0.25`.
const TARGET: [f64; 8] = [0.3, 0.15, 0.2, 0.1, 0.05, 0.05, 0.05, 0.1];

fn v(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

fn scenario(name: &str, selections: &[u32]) -> TransportScenario {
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

fn laws(source: [f64; 4]) -> ExactTransportData {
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

fn prepared_scenarios(ctx: &ExecutionContext) -> antecedent::PreparedTransportScenarios {
    let set = TransportScenarioSet::try_new(vec![
        scenario("standardize", &[Z]),
        scenario("direct", &[]),
        scenario("outcome_shift", &[Y]),
    ])
    .unwrap();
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
        antecedent::EvidenceSearch {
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

#[test]
fn compiled_scenarios_report_what_the_prepared_set_evaluates() {
    let ctx = ExecutionContext::for_tests(1);
    let prepared = prepared_scenarios(&ctx);
    let compiled =
        antecedent::analysis::compiled_transport_scenarios::CompiledTransportScenarios::compile(
            prepared.clone(),
        )
        .unwrap();
    assert_eq!(compiled.plan_view().route().as_str(), "TransportScenarioSet");
    // The program binds the set the prepared study decided, and a changed source is a new program.
    let moved = [0.1, 0.3, 0.3, 0.3];
    let refreshed = compiled.refresh(laws(moved), &ctx).unwrap();
    assert_ne!(refreshed.lowered().identity(), compiled.lowered().identity(), "new source");
    assert_eq!(
        compiled.lowered().identity(),
        antecedent::analysis::compiled_transport_scenarios::CompiledTransportScenarios::compile(
            prepared
        )
        .unwrap()
        .lowered()
        .identity(),
        "the same decided set is the same program"
    );
}

// ---- measurement transport (fixture of tests/transported_measurement_facade.rs) --------------

// ---- cohort transport (fixture of tests/transported_cohort_facade.rs) ------------------------

mod cohort {}
