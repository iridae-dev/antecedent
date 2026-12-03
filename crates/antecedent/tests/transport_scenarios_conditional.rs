//! Conditional ADMG transport questions inside the finite scenario envelope
//! (the bounded ADMG conditional row inside the finite scenario system).
//!
//! Every scenario is a latent-confounded selection ADMG over `x(0)`, `y(1)`,
//! `w(2)` and the question is `P*(y | do(x), w)`:
//!
//! - `chain` (`x -> y -> w`, `x <-> y`, selection on `w`): `w` cannot move, so
//!   the reduced joint `P*(y, w | do(x))` is normalized at `w`;
//! - `parent` (`x -> y <- w`, `x <-> y`, selection on `w`): rule 2 moves `w`,
//!   so the scenario's answer is the unconditional `P*(y | do(x, w))` of the
//!   classical route, with nothing left to normalize;
//! - `shifted` (`chain` with selection on `y`): the reduced joint has an s-hedge.
//!   The scenario is `not_certified` with the inspection-only candidate, unless
//!   the route's witness stage finds an exactly verified two-model witness, which
//!   alone makes it `structurally_unidentified`; it is never identified;
//! - `unconfounded` (`chain` without `x <-> y`): identified from the target law.
//!
//! Every law and every truth is enumerated from latent SCMs.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "../../antecedent-estimate/tests/common/admg_conditional_scm.rs"]
mod admg_conditional_scm;

use std::sync::Arc;

use admg_conditional_scm::{Scm, query, request};
use antecedent::{PreparedTransportScenarios, StudyBuilder};
use antecedent_core::{
    EvidenceCatalog, ExecutionContext, SearchLimits, VariableDomain, VariableId,
};
use antecedent_estimate::transport_scenarios::ScenarioSetReport;
use antecedent_expr::{Assignment, ExactEvaluationLimits, ExactTransportData};
use antecedent_identify::sid::scenarios::{
    ScenarioCoordinate, TransportScenario, TransportScenarioSet,
};
use antecedent_io::IoError;

const BUDGET: SearchLimits = SearchLimits { operations: 100_000, depth: 256 };

type Edges = Vec<(usize, usize)>;

/// `(name, directed, bidirected, selected)` of every scenario.
fn shapes() -> Vec<(&'static str, Edges, Edges, Vec<usize>)> {
    vec![
        ("chain", vec![(0, 1), (1, 2)], vec![(0, 1)], vec![2]),
        ("parent", vec![(0, 1), (2, 1)], vec![(0, 1)], vec![2]),
        ("shifted", vec![(0, 1), (1, 2)], vec![(0, 1)], vec![1]),
        ("unconfounded", vec![(0, 1), (1, 2)], vec![], vec![2]),
    ]
}

fn scm_of(name: &str, params: usize) -> Scm {
    let (_, directed, bidirected, selected) =
        shapes().into_iter().find(|(n, ..)| *n == name).unwrap();
    Scm { n: 3, directed, bidirected, selected, params, target_zero: Vec::new() }
}

fn coordinates() -> Arc<[ScenarioCoordinate]> {
    ["x", "y", "w"]
        .into_iter()
        .enumerate()
        .map(|(i, name)| ScenarioCoordinate {
            variable: VariableId::from_raw(u32::try_from(i).unwrap()),
            name: Arc::from(name),
            domain: VariableDomain::Binary,
            unit: None,
        })
        .collect()
}

fn scenarios(names: &[&str], weights: Option<&[f64]>) -> Vec<TransportScenario> {
    names
        .iter()
        .enumerate()
        .map(|(i, name)| TransportScenario {
            name: Arc::from(*name),
            diagram: scm_of(name, 0).diagram(),
            weight: weights.map(|w| w[i]),
            coordinates: coordinates(),
        })
        .collect()
}

const ALL: [&str; 4] = ["chain", "parent", "shifted", "unconfounded"];

fn try_prepare(
    set: Vec<TransportScenario>,
    catalog: EvidenceCatalog,
    data: ExactTransportData,
    at: Assignment,
    budget: SearchLimits,
) -> Result<PreparedTransportScenarios, IoError> {
    StudyBuilder::conditional_transport_scenarios(
        &TransportScenarioSet::try_new(set).unwrap(),
        query(&[1], &[0], &[2]),
        antecedent::EvidenceSearch { catalog, budget },
        data,
        at,
        ExactEvaluationLimits::default(),
        &ExecutionContext::for_tests(1),
    )
}

fn row<'a>(
    report: &'a ScenarioSetReport,
    name: &str,
) -> &'a antecedent_estimate::transport_scenarios::ScenarioResult {
    report.scenarios.iter().find(|s| &*s.name == name).unwrap()
}

#[test]
fn each_identified_scenario_matches_its_own_enumerated_truth() {
    antecedent::evidence_unit!("capability", "structural.scenario_envelope_estimate");
    // Laws enumerated from a scenario's own SCM: that scenario's point is its
    // truth, by normalization (`chain`, `unconfounded`) or by a moved w (`parent`).
    for name in ["chain", "parent", "unconfounded"] {
        for params in [0, 3] {
            let model = scm_of(name, params);
            let (catalog, data) = model.catalog_and_laws();
            for level in [0b000, 0b001, 0b100, 0b101] {
                let report = try_prepare(
                    scenarios(&ALL, None),
                    catalog.clone(),
                    data.clone(),
                    request(&[0], &[2], level),
                    BUDGET,
                )
                .unwrap()
                .estimate(&ExecutionContext::for_tests(1))
                .unwrap();
                let truth = model.truth(&[1], &[0], &[2], level).unwrap();
                let point = &row(&report, name).distribution.as_ref().unwrap().probabilities;
                for (p, t) in point.iter().zip(&truth) {
                    assert!((p - t).abs() < 1e-12, "{name} params {params} level {level}");
                }
            }
        }
    }
}
