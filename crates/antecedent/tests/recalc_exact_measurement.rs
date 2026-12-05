//! Independent exact recalculation points.
//!
//! The static publisher's Verma means are the enumerated latent law. The
//! composite publisher's utilities are the hand front-door response minus the
//! action costs. Each record scores only its own publisher.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

#[path = "common/external_callback_fixture.rs"]
mod reference;

use std::collections::BTreeMap;

use antecedent::analysis::recalc_composite::{CompositeRequest, CompositeSession};
use antecedent::analysis::recalc_external::{CallbackPolicy, ExternalMeanProvider};
use antecedent::analysis::recalc_receipt::UtilitySpec;
use antecedent::analysis::recalc_static::{
    StaticResponseRequest, StaticResponseSession, execute_static_response_with_receipt,
};
use antecedent_contract::{ExternalProgramClaim, ProgramBinding};
use antecedent_core::recalc::Branch;
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_design::composition_boundary::{SupportPolicy, SupportedVerdict};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_eval::Verdict;
use antecedent_graph::{Admg, DenseNodeId};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn close(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() < 1e-12
}

fn score(
    unit: &'static str,
    product: &'static str,
    test: &'static str,
    rows: u64,
    tolerance: &'static str,
    check: impl Fn() -> (Vec<f64>, bool) + Sync,
) {
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "enumerated_law", interval: "none" },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", unit)
    .for_product(product);
    let construction = Construction {
        query: "RecalculationPoint".into(),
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
        row_count: rows,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let (values, passed) = check();
    assert!(passed, "{test}: {values:?}");
    tally.bind_validation(&construction, scope, "not_applicable");
    tally.record_exact_fixture(&values, passed);
    tally.assert_exact_fixture(tolerance);
}

fn oracle() -> serde_json::Value {
    serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../assurance/verification/conformance/recalculation/checked_static_design/expected.json"
    )))
    .unwrap()
}

fn verma_request() -> StaticResponseRequest {
    let mut columns: Vec<(String, Vec<f64>)> =
        (1..=4).map(|i| (format!("x{i}"), Vec::new())).collect();
    for u in 0..=1 {
        for x1 in 0..=1 {
            for x2 in 0..=1 {
                for x3 in 0..=1 {
                    for x4 in 0..=1 {
                        let probabilities = [
                            0.3,
                            0.5,
                            0.1 + 0.2 * f64::from(x1) + 0.4 * f64::from(u),
                            0.25 + 0.5 * f64::from(x2),
                            0.15 + 0.35 * f64::from(x3) + 0.3 * f64::from(u),
                        ];
                        let bits = [u, x1, x2, x3, x4];
                        let probability = probabilities
                            .iter()
                            .zip(bits)
                            .map(|(&cell, bit)| if bit == 1 { cell } else { 1.0 - cell })
                            .product::<f64>();
                        let count =
                            format!("{:.0}", probability * 16_000.0).parse::<usize>().unwrap();
                        for ((_, column), value) in columns.iter_mut().zip([x1, x2, x3, x4]) {
                            column.extend(std::iter::repeat_n(f64::from(value), count));
                        }
                    }
                }
            }
        }
    }
    let mut graph = Admg::with_variables(4);
    for (from, to) in [(0, 1), (1, 2), (2, 3)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    graph.insert_bidirected(DenseNodeId::from_raw(1), DenseNodeId::from_raw(3)).unwrap();
    StaticResponseRequest {
        columns: columns.into(),
        graph,
        treatment: VariableId::from_raw(1),
        outcome: VariableId::from_raw(3),
        support: vec![0.0, 1.0],
        actions: vec![0.0, 1.0],
        baseline: 0,
        active: 1,
        utility: UtilitySpec { benefit_per_unit: 1.0, cost: 0.0 },
    }
}

#[doc = "antecedent-measurement-group 2056 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.recalculation_static_response static_recalculation.1 cov.recalculation_point.not_applicable.frequentist.none.l95.verma_means_match_the_enumerated_law.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn verma_means_match_the_enumerated_law() {
    score(
        "propagation_chain.recalculation_static_response",
        "static_recalculation.1",
        "verma_means_match_the_enumerated_law",
        16_000,
        "within_1e-12_of_the_enumerated_law",
        || {
            let request = verma_request();
            let ctx = ExecutionContext::for_tests(11);
            let mut session = StaticResponseSession::new();
            let result =
                execute_static_response_with_receipt(&mut session, &request, &ctx).unwrap();
            let expected = oracle();
            let passed = close(result.means[0], expected["verma_do_means"][0].as_f64().unwrap())
                && close(result.means[1], expected["verma_do_means"][1].as_f64().unwrap())
                && close(result.contrast, expected["verma_contrast"].as_f64().unwrap());
            (vec![result.means[0], result.means[1], result.contrast], passed)
        },
    );
}

fn front_door_request() -> StaticResponseRequest {
    let mut columns: Vec<(String, Vec<f64>)> =
        ["t", "m", "y"].iter().map(|name| ((*name).into(), Vec::new())).collect();
    for (treatment, ones) in [20_u32, 50, 80].into_iter().enumerate() {
        for row in 0..100_u32 {
            let mediator = f64::from(u32::from(row < ones));
            columns[0].1.push(f64::from(u32::try_from(treatment).unwrap()));
            columns[1].1.push(mediator);
            columns[2].1.push(2.0 + 4.0 * mediator);
        }
    }
    let mut graph = Admg::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
    graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
    StaticResponseRequest {
        columns: columns.into(),
        graph,
        treatment: VariableId::from_raw(0),
        outcome: VariableId::from_raw(2),
        support: vec![0.0, 1.0, 2.0],
        actions: vec![0.0, 1.0, 2.0],
        baseline: 0,
        active: 1,
        utility: UtilitySpec { benefit_per_unit: 1.0, cost: 0.0 },
    }
}

fn decision_contract(binding: &ProgramBinding) -> DecisionContract {
    let costs = [0.0, 1.0, 3.0];
    let names = ["wait", "treat", "extend"];
    DecisionContract {
        actions: binding
            .expected_quantities()
            .into_iter()
            .enumerate()
            .map(|(i, quantity)| DecisionAction {
                id: names[i].into(),
                kind: ActionKind::Intervention,
                inputs: vec![quantity],
                utility: UtilityExpr::difference(
                    UtilityExpr::Input(0),
                    UtilityExpr::Const(costs[i]),
                ),
            })
            .collect(),
        utility_units: "net benefit".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::RequireInvariantBestAction,
    }
}

fn utilities_match(got: &[f64], want: &[f64]) -> bool {
    got.len() == want.len()
        && got.iter().zip(want).all(|(actual, expected)| (actual - expected).abs() < 1e-9)
}

#[doc = "antecedent-measurement-group 2057 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.recalculation_composite composite_recalculation.1 cov.recalculation_point.not_applicable.frequentist.none.l95.composite_utilities_match_the_hand_response.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn composite_utilities_match_the_hand_response() {
    score(
        "propagation_chain.recalculation_composite",
        "composite_recalculation.1",
        "composite_utilities_match_the_hand_response",
        300,
        "within_1e-9_of_the_hand_utilities",
        || {
            let ctx = ExecutionContext::for_tests(7);
            let request = front_door_request();
            let mut native = StaticResponseSession::new();
            let out = execute_static_response_with_receipt(&mut native, &request, &ctx).unwrap();
            if !out
                .means
                .iter()
                .zip([2.8, 4.0, 5.2])
                .all(|(actual, expected)| close(*actual, expected))
            {
                return (Vec::new(), false);
            }
            let result = native.result().unwrap();
            let contract = result.executed_contract().unwrap();
            let graph_id = format!("graph:{}", contract.identities.identification);
            let binding = ProgramBinding {
                contract_id: antecedent_io::external_binding_wire::native_contract_identity(
                    &graph_id,
                    result.response().unwrap().identification_status.as_str(),
                    None,
                )
                .unwrap(),
                graph_id,
                treatment_id: "t".into(),
                outcome_id: "y".into(),
                population_id: "target".into(),
                intervention_kind: "do".into(),
                horizon: 0,
                dose_grid: vec![0.0, 1.0, 2.0],
                dose_units: "dimensionless".into(),
                outcome_units: "dimensionless".into(),
                functional_id: "mean".into(),
                transform_id: "identity".into(),
            };
            let mut externals = Vec::new();
            for branch in [0, 1] {
                let mut external = reference::request(branch, CallbackPolicy::Deterministic);
                external.program = binding.clone();
                external.claim = ExternalProgramClaim::declared_by(&binding);
                external.contract.graph_id.clone_from(&binding.graph_id);
                external.contract.estimand = binding.expected_quantities();
                external.descriptor.identity.request_id = binding.identity();
                external.descriptor.identity.provider_id = format!("provider-{branch}");
                externals.push(external);
            }
            let mut first_provider = reference::Provider::new(&externals[0]);
            let mut second_provider = reference::Provider::new(&externals[1]);
            let mut composite = CompositeRequest {
                native: request,
                native_program: binding.clone(),
                externals,
                decision_contract: decision_contract(&binding),
                support_policy: SupportPolicy::require_all(),
                input_order: vec!["native".into(), "external.0".into(), "external.1".into()],
            };
            let mut session =
                CompositeSession::from_native(native, &composite.native, &ctx).unwrap();
            let mut run = |request: &CompositeRequest| {
                let mut providers: BTreeMap<Branch, &mut dyn ExternalMeanProvider> =
                    BTreeMap::new();
                providers.insert(request.externals[0].branch, &mut first_provider);
                providers.insert(request.externals[1].branch, &mut second_provider);
                session.execute(request, &mut providers, &ctx).unwrap()
            };
            let first = run(&composite);
            let first_utilities: Vec<f64> =
                first.decision.outcomes.iter().map(|outcome| outcome.expected_utility).collect();
            composite.decision_contract.actions[1].utility =
                UtilityExpr::difference(UtilityExpr::Input(0), UtilityExpr::Const(2.0));
            let second = run(&composite);
            let second_utilities: Vec<f64> =
                second.decision.outcomes.iter().map(|outcome| outcome.expected_utility).collect();
            for value in &mut composite.native.columns[2].1 {
                *value += 1.0;
            }
            let third = run(&composite);
            let third_utilities: Vec<f64> =
                third.decision.outcomes.iter().map(|outcome| outcome.expected_utility).collect();
            let passed = utilities_match(&first_utilities, &[2.8, 3.0, 2.2])
                && first.decision.verdict
                    == SupportedVerdict::Compared(Verdict::UniquelyOptimal("treat".into()))
                && utilities_match(&second_utilities, &[2.8, 2.0, 2.2])
                && second.decision.verdict
                    == SupportedVerdict::Compared(Verdict::UniquelyOptimal("wait".into()))
                && utilities_match(&third_utilities, &[3.8, 3.0, 3.2])
                && third.decision.verdict
                    == SupportedVerdict::Compared(Verdict::UniquelyOptimal("wait".into()));
            let mut values = first_utilities;
            values.extend(second_utilities);
            values.extend(third_utilities);
            (values, passed)
        },
    );
}
