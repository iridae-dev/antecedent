//! Engineering tests of the surface `trial_ipw_decision_reference.rs` covers. `trial_ipw_decision_reference.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
#![allow(
    clippy::cast_possible_truncation,
    clippy::float_cmp,
    reason = "fixtures index a few dozen rows, and supplied draws and outcomes are compared exactly"
)]

use std::sync::Arc;

use antecedent::analysis::trial_ipw_predictive_decision::{
    TrialIpwPredictiveDecisionRequest, TrialIpwRows as PredictiveRows,
    compile_trial_ipw_predictive_decision,
};
use antecedent::analysis::trial_ipw_transport_decision::{
    TrialIpwRows, TrialIpwTransportDecisionRequest, compile_trial_ipw_transport_decision,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{
    ContinuousDomain, ExecutionContext, GridSpec, ResponseFunctional, ResponseQuery,
    TransportQuery, VariableId,
};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_graph::{Admg, SelectionDiagram};

const TRIAL: usize = 40;
const TARGET: usize = 40;
const DRAWS: usize = 20_000;
const SELECTION: f64 = 0.25;
const ASSIGNMENT: f64 = 0.4;

fn diagram_and_query() -> (SelectionDiagram, TransportQuery) {
    let treatment = VariableId::from_raw(0);
    let outcome = VariableId::from_raw(2);
    let mut graph = Admg::with_variables(3);
    let from = graph.dense_of_static(treatment).unwrap();
    let to = graph.dense_of_static(outcome).unwrap();
    graph.insert_directed(from, to).unwrap();
    let diagram = SelectionDiagram::try_new(graph, [VariableId::from_raw(1)]).unwrap();
    let query = TransportQuery::new(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome,
            treatment: ContinuousDomain::new(treatment, GridSpec::Values(Arc::from([0.0, 1.0]))),
        }),
        "trial",
        "target",
        [treatment],
    );
    (diagram, query)
}

fn quantity(regime: &str, functional: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "2".into(),
        variable_name: "outcome".into(),
        role: QuantityRole::Outcome,
        units: "score".into(),
        population_id: "target".into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: functional.into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn rows(outcomes: Vec<f64>, selection: f64, assignment: f64) -> TrialIpwRows {
    let n = TRIAL + TARGET;
    TrialIpwRows {
        unit_ids: (0..n).map(|i| format!("unit-{i}")).collect(),
        outcomes,
        treatment: (0..n).map(|i| i % 2 == 0).collect(),
        trial: (0..n).map(|i| i < TRIAL).collect(),
        selection_probability: vec![selection; n],
        treatment_probability: vec![assignment; n],
        draws: DRAWS,
        seed: 31,
    }
}

/// The same rows in the predictive family's own row type.
fn predictive_rows(outcomes: Vec<f64>, selection: f64, assignment: f64) -> PredictiveRows {
    let TrialIpwRows {
        unit_ids,
        outcomes,
        treatment,
        trial,
        selection_probability,
        treatment_probability,
        draws,
        seed,
    } = rows(outcomes, selection, assignment);
    PredictiveRows {
        unit_ids,
        outcomes,
        treatment,
        trial,
        selection_probability,
        treatment_probability,
        draws,
        seed,
    }
}

fn effect_decision(cost: f64) -> (DecisionContract, ScientificQuantity) {
    let coordinate = quantity("do(0=1)-do(0=0)", "average_effect");
    let decision = DecisionContract {
        actions: vec![
            DecisionAction {
                id: "treat".into(),
                kind: ActionKind::External,
                inputs: vec![coordinate.clone()],
                utility: UtilityExpr::difference(UtilityExpr::Input(0), UtilityExpr::Const(cost)),
            },
            DecisionAction {
                id: "hold".into(),
                kind: ActionKind::External,
                inputs: vec![coordinate.clone()],
                utility: UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(0.0)),
            },
        ],
        utility_units: "score".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: Vec::new(),
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::RequireInvariantBestAction,
    };
    (decision, coordinate)
}

#[test]
fn both_trial_ipw_routes_report_and_consult_their_support_unit() {
    let check = |plan_view: antecedent::planner::PlanView,
                 refused: Vec<antecedent_core::support_gate::WouldRefuse>| {
        let view = plan_view.unit_support().expect("the route is bound to its capability record");
        let unit = match plan_view.route().as_str() {
            "TrialIpwTransportDecision" => "structural.trial_ipw_transport_decision",
            _ => "structural.trial_ipw_predictive_decision",
        };
        assert_eq!(view.unit(), unit);
        assert_eq!(view.supported(), view.status().as_str() == "supported");
        assert_eq!(view.supported(), view.missing_evidence().is_empty());
        if view.supported() {
            let route = plan_view.route().as_str();
            let own_refusal = refused.iter().any(|entry| entry.detail == route);
            assert_eq!(!own_refusal, release_supports(unit), "{refused:?}");
        }
        assert!(refused.iter().all(|entry| entry.code == "not_supported"), "{refused:?}");
    };
    let outcomes: Vec<f64> = (0..TRIAL + TARGET)
        .map(|i| if i < TRIAL { f64::from((i % 4) as u32) } else { 0.0 })
        .collect();

    let (diagram, query) = diagram_and_query();
    let (decision, coordinate) = effect_decision(1.0);
    let plan = compile_trial_ipw_transport_decision(TrialIpwTransportDecisionRequest {
        diagram,
        query,
        rows: rows(outcomes.clone(), SELECTION, ASSIGNMENT),
        quantity: coordinate,
        decision,
    })
    .unwrap();
    let ctx = ExecutionContext::for_tests(31);
    plan.execute(&ctx).unwrap();
    check(plan.plan_view(), ctx.would_refuse());

    let (diagram, query) = diagram_and_query();
    let worlds = [quantity("do(0=0)", "outcome"), quantity("do(0=1)", "outcome")];
    let decision = DecisionContract {
        actions: vec![
            DecisionAction {
                id: "hold".into(),
                kind: ActionKind::Intervention,
                inputs: vec![worlds[0].clone()],
                utility: UtilityExpr::Input(0),
            },
            DecisionAction {
                id: "treat".into(),
                kind: ActionKind::Intervention,
                inputs: vec![worlds[1].clone()],
                utility: UtilityExpr::Input(0),
            },
        ],
        utility_units: "score".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: Vec::new(),
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::RequireInvariantBestAction,
    };
    let plan = compile_trial_ipw_predictive_decision(TrialIpwPredictiveDecisionRequest {
        diagram,
        query,
        rows: predictive_rows(outcomes, 0.3, 0.6),
        worlds,
        decision,
        independent_potential_outcomes_given_mass: true,
    })
    .unwrap();
    let ctx = ExecutionContext::for_tests(31);
    plan.execute(&ctx).unwrap();
    check(plan.plan_view(), ctx.would_refuse());
}

#[test]
fn a_decision_off_the_effect_coordinate_and_an_undeclared_premise_refuse() {
    let outcomes: Vec<f64> = (0..TRIAL + TARGET)
        .map(|i| if i < TRIAL { f64::from((i % 4) as u32) } else { 0.0 })
        .collect();
    let (diagram, query) = diagram_and_query();
    let (decision, mut coordinate) = effect_decision(1.0);
    // The decision reads the exact effect coordinate of the target; another regime is refused.
    coordinate.regime_id = "do(0=1)".into();
    let request = TrialIpwTransportDecisionRequest {
        diagram,
        query,
        rows: rows(outcomes.clone(), SELECTION, ASSIGNMENT),
        quantity: coordinate,
        decision,
    };
    assert!(compile_trial_ipw_transport_decision(request).is_err());
    // A single trial arm has no inverse-odds contrast: the rows are refused before any draw.
    let (diagram, query) = diagram_and_query();
    let (decision, coordinate) = effect_decision(1.0);
    let mut one_arm = rows(outcomes, SELECTION, ASSIGNMENT);
    for (treated, trial) in one_arm.treatment.iter_mut().zip(&one_arm.trial) {
        if *trial {
            *treated = true;
        }
    }
    let refused = compile_trial_ipw_transport_decision(TrialIpwTransportDecisionRequest {
        diagram,
        query,
        rows: one_arm,
        quantity: coordinate,
        decision,
    });
    assert!(refused.is_err());
}

/// Whether a release build supports the capability `unit`: no evidence missing. A development
/// build supports a unit on its admitted compile recipe and records what a release build lacks.
fn release_supports(unit: &str) -> bool {
    antecedent_io_core::unit_support::capability_status(unit)
        .is_some_and(|(_, missing)| missing.is_empty())
        && antecedent_io_core::unit_support::unit_release_refusals("capability", unit).is_empty()
}
