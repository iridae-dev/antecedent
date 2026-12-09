//! Two source-fixed publishers.
//!
//! Four treated rows with three events are the plugin frequency `3/4`.
//! Source cells `(0.15, 0.25, 0.30, 0.30)` give `P(y=1) = 0.55` directly and
//! `0.9 * 0.625 + 0.1 * 0.5` after standardizing to the target margin of `z`.
//! With `treat = y - 0.29` and `hold = 0.5 y` the envelopes are
//! `[0.26, 0.3225]` and `[0.275, 0.30625]`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use antecedent::analysis::decision_claims::{
    OutcomeBinding, ScenarioClaimBinding, evaluate_scenario_decision_in,
};
use antecedent::{
    AdmissibilityRules, AdmissibleDecisionContract, AtomSupport, BoundDecisionContract,
    DenseNodeId, PreparedTransportScenarios, Study, StudyBuilder,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{
    DependenceGroup, DistributionAvailability, Environment, EvidenceCatalog, EvidenceKind,
    EvidenceRegime, ExecutionContext, RegimeBinding, RegimeId, RegimeKind, SamplingDesign,
    SearchLimits, TargetSampling, Value, VariableCoordinate, VariableDomain, VariableId,
};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_estimate::transport_scenarios::ScenarioSetReport;
use antecedent_estimate::{
    EmpiricalTableEstimator, EmpiricalTableOptions, RegimeSample, StatisticalTransportInput,
};
use antecedent_expr::{
    Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, ExactTransportData,
    InterventionAssignment, LawTolerance,
};
use antecedent_graph::{Admg, SelectionDiagram};
use antecedent_identify::sid::scenarios::{
    ScenarioCoordinate, TransportScenario, TransportScenarioSet,
};
use antecedent_identify::{ClassicalTransportQuery, SidLimits, identify_classical_transport};
use common::fixtures::confounded_scm;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const Z: u32 = 0;
const X: u32 = 1;
const Y: u32 = 2;
const DIRECT: f64 = 0.55;
const STANDARDIZED: f64 = 0.9 * 0.625 + 0.1 * 0.5;
const COST: f64 = 0.29;
const BUDGET: SearchLimits = SearchLimits { operations: 100_000, depth: 256 };

fn score(unit: &str, test: &'static str, product_name: &'static str, query: &str, values: &[f64]) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product_name);
    tally.bind_validation(
        &Construction {
            query: query.into(),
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
        },
        ScopeFacts {
            row_count: values.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values.to_vec(), true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

fn v(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

fn binary_env(identity: &str) -> Environment {
    Environment::try_new(
        identity,
        [0, 1]
            .into_iter()
            .map(|i| VariableCoordinate {
                variable: v(i),
                domain: VariableDomain::Binary,
                unit: None,
            })
            .collect::<Vec<_>>(),
        [v(1)],
    )
    .unwrap()
}

fn observational_xy()
-> (SelectionDiagram, antecedent_identify::BoundTransportFunctional, Assignment) {
    let mut graph = Admg::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let diagram = SelectionDiagram::try_new(graph, [v(1)]).unwrap();
    let query = ClassicalTransportQuery {
        outcomes: Arc::from([v(1)]),
        treatments: Arc::from([v(0)]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };
    let ctx = ExecutionContext::for_tests(1);
    let antecedent_identify::ClassicalTransportResult::Identified(proof) =
        identify_classical_transport(&diagram, &query, SidLimits::default(), &ctx).unwrap()
    else {
        panic!("identified");
    };
    let catalog = EvidenceCatalog::try_new(
        [binary_env("target")],
        [EvidenceRegime::try_new(
            RegimeId::from_raw(0),
            RegimeKind::Observational,
            EvidenceKind::Available,
            [],
            [],
            [v(0), v(1)],
            "target",
            DistributionAvailability::Joint,
        )
        .unwrap()],
        [RegimeBinding {
            dataset_identity: None,
            regime: RegimeId::from_raw(0),
            snapshot_identity: Arc::from("obs"),
            schema_names: Arc::from([]),
            sampling: SamplingDesign::Independent,
            weights: None,
            dependence: DependenceGroup::IndependentStudies,
        }],
        Some(TargetSampling::RepresentativeSample),
    )
    .unwrap();
    (
        diagram,
        proof.bind_catalog(&catalog).unwrap(),
        Assignment::from_pairs([(v(0), Value::Int64(1))]),
    )
}

#[doc = "antecedent-measurement-group 2131 once"]
#[doc = "antecedent-measurement-assay capability:structural.statistical_plugin transport.statistical_plugin.point.1 cov.plugin.not_applicable.frequentist.none.l95.plugin_matches_the_group_proportion.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn plugin_matches_the_group_proportion() {
    let (diagram, functional, request) = observational_xy();
    let table = RegimeSample {
        population: Arc::from("target"),
        regime: RegimeId::from_raw(0),
        snapshot_identity: Arc::from("obs"),
        interventions: Arc::from([]),
        columns: BTreeMap::from([
            (v(0), vec![Some(0.0); 4].into_iter().chain(vec![Some(1.0); 4]).collect()),
            (v(1), [0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0].into_iter().map(Some).collect()),
        ]),
    };
    let ctx = ExecutionContext::for_tests(7);
    let reported = StudyBuilder::statistical_transport(
        diagram,
        functional,
        StatisticalTransportInput { supplied: vec![], samples: vec![table] },
        request,
        ExactEvaluationLimits::default(),
        EmpiricalTableOptions {
            estimator: EmpiricalTableEstimator::Plugin,
            bootstrap_replicates: 0,
            ..EmpiricalTableOptions::default()
        },
        &ctx,
    )
    .unwrap()
    .estimate_retained(&ctx)
    .unwrap()
    .distribution()
    .mean(v(1))
    .unwrap();
    assert!((reported - 0.75).abs() < 1e-12, "{reported}");
    score(
        "structural.statistical_plugin",
        "plugin_matches_the_group_proportion",
        "transport.statistical_plugin.point.1",
        "Plugin",
        &[reported],
    );
}

fn scenario(name: &str, selections: &[u32]) -> TransportScenario {
    let coordinates: Arc<[ScenarioCoordinate]> = [(Z, "z"), (X, "x"), (Y, "y")]
        .into_iter()
        .map(|(id, label)| ScenarioCoordinate {
            variable: v(id),
            name: Arc::from(label),
            domain: VariableDomain::Binary,
            unit: None,
        })
        .collect();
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
        coordinates,
    }
}

fn transport_query() -> ClassicalTransportQuery {
    ClassicalTransportQuery {
        outcomes: Arc::from([v(Y)]),
        treatments: Arc::from([v(X)]),
        source: Arc::from("source"),
        target: Arc::from("target"),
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

fn catalog() -> EvidenceCatalog {
    EvidenceCatalog::try_new(
        [],
        vec![regime(1, "source", &[X], &[Z, Y]), regime(0, "target", &[], &[Z, X, Y])],
        [],
        None,
    )
    .unwrap()
}

fn axis(variable: u32) -> DiscreteAxis {
    DiscreteAxis { variable: v(variable), values: Arc::from([Value::f64(0.0), Value::f64(1.0)]) }
}

fn laws() -> ExactTransportData {
    let source = ExactDiscreteLaw::try_new(
        "source",
        RegimeId::from_raw(1),
        [InterventionAssignment::concrete(v(X), Value::f64(1.0))],
        [axis(Z), axis(Y)],
        [0.15, 0.25, 0.30, 0.30],
        "trial",
        LawTolerance::default(),
    )
    .unwrap();
    let target = ExactDiscreteLaw::try_new(
        "target",
        RegimeId::from_raw(0),
        [],
        [axis(Z), axis(X), axis(Y)],
        [0.30, 0.20, 0.20, 0.20, 0.02, 0.02, 0.03, 0.03],
        "target",
        LawTolerance::default(),
    )
    .unwrap();
    ExactTransportData::try_new(vec![source, target], 1000).unwrap()
}

fn two_report() -> ScenarioSetReport {
    let set = TransportScenarioSet::try_new(vec![
        scenario("a_direct", &[]),
        scenario("b_standardize", &[Z]),
    ])
    .unwrap();
    let ctx = ExecutionContext::for_tests(1);
    let prepared: PreparedTransportScenarios = StudyBuilder::transport_scenarios(
        &set,
        transport_query(),
        antecedent::EvidenceSearch { catalog: catalog(), budget: BUDGET },
        laws(),
        Assignment::from_pairs([(v(X), Value::f64(1.0))]),
        ExactEvaluationLimits::default(),
        &ctx,
    )
    .unwrap();
    let report = prepared.estimate(&ctx).unwrap();
    assert!(report.scenarios.iter().all(|s| s.status == "identified"));
    report
}

fn y_quantity() -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "y".into(),
        variable_name: "y".into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: "target".into(),
        regime_id: "do(x=1)".into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn boxed(expr: UtilityExpr) -> Box<UtilityExpr> {
    Box::new(expr)
}

fn decision() -> AdmissibleDecisionContract {
    let treat = DecisionAction {
        id: "treat".into(),
        kind: ActionKind::Intervention,
        inputs: vec![y_quantity()],
        utility: UtilityExpr::Sub(boxed(UtilityExpr::Input(0)), boxed(UtilityExpr::Const(COST))),
    };
    let hold = DecisionAction {
        id: "hold".into(),
        kind: ActionKind::Regime,
        inputs: vec![y_quantity()],
        utility: UtilityExpr::Mul(boxed(UtilityExpr::Const(0.5)), boxed(UtilityExpr::Input(0))),
    };
    AdmissibleDecisionContract {
        contract: DecisionContract {
            actions: vec![treat, hold],
            utility_units: "units".into(),
            criterion: DecisionCriterion::PosteriorExpectedUtility,
            constraints: vec![],
            target_population: "target".into(),
            horizon: 0,
            structural_policy: StructuralPolicy::RequireInvariantBestAction,
        },
        rules: AdmissibilityRules::default(),
    }
}

fn bound_contract() -> BoundDecisionContract {
    let (data, dag, query) = confounded_scm(64, 5);
    let causal = Study::tabular(data).query(query).graph(dag).inspect().unwrap();
    BoundDecisionContract::bind(&causal, decision()).unwrap()
}

#[doc = "antecedent-measurement-group 2132 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_scenario_claims scenario_claims_adapters.1 cov.scenario_claims.not_applicable.frequentist.none.l95.scenario_ranges_match_the_hand_utilities.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn scenario_ranges_match_the_hand_utilities() {
    let bound = bound_contract();
    let binding = ScenarioClaimBinding::new(
        vec![OutcomeBinding { outcome: v(Y), quantity: y_quantity() }],
        "scenario-study",
        "transport.exact_supplied_laws",
        bound.causal_identification(),
        "premises-1",
        "data-1",
    )
    .with_default_support(AtomSupport::supported());
    let decided = evaluate_scenario_decision_in(
        bound.decision(),
        bound.causal_identification(),
        &two_report(),
        &binding,
        StructuralPolicy::RequireInvariantBestAction,
        None,
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .unwrap();
    let range = |id: &str| {
        decided.decision.structural.actions.iter().find(|a| a.id == id).unwrap().range.unwrap()
    };
    let (treat_lo, treat_hi) = range("treat");
    let (hold_lo, hold_hi) = range("hold");
    let got = vec![treat_lo, treat_hi, hold_lo, hold_hi];
    let want = [DIRECT - COST, STANDARDIZED - COST, 0.5 * DIRECT, 0.5 * STANDARDIZED];
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-9), "{got:?} vs {want:?}");
    score(
        "propagation_chain.decision_scenario_claims",
        "scenario_ranges_match_the_hand_utilities",
        "scenario_claims_adapters.1",
        "ScenarioClaims",
        &got,
    );
}
