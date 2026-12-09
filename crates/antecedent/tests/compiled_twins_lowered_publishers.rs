//! The compiled routes of publishers that had a direct path and the deprecated direct paths
//! they replace give the same result bit for bit.
//!
//! Each compiled route executes the kernel the direct entry calls, on the same inputs. Each
//! test asserts the compiled result equals the direct one (by value and by its full rendering,
//! which distinguishes every float bit pattern but NaN payloads), that the program runs under
//! its family's route and support unit, and one hand-derived value reached through the compiled
//! route.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(deprecated, reason = "each test compares a deprecated direct path with its route")]

use antecedent::analysis::input_decision_programs::TerminalError;
use antecedent::analysis::input_decision_programs::{
    compile_bound_transported_decision, compile_inverse_on_source, compile_transported_decision,
};
use antecedent::analysis::inverse_query::{
    Comparison, GridScope, InverseConstraint, InverseQuery, SelectionRule,
};
use antecedent::analysis::inverse_sources::{
    InverseDemand, TransportedInputPolicy, seal, seal_per_action, transported_source,
};
use antecedent::analysis::joint_law_propagation::JointLawPropagationRefusal;
use antecedent::analysis::{
    AdmissibilityRules, AdmissibleDecisionContract, BoundDecisionContract, SupportPolicy,
    TransportDeclaration, TransportedDemand, TransportedResponse, TransportedRoute,
    evaluate_transported_decision,
};
use antecedent::{CausalError, Study};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{ExecutionContext, SupportStatus};
use antecedent_design::composition_boundary::UnsupportedActionPolicy;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};

#[path = "fixtures_common/mod.rs"]
mod common;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(7)
}

/// An error that is the release build's refusal of a route whose unit has no current
/// verification pass, read from its typed form.
trait UnitGateRefusal {
    fn is_unit_gate_refusal(&self) -> bool;
}

impl<E> UnitGateRefusal for TerminalError<E> {
    fn is_unit_gate_refusal(&self) -> bool {
        matches!(
            self,
            TerminalError::Refused(CausalError::Support { id, .. }) if id.as_str() == "not_supported"
        )
    }
}

impl UnitGateRefusal for JointLawPropagationRefusal {
    fn is_unit_gate_refusal(&self) -> bool {
        self.details()
            == [antecedent_core::reason_details::joint_law_propagation::PUBLICATION_NOT_SUPPORTED]
    }
}

fn same<T: std::fmt::Debug>(compiled: &T, direct: &T) {
    assert_eq!(format!("{compiled:?}"), format!("{direct:?}"));
}

/// The compiled result, or `None` when a release build refuses the route because its unit has
/// no current verification pass (a development build runs it and records what a release build
/// would lack).
fn owed<T, E: std::fmt::Debug + UnitGateRefusal>(compiled: Result<T, E>) -> Option<T> {
    match compiled {
        Ok(value) => Some(value),
        Err(error) if !cfg!(feature = "development") => {
            assert!(error.is_unit_gate_refusal(), "{error:?}");
            None
        }
        Err(error) => panic!("the route refused in a development build: {error:?}"),
    }
}

/// The compiled and direct outcomes of a unit a release build may refuse: both answer and
/// agree, or both refuse.
fn agree<T: std::fmt::Debug, A: std::fmt::Debug, B: std::fmt::Debug>(
    compiled: Result<T, A>,
    direct: Result<T, B>,
) -> Option<T> {
    match (compiled, direct) {
        (Ok(compiled), Ok(direct)) => {
            same(&compiled, &direct);
            Some(compiled)
        }
        (Err(_), Err(_)) => None,
        (compiled, direct) => panic!("the paths disagree: {compiled:?} against {direct:?}"),
    }
}

/// The route the program runs under and the unit its support is read from.
fn routed(route: &str, unit: &str, view: &antecedent::planner::PlanView) {
    assert_eq!(view.route().as_str(), route);
    let support = view.unit_support().expect("the route is bound to a unit");
    assert_eq!(support.unit(), unit);
}

// --- a decision on a transported response ---------------------------------------------------

fn effect() -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "effect".into(),
        variable_name: "effect".into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: "clinic_b".into(),
        regime_id: "contrast:do(t=1)-do(t=0)".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn transported_point(value: f64) -> TransportedResponse {
    let declaration = TransportDeclaration {
        route: TransportedRoute::Declared,
        source_identity: "transport-1".into(),
        source_populations: vec!["trial".into()],
        target_population: "clinic_b".into(),
        transport_identities: vec!["diagram-1".into()],
        assumptions: vec!["selection acts on age only".into()],
        support: SupportStatus::Extrapolative,
        uncalibrated_standard_error: Some(0.3),
        provider_id: "transport-provider".into(),
        snapshot_id: "snapshot-1".into(),
        causal_contract_id: "contract-1".into(),
    };
    TransportedResponse::declared_point(vec![effect()], vec![value], &declaration).unwrap()
}

/// `treat` earns `4 x - 1.5`; `wait` earns `0 x`.
fn transported_contract() -> DecisionContract {
    let action = |id: &str, utility: UtilityExpr| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![effect()],
        utility,
    };
    DecisionContract {
        actions: vec![
            action(
                "treat",
                UtilityExpr::difference(
                    UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(4.0)),
                    UtilityExpr::Const(1.5),
                ),
            ),
            action("wait", UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(0.0))),
        ],
        utility_units: "utility".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "clinic_b".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

fn accepting() -> SupportPolicy {
    SupportPolicy {
        unsupported: UnsupportedActionPolicy::RequireAllActions,
        weakest_support: SupportStatus::Extrapolative,
    }
}

/// transported effect mean 2: expected utility of treat 4x2-1.5 = 6.5 by hand through the compiled
/// route
#[test]
fn compiled_transported_decision_equals_the_direct_kernel_call() {
    antecedent::evidence_unit!("capability", "propagation_chain.transported_source_decision");
    let response = transported_point(2.0);
    let direct = evaluate_transported_decision(
        &transported_contract(),
        &response,
        TransportedDemand::ExpectedUtility,
        &accepting(),
    )
    .unwrap();
    let program = compile_transported_decision(
        transported_contract(),
        response,
        TransportedDemand::ExpectedUtility,
        accepting(),
        &ctx(),
    )
    .unwrap();
    routed(
        "TransportedSourceDecision",
        "propagation_chain.transported_source_decision",
        &program.plan_view(),
    );
    let Some(compiled) = owed(program.execute(&ctx())) else { return };
    same(&compiled, &direct);
    // 4 x 2 - 1.5.
    antecedent_test_support::assert_bits_eq(compiled.decision.outcomes[0].expected_utility, 6.5);
}

#[test]
fn compiled_bound_transported_decision_equals_the_deprecated_method() {
    let (data, dag, query) = common::fixtures::confounded_scm(64, 5);
    let causal = Study::tabular(data).query(query).graph(dag).inspect().unwrap();
    let bound = BoundDecisionContract::bind(
        &causal,
        AdmissibleDecisionContract {
            contract: transported_contract(),
            rules: AdmissibilityRules::default(),
        },
    )
    .unwrap();
    let response = transported_point(2.0);
    let direct = bound
        .evaluate_transported(&response, TransportedDemand::ExpectedUtility, &accepting())
        .unwrap();
    let program = compile_bound_transported_decision(
        bound,
        response,
        TransportedDemand::ExpectedUtility,
        accepting(),
        &ctx(),
    )
    .unwrap();
    routed(
        "TransportedSourceDecision",
        "propagation_chain.transported_source_decision",
        &program.plan_view(),
    );
    let Some(compiled) = owed(program.execute(&ctx())) else { return };
    same(&compiled, &direct);
    antecedent_test_support::assert_bits_eq(
        compiled.decision().decision.outcomes[0].expected_utility,
        6.5,
    );
    // An interval is refused by the kernel, unchanged, through the route.
    let refused = compile_transported_decision(
        transported_contract(),
        transported_point(2.0),
        TransportedDemand::Interval,
        accepting(),
        &ctx(),
    )
    .unwrap()
    .execute(&ctx())
    .unwrap_err();
    assert!(refused.kernel().is_some());
}

// --- an inverse query on a supported forward source -----------------------------------------

#[test]
fn compiled_inverse_on_a_transported_source_equals_the_direct_entries() {
    let source =
        transported_source(&transported_point(2.0), TransportedInputPolicy::AcceptsTransported)
            .unwrap();
    let query = InverseQuery {
        contract: transported_contract(),
        grid_order: vec!["treat".into(), "wait".into()],
        grid_scope: GridScope::FiniteEnumeration,
        constraints: vec![InverseConstraint::TargetMean {
            target: 5.0,
            comparison: Comparison::AtLeast,
        }],
        selection: SelectionRule::FirstInGridOrder,
        tolerance: 1e-12,
        max_evaluations: None,
    };
    let demand = InverseDemand::default();
    let direct = antecedent::analysis::inverse_sources::evaluate(&query, &source, demand).unwrap();
    let program = compile_inverse_on_source(query.clone(), source.clone(), demand, &ctx()).unwrap();
    routed(
        "TransportedSourceInverse",
        "propagation_chain.transported_source_inverse",
        &program.plan_view(),
    );
    let Some(compiled) = owed(program.execute(&ctx())) else { return };
    same(&compiled, &direct);
    // `treat` reaches 4 x 2 - 1.5 = 6.5 >= 5 and is first in grid order.
    assert_eq!(compiled.result.selected.as_deref(), Some("treat"));
    same(&program.seal(&ctx()).unwrap(), &seal(query.clone(), &source, demand).unwrap());
    // One claim serves every action, so the per-action seal refuses on both paths alike.
    same(
        &format!("{:?}", program.seal_per_action(&ctx()).unwrap_err().kernel()),
        &format!("{:?}", seal_per_action(&query, &source, demand).err().as_ref()),
    );
}

// --- a finite-action inverse-outcome query ---------------------------------------------------

/// forward means 1,2.5,4 and threshold 2: feasible {high,mid}, cheapest mid by hand
#[test]
fn compiled_inverse_outcome_equals_the_direct_classification() {
    use antecedent::analysis::compile_inverse_outcome;
    use antecedent::{
        ActionSpec, ForwardEvaluation, InverseQuery as OutcomeQuery, SupportBasis, TargetDirection,
        classify_inverse_outcome,
    };
    antecedent::evidence_unit!("capability", "propagation_chain.finite_action_inverse");
    let forward = ForwardEvaluation {
        outcome: "y".into(),
        population: "target".into(),
        claim_id: Some("claim-1".into()),
        program_id: None,
        data_snapshot_id: None,
        mean_response: true,
        point_identified: true,
        dimension: 1,
        points: vec![vec![0.0], vec![1.0], vec![2.0]],
        mean: vec![1.0, 2.5, 4.0],
        support: vec![SupportStatus::Supported; 3],
        support_basis: SupportBasis::PerPoint,
        interval: None,
        assumptions: vec!["declared".into()],
    };
    let actions: Vec<ActionSpec> = [("low", 0.0, 1.0), ("mid", 1.0, 2.0), ("high", 2.0, 5.0)]
        .iter()
        .map(|&(label, dose, cost)| ActionSpec {
            label: label.into(),
            point: vec![dose],
            cost,
            constraints: vec![],
        })
        .collect();
    let query = OutcomeQuery::TargetMean { threshold: 2.0, direction: TargetDirection::AtLeast };
    let cancel = antecedent_core::CancellationToken::new();
    let direct = classify_inverse_outcome(&query, &forward, &actions, None, 1e-9, &cancel).unwrap();
    let program =
        compile_inverse_outcome(query, forward.clone(), actions.clone(), None, 1e-9, &ctx())
            .unwrap();
    routed("FiniteActionInverse", "propagation_chain.finite_action_inverse", &program.plan_view());
    let Some(compiled) = owed(program.execute(&ctx())) else { return };
    assert_eq!(compiled, direct);
    // 2.5 and 4.0 reach the threshold of 2; the cheaper of them is `mid`.
    assert_eq!(compiled.feasible, vec!["high".to_owned(), "mid".to_owned()]);
    assert_eq!(compiled.cheapest_feasible, vec!["mid".to_owned()]);
}

// --- observational scenarios -----------------------------------------------------------------

#[test]
fn compiled_observational_scenarios_equal_the_direct_inversion() {
    use antecedent::analysis::input_decision_programs::compile_observational_scenarios;
    use antecedent::analysis::inverse_sources::{
        ObservationalScenarioQuery, OutcomeEvent, ScenarioCell, ScenarioCondition,
        evaluate_observational,
    };
    use antecedent_io::distribution_artifact::{
        DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
        DistributionProvenance, DistributionTrust, DrawAlignment,
    };
    use antecedent_io::quantity_wire::DistributionMeaningWire;
    let quantity = |name: &str, role: QuantityRole| ScientificQuantity {
        variable_id: name.into(),
        variable_name: name.into(),
        role,
        units: "units".into(),
        population_id: "target".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    };
    let x = quantity("x", QuantityRole::Covariate);
    let y = quantity("y", QuantityRole::Outcome);
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::EmpiricalOutcome,
        &[x.clone(), y.clone()],
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "observed-units".into(),
            provider_id: "enumerated".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "snapshot-1".into(),
            causal_contract_id: "contract-1".into(),
        },
    )
    .unwrap();
    // (x, y) rows: (0,0) (0,1) (1,1) (1,1).
    let law = DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [4, 2],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::Exact,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    )
    .unwrap();
    let query = ObservationalScenarioQuery {
        outcome: y,
        event: OutcomeEvent::AtLeast(1.0),
        scenarios: vec![ScenarioCell {
            id: "x_is_1".into(),
            conditions: vec![ScenarioCondition { coordinate: x, lower: 1.0, upper: 1.0 }],
        }],
    };
    let direct = evaluate_observational(&query, &law).unwrap();
    let program = compile_observational_scenarios(query, law, &ctx()).unwrap();
    routed(
        "ObservationalScenarioInverse",
        "propagation_chain.observational_scenario_inverse",
        &program.plan_view(),
    );
    let Some(compiled) = owed(program.execute(&ctx())) else { return };
    same(&compiled, &direct);
    // P(x = 1 | y >= 1) = 2 / 3.
    assert!((compiled.scenarios[0].scenario_given_event - 2.0 / 3.0).abs() < 1e-12);
}

// --- a cross-world edge contrast ---------------------------------------------------------------

#[test]
fn compiled_cross_world_effect_equals_the_direct_evaluation() {
    use antecedent::cross_world::{
        CrossWorldOptions, compile_cross_world_effect, evaluate_cross_world_effect,
    };
    use antecedent_core::{CrossWorldQuery, VariableId};
    use antecedent_data::TabularData;
    use antecedent_graph::{Dag, DenseNodeId};
    let v = VariableId::from_raw;
    let mut dag = Dag::with_variables(3);
    for (a, b) in [(0, 1), (0, 2), (1, 2)] {
        dag.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    // M = 0.8 X + U_M, Y = 1.7 X + 4 M: the direct edge alone carries 1.7 per unit of X.
    let n = 200;
    let x: Vec<f64> = (0..n).map(|i| (f64::from(i) * 0.37).sin()).collect();
    let u: Vec<f64> = (0..n).map(|i| (f64::from(i) * 0.91).cos()).collect();
    let m: Vec<f64> = x.iter().zip(&u).map(|(x, u)| 0.8 * x + u).collect();
    let y: Vec<f64> = x.iter().zip(&m).map(|(x, m)| 1.7 * x + 4.0 * m).collect();
    let data = TabularData::from_f64_columns([
        ("x", x.as_slice()),
        ("m", m.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    let all = [(v(0), v(1)), (v(0), v(2)), (v(1), v(2))];
    let query =
        CrossWorldQuery::path_specific(v(0), v(2), 0.0, 1.0, &all, &[(v(0), v(2))]).unwrap();
    let direct = evaluate_cross_world_effect(
        dag.clone(),
        &data,
        &query,
        CrossWorldOptions::default(),
        &ctx(),
    );
    let program =
        compile_cross_world_effect(dag, data, query, CrossWorldOptions::default(), &ctx()).unwrap();
    routed("CrossWorldEdgeContrast", "structural.cross_world_edge_contrast", &program.plan_view());
    if let Some(compiled) = agree(program.execute(&ctx()), direct) {
        assert!((compiled.point - 1.7).abs() < 1e-9);
    }
}

// --- an exact counterfactual identification evaluation ---------------------------------------

#[test]
fn compiled_counterfactual_id_evaluation_equals_the_direct_evaluation() {
    use antecedent::counterfactual_id::{CounterfactualIdOptions, prepare_counterfactual_id};
    use antecedent_core::{CounterfactualEventQuery, RegimeId, Value, VariableId};
    use antecedent_expr::{DiscreteAxis, ExactDiscreteLaw, LawTolerance};
    use antecedent_graph::{Admg, DenseNodeId};
    let v = VariableId::from_raw;
    // Front door: X -> M -> Y with X <-> Y.
    let mut admg = Admg::with_variables(3);
    admg.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    admg.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
    admg.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
    let cards = [2_usize, 2, 2];
    let levels: Vec<Vec<f64>> = cards.iter().map(|&c| (0..c).map(|l| l as f64).collect()).collect();
    let prepared = prepare_counterfactual_id(
        admg,
        vec!["x".into(), "m".into(), "y".into()],
        levels,
        &CounterfactualEventQuery::effect_on_treated(v(0), 1.0, 0.0, v(2), 1.0).unwrap(),
        CounterfactualIdOptions::default(),
        &ctx(),
    )
    .unwrap();
    let axes: Vec<DiscreteAxis> = cards
        .iter()
        .enumerate()
        .map(|(i, &c)| DiscreteAxis {
            variable: v(u32::try_from(i).unwrap()),
            values: (0..c).map(|l| Value::f64(l as f64)).collect::<Vec<_>>().into(),
        })
        .collect();
    let law = ExactDiscreteLaw::try_new(
        "target",
        RegimeId::from_raw(0),
        [],
        axes,
        vec![0.10, 0.05, 0.15, 0.10, 0.08, 0.12, 0.20, 0.20],
        "fixed",
        LawTolerance::default(),
    )
    .unwrap();
    let direct = prepared.evaluate(&law, &ctx());
    let program = prepared.compile_evaluation(law, &ctx()).unwrap();
    routed(
        "CounterfactualIdEvaluation",
        "structural.counterfactual_id_evaluation",
        &program.plan_view(),
    );
    if let Some(compiled) = agree(program.execute(&ctx()), direct) {
        assert!(compiled.probability.is_finite());
    }
}

// --- typed mechanisms carried under a selection diagram --------------------------------------

#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
#[test]
fn compiled_typed_mechanism_routes_equal_the_direct_entries() {
    use std::collections::BTreeMap;

    use antecedent::analysis::typed_transported_mechanism::{
        MeanSpec, MechanismSpec, ParameterDependence, ResponseFamily, TypedTransportRequest,
        compile_typed_mechanism_fit, compile_typed_mechanism_refit,
        compile_typed_mechanism_transport, fit_typed_mechanism, refit_typed_mechanism_in_target,
        transport_typed_mechanisms,
    };
    use antecedent_model::compose::{
        ContrastArm, MeanContrast, MechanismContext, MechanismOrigin, MechanismProvenance,
        SelectionDiagramDeclaration,
    };
    let context = |population: &str| MechanismContext {
        population: population.into(),
        regime: "observational".into(),
    };
    let provenance = |population: &str| MechanismProvenance {
        origin: MechanismOrigin::Fitted,
        artifact_id: format!("fit:{population}:x"),
        evidence_id: format!("evidence:{population}"),
    };
    let spec = MechanismSpec {
        variable: "x".into(),
        parents: vec![],
        mean: MeanSpec::Polynomial { degree: 1, interactions: false },
        family: ResponseFamily::Gaussian,
    };
    let columns: BTreeMap<String, Vec<f64>> =
        BTreeMap::from([("x".into(), vec![-1.0, 0.0, 1.0, 2.0])]);

    // The fit: the sample mean of the four rows is 0.5.
    let direct =
        fit_typed_mechanism(&spec, &columns, context("source"), provenance("source"), None, &ctx());
    let program = compile_typed_mechanism_fit(
        spec.clone(),
        columns.clone(),
        context("source"),
        provenance("source"),
        None,
        &ctx(),
    )
    .unwrap();
    routed("TypedMechanismFit", "structural.typed_mechanism_fit", &program.plan_view());
    if let Some(fit) = agree(program.execute(&ctx()), direct) {
        assert!((fit.parameters()[0] - 0.5).abs() < 1e-12);
    }

    // The refit on target rows shifted by three.
    let source = antecedent_model::typed_mechanism_transport::fit_mechanism(
        &spec,
        &columns,
        context("source"),
        provenance("source"),
        None,
    )
    .unwrap();
    let shifted: BTreeMap<String, Vec<f64>> =
        BTreeMap::from([("x".into(), vec![2.0, 3.0, 4.0, 5.0])]);
    let direct = refit_typed_mechanism_in_target(
        &source,
        &shifted,
        context("target"),
        provenance("target"),
        &ctx(),
    );
    let program = compile_typed_mechanism_refit(
        source.clone(),
        shifted,
        context("target"),
        provenance("target"),
        &ctx(),
    )
    .unwrap();
    routed("TypedMechanismRefit", "structural.typed_mechanism_refit", &program.plan_view());
    if let Some(fit) = agree(program.execute(&ctx()), direct) {
        assert!((fit.parameters()[0] - 3.5).abs() < 1e-12);
    }

    // The transport, and the point, uncertainty and interval of its mean.
    let request = TypedTransportRequest {
        target: context("target"),
        diagram: SelectionDiagramDeclaration {
            source_population: "source".into(),
            target_population: "target".into(),
            selection_nodes: vec![],
        },
        source_mechanisms: vec![source],
        target_mechanisms: vec![],
        invariances: vec![],
        dependence: ParameterDependence::Unknown,
        invariance_level: 0.01,
    };
    let direct = transport_typed_mechanisms(&request, &ctx());
    let program = compile_typed_mechanism_transport(request, &ctx()).unwrap();
    routed("TypedMechanismTransport", "structural.typed_mechanism_transport", &program.plan_view());
    let Some(composition) = agree(program.execute(&ctx()), direct) else {
        return;
    };
    let contrast = MeanContrast {
        outcome: "x".into(),
        arms: vec![ContrastArm { weight: 1.0, interventions: vec![] }],
    };
    let point = composition.compile_contrast(contrast.clone(), 64, &ctx()).unwrap();
    routed("TypedTransportContrast", "structural.typed_transport_contrast", &point.plan_view());
    if let Some(point) =
        agree(point.point(&ctx()), composition.mean_contrast(&contrast, 64, &ctx()))
    {
        assert!((point.value - 0.5).abs() < 1e-12);
    }
    let uncertainty =
        composition.compile_contrast_uncertainty(contrast.clone(), 64, &ctx()).unwrap();
    routed(
        "TypedTransportUncertainty",
        "structural.typed_transport_uncertainty",
        &uncertainty.plan_view(),
    );
    if let Some(uncertainty) = agree(
        uncertainty.uncertainty(&ctx()),
        composition.mean_contrast_uncertainty(&contrast, 64, &ctx()),
    ) {
        assert!((uncertainty.variance - 5.0 / 12.0).abs() < 1e-8);
    }
    let interval = composition.compile_interval(contrast.clone(), 64, 0.95, &ctx()).unwrap();
    routed("TypedTransportInterval", "structural.typed_transport_interval", &interval.plan_view());
    if let Some(interval) =
        agree(interval.interval(&ctx()), composition.interval(&contrast, 64, &ctx(), 0.95))
    {
        assert!((interval.point - 0.5).abs() < 1e-12);
    }
    // A program compiled for the point refuses to read an interval.
    assert!(point.interval(&ctx()).is_err());
}

// --- a joint-law propagation -------------------------------------------------------------------

/// The joint-law entries compile their propagation; there is no direct path left to compare,
/// so the compiled linear-moment route reproduces the hand value.
#[test]
fn a_joint_law_propagation_runs_through_its_compiled_family() {
    use antecedent::analysis::joint_law_propagation::{
        LinearDependence, MomentInput, propagate_linear_moments,
    };
    use antecedent_contract::{InputRole, PropagationOperation};
    let input = |id: &str, mean: f64| MomentInput {
        id: id.into(),
        evidence_id: "snap-enum".into(),
        role: InputRole::Estimate,
        mean,
    };
    let claim = propagate_linear_moments(
        PropagationOperation::Contrast,
        &[input("x", 0.5), input("y", 1.2)],
        &[1.0, -1.0],
        &[0.25, -0.2, -0.2, 0.96],
        &LinearDependence::Covariance { id: "joint-enumeration".into() },
        &ctx(),
    );
    // Var(X - Y) = 0.25 + 0.96 + 0.4.
    if let Some(claim) = owed(claim) {
        assert!((claim.value("variance").unwrap() - 1.61).abs() < 1e-12);
        assert!((claim.value("mean").unwrap() + 0.7).abs() < 1e-12);
    }
}
