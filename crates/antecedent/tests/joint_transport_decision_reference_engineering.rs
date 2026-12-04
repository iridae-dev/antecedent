//! Engineering tests of the surface `joint_transport_decision_reference.rs` covers. `joint_transport_decision_reference.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

use std::sync::Arc;

use antecedent::analysis::joint_transport_effect_decision::{
    JointTransportEffectDecisionRequest, compile_joint_transport_effect_decision,
};
use antecedent::analysis::joint_transport_predictive_decision::{
    JointTransportPredictiveDecisionRequest, compile_joint_transport_predictive_decision,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{
    ContinuousDomain, ExecutionContext, GridSpec, ResponseFunctional, ResponseQuery,
    TransportQuery, VariableId,
};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_eval::Verdict;
use antecedent_estimate::joint_bayesian_transport::{
    DataIdentity, GaussianPrior, JointPriors, JointTransportModel, JointTransportOptions,
    PriorProvenance, SourceData, SourceDependence, SourceSharing, TargetData, TransportGraphClass,
    VaryingBlock,
};
use antecedent_graph::{Admg, SelectionDiagram};

const ROWS: usize = 40;
const NOISE: f64 = 0.1;
const PRIOR_VARIANCE: f64 = 10.0;
const DRAWS: usize = 1024;

/// The exact posterior of `(tau, b)` for `ROWS` units, half of them treated, with outcomes
/// `base` for controls and `base + effect` for treated units, from the conjugate formulas.
#[allow(
    dead_code,
    reason = "a shape shared with joint_transport_decision_reference.rs, whose tests use the rest"
)]
struct Posterior {
    mean: [f64; 2],
    covariance: [f64; 4],
}

fn analytic_posterior(base: f64, effect: f64) -> Posterior {
    let treated = (ROWS / 2) as f64;
    let total = ROWS as f64;
    let sum_treated = treated * (base + effect);
    let sum_all = sum_treated + (total - treated) * base;
    let weight = 1.0 / NOISE;
    // Precision = prior precision + Z'Z / sigma^2 with columns [A, 1].
    let a = weight * treated + 1.0 / PRIOR_VARIANCE;
    let b = weight * treated;
    let d = weight * total + 1.0 / PRIOR_VARIANCE;
    let moment = [weight * sum_treated, weight * sum_all];
    let det = a * d - b * b;
    let covariance = [d / det, -b / det, -b / det, a / det];
    let mean = [
        covariance[0] * moment[0] + covariance[1] * moment[1],
        covariance[2] * moment[0] + covariance[3] * moment[1],
    ];
    Posterior { mean, covariance }
}

fn quantity(variable_id: &str, regime: &str, functional: &str, name: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable_id.into(),
        variable_name: name.into(),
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

fn data(base: f64, effect: f64) -> (SourceData, TargetData) {
    let source = SourceData {
        id: "trial-a".into(),
        identity: DataIdentity {
            snapshot_digest: "trial-snapshot".into(),
            datum_ids: (0..ROWS).map(|i| format!("trial-{i}")).collect(),
        },
        treatment: (0..ROWS).map(|i| i % 2 == 0).collect(),
        outcome: (0..ROWS).map(|i| base + if i % 2 == 0 { effect } else { 0.0 }).collect(),
        covariates: Vec::new(),
        noise_variance: NOISE,
    };
    let target = TargetData {
        identity: DataIdentity {
            snapshot_digest: "target-snapshot".into(),
            datum_ids: (0..ROWS).map(|i| format!("target-{i}")).collect(),
        },
        rows: ROWS,
        covariates: Vec::new(),
    };
    (source, target)
}

fn model(sharing: SourceSharing) -> JointTransportModel {
    JointTransportModel {
        graph: TransportGraphClass::FixedDag,
        features: Vec::new(),
        varying: VaryingBlock::Intercept,
        sharing,
        dependence: SourceDependence::IndependentSamples,
        priors: JointPriors {
            invariant: GaussianPrior::isotropic(1, 0.0, PRIOR_VARIANCE, PriorProvenance::Declared),
            varying: GaussianPrior::isotropic(1, 0.0, PRIOR_VARIANCE, PriorProvenance::Declared),
        },
        max_unsupported_mass: 0.0,
        conflict_z_threshold: 3.0,
    }
}

fn effect_request(base: f64, effect: f64, cost: f64) -> JointTransportEffectDecisionRequest {
    let (diagram, query) = diagram_and_query();
    let coordinate = quantity("2", "do(0=1)-do(0=0)", "average_effect", "outcome effect");
    let (source, target) = data(base, effect);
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
    JointTransportEffectDecisionRequest {
        diagram,
        query,
        model: model(SourceSharing::IndependentVaryingBlocks),
        sources: vec![source],
        target,
        options: JointTransportOptions { draws: DRAWS, seed: 91 },
        quantity: coordinate,
        decision,
    }
}

#[test]
fn the_effect_decision_is_the_decision_of_the_planted_effect_not_of_the_baseline() {
    // A baseline shift of 27 units leaves the planted effect, hence the verdict, unchanged,
    // and moves the posterior of the effect only by the prior's shrinkage, written out here.
    let low = analytic_posterior(3.0, 2.0);
    let high = analytic_posterior(30.0, 2.0);
    assert!((low.mean[0] - 2.0).abs() < 0.05 && (high.mean[0] - 2.0).abs() < 0.05);
    let ctx = ExecutionContext::for_tests(91);
    let result = compile_joint_transport_effect_decision(effect_request(30.0, 2.0, 1.0))
        .unwrap()
        .execute(&ctx)
        .unwrap();
    assert!((result.fit.target_effect_mean - high.mean[0]).abs() < 1e-9);
    assert_eq!(result.decision.decision.verdict, Verdict::UniquelyOptimal("treat".into()));
}

fn predictive_request(
    base: f64,
    effect: f64,
    rho: f64,
) -> (JointTransportPredictiveDecisionRequest, [ScientificQuantity; 2]) {
    let (diagram, query) = diagram_and_query();
    let worlds = [
        quantity("2", "do(0=0)", "outcome", "target outcome"),
        quantity("2", "do(0=1)", "outcome", "target outcome"),
    ];
    let (source, target) = data(base, effect);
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
                utility: UtilityExpr::difference(UtilityExpr::Input(0), UtilityExpr::Const(1.0)),
            },
        ],
        utility_units: "score".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: Vec::new(),
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::RequireInvariantBestAction,
    };
    let request = JointTransportPredictiveDecisionRequest {
        diagram,
        query,
        model: model(SourceSharing::SharedVaryingBlock),
        sources: vec![source],
        target,
        options: JointTransportOptions { draws: DRAWS, seed: 92 },
        target_noise_variance: NOISE,
        target_noise_correlation: rho,
        worlds: worlds.clone(),
        decision,
    };
    (request, worlds)
}

/// A route's program reports the support decision of its unit; a run records what a release
/// build would refuse only while a release build lacks evidence for that unit (a development
/// build runs the route anyway, a release build with the unit supported records nothing).
fn assert_support_is_reported_and_consulted(
    plan_view: &antecedent::planner::PlanView,
    refused: &[antecedent_core::support_gate::WouldRefuse],
) {
    let view = plan_view.unit_support().expect("the route is bound to its capability record");
    let unit = match plan_view.route().as_str() {
        "JointTransportEffectDecision" => "structural.joint_transport_effect_decision",
        _ => "structural.joint_transport_predictive_decision",
    };
    assert_eq!(view.unit(), unit);
    assert_eq!(view.supported(), view.status().as_str() == "supported");
    assert_eq!(view.supported(), view.missing_evidence().is_empty());
    // The route's own entry is recorded exactly while a release build would refuse its unit;
    // entries the run records for other units it consults (the propagation chain) are theirs.
    let route = plan_view.route().as_str();
    let own = refused.iter().filter(|entry| entry.detail == route).count();
    if view.supported() {
        assert_eq!(own == 0, release_supports(unit), "{refused:?}");
    }
    assert!(refused.iter().all(|entry| entry.code == "not_supported"), "{refused:?}");
}

#[test]
fn both_joint_transport_routes_report_and_consult_their_support_unit() {
    let ctx = ExecutionContext::for_tests(91);
    let plan = compile_joint_transport_effect_decision(effect_request(3.0, 2.0, 1.0)).unwrap();
    plan.execute(&ctx).unwrap();
    assert_support_is_reported_and_consulted(&plan.plan_view(), &ctx.would_refuse());

    let (request, _) = predictive_request(3.0, 2.0, 1.0);
    let ctx = ExecutionContext::for_tests(92);
    let plan = compile_joint_transport_predictive_decision(request).unwrap();
    plan.execute(&ctx).unwrap();
    assert_support_is_reported_and_consulted(&plan.plan_view(), &ctx.would_refuse());
}

#[test]
fn a_decision_off_the_effect_coordinate_and_an_impossible_correlation_refuse() {
    // The effect decision reads exactly the target average-effect coordinate: a quantity that
    // names another regime is not that coordinate.
    let mut request = effect_request(3.0, 2.0, 1.0);
    request.quantity.regime_id = "do(0=1)".into();
    assert!(compile_joint_transport_effect_decision(request).is_err());
    // A correlation of two disturbances lies in [-1, 1].
    let (mut request, _) = predictive_request(3.0, 2.0, 1.0);
    request.target_noise_correlation = 1.5;
    assert!(compile_joint_transport_predictive_decision(request).is_err());
    // A non-positive residual variance is no variance.
    let (mut request, _) = predictive_request(3.0, 2.0, 1.0);
    request.target_noise_variance = 0.0;
    assert!(compile_joint_transport_predictive_decision(request).is_err());
}

/// Whether a release build supports the capability `unit`: no evidence missing. A development
/// build supports a unit on its admitted compile recipe and records what a release build lacks.
/// Whether a release build runs `unit`: it lacks no evidence, and its measurement and surface
/// records are current.
fn release_supports(unit: &str) -> bool {
    antecedent_io_core::unit_support::capability_status(unit)
        .is_some_and(|(_, missing)| missing.is_empty())
        && antecedent_io_core::unit_support::unit_release_refusals("capability", unit).is_empty()
}
