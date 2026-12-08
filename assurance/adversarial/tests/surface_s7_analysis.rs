//! Analysis entries refuse malformed or contradictory inputs with their typed refusal and accept
//! the valid control that differs in that one value.
//!
//! Each case states its rule from the documentation or the `# Errors` section of the entry it
//! exercises (a composition lists each input once, a recovery query names six distinct roles, a
//! posterior share needs a positive shape, a compact export answers only inside its declared
//! support, a cross-world contrast is a point claim, an evaluation law has the prepared
//! variables, an event replay keeps its program identity, a cancelled context stops before any
//! work, a noise-free child has an infinite arrow strength, a graph test needs levels in (0, 1),
//! a graph-imputation declaration has a positive prior scale, a nonlinear horizon composition
//! has no interval, a discrepancy test needs an alpha below one, a sensitivity parameter is at
//! least one, and a retired interval construction is refused). Expected numbers are written out
//! from closed forms in the comments.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    deprecated,
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    reason = "direct entries are the surfaces under test; equality of exact constants is the property"
)]

use std::collections::BTreeMap;
use std::sync::Arc;

use antecedent::analysis::choice_ranking::{self, ChoiceEvsiError, StudyCandidate};
use antecedent::analysis::compact_export::{
    self, CompactExport, ExportInput, ExportQuery, ExportSpec, InputSupport, TermSpec,
};
use antecedent::analysis::discretized_composition::{
    DiscretizationMethod, DiscretizationPlan, DiscretizationRefusal,
};
use antecedent::analysis::events::{
    Arrival, EventBelief, EventError, EventForecastRequest, EventHistory, EventHypothesis,
    EventObservation, EventSource, EventWindow, HawkesParameters, MarkPrototype, MarkedArrival,
    MarkedFitSpec, MarkedHistory, PreparedEventForecast, PreparedEventUpdate, PreparedMarkedFit,
};
use antecedent::analysis::graph_falsification::CompiledGraphFalsification;
use antecedent::analysis::graph_imputation::{
    CompiledGraphImputation, GraphImputationError, GraphImputationPoint, GraphImputationSpec,
    GraphImputationSupport,
};
use antecedent::analysis::planning::{
    self, PlannedDesign, PlanningAssumptions, PlanningCriterion, PlanningGoal, PlanningPlan,
    PlanningRequest,
};
use antecedent::analysis::recovery_chain::{self, RecoveryChain};
use antecedent::analysis::{
    horizon_composition, joint_law_propagation, mechanism_discrepancy, msm_sensitivity, repair,
};
use antecedent::counterfactual_id::{
    CounterfactualIdOptions, PreparedCounterfactualId, prepare_counterfactual_id,
};
use antecedent::cross_world::{self, CrossWorldOptions};
use antecedent::gcm::{self, GraphFalsificationConfig, NestedOutcomeMechanism};
use antecedent::{
    CausalError, DependenceInput, IntervalEstimand, MechanismCompositionRequest, MechanismInput,
    MechanismSource, PreparedMechanismComposition, RefuteSuite, Study, StudyBuilder,
};
use antecedent_attribution::AttributionError;
use antecedent_contract::{
    InputAlignment, InputRole, MechanismDeclaration, MechanismOriginKind, PropagationDependence,
    PropagationInput, PropagationOperation, PropagationRequest, QuantityRole, RequestedReading,
    ScientificQuantity,
};
use antecedent_core::{
    AssumptionSet, AverageEffectQuery, CausalQuery, CausalResponse, ContinuousDomain,
    CounterfactualEventQuery, CrossWorldQuery, DiagnosticScope, ExecutionContext, GridSpec,
    HorizonIdentification, IdentificationStatus, Intervention, RegimeId, ResponseFunctional,
    ResponseIdentification, ResponseUncertainty, ResponseValue, SupportDiagnostic, SupportRegion,
    SupportReport, SupportStatus, TargetPopulation, Value, VariableId,
};
use antecedent_data::{ImputationSpec, TabularData};
use antecedent_estimate::temporal_dependent_interval::{
    DependentIntervalConfig, IntervalMethod, SequenceHistory, UnitHistories,
};
use antecedent_estimate::temporal_initial_state::{
    InitialStateLaw, InitialStatePopulation, InitialStateSpec,
};
use antecedent_estimate::{
    ChainPatternLaw, JOINT_HORIZON_DISPERSION, JOINT_HORIZON_INFLUENCE, JOINT_HORIZON_LAYOUT,
    JOINT_HORIZON_REPLICATES,
};
use antecedent_expr::{CausalExprArena, DiscreteAxis, ExactDiscreteLaw, LawTolerance};
use antecedent_graph::{Admg, Dag, DenseNodeId, NodeRef};
use antecedent_identify::{
    ChainPartial, ChainRecoveryDecision, ChainRecoveryDetail, ChainRecoveryQuery, DerivationTrace,
    IdentificationPerformanceRecord, IdentificationResult,
};
use antecedent_io::IoError;
use antecedent_io::joint_law_propagation_artifact::{PropagationRequestWire, float_bits};
use antecedent_io::quantity_wire::ScientificQuantityWire;
use antecedent_model::{CompiledCausalModel, CompiledMechanismStore, MechanismSlot};
use antecedent_validate::msm_sensitivity::{MsmOutcomeLaw, MsmStratum};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(7)
}

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!((actual - expected).abs() <= tolerance, "{actual} vs {expected}");
}

// -- composed uncertainty propagation ----------------------------------------------------

/// A contrast of two summary-only inputs under a declared covariance; `second` is the id of
/// the second input.
fn contrast_request(second: &str) -> PropagationRequest {
    let input = |id: &str| PropagationInput {
        id: id.into(),
        evidence_id: "snap-enum".into(),
        role: InputRole::Estimate,
        alignment: InputAlignment::MomentsOnly,
    };
    PropagationRequest {
        operation: PropagationOperation::Contrast,
        inputs: vec![input("x"), input(second)],
        dependence: PropagationDependence::Covariance { id: "enumeration".into() },
        reading: RequestedReading::Point,
    }
}

/// A composition lists each input once. The contrast `X - Y` of means `0.5` and `1.2` with
/// covariance `[[0.25, -0.2], [-0.2, 0.96]]` has mean `0.5 - 1.2 = -0.7` and variance
/// `0.25 + 0.96 + 2 (1)(-1)(-0.2) = 1.61`; naming the one input twice is refused as an invalid
/// request before any number is formed.
#[test]
fn s7_propagate_refuses_a_duplicated_input_identity() {
    let wire = PropagationRequestWire::LinearCombination {
        coefficients: float_bits(&[1.0, -1.0]),
        means: float_bits(&[0.5, 1.2]),
        covariance: float_bits(&[0.25, -0.2, -0.2, 0.96]),
    };
    let claim = joint_law_propagation::propagate(&contrast_request("y"), wire.clone(), &ctx())
        .expect("the control composes");
    close(claim.value("mean").expect("mean"), -0.7, 1e-12);
    close(claim.value("variance").expect("variance"), 1.61, 1e-12);

    let refusal = joint_law_propagation::propagate(&contrast_request("x"), wire, &ctx())
        .err()
        .expect("one input named twice");
    assert_eq!(refusal.code(), "invalid_argument");
    assert_eq!(
        refusal.details(),
        vec![antecedent_core::reason_details::joint_law_propagation::INVALID_REQUEST]
    );
}

// -- ordered-response chain recovery -----------------------------------------------------

/// The m-graph over `X1 = 0, X2 = 1, R1 = 2, R2 = 3, X*1 = 4, X*2 = 5` with the response chain
/// `R1 -> R2`; `dependent` adds `X1 -> R2` and `extra` appends further edges.
fn chain_graph(dependent: bool, extra: &[(u32, u32)]) -> Admg {
    let mut graph = Admg::empty();
    let mut dense = BTreeMap::new();
    for raw in 0..6_u32 {
        let id = graph.add_node(NodeRef::Static(v(raw))).unwrap();
        dense.insert(raw, id);
    }
    let mut edges = vec![(0, 1), (0, 4), (2, 4), (1, 5), (3, 5), (2, 3)];
    if dependent {
        edges.push((0, 3));
    }
    edges.extend_from_slice(extra);
    for (a, b) in edges {
        graph.insert_directed(dense[&a], dense[&b]).unwrap();
    }
    graph
}

fn chain_query(second_variable: u32) -> ChainRecoveryQuery {
    ChainRecoveryQuery {
        first: ChainPartial { variable: v(0), response: v(2), proxy: v(4) },
        second: ChainPartial { variable: v(second_variable), response: v(3), proxy: v(5) },
    }
}

fn chain_names() -> Vec<String> {
    ["x1", "x2", "r1", "r2", "p1", "p2"].map(str::to_owned).to_vec()
}

/// A query names six distinct roles. The independent chain graph is recovered with its head
/// response on the first axis and a tail that does not read the head variable; declaring
/// `X1` in both partials is refused as an invalid query.
#[test]
fn s7_decide_chain_recovery_refuses_a_variable_declared_in_two_roles() {
    let decision =
        recovery_chain::decide_chain_recovery(&chain_graph(false, &[]), &chain_query(1), &ctx())
            .expect("the control decides");
    let ChainRecoveryDecision::Recovered(plan) = decision else {
        panic!("the independent chain is recovered");
    };
    assert_eq!(plan.head, 0);
    assert!(!plan.tail_depends_on_head_variable);

    let error =
        recovery_chain::decide_chain_recovery(&chain_graph(false, &[]), &chain_query(0), &ctx())
            .err()
            .expect("a variable in two roles");
    assert_eq!(error.detail, ChainRecoveryDetail::InvalidQuery);
}

/// The complete-case cells of the observed law are the recovery formula's numerators. With the
/// tail independent of the head variable, `p(x1, x2) = both(x1, x2) / sum(both)`: cells
/// `(0.2, 0.1, 0.1, 0.1)` over their total `0.5` give `(0.4, 0.2, 0.2, 0.2)`. A law with no mass
/// in a complete-case cell is refused as a positivity failure.
#[test]
fn s7_evaluate_chain_recovery_refuses_a_cell_without_mass() {
    let ChainRecoveryDecision::Recovered(plan) =
        recovery_chain::decide_chain_recovery(&chain_graph(false, &[]), &chain_query(1), &ctx())
            .unwrap()
    else {
        panic!("the independent chain is recovered");
    };
    let observed =
        ChainPatternLaw::new([[0.2, 0.1], [0.1, 0.1]], [0.1, 0.1], [0.05, 0.05], 0.2).unwrap();
    let law = recovery_chain::evaluate_chain_recovery(&plan, &observed).expect("the control");
    for (cell, expected) in law.cells().iter().flatten().zip([0.4, 0.2, 0.2, 0.2]) {
        close(*cell, expected, 1e-12);
    }

    let empty =
        ChainPatternLaw::new([[0.0, 0.1], [0.1, 0.1]], [0.1, 0.1], [0.05, 0.05], 0.4).unwrap();
    let error = recovery_chain::evaluate_chain_recovery(&plan, &empty).err().expect("no mass");
    assert_eq!(error.detail, ChainRecoveryDetail::Positivity);
}

/// A self-censoring edge `X2 -> R2` is not recoverable for every model Markov to the m-graph,
/// so a decided nonrecoverable chain refuses to recover a law; the recoverable chain recovers
/// the same observed law as the formula above.
#[test]
fn s7_recovery_chain_refuses_to_recover_a_nonrecoverable_decision() {
    let observed =
        ChainPatternLaw::new([[0.2, 0.1], [0.1, 0.1]], [0.1, 0.1], [0.05, 0.05], 0.2).unwrap();
    let recoverable: RecoveryChain =
        RecoveryChain::decide(&chain_graph(false, &[]), &chain_query(1), &chain_names(), &ctx())
            .expect("the control decides");
    let recovered = recoverable.recover(observed).expect("the control recovers");
    close(recovered.recovered().expect("law").cells()[0][0], 0.4, 1e-12);

    let censored: RecoveryChain = RecoveryChain::decide(
        &chain_graph(true, &[(1, 3)]),
        &chain_query(1),
        &chain_names(),
        &ctx(),
    )
    .expect("the nonrecoverable chain still decides with a verified witness");
    let error = censored.recover(observed).err().expect("a nonrecoverable decision");
    assert_eq!(error.detail, ChainRecoveryDetail::NonrecoverableWitness);
}

// -- choice study ranking ----------------------------------------------------------------

fn candidate(label: &str, observations: u32, cost: f64) -> StudyCandidate {
    StudyCandidate { label: label.into(), observations, cost }
}

/// The posterior shares of a ranking need at least two finite positive shapes. Shapes `(2, 3)`
/// rank both candidates; a zero shape is refused as an invalid ranking request on every entry.
#[test]
fn s7_rank_studies_refuses_a_zero_posterior_shape() {
    let candidates = [candidate("a", 4, 0.01), candidate("b", 6, 0.02)];
    let values = [1.0, 0.5];
    let ranked = choice_ranking::rank_studies(&[2.0, 3.0], &values, &candidates, 3)
        .expect("the control ranks");
    assert_eq!(ranked.len(), 2);
    let ranked_with_context =
        choice_ranking::rank_studies_with_context(&[2.0, 3.0], &values, &candidates, 3, &ctx())
            .expect("the control ranks under a context");
    assert_eq!(ranked_with_context.len(), 2);

    let error = choice_ranking::rank_studies(&[2.0, 0.0], &values, &candidates, 3)
        .err()
        .expect("a zero shape");
    assert!(matches!(
        &error,
        ChoiceEvsiError::Invalid(message)
            if message == "at least two finite positive posterior shapes are required"
    ));
    let error =
        choice_ranking::rank_studies_with_context(&[2.0, 0.0], &values, &candidates, 3, &ctx())
            .err()
            .expect("a zero shape");
    assert!(matches!(error, ChoiceEvsiError::Invalid(_)));
}

// -- compact export ----------------------------------------------------------------------

fn export_quantity(id: &str, role: &str, units: &str) -> ScientificQuantityWire {
    ScientificQuantityWire {
        version: 1,
        variable_id: id.into(),
        variable_name: id.into(),
        role: role.into(),
        units: units.into(),
        population_id: "target".into(),
        regime_id: "observed".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

/// `y = 1 + 2 x - 0.5 x^2` on the declared support `[0, 10]`. At `x = 2` the basis is
/// `(1, 2, 4)`, so the point is `1 + 4 - 2 = 3` and the model-based variance is
/// `phi' V phi = 0.0704 = 0.0064 * 11`; a query at `x = 11` is outside the support and refused
/// with its own detail.
#[test]
fn s7_evaluate_export_refuses_a_query_outside_the_declared_support() {
    let export = CompactExport::build(ExportSpec {
        response: export_quantity("y", "outcome", "mmHg"),
        inputs: vec![ExportInput {
            quantity: export_quantity("x", "treatment", "mg"),
            support: InputSupport::Range { lo: 0.0, hi: 10.0 },
        }],
        terms: vec![
            TermSpec::Intercept,
            TermSpec::Linear { quantity: "x".into() },
            TermSpec::Power { quantity: "x".into(), degree: 2 },
        ],
        coefficients: vec![1.0, 2.0, -0.5],
        covariance: vec![0.04, 0.0, -0.002, 0.0, 0.01, 0.0, -0.002, 0.0, 0.0004],
        mask: vec![],
    })
    .expect("the control export builds");
    let context = ctx();
    let inside = compact_export::evaluate_export(
        &export,
        &ExportQuery::new().with_number("x", 2.0),
        Some(&context),
    )
    .expect("inside the support");
    close(inside.point, 3.0, 1e-12);
    close(inside.model_based_se, 0.08 * 11_f64.sqrt(), 1e-12);

    let outside = ExportQuery::new().with_number("x", 11.0);
    let error = compact_export::evaluate_export(&export, &outside, Some(&context))
        .err()
        .expect("outside the support");
    assert!(matches!(
        &error,
        CausalError::Compile { message }
            if message.contains(antecedent_core::reason_details::compact_export::OUT_OF_SUPPORT)
    ));
    let typed = compact_export::evaluate_export_with_refusal(&export, &outside, Some(&context))
        .err()
        .expect("outside the support");
    assert_eq!(typed.detail, antecedent_core::reason_details::compact_export::OUT_OF_SUPPORT);
    assert_eq!(typed.subject, "x");
    let control = compact_export::evaluate_export_with_refusal(
        &export,
        &ExportQuery::new().with_number("x", 10.0),
        None,
    )
    .expect("the closed support bound is inside");
    close(control.point, -29.0, 1e-12);
}

// -- counterfactual identification -------------------------------------------------------

fn id_graph() -> Admg {
    let mut graph = Admg::with_variables(3);
    for (a, b) in [(0, 1), (1, 2)] {
        graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
    graph
}

fn uniform_law(cards: &[usize]) -> ExactDiscreteLaw {
    let axes: Vec<DiscreteAxis> = cards
        .iter()
        .enumerate()
        .map(|(i, &c)| DiscreteAxis {
            variable: v(u32::try_from(i).unwrap()),
            values: (0..c).map(|l| Value::f64(l as f64)).collect::<Vec<_>>().into(),
        })
        .collect();
    let cells: usize = cards.iter().product();
    ExactDiscreteLaw::try_new(
        "target",
        RegimeId::from_raw(0),
        [],
        axes,
        vec![1.0 / cells as f64; cells],
        "snapshot",
        LawTolerance::default(),
    )
    .unwrap()
}

/// A prepared derivation evaluates on a law of its own variables. On the uniform law over
/// `2 x 3 x 2` levels every variable is independent and uniform, so `P(X = x') = 1/2` and the
/// counterfactual `P(Y_x = 1 | x') = 1/2`; a law over two of the three variables is refused.
#[test]
fn s7_counterfactual_id_evaluate_refuses_a_law_over_other_variables() {
    let cards = [2, 3, 2];
    let levels: Vec<Vec<f64>> = cards.iter().map(|&c| (0..c).map(|l| l as f64).collect()).collect();
    let prepared: PreparedCounterfactualId = prepare_counterfactual_id(
        id_graph(),
        ["x", "m", "y"].map(str::to_owned).to_vec(),
        levels,
        &CounterfactualEventQuery::effect_on_treated(v(0), 1.0, 0.0, v(2), 1.0).unwrap(),
        CounterfactualIdOptions::default(),
        &ctx(),
    )
    .expect("the frontdoor query prepares");
    let effect = prepared.evaluate(&uniform_law(&cards), &ctx()).expect("the control evaluates");
    close(effect.conditioning_probability, 0.5, 1e-12);
    close(effect.probability, 0.5, 1e-12);
    let total: f64 = effect.outcome_distribution.iter().map(|(_, p)| p).sum();
    close(total, 1.0, 1e-12);

    let error = prepared.evaluate(&uniform_law(&[2, 3]), &ctx()).err().expect("two axes of three");
    assert!(
        matches!(&error, CausalError::Compile { message } if message.contains("the law has 2 axes"))
    );
}

// -- cross-world edge contrast -----------------------------------------------------------

/// `M = 0.8 X + 0.1 cos(0.91 i)` and `Y = 1.7 X + 4 M + 0.1 sin(1.7 i + 0.3)`.
fn mediation_table() -> TabularData {
    let n = 200;
    let x: Vec<f64> = (0..n).map(|i| (f64::from(i) * 0.37).sin()).collect();
    let m: Vec<f64> =
        (0..n).map(|i| 0.8 * x[i as usize] + 0.1 * (f64::from(i) * 0.91).cos()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 1.7 * x[i as usize] + 4.0 * m[i as usize] + 0.1 * (f64::from(i) * 1.7 + 0.3).sin())
        .collect();
    TabularData::from_f64_columns([("x", x.as_slice()), ("m", m.as_slice()), ("y", y.as_slice())])
        .unwrap()
}

fn mediation_dag() -> Dag {
    let mut graph = Dag::with_variables(3);
    for (a, b) in [(0, 1), (0, 2), (1, 2)] {
        graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    graph
}

/// The edge contrast is a point claim. With every edge of `X -> M -> Y`, `X -> Y` carried the
/// contrast `do(X = 3)` against `do(X = 0)` is the total effect `(1.7 + 4 * 0.8) * 3 = 14.7`;
/// asking for an interval is refused as an estimator-inference mismatch.
#[test]
fn s7_evaluate_cross_world_effect_refuses_a_requested_interval() {
    let edges = [(0_u32, 1_u32), (0, 2), (1, 2)].map(|(a, b)| (v(a), v(b)));
    let query = CrossWorldQuery::path_specific(v(0), v(2), 0.0, 3.0, &edges, &edges).unwrap();
    let data = mediation_table();
    let point = cross_world::evaluate_cross_world_effect(
        mediation_dag(),
        &data,
        &query,
        CrossWorldOptions::default(),
        &ctx(),
    )
    .expect("the control evaluates");
    close(point.point, 14.7, 0.3);

    let interval = CrossWorldOptions {
        mechanism: NestedOutcomeMechanism::LinearGaussian,
        interval_requested: true,
    };
    let error =
        cross_world::evaluate_cross_world_effect(mediation_dag(), &data, &query, interval, &ctx())
            .err()
            .expect("an interval is not a point claim");
    assert!(matches!(
        &error,
        CausalError::Unsupported { message }
            if message.contains("estimator_inference_mismatch")
                && message.contains("cross_world.interval_requested")
    ));
}

// -- discretized composition -------------------------------------------------------------

fn fitted_quantity(variable: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: match variable {
            "X" => QuantityRole::Treatment,
            "M" => QuantityRole::Mediator,
            "Y" => QuantityRole::Outcome,
            _ => QuantityRole::Covariate,
        },
        units: "u".into(),
        population_id: "pop".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn linear_mechanism(
    variable: &str,
    intercept: f64,
    sigma: f64,
    parents: &[(&str, f64)],
) -> MechanismInput {
    let names: Vec<&str> = parents.iter().map(|(p, _)| *p).collect();
    let slot = MechanismSlot::LinearGaussian {
        intercept,
        coeffs: Arc::from(parents.iter().map(|(_, c)| *c).collect::<Vec<f64>>()),
        sigma,
    };
    MechanismInput {
        declaration: MechanismDeclaration {
            output: fitted_quantity(variable),
            parents: names.iter().map(|p| fitted_quantity(p)).collect(),
            conditioning_variable_ids: names.iter().map(|p| (*p).to_owned()).collect(),
            origin: MechanismOriginKind::Fitted,
            artifact_id: format!("fit:{variable}"),
            evidence_id: format!("data:{variable}"),
            latent_causes: Vec::new(),
        },
        source: MechanismSource::from_fitted_slot(&slot, &names).unwrap(),
        output_support: antecedent_model::compose::Domain::Real,
        parent_domains: names
            .iter()
            .map(|p| ((*p).to_owned(), antecedent_model::compose::Domain::Real))
            .collect(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

fn chain_composition() -> MechanismCompositionRequest {
    let mechanisms = vec![
        linear_mechanism("X", 1.0, 2.0, &[]),
        linear_mechanism("M", 0.5, 1.0, &[("X", 2.0)]),
        linear_mechanism("Y", -1.0, 0.5, &[("X", 0.5), ("M", 3.0)]),
    ];
    let mut edges = Vec::new();
    for m in &mechanisms {
        for p in &m.declaration.parents {
            edges.push((p.variable_id.clone(), m.declaration.output.variable_id.clone()));
        }
    }
    MechanismCompositionRequest {
        target_population_id: "pop".into(),
        target_regime_id: "observational".into(),
        mechanisms,
        edges,
        admissions: Vec::new(),
        dependence: DependenceInput::Unknown,
        admit_declared_mechanisms: false,
    }
}

/// A level count is never defaulted. A plan of four equal-probability levels per variable
/// discretizes the chain (four values for `X`); the same plan without the level count of `M`
/// is refused as undeclared levels.
#[test]
fn s7_discretize_refuses_a_plan_without_a_level_count() {
    let prepared: PreparedMechanismComposition =
        StudyBuilder::mechanism_composition(chain_composition(), &ctx()).unwrap();
    let plan = DiscretizationPlan::uniform(
        DiscretizationMethod::EqualProbabilityQuantile,
        prepared.variables(),
        4,
    );
    let bridged = prepared.discretize(&plan, &ctx()).expect("the control discretizes");
    assert_eq!(bridged.bridge().level_values("X").unwrap().len(), 4);

    let mut partial = plan.clone();
    partial.levels.remove("M");
    let refusal: DiscretizationRefusal =
        prepared.discretize(&partial, &ctx()).err().expect("a missing level count");
    assert_eq!(refusal.detail(), antecedent_model::discretized_scm::DETAIL_LEVELS_UNDECLARED);
}

// -- event processes ---------------------------------------------------------------------

fn event_history(end: f64, events: Vec<Arrival>) -> EventHistory {
    EventHistory {
        catalog: vec!["mention".into()],
        time_unit: "hour".into(),
        origin: "origin".into(),
        source: "news".into(),
        empty_origin: 0.0,
        window: EventWindow { start: 0.0, end },
        left: vec![],
        events,
        gaps: vec![],
    }
}

fn poisson(baseline: f64) -> HawkesParameters {
    HawkesParameters { baseline: vec![baseline], branching: vec![0.0], decay: vec![1.0] }
}

fn fixture_forecast(seed: u64) -> EventForecastRequest {
    EventForecastRequest {
        history: event_history(1.0, vec![]),
        forecast: EventWindow { start: 1.0, end: 3.0 },
        paths: 2,
        source: EventSource::Fixture { paths: vec![vec![], vec![]] },
        max_events: 128,
        seed,
    }
}

fn cancelled() -> ExecutionContext {
    let context = ExecutionContext::for_tests(1);
    context.cancellation.cancel();
    context
}

fn is_cancelled(error: &EventError) -> bool {
    matches!(error, EventError::Compiler(CausalError::Cancelled { stage: "event process" }))
}

/// A replay is accepted only under the compiled program identity it was prepared with. The
/// forecast prepared with seed 51 replays under its own identity (two retained paths) and
/// refuses the identity of the forecast prepared with seed 52; a cancelled context stops the
/// execution before any path is drawn.
#[test]
fn s7_event_forecast_refuses_a_changed_program_identity() {
    let forecast: PreparedEventForecast =
        Study::prepare_event_forecast(fixture_forecast(51), None, &ctx()).unwrap();
    let other: PreparedEventForecast =
        Study::prepare_event_forecast(fixture_forecast(52), None, &ctx()).unwrap();
    let law = forecast.replay(forecast.program_identity(), &ctx()).expect("the control replays");
    assert_eq!(law.paths().len(), 2);

    let error = forecast.replay(other.program_identity(), &ctx()).err().expect("changed identity");
    assert!(
        matches!(&error, EventError::Invalid(message) if message.starts_with("replay program"))
    );
    let error = forecast.execute(&cancelled()).err().expect("cancelled");
    assert!(is_cancelled(&error));
}

/// Two Poisson hypotheses of rates 1 and 2 with equal weight see two arrivals in one hour.
/// The posterior odds of the second are the Bayes factor `2^2 e^{-2} / e^{-1} = 4 / e`, so its
/// weight is `(4/e) / (1 + 4/e)`; a cancelled context stops both execution routes.
#[test]
fn s7_event_update_refuses_a_cancelled_context() {
    let belief = EventBelief {
        history: event_history(1.0, vec![]),
        hypotheses: vec![
            EventHypothesis { weight: 0.5, parameters: poisson(1.0) },
            EventHypothesis { weight: 0.5, parameters: poisson(2.0) },
        ],
    };
    let observation = EventObservation {
        window: EventWindow { start: 1.0, end: 2.0 },
        source: "news".into(),
        events: vec![Arrival { time: 1.25, kind: 0 }, Arrival { time: 1.75, kind: 0 }],
    };
    let forecast = EventWindow { start: 2.0, end: 3.0 };
    let update: PreparedEventUpdate =
        Study::prepare_event_update(belief, observation, forecast, 16, 64, 43, &ctx()).unwrap();
    let (law, updated) = update.execute_with_belief(&ctx()).expect("the control updates");
    assert_eq!(law.paths().len(), 16);
    let odds = 4.0 / std::f64::consts::E;
    close(updated.hypotheses[1].weight, odds / (1.0 + odds), 1e-13);

    let error = update.execute_with_belief(&cancelled()).err().expect("cancelled");
    assert!(is_cancelled(&error));
    let error = update.execute(&cancelled()).err().expect("cancelled");
    assert!(is_cancelled(&error));
}

fn marked_history() -> MarkedHistory {
    let first = (0..5).map(|i| f64::from(i) + 0.5);
    let second = (0..15).map(|j| 5.0 + (f64::from(j) + 0.5) / 3.0);
    MarkedHistory {
        time_unit: "hour".into(),
        origin: "origin".into(),
        source: "log".into(),
        empty_origin: 0.0,
        window: EventWindow { start: 0.0, end: 10.0 },
        left: Vec::new(),
        events: first.chain(second).map(|time| MarkedArrival { time, prototype: 0 }).collect(),
        prototypes: vec![MarkPrototype { source: vec![1.0], target: vec![1.0], mass: 1.0 }],
    }
}

/// A marked fit needs a reproduction cap in (0, 1). Cap `0.9` prepares and fits the stepped
/// history; cap `1.0` is refused as an invalid fit scope, and a cancelled context stops the
/// prepared fit before the optimizer.
#[test]
fn s7_marked_fit_refuses_an_invalid_scope_and_a_cancelled_context() {
    let spec =
        |cap: f64| MarkedFitSpec { decay: vec![0.5], reproduction_cap: cap, iterations: 2000 };
    let fit: PreparedMarkedFit =
        Study::prepare_marked_fit(marked_history(), spec(0.9), &ctx()).expect("the control");
    assert!(fit.execute(&ctx()).is_ok(), "the stepped history fits");
    let error = fit.execute(&cancelled()).err().expect("cancelled");
    assert!(is_cancelled(&error));

    let error =
        Study::prepare_marked_fit(marked_history(), spec(1.0), &ctx()).err().expect("a cap of one");
    assert!(
        matches!(&error, EventError::Invalid(message) if message == "invalid marked fit scope")
    );
}

// -- evidence obligations ----------------------------------------------------------------

/// A successful identification owes no repair. The confounded `T -> Y` with two unobserved
/// common causes and a failed identification owes exactly one back-door obligation; the same
/// call on an identified result is refused as not a failure.
#[test]
fn s7_identification_failure_obligations_refuse_an_identified_result() {
    let mut dag = Dag::with_variables(6);
    for (a, b) in [(0, 1), (2, 0), (2, 1), (3, 0), (3, 1), (4, 2), (0, 5)] {
        dag.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    let graph = Admg::from_dag(&dag).unwrap();
    let observed = vec![v(0), v(1)];
    let query = || CausalQuery::average_effect(AverageEffectQuery::binary_ate(v(0), v(1)));
    let failed = IdentificationResult::not_identified(
        query(),
        DerivationTrace::default(),
        AssumptionSet::new(),
        IdentificationPerformanceRecord::default(),
    );
    let obligations =
        repair::identification_failure_obligations(&failed, &graph, &observed, "pop", None)
            .expect("the control owes obligations");
    let backdoor: Vec<_> =
        obligations.iter().filter(|o| o.provenance.family.as_ref() == "backdoor").collect();
    assert_eq!(backdoor.len(), 1);

    let identified = IdentificationResult::identified(
        query(),
        Vec::new(),
        CausalExprArena::new(),
        DerivationTrace::default(),
        AssumptionSet::new(),
        IdentificationPerformanceRecord::default(),
    );
    let error =
        repair::identification_failure_obligations(&identified, &graph, &observed, "pop", None)
            .err()
            .expect("nothing to repair");
    assert_eq!(error.detail, antecedent_core::reason_details::identification_repair::NOT_A_FAILURE);
    assert_eq!(error.code, "invalid_argument");
}

// -- experiment planning -----------------------------------------------------------------

fn cluster_plan(icc: f64) -> PlanningRequest {
    PlanningRequest::new(
        PlannedDesign::Cluster { mean_cluster_size: 12.0, icc, cluster_size_cv: 0.0 },
        PlanningAssumptions::continuous(1.0).with_effect(0.3),
        PlanningCriterion::Power { target: 0.8 },
        PlanningGoal::Evaluate { units: 40 },
    )
}

/// An intraclass correlation lies in `[0, 1)`. `0.05` plans; `2.0` is refused at compile with
/// the design's own message, and a compiled plan stops under a cancelled context.
#[test]
fn s7_plan_experiment_refuses_an_intraclass_correlation_above_one() {
    planning::plan_experiment(&cluster_plan(0.05), &ctx()).expect("the control plans");
    let error =
        planning::plan_experiment(&cluster_plan(2.0), &ctx()).err().expect("an impossible design");
    assert!(
        matches!(&error, CausalError::Compile { message } if message.contains("ICC in [0, 1)"))
    );

    let plan: PlanningPlan = planning::compile_planning(&cluster_plan(0.05), &ctx()).unwrap();
    assert!(plan.execute(&ctx()).is_ok());
    let error = plan.execute(&cancelled()).err().expect("cancelled");
    assert!(matches!(error, CausalError::Cancelled { stage: "planning" }));
}

// -- arrow strength ----------------------------------------------------------------------

fn two_node_model(child_sigma: f64) -> CompiledCausalModel {
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let slot = |coeffs: &[f64], sigma: f64| MechanismSlot::LinearGaussian {
        intercept: 0.0,
        coeffs: Arc::from(coeffs),
        sigma,
    };
    CompiledCausalModel::compile(graph).unwrap().with_mechanisms(CompiledMechanismStore {
        slots: Arc::from(vec![slot(&[], 1.0), slot(&[2.0], child_sigma)]),
    })
}

/// `A ~ N(0, 1)` and `B = 2 A + N(0, 0.25)`: the edge contributes `4 * 1` to a child with noise
/// variance `0.25`, so its cut-edge divergence is `0.5 ln(1 + 4 / 0.25) = 0.5 ln 17`; a child
/// with no noise variance of its own has an infinite divergence and is refused.
#[test]
fn s7_arrow_strengths_refuse_a_child_without_noise_variance() {
    let strengths = gcm::arrow_strengths(&two_node_model(0.5)).expect("the control");
    assert_eq!(strengths.len(), 1);
    close(strengths[0].strength, 0.5 * 17_f64.ln(), 1e-12);
    close(strengths[0].variance_contribution, 4.0, 1e-12);
    close(strengths[0].coefficient, 2.0, 0.0);

    let error = gcm::arrow_strengths(&two_node_model(0.0)).err().expect("a noise-free child");
    assert!(matches!(
        error,
        AttributionError::InvalidInput {
            message: "arrow strength is infinite when the child has no noise variance beyond \
                      its parents"
        }
    ));
}

// -- graph falsification -----------------------------------------------------------------

fn chain_table() -> TabularData {
    let rows = 200_usize;
    let a: Vec<f64> =
        (0..rows).map(|i| (i % 19) as f64 * 0.2 - 1.8 + 0.3 * (i as f64 * 1.7).sin()).collect();
    let b: Vec<f64> = (0..rows).map(|i| 0.9 * a[i] + 0.6 * (i as f64 * 0.37).sin()).collect();
    let c: Vec<f64> = (0..rows).map(|i| -0.7 * b[i] + 0.6 * (i as f64 * 0.91).cos()).collect();
    let d: Vec<f64> = (0..rows).map(|i| 1.2 * c[i] + 0.6 * (i as f64 * 0.53).sin()).collect();
    TabularData::from_f64_columns([
        ("a", a.as_slice()),
        ("b", b.as_slice()),
        ("c", c.as_slice()),
        ("d", d.as_slice()),
    ])
    .unwrap()
}

fn chain_dag() -> Dag {
    let mut graph = Dag::with_variables(4);
    for (from, to) in [(0, 1), (1, 2), (2, 3)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    graph
}

fn falsification_config(alpha: f64) -> GraphFalsificationConfig {
    GraphFalsificationConfig {
        alpha,
        n_permutations: 12,
        min_permutations: 6,
        ci_replicates: 19,
        ..GraphFalsificationConfig::default()
    }
}

/// The level of one implication test lies in (0, 1). A level of `0.05` falsifies the chain
/// `a -> b -> c -> d` (which has testable local implications) through the direct entry and the
/// compiled operation alike; a level of `1.5` is refused with the invalid-level detail.
#[test]
fn s7_graph_falsification_refuses_a_level_outside_the_unit_interval() {
    let context = ctx();
    let direct =
        gcm::evaluate_graph(&chain_dag(), &chain_table(), &falsification_config(0.05), &context)
            .expect("the control");
    assert!(direct.n_implications > 0);

    let error =
        gcm::evaluate_graph(&chain_dag(), &chain_table(), &falsification_config(1.5), &context)
            .err()
            .expect("a level above one");
    assert!(matches!(
        &error,
        CausalError::Model(antecedent_model::ModelError::Unsupported { message })
            if message.contains(antecedent_core::reason_details::graph_falsification::INVALID_LEVEL)
    ));

    let query = AverageEffectQuery::new(
        v(0),
        v(3),
        Arc::<[VariableId]>::from([]),
        Intervention::set(v(0), Value::f64(0.0)),
        Intervention::set(v(0), Value::f64(1.0)),
        TargetPopulation::AllObserved,
    );
    let prepared = Study::tabular(chain_table())
        .graph(chain_dag())
        .query(CausalQuery::AverageEffect(query))
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
        .prepare(&context)
        .unwrap();
    let compiled: CompiledGraphFalsification =
        prepared.falsify_graph(&falsification_config(0.05), &context).expect("compiled control");
    assert!(compiled.report().n_implications > 0);
    assert_eq!(compiled.report().n_implications, direct.n_implications);
    let report = compiled.into_report();
    assert_eq!(report.n_implications, direct.n_implications);
    let refused = prepared
        .falsify_graph(&falsification_config(1.5), &context)
        .err()
        .expect("a level above one is refused");
    assert!(
        matches!(&refused, CausalError::Model(antecedent_model::ModelError::Unsupported { message })
            if message.contains(antecedent_core::reason_details::graph_falsification::INVALID_LEVEL)),
        "{refused:?}"
    );
}

// -- graph imputation --------------------------------------------------------------------

fn imputation_spec(prior_scale: f64) -> GraphImputationSpec {
    GraphImputationSpec {
        treatment: v(0),
        outcome: v(1),
        support: GraphImputationSupport::TreatmentRootDirectEffect,
        imputation: ImputationSpec::new().with_imputations(2).with_iterations(2).with_seed(17),
        domains: Arc::from(&[1u8, 0][..]),
        posterior_draws: 20_000,
        prior_scale,
        execution_seed: 19,
    }
}

fn imputation_table() -> TabularData {
    let treatment: Vec<f64> = (0..40).map(|row| f64::from(row % 2 == 1)).collect();
    let outcome: Vec<f64> = treatment
        .iter()
        .enumerate()
        .map(|(row, t)| 1.0 + 2.0 * t + 0.1 * (row as f64).sin())
        .collect();
    TabularData::from_f64_columns([("t", &treatment[..]), ("y", &outcome[..])]).unwrap()
}

/// The prior scale of the outcome model is positive and finite. Scale `0.5` compiles, executes
/// and reports its measured interval; scale `0` is refused as a candidate declaration outside
/// the bounded cell.
#[test]
fn s7_graph_imputation_point_is_measured_only_for_a_valid_declaration() {
    let context = ExecutionContext::for_tests(19);
    let plan =
        CompiledGraphImputation::compile(imputation_table(), &imputation_spec(0.5), &context)
            .ok()
            .expect("the control compiles");
    let point: GraphImputationPoint = plan.execute(&context).ok().expect("the control executes");
    assert!(point.measured().is_ok());

    let Err(error) =
        CompiledGraphImputation::compile(imputation_table(), &imputation_spec(0.0), &context)
    else {
        panic!("a zero prior scale is outside the bounded cell");
    };
    assert!(matches!(
        &error,
        GraphImputationError::Engine(CausalError::Compile { message })
            if message.contains("graph_imputation.candidate_refused")
    ));
}

// -- horizon composition -----------------------------------------------------------------

fn horizon_response() -> CausalResponse {
    let published = [[3.0, 15.0], [-1.0, 7.0], [5.0, -1.0], [-3.0, -9.0]];
    let diagnostics = vec![
        SupportDiagnostic {
            id: Arc::from(JOINT_HORIZON_LAYOUT),
            values: Arc::from([4.0, 2.0, 0.0, 1.0]),
            detail: Arc::from("layout"),
            scope: DiagnosticScope::Global,
        },
        SupportDiagnostic {
            id: Arc::from(JOINT_HORIZON_REPLICATES),
            values: published.iter().flatten().copied().collect::<Vec<_>>().into(),
            detail: Arc::from("replicates"),
            scope: DiagnosticScope::Global,
        },
        SupportDiagnostic {
            id: Arc::from(JOINT_HORIZON_DISPERSION),
            values: Arc::from([3.0, 6.0, 1.3, 1.25, 0.0, 5.0, 2.0, 4.0]),
            detail: Arc::from("dispersion"),
            scope: DiagnosticScope::Global,
        },
        SupportDiagnostic {
            id: Arc::from(JOINT_HORIZON_INFLUENCE),
            values: Arc::from([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]),
            detail: Arc::from("influence"),
            scope: DiagnosticScope::Global,
        },
    ];
    let horizons: Arc<[HorizonIdentification]> = [1_u32, 2]
        .into_iter()
        .map(|horizon| HorizonIdentification {
            horizon,
            status: IdentificationStatus::NonparametricallyIdentified,
            method: Arc::from("temporal.backdoor.unfolded"),
            adjustment: Arc::from([]),
        })
        .collect();
    CausalResponse {
        estimand: ResponseFunctional::MeanCurve {
            outcome: v(1),
            treatment: ContinuousDomain::new(v(0), GridSpec::Values(Arc::from([0.0]))),
        },
        identification_status: IdentificationStatus::NonparametricallyIdentified,
        estimate: ResponseIdentification::PointIdentified(ResponseValue::Surface {
            grid: Arc::from([0.0]),
            dimension: 1,
            mean: Arc::from([1.0, 3.0]),
        }),
        uncertainty: ResponseUncertainty::None,
        support: SupportReport {
            status: SupportStatus::Supported,
            query_region: SupportRegion { minima: Arc::from([0.0]), maxima: Arc::from([0.0]) },
            point_status: None,
            diagnostics,
            warnings: Vec::new(),
        },
        assumptions: AssumptionSet::new(),
        provenance_id: Arc::from("temporal.response.test"),
        horizon_identification: Some(horizons),
        interaction_structurally_zero: false,
    }
}

/// Two horizons with centers `1` and `3` and raw deviations `(1, -1, 2, -2)` and
/// `(3, 1, -1, -3)`: the contrast `h2 - h1` has center `3 - 1 = 2` and deviations
/// `(2, 2, -3, -1)` with sample variance `18 / 3 = 6`, so its standard error is `sqrt 6`. A
/// nonlinear composition has a spread and no interval and is refused as a horizon composition.
#[test]
fn s7_horizon_composition_interval_refuses_a_nonlinear_operation() {
    let response = horizon_response();
    let interval = horizon_composition::horizon_composition_interval(
        &response,
        0,
        &[-1.0, 1.0],
        PropagationOperation::Contrast,
    )
    .expect("the control composes");
    close(interval.center, 2.0, 1e-12);
    close(interval.standard_error, 6_f64.sqrt(), 1e-12);

    let refusal = horizon_composition::horizon_composition_interval(
        &response,
        0,
        &[-1.0, 1.0],
        PropagationOperation::NonlinearFunctional,
    )
    .err()
    .expect("a nonlinear composition");
    assert_eq!(refusal.code, "option_not_applicable");
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::joint_law_propagation::HORIZON_COMPOSITION
    );
}

// -- mechanism discrepancy ---------------------------------------------------------------

fn discrepancy_population(label: &str) -> mechanism_discrepancy::PopulationWire {
    mechanism_discrepancy::PopulationWire {
        label: label.to_owned(),
        measurement: mechanism_discrepancy::MeasurementWire {
            node: "V".to_owned(),
            node_unit: "mg".to_owned(),
            parents: vec![mechanism_discrepancy::ParentWire {
                name: "x".to_owned(),
                unit: "cm".to_owned(),
            }],
            protocol_id: "protocol-1".to_owned(),
        },
        n: 4,
        xtx: vec![4.0, 6.0, 6.0, 14.0],
        xty: vec![10.0, 19.0],
        yty: 30.0,
    }
}

fn discrepancy_request(alpha: f64) -> mechanism_discrepancy::MechanismDiscrepancyRequestWire {
    mechanism_discrepancy::MechanismDiscrepancyRequestWire {
        source: discrepancy_population("source"),
        target: discrepancy_population("target"),
        compare_intercept: true,
        alpha,
        power: 0.8,
        dependence: "independent".to_owned(),
    }
}

/// The two-sided level of the discrepancy test lies in `[1e-12, 1)`. Level `0.05` on two
/// identical populations is answered; level `1.5` is refused with the invalid-alpha detail.
#[test]
fn s7_published_mechanism_discrepancy_refuses_a_level_above_one() {
    mechanism_discrepancy::published_mechanism_discrepancy(&discrepancy_request(0.05), &ctx())
        .ok()
        .expect("the control is answered");
    let error =
        mechanism_discrepancy::published_mechanism_discrepancy(&discrepancy_request(1.5), &ctx())
            .err()
            .expect("a level above one");
    let refusal = mechanism_discrepancy::MechanismDiscrepancyRefusal::from_artifact_error(&error);
    assert_eq!(refusal.code, "invalid_argument");
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::mechanism_discrepancy::INVALID_ALPHA
    );
}

// -- marginal sensitivity bounds ---------------------------------------------------------

fn binary_law(rate: f64) -> MsmOutcomeLaw {
    MsmOutcomeLaw { values: vec![0.0, 1.0], probabilities: vec![1.0 - rate, rate] }
}

fn stratum(mass: f64, propensity: f64, treated: f64, control: f64) -> MsmStratum {
    MsmStratum { mass, propensity, treated: binary_law(treated), control: binary_law(control) }
}

/// The sensitivity parameter is at least one. For two strata of mass one half with propensities
/// `0.5` and `0.25`, treated rates `0.8` and `0.5` and control rates `0.4` and `0.3`, the sharp
/// bounds at `Lambda = 2` are `[0.04375, 0.4875]` (derived by hand from the sharp shifts of
/// each arm); `Lambda = 0.5` is refused as below one.
#[test]
fn s7_published_msm_ate_bounds_refuse_a_parameter_below_one() {
    let strata = vec![stratum(0.5, 0.5, 0.8, 0.4), stratum(0.5, 0.25, 0.5, 0.3)];
    let point = msm_sensitivity::published_msm_ate_bounds(&strata, 2.0, &ctx())
        .expect("the control bounds");
    close(point.lower, 0.04375, 1e-12);
    close(point.upper, 0.4875, 1e-12);

    let error = msm_sensitivity::published_msm_ate_bounds(&strata, 0.5, &ctx())
        .err()
        .expect("Lambda below one");
    assert_eq!(error.code, "invalid_argument");
    assert_eq!(error.detail, antecedent_core::reason_details::msm_sensitivity::LAMBDA_BELOW_ONE);
}

// -- dependent-unit interval candidate ---------------------------------------------------

fn unit_panel() -> Vec<UnitHistories> {
    (0..100_u64)
        .map(|unit| {
            let mut histories = Vec::new();
            let shock = if unit % 2 == 0 { -0.2 } else { 0.2 };
            for s0 in 0..2_u32 {
                for a1 in 0..2_u32 {
                    for l2 in 0..2_u32 {
                        for a2 in 0..2_u32 {
                            let mean = 0.3
                                + 0.1 * f64::from(l2)
                                + 0.1 * f64::from(s0)
                                + 0.2 * f64::from(s0 * l2)
                                + 0.05 * f64::from(a1 + a2);
                            histories.push(SequenceHistory::two_step(
                                u64::try_from(histories.len()).unwrap(),
                                s0,
                                a1,
                                l2,
                                a2,
                                mean + shock,
                            ));
                        }
                    }
                }
            }
            UnitHistories { unit_id: unit, histories }
        })
        .collect()
}

/// Only the studentized construction is admitted for a direct interval. On the panel whose unit
/// shocks sum to zero the marginalized point is `0.3 * 0.35 + 0.7 * 0.55 = 0.49`; the percentile
/// construction is refused as retired.
#[test]
fn s7_temporal_dependent_interval_candidate_refuses_a_retired_construction() {
    let estimand = || {
        let law = InitialStateLaw::new(
            InitialStatePopulation::Target,
            "fixed_target",
            vec![(0, 0.3), (1, 0.7)],
        )
        .unwrap();
        IntervalEstimand::Marginalized(InitialStateSpec::Law(law))
    };
    let config = |method: IntervalMethod| DependentIntervalConfig {
        replicates: 200,
        seed: 901,
        method,
        ..DependentIntervalConfig::default()
    };
    let wire = antecedent::analysis::temporal_dependent_interval_candidate(
        "unit-panel",
        Some(unit_panel()),
        [0, 0],
        estimand(),
        &config(IntervalMethod::Studentized),
        &ExecutionContext::for_tests(901),
    )
    .expect("the control prepares");
    close(wire.result.point, 0.49, 1e-12);

    let error = antecedent::analysis::temporal_dependent_interval_candidate(
        "unit-panel",
        Some(unit_panel()),
        [0, 0],
        estimand(),
        &config(IntervalMethod::Percentile),
        &ExecutionContext::for_tests(901),
    )
    .err()
    .expect("a retired construction");
    assert!(matches!(
        &error,
        IoError::Refused { code: "route_not_supported", message }
            if message.contains(antecedent_core::reason_details::temporal_interval::RETIRED_METHOD)
    ));
}

fn arrival_choice_quantity(profile: &str) -> ScientificQuantityWire {
    ScientificQuantityWire::from(&ScientificQuantity {
        variable_id: "choice_weight".into(),
        variable_name: "choice_weight".into(),
        role: QuantityRole::Outcome,
        units: "probability".into(),
        population_id: "respondents".into(),
        regime_id: format!("profile:{profile}"),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    })
}

fn arrival_choice_plan() -> antecedent::analysis::adaptive_choice_arrival::AdaptiveChoicePlan {
    use antecedent::analysis::adaptive_choice_arrival::{
        AdaptiveChoicePlan, ChoiceGridPrior, ChoiceProfile, ChoiceSelectionKind,
        ChoiceSelectionRule, ChoiceStopping,
    };
    AdaptiveChoicePlan {
        label: "pricing".into(),
        population: "respondents".into(),
        participant_namespace: "responses".into(),
        attributes: vec!["price".into()],
        profiles: vec![
            ChoiceProfile { id: "a".into(), levels: vec!["low".into()] },
            ChoiceProfile { id: "b".into(), levels: vec!["high".into()] },
        ],
        tasks: vec![vec![0, 1]],
        tasks_per_participant: 1,
        selection: ChoiceSelectionRule { kind: ChoiceSelectionKind::Balanced, exploration: 0.0 },
        stopping: ChoiceStopping { looks: vec![3], leader_margin: None },
        prior: ChoiceGridPrior { resolution: 4, concentration: vec![1.0, 1.0] },
        quantities: vec![arrival_choice_quantity("a"), arrival_choice_quantity("b")],
    }
}

/// A plan needs at least two profiles, and a log whose bytes are not the retained artifact is
/// refused before any row is read; the control plan with its own bytes replays three
/// respondents (the first profile chosen twice, the second once).
#[test]
fn s7_adaptive_choice_posterior_refuses_an_invalid_plan_and_foreign_bytes() {
    use antecedent::analysis::adaptive_choice_arrival::adaptive_choice_posterior;
    use antecedent_core::reason_details::adaptive_choice as detail;
    use antecedent_io::RetainedArtifactIdentity;

    let rows: Vec<_> = [0_u32, 0, 1]
        .iter()
        .enumerate()
        .map(|(i, c)| {
            serde_json::json!({"participant": format!("p{i}"), "position": 0, "task": 0, "chosen": c})
        })
        .collect();
    let bytes =
        serde_json::to_vec(&serde_json::json!({"participants": ["p0", "p1", "p2"], "rows": rows}))
            .unwrap();
    let retained = RetainedArtifactIdentity::of_bytes(&bytes);
    let context = ExecutionContext::for_tests(3);

    let control =
        adaptive_choice_posterior(&bytes, &retained, &arrival_choice_plan(), &context)
            .expect("the control plan replays its own log");
    assert_eq!(control.participants, 3);

    let mut single = arrival_choice_plan();
    single.profiles.truncate(1);
    let error = adaptive_choice_posterior(&bytes, &retained, &single, &context)
        .expect_err("one profile is no choice");
    assert_eq!(error.detail(), detail::INVALID_PLAN);

    let foreign = RetainedArtifactIdentity::of_bytes(b"another artifact");
    let error = adaptive_choice_posterior(&bytes, &foreign, &arrival_choice_plan(), &context)
        .expect_err("bytes that are not the retained artifact");
    assert_eq!(error.detail(), detail::IDENTITY_MISMATCH);

    let error = adaptive_choice_posterior(
        b"not json",
        &RetainedArtifactIdentity::of_bytes(b"not json"),
        &arrival_choice_plan(),
        &context,
    )
    .expect_err("an unreadable log");
    assert_eq!(error.detail(), detail::INVALID_LOG);
}

/// The aligned posterior names two distinct declared arms, a coordinate count equal to the
/// columns the rows carry, and outcomes inside the arms and responses; the control with two
/// distinct arms, three coordinates and in-range counts is accepted.
#[test]
fn s7_aligned_arrival_posterior_refuses_bad_arms_coordinates_and_outcomes() {
    use antecedent::analysis::adaptive_arrival_adapter::{
        AdaptiveReplayError, AlignedArms, aligned_arrival_posterior,
    };
    use antecedent_core::reason_details::aligned_arrival as detail;
    use antecedent_stats::adaptive_inference::{
        AnytimeSettings, BetaPrior, BorrowingPlan, DecisionRules, ParticipantDeclaration,
        ParticipantSpec,
    };

    let spec = ParticipantSpec::new(ParticipantDeclaration {
        arms: 2,
        responses: Some(2),
        correlation: Some(0.0),
        correlation_prior: None,
        borrowing: Some(BorrowingPlan::uniform(2, BetaPrior::UNIFORM)),
        enrolment: Some(vec![4, 4]),
        lag_looks: 0,
        min_exploration: Some(0.1),
        decisions: Some(DecisionRules {
            loss_threshold: 1e-12,
            futility: None,
            participant_cap: None,
        }),
        anytime: Some(AnytimeSettings { alpha: 0.05, tuning_samples: 100.0 }),
    })
    .unwrap();
    let outcomes = [(0_usize, 1_u32), (0, 2), (1, 2), (1, 1)];
    let arms = AlignedArms {
        active: 1,
        control: 0,
        coordinates: 3,
        with_arm_rates: true,
        with_contrast: true,
    };
    let context = ExecutionContext::for_tests(14);
    let detail_of = |result: Result<_, AdaptiveReplayError>| match result {
        Err(AdaptiveReplayError::Refused { detail, .. }) => detail,
        Err(_) => "a refusal outside the aligned_arrival family",
        Ok(_) => "accepted",
    };

    assert!(aligned_arrival_posterior(&spec, &outcomes, arms, &context).is_ok());
    assert_eq!(
        detail_of(aligned_arrival_posterior(
            &spec,
            &outcomes,
            AlignedArms { control: 1, ..arms },
            &context
        )),
        detail::INVALID_ARMS
    );
    assert_eq!(
        detail_of(aligned_arrival_posterior(
            &spec,
            &outcomes,
            AlignedArms { active: 2, ..arms },
            &context
        )),
        detail::INVALID_ARMS
    );
    assert_eq!(
        detail_of(aligned_arrival_posterior(
            &spec,
            &outcomes,
            AlignedArms { coordinates: 2, ..arms },
            &context
        )),
        detail::COORDINATE_MISMATCH
    );
    assert_eq!(
        detail_of(aligned_arrival_posterior(&spec, &[(0, 3)], arms, &context)),
        detail::OUTCOME_OUT_OF_RANGE
    );
    assert_eq!(
        detail_of(aligned_arrival_posterior(&spec, &[(2, 1)], arms, &context)),
        detail::OUTCOME_OUT_OF_RANGE
    );
}

/// A retained update refuses an empty lineage as an invalid model and observations whose
/// columns differ in length, or whose kind does not match the model, as invalid observations;
/// the control grouped request is accepted.
#[test]
fn s7_execute_update_with_receipt_refuses_a_malformed_request() {
    use antecedent::analysis::recalc_bayesian::PosteriorSummarySpec;
    use antecedent::analysis::recalc_receipt::{RecalcRequestCode, RecalcRunError, UtilitySpec};
    use antecedent::analysis::recalc_update::{
        UpdateModel, UpdateObservations, UpdateRequest, UpdateSession, UpdateStep,
        execute_update_with_receipt,
    };

    let request = |lineage: &str, observations: UpdateObservations| UpdateRequest {
        model: UpdateModel::HierarchicalNormal {
            within_variance: 1.0,
            grand_mean_prior: None,
            tau_support: vec![1.0],
            tau_probabilities: vec![1.0],
            target: None,
        },
        lineage: lineage.into(),
        step: UpdateStep::Start,
        observations,
        summary: PosteriorSummarySpec::default(),
        utility: UtilitySpec { benefit_per_unit: 1.0, cost: 0.0 },
    };
    let grouped = |ids: Vec<u64>| UpdateObservations::Grouped {
        ids,
        groups: vec!["a".into(), "b".into()],
        values: vec![2.0, 0.0],
    };
    let context = ExecutionContext::for_tests(3);
    let code_of = |req: &UpdateRequest| {
        match execute_update_with_receipt(&mut UpdateSession::new(), req, &context) {
            Err(RecalcRunError::Request(code)) => Some(code),
            Err(_) => None,
            Ok(_) => None,
        }
    };

    assert!(
        execute_update_with_receipt(
            &mut UpdateSession::new(),
            &request("cohort", grouped(vec![0, 1])),
            &context
        )
        .is_ok()
    );
    let empty = code_of(&request("", grouped(vec![0, 1]))).expect("an empty lineage");
    assert_eq!(empty, RecalcRequestCode::UpdateInvalidModel);
    assert_eq!(
        empty.as_str(),
        antecedent_core::reason_details::recalc::UPDATE_INVALID_MODEL
    );
    let ragged = code_of(&request("cohort", grouped(vec![0]))).expect("ragged columns");
    assert_eq!(ragged, RecalcRequestCode::UpdateInvalidObservations);
    assert_eq!(
        ragged.as_str(),
        antecedent_core::reason_details::recalc::UPDATE_INVALID_OBSERVATIONS
    );
    let mismatched = code_of(&request(
        "cohort",
        UpdateObservations::Glm { ids: vec![0], design: vec![vec![1.0]], outcomes: vec![1.0] },
    ))
    .expect("GLM rows for a hierarchical model");
    assert_eq!(mismatched, RecalcRequestCode::UpdateInvalidObservations);
}
