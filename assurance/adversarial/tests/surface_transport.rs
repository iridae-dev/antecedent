//! Transport entries refuse what their documentation refuses and keep the results their
//! documentation says are order free.
//!
//! The rules are stated from each entry's `# Errors` section and module documentation: a
//! z-transport combination needs formulas in disconnected (or intervention-factorized)
//! components with distinct sources and a product within the atom bound; a cohort effect needs
//! a normalized cohort inside the fitted support under a matching shift declaration; a
//! transported policy, period shift, adaptive trial, path-specific counterfactual and mechanism
//! carry need their selection diagram, target law and declared premises; a typed mechanism
//! carry never makes a shifted mechanism invariant by omission; a sealed sampled artifact
//! refuses a resealed edit. Each refusal is paired with the control that differs in that one
//! value, and no expected value comes from an earlier output.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    deprecated,
    clippy::too_many_lines,
    dead_code,
    reason = "the deprecated direct entries are the subject; the shared fixtures serve several cases"
)]

#[path = "../../../crates/antecedent-identify/tests/support/counterfactual_transport_adapter.rs"]
mod counterfactual_transport_adapter;
#[path = "../../../crates/antecedent-identify/tests/support/counterfactual_transport_cases.rs"]
mod counterfactual_transport_cases;
#[path = "../../../crates/antecedent-identify/tests/support/finite_scm_oracle.rs"]
mod finite_scm_oracle;

use std::collections::BTreeMap;
use std::fmt::Debug;
use std::sync::{Arc, OnceLock};

use antecedent::analysis::kernel_programs::z_transport::CompiledZTransport;
use antecedent::analysis::sequential_evaluation::{
    ActionRole, ActionSpec, ActionSupport, CensoringRule, ContingentPolicy, EvaluationLimits,
    FiniteSequentialModel, HistoryKey, HistoryStep, ObservationChannel,
};
use antecedent::analysis::temporal_counterfactual::{PopulationRole, RegimeFactorKey};
use antecedent::analysis::transported_cohort::{
    self, SelectionShiftDeclaration, TargetCohort, TransportRefusal, TransportedCohortEffect,
};
use antecedent::analysis::transported_constructors::{
    self, AdaptiveTransportRequest, HistoryAlphabet, MechanismStatus, ModelMechanism,
    SelectionDiagram as PolicyDiagram, TemporalPolicyRequest, TemporalTarget, TimeInvariance,
    TransportedPolicyRequest, TrialMechanism, TrialSelectionDiagram,
};
use antecedent::analysis::transported_counterfactual::{
    self, AdditiveLinearScm, Affine, CovariateLaw, DeclaredAssumptions, EdgeAssignment,
    LinearMechanism, PathSpecificQuery, PathSpecificSelectionDiagram, SelectionNode,
    TransportedPathSpecificInput, TransportedPathSpecificRefusal, TransportedPathSpecificResult,
};
use antecedent::analysis::transported_mechanism::{
    self, DETAIL_DIAGRAM_SOURCE_MISMATCH, DETAIL_DIAGRAM_TARGET_MISMATCH,
    DETAIL_DUPLICATE_MECHANISM, DETAIL_FAMILY_UNSUPPORTED, DETAIL_ORIGIN_NOT_FITTED,
    DETAIL_SELECTION_INTO_MECHANISM, DETAIL_TARGET_NOT_NATIVE, MechanismTransportRequest,
};
use antecedent::analysis::typed_transported_mechanism::{
    self, DETAIL_INVARIANCE_CONTRADICTED, DETAIL_INVARIANCE_LEVEL, DETAIL_SELECTION_TARGET_UNKNOWN,
    DETAIL_SHIFTED_WITHOUT_TARGET_EVIDENCE, DETAIL_UNKNOWN_VARIABLE, FittedMechanism, MeanSpec,
    MechanismRole, MechanismSpec, ParameterDependence, ResponseFamily, TypedTransportRequest,
    TypedTransportedComposition,
};
use antecedent::gcm::compose::{
    ContrastArm, MeanContrast, MechanismContext, MechanismOrigin, MechanismProvenance,
    SelectionDiagramDeclaration, SelectionNodeDeclaration,
};
use antecedent::io::sampled_counterfactual_transport_artifact;
use antecedent::{PreparedZTransport, Study, StudyBuilder, ZTransportResult};
use antecedent_contract::adaptive_design::{
    AdaptiveDesignContract, AdaptiveDesignDeclaration, AssignmentFamily, DelayMechanism,
    InterimAnalysis, MonitoringStrategy, OutcomeAvailability, OutcomeStructure, PolicyEpoch,
    ProcedureCell, StoppingRuleDeclaration, StoppingRuleKind, StoppingSpec,
};
use antecedent_core::measurement_model::{
    ArmBinding, BinaryArmRates, ErrorStructure, MeasurementBinding, MeasurementKind,
    MeasurementModel, MeasurementParameters, MeasurementRoute, MeasurementVariable,
    ParameterEvidence, RepresentationVersion,
};
use antecedent_core::{
    DependenceGroup, DistributionAvailability, Environment, EvidenceCatalog, EvidenceKind,
    EvidenceRegime, ExecutionContext, InterventionAssignment, RegimeBinding, RegimeId, RegimeKind,
    SamplingDesign, SemanticDigest, Value, VariableCoordinate, VariableDomain, VariableId,
};
use antecedent_design::sequential_evaluation::SequentialEvaluationError;
use antecedent_estimate::counterfactual_transport_sampled::{
    OverlapDeclaration, SampledAxis, SampledRegimeCounts, SampledRegimeCountsParts,
    SampledTransportLimits, SampledTransportRequest, SamplingDesign as CountDesign, UnseenCellRule,
};
use antecedent_expr::{
    Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, ExactTransportData,
    LawTolerance,
};
use antecedent_graph::{Admg, DenseNodeId, NodeRef, SelectionDiagram};
use antecedent_identify::{
    BoundZTransportFunctional, COUNTERFACTUAL_TRANSPORT_DEFAULT_LIMITS,
    CounterfactualTransportDecision, CounterfactualTransportDerivation, SidLimits,
    ZTransportDecision, ZTransportQuery, bind_z_transport_catalog, decide_z_transport_with_catalog,
    identify_counterfactual_transport,
};
use antecedent_io::IoError;
use antecedent_io::sampled_counterfactual_transport_artifact::{
    SampledCounterfactualTransportArtifactError as ArtifactError,
    SampledCounterfactualTransportArtifactWire as Wire,
    SampledCounterfactualTransportConsumeLimits as ConsumeLimits,
    SampledCounterfactualTransportExpectedIdentity as Expected,
    consume_sampled_counterfactual_transport_with_limits,
};
use antecedent_learn::{
    EffectSupport, FeatureRange, FittedEffect, LearnerProvenance, PortablePredictor, PredictionMap,
};
use antecedent_model::compose::{
    CompositionError, ContextCoordinate, Domain, InvarianceDeclaration, LatentDependence,
    MechanismDescriptor, MechanismForm, ParentBinding, PosteriorDependence,
};
use counterfactual_transport_adapter as adapter;
use counterfactual_transport_cases::{Case, Target, all_cases};

// -- shared helpers ----------------------------------------------------------------------------

fn admitted<T, E: Debug>(what: &str, result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("{what}: the control was refused: {error:?}"),
    }
}

fn refused<T: Debug, E>(what: &str, result: Result<T, E>) -> E {
    match result {
        Ok(value) => panic!("{what}: was admitted: {value:?}"),
        Err(error) => error,
    }
}

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance
}

// -- z-transport components --------------------------------------------------------------------

const W: VariableId = VariableId::from_raw(0);
const Z: VariableId = VariableId::from_raw(1);
const X: VariableId = VariableId::from_raw(2);
const Y: VariableId = VariableId::from_raw(3);

struct Component {
    diagram: SelectionDiagram,
    functional: BoundZTransportFunctional,
    data: ExactTransportData,
    request: Assignment,
}

fn binary(variable: VariableId) -> DiscreteAxis {
    DiscreteAxis { variable, values: Arc::from([Value::Bool(false), Value::Bool(true)]) }
}

/// One source's checked formula: `P(outcome = true | do(treatment = false)) = probability_true`.
fn component(
    diagram: &SelectionDiagram,
    population: &str,
    treatment: VariableId,
    outcome: VariableId,
    probability_true: f64,
) -> Component {
    let nodes: Vec<VariableId> = diagram
        .causal_graph()
        .nodes()
        .iter()
        .filter_map(|node| match node {
            NodeRef::Static(variable) => Some(*variable),
            _ => None,
        })
        .collect();
    let regime = EvidenceRegime::try_new(
        RegimeId::from_raw(0),
        RegimeKind::Experimental,
        EvidenceKind::Available,
        [treatment],
        [InterventionAssignment { variable: treatment, value: Value::Bool(false) }],
        [outcome],
        population,
        DistributionAvailability::Joint,
    )
    .unwrap();
    let snapshot = format!("{population}-joint");
    let coordinates: Vec<VariableCoordinate> = nodes
        .iter()
        .map(|&variable| VariableCoordinate {
            variable,
            domain: VariableDomain::Binary,
            unit: None,
        })
        .collect();
    let catalog = EvidenceCatalog::try_new(
        ["alpha", "beta", "target"].map(|name| {
            Environment::try_new(name, coordinates.clone(), Arc::<[VariableId]>::from([])).unwrap()
        }),
        [regime],
        [RegimeBinding {
            dataset_identity: None,
            regime: RegimeId::from_raw(0),
            snapshot_identity: Arc::from(snapshot.as_str()),
            schema_names: Arc::from([]),
            sampling: SamplingDesign::Independent,
            weights: None,
            dependence: DependenceGroup::IndependentStudies,
        }],
        None,
    )
    .unwrap();
    let query = ZTransportQuery {
        outcomes: Arc::from([outcome]),
        treatments: Arc::from([treatment]),
        controllable: Arc::from([treatment]),
        experiment_assignment: Arc::from([InterventionAssignment {
            variable: treatment,
            value: Value::Bool(false),
        }]),
        source: Arc::from(population),
        target: Arc::from("target"),
    };
    let ZTransportDecision::Identified(proof) = decide_z_transport_with_catalog(
        diagram,
        &query,
        &catalog,
        SidLimits::default(),
        &ExecutionContext::for_tests(0),
    )
    .expect("identified") else {
        panic!("the component joint identifies");
    };
    let functional = bind_z_transport_catalog(diagram, &query, &proof, &catalog).unwrap();
    let law = ExactDiscreteLaw::try_new(
        population,
        RegimeId::from_raw(0),
        [antecedent_expr::InterventionAssignment::concrete(treatment, Value::Bool(false))],
        [binary(outcome)],
        [1.0 - probability_true, probability_true],
        snapshot,
        LawTolerance::default(),
    )
    .unwrap();
    Component {
        diagram: diagram.clone(),
        functional,
        data: ExactTransportData::try_new([law], 8).unwrap(),
        request: Assignment::from_pairs([(treatment, Value::Bool(false))]),
    }
}

/// The component prepared directly and compiled, so both entry families see the same input.
fn pair(component: Component, ctx: &ExecutionContext) -> (PreparedZTransport, CompiledZTransport) {
    let limits = ExactEvaluationLimits::default();
    let prepared = StudyBuilder::z_transport(
        component.diagram.clone(),
        component.functional.clone(),
        component.data.clone(),
        component.request.clone(),
        limits,
        ctx,
    )
    .unwrap();
    let compiled = Study::compile_z_transport(
        component.diagram,
        component.functional,
        component.data,
        component.request,
        limits,
        ctx,
    )
    .unwrap();
    (prepared, compiled)
}

fn diagram_of(
    variables: u32,
    directed: &[(u32, u32)],
    bidirected: &[(u32, u32)],
) -> SelectionDiagram {
    let mut graph = Admg::with_variables(variables);
    for &(from, to) in directed {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    for &(a, b) in bidirected {
        graph.insert_bidirected(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap()
}

/// `W -> Z` and `X -> Y`: two disconnected components.
fn disconnected() -> SelectionDiagram {
    diagram_of(4, &[(0, 1), (2, 3)], &[])
}

/// `X -> Z` and `X -> Y`: one connected graph whose outcomes factorize given `X`.
fn factorizing() -> SelectionDiagram {
    diagram_of(3, &[(0, 1), (0, 2)], &[])
}

/// `X -> Z`, `X -> Y` and `Z -> Y`: the outcomes stay dependent given `X`.
fn chained() -> SelectionDiagram {
    diagram_of(3, &[(0, 1), (0, 2), (1, 2)], &[])
}

fn probability(result: &ZTransportResult, event: &[(VariableId, bool)]) -> f64 {
    let law = result.distribution();
    let slots: Vec<usize> = event
        .iter()
        .map(|(variable, _)| {
            law.outcomes.iter().position(|o| o == variable).expect("outcome in the law")
        })
        .collect();
    law.atoms
        .iter()
        .zip(law.probabilities.iter())
        .filter(|(atom, _)| {
            event.iter().zip(&slots).all(|((_, value), &slot)| atom[slot] == Value::Bool(*value))
        })
        .map(|(_, p)| *p)
        .sum()
}

fn assert_components_not_independent(what: &str, error: IoError) {
    let IoError::Refused { code, message } = error else {
        panic!("{what}: refused with a different error");
    };
    assert_eq!(code, "transport_not_certified", "{what}");
    assert!(
        message.contains(
            antecedent_core::reason_details::z_transport_estimate::COMPONENTS_NOT_INDEPENDENT
        ),
        "{what}: {message}"
    );
}

/// Two formulas combine as independent components only when they share one graph and target,
/// have distinct sources and lie in disconnected components, and the product stays within the
/// atom bound; each unmet condition is refused and the disconnected control is admitted.
#[test]
fn z_transport_independent_components_refuse_what_is_not_disconnected() {
    let ctx = ExecutionContext::for_tests(0);
    let graph = disconnected();
    let (alpha, alpha_compiled) = pair(component(&graph, "alpha", W, Z, 0.25), &ctx);
    let (beta, beta_compiled) = pair(component(&graph, "beta", X, Y, 0.60), &ctx);

    // Control: the joint of independent components is the product, 0.25 * 0.60 = 0.15 for
    // (Z = 1, Y = 1) and 0.75 * 0.60 = 0.45 for (Z = 0, Y = 1).
    let direct = admitted(
        "prepared control",
        PreparedZTransport::estimate_independent_components(&alpha, &beta, 4, &ctx),
    );
    let compiled = admitted(
        "compiled control",
        CompiledZTransport::estimate_independent_components(
            &alpha_compiled,
            &beta_compiled,
            4,
            &ctx,
        ),
    );
    for result in [&direct, &compiled] {
        assert!(close(probability(result, &[(Z, true), (Y, true)]), 0.15, 1e-12));
        assert!(close(probability(result, &[(Z, false), (Y, true)]), 0.45, 1e-12));
    }

    // The product has four atoms; a bound of three refuses it on both paths.
    refused(
        "prepared atom bound",
        PreparedZTransport::estimate_independent_components(&alpha, &beta, 3, &ctx),
    );
    refused(
        "compiled atom bound",
        CompiledZTransport::estimate_independent_components(
            &alpha_compiled,
            &beta_compiled,
            3,
            &ctx,
        ),
    );

    // One source cannot serve both formulas.
    let (same, same_compiled) = pair(component(&graph, "alpha", X, Y, 0.60), &ctx);
    assert_components_not_independent(
        "prepared shared source",
        refused(
            "prepared shared source",
            PreparedZTransport::estimate_independent_components(&alpha, &same, 4, &ctx),
        ),
    );
    assert_components_not_independent(
        "compiled shared source",
        refused(
            "compiled shared source",
            CompiledZTransport::estimate_independent_components(
                &alpha_compiled,
                &same_compiled,
                4,
                &ctx,
            ),
        ),
    );

    // Formulas on different graphs are not components of one graph.
    let other = diagram_of(4, &[(0, 1)], &[(2, 3)]);
    let (foreign, foreign_compiled) = pair(component(&other, "beta", X, Y, 0.60), &ctx);
    assert_components_not_independent(
        "prepared other graph",
        refused(
            "prepared other graph",
            PreparedZTransport::estimate_independent_components(&alpha, &foreign, 4, &ctx),
        ),
    );
    assert_components_not_independent(
        "compiled other graph",
        refused(
            "compiled other graph",
            CompiledZTransport::estimate_independent_components(
                &alpha_compiled,
                &foreign_compiled,
                4,
                &ctx,
            ),
        ),
    );

    // Two formulas of one connected graph are not disconnected components.
    let joined = factorizing();
    let (x, z, y) = (VariableId::from_raw(0), VariableId::from_raw(1), VariableId::from_raw(2));
    let (left, left_compiled) = pair(component(&joined, "alpha", x, z, 0.3), &ctx);
    let (right, right_compiled) = pair(component(&joined, "beta", x, y, 0.6), &ctx);
    assert_components_not_independent(
        "prepared connected",
        refused(
            "prepared connected",
            PreparedZTransport::estimate_independent_components(&left, &right, 4, &ctx),
        ),
    );
    assert_components_not_independent(
        "compiled connected",
        refused(
            "compiled connected",
            CompiledZTransport::estimate_independent_components(
                &left_compiled,
                &right_compiled,
                4,
                &ctx,
            ),
        ),
    );
}

/// Two factors combine as intervention-factorized components only when they share one graph
/// and target, have distinct sources, and their outcomes m-separate given the treatments; a
/// shared source, another graph or outcomes that stay dependent are refused and the factorizing
/// control is admitted.
#[test]
fn z_transport_factorized_components_refuse_what_does_not_factorize() {
    let ctx = ExecutionContext::for_tests(0);
    let graph = factorizing();
    let (x, z, y) = (VariableId::from_raw(0), VariableId::from_raw(1), VariableId::from_raw(2));
    let (left, left_compiled) = pair(component(&graph, "alpha", x, z, 0.3), &ctx);
    let (right, right_compiled) = pair(component(&graph, "beta", x, y, 0.6), &ctx);

    // Control: given X the outcomes are independent, so P(Z = 1, Y = 1) = 0.3 * 0.6 = 0.18 and
    // P(Z = 1, Y = 0) = 0.3 * 0.4 = 0.12.
    let direct = admitted(
        "prepared control",
        PreparedZTransport::estimate_intervention_factorized_components(&left, &right, 4, &ctx),
    );
    let compiled = admitted(
        "compiled control",
        CompiledZTransport::estimate_intervention_factorized_components(
            &left_compiled,
            &right_compiled,
            4,
            &ctx,
        ),
    );
    for result in [&direct, &compiled] {
        assert!(close(probability(result, &[(z, true), (y, true)]), 0.18, 1e-12));
        assert!(close(probability(result, &[(z, true), (y, false)]), 0.12, 1e-12));
    }

    refused(
        "prepared atom bound",
        PreparedZTransport::estimate_intervention_factorized_components(&left, &right, 3, &ctx),
    );
    refused(
        "compiled atom bound",
        CompiledZTransport::estimate_intervention_factorized_components(
            &left_compiled,
            &right_compiled,
            3,
            &ctx,
        ),
    );

    // One source cannot serve both factors.
    let (same, same_compiled) = pair(component(&graph, "alpha", x, y, 0.6), &ctx);
    assert_components_not_independent(
        "prepared shared source",
        refused(
            "prepared shared source",
            PreparedZTransport::estimate_intervention_factorized_components(&left, &same, 4, &ctx),
        ),
    );
    assert_components_not_independent(
        "compiled shared source",
        refused(
            "compiled shared source",
            CompiledZTransport::estimate_intervention_factorized_components(
                &left_compiled,
                &same_compiled,
                4,
                &ctx,
            ),
        ),
    );

    // Z -> Y keeps the outcomes dependent given X, so the product is not their joint law.
    let dependent = chained();
    let (z_factor, z_factor_compiled) = pair(component(&dependent, "alpha", x, z, 0.3), &ctx);
    let (y_factor, y_factor_compiled) = pair(component(&dependent, "beta", x, y, 0.6), &ctx);
    assert_components_not_independent(
        "prepared dependent outcomes",
        refused(
            "prepared dependent outcomes",
            PreparedZTransport::estimate_intervention_factorized_components(
                &z_factor, &y_factor, 4, &ctx,
            ),
        ),
    );
    assert_components_not_independent(
        "compiled dependent outcomes",
        refused(
            "compiled dependent outcomes",
            CompiledZTransport::estimate_intervention_factorized_components(
                &z_factor_compiled,
                &y_factor_compiled,
                4,
                &ctx,
            ),
        ),
    );

    // Factors of different graphs are refused.
    let (foreign, foreign_compiled) = pair(component(&dependent, "beta", x, y, 0.6), &ctx);
    assert_components_not_independent(
        "prepared other graph",
        refused(
            "prepared other graph",
            PreparedZTransport::estimate_intervention_factorized_components(
                &left, &foreign, 4, &ctx,
            ),
        ),
    );
    assert_components_not_independent(
        "compiled other graph",
        refused(
            "compiled other graph",
            CompiledZTransport::estimate_intervention_factorized_components(
                &left_compiled,
                &foreign_compiled,
                4,
                &ctx,
            ),
        ),
    );
}

/// The law of two combined components does not depend on which formula is listed first: each
/// joint probability of a (variable, value) event is the product of the component laws either
/// way, for independent and for intervention-factorized components.
#[test]
fn z_transport_components_give_one_law_whichever_operand_is_first() {
    let ctx = ExecutionContext::for_tests(0);
    let graph = disconnected();
    let (alpha, alpha_compiled) = pair(component(&graph, "alpha", W, Z, 0.25), &ctx);
    let (beta, beta_compiled) = pair(component(&graph, "beta", X, Y, 0.60), &ctx);
    let forward = admitted(
        "forward",
        PreparedZTransport::estimate_independent_components(&alpha, &beta, 4, &ctx),
    );
    let backward = admitted(
        "backward",
        PreparedZTransport::estimate_independent_components(&beta, &alpha, 4, &ctx),
    );
    let compiled_backward = admitted(
        "compiled backward",
        CompiledZTransport::estimate_independent_components(
            &beta_compiled,
            &alpha_compiled,
            4,
            &ctx,
        ),
    );
    // P(Z = 1, Y = 0) = 0.25 * 0.40 = 0.10 and P(Z = 0, Y = 0) = 0.75 * 0.40 = 0.30.
    for result in [&forward, &backward, &compiled_backward] {
        assert!(close(probability(result, &[(Z, true), (Y, false)]), 0.10, 1e-12));
        assert!(close(probability(result, &[(Z, false), (Y, false)]), 0.30, 1e-12));
    }

    let factorizing = factorizing();
    let (x, z, y) = (VariableId::from_raw(0), VariableId::from_raw(1), VariableId::from_raw(2));
    let (left, left_compiled) = pair(component(&factorizing, "alpha", x, z, 0.3), &ctx);
    let (right, right_compiled) = pair(component(&factorizing, "beta", x, y, 0.6), &ctx);
    let forward = admitted(
        "factorized forward",
        PreparedZTransport::estimate_intervention_factorized_components(&left, &right, 4, &ctx),
    );
    let backward = admitted(
        "factorized backward",
        CompiledZTransport::estimate_intervention_factorized_components(
            &right_compiled,
            &left_compiled,
            4,
            &ctx,
        ),
    );
    // P(Z = 0, Y = 1) = 0.7 * 0.6 = 0.42.
    for result in [&forward, &backward] {
        assert!(close(probability(result, &[(z, false), (y, true)]), 0.42, 1e-12));
    }
}

// -- transported cohort effect -----------------------------------------------------------------

/// `tau(z, w) = 1 + 2 z - w`, fitted on `z in [0, 1]`, `w in [0, 2]`.
fn linear_effect(support: bool) -> FittedEffect {
    FittedEffect {
        version: 1,
        features: vec![3, 4],
        intercept: true,
        predictor: PortablePredictor {
            version: 1,
            columns: 3,
            provenance: LearnerProvenance {
                spec: "linear".into(),
                implementation: "test".into(),
                version: "1".into(),
            },
            model: PredictionMap::Linear { coefficients: vec![1.0, 2.0, -1.0], logistic: false },
        },
        support: support.then(|| EffectSupport {
            version: 1,
            rows: 400,
            ranges: vec![FeatureRange { lo: 0.0, hi: 1.0 }, FeatureRange { lo: 0.0, hi: 2.0 }],
        }),
    }
}

fn effect_features() -> Vec<String> {
    vec!["z".into(), "w".into()]
}

fn target_cohort(z: Vec<f64>, w: Vec<f64>, weights: Vec<f64>) -> TargetCohort {
    let rows = z.len();
    TargetCohort {
        population_id: "clinic_b".into(),
        row_ids: (0..rows).map(|i| format!("r{i}")).collect(),
        features: vec!["w".into(), "z".into()],
        columns: vec![w, z],
        weights,
    }
}

fn shift_declaration() -> SelectionShiftDeclaration {
    SelectionShiftDeclaration::new("clinic_a", "clinic_b", "S", &["z"], &["z", "w"])
}

fn carry_cohort(
    effect: &FittedEffect,
    cohort: &TargetCohort,
    shift: Option<&SelectionShiftDeclaration>,
) -> Result<TransportedCohortEffect, TransportRefusal> {
    transported_cohort::transport_cohort_effect(
        effect,
        &effect_features(),
        "model-1",
        "clinic_a",
        cohort,
        shift,
        &ExecutionContext::for_tests(5),
    )
}

/// A cohort effect is carried only for a normalized, finite cohort whose rows lie inside the
/// fitted support and whose declaration names the model's population as source, the cohort's
/// as target and the model's features as the modifiers; each unmet premise is refused with its
/// named detail and the control that differs in that one value is admitted.
#[test]
fn transported_cohort_effect_refuses_each_unmet_premise() {
    use antecedent_core::reason_details::transported_effect as detail;
    let effect = linear_effect(true);
    let declared = shift_declaration();
    let inside = target_cohort(vec![0.5], vec![1.0], vec![1.0]);

    // Control: rows (z, w) = (0.5, 1), (1, 0), (0, 2) have tau = 1, 3, -1; with weights
    // 0.5, 0.25, 0.25 the mean is 0.5 + 0.75 - 0.25 = 1.
    let control = admitted(
        "control",
        carry_cohort(
            &effect,
            &target_cohort(vec![0.5, 1.0, 0.0], vec![1.0, 0.0, 2.0], vec![0.5, 0.25, 0.25]),
            Some(&declared),
        ),
    );
    assert!(close(control.mean_contrast, 1.0, 1e-12));
    assert_eq!(control.row_contrasts, vec![1.0, 3.0, -1.0]);

    let selection_into_outcome =
        SelectionShiftDeclaration::new("clinic_a", "clinic_b", "S", &["z", "y"], &["z", "w"]);
    let wrong_modifiers =
        SelectionShiftDeclaration::new("clinic_a", "clinic_b", "S", &["z"], &["z"]);
    let other_populations =
        SelectionShiftDeclaration::new("clinic_a", "clinic_c", "S", &["z"], &["z", "w"]);
    let mut same_population = inside.clone();
    same_population.population_id = "clinic_a".into();
    let mut missing_feature = inside.clone();
    missing_feature.features = vec!["z".into()];
    missing_feature.columns = vec![vec![0.5]];
    let mut not_finite = inside.clone();
    not_finite.columns[1] = vec![f64::NAN];
    let mut empty = inside.clone();
    empty.row_ids.clear();
    empty.weights.clear();
    empty.columns = vec![vec![], vec![]];

    // (case, refusal, expected code when the rule fixes one, expected detail)
    let cases = [
        (
            "no declaration",
            carry_cohort(&effect, &inside, None).unwrap_err(),
            Some("transport_missing_evidence"),
            detail::SHIFT_DECLARATION_REQUIRED,
        ),
        (
            "selection into a mechanism other than a modifier",
            carry_cohort(&effect, &inside, Some(&selection_into_outcome)).unwrap_err(),
            Some("transport_not_certified"),
            detail::SELECTION_ENTERS_MECHANISM,
        ),
        (
            "modifiers other than the model's features",
            carry_cohort(&effect, &inside, Some(&wrong_modifiers)).unwrap_err(),
            None,
            detail::MODIFIER_SET_MISMATCH,
        ),
        (
            "declaration for other populations",
            carry_cohort(&effect, &inside, Some(&other_populations)).unwrap_err(),
            None,
            detail::SHIFT_DECLARATION_MISMATCH,
        ),
        (
            "cohort of the model's own population",
            carry_cohort(&effect, &same_population, Some(&declared)).unwrap_err(),
            None,
            detail::POPULATION_NOT_DIFFERENT,
        ),
        (
            "no support contract",
            carry_cohort(&linear_effect(false), &inside, Some(&declared)).unwrap_err(),
            None,
            detail::SUPPORT_CONTRACT_ABSENT,
        ),
        (
            "cohort missing a model feature",
            carry_cohort(&effect, &missing_feature, Some(&declared)).unwrap_err(),
            None,
            detail::FEATURE_SCHEMA_MISMATCH,
        ),
        (
            "cohort disjoint from the fitted range",
            carry_cohort(
                &effect,
                &target_cohort(vec![2.0, 3.0], vec![1.0, 1.0], vec![0.5, 0.5]),
                Some(&declared),
            )
            .unwrap_err(),
            Some("transport_support_failure"),
            detail::NO_OVERLAP,
        ),
        (
            "a row outside the fitted range",
            carry_cohort(
                &effect,
                &target_cohort(vec![0.5, 1.5], vec![1.0, 1.0], vec![0.5, 0.5]),
                Some(&declared),
            )
            .unwrap_err(),
            Some("transport_support_failure"),
            detail::OUT_OF_SUPPORT,
        ),
        (
            "weights summing to 1.1",
            carry_cohort(
                &effect,
                &target_cohort(vec![0.5, 0.6], vec![1.0, 1.0], vec![0.5, 0.6]),
                Some(&declared),
            )
            .unwrap_err(),
            Some("invalid_argument"),
            detail::WEIGHTS_NOT_NORMALIZED,
        ),
        (
            "a negative weight",
            carry_cohort(
                &effect,
                &target_cohort(vec![0.5, 0.6], vec![1.0, 1.0], vec![1.5, -0.5]),
                Some(&declared),
            )
            .unwrap_err(),
            Some("invalid_argument"),
            detail::WEIGHTS_INVALID,
        ),
        (
            "a non-finite feature value",
            carry_cohort(&effect, &not_finite, Some(&declared)).unwrap_err(),
            Some("invalid_argument"),
            detail::COHORT_INVALID,
        ),
        (
            "an empty cohort",
            carry_cohort(&effect, &empty, Some(&declared)).unwrap_err(),
            Some("invalid_argument"),
            detail::COHORT_INVALID,
        ),
    ];
    for (case, refusal, code, expected) in cases {
        assert_eq!(refusal.detail, expected, "{case}: detail");
        if let Some(code) = code {
            assert_eq!(refusal.code, code, "{case}: code");
        }
    }

    // A blank model identity is refused before any cohort row is read.
    let blank = refused(
        "blank identity",
        transported_cohort::transport_cohort_effect(
            &effect,
            &effect_features(),
            " ",
            "clinic_a",
            &inside,
            Some(&declared),
            &ExecutionContext::for_tests(5),
        ),
    );
    assert_eq!(blank.detail, detail::MODEL_INVALID);
    assert_eq!(blank.subject, "identity_or_population");
}

/// The carried cohort mean is a weighted sum over rows keyed by name, so listing the cohort's
/// rows in another order, with their weights, and its features in another order carries the
/// same mean and the same per-row contrasts.
#[test]
fn transported_cohort_effect_mean_is_the_same_for_any_row_and_feature_order() {
    let effect = linear_effect(true);
    let declared = shift_declaration();
    let base = target_cohort(vec![0.5, 1.0, 0.0], vec![1.0, 0.0, 2.0], vec![0.5, 0.25, 0.25]);
    let first = admitted("base order", carry_cohort(&effect, &base, Some(&declared)));

    // Rows permuted (2, 0, 1) and the two feature columns listed in the other order.
    let permuted = TargetCohort {
        population_id: "clinic_b".into(),
        row_ids: vec!["r2".into(), "r0".into(), "r1".into()],
        features: vec!["z".into(), "w".into()],
        columns: vec![vec![0.0, 0.5, 1.0], vec![2.0, 1.0, 0.0]],
        weights: vec![0.25, 0.5, 0.25],
    };
    let second = admitted("permuted order", carry_cohort(&effect, &permuted, Some(&declared)));
    assert!(close(first.mean_contrast, second.mean_contrast, 1e-12));
    assert!(close(second.mean_contrast, 1.0, 1e-12));
    // Row r0 has tau 1, r1 has tau 3, r2 has tau -1, listed here as r2, r0, r1.
    assert_eq!(second.row_contrasts, vec![-1.0, 1.0, 3.0]);
}

// -- transported policy, period shift and adaptive trial ----------------------------------------

const INSPECT: usize = 0;
const SHIP: usize = 1;
const HOLD: usize = 2;

fn alarm_model() -> MeasurementModel {
    MeasurementModel {
        model_id: "inspection_alarm".into(),
        route: MeasurementRoute::BinaryMisclassification,
        indicator: MeasurementVariable {
            id: "alarm".into(),
            kind: MeasurementKind::NoisyMisclassified,
            units: "category".into(),
        },
        construct: MeasurementVariable {
            id: "unit_condition".into(),
            kind: MeasurementKind::LatentScientific,
            units: "category".into(),
        },
        binding: MeasurementBinding {
            population_id: "plant_a".into(),
            regime_id: "operations".into(),
            arm: ArmBinding::AllArms,
        },
        structure: ErrorStructure::NonDifferential,
        parameters: MeasurementParameters::Binary {
            rates: vec![BinaryArmRates {
                arm_id: None,
                sensitivity: 0.75,
                specificity: 0.75,
                sensitivity_variance: 0.0,
                specificity_variance: 0.0,
            }],
            min_youden: 0.1,
        },
        representation: RepresentationVersion {
            coordinate_system_id: "alarm_panel".into(),
            version: 1,
        },
        evidence: ParameterEvidence::Declared { declarer: "reliability_engineering".into() },
    }
}

fn commit(label: &str, immediate: [f64; 2]) -> ActionSpec {
    ActionSpec {
        label: label.into(),
        role: ActionRole::Commit,
        utility_cost: 0.0,
        resource_use: 0.0,
        transition: vec![1.0, 0.0, 0.0, 1.0],
        channel: None,
        immediate_utility: immediate.to_vec(),
        delayed: None,
    }
}

/// States `sound` and `faulty`, even odds; `ship` pays +10 / -10, `hold` pays 0; `inspect`
/// raises an alarm with sensitivity and specificity three quarters; horizon two.
fn inspection_model() -> FiniteSequentialModel {
    FiniteSequentialModel {
        label: "inspection".into(),
        population: "plant_a".into(),
        regime: "operations".into(),
        period: "2026".into(),
        state_variable: "unit_condition".into(),
        states: vec!["sound".into(), "faulty".into()],
        initial: vec![0.5, 0.5],
        horizon: 2,
        actions: vec![
            ActionSpec {
                label: "inspect".into(),
                role: ActionRole::Continue,
                utility_cost: 0.0,
                resource_use: 0.0,
                transition: vec![1.0, 0.0, 0.0, 1.0],
                channel: Some(ObservationChannel { measurement: alarm_model() }),
                immediate_utility: vec![0.0, 0.0],
                delayed: None,
            },
            commit("ship", [10.0, -10.0]),
            commit("hold", [0.0, 0.0]),
        ],
        terminal_utility: vec![0.0, 0.0],
        censoring: CensoringRule::Refuse,
        resource_budget: None,
        stopping: Vec::new(),
        support: ActionSupport::everywhere(3),
    }
}

/// Inspect, ship on no alarm, hold on an alarm. With `p = P(faulty)` its value is
/// `7.5 - 10 p`: `2.5` at `p = 0.5`, `-0.5` at `p = 0.8`, `1.5` at `p = 0.6`.
fn inspection_policy() -> ContingentPolicy {
    let after =
        |observation: usize| HistoryKey::from_steps([HistoryStep { action: INSPECT, observation }]);
    ContingentPolicy::new("inspect_then_ship_on_quiet")
        .decide(HistoryKey::root(), INSPECT)
        .decide(after(0), SHIP)
        .decide(after(1), HOLD)
}

fn all_invariant_but_initial(
    model: &FiniteSequentialModel,
) -> Vec<(ModelMechanism, MechanismStatus)> {
    let mut rows = vec![
        (ModelMechanism::InitialState, MechanismStatus::Shifted),
        (ModelMechanism::Utility, MechanismStatus::Invariant),
    ];
    for (action, spec) in model.actions.iter().enumerate() {
        rows.push((ModelMechanism::Transition { action }, MechanismStatus::Invariant));
        if spec.channel.is_some() {
            rows.push((ModelMechanism::Observation { action }, MechanismStatus::Invariant));
        }
    }
    rows
}

fn population_diagram(model: &FiniteSequentialModel) -> PolicyDiagram {
    PolicyDiagram {
        source_population: "plant_a".into(),
        target_population: "plant_b".into(),
        mechanisms: all_invariant_but_initial(model),
    }
}

fn sequential_refusal<T: Debug>(
    what: &str,
    result: Result<T, SequentialEvaluationError>,
    code: &str,
    detail: &str,
) {
    let error = refused(what, result);
    assert_eq!(error.code, code, "{what}: code");
    assert_eq!(error.detail, detail, "{what}: detail");
}

/// A policy is evaluated in another population only under a selection diagram bound to the
/// model's population and the requested target, with a target initial law that is a
/// distribution over the states and agrees with the declared status of the initial-state
/// mechanism; each unmet premise is refused with its named detail.
#[test]
fn transported_policy_evaluation_refuses_each_unmet_premise() {
    use antecedent_core::reason_details::transported_policy as detail;
    let ctx = ExecutionContext::for_tests(5);
    let source = inspection_model();
    let policy = inspection_policy();
    let diagram = population_diagram(&source);
    let law = [0.2, 0.8];
    let base = TransportedPolicyRequest {
        source: &source,
        policy: &policy,
        target_population: "plant_b",
        target_initial: Some(&law),
        diagram: Some(&diagram),
        target_utility: None,
        limits: EvaluationLimits::default(),
    };

    // Control: the value at P(faulty) = 0.8 is 7.5 - 8 = -0.5; the source's own value is 2.5.
    let control =
        admitted("control", transported_constructors::evaluate_transported_policy(&base, &ctx));
    assert!(close(control.target_value, -0.5, 1e-12));
    assert!(close(control.source_value, 2.5, 1e-12));

    sequential_refusal(
        "no diagram",
        transported_constructors::evaluate_transported_policy(
            &TransportedPolicyRequest { diagram: None, ..base },
            &ctx,
        ),
        "transport_missing_evidence",
        detail::SELECTION_DIAGRAM_MISSING,
    );
    sequential_refusal(
        "no target law",
        transported_constructors::evaluate_transported_policy(
            &TransportedPolicyRequest { target_initial: None, ..base },
            &ctx,
        ),
        "transport_missing_evidence",
        detail::TARGET_INITIAL_LAW_MISSING,
    );
    let too_much = [0.5, 0.6];
    sequential_refusal(
        "law summing to 1.1",
        transported_constructors::evaluate_transported_policy(
            &TransportedPolicyRequest { target_initial: Some(&too_much), ..base },
            &ctx,
        ),
        "invalid_argument",
        detail::TARGET_INITIAL_LAW,
    );
    let not_finite = [f64::NAN, 1.0];
    sequential_refusal(
        "non-finite law",
        transported_constructors::evaluate_transported_policy(
            &TransportedPolicyRequest { target_initial: Some(&not_finite), ..base },
            &ctx,
        ),
        "invalid_argument",
        detail::TARGET_INITIAL_LAW,
    );
    sequential_refusal(
        "target is the source",
        transported_constructors::evaluate_transported_policy(
            &TransportedPolicyRequest { target_population: "plant_a", ..base },
            &ctx,
        ),
        "invalid_argument",
        detail::TARGET_IS_SOURCE,
    );
    sequential_refusal(
        "diagram for another target",
        transported_constructors::evaluate_transported_policy(
            &TransportedPolicyRequest { target_population: "plant_c", ..base },
            &ctx,
        ),
        "transport_missing_evidence",
        detail::DIAGRAM_BINDING_MISMATCH,
    );
    // A law that differs from the source's under a diagram that marks the initial state
    // invariant contradicts that declaration.
    let mut invariant_initial = population_diagram(&source);
    for row in &mut invariant_initial.mechanisms {
        if row.0 == ModelMechanism::InitialState {
            row.1 = MechanismStatus::Invariant;
        }
    }
    sequential_refusal(
        "law contradicting an invariant initial state",
        transported_constructors::evaluate_transported_policy(
            &TransportedPolicyRequest { diagram: Some(&invariant_initial), ..base },
            &ctx,
        ),
        "invalid_argument",
        detail::INITIAL_LAW_DECLARED_INVARIANT,
    );
    // The source's own law is consistent with that declaration and is admitted.
    let source_law = [0.5, 0.5];
    let same_law = admitted(
        "source law under an invariant initial state",
        transported_constructors::evaluate_transported_policy(
            &TransportedPolicyRequest {
                diagram: Some(&invariant_initial),
                target_initial: Some(&source_law),
                ..base
            },
            &ctx,
        ),
    );
    assert!(close(same_law.target_value, 2.5, 1e-12));
}

/// The selection diagram is a set of (mechanism, status) declarations; listing them in another
/// order is the same declaration, so the evaluation keeps its value and its identity.
#[test]
fn transported_policy_evaluation_is_the_same_for_any_diagram_order() {
    let ctx = ExecutionContext::for_tests(5);
    let source = inspection_model();
    let policy = inspection_policy();
    let law = [0.2, 0.8];
    let forward = population_diagram(&source);
    let mut reversed = forward.clone();
    reversed.mechanisms.reverse();
    assert_ne!(forward.mechanisms, reversed.mechanisms);
    let request = |diagram: &PolicyDiagram| {
        transported_constructors::evaluate_transported_policy(
            &TransportedPolicyRequest {
                source: &source,
                policy: &policy,
                target_population: "plant_b",
                target_initial: Some(&law),
                diagram: Some(diagram),
                target_utility: None,
                limits: EvaluationLimits::default(),
            },
            &ctx,
        )
    };
    let a = admitted("forward", request(&forward));
    let b = admitted("reversed", request(&reversed));
    assert_eq!(a.identity, b.identity);
    assert_eq!(a.diagram_identity, b.diagram_identity);
    assert_eq!(a.target_value.to_bits(), b.target_value.to_bits());

    // A different target law is a different evaluation.
    let other_law = [0.3, 0.7];
    let moved = admitted(
        "other law",
        transported_constructors::evaluate_transported_policy(
            &TransportedPolicyRequest {
                source: &source,
                policy: &policy,
                target_population: "plant_b",
                target_initial: Some(&other_law),
                diagram: Some(&forward),
                target_utility: None,
                limits: EvaluationLimits::default(),
            },
            &ctx,
        ),
    );
    assert_ne!(moved.identity, a.identity);
}

fn time_invariance(model: &FiniteSequentialModel) -> TimeInvariance {
    TimeInvariance {
        source_period: "2026".into(),
        target_period: "2027".into(),
        horizon: model.horizon,
        mechanisms: all_invariant_but_initial(model),
    }
}

fn period_target(model: &FiniteSequentialModel) -> TemporalTarget {
    TemporalTarget {
        period: "2027".into(),
        horizon: model.horizon,
        alphabet: HistoryAlphabet::of_model(model).unwrap(),
    }
}

/// A policy is evaluated in another period only under a time-invariance declaration bound to
/// the model's period and the target period over one fixed horizon, with a target law that is a
/// distribution and no time-varying mechanism; each unmet premise is refused with its named
/// detail.
#[test]
fn temporal_policy_evaluation_refuses_each_unmet_premise() {
    use antecedent_core::reason_details::temporal_policy_transport as detail;
    let ctx = ExecutionContext::for_tests(5);
    let source = inspection_model();
    let policy = inspection_policy();
    let invariance = time_invariance(&source);
    let target = period_target(&source);
    let law = [0.4, 0.6];
    let base = TemporalPolicyRequest {
        source: &source,
        policy: &policy,
        target: &target,
        target_initial: Some(&law),
        invariance: Some(&invariance),
        limits: EvaluationLimits::default(),
    };

    // Control: at P(faulty) = 0.6 the value is 7.5 - 6 = 1.5; the source period's is 2.5.
    let control =
        admitted("control", transported_constructors::evaluate_temporal_policy(&base, &ctx));
    assert!(close(control.target_value, 1.5, 1e-12));
    assert!(close(control.source_value, 2.5, 1e-12));

    sequential_refusal(
        "no invariance declaration",
        transported_constructors::evaluate_temporal_policy(
            &TemporalPolicyRequest { invariance: None, ..base },
            &ctx,
        ),
        "transport_missing_evidence",
        detail::TIME_INVARIANCE_MISSING,
    );
    sequential_refusal(
        "no target law",
        transported_constructors::evaluate_temporal_policy(
            &TemporalPolicyRequest { target_initial: None, ..base },
            &ctx,
        ),
        "transport_missing_evidence",
        detail::TARGET_INITIAL_LAW_MISSING,
    );
    let too_much = [0.5, 0.6];
    sequential_refusal(
        "law summing to 1.1",
        transported_constructors::evaluate_temporal_policy(
            &TemporalPolicyRequest { target_initial: Some(&too_much), ..base },
            &ctx,
        ),
        "invalid_argument",
        detail::TARGET_INITIAL_LAW,
    );
    let mut own_period = period_target(&source);
    own_period.period = "2026".into();
    sequential_refusal(
        "target period is the model's own",
        transported_constructors::evaluate_temporal_policy(
            &TemporalPolicyRequest { target: &own_period, ..base },
            &ctx,
        ),
        "invalid_argument",
        detail::TARGET_IS_SOURCE,
    );
    let mut longer = period_target(&source);
    longer.horizon += 1;
    sequential_refusal(
        "horizon change",
        transported_constructors::evaluate_temporal_policy(
            &TemporalPolicyRequest { target: &longer, ..base },
            &ctx,
        ),
        "route_not_supported",
        detail::HORIZON_MISMATCH,
    );
    let mut rebound = time_invariance(&source);
    rebound.target_period = "2028".into();
    sequential_refusal(
        "declaration for another period",
        transported_constructors::evaluate_temporal_policy(
            &TemporalPolicyRequest { invariance: Some(&rebound), ..base },
            &ctx,
        ),
        "transport_missing_evidence",
        detail::INVARIANCE_BINDING_MISMATCH,
    );
    let mut varying = time_invariance(&source);
    for row in &mut varying.mechanisms {
        if row.0 == (ModelMechanism::Transition { action: INSPECT }) {
            row.1 = MechanismStatus::Shifted;
        }
    }
    sequential_refusal(
        "time-varying transition",
        transported_constructors::evaluate_temporal_policy(
            &TemporalPolicyRequest { invariance: Some(&varying), ..base },
            &ctx,
        ),
        "transport_missing_evidence",
        detail::MECHANISM_TIME_VARYING,
    );
}

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

/// Eight units, arms `[0, 1, 0, 1, 1, 0, 1, 0]`, outcomes `[1, 0, 1, 1, 0, 0, 1, 1]`, assigned
/// probabilities 1/2 for units 0 to 3, `(0.2, 0.8)` for units 4 and 5 and `(0.4, 0.6)` for
/// units 6 and 7, every outcome available by the final look.
fn adaptive_declaration() -> AdaptiveDesignDeclaration {
    let cell = ProcedureCell {
        assignment: AssignmentFamily::EpsilonGreedy,
        outcome: OutcomeStructure::SingleOutcome,
        monitoring: MonitoringStrategy::FixedInterimLooks,
        stopping: StoppingRuleKind::Efficacy,
    };
    let assigned_arm = vec![0, 1, 0, 1, 1, 0, 1, 0];
    let probabilities = (0..8)
        .map(|unit| match unit {
            4 | 5 => vec![0.2, 0.8],
            6 | 7 => vec![0.4, 0.6],
            _ => vec![0.5, 0.5],
        })
        .collect();
    let available_at_look = (0..8).map(|unit| Some(u32::from(unit >= 4))).collect();
    let outcomes = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0].iter().map(|&y| vec![y]).collect();
    AdaptiveDesignDeclaration {
        label: "trial".to_owned(),
        cell,
        arm_labels: vec!["control".to_owned(), "treatment".to_owned()],
        assigned_arm: assigned_arm.clone(),
        policy_history: Some(vec![
            PolicyEpoch { first_unit: 0, policy_identity: digest(1) },
            PolicyEpoch { first_unit: 4, policy_identity: digest(2) },
        ]),
        assignment_probabilities: Some(probabilities),
        exposure: Some(assigned_arm),
        availability: Some(OutcomeAvailability {
            available_at_look,
            delay: DelayMechanism::Immediate,
        }),
        outcomes,
        interim_analyses: Some(vec![
            InterimAnalysis { units_enrolled: 4, information_fraction: 0.5 },
            InterimAnalysis { units_enrolled: 8, information_fraction: 1.0 },
        ]),
        stopping_rule: Some(StoppingRuleDeclaration {
            kind: StoppingRuleKind::Efficacy,
            spec: StoppingSpec::PosteriorProbabilityBest { threshold: 0.95 },
            ended_by_rule: false,
        }),
        probability_floor: 0.05,
    }
}

fn trial_diagram() -> TrialSelectionDiagram {
    TrialSelectionDiagram {
        source_population: "trial_sites".into(),
        target_population: "clinic_network".into(),
        mechanisms: vec![
            (TrialMechanism::StratumLaw, MechanismStatus::Shifted),
            (TrialMechanism::OutcomeGivenStratumAndArm, MechanismStatus::Invariant),
        ],
    }
}

/// An adaptive trial's arm means transport only with its retained contract, a target stratum
/// law that is a distribution over the declared strata, a selection diagram bound to the
/// trial's population with an invariant outcome mechanism, two distinct arms and one stratum
/// per enrolled unit; each unmet premise is refused with its named detail.
#[test]
fn adaptive_trial_transport_refuses_each_unmet_premise() {
    use antecedent_core::reason_details::adaptive_transport as detail;
    let contract = AdaptiveDesignContract::new(adaptive_declaration()).unwrap();
    let unit_strata: Vec<usize> = (0..8).map(|unit| unit % 2).collect();
    let labels = vec!["mild".to_owned(), "severe".to_owned()];
    let diagram = trial_diagram();
    let law = [0.25, 0.75];
    let base = AdaptiveTransportRequest {
        contract: Some(&contract),
        trial_population: "trial_sites",
        unit_strata: &unit_strata,
        stratum_labels: &labels,
        target_stratum_law: Some(&law),
        diagram: Some(&diagram),
        treatment_arm: 1,
        control_arm: 0,
    };

    // Control. Stratum 0 (units 0, 2, 4, 6): control units 0 and 2 have weights 2, 2 and
    // outcomes 1, 1 so the control mean is 1; treated units 4 and 6 have weights 1.25, 5/3 and
    // outcomes 0, 1 so the treated mean is (5/3) / (35/12) = 4/7. Stratum 1 (units 1, 3, 5, 7):
    // treated units 1 and 3 have weights 2, 2 and outcomes 0, 1 so the mean is 1/2; control
    // units 5 and 7 have weights 5, 2.5 and outcomes 0, 1 so the mean is 1/3. At target law
    // (0.25, 0.75): treated 1/7 + 3/8 = 29/56, control 1/4 + 1/4 = 1/2, contrast 1/56.
    let control = admitted("control", transported_constructors::transport_adaptive_trial(&base));
    assert!(close(control.treatment_mean, 29.0 / 56.0, 1e-12));
    assert!(close(control.control_mean, 0.5, 1e-12));
    assert!(close(control.contrast, 1.0 / 56.0, 1e-12));

    sequential_refusal(
        "no contract",
        transported_constructors::transport_adaptive_trial(&AdaptiveTransportRequest {
            contract: None,
            ..base
        }),
        "adaptive_contract_incomplete",
        detail::ASSIGNMENT_MONITORING_CONTRACT_MISSING,
    );
    sequential_refusal(
        "no target law",
        transported_constructors::transport_adaptive_trial(&AdaptiveTransportRequest {
            target_stratum_law: None,
            ..base
        }),
        "transport_missing_evidence",
        detail::TARGET_STRATUM_LAW_MISSING,
    );
    sequential_refusal(
        "no diagram",
        transported_constructors::transport_adaptive_trial(&AdaptiveTransportRequest {
            diagram: None,
            ..base
        }),
        "transport_missing_evidence",
        detail::SELECTION_DIAGRAM_MISSING,
    );
    let too_much = [0.5, 0.6];
    sequential_refusal(
        "law summing to 1.1",
        transported_constructors::transport_adaptive_trial(&AdaptiveTransportRequest {
            target_stratum_law: Some(&too_much),
            ..base
        }),
        "invalid_argument",
        detail::TARGET_STRATUM_LAW,
    );
    let one_short = [1.0];
    sequential_refusal(
        "law over one stratum of two",
        transported_constructors::transport_adaptive_trial(&AdaptiveTransportRequest {
            target_stratum_law: Some(&one_short),
            ..base
        }),
        "invalid_argument",
        detail::TARGET_STRATUM_LAW,
    );
    sequential_refusal(
        "the same arm twice",
        transported_constructors::transport_adaptive_trial(&AdaptiveTransportRequest {
            control_arm: 1,
            ..base
        }),
        "invalid_argument",
        detail::ARMS,
    );
    sequential_refusal(
        "an arm the trial never had",
        transported_constructors::transport_adaptive_trial(&AdaptiveTransportRequest {
            treatment_arm: 2,
            ..base
        }),
        "invalid_argument",
        detail::ARMS,
    );
    let short_strata = &unit_strata[..7];
    sequential_refusal(
        "a unit without a stratum",
        transported_constructors::transport_adaptive_trial(&AdaptiveTransportRequest {
            unit_strata: short_strata,
            ..base
        }),
        "invalid_argument",
        detail::UNIT_STRATA,
    );
    let mut shifted_outcome = trial_diagram();
    shifted_outcome.mechanisms[1].1 = MechanismStatus::Shifted;
    sequential_refusal(
        "outcome mechanism shifted",
        transported_constructors::transport_adaptive_trial(&AdaptiveTransportRequest {
            diagram: Some(&shifted_outcome),
            ..base
        }),
        "transport_missing_evidence",
        detail::OUTCOME_MECHANISM_NOT_INVARIANT,
    );
    sequential_refusal(
        "diagram for another trial population",
        transported_constructors::transport_adaptive_trial(&AdaptiveTransportRequest {
            trial_population: "other_sites",
            ..base
        }),
        "transport_missing_evidence",
        detail::DIAGRAM_BINDING_MISMATCH,
    );
    let mut to_self = trial_diagram();
    to_self.target_population = "trial_sites".into();
    sequential_refusal(
        "target is the trial's own population",
        transported_constructors::transport_adaptive_trial(&AdaptiveTransportRequest {
            diagram: Some(&to_self),
            ..base
        }),
        "invalid_argument",
        detail::TARGET_IS_SOURCE,
    );
}

// -- transported path-specific counterfactual --------------------------------------------------

fn affine(constant: f64, slopes: &[(&str, f64)]) -> Affine {
    Affine {
        constant,
        covariate_slopes: slopes.iter().map(|(n, s)| ((*n).to_owned(), *s)).collect(),
    }
}

/// `m = 0.5 z + (2 - 0.5 z) a + u_m` and `y = (3 + 0.75 z) a + 4 m + 1.5 z + u_y`.
fn path_model() -> AdditiveLinearScm {
    let m = LinearMechanism {
        intercept: Affine::constant(0.0),
        parents: vec![
            ("z".to_owned(), affine(0.5, &[])),
            ("a".to_owned(), affine(2.0, &[("z", -0.5)])),
        ],
    };
    let y = LinearMechanism {
        intercept: Affine::constant(0.0),
        parents: vec![
            ("a".to_owned(), affine(3.0, &[("z", 0.75)])),
            ("m".to_owned(), affine(4.0, &[])),
            ("z".to_owned(), affine(1.5, &[])),
        ],
    };
    AdditiveLinearScm {
        treatment: "a".to_owned(),
        covariates: vec!["z".to_owned()],
        mechanisms: vec![("m".to_owned(), m), ("y".to_owned(), y)],
    }
}

fn covariate_law(points: &[(f64, f64)]) -> CovariateLaw {
    CovariateLaw {
        points: points.iter().map(|(z, w)| (BTreeMap::from([("z".to_owned(), *z)]), *w)).collect(),
    }
}

fn natural_direct_query() -> PathSpecificQuery {
    PathSpecificQuery {
        outcome: "y".to_owned(),
        treated_value: 2.0,
        control_value: 0.5,
        plus: EdgeAssignment::treated_on(["y"]),
        minus: EdgeAssignment::all_control(),
    }
}

fn declared_premises() -> DeclaredAssumptions {
    DeclaredAssumptions {
        additive_noise: true,
        noise_laws_shared: true,
        cross_world_independence: true,
    }
}

fn evidence_for(roles: &[PopulationRole]) -> BTreeMap<RegimeFactorKey, String> {
    roles
        .iter()
        .map(|&role| {
            (RegimeFactorKey { role, regime: "observational".to_owned() }, "evidence".to_owned())
        })
        .collect()
}

fn selection_on(target: &str) -> PathSpecificSelectionDiagram {
    PathSpecificSelectionDiagram {
        selections: vec![SelectionNode { label: "S".to_owned(), target: target.to_owned() }],
    }
}

type PathOutcome = Result<TransportedPathSpecificResult, Box<TransportedPathSpecificRefusal>>;

struct PathInputs {
    model: AdditiveLinearScm,
    diagram: PathSpecificSelectionDiagram,
    source: CovariateLaw,
    target: CovariateLaw,
    query: PathSpecificQuery,
    assumptions: DeclaredAssumptions,
    factors: BTreeMap<RegimeFactorKey, String>,
}

impl PathInputs {
    fn control() -> Self {
        Self {
            model: path_model(),
            diagram: selection_on("z"),
            source: covariate_law(&[(0.0, 0.4), (1.0, 0.4), (2.0, 0.2)]),
            target: covariate_law(&[(0.0, 0.25), (1.0, 0.75)]),
            query: natural_direct_query(),
            assumptions: declared_premises(),
            factors: evidence_for(&[PopulationRole::Source, PopulationRole::Target]),
        }
    }
}

fn path_outcome(inputs: &PathInputs) -> PathOutcome {
    transported_counterfactual::evaluate_transported_path_specific(&TransportedPathSpecificInput {
        model: &inputs.model,
        diagram: &inputs.diagram,
        source_law: &inputs.source,
        target_law: &inputs.target,
        query: &inputs.query,
        assumptions: inputs.assumptions,
        supplied_factors: &inputs.factors,
    })
}

fn path_refusal(
    what: &str,
    inputs: &PathInputs,
    code: &str,
    detail: &str,
) -> Box<TransportedPathSpecificRefusal> {
    let refusal = refused(what, path_outcome(inputs));
    assert_eq!(refusal.refusal.code, code, "{what}: code");
    assert_eq!(refusal.refusal.detail, detail, "{what}: detail");
    refusal
}

/// The transported path-specific contrast is evaluated only for a well-formed model, query and
/// laws, a selection that points at no unknown variable and no mediator or outcome, the three
/// declared premises, regime evidence for both populations and a target law inside the
/// source's support; each unmet premise is refused with its named detail.
#[test]
fn transported_path_specific_refuses_each_unmet_premise() {
    use antecedent_core::reason_details::transported_counterfactual as detail;

    // Control: NDE(z) = (3 + 0.75 z) * 1.5 = 4.5 + 1.125 z; at target law {0: 0.25, 1: 0.75},
    // E z = 0.75 so 4.5 + 1.125 * 0.75 = 5.34375; at the source law E z = 0.8 so 5.4.
    let control = admitted("control", path_outcome(&PathInputs::control()));
    assert!(close(control.target_contrast, 5.34375, 1e-12));
    assert!(close(control.source_contrast, 5.4, 1e-12));

    // A selection into the outcome mechanism breaks the invariance premise and carries the
    // two-model witness; a selection into an unknown variable is a malformed diagram.
    let mut on_outcome = PathInputs::control();
    on_outcome.diagram = selection_on("y");
    let refusal = path_refusal(
        "selection on the outcome",
        &on_outcome,
        "transport_proven_non_transportable",
        detail::SELECTION_ON_MECHANISM,
    );
    assert!(refusal.witness.is_some());
    let mut unknown = PathInputs::control();
    unknown.diagram = selection_on("q");
    path_refusal(
        "selection on an unknown variable",
        &unknown,
        "invalid_argument",
        detail::INVALID_DIAGRAM,
    );

    // Each premise defaults to undeclared and is named when absent.
    for (premise, expected) in [
        ("additive_noise", detail::NONADDITIVE_MECHANISM),
        ("noise_laws_shared", detail::NOISE_LAW_NOT_SHARED),
        ("cross_world_independence", detail::CROSS_WORLD_INDEPENDENCE_MISSING),
    ] {
        let mut inputs = PathInputs::control();
        match premise {
            "additive_noise" => inputs.assumptions.additive_noise = false,
            "noise_laws_shared" => inputs.assumptions.noise_laws_shared = false,
            _ => inputs.assumptions.cross_world_independence = false,
        }
        let refusal = path_refusal(premise, &inputs, "route_not_supported", expected);
        assert_eq!(refusal.refusal.offending.as_deref(), Some(premise));
    }

    // Both populations need regime evidence.
    let mut no_target = PathInputs::control();
    no_target.factors = evidence_for(&[PopulationRole::Source]);
    let refusal = path_refusal(
        "no target evidence",
        &no_target,
        "transport_missing_evidence",
        detail::FACTOR_MISSING,
    );
    assert_eq!(refusal.missing_factors.len(), 1);
    let mut no_evidence = PathInputs::control();
    no_evidence.factors = BTreeMap::new();
    let refusal = path_refusal(
        "no evidence",
        &no_evidence,
        "transport_missing_evidence",
        detail::FACTOR_MISSING,
    );
    assert_eq!(refusal.missing_factors.len(), 2);

    // A target point the source never observed has no source evidence.
    let mut outside = PathInputs::control();
    outside.target = covariate_law(&[(3.0, 1.0)]);
    path_refusal(
        "target outside the source support",
        &outside,
        "transport_support_failure",
        detail::OVERLAP_FAILURE,
    );

    // Laws are probability laws over the covariates.
    let mut short = PathInputs::control();
    short.target = covariate_law(&[(0.0, 0.25), (1.0, 0.65)]);
    path_refusal("target weights summing to 0.9", &short, "invalid_argument", detail::INVALID_LAW);
    let mut empty = PathInputs::control();
    empty.source = covariate_law(&[]);
    path_refusal("empty source law", &empty, "invalid_argument", detail::INVALID_LAW);
    let mut negative = PathInputs::control();
    negative.target = covariate_law(&[(0.0, 1.25), (1.0, -0.25)]);
    path_refusal("a negative weight", &negative, "invalid_argument", detail::INVALID_LAW);
    let mut not_finite = PathInputs::control();
    not_finite.target = covariate_law(&[(f64::NAN, 1.0)]);
    path_refusal(
        "a non-finite support point",
        &not_finite,
        "invalid_argument",
        detail::INVALID_LAW,
    );

    // The query names a node of the model.
    let mut ghost = PathInputs::control();
    ghost.query.outcome = "ghost".to_owned();
    path_refusal("unknown outcome", &ghost, "invalid_argument", detail::INVALID_QUERY);
}

/// The contrast is a sum over the support points of each law, so listing the points of the
/// source and target laws in another order, and the evidence in another insertion order,
/// leaves both contrasts unchanged.
#[test]
fn transported_path_specific_contrast_is_the_same_for_any_support_order() {
    let base = admitted("base order", path_outcome(&PathInputs::control()));
    let mut reordered = PathInputs::control();
    reordered.source.points.reverse();
    reordered.target.points.reverse();
    reordered.factors = evidence_for(&[PopulationRole::Target, PopulationRole::Source]);
    let moved = admitted("reversed order", path_outcome(&reordered));
    assert!(close(base.target_contrast, moved.target_contrast, 1e-12));
    assert!(close(base.source_contrast, moved.source_contrast, 1e-12));
    assert!(close(moved.target_contrast, 5.34375, 1e-12));

    // The same laws with the target law moved off z = 1 change the answer: mass 0.5 / 0.5 gives
    // E z = 0.5 and 4.5 + 1.125 * 0.5 = 5.0625.
    let mut shifted = PathInputs::control();
    shifted.target = covariate_law(&[(0.0, 0.5), (1.0, 0.5)]);
    assert!(close(admitted("shifted law", path_outcome(&shifted)).target_contrast, 5.0625, 1e-12));
}

// -- linear-Gaussian mechanism transport -------------------------------------------------------

const SOURCE: &str = "source";
const TARGET: &str = "target";
const REGIME: &str = "observational";

fn binding(variable: &str) -> ParentBinding {
    ParentBinding {
        variable: variable.into(),
        units: "u".into(),
        transform: "identity".into(),
        domain: Domain::Real,
    }
}

fn gaussian_descriptor(
    variable: &str,
    population: &str,
    intercept: f64,
    coefficients: &[(&str, f64)],
    shared_with: &str,
) -> MechanismDescriptor {
    MechanismDescriptor {
        variable: variable.into(),
        form: MechanismForm::LinearGaussian {
            intercept,
            sigma: 1.0,
            coefficients: coefficients.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
        },
        parents: coefficients.iter().map(|(p, _)| binding(p)).collect(),
        conditioning_set: coefficients.iter().map(|(p, _)| (*p).to_owned()).collect(),
        output_units: "u".into(),
        output_transform: "identity".into(),
        output_support: Domain::Real,
        context: MechanismContext { population: population.into(), regime: REGIME.into() },
        provenance: MechanismProvenance {
            origin: MechanismOrigin::Fitted,
            artifact_id: format!("fit:{variable}:{population}"),
            evidence_id: format!("data:{variable}:{population}"),
        },
        latents: vec![LatentDependence {
            latent: "u".into(),
            loading: Some(1.0),
            shared_with: vec![shared_with.into()],
        }],
        uncertainty: None,
    }
}

/// `x = 1 + u + e` and `y = 0.5 + 2 x + u + e` fitted in the source, `x = 3 + u + e` refitted in
/// the target, with `u` a shared latent cause, and a selection node into `variable`.
fn mechanism_request(selected: &str) -> MechanismTransportRequest {
    MechanismTransportRequest {
        target: MechanismContext { population: TARGET.into(), regime: REGIME.into() },
        diagram: SelectionDiagramDeclaration {
            source_population: SOURCE.into(),
            target_population: TARGET.into(),
            selection_nodes: vec![SelectionNodeDeclaration {
                name: "S".into(),
                points_into: vec![selected.into()],
            }],
        },
        source_mechanisms: vec![
            gaussian_descriptor("x", SOURCE, 1.0, &[], "y"),
            gaussian_descriptor("y", SOURCE, 0.5, &[("x", 2.0)], "x"),
        ],
        target_mechanisms: vec![gaussian_descriptor("x", TARGET, 3.0, &[], "y")],
        edges: vec![("x".into(), "y".into())],
        invariances: vec![InvarianceDeclaration {
            variable: "y".into(),
            coordinate: ContextCoordinate::Population,
            source: SOURCE.into(),
            target: TARGET.into(),
            assumption_id: "assumption:outcome-mechanism-invariant".into(),
        }],
        dependence: PosteriorDependence::Unknown,
    }
}

fn findings_of(what: &str, request: &MechanismTransportRequest) -> Vec<(&'static str, String)> {
    match refused(what, transported_mechanism::transport_linear_gaussian(request)) {
        CompositionError::Incoherent { findings } => {
            findings.into_iter().map(|f| (f.detail, f.subject)).collect()
        }
        other => panic!("{what}: expected an incoherent composition, got {other:?}"),
    }
}

/// A linear-Gaussian carry names every unmet premise: a selection arrow into a carried
/// mechanism, a diagram for other populations, a mechanism that is not a fitted one in the
/// right population, a duplicate, and a family the route does not execute; the control that
/// selects only the refitted treatment is admitted.
#[test]
fn linear_gaussian_transport_refuses_each_unmet_premise() {
    // Control: the selection node points into the treatment, which is refitted in the target;
    // the outcome mechanism is carried under the declared invariance.
    admitted("control", transported_mechanism::transport_linear_gaussian(&mechanism_request("x")));

    // A selection node into the carried outcome mechanism: not invariant, refit it instead.
    let findings = findings_of("selection into the carried outcome", &mechanism_request("y"));
    assert!(findings.contains(&(DETAIL_SELECTION_INTO_MECHANISM, "y".to_owned())), "{findings:?}");

    let mut wrong_target = mechanism_request("x");
    wrong_target.diagram.target_population = "elsewhere".into();
    let findings = findings_of("diagram to another target", &wrong_target);
    assert!(findings.iter().any(|f| f.0 == DETAIL_DIAGRAM_TARGET_MISMATCH), "{findings:?}");

    let mut wrong_source = mechanism_request("x");
    wrong_source.source_mechanisms[1].context.population = "elsewhere".into();
    let findings = findings_of("carried from another population", &wrong_source);
    assert!(findings.contains(&(DETAIL_DIAGRAM_SOURCE_MISMATCH, "y".to_owned())), "{findings:?}");

    let mut declared = mechanism_request("x");
    declared.source_mechanisms[1].provenance.origin = MechanismOrigin::Declared;
    let findings = findings_of("declared, not fitted", &declared);
    assert!(findings.contains(&(DETAIL_ORIGIN_NOT_FITTED, "y".to_owned())), "{findings:?}");

    let mut duplicate = mechanism_request("x");
    duplicate.source_mechanisms.push(gaussian_descriptor("y", SOURCE, 0.0, &[("x", 1.0)], "x"));
    let findings = findings_of("two source mechanisms for one variable", &duplicate);
    assert!(findings.contains(&(DETAIL_DUPLICATE_MECHANISM, "y".to_owned())), "{findings:?}");

    let mut not_native = mechanism_request("x");
    not_native.target_mechanisms = vec![gaussian_descriptor("x", SOURCE, 3.0, &[], "y")];
    let findings = findings_of("target mechanism fitted in the source", &not_native);
    assert!(findings.contains(&(DETAIL_TARGET_NOT_NATIVE, "x".to_owned())), "{findings:?}");

    let mut tabular = mechanism_request("x");
    tabular.target_mechanisms[0].form = MechanismForm::Tabular {
        levels: vec!["0".into(), "1".into()],
        rows: vec![antecedent_model::compose::TabularRow {
            parent_levels: vec![],
            probabilities: vec![("0".into(), 0.5), ("1".into(), 0.5)],
        }],
    };
    let findings = findings_of("a finite table", &tabular);
    assert!(findings.contains(&(DETAIL_FAMILY_UNSUPPORTED, "x".to_owned())), "{findings:?}");
}

/// The transported model is built from the variables' mechanisms, so listing the source
/// mechanisms in another order keeps the transport identity, while a different refitted number
/// is a different transport.
#[test]
fn linear_gaussian_transport_identity_ignores_listing_order_and_tracks_numbers() {
    let identity = |request: &MechanismTransportRequest| {
        admitted("transport", transported_mechanism::transport_linear_gaussian(request)).identity()
    };
    let forward = mechanism_request("x");
    let mut reversed = mechanism_request("x");
    reversed.source_mechanisms.reverse();
    assert_ne!(forward.source_mechanisms, reversed.source_mechanisms);
    assert_eq!(identity(&forward), identity(&reversed));

    let mut refit = mechanism_request("x");
    refit.target_mechanisms = vec![gaussian_descriptor("x", TARGET, 4.0, &[], "y")];
    assert_ne!(identity(&forward), identity(&refit));
}

// -- typed mechanism fit, refit and transport --------------------------------------------------

type Columns = BTreeMap<String, Vec<f64>>;

fn typed_ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn mechanism_context(population: &str) -> MechanismContext {
    MechanismContext { population: population.into(), regime: "observational".into() }
}

fn mechanism_provenance(population: &str, variable: &str) -> MechanismProvenance {
    MechanismProvenance {
        origin: MechanismOrigin::Fitted,
        artifact_id: format!("fit:{population}:{variable}"),
        evidence_id: format!("evidence:{population}"),
    }
}

fn x_spec() -> MechanismSpec {
    MechanismSpec {
        variable: "x".into(),
        parents: vec![],
        mean: MeanSpec::Polynomial { degree: 1, interactions: false },
        family: ResponseFamily::Gaussian,
    }
}

fn y_spec() -> MechanismSpec {
    MechanismSpec {
        variable: "y".into(),
        parents: vec!["x".into()],
        mean: MeanSpec::Polynomial { degree: 1, interactions: false },
        family: ResponseFamily::Gaussian,
    }
}

fn columns_of(x: &[f64], y: &[f64]) -> Columns {
    let mut columns = Columns::new();
    columns.insert("x".into(), x.to_vec());
    columns.insert("y".into(), y.to_vec());
    columns
}

/// Four rows of `x`: mean 0.5, residual sum of squares 2.25 + 0.25 + 0.25 + 2.25 = 5.
fn four_rows() -> Columns {
    columns_of(&[-1.0, 0.0, 1.0, 2.0], &[0.0, 0.0, 0.0, 0.0])
}

fn four_rows_shifted() -> Columns {
    columns_of(&[2.0, 3.0, 4.0, 5.0], &[0.0, 0.0, 0.0, 0.0])
}

const SIX_X: [f64; 6] = [-1.0, 0.0, 1.0, 2.0, 3.0, 4.0];
const SIX_Y: [f64; 6] = [-1.8, 0.3, 2.1, 3.7, 6.2, 7.8];

fn six_rows() -> Columns {
    columns_of(&SIX_X, &SIX_Y)
}

fn six_rows_shifted(by: f64) -> Columns {
    columns_of(&SIX_X.map(|x| x + by), &SIX_Y)
}

fn fitted(spec: &MechanismSpec, columns: &Columns, population: &str) -> FittedMechanism {
    admitted(
        "fit",
        typed_transported_mechanism::fit_typed_mechanism(
            spec,
            columns,
            mechanism_context(population),
            mechanism_provenance(population, &spec.variable),
            None,
            &typed_ctx(),
        ),
    )
}

fn refitted(source: &FittedMechanism, columns: &Columns, population: &str) -> FittedMechanism {
    admitted(
        "refit",
        typed_transported_mechanism::refit_typed_mechanism_in_target(
            source,
            columns,
            mechanism_context(population),
            mechanism_provenance(population, source.variable()),
            &typed_ctx(),
        ),
    )
}

fn assert_fit_refused<T: Debug>(
    what: &str,
    result: Result<T, antecedent::analysis::mechanism_composition::MechanismCompositionRefusal>,
    code: &str,
    detail: &str,
) {
    let refusal = refused(what, result);
    assert_eq!(refusal.code(), code, "{what}: code");
    assert_eq!(refusal.details(), vec![detail], "{what}: detail");
}

/// A typed mechanism is fitted only from a valid specification and well-formed data: enough
/// rows for its parameters, finite values, the named columns, a response inside its family's
/// support and a design source with the same parents; a refit applies the same rules to the
/// target data. Each violation is refused and the control is fitted.
#[test]
fn typed_mechanism_fit_and_refit_refuse_malformed_specifications_and_data() {
    use antecedent_core::reason_details::typed_mechanism_transport as detail;
    let ctx = typed_ctx();
    let fit = |spec: &MechanismSpec, columns: &Columns| {
        typed_transported_mechanism::fit_typed_mechanism(
            spec,
            columns,
            mechanism_context("source"),
            mechanism_provenance("source", &spec.variable),
            None,
            &ctx,
        )
    };

    // Control: the mean is 0.5, the residual variance 5 / 3 and the variance of the mean
    // (5 / 3) / 4 = 5 / 12.
    let source = admitted("control", fit(&x_spec(), &four_rows()));
    assert_eq!(source.n_obs(), 4);
    assert!(close(source.parameters()[0], 0.5, 1e-12));
    assert!(close(source.covariance()[0], 5.0 / 12.0, 1e-12));

    // Two rows cannot identify the mean and the scale (four rows are the least).
    assert_fit_refused(
        "too few rows",
        fit(&x_spec(), &columns_of(&[0.0, 1.0], &[0.0, 1.0])),
        "mechanism_composition_incoherent",
        detail::FIT_REFUSED,
    );
    assert_fit_refused(
        "a missing column",
        fit(&x_spec(), &Columns::new()),
        "mechanism_composition_incoherent",
        detail::FIT_REFUSED,
    );
    assert_fit_refused(
        "a non-finite value",
        fit(&x_spec(), &columns_of(&[-1.0, 0.0, f64::NAN, 2.0], &[0.0; 4])),
        "mechanism_composition_incoherent",
        detail::FIT_REFUSED,
    );
    let mut zero_degree = x_spec();
    zero_degree.mean = MeanSpec::Polynomial { degree: 0, interactions: false };
    assert_fit_refused(
        "a polynomial degree of zero",
        fit(&zero_degree, &four_rows()),
        "mechanism_composition_incoherent",
        detail::FIT_REFUSED,
    );
    // The degree has no fixed cap: it is charged to the fit work limit. One parent and 40
    // rows cost 40 * (2 + degree)^2 operations a pass, so a limit of 1 000 admits degree 1
    // (360) and refuses degree 6 (2 560).
    {
        let x: Vec<f64> = (0..40).map(|i| f64::from(i) / 10.0 - 2.0).collect();
        let y: Vec<f64> =
            x.iter().enumerate().map(|(i, v)| 0.5 * v + 0.1 * (i as f64).sin()).collect();
        let rows = columns_of(&x, &y);
        let limited = ctx.with_fit_work_limit(1_000);
        let fit_limited = |degree: u8| {
            let mut spec = y_spec();
            spec.mean = MeanSpec::Polynomial { degree, interactions: false };
            antecedent_core::numerical_admission::with_context(&limited, || {
                typed_transported_mechanism::fit_typed_mechanism(
                    &spec,
                    &rows,
                    mechanism_context("source"),
                    mechanism_provenance("source", &spec.variable),
                    None,
                    &limited,
                )
            })
        };
        admitted("a degree within the fit work limit", fit_limited(1));
        assert_fit_refused(
            "a polynomial degree beyond the fit work limit",
            fit_limited(6),
            "mechanism_composition_incoherent",
            detail::FIT_REFUSED,
        );
    }
    let mut own_parent = x_spec();
    own_parent.parents = vec!["x".into()];
    assert_fit_refused(
        "a variable that is its own parent",
        fit(&own_parent, &four_rows()),
        "mechanism_composition_incoherent",
        detail::FIT_REFUSED,
    );
    let mut log_normal = x_spec();
    log_normal.family = ResponseFamily::LogNormal;
    assert_fit_refused(
        "a non-positive response under a log-normal family",
        fit(&log_normal, &four_rows()),
        "mechanism_composition_incoherent",
        detail::FIT_REFUSED,
    );
    // A parent that never varies leaves a singular design.
    assert_fit_refused(
        "a constant parent",
        fit(&y_spec(), &columns_of(&[1.0; 6], &SIX_Y)),
        "mechanism_fit_not_converged",
        detail::FIT_NOT_CONVERGED,
    );
    // A design source must have the parents of the mechanism being fitted.
    assert_fit_refused(
        "a design source with other parents",
        typed_transported_mechanism::fit_typed_mechanism(
            &y_spec(),
            &six_rows(),
            mechanism_context("target"),
            mechanism_provenance("target", "y"),
            Some(&source),
            &ctx,
        ),
        "mechanism_composition_incoherent",
        detail::FIT_REFUSED,
    );

    // The refit applies the source's specification to the target rows: the mean of
    // 2, 3, 4, 5 is 3.5 with the same variance of the mean.
    let refit = |columns: &Columns| {
        typed_transported_mechanism::refit_typed_mechanism_in_target(
            &source,
            columns,
            mechanism_context("target"),
            mechanism_provenance("target", "x"),
            &ctx,
        )
    };
    let moved = admitted("refit control", refit(&four_rows_shifted()));
    assert!(close(moved.parameters()[0], 3.5, 1e-12));
    assert!(close(moved.covariance()[0], 5.0 / 12.0, 1e-12));
    assert_fit_refused(
        "refit with too few rows",
        refit(&columns_of(&[2.0, 3.0], &[0.0, 0.0])),
        "mechanism_composition_incoherent",
        detail::FIT_REFUSED,
    );
    assert_fit_refused(
        "refit without the column",
        refit(&Columns::new()),
        "mechanism_composition_incoherent",
        detail::FIT_REFUSED,
    );
    assert_fit_refused(
        "refit with a non-finite value",
        refit(&columns_of(&[2.0, 3.0, f64::INFINITY, 5.0], &[0.0; 4])),
        "mechanism_composition_incoherent",
        detail::FIT_REFUSED,
    );
}

fn diagram_into(source: &str, target: &str, points_into: &[&str]) -> SelectionDiagramDeclaration {
    SelectionDiagramDeclaration {
        source_population: source.into(),
        target_population: target.into(),
        selection_nodes: vec![SelectionNodeDeclaration {
            name: "S".into(),
            points_into: points_into.iter().map(|s| (*s).to_owned()).collect(),
        }],
    }
}

fn typed_request(
    source: Vec<FittedMechanism>,
    target: Vec<FittedMechanism>,
    points_into: &[&str],
) -> TypedTransportRequest {
    TypedTransportRequest {
        target: mechanism_context("target"),
        diagram: diagram_into("source", "target", points_into),
        source_mechanisms: source,
        target_mechanisms: target,
        invariances: vec![],
        dependence: ParameterDependence::IndependentByDesign {
            justification: "disjoint independently generated samples".into(),
        },
        invariance_level: 0.01,
    }
}

/// A typed carry never makes a shifted mechanism invariant by omission: a selection arrow with
/// no target fit, an arrow into an unknown variable, a level outside `(0, 0.5)`, a diagram for
/// another target, a target fit from the wrong population and a declared invariance the target
/// data reject are each refused with their named detail; the controls are admitted.
#[test]
fn typed_mechanism_transport_refuses_each_unmet_premise() {
    let ctx = typed_ctx();
    let source = fitted(&x_spec(), &four_rows(), "source");
    let shifted = refitted(&source, &four_rows_shifted(), "target");
    let unchanged = refitted(&source, &four_rows(), "target");
    let run = |request: &TypedTransportRequest| {
        typed_transported_mechanism::transport_typed_mechanisms(request, &ctx)
    };

    // Control: a selection arrow into x with a target fit refits x in the target.
    let refit = admitted(
        "shifted with target fit",
        run(&typed_request(vec![source.clone()], vec![shifted.clone()], &["x"])),
    );
    assert!(refit.transported_variables().is_empty());
    assert_eq!(refit.dispositions()[0].role, MechanismRole::NativeInTarget);
    // Control: no arrow and a target fit equal to the source fit carries x and the test of
    // the declared invariance does not reject (the parameter vectors are equal).
    let carried = admitted(
        "invariant with agreeing target fit",
        run(&typed_request(vec![source.clone()], vec![unchanged], &[])),
    );
    assert_eq!(carried.transported_variables(), vec!["x"]);
    let check = carried.dispositions()[0].consistency.expect("a consistency test");
    assert!(!check.rejected);

    // An arrow into x and no target fit would carry x as invariant: refused.
    let refusal = refused(
        "shifted without target fit",
        run(&typed_request(vec![source.clone()], vec![], &["x"])),
    );
    assert_eq!(refusal.code(), "transport_missing_evidence");
    assert_eq!(refusal.details(), vec![DETAIL_SHIFTED_WITHOUT_TARGET_EVIDENCE]);

    let refusal = refused(
        "arrow into a variable nobody produces",
        run(&typed_request(vec![source.clone()], vec![], &["ghost"])),
    );
    assert!(refusal.details().contains(&DETAIL_SELECTION_TARGET_UNKNOWN), "{refusal}");

    for level in [0.0, 0.5, f64::NAN] {
        let mut request = typed_request(vec![source.clone()], vec![], &[]);
        request.invariance_level = level;
        let refusal = refused("invariance level outside (0, 0.5)", run(&request));
        assert!(refusal.details().contains(&DETAIL_INVARIANCE_LEVEL), "{level}: {refusal}");
    }

    let mut wrong_target = typed_request(vec![source.clone()], vec![], &[]);
    wrong_target.diagram = diagram_into("source", "elsewhere", &[]);
    let refusal = refused("diagram to another target", run(&wrong_target));
    assert!(refusal.details().contains(&DETAIL_DIAGRAM_TARGET_MISMATCH), "{refusal}");

    let refusal = refused(
        "target fit from the source population",
        run(&typed_request(vec![source.clone()], vec![source.clone()], &["x"])),
    );
    assert!(refusal.details().contains(&DETAIL_TARGET_NOT_NATIVE), "{refusal}");

    // x declared invariant, target data moved by 3: the Wald statistic of (-3, 0) under the
    // summed covariance diag(2 * 5/12, 2 * 1/6) is 9 / (5/6) = 10.8 on two degrees of freedom,
    // p = exp(-5.4) = 0.0045 < 0.01, so the declaration is rejected.
    let refusal = refused(
        "invariance rejected by target data",
        run(&typed_request(vec![source], vec![shifted], &[])),
    );
    assert_eq!(refusal.code(), "quantity_semantics_mismatch");
    assert_eq!(refusal.details(), vec![DETAIL_INVARIANCE_CONTRADICTED]);
}

/// The transported composition's identity is a function of the declared mechanisms, so listing
/// the source mechanisms in another order keeps it, while a different target fit is a
/// different transport.
#[test]
fn typed_mechanism_transport_identity_ignores_listing_order_and_tracks_target_data() {
    let ctx = typed_ctx();
    let rows = six_rows();
    let source_x = fitted(&x_spec(), &rows, "source");
    let source_y = fitted(&y_spec(), &rows, "source");
    let target_x = refitted(&source_x, &six_rows_shifted(3.0), "target");
    let other_target_x = refitted(&source_x, &six_rows_shifted(4.0), "target");
    let compose = |source: Vec<FittedMechanism>, target: Vec<FittedMechanism>| {
        let composition: TypedTransportedComposition = admitted(
            "transport",
            typed_transported_mechanism::transport_typed_mechanisms(
                &typed_request(source, target, &["x"]),
                &ctx,
            ),
        );
        composition
    };
    let forward = compose(vec![source_x.clone(), source_y.clone()], vec![target_x.clone()]);
    let reversed = compose(vec![source_y.clone(), source_x.clone()], vec![target_x.clone()]);
    assert_eq!(forward.identity_hex(), reversed.identity_hex());
    assert_eq!(forward.receipt().identity, reversed.receipt().identity);
    // x is refitted in the target (selection arrow), y is carried from the source.
    assert_eq!(forward.transported_variables(), vec!["y"]);

    let moved = compose(vec![source_x, source_y], vec![other_target_x]);
    assert_ne!(forward.identity_hex(), moved.identity_hex());
}

fn point_contrast(outcome: &str, interventions: Vec<(String, f64)>) -> MeanContrast {
    MeanContrast { outcome: outcome.into(), arms: vec![ContrastArm { weight: 1.0, interventions }] }
}

/// A transported contrast, its first-order uncertainty and its interval refuse a draw count
/// of zero or beyond the composition work limit, a contrast over an unknown variable or without arms, and an
/// interval level outside `(0, 1)`; the controls are the sample mean 0.5 of four rows, the
/// variance (5 / 3) / 4 = 5 / 12 of that mean and its Wald interval.
#[test]
fn typed_transported_contrast_refuses_what_it_documents() {
    let ctx = typed_ctx();
    let source = fitted(&x_spec(), &four_rows(), "source");
    let request = TypedTransportRequest {
        dependence: ParameterDependence::Unknown,
        ..typed_request(vec![source], vec![], &[])
    };
    let composition: TypedTransportedComposition = admitted(
        "composition",
        typed_transported_mechanism::transport_typed_mechanisms(&request, &ctx),
    );
    let contrast = point_contrast("x", vec![]);

    // Controls.
    let point = admitted("point", composition.mean_contrast(&contrast, 64, &ctx));
    assert!(close(point.value, 0.5, 1e-12));
    let uncertainty =
        admitted("uncertainty", composition.mean_contrast_uncertainty(&contrast, 64, &ctx));
    assert!(close(uncertainty.estimate.value, 0.5, 1e-12));
    assert!(close(uncertainty.variance, 5.0 / 12.0, 1e-8));
    let interval = admitted("interval", composition.interval(&contrast, 64, &ctx, 0.95));
    let half = 1.959_963_984_540_054 * (5.0_f64 / 12.0).sqrt();
    assert!(close(interval.point, 0.5, 1e-12));
    assert!(close(interval.lower, 0.5 - half, 1e-8));
    assert!(close(interval.upper, 0.5 + half, 1e-8));

    // Zero draws, and draws whose work exceeds the context's composition work limit, are
    // outside the budgeted route; the count itself has no fixed cap.
    let request_unsupported =
        antecedent_core::reason_details::mechanism_composition::REQUEST_UNSUPPORTED;
    let small = ctx.with_composition_work_limit(100);
    for (draws, ctx) in [(0, &ctx), (1_000, &small)] {
        for (route, refusal) in [
            ("point", refused("point", composition.mean_contrast(&contrast, draws, ctx))),
            (
                "uncertainty",
                refused(
                    "uncertainty",
                    composition.mean_contrast_uncertainty(&contrast, draws, ctx),
                ),
            ),
            ("interval", refused("interval", composition.interval(&contrast, draws, ctx, 0.95))),
        ] {
            assert_eq!(refusal.code(), "route_not_supported", "{route} at {draws} draws");
            assert_eq!(refusal.details(), vec![request_unsupported], "{route} at {draws} draws");
        }
    }

    // An outcome or intervention the model does not have, and a contrast without arms.
    let unknown_outcome = point_contrast("ghost", vec![]);
    let unknown_intervention = point_contrast("x", vec![("ghost".into(), 1.0)]);
    let no_arms = MeanContrast { outcome: "x".into(), arms: vec![] };
    for (case, bad) in [
        ("unknown outcome", &unknown_outcome),
        ("unknown intervention", &unknown_intervention),
        ("no arms", &no_arms),
    ] {
        let refusal = refused(case, composition.mean_contrast(bad, 64, &ctx));
        assert_eq!(refusal.details(), vec![DETAIL_UNKNOWN_VARIABLE], "{case}");
        let refusal = refused(case, composition.mean_contrast_uncertainty(bad, 64, &ctx));
        assert_eq!(refusal.details(), vec![DETAIL_UNKNOWN_VARIABLE], "{case}");
        let refusal = refused(case, composition.interval(bad, 64, &ctx, 0.95));
        assert_eq!(refusal.details(), vec![DETAIL_UNKNOWN_VARIABLE], "{case}");
    }
    refused(
        "non-finite weight",
        composition.mean_contrast(
            &MeanContrast {
                outcome: "x".into(),
                arms: vec![ContrastArm { weight: f64::NAN, interventions: vec![] }],
            },
            64,
            &ctx,
        ),
    );

    // A level must lie strictly between 0 and 1; a level just inside is admitted.
    for level in [0.0, 1.0, -0.1, 1.5, f64::NAN] {
        let refusal = refused("interval level", composition.interval(&contrast, 64, &ctx, level));
        assert_eq!(refusal.code(), "invalid_argument", "level {level}");
        assert_eq!(
            refusal.details(),
            vec![antecedent_core::reason_details::mechanism_composition::INTERVAL_INVALID],
            "level {level}"
        );
    }
    admitted("level 0.999", composition.interval(&contrast, 64, &ctx, 0.999));
}

// -- sampled counterfactual transport artifact -------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn multinomial(probabilities: &[f64], n: u64, rng: &mut Rng) -> Vec<u64> {
    let mut cumulative = Vec::with_capacity(probabilities.len());
    let mut running = 0.0;
    for p in probabilities {
        running += p;
        cumulative.push(running);
    }
    let last = probabilities.iter().rposition(|p| *p > 0.0).unwrap();
    let mut counts = vec![0u64; probabilities.len()];
    for _ in 0..n {
        let u = rng.unit();
        counts[cumulative.partition_point(|c| *c <= u).min(last)] += 1;
    }
    counts
}

fn table_of(law: &ExactDiscreteLaw, counts: Vec<u64>) -> SampledRegimeCounts {
    SampledRegimeCounts::try_new(SampledRegimeCountsParts {
        population: Arc::from(law.population()),
        regime: law.regime(),
        interventions: law
            .interventions()
            .iter()
            .map(|a| (a.variable, a.value.as_f64().unwrap()))
            .collect(),
        axes: law
            .axes()
            .iter()
            .map(|a| SampledAxis {
                variable: a.variable,
                levels: a.values.iter().map(|v| v.as_f64().unwrap()).collect(),
            })
            .collect(),
        counts,
        snapshot_identity: Arc::from(law.snapshot_identity()),
        design: CountDesign::IndependentUnits,
        structural_zeros: law
            .probabilities()
            .iter()
            .enumerate()
            .filter(|(_, p)| **p == 0.0)
            .map(|(i, _)| i)
            .collect(),
    })
    .unwrap()
}

fn case_named(name: &str) -> Case {
    all_cases().into_iter().find(|c| c.name == name).unwrap()
}

fn derive(case: &Case, target: &Target) -> CounterfactualTransportDerivation {
    let problem = adapter::problem(case);
    let catalog = adapter::catalog(case);
    let sources = adapter::sources(case, &adapter::evidence_controllable(case));
    let query = adapter::query(case, &target.query, sources);
    match identify_counterfactual_transport(
        &problem,
        &query,
        &catalog.catalog,
        COUNTERFACTUAL_TRANSPORT_DEFAULT_LIMITS,
        &ExecutionContext::for_tests(1),
    )
    .unwrap()
    {
        CounterfactualTransportDecision::Identified(d) => *d,
        other => panic!("expected a derivation, got {other:?}"),
    }
}

fn counts_request(
    case: &Case,
    derivation: &CounterfactualTransportDerivation,
    seed: u64,
) -> SampledTransportRequest {
    let adapted = adapter::catalog(case);
    let data = adapter::laws(case, &adapted);
    let mut rng = Rng(seed);
    let tables: Vec<SampledRegimeCounts> = data
        .laws()
        .iter()
        .filter(|law| {
            derivation
                .cited
                .iter()
                .any(|c| c.regime == law.regime() && c.population.as_ref() == law.population())
        })
        .map(|law| table_of(law, multinomial(law.probabilities(), 5_000, &mut rng)))
        .collect();
    SampledTransportRequest {
        tables,
        overlap: OverlapDeclaration::all_independent(),
        unseen_rule: UnseenCellRule::Refuse,
        limits: SampledTransportLimits::default(),
    }
}

struct SealedFixture {
    derivation: CounterfactualTransportDerivation,
    request: SampledTransportRequest,
    wire: Wire,
    other: Wire,
}

/// Two derivations of one case (one per target), the counts of the first and its sealed
/// artifact beside the second's, built once and shared by the cases that read them.
fn sealed() -> &'static SealedFixture {
    static FIXTURE: OnceLock<SealedFixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let case = case_named("nonlinear_mediation_covariate_shift");
        let derivation = derive(&case, &case.targets[0]);
        let other_derivation = derive(&case, &case.targets[1]);
        let request = counts_request(&case, &derivation, 2);
        let ctx = ExecutionContext::for_tests(3);
        let (wire, _) =
            sampled_counterfactual_transport_artifact::sampled_counterfactual_transport_artifact(
                &derivation,
                &request,
                &[],
                &ctx,
            )
            .expect("the sampled artifact seals");
        let (other, _) =
            sampled_counterfactual_transport_artifact::sampled_counterfactual_transport_artifact(
                &other_derivation,
                &counts_request(&case, &other_derivation, 2),
                &[],
                &ctx,
            )
            .expect("the other artifact seals");
        SealedFixture { derivation, request, wire, other }
    })
}

fn consume(
    bytes: &[u8],
) -> Result<
    antecedent_io::sampled_counterfactual_transport_artifact::ConsumedSampledCounterfactualTransport,
    ArtifactError,
>{
    consume_sampled_counterfactual_transport_with_limits(
        bytes,
        &Expected::default(),
        ConsumeLimits::default(),
        &ExecutionContext::for_tests(5),
    )
}

/// Encode a wire without sealing or shape checks, as a tampered file would be.
fn unchecked_bytes(wire: &Wire) -> Vec<u8> {
    antecedent_io::to_cbor(wire).unwrap()
}

fn resealed_bytes(mut wire: Wire, edit: impl FnOnce(&mut Wire)) -> Vec<u8> {
    edit(&mut wire);
    wire.sealed().unwrap().export().unwrap()
}

/// The sealing producer estimates from the stored derivation and the supplied count tables;
/// an empty request, a request without one of the cited tables and two tables for one
/// population, regime and intervention world are refused with a typed error, and the control
/// request seals and replays.
#[test]
fn sampled_counterfactual_transport_artifact_refuses_unusable_counts() {
    let fixture = sealed();
    let ctx = ExecutionContext::for_tests(3);
    let seal = |request: &SampledTransportRequest| {
        sampled_counterfactual_transport_artifact::sampled_counterfactual_transport_artifact(
            &fixture.derivation,
            request,
            &[],
            &ctx,
        )
    };
    admitted("control", seal(&fixture.request));
    consume(&fixture.wire.export().unwrap()).expect("the sealed artifact replays");

    let typed = |what: &str, request: &SampledTransportRequest| {
        let error = refused(what, seal(request));
        assert!(
            matches!(error, ArtifactError::Replay { .. } | ArtifactError::Malformed { .. }),
            "{what}: {error:?}"
        );
    };
    let mut empty = fixture.request.clone();
    empty.tables.clear();
    typed("no count tables", &empty);

    let mut missing = fixture.request.clone();
    missing.tables.remove(0);
    typed("a cited table missing", &missing);

    let mut duplicated = fixture.request.clone();
    let again = duplicated.tables[0].clone();
    duplicated.tables.push(again);
    typed("two tables for one world", &duplicated);
}

/// A consumer holding only the bytes recomputes the estimate, so an edit to the counts, the
/// overlap declaration, the derivation or the version is refused whether or not it was
/// resealed, and an identity retained from another artifact is refused.
#[test]
fn sampled_counterfactual_transport_artifact_refuses_resealed_edits_and_stale_identity() {
    let fixture = sealed();
    let wire = &fixture.wire;
    consume(&wire.export().unwrap()).expect("the unmodified artifact replays");

    let shift_counts = |w: &mut Wire| {
        let counts = &mut w.tables[0].counts;
        let cell = counts.iter().position(|c| *c > 3).unwrap();
        counts[cell] -= 3;
        let next = (cell + 1) % counts.len();
        counts[next] += 3;
    };

    // Counts edited without resealing: the data digest no longer matches.
    let mut edited = wire.clone();
    shift_counts(&mut edited);
    let error = consume(&unchecked_bytes(&edited)).unwrap_err();
    assert!(matches!(error, ArtifactError::DataIdentityMismatch), "{error:?}");

    // Counts edited and resealed: the stored estimate no longer follows from the stored counts.
    let error = consume(&resealed_bytes(wire.clone(), shift_counts)).unwrap_err();
    assert!(matches!(error, ArtifactError::EstimateMismatch { .. }), "{error:?}");

    // An overlap declared unknown is never read as independent.
    let error = consume(&resealed_bytes(wire.clone(), |w| w.overlap.default = "unknown".into()))
        .unwrap_err();
    assert_eq!(error.refusal().0, "sampling_dependence_unknown", "{error:?}");

    // The derivation of another query, resealed.
    assert_ne!(wire.derivation, fixture.other.derivation);
    let error = consume(&resealed_bytes(wire.clone(), |w| {
        w.derivation = fixture.other.derivation.clone();
    }))
    .unwrap_err();
    assert!(matches!(error, ArtifactError::DerivationMismatch(_)), "{error:?}");
    assert_eq!(error.refusal().0, "transport_not_certified");

    // An identity retained from another artifact is not this artifact's.
    let error = consume_sampled_counterfactual_transport_with_limits(
        &wire.export().unwrap(),
        &fixture.other.identity(),
        ConsumeLimits::default(),
        &ExecutionContext::for_tests(5),
    )
    .unwrap_err();
    assert!(matches!(error, ArtifactError::ExpectedIdentityMismatch { .. }), "{error:?}");

    // An unknown version is refused before the payload is read.
    let mut stale = wire.clone();
    stale.version = 2;
    let error = consume(&unchecked_bytes(&stale)).unwrap_err();
    assert!(matches!(error, ArtifactError::UnsupportedVersion { version: 2 }), "{error:?}");
}
