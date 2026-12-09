//! Transport, recovery, measurement-correction and panel-decomposition entries refuse the
//! malformed input their documentation names, and accept the control that differs in that one
//! value.
//!
//! Each case feeds one entry a crafted hostile input (an empty conditioning set, a single
//! source where several are required, overlapping roles, a Youden index at or below its floor,
//! a repeated replacement component, a matched set with constant scores, empty bandwidths) and
//! asserts the typed refusal the entry's `# Errors` section states. Expected values come from
//! the stated rule or a hand count, never from an earlier output.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    deprecated,
    clippy::too_many_lines,
    reason = "the deprecated direct entries are the subject"
)]

use std::fmt::Debug;
use std::sync::Arc;

use antecedent::estimate;
use antecedent::estimate::external_cyclic_fit;
use antecedent::estimate::joint_panel::PanelError;
use antecedent::estimate::joint_panel::decomposition::{self, ChangeComponent};
use antecedent::estimate::measurement::{
    self, ExposureErrorDeclaration, ExposureMeasurement, ImputationData, MeasurementError, RatePair,
};
use antecedent::estimate::nested_markov_binary::{
    self, AdmgDeclaration, FitOptions, NestedMarkovInput, PilotReport, Regime, RegimeCounts,
};
use antecedent::identify::{
    self, ClassicalTransportQuery, ConditionalTransportQuery, CounterfactualTransportProblem,
    CounterfactualTransportQuery, CounterfactualTransportSource, IdentificationError,
    MixedSourceQuery, MzTransportQuery, ObservationRecoveryQuery, PartiallyObserved,
    RECOVERY_DEFAULT_LIMITS, RecoveryDetail, ZTransportSourceSpec,
};
use antecedent::inference;
use antecedent::validate;
use antecedent_core::{
    CausalRng, CounterfactualEvent, CounterfactualEventQuery, DependenceGroup,
    DistributionAvailability, Environment, EvidenceCatalog, EvidenceKind, EvidenceRegime,
    ExecutionContext, ExogenousCoupling, RegimeBinding, RegimeId, RegimeKind, SamplingDesign,
    VariableId, WorldId, WorldSpec,
};
use antecedent_data::{TableView, TabularData};
use antecedent_estimate::nested_markov_binary::NestedMarkovRefusal;
use antecedent_estimate::{
    EstimationError, FactorizedJointConfig, LearnerSpec, LinearSpec, LogisticSpec, RidgeTuning,
};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_identify::{
    ADMG_CONDITIONAL_DEFAULT_LIMITS, COUNTERFACTUAL_TRANSPORT_DEFAULT_LIMITS,
    MIXED_SOURCE_DEFAULT_LIMITS, MZ_TRANSPORT_DEFAULT_LIMITS,
};
use antecedent_learn::{LearnError, PredictionTask, resolve_for};
use antecedent_model::external_mechanism::{
    DerivativeDeclaration, ExternalFeedbackSystem, ExternalFitParameter,
    ExternalMechanismImplementation, ExternalMechanismSpec, MechanismRegistry, SystemEquation,
};
use antecedent_model::nonlinear_equilibrium::{
    Activation, Clamp, Equation, EquilibriumError, RegimeRow,
};
use antecedent_prob::{KernelFamily, TransportError};
use antecedent_stats::measurement_error::{
    BinaryErrorRates, DetectionAdjusted, DetectionData, DetectionDeclaration, DetectionFunction,
    ExposureErrorStructure, ExposureOutcomeCounts, FalsePositiveRate,
};
use antecedent_validate::{MatchedSet, MatchedSetScore, ValidationError};

// -- shared helpers ----------------------------------------------------------------------------

fn v(index: u32) -> VariableId {
    VariableId::from_raw(index)
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn admg(variables: u32, directed: &[(u32, u32)]) -> Admg {
    let mut graph = Admg::with_variables(variables);
    for &(from, to) in directed {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    graph
}

/// The message of an `InvalidInput` refusal; any other outcome fails the test.
fn invalid_input<T: Debug>(what: &str, result: Result<T, IdentificationError>) -> String {
    match result {
        Err(IdentificationError::InvalidInput { message }) => message,
        other => panic!("{what}: expected an InvalidInput refusal, got {other:?}"),
    }
}

fn source_spec(population: &str, controllable: &[u32]) -> ZTransportSourceSpec {
    ZTransportSourceSpec {
        population: Arc::from(population),
        controllable: controllable.iter().map(|&i| v(i)).collect::<Vec<_>>().into(),
        experiment_assignment: Arc::from([]),
        selection_targets: Arc::<[VariableId]>::from([]),
    }
}

// -- ADMG conditional transport ----------------------------------------------------------------

/// A conditional transport query names at least one conditioned coordinate and two distinct
/// non-empty populations; an unconditional query is the classical route. The control `W -> X ->
/// Y` with `W` conditioned is a well-formed query and is decided, not refused.
#[test]
fn s5_admg_conditional_transport_refuses_an_empty_conditioning_set() {
    let diagram =
        SelectionDiagram::try_new(admg(3, &[(0, 1), (1, 2)]), Arc::<[VariableId]>::from([]))
            .unwrap();
    let query = |conditioned: &[u32], source: &str, target: &str| ConditionalTransportQuery {
        base: ClassicalTransportQuery {
            outcomes: Arc::from([v(2)]),
            treatments: Arc::from([v(1)]),
            source: Arc::from(source),
            target: Arc::from(target),
        },
        conditioned_on: conditioned.iter().map(|&i| v(i)).collect::<Vec<_>>().into(),
    };
    let catalog = EvidenceCatalog::empty();

    let message = invalid_input(
        "no conditioned variable",
        identify::decide_admg_conditional_transport(
            &diagram,
            &query(&[], "source", "target"),
            &catalog,
            ADMG_CONDITIONAL_DEFAULT_LIMITS,
            &ctx(),
        ),
    );
    assert!(
        message.starts_with("admg_transport.invalid_query: at least one conditioned variable"),
        "{message}"
    );
    let message = invalid_input(
        "source equals target",
        identify::decide_admg_conditional_transport(
            &diagram,
            &query(&[0], "same", "same"),
            &catalog,
            ADMG_CONDITIONAL_DEFAULT_LIMITS,
            &ctx(),
        ),
    );
    assert!(
        message.starts_with("admg_transport.invalid_query: source and target must be distinct"),
        "{message}"
    );
    let message = invalid_input(
        "a conditioned coordinate repeats an outcome",
        identify::decide_admg_conditional_transport(
            &diagram,
            &query(&[2], "source", "target"),
            &catalog,
            ADMG_CONDITIONAL_DEFAULT_LIMITS,
            &ctx(),
        ),
    );
    assert!(message.starts_with("admg_transport.invalid_query: outcomes, treatments"), "{message}");

    identify::decide_admg_conditional_transport(
        &diagram,
        &query(&[0], "source", "target"),
        &catalog,
        ADMG_CONDITIONAL_DEFAULT_LIMITS,
        &ctx(),
    )
    .expect("the well-formed conditional query is decided");
}

// -- counterfactual transport ------------------------------------------------------------------

/// A counterfactual transport query intervenes only at declared levels and names source
/// populations distinct from the target. The control `0 -> 1` with no confounding identifies
/// from the target's observational law.
#[test]
fn s5_counterfactual_transport_refuses_an_undeclared_level_and_a_repeated_population() {
    let problem = CounterfactualTransportProblem::new(
        &[(v(0), vec![0.0, 1.0]), (v(1), vec![0.0, 1.0])],
        &[(v(0), v(1))],
        &[],
    )
    .unwrap();
    let regime = EvidenceRegime::try_new(
        RegimeId::from_raw(0),
        RegimeKind::Observational,
        EvidenceKind::Available,
        Vec::<VariableId>::new(),
        Vec::<antecedent_core::InterventionAssignment>::new(),
        vec![v(0), v(1)],
        "target",
        DistributionAvailability::Joint,
    )
    .unwrap();
    let catalog = EvidenceCatalog::try_new(
        Vec::<Environment>::new(),
        vec![regime],
        Vec::<RegimeBinding>::new(),
        None,
    )
    .unwrap();
    let query = |level: f64, sources: Vec<CounterfactualTransportSource>| {
        let event = CounterfactualEventQuery::new(
            vec![WorldSpec::new([(v(0), level)], []).unwrap()],
            ExogenousCoupling::SharedLatentExogenous,
            [CounterfactualEvent::new(WorldId::new(0), v(1), 1.0).unwrap()],
            [],
        )
        .unwrap();
        CounterfactualTransportQuery { event, target: Arc::from("target"), sources: sources.into() }
    };

    let message = invalid_input(
        "undeclared level",
        identify::identify_counterfactual_transport(
            &problem,
            &query(7.0, vec![]),
            &catalog,
            COUNTERFACTUAL_TRANSPORT_DEFAULT_LIMITS,
            &ctx(),
        ),
    );
    assert!(message.starts_with("counterfactual_transport.invalid_query: "), "{message}");
    assert!(message.contains("not a declared level"), "{message}");

    let repeated = CounterfactualTransportSource {
        population: Arc::from("target"),
        selection_targets: Arc::<[VariableId]>::from([]),
        controllable: Arc::<[VariableId]>::from([]),
    };
    let message = invalid_input(
        "a source that is the target",
        identify::identify_counterfactual_transport(
            &problem,
            &query(1.0, vec![repeated]),
            &catalog,
            COUNTERFACTUAL_TRANSPORT_DEFAULT_LIMITS,
            &ctx(),
        ),
    );
    assert!(message.starts_with("counterfactual_transport.invalid_query: "), "{message}");
    assert!(message.contains("source populations must be distinct"), "{message}");

    let decision = identify::identify_counterfactual_transport(
        &problem,
        &query(1.0, vec![]),
        &catalog,
        COUNTERFACTUAL_TRANSPORT_DEFAULT_LIMITS,
        &ctx(),
    )
    .expect("the declared level is accepted");
    assert!(decision.derivation().is_some(), "{decision:?}");
}

// -- mz-transport ------------------------------------------------------------------------------

/// The multi-source limited-experiment route needs at least two distinct sources; one source is
/// the single-source route and two sources of one population are not distinct. The control with
/// two distinct sources and the target's observational regime is identified from the target alone.
#[test]
fn s5_mz_transport_identification_refuses_a_single_source() {
    let graph = admg(2, &[(0, 1)]);
    let query = |sources: Vec<ZTransportSourceSpec>| MzTransportQuery {
        outcomes: Arc::from([v(1)]),
        treatments: Arc::from([v(0)]),
        target: Arc::from("target"),
        sources: sources.into(),
    };
    let catalog = EvidenceCatalog::empty();

    let message = invalid_input(
        "one source",
        identify::decide_mz_transport(
            &graph,
            &query(vec![source_spec("alpha", &[0])]),
            &catalog,
            MZ_TRANSPORT_DEFAULT_LIMITS,
            &ctx(),
        ),
    );
    assert!(message.starts_with("mz_transport.invalid_query: at least two sources"), "{message}");
    let message = invalid_input(
        "one population twice",
        identify::decide_mz_transport(
            &graph,
            &query(vec![source_spec("alpha", &[0]), source_spec("alpha", &[0])]),
            &catalog,
            MZ_TRANSPORT_DEFAULT_LIMITS,
            &ctx(),
        ),
    );
    assert!(
        message.starts_with("mz_transport.invalid_query: source populations must be distinct"),
        "{message}"
    );
    let message = invalid_input(
        "a source without a controllable variable",
        identify::decide_mz_transport(
            &graph,
            &query(vec![source_spec("alpha", &[0]), source_spec("beta", &[])]),
            &catalog,
            MZ_TRANSPORT_DEFAULT_LIMITS,
            &ctx(),
        ),
    );
    assert!(
        message.starts_with("mz_transport.invalid_query: every source declares at least one"),
        "{message}"
    );

    // The unconfounded effect is identified from the target's observational regime alone, so the
    // control cites exactly that regime and uses no source.
    let observational = EvidenceRegime::try_new(
        RegimeId::from_raw(0),
        RegimeKind::Observational,
        EvidenceKind::Available,
        Vec::<VariableId>::new(),
        [],
        vec![v(0), v(1)],
        "target",
        DistributionAvailability::Joint,
    )
    .unwrap();
    let binding = RegimeBinding {
        dataset_identity: None,
        regime: observational.id,
        snapshot_identity: Arc::from("target-snapshot"),
        schema_names: Arc::from([]),
        sampling: SamplingDesign::Independent,
        weights: None,
        dependence: DependenceGroup::IndependentStudies,
    };
    let observed_catalog =
        EvidenceCatalog::try_new([], vec![observational], vec![binding], None).unwrap();
    let decision = identify::decide_mz_transport(
        &graph,
        &query(vec![source_spec("alpha", &[0]), source_spec("beta", &[0])]),
        &observed_catalog,
        MZ_TRANSPORT_DEFAULT_LIMITS,
        &ctx(),
    )
    .expect("two distinct sources are decided");
    let identify::MzTransportDecision::Identified { derivation, cited } = decision else {
        panic!("expected an identified decision, got {decision:?}");
    };
    assert_eq!(derivation.route(), &identify::MzTransportRoute::TargetOnly);
    assert_eq!(&*cited, [RegimeId::from_raw(0)]);
}

/// Two well-formed sources with no evidence at all: the target-only formula `P(Y | X)` is
/// identified but nothing binds it, and the combined search finds the same formula citing no
/// source. The decision is the missing target observational joint, not an invalid derivation, on
/// the two- and three-variable chains, with and without selection targets.
#[test]
fn s5_mz_transport_empty_catalog_is_missing_target_evidence() {
    for (variables, selection) in [(2, &[][..]), (2, &[1][..]), (3, &[][..]), (3, &[2][..])] {
        let directed = (0..variables - 1).map(|a| (a, a + 1)).collect::<Vec<_>>();
        let graph = admg(variables, &directed);
        let mut alpha = source_spec("alpha", &[0]);
        alpha.selection_targets = selection.iter().map(|&i| v(i)).collect::<Vec<_>>().into();
        let query = MzTransportQuery {
            outcomes: Arc::from([v(variables - 1)]),
            treatments: Arc::from([v(0)]),
            target: Arc::from("target"),
            sources: vec![alpha, source_spec("beta", &[0])].into(),
        };
        let decision = identify::decide_mz_transport(
            &graph,
            &query,
            &EvidenceCatalog::empty(),
            MZ_TRANSPORT_DEFAULT_LIMITS,
            &ctx(),
        )
        .unwrap_or_else(|error| {
            panic!("{variables} variables, selection {selection:?}: refused with {error:?}")
        });
        let identify::MzTransportDecision::MissingEvidence { derivation: Some(derivation), detail } =
            &decision
        else {
            panic!("{variables} variables, selection {selection:?}: {decision:?}");
        };
        assert_eq!(derivation.route(), &identify::MzTransportRoute::TargetOnly);
        assert_eq!(detail, "z_transport.missing_evidence: target joint factor under []");
        assert_eq!(decision.reason_code(), Some("transport_missing_evidence"));
    }
}

// -- mixed-source ------------------------------------------------------------------------------

/// A mixed-source query has non-empty, distinct outcome and treatment variables of the graph,
/// and sources distinct from the target. The control with the treatment `0` and outcome `1` is
/// decided.
#[test]
fn s5_mixed_source_identification_refuses_overlapping_roles() {
    let graph = admg(2, &[(0, 1)]);
    let query = |outcomes: &[u32], treatments: &[u32], sources: Vec<ZTransportSourceSpec>| {
        MixedSourceQuery {
            outcomes: outcomes.iter().map(|&i| v(i)).collect::<Vec<_>>().into(),
            treatments: treatments.iter().map(|&i| v(i)).collect::<Vec<_>>().into(),
            target: Arc::from("target"),
            sources: sources.into(),
        }
    };
    let catalog = EvidenceCatalog::empty();

    let message = invalid_input(
        "the outcome is also the treatment",
        identify::decide_mixed_source(
            &graph,
            &query(&[1], &[1], vec![]),
            &catalog,
            MIXED_SOURCE_DEFAULT_LIMITS,
            &ctx(),
        ),
    );
    assert!(
        message.starts_with("mixed_search.invalid_query: outcomes and treatments must be disjoint"),
        "{message}"
    );
    let message = invalid_input(
        "an outcome outside the graph",
        identify::decide_mixed_source(
            &graph,
            &query(&[9], &[0], vec![]),
            &catalog,
            MIXED_SOURCE_DEFAULT_LIMITS,
            &ctx(),
        ),
    );
    assert!(message.starts_with("mixed_search.invalid_query: "), "{message}");
    let message = invalid_input(
        "a source that is the target",
        identify::decide_mixed_source(
            &graph,
            &query(&[1], &[0], vec![source_spec("target", &[0])]),
            &catalog,
            MIXED_SOURCE_DEFAULT_LIMITS,
            &ctx(),
        ),
    );
    assert!(
        message.starts_with("mixed_search.invalid_query: source populations must be distinct"),
        "{message}"
    );

    identify::decide_mixed_source(
        &graph,
        &query(&[1], &[0], vec![]),
        &catalog,
        MIXED_SOURCE_DEFAULT_LIMITS,
        &ctx(),
    )
    .expect("disjoint roles are decided");
}

// -- observation recovery ----------------------------------------------------------------------

/// Recovery needs a named population and at least one partially observed variable, every graph
/// node in exactly one role, and the named observed law in the catalog. The control graph
/// `X -> X*`, `R -> X*` passes the role and class checks and stops at the absent margin with the
/// margin's own reason, not a malformed-query one.
#[test]
fn s5_observation_recovery_refuses_malformed_roles_and_a_missing_margin() {
    let graph = admg(3, &[(0, 2), (1, 2)]);
    let partial = PartiallyObserved { variable: v(0), response: v(1), proxy: v(2) };
    let query = |population: &str, partially: &[PartiallyObserved], fully: &[u32]| {
        ObservationRecoveryQuery {
            population: Arc::from(population),
            observed_regime: RegimeId::from_raw(0),
            partially_observed: partially.to_vec().into(),
            fully_observed: fully.iter().map(|&i| v(i)).collect::<Vec<_>>().into(),
        }
    };
    let catalog = EvidenceCatalog::empty();
    let decide_on = |graph: &Admg, query: &ObservationRecoveryQuery| {
        match identify::decide_observation_recovery(
            graph,
            query,
            &catalog,
            None,
            RECOVERY_DEFAULT_LIMITS,
            &ctx(),
        ) {
            Err(error) => error,
            Ok(_) => panic!("the recovery was decided over an empty catalog"),
        }
    };
    let decide = |query: &ObservationRecoveryQuery| decide_on(&graph, query);

    // No partially observed variable.
    let error = decide(&query("pop", &[], &[0, 1, 2]));
    assert_eq!(error.detail, RecoveryDetail::InvalidQuery, "{}", error.message);
    assert_eq!(error.detail.detail(), "recovery.invalid_query");
    // An unnamed population.
    let error = decide(&query("  ", &[partial], &[]));
    assert_eq!(error.detail, RecoveryDetail::InvalidQuery, "{}", error.message);
    // A graph node left without a role.
    let wider = admg(4, &[(0, 2), (1, 2)]);
    let error = decide_on(&wider, &query("pop", &[partial], &[]));
    assert_eq!(error.detail, RecoveryDetail::InvalidQuery, "{}", error.message);
    assert!(error.message.contains("exactly one declared role"), "{}", error.message);
    // A node declared in two roles.
    let error = decide(&query("pop", &[partial], &[0]));
    assert_eq!(error.detail, RecoveryDetail::InvalidQuery, "{}", error.message);
    assert!(error.message.contains("two roles"), "{}", error.message);
    // A node that is not in the graph.
    let error = decide(&query("pop", &[partial], &[9]));
    assert_eq!(error.detail, RecoveryDetail::InvalidQuery, "{}", error.message);
    assert!(error.message.contains("not an m-graph node"), "{}", error.message);

    // The control: a complete role set over a conforming graph reaches the catalog, which has
    // no observed law of the named regime.
    let error = decide(&query("pop", &[partial], &[]));
    assert_eq!(error.detail, RecoveryDetail::MissingMargin, "{}", error.message);
}

// -- bounded binary nested-Markov pilot --------------------------------------------------------

fn pilot_refusal(
    what: &str,
    result: Result<PilotReport, Box<NestedMarkovRefusal>>,
    code: &str,
    detail: &str,
) {
    let refusal = result.expect_err(what);
    let (got_code, message) = refusal.error.coded_refusal().expect("a coded refusal");
    assert_eq!(got_code, code, "{what}");
    assert_eq!(message.detail(), Some(detail), "{what}");
}

/// The pilot is scoped to its selected graph and one observational 2x2x2x2 table of finite
/// non-negative counts. A uniform table is the exact law of the independence model, so the
/// control returns `1/16` per cell and `P(X1 = 0) = 1/2`.
#[test]
fn s5_binary_nested_markov_pilot_refuses_tables_outside_the_pilot_scope() {
    let ctx = ctx();
    let table = |graph: AdmgDeclaration, cells: Vec<f64>| NestedMarkovInput {
        graph,
        regimes: vec![RegimeCounts {
            regime: Regime::Observational,
            levels: vec![2, 2, 2, 2],
            cells,
        }],
    };
    let uniform = || vec![10.0; 16];
    let options = FitOptions::default();

    pilot_refusal(
        "no regime",
        nested_markov_binary::published_nested_markov_pilot(
            &NestedMarkovInput { graph: AdmgDeclaration::selected(), regimes: vec![] },
            &options,
            &ctx,
        ),
        "route_not_supported",
        "nested_markov.outside_binary_scope",
    );
    let mut other_graph = AdmgDeclaration::selected();
    other_graph.bidirected.clear();
    pilot_refusal(
        "a graph other than the selected one",
        nested_markov_binary::published_nested_markov_pilot(
            &table(other_graph, uniform()),
            &options,
            &ctx,
        ),
        "route_not_supported",
        "nested_markov.outside_binary_scope",
    );
    pilot_refusal(
        "fifteen cells",
        nested_markov_binary::published_nested_markov_pilot(
            &table(AdmgDeclaration::selected(), vec![10.0; 15]),
            &options,
            &ctx,
        ),
        "route_not_supported",
        "nested_markov.outside_binary_scope",
    );
    let mut negative = uniform();
    negative[3] = -1.0;
    pilot_refusal(
        "a negative count",
        nested_markov_binary::published_nested_markov_pilot(
            &table(AdmgDeclaration::selected(), negative),
            &options,
            &ctx,
        ),
        "invalid_argument",
        "nested_markov.invalid_counts",
    );
    let mut not_a_number = uniform();
    not_a_number[0] = f64::NAN;
    pilot_refusal(
        "a count that is not a number",
        nested_markov_binary::published_nested_markov_pilot(
            &table(AdmgDeclaration::selected(), not_a_number),
            &options,
            &ctx,
        ),
        "invalid_argument",
        "nested_markov.invalid_counts",
    );
    pilot_refusal(
        "an all-zero table",
        nested_markov_binary::published_nested_markov_pilot(
            &table(AdmgDeclaration::selected(), vec![0.0; 16]),
            &options,
            &ctx,
        ),
        "invalid_argument",
        "nested_markov.invalid_counts",
    );

    let report = nested_markov_binary::published_nested_markov_pilot(
        &table(AdmgDeclaration::selected(), uniform()),
        &options,
        &ctx,
    )
    .expect("the uniform table is inside the pilot scope");
    for (cell, probability) in report.fit.cells.iter().enumerate() {
        assert!((probability - 1.0 / 16.0).abs() <= 1e-9, "cell {cell}: {probability}");
    }
    assert!((report.fit.parameters.a - 0.5).abs() <= 1e-9, "{}", report.fit.parameters.a);
}

// -- measurement corrections -------------------------------------------------------------------

fn measurement_refusal<T: Debug>(
    what: &str,
    result: Result<T, MeasurementError>,
    code: &str,
    detail: &str,
) {
    let error = result.expect_err(what);
    assert_eq!(error.code, code, "{what}: {error}");
    assert_eq!(error.detail, detail, "{what}: {error}");
}

const NOT_IDENTIFIED: &str = "measurement_not_identified";
const YOUDEN_TOO_SMALL: &str = "measurement_model.youden_too_small";
const INVALID_ARGUMENT: &str = "invalid_argument";
const INPUT_INVALID: &str = "measurement_model.input_invalid";

fn rates(sensitivity: f64, specificity: f64) -> BinaryErrorRates {
    BinaryErrorRates::new(sensitivity, specificity, 0.0, 0.0).unwrap()
}

/// Rates whose Youden index is at or below the declared floor are not identified, and counts
/// that exceed their stratum are malformed. With cases at sensitivity 0.9 and specificity 0.8
/// and controls at 0.7 and 0.95, the recorded shares 0.48 and 0.18 invert to the true shares
/// `(0.48 + 0.8 - 1) / 0.7 = 0.4` and `(0.18 + 0.95 - 1) / 0.65 = 0.2`, an odds ratio of
/// `(0.4 / 0.6) / (0.2 / 0.8) = 8 / 3`.
#[test]
fn s5_exposure_misclassification_refuses_weak_rates_and_impossible_counts() {
    let counts = ExposureOutcomeCounts {
        exposed_cases: 480,
        cases: 1000,
        exposed_controls: 180,
        controls: 1000,
    };
    let structure =
        ExposureErrorStructure::ByOutcome { controls: rates(0.7, 0.95), cases: rates(0.9, 0.8) };

    // Controls at Youden 0.05, under the floor of 0.1.
    let weak =
        ExposureErrorStructure::ByOutcome { controls: rates(0.55, 0.5), cases: rates(0.9, 0.8) };
    measurement_refusal(
        "a weak control stratum",
        measurement::correct_exposure_misclassification(&counts, &weak, 0.1, &ctx()),
        NOT_IDENTIFIED,
        YOUDEN_TOO_SMALL,
    );
    // More exposed cases than cases.
    let impossible = ExposureOutcomeCounts { exposed_cases: 1001, ..counts };
    measurement_refusal(
        "more exposed than the stratum",
        measurement::correct_exposure_misclassification(&impossible, &structure, 0.1, &ctx()),
        INVALID_ARGUMENT,
        INPUT_INVALID,
    );
    // An empty stratum.
    let empty = ExposureOutcomeCounts { exposed_controls: 0, controls: 0, ..counts };
    measurement_refusal(
        "an empty stratum",
        measurement::correct_exposure_misclassification(&empty, &structure, 0.1, &ctx()),
        INVALID_ARGUMENT,
        INPUT_INVALID,
    );

    let corrected =
        measurement::correct_exposure_misclassification(&counts, &structure, 0.1, &ctx())
            .expect("rates above the floor are identified");
    let association = corrected.association;
    assert!((association.prevalence_cases - 0.4).abs() <= 1e-12, "{association:?}");
    assert!((association.prevalence_controls - 0.2).abs() <= 1e-12, "{association:?}");
    assert!((association.odds_ratio - 8.0 / 3.0).abs() <= 1e-12, "{association:?}");
    assert!(association.differential);
}

/// A detection function whose mean net of false positives is at or below the floor does not
/// identify the prevalence, and detections and covariates must align. With every unit detected
/// at probability one half and no false positives, 4 detections of 10 invert to a prevalence of
/// `4 / (10 * 0.5) = 0.8`.
#[test]
fn s5_detection_dependent_prevalence_refuses_weak_detection_and_ragged_data() {
    let detected: Vec<bool> = (0..10).map(|i| i < 4).collect();
    let covariate: Vec<f64> = (0..10).map(f64::from).collect();
    let flat = |value: f64| {
        DetectionDeclaration::Full(DetectionFunction::Table {
            knots: vec![0.0, 9.0],
            values: vec![value, value],
        })
    };
    let data = DetectionData { detected: &detected, covariate: &covariate };

    measurement_refusal(
        "mean detection under the floor",
        measurement::correct_detection_dependent_prevalence(
            &data,
            &flat(0.05),
            &FalsePositiveRate::NONE,
            0.1,
            &ctx(),
        ),
        NOT_IDENTIFIED,
        YOUDEN_TOO_SMALL,
    );
    let short = DetectionData { detected: &detected, covariate: &covariate[..9] };
    measurement_refusal(
        "a covariate shorter than the detections",
        measurement::correct_detection_dependent_prevalence(
            &short,
            &flat(0.5),
            &FalsePositiveRate::NONE,
            0.1,
            &ctx(),
        ),
        INVALID_ARGUMENT,
        INPUT_INVALID,
    );
    measurement_refusal(
        "a false-positive rate of one",
        measurement::correct_detection_dependent_prevalence(
            &data,
            &flat(0.5),
            &FalsePositiveRate { rate: 1.0, variance: 0.0 },
            0.1,
            &ctx(),
        ),
        INVALID_ARGUMENT,
        INPUT_INVALID,
    );

    let corrected = measurement::correct_detection_dependent_prevalence(
        &data,
        &flat(0.5),
        &FalsePositiveRate::NONE,
        0.1,
        &ctx(),
    )
    .expect("a detection above the floor identifies the prevalence");
    let DetectionAdjusted::Point(point) = corrected.adjusted else {
        panic!("a fully declared function point-identifies the prevalence");
    };
    assert_eq!(point.units, 10);
    assert!((point.observed_rate - 0.4).abs() <= 1e-12, "{point:?}");
    assert!((point.prevalence - 0.8).abs() <= 1e-12, "{point:?}");
    assert!(!point.outside_unit_interval);
    assert!(corrected.estimate.is_some(), "a point carries its estimate record");
}

/// Imputation needs at least two draws and twenty units, an identified declaration, and an
/// outcome that is `0/1` when the error is declared by outcome level. The control declares soft
/// probabilities for twenty units and returns two draws of twenty units, each level 0 or 1.
#[test]
fn s5_measured_exposure_imputation_refuses_few_draws_and_weak_rates() {
    let outcome: Vec<f64> = (0..20).map(|i| f64::from(i % 2)).collect();
    let data = ImputationData { outcome: &outcome, covariates: &[], covariate_count: 0 };
    let soft = ExposureMeasurement::Soft { probability: vec![0.5; 20] };

    measurement_refusal(
        "one draw",
        measurement::impute_exposure(&soft, &data, 1, 7, &ctx()),
        INVALID_ARGUMENT,
        INPUT_INVALID,
    );
    let short = ImputationData { outcome: &outcome[..19], covariates: &[], covariate_count: 0 };
    measurement_refusal(
        "nineteen units",
        measurement::impute_exposure(&soft, &short, 2, 7, &ctx()),
        INVALID_ARGUMENT,
        INPUT_INVALID,
    );
    let recorded: Vec<bool> = (0..20).map(|i| i % 3 == 0).collect();
    let weak = ExposureMeasurement::Misclassified {
        recorded: recorded.clone(),
        error: ExposureErrorDeclaration::Shared(RatePair::declared(0.55, 0.5, 0.0, 0.0).unwrap()),
        min_youden: 0.1,
    };
    measurement_refusal(
        "a Youden index under the floor",
        measurement::impute_exposure(&weak, &data, 2, 7, &ctx()),
        NOT_IDENTIFIED,
        YOUDEN_TOO_SMALL,
    );
    let by_outcome = ExposureMeasurement::Misclassified {
        recorded,
        error: ExposureErrorDeclaration::ByOutcome {
            cases: RatePair::declared(0.9, 0.8, 0.0, 0.0).unwrap(),
            controls: RatePair::declared(0.7, 0.95, 0.0, 0.0).unwrap(),
        },
        min_youden: 0.1,
    };
    let continuous: Vec<f64> = (0..20).map(|i| 0.1 * f64::from(i)).collect();
    let continuous_data =
        ImputationData { outcome: &continuous, covariates: &[], covariate_count: 0 };
    measurement_refusal(
        "an error by outcome level with a continuous outcome",
        measurement::impute_exposure(&by_outcome, &continuous_data, 2, 7, &ctx()),
        "route_not_supported",
        antecedent_core::reason_details::measurement_model::BINARY_OUTCOME_CONTINUOUS_ERROR,
    );
    let mismatched = ExposureMeasurement::Soft { probability: vec![0.5; 19] };
    measurement_refusal(
        "a declaration of another length than the outcome",
        measurement::impute_exposure(&mismatched, &data, 2, 7, &ctx()),
        INVALID_ARGUMENT,
        INPUT_INVALID,
    );

    let draws = measurement::impute_exposure(&soft, &data, 2, 7, &ctx())
        .expect("twenty units and two draws are imputed");
    assert_eq!((draws.rows, draws.draw_count, draws.levels), (20, 2, 2));
    assert_eq!(draws.kind, "soft_exposure");
    assert_eq!(draws.draws.len(), 40);
    assert!(
        draws.draws.iter().all(|level| *level == 0.0 || level.to_bits() == 1.0_f64.to_bits()),
        "{:?}",
        draws.draws
    );
    assert_eq!(draws.probability.len(), 20);
    assert!(draws.probability.iter().all(|p| (0.0..=1.0).contains(p)), "{:?}", draws.probability);
}

// -- external feedback fit ---------------------------------------------------------------------

/// `p0 * tanh(x)`: a saturating response with a global slope bound of `|p0|` at most 0.9.
struct Saturating {
    spec: ExternalMechanismSpec,
}

const SATURATING_CONTENT: &[u8] = b"lab/saturating v1: p0 * tanh(x)";

impl Saturating {
    fn new() -> Arc<Self> {
        let mut spec = ExternalMechanismSpec::for_content(
            "lab/saturating",
            "1",
            SATURATING_CONTENT,
            vec![1],
            vec!["gain".into()],
            DerivativeDeclaration::Analytic,
        );
        spec.input_lipschitz = Some(vec![0.9]);
        Arc::new(Self { spec })
    }
}

impl ExternalMechanismImplementation for Saturating {
    fn spec(&self) -> ExternalMechanismSpec {
        self.spec.clone()
    }

    fn content(&self) -> &[u8] {
        SATURATING_CONTENT
    }

    fn value(&self, inputs: &[f64], parameters: &[f64]) -> Result<f64, EquilibriumError> {
        Ok(parameters[0] * inputs[0].tanh())
    }

    fn input_gradient(
        &self,
        inputs: &[f64],
        parameters: &[f64],
    ) -> Result<Option<Vec<f64>>, EquilibriumError> {
        Ok(Some(vec![parameters[0] * (1.0 - inputs[0].tanh().powi(2))]))
    }

    fn parameter_gradient(
        &self,
        inputs: &[f64],
        _parameters: &[f64],
    ) -> Result<Option<Vec<f64>>, EquilibriumError> {
        Ok(Some(vec![inputs[0].tanh()]))
    }

    fn input_gradient_parameter_derivative(
        &self,
        inputs: &[f64],
        _parameters: &[f64],
    ) -> Result<Option<Vec<Vec<f64>>>, EquilibriumError> {
        Ok(Some(vec![vec![1.0 - inputs[0].tanh().powi(2)]]))
    }
}

fn saturating_template(spec: &ExternalMechanismSpec) -> ExternalFeedbackSystem {
    ExternalFeedbackSystem {
        equations: vec![
            SystemEquation::External {
                id: "response".into(),
                intercept: 0.0,
                parameters: vec![0.0],
                mechanism: spec.clone(),
            },
            SystemEquation::Builtin {
                equation: Equation {
                    id: "feedback".into(),
                    intercept: 0.0,
                    weights: vec![0.2, 0.0],
                    activation: Activation::Tanh,
                    expression: None,
                    parameters: vec![],
                },
            },
        ],
        noise_covariance: vec![1.0, 0.0, 0.0, 1.0],
    }
}

/// Clamped rows: the second variable is set to each `x` and the first reads `0.7 tanh(x)` plus
/// a symmetric disturbance.
fn saturating_rows() -> Vec<RegimeRow> {
    [-2.0_f64, -1.0, 0.5, 1.0, 2.0]
        .into_iter()
        .flat_map(|x| {
            [-0.1, 0.1].map(|noise| RegimeRow {
                values: vec![0.7 * x.tanh() + noise, x],
                clamps: vec![Clamp { variable: 1, value: x }],
            })
        })
        .collect()
}

fn refuse_policy<T: Debug>(what: &str, result: Result<T, EquilibriumError>) {
    match result {
        Err(EquilibriumError::Invalid(message)) => {
            assert_eq!(message, "external fit policy/data", "{what}");
        }
        other => panic!("{what}: expected the invalid policy/data refusal, got {other:?}"),
    }
}

/// A fit needs rows and a policy with a positive finite learning rate and score tolerance, a
/// difference step in `(0, 0.01]` and between one and 100000 iterations. The control is the
/// clamped regression of `0.7 tanh(x)` on `tanh(x)`, whose maximum-likelihood gain is the
/// least-squares slope `sum(tanh(x) y) / sum(tanh(x)^2)`.
#[test]
fn s5_external_feedback_fit_refuses_empty_rows_and_an_invalid_policy() {
    let implementation = Saturating::new();
    let mut registry = MechanismRegistry::new();
    registry.register(implementation.clone()).unwrap();
    let template = saturating_template(&implementation.spec);
    let targets = [ExternalFitParameter::Parameter { equation: 0, parameter: 0 }];
    let rows = saturating_rows();
    let ctx = ctx();
    let fit = |rows: &[RegimeRow], policy: external_cyclic_fit::ExternalFitPolicy| {
        external_cyclic_fit::fit_external_feedback(
            &template,
            Some(&registry),
            &targets,
            rows,
            policy,
            &ctx,
        )
    };
    let default = external_cyclic_fit::ExternalFitPolicy::default();

    let refuse = refuse_policy;
    refuse("no rows", fit(&[], default));
    refuse(
        "a learning rate that is not a number",
        fit(&rows, {
            external_cyclic_fit::ExternalFitPolicy { learning_rate: f64::NAN, ..default }
        }),
    );
    refuse(
        "a zero score tolerance",
        fit(&rows, external_cyclic_fit::ExternalFitPolicy { score_tolerance: 0.0, ..default }),
    );
    refuse(
        "a difference step above one hundredth",
        fit(&rows, external_cyclic_fit::ExternalFitPolicy { difference_step: 0.5, ..default }),
    );
    refuse(
        "no iterations",
        fit(&rows, external_cyclic_fit::ExternalFitPolicy { max_iterations: 0, ..default }),
    );
    refuse(
        "too many iterations",
        fit(&rows, {
            external_cyclic_fit::ExternalFitPolicy { max_iterations: 100_001, ..default }
        }),
    );

    let fitted = fit(&rows, default).expect("the control policy and rows are accepted");
    assert!(fitted.converged, "{fitted:?}");
    let SystemEquation::External { parameters, .. } = &fitted.system.equations[0] else {
        panic!("the external equation keeps its place");
    };
    let regressor: Vec<f64> = rows.iter().map(|row| row.values[1].tanh()).collect();
    let response: Vec<f64> = rows.iter().map(|row| row.values[0]).collect();
    let slope = regressor.iter().zip(&response).map(|(x, y)| x * y).sum::<f64>()
        / regressor.iter().map(|x| x * x).sum::<f64>();
    assert!((parameters[0] - slope).abs() < 1e-6, "{} vs {slope}", parameters[0]);
}

// -- external prior transport ------------------------------------------------------------------

fn invalid_weights(what: &str, result: Result<impl Debug, TransportError>, expected: &str) {
    match result {
        Err(TransportError::InvalidWeights { message }) => assert_eq!(message, expected, "{what}"),
        other => panic!("{what}: expected the invalid-weights refusal, got {other:?}"),
    }
}

/// A bandwidth sensitivity needs at least one finite positive bandwidth, effects aligned with
/// distances, and finite non-negative distances. With a Gaussian kernel of bandwidth one, the
/// distances 0 and 1 weigh `1` and `exp(-1/2)`, so the weighted mean of the effects 1 and 3 is
/// `(1 + 3 exp(-1/2)) / (1 + exp(-1/2))`.
#[test]
fn s5_external_prior_transport_kernel_refuses_empty_bandwidths_and_bad_distances() {
    let family = KernelFamily::Gaussian;
    invalid_weights(
        "no bandwidth",
        inference::kernel_bandwidth_sensitivity(family, &[], &[0.0, 1.0], &[1.0, 3.0], 0.1),
        "bandwidth sensitivity requires at least one bandwidth",
    );
    invalid_weights(
        "effects shorter than distances",
        inference::kernel_bandwidth_sensitivity(family, &[1.0], &[0.0, 1.0], &[1.0], 0.1),
        "unit_effects and distances length mismatch",
    );
    for bandwidth in [f64::NAN, 0.0, -1.0] {
        invalid_weights(
            "a bandwidth that is not finite and positive",
            inference::kernel_bandwidth_sensitivity(
                family,
                &[bandwidth],
                &[0.0, 1.0],
                &[1.0, 3.0],
                0.1,
            ),
            "kernel bandwidth must be finite and > 0",
        );
    }
    for distance in [-1.0, f64::INFINITY] {
        invalid_weights(
            "a distance that is not finite and non-negative",
            inference::kernel_bandwidth_sensitivity(
                family,
                &[1.0],
                &[0.0, distance],
                &[1.0, 3.0],
                0.1,
            ),
            "unit distances must be finite and >= 0",
        );
    }
    invalid_weights(
        "no unit",
        inference::kernel_bandwidth_sensitivity(family, &[1.0], &[], &[], 0.1),
        "kernel weights require at least one unit distance",
    );

    let rows =
        inference::kernel_bandwidth_sensitivity(family, &[1.0], &[0.0, 1.0], &[1.0, 3.0], 0.1)
            .expect("a declared bandwidth and aligned units are accepted");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].bandwidth.to_bits(), 1.0_f64.to_bits());
    let half = (-0.5_f64).exp();
    let expected = (1.0 + 3.0 * half) / (1.0 + half);
    let mean = rows[0].weighted_mean.expect("a weighted mean");
    assert!((mean - expected).abs() <= 1e-9, "{mean} vs {expected}");
}

// -- factorized joint cells with caller learners -----------------------------------------------

struct CellRows {
    data: TabularData,
    treatments: Vec<VariableId>,
    outcome: VariableId,
    adjustment: Vec<VariableId>,
}

/// Two binary treatment components, `z ~ Bernoulli(1/2)`, the cell drawn from a hand-written
/// `P(cell | z)`, and `Y = 0.4 cell + 1{cell = 3} + 0.5 z` plus bounded noise.
fn cell_rows(n: usize, seed: u64) -> CellRows {
    let law = [[0.4, 0.2, 0.2, 0.2], [0.1, 0.3, 0.2, 0.4]];
    let mut rng = CausalRng::from_seed(seed);
    let (mut z, mut t0, mut t1, mut y) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for _ in 0..n {
        let zi = usize::from(rng.next_f64() < 0.5);
        let u = rng.next_f64();
        let mut cumulative = 0.0;
        let mut code = 3u32;
        for (cell, &p) in law[zi].iter().enumerate() {
            cumulative += p;
            if u < cumulative {
                code = u32::try_from(cell).unwrap();
                break;
            }
        }
        z.push(zi as f64);
        t0.push(f64::from(code & 1));
        t1.push(f64::from((code >> 1) & 1));
        y.push(
            0.4 * f64::from(code)
                + f64::from(u8::from(code == 3))
                + 0.5 * zi as f64
                + 0.3 * (2.0 * rng.next_f64() - 1.0),
        );
    }
    let data = TabularData::from_f64_columns([
        ("t0", t0.as_slice()),
        ("t1", t1.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
    ])
    .unwrap();
    let id = |name: &str| data.schema().id_of(name).unwrap();
    let (treatments, outcome, adjustment) = (vec![id("t0"), id("t1")], id("y"), vec![id("z")]);
    CellRows { data, treatments, outcome, adjustment }
}

/// Caller factories declare the task they implement: a regression factory for the outcome and a
/// binary-probability one for the cell memberships. Fewer than two folds are refused as a
/// malformed configuration, and swapped factories as a task mismatch. The control, the library's
/// own learners handed over as factories, is fitted and marked unverified.
#[test]
fn s5_joint_cells_learner_fit_refuses_one_fold_and_swapped_factories() {
    let rows = cell_rows(400, 17);
    let regression =
        resolve_for(LearnerSpec::Linear(LinearSpec::default()), PredictionTask::Regression)
            .unwrap();
    let membership = resolve_for(
        LearnerSpec::Logistic(LogisticSpec::default()),
        PredictionTask::BinaryProbability,
    )
    .unwrap();
    let orderings = vec![vec![0, 1]];
    let ctx = ExecutionContext::for_tests(17);
    let fit = |config: &FactorizedJointConfig,
               outcome: &dyn antecedent_learn::LearnerFactory,
               propensity: &dyn antecedent_learn::LearnerFactory| {
        estimate::fit_factorized_joint_cells_with_factories(
            &rows.data,
            &rows.treatments,
            rows.outcome,
            &rows.adjustment,
            &orderings,
            config,
            &ctx,
            outcome,
            propensity,
        )
    };
    let config = FactorizedJointConfig::new(RidgeTuning::default());

    let mut one_fold = config.clone();
    one_fold.folds = 1;
    let error = fit(&one_fold, regression.as_ref(), membership.as_ref())
        .expect_err("one fold is not a cross-fit");
    let (code, message) = error.coded_refusal().expect("a coded refusal");
    assert_eq!(code, "invalid_argument");
    assert_eq!(message.detail(), Some("joint_cells.config"));
    let mut unclipped = config.clone();
    unclipped.clip = 0.0;
    let error = fit(&unclipped, regression.as_ref(), membership.as_ref())
        .expect_err("a zero clip is an infinite weight");
    let (code, message) = error.coded_refusal().expect("a coded refusal");
    assert_eq!(code, "invalid_argument");
    assert_eq!(message.detail(), Some("joint_cells.config"));

    match fit(&config, membership.as_ref(), regression.as_ref()) {
        Err(EstimationError::Learner(LearnError::TaskMismatch { requested, supported })) => {
            assert_eq!(requested, PredictionTask::Regression);
            assert_eq!(supported, PredictionTask::BinaryProbability);
        }
        other => panic!("expected a task mismatch, got {:?}", other.map(|fit| fit.n_rows)),
    }

    let fitted = fit(&config, regression.as_ref(), membership.as_ref())
        .expect("the library learners are accepted as caller factories");
    assert!(fitted.external_nuisances_unverified);
    assert_eq!(fitted.n_rows, 400);
    assert_eq!(fitted.cells.len(), 4);
}

// -- joint panel decomposition -----------------------------------------------------------------

const ORDER: [ChangeComponent; 4] = [
    ChangeComponent::Exposure,
    ChangeComponent::Saturation,
    ChangeComponent::Population,
    ChangeComponent::Mechanism,
];

/// A decomposition needs a replacement order that is a permutation of the four components,
/// finite hybrid responses, and for a weighted law finite non-negative weights that sum to a
/// positive total, align with the draws and sit on no failed slot. The hybrid table
/// `h[mask] = mask` is additive with component effects 1, 2, 4 and 8, so every ordering gives
/// those contributions, the Shapley average is the same, and the total is `15 - 0`.
#[test]
fn s5_joint_panel_decomposition_refuses_repeated_components_and_bad_weights() {
    let hybrids: [f64; 16] = std::array::from_fn(|mask| mask as f64);
    let invalid = |message: &str| PanelError::Invalid(message.to_owned());

    let repeated = [
        ChangeComponent::Exposure,
        ChangeComponent::Exposure,
        ChangeComponent::Population,
        ChangeComponent::Mechanism,
    ];
    assert_eq!(
        decomposition::decompose_values(hybrids, repeated).unwrap_err(),
        invalid("replacement order must be a permutation of four components"),
    );
    let mut not_finite = hybrids;
    not_finite[5] = f64::NAN;
    assert_eq!(
        decomposition::decompose_values(not_finite, ORDER).unwrap_err(),
        invalid("nonfinite hybrid response"),
    );
    not_finite[5] = f64::INFINITY;
    assert_eq!(
        decomposition::decompose_values(not_finite, ORDER).unwrap_err(),
        invalid("nonfinite hybrid response"),
    );

    let decomposed = decomposition::decompose_values(hybrids, ORDER).expect("a finite table");
    assert_eq!(decomposed.total.to_bits(), 15.0_f64.to_bits());
    assert_eq!(decomposed.sequential, [1.0, 2.0, 4.0, 8.0]);
    for (got, want) in decomposed.shapley.iter().zip([1.0, 2.0, 4.0, 8.0]) {
        assert!((got - want).abs() <= 1e-12, "{got} vs {want}");
    }
    assert_eq!(decomposed.by_order.len(), 24);
    assert_eq!(decomposed.order_range, [[1.0, 1.0], [2.0, 2.0], [4.0, 4.0], [8.0, 8.0]]);

    let weighted = |draws: &[Option<[f64; 16]>], weights: Option<&[f64]>| {
        decomposition::decompose_weighted_hybrid_law(hybrids, draws, weights, ORDER, &ctx())
    };
    let message = "invalid or incomplete weighted hybrid law";
    let complete = [Some(hybrids), Some(hybrids)];
    for (what, weights) in [
        ("fewer weights than draws", vec![1.0]),
        ("a negative weight", vec![1.0, -1.0]),
        ("weights that are not a number", vec![1.0, f64::NAN]),
        ("weights that sum to zero", vec![0.0, 0.0]),
    ] {
        assert_eq!(
            weighted(&complete, Some(weights.as_slice())).unwrap_err(),
            invalid(message),
            "{what}"
        );
    }
    assert_eq!(
        weighted(&[Some(hybrids), None], Some(&[1.0, 1.0][..])).unwrap_err(),
        invalid(message),
        "a positive weight on a failed slot",
    );

    let law = weighted(&[Some(hybrids), None], Some(&[1.0, 0.0][..]))
        .expect("a zero-weight failed slot is retained");
    assert_eq!(law.point.total.to_bits(), 15.0_f64.to_bits());
    assert_eq!(law.draws.len(), 2);
    assert!(law.draws[0].is_some() && law.draws[1].is_none());
    assert_eq!(law.weights, Some(vec![1.0, 0.0]));
}

// -- matched-design sensitivity ----------------------------------------------------------------

fn not_applicable(what: &str, result: Result<impl Debug, ValidationError>, expected: &str) {
    match result {
        Err(ValidationError::NotApplicable { message }) => assert_eq!(message, expected, "{what}"),
        other => panic!("{what}: expected a not-applicable refusal, got {other:?}"),
    }
}

/// A matched-set bound needs sets of at least two finite outcomes with the treated unit inside
/// the set, a hidden bias of at least one and some variation in the scores. At `Γ = 1` each set
/// scores its treated unit against the set mean and variance: sets `[3, 1]` and `[5, 1]` with
/// the first unit treated give statistic `3 + 5 = 8`, expectation `2 + 3 = 5` and variance
/// `1 + 4 = 5`, a standardized excess of `3 / sqrt(5)`.
#[test]
fn s5_matched_design_sensitivity_refuses_degenerate_sets_and_bias_below_one() {
    let sets = vec![
        MatchedSet { outcomes: vec![3.0, 1.0], treated: 0 },
        MatchedSet { outcomes: vec![5.0, 1.0], treated: 0 },
    ];
    let shape = "matched sets need at least two finite outcomes each and a treated index inside \
                 the set";
    let score = MatchedSetScore::Outcomes;

    for gamma in [0.5, f64::NAN, f64::INFINITY] {
        not_applicable(
            "hidden bias that is not finite and at least one",
            validate::matched_sets_upper_p(&sets, score, gamma),
            "gamma must be finite and >= 1",
        );
    }
    not_applicable("no set", validate::matched_sets_upper_p(&[], score, 1.0), shape);
    not_applicable(
        "a set of one unit",
        validate::matched_sets_upper_p(
            &[MatchedSet { outcomes: vec![2.0], treated: 0 }],
            score,
            1.0,
        ),
        shape,
    );
    not_applicable(
        "a treated index outside its set",
        validate::matched_sets_upper_p(
            &[MatchedSet { outcomes: vec![2.0, 1.0], treated: 2 }],
            score,
            1.0,
        ),
        shape,
    );
    not_applicable(
        "an outcome that is not a number",
        validate::matched_sets_upper_p(
            &[MatchedSet { outcomes: vec![f64::NAN, 1.0], treated: 0 }],
            score,
            1.0,
        ),
        shape,
    );
    not_applicable(
        "constant scores",
        validate::matched_sets_upper_p(
            &[MatchedSet { outcomes: vec![2.0, 2.0], treated: 0 }],
            score,
            1.0,
        ),
        "every matched set has constant scores; the test is undefined",
    );
    not_applicable(
        "no set for the break-even",
        validate::matched_sets_break_even(&[], score, 0.05),
        shape,
    );
    not_applicable(
        "constant scores for the break-even",
        validate::matched_sets_break_even(
            &[MatchedSet { outcomes: vec![2.0, 2.0], treated: 0 }],
            score,
            0.05,
        ),
        "every matched set has constant scores; the test is undefined",
    );

    let bound = validate::matched_sets_upper_p(&sets, score, 1.0).expect("a valid design");
    assert_eq!(bound.gamma.to_bits(), 1.0_f64.to_bits());
    assert_eq!(bound.statistic.to_bits(), 8.0_f64.to_bits());
    assert_eq!(bound.expectation.to_bits(), 5.0_f64.to_bits());
    assert_eq!(bound.variance.to_bits(), 5.0_f64.to_bits());
    // The standardized excess is 3 / sqrt(5) = 1.342, an upper tail near 0.09.
    assert!(bound.p_value > 0.05 && bound.p_value < 0.12, "{}", bound.p_value);

    // The bound at no hidden bias exceeds 0.05, so there is no break-even at that level.
    assert_eq!(validate::matched_sets_break_even(&sets, score, 0.05).unwrap(), None);
    // At level 0.2 the break-even is the largest Γ whose bound stays within the level.
    let gamma = validate::matched_sets_break_even(&sets, score, 0.2)
        .unwrap()
        .expect("the bound at no hidden bias is within the level");
    assert!(gamma >= 1.0 && gamma.is_finite(), "{gamma}");
    let at = validate::matched_sets_upper_p(&sets, score, gamma).unwrap();
    let beyond = validate::matched_sets_upper_p(&sets, score, gamma * 1.001).unwrap();
    assert!(at.p_value <= 0.2, "{}", at.p_value);
    assert!(beyond.p_value > 0.2, "{}", beyond.p_value);
}
