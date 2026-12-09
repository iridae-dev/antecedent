//! Event-process, counterfactual-execution and identification entries refuse what their
//! documentation says they refuse, and keep the identities and values their documentation fixes.
//!
//! Every case states its rule from the documentation or the `# Errors` section of the entry it
//! exercises (an accepted excitation continues only histories of its own kernel, a shock names
//! one type and a positive lag, an assessment scores strictly before each cutoff, a request
//! pairs every unit with every world, a frozen set excludes the outcome and the inner targets,
//! a joint event needs coupled worlds, a stopped search is retained only on request) and checks
//! it on constructed inputs. Expected numbers are written out from closed forms in the comments.
//! Each refusal is paired with the valid control that differs from it in that one value.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(deprecated, clippy::too_many_lines, reason = "direct entries are the surfaces under test")]

use std::sync::{Arc, OnceLock};

use antecedent::analysis::EvidenceSearch;
use antecedent::analysis::cross_world_execution::{
    CrossWorldExecution, ExogenousInference, ExogenousVariable, FactualUnit,
    FiniteExecutionRequest, FiniteQuantity, FiniteScm, FiniteVariable, FiniteWorld, NoiseCoupling,
    TemporalExecutor, WorldAtom, WorldRoute,
};
use antecedent::analysis::events::{
    AcceptedExcitation, Arrival, BaselineFeature, BridgeContract, Continuation, DeclaredQuantity,
    DiagnosticStatus, EventError, EventHistory, EventLawMeaning, EventWindow, ExcitationChallenge,
    ExcitationReading, ExcitationSubject, ExcludedShock, ForecastAssessmentRequest, ForecastOrigin,
    HawkesFitSpec, HawkesParameters, MarkPrototype, MarkedArrival, MarkedExcitationChallenge,
    MarkedFitSpec, MarkedHistory, PreparedForecastAssessment, PreparedMarkedChallenge,
    PreparedReleaseComparison, PreparedReleaseLaw, PreparedShock, ReleaseAction, ReleaseComparison,
    ReleaseComparisonRequest, ReleaseDraw, parameter_bridge,
};
use antecedent::analysis::pag_identification::{
    PagIdError, PagIdentificationArtifact, PagIdentificationProblem, PagIdentificationProof,
    PagReplayError, PagResourceStop,
};
use antecedent::analysis::temporal_counterfactual::{
    self, ActionHistoryWire, FactualUnitWire, FitWire, GeneralFactualUnitWire, GeneralFitWire,
    GeneralMechanismWire, GeneralTemporalCounterfactual, GeneralTemporalRequestWire,
    GeneralWorldWire, SelectiveTemporalReport, TemporalCounterfactualArtifactError,
    TemporalCounterfactualRequestWire,
};
use antecedent::gcm::{
    self, AbductionMissingPolicy, CounterfactualEngine, MechanismWorkspace, fit_gcm,
};
use antecedent::identify::ClassicalTransportQuery;
use antecedent::identify::sid::scenarios::{
    ScenarioCoordinate, TransportScenario, TransportScenarioSet,
};
use antecedent::{AcceptedGraph, StructureProvenance, Study, StudyBuilder};
use antecedent_contract::RequestedReading;
use antecedent_core::reason_details::temporal_counterfactual as detail;
use antecedent_core::{
    CausalSchemaBuilder, DistributionAvailability, EvidenceCatalog, EvidenceKind, EvidenceRegime,
    ExecutionContext, Intervention, RegimeId, RegimeKind, SearchLimits, Value, VariableDomain,
    VariableId, reason_code,
};
use antecedent_counterfactual::NestedSpec;
use antecedent_data::TabularData;
use antecedent_expr::{
    Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, ExactTransportData,
    InterventionAssignment, LawTolerance,
};
use antecedent_graph::{
    Admg, Dag, DenseNodeId, Endpoint, MarkedEdge, MiddleMark, Pag, SelectionDiagram,
};
use antecedent_io::external_cyclic_artifact::{ExternalCyclicArtifactError, ExternalCyclicRequest};
use antecedent_io::temporal_counterfactual_artifact::{
    CounterfactualTemporalGraphWire, TemporalCounterfactualMechanismWire,
};
use antecedent_io_core::patient_surrogate::{
    ObservedSurrogatePatient, PatientSurrogateDesign, PatientSurrogateError,
    PatientSurrogateEvidence, PatientSurrogateReading, PatientSurrogateRequest,
    PrincipalSurrogateError, SurrogateThresholdReading,
};
use antecedent_model::external_mechanism::{ExternalFeedbackSystem, SystemEquation};
use antecedent_model::nonlinear_equilibrium::{Activation, Clamp, Equation, SolvePolicy};

fn ctx() -> ExecutionContext {
    ExecutionContext::production_default(0)
}

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

// -- event fixtures -------------------------------------------------------------------------------

/// Thirty arrivals of two types on `[0, 24)`, alternating, 0.75 apart.
fn release_history() -> EventHistory {
    EventHistory {
        catalog: vec!["release".into(), "activity".into()],
        time_unit: "hour".into(),
        origin: "origin".into(),
        source: "log".into(),
        empty_origin: 0.0,
        window: EventWindow { start: 0.0, end: 24.0 },
        left: Vec::new(),
        events: (0..30)
            .map(|i| Arrival { time: 0.4 + f64::from(i) * 0.75, kind: (i % 2) as usize })
            .collect(),
        gaps: Vec::new(),
    }
}

/// Eight arrivals of two types on `[0, 1)`, 0.1 apart.
fn short_history() -> EventHistory {
    EventHistory {
        catalog: vec!["release".into(), "activity".into()],
        time_unit: "hour".into(),
        origin: "origin".into(),
        source: "log".into(),
        empty_origin: 0.0,
        window: EventWindow { start: 0.0, end: 1.0 },
        left: Vec::new(),
        events: (1..9_u32)
            .map(|index| Arrival { time: 0.1 * f64::from(index), kind: (index % 2) as usize })
            .collect(),
        gaps: Vec::new(),
    }
}

/// Five arrivals one apart on `[0, 5)`, then fifteen a third apart on `[5, 10)`.
fn stepped_times() -> Vec<f64> {
    let first = (0..5).map(|i| f64::from(i) + 0.5);
    let second = (0..15).map(|j| 5.0 + (f64::from(j) + 0.5) / 3.0);
    first.chain(second).collect()
}

fn stepped_history() -> EventHistory {
    EventHistory {
        catalog: vec!["post".into()],
        time_unit: "hour".into(),
        origin: "origin".into(),
        source: "log".into(),
        empty_origin: 0.0,
        window: EventWindow { start: 0.0, end: 10.0 },
        left: Vec::new(),
        events: stepped_times().into_iter().map(|time| Arrival { time, kind: 0 }).collect(),
        gaps: Vec::new(),
    }
}

fn stepped_challenge(tolerance: f64) -> ExcitationChallenge {
    ExcitationChallenge {
        history: stepped_history(),
        fit: HawkesFitSpec { decay: vec![0.5], column_cap: 0.9, iterations: 2000 },
        alternative: BaselineFeature { knots: vec![0.0, 5.0], values: vec![0.0, 1.0] },
        source: 0,
        target: 0,
        horizon: 1.0,
        tolerance,
    }
}

fn unit_prototype() -> MarkPrototype {
    MarkPrototype { source: vec![1.0], target: vec![1.0], mass: 1.0 }
}

fn marked_stepped_history() -> MarkedHistory {
    MarkedHistory {
        time_unit: "hour".into(),
        origin: "origin".into(),
        source: "log".into(),
        empty_origin: 0.0,
        window: EventWindow { start: 0.0, end: 10.0 },
        left: Vec::new(),
        events: stepped_times()
            .into_iter()
            .map(|time| MarkedArrival { time, prototype: 0 })
            .collect(),
        prototypes: vec![unit_prototype()],
    }
}

fn marked_challenge(tolerance: f64, horizon: f64) -> MarkedExcitationChallenge {
    MarkedExcitationChallenge {
        history: marked_stepped_history(),
        fit: MarkedFitSpec { decay: vec![0.5], reproduction_cap: 0.9, iterations: 2000 },
        alternative: BaselineFeature { knots: vec![0.0, 5.0], values: vec![0.0, 1.0] },
        source: 0,
        target: 0,
        horizon,
        tolerance,
    }
}

/// The agreed reading of the stepped challenge under a tolerance its movement satisfies.
fn agreed_base_reading() -> ExcitationReading {
    static READING: OnceLock<ExcitationReading> = OnceLock::new();
    READING
        .get_or_init(|| {
            let ctx = ctx();
            let prepared = Study::prepare_excitation_challenge(stepped_challenge(1.0), &ctx)
                .expect("the stepped challenge compiles");
            prepared.execute(&ctx).expect("the stepped challenge fits")
        })
        .clone()
}

fn subject(alpha: f64) -> ExcitationSubject {
    ExcitationSubject::Catalog {
        parameters: HawkesParameters {
            baseline: vec![0.2, 0.2],
            branching: vec![0.0, 0.0, alpha, 0.0],
            decay: vec![0.4, 1.7, 1.0, 0.3],
        },
        history: short_history(),
        column_cap: 0.9,
    }
}

fn declared(regime: &str) -> DeclaredQuantity {
    DeclaredQuantity {
        variable_id: "edge.release_to_activity".into(),
        variable_name: "direct offspring".into(),
        units: "count".into(),
        population_id: "observed_stream".into(),
        regime_id: regime.into(),
        horizon: 1,
        functional_id: "direct_offspring".into(),
    }
}

fn bridge() -> BridgeContract {
    parameter_bridge(
        declared("observational"),
        declared("do_one_release"),
        Some(0.0),
        Some(2.0),
        "one added release yields this direct mass under the declared kernel",
    )
    .expect("a complete affine map")
}

fn release_graph() -> AcceptedGraph {
    let schema = CausalSchemaBuilder::new()
        .continuous("release")
        .treatment()
        .continuous("activity")
        .outcome()
        .build()
        .unwrap();
    let dag = Dag::from_named_edges(&schema, &[("release", "activity")]).unwrap();
    AcceptedGraph::dag(dag).with_schema(&schema).with_provenance(Arc::new(StructureProvenance {
        method: "pc".into(),
        inference: "frequentist".into(),
        discovered_class: "dag".into(),
        query: [1; 32],
        search_bounds: "alpha=0.05;max_cond_size=1;max_lag=1;schedule=none".into(),
        data_snapshot: [2; 32],
        program: [3; 32],
        claim: [4; 32],
        review: "accepted".into(),
        resolved_marks: 0,
        structure_prior: None,
        pooling: None,
    }))
}

/// An excitation the parameter bridge accepted: the release at type 0 excites the activity at
/// type 1 with branching `alpha` and decay 1, the diagnostic read agreed, and the declared
/// structure orients the edge from the release into the activity. The agreed direct mass over a
/// horizon of one is `alpha (1 - e^{-1})`, which the declared kernel reproduces.
fn accepted_excitation(alpha: f64) -> AcceptedExcitation {
    let ctx = ctx();
    let mut reading = agreed_base_reading();
    reading.status = DiagnosticStatus::Agreed;
    reading.reason = None;
    reading.source = 0;
    reading.target = 1;
    reading.horizon = 1.0;
    reading.conditional_direct = alpha * (1.0 - (-1.0_f64).exp());
    Study::prepare_excitation_question(reading, subject(alpha), bridge(), release_graph(), &ctx)
        .expect("the question compiles")
        .execute(&ctx)
        .expect("the bridge accepts an agreed reading of the declared kernel")
}

fn marked_history_of_one_prototype() -> MarkedHistory {
    MarkedHistory {
        time_unit: "hour".into(),
        origin: "origin".into(),
        source: "log".into(),
        empty_origin: 0.0,
        window: EventWindow { start: 0.0, end: 10.0 },
        left: Vec::new(),
        events: [1.0, 2.5, 4.0].iter().map(|&time| MarkedArrival { time, prototype: 0 }).collect(),
        prototypes: vec![unit_prototype()],
    }
}

fn draw(release: f64) -> ReleaseDraw {
    ReleaseDraw { release, window_end: 2.0, paths: 2, max_events: 8, seed: 7 }
}

fn invalid<T>(result: &Result<T, EventError>) -> bool {
    matches!(result, Err(EventError::Invalid(_)))
}

fn budget<T>(result: &Result<T, EventError>) -> bool {
    matches!(result, Err(EventError::Budget))
}

// -- accepted excitation ---------------------------------------------------------------------------

/// An accepted excitation continues only the history kind and catalog of its own kernel, after
/// the empty origin, inside a window that has a positive length and a draw inside the event
/// budget; a release action is a later time or a different mark of the catalog. The control that
/// differs from each refusal in that one value is admitted and starts with the added event.
#[test]
fn an_accepted_excitation_refuses_continuations_and_draws_outside_its_kernel() {
    let ctx = ctx();
    let accepted: AcceptedExcitation = accepted_excitation(0.4);
    let observed = short_history();
    let marked = marked_history_of_one_prototype();

    let intervene = |continuation: Continuation<'_>, draw: ReleaseDraw| {
        accepted.intervened_law(continuation, draw, &ctx)
    };
    let law = intervene(Continuation::Catalog(&observed), draw(1.0)).expect("the control");
    assert_eq!(law.paths().len(), 2);
    assert_eq!(law.paths()[0][0], Arrival { time: 1.0, kind: 0 }, "the added source event first");
    assert_eq!(law.meaning(), EventLawMeaning::Intervened);

    let mut wide = short_history();
    wide.catalog.push("extra".into());
    assert!(invalid(&intervene(Continuation::Catalog(&wide), draw(1.0))), "a catalog of three");
    assert!(
        invalid(&intervene(Continuation::Marked(&marked), draw(1.0))),
        "a marked history for a catalog kernel"
    );
    assert!(invalid(&intervene(Continuation::Catalog(&observed), draw(0.0))), "at the origin");
    assert!(
        invalid(&intervene(Continuation::Catalog(&observed), draw(f64::NAN))),
        "a release time that is not a number"
    );
    let empty_window = ReleaseDraw { window_end: 1.0, ..draw(1.0) };
    assert!(
        invalid(&intervene(Continuation::Catalog(&observed), empty_window)),
        "a window of no length"
    );
    for refused in [
        ReleaseDraw { paths: 0, ..draw(1.0) },
        ReleaseDraw { max_events: 0, ..draw(1.0) },
        ReleaseDraw { paths: usize::MAX, ..draw(1.0) },
    ] {
        assert!(budget(&intervene(Continuation::Catalog(&observed), refused)), "{refused:?}");
    }

    let act = |continuation: Continuation<'_>, action: ReleaseAction| {
        accepted.release_law(continuation, action, draw(0.0), &ctx)
    };
    let now = act(Continuation::Catalog(&observed), ReleaseAction::Now).expect("now");
    assert_eq!(now.paths()[0][0], Arrival { time: 1.0, kind: 0 });
    let later = act(Continuation::Catalog(&observed), ReleaseAction::Delay { release: 1.5 })
        .expect("a delay after the observation");
    assert_eq!(later.paths()[0][0], Arrival { time: 1.5, kind: 0 });
    let other =
        act(Continuation::Catalog(&observed), ReleaseAction::ChangeMark { kind: 1, release: 1.2 })
            .expect("a different mark");
    assert_eq!(other.paths()[0][0], Arrival { time: 1.2, kind: 1 });

    for release in [1.0, 0.5, f64::NAN] {
        assert!(
            invalid(&act(Continuation::Catalog(&observed), ReleaseAction::Delay { release })),
            "a delay to {release}, not after the observation ends at 1"
        );
    }
    assert!(
        invalid(&act(
            Continuation::Catalog(&observed),
            ReleaseAction::ChangeMark { kind: 0, release: 1.2 }
        )),
        "the same mark is not a change"
    );
    assert!(
        invalid(&act(
            Continuation::Catalog(&observed),
            ReleaseAction::ChangeMark { kind: 2, release: 1.2 }
        )),
        "a mark outside the catalog"
    );
    assert!(invalid(&act(Continuation::Marked(&marked), ReleaseAction::Now)), "marked history");
}

/// A compiled release law carries the identity of the program that drew it. Drawing the same
/// action twice repeats the identity and the paths; another seed, release time or accepted
/// kernel is another program with another identity.
#[test]
fn a_prepared_release_law_changes_identity_with_the_draw_and_keeps_it_when_repeated() {
    let ctx = ctx();
    let observed = short_history();
    let accepted = accepted_excitation(0.4);
    let plan = |accepted: &AcceptedExcitation, release: f64, seed: u64| -> PreparedReleaseLaw {
        let draw = ReleaseDraw { release, window_end: 2.0, paths: 2, max_events: 8, seed };
        Study::prepare_intervened_law(accepted, Continuation::Catalog(&observed), draw, &ctx)
            .expect("the control compiles")
    };
    let first = plan(&accepted, 1.0, 7).execute(&ctx).expect("draws");
    let repeated = plan(&accepted, 1.0, 7).execute(&ctx).expect("draws again");
    assert_eq!(first.identity(), repeated.identity(), "the same program");
    assert_eq!(first.paths(), repeated.paths(), "the same stream");
    assert_eq!(first.meaning(), EventLawMeaning::Intervened);

    let reseeded = plan(&accepted, 1.0, 8).execute(&ctx).expect("another seed");
    assert_ne!(first.identity(), reseeded.identity(), "the seed is part of the program");
    let later = plan(&accepted, 1.2, 7).execute(&ctx).expect("another release time");
    assert_ne!(first.identity(), later.identity(), "the release time is part of the program");
    assert_eq!(later.paths()[0][0], Arrival { time: 1.2, kind: 0 });
    let other_kernel = plan(&accepted_excitation(0.3), 1.0, 7).execute(&ctx).expect("a kernel");
    assert_ne!(first.identity(), other_kernel.identity(), "the accepted kernel is the parent");
}

// -- shock -----------------------------------------------------------------------------------------

fn shock() -> ExcludedShock {
    ExcludedShock {
        history: release_history(),
        feature: BaselineFeature { knots: vec![0.0, 12.0], values: vec![0.0, 1.0] },
        source: 0,
        target: 1,
        horizon: 1.0,
        instrument: "launch_window".into(),
    }
}

fn run_shock(
    edit: impl FnOnce(&mut ExcludedShock),
) -> Result<antecedent::analysis::events::LagCountQuery, EventError> {
    let ctx = ctx();
    let mut declaration = shock();
    edit(&mut declaration);
    let prepared: PreparedShock = Study::prepare_shock_query(declaration, &ctx)?;
    prepared.execute(&ctx)
}

/// A shock moves one type of the catalog and is excluded from a different one, names a positive
/// finite lag and a stable instrument, and varies across the window it is declared on. The
/// control names the exposure and outcome of the declaration and returns no excitation mass.
#[test]
fn an_excluded_shock_refuses_what_is_not_a_lag_count_query() {
    let query = run_shock(|_| {}).expect("the control");
    assert_eq!(query.exposure, "release");
    assert_eq!(query.outcome, "activity");
    assert_eq!(query.horizon.to_bits(), 1.0_f64.to_bits());
    assert_eq!(query.instrument, "launch_window");

    assert!(invalid(&run_shock(|s| s.target = 0)), "the same type on both sides");
    assert!(invalid(&run_shock(|s| s.source = 2)), "a source outside the catalog");
    assert!(invalid(&run_shock(|s| s.target = 5)), "a target outside the catalog");
    for horizon in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(invalid(&run_shock(|s| s.horizon = horizon)), "lag {horizon}");
    }
    assert!(invalid(&run_shock(|s| s.instrument = "  ".into())), "an unnamed instrument");
    assert!(
        invalid(&run_shock(|s| s.feature.values = vec![1.0, 1.0])),
        "a feature that does not vary"
    );
    assert!(
        invalid(&run_shock(|s| s.feature.knots = vec![1.0, 12.0])),
        "a feature that starts after the window does"
    );
    assert!(
        invalid(&run_shock(|s| s.feature.knots = vec![0.0, 24.0])),
        "a feature knot at the window end"
    );
    assert!(
        invalid(&run_shock(|s| s.feature.values = vec![-1.0, 1.0])),
        "a negative feature value"
    );
}

// -- forecast assessment ---------------------------------------------------------------------------

/// Unit-rate arrivals of one type on `[0, 60)`, from a fixed linear congruential stream.
fn poisson_history() -> EventHistory {
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = move || {
        state =
            state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1_u64 << 53) as f64
    };
    let mut time = 0.0;
    let mut events = Vec::new();
    loop {
        time += -(1.0 - next()).ln();
        if time >= 60.0 {
            break;
        }
        events.push(Arrival { time, kind: 0 });
    }
    EventHistory {
        catalog: vec!["post".into()],
        time_unit: "hour".into(),
        origin: "origin".into(),
        source: "log".into(),
        empty_origin: 0.0,
        window: EventWindow { start: 0.0, end: 60.0 },
        left: Vec::new(),
        events,
        gaps: Vec::new(),
    }
}

fn assessment_request() -> ForecastAssessmentRequest {
    ForecastAssessmentRequest {
        history: poisson_history(),
        fit: HawkesFitSpec { decay: vec![1.0], column_cap: 0.9, iterations: 200 },
        origins: vec![
            ForecastOrigin { cutoff: 40.0, end: 45.0, validation: true },
            ForecastOrigin { cutoff: 50.0, end: 55.0, validation: false },
        ],
        kind: 0,
        minimum_count: 1,
        paths: 64,
        max_events: 128,
        seed: 5,
    }
}

fn prepare_assessment(
    edit: impl FnOnce(&mut ForecastAssessmentRequest),
) -> Result<PreparedForecastAssessment, EventError> {
    let mut request = assessment_request();
    edit(&mut request);
    Study::prepare_event_assessment(request, &ctx())
}

/// An assessment freezes its target and orders disjoint validation windows before the test
/// windows, inside the observed range, with a catalog type, a reachable minimum count and a
/// draw count in range; it is refused when compiled, before any model is fitted. The control
/// executes and scores both windows.
#[test]
fn a_forecast_assessment_refuses_unordered_origins_and_unreachable_targets() {
    let ctx = ctx();
    let control = prepare_assessment(|_| {}).expect("the control compiles");
    let assessment = control.execute(&ctx).expect("the control executes");
    assert_eq!(assessment.scores.len(), 2);
    assert!(assessment.scores[0].origin.validation);
    assert!(!assessment.scores[1].origin.validation);

    let refused = |label: &str, edit: &dyn Fn(&mut ForecastAssessmentRequest)| {
        let result = prepare_assessment(|request| edit(request));
        assert!(matches!(result, Err(EventError::Invalid(_))), "{label}");
    };
    refused("the first window is not validation", &|r| r.origins[0].validation = false);
    refused("the last window is validation", &|r| r.origins[1].validation = true);
    refused("a single window", &|r| r.origins.truncate(1));
    refused("windows that overlap", &|r| r.origins[1].cutoff = 44.0);
    refused("a window that ends before its cutoff", &|r| r.origins[0].end = 39.0);
    refused("a cutoff at the start of the history", &|r| r.origins[0].cutoff = 0.0);
    refused("a window past the end of the history", &|r| r.origins[1].end = 61.0);
    refused("fewer than thirty-two draws", &|r| r.paths = 31);
    refused("a type outside the catalog", &|r| r.kind = 1);
    refused("a threshold of no events", &|r| r.minimum_count = 0);
    refused("a threshold above the event cap", &|r| r.minimum_count = 129);
    assert!(
        prepare_assessment(|r| r.history.gaps = vec![EventWindow { start: 10.0, end: 12.0 }])
            .is_err(),
        "a history with a gap cannot condition a native forecast"
    );
}

/// Each origin is fitted and scored from strictly before its cutoff: an event added inside the
/// last test window changes that window's observed count by one and its likelihood, and leaves
/// the training size and forecast of that window and every score of the earlier window alone.
#[test]
fn a_forecast_assessment_ignores_events_after_each_cutoff() {
    let ctx = ctx();
    let original = prepare_assessment(|_| {}).expect("compiles").execute(&ctx).expect("executes");
    let inserted: f64 = 52.3171;
    assert!(
        assessment_request()
            .history
            .events
            .iter()
            .all(|event| event.time.to_bits() != inserted.to_bits()),
        "the inserted time is a new arrival"
    );
    let changed = prepare_assessment(|request| {
        let at = request.history.events.partition_point(|event| event.time < inserted);
        request.history.events.insert(at, Arrival { time: inserted, kind: 0 });
    })
    .expect("compiles")
    .execute(&ctx)
    .expect("executes");

    let (before, after) = (&original.scores[1], &changed.scores[1]);
    assert_eq!(before.training_events, after.training_events, "training stops at the cutoff");
    assert_eq!(
        before.threshold_probability.to_bits(),
        after.threshold_probability.to_bits(),
        "the forecast is made at the cutoff"
    );
    assert_eq!(before.observed_count + 1, after.observed_count, "the realized window gained one");
    assert_ne!(before.log_likelihood.to_bits(), after.log_likelihood.to_bits());

    let (earlier, earlier_after) = (&original.scores[0], &changed.scores[0]);
    assert_eq!(earlier.observed_count, earlier_after.observed_count);
    assert_eq!(earlier.training_events, earlier_after.training_events);
    assert_eq!(
        earlier.threshold_probability.to_bits(),
        earlier_after.threshold_probability.to_bits()
    );
    assert_eq!(earlier.log_likelihood.to_bits(), earlier_after.log_likelihood.to_bits());
}

// -- marked challenge ------------------------------------------------------------------------------

fn run_marked(
    edit: impl FnOnce(&mut MarkedExcitationChallenge),
) -> Result<ExcitationReading, EventError> {
    let ctx = ctx();
    let mut request = marked_challenge(1.0e6, 1.0);
    edit(&mut request);
    let prepared: PreparedMarkedChallenge = Study::prepare_marked_challenge(request, &ctx)?;
    prepared.execute(&ctx)
}

/// A marked challenge names prototypes of its history, a fit scope with one positive decay per
/// rank and a reproduction cap strictly inside `(0, 1)`, a feature that varies across the
/// window, a positive finite horizon and a nonnegative tolerance. The kernel it offers is the
/// fitted constant-baseline kernel the reading compares: with one unit prototype of decay `b`
/// and excitation `a`, the horizon `h` direct mass is `a (1 - e^{-b h})` and the lifetime direct
/// mass is `a`.
#[test]
fn a_marked_challenge_reads_its_own_kernel_and_refuses_scopes_outside_its_domain() {
    let ctx = ctx();
    let prepared: PreparedMarkedChallenge =
        Study::prepare_marked_challenge(marked_challenge(1.0e6, 1.0), &ctx).expect("compiles");
    let reading = prepared.execute(&ctx).expect("the control fits");
    assert_eq!((reading.source, reading.target), (0, 0));
    assert_eq!(reading.horizon.to_bits(), 1.0_f64.to_bits());
    let ExcitationSubject::Marked { parameters, prototypes, reproduction_cap, .. } =
        prepared.kernel(&ctx).expect("the kernel fits")
    else {
        panic!("a marked challenge offers a marked kernel");
    };
    assert_eq!(parameters.decay, vec![0.5], "the declared decay is fixed, not fitted");
    assert_eq!(reproduction_cap.to_bits(), 0.9_f64.to_bits());
    assert_eq!(prototypes, vec![unit_prototype()]);
    let (alpha, beta) = (parameters.excitation[0], parameters.decay[0]);
    assert!((reading.conditional_direct - alpha * (1.0 - (-beta * 1.0).exp())).abs() < 1e-9);
    assert!((reading.lifetime_direct - alpha).abs() < 1e-9);

    assert!(invalid(&run_marked(|c| c.source = 1)), "a source prototype outside the history");
    assert!(invalid(&run_marked(|c| c.target = 1)), "a target prototype outside the history");
    assert!(invalid(&run_marked(|c| c.fit.decay = vec![0.5, 0.5])), "a decay per rank");
    assert!(invalid(&run_marked(|c| c.fit.decay = vec![-0.5])), "a negative decay");
    assert!(invalid(&run_marked(|c| c.fit.iterations = 0)), "no iteration");
    for cap in [0.0, 1.0, 1.5, f64::NAN] {
        assert!(invalid(&run_marked(|c| c.fit.reproduction_cap = cap)), "cap {cap}");
    }
    assert!(
        invalid(&run_marked(|c| c.alternative.values = vec![1.0, 1.0])),
        "a feature that does not vary"
    );
    assert!(
        invalid(&run_marked(|c| c.alternative.knots = vec![1.0, 5.0])),
        "a feature that starts after the window does"
    );
    assert!(invalid(&run_marked(|c| c.history.prototypes.clear())), "no prototype");
    for horizon in [0.0, -1.0] {
        assert!(invalid(&run_marked(|c| c.horizon = horizon)), "horizon {horizon}");
    }
    assert!(run_marked(|c| c.horizon = f64::NAN).is_err(), "a horizon that is not a number");
    assert!(run_marked(|c| c.horizon = f64::INFINITY).is_err(), "an unbounded horizon");
    assert!(invalid(&run_marked(|c| c.tolerance = -0.1)), "a negative tolerance");
    assert!(run_marked(|c| c.tolerance = f64::NAN).is_err(), "a tolerance that is not a number");
}

// -- release comparison ----------------------------------------------------------------------------

fn fitted_catalog_kernel() -> HawkesParameters {
    let ctx = ctx();
    let prepared = Study::prepare_excitation_challenge(stepped_challenge(1.0), &ctx).unwrap();
    let ExcitationSubject::Catalog { parameters, .. } = prepared.kernel(&ctx).unwrap() else {
        panic!("a catalog challenge offers a catalog kernel");
    };
    parameters
}

fn compare(request: ReleaseComparisonRequest) -> Result<ReleaseComparison, EventError> {
    let ctx = ctx();
    let prepared: PreparedReleaseComparison = Study::prepare_release_comparison(request, &ctx)?;
    prepared.execute(&ctx)
}

/// Two release times are scored only under an agreed reading: ordered, the later no later than
/// the window end, and under a kernel that reproduces the reading's direct mass. One event
/// released `r` before the window end has direct offspring `a (1 - e^{-b r})` for excitation `a`
/// and decay `b = 0.5`, so the earlier release scores more and has the greater descendants. A
/// withheld reading scores nothing.
#[test]
fn a_release_comparison_scores_only_ordered_releases_under_the_agreed_kernel() {
    let parameters = fitted_catalog_kernel();
    let alpha = parameters.branching[0];
    let request = |parameters: &HawkesParameters, earlier: f64, later: f64, window_end: f64| {
        ReleaseComparisonRequest {
            parameters: parameters.clone(),
            challenge: stepped_challenge(1.0),
            earlier,
            later,
            window_end,
        }
    };
    let compared = compare(request(&parameters, 10.0, 13.0, 15.0)).expect("the control");
    assert_eq!(compared.reading.status, DiagnosticStatus::Agreed);
    let choice = compared.comparison.expect("an agreed reading licenses the comparison");
    // Remaining horizons 5 and 2 at decay one half.
    assert!((choice.earlier_direct - alpha * (1.0 - (-2.5_f64).exp())).abs() < 1e-12);
    assert!((choice.later_direct - alpha * (1.0 - (-1.0_f64).exp())).abs() < 1e-12);
    assert!(choice.earlier_direct > choice.later_direct);
    assert_eq!(choice.greater_descendant_release, Some(0), "the earlier release leaves more time");

    for (earlier, later, window_end) in
        [(13.0, 10.0, 15.0), (10.0, 10.0, 15.0), (10.0, 16.0, 15.0), (10.0, 13.0, f64::INFINITY)]
    {
        assert!(
            compare(request(&parameters, earlier, later, window_end)).is_err(),
            "{earlier}, {later}, {window_end}"
        );
    }
    assert!(
        invalid(&compare(request(&parameters, 13.0, 10.0, 15.0))),
        "unordered times are an invalid request"
    );
    let mut other = parameters.clone();
    other.branching[0] = alpha * 0.5;
    assert!(
        invalid(&compare(request(&other, 10.0, 13.0, 15.0))),
        "a kernel that does not reproduce the retained reading"
    );

    let withheld = compare(ReleaseComparisonRequest {
        challenge: stepped_challenge(0.05),
        ..request(&parameters, 10.0, 13.0, 15.0)
    })
    .expect("a withheld reading is a result, not an error");
    assert_eq!(withheld.reading.status, DiagnosticStatus::Withheld);
    assert!(withheld.comparison.is_none(), "a withheld reading licenses no comparison");
}

// -- transport scenarios ---------------------------------------------------------------------------

const Z: u32 = 0;
const X: u32 = 1;
const Y: u32 = 2;

/// `z ~ Bern(pz)`, `u ~ Bern(pu)`; `x | z, u ~ Bern(px[z][u])`; `y | x, z, u ~ Bern(py[x][z][u])`.
#[derive(Clone, Copy)]
struct Scm {
    pz: f64,
    pu: f64,
    px: [[f64; 2]; 2],
    py: [[[f64; 2]; 2]; 2],
}

fn base_scm() -> Scm {
    Scm {
        pz: 0.3,
        pu: 0.4,
        px: [[0.2, 0.7], [0.5, 0.9]],
        py: [[[0.1, 0.4], [0.3, 0.6]], [[0.5, 0.8], [0.35, 0.95]]],
    }
}

fn pr(p: f64, one: usize) -> f64 {
    if one == 1 { p } else { 1.0 - p }
}

fn binary_axis(variable: u32) -> DiscreteAxis {
    DiscreteAxis { variable: v(variable), values: Arc::from([Value::f64(0.0), Value::f64(1.0)]) }
}

/// The source experiment `P_s(z, y | do(x = 1))` and the target joint `P*(z, x, y)`.
fn scenario_laws(source: &Scm, target: &Scm) -> ExactTransportData {
    let mut experiment = Vec::new();
    for z in 0..2 {
        for y in 0..2 {
            let given: f64 = (0..2).map(|u| pr(source.pu, u) * source.py[1][z][u]).sum();
            experiment.push(pr(source.pz, z) * pr(given, y));
        }
    }
    let mut joint = Vec::new();
    for z in 0..2 {
        for x in 0..2 {
            for y in 0..2 {
                joint.push(
                    (0..2)
                        .map(|u| {
                            pr(target.pz, z)
                                * pr(target.pu, u)
                                * pr(target.px[z][u], x)
                                * pr(target.py[x][z][u], y)
                        })
                        .sum::<f64>(),
                );
            }
        }
    }
    ExactTransportData::try_new(
        vec![
            ExactDiscreteLaw::try_new(
                "source",
                RegimeId::from_raw(1),
                [InterventionAssignment::concrete(v(X), Value::f64(1.0))],
                vec![binary_axis(Z), binary_axis(Y)],
                experiment,
                "trial",
                LawTolerance::default(),
            )
            .unwrap(),
            ExactDiscreteLaw::try_new(
                "target",
                RegimeId::from_raw(0),
                [],
                vec![binary_axis(Z), binary_axis(X), binary_axis(Y)],
                joint,
                "target",
                LawTolerance::default(),
            )
            .unwrap(),
        ],
        1000,
    )
    .unwrap()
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

fn scenario_set(name: &str, selections: &[u32]) -> TransportScenarioSet {
    let mut graph = Admg::with_variables(3);
    for (a, b) in [(Z, X), (Z, Y), (X, Y)] {
        graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    graph.insert_bidirected(DenseNodeId::from_raw(X), DenseNodeId::from_raw(Y)).unwrap();
    let coordinates: Arc<[ScenarioCoordinate]> = [(Z, "z"), (X, "x"), (Y, "y")]
        .iter()
        .map(|(id, label)| ScenarioCoordinate {
            variable: v(*id),
            name: Arc::from(*label),
            domain: VariableDomain::Binary,
            unit: None,
        })
        .collect::<Vec<_>>()
        .into();
    TransportScenarioSet::try_new(vec![TransportScenario {
        name: Arc::from(name),
        diagram: SelectionDiagram::try_new(
            graph,
            Arc::<[VariableId]>::from(selections.iter().copied().map(v).collect::<Vec<_>>()),
        )
        .unwrap(),
        weight: None,
        coordinates,
    }])
    .unwrap()
}

fn prepared_scenarios(
    name: &str,
    selections: &[u32],
    target: &Scm,
) -> antecedent::PreparedTransportScenarios {
    let catalog = EvidenceCatalog::try_new(
        [],
        vec![regime(1, "source", &[X], &[Z, Y]), regime(0, "target", &[], &[Z, X, Y])],
        [],
        None,
    )
    .unwrap();
    StudyBuilder::transport_scenarios(
        &scenario_set(name, selections),
        ClassicalTransportQuery {
            outcomes: Arc::from([v(Y)]),
            treatments: Arc::from([v(X)]),
            source: Arc::from("source"),
            target: Arc::from("target"),
        },
        EvidenceSearch { catalog, budget: SearchLimits { operations: 100_000, depth: 256 } },
        scenario_laws(&base_scm(), target),
        Assignment::from_pairs([(v(X), Value::f64(1.0))]),
        ExactEvaluationLimits::default(),
        &ctx(),
    )
    .expect("the scenario set compiles")
}

/// The invariance report describes the decided scenario set beside its evaluated report: a
/// report of another set (other scenario names) or a report with a scenario removed does not
/// describe the prepared decision and is refused; the report of the prepared set itself lists
/// its identified scenario.
#[test]
fn scenario_invariance_refuses_a_report_that_does_not_describe_the_prepared_set() {
    let ctx = ctx();
    let mut shifted = base_scm();
    shifted.pz = 0.7;
    let direct = prepared_scenarios("direct", &[], &base_scm());
    let on_z = prepared_scenarios("on_z", &[Z], &shifted);
    let direct_report = direct.estimate(&ctx).expect("the direct set evaluates");
    let on_z_report = on_z.estimate(&ctx).expect("the shifted set evaluates");

    let invariance = StudyBuilder::scenario_invariance(direct.prepared(), &direct_report, &ctx)
        .expect("the report of the prepared set");
    let listed = &invariance.scenario("direct").expect("the scenario is reported").report;
    assert_eq!(listed.status(), "identified");

    let other = StudyBuilder::scenario_invariance(direct.prepared(), &on_z_report, &ctx);
    let error = other.expect_err("a report of another scenario set");
    assert!(format!("{error:?}").contains("does not describe"), "{error:?}");

    let mut truncated = direct_report.clone();
    truncated.scenarios.clear();
    assert!(
        StudyBuilder::scenario_invariance(direct.prepared(), &truncated, &ctx).is_err(),
        "a report with its scenarios removed"
    );
    assert!(
        StudyBuilder::scenario_invariance(on_z.prepared(), &on_z_report, &ctx).is_ok(),
        "the other set under its own report"
    );
}

// -- cross-world execution -------------------------------------------------------------------------

/// Mediation: `X = U_X` (0.5), the mediator has response types `[0.3, 0.4, 0.1, 0.2]` of `X`,
/// and `Y = M` when `U_Y = 0` (0.75) and `Y = X` when `U_Y = 1` (0.25).
fn mediation() -> FiniteScm {
    FiniteScm {
        population: "trial-population".to_owned(),
        history: "baseline-regime".to_owned(),
        exogenous: vec![
            ExogenousVariable { name: "u_x".to_owned(), pmf: vec![0.5, 0.5] },
            ExogenousVariable { name: "u_m".to_owned(), pmf: vec![0.3, 0.4, 0.1, 0.2] },
            ExogenousVariable { name: "u_y".to_owned(), pmf: vec![0.75, 0.25] },
        ],
        variables: vec![
            FiniteVariable {
                name: "x".to_owned(),
                levels: 2,
                parents: vec![],
                exogenous: 0,
                table: vec![0, 1],
            },
            FiniteVariable {
                name: "m".to_owned(),
                levels: 2,
                parents: vec![0],
                exogenous: 1,
                table: vec![0, 0, 0, 1, 1, 0, 1, 1],
            },
            FiniteVariable {
                name: "y".to_owned(),
                levels: 2,
                parents: vec![0, 1],
                exogenous: 2,
                table: vec![0, 1, 0, 1, 0, 0, 1, 1],
            },
        ],
    }
}

fn finite_request() -> FiniteExecutionRequest {
    let scm = mediation();
    FiniteExecutionRequest {
        evidence_history: scm.history.clone(),
        scm,
        units: vec![FactualUnit { unit: "cohort-mean".to_owned(), observed: vec![] }],
        worlds: vec![
            FiniteWorld {
                name: "x1_with_m_of_x0".to_owned(),
                interventions: vec![(0, 1)],
                routes: vec![WorldRoute { parent: 1, child: 2, source: 1 }],
            },
            FiniteWorld { name: "x0".to_owned(), interventions: vec![(0, 0)], routes: vec![] },
        ],
        quantity: FiniteQuantity::MeanContrast { plus: (0, 2), minus: (1, 2) },
        coupling: NoiseCoupling::SharedAbducedExogenous,
        exogenous: ExogenousInference::ExactEnumeration,
        target_population: None,
        reading: RequestedReading::Point,
    }
}

/// Sealing executes under coupled worlds only. The natural direct effect is
/// `E[Y_{x1, M_x0}] - E[Y_{x0}] = (0.75 * 0.3 + 0.25) - 0.225 = 0.25`. A joint event of two
/// worlds under independent per-world noise is refused with `joint_law_required` and a remedy,
/// and the same event under shared abduced noise is admitted with the mass `0.25` (only
/// `U_Y = 1` separates `Y_{x1, M_x0} = 1` from `Y_{x0} = 0`). A history, population or
/// intervention that the declaration does not hold is refused.
#[test]
fn a_cross_world_request_is_sealed_only_under_coupled_worlds_and_a_held_declaration() {
    let ctx = ctx();
    let sealed = CrossWorldExecution::seal(&finite_request(), &ctx).expect("the control");
    assert!((sealed.result().value - 0.25).abs() < 1e-12, "{}", sealed.result().value);
    assert_eq!(sealed.result().label, "point_only");

    let mut joint = finite_request();
    joint.quantity = FiniteQuantity::JointProbability(vec![
        WorldAtom { world: 0, variable: 2, level: 1 },
        WorldAtom { world: 1, variable: 2, level: 0 },
    ]);
    joint.coupling = NoiseCoupling::IndependentWorldNoise;
    let refused = CrossWorldExecution::seal(&joint, &ctx).expect_err("independent noise");
    let refusal = refused.refusal().expect("a typed refusal");
    assert_eq!(refusal.code, "joint_law_required");
    assert!(refusal.remedy.is_some(), "a refusal names what would admit it");
    joint.coupling = NoiseCoupling::SharedAbducedExogenous;
    let coupled = CrossWorldExecution::seal(&joint, &ctx).expect("the coupled control");
    assert!((coupled.result().value - 0.25).abs() < 1e-12, "{}", coupled.result().value);

    let mut other_history = finite_request();
    other_history.evidence_history = "another-regime".to_owned();
    assert!(
        CrossWorldExecution::seal(&other_history, &ctx).is_err(),
        "evidence of another history"
    );
    let mut other_population = finite_request();
    other_population.target_population = Some("another-population".to_owned());
    assert!(
        CrossWorldExecution::seal(&other_population, &ctx).is_err(),
        "a population the model does not describe"
    );
    let mut unknown_variable = finite_request();
    unknown_variable.worlds[1].interventions = vec![(7, 0)];
    assert!(CrossWorldExecution::seal(&unknown_variable, &ctx).is_err(), "an unknown variable");
    let mut unknown_level = finite_request();
    unknown_level.worlds[1].interventions = vec![(0, 5)];
    assert!(CrossWorldExecution::seal(&unknown_level, &ctx).is_err(), "a level of no variable");
}

// -- temporal counterfactuals ----------------------------------------------------------------------

/// `L0 = 1 + u0`, `L1 = 0.5 + 0.8 L0 + 1.5 A0 + u1`,
/// `Y = -1 + 0.5 L0 + 0.7 A0 + 2 L1 + 1.2 A1 + u2`, nodes `[L0, A0, L1, A1, Y]`.
fn simulate(noise: [f64; 3], a: [f64; 2]) -> [f64; 5] {
    let l0 = 1.0 + noise[0];
    let l1 = 0.5 + 0.8 * l0 + 1.5 * a[0] + noise[1];
    let y = -1.0 + 0.5 * l0 + 0.7 * a[0] + 2.0 * l1 + 1.2 * a[1] + noise[2];
    [l0, a[0], l1, a[1], y]
}

const NOISE: [[f64; 3]; 4] =
    [[0.3, -0.2, 0.5], [-0.4, 0.6, -0.1], [0.0, 0.1, 0.9], [1.1, -0.7, -0.3]];
const FACTUAL_ACTIONS: [[f64; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];

fn unit_names() -> Vec<String> {
    (0..4).map(|i| format!("unit-{i}")).collect()
}

fn general_mechanism(node: u32, intercept: f64, parents: &[(u32, f64)]) -> GeneralMechanismWire {
    GeneralMechanismWire {
        node,
        intercept,
        parent_coefficients: parents.to_vec(),
        noise_halfwidth: None,
    }
}

fn general_request() -> GeneralTemporalRequestWire {
    GeneralTemporalRequestWire {
        horizon: 2,
        latent_confounding: false,
        fit: GeneralFitWire {
            fit_id: "fit-known-coefficients".into(),
            mechanisms: vec![
                general_mechanism(0, 1.0, &[]),
                general_mechanism(2, 0.5, &[(0, 0.8), (1, 1.5)]),
                general_mechanism(4, -1.0, &[(0, 0.5), (1, 0.7), (2, 2.0), (3, 1.2)]),
            ],
        },
        snapshot: "snapshot-1".into(),
        factual: (0..4)
            .map(|i| GeneralFactualUnitWire {
                unit: format!("unit-{i}"),
                history: format!("hist-{i}"),
                times: vec![0, 1],
                values: simulate(NOISE[i], FACTUAL_ACTIONS[i]).to_vec(),
            })
            .collect(),
        worlds: vec![
            GeneralWorldWire {
                name: "always_treat".into(),
                times: vec![0, 1],
                actions: vec![1.0, 1.0],
                units: unit_names(),
            },
            GeneralWorldWire {
                name: "never_treat".into(),
                times: vec![0, 1],
                actions: vec![0.0, 0.0],
                units: unit_names(),
            },
        ],
    }
}

fn general_refusal(request: &GeneralTemporalRequestWire) -> (String, String) {
    let error = GeneralTemporalCounterfactual::evaluate(request, &ctx())
        .expect_err("a request the evaluator refuses");
    let wire = error.refusal().expect("a typed refusal");
    (wire.code, wire.detail)
}

/// The general evaluator abduces each unit once and replays every named action history against
/// it: the per-unit contrast of always treating over never treating is
/// `0.7 + 2 * 1.5 + 1.2 = 4.9`. It refuses latent confounding, a zero horizon, a unit missing
/// from a world, a world on other times than the factual ones, a non-finite history, a repeated
/// world name and a factual history outside a declared noise support, each under its own code
/// and detail; the control that differs only in that value is admitted.
#[test]
fn a_general_temporal_request_refuses_what_its_evaluator_refuses() {
    let ctx = ctx();
    let evaluated =
        GeneralTemporalCounterfactual::evaluate(&general_request(), &ctx).expect("the control");
    let contrast = evaluated.result().mean_contrast(0, 1).expect("two worlds");
    assert!((contrast - 4.9).abs() < 1e-9, "{contrast}");

    let unsupported = reason_code!("route_not_supported");
    let invalid_argument = reason_code!("invalid_argument");

    let mut latent = general_request();
    latent.latent_confounding = true;
    assert_eq!(
        general_refusal(&latent),
        (unsupported.to_owned(), detail::LATENT_CONFOUNDING.to_owned())
    );

    let mut flat = general_request();
    flat.horizon = 0;
    assert_eq!(
        general_refusal(&flat),
        (invalid_argument.to_owned(), detail::INVALID_GRAPH.to_owned())
    );

    let mut unpaired = general_request();
    unpaired.worlds[1].units.pop();
    assert_eq!(
        general_refusal(&unpaired),
        (unsupported.to_owned(), detail::UNPAIRED_HISTORIES.to_owned())
    );

    let mut misaligned = general_request();
    misaligned.worlds[0].times = vec![0, 2];
    assert_eq!(
        general_refusal(&misaligned),
        (unsupported.to_owned(), detail::TIME_MISALIGNED.to_owned())
    );

    let mut not_finite = general_request();
    not_finite.factual[2].values[4] = f64::NAN;
    assert_eq!(
        general_refusal(&not_finite),
        (invalid_argument.to_owned(), detail::NON_FINITE_HISTORY.to_owned())
    );

    let mut repeated = general_request();
    repeated.worlds[1].name = "always_treat".into();
    assert_eq!(
        general_refusal(&repeated),
        (invalid_argument.to_owned(), detail::HISTORY_NAME_INVALID.to_owned())
    );

    // A declared noise support of 1.5 holds every residual of node 0 (the largest is 1.1);
    // a support of 0.5 is broken by unit-3 alone, and the refusal carries that witness.
    let mut bounded = general_request();
    bounded.fit.mechanisms[0].noise_halfwidth = Some(1.5);
    assert!(GeneralTemporalCounterfactual::evaluate(&bounded, &ctx).is_ok(), "within the support");
    bounded.fit.mechanisms[0].noise_halfwidth = Some(0.5);
    let error = GeneralTemporalCounterfactual::evaluate(&bounded, &ctx).expect_err("refuted");
    let wire = error.refusal().expect("a typed refusal");
    assert_eq!((wire.code.as_str(), wire.detail.as_str()), (unsupported, detail::REFUTING_HISTORY));
    let witness = wire.witness.expect("the refusal retains its witness");
    assert_eq!(witness.unit.as_deref(), Some("unit-3"));
    assert!((witness.residual.expect("a residual") - 1.1).abs() < 1e-9);
    assert_eq!(witness.bound, Some(0.5));
}

fn temporal_mechanism(
    node: &str,
    intercept: f64,
    parents: &[(&str, f64)],
) -> TemporalCounterfactualMechanismWire {
    TemporalCounterfactualMechanismWire {
        node: node.into(),
        intercept,
        parent_coefficients: parents.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
        noise_halfwidth: None,
    }
}

fn temporal_request() -> TemporalCounterfactualRequestWire {
    let units = unit_names();
    let edges = [
        ("covariate_0", "covariate_1"),
        ("action_0", "covariate_1"),
        ("covariate_0", "outcome"),
        ("action_0", "outcome"),
        ("covariate_1", "outcome"),
        ("action_1", "outcome"),
    ]
    .iter()
    .map(|(p, c)| ((*p).to_owned(), (*c).to_owned()))
    .collect();
    TemporalCounterfactualRequestWire {
        graph: CounterfactualTemporalGraphWire { horizon: 2, edges, latent_confounding: false },
        fit: FitWire {
            fit_id: "fit-known-coefficients".into(),
            mechanisms: vec![
                temporal_mechanism("covariate_0", 1.0, &[]),
                temporal_mechanism("covariate_1", 0.5, &[("covariate_0", 0.8), ("action_0", 1.5)]),
                temporal_mechanism(
                    "outcome",
                    -1.0,
                    &[
                        ("covariate_0", 0.5),
                        ("action_0", 0.7),
                        ("covariate_1", 2.0),
                        ("action_1", 1.2),
                    ],
                ),
            ],
        },
        snapshot: "snapshot-1".into(),
        factual: (0..4)
            .map(|i| FactualUnitWire {
                unit: units[i].clone(),
                history: format!("hist-{i}"),
                times: [0, 1],
                values: simulate(NOISE[i], FACTUAL_ACTIONS[i]),
            })
            .collect(),
        plus: ActionHistoryWire {
            name: "always_treat".into(),
            times: [0, 1],
            actions: [1.0, 1.0],
            units: units.clone(),
        },
        minus: ActionHistoryWire {
            name: "never_treat".into(),
            times: [0, 1],
            actions: [0.0, 0.0],
            units,
        },
    }
}

/// Run `request` on `executor` through the selective temporal route, which delegates to the
/// staged executor.
fn execute(
    executor: &mut TemporalExecutor,
    request: &TemporalCounterfactualRequestWire,
) -> Result<SelectiveTemporalReport, TemporalCounterfactualArtifactError> {
    temporal_counterfactual::execute_selective(executor, request, &ctx())
}

fn temporal_refusal(
    executor: &mut TemporalExecutor,
    request: &TemporalCounterfactualRequestWire,
) -> (String, String) {
    let error = execute(executor, request).expect_err("a request the executor refuses");
    let wire = error.refusal().expect("a typed refusal");
    (wire.code, wire.detail)
}

/// The staged temporal executor reports each unit's final outcome under both histories from its
/// own abduced noise: the always-treat over never-treat contrast of every unit is
/// `0.7 + 2 * 1.5 + 1.2 = 4.9`. A request it refuses (latent confounding, a unit missing from a
/// history, a history on other times, a non-finite factual value) leaves what the executor
/// retained and counted unchanged, a fit that omits a node is refused, an executor that retains
/// nothing abduces again, and the one that retains reuses the abduction of an identical request.
#[test]
fn a_selective_temporal_request_refuses_and_keeps_the_retained_state() {
    let mut executor = TemporalExecutor::new();
    let first = execute(&mut executor, &temporal_request()).expect("the control");
    assert!((first.report.mean_contrast - 4.9).abs() < 1e-9, "{}", first.report.mean_contrast);
    let second = execute(&mut executor, &temporal_request()).expect("an identical request");
    assert!(second.execution.work.abductions_reused > 0, "the abduction is reused");
    let (retained, counters) = (executor.retained_len(), executor.counters());
    assert!(retained > 0);

    let unsupported = reason_code!("route_not_supported");
    let mut latent = temporal_request();
    latent.graph.latent_confounding = true;
    assert_eq!(
        temporal_refusal(&mut executor, &latent),
        (unsupported.to_owned(), detail::LATENT_CONFOUNDING.to_owned())
    );
    let mut unpaired = temporal_request();
    unpaired.minus.units.pop();
    assert_eq!(
        temporal_refusal(&mut executor, &unpaired),
        (unsupported.to_owned(), detail::UNPAIRED_HISTORIES.to_owned())
    );
    let mut misaligned = temporal_request();
    misaligned.plus.times = [0, 2];
    assert_eq!(
        temporal_refusal(&mut executor, &misaligned),
        (unsupported.to_owned(), detail::TIME_MISALIGNED.to_owned())
    );
    let mut not_finite = temporal_request();
    not_finite.factual[1].values[4] = f64::INFINITY;
    assert_eq!(
        temporal_refusal(&mut executor, &not_finite),
        (reason_code!("invalid_argument").to_owned(), detail::NON_FINITE_HISTORY.to_owned())
    );
    let mut missing_node = temporal_request();
    missing_node.fit.mechanisms.pop();
    let (code, _) = temporal_refusal(&mut executor, &missing_node);
    assert_eq!(code, reason_code!("invalid_argument"));

    assert_eq!(executor.retained_len(), retained, "a refusal retains nothing");
    assert_eq!(executor.counters().abductions, counters.abductions);
    assert_eq!(executor.counters().abductions_reused, counters.abductions_reused);

    let mut forgetful = TemporalExecutor::with_max_retained(0);
    execute(&mut forgetful, &temporal_request()).expect("a first run");
    let again = execute(&mut forgetful, &temporal_request()).expect("a second run");
    assert_eq!(forgetful.retained_len(), 0, "zero retains nothing");
    assert_eq!(again.execution.work.abductions_reused, 0, "every request abduces again");
}

// -- nested counterfactual -------------------------------------------------------------------------

const ROWS: usize = 300;

/// `x -> y`, `x -> z`, `y -> z`, linear with bounded wiggles of mean near zero:
/// `y = 1 + 2 x + e_y`, `z = -0.5 + 0.7 x + 1.5 y + e_z`.
fn linear_table() -> (TabularData, Dag) {
    let x: Vec<f64> =
        (0..ROWS).map(|i| (i % 17) as f64 * 0.2 - 1.6 + 0.2 * (i as f64 * 1.3).cos()).collect();
    let y: Vec<f64> = (0..ROWS).map(|i| 1.0 + 2.0 * x[i] + 0.4 * (i as f64 * 0.37).sin()).collect();
    let z: Vec<f64> =
        (0..ROWS).map(|i| -0.5 + 0.7 * x[i] + 1.5 * y[i] + 0.4 * (i as f64 * 0.91).cos()).collect();
    let data = TabularData::from_f64_columns([
        ("x", x.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(3);
    for (from, to) in [(0, 1), (0, 2), (1, 2)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    (data, graph)
}

fn hard(variable: u32, level: f64) -> Intervention {
    Intervention::set(v(variable), Value::f64(level))
}

/// The nested query `Y_{inner, F_{outer}}` freezes each node of the frozen set at its outer
/// value and re-evaluates every other node under the inner intervention; a frozen node cannot
/// be the outcome or an inner target, and every named variable must exist. With the mediator
/// `y` frozen at `do(x = 0)`, the inner `do(x = 1)` reads `z = -0.5 + 0.7 + 1.5 * mean(y_0)`,
/// near `-0.5 + 0.7 + 1.5 * 1 = 1.7` (the abducted noise has mean zero); with nothing frozen
/// the same intervention reads `-0.5 + 0.7 + 1.5 * 3 = 4.7`.
#[test]
fn a_nested_counterfactual_refuses_freeze_sets_and_variables_outside_its_model() {
    std::thread::Builder::new()
        .stack_size(32 * 1024 * 1024)
        .spawn(|| {
            let ctx = ctx();
            let (data, graph) = linear_table();
            let fitted = fit_gcm(graph, &data).expect("the model fits");
            let engine = CounterfactualEngine::new(fitted.model.clone());
            let exo = engine.abduct(&data, AbductionMissingPolicy::Error, &ctx).expect("abduces");
            let mut ws = MechanismWorkspace::default();
            let (outer, inner) = ([hard(0, 0.0)], [hard(0, 1.0)]);
            let mut nested = |frozen: &[VariableId], outcome: VariableId| {
                let spec = NestedSpec { outer: &outer, inner: &inner, frozen, outcome };
                gcm::nested_counterfactual_with_exo(&engine, &exo, &spec, &mut ws, &ctx)
            };

            let mediated = nested(&[v(1)], v(2)).expect("the mediation control");
            assert!((mediated - 1.7).abs() < 0.4, "{mediated}");
            let direct = nested(&[], v(2)).expect("nothing frozen");
            assert!((direct - 4.7).abs() < 0.4, "{direct}");

            assert!(nested(&[v(2)], v(2)).is_err(), "the outcome frozen");
            assert!(nested(&[v(0)], v(2)).is_err(), "an inner target frozen");
            assert!(nested(&[v(9)], v(2)).is_err(), "a frozen variable the model lacks");
            assert!(nested(&[v(1)], v(9)).is_err(), "an outcome the model lacks");
        })
        .unwrap()
        .join()
        .unwrap();
}

// -- external cyclic -------------------------------------------------------------------------------

fn builtin(id: &str, weights: Vec<f64>) -> SystemEquation {
    SystemEquation::Builtin {
        equation: Equation {
            id: id.to_owned(),
            intercept: 0.0,
            weights,
            activation: Activation::Tanh,
            expression: None,
            parameters: vec![],
        },
    }
}

/// `a = tanh(0.5 b) + u_a`, `b = tanh(0.7 a) + u_b`, with `b` clamped by each world.
fn cyclic_request() -> ExternalCyclicRequest {
    ExternalCyclicRequest {
        system: ExternalFeedbackSystem {
            equations: vec![builtin("a", vec![0.0, 0.5]), builtin("b", vec![0.7, 0.0])],
            noise_covariance: vec![1.0, 0.0, 0.0, 1.0],
        },
        fit: None,
        worlds: vec![
            vec![Clamp { variable: 1, value: 0.8 }],
            vec![Clamp { variable: 1, value: -0.8 }],
        ],
        noise: vec![vec![0.1, 0.0]],
        initial: vec![0.0; 2],
        policy: SolvePolicy::default(),
        factual: None,
    }
}

fn cyclic_invalid(edit: impl FnOnce(&mut ExternalCyclicRequest)) -> bool {
    let mut request = cyclic_request();
    edit(&mut request);
    matches!(
        ExternalCyclicRequest::execute(&request, None, &ctx()),
        Err(ExternalCyclicArtifactError::Invalid(_))
    )
}

/// An external-cyclic request is retained with a nonempty world list, aligned disturbances of
/// the system's order, an initial state and a factual state of that order, all finite. With
/// `b` clamped at `c`, the equilibrium of `a` is `tanh(0.5 c) + u_a`, so the two worlds read
/// `tanh(0.4) + 0.1` and `tanh(-0.4) + 0.1` in the order requested, and reordering the worlds
/// changes the identity of the request.
#[test]
fn an_external_cyclic_request_refuses_shapes_outside_its_limits_and_keeps_world_order() {
    let ctx = ctx();
    let request = cyclic_request();
    let report = ExternalCyclicRequest::execute(&request, None, &ctx).expect("the control");
    assert_eq!(report.identity, request.identity().expect("an identity"));
    assert_eq!(report.claim, "specified_or_fitted_model_conditional");
    let [first, second] = [&report.worlds[0][0], &report.worlds[1][0]];
    assert!((first.values[0] - (0.4_f64.tanh() + 0.1)).abs() < 1e-9, "{:?}", first.values);
    assert!((first.values[1] - 0.8).abs() < 1e-12, "the clamped variable keeps its value");
    assert!((second.values[0] - ((-0.4_f64).tanh() + 0.1)).abs() < 1e-9, "{:?}", second.values);

    let mut reordered = cyclic_request();
    reordered.worlds.reverse();
    assert_ne!(
        request.identity().unwrap(),
        reordered.identity().unwrap(),
        "world order is meaning"
    );
    assert_eq!(request.identity().unwrap(), cyclic_request().identity().unwrap());

    assert!(cyclic_invalid(|r| r.worlds.clear()), "no world");
    assert!(cyclic_invalid(|r| r.noise.clear()), "no disturbance");
    assert!(cyclic_invalid(|r| r.initial = vec![0.0; 3]), "an initial state of the wrong order");
    assert!(cyclic_invalid(|r| r.initial[0] = f64::NAN), "a non-finite initial state");
    assert!(cyclic_invalid(|r| r.noise[0] = vec![0.1]), "a disturbance of the wrong order");
    assert!(cyclic_invalid(|r| r.noise[0][1] = f64::INFINITY), "a non-finite disturbance");
    assert!(cyclic_invalid(|r| r.factual = Some(vec![0.0])), "a factual state of the wrong order");
    assert!(
        cyclic_invalid(|r| r.factual = Some(vec![0.0, f64::NAN])),
        "a non-finite factual state"
    );
    let mut off_the_system = cyclic_request();
    off_the_system.worlds[0][0].variable = 5;
    assert!(
        ExternalCyclicRequest::execute(&off_the_system, None, &ctx).is_err(),
        "a clamp on a variable the system lacks"
    );
}

// -- PAG identification ----------------------------------------------------------------------------

/// Five variables `X, Z, Y, W, T` of the published conditional-obstruction graph, with the
/// intervention on `X`, the outcome `Y` and the observed `Z`.
fn pag_problem() -> PagIdentificationProblem {
    use Endpoint::{Arrow, Circle, Tail};
    let mut graph = Pag::with_variables(5);
    for (a, b, at_a, at_b) in [
        (0, 1, Circle, Circle),
        (0, 3, Arrow, Circle),
        (0, 4, Arrow, Circle),
        (1, 2, Tail, Arrow),
        (1, 3, Arrow, Circle),
        (1, 4, Arrow, Circle),
        (2, 3, Arrow, Tail),
    ] {
        graph
            .insert_marked(MarkedEdge {
                a: DenseNodeId::from_raw(a),
                b: DenseNodeId::from_raw(b),
                at_a,
                at_b,
                middle: MiddleMark::Empty,
            })
            .unwrap();
    }
    PagIdentificationProblem {
        graph: antecedent_io::pag_to_wire(&graph).unwrap(),
        names: ["X", "Z", "Y", "W", "T"].map(String::from).to_vec(),
        actions: vec![0],
        outcomes: vec![2],
        given: vec![1],
        population: "observed".into(),
    }
}

fn pag_refused(edit: impl FnOnce(&mut PagIdentificationProblem)) -> bool {
    let mut problem = pag_problem();
    edit(&mut problem);
    matches!(PagIdentificationArtifact::execute(problem, &ctx()), Err(PagReplayError::Invalid(_)))
}

/// A direct PAG identification declares unique names for the graph's variables, a population,
/// an outcome and sorted, disjoint, in-range action, outcome and observed sets. A search that
/// exhausts a caller's work budget is an error from `execute` and a retained, reproducible
/// resource stop from `execute_retaining_stop`, whose identity differs from the completed
/// result of the same problem; repeating the same problem repeats the identity.
#[test]
fn a_pag_identification_refuses_declarations_and_retains_a_stop_only_on_request() {
    let ctx = ctx();
    let problem = pag_problem();
    let completed = PagIdentificationArtifact::execute(problem.clone(), &ctx).expect("the control");
    assert!(matches!(completed.proof(), PagIdentificationProof::ConditionalObstruction { .. }));
    assert!(completed.work() > 0);
    assert_eq!(completed.problem(), &problem);
    let again = PagIdentificationArtifact::execute(problem.clone(), &ctx).expect("again");
    assert_eq!(completed.identity(), again.identity(), "the same problem, the same result");

    assert!(pag_refused(|p| p.outcomes.clear()), "no outcome");
    assert!(pag_refused(|p| p.outcomes = vec![0]), "an outcome that is also an action");
    assert!(pag_refused(|p| p.given = vec![0]), "an observed variable that is also an action");
    assert!(pag_refused(|p| p.given = vec![3, 1]), "an unsorted set");
    assert!(pag_refused(|p| p.given = vec![9]), "a variable outside the graph");
    assert!(
        pag_refused(|p| {
            p.names.pop();
        }),
        "fewer names than variables"
    );
    assert!(pag_refused(|p| p.names[1] = "X".into()), "a repeated name");
    assert!(pag_refused(|p| p.population = " ".into()), "an unnamed population");

    let tight = ctx.with_id_work_limit(2);
    let plain = PagIdentificationArtifact::execute(problem.clone(), &tight);
    assert!(
        matches!(plain, Err(PagReplayError::Identification(PagIdError::Budget(_)))),
        "an exhausted budget is an error from execute"
    );
    let stopped = PagIdentificationArtifact::execute_retaining_stop(problem.clone(), &tight)
        .expect("the stop is retained");
    assert!(matches!(
        stopped.proof(),
        PagIdentificationProof::ResourceStop {
            limit: PagResourceStop::Work,
            work_limit: 2,
            depth_limit: None,
            ..
        }
    ));
    assert_ne!(stopped.identity(), completed.identity(), "a stop is not the completed result");
    let untouched = PagIdentificationArtifact::execute_retaining_stop(problem, &ctx)
        .expect("under the default budget");
    assert!(matches!(untouched.proof(), PagIdentificationProof::ConditionalObstruction { .. }));
    assert_eq!(untouched.identity(), completed.identity(), "a budget that holds retains no stop");
}

// -- patient surrogate -----------------------------------------------------------------------------

fn design() -> PatientSurrogateDesign {
    PatientSurrogateDesign {
        trial_id: "trial-1".into(),
        population: "adults".into(),
        surrogate: "response".into(),
        outcome: "survival".into(),
        surrogate_visit: 1,
        outcome_visit: 2,
        control: "placebo".into(),
        treatment: "active".into(),
        consistency_and_no_interference: true,
        randomized_exchangeability: true,
        complete_joint_follow_up: true,
        monotone_surrogate: true,
    }
}

/// Cells in the order `(S, Y) = (0,0), (0,1), (1,0), (1,1)`.
const CONTROL: [u32; 4] = [6, 1, 2, 1];
const TREATMENT: [u32; 4] = [2, 0, 1, 7];

fn population_request(control: [u32; 4], treatment: [u32; 4]) -> PatientSurrogateRequest {
    PatientSurrogateRequest {
        design: design(),
        evidence: PatientSurrogateEvidence::PopulationJointLaw {
            evidence_id: "joint-law-1".into(),
            control_cells: control,
            treatment_cells: treatment,
        },
    }
}

fn sample_request(control: [u32; 4], treatment: [u32; 4]) -> PatientSurrogateRequest {
    let mut patients = Vec::new();
    for (treated, cells) in [(false, control), (true, treatment)] {
        for (cell, &count) in cells.iter().enumerate() {
            for _ in 0..count {
                patients.push(ObservedSurrogatePatient {
                    id: format!("patient-{}", patients.len()),
                    treated,
                    surrogate: cell / 2 == 1,
                    outcome: cell % 2 == 1,
                });
            }
        }
    }
    PatientSurrogateRequest {
        design: design(),
        evidence: PatientSurrogateEvidence::CompletePatientSample { patients },
    }
}

fn declaration_refused(edit: impl FnOnce(&mut PatientSurrogateRequest)) -> bool {
    let mut request = population_request(CONTROL, TREATMENT);
    edit(&mut request);
    matches!(request.evaluate(&ctx()), Err(PatientSurrogateError::Declaration(_)))
}

/// The monotone principal-stratum bound is closed form. With control cells `[6, 1, 2, 1]` and
/// treatment cells `[2, 0, 1, 7]` (ten patients per arm, scale 100): the improver mass is
/// `(1 + 7) * 10 - (2 + 1) * 10 = 50`, the least benefit mass is
/// `max(0, 6 * 10 - (100 - 7 * 10)) = 30` and the greatest is `min(60, 70, 50) = 50`, so the
/// sharp interval is `[0.6, 1]`. A declaration without distinct arms and ordered endpoints, a
/// premise, a named evidence source, a unique patient list or arm laws that identify the
/// stratum is refused with its own error.
#[test]
fn a_patient_surrogate_request_refuses_what_does_not_identify_the_principal_stratum() {
    let ctx = ctx();
    let result = population_request(CONTROL, TREATMENT).evaluate(&ctx).expect("the control");
    let bounds = result.bounds();
    assert_eq!(
        (
            bounds.lower_numerator,
            bounds.upper_numerator,
            bounds.improver_numerator,
            bounds.law_denominator
        ),
        (30, 50, 50, 100)
    );
    assert_eq!(bounds.endpoints(), [0.6, 1.0]);
    assert_eq!(result.reading(), PatientSurrogateReading::PopulationIdentification);
    // A threshold of one half lies below every compatible value, four fifths inside the set.
    assert_eq!(result.decide(1, 2).unwrap().reading, SurrogateThresholdReading::AllAtOrAbove);
    assert_eq!(result.decide(4, 5).unwrap().reading, SurrogateThresholdReading::Ambiguous);
    assert!(matches!(result.decide(1, 0), Err(PatientSurrogateError::Threshold)));
    assert!(matches!(result.decide(3, 2), Err(PatientSurrogateError::Threshold)));

    let sampled = sample_request(CONTROL, TREATMENT).evaluate(&ctx).expect("the sample control");
    assert_eq!(sampled.reading(), PatientSurrogateReading::EmpiricalPlugin);
    assert_eq!(sampled.bounds(), bounds, "the same counts give the same bound");
    assert!(
        matches!(sampled.decide(1, 2), Err(PatientSurrogateError::DecisionReading)),
        "an empirical plug-in is no population decision input"
    );

    assert!(declaration_refused(|r| r.design.outcome = r.design.surrogate.clone()), "one endpoint");
    assert!(declaration_refused(|r| r.design.treatment = r.design.control.clone()), "one arm");
    assert!(declaration_refused(|r| r.design.surrogate_visit = 0), "a surrogate at visit zero");
    assert!(
        declaration_refused(|r| r.design.outcome_visit = 1),
        "an outcome at the surrogate visit"
    );
    assert!(declaration_refused(|r| r.design.trial_id = " ".into()), "an unnamed trial");
    assert!(declaration_refused(|r| r.design.consistency_and_no_interference = false));
    assert!(declaration_refused(|r| r.design.randomized_exchangeability = false));
    assert!(declaration_refused(|r| r.design.complete_joint_follow_up = false));
    assert!(declaration_refused(|r| r.design.monotone_surrogate = false));
    assert!(
        declaration_refused(|r| {
            r.evidence = PatientSurrogateEvidence::PopulationJointLaw {
                evidence_id: String::new(),
                control_cells: CONTROL,
                treatment_cells: TREATMENT,
            };
        }),
        "a joint law of no named source"
    );
    let mut repeated = sample_request(CONTROL, TREATMENT);
    if let PatientSurrogateEvidence::CompletePatientSample { patients } = &mut repeated.evidence {
        patients[1].id = patients[0].id.clone();
    }
    assert!(matches!(repeated.evaluate(&ctx), Err(PatientSurrogateError::Declaration(_))));
    let empty = PatientSurrogateRequest {
        design: design(),
        evidence: PatientSurrogateEvidence::CompletePatientSample { patients: Vec::new() },
    };
    assert!(matches!(empty.evaluate(&ctx), Err(PatientSurrogateError::Resource)));

    assert!(matches!(
        population_request([0; 4], TREATMENT).evaluate(&ctx),
        Err(PatientSurrogateError::Identification(PrincipalSurrogateError::JointLaw))
    ));
    assert!(matches!(
        population_request([0, 0, 4, 0], [4, 0, 0, 0]).evaluate(&ctx),
        Err(PatientSurrogateError::Identification(PrincipalSurrogateError::Monotonicity))
    ));
    assert!(matches!(
        population_request([5, 0, 5, 0], [5, 0, 5, 0]).evaluate(&ctx),
        Err(PatientSurrogateError::Identification(PrincipalSurrogateError::EmptyImproverStratum))
    ));
}

/// The identity of an evaluated request binds the joint evidence: repeating the request repeats
/// the identity, and a change of one cell, of the named evidence or of an arm label gives
/// another.
#[test]
fn a_patient_surrogate_result_changes_identity_with_the_evidence_it_was_computed_from() {
    let ctx = ctx();
    let base = population_request(CONTROL, TREATMENT).evaluate(&ctx).unwrap();
    let repeated = population_request(CONTROL, TREATMENT).evaluate(&ctx).unwrap();
    assert_eq!(base.identity(), repeated.identity());
    assert_eq!(base.source_identity(), repeated.source_identity());

    let moved = population_request([6, 1, 2, 1], [2, 0, 2, 6]).evaluate(&ctx).unwrap();
    assert_ne!(base.source_identity(), moved.source_identity(), "a cell moved");
    assert_ne!(base.identity(), moved.identity());
    let mut renamed = population_request(CONTROL, TREATMENT);
    if let PatientSurrogateEvidence::PopulationJointLaw { evidence_id, .. } = &mut renamed.evidence
    {
        *evidence_id = "joint-law-2".into();
    }
    assert_ne!(base.source_identity(), renamed.evaluate(&ctx).unwrap().source_identity());
    let mut relabelled = population_request(CONTROL, TREATMENT);
    relabelled.design.treatment = "active-high".into();
    assert_ne!(base.source_identity(), relabelled.evaluate(&ctx).unwrap().source_identity());
}
