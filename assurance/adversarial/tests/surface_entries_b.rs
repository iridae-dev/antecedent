//! Entry points refuse what their documented rules refuse, and keep the identities their
//! documentation says they keep.
//!
//! Every case states its rule from the documentation or the `# Errors` section of the entry it
//! exercises (a transported estimate needs a certified identification, a carrier of
//! implementation-keyed noise cannot be ranked, a compact model refits only from its original
//! training rows and learner, a pooled error needs two validated sources) and checks it on
//! constructed inputs; no expected value comes from an earlier output. Each refusal is paired
//! with the valid control that differs from it in that one value.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(deprecated)]

use std::sync::Arc;

use antecedent::Study;
use antecedent::analysis::choice_ranking::{
    StudyCandidate, rank_studies, rank_studies_with_context,
};
use antecedent::analysis::cohort_decision::{
    CohortDecisionSource, CohortExpectation, fit_cohort_effect,
};
use antecedent::analysis::composition::{
    BundleBuilder, BundleError, BundleStage, export_bundle, refit_compact_bundle_model,
    refit_compact_model,
};
use antecedent::analysis::events::{
    Arrival, BaselineFeature, EventError, EventHistory, EventWindow, ExcitationChallenge,
    HawkesFitSpec, MarkPrototype, MarkedArrival, MarkedFitSpec, MarkedHistory, MarkedParameters,
};
use antecedent::analysis::predictive_assessment::calibration_diagnostics;
use antecedent::analysis::transport_sensitivity::{
    TransportSensitivityEntryRefusal, TransportSensitivityRequest, transport_range,
};
use antecedent::analysis::transported_measurement::{
    PooledDifferentialRequest, PopulationValidation, transport_pooled_differential_prevalence,
};
use antecedent::design::{
    ZTransportPlanSpec, ZTransportPlanningError, plan_z_transport_evidence,
    snapshot_z_transport_failure,
};
use antecedent::identify::{
    NotCertifiedCertificate, PopulationFactor, SidLimits, TransportCertificate, TransportFormula,
    TransportIdentification, ZTransportQuery,
};
use antecedent::inference::measurement_error::SoftExposureData;
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{
    Environment, EvidenceCatalog, ExecutionContext, InterventionAssignment, SupportStatus, Value,
    VariableCoordinate, VariableDomain, VariableId,
};
use antecedent_design::decision_reliability::{
    CohortUtilityDraws, JointLawDeclaration, JointLawStanding, OffPolicyReturnDraws,
    PointOnlyOutput, ProducerKind, ProducerOutput, RankingRequest, ReliabilityError, RolloutNoise,
    RolloutUtilityDraws, SourceParadigm, StreamPurpose, WithinStreamDependence, reach_carrier,
};
use antecedent_design::decision_transported_source::{
    TransportDeclaration, TransportedRefusal, TransportedResponse, TransportedRoute,
};
use antecedent_design::transport_sensitivity::{
    TransportRoute, TransportSensitivityRefusal, ViolationFamily,
};
use antecedent_estimate::cohort_linear_effect::FIT_PROCEDURE_ID;
use antecedent_estimate::measurement::SoftExposureCombination;
use antecedent_estimate::{EstimationError, ResponseGridInputs};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_validate::predictive_assessment::{
    DependenceDeclaration, FitDeclaration, ForecastLaw, Horizon, LawSource, ObservationKey,
    Outcome, PredictiveAssessmentSpec, PredictiveTarget, PredictorLaws, RealizedObservations,
    ScoreIntervalRequest, ScoreKind, ValidationDesign,
};
use antecedent_validate::target_native::{
    PosteriorPredictiveTarget, PriorSensitivityTarget, RefutationTarget, TargetQuadrant,
    posterior_predictive_target_check, prior_sensitivity_target_check,
};

fn ctx() -> ExecutionContext {
    ExecutionContext::production_default(0)
}

fn id(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

// -- a transported estimate needs a certified identification ------------------------------------

fn certified_identification() -> TransportIdentification {
    TransportIdentification::Transportable {
        formula: TransportFormula::Direct(PopulationFactor {
            regime: None,
            population: Arc::from("source"),
            variables: Arc::from([]),
            conditioned_on: Arc::from([]),
            interventions: Arc::from([]),
        }),
        certificate: TransportCertificate {
            rule: Arc::from("transport.sid.direct"),
            selection_targets: Arc::from([]),
            premises: Arc::from([]),
        },
    }
}

fn uncertified_identification() -> TransportIdentification {
    TransportIdentification::NotCertified(NotCertifiedCertificate {
        reason: Arc::from("transport.adversarial.refused"),
        witness: Arc::from([]),
        message: Arc::from("adversarial refusal explaining why identification failed"),
    })
}

fn not_certified_text<T>(what: &str, result: Result<T, EstimationError>) -> String {
    let error = result.err();
    assert_eq!(
        error.as_ref().map(std::mem::discriminant),
        Some(std::mem::discriminant(&EstimationError::NotCertified { message: String::new() })),
        "{what}: expected an uncertified identification refusal; got {error:?}"
    );
    let Some(EstimationError::NotCertified { message }) = error else {
        unreachable!("the refusal variant was checked")
    };
    message
}

/// A transported estimate is meaningful only once a sound formula was certified for the query:
/// an identification that is not certified is refused with the certificate's reason, by the
/// trial-to-target contrast and by the response grid, with and without an execution context;
/// the certified control is admitted, and a grid or selection probability outside its domain is
/// refused whatever the identification.
#[test]
fn a_transported_estimate_is_refused_without_a_certified_identification() {
    let ctx = ctx();
    let certified = certified_identification();
    let uncertified = uncertified_identification();

    let outcome = [1.0, 3.0, 0.0, 0.0];
    let treatment = [false, true, false, false];
    let trial = [true, true, false, false];
    let selection = [0.5; 4];
    let treatment_probability = [0.5; 4];
    let mu0 = [1.0; 4];
    let mu1 = [3.0; 4];
    let effect = |identification: &TransportIdentification| {
        antecedent::estimate::trial_to_target_effect_with_context(
            identification,
            &outcome,
            &treatment,
            &trial,
            &selection,
            &treatment_probability,
            Some((mu0.as_slice(), mu1.as_slice())),
            &ctx,
        )
    };
    assert!(effect(&certified).is_ok(), "the certified control is admitted");
    let text = not_certified_text("the trial-to-target contrast", effect(&uncertified));
    assert!(text.contains("transport.adversarial.refused"), "the refusal carries the reason");

    let observed = [1.0; 4];
    let target_regression = [0.5; 8];
    let weights = [1.0; 8];
    let grid = [0.0, 1.0];
    let non_finite_grid = [0.0, f64::NAN];
    let response = |identification: &TransportIdentification,
                    grid: &[f64],
                    selection: &[f64],
                    trial: &[bool]| {
        antecedent::estimate::transport_augmented_response_grid(
            identification,
            &outcome,
            trial,
            selection,
            &grid_inputs(grid, &observed, &target_regression, &weights),
        )
    };
    assert!(response(&certified, &grid, &selection, &trial).is_ok(), "the grid control");
    not_certified_text("the response grid", response(&uncertified, &grid, &selection, &trial));
    assert_eq!(
        response(&certified, &non_finite_grid, &selection, &trial).err(),
        Some(EstimationError::data_msg("transport response grid must be finite")),
        "a non-finite grid level"
    );
    assert_eq!(
        response(&certified, &grid, &[0.5, 1.0, 0.5, 0.5], &trial).err(),
        Some(EstimationError::refused_detail(
            "invalid_argument",
            antecedent_core::reason_details::transport_design::PROBABILITY_OUTSIDE_UNIT,
            "selection probabilities must lie strictly inside (0,1)",
        )),
        "a selection probability of one"
    );
    assert!(
        response(&certified, &grid, &selection, &[true; 4]).is_err(),
        "a sample without target rows"
    );

    let with_context = |identification: &TransportIdentification| {
        antecedent::estimate::transport_augmented_response_grid_with_context(
            identification,
            &outcome,
            &trial,
            &selection,
            &grid_inputs(&grid, &observed, &target_regression, &weights),
            &ctx,
        )
    };
    assert!(with_context(&certified).is_ok());
    not_certified_text("the response grid under a context", with_context(&uncertified));
}

fn grid_inputs<'a>(
    grid: &'a [f64],
    observed_regression: &'a [f64],
    target_regression: &'a [f64],
    response_weight: &'a [f64],
) -> ResponseGridInputs<'a> {
    ResponseGridInputs { grid, observed_regression, target_regression, response_weight }
}

// -- decision reliability: a producer's carrier states what it may claim ------------------------

fn utilities(scale: f64) -> Vec<f64> {
    (0..8).map(|i| f64::from(i) * scale + f64::from(i % 3)).collect()
}

fn cohort(joint_law: JointLawDeclaration, source: SourceParadigm) -> CohortUtilityDraws {
    CohortUtilityDraws {
        source_identity: "cohort-source".into(),
        utility_unit: "utility".into(),
        run_seed: 7,
        purpose: StreamPurpose::Selection,
        replicate: 0,
        label: "posterior".into(),
        source,
        joint_law,
        within_stream: WithinStreamDependence::Independent,
        actions: vec![("treat".into(), utilities(1.0)), ("wait".into(), utilities(2.0))],
        reported_means: Vec::new(),
        max_standard_errors: 3.0,
    }
}

fn rollout(noise: RolloutNoise) -> RolloutUtilityDraws {
    RolloutUtilityDraws {
        model_identity: "model".into(),
        stream_scheme: "keyed".into(),
        seed: 11,
        utility_unit: "utility".into(),
        purpose: StreamPurpose::Selection,
        replicate: 0,
        noise,
        policies: vec![("a".into(), utilities(1.0)), ("b".into(), utilities(2.0))],
        reported_means: Vec::new(),
        max_standard_errors: 3.0,
    }
}

fn off_policy() -> OffPolicyReturnDraws {
    OffPolicyReturnDraws {
        model_identity: "model".into(),
        log_identity: "log".into(),
        run_seed: 13,
        utility_unit: "utility".into(),
        purpose: StreamPurpose::Selection,
        replicate: 0,
        policies: vec![("a".into(), utilities(1.0)), ("b".into(), utilities(2.0))],
        reported_means: Vec::new(),
        max_standard_errors: 3.0,
    }
}

/// A producer's output reaches the reliability carrier only with the law it can claim: cohort
/// utilities need a declared shared law drawn as a posterior or sampling law, a point-only
/// output holds no draws, a reported value the draws disagree with is refused, and a carrier of
/// implementation-keyed noise or of importance-weighted contributions refuses a ranking that a
/// structural shared law supports.
#[test]
fn a_producer_carrier_ranks_only_what_its_joint_law_supports() {
    let ctx = ctx();
    let request = RankingRequest::default();

    let carrier = reach_carrier(ProducerOutput::Cohort(cohort(
        JointLawDeclaration::OneSharedLaw,
        SourceParadigm::Posterior,
    )))
    .expect("cohort utilities of one shared law reach the carrier");
    assert_eq!(carrier.producer(), ProducerKind::CohortMeanDecision);
    assert!(matches!(carrier.joint_law(), JointLawStanding::OneSharedLaw));
    assert!(carrier.rank(&request, &ctx).is_ok(), "a shared-law carrier ranks its candidates");

    assert!(matches!(
        reach_carrier(ProducerOutput::Cohort(cohort(
            JointLawDeclaration::SeparateMarginals,
            SourceParadigm::Posterior,
        ))),
        Err(ReliabilityError::JointLawRequired { .. })
    ));
    assert!(matches!(
        reach_carrier(ProducerOutput::Cohort(cohort(
            JointLawDeclaration::Undeclared,
            SourceParadigm::Posterior,
        ))),
        Err(ReliabilityError::DependenceUnknown { .. })
    ));
    assert_eq!(
        reach_carrier(ProducerOutput::Cohort(cohort(
            JointLawDeclaration::OneSharedLaw,
            SourceParadigm::KnownLaw,
        )))
        .err(),
        Some(ReliabilityError::InvalidInput {
            slot: "source",
            message:
                "a fitted effect model's law is never known: declare posterior or sampling draws"
                    .into(),
        }),
        "a fitted effect model's law is never declared known"
    );
    assert!(matches!(
        reach_carrier(ProducerOutput::PointOnly(PointOnlyOutput {
            producer: ProducerKind::SequentialRollout,
            identity: "point".into(),
        })),
        Err(ReliabilityError::ProducerPointOnly { .. })
    ));

    let mut disagreeing = cohort(JointLawDeclaration::OneSharedLaw, SourceParadigm::Posterior);
    disagreeing.reported_means = vec![("treat".into(), 1.0e6)];
    assert!(matches!(
        reach_carrier(ProducerOutput::Cohort(disagreeing)),
        Err(ReliabilityError::ProducerMeanDisagrees { .. })
    ));

    let structural =
        reach_carrier(ProducerOutput::Rollout(rollout(RolloutNoise::StructuralExogenous)))
            .expect("a rollout on the structural noise");
    assert!(structural.rank(&request, &ctx).is_ok());
    let keyed = reach_carrier(ProducerOutput::Rollout(rollout(RolloutNoise::ImplementationKeyed)))
        .expect("a rollout on implementation-keyed noise reaches the carrier");
    assert!(matches!(keyed.joint_law(), JointLawStanding::MarginalOnly { .. }));
    assert!(matches!(keyed.rank(&request, &ctx), Err(ReliabilityError::JointLawRequired { .. })));

    let weighted = reach_carrier(ProducerOutput::OffPolicy(off_policy()))
        .expect("importance-weighted returns reach the carrier");
    assert!(matches!(
        weighted.rank(&request, &ctx),
        Err(ReliabilityError::JointLawRequired { .. })
    ));
}

// -- choice study ranking ------------------------------------------------------------------------

fn study(label: &str, observations: u32, cost: f64) -> StudyCandidate {
    StudyCandidate { label: label.into(), observations, cost }
}

/// The posterior shares of a study ranking need at least two finite positive shapes and one
/// finite value per option, and the candidates need a positive observation count and a finite
/// nonnegative cost; the valid control ranks every candidate.
#[test]
fn a_study_ranking_refuses_values_and_candidates_outside_their_domain() {
    let ctx = ctx();
    let alpha = [2.0, 3.0];
    let values = [1.0, 0.5];
    let candidates = [study("a", 4, 0.01), study("b", 6, 0.02)];

    let ranked = rank_studies(&alpha, &values, &candidates, 3).expect("the control ranks");
    assert_eq!(ranked.len(), candidates.len(), "one rank per candidate");
    assert!(rank_studies_with_context(&alpha, &values, &candidates, 3, &ctx).is_ok());

    assert_eq!(
        rank_studies(&[2.0], &[1.0], &candidates, 3).err(),
        Some(antecedent_design::choice_evsi::ChoiceEvsiError::Invalid(
            "at least two finite positive posterior shapes are required".into(),
        )),
        "one option"
    );
    assert!(rank_studies(&[2.0, 0.0], &values, &candidates, 3).is_err(), "a zero shape");
    assert!(rank_studies(&[2.0, f64::NAN], &values, &candidates, 3).is_err(), "a NaN shape");
    assert_eq!(
        rank_studies(&alpha, &[1.0], &candidates, 3).err(),
        Some(antecedent_design::choice_evsi::ChoiceEvsiError::Invalid(
            "one finite value per option is required".into(),
        )),
        "one value for two options"
    );
    assert!(rank_studies(&alpha, &[1.0, f64::INFINITY], &candidates, 3).is_err());
    assert!(rank_studies_with_context(&alpha, &[1.0], &candidates, 3, &ctx).is_err());

    assert!(rank_studies(&alpha, &values, &[], 3).is_err(), "no candidate");
    for bad in
        [study("a", 0, 0.01), study("a", 4, -0.5), study("a", 4, f64::NAN), study(" ", 4, 0.01)]
    {
        assert!(rank_studies(&alpha, &values, &[bad], 3).is_err());
    }
    assert!(
        rank_studies(&alpha, &values, &[study("a", 4, 0.01), study("a", 5, 0.02)], 3).is_err(),
        "a repeated label"
    );
}

// -- z-transport evidence planning ---------------------------------------------------------------

fn z_snapshot() -> antecedent_design::ZTransportFailureSnapshot {
    let mut graph = Admg::with_variables(4);
    for (a, b) in [(0, 1), (1, 2), (2, 3), (0, 3)] {
        graph
            .insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b))
            .expect("an acyclic edge");
    }
    for (a, b) in [(0, 3), (1, 3), (1, 2)] {
        graph
            .insert_bidirected(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b))
            .expect("a latent edge");
    }
    let diagram = SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([]))
        .expect("a selection diagram");
    let query = ZTransportQuery {
        outcomes: Arc::from([id(3)]),
        treatments: Arc::from([id(2)]),
        controllable: Arc::from([id(1)]),
        experiment_assignment: Arc::from([InterventionAssignment {
            variable: id(1),
            value: Value::Bool(false),
        }]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };
    let environments = ["target", "source"].map(|name| {
        Environment::try_new(
            name,
            (0..4)
                .map(|raw| VariableCoordinate {
                    variable: id(raw),
                    domain: VariableDomain::Binary,
                    unit: None,
                })
                .collect::<Vec<_>>(),
            [],
        )
        .expect("an environment")
    });
    let catalog = EvidenceCatalog::try_new(environments, [], [], None).expect("a catalog");
    snapshot_z_transport_failure(&diagram, &query, &catalog, SidLimits::default(), &ctx())
        .expect("a failure snapshot")
}

/// A z-transport plan evaluates at most `max_evaluated` candidates of a declared universe, so a
/// zero evaluation budget is refused; a positive budget over an empty universe is a complete
/// plan with nothing left unevaluated.
#[test]
fn a_z_transport_plan_refuses_a_zero_evaluation_budget() {
    let ctx = ctx();
    let snapshot = Arc::new(z_snapshot());
    let spec = |max_evaluated| ZTransportPlanSpec {
        candidates: Vec::new(),
        max_evaluated,
        identification_limits: SidLimits::default(),
    };
    let plan = plan_z_transport_evidence(&snapshot, &spec(1), &ctx)
        .expect("a positive budget over an empty universe");
    assert_eq!(plan.candidate_universe_size, 0);
    assert!(!plan.truncated());
    assert!(plan.ranked_sufficient.is_empty());
    assert!(matches!(
        plan_z_transport_evidence(&snapshot, &spec(0), &ctx),
        Err(ZTransportPlanningError::InvalidSpec(_))
    ));
}

// -- the assumption range of a transported response ---------------------------------------------

fn target_quantity() -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "y".into(),
        variable_name: "y".into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: "target".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn declaration(route: TransportedRoute, sources: &[&str]) -> TransportDeclaration {
    TransportDeclaration {
        route,
        source_identity: "query".into(),
        source_populations: sources.iter().map(|s| (*s).to_owned()).collect(),
        target_population: "target".into(),
        transport_identities: vec!["selection-diagram".into()],
        assumptions: vec!["invariant mechanism".into()],
        support: SupportStatus::Extrapolative,
        uncalibrated_standard_error: None,
        provider_id: "provider".into(),
        snapshot_id: "snapshot".into(),
        causal_contract_id: "contract".into(),
    }
}

fn declared_response() -> TransportedResponse {
    TransportedResponse::declared_point(
        vec![target_quantity()],
        vec![0.4],
        &declaration(TransportedRoute::Declared, &["source"]),
    )
    .expect("a declared point")
}

/// The assumption range of a transported response names its sensitivity route (a declared
/// transport implies none), addresses a coordinate the response has, and needs a grid of at
/// least two points; a transport declared by hand needs a source distinct from the target and
/// cannot take a route that has a typed source.
#[test]
fn a_transport_range_needs_a_named_route_a_coordinate_and_a_distinct_source() {
    let response = declared_response();
    let request = |route, coordinate, grid_points| TransportSensitivityRequest {
        coordinate,
        route,
        family: ViolationFamily::AdditiveShift { bound: 0.2 },
        grid_points,
    };
    let named = Some(TransportRoute::StatisticalTransport);
    let range = transport_range(&response, &request(named, 0, 5)).expect("the control range");
    assert_eq!(range.grid().len(), 5);

    assert!(matches!(
        transport_range(&response, &request(None, 0, 5)),
        Err(TransportSensitivityEntryRefusal::RouteUndeclared)
    ));
    assert!(matches!(
        transport_range(&response, &request(named, 1, 5)),
        Err(TransportSensitivityEntryRefusal::CoordinateOutOfRange { index: 1, available: 1 })
    ));
    assert!(matches!(
        transport_range(&response, &request(named, 0, 1)),
        Err(TransportSensitivityEntryRefusal::Range(
            TransportSensitivityRefusal::InvalidGrid { .. }
        ))
    ));

    assert!(matches!(
        TransportedResponse::declared_point(
            vec![target_quantity()],
            vec![0.4],
            &declaration(TransportedRoute::Declared, &["target"]),
        ),
        Err(TransportedRefusal::TransportIdentityIncomplete)
    ));
    assert!(matches!(
        TransportedResponse::declared_point(
            vec![target_quantity()],
            vec![0.4],
            &declaration(TransportedRoute::Policy, &["source"]),
        ),
        Err(TransportedRefusal::RouteNeedsTypedSource(_))
    ));
}

// -- predictive assessment -----------------------------------------------------------------------

fn assessed_target() -> PredictiveTarget {
    PredictiveTarget::new("y", Horizon::Steps(1), "population", "unit")
}

fn predictor(name: &str, order: &[usize]) -> PredictorLaws {
    PredictorLaws {
        name: name.into(),
        source: LawSource::Native { model: "gaussian".into() },
        target: assessed_target(),
        laws: order.iter().map(|&i| ForecastLaw::gaussian(i as f64 * 0.4, 1.0)).collect(),
        fit: FitDeclaration::NotFitted,
    }
}

fn assessment(order: &[usize]) -> PredictiveAssessmentSpec {
    let observations = RealizedObservations {
        target: assessed_target(),
        ids: order.iter().map(|&i| ObservationKey::from_key("case", &[i as u8])).collect(),
        outcomes: order.iter().map(|&i| Outcome::Real(i as f64 * 0.5)).collect(),
    };
    let mut spec = PredictiveAssessmentSpec::new(
        observations,
        vec![predictor("model", order)],
        ValidationDesign::HeldOutSplit,
        vec![ScoreKind::Crps, ScoreKind::Log],
    );
    spec.dependence = Some(DependenceDeclaration::Iid);
    spec
}

/// An assessment is refused when it asks for a score interval, repeats a predictor name, asks for
/// no score, declares independent cases for a blocked design or supplies fewer laws than cases;
/// the order the cases are listed in does not change the assessed identity or its scores.
#[test]
fn a_predictive_assessment_refuses_what_it_documents_and_ignores_case_order() {
    let ctx = ctx();
    let forward: Vec<usize> = (0..6).collect();
    let reversed: Vec<usize> = (0..6).rev().collect();
    let report = calibration_diagnostics(&assessment(&forward), &ctx).expect("the control");
    assert_eq!(report.cases, 6);
    let shuffled = calibration_diagnostics(&assessment(&reversed), &ctx).expect("reordered cases");
    assert_eq!(report.identity, shuffled.identity, "listing order is not part of the identity");
    assert_eq!(report.case_keys, shuffled.case_keys);
    assert_eq!(report.predictors, shuffled.predictors);

    let mut interval = assessment(&forward);
    interval.score_interval =
        Some(ScoreIntervalRequest { level: 0.95, method: "bootstrap".into() });
    assert_eq!(
        calibration_diagnostics(&interval, &ctx).err().map(|error| (error.code, error.detail)),
        Some((
            "quantity_semantics_mismatch",
            antecedent_validate::predictive_assessment::detail::INTERVAL_NOT_SUPPORTED
        )),
        "a score interval is refused"
    );

    // Two predictors of distinct names are assessed together; the same name twice is refused.
    let mut repeated = assessment(&forward);
    repeated.predictors.push(predictor("model", &forward));
    assert_eq!(
        calibration_diagnostics(&repeated, &ctx).err().map(|error| (
            error.code,
            error.detail,
            error.message
        )),
        Some((
            "invalid_argument",
            antecedent_validate::predictive_assessment::detail::INVALID_LAW,
            "predictor names must be distinct".to_owned()
        )),
        "a repeated predictor name"
    );
    let mut two = assessment(&forward);
    two.predictors.push(predictor("other", &forward));
    // A second duplicate check can still reject the negative case when
    // the first predicate is inverted. Distinct names must also succeed.
    assert_eq!(
        calibration_diagnostics(&two, &ctx).map(|report| report.predictors.len()),
        Ok(2),
        "two distinctly named predictors"
    );

    let mut unscored = assessment(&forward);
    unscored.scores.clear();
    assert!(calibration_diagnostics(&unscored, &ctx).is_err(), "no score requested");

    let mut blocked = assessment(&forward);
    blocked.design = ValidationDesign::Blocked { blocks: vec![0, 0, 1, 1, 2, 2] };
    assert!(
        calibration_diagnostics(&blocked, &ctx).is_err(),
        "independent cases are refused for a blocked design"
    );

    let mut short = assessment(&forward);
    short.predictors[0].laws.pop();
    assert!(calibration_diagnostics(&short, &ctx).is_err(), "one law per case is required");
}

// -- target-native Bayesian checks ---------------------------------------------------------------

fn scalar_target() -> RefutationTarget {
    RefutationTarget::scalar_average_effect(
        TargetQuadrant { bayesian: true, temporal: false },
        [1; 32],
    )
}

fn spread(center: f64) -> Vec<f64> {
    (0..12).map(|i| center + f64::from(i % 4) * 0.5).collect()
}

/// Prior sensitivity needs an alternative prior, a positive tolerance and enough finite draws for
/// a covariance; it reports whether the largest shift is within the declared tolerance, so a
/// small shift passes and a large one does not.
#[test]
fn prior_sensitivity_refuses_missing_alternatives_and_compares_the_shift_with_the_tolerance() {
    let target = scalar_target();
    let baseline = spread(0.0);
    let near = vec![(Arc::<str>::from("wide"), spread(0.1))];
    let far = vec![(Arc::<str>::from("tight"), spread(5.0))];
    let check = |baseline: &[f64], alternatives: &[(Arc<str>, Vec<f64>)], tolerance: f64| {
        prior_sensitivity_target_check(&PriorSensitivityTarget {
            target: &target,
            baseline,
            alternatives,
            tolerance,
        })
    };
    assert!(check(&baseline, &near, 0.5).expect("a near prior").passed);
    assert!(!check(&baseline, &far, 0.5).expect("a far prior").passed);

    assert_eq!(
        check(&baseline, &[], 0.5).err(),
        Some(antecedent_validate::ValidationError::NotApplicable {
            message: "prior sensitivity needs at least one alternative prior and a positive tolerance",
        }),
        "no alternative prior"
    );
    for tolerance in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(check(&baseline, &near, tolerance).is_err(), "tolerance {tolerance}");
    }
    assert!(check(&baseline[..2], &near, 0.5).is_err(), "too few baseline draws");
    let mut non_finite = spread(0.1);
    non_finite[3] = f64::NAN;
    assert!(
        check(&baseline, &[(Arc::<str>::from("nan"), non_finite)], 0.5).is_err(),
        "a non-finite alternative draw"
    );
}

/// The posterior-predictive check needs a significance threshold inside `(0, 1)`, an observed
/// target and replicates of the target dimension, at least dimension plus two draws and finite
/// values.
#[test]
fn a_posterior_predictive_check_refuses_inputs_outside_its_stated_domain() {
    let target = scalar_target();
    let draws = [0.0; 4];
    let replicated = [-1.0, -0.5, 0.5, 1.0];
    let check = |observed: &[f64], draws: &[f64], replicated: &[f64], alpha: f64| {
        posterior_predictive_target_check(&PosteriorPredictiveTarget {
            target: &target,
            observed,
            draws,
            replicated,
            alpha,
        })
    };
    assert!(check(&[1.0], &draws, &replicated, 0.5).is_ok(), "the control");
    for alpha in [0.0, 1.0, -0.1, 1.5, f64::NAN] {
        assert_eq!(
            check(&[1.0], &draws, &replicated, alpha).err(),
            Some(antecedent_validate::ValidationError::NotApplicable {
                message: "posterior-predictive target check: draws, replicates and the observed target must share the target dimension, and alpha must lie in (0, 1)",
            }),
            "alpha {alpha}"
        );
    }
    assert!(check(&[1.0, 2.0], &draws, &replicated, 0.5).is_err(), "observed of the wrong width");
    assert!(check(&[1.0], &draws, &replicated[..3], 0.5).is_err(), "unequal draws and replicates");
    assert!(check(&[1.0], &draws[..2], &replicated[..2], 0.5).is_err(), "too few draws");
    assert!(
        check(&[1.0], &draws, &[-1.0, f64::NAN, 0.5, 1.0], 0.5).is_err(),
        "a non-finite replicate"
    );
}

// -- a compact model refits only from its original training rows --------------------------------

/// The cohort source whose quantity the fitted effect is declared against.
const COHORT_SOURCE: &[u8] = include_bytes!(
    "../../../crates/antecedent-io-core/tests/fixtures/cohort_decision_source_v1.bin"
);
const COHORT_SOURCE_IDENTITY: &str =
    "6fd024b0c15c6416187582f952b3c6c0cdb1ed8ebca01b8851209a50eb82140d";

/// A compact model replays its original fitting procedure only against the retained identity,
/// the original ordered training rows and the native learner; a bundled model is resolved by the
/// identity of the bundle and the name of its node.
#[test]
fn a_compact_model_refits_only_from_its_retained_identity_rows_and_learner() {
    let ctx = ctx();
    let source = CohortDecisionSource::consume(
        COHORT_SOURCE,
        &CohortExpectation::for_identity(COHORT_SOURCE_IDENTITY),
    )
    .expect("the cohort source");
    let mut response = source.quantity().clone();
    response.functional_id = "conditional_mean_difference".into();
    let mut modifier = response.clone();
    modifier.variable_id = "z".into();
    modifier.variable_name = "z".into();
    modifier.role = QuantityRole::Covariate;
    modifier.units = "1".into();
    modifier.regime_id = "observed".into();
    modifier.functional_id = "mean".into();
    let feature = [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0];
    let outcome = [0.0, 1.0, 2.0, 2.0, 3.0, 4.0, 2.0, 3.5, 5.0, 4.0, 5.5, 7.0];
    let treatment = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let response = (&response).into();
    let modifiers = [(&modifier).into()];
    let columns: [&[f64]; 1] = [&feature];
    let fit = fit_cohort_effect(&outcome, &treatment, &columns, &response, &modifiers)
        .expect("the native fit");
    let model = fit.export();
    let bytes = model.to_bytes("retained-native-model").expect("model bytes");
    let rows = fit.rows().clone();

    assert!(
        refit_compact_model(&bytes, model.identity(), rows.clone(), FIT_PROCEDURE_ID, &ctx).is_ok(),
        "the control replays"
    );
    assert!(
        refit_compact_model(&bytes, &"0".repeat(64), rows.clone(), FIT_PROCEDURE_ID, &ctx).is_err(),
        "an identity other than the retained one"
    );
    let mut revised = rows.clone();
    revised.outcome.swap(0, 3);
    assert!(matches!(
        refit_compact_model(&bytes, model.identity(), revised, FIT_PROCEDURE_ID, &ctx),
        Err(BundleError::Refused { stage: BundleStage::GraphOrSnapshotMismatch, .. })
    ));
    assert!(matches!(
        refit_compact_model(&bytes, model.identity(), rows.clone(), "another_learner", &ctx),
        Err(BundleError::Refused { stage: BundleStage::ProviderRequestChanged, .. })
    ));

    let mut builder = BundleBuilder::new();
    builder.add_detected_artifact(Some("native-model"), &bytes).expect("an embedded model");
    let bundle = builder.build().expect("a bundle");
    let bundle_bytes = export_bundle(&bundle, "native-model-bundle").expect("bundle bytes");
    assert!(
        refit_compact_bundle_model(
            &bundle_bytes,
            bundle.identity(),
            "native-model",
            rows.clone(),
            FIT_PROCEDURE_ID,
            &ctx,
        )
        .is_ok(),
        "the bundled control replays"
    );
    assert!(
        refit_compact_bundle_model(
            &bundle_bytes,
            &"0".repeat(64),
            "native-model",
            rows.clone(),
            FIT_PROCEDURE_ID,
            &ctx,
        )
        .is_err(),
        "a bundle identity other than the retained one"
    );
    let refusal = refit_compact_bundle_model(
        &bundle_bytes,
        bundle.identity(),
        "another-model",
        rows,
        FIT_PROCEDURE_ID,
        &ctx,
    )
    .err();
    assert_eq!(
        refusal.and_then(|error| match error {
            BundleError::Refused { stage, .. } => Some(stage),
            _ => None,
        }),
        Some(BundleStage::CallbackUnavailable),
        "a node the bundle does not hold"
    );
}

// -- pooled differential measurement transport ---------------------------------------------------

fn validation(label: &str, counts: [u64; 4]) -> PopulationValidation {
    PopulationValidation {
        population: label.into(),
        true_positive: counts[0],
        false_negative: counts[1],
        true_negative: counts[2],
        false_positive: counts[3],
    }
}

/// Pooling differential error needs at least two validated sources distinct from each other and
/// from the target, true positives and true negatives in every validation sample, a target
/// sample with rows and no more positives than rows, and at least 1000 draws; the corrected
/// prevalence of the valid control is a proportion with an ordered interval.
#[test]
fn pooled_differential_transport_refuses_requests_outside_its_stated_domain() {
    let ctx = ctx();
    let first = validation("a", [900, 100, 900, 100]);
    let second = validation("b", [905, 95, 895, 105]);
    let run = |sources: &[PopulationValidation], positive: u64, total: u64, draws: usize| {
        transport_pooled_differential_prevalence(
            PooledDifferentialRequest {
                sources,
                target_validation: None,
                target_population: "t",
                observed_positive: positive,
                observed_total: total,
                draws,
            },
            &ctx,
        )
    };
    let pair = [first.clone(), second.clone()];
    let corrected = run(&pair, 30, 100, 1000).expect("the control");
    assert!((0.0..=1.0).contains(&corrected.prevalence));
    assert!(corrected.interval.0 <= corrected.interval.1);
    assert_eq!(corrected.calibration, "not_measured");

    assert!(run(std::slice::from_ref(&first), 30, 100, 1000).is_err(), "one source");
    assert!(run(&[first.clone(), first.clone()], 30, 100, 1000).is_err(), "a repeated source");
    assert_eq!(
        run(&[first.clone(), validation("t", [80, 20, 90, 10])], 30, 100, 1000).err(),
        Some(EstimationError::refused_detail(
            "invalid_argument",
            "measurement_pooled.invalid",
            "source populations must be distinct and differ from the target",
        )),
        "a source labelled as the target"
    );
    assert!(
        run(&[first.clone(), validation("c", [0, 0, 90, 10])], 30, 100, 1000).is_err(),
        "a source without true positives"
    );
    assert!(run(&pair, 101, 100, 1000).is_err(), "more positives than rows");
    assert!(run(&pair, 0, 0, 1000).is_err(), "a target sample without rows");
    assert_eq!(
        run(&pair, 30, 100, 999).err(),
        Some(EstimationError::refused_detail(
            "invalid_argument",
            "measurement_pooled.invalid",
            "the propagation needs at least 1000 draws",
        )),
        "fewer than 1000 draws"
    );
}

// -- soft exposure -------------------------------------------------------------------------------

/// A linear effect over per-unit exposure probabilities needs columns of one length, finite
/// values, probabilities inside `[0, 1]`, a covariate matrix of the declared width and at least
/// two imputations; the posterior-mean control is admitted.
#[test]
fn a_soft_exposure_effect_refuses_shapes_and_probabilities_outside_their_domain() {
    let ctx = ctx();
    let outcome = [1.0, 2.1, 2.9, 4.2, 5.1, 5.8, 7.2, 8.1];
    let probability = [0.1, 0.2, 0.35, 0.4, 0.55, 0.7, 0.8, 0.9];
    let run = |outcome: &[f64], probability: &[f64], covariates: &[f64], count: usize| {
        antecedent::estimate::measurement::correct_soft_exposure_effect(
            &SoftExposureData { outcome, probability, covariates, covariate_count: count },
            &SoftExposureCombination::PosteriorMean,
            &ctx,
        )
    };
    assert!(run(&outcome, &probability, &[], 0).is_ok(), "the control");

    let mut above = probability;
    above[2] = 1.2;
    assert_eq!(
        run(&outcome, &above, &[], 0).err().map(|error| (error.code, error.detail)),
        Some((
            "invalid_argument",
            antecedent_core::reason_details::measurement_model::INPUT_INVALID
        )),
        "a probability above one"
    );
    let mut below = probability;
    below[2] = -0.1;
    assert!(run(&outcome, &below, &[], 0).is_err(), "a negative probability");
    let mut nan = probability;
    nan[2] = f64::NAN;
    assert!(run(&outcome, &nan, &[], 0).is_err(), "a NaN probability");
    assert!(run(&outcome, &probability[..7], &[], 0).is_err(), "columns of unequal length");
    assert!(run(&outcome, &probability, &[], 1).is_err(), "a declared covariate column is absent");

    for draw_count in [0, 1] {
        let outcome_data = SoftExposureData {
            outcome: &outcome,
            probability: &probability,
            covariates: &[],
            covariate_count: 0,
        };
        let imputed = antecedent::estimate::measurement::correct_soft_exposure_effect(
            &outcome_data,
            &SoftExposureCombination::MultipleImputation { draw_count, seed: 1 },
            &ctx,
        );
        assert!(imputed.is_err(), "{draw_count} imputations");
    }
}

// -- event processes -----------------------------------------------------------------------------

fn marked_history() -> MarkedHistory {
    MarkedHistory {
        time_unit: "hour".into(),
        origin: "origin".into(),
        source: "log".into(),
        empty_origin: 0.0,
        window: EventWindow { start: 0.0, end: 10.0 },
        left: Vec::new(),
        events: [1.0, 2.5, 4.0].iter().map(|&time| MarkedArrival { time, prototype: 0 }).collect(),
        prototypes: vec![prototype()],
    }
}

fn prototype() -> MarkPrototype {
    MarkPrototype { source: vec![1.0], target: vec![1.0], mass: 1.0 }
}

fn marked_parameters(excitation: f64) -> MarkedParameters {
    MarkedParameters { baseline: vec![0.5], excitation: vec![excitation], decay: vec![1.0] }
}

/// A marked offspring query needs a prototype of the declared set, a positive finite horizon and
/// a kernel that is stable on those prototypes; a marked fit needs a valid history and a fit
/// scope whose reproduction cap lies strictly inside `(0, 1)`, with one positive decay per
/// component and a bounded iteration count.
#[test]
fn marked_event_processes_refuse_queries_and_scopes_outside_their_domain() {
    let ctx = ctx();
    let offspring = |parameters: MarkedParameters, index: usize, horizon: f64| {
        Study::prepare_marked_offspring(parameters, vec![prototype()], index, horizon, &ctx)
    };
    assert!(offspring(marked_parameters(0.2), 0, 2.0).is_ok(), "the control query");
    assert_eq!(
        offspring(marked_parameters(0.2), 1, 2.0).err().map(|error| error.to_string()),
        Some("events.invalid_request: marked offspring query needs a prototype and a positive finite horizon".to_owned()),
        "a prototype outside the set"
    );
    for horizon in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(offspring(marked_parameters(0.2), 0, horizon).is_err(), "horizon {horizon}");
    }
    assert!(offspring(marked_parameters(5.0), 0, 2.0).is_err(), "an unstable kernel");

    let fit = |spec: MarkedFitSpec| Study::prepare_marked_fit(marked_history(), spec, &ctx);
    let scope = |decay: Vec<f64>, reproduction_cap: f64, iterations: usize| MarkedFitSpec {
        decay,
        reproduction_cap,
        iterations,
    };
    assert!(fit(scope(vec![1.0], 0.9, 100)).is_ok(), "the control scope");
    for cap in [0.0, 1.0, 1.5, -0.2, f64::NAN] {
        assert_eq!(
            fit(scope(vec![1.0], cap, 100)).err().map(|error| error.to_string()),
            Some("events.invalid_request: invalid marked fit scope".to_owned()),
            "reproduction cap {cap}"
        );
    }
    assert_eq!(
        fit(scope(vec![1.0], 0.9, 0)).err().map(|error| error.to_string()),
        Some("events.invalid_request: invalid marked fit scope".to_owned()),
        "no iteration"
    );
    assert!(fit(scope(vec![1.0], 0.9, 2001)).is_err(), "too many iterations");
    assert!(
        fit(scope(vec![1.0, 2.0], 0.9, 100)).is_err(),
        "a decay for a component that is absent"
    );
    assert!(fit(scope(vec![-1.0], 0.9, 100)).is_err(), "a negative decay");

    let mut blank = marked_history();
    blank.source = " ".into();
    assert!(
        Study::prepare_marked_fit(blank, scope(vec![1.0], 0.9, 100), &ctx).is_err(),
        "a history without a named source"
    );
    let mut empty = marked_history();
    empty.prototypes.clear();
    assert!(
        Study::prepare_marked_fit(empty, scope(vec![1.0], 0.9, 100), &ctx).is_err(),
        "a history without prototypes"
    );
}

fn excitation_challenge(source: usize, target: usize) -> ExcitationChallenge {
    ExcitationChallenge {
        history: EventHistory {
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
        },
        fit: HawkesFitSpec { decay: vec![1.0; 4], column_cap: 0.9, iterations: 200 },
        alternative: BaselineFeature { knots: vec![0.0, 12.0], values: vec![0.0, 1.0] },
        source,
        target,
        horizon: 1.0,
        tolerance: 1.0e6,
    }
}

/// A catalog excitation challenge names a source and a target type of the history's catalog and a
/// fit scope whose decay matrix has one rate per pair of types; anything else is refused when the
/// challenge is compiled, before either fit runs.
#[test]
fn an_excitation_challenge_refuses_types_outside_its_catalog() {
    let ctx = ctx();
    let prepare =
        |challenge: ExcitationChallenge| Study::prepare_excitation_challenge(challenge, &ctx);
    assert!(prepare(excitation_challenge(0, 1)).is_ok(), "the control");
    assert!(matches!(prepare(excitation_challenge(2, 1)), Err(EventError::Invalid(_))));
    assert!(matches!(prepare(excitation_challenge(0, 2)), Err(EventError::Invalid(_))));
    let mut scope = excitation_challenge(0, 1);
    scope.fit.decay = vec![1.0; 3];
    assert!(prepare(scope).is_err(), "a decay matrix that is not types by types");
}
