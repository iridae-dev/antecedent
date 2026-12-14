//! Decision entries refuse hostile declarations with their typed reasons.
//!
//! Each test hands one decision entry a malformed contract, draw set, grid, regime set or
//! source and asserts the refusal the entry's documented rule names (a blank or repeated
//! identity, a level outside its open interval, an inverted interval, a horizon of zero, a
//! cancelled context), next to a valid control that is accepted. Expected values are hand
//! derived from the stated rule.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(deprecated, reason = "the deprecated direct entries are the surfaces under test")]

use std::sync::Arc;

use antecedent::analysis::DecisionCompileRequest;
use antecedent::analysis::api::{
    ActionSpec, ForwardEvaluation, InverseQuery as OutcomeQuery, SupportBasis, TargetDirection,
};
use antecedent::analysis::cohort_decision::{
    CohortDecisionSource, CohortExpectation, fit_cohort_effect,
};
use antecedent::analysis::compiled_native_cohort_fit::CompiledNativeCohortFit;
use antecedent::analysis::input_decision_programs::{
    CompiledSupportedInputDecision, compile_supported_input_decision,
};
use antecedent::planner::lowered::CarrierDemand;
use antecedent::{BayesianConfig, Dag as StudyDag, InferenceMode, RefuteSuite, Study};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{
    AverageEffectQuery, CausalSchemaBuilder, DistributionAvailability, EvidenceKind,
    EvidenceRegime, ExecutionContext, IdentifiedSet, InterventionAssignment, RegimeId, RegimeKind,
    SupportStatus, VariableId,
};
use antecedent_data::TabularData;
use antecedent_design::adaptive_policy::{AdaptivePolicyFamily, PolicyFeature, PolicyRule};
use antecedent_design::adaptive_policy_search::{
    AdaptivePolicySearchError, DrawSplit, HeldOutDesign, PolicyConstraints, PolicyObjective,
    PolicyPath, PolicyRolloutSource, PolicySearchOptions, PreparedAdaptivePolicySearch,
    ResponseStanding,
};
use antecedent_design::composition_boundary::{
    BoundaryError, DecisionInput, NativeExecutionRecord, SupportPolicy, TrustEvidence,
    TrustRequirement,
};
use antecedent_design::decision_adapters::{AdapterError, IdentifiedUtility};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionContractError, DecisionCriterion,
    DecisionFunctional, StructuralPolicy, Tail, UtilityExpr,
};
use antecedent_design::decision_contract::{AdmissibilityRules, AdmissibleDecisionContract};
use antecedent_design::decision_eval::DecisionEvalError;
use antecedent_design::decision_reliability::{
    BatchPlan, CandidateCoupling, CandidateDraws, CandidateOrigin, DecisionDraws, DrawSegment,
    Functional, IntervalRequest, McEstimate, NoiseDependence, ProducerCarrier, ProducerOutput,
    RankingRequest, ReliabilityError, ReliabilityRequest, RolloutNoise, RolloutUtilityDraws,
    SourceParadigm, StandardErrorMethod, StreamId, StreamPurpose, WithinStreamDependence,
    reach_carrier,
};
use antecedent_design::decision_robustness::AtomSupport;
use antecedent_design::evsi::{EvsiCandidate, EvsiRequest, StudyCostSpec};
use antecedent_design::intervention_schedule_decision::{
    PreparedIntegratedScheduleDecision, ScheduleDecisionDeclaration, ScheduleDecisionError,
    ScheduleSourceFit, ScheduleSourceSubject, ScheduleStructure, ScheduleTargetCohort,
};
use antecedent_design::inverse_query::{
    Comparison, EnumeratedForwardValue, FeasibilityStatus, ForwardClaim, ForwardEvidence,
    GridScope, InverseConstraint, InverseQuery, InverseQueryError, SelectionRule,
};
use antecedent_design::repair::RepairCancelled;
use antecedent_design::signal::{
    NativeGaussianMeanSignal, SignalLimits, SignalProvider, SignalRequest,
};
use antecedent_design::{
    AffineUtility, BackdoorRepairFamily, CandidateDesign, DecisionProblem, DesignCost, DesignError,
    DesignEvaluationContext, DesignObjective, DesignRankConfig, DesignRanker, FamilyVerdict,
    MeasurementPlan, SamplingPlan,
};
use antecedent_estimate::EstimationError;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;
use antecedent_prob::{GraphIdentFlag, WeightedGraphSamples};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(7)
}

fn q(regime: &str, functional: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "y".into(),
        variable_name: "y".into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: "target".into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: functional.into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

/// Aligned equally weighted rows of `columns`, one quantity per column.
fn law(
    columns: &[(ScientificQuantity, Vec<f64>)],
    trust: DistributionTrust,
    supported: Option<Vec<bool>>,
) -> DistributionArtifact {
    let quantities: Vec<ScientificQuantity> = columns.iter().map(|(q, _)| q.clone()).collect();
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &quantities,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "study-snap-n".into(),
            provider_id: "engine".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "snap-n".into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .unwrap();
    let rows = columns[0].1.len();
    let mut draws = Vec::with_capacity(rows * columns.len());
    for row in 0..rows {
        for (_, values) in columns {
            draws.push(values[row]);
        }
    }
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [rows, columns.len()],
            weights: None,
            supported,
            calibration: DistributionCalibration::Exact,
            trust,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .unwrap()
}

fn action(id: &str, regime: &str) -> DecisionAction {
    DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![q(regime, "outcome")],
        utility: UtilityExpr::Input(0),
    }
}

fn contract(actions: Vec<DecisionAction>) -> DecisionContract {
    DecisionContract {
        actions,
        utility_units: "utility".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

/// `x0 = [1, 2, 3, 2]` (mean 2) under `do(a=0)` and `x1 = [4, 0, 2, 6]` (mean 3) under
/// `do(a=1)`, both stated supported.
fn two_action_law() -> DistributionArtifact {
    law(
        &[
            (q("do(a=0)", "outcome"), vec![1.0, 2.0, 3.0, 2.0]),
            (q("do(a=1)", "outcome"), vec![4.0, 0.0, 2.0, 6.0]),
        ],
        DistributionTrust::NativeSupported,
        Some(vec![true, true]),
    )
}

fn two_action_contract() -> DecisionContract {
    contract(vec![action("wait", "do(a=0)"), action("treat", "do(a=1)")])
}

fn native_input(id: &str) -> DecisionInput {
    DecisionInput::from_distribution_artifact(
        id,
        &two_action_law(),
        &TrustEvidence::NativeExecution(NativeExecutionRecord {
            execution_id: "exec-1".into(),
            provider_id: "engine".into(),
            snapshot_id: "snap-n".into(),
        }),
        TrustRequirement::Native,
    )
    .unwrap()
}

// ---- adaptive policy search -------------------------------------------------------------------

/// A one-step source whose utility is `-(u - 0.3)^2`, with a configurable horizon, held-out
/// design, standing and observable-variable declaration.
struct Source {
    horizon: usize,
    heldout: HeldOutDesign,
    observed: Option<Vec<VariableId>>,
}

impl PolicyRolloutSource for Source {
    fn identity(&self) -> String {
        "hostile-source".into()
    }
    fn n_draws(&self, _split: DrawSplit) -> usize {
        4
    }
    fn horizon(&self) -> usize {
        self.horizon
    }
    fn standing(&self) -> ResponseStanding {
        ResponseStanding { identified: false, basis: "declared simulator".into() }
    }
    fn heldout_design(&self) -> HeldOutDesign {
        self.heldout.clone()
    }
    fn observable_variables(&self) -> Option<Vec<VariableId>> {
        self.observed.clone()
    }
    fn rollout(
        &self,
        family: &AdaptivePolicyFamily,
        theta: &[f64],
        split: DrawSplit,
        _ctx: &ExecutionContext,
    ) -> Result<Vec<PolicyPath>, AdaptivePolicySearchError> {
        (0..self.n_draws(split))
            .map(|_| {
                let u = family
                    .action(theta, 0, &[0.0])
                    .map_err(|e| AdaptivePolicySearchError::Source(e.to_string()))?;
                Ok(PolicyPath {
                    utility: -(u - 0.3) * (u - 0.3),
                    actions: vec![u; self.horizon],
                    step_costs: vec![u; self.horizon],
                    step_exposures: vec![u; self.horizon],
                })
            })
            .collect()
    }
}

fn prepared_search() -> PreparedAdaptivePolicySearch {
    let schedule = AdaptivePolicyFamily::new(
        "schedule",
        vec![PolicyFeature::Current(VariableId::from_raw(0))],
        &[(-4.0, 4.0)],
        PolicyRule::Schedule { steps: 1 },
        (0.0, 1.0),
        (-1.0, 1.0),
    )
    .unwrap();
    // A feedback family reads variable 0; an open-loop schedule reads nothing.
    let threshold = AdaptivePolicyFamily::new(
        "threshold",
        vec![PolicyFeature::Current(VariableId::from_raw(0))],
        &[(-4.0, 4.0)],
        PolicyRule::Threshold { feature: 0 },
        (0.0, 1.0),
        (-1.0, 1.0),
    )
    .unwrap();
    PreparedAdaptivePolicySearch::compile(
        vec![schedule, threshold],
        None,
        PolicyConstraints::default(),
        PolicyObjective::ExpectedUtility,
        PolicySearchOptions { seed: 11, max_evaluations: 200, ..PolicySearchOptions::default() },
    )
    .unwrap()
}

#[test]
fn s3_adaptive_policy_search_execute_refuses_zero_horizon_unobserved_feature_and_cancel() {
    let search = prepared_search();
    let context = ctx();
    let good = Source { horizon: 1, heldout: HeldOutDesign::IndependentDraws, observed: None };
    let result = search.execute(&good, &context).expect("the valid source is searched");
    assert_eq!(result.families.len(), 2, "both declared families are searched");

    // A source with no steps cannot simulate any policy.
    let flat = Source { horizon: 0, heldout: HeldOutDesign::IndependentDraws, observed: None };
    let refused = search.execute(&flat, &context).expect_err("a zero horizon is refused");
    assert!(matches!(refused, AdaptivePolicySearchError::Invalid(_)), "{refused:?}");

    // A source that observes variable 0 is searched, so the refusal below is the unobserved
    // variable and nothing else.
    let sighted = Source {
        horizon: 1,
        heldout: HeldOutDesign::IndependentDraws,
        observed: Some(vec![VariableId::from_raw(0)]),
    };
    search.execute(&sighted, &context).expect("a source observing the read variable is searched");

    // The threshold policy reads variable 0, which the source says is not observed when it acts.
    let blind = Source {
        horizon: 1,
        heldout: HeldOutDesign::IndependentDraws,
        observed: Some(vec![VariableId::from_raw(1)]),
    };
    let refused = search.execute(&blind, &context).expect_err("an unobserved feature is refused");
    assert!(
        matches!(refused, AdaptivePolicySearchError::UnobservedFeature { variable: 0 }),
        "{refused:?}"
    );

    // A cancelled context returns no partial result.
    let cancelled = ctx();
    cancelled.cancellation.cancel();
    let refused = search.execute(&good, &cancelled).expect_err("a cancelled context stops");
    assert!(matches!(refused, AdaptivePolicySearchError::Cancelled), "{refused:?}");
}

// ---- supported input decision -----------------------------------------------------------------

#[test]
fn s3_supported_input_decision_execute_refuses_empty_and_repeated_inputs() {
    let context = ctx();
    let policy = SupportPolicy::compare_supported();

    let good: CompiledSupportedInputDecision = compile_supported_input_decision(
        two_action_contract(),
        vec![native_input("native")],
        policy,
        &context,
    )
    .expect("the valid declaration compiles");
    let decision = good.execute(&context).expect("the valid control is evaluated");
    // E[wait] = (1 + 2 + 3 + 2) / 4 = 2 and E[treat] = (4 + 0 + 2 + 6) / 4 = 3.
    assert!((decision.outcomes[0].expected_utility - 2.0).abs() < 1e-12);
    assert!((decision.outcomes[1].expected_utility - 3.0).abs() < 1e-12);

    let empty: CompiledSupportedInputDecision =
        compile_supported_input_decision(two_action_contract(), vec![], policy, &context)
            .expect("the declaration compiles; the kernel refuses it");
    let refused = empty.execute(&context).expect_err("no input is refused");
    assert!(
        matches!(refused.kernel(), Some(BoundaryError::InvalidInput("at least one input"))),
        "{refused:?}"
    );

    let twice: CompiledSupportedInputDecision = compile_supported_input_decision(
        two_action_contract(),
        vec![native_input("same"), native_input("same")],
        policy,
        &context,
    )
    .expect("the declaration compiles; the kernel refuses it");
    let refused = twice.execute(&context).expect_err("a repeated input id is refused");
    assert!(
        matches!(refused.kernel(), Some(BoundaryError::InvalidInput("duplicate input id"))),
        "{refused:?}"
    );
}

// ---- functional value -------------------------------------------------------------------------

#[test]
fn s3_decision_functional_value_refuses_unknown_action_and_bad_level() {
    let two = two_action_contract();
    let source = two_action_law();
    let probability = DecisionFunctional::Probability { threshold: 2.0, tail: Tail::Upper };
    let value = antecedent::analysis::inverse_query::evaluate_functional(
        &two,
        "treat",
        probability,
        &source,
    )
    .expect("the valid control is evaluated");
    // P(x1 >= 2) over [4, 0, 2, 6] is 3 / 4.
    assert!((value.value - 0.75).abs() < 1e-12);

    let unknown = antecedent::analysis::inverse_query::evaluate_functional(
        &two,
        "absent",
        probability,
        &source,
    );
    assert!(
        matches!(
            unknown,
            Err(DecisionEvalError::Contract(DecisionContractError::UnknownAction(ref id)))
                if id == "absent"
        ),
        "{unknown:?}"
    );

    for functional in [
        DecisionFunctional::Quantile { p: 1.0 },
        DecisionFunctional::Quantile { p: 0.0 },
        DecisionFunctional::Probability { threshold: f64::NAN, tail: Tail::Lower },
    ] {
        let refused = antecedent::analysis::inverse_query::evaluate_functional(
            &two, "treat", functional, &source,
        );
        assert!(
            matches!(
                refused,
                Err(DecisionEvalError::Contract(DecisionContractError::InvalidParameter(
                    "functional"
                )))
            ),
            "{refused:?}"
        );
    }
}

// ---- inverse query ----------------------------------------------------------------------------

fn bernoulli_law() -> DistributionArtifact {
    law(
        &[
            (q("do(a=0)", "outcome"), vec![1.0, 0.0, 0.0, 0.0]),
            (q("do(a=1)", "outcome"), vec![1.0, 1.0, 0.0, 0.0]),
            (q("do(a=2)", "outcome"), vec![1.0, 1.0, 1.0, 0.0]),
        ],
        DistributionTrust::Unverified,
        None,
    )
}

fn grid_query(order: &[&str], constraints: Vec<InverseConstraint>, tolerance: f64) -> InverseQuery {
    InverseQuery {
        contract: contract(vec![
            action("a0", "do(a=0)"),
            action("a1", "do(a=1)"),
            action("a2", "do(a=2)"),
        ]),
        grid_order: order.iter().map(|id| (*id).to_owned()).collect(),
        grid_scope: GridScope::FiniteEnumeration,
        constraints,
        selection: SelectionRule::FirstInGridOrder,
        tolerance,
        max_evaluations: None,
    }
}

fn at_least_half() -> Vec<InverseConstraint> {
    vec![InverseConstraint::TargetMean { target: 0.5, comparison: Comparison::AtLeast }]
}

fn forward() -> ForwardEvidence {
    ForwardEvidence {
        point: Some(ForwardClaim::Law(Box::new(bernoulli_law()))),
        ..ForwardEvidence::default()
    }
}

#[test]
fn s3_inverse_query_refuses_hostile_grids_constraints_and_baselines() {
    let evaluate = antecedent::analysis::inverse_query::evaluate_inverse_query;
    // Means by hand: 1/4, 2/4, 3/4; the first grid action reaching 1/2 is a1.
    let result = evaluate(&grid_query(&["a0", "a1", "a2"], at_least_half(), 1e-12), &forward())
        .expect("the valid control is evaluated");
    assert_eq!(result.selected.as_deref(), Some("a1"));

    let empty = evaluate(&grid_query(&[], at_least_half(), 1e-12), &forward());
    assert!(matches!(empty, Err(InverseQueryError::InvalidGrid(_))), "{empty:?}");
    let repeated = evaluate(&grid_query(&["a0", "a0"], at_least_half(), 1e-12), &forward());
    assert!(matches!(repeated, Err(InverseQueryError::InvalidGrid(_))), "{repeated:?}");
    let undeclared = evaluate(&grid_query(&["a0", "zz"], at_least_half(), 1e-12), &forward());
    assert!(matches!(undeclared, Err(InverseQueryError::InvalidGrid(_))), "{undeclared:?}");
    let none = evaluate(&grid_query(&["a0"], vec![], 1e-12), &forward());
    assert!(matches!(none, Err(InverseQueryError::NoConstraints)), "{none:?}");
    let negative = evaluate(&grid_query(&["a0"], at_least_half(), -1.0), &forward());
    assert!(matches!(negative, Err(InverseQueryError::InvalidParameter("tolerance"))));
    let no_evidence =
        evaluate(&grid_query(&["a0"], at_least_half(), 1e-12), &ForwardEvidence::default());
    assert!(matches!(no_evidence, Err(InverseQueryError::NoForwardEvidence)), "{no_evidence:?}");

    let baseline = antecedent::analysis::inverse_query::finite_enumeration_baseline;
    let points: Vec<EnumeratedForwardValue> = ["a0", "a1", "a2"]
        .iter()
        .zip([0.25, 0.5, 0.75])
        .map(|(id, value)| EnumeratedForwardValue {
            id: (*id).into(),
            value: Some(value),
            supported: true,
        })
        .collect();
    let classes = baseline(&points, 0.5, Comparison::AtLeast, 1e-12)
        .expect("the valid control is classified");
    let statuses: Vec<FeasibilityStatus> = classes.iter().map(|(_, status)| *status).collect();
    assert_eq!(
        statuses,
        vec![
            FeasibilityStatus::Infeasible,
            FeasibilityStatus::Feasible,
            FeasibilityStatus::Feasible
        ]
    );
    let bad_target = baseline(&points, f64::NAN, Comparison::AtLeast, 1e-12);
    assert!(matches!(bad_target, Err(InverseQueryError::InvalidParameter("baseline_target"))));
    let bad_tolerance = baseline(&points, 0.5, Comparison::AtLeast, -1.0);
    assert!(matches!(bad_tolerance, Err(InverseQueryError::InvalidParameter("baseline_target"))));
    let mut hostile = points;
    hostile[0].value = Some(f64::INFINITY);
    let bad_value = baseline(&hostile, 0.5, Comparison::AtLeast, 1e-12);
    assert!(matches!(bad_value, Err(InverseQueryError::InvalidParameter("baseline_value"))));
}

// ---- finite action decision -------------------------------------------------------------------

#[test]
fn s3_finite_action_decision_refuses_empty_actions_draws_threshold_and_non_finite() {
    let problem = |actions: Vec<usize>, slopes: Vec<f64>, threshold: f64| {
        let utility = AffineUtility::new(vec![0.0, -0.5], slopes).unwrap();
        let mut built = DecisionProblem::<usize, f64>::new(actions, Arc::new(utility), vec![]);
        built.chance_threshold = threshold;
        built
    };
    // act = -0.5 + theta and wait = 0 at theta = 1: act wins with utility 0.5 and no regret.
    let good = problem(vec![0, 1], vec![0.0, 1.0], 1.0);
    let evaluation = antecedent::design::evaluate_decision(&good, &[1.0, 1.0])
        .expect("the valid control is evaluated");
    assert_eq!(evaluation.chosen_action, 1);
    assert!((evaluation.expected_utility - 0.5).abs() < 1e-12);
    assert!(evaluation.posterior_regret.abs() < 1e-12);

    let no_actions = problem(vec![], vec![0.0, 1.0], 1.0);
    let refused = antecedent::design::evaluate_decision(&no_actions, &[1.0]);
    assert!(matches!(refused, Err(DesignError::Config(_))), "{refused:?}");
    let no_draws = antecedent::design::evaluate_decision(&good, &[]);
    assert!(matches!(no_draws, Err(DesignError::Shape(_))), "{no_draws:?}");
    let bad_threshold = problem(vec![0, 1], vec![0.0, 1.0], 1.5);
    let refused = antecedent::design::evaluate_decision(&bad_threshold, &[1.0]);
    assert!(matches!(refused, Err(DesignError::Config(_))), "{refused:?}");
    let non_finite = antecedent::design::evaluate_decision(&good, &[f64::NAN]);
    assert!(matches!(non_finite, Err(DesignError::Numerical(_))), "{non_finite:?}");
}

// ---- decision reliability ---------------------------------------------------------------------

/// Three candidates over `n` equally likely draws of one shared simulation: `A` cycles
/// (3, 3, 2, 2), `B` cycles (2, 1, 3, 2) and `C` cycles (1, 2, 1, 2), so for a multiple of four
/// the expected utilities are 5/2, 2 and 3/2 and `A` is best.
fn draws_of(n: usize) -> DecisionDraws {
    let segment = DrawSegment::whole(StreamId::new(1, StreamPurpose::Selection, 0, "states"), n);
    let candidate = |id: &str, pattern: [f64; 4]| CandidateDraws {
        id: id.to_owned(),
        utilities: (0..n).map(|i| pattern[i % 4]).collect(),
        segment: segment.clone(),
    };
    DecisionDraws {
        utility_unit: "utility".into(),
        producer: "enumerated_finite_law".into(),
        source: SourceParadigm::KnownLaw,
        coupling: CandidateCoupling::SharedSimulation,
        within_stream: WithinStreamDependence::Independent,
        weights: None,
        repeated_evaluations: 0,
        origin: CandidateOrigin::Enumerated,
        search_record: None,
        candidates: vec![
            candidate("A", [3.0, 3.0, 2.0, 2.0]),
            candidate("B", [2.0, 1.0, 3.0, 2.0]),
            candidate("C", [1.0, 2.0, 1.0, 2.0]),
        ],
    }
}

fn ranking_request() -> ReliabilityRequest {
    ReliabilityRequest {
        ranking: Some(RankingRequest::default()),
        ..ReliabilityRequest::expected_utility()
    }
}

/// The slot of an invalid-input refusal, `"other"` for any other reliability refusal.
fn slot_of(error: &ReliabilityError) -> &'static str {
    match error {
        ReliabilityError::InvalidInput { slot, .. } => slot,
        _ => "other",
    }
}

fn rollout_carrier(noise: RolloutNoise) -> ProducerCarrier {
    let utilities = |scale: f64| -> Vec<f64> {
        (0..8).map(|i| f64::from(i) * scale + f64::from(i % 3)).collect()
    };
    reach_carrier(ProducerOutput::Rollout(RolloutUtilityDraws {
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
    }))
    .expect("the rollout reaches the carrier")
}

#[test]
fn s3_decision_draws_ranking_refuses_malformed_draws_and_marginal_only_carriers() {
    let context = ctx();
    let rank = antecedent::design::decision_reliability::rank;
    let default = RankingRequest::default();

    // Expected utilities 5/2, 2 and 3/2: A is best.
    let report = rank(&draws_of(40), &default, &context).expect("the valid control is ranked");
    assert_eq!(report.best_by_expected_utility, "A");

    let refused_slot = |draws: &DecisionDraws, request: &RankingRequest| {
        slot_of(&rank(draws, request, &context).expect_err("the hostile draws are refused"))
    };
    let mut none = draws_of(40);
    none.candidates.clear();
    assert_eq!(refused_slot(&none, &default), "candidate_count");
    let mut unnamed = draws_of(40);
    unnamed.producer = " ".into();
    assert_eq!(refused_slot(&unnamed, &default), "blank_label");
    assert_eq!(refused_slot(&draws_of(3), &default), "draw_count");
    let mut repeated = draws_of(40);
    repeated.candidates[1].id = "A".into();
    assert_eq!(refused_slot(&repeated, &default), "candidate_id");
    let mut ragged = draws_of(40);
    ragged.candidates[1].utilities.pop();
    assert_eq!(refused_slot(&ragged, &default), "shape");
    let mut hostile = draws_of(40);
    hostile.candidates[2].utilities[5] = f64::NAN;
    assert_eq!(refused_slot(&hostile, &default), "non_finite_utility");
    let mut alone = draws_of(40);
    alone.candidates.truncate(1);
    assert_eq!(refused_slot(&alone, &default), "ranking_needs_two_candidates");
    let ghost = RankingRequest { baseline: Some("ghost".into()), ..RankingRequest::default() };
    assert_eq!(refused_slot(&draws_of(40), &ghost), "baseline");
    let wide = RankingRequest { top_k: vec![4], ..RankingRequest::default() };
    assert_eq!(refused_slot(&draws_of(40), &wide), "top_k");

    // Shared noise that is only an implementation artefact is no structural joint law.
    let structural: ProducerCarrier = rollout_carrier(RolloutNoise::StructuralExogenous);
    assert!(structural.rank(&default, &context).is_ok());
    let keyed: ProducerCarrier = rollout_carrier(RolloutNoise::ImplementationKeyed);
    let refused = keyed.rank(&default, &context).expect_err("a marginal-only carrier refuses");
    assert_eq!(
        refused,
        ReliabilityError::JointLawRequired {
            reason: "implementation_keyed_noise_is_not_a_structural_joint_law"
        }
    );
}

#[test]
fn s3_decision_reliability_derivation_refuses_a_level_outside_its_range_and_marginal_carriers() {
    use antecedent::analysis::decision_reliability::{
        PreparedDecisionReliability, derive_decision_uncertainty, derive_producer_uncertainty,
    };
    let context = ctx();
    let request = ranking_request();
    let good = IntervalRequest::marginal(0.95);

    let derived = derive_decision_uncertainty(&draws_of(40), None, &request, &good, &context)
        .expect("the valid control is derived");
    let a = derived.numerical.utilities.iter().find(|u| u.id == "A").expect("A is reported");
    assert!(a.interval.lower < 2.5 && 2.5 < a.interval.upper, "the interval brackets 5/2");

    for level in [0.4, 1.0, f64::NAN] {
        let refusal = derive_decision_uncertainty(
            &draws_of(40),
            None,
            &request,
            &IntervalRequest::marginal(level),
            &context,
        )
        .expect_err("a level outside [0.5, 0.9999] is refused");
        assert_eq!(refusal.code, "invalid_argument");
        assert_eq!(refusal.detail, "decision_reliability.invalid_input");
    }

    let prepared =
        PreparedDecisionReliability::assess(draws_of(40), None, request.clone(), &context)
            .expect("the valid draws are assessed");
    assert!(prepared.derive_uncertainty(&good, &context).is_ok());
    let refusal = prepared
        .derive_uncertainty(&IntervalRequest::marginal(0.1), &context)
        .expect_err("a level outside the range is refused");
    assert_eq!(refusal.detail, "decision_reliability.invalid_input");

    // A ranking request over implementation-keyed shared noise needs a joint law it lacks.
    let keyed = rollout_carrier(RolloutNoise::ImplementationKeyed);
    let refusal = derive_producer_uncertainty(&keyed, None, &request, &good, &context)
        .expect_err("a marginal-only carrier refuses a ranking request");
    assert_eq!(refusal.code, "joint_law_required");
    assert_eq!(refusal.detail, "decision_reliability.joint_law_required");
    let refused = keyed
        .derive_uncertainty(None, &request, &good, &context)
        .expect_err("the carrier refuses the same request");
    assert!(matches!(refused, ReliabilityError::JointLawRequired { .. }), "{refused:?}");
    // Without the ranking request the same carrier is not refused for a missing joint law.
    let plain = ReliabilityRequest::expected_utility();
    let outcome = keyed.derive_uncertainty(None, &plain, &good, &context);
    assert!(!matches!(outcome, Err(ReliabilityError::JointLawRequired { .. })));
}

#[test]
fn s3_decision_reliability_assessment_refuses_short_non_finite_and_malformed_inputs() {
    use antecedent::analysis::decision_reliability_programs::{
        sampled_decision_estimate, selection_aware_winners_curse,
    };
    let context = ctx();
    let plan = BatchPlan::SquareRoot;
    let mean = Functional::ExpectedUtility;
    let independent = WithinStreamDependence::Independent;

    let good =
        sampled_decision_estimate(&[1.0, 2.0, 3.0, 4.0], None, independent, plan, &mean, &context)
            .expect("the valid control is estimated");
    assert!((good.estimate.value - 2.5).abs() < 1e-12);
    assert_eq!(good.estimate.n_draws, 4);

    let slot = |values: &[f64], dependence, functional: &Functional| {
        sampled_decision_estimate(values, None, dependence, plan, functional, &context)
            .expect_err("the hostile series is refused")
    };
    let short = slot(&[1.0, 2.0, 3.0], independent, &mean);
    assert_eq!(slot_of(&short), "draw_count");
    let nan = slot(&[1.0, f64::NAN, 3.0, 4.0], independent, &mean);
    assert_eq!(slot_of(&nan), "non_finite_utility");
    let level = slot(&[1.0, 2.0, 3.0, 4.0], independent, &Functional::Quantile { p: 1.0 });
    assert_eq!(slot_of(&level), "functional");
    let unknown = slot(&[1.0, 2.0, 3.0, 4.0], WithinStreamDependence::Unknown, &mean);
    assert_eq!(unknown, ReliabilityError::DependenceUnknown { what: "within_stream_serial" });

    let estimate = |se: f64| McEstimate {
        value: 1.0,
        standard_error: se,
        effective_sample_size: 40.0,
        n_draws: 40,
        method: StandardErrorMethod::IidSampleVariance,
    };
    let curse = |estimates: &[McEstimate], considered: u64, in_sample: f64| {
        selection_aware_winners_curse(
            estimates,
            considered,
            NoiseDependence::IndependentStreams,
            in_sample,
            &context,
        )
    };
    // One supplied standard error among two considered candidates pads one candidate.
    let bound = curse(&[estimate(0.1)], 2, 1.0).expect("the valid control is bounded");
    assert_eq!((bound.n_supplied, bound.padded_candidates), (1, 1));
    assert!(bound.bound.is_finite() && bound.bound >= 0.0);
    for refused in [
        curse(&[], 2, 1.0),
        curse(&[estimate(0.1), estimate(0.1)], 1, 1.0),
        curse(&[estimate(-0.1)], 2, 1.0),
        curse(&[estimate(f64::NAN)], 2, 1.0),
        curse(&[estimate(0.1)], 2, f64::INFINITY),
    ] {
        assert_eq!(
            slot_of(&refused.expect_err("the hostile input is refused")),
            "winners_curse_input"
        );
    }
}

// ---- design ranking ---------------------------------------------------------------------------

fn measure(count: u32, tag: u64) -> CandidateDesign {
    let variables: Arc<[VariableId]> = (0..count).map(VariableId::from_raw).collect();
    CandidateDesign::Measure(MeasurementPlan { variables, cost: DesignCost::zero(), tag })
}

fn graph_samples(weights: Vec<f64>) -> WeightedGraphSamples {
    let n = weights.len();
    let keys: Vec<u64> = (0..n as u64).collect();
    WeightedGraphSamples::new(weights, vec![GraphIdentFlag::Unidentified; n], keys)
        .expect("the ensemble is well formed")
}

fn eval_over(graphs: &WeightedGraphSamples) -> DesignEvaluationContext<'_, (), ()> {
    DesignEvaluationContext {
        graphs,
        effect_width: None,
        model_loglik: None,
        decisions: None,
        query_id_unlock: None,
        env_id_unlock: None,
        identified_under_intervention: None,
        graph_features: None,
    }
}

fn rank_config(max_batches: u32, batch_size: u32) -> DesignRankConfig {
    DesignRankConfig { min_batches: 4, max_batches, batch_size, rank_uncertainty_threshold: 0.0 }
}

#[test]
fn s3_design_ranking_refuses_no_candidates_empty_posterior_and_an_empty_batch_schedule() {
    let context = ctx();
    let graphs = graph_samples(vec![0.5, 0.25, 0.25]);
    let eval = eval_over(&graphs);
    let objective = DesignObjective::ReduceGraphEntropy;
    let ranker = DesignRanker::new().with_config(rank_config(4, 1));

    let ranking = ranker
        .rank(&objective, &[measure(1, 0)], &eval, &context)
        .expect("the valid control is ranked");
    assert_eq!(ranking.ranked.len(), 1);

    let none = ranker.rank(&objective, &[], &eval, &context).expect_err("no candidates");
    assert!(matches!(none, DesignError::EmptyCandidates), "{none:?}");

    let hollow = WeightedGraphSamples {
        n_samples: 0,
        weights: Vec::new().into(),
        identified: Vec::new().into(),
        graph_keys: Vec::new().into(),
        edge_marginals: None,
        orientation_marginals: None,
    };
    let refused = ranker
        .rank(&objective, &[measure(1, 0)], &eval_over(&hollow), &context)
        .expect_err("an empty posterior ensemble");
    assert!(matches!(refused, DesignError::EmptyPosterior), "{refused:?}");

    for config in [rank_config(0, 1), rank_config(4, 0)] {
        let refused = DesignRanker::new()
            .with_config(config)
            .rank(&objective, &[measure(1, 0)], &eval, &context)
            .expect_err("a schedule that draws nothing");
        assert!(matches!(refused, DesignError::Config(_)), "{refused:?}");
    }
}

/// A design engine's posterior rows for the equally weighted two-state guess, with the given
/// prior masses, observations, branch masses and posteriors.
fn engine_rows_request(
    states: [f64; 2],
    weights: [f64; 2],
    branch_masses: Option<Vec<f64>>,
    posterior: Vec<Vec<f64>>,
) -> antecedent::analysis::design_ranking::DesignRankingRequestWire {
    let quantity = |id: &str| {
        serde_json::to_value(antecedent_io::quantity_wire::ScientificQuantityWire::from(
            &ScientificQuantity { units: "points".into(), ..q("active", id) },
        ))
        .unwrap()
    };
    let statistics: Vec<f64> = (0..posterior.len()).map(|i| i as f64).collect();
    // JSON has no non-finite number, so a hostile mass travels as a placeholder and is restored
    // on the parsed request.
    let hostile = posterior.clone();
    let posterior: Vec<Vec<f64>> = posterior
        .into_iter()
        .map(|row| row.into_iter().map(|mass| if mass.is_finite() { mass } else { 0.0 }).collect())
        .collect();
    let mut request: antecedent::analysis::design_ranking::DesignRankingRequestWire =
        serde_json::from_value(serde_json::json!({
            "decision": {
                "contract_identity": "contract-1",
                "utility_unit": "utility",
                "action_ids": ["a", "b"],
                "intercepts": [1.0, 0.0],
                "slopes": [-1.0, 1.0],
                "prior": {"kind": "draws", "states": [0.0, 1.0]},
            },
            "candidates": [{
                "semantic_id": "engine",
                "sample_size": 1,
                "cost": {"amount": 0.0, "unit": "utility"},
                "signal": {
                    "prior_id": "prior-1",
                    "state_quantity": quantity("state"),
                    "observation_quantity": quantity("signal"),
                    "rng_seed": 7,
                    "evidence_lineage": ["snapshot:a"],
                    "conditional_independence": "iid_given_state",
                },
                "provider": {
                    "kind": "external",
                    "provider_id": "engine",
                    "object_id": "rows",
                    "version_id": "v1",
                    "snapshot_id": "snap",
                    "attestor": "lab",
                    "law": {
                        "mode": "posterior_rows",
                        "states": states,
                        "weights": weights,
                        "statistics": statistics,
                        "branch_masses": branch_masses,
                        "posterior": posterior,
                    },
                },
            }],
            "prior_observation_ids": ["obs-prior"],
            "source_digests": ["digest-a"],
            "rng_seed": 5,
        }))
        .unwrap();
    if let antecedent::analysis::design_ranking::ProviderDeclWire::External(external) =
        &mut request.candidates[0].provider
    {
        if let antecedent::analysis::design_ranking::ExternalLawDeclWire::PosteriorRows {
            posterior: declared,
            ..
        } = &mut external.law
        {
            *declared = hostile;
        }
    }
    request
}

#[test]
fn s3_design_ranking_engine_rows_refuse_unnormalized_posteriors_and_inconsistent_masses() {
    use antecedent::analysis::design_ranking::{DesignRankingError, evaluate};
    use antecedent_design::design_ranking_artifact::{
        ConsumeExpectation, DesignRankingArtifactError, LawWire, consume_wire,
    };
    use antecedent_design::evsi::EvsiError;
    use antecedent_design::signal::SignalError;

    let context = ctx();
    let valid = vec![vec![0.75, 0.25], vec![0.25, 0.75]];
    let rows = [0.0, 1.0];
    let control = evaluate(
        engine_rows_request(rows, [0.5, 0.5], Some(vec![0.5, 0.5]), valid.clone()),
        &context,
    )
    .expect("the valid control is ranked");
    assert!((control.report().candidates[0].evsi - 0.25).abs() < 1e-12);

    // Each hostile table is refused for its own reason, not by whichever check runs first.
    let reason = |error: &DesignRankingError| match error {
        DesignRankingError::Evsi(EvsiError::Signal(SignalError::PosteriorIncoherent)) => {
            "incoherent"
        }
        DesignRankingError::Evsi(EvsiError::Signal(SignalError::InvalidTable(_))) => {
            "invalid_table"
        }
        DesignRankingError::Evsi(EvsiError::PriorStatesMismatch(_)) => "mismatch",
        _ => "other",
    };
    let nan = vec![vec![f64::NAN, 0.25], vec![0.25, 0.75]];
    let negative = vec![vec![1.25, -0.25], vec![0.25, 0.75]];
    type RankingCase<'a> = (&'a str, &'a str, [f64; 2], [f64; 2], Option<Vec<f64>>, Vec<Vec<f64>>);
    let cases: Vec<RankingCase<'_>> = vec![
        (
            "a posterior that does not sum to one",
            "incoherent",
            rows,
            [0.5, 0.5],
            Some(vec![0.5, 0.5]),
            vec![vec![0.75, 0.5], vec![0.25, 0.75]],
        ),
        (
            "branch masses that do not average the posteriors back to the prior",
            "incoherent",
            rows,
            [0.5, 0.5],
            Some(vec![0.9, 0.1]),
            valid.clone(),
        ),
        (
            "prior masses that do not sum to one",
            "invalid_table",
            rows,
            [0.9, 0.5],
            Some(vec![0.5, 0.5]),
            valid.clone(),
        ),
        (
            "a table whose columns differ from the prior rows",
            "invalid_table",
            rows,
            [0.5, 0.5],
            Some(vec![0.5, 0.5]),
            vec![vec![0.75, 0.25, 0.0], vec![0.25, 0.75, 0.0]],
        ),
        (
            "branch masses that differ in count from the observations",
            "invalid_table",
            rows,
            [0.5, 0.5],
            Some(vec![0.5]),
            valid.clone(),
        ),
        (
            "a non-finite posterior mass",
            "invalid_table",
            rows,
            [0.5, 0.5],
            Some(vec![0.5, 0.5]),
            nan,
        ),
        (
            "a negative posterior mass",
            "invalid_table",
            rows,
            [0.5, 0.5],
            Some(vec![0.5, 0.5]),
            negative,
        ),
        (
            "posterior mass on a row the prior excludes",
            "incoherent",
            rows,
            [1.0, 0.0],
            Some(vec![0.5, 0.5]),
            valid.clone(),
        ),
        (
            "one simulated draw, which has no standard error",
            "invalid_table",
            rows,
            [0.5, 0.5],
            None,
            vec![vec![0.75, 0.25]],
        ),
        (
            "rows that are not the decision's prior rows",
            "mismatch",
            [0.0, 2.0],
            [0.5, 0.5],
            Some(vec![0.5, 0.5]),
            valid.clone(),
        ),
        (
            "prior masses that are not the decision's weights",
            "mismatch",
            rows,
            [0.6, 0.4],
            None,
            valid.clone(),
        ),
    ];
    for (what, expected, states, weights, masses, posterior) in cases {
        let error = evaluate(engine_rows_request(states, weights, masses, posterior), &context)
            .err()
            .unwrap_or_else(|| panic!("{what} must be refused"));
        assert_eq!(reason(&error), expected, "{what}: {error:?}");
    }

    // A resealed artifact whose retained rows, posteriors or recomputed error were altered no
    // longer reproduces the ranked value.
    let simulated = evaluate(engine_rows_request(rows, [0.5, 0.5], None, valid.clone()), &context)
        .expect("two simulated draws are ranked");
    for (what, wire) in
        [("the exact enumeration", control.artifact()), ("the simulation", simulated.artifact())]
    {
        consume_wire(wire, &ConsumeExpectation::default())
            .unwrap_or_else(|error| panic!("the honest artifact of {what} replays: {error:?}"));
    }
    let mut permuted = control.artifact().clone();
    let LawWire::PosteriorRows { states, .. } = &mut permuted.candidates[0].law else {
        panic!("the engine rows are retained");
    };
    states.swap(0, 1);
    // The equal-mass control is symmetric under a swap of its posterior rows, so the swap is
    // tried on an enumeration whose branch masses differ.
    let uneven = evaluate(
        engine_rows_request(
            rows,
            [0.5, 0.5],
            Some(vec![0.8, 0.2]),
            vec![vec![0.55, 0.45], vec![0.3, 0.7]],
        ),
        &context,
    )
    .expect("an enumeration with unequal branch masses is ranked");
    let mut swapped = uneven.artifact().clone();
    let LawWire::PosteriorRows { posterior, .. } = &mut swapped.candidates[0].law else {
        panic!("the engine rows are retained");
    };
    posterior.swap(0, 1);
    let mut replicated = simulated.artifact().clone();
    replicated.candidates[0].replicates = 1 << 40;
    let mut restated = simulated.artifact().clone();
    restated.candidates[0].stderr = 0.5;
    for (what, mut wire) in [
        ("permuted retained rows", permuted),
        ("swapped retained posteriors", swapped),
        ("a replicate count far above the retained draws", replicated),
        ("a standard error that is not the recomputed one", restated),
    ] {
        wire.reseal().expect("the altered artifact reseals");
        let error = consume_wire(&wire, &ConsumeExpectation::default())
            .err()
            .unwrap_or_else(|| panic!("{what} must be refused"));
        assert!(
            matches!(
                error,
                DesignRankingArtifactError::ReplayMismatch { .. }
                    | DesignRankingArtifactError::SignalInconsistent { .. }
            ),
            "{what}: refused for another reason: {error:?}"
        );
    }
}

// ---- compiled decision and value-of-information programs --------------------------------------

fn belief_study(bayesian: bool) -> Study {
    let schema = CausalSchemaBuilder::new()
        .continuous("t")
        .treatment()
        .continuous("y")
        .outcome()
        .build()
        .unwrap();
    let columns: [(&str, &[f64]); 2] = [
        ("t", &[0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        ("y", &[1.1, 3.0, 0.9, 3.1, 1.0, 2.9, 1.0, 3.0]),
    ];
    let data = TabularData::try_from_schema_f64(schema.clone(), columns).unwrap();
    let graph = StudyDag::from_named_edges(&schema, &[("t", "y")]).unwrap();
    let query =
        AverageEffectQuery::binary_ate(schema.id_of("t").unwrap(), schema.id_of("y").unwrap());
    let mut builder = Study::tabular(data).graph(graph).query(query);
    if bayesian {
        builder = builder.inference(InferenceMode::Bayesian(
            BayesianConfig::conjugate().n_draws(256).prior_scale(1.0e6),
        ));
    }
    builder.refute(RefuteSuite::None).bootstrap_replicates(0).build().unwrap()
}

#[test]
fn design_ranking_compiler_requires_a_parameter_posterior() {
    use antecedent::analysis::design_ranking::{DesignRankingError, compile_for_study};

    let request = engine_rows_request(
        [0.0, 1.0],
        [0.5, 0.5],
        Some(vec![0.5, 0.5]),
        vec![vec![0.9, 0.1], vec![0.1, 0.9]],
    );
    let ctx = ExecutionContext::for_tests(1);
    let plan = compile_for_study(&belief_study(true), request.clone(), &ctx).unwrap();
    assert!(plan.lowered().unwrap().evidence().decision().unwrap().information_value().is_some());
    assert!(matches!(
        compile_for_study(&belief_study(false), request, &ctx),
        Err(DesignRankingError::Compile(_))
    ));
}

/// Act pays `-0.5 + effect`, wait pays zero.
fn affine_problem() -> DecisionProblem<usize, f64> {
    let utility = AffineUtility::new(vec![0.0, -0.5], vec![0.0, 1.0]).unwrap();
    DecisionProblem::new(vec![0, 1], Arc::new(utility), vec![])
}

fn compile_request() -> DecisionCompileRequest {
    DecisionCompileRequest::new(CarrierDemand::Mean)
        .with_contract_identity("launch-decision")
        .with_utility_unit("net_margin")
}

#[test]
fn s3_contract_attached_decision_compile_refuses_empty_actions_threshold_and_blank_identity() {
    let context = ExecutionContext::for_tests(1);
    let study = belief_study(false);
    let plan = study
        .compile_for_decision(&affine_problem(), &compile_request(), &context)
        .expect("the valid control compiles");
    let decision = plan.lowered().unwrap().evidence().decision().expect("layer four decides");
    assert_eq!(decision.actions(), 2);
    assert_eq!(decision.carrier(), CarrierDemand::Mean);

    let mut empty = affine_problem();
    empty.actions.clear();
    let error = study.compile_for_decision(&empty, &compile_request(), &context).unwrap_err();
    assert_eq!(error.reason_code(), Some("invalid_argument"));
    assert!(error.to_string().contains("no actions"), "{error}");

    let mut loose = affine_problem();
    loose.chance_threshold = 1.5;
    let error = study.compile_for_decision(&loose, &compile_request(), &context).unwrap_err();
    assert_eq!(error.reason_code(), Some("invalid_argument"));
    assert!(error.to_string().contains("chance_threshold"), "{error}");

    let blank = DecisionCompileRequest::new(CarrierDemand::Mean)
        .with_contract_identity("  ")
        .with_utility_unit("net_margin");
    let error = study.compile_for_decision(&affine_problem(), &blank, &context).unwrap_err();
    assert_eq!(error.reason_code(), Some("invalid_argument"));
}

fn signal_quantity(id: &str) -> antecedent_contract::ScientificQuantity {
    antecedent_contract::ScientificQuantity {
        variable_id: id.into(),
        variable_name: id.into(),
        role: QuantityRole::Outcome,
        units: "dimensionless".into(),
        population_id: "target".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "state".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn evsi_request() -> EvsiRequest {
    let provider: Arc<dyn SignalProvider> = Arc::new(NativeGaussianMeanSignal::new(12.0).unwrap());
    EvsiRequest {
        decision_contract_identity: "contract-1".into(),
        utility_unit: "utility".into(),
        action_ids: vec!["stay".into(), "treat".into()],
        candidates: vec![EvsiCandidate {
            semantic_id: "gauss".into(),
            design: CandidateDesign::IncreaseSamplingRate(SamplingPlan {
                additional_samples: 4,
                cost: DesignCost::zero(),
                tag: 0,
            }),
            signal_request: SignalRequest {
                candidate_id: "gauss".into(),
                prior_id: "prior-1".into(),
                state_quantity: signal_quantity("schema:theta"),
                observation_quantity: signal_quantity("schema:signal"),
                sample_size: 4,
                rng_seed: 11,
                evidence_lineage: vec!["snapshot:a".into()],
                conditional_independence: "iid_given_state".into(),
                limits: SignalLimits::default(),
            },
            provider,
            cost: StudyCostSpec { amount: 0.0, unit: "utility".into() },
            reused_observation_ids: vec!["obs-future".into()],
        }],
        cost_map: None,
        require_net_value: false,
        prior_observation_ids: vec!["obs-prior".into()],
        rank_config: rank_config(4, 4),
        rng_seed: 5,
        mc_error_tolerance: 1e-3,
        tie_tolerance: 1e-12,
        max_candidates: 16,
    }
}

#[test]
fn s3_evsi_attached_decision_compile_refuses_misaligned_ids_and_malformed_schedules() {
    let context = ExecutionContext::for_tests(1);
    let study = belief_study(true);
    let problem = affine_problem();
    let plan = study
        .compile_for_evsi(&problem, &evsi_request(), &context)
        .expect("the valid control compiles");
    let decision = plan.lowered().unwrap().evidence().decision().expect("layer four decides");
    assert!(decision.information_value().is_some(), "the program carries the request");

    let mut ids = evsi_request();
    ids.action_ids.push("extra".into());
    let error = study.compile_for_evsi(&problem, &ids, &context).unwrap_err();
    assert_eq!(error.reason_code(), Some("invalid_argument"));
    assert!(error.to_string().contains("3 action ids for 2 actions"), "{error}");

    let mut capped = evsi_request();
    capped.max_candidates = 0;
    let error = study.compile_for_evsi(&problem, &capped, &context).unwrap_err();
    assert_eq!(error.reason_code(), Some("invalid_argument"));
    assert!(error.to_string().contains("max_candidates"), "{error}");

    let mut tolerance = evsi_request();
    tolerance.mc_error_tolerance = f64::NAN;
    let error = study.compile_for_evsi(&problem, &tolerance, &context).unwrap_err();
    assert_eq!(error.reason_code(), Some("invalid_argument"));

    let mut schedule = evsi_request();
    schedule.rank_config = rank_config(0, 4);
    let error = study.compile_for_evsi(&problem, &schedule, &context).unwrap_err();
    assert_eq!(error.reason_code(), Some("invalid_argument"));
}

// ---- finite-action inverse outcome ------------------------------------------------------------

/// `E[Y^do(a)] = 1 + 2a` on five grid points.
fn linear_forward() -> ForwardEvaluation {
    let grid = [0.0, 0.5, 1.0, 1.5, 2.0];
    ForwardEvaluation {
        outcome: "y".into(),
        population: "source".into(),
        claim_id: None,
        program_id: None,
        data_snapshot_id: None,
        mean_response: true,
        point_identified: true,
        dimension: 1,
        points: grid.iter().map(|a| vec![*a]).collect(),
        mean: grid.iter().map(|a| 1.0 + 2.0 * a).collect(),
        support: vec![SupportStatus::Supported; grid.len()],
        support_basis: SupportBasis::SurfaceWorstCase,
        interval: None,
        assumptions: vec!["declared linear response".into()],
    }
}

fn grid_action(label: &str, point: f64) -> ActionSpec {
    ActionSpec { label: label.into(), point: vec![point], cost: 1.0, constraints: vec![] }
}

#[test]
fn s3_finite_action_inverse_refuses_unsupported_queries_hostile_targets_and_actions() {
    let classify_inverse_outcome = antecedent::analysis::api::classify_inverse_outcome;
    let context = ctx();
    let cancel = &context.cancellation;
    let actions = [grid_action("a0", 0.0), grid_action("a1", 1.0), grid_action("a2", 2.0)];
    let target = |threshold: f64| OutcomeQuery::TargetMean {
        threshold,
        direction: TargetDirection::AtLeast,
    };

    // E = 1 + 2a >= 3 holds from a = 1 on: a1 and a2 are feasible, a0 is not.
    let report =
        classify_inverse_outcome(&target(3.0), &linear_forward(), &actions, None, 0.0, cancel)
            .expect("the valid control is classified");
    assert_eq!(report.feasible, vec!["a1".to_owned(), "a2".to_owned()]);
    assert_eq!(report.infeasible, vec!["a0".to_owned()]);

    let classify =
        |query: &OutcomeQuery, forward: &ForwardEvaluation, grid: &[ActionSpec], tolerance: f64| {
            classify_inverse_outcome(query, forward, grid, None, tolerance, cancel)
                .expect_err("the hostile input is refused")
        };
    let chance = classify(
        &OutcomeQuery::ChanceConstraint { threshold: 3.0, probability: 0.9 },
        &linear_forward(),
        &actions,
        0.0,
    );
    assert_eq!(chance.code, "inverse_functional_unsupported");
    assert_eq!(chance.detail, antecedent_core::reason_details::inverse::PROBABILITY_TARGET);
    let quantile = classify(
        &OutcomeQuery::Quantile { level: 0.5, threshold: 3.0 },
        &linear_forward(),
        &actions,
        0.0,
    );
    assert_eq!(quantile.detail, antecedent_core::reason_details::inverse::QUANTILE_TARGET);
    let scenarios =
        classify(&OutcomeQuery::ObservationalScenarios, &linear_forward(), &actions, 0.0);
    assert_eq!(scenarios.detail, antecedent_core::reason_details::inverse::OBSERVATIONAL_SCENARIOS);

    let nan = classify(&target(f64::NAN), &linear_forward(), &actions, 0.0);
    assert_eq!(nan.code, "invalid_argument");
    assert_eq!(nan.detail, antecedent_core::reason_details::inverse::INVALID_TARGET);
    let negative = classify(&target(3.0), &linear_forward(), &actions, -1.0);
    assert_eq!(negative.detail, antecedent_core::reason_details::inverse::INVALID_TARGET);

    let mut contrast = linear_forward();
    contrast.mean_response = false;
    let refused = classify(&target(3.0), &contrast, &actions, 0.0);
    assert_eq!(refused.detail, antecedent_core::reason_details::inverse::FORWARD_NOT_MEAN_RESPONSE);
    let mut repeated = linear_forward();
    repeated.points[1] = repeated.points[0].clone();
    let refused = classify(&target(3.0), &repeated, &actions, 0.0);
    assert_eq!(refused.detail, antecedent_core::reason_details::inverse::INVALID_FORWARD);

    let invalid_action = antecedent_core::reason_details::inverse::INVALID_ACTION;
    assert_eq!(classify(&target(3.0), &linear_forward(), &[], 0.0).detail, invalid_action);
    let twice = [grid_action("a0", 0.0), grid_action("a0", 1.0)];
    assert_eq!(classify(&target(3.0), &linear_forward(), &twice, 0.0).detail, invalid_action);
    let off_grid = [grid_action("a0", f64::INFINITY)];
    assert_eq!(classify(&target(3.0), &linear_forward(), &off_grid, 0.0).detail, invalid_action);

    let stopped = ctx();
    stopped.cancellation.cancel();
    let refused = classify_inverse_outcome(
        &target(3.0),
        &linear_forward(),
        &actions,
        None,
        0.0,
        &stopped.cancellation,
    )
    .expect_err("a cancelled enumeration reports no verdict");
    assert_eq!(refused.detail, antecedent_core::reason_details::inverse::CANCELLED);
}

// ---- identification repair --------------------------------------------------------------------

const T: u32 = 0;
const Y: u32 = 1;
const Z1: u32 = 2;
const Z2: u32 = 3;
const W: u32 = 4;
const D: u32 = 5;

fn var(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn confounded_graph() -> Dag {
    let mut graph = Dag::with_variables(6);
    for (from, to) in [(Z1, T), (Z1, Y), (Z2, T), (Z2, Y), (T, Y), (W, Z1), (T, D)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    graph
}

fn observed_regime(population: &str, measured: &[u32]) -> EvidenceRegime {
    EvidenceRegime::try_new(
        RegimeId::from_raw(0),
        RegimeKind::Observational,
        EvidenceKind::Available,
        Vec::<VariableId>::new(),
        Vec::<InterventionAssignment>::new(),
        measured.iter().copied().map(var).collect::<Vec<_>>(),
        population,
        DistributionAvailability::Joint,
    )
    .expect("the regime is well formed")
}

#[test]
fn s3_identification_repair_checks_regimes_against_the_declared_population_and_cancellation() {
    let context = ctx();
    let family = BackdoorRepairFamily::try_new(
        confounded_graph(),
        var(T),
        var(Y),
        "pop",
        [var(T), var(Y)],
        &[],
    )
    .expect("the confounded contract is a failure to repair");

    // Joint observation of the treatment, outcome and both confounders identifies the effect.
    let verdict = family
        .check_regimes(&[observed_regime("pop", &[T, Y, Z1, Z2])], &context)
        .expect("not cancelled");
    assert!(
        matches!(&verdict, FamilyVerdict::Sufficient(derivation) if derivation.verified),
        "{verdict:?}"
    );

    // The same measurement in another population is no evidence in the contract's population.
    let elsewhere = family
        .check_regimes(&[observed_regime("elsewhere", &[T, Y, Z1, Z2])], &context)
        .expect("not cancelled");
    assert!(matches!(elsewhere, FamilyVerdict::Insufficient { .. }), "{elsewhere:?}");
    // A joint law without the outcome cannot identify the effect of the treatment on it.
    let partial = family
        .check_regimes(&[observed_regime("pop", &[T, Z1, Z2])], &context)
        .expect("not cancelled");
    assert!(matches!(partial, FamilyVerdict::Insufficient { .. }), "{partial:?}");

    let stopped = ctx();
    stopped.cancellation.cancel();
    let refused = family.check_regimes(&[], &stopped);
    assert_eq!(refused, Err(RepairCancelled));

    let same = BackdoorRepairFamily::try_new(
        confounded_graph(),
        var(T),
        var(T),
        "pop",
        [var(T), var(Y)],
        &[],
    )
    .expect_err("a treatment that is its own outcome is refused");
    assert_eq!(same.code, "invalid_argument");
}

// ---- identified-set decisions -----------------------------------------------------------------

fn interval(id: &str, lower: f64, upper: f64) -> IdentifiedUtility {
    IdentifiedUtility {
        action_id: id.into(),
        utility: IdentifiedSet { lower, upper },
        hard_exclusions: vec![],
        support: AtomSupport::supported(),
    }
}

fn admissible(
    criterion: DecisionCriterion,
    policy: StructuralPolicy,
) -> AdmissibleDecisionContract {
    let mut declared = contract(vec![action("A", "do(a=0)"), action("B", "do(a=1)")]);
    declared.criterion = criterion;
    declared.structural_policy = policy;
    AdmissibleDecisionContract { contract: declared, rules: AdmissibilityRules::default() }
}

#[test]
fn s3_identified_set_decision_refuses_inverted_repeated_and_distributional_claims() {
    let evaluate = antecedent::design::decision_adapters::evaluate_identified_sets;
    let report =
        admissible(DecisionCriterion::PosteriorExpectedUtility, StructuralPolicy::ReportOnly);
    let sets = || vec![interval("A", 2.0, 8.0), interval("B", 4.0, 6.0)];

    // A in [2, 8], B in [4, 6]: the lower bound favours B and the upper bound favours A.
    let decision = evaluate(&report, &sets()).expect("the valid control is evaluated");
    assert_eq!(decision.lower_leader.as_deref(), Some("B"));
    assert_eq!(decision.upper_leader.as_deref(), Some("A"));
    assert!(decision.conflicting_leaders);

    let inverted = evaluate(&report, &[interval("A", 8.0, 2.0), interval("B", 4.0, 6.0)]);
    assert!(
        matches!(inverted, Err(AdapterError::InvalidInterval(ref id)) if id == "A"),
        "{inverted:?}"
    );
    let unbounded = evaluate(&report, &[interval("A", 2.0, f64::NAN), interval("B", 4.0, 6.0)]);
    assert!(matches!(unbounded, Err(AdapterError::InvalidInterval(ref id)) if id == "A"));
    let twice = evaluate(&report, &[interval("A", 2.0, 8.0), interval("A", 3.0, 4.0)]);
    assert!(matches!(twice, Err(AdapterError::DuplicateAction(ref id)) if id == "A"), "{twice:?}");
    let ghost = evaluate(&report, &[interval("A", 2.0, 8.0), interval("Z", 3.0, 4.0)]);
    assert!(matches!(ghost, Err(AdapterError::UnknownAction(ref id)) if id == "Z"), "{ghost:?}");
    let missing = evaluate(&report, &[interval("A", 2.0, 8.0)]);
    assert!(
        matches!(missing, Err(AdapterError::MissingAction(ref id)) if id == "B"),
        "{missing:?}"
    );

    for criterion in [
        DecisionCriterion::Quantile { p: 0.5 },
        DecisionCriterion::ThresholdProbability { threshold: 1.0 },
        DecisionCriterion::ExpectedRegret,
    ] {
        let distributional = admissible(criterion, StructuralPolicy::ReportOnly);
        let refused = evaluate(&distributional, &sets());
        assert!(matches!(refused, Err(AdapterError::CriterionNotSupportedForSet)), "{refused:?}");
    }
    let bayes = admissible(
        DecisionCriterion::PosteriorExpectedUtility,
        StructuralPolicy::BayesOverStructures,
    );
    let refused = evaluate(&bayes, &sets());
    assert!(matches!(refused, Err(AdapterError::BayesOverIdentifiedSet)), "{refused:?}");

    // Interval arithmetic over one input is the input's own interval.
    let utility_interval = antecedent::design::decision_adapters::utility_interval;
    let two = two_action_contract();
    let enclosed = utility_interval(&two, "treat", &[IdentifiedSet::try_new(1.0, 2.0).unwrap()])
        .expect("the valid control is enclosed");
    assert_eq!((enclosed.lower, enclosed.upper), (1.0, 2.0));
    let unknown = utility_interval(&two, "ghost", &[IdentifiedSet::try_new(1.0, 2.0).unwrap()]);
    assert!(matches!(unknown, Err(AdapterError::UnknownAction(ref id)) if id == "ghost"));
    let counted = utility_interval(&two, "treat", &[]);
    assert!(matches!(counted, Err(AdapterError::InvalidInterval(ref id)) if id == "treat"));
    let reversed = utility_interval(&two, "treat", &[IdentifiedSet { lower: 2.0, upper: 1.0 }]);
    assert!(matches!(reversed, Err(AdapterError::InvalidInterval(ref id)) if id == "treat"));
}

// ---- integrated schedule decision -------------------------------------------------------------

fn schedule_declaration() -> ScheduleDecisionDeclaration {
    ScheduleDecisionDeclaration {
        schedules: vec![0, 1, 2, 3],
        structures: vec![ScheduleStructure::BothActionsCausal, ScheduleStructure::FirstActionOnly],
        preference_costs: vec![[0.0, 0.0625, 0.125, 0.1875], [0.0, 0.125, 0.0625, 0.25]],
        calibration_design: None,
    }
}

fn schedule_source() -> Vec<ScheduleSourceSubject> {
    let mut rows = Vec::new();
    for baseline in [false, true] {
        for code in 0..4_usize {
            for i in 0..24 {
                let endpoint = 0.25 + 0.125 * code as f64 + if baseline { 0.0625 } else { 0.0 };
                rows.push(ScheduleSourceSubject {
                    baseline,
                    actions: [code >= 2, code % 2 == 1],
                    endpoint: (i < 22).then_some(endpoint),
                });
            }
        }
    }
    rows
}

#[test]
fn s3_integrated_schedule_decision_execute_refuses_a_cancelled_context() {
    let target: Vec<bool> = (0..40).map(|i| i % 2 == 0).collect();
    let prepared: PreparedIntegratedScheduleDecision = PreparedIntegratedScheduleDecision::compile(
        ScheduleSourceFit::fit(&schedule_source()).expect("the source fit is admitted"),
        ScheduleTargetCohort::fit(&target).expect("the target cohort is admitted"),
        schedule_declaration(),
    )
    .expect("the declaration compiles");

    let decision = prepared.execute(&ctx()).expect("the valid control is executed");
    // Half of each baseline stratum is first assigned the second treatment arm: 48 of 96.
    assert_eq!(decision.first_assignment, [0.5, 0.5]);
    assert!(decision.minimum_coverage > 0.0 && decision.minimum_coverage <= 1.0);
    assert!(!decision.optimum_set.is_empty());

    let stopped = ctx();
    stopped.cancellation.cancel();
    let refused = prepared.execute(&stopped).expect_err("a cancelled context stops");
    assert_eq!(refused, ScheduleDecisionError::Cancelled);
}

// ---- native cohort fit ------------------------------------------------------------------------

const COHORT_SOURCE: &[u8] = include_bytes!(
    "../../../crates/antecedent-io-core/tests/fixtures/cohort_decision_source_v1.bin"
);
const COHORT_SOURCE_IDENTITY: &str =
    "6fd024b0c15c6416187582f952b3c6c0cdb1ed8ebca01b8851209a50eb82140d";

fn unsupported_text(error: &EstimationError) -> &'static str {
    match error {
        EstimationError::Unsupported { message } => message,
        _ => "another refusal",
    }
}

#[test]
fn s3_native_cohort_fit_refuses_ragged_short_and_non_finite_columns() {
    let source = CohortDecisionSource::consume(
        COHORT_SOURCE,
        &CohortExpectation::for_identity(COHORT_SOURCE_IDENTITY),
    )
    .expect("the cohort source");
    let mut response_quantity = source.quantity().clone();
    response_quantity.functional_id = "conditional_mean_difference".into();
    let mut modifier = response_quantity.clone();
    modifier.variable_id = "z".into();
    modifier.variable_name = "z".into();
    modifier.role = QuantityRole::Covariate;
    modifier.units = "1".into();
    modifier.regime_id = "observed".into();
    modifier.functional_id = "mean".into();
    let response = (&response_quantity).into();
    let modifiers = [(&modifier).into()];

    let feature = [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0];
    let outcome = [0.0, 1.0, 2.0, 2.0, 3.0, 4.0, 2.0, 3.5, 5.0, 4.0, 5.5, 7.0];
    let treatment = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let columns: [&[f64]; 1] = [&feature];
    assert!(fit_cohort_effect(&outcome, &treatment, &columns, &response, &modifiers).is_ok());

    let program: CompiledNativeCohortFit<'_> =
        Study::compile_native_cohort_fit(&outcome, &treatment, &columns, &response, &modifiers)
            .expect("the valid control compiles");
    let run = program.execute(&ctx()).expect("the valid control is fitted");
    assert_eq!(run.fit.rows().outcome.len(), 12);

    // One treatment value short of the outcome column.
    let ragged = fit_cohort_effect(&outcome, &treatment[1..], &columns, &response, &modifiers)
        .expect_err("ragged columns are refused");
    assert!(
        unsupported_text(&ragged).contains("column lengths or declarations differ"),
        "{ragged:?}"
    );
    // A feature column with no declared quantity.
    let undeclared = fit_cohort_effect(&outcome, &treatment, &columns, &response, &[])
        .expect_err("an undeclared feature is refused");
    assert!(unsupported_text(&undeclared).contains("column lengths or declarations differ"));
    // Four rows cannot support the four design columns of one feature.
    let short_columns: [&[f64]; 1] = [&feature[..4]];
    let short =
        fit_cohort_effect(&outcome[..4], &treatment[..4], &short_columns, &response, &modifiers)
            .expect_err("too few rows are refused");
    assert!(unsupported_text(&short).contains("more rows than design columns"), "{short:?}");
    let mut hostile = outcome;
    hostile[5] = f64::NAN;
    let non_finite = fit_cohort_effect(&hostile, &treatment, &columns, &response, &modifiers)
        .expect_err("a non-finite outcome is refused");
    assert!(unsupported_text(&non_finite).contains("non-finite input value"), "{non_finite:?}");
}
