//! Experiment and measurement design: which study, measurement or policy to run next.
//!
//! Use this module when the question is what to do next rather than what the current data
//! estimate: rank candidate designs by how much they would raise the probability that a query
//! is identified, plan experiments and sample sizes, search adaptive policy families, and
//! evaluate decisions with their reliability and robustness records. Ranking is advisory: it
//! runs no analysis.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_contract::{ObligationKind, ObligationRecord, ObligationScope};
use antecedent_core::{
    AssumptionSource, AssumptionStatus, ExecutionContext, MonteCarloBudget, QueryId,
    SemanticDigest, VariableId,
};

use crate::analysis::CausalContract;
use crate::error::CausalError;
use crate::support::CellStatus;

pub use crate::analysis::composition_integrated_schedule::{
    CompiledIntegratedScheduleDecision, compile_integrated_schedule_decision,
    compile_schedule_decision_bundle, consume_schedule_decision_bundle,
    consume_schedule_decision_bundle_with_context,
};
/// Experiment planning types; [`crate::analysis::planning`] compiles and
/// executes a plan. A plan's `experiment_candidate` and `sampling_candidate`
/// feed [`rank_designs_bound`] with the planned sample size.
pub use crate::analysis::planning::{PlannedExperiment, PlanningPlan, STANDALONE_PLANNING};
/// Bounded search over history-dependent policy families (schedule, threshold, piecewise,
/// linear feedback, tree) against a response source, with path constraints, held-out evaluation
/// and a replayable record. A fitted causal model is a response source through
/// [`crate::gcm::ModelPolicySource`].
pub use antecedent_design::adaptive_policy::{
    AdaptivePolicyError, AdaptivePolicyFamily, ParameterBound, PolicyFeature, PolicyRule,
};
pub use antecedent_design::adaptive_policy_search::{
    AdaptivePolicySearchError, AdaptivePolicySearchResult, ChanceBound, ConstraintReport,
    DrawSplit, FamilySearchResult, HeldOutDesign, HeldOutRequirement, PairedContrast,
    PolicyAttempt, PolicyConstraints, PolicyEvaluation, PolicyObjective, PolicyPath,
    PolicyRolloutSource, PolicySearchOptions, PolicyStanding, PreparedAdaptivePolicySearch,
    ResponseStanding, SearchStop, StandingRequest,
};
/// End-to-end finite schedule decision with joint source, transport, structural and preference uncertainty.
pub use antecedent_design::intervention_schedule_decision::{
    IntegratedScheduleBundle, IntegratedScheduleDecision, PreparedIntegratedScheduleDecision,
    ScheduleBundleError, ScheduleCalibrationDesign, ScheduleDecisionDeclaration,
    ScheduleDecisionError, ScheduleScenarioResult, ScheduleSourceFit, ScheduleSourceSubject,
    ScheduleStructure, ScheduleTargetCohort, ScheduleUtilityDifference,
};
pub use antecedent_design::planning::{
    AnalyticCharacteristics, ArmComparison, FactorialContrast, FamilyCharacteristics, FamilyPower,
    FamilySimulation, InterferenceExposure, Multiplicity, NormalPrior, OutcomeModel,
    PLANNING_NEXT_ATTEMPTS, PlannedDesign, PlanningAssumptions, PlanningCriterion, PlanningGoal,
    PlanningRefusal, PlanningRequest, PlanningResult, SequentialCharacteristics,
    SequentialSimulation, SimulatedCharacteristics, SimulationSpec, StratumSpec, SuccessCriterion,
    TestSidedness,
};
pub use antecedent_design::{
    AffineUtility, BinomialSignal, CandidateDesign, ConstraintViolation, DecisionConstraint,
    DecisionEvaluation, DecisionPrior, DecisionProblem, DecisionProblemId, DecisionRegistry,
    DecisionSignal, DesignConstraints, DesignCost, DesignError, DesignEvaluationContext,
    DesignObjective, DesignRankConfig, DesignRanker, EffectWidthContext, EnvironmentGramSpec,
    EnvironmentPlan, ExperimentPlan, GaussianMeanSignal, InterventionDesignEffect,
    MeasureColumnSpec, MeasurementPlan, ModelLoglikDraws, PreposteriorAnalysis, RankedCandidate,
    SamplingPlan, ScoreEvaluation, ScoredDesignRanking, Utility,
};
/// Candidate studies generated from verified obligations, the plan of options that
/// close an identification gap, and the derived structure of a graph posterior.
pub use antecedent_design::{
    CandidateGeneration, CandidateTemplate, ConfounderPriorDeclaration, ConfounderValueFrame,
    DurableStudyCandidate, EvidencePlan, EvidencePlanArtifact, EvidencePlanArtifactError,
    GraphPosteriorSample, GridUtility, PlanOption, PlanOutcome, PlanValue, PlanValueBasis,
    RepairReport, StudyDeclarations, StudyKind, UnmatchedObligation, UnverifiedStudy,
    VerifiedUnlocks, generate_candidates, mutilate, verified_unlocks,
};
use antecedent_design::{ObjectiveChannel, ObjectiveScorer};

/// Declare a durable study candidate Antecedent need not conduct: check its declaration and
/// return its semantic id (`sc1:<digest>`) with the evidence it offers, as screens an
/// obligation tests with [`antecedent_contract::EvidenceObligation::addressed_by`]. A proposed
/// regime stays proposed and never becomes available evidence. Published as
/// `planning.design_study_candidate`.
///
/// # Errors
/// The support refusal of the unit in a release build; `study_candidate.wrong_contract`
/// naming the first failed declaration rule. The declaration runs as the program of its
/// family under `ctx`.
pub fn declare_study_candidate(
    candidate: &DurableStudyCandidate,
    ctx: &ExecutionContext,
) -> Result<
    (std::sync::Arc<str>, Vec<antecedent_contract::EvidenceOffer>),
    antecedent_design::StudyCandidateError,
> {
    let (scoped, publication) = crate::analysis::supplied_terminal::enter_family_dispatch(
        ctx,
        crate::planner::lowered::ProgramCell::DesignStudyCandidate,
        "antecedent.design.study_candidate",
        {
            let mut declaration = crate::analysis::supplied_identity::Declaration::new(
                "antecedent.design.study_candidate.v2",
            );
            declaration.field("candidate", &*candidate.semantic_id());
            declaration.finish()
        },
    )
    .map_err(|error| antecedent_design::StudyCandidateError {
        code: error.code(),
        detail: error.detail,
        message: error.to_string(),
    })?;
    publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
        candidate.validate().map(|()| (candidate.semantic_id(), candidate.offers()))
    }))
}
/// Study planning over the mz-transport and mixed-source catalogs: declared
/// candidate studies, the bounded cost-ordered plan, arrival and the portable
/// `study_plan_v1` artifact.
pub use antecedent_design::{
    StudyArrival, StudyArrivalDecision, StudyCandidate, StudyCost, StudyPlan,
    StudyPlanArtifactWire, StudyPlanConsumeLimits, StudyPlanError, StudyPlanLimits,
    StudyPlanProposal, StudyPlanResult, StudyPlanRoute, StudyPlanStop, StudyProposal,
    StudySubsetOutcome,
};
pub use antecedent_stats::adaptive_inference::group_sequential::SpendingFunction;

/// The posterior with each structure flagged by running the ID algorithm on it.
///
/// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
/// names. This forwards to [`antecedent_design::structure_posterior`].
///
/// # Errors
/// An empty or invalid posterior (a non-finite, negative or all-zero weight), or
/// any refusal of `identifies`.
#[deprecated(
    since = "3.1.0",
    note = "use the compiled StructureIdentification route, which calls this kernel function with the same inputs"
)]
pub fn structure_posterior(
    samples: &[antecedent_design::GraphPosteriorSample],
    treatment: antecedent_core::ids::VariableId,
    outcome: antecedent_core::ids::VariableId,
) -> Result<
    antecedent_prob::graph_samples::WeightedGraphSamples,
    antecedent_design::StructureIdentificationError,
> {
    antecedent_design::structure_posterior(samples, treatment, outcome)
}

/// Compile the declared candidates and plan the cheapest subset of at most
/// three that would make the failed mz-transport or mixed-source decision identify, under one
/// shared search budget (see `antecedent_identify::plan_study_additions`).
/// The result is invariant to candidate and source declaration order.
///
/// The caller's operation budget is compared with the candidate count before
/// any candidate is compiled. Memory is that declaration, further limited by
/// the execution pool.
///
/// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
/// names. This forwards to [`antecedent_design::plan_studies`].
///
/// # Errors
/// Every `StudyPlanRefusal` of the planner, plus
/// `study_plan.invalid_candidate` for a declaration that does not compile
/// (empty or overlapping margin, a variable outside the graph, levels that do
/// not assign every intervention or leave the declared domain, no recruitment
/// declaration, or a level label `id#k` that a base regime already uses).
#[deprecated(
    since = "3.1.0",
    note = "use the compiled StudyAdditionPlanning route, which calls this kernel function with the same inputs"
)]
pub fn plan_studies(
    graph: &antecedent_graph::admg::Admg,
    route: &antecedent_identify::StudyPlanRoute,
    catalog: &antecedent_core::EvidenceCatalog,
    candidates: &[antecedent_design::StudyCandidate],
    limits: antecedent_identify::StudyPlanLimits,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<antecedent_design::StudyPlanResult, antecedent_design::StudyPlanError> {
    antecedent_design::plan_studies(graph, route, catalog, candidates, limits, ctx)
}

/// Per-structure identification after an experiment that sets `targets`: the ID
/// algorithm on each structure's `mutilate`d graph. This is the flag vector the
/// ranker's `identified_under_intervention` expects.
///
/// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
/// names. This forwards to [`antecedent_design::identified_under_intervention`].
///
/// # Errors
/// As `structure_posterior`, and an unknown target.
#[deprecated(
    since = "3.1.0",
    note = "use the compiled StructureIdentification route, which calls this kernel function with the same inputs"
)]
pub fn identified_under_intervention(
    samples: &[antecedent_design::GraphPosteriorSample],
    treatment: antecedent_core::ids::VariableId,
    outcome: antecedent_core::ids::VariableId,
    targets: &[antecedent_core::ids::VariableId],
) -> Result<
    Vec<antecedent_prob::graph_samples::GraphIdentFlag>,
    antecedent_design::StructureIdentificationError,
> {
    antecedent_design::identified_under_intervention(samples, treatment, outcome, targets)
}

/// Evaluate the Bayes action and its expected regret under equally weighted draws of
/// the decision state.
///
/// Constraints define the admissible actions (minimum satisfaction plus `1e-12` at
/// least `chance_threshold`); inadmissible actions are excluded from both the choice
/// and the perfect-information benchmark.
///
/// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
/// names. This forwards to [`antecedent_design::evaluate_decision`].
///
/// # Errors
///
/// Utility callback failures, empty actions or draws, and
/// `DesignError::NoAdmissibleAction` when no action meets the threshold (there is
/// no decision to value, so no number is fabricated).
#[deprecated(
    since = "3.1.0",
    note = "use the compiled FiniteActionDecision route, which calls this kernel function with the same inputs"
)]
pub fn evaluate_decision<A, O>(
    problem: &antecedent_design::DecisionProblem<A, O>,
    outcomes: &[O],
) -> Result<antecedent_design::DecisionEvaluation, antecedent_design::DesignError> {
    antecedent_design::evaluate_decision(problem, outcomes)
}

/// Obligations inspected before the existing ranker runs.
///
/// This is not a second ranker. Unsupported candidates become typed violations,
/// not proxy scores.
#[derive(Clone, Debug, PartialEq)]
pub struct DesignRankPreview {
    /// Required posterior / model / mapping / update-rule obligations.
    pub obligations: Arc<[ObligationRecord]>,
    /// Unidentified mass on the declared structural distribution, when present.
    pub unidentified_mass: Option<f64>,
    /// Prepared target identity the ranking is bound to.
    pub target: SemanticDigest,
    /// Candidates that must not be scored.
    pub violations: Arc<[ConstraintViolation]>,
    /// Required utility cannot be evaluated; ranking is incomplete.
    pub unresolved: bool,
}

/// Rank candidate designs under an objective, with no contract binding.
///
/// Crate-internal: the public entries are [`preview_design_rank`] and
/// [`rank_designs_bound`], which refuse an unsupported or unprepared contract and
/// report the candidates the objective cannot score before this ranker runs.
///
/// # Errors
///
/// Propagates design evaluation failures.
pub(crate) fn rank_designs<A, O>(
    ranker: &DesignRanker,
    objective: &DesignObjective,
    candidates: &[CandidateDesign],
    eval: &DesignEvaluationContext<'_, A, O>,
    ctx: &ExecutionContext,
) -> Result<ScoredDesignRanking, CausalError>
where
    A: Clone + Sync,
    O: Clone + Sync,
{
    ranker.rank_kernel(objective, candidates, eval, ctx).map_err(CausalError::from)
}

/// Inspect ranking obligations against a prepared contract. Does not score.
///
/// # Errors
///
/// Unsupported or unprepared contracts, or a width ranking across incomparable
/// estimands without a common decision utility.
pub fn preview_design_rank<A, O>(
    contract: &CausalContract,
    objective: &DesignObjective,
    candidates: &[CandidateDesign],
    eval: &DesignEvaluationContext<'_, A, O>,
    decision_target: Option<SemanticDigest>,
) -> Result<DesignRankPreview, CausalError> {
    require_rankable_contract(contract)?;
    if width_targets_incomparable(objective, contract, decision_target) {
        return Err(crate::unsupported_reason!(
            "route_not_supported",
            detail = antecedent_core::reason_details::design_ranking::INCOMPARABLE_TARGETS,
            "width ranking refuses incomparable estimands; declare a common decision utility"
        ));
    }
    if id_mass_renormalized(objective, contract, eval) {
        return Err(crate::unsupported_reason!(
            "route_not_supported",
            detail = antecedent_core::reason_details::design_ranking::RENORMALIZED_MASS,
            "design ranking must not renormalize unidentified mass onto favorable atoms"
        ));
    }
    Ok(inspect_rank_binding(contract, objective, candidates, eval))
}

/// A design objective, by its variant and the handles it names.
struct ObjectiveIdentity<'a>(&'a DesignObjective);

impl crate::analysis::supplied_identity::Canonical for ObjectiveIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        match self.0 {
            DesignObjective::ReduceGraphEntropy => {
                out.text("reduce_graph_entropy");
            }
            DesignObjective::IncreaseIdentificationProbability { query } => {
                out.text("increase_identification_probability").word(u64::from(query.raw()));
            }
            DesignObjective::ReduceEffectPosteriorWidth { query } => {
                out.text("reduce_effect_posterior_width").word(u64::from(query.raw()));
            }
            DesignObjective::ReduceDecisionRegret { decision } => {
                out.text("reduce_decision_regret").word(u64::from(decision.raw()));
            }
            DesignObjective::DistinguishModels { models } => {
                let raw: Vec<u32> = models.iter().map(|model| model.raw()).collect();
                out.text("distinguish_models").u32s(&raw);
            }
        }
    }
}

/// A candidate design, by its kind, targets, size, cost and stream tag.
struct CandidateIdentity<'a>(&'a CandidateDesign);

impl crate::analysis::supplied_identity::Canonical for CandidateIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        let (kind, ids, rows, cost, tag): (
            &str,
            Vec<u32>,
            u64,
            &antecedent_design::DesignCost,
            u64,
        ) = match self.0 {
            CandidateDesign::Measure(plan) => (
                "measure",
                plan.variables.iter().map(|v| v.raw()).collect(),
                0,
                &plan.cost,
                plan.tag,
            ),
            CandidateDesign::Intervene(plan) => (
                "intervene",
                plan.targets.iter().map(|v| v.raw()).collect(),
                0,
                &plan.cost,
                plan.tag,
            ),
            CandidateDesign::ObserveEnvironment(plan) => (
                "observe_environment",
                vec![plan.environment.raw()],
                plan.additional_rows,
                &plan.cost,
                plan.tag,
            ),
            CandidateDesign::IncreaseSamplingRate(plan) => (
                "increase_sampling_rate",
                Vec::new(),
                plan.additional_samples,
                &plan.cost,
                plan.tag,
            ),
        };
        out.text(kind).u32s(&ids).word(rows).real(cost.amount).word(cost.sample_budget).word(tag);
    }
}

/// The candidates of one ranking, in order.
struct CandidatesIdentity<'a>(&'a [CandidateDesign]);

impl crate::analysis::supplied_identity::Canonical for CandidatesIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        out.word(self.0.len() as u64);
        for candidate in self.0 {
            crate::analysis::supplied_identity::Canonical::encode(
                &CandidateIdentity(candidate),
                out,
            );
        }
    }
}

/// The identity of one contract-bound ranking.
fn contract_ranking_question(
    identities: &antecedent_core::ContractIdentities,
    objective: &DesignObjective,
    active: &[CandidateDesign],
    decision_target: Option<SemanticDigest>,
) -> [u8; 32] {
    use crate::analysis::supplied_identity::Declaration;
    let mut declaration = Declaration::new("antecedent.design.contract_bound_ranking.v2");
    declaration
        .field("target", &identities.target)
        .field("identification", &identities.identification)
        .field("identification_product", &identities.identification_product)
        .field("program", &identities.program)
        .field("inference_binding", &identities.inference_binding)
        .field("observation", &identities.observation)
        .field("data_snapshot", &identities.data_snapshot)
        .field("objective", &ObjectiveIdentity(objective))
        .field("candidates", &CandidatesIdentity(active))
        .field("decision_target", &decision_target);
    declaration.finish()
}

/// The identity of one repair-bound ranking.
fn repair_ranking_question(
    objective: &DesignObjective,
    active: &[CandidateDesign],
    decision_target: Option<SemanticDigest>,
) -> [u8; 32] {
    use crate::analysis::supplied_identity::Declaration;
    let mut declaration = Declaration::new("antecedent.design.repair_bound_ranking.v2");
    declaration
        .field("objective", &ObjectiveIdentity(objective))
        .field("candidates", &CandidatesIdentity(active))
        .field("decision_target", &decision_target);
    declaration.finish()
}

/// What the measurement records say about the products of the contract-bound design ranking
/// unit, the unit [`rank_designs_bound`] publishes under.
#[doc(hidden)]
#[must_use = "the measurement is assembled on each call"]
pub fn rank_designs_bound_measurement() -> crate::support::Measurement {
    crate::support::capability_measurement(
        crate::support::units_generated::PLANNING_CONTRACT_BOUND_DESIGN_RANKING,
    )
}

/// Rank through a prepared contract after inspecting obligations.
///
/// # Errors
///
/// Unsupported/unprepared contracts, incomparable width targets, or ranker failure.
pub fn rank_designs_bound<A, O>(
    contract: &CausalContract,
    ranker: &DesignRanker,
    objective: &DesignObjective,
    candidates: &[CandidateDesign],
    eval: &DesignEvaluationContext<'_, A, O>,
    ctx: &ExecutionContext,
    decision_target: Option<SemanticDigest>,
) -> Result<ScoredDesignRanking, CausalError>
where
    A: Clone + Sync,
    O: Clone + Sync,
{
    let preview = preview_design_rank(contract, objective, candidates, eval, decision_target)?;
    if preview.unresolved {
        return Ok(incomplete_ranking(&preview.violations));
    }
    let (active, index_map) = active_candidates(candidates, &preview.violations);
    if active.is_empty() {
        return Ok(incomplete_ranking(&preview.violations));
    }
    let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
        ctx,
        crate::planner::lowered::ProgramCell::ContractBoundDesignRanking,
        "rank_designs_bound",
        contract_ranking_question(&contract.identities, objective, &active, decision_target),
    )?;
    let ranking = rank_designs(ranker, objective, &active, eval, &scoped)?;
    let result = remap_ranking(ranking, &index_map, &preview.violations);
    if !result.ranked.is_empty() {
        publication.returned();
    }
    Ok(result)
}

fn require_rankable_contract(contract: &CausalContract) -> Result<(), CausalError> {
    let unsupported =
        || CausalError::Unsupported { message: crate::error::RANK_DESIGNS_REQUIRES_SUPPORT };
    match contract.support_status {
        Some(CellStatus::Supported) => {}
        Some(CellStatus::NotSupported) => {
            antecedent_core::support_gate::require_supported_unscoped(
                "contract-bound design ranking prerequisite",
                &["current support for the prepared identification contract"],
            )
            .map_err(|_| unsupported())?;
        }
        _ => return Err(unsupported()),
    }
    if contract.identities.identification_product.is_none() {
        return Err(CausalError::Unsupported {
            message: crate::error::RANK_DESIGNS_REQUIRES_PRODUCT,
        });
    }
    Ok(())
}

fn width_targets_incomparable(
    objective: &DesignObjective,
    contract: &CausalContract,
    decision_target: Option<SemanticDigest>,
) -> bool {
    matches!(objective.channel(), ObjectiveChannel::EffectWidth { .. })
        && decision_target.is_some_and(|target| target != contract.identities.target)
}

/// Unidentified share of the ensemble: graph weights need not be normalized, a mass is a share.
fn normalized_unidentified_mass(graphs: &antecedent_prob::WeightedGraphSamples) -> f64 {
    graphs.unidentified_mass() / graphs.total_weight()
}

fn id_mass_renormalized<A, O>(
    objective: &DesignObjective,
    contract: &CausalContract,
    eval: &DesignEvaluationContext<'_, A, O>,
) -> bool {
    if !matches!(objective.channel(), ObjectiveChannel::Identification { .. }) {
        return false;
    }
    let Some(slot) = contract.reasoning.identification.as_ref() else {
        return false;
    };
    slot.unidentified_mass > 0.0
        && normalized_unidentified_mass(eval.graphs) + 1e-12 < slot.unidentified_mass
}

fn inspect_rank_binding<A, O>(
    contract: &CausalContract,
    objective: &DesignObjective,
    candidates: &[CandidateDesign],
    eval: &DesignEvaluationContext<'_, A, O>,
) -> DesignRankPreview {
    let mut obligations = vec![
        rank_obligation(
            "design.posterior_or_envelope",
            "declared_structural_distribution",
            "ranking requires a declared posterior or envelope; it is not implied by a point estimate",
        ),
        rank_obligation(
            "design.hypothetical_data_model",
            "predictive_or_gram_model",
            "a posterior interval is not a predictive model of what an experiment will teach",
        ),
        rank_obligation(
            "design.candidate_mapping",
            "candidate_to_design_map",
            "each candidate must map onto a supported add-units, extend-series, pulse-window, or measure-covariate contract",
        ),
        rank_obligation(
            "design.cost_constraints",
            "declared_costs",
            "costs and hard constraints are declared on the existing ranker, not invented here",
        ),
        rank_obligation(
            "design.update_rule",
            objective.implemented_functional(),
            "the scored functional is the ranker's implemented update, not the historical public name",
        ),
    ];
    let mut violations = Vec::new();
    let mut unresolved = false;
    match objective.channel() {
        ObjectiveChannel::EffectWidth { .. } => {
            if eval.effect_width.is_none() {
                unresolved = true;
                obligations.push(rank_obligation(
                    "design.effect_width_model",
                    "effect_width",
                    "width ranking is unresolved without a declared Gram / hypothetical-data model",
                ));
                push_all_unresolved(
                    candidates,
                    &mut violations,
                    "unresolved_utility",
                    "missing_effect_width_model",
                );
            } else {
                collect_width_violations(candidates, eval.effect_width, &mut violations);
            }
        }
        ObjectiveChannel::Identification { query } => {
            if eval.graphs.n_samples == 0 {
                unresolved = true;
                push_all_unresolved(
                    candidates,
                    &mut violations,
                    "unresolved_utility",
                    "missing_structural_distribution",
                );
            } else {
                collect_id_violations(candidates, eval, query, &mut violations);
            }
        }
        ObjectiveChannel::GraphEntropy => {
            if eval.graphs.n_samples == 0 {
                unresolved = true;
                push_all_unresolved(
                    candidates,
                    &mut violations,
                    "unresolved_utility",
                    "missing_structural_distribution",
                );
            }
        }
        ObjectiveChannel::ModelDistinction { .. } if eval.model_loglik.is_none() => {
            unresolved = true;
            push_all_unresolved(
                candidates,
                &mut violations,
                "unresolved_utility",
                "missing_model_loglik",
            );
        }
        ObjectiveChannel::Decision { .. } => {
            let signal = eval.decisions.map(|registry| registry.signal.as_ref());
            unresolved = collect_decision_violations(candidates, signal, &mut violations);
        }
        ObjectiveChannel::ModelDistinction { .. } => {}
    }
    DesignRankPreview {
        obligations: obligations.into(),
        unidentified_mass: (eval.graphs.n_samples > 0)
            .then(|| normalized_unidentified_mass(eval.graphs)),
        target: contract.identities.target,
        violations: violations.into(),
        unresolved,
    }
}

fn rank_obligation(
    id: &'static str,
    check: &'static str,
    message: &'static str,
) -> ObligationRecord {
    ObligationRecord::new(
        id,
        ObligationScope::Program,
        AssumptionSource::UserDeclared,
        ObligationKind::CheckNotRun,
        AssumptionStatus::Declared,
        message,
    )
    .with_required_check(check)
}

fn collect_width_violations(
    candidates: &[CandidateDesign],
    effect_width: Option<&EffectWidthContext>,
    violations: &mut Vec<ConstraintViolation>,
) {
    for (index, candidate) in candidates.iter().enumerate() {
        let detail = match candidate {
            CandidateDesign::IncreaseSamplingRate(_) => None,
            CandidateDesign::ObserveEnvironment(_)
                if effect_width.and_then(|ctx| ctx.environment_grams.as_ref()).is_some() =>
            {
                None
            }
            CandidateDesign::Measure(_)
                if effect_width.and_then(|ctx| ctx.measure_columns.as_ref()).is_some() =>
            {
                None
            }
            CandidateDesign::Intervene(_)
                if effect_width.and_then(|ctx| ctx.intervention_design.as_ref()).is_some() =>
            {
                None
            }
            CandidateDesign::Measure(_) => {
                Some("measure_covariate requires a declared Gram update")
            }
            CandidateDesign::ObserveEnvironment(_) => {
                Some("extend-series width requires environment grams")
            }
            CandidateDesign::Intervene(_) => {
                Some("pulse-window / intervention width requires a declared intervention design")
            }
        };
        if let Some(detail) = detail {
            violations.push(violation(index, "unsupported_candidate", detail));
        }
    }
}

fn collect_id_violations<A, O>(
    candidates: &[CandidateDesign],
    eval: &DesignEvaluationContext<'_, A, O>,
    query: antecedent_core::QueryId,
    violations: &mut Vec<ConstraintViolation>,
) {
    let unlock = eval
        .query_id_unlock
        .and_then(|map| map.iter().find(|(id, _)| *id == query).map(|(_, vars)| vars.as_ref()))
        .unwrap_or(&[]);
    let env_unlock = eval
        .env_id_unlock
        .and_then(|map| map.iter().find(|(id, _)| *id == query).map(|(_, vars)| vars.as_ref()))
        .unwrap_or(&[]);
    let intervene = eval
        .identified_under_intervention
        .is_some_and(|flags| flags.len() == eval.graphs.n_samples);
    for (index, candidate) in candidates.iter().enumerate() {
        let detail = match candidate {
            CandidateDesign::IncreaseSamplingRate(_) => {
                Some("more observational units do not solve structural non-identification")
            }
            CandidateDesign::Measure(_) if unlock.is_empty() => {
                Some("measure_covariate requires a supported identification update")
            }
            CandidateDesign::Intervene(_) if unlock.is_empty() && !intervene => {
                Some("pulse-window / intervention requires a supported identification update")
            }
            CandidateDesign::ObserveEnvironment(_) if env_unlock.is_empty() => {
                Some("extend-series identification requires a declared environment unlock")
            }
            _ => None,
        };
        if let Some(detail) = detail {
            violations.push(violation(index, "unsupported_candidate", detail));
        }
    }
}

/// Without a decision registry the ranking is unresolved (returns `true`). With one,
/// a candidate the signal assigns no sample size has no data model for the
/// value-of-information update and is unsupported; the ranker would not score it.
fn collect_decision_violations<O>(
    candidates: &[CandidateDesign],
    signal: Option<&dyn DecisionSignal<O>>,
    violations: &mut Vec<ConstraintViolation>,
) -> bool {
    let Some(signal) = signal else {
        push_all_unresolved(
            candidates,
            violations,
            "unresolved_utility",
            "missing_decision_registry",
        );
        return true;
    };
    for (index, candidate) in candidates.iter().enumerate() {
        if signal.sample_size(candidate).is_none() {
            violations.push(violation(
                index,
                "unsupported_candidate",
                "decision signal declares no sample size for this candidate",
            ));
        }
    }
    false
}

fn push_all_unresolved(
    candidates: &[CandidateDesign],
    violations: &mut Vec<ConstraintViolation>,
    constraint: &'static str,
    detail: &'static str,
) {
    for index in 0..candidates.len() {
        violations.push(violation(index, constraint, detail));
    }
}

fn violation(index: usize, constraint: &'static str, detail: &'static str) -> ConstraintViolation {
    ConstraintViolation {
        candidate_index: index,
        constraint: Arc::from(constraint),
        detail: Arc::from(detail),
    }
}

fn incomplete_ranking(violations: &[ConstraintViolation]) -> ScoredDesignRanking {
    ScoredDesignRanking {
        ranked: Arc::from([]),
        violations: Arc::from(violations.to_vec()),
        budget: MonteCarloBudget::default(),
        early_stopped: false,
    }
}

fn active_candidates(
    candidates: &[CandidateDesign],
    violations: &[ConstraintViolation],
) -> (Vec<CandidateDesign>, Vec<usize>) {
    let mut active = Vec::new();
    let mut index_map = Vec::new();
    for (index, candidate) in candidates.iter().enumerate() {
        if violations.iter().any(|item| item.candidate_index == index) {
            continue;
        }
        index_map.push(index);
        active.push(candidate.clone());
    }
    (active, index_map)
}

/// Rewrite each ranked candidate's index through `map`, in place when the slice is not shared.
fn remap_ranked(ranked: &mut Arc<[RankedCandidate]>, map: impl Fn(usize) -> usize) {
    let remap = |item: &mut RankedCandidate| item.candidate_index = map(item.candidate_index);
    if let Some(items) = Arc::get_mut(ranked) {
        items.iter_mut().for_each(remap);
    } else {
        let mut items = ranked.to_vec();
        items.iter_mut().for_each(remap);
        *ranked = items.into();
    }
}

/// `leading` followed by `trailing` with each trailing violation's candidate index mapped.
fn remap_violations(
    leading: Vec<ConstraintViolation>,
    trailing: &[ConstraintViolation],
    map: impl Fn(usize) -> usize,
) -> Arc<[ConstraintViolation]> {
    let mut violations = leading;
    violations.reserve(trailing.len());
    violations.extend(trailing.iter().cloned().map(|mut item| {
        item.candidate_index = map(item.candidate_index);
        item
    }));
    violations.into()
}

fn remap_ranking(
    mut ranking: ScoredDesignRanking,
    index_map: &[usize],
    preview_violations: &[ConstraintViolation],
) -> ScoredDesignRanking {
    remap_ranked(&mut ranking.ranked, |index| index_map[index]);
    let violations = remap_violations(preview_violations.to_vec(), &ranking.violations, |index| {
        index_map[index]
    });
    ScoredDesignRanking {
        ranked: ranking.ranked,
        violations,
        budget: ranking.budget,
        early_stopped: ranking.early_stopped,
    }
}

/// Candidate studies ranked with unlocks derived from a repair search.
#[derive(Clone, Debug)]
pub struct StudyDesignRanking {
    /// The ranking of the verified studies. Candidate indices are positions in the
    /// declared `studies` slice.
    pub ranking: ScoredDesignRanking,
    /// Indices of the studies the repair search verified sufficient on their own.
    pub verified: Vec<usize>,
    /// Every other declared study, with what the search found.
    pub unverified: Vec<UnverifiedStudy>,
    /// The variables the verified studies measure (outside the base law) or set:
    /// the unlock list the ranking used for the query.
    pub unlock: Vec<VariableId>,
}

impl StudyDesignRanking {
    /// What the measurement records say about the products of the repair-bound ranking unit.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::capability_measurement(
            crate::support::units_generated::PLANNING_REPAIR_BOUND_DESIGN_RANKING,
        )
    }
}

/// Rank declared studies by identification gain, deriving the unlock lists from a
/// finished repair search instead of a manual list.
///
/// Only a study that `report` classifies verified sufficient on its own unlocks
/// identification: its measured variables outside `base_law` and its set
/// variables become the unlock list for `query`, and its
/// [`DurableStudyCandidate::design_action`] is what the ranker scores. Every other
/// study is reported in [`StudyDesignRanking::unverified`] and as an
/// `unsupported_candidate` violation, so a study that merely names a variable (or only
/// adds rows) is never credited. Any unlock entries already in `eval` are kept.
///
/// For studies that set variables, supply `eval.identified_under_intervention` from
/// [`identified_under_intervention`] on the graph posterior: one flag vector applies
/// to every intervention candidate, so rank experiments on different target sets
/// separately.
///
/// # Errors
///
/// As [`rank_designs_bound`].
#[allow(clippy::too_many_arguments, reason = "the bound ranking plus the repair evidence")]
pub fn rank_studies_bound<A, O>(
    contract: &CausalContract,
    ranker: &DesignRanker,
    objective: &DesignObjective,
    studies: &[DurableStudyCandidate],
    report: &RepairReport,
    base_law: &[VariableId],
    query: QueryId,
    eval: &DesignEvaluationContext<'_, A, O>,
    ctx: &ExecutionContext,
    decision_target: Option<SemanticDigest>,
) -> Result<StudyDesignRanking, CausalError>
where
    A: Clone + Sync,
    O: Clone + Sync,
{
    let unlocks = verified_unlocks(report, studies, base_law);
    let not_verified = unlocks
        .unverified
        .iter()
        .map(|study| {
            violation(
                study.index,
                "unsupported_candidate",
                "the repair search did not verify this study sufficient on its own",
            )
        })
        .collect::<Vec<_>>();
    let designs = unlocks.designs(studies);
    let (indices, candidates): (Vec<usize>, Vec<CandidateDesign>) = designs.into_iter().unzip();
    if candidates.is_empty() {
        return Ok(StudyDesignRanking {
            ranking: incomplete_ranking(&not_verified),
            verified: Vec::new(),
            unverified: unlocks.unverified,
            unlock: unlocks.variables,
        });
    }
    let mut merged: Vec<(QueryId, Arc<[VariableId]>)> =
        eval.query_id_unlock.map(<[_]>::to_vec).unwrap_or_default();
    if let Some((_, derived)) = unlocks.unlock_entry(query) {
        match merged.iter_mut().find(|(id, _)| *id == query) {
            Some((_, existing)) => {
                let mut union: Vec<VariableId> = existing.to_vec();
                union.extend(derived.iter().copied().filter(|v| !existing.contains(v)));
                *existing = Arc::from(union);
            }
            None => merged.push((query, derived)),
        }
    }
    let derived_eval = DesignEvaluationContext {
        graphs: eval.graphs,
        effect_width: eval.effect_width,
        model_loglik: eval.model_loglik,
        decisions: eval.decisions,
        query_id_unlock: Some(&merged),
        env_id_unlock: eval.env_id_unlock,
        identified_under_intervention: eval.identified_under_intervention,
        graph_features: eval.graph_features,
    };
    let preview =
        preview_design_rank(contract, objective, &candidates, &derived_eval, decision_target)?;
    let finish = |mut ranking: ScoredDesignRanking| {
        // Candidate indices are positions among the verified designs; report
        // them as positions in the declared slice, violations included.
        let to_declared = |index: usize| indices[index];
        remap_ranked(&mut ranking.ranked, to_declared);
        ranking.violations = remap_violations(not_verified, &ranking.violations, to_declared);
        StudyDesignRanking {
            ranking,
            verified: indices,
            unverified: unlocks.unverified,
            unlock: unlocks.variables,
        }
    };
    if preview.unresolved {
        return Ok(finish(incomplete_ranking(&preview.violations)));
    }
    let (active, index_map) = active_candidates(&candidates, &preview.violations);
    if active.is_empty() {
        return Ok(finish(incomplete_ranking(&preview.violations)));
    }
    let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
        ctx,
        crate::planner::lowered::ProgramCell::RepairBoundDesignRanking,
        "rank_studies_bound",
        repair_ranking_question(objective, &active, decision_target),
    )?;
    let scored = rank_designs(ranker, objective, &active, &derived_eval, &scoped)?;
    let result = finish(remap_ranking(scored, &index_map, &preview.violations));
    if !result.ranking.ranked.is_empty() {
        publication.returned();
    }
    Ok(result)
}

// --- Further items the language bindings use, re-exported from their defining crates ---

/// Identification flags of a graph posterior, derived rather than declared.
pub use antecedent_design::StructureIdentificationError;
/// Candidate transport-evidence additions and their portable design records.
pub use antecedent_design::TransportEvidenceCandidate;
/// The theorem routes of a failed identification, as repair families.
pub use antecedent_design::{FailureRoutes, failure_routes};
/// Failure snapshots and evidence-arrival checks for bounded z-transport.
pub use antecedent_design::{
    ZTransportCandidateOutcome, ZTransportFailureSnapshot, ZTransportFailureSnapshotWire,
    ZTransportPlanSpec, ZTransportPlanningError, ZTransportProposal, ZTransportProposalWire,
};

/// Capture an explicit failed outcome from the currently supported identifier
/// under the caller's identification limits and execution context.
///
/// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
/// names. This forwards to [`antecedent_design::snapshot_z_transport_failure`].
///
/// # Errors
/// The query binds to available evidence (there is no failure to snapshot), an
/// invalid catalog, or an identification error that is not a classified
/// refusal (an unsupported input or exhausted budget is a snapshot status, not
/// an error).
#[deprecated(
    since = "3.1.0",
    note = "use the compiled ZTransportEvidencePlanning route, which calls this kernel function with the same inputs"
)]
pub fn snapshot_z_transport_failure(
    diagram: &antecedent_graph::selection::SelectionDiagram,
    query: &antecedent_identify::ZTransportQuery,
    catalog: &antecedent_core::EvidenceCatalog,
    limits: antecedent_identify::sid::SidLimits,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<antecedent_design::ZTransportFailureSnapshot, antecedent_design::ZTransportPlanningError>
{
    antecedent_design::snapshot_z_transport_failure(diagram, query, catalog, limits, ctx)
}

/// Identification repair: the items of `antecedent_design::repair`.
/// The run entry is a deprecated wrapper of the kernel function.
pub mod repair {
    #[allow(deprecated)]
    pub use antecedent_design::repair::{
        BackdoorRepairFamily, FailedContract, FamilyVerdict, REPAIR_DEFAULT_DEPTH,
        REPAIR_MAX_MEMORY_BYTES, REPAIR_MAX_OPERATIONS, RepairCancelled, RepairClassification,
        RepairDerivation, RepairError, RepairFamily, RepairLimits, RepairObjective, RepairOutcome,
        RepairReceipt, RepairReport, TransportRepairFamily,
    };

    /// Apply hypothetical study evidence to a failed contract and report which
    /// candidates and bounded subsets repair it, under one declared budget.
    ///
    /// Candidates are validated first (an invalid or infeasible candidate is an
    /// `invalid` outcome and never searched); the rest are searched in semantic-id
    /// order, by subset size, so the result does not depend on declaration order.
    /// A subset is `verified_sufficient` only when the family's theorem checker
    /// identifies the hypothetical evidence and its derivation re-verifies, and no
    /// unresolved assumption obligation (never satisfiable by a study) remains.
    ///
    /// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
    /// names. This forwards to [`antecedent_design::repair`](fn@antecedent_design::repair).
    ///
    /// # Errors
    /// `identification_repair.cost_units_mismatch` when cost ranking
    /// compares different unit labels, and `identification_repair.budget` when the
    /// budget is stopped before the search is entered. A stop during the search is
    /// a report, never an error.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled IdentificationRepair route, which calls this kernel function with the same inputs"
    )]
    pub fn repair(
        family: &dyn antecedent_design::RepairFamily,
        candidates: &[antecedent_design::DurableStudyCandidate],
        objective: antecedent_design::RepairObjective,
        limits: antecedent_design::RepairLimits,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<antecedent_design::RepairReport, antecedent_design::RepairError> {
        antecedent_design::repair(family, candidates, objective, limits, ctx)
    }
}

#[allow(deprecated, reason = "re-exports the deprecated wrapper at its earlier path")]
pub use repair::repair;

/// Evaluate up to `spec.max_evaluated` candidates against the frozen failure
/// and rank only checked proposals. The receipt names every candidate that was
/// and was not evaluated.
///
/// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
/// names. This forwards to [`antecedent_design::plan_z_transport_evidence`].
///
/// # Errors
/// A zero evaluation budget, or cancellation before the plan completes.
#[deprecated(
    since = "3.1.0",
    note = "use the compiled ZTransportEvidencePlanning route, which calls this kernel function with the same inputs"
)]
pub fn plan_z_transport_evidence(
    snapshot: &std::sync::Arc<antecedent_design::ZTransportFailureSnapshot>,
    spec: &antecedent_design::ZTransportPlanSpec,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<antecedent_design::ZTransportPlanResult, antecedent_design::ZTransportPlanningError> {
    antecedent_design::plan_z_transport_evidence(snapshot, spec, ctx)
}

/// The composition boundary: what a decision input carries and what may be combined with what.
pub mod composition_boundary {
    pub use antecedent_design::composition_boundary::{
        ActionDisposition, ActionStatus, AtomCombination, AtomPlan, BoundaryError,
        CalibrationStatus, CompositionOperation, CompositionReceipt, CoordinateIssue,
        DecisionInput, DependenceRoute, EvidenceRelation, InputProvenance, InputSource,
        NativeExecutionRecord, PairRelation, ProviderKind, ReceiptRef, RouteKind, ScalarClaim,
        SupportPolicy, SupportedDecision, SupportedVerdict, TrustEvidence, TrustRequirement,
        UnsupportedActionPolicy, check_atom_combination, check_composition, check_paired_draws,
    };

    /// Evaluate `contract` over `inputs`, deciding support per action.
    ///
    /// Each action is assigned to the first input whose support map covers every
    /// coordinate it reads at or above the policy's weakest status and whose
    /// representation can answer it (a mean or scalar answers only an affine utility
    /// of non-outcome inputs). The actions assigned to one input are evaluated
    /// together by the existing evaluator (`evaluate_contract` or
    /// `evaluate_contract_on_means`), with hard constraints narrowed to those
    /// actions. Actions no input can answer are reported with a reason and left out
    /// of the comparison under `UnsupportedActionPolicy::CompareSupported`. When
    /// actions come from several inputs, values are compared by the criterion,
    /// regret and perfect-information values are withheld, and a criterion that
    /// needs state-by-state alignment refuses.
    ///
    /// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
    /// names. This forwards to [`antecedent_design::composition_boundary::evaluate_with_support`].
    ///
    /// # Errors
    /// An invalid contract or input set; any unevaluated action under
    /// `RequireAllActions`; a state-aligned criterion across several sources; and
    /// any refusal of the underlying evaluator (a mean source with a hard
    /// constraint, a non-joint draw alignment, a non-outcome meaning).
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled SupportedInputDecision route, which calls this kernel function with the same inputs"
    )]
    pub fn evaluate_with_support(
        contract: &antecedent_design::DecisionContract,
        inputs: &[antecedent_design::composition_boundary::DecisionInput],
        policy: &antecedent_design::composition_boundary::SupportPolicy,
    ) -> Result<
        antecedent_design::composition_boundary::SupportedDecision,
        antecedent_design::composition_boundary::BoundaryError,
    > {
        antecedent_design::composition_boundary::evaluate_with_support(contract, inputs, policy)
    }

    /// Compute `functional` of one action's utility from one input.
    ///
    /// A joint law answers through `evaluate_functional`. A mean or scalar answers
    /// only the expectation of an affine utility over non-outcome inputs; a
    /// probability, quantile, variance, tail expectation, nonlinear utility or
    /// outcome-law input is refused, never approximated from a mean.
    ///
    /// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
    /// names. This forwards to [`antecedent_design::composition_boundary::evaluate_functional_on_input`].
    ///
    /// # Errors
    /// An unknown action, a coordinate below `weakest`, a functional a mean cannot
    /// answer, and any refusal of the joint-law evaluator.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled SupportedInputDecision route, which calls this kernel function with the same inputs"
    )]
    pub fn evaluate_functional_on_input(
        contract: &antecedent_design::DecisionContract,
        action_id: &str,
        functional: antecedent_design::DecisionFunctional,
        input: &antecedent_design::composition_boundary::DecisionInput,
        weakest: antecedent_core::response::SupportStatus,
    ) -> Result<
        antecedent_design::decision_eval::FunctionalValue,
        antecedent_design::composition_boundary::BoundaryError,
    > {
        antecedent_design::composition_boundary::evaluate_functional_on_input(
            contract, action_id, functional, input, weakest,
        )
    }
}
/// Adapters from claim types to decision inputs under a declared policy.
pub mod decision_adapters {
    pub use antecedent_design::decision_adapters::{
        AdaptedClaims, AdaptedDecision, ClaimProbability, IdentifiedSetDecision, IdentifiedUtility,
        IdentifiedVerdict, SuppliedClaim,
    };

    /// Interval of an action's utility given an identified set for each input.
    ///
    /// This is an outer enclosure by interval arithmetic: it contains every value
    /// the utility can take, and is sharp when each input appears once in the
    /// expression. An input that appears twice may widen it.
    ///
    /// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
    /// names. This forwards to [`antecedent_design::decision_adapters::utility_interval`].
    ///
    /// # Errors
    /// An unknown action, a count of intervals different from the action's inputs,
    /// an invalid contract, or an interval that is not finite.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled IdentifiedSetDecision route, which calls this kernel function with the same inputs"
    )]
    pub fn utility_interval(
        contract: &antecedent_design::DecisionContract,
        action_id: &str,
        inputs: &[antecedent_core::response::IdentifiedSet<f64>],
    ) -> Result<
        antecedent_core::response::IdentifiedSet<f64>,
        antecedent_design::decision_adapters::AdapterError,
    > {
        antecedent_design::decision_adapters::utility_interval(contract, action_id, inputs)
    }

    /// Decide over per-action identified sets of utility.
    ///
    /// Intervals are read in the contract's units. `PosteriorExpectedLoss` and
    /// `MinimaxOverIdentifiedSet` read them as losses. Under
    /// `RequireInvariantBestAction` an action is chosen only if its interval beats
    /// every other eligible action's interval entirely (strictly); otherwise the
    /// possibly optimal actions are listed. Under `Maximin`, or for the
    /// `MaximinOverStructures` and `MinimaxOverIdentifiedSet` criteria, the best
    /// worst case wins; the `Regret` criterion under `Maximin` picks the smallest
    /// maximum regret. `ReportOnly` returns the intervals.
    ///
    /// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
    /// names. This forwards to [`antecedent_design::decision_adapters::evaluate_identified_sets`].
    ///
    /// # Errors
    /// An invalid contract, a utility interval for an unknown, repeated or
    /// missing action, a non-finite or inverted interval, `BayesOverStructures`
    /// (an identified set has no probability law) and criteria that need a
    /// distribution (`ThresholdProbability`, `Quantile`, `ExpectedRegret`).
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled IdentifiedSetDecision route, which calls this kernel function with the same inputs"
    )]
    pub fn evaluate_identified_sets(
        contract: &antecedent_design::decision_contract::AdmissibleDecisionContract,
        utilities: &[antecedent_design::decision_adapters::IdentifiedUtility],
    ) -> Result<
        antecedent_design::decision_adapters::IdentifiedSetDecision,
        antecedent_design::decision_adapters::AdapterError,
    > {
        antecedent_design::decision_adapters::evaluate_identified_sets(contract, utilities)
    }

    /// Evaluate adapted claims under the contract and assess their robustness.
    ///
    /// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
    /// names. This forwards to [`antecedent_design::decision_adapters::evaluate_adapted`].
    ///
    /// # Errors
    /// A policy that differs from the one the claims were adapted under, and any
    /// refusal of the structural evaluation or the robustness assessment.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled SuppliedClaimDecision route, which calls this kernel function with the same inputs"
    )]
    pub fn evaluate_adapted(
        contract: &antecedent_design::decision_contract::AdmissibleDecisionContract,
        adapted: &antecedent_design::decision_adapters::AdaptedClaims,
    ) -> Result<
        antecedent_design::decision_adapters::AdaptedDecision,
        antecedent_design::decision_adapters::AdapterError,
    > {
        antecedent_design::decision_adapters::evaluate_adapted(contract, adapted)
    }

    /// Adapt weighted graph-posterior atoms. With genuine probabilities for every
    /// atom the claims are credible; without them they are a structural envelope.
    ///
    /// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
    /// names. This forwards to [`antecedent_design::decision_adapters::adapt_weighted_graph_atoms`].
    ///
    /// # Errors
    /// Empty, repeated or blank identities; probabilities for some atoms only;
    /// completion counts or missing probabilities under `BayesOverStructures`.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled SuppliedClaimDecision route, which calls this kernel function with the same inputs"
    )]
    pub fn adapt_weighted_graph_atoms(
        claims: Vec<antecedent_design::decision_adapters::SuppliedClaim>,
        policy: antecedent_design::StructuralPolicy,
    ) -> Result<
        antecedent_design::decision_adapters::AdaptedClaims,
        antecedent_design::decision_adapters::AdapterError,
    > {
        antecedent_design::decision_adapters::adapt_weighted_graph_atoms(claims, policy)
    }

    /// Adapt one point claim (a single exact law or answer).
    ///
    /// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
    /// names. This forwards to [`antecedent_design::decision_adapters::adapt_point_claim`].
    ///
    /// # Errors
    /// A blank identity, or `BayesOverStructures`, which needs genuine structure
    /// probabilities a single claim does not supply.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled SuppliedClaimDecision route, which calls this kernel function with the same inputs"
    )]
    pub fn adapt_point_claim(
        id: &str,
        evidence: antecedent_design::decision_structural::AtomEvidence,
        support: antecedent_design::decision_robustness::AtomSupport,
        policy: antecedent_design::StructuralPolicy,
    ) -> Result<
        antecedent_design::decision_adapters::AdaptedClaims,
        antecedent_design::decision_adapters::AdapterError,
    > {
        antecedent_design::decision_adapters::adapt_point_claim(id, evidence, support, policy)
    }

    /// Adapt graph-dependent claims: one answer per graph, no probabilities.
    ///
    /// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
    /// names. This forwards to [`antecedent_design::decision_adapters::adapt_graph_dependent_claims`].
    ///
    /// # Errors
    /// Empty, repeated or blank identities; a genuine probability on any graph; and
    /// `BayesOverStructures`, which needs probabilities graph-dependent claims do not
    /// have (completion counts are named in the refusal).
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled SuppliedClaimDecision route, which calls this kernel function with the same inputs"
    )]
    pub fn adapt_graph_dependent_claims(
        claims: Vec<antecedent_design::decision_adapters::SuppliedClaim>,
        policy: antecedent_design::StructuralPolicy,
    ) -> Result<
        antecedent_design::decision_adapters::AdaptedClaims,
        antecedent_design::decision_adapters::AdapterError,
    > {
        antecedent_design::decision_adapters::adapt_graph_dependent_claims(claims, policy)
    }

    /// Adapt a finite set of supplied scenarios. Declared weights are weights the
    /// caller asserts as probabilities; scenarios are always read as a structural
    /// envelope, never as a posterior.
    ///
    /// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
    /// names. This forwards to [`antecedent_design::decision_adapters::adapt_finite_scenarios`].
    ///
    /// # Errors
    /// As `adapt_weighted_graph_atoms`.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled SuppliedClaimDecision route, which calls this kernel function with the same inputs"
    )]
    pub fn adapt_finite_scenarios(
        claims: Vec<antecedent_design::decision_adapters::SuppliedClaim>,
        policy: antecedent_design::StructuralPolicy,
    ) -> Result<
        antecedent_design::decision_adapters::AdaptedClaims,
        antecedent_design::decision_adapters::AdapterError,
    > {
        antecedent_design::decision_adapters::adapt_finite_scenarios(claims, policy)
    }
}
/// Portable decision contract and decision result artifacts.
pub mod decision_artifact {
    pub use antecedent_design::decision_artifact::{
        DecisionContractArtifact, DecisionResultArtifact, MAX_DECISION_ARTIFACT_BYTES,
        contract_from_json, contract_from_json_refusal, contract_from_json_refusal_within,
        contract_from_json_within, contract_to_json, decision_read_limit, mean_result_to_json,
        result_to_json, source_digest,
    };
}
/// Serde wires of decision contract parts: the bytes every decision artifact stores them as
/// and the JSON a host declares them in.
pub mod decision_wire {
    pub use antecedent_design::decision_wire::{
        ConstraintWire, CriterionWire, ExclusionWire, ExprWire, kind_name, kind_named,
        structural_name, structural_named,
    };
}
/// Durable decision contract and the source each functional needs.
pub mod decision_contract {
    pub use antecedent_design::decision_contract::{
        AdmissibleDecisionContract, ProgramObjective, ProgramSearchContract, ProgramSearchSpace,
        SourceRepresentation, SourceRequirement, UtilityExpr,
    };
}
/// Evaluate a `DecisionContract` on an aligned joint distribution artifact.
pub mod decision_eval {
    pub use antecedent_design::decision_eval::{
        ActionOutcome, DecisionEvalError, DecisionResult, MeanEstimate, Verdict,
    };

    /// Evaluate `contract` on a `MeanSource`.
    ///
    /// Exact only for affine utilities, whose expectation is the utility of the
    /// means. `DecisionContract::source_requirement` is the classification of that
    /// demand. The result's criterion label names the source's posterior mean or
    /// frequentist point estimate, so the same numbers do not share a label. No
    /// sampling error is claimed (`standard_error` is `None`), regret and the value
    /// of perfect information are unavailable, and the verdict is indistinguishable
    /// only on exactly equal values.
    ///
    /// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
    /// names. This forwards to [`antecedent_design::decision_eval::evaluate_contract_on_means`].
    ///
    /// # Errors
    /// Refuses an invalid contract, a demand a mean cannot answer, an unknown
    /// coordinate, a coordinate named twice (the first would silently win), an input
    /// whose functional is `outcome` (a mean grid is not an outcome law), and a
    /// non-finite utility.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled ContractLawDecision route, which calls this kernel function with the same inputs"
    )]
    pub fn evaluate_contract_on_means(
        contract: &antecedent_design::DecisionContract,
        source: &antecedent_design::decision_eval::MeanSource,
    ) -> Result<
        antecedent_design::decision_eval::DecisionResult,
        antecedent_design::decision_eval::DecisionEvalError,
    > {
        antecedent_design::decision_eval::evaluate_contract_on_means(contract, source)
    }

    /// Evaluate `contract` on `source`.
    ///
    /// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
    /// names. This forwards to [`antecedent_design::decision_eval::evaluate_contract`].
    ///
    /// # Errors
    /// Refuses an invalid contract, non-joint draws, a missing or masked
    /// coordinate, a source meaning that cannot answer an outcome-law input, and
    /// criteria that need structure inputs.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled ContractLawDecision route, which calls this kernel function with the same inputs"
    )]
    pub fn evaluate_contract(
        contract: &antecedent_design::DecisionContract,
        source: &antecedent_io_core::distribution_artifact::DistributionArtifact,
    ) -> Result<
        antecedent_design::decision_eval::DecisionResult,
        antecedent_design::decision_eval::DecisionEvalError,
    > {
        antecedent_design::decision_eval::evaluate_contract(contract, source)
    }
}
/// Reliability of sampled and adaptively selected decisions.
pub mod decision_reliability {
    pub use antecedent_design::decision_reliability::{
        RankingRequest, ReliabilityError, support_route,
    };

    /// Rank the candidates of a carrier.
    ///
    /// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
    /// names. This forwards to [`antecedent_design::decision_reliability::rank`].
    ///
    /// # Errors
    /// Anything `DecisionDraws::validate` refuses, fewer than two candidates, an unknown
    /// baseline, a `k` outside the candidate count, rank tables (two `u32` ranks per
    /// candidate-draw cell) the context's memory budget does not admit, or cancellation.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled DecisionDrawsRanking route, which calls this kernel function with the same inputs"
    )]
    pub fn rank(
        draws: &antecedent_design::decision_reliability::DecisionDraws,
        request: &antecedent_design::decision_reliability::RankingRequest,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<
        antecedent_design::decision_reliability::RankingReport,
        antecedent_design::decision_reliability::ReliabilityError,
    > {
        antecedent_design::decision_reliability::rank(draws, request, ctx)
    }
}
/// Durable admissible decision contract and robust decision result artifacts.
pub mod decision_robust_artifact {
    pub use antecedent_design::decision_robust_artifact::{
        AdmissibleContractArtifact, ExternalCallbackReceipt, ExternalTrustLimit,
        RobustResultArtifact, admissible_contract_from_json, admissible_contract_from_json_refusal,
        admissible_contract_from_json_refusal_within, admissible_contract_from_json_within,
        admissible_contract_to_json, atom_digests_of,
    };
}
/// Robustness of a decision across structures, support and claims.
pub mod decision_robustness {
    pub use antecedent_design::decision_robustness::{AtomSupport, InputSupport, RobustVerdict};
}
/// Decisions under structural uncertainty.
pub mod decision_structural {
    pub use antecedent_design::decision_structural::{
        AtomStatus, AtomSummary, StructuralDecisionResult, StructuralVerdict,
    };
}
/// Durable design-ranking artifact (`design_ranking_v1`) and its independent consumer.
pub mod design_ranking_artifact {
    pub use antecedent_design::design_ranking_artifact::MAX_DESIGN_RANKING_ARTIFACT_BYTES;
}
/// Per-candidate expected value of sample information with declared integration.
pub mod evsi {
    pub use antecedent_design::evsi::{
        CostToUtilityMap, EvsiCandidate, EvsiError, EvsiRequest, RankingBasis, StudyCostSpec,
    };
}
/// Original finite-law functional replay with complete source rows and scientific identity.
pub mod functional_source {
    pub use antecedent_design::functional_source::LawFunctionalArtifact;
}
/// Checked adapter from `PriorCatalog` posterior sources to a future candidate-signal.
pub mod prior_signal {
    pub use antecedent_design::prior_signal::{
        CandidateSignalPrior, CandidateSignalSource, NativeSignalFamily, PriorSignalRequest,
        PriorSourceInput, SourceToTarget, TransportPolicyDecl,
    };

    /// Adapt compatible prior sources and a future candidate signal into a prior and
    /// provider for preposterior analysis.
    ///
    /// Sources are processed in canonical artifact-id order, so the result does not
    /// depend on the order they were supplied in. Each source's draws are mapped to the
    /// target coordinate, tempered by its prior strength, its location moved toward the
    /// pooled weighted mean (`weight`) by its conflict shrinkage, and resampled by deterministic stratified quantiles
    /// into `resolution` equally weighted draws in proportion to the effective weights.
    ///
    /// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
    /// names. This forwards to [`antecedent_design::prior_signal::adapt_prior_to_signal`].
    ///
    /// # Errors
    ///
    /// A signal that is only a coefficient prior or unlock list, an artifact missing
    /// from or incompatible with the catalog, invalid weights, strength, shrinkage or
    /// maps, missing lineage, a population change without transport policy, observation
    /// reuse between a source and the candidate or between sources, or an invalid
    /// resolution.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled PriorSignalAdaptation route, which calls this kernel function with the same inputs"
    )]
    pub fn adapt_prior_to_signal(
        catalog: &antecedent_io_core::prior_bank::PriorCatalog,
        target: &antecedent_io_core::prior_bank::TargetDesign,
        request: &antecedent_design::prior_signal::PriorSignalRequest,
    ) -> Result<
        antecedent_design::prior_signal::CandidateSignalPrior,
        antecedent_design::prior_signal::PriorSignalError,
    > {
        antecedent_design::prior_signal::adapt_prior_to_signal(catalog, target, request)
    }
}
/// Exhaustive bounded program search over checked response quantities.
pub mod program_search {
    pub use antecedent_design::program_search::{
        FiniteProgramDomain, ProgramControl, ProgramFeasibility, ProgramRestriction,
        ProgramSearchError,
    };
    /// Global bounds derived from expressions, with outward-rounded arithmetic.
    pub mod certified {
        pub use antecedent_design::program_search::certified::{
            CertificateOptions, CertificateStop,
        };
    }
    /// Bounded derivative-free search over actual compiled programs.
    pub mod continuous {
        pub use antecedent_design::program_search::continuous::{
            ContinuousSearchOptions, ContinuousSearchReliability, SelectedProgramReliability,
        };
    }
}
/// Per-proposal receipt linking identification repair and design ranking.
pub mod proposal_receipt {
    use antecedent_core::ExecutionContext;
    use antecedent_design::DurableStudyCandidate;
    use antecedent_design::design_ranking_artifact::DesignRankingArtifactWire;
    pub use antecedent_design::proposal_receipt::{
        Arrival, ArrivalRepresentation, ArrivalRequirement, ArrivalSampleCount, ArrivalVerdict,
        ArrivedEvidence, BaseFailureBinding, ChangedPremise, CostBinding, DecisionReceipt,
        HypotheticalBinding, LineageBinding, ObservedLaw, ProposalBundle, ProposalReceipt,
        ProposalReceiptError, ValuationBinding,
    };
    use antecedent_design::repair_artifact::{RepairFamilyRef, RepairReportArtifact};

    #[allow(
        clippy::needless_pass_by_value,
        reason = "Result::map_err passes the owned refusal to this adapter."
    )]
    fn refused(error: antecedent_core::NotSupported) -> ProposalReceiptError {
        ProposalReceiptError {
            code: error.code(),
            detail: error.detail,
            message: error.to_string(),
        }
    }

    /// The identity of one bundle build: both retained artifacts.
    pub(super) fn build_bundle_question(
        repair: &RepairReportArtifact,
        ranking: &DesignRankingArtifactWire,
    ) -> [u8; 32] {
        use crate::analysis::supplied_identity::{Declaration, Wire};
        let mut declaration =
            Declaration::new("antecedent.design.proposal_receipt.build_bundle.v2");
        declaration.field("repair", &Wire(repair)).field("ranking", &Wire(ranking));
        declaration.finish()
    }

    /// The identity of one bundle verification: the bundle's digests (its own identity covers
    /// every receipt) and both retained artifacts.
    pub(super) fn verify_question(
        bundle: &ProposalBundle,
        repair: &RepairReportArtifact,
        ranking: &DesignRankingArtifactWire,
    ) -> [u8; 32] {
        use crate::analysis::supplied_identity::{Declaration, Wire};
        let mut declaration = Declaration::new("antecedent.design.proposal_receipt.verify.v2");
        declaration
            .field("bundle_repair_digest", &bundle.repair_report_digest)
            .field("bundle_ranking_digest", &bundle.ranking_digest)
            .field("bundle_decision_contract", &bundle.decision_contract_identity)
            .field("bundle_identity", &bundle.identity)
            .field("repair", &Wire(repair))
            .field("ranking", &Wire(ranking));
        declaration.finish()
    }

    /// The identity of one arrival check.
    fn on_arrival_question(
        receipt: &ProposalReceipt,
        family: RepairFamilyRef<'_>,
        candidate: &DurableStudyCandidate,
        arrival: &Arrival,
    ) -> [u8; 32] {
        let (kind, delivered) = match &arrival.evidence {
            antecedent_design::proposal_receipt::ArrivedEvidence::CatalogDelta(_) => {
                ("catalog_delta", arrival.snapshot_id.as_str())
            }
            antecedent_design::proposal_receipt::ArrivedEvidence::ObservedLaw(_) => {
                ("observed_law", arrival.snapshot_id.as_str())
            }
        };
        arrival_declaration(
            &receipt.compute_identity(),
            family.family().family_id(),
            &family.family().contract_id(),
            &candidate.semantic_id(),
            delivered,
            kind,
            arrival.sample_size,
        )
    }

    /// The arrival declaration over its already-extracted coordinates.
    pub(super) fn arrival_declaration(
        receipt: &str,
        family: &str,
        contract: &str,
        candidate: &str,
        snapshot: &str,
        arrival: &str,
        sample_size: u64,
    ) -> [u8; 32] {
        use crate::analysis::supplied_identity::Declaration;
        let mut declaration = Declaration::new("antecedent.design.proposal_receipt.v2");
        declaration
            .field("receipt", receipt)
            .field("family", family)
            .field("contract", contract)
            .field("candidate", candidate)
            .field("snapshot", snapshot)
            .field("arrival", arrival)
            .field("sample_size", &sample_size);
        declaration.finish()
    }

    /// Bind each ranked candidate to the repair artifact's derivation of it: one receipt per
    /// proposal, sorted and sealed. Published as `planning.proposal_receipt_arrival`.
    ///
    /// # Errors
    /// The support refusal of the unit in a release build, and the refusals of
    /// [`ProposalBundle::build`].
    #[deprecated(since = "3.1.0", note = "use build_bundle_in; removed in 4.0")]
    pub fn build_bundle(
        repair: &RepairReportArtifact,
        ranking: &DesignRankingArtifactWire,
    ) -> Result<ProposalBundle, ProposalReceiptError> {
        build_bundle_in(repair, ranking, &crate::analysis::supplied_terminal::ambient_context())
    }

    /// [`build_bundle`] under the execution context `ctx`.
    ///
    /// # Errors
    /// As [`build_bundle`].
    pub fn build_bundle_in(
        repair: &RepairReportArtifact,
        ranking: &DesignRankingArtifactWire,
        ctx: &ExecutionContext,
    ) -> Result<ProposalBundle, ProposalReceiptError> {
        let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
            ctx,
            crate::planner::lowered::ProgramCell::ProposalReceiptArrival,
            "antecedent.proposals.proposal_receipt",
            build_bundle_question(repair, ranking),
        )
        .map_err(refused)?;
        publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
            ProposalBundle::build(repair, ranking)
        }))
    }

    /// Verify a bundle against the repair and ranking artifacts it binds. Published as
    /// `planning.proposal_receipt_arrival`.
    ///
    /// # Errors
    /// The support refusal of the unit in a release build, and the `proposal_receipt.*`
    /// refusal naming the first disagreement.
    #[deprecated(since = "3.1.0", note = "use verify_in; removed in 4.0")]
    pub fn verify(
        bundle: &ProposalBundle,
        repair: &RepairReportArtifact,
        ranking: &DesignRankingArtifactWire,
    ) -> Result<(), ProposalReceiptError> {
        verify_in(bundle, repair, ranking, &crate::analysis::supplied_terminal::ambient_context())
    }

    /// [`verify`] under the execution context `ctx`.
    ///
    /// # Errors
    /// As [`verify`].
    pub fn verify_in(
        bundle: &ProposalBundle,
        repair: &RepairReportArtifact,
        ranking: &DesignRankingArtifactWire,
        ctx: &ExecutionContext,
    ) -> Result<(), ProposalReceiptError> {
        let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
            ctx,
            crate::planner::lowered::ProgramCell::ProposalReceiptArrival,
            "antecedent.proposals.verify_bundle",
            verify_question(bundle, repair, ranking),
        )
        .map_err(refused)?;
        publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
            antecedent_design::proposal_receipt::verify(bundle, repair, ranking)
        }))
    }

    /// Re-identify a proposal's failed contract on evidence that actually arrived; a
    /// hypothetical derivation is never consulted as evidence. Published as
    /// `planning.proposal_receipt_arrival`.
    ///
    /// # Errors
    /// The support refusal of the unit in a release build, and the refusals of the arrival
    /// check.
    pub fn on_arrival(
        receipt: &ProposalReceipt,
        family: RepairFamilyRef<'_>,
        candidate: &DurableStudyCandidate,
        arrival: &Arrival,
        ctx: &ExecutionContext,
    ) -> Result<ArrivalVerdict, ProposalReceiptError> {
        let (scoped, publication) = crate::analysis::supplied_terminal::enter_family_dispatch(
            ctx,
            crate::planner::lowered::ProgramCell::ProposalReceiptArrival,
            "antecedent.proposals.on_arrival",
            on_arrival_question(receipt, family, candidate, arrival),
        )
        .map_err(refused)?;
        publication.finish(antecedent_design::proposal_receipt::on_arrival(
            receipt, family, candidate, arrival, &scoped,
        ))
    }
}
/// Finite source-law to terminal-decision and study-ranking binding.
pub mod rollout_artifact {
    pub use antecedent_design::rollout_artifact::{
        MAX_ROLLOUT_BYTES, RolloutArtifact, RolloutExpectation,
    };
    use antecedent_io_core::error::IoError;

    #[allow(
        clippy::needless_pass_by_value,
        reason = "Result::map_err passes the owned refusal to this adapter."
    )]
    fn refused(error: antecedent_core::NotSupported) -> IoError {
        IoError::Refused { code: error.code(), message: error.to_string() }
    }

    /// The identity of one rollout consumption: the bytes read and the expectation.
    pub(super) fn consume_question<E: serde::Serialize>(bytes: &[u8], expected: &E) -> [u8; 32] {
        use crate::analysis::supplied_identity::{Declaration, Digest, Wire};
        let mut declaration = Declaration::new("antecedent.design.rollout_artifact.consume.v2");
        declaration
            .field("bytes", &Digest(*blake3::hash(bytes).as_bytes()))
            .field("expectation", &Wire(expected));
        declaration.finish()
    }

    /// Read a rollout artifact and verify it against the expectation the consumer retained.
    ///
    /// # Errors
    /// The support refusal of the rollout unit, changed expectations, an unsupported source
    /// law or an inconsistent decision and ranking.
    #[deprecated(since = "3.1.0", note = "use consume_within; removed in 4.0")]
    pub fn consume(
        bytes: &[u8],
        expected: &RolloutExpectation,
    ) -> Result<RolloutArtifact, IoError> {
        consume_ambient(bytes, expected)
    }

    /// [`consume`] under the calling thread's workflow context, or the production default.
    fn consume_ambient(
        bytes: &[u8],
        expected: &RolloutExpectation,
    ) -> Result<RolloutArtifact, IoError> {
        let (scoped, publication) = crate::analysis::supplied_terminal::enter_family_ambient(
            crate::planner::lowered::ProgramCell::RolloutStateConsumption,
            "rollout_artifact::consume",
            consume_question(bytes, expected),
        )
        .map_err(refused)?;
        publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
            antecedent_design::rollout_artifact::consume(bytes, expected)
        }))
    }

    /// [`consume`], admitting only the artifact the consumer retained.
    ///
    /// # Errors
    /// As [`consume`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    #[deprecated(since = "3.1.0", note = "use consume_expecting_within; removed in 4.0")]
    pub fn consume_expecting(
        bytes: &[u8],
        expected: &RolloutExpectation,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<RolloutArtifact, IoError> {
        antecedent_io_core::load_expecting(bytes, retained, |bound| {
            consume_ambient(bound, expected)
        })
    }

    /// [`consume`] admitting the sizes `ctx`'s memory limit allows, for the artifact and the
    /// source law, ranking and evidence embedded in it, instead of the untrusted-input defaults.
    ///
    /// # Errors
    /// As [`consume`].
    pub fn consume_within(
        bytes: &[u8],
        expected: &RolloutExpectation,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<RolloutArtifact, IoError> {
        let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
            ctx,
            crate::planner::lowered::ProgramCell::RolloutStateConsumption,
            "rollout_artifact::consume",
            consume_question(bytes, expected),
        )
        .map_err(refused)?;
        publication
            .finish(antecedent_design::rollout_artifact::consume_within(bytes, expected, &scoped))
    }

    /// [`consume_within`], admitting only the artifact the consumer retained.
    ///
    /// # Errors
    /// As [`consume_within`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn consume_expecting_within(
        bytes: &[u8],
        expected: &RolloutExpectation,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<RolloutArtifact, IoError> {
        antecedent_io_core::load_expecting(bytes, retained, |bound| {
            consume_within(bound, expected, ctx)
        })
    }
}
/// Checked scientific standing carried from a compiled response into a decision.
pub mod scientific_source {
    pub use antecedent_design::scientific_source::{
        ScientificConsumptionScope, ScientificSourcePayload,
    };
}
/// `SequentialEvaluationArtifact` (`sequential_evaluation_v1`).
pub mod sequential_evaluation_artifact {
    pub use antecedent_design::sequential_evaluation_artifact::StepWire;
}
/// Source-backed projections for a portable composed workflow.
pub mod source_projection_artifact {
    pub use antecedent_design::source_projection_artifact::{
        MAX_SOURCE_PROJECTION_BYTES, ProjectionSource, SourceProjection, SourceProjectionArtifact,
    };
}
/// Identification flags of a graph posterior, derived rather than declared.
pub mod structure_identification {
    pub use antecedent_design::structure_identification::GraphIdentFlag;

    /// Whether the complete ID algorithm identifies `P(outcome | do(treatment))` in
    /// `graph`.
    ///
    /// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
    /// names. This forwards to [`antecedent_design::structure_identification::identifies`].
    ///
    /// # Errors
    /// Unknown variables, or a budget stop of the identifier (never read as
    /// non-identification).
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled StructureIdentification route, which calls this kernel function with the same inputs"
    )]
    pub fn identifies(
        graph: &antecedent_graph::admg::Admg,
        treatment: antecedent_core::ids::VariableId,
        outcome: antecedent_core::ids::VariableId,
    ) -> Result<
        antecedent_prob::graph_samples::GraphIdentFlag,
        antecedent_design::StructureIdentificationError,
    > {
        antecedent_design::structure_identification::identifies(graph, treatment, outcome)
    }
}
/// Portable transported decision artifact (`transported_decision_v1`).
pub mod transported_decision_artifact {
    pub use antecedent_design::transported_decision_artifact::{
        ConsumedTransportedDecision, consume_transported_decision_expecting,
        consume_transported_decision_expecting_within, consume_transported_decision_within,
        export_transported_decision,
    };

    /// Deprecated: admits the artifact without an identity its consumer retained.
    ///
    /// [`consume_transported_decision_expecting`] admits only the retained artifact. This form calls
    /// `antecedent_design::transported_decision_artifact::consume_transported_decision` unchanged and is removed in 4.0.
    ///
    /// # Errors
    ///
    /// As `antecedent_design::transported_decision_artifact::consume_transported_decision`.
    #[deprecated(
        since = "3.1.0",
        note = "use consume_transported_decision_expecting with a RetainedArtifactIdentity"
    )]
    pub fn consume_transported_decision(
        bytes: &[u8],
        expected_identity: Option<&str>,
    ) -> Result<ConsumedTransportedDecision, antecedent_io_core::IoError> {
        antecedent_design::transported_decision_artifact::consume_transported_decision(
            bytes,
            expected_identity,
        )
    }
}

#[cfg(test)]
mod question_tests {
    use super::*;
    use antecedent_core::ContractIdentities;
    use antecedent_design::{DesignCost, MeasurementPlan};

    fn digest(byte: u8) -> SemanticDigest {
        SemanticDigest::from_bytes([byte; 32])
    }

    fn identities(program: u8) -> ContractIdentities {
        ContractIdentities::new(
            digest(1),
            digest(2),
            Some(digest(3)),
            Some(digest(program)),
            digest(5),
            digest(6),
            digest(7),
        )
    }

    fn candidate(variable: u32, amount: f64) -> CandidateDesign {
        CandidateDesign::Measure(MeasurementPlan {
            variables: Arc::from(vec![VariableId::from_raw(variable)]),
            cost: DesignCost { amount, sample_budget: 10 },
            tag: 1,
        })
    }

    fn objective(query: u32) -> DesignObjective {
        DesignObjective::IncreaseIdentificationProbability { query: QueryId::from_raw(query) }
    }

    #[test]
    fn the_contract_ranking_question_is_deterministic_and_binds_its_inputs() {
        let base =
            contract_ranking_question(&identities(4), &objective(0), &[candidate(1, 2.0)], None);
        assert_eq!(
            base,
            contract_ranking_question(&identities(4), &objective(0), &[candidate(1, 2.0)], None)
        );
        for changed in [
            contract_ranking_question(&identities(9), &objective(0), &[candidate(1, 2.0)], None),
            contract_ranking_question(&identities(4), &objective(1), &[candidate(1, 2.0)], None),
            contract_ranking_question(&identities(4), &objective(0), &[candidate(2, 2.0)], None),
            contract_ranking_question(&identities(4), &objective(0), &[candidate(1, 3.0)], None),
            contract_ranking_question(&identities(4), &objective(0), &[], None),
            contract_ranking_question(
                &identities(4),
                &objective(0),
                &[candidate(1, 2.0)],
                Some(digest(8)),
            ),
        ] {
            assert_ne!(base, changed);
        }
    }

    #[test]
    fn ranking_questions_bind_declared_model_order_and_candidate_roles() {
        use antecedent_core::{EnvironmentId, ModelId};
        use antecedent_design::{EnvironmentPlan, ExperimentPlan, SamplingPlan};
        let cost = DesignCost { amount: 2.0, sample_budget: 4 };
        let tag = 5;
        let [x, y] = [0, 1].map(VariableId::from_raw);
        let mut candidates = Vec::new();
        for variables in [[x, y], [y, x]] {
            candidates.push(CandidateDesign::Measure(MeasurementPlan {
                variables: variables.into(),
                cost,
                tag,
            }));
            candidates.push(CandidateDesign::Intervene(ExperimentPlan {
                targets: variables.into(),
                cost,
                tag,
            }));
        }
        for environment in [0, 1].map(EnvironmentId::from_raw) {
            for additional_rows in [4, 5] {
                candidates.push(CandidateDesign::ObserveEnvironment(EnvironmentPlan {
                    environment,
                    additional_rows,
                    cost,
                    tag,
                }));
            }
        }
        for (additional_samples, sample_budget, tag) in [(4, 4, 5), (5, 4, 5), (4, 5, 5), (4, 4, 6)]
        {
            candidates.push(CandidateDesign::IncreaseSamplingRate(SamplingPlan {
                additional_samples,
                cost: DesignCost { sample_budget, ..cost },
                tag,
            }));
        }
        let mut cases = Vec::new();
        for models in [[0, 1], [1, 0], [0, 2]] {
            let objective =
                DesignObjective::DistinguishModels { models: models.map(ModelId::from_raw).into() };
            for (slot, candidate) in candidates.iter().enumerate() {
                let active = std::slice::from_ref(candidate);
                cases.push((
                    (models, slot),
                    contract_ranking_question(&identities(4), &objective, active, None),
                    repair_ranking_question(&objective, active, None),
                ));
            }
        }
        for (key, left, right) in &cases {
            for (other, a, b) in &cases {
                assert_eq!(key == other, left == a, "contract_ranking_roles");
                assert_eq!(key == other, right == b, "repair_ranking_roles");
            }
        }
    }

    #[test]
    fn fa7_ranking_candidate_pairing() {
        let cases: Vec<_> = (0_u8..16).collect();
        crate::identity_laws::injective(
            &cases,
            |x| *x,
            |&bits| {
                let items = [0, 2].map(|i| {
                    candidate(u32::from((bits >> i) & 1), 1.0 + f64::from((bits >> (i + 1)) & 1))
                });
                Some(repair_ranking_question(&objective(0), &items, None))
            },
        );
    }

    #[test]
    fn the_repair_ranking_question_is_deterministic_and_binds_its_inputs() {
        let base = repair_ranking_question(&objective(0), &[candidate(1, 2.0)], None);
        assert_eq!(base, repair_ranking_question(&objective(0), &[candidate(1, 2.0)], None));
        assert_ne!(base, repair_ranking_question(&objective(1), &[candidate(1, 2.0)], None));
        assert_ne!(base, repair_ranking_question(&objective(0), &[candidate(1, 2.5)], None));
        assert_ne!(
            base,
            repair_ranking_question(&objective(0), &[candidate(1, 2.0)], Some(digest(1)))
        );
        assert_ne!(
            base,
            contract_ranking_question(&identities(4), &objective(0), &[candidate(1, 2.0)], None)
        );
    }

    #[test]
    fn the_arrival_question_is_deterministic_and_binds_every_coordinate() {
        let base =
            proposal_receipt::arrival_declaration("r", "f", "c", "k", "s", "observed_law", 100);
        assert_eq!(
            base,
            proposal_receipt::arrival_declaration("r", "f", "c", "k", "s", "observed_law", 100)
        );
        for changed in [
            proposal_receipt::arrival_declaration("r2", "f", "c", "k", "s", "observed_law", 100),
            proposal_receipt::arrival_declaration("r", "f2", "c", "k", "s", "observed_law", 100),
            proposal_receipt::arrival_declaration("r", "f", "c2", "k", "s", "observed_law", 100),
            proposal_receipt::arrival_declaration("r", "f", "c", "k2", "s", "observed_law", 100),
            proposal_receipt::arrival_declaration("r", "f", "c", "k", "s2", "observed_law", 100),
            proposal_receipt::arrival_declaration("r", "f", "c", "k", "s", "catalog_delta", 100),
            proposal_receipt::arrival_declaration("r", "f", "c", "k", "s", "observed_law", 101),
        ] {
            assert_ne!(base, changed);
        }
    }

    #[test]
    fn the_rollout_question_binds_the_bytes_and_the_expectation() {
        let base = rollout_artifact::consume_question(b"bytes", &("expectation", 1_u32));
        assert_eq!(base, rollout_artifact::consume_question(b"bytes", &("expectation", 1_u32)));
        assert_ne!(base, rollout_artifact::consume_question(b"other", &("expectation", 1_u32)));
        assert_ne!(base, rollout_artifact::consume_question(b"bytes", &("expectation", 2_u32)));
    }
}
