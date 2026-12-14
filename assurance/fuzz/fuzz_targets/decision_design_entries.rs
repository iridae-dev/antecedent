//! Fuzz the decision and design entry points. The first byte picks one entry; the remainder is
//! decoded through a never-failing cursor into that entry's inputs (small tables, graphs,
//! contracts, draws, parameters and wire bytes), and the entry is called. Every call accepts the
//! input or returns a typed error.
//!
//! Results with a cheap contractual invariant are asserted through `invariants`; the other
//! discarded results carry none, so for them this target checks the absence of panics and undefined
//! behaviour only.
#![no_main]
#![allow(deprecated)]

#[path = "../common/invariants.rs"]
mod invariants;

use std::sync::Arc;

use antecedent::analysis::DecisionCompileRequest;
use antecedent::analysis::PreparedDecisionReliability;
use antecedent::analysis::claim_decision_programs::ContractSource;
use antecedent::analysis::decision_reliability::derive_decision_uncertainty;
use antecedent::analysis::decision_reliability_programs::sampled_decision_estimate;
use antecedent::analysis::input_decision_programs::{
    CompiledSupportedInputDecision, compile_supported_input_decision,
};
use antecedent::analysis::preference_decision::CompiledPreferenceDecision;
use antecedent::analysis::sequential_evaluation::{
    ActionRole, ActionSpec, ActionSupport, CensoringRule, ContingentPolicy, EvaluationLimits,
    FiniteSequentialModel, HistoryKey, RolloutConfig, evaluate_policy, rollout_policy,
};
use antecedent::analysis::tradeoff_decision_programs::{
    CompiledTradeoffCertifiedLawDecision, CompiledTradeoffDecision, CompiledTradeoffLawDecision,
    compile_tradeoff_decision,
};
use antecedent::design::prior_signal::{
    CandidateSignalSource, NativeSignalFamily, PriorSignalRequest, PriorSourceInput, SourceToTarget,
};
use antecedent::design::proposal_receipt::{
    Arrival, ArrivedEvidence, BaseFailureBinding, CostBinding, DecisionReceipt,
    HypotheticalBinding, LineageBinding, ObservedLaw, ProposalReceipt, ValuationBinding,
};
use antecedent::planner::lowered::CarrierDemand;
use antecedent::{BayesianConfig, InferenceMode, RefuteSuite, Study};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::response::IdentifiedSet;
use antecedent_core::{
    CausalQuery, ContinuousDomain, EvidenceCatalog, ExecutionContext, GridSpec, ResponseFunctional,
    ResponseQuery, SupportStatus, VariableId,
};
use antecedent_data::TabularData;
use antecedent_design::adaptive_policy::{AdaptivePolicyFamily, PolicyRule};
use antecedent_design::adaptive_policy_search::{
    AdaptivePolicySearchError, DrawSplit, HeldOutDesign, PolicyConstraints, PolicyObjective,
    PolicyPath, PolicyRolloutSource, PolicySearchOptions, PreparedAdaptivePolicySearch,
    ResponseStanding,
};
use antecedent_design::composition_boundary::{
    DecisionInput, SupportPolicy, TrustEvidence, TrustRequirement,
};
use antecedent_design::decision_adapters::{
    ClaimProbability, IdentifiedUtility, SuppliedClaim, adapt_finite_scenarios,
};
use antecedent_design::decision_contract::{AdmissibilityRules, AdmissibleDecisionContract};
use antecedent_design::decision_eval::MeanEstimate;
use antecedent_design::decision_eval::MeanSource;
use antecedent_design::decision_reliability::{
    BatchPlan, CandidateCoupling, CandidateDraws, CandidateOrigin, DecisionDraws,
    DecisionReliabilityArtifact, DecisionReliabilityExpectation, DrawSegment, Functional,
    IntervalRequest, ProducerCarrier, ProducerOutput, RankingRequest, ReliabilityRequest,
    RolloutNoise, RolloutUtilityDraws, SourceParadigm, StreamId, StreamPurpose,
    WithinStreamDependence, reach_carrier,
};
use antecedent_design::decision_robust_artifact::JointScenarioCarrier;
use antecedent_design::decision_robustness::AtomSupport;
use antecedent_design::decision_structural::AtomEvidence;
use antecedent_design::decision_transported_source::{
    TransportDeclaration, TransportedDemand, TransportedResponse, TransportedRoute,
};
use antecedent_design::evsi::EvsiRequest;
use antecedent_design::intervention_schedule_decision::{
    PreparedIntegratedScheduleDecision, ScheduleDecisionDeclaration, ScheduleSourceFit,
    ScheduleSourceSubject, ScheduleStructure, ScheduleTargetCohort,
};
use antecedent_design::preference_contract::{
    ActionInput, PreferenceAction, PreferenceContract, PreferencePolicy,
};
use antecedent_design::preference_evaluation::PreferenceEvaluationOptions;
use antecedent_design::preference_model::{
    Attribute, PreferenceExpr as P, PreferenceParameter, PreferenceSet, ValueModel,
};
use antecedent_design::repair_artifact::RepairFamilyRef;
use antecedent_design::{
    ActionKind, BackdoorRepairFamily, CandidateDesign, DecisionAction, DecisionConstraint,
    DecisionContract, DecisionCriterion, DecisionProblem, DesignCost, DesignError,
    DesignEvaluationContext, DesignObjective, DesignRankConfig, DesignRanker,
    DurableStudyCandidate, ExperimentPlan, GraphPosteriorSample, MeasurementPlan, StructuralPolicy,
    StudyCostDeclaration, StudyKind, UnitRules, Utility, UtilityExpr,
};
use antecedent_graph::{Admg, Dag, DenseNodeId};
use antecedent_identify::{MixedSourceQuery, StudyPlanLimits, StudyPlanRoute};
use antecedent_io_core::PriorCatalog;
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::prior_bank::{EstimandFingerprint, TargetDesign};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;
use antecedent_prob::graph_samples::{GraphIdentFlag, WeightedGraphSamples};
use libfuzzer_sys::fuzz_target;

/// A cursor over the fuzz bytes whose reads never fail.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn byte(&mut self) -> u8 {
        match self.0.split_first() {
            Some((&b, rest)) => {
                self.0 = rest;
                b
            }
            None => 0,
        }
    }

    fn unit(&mut self) -> f64 {
        f64::from(self.byte()) / 255.0
    }

    /// A value in a modest range with frequent non-finite, zero and negative values.
    fn wild(&mut self) -> f64 {
        match self.byte() % 12 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            3 => 0.0,
            4 => -1.0,
            5 => 1e300,
            6 => f64::MIN_POSITIVE,
            _ => f64::from(self.byte()) / 16.0 - 2.0,
        }
    }

    /// Mostly a finite value in `[-4, 4]`, sometimes a wild one.
    fn val(&mut self) -> f64 {
        if self.byte().is_multiple_of(8) { self.wild() } else { 8.0 * self.unit() - 4.0 }
    }

    /// Mostly a finite utility in `[0, 10]`, sometimes a wild one.
    fn util(&mut self) -> f64 {
        if self.byte().is_multiple_of(16) { self.wild() } else { 10.0 * self.unit() }
    }

    fn count(&mut self, max: usize) -> usize {
        usize::from(self.byte()) % (max + 1)
    }

    fn flag(&mut self) -> bool {
        self.byte() & 1 == 1
    }

    fn seed(&mut self) -> u64 {
        u64::from(self.byte())
    }

    fn rest(&self) -> &'a [u8] {
        self.0
    }
}

fn context() -> ExecutionContext {
    ExecutionContext::production_default(0)
}

// ---------------------------------------------------------------------------------------------
// Shared builders
// ---------------------------------------------------------------------------------------------

fn mean_quantity(index: usize) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: format!("m{index}"),
        variable_name: format!("m{index}"),
        role: QuantityRole::Utility,
        units: "u".into(),
        population_id: "pop".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

/// Two actions `a0` and `a1`, each reading its own mean coordinate, and a mean source that
/// supplies both coordinates.
fn mean_case(r: &mut Reader) -> (DecisionContract, MeanSource) {
    let criterion = match r.byte() % 5 {
        0 => DecisionCriterion::PosteriorExpectedUtility,
        1 => DecisionCriterion::PosteriorExpectedLoss,
        2 => DecisionCriterion::ThresholdProbability { threshold: r.val() },
        3 => DecisionCriterion::Quantile { p: r.unit() },
        _ => DecisionCriterion::ExpectedRegret,
    };
    let policy = match r.byte() % 4 {
        0 => StructuralPolicy::RequireInvariantBestAction,
        1 => StructuralPolicy::Maximin,
        2 => StructuralPolicy::BayesOverStructures,
        _ => StructuralPolicy::ReportOnly,
    };
    let offset = r.val();
    let contract = DecisionContract {
        actions: vec![
            DecisionAction {
                id: "a0".into(),
                kind: ActionKind::Intervention,
                inputs: vec![mean_quantity(0)],
                utility: UtilityExpr::Input(0),
            },
            DecisionAction {
                id: "a1".into(),
                kind: ActionKind::Intervention,
                inputs: vec![mean_quantity(1)],
                utility: UtilityExpr::sum(UtilityExpr::Input(0), UtilityExpr::Const(offset)),
            },
        ],
        utility_units: "u".into(),
        criterion,
        constraints: Vec::new(),
        target_population: "pop".into(),
        horizon: 0,
        structural_policy: policy,
    };
    let first = r.val();
    let second = r.val();
    let source = MeanSource {
        coordinates: vec![mean_quantity(0), mean_quantity(1)],
        means: vec![first, second],
        estimate: if r.flag() { MeanEstimate::Posterior } else { MeanEstimate::Frequentist },
        provider_id: "provider".into(),
        snapshot_id: "snapshot".into(),
        causal_contract_id: "contract".into(),
        rng_id: "none".into(),
    };
    (contract, source)
}

fn admissible(contract: DecisionContract) -> AdmissibleDecisionContract {
    AdmissibleDecisionContract { contract, rules: AdmissibilityRules::default() }
}

/// A small graph on `n` variables with byte-decoded directed edges.
fn small_admg(r: &mut Reader, n: u32) -> Admg {
    let mut graph = Admg::with_variables(n);
    let edges = r.count(5);
    for _ in 0..edges {
        let from = u32::from(r.byte()) % n;
        let to = u32::from(r.byte()) % n;
        let _ = graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to));
    }
    graph
}

fn reliability_draws(r: &mut Reader) -> DecisionDraws {
    let n = 4 + r.count(4);
    let k = 2 + r.count(1);
    let stream_seed = r.seed();
    let segment =
        DrawSegment::whole(StreamId::new(stream_seed, StreamPurpose::Selection, 0, "fuzz"), n);
    let source =
        [SourceParadigm::Posterior, SourceParadigm::SamplingDistribution, SourceParadigm::KnownLaw]
            [r.count(2)];
    let coupling = [
        CandidateCoupling::SharedSimulation,
        CandidateCoupling::DeclaredIndependent,
        CandidateCoupling::Unknown,
    ][r.count(2)];
    let within_stream = [
        WithinStreamDependence::Independent,
        WithinStreamDependence::Autocorrelated,
        WithinStreamDependence::Unknown,
    ][r.count(2)];
    let mut candidates = Vec::new();
    for i in 0..k {
        let mut utilities = Vec::new();
        for _ in 0..n {
            utilities.push(r.util());
        }
        candidates.push(CandidateDraws {
            id: format!("c{i}"),
            utilities,
            segment: segment.clone(),
        });
    }
    DecisionDraws {
        utility_unit: "utility".into(),
        producer: "fuzz".into(),
        source,
        coupling,
        within_stream,
        weights: None,
        repeated_evaluations: 0,
        origin: CandidateOrigin::Enumerated,
        search_record: None,
        candidates,
    }
}

fn reliability_request(r: &mut Reader) -> ReliabilityRequest {
    let functional =
        if r.flag() { Functional::ExpectedUtility } else { Functional::Quantile { p: r.unit() } };
    let ranking = if r.flag() {
        Some(RankingRequest {
            baseline: None,
            top_k: vec![u32::from(r.byte() % 2) + 1],
            batch_plan: BatchPlan::SquareRoot,
        })
    } else {
        None
    };
    ReliabilityRequest { functional, ranking, ..ReliabilityRequest::expected_utility() }
}

fn rollout_carrier(r: &mut Reader) -> Option<ProducerCarrier> {
    let n = 4 + r.count(4);
    let k = 2 + r.count(1);
    let mut policies = Vec::new();
    for i in 0..k {
        let mut utilities = Vec::new();
        for _ in 0..n {
            utilities.push(r.util());
        }
        policies.push((format!("p{i}"), utilities));
    }
    let seed = r.seed();
    let noise = if r.flag() {
        RolloutNoise::StructuralExogenous
    } else {
        RolloutNoise::ImplementationKeyed
    };
    let bound = 5.0 * r.unit();
    reach_carrier(ProducerOutput::Rollout(RolloutUtilityDraws {
        model_identity: "model".into(),
        stream_scheme: "keyed".into(),
        seed,
        utility_unit: "utility".into(),
        purpose: StreamPurpose::Selection,
        replicate: 0,
        noise,
        policies,
        reported_means: Vec::new(),
        max_standard_errors: bound,
    }))
    .ok()
}

/// A dose study: a byte-decoded table `y` on `t` in `[0, 2]`, the graph `t -> y` and a mean
/// response curve of `y` at the doses 0.5 and 1.5.
fn dose_study(r: &mut Reader, bayes: bool) -> Option<Study> {
    let n = 8 + r.count(8);
    let t: Vec<f64> = (0..n).map(|i| 2.0 * (i as f64) / ((n - 1) as f64)).collect();
    let mut y = Vec::with_capacity(n);
    for dose in &t {
        y.push(0.5 + 1.5 * dose + r.unit() - 0.5);
    }
    let table = TabularData::from_f64_columns([("t", t.as_slice()), ("y", y.as_slice())]).ok()?;
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).ok()?;
    let query = CausalQuery::Response(ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(Arc::from([0.5_f64, 1.5_f64])),
        ),
    }));
    let inference = if bayes {
        InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(16))
    } else {
        InferenceMode::Frequentist
    };
    Study::tabular(table)
        .graph(graph)
        .query(query)
        .inference(inference)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .ok()
}

struct ZeroUtility;

impl Utility<u8, u8> for ZeroUtility {
    fn evaluate_batch(
        &self,
        _actions: &[u8],
        _outcomes: &[u8],
        out: &mut [f64],
    ) -> Result<(), DesignError> {
        out.fill(0.0);
        Ok(())
    }
}

struct AlwaysSatisfied;

impl DecisionConstraint<u8, u8> for AlwaysSatisfied {
    fn name(&self) -> &str {
        "always"
    }

    fn satisfaction_batch(&self, _actions: &[u8], _outcomes: &[u8], out: &mut [f64]) {
        out.fill(1.0);
    }
}

fn dose_quantity(dose: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "y".into(),
        variable_name: "y".into(),
        role: QuantityRole::Outcome,
        units: "points".into(),
        population_id: "target".into(),
        regime_id: format!("do(t={dose})"),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

// ---------------------------------------------------------------------------------------------
// Arms
// ---------------------------------------------------------------------------------------------

/// A response source whose paths are a fixed function of the first policy parameter.
struct FixedSource {
    draws: usize,
    scale: f64,
}

impl PolicyRolloutSource for FixedSource {
    fn identity(&self) -> String {
        "fuzz-source".to_owned()
    }

    fn n_draws(&self, split: DrawSplit) -> usize {
        match split {
            DrawSplit::Optimization => self.draws,
            DrawSplit::HeldOut => 0,
        }
    }

    fn horizon(&self) -> usize {
        1
    }

    fn standing(&self) -> ResponseStanding {
        ResponseStanding { identified: false, basis: "fuzz".to_owned() }
    }

    fn heldout_design(&self) -> HeldOutDesign {
        HeldOutDesign::Unavailable("fuzz source".to_owned())
    }

    fn rollout(
        &self,
        _family: &AdaptivePolicyFamily,
        theta: &[f64],
        split: DrawSplit,
        _ctx: &ExecutionContext,
    ) -> Result<Vec<PolicyPath>, AdaptivePolicySearchError> {
        if split == DrawSplit::HeldOut {
            return Ok(Vec::new());
        }
        let action = theta.first().copied().unwrap_or(0.0);
        Ok((0..self.draws)
            .map(|i| PolicyPath {
                utility: action * self.scale * (i as f64 + 1.0),
                actions: vec![action],
                step_costs: vec![0.0],
                step_exposures: vec![0.0],
            })
            .collect())
    }
}

fn adaptive_policy_search(r: &mut Reader) {
    let ctx = context();
    let low = -r.unit();
    let high = 1.0 + r.unit();
    let Ok(family) = AdaptivePolicyFamily::new(
        "schedule",
        Vec::new(),
        &[],
        PolicyRule::Schedule { steps: 1 },
        (low, high),
        (0.0, 1.0),
    ) else {
        return;
    };
    let objective = if r.flag() {
        PolicyObjective::ExpectedUtility
    } else {
        PolicyObjective::LowerTailMean { alpha: r.unit() }
    };
    let options = PolicySearchOptions {
        seed: r.seed(),
        max_evaluations: 8 + r.count(24),
        population: 4 + r.count(4),
        max_generations: 1 + r.count(2),
        polish: r.flag(),
        ..PolicySearchOptions::default()
    };
    let Ok(search) = PreparedAdaptivePolicySearch::compile(
        vec![family],
        None,
        PolicyConstraints::default(),
        objective,
        options,
    ) else {
        return;
    };
    let source = FixedSource { draws: 1 + r.count(4), scale: r.val() };
    let _ = PreparedAdaptivePolicySearch::execute(&search, &source, &ctx);
}

fn supported_input_decision(r: &mut Reader) {
    let ctx = context();
    let (contract, source) = mean_case(r);
    let Ok(input) = DecisionInput::from_mean_source(
        "input",
        source,
        &[SupportStatus::Supported, SupportStatus::Supported],
        &TrustEvidence::None,
        TrustRequirement::Unrestricted,
    ) else {
        return;
    };
    let policy =
        if r.flag() { SupportPolicy::compare_supported() } else { SupportPolicy::require_all() };
    if let Ok(handle) = compile_supported_input_decision(contract, vec![input], policy, &ctx) {
        let _ = CompiledSupportedInputDecision::execute(&handle, &ctx);
    }
}

fn contract_attached_decision(r: &mut Reader) {
    let ctx = context();
    let bayes = r.flag();
    let Some(study) = dose_study(r, bayes) else {
        return;
    };
    let actions: Vec<u8> = (0..=r.count(3)).map(|i| i as u8).collect();
    let problem =
        DecisionProblem::new(actions, Arc::new(ZeroUtility), vec![Arc::new(AlwaysSatisfied)]);
    let carrier =
        [CarrierDemand::Mean, CarrierDemand::ParameterPosterior, CarrierDemand::OutcomeLaw]
            [r.count(2)];
    let request =
        DecisionCompileRequest::new(carrier).with_contract_identity("fuzz").with_utility_unit("u");
    let _ = Study::compile_for_decision(&study, &problem, &request, &ctx);
}

fn evsi_attached_decision(r: &mut Reader) {
    let ctx = context();
    let Some(study) = dose_study(r, true) else {
        return;
    };
    let actions: Vec<u8> = (0..=r.count(3)).map(|i| i as u8).collect();
    let action_ids: Vec<String> = (0..actions.len()).map(|i| format!("a{i}")).collect();
    let problem =
        DecisionProblem::new(actions, Arc::new(ZeroUtility), vec![Arc::new(AlwaysSatisfied)]);
    let request = EvsiRequest {
        decision_contract_identity: "fuzz".into(),
        utility_unit: "u".into(),
        action_ids,
        candidates: Vec::new(),
        cost_map: None,
        require_net_value: r.flag(),
        prior_observation_ids: Vec::new(),
        rank_config: DesignRankConfig::default(),
        rng_seed: r.seed(),
        mc_error_tolerance: r.unit(),
        tie_tolerance: r.unit(),
        max_candidates: r.count(4),
    };
    let _ = Study::compile_for_evsi(&study, &problem, &request, &ctx);
}

fn contract_law_decision(r: &mut Reader) {
    let (contract, source) = mean_case(r);
    let _ = antecedent::design::decision_eval::evaluate_contract_on_means(&contract, &source);
    let _ = antecedent::analysis::claim_decision_programs::compile_contract_decision(
        contract,
        ContractSource::Means(source),
        &context(),
    );
}

fn decision_draws_ranking(r: &mut Reader) {
    let ctx = context();
    let draws = reliability_draws(r);
    let request = RankingRequest {
        baseline: if r.flag() { Some("c0".to_owned()) } else { None },
        top_k: vec![u32::from(r.byte() % 3)],
        batch_plan: BatchPlan::SquareRoot,
    };
    let _ = antecedent::design::decision_reliability::rank(&draws, &request, &ctx);
}

fn reliability_assessment(r: &mut Reader) {
    let ctx = context();
    let draws = reliability_draws(r);
    let request = reliability_request(r);
    let _ = PreparedDecisionReliability::assess(draws.clone(), None, request.clone(), &ctx);
    let _ = DecisionReliabilityArtifact::new(draws, None, request.clone(), &ctx);
    if let Some(carrier) = rollout_carrier(r) {
        let _ = ProducerCarrier::assess(&carrier, None, &request, &ctx);
    }
}

fn reliability_sampled_estimate(r: &mut Reader) {
    let ctx = context();
    let n = 4 + r.count(8);
    let mut values = Vec::new();
    for _ in 0..n {
        values.push(r.util());
    }
    let weights: Option<Vec<f64>> = if r.flag() {
        let mut w = Vec::new();
        for _ in 0..n {
            w.push(r.unit() + 0.01);
        }
        Some(w)
    } else {
        None
    };
    let dependence = [
        WithinStreamDependence::Independent,
        WithinStreamDependence::Autocorrelated,
        WithinStreamDependence::Unknown,
    ][r.count(2)];
    let functional =
        if r.flag() { Functional::ExpectedUtility } else { Functional::Quantile { p: r.unit() } };
    let _ = sampled_decision_estimate(
        &values,
        weights.as_deref(),
        dependence,
        BatchPlan::SquareRoot,
        &functional,
        &ctx,
    );
}

fn reliability_derivation(r: &mut Reader) {
    let ctx = context();
    let draws = reliability_draws(r);
    let request = reliability_request(r);
    let interval = IntervalRequest::marginal(0.5 + 0.49 * r.unit());
    let _ = derive_decision_uncertainty(&draws, None, &request, &interval, &ctx);
    if let Some(carrier) = rollout_carrier(r) {
        let _ = ProducerCarrier::derive_uncertainty(&carrier, None, &request, &interval, &ctx);
    }
}

fn design_ranking(r: &mut Reader) {
    let ctx = context();
    let n = 1 + r.count(3);
    let mut weights = Vec::new();
    let mut flags = Vec::new();
    let mut keys = Vec::new();
    for i in 0..n {
        weights.push(0.05 + r.unit());
        flags.push(if r.flag() {
            GraphIdentFlag::Identified
        } else {
            GraphIdentFlag::Unidentified
        });
        keys.push(i as u64);
    }
    let Ok(graphs) = WeightedGraphSamples::new(weights, flags, keys) else {
        return;
    };
    let mut candidates = Vec::new();
    for _ in 0..1 + r.count(3) {
        let variable = VariableId::from_raw(u32::from(r.byte() % 3));
        let cost = DesignCost { amount: r.unit(), sample_budget: r.seed() };
        let tag = r.seed();
        if r.flag() {
            candidates.push(CandidateDesign::Measure(MeasurementPlan {
                variables: vec![variable].into(),
                cost,
                tag,
            }));
        } else {
            candidates.push(CandidateDesign::Intervene(ExperimentPlan {
                targets: vec![variable].into(),
                cost,
                tag,
            }));
        }
    }
    let evaluation: DesignEvaluationContext<'_, (), ()> = DesignEvaluationContext {
        graphs: &graphs,
        effect_width: None,
        model_loglik: None,
        decisions: None,
        query_id_unlock: None,
        env_id_unlock: None,
        identified_under_intervention: None,
        graph_features: None,
    };
    let config = DesignRankConfig {
        min_batches: 1,
        max_batches: 1 + u32::from(r.byte() % 3),
        rank_uncertainty_threshold: r.unit(),
        batch_size: 1 + u32::from(r.byte() % 3),
    };
    let _ = DesignRanker::rank(
        &DesignRanker::new().with_config(config),
        &DesignObjective::ReduceGraphEntropy,
        &candidates,
        &evaluation,
        &ctx,
    );
}

fn identification_repair(r: &mut Reader) {
    let ctx = context();
    let mut dag = Dag::with_variables(3);
    let edges = r.count(4);
    for _ in 0..edges {
        let from = u32::from(r.byte()) % 3;
        let to = u32::from(r.byte()) % 3;
        let _ = dag.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to));
    }
    let mut base_law = Vec::new();
    for v in 0..3 {
        if r.flag() {
            base_law.push(VariableId::from_raw(v));
        }
    }
    let Ok(family) = BackdoorRepairFamily::try_new(
        dag,
        VariableId::from_raw(0),
        VariableId::from_raw(1),
        "pop",
        base_law,
        &[],
    ) else {
        return;
    };
    let _ = BackdoorRepairFamily::check_regimes(&family, &[], &ctx);
}

fn identified_set_decision(r: &mut Reader) {
    let (contract, _) = mean_case(r);
    let lower = r.val();
    let upper = lower + 4.0 * r.unit();
    invariants::checked(antecedent::design::decision_adapters::utility_interval(
        &contract,
        "a0",
        &[IdentifiedSet { lower, upper }],
    ));
    let mut utilities = Vec::new();
    for action in ["a0", "a1"] {
        let lower = r.val();
        let upper = lower + 4.0 * r.unit();
        utilities.push(IdentifiedUtility {
            action_id: action.to_owned(),
            utility: IdentifiedSet { lower, upper },
            hard_exclusions: Vec::new(),
            support: AtomSupport::supported(),
        });
    }
    let admissible = admissible(contract);
    let _ =
        antecedent::design::decision_adapters::evaluate_identified_sets(&admissible, &utilities);
}

fn integrated_schedule_decision(r: &mut Reader) {
    let ctx = context();
    let mut rows = Vec::new();
    for baseline in [false, true] {
        for code in 0..4_usize {
            for _ in 0..10 {
                rows.push(ScheduleSourceSubject {
                    baseline,
                    actions: [code & 2 != 0, code & 1 != 0],
                    endpoint: Some(r.unit()),
                });
            }
        }
    }
    let Ok(source) = ScheduleSourceFit::fit(&rows) else {
        return;
    };
    let mut baseline = Vec::new();
    for _ in 0..20 + r.count(20) {
        baseline.push(r.flag());
    }
    let Ok(target) = ScheduleTargetCohort::fit(&baseline) else {
        return;
    };
    let schedule_count = 2 + r.count(2);
    let schedules: Vec<u8> = (0..schedule_count).map(|i| i as u8).collect();
    let mut preference_costs = Vec::new();
    for _ in 0..1 + r.count(2) {
        preference_costs.push([r.unit(), r.unit(), r.unit(), r.unit()]);
    }
    let declaration = ScheduleDecisionDeclaration {
        schedules,
        structures: vec![ScheduleStructure::BothActionsCausal, ScheduleStructure::FirstActionOnly],
        preference_costs,
        calibration_design: None,
    };
    if let Ok(prepared) = PreparedIntegratedScheduleDecision::compile(source, target, declaration) {
        let _ = PreparedIntegratedScheduleDecision::execute(&prepared, &ctx);
    }
}

fn joint_scenario_decision(r: &mut Reader) {
    let ctx = context();
    let n = 1 + r.count(2);
    let mut claims = Vec::new();
    for i in 0..n {
        claims.push(SuppliedClaim {
            id: format!("s{i}"),
            probability: ClaimProbability::Unspecified,
            evidence: AtomEvidence::Unevaluated("not evaluated".to_owned()),
            support: AtomSupport::supported(),
        });
    }
    let Ok(adapted) = adapt_finite_scenarios(claims, StructuralPolicy::ReportOnly) else {
        return;
    };
    let identity = "0".repeat(64);
    let Ok(carrier) = JointScenarioCarrier::checked(
        &identity,
        &identity,
        "declared joint structure",
        r.flag(),
        None,
        adapted,
        &ctx,
    ) else {
        return;
    };
    let (contract, _) = mean_case(r);
    let _ = JointScenarioCarrier::evaluate(&carrier, &admissible(contract), &ctx);
}

fn preference_attached_decision(r: &mut Reader) {
    let ctx = context();
    let Some(study) = dose_study(r, false) else {
        return;
    };
    let action = |id: &str, dose: &str, cost: f64| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![dose_quantity(dose)],
        utility: UtilityExpr::difference(UtilityExpr::Input(0), UtilityExpr::Const(cost)),
    };
    let contract = DecisionContract {
        actions: vec![action("low", "0.5", 0.5), action("high", "1.5", 1.5)],
        utility_units: "points".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: Vec::new(),
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    };
    if let Ok(handle) = study.compile_for_contract_decision(&contract, &ctx) {
        let _ = CompiledPreferenceDecision::execute(
            &handle,
            None,
            PreferenceEvaluationOptions::default(),
            &ctx,
        );
    }
}

fn prior_signal_adaptation(r: &mut Reader) {
    let catalog = PriorCatalog::new();
    let target = TargetDesign::new(EstimandFingerprint::new("ate", "x", "y"), ["x", "y"]);
    let mut sources = Vec::new();
    for i in 0..r.count(2) {
        let n = 1 + r.count(6);
        let mut draws = Vec::new();
        for _ in 0..n {
            draws.push(r.wild());
        }
        let population = if r.flag() { "pop" } else { "other" };
        sources.push(PriorSourceInput {
            artifact_id: format!("s{i}"),
            source_population: population.to_owned(),
            draws,
            weight: r.unit(),
            prior_strength: r.unit(),
            conflict_shrinkage: r.unit(),
            lineage: vec![format!("l{i}")],
            observation_ids: vec![format!("o{i}")],
            source_to_target: SourceToTarget::Identity,
        });
    }
    let signal = if r.flag() {
        CandidateSignalSource::Native(NativeSignalFamily::GaussianMean { noise_variance: r.wild() })
    } else {
        CandidateSignalSource::Native(NativeSignalFamily::Binomial)
    };
    let request = PriorSignalRequest {
        prior_id: "prior".into(),
        sources,
        signal,
        target_population: "pop".into(),
        transport: None,
        candidate_observation_ids: Vec::new(),
        resolution: r.count(8),
    };
    let _ = antecedent::design::prior_signal::adapt_prior_to_signal(&catalog, &target, &request);
}

fn dependent_policy(r: &mut Reader) {
    use antecedent::analysis::dependent_policy::{
        Dependence, Exposure, Neighborhood, Policy, Request, Resampling, ResponseModel, evaluate,
    };
    let n = 2 + r.count(10);
    let quantity = ScientificQuantity {
        variable_id: "p".into(),
        variable_name: "p".into(),
        role: QuantityRole::Outcome,
        units: "u".into(),
        population_id: "p".into(),
        regime_id: "policy".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    };
    let request = Request {
        population: "p".into(),
        outcome_units: "u".into(),
        outcome: (0..n).map(|_| r.wild()).collect(),
        treatment: (0..n).map(|_| r.flag()).collect(),
        clusters: r.flag().then(|| (0..n).map(|_| u32::from(r.byte() % 4)).collect()),
        neighborhood: match r.byte() % 3 {
            0 => None,
            1 => Some(Neighborhood::WithinCluster),
            _ => Some(Neighborhood::Edges(
                (0..r.count(6)).map(|_| [usize::from(r.byte()), usize::from(r.byte())]).collect(),
            )),
        },
        exposure: if r.flag() { Exposure::NeighborCount } else { Exposure::NeighborFraction },
        dependence: if r.flag() {
            Dependence::NetworkDependent
        } else {
            Dependence::NoInterference
        },
        response_model: match r.byte() % 3 {
            0 => ResponseModel::NoInterference,
            1 => ResponseModel::ExposureCells,
            _ => ResponseModel::LinearExposure,
        },
        ignorability_assumption: "declared".into(),
        resampling: if r.flag() { Resampling::Cluster } else { Resampling::Unit },
        min_cell_units: u32::from(r.byte() % 3),
        resamples: 20 + u32::from(r.byte() % 8),
        seed: u64::from(r.byte()),
        policies: vec![Policy {
            id: "p".into(),
            treatment_probability: (0..n).map(|_| r.wild()).collect(),
            quantity: antecedent_io::quantity_wire::ScientificQuantityWire::from(&quantity),
        }],
    };
    let _ = evaluate(&request, &context());
}

fn dependent_policy_receipt(r: &mut Reader) {
    use antecedent::analysis::dependent_policy::{
        DecisionReceipt, Dependence, Exposure, Neighborhood, Policy, Request, Resampling,
        ResponseModel,
    };
    use antecedent_design::decision_contract::{
        ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy,
        UtilityExpr,
    };
    let quantity = ScientificQuantity {
        variable_id: "all".into(),
        variable_name: "all".into(),
        role: QuantityRole::Outcome,
        units: "u".into(),
        population_id: "p".into(),
        regime_id: "policy".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    };
    let request = Request {
        population: "p".into(),
        outcome_units: "u".into(),
        outcome: vec![1.0, 2.0, 1.5, 2.5, 1.0, 2.0, 1.5, 2.5],
        treatment: vec![true, false, true, false, true, false, true, false],
        clusters: Some(vec![0, 0, 1, 1, 2, 2, 3, 3]),
        neighborhood: Some(Neighborhood::Edges(vec![[0, 1], [1, 0]])),
        exposure: Exposure::NeighborCount,
        dependence: Dependence::NetworkDependent,
        response_model: ResponseModel::ExposureCells,
        ignorability_assumption: "declared".into(),
        resampling: Resampling::Cluster,
        min_cell_units: 1,
        resamples: 20,
        seed: 1,
        policies: vec![Policy {
            id: "all".into(),
            treatment_probability: vec![0.0; 8],
            quantity: antecedent_io::quantity_wire::ScientificQuantityWire::from(&quantity),
        }],
    };
    let contract = DecisionContract {
        actions: vec![DecisionAction {
            id: "all".into(),
            kind: ActionKind::External,
            inputs: vec![quantity],
            utility: UtilityExpr::Input(0),
        }],
        utility_units: "u".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "p".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::Maximin,
    };
    let ctx = context();
    let Ok((receipt, _, _)) = DecisionReceipt::produce(request, contract, &ctx) else {
        return;
    };
    let Ok(original) = receipt.to_bytes() else {
        return;
    };
    let mut bytes = original.clone();
    for _ in 0..1 + r.count(3) {
        let at = usize::from(r.byte()) * 256 + usize::from(r.byte());
        if let Some(byte) = bytes.get_mut(at % original.len()) {
            *byte ^= 1 << (r.byte() % 8);
        }
    }
    if r.flag() {
        bytes.truncate(usize::from(r.byte()) * 8 % (original.len() + 1));
    }
    let retained = if r.flag() {
        antecedent_io::RetainedArtifactIdentity::of_bytes(&bytes)
    } else {
        antecedent_io::RetainedArtifactIdentity::of_bytes(&original)
    };
    let expected = r.flag().then(|| if r.flag() { "other" } else { receipt.structure_identity() });
    let _ = DecisionReceipt::consume_expecting(&bytes, &retained, expected, &ctx);
}

fn proposal_arrival(r: &mut Reader) {
    let ctx = context();
    let mut dag = Dag::with_variables(3);
    let edges = r.count(4);
    for _ in 0..edges {
        let from = u32::from(r.byte()) % 3;
        let to = u32::from(r.byte()) % 3;
        let _ = dag.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to));
    }
    let mut base_law = Vec::new();
    for v in 0..3 {
        if r.flag() {
            base_law.push(VariableId::from_raw(v));
        }
    }
    let Ok(family) = BackdoorRepairFamily::try_new(
        dag,
        VariableId::from_raw(0),
        VariableId::from_raw(1),
        "pop",
        base_law,
        &[],
    ) else {
        return;
    };
    let sample_size = 1 + r.seed();
    let measured: Vec<VariableId> = vec![VariableId::from_raw(0), VariableId::from_raw(1)];
    let candidate = DurableStudyCandidate {
        label: "study".into(),
        kind: if r.flag() { StudyKind::Observation } else { StudyKind::Panel },
        population: "pop".into(),
        interventions: Vec::<VariableId>::new().into(),
        measured: measured.clone().into(),
        joint_measurement: r.flag(),
        sample_size,
        recruitment: "recruit".into(),
        timing: "timing".into(),
        unit_rules: UnitRules { unit: "unit".into(), cluster: None, whole_cluster_sampling: false },
        cost: StudyCostDeclaration {
            units: 1 + r.seed(),
            unit_label: "usd".into(),
            sample_budget: sample_size,
        },
        feasible: true,
        feasibility_notes: Vec::new().into(),
        expected_evidence: Vec::new().into(),
        external_provider: None,
    };
    let receipt = ProposalReceipt {
        candidate_id: "candidate".into(),
        base_failure: BaseFailureBinding {
            family: "backdoor".into(),
            contract: "contract".into(),
            obligation_ids: Vec::new(),
            premises_digest: "premises".into(),
            data_digest: "data".into(),
        },
        hypothetical: HypotheticalBinding {
            classification: "repairs".into(),
            delta_digest: "delta".into(),
            delta_regimes: r.seed(),
            derivation_digest: None,
            derivation_verified: r.flag(),
            addressed: Vec::new(),
            unmet: Vec::new(),
        },
        cost: CostBinding {
            units: 1,
            unit_label: "usd".into(),
            sample_budget: sample_size,
            sample_size,
        },
        lineage: LineageBinding { snapshots: Vec::new(), source_digest: "source".into() },
        valuation: ValuationBinding {
            basis: "evsi".into(),
            signal_request_fingerprint: "fingerprint".into(),
            signal_identity: "signal".into(),
            evsi_bits: r.seed(),
            net_value_bits: None,
            rank: 0,
        },
        decision: DecisionReceipt {
            contract_identity: "decision".into(),
            utility_unit: "u".into(),
            action_ids_digest: "actions".into(),
            ranking_identity: "ranking".into(),
        },
        repair_report_digest: "repair".into(),
        ranking_digest: "ranking".into(),
        arrival_requirement: None,
        identity: String::new(),
    }
    .sealed();
    let arrival = Arrival {
        snapshot_id: "snapshot".into(),
        sample_size: if r.flag() { sample_size } else { r.seed() },
        evidence: ArrivedEvidence::ObservedLaw(ObservedLaw {
            population: Arc::from("pop"),
            measured,
            joint: r.flag(),
        }),
    };
    let _ = antecedent::design::proposal_receipt::on_arrival(
        &receipt,
        RepairFamilyRef::Backdoor(&family),
        &candidate,
        &arrival,
        &ctx,
    );
}

fn sequential_model(r: &mut Reader) -> FiniteSequentialModel {
    let p = r.unit();
    let q = r.unit();
    let utility_cost = r.unit();
    let resource_use = r.unit();
    let immediate = [r.val(), r.val()];
    let terminal = [r.val(), r.val()];
    FiniteSequentialModel {
        label: "model".to_owned(),
        population: "population".to_owned(),
        regime: "regime".to_owned(),
        period: "period".to_owned(),
        state_variable: "state".to_owned(),
        states: vec!["low".to_owned(), "high".to_owned()],
        initial: vec![p, 1.0 - p],
        horizon: r.count(3),
        actions: vec![ActionSpec {
            label: "commit".to_owned(),
            role: ActionRole::Commit,
            utility_cost,
            resource_use,
            transition: vec![q, 1.0 - q, 1.0 - q, q],
            channel: None,
            immediate_utility: immediate.to_vec(),
            delayed: None,
        }],
        terminal_utility: terminal.to_vec(),
        censoring: if r.flag() { CensoringRule::Refuse } else { CensoringRule::Forfeit },
        resource_budget: None,
        stopping: Vec::new(),
        support: ActionSupport::everywhere(1),
    }
}

fn sequential_policy_evaluation(r: &mut Reader) {
    let ctx = context();
    let model = sequential_model(r);
    let policy = ContingentPolicy::new("fuzz").decide(HistoryKey::root(), 0);
    let _ = evaluate_policy(&model, &policy, EvaluationLimits::default(), &ctx);
    let config = RolloutConfig { seed: r.seed(), rollouts: 1 + u64::from(r.byte() % 8) };
    invariants::checked(rollout_policy(&model, &policy, config, &ctx));
}

fn structure_identification(r: &mut Reader) {
    let n = 2 + r.count(3) as u32;
    let mut samples = Vec::new();
    for _ in 0..1 + r.count(2) {
        let graph = small_admg(r, n);
        samples.push(GraphPosteriorSample { weight: r.unit(), key: r.seed(), graph });
    }
    let treatment = VariableId::from_raw(u32::from(r.byte()) % n);
    let outcome = VariableId::from_raw(u32::from(r.byte()) % n);
    let targets = [VariableId::from_raw(u32::from(r.byte()) % n)];
    let _ = antecedent::design::structure_posterior(&samples, treatment, outcome);
    let _ =
        antecedent::design::identified_under_intervention(&samples, treatment, outcome, &targets);
    if let Some(sample) = samples.first() {
        let _ = antecedent::design::structure_identification::identifies(
            &sample.graph,
            treatment,
            outcome,
        );
    }
}

fn study_addition_planning(r: &mut Reader) {
    let ctx = context();
    let graph = small_admg(r, 3);
    let query = MixedSourceQuery {
        outcomes: vec![VariableId::from_raw(1)].into(),
        treatments: vec![VariableId::from_raw(0)].into(),
        target: "target".into(),
        sources: Vec::new().into(),
    };
    let route = StudyPlanRoute::Mixed(query);
    let Ok(catalog) = EvidenceCatalog::try_new([], [], [], None) else {
        return;
    };
    let limits = StudyPlanLimits::for_route(&route);
    let _ = antecedent::design::plan_studies(&graph, &route, &catalog, &[], limits, &ctx);
}

fn supplied_claim_decision(r: &mut Reader) {
    let (contract, _) = mean_case(r);
    let policy = match r.byte() % 4 {
        0 => StructuralPolicy::RequireInvariantBestAction,
        1 => StructuralPolicy::Maximin,
        2 => StructuralPolicy::BayesOverStructures,
        _ => StructuralPolicy::ReportOnly,
    };
    let Ok(adapted) = antecedent::design::decision_adapters::adapt_point_claim(
        "claim",
        AtomEvidence::Unevaluated("not evaluated".to_owned()),
        AtomSupport::supported(),
        policy,
    ) else {
        return;
    };
    let _ =
        antecedent::design::decision_adapters::evaluate_adapted(&admissible(contract), &adapted);
}

fn supported_input_kernel(r: &mut Reader) {
    let (contract, source) = mean_case(r);
    let Ok(input) = DecisionInput::from_mean_source(
        "input",
        source,
        &[SupportStatus::Supported, SupportStatus::Supported],
        &TrustEvidence::None,
        TrustRequirement::Unrestricted,
    ) else {
        return;
    };
    let policy =
        if r.flag() { SupportPolicy::compare_supported() } else { SupportPolicy::require_all() };
    let _ = antecedent::design::composition_boundary::evaluate_with_support(
        &contract,
        std::slice::from_ref(&input),
        &policy,
    );
}

fn preference_quantity(name: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: name.into(),
        variable_name: name.into(),
        role: QuantityRole::Outcome,
        units: "u".into(),
        population_id: "target".into(),
        regime_id: format!("do({name}=1)"),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn preference_law(values: &[f64]) -> Option<DistributionArtifact> {
    let names = ["a_gain", "a_cost", "b_gain", "b_cost"];
    let columns: Vec<ScientificQuantity> = names.iter().map(|n| preference_quantity(n)).collect();
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &columns,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "enumerated".into(),
            provider_id: "exact-law".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "enumeration-1".into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .ok()?;
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [values.len() / names.len(), names.len()],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::Exact,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        values.to_vec(),
    )
    .ok()
}

fn preference_contract(r: &mut Reader) -> PreferenceContract {
    let action = |id: &str, gain: &str, cost: &str| PreferenceAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![
            ActionInput::Quantity(preference_quantity(gain)),
            ActionInput::Quantity(preference_quantity(cost)),
        ],
    };
    let value = P::difference(P::Attribute(0), P::product(P::Parameter(0), P::Attribute(1)));
    let criterion = if r.flag() {
        DecisionCriterion::ExpectedRegret
    } else {
        DecisionCriterion::PosteriorExpectedUtility
    };
    let policy = match r.byte() % 3 {
        0 => PreferencePolicy::Maximin,
        1 => PreferencePolicy::MinimaxRegret,
        _ => PreferencePolicy::ReportOnly,
    };
    PreferenceContract {
        model: ValueModel {
            attributes: (0..2)
                .map(|k| Attribute { id: format!("x{k}"), units: "u".into() })
                .collect(),
            preferences: PreferenceSet::new(
                vec![PreferenceParameter {
                    id: "w".into(),
                    units: "u/u".into(),
                    lower: 0.0,
                    upper: 1.0,
                    assumption_id: "w-judgment".into(),
                }],
                vec![],
            ),
            value,
            utility_units: "u".into(),
        },
        actions: vec![action("A", "a_gain", "a_cost"), action("B", "b_gain", "b_cost")],
        criterion,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
        preference_policy: policy,
    }
}

fn tradeoff_law_decisions(r: &mut Reader) {
    let ctx = context();
    let rows = 1 + r.count(7);
    let mut values = Vec::new();
    for _ in 0..rows * 4 {
        values.push(10.0 * r.unit());
    }
    let Some(law) = preference_law(&values) else {
        return;
    };
    let contract = preference_contract(r);
    let compiled = compile_tradeoff_decision(
        contract,
        None,
        PreferenceEvaluationOptions::default(),
        ContractSource::Law(law),
        &ctx,
    );
    match compiled {
        Ok(CompiledTradeoffDecision::Exact(handle)) => {
            let _ = CompiledTradeoffLawDecision::execute(&handle, &ctx);
        }
        Ok(CompiledTradeoffDecision::Certified(handle)) => {
            let _ = CompiledTradeoffCertifiedLawDecision::execute(&handle, &ctx);
        }
        Err(_) => {}
    }
}

fn transported_source_decision(r: &mut Reader) {
    let (contract, _) = mean_case(r);
    let declaration = TransportDeclaration {
        route: TransportedRoute::Policy,
        source_identity: "transport-1".into(),
        source_populations: vec!["trial".into()],
        target_population: "pop".into(),
        transport_identities: vec!["diagram-1".into()],
        assumptions: vec!["selection acts on age only".into()],
        support: SupportStatus::Extrapolative,
        uncalibrated_standard_error: Some(r.unit()),
        provider_id: "transport-provider".into(),
        snapshot_id: "snapshot-1".into(),
        causal_contract_id: "contract-1".into(),
    };
    let first = r.val();
    let second = r.val();
    let Ok(response) = TransportedResponse::declared_point(
        vec![mean_quantity(0), mean_quantity(1)],
        vec![first, second],
        &declaration,
    ) else {
        return;
    };
    let demand = match r.byte() % 3 {
        0 => TransportedDemand::ExpectedUtility,
        1 => TransportedDemand::Law,
        _ => TransportedDemand::Interval,
    };
    let policy = SupportPolicy::compare_supported();
    let _ =
        antecedent::analysis::evaluate_transported_decision(&contract, &response, demand, &policy);
}

/// A design engine's posterior rows over a two-row prior, valued by the facade ranking: any
/// rows, masses and branch masses end as a ranking or a typed refusal, never a panic.
fn design_ranking_composition(r: &mut Reader) {
    let ctx = context();
    let quantity = |id: &str| {
        serde_json::to_value(antecedent_io::quantity_wire::ScientificQuantityWire::from(
            &ScientificQuantity {
                variable_id: id.into(),
                variable_name: id.into(),
                role: QuantityRole::Outcome,
                units: "points".into(),
                population_id: "target".into(),
                regime_id: "active".into(),
                horizon: 0,
                functional_id: "mean".into(),
                conditioning: vec![],
                transform_id: "identity".into(),
            },
        ))
        .unwrap_or_default()
    };
    // Mostly probabilities, sometimes the non-finite, negative and out-of-range values a
    // hostile engine would send.
    fn cell(r: &mut Reader) -> f64 {
        if r.byte().is_multiple_of(4) { r.wild() } else { r.unit() }
    }
    let mass = cell(r);
    let rows = 1 + r.count(3);
    let posterior: Vec<Vec<f64>> = (0..rows).map(|_| vec![cell(r), cell(r)]).collect();
    let statistics: Vec<f64> = (0..rows).map(|i| i as f64).collect();
    let branch_masses = if r.flag() { Some(vec![cell(r); rows]) } else { None };
    // JSON cannot carry a non-finite number, so the wire below holds finite placeholders and
    // the hostile values are written into the parsed request, where they reach the validator.
    let placeholder = |v: f64| if v.is_finite() { v } else { 0.5 };
    let wire_posterior: Vec<Vec<f64>> =
        posterior.iter().map(|row| row.iter().copied().map(placeholder).collect()).collect();
    let wire_branches = branch_masses
        .as_ref()
        .map(|masses| masses.iter().copied().map(placeholder).collect::<Vec<_>>());
    let wire_mass = placeholder(mass);
    let second_state = if r.flag() { 1.0 } else { r.wild() };
    let wire = serde_json::json!({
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
            "sample_size": 1 + r.count(3),
            "cost": {"amount": 0.0, "unit": "utility"},
            "signal": {
                "prior_id": "prior-1",
                "state_quantity": quantity("state"),
                "observation_quantity": quantity("signal"),
                "rng_seed": r.seed(),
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
                    "states": [0.0, second_state],
                    "weights": [wire_mass, 1.0 - wire_mass],
                    "statistics": statistics,
                    "branch_masses": wire_branches,
                    "posterior": wire_posterior,
                },
            },
        }],
        "prior_observation_ids": ["obs-prior"],
        "source_digests": ["digest-a"],
        "rng_seed": r.seed(),
    });
    if let Ok(mut wire) = serde_json::from_value::<
        antecedent::analysis::design_ranking::DesignRankingRequestWire,
    >(wire)
    {
        use antecedent::analysis::design_ranking::{ExternalLawDeclWire, ProviderDeclWire};
        for candidate in &mut wire.candidates {
            if let ProviderDeclWire::External(external) = &mut candidate.provider
                && let ExternalLawDeclWire::PosteriorRows {
                    weights,
                    branch_masses: wire_branches,
                    posterior: wire_posterior,
                    ..
                } = &mut external.law
            {
                *weights = vec![mass, 1.0 - mass];
                wire_branches.clone_from(&branch_masses);
                wire_posterior.clone_from(&posterior);
            }
        }
        let bayesian = r.byte() % 2 == 0;
        if let Some(study) = dose_study(r, bayesian) {
            let _ =
                antecedent::analysis::design_ranking::compile_for_study(&study, wire.clone(), &ctx);
        }
        let _ = antecedent::analysis::design_ranking::evaluate(wire, &ctx);
    }
}

/// An adaptive choice declaration and its delivered log: any plan, any byte sequence and any
/// structured log end as a posterior or a typed refusal, never a panic.
fn adaptive_choice_entries(r: &mut Reader) {
    use antecedent::analysis::adaptive_choice_arrival::{
        AdaptiveChoicePlan, ChoiceGridPrior, ChoiceProfile, ChoiceSelectionKind,
        ChoiceSelectionRule, ChoiceStopping, adaptive_choice_posterior,
    };
    let ctx = context();
    let quantity = |profile: usize| {
        antecedent_io::quantity_wire::ScientificQuantityWire::from(&ScientificQuantity {
            variable_id: "choice_weight".into(),
            variable_name: "choice_weight".into(),
            role: QuantityRole::Outcome,
            units: "probability".into(),
            population_id: "respondents".into(),
            regime_id: format!("profile:p{profile}"),
            horizon: 0,
            functional_id: "mean".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        })
    };
    let profiles = 2 + r.count(1);
    let plan = AdaptiveChoicePlan {
        label: "pricing".into(),
        population: "respondents".into(),
        participant_namespace: "responses".into(),
        attributes: vec!["price".into()],
        profiles: (0..profiles)
            .map(|i| ChoiceProfile { id: format!("p{i}"), levels: vec![format!("l{i}")] })
            .collect(),
        tasks: (0..1 + r.count(3))
            .map(|_| {
                let first = u32::from(r.byte() % 3);
                vec![first, first + 1 + u32::from(r.byte() % 2)]
            })
            .collect(),
        tasks_per_participant: 1 + u32::from(r.byte() % 3),
        selection: ChoiceSelectionRule {
            kind: if r.flag() {
                ChoiceSelectionKind::Balanced
            } else {
                ChoiceSelectionKind::ContestedFirst
            },
            exploration: if r.flag() { r.unit() } else { r.wild() },
        },
        stopping: ChoiceStopping {
            looks: (0..1 + r.count(3)).map(|_| u32::from(r.byte() % 5)).collect(),
            leader_margin: r.flag().then(|| if r.flag() { r.unit() } else { r.wild() }),
        },
        prior: ChoiceGridPrior {
            resolution: u32::from(r.byte() % 10),
            concentration: (0..profiles).map(|_| r.val()).collect(),
        },
        quantities: (0..profiles).map(quantity).collect(),
    };
    let _ = plan.identity();
    // A hostile plan declaration as bytes.
    if let Ok(parsed) = serde_json::from_slice::<AdaptiveChoicePlan>(r.rest()) {
        let _ = parsed.identity();
    }
    // A structured log of plausible and implausible rows under the declared plan, then the raw
    // fuzz bytes as the delivered log, each under its own retained identity and a foreign one.
    let participants = 1 + r.count(3);
    let rows: Vec<serde_json::Value> = (0..participants)
        .flat_map(|index| (0..plan.tasks_per_participant).map(move |position| (index, position)))
        .map(|(index, position)| {
            let mut row = serde_json::json!({
                "participant": format!("p{index}"),
                "position": position,
                "task": u32::from(r.byte() % 5),
                "chosen": u32::from(r.byte() % 4),
            });
            if r.flag() {
                row["selection"] = serde_json::json!([
                    {"task": u32::from(r.byte() % 4), "probability": r.unit()},
                    {"task": u32::from(r.byte() % 4), "probability": r.unit()},
                ]);
            }
            row
        })
        .collect();
    let structured = serde_json::to_vec(&serde_json::json!({
        "participants": (0..participants).map(|i| format!("p{i}")).collect::<Vec<_>>(),
        "rows": rows,
    }))
    .unwrap_or_default();
    let foreign = antecedent_io::RetainedArtifactIdentity::of_bytes(b"foreign");
    for bytes in [structured.as_slice(), r.rest()] {
        let retained = antecedent_io::RetainedArtifactIdentity::of_bytes(bytes);
        let _ = adaptive_choice_posterior(bytes, &retained, &plan, &ctx);
        let _ = adaptive_choice_posterior(bytes, &foreign, &plan, &ctx);
    }
}

fn decision_reliability_format(r: &mut Reader) {
    let ctx = context();
    let bytes = r.rest();
    if let Ok(artifact) = DecisionReliabilityArtifact::from_bytes(bytes) {
        let _ = artifact.recomputed_digest();
    }
    let _ = antecedent_design::decision_reliability::consume(
        bytes,
        &DecisionReliabilityExpectation::default(),
        &ctx,
    );
}

fn joint_observation_entries(r: &mut Reader) {
    use antecedent::analysis::{
        finite_joint_observation as finite, joint_participant_inference as joint,
    };
    let ctx = context();
    let wire = antecedent_io::quantity_wire::ScientificQuantityWire::from(&mean_quantity(0));
    // Receipt bytes: the retained identity either matches the bytes or is foreign.
    let bytes = r.rest();
    let retained = antecedent_io::RetainedArtifactIdentity::of_bytes(bytes);
    let foreign = antecedent_io::RetainedArtifactIdentity::of_bytes(b"foreign");
    let _ = joint::DecisionReceipt::consume_expecting(bytes, &retained, &ctx);
    let _ = joint::DecisionReceipt::consume_expecting(bytes, &foreign, &ctx);
    let _ = finite::DecisionReceipt::consume_expecting(bytes, &retained, None, &ctx);
    let _ = finite::DecisionReceipt::consume_expecting(bytes, &foreign, None, &ctx);
    // A structured participant-identified joint declaration.
    let fields = 1 + r.count(2);
    let categorical: Vec<bool> = (0..fields).map(|_| r.flag()).collect();
    let cells = categorical.iter().filter(|c| **c).fold(1_usize, |n, _| n * 2);
    let gaussians = categorical.iter().filter(|c| !**c).count();
    let joint_request = joint::Request {
        target_population: "pop".into(),
        iid_assumption: "iid".into(),
        missingness_assumption: "ignorable".into(),
        composition: if r.flag() { "joint_participants" } else { "independent_sources" }.into(),
        disjoint_assumption: r.flag().then(|| "declared".into()),
        parameters: vec![],
        fields: categorical
            .iter()
            .enumerate()
            .map(|(index, categorical)| joint::Field {
                id: format!("f{index}"),
                role: "outcome".into(),
                kind: if *categorical { "categorical" } else { "gaussian" }.into(),
                levels: if *categorical { vec!["0".into(), "1".into()] } else { vec![] },
                units: (!*categorical).then(|| "u".into()),
            })
            .collect(),
        sources: (0..1 + r.count(2))
            .map(|source| joint::Source {
                id: format!("s{source}"),
                family: "behavioural_log".into(),
                namespace: "people".into(),
                fields: (0..fields).collect(),
                rows: (0..1 + r.count(3))
                    .map(|row| joint::SourceRow {
                        key: format!("k{}", usize::from(r.byte() % 4) + row),
                        group: None,
                        values: (0..fields)
                            .map(|_| match r.byte() % 4 {
                                0 => None,
                                1 => Some(joint::Observed::Measure(r.wild())),
                                _ => Some(joint::Observed::Level(u16::from(r.byte() % 3))),
                            })
                            .collect(),
                    })
                    .collect(),
            })
            .collect(),
        support: (0..r.count(3))
            .map(|_| joint::ParameterPoint {
                parameters: vec![],
                cells: (0..cells + r.count(1)).map(|_| r.unit()).collect(),
                gaussians: (0..gaussians)
                    .map(|_| (0..cells).map(|_| [r.val(), r.util()]).collect())
                    .collect(),
            })
            .collect(),
        prior: (0..r.count(3)).map(|_| r.unit()).collect(),
        hierarchy: None,
        projections: vec![match r.byte() % 3 {
            0 => joint::Projection::Level {
                field: usize::from(r.byte() % 3),
                level: r.count(2),
                quantity: wire.clone(),
            },
            1 => {
                joint::Projection::Mean { field: usize::from(r.byte() % 3), quantity: wire.clone() }
            }
            _ => joint::Projection::Parameter { index: r.count(1), quantity: wire.clone() },
        }],
    };
    let _ = joint::evaluate(&joint_request, &ctx);
    // A structured finite joint declaration with partially observed rows.
    let hypotheses = r.count(3);
    let finite_request = finite::Request {
        populations: vec!["pop".into()],
        target_population: "pop".into(),
        iid_assumption: "iid".into(),
        missingness_assumption: "ignorable".into(),
        transport_assumption: None,
        variables: (0..1 + r.count(1))
            .map(|index| finite::Variable {
                id: format!("v{index}"),
                role: "outcome".into(),
                levels: vec!["0".into(), "1".into()],
            })
            .collect(),
        rows: (0..r.count(4))
            .map(|row| finite::Row {
                population: "pop".into(),
                namespace: "people".into(),
                key: format!("k{}", usize::from(r.byte() % 4) + row),
                values: (0..2).map(|_| r.flag().then(|| u16::from(r.byte() % 3))).collect(),
            })
            .collect(),
        hypotheses: (0..hypotheses)
            .map(|_| vec![(0..2 + 2 * r.count(2)).map(|_| r.unit()).collect()])
            .collect(),
        prior: (0..r.count(3)).map(|_| r.unit()).collect(),
        projections: vec![finite::Projection {
            variable: usize::from(r.byte() % 3),
            level: r.count(2),
            quantity: wire,
        }],
        measurement: None,
    };
    let _ = finite::evaluate(&finite_request, &ctx);
}

fuzz_target!(|data: &[u8]| {
    let Some((&selector, rest)) = data.split_first() else {
        return;
    };
    let mut r = Reader(rest);
    match selector % 31 {
        0 => adaptive_policy_search(&mut r),
        1 => supported_input_decision(&mut r),
        2 => contract_attached_decision(&mut r),
        3 => contract_law_decision(&mut r),
        4 => decision_draws_ranking(&mut r),
        5 => reliability_assessment(&mut r),
        6 => reliability_sampled_estimate(&mut r),
        7 => reliability_derivation(&mut r),
        8 => design_ranking(&mut r),
        9 => evsi_attached_decision(&mut r),
        10 => identification_repair(&mut r),
        11 => identified_set_decision(&mut r),
        12 => integrated_schedule_decision(&mut r),
        13 => joint_scenario_decision(&mut r),
        14 => preference_attached_decision(&mut r),
        15 => prior_signal_adaptation(&mut r),
        16 => proposal_arrival(&mut r),
        17 => sequential_policy_evaluation(&mut r),
        18 => structure_identification(&mut r),
        19 => study_addition_planning(&mut r),
        20 => supplied_claim_decision(&mut r),
        21 => supported_input_kernel(&mut r),
        22 | 23 => tradeoff_law_decisions(&mut r),
        24 => transported_source_decision(&mut r),
        25 => design_ranking_composition(&mut r),
        26 => dependent_policy(&mut r),
        27 => joint_observation_entries(&mut r),
        28 => dependent_policy_receipt(&mut r),
        29 => decision_reliability_format(&mut r),
        _ => adaptive_choice_entries(&mut r),
    }
});
