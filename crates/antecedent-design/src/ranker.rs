//! Batched Monte Carlo design ranking.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg_attr(
    test,
    allow(clippy::cast_possible_truncation, reason = "test fixtures index with small literals")
)]

mod decision_scoring;
mod entropy;
mod score_helpers;
use decision_scoring::DecisionScoring;
use entropy::EntropyChannel;
#[cfg(test)]
use entropy::eig_graph_entropy;
use score_helpers::{
    baseline_treatment_se, effect_width_reduction, effect_width_reduction_from,
    model_distinguish_score, model_pair_rows,
};

use std::sync::Arc;

use antecedent_core::{
    CausalRng, EnvironmentId, ExecutionContext, ModelId, MonteCarloBudget, MonteCarloError,
    QueryId, StreamDomain, VariableId,
};
use antecedent_kernels::sample_categorical;
use antecedent_prob::{GraphIdentFlag, WeightedGraphSamples};
use antecedent_stats::{Welford, normal_ppf};

use crate::candidate::{CandidateDesign, DesignCost};
use crate::decision::DecisionProblem;
use crate::error::DesignError;
use crate::objective::{ObjectiveChannel, ObjectiveScorer};
use crate::preposterior::{DecisionPrior, DecisionSignal, PreposteriorAnalysis};
use crate::result::{ConstraintViolation, RankedCandidate, ScoreEvaluation, ScoredDesignRanking};

/// Stream index of a ranking's shared CRN draws within [`StreamDomain::Design`].
const RANK_STREAM: u64 = 0xD351_0611;

/// Hard resource limits applied before scoring (violations are recorded, not silent).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct DesignConstraints {
    /// Maximum allowed cost amount (`None` = unbounded).
    pub max_cost: Option<f64>,
    /// Maximum sample-budget consumption (`None` = unbounded).
    pub max_sample_budget: Option<u64>,
}

/// Monte Carlo ranking configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct DesignRankConfig {
    /// Minimum MC batches before considering early stop.
    pub min_batches: u32,
    /// Maximum MC batches (each batch evaluates all active candidates once under shared CRN).
    pub max_batches: u32,
    /// Stop when the sequentially adjusted CI half-width of every top-3 adjacent pair
    /// difference is below this, or when that pair is separated by more than its
    /// adjusted half-width.
    pub rank_uncertainty_threshold: f64,
    /// Batch size (independent CRN replicates per adaptive step).
    pub batch_size: u32,
}

impl Default for DesignRankConfig {
    fn default() -> Self {
        Self { min_batches: 4, max_batches: 64, rank_uncertainty_threshold: 0.05, batch_size: 8 }
    }
}

impl DesignRankConfig {
    /// Reject a batch schedule that cannot draw anything or that draws more than the ranker
    /// allows.
    ///
    /// # Errors
    ///
    /// [`DesignError::Config`] for zero batches or zero batch size.
    /// [`DesignError::Resource`] for a schedule whose draws exceed the work limit of the active
    /// workflow (the finite default outside one).
    pub fn validate(&self) -> Result<(), DesignError> {
        if self.max_batches == 0 || self.batch_size == 0 {
            return Err(DesignError::Config("max_batches and batch_size must be > 0".into()));
        }
        let draws = u64::from(self.max_batches) * u64::from(self.batch_size);
        crate::error::charge_work(
            u128::from(draws),
            antecedent_core::numerical_admission::composition_work_limit(),
            "the batch schedule (batch_size * max_batches)",
        )
    }

    /// Charge the schedule against the context: one scored draw per active candidate, and
    /// the per-candidate draw store the schedule can grow to.
    fn admit_schedule(&self, active: usize, ctx: &ExecutionContext) -> Result<(), DesignError> {
        let draws = u128::from(self.max_batches) * u128::from(self.batch_size);
        let cells = draws.saturating_mul(active.max(1) as u128);
        crate::error::charge_work(
            cells,
            ctx.composition_work_limit(),
            "the ranking schedule (draws times active candidates)",
        )?;
        crate::error::admit_bytes(
            cells.saturating_mul(8),
            ctx.memory_limit_bytes(),
            "the ranking draw store",
        )
    }

    /// Batch counts at which the stopping rule is evaluated: every batch from
    /// `min_batches` through `max_batches`.
    fn n_looks(&self) -> u32 {
        let min = self.min_batches.max(1);
        let max = self.max_batches.max(min);
        max - min + 1
    }

    /// Two-sided critical value used at every look, for both the early-stop test and the
    /// reported `rank_uncertain` flag.
    ///
    /// Testing `gap ≥ 1.96·se` after every batch and stopping at the first success is
    /// optional stopping: with dozens of looks the chance that a truly tied pair ever
    /// crosses 1.96 is several times the nominal 5 %. Splitting the 5 % error budget
    /// evenly across the looks (Bonferroni, valid for any dependence between looks)
    /// gives `z = Φ⁻¹(1 − 0.025 / looks)`, which is `1.96` for a single look and ≈ 3.35
    /// for the default 61. The same constant labels the final ranking, so a pair
    /// published as separated is separated at the adjusted level.
    fn critical_value(&self) -> f64 {
        normal_ppf(1.0 - 0.025 / f64::from(self.n_looks()))
    }
}

/// Linear-Gaussian effect-width context for [`crate::DesignObjective::ReduceEffectPosteriorWidth`].
#[derive(Clone, Debug)]
pub struct EffectWidthContext {
    /// Current Gram `XᵀX` (row-major, `p×p`).
    pub xtx: Arc<[f64]>,
    /// Residual variance estimate σ².
    pub sigma2: f64,
    /// Index of the treatment coefficient in the design (for ATE SE).
    pub treatment_col: usize,
    /// Current sample size.
    pub n: u64,
    /// Optional Gram updates when measuring listed variables (from a design analysis).
    pub measure_columns: Option<Arc<[MeasureColumnSpec]>>,
    /// Optional post-intervention Gram / σ² / n from a simulated experiment design.
    pub intervention_design: Option<InterventionDesignEffect>,
    /// Optional per-environment Grams for [`CandidateDesign::ObserveEnvironment`] pooling.
    pub environment_grams: Option<Arc<[EnvironmentGramSpec]>>,
}

/// Gram contribution from observing an additional environment partition.
#[derive(Clone, Debug)]
pub struct EnvironmentGramSpec {
    /// Environment this Gram belongs to.
    pub environment: EnvironmentId,
    /// Environment-local Gram `XᵀX` (row-major, same `p` as baseline).
    pub xtx: Arc<[f64]>,
    /// Environment-local sample size.
    pub n: u64,
    /// Optional residual variance under this environment (`None` = keep baseline σ²).
    pub sigma2: Option<f64>,
}

/// Column that would be added to the OLS design matrix if a variable is measured.
#[derive(Clone, Debug)]
pub struct MeasureColumnSpec {
    /// Variable this column corresponds to.
    pub variable: VariableId,
    /// Cross-products with existing columns: length `p`, entry `j` is `x_new · x_j`.
    pub cross: Arc<[f64]>,
    /// `x_new · x_new`.
    pub self_dot: f64,
    /// Residual variance after including this column (`None` = keep current σ²).
    pub sigma2_after: Option<f64>,
}

/// Simulated post-intervention OLS design used for SE reduction under [`CandidateDesign::Intervene`].
#[derive(Clone, Debug)]
pub struct InterventionDesignEffect {
    /// Gram after the planned intervention design (row-major `p×p`, same `p` as baseline).
    pub xtx: Arc<[f64]>,
    /// Residual variance under the intervention design.
    pub sigma2: f64,
    /// Effective sample size under the intervention design.
    pub n: u64,
}

/// Per-model log-likelihood draws for [`crate::DesignObjective::DistinguishModels`].
///
/// `loglik[model_slot][draw]` — each requested model is looked up by its unique row id.
#[derive(Clone, Debug)]
pub struct ModelLoglikDraws {
    /// Model ids (order matches rows).
    pub models: Arc<[ModelId]>,
    /// Row-major log-likelihood matrix: `models.len() * n_draws`.
    pub loglik: Arc<[f64]>,
    /// Draws per model.
    pub n_draws: usize,
}

/// Decision problems plus the Bayesian model a candidate's data updates, for
/// [`crate::DesignObjective::ReduceDecisionRegret`] (problems keyed by [`crate::DecisionProblemId`]).
pub struct DecisionRegistry<A, O> {
    /// Problems keyed by raw id order (sparse holes allowed via Option).
    pub problems: Vec<Option<DecisionProblem<A, O>>>,
    /// Current belief about the decision state, shared by every problem.
    pub prior: DecisionPrior<O>,
    /// Sampling model of the data each candidate collects about the state.
    pub signal: Arc<dyn DecisionSignal<O>>,
}

/// Inputs shared across candidates for one ranking call.
#[allow(clippy::type_complexity, reason = "one-off tuple returned from a single private helper")]
pub struct DesignEvaluationContext<'a, A = (), O = ()> {
    /// Graph posterior ensemble (normalized preferred).
    pub graphs: &'a WeightedGraphSamples,
    /// Optional effect-width OLS context.
    pub effect_width: Option<&'a EffectWidthContext>,
    /// Optional model log-likelihood draws.
    pub model_loglik: Option<&'a ModelLoglikDraws>,
    /// Optional decision registry.
    pub decisions: Option<&'a DecisionRegistry<A, O>>,
    /// Query → variables that unlock identification when measured / intervened on.
    pub query_id_unlock: Option<&'a [(QueryId, Arc<[VariableId]>)]>,
    /// Query → environments that unlock identification when observed (multi-env ID).
    pub env_id_unlock: Option<&'a [(QueryId, Arc<[EnvironmentId]>)]>,
    /// Per-graph identification after intervention (length `graphs.n_samples`), from running an
    /// identifier on the mutilated / experimental graph. Required for Intervene candidates to
    /// gain identification mass beyond unlock-variable matches.
    pub identified_under_intervention: Option<&'a [GraphIdentFlag]>,
    /// Optional per-graph discrete features for EIG observation models. When `None`, graph keys
    /// are used as categorical labels (soft observation of which posterior atom is true).
    pub graph_features: Option<&'a [u32]>,
}

/// The candidates one scoring loop evaluates and, for decision objectives, their scorer.
struct ActiveScoring<'a, O> {
    /// Indexes of the candidates that passed the constraints.
    active: &'a [usize],
    decision: Option<&'a DecisionScoring<'a, O>>,
    /// Every active candidate is scored exactly, so its draws are all identical.
    all_exact: bool,
}

/// Per-draw scores of every active candidate (draw `i` is the same CRN replicate for all)
/// with the realized sample count, budget and early-stop flag.
struct ScoringRun {
    draws: Vec<Vec<f64>>,
    n_samples: u64,
    budget: MonteCarloBudget,
    early_stopped: bool,
}

/// Rank candidate designs under an objective with batched MC and CRN.
pub struct DesignRanker {
    /// Ranking config.
    pub config: DesignRankConfig,
    /// Hard constraints.
    pub constraints: DesignConstraints,
}

impl Default for DesignRanker {
    fn default() -> Self {
        Self::new()
    }
}

impl DesignRanker {
    /// Default ranker.
    #[must_use]
    pub fn new() -> Self {
        Self { config: DesignRankConfig::default(), constraints: DesignConstraints::default() }
    }

    /// Builder: constraints.
    #[must_use]
    pub fn with_constraints(mut self, constraints: DesignConstraints) -> Self {
        self.constraints = constraints;
        self
    }

    /// Builder: config.
    #[must_use]
    pub fn with_config(mut self, config: DesignRankConfig) -> Self {
        self.config = config;
        self
    }

    /// Rank candidates. Higher score is better for every objective (regret negated).
    ///
    /// # Errors
    ///
    /// Empty inputs or invalid config.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled DesignRanking route, which runs this kernel function with the same inputs"
    )]
    pub fn rank<S, A, O>(
        &self,
        objective: &S,
        candidates: &[CandidateDesign],
        ctx_eval: &DesignEvaluationContext<'_, A, O>,
        ctx: &ExecutionContext,
    ) -> Result<ScoredDesignRanking, DesignError>
    where
        S: ObjectiveScorer + Sync,
        A: Clone + Sync,
        O: Clone + Sync,
    {
        self.rank_kernel(objective, candidates, ctx_eval, ctx)
    }

    #[doc(hidden)]
    pub fn rank_kernel<S, A, O>(
        &self,
        objective: &S,
        candidates: &[CandidateDesign],
        ctx_eval: &DesignEvaluationContext<'_, A, O>,
        ctx: &ExecutionContext,
    ) -> Result<ScoredDesignRanking, DesignError>
    where
        S: ObjectiveScorer + Sync,
        A: Clone + Sync,
        O: Clone + Sync,
    {
        self.validate_rank_inputs(candidates, ctx_eval)?;
        objective.validate_context(ctx_eval)?;
        let analysis = prepare_decision(objective, ctx_eval)?;

        let (violations, active) = self.filter_active_candidates(candidates, analysis.as_ref());
        let decision = analysis
            .map(|analysis| DecisionScoring::new(analysis, candidates, &active))
            .transpose()?;
        let evaluations: Vec<ScoreEvaluation> = active
            .iter()
            .map(|&cand_i| {
                decision
                    .as_ref()
                    .map_or_else(|| objective.static_evaluation(), |d| d.evaluation(cand_i))
            })
            .collect();

        let z = self.config.critical_value();
        let run = self.run_mc_scoring_loop(
            objective,
            candidates,
            ctx_eval,
            ctx,
            &ActiveScoring {
                active: &active,
                decision: decision.as_ref(),
                // Exact objectives return the same value on every draw, so one is enough.
                all_exact: !evaluations.is_empty()
                    && evaluations.iter().all(|e| *e == ScoreEvaluation::Exact),
            },
            z,
        )?;

        Ok(Self::assemble_ranking(
            &active,
            run,
            &evaluations,
            candidates,
            violations,
            objective.implemented_functional(),
            z,
        ))
    }

    /// Reject empty/degenerate `rank()` inputs before any MC work runs.
    fn validate_rank_inputs<A, O>(
        &self,
        candidates: &[CandidateDesign],
        ctx_eval: &DesignEvaluationContext<'_, A, O>,
    ) -> Result<(), DesignError> {
        if candidates.is_empty() {
            return Err(DesignError::EmptyCandidates);
        }
        if ctx_eval.graphs.n_samples == 0 {
            return Err(DesignError::EmptyPosterior);
        }
        // The reliability channel uses the number of distinct targets. Repeating
        // a handle must not increase the information credited to the candidate.
        for candidate in candidates {
            let ids = match candidate {
                CandidateDesign::Measure(plan) => &plan.variables,
                CandidateDesign::Intervene(plan) => &plan.targets,
                CandidateDesign::ObserveEnvironment(_)
                | CandidateDesign::IncreaseSamplingRate(_) => continue,
            };
            if ids.len() > 1 && !crate::study_candidate::distinct(ids.as_ref()) {
                return Err(DesignError::Config("a ranking candidate repeats a variable".into()));
            }
        }
        self.validate_config()
    }

    /// Reject a batch schedule that cannot draw anything.
    pub(crate) fn validate_config(&self) -> Result<(), DesignError> {
        self.config.validate()
    }

    /// Split `candidates` into hard-constraint violations and the indices that remain
    /// active for MC scoring. Under a decision objective, a candidate the signal has
    /// no sample size for is recorded as unsupported rather than scored.
    fn filter_active_candidates<O>(
        &self,
        candidates: &[CandidateDesign],
        decision: Option<&PreposteriorAnalysis<'_, O>>,
    ) -> (Vec<ConstraintViolation>, Vec<usize>) {
        let mut violations = Vec::new();
        let mut active: Vec<usize> = Vec::new();
        for (i, c) in candidates.iter().enumerate() {
            if let Some(v) = self.check_constraints(i, c.cost()) {
                violations.push(v);
            } else if let Some(v) = decision.and_then(|d| unmapped_decision_candidate(i, c, d)) {
                violations.push(v);
            } else {
                active.push(i);
            }
        }
        (violations, active)
    }

    /// Adaptive batched Monte Carlo scoring loop with shared CRN draws across active
    /// candidates. Returns every candidate's per-draw scores (draw `i` is the same graph /
    /// decision replicate for all candidates, so pairwise differences are paired) alongside
    /// the realized sample count / budget / early-stop flag. When every active candidate is
    /// scored exactly (`all_exact`) a single draw is taken and reported as one sample.
    fn run_mc_scoring_loop<S, A, O>(
        &self,
        objective: &S,
        candidates: &[CandidateDesign],
        ctx_eval: &DesignEvaluationContext<'_, A, O>,
        ctx: &ExecutionContext,
        scoring: &ActiveScoring<'_, O>,
        z: f64,
    ) -> Result<ScoringRun, DesignError>
    where
        S: ObjectiveScorer + Sync,
        A: Clone + Sync,
        O: Clone + Sync,
    {
        let (active, decision, all_exact) = (scoring.active, scoring.decision, scoring.all_exact);
        self.config.admit_schedule(active.len(), ctx)?;
        // Per-candidate draw lists grow only under the Monte Carlo budget below.
        let mut draws: Vec<Vec<f64>> = vec![Vec::new(); active.len()];
        let mut n_samples: u64 = 0;
        let mut budget = MonteCarloBudget::default();
        let mut early_stopped = false;
        let mut rng = ctx.rng.stream_for(StreamDomain::Design, RANK_STREAM);
        // Per-ranking constants of the scoring channels, built once rather than per draw.
        let prepared = objective.prepare(ctx_eval);

        let min_batches = self.config.min_batches.max(1);
        let max_batches = self.config.max_batches.max(min_batches);
        let mut stats = RankDrawStats::new(active.len());
        // An objective whose expectation depends only on the candidate (the entropy channel)
        // is computed once per candidate and reported as exact.
        let entropy_gain: Option<Vec<f64>> = if active.is_empty() {
            None
        } else {
            active
                .iter()
                .map(|&cand_i| objective.exact_expectation(&prepared, &candidates[cand_i]))
                .collect()
        };

        for batch_i in 0..max_batches {
            if ctx.cancellation.is_cancelled() {
                return Err(DesignError::Cancelled);
            }
            let batch_size = if all_exact { 1 } else { self.config.batch_size };
            for _ in 0..batch_size {
                // Shared CRN draw index into the graph posterior.
                let g_idx = sample_categorical(&mut rng, &ctx_eval.graphs.weights)
                    .ok_or(DesignError::EmptyPosterior)?;
                let replicate: Vec<f64> = if let Some(gains) = &entropy_gain {
                    gains.clone()
                } else if let Some(d) = decision {
                    // Decision replicates share one seed, so every candidate sees the
                    // same sampled state and noise. `map_indexed` only changes which
                    // thread scores a candidate; the seed does not.
                    let crn_seed = rng.next_u64();
                    ctx.map_indexed(active.len(), |slot, _ctx| {
                        let mut log_lik = Vec::new();
                        let mut weights = Vec::new();
                        d.score(active[slot], crn_seed, &mut log_lik, &mut weights)
                    })?
                } else {
                    // Non-decision scores that consume randomness (model distinction)
                    // each open a fresh generator from this seed. Sharing the outer
                    // generator coupled candidates by how many draws the previous
                    // candidate happened to take.
                    let draw_seed = rng.next_u64();
                    ctx.map_indexed(active.len(), |slot, _ctx| {
                        let mut local = CausalRng::from_seed(draw_seed);
                        objective.score(
                            &prepared,
                            &candidates[active[slot]],
                            ctx_eval,
                            g_idx,
                            &mut local,
                        )
                    })?
                };
                for (slot, score) in replicate.iter().enumerate() {
                    draws[slot].push(*score);
                    budget.evaluations += 1;
                }
                stats.push(&replicate);
                n_samples += 1;
                budget.samples = n_samples;
            }

            if all_exact {
                // One exact draw has no variance. Repeating it is the paired standard
                // error of zero the stopping test would see at any count >= 2.
                if let Some(last) = draws.first().map(|d| {
                    let n = d.len();
                    (0..active.len()).map(|slot| draws[slot][n - 1]).collect::<Vec<_>>()
                }) {
                    stats.push(&last);
                }
                early_stopped = stats.uncertainty_ok(z, self.config.rank_uncertainty_threshold);
                break;
            }
            if batch_i + 1 >= min_batches
                && stats.uncertainty_ok(z, self.config.rank_uncertainty_threshold)
            {
                early_stopped = true;
                break;
            }
        }
        if ctx.cancellation.is_cancelled() {
            return Err(DesignError::Cancelled);
        }

        Ok(ScoringRun { draws, n_samples, budget, early_stopped })
    }

    /// The score [`Self::rank`] assigns one candidate under a decision objective, computed
    /// from an analysis the caller already prepared.
    ///
    /// Draws the same CRN stream and takes the same adaptive batches as a one-candidate
    /// `rank` over a single-graph posterior, so the numbers are identical; it only skips
    /// the graph-posterior scaffolding and the second preparation of the analysis.
    ///
    /// Returns `None` when the signal declares no sample size for the candidate. The caller
    /// has run [`Self::validate_config`].
    ///
    /// # Errors
    ///
    /// A failing signal likelihood.
    #[cfg(test)]
    pub(crate) fn score_decision_candidate<O>(
        &self,
        analysis: &PreposteriorAnalysis<'_, O>,
        candidate: &CandidateDesign,
        ctx: &ExecutionContext,
    ) -> Result<Option<DecisionCandidateScore>, DesignError> {
        let Some(n) = analysis.signal().sample_size(candidate) else {
            return Ok(None);
        };
        if ctx.cancellation.is_cancelled() {
            return Err(DesignError::Cancelled);
        }
        if let Some(exact) = analysis.exact_evsi(n)? {
            return Ok(Some(DecisionCandidateScore {
                score: exact,
                evaluation: ScoreEvaluation::Exact,
                stderr: 0.0,
                samples: 1,
            }));
        }
        let mut rng = ctx.rng.stream_for(StreamDomain::Design, RANK_STREAM);
        let min_batches = self.config.min_batches.max(1);
        let max_batches = self.config.max_batches.max(min_batches);
        let mut acc = Welford::new();
        let mut log_lik = Vec::new();
        let mut weights = Vec::new();
        for batch_i in 0..max_batches {
            if ctx.cancellation.is_cancelled() {
                return Err(DesignError::Cancelled);
            }
            for _ in 0..self.config.batch_size {
                // One posterior graph: the categorical draw still advances the stream.
                sample_categorical(&mut rng, &[1.0]).ok_or(DesignError::EmptyPosterior)?;
                let crn_seed = rng.next_u64();
                acc.push(analysis.draw_evsi_replicate(
                    n,
                    &mut CausalRng::from_seed(crn_seed),
                    &mut log_lik,
                    &mut weights,
                )?);
            }
            if ctx.cancellation.is_cancelled() {
                return Err(DesignError::Cancelled);
            }
            // A single candidate has no pair to resolve: the stopping test passes as soon
            // as the minimum batches are in.
            if batch_i + 1 >= min_batches {
                break;
            }
        }
        Ok(Some(DecisionCandidateScore {
            score: acc.mean(),
            evaluation: ScoreEvaluation::MonteCarlo,
            stderr: acc.stderr_of_mean(),
            samples: acc.count(),
        }))
    }

    /// Turn per-candidate draws into a sorted, CI-annotated [`ScoredDesignRanking`].
    ///
    /// `rank_uncertain` compares each candidate with the next-ranked one through the
    /// *paired* difference of their draws (shared-CRN replicates) at the sequentially
    /// adjusted critical value `z`; a gap of exactly zero is a tie and is always uncertain.
    fn assemble_ranking(
        active: &[usize],
        run: ScoringRun,
        evaluations: &[ScoreEvaluation],
        candidates: &[CandidateDesign],
        violations: Vec<ConstraintViolation>,
        implemented_functional: &'static str,
        z: f64,
    ) -> ScoredDesignRanking {
        let ScoringRun { draws, n_samples, budget, early_stopped } = run;
        // (candidate index, mean, error, evaluation, slot)
        let mut scored: Vec<(usize, f64, MonteCarloError, ScoreEvaluation, usize)> = active
            .iter()
            .enumerate()
            .map(|(slot, &cand_i)| {
                let mut acc = Welford::new();
                draws[slot].iter().for_each(|&x| acc.push(x));
                let mean = if n_samples > 0 { acc.mean() } else { 0.0 };
                let stderr = match evaluations[slot] {
                    ScoreEvaluation::Exact => 0.0,
                    ScoreEvaluation::MonteCarlo => acc.stderr_of_mean(),
                };
                let err = MonteCarloError { stderr, samples: n_samples };
                (cand_i, mean, err, evaluations[slot], slot)
            })
            .collect();

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

        let mut ranked = Vec::with_capacity(scored.len());
        for (rank, (cand_i, score, mc, evaluation, slot)) in scored.iter().enumerate() {
            let uncertain = scored.get(rank + 1).is_some_and(|next| {
                let exact_pair = matches!(
                    (evaluation, next.3),
                    (ScoreEvaluation::Exact, ScoreEvaluation::Exact)
                );
                let (gap, se) = paired_difference(&draws[*slot], &draws[next.4]);
                let se = if exact_pair { 0.0 } else { se };
                gap.abs() <= z * se
            });
            ranked.push(RankedCandidate {
                candidate_index: *cand_i,
                candidate: candidates[*cand_i].clone(),
                score: *score,
                monte_carlo: *mc,
                rank,
                rank_uncertain: uncertain,
                implemented_functional: Arc::from(implemented_functional),
                evaluation: *evaluation,
            });
        }

        ScoredDesignRanking {
            ranked: Arc::from(ranked),
            violations: Arc::from(violations),
            budget,
            early_stopped,
        }
    }

    fn check_constraints(&self, index: usize, cost: DesignCost) -> Option<ConstraintViolation> {
        if let Some(max) = self.constraints.max_cost
            && cost.amount > max
        {
            return Some(ConstraintViolation {
                candidate_index: index,
                constraint: Arc::from("max_cost"),
                detail: Arc::from(format!("cost {} exceeds max_cost {max}", cost.amount)),
            });
        }
        if let Some(max) = self.constraints.max_sample_budget
            && cost.sample_budget > max
        {
            return Some(ConstraintViolation {
                candidate_index: index,
                constraint: Arc::from("max_sample_budget"),
                detail: Arc::from(format!(
                    "sample_budget {} exceeds max {max}",
                    cost.sample_budget
                )),
            });
        }
        None
    }
}

/// Mean and standard error of the paired difference `a_i − b_i` (Welford, so the
/// error does not degrade when the scores are large relative to their spread).
fn paired_difference(a: &[f64], b: &[f64]) -> (f64, f64) {
    let mut acc = Welford::new();
    for (x, y) in a.iter().zip(b) {
        acc.push(x - y);
    }
    (acc.mean(), acc.stderr_of_mean())
}

/// Sequential stopping test on the current per-candidate draws.
///
/// The top three candidates by mean are compared pairwise-adjacent, each through the
/// standard error of its paired difference. Early stopping is acceptable for a pair when
/// its half-width `z·se` is already within `threshold`, or when the pair is separated by
/// more than `z·se`; a tie whose half-width is still above the threshold is unresolved.
/// `z` must be the look-adjusted critical value (see `DesignRankConfig::critical_value`),
/// never the fixed-sample 1.96, because this test is repeated after every batch.
#[cfg(test)]
fn rank_uncertainty_ok(draws: &[Vec<f64>], z: f64, threshold: f64) -> bool {
    let n = draws.first().map_or(0, Vec::len);
    if draws.len() < 2 || n == 0 {
        return true;
    }
    let mut stats = RankDrawStats::new(draws.len());
    for t in 0..n {
        let replicate: Vec<f64> = draws.iter().map(|d| d[t]).collect();
        stats.push(&replicate);
    }
    stats.uncertainty_ok(z, threshold)
}

/// Running means and paired differences for the sequential stopping test.
///
/// Each replicate is pushed once. Rebuilding a Welford over the whole history after
/// every batch made the test quadratic in the number of batches; these accumulators
/// are the same one-pass updates, so the stop decision matches.
struct RankDrawStats {
    means: Vec<Welford>,
    /// `pairs[i][j - i - 1]` is the Welford of `score_i - score_j` for `j > i`.
    pairs: Vec<Vec<Welford>>,
}

impl RankDrawStats {
    fn new(k: usize) -> Self {
        Self {
            means: vec![Welford::new(); k],
            pairs: (0..k).map(|i| vec![Welford::new(); k - i - 1]).collect(),
        }
    }

    fn push(&mut self, scores: &[f64]) {
        for (i, &score) in scores.iter().enumerate() {
            self.means[i].push(score);
        }
        for i in 0..scores.len() {
            for j in (i + 1)..scores.len() {
                self.pairs[i][j - i - 1].push(scores[i] - scores[j]);
            }
        }
    }

    fn uncertainty_ok(&self, z: f64, threshold: f64) -> bool {
        let k = self.means.len();
        if k < 2 || self.means.first().map_or(0, Welford::count) == 0 {
            return true;
        }
        let mut order: Vec<usize> = (0..k).collect();
        order
            .sort_by(|a, b| self.means[*b].mean().total_cmp(&self.means[*a].mean()).then(a.cmp(b)));
        let top = order.len().min(3);
        for i in 0..top.saturating_sub(1) {
            let (gap, se) = self.paired(order[i], order[i + 1]);
            let half_width = z * se;
            if half_width > threshold && gap.abs() <= half_width {
                return false;
            }
        }
        true
    }

    /// Mean and standard error of `score_a - score_b`.
    fn paired(&self, a: usize, b: usize) -> (f64, f64) {
        let (lo, hi, sign) = if a < b { (a, b, 1.0) } else { (b, a, -1.0) };
        let acc = &self.pairs[lo][hi - lo - 1];
        (sign * acc.mean(), acc.stderr_of_mean())
    }
}

/// Ranking-invariant precomputation for the per-draw scoring channels, built once per
/// `rank()` call instead of once per draw per candidate.
pub struct ScoringChannels {
    entropy: Option<EntropyChannel>,
    /// `(row_i, row_j)` of every requested model pair present in the log-likelihood table.
    model_pairs: Vec<(usize, usize)>,
    /// Gram side and standard error of the baseline treatment coefficient, which every
    /// candidate's reduction is measured against.
    effect_width_baseline: Option<(usize, f64)>,
}

impl ScoringChannels {
    /// The constants of `channel` over `ctx`, built once per ranking.
    pub(crate) fn new<A, O>(
        channel: ObjectiveChannel<'_>,
        ctx: &DesignEvaluationContext<'_, A, O>,
    ) -> Self {
        match channel {
            ObjectiveChannel::GraphEntropy => Self {
                entropy: EntropyChannel::new(ctx.graphs, ctx.graph_features),
                model_pairs: Vec::new(),
                effect_width_baseline: None,
            },
            ObjectiveChannel::ModelDistinction { models } => Self {
                entropy: None,
                model_pairs: ctx
                    .model_loglik
                    .map_or_else(Vec::new, |ll| model_pair_rows(ll, models)),
                effect_width_baseline: None,
            },
            ObjectiveChannel::EffectWidth { .. } => Self {
                entropy: None,
                model_pairs: Vec::new(),
                // A baseline that cannot be solved was refused by `validate_objective_context`.
                effect_width_baseline: ctx
                    .effect_width
                    .and_then(|ew| baseline_treatment_se(ew).ok()),
            },
            _ => Self { entropy: None, model_pairs: Vec::new(), effect_width_baseline: None },
        }
    }

    /// The channel's exact expectation for `candidate` when it does not depend on the draw.
    pub(crate) fn exact_expectation(&self, candidate: &CandidateDesign) -> Option<f64> {
        self.entropy.as_ref().map(|channel| channel.exact_gain(observation_reliability(candidate)))
    }
}

/// Reject malformed per-objective context before any MC work runs. A context that cannot
/// be evaluated is an error, never a silently "exact" zero score.
pub(crate) fn validate_channel_context<A, O>(
    channel: ObjectiveChannel<'_>,
    ctx: &DesignEvaluationContext<'_, A, O>,
) -> Result<(), DesignError> {
    let n = ctx.graphs.n_samples;
    match channel {
        ObjectiveChannel::GraphEntropy => {
            if let Some(features) = ctx.graph_features
                && features.len() != n
            {
                return Err(DesignError::Shape(format!(
                    "graph_features length {} != graph posterior size {n}",
                    features.len()
                )));
            }
        }
        ObjectiveChannel::Identification { .. } => {
            if let Some(flags) = ctx.identified_under_intervention
                && flags.len() != n
            {
                return Err(DesignError::Shape(format!(
                    "identified_under_intervention length {} != graph posterior size {n}",
                    flags.len()
                )));
            }
        }
        ObjectiveChannel::EffectWidth { .. } => {
            let Some(ew) = ctx.effect_width else {
                return Err(DesignError::Config(
                    "ReduceEffectPosteriorWidth requires effect_width context".into(),
                ));
            };
            baseline_treatment_se(ew)?;
        }
        ObjectiveChannel::ModelDistinction { models } => {
            let Some(ll) = ctx.model_loglik else {
                return Err(DesignError::Config(
                    "DistinguishModels requires model_loglik context".into(),
                ));
            };
            if models.len() < 2 || ll.n_draws == 0 {
                return Err(DesignError::Config(
                    "DistinguishModels needs at least two models and one likelihood draw".into(),
                ));
            }
            if !crate::study_candidate::distinct(ll.models.as_ref()) {
                return Err(DesignError::Config("model_loglik has repeated model rows".into()));
            }
            if ll.loglik.len() != ll.models.len().saturating_mul(ll.n_draws) {
                return Err(DesignError::Shape(format!(
                    "model_loglik has {} values, expected {} models × {} draws",
                    ll.loglik.len(),
                    ll.models.len(),
                    ll.n_draws
                )));
            }
            // A requested model without a table row would silently drop its pairs from the
            // average (or score zero), and a repeated id would add a zero gap pair.
            for (i, model) in models.iter().enumerate() {
                if !ll.models.contains(model) {
                    return Err(DesignError::Config(format!(
                        "DistinguishModels model {model:?} has no row in model_loglik"
                    )));
                }
                if models[..i].contains(model) {
                    return Err(DesignError::Config(format!(
                        "DistinguishModels model {model:?} is listed more than once"
                    )));
                }
            }
            if ll.loglik.iter().any(|v| !v.is_finite()) {
                return Err(DesignError::Config(
                    "model_loglik contains a non-finite log-likelihood".into(),
                ));
            }
        }
        ObjectiveChannel::Decision { .. } => {}
    }
    Ok(())
}

pub(crate) fn score_channel<A, O>(
    channel: ObjectiveChannel<'_>,
    candidate: &CandidateDesign,
    ctx: &DesignEvaluationContext<'_, A, O>,
    channels: &ScoringChannels,
    graph_idx: usize,
    rng: &mut CausalRng,
) -> Result<f64, DesignError>
where
    A: Clone,
    O: Clone,
{
    match channel {
        ObjectiveChannel::GraphEntropy => {
            Ok(channels.entropy.as_ref().map_or(0.0, |c| c.draw(candidate, graph_idx, rng)))
        }
        ObjectiveChannel::Identification { query } => Ok(id_prob_gain(candidate, ctx, query)),
        ObjectiveChannel::EffectWidth { .. } => {
            let Some(ew) = ctx.effect_width else {
                return Err(DesignError::Config(
                    "ReduceEffectPosteriorWidth requires effect_width context".into(),
                ));
            };
            match channels.effect_width_baseline {
                Some(baseline) => effect_width_reduction_from(candidate, ew, baseline),
                None => effect_width_reduction(candidate, ew),
            }
        }
        ObjectiveChannel::ModelDistinction { models } => {
            let Some(ll) = ctx.model_loglik else {
                return Err(DesignError::Config(
                    "DistinguishModels requires model_loglik context".into(),
                ));
            };
            Ok(model_distinguish_score(candidate, ll, models.len(), &channels.model_pairs, rng))
        }
        ObjectiveChannel::Decision { .. } => Err(DesignError::Config(
            "ReduceDecisionRegret is scored through its prepared preposterior analysis".into(),
        )),
    }
}

/// Deterministic observation reliability for the discrete graph-feature channel.
///
/// This is `1 − exp(−c · k)` (or a sample-size saturating map), not a likelihood
/// `p(y | G, design)`. Scores that call this are heuristic channel entropy, not EIG.
///
/// Each map is zero at zero design amount and non-decreasing in the amount, and the
/// channel is uninformative at reliability 0, so the entropy score is monotone in the
/// design amount.
fn observation_reliability(candidate: &CandidateDesign) -> f64 {
    // Lower bound is 0, not a positive floor: clamping a no-op up to 0.05 made
    // zero-information designs score like weakly informative ones (attr-design-state-5).
    match candidate {
        CandidateDesign::Measure(p) => {
            let k = p.variables.len() as f64;
            (1.0 - (-0.75 * k).exp()).clamp(0.0, 0.99)
        }
        CandidateDesign::Intervene(p) => {
            let k = p.targets.len() as f64;
            (1.0 - (-k).exp()).clamp(0.0, 0.99)
        }
        CandidateDesign::ObserveEnvironment(p) => {
            let n = p.additional_rows as f64;
            (1.0 - (1.0 + n / 50.0).recip()).clamp(0.0, 0.95)
        }
        CandidateDesign::IncreaseSamplingRate(p) => {
            let n = p.additional_samples as f64;
            (1.0 - (1.0 + n / 50.0).recip()).clamp(0.0, 0.95)
        }
    }
}

/// Identification-mass gain of a candidate. `identified_under_intervention`, when present,
/// has already been checked against the posterior size by [`validate_channel_context`].
fn id_prob_gain<A, O>(
    candidate: &CandidateDesign,
    ctx: &DesignEvaluationContext<'_, A, O>,
    query: QueryId,
) -> f64 {
    let baseline = ctx.graphs.identified_mass() / ctx.graphs.total_weight().max(1e-15);
    let unlock = ctx
        .query_id_unlock
        .and_then(|m| m.iter().find(|(q, _)| *q == query).map(|(_, v)| v.as_ref()))
        .unwrap_or(&[]);
    let env_unlock = ctx
        .env_id_unlock
        .and_then(|m| m.iter().find(|(q, _)| *q == query).map(|(_, v)| v.as_ref()))
        .unwrap_or(&[]);

    let intervene_flags = ctx.identified_under_intervention;

    let mut identified = 0.0;
    let mut total = 0.0;
    for i in 0..ctx.graphs.n_samples {
        let w = ctx.graphs.weights[i];
        total += w;
        let mut is_id = ctx.graphs.identified[i] == GraphIdentFlag::Identified;
        if !is_id {
            is_id = candidate_unlocks(candidate, unlock, env_unlock);
        }
        if !is_id
            && let CandidateDesign::Intervene(_) = candidate
            && let Some(flags) = intervene_flags
        {
            is_id = flags[i] == GraphIdentFlag::Identified;
        }
        if is_id {
            identified += w;
        }
    }
    let post = identified / total.max(1e-15);
    post - baseline
}

fn candidate_unlocks(
    candidate: &CandidateDesign,
    unlock: &[VariableId],
    env_unlock: &[EnvironmentId],
) -> bool {
    match candidate {
        CandidateDesign::Measure(p) => {
            !unlock.is_empty() && p.variables.iter().any(|v| unlock.contains(v))
        }
        CandidateDesign::Intervene(p) => {
            !unlock.is_empty() && p.targets.iter().any(|v| unlock.contains(v))
        }
        CandidateDesign::ObserveEnvironment(p) => {
            !env_unlock.is_empty() && env_unlock.contains(&p.environment)
        }
        CandidateDesign::IncreaseSamplingRate(_) => false,
    }
}

/// Prepare the preposterior analysis for [`crate::DesignObjective::ReduceDecisionRegret`]
/// (utilities and admissibility evaluated once per ranking).
fn prepare_decision<'a, S: ObjectiveScorer, A, O>(
    objective: &S,
    ctx: &DesignEvaluationContext<'a, A, O>,
) -> Result<Option<PreposteriorAnalysis<'a, O>>, DesignError> {
    let ObjectiveChannel::Decision { decision } = objective.channel() else {
        return Ok(None);
    };
    let Some(registry) = ctx.decisions else {
        return Err(DesignError::Config("ReduceDecisionRegret requires decisions context".into()));
    };
    let Some(Some(problem)) = registry.problems.get(decision.raw() as usize) else {
        return Err(DesignError::Config(format!("decision problem {decision} is not registered")));
    };
    PreposteriorAnalysis::new(problem, &registry.prior, registry.signal.as_ref()).map(Some)
}

fn unmapped_decision_candidate<O>(
    index: usize,
    candidate: &CandidateDesign,
    analysis: &PreposteriorAnalysis<'_, O>,
) -> Option<ConstraintViolation> {
    let signal = analysis.signal();
    signal.sample_size(candidate).is_none().then(|| ConstraintViolation {
        candidate_index: index,
        constraint: Arc::from("unsupported_candidate"),
        detail: Arc::from(format!(
            "decision signal `{}` declares no sample size for this candidate",
            signal.name()
        )),
    })
}

/// One candidate's decision-objective score (see
/// [`DesignRanker::score_decision_candidate`]).
#[cfg(test)]
pub(crate) struct DecisionCandidateScore {
    pub score: f64,
    pub evaluation: ScoreEvaluation,
    pub stderr: f64,
    /// Monte Carlo replicates drawn (one for an exact score).
    pub samples: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::candidate::{
        DesignCost, EnvironmentPlan, ExperimentPlan, MeasurementPlan, SamplingPlan,
    };
    use crate::decision::{DecisionConstraint, DecisionProblemId, Utility};
    use crate::objective::DesignObjective;
    use antecedent_core::{CausalRng, EnvironmentId, VariableId};
    use antecedent_prob::GraphIdentFlag;

    fn toy_graphs() -> WeightedGraphSamples {
        WeightedGraphSamples::new(
            vec![0.5, 0.3, 0.2],
            vec![
                GraphIdentFlag::Identified,
                GraphIdentFlag::Unidentified,
                GraphIdentFlag::Unidentified,
            ],
            vec![10, 20, 30],
        )
        .expect("graphs")
    }

    /// A mismatched soft observation can raise posterior entropy; the draw
    /// must keep the signed reduction rather than clipping at zero.
    #[test]
    fn entropy_channel_preserves_all_graph_key_bits() {
        let graphs = WeightedGraphSamples::new(
            vec![0.5, 0.5],
            vec![GraphIdentFlag::Identified; 2],
            vec![1, (1u64 << 32) + 1],
        )
        .unwrap();
        let candidate = CandidateDesign::Measure(MeasurementPlan {
            variables: Arc::from([VariableId::from_raw(2)]),
            cost: DesignCost::zero(),
            tag: 20,
        });
        let mut implicit_rng = CausalRng::from_seed(13);
        let mut explicit_rng = implicit_rng.clone();
        let implicit = eig_graph_entropy(&candidate, &graphs, 0, None, &mut implicit_rng);
        let explicit = eig_graph_entropy(&candidate, &graphs, 0, Some(&[0, 1]), &mut explicit_rng);
        assert!(explicit > 0.0);
        assert!((implicit - explicit).abs() < 1e-12);
    }

    #[test]
    fn eig_draw_keeps_negative_entropy_reduction() {
        // A dominant graph observed as its rival moves the posterior toward uniform.
        let graphs = WeightedGraphSamples::new(
            vec![0.8, 0.2],
            vec![GraphIdentFlag::Unidentified; 2],
            vec![10, 20],
        )
        .expect("graphs");
        let features = [0_u32, 1];
        let candidate = CandidateDesign::ObserveEnvironment(EnvironmentPlan {
            environment: EnvironmentId::from_raw(0),
            additional_rows: 50, // reliability = 0.5
            cost: DesignCost::zero(),
            tag: 50,
        });
        let mut rng = CausalRng::from_seed(20_260_725);
        let mut saw_negative = false;
        for _ in 0..20_000 {
            let graph_idx = (rng.next_u64() as usize) % graphs.n_samples;
            let delta =
                eig_graph_entropy(&candidate, &graphs, graph_idx, Some(&features), &mut rng);
            assert!(delta.is_finite());
            if delta < -1e-15 {
                saw_negative = true;
                break;
            }
        }
        assert!(
            saw_negative,
            "expected a negative signed entropy reduction under the soft channel"
        );
    }

    #[test]
    fn ranks_measurement_above_noop_sampling_for_entropy() {
        let graphs = toy_graphs();
        // additional_samples = 0 is a true no-op (raw reliability 0). The old
        // clamp(0.05, …) floored it, so a no-op scored like weakly informative
        // sampling; the previous sorted[0] >= sorted[1] check could never fail.
        let noop = CandidateDesign::IncreaseSamplingRate(SamplingPlan {
            additional_samples: 0,
            cost: DesignCost::zero(),
            tag: 1,
        });
        let measure = CandidateDesign::Measure(MeasurementPlan {
            variables: Arc::from([VariableId::from_raw(2)]),
            cost: DesignCost::zero(),
            tag: 20,
        });
        let mut rng = CausalRng::from_seed(20_260_921);
        let n_draw = 4_000;
        let mut sum_noop = 0.0;
        let mut sum_measure = 0.0;
        for _ in 0..n_draw {
            let g = (rng.next_u64() as usize) % graphs.n_samples;
            sum_noop += eig_graph_entropy(&noop, &graphs, g, None, &mut rng);
            sum_measure += eig_graph_entropy(&measure, &graphs, g, None, &mut rng);
        }
        let mean_noop = sum_noop / f64::from(n_draw);
        let mean_measure = sum_measure / f64::from(n_draw);
        assert!(
            mean_noop.abs() < 1e-12,
            "no-op must score zero information under the entropy channel, got {mean_noop}"
        );
        assert!(
            mean_measure > mean_noop,
            "measure ({mean_measure}) must strictly beat no-op ({mean_noop})"
        );

        let candidates = vec![noop, measure];
        let ranker = DesignRanker::new().with_config(DesignRankConfig {
            min_batches: 8,
            max_batches: 32,
            batch_size: 8,
            rank_uncertainty_threshold: 0.05,
        });
        let ctx = ExecutionContext::for_tests(7);
        let eval = DesignEvaluationContext::<(), ()> {
            graphs: &graphs,
            effect_width: None,
            model_loglik: None,
            decisions: None,
            query_id_unlock: None,
            env_id_unlock: None,
            identified_under_intervention: None,
            graph_features: None,
        };
        let ranking = ranker
            .rank_kernel(&DesignObjective::ReduceGraphEntropy, &candidates, &eval, &ctx)
            .expect("rank");
        assert_eq!(ranking.ranked.len(), 2);
        assert_eq!(ranking.ranked[0].candidate.tag(), 20);
        assert!(ranking.ranked[0].score > ranking.ranked[1].score);
        assert!(ranking.ranked[1].score.abs() < 1e-12);
    }

    #[test]
    fn the_draw_schedule_is_governed_by_the_context_work_limit() {
        let config =
            DesignRankConfig { max_batches: 4_000_000, batch_size: 4, ..Default::default() };
        // Above the former fixed ceiling, within the default work limit.
        config.validate().expect("a large schedule is admitted at the default limit");
        let small = ExecutionContext::for_tests(7).with_composition_work_limit(100);
        let error = config.admit_schedule(2, &small).expect_err("refused under a small limit");
        assert!(matches!(error, DesignError::Resource(_)), "{error}");
        let tight = ExecutionContext::for_tests(7).with_memory_limit(Some(64));
        let error = DesignRankConfig::default()
            .admit_schedule(2, &tight)
            .expect_err("refused under a small memory limit");
        assert!(matches!(error, DesignError::Resource(_)), "{error}");
    }

    /// A no-op (zero additional samples) and a measurement of one variable.
    fn noop_and_measure() -> (CandidateDesign, CandidateDesign) {
        let noop = CandidateDesign::IncreaseSamplingRate(SamplingPlan {
            additional_samples: 0,
            cost: DesignCost::zero(),
            tag: 1,
        });
        let measure = CandidateDesign::Measure(MeasurementPlan {
            variables: Arc::from([VariableId::from_raw(2)]),
            cost: DesignCost::zero(),
            tag: 20,
        });
        (noop, measure)
    }

    #[test]
    fn a_noop_scores_zero_entropy_information_and_a_measurement_scores_more() {
        let graphs = toy_graphs();
        let (noop, measure) = noop_and_measure();
        let mut rng = CausalRng::from_seed(20_260_921);
        let n_draw = 4_000;
        let mut sum_noop = 0.0;
        let mut sum_measure = 0.0;
        for _ in 0..n_draw {
            let g = (rng.next_u64() as usize) % graphs.n_samples;
            sum_noop += eig_graph_entropy(&noop, &graphs, g, None, &mut rng);
            sum_measure += eig_graph_entropy(&measure, &graphs, g, None, &mut rng);
        }
        let mean_noop = sum_noop / f64::from(n_draw);
        let mean_measure = sum_measure / f64::from(n_draw);
        assert!(
            mean_noop.abs() < 1e-12,
            "no-op must score zero information under the entropy channel, got {mean_noop}"
        );
        assert!(
            mean_measure > mean_noop,
            "measure ({mean_measure}) must strictly beat no-op ({mean_noop})"
        );
    }

    #[test]
    fn ranking_places_a_measurement_above_a_noop_for_graph_entropy() {
        let graphs = toy_graphs();
        let (noop, measure) = noop_and_measure();
        let candidates = vec![noop, measure];
        let ranker = DesignRanker::new().with_config(DesignRankConfig {
            min_batches: 8,
            max_batches: 32,
            batch_size: 8,
            rank_uncertainty_threshold: 0.05,
        });
        let ctx = ExecutionContext::for_tests(7);
        let eval = DesignEvaluationContext::<(), ()> {
            graphs: &graphs,
            effect_width: None,
            model_loglik: None,
            decisions: None,
            query_id_unlock: None,
            env_id_unlock: None,
            identified_under_intervention: None,
            graph_features: None,
        };
        let ranking = ranker
            .rank_kernel(&DesignObjective::ReduceGraphEntropy, &candidates, &eval, &ctx)
            .expect("rank");
        assert_eq!(ranking.ranked.len(), 2);
        assert_eq!(ranking.ranked[0].candidate.tag(), 20);
        assert!(ranking.ranked[0].score > ranking.ranked[1].score);
        assert!(ranking.ranked[1].score.abs() < 1e-12);
    }

    #[test]
    fn records_cost_violations_without_silent_drop() {
        let graphs = toy_graphs();
        let candidates = vec![CandidateDesign::Measure(MeasurementPlan {
            variables: Arc::from([VariableId::from_raw(0)]),
            cost: DesignCost { amount: 100.0, sample_budget: 0 },
            tag: 1,
        })];
        let ranker = DesignRanker::new()
            .with_constraints(DesignConstraints { max_cost: Some(10.0), max_sample_budget: None });
        let ctx = ExecutionContext::for_tests(1);
        let eval = DesignEvaluationContext::<(), ()> {
            graphs: &graphs,
            effect_width: None,
            model_loglik: None,
            decisions: None,
            query_id_unlock: None,
            env_id_unlock: None,
            identified_under_intervention: None,
            graph_features: None,
        };
        let ranking = ranker
            .rank_kernel(&DesignObjective::ReduceGraphEntropy, &candidates, &eval, &ctx)
            .expect("rank");
        assert_eq!(ranking.violations.len(), 1);
        assert!(ranking.ranked.is_empty());
        assert_eq!(ranking.violations[0].constraint.as_ref(), "max_cost");
    }

    #[test]
    fn identification_prob_increases_when_measuring_unlock_var() {
        let graphs = toy_graphs();
        let q = QueryId::from_raw(0);
        let unlock = [(q, Arc::from([VariableId::from_raw(3)]))];
        let candidates = vec![CandidateDesign::Measure(MeasurementPlan {
            variables: Arc::from([VariableId::from_raw(3)]),
            cost: DesignCost::zero(),
            tag: 1,
        })];
        let ranker = DesignRanker::new().with_config(DesignRankConfig {
            min_batches: 2,
            max_batches: 4,
            batch_size: 4,
            rank_uncertainty_threshold: 1.0,
        });
        let ctx = ExecutionContext::for_tests(3);
        let eval = DesignEvaluationContext::<(), ()> {
            graphs: &graphs,
            effect_width: None,
            model_loglik: None,
            decisions: None,
            query_id_unlock: Some(&unlock),
            env_id_unlock: None,
            identified_under_intervention: None,
            graph_features: None,
        };
        let ranking = ranker
            .rank_kernel(
                &DesignObjective::IncreaseIdentificationProbability { query: q },
                &candidates,
                &eval,
                &ctx,
            )
            .expect("rank");
        assert!(ranking.ranked[0].score > 0.0);
    }

    #[test]
    fn intervene_without_identifier_flags_does_not_fabricate_id() {
        let graphs = toy_graphs();
        let q = QueryId::from_raw(0);
        let candidates = vec![CandidateDesign::Intervene(ExperimentPlan {
            targets: Arc::from([VariableId::from_raw(0)]),
            cost: DesignCost::zero(),
            tag: 1,
        })];
        let ranker = DesignRanker::new().with_config(DesignRankConfig {
            min_batches: 2,
            max_batches: 4,
            batch_size: 4,
            rank_uncertainty_threshold: 1.0,
        });
        let ctx = ExecutionContext::for_tests(3);
        let eval = DesignEvaluationContext::<(), ()> {
            graphs: &graphs,
            effect_width: None,
            model_loglik: None,
            decisions: None,
            query_id_unlock: None,
            env_id_unlock: None,
            identified_under_intervention: None,
            graph_features: None,
        };
        let ranking = ranker
            .rank_kernel(
                &DesignObjective::IncreaseIdentificationProbability { query: q },
                &candidates,
                &eval,
                &ctx,
            )
            .expect("rank");
        assert!(ranking.ranked[0].score.abs() < 1e-12);
    }

    #[test]
    fn intervene_uses_identifier_flags() {
        let graphs = toy_graphs();
        let q = QueryId::from_raw(0);
        let flags =
            [GraphIdentFlag::Identified, GraphIdentFlag::Identified, GraphIdentFlag::Identified];
        let candidates = vec![CandidateDesign::Intervene(ExperimentPlan {
            targets: Arc::from([VariableId::from_raw(0)]),
            cost: DesignCost::zero(),
            tag: 1,
        })];
        let ranker = DesignRanker::new().with_config(DesignRankConfig {
            min_batches: 2,
            max_batches: 4,
            batch_size: 4,
            rank_uncertainty_threshold: 1.0,
        });
        let ctx = ExecutionContext::for_tests(3);
        let eval = DesignEvaluationContext::<(), ()> {
            graphs: &graphs,
            effect_width: None,
            model_loglik: None,
            decisions: None,
            query_id_unlock: None,
            env_id_unlock: None,
            identified_under_intervention: Some(&flags),
            graph_features: None,
        };
        let ranking = ranker
            .rank_kernel(
                &DesignObjective::IncreaseIdentificationProbability { query: q },
                &candidates,
                &eval,
                &ctx,
            )
            .expect("rank");
        // Baseline identified mass 0.5 → post 1.0 → gain 0.5
        assert!((ranking.ranked[0].score - 0.5).abs() < 1e-9);
    }

    #[test]
    fn measure_se_reduction_requires_column_spec() {
        // Baseline: X = [1, T] with orthogonal columns.
        let xtx = Arc::from([10.0_f64, 0.0, 0.0, 10.0]);
        let ew_bare = EffectWidthContext {
            xtx: Arc::clone(&xtx),
            sigma2: 1.0,
            treatment_col: 1,
            n: 10,
            measure_columns: None,
            intervention_design: None,
            environment_grams: None,
        };
        let measure = CandidateDesign::Measure(MeasurementPlan {
            variables: Arc::from([VariableId::from_raw(2)]),
            cost: DesignCost::zero(),
            tag: 0,
        });
        assert_eq!(
            effect_width_reduction(&measure, &ew_bare).unwrap().abs().to_bits(),
            0.0_f64.to_bits()
        );

        let spec = MeasureColumnSpec {
            variable: VariableId::from_raw(2),
            cross: Arc::from([0.0, 0.0]),
            self_dot: 10.0,
            sigma2_after: Some(0.5),
        };
        let ew = EffectWidthContext {
            xtx,
            sigma2: 1.0,
            treatment_col: 1,
            n: 10,
            measure_columns: Some(Arc::from([spec])),
            intervention_design: None,
            environment_grams: None,
        };
        let red = effect_width_reduction(&measure, &ew).unwrap();
        assert!(red > 0.0, "expected positive SE reduction, got {red}");
    }

    #[test]
    #[allow(clippy::type_complexity, reason = "a table-driven case list or fixture-heavy check")]
    fn identification_probability_gain_follows_the_unlock_source() {
        type QueryUnlock = Vec<(QueryId, Arc<[VariableId]>)>;
        type EnvUnlock = Vec<(QueryId, Arc<[EnvironmentId]>)>;
        let graphs = toy_graphs();
        let q = QueryId::from_raw(0);
        let env = EnvironmentId::from_raw(7);
        let intervene = || {
            CandidateDesign::Intervene(ExperimentPlan {
                targets: Arc::from([VariableId::from_raw(0)]),
                cost: DesignCost::zero(),
                tag: 1,
            })
        };
        // (case, candidate, query unlock, environment unlock, per-graph flags, lo, hi)
        let cases: Vec<(
            &str,
            CandidateDesign,
            Option<QueryUnlock>,
            Option<EnvUnlock>,
            Option<Vec<GraphIdentFlag>>,
            f64,
            f64,
        )> = vec![
            (
                "measuring an unlocking variable raises the identification probability",
                CandidateDesign::Measure(MeasurementPlan {
                    variables: Arc::from([VariableId::from_raw(3)]),
                    cost: DesignCost::zero(),
                    tag: 1,
                }),
                Some(vec![(q, Arc::from([VariableId::from_raw(3)]))]),
                None,
                None,
                f64::MIN_POSITIVE,
                f64::INFINITY,
            ),
            (
                "intervening without identifier flags does not fabricate identification",
                intervene(),
                None,
                None,
                None,
                -1e-12,
                1e-12,
            ),
            (
                // Baseline identified mass 0.5 -> post 1.0 -> gain 0.5.
                "intervening uses the identifier flags",
                intervene(),
                None,
                None,
                Some(vec![GraphIdentFlag::Identified; 3]),
                0.5 - 1e-9,
                0.5 + 1e-9,
            ),
            (
                // Baseline ID mass 0.5 -> post 1.0 -> gain 0.5.
                "observing an unlocking environment unlocks identification",
                CandidateDesign::ObserveEnvironment(EnvironmentPlan {
                    environment: env,
                    additional_rows: 50,
                    cost: DesignCost::zero(),
                    tag: 1,
                }),
                None,
                Some(vec![(q, Arc::from([env]))]),
                None,
                0.5 - 1e-9,
                0.5 + 1e-9,
            ),
        ];
        for (case, candidate, query_unlock, env_unlock, flags, lo, hi) in cases {
            let ranker = DesignRanker::new().with_config(DesignRankConfig {
                min_batches: 2,
                max_batches: 4,
                batch_size: 4,
                rank_uncertainty_threshold: 1.0,
            });
            let ctx = ExecutionContext::for_tests(3);
            let eval = DesignEvaluationContext::<(), ()> {
                graphs: &graphs,
                effect_width: None,
                model_loglik: None,
                decisions: None,
                query_id_unlock: query_unlock.as_deref(),
                env_id_unlock: env_unlock.as_deref(),
                identified_under_intervention: flags.as_deref(),
                graph_features: None,
            };
            let ranking = ranker
                .rank_kernel(
                    &DesignObjective::IncreaseIdentificationProbability { query: q },
                    &[candidate],
                    &eval,
                    &ctx,
                )
                .expect("rank");
            let score = ranking.ranked[0].score;
            assert!(score >= lo && score <= hi, "{case}: score {score} outside [{lo}, {hi}]");
        }
    }

    #[test]
    fn effect_width_reduction_requires_a_well_formed_column_spec() {
        // a missing column spec yields a zero reduction, a declared one a positive reduction
        {
            // Baseline: X = [1, T] with orthogonal columns.
            let xtx = Arc::from([10.0_f64, 0.0, 0.0, 10.0]);
            let ew_bare = EffectWidthContext {
                xtx: Arc::clone(&xtx),
                sigma2: 1.0,
                treatment_col: 1,
                n: 10,
                measure_columns: None,
                intervention_design: None,
                environment_grams: None,
            };
            let measure = CandidateDesign::Measure(MeasurementPlan {
                variables: Arc::from([VariableId::from_raw(2)]),
                cost: DesignCost::zero(),
                tag: 0,
            });
            assert_eq!(
                effect_width_reduction(&measure, &ew_bare).unwrap().abs().to_bits(),
                0.0_f64.to_bits()
            );

            let spec = MeasureColumnSpec {
                variable: VariableId::from_raw(2),
                cross: Arc::from([0.0, 0.0]),
                self_dot: 10.0,
                sigma2_after: Some(0.5),
            };
            let ew = EffectWidthContext {
                xtx,
                sigma2: 1.0,
                treatment_col: 1,
                n: 10,
                measure_columns: Some(Arc::from([spec])),
                intervention_design: None,
                environment_grams: None,
            };
            let red = effect_width_reduction(&measure, &ew).unwrap();
            assert!(red > 0.0, "expected positive SE reduction, got {red}");
        }

        // a malformed candidate gram is an error
        {
            let ew = EffectWidthContext {
                xtx: Arc::from([10.0_f64, 0.0, 0.0, 10.0]),
                sigma2: 1.0,
                treatment_col: 1,
                n: 10,
                measure_columns: Some(Arc::from([MeasureColumnSpec {
                    variable: VariableId::from_raw(2),
                    cross: Arc::from([0.0]), // length 1, baseline p = 2
                    self_dot: 10.0,
                    sigma2_after: None,
                }])),
                intervention_design: None,
                environment_grams: None,
            };
            let measure = CandidateDesign::Measure(MeasurementPlan {
                variables: Arc::from([VariableId::from_raw(2)]),
                cost: DesignCost::zero(),
                tag: 0,
            });
            assert!(matches!(effect_width_reduction(&measure, &ew), Err(DesignError::Shape(_))));
        }
    }

    /// The entropy channel's exact expected information gain must be zero at zero
    /// design amount and non-decreasing in the amount for every candidate kind: more
    /// rows, measured variables or intervention targets can never be worth less.
    #[test]
    fn entropy_channel_gain_is_zero_at_noop_and_monotone_in_design_amount() {
        let graphs = toy_graphs();
        let channel = EntropyChannel::new(&graphs, Some(&[0, 1, 2])).expect("channel");
        let vars = |n: u32| -> Arc<[VariableId]> { (0..n).map(VariableId::from_raw).collect() };
        let families: Vec<(&str, Vec<CandidateDesign>)> = vec![
            (
                "sampling",
                [0_u64, 1, 2, 5, 10, 25, 50, 100, 1_000, 100_000]
                    .into_iter()
                    .map(|n| {
                        CandidateDesign::IncreaseSamplingRate(SamplingPlan {
                            additional_samples: n,
                            cost: DesignCost::zero(),
                            tag: 0,
                        })
                    })
                    .collect(),
            ),
            (
                "environment",
                [0_u64, 1, 2, 5, 10, 25, 50, 100, 1_000, 100_000]
                    .into_iter()
                    .map(|n| {
                        CandidateDesign::ObserveEnvironment(EnvironmentPlan {
                            environment: EnvironmentId::from_raw(0),
                            additional_rows: n,
                            cost: DesignCost::zero(),
                            tag: 0,
                        })
                    })
                    .collect(),
            ),
            (
                "measure",
                (0..6)
                    .map(|n| {
                        CandidateDesign::Measure(MeasurementPlan {
                            variables: vars(n),
                            cost: DesignCost::zero(),
                            tag: 0,
                        })
                    })
                    .collect(),
            ),
            (
                "intervene",
                (0..6)
                    .map(|n| {
                        CandidateDesign::Intervene(ExperimentPlan {
                            targets: vars(n),
                            cost: DesignCost::zero(),
                            tag: 0,
                        })
                    })
                    .collect(),
            ),
        ];
        for (family, designs) in families {
            let gains: Vec<f64> =
                designs.iter().map(|d| channel.exact_gain(observation_reliability(d))).collect();
            assert!(
                gains[0].abs() < 1e-12,
                "{family}: zero amount must be uninformative, {gains:?}"
            );
            for pair in gains.windows(2) {
                assert!(
                    pair[1] >= pair[0] - 1e-12,
                    "{family}: gain decreased with amount, {gains:?}"
                );
            }
            assert!(gains[1] > 0.0, "{family}: a positive amount must be informative, {gains:?}");
        }
    }

    /// Zero reliability is the uninformative point of the channel itself: the
    /// observation is then independent of the graph and every draw leaves the
    /// posterior unchanged, with no short-circuit needed.
    #[test]
    fn entropy_channel_zero_reliability_is_uninformative() {
        let graphs = toy_graphs();
        let channel = EntropyChannel::new(&graphs, Some(&[0, 1, 2])).expect("channel");
        for y in 0..channel.k {
            assert!((channel.posterior_entropy(0.0, y) - channel.prior_h).abs() < 1e-12);
        }
    }

    #[test]
    fn eig_is_nonnegative_and_measure_beats_weak_sampling() {
        // Individual draws may be negative; the expectation may not.
        let graphs = toy_graphs();
        let channel = EntropyChannel::new(&graphs, None).expect("channel");
        let measure = CandidateDesign::Measure(MeasurementPlan {
            variables: Arc::from([VariableId::from_raw(1), VariableId::from_raw(2)]),
            cost: DesignCost::zero(),
            tag: 0,
        });
        let sampling = CandidateDesign::IncreaseSamplingRate(SamplingPlan {
            additional_samples: 1,
            cost: DesignCost::zero(),
            tag: 0,
        });
        let eig_m = channel.exact_gain(observation_reliability(&measure));
        let eig_s = channel.exact_gain(observation_reliability(&sampling));
        assert!(eig_m >= 0.0 && eig_s >= 0.0, "{eig_m} {eig_s}");
        assert!(eig_m > eig_s);
    }

    #[test]
    fn observe_environment_unlocks_identification() {
        let graphs = toy_graphs();
        let q = QueryId::from_raw(0);
        let env = EnvironmentId::from_raw(7);
        let unlock = [(q, Arc::from([env]))];
        let candidates = vec![CandidateDesign::ObserveEnvironment(EnvironmentPlan {
            environment: env,
            additional_rows: 50,
            cost: DesignCost::zero(),
            tag: 1,
        })];
        let ranker = DesignRanker::new().with_config(DesignRankConfig {
            min_batches: 2,
            max_batches: 4,
            batch_size: 4,
            rank_uncertainty_threshold: 1.0,
        });
        let ctx = ExecutionContext::for_tests(3);
        let eval = DesignEvaluationContext::<(), ()> {
            graphs: &graphs,
            effect_width: None,
            model_loglik: None,
            decisions: None,
            query_id_unlock: None,
            env_id_unlock: Some(&unlock),
            identified_under_intervention: None,
            graph_features: None,
        };
        let ranking = ranker
            .rank_kernel(
                &DesignObjective::IncreaseIdentificationProbability { query: q },
                &candidates,
                &eval,
                &ctx,
            )
            .expect("rank");
        // Baseline ID mass 0.5 → post 1.0 → gain 0.5
        assert!((ranking.ranked[0].score - 0.5).abs() < 1e-9);
    }

    #[test]
    fn observe_environment_gram_pooling_differs_from_sampling_rate() {
        let env = EnvironmentId::from_raw(1);
        // Baseline orthogonal design; env gram doubles treatment information.
        let xtx = Arc::from([10.0_f64, 0.0, 0.0, 10.0]);
        let env_xtx = Arc::from([10.0_f64, 0.0, 0.0, 40.0]);
        let ew = EffectWidthContext {
            xtx: Arc::clone(&xtx),
            sigma2: 1.0,
            treatment_col: 1,
            n: 10,
            measure_columns: None,
            intervention_design: None,
            environment_grams: Some(Arc::from([EnvironmentGramSpec {
                environment: env,
                xtx: env_xtx,
                n: 10,
                sigma2: None,
            }])),
        };
        let observe = CandidateDesign::ObserveEnvironment(EnvironmentPlan {
            environment: env,
            additional_rows: 10, // same n increment as sampling below
            cost: DesignCost::zero(),
            tag: 0,
        });
        let sampling = CandidateDesign::IncreaseSamplingRate(SamplingPlan {
            additional_samples: 10,
            cost: DesignCost::zero(),
            tag: 0,
        });
        let red_obs = effect_width_reduction(&observe, &ew).unwrap();
        let red_samp = effect_width_reduction(&sampling, &ew).unwrap();
        assert!(red_obs > 0.0);
        assert!(red_samp > 0.0);
        assert!(
            (red_obs - red_samp).abs() > 1e-6,
            "env Gram pooling should differ from isotropic n-scaling: obs={red_obs} samp={red_samp}"
        );
    }

    // -- rank_uncertainty_ok -------------------------------------------------

    /// Draws `mean + amplitude·(±1)` alternating, `n` of them.
    fn alternating(mean: f64, amplitude: f64, n: usize) -> Vec<f64> {
        (0..n).map(|i| mean + if i % 2 == 0 { amplitude } else { -amplitude }).collect()
    }

    #[test]
    fn rank_uncertainty_ok_true_when_absolute_ci_narrow() {
        // Paired differences are 0.01 ± 0.001: se = 0.001·sqrt(4/3)/2 ≈ 5.8e-4, so the
        // half-width at z = 1.96 (≈ 1.1e-3) is far under the threshold (0.1).
        let draws = [alternating(10.0, 0.001, 4), vec![9.99; 4]];
        assert!(rank_uncertainty_ok(&draws, 1.96, 0.1));
    }

    /// E2: the top-2 gap (8) exceeds the paired half-width (≈ 1.13) even though that
    /// half-width itself exceeds the absolute threshold (1.0). The dead second branch in
    /// the pre-fix code blocked early stop here regardless of `gap`.
    #[test]
    fn rank_uncertainty_ok_true_when_top_two_well_separated() {
        let draws = [alternating(10.0, 1.0, 4), vec![2.0; 4]];
        assert!(rank_uncertainty_ok(&draws, 1.96, 1.0));
    }

    #[test]
    fn rank_uncertainty_ok_false_when_neither_condition_holds() {
        // Paired differences are 0.5 ± 1: se = sqrt(4/3)/2 ≈ 0.577, half-width ≈ 1.13 > 1.0
        // and the gap (0.5) does not clear it — genuinely uncertain, must not stop.
        let draws = [alternating(10.0, 1.0, 4), vec![9.5; 4]];
        assert!(!rank_uncertainty_ok(&draws, 1.96, 1.0));
    }

    /// Exact ties are unresolved, not "separated by 0 > 0": the gap test is `<=`.
    #[test]
    fn rank_uncertainty_ok_treats_exact_tie_within_threshold_as_resolved_only_by_width() {
        let tied = [vec![3.0; 8], vec![3.0; 8]];
        // Half-width 0 is within any threshold, so stopping is fine (nothing left to learn)...
        assert!(rank_uncertainty_ok(&tied, 1.96, 0.05));
        // ...but a paired difference that is exactly 0 ± noise above the threshold is not.
        let noisy_tie = [alternating(3.0, 1.0, 8), vec![3.0; 8]];
        assert!(!rank_uncertainty_ok(&noisy_tie, 1.96, 0.05));
    }

    #[test]
    #[allow(clippy::type_complexity, reason = "a table-driven case list or fixture-heavy check")]
    fn rank_uncertainty_ok_stops_on_a_narrow_ci_or_a_clear_gap_and_not_otherwise() {
        // (case, draws, z, threshold, expected)
        let cases: Vec<(&str, [Vec<f64>; 2], f64, f64, bool)> = vec![
            // Paired differences are 0.01 ± 0.001: se = 0.001·sqrt(4/3)/2 ≈ 5.8e-4, so the
            // half-width at z = 1.96 (≈ 1.1e-3) is far under the threshold (0.1).
            ("absolute CI narrow", [alternating(10.0, 0.001, 4), vec![9.99; 4]], 1.96, 0.1, true),
            // The top-2 gap (8) exceeds the paired half-width (≈ 1.13) even though that
            // half-width itself exceeds the absolute threshold (1.0). The dead second branch
            // in the pre-fix code blocked early stop here regardless of `gap`.
            ("top two well separated", [alternating(10.0, 1.0, 4), vec![2.0; 4]], 1.96, 1.0, true),
            // Paired differences are 0.5 ± 1: se = sqrt(4/3)/2 ≈ 0.577, half-width ≈ 1.13 > 1.0
            // and the gap (0.5) does not clear it: genuinely uncertain, must not stop.
            (
                "neither condition holds",
                [alternating(10.0, 1.0, 4), vec![9.5; 4]],
                1.96,
                1.0,
                false,
            ),
            // Exact ties are unresolved, not "separated by 0 > 0": the gap test is `<=`.
            // Half-width 0 is within any threshold, so stopping is fine (nothing left to
            // learn)...
            ("exact tie within threshold", [vec![3.0; 8], vec![3.0; 8]], 1.96, 0.05, true),
            // ...but a paired difference that is exactly 0 ± noise above the threshold is not.
            (
                "noisy tie above threshold",
                [alternating(3.0, 1.0, 8), vec![3.0; 8]],
                1.96,
                0.05,
                false,
            ),
        ];
        for (case, draws, z, threshold, expected) in cases {
            assert_eq!(rank_uncertainty_ok(&draws, z, threshold), expected, "{case}");
        }
    }

    /// The default schedule looks 61 times. A gap of 2.5 standard errors clears the
    /// fixed-sample 1.96 but not the look-adjusted boundary, so the sequential test must
    /// keep sampling where the repeated-1.96 rule would have stopped (and, on a truly tied
    /// pair, declared a separation ≈ 28 % of the time at these settings).
    #[test]
    fn early_stop_uses_look_adjusted_boundary() {
        let cfg = DesignRankConfig::default();
        assert_eq!(cfg.n_looks(), 61);
        let z = cfg.critical_value();
        // Independent evaluation of Φ⁻¹(1 − 0.025/61): the normal tail 4.098e-4 sits
        // between z = 3.34 (4.186e-4) and z = 3.35 (4.042e-4), i.e. z ≈ 3.346.
        assert!((z - 3.346).abs() < 5e-3, "z={z}");

        let n = 64usize;
        // Paired differences 0.315 ± 1: se = sqrt(64/63)/8, gap/se ≈ 2.5003.
        let draws = [alternating(0.315, 1.0, n), vec![0.0; n]];
        let se = (n as f64 / (n as f64 - 1.0)).sqrt() / (n as f64).sqrt();
        let ratio = 0.315 / se;
        assert!(ratio > 2.4 && ratio < 2.6, "ratio={ratio}");
        assert!(rank_uncertainty_ok(&draws, 1.96, 1e-3), "fixed-sample rule would stop");
        assert!(!rank_uncertainty_ok(&draws, z, 1e-3), "adjusted rule must keep sampling");
    }

    #[test]
    fn critical_value_is_the_fixed_sample_value_for_a_single_look() {
        let cfg = DesignRankConfig {
            min_batches: 4,
            max_batches: 4,
            batch_size: 4,
            rank_uncertainty_threshold: 0.0,
        };
        assert_eq!(cfg.n_looks(), 1);
        assert!((cfg.critical_value() - antecedent_kernels::NORMAL_Q975).abs() < 1e-14);
    }

    /// The reported flag uses the same adjusted boundary and the paired standard error.
    #[test]
    fn rank_uncertain_uses_adjusted_boundary_and_flags_exact_ties() {
        let graphs = toy_graphs();
        let q = QueryId::from_raw(0);
        let twin = |tag| {
            CandidateDesign::Measure(MeasurementPlan {
                variables: Arc::from([VariableId::from_raw(9)]),
                cost: DesignCost::zero(),
                tag,
            })
        };
        let eval = DesignEvaluationContext::<(), ()> {
            graphs: &graphs,
            effect_width: None,
            model_loglik: None,
            decisions: None,
            query_id_unlock: None,
            env_id_unlock: None,
            identified_under_intervention: None,
            graph_features: None,
        };
        let ranking = DesignRanker::new()
            .rank_kernel(
                &DesignObjective::IncreaseIdentificationProbability { query: q },
                &[twin(0), twin(1)],
                &eval,
                &ExecutionContext::for_tests(3),
            )
            .expect("rank");
        // Two identical exact candidates: gap == 0 is a tie, not a certain ordering.
        assert_eq!(ranking.ranked[0].score.to_bits(), ranking.ranked[1].score.to_bits());
        assert!(ranking.ranked[0].rank_uncertain);
        assert!(!ranking.ranked[1].rank_uncertain);
    }

    // -- mc_stderr numerics -------------------------------------------------------

    /// 512 draws of `1e8 ± 0.5`: exact stderr is `0.5·sqrt(512/511)/sqrt(512)`. The old
    /// `Σx²/n − mean²` form returned ≈ 2× that (0.0885 vs 0.0454 at unit sd) and clamped
    /// to 0 beyond `mean ≈ 1e9`.
    #[test]
    fn score_stderr_survives_large_location() {
        let n = 512usize;
        let offset = 1e8;
        let draws = alternating(offset, 0.5, n);
        let mut acc = Welford::new();
        for &x in &draws {
            acc.push(x);
        }
        let expected = 0.5 * (n as f64 / (n as f64 - 1.0)).sqrt() / (n as f64).sqrt();
        assert!(
            (acc.stderr_of_mean() / expected - 1.0).abs() < 1e-6,
            "{} vs {expected}",
            acc.stderr_of_mean()
        );
        // The paired difference between two such candidates is equally stable: the
        // differences are exactly ±0.25 alternating.
        let other = alternating(offset, 0.25, n);
        let (gap, se) = paired_difference(&draws, &other);
        let expected_pair = 0.25 * (n as f64 / (n as f64 - 1.0)).sqrt() / (n as f64).sqrt();
        assert!(gap.abs() < 1e-9, "gap={gap}");
        assert!((se / expected_pair - 1.0).abs() < 1e-6, "{se} vs {expected_pair}");
    }

    // -- context validation (malformed context is an error, not an exact 0) ----------

    #[test]
    fn singular_baseline_gram_is_an_error_not_an_exact_zero() {
        let graphs = toy_graphs();
        // Duplicated column: singular Gram.
        let ew = EffectWidthContext {
            xtx: Arc::from([1.0_f64, 1.0, 1.0, 1.0]),
            sigma2: 1.0,
            treatment_col: 1,
            n: 10,
            measure_columns: None,
            intervention_design: None,
            environment_grams: None,
        };
        let eval = DesignEvaluationContext::<(), ()> {
            graphs: &graphs,
            effect_width: Some(&ew),
            model_loglik: None,
            decisions: None,
            query_id_unlock: None,
            env_id_unlock: None,
            identified_under_intervention: None,
            graph_features: None,
        };
        let err = DesignRanker::new()
            .rank_kernel(
                &DesignObjective::ReduceEffectPosteriorWidth { query: QueryId::from_raw(0) },
                &[sampling(10, 0), sampling(20, 1)],
                &eval,
                &ExecutionContext::for_tests(1),
            )
            .unwrap_err();
        assert!(matches!(err, DesignError::Numerical(_)), "{err:?}");
    }

    #[test]
    fn mismatched_intervention_flags_are_an_error() {
        let graphs = toy_graphs();
        let flags = [GraphIdentFlag::Identified]; // 1 flag for 3 graphs
        let eval = DesignEvaluationContext::<(), ()> {
            graphs: &graphs,
            effect_width: None,
            model_loglik: None,
            decisions: None,
            query_id_unlock: None,
            env_id_unlock: None,
            identified_under_intervention: Some(&flags),
            graph_features: None,
        };
        let err = DesignRanker::new()
            .rank_kernel(
                &DesignObjective::IncreaseIdentificationProbability { query: QueryId::from_raw(0) },
                &[sampling(1, 0)],
                &eval,
                &ExecutionContext::for_tests(1),
            )
            .unwrap_err();
        assert!(matches!(err, DesignError::Shape(_)), "{err:?}");
    }

    /// A design that raises the SE is a negative reduction, not a neutral zero:
    /// orthogonal `[10, 10]` Gram, σ² = 1 → se₀ = sqrt(0.1); adding an orthogonal column
    /// with σ² raised to 4 gives se₁ = sqrt(0.4).
    #[test]
    fn se_increasing_design_scores_negative() {
        let ew = EffectWidthContext {
            xtx: Arc::from([10.0_f64, 0.0, 0.0, 10.0]),
            sigma2: 1.0,
            treatment_col: 1,
            n: 10,
            measure_columns: Some(Arc::from([MeasureColumnSpec {
                variable: VariableId::from_raw(2),
                cross: Arc::from([0.0, 0.0]),
                self_dot: 10.0,
                sigma2_after: Some(4.0),
            }])),
            intervention_design: None,
            environment_grams: None,
        };
        let measure = CandidateDesign::Measure(MeasurementPlan {
            variables: Arc::from([VariableId::from_raw(2)]),
            cost: DesignCost::zero(),
            tag: 0,
        });
        let got = effect_width_reduction(&measure, &ew).unwrap();
        let expected = 0.1_f64.sqrt() - 0.4_f64.sqrt();
        assert!(expected < 0.0);
        assert!((got - expected).abs() < 1e-12, "got={got} expected={expected}");
    }

    #[test]
    fn malformed_candidate_gram_is_an_error() {
        let ew = EffectWidthContext {
            xtx: Arc::from([10.0_f64, 0.0, 0.0, 10.0]),
            sigma2: 1.0,
            treatment_col: 1,
            n: 10,
            measure_columns: Some(Arc::from([MeasureColumnSpec {
                variable: VariableId::from_raw(2),
                cross: Arc::from([0.0]), // length 1, baseline p = 2
                self_dot: 10.0,
                sigma2_after: None,
            }])),
            intervention_design: None,
            environment_grams: None,
        };
        let measure = CandidateDesign::Measure(MeasurementPlan {
            variables: Arc::from([VariableId::from_raw(2)]),
            cost: DesignCost::zero(),
            tag: 0,
        });
        assert!(matches!(effect_width_reduction(&measure, &ew), Err(DesignError::Shape(_))));
    }

    // -- model_distinguish_score ---------------------------------------------------

    #[test]
    fn model_distinguish_score_matches_closed_form_two_models() {
        let m0 = ModelId::from_raw(0);
        let m1 = ModelId::from_raw(1);
        // n_draws = 1 makes the (otherwise random) draw index deterministic:
        // `rng.next_u64() % 1 == 0` always, regardless of RNG state.
        let ll = ModelLoglikDraws {
            models: Arc::from([m0, m1]),
            loglik: Arc::from([-12.0_f64, -9.5]),
            n_draws: 1,
        };
        let candidate = CandidateDesign::Measure(MeasurementPlan {
            variables: Arc::from([VariableId::from_raw(0)]),
            cost: DesignCost::zero(),
            tag: 0,
        });
        // observation_reliability(Measure, k=1) = 1 - exp(-0.75 * 1).
        let expected_strength = 1.0 - (-0.75_f64).exp();
        let expected = expected_strength * (-12.0_f64 - (-9.5)).abs();
        let mut rng = ExecutionContext::for_tests(1).rng.stream_for(StreamDomain::Design, 0);
        let pairs = model_pair_rows(&ll, &[m0, m1]);
        let got = model_distinguish_score(&candidate, &ll, 2, &pairs, &mut rng);
        assert!((got - expected).abs() < 1e-9, "got={got} expected={expected}");
    }

    #[test]
    fn ranking_requires_unique_likelihood_rows_and_distinct_candidate_targets() {
        let graphs = toy_graphs();
        let [a, b, c] = [0, 1, 2].map(ModelId::from_raw);
        let run =
            |ids: &[ModelId], scores: &[f64], requested: &[ModelId], candidate: CandidateDesign| {
                let table = ModelLoglikDraws {
                    models: Arc::from(ids),
                    loglik: Arc::from(scores),
                    n_draws: usize::from(!scores.is_empty()),
                };
                let eval = DesignEvaluationContext::<(), ()> {
                    graphs: &graphs,
                    effect_width: None,
                    model_loglik: Some(&table),
                    decisions: None,
                    query_id_unlock: None,
                    env_id_unlock: None,
                    identified_under_intervention: None,
                    graph_features: None,
                };
                DesignRanker::new().rank_kernel(
                    &DesignObjective::DistinguishModels { models: Arc::from(requested) },
                    &[candidate],
                    &eval,
                    &ExecutionContext::for_tests(3),
                )
            };
        let [x, y] = [0, 1].map(VariableId::from_raw);
        let measure = |variables: [VariableId; 2]| {
            CandidateDesign::Measure(MeasurementPlan {
                variables: Arc::from(variables),
                cost: DesignCost::zero(),
                tag: 1,
            })
        };
        let intervene = |targets: [VariableId; 2]| {
            CandidateDesign::Intervene(ExperimentPlan {
                targets: Arc::from(targets),
                cost: DesignCost::zero(),
                tag: 1,
            })
        };
        for (ids, values, gap) in [
            ([a, b, c], [2.0, 5.0, 12.0], 3.0),
            ([c, b, a], [12.0, 5.0, 2.0], 3.0),
            ([c, b, a], [2.0, 5.0, 12.0], 7.0),
        ] {
            for models in [[a, b], [b, a]] {
                for variables in [[x, y], [y, x]] {
                    let result = run(&ids, &values, &models, measure(variables)).unwrap();
                    let expected = (1.0 - (-1.5_f64).exp()) * gap;
                    assert!(
                        (result.ranked[0].score - expected).abs() < 1e-10,
                        "model_row_association"
                    );
                }
            }
        }
        for ids in [[a, b, a], [a, a, b]] {
            let bad = run(&ids, &[2.0, 5.0, 12.0], &[a, b], measure([x, y]));
            assert!(matches!(bad, Err(DesignError::Config(_))), "ambiguous_model_rows");
        }
        for repeated in [measure([x, x]), intervene([y, y])] {
            assert!(
                matches!(run(&[a, b], &[2.0, 5.0], &[a, b], repeated), Err(DesignError::Config(_))),
                "repeated_ranking_target"
            );
        }
        assert!(
            matches!(run(&[a, b], &[], &[a, b], measure([x, y])), Err(DesignError::Config(_))),
            "missing_model_draws"
        );
        assert!(
            matches!(run(&[a, b], &[2.0, 5.0], &[a], measure([x, y])), Err(DesignError::Config(_))),
            "missing_model_pair"
        );
    }

    #[test]
    fn model_distinguish_score_zero_for_single_model() {
        let m0 = ModelId::from_raw(0);
        let ll =
            ModelLoglikDraws { models: Arc::from([m0]), loglik: Arc::from([-1.0_f64]), n_draws: 1 };
        let candidate = CandidateDesign::Measure(MeasurementPlan {
            variables: Arc::from([VariableId::from_raw(0)]),
            cost: DesignCost::zero(),
            tag: 0,
        });
        let mut rng = ExecutionContext::for_tests(1).rng.stream_for(StreamDomain::Design, 0);
        let pairs = model_pair_rows(&ll, &[m0]);
        assert_eq!(
            model_distinguish_score(&candidate, &ll, 1, &pairs, &mut rng).abs().to_bits(),
            0.0_f64.to_bits()
        );
    }

    // -- ReduceDecisionRegret -------------------------------------------------------

    struct LinearUtility;
    impl Utility<f64, f64> for LinearUtility {
        fn evaluate_batch(
            &self,
            actions: &[f64],
            outcomes: &[f64],
            out: &mut [f64],
        ) -> Result<(), crate::error::DesignError> {
            let n_o = outcomes.len();
            for (ai, a) in actions.iter().enumerate() {
                for (oi, o) in outcomes.iter().enumerate() {
                    out[ai * n_o + oi] = a * o;
                }
            }
            Ok(())
        }
    }

    struct Never;
    impl DecisionConstraint<f64, f64> for Never {
        fn name(&self) -> &'static str {
            "never"
        }
        fn satisfaction_batch(&self, actions: &[f64], _outcomes: &[f64], out: &mut [f64]) {
            out[..actions.len()].fill(0.0);
        }
    }

    /// Bet on a coin (action 1, pays θ − 0.5) or abstain (action 0, pays 0), with
    /// the coin's success probability θ drawn from three equally likely values.
    fn coin_registry(
        signal: Arc<dyn crate::preposterior::DecisionSignal<f64>>,
    ) -> DecisionRegistry<f64, f64> {
        struct Bet;
        impl Utility<f64, f64> for Bet {
            fn evaluate_batch(
                &self,
                actions: &[f64],
                outcomes: &[f64],
                out: &mut [f64],
            ) -> Result<(), crate::error::DesignError> {
                for (ai, a) in actions.iter().enumerate() {
                    for (oi, theta) in outcomes.iter().enumerate() {
                        out[ai * outcomes.len() + oi] = a * (theta - 0.45);
                    }
                }
                Ok(())
            }
        }
        DecisionRegistry {
            problems: vec![Some(DecisionProblem::new(vec![0.0, 1.0], Arc::new(Bet), vec![]))],
            prior: DecisionPrior::Draws(vec![0.2, 0.5, 0.8]),
            signal,
        }
    }

    fn sampling(n: u64, tag: u64) -> CandidateDesign {
        CandidateDesign::IncreaseSamplingRate(SamplingPlan {
            additional_samples: n,
            cost: DesignCost::zero(),
            tag,
        })
    }

    fn decision_eval<'a>(
        graphs: &'a WeightedGraphSamples,
        registry: &'a DecisionRegistry<f64, f64>,
    ) -> DesignEvaluationContext<'a, f64, f64> {
        DesignEvaluationContext {
            graphs,
            effect_width: None,
            model_loglik: None,
            decisions: Some(registry),
            query_id_unlock: None,
            env_id_unlock: None,
            identified_under_intervention: None,
            graph_features: None,
        }
    }

    fn fixed_ranker() -> DesignRanker {
        DesignRanker::new().with_config(DesignRankConfig {
            min_batches: 4,
            max_batches: 4,
            batch_size: 4,
            rank_uncertainty_threshold: 0.0,
        })
    }

    /// The design's sample size must drive the score: more coin flips are worth
    /// strictly more. The previous score clamped every candidate to the same
    /// resample count and returned the same value for every sample size.
    #[test]
    fn decision_regret_score_increases_with_design_sample_size() {
        let graphs = toy_graphs();
        let registry = coin_registry(Arc::new(crate::preposterior::BinomialSignal));
        let candidates = vec![sampling(1, 0), sampling(10, 1), sampling(100, 2), sampling(0, 3)];
        let ranking = fixed_ranker()
            .rank_kernel(
                &DesignObjective::ReduceDecisionRegret { decision: DecisionProblemId::from_raw(0) },
                &candidates,
                &decision_eval(&graphs, &registry),
                &ExecutionContext::for_tests(5),
            )
            .expect("rank");
        let score = |i: usize| {
            ranking.ranked.iter().find(|r| r.candidate_index == i).expect("ranked").score
        };
        assert_eq!(score(3).abs().to_bits(), 0.0_f64.to_bits());
        assert!(0.0 < score(0) && score(0) < score(1) && score(1) < score(2), "{ranking:?}");
        let problem = registry.problems[0].as_ref().unwrap();
        let analysis =
            PreposteriorAnalysis::new(problem, &registry.prior, registry.signal.as_ref()).unwrap();
        for (i, n) in [(0, 1), (1, 10), (2, 100)] {
            let exact = analysis.exact_evsi(n).unwrap().unwrap();
            assert!((score(i) - exact).abs() < 1e-15);
        }
        assert!(score(2) < analysis.expected_value_of_perfect_information());
        for ranked in ranking.ranked.iter() {
            assert_eq!(ranked.evaluation, ScoreEvaluation::Exact);
            assert_eq!(ranked.monte_carlo.stderr.abs().to_bits(), 0.0_f64.to_bits());
            assert_eq!(
                ranked.implemented_functional.as_ref(),
                "preposterior_expected_value_of_sample_information"
            );
        }
    }

    #[test]
    fn decision_regret_continuous_signal_is_labelled_monte_carlo() {
        let graphs = toy_graphs();
        let signal = crate::preposterior::GaussianMeanSignal::new(0.25).unwrap();
        let registry = coin_registry(Arc::new(signal));
        let ranking = fixed_ranker()
            .rank_kernel(
                &DesignObjective::ReduceDecisionRegret { decision: DecisionProblemId::from_raw(0) },
                &[sampling(4, 0), sampling(0, 1)],
                &decision_eval(&graphs, &registry),
                &ExecutionContext::for_tests(5),
            )
            .expect("rank");
        let top = &ranking.ranked[0];
        assert_eq!(top.candidate_index, 0);
        assert_eq!(top.evaluation, ScoreEvaluation::MonteCarlo);
        assert!(top.monte_carlo.stderr > 0.0 && top.score > 0.0);
        assert_eq!(ranking.ranked[1].evaluation, ScoreEvaluation::Exact);
    }

    #[test]
    fn decision_regret_records_candidates_without_a_sample_size() {
        let graphs = toy_graphs();
        let registry = coin_registry(Arc::new(crate::preposterior::BinomialSignal));
        let measure = CandidateDesign::Measure(MeasurementPlan {
            variables: Arc::from([VariableId::from_raw(0)]),
            cost: DesignCost::zero(),
            tag: 0,
        });
        let ranking = fixed_ranker()
            .rank_kernel(
                &DesignObjective::ReduceDecisionRegret { decision: DecisionProblemId::from_raw(0) },
                &[measure, sampling(3, 1)],
                &decision_eval(&graphs, &registry),
                &ExecutionContext::for_tests(5),
            )
            .expect("rank");
        assert_eq!(ranking.ranked.len(), 1);
        assert_eq!(ranking.ranked[0].candidate_index, 1);
        assert_eq!(ranking.violations.len(), 1);
        assert_eq!(ranking.violations[0].candidate_index, 0);
        assert_eq!(ranking.violations[0].constraint.as_ref(), "unsupported_candidate");
    }

    #[test]
    fn decision_regret_refuses_unknown_and_inadmissible_problems() {
        let graphs = toy_graphs();
        let registry = DecisionRegistry::<f64, f64> {
            problems: vec![
                None,
                Some(DecisionProblem::new(
                    vec![1.0, 2.0],
                    Arc::new(LinearUtility),
                    vec![Arc::new(Never) as Arc<dyn DecisionConstraint<f64, f64>>],
                )),
            ],
            prior: DecisionPrior::Draws(vec![-1.0, 3.0]),
            signal: Arc::new(crate::preposterior::GaussianMeanSignal::new(1.0).unwrap()),
        };
        let rank = |raw: u32| {
            fixed_ranker().rank_kernel(
                &DesignObjective::ReduceDecisionRegret {
                    decision: DecisionProblemId::from_raw(raw),
                },
                &[sampling(3, 0)],
                &decision_eval(&graphs, &registry),
                &ExecutionContext::for_tests(5),
            )
        };
        assert!(matches!(rank(0), Err(DesignError::Config(_))));
        assert!(matches!(rank(7), Err(DesignError::Config(_))));
        assert!(matches!(rank(1), Err(DesignError::NoAdmissibleAction(_))));
    }

    /// Every candidate exact: the draws would be identical, so one is taken and reported.
    #[test]
    fn exact_objectives_take_a_single_draw() {
        let graphs = toy_graphs();
        let registry = coin_registry(Arc::new(crate::preposterior::BinomialSignal));
        let ranking = fixed_ranker()
            .rank_kernel(
                &DesignObjective::ReduceDecisionRegret { decision: DecisionProblemId::from_raw(0) },
                &[sampling(1, 0), sampling(10, 1), sampling(100, 2)],
                &decision_eval(&graphs, &registry),
                &ExecutionContext::for_tests(5),
            )
            .expect("rank");
        assert_eq!(ranking.budget.samples, 1);
        assert_eq!(ranking.budget.evaluations, 3);
        assert!(ranking.early_stopped);
        for ranked in ranking.ranked.iter() {
            assert_eq!(ranked.monte_carlo.samples, 1);
            assert_eq!(ranked.monte_carlo.stderr.abs().to_bits(), 0.0_f64.to_bits());
        }
        // A Monte Carlo candidate in the mix keeps the full batch schedule.
        let mixed =
            coin_registry(Arc::new(crate::preposterior::GaussianMeanSignal::new(0.25).unwrap()));
        let ranking = fixed_ranker()
            .rank_kernel(
                &DesignObjective::ReduceDecisionRegret { decision: DecisionProblemId::from_raw(0) },
                &[sampling(4, 0), sampling(0, 1)],
                &decision_eval(&graphs, &mixed),
                &ExecutionContext::for_tests(5),
            )
            .expect("rank");
        assert_eq!(ranking.budget.samples, 16);
        assert_eq!(ranking.budget.evaluations, 32);
    }

    /// The direct single-candidate score is exactly what a one-candidate `rank` over a
    /// one-graph posterior returns, for exact and Monte Carlo signals alike.
    #[test]
    fn direct_decision_score_matches_a_one_candidate_rank() {
        let single =
            WeightedGraphSamples::new(vec![1.0], vec![GraphIdentFlag::Identified], vec![0_u64])
                .unwrap();
        let signals: [Arc<dyn crate::preposterior::DecisionSignal<f64>>; 2] = [
            Arc::new(crate::preposterior::BinomialSignal),
            Arc::new(crate::preposterior::GaussianMeanSignal::new(0.25).unwrap()),
        ];
        for signal in signals {
            let registry = coin_registry(signal);
            let candidate = sampling(6, 0);
            let ctx = ExecutionContext::for_tests(17);
            let ranking = fixed_ranker()
                .rank_kernel(
                    &DesignObjective::ReduceDecisionRegret {
                        decision: DecisionProblemId::from_raw(0),
                    },
                    std::slice::from_ref(&candidate),
                    &decision_eval(&single, &registry),
                    &ctx,
                )
                .expect("rank");
            let top = &ranking.ranked[0];
            let problem = registry.problems[0].as_ref().unwrap();
            let analysis =
                PreposteriorAnalysis::new(problem, &registry.prior, registry.signal.as_ref())
                    .unwrap();
            let direct = fixed_ranker()
                .score_decision_candidate(&analysis, &candidate, &ctx)
                .unwrap()
                .expect("supported");
            assert_eq!(direct.score.to_bits(), top.score.to_bits());
            assert_eq!(direct.stderr.to_bits(), top.monte_carlo.stderr.to_bits());
            assert_eq!(direct.evaluation, top.evaluation);
            assert_eq!(direct.samples, top.monte_carlo.samples);
        }
    }

    /// Graph-entropy scores are the closed-form channel expectation, not a draw.
    #[test]
    fn graph_entropy_ranking_is_the_exact_channel_gain() {
        let graphs = toy_graphs();
        let channel = EntropyChannel::new(&graphs, None).expect("channel");
        let measure = CandidateDesign::Measure(MeasurementPlan {
            variables: Arc::from([VariableId::from_raw(1), VariableId::from_raw(2)]),
            cost: DesignCost::zero(),
            tag: 1,
        });
        let expected = channel.exact_gain(observation_reliability(&measure));
        let eval = DesignEvaluationContext::<(), ()> {
            graphs: &graphs,
            effect_width: None,
            model_loglik: None,
            decisions: None,
            query_id_unlock: None,
            env_id_unlock: None,
            identified_under_intervention: None,
            graph_features: None,
        };
        let ranking = DesignRanker::new()
            .rank_kernel(
                &DesignObjective::ReduceGraphEntropy,
                &[measure],
                &eval,
                &ExecutionContext::for_tests(9),
            )
            .expect("rank");
        assert_eq!(ranking.ranked[0].evaluation, ScoreEvaluation::Exact);
        assert_eq!(ranking.budget.samples, 1);
        assert_eq!(ranking.ranked[0].score.to_bits(), expected.to_bits());
        assert_eq!(ranking.ranked[0].monte_carlo.stderr.abs().to_bits(), 0.0_f64.to_bits());
    }

    /// Two distinguish-model candidates must see the same log-likelihood draw on
    /// every replicate. Their scores then stay in the ratio of their reliabilities
    /// even when successive draws have different gaps.
    #[test]
    fn non_decision_candidates_share_one_draw_stream() {
        let graphs = toy_graphs();
        let m0 = ModelId::from_raw(0);
        let m1 = ModelId::from_raw(1);
        let ll = ModelLoglikDraws {
            models: Arc::from([m0, m1]),
            // Two draws: gaps 10 and 0. A shared stream keeps the averaged gap identical.
            loglik: Arc::from([0.0_f64, 0.0, 10.0, 0.0]),
            n_draws: 2,
        };
        let one = CandidateDesign::Measure(MeasurementPlan {
            variables: Arc::from([VariableId::from_raw(0)]),
            cost: DesignCost::zero(),
            tag: 0,
        });
        let two = CandidateDesign::Measure(MeasurementPlan {
            variables: Arc::from([VariableId::from_raw(0), VariableId::from_raw(1)]),
            cost: DesignCost::zero(),
            tag: 1,
        });
        let s1 = observation_reliability(&one);
        let s2 = observation_reliability(&two);
        let candidates = [one, two];
        let eval = DesignEvaluationContext::<(), ()> {
            graphs: &graphs,
            effect_width: None,
            model_loglik: Some(&ll),
            decisions: None,
            query_id_unlock: None,
            env_id_unlock: None,
            identified_under_intervention: None,
            graph_features: None,
        };
        let ranker = DesignRanker::new().with_config(DesignRankConfig {
            min_batches: 4,
            max_batches: 4,
            batch_size: 8,
            rank_uncertainty_threshold: 0.0,
        });
        let ctx = ExecutionContext::for_tests(3);
        let ranking = ranker
            .rank_kernel(
                &DesignObjective::DistinguishModels { models: Arc::from([m0, m1]) },
                &candidates,
                &eval,
                &ctx,
            )
            .expect("rank");
        let mut parallel_ctx = ExecutionContext::for_tests(3);
        parallel_ctx.parallelism = antecedent_core::Parallelism::bounded(
            antecedent_core::NonZeroThreadCount::new(4).unwrap(),
        );
        let parallel = ranker
            .rank_kernel(
                &DesignObjective::DistinguishModels { models: Arc::from([m0, m1]) },
                &candidates,
                &eval,
                &parallel_ctx,
            )
            .expect("parallel rank");
        let summary = |result: &ScoredDesignRanking| {
            result
                .ranked
                .iter()
                .map(|row| {
                    (
                        row.candidate_index,
                        row.score.to_bits(),
                        row.monte_carlo.stderr.to_bits(),
                        row.monte_carlo.samples,
                        row.rank,
                        row.rank_uncertain,
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(summary(&ranking), summary(&parallel));
        assert_eq!(ranking.budget, parallel.budget);
        assert_eq!(ranking.early_stopped, parallel.early_stopped);
        let score = |i: usize| {
            ranking.ranked.iter().find(|r| r.candidate_index == i).expect("ranked").score
        };
        assert!((score(0) / s1 - score(1) / s2).abs() < 1e-9, "{ranking:?}");
    }

    #[test]
    fn cancellation_refuses_instead_of_returning_a_short_ranking() {
        let graphs = toy_graphs();
        let ctx = ExecutionContext::for_tests(1);
        ctx.cancellation.cancel();
        let eval = DesignEvaluationContext::<(), ()> {
            graphs: &graphs,
            effect_width: None,
            model_loglik: None,
            decisions: None,
            query_id_unlock: None,
            env_id_unlock: None,
            identified_under_intervention: None,
            graph_features: None,
        };
        let err = DesignRanker::new()
            .rank_kernel(
                &DesignObjective::IncreaseIdentificationProbability { query: QueryId::from_raw(0) },
                &[sampling(4, 0)],
                &eval,
                &ctx,
            )
            .expect_err("cancelled");
        assert_eq!(err, DesignError::Cancelled);
    }

    #[test]
    fn rank_schedule_refuses_a_draw_product_beyond_the_execution_limit() {
        let config = DesignRankConfig {
            min_batches: 1,
            max_batches: 100_000,
            batch_size: 100,
            rank_uncertainty_threshold: 0.05,
        };
        // 10_000_000 draws against a work limit one draw short of the schedule.
        let limited = ExecutionContext::for_tests(1).with_composition_work_limit(9_999_999);
        let err = config.admit_schedule(1, &limited).expect_err("over the work limit");
        assert!(matches!(err, DesignError::Resource(_)), "{err:?}");
    }
}
