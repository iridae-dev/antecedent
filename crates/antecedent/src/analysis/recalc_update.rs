//! Checked incremental update of a retained likelihood state under the shared plan.
//!
//! Two model families keep a state that new, disjoint observations extend without
//! refitting:
//!
//! * a hierarchical normal (partial pooling) posterior kept as per-group sufficient
//!   statistics; an update adds the new observations to the statistics and recomputes the
//!   group, grand-mean and between-group posteriors in closed form, so it equals batch
//!   recomputation over every observation absorbed;
//! * a Bayesian logistic or Poisson GLM posterior kept as importance-weighted draws from the
//!   Laplace approximation of the first fit; an update multiplies each weight by the
//!   likelihood of the new observations, equal to batch recomputation at the same draws and to
//!   a refit within Monte Carlo error, and it is refused when the effective sample size falls
//!   below the declared fraction. A start emits the draws; an append only reweights them, so
//!   the receipt counts the emitted draws at the start and none at an append.
//!
//! An update is a transformation with premises: new observation identities disjoint from
//! those absorbed, the specification the state was built under, and its evidence lineage.
//! Each premise has a typed request code ([`RecalcRequestCode::UpdateObservationsReused`],
//! [`RecalcRequestCode::UpdateSpecificationChanged`],
//! [`RecalcRequestCode::UpdateLineageChanged`], [`RecalcRequestCode::UpdateRequiresRefit`]);
//! a refused update leaves the session as it was. Starting again with changed inputs is the
//! refit. Every call runs under the shared recalculation plan and returns the work receipt;
//! the evidence lineage is the plan's evidence stage and the absorbed observation identities
//! are returned for the evidence ledger.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::recalc::{
    Boundary, CalibrationInput, CouplingInput, RecalcCapabilities, RecalcPlan, RequestSupport,
    RetargetSupport, Stage, StageIdentities, StageIdentity, StageStatus,
};
use antecedent_prob::{
    BayesDesignRef, BayesFitOptions, BayesLikelihood, GaussianCoefficientPrior, PriorSet, PriorSpec,
};
use antecedent_state::{
    GaussianProposal, GlmFamily, GlmObservation, GroupObservation, HierarchicalNormalSpec,
    HierarchicalNormalState, ReweightedGlmSpec, ReweightedGlmState, StateError, UpdateRefusal,
};

use super::recalc_bayesian::PosteriorSummarySpec;
use super::recalc_common::{Fields, literal};
use super::recalc_receipt::{
    Counter, DecisionValue, LawValue, RecalcReceipt, RecalcRequestCode, RecalcRunError,
    ReceiptRecorder, UtilitySpec, decide,
};
use crate::error::CausalError;

/// Likelihood family of a reweighted GLM posterior.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UpdateGlmFamily {
    /// Bernoulli outcome with logit link.
    Logistic,
    /// Poisson outcome with log link.
    Poisson,
}

/// Draws a reweighted GLM state retains when the request declares none.
pub const DEFAULT_REWEIGHTED_DRAWS: usize = 2000;

/// Smallest effective sample size, as a fraction of the draws, a reweighted GLM update may leave
/// when the request declares none.
pub const DEFAULT_REWEIGHTED_MIN_ESS_FRACTION: f64 = 0.1;

/// Declared model assumptions of the retained state.
#[derive(Clone, Debug, PartialEq)]
pub enum UpdateModel {
    /// Hierarchical normal posterior over groups with known within-group variance.
    HierarchicalNormal {
        /// Known within-group variance.
        within_variance: f64,
        /// Normal prior `(mean, variance)` on the grand mean; `None` is flat.
        grand_mean_prior: Option<(f64, f64)>,
        /// Support of the finite prior on the between-group standard deviation.
        tau_support: Vec<f64>,
        /// Prior probabilities of the support points.
        tau_probabilities: Vec<f64>,
        /// Group whose effect the law summarizes; `None` is the grand mean.
        target: Option<String>,
    },
    /// Bayesian GLM posterior kept as importance-weighted draws.
    ReweightedGlm {
        /// Likelihood family.
        family: UpdateGlmFamily,
        /// Prior mean of each coefficient.
        prior_mean: Vec<f64>,
        /// Prior variance of each coefficient.
        prior_variance: Vec<f64>,
        /// Draws retained from the first fit.
        n_draws: usize,
        /// Smallest effective sample size, as a fraction of the draws, an update may leave.
        min_ess_fraction: f64,
        /// Coefficient whose posterior the law summarizes.
        target: usize,
    },
}

/// Observations offered to the state, each under an identity that enters it once.
#[derive(Clone, Debug, PartialEq)]
pub enum UpdateObservations {
    /// Grouped values for a hierarchical normal model.
    Grouped {
        /// Observation identities.
        ids: Vec<u64>,
        /// Group of each observation.
        groups: Vec<String>,
        /// Observed values.
        values: Vec<f64>,
    },
    /// Design rows and outcomes for a GLM.
    Glm {
        /// Observation identities.
        ids: Vec<u64>,
        /// One design row per observation, intercept included.
        design: Vec<Vec<f64>>,
        /// Outcomes.
        outcomes: Vec<f64>,
    },
}

impl UpdateObservations {
    fn len(&self) -> usize {
        match self {
            Self::Grouped { ids, .. } | Self::Glm { ids, .. } => ids.len(),
        }
    }

    fn well_formed(&self) -> bool {
        match self {
            Self::Grouped { ids, groups, values } => {
                ids.len() == groups.len() && ids.len() == values.len()
            }
            Self::Glm { ids, design, outcomes } => {
                ids.len() == design.len() && ids.len() == outcomes.len()
            }
        }
    }

    // Identity site design.recalc_update.UpdateObservations.bytes (assurance/identity/identity_sites.toml)
    fn bytes(&self) -> Vec<u8> {
        let mut fields = Fields::new().len(self.len());
        match self {
            Self::Grouped { ids, groups, values } => {
                let aligned = ids.len().min(groups.len()).min(values.len());
                // The observation count is the first field, so the triples carry none.
                fields = fields.ordered_items_uncounted(
                    ids.iter().zip(groups).zip(values).collect(),
                    |fields, ((id, group), value)| fields.word(*id).text(group).real(*value),
                );
                // A well-formed update writes nothing further, so its bytes stay those of the
                // aligned triples. An unequal tail is part of the identity: zipping it away
                // would make a longer group or value list collide with the common prefix.
                if !self.well_formed() {
                    fields = fields.word(groups.len() as u64).word(values.len() as u64);
                    // The tails follow from the counts just written and the observation count.
                    fields = fields.ordered_items_uncounted(
                        groups.iter().skip(aligned).collect(),
                        |fields, group| fields.text(group),
                    );
                    fields = fields.ordered_items_uncounted(
                        values.iter().skip(aligned).collect(),
                        |fields, value| fields.real(*value),
                    );
                    fields = fields.ordered_items_uncounted(
                        ids.iter().skip(aligned).collect(),
                        |fields, id| fields.word(*id),
                    );
                }
            }
            Self::Glm { ids, design, outcomes } => {
                let aligned = ids.len().min(design.len()).min(outcomes.len());
                // The observation count is the first field, so the rows carry none.
                fields = fields.ordered_items_uncounted(
                    ids.iter().zip(design).zip(outcomes).collect(),
                    |fields, ((id, row), outcome)| fields.word(*id).reals(row).real(*outcome),
                );
                if !self.well_formed() {
                    fields = fields.word(design.len() as u64).word(outcomes.len() as u64);
                    // The tails follow from the counts just written and the observation count.
                    fields = fields.ordered_items_uncounted(
                        design.iter().skip(aligned).collect(),
                        |fields, row| fields.reals(row),
                    );
                    fields = fields.ordered_items_uncounted(
                        outcomes.iter().skip(aligned).collect(),
                        |fields, outcome| fields.real(*outcome),
                    );
                    fields = fields.ordered_items_uncounted(
                        ids.iter().skip(aligned).collect(),
                        |fields, id| fields.word(*id),
                    );
                }
            }
        }
        fields.into_bytes()
    }

    fn grouped(&self) -> Option<Vec<GroupObservation>> {
        let Self::Grouped { ids, groups, values } = self else { return None };
        Some(
            ids.iter()
                .zip(groups)
                .zip(values)
                .map(|((id, group), y)| GroupObservation {
                    id: *id,
                    group: Arc::from(group.as_str()),
                    y: *y,
                })
                .collect(),
        )
    }

    fn glm(&self) -> Option<Vec<GlmObservation>> {
        let Self::Glm { ids, design, outcomes } = self else { return None };
        Some(
            ids.iter()
                .zip(design)
                .zip(outcomes)
                .map(|((id, x), y)| GlmObservation { id: *id, x: x.clone(), y: *y })
                .collect(),
        )
    }
}

/// Whether a call builds the state from its observations or extends the retained state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UpdateStep {
    /// Build the state from the observations. With a retained state present this is a refit
    /// from those observations alone.
    Start,
    /// Extend the retained state with disjoint new observations.
    Append,
}

/// One checked start or update.
#[derive(Clone, Debug)]
pub struct UpdateRequest {
    /// Declared model assumptions, prior and specification.
    pub model: UpdateModel,
    /// Evidence lineage the observations belong to.
    pub lineage: String,
    /// Start or append.
    pub step: UpdateStep,
    /// Observations to absorb: all of them for a start, only the new ones for an append.
    pub observations: UpdateObservations,
    /// Summary of the target posterior.
    pub summary: PosteriorSummarySpec,
    /// Expected-net-benefit rule.
    pub utility: UtilitySpec,
}

/// Summary of the target posterior.
#[derive(Clone, Debug, PartialEq)]
pub enum UpdateLaw {
    /// Exact finite mixture over the between-group scale: moments only.
    ExactMixture {
        /// Posterior mean.
        mean: f64,
        /// Posterior standard deviation.
        standard_deviation: f64,
        /// Support points of the mixture.
        support_points: usize,
    },
    /// Importance-weighted draws.
    WeightedDraws {
        /// Posterior mean.
        mean: f64,
        /// Posterior standard deviation.
        standard_deviation: f64,
        /// Weighted quantile at the lower probability.
        lower_quantile: f64,
        /// Weighted quantile at the upper probability.
        upper_quantile: f64,
        /// Weighted posterior probability below the threshold.
        probability_below: f64,
        /// Retained draws.
        draws: usize,
        /// Effective sample size of the weights.
        effective_sample_size: f64,
    },
}

impl UpdateLaw {
    /// Posterior mean.
    #[must_use]
    pub const fn mean(&self) -> f64 {
        match self {
            Self::ExactMixture { mean, .. } | Self::WeightedDraws { mean, .. } => *mean,
        }
    }

    /// Posterior standard deviation.
    #[must_use]
    pub const fn standard_deviation(&self) -> f64 {
        match self {
            Self::ExactMixture { standard_deviation, .. }
            | Self::WeightedDraws { standard_deviation, .. } => *standard_deviation,
        }
    }
}

/// What a call did to the retained state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UpdateWork {
    /// Observations added to the state by this call.
    pub observations_absorbed: usize,
    /// Observations the state holds after the call.
    pub observations_total: usize,
    /// Whether a retained state was discarded and rebuilt from the supplied observations.
    pub refit: bool,
}

/// Result of one checked start or update.
#[derive(Debug)]
pub struct UpdateOutcome {
    /// Shared dependency plan.
    pub plan: RecalcPlan,
    /// Actual work of the call. An update counts one retained-state solve; it counts no
    /// identification, no refit and no emitted draw. A start counts the posterior draws the
    /// numerical engine emitted.
    pub receipt: RecalcReceipt,
    /// Target posterior.
    pub law: UpdateLaw,
    /// Decision from the posterior mean.
    pub decision: DecisionValue,
    /// What the call did to the retained state.
    pub work: UpdateWork,
    /// Identities of every absorbed observation, for the evidence ledger.
    pub observation_ids: Vec<u64>,
}

enum Spec {
    Hierarchical(HierarchicalNormalSpec),
    Glm(ReweightedGlmSpec),
}

impl Spec {
    fn digest(&self) -> String {
        match self {
            Self::Hierarchical(spec) => spec.digest(),
            Self::Glm(spec) => spec.digest(),
        }
    }
}

#[derive(Clone)]
enum Retained {
    Hierarchical(HierarchicalNormalState),
    Glm(ReweightedGlmState),
}

impl Retained {
    fn observations(&self) -> usize {
        match self {
            Self::Hierarchical(state) => state.observations(),
            Self::Glm(state) => state.observations(),
        }
    }

    fn observation_ids(&self) -> Vec<u64> {
        match self {
            Self::Hierarchical(state) => state.observation_ids().collect(),
            Self::Glm(state) => state.observation_ids().collect(),
        }
    }

    fn draw_rows(&self) -> u64 {
        match self {
            Self::Hierarchical(_) => 0,
            Self::Glm(state) => u64::try_from(state.n_draws()).unwrap_or(u64::MAX),
        }
    }

    fn update(
        &mut self,
        spec: &Spec,
        lineage: &str,
        observations: &UpdateObservations,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(), RecalcRunError> {
        match (self, spec, observations) {
            (
                Self::Hierarchical(state),
                Spec::Hierarchical(spec),
                UpdateObservations::Grouped { .. },
            ) => {
                let rows = observations.grouped().unwrap_or_default();
                state.update(lineage, spec, &rows).map_err(state_error)
            }
            (Self::Glm(state), Spec::Glm(spec), UpdateObservations::Glm { .. }) => {
                let rows = observations.glm().unwrap_or_default();
                state.update(lineage, spec, &rows, cancelled).map_err(state_error)
            }
            (_, _, UpdateObservations::Grouped { .. } | UpdateObservations::Glm { .. }) => {
                Err(RecalcRunError::Request(RecalcRequestCode::UpdateSpecificationChanged))
            }
        }
    }
}

fn state_error(error: StateError) -> RecalcRunError {
    match error {
        StateError::UpdateRefused(refusal) => RecalcRunError::Request(match refusal {
            UpdateRefusal::ObservationsReused { .. } => RecalcRequestCode::UpdateObservationsReused,
            UpdateRefusal::SpecificationChanged => RecalcRequestCode::UpdateSpecificationChanged,
            UpdateRefusal::LineageChanged => RecalcRequestCode::UpdateLineageChanged,
            UpdateRefusal::RequiresRefit { .. } => RecalcRequestCode::UpdateRequiresRefit,
            UpdateRefusal::LikelihoodNotFinite => RecalcRequestCode::UpdateLikelihoodNotFinite,
            UpdateRefusal::TooFewGroups { .. } => RecalcRequestCode::UpdateTooFewGroups,
            UpdateRefusal::Cancelled => RecalcRequestCode::Cancelled,
            _ => RecalcRequestCode::UpdateInvalidObservations,
        }),
        StateError::InvalidEvent(_)
        | StateError::StaleCommit { .. }
        | StateError::RepublishedBeforeDataEvent { .. } => {
            RecalcRunError::Request(RecalcRequestCode::UpdateInvalidModel)
        }
        other => RecalcRunError::Execution(CausalError::State(other)),
    }
}

fn invalid_model() -> RecalcRunError {
    RecalcRunError::Request(RecalcRequestCode::UpdateInvalidModel)
}

/// Whether the `rows × (draws + width) × width` likelihood terms of a reweighting (plus the
/// Laplace fit of a start) fit within `limit` logical operations, in checked arithmetic.
fn within_reweight_work(rows: usize, draws: usize, width: usize, limit: u64) -> bool {
    let work = u128::try_from(rows).ok().and_then(|rows| {
        let terms = u128::try_from(draws).ok()?.checked_add(u128::try_from(width).ok()?)?;
        rows.checked_mul(terms)?.checked_mul(u128::try_from(width).ok()?)
    });
    work.is_some_and(|work| work <= u128::from(limit))
}

/// Whether the group statistics of `rows` grouped observations exceed the context's budget.
fn grouped_workspace_exceeds(ctx: &antecedent_core::ExecutionContext, rows: usize) -> bool {
    // One observation row plus its identity and group entry: a few machine words.
    let bytes = u64::try_from(rows).unwrap_or(u64::MAX).saturating_mul(64);
    ctx.memory_limit_bytes().into_iter().any(|limit| bytes > limit)
}

/// Whether the workspace of a reweighted state over `rows` rows exceeds the context's budget.
fn glm_workspace_exceeds(
    ctx: &antecedent_core::ExecutionContext,
    rows: usize,
    width: usize,
    n_draws: usize,
) -> bool {
    let cells = rows
        .saturating_mul(width)
        .saturating_add(n_draws.saturating_mul(width).saturating_mul(3))
        .saturating_add(width.saturating_mul(width).saturating_mul(12));
    let bytes = u64::try_from(cells).unwrap_or(u64::MAX).saturating_mul(16);
    ctx.memory_limit_bytes().into_iter().any(|limit| bytes > limit)
}

impl UpdateRequest {
    fn validate(&self) -> Result<(), RecalcRunError> {
        self.summary.validate()?;
        self.utility.validate()?;
        if self.lineage.is_empty() {
            return Err(invalid_model());
        }
        if !self.observations.well_formed() {
            return Err(RecalcRunError::Request(RecalcRequestCode::UpdateInvalidObservations));
        }
        let matches = matches!(
            (&self.model, &self.observations),
            (UpdateModel::HierarchicalNormal { .. }, UpdateObservations::Grouped { .. })
                | (UpdateModel::ReweightedGlm { .. }, UpdateObservations::Glm { .. })
        );
        if !matches {
            return Err(RecalcRunError::Request(RecalcRequestCode::UpdateInvalidObservations));
        }
        Ok(())
    }

    fn spec(&self) -> Result<Spec, RecalcRunError> {
        match &self.model {
            UpdateModel::HierarchicalNormal {
                within_variance,
                grand_mean_prior,
                tau_support,
                tau_probabilities,
                ..
            } => HierarchicalNormalSpec::new(
                *within_variance,
                *grand_mean_prior,
                tau_support.clone(),
                tau_probabilities.clone(),
            )
            .map(Spec::Hierarchical)
            .map_err(|_| invalid_model()),
            UpdateModel::ReweightedGlm {
                family,
                prior_mean,
                prior_variance,
                n_draws,
                min_ess_fraction,
                ..
            } => {
                if *n_draws < 2 {
                    // An effective sample size needs at least two draws.
                    return Err(invalid_model());
                }
                let family = match family {
                    UpdateGlmFamily::Logistic => GlmFamily::Logistic,
                    UpdateGlmFamily::Poisson => GlmFamily::Poisson,
                };
                ReweightedGlmSpec::new(
                    family,
                    prior_mean.clone(),
                    prior_variance.clone(),
                    *n_draws,
                    *min_ess_fraction,
                )
                .map(Spec::Glm)
                .map_err(|_| invalid_model())
            }
        }
    }

    fn n_draws(&self) -> usize {
        match &self.model {
            UpdateModel::ReweightedGlm { n_draws, .. } => *n_draws,
            UpdateModel::HierarchicalNormal { .. } => 0,
        }
    }

    fn family_tag(&self) -> &'static str {
        match &self.model {
            UpdateModel::HierarchicalNormal { .. } => "hierarchical_normal",
            UpdateModel::ReweightedGlm { .. } => "reweighted_glm",
        }
    }

    /// Semantic identity of the model, lineage, absorbed observations, summary and utility.
    fn identities(&self, spec_digest: &str, seed: u64, snapshot: StageIdentity) -> StageIdentities {
        let mut ids = StageIdentities::new();
        ids.set(Stage::Graph, literal("incremental.graph.v1", self.family_tag()));
        ids.set(
            Stage::Query,
            Fields::new()
                .text(self.family_tag())
                .text(spec_digest)
                .identity("incremental.query.v1"),
        );
        ids.set(Stage::Regime, literal("incremental.regime.v1", "declared.likelihood"));
        ids.set(
            Stage::Evidence,
            Fields::new().text(&self.lineage).identity("incremental.evidence.v1"),
        );
        ids.set(Stage::SourcePopulation, literal("incremental.source.v1", "all_observed"));
        ids.set(Stage::TargetPopulation, literal("incremental.target.v1", "all_observed"));
        ids.set(Stage::RowDesign, literal("incremental.rows.v1", "unique_observation_ids"));
        ids.set(Stage::TreatmentGrid, literal("incremental.grid.v1", "none"));
        ids.set(Stage::DataSnapshot, snapshot);
        let draw_seed = if self.n_draws() > 0 { seed } else { 0 };
        ids.set(
            Stage::LearnerFoldsRng,
            Fields::new()
                .text(spec_digest)
                .word(draw_seed)
                .len(self.n_draws())
                .identity("incremental.inference.v1"),
        );
        ids.set(Stage::Identification, literal("incremental.proof.v1", "declared.likelihood"));
        ids.set(Stage::ScoreArtifact, literal("incremental.state.v1", "retained.likelihood_state"));
        let target = match &self.model {
            UpdateModel::HierarchicalNormal { target, .. } => {
                Fields::new().text(target.as_deref().unwrap_or(""))
            }
            UpdateModel::ReweightedGlm { target, .. } => Fields::new().len(*target),
        };
        ids.set(
            Stage::Law,
            target
                .real(self.summary.lower_probability)
                .real(self.summary.upper_probability)
                .real(self.summary.threshold)
                .identity("incremental.summary.v1"),
        );
        ids.set(Stage::Utility, super::recalc_cell::utility_identity(self.utility));
        ids.set(Stage::Decision, literal("incremental.decision.v1", "net_benefit.posterior_mean"));
        // The weighted draws and the exact mixture state a posterior for which no calibration
        // record exists, and the state forms no joint statement with another stream.
        ids.set_calibration(&CalibrationInput::NotMeasured);
        ids.set_coupling(&CouplingInput::None);
        ids
    }
}

struct UpdateLive {
    retained: Retained,
    snapshot: Vec<u8>,
    seed: u64,
    law: UpdateLaw,
    decision: DecisionValue,
}

/// Retains the likelihood state a start built and each update extended.
pub struct UpdateSession {
    previous: StageIdentities,
    live: Option<UpdateLive>,
    boundary: Boundary,
}

impl Default for UpdateSession {
    fn default() -> Self {
        Self::new()
    }
}

impl UpdateSession {
    /// Empty in-process session.
    #[must_use]
    pub fn new() -> Self {
        Self { previous: StageIdentities::new(), live: None, boundary: Boundary::InProcess }
    }

    /// Resume semantic identities. Caller flags cannot create a retained state.
    #[must_use]
    pub fn resume(
        previous: StageIdentities,
        context: antecedent_core::recalc::ResumeContext,
    ) -> Self {
        Self {
            previous,
            live: None,
            boundary: Boundary::FreshProcess(antecedent_core::recalc::ResumeContext {
                supplied_data: context.supplied_data,
                ..antecedent_core::recalc::ResumeContext::default()
            }),
        }
    }

    /// Last successful semantic identities.
    #[must_use]
    pub const fn identities(&self) -> &StageIdentities {
        &self.previous
    }

    /// Actual state boundary.
    #[must_use]
    pub const fn boundary(&self) -> Boundary {
        self.boundary
    }

    /// Whether a retained likelihood state is held.
    #[must_use]
    pub const fn is_live(&self) -> bool {
        self.live.is_some()
    }

    /// Identities of every observation the retained state absorbed.
    #[must_use]
    pub fn observation_ids(&self) -> Option<Vec<u64>> {
        self.live.as_ref().map(|live| live.retained.observation_ids())
    }

    /// Compare the retained state with batch recomputation from the retained observations.
    ///
    /// # Errors
    /// No retained state, or the first quantity that disagrees.
    pub fn check_against_batch(&self) -> Result<(), RecalcRunError> {
        let live = self
            .live
            .as_ref()
            .ok_or(RecalcRunError::Request(RecalcRequestCode::UpdateNoRetainedState))?;
        match &live.retained {
            Retained::Hierarchical(state) => state.check_against_fresh(),
            Retained::Glm(state) => state.check_against_fresh(),
        }
        .map_err(state_error)
    }
}

fn update_plan(
    previous: &StageIdentities,
    requested: &StageIdentities,
    boundary: Boundary,
) -> RecalcPlan {
    RecalcPlan::plan(
        previous,
        requested,
        &RecalcCapabilities {
            retarget: RetargetSupport::NotDeclared,
            request: RequestSupport::OnGrid,
            boundary,
        },
    )
}

fn recomputed(plan: &RecalcPlan, stage: Stage) -> bool {
    matches!(plan.status(stage), Some(StageStatus::Recomputed { .. }))
}

fn probability_error(error: antecedent_prob::ProbError) -> RecalcRunError {
    RecalcRunError::Execution(CausalError::from(error))
}

/// Laplace fit of the first batch, weighted against the exact posterior of the declared prior
/// and likelihood.
fn start_glm(
    spec: &ReweightedGlmSpec,
    n_draws: usize,
    lineage: &str,
    rows: &[GlmObservation],
    seed: u64,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<ReweightedGlmState, RecalcRunError> {
    let p = spec.width();
    let n = rows.len();
    if glm_workspace_exceeds(ctx, n, p, n_draws) {
        return Err(RecalcRunError::Request(RecalcRequestCode::MemoryBudgetExceeded));
    }
    if rows.iter().any(|row| row.x.len() != p) {
        return Err(RecalcRunError::Request(RecalcRequestCode::UpdateInvalidObservations));
    }
    let mut x_colmajor = Vec::with_capacity(n * p);
    for j in 0..p {
        x_colmajor.extend(rows.iter().map(|row| row.x[j]));
    }
    let y: Vec<f64> = rows.iter().map(|row| row.y).collect();
    let mut prior = PriorSet::new();
    prior.push(PriorSpec::GaussianCoefficients(GaussianCoefficientPrior {
        mean: Arc::from(spec.prior_mean()),
        variance: Arc::from(spec.prior_variance()),
    }));
    let likelihood = match spec.family() {
        GlmFamily::Logistic => BayesLikelihood::BernoulliLogit,
        GlmFamily::Poisson => BayesLikelihood::PoissonLog,
    };
    let design = BayesDesignRef {
        x_colmajor: &x_colmajor,
        nrows: n,
        ncols: p,
        y: &y,
        weights: None,
        offsets: None,
    };
    let options = BayesFitOptions { n_draws, seed, ..BayesFitOptions::default() };
    let fit = antecedent_prob::laplace::fit_laplace_glm_owned(likelihood, design, &prior, &options)
        .map_err(probability_error)?;
    let covariance = fit
        .cov
        .as_deref()
        .ok_or(RecalcRunError::Request(RecalcRequestCode::BayesianEffectUnavailable))?;
    let mut columns = Vec::with_capacity(p);
    for j in 0..p {
        columns.push(fit.draws.column(j).map_err(probability_error)?);
    }
    let mut draws = Vec::with_capacity(n_draws * p);
    for s in 0..n_draws {
        for column in &columns {
            draws.push(column[s]);
        }
    }
    let proposal = GaussianProposal::new(fit.map.clone(), covariance).map_err(state_error)?;
    let cancelled = || ctx.cancellation.is_cancelled();
    ReweightedGlmState::start(spec.clone(), lineage, Arc::from(draws), &proposal, rows, &cancelled)
        .map_err(state_error)
}

fn start_state(
    spec: &Spec,
    request: &UpdateRequest,
    seed: u64,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<Retained, RecalcRunError> {
    match (spec, &request.observations) {
        (Spec::Hierarchical(spec), observations @ UpdateObservations::Grouped { .. }) => {
            let rows = observations.grouped().unwrap_or_default();
            HierarchicalNormalState::start(spec.clone(), &request.lineage, &rows)
                .map(Retained::Hierarchical)
                .map_err(state_error)
        }
        (Spec::Glm(spec), observations @ UpdateObservations::Glm { .. }) => {
            let rows = observations.glm().unwrap_or_default();
            start_glm(spec, request.n_draws(), &request.lineage, &rows, seed, ctx)
                .map(Retained::Glm)
        }
        _ => Err(RecalcRunError::Request(RecalcRequestCode::UpdateInvalidObservations)),
    }
}

fn law_of(retained: &Retained, request: &UpdateRequest) -> Result<UpdateLaw, RecalcRunError> {
    match (retained, &request.model) {
        (Retained::Hierarchical(state), UpdateModel::HierarchicalNormal { target, .. }) => {
            let summary = state.summary().map_err(state_error)?;
            let (mean, variance) = match target {
                None => (summary.grand_mean, summary.grand_mean_variance),
                Some(label) => {
                    let group = summary.group(label).ok_or_else(invalid_model)?;
                    (group.mean, group.variance)
                }
            };
            Ok(UpdateLaw::ExactMixture {
                mean,
                standard_deviation: variance.max(0.0).sqrt(),
                support_points: summary.tau_support.len(),
            })
        }
        (Retained::Glm(state), UpdateModel::ReweightedGlm { target, .. }) => {
            if *target >= state.spec().width() {
                return Err(invalid_model());
            }
            let summary = state.summary();
            let spec = request.summary;
            Ok(UpdateLaw::WeightedDraws {
                mean: summary.mean[*target],
                standard_deviation: summary.standard_deviation[*target],
                lower_quantile: state
                    .quantile(*target, spec.lower_probability)
                    .map_err(state_error)?,
                upper_quantile: state
                    .quantile(*target, spec.upper_probability)
                    .map_err(state_error)?,
                probability_below: state
                    .probability_below(*target, spec.threshold)
                    .map_err(state_error)?,
                draws: summary.draws,
                effective_sample_size: summary.effective_sample_size,
            })
        }
        _ => Err(RecalcRunError::Request(RecalcRequestCode::UpdateSpecificationChanged)),
    }
}

/// Refuses a request whose rows exceed the execution's work limit or whose workspace the
/// execution's memory cannot admit.
fn admit_update_work(
    request: &UpdateRequest,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<(), RecalcRunError> {
    let work_limit = ctx.composition_work_limit();
    match &request.model {
        UpdateModel::ReweightedGlm { n_draws, prior_mean, .. } => {
            if !within_reweight_work(
                request.observations.len(),
                *n_draws,
                prior_mean.len(),
                work_limit,
            ) {
                return Err(RecalcRunError::Request(RecalcRequestCode::LimitsExceeded));
            }
        }
        UpdateModel::HierarchicalNormal { .. } => {
            let rows = request.observations.len();
            if !u64::try_from(rows).is_ok_and(|rows| rows <= work_limit) {
                return Err(RecalcRunError::Request(RecalcRequestCode::LimitsExceeded));
            }
            if grouped_workspace_exceeds(ctx, rows) {
                return Err(RecalcRunError::Request(RecalcRequestCode::MemoryBudgetExceeded));
            }
        }
    }
    Ok(())
}

/// The retained state after appending the request's observations to the live one.
fn append_state(
    old: Option<&UpdateLive>,
    spec: &Spec,
    request: &UpdateRequest,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<Retained, RecalcRunError> {
    let live = old.ok_or(RecalcRunError::Request(RecalcRequestCode::UpdateNoRetainedState))?;
    if let UpdateModel::ReweightedGlm { n_draws, prior_mean, .. } = &request.model
        && glm_workspace_exceeds(
            ctx,
            live.retained.observations().saturating_add(request.observations.len()),
            prior_mean.len(),
            *n_draws,
        )
    {
        return Err(RecalcRunError::Request(RecalcRequestCode::MemoryBudgetExceeded));
    }
    let mut retained = live.retained.clone();
    let cancelled = || ctx.cancellation.is_cancelled();
    retained.update(spec, &request.lineage, &request.observations, &cancelled)?;
    Ok(retained)
}

/// Start or extend the retained likelihood state under the shared plan.
///
/// A start builds the state from the supplied observations; an append adds disjoint new
/// observations to the retained state under the same specification and lineage. Both return
/// the actual work of the call.
///
/// # Errors
/// A malformed request, an append without a retained state, a reused observation identity, a
/// changed specification or lineage, degenerate reweighting
/// ([`RecalcRequestCode::UpdateRequiresRefit`]), budgets, or receipts. A refused call leaves
/// the session as it was.
pub fn execute_update_with_receipt(
    session: &mut UpdateSession,
    request: &UpdateRequest,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<UpdateOutcome, RecalcRunError> {
    let (scoped, publication) = super::recalc_receipt::begin_recalc_publication(
        Some(ctx),
        match request.model {
            UpdateModel::HierarchicalNormal { .. } => {
                crate::planner::lowered::ProgramCell::RecalculationHierarchicalUpdate
            }
            UpdateModel::ReweightedGlm { .. } => {
                crate::planner::lowered::ProgramCell::RecalculationReweightedUpdate
            }
        },
        "antecedent.recalc_update.UpdateSession.execute",
    )?;
    if ctx.cancellation.is_cancelled() {
        return Err(RecalcRunError::Request(RecalcRequestCode::Cancelled));
    }
    request.validate()?;
    let spec = request.spec()?;
    admit_update_work(request, &scoped)?;
    let digest = spec.digest();
    let (prior_snapshot, seed) = match request.step {
        UpdateStep::Start => (Vec::new(), ctx.rng.master_seed()),
        UpdateStep::Append => {
            let live = session
                .live
                .as_ref()
                .ok_or(RecalcRunError::Request(RecalcRequestCode::UpdateNoRetainedState))?;
            (live.snapshot.clone(), live.seed)
        }
    };
    let observation_bytes = request.observations.bytes();
    let snapshot = StageIdentity::of(
        "incremental.snapshot.v1",
        &[prior_snapshot.as_slice(), observation_bytes.as_slice()],
    );
    let identities = request.identities(&digest, seed, snapshot);
    let plan = update_plan(&session.previous, &identities, session.boundary);
    if !plan.is_executable() {
        return Err(RecalcRunError::Refused(Box::new(plan)));
    }
    let old = session.live.as_ref();
    let mut recorder = ReceiptRecorder::charged_to(ctx);
    if recomputed(&plan, Stage::Identification) {
        recorder.record(Counter::Identification, 1);
    }
    let mut absorbed = 0;
    let mut refit = false;
    let retained = if recomputed(&plan, Stage::ScoreArtifact) {
        let retained = match request.step {
            UpdateStep::Start => {
                refit = old.is_some();
                absorbed = request.observations.len();
                start_state(&spec, request, seed, &scoped)?
            }
            UpdateStep::Append => {
                absorbed = request.observations.len();
                append_state(old, &spec, request, &scoped)?
            }
        };
        recorder.record(Counter::ModelFit, 1);
        if request.step == UpdateStep::Start {
            // Only a start draws; an append reweights the draws it retains and emits none.
            recorder.record(Counter::PosteriorDraw, retained.draw_rows());
        }
        retained
    } else {
        old.ok_or(RecalcRunError::NoLiveState(Stage::ScoreArtifact))?.retained.clone()
    };
    let law = if recomputed(&plan, Stage::Law) {
        let law = law_of(&retained, request)?;
        recorder.record(Counter::LawSummary, 1);
        law
    } else {
        old.ok_or(RecalcRunError::NoLiveState(Stage::Law))?.law.clone()
    };
    let decision = if recomputed(&plan, Stage::Decision) {
        decide(
            LawValue { ate: law.mean(), std_error: law.standard_deviation() },
            request.utility,
            &mut recorder,
        )?
    } else {
        old.ok_or(RecalcRunError::NoLiveState(Stage::Decision))?.decision
    };
    let receipt = recorder.finish(&plan)?;
    let work = UpdateWork {
        observations_absorbed: absorbed,
        observations_total: retained.observations(),
        refit,
    };
    let observation_ids = retained.observation_ids();
    session.live = Some(UpdateLive {
        retained,
        snapshot: snapshot.as_bytes().to_vec(),
        seed,
        law: law.clone(),
        decision,
    });
    session.previous = identities;
    session.boundary = Boundary::InProcess;
    publication.finish(Ok(UpdateOutcome { plan, receipt, law, decision, work, observation_ids }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hierarchical(
        step: UpdateStep,
        ids: Vec<u64>,
        groups: &[&str],
        values: Vec<f64>,
    ) -> UpdateRequest {
        UpdateRequest {
            model: UpdateModel::HierarchicalNormal {
                within_variance: 1.0,
                grand_mean_prior: Some((0.0, 25.0)),
                tau_support: vec![0.0, 0.5, 1.0, 2.0],
                tau_probabilities: vec![0.25; 4],
                target: None,
            },
            lineage: "cohort".into(),
            step,
            observations: UpdateObservations::Grouped {
                ids,
                groups: groups.iter().map(|g| (*g).to_owned()).collect(),
                values,
            },
            summary: PosteriorSummarySpec::default(),
            utility: UtilitySpec { benefit_per_unit: 1.0, cost: 0.0 },
        }
    }

    /// A start on one value in each of two groups and an append of a third value reach the
    /// hand posterior of a point-mass between-group scale of 1 with within variance 1 and a
    /// flat grand mean: group a (values 2 and 4, variance 1/2 for its mean, weight 2/3 on its
    /// mean) and group b (value 0, variance 1, weight 1/2 on its value) give precisions 2/3 and
    /// 1/2, a grand mean 12/7 with variance 6/7, and group a effect
    /// 2/3 * 3 + 1/3 * 12/7 = 18/7 with variance 2/3 * 1/2 + (1/3)^2 * 6/7 = 3/7.
    #[test]
    fn hierarchical_update_matches_the_hand_posterior_over_all_observations() {
        let ctx = antecedent_core::ExecutionContext::for_tests(3);
        let point_mass = |step, ids: Vec<u64>, groups: &[&str], values: Vec<f64>, target| {
            let mut request = hierarchical(step, ids, groups, values);
            request.model = UpdateModel::HierarchicalNormal {
                within_variance: 1.0,
                grand_mean_prior: None,
                tau_support: vec![1.0],
                tau_probabilities: vec![1.0],
                target,
            };
            request
        };
        let mut session = UpdateSession::new();
        let started = execute_update_with_receipt(
            &mut session,
            &point_mass(UpdateStep::Start, vec![0, 1], &["a", "b"], vec![2.0, 0.0], None),
            &ctx,
        )
        .unwrap();
        assert_eq!(started.receipt.totals().identifications, 1);
        let grand = execute_update_with_receipt(
            &mut session,
            &point_mass(UpdateStep::Append, vec![2], &["a"], vec![4.0], None),
            &ctx,
        )
        .unwrap();
        assert_eq!(grand.receipt.totals().identifications, 0);
        assert_eq!(grand.receipt.totals().model_fits, 1);
        assert_eq!((grand.work.observations_absorbed, grand.work.observations_total), (1, 3));
        let UpdateLaw::ExactMixture { mean, standard_deviation, support_points } = grand.law else {
            panic!("a hierarchical update summarizes an exact mixture");
        };
        assert_eq!(support_points, 1);
        assert!((mean - 12.0 / 7.0).abs() < 1e-12, "{mean}");
        assert!(
            (standard_deviation - (6.0_f64 / 7.0).sqrt()).abs() < 1e-12,
            "{standard_deviation}"
        );
        // The group-a effect, by the same retained statistics after a re-summary request.
        let mut targeted = UpdateSession::new();
        execute_update_with_receipt(
            &mut targeted,
            &point_mass(
                UpdateStep::Start,
                vec![0, 1],
                &["a", "b"],
                vec![2.0, 0.0],
                Some("a".into()),
            ),
            &ctx,
        )
        .unwrap();
        let group = execute_update_with_receipt(
            &mut targeted,
            &point_mass(UpdateStep::Append, vec![2], &["a"], vec![4.0], Some("a".into())),
            &ctx,
        )
        .unwrap();
        assert!((group.law.mean() - 18.0 / 7.0).abs() < 1e-12, "{}", group.law.mean());
        assert!(
            (group.law.standard_deviation() - (3.0_f64 / 7.0).sqrt()).abs() < 1e-12,
            "{}",
            group.law.standard_deviation()
        );
        session.check_against_batch().unwrap();
    }

    #[test]
    fn one_group_is_refused_with_its_own_code_until_a_second_group_arrives() {
        let ctx = antecedent_core::ExecutionContext::for_tests(1);
        let mut session = UpdateSession::new();
        let single = hierarchical(UpdateStep::Start, vec![0, 1], &["a", "a"], vec![1.0, 1.2]);
        assert!(matches!(
            execute_update_with_receipt(&mut session, &single, &ctx),
            Err(RecalcRunError::Request(RecalcRequestCode::UpdateTooFewGroups))
        ));
        assert!(!session.is_live());
        let two = hierarchical(UpdateStep::Start, vec![0, 1], &["a", "b"], vec![1.0, 1.2]);
        execute_update_with_receipt(&mut session, &two, &ctx).unwrap();
    }

    #[test]
    fn the_reweighting_work_bound_uses_checked_arithmetic() {
        let limit = antecedent_core::ExecutionContext::DEFAULT_COMPOSITION_WORK_LIMIT;
        assert!(within_reweight_work(1_000, 4_000, 2, limit));
        assert!(!within_reweight_work(1_000_000, 100_000, 64, limit));
        assert!(!within_reweight_work(usize::MAX, usize::MAX, usize::MAX, u64::MAX));
    }

    #[test]
    fn observation_order_and_values_enter_the_snapshot_identity() {
        #[derive(Clone, Debug, PartialEq)]
        struct Obs {
            id: u64,
            group: &'static str,
            value: f64,
        }
        let observations = [
            Obs { id: 0, group: "a", value: 1.0 },
            Obs { id: 1, group: "b", value: 2.0 },
            Obs { id: 2, group: "a", value: 4.0 },
        ];
        crate::identity_laws::ordered_laws(&observations, |items| {
            let grouped = UpdateObservations::Grouped {
                ids: items.iter().map(|item| item.id).collect(),
                groups: items.iter().map(|item| item.group.to_owned()).collect(),
                values: items.iter().map(|item| item.value).collect(),
            };
            Some(grouped.bytes())
        });
        crate::identity_laws::bit_exact(|value| {
            let grouped = UpdateObservations::Grouped {
                ids: vec![0],
                groups: vec!["a".to_owned()],
                values: vec![value],
            };
            Some(grouped.bytes())
        });
        let aligned = UpdateObservations::Grouped {
            ids: vec![0, 1],
            groups: vec!["a".to_owned(), "b".to_owned()],
            values: vec![1.0, 2.0],
        };
        let extra_group = UpdateObservations::Grouped {
            ids: vec![0, 1],
            groups: vec!["a".to_owned(), "b".to_owned(), "c".to_owned()],
            values: vec![1.0, 2.0],
        };
        let short_group = UpdateObservations::Grouped {
            ids: vec![0, 1, 2],
            groups: vec!["a".to_owned(), "b".to_owned()],
            values: vec![1.0, 2.0],
        };
        assert_ne!(aligned.bytes(), extra_group.bytes());
        assert_ne!(aligned.bytes(), short_group.bytes());
        assert_ne!(extra_group.bytes(), short_group.bytes());
    }

    #[test]
    fn an_update_counts_no_identification_and_equals_the_batch_start() {
        let ctx = antecedent_core::ExecutionContext::for_tests(1);
        let mut session = UpdateSession::new();
        let first = hierarchical(
            UpdateStep::Start,
            vec![0, 1, 2, 3],
            &["a", "a", "b", "b"],
            vec![1.0, 1.2, -0.3, 0.1],
        );
        let started = execute_update_with_receipt(&mut session, &first, &ctx).unwrap();
        assert_eq!(started.receipt.totals().identifications, 1);
        let next = hierarchical(UpdateStep::Append, vec![10, 11], &["a", "b"], vec![0.9, -0.2]);
        let updated = execute_update_with_receipt(&mut session, &next, &ctx).unwrap();
        assert_eq!(updated.receipt.totals().identifications, 0);
        assert!(!updated.work.refit);
        assert_eq!(updated.work.observations_total, 6);
        let all = hierarchical(
            UpdateStep::Start,
            vec![0, 1, 2, 3, 10, 11],
            &["a", "a", "b", "b", "a", "b"],
            vec![1.0, 1.2, -0.3, 0.1, 0.9, -0.2],
        );
        let batch = execute_update_with_receipt(&mut UpdateSession::new(), &all, &ctx).unwrap();
        assert_eq!(updated.law, batch.law);
        session.check_against_batch().unwrap();
        let reused = hierarchical(UpdateStep::Append, vec![10], &["a"], vec![0.0]);
        assert!(matches!(
            execute_update_with_receipt(&mut session, &reused, &ctx),
            Err(RecalcRunError::Request(RecalcRequestCode::UpdateObservationsReused))
        ));
    }
}

#[cfg(test)]
mod glm_tests {
    use super::*;

    const INTERCEPT: f64 = 0.4;
    const SLOPE: f64 = 1.1;

    fn logistic_rows(from: u64, to: u64) -> (Vec<u64>, Vec<Vec<f64>>, Vec<f64>) {
        let (mut ids, mut design, mut outcomes) = (Vec::new(), Vec::new(), Vec::new());
        for i in from..to {
            // A fixed low-discrepancy sequence for the covariate and the outcome draw.
            let x = ((i * 37) % 101) as f64 / 50.0 - 1.0;
            let u = ((i * 7919 + 13) % 1000) as f64 / 1000.0;
            let p = 1.0 / (1.0 + (-(INTERCEPT + SLOPE * x)).exp());
            ids.push(i);
            design.push(vec![1.0, x]);
            outcomes.push(f64::from(u < p));
        }
        (ids, design, outcomes)
    }

    fn glm_request(step: UpdateStep, from: u64, to: u64, min_ess_fraction: f64) -> UpdateRequest {
        let (ids, design, outcomes) = logistic_rows(from, to);
        UpdateRequest {
            model: UpdateModel::ReweightedGlm {
                family: UpdateGlmFamily::Logistic,
                prior_mean: vec![0.0, 0.0],
                prior_variance: vec![4.0, 4.0],
                n_draws: 4000,
                min_ess_fraction,
                target: 1,
            },
            lineage: "trial".into(),
            step,
            observations: UpdateObservations::Glm { ids, design, outcomes },
            summary: PosteriorSummarySpec::default(),
            utility: UtilitySpec { benefit_per_unit: 1.0, cost: 0.0 },
        }
    }

    /// Posterior mean of the slope by exact enumeration over a fine grid.
    fn grid_slope_mean(n: u64) -> f64 {
        let (_, design, outcomes) = logistic_rows(0, n);
        let (mut total, mut weighted) = (0.0, 0.0);
        let steps = 240;
        for a in 0..=steps {
            let b0 = -6.0 + 12.0 * f64::from(a) / f64::from(steps);
            for b in 0..=steps {
                let b1 = -6.0 + 12.0 * f64::from(b) / f64::from(steps);
                let mut log_density = -0.5 * (b0 * b0 + b1 * b1) / 4.0;
                for (row, y) in design.iter().zip(&outcomes) {
                    let eta = b0 * row[0] + b1 * row[1];
                    log_density += y * eta - (1.0 + eta.exp()).ln();
                }
                let w = log_density.exp();
                total += w;
                weighted += w * b1;
            }
        }
        weighted / total
    }

    #[test]
    fn reweighted_update_matches_batch_weights_and_exact_enumeration() {
        let ctx = antecedent_core::ExecutionContext::for_tests(11);
        let mut session = UpdateSession::new();
        let started = execute_update_with_receipt(
            &mut session,
            &glm_request(UpdateStep::Start, 0, 40, 0.05),
            &ctx,
        )
        .unwrap();
        assert_eq!(started.receipt.totals().identifications, 1);
        let updated = execute_update_with_receipt(
            &mut session,
            &glm_request(UpdateStep::Append, 40, 60, 0.05),
            &ctx,
        )
        .unwrap();
        assert_eq!(updated.receipt.totals().identifications, 0);
        assert_eq!(updated.work.observations_absorbed, 20);
        assert_eq!(updated.work.observations_total, 60);
        assert!(!updated.work.refit);
        // Exact at the retained draws: the weights equal the batch weights over all 60 rows.
        session.check_against_batch().unwrap();
        // Within Monte Carlo error of the exact posterior over all 60 rows.
        let UpdateLaw::WeightedDraws { mean, effective_sample_size, .. } = updated.law else {
            panic!("a GLM update summarizes weighted draws");
        };
        assert!((mean - grid_slope_mean(60)).abs() < 0.08, "{mean} vs {}", grid_slope_mean(60));
        assert!(effective_sample_size > 200.0);
    }

    #[test]
    fn degenerate_reweighting_requires_a_refit_and_leaves_the_state() {
        let ctx = antecedent_core::ExecutionContext::for_tests(11);
        let mut session = UpdateSession::new();
        execute_update_with_receipt(&mut session, &glm_request(UpdateStep::Start, 0, 6, 0.3), &ctx)
            .unwrap();
        let before = session.observation_ids().unwrap();
        let refused = execute_update_with_receipt(
            &mut session,
            &glm_request(UpdateStep::Append, 6, 400, 0.3),
            &ctx,
        );
        assert!(matches!(
            refused,
            Err(RecalcRunError::Request(RecalcRequestCode::UpdateRequiresRefit))
        ));
        assert_eq!(session.observation_ids().unwrap(), before);
    }

    #[test]
    fn only_a_start_counts_emitted_draws_and_a_changed_draw_count_is_a_new_specification() {
        let ctx = antecedent_core::ExecutionContext::for_tests(11);
        let mut session = UpdateSession::new();
        let started = execute_update_with_receipt(
            &mut session,
            &glm_request(UpdateStep::Start, 0, 40, 0.05),
            &ctx,
        )
        .unwrap();
        assert_eq!(started.receipt.totals().posterior_draws, 4000);
        let mut redrawn = glm_request(UpdateStep::Append, 40, 50, 0.05);
        if let UpdateModel::ReweightedGlm { n_draws, .. } = &mut redrawn.model {
            *n_draws = 2000;
        }
        assert!(matches!(
            execute_update_with_receipt(&mut session, &redrawn, &ctx),
            Err(RecalcRunError::Request(RecalcRequestCode::UpdateSpecificationChanged))
        ));
        let appended = execute_update_with_receipt(
            &mut session,
            &glm_request(UpdateStep::Append, 40, 50, 0.05),
            &ctx,
        )
        .unwrap();
        assert_eq!(appended.receipt.totals().posterior_draws, 0);
        assert_eq!(appended.receipt.totals().model_fits, 1);
    }

    #[test]
    fn excess_reweighting_work_is_refused_before_any_draw() {
        // 40 rows × (draws + width) × width exceeds a context ceiling of one thousand operations.
        let ctx =
            antecedent_core::ExecutionContext::for_tests(11).with_composition_work_limit(1_000);
        let request = glm_request(UpdateStep::Start, 0, 40, 0.05);
        assert!(matches!(
            execute_update_with_receipt(&mut UpdateSession::new(), &request, &ctx),
            Err(RecalcRunError::Request(RecalcRequestCode::LimitsExceeded))
        ));
    }

    #[test]
    fn premise_breaks_are_typed_for_a_glm_state() {
        let ctx = antecedent_core::ExecutionContext::for_tests(11);
        let mut session = UpdateSession::new();
        let append = glm_request(UpdateStep::Append, 40, 50, 0.05);
        assert!(matches!(
            execute_update_with_receipt(&mut session, &append, &ctx),
            Err(RecalcRunError::Request(RecalcRequestCode::UpdateNoRetainedState))
        ));
        execute_update_with_receipt(
            &mut session,
            &glm_request(UpdateStep::Start, 0, 40, 0.05),
            &ctx,
        )
        .unwrap();
        let reused = glm_request(UpdateStep::Append, 30, 50, 0.05);
        assert!(matches!(
            execute_update_with_receipt(&mut session, &reused, &ctx),
            Err(RecalcRunError::Request(RecalcRequestCode::UpdateObservationsReused))
        ));
        let mut relineaged = glm_request(UpdateStep::Append, 40, 50, 0.05);
        relineaged.lineage = "other".into();
        assert!(matches!(
            execute_update_with_receipt(&mut session, &relineaged, &ctx),
            Err(RecalcRunError::Request(RecalcRequestCode::UpdateLineageChanged))
        ));
        let mut respecified = glm_request(UpdateStep::Append, 40, 50, 0.05);
        if let UpdateModel::ReweightedGlm { prior_variance, .. } = &mut respecified.model {
            *prior_variance = vec![9.0, 9.0];
        }
        assert!(matches!(
            execute_update_with_receipt(&mut session, &respecified, &ctx),
            Err(RecalcRunError::Request(RecalcRequestCode::UpdateSpecificationChanged))
        ));
        // The refused calls left the retained state; the original append still succeeds.
        execute_update_with_receipt(
            &mut session,
            &glm_request(UpdateStep::Append, 40, 50, 0.05),
            &ctx,
        )
        .unwrap();
    }
}
