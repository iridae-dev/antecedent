//! Design-ranking facade: candidate signals, preposterior EVSI with a cost mapping, and the
//! durable `design_ranking_v1` ranking artifact.
//!
//! A caller declares the decision (terminal actions, an affine utility in a scalar state, a
//! finite prior or a conjugate normal belief), the candidate studies and, for each, a signal
//! provider: a native Gaussian-mean or binomial family, or an external provider with attested
//! values (a supplied likelihood updated natively, an externally computed posterior, or
//! externally computed per-branch decision values). [`evaluate`] binds each external
//! declaration to the exact signal request it is evaluated for (so its request fingerprint is
//! Antecedent's, never the supplier's), runs the existing `ReduceDecisionRegret` preposterior
//! path through [`evaluate_evsi`], and seals the result as a [`DesignRankingArtifactWire`].
//!
//! Provider trust is never upgraded here: an external signal is at most
//! `externally_attested` and is never reported as natively replayed. The cost-to-utility
//! mapping must be supplied explicitly; value and cost are otherwise reported separately.
//! Monte Carlo error coverage and rank guarantees are `not_measured`, and an exact-integration
//! EVSI is a point-only value.
//!
//! [`evaluate_for_study`] binds the evaluation to a lowered program: the study is compiled
//! for the request through [`Study::compile_evsi_program`] first, which refuses a study whose
//! statistical program publishes no parameter posterior and a Monte Carlo store the
//! admission pool cannot hold, and the evaluation carries that program's identity. The
//! request's own program passes its support gate (`propagation_chain.evsi_attached_decision`) before the engine runs.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_contract::{
    ExternalCapability, ExternalRefusal, ExternalScientificObject, ExternalTrustState,
    ProviderObjectIdentity, ScientificQuantity, SignalProviderContract,
};
use antecedent_core::{ExecutionContext, NotSupported, SemanticDigest};
use antecedent_design::decision::Utility;
use antecedent_design::design_ranking_artifact::{AlignedDecisionPriorWire, SealInputs};
use antecedent_design::evsi::{
    CostToUtilityMap, EvsiCandidate, EvsiError, EvsiReport, EvsiRequest, StudyCostSpec,
    evaluate_evsi_with_context,
};
use antecedent_design::ranking::{RankingError, StructuralCandidate};
use antecedent_design::signal::{
    ExternalDecisionValues, ExternalLaw, ExternalPosteriorRows, ExternalSignal, ExternalSignalBody,
    NativeBinomialSignal, NativeGaussianMeanSignal, SignalError, SignalLimits, SignalProvider,
    SignalRequest,
};
use antecedent_design::{
    AffineUtility, CandidateDesign, DecisionPrior, DecisionProblem, DesignCost, DesignRankConfig,
    GridUtility, SamplingPlan, StudyCost,
};
use antecedent_io::quantity_wire::ScientificQuantityWire;
use serde::{Deserialize, Serialize};

use crate::analysis::mechanism_revision::StackedDecisionPrior;
use crate::analysis::supplied_identity::{Declaration, Wire};
use crate::analysis::supplied_terminal::{
    FamilyPublication, admit_compile, enter_family, enter_lowered_program, lower_family,
};
use crate::planner::PhysicalExecutionPlan;
use crate::planner::lowered::ProgramCell;
use crate::support::DeferredPublications;
use crate::support::unit::{SupportKey, UnitId, require_program};
use crate::{CausalError, CompileCause, Study};

#[allow(deprecated, reason = "re-exports the deprecated accessor at its earlier path")]
pub use antecedent_design::design_ranking_artifact::design_ranking_calibration;
pub use antecedent_design::design_ranking_artifact::{
    ConsumeExpectation, ConsumedCandidate, ConsumedDesignRanking, DESIGN_RANKING_ARTIFACT_KIND,
    DESIGN_RANKING_ARTIFACT_VERSION, DesignRankingArtifactError, DesignRankingArtifactWire,
    EvsiCandidateWire, ReplayKind, consume_expecting, consume_wire,
};
/// Deprecated: admits the artifact without an identity its consumer retained.
///
/// [`consume_expecting`] admits only the retained artifact. This form calls
/// `antecedent_design::design_ranking_artifact::consume` unchanged and is removed in 4.0.
///
/// # Errors
///
/// As `antecedent_design::design_ranking_artifact::consume`.
#[deprecated(since = "3.1.0", note = "use consume_expecting with a RetainedArtifactIdentity")]
pub fn consume(
    bytes: &[u8],
    expectation: &ConsumeExpectation,
) -> Result<ConsumedDesignRanking, DesignRankingArtifactError> {
    antecedent_design::design_ranking_artifact::consume(bytes, expectation)
}

/// [`consume_expecting`] under the caller's `ctx`: a constrained Monte Carlo value is
/// re-simulated only when its replicates times table fit `ctx.composition_work_limit()`;
/// a larger replay is bound but reported as not replayed.
///
/// # Errors
///
/// As [`consume_expecting`].
pub fn consume_in_expecting(
    bytes: &[u8],
    expectation: &ConsumeExpectation,
    ctx: &ExecutionContext,
    retained: &antecedent_io_core::RetainedArtifactIdentity,
) -> Result<ConsumedDesignRanking, DesignRankingArtifactError> {
    antecedent_core::numerical_admission::with_context(ctx, || {
        antecedent_design::design_ranking_artifact::consume_with_work_limit_expecting(
            bytes,
            expectation,
            &antecedent_design::design_ranking_artifact::DesignRankingReadLimits::within(ctx),
            ctx.composition_work_limit(),
            retained,
        )
    })
}
pub use antecedent_design::ranking::{DesignRankingBasis, RankingRecord};
pub use antecedent_design::signal::{SignalTrustLabel, SignalUpdateMode};

fn default_mc_error_tolerance() -> f64 {
    1e-3
}

fn default_tie_tolerance() -> f64 {
    1e-12
}

fn default_max_candidates() -> usize {
    antecedent_design::design_ranking_artifact::MAX_RANKING_CANDIDATES
}

/// The belief the decision is made under.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PriorDeclWire {
    /// Equally weighted draws of the scalar decision state.
    Draws {
        /// Prior draws.
        states: Vec<f64>,
    },
    /// Draws of the scalar decision state with their own masses, normalized by the engine: a
    /// finite mixture such as the structures of a stacked composition.
    WeightedDraws {
        /// Prior draws.
        states: Vec<f64>,
        /// One nonnegative mass per draw, finite and not all zero.
        weights: Vec<f64>,
        /// Identity of the belief the draws come from. When declared, every candidate's
        /// signal must name it as its prior.
        #[serde(default)]
        identity: Option<String>,
    },
    /// The structures of a stacked composition as a belief over the decision state: one
    /// stacking weight per structure and `draws_per_structure` draws of the state under each,
    /// structure-major, every row carrying mass `weights[k] / draws_per_structure`. The engine
    /// rebuilds the belief from these parts and computes its identity itself; every candidate's
    /// signal must name that identity as its prior. The weights are a predictive mixture fitted
    /// on validation evidence, not probabilities that a structure is true.
    StackedStructures {
        /// Structure labels in candidate order.
        labels: Vec<String>,
        /// One stacking weight per structure, summing to one.
        weights: Vec<f64>,
        /// Draws of the state under each structure.
        draws_per_structure: usize,
        /// The draws, `labels.len() * draws_per_structure` of them.
        states: Vec<f64>,
    },
    /// Conjugate normal belief; needs a Gaussian-mean signal and no constraints.
    Normal {
        /// Prior mean.
        mean: f64,
        /// Prior variance.
        variance: f64,
    },
}

/// The decision problem: terminal actions with `U(a, theta) = intercept_a + slope_a * theta`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionDeclWire {
    /// Identity of the decision contract the problem implements.
    pub contract_identity: String,
    /// Exact decision state, when the declaration is bound to a scientific quantity.
    #[serde(default)]
    pub state_quantity: Option<ScientificQuantityWire>,
    /// Utility unit.
    pub utility_unit: String,
    /// Terminal action identities.
    pub action_ids: Vec<String>,
    /// Per-action intercepts (empty when `utility_table` is declared).
    #[serde(default)]
    pub intercepts: Vec<f64>,
    /// Per-action slopes (empty when `utility_table` is declared).
    #[serde(default)]
    pub slopes: Vec<f64>,
    /// The utilities as an explicit table over the states the decision was evaluated
    /// at, instead of an affine function of the state. Needs a prior of draws that
    /// all lie on the table's states; nothing is interpolated between them.
    #[serde(default)]
    pub utility_table: Option<UtilityTableDeclWire>,
    /// Full terminal contract and retained joint prior for a compiler-derived utility table.
    #[serde(default)]
    pub aligned_prior: Option<AlignedDecisionPriorWire>,
    /// Belief.
    pub prior: PriorDeclWire,
}

/// Utilities tabulated over the states a decision was evaluated at.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UtilityTableDeclWire {
    /// The evaluated states, distinct.
    pub states: Vec<f64>,
    /// `rows[action][state]`, one row per action in `action_ids` order.
    pub rows: Vec<Vec<f64>>,
}

/// Declared study cost.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CostDeclWire {
    /// Amount.
    pub amount: f64,
    /// Unit.
    pub unit: String,
}

/// Cost-to-utility mapping.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CostMapDeclWire {
    /// Unit study costs are declared in.
    pub cost_unit: String,
    /// Utility unit of the decision.
    pub utility_unit: String,
    /// Utility per unit cost.
    pub utility_per_cost: f64,
}

/// Exact scientific request declared for one candidate's signal.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SignalDeclWire {
    /// Prior identity the update consumes.
    pub prior_id: String,
    /// State coordinate.
    pub state_quantity: ScientificQuantityWire,
    /// Observation coordinate.
    pub observation_quantity: ScientificQuantityWire,
    /// RNG seed.
    pub rng_seed: u64,
    /// Evidence lineage identities.
    pub evidence_lineage: Vec<String>,
    /// Conditional-independence assumption identity.
    pub conditional_independence: String,
    /// Largest sample size (default: the engine's limit).
    #[serde(default)]
    pub max_sample_size: Option<u64>,
    /// Largest enumerated support (default: the engine's limit).
    #[serde(default)]
    pub max_support: Option<usize>,
}

impl SignalDeclWire {
    /// Validate and fingerprint a candidate-specific signal request before supplying a law.
    ///
    /// # Errors
    /// A malformed declaration or a request the candidate cannot admit is refused.
    pub fn fingerprint(
        self,
        candidate_id: String,
        sample_size: u64,
    ) -> Result<String, DesignRankingError> {
        let request = self.into_request(candidate_id, sample_size)?;
        request.validate()?;
        Ok(request.fingerprint())
    }

    fn into_request(
        self,
        candidate_id: String,
        sample_size: u64,
    ) -> Result<SignalRequest, DesignRankingError> {
        let defaults = SignalLimits::default();
        Ok(SignalRequest {
            candidate_id,
            prior_id: self.prior_id,
            state_quantity: quantity(self.state_quantity)?,
            observation_quantity: quantity(self.observation_quantity)?,
            sample_size,
            rng_seed: self.rng_seed,
            evidence_lineage: self.evidence_lineage,
            conditional_independence: self.conditional_independence,
            limits: SignalLimits {
                max_sample_size: self.max_sample_size.unwrap_or(defaults.max_sample_size),
                max_support: self.max_support.unwrap_or(defaults.max_support),
            },
        })
    }
}

/// The law an external provider attests.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum ExternalLawDeclWire {
    /// Predictive law over the prior draws, updated natively.
    Likelihood {
        /// Prior draws the law is defined on.
        states: Vec<f64>,
        /// Possible observation values.
        statistics: Vec<f64>,
        /// `probabilities[y][k] = P(statistic_y | state_k)`.
        probabilities: Vec<Vec<f64>>,
    },
    /// Externally computed posterior over the equally weighted prior draws.
    Posterior {
        /// Prior draws.
        states: Vec<f64>,
        /// Possible observation values.
        statistics: Vec<f64>,
        /// Predictive probability of each observation.
        predictive: Vec<f64>,
        /// `posterior[y][k] = P(state_k | statistic_y)`.
        posterior: Vec<Vec<f64>>,
    },
    /// Externally computed posteriors over the original prior rows, one per enumerated or
    /// simulated observation; the terminal decision is re-optimized on each one under the
    /// decision's utilities and statewise constraints.
    PosteriorRows {
        /// Signal state of every prior row, in the prior's order.
        states: Vec<f64>,
        /// Prior mass of every row the provider updated.
        weights: Vec<f64>,
        /// The observation behind each posterior.
        statistics: Vec<f64>,
        /// Predictive mass of each observation of an exhaustive enumeration; absent for
        /// equally weighted simulated draws of the predictive law.
        #[serde(default)]
        branch_masses: Option<Vec<f64>>,
        /// `posterior[r][k] = P(row_k | observation_r)`.
        posterior: Vec<Vec<f64>>,
    },
    /// Externally computed per-branch decision values.
    DecisionValues {
        /// Probability of each branch.
        branch_probabilities: Vec<f64>,
        /// Action identities naming the value columns.
        action_ids: Vec<String>,
        /// `values[branch][action]`.
        values: Vec<Vec<f64>>,
    },
}

/// The provider declared for a candidate.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ProviderDeclWire {
    /// Native Gaussian sample mean.
    GaussianMean {
        /// Per-observation noise variance.
        noise_variance: f64,
    },
    /// Native binomial.
    Binomial,
    /// External provider with attested values; never native.
    External(Box<ExternalDeclWire>),
}

/// An external provider's attested object. The request fingerprint is bound by Antecedent
/// to the exact request evaluated; the `attested_*` fields state what the supplier's object
/// was produced for (default: the candidate's own), so a supplier answering another
/// candidate, prior or sample size is refused rather than silently rebound.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExternalDeclWire {
    /// Provider service or model identity.
    pub provider_id: String,
    /// Object identity within the provider.
    pub object_id: String,
    /// Provider version.
    pub version_id: String,
    /// Data or model snapshot.
    pub snapshot_id: String,
    /// Party attesting the values.
    pub attestor: String,
    /// The attested law.
    pub law: ExternalLawDeclWire,
    /// Candidate the supplier's object was produced for.
    #[serde(default)]
    pub attested_candidate_id: Option<String>,
    /// Prior the supplier's object was produced for.
    #[serde(default)]
    pub attested_prior_id: Option<String>,
    /// Sample size the supplier's law was produced for.
    #[serde(default)]
    pub attested_sample_size: Option<u64>,
    /// Supplier-attested exact request fingerprint.
    #[serde(default)]
    pub attested_request_fingerprint: Option<String>,
    /// Supplier-attested state coordinate, if explicitly provided.
    #[serde(default)]
    pub attested_state: Option<ScientificQuantityWire>,
    /// Supplier-attested observation coordinate, if explicitly provided.
    #[serde(default)]
    pub attested_observation: Option<ScientificQuantityWire>,
}

/// One candidate study.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateDeclWire {
    /// Stable semantic identity.
    pub semantic_id: String,
    /// Observations the candidate collects.
    pub sample_size: u64,
    /// Declared cost.
    pub cost: CostDeclWire,
    /// Exact signal request.
    pub signal: SignalDeclWire,
    /// Signal provider.
    pub provider: ProviderDeclWire,
    /// Identities of existing observations the study would reuse.
    #[serde(default)]
    pub reused_observation_ids: Vec<String>,
}

/// Monte Carlo ranking configuration.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MonteCarloDeclWire {
    /// Minimum batches before an early stop.
    pub min_batches: u32,
    /// Maximum batches.
    pub max_batches: u32,
    /// Batch size.
    pub batch_size: u32,
    /// Rank uncertainty threshold.
    pub rank_uncertainty_threshold: f64,
}

/// A declared EVSI/ranking evaluation.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DesignRankingRequestWire {
    /// Decision problem.
    pub decision: DecisionDeclWire,
    /// Candidates, in any order.
    pub candidates: Vec<CandidateDeclWire>,
    /// Cost-to-utility mapping; absent means value and cost are reported separately.
    #[serde(default)]
    pub cost_map: Option<CostMapDeclWire>,
    /// Refuse instead of reporting separately when no mapping is supplied.
    #[serde(default)]
    pub require_net_value: bool,
    /// Observation identities the prior already summarizes.
    #[serde(default)]
    pub prior_observation_ids: Vec<String>,
    /// Digests of the source distributions behind the prior and the external laws.
    #[serde(default)]
    pub source_digests: Vec<String>,
    /// RNG seed of the evaluation.
    pub rng_seed: u64,
    /// Standard error at or below which a Monte Carlo estimate is converged.
    #[serde(default = "default_mc_error_tolerance")]
    pub mc_error_tolerance: f64,
    /// Gap at or below which two candidates are tied.
    #[serde(default = "default_tie_tolerance")]
    pub tie_tolerance: f64,
    /// Search bound on candidates evaluated.
    #[serde(default = "default_max_candidates")]
    pub max_candidates: usize,
    /// Monte Carlo configuration (default: the engine's).
    #[serde(default)]
    pub monte_carlo: Option<MonteCarloDeclWire>,
}

/// One candidate of the structural (no probabilistic model) ordering.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StructuralCandidateDeclWire {
    /// Stable semantic identity.
    pub semantic_id: String,
    /// The planner verified the candidate sufficient for the failed query.
    pub verified_sufficient: bool,
    /// Cost units.
    pub cost_units: u64,
    /// Sample budget.
    pub sample_budget: u64,
}

/// Why a declared ranking cannot be evaluated or consumed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DesignRankingError {
    /// The declaration is malformed.
    #[error("design_ranking.invalid_request: {0}")]
    InvalidRequest(String),
    /// A candidate signal does not identify the belief the ranking declares.
    #[error("design_ranking.signal_belief_mismatch: {0}")]
    SignalBeliefMismatch(String),
    /// The EVSI evaluation refused.
    #[error(transparent)]
    Evsi(#[from] EvsiError),
    /// The ranking or artifact refused.
    #[error(transparent)]
    Artifact(#[from] DesignRankingArtifactError),
    /// The structural ordering refused.
    #[error(transparent)]
    Ranking(#[from] RankingError),
    /// Compiling the study for the request refused.
    #[error(transparent)]
    Compile(CausalError),
    /// The requested ranking publisher has not earned support.
    #[error(transparent)]
    Support(#[from] NotSupported),
}

impl From<SignalError> for DesignRankingError {
    fn from(error: SignalError) -> Self {
        Self::Evsi(EvsiError::Signal(error))
    }
}

impl DesignRankingError {
    /// Structured refusal, or `None` for a serialization failure (corruption, truncation)
    /// and for a compile refusal other than a decision-carrier refusal (read it through
    /// `Display`).
    #[must_use]
    pub fn refusal(&self) -> Option<ExternalRefusal> {
        match self {
            Self::InvalidRequest(message) => Some(ExternalRefusal {
                offending: Some(message.clone()),
                ..ExternalRefusal::new(
                    antecedent_core::reason_code!("invalid_argument"),
                    "declare",
                    antecedent_core::reason_details::design_ranking::INVALID_REQUEST,
                )
            }),
            Self::SignalBeliefMismatch(message) => Some(ExternalRefusal {
                offending: Some(message.clone()),
                ..ExternalRefusal::new(
                    antecedent_core::reason_code!("invalid_argument"),
                    "declare",
                    antecedent_core::reason_details::design_ranking::SIGNAL_BELIEF_MISMATCH,
                )
            }),
            Self::Evsi(
                EvsiError::Cancelled
                | EvsiError::Design(antecedent_design::DesignError::Resource(_)),
            ) => None,
            Self::Evsi(error) => Some(error.to_refusal()),
            Self::Artifact(error) => error.refusal(),
            Self::Ranking(error) => Some(error.to_refusal()),
            Self::Compile(error) => compile_refusal(error),
            Self::Support(error) => Some(
                ExternalRefusal::new(error.code(), "evaluate", error.detail)
                    .with_expected(error.missing.join(", ")),
            ),
        }
    }
}

/// The decision-carrier refusal of a compile, as a bind-stage refusal.
fn compile_refusal(error: &CausalError) -> Option<ExternalRefusal> {
    let CausalError::Rejected(failure) = error.peeled() else {
        return None;
    };
    let CompileCause::Decision(refusal) = failure.cause() else {
        return None;
    };
    Some(
        ExternalRefusal::new(refusal.code, "bind", refusal.detail)
            .with_expected(refusal.demanded.as_str())
            .with_supplied(refusal.realization)
            .with_remedy(refusal.next_attempt.sentence()),
    )
}

fn invalid(message: impl Into<String>) -> DesignRankingError {
    DesignRankingError::InvalidRequest(message.into())
}

/// Every candidate's signal must measure the decision's own state quantity.
pub(crate) fn require_signal_states_match(
    state: &ScientificQuantity,
    candidates: &[EvsiCandidate],
) -> Result<(), DesignRankingError> {
    for candidate in candidates {
        if state.require_same_coordinate(&candidate.signal_request.state_quantity).is_err() {
            return Err(invalid(format!(
                "candidate {:?} signal state does not match the decision state quantity",
                candidate.semantic_id
            )));
        }
    }
    Ok(())
}

fn quantity(wire: ScientificQuantityWire) -> Result<ScientificQuantity, DesignRankingError> {
    ScientificQuantity::try_from(wire).map_err(invalid)
}

impl ExternalLawDeclWire {
    /// The operations the declared law supplies.
    fn capabilities(&self) -> Vec<ExternalCapability> {
        match self {
            Self::Likelihood { .. } => vec![
                ExternalCapability::Sample,
                ExternalCapability::Factor,
                ExternalCapability::Update,
            ],
            Self::Posterior { .. } | Self::PosteriorRows { .. } | Self::DecisionValues { .. } => {
                vec![ExternalCapability::Sample, ExternalCapability::Update]
            }
        }
    }
}

impl From<ExternalLawDeclWire> for ExternalLaw {
    fn from(wire: ExternalLawDeclWire) -> Self {
        match wire {
            ExternalLawDeclWire::Likelihood { states, statistics, probabilities } => {
                Self::Likelihood { states, statistics, probabilities }
            }
            ExternalLawDeclWire::Posterior { states, statistics, predictive, posterior } => {
                Self::Posterior { states, statistics, predictive, posterior }
            }
            ExternalLawDeclWire::PosteriorRows {
                states,
                weights,
                statistics,
                branch_masses,
                posterior,
            } => Self::PosteriorRows(ExternalPosteriorRows {
                states,
                weights,
                statistics,
                branch_masses,
                posterior,
            }),
            ExternalLawDeclWire::DecisionValues { branch_probabilities, action_ids, values } => {
                Self::DecisionValues(ExternalDecisionValues {
                    branch_probabilities,
                    action_ids,
                    values,
                })
            }
        }
    }
}

fn external_provider(
    request: &SignalRequest,
    declared: ExternalDeclWire,
) -> Result<Arc<dyn SignalProvider>, DesignRankingError> {
    let ExternalDeclWire {
        provider_id,
        object_id,
        version_id,
        snapshot_id,
        attestor,
        law,
        attested_candidate_id,
        attested_prior_id,
        attested_sample_size,
        attested_request_fingerprint,
        attested_state,
        attested_observation,
    } = declared;
    if attested_request_fingerprint.is_some_and(|fingerprint| fingerprint != request.fingerprint())
    {
        return Err(invalid("external provider attested request fingerprint does not match"));
    }
    if attested_state
        .map(quantity)
        .transpose()?
        .is_some_and(|q| q.require_same_coordinate(&request.state_quantity).is_err())
        || attested_observation
            .map(quantity)
            .transpose()?
            .is_some_and(|q| q.require_same_coordinate(&request.observation_quantity).is_err())
    {
        return Err(invalid(
            "external provider attested coordinates do not match the signal request",
        ));
    }
    // The checked external signal and update is its own published output, consumed by the
    // ranking that values the candidate.
    let publication = crate::analysis::supplied_terminal::nested_family(
        None,
        crate::planner::lowered::ProgramCell::DesignExternalSignal,
    )?;
    let capabilities = law.capabilities();
    // The attested payload is bound to the exact request it is evaluated for: the request
    // fingerprint is computed here, never supplied by the provider.
    let object = ExternalScientificObject::Signal(SignalProviderContract {
        identity: ProviderObjectIdentity {
            provider_id,
            object_id,
            version_id,
            snapshot_id,
            request_id: request.fingerprint(),
        },
        candidate_id: attested_candidate_id.unwrap_or_else(|| request.candidate_id.clone()),
        prior_id: attested_prior_id.unwrap_or_else(|| request.prior_id.clone()),
        observation: request.observation_quantity.clone(),
        capabilities,
    });
    let trust = ExternalTrustState::attest(&object, &attestor)
        .map_err(|e| invalid(format!("external provider declaration: {e:?}")))?;
    let body = ExternalSignalBody {
        sample_size: attested_sample_size.unwrap_or(request.sample_size),
        state_quantity: request.state_quantity.clone(),
        observation_quantity: request.observation_quantity.clone(),
        law: ExternalLaw::from(law),
    };
    let signal = ExternalSignal::new(object, trust, body)?;
    publication.returned();
    Ok(Arc::new(signal))
}

fn provider_for(
    provider: ProviderDeclWire,
    request: &SignalRequest,
) -> Result<Arc<dyn SignalProvider>, DesignRankingError> {
    match provider {
        ProviderDeclWire::GaussianMean { noise_variance } => Ok(Arc::new(
            NativeGaussianMeanSignal::new(noise_variance)
                .map_err(|e| invalid(format!("gaussian_mean: {e}")))?,
        )),
        ProviderDeclWire::Binomial => Ok(Arc::new(NativeBinomialSignal)),
        ProviderDeclWire::External(declared) => external_provider(request, *declared),
    }
}

impl TryFrom<CandidateDeclWire> for EvsiCandidate {
    type Error = DesignRankingError;

    fn try_from(declared: CandidateDeclWire) -> Result<Self, Self::Error> {
        let CandidateDeclWire {
            semantic_id,
            sample_size,
            cost,
            signal,
            provider,
            reused_observation_ids,
        } = declared;
        let signal_request = signal.into_request(semantic_id.clone(), sample_size)?;
        let provider = provider_for(provider, &signal_request)?;
        Ok(Self {
            semantic_id,
            design: CandidateDesign::IncreaseSamplingRate(SamplingPlan {
                additional_samples: sample_size,
                cost: DesignCost::zero(),
                tag: 0,
            }),
            signal_request,
            provider,
            cost: StudyCostSpec { amount: cost.amount, unit: cost.unit },
            reused_observation_ids,
        })
    }
}

/// The decision problem and belief of a declaration, with the identities the request carries.
struct Decision {
    problem: DecisionProblem<usize, f64>,
    prior: DecisionPrior<f64>,
    contract_identity: String,
    utility_unit: String,
    action_ids: Vec<String>,
    state_quantity: Option<ScientificQuantity>,
    aligned_prior: Option<AlignedDecisionPriorWire>,
}

// Each latent state keeps its original row index even when several rows share
// the same observed signal parameter.
struct AlignedUtility {
    signal_states: Vec<f64>,
    rows: Vec<Vec<f64>>,
}

impl Utility<usize, f64> for AlignedUtility {
    fn evaluate_batch(
        &self,
        actions: &[usize],
        states: &[f64],
        out: &mut [f64],
    ) -> Result<(), antecedent_design::DesignError> {
        if states != self.signal_states || out.len() != actions.len().saturating_mul(states.len()) {
            return Err(antecedent_design::DesignError::Shape(
                "aligned utility needs the original ordered prior rows".into(),
            ));
        }
        for (&action, output) in actions.iter().zip(out.chunks_exact_mut(states.len())) {
            let row = self.rows.get(action).ok_or_else(|| {
                antecedent_design::DesignError::Shape("unknown aligned utility action".into())
            })?;
            output.copy_from_slice(row);
        }
        Ok(())
    }
}

impl DecisionDeclWire {
    /// A stack-of-structures belief becomes the weighted draws it stands for, under the identity
    /// the engine recomputes from its labels, weights and draws; the stack is returned beside it
    /// so the sealed ranking keeps its kind.
    fn lower_stacked_structures(
        mut self,
    ) -> Result<(Self, Option<StackedDecisionPrior>), DesignRankingError> {
        let placeholder = PriorDeclWire::Draws { states: Vec::new() };
        match std::mem::replace(&mut self.prior, placeholder) {
            PriorDeclWire::StackedStructures { labels, weights, draws_per_structure, states } => {
                let m = draws_per_structure;
                if m == 0 || labels.len().checked_mul(m) != Some(states.len()) {
                    return Err(invalid(
                        "a stacked belief carries draws_per_structure draws for every label",
                    ));
                }
                let nested: Vec<Vec<f64>> = states.chunks_exact(m).map(<[f64]>::to_vec).collect();
                let belief = StackedDecisionPrior::validated(labels, weights, nested)
                    .map_err(|e| invalid(format!("stacked belief: {e:?}")))?;
                let (states, weights) = belief.weighted_rows();
                self.prior = PriorDeclWire::WeightedDraws {
                    states,
                    weights,
                    identity: Some(belief.identity()),
                };
                Ok((self, Some(belief)))
            }
            other => {
                self.prior = other;
                Ok((self, None))
            }
        }
    }
}

impl TryFrom<DecisionDeclWire> for Decision {
    type Error = DesignRankingError;

    fn try_from(decision: DecisionDeclWire) -> Result<Self, Self::Error> {
        let DecisionDeclWire {
            contract_identity,
            state_quantity,
            utility_unit,
            action_ids,
            intercepts,
            slopes,
            utility_table,
            aligned_prior,
            prior,
        } = decision;
        let actions: Vec<usize> = (0..action_ids.len()).collect();
        let mut aligned_weights = None;
        let problem: DecisionProblem<usize, f64> = if let Some(aligned) = &aligned_prior {
            if !intercepts.is_empty() || !slopes.is_empty() || utility_table.is_some() {
                return Err(invalid("aligned priors require compiler-derived utilities"));
            }
            let state = state_quantity.as_ref().ok_or_else(|| invalid("missing signal state"))?;
            let (signal_states, rows, weights, constraints) =
                aligned.lower_with_rows(&contract_identity, &utility_unit, &action_ids, state)?;
            if !matches!(&prior, PriorDeclWire::Draws { states } if *states == signal_states) {
                return Err(invalid("signal states differ from the aligned prior rows"));
            }
            aligned_weights = weights;
            let mut problem = DecisionProblem::new(
                actions,
                Arc::new(AlignedUtility { signal_states, rows }),
                vec![],
            );
            problem.statewise_constraints = constraints;
            problem
        } else if let Some(table) = utility_table {
            if !intercepts.is_empty() || !slopes.is_empty() {
                return Err(invalid(
                    "declare the utility as an affine function or as a table, not both",
                ));
            }
            if !matches!(prior, PriorDeclWire::Draws { .. } | PriorDeclWire::WeightedDraws { .. }) {
                return Err(invalid("a tabulated utility needs a prior of draws on its states"));
            }
            if table.rows.len() != action_ids.len() {
                return Err(invalid("a utility table needs one row per action"));
            }
            let utility = GridUtility::new(table.states, table.rows)
                .map_err(|e| invalid(format!("utility table: {e}")))?;
            DecisionProblem::new(actions, Arc::new(utility), vec![])
        } else {
            let utility = AffineUtility::new(intercepts, slopes)
                .map_err(|e| invalid(format!("utility: {e}")))?;
            DecisionProblem::new(actions, Arc::new(utility), vec![])
        };
        let prior = match prior {
            PriorDeclWire::Draws { states } => match aligned_weights {
                Some(weights)
                    if weights
                        .windows(2)
                        .any(|w| w[0].partial_cmp(&w[1]) != Some(std::cmp::Ordering::Equal)) =>
                {
                    DecisionPrior::WeightedDraws { states, weights }
                }
                _ => DecisionPrior::Draws(states),
            },
            PriorDeclWire::WeightedDraws { states, weights, .. } => {
                if states.is_empty()
                    || states.len() != weights.len()
                    || weights.iter().any(|w| !w.is_finite() || *w < 0.0)
                    || !weights.iter().sum::<f64>().is_finite()
                    || weights.iter().sum::<f64>() <= 0.0
                {
                    return Err(invalid(
                        "weighted draws need one finite nonnegative mass per draw and a positive total",
                    ));
                }
                DecisionPrior::WeightedDraws { states, weights }
            }
            PriorDeclWire::Normal { mean, variance } => DecisionPrior::Normal { mean, variance },
            PriorDeclWire::StackedStructures { .. } => {
                return Err(invalid("a stacked belief is lowered before the decision is built"));
            }
        };
        let state_quantity = state_quantity.map(quantity).transpose()?;
        Ok(Self {
            problem,
            prior,
            contract_identity,
            utility_unit,
            action_ids,
            state_quantity,
            aligned_prior,
        })
    }
}

/// The prepared problem, belief and request of a declaration.
struct Prepared {
    problem: DecisionProblem<usize, f64>,
    prior: DecisionPrior<f64>,
    /// The stack of structures the belief is, when it is one.
    stacked: Option<StackedDecisionPrior>,
    request: EvsiRequest,
    source_digests: Vec<String>,
    state_quantity: Option<ScientificQuantity>,
    aligned_prior: Option<AlignedDecisionPriorWire>,
    /// The routes whose valuation the ranking performs, published once it returns.
    valuations: Vec<ProgramCell>,
}

impl Prepared {
    /// Pass the support gate of every valuation route the ranking performs.
    fn enter_valuations(&self) -> Result<Vec<FamilyPublication>, DesignRankingError> {
        self.valuations
            .iter()
            .map(|cell| crate::analysis::supplied_terminal::nested_family(None, *cell))
            .collect::<Result<Vec<_>, _>>()
            .map_err(DesignRankingError::from)
    }
}

/// Publish the valuation routes when the ranking they belong to returned a value.
fn publish_valuations<T, E>(valuations: Vec<FamilyPublication>, result: &Result<T, E>) {
    if result.is_ok() {
        for publication in valuations {
            publication.returned();
        }
    }
}

impl TryFrom<DesignRankingRequestWire> for Prepared {
    type Error = DesignRankingError;

    #[allow(clippy::too_many_lines)] // one field-by-field conversion of the wire request
    fn try_from(wire: DesignRankingRequestWire) -> Result<Self, Self::Error> {
        let DesignRankingRequestWire {
            decision,
            candidates,
            cost_map,
            require_net_value,
            prior_observation_ids,
            source_digests,
            rng_seed,
            mc_error_tolerance,
            tie_tolerance,
            max_candidates,
            monte_carlo,
        } = wire;
        let (decision, stacked) = decision.lower_stacked_structures()?;
        let belief_identity = match &decision.prior {
            PriorDeclWire::WeightedDraws { identity, .. } => identity.clone(),
            PriorDeclWire::Draws { .. }
            | PriorDeclWire::Normal { .. }
            | PriorDeclWire::StackedStructures { .. } => None,
        };
        let Decision {
            problem,
            prior,
            contract_identity,
            utility_unit,
            action_ids,
            state_quantity,
            aligned_prior,
        } = Decision::try_from(decision)?;
        let continuous_signal =
            candidates.iter().any(|c| matches!(c.provider, ProviderDeclWire::GaussianMean { .. }));
        let posterior_rows = candidates.iter().any(|c| {
            matches!(
                &c.provider,
                ProviderDeclWire::External(external)
                    if matches!(external.law, ExternalLawDeclWire::PosteriorRows { .. })
            )
        });
        let candidates =
            candidates.into_iter().map(EvsiCandidate::try_from).collect::<Result<Vec<_>, _>>()?;
        if let Some(identity) = &belief_identity
            && candidates.iter().any(|c| c.signal_request.prior_id != *identity)
        {
            return Err(DesignRankingError::SignalBeliefMismatch(
                "candidate signal does not identify the declared belief".into(),
            ));
        }
        if let Some(state) = &state_quantity {
            require_signal_states_match(state, &candidates)?;
            for candidate in &candidates {
                if aligned_prior.as_ref().is_some_and(|prior| {
                    prior.retained_identity != candidate.signal_request.prior_id
                }) {
                    return Err(DesignRankingError::SignalBeliefMismatch(
                        "candidate signal does not identify the retained aligned prior".into(),
                    ));
                }
            }
        }
        let rank_config =
            monte_carlo.map_or_else(DesignRankConfig::default, |mc| DesignRankConfig {
                min_batches: mc.min_batches,
                max_batches: mc.max_batches,
                batch_size: mc.batch_size,
                rank_uncertainty_threshold: mc.rank_uncertainty_threshold,
            });
        let request = EvsiRequest {
            decision_contract_identity: contract_identity,
            utility_unit,
            action_ids,
            candidates,
            cost_map: cost_map.map(|m| CostToUtilityMap {
                cost_unit: m.cost_unit,
                utility_unit: m.utility_unit,
                utility_per_cost: m.utility_per_cost,
            }),
            require_net_value,
            prior_observation_ids,
            rank_config,
            rng_seed,
            mc_error_tolerance,
            tie_tolerance,
            max_candidates,
        };
        // A signal over a retained joint prior is the aligned posterior decision; a continuous
        // signal under the retained decision's constraints and posterior rows valued under the
        // decision's own utilities are valued by their own routes. Each route is published only
        // once its valuation has returned.
        let mut valuations = Vec::new();
        if aligned_prior.is_some() {
            valuations.push(ProgramCell::AlignedPosteriorDecisions);
            if continuous_signal && !problem.statewise_constraints.is_empty() {
                valuations.push(ProgramCell::DesignConstrainedContinuousSignal);
            }
        }
        if posterior_rows {
            valuations.push(ProgramCell::DesignExternalPosteriorRows);
        }
        Ok(Self {
            problem,
            prior,
            stacked,
            request,
            source_digests,
            state_quantity,
            aligned_prior,
            valuations,
        })
    }
}

/// A finished, sealed EVSI ranking.
#[derive(Clone, Debug)]
pub struct DesignRankingEvaluation {
    report: EvsiReport,
    ranking: RankingRecord,
    wire: DesignRankingArtifactWire,
    lowered_program: Option<SemanticDigest>,
}

impl DesignRankingEvaluation {
    /// The preposterior EVSI report (per-candidate values, error, trust, overlap).
    #[must_use]
    pub fn report(&self) -> &EvsiReport {
        &self.report
    }

    /// The order-invariant in-memory ranking value.
    #[must_use]
    pub fn ranking(&self) -> &RankingRecord {
        &self.ranking
    }

    /// The artifact body: everything an independent reader needs to inspect or recompute.
    #[must_use]
    pub fn artifact(&self) -> &DesignRankingArtifactWire {
        &self.wire
    }

    /// What the measurement records say about the products of the design-ranking evaluation unit.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::capability_measurement(
            crate::support::units_generated::PLANNING_DESIGN_RANKING_EVALUATION,
        )
    }

    /// Identity of the lowered program the evaluation was bound to; `None` for an
    /// evaluation of a bare declaration ([`evaluate`]).
    #[must_use]
    pub const fn lowered_program_identity(&self) -> Option<SemanticDigest> {
        self.lowered_program
    }

    /// Artifact digest; unchanged by the order candidates were declared in.
    #[must_use]
    pub fn identity(&self) -> &str {
        &self.wire.digest
    }

    /// Export the checksummed artifact.
    ///
    /// # Errors
    /// A blank artifact id or an oversized payload.
    pub fn export(&self, artifact_id: &str) -> Result<Vec<u8>, DesignRankingArtifactError> {
        self.wire.to_bytes(artifact_id).map_err(DesignRankingArtifactError::Io)
    }
}

/// The question of one ranking evaluation: the whole declared request, by its wire encoding.
fn ranking_question(tag: &str, wire: &DesignRankingRequestWire) -> [u8; 32] {
    let mut declaration = Declaration::new(tag);
    declaration.field("request", &Wire(wire));
    declaration.finish()
}

/// A checked decision, prior and candidate set for study-independent ranking.
pub struct PreparedDesignRanking {
    lowered: Arc<crate::planner::lowered::LoweredProgram>,
    inputs: Prepared,
}

/// Check and retain a ranking declaration without computing information values.
///
/// # Errors
/// A nested public compile, lowering refusal or invalid decision, prior or candidate.
pub fn prepare(
    wire: DesignRankingRequestWire,
    ctx: &ExecutionContext,
) -> Result<PreparedDesignRanking, DesignRankingError> {
    admit_compile(ctx).map_err(DesignRankingError::Compile)?;
    let lowered = lower_family(
        ProgramCell::DesignRankingEvaluation,
        "design_ranking::evaluate",
        ranking_question("antecedent.design_ranking_evaluation.v2", &wire),
    )
    .map_err(DesignRankingError::Compile)?;
    let inputs = Prepared::try_from(wire)?;
    Ok(PreparedDesignRanking { lowered, inputs })
}

impl PreparedDesignRanking {
    /// Recheck the ranking and valuation gates and recompute every score.
    ///
    /// # Errors
    /// The evaluation, support, budget and artifact refusals of [`evaluate`].
    pub fn run(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<DesignRankingEvaluation, DesignRankingError> {
        let (scoped, publication) =
            enter_lowered_program(ctx, ProgramCell::DesignRankingEvaluation, &self.lowered)?;
        run_ranking(&self.inputs, &scoped, publication)
    }
}

/// Evaluate every declared candidate's EVSI through the existing decision-regret path and
/// seal the ranking, under the caller's `ctx`.
///
/// This is the study-independent form: it is a specialized checked path outside the central
/// compiler. It checks the declaration, signal providers, source overlap, cost units and the
/// preposterior integration, and it observes the cancellation and admission pool of `ctx`;
/// it does not compile a lowered program, so the evaluation carries no program identity. Use
/// [`evaluate_for_study`] to bind the ranking to a study's lowered EVSI program.
///
/// # Errors
/// A malformed declaration, a refused signal or provider (wrong candidate, prior, sample
/// size, request fingerprint or incoherent update), source overlap, incompatible cost units
/// or a changed action set, a bound violation, or an artifact that cannot be sealed.
pub fn evaluate(
    wire: DesignRankingRequestWire,
    ctx: &ExecutionContext,
) -> Result<DesignRankingEvaluation, DesignRankingError> {
    let (scoped, publication) = enter_family(
        ctx,
        ProgramCell::DesignRankingEvaluation,
        "design_ranking::evaluate",
        ranking_question("antecedent.design_ranking_evaluation.v2", &wire),
    )?;
    let prepared = Prepared::try_from(wire)?;
    run_ranking(&prepared, &scoped, publication)
}

fn run_ranking(
    prepared: &Prepared,
    scoped: &ExecutionContext,
    publication: FamilyPublication,
) -> Result<DesignRankingEvaluation, DesignRankingError> {
    let valuations = prepared.enter_valuations()?;
    let result = evaluate_prepared(prepared, scoped, None);
    publish_valuations(valuations, &result);
    publication.finish(result)
}

pub(super) fn evaluate_for_evidence_plan(
    wire: DesignRankingRequestWire,
    ctx: &ExecutionContext,
) -> Result<DesignRankingEvaluation, DesignRankingError> {
    require_program(
        ctx,
        &SupportKey::Unit(UnitId::new("planning.design_ranking_evaluation")),
        "evidence_plan ranking dependency",
    )?;
    let prepared = Prepared::try_from(wire)?;
    let valuations = prepared.enter_valuations()?;
    let result = evaluate_prepared(&prepared, ctx, None);
    publish_valuations(valuations, &result);
    result
}

/// Compile `study` as the state belief of the declared EVSI evaluation.
///
/// The plan's lowered program carries the decision and the request (candidates, prior
/// observations, ranking schedule, seed, tolerances and the quoted Monte Carlo store).
/// Nothing is fitted or simulated.
///
/// # Errors
/// A malformed declaration, or [`DesignRankingError::Compile`] when the study publishes no
/// parameter posterior, the Monte Carlo store does not fit the admission pool of `ctx`, or
/// compile otherwise refuses.
pub fn compile_for_study(
    study: &Study,
    wire: DesignRankingRequestWire,
    ctx: &ExecutionContext,
) -> Result<PhysicalExecutionPlan, DesignRankingError> {
    let prepared = Prepared::try_from(wire)?;
    study
        .compile_evsi_program(&prepared.problem, &prepared.request, ctx)
        .map(crate::analysis::CompiledEvsiProgram::into_plan)
        .map_err(DesignRankingError::Compile)
}

/// A checked study and its information-value program before candidate scoring.
pub struct PreparedStudyEvaluation {
    lowered: Arc<crate::planner::lowered::LoweredProgram>,
    study: Study,
    inputs: Prepared,
    compiled: crate::analysis::CompiledEvsiProgram,
    available: u64,
}

/// Bind the same study, decision and candidate set as [`evaluate_for_study`].
///
/// # Errors
/// Invalid declarations, reentry, incompatible carriers or insufficient memory.
pub fn prepare_for_study(
    study: &Study,
    wire: DesignRankingRequestWire,
    ctx: &ExecutionContext,
) -> Result<PreparedStudyEvaluation, DesignRankingError> {
    admit_compile(ctx).map_err(DesignRankingError::Compile)?;
    let lowered = lower_family(
        ProgramCell::DesignRankingEvaluation,
        "design_ranking::evaluate_for_study",
        ranking_question("antecedent.design_ranking_evaluate_for_study.v2", &wire),
    )
    .map_err(DesignRankingError::Compile)?;
    let inputs = Prepared::try_from(wire)?;
    let available = ctx.admission().available().bytes();
    let compiled = study
        .compile_evsi_program(&inputs.problem, &inputs.request, ctx)
        .map_err(DesignRankingError::Compile)?;
    Ok(PreparedStudyEvaluation { lowered, study: study.clone(), inputs, compiled, available })
}

impl PreparedStudyEvaluation {
    /// Inspect the admitted plan without fitting or simulating.
    #[must_use]
    pub const fn plan(&self) -> &PhysicalExecutionPlan {
        self.compiled.plan()
    }

    /// Recheck support, admit the current pool and recompute the sealed ranking.
    ///
    /// # Errors
    /// The same evaluation and resource refusals as [`evaluate_for_study`].
    pub fn run(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<DesignRankingEvaluation, DesignRankingError> {
        let (_, publication) =
            enter_lowered_program(ctx, ProgramCell::DesignRankingEvaluation, &self.lowered)?;
        // Compilation quotes the Monte Carlo store against the current pool.
        let rebound;
        let compiled = if !ctx.cancellation.is_cancelled()
            && ctx.admission().available().bytes() == self.available
        {
            &self.compiled
        } else {
            rebound = self
                .study
                .compile_evsi_program(&self.inputs.problem, &self.inputs.request, ctx)
                .map_err(DesignRankingError::Compile)?;
            &rebound
        };
        run_study_evaluation(&self.inputs, compiled, ctx, publication)
    }
}

/// [`evaluate`], bound to the lowered program of `study` compiled for the request.
///
/// The compile runs first, so a study that cannot carry the request or a store the pool
/// cannot hold refuses before any candidate is scored. The evaluation observes the
/// cancellation of `ctx` and carries the program's identity
/// ([`DesignRankingEvaluation::lowered_program_identity`]).
///
/// # Errors
/// As [`compile_for_study`] and [`evaluate`].
pub fn evaluate_for_study(
    study: &Study,
    wire: DesignRankingRequestWire,
    ctx: &ExecutionContext,
) -> Result<DesignRankingEvaluation, DesignRankingError> {
    let (_, publication) = enter_family(
        ctx,
        ProgramCell::DesignRankingEvaluation,
        "design_ranking::evaluate_for_study",
        ranking_question("antecedent.design_ranking_evaluate_for_study.v2", &wire),
    )?;
    let prepared = Prepared::try_from(wire)?;
    let compiled = study
        .compile_evsi_program(&prepared.problem, &prepared.request, ctx)
        .map_err(DesignRankingError::Compile)?;
    run_study_evaluation(&prepared, &compiled, ctx, publication)
}

fn run_study_evaluation(
    prepared: &Prepared,
    compiled: &crate::analysis::CompiledEvsiProgram,
    ctx: &ExecutionContext,
    publication: FamilyPublication,
) -> Result<DesignRankingEvaluation, DesignRankingError> {
    let lowered = compiled
        .plan()
        .lowered()
        .filter(|lowered| {
            lowered
                .evidence()
                .decision()
                .is_some_and(|decision| decision.information_value().is_some())
        })
        .ok_or_else(|| {
            DesignRankingError::Compile(crate::compile_reason!(
                "route_not_lowered",
                "the plan compiled for an EVSI request carries no value-of-information program"
            ))
        })?;
    let identity = lowered.identity();
    let valuations = prepared.enter_valuations()?;
    let (evaluation, _) =
        DeferredPublications::capture(|| compiled.execute(&prepared.problem, &prepared.prior, ctx));
    let evaluation = evaluation.map_err(|error| match error {
        crate::analysis::claim_decision_programs::TerminalError::Refused(error) => {
            DesignRankingError::Compile(error)
        }
        crate::analysis::claim_decision_programs::TerminalError::Kernel(error) => {
            DesignRankingError::from(error)
        }
    })?;
    let result = seal_prepared(prepared, evaluation, ctx, Some(identity));
    publish_valuations(valuations, &result);
    publication.finish(result)
}

fn evaluate_prepared(
    prepared: &Prepared,
    ctx: &ExecutionContext,
    lowered_program: Option<SemanticDigest>,
) -> Result<DesignRankingEvaluation, DesignRankingError> {
    let evaluation =
        evaluate_evsi_with_context(&prepared.problem, &prepared.prior, &prepared.request, ctx)?;
    seal_prepared(prepared, evaluation, ctx, lowered_program)
}

/// Seal an evaluation of `prepared` into the ranking record and the artifact.
fn seal_prepared(
    prepared: &Prepared,
    evaluation: antecedent_design::evsi::EvaluatedEvsi,
    ctx: &ExecutionContext,
    lowered_program: Option<SemanticDigest>,
) -> Result<DesignRankingEvaluation, DesignRankingError> {
    let report = evaluation.report();
    let seal_inputs = SealInputs {
        problem: &prepared.problem,
        prior: &prepared.prior,
        request: &prepared.request,
        report,
        source_digests: &prepared.source_digests,
    };
    let mut artifact = if prepared.problem.statewise_constraints.is_empty() {
        antecedent_design::design_ranking_artifact::seal_with_context(
            &seal_inputs,
            &evaluation,
            ctx,
        )?
    } else {
        let state =
            prepared.state_quantity.as_ref().ok_or_else(|| invalid("missing aligned state"))?;
        let aligned =
            prepared.aligned_prior.clone().ok_or_else(|| invalid("missing aligned prior"))?;
        antecedent_design::design_ranking_artifact::seal_with_aligned_context(
            &seal_inputs,
            &evaluation,
            ctx,
            ScientificQuantityWire::from(state),
            aligned,
        )?
    };
    if let Some(state) = &prepared.state_quantity {
        artifact.decision.state_quantity = Some(ScientificQuantityWire::from(state));
        artifact.decision.aligned_prior.clone_from(&prepared.aligned_prior);
        artifact.reseal().map_err(DesignRankingArtifactError::from)?;
    }
    let ranking = RankingRecord::from_evsi(report, &prepared.source_digests)?;
    let mut report = evaluation.into_report();
    if let Some(stack) = &prepared.stacked {
        keep_stack_kind(&mut artifact, &mut report, stack)?;
        artifact.reseal().map_err(DesignRankingArtifactError::from)?;
    }
    Ok(DesignRankingEvaluation { report, ranking, wire: artifact, lowered_program })
}

/// A ranking over a stack of structures is sealed as that stack, not as anonymous weighted
/// draws: the sealed prior holds the labels, weights and draws the identity is recomputed from,
/// and every candidate states the predictive stacking assumption in place of the weighted-draws
/// one. The value is the weighted-draws value; only what it is a statement about is declared.
fn keep_stack_kind(
    artifact: &mut DesignRankingArtifactWire,
    report: &mut EvsiReport,
    stack: &StackedDecisionPrior,
) -> Result<(), DesignRankingError> {
    use antecedent_design::design_ranking_artifact::{
        PREDICTIVE_STACKING_PRIOR_ASSUMPTION, PriorWire,
    };
    let (states, masses) = stack.weighted_rows();
    let sealed_as_draws = matches!(
        &artifact.decision.prior,
        PriorWire::WeightedDraws { states: s, weights: w } if *s == states && *w == masses
    );
    if !sealed_as_draws {
        return Err(invalid("the sealed belief differs from the stack it was lowered from"));
    }
    artifact.decision.prior = PriorWire::StackedStructures {
        labels: stack.labels().into_iter().map(str::to_owned).collect(),
        weights: stack.structure_weights().to_vec(),
        draws_per_structure: stack.draws_per_structure() as u64,
        states,
    };
    let restate = |assumptions: &mut Vec<String>| {
        for assumption in assumptions.iter_mut() {
            if assumption == "prior:weighted_draws" {
                PREDICTIVE_STACKING_PRIOR_ASSUMPTION.clone_into(assumption);
            }
        }
    };
    for candidate in &mut artifact.candidates {
        restate(&mut candidate.assumptions);
    }
    for row in &mut report.candidates {
        restate(&mut row.assumptions);
    }
    Ok(())
}

/// The structural ordering when no probabilistic model is supported: verified structural
/// sufficiency, then fewer cost units, then smaller sample budget, then semantic id.
///
/// # Errors
/// No candidates, or a repeated semantic id.
pub fn rank_structural(
    candidates: &[StructuralCandidateDeclWire],
) -> Result<RankingRecord, DesignRankingError> {
    let declared: Vec<StructuralCandidate> = candidates
        .iter()
        .map(|c| StructuralCandidate {
            semantic_id: c.semantic_id.clone(),
            verified_sufficient: c.verified_sufficient,
            cost: StudyCost { units: c.cost_units, sample_budget: c.sample_budget },
        })
        .collect();
    Ok(RankingRecord::from_structural(&declared)?)
}

#[cfg(test)]
mod retained_tests {
    use super::{ConsumeExpectation, consume_in_expecting};
    use antecedent_core::ExecutionContext;
    use antecedent_io_core::RetainedArtifactIdentity;
    use antecedent_io_core::retained_artifact::RETAINED_ARTIFACT_REFUSAL;

    #[test]
    fn consume_in_expecting_binds_the_retained_bytes() {
        let bytes = b"not an artifact".to_vec();
        let retained = RetainedArtifactIdentity::of_bytes(&bytes);
        let expectation = ConsumeExpectation::default();
        let ctx = ExecutionContext::for_tests(7);
        // The retained bytes are admitted past the binding and reach the decoder, which
        // refuses them as malformed rather than as another artifact.
        let admitted = consume_in_expecting(&bytes, &expectation, &ctx, &retained).unwrap_err();
        assert!(!format!("{admitted:?}").contains(RETAINED_ARTIFACT_REFUSAL), "{admitted:?}");
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        let refused = consume_in_expecting(&bytes, &expectation, &ctx, &other).unwrap_err();
        assert!(format!("{refused:?}").contains(RETAINED_ARTIFACT_REFUSAL), "{refused:?}");
    }
}

#[cfg(test)]
mod question_tests {
    use super::*;

    fn wire(variance: f64) -> DesignRankingRequestWire {
        DesignRankingRequestWire {
            decision: DecisionDeclWire {
                contract_identity: "contract".into(),
                state_quantity: None,
                utility_unit: "points".into(),
                action_ids: vec!["a".into(), "b".into()],
                intercepts: vec![0.0, 1.0],
                slopes: vec![1.0, 0.0],
                utility_table: None,
                aligned_prior: None,
                prior: PriorDeclWire::Normal { mean: 0.0, variance },
            },
            candidates: Vec::new(),
            cost_map: None,
            require_net_value: false,
            prior_observation_ids: Vec::new(),
            source_digests: Vec::new(),
            rng_seed: 1,
            mc_error_tolerance: default_mc_error_tolerance(),
            tie_tolerance: default_tie_tolerance(),
            max_candidates: default_max_candidates(),
            monte_carlo: None,
        }
    }

    #[test]
    fn a_ranking_question_binds_the_declared_request_and_its_entry() {
        let tag = "antecedent.design_ranking_evaluation.v2";
        assert_eq!(ranking_question(tag, &wire(1.0)), ranking_question(tag, &wire(1.0)));
        assert_ne!(ranking_question(tag, &wire(1.0)), ranking_question(tag, &wire(2.0)));
        assert_ne!(
            ranking_question(tag, &wire(1.0)),
            ranking_question("antecedent.design_ranking_evaluate_for_study.v2", &wire(1.0))
        );
    }
}
