//! One decision from a cluster trial, a temporal period effect, a Bayesian cost
//! model, and an uncertain endpoint-to-margin bridge.
//!
//! The trial is the cluster-randomized Neyman route. The period effect is the
//! checked two-step temporal history, and its variance is the square of the
//! standard error that route's balanced-unit interval publishes. The cost model
//! is the conjugate Gaussian posterior. The margin is an affine scientific
//! bridge with declared mapping uncertainty and slope-source covariance. The
//! decision is the expectation of an affine utility of their joint linear
//! combination. The three inputs are estimated apart, so independence is the
//! default recorded dependence and the cross-terms are zero. A caller who has
//! a declared joint covariance supplies its identity and off-diagonal terms
//! instead, and the matrix is checked symmetric and positive semidefinite
//! before it is used. The bridge dependence stays on the margin.
//!
//! A new utility recomputes the decision and refits no trial, mechanism, or
//! posterior. A new prior refits the cost posterior. A new period refits the
//! temporal mechanisms. Withdrawing the trial withdraws the margin and the
//! decision and leaves the temporal and cost claims.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "flagship_authority.rs"]
mod authority;
use antecedent_contract::evidence_ledger::{ObservationId, SourceDeclaration, SourceKind};
pub use authority::{DecisionAuthority, DecisionAuthorityBinding};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;

use antecedent_contract::bridge::{
    AssumptionKind, BridgeAssumption, BridgeContract, BridgeEndpoint, BridgeKind, BridgeMapping,
    BridgeScope, BridgeSource, QuantityClass, SourceMappingDependence, ValueKind,
};
use antecedent_contract::mixed_module::{
    CutFeedback, MixedModulePolicy, MixedModuleRefusal, SharedParameterModel,
};
use antecedent_contract::{
    ClaimDomains, ClaimEnvelope, ClaimKind, DomainStatus, ExternalRefusal, InputRole,
    PropagationOperation, QuantityRole, ReasoningView, ScientificQuantity, SlotAvailability,
};
use antecedent_core::recalc::{Stage, StageStatus};
use antecedent_core::{
    CanonicalWriter, ContractIdentities, ExecutionContext, RandomizationDesign,
    RandomizedEffectQuery, SemanticDigest, VariableId,
};
use antecedent_data::TabularData;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_eval::{
    DecisionEvalError, DecisionResult, MeanEstimate, MeanSource,
};
use antecedent_estimate::temporal_dependent_interval::{DependentIntervalConfig, IntervalMethod};

use super::{
    CompositionGraph, CompositionNode, CompositionVerification, CompositionVerificationRefusal,
    DependencyKind, NodeKind, ObservedEffect,
};
use crate::analysis::joint_law_propagation::{
    JointLawPropagationRefusal, LinearDependence, MomentInput, PropagationClaim,
    consume_joint_law_propagation_artifact, propagate_linear_moments,
};
use crate::analysis::recalc_bayesian::{
    BayesianLaw, BayesianModel, BayesianRequest, BayesianSession, PosteriorSummarySpec,
    execute_bayesian_with_receipt,
};
use crate::analysis::recalc_receipt::{RecalcRunError, UtilitySpec};
use crate::analysis::recalc_temporal::{
    TemporalFunctional, TemporalHistoryWire, TemporalRequest, TemporalRunError, TemporalSession,
    TemporalUnitWire, execute_temporal_with_receipt,
};
use crate::analysis::scientific_bridge::{PreparedScientificBridge, ScientificBridgeRefusal};
use crate::analysis::supplied_identity::{Canonical, Declaration, Wire};
use crate::analysis::supplied_terminal::enter_family;
use crate::planner::lowered::ProgramCell;
use crate::support::DeferredPublications;

use crate::{BayesianConfig, Study};

const SLOPE_VARIANCE: f64 = 0.04;
const POPULATION: &str = "mixed-trial";
const REGIME: &str = "cluster-assignment";
const MARGIN_UNITS: &str = "utility";

/// Why the mixed workflow refused.
#[derive(Debug)]
pub enum FlagshipError {
    /// The exact workflow operation has not earned scientific support.
    NotSupported(antecedent_core::NotSupported),
    /// The cluster-randomized trial refused.
    Cluster(Box<crate::CausalError>),
    /// The temporal period effect refused.
    Temporal(Box<TemporalRunError>),
    /// The Bayesian cost model refused.
    Bayesian(Box<RecalcRunError>),
    /// The endpoint bridge refused to prepare or derive.
    Bridge(Box<ScientificBridgeRefusal>),
    /// The uncertain margin refused.
    Margin(Box<ExternalRefusal>),
    /// The joint combination refused.
    Joint(Box<JointLawPropagationRefusal>),
    /// The decision contract refused.
    Decision(Box<DecisionEvalError>),
    /// Claim withdrawal could not be classified.
    Verification(Box<CompositionVerificationRefusal>),
    /// The claim graph refused.
    Graph(Box<super::GraphError>),
    /// The route thread could not start.
    Thread(Box<std::io::Error>),
    /// The caller's admission pool refused the decision artifact.
    Admission(antecedent_core::execution::AdmissionError),
    /// A decision record or cost identity could not be encoded or decoded.
    Serialization(Box<serde_json::Error>),
    /// A route did not return the object this workflow requires.
    Route(&'static str),
    /// Current evidence authority refused consumption.
    Authority(Box<antecedent_contract::evidence_ledger::LedgerError>),
    /// The declared cross-covariance is not a lawful covariance matrix.
    Dependence(&'static str),
    /// The declared cut or feedback policy cannot be applied to the declared
    /// dependence.
    Policy(&'static str),
}

impl std::fmt::Display for FlagshipError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotSupported(error) => write!(f, "{error}"),
            Self::Authority(error) => write!(f, "{error}"),
            Self::Cluster(error) => write!(f, "{error}"),
            Self::Temporal(error) => write!(f, "{error}"),
            Self::Bayesian(error) => write!(f, "{error}"),
            Self::Bridge(error) => write!(f, "{error}"),
            Self::Margin(error) => write!(f, "{}: {}", error.code, error.detail),
            Self::Joint(error) => write!(f, "{error}"),
            Self::Decision(error) => write!(f, "decision evaluation refused: {error:?}"),
            Self::Verification(error) => write!(f, "{error}"),
            Self::Graph(error) => write!(f, "{error}"),
            Self::Thread(error) => write!(f, "the route thread could not start: {error}"),
            Self::Admission(error) => write!(f, "decision artifact admission refused: {error}"),
            Self::Serialization(error) => write!(f, "decision record serialization: {error}"),
            Self::Route(detail) | Self::Dependence(detail) | Self::Policy(detail) => {
                write!(f, "{detail}")
            }
        }
    }
}

impl std::error::Error for FlagshipError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::NotSupported(error) => Some(error),
            Self::Serialization(error) => Some(error.as_ref()),
            Self::Graph(error) => Some(error.as_ref()),
            Self::Thread(error) => Some(error.as_ref()),
            Self::Admission(error) => Some(error),
            _ => None,
        }
    }
}

impl From<serde_json::Error> for FlagshipError {
    fn from(error: serde_json::Error) -> Self {
        Self::Serialization(Box::new(error))
    }
}

impl From<antecedent_contract::evidence_ledger::LedgerError> for FlagshipError {
    fn from(error: antecedent_contract::evidence_ledger::LedgerError) -> Self {
        Self::Authority(Box::new(error))
    }
}

impl From<crate::CausalError> for FlagshipError {
    fn from(error: crate::CausalError) -> Self {
        Self::Cluster(Box::new(error))
    }
}

impl From<TemporalRunError> for FlagshipError {
    fn from(error: TemporalRunError) -> Self {
        Self::Temporal(Box::new(error))
    }
}

impl From<RecalcRunError> for FlagshipError {
    fn from(error: RecalcRunError) -> Self {
        Self::Bayesian(Box::new(error))
    }
}

impl From<ScientificBridgeRefusal> for FlagshipError {
    fn from(error: ScientificBridgeRefusal) -> Self {
        Self::Bridge(Box::new(error))
    }
}

impl From<ExternalRefusal> for FlagshipError {
    fn from(error: ExternalRefusal) -> Self {
        Self::Margin(Box::new(error))
    }
}

impl From<JointLawPropagationRefusal> for FlagshipError {
    fn from(error: JointLawPropagationRefusal) -> Self {
        Self::Joint(Box::new(error))
    }
}

impl From<DecisionEvalError> for FlagshipError {
    fn from(error: DecisionEvalError) -> Self {
        Self::Decision(Box::new(error))
    }
}

impl From<CompositionVerificationRefusal> for FlagshipError {
    fn from(error: CompositionVerificationRefusal) -> Self {
        Self::Verification(Box::new(error))
    }
}

/// Tolerance on the symmetry and positive semidefiniteness of the joint
/// covariance, relative to the scale of its diagonal.
const COVARIANCE_TOLERANCE: f64 = 1.0e-12;

/// How the cluster margin, the temporal effect, and the cost contrast depend
/// on one another.
#[derive(Clone, Debug, PartialEq)]
pub enum FlagshipDependence {
    /// Estimated apart and declared independent: every cross-term is zero.
    Independent,
    /// A declared joint covariance. The diagonal stays what each route
    /// published; these are the off-diagonal terms.
    Covariance {
        /// Identity of the covariance declaration.
        id: String,
        /// Covariance of the cluster-trial margin and the temporal effect.
        margin_temporal: f64,
        /// Covariance of the cluster-trial margin and the cost contrast.
        margin_cost: f64,
        /// Covariance of the temporal effect and the cost contrast.
        temporal_cost: f64,
    },
    /// The cluster margin and the cost contrast are two modules of one
    /// linear-Gaussian model that share a parameter: the margin estimates the
    /// shared parameter and the cost contrast is that parameter plus a
    /// module-specific term. The margin-cost correlation is not declared; it
    /// is the posterior correlation of the shared parameter and the contrast
    /// under the mixed-module policy the workflow runs with, scaled by the
    /// variances the routes published.
    SharedParameter {
        /// Identity of the shared-parameter declaration.
        id: String,
        /// The two modules, their priors for the shared parameter and their
        /// reconciliation weight.
        model: SharedParameterModel,
        /// Covariance of the cluster-trial margin and the temporal effect.
        margin_temporal: f64,
        /// Covariance of the temporal effect and the cost contrast.
        temporal_cost: f64,
    },
    /// A declared joint covariance whose margin-cost term is a correlation of
    /// the published standard deviations. [`Self::SharedParameter`] resolves to
    /// this under a policy.
    Correlated {
        /// Identity of the declaration, including the policy it was resolved under.
        id: String,
        /// Covariance of the cluster-trial margin and the temporal effect.
        margin_temporal: f64,
        /// Correlation of the cluster-trial margin and the cost contrast.
        margin_cost_correlation: f64,
        /// Covariance of the temporal effect and the cost contrast.
        temporal_cost: f64,
    },
}

impl FlagshipDependence {
    /// The dependence the cost model is fit under for `policy`.
    ///
    /// The cost model shares a parameter with the margin and the temporal
    /// effect. Under a declared cut the cost posterior ignores what flows back
    /// from those outputs, so its two cross-terms are zero; under feedback the
    /// declared cross-terms stand. A coherent joint model keeps the declaration
    /// as given. The cut or feedback name joins the covariance identity, so the
    /// policy is part of the sealed claim.
    fn under(self, policy: &MixedModulePolicy) -> Result<Self, FlagshipError> {
        if let Self::SharedParameter { id, model, margin_temporal, temporal_cost } = self {
            if id.is_empty() {
                return Err(FlagshipError::Dependence("a declared covariance names its identity"));
            }
            let posterior = policy.posterior(&model).map_err(|refusal| match refusal {
                MixedModuleRefusal::InvalidModel(reason) => FlagshipError::Dependence(reason),
                _ => FlagshipError::Policy("the shared-parameter policy is not supported"),
            })?;
            let label = policy.cut_feedback().map_or("joint", |cut| cut.as_str());
            return Ok(Self::Correlated {
                id: format!("{id}#shared_{label}_eta{}", posterior.eta),
                margin_temporal,
                margin_cost_correlation: posterior.theta_contrast_correlation(),
                temporal_cost,
            });
        }
        let Some(cut_feedback) = policy.cut_feedback() else {
            return Ok(self);
        };
        match self {
            Self::Independent => match cut_feedback {
                CutFeedback::Cut => Ok(Self::Independent),
                CutFeedback::Feedback => Err(FlagshipError::Policy(
                    "a feedback policy declares the covariance that carries the feedback",
                )),
                _ => Err(FlagshipError::Policy("the cut or feedback policy is not supported")),
            },
            Self::SharedParameter { .. } => Err(FlagshipError::Policy(
                "a shared-parameter dependence is resolved before a cut or feedback applies",
            )),
            Self::Correlated { id, margin_temporal, margin_cost_correlation, temporal_cost } => {
                // A correlation already resolved under a policy is final.
                Ok(Self::Correlated { id, margin_temporal, margin_cost_correlation, temporal_cost })
            }
            Self::Covariance { id, margin_temporal, margin_cost, temporal_cost } => {
                if id.is_empty() {
                    return Err(FlagshipError::Dependence(
                        "a declared covariance names its identity",
                    ));
                }
                let (margin_cost, temporal_cost) = match cut_feedback {
                    CutFeedback::Cut => (0.0, 0.0),
                    CutFeedback::Feedback => (margin_cost, temporal_cost),
                    _ => {
                        return Err(FlagshipError::Policy(
                            "the cut or feedback policy is not supported",
                        ));
                    }
                };
                Ok(Self::Covariance {
                    id: format!("{id}#cost_{cut_feedback}"),
                    margin_temporal,
                    margin_cost,
                    temporal_cost,
                })
            }
        }
    }

    fn linear(&self) -> LinearDependence {
        match self {
            Self::Independent => LinearDependence::DeclaredIndependent,
            Self::Covariance { id, .. }
            | Self::SharedParameter { id, .. }
            | Self::Correlated { id, .. } => LinearDependence::Covariance { id: id.clone() },
        }
    }

    fn covariance(
        &self,
        margin_variance: f64,
        temporal_variance: f64,
        cost_variance: f64,
    ) -> Result<[f64; 9], FlagshipError> {
        let (id, margin_temporal, margin_cost, temporal_cost) = match self {
            Self::Independent => {
                return Ok(block_covariance(margin_variance, temporal_variance, cost_variance));
            }
            Self::Covariance { id, margin_temporal, margin_cost, temporal_cost } => {
                (id, margin_temporal, *margin_cost, temporal_cost)
            }
            Self::Correlated { id, margin_temporal, margin_cost_correlation, temporal_cost } => {
                if !margin_cost_correlation.is_finite() || margin_cost_correlation.abs() > 1.0 {
                    return Err(FlagshipError::Dependence(
                        "a declared correlation lies in [-1, 1]",
                    ));
                }
                let margin_cost =
                    margin_cost_correlation * (margin_variance * cost_variance).max(0.0).sqrt();
                (id, margin_temporal, margin_cost, temporal_cost)
            }
            Self::SharedParameter { .. } => {
                return Err(FlagshipError::Policy(
                    "a shared-parameter dependence is resolved by its policy before it is used",
                ));
            }
        };
        if id.is_empty() {
            return Err(FlagshipError::Dependence("a declared covariance names its identity"));
        }
        let cross = [*margin_temporal, margin_cost, *temporal_cost];
        if cross.iter().any(|term| !term.is_finite()) {
            return Err(FlagshipError::Dependence("a declared covariance term is finite"));
        }
        let variances = [margin_variance, temporal_variance, cost_variance];
        if variances.iter().any(|variance| !variance.is_finite() || *variance < 0.0) {
            return Err(FlagshipError::Dependence("a route variance is finite and not negative"));
        }
        let matrix = [
            margin_variance,
            *margin_temporal,
            margin_cost,
            *margin_temporal,
            temporal_variance,
            *temporal_cost,
            margin_cost,
            *temporal_cost,
            cost_variance,
        ];
        require_positive_semidefinite(&matrix)?;
        Ok(matrix)
    }
}

/// Require the symmetric `3 x 3` row-major `matrix` to be positive
/// semidefinite within [`COVARIANCE_TOLERANCE`] of its diagonal scale.
fn require_positive_semidefinite(matrix: &[f64; 9]) -> Result<(), FlagshipError> {
    let at = |row: usize, column: usize| matrix[row * 3 + column];
    let scale = (0..3).map(|i| at(i, i)).fold(0.0_f64, f64::max);
    let slack = COVARIANCE_TOLERANCE * scale;
    for i in 0..3 {
        for j in (i + 1)..3 {
            if (at(i, j) - at(j, i)).abs() > slack {
                return Err(FlagshipError::Dependence("a declared covariance is symmetric"));
            }
        }
    }
    // Leading and trailing principal minors of every order: a symmetric matrix
    // is positive semidefinite exactly when all principal minors are not negative.
    let first = |i: usize| at(i, i);
    let second = |i: usize, j: usize| at(i, i) * at(j, j) - at(i, j) * at(j, i);
    let determinant = at(0, 0) * (at(1, 1) * at(2, 2) - at(1, 2) * at(2, 1))
        - at(0, 1) * (at(1, 0) * at(2, 2) - at(1, 2) * at(2, 0))
        + at(0, 2) * (at(1, 0) * at(2, 1) - at(1, 1) * at(2, 0));
    let lawful = (0..3).all(|i| first(i) >= -slack)
        && [(0, 1), (0, 2), (1, 2)].iter().all(|&(i, j)| second(i, j) >= -slack * scale)
        && determinant >= -slack * scale * scale;
    if lawful {
        Ok(())
    } else {
        Err(FlagshipError::Dependence("a declared covariance is positive semidefinite"))
    }
}

/// The cluster-randomized contrast the decision keeps.
#[derive(Clone, Debug)]
struct ClusterFit {
    effect: f64,
    variance: f64,
    design: String,
    uncertainty: String,
    rows: usize,
}

/// The decision, with the joint combination and the bridge dependence attached.
#[derive(Clone, Debug)]
pub struct MixedDecision {
    /// Linear combination under the declared covariance.
    pub joint: PropagationClaim,
    /// Affine margin, including mapping uncertainty and source dependence.
    pub margin: antecedent_contract::bridge::PropagatedUncertainty,
    /// Recorded dependence of the margin, the period effect, and the cost.
    pub dependence: LinearDependence,
    /// Point value the bridge derived before the delta method.
    pub bridge_value: f64,
    /// Variance the temporal interval published for the period effect.
    pub temporal_variance: f64,
    /// Variance the cost posterior published.
    pub cost_variance: f64,
    /// Affine expected-utility comparison of acting and declining.
    pub evaluation: DecisionResult,
}

/// Bytes of the joint combination and the identity retained apart from them.
#[derive(Clone, Debug)]
pub struct DecisionArtifact {
    /// Version 2 authority binding and historical joint-law replay payload.
    pub bytes: Vec<u8>,
    /// Identity a consumer passes back independently of `bytes`.
    pub identity: String,
}

/// A decision rebuilt by replaying an artifact.
#[derive(Clone, Debug)]
pub struct LoadedDecision {
    /// Replayed combination mean.
    pub mean: f64,
    /// Replayed combination variance.
    pub variance: f64,
    /// Decision evaluated again on the replayed mean.
    pub evaluation: DecisionResult,
}

/// Work the utility change measured on the temporal and cost routes.
#[derive(Clone, Copy, Debug)]
pub struct UtilityReplay {
    /// Temporal factor constructions during the utility change.
    pub temporal_factor_builds: u64,
    /// Temporal identifications during the utility change.
    pub temporal_identifications: u64,
    /// Cost-model solves during the utility change.
    pub bayesian_model_fits: u64,
    /// Posterior rows emitted during the utility change.
    pub bayesian_posterior_draws: u64,
    /// Cost-model identifications during the utility change.
    pub bayesian_identifications: u64,
}

/// What a prior change did to the cost model.
#[derive(Clone, Copy, Debug)]
pub struct PriorReplay {
    /// Posterior solves performed for the new prior.
    pub bayesian_model_fits: u64,
    /// Identifications charged to the cost model.
    pub bayesian_identifications: u64,
    /// The posterior stage was recomputed.
    pub score_recomputed: bool,
    /// The identification stage was reused.
    pub identification_reused: bool,
}

/// What a period change did to the temporal route.
#[derive(Clone, Copy, Debug)]
pub struct PeriodReplay {
    /// Factor constructions performed for the new period.
    pub temporal_factor_builds: u64,
    /// Identifications charged to the temporal route.
    pub temporal_identifications: u64,
    /// The mechanism stage was recomputed.
    pub score_recomputed: bool,
    /// The identification stage was reused.
    pub identification_reused: bool,
}

/// Retained trial, period effect, cost posterior, margin, and decision.
pub struct FlagshipWorkflow {
    cluster: ClusterFit,
    cluster_trials: u64,
    temporal: TemporalSession,
    temporal_request: TemporalRequest,
    temporal_effect: f64,
    temporal_variance: f64,
    temporal_means: usize,
    bayesian: BayesianSession,
    bayesian_request: BayesianRequest,
    cost_mean: f64,
    cost_sd: f64,
    cost_draws: usize,
    benefit: f64,
    dependence: FlagshipDependence,
    decision: MixedDecision,
    authority: DecisionAuthority,
}

/// Stack the first fit of every route runs on. The nested study, temporal, and
/// posterior frames together exceed the default test thread stack, so the fit
/// runs on a thread of this size and returns its result. Later replays stay on
/// the caller's thread because the work counters they report are per thread.
const ROUTE_STACK_BYTES: usize = 16 * 1024 * 1024;

fn on_route_stack<T: Send>(
    run: impl FnOnce() -> Result<T, FlagshipError> + Send,
) -> Result<T, FlagshipError> {
    // One scoped thread only for a larger stack: the caller blocks on it, so no parallelism is added and the route admits its own work.
    std::thread::scope(|scope| {
        let handle = crate::support::caller_thread()
            .stack_size(ROUTE_STACK_BYTES)
            .spawn_scoped(scope, run)
            .map_err(|error| FlagshipError::Thread(Box::new(error)))?;
        handle.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })
}

impl FlagshipWorkflow {
    /// Fit every route and the decision at benefit `1` under `dependence`.
    ///
    /// # Errors
    /// A route, bridge, joint combination, or decision refusal, or a declared
    /// covariance that is not symmetric and positive semidefinite.
    pub fn execute(
        ctx: &ExecutionContext,
        dependence: FlagshipDependence,
    ) -> Result<Self, FlagshipError> {
        Self::execute_with_policy(ctx, dependence, &MixedModulePolicy::coherent_joint())
    }

    /// Fit every route and the decision at benefit `1` under `dependence` and a
    /// mixed-module `policy`.
    ///
    /// A cut policy zeroes the cost model's cross-terms with the margin and the
    /// temporal effect; a feedback policy keeps the declared ones. A coherent
    /// joint policy, and any policy over [`FlagshipDependence::Independent`]
    /// that is a cut, give the same decision as [`Self::execute`].
    ///
    /// # Errors
    /// As [`Self::execute`]; also [`FlagshipError::Policy`] when a feedback
    /// policy is paired with [`FlagshipDependence::Independent`], which declares
    /// no covariance to carry the feedback.
    pub fn execute_with_policy(
        ctx: &ExecutionContext,
        dependence: FlagshipDependence,
        policy: &MixedModulePolicy,
    ) -> Result<Self, FlagshipError> {
        let dependence = dependence.under(policy)?;
        let (_, publication) = enter_family(
            ctx,
            ProgramCell::FlagshipMixed,
            "antecedent.analysis.FlagshipWorkflow.execute_with_policy",
            flagship_mixed_question(&dependence, policy),
        )
        .map_err(FlagshipError::NotSupported)?;
        publication.finish(on_route_stack(|| {
            // The worker's fits supply the decision's inputs.
            let (result, _) = DeferredPublications::capture(|| Self::fit(ctx, dependence));
            result
        }))
    }

    fn fit(ctx: &ExecutionContext, dependence: FlagshipDependence) -> Result<Self, FlagshipError> {
        let cluster = fit_cluster(ctx)?;
        let temporal_request = temporal_request(1.0);
        let mut temporal = TemporalSession::new();
        let temporal_out = execute_temporal_with_receipt(&mut temporal, &temporal_request, ctx)?;
        let bayesian_request = cost_request(1.0, 1.0e6);
        let mut bayesian = BayesianSession::new();
        let bayesian_out = execute_bayesian_with_receipt(&mut bayesian, &bayesian_request, ctx)?;
        let temporal_variance = published_temporal_variance(&temporal, ctx)?;
        let decision = compose(
            &cluster,
            temporal_out.recalc.law.ate,
            temporal_variance,
            (bayesian_out.law.mean, bayesian_out.law.standard_deviation),
            1.0,
            &dependence,
            ctx,
        )?;
        let keys = source_keys(&cluster, &temporal_request, &bayesian_request, ctx)?;
        let authority = DecisionAuthority::new(keys, decision.joint.identity())?;
        Ok(Self {
            authority,
            cluster,
            cluster_trials: 1,
            temporal,
            temporal_request,
            temporal_effect: temporal_out.recalc.law.ate,
            temporal_variance,
            temporal_means: temporal_out.means.len(),
            bayesian,
            bayesian_request,
            cost_mean: bayesian_out.law.mean,
            cost_sd: bayesian_out.law.standard_deviation,
            cost_draws: bayesian_out.law.draws,
            benefit: 1.0,
            dependence,
            decision,
        })
    }

    /// The current decision.
    ///
    /// # Errors
    /// Withdrawn, superseded, or untrusted source authority.
    #[must_use = "the decision carries the joint combination and the bridge dependence"]
    pub fn decision(&self) -> Result<&MixedDecision, FlagshipError> {
        self.authority.require_valid()?;
        Ok(&self.decision)
    }

    /// Current caller-held source authority for consuming an exported decision.
    #[must_use]
    pub fn authority(&self) -> &DecisionAuthority {
        &self.authority
    }

    /// Retain current ledger authority independently of the workflow builder.
    #[must_use]
    pub fn into_authority(self) -> DecisionAuthority {
        self.authority
    }

    /// Mutable source authority for withdrawal, supersession or trust loss.
    pub fn authority_mut(&mut self) -> &mut DecisionAuthority {
        &mut self.authority
    }

    /// Cluster-randomized contrasts this workflow has fit.
    #[must_use = "the count is how many times the cluster trial ran"]
    pub const fn cluster_trials(&self) -> u64 {
        self.cluster_trials
    }

    /// Cluster contrast.
    #[must_use = "the contrast is the trial input of the margin"]
    pub const fn cluster_effect(&self) -> f64 {
        self.cluster.effect
    }

    /// Cluster variance bound.
    #[must_use = "the variance is the source moment of the uncertain margin"]
    pub const fn cluster_variance(&self) -> f64 {
        self.cluster.variance
    }

    /// Uncertainty label of the cluster route.
    #[must_use = "the label names the cluster estimator that ran"]
    pub fn cluster_uncertainty(&self) -> &str {
        &self.cluster.uncertainty
    }

    /// Assignment design label of the cluster route.
    #[must_use = "the design label distinguishes the cluster trial"]
    pub fn cluster_design(&self) -> &str {
        &self.cluster.design
    }

    /// Temporal period contrast.
    #[must_use = "the contrast is the temporal input of the decision"]
    pub const fn temporal_effect(&self) -> f64 {
        self.temporal_effect
    }

    /// Sequence means the temporal effect was built from.
    #[must_use = "two means are the active and control sequences of an effect"]
    pub const fn temporal_means(&self) -> usize {
        self.temporal_means
    }

    /// Posterior mean of the cost contrast.
    #[must_use = "the mean is the cost input of the decision"]
    pub const fn cost_mean(&self) -> f64 {
        self.cost_mean
    }

    /// Posterior rows retained for the cost contrast.
    #[must_use = "the row count is the posterior the cost model issued"]
    pub const fn cost_draws(&self) -> usize {
        self.cost_draws
    }

    /// Recompute the decision at `benefit` and refit no causal route.
    ///
    /// The temporal and cost sessions are asked again so their receipts measure
    /// the work. Only their utility stages move.
    ///
    /// # Errors
    /// A non-finite benefit, or a refusal from a reused session or the decision.
    pub fn utility_only(
        &mut self,
        benefit: f64,
        ctx: &ExecutionContext,
    ) -> Result<UtilityReplay, FlagshipError> {
        self.authority.require_valid()?;
        require_finite(benefit)?;
        let (_, publication) = enter_family(
            ctx,
            ProgramCell::FlagshipUtilityUpdate,
            "antecedent.analysis.FlagshipWorkflow.utility_only",
            flagship_update_question(
                "antecedent.flagship_utility_update.v2",
                "benefit",
                benefit,
                &self.temporal_request,
                &self.bayesian_request,
            ),
        )
        .map_err(FlagshipError::NotSupported)?;
        let previous = (
            self.temporal_request.benefit_per_unit,
            self.bayesian_request.utility.benefit_per_unit,
        );
        self.temporal_request.benefit_per_unit = benefit;
        self.bayesian_request.utility.benefit_per_unit = benefit;
        let (replay, _) = DeferredPublications::capture(|| self.replay_utility(benefit, ctx));
        if replay.is_err() {
            (
                self.temporal_request.benefit_per_unit,
                self.bayesian_request.utility.benefit_per_unit,
            ) = previous;
        }
        publication.finish(replay)
    }

    fn replay_utility(
        &mut self,
        benefit: f64,
        ctx: &ExecutionContext,
    ) -> Result<UtilityReplay, FlagshipError> {
        let temporal_out =
            execute_temporal_with_receipt(&mut self.temporal, &self.temporal_request, ctx)?;
        let bayesian_out =
            execute_bayesian_with_receipt(&mut self.bayesian, &self.bayesian_request, ctx)?;
        self.install(
            temporal_out.recalc.law.ate,
            self.temporal_variance,
            &bayesian_out.law,
            benefit,
            ctx,
        )?;
        let temporal = temporal_out.recalc.receipt.totals();
        let cost = bayesian_out.receipt.totals();
        Ok(UtilityReplay {
            temporal_factor_builds: temporal.factor_builds,
            temporal_identifications: temporal.identifications,
            bayesian_model_fits: cost.model_fits,
            bayesian_posterior_draws: cost.posterior_draws,
            bayesian_identifications: cost.identifications,
        })
    }

    /// Replace the cost prior scale and refit the cost posterior.
    ///
    /// The cluster trial and the temporal mechanisms are not asked.
    ///
    /// # Errors
    /// A non-positive scale, or a refusal from the cost model or the decision.
    pub fn prior_change(
        &mut self,
        prior_scale: f64,
        ctx: &ExecutionContext,
    ) -> Result<PriorReplay, FlagshipError> {
        self.authority.require_valid()?;
        if !(prior_scale.is_finite() && prior_scale > 0.0) {
            return Err(FlagshipError::Route("a prior scale is a finite positive number"));
        }
        let (_, publication) = enter_family(
            ctx,
            ProgramCell::FlagshipPriorUpdate,
            "antecedent.analysis.FlagshipWorkflow.prior_change",
            flagship_update_question(
                "antecedent.flagship_prior_update.v2",
                "prior_scale",
                prior_scale,
                &self.temporal_request,
                &self.bayesian_request,
            ),
        )
        .map_err(FlagshipError::NotSupported)?;
        let previous = self.bayesian_request.inference.prior_scale;
        self.bayesian_request.inference.prior_scale = prior_scale;
        let (replay, _) = DeferredPublications::capture(|| self.replay_prior(ctx));
        if replay.is_err() {
            self.bayesian_request.inference.prior_scale = previous;
        }
        publication.finish(replay)
    }

    fn replay_prior(&mut self, ctx: &ExecutionContext) -> Result<PriorReplay, FlagshipError> {
        let bayesian_out =
            execute_bayesian_with_receipt(&mut self.bayesian, &self.bayesian_request, ctx)?;
        self.install(
            self.temporal_effect,
            self.temporal_variance,
            &bayesian_out.law,
            self.benefit,
            ctx,
        )?;
        Ok(PriorReplay {
            bayesian_model_fits: bayesian_out.receipt.totals().model_fits,
            bayesian_identifications: bayesian_out.receipt.totals().identifications,
            score_recomputed: recomputed(&bayesian_out.plan, Stage::ScoreArtifact),
            identification_reused: reused(&bayesian_out.plan, Stage::Identification),
        })
    }

    /// Replace the temporal observation period and refit the temporal mechanisms.
    ///
    /// The cluster trial and the cost posterior are not asked. The period must
    /// still contain the retained histories.
    ///
    /// # Errors
    /// A period that does not contain the histories, or a temporal or decision refusal.
    pub fn period_change(
        &mut self,
        period: (u64, u64),
        ctx: &ExecutionContext,
    ) -> Result<PeriodReplay, FlagshipError> {
        self.authority.require_valid()?;
        if !period_contains(&self.temporal_request, period) {
            return Err(FlagshipError::Route(
                "a replacement period must still contain the retained two-step histories",
            ));
        }
        let (scoped, publication) = enter_family(
            ctx,
            ProgramCell::FlagshipPeriodUpdate,
            "antecedent.analysis.FlagshipWorkflow.period_change",
            flagship_period_question(period, &self.temporal_request, &self.bayesian_request),
        )
        .map_err(FlagshipError::NotSupported)?;
        let previous = self.temporal_request.period;
        self.temporal_request.period = period;
        let (replay, _) = DeferredPublications::capture(|| self.replay_period(&scoped));
        if replay.is_err() {
            self.temporal_request.period = previous;
        }
        publication.finish(replay)
    }

    fn replay_period(&mut self, ctx: &ExecutionContext) -> Result<PeriodReplay, FlagshipError> {
        let temporal_out =
            execute_temporal_with_receipt(&mut self.temporal, &self.temporal_request, ctx)?;
        let temporal_variance = published_temporal_variance(&self.temporal, ctx)?;
        self.install(
            temporal_out.recalc.law.ate,
            temporal_variance,
            &retained_cost(self),
            self.benefit,
            ctx,
        )?;
        Ok(PeriodReplay {
            temporal_factor_builds: temporal_out.recalc.receipt.totals().factor_builds,
            temporal_identifications: temporal_out.recalc.receipt.totals().identifications,
            score_recomputed: recomputed(&temporal_out.recalc.plan, Stage::ScoreArtifact),
            identification_reused: reused(&temporal_out.recalc.plan, Stage::Identification),
        })
    }

    /// Withdraw the cluster trial and classify every claim.
    ///
    /// The margin and the decision depend on the trial. The temporal effect and
    /// the cost model do not.
    ///
    /// # Errors
    /// The claim graph does not validate.
    pub fn withdraw_cluster(&mut self) -> Result<CompositionVerification, FlagshipError> {
        let graph = claim_graph(self)?;
        let mut effects = BTreeMap::new();
        effects.insert(
            "cluster_trial".to_owned(),
            ObservedEffect::Withdrawn { cause: "cluster_trial.withdrawn".to_owned() },
        );
        let verification = CompositionVerification::verify(Some(&graph), &graph, &effects, None)?;
        self.authority.withdraw_source(0, "cluster_trial.withdrawn")?;
        Ok(verification)
    }

    /// Export the joint combination for an independent consumer.
    ///
    /// # Errors
    /// The combination artifact cannot be encoded.
    pub fn export_decision(&self) -> Result<DecisionArtifact, FlagshipError> {
        let binding = self.authority.binding()?;
        let record = DecisionRecord {
            version: 2,
            binding,
            payload_identity: self.decision.joint.identity().to_owned(),
            payload: self.decision.joint.export()?,
        };
        let bytes = serde_json::to_vec(&record)?;
        let identity = decision_artifact_identity(&bytes);
        Ok(DecisionArtifact { bytes, identity })
    }

    /// Export numerical inputs for historical replay without current decision authorization.
    ///
    /// # Errors
    /// The historical joint-law payload cannot be encoded.
    pub fn export_historical_replay(&self) -> Result<DecisionArtifact, FlagshipError> {
        Ok(DecisionArtifact {
            bytes: self.decision.joint.export()?,
            identity: self.decision.joint.identity().to_owned(),
        })
    }

    fn install(
        &mut self,
        temporal_effect: f64,
        temporal_variance: f64,
        cost: &BayesianLaw,
        benefit: f64,
        ctx: &ExecutionContext,
    ) -> Result<(), FlagshipError> {
        self.authority.require_valid()?;
        let decision = compose(
            &self.cluster,
            temporal_effect,
            temporal_variance,
            (cost.mean, cost.standard_deviation),
            benefit,
            &self.dependence,
            ctx,
        )?;
        let keys = source_keys(&self.cluster, &self.temporal_request, &self.bayesian_request, ctx)?;
        self.authority.rebind(keys, decision.joint.identity())?;
        self.decision = decision;
        self.temporal_effect = temporal_effect;
        self.temporal_variance = temporal_variance;
        self.cost_mean = cost.mean;
        self.cost_sd = cost.standard_deviation;
        self.cost_draws = cost.draws;
        self.benefit = benefit;
        Ok(())
    }
}

fn retained_cost(workflow: &FlagshipWorkflow) -> BayesianLaw {
    BayesianLaw {
        mean: workflow.cost_mean,
        standard_deviation: workflow.cost_sd,
        lower_quantile: 0.0,
        upper_quantile: 0.0,
        probability_below: 0.0,
        draws: workflow.cost_draws,
    }
}

fn require_finite(benefit: f64) -> Result<(), FlagshipError> {
    if benefit.is_finite() {
        Ok(())
    } else {
        Err(FlagshipError::Route("a benefit per unit is a finite number"))
    }
}

fn recomputed(plan: &antecedent_core::recalc::RecalcPlan, stage: Stage) -> bool {
    matches!(plan.status(stage), Some(StageStatus::Recomputed { .. }))
}

fn reused(plan: &antecedent_core::recalc::RecalcPlan, stage: Stage) -> bool {
    matches!(plan.status(stage), Some(StageStatus::Reused { .. }))
}

fn fit_cluster(ctx: &ExecutionContext) -> Result<ClusterFit, FlagshipError> {
    const N: usize = 40;
    let assignment: Vec<bool> = (0..N).map(|i| i / 2 < 10).collect();
    let outcomes: Vec<f64> = (0..N)
        .map(|i| {
            let index = u32::try_from(i).unwrap_or(0);
            1.0 + 2.0 * f64::from(u8::from(assignment[i])) + 0.5 * (f64::from(index) * 0.3).sin()
        })
        .collect();
    let units: Vec<Arc<str>> = (0..N).map(|i| Arc::<str>::from(format!("unit-{i}"))).collect();
    let clusters: Vec<Arc<str>> =
        (0..N).map(|i| Arc::<str>::from(format!("cluster-{}", i / 2))).collect();
    let data = TabularData::from_f64_columns([("outcome", outcomes.as_slice())])
        .map_err(crate::CausalError::from)?;
    let query = RandomizedEffectQuery::with_design(
        RandomizationDesign::Cluster { treated_clusters: 10 },
        VariableId::from_raw(0),
        assignment,
        vec![0.5; N],
        clusters,
        units,
        ("control", "treated"),
    );
    let result = Study::tabular(data).query(query).build()?.run(ctx)?;
    let estimate = result
        .randomized_effect()
        .ok_or(FlagshipError::Route("the cluster trial produced no randomized effect"))?;
    if estimate.assignment_design.as_ref() != "cluster" {
        return Err(FlagshipError::Route("the trial did not take the cluster assignment route"));
    }
    if !(estimate.variance_upper_bound.is_finite() && estimate.variance_upper_bound > 0.0) {
        return Err(FlagshipError::Route("the cluster trial returned no positive variance"));
    }
    Ok(ClusterFit {
        rows: N,
        effect: estimate.effect,
        variance: estimate.variance_upper_bound,
        design: estimate.assignment_design.to_string(),
        uncertainty: estimate.uncertainty.to_string(),
    })
}

/// A declared dependence of the three modules: its variant and every number.
struct DependenceIdentity<'a>(&'a FlagshipDependence);

impl Canonical for DependenceIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        match self.0 {
            FlagshipDependence::Independent => {
                out.text("independent");
            }
            FlagshipDependence::Covariance { id, margin_temporal, margin_cost, temporal_cost } => {
                out.text("covariance")
                    .text(id)
                    .real(*margin_temporal)
                    .real(*margin_cost)
                    .real(*temporal_cost);
            }
            FlagshipDependence::SharedParameter { id, model, margin_temporal, temporal_cost } => {
                out.text("shared_parameter").text(id);
                for law in [
                    model.margin_prior,
                    model.cost_prior,
                    model.margin_observation,
                    model.cost_observation,
                    model.specific_prior,
                ] {
                    out.real(law.mean).real(law.variance);
                }
                out.real(model.pooling_weight)
                    .real(model.feedback_weight)
                    .real(*margin_temporal)
                    .real(*temporal_cost);
            }
            FlagshipDependence::Correlated {
                id,
                margin_temporal,
                margin_cost_correlation,
                temporal_cost,
            } => {
                out.text("correlated")
                    .text(id)
                    .real(*margin_temporal)
                    .real(*margin_cost_correlation)
                    .real(*temporal_cost);
            }
        }
    }
}

/// The mixed-module policy of the workflow. A policy this encoding has no arm for is
/// recorded as unencodable.
struct PolicyIdentity<'a>(&'a MixedModulePolicy);

impl Canonical for PolicyIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        match self.0 {
            MixedModulePolicy::CoherentJoint => {
                out.text("coherent_joint");
            }
            MixedModulePolicy::DeclaredModular { reconciliation, cut_feedback } => {
                out.text("declared_modular").text(reconciliation.as_str());
                match cut_feedback {
                    CutFeedback::Cut => {
                        out.text("cut");
                    }
                    CutFeedback::Feedback => {
                        out.text("feedback");
                    }
                    _ => crate::analysis::supplied_identity::unencodable(out, "cut or feedback"),
                }
            }
            _ => crate::analysis::supplied_identity::unencodable(out, "mixed-module policy"),
        }
    }
}

/// The Bayesian cost request: its columns, graph, roles, model, inference, summary and utility.
struct CostRequestIdentity<'a>(&'a BayesianRequest);

impl Canonical for CostRequestIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        let request = self.0;
        out.word(request.columns.len() as u64);
        for (name, values) in &request.columns {
            out.text(name).reals(values);
        }
        request.edges.encode(out);
        request.treatment.encode(out);
        request.outcome.encode(out);
        out.text(match request.model {
            BayesianModel::Gaussian => "gaussian",
            BayesianModel::QuadraticBasis => "quadratic_basis",
        });
        Wire(&crate::analysis::contract_identity::bayesian_binding(&request.inference, None))
            .encode(out);
        out.word(u64::from(request.inference.n_draws_explicit))
            .real(request.inference.prior_scale)
            .real(request.summary.lower_probability)
            .real(request.summary.upper_probability)
            .real(request.summary.threshold)
            .real(request.utility.benefit_per_unit)
            .real(request.utility.cost);
    }
}

/// Identity of one flagship execution: the dependence and the policy.
fn flagship_mixed_question(
    dependence: &FlagshipDependence,
    policy: &MixedModulePolicy,
) -> [u8; 32] {
    let mut d = Declaration::new("antecedent.flagship_mixed.v2");
    d.field("dependence", &DependenceIdentity(dependence)).field("policy", &PolicyIdentity(policy));
    d.finish()
}

/// Identity of a replay that changes one real (`name`): the new value and the retained requests.
fn flagship_update_question(
    tag: &str,
    name: &str,
    value: f64,
    temporal: &TemporalRequest,
    bayesian: &BayesianRequest,
) -> [u8; 32] {
    let mut d = Declaration::new(tag);
    d.field(name, &value)
        .field("temporal_request", &Wire(temporal))
        .field("bayesian_request", &CostRequestIdentity(bayesian));
    d.finish()
}

/// Identity of a replay under a replacement period.
fn flagship_period_question(
    period: (u64, u64),
    temporal: &TemporalRequest,
    bayesian: &BayesianRequest,
) -> [u8; 32] {
    let mut d = Declaration::new("antecedent.flagship_period_update.v2");
    d.field("period", &period)
        .field("temporal_request", &Wire(temporal))
        .field("bayesian_request", &CostRequestIdentity(bayesian));
    d.finish()
}

fn temporal_request(benefit: f64) -> TemporalRequest {
    let mut units = Vec::new();
    for unit_id in 0..24u64 {
        units.push(TemporalUnitWire { unit_id, histories: complete_binary_histories(unit_id) });
    }
    TemporalRequest {
        edges: vec![(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)],
        bidirected: vec![],
        selection_targets: vec![0],
        horizon: 2,
        lag_alignment: vec![0, 1, 2, 2, 2],
        period: (0, 48),
        units,
        snapshot_id: "flagship-temporal-source".to_owned(),
        initial_state: [0.2, 0.8],
        initial_state_id: "flagship-target-law".to_owned(),
        functional: TemporalFunctional::Effect { active: vec![1, 1], control: vec![0, 0] },
        benefit_per_unit: benefit,
        cost: 0.5,
    }
}

fn complete_binary_histories(unit_id: u64) -> Vec<TemporalHistoryWire> {
    let mut histories = Vec::new();
    for s0 in 0..2u32 {
        for a1 in 0..2u32 {
            for l2 in 0..2u32 {
                for a2 in 0..2u32 {
                    let index = u64::try_from(histories.len()).unwrap_or(0);
                    histories.push(TemporalHistoryWire::two_step(
                        index.saturating_mul(3),
                        s0,
                        a1,
                        l2,
                        a2,
                        binary_outcome(unit_id, a1, a2),
                    ));
                }
            }
        }
    }
    histories
}

fn binary_outcome(unit_id: u64, a1: u32, a2: u32) -> f64 {
    let treated = a1 == 1 && a2 == 1;
    let on = if treated { unit_id.is_multiple_of(2) } else { unit_id.is_multiple_of(3) };
    if on { 1.0 } else { 0.0 }
}

fn published_temporal_variance(
    session: &TemporalSession,
    ctx: &ExecutionContext,
) -> Result<f64, FlagshipError> {
    let interval = session.candidate_interval_replay(
        &DependentIntervalConfig {
            replicates: 20,
            seed: ctx.rng.master_seed(),
            level: 0.95,
            method: IntervalMethod::Studentized,
            min_units: 20,
            max_failed_fraction: 0.05,
        },
        ctx,
    )?;
    let standard_error = interval
        .studentization
        .as_ref()
        .map(|receipt| receipt.standard_error)
        .filter(|error| error.is_finite() && *error > 0.0)
        .ok_or(FlagshipError::Route(
            "the temporal interval published no positive standard error",
        ))?;
    Ok(standard_error * standard_error)
}

fn period_contains(request: &TemporalRequest, period: (u64, u64)) -> bool {
    period.0 < period.1
        && request.units.iter().flat_map(|unit| &unit.histories).all(|history| {
            history.time_id >= period.0
                && history.time_id.checked_add(2).is_some_and(|end| end < period.1)
        })
}

fn cost_request(benefit: f64, prior_scale: f64) -> BayesianRequest {
    let mut treatment = Vec::new();
    let mut cost = Vec::new();
    for _ in 0..16 {
        for action in [0.0, 1.0] {
            for noise in [-0.25, 0.25] {
                treatment.push(action);
                cost.push(0.5 + 1.5 * action + noise);
            }
        }
    }
    BayesianRequest {
        columns: vec![("treatment".to_owned(), treatment), ("cost".to_owned(), cost)].into(),
        edges: vec![(0, 1)],
        treatment: VariableId::from_raw(0),
        outcome: VariableId::from_raw(1),
        model: BayesianModel::Gaussian,
        inference: BayesianConfig::conjugate().n_draws(128).prior_scale(prior_scale),
        summary: PosteriorSummarySpec::default(),
        utility: UtilitySpec { benefit_per_unit: benefit, cost: 0.0 },
    }
}

fn compose(
    cluster: &ClusterFit,
    temporal_effect: f64,
    temporal_variance: f64,
    cost_moments: (f64, f64),
    benefit: f64,
    dependence: &FlagshipDependence,
    ctx: &ExecutionContext,
) -> Result<MixedDecision, FlagshipError> {
    let (cost_mean, cost_sd) = cost_moments;
    let (margin, bridge_value) = margin_of(cluster)?;
    let cost_variance = cost_sd * cost_sd;
    if !(temporal_variance.is_finite() && temporal_variance > 0.0 && cost_variance.is_finite()) {
        return Err(FlagshipError::Route(
            "a joint input is missing the variance its route published",
        ));
    }
    let linear = dependence.linear();
    let inputs = [
        moment("margin", "cluster-trial", margin.mean),
        moment("temporal_drift", "temporal-panel", temporal_effect),
        moment("bayesian_cost", "bayesian-cost", cost_mean),
    ];
    let covariance = dependence.covariance(margin.variance, temporal_variance, cost_variance)?;
    let joint = propagate_linear_moments(
        PropagationOperation::WeightedSum,
        &inputs,
        &[benefit, 1.0, -1.0],
        &covariance,
        &linear,
        ctx,
    )?;
    let mean = joint
        .value("mean")
        .ok_or(FlagshipError::Route("the joint combination did not return a mean"))?;
    Ok(MixedDecision {
        evaluation: evaluate_mean(mean)?,
        joint,
        margin,
        dependence: linear,
        bridge_value,
        temporal_variance,
        cost_variance,
    })
}

fn moment(id: &str, evidence_id: &str, mean: f64) -> MomentInput {
    MomentInput {
        id: id.to_owned(),
        evidence_id: evidence_id.to_owned(),
        role: InputRole::Estimate,
        mean,
    }
}

const fn block_covariance(
    margin_variance: f64,
    temporal_variance: f64,
    cost_variance: f64,
) -> [f64; 9] {
    [margin_variance, 0.0, 0.0, 0.0, temporal_variance, 0.0, 0.0, 0.0, cost_variance]
}

fn margin_of(
    cluster: &ClusterFit,
) -> Result<(antecedent_contract::bridge::PropagatedUncertainty, f64), FlagshipError> {
    let contract = margin_contract(slope_covariance(cluster.variance));
    let quantity = contract.source.quantity.clone();
    let prepared = PreparedScientificBridge::prepare(contract)?;
    let claim = source_claim(cluster.effect);
    let derived =
        prepared.derive_within(&BridgeSource { claim: &claim, quantity: &quantity }, None, None)?;
    let margin =
        prepared.contract().propagate_affine_uncertainty(cluster.effect, cluster.variance)?;
    Ok((margin, derived.value()))
}

fn slope_covariance(source_variance: f64) -> f64 {
    let product = SLOPE_VARIANCE * source_variance;
    if product.is_finite() && product > 0.0 { 0.25 * product.sqrt() } else { 0.0 }
}

fn margin_contract(covariance: f64) -> BridgeContract {
    let source = scientific_quantity("trial:endpoint");
    let mut target = scientific_quantity("trial:margin");
    "trial:margin".clone_into(&mut target.variable_name);
    BridgeContract {
        kind: BridgeKind::ScientificDecisionUtility,
        source: BridgeEndpoint { quantity: source, class: QuantityClass::ScientificEndpoint },
        target: BridgeEndpoint { quantity: target, class: QuantityClass::DecisionUtility },
        source_value: ValueKind::Mean,
        target_value: ValueKind::Mean,
        evidence_scope: BridgeScope {
            population_id: POPULATION.to_owned(),
            regime_id: REGIME.to_owned(),
        },
        mapping: BridgeMapping::Affine { intercept: 0.0, slope: 1.0 },
        assumptions: vec![BridgeAssumption {
            id: "endpoint-to-margin".to_owned(),
            kind: AssumptionKind::UtilityMapping,
            statement: "the declared affine map carries the endpoint into the decision margin"
                .to_owned(),
            evidence: Some("margin-validation".to_owned()),
        }],
        transport: None,
        mapping_uncertainty: Some(antecedent_contract::bridge::MappingUncertainty {
            id: "margin-map".to_owned(),
            intercept_variance: 0.0,
            slope_variance: SLOPE_VARIANCE,
            intercept_slope_covariance: 0.0,
        }),
        source_dependence: Some(SourceMappingDependence::SlopeCovariance {
            covariance,
            evidence: "cluster-trial-rows".to_owned(),
        }),
        estimand_bridge: None,
    }
}

fn scientific_quantity(variable: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.to_owned(),
        variable_name: variable.to_owned(),
        role: QuantityRole::Outcome,
        units: MARGIN_UNITS.to_owned(),
        population_id: POPULATION.to_owned(),
        regime_id: REGIME.to_owned(),
        horizon: 0,
        functional_id: "mean".to_owned(),
        conditioning: Vec::new(),
        transform_id: "identity".to_owned(),
    }
}

fn source_claim(value: f64) -> ClaimEnvelope {
    let digest = |byte: u8| SemanticDigest::from_bytes([byte; 32]);
    ClaimEnvelope::new(
        digest(1),
        ContractIdentities::new(
            digest(2),
            digest(3),
            Some(digest(4)),
            Some(digest(5)),
            digest(6),
            digest(7),
            digest(8),
        ),
        ClaimKind::Point,
        Some(value),
        Some(Arc::from(MARGIN_UNITS)),
        ReasoningView::new(
            SlotAvailability::unavailable("cluster-trial"),
            SlotAvailability::unavailable("cluster-trial"),
            SlotAvailability::unavailable("cluster-trial"),
            SlotAvailability::unavailable("cluster-trial"),
        ),
        // The cluster trial's value is evaluated; its slots are unavailable, so the envelope
        // asserts no identification or support domain it has no slot for. Only the bridged
        // value is read from it, and nothing about it is exported.
        ClaimDomains::new(DomainStatus::Unknown, DomainStatus::Unknown, DomainStatus::Evaluated),
        None,
        vec![Arc::<str>::from("cluster-trial")],
    )
}

fn evaluate_mean(mean: f64) -> Result<DecisionResult, FlagshipError> {
    let quantity = decision_quantity();
    let source = MeanSource {
        coordinates: vec![quantity.clone()],
        means: vec![mean],
        provider_id: "flagship".to_owned(),
        snapshot_id: "mixed-decision".to_owned(),
        causal_contract_id: "flagship-joint".to_owned(),
        rng_id: "none:joint-mean".to_owned(),
        estimate: MeanEstimate::Frequentist,
    };
    Ok(antecedent_design::decision_eval::evaluate_contract_on_means(
        &decision_contract(quantity),
        &source,
    )?)
}

fn decision_quantity() -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "decision:net_benefit".to_owned(),
        variable_name: "decision:net_benefit".to_owned(),
        role: QuantityRole::Outcome,
        units: MARGIN_UNITS.to_owned(),
        population_id: POPULATION.to_owned(),
        regime_id: "decision".to_owned(),
        horizon: 0,
        functional_id: "mean".to_owned(),
        conditioning: Vec::new(),
        transform_id: "identity".to_owned(),
    }
}

fn decision_contract(quantity: ScientificQuantity) -> DecisionContract {
    DecisionContract {
        actions: vec![
            DecisionAction {
                id: "decline".to_owned(),
                kind: ActionKind::Intervention,
                inputs: vec![quantity.clone()],
                utility: UtilityExpr::Mul(
                    Box::new(UtilityExpr::Const(0.0)),
                    Box::new(UtilityExpr::Input(0)),
                ),
            },
            DecisionAction {
                id: "act".to_owned(),
                kind: ActionKind::Intervention,
                inputs: vec![quantity],
                utility: UtilityExpr::Input(0),
            },
        ],
        utility_units: MARGIN_UNITS.to_owned(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: POPULATION.to_owned(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

fn claim_graph(workflow: &FlagshipWorkflow) -> Result<CompositionGraph, FlagshipError> {
    let mean = workflow
        .decision
        .joint
        .value("mean")
        .ok_or(FlagshipError::Route("the joint combination did not return a mean"))?;
    let mut graph = CompositionGraph::new();
    let nodes = [
        ("cluster_trial", NodeKind::Claim, workflow.cluster.effect.to_bits()),
        ("temporal_drift", NodeKind::Claim, workflow.temporal_effect.to_bits()),
        ("bayesian_cost", NodeKind::Claim, workflow.cost_mean.to_bits()),
        ("margin_bridge", NodeKind::Bridge, workflow.decision.margin.mean.to_bits()),
        ("decision", NodeKind::Decision, mean.to_bits()),
    ];
    for (key, kind, bits) in nodes {
        graph.add_node(claim_node(key, kind, bits)).map_err(graph_error)?;
    }
    let edges = [
        ("margin_bridge", "cluster_trial", DependencyKind::Data),
        ("decision", "margin_bridge", DependencyKind::Evidence),
        ("decision", "temporal_drift", DependencyKind::Evidence),
        ("decision", "bayesian_cost", DependencyKind::Evidence),
    ];
    for (downstream, upstream, kind) in edges {
        graph.add_edge(downstream, upstream, kind).map_err(graph_error)?;
    }
    Ok(graph)
}

pub(super) fn claim_node(key: &str, kind: NodeKind, bits: u64) -> CompositionNode {
    let mut writer = CanonicalWriter::new("antecedent.flagship_mixed.node");
    writer.text(key).word(bits);
    CompositionNode::new(key, kind, SemanticDigest::from_bytes(writer.finish()))
}

fn graph_error(error: super::GraphError) -> FlagshipError {
    FlagshipError::Graph(Box::new(error))
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DecisionRecord {
    version: u32,
    binding: DecisionAuthorityBinding,
    payload_identity: String,
    payload: Vec<u8>,
}

fn decision_artifact_identity(bytes: &[u8]) -> String {
    CanonicalWriter::digest_bytes_hex("antecedent.flagship_decision.v2", bytes)
}

/// The identity-free view of a temporal request that names its source: every field of the
/// request in its serialized order, with the decision parameters (benefit and cost) zeroed, so
/// the source identity does not move with the decision. It borrows the request instead of
/// cloning it to clear those fields, and serializes byte-for-byte as the cleared clone does;
/// the digest of this JSON encoding under `antecedent.flagship_temporal.v1` is the source
/// identity, so the field set and order are part of that versioned encoding.
#[derive(Serialize)]
struct TemporalSourceView<'a> {
    edges: &'a [(u32, u32)],
    bidirected: &'a [(u32, u32)],
    selection_targets: &'a [u32],
    horizon: usize,
    lag_alignment: &'a [u8],
    period: (u64, u64),
    units: &'a [TemporalUnitWire],
    snapshot_id: &'a str,
    initial_state: [f64; 2],
    initial_state_id: &'a str,
    functional: &'a TemporalFunctional,
    benefit_per_unit: f64,
    cost: f64,
}

impl<'a> TemporalSourceView<'a> {
    fn of(request: &'a TemporalRequest) -> Self {
        Self {
            edges: &request.edges,
            bidirected: &request.bidirected,
            selection_targets: &request.selection_targets,
            horizon: request.horizon,
            lag_alignment: &request.lag_alignment,
            period: request.period,
            units: &request.units,
            snapshot_id: &request.snapshot_id,
            initial_state: request.initial_state,
            initial_state_id: &request.initial_state_id,
            functional: &request.functional,
            benefit_per_unit: 0.0,
            cost: 0.0,
        }
    }
}

fn source_keys(
    cluster: &ClusterFit,
    temporal: &TemporalRequest,
    cost: &BayesianRequest,
    ctx: &ExecutionContext,
) -> Result<[antecedent_contract::evidence_ledger::SourceDeclaration; 3], FlagshipError> {
    let mut trial = CanonicalWriter::new("antecedent.flagship_trial.v1");
    trial
        .real(cluster.effect)
        .real(cluster.variance)
        .text(&cluster.design)
        .text(&cluster.uncertainty);
    let bytes = serde_json::to_vec(&TemporalSourceView::of(temporal))?;
    let mut posterior = CanonicalWriter::new("antecedent.flagship_cost.v1");
    let identities = cost.identities(ctx);
    // The key covers every stage of the eight-branch vocabulary, declared or not; this route
    // declares no external branch, so the key is that of the full vocabulary.
    for stage in Stage::universe(8) {
        if !matches!(stage, Stage::Utility | Stage::Decision) {
            posterior.text(&stage.label()).bytes(identities.own(stage).as_bytes());
        }
    }
    let trial = SourceDeclaration::new(
        SemanticDigest::from_bytes(trial.finish()).to_hex(),
        SourceKind::Experiment,
    )
    .with_observations(
        (0..cluster.rows)
            .map(|i| ObservationId::from_key("flagship.cluster", &(i as u64).to_le_bytes())),
    );
    let period = SourceDeclaration::new(
        CanonicalWriter::digest_bytes_hex("antecedent.flagship_temporal.v1", &bytes),
        SourceKind::FittedModel,
    )
    .with_observations(temporal.units.iter().flat_map(|unit| {
        unit.histories.iter().map(move |history| {
            let mut key = unit.unit_id.to_le_bytes().to_vec();
            key.extend_from_slice(&history.time_id.to_le_bytes());
            ObservationId::from_key("flagship.temporal", &key)
        })
    }));
    let cost = SourceDeclaration::new(
        SemanticDigest::from_bytes(posterior.finish()).to_hex(),
        SourceKind::FittedModel,
    )
    .with_observations(
        (0..cost.columns.first().map_or(0, |(_, values)| values.len()))
            .map(|i| ObservationId::from_key("flagship.cost", &(i as u64).to_le_bytes())),
    );
    Ok([trial, period, cost])
}

fn decode_decision(
    bytes: &[u8],
    expected: Option<&str>,
    ctx: &ExecutionContext,
) -> Result<(DecisionRecord, antecedent_core::execution::AdmissionLease), FlagshipError> {
    if ctx.cancellation.is_cancelled() {
        return Err(FlagshipError::Route("decision consumption cancelled"));
    }
    let lease = ctx
        .acquire_admission(0, (bytes.len() as u64).saturating_mul(8))
        .map_err(FlagshipError::Admission)?;
    if expected.is_some_and(|id| id != decision_artifact_identity(bytes)) {
        return Err(FlagshipError::Route("decision artifact identity mismatch"));
    }
    let record: DecisionRecord = serde_json::from_slice(bytes)?;
    if record.version != 2 {
        return Err(FlagshipError::Route("unsupported decision artifact version"));
    }
    Ok((record, lease))
}

/// Numerically replay a historical decision without granting current source authority.
/// Older joint-law artifacts remain supported through this explicit historical path.
/// # Errors
/// Malformed artifacts, identity mismatch, failed replay or execution refusal.
pub fn replay_decision(
    bytes: &[u8],
    expected_identity: Option<&str>,
    ctx: &ExecutionContext,
) -> Result<(f64, f64), FlagshipError> {
    let record = if bytes.first() == Some(&b'{') {
        Some(decode_decision(bytes, expected_identity, ctx)?)
    } else {
        None
    };
    let (payload, expected) = record.as_ref().map_or((bytes, expected_identity), |(r, _lease)| {
        (r.payload.as_slice(), Some(r.payload_identity.as_str()))
    });
    let consumed = consume_joint_law_propagation_artifact(payload, expected, ctx)?;
    Ok((
        consumed.value("mean").ok_or(FlagshipError::Route("replayed mean missing"))?,
        consumed.value("variance").ok_or(FlagshipError::Route("replayed variance missing"))?,
    ))
}

/// Consume a decision against caller-supplied current source authority.
/// A historical artifact cannot authorize itself with an old ledger snapshot.
/// # Errors
/// Retired/stale/mismatched source authority, malformed artifacts or failed replay.
pub fn load_decision(
    bytes: &[u8],
    expected_identity: Option<&str>,
    authority: &DecisionAuthority,
    ctx: &ExecutionContext,
) -> Result<LoadedDecision, FlagshipError> {
    let (record, _lease) = decode_decision(bytes, expected_identity, ctx)?;
    authority.validate(&record.binding, &record.payload_identity)?;
    let (mean, variance) = replay_decision(bytes, expected_identity, ctx)?;
    Ok(LoadedDecision { mean, variance, evaluation: evaluate_mean(mean)? })
}

#[cfg(test)]
mod authority_tests {
    use super::*;

    #[test]
    fn site_the_cluster_source_asserts_no_domain_it_has_no_slot_for() {
        let claim = source_claim(0.5);
        assert!(matches!(claim.reasoning.identification, SlotAvailability::Unavailable { .. }));
        assert!(matches!(claim.reasoning.support, SlotAvailability::Unavailable { .. }));
        assert_eq!(claim.domains.identification, DomainStatus::Unknown);
        assert_eq!(claim.domains.support, DomainStatus::Unknown);
        assert_eq!(claim.domains.evaluated, DomainStatus::Evaluated);
        assert_eq!(claim.value, Some(0.5));
    }

    #[test]
    fn site_claim_node_does_not_take_standing_from_its_bits() {
        use super::super::ClaimStanding;
        let point = ClaimStanding::native_point();
        let node = |key, kind, bits| super::claim_node(key, kind, bits);
        // A flagship node states a native point. Magnitude, role and a non-finite
        // pattern do not establish a record, trust or a support withdrawal.
        for (key, kind, bits) in [
            ("cluster_trial", super::NodeKind::Claim, 0.5_f64.to_bits()),
            ("temporal_drift", super::NodeKind::Claim, (-1.0_f64).to_bits()),
            ("bayesian_cost", super::NodeKind::Claim, 0.0_f64.to_bits()),
            ("margin_bridge", super::NodeKind::Bridge, f64::NAN.to_bits()),
            ("decision", super::NodeKind::Decision, (0.5_f64 + 1.0).to_bits()),
        ] {
            assert_eq!(node(key, kind, bits).standing(), point, "{key}");
        }
        let retained = node("temporal_drift", super::NodeKind::Claim, 1);
        assert_eq!(node("temporal_drift", super::NodeKind::Claim, 1).identity, retained.identity);
        assert_eq!(node("temporal_drift", super::NodeKind::Claim, 1).standing(), point);
        let reduced = node("temporal_drift", super::NodeKind::Claim, 2);
        assert_ne!(reduced.identity, retained.identity);
        assert_eq!(reduced.standing(), point);
        let as_decision = node("temporal_drift", super::NodeKind::Decision, 1);
        assert_eq!(as_decision.kind, super::NodeKind::Decision);
        assert_eq!(as_decision.standing(), point);
        assert_ne!(
            node("cluster_trial", super::NodeKind::Claim, 1).identity,
            node("temporal_drift", super::NodeKind::Claim, 1).identity
        );
    }

    #[test]
    fn withdrawn_source_cannot_authorize_access_export_recompute_or_consumption() {
        let finite = source_claim(0.5);
        let scaled = source_claim(2.0);
        let non_finite = source_claim(f64::NAN);
        assert_eq!(finite.domains.identification, DomainStatus::Unknown);
        assert_eq!(scaled.domains.identification, DomainStatus::Unknown);
        assert_eq!(non_finite.domains.identification, DomainStatus::Unknown);
        assert_eq!(finite.domains.support, DomainStatus::Unknown);
        assert_eq!(scaled.domains.support, DomainStatus::Unknown);
        assert_eq!(non_finite.domains.support, DomainStatus::Unknown);
        assert_eq!(finite.domains.evaluated, DomainStatus::Evaluated);
        assert_eq!(finite.value, Some(0.5));
        assert_eq!(scaled.value, Some(2.0));
        assert!(non_finite.value.is_some_and(f64::is_nan));
        assert!(matches!(finite.reasoning.identification, SlotAvailability::Unavailable { .. }));
        assert!(matches!(non_finite.reasoning.support, SlotAvailability::Unavailable { .. }));
        let ctx = ExecutionContext::for_tests(0xF1A6);
        let mut workflow =
            FlagshipWorkflow::execute(&ctx, FlagshipDependence::Independent).unwrap();
        let artifact = workflow.export_decision().unwrap();
        let historical = replay_decision(&artifact.bytes, Some(&artifact.identity), &ctx).unwrap();
        let cost = workflow.cost_mean();
        let temporal = workflow.temporal_effect();
        workflow.withdraw_cluster().unwrap();
        assert!(workflow.decision().is_err());
        assert!(workflow.export_decision().is_err());
        assert!(workflow.utility_only(2.0, &ctx).is_err());
        assert!(workflow.prior_change(1.0, &ctx).is_err());
        assert!(workflow.period_change((0, 49), &ctx).is_err());
        assert!(
            load_decision(&artifact.bytes, Some(&artifact.identity), workflow.authority(), &ctx)
                .is_err()
        );
        assert_eq!(
            replay_decision(&artifact.bytes, Some(&artifact.identity), &ctx).unwrap(),
            historical
        );
        assert_eq!(workflow.cost_mean().to_bits(), cost.to_bits());
        assert_eq!(workflow.temporal_effect().to_bits(), temporal.to_bits());
    }

    #[test]
    fn superseded_source_and_changed_payload_refuse_old_decisions() {
        let ctx = ExecutionContext::for_tests(0xF1A6);
        let mut workflow =
            FlagshipWorkflow::execute(&ctx, FlagshipDependence::Independent).unwrap();
        let artifact = workflow.export_decision().unwrap();
        workflow.utility_only(2.0, &ctx).unwrap();
        assert!(
            load_decision(&artifact.bytes, Some(&artifact.identity), workflow.authority(), &ctx)
                .is_err()
        );
        let artifact = workflow.export_decision().unwrap();
        let mut replacement = workflow
            .authority()
            .ledger()
            .sources()
            .iter()
            .find(|source| {
                source.declaration.kind
                    == antecedent_contract::evidence_ledger::SourceKind::FittedModel
            })
            .unwrap()
            .declaration
            .clone();
        replacement.label.push_str(":corrected");
        workflow.authority_mut().supersede_source(1, replacement).unwrap();
        assert!(workflow.decision().is_err());
        assert!(
            load_decision(&artifact.bytes, Some(&artifact.identity), workflow.authority(), &ctx)
                .is_err()
        );
    }

    #[test]
    fn failed_replays_leave_the_requests_uncommitted() {
        let ctx = ExecutionContext::for_tests(0xF1A6);
        let mut workflow =
            FlagshipWorkflow::execute(&ctx, FlagshipDependence::Independent).unwrap();
        let cancelled = ExecutionContext::for_tests(0xF1A6);
        cancelled.cancellation.cancel();
        let period = workflow.temporal_request.period;
        let prior_scale = workflow.bayesian_request.inference.prior_scale;
        let benefit = workflow.benefit;
        assert!(workflow.period_change((0, 49), &cancelled).is_err());
        assert_eq!(workflow.temporal_request.period, period);
        assert!(workflow.prior_change(1.0e-3, &cancelled).is_err());
        assert_eq!(
            workflow.bayesian_request.inference.prior_scale.to_bits(),
            prior_scale.to_bits()
        );
        assert!(workflow.utility_only(7.0, &cancelled).is_err());
        assert_eq!(workflow.temporal_request.benefit_per_unit.to_bits(), benefit.to_bits());
        assert_eq!(workflow.bayesian_request.utility.benefit_per_unit.to_bits(), benefit.to_bits());
    }
}

#[cfg(test)]
mod workflow_truth {
    use super::*;

    #[test]
    fn utility_update_matches_the_affine_moments_without_refitting() {
        on_route_stack(|| {
            let ctx = ExecutionContext::for_tests(0xF1A6);
            let mut workflow = FlagshipWorkflow::execute(&ctx, FlagshipDependence::Independent)?;
            let before = workflow.decision()?.clone();
            let replay = workflow.utility_only(2.0, &ctx)?;
            let after = workflow.decision()?;
            assert_eq!(replay.temporal_factor_builds, 0);
            assert_eq!(replay.temporal_identifications, 0);
            assert_eq!(replay.bayesian_model_fits, 0);
            assert_eq!(replay.bayesian_posterior_draws, 0);
            assert_eq!(replay.bayesian_identifications, 0);
            let expected_mean = before.joint.value("mean").unwrap() + before.margin.mean;
            let expected_variance =
                before.joint.value("variance").unwrap() + 3.0 * before.margin.variance;
            assert!((after.joint.value("mean").unwrap() - expected_mean).abs() < 1.0e-12);
            assert!((after.joint.value("variance").unwrap() - expected_variance).abs() < 1.0e-12);
            assert_eq!(workflow.cluster_trials(), 1);
            crate::evidence_unit!("capability", "propagation_chain.flagship_utility_update");
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn prior_update_matches_a_fresh_cost_fit_and_reuses_identification() {
        on_route_stack(|| {
            let ctx = ExecutionContext::for_tests(0xF1A6);
            let mut workflow = FlagshipWorkflow::execute(&ctx, FlagshipDependence::Independent)?;
            let before = workflow.decision()?.clone();
            let old_cost_mean = workflow.cost_mean();
            let replay = workflow.prior_change(0.5, &ctx)?;
            let fresh = execute_bayesian_with_receipt(
                &mut BayesianSession::new(),
                &cost_request(1.0, 0.5),
                &ctx,
            )?;
            let after = workflow.decision()?;
            assert!(replay.score_recomputed && replay.identification_reused);
            assert_eq!(replay.bayesian_identifications, 0);
            assert!(replay.bayesian_model_fits > 0);
            assert!(0.0 < fresh.law.mean && fresh.law.mean < old_cost_mean);
            assert_eq!(workflow.cost_mean().to_bits(), fresh.law.mean.to_bits());
            assert_eq!(after.temporal_variance.to_bits(), before.temporal_variance.to_bits());
            assert_eq!(workflow.cluster_trials(), 1);
            let expected_mean =
                before.joint.value("mean").unwrap() + old_cost_mean - fresh.law.mean;
            assert!((after.joint.value("mean").unwrap() - expected_mean).abs() < 1.0e-12);
            crate::evidence_unit!("capability", "propagation_chain.flagship_prior_update");
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn period_update_matches_the_enumerated_effect_and_keeps_the_cost() {
        on_route_stack(|| {
            let ctx = ExecutionContext::for_tests(0xF1A6);
            let mut workflow = FlagshipWorkflow::execute(&ctx, FlagshipDependence::Independent)?;
            let cost_mean = workflow.cost_mean();
            let before = workflow.decision()?.clone();
            let replay = workflow.period_change((0, 49), &ctx)?;
            assert!(replay.score_recomputed && replay.identification_reused);
            assert_eq!(replay.temporal_identifications, 0);
            assert!(replay.temporal_factor_builds > 0);
            assert_eq!(workflow.cluster_trials(), 1);
            assert_eq!(workflow.cost_mean().to_bits(), cost_mean.to_bits());
            let after = workflow.decision()?;
            assert_eq!(after.cost_variance.to_bits(), before.cost_variance.to_bits());
            assert_eq!(after.margin.mean.to_bits(), before.margin.mean.to_bits());
            // Twelve treated successes and eight control successes among 24 units.
            let expected_effect = (12.0 - 8.0) / 24.0;
            assert!((workflow.temporal_effect() - expected_effect).abs() < 1.0e-12);
            let expected_mean = before.margin.mean + expected_effect - cost_mean;
            assert!((after.joint.value("mean").unwrap() - expected_mean).abs() < 1.0e-12);
            crate::evidence_unit!("capability", "propagation_chain.flagship_period_update");
            crate::evidence_unit!("capability", "propagation_chain.flagship_mixed");
            Ok(())
        })
        .unwrap();
    }
}

#[cfg(test)]
mod question_tests {
    use super::*;

    #[test]
    fn the_execution_question_binds_the_dependence_and_the_policy() {
        let covariance = |temporal_cost: f64| FlagshipDependence::Covariance {
            id: "c".to_owned(),
            margin_temporal: 0.1,
            margin_cost: 0.2,
            temporal_cost,
        };
        let joint = MixedModulePolicy::coherent_joint();
        let base = flagship_mixed_question(&covariance(0.3), &joint);
        assert_eq!(base, flagship_mixed_question(&covariance(0.3), &joint));
        assert_ne!(base, flagship_mixed_question(&covariance(0.4), &joint));
        assert_ne!(base, flagship_mixed_question(&FlagshipDependence::Independent, &joint));
        let cut = MixedModulePolicy::declared_modular("shared prior", CutFeedback::Cut).unwrap();
        let feedback =
            MixedModulePolicy::declared_modular("shared prior", CutFeedback::Feedback).unwrap();
        assert_ne!(base, flagship_mixed_question(&covariance(0.3), &cut));
        assert_ne!(
            flagship_mixed_question(&covariance(0.3), &cut),
            flagship_mixed_question(&covariance(0.3), &feedback)
        );
    }

    #[test]
    fn the_update_questions_bind_the_new_value_and_the_retained_requests() {
        let temporal = temporal_request(1.0);
        let bayesian = cost_request(1.0, 1.0e6);
        let tag = "antecedent.flagship_utility_update.v2";
        let base = flagship_update_question(tag, "benefit", 2.0, &temporal, &bayesian);
        assert_eq!(base, flagship_update_question(tag, "benefit", 2.0, &temporal, &bayesian));
        assert_ne!(base, flagship_update_question(tag, "benefit", 3.0, &temporal, &bayesian));
        assert_ne!(
            base,
            flagship_update_question(tag, "benefit", 2.0, &temporal, &cost_request(1.0, 2.0e6))
        );
        assert_ne!(
            base,
            flagship_update_question(tag, "benefit", 2.0, &temporal_request(2.0), &bayesian)
        );
        let period = flagship_period_question((0, 48), &temporal, &bayesian);
        assert_eq!(period, flagship_period_question((0, 48), &temporal, &bayesian));
        assert_ne!(period, flagship_period_question((0, 47), &temporal, &bayesian));
    }
    #[test]
    fn fa7_cost_request_keeps_column_and_treatment_outcome_roles() {
        let cases = [
            (vec![("x", vec![0.0_f64, 1.0]), ("y", vec![2.0, 3.0])], 0_u32, 1_u32),
            (vec![("y", vec![2.0, 3.0]), ("x", vec![0.0, 1.0])], 0, 1),
            (vec![("x", vec![2.0, 3.0]), ("y", vec![0.0, 1.0])], 0, 1),
            (vec![("x", vec![1.0, 0.0]), ("y", vec![2.0, 3.0])], 0, 1),
            (vec![("x", vec![0.0, 1.0]), ("y", vec![2.0, 3.0])], 1, 0),
        ];
        let key = |(columns, treatment, outcome): &(Vec<(&str, Vec<f64>)>, u32, u32)| {
            (
                columns
                    .iter()
                    .map(|(name, values)| {
                        ((*name).to_owned(), values.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
                    })
                    .collect::<Vec<_>>(),
                *treatment,
                *outcome,
            )
        };
        let digest = |(columns, treatment, outcome): &(Vec<(&str, Vec<f64>)>, u32, u32)| {
            let mut r = cost_request(1.0, 1.0);
            r.columns = columns
                .iter()
                .map(|(name, values)| ((*name).into(), values.clone()))
                .collect::<Vec<_>>()
                .into();
            r.treatment = VariableId::from_raw(*treatment);
            r.outcome = VariableId::from_raw(*outcome);
            let mut d = Declaration::new("fa7.flagship.cost");
            d.field("cost", &CostRequestIdentity(&r));
            d.finish()
        };
        for a in &cases {
            for b in &cases {
                assert_eq!(key(a) == key(b), digest(a) == digest(b));
            }
        }
    }
}
