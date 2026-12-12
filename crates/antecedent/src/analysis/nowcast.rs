//! Nowcasting observation models and probabilistic hierarchical reconciliation.
//!
//! A nowcast is declared once and compiled into one plan:
//!
//! * a linear-Gaussian state-space model with **declared parameters**. The state-space kernel
//!   has no parameter estimation, and neither has this route: the transition, the state and
//!   initial covariances and the observation variances are inputs. Fitting them is a separate
//!   capability and nothing here stands in for it;
//! * series observed at their own frequencies through window aggregates (a sum, a mean or an
//!   end-of-window value over a declared window of the base clock) of the latent series;
//! * observed data with missing values and a ragged edge. A value that is not observed is
//!   skipped by the filter, never imputed, padded or cut back to the shortest series;
//! * the target functionals (aggregate rows over the latent series) and the coordinates the law
//!   is declared under;
//! * optionally a reconciliation of the predictive law over a declared aggregation structure.
//!
//! [`Study::prepare_nowcast`] compiles the declaration under the execution context and returns a
//! [`PreparedNowcast`] whose identity covers the model, the observation design, the latent
//! loading, the data, the targets, the scope and the reconciliation, each by the identity its
//! kernel object exposes. Executing it runs the filter and the predictive law under the
//! context's budgets (admitted before allocating, cancellation polled) and returns a
//! [`NowcastResult`]: the Gaussian predictive law of the targets with its declaration and law
//! identity, the filtered and smoothed state summaries, the scalar observations the model
//! contradicts, and draws on request under a draw-index alignment key.
//!
//! # Reconciliation
//!
//! The summing structure is declared from aggregate rows over named bottom series, never inferred
//! from names or from the data. The base law is sampled, the one minimum-trace map for the
//! declared error covariance is applied to every joint draw, and the reconciled draws are
//! checked for coherence with the structure; a draw set that fails is refused. The reconciled
//! law has its own law identity, and its declaration records the base law's identity, the
//! structure and the covariance choice. The method assumes unbiased base forecasts; that premise
//! is not repaired. A reconciliation declared in the plan composes with the nowcast in one plan,
//! one result and one artifact.
//!
//! # Artifact
//!
//! [`NowcastResult::export`] seals the declaration, the plan identity and the result.
//! [`consume_in`], [`consume_expecting_in`] and [`consume_with_identity_in`] verify the seal,
//! bound every declared size by the context, recompile, recompute the identity and replay the
//! route; the stored result must equal the replay in every bit. The expected identity is
//! established separately from the bytes.
//!
//! # Not yet registered
//!
//! The route is not registered as a capability unit. Its results are returned through
//! [`PreparedNowcast::execute_unpublished`] and carry no standing of any existing unit.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::ExternalRefusal;
use antecedent_core::execution::{AdmissionError, AdmissionLease};
use antecedent_core::{ExecutionContext, SemanticDigest};

#[doc(hidden)]
pub use antecedent_io::nowcast_artifact::reconcile_law;
pub use antecedent_io::nowcast_artifact::{
    ErrorCovarianceDeclaration, InconsistentScalar, LatentSeries, NOWCAST_ARTIFACT_FEATURE,
    NOWCAST_ARTIFACT_MAGIC, NOWCAST_ARTIFACT_VERSION, NowcastArtifactWire, NowcastDeclaration,
    NowcastRefusal, NowcastResult, NowcastResultWire, NowcastScope, NowcastTarget, ObservedSeries,
    Reconciliation, ReconciliationDeclaration, ReconciliationResultWire, StateSpaceDeclaration,
    StructureRow, StructureTerm, TargetTerm, WindowKind, consume_expecting_in, consume_in,
    consume_with_identity_in, details,
};

use antecedent_io::nowcast_artifact::CompiledNowcast;

use crate::Study;

impl From<NowcastRefusal> for crate::CausalError {
    fn from(refusal: NowcastRefusal) -> Self {
        Self::Serialization(refusal.into())
    }
}

/// A compiled nowcast: the kernel objects of its declaration, the identity of the plan they
/// form, and the admission of the bytes it retains.
pub struct PreparedNowcast {
    compiled: CompiledNowcast,
    _lease: AdmissionLease,
}

fn admission_refusal(error: &AdmissionError) -> NowcastRefusal {
    if matches!(error, AdmissionError::Cancelled) {
        return NowcastRefusal {
            refusals: vec![
                ExternalRefusal::new(
                    antecedent_core::reason_code!("cancelled_no_claim"),
                    "prepare",
                    details::CANCELLED,
                )
                .with_offending("cancelled before the nowcast was compiled".to_owned()),
            ],
        };
    }
    NowcastRefusal {
        refusals: vec![
            ExternalRefusal::new(
                antecedent_core::reason_code!("execution_resource_limit"),
                "prepare",
                details::RESOURCE_LIMIT,
            )
            .with_offending(error.to_string())
            .with_remedy("raise the context's memory limit or declare a smaller nowcast"),
        ],
    }
}

impl Study {
    /// Compile a nowcast declaration into one plan under the execution context.
    ///
    /// The state-space model is declared with fixed parameters: nothing is estimated. Every
    /// name, window, count and covariance is checked, every declared size is quoted against the
    /// context before it is allocated, and the plan's identity is computed from the identities
    /// of the model, the observation design, the latent loading, the data and the targets.
    ///
    /// # Errors
    /// A typed refusal for an unknown or duplicate series, a window that does not fit the clock
    /// under its edge policy, values that do not line up with their windows, a malformed or
    /// non-positive-semidefinite parameter, an incoherent reconciliation structure, a budget the
    /// context does not admit, or cancellation.
    pub fn prepare_nowcast(
        declaration: &NowcastDeclaration,
        ctx: &ExecutionContext,
    ) -> Result<PreparedNowcast, NowcastRefusal> {
        let compiled = antecedent_io::nowcast_artifact::compile(declaration, ctx)?;
        let retained = (declaration.clock as u64)
            .saturating_mul(64)
            .saturating_mul(
                (declaration.latent.len()
                    + declaration.observed.len()
                    + declaration.targets.len()
                    + 1) as u64,
            )
            .saturating_add(1024);
        let lease =
            ctx.acquire_admission(0, retained).map_err(|error| admission_refusal(&error))?;
        Ok(PreparedNowcast { compiled, _lease: lease })
    }
}

impl PreparedNowcast {
    /// The identity of the plan: the model, observation design, latent loading, data, targets,
    /// scope and reconciliation, each by the identity its kernel object exposes.
    #[must_use]
    pub const fn program_identity(&self) -> SemanticDigest {
        self.compiled.identity()
    }

    /// The declaration the plan was compiled from.
    #[must_use]
    pub const fn declaration(&self) -> &NowcastDeclaration {
        self.compiled.declaration()
    }

    /// The names of the target functionals, in declared order.
    #[must_use]
    pub fn target_names(&self) -> &[String] {
        self.compiled.target_names()
    }

    /// Run the plan under the context and return the result without publishing it under a
    /// capability unit: the result carries no standing of any existing unit.
    ///
    /// # Errors
    /// A typed refusal for a budget the context does not admit, cancellation, a numerical
    /// failure or an incoherent reconciliation.
    #[doc(hidden)]
    pub fn execute_unpublished(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<NowcastResult, NowcastRefusal> {
        self.compiled.execute(ctx)
    }
}
