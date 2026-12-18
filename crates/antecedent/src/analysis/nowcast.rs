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
//! [`Study::prepare_nowcast`] compiles the declaration under the execution context as a plan of
//! one node on the shared law-plan runner and returns a [`PreparedNowcast`] whose plan identity
//! covers the model, the observation design, the latent loading, the data, the targets, the
//! scope and the reconciliation, each by the identity its kernel object exposes, and whose
//! program identity is the one-node plan's. [`PreparedNowcast::execute`] runs the filter and the
//! predictive law as that plan, under the context's budgets (admitted by the runner before
//! allocating, cancellation polled), publishes under the family's unit and returns a
//! [`NowcastResult`]: the Gaussian predictive law of the targets with its declaration and law
//! identity, the filtered and smoothed state summaries, the scalar observations the model
//! contradicts, and draws on request under a draw-index alignment key. The result's
//! [`NowcastResult::measurement`] reads the records of the unit it ran under.
//!
//! # Reconciliation
//!
//! The summing structure is declared from aggregate rows over named bottom series, never inferred
//! from names or from data. The base law is sampled, the one minimum-trace map for the
//! declared error covariance is applied to every joint draw, and the reconciled draws are
//! checked for coherence with the structure; a draw set that fails is refused. The reconciled
//! law has its own law identity, and its declaration records the base law's identity, the
//! structure and the covariance choice. The method assumes unbiased base forecasts; that premise
//! is an obligation on the reconciled declaration and is not repaired. A missing value is
//! skipped rather than imputed, the parameters are the declared ones, and the predictive law is
//! the declared model's: those premises are obligations on the predictive declaration, and a
//! later operation receives them through [`LawDeclaration::derived`]. A reconciliation declared
//! in the plan composes with the nowcast in one plan,
//! one result and one artifact.
//!
//! A law that declares sampling is reconciled after the fact by [`reconcile_law`], and the
//! predictive law of a nowcast result by [`reconcile_nowcast`]. Each is a plan of one node of
//! the `LawReconciliation` family run by the shared runner: the reconciliation of a law is an
//! operation on a law, whatever produced it, the law is admitted to it as inside a graph, and it
//! publishes under its own unit.
//!
//! # Artifact
//!
//! [`NowcastResult::export`] seals the declaration, the plan identity and the result;
//! [`PreparedNowcast::plan`] runs the same one-node plan whose export is a study container.
//! [`consume_in`], [`consume_expecting_in`] and [`consume_with_identity_in`] verify the seal,
//! bound every declared size by the context, recompile the declaration as that one-node plan,
//! recompute the identity and replay it on the runner; the stored result must equal the replay
//! in every bit. The expected identity is established separately from the bytes.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::ExternalRefusal;
use antecedent_contract::evidence_ledger::{EvidenceLedger, SourceId};
use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_io::RetainedArtifactIdentity;
use antecedent_io_core::artifact_admission::artifact_byte_ceiling;
use antecedent_stats::result_law::{LawDeclaration, ResultLaw};

pub use antecedent_io::nowcast_artifact::{
    ErrorCovarianceDeclaration, InconsistentScalar, LatentSeries, NOWCAST_ARTIFACT_FEATURE,
    NOWCAST_ARTIFACT_MAGIC, NOWCAST_ARTIFACT_VERSION, NowcastArtifactWire, NowcastDeclaration,
    NowcastRefusal, NowcastResult, NowcastResultWire, NowcastScope, NowcastTarget, ObservedSeries,
    Reconciliation, ReconciliationDeclaration, ReconciliationResultWire, StateSpaceDeclaration,
    StructureRow, StructureTerm, TargetTerm, WindowKind, details,
};

use antecedent_io::nowcast_artifact::{CompiledNowcast, artifact_refused};

use super::law_plan::CompiledLawPlan;
use super::law_plan::standalone;
use crate::Study;

impl From<NowcastRefusal> for crate::CausalError {
    fn from(refusal: NowcastRefusal) -> Self {
        Self::Serialization(refusal.into())
    }
}

/// A compiled nowcast: the plan of one node its declaration compiles to, run by the shared
/// law-plan runner. Its program identity is the plan's; its plan identity covers the model, the
/// observation design, the latent loading, the data, the targets, the scope and the
/// reconciliation.
pub struct PreparedNowcast {
    plan: CompiledLawPlan,
}

impl crate::analysis::program_handle::CompiledProgramHandle for PreparedNowcast {
    fn program(&self) -> &std::sync::Arc<crate::planner::lowered::LoweredProgram> {
        crate::analysis::program_handle::CompiledProgramHandle::program(&self.plan)
    }
}

impl Study {
    /// Compile a nowcast declaration into one plan under the execution context.
    ///
    /// The state-space model is declared with fixed parameters: nothing is estimated. Every
    /// name, window, count and covariance is checked, every declared size is quoted against the
    /// context before it is allocated, and the plan's identity is computed from the identities
    /// of the model, the observation design, the latent loading, the data and the targets. The
    /// plan is lowered to its program; running it is [`PreparedNowcast::execute`].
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
        standalone::compile_nowcast(declaration, ctx).map(|plan| PreparedNowcast { plan })
    }
}

impl PreparedNowcast {
    /// Every layer of the compiled program.
    #[must_use]
    pub fn lowered(&self) -> &crate::planner::lowered::LoweredProgram {
        self.plan.lowered()
    }

    /// The plan view of the compiled program, with its route and the support decision of the
    /// route's unit. Reading it runs nothing.
    #[must_use]
    pub fn plan_view(&self) -> crate::planner::PlanView {
        self.plan.plan_view()
    }

    /// Identity of the compiled program: the identity of the plan of one node the declaration
    /// compiles to.
    #[must_use]
    pub fn identity(&self) -> SemanticDigest {
        self.plan.identity()
    }

    /// The plan of one node this nowcast runs as. Running it and exporting its result writes a
    /// study container; [`Self::execute`] returns the nowcast itself.
    #[must_use]
    pub const fn plan(&self) -> &CompiledLawPlan {
        &self.plan
    }

    fn compiled(&self) -> &CompiledNowcast {
        self.plan.nowcast().expect("a prepared nowcast holds a nowcast node")
    }

    /// The identity of the plan: the model, observation design, latent loading, data, targets,
    /// scope and reconciliation, each by the identity its kernel object exposes. Every result
    /// and artifact of the plan carries it.
    #[must_use]
    pub fn plan_identity(&self) -> SemanticDigest {
        self.compiled().identity()
    }

    /// The declaration the plan was compiled from.
    #[must_use]
    pub fn declaration(&self) -> &NowcastDeclaration {
        self.compiled().declaration()
    }

    /// The names of the target functionals, in declared order.
    #[must_use]
    pub fn target_names(&self) -> &[String] {
        self.compiled().target_names()
    }

    /// Run the plan of one node on the shared runner under the context and publish the result
    /// under the unit of the `Nowcast` family.
    ///
    /// # Errors
    /// A typed refusal for a budget the context does not admit, cancellation, a numerical
    /// failure or an incoherent reconciliation, and, in a release build, the support gate of
    /// the family's unit.
    pub fn execute(&self, ctx: &ExecutionContext) -> Result<NowcastResult, NowcastRefusal> {
        self.plan
            .execute(ctx)?
            .into_nowcast()
            .ok_or_else(|| artifact_refused("the nowcast plan published no nowcast"))
    }
}

/// Replay a decoded artifact as the plan of one node its declaration compiles to.
fn replay(
    wire: &NowcastArtifactWire,
    expected_identity: Option<&str>,
    ctx: &ExecutionContext,
) -> Result<NowcastResult, NowcastRefusal> {
    if let Some(plan) = &wire.declaration.reconciliation {
        let width = wire
            .declaration
            .targets
            .len()
            .saturating_add(plan.aggregates.len())
            .saturating_add(plan.bottom.len().saturating_mul(2));
        let bytes = (plan.draws as u128).saturating_mul(width as u128).saturating_mul(24);
        let ceiling = artifact_byte_ceiling(ctx);
        if bytes > ceiling as u128 {
            return Err(NowcastRefusal {
                refusals: vec![
                    ExternalRefusal::new(
                        antecedent_core::reason_code!("execution_resource_limit"),
                        "execute",
                        details::RESOURCE_LIMIT,
                    )
                    .with_offending(format!(
                        "{} reconciled draws of {width} coordinates need {bytes} bytes, above \
                         the byte ceiling of {ceiling} the context admits",
                        plan.draws
                    ))
                    .with_remedy("raise the context's memory limit or declare fewer draws"),
                ],
            });
        }
    }
    let prepared = Study::prepare_nowcast(&wire.declaration, ctx)?;
    let identity = prepared.plan_identity().to_hex();
    if identity != wire.identity {
        return Err(artifact_refused("the declaration does not hash to the stored plan identity"));
    }
    if expected_identity.is_some_and(|expected| expected != identity) {
        return Err(artifact_refused(
            "the plan identity is not the identity the consumer retained",
        ));
    }
    let result = prepared.execute(ctx)?;
    if result.to_wire() != wire.result {
        return Err(artifact_refused("the stored result is not the replay of the declaration"));
    }
    Ok(result)
}

/// Independently consume a nowcast artifact: verify the seal, recompile the declaration,
/// recompute the plan identity and replay the route, as the program the plan lowers to, to
/// identical result bits.
///
/// # Errors
/// A typed refusal for bytes that are not an artifact, a declaration that no longer compiles, a
/// stored result that is not the replay, or a budget or cancellation refusal.
pub fn consume_in(bytes: &[u8], ctx: &ExecutionContext) -> Result<NowcastResult, NowcastRefusal> {
    let wire = NowcastArtifactWire::decode_in(bytes, ctx)?;
    replay(&wire, None, ctx)
}

/// [`consume_in`], admitting only the artifact the consumer retained: the bytes bind to
/// `retained` before they are read.
///
/// # Errors
/// As [`consume_in`], and `external_binding_mismatch` when the bytes are not the retained
/// artifact.
pub fn consume_expecting_in(
    bytes: &[u8],
    retained: &RetainedArtifactIdentity,
    ctx: &ExecutionContext,
) -> Result<NowcastResult, NowcastRefusal> {
    antecedent_io::load_expecting(bytes, retained, |bytes| consume_in(bytes, ctx))
}

/// [`consume_in`], requiring the plan identity the consumer holds independently of the bytes.
///
/// # Errors
/// As [`consume_in`], and a refusal when the plan identity is not `expected_identity`.
pub fn consume_with_identity_in(
    bytes: &[u8],
    expected_identity: &str,
    ctx: &ExecutionContext,
) -> Result<NowcastResult, NowcastRefusal> {
    let wire = NowcastArtifactWire::decode_in(bytes, ctx)?;
    replay(&wire, Some(expected_identity), ctx)
}

/// [`consume_with_identity_in`], admitting only the artifact the consumer retained.
///
/// # Errors
/// As [`consume_with_identity_in`], and `external_binding_mismatch` when the bytes are not the
/// retained artifact.
pub fn consume_with_identity_expecting_in(
    bytes: &[u8],
    retained: &RetainedArtifactIdentity,
    expected_identity: &str,
    ctx: &ExecutionContext,
) -> Result<NowcastResult, NowcastRefusal> {
    antecedent_io::load_expecting(bytes, retained, |bytes| {
        consume_with_identity_in(bytes, expected_identity, ctx)
    })
}

/// Reconcile any law with named coordinates over a declared aggregation structure, as a plan of
/// one node of the `LawReconciliation` family run by the shared runner.
///
/// The law is admitted to the reconciliation as it is inside a graph. A law of retained joint
/// draws is reconciled as it is. Any other law is sampled `draws` times from `seed` when it
/// declares the sample operation, and refused naming the law and the operation when it does
/// not: nothing is approximated from another operation. The coordinates of the law must be
/// exactly the rows of the structure, by name. The program's declared inputs are the plan, the
/// law's identity under its declaration and its content digest, and the names.
///
/// # Errors
/// A typed refusal: a law the reconciliation does not admit, a law that does not declare
/// sampling, a structure row or law coordinate
/// without a counterpart, a rank-deficient or incoherent structure, a covariance that is not
/// positive definite, unaligned draws, a budget or cancellation refusal, or, in a release
/// build, the support gate of the family's unit.
pub fn reconcile_law(
    law: &ResultLaw,
    declaration: &LawDeclaration,
    names: &[String],
    plan: &ReconciliationDeclaration,
    ctx: &ExecutionContext,
) -> Result<Reconciliation, NowcastRefusal> {
    standalone::reconcile_law(law, declaration, names, plan, ctx)
}

/// Reconcile the predictive law of a nowcast result over a declared aggregation structure,
/// after the fact, as the program of the `LawReconciliation` family.
///
/// The base draws are the ones a declared reconciliation of the same plan would use, so the
/// reconciled law equals the one a composed plan returns for the same declaration. The outcome
/// is not part of the result's artifact; declare the reconciliation in the plan for one study
/// that replays from one artifact.
///
/// # Errors
/// As [`reconcile_law`].
pub fn reconcile_nowcast(
    result: &NowcastResult,
    plan: &ReconciliationDeclaration,
    ctx: &ExecutionContext,
) -> Result<Reconciliation, NowcastRefusal> {
    reconcile_nowcast_with_source(result, plan, None, ctx)
}

/// Reconcile a nowcast using the registered rolling error rows. The ledger compares each test
/// source against its own origin's training source and binds the admitted source to the law.
///
/// # Errors
/// As [`reconcile_nowcast`], or an unusable source, a mismatched sample, or shared or unknown
/// observations at an origin.
pub fn reconcile_rolling_nowcast(
    result: &NowcastResult,
    plan: &ReconciliationDeclaration,
    ledger: &EvidenceLedger,
    errors: SourceId,
    ctx: &ExecutionContext,
) -> Result<Reconciliation, NowcastRefusal> {
    reconcile_nowcast_with_source(result, plan, Some((ledger, errors)), ctx)
}

fn reconcile_nowcast_with_source(
    result: &NowcastResult,
    plan: &ReconciliationDeclaration,
    errors: Option<(&EvidenceLedger, SourceId)>,
    ctx: &ExecutionContext,
) -> Result<Reconciliation, NowcastRefusal> {
    standalone::reconcile_nowcast(result, plan, errors, ctx)
}
