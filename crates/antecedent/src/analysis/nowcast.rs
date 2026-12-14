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
//! [`Study::prepare_nowcast`] compiles the declaration under the execution context, lowers it to
//! a program of the `Nowcast` family and returns a [`PreparedNowcast`] whose plan identity covers
//! the model, the observation design, the latent loading, the data, the targets, the scope and
//! the reconciliation, each by the identity its kernel object exposes. [`PreparedNowcast::execute`]
//! runs the filter and the predictive law as that program, under the context's budgets (admitted
//! before allocating, cancellation polled), publishes under the family's unit and returns a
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
//! predictive law of a nowcast result by [`reconcile_nowcast`]. Each is a program of the
//! `LawReconciliation` family: the reconciliation of a law is an operation on a law, whatever
//! produced it, and publishes under its own unit.
//!
//! # Artifact
//!
//! [`NowcastResult::export`] seals the declaration, the plan identity and the result.
//! [`consume_in`], [`consume_expecting_in`] and [`consume_with_identity_in`] verify the seal,
//! bound every declared size by the context, recompile, recompute the identity and replay the
//! route under the program the plan lowers to; the stored result must equal the replay in every
//! bit. The expected identity is established separately from the bytes.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::ExternalRefusal;
use antecedent_contract::evidence_ledger::{EvidenceLedger, SourceId};
use antecedent_core::execution::{AdmissionError, AdmissionLease};
use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_io::RetainedArtifactIdentity;
use antecedent_stats::result_law::{LawDeclaration, ResultLaw};

pub use antecedent_io::nowcast_artifact::{
    ErrorCovarianceDeclaration, InconsistentScalar, LatentSeries, NOWCAST_ARTIFACT_FEATURE,
    NOWCAST_ARTIFACT_MAGIC, NOWCAST_ARTIFACT_VERSION, NowcastArtifactWire, NowcastDeclaration,
    NowcastRefusal, NowcastResult, NowcastResultWire, NowcastScope, NowcastTarget, ObservedSeries,
    Reconciliation, ReconciliationDeclaration, ReconciliationResultWire, StateSpaceDeclaration,
    StructureRow, StructureTerm, TargetTerm, WindowKind, details,
};

use antecedent_io::nowcast_artifact::{CompiledNowcast, reconcile_law as run_reconcile_law};

use crate::Study;
use crate::analysis::supplied_identity::{Declaration, Wire};
use crate::analysis::supplied_terminal::{
    FamilyPublication, compiled_terminal, enter_family, family_unit, lower_family,
};
use crate::planner::lowered::ProgramCell;

/// Tag of the declared inputs of a nowcast program.
const NOWCAST_QUESTION_TAG: &str = "antecedent.nowcast.program.v1";
/// Tag of the declared inputs of a reconciliation program.
const RECONCILIATION_QUESTION_TAG: &str = "antecedent.law_reconciliation.program.v1";
/// The evaluator a nowcast program names.
const NOWCAST_EVALUATOR: &str = "nowcast_artifact::CompiledNowcast::execute";
/// The evaluator a reconciliation of a law names.
const RECONCILIATION_EVALUATOR: &str = "nowcast_artifact::reconcile_law";
/// The evaluator a reconciliation of a nowcast result names.
const RESULT_RECONCILIATION_EVALUATOR: &str = "nowcast_artifact::NowcastResult::reconcile";

impl From<NowcastRefusal> for crate::CausalError {
    fn from(refusal: NowcastRefusal) -> Self {
        Self::Serialization(refusal.into())
    }
}

/// The refusal of the compiler itself: the support gate of the route's unit, before the kernel
/// runs.
fn compiler_refusal(
    code: &'static str,
    stage: &'static str,
    detail: &'static str,
    what: &impl std::fmt::Display,
) -> NowcastRefusal {
    NowcastRefusal {
        refusals: vec![
            ExternalRefusal::new(code, stage, detail)
                .with_offending(what.to_string())
                .with_remedy("run with a build whose unit for this route is supported"),
        ],
    }
}

fn nowcast_compile_error(error: &crate::CausalError) -> NowcastRefusal {
    let (code, detail) = match error {
        crate::CausalError::Support { id, .. } => {
            (id.as_str(), antecedent_core::reason_details::nowcast::UNIT_NOT_SUPPORTED)
        }
        _ => (antecedent_core::reason_code!("invalid_argument"), details::PARAMETER_INVALID),
    };
    compiler_refusal(code, "execute", detail, error)
}

fn nowcast_gate(refusal: &antecedent_core::NotSupported) -> NowcastRefusal {
    compiler_refusal(
        refusal.code(),
        "execute",
        antecedent_core::reason_details::nowcast::UNIT_NOT_SUPPORTED,
        refusal,
    )
}

fn reconciliation_gate(refusal: &antecedent_core::NotSupported) -> NowcastRefusal {
    compiler_refusal(
        refusal.code(),
        "reconcile",
        antecedent_core::reason_details::reconciliation::UNIT_NOT_SUPPORTED,
        refusal,
    )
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

/// The declared inputs of a nowcast program: the identity of its plan, which covers the model,
/// the observation design, the latent loading, the data, the targets, the scope and the
/// reconciliation.
fn nowcast_question(plan_identity: &str) -> [u8; 32] {
    Declaration::new(NOWCAST_QUESTION_TAG).field("plan", plan_identity).finish()
}

compiled_terminal! {
    /// A compiled nowcast: the program its declaration lowers to, the kernel objects of the
    /// declaration, the identity of the plan they form, and the admission of the bytes it
    /// retains.
    PreparedNowcast {
        compiled: CompiledNowcast,
        _lease: AdmissionLease,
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
        let question = nowcast_question(&compiled.identity().to_hex());
        let lowered = lower_family(ProgramCell::Nowcast, NOWCAST_EVALUATOR, question)
            .map_err(|error| nowcast_compile_error(&error))?;
        Ok(PreparedNowcast { lowered, compiled, _lease: lease })
    }
}

/// Stamp the unit the nowcast family publishes under on a result the program produced.
fn stamp_nowcast(mut result: NowcastResult) -> NowcastResult {
    result.set_measurement_unit(Some(("capability", family_unit(ProgramCell::Nowcast).as_str())));
    result
}

/// Stamp the unit the reconciliation family publishes under on a result the program produced.
fn stamp_reconciliation(mut result: Reconciliation) -> Reconciliation {
    result.set_measurement_unit(Some((
        "capability",
        family_unit(ProgramCell::LawReconciliation).as_str(),
    )));
    result
}

impl PreparedNowcast {
    /// The identity of the plan: the model, observation design, latent loading, data, targets,
    /// scope and reconciliation, each by the identity its kernel object exposes. Every result
    /// and artifact of the plan carries it.
    #[must_use]
    pub const fn plan_identity(&self) -> SemanticDigest {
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

    /// Run the plan as its program under the context and publish the result under the unit of
    /// the `Nowcast` family.
    ///
    /// # Errors
    /// A typed refusal for a budget the context does not admit, cancellation, a numerical
    /// failure or an incoherent reconciliation, and, in a release build, the support gate of
    /// the family's unit.
    pub fn execute(&self, ctx: &ExecutionContext) -> Result<NowcastResult, NowcastRefusal> {
        let (scoped, publication) =
            self.enter(ctx).map_err(|error| nowcast_compile_error(&error))?;
        publication.finish(self.compiled.execute(&scoped).map(stamp_nowcast))
    }
}

/// Replay a decoded artifact as the program its plan lowers to, and publish the replay.
fn replay(
    wire: &NowcastArtifactWire,
    expected_identity: Option<&str>,
    ctx: &ExecutionContext,
) -> Result<NowcastResult, NowcastRefusal> {
    let question = nowcast_question(&wire.identity);
    let (scoped, publication) =
        enter_family(ctx, ProgramCell::Nowcast, NOWCAST_EVALUATOR, question)
            .map_err(|error| nowcast_gate(&error))?;
    publication.finish(wire.replay_in(expected_identity, &scoped).map(stamp_nowcast))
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

/// Enter the reconciliation family for one reconciliation over `question`.
fn enter_reconciliation(
    evaluator: &'static str,
    question: [u8; 32],
    ctx: &ExecutionContext,
) -> Result<(ExecutionContext, FamilyPublication), NowcastRefusal> {
    enter_family(ctx, ProgramCell::LawReconciliation, evaluator, question)
        .map_err(|error| reconciliation_gate(&error))
}

/// Reconcile any law with named coordinates over a declared aggregation structure, as the
/// program of the `LawReconciliation` family.
///
/// A law of retained joint draws is reconciled as it is. Any other law is sampled `draws`
/// times from `seed` when it declares the sample operation, and refused naming the law and the
/// operation when it does not: nothing is approximated from another operation. The coordinates
/// of the law must be exactly the rows of the structure, by name. The program's declared inputs
/// are the law's identity under its declaration and its content digest, the names, and the
/// structure with its draw count and seed.
///
/// # Errors
/// A typed refusal: a law that does not declare sampling, a structure row or law coordinate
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
    let mut question = Declaration::new(RECONCILIATION_QUESTION_TAG);
    question
        .field("source", "law")
        .field("law", &law.law_identity(declaration))
        .field("content", &law.content_digest())
        .field("names", names)
        .field("plan", &Wire(plan));
    let (scoped, publication) =
        enter_reconciliation(RECONCILIATION_EVALUATOR, question.finish(), ctx)?;
    publication
        .finish(run_reconcile_law(law, declaration, names, plan, &scoped).map(stamp_reconciliation))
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
    let mut question = Declaration::new(RECONCILIATION_QUESTION_TAG);
    question
        .field("source", "nowcast")
        .field("plan_identity", &result.plan_identity())
        .field("law", &result.law_identity())
        .field("plan", &Wire(plan));
    if let Some((_, source)) = errors {
        question.field("rolling_error_source", &source.digest());
    }
    let (scoped, publication) =
        enter_reconciliation(RESULT_RECONCILIATION_EVALUATOR, question.finish(), ctx)?;
    let reconciled = match errors {
        Some((ledger, source)) => result.reconcile_rolling(plan, ledger, source, &scoped),
        None => result.reconcile(plan, &scoped),
    };
    publication.finish(reconciled.map(stamp_reconciliation))
}
