//! Arbitrary law, posterior and nested callbacks under the one provider
//! contract: declare, plan, execute, reuse, register evidence, export and
//! resume.
//!
//! A callback is a function this library does not own. This module is the
//! executor of the callback protocol in `antecedent-contract`; it adds nothing
//! to what a callback may claim.
//!
//! 1. **Declare** a [`CallbackDeclaration`]: the operations the callback
//!    answers (mean, sample, distribution function, quantile function and
//!    posterior update are negotiated separately; one never implies another),
//!    its quantity and meaning, provider object and request identity, data,
//!    model, file, remote and environment dependencies, randomness, state and
//!    side-effect contract, support and the trust it claims. The declaration is
//!    an instance of the one interface-contract schema and bridges to the one
//!    provider contract; there is no second registry.
//! 2. **Plan** ([`CallbackSession::plan`]): reads declarations and stored
//!    records only. It takes no provider, so it cannot invoke one.
//! 3. **Execute** ([`CallbackSession::execute`]): negotiates the operation,
//!    checks the provider is the declared object, reuses a stored result when
//!    the replay contract and every identity match, otherwise invokes the
//!    provider under an explicit [`CallbackExecutionPolicy`] with invocation
//!    counts, cooperative cancellation and checked output validation.
//! 4. **Register** callbacks and their evidence in the one evidence ledger
//!    ([`register_callback_source`]) so nested callbacks' overlap is computed.
//! 5. **Export** a result ([`export_callback_result`]) as a portable,
//!    schema-checked artifact and **resume** it ([`CallbackSession::resume`]):
//!    a fresh process needs a supplied compatible provider, or the stage is
//!    recorded `unavailable` and the historical result stays inspectable.
//!
//! # Transported claims handed to a callback input
//!
//! A claim carried to a target population is handed to a callback input only
//! under a policy that accepts transported claims. The one-call facade entry that
//! seals the handoff and verifies it against the callback declaration is
//! `transport_handoff::hand_to_callback` (with `consume_for_callback` for the
//! consumer): library-level only; facade entry pending (the facade cannot name
//! `TransportHandoffArtifact` until `antecedent-io` re-exports
//! `transport_handoff_artifact`).
//!
//! # Limits, stated plainly
//!
//! * The wall-clock bound is enforced after the call returns: an in-process
//!   closure cannot be preempted, so a late result is discarded, not
//!   interrupted. A hard limit needs an isolated runtime, which is a separate,
//!   declared execution policy and is not provided here.
//! * Cancellation is cooperative: it is observed before an invocation, passed
//!   to the callback and observed after it.
//! * A result is `diagnostic` unless the callback is deterministic or seeded,
//!   has complete dependencies and is attested or verified; even then it is an
//!   external claim. Metadata never mints native trust, a joint law or an
//!   identification evidence, and no interval or posterior guarantee is
//!   carried: those routes refuse with `not_supported`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

pub use antecedent_contract::callback_protocol::{
    CALLBACK_OUTPUT_PORT, CallbackDeclaration, CallbackDependency, CallbackInput, CallbackKind,
    CallbackOperation, CallbackOutput, CallbackPhase, CallbackPlan, CallbackQuery, CallbackRequest,
    CallbackTrust, DependencyDeclaration, DependencyKind, InputSupplier, MAX_CALLBACK_DRAWS,
    MAX_CALLBACK_POINTS, RecomputeReason, ReplayContract, ResultStanding, RetryContract,
    UpdateDeclaration, ValidatedOutput, semantic_stream, standing_label, standing_of,
};
use antecedent_contract::callback_protocol::{
    StoredCallback, callback_source_declaration, plan_reuse, refusal, validate_output,
};
use antecedent_contract::evidence_ledger::{EvidenceLedger, LedgerError, Overlap, SourceId};
use antecedent_contract::interface_contract::{Connection, InterfaceContract, check_connection};
use antecedent_contract::{
    ExternalCapabilityRequest, ExternalRefusal, ExternalScientificObject, ProviderObjectIdentity,
    ProviderVerificationReceipt,
};
use antecedent_core::{CancellationToken, CausalRng, ExecutionContext, SemanticDigest};
pub use antecedent_io::callback_result_artifact::{
    CallbackOutcome, CallbackResultArtifact, CallbackResultArtifactError, CallbackResultMeta,
    CallbackResultRecord, MAX_CALLBACK_RESULT_ARTIFACT_BYTES, output_values_digest,
};
use antecedent_validate::predictive_assessment::{ForecastLaw, LawSource, ProviderTrustLabel};

use crate::analysis::supplied_identity::Declaration;
use crate::analysis::supplied_terminal::{FamilyPublication, enter_family};
use crate::planner::lowered::ProgramCell;
use crate::support::DeferredPublications;

/// A provider's own report that a call failed. It carries no scientific
/// authority and no value.
#[derive(Clone, Debug)]
pub struct CallbackFailure {
    /// Bounded supplier diagnostic.
    pub message: String,
}

impl CallbackFailure {
    /// A failure with a diagnostic.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self { message: message.into() }
    }
}

/// What one invocation is given. The RNG exists only for a seeded callback and
/// is the stream of its semantic stream identity, fresh for every invocation.
pub struct CallbackContext<'a> {
    /// The stream of a seeded callback; `None` for every other contract.
    pub rng: Option<CausalRng>,
    /// Cooperative cancellation token.
    pub cancellation: &'a CancellationToken,
    /// Which invocation of this request this is, from one.
    pub attempt: u64,
    /// The idempotency key of the request.
    pub idempotency_key: Option<&'a str>,
    /// Accepted outputs of the callbacks this one consumes, by input name.
    pub inputs: &'a BTreeMap<String, ValidatedOutput>,
}

/// A provider implementation supplied in this process. It is never serialized.
pub trait ProviderCallback {
    /// The exact provider object this implementation is. Execution checks it
    /// against the declaration; planning never calls the provider.
    fn identity(&self) -> &ProviderObjectIdentity;

    /// One invocation.
    ///
    /// # Errors
    /// A provider-defined failure; no claim is issued from it.
    fn invoke(
        &mut self,
        query: &CallbackQuery,
        ctx: &mut CallbackContext<'_>,
    ) -> Result<CallbackOutput, CallbackFailure>;

    /// The state identity the provider reports through the protocol (a version
    /// counter, a weights digest). A stateful callback that reports none
    /// cannot be shown current. Asking is a read, not an invocation.
    fn state_identity(&self) -> Option<String> {
        None
    }
}

/// A [`ProviderCallback`] from a closure.
pub struct FnCallback<F> {
    identity: ProviderObjectIdentity,
    call: F,
    state: Option<Box<dyn Fn() -> Option<String>>>,
}

impl<F> FnCallback<F>
where
    F: FnMut(&CallbackQuery, &mut CallbackContext<'_>) -> Result<CallbackOutput, CallbackFailure>,
{
    /// A provider that answers with `call`.
    #[must_use]
    pub fn new(identity: ProviderObjectIdentity, call: F) -> Self {
        Self { identity, call, state: None }
    }

    /// Report the state identity of the provider through `state` (a version counter, a
    /// weights digest). A stateful provider that reports none cannot be shown current.
    #[must_use]
    pub fn with_state_identity(mut self, state: impl Fn() -> Option<String> + 'static) -> Self {
        self.state = Some(Box::new(state));
        self
    }
}

impl<F> ProviderCallback for FnCallback<F>
where
    F: FnMut(&CallbackQuery, &mut CallbackContext<'_>) -> Result<CallbackOutput, CallbackFailure>,
{
    fn identity(&self) -> &ProviderObjectIdentity {
        &self.identity
    }

    fn invoke(
        &mut self,
        query: &CallbackQuery,
        ctx: &mut CallbackContext<'_>,
    ) -> Result<CallbackOutput, CallbackFailure> {
        (self.call)(query, ctx)
    }

    fn state_identity(&self) -> Option<String> {
        self.state.as_ref().and_then(|state| state())
    }
}

/// The explicit execution policy of one call.
#[derive(Clone, Debug)]
pub struct CallbackExecutionPolicy {
    /// Most provider invocations of this call. Zero refuses before any
    /// invocation. Retries are never automatic: a call invokes at most once.
    pub max_invocations: u64,
    /// Most values an accepted output may hold.
    pub max_output_values: usize,
    /// Wall-clock bound in milliseconds. Enforced after the call returns: the
    /// result is discarded; the call is not interrupted.
    pub wall_limit_ms: Option<u64>,
    /// Whether a side-effecting callback may be invoked by this call.
    pub allow_side_effects: bool,
    /// Where in a run the call is made.
    pub phase: CallbackPhase,
}

impl Default for CallbackExecutionPolicy {
    fn default() -> Self {
        Self {
            max_invocations: 1,
            max_output_values: MAX_CALLBACK_DRAWS as usize + 1,
            wall_limit_ms: None,
            allow_side_effects: false,
            phase: CallbackPhase::Execution,
        }
    }
}

/// An accepted answer.
#[derive(Clone, Debug)]
pub struct CallbackExecution {
    /// The accepted output.
    pub output: ValidatedOutput,
    /// Provider invocations this call made (zero when reused).
    pub invocations: u64,
    /// Whether a stored result answered the request.
    pub reused: bool,
    /// Why it was recomputed, when it was.
    pub recomputed_because: Option<RecomputeReason>,
    /// Diagnostic or supported external; never native.
    pub standing: ResultStanding,
    /// Declaration identity (hex).
    pub declaration_identity: String,
    /// Request identity (hex).
    pub request_identity: String,
    /// The state identity the provider reported after the call.
    pub state_identity: Option<String>,
    /// The digest (hex) of the evidence ledger state the overlap of the nested
    /// inputs was decided under; `None` when the callback has fewer than two
    /// callback inputs and so no overlap to decide.
    pub evidence_state_digest: Option<String>,
}

/// A refused or failed execution, with what actually happened.
#[derive(Clone, Debug)]
pub struct CallbackExecutionError {
    /// The typed refusal, with a registered reason code and a remedy.
    pub refusal: ExternalRefusal,
    /// Provider invocations this call made before it ended.
    pub invocations: u64,
    /// Provider invocations of this request so far, this call included.
    pub request_attempts: u64,
}

impl std::fmt::Display for CallbackExecutionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}{}: {} ({} invocation(s) this call)",
            antecedent_core::reason_code::PREFIX,
            self.refusal.code,
            self.refusal.detail,
            self.invocations
        )
    }
}

impl std::error::Error for CallbackExecutionError {}

impl CallbackExecutionError {
    fn before(refusal: ExternalRefusal, attempts: u64) -> Self {
        Self { refusal, invocations: 0, request_attempts: attempts }
    }
}

/// The identity of a callback admission: the entry alone, which declares no input.
fn admission_question(entry: &str) -> [u8; 32] {
    Declaration::new(&format!("{entry}.v2")).finish()
}

#[allow(
    clippy::result_large_err,
    reason = "The published callback error retains the structured admission report."
)]
fn admit_callback_publication(
    ctx: &ExecutionContext,
    cell: ProgramCell,
    entry: &'static str,
    attempts: impl FnOnce() -> u64,
) -> Result<FamilyPublication, CallbackExecutionError> {
    enter_family(ctx, cell, entry, admission_question(entry))
        .map(|(_scoped, publication)| publication)
        .map_err(|error| {
            CallbackExecutionError::before(
                ExternalRefusal::new(error.code(), "evaluate", error.detail)
                    .with_offending(error.to_string()),
                attempts(),
            )
        })
}

/// A refusal at the connection to a consumer, or of the execution after it.
#[derive(Clone, Debug)]
pub enum CallbackConnectionError {
    /// The declared quantity is not what the consumer needs; the provider was
    /// never invoked.
    Connection(Vec<ExternalRefusal>),
    /// The connection held and the execution was refused or failed.
    Execution(CallbackExecutionError),
}

/// The outcome of resuming a stored result.
#[derive(Clone, Debug)]
pub enum CallbackResume {
    /// The stored result stands: reused or recomputed under a supplied
    /// compatible provider.
    Answered(CallbackExecution),
    /// No compatible provider was supplied: the stage is recorded unavailable
    /// and the historical result stays inspectable.
    Unavailable {
        /// Index of the unavailable record in the session history.
        record: usize,
        /// The refusal that names what would support execution.
        refusal: ExternalRefusal,
    },
}

/// The slot of a request: component, query and seed. Excludes the declaration
/// version and the input digests so a changed dependency or input is seen as a
/// change of an answer, not as a different question.
fn slot_of(declaration: &CallbackDeclaration, request: &CallbackRequest) -> [u8; 32] {
    let mut writer =
        antecedent_core::CanonicalWriter::new("antecedent.callback_protocol.session_slot");
    writer.text(&declaration.component);
    request.query.write_canonical(&mut writer);
    writer.word(request.seed);
    writer.finish()
}

/// The two identities a history record is keyed by, computed once when the
/// record is stored so a later call never rebuilds them from the record.
#[derive(Clone, Copy, Debug)]
struct RecordIdentities {
    declaration: SemanticDigest,
    request: SemanticDigest,
}

impl RecordIdentities {
    fn of(declaration: &CallbackDeclaration, request: &CallbackRequest) -> Self {
        Self {
            declaration: declaration.canonical_identity(),
            request: request.identity(declaration),
        }
    }
}

/// One `execute` call: the caller's arguments and the identities and attempt
/// count the staged checks share.
#[derive(Clone, Copy)]
struct Call<'a> {
    declaration: &'a CallbackDeclaration,
    request: &'a CallbackRequest,
    inputs: &'a BTreeMap<String, ValidatedOutput>,
    policy: &'a CallbackExecutionPolicy,
    ids: RecordIdentities,
    /// Provider invocations of this request before the call.
    attempts: u64,
}

/// What the planning stage decided.
enum Decision {
    /// The stored result answers the request.
    Reuse(Box<CallbackExecution>),
    /// The provider is invoked, for this reason.
    Recompute(RecomputeReason),
}

/// Execution state of one process: the append-only history of results and the
/// count of provider invocations per request.
#[derive(Clone, Debug, Default)]
pub struct CallbackSession {
    history: Vec<CallbackResultRecord>,
    /// The identities of each history record, aligned with `history`.
    identities: Vec<RecordIdentities>,
    latest: BTreeMap<[u8; 32], usize>,
    attempts: BTreeMap<SemanticDigest, u64>,
    invocations: u64,
    state_probes: u64,
    ledger: EvidenceLedger,
    registered: BTreeMap<String, SourceId>,
}

impl CallbackSession {
    /// An empty session.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The evidence ledger the session decides nested-input overlap in.
    #[must_use]
    pub const fn ledger(&self) -> &EvidenceLedger {
        &self.ledger
    }

    /// Register a callback and its evidence in the session's ledger, so the
    /// overlap of nested inputs is computed when a callback that combines them
    /// is executed. Inner callbacks are resolved from the callbacks already
    /// registered in the session.
    ///
    /// # Errors
    /// As [`register_callback_source`].
    #[allow(
        clippy::result_large_err,
        reason = "a refusal is the cold path of a once-per-call check; boxing the error would change the public error type"
    )]
    pub fn register(
        &mut self,
        declaration: &CallbackDeclaration,
    ) -> Result<SourceId, CallbackRegistrationError> {
        let id = register_callback_source(&mut self.ledger, declaration, &self.registered)?;
        self.registered.insert(declaration.canonical_identity().to_hex(), id);
        Ok(id)
    }

    /// Decide, from the session ledger, that the callback inputs of
    /// `declaration` do not share observations. Every pair of callback inputs
    /// is checked; an input whose callback is not registered, or whose
    /// observations are not computable, is unknown overlap, which is never
    /// independence.
    ///
    /// Returns the ledger state digest the decision was made under, or `None`
    /// when there is no pair to decide.
    #[allow(
        clippy::result_large_err,
        reason = "a refusal is the cold path of a once-per-call check; boxing the error would not pay"
    )]
    fn check_nested_evidence(
        &self,
        declaration: &CallbackDeclaration,
    ) -> Result<Option<String>, ExternalRefusal> {
        let nested: Vec<(&str, &str)> = declaration
            .inputs
            .iter()
            .filter_map(|input| match &input.supplier {
                InputSupplier::Callback { identity, .. } => {
                    Some((input.name.as_str(), identity.as_str()))
                }
                InputSupplier::External => None,
            })
            .collect();
        if nested.len() < 2 {
            return Ok(None);
        }
        let mut sources = Vec::with_capacity(nested.len());
        for (name, identity) in &nested {
            let Some(id) = self.registered.get(*identity) else {
                return Err(refusal::nested_input_unregistered(name));
            };
            sources.push((*name, *id));
        }
        for (position, (first_name, first)) in sources.iter().enumerate() {
            for (second_name, second) in &sources[position + 1..] {
                if first == second {
                    return Err(refusal::nested_inputs_share_evidence(first_name, second_name, 1));
                }
                match self.ledger.overlap(*first, *second) {
                    Ok(Overlap::Independent) => {}
                    Ok(Overlap::SharedObservations { shared }) => {
                        return Err(refusal::nested_inputs_share_evidence(
                            first_name,
                            second_name,
                            shared,
                        ));
                    }
                    Ok(_) | Err(_) => {
                        return Err(refusal::nested_input_overlap_unknown(first_name, second_name));
                    }
                }
            }
        }
        Ok(Some(self.ledger.state_digest().to_hex()))
    }

    /// Every record, in the order produced; superseded results stay.
    #[must_use]
    pub fn history(&self) -> &[CallbackResultRecord] {
        &self.history
    }

    /// Provider invocations this session has made, failed attempts included.
    #[must_use]
    pub const fn invocations(&self) -> u64 {
        self.invocations
    }

    /// State-identity probes this session has made. A probe reads the state a
    /// stateful provider reports; it is not an invocation.
    #[must_use]
    pub const fn state_probes(&self) -> u64 {
        self.state_probes
    }

    /// Provider invocations of one request identity (hex).
    #[must_use]
    pub fn request_attempts(&self, request_identity: &str) -> u64 {
        antecedent_core::digest_from_lower_hex(request_identity)
            .map_or(0, |bytes| self.attempts_of(&SemanticDigest::from_bytes(bytes)))
    }

    /// Provider invocations of one request identity.
    #[must_use]
    pub fn attempts_of(&self, request_identity: &SemanticDigest) -> u64 {
        self.attempts.get(request_identity).copied().unwrap_or(0)
    }

    /// Append `record` to the history under its precomputed identities and
    /// return its index.
    fn push_record(&mut self, record: CallbackResultRecord, ids: RecordIdentities) -> usize {
        self.history.push(record);
        self.identities.push(ids);
        self.history.len() - 1
    }

    /// Record an invocation that entered the provider and produced no accepted
    /// output. The record is not a computed result and does not become the
    /// reusable latest answer.
    fn record_entered_attempt(
        &mut self,
        declaration: &CallbackDeclaration,
        request: &CallbackRequest,
        ids: RecordIdentities,
        attempt: u64,
        refusal: ExternalRefusal,
    ) -> CallbackExecutionError {
        self.push_record(
            CallbackResultRecord {
                declaration: declaration.clone(),
                request: request.clone(),
                outcome: CallbackOutcome::Unavailable {
                    reason: refusal.detail.clone(),
                    invocations: attempt,
                },
            },
            ids,
        );
        CallbackExecutionError { refusal, invocations: 1, request_attempts: attempt }
    }

    fn stored_for(
        &self,
        declaration: &CallbackDeclaration,
        request: &CallbackRequest,
    ) -> Option<(usize, StoredCallback)> {
        let index = *self.latest.get(&slot_of(declaration, request))?;
        let record = self.history.get(index)?;
        let ids = self.identities.get(index)?;
        let CallbackOutcome::Computed { state_identity, .. } = &record.outcome else {
            return None;
        };
        Some((
            index,
            StoredCallback {
                declaration_identity: ids.declaration,
                request_identity: ids.request,
                dependencies: record
                    .declaration
                    .dependencies
                    .complete()
                    .map(<[CallbackDependency]>::to_vec)
                    .unwrap_or_default(),
                state_identity: state_identity.clone(),
            },
        ))
    }

    /// Decide, from declarations and stored records alone, whether the stored
    /// result answers `request`. Takes no provider and never invokes one.
    ///
    /// `current_state` is the state identity of the provider now, when the
    /// caller holds it.
    ///
    /// # Errors
    /// A malformed declaration or query.
    #[allow(
        clippy::result_large_err,
        reason = "a refusal is the cold path of a once-per-call check; boxing the error would not pay"
    )]
    pub fn plan(
        &self,
        declaration: &CallbackDeclaration,
        request: &CallbackRequest,
        current_state: Option<&str>,
    ) -> Result<CallbackPlan, ExternalRefusal> {
        declaration.validate()?;
        request.query.validate()?;
        let stored = self.stored_for(declaration, request).map(|(_, stored)| stored);
        Ok(plan_reuse(declaration, request, stored.as_ref(), current_state))
    }

    /// Records whose declaration consumes the callback with `identity` (hex),
    /// directly or through other callbacks: the results invalidated when that
    /// callback's closure state, weights, files or remote version change.
    #[must_use]
    pub fn dependents_of(&self, identity: &str) -> Vec<usize> {
        let mut affected: BTreeSet<usize> = BTreeSet::new();
        let mut frontier: Vec<String> = vec![identity.to_owned()];
        while let Some(current) = frontier.pop() {
            for (index, record) in self.history.iter().enumerate() {
                let consumes = record.declaration.inputs.iter().any(|input| {
                    matches!(&input.supplier, InputSupplier::Callback { identity: inner, .. } if *inner == current)
                });
                if consumes && affected.insert(index) {
                    frontier.push(self.identities[index].declaration.to_hex());
                }
            }
        }
        affected.into_iter().collect()
    }

    #[allow(
        clippy::result_large_err,
        reason = "a refusal is the cold path of a once-per-call check; boxing the error would not pay"
    )]
    fn check_inputs(
        declaration: &CallbackDeclaration,
        request: &CallbackRequest,
        inputs: &BTreeMap<String, ValidatedOutput>,
    ) -> Result<(), ExternalRefusal> {
        for input in &declaration.inputs {
            let Some(value) = inputs.get(&input.name) else {
                return Err(refusal::request_mismatch(&input.name));
            };
            if value.output().operation() != input.operation {
                return Err(refusal::request_mismatch(&input.name));
            }
            let digest = output_values_digest(&value.output().values());
            if request.input_digests.get(&input.name) != Some(&digest) {
                return Err(refusal::request_mismatch(&input.name));
            }
        }
        if inputs.len() != declaration.inputs.len()
            || request.input_digests.len() != declaration.inputs.len()
        {
            return Err(refusal::request_mismatch("inputs"));
        }
        Ok(())
    }

    /// Answer `request` from the stored result or by invoking `provider`.
    ///
    /// The order of checks, each before any invocation: the declaration, the
    /// phase (`authorize`: planning never invokes; verification may return a
    /// stored result and never invokes), negotiation of exactly the requested
    /// operation through the one provider contract and the provider's identity
    /// (`negotiate`), the inputs and the overlap of the callback inputs
    /// in the session's evidence ledger (shared or unknown overlap is refused),
    /// the reuse plan (`plan_execution`; a state-identity probe runs only in
    /// execution, after the call would be allowed), the side-effect policy, the
    /// invocation bound, cancellation and the expected output size. After an
    /// invocation the attempt is recorded, then cancellation, the wall-clock
    /// bound and the checked output are applied. A provider failure, a
    /// post-call cancellation, a wall-limit refusal or an invalid output is an
    /// unavailable history record, not a computed result.
    ///
    /// # Errors
    /// A [`CallbackExecutionError`] carrying the typed refusal and the actual
    /// invocation counts. A failed call is not retried.
    #[allow(
        clippy::result_large_err,
        reason = "a refusal is the cold path of a once-per-call check; boxing the error would change the public error type"
    )]
    pub fn execute(
        &mut self,
        provider: &mut dyn ProviderCallback,
        declaration: &CallbackDeclaration,
        request: &CallbackRequest,
        inputs: &BTreeMap<String, ValidatedOutput>,
        policy: &CallbackExecutionPolicy,
        ctx: &ExecutionContext,
    ) -> Result<CallbackExecution, CallbackExecutionError> {
        let ids = RecordIdentities::of(declaration, request);
        let attempts = self.attempts_of(&ids.request);
        let publication = admit_callback_publication(
            ctx,
            ProgramCell::ProviderCallbackLawPosteriorProtocol,
            "CallbackSession::execute",
            || attempts,
        )?;
        let call = Call { declaration, request, inputs, policy, ids, attempts };
        let fail = |refusal: ExternalRefusal| CallbackExecutionError::before(refusal, attempts);
        Self::authorize(&call).map_err(fail)?;
        let negotiated = Self::negotiate(&call).map_err(fail)?;
        Self::check_inputs(declaration, request, inputs).map_err(fail)?;
        let evidence_state_digest = self.check_nested_evidence(declaration).map_err(fail)?;
        // The provider's own `identity` is code the caller supplied. It is read once, only after
        // every refusal that does not need the provider, and the copy is what is compared.
        self.guard_before_provider(&call, ctx).map_err(fail)?;
        let supplied = provider.identity().clone();
        Self::check_identity(&negotiated, &supplied, declaration).map_err(fail)?;
        let reason = match self
            .plan_execution(provider, &call, evidence_state_digest.clone(), ctx)
            .map_err(fail)?
        {
            Decision::Reuse(execution) => {
                let replay = admit_callback_publication(
                    ctx,
                    ProgramCell::ProviderCallbackReplayPolicy,
                    "CallbackSession::execute reuse",
                    || attempts,
                )?;
                if policy.phase == CallbackPhase::Execution {
                    replay.returned();
                }
                return Ok(*execution);
            }
            Decision::Recompute(reason) => {
                // Verification and planning read stored records only. A missing
                // reusable result is a refusal, not an invocation.
                if policy.phase != CallbackPhase::Execution {
                    return Err(fail(refusal::invocation_outside_execution(policy.phase.as_str())));
                }
                reason
            }
        };
        Self::guard_invocation(&call, ctx).map_err(fail)?;
        let execution =
            self.invoke_and_accept(provider, &call, ctx, reason, evidence_state_digest)?;
        if policy.phase == CallbackPhase::Execution {
            publication.returned();
        }
        Ok(execution)
    }

    /// The declaration and query are well formed, and planning never invokes.
    /// Verification is not refused here: it may still return a stored record.
    /// A verification or planning call that would invoke is refused after the
    /// reuse plan, before any provider call.
    #[allow(
        clippy::result_large_err,
        reason = "a refusal is the cold path of a once-per-call check; boxing the error would not pay"
    )]
    fn authorize(call: &Call<'_>) -> Result<(), ExternalRefusal> {
        call.declaration.validate()?;
        call.request.query.validate()?;
        match call.policy.phase {
            CallbackPhase::Planning => {
                Err(refusal::invocation_outside_execution(call.policy.phase.as_str()))
            }
            CallbackPhase::Verification | CallbackPhase::Execution => Ok(()),
        }
    }

    /// The declared object answers exactly the requested operation through the
    /// one provider contract, and `provider` is that object.
    #[allow(
        clippy::result_large_err,
        reason = "a refusal is the cold path of a once-per-call check; boxing the error would not pay"
    )]
    fn negotiate(call: &Call<'_>) -> Result<ProviderObjectIdentity, ExternalRefusal> {
        let declaration = call.declaration;
        let operation = call.request.query.operation();
        let object = if operation == CallbackOperation::PosteriorUpdate {
            declaration.update_object()
        } else {
            Some(declaration.provider_object())
        };
        let negotiated = object
            .ok_or_else(|| {
                refusal::operation_not_declared(operation.capability(), "posterior_update")
            })
            .and_then(|object: ExternalScientificObject| {
                if !declaration.operations.contains(&operation) {
                    return Err(refusal::operation_not_declared(
                        operation.capability(),
                        &declaration
                            .operations
                            .iter()
                            .copied()
                            .map(CallbackOperation::as_str)
                            .collect::<Vec<_>>()
                            .join(","),
                    ));
                }
                object
                    .negotiate(&ExternalCapabilityRequest {
                        expected_identity: declaration.identity.clone(),
                        operation: operation.capability(),
                    })
                    .map_err(|_| {
                        refusal::operation_not_declared(operation.capability(), "contract")
                    })
            })?;
        Ok(negotiated.identity().clone())
    }

    /// The declared object identity is the one the supplied provider reported, as plain data.
    #[allow(
        clippy::result_large_err,
        reason = "a refusal is the cold path of a once-per-call check; boxing the error would not pay"
    )]
    fn check_identity(
        negotiated: &ProviderObjectIdentity,
        supplied: &ProviderObjectIdentity,
        declaration: &CallbackDeclaration,
    ) -> Result<(), ExternalRefusal> {
        if supplied != negotiated {
            let expected = identity_label(
                &declaration.identity.object_id,
                &declaration.identity.version_id,
                &declaration.identity.snapshot_id,
            );
            let supplied =
                identity_label(&supplied.object_id, &supplied.version_id, &supplied.snapshot_id);
            return Err(refusal::provider_identity_mismatch(&expected, &supplied));
        }
        Ok(())
    }

    /// Every refusal that needs no provider code, before any provider code runs: cancellation,
    /// and, when no stored result can answer, the phase, the side-effect policy and the
    /// invocation bound. A stored result may answer without the provider being invoked, so a
    /// reusable record is not refused here.
    #[allow(
        clippy::result_large_err,
        reason = "a refusal is the cold path of a once-per-call check; boxing the error would not pay"
    )]
    fn guard_before_provider(
        &self,
        call: &Call<'_>,
        ctx: &ExecutionContext,
    ) -> Result<(), ExternalRefusal> {
        if ctx.cancellation.is_cancelled() {
            return Err(refusal::cancelled("before_invocation"));
        }
        let stored = self.stored_for(call.declaration, call.request);
        let stored_view = stored.as_ref().map(|(_, stored)| stored);
        match plan_reuse(call.declaration, call.request, stored_view, None) {
            CallbackPlan::Reuse => Ok(()),
            CallbackPlan::Refuse(refused) => Err(refused),
            CallbackPlan::Recompute(_) => {
                if call.policy.phase != CallbackPhase::Execution {
                    return Err(refusal::invocation_outside_execution(call.policy.phase.as_str()));
                }
                Self::guard_invocation(call, ctx)
            }
        }
    }

    /// Decide from the stored result whether to reuse it or to invoke the
    /// provider. A state-identity probe runs only when the replay decision
    /// needs the provider's current state, the phase is execution, and the
    /// call would not be refused before invocation.
    #[allow(
        clippy::result_large_err,
        reason = "a refusal is the cold path of a once-per-call check; boxing the error would not pay"
    )]
    fn plan_execution(
        &mut self,
        provider: &mut dyn ProviderCallback,
        call: &Call<'_>,
        evidence_state_digest: Option<String>,
        ctx: &ExecutionContext,
    ) -> Result<Decision, ExternalRefusal> {
        let declaration = call.declaration;
        let stored = self.stored_for(declaration, call.request);
        let stored_view = stored.as_ref().map(|(_, stored)| stored);
        // Planning without a probe. `StateUnknown` is the only decision a
        // later probe can change into reuse or `StateChanged`.
        let without_probe = plan_reuse(declaration, call.request, stored_view, None);
        let probe_would_decide =
            matches!(without_probe, CallbackPlan::Recompute(RecomputeReason::StateUnknown));
        let may_probe = probe_would_decide
            && call.policy.phase == CallbackPhase::Execution
            && Self::guard_invocation(call, ctx).is_ok();
        let current_state = if may_probe {
            self.state_probes += 1;
            provider.state_identity()
        } else {
            None
        };
        let plan = if current_state.is_some() {
            plan_reuse(declaration, call.request, stored_view, current_state.as_deref())
        } else {
            without_probe
        };
        match plan {
            CallbackPlan::Reuse => {
                if let Some((index, _)) = stored
                    && let CallbackOutcome::Computed { output, state_identity, .. } =
                        &self.history[index].outcome
                {
                    // A cached output was checked against the policy of
                    // its original execution. The current caller may
                    // impose a tighter bound, which reuse must respect.
                    if output.output().value_count() > call.policy.max_output_values {
                        return Err(refusal::output_too_large(call.policy.max_output_values));
                    }
                    return Ok(Decision::Reuse(Box::new(CallbackExecution {
                        output: output.clone(),
                        invocations: 0,
                        reused: true,
                        recomputed_because: None,
                        standing: standing_label(declaration, false),
                        declaration_identity: call.ids.declaration.to_hex(),
                        request_identity: call.ids.request.to_hex(),
                        state_identity: state_identity.clone(),
                        evidence_state_digest,
                    })));
                }
                Ok(Decision::Recompute(RecomputeReason::NoPriorResult))
            }
            CallbackPlan::Refuse(refused) => Err(refused),
            CallbackPlan::Recompute(reason) => Ok(Decision::Recompute(reason)),
        }
    }

    /// The side-effect policy, the invocation bound, cancellation and the
    /// expected output size, checked immediately before the provider is invoked.
    #[allow(
        clippy::result_large_err,
        reason = "a refusal is the cold path of a once-per-call check; boxing the error would not pay"
    )]
    fn guard_invocation(call: &Call<'_>, ctx: &ExecutionContext) -> Result<(), ExternalRefusal> {
        Self::guard_effects(call.declaration, call.request, call.policy, call.attempts)?;
        if call.policy.max_invocations == 0 {
            return Err(refusal::invocation_limit(0));
        }
        if call.attempts == u64::MAX {
            return Err(refusal::invocation_limit(u64::MAX));
        }
        if ctx.cancellation.is_cancelled() {
            return Err(refusal::cancelled("before_invocation"));
        }
        // The provider must not allocate or compute an answer the policy will
        // refuse. The query names the count before `invoke`.
        if call.request.query.expected_values() > call.policy.max_output_values {
            return Err(refusal::output_too_large(call.policy.max_output_values));
        }
        Ok(())
    }

    #[allow(
        clippy::result_large_err,
        reason = "a refusal is the cold path of a once-per-call check; boxing the error would not pay"
    )]
    fn guard_effects(
        declaration: &CallbackDeclaration,
        request: &CallbackRequest,
        policy: &CallbackExecutionPolicy,
        attempts: u64,
    ) -> Result<(), ExternalRefusal> {
        let ReplayContract::SideEffecting { retry } = &declaration.replay else {
            return Ok(());
        };
        if !policy.allow_side_effects {
            return Err(refusal::side_effects_not_allowed());
        }
        if attempts == 0 {
            return Ok(());
        }
        // An earlier attempt of this exact request exists: only a declared
        // idempotent contract, with the same key, within its bound, may repeat it.
        match retry {
            RetryContract::IdempotentKey { max_attempts }
                if request.idempotency_key.is_some() && attempts < u64::from(*max_attempts) =>
            {
                Ok(())
            }
            _ => Err(refusal::retry_outside_policy(attempts)),
        }
    }

    #[allow(clippy::too_many_lines)]
    #[allow(
        clippy::result_large_err,
        reason = "a refusal is the cold path of a once-per-call check; boxing the error would change the public error type"
    )]
    fn invoke_and_accept(
        &mut self,
        provider: &mut dyn ProviderCallback,
        call: &Call<'_>,
        ctx: &ExecutionContext,
        reason: RecomputeReason,
        evidence_state_digest: Option<String>,
    ) -> Result<CallbackExecution, CallbackExecutionError> {
        let Call { declaration, request, inputs, policy, ids, .. } = *call;
        let rng = match &declaration.replay {
            ReplayContract::SeededStochastic { stream_id } => {
                Some(semantic_stream(request.seed, stream_id))
            }
            _ => None,
        };
        let attempt = {
            let count = self.attempts.entry(ids.request).or_insert(0);
            *count += 1;
            *count
        };
        self.invocations += 1;
        let mut callback_ctx = CallbackContext {
            rng,
            cancellation: &ctx.cancellation,
            attempt,
            idempotency_key: request.idempotency_key.as_deref(),
            inputs,
        };
        let started = Instant::now();
        let outcome = provider.invoke(&request.query, &mut callback_ctx);
        let elapsed = started.elapsed();
        let output = match outcome {
            Ok(output) => output,
            Err(failure) => {
                return Err(self.record_entered_attempt(
                    declaration,
                    request,
                    ids,
                    attempt,
                    refusal::provider_failed(&failure.message),
                ));
            }
        };
        if ctx.cancellation.is_cancelled() {
            return Err(self.record_entered_attempt(
                declaration,
                request,
                ids,
                attempt,
                refusal::cancelled("after_invocation"),
            ));
        }
        if let Some(limit) = policy.wall_limit_ms
            && elapsed.as_millis() > u128::from(limit)
        {
            return Err(self.record_entered_attempt(
                declaration,
                request,
                ids,
                attempt,
                refusal::wall_limit_exceeded(limit, elapsed.as_millis()),
            ));
        }
        let accepted = match validate_output(
            &request.query,
            output,
            &declaration.support,
            policy.max_output_values,
        ) {
            Ok(accepted) => accepted,
            Err(refusal) => {
                return Err(self.record_entered_attempt(
                    declaration,
                    request,
                    ids,
                    attempt,
                    refusal,
                ));
            }
        };
        let state_identity = if matches!(
            declaration.replay,
            ReplayContract::Stateful { exposes_state_identity: true }
        ) {
            self.state_probes += 1;
            provider.state_identity()
        } else {
            None
        };
        let slot = slot_of(declaration, request);
        let index = self.push_record(
            CallbackResultRecord {
                declaration: declaration.clone(),
                request: request.clone(),
                outcome: CallbackOutcome::Computed {
                    output: accepted.clone(),
                    invocations: attempt,
                    state_identity: state_identity.clone(),
                },
            },
            ids,
        );
        self.latest.insert(slot, index);
        Ok(CallbackExecution {
            output: accepted,
            invocations: 1,
            reused: false,
            recomputed_because: Some(reason),
            standing: standing_label(declaration, false),
            declaration_identity: ids.declaration.to_hex(),
            request_identity: ids.request.to_hex(),
            state_identity,
            evidence_state_digest,
        })
    }

    /// Check the connection to a consumer through the interface contract, then
    /// execute. A mismatched population, regime, support or operation is
    /// refused before the provider is invoked.
    ///
    /// # Errors
    /// [`CallbackConnectionError::Connection`] when the declared quantity is
    /// not the consumer's, or [`CallbackConnectionError::Execution`].
    #[allow(
        clippy::too_many_arguments,
        reason = "the consumer contract and port are two further coordinates of one connection"
    )]
    #[allow(
        clippy::result_large_err,
        reason = "a refusal is the cold path of a once-per-call check; boxing the error would change the public error type"
    )]
    pub fn execute_for_consumer(
        &mut self,
        provider: &mut dyn ProviderCallback,
        declaration: &CallbackDeclaration,
        consumer: &InterfaceContract,
        consumed_port: &str,
        request: &CallbackRequest,
        inputs: &BTreeMap<String, ValidatedOutput>,
        policy: &CallbackExecutionPolicy,
        ctx: &ExecutionContext,
    ) -> Result<(Connection, CallbackExecution), CallbackConnectionError> {
        let connection = check_callback_connection(declaration, consumer, consumed_port)
            .map_err(CallbackConnectionError::Connection)?;
        let publication = admit_callback_publication(
            ctx,
            ProgramCell::ProviderCallbackConsumers,
            "CallbackSession::execute_for_consumer",
            || self.attempts_of(&RecordIdentities::of(declaration, request).request),
        )
        .map_err(CallbackConnectionError::Execution)?;
        let (execution, _) = DeferredPublications::capture(|| {
            self.execute(provider, declaration, request, inputs, policy, ctx)
        });
        let execution = execution.map_err(CallbackConnectionError::Execution)?;
        if policy.phase == CallbackPhase::Execution {
            publication.returned();
        }
        Ok((connection, execution))
    }

    #[allow(
        clippy::result_large_err,
        reason = "a refusal is the cold path of a once-per-call check; boxing the error would change the public error type"
    )]
    /// Resume a stored result from its portable artifact in this process.
    ///
    /// The artifact is consumed first (every identity recomputed, every bound
    /// applied). The historical result is kept in the session history either
    /// way. With a compatible `provider` the request is answered by reuse or
    /// recomputation under the replay contract; with none the stage is recorded
    /// as unavailable. A provider that is not the declared object is refused:
    /// declare the replacement and execute it as a new callback.
    ///
    /// # Errors
    /// An artifact the consumer refuses, or the refusal of the execution.
    pub fn resume(
        &mut self,
        bytes: &[u8],
        expected_identity: Option<&str>,
        provider: Option<&mut dyn ProviderCallback>,
        inputs: &BTreeMap<String, ValidatedOutput>,
        policy: &CallbackExecutionPolicy,
        ctx: &ExecutionContext,
    ) -> Result<CallbackResume, CallbackExecutionError> {
        let artifact = CallbackResultArtifact::from_bytes_in(bytes, expected_identity, ctx)
            .map_err(|error| {
                let (code, detail, message) = error.refusal().unwrap_or_else(|| {
                    (
                        antecedent_core::reason_code!("invalid_argument"),
                        antecedent_core::reason_details::callback_protocol::ARTIFACT_INVALID
                            .to_owned(),
                        error.to_string(),
                    )
                });
                CallbackExecutionError::before(
                    ExternalRefusal::new(code, "consume", detail).with_offending(message),
                    0,
                )
            })?;
        let record = artifact.record().clone();
        // The historical result is imported as it was; it is inspectable and a
        // later identical request may reuse it under the replay contract.
        let slot = slot_of(&record.declaration, &record.request);
        let ids = RecordIdentities::of(&record.declaration, &record.request);
        let publication = provider
            .as_ref()
            .map(|_| {
                admit_callback_publication(
                    ctx,
                    ProgramCell::ProviderCallbackPortableResult,
                    "CallbackSession::resume",
                    || self.attempts_of(&ids.request),
                )
            })
            .transpose()?;
        let known_attempts = match &record.outcome {
            CallbackOutcome::Computed { invocations, .. }
            | CallbackOutcome::Unavailable { invocations, .. } => *invocations,
        };
        if known_attempts > 0 {
            self.attempts
                .entry(ids.request)
                .and_modify(|attempts| *attempts = (*attempts).max(known_attempts))
                .or_insert(known_attempts);
        }
        let imported_computed = matches!(record.outcome, CallbackOutcome::Computed { .. });
        let index = self.push_record(record.clone(), ids);
        if imported_computed {
            self.latest.insert(slot, index);
        }
        let Some(provider) = provider else {
            let refusal = refusal::provider_unavailable(&format!(
                "{}/{}/{}/{}",
                record.declaration.identity.provider_id,
                record.declaration.identity.object_id,
                record.declaration.identity.version_id,
                record.declaration.identity.snapshot_id
            ));
            let unavailable = self.push_record(
                CallbackResultRecord {
                    declaration: record.declaration.clone(),
                    request: record.request.clone(),
                    outcome: CallbackOutcome::Unavailable {
                        reason: refusal.detail.clone(),
                        invocations: 0,
                    },
                },
                ids,
            );
            return Ok(CallbackResume::Unavailable { record: unavailable, refusal });
        };
        let (execution, _) = DeferredPublications::capture(|| {
            self.execute(provider, &record.declaration, &record.request, inputs, policy, ctx)
        });
        let execution = execution?;
        if let Some(publication) = publication.filter(|_| policy.phase == CallbackPhase::Execution)
        {
            publication.returned();
        }
        Ok(CallbackResume::Answered(execution))
    }
}

/// Check the connection of a callback's output to a consumer's port through
/// the one interface contract.
///
/// # Errors
/// Every defect, each a registered reason code with an
/// `interface_contract.*` detail and the declaration that would support it.
pub fn check_callback_connection(
    declaration: &CallbackDeclaration,
    consumer: &InterfaceContract,
    consumed_port: &str,
) -> Result<Connection, Vec<ExternalRefusal>> {
    check_connection(
        &declaration.interface_contract(),
        CALLBACK_OUTPUT_PORT,
        consumer,
        consumed_port,
    )
}

/// Check the connection of a producer's claim (a transported claim, an
/// observed summary) to one input of a callback through the one interface
/// contract.
///
/// # Errors
/// As [`check_callback_connection`].
pub fn check_claim_to_callback(
    producer: &InterfaceContract,
    produced_port: &str,
    declaration: &CallbackDeclaration,
    input: &str,
) -> Result<Connection, Vec<ExternalRefusal>> {
    check_connection(producer, produced_port, &declaration.interface_contract(), input)
}

/// Refusal of an interval from a callback law.
#[must_use]
pub fn refuse_interval() -> ExternalRefusal {
    refusal::interval_not_supported()
}

/// Refusal of a posterior or probability guarantee from a callback.
#[must_use]
pub fn refuse_posterior_guarantee() -> ExternalRefusal {
    refusal::posterior_guarantee_not_supported()
}

/// Refusal of native trust conferred by callback metadata.
#[must_use]
pub fn refuse_native_trust() -> ExternalRefusal {
    refusal::native_trust_not_conferred()
}

/// Refusal of an identification evidence conferred by a callback.
#[must_use]
pub fn refuse_identification_evidence() -> ExternalRefusal {
    refusal::identification_not_conferred()
}

/// Refusal of a joint law conferred by independently produced callback draws.
#[must_use]
pub fn refuse_joint_law() -> ExternalRefusal {
    refusal::joint_law_not_conferred()
}

/// A failure to register a callback in the evidence ledger.
#[derive(Debug)]
pub enum CallbackRegistrationError {
    /// The declaration or a nested input is not registrable.
    Declaration(ExternalRefusal),
    /// The ledger refused.
    Ledger(LedgerError),
}

#[allow(
    clippy::result_large_err,
    reason = "a refusal is the cold path of a once-per-call check; boxing the error would change the public error type"
)]
/// Register a callback and its evidence in the one evidence ledger, so a
/// nested callback's overlap with its inner callbacks and with other callbacks
/// is computed rather than asserted.
///
/// `inner_sources` maps the declaration identity (hex) of each inner callback
/// to the ledger source it was registered as.
///
/// # Errors
/// An invalid declaration, an inner callback that is not registered, or a
/// ledger refusal.
pub fn register_callback_source(
    ledger: &mut EvidenceLedger,
    declaration: &CallbackDeclaration,
    inner_sources: &BTreeMap<String, SourceId>,
) -> Result<SourceId, CallbackRegistrationError> {
    declaration.validate().map_err(CallbackRegistrationError::Declaration)?;
    let source = callback_source_declaration(declaration, inner_sources)
        .map_err(CallbackRegistrationError::Declaration)?;
    ledger.add_source(source).map_err(CallbackRegistrationError::Ledger)
}

#[allow(
    clippy::result_large_err,
    reason = "a refusal is the cold path of a once-per-call check; boxing the error would change the public error type"
)]
/// Supersede a registered callback with its replacement (a new provider
/// version, a changed dependency): the ledger revalidates results that rest on
/// the old source.
///
/// # Errors
/// As [`register_callback_source`].
pub fn supersede_callback_source(
    ledger: &mut EvidenceLedger,
    old: SourceId,
    replacement: &CallbackDeclaration,
    inner_sources: &BTreeMap<String, SourceId>,
) -> Result<SourceId, CallbackRegistrationError> {
    replacement.validate().map_err(CallbackRegistrationError::Declaration)?;
    let source = callback_source_declaration(replacement, inner_sources)
        .map_err(CallbackRegistrationError::Declaration)?;
    let applied =
        ledger.supersede_source(old, source).map_err(CallbackRegistrationError::Ledger)?;
    applied.effect.created_source.ok_or_else(|| {
        CallbackRegistrationError::Declaration(refusal::request_mismatch("supersede"))
    })
}

/// Whether `receipt` is the verification the declaration names for the exact
/// provider object; only then does a verified standing hold.
#[must_use]
pub fn verification_holds(
    declaration: &CallbackDeclaration,
    receipt: &ProviderVerificationReceipt,
) -> bool {
    declaration.confirms_verification(receipt)
}

/// Serialize a result record as a portable `callback_result_v1` artifact. The
/// artifact is a declaration and an output, not a promise a closure runs
/// elsewhere.
///
/// # Errors
/// A record the protocol refuses, or an encoding failure.
pub fn export_callback_result(
    record: &CallbackResultRecord,
    artifact_id: &str,
) -> Result<Vec<u8>, CallbackResultArtifactError> {
    CallbackResultArtifact::to_bytes(record, artifact_id)
}

/// Consume a callback result artifact: rebuild and validate the declaration,
/// request and output and recompute every identity against the retained one.
/// Nothing is executed.
///
/// # Errors
/// As [`CallbackResultArtifact::from_bytes`].
pub fn consume_callback_result(
    bytes: &[u8],
    expected_identity: Option<&str>,
) -> Result<CallbackResultArtifact, CallbackResultArtifactError> {
    CallbackResultArtifact::from_bytes(bytes, expected_identity)
}

/// Read a result's stored metadata without replaying it.
///
/// # Errors
/// Corruption, another version or a malformed container.
pub fn inspect_callback_result(
    bytes: &[u8],
) -> Result<CallbackResultMeta, CallbackResultArtifactError> {
    CallbackResultArtifact::inspect(bytes)
}

/// The predictive-assessment source of a callback law.
///
/// A callback is consumed by the assessment as a provider-supplied law, never
/// as an anonymous closure: the declaration supplies the provider object
/// identity and the trust label. A diagnostic callback (opaque dependencies,
/// stateful, side-effecting, or unverified) is refused, because its scores
/// could not be reproduced by anyone holding the declaration.
///
/// # Errors
/// A malformed declaration, or a diagnostic standing.
#[allow(
    clippy::result_large_err,
    reason = "a refusal is the cold path of a once-per-call check; boxing the error would not pay"
)]
pub fn predictive_law_source(
    declaration: &CallbackDeclaration,
    verification_confirmed: bool,
) -> Result<LawSource, ExternalRefusal> {
    declaration.validate()?;
    standing_of(declaration, verification_confirmed)?;
    let trust = match (&declaration.trust, verification_confirmed) {
        (CallbackTrust::ExactRequestVerified { .. }, true) => {
            ProviderTrustLabel::ExactRequestVerified
        }
        _ => ProviderTrustLabel::ExternallyAttested,
    };
    Ok(LawSource::Provider {
        identity: ProviderObjectIdentity {
            provider_id: declaration.identity.provider_id.clone(),
            object_id: declaration.identity.object_id.clone(),
            version_id: declaration.identity.version_id.clone(),
            snapshot_id: declaration.identity.snapshot_id.clone(),
            request_id: declaration.identity.request_id.clone(),
        },
        trust,
    })
}

/// The empirical-sample forecast law of an accepted sample output. The draws
/// are scored as the empirical distribution they are; nothing is inferred
/// about the callback's law beyond them.
///
/// # Errors
/// An output that is not a sample.
#[allow(
    clippy::result_large_err,
    reason = "a refusal is the cold path of a once-per-call check; boxing the error would not pay"
)]
pub fn forecast_law_from_sample(output: &ValidatedOutput) -> Result<ForecastLaw, ExternalRefusal> {
    match output.output() {
        CallbackOutput::Sample { draws } => {
            Ok(ForecastLaw::EmpiricalSample { draws: draws.clone() })
        }
        _ => Err(refusal::request_mismatch("sample")),
    }
}

/// The `object/version/snapshot` spelling of a provider identity in a mismatch refusal.
fn identity_label(
    object: &impl std::fmt::Display,
    version: &impl std::fmt::Display,
    snapshot: &impl std::fmt::Display,
) -> String {
    format!("{object}/{version}/{snapshot}")
}

#[cfg(test)]
mod question_tests {
    use super::admission_question;

    #[test]
    fn the_admission_question_is_deterministic_and_names_the_entry() {
        assert_eq!(admission_question("entry.one"), admission_question("entry.one"));
        assert_ne!(admission_question("entry.one"), admission_question("entry.two"));
    }
}
