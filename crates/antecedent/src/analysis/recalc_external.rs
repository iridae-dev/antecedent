//! Executed, attested finite mean callbacks under the original shared planner.
//! Planning never invokes a provider. Metadata establishes no native causal proof or coupling.
// SPDX-License-Identifier: MIT OR Apache-2.0
use super::recalc_common::Fields;
use super::recalc_receipt::{Columns, Counter, RecalcReceipt, ReceiptRecorder};
use antecedent_contract::{
    BoundExternalClaim, CheckedCausalContract, DistributionMeaning, EquivalenceScope,
    ExternalProgramClaim, ExternalResponse, ExternalResult, ExternalTrustState,
    ExternalUncertaintyMeaning, ProgramBinding, ProviderObjectIdentity, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_core::recalc::{
    Boundary, Branch, ProviderStandingInput, RecalcCapabilities, RecalcPlan, RequestSupport,
    ResumeContext, RetargetSupport, Stage, StageIdentities, StageIdentity, StageStatus,
};
use antecedent_io::external_callback_artifact::ExternalCallbackArtifact;
use antecedent_io::external_claim_artifact::ExternalClaimArtifact;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Bytes charged to the memory limit per stage a session retains for its branches: the stage
/// key, its own and effective digests, and its plan row.
const BRANCH_STATE_BYTES_PER_STAGE: u64 = 256;

/// Declared replay premise. These labels do not prove callback purity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallbackPolicy {
    /// Complete declared dependencies, no effects and no RNG.
    Deterministic,
    /// Complete declared dependencies and the supplied seed, no effects.
    Seeded,
    /// Changing hidden state: invoke on every execution; portable replay is refused.
    Stateful,
    /// Effects may occur even when the call fails. Retry needs an explicit idempotency key.
    SideEffecting,
    /// Dependency completeness or effects are unknown; unavailable in this bounded route.
    Unknown,
}
impl CallbackPolicy {
    /// Durable replay label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Deterministic => "deterministic",
            Self::Seeded => "seeded",
            Self::Stateful => "stateful",
            Self::SideEffecting => "side_effecting",
            Self::Unknown => "unknown",
        }
    }
}
/// Exact implementation, input snapshot, environment and replay declarations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProviderDescriptor {
    /// Original external specification's provider execution identity.
    pub identity: ProviderObjectIdentity,
    /// Complete declared environment dependency identity.
    pub environment_id: String,
    /// Declared dependency/replay policy.
    pub policy: CallbackPolicy,
    /// Provider-declared support for retrying the same explicit idempotency key.
    pub idempotency_supported: bool,
}
impl ProviderDescriptor {
    /// Stable complete descriptor digest.
    #[must_use]
    pub fn digest(&self) -> StageIdentity {
        let mut text = String::new();
        for field in [
            self.identity.provider_id.as_str(),
            self.identity.object_id.as_str(),
            self.identity.version_id.as_str(),
            self.identity.snapshot_id.as_str(),
            self.identity.request_id.as_str(),
            self.environment_id.as_str(),
            self.policy.label(),
        ] {
            use std::fmt::Write;
            let _ = write!(text, "{}:{field}", field.len());
        }
        text.push(if self.idempotency_supported { '1' } else { '0' });
        text_identity("callback.descriptor.v1", &text)
    }
}
/// Complete bounded callback inputs and the existing scientific program contract.
#[derive(Clone, Debug)]
pub struct ExternalCallbackRequest {
    /// Shared planner branch.
    pub branch: Branch,
    /// Existing full scientific question and explicit action grid.
    pub program: ProgramBinding,
    /// Original external specification's claim about that question.
    pub claim: ExternalProgramClaim,
    /// Original checked contract premises; this adapter performs no causal identification.
    pub contract: CheckedCausalContract,
    /// Required actual provider implementation/environment.
    pub descriptor: ProviderDescriptor,
    /// Actual named raw numeric payload, all rows included in identity.
    pub columns: Columns,
    /// Declared finite model parameters, in canonical supplied order.
    pub model_parameters: Vec<(String, f64)>,
    /// Actual callback RNG seed, including deterministic callbacks' declared input identity.
    pub seed: u64,
    /// Explicit provider-supported idempotency key, passed unchanged to the callback.
    pub idempotency_key: Option<String>,
}
/// Foreign execution failure; no claim authority is issued from it.
#[derive(Clone, Debug)]
pub struct CallbackFailure {
    /// Bounded supplier diagnostic.
    pub message: String,
}
/// Narrow callback context: all numerical RNG inputs are request-bound.
/// Cancellation may stop execution; host kernel/thread/adaptive settings are not callback inputs.
#[derive(Clone)]
pub struct CallbackContext {
    /// RNG factory constructed from the exact request seed.
    pub rng: antecedent_core::RngFactory,
    /// Cooperative cancellation token; no hard preemption is promised.
    pub cancellation: antecedent_core::CancellationToken,
}
/// Provider implementation supplied in this process, never serialized.
pub trait ExternalMeanProvider {
    /// Actual implementation descriptor. Execution checks it; planning does not call this method.
    fn descriptor(&self) -> &ProviderDescriptor;
    /// One foreign invocation. Implementations may poll cooperative cancellation.
    /// # Errors
    /// Provider-defined execution failure; no successful claim is issued from it.
    fn invoke(
        &mut self,
        request: &ExternalCallbackRequest,
        ctx: &CallbackContext,
    ) -> Result<ExternalResponse, CallbackFailure>;
}
/// Attempt evidence survives failure without granting scientific output authority.
#[derive(Clone, Debug)]
pub struct InvocationAttempt {
    /// Exact attempted request.
    pub request_digest: StageIdentity,
    /// Actual callback entries, including failed calls.
    pub invocations: u64,
}
/// Typed executor refusal, with an optional non-authoritative attempt report.
#[derive(Debug)]
pub enum ExternalCallbackError {
    /// Preflight or output validation refusal.
    Request(&'static str),
    /// Original scientific binding refusal.
    Binding(Box<antecedent_contract::ExternalRefusal>),
    /// Original binding refusal after a counted callback invocation.
    BindingAttempt {
        /// Original typed scientific refusal.
        refusal: Box<antecedent_contract::ExternalRefusal>,
        /// Actual callback entries before the refusal.
        report: InvocationAttempt,
    },
    /// Invocation failed, was cancelled, or returned an invalid output.
    Attempt {
        /// Stable executor refusal detail.
        detail: &'static str,
        /// Actual callback entries before failure.
        report: InvocationAttempt,
        /// Bounded supplier or executor diagnostic.
        message: String,
    },
    /// Original shared planner refusal.
    Refused(Box<RecalcPlan>),
    /// Receipt or original portable artifact encoding error.
    Artifact(String),
}
impl ExternalCallbackError {
    /// Actual registered refusal code, preserving original binding and planner reasons.
    #[must_use]
    pub fn refusal_code(&self) -> &'static str {
        match self {
            Self::Binding(refusal) | Self::BindingAttempt { refusal, .. } => refusal.code,
            Self::Refused(plan) => plan
                .entries()
                .iter()
                .find_map(|entry| {
                    if let StageStatus::Refused { reason } = &entry.status {
                        Some(reason.reason_code())
                    } else {
                        None
                    }
                })
                .unwrap_or(antecedent_core::reason_code!("route_not_supported")),
            Self::Request(detail) | Self::Attempt { detail, .. } => match *detail {
                antecedent_core::reason_details::recalc::CANCELLED => {
                    antecedent_core::reason_code!("cancelled_no_claim")
                }
                antecedent_core::reason_details::recalc::MEMORY_BUDGET_EXCEEDED
                | antecedent_core::reason_details::recalc::BRANCH_RESOURCE_LIMIT
                | METADATA_RESOURCE_DETAIL => {
                    antecedent_core::reason_code!("execution_resource_limit")
                }
                antecedent_core::reason_details::recalc::UNAVAILABLE_PROVIDER => {
                    antecedent_core::reason_code!("score_table_unavailable")
                }
                antecedent_core::reason_details::external_recalc::POLICY_UNSUPPORTED
                | antecedent_core::reason_details::external_recalc::QUANTITY_UNSUPPORTED
                | antecedent_core::reason_details::external_recalc::REPLAY_UNSUPPORTED
                | antecedent_core::reason_details::external_recalc::RETRY_UNSAFE => {
                    antecedent_core::reason_code!("route_not_supported")
                }
                _ => antecedent_core::reason_code!("invalid_argument"),
            },
            Self::Artifact(_) => antecedent_core::reason_code!("invalid_argument"),
        }
    }
}
impl std::fmt::Display for ExternalCallbackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for ExternalCallbackError {}
/// Successfully issued attested mean response and actual branch work.
#[derive(Clone, Debug)]
pub struct ExternalCallbackOutcome {
    /// Original shared dependency plan.
    pub plan: RecalcPlan,
    /// Actual successful branch execution receipt.
    pub receipt: RecalcReceipt,
    /// Original checked external claim, remaining externally attested.
    pub claim: Arc<BoundExternalClaim>,
    /// Actual previous identities used by this execution, for independent receipt sealing.
    pub previous: StageIdentities,
    /// Actual requested identities used by this execution.
    pub requested: StageIdentities,
    /// Actual provider boundary and request capabilities used by this execution.
    pub capabilities: RecalcCapabilities,
}
#[derive(Clone)]
struct LiveOutput {
    claim: Arc<BoundExternalClaim>,
    artifact: Arc<ExternalCallbackArtifact>,
}
/// Transactional output retention and a separate non-retry ledger for attempted side effects.
#[derive(Clone)]
pub struct ExternalCallbackSession {
    previous: StageIdentities,
    live: Option<LiveOutput>,
    portable: Option<Arc<ExternalCallbackArtifact>>,
    /// Every provider attempt of the session, repeats included, by exact request digest.
    attempts: BTreeMap<StageIdentity, u64>,
    idempotency_bindings: BTreeMap<StageIdentity, StageIdentity>,
    epoch: u64,
    attempt_limit: usize,
    metadata_limits: ExternalMetadataLimits,
}
/// Side-effecting attempts a session admits, every repeat of a request counted, unless its owner declares another limit
/// with [`ExternalCallbackSession::with_attempt_limit`]. It is a retry policy on how many
/// external effects one session may cause, not a bound on the size of a problem.
pub const DEFAULT_ATTEMPT_LIMIT: usize = 256;

/// Detail of an external recalculation whose request or response metadata text exceeds the
/// artifact byte ceiling of the execution context.
const METADATA_RESOURCE_DETAIL: &str =
    antecedent_core::reason_details::external_recalc::METADATA_RESOURCE_LIMIT;

/// Declared tightenings of the identifier and metadata text an attested program, contract and
/// provider response carry. The default declares none: the total text of a request or of a
/// provider response is bounded by the artifact byte ceiling of the execution context, and a
/// session owner that distrusts a provider may declare smaller counts and lengths. Table sizes,
/// doses and quantities are not limited here (the dose grid fixes the response shape).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExternalMetadataLimits {
    /// Longest identifier, name or conditioning text, in bytes.
    pub max_text_bytes: usize,
    /// Most evidence ids and most assumption ids a contract or response header may name.
    pub max_ids: usize,
    /// Most accepted meanings a contract may list.
    pub max_meanings: usize,
    /// Most capabilities a response law may declare.
    pub max_capabilities: usize,
    /// Most conditioning entries on one quantity.
    pub max_conditioning: usize,
}
impl Default for ExternalMetadataLimits {
    fn default() -> Self {
        Self {
            max_text_bytes: usize::MAX,
            max_ids: usize::MAX,
            max_meanings: usize::MAX,
            max_capabilities: usize::MAX,
            max_conditioning: usize::MAX,
        }
    }
}
impl Default for ExternalCallbackSession {
    fn default() -> Self {
        Self::new()
    }
}
fn text_identity(domain: &str, text: &str) -> StageIdentity {
    StageIdentity::of(domain, &[text.as_bytes()])
}
pub(crate) fn quantity_bounded(
    quantity: &antecedent_contract::ScientificQuantity,
    limits: &ExternalMetadataLimits,
) -> bool {
    quantity.conditioning.len() <= limits.max_conditioning
        && [
            &quantity.variable_id,
            &quantity.variable_name,
            &quantity.units,
            &quantity.population_id,
            &quantity.regime_id,
            &quantity.functional_id,
            &quantity.transform_id,
        ]
        .into_iter()
        .all(|text| !text.is_empty() && text.len() <= limits.max_text_bytes)
        && quantity.conditioning.iter().all(|condition| {
            !condition.variable_id.is_empty()
                && condition.variable_id.len() <= limits.max_text_bytes
                && !condition.value_id.is_empty()
                && condition.value_id.len() <= limits.max_text_bytes
        })
}
/// Bytes of identifier and conditioning text one quantity carries.
pub(crate) fn quantity_text_bytes(quantity: &ScientificQuantity) -> usize {
    [
        &quantity.variable_id,
        &quantity.variable_name,
        &quantity.units,
        &quantity.population_id,
        &quantity.regime_id,
        &quantity.functional_id,
        &quantity.transform_id,
    ]
    .into_iter()
    .map(String::len)
    .chain(
        quantity
            .conditioning
            .iter()
            .map(|condition| condition.variable_id.len() + condition.value_id.len()),
    )
    .fold(0_usize, usize::saturating_add)
}

/// Bytes of identifier and metadata text a provider response carries.
fn response_metadata_bytes(response: &ExternalResponse) -> usize {
    let law_quantities = match &response.header.object {
        antecedent_contract::ExternalScientificObject::Law(law) => law.quantities.as_slice(),
        _ => &[],
    };
    response
        .header
        .evidence_ids
        .iter()
        .chain(&response.header.assumption_ids)
        .map(String::len)
        .chain(response.header.quantities.iter().chain(law_quantities).map(quantity_text_bytes))
        .fold(response.header.graph_id.len(), usize::saturating_add)
}

/// The refusal of metadata text above the artifact byte ceiling of `ctx`, or `None`.
fn metadata_ceiling_refusal(bytes: usize, ctx: &ExecutionContext) -> Option<&'static str> {
    (bytes > antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx))
        .then_some(METADATA_RESOURCE_DETAIL)
}

/// Invokes the provider once under the request seed and validates the response shape, identity and uncertainty.
fn invoke_attested_provider(
    request: &ExternalCallbackRequest,
    provider: &mut dyn ExternalMeanProvider,
    digest: StageIdentity,
    ctx: &ExecutionContext,
    limits: &ExternalMetadataLimits,
) -> Result<(ExternalResponse, InvocationAttempt), ExternalCallbackError> {
    let report = InvocationAttempt { request_digest: digest, invocations: 1 };
    let callback_context = CallbackContext {
        rng: antecedent_core::RngFactory::from_seed(request.seed),
        cancellation: ctx.cancellation.clone(),
    };
    let mut response = antecedent_core::execution_attempt::run_operation(
        antecedent_core::execution_attempt::Operation::ProviderInvocation,
        || provider.invoke(request, &callback_context),
    )
    .map_err(|failure| ExternalCallbackError::Attempt {
        detail: antecedent_core::reason_details::external_recalc::CALLBACK_FAILED,
        report: report.clone(),
        message: failure.message.chars().take(1024).collect(),
    })?;
    if ctx.cancellation.is_cancelled() {
        return Err(ExternalCallbackError::Attempt {
            detail: antecedent_core::reason_details::recalc::CANCELLED,
            report,
            message: "cooperative cancellation after callback".into(),
        });
    }
    if let Some(detail) = metadata_ceiling_refusal(response_metadata_bytes(&response), ctx) {
        return Err(ExternalCallbackError::Attempt {
            detail,
            report,
            message: "the response metadata exceeds the artifact byte ceiling of the execution \
                      context"
                .into(),
        });
    }
    if !response_bounded(&response, request.program.dose_grid.len(), limits)
        || response.values.len() != request.program.dose_grid.len()
        || response.values.iter().any(|value| !value.is_finite())
        || response.header.object.identity() != &request.descriptor.identity
        || response.uncertainty != ExternalUncertaintyMeaning::None
    {
        return Err(ExternalCallbackError::Attempt {
            detail: antecedent_core::reason_details::external_recalc::INVALID_OUTPUT,
            report,
            message: "response shape, finite means, provider identity or uncertainty mismatch"
                .into(),
        });
    }
    response.header.trust = ExternalTrustState::ExternallyAttested {
        attestor: request.descriptor.identity.provider_id.clone(),
    };
    Ok((response, report))
}

/// Whether the response header is well-formed; it names at most one quantity per requested dose.
fn response_bounded(
    response: &ExternalResponse,
    doses: usize,
    limits: &ExternalMetadataLimits,
) -> bool {
    let antecedent_contract::ExternalScientificObject::Law(law) = &response.header.object else {
        return false;
    };
    response.header.graph_id.len() <= limits.max_text_bytes
        && response.header.quantities.len() <= doses
        && response.header.quantities.iter().all(|q| quantity_bounded(q, limits))
        && law.quantities.len() <= doses
        && law.quantities.iter().all(|q| quantity_bounded(q, limits))
        && law.capabilities.len() <= limits.max_capabilities
        && law.capabilities.contains(&antecedent_contract::ExternalCapability::Mean)
        && response.header.evidence_ids.len() <= limits.max_ids
        && response.header.assumption_ids.len() <= limits.max_ids
        && response
            .header
            .evidence_ids
            .iter()
            .chain(&response.header.assumption_ids)
            .all(|text| !text.is_empty() && text.len() <= limits.max_text_bytes)
}
/// Digest of ordered quantity coordinates, by their canonical field encoding.
fn quantities_digest(quantities: &[ScientificQuantity]) -> [u8; 32] {
    let mut stream = antecedent_core::CanonicalWriter::new("antecedent.callback.quantities.v1");
    stream.ordered_items(quantities, |stream, quantity| quantity.write_canonical(stream));
    stream.finish()
}
const fn meaning_tag(meaning: DistributionMeaning) -> &'static str {
    match meaning {
        DistributionMeaning::ParameterPosterior => "parameter_posterior",
        DistributionMeaning::CausalFunctionalPosterior => "causal_functional_posterior",
        DistributionMeaning::PosteriorPredictive => "posterior_predictive",
        DistributionMeaning::InterventionalPredictive => "interventional_predictive",
        DistributionMeaning::EstimatorSampling => "estimator_sampling",
        DistributionMeaning::Bootstrap => "bootstrap",
        DistributionMeaning::EmpiricalOutcome => "empirical_outcome",
    }
}
fn claim_fields(claim: &ExternalProgramClaim) -> Vec<u8> {
    Fields::new()
        .text(&claim.contract_id)
        .text(&claim.graph_id)
        .text(&claim.declared_identity)
        .text(&claim.treatment_id)
        .text(&claim.outcome_id)
        .text(&claim.population_id)
        .reals(&claim.doses)
        .text(&claim.dose_units)
        .bytes(&quantities_digest(&claim.quantities))
        .into_bytes()
}
fn contract_fields(contract: &CheckedCausalContract) -> Vec<u8> {
    let mut fields = Fields::new()
        .text(&contract.graph_id)
        .text(contract.identification.as_str())
        .bytes(&quantities_digest(&contract.estimand))
        .len(contract.accepted_meanings.len());
    for meaning in &contract.accepted_meanings {
        fields = fields.text(meaning_tag(*meaning));
    }
    fields = fields
        .texts(&contract.required_evidence_ids)
        .texts(&contract.required_assumption_ids)
        .len(contract.equivalences.len());
    for equivalence in &contract.equivalences {
        fields = fields.text(&equivalence.graph_id).text(&equivalence.justification_id);
        fields = match &equivalence.scope {
            EquivalenceScope::Regime { interventional_regime_id } => {
                fields.text("regime").text(interventional_regime_id)
            }
            EquivalenceScope::ConditionedTreatment { variable_id, value_to_regime } => {
                let mut fields = fields.text("conditioned_treatment").text(variable_id);
                fields = fields.len(value_to_regime.len());
                for (value, regime) in value_to_regime {
                    fields = fields.text(value).text(regime);
                }
                fields
            }
        };
    }
    fields.into_bytes()
}
impl ExternalCallbackRequest {
    /// Full input digest. Validate bounded request before using this method on untrusted inputs.
    #[must_use]
    pub fn digest(&self) -> StageIdentity {
        let mut parts = vec![
            Fields::new()
                .word(u64::from(self.branch.ordinal()))
                .text(&self.program.identity())
                .bytes(&claim_fields(&self.claim))
                .bytes(&contract_fields(&self.contract))
                .bytes(self.descriptor.digest().as_bytes())
                .word(self.seed)
                .flag(self.idempotency_key.is_some())
                .text(self.idempotency_key.as_deref().unwrap_or(""))
                .into_bytes(),
        ];
        for (name, values) in &self.columns {
            parts.push(name.as_bytes().to_vec());
            let mut hash = antecedent_core::CanonicalWriter::new("antecedent.callback.column.v1");
            hash.reals(values);
            parts.push(hash.finish().to_vec());
        }
        for (name, value) in &self.model_parameters {
            parts.push(name.as_bytes().to_vec());
            parts.push(value.to_bits().to_le_bytes().to_vec());
        }
        StageIdentity::of(
            "callback.request.v1",
            &parts.iter().map(Vec::as_slice).collect::<Vec<_>>(),
        )
    }
    pub(crate) fn validate(
        &self,
        limits: &ExternalMetadataLimits,
    ) -> Result<(), ExternalCallbackError> {
        if self.descriptor.policy == CallbackPolicy::Unknown {
            return Err(ExternalCallbackError::Request(
                antecedent_core::reason_details::external_recalc::POLICY_UNSUPPORTED,
            ));
        }
        self.metadata_guard(limits)?;
        if self.idempotency_key.is_some() && !self.descriptor.idempotency_supported {
            return Err(ExternalCallbackError::Request(
                antecedent_core::reason_details::external_recalc::IDEMPOTENCY_UNSUPPORTED,
            ));
        }
        // Table size is bounded by the caller's memory budget at execution, not by a literal.
        let rows = self.columns.n_rows();
        if self.columns.iter().any(|(name, values)| {
            name.is_empty()
                || name.len() > limits.max_text_bytes
                || values.len() != rows
                || values.iter().any(|v| !v.is_finite())
        }) || self.model_parameters.iter().any(|(name, value)| {
            name.is_empty() || name.len() > limits.max_text_bytes || !value.is_finite()
        }) || self
            .idempotency_key
            .as_ref()
            .is_some_and(|key| key.is_empty() || key.len() > limits.max_text_bytes)
        {
            return Err(ExternalCallbackError::Request(
                antecedent_core::reason_details::external_recalc::INVALID_REQUEST,
            ));
        }
        let column_names = self.columns.iter().map(|(name, _)| name).collect::<BTreeSet<_>>();
        let parameter_names =
            self.model_parameters.iter().map(|(name, _)| name).collect::<BTreeSet<_>>();
        if column_names.len() != self.columns.len()
            || parameter_names.len() != self.model_parameters.len()
        {
            return Err(ExternalCallbackError::Request(
                antecedent_core::reason_details::external_recalc::INVALID_REQUEST,
            ));
        }
        antecedent_contract::check_external_against_program(&self.program, &self.claim)
            .map_err(|error| ExternalCallbackError::Binding(Box::new(error)))?;
        if self.program.functional_id != "mean" || self.program.transform_id != "identity" {
            return Err(ExternalCallbackError::Request(
                antecedent_core::reason_details::external_recalc::QUANTITY_UNSUPPORTED,
            ));
        }
        if self.contract.graph_id != self.program.graph_id
            || self.contract.estimand != self.program.expected_quantities()
        {
            return Err(ExternalCallbackError::Request(
                antecedent_core::reason_details::external_recalc::CONTRACT_MISMATCH,
            ));
        }
        Ok(())
    }
    /// Bytes of identifier, name and conditioning text the request carries; the data columns
    /// are admitted separately against the memory limit.
    fn metadata_bytes(&self) -> usize {
        let p = &self.program;
        let c = &self.claim;
        let d = &self.descriptor;
        [
            &p.graph_id,
            &p.contract_id,
            &p.treatment_id,
            &p.outcome_id,
            &p.population_id,
            &p.intervention_kind,
            &p.dose_units,
            &p.outcome_units,
            &p.functional_id,
            &p.transform_id,
            &c.contract_id,
            &c.graph_id,
            &c.declared_identity,
            &c.treatment_id,
            &c.outcome_id,
            &c.population_id,
            &c.dose_units,
            &d.identity.provider_id,
            &d.identity.object_id,
            &d.identity.version_id,
            &d.identity.snapshot_id,
            &d.identity.request_id,
            &d.environment_id,
            &self.contract.graph_id,
        ]
        .into_iter()
        .map(String::len)
        .chain(
            self.contract
                .required_evidence_ids
                .iter()
                .chain(&self.contract.required_assumption_ids)
                .map(String::len),
        )
        .chain(self.claim.quantities.iter().chain(&self.contract.estimand).map(quantity_text_bytes))
        .chain(self.columns.iter().map(|(name, _)| name.len()))
        .chain(self.model_parameters.iter().map(|(name, _)| name.len()))
        .chain(self.idempotency_key.iter().map(String::len))
        .fold(0_usize, usize::saturating_add)
    }
    fn metadata_guard(&self, limits: &ExternalMetadataLimits) -> Result<(), ExternalCallbackError> {
        let bounded = |text: &String| !text.is_empty() && text.len() <= limits.max_text_bytes;
        let p = &self.program;
        let c = &self.claim;
        let d = &self.descriptor;
        // The dose grid, its claim and its quantities are the caller's own request size; each
        // dose is one callback value and the response shape must match them exactly.
        if self.contract.required_evidence_ids.len() > limits.max_ids
            || self.contract.accepted_meanings.len() > limits.max_meanings
            || self.contract.required_assumption_ids.len() > limits.max_ids
            || !self.contract.equivalences.is_empty()
            || [
                &p.graph_id,
                &p.contract_id,
                &p.treatment_id,
                &p.outcome_id,
                &p.population_id,
                &p.intervention_kind,
                &p.dose_units,
                &p.outcome_units,
                &p.functional_id,
                &p.transform_id,
                &c.contract_id,
                &c.graph_id,
                &c.declared_identity,
                &c.treatment_id,
                &c.outcome_id,
                &c.population_id,
                &c.dose_units,
                &d.identity.provider_id,
                &d.identity.object_id,
                &d.identity.version_id,
                &d.identity.snapshot_id,
                &d.identity.request_id,
                &d.environment_id,
                &self.contract.graph_id,
            ]
            .into_iter()
            .any(|text| !bounded(text))
            || self
                .contract
                .required_evidence_ids
                .iter()
                .chain(&self.contract.required_assumption_ids)
                .any(|text| !bounded(text))
            || self.claim.quantities.iter().chain(&self.contract.estimand).any(|quantity| {
                quantity.conditioning.len() > limits.max_conditioning
                    || [
                        &quantity.variable_id,
                        &quantity.variable_name,
                        &quantity.units,
                        &quantity.population_id,
                        &quantity.regime_id,
                        &quantity.functional_id,
                        &quantity.transform_id,
                    ]
                    .into_iter()
                    .any(|text| !bounded(text))
                    || quantity.conditioning.iter().any(|condition| {
                        !bounded(&condition.variable_id) || !bounded(&condition.value_id)
                    })
            })
        {
            return Err(ExternalCallbackError::Request(
                antecedent_core::reason_details::external_recalc::INVALID_REQUEST,
            ));
        }
        Ok(())
    }
    pub(crate) fn identities(&self, epoch: u64) -> StageIdentities {
        let mut ids = StageIdentities::new();
        ids.set(Stage::Graph, text_identity("callback.graph.v1", &self.program.graph_id));
        ids.set(Stage::Query, text_identity("callback.program.v1", &self.program.identity()));
        ids.set(Stage::TreatmentGrid, text_identity("callback.grid.v1", &self.program.identity()));
        ids.set(Stage::ExternalStudy(self.branch), self.digest());
        // The request carries no verification receipt, so the provider stands as
        // unverified; a standing that moves (a receipt appears, trust is revoked)
        // changes this stage and recomputes the provider request, never reuses it.
        ids.set_provider_standing(self.branch, &ProviderStandingInput::Unverified);
        ids.set(
            Stage::ProviderRequest(self.branch),
            text_identity(
                "callback.operation.v1",
                &format!("{}:{epoch}", self.descriptor.policy.label()),
            ),
        );
        ids
    }
}
impl ExternalCallbackSession {
    /// Empty process-local executor; no provider or claim is assumed.
    #[must_use]
    pub fn new() -> Self {
        Self {
            previous: StageIdentities::new(),
            live: None,
            portable: None,
            attempts: BTreeMap::new(),
            idempotency_bindings: BTreeMap::new(),
            epoch: 0,
            attempt_limit: DEFAULT_ATTEMPT_LIMIT,
            metadata_limits: ExternalMetadataLimits::default(),
        }
    }
    /// The same session admitting up to `limit` side-effecting attempts, a repeat of one
    /// request counting as an attempt each time. The ledger of attempted side effects is
    /// retained for the life of the session, so the limit is the owner's bound on how many
    /// external effects one session may cause.
    #[must_use]
    pub const fn with_attempt_limit(mut self, limit: usize) -> Self {
        self.attempt_limit = limit;
        self
    }
    /// The same session validating request and response metadata under `limits`.
    #[must_use]
    pub const fn with_metadata_limits(mut self, limits: ExternalMetadataLimits) -> Self {
        self.metadata_limits = limits;
        self
    }
    /// Actual issued claim, absent until successful native transaction finalization.
    #[must_use]
    pub fn issued_claim(&self) -> Option<&BoundExternalClaim> {
        self.live.as_ref().map(|live| live.claim.as_ref())
    }
    /// Last successful shared stage identities.
    #[must_use]
    pub const fn identities(&self) -> &StageIdentities {
        &self.previous
    }
    pub(crate) fn plan_inputs(
        &self,
        request: &ExternalCallbackRequest,
        supplied: bool,
    ) -> (StageIdentities, StageIdentities, RecalcCapabilities) {
        let supported = request.validate(&self.metadata_limits).is_ok();
        let epoch = if matches!(
            request.descriptor.policy,
            CallbackPolicy::Stateful | CallbackPolicy::SideEffecting
        ) {
            self.epoch
        } else {
            0
        };
        let mut previous = self.previous.clone();
        if self.portable.is_some() {
            previous.remove(Stage::ProviderRequest(request.branch));
        }
        let requested = if supported {
            request.identities(epoch)
        } else {
            let mut ids = self.previous.clone();
            ids.set(Stage::TreatmentGrid, text_identity("callback.invalid.v1", "unsupported"));
            ids.set(
                Stage::ProviderRequest(request.branch),
                text_identity("callback.invalid.v1", "unsupported"),
            );
            ids
        };
        (
            previous,
            requested,
            RecalcCapabilities {
                retarget: RetargetSupport::NotDeclared,
                request: if supported {
                    RequestSupport::OnGrid
                } else {
                    RequestSupport::Unsupported { supported_route: None }
                },
                boundary: if self.portable.is_some() {
                    Boundary::FreshProcess(ResumeContext {
                        supplied_provider: supplied,
                        ..ResumeContext::default()
                    })
                } else {
                    Boundary::InProcess
                },
            },
        )
    }
    /// Pure planning over declared inputs. No provider method, callback or side effect is invoked.
    #[must_use]
    pub fn plan(&self, request: &ExternalCallbackRequest) -> RecalcPlan {
        self.plan_with_provider(request, false)
    }
    /// Pure planning with a declared provider availability boundary; execution checks the actual provider.
    #[must_use]
    pub fn plan_with_provider(
        &self,
        request: &ExternalCallbackRequest,
        supplied: bool,
    ) -> RecalcPlan {
        let (previous, requested, capabilities) = self.plan_inputs(request, supplied);
        RecalcPlan::plan(&previous, &requested, &capabilities)
    }
    pub(crate) fn absorb_attempts(&mut self, other: &Self) {
        for (digest, count) in &other.attempts {
            let kept = self.attempts.entry(*digest).or_insert(0);
            *kept = (*kept).max(*count);
        }
        self.idempotency_bindings
            .extend(other.idempotency_bindings.iter().map(|(key, request)| (*key, *request)));
        self.epoch = self.epoch.max(other.epoch);
    }
    pub(crate) fn force_recompute(&mut self, branch: Branch) {
        self.previous.remove(Stage::ProviderRequest(branch));
    }
    /// Export original attested output and complete execution identities, never the callback.
    /// # Errors
    /// No successfully issued output or bounded artifact validation failure.
    pub fn export_output(&self) -> Result<Vec<u8>, ExternalCallbackError> {
        self.live
            .as_ref()
            .ok_or(ExternalCallbackError::Request(
                antecedent_core::reason_details::external_recalc::OUTPUT_UNAVAILABLE,
            ))?
            .artifact
            .export()
            .map_err(|error| ExternalCallbackError::Artifact(error.to_string()))
    }
    /// Independently validate portable output; a supplied provider must still replay it before issue.
    /// # Errors
    /// Original artifact/identity refusal or non-replayable stateful/effectful policy.
    pub fn resume(
        bytes: &[u8],
        request: &ExternalCallbackRequest,
    ) -> Result<Self, ExternalCallbackError> {
        Self::resume_with_limits(bytes, request, ExternalMetadataLimits::default())
    }
    /// [`Self::resume`] validating request metadata under `limits`; the resumed session keeps
    /// them.
    /// # Errors
    /// As [`Self::resume`].
    pub fn resume_with_limits(
        bytes: &[u8],
        request: &ExternalCallbackRequest,
        limits: ExternalMetadataLimits,
    ) -> Result<Self, ExternalCallbackError> {
        request.validate(&limits)?;
        if !matches!(
            request.descriptor.policy,
            CallbackPolicy::Deterministic | CallbackPolicy::Seeded
        ) {
            return Err(ExternalCallbackError::Request(
                antecedent_core::reason_details::external_recalc::REPLAY_UNSUPPORTED,
            ));
        }
        let artifact = ExternalCallbackArtifact::consume(
            bytes,
            request.digest().as_bytes(),
            request.descriptor.digest().as_bytes(),
        )
        .map_err(|error| ExternalCallbackError::Artifact(error.to_string()))?;
        if artifact.policy != request.descriptor.policy.label() {
            return Err(ExternalCallbackError::Request(
                antecedent_core::reason_details::external_recalc::REPLAY_MISMATCH,
            ));
        }
        let mut session = Self::new().with_metadata_limits(limits);
        session.previous = request.identities(0);
        session.portable = Some(Arc::new(artifact));
        Ok(session)
    }
    /// Invoke or reuse the original checked attested mean provider, transactionally.
    /// No automatic retry is performed, and cancellation is cooperative, not hard preemption.
    /// # Errors
    /// Invalid request/provider, unsafe retry, original scientific binding, cancellation or replay failure.
    pub fn execute(
        &mut self,
        request: &ExternalCallbackRequest,
        provider: Option<&mut dyn ExternalMeanProvider>,
        ctx: &ExecutionContext,
    ) -> Result<ExternalCallbackOutcome, ExternalCallbackError> {
        request.validate(&self.metadata_limits)?;
        if let Some(detail) = metadata_ceiling_refusal(request.metadata_bytes(), ctx) {
            return Err(ExternalCallbackError::Request(detail));
        }
        if ctx.cancellation.is_cancelled() {
            return Err(ExternalCallbackError::Request(
                antecedent_core::reason_details::recalc::CANCELLED,
            ));
        }
        let (previous, requested, capabilities) = self.plan_inputs(request, provider.is_some());
        let plan = RecalcPlan::plan(&previous, &requested, &capabilities);
        if !plan.is_executable() {
            return Err(ExternalCallbackError::Refused(Box::new(plan)));
        }
        let stage = Stage::ProviderRequest(request.branch);
        let changed = matches!(plan.status(stage), Some(StageStatus::Recomputed { .. }));
        let mut recorder = ReceiptRecorder::charged_to(ctx);
        if !changed {
            // A stored outcome is bound to the provider it was recorded under: a supplied
            // provider is read once (cancellation was checked above) and must be that one.
            if let Some(provider) = provider.as_deref()
                && provider.descriptor() != &request.descriptor
            {
                return Err(ExternalCallbackError::Request(
                    antecedent_core::reason_details::external_recalc::PROVIDER_MISMATCH,
                ));
            }
            let claim = Arc::clone(
                &self
                    .live
                    .as_ref()
                    .ok_or(ExternalCallbackError::Request(
                        antecedent_core::reason_details::external_recalc::OUTPUT_UNAVAILABLE,
                    ))?
                    .claim,
            );
            let receipt = recorder
                .finish(&plan)
                .map_err(|error| ExternalCallbackError::Artifact(error.to_string()))?;
            return Ok(ExternalCallbackOutcome {
                plan,
                receipt,
                claim,
                previous,
                requested,
                capabilities,
            });
        }
        let provider = provider.ok_or(ExternalCallbackError::Request(
            antecedent_core::reason_details::recalc::UNAVAILABLE_PROVIDER,
        ))?;
        let digest = self.admit_attempt(request, &*provider, ctx)?;
        let (response, report) =
            invoke_attested_provider(request, provider, digest, ctx, &self.metadata_limits)?;
        let (claim, artifact) = self.bind_attested_output(request, response, digest, report)?;
        recorder.record(Counter::ExternalInvocation(request.branch), 1);
        let receipt = recorder
            .finish(&plan)
            .map_err(|error| ExternalCallbackError::Artifact(error.to_string()))?;
        self.previous = requested.clone();
        self.live = Some(LiveOutput { claim: Arc::clone(&claim), artifact: Arc::new(artifact) });
        self.portable = None;
        Ok(ExternalCallbackOutcome { plan, receipt, claim, previous, requested, capabilities })
    }

    /// Admits one provider attempt: memory budget, provider identity, and the side-effect retry and idempotency ledger.
    fn admit_attempt(
        &mut self,
        request: &ExternalCallbackRequest,
        provider: &dyn ExternalMeanProvider,
        ctx: &ExecutionContext,
    ) -> Result<StageIdentity, ExternalCallbackError> {
        let values =
            request.columns.iter().fold(0_usize, |n, (_, values)| n.saturating_add(values.len()));
        let bytes =
            u64::try_from(values).unwrap_or(u64::MAX).saturating_mul(16).saturating_add(4_000_000);
        if ctx.memory_limit_bytes().into_iter().any(|limit| bytes > limit) {
            return Err(ExternalCallbackError::Request(
                antecedent_core::reason_details::recalc::MEMORY_BUDGET_EXCEEDED,
            ));
        }
        // The session keeps four stages per branch, and every plan holds a row and a status
        // for each of them; the number of branches is bounded only by the memory limit.
        let stages = self.previous.stages().count().saturating_add(4);
        let branch_bytes =
            u64::try_from(stages).unwrap_or(u64::MAX).saturating_mul(BRANCH_STATE_BYTES_PER_STAGE);
        if ctx.memory_limit_bytes().into_iter().any(|limit| branch_bytes > limit) {
            return Err(ExternalCallbackError::Request(
                antecedent_core::reason_details::recalc::BRANCH_RESOURCE_LIMIT,
            ));
        }
        let digest = request.digest();
        let key_binding = request.idempotency_key.as_ref().map(|key| {
            StageIdentity::of(
                "callback.idempotency.v1",
                &[request.descriptor.digest().as_bytes(), key.as_bytes()],
            )
        });
        if request.descriptor.policy == CallbackPolicy::SideEffecting
            && key_binding.is_some_and(|key| {
                self.idempotency_bindings.get(&key).is_some_and(|prior| *prior != digest)
            })
        {
            return Err(ExternalCallbackError::Request(
                antecedent_core::reason_details::external_recalc::IDEMPOTENCY_CONFLICT,
            ));
        }
        let side_effecting = request.descriptor.policy == CallbackPolicy::SideEffecting;
        let prior = self.attempts.get(&digest).copied().unwrap_or(0);
        if side_effecting && prior > 0 && request.idempotency_key.is_none() {
            return Err(ExternalCallbackError::Request(
                antecedent_core::reason_details::external_recalc::RETRY_UNSAFE,
            ));
        }
        // Every attempt counts, a repeat of one request included: the bound is on how many
        // external effects the session may cause, not on how many distinct requests it saw.
        let total = self.attempts.values().fold(0_u64, |n, count| n.saturating_add(*count));
        if side_effecting && total >= u64::try_from(self.attempt_limit).unwrap_or(u64::MAX) {
            return Err(ExternalCallbackError::Request(
                antecedent_core::reason_details::external_recalc::ATTEMPT_LIMIT,
            ));
        }
        // The provider's own descriptor is code the caller supplied: it is read once, here,
        // after every refusal that needs no provider, and the copy is what is compared.
        let supplied = provider.descriptor().clone();
        if supplied != request.descriptor {
            return Err(ExternalCallbackError::Request(
                antecedent_core::reason_details::external_recalc::PROVIDER_MISMATCH,
            ));
        }
        if side_effecting {
            self.attempts.insert(digest, prior.saturating_add(1));
            if let Some(key) = key_binding {
                self.idempotency_bindings.insert(key, digest);
            }
        }
        self.epoch = self.epoch.saturating_add(1);
        Ok(digest)
    }

    /// Binds the attested response to the original program and checks it against any portable replay target.
    fn bind_attested_output(
        &self,
        request: &ExternalCallbackRequest,
        response: ExternalResponse,
        digest: StageIdentity,
        report: InvocationAttempt,
    ) -> Result<(Arc<BoundExternalClaim>, ExternalCallbackArtifact), ExternalCallbackError> {
        let bound = antecedent_contract::bind_external_result_to_program(
            &request.program,
            &request.claim,
            &request.contract,
            &ExternalResult::Response(response),
        )
        .map_err(|error| ExternalCallbackError::BindingAttempt {
            refusal: Box::new(error),
            report: report.clone(),
        })?;
        let claim = Arc::new(bound.claim().clone());
        let scientific =
            ExternalClaimArtifact::from_bound_claim(&claim, &request.program.contract_id)
                .map_err(|error| ExternalCallbackError::Artifact(error.to_string()))?;
        let artifact = ExternalCallbackArtifact {
            request_digest: *digest.as_bytes(),
            provider_digest: *request.descriptor.digest().as_bytes(),
            policy: request.descriptor.policy.label().into(),
            identity: scientific.metadata().identity.clone(),
            artifact: scientific
                .to_bytes("executed-attested-callback")
                .map_err(|error| ExternalCallbackError::Artifact(error.to_string()))?,
        };
        if let Some(portable) = &self.portable
            && (artifact.identity != portable.identity
                || scientific.values()
                    != ExternalClaimArtifact::from_bytes(&portable.artifact, &portable.identity)
                        .map_err(|error| ExternalCallbackError::Artifact(error.to_string()))?
                        .values())
        {
            return Err(ExternalCallbackError::Attempt {
                detail: antecedent_core::reason_details::external_recalc::REPLAY_MISMATCH,
                report,
                message: "provided callback did not reproduce the portable attested output".into(),
            });
        }
        Ok((claim, artifact))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_digest_is_not_debug_formatting() {
        let descriptor = ProviderDescriptor {
            identity: ProviderObjectIdentity {
                provider_id: "p".into(),
                object_id: "o".into(),
                version_id: "v".into(),
                snapshot_id: "s".into(),
                request_id: "r".into(),
            },
            environment_id: "env".into(),
            policy: CallbackPolicy::Deterministic,
            idempotency_supported: false,
        };
        let debug = text_identity("callback.descriptor.v1", &format!("{descriptor:?}"));
        assert_ne!(descriptor.digest(), debug);
    }
}
