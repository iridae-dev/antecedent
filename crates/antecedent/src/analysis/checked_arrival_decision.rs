//! Checked producer evidence joined to the original decision.
//!
//! A carrier can only be issued by a native producer adapter that consumed the
//! original evidence and its independently retained identities. It keeps point
//! and aligned-law representations distinct; currentness is a separate premise.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{CanonicalWriter, ExecutionContext, execution::AdmissionLease};
use antecedent_design::RepairReportArtifact;
use antecedent_design::decision_contract::{DecisionContract, SourceRepresentation};
use antecedent_design::decision_eval::{MeanEstimate, MeanSource};
use antecedent_design::design_ranking_artifact::{
    ConsumeExpectation, DesignRankingArtifactWire, consume_wire,
};
use antecedent_io::convert::to_cbor;
use antecedent_io::distribution_artifact::DrawAlignment;
use antecedent_io::query_wire::ValueWire;
use antecedent_io::{RetainedArtifactIdentity, bind_retained_artifact};
use std::sync::Arc;

use super::claim_decision_programs::{
    CompiledContractDecision, ContractSource, compile_contract_decision,
};
use super::proposal_arrival::ArrivalArtifact;

/// Refusal at the checked producer/decision boundary.
#[derive(Debug, thiserror::Error)]
pub enum CheckedArrivalError {
    /// A replayed artifact or retained identity failed.
    #[error("checked arrival artifact: {0}")]
    Artifact(String),
    /// The original decision cannot read the offered carrier.
    #[error("checked arrival decision: {0}")]
    Decision(String),
    /// Retaining the source artifacts exceeds the declared memory limit.
    #[error("checked arrival artifacts exceed the memory limit")]
    Resource,
    /// Cancellation was requested.
    #[error("checked arrival was cancelled")]
    Cancelled,
    /// The compiler refused the checked decision.
    #[error(transparent)]
    Compiler(#[from] crate::CausalError),
}

/// Currentness is independent of artifact integrity and replay.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ArrivalCurrentness {
    /// No currentness authority has been joined to this source.
    NotChecked,
}

/// Independently replayed producer evidence. Fields and issuance are private:
/// caller-declared numbers or a public `MeanSource` cannot issue this authority.
#[derive(Clone, Debug)]
pub struct CheckedArrivalEvidence {
    proposal_identity: String,
    candidate_id: String,
    snapshot: String,
    original_decision_identity: String,
    causal_contract_identity: String,
    currentness: ArrivalCurrentness,
    _lease: Arc<AdmissionLease>,
    producer: CheckedProducer,
}

#[derive(Clone, Debug)]
enum CheckedProducer {
    FixedTrialContrast {
        state: ScientificQuantity,
        active: Box<ArrivalArtifact>,
        control: Box<ArrivalArtifact>,
        active_bytes: Vec<u8>,
        control_bytes: Vec<u8>,
        expected_active: RetainedArtifactIdentity,
        expected_control: RetainedArtifactIdentity,
    },
}

/// A compiled program plus the authenticated evidence it was lowered against.
#[derive(Clone, Debug)]
pub struct CompiledCheckedArrivalDecision {
    program: CompiledContractDecision,
    evidence: CheckedArrivalEvidence,
}

impl CompiledCheckedArrivalDecision {
    /// The existing compiler and its publication gate own execution.
    pub const fn program(&self) -> &CompiledContractDecision {
        &self.program
    }
    /// The original proposal identity, not a caller relabelled source.
    pub fn proposal_identity(&self) -> &str {
        &self.evidence.proposal_identity
    }
    /// The accepted candidate identity.
    pub fn candidate_id(&self) -> &str {
        &self.evidence.candidate_id
    }
    /// Currentness is reported separately from successful artifact replay.
    pub const fn currentness(&self) -> ArrivalCurrentness {
        self.evidence.currentness
    }
    /// The producer-checked data snapshot.
    pub fn snapshot(&self) -> &str {
        &self.evidence.snapshot
    }
}

fn artifact_error(e: impl std::fmt::Display) -> CheckedArrivalError {
    CheckedArrivalError::Artifact(e.to_string())
}
fn bad(message: &str) -> CheckedArrivalError {
    CheckedArrivalError::Decision(message.into())
}

/// Replay two actual fixed-trial arms, retaining both artifacts and their identities.
/// The result is a mean-only carrier; it does not invent an outcome or posterior law.
///
/// # Errors
/// A changed identity, mismatched source, unbound legacy schema, or mismatched
/// scientific coordinate is refused. The expected IDs must be retained independently.
pub fn checked_fixed_trial_arrival_expecting(
    active_bytes: &[u8],
    control_bytes: &[u8],
    expected_active: &RetainedArtifactIdentity,
    expected_control: &RetainedArtifactIdentity,
    expected_proposal: &str,
    ctx: &ExecutionContext,
) -> Result<CheckedArrivalEvidence, CheckedArrivalError> {
    if ctx.cancellation.is_cancelled() {
        return Err(CheckedArrivalError::Cancelled);
    }
    // CBOR decode, retained bytes, parsed artifacts, and receipt encoding coexist.
    // Reserve conservatively in the shared admission pool and keep the lease
    // with the checked carrier and receipt for as long as they remain live.
    let input_bytes = active_bytes.len().saturating_add(control_bytes.len());
    let quote =
        u64::try_from(input_bytes).unwrap_or(u64::MAX).saturating_mul(8).saturating_add(64 * 1024);
    if ctx.memory_limit_bytes().is_some_and(|limit| quote > limit) {
        return Err(CheckedArrivalError::Resource);
    }
    let lease = Arc::new(ctx.acquire_admission(0, quote).map_err(|_| {
        if ctx.cancellation.is_cancelled() {
            CheckedArrivalError::Cancelled
        } else {
            CheckedArrivalError::Resource
        }
    })?);
    bind_retained_artifact(active_bytes, expected_active).map_err(artifact_error)?;
    bind_retained_artifact(control_bytes, expected_control).map_err(artifact_error)?;
    let active =
        ArrivalArtifact::consume(active_bytes, expected_proposal, ctx).map_err(artifact_error)?;
    let control =
        ArrivalArtifact::consume(control_bytes, expected_proposal, ctx).map_err(artifact_error)?;
    let mut left = active.request.clone();
    let mut right = control.request.clone();
    left.assignment.clear();
    right.assignment.clear();
    if to_cbor(&left).map_err(artifact_error)? != to_cbor(&right).map_err(artifact_error)?
        || active.result.snapshot != control.result.snapshot
        || active.result.candidate_id != control.result.candidate_id
        || active.result.proposal_identity != control.result.proposal_identity
    {
        return Err(bad("arrived arms differ in evidence, snapshot or proposal"));
    }
    let repair = RepairReportArtifact::from_bytes(&left.repair_artifact).map_err(artifact_error)?;
    let schema = repair
        .premises
        .variable_schema
        .as_ref()
        .ok_or_else(|| bad("repair has no bound variable schema"))?;
    let premises = repair
        .premises
        .identification
        .as_ref()
        .filter(|_| repair.premises.family == "hedge")
        .ok_or_else(|| bad("producer is not a direct hedge trial"))?;
    let treatment = schema
        .names
        .get(premises.treatment as usize)
        .ok_or_else(|| bad("missing treatment coordinate"))?;
    let outcome = schema
        .names
        .get(premises.outcome as usize)
        .ok_or_else(|| bad("missing outcome coordinate"))?;
    let is_arm = |assignment: &[(u32, ValueWire)], level: f64| {
        assignment.len() == 1
            && assignment[0].0 == premises.treatment
            && match &assignment[0].1 {
                ValueWire::Float64(value) => *value == level,
                ValueWire::Int64(value) => (*value as f64) == level,
                _ => false,
            }
    };
    if !is_arm(&active.request.assignment, 1.0) || !is_arm(&control.request.assignment, 0.0) {
        return Err(bad("arrived arms do not match the binary treatment contrast"));
    }
    let ranking =
        DesignRankingArtifactWire::from_bytes(&left.ranking_artifact).map_err(artifact_error)?;
    consume_wire(&ranking, &ConsumeExpectation::default()).map_err(artifact_error)?;
    let state: ScientificQuantity = ranking
        .decision
        .state_quantity
        .clone()
        .ok_or_else(|| bad("ranking has no bound decision state"))?
        .try_into()
        .map_err(artifact_error)?;
    let units = left
        .catalog
        .environments
        .iter()
        .find(|e| e.identity == premises.population)
        .and_then(|e| e.variables.iter().find(|v| v.0 == premises.outcome))
        .and_then(|v| v.3.as_ref())
        .ok_or_else(|| bad("outcome has no declared units"))?;
    let expected = ScientificQuantity {
        variable_id: outcome.clone(),
        variable_name: outcome.clone(),
        role: QuantityRole::Outcome,
        units: units.clone(),
        population_id: premises.population.clone(),
        regime_id: format!("contrast:do({treatment}=1)-do({treatment}=0)"),
        horizon: 0,
        functional_id: "mean_difference".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    };
    state
        .require_same_coordinate(&expected)
        .map_err(|_| bad("ranking state is not the proposed trial contrast"))?;
    Ok(CheckedArrivalEvidence {
        proposal_identity: active.result.proposal_identity.clone(),
        candidate_id: active.result.candidate_id.clone(),
        snapshot: active.result.snapshot.clone(),
        original_decision_identity: ranking.decision.contract_identity,
        causal_contract_identity: repair.premises.contract.clone(),
        currentness: ArrivalCurrentness::NotChecked,
        _lease: lease,
        producer: CheckedProducer::FixedTrialContrast {
            state,
            active: Box::new(active),
            control: Box::new(control),
            active_bytes: active_bytes.to_vec(),
            control_bytes: control_bytes.to_vec(),
            expected_active: *expected_active,
            expected_control: *expected_control,
        },
    })
}

// The shared contract checks the compiler's real source variants; no producer
// may issue either representation merely by declaring it.
fn validate_source_coordinates(
    contract: &DecisionContract,
    source: &ContractSource,
) -> Result<(), CheckedArrivalError> {
    let (available, coordinates): (Vec<_>, Vec<ScientificQuantity>) = match source {
        ContractSource::Means(means) => {
            (vec![SourceRepresentation::Mean], means.coordinates.clone())
        }
        ContractSource::Law(law) => {
            let mut available =
                vec![SourceRepresentation::Mean, SourceRepresentation::MarginalDraws];
            if law.metadata().identity.alignment == DrawAlignment::Joint {
                available.push(SourceRepresentation::JointDraws);
            }
            let coordinates = law
                .quantities()
                .iter()
                .cloned()
                .map(ScientificQuantity::try_from)
                .collect::<Result<Vec<_>, _>>()
                .map_err(artifact_error)?;
            (available, coordinates)
        }
    };
    contract
        .source_requirement()
        .map_err(artifact_error)?
        .ok_or_else(|| bad("decision has no source requirement"))?
        .check(&available)
        .map_err(artifact_error)?;
    for input in contract.actions.iter().flat_map(|action| &action.inputs) {
        if !coordinates.iter().any(|q| q.require_same_coordinate(input).is_ok()) {
            return Err(bad("decision input differs from checked producer coordinates"));
        }
    }
    Ok(())
}

impl CheckedArrivalEvidence {
    /// Check the original decision and its carrier requirement before numeric projection,
    /// then lower with the existing compiled contract-decision implementation.
    ///
    /// # Errors
    /// A changed contract, wrong coordinate, unsupported representation, or compiler refusal.
    pub fn compile(
        self,
        contract: DecisionContract,
        ctx: &ExecutionContext,
    ) -> Result<CompiledCheckedArrivalDecision, CheckedArrivalError> {
        if contract.identity().map_err(artifact_error)? != self.original_decision_identity {
            return Err(bad("decision contract differs from the original ranking"));
        }
        let requirement = contract
            .source_requirement()
            .map_err(artifact_error)?
            .ok_or_else(|| bad("decision has no source requirement"))?;
        // A fixed-trial producer carries point means only. Refuse an unmet
        // demand before calculating the contrast.
        requirement.check(&[SourceRepresentation::Mean]).map_err(artifact_error)?;
        let source = match &self.producer {
            CheckedProducer::FixedTrialContrast {
                state,
                active,
                control,
                expected_active,
                expected_control,
                ..
            } => {
                let mean = active.result.mean.ok_or_else(|| bad("active arm has no mean"))?
                    - control.result.mean.ok_or_else(|| bad("control arm has no mean"))?;
                let mut writer = CanonicalWriter::new("antecedent.checked_arrival.mean.v1");
                writer
                    .text(&active.identity)
                    .text(&control.identity)
                    .text(&expected_active.to_hex())
                    .text(&expected_control.to_hex());
                ContractSource::Means(MeanSource {
                    coordinates: vec![state.clone()],
                    means: vec![mean],
                    estimate: MeanEstimate::Frequentist,
                    provider_id: writer.finish_hex(),
                    snapshot_id: self.snapshot.clone(),
                    causal_contract_id: self.causal_contract_identity.clone(),
                    rng_id: "none:checked_arrival".into(),
                })
            }
        };
        validate_source_coordinates(&contract, &source)?;
        let program = compile_contract_decision(contract, source, ctx)?;
        Ok(CompiledCheckedArrivalDecision { program, evidence: self })
    }
}

/// Maximum size of a checked join and its retained source artifacts.
const MAX_JOIN_BYTES: usize = 2 * super::proposal_arrival::MAX_ARRIVAL_BYTES + 8 * 1024 * 1024;

/// Portable checked join: the producer artifacts and original decision are kept
/// with independently retained identities, then replayed by the consumer.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckedArrivalDecisionReceipt {
    version: u32,
    proposal_identity: String,
    contract_identity: String,
    contract: Vec<u8>,
    active: Vec<u8>,
    control: Vec<u8>,
    expected_active: String,
    expected_control: String,
    program_identity: String,
    result_identity: String,
    currentness: String,
    digest: String,
    #[serde(skip)]
    _lease: Option<Arc<AdmissionLease>>,
    #[serde(skip)]
    _evidence_ids: Option<[String; 2]>,
}

impl CheckedArrivalDecisionReceipt {
    fn digest(&self) -> Result<String, CheckedArrivalError> {
        let mut canonical = self.clone();
        canonical.digest.clear();
        let body = to_cbor(&canonical).map_err(artifact_error)?;
        Ok(CanonicalWriter::new("antecedent.checked_arrival_decision.v1").bytes(&body).finish_hex())
    }

    /// Produce a receipt by replaying the source, checking its decision demand,
    /// and executing the existing compiled decision with its publication gate.
    ///
    /// # Errors
    /// Artifact, source, coordinate, demand, admission or evaluation refusal.
    pub fn produce_fixed_trial_expecting(
        active: &[u8],
        control: &[u8],
        expected_active: &RetainedArtifactIdentity,
        expected_control: &RetainedArtifactIdentity,
        expected_proposal: &str,
        contract: DecisionContract,
        ctx: &ExecutionContext,
    ) -> Result<
        (Self, antecedent_design::decision_eval::DecisionResult, ContractSource),
        CheckedArrivalError,
    > {
        use crate::analysis::program_handle::CompiledProgramHandle;
        use antecedent_design::decision_artifact::{
            DecisionContractArtifact, decision_result_fingerprint,
        };

        let evidence = checked_fixed_trial_arrival_expecting(
            active,
            control,
            expected_active,
            expected_control,
            expected_proposal,
            ctx,
        )?;
        let contract_artifact =
            DecisionContractArtifact::new(contract.clone()).map_err(artifact_error)?;
        let contract_identity = contract_artifact.identity().to_owned();
        let contract_bytes =
            contract_artifact.to_bytes("checked-arrival-decision").map_err(artifact_error)?;
        let compiled = evidence.compile(contract, ctx)?;
        let program_identity = compiled.program.program().identity().to_hex();
        let source = compiled.program.source().clone();
        let result = compiled.program.execute(ctx).map_err(artifact_error)?;
        let result_identity = decision_result_fingerprint(&result, &result.source.provider_id)
            .map_err(artifact_error)?;
        let CheckedProducer::FixedTrialContrast {
            active,
            control,
            active_bytes,
            control_bytes,
            ..
        } = &compiled.evidence.producer;
        let mut receipt = Self {
            version: 1,
            proposal_identity: expected_proposal.to_owned(),
            contract_identity,
            contract: contract_bytes,
            active: active_bytes.clone(),
            control: control_bytes.clone(),
            expected_active: expected_active.to_hex(),
            expected_control: expected_control.to_hex(),
            program_identity,
            result_identity,
            currentness: "not_checked".into(),
            digest: String::new(),
            _lease: Some(Arc::clone(&compiled.evidence._lease)),
            _evidence_ids: Some([active.identity.clone(), control.identity.clone()]),
        };
        receipt.digest = receipt.digest()?;
        if to_cbor(&receipt).map_err(artifact_error)?.len() > MAX_JOIN_BYTES {
            return Err(CheckedArrivalError::Resource);
        }
        Ok((receipt, result, source))
    }

    /// Replayed decision declaration and exact producer identities, available only
    /// on a receipt produced or consumed by the checked native path.
    ///
    /// # Errors
    /// The receipt has not been replayed or its decision declaration is invalid.
    pub fn replayed_inputs(&self) -> Result<(DecisionContract, [String; 2]), CheckedArrivalError> {
        let ids = self._evidence_ids.clone().ok_or_else(|| bad("receipt has not been replayed"))?;
        let contract = antecedent_design::decision_artifact::DecisionContractArtifact::from_bytes(
            &self.contract,
            &self.contract_identity,
        )
        .map_err(artifact_error)?
        .contract()
        .clone();
        Ok((contract, ids))
    }

    /// Encode the bounded receipt. Retain the identity of these bytes separately.
    ///
    /// # Errors
    /// The receipt cannot be encoded or exceeds the size bound.
    pub fn to_bytes(&self) -> Result<Vec<u8>, CheckedArrivalError> {
        let bytes = to_cbor(self).map_err(artifact_error)?;
        if bytes.len() > MAX_JOIN_BYTES {
            return Err(CheckedArrivalError::Resource);
        }
        Ok(bytes)
    }

    /// Admit independently retained bytes, reconsume both producer artifacts,
    /// recheck the original decision and demand, and replay the compiled result.
    /// Currentness remains `not_checked` until a separate authority supplies it.
    ///
    /// # Errors
    /// Any altered identity, producer, coordinate, decision, program or result.
    pub fn consume_expecting(
        bytes: &[u8],
        retained: &RetainedArtifactIdentity,
        expected_proposal: &str,
        ctx: &ExecutionContext,
    ) -> Result<
        (Self, antecedent_design::decision_eval::DecisionResult, ContractSource),
        CheckedArrivalError,
    > {
        use antecedent_design::decision_artifact::DecisionContractArtifact;
        if bytes.len() > MAX_JOIN_BYTES {
            return Err(CheckedArrivalError::Resource);
        }
        bind_retained_artifact(bytes, retained).map_err(artifact_error)?;
        let quote = u64::try_from(bytes.len())
            .unwrap_or(u64::MAX)
            .saturating_mul(4)
            .saturating_add(64 * 1024);
        if ctx.memory_limit_bytes().is_some_and(|limit| quote > limit) {
            return Err(CheckedArrivalError::Resource);
        }
        let decode_lease = ctx.acquire_admission(0, quote).map_err(|_| {
            if ctx.cancellation.is_cancelled() {
                CheckedArrivalError::Cancelled
            } else {
                CheckedArrivalError::Resource
            }
        })?;
        let mut receipt: Self = antecedent_io::convert::from_cbor(bytes).map_err(artifact_error)?;
        if receipt.version != 1
            || receipt.digest != receipt.digest()?
            || receipt.proposal_identity != expected_proposal
            || receipt.currentness != "not_checked"
        {
            return Err(bad("checked arrival receipt identity or proposal differs"));
        }
        let active_id =
            RetainedArtifactIdentity::from_hex(&receipt.expected_active).map_err(artifact_error)?;
        let control_id = RetainedArtifactIdentity::from_hex(&receipt.expected_control)
            .map_err(artifact_error)?;
        let contract =
            DecisionContractArtifact::from_bytes(&receipt.contract, &receipt.contract_identity)
                .map_err(artifact_error)?
                .contract()
                .clone();
        // The decoded receipt stays live while the producer replays, so both
        // its decode reservation and the nested producer reservation are held.
        let (again, result, source) = Self::produce_fixed_trial_expecting(
            &receipt.active,
            &receipt.control,
            &active_id,
            &control_id,
            expected_proposal,
            contract,
            ctx,
        )?;
        if again.program_identity != receipt.program_identity
            || again.result_identity != receipt.result_identity
            || again.digest != receipt.digest
        {
            return Err(bad("checked arrival decision replay differs"));
        }
        receipt._lease = again._lease.clone();
        receipt._evidence_ids = again._evidence_ids.clone();
        drop(decode_lease);
        Ok((receipt, result, source))
    }
}
