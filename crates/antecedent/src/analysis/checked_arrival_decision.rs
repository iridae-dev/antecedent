//! Checked producer evidence joined to the original decision.
//!
//! A carrier can only be issued by a native producer adapter that consumed the
//! original evidence and its independently retained identities. It keeps point
//! and aligned-law representations distinct; currentness is a separate premise.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{CanonicalWriter, ExecutionContext, execution::AdmissionLease};
use antecedent_design::decision_contract::{DecisionContract, SourceRepresentation};
use antecedent_design::decision_eval::{MeanEstimate, MeanSource};
use antecedent_design::design_ranking_artifact::{
    ConsumeExpectation, DesignRankingArtifactWire, consume_wire,
};
use antecedent_design::proposal_receipt::{ProposalBundle, ProposalReceipt};
use antecedent_design::{RepairConsumeLimits, RepairReportArtifact};
use antecedent_io::convert::to_cbor;
use antecedent_io::distribution_artifact::DrawAlignment;
use antecedent_io::quantity_wire::ScientificQuantityWire;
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
    /// A replayed artifact refused under a registered detail id.
    #[error("checked arrival artifact: {detail}: {message}")]
    Refused {
        /// Registered refusal detail id.
        detail: &'static str,
        /// What was refused.
        message: String,
    },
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
    lease: Arc<AdmissionLease>,
    producer: CheckedProducer,
}

#[derive(Clone, Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "The fixed-trial variant carries both retained arm artifacts inline; one value exists per checked receipt and boxing would only add indirection."
)]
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
    Adaptive {
        request: AdaptiveArrivalRequest,
        mean: MeanSource,
        law: Option<antecedent_io::distribution_artifact::DistributionArtifact>,
        _law_lease: Option<Arc<AdmissionLease>>,
    },
    Longitudinal {
        request: LongitudinalArrivalRequest,
        law: antecedent_io::distribution_artifact::DistributionArtifact,
    },
    AdaptiveChoice {
        request: AdaptiveChoiceArrivalRequest,
        mean: MeanSource,
        law: Option<antecedent_io::distribution_artifact::DistributionArtifact>,
        observation_ids: Vec<String>,
        _law_lease: Option<Arc<AdmissionLease>>,
    },
}

/// An adaptive choice experiment's declaration and its delivered task and response log.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdaptiveChoiceArrivalRequest {
    /// Original repair report.
    pub repair_artifact: Vec<u8>,
    /// Original design ranking.
    pub ranking_artifact: Vec<u8>,
    /// Candidate selected from the original proposal bundle.
    pub candidate_id: String,
    /// The predeclared design space, selection rule, stopping rule and participant source.
    pub plan: super::adaptive_choice_arrival::AdaptiveChoicePlan,
    /// Delivered task and response log.
    pub artifact: Vec<u8>,
    /// Independently retained byte identity of the log.
    pub retained_artifact_identity: String,
}

/// A predeclared history protocol and the retained native execution.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LongitudinalArrivalRequest {
    /// Original repair report.
    pub repair_artifact: Vec<u8>,
    /// Original design ranking.
    pub ranking_artifact: Vec<u8>,
    /// The candidate identified in the original proposal.
    pub candidate_id: String,
    /// Prospective scientific and numerical protocol.
    pub plan: super::longitudinal_arrival_adapter::LongitudinalArrivalPlan,
    /// Retained native compiled longitudinal execution.
    pub artifact: Vec<u8>,
    /// Independently retained identity of the source bytes.
    pub retained_artifact_identity: String,
}

/// Planned procedure and scientific mapping for an adaptive delivery.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdaptiveArrivalPlanWire {
    /// Exact native participant procedure.
    pub procedure_identity: String,
    /// Namespace of the retained participant source.
    pub participant_namespace: String,
    /// Maximum enrollment.
    pub participant_cap: u32,
    /// Numeric control assignment.
    pub control_arm: usize,
    /// Numeric active assignment.
    pub active_arm: usize,
    /// Scientific meaning of the posterior mean contrast.
    pub quantity: ScientificQuantityWire,
    /// Optional active-arm posterior mean coordinate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_quantity: Option<ScientificQuantityWire>,
    /// Optional control-arm posterior mean coordinate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control_quantity: Option<ScientificQuantityWire>,
    /// Include the contrast alongside the two arm means.
    #[serde(default = "adaptive_include_contrast", skip_serializing_if = "is_true")]
    pub include_contrast: bool,
}

fn adaptive_include_contrast() -> bool {
    true
}
#[allow(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde's skip_serializing_if hands the field by reference."
)]
fn is_true(value: &bool) -> bool {
    *value
}

impl AdaptiveArrivalPlanWire {
    fn plan<'a>(
        &'a self,
        quantity: &'a ScientificQuantity,
        active_quantity: Option<&'a ScientificQuantity>,
        control_quantity: Option<&'a ScientificQuantity>,
    ) -> super::adaptive_arrival_adapter::AdaptiveArrivalPlan<'a> {
        super::adaptive_arrival_adapter::AdaptiveArrivalPlan {
            procedure_identity: &self.procedure_identity,
            participant_namespace: &self.participant_namespace,
            participant_cap: self.participant_cap,
            control_arm: self.control_arm,
            active_arm: self.active_arm,
            quantity,
            active_quantity,
            control_quantity,
            include_contrast: self.include_contrast,
        }
    }

    /// Compute the native plan identity for the study candidate.
    ///
    /// # Errors
    /// Invalid plan or scientific coordinate.
    pub fn identity(&self) -> Result<String, CheckedArrivalError> {
        let quantity =
            ScientificQuantity::try_from(self.quantity.clone()).map_err(artifact_error)?;
        let active = self
            .active_quantity
            .clone()
            .map(ScientificQuantity::try_from)
            .transpose()
            .map_err(artifact_error)?;
        let control = self
            .control_quantity
            .clone()
            .map(ScientificQuantity::try_from)
            .transpose()
            .map_err(artifact_error)?;
        self.plan(&quantity, active.as_ref(), control.as_ref()).identity().map_err(artifact_error)
    }
}

/// Adaptive producer input and original proposal artifacts retained for replay.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdaptiveArrivalRequest {
    /// Original repair report.
    pub repair_artifact: Vec<u8>,
    /// Original design ranking.
    pub ranking_artifact: Vec<u8>,
    /// Candidate selected from the original proposal bundle.
    pub candidate_id: String,
    /// The predeclared plan, checked against the candidate requirement.
    pub plan: AdaptiveArrivalPlanWire,
    /// Delivered participant monitoring artifact.
    pub artifact: Vec<u8>,
    /// Independently retained byte identity.
    pub retained_artifact_identity: String,
    /// Independently retained monitoring contract identity.
    pub monitoring_identity: String,
    /// Independently retained participant source identity.
    pub source_identity: String,
}

/// A compiled program plus the authenticated evidence it was lowered against.
#[derive(Clone, Debug)]
pub struct CompiledCheckedArrivalDecision {
    program: CompiledContractDecision,
    evidence: CheckedArrivalEvidence,
}

impl CompiledCheckedArrivalDecision {
    /// The existing compiler and its publication gate own execution.
    #[must_use]
    pub const fn program(&self) -> &CompiledContractDecision {
        &self.program
    }
    /// The original proposal identity, not a caller relabelled source.
    #[must_use]
    pub fn proposal_identity(&self) -> &str {
        &self.evidence.proposal_identity
    }
    /// The accepted candidate identity.
    #[must_use]
    pub fn candidate_id(&self) -> &str {
        &self.evidence.candidate_id
    }
    /// Currentness is reported separately from successful artifact replay.
    #[must_use]
    pub const fn currentness(&self) -> ArrivalCurrentness {
        self.evidence.currentness
    }
    /// The producer-checked data snapshot.
    #[must_use]
    pub fn snapshot(&self) -> &str {
        &self.evidence.snapshot
    }
}

impl From<super::adaptive_choice_arrival::AdaptiveChoiceReplayError> for CheckedArrivalError {
    fn from(error: super::adaptive_choice_arrival::AdaptiveChoiceReplayError) -> Self {
        use super::adaptive_choice_arrival::AdaptiveChoiceReplayError as Replay;
        match error {
            Replay::Refused { detail, message } => Self::Refused { detail, message },
            Replay::Resource => Self::Resource,
            Replay::Cancelled => Self::Cancelled,
        }
    }
}

impl From<super::adaptive_arrival_adapter::AdaptiveReplayError> for CheckedArrivalError {
    fn from(error: super::adaptive_arrival_adapter::AdaptiveReplayError) -> Self {
        use super::adaptive_arrival_adapter::AdaptiveReplayError as Replay;
        match error {
            Replay::Artifact(error) => artifact_error(error),
            Replay::Refused { detail, message } => Self::Refused { detail, message },
            Replay::Resource => Self::Resource,
            Replay::Cancelled => Self::Cancelled,
        }
    }
}

fn artifact_error(e: impl std::fmt::Display) -> CheckedArrivalError {
    CheckedArrivalError::Artifact(e.to_string())
}
fn bad(message: &str) -> CheckedArrivalError {
    CheckedArrivalError::Decision(message.into())
}

fn checked_proposal(
    repair_bytes: &[u8],
    ranking_bytes: &[u8],
    candidate_id: &str,
    expected_proposal: &str,
    ctx: &ExecutionContext,
) -> Result<(RepairReportArtifact, ProposalReceipt), CheckedArrivalError> {
    let repair =
        RepairReportArtifact::from_bytes_within(repair_bytes, ctx).map_err(artifact_error)?;
    let ranking =
        DesignRankingArtifactWire::from_bytes_within(ranking_bytes, ctx).map_err(artifact_error)?;
    let bundle = ProposalBundle::build(&repair, &ranking).map_err(artifact_error)?;
    if bundle.identity != expected_proposal {
        return Err(bad("the repair and ranking do not reproduce the retained proposal"));
    }
    repair.consume(RepairConsumeLimits::default(), ctx).map_err(artifact_error)?;
    consume_wire(&ranking, &ConsumeExpectation::default()).map_err(artifact_error)?;
    let proposal = bundle
        .proposal(candidate_id)
        .cloned()
        .ok_or_else(|| bad("candidate missing from retained proposal"))?;
    if proposal.hypothetical.classification != "verified_sufficient"
        || !proposal.hypothetical.derivation_verified
    {
        return Err(bad("candidate has no verified sufficient prospective derivation"));
    }
    Ok((repair, proposal))
}

#[allow(
    clippy::too_many_lines,
    reason = "One sequential authentication of the retained proposal, source and replay that shares many locals."
)]
fn checked_longitudinal_arrival(
    request: LongitudinalArrivalRequest,
    expected_proposal: &str,
    ctx: &ExecutionContext,
) -> Result<CheckedArrivalEvidence, CheckedArrivalError> {
    if ctx.cancellation.is_cancelled() {
        return Err(CheckedArrivalError::Cancelled);
    }
    let limits = super::proposal_arrival::ArrivalLimits::default();
    if request.repair_artifact.len() > limits.max_source_artifact_bytes
        || request.ranking_artifact.len() > limits.max_source_artifact_bytes
        || request.artifact.len() > limits.max_bytes
    {
        return Err(CheckedArrivalError::Resource);
    }
    let bytes = request
        .repair_artifact
        .len()
        .saturating_add(request.ranking_artifact.len())
        .saturating_add(request.artifact.len());
    let quote = (bytes as u64).saturating_mul(8).saturating_add(64 * 1024);
    let lease = Arc::new(ctx.acquire_admission(0, quote).map_err(|_| {
        if ctx.cancellation.is_cancelled() {
            CheckedArrivalError::Cancelled
        } else {
            CheckedArrivalError::Resource
        }
    })?);
    let (repair, proposal) = checked_proposal(
        &request.repair_artifact,
        &request.ranking_artifact,
        &request.candidate_id,
        expected_proposal,
        ctx,
    )?;
    let ranking = DesignRankingArtifactWire::from_bytes_within(&request.ranking_artifact, ctx)
        .map_err(artifact_error)?;
    if ranking.decision.aligned_prior.is_none() {
        return Err(bad(
            "longitudinal joint arrival requires the original aligned joint ranking prior",
        ));
    }
    let requirement = proposal
        .arrival_requirement
        .as_ref()
        .ok_or_else(|| bad("proposal has no declared arrival requirement"))?;
    let candidate = repair
        .premises
        .candidates
        .iter()
        .find(|c| c.semantic_id == request.candidate_id)
        .ok_or_else(|| bad("candidate missing from repair"))?;
    let schema = repair
        .premises
        .variable_schema
        .as_ref()
        .ok_or_else(|| bad("repair has no bound schema"))?;
    let quantities = requirement.coordinates().map_err(artifact_error)?;
    let evidence_matches = candidate.expected_evidence.iter().any(|evidence| {
        evidence.population == candidate.population
            && evidence.interventions.is_empty()
            && evidence.levels.is_empty()
            && evidence.conditioned_on.is_empty()
            && evidence.separate_marginals.is_none()
            && std::iter::once(request.plan.treatment_variable.as_str())
                .chain(request.plan.history_variables.iter().map(String::as_str))
                .chain(quantities.iter().map(|q| q.variable_id.as_str()))
                .all(|variable| {
                    evidence.measured.iter().any(|id| {
                        schema.names.get(*id as usize).is_some_and(|name| name == variable)
                    })
                })
    });
    if candidate.kind != "observation"
        || candidate.population != request.plan.design.sampling_population
        || !candidate.interventions.is_empty()
        || !candidate.joint_measurement
        || !evidence_matches
        || !candidate.measured.iter().any(|id| {
            schema
                .names
                .get(*id as usize)
                .is_some_and(|name| name == &request.plan.treatment_variable)
        })
        || request.plan.history_variables.iter().any(|variable| {
            !candidate
                .measured
                .iter()
                .any(|id| schema.names.get(*id as usize).is_some_and(|name| name == variable))
        })
        || quantities.iter().any(|q| {
            !candidate
                .measured
                .iter()
                .any(|id| schema.names.get(*id as usize).is_some_and(|name| name == &q.variable_id))
        })
    {
        return Err(bad("longitudinal outcome or population differs from the planned candidate"));
    }
    let retained = RetainedArtifactIdentity::from_hex(&request.retained_artifact_identity)
        .map_err(artifact_error)?;
    let law = super::longitudinal_arrival_adapter::replay_longitudinal_arrival(
        &request.artifact,
        &retained,
        &request.plan,
        requirement,
        proposal.cost.sample_size,
        ctx,
    )
    .map_err(artifact_error)?;
    Ok(CheckedArrivalEvidence {
        proposal_identity: expected_proposal.into(),
        candidate_id: request.candidate_id.clone(),
        snapshot: law.metadata().identity.snapshot_id.clone(),
        original_decision_identity: proposal.decision.contract_identity,
        causal_contract_identity: proposal.base_failure.contract,
        currentness: ArrivalCurrentness::NotChecked,
        lease,
        producer: CheckedProducer::Longitudinal { request, law },
    })
}

#[allow(
    clippy::too_many_lines,
    reason = "One sequential authentication of the retained proposal, source and replay that shares many locals."
)]
fn checked_adaptive_arrival(
    request: AdaptiveArrivalRequest,
    expected_proposal: &str,
    ctx: &ExecutionContext,
) -> Result<CheckedArrivalEvidence, CheckedArrivalError> {
    if ctx.cancellation.is_cancelled() {
        return Err(CheckedArrivalError::Cancelled);
    }
    let limits = super::proposal_arrival::ArrivalLimits::default();
    if request.repair_artifact.len() > limits.max_source_artifact_bytes
        || request.ranking_artifact.len() > limits.max_source_artifact_bytes
        || request.artifact.len() > limits.max_bytes
    {
        return Err(CheckedArrivalError::Resource);
    }
    let inputs =
        request.repair_artifact.len() + request.ranking_artifact.len() + request.artifact.len();
    let quote = (inputs as u64).saturating_mul(8).saturating_add(64 * 1024);
    let lease = Arc::new(ctx.acquire_admission(0, quote).map_err(|_| {
        if ctx.cancellation.is_cancelled() {
            CheckedArrivalError::Cancelled
        } else {
            CheckedArrivalError::Resource
        }
    })?);
    let (repair, proposal) = checked_proposal(
        &request.repair_artifact,
        &request.ranking_artifact,
        &request.candidate_id,
        expected_proposal,
        ctx,
    )?;
    let requirement = proposal
        .arrival_requirement
        .as_ref()
        .ok_or_else(|| bad("proposal has no declared arrival requirement"))?;
    let premises = repair
        .premises
        .identification
        .as_ref()
        .filter(|_| repair.premises.family == "hedge")
        .ok_or_else(|| bad("adaptive trial needs a direct intervention repair"))?;
    let candidate = repair
        .premises
        .candidates
        .iter()
        .find(|candidate| candidate.semantic_id == request.candidate_id)
        .ok_or_else(|| bad("candidate missing from repair"))?;
    if candidate.kind != "experiment"
        || candidate.population != premises.population
        || candidate.interventions != [premises.treatment]
        || !candidate.measured.contains(&premises.outcome)
        || candidate.cluster.is_some()
        || candidate
            .feasibility_notes
            .iter()
            .any(|note| note.starts_with("antecedent.experiment_assignment.v1:"))
    {
        return Err(bad(
            "candidate does not directly assign the adaptive trial treatment and measure the outcome",
        ));
    }
    let names = &repair
        .premises
        .variable_schema
        .as_ref()
        .ok_or_else(|| bad("repair has no bound schema"))?
        .names;
    let treatment = names
        .get(premises.treatment as usize)
        .ok_or_else(|| bad("missing treatment coordinate"))?;
    let outcome =
        names.get(premises.outcome as usize).ok_or_else(|| bad("missing outcome coordinate"))?;
    let quantity =
        ScientificQuantity::try_from(request.plan.quantity.clone()).map_err(artifact_error)?;
    if quantity.variable_id != *outcome
        || quantity.population_id != premises.population
        || quantity.regime_id != format!("contrast:do({treatment}=1)-do({treatment}=0)")
        || quantity.units != "probability"
    {
        return Err(bad(
            "adaptive source quantity differs from the original trial outcome contrast",
        ));
    }
    let active = request
        .plan
        .active_quantity
        .clone()
        .map(ScientificQuantity::try_from)
        .transpose()
        .map_err(artifact_error)?;
    let control = request
        .plan
        .control_quantity
        .clone()
        .map(ScientificQuantity::try_from)
        .transpose()
        .map_err(artifact_error)?;
    if let (Some(active), Some(control)) = (&active, &control)
        && (active.regime_id != format!("do({treatment}=1)")
            || control.regime_id != format!("do({treatment}=0)"))
    {
        return Err(bad("adaptive arm quantities differ from the original trial interventions"));
    }
    let retained = RetainedArtifactIdentity::from_hex(&request.retained_artifact_identity)
        .map_err(artifact_error)?;
    let replayed = super::adaptive_arrival_adapter::replay_adaptive_arrival(
        &request.artifact,
        &request.monitoring_identity,
        &request.source_identity,
        &retained,
        &request.plan.plan(&quantity, active.as_ref(), control.as_ref()),
        requirement,
        proposal.cost.sample_size,
        ctx,
    )
    .map_err(CheckedArrivalError::from)?;
    if ctx.cancellation.is_cancelled() {
        return Err(CheckedArrivalError::Cancelled);
    }
    let provider_id = CanonicalWriter::new("antecedent.checked_arrival.adaptive_mean.v1")
        .text(&request.monitoring_identity)
        .text(&request.source_identity)
        .text(&request.retained_artifact_identity)
        .word(u64::from(replayed.enrolled))
        .finish_hex();
    let (law, law_lease) = if let Some(posterior) = replayed.posterior {
        use antecedent_io::distribution_artifact::{
            DistributionArtifact, DistributionCalibration, DistributionIdentity,
            DistributionMetadata, DistributionProvenance, DistributionTrust,
        };
        use antecedent_io::quantity_wire::DistributionMeaningWire;
        let identity = DistributionIdentity::new(
            DistributionMeaningWire::CausalFunctionalPosterior,
            &replayed.quantities,
            DrawAlignment::Joint,
            DistributionProvenance {
                source_id: request.source_identity.clone(),
                provider_id: provider_id.clone(),
                rng_id: posterior.integration.into(),
                snapshot_id: replayed.snapshot.clone(),
                causal_contract_id: proposal.base_failure.contract.clone(),
            },
        )
        .map_err(artifact_error)?;
        (
            Some(
                DistributionArtifact::new(
                    DistributionMetadata {
                        version: 1,
                        identity,
                        axes: ["draw".into(), "quantity".into()],
                        shape: [
                            posterior.draws.len() / replayed.quantities.len(),
                            replayed.quantities.len(),
                        ],
                        weights: posterior.weights,
                        supported: Some(vec![true; replayed.quantities.len()]),
                        calibration: DistributionCalibration::NotMeasured,
                        trust: DistributionTrust::NativeSupported,
                        legacy_posterior: None,
                        legacy_bindings: None,
                    },
                    posterior.draws,
                )
                .map_err(artifact_error)?,
            ),
            posterior.lease,
        )
    } else {
        (None, None)
    };
    let mean = MeanSource {
        coordinates: vec![quantity],
        means: vec![replayed.mean],
        estimate: MeanEstimate::Posterior,
        provider_id,
        snapshot_id: replayed.snapshot.clone(),
        causal_contract_id: proposal.base_failure.contract.clone(),
        rng_id: "none:adaptive_posterior_mean_replay".into(),
    };
    Ok(CheckedArrivalEvidence {
        proposal_identity: expected_proposal.into(),
        candidate_id: request.candidate_id.clone(),
        snapshot: replayed.snapshot,
        original_decision_identity: proposal.decision.contract_identity,
        causal_contract_identity: proposal.base_failure.contract,
        currentness: ArrivalCurrentness::NotChecked,
        lease,
        producer: CheckedProducer::Adaptive { request, mean, law, _law_lease: law_lease },
    })
}

fn checked_adaptive_choice_arrival(
    request: AdaptiveChoiceArrivalRequest,
    expected_proposal: &str,
    ctx: &ExecutionContext,
) -> Result<CheckedArrivalEvidence, CheckedArrivalError> {
    if ctx.cancellation.is_cancelled() {
        return Err(CheckedArrivalError::Cancelled);
    }
    // The delivered log is reserved when it is parsed; only the two source artifacts are
    // charged here.
    let inputs = request.repair_artifact.len() + request.ranking_artifact.len();
    let quote = (inputs as u64).saturating_mul(8).saturating_add(64 * 1024);
    let lease = Arc::new(ctx.acquire_admission(0, quote).map_err(|_| {
        if ctx.cancellation.is_cancelled() {
            CheckedArrivalError::Cancelled
        } else {
            CheckedArrivalError::Resource
        }
    })?);
    let (repair, proposal) = checked_proposal(
        &request.repair_artifact,
        &request.ranking_artifact,
        &request.candidate_id,
        expected_proposal,
        ctx,
    )?;
    let requirement = proposal
        .arrival_requirement
        .as_ref()
        .ok_or_else(|| bad("proposal has no declared arrival requirement"))?;
    let candidate = repair
        .premises
        .candidates
        .iter()
        .find(|candidate| candidate.semantic_id == request.candidate_id)
        .ok_or_else(|| bad("candidate missing from repair"))?;
    if candidate.population != request.plan.population {
        return Err(bad("choice experiment population differs from the planned candidate"));
    }
    let retained = RetainedArtifactIdentity::from_hex(&request.retained_artifact_identity)
        .map_err(artifact_error)?;
    let replayed = super::adaptive_choice_arrival::replay_adaptive_choice_arrival(
        &request.artifact,
        &retained,
        &request.plan,
        requirement,
        proposal.cost.sample_size,
        &proposal.base_failure.contract,
        ctx,
    )
    .map_err(CheckedArrivalError::from)?;
    if ctx.cancellation.is_cancelled() {
        return Err(CheckedArrivalError::Cancelled);
    }
    let provider_id = CanonicalWriter::new("antecedent.checked_arrival.adaptive_choice_mean.v1")
        .text(&request.plan.identity()?)
        .text(&request.retained_artifact_identity)
        .word(u64::from(replayed.participants))
        .finish_hex();
    let mean = MeanSource {
        coordinates: replayed.quantities,
        means: replayed.means,
        estimate: MeanEstimate::Posterior,
        provider_id,
        snapshot_id: replayed.snapshot.clone(),
        causal_contract_id: proposal.base_failure.contract.clone(),
        rng_id: "none:adaptive_choice_posterior_mean_replay".into(),
    };
    Ok(CheckedArrivalEvidence {
        proposal_identity: expected_proposal.into(),
        candidate_id: request.candidate_id.clone(),
        snapshot: replayed.snapshot,
        original_decision_identity: proposal.decision.contract_identity,
        causal_contract_identity: proposal.base_failure.contract,
        currentness: ArrivalCurrentness::NotChecked,
        lease,
        producer: CheckedProducer::AdaptiveChoice {
            request,
            mean,
            law: replayed.law,
            observation_ids: replayed.observation_ids,
            _law_lease: replayed.lease,
        },
    })
}

/// Replay two actual fixed-trial arms, retaining both artifacts and their identities.
/// The result is a mean-only carrier; it does not invent an outcome or posterior law.
///
/// # Errors
/// A changed identity, mismatched source, unbound legacy schema, or mismatched
/// scientific coordinate is refused. The expected IDs must be retained independently.
#[allow(
    clippy::too_many_lines,
    reason = "One sequential authentication of two retained arm artifacts against the original trial that shares many locals."
)]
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
    let repair = RepairReportArtifact::from_bytes_within(&left.repair_artifact, ctx)
        .map_err(artifact_error)?;
    let ranking = DesignRankingArtifactWire::from_bytes_within(&left.ranking_artifact, ctx)
        .map_err(artifact_error)?;
    let bundle = ProposalBundle::build(&repair, &ranking).map_err(artifact_error)?;
    if bundle.proposal(&active.result.candidate_id).is_some_and(|p| p.arrival_requirement.is_some())
    {
        return Err(bad("the candidate requires its declared arrival protocol"));
    }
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
    #[allow(
        clippy::float_cmp,
        reason = "The assignment level is a declared exact 0 or 1 intervention value, not a computed float."
    )]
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
        lease,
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
        let source = match &self.producer {
            CheckedProducer::FixedTrialContrast {
                state,
                active,
                control,
                expected_active,
                expected_control,
                ..
            } => {
                // This producer cannot satisfy a demand for a distribution.
                // Refuse before calculating the fixed-trial contrast.
                contract
                    .source_requirement()
                    .map_err(artifact_error)?
                    .ok_or_else(|| bad("decision has no source requirement"))?
                    .check(&[SourceRepresentation::Mean])
                    .map_err(artifact_error)?;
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
            CheckedProducer::Adaptive { mean, law, .. }
            | CheckedProducer::AdaptiveChoice { mean, law, .. } => match law {
                Some(law) => ContractSource::Law(law.clone()),
                None => ContractSource::Means(mean.clone()),
            },
            CheckedProducer::Longitudinal { law, .. } => ContractSource::Law(law.clone()),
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    adaptive: Option<AdaptiveArrivalRequest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    longitudinal: Option<LongitudinalArrivalRequest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    adaptive_choice: Option<AdaptiveChoiceArrivalRequest>,
    program_identity: String,
    result_identity: String,
    currentness: String,
    digest: String,
    #[serde(skip)]
    lease: Option<Arc<AdmissionLease>>,
    #[serde(skip)]
    evidence_ids: Option<[String; 2]>,
    #[serde(skip)]
    observation_ids: Option<Vec<String>>,
}

type ReplayedDecision = (
    CheckedArrivalDecisionReceipt,
    antecedent_design::decision_eval::DecisionResult,
    ContractSource,
);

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
        let evidence = checked_fixed_trial_arrival_expecting(
            active,
            control,
            expected_active,
            expected_control,
            expected_proposal,
            ctx,
        )?;
        Self::finish(evidence, contract, ctx)
    }

    /// Check a retained adaptive producer against a planned candidate and execute the original decision.
    ///
    /// # Errors
    /// Changed proposal, scientific mapping, source, study procedure, or decision.
    pub fn produce_adaptive_expecting(
        request: AdaptiveArrivalRequest,
        expected_proposal: &str,
        contract: DecisionContract,
        ctx: &ExecutionContext,
    ) -> Result<ReplayedDecision, CheckedArrivalError> {
        let evidence = checked_adaptive_arrival(request, expected_proposal, ctx)?;
        Self::finish(evidence, contract, ctx)
    }

    /// Authenticate an adaptive choice experiment's task and response log against its declared
    /// plan and the retained proposal, then execute the original decision.
    ///
    /// # Errors
    /// Changed proposal, plan, log identity, a log that does not follow the declared design,
    /// selection rule or stopping rule, or a decision that cannot read the carrier.
    pub fn produce_adaptive_choice_expecting(
        request: AdaptiveChoiceArrivalRequest,
        expected_proposal: &str,
        contract: DecisionContract,
        ctx: &ExecutionContext,
    ) -> Result<ReplayedDecision, CheckedArrivalError> {
        let evidence = checked_adaptive_choice_arrival(request, expected_proposal, ctx)?;
        Self::finish(evidence, contract, ctx)
    }

    /// Replay and bind a compiled longitudinal joint-posterior producer.
    ///
    /// # Errors
    /// Changed proposal, plan or log identity, or a decision that cannot read the carrier.
    pub fn produce_longitudinal_expecting(
        request: LongitudinalArrivalRequest,
        expected_proposal: &str,
        contract: DecisionContract,
        ctx: &ExecutionContext,
    ) -> Result<ReplayedDecision, CheckedArrivalError> {
        Self::finish(checked_longitudinal_arrival(request, expected_proposal, ctx)?, contract, ctx)
    }

    fn finish(
        evidence: CheckedArrivalEvidence,
        contract: DecisionContract,
        ctx: &ExecutionContext,
    ) -> Result<ReplayedDecision, CheckedArrivalError> {
        use crate::analysis::program_handle::CompiledProgramHandle;
        use antecedent_design::decision_artifact::{
            DecisionContractArtifact, decision_result_fingerprint,
        };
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
        let mut receipt = Self {
            version: 1,
            proposal_identity: compiled.evidence.proposal_identity.clone(),
            contract_identity,
            contract: contract_bytes,
            active: vec![],
            control: vec![],
            expected_active: String::new(),
            expected_control: String::new(),
            adaptive: None,
            longitudinal: None,
            adaptive_choice: None,
            program_identity,
            result_identity,
            currentness: "not_checked".into(),
            digest: String::new(),
            lease: Some(Arc::clone(&compiled.evidence.lease)),
            evidence_ids: None,
            observation_ids: None,
        };
        match compiled.evidence.producer {
            CheckedProducer::FixedTrialContrast {
                active,
                control,
                active_bytes,
                control_bytes,
                expected_active,
                expected_control,
                ..
            } => {
                receipt.active = active_bytes;
                receipt.control = control_bytes;
                receipt.expected_active = expected_active.to_hex();
                receipt.expected_control = expected_control.to_hex();
                receipt.evidence_ids = Some([active.identity, control.identity]);
            }
            CheckedProducer::Adaptive { request, .. } => {
                receipt.evidence_ids =
                    Some([request.monitoring_identity.clone(), request.source_identity.clone()]);
                receipt.adaptive = Some(request);
            }
            CheckedProducer::AdaptiveChoice { request, observation_ids, .. } => {
                receipt.evidence_ids =
                    Some([request.plan.identity()?, request.retained_artifact_identity.clone()]);
                receipt.observation_ids = Some(observation_ids);
                receipt.adaptive_choice = Some(request);
            }
            CheckedProducer::Longitudinal { request, .. } => {
                receipt.evidence_ids = Some([
                    request.plan.identity().map_err(artifact_error)?,
                    request.retained_artifact_identity.clone(),
                ]);
                receipt.longitudinal = Some(request);
            }
        }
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
        let ids = self.evidence_ids.clone().ok_or_else(|| bad("receipt has not been replayed"))?;
        let contract = antecedent_design::decision_artifact::DecisionContractArtifact::from_bytes(
            &self.contract,
            &self.contract_identity,
        )
        .map_err(artifact_error)?
        .contract()
        .clone();
        Ok((contract, ids))
    }

    /// [`Self::replayed_inputs`] admitting the stored contract under the sizes `ctx`'s memory
    /// limit allows instead of the untrusted-input default.
    ///
    /// # Errors
    /// As [`Self::replayed_inputs`].
    pub fn replayed_inputs_within(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<(DecisionContract, [String; 2]), CheckedArrivalError> {
        let ids = self.evidence_ids.clone().ok_or_else(|| bad("receipt has not been replayed"))?;
        let contract =
            antecedent_design::decision_artifact::DecisionContractArtifact::from_bytes_within(
                &self.contract,
                &self.contract_identity,
                ctx,
            )
            .map_err(artifact_error)?
            .contract()
            .clone();
        Ok((contract, ids))
    }

    /// Ledger observation identities of the replayed response rows of an adaptive choice
    /// experiment, in log order; `None` for every other producer or an unreplayed receipt.
    #[doc(hidden)]
    #[must_use]
    pub fn observation_ids(&self) -> Option<&[String]> {
        self.observation_ids.as_deref()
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
        let contract = DecisionContractArtifact::from_bytes_within(
            &receipt.contract,
            &receipt.contract_identity,
            ctx,
        )
        .map_err(artifact_error)?
        .contract()
        .clone();
        // The decoded receipt stays live while the producer replays, so both
        // its decode reservation and the nested producer reservation are held.
        if [
            receipt.adaptive.is_some(),
            receipt.longitudinal.is_some(),
            receipt.adaptive_choice.is_some(),
        ]
        .into_iter()
        .filter(|named| *named)
        .count()
            > 1
        {
            return Err(bad("receipt names multiple producers"));
        }
        let (again, result, source) = if let Some(request) = &receipt.adaptive_choice {
            Self::produce_adaptive_choice_expecting(
                request.clone(),
                expected_proposal,
                contract,
                ctx,
            )?
        } else if let Some(request) = &receipt.longitudinal {
            Self::produce_longitudinal_expecting(request.clone(), expected_proposal, contract, ctx)?
        } else if let Some(request) = &receipt.adaptive {
            Self::produce_adaptive_expecting(request.clone(), expected_proposal, contract, ctx)?
        } else {
            let active_id = RetainedArtifactIdentity::from_hex(&receipt.expected_active)
                .map_err(artifact_error)?;
            let control_id = RetainedArtifactIdentity::from_hex(&receipt.expected_control)
                .map_err(artifact_error)?;
            Self::produce_fixed_trial_expecting(
                &receipt.active,
                &receipt.control,
                &active_id,
                &control_id,
                expected_proposal,
                contract,
                ctx,
            )?
        };
        if again.program_identity != receipt.program_identity
            || again.result_identity != receipt.result_identity
            || again.digest != receipt.digest
        {
            return Err(bad("checked arrival decision replay differs"));
        }
        receipt.lease.clone_from(&again.lease);
        receipt.evidence_ids.clone_from(&again.evidence_ids);
        receipt.observation_ids.clone_from(&again.observation_ids);
        drop(decode_lease);
        Ok((receipt, result, source))
    }
}
