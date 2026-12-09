//! Inference from adaptively collected data: prepare the retained analysis
//! contract, run one inferential paradigm, export and independently consume.
//!
//! An adaptive experiment's data are not a fixed sample. This module routes a
//! request through the layers that own each rule and adds no scientific rule
//! of its own:
//!
//! 1. **Prepare** ([`AdaptiveInferenceSession::prepare`]) validates the
//!    retained analysis contract (`antecedent_contract::adaptive_design`):
//!    the assignment-policy history, the realized assignment probabilities,
//!    the exposure history, outcome availability and delay, the interim
//!    analyses and the stopping rule. A missing element is a typed refusal,
//!    one detail per element, and nothing is defaulted. The final sample is
//!    never analysed as if the design had been fixed.
//! 2. **Analyse** ([`AdaptiveInferenceSession::analyse`]) authorizes one
//!    inferential paradigm for the contract's procedure cell and runs it: a
//!    Bayesian posterior, a decision-theoretic stopping decision, adaptively
//!    weighted scores, an anytime-valid confidence sequence or group-sequential
//!    boundaries. Every result is point-only; an interval is reported with
//!    its calibration status, which is `calibrated` only where whole-procedure
//!    coverage of the exact procedure is measured.
//! 3. **Export** ([`AdaptiveInferenceSession::export_contract`] and
//!    [`AdaptiveInferenceSession::export_result`]) writes the monitoring
//!    contract (`adaptive_monitoring_contract_v1`) or a result bound to it
//!    (`adaptive_inference_result_v1`).
//! 4. **Consume** ([`consume_adaptive_monitoring_contract_artifact`] and
//!    [`consume_adaptive_inference_result_artifact`]) replays the contract and
//!    recomputes the stored values, refusing any edit.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

pub use antecedent_contract::adaptive_design::{
    ADAPTIVE_ANALYZERS, AdaptiveAnalyzer, ProcedureComponent, ProcedureRefusal, procedure_refusal,
};
pub use antecedent_contract::adaptive_design::{
    AdaptiveDesignContract, AdaptiveDesignDeclaration, InferenceParadigm, InterimEvidence,
    ParticipantAggregateSource, ParticipantSourceRow, ProcedureCell, StoppingRuleDeclaration,
    procedure_status,
};
pub use antecedent_contract::adaptive_design::{
    AssignmentFamily, BoundarySidedness, CellStatus, DelayMechanism, InterimAnalysis,
    MonitoringStrategy, OutcomeAvailability, OutcomeStructure, PolicyEpoch, SpendingKind,
    StoppingRuleKind, StoppingSpec, procedure_cells, supported_routes,
};
use antecedent_core::ExecutionContext;
use antecedent_core::support_gate::NotSupported;

use crate::analysis::supplied_identity::{Canonical, Declaration};
use crate::analysis::supplied_terminal::enter_family;
use crate::planner::lowered::ProgramCell;
pub use antecedent_io::adaptive_inference_result_artifact::AdaptiveResultSpec as AdaptiveRequest;
use antecedent_io::adaptive_inference_result_artifact::{
    AdaptiveInferenceResultArtifact, AdaptiveResult, AdaptiveResultError, AdaptiveResultSpec,
    compute_adaptive_result,
};
use antecedent_io::adaptive_monitoring_contract_artifact::{
    AdaptiveMonitoringContractArtifact, ProcedureRecord,
};

use super::adaptive_participant_procedure::ParticipantProcedure;
use super::adaptive_procedure_declaration::{AdaptiveProcedure, ProcedureElements};

/// One refusal as plain data: registered reason code, namespaced
/// `adaptive_inference.*` detail, and what would support the request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AdaptiveInferenceRefusal {
    /// Registered runtime reason code.
    pub code: &'static str,
    /// Namespaced detail, `adaptive_inference.<slot>`.
    pub detail: String,
    /// What was refused and what would support it.
    pub message: String,
}

impl std::fmt::Display for AdaptiveInferenceRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}{}: {}: {}",
            antecedent_core::reason_code::PREFIX,
            self.code,
            self.detail,
            self.message
        )
    }
}

impl std::error::Error for AdaptiveInferenceRefusal {}

impl From<AdaptiveResultError> for AdaptiveInferenceRefusal {
    fn from(error: AdaptiveResultError) -> Self {
        Self { code: error.code, detail: error.detail, message: error.message }
    }
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "Result::map_err passes the owned refusal to this adapter."
)]
pub(super) fn result_support_refusal(error: NotSupported) -> AdaptiveInferenceRefusal {
    AdaptiveInferenceRefusal {
        code: error.code(),
        detail: error.detail.to_owned(),
        message: error.to_string(),
    }
}

fn from_external(refusal: &antecedent_contract::ExternalRefusal) -> AdaptiveInferenceRefusal {
    AdaptiveInferenceRefusal {
        code: refusal.code,
        detail: refusal.detail.clone(),
        message: refusal.remedy.unwrap_or("").to_owned(),
    }
}

/// A result bound to the contract and request it was computed from.
#[derive(Clone, Debug, PartialEq)]
pub struct AdaptiveInferenceOutcome {
    /// The request.
    pub request: AdaptiveResultSpec,
    /// The paradigm the result belongs to.
    pub paradigm: InferenceParadigm,
    /// The procedure the experiment ran under.
    pub procedure: ProcedureCell,
    /// The stopping rule the inference used.
    pub stopping_rule: Option<StoppingRuleDeclaration>,
    /// The computed values and their method.
    pub result: AdaptiveResult,
    /// Identity (hex) of the contract the result was computed under.
    pub contract_identity: String,
}

/// A prepared adaptive-experiment analysis.
#[derive(Clone, Debug)]
pub struct AdaptiveInferenceSession {
    contract: AdaptiveDesignContract,
}

impl AdaptiveInferenceSession {
    /// Validate the retained analysis contract.
    ///
    /// # Errors
    /// One refusal per missing element and per inconsistency.
    pub fn prepare(
        declaration: AdaptiveDesignDeclaration,
    ) -> Result<Self, Vec<AdaptiveInferenceRefusal>> {
        AdaptiveDesignContract::new(declaration)
            .map(|contract| Self { contract })
            .map_err(|error| error.refusals.iter().map(from_external).collect())
    }

    /// Bind an ordered, caller-attested participant aggregate source to this session.
    ///
    /// # Errors
    /// The source fails its bounds or does not match the retained contract's arms and outcomes.
    pub fn with_participant_source(
        self,
        source: antecedent_contract::adaptive_design::ParticipantAggregateSource,
    ) -> Result<Self, Vec<AdaptiveInferenceRefusal>> {
        self.contract
            .with_participant_source(source)
            .map(|contract| Self { contract })
            .map_err(|error| error.refusals.iter().map(from_external).collect())
    }

    /// The validated contract.
    #[must_use]
    pub const fn contract(&self) -> &AdaptiveDesignContract {
        &self.contract
    }

    /// Identity (hex) of the contract.
    #[must_use]
    pub fn contract_identity(&self) -> String {
        self.contract.identity().to_hex()
    }

    /// What the procedure matrix does with this experiment's cell.
    #[must_use]
    pub fn cell_status(&self) -> CellStatus {
        procedure_status(&self.contract.cell())
    }

    /// The observations behind each interim analysis, counted once.
    ///
    /// # Errors
    /// A ledger bound exceeded.
    pub fn interim_evidence(&self) -> Result<InterimEvidence, AdaptiveInferenceRefusal> {
        self.contract.interim_evidence().map_err(|r| from_external(&r))
    }

    /// The declared whole procedure of this experiment: the contract's
    /// schedule, delay and stopping parameters plus the elements the contract
    /// does not keep (the assignment rule, loss retention, the exposure-failure
    /// model, final selection and posterior priors). The uncertainty of the
    /// procedure is derived from it by [`AdaptiveProcedure::report`].
    ///
    /// # Errors
    /// One refusal per missing element and per disagreement between the
    /// declared elements and the retained contract.
    pub fn procedure(
        &self,
        elements: &ProcedureElements,
        ctx: &ExecutionContext,
    ) -> Result<AdaptiveProcedure, Vec<AdaptiveInferenceRefusal>> {
        AdaptiveProcedure::from_contract(&self.contract, elements, ctx)
    }

    /// Analyse the data as if the design had been fixed in advance.
    ///
    /// # Errors
    /// Always for data from an adaptive design: the fixed-sample paradigm is
    /// refused with `adaptive_design_ignored`. Only a design that was fixed in
    /// advance (fixed randomization, one final analysis, no stopping rule) is
    /// authorized, and its fixed-sample analysis is the existing randomized
    /// route, not computed here.
    pub fn fixed_sample(&self) -> Result<(), AdaptiveInferenceRefusal> {
        self.contract
            .admit_paradigm(InferenceParadigm::FrequentistFixedSample)
            .map(|_| ())
            .map_err(|r| from_external(&r))
    }

    /// Run the inferential paradigm a request names.
    ///
    /// This is a specialized checked path outside the central compiler: the session validates
    /// the procedure contract (paradigm support, exposure authorization, probability floors,
    /// outcome range) before it executes, and does not lower the procedure as a program.
    ///
    /// # Errors
    /// A paradigm the cell is not supported for, an exposure or delay that
    /// fails the authorization, a probability floor failure, an outcome
    /// outside the route's range, or cancellation.
    pub fn analyse(
        &self,
        request: &AdaptiveResultSpec,
        ctx: &ExecutionContext,
    ) -> Result<AdaptiveInferenceOutcome, AdaptiveInferenceRefusal> {
        self.publish_result(request, ctx, |ctx| {
            let result = compute_adaptive_result(&self.contract, request, ctx)?;
            Ok(AdaptiveInferenceOutcome {
                request: request.clone(),
                paradigm: request.paradigm(),
                procedure: self.contract.cell(),
                stopping_rule: self.contract.declaration().stopping_rule,
                result,
                contract_identity: self.contract_identity(),
            })
        })
    }

    /// Admit and report the exact result requested by a live producer.
    #[allow(
        clippy::too_many_lines,
        reason = "The result publication owns one scope audit and its reported coordinates."
    )]
    fn publish_result<T>(
        &self,
        request: &AdaptiveResultSpec,
        ctx: &ExecutionContext,
        run: impl FnOnce(&ExecutionContext) -> Result<T, AdaptiveInferenceRefusal>,
    ) -> Result<T, AdaptiveInferenceRefusal> {
        self.contract.admit_paradigm(request.paradigm()).map_err(|r| from_external(&r))?;
        match request {
            AdaptiveResultSpec::BayesianPosterior { .. } => {
                let (scoped, publication) = enter_family(
                    ctx,
                    ProgramCell::AdaptiveLiveBayesianPosterior,
                    "adaptive_inference::publish_result",
                    live_result_question(request, &self.contract.identity()),
                )
                .map_err(result_support_refusal)?;
                publication.finish(run(&scoped))
            }
            AdaptiveResultSpec::PosteriorStopping { .. } => {
                let (scoped, publication) = enter_family(
                    ctx,
                    ProgramCell::AdaptiveLiveStopping,
                    "adaptive_inference::publish_result",
                    live_result_question(request, &self.contract.identity()),
                )
                .map_err(result_support_refusal)?;
                publication.finish(run(&scoped))
            }
            AdaptiveResultSpec::AdaptiveWeighting { .. }
                if antecedent_contract::adaptive_design::REPEATED_MEASURES_WEIGHTING
                    .handles(&self.contract.cell()) =>
            {
                let (scoped, publication) = enter_family(
                    ctx,
                    ProgramCell::AdaptiveLiveRepeatedMeasuresWeighting,
                    "adaptive_inference::publish_result",
                    live_result_question(request, &self.contract.identity()),
                )
                .map_err(result_support_refusal)?;
                publication.finish(run(&scoped))
            }
            AdaptiveResultSpec::AdaptiveWeighting { .. } => {
                let (scoped, publication) = enter_family(
                    ctx,
                    ProgramCell::AdaptiveLiveWeighting,
                    "adaptive_inference::publish_result",
                    live_result_question(request, &self.contract.identity()),
                )
                .map_err(result_support_refusal)?;
                publication.finish(run(&scoped))
            }
            AdaptiveResultSpec::ConfidenceSequence { .. } => {
                let (scoped, publication) = enter_family(
                    ctx,
                    ProgramCell::AdaptiveLiveConfidenceSequence,
                    "adaptive_inference::publish_result",
                    live_result_question(request, &self.contract.identity()),
                )
                .map_err(result_support_refusal)?;
                let result = run(&scoped)?;
                publication.returned_interval("confidence_sequence");
                Ok(result)
            }
            AdaptiveResultSpec::GroupSequential { .. } => {
                let (scoped, publication) = enter_family(
                    ctx,
                    ProgramCell::AdaptiveLiveGroupSequential,
                    "adaptive_inference::publish_result",
                    live_result_question(request, &self.contract.identity()),
                )
                .map_err(result_support_refusal)?;
                publication.finish(run(&scoped))
            }
            // A result with no registered publication owner is refused by the support gate. A
            // development build records the refusal and passes it, leaving no result to return.
            _ => Err(antecedent_core::support_gate::require_supported(
                ctx,
                antecedent_core::reason_details::adaptive_inference::RESULT_EVIDENCE_OWED,
                &["publication_owner"],
            )
            .err()
            .map_or_else(
                || AdaptiveInferenceRefusal {
                    code: antecedent_core::reason_code!("invalid_argument"),
                    detail:
                        antecedent_core::reason_details::adaptive_inference::RESULT_EVIDENCE_OWED
                            .to_owned(),
                    message: "the live result has no registered publication owner".to_owned(),
                },
                result_support_refusal,
            )),
        }
    }

    /// Request an interval, credible interval or coverage statement for the
    /// whole procedure without naming a result.
    ///
    /// # Errors
    /// Always `quantity_semantics_mismatch`: a coverage statement belongs to one
    /// procedure cell and one named result, so an interval of the whole procedure
    /// names no scientific quantity and is refused. Ask for a result's interval with
    /// [`Self::measured_interval`]; a guarantee for components never supports
    /// their pairing.
    pub fn interval(&self) -> Result<(), AdaptiveInferenceRefusal> {
        Err(AdaptiveInferenceRefusal {
            code: antecedent_core::reason_code!("quantity_semantics_mismatch"),
            detail: antecedent_core::reason_details::adaptive_inference::INTERVAL_NAMES_NO_QUANTITY
                .to_owned(),
            message: format!(
                "an interval, credible interval or coverage statement of the procedure {} as an unqualified request names no scientific quantity: an interval belongs to one named result; request the interval of a result with measured_interval, which reports it with its calibration status; the point values and uncalibrated diagnostics are the result",
                self.contract.cell().identifier()
            ),
        })
    }

    /// The interval of one result of a measured procedure cell, bound to
    /// currently attesting whole-procedure coverage.
    ///
    /// The result is sealed and replayed first, so the interval is built from
    /// the retained history exactly as a fresh consumer would. Cells: Thompson
    /// sampling with a posterior-probability stopping rule and a uniform
    /// prior (credible interval of the second arm), epsilon-greedy repeated
    /// measures with a final analysis (weighted contrast), epsilon-greedy
    /// confidence sequences (arm mean or contrast, valid at every look) and
    /// fixed randomization with group-sequential monitoring (repeated
    /// confidence interval).
    ///
    /// # Errors
    /// A result the contract cannot produce or an interval of a kind the replayed
    /// result does not carry (`route_not_supported`). A procedure, prior,
    /// threshold, exploration mass, outcome structure or look schedule outside the
    /// measured cells still reports its interval, with its calibration annotated
    /// `outside_measured_scope` or `not_measured`.
    ///
    /// This entry forwards to the compiled `AdaptiveResultInterval` program:
    /// [`Study::compile_adaptive_interval`](crate::analysis::execute::Study::compile_adaptive_interval)
    /// then `execute(ctx)`, whose run carries this measured inference unchanged.
    #[deprecated(
        since = "3.1.0",
        note = "use Study::compile_adaptive_interval(&session, request, artifact_id)?.execute(ctx), which seals, replays and measures the same result and returns this measured inference in MeasuredIntervalRun::measured"
    )]
    pub fn measured_interval(
        &self,
        request: &AdaptiveResultSpec,
        artifact_id: &str,
        ctx: &ExecutionContext,
    ) -> Result<antecedent_io::measured_inference::MeasuredInference, AdaptiveInferenceRefusal>
    {
        let compiled = crate::analysis::execute::Study::compile_adaptive_interval(
            self,
            request.clone(),
            artifact_id,
        )
        .map_err(|error| artifact_refusal(&error.to_string(), None))?;
        compiled.execute(ctx).map(|run| run.measured)
    }

    /// The interval of one result: the result sealed under `artifact_id`, replayed and bound
    /// by the native measured consumer for the compiled `AdaptiveResultInterval` family.
    pub(crate) fn measure_result_interval(
        &self,
        request: &AdaptiveResultSpec,
        artifact_id: &str,
        ctx: &ExecutionContext,
    ) -> Result<antecedent_io::measured_inference::MeasuredInference, AdaptiveInferenceRefusal>
    {
        AdaptiveInferenceResultArtifact::measure_live_interval(&self.contract, request, artifact_id, ctx).map_err(
            |error| match error {
                antecedent_io::IoError::Refused { code, message } => {
                    let (detail, text) = message.split_once(": ").map_or(
                        (antecedent_core::reason_details::adaptive_inference::INTERVAL_NAMES_NO_QUANTITY, message.as_str()),
                        |(d, t)| (d, t),
                    );
                    AdaptiveInferenceRefusal {
                        code,
                        detail: detail.to_owned(),
                        message: text.to_owned(),
                    }
                }
                other => AdaptiveInferenceRefusal {
                    code: antecedent_core::reason_code!("invalid_argument"),
                    detail: antecedent_core::reason_details::adaptive_inference::INPUT_INVALID.to_owned(),
                    message: other.to_string(),
                },
            },
        )
    }

    /// Export the monitoring contract for a paradigm.
    ///
    /// # Errors
    /// A paradigm the cell is not supported for, or a contract that does not seal.
    pub fn export_contract(
        &self,
        paradigm: InferenceParadigm,
        artifact_id: &str,
    ) -> Result<Vec<u8>, AdaptiveInferenceRefusal> {
        AdaptiveMonitoringContractArtifact::to_bytes(&self.contract, paradigm, artifact_id)
            .map_err(|error| artifact_refusal(&error.to_string(), error.refusal()))
    }

    /// Export the monitoring contract together with the declared
    /// participant-level procedure it was collected under: the arm priors
    /// with their historical sources, discounts and effective sample sizes,
    /// the allocation floor, the decisions, and the reading (prior update,
    /// posterior claim, decision and anytime-valid claim) at every performed
    /// look.
    ///
    /// # Errors
    /// A paradigm the cell is not supported for, a contract that does not seal,
    /// or a history the procedure does not replay (its retained allocation
    /// probabilities, decisions or outcome availability).
    pub fn export_contract_with_procedure(
        &self,
        paradigm: InferenceParadigm,
        procedure: &ParticipantProcedure,
        artifact_id: &str,
    ) -> Result<Vec<u8>, AdaptiveInferenceRefusal> {
        AdaptiveMonitoringContractArtifact::to_bytes_with_procedure(
            &self.contract,
            paradigm,
            procedure.spec(),
            artifact_id,
        )
        .map_err(|error| artifact_refusal(&error.to_string(), error.refusal()))
    }

    /// [`Self::export_contract_with_procedure`] when the whole artifact fits
    /// `export_budget` bytes.
    ///
    /// # Errors
    /// As [`Self::export_contract_with_procedure`], and
    /// `adaptive_inference.artifact_size_exceeded` (`route_not_supported`)
    /// when the artifact is over the budget; the refusal names the bytes
    /// needed and the budget, and the run and its procedure are untouched.
    pub fn export_contract_with_procedure_within(
        &self,
        paradigm: InferenceParadigm,
        procedure: &ParticipantProcedure,
        artifact_id: &str,
        export_budget: usize,
    ) -> Result<Vec<u8>, AdaptiveInferenceRefusal> {
        AdaptiveMonitoringContractArtifact::to_bytes_with_procedure_within(
            &self.contract,
            paradigm,
            procedure.spec(),
            artifact_id,
            export_budget,
        )
        .map_err(|error| artifact_refusal(&error.to_string(), error.refusal()))
    }

    /// Export a result bound to its monitoring contract.
    ///
    /// # Errors
    /// A refused request or a result that does not seal.
    pub fn export_result(
        &self,
        request: &AdaptiveResultSpec,
        artifact_id: &str,
        ctx: &ExecutionContext,
    ) -> Result<Vec<u8>, AdaptiveInferenceRefusal> {
        self.publish_result(request, ctx, |ctx| self.seal_live_result(request, artifact_id, ctx))
    }

    fn seal_live_result(
        &self,
        request: &AdaptiveResultSpec,
        artifact_id: &str,
        ctx: &ExecutionContext,
    ) -> Result<Vec<u8>, AdaptiveInferenceRefusal> {
        AdaptiveInferenceResultArtifact::to_bytes(&self.contract, request, artifact_id, ctx)
            .map_err(|error| artifact_refusal(&error.to_string(), error.refusal()))
    }
}

fn artifact_refusal(
    text: &str,
    refusal: Option<(&'static str, String, String)>,
) -> AdaptiveInferenceRefusal {
    match refusal {
        Some((code, detail, message)) => AdaptiveInferenceRefusal { code, detail, message },
        None => AdaptiveInferenceRefusal {
            code: antecedent_core::reason_code!("invalid_argument"),
            detail: antecedent_core::reason_details::adaptive_inference::INPUT_INVALID.to_owned(),
            message: text.to_owned(),
        },
    }
}

/// A consumed monitoring contract.
#[derive(Clone, Debug)]
pub struct ConsumedMonitoringContract {
    artifact: AdaptiveMonitoringContractArtifact,
}

impl ConsumedMonitoringContract {
    /// The procedure the inference used.
    #[must_use]
    pub const fn procedure(&self) -> ProcedureCell {
        self.artifact.procedure()
    }

    /// The paradigm the inference belongs to.
    #[must_use]
    pub const fn paradigm(&self) -> InferenceParadigm {
        self.artifact.paradigm()
    }

    /// The stopping rule the inference used.
    #[must_use]
    pub fn stopping_rule(&self) -> Option<StoppingRuleDeclaration> {
        self.artifact.stopping_rule()
    }

    /// The replayed contract.
    #[must_use]
    pub const fn contract(&self) -> &AdaptiveDesignContract {
        self.artifact.contract()
    }

    /// The replayed participant-level procedure and its readings, when the
    /// contract was sealed with one.
    #[must_use]
    pub const fn procedure_record(&self) -> Option<&ProcedureRecord> {
        self.artifact.procedure_record()
    }

    /// Identity (hex) of the artifact.
    #[must_use]
    pub fn identity(&self) -> &str {
        self.artifact.identity()
    }
}

/// Consume a monitoring contract artifact by replay.
///
/// `retained_identity` is an identity (hex) the consumer kept independently of
/// the bytes.
///
/// # Errors
/// Corruption, a missing or inconsistent contract element, a paradigm the
/// procedure cell is not supported for, a stored value that does not replay, or
/// an identity that does not match.
pub fn consume_adaptive_monitoring_contract_artifact(
    bytes: &[u8],
    retained_identity: Option<&str>,
) -> Result<ConsumedMonitoringContract, AdaptiveInferenceRefusal> {
    AdaptiveMonitoringContractArtifact::from_bytes(bytes, retained_identity)
        .map(|artifact| ConsumedMonitoringContract { artifact })
        .map_err(|error| artifact_refusal(&error.to_string(), error.refusal()))
}

/// Consume a participant-bound monitoring artifact against separately retained identities.
///
/// # Errors
/// As [`consume_adaptive_monitoring_contract_artifact`], or a source identity mismatch.
pub fn consume_bound_adaptive_monitoring_contract_artifact(
    bytes: &[u8],
    retained_identity: &str,
    retained_source_identity: &str,
) -> Result<ConsumedMonitoringContract, AdaptiveInferenceRefusal> {
    AdaptiveMonitoringContractArtifact::from_bytes_with_source(
        bytes,
        retained_identity,
        retained_source_identity,
    )
    .map(|artifact| ConsumedMonitoringContract { artifact })
    .map_err(|error| artifact_refusal(&error.to_string(), error.refusal()))
}

/// Consume a participant-bound artifact after binding its independently retained bytes.
///
/// # Errors
/// As [`consume_bound_adaptive_monitoring_contract_artifact`], or a retained-byte mismatch.
pub fn consume_bound_adaptive_monitoring_contract_artifact_expecting(
    bytes: &[u8],
    retained_identity: &str,
    retained_source_identity: &str,
    retained: &antecedent_io_core::RetainedArtifactIdentity,
) -> Result<ConsumedMonitoringContract, AdaptiveInferenceRefusal> {
    antecedent_io_core::bind_retained_artifact(bytes, retained)
        .map_err(|error| artifact_refusal(&error.to_string(), None))?;
    consume_bound_adaptive_monitoring_contract_artifact(
        bytes,
        retained_identity,
        retained_source_identity,
    )
}

/// A consumed adaptive inference result.
#[derive(Clone, Debug)]
pub struct ConsumedAdaptiveResult {
    artifact: AdaptiveInferenceResultArtifact,
}

impl ConsumedAdaptiveResult {
    /// The procedure the inference used.
    #[must_use]
    pub const fn procedure(&self) -> ProcedureCell {
        self.artifact.contract().procedure()
    }

    /// The paradigm the inference belongs to.
    #[must_use]
    pub const fn paradigm(&self) -> InferenceParadigm {
        self.artifact.contract().paradigm()
    }

    /// The stopping rule the inference used.
    #[must_use]
    pub fn stopping_rule(&self) -> Option<StoppingRuleDeclaration> {
        self.artifact.contract().stopping_rule()
    }

    /// The recomputed result.
    #[must_use]
    pub const fn result(&self) -> &AdaptiveResult {
        self.artifact.result()
    }

    /// Identity (hex) of the artifact.
    #[must_use]
    pub fn identity(&self) -> &str {
        self.artifact.identity()
    }
}

/// Consume an adaptive inference result artifact by replay and recomputation.
///
/// # Errors
/// Corruption, a contract refusal, a stored value that does not replay, or an
/// identity that does not match the retained one.
pub fn consume_adaptive_inference_result_artifact(
    bytes: &[u8],
    retained_identity: Option<&str>,
    ctx: &ExecutionContext,
) -> Result<ConsumedAdaptiveResult, AdaptiveInferenceRefusal> {
    AdaptiveInferenceResultArtifact::from_bytes(bytes, retained_identity, ctx)
        .map(|artifact| ConsumedAdaptiveResult { artifact })
        .map_err(|error| artifact_refusal(&error.to_string(), error.refusal()))
}

/// The identity of an adaptive result request bound to the contract it is computed under.
struct ResultRequestIdentity<'a>(&'a AdaptiveResultSpec);

impl Canonical for ResultRequestIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        match self.0 {
            AdaptiveResultSpec::BayesianPosterior { look, prior_alpha, prior_beta } => {
                out.text("bayesian_posterior").word(u64::from(*look));
                out.real(*prior_alpha).real(*prior_beta);
            }
            AdaptiveResultSpec::PosteriorStopping { look, prior_alpha, prior_beta } => {
                out.text("posterior_stopping").word(u64::from(*look));
                out.real(*prior_alpha).real(*prior_beta);
            }
            AdaptiveResultSpec::AdaptiveWeighting {
                look,
                plus_arm,
                minus_arm,
                scheme,
                prior_mean,
                prior_strength,
                size_weighted,
            } => {
                out.text("adaptive_weighting").word(u64::from(*look));
                out.word(u64::from(*plus_arm)).opt_word(minus_arm.map(u64::from));
                out.text(scheme).real(*prior_mean).real(*prior_strength);
                out.word(u64::from(*size_weighted));
            }
            AdaptiveResultSpec::ConfidenceSequence { look, alpha, tuning_samples, contrast } => {
                out.text("confidence_sequence").word(u64::from(*look));
                out.real(*alpha).real(*tuning_samples);
                match contrast {
                    Some((plus, minus)) => {
                        out.presence(true).word(u64::from(*plus)).word(u64::from(*minus));
                    }
                    None => {
                        out.presence(false);
                    }
                }
            }
            AdaptiveResultSpec::GroupSequential { look, control_arm, treatment_arm } => {
                out.text("group_sequential").word(u64::from(*look));
                out.word(u64::from(*control_arm)).word(u64::from(*treatment_arm));
            }
            // A request variant this identity has no arm for must not share another's identity.
            _ => crate::analysis::supplied_identity::unencodable(out, "adaptive result request"),
        }
    }
}

/// The question of one adaptive live result: the request and the contract's identity.
fn live_result_question(
    request: &AdaptiveResultSpec,
    contract: &antecedent_core::SemanticDigest,
) -> [u8; 32] {
    let mut declaration = Declaration::new("antecedent.adaptive_live_result.v2");
    declaration.field("request", &ResultRequestIdentity(request));
    declaration.field("contract", contract);
    declaration.finish()
}

#[cfg(test)]
mod question_tests {
    use super::*;

    fn contract() -> antecedent_core::SemanticDigest {
        antecedent_core::SemanticDigest::from_bytes([7; 32])
    }

    #[test]
    fn a_live_result_question_binds_every_request_field() {
        let request = |alpha: f64| AdaptiveResultSpec::BayesianPosterior {
            look: 1,
            prior_alpha: alpha,
            prior_beta: 1.0,
        };
        let contract = contract();
        assert_eq!(
            live_result_question(&request(1.0), &contract),
            live_result_question(&request(1.0), &contract)
        );
        assert_ne!(
            live_result_question(&request(1.0), &contract),
            live_result_question(&request(2.0), &contract)
        );
    }
}
