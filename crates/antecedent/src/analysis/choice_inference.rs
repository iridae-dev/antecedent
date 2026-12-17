//! Inference from repeated categorical choices: prepare the choice-study contract, run one
//! inferential paradigm, derive the procedure's exact law, export and independently consume.
//!
//! The routes are the choice cells of the adaptive-procedure matrix. This module routes a request
//! through the layers that own each rule and adds no scientific rule of its own:
//!
//! 1. **Prepare** ([`ChoiceInferenceSession::prepare`]) validates the retained study
//!    (`antecedent_contract::adaptive_design::ChoiceDesignContract`): the frame and ordered
//!    options, every respondent's rows, each retained source's scope against the target and its
//!    rows against the respondents' (through the evidence ledger), the looks and the stopping
//!    rule. A missing or inconsistent element is a typed refusal and nothing is defaulted.
//! 2. **Analyse** ([`ChoiceInferenceSession::analyse`]) authorizes one paradigm for the cell and
//!    runs it: the pooled Dirichlet posterior, the hierarchical posterior of repeated choices,
//!    or the contract's stopping decision on either. Every result is point-only; a guarantee route
//!    with no construction refuses with `not_supported`, and an interval is reported with its
//!    calibration status.
//! 3. **Operating characteristics** ([`ChoiceInferenceSession::operating_characteristics`]) is
//!    the exact law of the contract's sequential procedure under a declared kernel.
//! 4. **Export / consume** write and replay `choice_inference_result_v1`, recomputing every
//!    value from the retained respondents and sources.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::choice_ranking::ChoiceEvsiError;
pub use super::choice_ranking::{EvsiMethod, StudyCandidate, StudyRank};
use antecedent_contract::adaptive_design::{
    CellStatus, InferenceParadigm, ProcedureCell, procedure_status,
};
pub use antecedent_contract::adaptive_design::{
    ChoiceDesignContract, ChoiceDesignDeclaration, ChoiceLook, ChoiceRespondent,
    RetainedChoiceSource,
};
use antecedent_core::ExecutionContext;
use antecedent_core::support_gate::NotSupported;

use crate::analysis::supplied_identity::{Canonical, Declaration, unencodable};
use crate::analysis::supplied_terminal::{FamilyPublication, enter_family};
use crate::planner::lowered::ProgramCell;
use antecedent_design::choice_evsi::rank_hierarchical_studies;
use antecedent_design::choice_evsi::rank_studies_with_context;
pub use antecedent_estimate::choice_inference::{
    ChoiceKernel, ChoiceOperatingCharacteristics, ChoiceProcedureSpec, ChoiceStoppingRule,
};
use antecedent_estimate::choice_inference::{
    choice_operating_characteristics, contract_posterior, contract_procedure_spec,
    qualify_contract_prior, qualify_contract_prior_at_look,
};
pub use antecedent_io::choice_inference_result_artifact::ChoiceResultSpec as ChoiceRequest;
use antecedent_io::choice_inference_result_artifact::{
    ChoiceInferenceResultArtifact, ChoiceResult, ChoiceResultError, compute_choice_result,
    verify_retained_choice_sources,
};

/// One refusal as plain data: registered reason code, namespaced `choice_inference.*` detail,
/// and what would support the request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ChoiceInferenceRefusal {
    /// Registered runtime reason code.
    pub code: &'static str,
    /// Namespaced detail.
    pub detail: String,
    /// What was refused and what would support it.
    pub message: String,
}

impl std::fmt::Display for ChoiceInferenceRefusal {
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

impl std::error::Error for ChoiceInferenceRefusal {}

impl From<ChoiceResultError> for ChoiceInferenceRefusal {
    fn from(error: ChoiceResultError) -> Self {
        Self { code: error.code, detail: error.detail, message: error.message }
    }
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "Result::map_err passes the owned refusal to this adapter."
)]
fn result_support_refusal(error: NotSupported) -> ChoiceInferenceRefusal {
    ChoiceInferenceRefusal {
        code: error.code(),
        detail: error.detail.to_owned(),
        message: error.to_string(),
    }
}

fn from_external(refusal: &antecedent_contract::ExternalRefusal) -> ChoiceInferenceRefusal {
    ChoiceInferenceRefusal {
        code: refusal.code,
        detail: refusal.detail.clone(),
        message: refusal.remedy.unwrap_or("").to_owned(),
    }
}

fn from_estimator(
    error: antecedent_estimate::adaptive_inference::AdaptiveInferenceError,
) -> ChoiceInferenceRefusal {
    ChoiceInferenceRefusal {
        code: error.code,
        detail: error.detail.to_owned(),
        message: error.message,
    }
}

fn artifact_refusal(
    text: &str,
    refusal: Option<(&'static str, String, String)>,
) -> ChoiceInferenceRefusal {
    match refusal {
        Some((code, detail, message)) => ChoiceInferenceRefusal { code, detail, message },
        None => ChoiceInferenceRefusal {
            code: antecedent_core::reason_code!("invalid_argument"),
            detail: "choice_inference.input_invalid".to_owned(),
            message: text.to_owned(),
        },
    }
}

/// A result bound to the contract and request it was computed from.
#[derive(Clone, Debug, PartialEq)]
pub struct ChoiceInferenceOutcome {
    /// The request.
    pub request: ChoiceRequest,
    /// The procedure cell the study ran under.
    pub procedure: ProcedureCell,
    /// The computed values and their method.
    pub result: ChoiceResult,
    /// Identity (hex) of the contract the result was computed under.
    pub contract_identity: String,
}

impl ChoiceInferenceOutcome {
    /// What the measurement records say about the products of the unit that published this
    /// result: the pooled or hierarchical posterior or stopping unit its request names.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        request_measurement(&self.request)
    }
}

/// The measurement of the unit that publishes the result `request` names; a request with no
/// registered publication owner has none.
fn request_measurement(request: &ChoiceRequest) -> crate::support::Measurement {
    use crate::support::units_generated as unit;
    let owner = match request {
        ChoiceRequest::Posterior { .. } => unit::PROPAGATION_CHAIN_CHOICE_POOLED_POSTERIOR,
        ChoiceRequest::Stopping { .. } => unit::PROPAGATION_CHAIN_CHOICE_POOLED_STOPPING,
        ChoiceRequest::Hierarchical { .. } => unit::PROPAGATION_CHAIN_CHOICE_HIERARCHICAL_POSTERIOR,
        ChoiceRequest::HierarchicalStopping { .. } => {
            unit::PROPAGATION_CHAIN_CHOICE_HIERARCHICAL_STOPPING
        }
        _ => return crate::support::Measurement::without_unit(),
    };
    crate::support::capability_measurement(owner)
}

/// A prepared choice-study analysis with current source standing.
#[derive(Debug)]
pub struct ChoiceInferenceSession {
    contract: ChoiceDesignContract,
    _lease: std::sync::Arc<antecedent_core::execution::AdmissionLease>,
}

impl ChoiceInferenceSession {
    /// Validate the retained choice study.
    ///
    /// # Errors
    /// One refusal per missing element and per inconsistency.
    pub fn prepare(
        declaration: ChoiceDesignDeclaration,
    ) -> Result<Self, Vec<ChoiceInferenceRefusal>> {
        Self::prepare_with_context(declaration, &ExecutionContext::production_default(0))
    }

    /// Validate a choice study and replay retained native posteriors under the caller's context.
    ///
    /// # Errors
    /// Contract, source replay, cancellation or resource refusals.
    pub fn prepare_with_context(
        declaration: ChoiceDesignDeclaration,
        ctx: &ExecutionContext,
    ) -> Result<Self, Vec<ChoiceInferenceRefusal>> {
        let refusal = |code, detail: &str, message: String| {
            vec![ChoiceInferenceRefusal { code, detail: detail.into(), message }]
        };
        let rows = declaration
            .respondents
            .iter()
            .try_fold(0usize, |n, r| {
                r.counts.iter().try_fold(n, |sum, c| sum.checked_add(*c as usize))
            })
            .and_then(|n| {
                declaration
                    .retained_sources
                    .iter()
                    .try_fold(n, |sum, source| sum.checked_add(source.observation_ids.len()))
            });
        let proof_bytes = declaration.retained_sources.iter().try_fold(0usize, |n, source| {
            n.checked_add(source.posterior_proof.as_ref().map_or(0, |p| p.artifact.len()))
        });
        let string_bytes = declaration
            .respondents
            .iter()
            .try_fold(0usize, |n, r| {
                n.checked_add(r.id.len())
                    .and_then(|v| v.checked_add(r.counts.len().saturating_mul(4)))
            })
            .and_then(|n| {
                declaration.retained_sources.iter().try_fold(n, |sum, source| {
                    source.observation_ids.iter().try_fold(sum, |v, id| v.checked_add(id.len()))
                })
            });
        let quote = rows
            .zip(proof_bytes)
            .zip(string_bytes)
            .and_then(|((rows, proofs), strings)| {
                rows.checked_mul(160)
                    .and_then(|n| proofs.checked_mul(2).and_then(|p| n.checked_add(p)))
                    .and_then(|n| strings.checked_mul(2).and_then(|v| n.checked_add(v)))
            })
            .and_then(|n| u64::try_from(n).ok())
            .ok_or_else(|| {
                refusal(
                    antecedent_core::reason_code!("execution_resource_limit"),
                    "choice_inference.admission_overflow",
                    "choice source admission size overflow".into(),
                )
            })?;
        let lease = ctx.acquire_admission(0, quote).map(std::sync::Arc::new).map_err(|e| {
            if ctx.cancellation.is_cancelled() {
                refusal(
                    antecedent_core::reason_code!("execution_cancelled"),
                    "choice_inference.cancelled",
                    e.to_string(),
                )
            } else {
                refusal(
                    antecedent_core::reason_code!("execution_resource_limit"),
                    "choice_inference.resource_limit",
                    e.to_string(),
                )
            }
        })?;
        let contract = ChoiceDesignContract::new(declaration)
            .map_err(|error| error.refusals.iter().map(from_external).collect::<Vec<_>>())?;
        verify_retained_choice_sources(&contract, ctx)
            .map_err(|e| vec![artifact_refusal(&e.to_string(), e.refusal())])?;
        Ok(Self { contract, _lease: lease })
    }

    /// Withdraw a retained source from this session's current evidence ledger.
    /// Previously exported artifacts remain historical; they cannot authorize new results here.
    ///
    /// # Errors
    /// Unknown source, empty reason or a refused ledger operation.
    pub fn withdraw_source(
        &mut self,
        label: &str,
        reason: &str,
    ) -> Result<(), ChoiceInferenceRefusal> {
        self.contract.withdraw_retained_source(label, reason).map_err(|r| from_external(&r))
    }

    /// Consume a retained result only if its contract matches this session and all sources remain active.
    ///
    /// # Errors
    /// A withdrawn source, another contract or a failed artifact replay.
    pub fn consume_current(
        &self,
        bytes: &[u8],
        retained_identity: &str,
        ctx: &ExecutionContext,
    ) -> Result<ConsumedChoiceResult, ChoiceInferenceRefusal> {
        self.contract.ensure_current().map_err(|r| from_external(&r))?;
        let result = consume_choice_inference_result_artifact(bytes, Some(retained_identity), ctx)?;
        if result.contract().identity() != self.contract.identity() {
            return Err(ChoiceInferenceRefusal {
                code: antecedent_core::reason_code!("invalid_argument"),
                detail: "choice_inference.current_contract_mismatch".into(),
                message: "the retained result belongs to another choice contract".into(),
            });
        }
        Ok(result)
    }

    /// The validated contract.
    #[must_use]
    pub const fn contract(&self) -> &ChoiceDesignContract {
        &self.contract
    }

    /// Identity (hex) of the contract.
    #[must_use]
    pub fn contract_identity(&self) -> String {
        self.contract.identity().to_hex()
    }

    /// What the procedure matrix does with this study's cell.
    #[must_use]
    pub fn cell_status(&self) -> CellStatus {
        procedure_status(&self.contract.cell())
    }

    /// Run the inferential paradigm a request names.
    ///
    /// # Errors
    /// A paradigm the cell is not supported for, a request of the wrong outcome structure, a
    /// numerical refusal, or cancellation.
    pub fn analyse(
        &self,
        request: &ChoiceRequest,
        ctx: &ExecutionContext,
    ) -> Result<ChoiceInferenceOutcome, ChoiceInferenceRefusal> {
        self.publish_result(request, ctx, |ctx| {
            let result = compute_choice_result(&self.contract, request, ctx)?;
            Ok(ChoiceInferenceOutcome {
                request: request.clone(),
                procedure: self.contract.cell(),
                result,
                contract_identity: self.contract_identity(),
            })
        })
    }

    /// What the measurement records say about the products of the pooled study-ranking unit.
    #[must_use = "the measurement is assembled on each call"]
    pub fn study_ranking_measurement() -> crate::support::Measurement {
        crate::support::capability_measurement(
            crate::support::units_generated::PROPAGATION_CHAIN_CHOICE_POOLED_STUDY_RANKING,
        )
    }

    /// What the measurement records say about the products of the hierarchical study-ranking
    /// unit.
    #[must_use = "the measurement is assembled on each call"]
    pub fn hierarchical_study_ranking_measurement() -> crate::support::Measurement {
        crate::support::capability_measurement(
            crate::support::units_generated::PROPAGATION_CHAIN_CHOICE_HIERARCHICAL_STUDY_RANKING,
        )
    }

    /// What the measurement records say about the products of the operating-characteristics
    /// unit.
    #[must_use = "the measurement is assembled on each call"]
    pub fn operating_characteristics_measurement() -> crate::support::Measurement {
        crate::support::capability_measurement(
            crate::support::units_generated::PROPAGATION_CHAIN_CHOICE_OPERATING_CHARACTERISTICS,
        )
    }

    /// Run the entry as the compiled program of its family `cell` over the contract and the
    /// declared `inputs`.
    fn enter_result(
        &self,
        ctx: &ExecutionContext,
        cell: ProgramCell,
        evaluator: &'static str,
        inputs: &dyn Canonical,
    ) -> Result<(ExecutionContext, FamilyPublication), ChoiceInferenceRefusal> {
        enter_family(ctx, cell, evaluator, result_question(&self.contract_identity(), cell, inputs))
            .map_err(result_support_refusal)
    }

    /// Admit and report the exact result requested by a live producer.
    fn publish_result<T>(
        &self,
        request: &ChoiceRequest,
        ctx: &ExecutionContext,
        run: impl FnOnce(&ExecutionContext) -> Result<T, ChoiceInferenceRefusal>,
    ) -> Result<T, ChoiceInferenceRefusal> {
        self.contract.admit_paradigm(request.paradigm()).map_err(|r| from_external(&r))?;
        if self.contract.cell().outcome != request.outcome() {
            return Err(ChoiceInferenceRefusal {
                code: antecedent_core::reason_code!("invalid_argument"),
                detail: antecedent_core::reason_details::choice_inference::ROUTE_OUTCOME_MISMATCH.to_owned(),
                message: "request a pooled result for one choice per respondent or a hierarchical result for repeated choices".to_owned(),
            });
        }
        match request {
            ChoiceRequest::Posterior { .. } => {
                let (scoped, publication) = self.enter_result(
                    ctx,
                    ProgramCell::ChoicePooledPosterior,
                    "ChoiceInferenceSession::analyse",
                    &RequestIdentity(request),
                )?;
                publication.finish(run(&scoped))
            }
            ChoiceRequest::Stopping { .. } => {
                let (scoped, publication) = self.enter_result(
                    ctx,
                    ProgramCell::ChoicePooledStopping,
                    "ChoiceInferenceSession::analyse",
                    &RequestIdentity(request),
                )?;
                publication.finish(run(&scoped))
            }
            ChoiceRequest::Hierarchical { .. } => {
                let (scoped, publication) = self.enter_result(
                    ctx,
                    ProgramCell::ChoiceHierarchicalPosterior,
                    "ChoiceInferenceSession::analyse",
                    &RequestIdentity(request),
                )?;
                publication.finish(run(&scoped))
            }
            ChoiceRequest::HierarchicalStopping { .. } => {
                let (scoped, publication) = self.enter_result(
                    ctx,
                    ProgramCell::ChoiceHierarchicalStopping,
                    "ChoiceInferenceSession::analyse",
                    &RequestIdentity(request),
                )?;
                publication.finish(run(&scoped))
            }
            // A result with no registered publication owner is refused by the support gate. A
            // development build records the refusal and passes it, leaving no result to return.
            _ => Err(antecedent_core::support_gate::require_supported(
                ctx,
                antecedent_core::reason_details::choice_inference::RESULT_EVIDENCE_OWED,
                &["publication_owner"],
            )
            .err()
            .map_or_else(
                || ChoiceInferenceRefusal {
                    code: antecedent_core::reason_code!("invalid_argument"),
                    detail: antecedent_core::reason_details::choice_inference::RESULT_EVIDENCE_OWED
                        .to_owned(),
                    message: "the live result has no registered publication owner".to_owned(),
                },
                result_support_refusal,
            )),
        }
    }

    /// The exact law of the contract's sequential procedure under `kernel`: probabilities of
    /// selecting each option, of stopping at each look and of reaching the horizon, and the
    /// expected enrolment.
    ///
    /// # Errors
    /// A repeated-choice contract, more than four options, a kernel or rule outside its domain,
    /// a size bound exceeded, or cancellation.
    pub fn operating_characteristics(
        &self,
        kernel: &ChoiceKernel,
        ctx: &ExecutionContext,
    ) -> Result<ChoiceOperatingCharacteristics, ChoiceInferenceRefusal> {
        self.contract.ensure_current().map_err(|r| from_external(&r))?;
        if qualify_contract_prior(&self.contract).map_err(from_estimator)?.has_conflict() {
            return Err(ChoiceInferenceRefusal {
                code: antecedent_core::reason_code!("choice_evidence_conflict"),
                detail: "choice_inference.source_conflict".into(),
                message: "resolve conflicting retained sources before evaluating the procedure"
                    .into(),
            });
        }
        let spec = contract_procedure_spec(&self.contract).map_err(from_estimator)?;
        let (scoped, publication) = self.enter_result(
            ctx,
            ProgramCell::ChoiceOperatingCharacteristics,
            "ChoiceInferenceSession::operating_characteristics",
            &KernelIdentity(kernel),
        )?;
        publication.finish(
            choice_operating_characteristics(&spec, kernel, &scoped).map_err(from_estimator),
        )
    }

    /// Rank candidate additional studies by the expected value of sample information about the
    /// pooled posterior at `look`, net of cost. `values` is the value of each option when
    /// chosen, per unit share.
    ///
    /// # Errors
    /// A repeated-choice contract, a look the contract does not declare, values or candidates
    /// outside their domain, or cancellation.
    pub fn rank_studies(
        &self,
        look: usize,
        values: &[f64],
        candidates: &[StudyCandidate],
        seed: u64,
        ctx: &ExecutionContext,
    ) -> Result<Vec<StudyRank>, ChoiceInferenceRefusal> {
        self.contract
            .admit_paradigm(InferenceParadigm::BayesianPosterior)
            .map_err(|r| from_external(&r))?;
        if qualify_contract_prior_at_look(&self.contract, look)
            .map_err(from_estimator)?
            .has_conflict()
        {
            return Err(ChoiceInferenceRefusal {
                code: antecedent_core::reason_code!("choice_evidence_conflict"),
                detail: "choice_inference.source_conflict".into(),
                message:
                    "resolve conflict between retained and current evidence before ranking studies"
                        .into(),
            });
        }
        let (scoped, publication) = self.enter_result(
            ctx,
            ProgramCell::ChoicePooledStudyRanking,
            "ChoiceInferenceSession::rank_studies",
            &PooledRankingIdentity { look, values, candidates, seed },
        )?;
        let posterior =
            contract_posterior(&self.contract, look, &scoped).map_err(from_estimator)?;
        let mut rankings =
            rank_studies_with_context(&posterior.alpha, values, candidates, seed, &scoped)
                .map_err(|e: ChoiceEvsiError| ChoiceInferenceRefusal {
                    code: e.registered_code(),
                    detail: "choice_inference.ranking_invalid".to_owned(),
                    message: e.to_string(),
                })?;
        let calibration = antecedent_io_core::unit_calibration::capability(
            "propagation_chain.choice_pooled_study_ranking",
        );
        for ranking in &mut rankings {
            ranking.calibration = calibration;
        }
        publication.finish(Ok(rankings))
    }

    /// Rank one- or two-choice studies of one new independent respondent under a retained
    /// hierarchical posterior. The respondent's choices remain dependent.
    ///
    /// # Errors
    /// A different outcome or request, an unsupported cell, unsupported candidates, failed
    /// quadrature, cancellation or resource refusal.
    pub fn rank_hierarchical_studies(
        &self,
        request: &ChoiceRequest,
        values: &[f64],
        candidates: &[StudyCandidate],
        ctx: &ExecutionContext,
    ) -> Result<Vec<StudyRank>, ChoiceInferenceRefusal> {
        let ChoiceRequest::Hierarchical {
            look,
            shapes,
            log_concentration_mean,
            log_concentration_sd,
        } = request
        else {
            return Err(ChoiceInferenceRefusal {
                code: antecedent_core::reason_code!("invalid_argument"),
                detail: antecedent_core::reason_details::choice_inference::ROUTE_OUTCOME_MISMATCH
                    .into(),
                message: "hierarchical ranking needs a hierarchical posterior request".into(),
            });
        };
        if shapes != &self.contract.declaration().initial_prior {
            return Err(ChoiceInferenceRefusal { code: antecedent_core::reason_code!("invalid_argument"), detail: "choice_inference.prior_mismatch".into(), message: "the hierarchical population-share prior must match the study's declared initial prior".into() });
        }
        if self.contract.cell().outcome
            != antecedent_contract::adaptive_design::OutcomeStructure::RepeatedChoice
        {
            return Err(ChoiceInferenceRefusal {
                code: antecedent_core::reason_code!("invalid_argument"),
                detail: antecedent_core::reason_details::choice_inference::ROUTE_OUTCOME_MISMATCH
                    .into(),
                message: "hierarchical ranking requires repeated-choice observations".into(),
            });
        }
        self.contract
            .admit_paradigm(InferenceParadigm::BayesianPosterior)
            .map_err(|r| from_external(&r))?;
        let rows = self.contract.respondents_at(*look as usize).map_err(|r| from_external(&r))?;
        let (scoped, publication) = self.enter_result(
            ctx,
            ProgramCell::ChoiceHierarchicalStudyRanking,
            "ChoiceInferenceSession::rank_hierarchical_studies",
            &HierarchicalRankingIdentity { request: &RequestIdentity(request), values, candidates },
        )?;
        let quote = rows
            .len()
            .checked_mul(
                std::mem::size_of::<Vec<u32>>().saturating_add(shapes.len().saturating_mul(4)),
            )
            .and_then(|n| u64::try_from(n).ok())
            .ok_or_else(|| ChoiceInferenceRefusal {
                code: antecedent_core::reason_code!("execution_resource_limit"),
                detail: "choice_inference.ranking_admission".into(),
                message: "hierarchical ranking admission overflow".into(),
            })?;
        let _lease = scoped.acquire_admission(0, quote).map_err(|e| ChoiceInferenceRefusal {
            code: if scoped.cancellation.is_cancelled() {
                antecedent_core::reason_code!("execution_cancelled")
            } else {
                antecedent_core::reason_code!("execution_resource_limit")
            },
            detail: "choice_inference.ranking_admission".into(),
            message: e.to_string(),
        })?;
        let counts: Vec<Vec<u32>> = rows.iter().map(|r| r.counts.clone()).collect();
        let prior = antecedent_estimate::choice_inference::HierarchicalChoicePrior {
            shapes: shapes.clone(),
            log_concentration_mean: *log_concentration_mean,
            log_concentration_sd: *log_concentration_sd,
        };
        let mut rankings = rank_hierarchical_studies(&prior, &counts, values, candidates, &scoped)
            .map_err(|e| ChoiceInferenceRefusal {
                code: e.registered_code(),
                detail: "choice_inference.ranking_invalid".into(),
                message: e.to_string(),
            })?;
        let calibration = antecedent_io_core::unit_calibration::capability(
            "propagation_chain.choice_hierarchical_study_ranking",
        );
        for ranking in &mut rankings {
            ranking.calibration = calibration;
        }
        publication.finish(Ok(rankings))
    }

    /// Request an interval or coverage statement without naming a result.
    ///
    /// # Errors
    /// Always `quantity_semantics_mismatch`: a coverage statement belongs to one cell and one
    /// named result, so an interval of the whole procedure names no scientific quantity. Ask for a result's interval with [`Self::measured_interval`].
    pub fn interval(&self) -> Result<(), ChoiceInferenceRefusal> {
        Err(ChoiceInferenceRefusal {
            code: antecedent_core::reason_code!("quantity_semantics_mismatch"),
            detail: "choice_inference.interval_names_no_quantity".to_owned(),
            message: format!(
                "an interval or coverage statement of the choice procedure {} as an unqualified request names no scientific quantity; request the interval of a result with measured_interval, which reports it with its calibration status",
                self.contract.cell().identifier()
            ),
        })
    }

    /// The interval of one result of a choice study, annotated with its calibration status
    /// (`not_measured` outside the measured cells). The result is sealed and replayed first.
    ///
    /// # Errors
    /// A result the contract cannot produce, or a stopping decision, which has no interval
    /// (`route_not_supported`).
    ///
    /// The session computes this interval outside the causal compiler. The compiled
    /// `ChoiceResultInterval` program family runs the same seal, replay and measured consumer:
    /// [`Study::compile_choice_interval`](crate::analysis::execute::Study::compile_choice_interval)
    /// then `execute(ctx)`, whose run carries this measured inference unchanged.
    #[deprecated(
        since = "3.1.0",
        note = "use Study::compile_choice_interval(&session, request, artifact_id)?.execute(ctx), which seals, replays and measures the same result and returns this measured inference in MeasuredIntervalRun::measured"
    )]
    pub fn measured_interval(
        &self,
        request: &ChoiceRequest,
        artifact_id: &str,
        ctx: &ExecutionContext,
    ) -> Result<antecedent_io::measured_inference::MeasuredInference, ChoiceInferenceRefusal> {
        let compiled = crate::analysis::execute::Study::compile_choice_interval(
            self,
            request.clone(),
            artifact_id,
        )
        .map_err(|error| artifact_refusal(&error.to_string(), None))?;
        compiled.execute(ctx).map(|run| run.measured)
    }

    /// The interval of one result: the result sealed under `artifact_id`, replayed and bound
    /// by the native measured consumer for the compiled `ChoiceResultInterval` family.
    pub(crate) fn measure_result_interval(
        &self,
        request: &ChoiceRequest,
        artifact_id: &str,
        ctx: &ExecutionContext,
    ) -> Result<antecedent_io::measured_inference::MeasuredInference, ChoiceInferenceRefusal> {
        ChoiceInferenceResultArtifact::measure_live_interval(
            &self.contract,
            request,
            artifact_id,
            ctx,
        )
        .map_err(|error| match error {
            antecedent_io::IoError::Refused { code, message } => {
                let (detail, text) = message
                    .split_once(": ")
                    .unwrap_or(("choice_inference.interval_names_no_quantity", message.as_str()));
                ChoiceInferenceRefusal { code, detail: detail.to_owned(), message: text.to_owned() }
            }
            other => ChoiceInferenceRefusal {
                code: antecedent_core::reason_code!("invalid_argument"),
                detail: "choice_inference.input_invalid".to_owned(),
                message: other.to_string(),
            },
        })
    }

    /// Export a result bound to its contract.
    ///
    /// # Errors
    /// A refused request or a result that does not seal.
    pub fn export_result(
        &self,
        request: &ChoiceRequest,
        artifact_id: &str,
        ctx: &ExecutionContext,
    ) -> Result<Vec<u8>, ChoiceInferenceRefusal> {
        self.publish_result(request, ctx, |ctx| self.seal_live_result(request, artifact_id, ctx))
    }

    fn seal_live_result(
        &self,
        request: &ChoiceRequest,
        artifact_id: &str,
        ctx: &ExecutionContext,
    ) -> Result<Vec<u8>, ChoiceInferenceRefusal> {
        ChoiceInferenceResultArtifact::to_bytes(&self.contract, request, artifact_id, ctx)
            .map_err(|error| artifact_refusal(&error.to_string(), error.refusal()))
    }
}

/// Reconstruct a native retained posterior source, retaining its independently held identity.
///
/// # Errors
/// A corrupt, unbound, incompatible or unsupported result.
pub fn retained_source_from_artifact(
    bytes: &[u8],
    expected_identity: &str,
    label: &str,
    discount: f64,
    ctx: &ExecutionContext,
) -> Result<RetainedChoiceSource, ChoiceInferenceRefusal> {
    antecedent_io::choice_inference_result_artifact::retained_choice_source_from_artifact(
        bytes,
        expected_identity,
        label,
        discount,
        ctx,
    )
    .map_err(|e| artifact_refusal(&e.to_string(), e.refusal()))
}

/// A consumed choice inference result.
#[derive(Clone, Debug)]
pub struct ConsumedChoiceResult {
    artifact: ChoiceInferenceResultArtifact,
}

impl ConsumedChoiceResult {
    /// The procedure cell the study ran under.
    #[must_use]
    pub fn procedure(&self) -> ProcedureCell {
        self.artifact.contract().cell()
    }

    /// The replayed contract.
    #[must_use]
    pub const fn contract(&self) -> &ChoiceDesignContract {
        self.artifact.contract()
    }

    /// The request.
    #[must_use]
    pub const fn request(&self) -> &ChoiceRequest {
        self.artifact.spec()
    }

    /// The recomputed result.
    #[must_use]
    pub const fn result(&self) -> &ChoiceResult {
        self.artifact.result()
    }

    /// Identity (hex) of the artifact.
    #[must_use]
    pub fn identity(&self) -> &str {
        self.artifact.identity()
    }

    /// What the measurement records say about the products of the unit that publishes the
    /// replayed request.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        request_measurement(self.artifact.spec())
    }
}

/// Consume a choice inference result artifact by replay and recomputation.
///
/// # Errors
/// Corruption, a contract refusal, a stored value that does not replay, or an identity that does
/// not match the retained one.
pub fn consume_choice_inference_result_artifact(
    bytes: &[u8],
    retained_identity: Option<&str>,
    ctx: &ExecutionContext,
) -> Result<ConsumedChoiceResult, ChoiceInferenceRefusal> {
    ChoiceInferenceResultArtifact::from_bytes(bytes, retained_identity, ctx)
        .map(|artifact| ConsumedChoiceResult { artifact })
        .map_err(|error| artifact_refusal(&error.to_string(), error.refusal()))
}

/// The question of one result of the session: the contract, the program cell and the declared
/// `inputs`.
fn result_question(contract_identity: &str, cell: ProgramCell, inputs: &dyn Canonical) -> [u8; 32] {
    let mut d = Declaration::new("antecedent.choice_inference.result.v2");
    d.field("contract", contract_identity).field("cell", cell.as_str()).field("inputs", inputs);
    d.finish()
}

/// A result request, every field.
struct RequestIdentity<'a>(&'a ChoiceRequest);

impl Canonical for RequestIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        match self.0 {
            ChoiceRequest::Posterior { look } => {
                out.text("posterior").word(u64::from(*look));
            }
            ChoiceRequest::Stopping { look } => {
                out.text("stopping").word(u64::from(*look));
            }
            ChoiceRequest::Hierarchical {
                look,
                shapes,
                log_concentration_mean,
                log_concentration_sd,
            } => {
                out.text("hierarchical")
                    .word(u64::from(*look))
                    .reals(shapes)
                    .real(*log_concentration_mean)
                    .real(*log_concentration_sd);
            }
            ChoiceRequest::HierarchicalStopping {
                look,
                shapes,
                log_concentration_mean,
                log_concentration_sd,
            } => {
                out.text("hierarchical_stopping")
                    .word(u64::from(*look))
                    .reals(shapes)
                    .real(*log_concentration_mean)
                    .real(*log_concentration_sd);
            }
            _ => unencodable(out, "choice result request"),
        }
    }
}

/// An outcome kernel, every field.
struct KernelIdentity<'a>(&'a ChoiceKernel);

impl Canonical for KernelIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        match self.0 {
            ChoiceKernel::Fixed { theta } => {
                out.text("fixed").reals(theta);
            }
            ChoiceKernel::PriorPredictive { alpha } => {
                out.text("prior_predictive").reals(alpha);
            }
            _ => unencodable(out, "choice outcome kernel"),
        }
    }
}

/// Candidate additional studies, in order.
fn encode_candidates(out: &mut antecedent_core::CanonicalWriter, candidates: &[StudyCandidate]) {
    out.word(candidates.len() as u64);
    for candidate in candidates {
        out.text(&candidate.label).word(u64::from(candidate.observations)).real(candidate.cost);
    }
}

/// The declared inputs of a pooled study ranking.
struct PooledRankingIdentity<'a> {
    look: usize,
    values: &'a [f64],
    candidates: &'a [StudyCandidate],
    seed: u64,
}

impl Canonical for PooledRankingIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        out.word(self.look as u64).reals(self.values);
        encode_candidates(out, self.candidates);
        out.word(self.seed);
    }
}

/// The declared inputs of a hierarchical study ranking.
struct HierarchicalRankingIdentity<'a> {
    request: &'a RequestIdentity<'a>,
    values: &'a [f64],
    candidates: &'a [StudyCandidate],
}

impl Canonical for HierarchicalRankingIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        self.request.encode(out);
        out.reals(self.values);
        encode_candidates(out, self.candidates);
    }
}

#[cfg(test)]
mod question_tests {
    use super::*;

    fn candidate(cost: f64) -> StudyCandidate {
        StudyCandidate { label: "a".into(), observations: 10, cost }
    }

    #[test]
    fn hierarchical_question_keeps_values_and_candidate_positions() {
        let request = ChoiceRequest::Hierarchical {
            look: 1,
            shapes: vec![1.0, 1.0],
            log_concentration_mean: 0.0,
            log_concentration_sd: 1.0,
        };
        let request = RequestIdentity(&request);
        let cases: Vec<_> = (0_u8..8).collect();
        crate::identity_laws::injective(
            &cases,
            |mask| *mask,
            |mask| {
                let mut values = vec![1.0, 2.0];
                let mut candidates = vec![
                    StudyCandidate { label: "a".into(), observations: 10, cost: 1.0 },
                    StudyCandidate { label: "b".into(), observations: 20, cost: 2.0 },
                ];
                if mask & 1 != 0 {
                    values.reverse();
                }
                if mask & 2 != 0 {
                    candidates.reverse();
                }
                if mask & 4 != 0 {
                    candidates[0].cost += 1.0;
                }
                Some(result_question(
                    "c",
                    ProgramCell::ChoiceHierarchicalStudyRanking,
                    &HierarchicalRankingIdentity {
                        request: &request,
                        values: &values,
                        candidates: &candidates,
                    },
                ))
            },
        );
    }

    #[test]
    fn kernel_and_pooled_question_keep_option_coordinates_and_variants() {
        let contract = "independently-held-contract";
        let cell = ProgramCell::ChoiceOperatingCharacteristics;
        let cases = [(false, false), (false, true), (true, false), (true, true)];
        crate::identity_laws::injective(
            &cases,
            |x| *x,
            |&(prior, reverse)| {
                let mut values = if prior { vec![1.0, 3.0] } else { vec![0.25, 0.75] };
                if reverse {
                    values.reverse();
                }
                let kernel = if prior {
                    ChoiceKernel::PriorPredictive { alpha: values }
                } else {
                    ChoiceKernel::Fixed { theta: values }
                };
                Some(result_question(contract, cell, &KernelIdentity(&kernel)))
            },
        );
        let rankings = [(false, false), (false, true), (true, false), (true, true)];
        crate::identity_laws::injective(
            &rankings,
            |x| *x,
            |&(values_reverse, rows_reverse)| {
                let mut values = [1.0, 2.0];
                let mut rows = [
                    candidate(0.1),
                    StudyCandidate { label: "b".into(), observations: 2, cost: 0.2 },
                ];
                if values_reverse {
                    values.reverse();
                }
                if rows_reverse {
                    rows.reverse();
                }
                Some(result_question(
                    contract,
                    ProgramCell::ChoicePooledStudyRanking,
                    &PooledRankingIdentity {
                        look: 0,
                        values: &values,
                        candidates: &rows,
                        seed: 17,
                    },
                ))
            },
        );
    }

    #[test]
    fn the_result_question_binds_request_kernel_and_ranking_inputs() {
        let cell = ProgramCell::ChoicePooledPosterior;
        let question = |inputs: &dyn Canonical| result_question("c", cell, inputs);
        let posterior = |look| question(&RequestIdentity(&ChoiceRequest::Posterior { look }));
        assert_eq!(posterior(1), posterior(1));
        assert_ne!(posterior(1), posterior(2));
        assert_ne!(
            posterior(1),
            result_question("d", cell, &RequestIdentity(&ChoiceRequest::Posterior { look: 1 }))
        );
        let hierarchical = |mean| {
            question(&RequestIdentity(&ChoiceRequest::Hierarchical {
                look: 1,
                shapes: vec![1.0, 1.0],
                log_concentration_mean: mean,
                log_concentration_sd: 1.0,
            }))
        };
        assert_eq!(hierarchical(0.5), hierarchical(0.5));
        assert_ne!(hierarchical(0.5), hierarchical(0.6));
        let kernel = |theta: f64| {
            question(&KernelIdentity(&ChoiceKernel::Fixed { theta: vec![theta, 1.0 - theta] }))
        };
        assert_eq!(kernel(0.7), kernel(0.7));
        assert_ne!(kernel(0.7), kernel(0.6));
        let ranking = |cost: f64, seed: u64| {
            question(&PooledRankingIdentity {
                look: 1,
                values: &[1.0, 2.0],
                candidates: &[candidate(cost)],
                seed,
            })
        };
        assert_eq!(ranking(1.0, 3), ranking(1.0, 3));
        assert_ne!(ranking(1.0, 3), ranking(1.5, 3));
        assert_ne!(ranking(1.0, 3), ranking(1.0, 4));
    }

    #[test]
    fn fa7_choice_ranking_candidate_records_are_ordered_and_paired() {
        let row = |label: &str, observations, cost| StudyCandidate {
            label: label.into(),
            observations,
            cost,
        };
        let cases = [
            vec![],
            vec![row("a", 10, 1.0)],
            vec![row("a", 10, 1.0), row("b", 20, 2.0)],
            vec![row("b", 20, 2.0), row("a", 10, 1.0)],
            vec![row("a", 10, 2.0), row("b", 20, 1.0)],
            vec![row("a", 10, 1.0), row("a", 10, 1.0)],
        ];
        let key = |rows: &[StudyCandidate]| {
            rows.iter()
                .map(|r| (r.label.clone(), r.observations, r.cost.to_bits()))
                .collect::<Vec<_>>()
        };
        let digest = |rows: &[StudyCandidate]| {
            let mut out = antecedent_core::CanonicalWriter::new("fa7.choice.candidates");
            encode_candidates(&mut out, rows);
            out.finish()
        };
        let question = |rows: &[StudyCandidate]| {
            result_question(
                "fa7",
                ProgramCell::ChoicePooledPosterior,
                &PooledRankingIdentity { look: 1, values: &[1.0, 2.0], candidates: rows, seed: 3 },
            )
        };
        for a in &cases {
            for b in &cases {
                assert_eq!(key(a) == key(b), digest(a) == digest(b));
                assert_eq!(key(a) == key(b), question(a) == question(b));
            }
        }
    }
}
