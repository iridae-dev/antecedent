//! One shared dependency plan for an actual retained native response and attested callbacks.
// SPDX-License-Identifier: MIT OR Apache-2.0
use super::native_claims::{NativeDecisionSource, NativeResponseClaim, NativeResponseContext};
use super::recalc_common::Fields;
use super::recalc_external::{
    ExternalCallbackError, ExternalCallbackRequest, ExternalCallbackSession, ExternalMeanProvider,
    ExternalMetadataLimits,
};
use super::recalc_receipt::{Counter, RecalcReceipt, RecalcRunError, ReceiptRecorder};
use super::recalc_static::{
    StaticResponseRequest, StaticResponseSession, execute_static_response_with_receipt,
};
use antecedent_contract::{ExternalTrustState, ProgramBinding};
use antecedent_core::ExecutionContext;
use antecedent_core::recalc::{
    Boundary, Branch, RecalcCapabilities, RecalcPlan, RequestSupport, RetargetSupport, Stage,
    StageIdentities, StageIdentity, StageStatus,
};
use antecedent_design::composition_boundary::{
    DecisionInput, NativeExecutionRecord, SupportPolicy, SupportedDecision, TrustEvidence,
    TrustRequirement, UnsupportedActionPolicy, evaluate_with_support,
};
use antecedent_design::decision_contract::{DecisionContract, SourceRepresentation};
use antecedent_design::decision_eval::{MeanEstimate, MeanSource};
use antecedent_io::distribution_artifact::DistributionCalibration;
use std::collections::BTreeMap;
use std::sync::Arc;
/// Complete causal native request, bounded callback branches, and original terminal contract.
#[derive(Clone, Debug)]
pub struct CompositeRequest {
    /// Executing original native response request.
    pub native: StaticResponseRequest,
    /// Full native scientific coordinates bound to the actual producer's graph/program identities.
    pub native_program: ProgramBinding,
    /// Ordered callback branches; their full scientific coordinates must match the native program.
    pub externals: Vec<ExternalCallbackRequest>,
    /// Original affine expectation decision contract.
    pub decision_contract: DecisionContract,
    /// Original per-action support policy.
    pub support_policy: SupportPolicy,
    /// Explicit ordered original input preference; every actual input appears exactly once.
    pub input_order: Vec<String>,
}
/// Typed native, external, planner or original terminal refusal.
#[derive(Debug)]
pub enum CompositeError {
    /// Bounded preflight refusal.
    Request(&'static str),
    /// Original native refusal.
    Native(RecalcRunError),
    /// Original callback refusal, including actual failed attempt evidence.
    External {
        /// Actual callback branch that refused or failed.
        branch: Branch,
        /// Original typed callback error and counted attempt report.
        cause: ExternalCallbackError,
    },
    /// Original scientific binding or decision refusal.
    Binding(Box<antecedent_contract::ExternalRefusal>),
    /// Original shared dependency refusal.
    Refused(Box<RecalcPlan>),
    /// Actual receipt construction failure.
    Receipt(String),
}
impl CompositeError {
    /// Actual registered code for a bounded combined-request refusal.
    #[must_use]
    pub fn request_reason_code(&self) -> Option<&'static str> {
        match self {
            Self::Request(
                antecedent_core::reason_details::composite_recalc::REQUEST_UNSUPPORTED,
            ) => Some(antecedent_core::reason_code!("route_not_supported")),
            Self::Request(
                antecedent_core::reason_details::composite_recalc::NATIVE_STATE_MISMATCH,
            ) => Some(antecedent_core::reason_code!("invalid_argument")),
            Self::Request(DECISION_RESOURCE_DETAIL) => {
                Some(antecedent_core::reason_code!("execution_resource_limit"))
            }
            Self::Request(detail) => Some(ExternalCallbackError::Request(detail).refusal_code()),
            _ => None,
        }
    }
}
/// Terminal original decision and the one actual shared workflow receipt.
pub struct CompositeOutcome {
    /// Original shared dependency plan.
    pub plan: RecalcPlan,
    /// All actual native, callback and terminal work in this execution.
    pub receipt: RecalcReceipt,
    /// Original supported decision retaining selected input/trust provenance.
    pub decision: Arc<SupportedDecision>,
    /// Exact old identities used to seal this receipt independently.
    pub previous: StageIdentities,
    /// Exact requested identities used to seal this receipt independently.
    pub requested: StageIdentities,
    /// Actual native/provider boundary capabilities.
    pub capabilities: RecalcCapabilities,
}
pub(crate) struct CompositePublication {
    pub(crate) receipt: RecalcReceipt,
    pub(crate) previous: StageIdentities,
    pub(crate) requested: StageIdentities,
    pub(crate) capabilities: RecalcCapabilities,
    pub(crate) input_order: Vec<String>,
    pub(crate) branches: Vec<Branch>,
}
/// Transactional scientific state with separately retained external side-effect attempts.
pub struct CompositeSession {
    native: StaticResponseSession,
    previous: StageIdentities,
    callbacks: BTreeMap<Branch, ExternalCallbackSession>,
    decision: Option<Arc<SupportedDecision>>,
    publication: Option<CompositePublication>,
}
impl CompositeSession {
    /// Begin from an actually executed native response; flags cannot supply the producing state.
    /// # Errors
    /// The supplied native request differs from held checked native state.
    pub fn from_native(
        native: StaticResponseSession,
        request: &StaticResponseRequest,
        ctx: &ExecutionContext,
    ) -> Result<Self, CompositeError> {
        let native_plan = native.plan(request, ctx);
        if native.result().is_none()
            || native_plan
                .entries()
                .iter()
                .any(|entry| !matches!(entry.status, StageStatus::Reused { .. }))
        {
            return Err(CompositeError::Request(
                antecedent_core::reason_details::composite_recalc::NATIVE_STATE_MISMATCH,
            ));
        }
        Ok(Self {
            native,
            previous: request.identities(),
            callbacks: BTreeMap::new(),
            decision: None,
            publication: None,
        })
    }
    /// Actual retained native result and producing receipt.
    #[must_use]
    pub fn native(&self) -> &StaticResponseSession {
        &self.native
    }
    /// Last successfully published original terminal decision, without executing any branch.
    #[must_use]
    pub fn decision(&self) -> Option<&SupportedDecision> {
        self.decision.as_deref()
    }
    /// Actual successfully bound callback output, without invoking its provider.
    #[must_use]
    pub fn callback(&self, branch: Branch) -> Option<&ExternalCallbackSession> {
        self.callbacks.get(&branch)
    }
    pub(crate) fn publication(&self) -> Option<&CompositePublication> {
        self.publication.as_ref()
    }
    fn inputs(
        &self,
        request: &CompositeRequest,
    ) -> Result<(StageIdentities, RecalcCapabilities), CompositeError> {
        use antecedent_core::reason_details::composite_recalc;
        if !decision_bounded(&request.decision_contract) {
            return Err(CompositeError::Request(composite_recalc::REQUEST_UNSUPPORTED));
        }
        request.native_program.validate().map_err(|e| CompositeError::Binding(Box::new(e)))?;
        // Any number of callback branches, at least one, each on its own branch: the number is
        // bounded by the memory limit that the sessions and the plan charge, and the decision
        // evaluation takes any number of inputs.
        let branches: std::collections::BTreeSet<_> =
            request.externals.iter().map(|e| e.branch).collect();
        if request.externals.is_empty() || branches.len() != request.externals.len() {
            return Err(CompositeError::Request(composite_recalc::REQUEST_UNSUPPORTED));
        }
        let expected_inputs: std::collections::BTreeSet<_> = std::iter::once("native".to_owned())
            .chain(request.externals.iter().map(|e| format!("external.{}", e.branch.ordinal())))
            .collect();
        if request.input_order.len() != expected_inputs.len()
            || request.input_order.iter().cloned().collect::<std::collections::BTreeSet<_>>()
                != expected_inputs
        {
            return Err(CompositeError::Request(composite_recalc::REQUEST_UNSUPPORTED));
        }
        let identity = request
            .decision_contract
            .identity()
            .map_err(|e| CompositeError::Binding(Box::new(e.to_refusal())))?;
        let requirement = request
            .decision_contract
            .source_requirement()
            .map_err(|e| CompositeError::Binding(Box::new(e.to_refusal())))?
            .ok_or(CompositeError::Request(
                antecedent_core::reason_details::external_recalc::QUANTITY_UNSUPPORTED,
            ))?;
        if requirement.check(&[SourceRepresentation::Mean]).is_err() {
            return Err(CompositeError::Request(
                antecedent_core::reason_details::external_recalc::QUANTITY_UNSUPPORTED,
            ));
        }
        let native_ctx = self
            .native
            .producing_context()
            .ok_or(CompositeError::Request(composite_recalc::NATIVE_STATE_MISMATCH))?;
        let native_plan = self.native.plan(&request.native, native_ctx);
        if matches!(native_plan.status(Stage::Identification), Some(StageStatus::Reused { .. })) {
            checked_native(&self.native, &request.native_program)?;
        }
        let mut ids = request.native.identities();
        for external in &request.externals {
            external
                .validate(&ExternalMetadataLimits::default())
                .map_err(|cause| CompositeError::External { branch: external.branch, cause })?;
            if external.program != request.native_program {
                return Err(CompositeError::Request(
                    antecedent_core::reason_details::external_recalc::CONTRACT_MISMATCH,
                ));
            }
            let empty = ExternalCallbackSession::new();
            let session = self.callbacks.get(&external.branch).unwrap_or(&empty);
            let (_, own, _) = session.plan_inputs(external, true);
            for stage in
                [Stage::ExternalStudy(external.branch), Stage::ProviderRequest(external.branch)]
            {
                ids.set(stage, own.own(stage));
            }
        }
        let utility = ids.own(Stage::Utility);
        let policy = Fields::new()
            .text(match request.support_policy.unsupported {
                UnsupportedActionPolicy::RequireAllActions => "require_all_actions",
                UnsupportedActionPolicy::CompareSupported => "compare_supported",
            })
            .text(request.support_policy.weakest_support.as_str())
            .into_bytes();
        let order = Fields::new().texts(&request.input_order).into_bytes();
        ids.set(
            Stage::Utility,
            StageIdentity::of(
                "composite.utility.v1",
                &[utility.as_bytes(), identity.as_bytes(), policy.as_slice(), order.as_slice()],
            ),
        );
        let terminal = terminal_fields(request);
        ids.set(
            Stage::Decision,
            StageIdentity::of(
                "composite.original_support_terminal.v2",
                &[
                    identity.as_bytes(),
                    policy.as_slice(),
                    order.as_slice(),
                    terminal.into_bytes().as_slice(),
                ],
            ),
        );
        Ok((
            ids,
            RecalcCapabilities {
                boundary: Boundary::InProcess,
                request: RequestSupport::OnGrid,
                retarget: RetargetSupport::NotDeclared,
            },
        ))
    }
    /// Plan the one shared workflow without invoking a provider or terminal engine.
    /// # Errors
    /// Original bounded scientific request refusal.
    pub fn plan(&self, request: &CompositeRequest) -> Result<RecalcPlan, CompositeError> {
        let (ids, cap) = self.inputs(request)?;
        Ok(RecalcPlan::plan(&self.previous, &ids, &cap))
    }
    /// Execute native refreshes, only changed callback branches, and the original terminal engine.
    /// # Errors
    /// Original native/callback/binding/decision refusal; scientific publication is transactional.
    pub fn execute(
        &mut self,
        request: &CompositeRequest,
        providers: &mut BTreeMap<Branch, &mut dyn ExternalMeanProvider>,
        ctx: &ExecutionContext,
    ) -> Result<CompositeOutcome, CompositeError> {
        let (_scoped, publication) = super::recalc_receipt::begin_recalc_publication(
            Some(ctx),
            crate::planner::lowered::ProgramCell::RecalculationComposite,
            "antecedent.recalc_composite.CompositeSession.execute",
        )
        .map_err(CompositeError::Native)?;
        if decision_text_bytes(&request.decision_contract)
            > antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx)
        {
            return Err(CompositeError::Request(DECISION_RESOURCE_DETAIL));
        }
        let (ids, cap) = self.inputs(request)?;
        let previous = self.previous.clone();
        let plan = RecalcPlan::plan(&previous, &ids, &cap);
        if !plan.is_executable() {
            return Err(CompositeError::Refused(Box::new(plan)));
        }
        let mut native = self.native.clone();
        let mut callbacks = self.callbacks.clone();
        let attempt = (|| -> Result<(RecalcReceipt, Arc<SupportedDecision>), CompositeError> {
            let mut recorder = ReceiptRecorder::charged_to(ctx);
            let native_out =
                execute_static_response_with_receipt(&mut native, &request.native, ctx)
                    .map_err(CompositeError::Native)?;
            add_receipt(&mut recorder, &native_out.receipt);
            // Native program identities are checked after any real refresh, before foreign work.
            let native_claim = checked_native(&native, &request.native_program)?;
            for external in &request.externals {
                let session = callbacks.entry(external.branch).or_default();
                if matches!(
                    plan.status(Stage::ProviderRequest(external.branch)),
                    Some(StageStatus::Recomputed { .. })
                ) {
                    session.force_recompute(external.branch);
                }
                let provider = providers
                    .get_mut(&external.branch)
                    .map(|provider| &mut **provider as &mut dyn ExternalMeanProvider);
                match session.execute(external, provider, ctx) {
                    Ok(out) => add_receipt(&mut recorder, &out.receipt),
                    Err(error) => {
                        return Err(CompositeError::External {
                            branch: external.branch,
                            cause: error,
                        });
                    }
                }
            }
            let decision =
                if matches!(plan.status(Stage::Decision), Some(StageStatus::Recomputed { .. })) {
                    let inputs = decision_inputs(&native, &native_claim, &callbacks, request, ctx)?;
                    let decision = evaluate_with_support(
                        &request.decision_contract,
                        &inputs,
                        &request.support_policy,
                    )
                    .map_err(|e| CompositeError::Binding(Box::new(e.to_refusal())))?;
                    recorder.record(Counter::Decision, 1);
                    Arc::new(decision)
                } else {
                    Arc::clone(self.decision.as_ref().ok_or(CompositeError::Request(
                        antecedent_core::reason_details::external_recalc::OUTPUT_UNAVAILABLE,
                    ))?)
                };
            let receipt =
                recorder.finish(&plan).map_err(|e| CompositeError::Receipt(e.to_string()))?;
            Ok((receipt, decision))
        })();
        let (receipt, decision) = match attempt {
            Ok(result) => result,
            Err(error) => {
                for (branch, attempted) in &callbacks {
                    self.callbacks.entry(*branch).or_default().absorb_attempts(attempted);
                }
                return Err(error);
            }
        };
        self.native = native;
        self.callbacks = callbacks;
        self.previous = ids.clone();
        self.decision = Some(Arc::clone(&decision));
        self.publication = Some(CompositePublication {
            receipt: receipt.clone(),
            previous: previous.clone(),
            requested: ids.clone(),
            capabilities: cap.clone(),
            input_order: request.input_order.clone(),
            branches: request.externals.iter().map(|e| e.branch).collect(),
        });
        publication.finish(Ok(CompositeOutcome {
            plan,
            receipt,
            decision,
            previous,
            requested: ids,
            capabilities: cap,
        }))
    }
}
fn checked_native(
    session: &StaticResponseSession,
    program: &ProgramBinding,
) -> Result<NativeResponseClaim, CompositeError> {
    let result = session.result().ok_or(CompositeError::Request(
        antecedent_core::reason_details::composite_recalc::NATIVE_STATE_MISMATCH,
    ))?;
    let contract = result.executed_contract.as_ref().ok_or(CompositeError::Request(
        antecedent_core::reason_details::composite_recalc::NATIVE_STATE_MISMATCH,
    ))?;
    if program.graph_id != format!("graph:{}", contract.identities.identification)
        || program.contract_id
            != antecedent_io::external_binding_wire::native_contract_identity(
                &program.graph_id,
                result
                    .response()
                    .ok_or(CompositeError::Request(
                        antecedent_core::reason_details::composite_recalc::NATIVE_STATE_MISMATCH,
                    ))?
                    .identification_status
                    .as_str(),
                None,
            )
            .map_err(|e| CompositeError::Receipt(format!("{e:?}")))?
    {
        return Err(CompositeError::Request(
            antecedent_core::reason_details::composite_recalc::NATIVE_STATE_MISMATCH,
        ));
    }
    let context = NativeResponseContext {
        program: program.clone(),
        snapshot_id: contract.identities.data_snapshot.to_hex(),
        rng_id: format!(
            "native:seed:{}",
            session
                .producing_context()
                .ok_or(CompositeError::Request(
                    antecedent_core::reason_details::composite_recalc::NATIVE_STATE_MISMATCH
                ))?
                .rng
                .master_seed()
        ),
        calibration: DistributionCalibration::PointOnly,
    };
    NativeResponseClaim::from_response(
        result.response().ok_or(CompositeError::Request(
            antecedent_core::reason_details::composite_recalc::NATIVE_STATE_MISMATCH,
        ))?,
        session.schema().ok_or(CompositeError::Request(
            antecedent_core::reason_details::composite_recalc::NATIVE_STATE_MISMATCH,
        ))?,
        &context,
    )
    .map_err(|e| CompositeError::Binding(Box::new(e)))
}
fn decision_inputs(
    native: &StaticResponseSession,
    claim: &NativeResponseClaim,
    callbacks: &BTreeMap<Branch, ExternalCallbackSession>,
    request: &CompositeRequest,
    ctx: &ExecutionContext,
) -> Result<Vec<DecisionInput>, CompositeError> {
    let requirement = request
        .decision_contract
        .source_requirement()
        .map_err(|e| CompositeError::Binding(Box::new(e.to_refusal())))?
        .ok_or(CompositeError::Request(
            antecedent_core::reason_details::external_recalc::QUANTITY_UNSUPPORTED,
        ))?;
    let native_input = claim
        .decision_source_in(&requirement, ctx)
        .map_err(|e| CompositeError::Binding(Box::new(e)))?;
    let NativeDecisionSource::Mean(source) = native_input.source else {
        return Err(CompositeError::Request(
            antecedent_core::reason_details::external_recalc::QUANTITY_UNSUPPORTED,
        ));
    };
    let proof = TrustEvidence::NativeExecution(NativeExecutionRecord {
        execution_id: native
            .producing_receipt()
            .ok_or(CompositeError::Request(
                antecedent_core::reason_details::composite_recalc::NATIVE_STATE_MISMATCH,
            ))?
            .identity()
            .to_hex(),
        provider_id: source.provider_id.clone(),
        snapshot_id: source.snapshot_id.clone(),
    });
    let mut inputs = vec![
        DecisionInput::from_mean_source(
            "native",
            source,
            &native_input.point_status,
            &proof,
            TrustRequirement::Unrestricted,
        )
        .map_err(|e| CompositeError::Binding(Box::new(e.to_refusal())))?,
    ];
    for external in &request.externals {
        let issued = callbacks[&external.branch].issued_claim().ok_or(CompositeError::Request(
            antecedent_core::reason_details::external_recalc::OUTPUT_UNAVAILABLE,
        ))?;
        let source = MeanSource {
            coordinates: issued.quantities().to_vec(),
            means: issued
                .values()
                .ok_or(CompositeError::Request(
                    antecedent_core::reason_details::external_recalc::INVALID_OUTPUT,
                ))?
                .to_vec(),
            provider_id: external.descriptor.identity.provider_id.clone(),
            snapshot_id: external.descriptor.identity.snapshot_id.clone(),
            causal_contract_id: external.program.contract_id.clone(),
            rng_id: format!("callback.seed:{}", external.seed),
            estimate: MeanEstimate::Frequentist,
        };
        let evidence = TrustEvidence::External(ExternalTrustState::ExternallyAttested {
            attestor: external.descriptor.identity.provider_id.clone(),
        });
        inputs.push(
            DecisionInput::from_mean_source(
                &format!("external.{}", external.branch.ordinal()),
                source,
                issued.point_status().ok_or(CompositeError::Request(
                    antecedent_core::reason_details::external_recalc::INVALID_OUTPUT,
                ))?,
                &evidence,
                TrustRequirement::Unrestricted,
            )
            .map_err(|e| CompositeError::Binding(Box::new(e.to_refusal())))?,
        );
    }
    inputs.sort_by_key(|input| request.input_order.iter().position(|id| id == input.id()));
    Ok(inputs)
}
fn add_receipt(recorder: &mut ReceiptRecorder, receipt: &RecalcReceipt) {
    for entry in receipt.entries() {
        let counter = if let Stage::ProviderRequest(branch) = entry.stage {
            Some(Counter::ExternalInvocation(branch))
        } else {
            None
        };
        let c = entry.counts;
        for (counter, count) in [
            (Counter::Identification, c.identifications),
            (Counter::FoldFit, c.fold_fits),
            (Counter::ModelFit, c.model_fits),
            (Counter::ScoreComputation, c.score_computations),
            (Counter::Reweight, c.reweights),
            (Counter::Decision, c.decisions),
            (Counter::FactorBuild, c.factor_builds),
            (Counter::ProgramCompilation, c.program_compilations),
            (Counter::ProviderBinding, c.provider_bindings),
            (Counter::FactorEvaluation, c.factor_evaluations),
            (Counter::Integration, c.integrations),
            (Counter::ProviderCall, c.provider_calls),
            (Counter::LawSummary, c.law_summaries),
            (Counter::PosteriorDraw, c.posterior_draws),
        ] {
            if count > 0 {
                recorder.record(counter, count);
            }
        }
        if let Some(counter) = counter {
            recorder.record(counter, c.external_invocations);
        }
    }
}

/// Detail of a combined request whose decision-contract text exceeds the artifact byte ceiling
/// of the execution context.
const DECISION_RESOURCE_DETAIL: &str =
    antecedent_core::reason_details::composite_recalc::DECISION_RESOURCE_LIMIT;

/// Bytes of identifier and unit text the decision contract carries.
fn decision_text_bytes(contract: &DecisionContract) -> usize {
    contract
        .actions
        .iter()
        .map(|action| {
            action
                .inputs
                .iter()
                .map(super::recalc_external::quantity_text_bytes)
                .fold(action.id.len(), usize::saturating_add)
        })
        .fold(
            contract.utility_units.len().saturating_add(contract.target_population.len()),
            usize::saturating_add,
        )
}

/// Deepest utility expression the evaluators, which recurse on the expression, admit.
const MAX_UTILITY_DEPTH: usize = 64;

fn decision_bounded(contract: &DecisionContract) -> bool {
    use antecedent_design::decision_contract::UtilityExpr;
    // Action and input counts and the size of a utility expression are not bounded here: the
    // work is linear in them and the caller owns that budget. Expression depth is bounded
    // because the evaluators recurse on it.
    // The text of the contract is bounded by the artifact byte ceiling of the execution context
    // (`decision_text_bytes`), not by a length here.
    if !contract.constraints.is_empty() {
        return false;
    }
    for action in &contract.actions {
        if action.inputs.iter().any(|q| {
            !super::recalc_external::quantity_bounded(q, &ExternalMetadataLimits::default())
        }) {
            return false;
        }
        let mut stack = vec![(&action.utility, 0_usize)];
        while let Some((expr, depth)) = stack.pop() {
            if depth >= MAX_UTILITY_DEPTH {
                return false;
            }
            match expr {
                UtilityExpr::Const(value) => {
                    if !value.is_finite() {
                        return false;
                    }
                }
                UtilityExpr::Input(_) => {}
                UtilityExpr::Neg(inner) => stack.push((inner, depth + 1)),
                UtilityExpr::Add(a, b)
                | UtilityExpr::Sub(a, b)
                | UtilityExpr::Mul(a, b)
                | UtilityExpr::Min(a, b)
                | UtilityExpr::Max(a, b) => {
                    stack.push((a, depth + 1));
                    stack.push((b, depth + 1));
                }
            }
        }
    }
    true
}

fn terminal_fields(request: &CompositeRequest) -> Fields {
    // The terminal decision is identified by everything its inputs were supported under:
    // the contract, the support policy and input order, the native program binding, and
    // for every callback branch its provider, snapshot, program, seed, the trust
    // requirement and attestation it enters under, and its (point-only) calibration. A
    // change in any of them is a change of the decision, never a reuse.
    let mut externals: Vec<&ExternalCallbackRequest> = request.externals.iter().collect();
    externals.sort_by_key(|e| e.branch.ordinal());
    let mut terminal = Fields::new()
        .text(&request.native_program.graph_id)
        .text(&request.native_program.contract_id)
        .text("native.trust:unrestricted")
        .text("native.calibration:point_only");
    for external in &externals {
        let identity = &external.descriptor.identity;
        terminal = terminal
            .word(u64::from(external.branch.ordinal()))
            .text(&identity.provider_id)
            .text(&identity.snapshot_id)
            .text(&external.program.contract_id)
            .word(external.seed)
            .text("external.trust:unrestricted:externally_attested")
            .text("external.calibration:point_only");
    }
    terminal
}
