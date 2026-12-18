//! Exact-law modality of the retained common prepared-study lifecycle.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
use super::{PreparedStudy, StudyBuilder};
use antecedent_contract::{
    AssumptionSlot, IdentificationSlot, ObligationKind, ObligationRecord, ObligationScope,
    ReasoningView, SlotAvailability, SupportSlot,
};
use antecedent_core::{
    AssumptionSource, AssumptionStatus, ExecutionContext, IdentificationStatus, IdentityDomain,
    NodeRef, TheoremScope, VariableId,
};
use antecedent_expr::{
    Assignment, ExactDistribution, ExactEvaluationLimits, ExactEvaluationPlan, ExactTransportData,
};
use antecedent_graph::SelectionDiagram;
use antecedent_identify::{BoundTransportFunctional, ClassicalTransportQuery, SidLimits};
use antecedent_io::{
    IoError, exact_law_wire::ExactLawWire, query_wire::ValueWire,
    transport_catalog_wire::EvidenceCatalogWire, transport_proof::TransportProofWire,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use super::transport_common::{
    GraphFields, assignments, digest, err, law_wires, ordered_laws, rebind_snapshots,
    rebuild_checked_proof, requirements,
};
use crate::analysis::supplied_identity::{Canonical, Declaration, Wire};
use crate::analysis::supplied_terminal::{enter_family, enter_family_dispatch};
use crate::planner::lowered::ProgramCell;
use crate::support::unit::UnitId;

const EXACT_LAW: UnitId = UnitId::new("structural.exact_law_transport");
pub(crate) const EXACT_TRANSPORT_FORMAT: &str = "antecedent.exact_transport.v2";

/// Distinct identity layers for a prepared exact-law study.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExactStudyIdentities {
    /// Concrete target query and intervention assignments.
    pub target: String,
    /// Frozen observation/evidence schema.
    pub observation: String,
    /// Exact numerical settings; no statistical uncertainty commitment.
    pub inference_binding: String,
    /// Graph, selections, theoretical query and evidence contract.
    pub identification: String,
    /// Checked expression and local premises.
    pub identification_product: String,
    /// Concrete target assignments and certified functional.
    pub program: String,
    /// Immutable supplied law contents and declared snapshot identities.
    pub snapshot: String,
    /// Program, snapshot and numerical execution settings.
    pub execution: String,
}

/// Native retained exact-law state. No mutable display object is execution authority.
#[derive(Clone, Debug)]
pub struct ExactPreparedState {
    // The checked proof inputs and compiled plan are immutable and shared by every
    // handle derived from one grid or branch, so they are held behind `Arc`.
    diagram: Arc<SelectionDiagram>,
    functional: Arc<BoundTransportFunctional>,
    data: ExactTransportData,
    request: Assignment,
    limits: ExactEvaluationLimits,
    plan: Arc<ExactEvaluationPlan>,
    identities: ExactStudyIdentities,
    shape: String,
    legacy_law_identity: bool,
    pub(super) provider_retention: Vec<std::sync::Arc<antecedent_core::execution::AdmissionLease>>,
}

/// Exact execution result, without a sampled-data estimate or fabricated uncertainty.
#[derive(Clone, Debug)]
pub struct ExactStudyResult {
    distribution: ExactDistribution,
    identities: ExactStudyIdentities,
    reasoning: ReasoningView,
    publisher: Option<UnitId>,
}
impl ExactStudyResult {
    /// Complete target law, including supplied-law zero atoms.
    #[must_use]
    pub const fn distribution(&self) -> &ExactDistribution {
        &self.distribution
    }
    /// Executed identity layers.
    #[must_use]
    pub const fn identities(&self) -> &ExactStudyIdentities {
        &self.identities
    }
    /// All four reasoning slots, including explicitly unavailable sampling uncertainty.
    #[must_use]
    pub const fn reasoning(&self) -> &ReasoningView {
        &self.reasoning
    }

    /// Publisher of a live standalone result. Replay retains the scientific values.
    #[doc(hidden)]
    #[must_use]
    pub fn publication_unit(&self) -> Option<&'static str> {
        self.publisher.map(UnitId::as_str)
    }
}

/// One required distribution leaf in the certified bound expression.
#[derive(Clone, Debug)]
pub struct ExactFactorRequirement {
    /// Original expression coordinate.
    pub expression: antecedent_expr::ExprId,
    /// Population and regime.
    pub binding: antecedent_expr::LeafBinding,
    /// Measured outcome axes.
    pub variables: Vec<VariableId>,
    /// Conditioning axes, with assignment-level support checked on execution.
    pub conditioned_on: Vec<VariableId>,
    /// Required intervention coordinates.
    pub interventions: Vec<VariableId>,
}
/// Metadata-only inspection of exact prepared authority.
#[derive(Clone, Debug)]
pub struct ExactStudyInspection {
    /// Identity layers; no callbacks or evaluation are performed.
    pub identities: ExactStudyIdentities,
    /// Provider-bound formula, separate from its original certified expression.
    pub formula: String,
    /// Required population/regime leaves.
    pub factors: Vec<ExactFactorRequirement>,
    /// Available population, regime and immutable provider snapshot identities.
    pub bindings: Vec<(String, u32, String)>,
    /// Four typed reasoning slots.
    pub reasoning: ReasoningView,
    /// Durable inspect token for the paired classical-complete and catalog-search scopes.
    pub theorem_scope: &'static str,
    /// Classical single-source family actually executed (Figure-5 recursion).
    pub classical_scope: TheoremScope,
    /// Bounded catalog search. Sound and incomplete.
    pub catalog_scope: TheoremScope,
}

impl StudyBuilder {
    /// Prepare the exact-law data modality using a checked native identification.
    /// The returned common handle retains graph, query, evidence and providers.
    ///
    /// # Errors
    /// Changed proof inputs, incompatible provider contract, or exceeded budget.
    pub fn exact_transport(
        diagram: SelectionDiagram,
        functional: BoundTransportFunctional,
        data: ExactTransportData,
        request: Assignment,
        limits: ExactEvaluationLimits,
        ctx: &ExecutionContext,
    ) -> Result<PreparedStudy<ExactPreparedState>, IoError> {
        antecedent_identify::verify_classical_transport(
            &diagram,
            functional.derivation().query(),
            functional.derivation(),
            SidLimits::default(),
            ctx,
        )
        .map_err(err)?;
        PreparedStudy::<ExactPreparedState>::build(diagram, functional, data, request, limits, ctx)
    }
}

// Preserve the pre-T6 wire field order when checking historical identities.
#[derive(Serialize)]
struct LegacyLawIdentity<'a> {
    population: &'a str,
    regime: u32,
    interventions: &'a [(u32, ValueWire)],
    axes: &'a [(u32, Vec<ValueWire>)],
    probabilities: &'a [f64],
    snapshot: &'a str,
    absolute_tolerance: f64,
    relative_tolerance: f64,
}
fn law_digest(
    domain: IdentityDomain,
    laws: &[ExactLawWire],
    legacy: bool,
) -> Result<String, IoError> {
    if legacy {
        let records: Vec<_> = laws
            .iter()
            .map(|law| LegacyLawIdentity {
                population: &law.population,
                regime: law.regime,
                interventions: &law.interventions,
                axes: &law.axes,
                probabilities: &law.probabilities,
                snapshot: &law.snapshot,
                absolute_tolerance: law.absolute_tolerance,
                relative_tolerance: law.relative_tolerance,
            })
            .collect();
        digest(domain, &records)
    } else {
        digest(domain, &laws)
    }
}
fn shape(data: &ExactTransportData, legacy: bool) -> Result<String, IoError> {
    let mut laws = ordered_laws(data.laws().iter().map(ExactLawWire::metadata))?;
    for law in &mut laws {
        law.probabilities.clear();
        law.snapshot.clear();
        law.origin.clear();
        law.absolute_tolerance = 0.0;
        law.relative_tolerance = 0.0;
        // Construction refuses a repeated axis variable, so the key is unique.
        law.axes = antecedent_core::canonical_order::by_unique_key(
            std::mem::take(&mut law.axes),
            |(variable, _)| *variable,
        )
        .map_err(|_| err("a law repeats an axis variable"))?;
        for (_, values) in &mut law.axes {
            let keyed = values
                .iter()
                .cloned()
                .map(|value| Ok((antecedent_io::to_cbor(&value)?, value)))
                .collect::<Result<Vec<_>, IoError>>()?;
            // Levels are distinct, and equal bytes are the same level.
            let keyed =
                antecedent_core::canonical_order::by_unique_key(keyed, |(bytes, _)| bytes.clone())
                    .map_err(|_| err("an axis repeats a level"))?;
            *values = keyed.into_iter().map(|(_, value)| value).collect();
        }
    }
    law_digest(IdentityDomain::Observation, &laws, legacy)
}
impl PreparedStudy<ExactPreparedState> {
    fn build(
        diagram: SelectionDiagram,
        functional: BoundTransportFunctional,
        data: ExactTransportData,
        request: Assignment,
        limits: ExactEvaluationLimits,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        Self::build_with_identity(
            Arc::new(diagram),
            Arc::new(functional),
            data,
            request,
            limits,
            ctx,
            false,
        )
    }
    // Identity encoding is retained independently of numerical execution settings.
    fn build_with_identity(
        diagram: Arc<SelectionDiagram>,
        functional: Arc<BoundTransportFunctional>,
        data: ExactTransportData,
        request: Assignment,
        limits: ExactEvaluationLimits,
        ctx: &ExecutionContext,
        legacy_law_identity: bool,
    ) -> Result<Self, IoError> {
        if data.laws().iter().any(|law| law.origin() != antecedent_expr::LawOrigin::SuppliedExact) {
            return Err(err("empirical laws require the statistical transport modality"));
        }
        let identity_bytes = data
            .laws()
            .iter()
            .try_fold(0usize, |bytes, law| {
                bytes.checked_add(law.probabilities().len().checked_mul(32)?)
            })
            .ok_or_else(|| err("exact identity memory overflow"))?;
        if ctx
            .memory_limit_bytes()
            .is_some_and(|limit| u64::try_from(identity_bytes).map_or(true, |bytes| bytes > limit))
        {
            return Err(err("exact identity memory budget exceeded"));
        }
        let plan = antecedent_estimate::prepare_exact_transport(
            &functional,
            data.clone(),
            request.clone(),
            limits,
            ctx,
        )
        .map_err(err)?;
        Self::from_checked_plan(
            diagram,
            functional,
            data,
            request,
            limits,
            Arc::new(plan),
            legacy_law_identity,
        )
    }

    // Only the facade calls this after graph verification and compilation against these inputs.
    pub(super) fn from_checked_plan(
        diagram: Arc<SelectionDiagram>,
        functional: Arc<BoundTransportFunctional>,
        data: ExactTransportData,
        request: Assignment,
        limits: ExactEvaluationLimits,
        plan: Arc<ExactEvaluationPlan>,
        legacy_law_identity: bool,
    ) -> Result<Self, IoError> {
        let proof = TransportProofWire::from_checked(functional.derivation())?;
        let catalog = functional.catalog().canonicalized().map_err(err)?;
        let mut contract = EvidenceCatalogWire::from_catalog(&catalog);
        contract.bindings.clear();
        let shape = shape(&data, legacy_law_identity)?;
        let target = digest(
            IdentityDomain::Target,
            &(
                &proof.proof.outcomes,
                &proof.proof.treatments,
                &proof.proof.target,
                assignments(&request),
            ),
        )?;
        let observation = digest(IdentityDomain::Observation, &(&contract, &shape))?;
        let inference_binding = digest(
            IdentityDomain::InferenceBinding,
            &("exact_law_no_sampling_uncertainty", limits.operations, limits.depth),
        )?;
        let identification = digest(
            IdentityDomain::Identification,
            &(
                &proof.proof.graph_signature,
                &proof.proof.outcomes,
                &proof.proof.treatments,
                &proof.proof.source,
                &proof.proof.target,
                &proof.proof.evidence_setting,
                &observation,
            ),
        )?;
        let identification = if proof.proof.sources.is_empty() {
            identification
        } else {
            digest(IdentityDomain::Identification, &(&identification, &proof.proof.sources))?
        };
        let identification_product = digest(IdentityDomain::IdentificationProduct, &proof)?;
        let program = digest(
            IdentityDomain::Program,
            &(
                &identification,
                &identification_product,
                &target,
                antecedent_io::expr_wire::expr_arena_to_wire(functional.arena())?,
                functional.root().raw(),
            ),
        )?;
        let snapshot =
            law_digest(IdentityDomain::DataSnapshot, &law_wires(&data)?, legacy_law_identity)?;
        let execution =
            digest(IdentityDomain::Execution, &(&program, &snapshot, &inference_binding))?;
        Ok(Self {
            state: ExactPreparedState {
                diagram,
                functional,
                data,
                request,
                limits,
                plan,
                identities: ExactStudyIdentities {
                    target,
                    observation,
                    inference_binding,
                    identification,
                    identification_product,
                    program,
                    snapshot,
                    execution,
                },
                shape,
                legacy_law_identity,
                provider_retention: Vec::new(),
            },
        })
    }
    /// Frozen provider contract.
    #[must_use]
    pub fn evidence_catalog(&self) -> &antecedent_core::EvidenceCatalog {
        self.state.functional.catalog()
    }
    /// Frozen selection diagram.
    #[must_use]
    pub fn diagram(&self) -> &SelectionDiagram {
        &self.state.diagram
    }
    /// Consumed derivation rules.
    #[must_use]
    pub fn rules(&self) -> Vec<&'static str> {
        self.state.functional.derivation().rules()
    }
    /// Frozen query; edits require preparation again.
    #[must_use]
    pub fn query(&self) -> &ClassicalTransportQuery {
        self.state.functional.derivation().query()
    }
    /// Inspect metadata only, with support checks marked execution-specific.
    #[must_use]
    pub fn inspect(&self) -> ExactStudyInspection {
        ExactStudyInspection {
            identities: self.state.identities.clone(),
            formula: self.state.functional.arena().pretty(self.state.functional.root()),
            factors: requirements(&self.state.functional),
            bindings: self
                .state
                .data
                .laws()
                .iter()
                .map(|law| {
                    (law.population().into(), law.regime().raw(), law.snapshot_identity().into())
                })
                .collect(),
            reasoning: Self::reasoning(false),
            theorem_scope: if self.state.functional.derivation().sources().is_empty() {
                TheoremScope::exact_law_inspect_label()
            } else {
                "classical_meta_all_source_experiments_v1; finite_catalog_search_bounded"
            },
            classical_scope: self.state.functional.derivation().theorem_scope(),
            catalog_scope: TheoremScope::finite_catalog_search(),
        }
    }

    /// Evaluate a declared one-factor mechanism sensitivity analysis against this
    /// prepared study's checked graph, query, and catalog bindings.
    ///
    /// # Errors
    /// The fixed-graph route refuses unsupported graphs, stale proofs or snapshots,
    /// incomplete categorical strata, and invalid kernel probabilities.
    pub fn mechanism_sensitivity(
        &self,
        spec: &antecedent_validate::FixedGraphMechanismSensitivitySpec,
        ctx: &ExecutionContext,
    ) -> Result<
        antecedent_validate::FixedGraphMechanismSensitivityResult,
        antecedent_validate::FixedGraphSensitivityError,
    > {
        let (scoped, publication) = enter_family_dispatch(
            ctx,
            ProgramCell::FixedGraphOutcomeKernelSensitivity,
            "PreparedStudy<ExactPreparedState>::mechanism_sensitivity",
            mechanism_sensitivity_question(&self.state.identities, spec),
        )?;
        publication.finish(antecedent_validate::fixed_graph_mechanism_sensitivity(
            &self.state.diagram,
            self.state.functional.derivation().query(),
            &self.state.functional,
            spec,
            &scoped,
        ))
    }

    /// Evaluate one-factor outcome-kernel sensitivity restricted to a single
    /// treatment-level slice while holding the other arm fixed.
    /// # Errors
    /// Returns a [`antecedent_validate::FixedGraphSensitivityError`] when the checked derivation, graph,
    /// selected treatment level, or mechanism spec is rejected.
    pub fn mechanism_sensitivity_at_treatment_level(
        &self,
        spec: &antecedent_validate::FixedGraphMechanismSensitivitySpec,
        treatment_level: usize,
        ctx: &ExecutionContext,
    ) -> Result<
        antecedent_validate::FixedGraphMechanismSensitivityResult,
        antecedent_validate::FixedGraphSensitivityError,
    > {
        let (scoped, publication) = enter_family_dispatch(
            ctx,
            ProgramCell::FixedGraphTreatmentLevelKernelSensitivity,
            "PreparedStudy<ExactPreparedState>::mechanism_sensitivity_at_treatment_level",
            treatment_level_question(&self.state.identities, spec, treatment_level),
        )?;
        publication.finish(antecedent_validate::fixed_graph_treatment_level_sensitivity(
            &self.state.diagram,
            self.state.functional.derivation().query(),
            &self.state.functional,
            spec,
            treatment_level,
            &scoped,
        ))
    }

    /// Evaluate bounded contamination of an isolated root mechanism that is a
    /// non-treatment parent of the outcome.
    /// # Errors
    /// Returns a [`antecedent_validate::FixedGraphSensitivityError`] when the checked derivation, graph,
    /// or the selected root mechanism is rejected.
    pub fn mechanism_sensitivity_root_mechanism(
        &self,
        spec: &antecedent_validate::FixedGraphMechanismSensitivitySpec,
        mechanism: antecedent_core::VariableId,
        ctx: &ExecutionContext,
    ) -> Result<
        antecedent_validate::FixedGraphRootMechanismSensitivityResult,
        antecedent_validate::FixedGraphSensitivityError,
    > {
        let (scoped, publication) = enter_family_dispatch(
            ctx,
            ProgramCell::FixedGraphRootMechanismSensitivity,
            "PreparedStudy<ExactPreparedState>::mechanism_sensitivity_root_mechanism",
            mechanism_question(
                "antecedent.sensitivity.fixed_graph.root_mechanism.v2",
                &self.state.identities,
                spec,
                mechanism,
            ),
        )?;
        publication.finish(antecedent_validate::fixed_graph_root_mechanism_sensitivity(
            &self.state.diagram,
            self.state.functional.derivation().query(),
            &self.state.functional,
            spec,
            mechanism,
            &scoped,
        ))
    }

    /// Evaluate bounded contamination of a checked categorical conditional
    /// mechanism among the outcome's non-treatment parents.
    /// # Errors
    /// Returns a [`antecedent_validate::FixedGraphSensitivityError`] when the checked derivation, graph,
    /// or the selected conditional mechanism is rejected.
    pub fn mechanism_sensitivity_conditional_mechanism(
        &self,
        spec: &antecedent_validate::FixedGraphMechanismSensitivitySpec,
        mechanism: antecedent_core::VariableId,
        ctx: &ExecutionContext,
    ) -> Result<
        antecedent_validate::FixedGraphConditionalMechanismSensitivityResult,
        antecedent_validate::FixedGraphSensitivityError,
    > {
        let (scoped, publication) = enter_family_dispatch(
            ctx,
            ProgramCell::FixedGraphConditionalMechanismSensitivity,
            "PreparedStudy<ExactPreparedState>::mechanism_sensitivity_conditional_mechanism",
            mechanism_question(
                "antecedent.sensitivity.fixed_graph.conditional_mechanism.v2",
                &self.state.identities,
                spec,
                mechanism,
            ),
        )?;
        publication.finish(antecedent_validate::fixed_graph_conditional_mechanism_sensitivity(
            &self.state.diagram,
            self.state.functional.derivation().query(),
            &self.state.functional,
            spec,
            mechanism,
            &scoped,
        ))
    }

    fn reasoning(evaluated: bool) -> ReasoningView {
        ReasoningView::new(
            SlotAvailability::Available(IdentificationSlot::identified_singleton(
                IdentificationStatus::NonparametricallyIdentified,
            )),
            SlotAvailability::Available(SupportSlot::new(
                "stage_contract",
                Some(Arc::from("structural.exact_law_transport")),
                if evaluated {
                    SlotAvailability::Available(Arc::from("exact_factor_support_checked"))
                } else {
                    SlotAvailability::unavailable("execution_specific")
                },
            )),
            SlotAvailability::unavailable("exact_supplied_law_no_sampling_uncertainty"),
            SlotAvailability::Available(AssumptionSlot::new(vec![ObligationRecord::new(
                "transport.selection_diagram",
                ObligationScope::Program,
                AssumptionSource::UserDeclared,
                ObligationKind::Uncheckable,
                AssumptionStatus::Untestable,
                "Accepted causal graph, mechanism selections, and exact supplied laws describe the declared populations.",
            )])),
        )
    }
    /// Execute the frozen physical plan. The request identity rejects stale UI clicks.
    ///
    /// # Errors
    /// Stale execution identity, support failure, cancellation, or resource exhaustion.
    pub fn estimate_checked(
        &self,
        execution: &str,
        ctx: &ExecutionContext,
    ) -> Result<ExactStudyResult, IoError> {
        if execution != self.state.identities.execution {
            return Err(err("transport.stale_request"));
        }
        self.estimate_retained(ctx)
    }
    /// Estimate using retained exact laws and the already compiled physical plan.
    ///
    /// # Errors
    /// Located support or numerical failure, cancellation, or exhausted budget.
    pub fn estimate(&self, ctx: &ExecutionContext) -> Result<ExactStudyResult, IoError> {
        self.estimate_retained(ctx)
    }
    /// Execute retained providers without re-identification or re-preparation.
    ///
    /// # Errors
    /// Support failure, cancellation, or resource exhaustion. No partial result escapes.
    pub fn estimate_retained(&self, ctx: &ExecutionContext) -> Result<ExactStudyResult, IoError> {
        let (scoped, publication) = enter_family(
            ctx,
            ProgramCell::ExactLawTransport,
            "PreparedStudy<ExactPreparedState>::estimate_retained",
            exact_law_question(&self.state.identities, &self.state.request, self.state.limits),
        )
        .map_err(|error| IoError::Refused {
            code: error.code(),
            message: error.message().to_owned(),
        })?;
        publication.finish(self.evaluate_retained(&scoped).map(|mut result| {
            result.publisher = Some(EXACT_LAW);
            result
        }))
    }

    fn evaluate_retained(&self, ctx: &ExecutionContext) -> Result<ExactStudyResult, IoError> {
        for retention in &self.state.provider_retention {
            retention.observe_current();
        }
        Ok(self.result_from_evaluation(self.state.plan.evaluate(ctx).map_err(err)?))
    }
    /// Wrap a distribution already produced by this handle's own plan, so a caller that
    /// evaluated the plan for eligibility does not evaluate it a second time.
    pub(super) fn result_from_evaluation(
        &self,
        distribution: ExactDistribution,
    ) -> ExactStudyResult {
        ExactStudyResult {
            distribution,
            identities: self.state.identities.clone(),
            reasoning: Self::reasoning(true),
            publisher: None,
        }
    }
    /// Preview using the common transformation/invalidation contract.
    ///
    /// # Errors
    /// Invalid retained identity (never manufactured from editable displays).
    pub fn preview_transform(
        &self,
        intent: antecedent_contract::TransformIntent,
    ) -> Result<antecedent_contract::TransformationReport, IoError> {
        preview_transform_report(&self.state.identities, intent, "exact")
    }
    /// Metadata-only replacement preview: a different evidence shape requires preparation.
    ///
    /// # Errors
    /// Identity encoding failure.
    pub fn preview_snapshot(&self, data: &ExactTransportData) -> Result<bool, IoError> {
        Ok(data.laws().iter().all(|law| law.origin() == antecedent_expr::LawOrigin::SuppliedExact)
            && shape(data, self.state.legacy_law_identity)? == self.state.shape)
    }
    fn replacement(
        &self,
        data: ExactTransportData,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        if !self.preview_snapshot(&data)? {
            return Err(err(antecedent_core::reason_details::transport::REPREPARE_REQUIRED));
        }
        let catalog = rebind_snapshots(self.state.functional.catalog(), |regime| {
            data.laws()
                .iter()
                .filter(|law| law.regime() == regime)
                .map(antecedent_expr::ExactDiscreteLaw::snapshot_identity)
                .collect()
        })?;
        let functional = self.state.functional.derivation().bind_catalog(&catalog).map_err(err)?;
        Self::build_with_identity(
            Arc::clone(&self.state.diagram),
            Arc::new(functional),
            data,
            self.state.request.clone(),
            self.state.limits,
            ctx,
            self.state.legacy_law_identity,
        )
    }
    /// Branch onto a compatible supplied-law snapshot without executing the target.
    ///
    /// # Errors
    /// Changed provider shape, invalid bindings, cancellation or resource refusal.
    pub fn bind_snapshot(
        &self,
        data: ExactTransportData,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        self.replacement(data, ctx)
    }

    /// Recompile physical evaluation under the current caller, without identifying or evaluating.
    /// Exact supplied laws do not use a random stream.
    /// # Errors
    /// Cancellation, admission or exact-plan compilation refusal.
    pub fn requote_execution(&self, ctx: &ExecutionContext) -> Result<Self, IoError> {
        self.rebind_assignment(self.state.request.clone(), ctx)
    }

    /// Rebind target assignment over the retained checked proof and immutable exact laws.
    /// This compiles the evaluator but performs no target evaluation.
    ///
    /// # Errors
    /// Invalid target, provider support, cancellation or numerical-resource refusal.
    pub fn rebind_assignment(
        &self,
        request: Assignment,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        let mut branch = Self::build_with_identity(
            self.state.diagram.clone(),
            self.state.functional.clone(),
            self.state.data.clone(),
            request,
            self.state.limits,
            ctx,
            self.state.legacy_law_identity,
        )?;
        branch.state.provider_retention.clone_from(&self.state.provider_retention);
        Ok(branch)
    }

    /// Replace compatible snapshots, invalidating all earlier execution claims.
    /// Reuses the checked derivation. Failure preserves the current handle.
    ///
    /// # Errors
    /// Changed evidence shape, missing providers or exceeded preflight budget.
    pub fn replace_snapshot(
        &mut self,
        data: ExactTransportData,
        ctx: &ExecutionContext,
    ) -> Result<(), IoError> {
        let candidate = self.replacement(data, ctx)?;
        *self = candidate;
        Ok(())
    }
    /// Explicit atomic refresh: execute a candidate before publishing its state.
    ///
    /// # Errors
    /// Failed preparation/evaluation leaves the previous valid state intact.
    pub fn refresh(
        &mut self,
        data: ExactTransportData,
        ctx: &ExecutionContext,
    ) -> Result<ExactStudyResult, IoError> {
        let candidate = self.replacement(data, ctx)?;
        let result = candidate.estimate_retained(ctx)?;
        *self = candidate;
        Ok(result)
    }
}

/// The transform-preview shared by the exact and statistical study handles: the
/// eight retained identities become a [`TransformationReport`], refused on the
/// handle for any intent beyond display / compatible-data replacement. `handle`
/// names the study kind in the refusal message (`"exact"` / `"statistical"`).
pub(crate) fn preview_transform_report(
    ids: &ExactStudyIdentities,
    intent: antecedent_contract::TransformIntent,
    handle: &str,
) -> Result<antecedent_contract::TransformationReport, IoError> {
    use antecedent_core::{IdentityRef, SemanticDigest};
    let inputs = [
        (IdentityDomain::Target, &ids.target),
        (IdentityDomain::Identification, &ids.identification),
        (IdentityDomain::IdentificationProduct, &ids.identification_product),
        (IdentityDomain::Observation, &ids.observation),
        (IdentityDomain::Program, &ids.program),
        (IdentityDomain::InferenceBinding, &ids.inference_binding),
        (IdentityDomain::DataSnapshot, &ids.snapshot),
        (IdentityDomain::Execution, &ids.execution),
    ]
    .into_iter()
    .map(|(domain, value)| {
        Ok(IdentityRef::new(
            domain,
            SemanticDigest::from_bytes(antecedent_io::external_estimate::parse_digest_hex(value)?),
        ))
    })
    .collect::<Result<Vec<_>, IoError>>()?;
    Ok(handle_preview(
        intent,
        inputs,
        format!(
            "{}: {handle} structural or execution contract changed",
            antecedent_core::reason_details::transport::REPREPARE_REQUIRED
        ),
    ))
}

/// The transformation report a prepared handle previews for `intent` over its retained
/// `inputs`: the intent's own layer effects and no obligation of its own, refused on the
/// handle (with `refusal`) for any intent beyond display or compatible-data replacement.
pub(crate) fn handle_preview(
    intent: antecedent_contract::TransformIntent,
    inputs: Vec<antecedent_core::IdentityRef>,
    refusal: String,
) -> antecedent_contract::TransformationReport {
    use antecedent_contract::{TransformIntent, TransformationReport};
    let report = TransformationReport::new(
        intent,
        inputs,
        antecedent_contract::intent_effects(intent).iter().cloned(),
        Vec::new(),
    );
    if matches!(
        intent,
        TransformIntent::DisplayPrecision
            | TransformIntent::FilterDisplay
            | TransformIntent::CompatibleDataReplace
    ) {
        report
    } else {
        report.refused_on_handle(refusal)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct ExactFactorSupportWire {
    expression: u32,
    assignment: Vec<(u32, ValueWire)>,
    status: String,
    denominator: Option<f64>,
}
fn support_wire(result: &ExactStudyResult) -> Vec<ExactFactorSupportWire> {
    result
        .distribution
        .support
        .iter()
        .map(|record| ExactFactorSupportWire {
            expression: record.expression.raw(),
            assignment: record
                .assignment
                .iter()
                .map(|(v, x)| (v.raw(), ValueWire::from_value(x)))
                .collect(),
            status: record.status.into(),
            denominator: record.denominator,
        })
        .collect()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExactExecutionWire {
    format: String,
    nodes: Vec<u32>,
    directed: Vec<(u32, u32)>,
    bidirected: Vec<(u32, u32)>,
    selections: Vec<u32>,
    /// Variable name of every graph coordinate, or empty.
    variable_names: Vec<String>,
    proof: TransportProofWire,
    catalog: EvidenceCatalogWire,
    laws: Vec<ExactLawWire>,
    request: Vec<(u32, ValueWire)>,
    operations: usize,
    depth: usize,
    identities: ExactStudyIdentities,
    atoms: Vec<Vec<ValueWire>>,
    probabilities: Vec<f64>,
    reasoning: antecedent_io::ReasoningSectionWire,
    support: Vec<ExactFactorSupportWire>,
}
impl PreparedStudy<ExactPreparedState> {
    /// Export checked proof, providers, identities and all four reasoning slots.
    /// The result must belong to the current immutable snapshot and request.
    ///
    /// # Errors
    /// Stale/substituted result, unsupported coordinates, or encoding failure.
    pub fn export(&self, result: &ExactStudyResult) -> Result<Vec<u8>, IoError> {
        self.export_named(result, &[])
    }

    /// [`Self::export`] carrying the variable name of every graph coordinate, so a consumer
    /// can refuse a relabelled outer frame.
    ///
    /// # Errors
    /// As [`Self::export`], and a name list that is not one unique non-empty name per node.
    pub fn export_named(
        &self,
        result: &ExactStudyResult,
        variable_names: &[String],
    ) -> Result<Vec<u8>, IoError> {
        check_variable_names_shape(variable_names, self.state.diagram.causal_graph().node_count())?;
        if result.identities != self.state.identities {
            return Err(err("transport.stale_result"));
        }
        let graph = self.state.diagram.causal_graph();
        let edges = antecedent_io::admg_to_wire(graph)?;
        let nodes = graph
            .nodes()
            .iter()
            .map(|node| match node {
                NodeRef::Static(v) => Ok(v.raw()),
                _ => Err(err("transport requires static coordinates")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let family = antecedent_io::to_cbor(&ExactExecutionWire {
            format: EXACT_TRANSPORT_FORMAT.into(),
            nodes,
            directed: edges.directed,
            bidirected: edges.bidirected,
            selections: self.state.diagram.selection_targets().iter().map(|v| v.raw()).collect(),
            variable_names: variable_names.to_vec(),
            proof: TransportProofWire::from_checked(self.state.functional.derivation())?,
            catalog: EvidenceCatalogWire::from_catalog(self.state.functional.catalog()),
            laws: {
                let mut laws = law_wires(&self.state.data)?;
                if self.state.legacy_law_identity {
                    for law in &mut laws {
                        law.origin.clear();
                    }
                }
                laws
            },
            request: assignments(&self.state.request),
            operations: self.state.limits.operations,
            depth: self.state.limits.depth,
            identities: self.state.identities.clone(),
            atoms: result
                .distribution
                .atoms
                .iter()
                .map(|row| row.iter().map(ValueWire::from_value).collect())
                .collect(),
            probabilities: result.distribution.probabilities.to_vec(),
            reasoning: super::contract::reasoning_section(&result.reasoning),
            support: support_wire(result),
        })?;
        antecedent_io_core::compiled_study::export_family_artifact(
            EXACT_TRANSPORT_FORMAT,
            &[&self.state.identities.execution],
            family,
        )
    }
    /// Independently consume a portable exact execution using only embedded laws.
    /// Verifies proof, binding, identities and numerical claims; never fits or fetches.
    /// Caller limits cap the untrusted artifact's declared numerical limits.
    ///
    /// # Errors
    /// Invalid proof, substituted binding, changed claims, or resource exhaustion.
    pub fn consume(
        bytes: &[u8],
        limits: ExactEvaluationLimits,
        ctx: &ExecutionContext,
    ) -> Result<(Self, ExactStudyResult), IoError> {
        Self::consume_named(bytes, limits, ctx).map(|(prepared, result, _)| (prepared, result))
    }

    /// [`Self::consume`], also returning the variable names the artifact was exported with
    /// (empty when it carries none) for the caller to check against its own frame.
    ///
    /// # Errors
    /// As [`Self::consume`].
    pub fn consume_named(
        bytes: &[u8],
        limits: ExactEvaluationLimits,
        ctx: &ExecutionContext,
    ) -> Result<(Self, ExactStudyResult, Vec<String>), IoError> {
        let budget = |message: &str| IoError::Refused {
            code: antecedent_core::reason_code!("transport_budget_cancel"),
            message: message.to_owned(),
        };
        if ctx.cancellation.is_cancelled() {
            return Err(budget("transport artifact consumption cancelled"));
        }
        let family = super::family_container::unseal_io(bytes, EXACT_TRANSPORT_FORMAT)?;
        if ctx.memory_limit_bytes().is_some_and(|limit| family.len() as u64 > limit) {
            return Err(budget("transport artifact memory budget exceeded"));
        }
        let wire: ExactExecutionWire = antecedent_io::from_cbor(&family)?;
        if wire.format != EXACT_TRANSPORT_FORMAT {
            return Err(err("transport artifact format"));
        }
        check_variable_names_shape(&wire.variable_names, wire.nodes.len())?;
        if wire.operations > limits.operations {
            return Err(budget("transport artifact operation limit exceeded"));
        }
        if wire.depth > limits.depth {
            return Err(budget("transport artifact depth limit exceeded"));
        }
        let (diagram, proof) = rebuild_checked_proof(
            &GraphFields {
                nodes: &wire.nodes,
                directed: &wire.directed,
                bidirected: &wire.bidirected,
                selections: &wire.selections,
            },
            &wire.proof,
            limits,
            ctx,
        )?;
        let functional = proof.bind_catalog(&wire.catalog.to_catalog()?).map_err(err)?;
        let data = ExactTransportData::try_new(
            wire.laws.iter().map(ExactLawWire::to_law).collect::<Result<Vec<_>, _>>()?,
            limits.operations,
        )
        .map_err(err)?;
        let request = Assignment::from_pairs(
            wire.request.iter().map(|(v, x)| (VariableId::from_raw(*v), x.to_value())),
        );
        if request.entries().len() != wire.request.len() {
            return Err(err("duplicate request coordinate"));
        }
        let prepared = Self::build_with_identity(
            Arc::new(diagram),
            Arc::new(functional),
            data,
            request,
            ExactEvaluationLimits { operations: wire.operations, depth: wire.depth },
            ctx,
            wire.laws.iter().all(|law| law.origin.is_empty()),
        )?;
        if prepared.state.identities != wire.identities {
            return Err(err("transport artifact identity mismatch"));
        }
        let result = prepared.evaluate_retained(ctx)?;
        let atoms: Vec<Vec<_>> = result
            .distribution
            .atoms
            .iter()
            .map(|row| row.iter().map(ValueWire::from_value).collect())
            .collect();
        if support_wire(&result) != wire.support
            || atoms != wire.atoms
            || result.distribution.probabilities.as_ref() != wire.probabilities
            || super::contract::reasoning_section(&result.reasoning) != wire.reasoning
        {
            return Err(err("transport artifact execution claim mismatch"));
        }
        Ok((prepared, result, wire.variable_names))
    }
}

/// Names are all or nothing: one unique non-empty name per graph node, or none.
pub(super) fn check_variable_names_shape(names: &[String], nodes: usize) -> Result<(), IoError> {
    if names.is_empty()
        || (names.len() == nodes
            && names.iter().all(|name| !name.trim().is_empty())
            && names.iter().collect::<std::collections::BTreeSet<_>>().len() == names.len())
    {
        Ok(())
    } else {
        Err(err("invalid transport artifact variable names"))
    }
}

/// A fixed-graph mechanism sensitivity spec: every declared number, level and snapshot, in
/// declaration order.
struct MechanismSpecIdentity<'a>(&'a antecedent_validate::FixedGraphMechanismSensitivitySpec);

impl Canonical for MechanismSpecIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        let spec = self.0;
        spec.outcome_values.encode(out);
        spec.parent_cardinalities.encode(out);
        spec.treatment_levels[0].encode(out);
        spec.treatment_levels[1].encode(out);
        spec.max_fraction.encode(out);
        spec.decision_threshold.encode(out);
        out.word(u64::from(spec.source_kernel_regime.raw()));
        spec.source_kernel_snapshot.encode(out);
        out.word(u64::from(spec.target_parent_regime.raw()));
        spec.target_parent_snapshot.encode(out);
        out.ordered_items(&spec.source_kernel, |out, row| {
            row.parent_levels.encode(out);
            row.outcome_probabilities.encode(out);
        });
        out.ordered_items(&spec.source_parent_law, |out, row| {
            row.parent_levels.encode(out);
            row.probability.encode(out);
        });
        out.ordered_items(&spec.target_parent_law, |out, row| {
            row.treatment_level.encode(out);
            row.parent_levels.encode(out);
            row.probability.encode(out);
        });
    }
}

fn sensitivity_declaration(
    tag: &str,
    identities: &ExactStudyIdentities,
    spec: &antecedent_validate::FixedGraphMechanismSensitivitySpec,
) -> Declaration {
    let mut d = Declaration::new(tag);
    d.field("identities", &Wire(identities)).field("spec", &MechanismSpecIdentity(spec));
    d
}

/// The question of the one-factor outcome-kernel sensitivity.
fn mechanism_sensitivity_question(
    identities: &ExactStudyIdentities,
    spec: &antecedent_validate::FixedGraphMechanismSensitivitySpec,
) -> [u8; 32] {
    sensitivity_declaration(
        "antecedent.sensitivity.fixed_graph.outcome_kernel.v2",
        identities,
        spec,
    )
    .finish()
}

/// The question of the sensitivity restricted to one treatment-level slice.
fn treatment_level_question(
    identities: &ExactStudyIdentities,
    spec: &antecedent_validate::FixedGraphMechanismSensitivitySpec,
    treatment_level: usize,
) -> [u8; 32] {
    let mut d = sensitivity_declaration(
        "antecedent.sensitivity.fixed_graph.treatment_level_kernel.v2",
        identities,
        spec,
    );
    d.field("treatment_level", &treatment_level);
    d.finish()
}

/// The question of a sensitivity of one named mechanism, under the family's `tag`.
fn mechanism_question(
    tag: &str,
    identities: &ExactStudyIdentities,
    spec: &antecedent_validate::FixedGraphMechanismSensitivitySpec,
    mechanism: VariableId,
) -> [u8; 32] {
    let mut d = sensitivity_declaration(tag, identities, spec);
    d.field("mechanism", &mechanism);
    d.finish()
}

/// The question of an exact-law transport evaluation: its identities, the request and the
/// evaluation limits.
fn exact_law_question(
    identities: &ExactStudyIdentities,
    request: &Assignment,
    limits: ExactEvaluationLimits,
) -> [u8; 32] {
    let mut d = Declaration::new("antecedent.transport.exact_law.v2");
    d.field("identities", &Wire(identities))
        .field("request", &Wire(&assignments(request)))
        .field("operations", &limits.operations)
        .field("depth", &limits.depth);
    d.finish()
}

#[cfg(test)]
mod tests {
    fn family(container: &[u8]) -> Vec<u8> {
        crate::analysis::family_container::unseal_io(container, EXACT_TRANSPORT_FORMAT).unwrap()
    }

    fn sealed(family: &[u8]) -> Vec<u8> {
        crate::analysis::family_container::reseal(EXACT_TRANSPORT_FORMAT, family).unwrap()
    }

    use super::*;
    use antecedent_core::{
        DistributionAvailability, EvidenceCatalog, EvidenceKind, EvidenceRegime, RegimeId,
        RegimeKind, Value,
    };

    const INTENTS: [antecedent_contract::TransformIntent; 15] = {
        use antecedent_contract::TransformIntent::{
            AverageUnweightedClass, ChangeGraph, ChangePhysicalPolicy, ChangePrior,
            CompatibleDataReplace, DisplayPrecision, FilterDisplay, FilterPopulation,
            NewConditionalQuery, RefitMechanism, Retarget, RetireMechanism,
            ReviseMechanismStructure, SpecializeMechanism, SupersedeMechanism,
        };
        [
            DisplayPrecision,
            CompatibleDataReplace,
            Retarget,
            FilterDisplay,
            FilterPopulation,
            NewConditionalQuery,
            ChangeGraph,
            ChangePrior,
            ChangePhysicalPolicy,
            AverageUnweightedClass,
            RefitMechanism,
            SpecializeMechanism,
            ReviseMechanismStructure,
            SupersedeMechanism,
            RetireMechanism,
        ]
    };

    fn hex(byte: u8) -> String {
        format!("{byte:02x}").repeat(32)
    }

    fn identities() -> ExactStudyIdentities {
        ExactStudyIdentities {
            target: hex(1),
            observation: hex(2),
            inference_binding: hex(3),
            identification: hex(4),
            identification_product: hex(5),
            program: hex(6),
            snapshot: hex(7),
            execution: hex(8),
        }
    }

    fn expected_preview_effects(
        intent: antecedent_contract::TransformIntent,
        applies: bool,
    ) -> std::collections::BTreeSet<(
        antecedent_contract::SemanticLayer,
        antecedent_contract::TransformEffect,
    )> {
        use antecedent_contract::{SemanticLayer::*, TransformEffect::*, TransformIntent::*};
        // Check by scientific consequence, independently of intent_effects.
        let mut expected = std::collections::BTreeSet::new();
        let display = matches!(intent, DisplayPrecision | FilterDisplay);
        let retarget = matches!(intent, Retarget);
        let population = matches!(intent, FilterPopulation | NewConditionalQuery);
        let structure =
            matches!(intent, ChangeGraph | ReviseMechanismStructure | SupersedeMechanism);
        let retire = matches!(intent, RetireMechanism);
        let specialize = matches!(intent, SpecializeMechanism);
        let replace = matches!(intent, CompatibleDataReplace);
        let average = matches!(intent, AverageUnweightedClass);
        expected.insert((Target, if retarget || population { Invalidates } else { Preserves }));
        if structure || retire {
            expected.insert((Identification, Invalidates));
        }
        if structure || population || specialize {
            expected.insert((Identification, RequiresReidentification));
        } else if !retire {
            expected.insert((Identification, Preserves));
        }
        if average {
            expected.insert((Identification, Refused));
        } else {
            let rebuild = retarget || population || structure || retire || specialize;
            expected.insert((Program, if rebuild { Invalidates } else { Preserves }));
            if intent != ChangePhysicalPolicy {
                expected.insert((Results, if display { Weakens } else { Invalidates }));
            }
        }
        if replace || retarget {
            expected.insert((Support, RequiresReestimation));
            expected.insert((Data, if replace { Invalidates } else { Preserves }));
        }
        if replace {
            expected.insert((Support, Invalidates));
        }
        if retarget || intent == ChangePhysicalPolicy {
            expected.insert((Execution, Invalidates));
        }
        if retarget {
            expected.insert((Inference, Preserves));
        }
        if retire {
            expected.insert((Inference, Invalidates));
        }
        if matches!(
            intent,
            CompatibleDataReplace
                | ChangePrior
                | RefitMechanism
                | SpecializeMechanism
                | ReviseMechanismStructure
                | SupersedeMechanism
        ) {
            expected.insert((Inference, Invalidates));
            expected.insert((Inference, RequiresReestimation));
        }
        if !applies {
            expected.insert((Program, Refused));
            expected.insert((Results, Refused));
        }
        expected
    }

    /// The previews of the exact, statistical, learned-trial and transport-grid handles: each
    /// states exactly the intent's layer effects and no obligation of its own, is refused on
    /// the handle for every intent beyond display or compatible-data replacement, and, composed
    /// after a step that left an obligation unresolved, keeps that obligation unresolved.
    #[test]
    fn site_a_handle_preview_keeps_obligations_and_refuses_what_it_cannot_apply() {
        use antecedent_contract::{
            ObligationKind, ObligationRecord, ObligationScope, TransformIntent,
            TransformationReport,
        };
        let open = TransformationReport::new(
            TransformIntent::Retarget,
            Vec::new(),
            Vec::new(),
            vec![ObligationRecord::new(
                "premise",
                ObligationScope::Program,
                AssumptionSource::UserDeclared,
                ObligationKind::CheckNotRun,
                AssumptionStatus::Declared,
                "an open premise",
            )],
        );
        let ids = identities();
        let grid = crate::analysis::transport_grid::tests::fixture();
        let (diagram, query, input, options) = crate::analysis::learned_trial::tests::fixture();
        let trial = crate::analysis::StudyBuilder::learned_trial_transport(
            diagram,
            query,
            input,
            options,
            &antecedent_core::ExecutionContext::for_tests(8),
        )
        .unwrap();
        let mut bindings = None;
        for intent in INTENTS {
            let trial_report = trial.preview_transform(intent).unwrap();
            let grid_report = grid.preview_transform(intent).unwrap();
            let inputs = [&trial_report, &grid_report].map(|report| {
                assert_eq!(report.intent, intent);
                assert_eq!(report.input_identities.len(), 1);
                let id = report.input_identities[0];
                assert_eq!(id.domain, antecedent_core::IdentityDomain::Execution);
                id
            });
            assert_ne!(inputs[0], inputs[1]);
            assert_eq!(bindings.get_or_insert(inputs), &inputs);
            let applies = matches!(
                intent,
                TransformIntent::DisplayPrecision
                    | TransformIntent::FilterDisplay
                    | TransformIntent::CompatibleDataReplace
            );
            let expected = expected_preview_effects(intent, applies);
            let reports = [
                ("exact", preview_transform_report(&ids, intent, "exact").expect("a preview")),
                (
                    "statistical",
                    preview_transform_report(&ids, intent, "statistical").expect("a preview"),
                ),
                (antecedent_core::reason_details::transport::REPREPARE_REQUIRED, trial_report),
                (antecedent_core::reason_details::transport::REPREPARE_REQUIRED, grid_report),
                ("handle", handle_preview(intent, Vec::new(), "handle refused".to_owned())),
            ];
            for (handle, report) in reports {
                assert!(report.obligations.is_empty(), "{intent:?}");
                let actual = report
                    .layer_effects
                    .iter()
                    .flat_map(|entry| {
                        entry.effects.iter().map(move |effect| (entry.layer, *effect))
                    })
                    .collect::<Vec<_>>();
                assert_eq!(
                    actual,
                    expected.iter().copied().collect::<Vec<_>>(),
                    "{handle} {intent:?}"
                );
                if applies {
                    assert!(!report.refused);
                    assert!(report.refusal.is_none());
                } else {
                    assert!(report.refused, "{intent:?} must be refused on the {handle} handle");
                    assert!(
                        report
                            .refusal
                            .as_deref()
                            .is_some_and(|r| r.contains(handle) || handle == "handle")
                    );
                }
                if handle == "exact" {
                    assert_eq!(report.input_identities.len(), 8);
                }
                let chained = open.compose(&report);
                assert!(
                    chained.obligations.iter().any(|o| &*o.id == "premise" && o.is_unresolved()),
                    "{intent:?}: the open premise was lost"
                );
                assert!(chained.refused || !report.refused);
            }
        }
    }

    /// The exact study's reasoning: identified (the checked native identification), support
    /// read from the stage contract (never the matrix's `supported`), the empirical support
    /// check present only once evaluated, no sampling uncertainty, and the selection-diagram
    /// premise kept as an uncheckable obligation.
    #[test]
    fn site_exact_reasoning_claims_no_more_than_the_route_establishes() {
        for evaluated in [false, true] {
            let view = PreparedStudy::<ExactPreparedState>::reasoning(evaluated);
            let identification = view.identification.as_ref().expect("identification");
            assert_eq!(identification.status, IdentificationStatus::NonparametricallyIdentified);
            assert!((identification.identified_mass - 1.0).abs() < 1e-15);
            assert!(identification.unidentified_mass.abs() < 1e-15);
            let support = view.support.as_ref().expect("support");
            assert_eq!(&*support.matrix_status, "stage_contract");
            assert_ne!(&*support.matrix_status, "supported");
            assert_eq!(support.empirical.as_ref().is_some(), evaluated);
            assert!(view.uncertainty.as_ref().is_none());
            let obligations = &view.assumptions.as_ref().expect("assumptions").obligations;
            assert!(obligations.iter().any(|o| &*o.id == "transport.selection_diagram"
                && o.kind == ObligationKind::Uncheckable));
        }
    }
    use antecedent_expr::{DiscreteAxis, ExactDiscreteLaw, LawTolerance};
    use antecedent_graph::{Admg, DenseNodeId};
    fn v(i: u32) -> VariableId {
        VariableId::from_raw(i)
    }
    fn data(snapshot: &str, p: [f64; 4]) -> ExactTransportData {
        ExactTransportData::try_new(
            [ExactDiscreteLaw::try_new(
                "target",
                RegimeId::from_raw(0),
                [],
                [0, 1].map(|i| DiscreteAxis {
                    variable: v(i),
                    values: Arc::from([Value::Int64(0), Value::Int64(1)]),
                }),
                p,
                snapshot,
                LawTolerance::default(),
            )
            .unwrap()],
            1000,
        )
        .unwrap()
    }
    fn prepared() -> PreparedStudy<ExactPreparedState> {
        let mut graph = Admg::with_variables(2);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        let diagram = SelectionDiagram::try_new(graph, [v(1)]).unwrap();
        let query = ClassicalTransportQuery {
            outcomes: Arc::from([v(1)]),
            treatments: Arc::from([v(0)]),
            source: Arc::from("source"),
            target: Arc::from("target"),
        };
        let ctx = ExecutionContext::for_tests(0);
        let antecedent_identify::ClassicalTransportResult::Identified(proof) =
            antecedent_identify::identify_classical_transport(
                &diagram,
                &query,
                SidLimits::default(),
                &ctx,
            )
            .unwrap()
        else {
            panic!("identified");
        };
        let catalog = EvidenceCatalog::try_new(
            [],
            [EvidenceRegime::try_new(
                RegimeId::from_raw(0),
                RegimeKind::Observational,
                EvidenceKind::Available,
                [],
                [],
                [v(0), v(1)],
                "target",
                DistributionAvailability::Joint,
            )
            .unwrap()],
            [],
            None,
        )
        .unwrap();
        StudyBuilder::exact_transport(
            diagram,
            proof.bind_catalog(&catalog).unwrap(),
            data("one", [0.4, 0.1, 0.15, 0.35]),
            Assignment::from_pairs([(v(0), Value::Int64(1))]),
            ExactEvaluationLimits::default(),
            &ctx,
        )
        .unwrap()
    }
    #[test]
    fn historical_exact_law_identity_survives_consume_refresh_and_export() {
        let ctx = ExecutionContext::for_tests(0);
        let current = prepared();
        let state = &current.state;
        let old = PreparedStudy::<ExactPreparedState>::build_with_identity(
            state.diagram.clone(),
            state.functional.clone(),
            state.data.clone(),
            state.request.clone(),
            state.limits,
            &ctx,
            true,
        )
        .unwrap();
        assert_ne!(old.state.identities.snapshot, current.state.identities.snapshot);
        let result = old.estimate_retained(&ctx).unwrap();
        let wire: ExactExecutionWire =
            antecedent_io::from_cbor(&family(&old.export(&result).unwrap())).unwrap();
        // Historical records did not contain an origin field at all.
        let mut value = serde_json::to_value(&wire).unwrap();
        for law in value["laws"].as_array_mut().unwrap() {
            law.as_object_mut().unwrap().remove("origin");
        }
        let bytes = sealed(&antecedent_io::to_cbor(&value).unwrap());
        let (mut loaded, consumed) =
            PreparedStudy::<ExactPreparedState>::consume(&bytes, state.limits, &ctx).unwrap();
        assert_eq!(result.identities(), consumed.identities());
        let (again, _) = PreparedStudy::<ExactPreparedState>::consume(
            &loaded.export(&consumed).unwrap(),
            state.limits,
            &ctx,
        )
        .unwrap();
        assert_eq!(again.state.identities, old.state.identities);
        let refreshed = loaded.refresh(data("new", [0.1, 0.4, 0.4, 0.1]), &ctx).unwrap();
        assert_eq!(refreshed.identities().identification, result.identities().identification);
        assert_ne!(refreshed.identities().snapshot, result.identities().snapshot);
    }
    #[test]
    fn empirical_origin_cannot_claim_exact_supplied_law_uncertainty() {
        let ctx = ExecutionContext::for_tests(0);
        let prepared = prepared();
        let mut wire = ExactLawWire::from_law(&prepared.state.data.laws()[0]);
        wire.origin = "empirical_plugin".into();
        let empirical = ExactTransportData::try_new([wire.to_law().unwrap()], 1000).unwrap();
        assert!(!prepared.preview_snapshot(&empirical).unwrap());
        let state = prepared.state;
        assert!(
            StudyBuilder::exact_transport(
                (*state.diagram).clone(),
                (*state.functional).clone(),
                empirical,
                state.request,
                state.limits,
                &ctx,
            )
            .unwrap_err()
            .to_string()
            .contains("statistical transport modality")
        );
    }
    #[test]
    fn inspect_does_not_require_evaluate() {
        let prepared = prepared();
        let before = prepared.inspect();
        assert!(before.reasoning.identification.is_available());
        assert!(!before.reasoning.uncertainty.is_available());
        assert_eq!(before.identities.execution, prepared.inspect().identities.execution);
    }

    #[test]
    fn exact_common_lifecycle_atomic_refresh_and_independent_consume() {
        crate::evidence_unit!("capability", "structural.exact_law_transport");
        let ctx = ExecutionContext::for_tests(0);
        let mut prepared = prepared();
        let before = prepared.inspect();
        assert!(before.reasoning.support.as_ref().unwrap().empirical.as_ref().is_none());
        let result = prepared.estimate_checked(&before.identities.execution, &ctx).unwrap();
        assert!((result.distribution().mean(v(1)).unwrap() - 0.7).abs() < 1e-12);
        assert!(!result.reasoning().uncertainty.is_available());
        let bytes = prepared.export(&result).unwrap();
        let (_, consumed) = PreparedStudy::<ExactPreparedState>::consume(
            &bytes,
            ExactEvaluationLimits::default(),
            &ctx,
        )
        .unwrap();
        assert_eq!(result.identities(), consumed.identities());
        assert!(prepared.refresh(data("bad-support", [0.8, 0.2, 0.0, 0.0]), &ctx).is_err());
        assert_eq!(prepared.inspect().identities, before.identities);
        prepared.replace_snapshot(data("two", [0.1, 0.4, 0.4, 0.1]), &ctx).unwrap();
        let after = prepared.inspect();
        assert_eq!(before.identities.identification, after.identities.identification);
        assert_eq!(before.identities.program, after.identities.program);
        assert_ne!(before.identities.snapshot, after.identities.snapshot);
        assert!(prepared.estimate_checked(&before.identities.execution, &ctx).is_err());
        assert!(prepared.export(&result).is_err());
        let result = prepared.refresh(data("three", [0.2, 0.3, 0.3, 0.2]), &ctx).unwrap();
        assert!((result.distribution().mean(v(1)).unwrap() - 0.4).abs() < 1e-12);
    }
    #[test]
    fn exact_consumer_distinguishes_resource_limits_cancellation_and_invalid_format() {
        let ctx = ExecutionContext::for_tests(0);
        let producer = prepared();
        let result = producer.estimate_retained(&ctx).unwrap();
        let bytes = producer.export(&result).unwrap();
        let limits = ExactEvaluationLimits::default();
        let assert_budget = |limits, context: &ExecutionContext, expected: &str| {
            let Err(error) = PreparedStudy::<ExactPreparedState>::consume(&bytes, limits, context)
            else {
                panic!("the exact consumer must enforce the caller's resource controls");
            };
            let IoError::Refused { code, message } = error else {
                panic!("resource controls must retain their typed operational refusal");
            };
            assert_eq!(code, antecedent_core::reason_code!("transport_budget_cancel"));
            assert_eq!(message, expected);
            assert!(!message.contains("cancel"));
        };
        assert_budget(
            ExactEvaluationLimits { operations: 1, ..limits },
            &ctx,
            "transport artifact operation limit exceeded",
        );
        assert_budget(
            ExactEvaluationLimits { depth: 1, ..limits },
            &ctx,
            "transport artifact depth limit exceeded",
        );
        let memory_limited = ExecutionContext::for_tests(0).with_memory_limit(Some(1));
        assert_budget(limits, &memory_limited, "transport artifact memory budget exceeded");
        let cancelled = ExecutionContext::for_tests(0);
        cancelled.cancellation.cancel();
        assert!(matches!(
            PreparedStudy::<ExactPreparedState>::consume(&bytes, limits, &cancelled),
            Err(IoError::Refused { code, message })
                if code == antecedent_core::reason_code!("transport_budget_cancel")
                    && message == "transport artifact consumption cancelled"
        ));
        let mut wire: ExactExecutionWire = antecedent_io::from_cbor(&family(&bytes)).unwrap();
        wire.format = "substituted".into();
        assert!(matches!(
            PreparedStudy::<ExactPreparedState>::consume(
                &sealed(&antecedent_io::to_cbor(&wire).unwrap()), limits, &ctx,
            ),
            Err(IoError::Convert(message)) if message == "transport artifact format"
        ));
        let (_, consumed) =
            PreparedStudy::<ExactPreparedState>::consume(&bytes, limits, &ctx).unwrap();
        assert_eq!(result.identities(), consumed.identities());
        assert_eq!(result.distribution().probabilities, consumed.distribution().probabilities);
    }

    #[test]
    fn portable_execution_rejects_premise_query_evidence_and_claim_mutations() {
        let ctx = ExecutionContext::for_tests(0);
        let prepared = prepared();
        let result = prepared.estimate_retained(&ctx).unwrap();
        let bytes = prepared.export(&result).unwrap();
        let wire: ExactExecutionWire = antecedent_io::from_cbor(&family(&bytes)).unwrap();
        let reject = |mutated: &ExactExecutionWire| {
            assert!(
                PreparedStudy::<ExactPreparedState>::consume(
                    &sealed(&antecedent_io::to_cbor(mutated).unwrap()),
                    ExactEvaluationLimits::default(),
                    &ctx
                )
                .is_err()
            );
        };
        let mut changed = wire.clone();
        changed.proof.proof.steps[0].output = u32::MAX;
        reject(&changed);
        let mut changed = wire.clone();
        changed.proof.proof.source = "substituted".into();
        reject(&changed);
        let mut changed = wire.clone();
        changed.proof.proof.evidence_setting = "finite_catalog".into();
        reject(&changed);
        let mut changed = wire.clone();
        changed.directed.clear();
        reject(&changed);
        let mut changed = wire.clone();
        changed.probabilities.reverse();
        reject(&changed);
        let mut changed = wire.clone();
        changed.laws[0].snapshot = "substituted".into();
        reject(&changed);
        let mut changed = wire;
        changed.request.push(changed.request[0].clone());
        reject(&changed);
    }
}

#[cfg(test)]
mod sensitivity_tests;

#[cfg(test)]
mod question_tests {
    use super::*;
    use antecedent_core::RegimeId;
    use antecedent_validate::{
        FixedGraphMechanismSensitivitySpec, SourceOutcomeKernelRow, SourceParentLawRow,
        TargetParentLawRow,
    };

    fn identities(tag: &str) -> ExactStudyIdentities {
        let field = |name: &str| format!("{tag}-{name}");
        ExactStudyIdentities {
            target: field("target"),
            observation: field("observation"),
            inference_binding: field("inference"),
            identification: field("identification"),
            identification_product: field("product"),
            program: field("program"),
            snapshot: field("snapshot"),
            execution: field("execution"),
        }
    }

    fn spec(fraction: f64) -> FixedGraphMechanismSensitivitySpec {
        FixedGraphMechanismSensitivitySpec {
            outcome_values: vec![0.0, 1.0],
            parent_cardinalities: vec![2],
            treatment_levels: [0, 1],
            max_fraction: fraction,
            decision_threshold: Some(0.1),
            source_kernel_regime: RegimeId::from_raw(0),
            source_kernel_snapshot: "source".into(),
            target_parent_regime: RegimeId::from_raw(1),
            target_parent_snapshot: "target".into(),
            source_kernel: vec![SourceOutcomeKernelRow {
                parent_levels: vec![0],
                outcome_probabilities: vec![0.5, 0.5],
            }],
            source_parent_law: vec![SourceParentLawRow {
                parent_levels: vec![0],
                probability: 1.0,
            }],
            target_parent_law: vec![TargetParentLawRow {
                treatment_level: 0,
                parent_levels: vec![0],
                probability: 1.0,
            }],
        }
    }

    #[test]
    fn the_sensitivity_questions_are_deterministic_and_bind_every_input() {
        let ids = identities("a");
        let base = mechanism_sensitivity_question(&ids, &spec(0.2));
        assert_eq!(base, mechanism_sensitivity_question(&ids, &spec(0.2)));
        assert_ne!(base, mechanism_sensitivity_question(&ids, &spec(0.3)));
        assert_ne!(base, mechanism_sensitivity_question(&identities("b"), &spec(0.2)));
        let mut changed = spec(0.2);
        changed.source_kernel[0].outcome_probabilities[0] = 0.6;
        assert_ne!(base, mechanism_sensitivity_question(&ids, &changed));

        let level = treatment_level_question(&ids, &spec(0.2), 0);
        assert_eq!(level, treatment_level_question(&ids, &spec(0.2), 0));
        assert_ne!(level, treatment_level_question(&ids, &spec(0.2), 1));
        assert_ne!(level, treatment_level_question(&ids, &spec(0.3), 0));

        let tag = "antecedent.sensitivity.fixed_graph.root_mechanism.v2";
        let root = mechanism_question(tag, &ids, &spec(0.2), VariableId::from_raw(1));
        assert_eq!(root, mechanism_question(tag, &ids, &spec(0.2), VariableId::from_raw(1)));
        assert_ne!(root, mechanism_question(tag, &ids, &spec(0.2), VariableId::from_raw(2)));
        assert_ne!(root, mechanism_question(tag, &ids, &spec(0.3), VariableId::from_raw(1)));
    }

    #[test]
    fn the_exact_law_question_binds_identities_request_and_limits() {
        let ids = identities("a");
        let request = Assignment::new();
        let limits = ExactEvaluationLimits { operations: 10, depth: 4 };
        let base = exact_law_question(&ids, &request, limits);
        assert_eq!(base, exact_law_question(&ids, &request, limits));
        assert_ne!(
            base,
            exact_law_question(&ids, &request, ExactEvaluationLimits { operations: 11, depth: 4 })
        );
        assert_ne!(
            base,
            exact_law_question(&ids, &request, ExactEvaluationLimits { operations: 10, depth: 5 })
        );
        assert_ne!(base, exact_law_question(&identities("b"), &request, limits));
    }
    #[test]
    fn fa7_sensitivity_law_rows_keep_parent_probability_and_source_roles() {
        type Case = (Vec<(usize, f64)>, Vec<(usize, f64)>, Vec<(usize, f64)>);
        let cases = [
            (
                vec![(0_usize, 0.2_f64), (1, 0.8)],
                vec![(0_usize, 0.3_f64), (1, 0.7)],
                vec![(0_usize, 0.4_f64), (1, 0.6)],
            ),
            (vec![(1, 0.8), (0, 0.2)], vec![(0, 0.3), (1, 0.7)], vec![(0, 0.4), (1, 0.6)]),
            (vec![(0, 0.8), (1, 0.2)], vec![(0, 0.3), (1, 0.7)], vec![(0, 0.4), (1, 0.6)]),
            (vec![(0, 0.2), (1, 0.8)], vec![(0, 0.4), (1, 0.6)], vec![(0, 0.3), (1, 0.7)]),
            (vec![(0, 0.2), (0, 0.2)], vec![(0, 0.3), (1, 0.7)], vec![(0, 0.4), (1, 0.6)]),
        ];
        let key = |(kernel, source, target): &Case| {
            let bits = |rows: &Vec<(usize, f64)>| {
                rows.iter().map(|(level, p)| (*level, p.to_bits())).collect::<Vec<_>>()
            };
            (bits(kernel), bits(source), bits(target))
        };
        let digest = |(kernel, source, target): &Case| {
            let mut s = spec(0.2);
            s.source_kernel = kernel
                .iter()
                .map(|(level, p)| SourceOutcomeKernelRow {
                    parent_levels: vec![*level],
                    outcome_probabilities: vec![*p, 1.0 - p],
                })
                .collect();
            s.source_parent_law = source
                .iter()
                .map(|(level, p)| SourceParentLawRow {
                    parent_levels: vec![*level],
                    probability: *p,
                })
                .collect();
            s.target_parent_law = target
                .iter()
                .map(|(level, p)| TargetParentLawRow {
                    treatment_level: 0,
                    parent_levels: vec![*level],
                    probability: *p,
                })
                .collect();
            mechanism_sensitivity_question(&identities("a"), &s)
        };
        for a in &cases {
            for b in &cases {
                assert_eq!(key(a) == key(b), digest(a) == digest(b));
            }
        }
    }
}
