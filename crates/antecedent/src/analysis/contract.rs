//! Causal-contract companion for [`Study`] / [`PreparedStudy`].
//!
//! The practitioner handle stays [`PreparedStudy`]. This module
//! builds an inspectable contract from existing products. `inspect` is cheap
//! structural classification; `contract` includes cached identification.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::borrow::Cow;
use std::sync::Arc;

use antecedent_contract::{
    AssumptionSlot, AttestedEvidence, CalibrationView, ClaimEnvelope, ClaimKind,
    IDENTIFICATION_NOT_CLAIMED, IdentificationSlot, NextAction, ObligationKind, ObligationRecord,
    ObligationScope, OperationKind, OperationReadiness, OperationReport, ReasoningView,
    SemanticApplicability, SemanticLayer, SlotAvailability, SupportSlot, TransformIntent,
    TransformationReport, UncertaintyComponent, UncertaintySlot, UncertaintySource, intent_effects,
};
use antecedent_core::{
    Assumption, AssumptionSet, AssumptionSource, AssumptionStatus, CausalQuery, CausalSchema,
    ContractIdentities, ExecutionContext, IDENTITY_FORMAT, IdentificationStatus, IdentityDomain,
    IntervalInterpretation, IntervalMethod, ResponseUncertainty, TargetPopulation,
};
use antecedent_data::TableView;
use antecedent_identify::{
    CAPPED_COMPLETION_DIAGNOSTIC_CODE, IdentificationEnvelope, IdentificationResult,
};
use antecedent_io::{
    AnalysisResultContractWire, AnalysisResultWire, AssumptionSlotWire, AttestedEvidenceWire,
    CalibrationSlotWire, CausalQueryWire, ClaimIdentityWire, ClaimSectionWire,
    ContractIdentitiesWire, DataPartitionIdentityWire, DataSnapshotIdentityWire,
    ExecutionIdentityWire, GraphIdentityWire, HorizonAdjustmentNodeWire,
    IdentificationEnvelopeWire, IdentificationIdentityWire, IdentificationProductWire,
    IdentificationResultWire, IdentificationSlotWire, InferenceBindingWire,
    InferentialCommitmentsWire, ObligationSectionWire, ObservationIdentityWire,
    ProgramIdentityWire, ReasoningSectionWire, ScoreReuseIdentityWire, SlotSectionWire,
    SupportSlotWire, TargetIdentityWire, TargetWeightsSectionWire, TemporalIdentificationWire,
    UncertaintyComponentWire, UncertaintySlotWire, admg_identity,
    causal_query_to_wire_with_registry, claim_digest, cpdag_identity, dag_identity,
    data_snapshot_digest, digest_wire, execution_digest, execution_identity_from_context,
    graph_posterior_atom_identities, identification_digest, identification_product_digest_wire,
    identification_product_wire, identification_to_wire_with_registry, inference_binding_digest,
    observation_identity_wire, pag_identity, program_digest, schema_to_wire, score_reuse_digest,
    temporal_admg_identity, temporal_cpdag_identity, temporal_dag_identity, temporal_pag_identity,
};

use crate::accepted::{AcceptedGraph, GraphClass, GraphRef};
use crate::error::CausalError;
use crate::inference::InferenceMode;
use crate::result::{IntervalBinding, ResultPayload, StudyResult};
use crate::support::{CellStatus, StructureSource};

use super::batch::PreparedBatch;
use super::builder::DataInput;
use super::execute::Study;
use super::missing_data;
use super::prepared::{
    CachedTemporalHorizonIdentification, CachedTemporalIdentification, CheckedProgramBinding,
    PreparedStudy,
};

mod evidence_needs;
mod failure_inputs;
mod posterior_programs;
pub(crate) use posterior_programs::graph_posterior_programs;
mod calibration;
mod claim;
mod compile;
mod identification_projection;
mod prepared_inspection;
pub use prepared_inspection::PreparedInspection;
mod program_wire;
mod reasoning;
pub use evidence_needs::{Needs, derive};
pub use reasoning::{association_reasoning, operation_report};
mod result_wire;
mod wire;
pub use wire::preview_obligation;

#[allow(
    clippy::wildcard_imports,
    reason = "the split modules re-export their items under the contract module's one path"
)]
use self::calibration::*;
#[allow(
    clippy::wildcard_imports,
    reason = "the split modules re-export their items under the contract module's one path"
)]
use self::claim::*;
#[allow(
    clippy::wildcard_imports,
    reason = "the split modules re-export their items under the contract module's one path"
)]
pub(crate) use self::compile::*;
#[allow(
    clippy::wildcard_imports,
    reason = "the split modules re-export their items under the contract module's one path"
)]
pub(crate) use self::identification_projection::*;
#[allow(
    clippy::wildcard_imports,
    reason = "the split modules re-export their items under the contract module's one path"
)]
pub(crate) use self::reasoning::*;
#[allow(
    clippy::wildcard_imports,
    reason = "the split modules re-export their items under the contract module's one path"
)]
pub(super) use self::wire::*;

pub(crate) use evidence_needs::evidence_next_actions;
pub(crate) use failure_inputs::{FailureInputs, failure_inputs, failure_inputs_of};

/// The verified obligations and evidence-gathering next actions of the not-identified
/// product `result` that `study` retained at compile: the same derivation a prepared
/// contract performs, for a study whose preparation refuses.
pub(crate) fn failure_evidence_needs(
    study: &Study,
    result: &IdentificationResult,
) -> (Arc<[antecedent_contract::EvidenceObligation]>, Arc<[antecedent_contract::NextAction]>) {
    evidence_needs::derive(study, Some(result))
}
use result_wire::{SupportedWire, distribution_wire};

/// Bind an executed graphless support onto the contract's support reasoning.
///
/// Every graphless family sets the same fields once the realized support
/// status is known: the contract-level `support_status`, then the support
/// slot's `matrix_status` and `matrix_coordinate`. A result carrying none of
/// those families leaves the contract untouched. The coordinate is derived
/// only when the row is actually supported.
///
/// # Errors
///
/// [`CausalError::Conflict`] when a supported result names no graphless route, which
/// execution rules out for any result it stamps supported.
pub fn bind_graphless_reasoning(
    contract: &mut CausalContract,
    result: &StudyResult,
) -> Result<(), CausalError> {
    let graphless = result.continuous_dose_response().is_some()
        || result.policy_value().is_some()
        || result.panel_did().is_some()
        || result.survival().is_some()
        || result.randomized_effect().is_some()
        || result.longitudinal_regime().is_some()
        || result.sequential_contrast().is_some()
        || result.history_match().is_some()
        || matches!(&result.payload, crate::result::ResultPayload::PosteriorRow(row) if row.randomized_ipow.is_some());
    if !graphless {
        return Ok(());
    }
    let support_status = result.support_status();
    let coordinate = if support_status == Some(CellStatus::Supported) {
        Some(graphless_coordinate(result)?)
    } else {
        None
    };
    contract.support_status = support_status;
    if let SlotAvailability::Available(support) = &mut contract.reasoning.support {
        support.matrix_status = Arc::from(support_status.map_or("off_axis", CellStatus::as_str));
        support.matrix_coordinate = coordinate;
    }
    Ok(())
}

/// Matrix coordinate of a supported graphless result: the unit of the graphless route the
/// result ran under, which the study's lowered program selected and execution admitted.
///
/// Interference and `local_polynomial_ratio` are deliberately absent. They
/// carry their support on the per-fit `graphless_support_status`, rechecked
/// by `validate_result` against the published interval, and stay off the
/// matrix axis so calibration verification is not broken by a coordinate no
/// route expects.
fn graphless_coordinate(result: &StudyResult) -> Result<Arc<str>, CausalError> {
    match result.unit() {
        Some(crate::support::UnitRef::Graphless { family, design, method, inference_claim }) => {
            Ok(Arc::from(format!("graphless:{family}/{design}/{method}/{inference_claim}")))
        }
        _ => Err(CausalError::Conflict {
            what: "result",
            detail: "supported graphless result names no graphless route",
        }),
    }
}

/// Immutable causal-contract companion. Not a second builder.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct CausalContract {
    /// Domain-separated identities.
    pub identities: ContractIdentities,
    /// Four reasoning slots.
    pub reasoning: ReasoningView,
    /// Graph class of the accepted structure (stub class for graph-posterior).
    pub graph_class: GraphClass,
    /// How structure was supplied.
    pub structure_source: StructureSource,
    /// Acceptance version for audit; does not alter graph semantics.
    pub accepted_version: u32,
    /// Discovery algorithm for audit; distinct from the selected identifier.
    pub discovery_algorithm: Option<Arc<str>>,
    /// The compiled search and review the accepted structure came from, when it
    /// was accepted from a compiled discovery (see
    /// [`crate::accept_discovered`]). Identification excludes it, as it
    /// excludes the discovery algorithm; the program identity binds its digest.
    pub structure_provenance: Option<Arc<crate::accepted::StructureProvenance>>,
    /// Original optional portable binding on the accepted structure.
    pub accepted_variable_names: Option<Arc<[Arc<str>]>>,
    /// Support-matrix status, when the query is on-axis.
    pub support_status: Option<CellStatus>,
    /// Identifier selected or defaulted.
    pub identifier: Option<Arc<str>>,
    /// Estimator selected or defaulted.
    pub estimator: Option<Arc<str>>,
    /// Estimator the prepared plan resolved (`logical_plan.estimator`);
    /// `None` for cheap inspection, which compiles no plan.
    pub resolved_estimator: Option<Arc<str>>,
    /// Data snapshot row count used for calibration scope.
    pub row_count: u64,
    /// Data modality of the execution, the same string the data snapshot
    /// carries (`tabular`, `series`, `event`, `panel`, `multi_env`). Read by
    /// the calibration match key, so a record binds only to the modality it
    /// was measured on.
    pub modality: Arc<str>,
    /// Inference family used to compile the program (`frequentist` / `bayesian`).
    pub inference: Arc<str>,
    /// Supported query name used for calibration matching.
    pub query_kind: Arc<str>,
    /// Score-reuse identity this handle exports, when it holds a score table.
    pub score_reuse: Option<antecedent_core::SemanticDigest>,
    /// Target-weights identity of a row-weight retarget, when the result is one.
    pub target_weights: Option<antecedent_core::SemanticDigest>,
    /// Digest of the executed checked AIPW complete-case rows, when exported.
    checked_aipw_rows: Option<[u8; 32]>,
    /// Posterior construction label used for calibration matching
    /// (`<backend>.<likelihood>.<prior>`); empty for Frequentist programs.
    pub posterior: Arc<str>,
    /// Functional label used for calibration matching: the target population,
    /// outcome functional, contrast, horizon and policy that the support axis
    /// query name does not distinguish.
    pub functional: Arc<str>,
    /// Posterior draws the Bayesian program asked for. Used as the calibration
    /// scope's draw count when the result keeps no posterior artifact (a
    /// Bayesian response's band summarizes draws it does not retain).
    pub posterior_draws: Option<u32>,
    /// Evidence that would resolve a not-identified product, one verified
    /// obligation per route with its proof step. Empty unless the contract holds
    /// a not-identified product (cheap inspection holds none).
    pub evidence_obligations: Arc<[antecedent_contract::EvidenceObligation]>,
    /// The evidence-gathering next actions those obligations imply
    /// (`measure_variable:<name>`, `run_experiment:<target>`, `find_instrument`,
    /// `collect_panel`), appended to the capability report's next actions.
    pub(crate) evidence_actions: Arc<[NextAction]>,
    /// What an executed body reports about this program: the target query and
    /// the identification certificate the program was compiled with.
    pub(crate) body: Arc<BodyFrame>,
}

/// Program-side part of an executed `analysis_result` body.
///
/// One owner for the body a claim digests and the body an export writes, so
/// the two can never differ.
#[derive(Clone, Debug)]
pub(crate) struct AdmittedWindowNamespace {
    entries: Arc<[HorizonAdjustmentNodeWire]>,
    _lease: Arc<antecedent_core::execution::AdmissionLease>,
}
impl PartialEq for AdmittedWindowNamespace {
    fn eq(&self, other: &Self) -> bool {
        self.entries == other.entries
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct BodyFrame {
    /// The exact population-bound query hashed by the compiled program.
    query: Arc<CausalQueryWire>,
    /// Identification certificate the program was compiled with (cached
    /// products, mixture status aggregated), in its original query namespace.
    identification: Option<IdentificationResultWire>,
    /// Status of [`Self::identification`].
    identification_status: Option<IdentificationStatus>,
    /// Horizon-specific identification and unfolded variable namespaces.
    temporal_identification: Vec<TemporalIdentificationWire>,
    /// Window namespace of a mediation under a temporal ADMG or PAG, whose identification names
    /// its nodes by window coordinate.
    window_variables: Option<AdmittedWindowNamespace>,
    /// Bindings for named or custom populations the query references.
    registry: Option<antecedent_core::PopulationRegistry>,
}

impl CausalContract {
    /// The cached identification wire and temporal products, without numerical execution.
    ///
    /// # Errors
    /// A certificate whose canonical wire cannot be serialized.
    pub fn identification_details(&self) -> Result<serde_json::Value, CausalError> {
        Ok(serde_json::json!({
            "status": self.body.identification.as_ref().map(|r| r.status.as_str()),
            "method": self.identifier.as_deref(),
            "graph_class": self.graph_class.as_str(),
            "cases": self.body.identification.as_ref().map(|r| vec![serde_json::json!({"identification": r, "weight": 1.0})]).unwrap_or_default(),
            "temporal_identification": self.body.temporal_identification,
            "reasoning": reasoning_section(&self.reasoning),
        }))
    }
    /// Preview a transformation against this contract's identities.
    #[must_use]
    pub fn preview_transform(&self, intent: TransformIntent) -> TransformationReport {
        let mut obligations: Vec<ObligationRecord> = self
            .reasoning
            .assumptions
            .as_ref()
            .map(|slot| slot.obligations.iter().cloned().collect())
            .unwrap_or_default();
        if matches!(
            intent,
            TransformIntent::NewConditionalQuery | TransformIntent::FilterPopulation
        ) {
            obligations.push(preview_obligation(
                "transform.population_or_query",
                ObligationKind::CheckNotRun,
                "reidentify",
                "new target requires identification; a dataframe filter is not a certificate",
            ));
        }
        if intent == TransformIntent::AverageUnweightedClass {
            obligations.push(preview_obligation(
                "transform.unweighted_class_prior",
                ObligationKind::Uncheckable,
                "declared_class_prior",
                "enumeration weights are not a class prior; refuse probabilistic aggregation",
            ));
        }
        if intent == TransformIntent::Retarget {
            obligations.push(preview_obligation(
                "transform.retarget_score_table",
                ObligationKind::CheckNotRun,
                "retarget_overlap",
                "retarget reuses the prepared score table only within declared weight dependencies",
            ));
        }
        TransformationReport::new(
            intent,
            self.identities.refs(),
            intent_effects(intent).iter().cloned(),
            obligations,
        )
    }

    /// Capability report for cheap inspect / classify of this contract.
    #[must_use]
    pub fn capability(&self) -> OperationReport {
        let operation = if self.identities.identification_product.is_some() {
            OperationKind::Execute
        } else {
            OperationKind::Inspect
        };
        self.capability_for(operation)
    }

    /// Capability report for `operation`. Scoped ops do not invent matrix rows.
    #[must_use]
    pub fn capability_for(&self, operation: OperationKind) -> OperationReport {
        operation_report(self, operation)
    }

    /// Advertised identities, including the reuse layers this export carries.
    fn identities_wire(
        &self,
        execution: Option<[u8; 32]>,
    ) -> Result<ContractIdentitiesWire, CausalError> {
        let mut identities =
            ContractIdentitiesWire::try_from(&self.identities).map_err(|err| io_err(&err))?;
        identities.execution = execution;
        identities.score_reuse = self.score_reuse.map(|digest| *digest.as_bytes());
        identities.target_weights = self.target_weights.map(|digest| *digest.as_bytes());
        identities.checked_aipw_rows = self.checked_aipw_rows;
        Ok(identities)
    }

    fn section_from_payloads(
        &self,
        payloads: &ContractPayloads,
        sealed: SealedClaim,
        reuse: &ReuseSection,
    ) -> AnalysisResultContractWire {
        let SealedClaim { claim, execution, identities, reasoning, seal } = sealed;
        let program = &payloads.program;
        AnalysisResultContractWire {
            format: antecedent_io::CONTRACT_SECTION_FORMAT,
            identities,
            seal,
            target: TargetIdentityWire {
                format: IDENTITY_FORMAT,
                schema: program.target_schema.clone(),
                query: program.query.as_ref().clone(),
            },
            reasoning,
            graph_class: self.graph_class.as_str().into(),
            structure_source: self.structure_source.as_str().into(),
            identifier: self.identifier.as_ref().map(std::string::ToString::to_string),
            estimator: self.estimator.as_ref().map(std::string::ToString::to_string),
            claim: Some(claim_section(&claim)),
            identification: Some(program.identification.clone()),
            identification_product: program.identification_product.clone(),
            program: Some(program.program.clone()),
            inference_binding: Some(program.inference_binding.clone()),
            observation: Some(program.observation.clone()),
            data_snapshot: Some(payloads.data_snapshot.clone()),
            execution: Some(execution),
            score_reuse: reuse.score_reuse.clone(),
            adjusted_fit_reuse: reuse.adjusted_fit_reuse.clone(),
            target_weights: reuse.target_weights.clone(),
            checked_aipw_rows: reuse.checked_aipw_rows.clone(),
        }
    }
}

/// Score-reuse and row-weight layers an export carries beside the contract.
///
/// Both travel with their rehashable payload so an independent consumer can
/// re-derive them; both are advertised in the identities, hence under the seal
/// and the claim id.
#[derive(Default)]
pub struct ReuseSection {
    score_reuse: Option<ScoreReuseIdentityWire>,
    adjusted_fit_reuse: Option<antecedent_io::AdjustedFitReuseIdentityWire>,
    target_weights: Option<TargetWeightsSectionWire>,
    checked_aipw_rows: Option<antecedent_io::CheckedAipwRowsWire>,
}

/// The exact inputs and seal used to derive this claim, retained only for
/// assembly of the same execution record. Never shared across executions.
struct SealedClaim {
    claim: ClaimEnvelope,
    execution: ExecutionIdentityWire,
    identities: ContractIdentitiesWire,
    reasoning: ReasoningSectionWire,
    seal: [u8; 32],
}

/// One canonical derivation shared by native inspection records and artifacts.
struct ExecutedRecordParts {
    contract: CausalContract,
    compiled: Arc<CompiledContract>,
    sealed: SealedClaim,
    body: AnalysisResultWire,
    reuse: ReuseSection,
}

/// Refusal when row weights meet a snapshot or score table they do not index.
///
/// Built by [`crate::unsupported_reason!`] so the code is checked against
/// `contract/reason_codes.toml` at compile time instead of being spelled as a
/// raw `reason=…` prefix.
macro_rules! row_weights_bound_to_snapshot {
    () => {
        crate::unsupported_reason!(
            "row_weights_bound_to_snapshot",
            "row weights index the rows of the data snapshot and score table they were bound \
             to; this handle holds a different one"
        )
    };
}

mod reuse;

impl Study {
    /// Cheap structural inspection. Does not identify, fit, or execute.
    ///
    /// Identification-product and uncertainty slots are explicitly
    /// unavailable, whatever a prepared handle has cached on this study.
    ///
    /// # Errors
    ///
    /// Canonical-encoding failures.
    pub fn inspect(&self) -> Result<CausalContract, CausalError> {
        compile_contract(self, None)
    }

    /// Capability report from cheap inspect. Does not identify.
    ///
    /// # Errors
    ///
    /// Canonical-encoding failures.
    pub fn capability(&self) -> Result<OperationReport, CausalError> {
        Ok(self.inspect()?.capability())
    }
}

impl PreparedStudy {
    /// Cheap inspect of the bound study.
    ///
    /// Identification products are unavailable even when this handle has
    /// cached them; the
    /// record is the one [`Study::inspect`] returns before prepare. Use
    /// [`Self::contract`] for the prepared products.
    ///
    /// # Errors
    ///
    /// Canonical-encoding failures.
    pub fn inspect(&self) -> Result<CausalContract, CausalError> {
        self.study().inspect()
    }

    /// Contract built from cached identification products.
    ///
    /// # Errors
    ///
    /// Canonical-encoding failures.
    pub fn contract(&self) -> Result<CausalContract, CausalError> {
        Ok(self.compiled_contract()?.contract.clone())
    }

    fn compiled_contract(&self) -> Result<Arc<CompiledContract>, CausalError> {
        if let Some(cached) = self.contract_cache().get() {
            return Ok(Arc::clone(cached));
        }
        let (contract, payloads) =
            compile_with_payloads(self.study(), Some(self), Some(self.program_payloads()?))?;
        let compiled = Arc::new(CompiledContract::new(contract, payloads));
        // Keep compiled metadata, not potentially row-sized fitted laws or
        // participant/network exports. Those retain the ordinary on-demand
        // compilation path.
        let snapshot = &compiled.payloads.data_snapshot;
        if snapshot.distribution_factor_laws.is_some()
            || snapshot.nested_counterfactual_fit.is_some()
            || snapshot.interference.is_some()
            || snapshot.participants.is_some()
        {
            return Ok(compiled);
        }
        Ok(Arc::clone(self.contract_cache().get_or_init(|| compiled)))
    }

    /// Compiled contract of an execution under `refute` and `population`.
    ///
    /// The handle's own contract when both match the bound study. A retarget
    /// or different validation suite is compiled once and memoised beside the
    /// base contract, so it shares the base contract's lifetime and is dropped
    /// with it whenever the handle's state changes.
    fn compiled_contract_for(
        &self,
        refute: crate::RefuteSuite,
        population: Option<&TargetPopulation>,
    ) -> Result<Arc<CompiledContract>, CausalError> {
        if refute == self.study().settings.refute && population.is_none() {
            return self.compiled_contract();
        }
        let key = (refute, population.cloned());
        let base = self.contract_cache().get();
        if let Some(found) = base.and_then(|base| base.variants.get(&key)) {
            return Ok(found);
        }
        // Only a miss pays for the retargeted study and its compilation.
        let study =
            self.study_for_execution(refute, population).ok_or_else(|| CausalError::Compile {
                message: "retargeted study requested for the handle's own contract".into(),
            })?;
        let (contract, payloads) = compile_with_payloads(&study, Some(self), None)?;
        let compiled = Arc::new(CompiledContract::new(contract, payloads));
        Ok(match base {
            Some(base) => base.variants.insert(key, compiled),
            None => compiled,
        })
    }

    /// Program-side payloads of the bound study, compiled once per handle
    /// state: data-independent, so every estimate click reuses them.
    fn program_payloads(&self) -> Result<Arc<ProgramPayloads>, CausalError> {
        if let Some(cached) = self.program_cache().get() {
            return Ok(Arc::clone(cached));
        }
        let compiled = Arc::new(program_payloads_for(
            self.study(),
            self.plan().logical.record.estimator.as_deref(),
            self.program_binding(),
            self.posterior_programs(&self.study().query)?,
        )?);
        Ok(Arc::clone(self.program_cache().get_or_init(|| compiled)))
    }

    /// Contract a result from this handle is bound to: the bound study with
    /// the execution's validation suite and target population (a retarget),
    /// on the handle's current data.
    fn study_for_execution(
        &self,
        refute: crate::RefuteSuite,
        population: Option<&TargetPopulation>,
    ) -> Option<Study> {
        if refute == self.study().settings.refute && population.is_none() {
            return None;
        }
        let mut study = self.study().clone();
        study.settings.refute = refute;
        if let (Some(population), Some(target)) = (population, study.query.target_population_mut())
        {
            *target = population.clone();
        }
        Some(study)
    }

    /// Stamp the contract a result was executed under, on `data`.
    ///
    /// # Errors
    ///
    /// Canonical-encoding failures.
    pub(crate) fn executed_contract(
        &self,
        data: &DataInput,
        refute: crate::RefuteSuite,
        population: Option<&TargetPopulation>,
    ) -> Result<crate::result::ExecutedContract, CausalError> {
        let program = match self.study_for_execution(refute, population) {
            None => self.program_payloads()?,
            Some(study) => Arc::new(program_payloads_for(
                &study,
                self.plan().logical.record.estimator.as_deref(),
                if population.is_none() {
                    self.program_binding()
                } else {
                    CheckedProgramBinding::None
                },
                self.posterior_programs(&study.query)?,
            )?),
        };
        let snapshot = data_snapshot_wire(
            data,
            self.study().interference.as_ref(),
            self.study().declared.participants.as_ref(),
            missing_data::policy_wire(self.study()),
            compile::sampling_identity(
                self.study().declared.sampling_design,
                self.study().declared.score_dependence.as_ref(),
            ),
            &program.observation_digest,
        )?;
        let mut snapshot = snapshot;
        // Cheap inspection includes temporal nested moments even without a
        // prepared operation; capture that exact base before adding the
        // prepared-only replay evidence for tabular sources.
        if let DataInput::Temporal(series) | DataInput::Event(series) = data
            && let CausalQuery::NestedCounterfactual(query) = &self.study().query
        {
            snapshot.nested_counterfactual_fit = Some(temporal_nested_fit_wire(
                series,
                query,
                nested_prior_scale(&self.study().settings.inference),
            )?);
        }
        let inspection_data_snapshot =
            data_snapshot_digest(&snapshot).map_err(|err| io_err(&err))?;
        if let DataInput::Tabular(tabular) = data {
            let laws = self
                .distribution_factor_snapshot(tabular)?
                .or(self.functional_effect_factor_snapshot(tabular)?);
            let laws = match laws {
                Some(laws) => Some(laws),
                None => self
                    .functional_effect_response_factor_snapshots(tabular)?
                    .map(|snapshots| merge_response_factor_snapshots(&snapshots))
                    .transpose()?,
            };
            if let Some(laws) = laws {
                snapshot.distribution_factor_laws = Some(
                    antecedent_io::distribution_factor_laws_to_wire(&laws)
                        .map_err(|err| io_err(&err))?,
                );
            }
            if let Some(operation) = self.execution().nested_counterfactual() {
                snapshot.nested_counterfactual_fit =
                    Some(nested_counterfactual_fit_wire(tabular, operation)?);
            }
            if let Some(operation) = self.execution().linear_operation() {
                snapshot.linear_fit_moments = linear_fit_moments_wire(tabular, operation)?;
            }
            snapshot.cross_product_moments =
                compile::cross_product_moments_wire(tabular, self.execution())?;
        }
        let snapshot = data_snapshot_digest(&snapshot).map_err(|err| io_err(&err))?;
        Ok(crate::result::ExecutedContract {
            identities: program.identities(snapshot),
            inspection_data_snapshot,
            identity_scope: self.execution_identity_scope(),
            refute,
        })
    }

    fn execution_identity_scope(&self) -> crate::planner::lowered::ProgramIdentityScope {
        use crate::planner::lowered::ProgramIdentityScope;

        // Design lowering obtains this scope from CompileIdentity on the
        // same immutable query. Reuse that decision both when stamping a
        // result and when checking it, without rehashing the histories.
        if matches!(self.query(), CausalQuery::LongitudinalRegime(_))
            && let Some(lowered) = self.plan().lowered()
        {
            return lowered.identity_scope();
        }
        if crate::analysis::lowering::has_runtime_callback(self.query()) {
            ProgramIdentityScope::RuntimeCallbackDeclarationOnly
        } else {
            ProgramIdentityScope::Semantic
        }
    }

    /// Contract and claim of an execution of this handle, exactly as
    /// [`Self::encode_contracted_result`] exports them.
    ///
    /// A row-weight retarget reports its `RowWeights` target, never this
    /// handle's original population.
    ///
    /// # Errors
    ///
    /// See [`Self::contract_for_result`]; canonical-encoding failures.
    pub fn execution_contract(
        &self,
        result: &StudyResult,
        ctx: &ExecutionContext,
    ) -> Result<(CausalContract, ClaimEnvelope), CausalError> {
        self.execution_contract_with_quantity_labels(result, ctx, None)
    }

    /// Inspect the executed claim under explicit response measurement labels.
    ///
    /// Uses the same canonical claim derivation as export, without encoding an
    /// artifact or materializing its payload in a host language.
    ///
    /// # Errors
    /// Contract mismatches, unsupported response coordinates or canonical encoding failures.
    pub fn execution_contract_with_quantity_labels(
        &self,
        result: &StudyResult,
        ctx: &ExecutionContext,
        labels: Option<&antecedent_contract::ResponseCoordinateLabels<'_>>,
    ) -> Result<(CausalContract, ClaimEnvelope), CausalError> {
        let parts = self.execution_record_parts(result, ctx, labels)?;
        Ok((parts.contract, parts.sealed.claim))
    }

    /// Derive the executed native contract section and scientific body without
    /// encoding an artifact. Execution adapters can retain presentation metadata
    /// now so later inspection need not serialize or revisit native execution.
    ///
    /// # Errors
    /// The same identity, coordinate and claim checks as contracted export.
    pub fn execution_record_with_quantity_labels(
        &self,
        result: &StudyResult,
        ctx: &ExecutionContext,
        labels: Option<&antecedent_contract::ResponseCoordinateLabels<'_>>,
    ) -> Result<(AnalysisResultContractWire, AnalysisResultWire), CausalError> {
        let parts = self.execution_record_parts(result, ctx, labels)?;
        let section = parts.contract.section_from_payloads(
            &parts.compiled.payloads,
            parts.sealed,
            &parts.reuse,
        );
        Ok((section, parts.body))
    }

    fn execution_record_parts(
        &self,
        result: &StudyResult,
        ctx: &ExecutionContext,
        labels: Option<&antecedent_contract::ResponseCoordinateLabels<'_>>,
    ) -> Result<ExecutedRecordParts, CausalError> {
        let quantities = labels
            .map(|labels| {
                let response = result.response().ok_or_else(|| CausalError::Compile {
                    message: "scientific coordinates require a native response".into(),
                })?;
                antecedent_contract::response_coordinates(
                    response,
                    &|id| {
                        self.schema()
                            .variables()
                            .get(id.as_usize())
                            .map(|variable| variable.name.to_string())
                    },
                    labels,
                )
                .map_err(|refusal| CausalError::Compile {
                    message: format!("{}: {}", refusal.code, refusal.detail),
                })
            })
            .transpose()?;
        let (mut contract, compiled) = self.contract_and_payloads_for_result(result)?;
        let reuse = self.bind_reuse(&mut contract, result)?;
        let (sealed, body) = result.claim_with_body(&contract, ctx, quantities.as_deref())?;
        Ok(ExecutedRecordParts { contract, compiled, sealed, body, reuse })
    }

    /// The contract `result` was executed under, recompiled on this handle.
    ///
    /// Refuses a result that no prepared handle executed, a result from
    /// another program, and a result computed on a different data snapshot
    /// than the one this handle now binds.
    ///
    /// # Errors
    ///
    /// [`CausalError::Conflict`] on any identity mismatch; canonical-encoding
    /// failures.
    pub fn contract_for_result(&self, result: &StudyResult) -> Result<CausalContract, CausalError> {
        Ok(self.contract_and_payloads_for_result(result)?.0)
    }

    fn contract_and_payloads_for_result(
        &self,
        result: &StudyResult,
    ) -> Result<(CausalContract, Arc<CompiledContract>), CausalError> {
        if result.executed_contract.as_ref().is_some_and(|stamp| {
            stamp.identity_scope
                == crate::planner::lowered::ProgramIdentityScope::RuntimeCallbackDeclarationOnly
        }) || self.execution_identity_scope()
            == crate::planner::lowered::ProgramIdentityScope::RuntimeCallbackDeclarationOnly
        {
            return Err(CausalError::Unsupported {
                message: "a runtime callback declaration cannot establish a portable result contract",
            });
        }
        let executed = result.executed_contract.as_ref().ok_or(CausalError::Conflict {
            what: "result",
            detail: "result was not executed by a prepared handle",
        })?;
        let retargeted = result.retarget_population();
        let compiled = self.compiled_contract_for(executed.refute, retargeted.as_ref())?;
        if let Some(binding) = &result.extras.row_weights {
            // Row weights index the rows of one snapshot and one score table.
            // Re-derive the binding here, before the identity comparison, so
            // the refusal names the weights rather than the snapshot layer.
            let rebound = self.row_weights_binding(&binding.weights, &binding.depends_on)?;
            if rebound.identity.data_snapshot != binding.identity.data_snapshot
                || rebound.identity.score_reuse != binding.identity.score_reuse
            {
                return Err(row_weights_bound_to_snapshot!());
            }
            if rebound != *binding {
                return Err(CausalError::Conflict {
                    what: "target_weights",
                    detail: "row weights do not match their recorded target-weights identity",
                });
            }
        }
        let ours = compiled.contract.identities;
        let theirs = executed.identities;
        if ours.data_snapshot != theirs.data_snapshot {
            return Err(CausalError::Conflict {
                what: "data_snapshot",
                detail: "result was computed on a different data snapshot than this handle binds",
            });
        }
        if ours != theirs {
            return Err(CausalError::Conflict {
                what: "program",
                detail: "result was not executed under this prepared contract",
            });
        }
        let mut contract = compiled.contract.clone();
        bind_graphless_reasoning(&mut contract, result)?;
        // Interference is on the geometric support axis: its contract keeps the
        // geometric `InterferenceQuery` coordinate and calibration basis. The
        // off-axis exposure-contrast interval support is carried instead in
        // `interference_inference.graphless_support_status`, wired to the
        // artifact and revalidated by `validate_result`, so it is never a
        // separate matrix coordinate that would break calibration verification.
        //
        // `local_polynomial_ratio` is deliberately treated the same way and has
        // no arm here. Its execute support surfaces on the per-fit
        // `LocalPolynomialRatioWire.graphless_support_status` field, which
        // `validate_result` independently rechecks against the published
        // interval, mirroring the interference precedent. It carries no
        // `graphless:local_polynomial_ratio/...` matrix coordinate (no route or
        // Python assertion expects one), so it stays off the matrix axis.
        Ok((contract, compiled))
    }

    /// Shared-design key: folds and covariates, not per-query nuisance fits.
    ///
    /// # Errors
    ///
    /// Canonical-encoding failures.
    pub fn batch_share_identity(
        &self,
    ) -> Result<Option<antecedent_core::SemanticDigest>, CausalError> {
        let Some(shared) = self.shared_design() else {
            return Ok(None);
        };
        let identities = self.contract()?.identities;
        let adjustment: &[antecedent_core::VariableId] =
            shared.covariate.as_ref().map_or(&[], |cov| cov.adjustment_set.as_ref());
        let wire = ScoreReuseIdentityWire::batch_share(
            identities.data_snapshot,
            &shared.fold_ids,
            shared.n_folds,
            adjustment,
        );
        Ok(Some(score_reuse_digest(&wire).map_err(|err| io_err(&err))?))
    }

    /// Pure transformation preview bound to this handle's program identity.
    ///
    /// The preview reports the refusal the apply raises when this handle
    /// cannot perform the transformation at all (a retarget on a study with no
    /// prepared score table), from the same check the apply runs
    /// ([`Self::transform_capability`]). Data-dependent checks — schema
    /// compatibility of refreshed data, retarget weights, dependencies and
    /// weighted overlap — can only run at apply and stay as obligations.
    ///
    /// # Errors
    ///
    /// Canonical-encoding failures while reading the contract.
    pub fn preview_transform(
        &self,
        intent: TransformIntent,
    ) -> Result<TransformationReport, CausalError> {
        let report = self.contract()?.preview_transform(intent);
        Ok(match self.transform_capability(intent) {
            Ok(()) => report,
            Err(refusal) => report.refused_on_handle(refusal.to_string()),
        })
    }

    /// Encode an executed result with a verified contract section.
    ///
    /// The result must have been executed by this handle, under its current
    /// program and on its current data snapshot; see
    /// [`Self::contract_for_result`].
    ///
    /// # Errors
    ///
    /// [`CausalError::Conflict`] for a result from another program or data
    /// snapshot, canonical-encoding failures, or mass totals that do not
    /// conserve.
    pub fn encode_contracted_result(
        &self,
        result: &StudyResult,
        artifact_id: &str,
        ctx: &ExecutionContext,
    ) -> Result<Vec<u8>, CausalError> {
        self.encode_contracted_result_with_quantity_labels(result, artifact_id, ctx, None)
    }

    /// Encode an executed result exactly as [`Self::encode_contracted_result`]
    /// does and additionally embed the complete original table as a
    /// full-source witness section, so a later verifier can replay the fit from
    /// the artifact alone.
    ///
    /// The witness carries every column of `data`, including columns the
    /// analysis did not use, and may expose sensitive rows to anyone who can
    /// read the artifact. Only an explicit call embeds it: the default export
    /// stays compact. The section carries and binds the source. For a
    /// cross-fitted DR-learner execution that declares a replayable operation
    /// it is also what lets a consumer replay the fit: the export itself runs
    /// that replay and fails when it does not reproduce the result, and a
    /// consumer that replays it successfully no longer reports the missing
    /// estimator operation. For every other execution it does not change what
    /// a consumer accepts or leaves unresolved.
    ///
    /// `data` must be the table the contract's data snapshot records: its
    /// storage content digest must equal the snapshot's single partition
    /// digest. A table that differs is a conflict, never a silent compact
    /// export. Only unweighted, unmasked tables of finite `Float64` columns
    /// can be carried.
    ///
    /// # Errors
    ///
    /// [`CausalError::Unsupported`] for a study whose data is not tabular,
    /// [`CausalError::Conflict`] when `data` is not the snapshotted table, a
    /// serialization error for a table the witness cannot carry exactly or
    /// that exceeds the witness limits, and the errors of
    /// [`Self::encode_contracted_result`].
    pub fn encode_contracted_result_with_source(
        &self,
        result: &StudyResult,
        data: &antecedent_data::TabularData,
        artifact_id: &str,
        ctx: &ExecutionContext,
    ) -> Result<Vec<u8>, CausalError> {
        let (section, body) = self.execution_record_with_quantity_labels(result, ctx, None)?;
        let snapshot = section.data_snapshot.as_ref().ok_or(CausalError::Conflict {
            what: "data_snapshot",
            detail: "the contract records no data snapshot to bind a source to",
        })?;
        if snapshot.modality != "tabular" {
            return Err(CausalError::Unsupported {
                message: "a full-source witness is only carried for tabular studies; this study's data modality is not tabular",
            });
        }
        let [partition] = snapshot.partitions.as_slice() else {
            return Err(CausalError::Conflict {
                what: "data_snapshot",
                detail: "a tabular snapshot must have exactly one partition to bind a source to",
            });
        };
        if data.storage().content_digest() != partition.content {
            return Err(CausalError::Conflict {
                what: "source",
                detail: "the data's content digest differs from the contract's data snapshot",
            });
        }
        let witness = antecedent_io_core::SourceWitnessWire::from_storage(data.storage())
            .map_err(|err| io_err(&antecedent_io::IoError::from(err)))?;
        let names: Vec<String> =
            self.schema().variables().iter().map(|variable| variable.name.to_string()).collect();
        let unit = result.unit().map(|unit| (unit.kind(), unit.record_id()));
        let artifact = antecedent_io_core::encode_analysis_result_artifact_with_unit(
            &body,
            names,
            artifact_id,
            Some(&section),
            Some(&witness),
            Some(&result.method_records()),
            unit.as_ref().map(|(kind, id)| (*kind, id.as_str())),
        )
        .map_err(|err| io_err(&err))?;
        let mut bytes = Vec::new();
        artifact.write_to(&mut bytes).map_err(|err| io_err(&err))?;
        Ok(bytes)
    }

    /// Encode an executed response with explicitly declared measurement semantics.
    /// Native response structure determines variable, regime, horizon and functional;
    /// the caller declares units, population and transform. Coordinates are included
    /// in the checked result digest before sealing its claim.
    ///
    /// # Errors
    /// The ordinary contracted-result errors, absent response or undescribed coordinates.
    pub fn encode_contracted_result_with_quantity_labels(
        &self,
        result: &StudyResult,
        artifact_id: &str,
        ctx: &ExecutionContext,
        labels: Option<&antecedent_contract::ResponseCoordinateLabels<'_>>,
    ) -> Result<Vec<u8>, CausalError> {
        let (section, body) = self.execution_record_with_quantity_labels(result, ctx, labels)?;
        let names: Vec<String> =
            self.schema().variables().iter().map(|variable| variable.name.to_string()).collect();
        let unit = result.unit().map(|unit| (unit.kind(), unit.record_id()));
        let artifact = antecedent_io_core::encode_analysis_result_artifact_with_unit(
            &body,
            names,
            artifact_id,
            Some(&section),
            None,
            Some(&result.method_records()),
            unit.as_ref().map(|(kind, id)| (*kind, id.as_str())),
        )
        .map_err(|err| io_err(&err))?;
        let mut bytes = Vec::new();
        artifact.write_to(&mut bytes).map_err(|err| io_err(&err))?;
        Ok(bytes)
    }

    /// Apply a compatible-data refresh only if `preview` still binds this handle.
    ///
    /// Failed refresh leaves the original handle usable.
    ///
    /// # Errors
    ///
    /// Stale preview, schema mismatch, or estimation failure.
    pub fn apply_refresh(
        &mut self,
        preview: &TransformationReport,
        data: antecedent_data::TabularData,
        ctx: &ExecutionContext,
    ) -> Result<crate::result::StudyResult, CausalError> {
        self.require_bound_preview(preview, TransformIntent::CompatibleDataReplace, "refresh")?;
        self.refresh_in_place(data, ctx)
    }

    /// Apply retarget only if `preview` still binds this handle.
    ///
    /// # Errors
    ///
    /// Stale preview, missing score table, or retarget refusal.
    pub fn apply_retarget(
        &self,
        preview: &TransformationReport,
        weights: &[f64],
        depends_on: &[antecedent_core::VariableId],
        ctx: &ExecutionContext,
    ) -> Result<crate::result::StudyResult, CausalError> {
        self.require_bound_preview(preview, TransformIntent::Retarget, "retarget")?;
        self.retarget(weights, depends_on, ctx)
    }

    /// Capability report projected from the prepared contract.
    ///
    /// # Errors
    ///
    /// Canonical-encoding failures while reading the contract.
    pub fn capability(&self) -> Result<OperationReport, CausalError> {
        Ok(self.contract()?.capability_for(OperationKind::Execute))
    }

    /// Inspect ranking obligations without scoring.
    ///
    /// # Errors
    ///
    /// Unsupported support, missing identification product, or a width ranking
    /// across incomparable estimands.
    pub fn preview_rank_designs<A, O>(
        &self,
        objective: &crate::design::DesignObjective,
        candidates: &[crate::design::CandidateDesign],
        eval: &crate::design::DesignEvaluationContext<'_, A, O>,
        decision_target: Option<antecedent_core::SemanticDigest>,
    ) -> Result<crate::design::DesignRankPreview, CausalError>
    where
        A: Clone,
        O: Clone,
    {
        crate::design::preview_design_rank(
            &self.contract()?,
            objective,
            candidates,
            eval,
            decision_target,
        )
    }

    /// Compose the existing design ranker onto this prepared handle.
    ///
    /// # Errors
    ///
    /// Unsupported support, missing identification product, incomparable width
    /// targets, or ranker failure.
    pub fn rank_designs<A, O>(
        &self,
        ranker: &crate::design::DesignRanker,
        objective: &crate::design::DesignObjective,
        candidates: &[crate::design::CandidateDesign],
        eval: &crate::design::DesignEvaluationContext<'_, A, O>,
        ctx: &ExecutionContext,
    ) -> Result<crate::design::ScoredDesignRanking, CausalError>
    where
        A: Clone + Sync,
        O: Clone + Sync,
    {
        self.rank_designs_bound(ranker, objective, candidates, eval, ctx, None)
    }

    /// Rank after binding an optional decision target.
    ///
    /// A width ranking across a different target is refused unless the caller
    /// uses a common decision utility instead of width.
    ///
    /// # Errors
    ///
    /// Unsupported support, missing identification product, incomparable width
    /// targets, or ranker failure.
    pub fn rank_designs_bound<A, O>(
        &self,
        ranker: &crate::design::DesignRanker,
        objective: &crate::design::DesignObjective,
        candidates: &[crate::design::CandidateDesign],
        eval: &crate::design::DesignEvaluationContext<'_, A, O>,
        ctx: &ExecutionContext,
        decision_target: Option<antecedent_core::SemanticDigest>,
    ) -> Result<crate::design::ScoredDesignRanking, CausalError>
    where
        A: Clone + Sync,
        O: Clone + Sync,
    {
        crate::design::rank_designs_bound(
            &self.contract()?,
            ranker,
            objective,
            candidates,
            eval,
            ctx,
            decision_target,
        )
    }

    fn require_bound_preview(
        &self,
        preview: &TransformationReport,
        intent: TransformIntent,
        action: &'static str,
    ) -> Result<(), CausalError> {
        let contract = self.contract()?;
        if preview.intent != intent || !preview.binds_contract(&contract.identities) {
            return Err(CausalError::Compile {
                message: format!(
                    "{}{}: {}: {action} preview does not bind the current prepared contract",
                    crate::error::REASON_PREFIX,
                    antecedent_core::reason_code!("invalid_argument"),
                    antecedent_core::reason_details::prepared_refresh::PREVIEW_NOT_BOUND,
                ),
            });
        }
        Ok(())
    }
}

impl PreparedBatch {
    /// Shared-design key for the batch. Equal across plans; not a nuisance key.
    ///
    /// # Errors
    ///
    /// Canonical-encoding failures.
    pub fn batch_share_identity(
        &self,
    ) -> Result<Option<antecedent_core::SemanticDigest>, CausalError> {
        match self.plans().first() {
            Some(plan) => plan.batch_share_identity(),
            None => Ok(None),
        }
    }
}

fn io_err(err: &antecedent_io::IoError) -> CausalError {
    CausalError::rejected(err.clone())
}

/// Data-independent layers of a contract: target through observation.
///
/// A prepared handle compiles these once per handle state; every estimate
/// click only adds its data snapshot.
#[derive(Clone, Debug)]
pub(crate) struct ProgramPayloads {
    // Keep the hashed target split so the body and program can share its
    // declaration without retaining the rest of the program in a contract.
    target_schema: antecedent_io::SchemaWire,
    query: Arc<CausalQueryWire>,
    identification: IdentificationIdentityWire,
    identification_product: Option<IdentificationProductWire>,
    program: ProgramIdentityWire,
    inference_binding: InferenceBindingWire,
    observation: ObservationIdentityWire,
    target_digest: antecedent_core::SemanticDigest,
    identification_digest: antecedent_core::SemanticDigest,
    identification_product_digest: Option<antecedent_core::SemanticDigest>,
    program_digest: antecedent_core::SemanticDigest,
    inference_binding_digest: antecedent_core::SemanticDigest,
    observation_digest: antecedent_core::SemanticDigest,
}

impl ProgramPayloads {
    /// Borrow the producer's already compiled, population-bound query wire.
    pub(crate) fn retained_query_wire(&self) -> &antecedent_io::CausalQueryWire {
        &self.query
    }

    pub(crate) fn identities(
        &self,
        data_snapshot: antecedent_core::SemanticDigest,
    ) -> ContractIdentities {
        ContractIdentities::new(
            self.target_digest,
            self.identification_digest,
            self.identification_product_digest,
            Some(self.program_digest),
            self.inference_binding_digest,
            self.observation_digest,
            data_snapshot,
        )
    }
}

/// Base prepared contract. Never stores an execution's claim or result reasoning.
#[derive(Debug)]
pub(crate) struct CompiledContract {
    contract: CausalContract,
    payloads: ContractPayloads,
    /// Contracts of executions under another validation suite or target
    /// population, compiled on first use.
    variants: VariantContracts,
}

impl CompiledContract {
    fn new(contract: CausalContract, payloads: ContractPayloads) -> Self {
        Self { contract, payloads, variants: VariantContracts::default() }
    }
}

type VariantKey = (crate::RefuteSuite, Option<TargetPopulation>);

/// Memo of retargeted compiled contracts, keyed by validation suite and population.
#[derive(Debug, Default)]
struct VariantContracts(
    std::sync::Mutex<std::collections::HashMap<VariantKey, Arc<CompiledContract>>>,
);

impl VariantContracts {
    fn get(&self, key: &VariantKey) -> Option<Arc<CompiledContract>> {
        let map = self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        map.get(key).map(Arc::clone)
    }

    /// Store `compiled` unless a concurrent caller stored one first; return the retained one.
    fn insert(&self, key: VariantKey, compiled: Arc<CompiledContract>) -> Arc<CompiledContract> {
        let mut map = self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        Arc::clone(map.entry(key).or_insert(compiled))
    }
}

#[derive(Clone, Debug)]
struct ContractPayloads {
    program: Arc<ProgramPayloads>,
    data_snapshot: DataSnapshotIdentityWire,
    identities: ContractIdentities,
}

#[cfg(test)]
mod tests {
    use super::*;
    use antecedent_core::{AverageEffectQuery, Diagnostic, DiagnosticKind, DiagnosticSeverity};

    #[test]
    fn compiled_body_shares_the_hashed_panel_declaration() {
        let ids: Vec<Arc<str>> = (0..128).map(|i| Arc::from(format!("s{}", i % 64))).collect();
        let query = antecedent_core::PanelDidQuery::new(
            antecedent_core::VariableId::from_raw(0),
            (0..128).map(|i| i % 2 == 0).collect::<Vec<_>>(),
            (0..128).map(|i| i >= 64).collect::<Vec<_>>(),
            ids.clone(),
            ids,
        );
        let y = (0..128).map(|i| f64::from(i % 11)).collect::<Vec<_>>();
        let data = antecedent_data::TabularData::from_f64_columns([("y", y.as_slice())]).unwrap();
        let ctx = ExecutionContext::for_tests(23);
        let prepared = Study::tabular(data).query(query).build().unwrap().prepare(&ctx).unwrap();
        let compiled = prepared.compiled_contract().unwrap();
        let program = &compiled.payloads.program;
        assert!(Arc::ptr_eq(&program.query, &compiled.contract.body.query));
        let result = prepared.estimate_retained(&ctx).unwrap();
        let (mut section, body) =
            prepared.execution_record_with_quantity_labels(&result, &ctx, None).unwrap();
        assert_eq!(section.target.query, body.query);
        assert_eq!(section.target.query, body.identification.query);
        assert_eq!(section.target.question_digest().unwrap(), program.target_digest);
        drop(prepared);
        assert_eq!(program.retained_query_wire(), &body.query);
    }

    #[test]
    fn response_interval_component_follows_the_interval_tag_not_the_inference_mode() {
        assert_eq!(
            response_interval_component(IntervalInterpretation::Credible, "posterior", "sampling"),
            (UncertaintySource::Parameter, "posterior")
        );
        assert_eq!(
            response_interval_component(
                IntervalInterpretation::Confidence,
                "posterior",
                "sampling"
            ),
            (UncertaintySource::Sampling, "sampling")
        );
    }
    use antecedent_identify::{
        CAPPED_COMPLETION_DIAGNOSTIC_CODE, DerivationTrace, GraphIdentificationCase,
        IdentificationPerformanceRecord, ProbabilityMass,
    };

    fn case(
        status: IdentificationStatus,
        weight: f64,
        capped: bool,
    ) -> GraphIdentificationCase<u32> {
        let diagnostics = if capped {
            vec![Diagnostic::new(
                CAPPED_COMPLETION_DIAGNOSTIC_CODE,
                DiagnosticKind::Execution,
                DiagnosticSeverity::Warning,
                "completion enumeration exceeded its budget",
            )]
        } else {
            Vec::new()
        };
        GraphIdentificationCase {
            graph: 0,
            result: IdentificationResult::from_parts(
                antecedent_identify::IdentificationResultParts {
                    status,
                    query: CausalQuery::AverageEffect(AverageEffectQuery::binary_ate(
                        antecedent_core::VariableId::from_raw(0),
                        antecedent_core::VariableId::from_raw(1),
                    )),
                    estimands: Vec::new(),
                    arena: antecedent_expr::CausalExprArena::new(),
                    derivation: DerivationTrace::default(),
                    required_assumptions: AssumptionSet::default(),
                    diagnostics,
                    performance: IdentificationPerformanceRecord::default(),
                    hedge: None,
                },
            ),
            weight: ProbabilityMass(weight),
        }
    }

    #[test]
    fn graph_slot_normalizes_samples_and_refuses_malformed_shape() {
        use antecedent_prob::{GraphIdentFlag, WeightedGraphSamples};
        for scale in [f64::MIN_POSITIVE, 1.0, 1e300] {
            let graphs = WeightedGraphSamples::new(
                vec![scale, scale],
                vec![GraphIdentFlag::Identified, GraphIdentFlag::Unidentified],
                vec![1, 2],
            )
            .unwrap();
            let slot =
                slot_from_graph_samples(IdentificationStatus::GraphDependent, &graphs, false);
            assert_eq!(slot.identified_mass.to_bits(), 0.5_f64.to_bits());
            assert_eq!(slot.unidentified_mass.to_bits(), 0.5_f64.to_bits());
            assert_eq!(slot.incomplete_search_mass.to_bits(), 0.0_f64.to_bits());
            assert!(slot.full_mass_scope);
            let capped =
                slot_from_graph_samples(IdentificationStatus::GraphDependent, &graphs, true);
            assert!(!capped.full_mass_scope);
            assert!(capped.search_capped);
        }
        let mut malformed = WeightedGraphSamples::new(
            vec![1.0, 1.0],
            vec![GraphIdentFlag::Identified, GraphIdentFlag::Unidentified],
            vec![1, 2],
        )
        .unwrap();
        malformed.identified = Arc::from([GraphIdentFlag::Identified]);
        let slot = slot_from_graph_samples(
            IdentificationStatus::NonparametricallyIdentified,
            &malformed,
            false,
        );
        assert_eq!(slot.identified_mass.to_bits(), 0.0_f64.to_bits());
        assert_eq!(slot.unidentified_mass.to_bits(), 0.0_f64.to_bits());
        assert_eq!(slot.incomplete_search_mass.to_bits(), 1.0_f64.to_bits());
        assert!(!slot.full_mass_scope);
    }

    #[test]
    fn capped_completions_are_incomplete_search_not_unidentified_mass() {
        let envelope = IdentificationEnvelope::from_cases(vec![
            case(IdentificationStatus::NonparametricallyIdentified, 0.5, false),
            case(IdentificationStatus::NotIdentified, 0.25, false),
            case(IdentificationStatus::NotIdentified, 0.25, true),
        ]);
        let slot = slot_from_envelope(envelope.status, &envelope, "completion_enumeration", false);
        assert!((slot.identified_mass - 0.5).abs() < 1e-12, "{slot:?}");
        assert!((slot.unidentified_mass - 0.25).abs() < 1e-12, "{slot:?}");
        assert!((slot.incomplete_search_mass - 0.25).abs() < 1e-12, "{slot:?}");
        assert!(slot.search_capped);
        assert!(!slot.full_mass_scope);
        antecedent_io::validate_mixture_masses(
            slot.identified_mass,
            slot.unidentified_mass,
            slot.unevaluable_mass,
            slot.incomplete_search_mass,
        )
        .expect("masses conserve");
    }

    // Exact 0.0 / 1.0 are the facts under test: no capped case contributes
    // exactly no mass, and an unexamined envelope is entirely incomplete.
    #[test]
    fn a_complete_envelope_reports_no_incomplete_search_mass() {
        let envelope = IdentificationEnvelope::from_cases(vec![
            case(IdentificationStatus::NonparametricallyIdentified, 0.5, false),
            case(IdentificationStatus::NotIdentified, 0.5, false),
        ]);
        let slot = slot_from_envelope(envelope.status, &envelope, "completion_enumeration", false);
        assert_eq!(slot.incomplete_search_mass.abs().to_bits(), 0.0_f64.to_bits());
        assert!((slot.unidentified_mass - 0.5).abs() < 1e-12);
        assert!(slot.full_mass_scope);
        assert!(!slot.search_capped);
    }

    #[test]
    fn identification_mass_comes_from_structured_fields_not_prose() {
        let prose = Diagnostic::new(
            "estimate.pag.nonidentified_prior",
            DiagnosticKind::Scientific,
            DiagnosticSeverity::Warning,
            "Pag not identified; returning prior-predictive draws (unidentified_mass=0.8)",
        );
        assert_eq!(
            diagnostic_masses(std::slice::from_ref(&prose)).unwrap(),
            None,
            "prose is not a mass field"
        );
        let unidentified_only = prose.clone().with_fields([("unidentified_mass", "0.8")]);
        assert_eq!(
            diagnostic_masses(&[unidentified_only]).unwrap().map(|m| m.unidentified),
            Some(0.8)
        );
        let mixture = prose.with_fields([("identified_mass", "1"), ("unidentified_mass", "3")]);
        assert_eq!(diagnostic_masses(&[mixture]).unwrap().map(|m| m.unidentified), Some(0.75));
    }

    // Exact 0.0 / 1.0 are the facts under test: no capped case contributes
    // exactly no mass, and an unexamined envelope is entirely incomplete.
    #[test]
    fn nothing_examined_is_not_proof_of_non_identification() {
        let envelope: IdentificationEnvelope<u32> = IdentificationEnvelope::from_cases(Vec::new());
        let slot = slot_from_envelope(envelope.status, &envelope, "completion_enumeration", true);
        assert_eq!(slot.unidentified_mass.abs().to_bits(), 0.0_f64.to_bits());
        assert_eq!(slot.incomplete_search_mass.to_bits(), 1.0_f64.to_bits());
        assert!(!slot.full_mass_scope);
        assert!(slot.search_capped);
    }

    #[test]
    fn envelope_mass_is_scale_free_and_does_not_promote_status() {
        let envelope = IdentificationEnvelope::from_cases(vec![
            case(IdentificationStatus::NonparametricallyIdentified, 0.5, false),
            case(IdentificationStatus::NotIdentified, 0.5, false),
        ]);
        let slot = slot_from_envelope(
            IdentificationStatus::GraphDependent,
            &envelope,
            "completion_enumeration",
            false,
        );
        assert_eq!(slot.status, IdentificationStatus::GraphDependent);
        assert_eq!(slot.identified_mass.to_bits(), 0.5_f64.to_bits());
        let scaled = IdentificationEnvelope::from_cases(vec![
            case(IdentificationStatus::NonparametricallyIdentified, 2.0, false),
            case(IdentificationStatus::NotIdentified, 2.0, false),
        ]);
        let scaled_slot =
            slot_from_envelope(envelope.status, &scaled, "completion_enumeration", false);
        assert_eq!(scaled_slot.identified_mass.to_bits(), slot.identified_mass.to_bits());
        assert_eq!(scaled_slot.unidentified_mass.to_bits(), slot.unidentified_mass.to_bits());
        assert_eq!(scaled_slot.full_mass_scope, slot.full_mass_scope);
        // Identified mass does not raise a weaker supplied status.
        let promoted = slot_from_envelope(
            IdentificationStatus::NotIdentified,
            &IdentificationEnvelope::from_cases(vec![case(
                IdentificationStatus::NonparametricallyIdentified,
                1.0,
                false,
            )]),
            "completion_enumeration",
            false,
        );
        assert_eq!(promoted.status, IdentificationStatus::NotIdentified);
        assert_eq!(promoted.identified_mass.to_bits(), 1.0_f64.to_bits());
        // Negative mass is not a proportion and is not full scope.
        let mut negative_envelope = IdentificationEnvelope::from_cases(vec![case(
            IdentificationStatus::NonparametricallyIdentified,
            1.0,
            false,
        )]);
        negative_envelope.identified_weight = ProbabilityMass(2.0);
        negative_envelope.unidentified_weight = ProbabilityMass(-1.0);
        let negative = slot_from_envelope(
            IdentificationStatus::NonparametricallyIdentified,
            &negative_envelope,
            "completion_enumeration",
            false,
        );
        assert!(!negative.full_mass_scope);
        assert_eq!(negative.identified_mass.to_bits(), 0.0_f64.to_bits());
        assert_eq!(negative.incomplete_search_mass.to_bits(), 1.0_f64.to_bits());
        assert_eq!(negative.status, IdentificationStatus::NonparametricallyIdentified);
    }
}

#[cfg(test)]
mod frontdoor_artifact_tests {
    use std::sync::Arc;

    use super::program_payloads_for;

    use antecedent_core::{
        AverageEffectQuery, CausalSchemaBuilder, ExecutionContext, MeasurementSpec, RoleHint,
        SmallRoleSet, ValueType,
    };
    use antecedent_data::{
        Float64Column, OwnedColumn, OwnedColumnarStorage, TableView, TabularData, ValidityBitmap,
    };
    use antecedent_estimate::{AnalyticSeKind, FrontDoorTwoStage};
    use antecedent_graph::Dag;

    use crate::{
        CausalError, Study, analysis::builder::RefuteSuite,
        analysis::prepared::CheckedProgramBinding, strategy_table::IdentifierId,
    };

    fn fixture() -> TabularData {
        let mut builder = CausalSchemaBuilder::new();
        for (name, hint) in [
            ("t", RoleHint::TreatmentCandidate),
            ("y", RoleHint::OutcomeCandidate),
            ("m", RoleHint::Context),
        ] {
            builder
                .add_variable(
                    name,
                    ValueType::Continuous,
                    SmallRoleSet::from_hint(hint),
                    None,
                    None,
                    MeasurementSpec::default(),
                )
                .unwrap();
        }
        let schema = builder.build().unwrap();
        let ids =
            [schema.id_of("t").unwrap(), schema.id_of("y").unwrap(), schema.id_of("m").unwrap()];
        let n = 160;
        let mut treatment = Vec::with_capacity(n);
        let mut mediator = Vec::with_capacity(n);
        let mut outcome = Vec::with_capacity(n);
        for i in 0..(n / 2) {
            let mediator_noise = ((i * 17 % 101) as f64 - 50.0) / 65.0;
            let outcome_noise = ((i * 31 % 97) as f64 - 48.0) / 42.0;
            for t in [0.0, 1.0] {
                treatment.push(t);
                mediator.push(0.8 * t + mediator_noise);
                outcome.push(2.0 * (0.8 * t + mediator_noise) + outcome_noise);
            }
        }
        let columns = [treatment, outcome, mediator]
            .into_iter()
            .zip(ids)
            .map(|(values, id)| {
                OwnedColumn::Float64(
                    Float64Column::new(id, Arc::from(values), ValidityBitmap::all_valid(n))
                        .unwrap(),
                )
            })
            .collect();
        TabularData::new(OwnedColumnarStorage::try_new(schema, columns, None, None).unwrap())
    }

    fn weighted_reuse_copies_the_weights(
        prepared: &crate::analysis::prepared::PreparedStudy,
        result: &crate::StudyResult,
    ) {
        let mut weighted = result.clone();
        let weight_digest = antecedent_core::SemanticDigest::from_bytes([9; 32]);
        weighted.extras.row_weights = Some(crate::result::RowWeightsBinding {
            weights: std::sync::Arc::from([1.0, 2.0]),
            depends_on: std::sync::Arc::from([]),
            identity: antecedent_io::TargetWeightsIdentityWire::new(
                &[1.0, 2.0],
                antecedent_core::SemanticDigest::from_bytes([1; 32]),
                antecedent_core::SemanticDigest::from_bytes([2; 32]),
                &[],
            ),
            target_weights: weight_digest,
        });
        let mut weighted_contract = prepared.contract().unwrap();
        let weighted_reuse = prepared.bind_reuse(&mut weighted_contract, &weighted).unwrap();
        assert_eq!(weighted_contract.target_weights, Some(weight_digest));
        assert_eq!(weighted_reuse.target_weights.expect("copied weights").values, vec![1.0, 2.0]);
        let doubled = antecedent_core::SemanticDigest::from_bytes([8; 32]);
        weighted.extras.row_weights.as_mut().unwrap().target_weights = doubled;
        let mut scaled = prepared.contract().unwrap();
        let scaled_reuse = prepared.bind_reuse(&mut scaled, &weighted).unwrap();
        assert_eq!(scaled.target_weights, Some(doubled));
        assert_ne!(scaled.target_weights, weighted_contract.target_weights);
        assert_eq!(scaled_reuse.target_weights.expect("copied weights").values, vec![1.0, 2.0]);
    }

    fn graphless_and_weighted_reuse_keep_their_standing(
        prepared: &crate::analysis::prepared::PreparedStudy,
        data: &TabularData,
        context: &ExecutionContext,
    ) {
        use antecedent_core::IdentificationStatus;
        let result = prepared.estimate(data, context).unwrap();
        let mut rebound = prepared.contract().unwrap();
        let before = rebound.support_status;
        super::bind_graphless_reasoning(&mut rebound, &result).unwrap();
        assert_eq!(rebound.support_status, before);
        let mut withheld_support = prepared.contract().unwrap();
        withheld_support.support_status = Some(crate::support::CellStatus::NotSupported);
        super::bind_graphless_reasoning(&mut withheld_support, &result).unwrap();
        assert_eq!(withheld_support.support_status, Some(crate::support::CellStatus::NotSupported));
        let history =
            crate::result::ResultPayload::HistoryMatch(crate::result::HistoryMatchEstimate {
                contrast: 0.0,
                standard_error: Some(0.1),
                weight_total: 1.0,
                matched_queries: std::sync::Arc::from([]),
                matched_donors: std::sync::Arc::from([]),
                differences: std::sync::Arc::from([]),
                pair_weights: std::sync::Arc::from([]),
                query_variances: std::sync::Arc::from([]),
                donor_variances: std::sync::Arc::from([]),
                unmatched_treated: std::sync::Arc::from([]),
                periods_matched: 0,
                pair_periods: std::sync::Arc::from([]),
                serial_standard_error: Some(0.1),
                interval_lower: Some(-0.2),
                interval_upper: Some(0.2),
                serial_bandwidth: 0,
                caliper: None,
                uncertainty: std::sync::Arc::from("none"),
            });
        let route = crate::support::UnitRef::Graphless {
            family: "history_match".into(),
            design: "within_period".into(),
            method: "matching".into(),
            inference_claim: "point".into(),
        };
        let mut admitted = result.clone();
        admitted.payload = history.clone();
        admitted.stamp_supported(route.clone());
        let mut graphless = prepared.contract().unwrap();
        super::bind_graphless_reasoning(&mut graphless, &admitted).unwrap();
        assert_eq!(graphless.support_status, Some(crate::support::CellStatus::Supported));
        let coordinate = "graphless:history_match/within_period/matching/point";
        match &graphless.reasoning.support {
            antecedent_contract::SlotAvailability::Available(slot) => {
                assert_eq!(slot.matrix_coordinate.as_deref(), Some(coordinate));
            }
            other => panic!("support slot unavailable: {other:?}"),
        }
        admitted.support_status = Some(crate::support::CellStatus::NotSupported);
        let mut reduced_support = prepared.contract().unwrap();
        super::bind_graphless_reasoning(&mut reduced_support, &admitted).unwrap();
        assert_eq!(reduced_support.support_status, Some(crate::support::CellStatus::NotSupported));
        match &reduced_support.reasoning.support {
            antecedent_contract::SlotAvailability::Available(slot) => {
                assert!(slot.matrix_coordinate.is_none());
            }
            other => panic!("support slot unavailable: {other:?}"),
        }
        let mut unmarked = result.clone();
        unmarked.payload = history;
        unmarked.stamp_supported(crate::support::UnitRef::Capability(crate::support::UnitId::new(
            "not-a-graphless-route",
        )));
        let mut refused_route = prepared.contract().unwrap();
        let before_refusal = refused_route.support_status;
        assert!(super::bind_graphless_reasoning(&mut refused_route, &unmarked).is_err());
        assert_eq!(refused_route.support_status, before_refusal);
        let reuse = prepared.bind_reuse(&mut rebound, &result).unwrap();
        assert!(reuse.target_weights.is_none());
        assert!(rebound.target_weights.is_none());
        weighted_reuse_copies_the_weights(prepared, &result);
        let (obligations, actions) =
            super::evidence_needs::derive(prepared.study(), Some(&result.identification));
        if result.identification.status != IdentificationStatus::NotIdentified {
            assert!(obligations.is_empty(), "an identified product derives no evidence needs");
            assert!(actions.is_empty());
        }
        let (obligations, _) = super::evidence_needs::derive(prepared.study(), None);
        assert!(obligations.is_empty());
    }

    #[test]
    fn contract_standing_is_not_promoted_by_a_preview_or_an_identified_product() {
        use antecedent_contract::TransformIntent;
        let data = fixture();
        let graph = Dag::from_named_edges(data.schema(), &[("t", "m"), ("m", "y")]).unwrap();
        let query = AverageEffectQuery::with_levels(
            data.schema().id_of("t").unwrap(),
            data.schema().id_of("y").unwrap(),
            0.0,
            1.0,
        );
        let study = Study::tabular(data.clone())
            .graph(graph)
            .query(query)
            .refute(RefuteSuite::None)
            .build()
            .unwrap();
        let context = ExecutionContext::for_tests(7);
        let prepared = study.prepare(&context).unwrap();
        let contract = prepared.contract().unwrap();
        let supported = super::reasoning::operation_report(&contract, crate::OperationKind::Export);
        match contract.support_status {
            Some(crate::support::CellStatus::Supported) => {
                assert_eq!(supported.applicability, crate::SemanticApplicability::Supported);
            }
            _ => {
                assert_ne!(supported.readiness, Some(crate::OperationReadiness::Executable));
            }
        }
        let mut withheld = prepared.contract().unwrap();
        withheld.support_status = Some(crate::support::CellStatus::NotSupported);
        let withheld_report =
            super::reasoning::operation_report(&withheld, crate::OperationKind::Export);
        assert_ne!(withheld_report.applicability, crate::SemanticApplicability::Supported);
        assert_ne!(withheld_report.readiness, Some(crate::OperationReadiness::Executable));
        let mut failed_check = prepared.contract().unwrap();
        failed_check.support_status = Some(crate::support::CellStatus::Supported);
        failed_check.reasoning.assumptions = antecedent_contract::SlotAvailability::Available(
            antecedent_contract::AssumptionSlot::new([antecedent_contract::ObligationRecord::new(
                "support.failed",
                antecedent_contract::ObligationScope::Program,
                antecedent_core::AssumptionSource::UserDeclared,
                antecedent_contract::ObligationKind::FailedCheck,
                antecedent_core::AssumptionStatus::Declared,
                "the support check failed",
            )]),
        );
        let reduced =
            super::reasoning::operation_report(&failed_check, crate::OperationKind::Export);
        assert_eq!(reduced.applicability, crate::SemanticApplicability::Supported);
        assert_eq!(reduced.readiness, Some(crate::OperationReadiness::EmpiricalSupportFailed));
        assert_ne!(reduced.readiness, Some(crate::OperationReadiness::Executable));
        let unweighted = contract.preview_transform(TransformIntent::AverageUnweightedClass);
        assert!(
            unweighted.refused
                || unweighted.obligations.iter().any(|item| {
                    item.id.as_ref() == "transform.unweighted_class_prior" && item.is_unresolved()
                })
        );
        let replace = contract.preview_transform(TransformIntent::CompatibleDataReplace);
        assert!(
            replace
                .obligations
                .iter()
                .all(|item| item.id.as_ref() != "transform.unweighted_class_prior")
        );
        graphless_and_weighted_reuse_keep_their_standing(&prepared, &data, &context);
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "the test keeps the complete tampering procedure together"
    )]
    fn rehashed_frontdoor_procedure_tampering_is_refused_semantically() {
        let data = fixture();
        let graph = Dag::from_named_edges(data.schema(), &[("t", "m"), ("m", "y")]).unwrap();
        let query = AverageEffectQuery::with_levels(
            data.schema().id_of("t").unwrap(),
            data.schema().id_of("y").unwrap(),
            0.0,
            1.0,
        );
        let study = Study::tabular(data.clone())
            .graph(graph)
            .query(query)
            .identifier(IdentifierId::Frontdoor)
            .estimator(
                FrontDoorTwoStage::new()
                    .with_bootstrap_replicates(0)
                    .with_se_kind(AnalyticSeKind::Hc1),
            )
            .refute(RefuteSuite::None)
            .build()
            .unwrap();
        let context = ExecutionContext::for_tests(901);
        let prepared = study.prepare(&context).unwrap();
        let wrong_binding = program_payloads_for(
            prepared.study(),
            Some(crate::EstimatorId::Aipw.as_str()),
            CheckedProgramBinding::FrontDoor(
                &prepared.execution().frontdoor_linear().unwrap().preparation,
            ),
            None,
        );
        assert!(matches!(wrong_binding, Err(CausalError::Compile { .. })));
        let result = prepared.estimate(&data, &context).unwrap();
        let (record_section, record_body) =
            prepared.execution_record_with_quantity_labels(&result, &context, None).unwrap();
        let bytes = prepared.encode_contracted_result(&result, "frontdoor", &context).unwrap();
        let intact = antecedent_io::replay_analysis_result(&bytes).unwrap();
        // The checked lowering binds the program and the carried cross-product moments replay
        // the fitted point estimate, so the intact artifact verifies.
        assert!(intact.acceptance.accepts_as_replayed_program());

        let (artifact, _header, body) =
            antecedent_io::decode_analysis_result_artifact(&bytes).unwrap();
        let mut contract =
            antecedent_io::decode_analysis_result_contract(&artifact).unwrap().unwrap();
        assert_eq!(record_section, contract);
        assert_eq!(record_body, body);
        let lowering =
            contract.program.as_mut().unwrap().checked_frontdoor_lowering.as_mut().unwrap();
        lowering.procedure = "frontdoor_functional".into();
        let program_digest =
            antecedent_io::program_digest(contract.program.as_ref().unwrap()).unwrap();
        contract.identities.program = *program_digest.as_bytes();
        contract.seal = antecedent_io::contract_seal(
            &contract.identities,
            &contract.reasoning,
            &contract.graph_class,
            &contract.structure_source,
            contract.identifier.as_deref(),
            contract.estimator.as_deref(),
        )
        .unwrap();
        let claim = contract.claim.as_mut().unwrap();
        let result_digest = antecedent_io::result_digest(&body).unwrap();
        claim.claim_id = *antecedent_io::claim_digest(&antecedent_io::ClaimIdentityWire::new(
            contract.seal,
            claim,
            result_digest,
        ))
        .unwrap()
        .as_bytes();
        let payload = antecedent_io::to_cbor(&contract).unwrap();
        let (descriptor, section) = antecedent_io::pack_section(
            antecedent_io::CONTRACT_SECTION,
            "application/cbor",
            payload,
            antecedent_io::CompressPolicy::Auto,
        );
        let mut tampered = artifact;
        let section_index = tampered
            .manifest
            .sections
            .iter()
            .position(|descriptor| descriptor.id == antecedent_io::CONTRACT_SECTION)
            .unwrap();
        tampered.manifest.sections[section_index] = descriptor;
        tampered.sections[section_index] = section;
        let mut tampered_bytes = Vec::new();
        tampered.write_to(&mut tampered_bytes).unwrap();
        let consumed = antecedent_io::replay_analysis_result(&tampered_bytes).unwrap();
        assert!(!consumed.acceptance.accepts_as_replayed_program());
        assert!(
            consumed
                .acceptance
                .unresolved
                .iter()
                .any(|item| item.as_ref() == "program.frontdoor_binding"),
            "{:?}",
            consumed.acceptance.unresolved
        );
    }
}

#[cfg(test)]
mod checked_iv_artifact_tests {
    use std::sync::Arc;

    use antecedent_core::{
        AverageEffectQuery, CausalSchemaBuilder, ExecutionContext, MeasurementSpec, RoleHint,
        SmallRoleSet, ValueType,
    };
    use antecedent_data::{
        Float64Column, OwnedColumn, OwnedColumnarStorage, TableView, TabularData, ValidityBitmap,
    };
    use antecedent_estimate::{TwoStageLeastSquares, WaldIv};
    use antecedent_graph::Dag;

    use crate::{Study, analysis::builder::RefuteSuite, strategy_table::IdentifierId};

    fn fixture() -> TabularData {
        let mut builder = CausalSchemaBuilder::new();
        for (name, hint) in [
            ("z", RoleHint::InstrumentCandidate),
            ("t", RoleHint::TreatmentCandidate),
            ("y", RoleHint::OutcomeCandidate),
        ] {
            builder
                .add_variable(
                    name,
                    ValueType::Continuous,
                    SmallRoleSet::from_hint(hint),
                    None,
                    None,
                    MeasurementSpec::default(),
                )
                .unwrap();
        }
        let schema = builder.build().unwrap();
        let ids =
            [schema.id_of("z").unwrap(), schema.id_of("t").unwrap(), schema.id_of("y").unwrap()];
        let n = 160;
        let z = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect::<Vec<_>>();
        let t = z.clone();
        let y =
            (0..n).map(|i| 2.0 * t[i] + ((i * 17 % 31) as f64 - 15.0) / 20.0).collect::<Vec<_>>();
        let columns = [z, t, y]
            .into_iter()
            .zip(ids)
            .map(|(values, id)| {
                OwnedColumn::Float64(
                    Float64Column::new(id, Arc::from(values), ValidityBitmap::all_valid(n))
                        .unwrap(),
                )
            })
            .collect();
        TabularData::new(OwnedColumnarStorage::try_new(schema, columns, None, None).unwrap())
    }

    fn tamper_procedure(bytes: &[u8]) -> Vec<u8> {
        let (artifact, _header, body) =
            antecedent_io::decode_analysis_result_artifact(bytes).unwrap();
        let mut contract =
            antecedent_io::decode_analysis_result_contract(&artifact).unwrap().unwrap();
        let lowering = contract.program.as_mut().unwrap().checked_iv_lowering.as_mut().unwrap();
        lowering.procedure = if lowering.procedure == "wald" {
            "two_stage_least_squares".into()
        } else {
            "wald".into()
        };
        let digest = antecedent_io::program_digest(contract.program.as_ref().unwrap()).unwrap();
        contract.identities.program = *digest.as_bytes();
        contract.seal = antecedent_io::contract_seal(
            &contract.identities,
            &contract.reasoning,
            &contract.graph_class,
            &contract.structure_source,
            contract.identifier.as_deref(),
            contract.estimator.as_deref(),
        )
        .unwrap();
        let claim = contract.claim.as_mut().unwrap();
        let result_digest = antecedent_io::result_digest(&body).unwrap();
        claim.claim_id = *antecedent_io::claim_digest(&antecedent_io::ClaimIdentityWire::new(
            contract.seal,
            claim,
            result_digest,
        ))
        .unwrap()
        .as_bytes();
        let payload = antecedent_io::to_cbor(&contract).unwrap();
        let (descriptor, section) = antecedent_io::pack_section(
            antecedent_io::CONTRACT_SECTION,
            "application/cbor",
            payload,
            antecedent_io::CompressPolicy::Auto,
        );
        let mut artifact = artifact;
        let index = artifact
            .manifest
            .sections
            .iter()
            .position(|item| item.id == antecedent_io::CONTRACT_SECTION)
            .unwrap();
        artifact.manifest.sections[index] = descriptor;
        artifact.sections[index] = section;
        let mut out = Vec::new();
        artifact.write_to(&mut out).unwrap();
        out
    }

    #[test]
    fn checked_wald_and_binary_2sls_lowerings_bind_and_rehashed_procedure_tampering_fails() {
        let data = fixture();
        let graph = Dag::from_named_edges(data.schema(), &[("z", "t"), ("t", "y")]).unwrap();
        let query = AverageEffectQuery::binary_ate(
            data.schema().id_of("t").unwrap(),
            data.schema().id_of("y").unwrap(),
        );
        for (estimator, expected) in [(0_u64, "wald"), (1, "two_stage_least_squares")] {
            let study = Study::tabular(data.clone())
                .graph(graph.clone())
                .query(query.clone())
                .identifier(IdentifierId::Iv)
                .estimator(if estimator == 0 {
                    crate::EstimatorSpec::from(WaldIv::new().with_bootstrap_replicates(0))
                } else {
                    crate::EstimatorSpec::from(
                        TwoStageLeastSquares::new().with_bootstrap_replicates(0),
                    )
                })
                .refute(RefuteSuite::None)
                .build()
                .unwrap();
            let context = ExecutionContext::for_tests(903 + estimator);
            let prepared = study.prepare(&context).unwrap();
            let result = prepared.estimate(&data, &context).unwrap();
            let bytes = prepared.encode_contracted_result(&result, "iv", &context).unwrap();
            let intact = antecedent_io::replay_analysis_result(&bytes).unwrap();
            // The checked IV lowering binds the route and the carried cross-product moments
            // replay the published point estimate.
            assert!(intact.acceptance.accepts_as_replayed_program(), "{expected}");
            let (artifact, _, _) = antecedent_io::decode_analysis_result_artifact(&bytes).unwrap();
            let contract =
                antecedent_io::decode_analysis_result_contract(&artifact).unwrap().unwrap();
            assert_eq!(contract.program.unwrap().checked_iv_lowering.unwrap().procedure, expected);
            let tampered = tamper_procedure(&bytes);
            let consumed = antecedent_io::replay_analysis_result(&tampered).unwrap();
            assert!(
                !consumed.acceptance.accepts_as_replayed_program(),
                "{expected}: {:?}",
                consumed.acceptance.unresolved
            );
            assert!(
                consumed
                    .acceptance
                    .unresolved
                    .iter()
                    .any(|item| item.as_ref() == "program.checked_iv_binding")
            );
        }
    }
}
