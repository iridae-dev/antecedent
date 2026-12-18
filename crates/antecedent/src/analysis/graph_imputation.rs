//! Bounded compiled graph-selection imputation composite.
//!
//! The mixture weights the models of one treatment-to-outcome contrast. Under the root support
//! the empty adjustment set identifies it in every graph, so the graphs differ only in how the
//! other variables are modeled. Under the direct-effect support the treatment may have parents,
//! adjustment sets differ between graphs, and the mixture carries uncertainty about which
//! variables confound.
//! The support is further restricted to graphs whose treatment-to-outcome effect has a unique
//! minimal back-door adjustment set: a graph with several names no single operation. The
//! identifier's own output decides, through the same derivation the consumer applies, the
//! mixture weights are over the retained graphs only and the number excluded is sealed.
//! The compiler prepares every retained graph's own Bayesian g-computation operation and seals
//! each retained operation into the lowered program. Execution, replay and the measured
//! interval all run through the single native implementation in the I/O layer, which
//! re-derives each operation from its graph and refuses unless it equals the compiler's. The
//! interval is reported only through the measured route, which is calibrated exactly when a
//! current attesting coverage record covers the execution.
//! No external callback, likelihood or posterior is accepted.
use std::sync::Arc;

use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::graph_imputation_contract::{
    AtomOperation, GraphImputationParts, GraphImputationSource, MIN_IMPUTATIONS, MIN_ITERATIONS,
    MIN_POSTERIOR_DRAWS, MIN_ROWS, admission_bytes_for_atoms, labeled_dag_count,
    valid_variable_count,
};
use antecedent_core::{
    AverageEffectQuery, CanonicalWriter, ExecutionContext, SemanticDigest, VariableId,
};
use antecedent_data::{ImputationSpec, TableView, TabularData};
use antecedent_discovery::adjacency_mask::{AdjacencyMask, dag_from_adjacency_mask};
use antecedent_io::IoError;
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::measured_inference::MeasuredInference;
use antecedent_io::measured_inference::graph_candidate::{
    GraphPointReading, replay_point, retained_support_from_candidates,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;
use antecedent_stats::result_law::LawEvidence;

use super::RetainedOperation;
use super::lowering::graph_imputation::{LoweringInput, RetainedAtomBinding, lower};
use antecedent_core::search::{SearchBudget, SearchLimits};
mod wire;
pub use wire::{GraphImputationArtifact, GraphImputationExpectation, consume};

use super::program_handle::{
    CompiledProgramHandle, ProgramPublication, gate_named_program, gate_program,
};
use crate::planner::lowered::LoweredProgram;
use crate::{BayesianConfig, CausalError, EstimatorId, InferenceMode, RefuteSuite, Study};

pub use antecedent_core::graph_imputation_contract::GraphSupport as GraphImputationSupport;

fn invalid(message: impl std::fmt::Display) -> CausalError {
    let detail = format!("graph_imputation.candidate_refused: {message}");
    CausalError::Compile {
        message: format!(
            "{}{}: {detail}",
            antecedent_core::reason_code::PREFIX,
            antecedent_core::reason_code!("invalid_argument")
        ),
    }
}

fn support_refusal(refusal: antecedent_core::NotSupported) -> GraphImputationError {
    GraphImputationError::Engine(CausalError::from(refusal))
}

/// Pass the support gate of `handle`'s route before it executes.
///
/// # Errors
/// [`GraphImputationError::Engine`] carrying the `not_supported` refusal, in a release build.
pub(crate) fn require_handle_support<H>(
    ctx: &ExecutionContext,
    handle: &H,
) -> Result<ProgramPublication, GraphImputationError>
where
    H: CompiledProgramHandle + ?Sized,
{
    gate_program(ctx, handle).map_err(support_refusal)
}

/// [`require_handle_support`] for a decision route.
///
/// # Errors
/// As [`require_handle_support`].
pub(crate) fn require_decision_support<H>(
    ctx: &ExecutionContext,
    handle: &H,
) -> Result<ProgramPublication, GraphImputationError>
where
    H: CompiledProgramHandle + ?Sized,
{
    require_handle_support(ctx, handle)
}

/// The support gate of the compiled route `route`, for an entry point that holds no handle
/// (an artifact consumer that has just recompiled the program it replays).
///
/// # Errors
/// As [`require_handle_support`].
pub(crate) fn require_route_support(
    ctx: &ExecutionContext,
    route: &'static str,
) -> Result<ProgramPublication, GraphImputationError> {
    gate_named_program(ctx, route).map_err(support_refusal)
}

/// [`require_route_support`] for a decision route.
///
/// # Errors
/// As [`require_route_support`].
pub(crate) fn require_decision_route_support(
    ctx: &ExecutionContext,
    route: &'static str,
) -> Result<ProgramPublication, GraphImputationError> {
    require_route_support(ctx, route)
}

/// A refusal of the native replay, in the engine's own terms. Calibration never refuses: an
/// execution no record covers is reported with its calibration status.
fn replay_error(error: IoError) -> GraphImputationError {
    match error {
        IoError::Refused { code: "cancelled_no_claim", .. } => {
            CausalError::Cancelled { stage: "graph imputation replay" }.into()
        }
        IoError::Refused { code: "execution_resource_limit", message } => {
            CausalError::Resource { message }.into()
        }
        other => CausalError::from(other).into(),
    }
}

/// Native declaration only. Graph score, prior, inference, and mixture construction are fixed.
#[derive(Clone, Debug)]
pub struct GraphImputationSpec {
    /// Binary intervention variable.
    pub treatment: VariableId,
    /// Numeric outcome variable.
    pub outcome: VariableId,
    /// Predeclared graph support, a substantive assumption not inferred from data.
    pub support: GraphImputationSupport,
    /// Native chained-equations configuration.
    pub imputation: ImputationSpec,
    /// Column domains in schema order: zero continuous, one binary.
    pub domains: Arc<[u8]>,
    /// Number of child effect draws per graph.
    pub posterior_draws: u32,
    /// Positive conjugate-model prior scale.
    pub prior_scale: f64,
    /// Seed of the compiled child execution streams.
    pub execution_seed: u64,
}

/// The native compiler retains all graph atoms and their own proofs before running any imputation.
pub struct CompiledGraphImputation {
    source: TabularData,
    source_digest: [u8; 32],
    _lease: antecedent_core::execution::AdmissionLease,
    #[cfg(test)]
    atoms: Vec<RetainedAtomBinding>,
    lowered: Arc<LoweredProgram>,
    source_bytes: Arc<[u8]>,
}

impl CompiledProgramHandle for CompiledGraphImputation {
    fn program(&self) -> &Arc<LoweredProgram> {
        &self.lowered
    }
}

/// A numerical child failure remains distinct from graph non-identification.
#[derive(Debug, thiserror::Error)]
pub enum GraphImputationError {
    /// An existing engine refusal or execution error.
    #[error(transparent)]
    Engine(#[from] CausalError),
    /// The replayed execution reported no interval scalar.
    #[error("graph_imputation.interval_unsupported: the replay reported no interval")]
    IntervalUnavailable,
    /// A graph inside declared support did not have an identified effect proof.
    #[error("graph_imputation.supported_graph_unidentified: graph mask {mask}")]
    SupportedGraphNotIdentified {
        /// Exact graph mask for the refused proof.
        mask: AdjacencyMask,
    },
    /// The shared bounded search stopped with its resource receipt.
    #[error("{}", search_stopped_message(.0))]
    SearchStopped(antecedent_core::search::SearchReceipt),
    /// Some graphs had no finite score, so their mass is unknown.
    #[error("graph_imputation.unscorable: table {table}, {count} graphs")]
    Unscorable {
        /// Completed table index.
        table: u32,
        /// Graph count with no finite score.
        count: u64,
    },
    /// A completed table retained graph mass without an identified effect.
    #[error("graph_imputation.unidentified: table {table}, mass {mass}")]
    Unidentified {
        /// Completed table index.
        table: u32,
        /// Graph weight that was not identified.
        mass: f64,
    },
    /// One or more graph atoms failed or were skipped.
    #[error(
        "graph_imputation.atom_failure: table {table}, failed mass {failed_mass}, skipped mass {skipped_mass}: {reasons:?}"
    )]
    AtomFailures {
        /// Completed table index.
        table: u32,
        /// Graph weight whose execution failed.
        failed_mass: f64,
        /// Graph weight that was not executed.
        skipped_mass: f64,
        /// Graph masks and bounded reasons.
        reasons: Vec<(u64, String)>,
    },
}

/// The message of a stopped search: cancellation and an exhausted budget are different refusals.
fn search_stopped_message(receipt: &antecedent_core::search::SearchReceipt) -> String {
    if receipt.stop == antecedent_core::search::SearchStop::Cancelled {
        format!("graph_imputation.search_cancelled: {}", receipt.summary())
    } else {
        format!("graph_imputation.search_exhausted: {}", receipt.summary())
    }
}

impl GraphImputationError {
    /// The registered reason code of a refusal this error states itself; `None` for an engine
    /// error, which carries its own.
    #[must_use]
    pub fn reason_code(&self) -> Option<&'static str> {
        match self {
            Self::Engine(_) => None,
            Self::IntervalUnavailable => Some(antecedent_core::reason_code!("route_not_supported")),
            Self::SearchStopped(receipt) => {
                Some(if receipt.stop == antecedent_core::search::SearchStop::Cancelled {
                    antecedent_core::reason_code!("cancelled_no_claim")
                } else {
                    antecedent_core::reason_code!("execution_resource_limit")
                })
            }
            Self::SupportedGraphNotIdentified { .. } | Self::Unidentified { .. } => {
                Some(antecedent_core::reason_code!("effect_not_identified"))
            }
            Self::Unscorable { .. } | Self::AtomFailures { .. } => {
                Some(antecedent_core::reason_code!("invalid_argument"))
            }
        }
    }
}

/// Point and diagnostic SD are model-conditional; neither is an interval or calibrated authority.
pub struct GraphImputationPoint {
    /// Model-conditional point diagnostic.
    pub mean: f64,
    /// Model-conditional dispersion diagnostic, not a standard error.
    pub diagnostic_sd: f64,
    /// Identity of the retained execution.
    pub receipt: [u8; 32],
    program: [u8; 32],
    source: [u8; 32],
    /// Unidentified graph mass for each completed table.
    pub unidentified_by_table: Vec<f64>,
    bytes: Arc<[u8]>,
    ctx: ExecutionContext,
    reading: GraphPointReading,
}

impl GraphImputationPoint {
    fn replay(bytes: &[u8], ctx: &ExecutionContext) -> Result<Self, GraphImputationError> {
        let reading = replay_point(bytes, ctx).map_err(replay_error)?;
        Ok(Self {
            mean: reading.mean,
            diagnostic_sd: reading.diagnostic_sd,
            receipt: reading.receipt,
            program: reading.program,
            source: reading.source,
            unidentified_by_table: reading.unidentified_by_table.clone(),
            bytes: Arc::from(bytes),
            ctx: ctx.clone(),
            reading,
        })
    }

    /// Retained model-conditional posterior draws of the graph and
    /// imputation mixture. The rows include graph selection rerun on each
    /// completed table and child effect fitting; they are not a measured
    /// sampling law or a predictive law of the outcome.
    #[must_use]
    pub fn effect_draws(&self) -> &[f64] {
        &self.reading.draws
    }

    /// Export the mixture as a typed posterior law at an exact average-effect
    /// coordinate. The target population is a declaration because this source
    /// contains no verified population sampling frame. No coverage is granted.
    ///
    /// # Errors
    /// A coordinate naming another outcome or treatment contrast, an invalid
    /// source, or distribution-artifact refusal.
    pub fn effect_law(
        &self,
        quantity: ScientificQuantity,
    ) -> Result<DistributionArtifact, GraphImputationError> {
        let source = GraphImputationSource::decode(&self.bytes).map_err(|error| {
            GraphImputationError::Engine(CausalError::Compile { message: error.to_string() })
        })?;
        let parts = source.parts();
        let treatment = &parts.names[parts.treatment as usize];
        let outcome = &parts.names[parts.outcome as usize];
        let regime = format!("do({treatment}=1)-do({treatment}=0)");
        if quantity.role != QuantityRole::Outcome
            || quantity.variable_id != outcome.as_str()
            || quantity.functional_id != "average_effect"
            || quantity.regime_id != regime
            || quantity.horizon != 0
        {
            return Err(invalid(
                "graph mixture law requires the exact binary average-effect coordinate",
            )
            .into());
        }
        let identity = DistributionIdentity::new(
            DistributionMeaningWire::CausalFunctionalPosterior,
            &[quantity],
            DrawAlignment::Joint,
            DistributionProvenance {
                source_id: SemanticDigest::from_bytes(self.receipt).to_hex(),
                provider_id: "antecedent.graph_imputation".into(),
                rng_id: format!(
                    "imputation:{}:child:{}",
                    parts.imputation_seed, parts.execution_seed,
                ),
                snapshot_id: SemanticDigest::from_bytes(self.source).to_hex(),
                causal_contract_id: SemanticDigest::from_bytes(parts.contract_digest()).to_hex(),
            },
        )
        .map_err(|error| GraphImputationError::Engine(CausalError::from(error)))?;
        // The mixture is fit on the observed table. The replayed source seals a content
        // digest of the values. A unit key is outside that digest and is not on this point,
        // so the fit's observations cannot be named. The law does not rest on nothing.
        DistributionArtifact::new(
            DistributionMetadata {
                version: 1,
                identity,
                axes: ["draw".into(), "quantity".into()],
                shape: [self.effect_draws().len(), 1],
                weights: None,
                supported: None,
                calibration: DistributionCalibration::PointOnly,
                trust: DistributionTrust::Unverified,
                legacy_posterior: None,
                legacy_bindings: None,
            },
            self.effect_draws().to_vec(),
        )
        .map(|artifact| artifact.with_evidence(LawEvidence::undeclared()))
        .map_err(|error| GraphImputationError::Engine(CausalError::from(error)))
    }

    /// The measured report of this execution's original source, issued by the same native
    /// replay. The interval is always reported; its calibration slot says whether a current
    /// attesting record covers this construction and row count.
    ///
    /// # Errors
    /// A typed engine refusal when the replay itself fails.
    pub fn measured(&self) -> Result<MeasuredInference, GraphImputationError> {
        let publication = require_route_support(&self.ctx, "GraphImputation")?;
        publication.finish(
            antecedent_io::measured_inference::graph_candidate::measure_source(
                &self.bytes,
                &self.ctx,
            )
            .map_err(replay_error),
        )
    }

    /// The interval of the measured route; read its calibration with [`Self::calibration`].
    ///
    /// # Errors
    /// As [`Self::measured`].
    pub fn interval(&self) -> Result<(f64, f64), GraphImputationError> {
        let measured = self.measured()?;
        let scalar =
            measured.report().scalars.first().ok_or(GraphImputationError::IntervalUnavailable)?;
        Ok((scalar.lower, scalar.upper))
    }
}

impl GraphImputationPoint {
    /// The calibration slot of the measured interval.
    ///
    /// # Errors
    /// As [`Self::measured`].
    #[deprecated(since = "3.1.0", note = "use measurement()")]
    pub fn calibration(
        &self,
    ) -> Result<antecedent_io_core::contract_section::CalibrationSlotWire, GraphImputationError>
    {
        let measured = self.measured()?;
        let scalar =
            measured.report().scalars.first().ok_or(GraphImputationError::IntervalUnavailable)?;
        Ok(scalar.calibration.clone())
    }

    /// What the measurement records say about the products of the unit this ran under.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::capability_measurement(
            crate::support::units_generated::GRAPH_IMPUTATION_GRAPH_IMPUTATION,
        )
    }
}

impl CompiledGraphImputation {
    /// The retained six-layer graph, imputation and child-fit program.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        &self.lowered
    }

    /// Inspect the retained program without imputing, scoring or fitting; its
    /// [`unit_support`](crate::planner::PlanView::unit_support) is the support decision of the
    /// unit the route runs under.
    #[must_use]
    pub fn plan_view(&self) -> crate::planner::PlanView {
        CompiledProgramHandle::plan_view(self)
    }

    /// Identity of the original observed table sealed by this compiler.
    #[must_use]
    pub fn source_identity(&self) -> SemanticDigest {
        SemanticDigest::from_bytes(self.source_digest)
    }

    /// Check a proposed decision input against the outcome and treatment of
    /// this compiled mixture before any graph search or imputation executes.
    pub(crate) fn matches_effect_quantity(
        &self,
        quantity: &ScientificQuantity,
    ) -> Result<bool, GraphImputationError> {
        let source = GraphImputationSource::decode(&self.source_bytes).map_err(invalid)?;
        let parts = source.parts();
        let treatment = &parts.names[parts.treatment as usize];
        let outcome = &parts.names[parts.outcome as usize];
        Ok(quantity.role == QuantityRole::Outcome
            && quantity.variable_id == outcome.as_str()
            && quantity.functional_id == "average_effect"
            && quantity.regime_id == format!("do({treatment}=1)-do({treatment}=0)")
            && quantity.horizon == 0)
    }

    fn validate_compile_input(
        source: &TabularData,
        spec: &GraphImputationSpec,
        ctx: &ExecutionContext,
    ) -> Result<(usize, usize), GraphImputationError> {
        if ctx.lowered_dispatch().is_some() {
            return Err(crate::unsupported_reason!(
                "public_builder_reentry",
                detail = antecedent_core::reason_details::graph_imputation::REENTRY,
                "compile is not permitted inside another lowered dispatch"
            )
            .into());
        }
        if ctx.cancellation.is_cancelled() {
            return Err(CausalError::Cancelled { stage: "graph imputation compile" }.into());
        }
        let n = source.schema().variables().len();
        let rows = source.row_count();
        if !valid_variable_count(n)
            || rows < MIN_ROWS
            || spec.domains.len() != n
            || spec.domains.iter().any(|&domain| domain > 1)
            || spec.treatment == spec.outcome
            || spec.treatment.raw() as usize >= n
            || spec.outcome.raw() as usize >= n
            || spec.domains.get(spec.treatment.raw() as usize) != Some(&1)
            || spec.imputation.imputations < MIN_IMPUTATIONS
            || spec.imputation.iterations < MIN_ITERATIONS
            || spec.posterior_draws < MIN_POSTERIOR_DRAWS
            || !spec.prior_scale.is_finite()
            || spec.prior_scale <= 0.0
            || source.storage().analysis_mask().is_some()
            || source.storage().weights().is_some()
        {
            return Err(invalid(
                "declaration, data shape or sampling design lies outside the bounded cell",
            )
            .into());
        }
        Ok((n, rows))
    }

    fn prepare_supported_atoms(
        source: &TabularData,
        spec: &GraphImputationSpec,
        retained: &[AtomOperation],
        budget: &mut SearchBudget<'_>,
        ctx: &ExecutionContext,
    ) -> Result<(Vec<RetainedAtomBinding>, Vec<AtomOperation>), GraphImputationError> {
        let n = source.schema().variables().len();
        let query = AverageEffectQuery::binary_ate(spec.treatment, spec.outcome);
        let config = BayesianConfig::conjugate()
            .n_draws(spec.posterior_draws as usize)
            .prior_scale(spec.prior_scale);
        let mut atoms = Vec::new();
        let total = retained.len();
        for (done, operation) in retained.iter().enumerate() {
            let mask = &operation.mask;
            if let Err(stop) = budget.charge(1, 25 * 1024 * 1024) {
                return Err(GraphImputationError::SearchStopped(budget.receipt(
                    stop,
                    vec![format!("compiled:0..{done}")],
                    vec![format!("remaining:{done}..{total}")],
                )));
            }
            let graph = dag_from_adjacency_mask(mask, n).map_err(invalid)?;
            let study = Study::tabular(source.clone())
                .graph(graph)
                .query(query.clone())
                .estimator(EstimatorId::BayesianGcomp)
                .inference(InferenceMode::Bayesian(config.clone()))
                .refute(RefuteSuite::None)
                .build()?;
            let prepared = match study.prepare_deferred(ctx) {
                Ok(prepared) => prepared,
                Err(CausalError::NotIdentified { .. }) => {
                    return Err(GraphImputationError::SupportedGraphNotIdentified {
                        mask: mask.clone(),
                    });
                }
                Err(error) => return Err(error.into()),
            };
            atoms.push(RetainedAtomBinding { mask: mask.clone(), prepared });
        }
        // The consumer re-derives these from each graph; they are the retained operations, not a
        // restatement of the graph.
        let mut operations = Vec::with_capacity(atoms.len());
        for atom in &atoms {
            let RetainedOperation::BayesianGcomp { operation, .. } =
                atom.prepared.retained_operation()
            else {
                return Err(invalid("atom has no retained Bayesian g-computation operation").into());
            };
            operations.push(AtomOperation {
                mask: atom.mask.clone(),
                status: operation.identification().status,
                adjustment: operation.estimand().adjustment_set.iter().map(|v| v.raw()).collect(),
            });
        }
        if operations != retained {
            return Err(invalid(
                "a prepared child operation differs from the one the consumer derives",
            )
            .into());
        }
        Ok((atoms, operations))
    }

    /// Compile on the outer context. This does no imputation, graph scoring or estimation.
    ///
    /// # Errors
    /// Refuses invalid declarations, insufficient resources, and unsupported child proofs.
    pub fn compile(
        source: TabularData,
        spec: &GraphImputationSpec,
        ctx: &ExecutionContext,
    ) -> Result<Self, GraphImputationError> {
        Self::compile_with_candidates(source, spec, None, ctx)
    }

    /// Compile the graph-imputation program over an explicit, predeclared set of DAGs.
    ///
    /// Every mask must satisfy the structural support of `spec`. The same support rule and
    /// Gaussian BIC weighting as [`Self::compile`] apply within this candidate set. The
    /// declaration is sealed for replay, independent of the observed scores.
    ///
    /// # Errors
    /// As [`Self::compile`], or if the set is empty, contains duplicate masks, or includes
    /// a mask that is outside the structural support or does not encode a DAG.
    pub fn compile_from_masks(
        source: TabularData,
        spec: &GraphImputationSpec,
        candidates: &[AdjacencyMask],
        ctx: &ExecutionContext,
    ) -> Result<Self, GraphImputationError> {
        Self::compile_with_candidates(source, spec, Some(candidates), ctx)
    }

    #[allow(
        clippy::too_many_lines,
        reason = "admission, proof preparation and sealing form one compile"
    )]
    pub(super) fn compile_with_candidates(
        source: TabularData,
        spec: &GraphImputationSpec,
        candidates: Option<&[AdjacencyMask]>,
        ctx: &ExecutionContext,
    ) -> Result<Self, GraphImputationError> {
        let (n, rows) = Self::validate_compile_input(&source, spec, ctx)?;
        let exhaustive_count = labeled_dag_count(n);
        let most_atoms = candidates.map_or(exhaustive_count, |masks| masks.len() as u64);
        if most_atoms == 0 || most_atoms > exhaustive_count {
            return Err(invalid("declared candidate count is outside the labeled DAG count").into());
        }
        let quote = admission_bytes_for_atoms(rows, n, most_atoms);
        let lease = ctx.acquire_admission(0, quote).map_err(|error| match error {
            antecedent_core::execution::AdmissionError::Cancelled => {
                CausalError::Cancelled { stage: "graph imputation compile" }
            }
            other => CausalError::Resource { message: other.to_string() },
        })?;
        let Ok(atom_count) = u32::try_from(most_atoms) else {
            return Err(CausalError::Resource {
                message: "graph imputation search exceeds the representable source atom count"
                    .into(),
            }
            .into());
        };
        let columns = wire::canonical_source(&source, ctx)?;
        let mut schema = CanonicalWriter::new("antecedent.graph_imputation.schema.v1");
        schema.word(n as u64);
        for variable in source.schema().variables() {
            schema.word(u64::from(variable.id.raw())).text(&variable.name);
        }
        let schema_digest = schema.finish();
        let variables: Arc<[VariableId]> = Arc::from(
            (0..n)
                .map(|i| u32::try_from(i).map(VariableId::from_raw))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| invalid("variable index exceeds platform"))?,
        );
        let source_digest =
            source.storage().content_digest_with_context(ctx).map_err(|error| match error {
                antecedent_core::execution::AdmissionError::Cancelled => {
                    CausalError::Cancelled { stage: "graph source identity" }
                }
                other => CausalError::Resource { message: other.to_string() },
            })?;
        let mut budget = SearchBudget::with_memory(
            SearchLimits {
                operations: (atom_count as usize).saturating_mul(2).saturating_add(64),
                depth: 1,
            },
            antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx) as u64,
            ctx,
        )
        .map_err(GraphImputationError::SearchStopped)?;
        let candidates = candidates.map(|masks| {
            let mut ordered = masks.to_vec();
            ordered.sort_unstable();
            ordered
        });
        // The same derivation the consumer applies decides which supported graphs are retained.
        let retained = retained_support_from_candidates(
            n,
            spec.treatment.raw(),
            spec.outcome.raw(),
            spec.support,
            candidates.as_deref(),
            Some(ctx),
        )
        .map_err(replay_error)?;
        let (atoms, operations) =
            Self::prepare_supported_atoms(&source, spec, &retained.operations, &mut budget, ctx)?;
        let parts = GraphImputationParts {
            names: columns.iter().map(|(name, _)| name.to_string()).collect(),
            domains: spec.domains.to_vec(),
            columns: columns.into_iter().map(|(_, values)| values).collect(),
            treatment: spec.treatment.raw(),
            outcome: spec.outcome.raw(),
            support: spec.support,
            candidates,
            imputations: spec.imputation.imputations,
            iterations: spec.imputation.iterations,
            imputation_seed: spec.imputation.seed,
            posterior_draws: spec.posterior_draws,
            prior_scale: spec.prior_scale,
            execution_seed: spec.execution_seed,
            data_digest: source_digest,
            atoms: operations,
            excluded: retained.excluded,
        };
        parts.validate().map_err(invalid)?;
        let lowered = lower(
            LoweringInput {
                source_digest,
                schema_digest,
                rows: source.row_count() as u64,
                variables: Arc::clone(&variables),
                treatment: spec.treatment,
                outcome: spec.outcome,
                support: spec.support,
                candidates: parts.candidates.as_deref(),
                contract: parts.contract_digest(),
                excluded: u64::from(parts.excluded),
                imputation: spec.imputation,
                domains: Arc::clone(&spec.domains),
                posterior_draws: spec.posterior_draws,
                prior_scale: spec.prior_scale,
                execution_seed: spec.execution_seed,
                atoms: atoms.clone(),
            },
            &mut budget,
        )?;
        let program = *lowered.identity().as_bytes();
        let source_bytes: Arc<[u8]> =
            Arc::from(GraphImputationSource::new(parts, program).map_err(invalid)?.encode());
        let compiled = Self {
            source,
            source_digest,
            _lease: lease,
            #[cfg(test)]
            atoms,
            lowered: Arc::new(lowered),
            source_bytes,
        };
        let _admission = require_handle_support(ctx, &compiled)?;
        Ok(compiled)
    }

    /// Execute the retained source and child operations. Each operation is re-derived from its
    /// graph and must equal the one this compiler sealed; the point is model-conditional.
    ///
    /// # Errors
    /// Refuses a changed source, an operation that differs from its graph, failed children,
    /// cancellation, or insufficient resources.
    pub fn execute(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<GraphImputationPoint, GraphImputationError> {
        let publication = require_handle_support(ctx, self)?;
        if ctx.cancellation.is_cancelled() {
            return Err(CausalError::Cancelled { stage: "graph imputation execute" }.into());
        }
        let checked =
            self.source.storage().content_digest_with_context(ctx).map_err(
                |error| match error {
                    antecedent_core::execution::AdmissionError::Cancelled => {
                        CausalError::Cancelled { stage: "graph source identity" }
                    }
                    other => CausalError::Resource { message: other.to_string() },
                },
            )?;
        if checked != self.source_digest {
            return Err(invalid("source snapshot changed").into());
        }
        let point = GraphImputationPoint::replay(&self.source_bytes, ctx)?;
        if point.program != *self.lowered.identity().as_bytes()
            || point.source != self.source_digest
        {
            return Err(invalid("replay belongs to another retained program or source").into());
        }
        publication.finish(Ok(point))
    }

    /// Re-execute from the retained source and require the independently held identity.
    ///
    /// # Errors
    /// Refuses any execution failure or identity mismatch.
    pub fn replay(
        &self,
        expected: [u8; 32],
        ctx: &ExecutionContext,
    ) -> Result<GraphImputationPoint, GraphImputationError> {
        let result = self.execute(ctx)?;
        if result.receipt != expected {
            return Err(invalid("composite receipt does not match").into());
        }
        Ok(result)
    }

    /// The canonical original-source bytes the replay consumes.
    pub(crate) fn source_bytes(&self) -> &[u8] {
        &self.source_bytes
    }
}

/// Measure the whole-method candidate from an original native source under the fixed-effect
/// coordinate.
///
/// This feature-gated harness entry is not an interval support or a public claim.
/// Its bounds and basis are derived from the same compiled source the measured route replays.
#[cfg(feature = "measurement-internal")]
#[doc(hidden)]
pub fn graph_imputation_calibration_candidate(
    source: TabularData,
    spec: &GraphImputationSpec,
    ctx: &ExecutionContext,
) -> Result<(f64, f64, antecedent_core::CalibrationBasis), GraphImputationError> {
    candidate(
        source,
        spec,
        antecedent_io::measured_inference::graph_candidate::CandidateBasis::FixedEffect,
        ctx,
    )
}

/// Measure the prior-predictive candidate the measured route reports.
///
/// The harness draws the data-generating process from the family the basis names. The basis
/// carries the real row count, the variable and graph counts and the declaration, so a record
/// measured over a grid of those covers executions inside it. It is not public inference
/// authority and cannot support a claim without independent scientific review.
#[cfg(feature = "measurement-internal")]
#[doc(hidden)]
pub fn graph_imputation_prior_predictive_calibration_candidate(
    source: TabularData,
    spec: &GraphImputationSpec,
    ctx: &ExecutionContext,
) -> Result<(f64, f64, antecedent_core::CalibrationBasis), GraphImputationError> {
    candidate(
        source,
        spec,
        antecedent_io::measured_inference::graph_candidate::CandidateBasis::PriorPredictive,
        ctx,
    )
}

#[cfg(feature = "measurement-internal")]
fn candidate(
    source: TabularData,
    spec: &GraphImputationSpec,
    kind: antecedent_io::measured_inference::graph_candidate::CandidateBasis,
    ctx: &ExecutionContext,
) -> Result<(f64, f64, antecedent_core::CalibrationBasis), GraphImputationError> {
    let plan = CompiledGraphImputation::compile(source, spec, ctx)?;
    antecedent_io::measured_inference::graph_candidate::calibration_candidate(
        plan.source_bytes(),
        kind,
        ctx,
    )
    .map_err(replay_error)
}

#[cfg(test)]
mod compiled_tests {
    use super::*;
    use antecedent_core::graph_imputation_contract::labeled_dag_count;
    use antecedent_io::measured_inference::graph_candidate::derive_support;

    // Deterministic data. With `confounded`, the covariate drives treatment and the outcome.
    fn table(rows: usize, variables: usize, confounded: bool) -> TabularData {
        let mut state = 41u64;
        let mut uniform = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut columns: Vec<Vec<f64>> = vec![Vec::new(); variables.max(4)];
        for row in 0..rows {
            let covariate = uniform() * 2.0 - 1.0;
            let treated = if confounded {
                f64::from(uniform() < 0.5 + 0.4 * covariate)
            } else {
                f64::from(row % 2 == 1)
            };
            let outcome = 0.5 * treated
                + if confounded { 0.9 * covariate } else { 0.2 * covariate }
                + 0.3 * (uniform() - 0.5);
            columns[0].push(treated);
            columns[1].push(if row % 7 == 3 { f64::NAN } else { outcome });
            columns[2].push(covariate);
            for column in columns.iter_mut().skip(3) {
                column.push(uniform());
            }
        }
        let mut names = vec!["t".to_owned(), "y".to_owned(), "x".to_owned(), "z".to_owned()];
        names.extend((4..variables).map(|index| format!("x{index}")));
        TabularData::from_f64_columns(
            (0..variables).map(|index| (names[index].as_str(), columns[index].as_slice())),
        )
        .unwrap()
    }

    fn spec(support: GraphImputationSupport, variables: usize) -> GraphImputationSpec {
        GraphImputationSpec {
            treatment: VariableId::from_raw(0),
            outcome: VariableId::from_raw(1),
            support,
            imputation: ImputationSpec::new().with_imputations(2).with_iterations(2).with_seed(17),
            domains: Arc::from(
                (0..variables).map(|index| u8::from(index == 0)).collect::<Vec<_>>(),
            ),
            posterior_draws: 100,
            prior_scale: 1.0,
            execution_seed: 19,
        }
    }

    fn compiled(
        support: GraphImputationSupport,
        variables: usize,
        rows: usize,
        confounded: bool,
    ) -> CompiledGraphImputation {
        let ctx = ExecutionContext::for_tests(19);
        CompiledGraphImputation::compile(
            table(rows, variables, confounded),
            &spec(support, variables),
            &ctx,
        )
        .unwrap()
    }

    #[test]
    fn exact_dag_enumeration_matches_known_counts_and_rejects_cycles() {
        for (n, expected) in [(2, 3), (3, 25), (4, 543)] {
            let dags = (0..(1u64 << (n * (n - 1))))
                .filter(|&mask| dag_from_adjacency_mask(AdjacencyMask::from_word(mask), n).is_ok())
                .count();
            assert_eq!(dags, expected);
        }
        assert_eq!(labeled_dag_count(4), 543);
        assert_eq!(labeled_dag_count(5), 29_281);
    }

    #[test]
    fn declared_support_has_exact_expected_graphs() {
        use antecedent_discovery::graph_imputation_enumeration::graph_imputation_supported_masks;
        let count = |n, support| graph_imputation_supported_masks(n, 0, 1, support).len();
        let root = GraphImputationSupport::TreatmentRootDirectEffect;
        let direct = GraphImputationSupport::TreatmentDirectEffect;
        assert_eq!([count(2, root), count(3, root), count(4, root)], [1, 6, 100]);
        assert_eq!([count(2, direct), count(3, direct)], [1, 8]);
        assert!(!graph_imputation_supported_masks(3, 0, 1, root).contains(&0));
    }

    #[test]
    fn supported_three_variable_mixture_runs_from_retained_atoms() {
        let ctx = ExecutionContext::for_tests(19);
        let plan = compiled(GraphImputationSupport::TreatmentRootDirectEffect, 3, 12, false);
        assert_eq!(plan.atoms.len(), 6);
        let result = plan.execute(&ctx).unwrap();
        assert!(result.mean.is_finite() && result.diagnostic_sd > 0.0);
        assert!(result.unidentified_by_table.iter().all(|mass| mass.abs() < f64::EPSILON));
    }

    #[test]
    fn graph_mixture_exports_only_its_exact_uncalibrated_effect_law() {
        let ctx = ExecutionContext::for_tests(19);
        let plan = compiled(GraphImputationSupport::TreatmentRootDirectEffect, 3, 12, false);
        let point = plan.execute(&ctx).unwrap();
        let quantity = ScientificQuantity {
            variable_id: "y".into(),
            variable_name: "outcome".into(),
            role: QuantityRole::Outcome,
            units: "outcome_units".into(),
            population_id: "declared_graph_population".into(),
            regime_id: "do(t=1)-do(t=0)".into(),
            horizon: 0,
            functional_id: "average_effect".into(),
            conditioning: Vec::new(),
            transform_id: "identity".into(),
        };
        let law = point.effect_law(quantity.clone()).unwrap();
        assert_eq!(law.semantic(), DistributionMeaningWire::CausalFunctionalPosterior);
        assert_eq!(law.draws(), point.effect_draws());
        assert_eq!(law.metadata().calibration, DistributionCalibration::PointOnly);
        assert_eq!(law.metadata().trust, DistributionTrust::Unverified);
        let mut wrong = quantity;
        wrong.regime_id = "do(t=1)".into();
        assert!(point.effect_law(wrong).is_err());
    }

    #[test]
    fn root_treatment_atoms_identify_the_same_contrast_with_the_empty_adjustment_set() {
        use super::super::prepared::IdentificationCache;
        let plan = compiled(GraphImputationSupport::TreatmentRootDirectEffect, 3, 12, false);
        assert_eq!(plan.atoms.len(), 6);
        let masks: std::collections::BTreeSet<u64> =
            plan.atoms.iter().map(|a| a.mask.to_word().unwrap()).collect();
        assert_eq!(masks.len(), 6, "atoms are six distinct graphs");
        let mut functionals = Vec::new();
        for atom in &plan.atoms {
            let cache = atom.prepared.study().identification.as_ref().unwrap();
            let IdentificationCache::Static(cache) = cache else {
                panic!("mask {} is not a static identification", atom.mask);
            };
            assert!(
                cache.estimand.adjustment_set.is_empty(),
                "a root treatment needs no adjustment, mask {} adds {:?}",
                atom.mask,
                cache.estimand.adjustment_set
            );
            assert_eq!(
                cache.identification.status,
                antecedent_identify::IdentificationStatus::NonparametricallyIdentified,
                "mask {}",
                atom.mask
            );
            functionals.push(format!("{:?}", cache.estimand.method));
        }
        assert!(functionals.windows(2).all(|w| w[0] == w[1]));
    }

    #[test]
    fn a_confounded_treatment_gives_atoms_with_different_adjustment_sets() {
        for variables in [3, 4] {
            let plan = compiled(GraphImputationSupport::TreatmentDirectEffect, variables, 40, true);
            let sets: std::collections::BTreeSet<Vec<u32>> = plan
                .atoms
                .iter()
                .map(|atom| {
                    let RetainedOperation::BayesianGcomp { operation, .. } =
                        atom.prepared.retained_operation()
                    else {
                        panic!("mask {} retains no Bayesian g-computation", atom.mask);
                    };
                    operation.estimand().adjustment_set.iter().map(|v| v.raw()).collect()
                })
                .collect();
            assert!(sets.contains(&Vec::new()), "some graph has an unconfounded treatment");
            assert!(sets.len() > 1, "graph uncertainty must change what is adjusted for: {sets:?}");
            if variables == 4 {
                assert!(plan.atoms.len() > 25, "the four-variable cell exceeds the first cell");
            }
        }
    }

    #[test]
    fn the_consumer_rederives_exactly_the_operations_the_compiler_retained() {
        for (support, variables, confounded) in [
            (GraphImputationSupport::TreatmentRootDirectEffect, 3, false),
            (GraphImputationSupport::TreatmentDirectEffect, 3, true),
            (GraphImputationSupport::TreatmentDirectEffect, 4, true),
        ] {
            let plan = compiled(support, variables, 40, confounded);
            let source = GraphImputationSource::decode(&plan.source_bytes).unwrap();
            assert_eq!(source.program(), *plan.lowered.identity().as_bytes());
            assert_eq!(source.parts().atoms.len(), plan.atoms.len());
            let derived = derive_support(source.parts()).unwrap();
            assert_eq!(derived.operations, source.parts().atoms);
            assert_eq!(derived.excluded, source.parts().excluded);
        }
    }

    #[test]
    fn the_lowered_program_commits_to_the_support_and_its_operations() {
        let root = compiled(GraphImputationSupport::TreatmentRootDirectEffect, 3, 40, true);
        let direct = compiled(GraphImputationSupport::TreatmentDirectEffect, 3, 40, true);
        assert_ne!(root.lowered.identity(), direct.lowered.identity());
        let again = compiled(GraphImputationSupport::TreatmentDirectEffect, 3, 40, true);
        assert_eq!(direct.lowered.identity(), again.lowered.identity());
    }

    #[test]
    fn a_graph_with_two_minimal_sets_is_excluded_by_compiler_and_consumer_alike() {
        use antecedent_discovery::graph_imputation_enumeration::graph_imputation_supported_masks;
        let direct = GraphImputationSupport::TreatmentDirectEffect;
        let plan = compiled(direct, 4, 40, true);
        let structural = graph_imputation_supported_masks(4, 0, 1, direct);
        let source = GraphImputationSource::decode(&plan.source_bytes).unwrap();
        let compiled_masks: Vec<u64> =
            plan.atoms.iter().map(|atom| atom.mask.to_word().unwrap()).collect();
        assert!(structural.contains(&897) && !compiled_masks.contains(&897));
        let excluded = source.parts().excluded as usize;
        assert!(excluded > 0);
        assert_eq!(compiled_masks.len() + excluded, structural.len());
        // The consumer derives the identical retained list and count from the graphs.
        let derived = derive_support(source.parts()).unwrap();
        let consumer_masks: Vec<u64> =
            derived.operations.iter().map(|op| op.mask.to_word().unwrap()).collect();
        assert_eq!(consumer_masks, compiled_masks);
        assert_eq!(derived.excluded, source.parts().excluded);
        // The sealed contract and program commit to the retained list and the count.
        let mut other_count = source.parts().clone();
        other_count.excluded += 1;
        assert_ne!(other_count.contract_digest(), source.parts().contract_digest());
        let mut other_list = source.parts().clone();
        other_list.atoms.pop();
        assert_ne!(other_list.contract_digest(), source.parts().contract_digest());
        // Graphs with a unique minimal set exclude nothing.
        let three = compiled(direct, 3, 40, true);
        assert_eq!(three.atoms.len(), 8);
        assert_eq!(GraphImputationSource::decode(&three.source_bytes).unwrap().parts().excluded, 0);
    }

    #[test]
    fn site_graph_imputation_declaration_orders_domains_and_refuses_unordered_atoms() {
        use crate::identity_laws::{all_distinct, ordered_laws};
        use crate::planner::lowered::ProblemTarget;
        use antecedent_discovery::graph_imputation_enumeration::graph_imputation_supported_masks;
        let support = GraphImputationSupport::TreatmentRootDirectEffect;
        let plan = compiled(support, 3, 12, false);
        let supported = graph_imputation_supported_masks(3, 0, 1, support).len() as u64;
        let declaration = |domains: &[u8], atoms: &[RetainedAtomBinding], seed: u64| {
            let ctx = ExecutionContext::for_tests(19);
            let Ok(mut budget) = SearchBudget::with_memory(
                SearchLimits { operations: 4096, depth: 1 },
                25 * 1024 * 1024,
                &ctx,
            ) else {
                panic!("a search budget for the lowering");
            };
            let input = LoweringInput {
                source_digest: [1; 32],
                schema_digest: [2; 32],
                rows: 12,
                variables: (0..3).map(VariableId::from_raw).collect(),
                treatment: VariableId::from_raw(0),
                outcome: VariableId::from_raw(1),
                support,
                candidates: None,
                contract: [3; 32],
                excluded: supported.saturating_sub(atoms.len() as u64),
                imputation: ImputationSpec::new()
                    .with_imputations(2)
                    .with_iterations(2)
                    .with_seed(17),
                domains: Arc::from(domains),
                posterior_draws: 100,
                prior_scale: 1.0,
                execution_seed: seed,
                atoms: atoms.to_vec(),
            };
            let program = lower(input, &mut budget).ok()?;
            match program.scientific().target() {
                ProblemTarget::QueryFunctional { query, .. } => Some(*query),
                _ => None,
            }
        };
        // Domains are read by variable index.
        ordered_laws(&[1_u8, 0, 1], |domains| declaration(domains, &plan.atoms, 19));
        // The retained graphs are an increasing subset of the support, each written once:
        // another order or a repeat is refused, and dropping one is another declaration.
        let base = declaration(&[1, 0, 0], &plan.atoms, 19);
        assert!(base.is_some());
        let mut reversed = plan.atoms.clone();
        reversed.reverse();
        assert!(declaration(&[1, 0, 0], &reversed, 19).is_none());
        let mut repeated = plan.atoms.clone();
        repeated.insert(1, plan.atoms[0].clone());
        assert!(declaration(&[1, 0, 0], &repeated, 19).is_none());
        all_distinct(&[
            base,
            declaration(&[1, 0, 0], &plan.atoms[1..], 19),
            declaration(&[1, 0, 0], &plan.atoms, 20),
        ]);
    }

    #[test]
    fn four_variable_cell_executes_every_retained_graph() {
        let ctx = ExecutionContext::for_tests(19);
        let plan = compiled(GraphImputationSupport::TreatmentDirectEffect, 4, 40, true);
        let point = plan.execute(&ctx).unwrap();
        assert!(point.mean.is_finite());
        assert_eq!(point.unidentified_by_table.len(), 2);
    }

    #[test]
    fn nine_variable_candidate_preserves_the_edge_beyond_the_first_word() {
        let ctx = ExecutionContext::for_tests(19)
            .with_admission(antecedent_core::execution::AdmissionPool::fixed(1, 128 * 1024 * 1024));
        let variables = 9;
        let rows = table(100, variables, false);
        let spec = spec(GraphImputationSupport::TreatmentRootDirectEffect, variables);
        assert!(matches!(
            CompiledGraphImputation::compile(rows.clone(), &spec, &ctx),
            Err(GraphImputationError::Engine(CausalError::Resource { .. })),
        ));

        let mut narrow = AdjacencyMask::EMPTY;
        narrow.set_edge(variables, 0, 1, true);
        let mut wide = narrow.clone();
        wide.set_edge(variables, 8, 1, true);
        assert!(wide.to_word().is_none());
        let tight =
            ctx.clone().with_admission(antecedent_core::execution::AdmissionPool::fixed(1, 1024));
        assert!(matches!(
            CompiledGraphImputation::compile_from_masks(
                rows.clone(),
                &spec,
                std::slice::from_ref(&wide),
                &tight,
            ),
            Err(GraphImputationError::Engine(CausalError::Resource { .. })),
        ));
        let plan = CompiledGraphImputation::compile_from_masks(
            rows.clone(),
            &spec,
            &[wide.clone(), narrow.clone()],
            &ctx,
        )
        .unwrap();
        let source = GraphImputationSource::decode(plan.source_bytes()).unwrap();
        assert_eq!(source.parts().candidates.as_deref(), Some(&[narrow.clone(), wide.clone()][..]));
        assert_eq!(plan.atoms[1].mask, wide);
        let child = plan.atoms[1].prepared.study().graph.as_dag().unwrap();
        assert!(child.directed_edge_pairs_sorted().contains(&(8, 1)));
        assert_eq!(source.parts().atoms[1].mask, wide);

        let without =
            CompiledGraphImputation::compile_from_masks(rows, &spec, &[narrow], &ctx).unwrap();
        assert_ne!(plan.lowered().identity(), without.lowered().identity());
        let point = plan.execute(&ctx).unwrap();
        assert!(point.mean.is_finite());
        let exported = plan.export(&point, &ctx).unwrap();
        let replay = consume(exported.bytes(), exported.expectation(), &ctx).unwrap();
        assert_eq!(replay.receipt, point.receipt);
        assert_eq!(replay.mean.to_bits(), point.mean.to_bits());
    }

    #[test]
    fn retained_execution_replay_and_source_mutation() {
        let ctx = ExecutionContext::for_tests(19);
        let plan = compiled(GraphImputationSupport::TreatmentDirectEffect, 3, 40, true);
        let point = plan.execute(&ctx).unwrap();
        assert_eq!(plan.replay(point.receipt, &ctx).unwrap().receipt, point.receipt);
        assert!(plan.replay([0; 32], &ctx).is_err());
        let artifact = plan.export(&point, &ctx).unwrap();
        let consumed = consume(artifact.bytes(), artifact.expectation(), &ctx).unwrap();
        assert_eq!(consumed.receipt, point.receipt);
        assert_eq!(consumed.mean.to_bits(), point.mean.to_bits());
        let mut wrong = artifact.expectation();
        wrong.receipt = [1; 32];
        assert!(consume(artifact.bytes(), wrong, &ctx).is_err());
        let mut changed = artifact.bytes().to_vec();
        let last = changed.len() - 1;
        changed[last] ^= 1;
        assert!(consume(&changed, artifact.expectation(), &ctx).is_err());
        let mut changed_support = artifact.bytes().to_vec();
        let support_offset = b"ANTECEDENT-GRAPH-CANDIDATE\x01".len() + 1 + 4 + 4 + 4;
        changed_support[support_offset] = 0;
        assert!(consume(&changed_support, artifact.expectation(), &ctx).is_err());
    }

    #[test]
    fn a_forged_child_operation_is_refused_at_consumption() {
        let ctx = ExecutionContext::for_tests(19);
        let plan = compiled(GraphImputationSupport::TreatmentDirectEffect, 3, 40, true);
        let point = plan.execute(&ctx).unwrap();
        let artifact = plan.export(&point, &ctx).unwrap();
        let source = GraphImputationSource::decode(artifact.bytes()).unwrap();
        let mut parts = source.parts().clone();
        let adjusted = parts.atoms.iter().position(|atom| !atom.adjustment.is_empty()).unwrap();
        parts.atoms[adjusted].adjustment.clear();
        let forged = GraphImputationSource::new(parts, source.program()).unwrap().encode();
        let refusal = consume(&forged, artifact.expectation(), &ctx).err().unwrap();
        assert!(refusal.to_string().contains("retained child operation differs"), "{refusal}");
    }

    #[test]
    fn interval_is_reported_with_the_slot_of_an_not_measured_construction() {
        let ctx = ExecutionContext::for_tests(19);
        let plan = compiled(GraphImputationSupport::TreatmentRootDirectEffect, 3, 12, false);
        let point = plan.execute(&ctx).unwrap();
        let (lower, upper) = point.interval().expect("the interval is reported");
        assert!(lower <= point.mean && point.mean <= upper, "{lower} {} {upper}", point.mean);
        #[allow(deprecated)]
        let slot = point.calibration().expect("the calibration slot");
        assert_eq!(slot.status.as_str(), "not_measured");
        assert_eq!(slot.reason.as_deref(), Some("estimator_grid_not_measured"));
    }

    /// The graph-imputation mixture on rows with a planted treatment effect of 0.5 and an
    /// alternating, root treatment publishes a posterior mean effect near that truth.
    #[test]
    fn graph_imputation_mixture_recovers_the_planted_effect() {
        crate::evidence_unit!(
            "capability",
            crate::support::units_generated::GRAPH_IMPUTATION_GRAPH_IMPUTATION.as_str()
        );
        let ctx = ExecutionContext::for_tests(19);
        let plan = compiled(GraphImputationSupport::TreatmentRootDirectEffect, 3, 40, false);
        let point = plan.execute(&ctx).unwrap();
        // With 40 rows and outcome noise of standard deviation about 0.1 the standard error is
        // near 0.05; every retained graph adjusts for nothing beyond the root treatment.
        assert!((point.mean - 0.5).abs() < 0.2, "{}", point.mean);
        assert!(point.diagnostic_sd > 0.0, "{}", point.diagnostic_sd);
        assert!(point.unidentified_by_table.iter().all(|mass| mass.abs() < f64::EPSILON));
    }

    /// The whole graph-selection imputation schedule on rows with a planted treatment effect of 0.5
    /// yields a posterior mean effect above the decision's 0.1 cost; the producer receipt and
    /// decision replay independently. This source assertion is unearned.
    #[test]
    fn graph_imputation_effect_decision_replays_known_positive_effect() {
        use super::super::graph_imputation_effect_decision::{
            compile_graph_imputation_effect_decision, consume_graph_imputation_effect_decision,
        };
        use antecedent_design::decision_contract::{
            ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy,
            UtilityExpr,
        };
        crate::evidence_unit!(
            "capability",
            crate::support::units_generated::GRAPH_IMPUTATION_GRAPH_IMPUTATION_EFFECT_DECISION
                .as_str()
        );

        let ctx = ExecutionContext::for_tests(19);
        let producer = compiled(GraphImputationSupport::TreatmentRootDirectEffect, 3, 40, false);
        let quantity = ScientificQuantity {
            variable_id: "y".into(),
            variable_name: "outcome effect".into(),
            role: QuantityRole::Outcome,
            units: "outcome_units".into(),
            population_id: "declared_population".into(),
            regime_id: "do(t=1)-do(t=0)".into(),
            horizon: 0,
            functional_id: "average_effect".into(),
            conditioning: Vec::new(),
            transform_id: "identity".into(),
        };
        let contract = DecisionContract {
            actions: vec![
                DecisionAction {
                    id: "treat".into(),
                    kind: ActionKind::External,
                    inputs: vec![quantity.clone()],
                    utility: UtilityExpr::difference(
                        UtilityExpr::Input(0),
                        UtilityExpr::Const(0.1),
                    ),
                },
                DecisionAction {
                    id: "hold".into(),
                    kind: ActionKind::External,
                    inputs: vec![quantity.clone()],
                    utility: UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(0.0)),
                },
            ],
            utility_units: "outcome_units".into(),
            criterion: DecisionCriterion::PosteriorExpectedUtility,
            constraints: Vec::new(),
            target_population: "declared_population".into(),
            horizon: 0,
            structural_policy: StructuralPolicy::RequireInvariantBestAction,
        };
        let plan = compile_graph_imputation_effect_decision(producer, quantity, contract).unwrap();
        let result = plan.execute(&ctx).unwrap();
        // The table plants a 0.5 effect of the alternating treatment; with 40 rows and outcome
        // noise of standard deviation about 0.1 the standard error is near 0.05.
        assert!((result.producer.mean - 0.5).abs() < 0.2, "{}", result.producer.mean);
        assert!(matches!(
            &result.decision.decision.verdict,
            antecedent_design::decision_eval::Verdict::UniquelyOptimal(action) if action == "treat"
        ));
        assert_eq!(result.calibration, "not_measured");
        let bytes = plan.export(&result, "graph-effect-decision-known-truth", &ctx).unwrap();
        let replay =
            consume_graph_imputation_effect_decision(&bytes, result.lowered_program_identity, &ctx)
                .unwrap();
        assert_eq!(replay.producer.receipt, result.producer.receipt);
        assert_eq!(replay.decision.decision, result.decision.decision);
    }

    #[test]
    fn the_plan_view_reads_the_status_of_the_unit_the_route_runs_under() {
        use crate::support::unit::route_decision;
        let plan = compiled(GraphImputationSupport::TreatmentRootDirectEffect, 3, 12, false);
        let view = plan.plan_view().unit_support().expect("the route is bound to a unit");
        let decision = route_decision(plan.lowered().route()).expect("the table binds the route");
        assert_eq!(plan.lowered().route(), "GraphImputation");
        assert_eq!(
            view.unit(),
            crate::support::units_generated::GRAPH_IMPUTATION_GRAPH_IMPUTATION.as_str()
        );
        assert_eq!(view.status(), decision.status);
        assert_eq!(plan.support().map(|d| d.status), Some(decision.status));
    }

    #[test]
    fn a_decision_route_requires_earned_unit_support() {
        let ctx = ExecutionContext::for_tests(19);
        // The route-keyed gate itself reads the unit table: a unit a release build supports
        // passes silently; otherwise a development build records what a release build refuses
        // and runs, and a release build refuses.
        let release_supported = |route| {
            crate::support::unit::route_decision(route).is_some_and(|decision| {
                decision.missing_evidence.is_empty()
                    && crate::support::release_record_refusals(&decision.unit).is_empty()
            })
        };
        let gated = require_route_support(&ctx, "GraphImputationEffectDecision");
        if release_supported("GraphImputationEffectDecision") {
            let _admitted = gated.unwrap();
            assert!(ctx.would_refuse().is_empty());
        } else if cfg!(feature = "development") {
            let _admitted = gated.unwrap();
            assert_eq!(ctx.would_refuse().len(), 1);
        } else {
            assert!(gated.is_err());
        }
        // The base route's unit is supported, so its gate passes; a development build records
        // what a release build lacks while the unit's records are owed.
        let ctx = ExecutionContext::for_tests(19);
        let _admission = require_route_support(&ctx, "GraphImputation").unwrap();
        assert_eq!(ctx.would_refuse().is_empty(), release_supported("GraphImputation"));
    }
}
