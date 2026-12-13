//! Compiled transport across the temporal class a compiled structure search returns.
//!
//! [`crate::analysis::compiled_discovered_temporal_transport::CompiledDiscoveredTemporalClassTransport::compile`] builds the study that searches the
//! declared series with the declared temporal selective contract
//! (`DiscoverySpec::selective_temporal`) and compiles it: that search is the `DiscoverTemporal`
//! program of its algorithm, PCMCI or PCMCI+. The transport request over the temporal class it
//! returns (the declared horizon, selection targets, transport query and member bound, and what
//! is asked of the class: its structural envelope at the horizon or an estimate from two
//! time-ordered tables) lowers to a program of the `DiscoveredTemporalClassEnvelope` family
//! composed over the search program, the family of the temporal class envelope: its identity is
//! the search program's identity, the contract identity, the selective data identity of the
//! searched series (with its sampling index), the horizon, the selection targets as a set, the
//! query's canonical encoding, the member bound and the stage with every declared setting and
//! the data identity of both evidence tables.
//!
//! [`CompiledDiscoveredTemporalClassTransport::execute`] runs the compiled search program on
//! the study's retained series (`CompiledExecution::run`), then, inside the transport
//! program's own dispatch, unrolls the class at the horizon as
//! `transport_discovered_temporal_structure_with_context` does and, for the estimate stage,
//! runs `estimate_discovered_temporal_transport` on the report with the same inputs and the
//! caller's execution context. The envelope and the estimate are the ones those entries return
//! for the same search outcome.
//!
//! As for the static class, a refusal of the transport request or of the estimate does not
//! discard the discovery: both are returned. A refusal of the search itself is the compiled
//! search program's error.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::result_large_err,
    reason = "the run carries the shared discovered-transport refusal type unchanged"
)]

use std::sync::Arc;

use antecedent_contract::DataClassification;
use antecedent_core::{ExecutionContext, SemanticDigest, TransportQuery, VariableId};
use antecedent_data::TimeSeriesData;
use antecedent_discovery::selective::{
    DiscoveryOutcome, PortableDiscoveryState, SelectiveRunReport, TemporalDiscoveryContract,
};

use super::compiled_discovered_transport::{
    ContractIdentity, Digest32, DiscoveredClassEvidence, DiscoveredClassTransportError, Encoded,
    EvidenceIdentity, RowSet, physical_layer,
};
use super::discovered_transport::{DEFAULT_ENVELOPE_MEMBER_BOUND, DiscoveredTransportError};
use super::discovered_transport_estimate::DiscoveredTransportEstimate;
use super::discovered_transport_temporal::{
    DiscoveredTemporalTransportReport, TemporalHorizon, estimate_discovered_temporal_transport,
    evaluate_discovered_temporal_envelope,
};
use super::program_handle::{CompiledProgramHandle, gate_program};
use super::structure_route::{CompiledExecution, DiscoveredStructure, DiscoverySpec};
use super::supplied_identity::{Canonical, Declaration, SetOf, variant};
use crate::analysis::execute::Study;
use crate::error::CausalError;
use crate::planner::PlanView;
use crate::planner::lowered::{
    ClaimDemand, Composition, DesignShape, EvidenceDecisionProgram, EvidenceRole,
    EvidenceSourceRef, FunctionalKind, IdentificationLayer, LoweredProgram, ProblemTarget,
    ProgramCell, ProgramIdentityScope, ScientificProblem, StandaloneCompositionLoweredParts,
    UncertaintyReading,
};
use antecedent_core::CanonicalWriter;

use crate::planner::statistical::{
    Realization, ResampleUnit, ResamplingMethod, ResamplingPlan, StatisticalProgram,
};

const QUESTION_TAG: &str = "antecedent.discovered_temporal_class_transport.question.v1";
/// The interval method of a temporal estimate: window rows overlap, so the kernel resamples
/// blocks of consecutive steps.
const INTERVAL_METHOD: &str = "circular_block_bootstrap";

/// What is asked of the temporal class.
#[derive(Clone, Debug)]
#[non_exhaustive]
#[allow(
    clippy::large_enum_variant,
    reason = "The public stage enum retains its existing owned report variants."
)]
pub enum DiscoveredTemporalClassStage {
    /// The structural envelope at the horizon: each member's structural verdict, no number.
    Envelope,
    /// The transported response in every windowed member, summarized as a point or a labelled
    /// structural range (`estimate_discovered_temporal_transport`). Both tables are time
    /// ordered, one row per step; an interval is a circular block bootstrap of each series.
    Estimate {
        /// Source and target series as tables.
        evidence: DiscoveredClassEvidence,
    },
}

impl DiscoveredTemporalClassStage {
    const fn label(&self) -> &'static str {
        match self {
            Self::Envelope => "envelope",
            Self::Estimate { .. } => "estimate",
        }
    }

    const fn evidence(&self) -> Option<&DiscoveredClassEvidence> {
        match self {
            Self::Envelope => None,
            Self::Estimate { evidence } => Some(evidence),
        }
    }
}

/// A transport request at a declared horizon over the class a temporal selective search of
/// `data` returns.
#[derive(Clone, Debug)]
pub struct DiscoveredTemporalClassTransportRequest {
    contract: TemporalDiscoveryContract,
    data: TimeSeriesData,
    horizon: TemporalHorizon,
    selection_targets: Vec<VariableId>,
    query: TransportQuery,
    member_bound: usize,
    stage: DiscoveredTemporalClassStage,
}

impl DiscoveredTemporalClassTransportRequest {
    /// Search `data` under `contract` and ask `stage` of the class for `query` at `horizon`,
    /// with the caller's `selection_targets` (applied at every slice) and the default member
    /// bound ([`DEFAULT_ENVELOPE_MEMBER_BOUND`]).
    ///
    /// `data` holds the contract's variables, in its order; the context the program runs
    /// under carries the contract's seed.
    #[must_use]
    pub fn new(
        contract: TemporalDiscoveryContract,
        data: TimeSeriesData,
        horizon: TemporalHorizon,
        selection_targets: Vec<VariableId>,
        query: TransportQuery,
        stage: DiscoveredTemporalClassStage,
    ) -> Self {
        Self {
            contract,
            data,
            horizon,
            selection_targets,
            query,
            member_bound: DEFAULT_ENVELOPE_MEMBER_BOUND,
            stage,
        }
    }

    /// The same request with another bound on the enumeration of the class.
    #[must_use]
    pub fn with_member_bound(mut self, member_bound: usize) -> Self {
        self.member_bound = member_bound;
        self
    }

    /// The searched series.
    #[must_use]
    pub const fn data(&self) -> &TimeSeriesData {
        &self.data
    }

    /// The declared horizon.
    #[must_use]
    pub const fn horizon(&self) -> TemporalHorizon {
        self.horizon
    }

    /// The transport query.
    #[must_use]
    pub const fn query(&self) -> &TransportQuery {
        &self.query
    }

    /// What is asked of the class.
    #[must_use]
    pub const fn stage(&self) -> &DiscoveredTemporalClassStage {
        &self.stage
    }
}

/// A temporal transport request bound to its lowered program and to the compiled structure
/// search it is composed over.
#[derive(Clone, Debug)]
pub struct CompiledDiscoveredTemporalClassTransport {
    request: DiscoveredTemporalClassTransportRequest,
    search: Study,
    search_program: SemanticDigest,
    lowered: Arc<LoweredProgram>,
}

/// The discovery and what the transport program returned over its temporal class.
#[derive(Debug)]
#[non_exhaustive]
pub struct DiscoveredTemporalClassTransportRun {
    /// What the search did (stage plan, observed work).
    pub discovery: SelectiveRunReport,
    /// The retained discovery outcome the request was made over.
    pub outcome: DiscoveryOutcome,
    /// The portable state a later search resumes from, when the adapter exports one.
    pub state: Option<PortableDiscoveryState>,
    /// Identity of the search program that ran.
    pub discovery_program_identity: Option<SemanticDigest>,
    /// Identity of the transport program.
    pub lowered_program_identity: SemanticDigest,
    /// The envelope at the horizon, or the typed refusal of the transport request. A refusal
    /// here leaves the discovery above intact.
    pub transport: Result<DiscoveredTemporalTransportReport, DiscoveredTransportError>,
    /// The estimate or its refusal; `None` for the envelope stage and when the transport
    /// request was refused.
    pub estimate: Option<Result<DiscoveredTransportEstimate, DiscoveredTransportError>>,
}

// -- identity -------------------------------------------------------------------------------------

struct Horizon(TemporalHorizon);

impl Canonical for Horizon {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.word(u64::from(self.0.horizon_steps));
        self.0.history.map(u64::from).encode(out);
    }
}

/// The stage, its settings and the identity of its evidence.
struct StageIdentity<'a> {
    stage: &'a DiscoveredTemporalClassStage,
    evidence: Option<EvidenceIdentity<'a>>,
}

impl Canonical for StageIdentity<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        variant(out, self.stage.label());
        if let Some(evidence) = &self.evidence {
            evidence.encode(out);
        }
    }
}

// -- lowering -------------------------------------------------------------------------------------

fn plan_id(stage: &DiscoveredTemporalClassStage) -> String {
    format!("discovered_temporal_class_transport.{}.v1", stage.label())
}

fn evaluator(stage: &DiscoveredTemporalClassStage) -> &'static str {
    match stage {
        DiscoveredTemporalClassStage::Envelope => {
            "antecedent::analysis::discovered_transport_temporal::transport_discovered_temporal_structure_with_context"
        }
        DiscoveredTemporalClassStage::Estimate { .. } => {
            "antecedent::analysis::discovered_transport_temporal::estimate_discovered_temporal_transport"
        }
    }
}

/// The circular block bootstrap the estimate runs on its evidence, if it runs one. Window rows
/// overlap, so every temporal interval resamples blocks of consecutive steps.
fn resampling_plan(evidence: &DiscoveredClassEvidence) -> Option<ResamplingPlan> {
    (evidence.bootstrap_replicates > 0).then_some(ResamplingPlan {
        method: ResamplingMethod::BlockBootstrap,
        replicates: evidence.bootstrap_replicates,
        unit: ResampleUnit::CalendarBlock,
    })
}

fn lower(
    request: &DiscoveredTemporalClassTransportRequest,
    search_program: SemanticDigest,
) -> Result<Arc<LoweredProgram>, CausalError> {
    let variables = request.contract.variables.as_slice();
    let searched = RowSet::of_series(&request.data, variables);
    let stage = StageIdentity {
        stage: &request.stage,
        evidence: request
            .stage
            .evidence()
            .map(|evidence| EvidenceIdentity::of(evidence, variables)),
    };
    let mut question = Declaration::new(QUESTION_TAG);
    question
        .field("search_program", &Digest32(*search_program.as_bytes()))
        .field("contract", &ContractIdentity(request.contract.identity()))
        .field("searched_rows", &searched)
        .field("horizon", &Horizon(request.horizon))
        .field("selection_targets", &SetOf(request.selection_targets.as_slice()))
        .field("query", &Encoded(&request.query))
        .field("member_bound", &request.member_bound)
        .field("stage", &stage);
    let question = question.finish();

    let columns = variables.len() as u64;
    let mut rows = searched.rows();
    let mut sources = vec![
        EvidenceSourceRef {
            role: EvidenceRole::DiscoveredStructure,
            digest: Some(*search_program.as_bytes()),
        },
        EvidenceSourceRef { role: EvidenceRole::TransportSource, digest: Some(question) },
    ];
    let mut resampling = None;
    if let Some(evidence) = &stage.evidence {
        rows = rows.saturating_add(evidence.source.rows()).saturating_add(evidence.target.rows());
        sources.push(EvidenceSourceRef {
            role: EvidenceRole::Observations,
            digest: Some(evidence.source.digest()),
        });
        sources.push(EvidenceSourceRef {
            role: EvidenceRole::Observations,
            digest: Some(evidence.target.digest()),
        });
        resampling = resampling_plan(evidence.evidence);
    }
    let design = DesignShape::quoted(rows, columns, true);
    let plan_id = plan_id(&request.stage);
    let scientific = ScientificProblem {
        runtime_query: None,
        identity_scope: ProgramIdentityScope::Semantic,
        target: ProblemTarget::QueryFunctional {
            kind: FunctionalKind::InterventionalDistribution,
            outcome: None,
            query: question,
        },
        plan_id: Arc::from(plan_id.as_str()),
        data: DataClassification::Temporal,
        graph_class: "temporal_markov_equivalence_class_of_a_temporal_selective_search",
        query_variables: Arc::from(variables),
        source_digest: Some(searched.digest()),
        support_coordinate: None,
        supported: false,
        support_status: None,
    };
    let statistical = StatisticalProgram {
        identifier: None,
        estimator: None,
        realization: Realization::ExactPoint { evaluator: Arc::from(evaluator(&request.stage)) },
        models: Arc::from([]),
        folds: None,
        resampling,
        posterior: None,
        design,
        operators: Arc::from([]),
    };
    let stages =
        if matches!(request.stage, DiscoveredTemporalClassStage::Envelope) { 2 } else { 3 };
    let evidence = EvidenceDecisionProgram {
        sources: Arc::from(sources),
        composition: Composition::Chained { stages },
        decision: None,
        planning: None,
        chain: None,
    };
    let physical = physical_layer(&plan_id, rows, columns, design)?;
    let identification = IdentificationLayer::PerExecution {
        reason: "every windowed member of the discovered temporal class is identified each time \
                 the program runs",
    };
    let uncertainty =
        if resampling.is_some() { UncertaintyReading::Sampling } else { UncertaintyReading::None };
    Ok(Arc::new(
        StandaloneCompositionLoweredParts {
            cell: ProgramCell::DiscoveredTemporalClassEnvelope,
            scientific,
            identification,
            statistical,
            evidence,
            physical,
            claim: ClaimDemand { uncertainty, kind: None },
        }
        .finish(),
    ))
}

impl Study {
    /// Compile this transport operation for callers using the original study entry point.
    ///
    /// # Errors
    /// As [`CompiledDiscoveredTemporalClassTransport::compile`].
    #[deprecated(
        since = "3.2.0",
        note = "Use CompiledDiscoveredTemporalClassTransport::compile. Scheduled for removal in 4.0."
    )]
    pub fn compile_discovered_temporal_class_transport(
        request: DiscoveredTemporalClassTransportRequest,
        ctx: &ExecutionContext,
    ) -> Result<CompiledDiscoveredTemporalClassTransport, CausalError> {
        CompiledDiscoveredTemporalClassTransport::compile(request, ctx)
    }
}

impl CompiledDiscoveredTemporalClassTransport {
    /// Compile the temporal structure search of `request` and bind the transport request over
    /// its class at the declared horizon.
    ///
    /// # Errors
    ///
    /// `public_builder_reentry` inside another program's lowered dispatch; the refusals of the
    /// selective contract (`DiscoverySpec::selective_temporal`), of the study build and of
    /// [`Study::compile`] for the search; a physical operator that cannot be declared. The
    /// transport request and its evidence are checked by their kernels when the program runs.
    pub fn compile(
        request: DiscoveredTemporalClassTransportRequest,
        ctx: &ExecutionContext,
    ) -> Result<CompiledDiscoveredTemporalClassTransport, CausalError> {
        crate::analysis::lowering::refuse_reentry(ctx)?;
        let spec = DiscoverySpec::selective_temporal(request.contract.clone())?;
        let search = Study::series(request.data.clone())
            .discovery(spec, request.contract.variables.clone())
            .build()?;
        let plan = search.compile(ctx)?;
        let search_program = plan.lowered().map(LoweredProgram::identity).ok_or_else(|| {
            crate::compile_reason!(
                "invalid_argument",
                "the compiled structure search carries no lowered program"
            )
        })?;
        let lowered = lower(&request, search_program)?;
        Ok(CompiledDiscoveredTemporalClassTransport { request, search, search_program, lowered })
    }
}

impl CompiledProgramHandle for CompiledDiscoveredTemporalClassTransport {
    fn program(&self) -> &Arc<LoweredProgram> {
        &self.lowered
    }
}

impl CompiledDiscoveredTemporalClassTransport {
    /// Inspect all six compiler layers.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        &self.lowered
    }

    /// Inspect the plan, including the support decision of its unit, without evaluating.
    #[must_use]
    pub fn plan_view(&self) -> PlanView {
        CompiledProgramHandle::plan_view(self)
    }

    /// The bound request.
    #[must_use]
    pub const fn request(&self) -> &DiscoveredTemporalClassTransportRequest {
        &self.request
    }

    /// The study whose compiled structure search the program is composed over.
    #[must_use]
    pub const fn search(&self) -> &Study {
        &self.search
    }

    /// Identity of the compiled structure search program.
    #[must_use]
    pub const fn search_program_identity(&self) -> SemanticDigest {
        self.search_program
    }

    /// Run the temporal structure search, then the transport request at the horizon and, for
    /// the estimate stage, the estimate over the class.
    ///
    /// The context's master seed must be the contract's seed, as for the search itself.
    ///
    /// # Errors
    ///
    /// [`DiscoveredClassTransportError::Program`] inside another program's dispatch or from
    /// the support gate; [`DiscoveredClassTransportError::Search`] when the compiled search
    /// refuses, fails or is cancelled. A refusal of the transport request or of the estimate is
    /// returned inside the run.
    pub fn execute(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<DiscoveredTemporalClassTransportRun, DiscoveredClassTransportError> {
        crate::analysis::lowering::refuse_reentry(ctx)
            .map_err(DiscoveredClassTransportError::Program)?;
        // The search program runs first, outside this program's dispatch: it is a program of
        // its own, prepared and executed by the compiler on the study's retained series.
        let execution = CompiledExecution::run(&self.search, ctx)
            .map_err(DiscoveredClassTransportError::Search)?;
        let found = match execution.result().discovery().map(|payload| &payload.structure) {
            Some(DiscoveredStructure::Selective(found)) => found.as_ref().clone(),
            _ => {
                return Err(DiscoveredClassTransportError::Search(crate::compile_reason!(
                    "invalid_argument",
                    "the compiled structure search returned no selective outcome"
                )));
            }
        };
        let scoped = ctx.enter_lowered_dispatch(self.lowered.identity());
        let publication = gate_program(&scoped, self).map_err(|refusal| {
            DiscoveredClassTransportError::Program(CausalError::from(refusal))
        })?;
        let request = &self.request;
        let transport = evaluate_discovered_temporal_envelope(
            &found.outcome,
            request.horizon,
            &request.selection_targets,
            &request.query,
            request.member_bound,
            &scoped,
        );
        let estimate = match (&request.stage, &transport) {
            (DiscoveredTemporalClassStage::Estimate { evidence }, Ok(report)) => {
                Some(estimate_discovered_temporal_transport(
                    report,
                    &request.query,
                    &evidence.borrowed(),
                    &scoped,
                ))
            }
            _ => None,
        };
        let publish = transport.is_ok() && estimate.as_ref().is_none_or(Result::is_ok);
        let interval =
            matches!(&estimate, Some(Ok(estimate)) if estimate.answer().interval.is_some());
        let run = DiscoveredTemporalClassTransportRun {
            discovery: found.report,
            outcome: found.outcome,
            state: found.state,
            discovery_program_identity: execution.lowered_identity(),
            lowered_program_identity: self.lowered.identity(),
            transport,
            estimate,
        };
        if !publish {
            return Ok(run);
        }
        // The interval is the program's: the record of its complete procedure is owned by the
        // unit this program runs under.
        if interval {
            publication.returned_interval(INTERVAL_METHOD);
            Ok(run)
        } else {
            publication.finish(Ok(run))
        }
    }
}

#[cfg(test)]
mod site_tests {
    use std::sync::Arc;

    use antecedent_core::{
        ContinuousDomain, GridSpec, ResponseFunctional, ResponseQuery, SemanticDigest,
        TransportQuery, VariableId,
    };
    use antecedent_data::{TabularData, TimeSeriesData};
    use antecedent_discovery::selective::{
        CiTestSpec, TemporalAlgorithm, TemporalDiscoveryContract,
    };

    use super::{
        DiscoveredClassEvidence, DiscoveredTemporalClassStage,
        DiscoveredTemporalClassTransportRequest, TemporalHorizon, lower,
    };
    use crate::identity_laws::{all_distinct, set_laws};

    fn v(raw: u32) -> VariableId {
        VariableId::from_raw(raw)
    }

    fn columns(shift: f64) -> [Vec<f64>; 3] {
        let x = vec![0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
        let y = x.iter().map(|value| value + shift).collect();
        let z = vec![1.0, 0.0, 1.0, 1.0, 0.0, 0.0];
        [x, y, z]
    }

    fn series(shift: f64) -> TimeSeriesData {
        let [x, y, z] = columns(shift);
        TimeSeriesData::from_f64_columns([("x", &x[..]), ("y", &y[..]), ("z", &z[..])], 1)
            .expect("a series")
    }

    fn table(shift: f64) -> TabularData {
        let [x, y, z] = columns(shift);
        TabularData::from_f64_columns([("x", &x[..]), ("y", &y[..]), ("z", &z[..])])
            .expect("a table")
    }

    fn request(
        targets: Vec<VariableId>,
        horizon_steps: u32,
        stage: DiscoveredTemporalClassStage,
    ) -> DiscoveredTemporalClassTransportRequest {
        let contract = TemporalDiscoveryContract::new(
            TemporalAlgorithm::PcmciPlus,
            vec![v(0), v(1), v(2)],
            CiTestSpec::named("parcorr"),
            7,
        );
        let query = TransportQuery::new(
            ResponseQuery::new(ResponseFunctional::MeanCurve {
                outcome: v(1),
                treatment: ContinuousDomain::new(v(0), GridSpec::Values(Arc::from([0.0, 1.0]))),
            }),
            "trial",
            "clinic",
            [v(0)],
        );
        DiscoveredTemporalClassTransportRequest::new(
            contract,
            series(0.0),
            TemporalHorizon { horizon_steps, history: None },
            targets,
            query,
            stage,
        )
    }

    fn identity(request: &DiscoveredTemporalClassTransportRequest, search: u8) -> SemanticDigest {
        lower(request, SemanticDigest::from_bytes([search; 32])).expect("lowered").identity()
    }

    fn estimate(replicates: u32) -> DiscoveredTemporalClassStage {
        let mut evidence = DiscoveredClassEvidence::new(table(0.0), table(1.0));
        evidence.bootstrap_replicates = replicates;
        DiscoveredTemporalClassStage::Estimate { evidence }
    }

    #[test]
    fn site_compiled_discovered_temporal_transport_question_sets_the_targets_and_binds_the_stage() {
        set_laws(&[v(1), v(2)], |targets| {
            Some(identity(&request(targets.to_vec(), 1, DiscoveredTemporalClassStage::Envelope), 0))
        });
        let envelope = request(vec![v(2)], 1, DiscoveredTemporalClassStage::Envelope);
        all_distinct(&[
            identity(&envelope, 0),
            identity(&envelope, 1),
            identity(&envelope.clone().with_member_bound(5), 0),
            identity(&request(vec![v(2)], 2, DiscoveredTemporalClassStage::Envelope), 0),
            identity(&request(vec![v(2)], 1, estimate(0)), 0),
            identity(&request(vec![v(2)], 1, estimate(10)), 0),
        ]);
    }

    #[test]
    fn site_compiled_discovered_temporal_transport_runs_under_the_temporal_class_envelope_family() {
        let lowered =
            lower(&request(vec![v(2)], 1, estimate(10)), SemanticDigest::from_bytes([0; 32]))
                .expect("lowered");
        assert_eq!(
            crate::analysis::supplied_terminal::family_unit(lowered.cell()),
            crate::analysis::supplied_terminal::family_unit(
                crate::planner::lowered::ProgramCell::DiscoveredTemporalClassEnvelope
            )
        );
    }
}
