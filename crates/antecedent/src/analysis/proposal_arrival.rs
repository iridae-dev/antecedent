//! Actual finite arrived-study estimation through the original checked transport evaluator.
//! The structural proposal receipt remains hypothetical; this result is empirical point only.
// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent_core::{EvidenceCatalog, ExecutionContext, VariableId, reason_code};
use antecedent_design::design_ranking_artifact::{
    ConsumeExpectation, DesignRankingArtifactWire, consume_wire,
};
use antecedent_design::proposal_receipt::{
    Arrival, ArrivalVerdict, ArrivedEvidence, ProposalBundle, on_arrival,
};
use antecedent_design::{
    DurableStudyCandidate, HedgeRepairFamily, RepairConsumeLimits, RepairFamilyRef,
    RepairReportArtifact, TransportRepairFamily, ZTransportFailureSnapshot, ZTransportRepairFamily,
};
use antecedent_expr::execution_counts::{StaticWorkCounts, count_static_work};
use antecedent_expr::{
    Assignment, ExactEvaluationLimits, ExactEvaluationPlan, ExactEvaluationSpec,
    ExactTransportData, LawTolerance,
};
use antecedent_graph::SelectionDiagram;
use antecedent_identify::{
    CatalogTransportResult, ClassicalTransportQuery, SidLimits, bind_z_transport_catalog,
    identify_catalog_transport, verify_z_transport_derivation,
};
use antecedent_io::convert::{from_cbor, to_cbor};
use antecedent_io::exact_law_wire::ExactLawWire;
use antecedent_io::expr_wire::{ExprArenaWire, expr_arena_to_wire};
use antecedent_io::mz_transport_artifact::MzTransportPointWire;
use antecedent_io::query_wire::ValueWire;
use antecedent_io::transport_catalog_wire::EvidenceCatalogWire;
use antecedent_io::{IoError, admg_from_wire};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, sync::Arc};

use crate::analysis::supplied_identity::{Declaration, Wire};
use crate::analysis::supplied_terminal::{FamilyPublication, enter_family};
use crate::planner::lowered::ProgramCell;

/// Identity of an arrival: the request, by its wire, and the byte bounds it is checked under.
fn arrival_question(request: &ArrivalRequest, limits: ArrivalLimits) -> [u8; 32] {
    let mut d = Declaration::new("antecedent.design.proposal_arrival.v2");
    d.field("request", &Wire(request))
        .field("max_bytes", &limits.max_bytes)
        .field("max_source_artifact_bytes", &limits.max_source_artifact_bytes);
    d.finish()
}

fn arrival_publication(
    ctx: &ExecutionContext,
    entry: &'static str,
    request: &ArrivalRequest,
    limits: ArrivalLimits,
) -> Result<(ExecutionContext, FamilyPublication), IoError> {
    enter_family(ctx, ProgramCell::ProposalArrival, entry, arrival_question(request, limits))
        .map_err(|refusal| IoError::Refused {
            code: refusal.code(),
            message: refusal.message().into(),
        })
}

/// Former fixed ceiling on a self-contained input/result body. No longer enforced: a body is
/// admitted against the execution context's memory limit before it is decoded.
#[deprecated(
    since = "3.1.0",
    note = "no longer enforced; the execution context's memory limit admits the body; removed in 4.0"
)]
pub const MAX_ARRIVAL_BYTES: usize = 32 * 1024 * 1024;

/// Optional caller byte bounds of an arrival request and artifact, checked before decoding.
/// The default states none: the execution context's memory limit admits the bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ArrivalLimits {
    /// Largest self-contained artifact body; `None` states no bound of the caller's own.
    pub max_bytes: Option<usize>,
    /// Largest repair or ranking artifact carried by a request; `None` states no bound of the
    /// caller's own.
    pub max_source_artifact_bytes: Option<usize>,
}

impl ArrivalLimits {
    /// Whether a source artifact of `len` bytes is within the caller's bound.
    pub(crate) fn admits_source(&self, len: usize) -> bool {
        self.max_source_artifact_bytes.is_none_or(|max| len <= max)
    }

    /// Whether an artifact body of `len` bytes is within the caller's bound.
    pub(crate) fn admits_body(&self, len: usize) -> bool {
        self.max_bytes.is_none_or(|max| len <= max)
    }
}

impl Default for ArrivalLimits {
    fn default() -> Self {
        Self { max_bytes: None, max_source_artifact_bytes: None }
    }
}
/// Actual arrived-study input, retaining the original proposal-producing artifacts.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArrivalRequest {
    /// Original independently consumed repair report.
    pub repair_artifact: Vec<u8>,
    /// Original independently consumed study ranking.
    pub ranking_artifact: Vec<u8>,
    /// Original ranked candidate semantic identity.
    pub candidate_id: String,
    /// Full original catalog plus the actual one delivered study regime and binding.
    pub catalog: EvidenceCatalogWire,
    /// Unchanged original source/target providers needed by the checked formula.
    pub base_laws: Vec<ExactLawWire>,
    /// Empirical cell-count tables for the delivered study's disjoint intervention worlds.
    pub arrived_laws: Vec<ExactLawWire>,
    /// Concrete original-query treatment assignment.
    pub assignment: Vec<(u32, ValueWire)>,
    /// Finite evaluation operation bound.
    pub operations: usize,
    /// Finite evaluation recursion bound.
    pub depth: usize,
    /// Finite support row bound.
    pub support_rows: usize,
    /// Whether the delivered trial used independent fixed assignment.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub independent_fixed_assignment: bool,
}
/// Actual successful numerical engine work, measured in the engine itself.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArrivalWork {
    /// Original expression compilation count.
    pub program_compilations: u64,
    /// Original numerical provider construction count.
    pub provider_bindings: u64,
    /// Actual uncached factor evaluations.
    pub factor_evaluations: u64,
    /// Original distribution/mean integrations.
    pub integrations: u64,
    /// Actual factor-provider calls.
    pub provider_calls: u64,
}
impl From<StaticWorkCounts> for ArrivalWork {
    fn from(c: StaticWorkCounts) -> Self {
        Self {
            program_compilations: c.program_compilations,
            provider_bindings: c.provider_bindings,
            factor_evaluations: c.factor_evaluations,
            integrations: c.integrations,
            provider_calls: c.provider_calls,
        }
    }
}
/// Independently replayable arrived-study point result. It does not validate an interval.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArrivalPoint {
    /// Original bundle identity reconstructed from the retained artifacts.
    pub proposal_identity: String,
    /// Original candidate identity.
    pub candidate_id: String,
    /// Delivered snapshot identity.
    pub snapshot: String,
    /// Actual observed count total, reconciled with the original planned sample size.
    pub sample_size: u64,
    /// Original theorem record serialized without a caller-issued certificate.
    pub proof: Vec<u8>,
    /// Actual checked provider-bound original expression.
    pub program: ExprArenaWire,
    /// Checked root in the original expression.
    pub root: u32,
    /// Full evaluated atom probabilities.
    pub point: MzTransportPointWire,
    /// Scalar outcome mean, absent when the query has joint outcomes.
    pub mean: Option<f64>,
    /// Always `empirical_point_only`.
    pub inference: String,
    /// Always `not_measured`.
    pub calibration: String,
    /// Engine-observed successful numerical operations.
    pub work: ArrivalWork,
}
/// Self-contained request and reproduced scientific result, sealed together.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArrivalArtifact {
    /// Current schema version.
    pub version: u32,
    /// Actual original artifacts and raw numerical providers.
    pub request: ArrivalRequest,
    /// Original-engine scientific output.
    pub result: ArrivalPoint,
    /// BLAKE3 digest of request and result, excluding this field.
    pub identity: String,
}
fn refused(detail: &'static str) -> IoError {
    IoError::Refused { code: reason_code!("invalid_argument"), message: detail.into() }
}
fn unsupported(detail: &'static str) -> IoError {
    IoError::Refused { code: reason_code!("route_not_supported"), message: detail.into() }
}
fn native_error(e: impl std::fmt::Display) -> IoError {
    IoError::Refused {
        code: reason_code!("invalid_argument"),
        message: format!("proposal_arrival.original_consumer_refused: {e}"),
    }
}
/// Deepest evaluation recursion a request may declare; the evaluator recurses on it.
const MAX_EVALUATION_DEPTH: usize = 256;
/// Structural bounds of a request: nonempty evaluation bounds, an arrived study, a bounded
/// recursion depth and bounded source artifacts. Sizes of laws, catalogs and assignments are
/// not bounded by literals; [`budget`] admits them against the caller's memory limit.
fn bounds(r: &ArrivalRequest, limits: ArrivalLimits) -> Result<(), IoError> {
    if !limits.admits_source(r.repair_artifact.len())
        || !limits.admits_source(r.ranking_artifact.len())
        || r.arrived_laws.is_empty()
        || r.operations == 0
        || r.depth == 0
        || r.depth > MAX_EVALUATION_DEPTH
        || r.support_rows == 0
    {
        return Err(unsupported(
            antecedent_core::reason_details::proposal_arrival::BOUNDS_EXCEEDED,
        ));
    }
    Ok(())
}
/// Admit the request's tables against the context memory limit: every law cell is read as
/// a probability and a count, and every axis value is retained.
fn budget(r: &ArrivalRequest, ctx: &ExecutionContext) -> Result<(), IoError> {
    let cells = r.base_laws.iter().chain(&r.arrived_laws).fold(0_u64, |total, law| {
        let axes: usize = law.axes.iter().map(|(_, values)| values.len()).sum();
        let counts = law.empirical_counts.as_ref().map_or(0, Vec::len);
        total.saturating_add(
            u64::try_from(law.probabilities.len().saturating_add(counts).saturating_add(axes))
                .unwrap_or(u64::MAX),
        )
    });
    let rows = u64::try_from(r.support_rows).unwrap_or(u64::MAX);
    // Eight bytes per value, doubled for the decoded copy and the evaluation's own table.
    let bytes = cells.saturating_add(rows).saturating_mul(16);
    if ctx.memory_limit_bytes().into_iter().any(|limit| bytes > limit) {
        return Err(unsupported(
            antecedent_core::reason_details::proposal_arrival::BOUNDS_EXCEEDED,
        ));
    }
    Ok(())
}
fn ids(raw: &[u32]) -> Arc<[VariableId]> {
    raw.iter().copied().map(VariableId::from_raw).collect::<Vec<_>>().into()
}
enum Family {
    Transport(Box<TransportRepairFamily>),
    Z(Box<ZTransportRepairFamily>),
    Hedge(Box<HedgeRepairFamily>, EvidenceCatalog, u32, u32, String),
}
impl Family {
    fn reference(&self) -> RepairFamilyRef<'_> {
        match self {
            Self::Transport(f) => RepairFamilyRef::Transport(f),
            Self::Z(f) => RepairFamilyRef::ZTransport(f),
            Self::Hedge(f, ..) => RepairFamilyRef::Hedge(f),
        }
    }
    fn base(&self) -> &EvidenceCatalog {
        match self {
            Self::Transport(f) => f.base_catalog(),
            Self::Z(f) => f.snapshot().catalog(),
            Self::Hedge(_, base, ..) => base,
        }
    }
}
fn family(
    a: &RepairReportArtifact,
    r: &ArrivalRequest,
    ctx: &ExecutionContext,
) -> Result<Family, IoError> {
    match (a.premises.family.as_str(), &a.premises.transport, &a.premises.z_transport) {
        ("transport", Some(t), None) => {
            let graph = admg_from_wire(&t.graph)?;
            let diagram = SelectionDiagram::try_new(graph, ids(&t.selection_targets).to_vec())
                .map_err(native_error)?;
            let query = ClassicalTransportQuery {
                outcomes: ids(&t.outcomes),
                treatments: ids(&t.treatments),
                source: t.source.as_str().into(),
                target: t.target.as_str().into(),
            };
            let catalog = a
                .data
                .catalog
                .as_ref()
                .ok_or_else(|| {
                    refused(antecedent_core::reason_details::proposal_arrival::BASE_CATALOG_MISSING)
                })?
                .to_catalog()?;
            Ok(Family::Transport(Box::new(
                TransportRepairFamily::try_new(
                    diagram,
                    query,
                    catalog,
                    SidLimits { steps: t.sid_steps, depth: t.sid_depth },
                    ctx,
                )
                .map_err(native_error)?,
            )))
        }
        ("z_transport", None, Some(z)) => {
            let limits = SidLimits { steps: z.sid_steps, depth: z.sid_depth };
            let snapshot = ZTransportFailureSnapshot::from_wire(&z.snapshot, limits, ctx)
                .map_err(native_error)?;
            Ok(Family::Z(Box::new(
                ZTransportRepairFamily::try_new(snapshot, limits).map_err(native_error)?,
            )))
        }
        ("hedge", None, None) => {
            let i = a.premises.identification.as_ref().ok_or_else(|| {
                refused(antecedent_core::reason_details::proposal_arrival::PROOF_NOT_BOUND)
            })?;
            let graph = admg_from_wire(i.admg.as_ref().ok_or_else(|| {
                refused(antecedent_core::reason_details::proposal_arrival::PROOF_NOT_BOUND)
            })?)?;
            let f = HedgeRepairFamily::try_new(
                graph,
                VariableId::from_raw(i.treatment),
                VariableId::from_raw(i.outcome),
                i.population.as_str(),
                ids(a.data.base_law.as_deref().unwrap_or(&[])).iter().copied(),
            )
            .map_err(native_error)?;
            if !r.independent_fixed_assignment
                || !r.base_laws.is_empty()
                || r.catalog.environments.len() != 1
                || r.catalog.environments[0].identity != i.population
                || !r.catalog.environments[0].selection_targets.is_empty()
                || r.catalog.target_sampling.is_some()
            {
                return Err(unsupported(antecedent_core::reason_details::proposal_arrival::INDEPENDENT_JOINT_STUDY_REQUIRED));
            }
            let mut base = r.catalog.to_catalog()?;
            base.regimes = Arc::from([]);
            base.bindings = Arc::from([]);
            Ok(Family::Hedge(Box::new(f), base, i.treatment, i.outcome, i.population.clone()))
        }
        _ => Err(unsupported(
            antecedent_core::reason_details::proposal_arrival::FAMILY_NOT_SUPPORTED,
        )),
    }
}
fn validate_base_providers(r: &ArrivalRequest, f: &Family) -> Result<(), IoError> {
    for l in &r.base_laws {
        let regime = f
            .base()
            .regimes
            .iter()
            .find(|x| x.id.raw() == l.regime && x.population.as_ref() == l.population)
            .ok_or_else(|| {
                refused(antecedent_core::reason_details::proposal_arrival::BASE_PROVIDER_MISMATCH)
            })?;
        let b = f.base().bindings.iter().find(|b| b.regime == regime.id).ok_or_else(|| {
            refused(antecedent_core::reason_details::proposal_arrival::BASE_PROVIDER_MISMATCH)
        })?;
        if b.snapshot_identity.as_ref() != l.snapshot {
            return Err(refused(
                antecedent_core::reason_details::proposal_arrival::BASE_PROVIDER_MISMATCH,
            ));
        }
    }
    Ok(())
}
#[allow(
    clippy::too_many_lines,
    reason = "One flat sequence of independent delivery checks, each returning its own refusal."
)]
fn validate_delivery(
    r: &ArrivalRequest,
    f: &Family,
    candidate: &DurableStudyCandidate,
) -> Result<(EvidenceCatalog, u64, String, Vec<antecedent_core::EvidenceRegime>), IoError> {
    let base = EvidenceCatalogWire::from_catalog(f.base());
    if base.environments != r.catalog.environments
        || base.target_sampling != r.catalog.target_sampling
        || base.regimes.iter().any(|x| !r.catalog.regimes.contains(x))
        || base.bindings.iter().any(|x| !r.catalog.bindings.contains(x))
        || r.catalog.bindings.len() != base.bindings.len() + 1
    {
        return Err(refused(
            antecedent_core::reason_details::proposal_arrival::BASE_CATALOG_CHANGED,
        ));
    }
    let catalog = r.catalog.to_catalog()?;
    let delivered: Vec<_> = catalog
        .regimes
        .iter()
        .filter(|x| !f.base().regimes.iter().any(|b| b.id == x.id))
        .cloned()
        .collect();
    if delivered.len() != 1
        || catalog.regimes.len() != f.base().regimes.len() + 1
        || candidate.unit_rules.cluster.is_some()
        || candidate.unit_rules.whole_cluster_sampling
        || !candidate.joint_measurement
    {
        return Err(unsupported(
            antecedent_core::reason_details::proposal_arrival::INDEPENDENT_JOINT_STUDY_REQUIRED,
        ));
    }
    let regime = &delivered[0];
    if let Family::Hedge(_, _, treatment, outcome, population) = f {
        if !candidate
            .feasibility_notes
            .iter()
            .any(|note| note.as_ref() == "antecedent.experiment_assignment.v1:independent_fixed")
        {
            return Err(unsupported(
                antecedent_core::reason_details::proposal_arrival::INDEPENDENT_JOINT_STUDY_REQUIRED,
            ));
        }
        if regime.population.as_ref() != population
            || regime.interventions.as_ref() != [VariableId::from_raw(*treatment)]
            || regime.measured.as_ref() != [VariableId::from_raw(*outcome)]
            || !regime.intervention_values.is_empty()
        {
            return Err(unsupported(
                antecedent_core::reason_details::proposal_arrival::FAMILY_NOT_SUPPORTED,
            ));
        }
        #[allow(
            clippy::float_cmp,
            reason = "A binary outcome is exactly 0 or 1; any other float is refused."
        )]
        let binary = |v: &ValueWire| match v {
            ValueWire::Float64(x) if *x == 0.0 => Some(false),
            ValueWire::Float64(x) if *x == 1.0 => Some(true),
            ValueWire::Int64(0) => Some(false),
            ValueWire::Int64(1) => Some(true),
            ValueWire::Bool(x) => Some(*x),
            _ => None,
        };
        let arms: BTreeSet<_> = r
            .arrived_laws
            .iter()
            .filter_map(|l| l.interventions.first().and_then(|(_, v)| binary(v)))
            .collect();
        if r.arrived_laws.len() != 2
            || arms.len() != 2
            || !r.arrived_laws.iter().all(|l| l.interventions.len() == 1)
        {
            return Err(refused(
                antecedent_core::reason_details::proposal_arrival::PROVIDER_BINDING_MISMATCH,
            ));
        }
    }
    let binding = catalog.bindings.iter().find(|b| b.regime == regime.id).ok_or_else(|| {
        refused(antecedent_core::reason_details::proposal_arrival::BINDING_MISSING)
    })?;
    if regime.evidence_kind != antecedent_core::EvidenceKind::Available
        || !regime.conditioned_on.is_empty()
        || regime.selection != antecedent_core::SamplingSelection::Population
        || regime.origin != antecedent_core::LawOrigin::Measured
        || regime.distribution != antecedent_core::DistributionAvailability::Joint
        || binding.sampling != antecedent_core::SamplingDesign::Independent
        || binding.weights.is_some()
        || binding.dependence != antecedent_core::DependenceGroup::IndependentStudies
    {
        return Err(unsupported(
            antecedent_core::reason_details::proposal_arrival::INDEPENDENT_JOINT_STUDY_REQUIRED,
        ));
    }
    let mut total = 0u64;
    let measured: BTreeSet<_> = regime.measured.iter().map(|v| v.raw()).collect();
    let interventions: BTreeSet<_> = regime.interventions.iter().map(|v| v.raw()).collect();
    for l in &r.arrived_laws {
        let counts = l.empirical_counts.as_ref().ok_or_else(|| {
            refused(antecedent_core::reason_details::proposal_arrival::RAW_COUNTS_REQUIRED)
        })?;
        if l.population != regime.population.as_ref()
            || l.regime != regime.id.raw()
            || l.snapshot != binding.snapshot_identity.as_ref()
            || l.origin != "empirical_plugin"
            || l.axes.iter().map(|(v, _)| *v).collect::<BTreeSet<_>>() != measured
            || l.interventions.iter().map(|(v, _)| *v).collect::<BTreeSet<_>>() != interventions
        {
            return Err(refused(
                antecedent_core::reason_details::proposal_arrival::PROVIDER_BINDING_MISMATCH,
            ));
        }
        for a in regime.intervention_values.iter() {
            if !l
                .interventions
                .iter()
                .any(|(v, value)| *v == a.variable.raw() && value.to_value() == a.value)
            {
                return Err(refused(
                    antecedent_core::reason_details::proposal_arrival::PROVIDER_BINDING_MISMATCH,
                ));
            }
        }
        for count in counts {
            total = total.checked_add(*count).ok_or_else(|| {
                refused(antecedent_core::reason_details::proposal_arrival::SAMPLE_SIZE_MISMATCH)
            })?;
        }
    }
    if total != candidate.sample_size {
        return Err(refused(
            antecedent_core::reason_details::proposal_arrival::SAMPLE_SIZE_MISMATCH,
        ));
    }
    validate_base_providers(r, f)?;
    let snapshot = binding.snapshot_identity.to_string();
    Ok((catalog, total, snapshot, delivered))
}
struct BoundArrivalProgram {
    arena: antecedent_expr::CausalExprArena,
    root: antecedent_expr::ExprId,
    outcomes: Arc<[VariableId]>,
    treatments: Arc<[VariableId]>,
    proof: Vec<u8>,
    data: ExactTransportData,
}
fn bind_arrival_program(
    r: &ArrivalRequest,
    family: &Family,
    catalog: &EvidenceCatalog,
    arrival_proof: &[u8],
    ctx: &ExecutionContext,
) -> Result<BoundArrivalProgram, IoError> {
    let laws = r
        .base_laws
        .iter()
        .chain(&r.arrived_laws)
        .map(ExactLawWire::to_law)
        .collect::<Result<Vec<_>, _>>()?;
    let data = ExactTransportData::try_new(laws, r.support_rows).map_err(native_error)?;
    let (arena, root, outcomes, treatments, proof, data) = match family {
        Family::Transport(f) => {
            let CatalogTransportResult::Identified(bound) =
                identify_catalog_transport(f.diagram(), f.query(), catalog, f.sid_limits(), ctx)
                    .map_err(native_error)?
            else {
                return Err(refused(
                    antecedent_core::reason_details::proposal_arrival::PROOF_NOT_BOUND,
                ));
            };
            (
                bound.arena().clone(),
                bound.root(),
                f.query().outcomes.clone(),
                f.query().treatments.clone(),
                to_cbor(&bound.derivation().to_record())?,
                data,
            )
        }
        Family::Hedge(_, _, treatment, outcome, population) => {
            let regime = catalog.regimes.first().ok_or_else(|| {
                refused(antecedent_core::reason_details::proposal_arrival::PROOF_NOT_BOUND)
            })?;
            let mut arena = antecedent_expr::CausalExprArena::new();
            let variables = arena.intern_var_set([VariableId::from_raw(*outcome)]);
            let conditioned_on = arena.empty_var_set();
            let intervention = arena.intern_intervention_set([VariableId::from_raw(*treatment)]);
            let root = arena
                .intern_distribution_tagged(
                    antecedent_expr::DistributionLeaf {
                        variables,
                        conditioned_on,
                        intervention,
                        domain: antecedent_expr::DomainRef::Interventional,
                    },
                    population.as_str(),
                    Some(regime.id),
                    Some(antecedent_expr::DomainRef::Interventional),
                )
                .map_err(native_error)?;
            (arena, root, ids(&[*outcome]), ids(&[*treatment]), arrival_proof.to_vec(), data)
        }
        Family::Z(f) => {
            let s = f.snapshot();
            let derivation = s.derivation().ok_or_else(|| {
                refused(antecedent_core::reason_details::proposal_arrival::PROOF_NOT_BOUND)
            })?;
            verify_z_transport_derivation(s.diagram(), s.query(), derivation, f.sid_limits(), ctx)
                .map_err(native_error)?;
            let bound = bind_z_transport_catalog(s.diagram(), s.query(), derivation, catalog)
                .map_err(native_error)?;
            let data = data.with_world_bound_leaves(bound.cited_regimes().to_vec());
            (
                bound.arena().clone(),
                bound.root(),
                s.query().outcomes.clone(),
                s.query().treatments.clone(),
                to_cbor(&derivation.to_record())?,
                data,
            )
        }
    };
    Ok(BoundArrivalProgram { arena, root, outcomes, treatments, proof, data })
}
/// Execute the original checked transport formula on actual delivered counts, under
/// caller-declared byte limits.
/// # Errors
/// Publication support, original consumer/proof failures, changed premises, sample/provider mismatch and
/// bounds, with `limits.max_source_artifact_bytes` as the source artifact bound.
pub fn execute_with_limits(
    r: &ArrivalRequest,
    ctx: &ExecutionContext,
    limits: ArrivalLimits,
) -> Result<ArrivalPoint, IoError> {
    let (scoped, publication) = arrival_publication(
        ctx,
        "antecedent.analysis.proposal_arrival.execute_with_limits",
        r,
        limits,
    )?;
    publication.finish(evaluate_arrival(r, &scoped, limits))
}

#[allow(
    clippy::too_many_lines,
    reason = "One sequential arrival evaluation that shares its locals across validation and law construction."
)]
fn evaluate_arrival(
    r: &ArrivalRequest,
    ctx: &ExecutionContext,
    limits: ArrivalLimits,
) -> Result<ArrivalPoint, IoError> {
    bounds(r, limits)?;
    budget(r, ctx)?;
    if ctx.cancellation.is_cancelled() {
        return Err(unsupported(antecedent_core::reason_details::proposal_arrival::CANCELLED));
    }
    let repair =
        RepairReportArtifact::from_bytes_within(&r.repair_artifact, ctx).map_err(native_error)?;
    repair.consume(RepairConsumeLimits::within(ctx), ctx).map_err(native_error)?;
    let ranking = DesignRankingArtifactWire::from_bytes_within(&r.ranking_artifact, ctx)
        .map_err(native_error)?;
    consume_wire(&ranking, &ConsumeExpectation::default()).map_err(native_error)?;
    let bundle = ProposalBundle::build(&repair, &ranking).map_err(native_error)?;
    let receipt = bundle.proposal(&r.candidate_id).ok_or_else(|| {
        refused(antecedent_core::reason_details::proposal_arrival::CANDIDATE_MISSING)
    })?;
    let candidate = repair
        .candidates()
        .map_err(native_error)?
        .into_iter()
        .find(|c| c.accepts_semantic_id(&r.candidate_id))
        .ok_or_else(|| {
            refused(antecedent_core::reason_details::proposal_arrival::CANDIDATE_MISSING)
        })?;
    let family = family(&repair, r, ctx)?;
    let (catalog, total, snapshot, delivered) = validate_delivery(r, &family, &candidate)?;
    let arrival = Arrival {
        snapshot_id: snapshot.clone(),
        sample_size: total,
        evidence: ArrivedEvidence::CatalogDelta(delivered),
    };
    let arrival_proof = match on_arrival(receipt, family.reference(), &candidate, &arrival, ctx)
        .map_err(native_error)?
    {
        ArrivalVerdict::Verified { checker, steps, exact, snapshot_id } => {
            if matches!(family, Family::Hedge(..)) && checker != "hedge.experiment" {
                return Err(unsupported(
                    antecedent_core::reason_details::proposal_arrival::FAMILY_NOT_SUPPORTED,
                ));
            }
            to_cbor(&(checker, steps, exact, snapshot_id))?
        }
        _ => {
            return Err(refused(
                antecedent_core::reason_details::proposal_arrival::STRUCTURAL_ARRIVAL_REFUSED,
            ));
        }
    };
    let (evaluated, counts) = count_static_work(|| {
        let BoundArrivalProgram { arena, root, outcomes, treatments, proof, data } =
            bind_arrival_program(r, &family, &catalog, &arrival_proof, ctx)?;
        let assigned: BTreeSet<_> = r.assignment.iter().map(|(v, _)| *v).collect();
        if assigned.len() != r.assignment.len()
            || assigned != treatments.iter().map(|v| v.raw()).collect()
        {
            return Err(refused(
                antecedent_core::reason_details::proposal_arrival::ASSIGNMENT_MISMATCH,
            ));
        }
        let request = Assignment::from_pairs(
            r.assignment.iter().map(|(v, x)| (VariableId::from_raw(*v), x.to_value())),
        );
        let plan = ExactEvaluationPlan::compile(
            ExactEvaluationSpec {
                arena: &arena,
                root,
                outcomes: outcomes.clone(),
                request,
                limits: ExactEvaluationLimits { operations: r.operations, depth: r.depth },
                tolerance: LawTolerance::default(),
            },
            data,
            ctx,
        )
        .map_err(native_error)?;
        let point = plan.evaluate(ctx).map_err(native_error)?;
        let mean = if outcomes.len() == 1 {
            Some(point.mean(outcomes[0]).map_err(native_error)?)
        } else {
            None
        };
        Ok((
            proof,
            expr_arena_to_wire(&arena)?,
            root.raw(),
            MzTransportPointWire::from_distribution(&point),
            mean,
        ))
    });
    let (proof, program, root, point, mean) = evaluated?;
    Ok(ArrivalPoint {
        proposal_identity: bundle.identity,
        candidate_id: r.candidate_id.clone(),
        snapshot,
        sample_size: total,
        proof,
        program,
        root,
        point,
        mean,
        inference: "empirical_point_only".into(),
        calibration: crate::support::capability_calibration("design_based.proposal_arrival").into(),
        work: counts.into(),
    })
}
impl ArrivalArtifact {
    /// Produce a sealed original-engine arrived-study result.
    /// # Errors
    /// The original execution or bounded serialization refuses.
    pub fn produce(request: ArrivalRequest, ctx: &ExecutionContext) -> Result<Self, IoError> {
        Self::produce_with_limits(request, ctx, ArrivalLimits::default())
    }
    /// [`Self::produce`] under caller-declared byte limits.
    /// # Errors
    /// As [`Self::produce`].
    pub fn produce_with_limits(
        request: ArrivalRequest,
        ctx: &ExecutionContext,
        limits: ArrivalLimits,
    ) -> Result<Self, IoError> {
        let (scoped, publication) = arrival_publication(
            ctx,
            "antecedent.analysis.proposal_arrival.ArrivalArtifact.produce_with_limits",
            &request,
            limits,
        )?;
        let result = evaluate_arrival(&request, &scoped, limits)?;
        let mut artifact = Self { version: 1, request, result, identity: String::new() };
        artifact.identity = artifact.digest()?;
        publication.finish(Ok(artifact))
    }
    fn digest(&self) -> Result<String, IoError> {
        let bytes = to_cbor(&(self.version, &self.request, &self.result))?;
        Ok(antecedent_core::blake3_hex(&bytes))
    }
    /// Export bounded replay input and complete scientific output.
    /// # Errors
    /// Oversized/invalid artifacts refuse.
    pub fn to_bytes(&self) -> Result<Vec<u8>, IoError> {
        self.to_bytes_with_limits(ArrivalLimits::default())
    }
    /// [`Self::to_bytes`] under caller-declared byte limits.
    /// # Errors
    /// As [`Self::to_bytes`].
    pub fn to_bytes_with_limits(&self, limits: ArrivalLimits) -> Result<Vec<u8>, IoError> {
        bounds(&self.request, limits)?;
        let bytes = to_cbor(self)?;
        if !limits.admits_body(bytes.len()) {
            return Err(IoError::TooLarge);
        }
        Ok(bytes)
    }
    /// Independently consume every original artifact, proof and raw numerical provider.
    /// # Errors
    /// Changed original proposal identity, corrupted/resealed result or unsupported input refuses.
    pub fn consume(
        bytes: &[u8],
        expected_proposal: &str,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        Self::consume_with_limits(bytes, expected_proposal, ctx, ArrivalLimits::default())
    }
    /// [`Self::consume`] under caller-declared byte limits.
    /// # Errors
    /// As [`Self::consume`].
    pub fn consume_with_limits(
        bytes: &[u8],
        expected_proposal: &str,
        ctx: &ExecutionContext,
        limits: ArrivalLimits,
    ) -> Result<Self, IoError> {
        if !limits.admits_body(bytes.len()) {
            return Err(IoError::TooLarge);
        }
        // The decoded copy and its rebuilt tables are held beside the input bytes.
        let decode_bytes = u64::try_from(bytes.len()).unwrap_or(u64::MAX).saturating_mul(4);
        let _decoded = ctx.acquire_admission(0, decode_bytes).map_err(|error| {
            if ctx.cancellation.is_cancelled() {
                IoError::Refused {
                    code: reason_code!("cancelled_no_claim"),
                    message: "the arrival consumption was cancelled".into(),
                }
            } else {
                IoError::Refused {
                    code: reason_code!("execution_resource_limit"),
                    message: format!("the arrival artifact exceeds the memory limit: {error}"),
                }
            }
        })?;
        let artifact: Self = from_cbor(bytes)?;
        bounds(&artifact.request, limits)?;
        budget(&artifact.request, ctx)?;
        if artifact.version != 1 || artifact.identity != artifact.digest()? {
            return Err(refused(
                antecedent_core::reason_details::proposal_arrival::IDENTITY_MISMATCH,
            ));
        }
        if artifact.result.proposal_identity != expected_proposal {
            return Err(refused(
                antecedent_core::reason_details::proposal_arrival::EXPECTED_PROPOSAL_MISMATCH,
            ));
        }
        let replay = evaluate_arrival(&artifact.request, ctx, limits)?;
        if to_cbor(&artifact.result)? != to_cbor(&replay)? {
            return Err(refused(
                antecedent_core::reason_details::proposal_arrival::REPLAY_MISMATCH,
            ));
        }
        Ok(artifact)
    }
}

#[cfg(test)]
mod question_tests {
    use super::*;

    fn request(candidate: &str, operations: usize) -> ArrivalRequest {
        ArrivalRequest {
            repair_artifact: vec![1, 2],
            ranking_artifact: vec![3],
            candidate_id: candidate.to_owned(),
            catalog: EvidenceCatalogWire {
                environments: vec![],
                regimes: vec![],
                bindings: vec![],
                target_sampling: None,
            },
            base_laws: vec![],
            arrived_laws: vec![],
            assignment: vec![],
            operations,
            depth: 8,
            support_rows: 8,
            independent_fixed_assignment: false,
        }
    }

    #[test]
    fn the_arrival_question_binds_the_request_and_the_limits() {
        let limits = ArrivalLimits::default();
        let base = arrival_question(&request("a", 10), limits);
        assert_eq!(base, arrival_question(&request("a", 10), limits));
        assert_ne!(base, arrival_question(&request("b", 10), limits));
        assert_ne!(base, arrival_question(&request("a", 11), limits));
        let tighter = ArrivalLimits { max_bytes: Some(1 << 20), ..limits };
        assert_ne!(base, arrival_question(&request("a", 10), tighter));
    }
}
