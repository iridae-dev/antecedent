//! Prepared exact execution of one finite two-step temporal transport sequence.
//!
//! Preparation decides the whole sequence once, as one longitudinal intervention
//! on the explicit two-slice unrolled selection diagram, under one shared search
//! budget, and compiles it against supplied exact laws; estimation evaluates the
//! retained plan and never re-identifies. The claim is exact and point-only:
//! temporal sampling intervals, initial-state uncertainty and new-period refresh
//! are not part of this route, so an interval request refuses. A same-window evidence refresh
//! re-estimates under the same proof; a changed horizon, sequence or window is a
//! new preparation. The public horizon route reads a history-indexed law on the
//! scientific target. Unit histories and source experiments do not supply it.

use std::collections::BTreeMap;

use super::StudyBuilder;
use super::transport_common::{EvidenceSearch, estimate_err};
use crate::analysis::supplied_identity::{Canonical, Declaration, SetOf, Wire};
use crate::analysis::supplied_terminal::enter_family;
use crate::planner::lowered::ProgramCell;
use antecedent_core::scientific_target::{HistoryIndexedTargetLaw, ScientificTarget};
use antecedent_core::{EvidenceCatalog, ExecutionContext, Value, VariableId, reason_code};
use antecedent_estimate::temporal_transport::{
    PreparedTemporalSequence, TemporalSequenceReport, prepare_temporal_sequence,
};
use antecedent_expr::{ExactDiscreteLaw, ExactEvaluationLimits, ExactTransportData, LawOrigin};
use antecedent_identify::sid::temporal_sequence::{
    TemporalRefusal, TemporalSequenceSpec, decide_temporal_transport_sequence,
};
use antecedent_io::IoError;
use antecedent_io::temporal_transport_artifact::{
    TemporalSequenceArtifactWire, TemporalTransportConsumeLimits, temporal_decision_error,
    temporal_refusal,
};

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "temporal-transport";

const TARGET_LAW_MISSING: &str =
    antecedent_core::reason_details::temporal_transport::TARGET_LAW_MISSING;
const TARGET_LAW_MISMATCH: &str =
    antecedent_core::reason_details::temporal_transport::TARGET_LAW_MISMATCH;

/// A decided, compiled two-step sequence.
#[derive(Clone, Debug)]
pub struct PreparedTemporalTransport {
    inner: PreparedTemporalSequence,
    catalog: EvidenceCatalog,
}

/// The intervention sequence and the source and target populations it is transported between.
#[derive(Clone, Copy)]
pub struct SequenceEndpoints<'a> {
    /// Interventions applied at each step.
    pub sequence: &'a [Value],
    /// Source population.
    pub source: &'a str,
    /// Target population.
    pub target: &'a str,
}

impl StudyBuilder {
    /// Decide the whole two-step sequence once as one longitudinal intervention
    /// and compile it against supplied exact laws.
    ///
    /// `budget` is the one shared search budget: the identification search, its
    /// verification replays and the growth of the history lattice all charge it,
    /// against the context's hard memory limit and cancellation. A stop is a
    /// receipt (`temporal_transport.history_budget`), never a non-identification
    /// verdict.
    ///
    /// # Errors
    /// A refused specification, sequence or bound; a decision that identified
    /// nothing (with its own reason); a law outside the window or the declared
    /// domains; a reached history outside certified support
    /// (`temporal_transport.history_outside_support`); or provider failures.
    pub fn temporal_transport_sequence(
        spec: &TemporalSequenceSpec,
        endpoints: SequenceEndpoints<'_>,
        search: EvidenceSearch,
        data: ExactTransportData,
        limits: ExactEvaluationLimits,
        ctx: &ExecutionContext,
    ) -> Result<PreparedTemporalTransport, IoError> {
        let SequenceEndpoints { sequence, source, target } = endpoints;
        let EvidenceSearch { catalog, budget } = search;
        let decision = decide_temporal_transport_sequence(
            spec, sequence, source, target, &catalog, budget, ctx,
        )
        .map_err(temporal_decision_error)?;
        let inner = prepare_temporal_sequence(decision, data, limits, ctx).map_err(estimate_err)?;
        Ok(PreparedTemporalTransport { inner, catalog })
    }

    /// Decide the supported two-step horizon against a scientific target that
    /// carries the observational law over history-indexed experiments.
    ///
    /// The law is read from `target` and checked against the observational
    /// marginal of `data` on the law's coordinates. A missing law, a law that
    /// is only a unit-history frequency, and a horizon other than two refuse.
    /// Compilation of the sequence is the existing transport preparation.
    ///
    /// # Errors
    /// The horizon is not two, the target has no shared horizon of two, the
    /// target has no history-indexed law, the data has no supplied observational
    /// law of the target population on those coordinates, that law disagrees
    /// with the target, or [`Self::temporal_transport_sequence`] refuses.
    #[allow(
        clippy::too_many_arguments,
        reason = "the horizon route adds the scientific target to the sequence arguments"
    )]
    pub fn temporal_transport_sequence_for_target(
        spec: &TemporalSequenceSpec,
        endpoints: SequenceEndpoints<'_>,
        search: EvidenceSearch,
        data: ExactTransportData,
        target: &ScientificTarget,
        limits: ExactEvaluationLimits,
        ctx: &ExecutionContext,
    ) -> Result<PreparedTemporalTransport, IoError> {
        if spec.horizon() != 2 {
            return Err(temporal_refusal(TemporalRefusal::horizon(format!(
                "horizon {} is outside the supported horizon of 2",
                spec.horizon()
            ))));
        }
        match target.shared_temporal_horizon() {
            Some(2) => {}
            Some(horizon) => {
                return Err(temporal_refusal(TemporalRefusal::horizon(format!(
                    "horizon {horizon} is outside the supported horizon of 2"
                ))));
            }
            None => {
                return Err(temporal_refusal(TemporalRefusal::horizon(
                    "the scientific target has no shared two-step horizon".to_owned(),
                )));
            }
        }
        let declared = target.history_indexed_law().ok_or_else(missing_target_law)?;
        let derived =
            Self::history_indexed_target_law(&data, endpoints.target, declared.coordinates())?;
        if derived != *declared {
            return Err(law_refusal(
                TARGET_LAW_MISMATCH,
                "the history-indexed law is not the observational marginal of the target laws",
            ));
        }
        Self::temporal_transport_sequence(spec, endpoints, search, data, limits, ctx)
    }

    /// Marginal of the target population's supplied observational law onto `coordinates`.
    ///
    /// An empirical joint, including one fit from unit histories, is not this law.
    ///
    /// # Errors
    /// No single supplied observational law of `population` covers the coordinates,
    /// or that marginal is not a finite probability law.
    #[must_use = "a missing observational law is a refusal, not an empty law"]
    pub fn history_indexed_target_law(
        data: &ExactTransportData,
        population: &str,
        coordinates: &[VariableId],
    ) -> Result<HistoryIndexedTargetLaw, IoError> {
        let law = observational_law(data, population, coordinates)?;
        marginal_history_law(law, coordinates)
    }
}

/// Every premise of one prepared sequence, as plain values: the unrolled graph and selections,
/// the slots, the coordinates, the question, the action sequence, the budgets, the evidence
/// catalog, the supplied laws and the evaluated request.
struct SequenceIdentity {
    graph: antecedent_graph::admg::Admg,
    selections: Vec<VariableId>,
    baseline: Vec<VariableId>,
    covariates: Vec<Vec<VariableId>>,
    actions: Vec<VariableId>,
    outcome: VariableId,
    coordinates: Vec<antecedent_io::transport_scenario_artifact::ScenarioCoordinateWire>,
    source: String,
    target: String,
    sequence: Vec<antecedent_io::query_wire::ValueWire>,
    search_operations: usize,
    search_depth: usize,
    search_memory_bytes: Option<u64>,
    catalog: [u8; 32],
    provider: &'static str,
    laws: Result<Vec<antecedent_io::exact_law_wire::ExactLawWire>, ()>,
    max_support_rows: usize,
    request: Vec<(u32, antecedent_io::query_wire::ValueWire)>,
    operation_limit: usize,
    depth_limit: usize,
}

impl SequenceIdentity {
    fn of(prepared: &PreparedTemporalSequence, catalog: &EvidenceCatalog) -> Self {
        use antecedent_io::query_wire::ValueWire;
        use antecedent_io::transport_scenario_artifact::ScenarioCoordinateWire;
        let decision = prepared.decision();
        let slots = decision.spec.slots();
        let coordinates = antecedent_core::canonical_order::multiset(
            decision.spec.schema().iter().map(ScenarioCoordinateWire::from_coordinate).collect(),
        );
        let mut writer = antecedent_core::CanonicalWriter::new(
            "antecedent.transport.two_step_temporal.catalog.v1",
        );
        antecedent_core::CanonicalEncode::encode(catalog, &mut writer);
        Self {
            graph: decision.spec.diagram().causal_graph().clone(),
            selections: decision.spec.diagram().selection_targets().to_vec(),
            baseline: slots.baseline.clone(),
            covariates: slots.covariates.clone(),
            actions: slots.actions.clone(),
            outcome: slots.outcome,
            coordinates,
            source: decision.query.source.to_string(),
            target: decision.query.target.to_string(),
            sequence: decision.sequence.iter().map(ValueWire::from_value).collect(),
            search_operations: decision.limits.budget.operations,
            search_depth: decision.limits.budget.depth,
            search_memory_bytes: decision.limits.memory_limit_bytes,
            catalog: writer.finish(),
            provider: prepared.provider(),
            laws: super::transport_common::law_wires(prepared.data()).map_err(|_| ()),
            max_support_rows: prepared.data().max_support_rows(),
            request: super::transport_common::assignments(prepared.request()),
            operation_limit: prepared.limits().operations,
            depth_limit: prepared.limits().depth,
        }
    }
}

impl Canonical for SequenceIdentity {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        self.graph.encode(out);
        SetOf(&self.selections).encode(out);
        SetOf(&self.baseline).encode(out);
        out.ordered_items(&self.covariates, |out, group| SetOf(group).encode(out));
        self.actions.encode(out);
        self.outcome.encode(out);
        Wire(&self.coordinates).encode(out);
        self.source.encode(out);
        self.target.encode(out);
        Wire(&self.sequence).encode(out);
        self.search_operations.encode(out);
        self.search_depth.encode(out);
        self.search_memory_bytes.encode(out);
        out.bytes(&self.catalog);
        out.text(self.provider);
        match &self.laws {
            Ok(laws) => Wire(laws).encode(out),
            Err(()) => crate::analysis::supplied_identity::unencodable(out, "supplied laws"),
        }
        self.max_support_rows.encode(out);
        Wire(&self.request).encode(out);
        self.operation_limit.encode(out);
        self.depth_limit.encode(out);
    }
}

/// The identity of one two-step temporal estimate.
fn two_step_question(identity: &SequenceIdentity) -> [u8; 32] {
    let mut d = Declaration::new("antecedent.transport.two_step_temporal.v2");
    d.field("sequence", identity);
    d.finish()
}

impl PreparedTemporalTransport {
    /// Evaluate the whole sequence's history-aware functional.
    ///
    /// # Errors
    /// A numerical failure, a history outside support the evaluator surfaces, or
    /// cancellation.
    pub fn estimate(&self, ctx: &ExecutionContext) -> Result<TemporalSequenceReport, IoError> {
        let (scoped, publication) = enter_family(
            ctx,
            ProgramCell::TwoStepTemporalEstimate,
            "PreparedTemporalTransport::estimate",
            two_step_question(&SequenceIdentity::of(&self.inner, &self.catalog)),
        )
        .map_err(antecedent_estimate::EstimationError::from)?;
        publication.finish(self.inner.evaluate(&scoped).map_err(estimate_err))
    }

    /// Re-estimate against new laws of the same measurement window; the proof is
    /// kept. Laws over another window or horizon refuse with
    /// `temporal_transport.horizon`: they need a new preparation.
    ///
    /// # Errors
    /// A changed window, or laws outside the domains or support.
    pub fn refresh(
        &self,
        data: ExactTransportData,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        let inner = self.inner.refresh(data, ctx).map_err(estimate_err)?;
        Ok(Self { inner, catalog: self.catalog.clone() })
    }

    /// An interval is not supported: temporal sampling and initial-state
    /// uncertainty are not part of this route. This always refuses with
    /// `estimator_inference_mismatch`.
    ///
    /// # Errors
    /// Always.
    pub fn interval(&self) -> Result<(), IoError> {
        Err(temporal_refusal(TemporalRefusal::interval_requested()))
    }

    /// The frozen decision, compiled plan and support.
    #[must_use]
    pub const fn prepared(&self) -> &PreparedTemporalSequence {
        &self.inner
    }

    /// Export a report with every premise needed for independent replay.
    ///
    /// # Errors
    /// The premises do not encode.
    pub fn export(&self, report: &TemporalSequenceReport) -> Result<Vec<u8>, IoError> {
        TemporalSequenceArtifactWire::checked(&self.inner, &self.catalog, report)?
            .export()
            .and_then(|bytes| crate::analysis::family_container::wrap(FAMILY_KIND, &bytes))
    }
}

/// Independently replay a temporal sequence artifact and return the recomputed report.
///
/// # Errors
/// Any limit, digest, reconstruction, decision or report mismatch.
pub fn consume_temporal_transport_artifact(
    bytes: &[u8],
    limits: TemporalTransportConsumeLimits,
    ctx: &ExecutionContext,
) -> Result<TemporalSequenceReport, IoError> {
    let bytes = &crate::analysis::family_container::unwrap(bytes, FAMILY_KIND)?;
    Ok(TemporalSequenceArtifactWire::consume_with_limits(bytes, limits, ctx)?.1)
}

fn missing_target_law() -> IoError {
    law_refusal(
        TARGET_LAW_MISSING,
        "unit histories do not supply the target law over history-indexed experiments",
    )
}

fn law_refusal(detail: &'static str, message: &str) -> IoError {
    temporal_refusal(TemporalRefusal::new(
        reason_code!("transport_missing_evidence"),
        detail,
        message.to_owned(),
    ))
}

fn observational_law<'a>(
    data: &'a ExactTransportData,
    population: &str,
    coordinates: &[VariableId],
) -> Result<&'a ExactDiscreteLaw, IoError> {
    let mut found = None;
    for law in data.laws() {
        if law.population() != population
            || !law.interventions().is_empty()
            || law.origin() != LawOrigin::SuppliedExact
        {
            continue;
        }
        let covers = coordinates
            .iter()
            .all(|coordinate| law.axes().iter().any(|axis| axis.variable == *coordinate));
        if !covers {
            continue;
        }
        if found.is_some() {
            return Err(law_refusal(
                TARGET_LAW_MISMATCH,
                "more than one supplied observational law covers the history-indexed experiments",
            ));
        }
        found = Some(law);
    }
    found.ok_or_else(missing_target_law)
}

fn marginal_history_law(
    law: &ExactDiscreteLaw,
    coordinates: &[VariableId],
) -> Result<HistoryIndexedTargetLaw, IoError> {
    let axes = law.axes();
    let mut strides = vec![1_usize; axes.len()];
    let mut next = 1_usize;
    for index in (0..axes.len()).rev() {
        strides[index] = next;
        next = next.checked_mul(axes[index].values.len()).ok_or_else(|| {
            law_refusal(TARGET_LAW_MISMATCH, "the observational law is too wide to marginalize")
        })?;
    }
    let mut axis_of = Vec::with_capacity(coordinates.len());
    for coordinate in coordinates {
        let position =
            axes.iter().position(|axis| axis.variable == *coordinate).ok_or_else(|| {
                law_refusal(
                    TARGET_LAW_MISSING,
                    "unit histories do not supply the target law over history-indexed experiments",
                )
            })?;
        axis_of.push(position);
    }
    let mut merged: BTreeMap<Vec<u32>, f64> = BTreeMap::new();
    for (cell, mass) in law.probabilities().iter().copied().enumerate() {
        let mut remainder = cell;
        let mut levels = Vec::with_capacity(axes.len());
        for stride in &strides {
            if *stride == 0 {
                return Err(law_refusal(
                    TARGET_LAW_MISMATCH,
                    "the observational law is too wide to marginalize",
                ));
            }
            levels.push(remainder / *stride);
            remainder %= *stride;
        }
        let mut projected = Vec::with_capacity(axis_of.len());
        for axis in &axis_of {
            let level = u32::try_from(levels[*axis]).map_err(|_| {
                law_refusal(
                    TARGET_LAW_MISMATCH,
                    "a history level index does not fit in a coordinate word",
                )
            })?;
            projected.push(level);
        }
        let entry = merged.entry(projected).or_insert(0.0);
        *entry += mass;
    }
    HistoryIndexedTargetLaw::new(law.snapshot_identity(), coordinates.iter().copied(), merged)
        .map_err(|error| law_refusal(TARGET_LAW_MISMATCH, &error.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    use antecedent_io::query_wire::ValueWire;
    use antecedent_io::transport_scenario_artifact::ScenarioCoordinateWire;

    fn identity(action: i64, operations: usize) -> SequenceIdentity {
        let v = VariableId::from_raw;
        SequenceIdentity {
            graph: antecedent_graph::admg::Admg::with_variables(3),
            selections: vec![v(2)],
            baseline: vec![v(0)],
            covariates: vec![vec![], vec![v(1)]],
            actions: vec![v(0), v(1)],
            outcome: v(2),
            coordinates: vec![ScenarioCoordinateWire {
                variable: 0,
                name: "a".into(),
                domain: "binary".into(),
                cardinality: None,
                unit: None,
            }],
            source: "source".into(),
            target: "target".into(),
            sequence: vec![ValueWire::from_value(&Value::Int64(action))],
            search_operations: operations,
            search_depth: 4,
            search_memory_bytes: None,
            catalog: [1; 32],
            provider: "supplied_exact",
            laws: Ok(vec![]),
            max_support_rows: 100,
            request: vec![],
            operation_limit: 1000,
            depth_limit: 8,
        }
    }

    #[test]
    fn fa7_two_step_roles() {
        let cases: Vec<_> = (0_u8..16).collect();
        crate::identity_laws::injective(
            &cases,
            |x| *x,
            |&mask| {
                let mut s = identity(0, 500);
                s.sequence.push(ValueWire::from_value(&Value::Int64(1)));
                if mask & 1 != 0 {
                    s.actions.reverse();
                }
                if mask & 2 != 0 {
                    s.sequence.reverse();
                }
                if mask & 4 != 0 {
                    s.covariates.reverse();
                }
                if mask & 8 != 0 {
                    std::mem::swap(&mut s.source, &mut s.target);
                }
                Some(two_step_question(&s))
            },
        );
    }

    #[test]
    fn the_two_step_question_is_deterministic_and_binds_the_premises() {
        let base = two_step_question(&identity(1, 500));
        assert_eq!(base, two_step_question(&identity(1, 500)));
        assert_ne!(base, two_step_question(&identity(0, 500)));
        assert_ne!(base, two_step_question(&identity(1, 501)));
        let mut changed = identity(1, 500);
        changed.catalog = [2; 32];
        assert_ne!(base, two_step_question(&changed));
        let mut changed = identity(1, 500);
        changed.target = "other".into();
        assert_ne!(base, two_step_question(&changed));
        let mut changed = identity(1, 500);
        changed.max_support_rows = 101;
        assert_ne!(base, two_step_question(&changed));
    }
}
