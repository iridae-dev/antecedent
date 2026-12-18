//! Prepared finite graph/selection scenario sets for one transport question.
//!
//! Preparation decides every scenario once and compiles each identified one;
//! estimation evaluates the retained plans and never re-identifies. The report
//! keeps every scenario whatever its status, a structural envelope over the
//! identified ones, and, only for declared weights, a report that never
//! renormalizes. No inferential statement across scenarios is supported.
//!
//! The question is the classical `P*(y | do(x))` or, through
//! [`StudyBuilder::conditional_transport_scenarios`], the conditional
//! `P*(y | do(x), w)` of the bounded ADMG conditional row, decided per
//! scenario on the same shared budget and reported in the same envelope.
use super::StudyBuilder;
use super::transport_common::{EvidenceSearch, assignments, estimate_err, law_wires};
use crate::analysis::supplied_identity::{Canonical, Declaration, Wire, unencodable};
use crate::analysis::supplied_terminal::enter_family;
use crate::planner::lowered::ProgramCell;
use antecedent_core::{EvidenceCatalog, ExecutionContext, SearchLimits, canonical_order};
use antecedent_estimate::StatisticalTransportInput;
use antecedent_estimate::transport_scenarios::{
    PreparedScenarioSet, ScenarioSetReport, prepare_empirical_transport_scenarios,
    prepare_transport_scenarios,
};
use antecedent_expr::{Assignment, ExactEvaluationLimits, ExactTransportData};
use antecedent_identify::{
    ClassicalTransportQuery, ConditionalTransportQuery,
    sid::scenarios::{ScenarioQuestion, TransportScenarioSet, decide_scenario_question},
};
use antecedent_io::IoError;
use antecedent_io::transport_scenario_artifact::{
    TransportScenarioArtifactWire, TransportScenarioConsumeLimits, scenario_refusal,
};

/// A decided, compiled scenario set.
#[derive(Clone, Debug)]
pub struct PreparedTransportScenarios {
    inner: PreparedScenarioSet,
    catalog: EvidenceCatalog,
}

/// Decide every scenario once. A catalog or question disagreeing with the
/// shared coordinate schema refuses before any search.
fn decide(
    set: &TransportScenarioSet,
    question: &ScenarioQuestion,
    catalog: &EvidenceCatalog,
    budget: SearchLimits,
    ctx: &ExecutionContext,
) -> Result<antecedent_identify::sid::scenarios::ScenarioSetDecision, IoError> {
    set.check_catalog(catalog).map_err(scenario_refusal)?;
    set.check_question(question).map_err(scenario_refusal)?;
    decide_scenario_question(set, question, catalog, budget, ctx).map_err(|error| {
        // The conditional route's bound and query refusals keep their
        // `admg_transport.*` reason code and detail.
        if question.is_conditional() {
            antecedent_io::admg_conditional_transport_artifact::admg_conditional_identification_error(
                error,
            )
        } else {
            error.into()
        }
    })
}

/// The finite samples and joint-cell cap an empirical scenario preparation fits its plug-in
/// frequency tables from.
pub struct EmpiricalScenarioInput {
    /// Samples (plus any supplied exact laws) the tables are fitted from.
    pub input: StatisticalTransportInput,
    /// Cap on the joint cells of one fitted table.
    pub max_joint_cells: usize,
}

impl StudyBuilder {
    /// Decide every scenario once against the shared question and catalog, and
    /// compile each identified scenario against supplied exact laws.
    ///
    /// `budget` is the one shared search budget of the set: each scenario
    /// entered is charged at depth one on top of the memory the scenarios
    /// already decided keep holding, and each scenario's search, s-hedge check
    /// and verification replay charge it too, against the context's hard memory
    /// limit and cancellation.
    ///
    /// # Errors
    /// `schema_mismatch` for a catalog, law or request outside the shared
    /// coordinate schema; invalid query, catalog or laws; or a request that
    /// fails for every scenario.
    pub fn transport_scenarios(
        set: &TransportScenarioSet,
        query: ClassicalTransportQuery,
        search: EvidenceSearch,
        data: ExactTransportData,
        request: Assignment,
        limits: ExactEvaluationLimits,
        ctx: &ExecutionContext,
    ) -> Result<PreparedTransportScenarios, IoError> {
        let EvidenceSearch { catalog, budget } = search;
        let decision = decide(set, &query.into(), &catalog, budget, ctx)?;
        let inner = prepare_transport_scenarios(decision, data, request, limits, ctx)
            .map_err(estimate_err)?;
        Ok(PreparedTransportScenarios { inner, catalog })
    }

    /// Decide every scenario once against one conditional question
    /// `P*(y | do(x), w)` by the bounded ADMG conditional route, and
    /// compile each identified scenario through that route's exact prepared
    /// path. The request binds exactly the treatments and the conditioned
    /// variables. The shared budget, envelope, masses, receipts and artifact
    /// behave as in [`Self::transport_scenarios`]; a scenario whose reduced
    /// joint has an s-hedge is `not_certified` carrying the inspection-only
    /// obstruction candidate, and `structurally_unidentified` only when the
    /// route's witness stage proves it with an exactly verified two-model
    /// witness. Exact laws only: counted laws are refused
    /// (`not_supported`).
    ///
    /// # Errors
    /// As [`Self::transport_scenarios`], plus `route_not_supported` /
    /// `admg_transport.bounds_exceeded` (more than 6 observed variables, 3
    /// treatments or 3 conditioned variables) and `invalid_argument` /
    /// `admg_transport.invalid_query` or `admg_transport.invalid_request`.
    pub fn conditional_transport_scenarios(
        set: &TransportScenarioSet,
        query: ConditionalTransportQuery,
        search: EvidenceSearch,
        data: ExactTransportData,
        request: Assignment,
        limits: ExactEvaluationLimits,
        ctx: &ExecutionContext,
    ) -> Result<PreparedTransportScenarios, IoError> {
        let EvidenceSearch { catalog, budget } = search;
        let decision = decide(set, &query.into(), &catalog, budget, ctx)?;
        let inner = prepare_transport_scenarios(decision, data, request, limits, ctx)
            .map_err(estimate_err)?;
        Ok(PreparedTransportScenarios { inner, catalog })
    }

    /// As [`Self::transport_scenarios`], with empirical plug-in frequency tables
    /// fitted once from finite samples (plus any supplied exact laws) in place
    /// of supplied laws. Per-scenario points only; no interval.
    ///
    /// # Errors
    /// As [`Self::transport_scenarios`], plus samples the plug-in cannot fit.
    pub fn transport_scenarios_empirical(
        set: &TransportScenarioSet,
        query: ClassicalTransportQuery,
        search: EvidenceSearch,
        empirical: EmpiricalScenarioInput,
        request: Assignment,
        limits: ExactEvaluationLimits,
        ctx: &ExecutionContext,
    ) -> Result<PreparedTransportScenarios, IoError> {
        let EvidenceSearch { catalog, budget } = search;
        let EmpiricalScenarioInput { input, max_joint_cells } = empirical;
        let mut input = input;
        super::statistical::canonicalize_input(&mut input)?;
        let decision = decide(set, &query.into(), &catalog, budget, ctx)?;
        let inner = prepare_empirical_transport_scenarios(
            decision,
            input,
            max_joint_cells,
            request,
            limits,
            ctx,
        )
        .map_err(estimate_err)?;
        Ok(PreparedTransportScenarios { inner, catalog })
    }

    /// The selection differences behind `report` (the result of evaluating `prepared`).
    ///
    /// # Errors
    /// A report that does not describe the prepared decision, or the support refusal.
    pub fn scenario_invariance(
        prepared: &PreparedScenarioSet,
        report: &ScenarioSetReport,
        ctx: &ExecutionContext,
    ) -> Result<antecedent_estimate::scenario_invariance_report::ScenarioSetInvarianceReport, IoError>
    {
        let (scoped, publication) = enter_family(
            ctx,
            ProgramCell::ScenarioInvarianceReport,
            "StudyBuilder::scenario_invariance",
            invariance_question(prepared, report),
        )
        .map_err(antecedent_estimate::EstimationError::from)?;
        publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
            prepared.invariance_report(report).map_err(estimate_err)
        }))
    }
}

impl PreparedTransportScenarios {
    /// Evaluate every compiled scenario and report all of them.
    ///
    /// # Errors
    /// A numerical failure or cancellation.
    pub fn estimate(&self, ctx: &ExecutionContext) -> Result<ScenarioSetReport, IoError> {
        let (scoped, publication) = enter_family(
            ctx,
            ProgramCell::ScenarioEnvelopeEstimate,
            "PreparedTransportScenarios::estimate",
            envelope_question(&self.inner, &self.catalog),
        )
        .map_err(antecedent_estimate::EstimationError::from)?;
        publication.finish(self.evaluate_retained(&scoped))
    }

    pub(super) fn evaluate_retained(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<ScenarioSetReport, IoError> {
        self.inner.evaluate_kernel(ctx).map_err(estimate_err)
    }

    /// Recompile identified scenarios against new laws; decisions are kept.
    ///
    /// # Errors
    /// Laws that do not match the catalog in a way that fails every scenario.
    pub fn refresh(
        &self,
        data: ExactTransportData,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        Ok(Self { inner: self.inner.refresh(data, ctx).map_err(estimate_err)?, ..self.clone() })
    }

    /// Refit the empirical plug-in from new samples and recompile; decisions
    /// are kept.
    ///
    /// # Errors
    /// Samples the plug-in cannot fit, or laws outside the shared schema.
    pub fn refresh_empirical(
        &self,
        input: StatisticalTransportInput,
        max_joint_cells: usize,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        let mut input = input;
        super::statistical::canonicalize_input(&mut input)?;
        let inner =
            self.inner.refresh_empirical(input, max_joint_cells, ctx).map_err(estimate_err)?;
        Ok(Self { inner, ..self.clone() })
    }

    /// Inference across scenarios that share data is not supported; this always
    /// refuses with `scenario_aggregate_not_supported`.
    ///
    /// # Errors
    /// Always.
    pub fn aggregate_interval(&self) -> Result<(), IoError> {
        Err(IoError::Refused {
            code: antecedent_core::reason_code!("scenario_aggregate_not_supported"),
            message: "scenarios.shared_data_aggregate: only per-scenario results are supported"
                .into(),
        })
    }

    /// The frozen per-scenario decisions and compiled plans.
    #[must_use]
    pub const fn prepared(&self) -> &PreparedScenarioSet {
        &self.inner
    }

    /// Export a report with every premise needed for independent replay. A
    /// report truncated by an operation, depth or memory bound exports with its
    /// recorded limits; one truncated by cancellation does not.
    ///
    /// # Errors
    /// The premises do not encode, or the report was truncated by cancellation.
    pub fn export(&self, report: &ScenarioSetReport) -> Result<Vec<u8>, IoError> {
        TransportScenarioArtifactWire::checked(&self.inner, &self.catalog, report)?
            .export()
            .and_then(|bytes| crate::analysis::family_container::wrap(FAMILY_KIND, &bytes))
    }
}

/// Independently replay a scenario artifact and return the recomputed report.
///
/// # Errors
/// Any limit, digest, reconstruction or report mismatch.
pub fn consume_transport_scenarios_artifact(
    bytes: &[u8],
    limits: TransportScenarioConsumeLimits,
    ctx: &ExecutionContext,
) -> Result<ScenarioSetReport, IoError> {
    let bytes = &crate::analysis::family_container::unwrap(bytes, FAMILY_KIND)?;
    Ok(TransportScenarioArtifactWire::consume_with_limits(bytes, limits, ctx)?.1)
}

/// A scenario's selection diagram by io-core's transport identity wire (canonical graph, sorted
/// selection targets) and its node labels in dense order.
struct DiagramIdentity<'a>(&'a antecedent_graph::SelectionDiagram);

impl Canonical for DiagramIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        match antecedent_io_core::transport_identity(Some(self.0), None) {
            Ok(wire) => Wire(&wire).encode(out),
            Err(_) => unencodable(out, "selection diagram"),
        }
        self.0.causal_graph().nodes().encode(out);
    }
}

/// A prepared scenario set: every scenario's name, weight and diagram, the shared coordinate
/// schema, the question, the budgets, the provider, the request, the laws and the samples
/// they were fitted from.
struct PreparedIdentity<'a>(&'a PreparedScenarioSet);

impl Canonical for PreparedIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        use antecedent_io::transport_scenario_artifact::{
            ScenarioCoordinateWire, ScenarioQueryWire,
        };
        let prepared = self.0;
        let decision = prepared.decision();
        // The scenarios are a set keyed by name: the set refuses a repeated name, so no two
        // scenarios tie and the listing order cannot reach the identity.
        match canonical_order::by_unique_key(
            decision.set.scenarios().iter().collect::<Vec<_>>(),
            |s| s.name.clone(),
        ) {
            Ok(scenarios) => {
                out.ordered_items(&scenarios, |out, scenario| {
                    out.text(&scenario.name);
                    scenario.weight.encode(out);
                    DiagramIdentity(&scenario.diagram).encode(out);
                });
            }
            Err(_) => unencodable(out, "scenario names"),
        }
        out.ordered_items(decision.set.schema(), |out, coordinate| {
            Wire(&ScenarioCoordinateWire::from_coordinate(coordinate)).encode(out);
        });
        let question = &decision.question;
        let base = question.base();
        Wire(&ScenarioQueryWire {
            outcomes: base.outcomes.iter().map(|v| v.raw()).collect(),
            treatments: base.treatments.iter().map(|v| v.raw()).collect(),
            source: base.source.to_string(),
            target: base.target.to_string(),
            conditioned_on: question
                .is_conditional()
                .then(|| question.conditioned_on().iter().map(|v| v.raw()).collect()),
        })
        .encode(out);
        out.word(decision.limits.budget.operations as u64)
            .word(decision.limits.budget.depth as u64)
            .opt_word(decision.limits.memory_limit_bytes);
        out.text(prepared.provider());
        Wire(&assignments(prepared.request())).encode(out);
        let limits = prepared.limits();
        out.word(limits.operations as u64).word(limits.depth as u64);
        out.word(prepared.data().max_support_rows() as u64);
        match law_wires(prepared.data()) {
            Ok(laws) => Wire(&laws).encode(out),
            Err(_) => unencodable(out, "exact transport laws"),
        }
        match prepared.empirical_input() {
            None => {
                out.presence(false);
            }
            Some(input) => {
                out.presence(true);
                out.ordered_items(&input.samples, |out, sample| {
                    match antecedent_io::transport_grid_wire::SampleSummary::from_sample(sample) {
                        Ok(summary) => Wire(&summary).encode(out),
                        Err(_) => unencodable(out, "sample summary"),
                    }
                });
            }
        }
    }
}

/// A scenario report: every scenario's status and point, the masses, the envelope, the
/// declared-weight report and the budget receipt.
struct ReportIdentity<'a>(&'a ScenarioSetReport);

impl Canonical for ReportIdentity<'_> {
    #[allow(clippy::too_many_lines, reason = "every field of the report is written in order")]
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        let report = self.0;
        // Scenario results are a set keyed by name: a repeated name is refused, so no two
        // results tie.
        let Ok(scenarios) =
            canonical_order::by_unique_key(report.scenarios.iter().collect::<Vec<_>>(), |s| {
                s.name.clone()
            })
        else {
            unencodable(out, "scenario result names");
            return;
        };
        out.ordered_items(&scenarios, |out, scenario| {
            out.text(&scenario.name);
            scenario.weight.encode(out);
            out.text(scenario.status);
            scenario.detail.encode(out);
            match &scenario.distribution {
                None => {
                    out.presence(false);
                }
                Some(distribution) => {
                    out.presence(true);
                    out.ordered_items(&distribution.outcomes, |out, outcome| {
                        out.word(u64::from(outcome.raw()));
                    });
                    let atoms: Vec<Vec<antecedent_io::query_wire::ValueWire>> = distribution
                        .atoms
                        .iter()
                        .map(|atom| {
                            atom.iter()
                                .map(antecedent_io::query_wire::ValueWire::from_value)
                                .collect()
                        })
                        .collect();
                    Wire(&atoms).encode(out);
                    out.reals(&distribution.probabilities);
                    out.ordered_items(&distribution.support, |out, record| {
                        out.word(u64::from(record.expression.raw())).text(record.status);
                        record.denominator.encode(out);
                        out.ordered_items(&record.assignment, |out, (variable, value)| {
                            out.word(u64::from(variable.raw()));
                            Wire(&antecedent_io::query_wire::ValueWire::from_value(value))
                                .encode(out);
                        });
                    });
                }
            }
        });
        out.ordered_items(&report.masses, |out, mass| {
            out.text(mass.status).word(mass.count as u64);
            mass.mass.encode(out);
        });
        report.residual_mass.encode(out);
        match &report.envelope {
            None => {
                out.presence(false);
            }
            Some(envelope) => {
                out.presence(true).texts(&envelope.scenarios);
                out.ordered_items(&envelope.means, |out, mean| {
                    out.word(u64::from(mean.outcome.raw()))
                        .real(mean.lower)
                        .real(mean.upper)
                        .text(&mean.lower_scenario)
                        .text(&mean.upper_scenario);
                });
                match &envelope.atoms {
                    None => {
                        out.presence(false);
                    }
                    Some(atoms) => {
                        out.presence(true);
                        out.ordered_items(atoms, |out, (lower, upper)| {
                            out.real(*lower).real(*upper);
                        });
                    }
                }
                out.text(envelope.interpretation);
            }
        }
        match &report.weighted {
            None => {
                out.presence(false);
            }
            Some(weighted) => {
                out.presence(true).real(weighted.identified_mass).real(weighted.unaccounted_mass);
                out.ordered_items(&weighted.identified_weighted_sums, |out, (outcome, sum)| {
                    out.word(u64::from(outcome.raw())).real(*sum);
                });
                match &weighted.ranges {
                    None => {
                        out.presence(false);
                    }
                    Some(ranges) => {
                        out.presence(true);
                        out.ordered_items(ranges, |out, (outcome, lower, upper)| {
                            out.word(u64::from(outcome.raw())).real(*lower).real(*upper);
                        });
                    }
                }
                out.text(weighted.interpretation);
            }
        }
        match &report.receipt {
            None => {
                out.presence(false);
            }
            Some(receipt) => {
                out.presence(true)
                    .text(receipt.stop.code())
                    .word(receipt.operations_limit as u64)
                    .word(receipt.depth_limit as u64)
                    .opt_word(receipt.memory_limit_bytes)
                    .opt_word(receipt.operations_consumed.map(|n| n as u64))
                    .opt_word(receipt.depth_reached.map(|n| n as u64))
                    .texts(&receipt.explored)
                    .texts(&receipt.unevaluated);
            }
        }
    }
}

/// The question of the selection differences behind a report.
fn invariance_question(prepared: &PreparedScenarioSet, report: &ScenarioSetReport) -> [u8; 32] {
    let mut d = Declaration::new("antecedent.transport.scenario_invariance.v2");
    d.field("prepared", &PreparedIdentity(prepared)).field("report", &ReportIdentity(report));
    d.finish()
}

/// The question of the evaluation of a prepared set: the set and the catalog it was decided
/// against.
fn envelope_question(prepared: &PreparedScenarioSet, catalog: &EvidenceCatalog) -> [u8; 32] {
    let mut d = Declaration::new("antecedent.transport.scenario_envelope.v2");
    d.field("prepared", &PreparedIdentity(prepared)).field(
        "catalog",
        &Wire(&antecedent_io::transport_catalog_wire::EvidenceCatalogWire::from_catalog(catalog)),
    );
    d.finish()
}

#[cfg(test)]
mod question_tests {
    use super::*;
    use antecedent_core::VariableId;
    use antecedent_estimate::transport_scenarios::{ScenarioResult, StatusMass};
    use antecedent_expr::ExactDistribution;
    use std::sync::Arc;

    fn report(probability: f64, status: &'static str, mass: f64) -> ScenarioSetReport {
        ScenarioSetReport {
            scenarios: vec![ScenarioResult {
                name: Arc::from("a"),
                weight: Some(0.5),
                status,
                detail: None,
                distribution: Some(ExactDistribution {
                    outcomes: Arc::from(vec![VariableId::from_raw(1)]),
                    atoms: Arc::from(vec![Arc::from(vec![antecedent_core::Value::Int64(0)])]),
                    probabilities: Arc::from(vec![probability]),
                    support: Arc::from(Vec::new()),
                }),
            }],
            masses: vec![StatusMass { status: "identified", count: 1, mass: Some(mass) }],
            residual_mass: None,
            envelope: None,
            weighted: None,
            receipt: None,
        }
    }

    fn digest(report: &ScenarioSetReport) -> [u8; 32] {
        let mut d = Declaration::new("antecedent.transport.scenario_invariance.v2");
        d.field("report", &ReportIdentity(report));
        d.finish()
    }

    #[test]
    fn the_report_question_binds_points_statuses_and_masses() {
        let base = digest(&report(0.25, "identified", 0.5));
        assert_eq!(base, digest(&report(0.25, "identified", 0.5)));
        assert_ne!(base, digest(&report(0.30, "identified", 0.5)));
        assert_ne!(base, digest(&report(0.25, "not_identified", 0.5)));
        assert_ne!(base, digest(&report(0.25, "identified", 0.6)));
    }
}

#[cfg(test)]
use crate as facade;

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "transport-scenarios";
#[cfg(test)]
#[path = "../../tests/common/transport_scenario_fixture.rs"]
mod scenario_fixture;

#[cfg(test)]
mod prepared_identity_tests {
    use super::scenario_fixture::{Z, prepare_scenarios, scenario};
    use super::*;
    #[test]
    fn fa7_scenario_weights_follow_named_diagrams() {
        let ctx = ExecutionContext::for_tests(1);
        let mut cases = Vec::new();
        for bits in 0..8 {
            let mut rows = vec![scenario("direct", &[]), scenario("shift", &[Z])];
            if bits & 1 != 0 {
                rows.reverse();
            }
            rows[0].weight = Some(0.25);
            rows[1].weight = Some(0.75);
            if bits & 2 != 0 {
                rows.reverse();
            }
            if bits & 4 != 0 {
                let (l, r) = rows.split_at_mut(1);
                std::mem::swap(&mut l[0].diagram, &mut r[0].diagram);
            }
            let prepared = prepare_scenarios(&ctx, rows);
            let report = prepared.estimate(&ctx).unwrap();
            let encode = |value: &dyn Canonical| {
                let mut w = antecedent_core::CanonicalWriter::new("test");
                value.encode(&mut w);
                w.finish()
            };
            cases.push((
                bits & 5,
                encode(&PreparedIdentity(prepared.prepared())),
                encode(&ReportIdentity(&report)),
            ));
        }
        for (a, x, u) in &cases {
            for (b, y, v) in &cases {
                assert_eq!(a == b, x == y);
                assert_eq!(a == b, u == v);
            }
        }
    }
}
