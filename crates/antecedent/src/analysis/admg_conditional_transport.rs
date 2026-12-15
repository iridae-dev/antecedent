//! Prepared execution of an ADMG conditional transport formula.
//!
//! Preparation re-checks one decided, catalog-bound conditional derivation
//! against the selection diagram and compiles one conditional plan per request.
//! Estimation evaluates those plans and never searches again. The route is
//! point-only: exact laws carry no sampling uncertainty, so counted laws are
//! refused (`not_supported`) and no interval is computed, stored or
//! accepted. Refresh replaces laws only for the snapshots the frozen catalog
//! binds; the proof is unchanged.
use super::StudyBuilder;
use super::transport_common::{compile_plans, estimate_err, evaluate_plans};
use crate::analysis::supplied_identity::{Canonical, Declaration, Digest, Wire, unencodable};
use crate::analysis::supplied_terminal::enter_family;
use crate::planner::lowered::ProgramCell;
use antecedent_core::{CanonicalEncode, CanonicalWriter, ExecutionContext, SearchLimits};
use antecedent_estimate::AdmgConditionalExactPlan;
use antecedent_expr::{Assignment, ExactDistribution, ExactEvaluationLimits, ExactTransportData};
use antecedent_graph::SelectionDiagram;
use antecedent_identify::{
    BoundConditionalTransportFunctional, ConditionalNonTransportabilityProof,
};
use antecedent_io::IoError;
use antecedent_io::admg_conditional_transport_artifact::{
    AdmgConditionalArtifactInput, AdmgConditionalArtifactWire, AdmgConditionalConsumeLimits,
    AdmgConditionalObstructionWire, AdmgConditionalQueryWire,
    admg_conditional_identification_error,
};

/// The requests of an exact transport route, in order: each assignment's bindings sorted by
/// variable, every value by its canonical encoding.
pub(super) struct RequestsIdentity<'a>(pub(super) &'a [Assignment]);

impl Canonical for RequestsIdentity<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.word(self.0.len() as u64);
        for request in self.0 {
            out.word(request.entries().len() as u64);
            for (variable, value) in request.entries() {
                CanonicalEncode::encode(variable, out);
                CanonicalEncode::encode(value, out);
            }
        }
    }
}

/// The evaluation budget of an exact transport route.
pub(super) struct LimitsIdentity(pub(super) ExactEvaluationLimits);

impl Canonical for LimitsIdentity {
    fn encode(&self, out: &mut CanonicalWriter) {
        out.word(self.0.operations as u64).word(self.0.depth as u64);
    }
}

/// An evidence catalog by its canonical encoding.
pub(super) struct CatalogIdentity<'a>(pub(super) &'a antecedent_core::EvidenceCatalog);

impl Canonical for CatalogIdentity<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        CanonicalEncode::encode(self.0, out);
    }
}

/// A formula arena by its wire; one that does not encode refuses the compile that reads it.
pub(super) struct ArenaIdentity<'a>(pub(super) &'a antecedent_expr::CausalExprArena);

impl Canonical for ArenaIdentity<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        match antecedent_io_core::expr_wire::expr_arena_to_wire(self.0) {
            Ok(wire) => Wire(&wire).encode(out),
            Err(_) => unencodable(out, "expression arena"),
        }
    }
}

/// Exact transport data: the content identity of every law in order, and the support bound.
pub(super) fn data_identity(data: &ExactTransportData) -> [u8; 32] {
    struct Data<'a>(&'a ExactTransportData);
    impl crate::analysis::supplied_identity::Canonical for Data<'_> {
        fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
            crate::analysis::supplied_identity::encode_exact_transport_data(out, self.0);
        }
    }
    let mut declaration = Declaration::new("antecedent.transport.exact_data.v2");
    declaration.field("data", &Data(data));
    declaration.finish()
}

/// A catalog-bound conditional functional: its checked derivation record, its query, its bound
/// joint's arena and root, and its catalog.
fn functional_identity(functional: &BoundConditionalTransportFunctional) -> [u8; 32] {
    let derivation = functional.derivation();
    let mut declaration = Declaration::new("antecedent.transport.admg_conditional_functional.v1");
    declaration
        .field("record", &Wire(&derivation.to_record()))
        .field("query", &Wire(&AdmgConditionalQueryWire::from_query(derivation.query())))
        .field("arena", &ArenaIdentity(functional.joint().arena()))
        .field("root", &u64::from(functional.joint().root().raw()))
        .field("catalog", &CatalogIdentity(functional.catalog()));
    declaration.finish()
}

/// The question of one execution: the functional, the data, the requests in order and the
/// evaluation budget.
fn conditional_question(
    functional: [u8; 32],
    data: [u8; 32],
    requests: &[Assignment],
    limits: ExactEvaluationLimits,
) -> [u8; 32] {
    let mut declaration = Declaration::new("antecedent.transport.admg_conditional.v2");
    declaration
        .field("functional", &Digest(functional))
        .field("data", &Digest(data))
        .field("requests", &RequestsIdentity(requests))
        .field("limits", &LimitsIdentity(limits));
    declaration.finish()
}

/// A prepared conditional formula: frozen proof, bound catalog, laws and plans.
#[derive(Clone, Debug)]
pub struct PreparedAdmgConditionalTransport {
    diagram: SelectionDiagram,
    functional: BoundConditionalTransportFunctional,
    search: SearchLimits,
    data: ExactTransportData,
    requests: Vec<Assignment>,
    limits: ExactEvaluationLimits,
    plans: Vec<AdmgConditionalExactPlan>,
}

/// One execution: the conditional point of every request.
#[derive(Clone, Debug)]
pub struct AdmgConditionalResult {
    distributions: Vec<ExactDistribution>,
}

impl AdmgConditionalResult {
    /// The conditional point distribution of every request, in request order.
    #[must_use]
    pub fn distributions(&self) -> &[ExactDistribution] {
        &self.distributions
    }

    /// Export this result with its checked proof, catalog, laws and requests, for
    /// an artifact consumer that re-derives everything; `variable_names` (or
    /// empty) is bound into the verified identity.
    ///
    /// # Errors
    /// The premises do not encode or exceed the route's bounds.
    pub fn export_named(
        &self,
        prepared: &PreparedAdmgConditionalTransport,
        variable_names: &[String],
    ) -> Result<Vec<u8>, IoError> {
        AdmgConditionalArtifactWire::checked(&AdmgConditionalArtifactInput {
            diagram: &prepared.diagram,
            functional: &prepared.functional,
            search: prepared.search,
            data: &prepared.data,
            requests: &prepared.requests,
            limits: prepared.limits,
            variable_names,
            results: &self.distributions,
        })?
        .export()
    }
}

/// Consume an ADMG conditional transport artifact: re-check the proof with the
/// independent checkers and replay the decision under the producer's stored
/// limits, re-bind the joint and recompute every point bit for bit, without
/// fetching data. The replay re-runs the producer's own search and evaluator, so
/// it is independent of the artifact, not of the implementation.
///
/// # Errors
/// Any reconstruction or replay failure.
pub fn consume_admg_conditional_transport_artifact(
    bytes: &[u8],
    limits: AdmgConditionalConsumeLimits,
    ctx: &ExecutionContext,
) -> Result<AdmgConditionalResult, IoError> {
    let consumed = AdmgConditionalArtifactWire::consume_with_limits(bytes, limits, ctx)?;
    Ok(AdmgConditionalResult { distributions: consumed.distributions })
}

/// Export a proven obstruction (the proof record with its two-model witness)
/// decided on `diagram`; the proof is re-checked before it is written and
/// `variable_names` (or empty) is bound into the verified identity.
///
/// # Errors
/// The proof does not re-check on `diagram`, or the premises do not encode.
pub fn export_admg_conditional_obstruction(
    diagram: &SelectionDiagram,
    proof: &ConditionalNonTransportabilityProof,
    variable_names: &[String],
    ctx: &ExecutionContext,
) -> Result<Vec<u8>, IoError> {
    AdmgConditionalObstructionWire::checked(diagram, proof, variable_names, ctx)?.export()
}

/// Verify an exported proven obstruction: re-verify the two-model witness by
/// exact enumeration and re-check the moves and the s-hedge. Nothing stored is
/// trusted; no data is fetched.
///
/// # Errors
/// Any decoding, bound, digest or verification failure, as a typed refusal.
pub fn consume_admg_conditional_obstruction_artifact(
    bytes: &[u8],
    ctx: &ExecutionContext,
) -> Result<ConditionalNonTransportabilityProof, IoError> {
    Ok(AdmgConditionalObstructionWire::consume(bytes, ctx)?.proof)
}

impl StudyBuilder {
    /// Prepare exact-law evaluation of a decided conditional functional for
    /// `requests` (each binding exactly the treatments and conditioned
    /// variables). The derivation is re-checked against `diagram` under `search`,
    /// the limits it was decided under, so a functional decided on another graph
    /// refuses.
    ///
    /// # Errors
    /// No request, a derivation that does not check on `diagram`, counted laws,
    /// or laws, requests or resources that do not compile.
    pub fn admg_conditional_transport(
        diagram: SelectionDiagram,
        functional: BoundConditionalTransportFunctional,
        search: SearchLimits,
        data: ExactTransportData,
        requests: Vec<Assignment>,
        limits: ExactEvaluationLimits,
        ctx: &ExecutionContext,
    ) -> Result<PreparedAdmgConditionalTransport, IoError> {
        if requests.is_empty() {
            return Err(IoError::Refused {
                code: antecedent_core::reason_code!("invalid_argument"),
                message: "admg_transport.invalid_request: prepare at least one request".into(),
            });
        }
        functional
            .derivation()
            .recheck(&diagram, search, ctx)
            .map_err(admg_conditional_identification_error)?;
        let plans = compile(&functional, &data, &requests, limits, ctx)?;
        Ok(PreparedAdmgConditionalTransport {
            diagram,
            functional,
            search,
            data,
            requests,
            limits,
            plans,
        })
    }
}

/// One plan per request. Counted laws are refused here by the estimate-level
/// preparation (`not_supported`, `admg_transport.counted_laws_unsupported`) before
/// anything compiles: this route has no sampling theory.
fn compile(
    functional: &BoundConditionalTransportFunctional,
    data: &ExactTransportData,
    requests: &[Assignment],
    limits: ExactEvaluationLimits,
    ctx: &ExecutionContext,
) -> Result<Vec<AdmgConditionalExactPlan>, IoError> {
    compile_plans(requests, |request| {
        antecedent_estimate::prepare_exact_admg_conditional_transport(
            functional,
            data.clone(),
            request,
            limits,
            ctx,
        )
        .map_err(estimate_err)
    })
}

impl PreparedAdmgConditionalTransport {
    /// Evaluate every retained plan. Exact laws are point-only.
    ///
    /// # Errors
    /// Cancellation, an evaluation refusal, or a zero-mass conditioning event
    /// (`transport_support_failure`).
    pub fn estimate(&self, ctx: &ExecutionContext) -> Result<AdmgConditionalResult, IoError> {
        let (scoped, publication) = enter_family(
            ctx,
            ProgramCell::AdmgConditionalTransport,
            "PreparedAdmgConditionalTransport::estimate",
            conditional_question(
                functional_identity(&self.functional),
                data_identity(&self.data),
                &self.requests,
                self.limits,
            ),
        )
        .map_err(antecedent_estimate::EstimationError::from)?;
        let distributions =
            evaluate_plans("admg conditional transport estimate", &self.plans, &scoped, |plan| {
                plan.evaluate(&scoped).map_err(estimate_err)
            })?;
        publication.finish(Ok(AdmgConditionalResult { distributions }))
    }

    /// Replace the laws for the snapshots the frozen catalog binds and recompile.
    /// The proof, bindings and requests are unchanged.
    ///
    /// # Errors
    /// Counted laws, a law that does not match the frozen catalog, or cancellation.
    pub fn refresh(
        &self,
        data: ExactTransportData,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        antecedent_estimate::refuse_cancelled(ctx, "admg conditional transport refresh")
            .map_err(estimate_err)?;
        let plans = compile(&self.functional, &data, &self.requests, self.limits, ctx)?;
        Ok(Self { data, plans, ..self.clone() })
    }

    /// Recompile physical evaluation under the current caller while retaining the checked proof.
    /// # Errors
    /// Cancellation, resource or conditional-plan compilation failure.
    pub fn requote_execution(&self, ctx: &ExecutionContext) -> Result<Self, IoError> {
        self.refresh(self.data.clone(), ctx)
    }

    /// The frozen, catalog-bound functional.
    #[must_use]
    pub const fn functional(&self) -> &BoundConditionalTransportFunctional {
        &self.functional
    }

    /// Retained requests.
    #[must_use]
    pub fn requests(&self) -> &[Assignment] {
        &self.requests
    }

    /// The compiled conditional plan of every request, in request order.
    #[must_use]
    pub fn plans(&self) -> &[AdmgConditionalExactPlan] {
        &self.plans
    }
}

#[cfg(test)]
mod question_tests {
    use super::*;
    use antecedent_core::{Value, VariableId};

    fn request(value: f64) -> Assignment {
        Assignment::from_pairs([(VariableId::from_raw(0), Value::Float64(value))])
    }

    #[test]
    fn the_conditional_question_reads_every_input() {
        let limits = ExactEvaluationLimits { operations: 1_000, depth: 8 };
        let base = conditional_question([1; 32], [2; 32], &[request(1.0)], limits);
        assert_eq!(base, conditional_question([1; 32], [2; 32], &[request(1.0)], limits));
        assert_ne!(base, conditional_question([9; 32], [2; 32], &[request(1.0)], limits));
        assert_ne!(base, conditional_question([1; 32], [9; 32], &[request(1.0)], limits));
        assert_ne!(base, conditional_question([1; 32], [2; 32], &[request(1.5)], limits));
        assert_ne!(
            base,
            conditional_question([1; 32], [2; 32], &[request(1.0), request(1.0)], limits)
        );
        assert_ne!(
            base,
            conditional_question(
                [1; 32],
                [2; 32],
                &[request(1.0)],
                ExactEvaluationLimits { operations: 1_001, depth: 8 }
            )
        );
    }

    #[test]
    fn fa7_requests_keep_order_and_assignment_pairings() {
        use std::collections::BTreeMap;
        let a = vec![(0_u32, 1_i64), (1, 2)];
        let b = vec![(2, 3)];
        let cases = [
            vec![],
            vec![a.clone(), b.clone()],
            vec![b.clone(), a.clone()],
            vec![vec![(1, 2), (0, 1), (0, 1)], b.clone()],
            vec![vec![(0, 2), (1, 1)], b.clone()],
            vec![vec![(0, 1), (1, 2), (0, 9)], b.clone()],
            vec![a.clone(), a.clone()],
        ];
        let key = |requests: &[Vec<(u32, i64)>]| {
            requests
                .iter()
                .map(|row| row.iter().copied().collect::<BTreeMap<_, _>>())
                .collect::<Vec<_>>()
        };
        let digest = |requests: &[Vec<(u32, i64)>]| {
            let assignments = requests
                .iter()
                .map(|row| {
                    Assignment::from_pairs(
                        row.iter().map(|&(v, x)| (VariableId::from_raw(v), Value::Int64(x))),
                    )
                })
                .collect::<Vec<_>>();
            let mut writer = CanonicalWriter::new("fa7.admg.requests");
            RequestsIdentity(&assignments).encode(&mut writer);
            let direct = writer.finish();
            let question = conditional_question(
                [1; 32],
                [2; 32],
                &assignments,
                ExactEvaluationLimits { operations: 1000, depth: 8 },
            );
            (direct, question)
        };
        for left in &cases {
            for right in &cases {
                let equal = key(left) == key(right);
                let (a, aq) = digest(left);
                let (b, bq) = digest(right);
                assert_eq!(equal, a == b);
                assert_eq!(equal, aq == bq);
            }
        }
    }
}
