//! Prepared execution of a mixed-source proof-search formula.
//!
//! Preparation freezes one checked, catalog-bound derivation and compiles one
//! evaluation plan per request. Estimation evaluates those plans and never
//! searches again. The route is point-only: exact laws carry no sampling
//! uncertainty, so no interval is computed, stored or accepted. Refresh replaces
//! laws only for the snapshots the frozen catalog binds, so the proof is unchanged;
//! evidence under another snapshot, regime or catalog needs a new decision.
use super::StudyBuilder;
use super::transport_common::{
    assignments, compile_plans, err, estimate_err, eval_err, evaluate_plans, law_wires,
};
use crate::analysis::supplied_identity::{Canonical, Declaration, Wire, unencodable};
use crate::analysis::supplied_terminal::enter_family;
use crate::planner::lowered::ProgramCell;
use antecedent_core::{ExecutionContext, SearchLimits};
use antecedent_expr::{
    Assignment, ExactDistribution, ExactEvaluationLimits, ExactEvaluationPlan, ExactTransportData,
};
use antecedent_identify::BoundMixedSourceFunctional;
use antecedent_io::IoError;
use antecedent_io::mixed_source_artifact::{
    MixedSourceArtifactInput, MixedSourceArtifactWire, MixedSourceConsumeLimits,
};

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "mixed-source";

/// A prepared mixed-source formula: frozen proof, bound catalog, laws and compiled plans.
#[derive(Clone, Debug)]
pub struct PreparedMixedSource {
    graph: antecedent_graph::Admg,
    functional: BoundMixedSourceFunctional,
    search: SearchLimits,
    data: ExactTransportData,
    requests: Vec<Assignment>,
    limits: ExactEvaluationLimits,
    /// One compiled plan per request, in request order.
    plans: Vec<ExactEvaluationPlan>,
}

/// One execution: the point of every request.
#[derive(Clone, Debug)]
pub struct MixedSourceResult {
    distributions: Vec<ExactDistribution>,
}

impl MixedSourceResult {
    /// The point distribution of request 0.
    #[must_use]
    pub fn distribution(&self) -> &ExactDistribution {
        &self.distributions[0]
    }

    /// The point distribution of every request, in request order.
    #[must_use]
    pub fn distributions(&self) -> &[ExactDistribution] {
        &self.distributions
    }

    /// Export this result with its checked proof, source-named bindings, laws and
    /// requests, for an independent consumer.
    ///
    /// # Errors
    /// The premises do not encode.
    pub fn export(&self, prepared: &PreparedMixedSource) -> Result<Vec<u8>, IoError> {
        self.export_named(prepared, &[])
    }

    /// [`Self::export`], binding the name of every graph coordinate into the
    /// artifact's verified identity, so a consumer can refuse relabelled names.
    ///
    /// # Errors
    /// As [`Self::export`], or names that do not cover the graph.
    pub fn export_named(
        &self,
        prepared: &PreparedMixedSource,
        variable_names: &[String],
    ) -> Result<Vec<u8>, IoError> {
        MixedSourceArtifactWire::checked(&MixedSourceArtifactInput {
            graph: &prepared.graph,
            functional: &prepared.functional,
            search: prepared.search,
            data: &prepared.data,
            requests: &prepared.requests,
            limits: prepared.limits,
            variable_names,
            results: &self.distributions,
        })?
        .export()
        .and_then(|bytes| crate::analysis::family_container::wrap(FAMILY_KIND, &bytes))
    }
}

/// Independently consume a mixed-source artifact: re-decide the query, re-check the
/// proof, re-bind every source-named leaf, and recompute every point bit for bit,
/// without fetching data or providers.
///
/// # Errors
/// Any reconstruction or replay failure.
pub fn consume_mixed_source_artifact(
    bytes: &[u8],
    limits: MixedSourceConsumeLimits,
    ctx: &ExecutionContext,
) -> Result<MixedSourceResult, IoError> {
    let bytes = &crate::analysis::family_container::unwrap(bytes, FAMILY_KIND)?;
    let consumed = MixedSourceArtifactWire::consume_with_limits(bytes, limits, ctx)?;
    Ok(MixedSourceResult { distributions: consumed.distributions })
}

/// A checked, catalog-bound functional: its query, proof, expression arena, catalog and the
/// sources it cites.
struct FunctionalIdentity<'a>(&'a BoundMixedSourceFunctional);

impl Canonical for FunctionalIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        let derivation = self.0.derivation();
        Wire(&antecedent_io::transport_query_wire::MixedSourceQueryWire::from_query(
            derivation.query(),
        ))
        .encode(out);
        Wire(&derivation.to_record()).encode(out);
        match antecedent_io::expr_arena_to_wire(derivation.arena()) {
            Ok(arena) => Wire(&arena).encode(out),
            Err(_) => unencodable(out, "mixed-source expression"),
        }
        Wire(&antecedent_io::transport_catalog_wire::EvidenceCatalogWire::from_catalog(
            self.0.catalog(),
        ))
        .encode(out);
        let cited = self.0.cited_sources();
        out.ordered_items(&cited, |out, (regime, study, population)| {
            out.word(u64::from(regime.raw())).text(study).text(population);
        });
    }
}

/// The retained laws, canonically ordered, and the support-row bound.
struct DataIdentity<'a>(&'a ExactTransportData);

impl Canonical for DataIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        out.word(self.0.max_support_rows() as u64);
        match self.0.world_bound_regimes() {
            Some(regimes) => {
                out.word(1);
                let regimes: Vec<u64> =
                    regimes.iter().map(|regime| u64::from(regime.raw())).collect();
                out.words(&regimes);
            }
            None => {
                out.word(0);
            }
        }
        match law_wires(self.0) {
            Ok(laws) => Wire(&laws).encode(out),
            Err(_) => unencodable(out, "exact transport laws"),
        }
    }
}

/// The requests and evaluation limits of a point evaluation.
fn request_fields(d: &mut Declaration, requests: &[Assignment], limits: ExactEvaluationLimits) {
    let requests: Vec<_> = requests.iter().map(assignments).collect();
    d.field("requests", &Wire(&requests))
        .field("operations", &limits.operations)
        .field("depth", &limits.depth);
}

/// The question of a point evaluation: the functional, the laws, the requests and the limits.
fn point_question(
    functional: &BoundMixedSourceFunctional,
    data: &ExactTransportData,
    requests: &[Assignment],
    limits: ExactEvaluationLimits,
) -> [u8; 32] {
    let mut d = Declaration::new("antecedent.transport.mixed_source_point.v2");
    d.field("functional", &FunctionalIdentity(functional)).field("data", &DataIdentity(data));
    request_fields(&mut d, requests, limits);
    d.finish()
}

impl StudyBuilder {
    /// Prepare exact-law evaluation of a checked mixed-source functional for
    /// `requests`. `search` records the limits it was decided under, so a consumer
    /// can refuse larger ones.
    ///
    /// # Errors
    /// No request, a functional that was not decided on `graph`, or laws, requests
    /// or resources that do not compile.
    pub fn mixed_source(
        graph: antecedent_graph::Admg,
        functional: BoundMixedSourceFunctional,
        search: SearchLimits,
        data: ExactTransportData,
        requests: Vec<Assignment>,
        limits: ExactEvaluationLimits,
        ctx: &ExecutionContext,
    ) -> Result<PreparedMixedSource, IoError> {
        if requests.is_empty() {
            return Err(err("prepare at least one target request"));
        }
        antecedent_identify::bind_mixed_source_catalog(
            &graph,
            functional.derivation(),
            functional.catalog(),
        )
        .map_err(|error| IoError::Refused {
            code: antecedent_core::reason_code!("transport_not_certified"),
            message: error.to_string(),
        })?;
        let plans = compile(&functional, &data, &requests, limits, ctx)?;
        Ok(PreparedMixedSource { graph, functional, search, data, requests, limits, plans })
    }
}

fn compile(
    functional: &BoundMixedSourceFunctional,
    data: &ExactTransportData,
    requests: &[Assignment],
    limits: ExactEvaluationLimits,
    ctx: &ExecutionContext,
) -> Result<Vec<ExactEvaluationPlan>, IoError> {
    compile_plans(requests, |request| {
        antecedent_estimate::prepare_exact_mixed_source(
            functional,
            data.clone(),
            request.clone(),
            limits,
            ctx,
        )
        .map_err(|e| eval_err(&e))
    })
}

impl PreparedMixedSource {
    /// Evaluate every retained plan. Exact laws are point-only.
    ///
    /// # Errors
    /// Cancellation, a support refusal, or an evaluation refusal.
    pub fn estimate(&self, ctx: &ExecutionContext) -> Result<MixedSourceResult, IoError> {
        let (scoped, publication) = enter_family(
            ctx,
            ProgramCell::MixedSourcePoint,
            "PreparedMixedSource::estimate",
            point_question(&self.functional, &self.data, &self.requests, self.limits),
        )
        .map_err(antecedent_estimate::EstimationError::from)?;
        let distributions =
            evaluate_plans("mixed-source estimate", &self.plans, &scoped, |plan| {
                plan.evaluate(&scoped).map_err(|e| eval_err(&e))
            })?;
        publication.finish(Ok(MixedSourceResult { distributions }))
    }

    /// Replace the laws for the snapshots the frozen catalog binds and recompile.
    /// The proof, bindings and requests are unchanged; laws under any other
    /// snapshot or regime are refused, which forces a new preparation.
    ///
    /// # Errors
    /// A law that does not match the frozen catalog, or cancellation.
    pub fn refresh(
        &self,
        data: ExactTransportData,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        antecedent_estimate::refuse_cancelled(ctx, "mixed-source refresh").map_err(estimate_err)?;
        let plans = compile(&self.functional, &data, &self.requests, self.limits, ctx)?;
        Ok(Self { data, plans, ..self.clone() })
    }

    /// The frozen, catalog-bound functional.
    #[must_use]
    pub const fn functional(&self) -> &BoundMixedSourceFunctional {
        &self.functional
    }

    /// Retained laws.
    #[must_use]
    pub const fn data(&self) -> &ExactTransportData {
        &self.data
    }

    /// Retained requests.
    #[must_use]
    pub fn requests(&self) -> &[Assignment] {
        &self.requests
    }

    /// The compiled evaluation plan of every request, in request order.
    #[must_use]
    pub fn plans(&self) -> &[ExactEvaluationPlan] {
        &self.plans
    }
}

#[cfg(test)]
mod question_tests {
    use super::*;
    use antecedent_core::{Value, VariableId};

    fn fields(value: f64, operations: usize) -> [u8; 32] {
        let request = Assignment::from_pairs([(VariableId::from_raw(0), Value::Float64(value))]);
        let mut d = Declaration::new("antecedent.transport.mixed_source_point.v2");
        request_fields(&mut d, &[request], ExactEvaluationLimits { operations, depth: 8 });
        d.finish()
    }

    #[test]
    fn the_request_fields_bind_requests_and_limits() {
        let base = fields(1.0, 100);
        assert_eq!(base, fields(1.0, 100));
        assert_ne!(base, fields(2.0, 100));
        assert_ne!(base, fields(1.0, 101));
    }
}

#[cfg(test)]
#[path = "../../../antecedent-estimate/tests/common/mixed_fixture.rs"]
mod mixed_fixture;

#[cfg(test)]
mod identity_cases {
    use super::mixed_fixture::{X, Y, Z, build, frontdoor_scm, graph, query, study};
    use super::*;
    use antecedent_core::{CanonicalWriter, RegimeId};
    use antecedent_identify::{
        MIXED_SOURCE_DEFAULT_LIMITS, MixedSourceDecision, bind_mixed_source_catalog,
        decide_mixed_source,
    };
    fn digest(input: &impl Canonical) -> [u8; 32] {
        let mut w = CanonicalWriter::new("test");
        input.encode(&mut w);
        w.finish()
    }
    #[test]
    fn fa7_bound_study_roles() {
        let diagram = graph(3, &[(0, 1), (1, 2)], &[(0, 2)]);
        let ctx = antecedent_core::ExecutionContext::for_tests(1);
        let mut cases = Vec::new();
        for a in ["a", "b"] {
            for b in ["c", "d"] {
                for reverse in [false, true] {
                    let mut studies = [study(a, &[], &[X, Z]), study(b, &[Z], &[X, Y])];
                    if reverse {
                        studies.reverse();
                    }
                    let (catalog, _) = build(&frontdoor_scm(), &studies);
                    let MixedSourceDecision::Identified { derivation, .. } = decide_mixed_source(
                        &diagram,
                        &query(Y, X),
                        &catalog,
                        MIXED_SOURCE_DEFAULT_LIMITS,
                        &ctx,
                    )
                    .unwrap() else {
                        panic!("complementary studies must identify")
                    };
                    let bound = bind_mixed_source_catalog(&diagram, &derivation, &catalog).unwrap();
                    let expected = studies
                        .iter()
                        .enumerate()
                        .map(|(i, s)| {
                            (u32::try_from(i + 1).unwrap(), s.name.clone(), "target".to_owned())
                        })
                        .collect::<Vec<_>>();
                    assert_eq!(
                        bound
                            .cited_sources()
                            .iter()
                            .map(|(r, s, p)| (r.raw(), s.to_string(), p.to_string()))
                            .collect::<Vec<_>>(),
                        expected
                    );
                    cases.push((expected, digest(&FunctionalIdentity(&bound))));
                }
            }
        }
        for (a, x) in &cases {
            for (b, y) in &cases {
                assert_eq!(a == b, x == y);
            }
        }
    }
    #[test]
    fn fa7_mixed_law_and_binding_roles() {
        let (_, _, data, _) = crate::analysis::z_transport::tests::fixture_two_laws(false);
        let mut cases = Vec::new();
        // Provider laws are keyed by world. Cited regimes are a sequence.
        for (members, indices) in [(0, &[0, 1][..]), (0, &[1, 0]), (1, &[0]), (2, &[1])] {
            for ids in [None, Some(vec![]), Some(vec![0, 1]), Some(vec![1, 0]), Some(vec![1, 1])] {
                let laws = indices.iter().map(|&i| data.laws()[i].clone()).collect::<Vec<_>>();
                let mut input = ExactTransportData::try_new(laws, data.max_support_rows()).unwrap();
                if let Some(ref values) = ids {
                    input = input.with_world_bound_leaves(
                        values.iter().copied().map(RegimeId::from_raw).collect::<Vec<_>>(),
                    );
                }
                cases.push(((members, ids), digest(&DataIdentity(&input))));
            }
        }
        for (a, x) in &cases {
            for (b, y) in &cases {
                assert_eq!(a == b, x == y);
            }
        }
    }
}
