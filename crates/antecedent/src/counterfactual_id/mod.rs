//! Counterfactual identification on a bounded ADMG: the effect of treatment
//! on the treated from the observational joint.
//!
//! One cell: `P(Y_x = y | X = x')` with `x != x'`, its distribution over every
//! level of `Y` and the contrast `E[Y_x | X = x'] - E[Y | X = x']`, on an
//! explicit ADMG (or DAG) of at most six finite-discrete variables with at most
//! four levels each, from a supplied exact joint law or an empirical count
//! table. A point claim: no interval, no posterior.
//!
//! The stages are separate:
//!
//! 1. [`prepare_counterfactual_id`] decides the query once under one shared
//!    search budget ([`antecedent_identify::counterfactual_id`]) and returns
//!    the derivation, or a reason-coded refusal: `route_not_supported` with a
//!    checkable obstruction when ID* (and, for a binary treatment, the
//!    consistency complement) does not identify the query, which is not a
//!    proof of non-identifiability; `transport_budget_cancel` with a receipt;
//!    `route_not_supported` outside the contract (`path_specific_not_supported` for
//!    a world that routes edges, `bounds_exceeded` over a bound);
//!    `not_supported` for a structure outside the graph contract,
//!    `estimator_inference_mismatch` for an interval request.
//! 2. [`PreparedCounterfactualId::evaluate`] evaluates the derivation on a law
//!    without re-identifying; call it again with another law of the same
//!    variables and levels to refresh.
//! 3. [`CounterfactualIdEffect::export_artifact`] writes the
//!    `counterfactual_id_admg_v1` artifact; [`consume_counterfactual_id_artifact`]
//!    re-derives it under the stored limits, requires the identical derivation
//!    and point, and recomputes the point with a separate direct-sum evaluator
//!    that shares no evaluation code with the compiled evaluator.
//!
//! What replay does not protect against: a producer that seals a wrong graph,
//! query or law on purpose (the digests bind what was sealed, not what is
//! true); and a bug shared by the identification engine and the consumer,
//! because the consumer re-derives with the same engine and the direct-sum
//! evaluator evaluates that same re-derived functional, so such a bug replays
//! identically. The direct sum checks the functional's arithmetic, not its
//! derivation.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::GraphRef;
use crate::analysis::supplied_terminal::{
    Reading, TerminalSpec, admit_compile, compiled_terminal, lower,
};
use crate::error::{CausalError, REASON_PREFIX};
use crate::planner::lowered::{Composition, EvidenceRole, FunctionalKind, ProgramCell};
use crate::support::{IntoGraphInput, StructureSource};
use antecedent_core::{CounterfactualEventQuery, ExecutionContext, SearchLimits};
use antecedent_expr::ExactDiscreteLaw;
use antecedent_graph::Admg;
use antecedent_identify::counterfactual_id::{
    COUNTERFACTUAL_ID_DEFAULT_LIMITS, COUNTERFACTUAL_ID_MEMORY_BYTES,
    CompiledCounterfactualDerivation, CounterfactualIdDerivation, CounterfactualIdProblem,
    CounterfactualIdRefusal, decide_counterfactual_id, evaluate_counterfactual_functional,
};
use antecedent_io::counterfactual_id_artifact::{
    CounterfactualIdLawWire, counterfactual_id_data_digest,
};

mod artifact;
#[cfg(test)]
mod tests;

use artifact::law_wire;
pub use artifact::{
    CounterfactualIdConsumeLimits, consume_counterfactual_id_artifact,
    consume_counterfactual_id_artifact_for_data,
};

/// Relative tolerance of the direct-sum cross-check against the replayed point.
pub(super) const DIRECT_SUM_TOLERANCE: f64 = 1e-10;

/// What the caller asks of the cell beyond the query.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CounterfactualIdOptions {
    /// Search limits of the identification. The default is 20000 operations and
    /// depth 48; a larger declaration is the limit.
    pub limits: SearchLimits,
    /// Memory cap of the search. The default is 64 MiB. The effective cap is
    /// the smaller of this declaration and the execution pool.
    pub memory_limit_bytes: u64,
    /// The caller asked for a sampling interval or Bayesian inference. Refused:
    /// the claim is point-only.
    pub interval_requested: bool,
}

impl Default for CounterfactualIdOptions {
    fn default() -> Self {
        Self {
            limits: COUNTERFACTUAL_ID_DEFAULT_LIMITS,
            memory_limit_bytes: COUNTERFACTUAL_ID_MEMORY_BYTES,
            interval_requested: false,
        }
    }
}

/// The identity of one published evaluation: the derivation's canonical text (the query, its
/// identified functional and the search accounting) and the law by its data digest, or `None`
/// for a law outside the contract (the program refuses it when it runs).
#[allow(clippy::needless_pass_by_value, reason = "the digest is handed over as computed")]
fn published_question(canonical: &str, law_digest: Option<String>) -> [u8; 32] {
    let mut d = crate::analysis::supplied_identity::Declaration::new(
        "antecedent.counterfactual_id.evaluate_published.v2",
    );
    d.field("derivation", canonical).field("law", &law_digest);
    d.finish()
}

/// The data digest of `law` as an evaluation's identity binds it, or the refusal that gives
/// the law none: a law outside the contract (the reason-coded refusal of [`law_wire`]) or a
/// digest that could not be formed. A law without a digest is identified by a marker, and the
/// evaluation refuses it when it runs with this same reason.
fn law_identity_digest(law: &ExactDiscreteLaw) -> Result<String, CausalError> {
    let wire = law_wire(law).map_err(|refusal| refusal_error(&refusal))?;
    Ok(counterfactual_id_data_digest(&wire)?)
}

/// A reason-coded facade error from an identification refusal. Its text is
/// `reason=<code>: <namespaced detail>: <message>`, followed by the search
/// receipt's summary when the refusal is a budget or cancellation stop.
fn refusal_error(refusal: &CounterfactualIdRefusal) -> CausalError {
    CausalError::Compile { message: format!("{REASON_PREFIX}{refusal}") }
}

/// A decided query, ready to evaluate on any law of its variables and levels.
#[derive(Clone, Debug)]
pub struct PreparedCounterfactualId {
    problem: CounterfactualIdProblem,
    query: CounterfactualEventQuery,
    derivation: CounterfactualIdDerivation,
    names: Vec<String>,
    /// The derivation's canonical text, rendered once: every evaluation names it.
    canonical: std::sync::Arc<str>,
}

/// Decide `query` on `graph` once.
///
/// `names` names the graph's variables in id order; `levels` lists each
/// variable's levels.
///
/// # Errors
///
/// A reason-coded [`CausalError`] (see the module documentation).
pub fn prepare_counterfactual_id(
    graph: impl IntoGraphInput,
    names: Vec<String>,
    levels: Vec<Vec<f64>>,
    query: &CounterfactualEventQuery,
    options: CounterfactualIdOptions,
    ctx: &ExecutionContext,
) -> Result<PreparedCounterfactualId, CausalError> {
    if options.interval_requested {
        return Err(refusal_error(&CounterfactualIdRefusal::interval_requested()));
    }
    let (structure, source) = graph.into_graph_input();
    let admg: Admg = match (source, structure.graph_ref()) {
        (StructureSource::Explicit, GraphRef::Admg(admg)) => admg.clone(),
        (StructureSource::Explicit, GraphRef::Dag(dag)) => antecedent_identify::dag_to_admg(dag)
            .map_err(|e| {
                refusal_error(&CounterfactualIdRefusal::graph(format!("the DAG is invalid: {e}")))
            })?,
        _ => {
            return Err(refusal_error(&CounterfactualIdRefusal::graph(
                "only a supplied explicit ADMG or DAG is supported; accepted, uncertain, \
                 equivalence-class and temporal structures are refused",
            )));
        }
    };
    let problem = CounterfactualIdProblem::from_admg(&admg, levels)
        .map_err(|refusal| refusal_error(&refusal))?;
    check_names(&names, problem.node_count()).map_err(|refusal| refusal_error(&refusal))?;
    let derivation =
        decide_counterfactual_id(&problem, query, options.limits, options.memory_limit_bytes, ctx)
            .map_err(|refusal| refusal_error(&refusal))?;
    Ok(PreparedCounterfactualId::new(problem, query.clone(), derivation, names))
}

fn check_names(names: &[String], n: usize) -> Result<(), CounterfactualIdRefusal> {
    let distinct: std::collections::BTreeSet<&String> = names.iter().collect();
    if names.len() != n || distinct.len() != n || names.iter().any(String::is_empty) {
        return Err(CounterfactualIdRefusal::invalid_query(format!(
            "{} names for a graph of {n} variables; names must be distinct and non-empty",
            names.len()
        )));
    }
    Ok(())
}

impl PreparedCounterfactualId {
    pub(super) fn new(
        problem: CounterfactualIdProblem,
        query: CounterfactualEventQuery,
        derivation: CounterfactualIdDerivation,
        names: Vec<String>,
    ) -> Self {
        let canonical = std::sync::Arc::from(derivation.canonical_text());
        Self { problem, query, derivation, names, canonical }
    }

    /// The derivation (identified once, reused by every evaluation).
    #[must_use]
    pub const fn derivation(&self) -> &CounterfactualIdDerivation {
        &self.derivation
    }

    /// The decided query.
    #[must_use]
    pub const fn query(&self) -> &CounterfactualEventQuery {
        &self.query
    }

    /// Evaluate the prepared derivation on `law` (no re-identification). The law
    /// must cover exactly the prepared variables and levels (axes in any order)
    /// and be a supplied exact law or an empirical count table.
    ///
    /// # Errors
    ///
    /// `invalid_argument` (`counterfactual_id.invalid_query`) for another law,
    /// origin or a zero-probability conditioning event;
    /// `counterfactual_id.positivity_violation` when a conditional the
    /// functional evaluates is on a zero-mass event; the typed cancellation.
    ///
    /// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
    /// names.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled CounterfactualIdEvaluation route (PreparedCounterfactualId::compile_evaluation), which runs the same evaluation with the same inputs"
    )]
    pub fn evaluate(
        &self,
        law: &ExactDiscreteLaw,
        ctx: &ExecutionContext,
    ) -> Result<CounterfactualIdEffect, CausalError> {
        self.evaluate_published(law, ctx)
    }

    /// The evaluation under its own unit's publication, for a route that evaluates a prepared
    /// derivation as one step of its own program.
    pub(crate) fn evaluate_published(
        &self,
        law: &ExactDiscreteLaw,
        ctx: &ExecutionContext,
    ) -> Result<CounterfactualIdEffect, CausalError> {
        let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
            ctx,
            crate::planner::lowered::ProgramCell::CounterfactualIdEvaluation,
            "PreparedCounterfactualId::evaluate",
            published_question(&self.canonical, law_identity_digest(law).ok()),
        )?;
        publication.finish(self.evaluate_retained(law, &scoped))
    }

    /// Compile the evaluation of the prepared derivation on `law` (no re-identification).
    ///
    /// # Errors
    /// `public_builder_reentry` inside a lowered dispatch.
    pub fn compile_evaluation(
        &self,
        law: ExactDiscreteLaw,
        ctx: &ExecutionContext,
    ) -> Result<CompiledCounterfactualIdEvaluation, CausalError> {
        admit_compile(ctx)?;
        let mut writer =
            antecedent_core::CanonicalWriter::new("antecedent.counterfactual_id.evaluation.v1");
        // The derivation's canonical text names the query, its identified functional and the
        // search accounting; the names are ordered by variable id.
        writer.text(&self.canonical);
        writer.word(self.names.len() as u64);
        for name in &self.names {
            writer.text(name);
        }
        // A law outside the contract is identified by a marker; the program refuses it when
        // it runs, as the direct path did.
        match law_identity_digest(&law) {
            Ok(digest) => {
                writer.text("law").text(&digest);
            }
            Err(_refusal) => {
                writer.text("law_outside_contract");
            }
        }
        let lowered = lower(TerminalSpec {
            cell: ProgramCell::CounterfactualIdEvaluation,
            plan_id: "counterfactual.admg_exact_evaluation.v1",
            functional: FunctionalKind::Counterfactual,
            graph_class: "explicit_admg",
            question: writer.finish(),
            evaluator: "identify::counterfactual_id::evaluate_counterfactual_functional",
            reading: Reading::Exact,
            role: EvidenceRole::ChainSource,
            composition: Composition::Single,
            decision: None,
            claim: Some(antecedent_contract::ClaimKind::Point),
        })?;
        Ok(CompiledCounterfactualIdEvaluation { lowered, prepared: self.clone(), law })
    }

    /// The derivation compiled once, to evaluate the contrast on many laws of the prepared
    /// variables and levels (the draws of a posterior over the cell table) under one
    /// publication of the caller's own.
    pub(crate) fn compile_draws(&self) -> CounterfactualIdDraws<'_> {
        CounterfactualIdDraws {
            compiled: CompiledCounterfactualDerivation::new(&self.problem, &self.derivation),
        }
    }

    fn evaluate_retained(
        &self,
        law: &ExactDiscreteLaw,
        ctx: &ExecutionContext,
    ) -> Result<CounterfactualIdEffect, CausalError> {
        if ctx.cancellation.is_cancelled() {
            return Err(CausalError::Cancelled { stage: "counterfactual_id" });
        }
        let law_wire = law_wire(law).map_err(|refusal| refusal_error(&refusal))?;
        let point = evaluate_counterfactual_functional(&self.problem, &self.derivation, law, ctx)
            .map_err(|refusal| point_error(&refusal))?;
        let data_digest = counterfactual_id_data_digest(&law_wire)?;
        let distribution = point
            .numerators
            .iter()
            .map(|(level, p)| (*level, p / point.conditioning_probability))
            .collect();
        Ok(CounterfactualIdEffect {
            probability: point.probability,
            conditioning_probability: point.conditioning_probability,
            outcome_distribution: distribution,
            counterfactual_mean: point.counterfactual_mean,
            observed_mean: point.observed_mean,
            effect: point.effect,
            numerators: point.numerators,
            data_digest,
            independently_verified: false,
            prepared: self.clone(),
            law: law_wire,
        })
    }
}

/// The facade error of an evaluation refusal: a receipt is the typed cancellation.
fn point_error(refusal: &CounterfactualIdRefusal) -> CausalError {
    if refusal.receipt.is_some() {
        CausalError::Cancelled { stage: "counterfactual_id" }
    } else {
        refusal_error(refusal)
    }
}

/// A prepared derivation compiled once for the draws of a posterior over its cell table.
///
/// [`Self::effect`] is the `effect` of [`PreparedCounterfactualId::evaluate_published`] on the
/// same law, bit for bit, and refuses the laws that evaluation refuses with the same errors; it
/// leaves out what one published evaluation carries besides the contrast (the law's digest,
/// the derivation and the unit's publication, which the caller makes once for every draw).
#[derive(Debug)]
pub(crate) struct CounterfactualIdDraws<'p> {
    compiled: CompiledCounterfactualDerivation<'p>,
}

impl CounterfactualIdDraws<'_> {
    /// `E[Y_x | X = x'] - E[Y | X = x']` on `law`; `None` for an exact zero.
    ///
    /// # Errors
    /// Those of [`PreparedCounterfactualId::evaluate_published`] on `law`.
    pub(crate) fn effect(
        &self,
        law: &ExactDiscreteLaw,
        ctx: &ExecutionContext,
    ) -> Result<Option<f64>, CausalError> {
        if ctx.cancellation.is_cancelled() {
            return Err(CausalError::Cancelled { stage: "counterfactual_id" });
        }
        law_wire(law).map_err(|refusal| refusal_error(&refusal))?;
        let point = self.compiled.evaluate(law, ctx).map_err(|refusal| point_error(&refusal))?;
        Ok(point.effect)
    }
}

compiled_terminal! {
    /// A compiled exact evaluation of a prepared counterfactual identification on a law.
    #[derive(Clone, Debug)]
    CompiledCounterfactualIdEvaluation {
        prepared: PreparedCounterfactualId,
        law: ExactDiscreteLaw,
    }
}

impl CompiledCounterfactualIdEvaluation {
    /// Evaluate the prepared derivation on the law.
    ///
    /// # Errors
    /// Every refusal of the evaluation, unchanged, or the compiler's refusal.
    pub fn execute(&self, ctx: &ExecutionContext) -> Result<CounterfactualIdEffect, CausalError> {
        let (scoped, publication) = self.enter(ctx)?;
        publication.finish(self.prepared.evaluate_retained(&self.law, &scoped))
    }
}

/// The point, its outcome distribution and contrast, and the derivation.
#[derive(Clone, Debug)]
pub struct CounterfactualIdEffect {
    /// `P(Y_x = y | X = x')` (0 for an exact zero).
    pub probability: f64,
    /// `P(X = x')`.
    pub conditioning_probability: f64,
    /// `(level, P(Y_x = level | X = x'))` for every level of `Y`, declared order.
    pub outcome_distribution: Vec<(f64, f64)>,
    /// `E[Y_x | X = x']`.
    pub counterfactual_mean: Option<f64>,
    /// `E[Y | X = x']`.
    pub observed_mean: Option<f64>,
    /// `E[Y_x | X = x'] - E[Y | X = x']`.
    pub effect: Option<f64>,
    /// `(level, P(Y_x = level, X = x'))`.
    pub numerators: Vec<(f64, f64)>,
    /// Digest of the law the point was computed on; compare it with your own.
    pub data_digest: String,
    /// The consumer recomputed the point with the separate direct-sum evaluator
    /// and it agreed. `false` on a freshly evaluated effect.
    pub independently_verified: bool,
    prepared: PreparedCounterfactualId,
    law: CounterfactualIdLawWire,
}

impl CounterfactualIdEffect {
    /// The derivation the point was evaluated from.
    #[must_use]
    pub const fn derivation(&self) -> &CounterfactualIdDerivation {
        &self.prepared.derivation
    }

    /// The variable names, in id order.
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.prepared.names
    }
}

#[cfg(test)]
mod question_tests {
    use super::published_question;

    #[test]
    fn the_published_question_is_deterministic_and_binds_derivation_and_law() {
        let ask = |canonical: &str, law: Option<&str>| {
            published_question(canonical, law.map(str::to_owned))
        };
        let base = ask("query-a", Some("law-1"));
        assert_eq!(base, ask("query-a", Some("law-1")));
        assert_ne!(base, ask("query-b", Some("law-1")));
        assert_ne!(base, ask("query-a", Some("law-2")));
        assert_ne!(base, ask("query-a", None));
    }
}
