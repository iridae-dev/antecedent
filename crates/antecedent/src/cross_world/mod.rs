//! Cross-world edge contrasts on a fixed Markovian DAG: check, coupled
//! operation, result.
//!
//! One cell: a path-specific edge-intervention contrast (which of the graph's
//! edges see the intervened value and which see the baseline) on a supplied
//! explicit DAG, evaluated as `E[Y_1] - E[Y_0]` under one abduced exogenous term
//! per unit and variable shared by both worlds. The natural direct and indirect
//! effects are special cases. It is a point claim: no interval, no Bayesian
//! posterior, no latent confounding, no accepted or uncertain structure.
//!
//! The three stages are separate and separately testable:
//!
//! 1. [`check`] decides whether the graph and query support the estimand and
//!    returns a machine-checkable witness
//!    ([`antecedent_identify::cross_world`]).
//! 2. [`antecedent_counterfactual::cross_world::evaluate_cross_world`] abducts,
//!    acts and predicts as one operation over shared exogenous terms.
//! 3. [`CrossWorldEffect`] carries the point beside the witness and exports an
//!    artifact a consumer replays ([`consume_cross_world_artifact`]): same
//!    evaluator, plus a separate closed-form recomputation (ordinary least
//!    squares, or the basis regression by QR) for both mechanism families.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{CrossWorldQuery, ExecutionContext, VariableId};
use antecedent_counterfactual::{
    CounterfactualEngine, CounterfactualError, NoiseInferenceKind,
    cross_world::evaluate_cross_world,
};
use antecedent_data::{ColumnView, TableView, TabularData};
use antecedent_graph::Dag;
use antecedent_identify::cross_world::{
    CrossWorldRefusal, CrossWorldWitness, NamedCrossWorldRefusal, check_cross_world,
    check_cross_world_named,
};
pub use antecedent_io::cross_world_artifact::CROSS_WORLD_MAX_ROWS;
use antecedent_io::cross_world_artifact::cross_world_data_digest;
use antecedent_model::CompiledCausalModel;

use crate::GraphRef;
use crate::analysis::supplied_terminal::{
    Reading, TerminalSpec, admit_compile, compiled_terminal, lower,
};
use crate::error::CausalError;
use crate::gcm::{NestedOutcomeMechanism, fit_nested_mechanisms_polled};
use crate::planner::lowered::{Composition, EvidenceRole, FunctionalKind, ProgramCell};
use crate::support::{IntoGraphInput, StructureSource};

mod artifact;
mod closed_form;
#[cfg(test)]
mod tests;

pub use artifact::{consume_cross_world_artifact, consume_cross_world_artifact_for_data};

/// Stage id reported on a [`CausalError::Cancelled`] raised by this cell.
const STAGE_CROSS_WORLD: &str = "cross_world";

/// What the caller asks of the cell beyond the query.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CrossWorldOptions {
    /// Structural mechanism family fitted for every variable.
    pub mechanism: NestedOutcomeMechanism,
    /// The caller asked for a sampling interval or Bayesian inference. Refused:
    /// the claim is point-only.
    pub interval_requested: bool,
}

impl Default for CrossWorldOptions {
    fn default() -> Self {
        Self { mechanism: NestedOutcomeMechanism::LinearGaussian, interval_requested: false }
    }
}

/// The point, its per-unit contrasts and the derivation that supported it.
#[derive(Clone, Debug)]
pub struct CrossWorldEffect {
    /// Mean per-unit contrast.
    pub point: f64,
    /// Per-unit contrasts under the shared abduced exogenous terms.
    pub unit_effects: Arc<[f64]>,
    /// Derivation of the estimand.
    pub witness: CrossWorldWitness,
    /// The evaluated query.
    pub query: CrossWorldQuery,
    /// Mechanism family fitted.
    pub mechanism: NestedOutcomeMechanism,
    /// How exogenous terms were obtained.
    pub noise: NoiseInferenceKind,
    /// Digest of the factual table this point was computed on
    /// ([`cross_world_data_digest`]); compare it with a digest of your own data.
    pub data_digest: String,
    /// The consumer recomputed the point with a separate implementation (ordinary
    /// least squares for the linear-Gaussian family, a Givens-QR basis regression
    /// for the non-separable family) and it agreed. `false` on a freshly evaluated
    /// effect, and after consumption when the design is singular or ill
    /// conditioned beyond the check's floor (replay-verified only).
    pub independently_verified: bool,
    names: Vec<String>,
    columns: Arc<[Vec<f64>]>,
}

/// The refusal's own registered reason code, with its stable detail and explanation.
///
/// The code travels with the refusal, so a renamed detail string cannot change the error
/// class; a code that is not a registered runtime refusal is reported as `invalid_argument`.
fn refusal_error(refusal: &CrossWorldRefusal) -> CausalError {
    refusal_error_with(refusal, &refusal.message)
}

/// [`refusal_error`] with the variable the refusal names spelled by its column name in `data`.
fn named_refusal_error(named: &NamedCrossWorldRefusal, data: &TabularData) -> CausalError {
    let message = named.message_naming(|id| {
        data.schema().variables().get(usize::try_from(id).ok()?).map(|v| v.name.to_string())
    });
    refusal_error_with(&named.refusal, &message)
}

fn refusal_error_with(refusal: &CrossWorldRefusal, message: &str) -> CausalError {
    let CrossWorldRefusal { code, detail, .. } = refusal;
    let code = if crate::error::is_runtime_refusal_code(code) { *code } else { "invalid_argument" };
    CausalError::Compile {
        message: format!("{}{code}: {detail}: {message}", crate::error::REASON_PREFIX),
    }
}

/// Stage one: check `query` on `graph`.
///
/// # Errors
///
/// A reason-coded refusal: `cross_world_not_identified` for a recanting witness
/// (the only nonidentification finding), `route_not_supported` for a query shape
/// outside the two-world contract, `route_not_supported` for a graph outside it,
/// `invalid_argument` for a malformed query.
pub fn check(graph: &Dag, query: &CrossWorldQuery) -> Result<CrossWorldWitness, CausalError> {
    check_cross_world(graph, query).map_err(|refusal| refusal_error(&refusal))
}

fn float_columns(data: &TabularData) -> Result<(Vec<String>, Vec<Vec<f64>>), CausalError> {
    let invalid = |message: String| {
        crate::compile_reason!("invalid_argument", "cross_world.invalid_query: {message}")
    };
    let mut names = Vec::new();
    let mut columns = Vec::new();
    for variable in data.schema().variables() {
        let ColumnView::Float64(column) =
            data.column(variable.id).map_err(|e| invalid(e.to_string()))?
        else {
            return Err(invalid(format!("variable {} is not a float64 column", variable.name)));
        };
        let values: Vec<f64> = column.values.as_slice().to_vec();
        if values.iter().any(|x| !x.is_finite()) {
            return Err(invalid(format!(
                "variable {} has missing or non-finite values",
                variable.name
            )));
        }
        names.push(variable.name.to_string());
        columns.push(values);
    }
    Ok((names, columns))
}

/// Evaluate `query` on `graph` and `data`: check, then one coupled
/// abduction-action-prediction operation, then the result.
///
/// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note names.
///
/// # Errors
///
/// A reason-coded refusal (see [`check`]), `estimator_inference_mismatch` when
/// an interval or Bayesian inference is requested, `route_not_supported` for an
/// accepted or non-DAG structure, `invalid_argument` (`cross_world.invalid_query`)
/// when abduction is ill posed (a mechanism that cannot be inverted on the data,
/// or exogenous terms that are not exact inversions), [`CausalError::Cancelled`]
/// when the context is cancelled, or a fitting failure.
#[deprecated(
    since = "3.1.0",
    note = "use the compiled CrossWorldEdgeContrast route (compile_cross_world_effect), which runs the same evaluation with the same inputs"
)]
pub fn evaluate_cross_world_effect(
    graph: impl IntoGraphInput,
    data: &TabularData,
    query: &CrossWorldQuery,
    options: CrossWorldOptions,
    ctx: &ExecutionContext,
) -> Result<CrossWorldEffect, CausalError> {
    let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
        ctx,
        crate::planner::lowered::ProgramCell::CrossWorldEdgeContrast,
        "evaluate_cross_world_effect",
        effect_question(data, query, options),
    )?;
    publication.finish(evaluate_effect_probed(graph, data, query, options, &scoped, &|_| {}))
}

/// The identity of one cross-world evaluation: the factual table, the canonical query and the
/// options.
fn effect_question(
    data: &TabularData,
    query: &CrossWorldQuery,
    options: CrossWorldOptions,
) -> [u8; 32] {
    use crate::analysis::supplied_identity::{Declaration, Digest, Wire};
    let mut d = Declaration::new("antecedent.cross_world.evaluate_cross_world_effect.v2");
    d.field("data", &Digest(crate::analysis::supplied_terminal::table_identity(data)))
        .field(
            "query",
            &Wire(&antecedent_io::cross_world_artifact::CrossWorldQueryWire::from_query(query)),
        )
        .field("mechanism", options.mechanism.wire_tag())
        .field("interval_requested", &options.interval_requested);
    d.finish()
}

/// [`evaluate_cross_world_effect`] with a hook called at every cancellation poll
/// of the fit (with the poll's index, before the token is read), so a test can
/// cancel the context in the middle of the fit.
fn evaluate_effect_probed(
    graph: impl IntoGraphInput,
    data: &TabularData,
    query: &CrossWorldQuery,
    options: CrossWorldOptions,
    ctx: &ExecutionContext,
    on_fit_poll: &dyn Fn(usize),
) -> Result<CrossWorldEffect, CausalError> {
    let (structure, source) = graph.into_graph_input();
    evaluate_effect_on(&structure, source, data, query, options, ctx, on_fit_poll)
}

/// [`evaluate_effect_probed`] on a structure and its source.
fn evaluate_effect_on(
    structure: &crate::accepted::AcceptedGraph,
    source: StructureSource,
    data: &TabularData,
    query: &CrossWorldQuery,
    options: CrossWorldOptions,
    ctx: &ExecutionContext,
    on_fit_poll: &dyn Fn(usize),
) -> Result<CrossWorldEffect, CausalError> {
    if options.interval_requested {
        return Err(crate::unsupported_reason!(
            "estimator_inference_mismatch",
            "cross_world.interval_requested: the cross-world edge contrast is a point claim"
        ));
    }
    let dag = match structure.graph_ref() {
        GraphRef::Dag(dag) if source == StructureSource::Explicit => dag,
        _ => {
            return Err(crate::unsupported_reason!(
                "route_not_supported",
                "cross_world.graph_outside_contract: only a supplied explicit DAG is supported; \
                 accepted, uncertain, latent-confounded, equivalence-class and temporal \
                 structures are refused"
            ));
        }
    };
    if data.schema().variables().len() != dag.node_count() {
        return Err(crate::compile_reason!(
            "invalid_argument",
            "cross_world.invalid_query: the table has {} variables for a graph of {}",
            data.schema().variables().len(),
            dag.node_count()
        ));
    }
    let witness = check_cross_world_named(dag, query).map_err(|r| named_refusal_error(&r, data))?;
    let (names, columns) = float_columns(data)?;
    let data_digest = cross_world_data_digest(&names, &columns)?;
    poll(ctx)?;
    // Stage two: fit the structural model, then abduct/act/predict as one operation.
    let compiled = CompiledCausalModel::compile(dag.clone()).map_err(CausalError::rejected)?;
    let outcome = VariableId::from_raw(witness.outcome);
    // The fit polls the token before every node, candidate family and
    // cross-validation fold of the model crate's fitting loops.
    let fit_polls = std::sync::atomic::AtomicUsize::new(0);
    let store = fit_nested_mechanisms_polled(
        &compiled,
        data,
        options.mechanism,
        outcome,
        STAGE_CROSS_WORLD,
        &|| {
            on_fit_poll(fit_polls.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
            ctx.cancellation.is_cancelled()
        },
    )?;
    poll(ctx)?;
    let engine = CounterfactualEngine::new(compiled.with_mechanisms(store));
    let evaluation = evaluate_cross_world(&engine, data, query, ctx).map_err(evaluation_error)?;
    let unit_effects: Arc<[f64]> = Arc::from(evaluation.unit_effects());
    Ok(CrossWorldEffect {
        point: evaluation.point(),
        unit_effects,
        witness,
        query: query.clone(),
        mechanism: options.mechanism,
        noise: evaluation.noise,
        data_digest,
        independently_verified: false,
        names,
        columns: columns.into(),
    })
}

fn poll(ctx: &ExecutionContext) -> Result<(), CausalError> {
    if ctx.cancellation.is_cancelled() {
        Err(CausalError::Cancelled { stage: STAGE_CROSS_WORLD })
    } else {
        Ok(())
    }
}

/// Map an evaluator failure: ill-posed abduction keeps the `cross_world.invalid_query`
/// detail, cancellation is the facade's typed cancellation, anything else is a
/// compile failure.
fn evaluation_error(error: CounterfactualError) -> CausalError {
    match error {
        CounterfactualError::AbductionNotExact { message } => crate::compile_reason!(
            "invalid_argument",
            "cross_world.invalid_query: abduction is not exact inversion: {message}"
        ),
        CounterfactualError::Cancelled => CausalError::Cancelled { stage: STAGE_CROSS_WORLD },
        other => CausalError::rejected(other),
    }
}

/// Domain tag of the question of a compiled cross-world edge contrast.
const QUESTION_TAG: &str = "antecedent.cross_world.edge_contrast.v1";

/// The identity of a cross-world question: the structure and its source, the factual table,
/// the query and the options. A graph outside the contract, or a table that is not all finite
/// float columns, is identified by a marker; the program refuses it when it runs, as the
/// direct path did.
fn question_identity(
    structure: &crate::accepted::AcceptedGraph,
    source: StructureSource,
    data: &TabularData,
    query: &CrossWorldQuery,
    options: CrossWorldOptions,
) -> [u8; 32] {
    use crate::analysis::supplied_identity::Canonical;
    let mut writer = antecedent_core::CanonicalWriter::new(QUESTION_TAG);
    match structure.graph_ref() {
        GraphRef::Dag(dag) if source == StructureSource::Explicit => {
            writer.text("explicit_dag").word(dag.node_count() as u64);
            let edges = dag.directed_edge_pairs_sorted();
            writer.word(edges.len() as u64);
            for (from, to) in edges {
                writer.word(u64::from(from)).word(u64::from(to));
            }
            Canonical::encode(dag.nodes(), &mut writer);
        }
        _ => {
            writer.text("outside_contract");
        }
    }
    match float_columns(data).and_then(|(names, columns)| {
        cross_world_data_digest(&names, &columns).map_err(CausalError::from)
    }) {
        Ok(digest) => {
            writer.text("table").text(&digest);
        }
        Err(_) => {
            writer.text("table_outside_contract");
        }
    }
    // The query by its canonical wire (worlds in order, interventions and routes by bits).
    match serde_json::to_vec(&antecedent_io::cross_world_artifact::CrossWorldQueryWire::from_query(
        query,
    )) {
        Ok(bytes) => {
            writer.text("query").bytes(&bytes);
        }
        Err(_) => {
            writer.text("query_outside_contract");
        }
    }
    writer
        .text(match options.mechanism {
            NestedOutcomeMechanism::LinearGaussian => "linear_gaussian",
            NestedOutcomeMechanism::NonSeparableBasis => "non_separable_basis",
        })
        .word(u64::from(options.interval_requested));
    writer.finish()
}

compiled_terminal! {
    /// A compiled cross-world edge contrast on a supplied explicit DAG and its factual table.
    #[derive(Clone, Debug)]
    CompiledCrossWorldEffect {
        structure: crate::accepted::AcceptedGraph,
        source: StructureSource,
        data: TabularData,
        query: CrossWorldQuery,
        options: CrossWorldOptions,
    }
}

/// Compile the cross-world edge contrast `query` on `graph` and `data`.
///
/// # Errors
/// `public_builder_reentry` inside a lowered dispatch.
pub fn compile_cross_world_effect(
    graph: impl IntoGraphInput,
    data: TabularData,
    query: CrossWorldQuery,
    options: CrossWorldOptions,
    ctx: &ExecutionContext,
) -> Result<CompiledCrossWorldEffect, CausalError> {
    admit_compile(ctx)?;
    let (structure, source) = graph.into_graph_input();
    let question = question_identity(&structure, source, &data, &query, options);
    let lowered = lower(TerminalSpec {
        cell: ProgramCell::CrossWorldEdgeContrast,
        plan_id: "counterfactual.cross_world_edge_contrast.v1",
        functional: FunctionalKind::PathSpecific,
        graph_class: "explicit_dag",
        question,
        evaluator: "counterfactual::cross_world::evaluate_cross_world",
        reading: Reading::Exact,
        role: EvidenceRole::ChainSource,
        composition: Composition::Single,
        decision: None,
        claim: Some(antecedent_contract::ClaimKind::Point),
    })?;
    Ok(CompiledCrossWorldEffect { lowered, structure, source, data, query, options })
}

impl CompiledCrossWorldEffect {
    /// Check, fit and evaluate the contrast.
    ///
    /// # Errors
    /// Every refusal of the evaluation, unchanged: an interval request, a structure outside
    /// the contract, a recanting witness, an ill-posed abduction, cancellation, a fitting
    /// failure; or the compiler's refusal.
    pub fn execute(&self, ctx: &ExecutionContext) -> Result<CrossWorldEffect, CausalError> {
        let (scoped, publication) = self.enter(ctx)?;
        publication.finish(evaluate_effect_on(
            &self.structure,
            self.source,
            &self.data,
            &self.query,
            self.options,
            &scoped,
            &|_| {},
        ))
    }
}

#[cfg(test)]
mod question_tests {
    use super::*;

    fn query(minus: f64) -> CrossWorldQuery {
        let v = VariableId::from_raw;
        CrossWorldQuery::natural_direct(v(0), v(1), v(2), minus, 1.0).unwrap()
    }

    fn table(last: f64) -> TabularData {
        TabularData::from_f64_columns([("x", &[0.0, 1.0][..]), ("y", &[0.0, last][..])]).unwrap()
    }

    #[test]
    fn fa7_cross_world_edges_and_query() {
        let mut cases = Vec::new();
        for bits in 0..16 {
            let data = table(if bits & 1 == 0 { 1.0 } else { 2.0 });
            let edges = if bits & 2 == 0 { vec![("x", "y")] } else { vec![("y", "x")] };
            let dag = crate::Dag::from_named_edges(data.schema(), &edges).unwrap();
            let structure = crate::accepted::AcceptedGraph::dag(dag);
            let options = CrossWorldOptions {
                interval_requested: bits & 4 != 0,
                ..CrossWorldOptions::default()
            };
            let q = query(if bits & 8 == 0 { 0.0 } else { 0.5 });
            cases.push(question_identity(
                &structure,
                StructureSource::Explicit,
                &data,
                &q,
                options,
            ));
        }
        crate::identity_laws::all_distinct(&cases);
    }

    #[test]
    fn the_effect_question_is_deterministic_and_binds_data_query_and_options() {
        let options = CrossWorldOptions::default();
        let base = effect_question(&table(1.0), &query(0.0), options);
        assert_eq!(base, effect_question(&table(1.0), &query(0.0), options));
        assert_ne!(base, effect_question(&table(2.0), &query(0.0), options));
        assert_ne!(base, effect_question(&table(1.0), &query(0.5), options));
        let non_separable =
            CrossWorldOptions { mechanism: NestedOutcomeMechanism::NonSeparableBasis, ..options };
        assert_ne!(base, effect_question(&table(1.0), &query(0.0), non_separable));
        let interval = CrossWorldOptions { interval_requested: true, ..options };
        assert_ne!(base, effect_question(&table(1.0), &query(0.0), interval));
    }
}
