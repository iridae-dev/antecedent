//! Python bridge for the mixed-frequency nowcast and its reconciliation.
//!
//! Python states the declaration (a state-space model with declared parameters, latent series,
//! observed series with their window aggregates and values, targets, scope and an optional
//! reconciliation over a declared structure); the compilation, the filter, the predictive law,
//! its identity, the artifact and every refusal are Rust's. A refusal comes back as structured
//! JSON for the Python layer to raise as a typed exception. Nothing is estimated here: the
//! parameters are declared.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::Study;
use antecedent::analysis::evidence_ledger::RollingErrorOrigin;
use antecedent::analysis::law_plan::{
    DecisionLawBinding, LawDecisionDeclaration, LawPlan, LawPlanNode, LawPlanOperation,
    LawPlanResult, consume_law_plan_artifact,
};
use antecedent::analysis::nowcast::{
    ErrorCovarianceDeclaration, LatentSeries, NowcastDeclaration, NowcastRefusal, NowcastResult,
    NowcastScope, NowcastTarget, ObservedSeries, Reconciliation, ReconciliationDeclaration,
    StateSpaceDeclaration, StructureRow, StructureTerm, TargetTerm, WindowKind, consume_in,
    consume_with_identity_in, reconcile_law, reconcile_nowcast, reconcile_rolling_nowcast,
};
use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use serde_json::{Map, Value as Json, json};

use crate::evidence_ledger_api::{EvidenceLedgerHandle, declaration_json, source_id};
use crate::measurement_api::measurement_value;
use crate::measurement_model_api::{
    flag, index, list, member, object, real, reals, text, texts, unsigned,
};
use crate::observation_query_api::refusals_json;
use crate::transport_common::execution_context;

/// The typed `nowcast.resource_limit` refusal for declaration text the active execution cannot
/// admit; entries that return a refusal check it before they parse.
fn oversize(text: &str) -> Option<String> {
    crate::bridge::oversize_refusal(
        text.len(),
        "nowcast",
        antecedent::reason::reason_details::nowcast::RESOURCE_LIMIT,
    )
}

/// Read a declaration's JSON text, bounded by the execution's ceiling.
fn parse(text: &str, what: &str) -> PyResult<Json> {
    crate::bridge::from_str_bounded(crate::bridge::admit_text(text)?)
        .map_err(|error| crate::value_err(format!("invalid {what} declaration: {error}")))
}

type Refused<T> = (Option<T>, Option<String>);
type DrawArray = Py<PyArray1<f64>>;
type Produced = (String, Py<PyBytes>);

fn refused<T>(refusal: &NowcastRefusal) -> Refused<T> {
    (None, Some(refusals_json(refusal.code(), &refusal.refusals)))
}

// ---------------------------------------------------------------- parsing

fn window_kind(map: &Map<String, Json>, key: &str) -> PyResult<WindowKind> {
    match text(map, key)?.as_str() {
        "sum" => Ok(WindowKind::Sum),
        "mean" => Ok(WindowKind::Mean),
        "end_of_window" => Ok(WindowKind::EndOfWindow),
        other => Err(crate::value_err(format!("unknown window kind `{other}`"))),
    }
}

fn optional_reals(map: &Map<String, Json>, key: &str) -> PyResult<Vec<Option<f64>>> {
    list(map, key)?
        .iter()
        .map(|value| match value {
            Json::Null => Ok(None),
            other => other
                .as_f64()
                .map(Some)
                .ok_or_else(|| crate::value_err(format!("`{key}` holds a non-number"))),
        })
        .collect()
}

fn parse_model(value: &Json) -> PyResult<StateSpaceDeclaration> {
    let map = object(value, "state-space model")?;
    Ok(StateSpaceDeclaration {
        n_states: index(map, "n_states")?,
        n_shocks: index(map, "n_shocks")?,
        transition: reals(map, "transition")?,
        disturbance_loading: reals(map, "disturbance_loading")?,
        state_cov: reals(map, "state_cov")?,
        initial_mean: reals(map, "initial_mean")?,
        initial_cov: reals(map, "initial_cov")?,
        state_input: reals(map, "state_input")?,
    })
}

fn parse_latent(value: &Json) -> PyResult<LatentSeries> {
    let map = object(value, "latent series")?;
    Ok(LatentSeries { name: text(map, "name")?, loading: reals(map, "loading")? })
}

fn parse_observed(value: &Json) -> PyResult<ObservedSeries> {
    let map = object(value, "observed series")?;
    Ok(ObservedSeries {
        name: text(map, "name")?,
        latent: text(map, "latent")?,
        kind: window_kind(map, "kind")?,
        length: index(map, "length")?,
        stride: index(map, "stride")?,
        offset: index(map, "offset")?,
        allow_incomplete_trailing: flag(map, "allow_incomplete_trailing")?,
        variance: real(map, "variance")?,
        values: optional_reals(map, "values")?,
    })
}

fn parse_target(value: &Json) -> PyResult<NowcastTarget> {
    let map = object(value, "target")?;
    match text(map, "kind")?.as_str() {
        "window" => Ok(NowcastTarget::Window {
            name: text(map, "name")?,
            latent: text(map, "latent")?,
            kind: window_kind(map, "window_kind")?,
            start: index(map, "start")?,
            length: index(map, "length")?,
        }),
        "weighted" => {
            let terms = list(map, "terms")?
                .iter()
                .map(|term| {
                    let term = object(term, "target term")?;
                    Ok(TargetTerm {
                        latent: text(term, "latent")?,
                        period: index(term, "period")?,
                        weight: real(term, "weight")?,
                    })
                })
                .collect::<PyResult<Vec<_>>>()?;
            Ok(NowcastTarget::Weighted { name: text(map, "name")?, terms })
        }
        other => Err(crate::value_err(format!("unknown target kind `{other}`"))),
    }
}

fn parse_scope(value: &Json) -> PyResult<NowcastScope> {
    let map = object(value, "scope")?;
    Ok(NowcastScope {
        population: text(map, "population")?,
        regime: text(map, "regime")?,
        units: text(map, "units")?,
        intervention: text(map, "intervention")?,
        evidence: texts(map, "evidence")?,
    })
}

pub(crate) fn parse_reconciliation(value: &Json) -> PyResult<ReconciliationDeclaration> {
    let map = object(value, "reconciliation")?;
    let covariance = {
        let inner = object(member(map, "covariance")?, "error covariance")?;
        match text(inner, "kind")?.as_str() {
            "identity" => ErrorCovarianceDeclaration::Identity,
            "variance_scaling" => ErrorCovarianceDeclaration::VarianceScaling {
                variances: reals(inner, "variances")?,
            },
            "shrinkage" => ErrorCovarianceDeclaration::Shrinkage {
                names: texts(inner, "names")?,
                rows: index(inner, "rows")?,
                data: reals(inner, "data")?,
            },
            other => {
                return Err(crate::value_err(format!("unknown error covariance kind `{other}`")));
            }
        }
    };
    let aggregates = list(map, "aggregates")?
        .iter()
        .map(|row| {
            let row = object(row, "structure row")?;
            let terms = list(row, "terms")?
                .iter()
                .map(|term| {
                    let term = object(term, "structure term")?;
                    Ok(StructureTerm {
                        bottom: text(term, "bottom")?,
                        weight: real(term, "weight")?,
                    })
                })
                .collect::<PyResult<Vec<_>>>()?;
            Ok(StructureRow { name: text(row, "name")?, terms })
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(ReconciliationDeclaration {
        bottom: texts(map, "bottom")?,
        aggregates,
        covariance,
        draws: index(map, "draws")?,
        seed: unsigned(map, "seed")?,
    })
}

fn parse_declaration(value: &Json) -> PyResult<NowcastDeclaration> {
    let map = object(value, "nowcast declaration")?;
    Ok(NowcastDeclaration {
        model: parse_model(member(map, "model")?)?,
        clock: index(map, "clock")?,
        latent: list(map, "latent")?.iter().map(parse_latent).collect::<PyResult<_>>()?,
        observed: list(map, "observed")?.iter().map(parse_observed).collect::<PyResult<_>>()?,
        targets: list(map, "targets")?.iter().map(parse_target).collect::<PyResult<_>>()?,
        scope: parse_scope(member(map, "scope")?)?,
        smooth: flag(map, "smooth")?,
        reconciliation: match map.get("reconciliation") {
            None | Some(Json::Null) => None,
            Some(plan) => Some(parse_reconciliation(plan)?),
        },
    })
}

// ---------------------------------------------------------------- results

fn rows(flat: &[f64], width: usize) -> Vec<Vec<f64>> {
    flat.chunks(width.max(1)).map(<[f64]>::to_vec).collect()
}

fn reconciliation_json(reconciliation: &Reconciliation) -> Json {
    let wire = reconciliation.to_wire();
    let mut value = json!({
        "row_names": wire.row_names,
        "bottom_names": wire.bottom_names,
        "estimator": wire.estimator,
        "lambda": wire.lambda_bits.map(f64::from_bits),
        "raw_lambda": wire.raw_lambda_bits.map(f64::from_bits),
        "n_error_rows": wire.n_error_rows,
        "structure_identity": wire.structure_identity,
        "source_law_identity": wire.source_law_identity,
        "base_law_identity": wire.base_law_identity,
        "law_identity": wire.law_identity,
        "content_digest": wire.content_digest,
        "n_draws": wire.n_draws,
        "seed": wire.seed,
        "projection_residual": f64::from_bits(wire.projection_residual_bits),
        "projection_tolerance": f64::from_bits(wire.projection_tolerance_bits),
        "max_violation": f64::from_bits(wire.max_violation_bits),
        "max_tolerance_ratio": f64::from_bits(wire.max_tolerance_ratio_bits),
        "measurement": measurement_value(&reconciliation.measurement()),
    });
    if let Some(source) = reconciliation.rolling_error_source() {
        value["rolling_error_source"] = json!(source.to_hex());
    }
    value
}

fn result_json(result: &NowcastResult) -> Json {
    let dimension = result.names().len();
    json!({
        "plan_identity": result.plan_identity().to_hex(),
        "names": result.names(),
        "mean": result.mean(),
        "covariance": rows(result.covariance(), dimension),
        "law_identity": result.law_identity().to_hex(),
        "declaration_digest": result.declaration().declaration().to_hex(),
        "log_likelihood": result.log_likelihood(),
        "n_used": result.n_used(),
        "n_zero_information": result.n_zero_information(),
        "n_missing": result.n_missing(),
        "inconsistent": result.inconsistent_scalars().iter().map(|scalar| json!({
            "row": scalar.row,
            "period": scalar.period,
            "residual": scalar.residual,
        })).collect::<Vec<_>>(),
        "horizon": result.horizon(),
        "n_states": result.n_states(),
        "filtered_means": rows(result.filtered_means(), result.n_states()),
        "smoothed_means": result.smoothed_means().map(|m| rows(m, result.n_states())),
        "reconciliation": result.reconciliation().map(reconciliation_json),
        "measurement": measurement_value(&result.measurement()),
    })
}

// ---------------------------------------------------------------- entry points

type Computed = Result<(String, Vec<u8>), NowcastRefusal>;

fn produce(py: Python<'_>, outcome: Computed) -> Refused<Produced> {
    match outcome {
        Ok((json, bytes)) => (Some((json, PyBytes::new(py, &bytes).unbind())), None),
        Err(refusal) => refused(&refusal),
    }
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedNowcast {
    plan: antecedent::analysis::nowcast::PreparedNowcast,
}

fn execute_plan(
    plan: &antecedent::analysis::nowcast::PreparedNowcast,
    ctx: &antecedent::prelude::ExecutionContext,
) -> Computed {
    let result = plan.execute(ctx)?;
    let bytes = result.export()?;
    Ok((result_json(&result).to_string(), bytes))
}

#[pymethods]
impl PreparedNowcast {
    #[getter]
    fn plan_identity(&self) -> String {
        self.plan.plan_identity().to_hex()
    }

    #[pyo3(signature = (*, cancel=None, memory_limit_bytes=None))]
    fn run(
        &self,
        py: Python<'_>,
        cancel: Option<crate::PyCancellationToken>,
        memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
    ) -> PyResult<Refused<Produced>> {
        let limit = memory_limit_bytes.map(crate::bridge::Limit::get);
        let outcome = crate::detach_catch(py, || {
            let ctx = execution_context(0, limit, cancel);
            Ok(execute_plan(&self.plan, &ctx))
        })?;
        Ok(produce(py, outcome))
    }
}

#[pyfunction]
#[pyo3(signature = (declaration_json, *, cancel=None, memory_limit_bytes=None))]
fn nowcast_prepare(
    py: Python<'_>,
    declaration_json: &str,
    cancel: Option<crate::PyCancellationToken>,
    memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
) -> PyResult<Refused<PreparedNowcast>> {
    if let Some(refusal) = oversize(declaration_json) {
        return Ok((None, Some(refusal)));
    }
    let declaration = parse_declaration(&parse(declaration_json, "nowcast declaration")?)?;
    let limit = memory_limit_bytes.map(crate::bridge::Limit::get);
    let outcome = crate::detach_catch(py, move || {
        let ctx = execution_context(0, limit, cancel);
        Ok(Study::prepare_nowcast(&declaration, &ctx))
    })?;
    Ok(match outcome {
        Ok(plan) => (Some(PreparedNowcast { plan }), None),
        Err(error) => refused(&error),
    })
}

/// The only constructor verifies the artifact and replays its declaration.
#[pyclass(frozen, module = "antecedent._native")]
struct PreparedForecast {
    result: std::sync::Arc<NowcastResult>,
}

#[pyfunction]
#[pyo3(signature = (artifact, *, cancel=None, memory_limit_bytes=None))]
fn forecast_prepare(
    py: Python<'_>,
    artifact: &[u8],
    cancel: Option<crate::PyCancellationToken>,
    memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
) -> PyResult<Refused<PreparedForecast>> {
    let limit = memory_limit_bytes.map(crate::bridge::Limit::get);
    let outcome = crate::detach_catch(py, move || {
        let ctx = execution_context(0, limit, cancel);
        Ok(consume_in(artifact, &ctx))
    })?;
    Ok(match outcome {
        Ok(result) => (Some(PreparedForecast { result: std::sync::Arc::new(result) }), None),
        Err(error) => refused(&error),
    })
}

enum ForecastInput {
    Artifact(Vec<u8>),
    Retained(std::sync::Arc<NowcastResult>),
}

impl ForecastInput {
    fn read(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(handle) = value.cast::<PreparedForecast>() {
            return Ok(Self::Retained(std::sync::Arc::clone(&handle.get().result)));
        }
        Ok(Self::Artifact(value.extract::<&[u8]>()?.to_vec()))
    }

    fn apply<T>(
        self,
        ctx: &antecedent::prelude::ExecutionContext,
        run: impl FnOnce(&NowcastResult) -> Result<T, NowcastRefusal>,
    ) -> Result<T, NowcastRefusal> {
        match self {
            Self::Artifact(bytes) => run(&consume_in(&bytes, ctx)?),
            Self::Retained(result) => run(&result),
        }
    }
}

/// Compile and run a nowcast declaration: `((result json, artifact bytes), refusal json)`.
#[pyfunction]
#[pyo3(signature = (declaration_json, *, cancel=None, memory_limit_bytes=None))]
fn nowcast_run(
    py: Python<'_>,
    declaration_json: &str,
    cancel: Option<crate::PyCancellationToken>,
    memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
) -> PyResult<Refused<Produced>> {
    if let Some(refusal) = oversize(declaration_json) {
        return Ok((None, Some(refusal)));
    }
    let declaration = parse_declaration(&parse(declaration_json, "nowcast declaration")?)?;
    let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
    let outcome = crate::detach_catch(py, move || {
        let ctx = execution_context(0, memory_limit_bytes, cancel);
        let computed: Computed = Study::prepare_nowcast(&declaration, &ctx)
            .and_then(|prepared| execute_plan(&prepared, &ctx));
        Ok(computed)
    })?;
    Ok(produce(py, outcome))
}

/// Independently consume a nowcast artifact: seal, recompile, identity and replay to equal bits.
#[pyfunction]
#[pyo3(signature = (artifact, expected_identity=None, *, cancel=None, memory_limit_bytes=None))]
fn nowcast_consume(
    py: Python<'_>,
    artifact: &[u8],
    expected_identity: Option<&str>,
    cancel: Option<crate::PyCancellationToken>,
    memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
) -> PyResult<Refused<String>> {
    let bytes = artifact.to_vec();
    let expected = expected_identity.map(str::to_owned);
    let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
    let outcome = crate::detach_catch(py, move || {
        let ctx = execution_context(0, memory_limit_bytes, cancel);
        let consumed = match &expected {
            Some(identity) => consume_with_identity_in(&bytes, identity, &ctx),
            None => consume_in(&bytes, &ctx),
        };
        Ok(consumed.map(|result| result_json(&result).to_string()))
    })?;
    Ok(match outcome {
        Ok(json) => (Some(json), None),
        Err(refusal) => refused(&refusal),
    })
}

fn draw_array(py: Python<'_>, result: &Reconciliation) -> (DrawArray, usize) {
    let draws = result.draws();
    (PyArray1::from_slice(py, draws.values()).unbind(), draws.dimension())
}

/// `n_draws` joint draws of the targets under a draw-index alignment: `((flat draws, width),
/// refusal json)`. Draw `i` depends only on `(seed, i)`.
#[pyfunction]
#[pyo3(signature = (artifact, n_draws, seed, *, cancel=None, memory_limit_bytes=None))]
fn nowcast_draws(
    py: Python<'_>,
    artifact: &Bound<'_, PyAny>,
    n_draws: usize,
    seed: u64,
    cancel: Option<crate::PyCancellationToken>,
    memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
) -> PyResult<Refused<(DrawArray, usize)>> {
    let source = ForecastInput::read(artifact)?;
    let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
    let outcome = crate::detach_catch(py, move || {
        let ctx = execution_context(0, memory_limit_bytes, cancel);
        let drawn = source.apply(&ctx, |result| result.draws(n_draws, seed, &ctx));
        Ok(drawn)
    })?;
    Ok(match outcome {
        Ok(drawn) => {
            (Some((PyArray1::from_slice(py, drawn.values()).unbind(), drawn.dimension())), None)
        }
        Err(refusal) => refused(&refusal),
    })
}

/// The reconciled draws at every level (aggregates, then bottom series) of a result that
/// declared a reconciliation: `((flat draws, width), refusal json)`.
#[pyfunction]
#[pyo3(signature = (artifact, *, cancel=None, memory_limit_bytes=None))]
fn nowcast_reconciled_draws(
    py: Python<'_>,
    artifact: &[u8],
    cancel: Option<crate::PyCancellationToken>,
    memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
) -> PyResult<Refused<(DrawArray, usize)>> {
    let bytes = artifact.to_vec();
    let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
    let outcome = crate::detach_catch(py, move || {
        let ctx = execution_context(0, memory_limit_bytes, cancel);
        Ok(consume_in(&bytes, &ctx))
    })?;
    match outcome {
        Ok(result) => {
            let r = result
                .reconciliation()
                .ok_or_else(|| crate::value_err("the nowcast declared no reconciliation"))?;
            Ok((Some(draw_array(py, r)), None))
        }
        Err(refusal) => Ok(refused(&refusal)),
    }
}

/// Declare a source backed by one training and test pair for each error row.
#[pyfunction]
fn nowcast_rolling_error_source(
    plan_json: &str,
    label: &str,
    origins: Vec<(String, String)>,
) -> PyResult<Refused<String>> {
    if let Some(refusal) = oversize(plan_json) {
        return Ok((None, Some(refusal)));
    }
    let plan = parse_reconciliation(&parse(plan_json, "reconciliation")?)?;
    let origins = origins
        .into_iter()
        .map(|(training, test)| {
            Ok(RollingErrorOrigin { training: source_id(&training)?, test: source_id(&test)? })
        })
        .collect::<PyResult<_>>()?;
    Ok(match plan.covariance.rolling_error_source(label, origins) {
        Ok(source) => (Some(declaration_json(&source).to_string()), None),
        Err(refusal) => refused(&refusal),
    })
}

/// Keep the immutable Rust result until its report is requested. The NumPy
/// export is a separate buffer and never supplies bytes for the content digest.
/// Under an explicit memory limit or for large samples, emit the report eagerly
/// so the binding does not keep a second large sample alive.
#[pyclass(frozen, module = "antecedent._native")]
struct ReconciliationReport(ReportState);

enum ReportState {
    Ready(String),
    Pending(Box<Reconciliation>, std::sync::OnceLock<String>),
}

#[pymethods]
impl ReconciliationReport {
    fn read(&self, py: Python<'_>) -> String {
        match &self.0 {
            ReportState::Ready(json) => json.clone(),
            ReportState::Pending(result, json) => {
                py.detach(|| json.get_or_init(|| reconciliation_json(result).to_string()).clone())
            }
        }
    }
}

type ReconciliationExport = (ReconciliationReport, DrawArray, usize);

fn export_reconciliation(
    py: Python<'_>,
    outcome: Result<Reconciliation, NowcastRefusal>,
    limited: bool,
) -> Refused<ReconciliationExport> {
    let result = match outcome {
        Ok(result) => result,
        Err(refusal) => return refused(&refusal),
    };
    let bytes = std::mem::size_of_val(result.draws().values())
        .saturating_add(std::mem::size_of_val(result.bottom_draws().values()));
    let (values, width) = draw_array(py, &result);
    let report = if limited || bytes > 1024 * 1024 {
        let json = py.detach(|| reconciliation_json(&result).to_string());
        ReconciliationReport(ReportState::Ready(json))
    } else {
        ReconciliationReport(ReportState::Pending(Box::new(result), std::sync::OnceLock::new()))
    };
    (Some((report, values, width)), None)
}

/// Reconcile the predictive law of an artifact's result over a declared structure after the
/// fact: `((native report, flat draws, width), refusal json)`.
#[pyfunction]
#[pyo3(signature = (artifact, plan_json, ledger=None, rolling_errors=None, *, cancel=None, memory_limit_bytes=None))]
fn nowcast_reconcile(
    py: Python<'_>,
    artifact: &Bound<'_, PyAny>,
    plan_json: &str,
    ledger: Option<PyRef<'_, EvidenceLedgerHandle>>,
    rolling_errors: Option<&str>,
    cancel: Option<crate::PyCancellationToken>,
    memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
) -> PyResult<Refused<ReconciliationExport>> {
    if let Some(refusal) = oversize(plan_json) {
        return Ok((None, Some(refusal)));
    }
    let plan = parse_reconciliation(&parse(plan_json, "reconciliation")?)?;
    let rolling = match (ledger.as_deref(), rolling_errors) {
        (None, None) => None,
        (Some(ledger), Some(errors)) => Some((ledger.ledger(), source_id(errors)?)),
        _ => return Err(crate::value_err("supply the ledger and rolling error source together")),
    };
    let source = ForecastInput::read(artifact)?;
    let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
    let outcome = crate::detach_catch(py, move || {
        let ctx = execution_context(0, memory_limit_bytes, cancel);
        let reconciled = source.apply(&ctx, |result| match rolling {
            Some((ledger, errors)) => {
                reconcile_rolling_nowcast(result, &plan, ledger, errors, &ctx)
            }
            None => reconcile_nowcast(result, &plan, &ctx),
        });
        Ok(reconciled)
    })?;
    Ok(export_reconciliation(py, outcome, memory_limit_bytes.is_some()))
}

/// Reconcile the predictive law carried by a nowcast artifact through [`reconcile_law`].
#[pyfunction]
#[pyo3(signature = (artifact, plan_json, *, cancel=None, memory_limit_bytes=None))]
fn nowcast_reconcile_law(
    py: Python<'_>,
    artifact: &Bound<'_, PyAny>,
    plan_json: &str,
    cancel: Option<crate::PyCancellationToken>,
    memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
) -> PyResult<Refused<ReconciliationExport>> {
    if let Some(refusal) = oversize(plan_json) {
        return Ok((None, Some(refusal)));
    }
    let plan = parse_reconciliation(&parse(plan_json, "reconciliation")?)?;
    let source = ForecastInput::read(artifact)?;
    let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
    let outcome = crate::detach_catch(py, move || {
        let ctx = execution_context(0, memory_limit_bytes, cancel);
        let reconciled = source.apply(&ctx, |result| {
            let law = result.law();
            reconcile_law(&law, result.declaration(), result.names(), &plan, &ctx)
        });
        Ok(reconciled)
    })?;
    Ok(export_reconciliation(py, outcome, memory_limit_bytes.is_some()))
}

fn parse_law_plan(value: &Json) -> PyResult<LawPlan> {
    let graph = object(value, "law plan")?;
    let nodes = list(graph, "nodes")?
        .iter()
        .map(|value| {
            let node = object(value, "law plan node")?;
            let declaration = member(node, "declaration")?;
            let operation = match text(node, "operation")?.as_str() {
                "nowcast" => LawPlanOperation::Nowcast {
                    declaration: Box::new(parse_declaration(declaration)?),
                },
                "reconcile" => LawPlanOperation::Reconcile {
                    input: text(node, "input")?,
                    declaration: parse_reconciliation(declaration)?,
                },
                "decide" => LawPlanOperation::Decide {
                    inputs: texts(node, "inputs")?,
                    declaration: Box::new(parse_decision(declaration)?),
                },
                other => {
                    return Err(crate::value_err(format!("unknown law plan operation `{other}`")));
                }
            };
            Ok(LawPlanNode { id: text(node, "id")?, operation })
        })
        .collect::<PyResult<_>>()?;
    Ok(LawPlan { nodes, output: text(graph, "output")? })
}

fn law_plan_json(result: &LawPlanResult) -> String {
    let nodes: Vec<_> = result
        .nodes()
        .iter()
        .map(|node| {
            let declared = node.law();
            let law = declared.law();
            let mut wire = json!({
                "id": node.id(),
                "names": node.names(),
                "unit": node.unit(),
                "identity": declared.identity().to_hex(),
                "content_digest": declared.content_digest().to_hex(),
            });
            if let Some(draws) = law.as_draws() {
                wire["draws"] = json!(rows(draws.values(), node.names().len()));
            } else {
                wire["mean"] = json!(law.mean().ok());
                wire["covariance"] =
                    json!(law.covariance().ok().map(|value| rows(&value, node.names().len())));
            }
            wire
        })
        .collect();
    let mut wire = json!({"identity": result.identity().to_hex(), "output": result.output().id(), "nodes": nodes});
    if let Some(decision) = result.decision() {
        wire["measurement"] = measurement_value(&decision.result().measurement());
        wire["decision_id"] = json!(decision.id());
    }
    wire.to_string()
}

/// The family kind the Python exporter wraps a decision contract under (`decision.py`).
const CONTRACT_KIND: &str = "decision_contract_v1";

fn parse_decision(value: &Json) -> PyResult<LawDecisionDeclaration> {
    let map = object(value, "decision")?;
    let contract = list(map, "contract")?
        .iter()
        .map(|byte| {
            byte.as_u64()
                .and_then(|value| u8::try_from(value).ok())
                .ok_or_else(|| crate::value_err("decision contract bytes must be unsigned bytes"))
        })
        .collect::<PyResult<Vec<u8>>>()?;
    let contract = crate::bridge::family_input(&contract, CONTRACT_KIND)?;
    let laws = list(map, "laws")?
        .iter()
        .map(|value| {
            let binding = object(value, "decision law")?;
            let quantities = list(binding, "quantities")?
                .iter()
                .map(|quantity| {
                    serde_json::from_value(quantity.clone()).map_err(|error| {
                        crate::value_err(format!("invalid decision quantity: {error}"))
                    })
                })
                .collect::<PyResult<_>>()?;
            let assumed_intervention_regimes = match binding.get("assumed_intervention_regimes") {
                None | Some(Json::Null) => None,
                Some(_) => Some(texts(binding, "assumed_intervention_regimes")?),
            };
            Ok(DecisionLawBinding { quantities, assumed_intervention_regimes })
        })
        .collect::<PyResult<_>>()?;
    Ok(LawDecisionDeclaration {
        contract,
        contract_identity: text(map, "contract_identity")?,
        laws,
        draws: usize::try_from(unsigned(map, "draws")?)
            .map_err(|_| crate::value_err("`draws` does not fit"))?,
        seed: unsigned(map, "seed")?,
    })
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedLawPlan {
    plan: antecedent::analysis::law_plan::CompiledLawPlan,
}

fn execute_law_plan(
    plan: &antecedent::analysis::law_plan::CompiledLawPlan,
    ctx: &antecedent::prelude::ExecutionContext,
) -> Computed {
    let result = plan.execute(ctx)?;
    let bytes = result.export()?;
    Ok((law_plan_json(&result), bytes))
}

#[pymethods]
impl PreparedLawPlan {
    #[pyo3(signature = (*, cancel=None, memory_limit_bytes=None))]
    fn run(
        &self,
        py: Python<'_>,
        cancel: Option<crate::PyCancellationToken>,
        memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
    ) -> PyResult<Refused<Produced>> {
        let limit = memory_limit_bytes.map(crate::bridge::Limit::get);
        let outcome = crate::detach_catch(py, || {
            let ctx = execution_context(0, limit, cancel);
            Ok(execute_law_plan(&self.plan, &ctx))
        })?;
        Ok(produce(py, outcome))
    }
}

#[pyfunction]
#[pyo3(signature = (declaration_json, *, cancel=None, memory_limit_bytes=None))]
fn law_plan_prepare(
    py: Python<'_>,
    declaration_json: &str,
    cancel: Option<crate::PyCancellationToken>,
    memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
) -> PyResult<Refused<PreparedLawPlan>> {
    if let Some(refusal) = oversize(declaration_json) {
        return Ok((None, Some(refusal)));
    }
    let graph = parse_law_plan(&parse(declaration_json, "law plan")?)?;
    let limit = memory_limit_bytes.map(crate::bridge::Limit::get);
    let outcome = crate::detach_catch(py, move || {
        let ctx = execution_context(0, limit, cancel);
        Ok(graph.compile(&ctx))
    })?;
    Ok(match outcome {
        Ok(plan) => (Some(PreparedLawPlan { plan }), None),
        Err(error) => refused(&error),
    })
}

/// Compile and execute one declared-law graph, returning one replay artifact.
#[pyfunction]
#[pyo3(signature = (declaration_json, *, cancel=None, memory_limit_bytes=None))]
fn law_plan_run(
    py: Python<'_>,
    declaration_json: &str,
    cancel: Option<crate::PyCancellationToken>,
    memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
) -> PyResult<Refused<Produced>> {
    if let Some(refusal) = oversize(declaration_json) {
        return Ok((None, Some(refusal)));
    }
    let plan = parse_law_plan(&parse(declaration_json, "law plan")?)?;
    let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
    let outcome = crate::detach_catch(py, move || {
        let ctx = execution_context(0, memory_limit_bytes, cancel);
        Ok(plan.compile(&ctx).and_then(|prepared| execute_law_plan(&prepared, &ctx)))
    })?;
    Ok(produce(py, outcome))
}

/// Recompile and replay the declared-law graph, checking each stored node commitment.
#[pyfunction]
#[pyo3(signature = (artifact, expected_identity=None, *, cancel=None, memory_limit_bytes=None))]
fn law_plan_consume(
    py: Python<'_>,
    artifact: &[u8],
    expected_identity: Option<&str>,
    cancel: Option<crate::PyCancellationToken>,
    memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
) -> PyResult<Refused<String>> {
    let expected =
        expected_identity.map(|hex| crate::digest::digest(hex, "expected_identity")).transpose()?;
    let bytes = artifact.to_vec();
    let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
    let outcome = crate::detach_catch(py, move || {
        let ctx = execution_context(0, memory_limit_bytes, cancel);
        Ok(consume_law_plan_artifact(&bytes, expected, &ctx).map(|result| law_plan_json(&result)))
    })?;
    Ok(match outcome {
        Ok(value) => (Some(value), None),
        Err(refusal) => refused(&refusal),
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PreparedLawPlan>()?;
    module.add_function(wrap_pyfunction!(law_plan_prepare, module)?)?;
    module.add_function(wrap_pyfunction!(law_plan_run, module)?)?;
    module.add_function(wrap_pyfunction!(law_plan_consume, module)?)?;
    module.add_class::<PreparedNowcast>()?;
    module.add_class::<PreparedForecast>()?;
    module.add_class::<ReconciliationReport>()?;
    module.add_function(wrap_pyfunction!(nowcast_prepare, module)?)?;
    module.add_function(wrap_pyfunction!(forecast_prepare, module)?)?;
    module.add_function(wrap_pyfunction!(nowcast_run, module)?)?;
    module.add_function(wrap_pyfunction!(nowcast_consume, module)?)?;
    module.add_function(wrap_pyfunction!(nowcast_draws, module)?)?;
    module.add_function(wrap_pyfunction!(nowcast_reconciled_draws, module)?)?;
    module.add_function(wrap_pyfunction!(nowcast_reconcile, module)?)?;
    module.add_function(wrap_pyfunction!(nowcast_reconcile_law, module)?)?;
    module.add_function(wrap_pyfunction!(nowcast_rolling_error_source, module)?)?;
    Ok(())
}
