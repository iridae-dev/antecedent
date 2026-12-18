//! Python bindings for the smoothed dose-response transport grid.
use crate::transport_common::{
    error, execution_context, frame_named_artifact, serialization_error,
    unframe_named_artifact_within,
};
use antecedent::estimate::{SmoothedDoseInput, SmoothedDoseOptions};
use antecedent::io::smoothed_dose_artifact::SmoothedDoseConsumeLimits;
use antecedent::prelude::VariableId;
use antecedent::query::SmoothedDoseTransportQuery;
use pyo3::{prelude::*, types::PyBytes};
use std::sync::Arc;

/// Magic prefix of a portable smoothed-dose artifact: the io crate's versioned CBOR
/// wire, framed with the variable names it was built under.
const PREFIX: &[u8] = b"ANTECEDENT-SMOOTHED-DOSE\x01";

/// Magic prefix of a portable smoothed-dose posterior artifact, framed like the point one.
const POSTERIOR_PREFIX: &[u8] = b"ANTECEDENT-SMOOTHED-DOSE-POSTERIOR\x01";

/// Fixed-bandwidth smoothed dose response at the declared grid, point only.
const SCOPE: &str = "smoothed_dose_response_transport_point_only";

fn value_error(e: impl std::fmt::Display) -> PyErr {
    crate::value_err(e.to_string())
}

/// Parse the rows; the sampling design is checked first so clustered or undeclared
/// designs refuse by name (`dose_response.non_iid_design`).
pub(crate) fn parse_input(
    data: &Bound<'_, PyAny>,
    names: &[String],
) -> PyResult<SmoothedDoseInput> {
    if data.hasattr("_buffers")? {
        return crate::transport_buffers::smoothed(data, names);
    }
    let wire: String = data.call_method1("_json", (names.to_vec(),))?.extract()?;
    let mut value: serde_json::Value = serde_json::from_str(&wire).map_err(serialization_error)?;
    let sampling =
        value.get("sampling").and_then(serde_json::Value::as_str).unwrap_or_default().to_owned();
    antecedent::declared::IidSampling::parse_smoothed_dose(&sampling).map_err(error)?;
    value["sampling"] = sampling.into();
    serde_json::from_value(value).map_err(value_error)
}

fn resolve(graph: &crate::graphs::Admg, name: &str) -> PyResult<VariableId> {
    graph
        .names
        .iter()
        .position(|n| n == name)
        .and_then(|i| u32::try_from(i).ok())
        .map(VariableId::from_raw)
        .ok_or_else(|| value_error(format!("unknown variable {name}")))
}

/// The query's frozen shape as Python passes it.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct QuerySpec {
    source: String,
    target: String,
    dose: String,
    outcome: String,
    grid: Vec<f64>,
    bandwidth: f64,
    dose_support: (f64, f64),
    kernel: String,
    density_provenance: String,
}

pub(crate) fn build(
    graph: &crate::graphs::Admg,
    selections: &[String],
    spec: &str,
) -> PyResult<(antecedent::graph::SelectionDiagram, SmoothedDoseTransportQuery)> {
    let spec: QuerySpec =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(spec)?).map_err(value_error)?;
    let kernel =
        antecedent::estimate::smoothed_dose::parse_smoothing_kernel(&spec.kernel).map_err(error)?;
    let query = SmoothedDoseTransportQuery {
        outcome: resolve(graph, &spec.outcome)?,
        dose: resolve(graph, &spec.dose)?,
        source_population: Arc::from(spec.source.as_str()),
        target_population: Arc::from(spec.target.as_str()),
        grid: Arc::from(spec.grid.as_slice()),
        bandwidth: spec.bandwidth,
        kernel,
        dose_support: spec.dose_support,
        density_provenance: Arc::from(spec.density_provenance.as_str()),
    };
    let diagram = antecedent::graph::SelectionDiagram::try_new(
        graph.admg.clone(),
        selections.iter().map(|s| resolve(graph, s)).collect::<PyResult<Vec<_>>>()?,
    )
    .map_err(error)?;
    Ok((diagram, query))
}

fn estimate_json(result: &antecedent::SmoothedDoseResult, names: &[String]) -> String {
    let wire = result.wire();
    serde_json::json!({
        "status": "available",
        "scope": SCOPE,
        "grid": wire.result.grid,
        "uncertainty": wire.result.uncertainty,
        "overlap": wire.result.overlap,
        "diagnostics": wire.result.diagnostics,
        "provenance": wire.result.provenance,
        "folds": {"count": wire.result.folds.count, "scheme": wire.result.folds.scheme},
        "options": wire.options,
        "sampling": wire.input.sampling,
        "certificate": wire.certificate,
        "query": wire.query,
        "seed": wire.seed,
        "premises_digest": wire.premises_digest,
        "data_digest": wire.data_digest,
        "evidence_digest": wire.evidence_digest,
        "execution_id": result.identity(),
        "variable_names": names,
    })
    .to_string()
}

fn posterior_json(
    result: &antecedent::analysis::SmoothedDosePosteriorResult,
    names: &[String],
) -> PyResult<String> {
    let wire = result.wire();
    serde_json::to_string(&serde_json::json!({
        "result": result.result(),
        "query": wire.query,
        "certificate": wire.certificate,
        "model": wire.model,
        "premises_digest": wire.premises_digest,
        "data_digest": wire.data_digest,
        "variable_names": names,
    }))
    .map_err(serialization_error)
}

#[pyclass(skip_from_py_object)]
#[doc(hidden)]
#[derive(Clone)]
struct PreparedSmoothedDoseNative {
    inner: antecedent::PreparedSmoothedDose,
    names: Vec<String>,
    last: Option<antecedent::SmoothedDoseResult>,
    seed: u64,
    memory_bytes: Option<u64>,
}

#[pymethods]
impl PreparedSmoothedDoseNative {
    #[pyo3(signature=(seed=None))]
    fn fork(&self, seed: Option<u64>) -> PyResult<Self> {
        let seed = seed.unwrap_or(self.seed);
        let ctx = execution_context(seed, self.memory_bytes, None);
        let inner = self.inner.with_seed(seed, &ctx).map_err(error)?;
        Ok(Self { inner, seed, last: None, ..self.clone() })
    }
    /// Cross-fit the nuisances on the retained rows and report the grid. The
    /// certificate derived at preparation is reused.
    #[pyo3(signature=(cancel=None))]
    fn estimate(
        &mut self,
        py: Python<'_>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<String> {
        let ctx = execution_context(self.seed, self.memory_bytes, cancel);
        let inner = self.inner.clone();
        let result = crate::detach_catch(py, move || inner.estimate(&ctx).map_err(error))?;
        let payload = estimate_json(&result, &self.names);
        self.last = Some(result);
        Ok(payload)
    }

    /// The unsupported Bayesian posterior of the same smoothed dose response, under the declared
    /// outcome model (`model` is its JSON): `(posterior json, framed artifact bytes)`.
    #[pyo3(signature=(model))]
    fn posterior(&self, py: Python<'_>, model: &str) -> PyResult<(String, Py<PyBytes>)> {
        let model: antecedent::io::smoothed_dose_posterior_artifact::SmoothedDosePosteriorModelWire =
            crate::bridge::from_str_bounded(crate::bridge::admit_text(model)?).map_err(value_error)?;
        let inner = self.inner.clone();
        // Built on the calling thread: the Execution's policy is thread-local.
        let ctx = execution_context(self.seed, self.memory_bytes, None);
        let result = crate::detach_catch(py, move || {
            inner.posterior_with_context(model, &ctx).map_err(error)
        })?;
        let payload = posterior_json(&result, &self.names)?;
        let framed =
            frame_named_artifact(POSTERIOR_PREFIX, &self.names, result.export().map_err(error)?)?;
        let container = crate::transport_common::export_framed(
            POSTERIOR_PREFIX,
            &serde_json::json!(result.wire().premises_digest),
            &framed,
        )?;
        Ok((payload, PyBytes::new(py, &container).unbind()))
    }

    /// The bootstrap interval per grid dose with its calibration slot, as JSON.
    #[pyo3(signature=(cancel=None))]
    fn interval(
        &self,
        py: Python<'_>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<String> {
        let ctx = execution_context(self.seed, self.memory_bytes, cancel);
        let inner = self.inner.clone();
        crate::detach_catch(py, move || {
            let run = inner.interval(&ctx).map_err(error)?;
            // The deprecated `calibration` key stays until 4.0; `measurement` replaces it.
            #[allow(deprecated)]
            let calibration = run.calibration();
            let doses: Vec<f64> = run.point().grid.iter().map(|point| point.dose).collect();
            let bands: Vec<Option<[f64; 2]>> =
                run.intervals().iter().map(|band| band.map(|(lo, hi)| [lo, hi])).collect();
            Ok(serde_json::json!({
                "doses": doses,
                "intervals": bands,
                "reason": run.uncertainty_reason(),
                "failure_reasons": run.failure_reasons(),
                "calibration": calibration,
                "measurement": crate::measurement_api::measurement_value(&run.measurement()),
            })
            .to_string())
        })
    }

    /// Replace the rows with a compatible snapshot; clears the last claim.
    #[pyo3(signature=(data,cancel=None))]
    fn bind_snapshot(
        &self,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Self> {
        let input = parse_input(data, &self.names)?;
        let ctx = execution_context(self.seed, self.memory_bytes, cancel);
        let inner = self.inner.clone();
        let inner = crate::detach_catch(py, move || inner.refresh(input, &ctx).map_err(error))?;
        Ok(Self { inner, last: None, ..self.clone() })
    }

    /// The last execution as a framed, independently consumable artifact.
    fn export(&self, py: Python<'_>) -> PyResult<Py<PyBytes>> {
        let result = self.last.as_ref().ok_or_else(|| {
            crate::refusal(
                antecedent::reason::reason_code!("not_executed"),
                "transport.no_execution_claim: estimate before exporting a smoothed dose artifact",
            )
        })?;
        let framed = frame_named_artifact(PREFIX, &self.names, result.export().map_err(error)?)?;
        let container = crate::transport_common::export_framed(
            PREFIX,
            &serde_json::json!(result.wire().premises_digest),
            &framed,
        )?;
        Ok(PyBytes::new(py, &container).unbind())
    }

    /// The estimator menu for the prepared graph, query and options.
    fn estimator_menu(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.estimator_menu()).map_err(serialization_error)
    }

    #[doc(hidden)]
    fn last_result(&self) -> PyResult<String> {
        let result = self.last.as_ref().ok_or_else(|| {
            crate::refusal(
                antecedent::reason::reason_code!("not_executed"),
                "transport.no_execution_claim: estimate before reading a result",
            )
        })?;
        Ok(estimate_json(result, &self.names))
    }
}

/// Prepare the certified smoothed dose-response transport grid.
#[pyfunction]
#[pyo3(signature=(graph, selections, query, data, options, target_name, *, seed=1, memory_bytes=None, cancel=None))]
#[allow(clippy::too_many_arguments)]
fn prepare_smoothed_dose(
    graph: &crate::graphs::Admg,
    selections: Vec<String>,
    query: &str,
    data: &Bound<'_, PyAny>,
    options: &str,
    target_name: &str,
    seed: u64,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<PreparedSmoothedDoseNative> {
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    target_name.parse::<antecedent::declared::SmoothedDoseTarget>().map_err(error)?;
    let (diagram, query) = build(graph, &selections, query)?;
    let input = parse_input(data, &graph.names)?;
    let options: SmoothedDoseOptions =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(options)?)
            .map_err(value_error)?;
    let ctx = execution_context(seed, memory_bytes, cancel);
    let inner = antecedent::StudyBuilder::smoothed_dose_transport(
        diagram,
        query,
        input,
        options,
        graph.names.clone(),
        &ctx,
    )
    .map_err(error)?;
    Ok(PreparedSmoothedDoseNative {
        inner,
        names: graph.names.clone(),
        last: None,
        seed,
        memory_bytes,
    })
}

/// The estimator menu for a graph, smoothed-dose query and optional options.
#[pyfunction]
#[doc(hidden)]
#[pyo3(signature=(graph, selections, query, options=None))]
fn smoothed_dose_estimator_menu(
    graph: &crate::graphs::Admg,
    selections: Vec<String>,
    query: &str,
    options: Option<&str>,
) -> PyResult<String> {
    let (diagram, query) = build(graph, &selections, query)?;
    let options: Option<SmoothedDoseOptions> =
        options.map(crate::bridge::from_str_bounded).transpose().map_err(value_error)?;
    let menu = antecedent::StudyBuilder::smoothed_dose_menu(&diagram, &query, options.as_ref())
        .map_err(error)?;
    serde_json::to_string(&menu).map_err(serialization_error)
}

/// Independently recheck a framed artifact: re-derive the certificate, recompute the
/// folds, re-predict from the stored fold models and replay the grid, under the row,
/// covariate and memory limits and the cancellation token.
#[pyfunction]
#[pyo3(signature=(artifact, *, max_rows=None, max_features=None, max_memory_bytes=None, cancel=None))]
fn consume_smoothed_dose(
    py: Python<'_>,
    artifact: &[u8],
    max_rows: Option<crate::bridge::Limit<usize>>,
    max_features: Option<crate::bridge::Limit<usize>>,
    max_memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<String> {
    let max_memory_bytes = max_memory_bytes.map(crate::bridge::Limit::get);
    let max_rows = max_rows.map(crate::bridge::Limit::get);
    let max_features = max_features.map(crate::bridge::Limit::get);
    let (names, bytes) =
        unframe_named_artifact_within(PREFIX, artifact, "smoothed dose", max_memory_bytes)?;
    let defaults = SmoothedDoseConsumeLimits::default();
    let limits = SmoothedDoseConsumeLimits {
        max_rows: max_rows.unwrap_or(defaults.max_rows),
        max_features: max_features.unwrap_or(defaults.max_features),
        max_memory_bytes: max_memory_bytes.unwrap_or(defaults.max_memory_bytes),
    };
    let ctx = execution_context(0, None, cancel);
    crate::detach_catch(py, move || {
        let result =
            antecedent::consume_smoothed_dose_artifact(&bytes, limits, &ctx).map_err(error)?;
        result.wire().check_variable_names(&names).map_err(error)?;
        Ok(estimate_json(&result, &names))
    })
}

/// Independently recheck a framed smoothed-dose posterior artifact: re-derive the certificate
/// from the stored graph and query, recompute the posterior from the stored rows and seed, and
/// accept only a bit-identical result. The replay runs under the caller's memory limit and
/// cancellation token, so a cancelled or over-budget replay is a reason-coded refusal.
#[pyfunction]
#[pyo3(signature=(artifact, *, max_rows=None, max_points=None, max_memory_bytes=None, cancel=None))]
fn consume_smoothed_dose_posterior(
    py: Python<'_>,
    artifact: &[u8],
    max_rows: Option<crate::bridge::Limit<usize>>,
    max_points: Option<crate::bridge::Limit<usize>>,
    max_memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<String> {
    let max_memory_bytes = max_memory_bytes.map(crate::bridge::Limit::get);
    let max_rows = max_rows.map(crate::bridge::Limit::get);
    let max_points = max_points.map(crate::bridge::Limit::get);
    let (names, bytes) = unframe_named_artifact_within(
        POSTERIOR_PREFIX,
        artifact,
        "smoothed dose posterior",
        max_memory_bytes,
    )?;
    let limits = antecedent::analysis::bayesian_posterior_row::PosteriorRowConsumeLimits {
        max_rows,
        max_points,
    };
    let ctx = execution_context(0, max_memory_bytes, cancel);
    crate::detach_catch(py, move || {
        let result = antecedent::analysis::consume_smoothed_dose_posterior_artifact_with_context(
            &bytes, limits, &ctx,
        )
        .map_err(error)?;
        if result.wire().variable_names != names {
            return Err(crate::refusal(
                antecedent::reason::reason_code!("invalid_argument"),
                "transport.names_mismatch: the artifact was built under other variable names",
            ));
        }
        posterior_json(&result, &names)
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PreparedSmoothedDoseNative>()?;
    module.add_function(wrap_pyfunction!(prepare_smoothed_dose, module)?)?;
    module.add_function(wrap_pyfunction!(smoothed_dose_estimator_menu, module)?)?;
    module.add_function(wrap_pyfunction!(consume_smoothed_dose, module)?)?;
    module.add_function(wrap_pyfunction!(consume_smoothed_dose_posterior, module)?)?;
    Ok(())
}
