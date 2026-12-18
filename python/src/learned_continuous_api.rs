//! Python bindings for learned continuous-outcome trial transport.
use crate::transport_common::{
    error, execution_context, frame_named_artifact, serialization_error, unframe_named_artifact,
};
use antecedent::estimate::{LearnedContinuousOptions, LearnerSpec, TrialAipwInput};
use antecedent::io::learned_continuous_artifact::LearnedContinuousConsumeLimits;
use antecedent::prelude::VariableId;
use antecedent::query::{
    ContinuousDomain, GridSpec, ResponseFunctional, ResponseQuery, TransportQuery,
};
use pyo3::{prelude::*, types::PyBytes};
use std::sync::Arc;

/// Magic prefix of a portable learned-continuous artifact: the io crate's versioned CBOR
/// wire, framed with the variable names it was built under.
const PREFIX: &[u8] = b"ANTECEDENT-LEARNED-CONTINUOUS\x01";

/// Population mean contrast of the certified binary treatment on a continuous outcome.
const SCOPE: &str = "learned_continuous_trial_transport";

fn value_error(e: impl std::fmt::Display) -> PyErr {
    crate::value_err(e.to_string())
}

/// Parse the rows; the sampling design is checked first so clustered or undeclared
/// designs refuse by name (`learned_transport.non_iid_design`).
fn parse_input(data: &Bound<'_, PyAny>, names: &[String]) -> PyResult<TrialAipwInput> {
    if data.hasattr("_buffers")? {
        return crate::transport_buffers::trial(data, names, true);
    }
    let wire: String = data.call_method1("_json", (names.to_vec(),))?.extract()?;
    let mut value: serde_json::Value = serde_json::from_str(&wire).map_err(serialization_error)?;
    let sampling =
        value.get("sampling").and_then(serde_json::Value::as_str).unwrap_or_default().to_owned();
    antecedent::declared::IidSampling::parse_learned_continuous(&sampling).map_err(error)?;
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

fn build(
    graph: &crate::graphs::Admg,
    selections: &[String],
    source: String,
    target: String,
    treatment: &str,
    outcome: &str,
) -> PyResult<(antecedent::graph::SelectionDiagram, TransportQuery)> {
    let treatment = resolve(graph, treatment)?;
    let response = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: resolve(graph, outcome)?,
        treatment: ContinuousDomain::new(treatment, GridSpec::Values(Arc::from([0.0, 1.0]))),
    });
    let query = TransportQuery::new(response, source, target, [treatment]);
    let diagram = antecedent::graph::SelectionDiagram::try_new(
        graph.admg.clone(),
        selections.iter().map(|s| resolve(graph, s)).collect::<PyResult<Vec<_>>>()?,
    )
    .map_err(error)?;
    Ok((diagram, query))
}

fn estimate_json(result: &antecedent::LearnedContinuousResult, names: &[String]) -> String {
    let wire = result.wire();
    serde_json::json!({
        "status": "available",
        "scope": SCOPE,
        "estimate": wire.result.estimate,
        "interval": wire.result.interval,
        "standard_error": wire.result.standard_error,
        "uncertainty": wire.result.uncertainty,
        "overlap": wire.result.overlap,
        "diagnostics": wire.result.diagnostics,
        "provenance": wire.result.provenance,
        "folds": {"count": wire.result.folds.count, "scheme": wire.result.folds.scheme},
        "options": wire.options,
        "sampling": wire.input.sampling,
        "certificate": wire.certificate,
        "seed": wire.seed,
        "premises_digest": wire.premises_digest,
        "data_digest": wire.data_digest,
        "evidence_digest": wire.evidence_digest,
        "execution_id": result.identity(),
        "variable_names": names,
    })
    .to_string()
}

#[pyclass(skip_from_py_object)]
#[doc(hidden)]
#[derive(Clone)]
struct PreparedLearnedContinuousNative {
    inner: antecedent::PreparedLearnedContinuous,
    names: Vec<String>,
    last: Option<antecedent::LearnedContinuousResult>,
    seed: u64,
    memory_bytes: Option<u64>,
}

#[pymethods]
impl PreparedLearnedContinuousNative {
    #[pyo3(signature=(seed=None))]
    fn fork(&self, seed: Option<u64>) -> PyResult<Self> {
        let seed = seed.unwrap_or(self.seed);
        let ctx = execution_context(seed, self.memory_bytes, None);
        let inner = self.inner.with_seed(seed, &ctx).map_err(error)?;
        Ok(Self { inner, seed, last: None, ..self.clone() })
    }
    /// Cross-fit every nuisance on the retained rows and report the point. The
    /// certificate derived at preparation is reused.
    #[pyo3(signature=(cancel=None))]
    fn estimate(
        slf: &Bound<'_, Self>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<String> {
        // Borrow only to snapshot and to store: the run itself holds no borrow.
        let (inner, ctx) = {
            let this = slf.borrow();
            (this.inner.clone(), execution_context(this.seed, this.memory_bytes, cancel))
        };
        let result = crate::detach_catch(slf.py(), move || inner.estimate(&ctx).map_err(error))?;
        let mut this = slf.borrow_mut();
        let payload = estimate_json(&result, &this.names);
        this.last = Some(result);
        Ok(payload)
    }

    /// Compute the design-specific analytic influence interval (bootstrap = 0).
    #[pyo3(signature=(cancel=None))]
    fn interval(
        slf: &Bound<'_, Self>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<String> {
        // Borrow only to snapshot and to store: the run itself holds no borrow.
        let (inner, ctx) = {
            let this = slf.borrow();
            (this.inner.clone(), execution_context(this.seed, this.memory_bytes, cancel))
        };
        let result = crate::detach_catch(slf.py(), move || inner.interval(&ctx).map_err(error))?;
        let mut this = slf.borrow_mut();
        let payload = estimate_json(&result, &this.names);
        this.last = Some(result);
        Ok(payload)
    }

    /// Whether the prepared options request a bootstrap interval.
    fn bootstrap_requested(&self) -> bool {
        self.inner.bootstrap_requested()
    }

    /// The joint outer-refit percentile-bootstrap interval with its calibration slot, as JSON.
    #[pyo3(signature=(cancel=None))]
    fn bootstrap_interval(
        &self,
        py: Python<'_>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<String> {
        let ctx = execution_context(self.seed, self.memory_bytes, cancel);
        let inner = self.inner.clone();
        crate::detach_catch(py, move || {
            let run = inner.bootstrap_interval(&ctx).map_err(error)?;
            // The deprecated `calibration` key stays until 4.0; `measurement` replaces it.
            #[allow(deprecated)]
            let calibration = run.calibration();
            Ok(serde_json::json!({
                "scope": SCOPE,
                "estimate": run.point().estimate,
                "interval": run.interval().map(|(lo, hi)| [lo, hi]),
                "reason": run.uncertainty_reason(),
                "replicates_ok": run.replicates().len(),
                "failures": run.point().failures,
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
                "transport.no_execution_claim: estimate before exporting a learned continuous artifact",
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

    /// The estimator menu for the prepared graph, query and learners.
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

/// Prepare the certified, learner-backed continuous-outcome mean contrast.
#[pyfunction]
#[pyo3(signature=(graph, selections, source, target, treatment, outcome, data, options, target_name, *, seed=1, memory_bytes=None, cancel=None))]
#[allow(clippy::too_many_arguments)]
fn prepare_learned_continuous(
    graph: &crate::graphs::Admg,
    selections: Vec<String>,
    source: String,
    target: String,
    treatment: String,
    outcome: String,
    data: &Bound<'_, PyAny>,
    options: String,
    target_name: String,
    seed: u64,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<PreparedLearnedContinuousNative> {
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    target_name.parse::<antecedent::declared::LearnedContinuousTarget>().map_err(error)?;
    let (diagram, query) = build(graph, &selections, source, target, &treatment, &outcome)?;
    let input = parse_input(data, &graph.names)?;
    let options: LearnedContinuousOptions =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(&options)?)
            .map_err(value_error)?;
    let ctx = execution_context(seed, memory_bytes, cancel);
    let inner = antecedent::StudyBuilder::learned_continuous_transport(
        diagram,
        query,
        input,
        options,
        graph.names.clone(),
        &ctx,
    )
    .map_err(error)?;
    Ok(PreparedLearnedContinuousNative {
        inner,
        names: graph.names.clone(),
        last: None,
        seed,
        memory_bytes,
    })
}

/// The estimator menu for a graph, query and optional learners: inspection only.
#[pyfunction]
#[doc(hidden)]
#[pyo3(signature=(graph, selections, source, target, treatment, outcome, learners=None))]
fn learned_continuous_estimator_menu(
    graph: &crate::graphs::Admg,
    selections: Vec<String>,
    source: String,
    target: String,
    treatment: String,
    outcome: String,
    learners: Option<String>,
) -> PyResult<String> {
    let (diagram, query) = build(graph, &selections, source, target, &treatment, &outcome)?;
    let learners = learners
        .map(|text| {
            #[derive(serde::Deserialize)]
            struct Learners {
                outcome: LearnerSpec,
                membership: LearnerSpec,
            }
            crate::bridge::from_str_bounded::<Learners>(crate::bridge::admit_text(&text)?)
                .map(|l| (l.outcome, l.membership))
                .map_err(value_error)
        })
        .transpose()?;
    let menu = antecedent::StudyBuilder::learned_continuous_menu(&diagram, &query, learners)
        .map_err(error)?;
    serde_json::to_string(&menu).map_err(serialization_error)
}

/// Independently recheck a framed artifact: re-derive the certificate, recompute the
/// folds, replay the point and diagnostics, and re-check the interval status.
#[pyfunction]
#[pyo3(signature=(artifact, *, max_rows=None, max_features=None))]
fn consume_learned_continuous(
    py: Python<'_>,
    artifact: &[u8],
    max_rows: Option<crate::bridge::Limit<usize>>,
    max_features: Option<crate::bridge::Limit<usize>>,
) -> PyResult<String> {
    let max_rows = max_rows.map(crate::bridge::Limit::get);
    let max_features = max_features.map(crate::bridge::Limit::get);
    let (names, bytes) = unframe_named_artifact(PREFIX, artifact, "learned continuous")?;
    let defaults = LearnedContinuousConsumeLimits::default();
    let limits = LearnedContinuousConsumeLimits {
        max_rows: max_rows.unwrap_or(defaults.max_rows),
        max_features: max_features.unwrap_or(defaults.max_features),
    };
    crate::detach_catch(py, move || {
        let result =
            antecedent::consume_learned_continuous_artifact(&bytes, limits).map_err(error)?;
        // The frame's names must be the mapping the verified identity binds.
        result.wire().check_variable_names(&names).map_err(error)?;
        Ok(estimate_json(&result, &names))
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PreparedLearnedContinuousNative>()?;
    module.add_function(wrap_pyfunction!(prepare_learned_continuous, module)?)?;
    module.add_function(wrap_pyfunction!(learned_continuous_estimator_menu, module)?)?;
    module.add_function(wrap_pyfunction!(consume_learned_continuous, module)?)?;
    Ok(())
}
