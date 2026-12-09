//! Retain a fitted mechanism so every attribution and simulation route reuses it.
//!
//! The retained route is the compiled one: the fit is made once under the identities the source
//! study publishes, and any attribution or simulation target then runs on it only when the
//! observation, data snapshot, graph and mechanism program are the retained ones. A retained
//! model is a [`PyFittedGcm`] whose compiled routes admit the fit through those checks.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::{Arc, Mutex};

use antecedent::analysis::mechanism_reuse::retain_fitted_mechanism;
use antecedent::data::TableView;
use antecedent::query::{CausalQuery, SimulateQuery, SimulationTarget};
use antecedent::{InferenceMode, Study};
use pyo3::prelude::*;

use crate::compiled_route_api::ModelSource;
use crate::gcm_api::PyFittedGcm;
use crate::{detach_catch, py_err, py_execution_context};

/// The study whose identities a fit is retained under: the unit-effect simulation `target`
/// states on the rows, graph and program of `source`.
fn source_study(source: &ModelSource, target: SimulationTarget) -> PyResult<Study> {
    let builder = Study::tabular((*source.data).clone());
    let builder = match &source.accepted {
        Some(accepted) => builder.graph(accepted.clone()),
        None => builder.graph(source.dag.clone()),
    };
    builder
        .query(CausalQuery::Simulate(SimulateQuery::new(target)))
        .mechanisms(source.program.clone())
        .inference(InferenceMode::Frequentist)
        .build()
        .map_err(py_err)
}

fn handle_of(
    model: &PyFittedGcm,
    retained: Option<Arc<antecedent::analysis::mechanism_reuse::RetainedFittedMechanism>>,
    data: Arc<antecedent::prelude::TabularData>,
) -> PyFittedGcm {
    PyFittedGcm {
        inner: Arc::clone(&model.inner),
        names: Arc::clone(&model.names),
        data,
        program: Arc::clone(&model.program),
        accepted: model.accepted.clone(),
        last_route: Arc::new(Mutex::new(None)),
        lineage: model.lineage.clone(),
        retained,
    }
}

/// Retain `fitted` under the identities of the unit-effect simulation of `treatment` on
/// `outcome`; the returned model runs every compiled route on that fit.
#[pyfunction]
#[pyo3(signature = (fitted, treatment, outcome, active, control, *, seed=0, threads=None))]
#[allow(clippy::too_many_arguments)]
fn retain_mechanism(
    py: Python<'_>,
    fitted: &PyFittedGcm,
    treatment: String,
    outcome: String,
    active: f64,
    control: f64,
    seed: u64,
    threads: Option<u32>,
) -> PyResult<PyFittedGcm> {
    crate::require_finite([("active", active), ("control", control)])?;
    let source = fitted.source();
    let data = Arc::clone(&fitted.data);
    let retained = detach_catch(py, move || {
        let ctx = py_execution_context(seed, crate::resolve_user_threads(threads));
        let target = SimulationTarget::UnitEffects {
            treatment: source.data.schema().id_of(&treatment).map_err(py_err)?,
            outcome: source.data.schema().id_of(&outcome).map_err(py_err)?,
            active,
            control,
        };
        let prepared = source_study(&source, target)?.prepare(&ctx).map_err(py_err)?;
        retain_fitted_mechanism(&prepared).map(Arc::new).map_err(py_err)
    })?;
    Ok(handle_of(fitted, Some(retained), data))
}

/// The retained fit of `fitted` placed on other rows of the same variables. Its routes refuse
/// with the identity (observation or data snapshot) that is no longer the retained one.
#[pyfunction]
fn rebind_retained(
    fitted: &PyFittedGcm,
    names: Vec<String>,
    columns: Vec<Bound<'_, PyAny>>,
) -> PyResult<PyFittedGcm> {
    if fitted.retained.is_none() {
        return Err(crate::value_err("only a retained model is rebound; call retain first"));
    }
    let data = Arc::new(crate::tabular_from_py_columns(names, columns)?);
    Ok(handle_of(fitted, fitted.retained.clone(), data))
}

#[pymethods]
impl PyFittedGcm {
    /// Hex digest of the observation identity the fit was retained under; `None` unretained.
    #[getter]
    fn retained_observation(&self) -> Option<String> {
        self.retained.as_ref().map(|retained| retained.observation().to_hex())
    }

    /// Hex digest of the data snapshot the fit was retained under; `None` unretained.
    #[getter]
    fn retained_data_snapshot(&self) -> Option<String> {
        self.retained.as_ref().map(|retained| retained.data_snapshot().to_hex())
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(retain_mechanism, m)?)?;
    m.add_function(wrap_pyfunction!(rebind_retained, m)?)
}
