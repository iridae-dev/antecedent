//! Retain a fitted mechanism and evaluate another simulation on it.
//!
//! The retained route is the compiled one: the fit is made once under the identities the source
//! study publishes, and a second query runs on it only when its observation, data snapshot,
//! graph and mechanism program are the retained ones.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::analysis::mechanism_reuse::{
    RetainedFittedMechanism, evaluate_retained_mechanism, retain_fitted_mechanism,
};
use antecedent::query::{CausalQuery, SimulateQuery, SimulationTarget};
use antecedent::{InferenceMode, SimulationOutcome, Study};
use numpy::PyArray1;
use pyo3::prelude::*;

use crate::compiled_route_api::{ModelSource, outcome_mismatch};
use crate::gcm_api::PyFittedGcm;
use crate::{GcmIteResult, detach_catch, py_err, py_execution_context};

/// A fitted mechanism retained under the identities of the study that produced it.
#[pyclass(name = "RetainedMechanism")]
pub struct PyRetainedMechanism {
    inner: Arc<RetainedFittedMechanism>,
    source: ModelSource,
    n_assignments: usize,
}

/// The unit-effect simulation `target` states on the rows, graph and program of `source`.
fn study_of(source: &ModelSource, target: SimulationTarget) -> PyResult<Study> {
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

fn unit_effects_target(
    source: &ModelSource,
    treatment: &str,
    outcome: &str,
    active: f64,
    control: f64,
) -> PyResult<SimulationTarget> {
    crate::require_finite([("active", active), ("control", control)])?;
    Ok(SimulationTarget::UnitEffects {
        treatment: source.data.schema().id_of(treatment).map_err(py_err)?,
        outcome: source.data.schema().id_of(outcome).map_err(py_err)?,
        active,
        control,
    })
}

/// Fit `fitted`'s mechanisms once for the unit-effect simulation of `treatment` on `outcome`
/// and retain the fit under that study's identities.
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
) -> PyResult<PyRetainedMechanism> {
    let source = fitted.source();
    let n_assignments = fitted.inner.assignments.len();
    detach_catch(py, move || {
        let ctx = py_execution_context(seed, crate::resolve_user_threads(threads));
        let target = unit_effects_target(&source, &treatment, &outcome, active, control)?;
        let prepared = study_of(&source, target)?.prepare(&ctx).map_err(py_err)?;
        let inner = Arc::new(retain_fitted_mechanism(&prepared).map_err(py_err)?);
        Ok(PyRetainedMechanism { inner, source, n_assignments })
    })
}

#[pymethods]
impl PyRetainedMechanism {
    /// Hex digest of the observation identity the fit was retained under.
    #[getter]
    fn observation(&self) -> String {
        self.inner.observation().to_hex()
    }

    /// Hex digest of the data snapshot the fit was retained under.
    #[getter]
    fn data_snapshot(&self) -> String {
        self.inner.data_snapshot().to_hex()
    }

    /// Run the unit-effect simulation of `treatment` on `outcome` on the retained fit.
    ///
    /// Refuses with a conflict naming the identity (observation, data snapshot, graph or
    /// mechanism program) that is not the retained one.
    #[pyo3(signature = (treatment, outcome, active, control, *, seed=0, threads=None))]
    fn evaluate(
        &self,
        py: Python<'_>,
        treatment: String,
        outcome: String,
        active: f64,
        control: f64,
        seed: u64,
        threads: Option<u32>,
    ) -> PyResult<GcmIteResult> {
        let source = self.source.clone();
        let retained = Arc::clone(&self.inner);
        let n_assignments = self.n_assignments;
        let (mean_ite, noise_inference, unit_effects) = detach_catch(py, move || {
            let ctx = py_execution_context(seed, crate::resolve_user_threads(threads));
            let target = unit_effects_target(&source, &treatment, &outcome, active, control)?;
            let study = study_of(&source, target)?;
            let result = evaluate_retained_mechanism(&retained, &study, &ctx).map_err(py_err)?;
            let payload = result.simulation().ok_or_else(outcome_mismatch)?;
            let SimulationOutcome::UnitEffects(ite) = &payload.outcome else {
                return Err(outcome_mismatch());
            };
            Ok::<_, PyErr>((
                ite.mean_ite,
                format!("{:?}", ite.noise_inference),
                ite.unit_effects.as_ref().to_vec(),
            ))
        })?;
        Ok(GcmIteResult {
            mean_ite,
            n_units: unit_effects.len(),
            noise_inference,
            n_assignments,
            unit_effects: PyArray1::from_vec(py, unit_effects).unbind(),
            route: None,
        })
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRetainedMechanism>()?;
    m.add_function(wrap_pyfunction!(retain_mechanism, m)?)
}
