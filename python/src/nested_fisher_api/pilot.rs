//! Point likelihood pilot. Keep fit diagnostics separate from interval evidence.
use antecedent::analysis::PreparedCalculation;
use antecedent::estimate::nested_markov_binary::{
    ConstraintStatus, FitDiagnostics, FitMethod, FitOptions, IdentificationStanding,
    InferenceStanding, LikelihoodFitStanding, NestedMarkovRefusal, PilotReport,
    prepare_nested_markov_pilot, published_nested_markov_pilot,
};
use pyo3::prelude::*;
use serde_json::{Value, json};

use super::{RegimeTuple, declared_input};

fn diagnostics(d: &FitDiagnostics) -> Value {
    let method = match d.method {
        FitMethod::SaturatedFeasible => "saturated_feasible",
        FitMethod::CoordinateAscent => "coordinate_ascent",
    };
    let constraint_status = match d.constraint_status {
        ConstraintStatus::Satisfied => "satisfied",
        ConstraintStatus::ViolatedByData => "violated_by_data",
    };
    let residuals = &d.empirical_residuals;
    let normalization = d.normalization.as_ref().map(|n| {
        json!({
            "total":n.total, "normalization_error":n.normalization_error,
            "min_cell":n.min_cell, "normalized":n.normalized, "positive":n.positive,
        })
    });
    json!({
        "method":method,"iterations":d.iterations,"converged":d.converged,
        "final_change":d.final_change,"saturated_log_likelihood":d.saturated_log_likelihood,
        "model_log_likelihood":d.model_log_likelihood,"deviance":d.deviance,
        "empirical_residuals":{
            "x3_independent_of_x1":residuals.x3_independent_of_x1,
            "verma":residuals.verma,"max_abs":residuals.max_abs,
        },
        "constraint_status":constraint_status, "normalization":normalization,
        "boundary_margin":d.boundary_margin,"boundary_count":d.boundary_count,
        "positivity":{
            "route":d.positivity.route_name(),"outcome":d.positivity.outcome_name(),
            "failed":d.positivity.failed(),"unevaluable_mass":d.positivity.unevaluable_mass().get(),
        },
    })
}

fn report(result: Result<PilotReport, Box<NestedMarkovRefusal>>) -> PyResult<String> {
    let out = match result {
        Ok(report) => report,
        Err(refusal) => {
            let err = crate::py_err(antecedent::CausalError::from(refusal.error));
            let err = crate::with_route_diagnostics(err, refusal.route.as_slice());
            if let Some(d) = refusal.diagnostics {
                let text = diagnostics(&d).to_string();
                Python::attach(|py| {
                    let data = py.import("json")?.call_method1("loads", (text,))?;
                    err.value(py).setattr("fit_diagnostics", data)
                })?;
            }
            return Err(err);
        }
    };
    let p = &out.fit.parameters;
    let c = &out.comparison;
    let identification = match out.status.identification {
        IdentificationStanding::NonparametricallyIdentified => "nonparametrically_identified",
    };
    let likelihood_fit = match out.status.likelihood_fit {
        LikelihoodFitStanding::ConvergedConstraintsSatisfied => "converged_constraints_satisfied",
        LikelihoodFitStanding::ConvergedConstraintsViolatedByData => {
            "converged_constraints_violated_by_data"
        }
    };
    let inference = match out.status.inference {
        InferenceStanding::IntervalCandidatesCalibrationAnnotated => {
            "interval_candidates_calibration_annotated"
        }
    };
    Ok(json!({
        "parameters":{"a":p.a,"c":p.c,"q2":p.q2,"q4":p.q4,"g":p.g},
        "cells":out.fit.cells,"log_likelihood":out.fit.log_likelihood,
        "diagnostics":diagnostics(&out.fit.diagnostics),
        "contrast":{
            "model_means":c.model_means,"plugin_means":c.plugin_means,
            "model_contrast":c.model_contrast,"plugin_contrast":c.plugin_contrast,
            "difference":c.difference,
        },
        "status":{"identification":identification,"likelihood_fit":likelihood_fit,"inference":inference},
    }).to_string())
}

#[pyclass(name = "PreparedNestedMarkovPilot", module = "antecedent._native", frozen)]
struct Pilot(PreparedCalculation<PilotReport, Box<NestedMarkovRefusal>>);

#[pymethods]
impl Pilot {
    fn run(&self, py: Python<'_>) -> PyResult<String> {
        let ctx = crate::execution_api::context(0);
        crate::detach_catch(py, || report(self.0.run(&ctx)))
    }
}

#[pyfunction]
#[pyo3(signature=(variables,directed,bidirected,regimes,max_iterations,tolerance,refuse_constraint_residual_above=None))]
#[allow(clippy::too_many_arguments, reason = "mirrors the graph, regime and fit declarations")]
fn prepare_binary_nested_markov_pilot(
    py: Python<'_>,
    variables: Vec<String>,
    directed: Vec<(usize, usize)>,
    bidirected: Vec<(usize, usize)>,
    regimes: Vec<RegimeTuple>,
    max_iterations: usize,
    tolerance: f64,
    refuse_constraint_residual_above: Option<f64>,
) -> PyResult<Pilot> {
    let input = declared_input(variables, directed, bidirected, regimes);
    let options = FitOptions { max_iterations, tolerance, refuse_constraint_residual_above };
    let ctx = crate::execution_api::context(0);
    crate::detach_catch(py, move || {
        prepare_nested_markov_pilot(input, options, &ctx).map(Pilot).map_err(crate::py_err)
    })
}

#[pyfunction]
#[pyo3(signature=(variables,directed,bidirected,regimes,max_iterations,tolerance,refuse_constraint_residual_above=None))]
#[allow(clippy::too_many_arguments, reason = "mirrors the graph, regime and fit declarations")]
fn binary_nested_markov_pilot(
    py: Python<'_>,
    variables: Vec<String>,
    directed: Vec<(usize, usize)>,
    bidirected: Vec<(usize, usize)>,
    regimes: Vec<RegimeTuple>,
    max_iterations: usize,
    tolerance: f64,
    refuse_constraint_residual_above: Option<f64>,
) -> PyResult<String> {
    let input = declared_input(variables, directed, bidirected, regimes);
    let options = FitOptions { max_iterations, tolerance, refuse_constraint_residual_above };
    let ctx = crate::execution_api::context(0);
    crate::detach_catch(py, move || report(published_nested_markov_pilot(&input, &options, &ctx)))
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Pilot>()?;
    module.add_function(wrap_pyfunction!(prepare_binary_nested_markov_pilot, module)?)?;
    module.add_function(wrap_pyfunction!(binary_nested_markov_pilot, module)?)
}
