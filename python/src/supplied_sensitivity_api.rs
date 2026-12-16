//! Python bindings of the compiled sensitivity ranges of supplied evidence: Rosenbaum bounds of
//! matched designs, E-values of estimates and partial-R² omitted-variable-bias ranges of
//! regression summaries computed outside the library.
//!
//! Each binding compiles the program of its family
//! ([`antecedent::analysis::supplied_sensitivity_programs`]) and executes it; Python receives JSON
//! keyed as the direct sensitivity function of the same analysis (`antecedent.validation`), with
//! the compiled program's identity under `program`. A kernel refusal raises exactly the
//! exception the direct function raises.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::Measurement;
use antecedent::analysis::supplied_sensitivity_programs::{
    MatchedDesign, MatchedSensitivityOutcome, OvbBenchmark, SuppliedEValueOutcome,
    SuppliedEstimate, SuppliedMediation, SuppliedMediationOutcome, SuppliedMsmParameters,
    SuppliedMsmParametersOutcome, SuppliedOvb, SuppliedOvbOutcome, SuppliedPosteriorPredictive,
    SuppliedPriorSensitivity, TerminalError, compile_matched_design_sensitivity,
    compile_supplied_estimate_evalue, compile_supplied_mediation_sensitivity,
    compile_supplied_msm_parameter_sensitivity, compile_supplied_omitted_variable_bias,
    compile_supplied_posterior_predictive_target, compile_supplied_prior_sensitivity_target,
};
use antecedent::scientific::SemanticDigest;
use antecedent::validate::rosenbaum::{DEFAULT_GAMMA_GRID, MatchedSet, MatchedSetScore};
use antecedent::validate::{
    EffectInterval, EffectScale, LinearAdjustmentSummary, MediationComponents, MediationPaths,
    MediationSensitivitySummary, ValidationError,
};
use pyo3::prelude::*;
use serde_json::{Value, json};

use crate::measurement_api::measurement_value;
use crate::sensitivity_range_api::{component_of, path_of};
use crate::target_validation_api::{
    DrawRows, components_json, hex, model_of, msm_family, range_json, report_json, rows_of,
    scalar_target, scale_of, target_json, target_of,
};
use crate::{detach_catch, py_err, py_execution_context, resolve_user_threads, value_err};

fn finite(value: f64) -> Value {
    if value.is_finite() { json!(value) } else { Value::Null }
}

/// The kernel's refusal as the direct function raises it, or the compiler's.
fn refusal(error: TerminalError<ValidationError>) -> PyErr {
    match error {
        TerminalError::Kernel(error) => py_err(error),
        TerminalError::Refused(error) => py_err(error),
    }
}

/// The wire with the compiled program's identity and the measurement of its unit, carried on
/// the result and on its range.
fn with_program(mut wire: Value, program: &SemanticDigest, measurement: &Measurement) -> String {
    if let Value::Object(map) = &mut wire {
        map.insert("program".into(), json!(hex(program.as_bytes())));
        let carried = measurement_value(measurement);
        if let Some(Value::Object(range)) = map.get_mut("range") {
            range.insert("measurement".into(), carried.clone());
        }
        map.insert("measurement".into(), carried);
    }
    wire.to_string()
}

type RunSensitivity =
    dyn Fn(&antecedent::prelude::ExecutionContext) -> PyResult<String> + Send + Sync;

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedSensitivity {
    execute: Box<RunSensitivity>,
}

#[pymethods]
impl PreparedSensitivity {
    #[pyo3(signature=(*,seed=1,threads=None,cancel=None))]
    fn run(
        &self,
        py: Python<'_>,
        seed: u64,
        threads: Option<u32>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<String> {
        detach_catch(py, || {
            let ctx =
                crate::py_execution_context_cancel(seed, resolve_user_threads(threads), cancel);
            (self.execute)(&ctx)
        })
    }
}

#[derive(IntoPyObject)]
enum SensitivityOutput {
    Prepared(PreparedSensitivity),
    Report(String),
}

/// Only the checked program and immutable reporting options survive preparation.
/// Each invocation publishes a new measurement under the caller's context.
fn dispatch(
    prepare_only: bool,
    ctx: &antecedent::prelude::ExecutionContext,
    execute: impl Fn(&antecedent::prelude::ExecutionContext) -> PyResult<String> + Send + Sync + 'static,
) -> PyResult<SensitivityOutput> {
    if prepare_only {
        Ok(SensitivityOutput::Prepared(PreparedSensitivity { execute: Box::new(execute) }))
    } else {
        execute(ctx).map(SensitivityOutput::Report)
    }
}

/// Rosenbaum signed-rank bounds of matched-pair differences, through the compiled program.
#[pyfunction]
#[pyo3(signature = (differences, *, gammas=None, alpha=0.05, target_source=None, seed=1,
    threads=None,prepare_only=false))]
fn sensitivity_matched_pairs_compiled(
    py: Python<'_>,
    #[pyo3(from_py_with = crate::float_buffers::values)] differences: Vec<f64>,
    #[pyo3(from_py_with = crate::float_buffers::optional_values)] gammas: Option<Vec<f64>>,
    alpha: f64,
    target_source: Option<String>,
    seed: u64,
    threads: Option<u32>,
    prepare_only: bool,
) -> PyResult<SensitivityOutput> {
    let gammas = gammas.unwrap_or_else(|| DEFAULT_GAMMA_GRID.to_vec());
    let target = scalar_target(target_source.as_deref(), &["matched_effect"])?;
    detach_catch(py, move || {
        let design = MatchedDesign::Pairs { target, differences, gammas, alpha };
        let ctx = py_execution_context(seed, resolve_user_threads(threads));
        let compiled = compile_matched_design_sensitivity(design, &ctx).map_err(py_err)?;
        dispatch(prepare_only, &ctx, move |ctx| {
            let outcome = compiled.execute(ctx).map_err(refusal)?;
            let program = compiled.identity();
            let measurement = outcome.measurement();
            let MatchedSensitivityOutcome::Pairs { analysis, range } = outcome else {
                return Err(value_err("the matched-pair program returned another analysis"));
            };
            Ok(with_program(
                json!({
                    "pairs": analysis.pairs,
                    "statistic": analysis.statistic,
                    "exact": analysis.exact,
                    "alpha": alpha,
                    "grid": analysis.grid.iter().map(|(g, p)| json!({"gamma": g, "p_value": p})).collect::<Vec<_>>(),
                    "gamma_break_even": analysis.gamma_break_even.map(finite),
                    "range": range_json(&range),
                }),
                &program,
                &measurement,
            ))
        })
    })
}

/// Rosenbaum bounds of a vector of matched designs, read at the weakest coordinate, through the
/// compiled program.
#[pyfunction]
#[pyo3(signature = (differences, labels, *, gammas=None, alpha=0.05,
    family="conditional_effect", temporal=false, target_source=None, seed=1, threads=None,prepare_only=false))]
#[allow(clippy::too_many_arguments)]
fn sensitivity_matched_pair_vector_compiled(
    py: Python<'_>,
    #[pyo3(from_py_with = crate::float_buffers::columns)] differences: Vec<Vec<f64>>,
    labels: Vec<String>,
    #[pyo3(from_py_with = crate::float_buffers::optional_values)] gammas: Option<Vec<f64>>,
    alpha: f64,
    family: &str,
    temporal: bool,
    target_source: Option<String>,
    seed: u64,
    threads: Option<u32>,
    prepare_only: bool,
) -> PyResult<SensitivityOutput> {
    let gammas = gammas.unwrap_or_else(|| DEFAULT_GAMMA_GRID.to_vec());
    let target = target_of(family, temporal, false, labels, target_source.as_deref())?;
    detach_catch(py, move || {
        let design = MatchedDesign::PairVector { target, differences, gammas, alpha };
        let ctx = py_execution_context(seed, resolve_user_threads(threads));
        let compiled = compile_matched_design_sensitivity(design, &ctx).map_err(py_err)?;
        dispatch(prepare_only, &ctx, move |ctx| {
            let outcome = compiled.execute(ctx).map_err(refusal)?;
            let program = compiled.identity();
            let measurement = outcome.measurement();
            let MatchedSensitivityOutcome::PairVector { analyses, range } = outcome else {
                return Err(value_err("the matched-pair vector program returned another analysis"));
            };
            Ok(with_program(
                json!({
                    "alpha": alpha,
                    "pairs": analyses.iter().map(|a| a.pairs).collect::<Vec<_>>(),
                    "gamma_break_even": analyses.iter().map(|a| a.gamma_break_even.map(finite)).collect::<Vec<_>>(),
                    "range": range_json(&range),
                }),
                &program,
                &measurement,
            ))
        })
    })
}

/// Rosenbaum bounds for matched sets with several controls (separable approximation), through
/// the compiled program.
#[pyfunction]
#[pyo3(signature = (sets, *, score="aligned_ranks", gammas=None, alpha=0.05, seed=1,
    threads=None,prepare_only=false))]
fn sensitivity_matched_sets_compiled(
    py: Python<'_>,
    sets: Vec<(Vec<f64>, usize)>,
    score: &str,
    #[pyo3(from_py_with = crate::float_buffers::optional_values)] gammas: Option<Vec<f64>>,
    alpha: f64,
    seed: u64,
    threads: Option<u32>,
    prepare_only: bool,
) -> PyResult<SensitivityOutput> {
    let score = match score {
        "aligned_ranks" => MatchedSetScore::AlignedRanks,
        "outcomes" => MatchedSetScore::Outcomes,
        other => {
            return Err(value_err(format!(
                "unknown matched-set score {other:?}; expected aligned_ranks or outcomes"
            )));
        }
    };
    let sets: Vec<MatchedSet> =
        sets.into_iter().map(|(outcomes, treated)| MatchedSet { outcomes, treated }).collect();
    let gammas = gammas.unwrap_or_else(|| DEFAULT_GAMMA_GRID.to_vec());
    let count = sets.len();
    detach_catch(py, move || {
        let design = MatchedDesign::Sets { sets, score, gammas, alpha };
        let ctx = py_execution_context(seed, resolve_user_threads(threads));
        let compiled = compile_matched_design_sensitivity(design, &ctx).map_err(py_err)?;
        dispatch(prepare_only, &ctx, move |ctx| {
            let outcome = compiled.execute(ctx).map_err(refusal)?;
            let program = compiled.identity();
            let measurement = outcome.measurement();
            let MatchedSensitivityOutcome::Sets { grid, gamma_break_even } = outcome else {
                return Err(value_err("the matched-set program returned another analysis"));
            };
            Ok(with_program(
                json!({
                    "sets": count,
                    "alpha": alpha,
                    "grid": grid.iter().map(|bound| json!({
                        "gamma": bound.gamma,
                        "statistic": bound.statistic,
                        "expectation": bound.expectation,
                        "variance": bound.variance,
                        "p_value": bound.p_value,
                    })).collect::<Vec<_>>(),
                    "gamma_break_even": gamma_break_even.map(finite),
                    "calibration": "not_measured",
                }),
                &program,
                &measurement,
            ))
        })
    })
}

/// The interval of one estimate on `scale`: limits on a ratio scale, a standard error on the
/// standardized scale.
fn interval_of(
    scale: EffectScale,
    estimate: f64,
    lower: Option<f64>,
    upper: Option<f64>,
    standard_error: Option<f64>,
) -> EffectInterval {
    if scale == EffectScale::StandardizedMeanDifference {
        EffectInterval::Standardized { estimate, standard_error }
    } else {
        EffectInterval::Ratio { estimate, lower, upper }
    }
}

/// E-values of a supplied estimate, through the compiled program.
#[pyfunction]
#[pyo3(signature = (estimate, *, lower=None, upper=None, standard_error=None,
    scale="risk_ratio", target_source=None, seed=1, threads=None,prepare_only=false))]
#[allow(clippy::too_many_arguments)]
fn sensitivity_supplied_evalue_compiled(
    py: Python<'_>,
    estimate: f64,
    lower: Option<f64>,
    upper: Option<f64>,
    standard_error: Option<f64>,
    scale: &str,
    target_source: Option<String>,
    seed: u64,
    threads: Option<u32>,
    prepare_only: bool,
) -> PyResult<SensitivityOutput> {
    let scale = scale_of(scale)?;
    let interval = interval_of(scale, estimate, lower, upper, standard_error);
    let target = scalar_target(target_source.as_deref(), &["effect"])?;
    detach_catch(py, move || {
        let ctx = py_execution_context(seed, resolve_user_threads(threads));
        let compiled = compile_supplied_estimate_evalue(
            SuppliedEstimate::Scalar { target, interval, scale },
            &ctx,
        )
        .map_err(py_err)?;
        dispatch(prepare_only, &ctx, move |ctx| {
            let outcome = compiled.execute(ctx).map_err(refusal)?;
            let program = compiled.identity();
            let measurement = outcome.measurement();
            let SuppliedEValueOutcome::Scalar { bounds, range } = outcome else {
                return Err(value_err("the E-value program returned another analysis"));
            };
            Ok(with_program(
                json!({
                    "scale": scale.as_str(),
                    "risk_ratio": finite(bounds.risk_ratio),
                    "risk_ratio_limit": bounds.risk_ratio_limit.map(finite),
                    "evalue": finite(bounds.point),
                    "evalue_limit": bounds.limit.map(finite),
                    "range": range_json(&range),
                }),
                &program,
                &measurement,
            ))
        })
    })
}

/// E-values of every coordinate of a supplied vector of estimates, through the compiled
/// program.
#[pyfunction]
#[pyo3(signature = (estimates, labels, *, lowers=None, uppers=None, standard_errors=None,
    scale="risk_ratio", family="conditional_effect", temporal=false, target_source=None,
    model=None, seed=1, threads=None,prepare_only=false))]
#[allow(clippy::too_many_arguments)]
fn sensitivity_supplied_evalue_vector_compiled(
    py: Python<'_>,
    #[pyo3(from_py_with = crate::float_buffers::values)] estimates: Vec<f64>,
    labels: Vec<String>,
    #[pyo3(from_py_with = crate::float_buffers::optional_values)] lowers: Option<Vec<f64>>,
    #[pyo3(from_py_with = crate::float_buffers::optional_values)] uppers: Option<Vec<f64>>,
    #[pyo3(from_py_with = crate::float_buffers::optional_values)] standard_errors: Option<Vec<f64>>,
    scale: &str,
    family: &str,
    temporal: bool,
    target_source: Option<String>,
    model: Option<&str>,
    seed: u64,
    threads: Option<u32>,
    prepare_only: bool,
) -> PyResult<SensitivityOutput> {
    let scale = scale_of(scale)?;
    let model = model_of(model)?;
    let n = estimates.len();
    for given in [&lowers, &uppers, &standard_errors].into_iter().flatten() {
        if given.len() != n {
            return Err(value_err(
                "limits and standard errors need one entry per coordinate label",
            ));
        }
    }
    let coordinates: Vec<EffectInterval> = (0..n)
        .map(|k| {
            interval_of(
                scale,
                estimates[k],
                lowers.as_ref().map(|v| v[k]),
                uppers.as_ref().map(|v| v[k]),
                standard_errors.as_ref().map(|v| v[k]),
            )
        })
        .collect();
    let target = target_of(family, temporal, false, labels, target_source.as_deref())?;
    detach_catch(py, move || {
        let estimate = SuppliedEstimate::Vector { target, coordinates, scale, model };
        let ctx = py_execution_context(seed, resolve_user_threads(threads));
        let compiled = compile_supplied_estimate_evalue(estimate, &ctx).map_err(py_err)?;
        dispatch(prepare_only, &ctx, move |ctx| {
            let outcome = compiled.execute(ctx).map_err(refusal)?;
            let program = compiled.identity();
            let measurement = outcome.measurement();
            let SuppliedEValueOutcome::Vector { bounds, range } = outcome else {
                return Err(value_err("the E-value program returned another analysis"));
            };
            Ok(with_program(
                json!({
                    "scale": scale.as_str(),
                    "risk_ratio": bounds.iter().map(|b| finite(b.risk_ratio)).collect::<Vec<_>>(),
                    "risk_ratio_limit": bounds.iter().map(|b| b.risk_ratio_limit.map(finite)).collect::<Vec<_>>(),
                    "evalue": bounds.iter().map(|b| finite(b.point)).collect::<Vec<_>>(),
                    "evalue_limit": bounds.iter().map(|b| b.limit.map(finite)).collect::<Vec<_>>(),
                    "range": range_json(&range),
                }),
                &program,
                &measurement,
            ))
        })
    })
}

/// E-values of supplied posterior draws over a vector target, through the compiled program.
#[pyfunction]
#[pyo3(signature = (draws, labels, *, scale="risk_ratio", level=0.95,
    family="conditional_effect", temporal=false, target_source=None, model=None, seed=1,
    threads=None,prepare_only=false))]
#[allow(clippy::too_many_arguments)]
fn sensitivity_supplied_evalue_posterior_compiled(
    py: Python<'_>,
    #[pyo3(from_py_with = crate::float_buffers::columns)] draws: Vec<Vec<f64>>,
    labels: Vec<String>,
    scale: &str,
    level: f64,
    family: &str,
    temporal: bool,
    target_source: Option<String>,
    model: Option<&str>,
    seed: u64,
    threads: Option<u32>,
    prepare_only: bool,
) -> PyResult<SensitivityOutput> {
    let scale = scale_of(scale)?;
    let model = model_of(model)?;
    let target = target_of(family, temporal, true, labels, target_source.as_deref())?;
    detach_catch(py, move || {
        let estimate = SuppliedEstimate::Posterior { target, draws, scale, level, model };
        let ctx = py_execution_context(seed, resolve_user_threads(threads));
        let compiled = compile_supplied_estimate_evalue(estimate, &ctx).map_err(py_err)?;
        dispatch(prepare_only, &ctx, move |ctx| {
            let outcome = compiled.execute(ctx).map_err(refusal)?;
            let program = compiled.identity();
            let measurement = outcome.measurement();
            let SuppliedEValueOutcome::Posterior { summary, range } = outcome else {
                return Err(value_err("the E-value program returned another analysis"));
            };
            Ok(with_program(
                json!({
                    "scale": scale.as_str(),
                    "level": level,
                    "median_risk_ratio": summary.median_risk_ratio.iter().copied().map(finite).collect::<Vec<_>>(),
                    "credible_interval": summary.credible_interval.iter()
                        .map(|(low, high)| json!([finite(*low), finite(*high)])).collect::<Vec<_>>(),
                    "evalue": summary.bounds.iter().map(|b| finite(b.point)).collect::<Vec<_>>(),
                    "evalue_limit": summary.bounds.iter().map(|b| b.limit.map(finite)).collect::<Vec<_>>(),
                    "retention": summary.retention.iter()
                        .map(|(strength, probability)| json!({"strength": strength, "probability": probability}))
                        .collect::<Vec<_>>(),
                    "range": range_json(&range),
                }),
                &program,
                &measurement,
            ))
        })
    })
}

/// Partial-R2 sensitivity of a supplied linear-adjustment coefficient, through the compiled
/// program.
#[pyfunction]
#[pyo3(signature = (estimate, standard_error, dof, *, q=1.0, alpha=0.05, r2yz_extreme=1.0,
    benchmarks=None, kd=1.0, ky=None, target_source=None, seed=1, threads=None,prepare_only=false))]
#[allow(clippy::too_many_arguments)]
fn sensitivity_supplied_omitted_variable_bias_compiled(
    py: Python<'_>,
    estimate: f64,
    standard_error: f64,
    dof: f64,
    q: f64,
    alpha: f64,
    r2yz_extreme: f64,
    benchmarks: Option<Vec<(String, f64, f64)>>,
    kd: f64,
    ky: Option<f64>,
    target_source: Option<String>,
    seed: u64,
    threads: Option<u32>,
    prepare_only: bool,
) -> PyResult<SensitivityOutput> {
    let target = scalar_target(target_source.as_deref(), &["coefficient"])?;
    let benchmarks = benchmarks
        .unwrap_or_default()
        .into_iter()
        .map(|(covariate, r2_treatment, r2_outcome)| OvbBenchmark {
            covariate,
            r2_treatment,
            r2_outcome,
        })
        .collect();
    detach_catch(py, move || {
        let summary = SuppliedOvb::Scalar {
            target,
            summary: LinearAdjustmentSummary { estimate, standard_error, dof },
            q,
            alpha,
            r2yz_extreme,
            benchmarks,
            kd,
            ky,
        };
        let ctx = py_execution_context(seed, resolve_user_threads(threads));
        let compiled = compile_supplied_omitted_variable_bias(summary, &ctx).map_err(py_err)?;
        dispatch(prepare_only, &ctx, move |ctx| {
            let outcome = compiled.execute(ctx).map_err(refusal)?;
            let program = compiled.identity();
            let measurement = outcome.measurement();
            let SuppliedOvbOutcome::Scalar { summary, benchmarks, range } = outcome else {
                return Err(value_err(
                    "the omitted-variable-bias program returned another analysis",
                ));
            };
            Ok(with_program(
                json!({
                    "estimate": summary.estimate,
                    "standard_error": summary.standard_error,
                    "dof": summary.dof,
                    "partial_r2_treatment": summary.partial_r2_treatment(),
                    "robustness_value": summary.robustness_value(q, None),
                    "robustness_value_alpha": summary.robustness_value(q, Some(alpha)),
                    "q": q,
                    "alpha": alpha,
                    "benchmarks": benchmarks.iter().map(|b| json!({
                        "covariate": b.covariate,
                        "kd": b.bound.kd,
                        "ky": b.bound.ky,
                        "r2dz": b.bound.r2dz,
                        "r2yz": b.bound.r2yz,
                        "adjusted_estimate": finite(b.adjusted_estimate),
                        "adjusted_standard_error": finite(b.adjusted_standard_error),
                    })).collect::<Vec<_>>(),
                    "range": range_json(&range),
                }),
                &program,
                &measurement,
            ))
        })
    })
}

/// Partial-R2 sensitivity of a supplied vector of linear-adjustment coefficients, through the
/// compiled program.
#[pyfunction]
#[pyo3(signature = (estimates, standard_errors, dofs, labels, *, q=1.0, alpha=0.05,
    r2yz_extreme=1.0, family="conditional_effect", temporal=false, target_source=None,
    model=None, seed=1, threads=None,prepare_only=false))]
#[allow(clippy::too_many_arguments)]
fn sensitivity_supplied_omitted_variable_bias_vector_compiled(
    py: Python<'_>,
    #[pyo3(from_py_with = crate::float_buffers::values)] estimates: Vec<f64>,
    #[pyo3(from_py_with = crate::float_buffers::values)] standard_errors: Vec<f64>,
    #[pyo3(from_py_with = crate::float_buffers::values)] dofs: Vec<f64>,
    labels: Vec<String>,
    q: f64,
    alpha: f64,
    r2yz_extreme: f64,
    family: &str,
    temporal: bool,
    target_source: Option<String>,
    model: Option<&str>,
    seed: u64,
    threads: Option<u32>,
    prepare_only: bool,
) -> PyResult<SensitivityOutput> {
    let model = model_of(model)?;
    if estimates.len() != standard_errors.len() || estimates.len() != dofs.len() {
        return Err(value_err(
            "estimates, standard errors and degrees of freedom need one entry per coordinate label",
        ));
    }
    let summaries: Vec<LinearAdjustmentSummary> = estimates
        .iter()
        .zip(&standard_errors)
        .zip(&dofs)
        .map(|((&estimate, &standard_error), &dof)| LinearAdjustmentSummary {
            estimate,
            standard_error,
            dof,
        })
        .collect();
    let target = target_of(family, temporal, false, labels, target_source.as_deref())?;
    detach_catch(py, move || {
        let summary = SuppliedOvb::Vector { target, summaries, q, alpha, r2yz_extreme, model };
        let ctx = py_execution_context(seed, resolve_user_threads(threads));
        let compiled = compile_supplied_omitted_variable_bias(summary, &ctx).map_err(py_err)?;
        dispatch(prepare_only, &ctx, move |ctx| {
            let outcome = compiled.execute(ctx).map_err(refusal)?;
            let program = compiled.identity();
            let measurement = outcome.measurement();
            let SuppliedOvbOutcome::Vector { summaries, range } = outcome else {
                return Err(value_err(
                    "the omitted-variable-bias program returned another analysis",
                ));
            };
            Ok(with_program(
                json!({
                    "partial_r2_treatment": summaries.iter().map(LinearAdjustmentSummary::partial_r2_treatment).collect::<Vec<_>>(),
                    "robustness_value": summaries.iter().map(|s| s.robustness_value(q, None)).collect::<Vec<_>>(),
                    "robustness_value_alpha":
                        summaries.iter().map(|s| s.robustness_value(q, Some(alpha))).collect::<Vec<_>>(),
                    "q": q,
                    "alpha": alpha,
                    "range": range_json(&range),
                }),
                &program,
                &measurement,
            ))
        })
    })
}

/// Partial-R2 sensitivity of the exposure parameters of a marginal structural model fitted by
/// weighted least squares to supplied outcomes, exposure columns and subject weights, through
/// the compiled program.
#[pyfunction]
#[pyo3(signature = (outcome, exposures, weights, labels, *, q=1.0, alpha=0.05,
    r2yz_extreme=1.0, temporal=false, target_source=None, seed=1, threads=None,prepare_only=false))]
#[allow(clippy::too_many_arguments)]
fn sensitivity_supplied_msm_parameters_compiled(
    py: Python<'_>,
    #[pyo3(from_py_with = crate::float_buffers::values)] outcome: Vec<f64>,
    #[pyo3(from_py_with = crate::float_buffers::columns)] exposures: Vec<Vec<f64>>,
    #[pyo3(from_py_with = crate::float_buffers::values)] weights: Vec<f64>,
    labels: Vec<String>,
    q: f64,
    alpha: f64,
    r2yz_extreme: f64,
    temporal: bool,
    target_source: Option<String>,
    seed: u64,
    threads: Option<u32>,
    prepare_only: bool,
) -> PyResult<SensitivityOutput> {
    let target = target_of(msm_family(&labels), temporal, false, labels, target_source.as_deref())?;
    detach_catch(py, move || {
        let rows =
            SuppliedMsmParameters::new(target, outcome, exposures, weights, q, alpha, r2yz_extreme);
        let ctx = py_execution_context(seed, resolve_user_threads(threads));
        let compiled = compile_supplied_msm_parameter_sensitivity(rows, &ctx).map_err(py_err)?;
        dispatch(prepare_only, &ctx, move |ctx| {
            let outcome = compiled.execute(ctx).map_err(refusal)?;
            let program = compiled.identity();
            let measurement = outcome.measurement();
            let SuppliedMsmParametersOutcome { summaries, range, .. } = outcome;
            Ok(with_program(
                json!({
                    "estimate": summaries.iter().map(|s| s.estimate).collect::<Vec<_>>(),
                    "standard_error": summaries.iter().map(|s| s.standard_error).collect::<Vec<_>>(),
                    "dof": summaries.iter().map(|s| s.dof).collect::<Vec<_>>(),
                    "partial_r2_treatment": summaries.iter().map(LinearAdjustmentSummary::partial_r2_treatment).collect::<Vec<_>>(),
                    "robustness_value": summaries.iter().map(|s| s.robustness_value(q, None)).collect::<Vec<_>>(),
                    "robustness_value_alpha":
                        summaries.iter().map(|s| s.robustness_value(q, Some(alpha))).collect::<Vec<_>>(),
                    "q": q,
                    "alpha": alpha,
                    "range": range_json(&range),
                }),
                &program,
                &measurement,
            ))
        })
    })
}

/// Partial-R2 sensitivity of supplied posterior draws of a vector of linear-adjustment
/// coefficients, through the compiled program.
#[pyfunction]
#[pyo3(signature = (coefficients, bias_scale, labels, *, level=0.95, r2yz_extreme=1.0,
    family="conditional_effect", temporal=false, target_source=None, model=None, seed=1,
    threads=None,prepare_only=false))]
#[allow(clippy::too_many_arguments)]
fn sensitivity_supplied_omitted_variable_bias_posterior_compiled(
    py: Python<'_>,
    #[pyo3(from_py_with = crate::float_buffers::columns)] coefficients: Vec<Vec<f64>>,
    #[pyo3(from_py_with = crate::float_buffers::columns)] bias_scale: Vec<Vec<f64>>,
    labels: Vec<String>,
    level: f64,
    r2yz_extreme: f64,
    family: &str,
    temporal: bool,
    target_source: Option<String>,
    model: Option<&str>,
    seed: u64,
    threads: Option<u32>,
    prepare_only: bool,
) -> PyResult<SensitivityOutput> {
    let model = model_of(model)?;
    let target = target_of(family, temporal, true, labels, target_source.as_deref())?;
    detach_catch(py, move || {
        let summary =
            SuppliedOvb::Posterior { target, coefficients, bias_scale, level, r2yz_extreme, model };
        let ctx = py_execution_context(seed, resolve_user_threads(threads));
        let compiled = compile_supplied_omitted_variable_bias(summary, &ctx).map_err(py_err)?;
        dispatch(prepare_only, &ctx, move |ctx| {
            let outcome = compiled.execute(ctx).map_err(refusal)?;
            let program = compiled.identity();
            let measurement = outcome.measurement();
            let SuppliedOvbOutcome::Posterior { range } = outcome else {
                return Err(value_err(
                    "the omitted-variable-bias program returned another analysis",
                ));
            };
            Ok(with_program(
                json!({ "level": level, "range": range_json(&range) }),
                &program,
                &measurement,
            ))
        })
    })
}

/// Mediation sensitivity of supplied posterior draws of the regression summaries of several
/// outcomes, through the compiled program.
#[pyfunction]
#[pyo3(signature = (beta_mediator, sigma_total, sigma_mediator, rho_tilde, total_effect, labels,
    *, component="indirect", level=0.95, temporal=false, target_source=None, seed=1,
    threads=None,prepare_only=false))]
#[allow(clippy::too_many_arguments)]
fn sensitivity_supplied_mediation_posterior_compiled(
    py: Python<'_>,
    #[pyo3(from_py_with = crate::float_buffers::columns)] beta_mediator: Vec<Vec<f64>>,
    #[pyo3(from_py_with = crate::float_buffers::columns)] sigma_total: Vec<Vec<f64>>,
    #[pyo3(from_py_with = crate::float_buffers::columns)] sigma_mediator: Vec<Vec<f64>>,
    #[pyo3(from_py_with = crate::float_buffers::columns)] rho_tilde: Vec<Vec<f64>>,
    #[pyo3(from_py_with = crate::float_buffers::columns)] total_effect: Vec<Vec<f64>>,
    labels: Vec<String>,
    component: &str,
    level: f64,
    temporal: bool,
    target_source: Option<String>,
    seed: u64,
    threads: Option<u32>,
    prepare_only: bool,
) -> PyResult<SensitivityOutput> {
    let component = component_of(component)?;
    let target = target_of("mediation", temporal, true, labels, target_source.as_deref())?;
    detach_catch(py, move || {
        let mediation = SuppliedMediation::Posterior {
            target,
            beta_mediator,
            sigma_total,
            sigma_mediator,
            rho_tilde,
            total_effect,
            component,
            level,
        };
        let ctx = py_execution_context(seed, resolve_user_threads(threads));
        let compiled = compile_supplied_mediation_sensitivity(mediation, &ctx).map_err(py_err)?;
        dispatch(prepare_only, &ctx, move |ctx| {
            let outcome = compiled.execute(ctx).map_err(refusal)?;
            let program = compiled.identity();
            let measurement = outcome.measurement();
            let SuppliedMediationOutcome::Posterior { range } = outcome else {
                return Err(value_err("the mediation program returned another analysis"));
            };
            Ok(with_program(
                json!({ "level": level, "range": range_json(&range) }),
                &program,
                &measurement,
            ))
        })
    })
}

/// Mediation sensitivity of the supplied regression summaries and total effect of several
/// outcomes, through the compiled program.
#[pyfunction]
#[pyo3(signature = (beta_mediator, sigma_total, sigma_mediator, rho_tilde, total_effect, labels,
    *, component="indirect", temporal=false, target_source=None, seed=1, threads=None,prepare_only=false))]
#[allow(clippy::too_many_arguments)]
fn sensitivity_supplied_mediation_vector_compiled(
    py: Python<'_>,
    #[pyo3(from_py_with = crate::float_buffers::values)] beta_mediator: Vec<f64>,
    #[pyo3(from_py_with = crate::float_buffers::values)] sigma_total: Vec<f64>,
    #[pyo3(from_py_with = crate::float_buffers::values)] sigma_mediator: Vec<f64>,
    #[pyo3(from_py_with = crate::float_buffers::values)] rho_tilde: Vec<f64>,
    #[pyo3(from_py_with = crate::float_buffers::values)] total_effect: Vec<f64>,
    labels: Vec<String>,
    component: &str,
    temporal: bool,
    target_source: Option<String>,
    seed: u64,
    threads: Option<u32>,
    prepare_only: bool,
) -> PyResult<SensitivityOutput> {
    let component = component_of(component)?;
    let n = beta_mediator.len();
    if [sigma_total.len(), sigma_mediator.len(), rho_tilde.len(), total_effect.len()]
        .iter()
        .any(|&len| len != n)
    {
        return Err(value_err(
            "the mediation summaries need one entry per coordinate label in every list",
        ));
    }
    let coordinates: Vec<MediationComponents> = (0..n)
        .map(|k| MediationComponents {
            mediation: MediationSensitivitySummary {
                beta_mediator: beta_mediator[k],
                sigma_total: sigma_total[k],
                sigma_mediator: sigma_mediator[k],
                rho_tilde: rho_tilde[k],
            },
            total_effect: total_effect[k],
        })
        .collect();
    let target = target_of("mediation", temporal, false, labels, target_source.as_deref())?;
    detach_catch(py, move || {
        let mediation = SuppliedMediation::Components { target, coordinates, component };
        let ctx = py_execution_context(seed, resolve_user_threads(threads));
        let compiled = compile_supplied_mediation_sensitivity(mediation, &ctx).map_err(py_err)?;
        dispatch(prepare_only, &ctx, move |ctx| {
            let outcome = compiled.execute(ctx).map_err(refusal)?;
            let program = compiled.identity();
            let measurement = outcome.measurement();
            let SuppliedMediationOutcome::Components { coordinates, range } = outcome else {
                return Err(value_err("the mediation program returned another analysis"));
            };
            Ok(with_program(
                json!({
                    "coordinates": coordinates.iter().map(|c| components_json(c, component)).collect::<Vec<_>>(),
                    "range": range_json(&range),
                }),
                &program,
                &measurement,
            ))
        })
    })
}

/// Partial-R2 sensitivity of one path of a mediation analysis from the supplied path
/// summaries of several outcomes, through the compiled program.
#[pyfunction]
#[pyo3(signature = (treatment_mediator, mediator_outcome, treatment_outcome, labels, *,
    path="indirect", q=1.0, alpha=0.05, r2yz_extreme=1.0, temporal=false, target_source=None,
    seed=1, threads=None,prepare_only=false))]
#[allow(clippy::too_many_arguments)]
fn sensitivity_supplied_mediation_paths_compiled(
    py: Python<'_>,
    treatment_mediator: Vec<(f64, f64, f64)>,
    mediator_outcome: Vec<(f64, f64, f64)>,
    treatment_outcome: Vec<(f64, f64, f64)>,
    labels: Vec<String>,
    path: &str,
    q: f64,
    alpha: f64,
    r2yz_extreme: f64,
    temporal: bool,
    target_source: Option<String>,
    seed: u64,
    threads: Option<u32>,
    prepare_only: bool,
) -> PyResult<SensitivityOutput> {
    let path = path_of(path)?;
    let n = treatment_mediator.len();
    if mediator_outcome.len() != n || treatment_outcome.len() != n {
        return Err(value_err(
            "the path summaries need one entry per coordinate label in every list",
        ));
    }
    let summary = |&(estimate, standard_error, dof): &(f64, f64, f64)| LinearAdjustmentSummary {
        estimate,
        standard_error,
        dof,
    };
    let coordinates: Vec<MediationPaths> = (0..n)
        .map(|k| MediationPaths {
            treatment_mediator: summary(&treatment_mediator[k]),
            mediator_outcome: summary(&mediator_outcome[k]),
            treatment_outcome: summary(&treatment_outcome[k]),
        })
        .collect();
    let target = target_of("mediation", temporal, false, labels, target_source.as_deref())?;
    detach_catch(py, move || {
        let mediation =
            SuppliedMediation::Paths { target, coordinates, path, q, alpha, r2yz_extreme };
        let ctx = py_execution_context(seed, resolve_user_threads(threads));
        let compiled = compile_supplied_mediation_sensitivity(mediation, &ctx).map_err(py_err)?;
        dispatch(prepare_only, &ctx, move |ctx| {
            let outcome = compiled.execute(ctx).map_err(refusal)?;
            let program = compiled.identity();
            let measurement = outcome.measurement();
            let SuppliedMediationOutcome::Paths { coordinates, range } = outcome else {
                return Err(value_err("the mediation program returned another analysis"));
            };
            let wire = |s: &LinearAdjustmentSummary| {
                json!({
                    "estimate": s.estimate,
                    "standard_error": s.standard_error,
                    "dof": s.dof,
                    "robustness_value": s.robustness_value(q, None),
                    "robustness_value_alpha": s.robustness_value(q, Some(alpha)),
                })
            };
            Ok(with_program(
                json!({
                    "coordinates": coordinates.iter().map(|c| json!({
                        "treatment_mediator": wire(&c.treatment_mediator),
                        "mediator_outcome": wire(&c.mediator_outcome),
                        "treatment_outcome": wire(&c.treatment_outcome),
                    })).collect::<Vec<_>>(),
                    "q": q,
                    "alpha": alpha,
                    "range": range_json(&range),
                }),
                &program,
                &measurement,
            ))
        })
    })
}

/// Prior sensitivity of supplied posterior draws of a whole target vector, through the compiled
/// program.
#[pyfunction]
#[pyo3(signature = (labels, baseline, alternatives, *, tolerance=0.5, family="world_valued",
    temporal=false, target_source=None, seed=1, threads=None,prepare_only=false))]
#[allow(clippy::too_many_arguments)]
fn target_supplied_prior_sensitivity_compiled(
    py: Python<'_>,
    labels: Vec<String>,
    baseline: DrawRows,
    alternatives: Vec<(String, DrawRows)>,
    tolerance: f64,
    family: &str,
    temporal: bool,
    target_source: Option<String>,
    seed: u64,
    threads: Option<u32>,
    prepare_only: bool,
) -> PyResult<SensitivityOutput> {
    let k = labels.len();
    let target = target_of(family, temporal, true, labels, target_source.as_deref())?;
    let baseline = rows_of(baseline, k, "baseline draw")?;
    let alternatives: Vec<(Arc<str>, Vec<f64>)> = alternatives
        .into_iter()
        .map(|(name, draws)| Ok((Arc::from(name), rows_of(draws, k, "alternative draw")?)))
        .collect::<PyResult<_>>()?;
    detach_catch(py, move || {
        let ctx = py_execution_context(seed, resolve_user_threads(threads));
        let draws =
            SuppliedPriorSensitivity::new(target.clone(), baseline, alternatives, tolerance);
        let program = compile_supplied_prior_sensitivity_target(draws, &ctx).map_err(py_err)?;
        dispatch(prepare_only, &ctx, move |ctx| {
            let report = program.execute(ctx).map_err(refusal)?;
            Ok(with_program(
                json!({ "target": target_json(&target), "report": report_json(&report) }),
                &program.identity(),
                &program.measurement(),
            ))
        })
    })
}

/// Posterior-predictive check of a target quantity from supplied draws and replicated targets,
/// through the compiled program.
#[pyfunction]
#[pyo3(signature = (labels, observed, draws, replicated, *, alpha=0.05, family="world_valued",
    temporal=false, target_source=None, seed=1, threads=None,prepare_only=false))]
#[allow(clippy::too_many_arguments)]
fn target_supplied_posterior_predictive_compiled(
    py: Python<'_>,
    labels: Vec<String>,
    #[pyo3(from_py_with = crate::float_buffers::values)] observed: Vec<f64>,
    draws: DrawRows,
    replicated: DrawRows,
    alpha: f64,
    family: &str,
    temporal: bool,
    target_source: Option<String>,
    seed: u64,
    threads: Option<u32>,
    prepare_only: bool,
) -> PyResult<SensitivityOutput> {
    let k = labels.len();
    let target = target_of(family, temporal, true, labels, target_source.as_deref())?;
    let draws = rows_of(draws, k, "posterior draw")?;
    let replicated = rows_of(replicated, k, "replicated target")?;
    detach_catch(py, move || {
        let ctx = py_execution_context(seed, resolve_user_threads(threads));
        let checked =
            SuppliedPosteriorPredictive::new(target.clone(), observed, draws, replicated, alpha);
        let program =
            compile_supplied_posterior_predictive_target(checked, &ctx).map_err(py_err)?;
        dispatch(prepare_only, &ctx, move |ctx| {
            let report = program.execute(ctx).map_err(refusal)?;
            Ok(with_program(
                json!({ "target": target_json(&target), "report": report_json(&report) }),
                &program.identity(),
                &program.measurement(),
            ))
        })
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PreparedSensitivity>()?;
    module.add_function(wrap_pyfunction!(sensitivity_matched_pairs_compiled, module)?)?;
    module.add_function(wrap_pyfunction!(sensitivity_matched_pair_vector_compiled, module)?)?;
    module.add_function(wrap_pyfunction!(sensitivity_matched_sets_compiled, module)?)?;
    module.add_function(wrap_pyfunction!(sensitivity_supplied_evalue_compiled, module)?)?;
    module.add_function(wrap_pyfunction!(sensitivity_supplied_evalue_vector_compiled, module)?)?;
    module
        .add_function(wrap_pyfunction!(sensitivity_supplied_evalue_posterior_compiled, module)?)?;
    module.add_function(wrap_pyfunction!(
        sensitivity_supplied_omitted_variable_bias_compiled,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        sensitivity_supplied_omitted_variable_bias_vector_compiled,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        sensitivity_supplied_omitted_variable_bias_posterior_compiled,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(sensitivity_supplied_msm_parameters_compiled, module)?)?;
    module.add_function(wrap_pyfunction!(
        sensitivity_supplied_mediation_posterior_compiled,
        module
    )?)?;
    module
        .add_function(wrap_pyfunction!(sensitivity_supplied_mediation_vector_compiled, module)?)?;
    module
        .add_function(wrap_pyfunction!(sensitivity_supplied_mediation_paths_compiled, module)?)?;
    module.add_function(wrap_pyfunction!(target_supplied_prior_sensitivity_compiled, module)?)?;
    module
        .add_function(wrap_pyfunction!(target_supplied_posterior_predictive_compiled, module)?)?;
    Ok(())
}
