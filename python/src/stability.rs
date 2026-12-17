//! Discovery stability validators bound from `antecedent-validate::stability`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::too_many_arguments)]

use crate::NumericColumn;
use std::sync::Arc;

use antecedent::analysis::discovery_validation::{
    DiscoveryCheck, DiscoveryCheckReport, EnvironmentHoldoutReport, FalsePositiveCheckReport,
    NullCalibrationReport, OrientationStabilityReport, PreparedDiscoveryValidation,
    RegimeStabilityReport,
};
use antecedent::data::TableView;
use antecedent::discovery::{MultiDatasetConstraints, RegimeAssignment};
use antecedent::discovery_defaults::{DEFAULT_MAX_COND_SIZE, resolve_ci};
use antecedent::prelude::{MultiEnvironmentData, VariableId};
use antecedent::schema::RegimeId;
use antecedent::validate::NullTransform;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::{
    detach_catch, numeric_columns_to_batch, py_err, py_execution_context, series_from_batch,
};

/// A validation check of the search the parameters describe over one series, through the
/// compiled `DiscoveryValidation` route (PCMCI+ for `orientation`, regime PCMCI over `regimes`
/// for `regime_stability`, PCMCI otherwise).
fn compiled_series_check(
    series: antecedent::prelude::TimeSeriesData,
    variables: Vec<VariableId>,
    check: DiscoveryCheck,
    regimes: Option<Vec<u32>>,
    max_lag: u32,
    alpha: f64,
    fdr: bool,
    ci: &str,
    ctx: &antecedent::prelude::ExecutionContext,
) -> PyResult<PreparedDiscoveryValidation> {
    let params = check_params(max_lag, alpha, fdr, ci)?;
    let spec = match &check {
        DiscoveryCheck::Orientation { .. } => antecedent::DiscoverySpec::pcmci_plus(params, ci),
        DiscoveryCheck::RegimeStability { .. } => {
            let labels = regimes
                .ok_or_else(|| crate::value_err("the regime_stability check needs regimes"))?;
            if labels.len() != series.row_count() {
                return Err(crate::value_err("regimes length must match series length"));
            }
            let assignment = RegimeAssignment::try_new(
                labels.into_iter().map(RegimeId::from_raw).collect::<Vec<_>>(),
            )
            .map_err(|e| crate::value_err(e.to_string()))?;
            antecedent::DiscoverySpec::rpcmci(params, assignment, None, ci)
        }
        _ => antecedent::DiscoverySpec::pcmci(params, ci),
    };
    let study =
        antecedent::Study::series(series).discovery(spec, variables).build().map_err(py_err)?;
    study.prepare_discovery_validation(check, ctx).map_err(py_err)
}

/// The report of `check` over the columns as the direct validator's dictionary.
fn series_check_dict(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    check: DiscoveryCheck,
    regimes: Option<Vec<u32>>,
    max_lag: u32,
    alpha: f64,
    fdr: bool,
    ci: &str,
    seed: u64,
    threads: Option<u32>,
) -> PyResult<Py<PyDict>> {
    let batch = numeric_columns_to_batch(&names, &columns)?;
    let ci = ci.to_string();
    drop(columns);
    detach_catch(py, move || {
        let (series, variables) = series_from_batch(&batch)?;
        let ctx = py_execution_context(seed, crate::resolve_user_threads(threads));
        let validation = compiled_series_check(
            series, variables, check, regimes, max_lag, alpha, fdr, &ci, &ctx,
        )?;
        let validation = validation.run(&ctx).map_err(py_err)?;
        Python::attach(|py| report_dict(py, &names, validation.report()))
    })
}

fn link_dict(
    py: Python<'_>,
    names: &[String],
    link: antecedent::discovery::LaggedLink,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    let src = names
        .get(link.source.as_usize())
        .cloned()
        .unwrap_or_else(|| format!("var{}", link.source.raw()));
    let tgt = names
        .get(link.target.as_usize())
        .cloned()
        .unwrap_or_else(|| format!("var{}", link.target.raw()));
    d.set_item("source", src)?;
    d.set_item("source_lag", link.source_lag.raw())?;
    d.set_item("target", tgt)?;
    d.set_item("target_lag", link.target_lag.raw())?;
    Ok(d.unbind())
}

fn discovery_stability_dict(
    py: Python<'_>,
    names: &[String],
    report: &antecedent::validate::DiscoveryStabilityReport,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    let mut freqs = Vec::with_capacity(report.frequencies.len());
    for ls in report.frequencies.iter() {
        let entry = PyDict::new(py);
        entry.set_item("link", link_dict(py, names, ls.link)?)?;
        entry.set_item("frequency", ls.frequency)?;
        freqs.push(entry);
    }
    d.set_item("frequencies", freqs)?;
    d.set_item("replicates", report.replicates)?;
    d.set_item("block_size", report.block_size)?;
    Ok(d.unbind())
}

/// Block-bootstrap PCMCI link-frequency stability.
#[pyfunction]
#[pyo3(signature = (
    names, columns, *, max_lag=1, alpha=0.05, fdr=false, ci="parcorr",
    replicates=20, block_size=20, seed=1, threads=None
))]
fn validate_pcmci_block_bootstrap(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    max_lag: u32,
    alpha: f64,
    fdr: bool,
    ci: &str,
    replicates: u32,
    block_size: usize,
    seed: u64,
    threads: Option<u32>,
) -> PyResult<Py<PyDict>> {
    crate::bridge::check_work("replicates", u64::from(replicates), 8)?;
    let check = DiscoveryCheck::BlockBootstrap { replicates, block_size };
    series_check_dict(py, names, columns, check, None, max_lag, alpha, fdr, ci, seed, threads)
}

/// Surrogate false-positive check (column permute or phase-randomize + PCMCI).
#[pyfunction]
#[pyo3(signature = (
    names, columns, *, max_lag=1, alpha=0.05, fdr=false, ci="parcorr",
    transform="permute", replicates=20, seed=1, threads=None
))]
fn validate_pcmci_false_positive(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    max_lag: u32,
    alpha: f64,
    fdr: bool,
    ci: &str,
    transform: &str,
    replicates: u32,
    seed: u64,
    threads: Option<u32>,
) -> PyResult<Py<PyDict>> {
    crate::bridge::check_work("replicates", u64::from(replicates), 8)?;
    let check = DiscoveryCheck::FalsePositive { transform: null_transform(transform)?, replicates };
    series_check_dict(py, names, columns, check, None, max_lag, alpha, fdr, ci, seed, threads)
}

/// Alpha-threshold sensitivity grid for PCMCI.
#[pyfunction]
#[pyo3(signature = (
    names, columns, alphas, *, max_lag=1, fdr=false, ci="parcorr", seed=1, threads=None
))]
fn validate_pcmci_alpha_sensitivity(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    alphas: Vec<f64>,
    max_lag: u32,
    fdr: bool,
    ci: &str,
    seed: u64,
    threads: Option<u32>,
) -> PyResult<Py<PyDict>> {
    let base_alpha = alphas.first().copied().unwrap_or(0.05);
    let check = DiscoveryCheck::Alpha { alphas: Arc::from(alphas) };
    series_check_dict(py, names, columns, check, None, max_lag, base_alpha, fdr, ci, seed, threads)
}

/// Max-lag window sensitivity grid for PCMCI.
#[pyfunction]
#[pyo3(signature = (
    names, columns, max_lags, *, alpha=0.05, fdr=false, ci="parcorr", seed=1, threads=None
))]
fn validate_pcmci_lag_sensitivity(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    max_lags: Vec<u32>,
    alpha: f64,
    fdr: bool,
    ci: &str,
    seed: u64,
    threads: Option<u32>,
) -> PyResult<Py<PyDict>> {
    let base_lag = max_lags.first().copied().unwrap_or(1);
    let check = DiscoveryCheck::LagWindow { max_lags: Arc::from(max_lags) };
    series_check_dict(py, names, columns, check, None, base_lag, alpha, fdr, ci, seed, threads)
}

/// CI-test sensitivity grid for PCMCI.
#[pyfunction]
#[pyo3(signature = (
    names, columns, ci_names, *, max_lag=1, alpha=0.05, fdr=false, seed=1, threads=None
))]
fn validate_pcmci_ci_sensitivity(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    ci_names: Vec<String>,
    max_lag: u32,
    alpha: f64,
    fdr: bool,
    seed: u64,
    threads: Option<u32>,
) -> PyResult<Py<PyDict>> {
    let base_ci = ci_names.first().map_or("parcorr", String::as_str).to_string();
    let check = DiscoveryCheck::CiTest {
        ci_names: Arc::from(ci_names.into_iter().map(Arc::<str>::from).collect::<Vec<_>>()),
    };
    series_check_dict(py, names, columns, check, None, max_lag, alpha, fdr, &base_ci, seed, threads)
}

/// PCMCI+ contemporaneous orientation stability under block bootstrap.
#[pyfunction]
#[pyo3(signature = (
    names, columns, *, max_lag=1, alpha=0.05, fdr=false, ci="parcorr",
    replicates=20, block_size=20, seed=1, threads=None
))]
fn validate_pcmci_plus_orientation(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    max_lag: u32,
    alpha: f64,
    fdr: bool,
    ci: &str,
    replicates: u32,
    block_size: usize,
    seed: u64,
    threads: Option<u32>,
) -> PyResult<Py<PyDict>> {
    crate::bridge::check_work("replicates", u64::from(replicates), 8)?;
    let check = DiscoveryCheck::Orientation { replicates, block_size };
    series_check_dict(py, names, columns, check, None, max_lag, alpha, fdr, ci, seed, threads)
}

/// Synthetic-null FPR calibration for PCMCI (independent Gaussian noise).
#[pyfunction]
#[pyo3(signature = (
    *, max_lag=1, alpha=0.05, fdr=false, ci="parcorr",
    n_sim=20, n_obs=100, n_vars=3, seed=1, threads=None
))]
fn validate_synthetic_null_calibration(
    py: Python<'_>,
    max_lag: u32,
    alpha: f64,
    fdr: bool,
    ci: &str,
    n_sim: u32,
    n_obs: usize,
    n_vars: usize,
    seed: u64,
    threads: Option<u32>,
) -> PyResult<Py<PyDict>> {
    let ci = ci.to_string();
    detach_catch(py, move || {
        let params = check_params(max_lag, alpha, fdr, &ci)?;
        let ctx = py_execution_context(seed, crate::resolve_user_threads(threads));
        let validation = antecedent::analysis::discovery_validation::validate_synthetic_null(
            params, ci, n_sim, n_obs, n_vars, &ctx,
        )
        .map_err(py_err)?;
        let antecedent::analysis::discovery_validation::DiscoveryCheckReport::NullCalibration(
            report,
        ) = validation.report()
        else {
            return Err(crate::value_err("the synthetic-null check returned another report"));
        };
        Python::attach(|py| null_calibration_dict(py, report))
    })
}

fn multi_env_from_batches(
    names: &[String],
    env_batches: &[crate::ColumnBatch],
) -> PyResult<MultiEnvironmentData> {
    let mut series_list = Vec::with_capacity(env_batches.len());
    for batch in env_batches {
        let (series, _) = series_from_batch(batch)?;
        series_list.push(series);
    }
    let _ = names;
    MultiEnvironmentData::try_new(Arc::from(series_list)).map_err(py_err)
}

/// The environment-holdout check of a J-PCMCI+ search over the environments, through the
/// compiled `DiscoveryValidation` route.
fn compiled_environment_check(
    names: &[String],
    batches: &[crate::ColumnBatch],
    max_lag: u32,
    alpha: f64,
    fdr: bool,
    ci: &str,
    n_discovery: usize,
    ctx: &antecedent::prelude::ExecutionContext,
) -> PyResult<PreparedDiscoveryValidation> {
    let multi = multi_env_from_batches(names, batches)?;
    let params = check_params(max_lag, alpha, fdr, ci)?;
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the variable count is the number of series columns, far below 2^32"
    )]
    let variables: Vec<VariableId> = (0..names.len() as u32).map(VariableId::from_raw).collect();
    let study = antecedent::Study::series_multi(multi)
        .discovery(antecedent::DiscoverySpec::jpcmci_plus(params, ci), variables)
        .build()
        .map_err(py_err)?;
    study
        .prepare_discovery_validation(DiscoveryCheck::EnvironmentHoldout { n_discovery }, ctx)
        .map_err(py_err)
}

/// Environment-holdout link agreement under J-PCMCI+.
#[pyfunction]
#[pyo3(signature = (
    names, env_columns, *, max_lag=1, alpha=0.05, fdr=false, ci="parcorr",
    n_discovery=1, seed=1, threads=None
))]
fn validate_environment_holdout(
    py: Python<'_>,
    names: Vec<String>,
    env_columns: Vec<Vec<NumericColumn<'_>>>,
    max_lag: u32,
    alpha: f64,
    fdr: bool,
    ci: &str,
    n_discovery: usize,
    seed: u64,
    threads: Option<u32>,
) -> PyResult<Py<PyDict>> {
    if env_columns.is_empty() {
        return Err(crate::value_err("env_columns needs ≥1 environment"));
    }
    let mut batches = Vec::with_capacity(env_columns.len());
    for cols in &env_columns {
        batches.push(numeric_columns_to_batch(&names, cols)?);
    }
    let ci = ci.to_string();
    drop(env_columns);
    detach_catch(py, move || {
        let ctx = py_execution_context(seed, crate::resolve_user_threads(threads));
        let validation = compiled_environment_check(
            &names,
            &batches,
            max_lag,
            alpha,
            fdr,
            &ci,
            n_discovery,
            &ctx,
        )?;
        let validation = validation.run(&ctx).map_err(py_err)?;
        Python::attach(|py| report_dict(py, &names, validation.report()))
    })
}

/// Per-regime block-bootstrap stability under fixed RPCMCI labels.
#[pyfunction]
#[pyo3(signature = (
    names, columns, regimes, *, max_lag=1, alpha=0.05, fdr=false, ci="parcorr",
    replicates=10, block_size=20, seed=1, threads=None
))]
fn validate_regime_stability(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    regimes: Vec<u32>,
    max_lag: u32,
    alpha: f64,
    fdr: bool,
    ci: &str,
    replicates: u32,
    block_size: usize,
    seed: u64,
    threads: Option<u32>,
) -> PyResult<Py<PyDict>> {
    crate::bridge::check_work("replicates", u64::from(replicates), 8)?;
    let check = DiscoveryCheck::RegimeStability { replicates, block_size };
    series_check_dict(
        py,
        names,
        columns,
        check,
        Some(regimes),
        max_lag,
        alpha,
        fdr,
        ci,
        seed,
        threads,
    )
}

fn false_positive_dict(py: Python<'_>, report: &FalsePositiveCheckReport) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item(
        "method",
        match report.method {
            NullTransform::ColumnPermute => "permute",
            NullTransform::PhaseRandomize => "phase",
        },
    )?;
    d.set_item("replicates", report.replicates)?;
    d.set_item("mean_edge_count", report.mean_edge_count)?;
    d.set_item("empirical_fpr", report.empirical_fpr)?;
    d.set_item("passed", report.passed)?;
    Ok(d.unbind())
}

fn orientation_dict(
    py: Python<'_>,
    names: &[String],
    report: &OrientationStabilityReport,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    let mut directed = Vec::with_capacity(report.directed.len());
    for ls in report.directed.iter() {
        let entry = PyDict::new(py);
        entry.set_item("link", link_dict(py, names, ls.link)?)?;
        entry.set_item("frequency", ls.frequency)?;
        directed.push(entry);
    }
    let mut undirected = Vec::with_capacity(report.undirected.len());
    for u in report.undirected.iter() {
        let entry = PyDict::new(py);
        let a = names.get(u.a.as_usize()).cloned().unwrap_or_else(|| format!("var{}", u.a.raw()));
        let b = names.get(u.b.as_usize()).cloned().unwrap_or_else(|| format!("var{}", u.b.raw()));
        entry.set_item("a", a)?;
        entry.set_item("b", b)?;
        entry.set_item("frequency", u.frequency)?;
        undirected.push(entry);
    }
    d.set_item("directed", directed)?;
    d.set_item("undirected", undirected)?;
    d.set_item("conflict_rate", report.conflict_rate)?;
    d.set_item("replicates", report.replicates)?;
    d.set_item("block_size", report.block_size)?;
    Ok(d.unbind())
}

fn null_calibration_dict(py: Python<'_>, report: &NullCalibrationReport) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("alpha", report.alpha)?;
    d.set_item("n_sim", report.n_sim)?;
    d.set_item("empirical_fpr", report.empirical_fpr)?;
    d.set_item("se", report.se)?;
    d.set_item("within_band", report.within_band)?;
    d.set_item("band_tol", report.band_tol)?;
    Ok(d.unbind())
}

fn environment_holdout_dict(
    py: Python<'_>,
    names: &[String],
    report: &EnvironmentHoldoutReport,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    let disc: Vec<_> =
        report.discovery_links.iter().map(|l| link_dict(py, names, *l)).collect::<PyResult<_>>()?;
    let hold: Vec<_> =
        report.holdout_links.iter().map(|l| link_dict(py, names, *l)).collect::<PyResult<_>>()?;
    d.set_item("discovery_links", disc)?;
    d.set_item("holdout_links", hold)?;
    d.set_item("shared_frequency", report.shared_frequency)?;
    d.set_item("jaccard", report.jaccard)?;
    Ok(d.unbind())
}

fn regime_stability_dict(
    py: Python<'_>,
    names: &[String],
    report: &RegimeStabilityReport,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    let per = PyDict::new(py);
    for (rid, sub) in &report.per_regime {
        per.set_item(rid.raw(), discovery_stability_dict(py, names, sub)?)?;
    }
    d.set_item("per_regime", per)?;
    d.set_item("replicates", report.replicates)?;
    d.set_item("block_size", report.block_size)?;
    Ok(d.unbind())
}

// --- Compiled checks: the same validators run on a study's own temporal search ---

/// The search parameters the direct validators fix: the default conditioning-set bound, no
/// background knowledge and no multi-dataset constraints.
fn check_params(
    max_lag: u32,
    alpha: f64,
    fdr: bool,
    ci: &str,
) -> PyResult<antecedent::discovery::DiscoverParams> {
    Ok(antecedent::discovery::DiscoverParams {
        max_lag,
        alpha,
        fdr: fdr.then(antecedent::inference::FdrAdjustment::bh),
        ci: resolve_ci(ci, None).map_err(py_err)?,
        multi_dataset: MultiDatasetConstraints::default(),
        max_cond_size: DEFAULT_MAX_COND_SIZE,
        knowledge: antecedent::discovery::BackgroundKnowledge::default(),
    })
}

fn null_transform(transform: &str) -> PyResult<NullTransform> {
    match transform.to_ascii_lowercase().as_str() {
        "permute" | "column_permute" => Ok(NullTransform::ColumnPermute),
        "phase" | "phase_randomize" => Ok(NullTransform::PhaseRandomize),
        other => Err(crate::value_err(format!("unknown transform={other:?}; use permute|phase"))),
    }
}

/// The check `name` with its options.
fn check_of(
    name: &str,
    replicates: u32,
    block_size: usize,
    transform: &str,
    alphas: Option<Vec<f64>>,
    max_lags: Option<Vec<u32>>,
    ci_names: Option<Vec<String>>,
    n_sim: u32,
    n_obs: usize,
    n_vars: usize,
) -> PyResult<DiscoveryCheck> {
    let grid = |what: &str| crate::value_err(format!("the {name} check needs {what}"));
    Ok(match name {
        "block_bootstrap" => DiscoveryCheck::BlockBootstrap { replicates, block_size },
        "false_positive" => {
            DiscoveryCheck::FalsePositive { transform: null_transform(transform)?, replicates }
        }
        "alpha" => {
            DiscoveryCheck::Alpha { alphas: Arc::from(alphas.ok_or_else(|| grid("alphas"))?) }
        }
        "lag_window" => DiscoveryCheck::LagWindow {
            max_lags: Arc::from(max_lags.ok_or_else(|| grid("max_lags"))?),
        },
        "ci_test" => DiscoveryCheck::CiTest {
            ci_names: Arc::from(
                ci_names
                    .ok_or_else(|| grid("ci_names"))?
                    .into_iter()
                    .map(Arc::<str>::from)
                    .collect::<Vec<_>>(),
            ),
        },
        "orientation" => DiscoveryCheck::Orientation { replicates, block_size },
        "synthetic_null" => DiscoveryCheck::SyntheticNull { n_sim, n_obs, n_vars },
        "regime_stability" => DiscoveryCheck::RegimeStability { replicates, block_size },
        other => {
            return Err(crate::value_err(format!(
                "unknown check={other:?}; use block_bootstrap|false_positive|alpha|lag_window|\
                 ci_test|orientation|synthetic_null|regime_stability (environment_holdout runs \
                 on environments)"
            )));
        }
    })
}

/// The report of a check as the direct validator's dictionary.
fn report_dict(
    py: Python<'_>,
    names: &[String],
    report: &DiscoveryCheckReport,
) -> PyResult<Py<PyDict>> {
    Ok(match report {
        DiscoveryCheckReport::Stability(report) => discovery_stability_dict(py, names, report)?,
        DiscoveryCheckReport::FalsePositive(report) => false_positive_dict(py, report)?,
        DiscoveryCheckReport::Orientation(report) => orientation_dict(py, names, report)?,
        DiscoveryCheckReport::NullCalibration(report) => null_calibration_dict(py, report)?,
        DiscoveryCheckReport::EnvironmentHoldout(report) => {
            environment_holdout_dict(py, names, report)?
        }
        DiscoveryCheckReport::RegimeStability(report) => regime_stability_dict(py, names, report)?,
        _ => {
            return Err(crate::value_err("the check returned a report this binding does not read"));
        }
    })
}

fn check_dict(
    py: Python<'_>,
    names: &[String],
    validation: &antecedent::analysis::discovery_validation::DiscoveryValidation,
) -> PyResult<Py<PyDict>> {
    let report = report_dict(py, names, validation.report())?;
    let d = report.bind(py);
    d.set_item("check", validation.check().id())?;
    d.set_item("route", validation.lowered().route())?;
    d.set_item("program", validation.lowered_identity().to_hex())?;
    Ok(report)
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedDiscoveryCheck {
    plan: PreparedDiscoveryValidation,
    names: Vec<String>,
    replicates: Option<u32>,
}

#[derive(IntoPyObject)]
enum CheckOutput {
    Plan(Py<PreparedDiscoveryCheck>),
    Report(Py<PyDict>),
}

impl PreparedDiscoveryCheck {
    fn report(&self, ctx: &antecedent::prelude::ExecutionContext) -> PyResult<Py<PyDict>> {
        let validation = self.plan.run(ctx).map_err(py_err)?;
        Python::attach(|py| check_dict(py, &self.names, &validation))
    }

    fn dispatch(
        self,
        prepare_only: bool,
        ctx: &antecedent::prelude::ExecutionContext,
    ) -> PyResult<CheckOutput> {
        if prepare_only {
            Python::attach(|py| Py::new(py, self).map(CheckOutput::Plan))
        } else {
            self.report(ctx).map(CheckOutput::Report)
        }
    }
}

#[pymethods]
impl PreparedDiscoveryCheck {
    #[pyo3(signature = (*, seed=1, threads=None))]
    fn run(&self, py: Python<'_>, seed: u64, threads: Option<u32>) -> PyResult<Py<PyDict>> {
        if let Some(count) = self.replicates {
            crate::bridge::check_work("replicates", u64::from(count), 8)?;
        }
        detach_catch(py, || {
            let ctx = py_execution_context(seed, crate::resolve_user_threads(threads));
            self.report(&ctx)
        })
    }
}

/// A validation check of a temporal search over one series, through the compiled
/// `DiscoveryValidation` route: the study searches with PCMCI (PCMCI+ for `orientation`,
/// regime PCMCI over `regimes` for `regime_stability`) at the given parameters, and the check
/// runs that search's engine on the series.
#[pyfunction]
#[pyo3(signature = (
    names, columns, check, *, max_lag=1, alpha=0.05, fdr=false, ci="parcorr",
    replicates=20, block_size=20, transform="permute", alphas=None, max_lags=None,
    ci_names=None, n_sim=20, n_obs=100, n_vars=3, regimes=None, seed=1, threads=None, prepare_only=false
))]
fn discovery_validation_run(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    check: &str,
    max_lag: u32,
    alpha: f64,
    fdr: bool,
    ci: &str,
    replicates: u32,
    block_size: usize,
    transform: &str,
    alphas: Option<Vec<f64>>,
    max_lags: Option<Vec<u32>>,
    ci_names: Option<Vec<String>>,
    n_sim: u32,
    n_obs: usize,
    n_vars: usize,
    regimes: Option<Vec<u32>>,
    seed: u64,
    threads: Option<u32>,
    prepare_only: bool,
) -> PyResult<CheckOutput> {
    crate::bridge::check_work("replicates", u64::from(replicates), 8)?;
    let check = check_of(
        &check.to_ascii_lowercase(),
        replicates,
        block_size,
        transform,
        alphas,
        max_lags,
        ci_names,
        n_sim,
        n_obs,
        n_vars,
    )?;
    let batch = numeric_columns_to_batch(&names, &columns)?;
    let ci = ci.to_string();
    drop(columns);
    detach_catch(py, move || {
        let (series, variables) = series_from_batch(&batch)?;
        let ctx = py_execution_context(seed, crate::resolve_user_threads(threads));
        let validation = compiled_series_check(
            series, variables, check, regimes, max_lag, alpha, fdr, &ci, &ctx,
        )?;
        PreparedDiscoveryCheck { plan: validation, names, replicates: Some(replicates) }
            .dispatch(prepare_only, &ctx)
    })
}

/// The environment-holdout check of a J-PCMCI+ search over environments, through the compiled
/// `DiscoveryValidation` route.
#[pyfunction]
#[pyo3(signature = (
    names, env_columns, *, max_lag=1, alpha=0.05, fdr=false, ci="parcorr",
    n_discovery=1, seed=1, threads=None, prepare_only=false
))]
fn discovery_validation_run_environments(
    py: Python<'_>,
    names: Vec<String>,
    env_columns: Vec<Vec<NumericColumn<'_>>>,
    max_lag: u32,
    alpha: f64,
    fdr: bool,
    ci: &str,
    n_discovery: usize,
    seed: u64,
    threads: Option<u32>,
    prepare_only: bool,
) -> PyResult<CheckOutput> {
    if env_columns.is_empty() {
        return Err(crate::value_err("env_columns needs ≥1 environment"));
    }
    let mut batches = Vec::with_capacity(env_columns.len());
    for cols in &env_columns {
        batches.push(numeric_columns_to_batch(&names, cols)?);
    }
    let ci = ci.to_string();
    drop(env_columns);
    detach_catch(py, move || {
        let ctx = py_execution_context(seed, crate::resolve_user_threads(threads));
        let validation = compiled_environment_check(
            &names,
            &batches,
            max_lag,
            alpha,
            fdr,
            &ci,
            n_discovery,
            &ctx,
        )?;
        PreparedDiscoveryCheck { plan: validation, names, replicates: None }
            .dispatch(prepare_only, &ctx)
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PreparedDiscoveryCheck>()?;
    m.add_function(wrap_pyfunction!(validate_pcmci_block_bootstrap, m)?)?;
    m.add_function(wrap_pyfunction!(validate_pcmci_false_positive, m)?)?;
    m.add_function(wrap_pyfunction!(validate_pcmci_alpha_sensitivity, m)?)?;
    m.add_function(wrap_pyfunction!(validate_pcmci_lag_sensitivity, m)?)?;
    m.add_function(wrap_pyfunction!(validate_pcmci_ci_sensitivity, m)?)?;
    m.add_function(wrap_pyfunction!(validate_pcmci_plus_orientation, m)?)?;
    m.add_function(wrap_pyfunction!(validate_synthetic_null_calibration, m)?)?;
    m.add_function(wrap_pyfunction!(validate_environment_holdout, m)?)?;
    m.add_function(wrap_pyfunction!(validate_regime_stability, m)?)?;
    m.add_function(wrap_pyfunction!(discovery_validation_run, m)?)?;
    m.add_function(wrap_pyfunction!(discovery_validation_run_environments, m)?)?;
    Ok(())
}
