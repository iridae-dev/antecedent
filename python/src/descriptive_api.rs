//! Python binding for the descriptive raw-versus-adjusted comparison and the declared
//! reporting-scale transform.
//!
//! Each computation runs through its compiled program (`DescriptiveComparison` family,
//! `antecedent::analysis::descriptive_programs`), which calls the same kernel with the same
//! inputs and returns its result unchanged; the kernel's refusals reach Python as before.
use crate::transport_common::execution_context;
use antecedent::analysis::descriptive_programs::{
    DescriptiveOutcome, DescriptiveProgramError, DescriptiveRequest, compile_descriptive,
};
use antecedent::estimate::{
    AdjustedEstimate, Availability, EstimationError, MeanPair, RawContrast, ReportingScale,
    ReportingTransform,
};
use pyo3::prelude::*;

fn estimation_err(error: EstimationError) -> PyErr {
    match error {
        EstimationError::Refused { code, message } => crate::refusal(code, message),
        other => crate::value_err(other.to_string()),
    }
}

fn program_err(error: DescriptiveProgramError) -> PyErr {
    match error {
        DescriptiveProgramError::Estimation(error) => estimation_err(error),
        DescriptiveProgramError::NotSupported(refusal) => crate::not_supported_err(&refusal),
        other => crate::refusal("public_builder_reentry", other.to_string()),
    }
}

/// Compile `request` and evaluate it with `ctx`.
fn evaluate(
    request: DescriptiveRequest,
    ctx: &antecedent::prelude::ExecutionContext,
) -> PyResult<DescriptiveOutcome> {
    compile_descriptive(request, ctx).and_then(|program| program.evaluate(ctx)).map_err(program_err)
}

fn unexpected() -> PyErr {
    crate::value_err("the compiled descriptive program returned another result kind")
}

/// `(count, mean, sum of squared deviations)` of one arm.
type Arm = (usize, f64, f64);

/// The raw contrast beside an adjusted estimate:
/// `(active arm, control arm, raw difference, raw Welch SE or None, gap = raw - adjusted)`.
type Comparison = (Arm, Arm, f64, Option<f64>, f64);

fn arm(summary: &antecedent::estimate::ArmSummary) -> Arm {
    (summary.n, summary.mean, summary.m2)
}

fn raw_se(raw: &RawContrast) -> Option<f64> {
    raw.se.available().copied()
}

/// Raw versus adjusted contrast of the same declared estimand coding. The adjusted estimate
/// declares its scale, levels and population; any coding other than a 1-versus-0 difference
/// of means on the all-observed population is refused before data are read.
#[pyfunction]
#[pyo3(signature=(outcome, treatment, adjusted_estimate, *, adjusted_se=None, scale, active, control, all_observed, cancel=None))]
#[allow(clippy::too_many_arguments, clippy::needless_pass_by_value)]
fn raw_vs_adjusted(
    py: Python<'_>,
    outcome: Vec<f64>,
    treatment: Vec<f64>,
    adjusted_estimate: f64,
    adjusted_se: Option<f64>,
    scale: &str,
    active: f64,
    control: f64,
    all_observed: bool,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<Comparison> {
    let adjusted = AdjustedEstimate {
        estimate: adjusted_estimate,
        se: adjusted_se,
        active,
        control,
        scale: ReportingScale::parse(scale).map_err(estimation_err)?,
        all_observed_population: all_observed,
    };
    let ctx = execution_context(0, None, cancel);
    crate::detach_catch(py, move || {
        let DescriptiveOutcome::Comparison(comparison) = evaluate(
            DescriptiveRequest::CompareRawAdjusted { outcome, treatment, adjusted },
            &ctx,
        )?
        else {
            return Err(unexpected());
        };
        let raw = &comparison.raw;
        Ok((arm(&raw.active), arm(&raw.control), raw.difference, raw_se(raw), comparison.gap))
    })
}

/// Re-derive a raw contrast from its stored arm sufficient statistics:
/// `(difference, Welch SE or None)`.
#[pyfunction]
fn raw_contrast_from_arms(active: Arm, control: Arm) -> (f64, Option<f64>) {
    let summary = |(n, mean, m2): Arm| antecedent::estimate::ArmSummary { n, mean, m2 };
    let raw = RawContrast::from_arms(summary(active), summary(control));
    (raw.difference, raw_se(&raw))
}

/// A column attribution of the gap is always refused.
#[pyfunction]
fn attribute_gap_to_columns() -> PyResult<()> {
    Err(estimation_err(antecedent::refusal::column_attribution_unsupported()))
}

/// `(values, gradients, covariance)` of a transformed family; the covariance is column-major
/// `k x k` or `None` when the source carries no joint covariance.
/// The fourth element holds the equal-tailed delta-method Wald interval of each scale at the
/// requested level (empty without a level; `None` for a scale without a covariance), and the
/// fifth the calibration slot (JSON) that annotates those intervals.
/// The sixth holds the delta-method standard error of each scale (`None` without a covariance).
type Transformed = (
    Vec<f64>,
    Vec<(f64, f64)>,
    Option<Vec<f64>>,
    Vec<Option<(f64, f64)>>,
    Option<String>,
    Vec<Option<f64>>,
);

fn check_level(level: Option<f64>) -> PyResult<()> {
    match level {
        Some(level) if !(level > 0.0 && level < 1.0) => {
            Err(crate::value_err("level must lie strictly between 0 and 1"))
        }
        _ => Ok(()),
    }
}

fn transformed(transform: &ReportingTransform, level: Option<f64>) -> Transformed {
    let intervals: Vec<Option<(f64, f64)>> = level.map_or_else(Vec::new, |level| {
        (0..transform.contrasts.len()).map(|i| transform.interval(i, level)).collect()
    });
    // No coverage record describes the delta-method interval of a reporting transform, so
    // its slot is `not_measured`; the interval is reported regardless.
    let slot = level.map(|_| {
        serde_json::to_string(&antecedent::io::contract_section::CalibrationSlotWire::not_measured(
            antecedent::io::calibration::CONSTRUCTION_NOT_MEASURED,
        ))
        .unwrap_or_default()
    });
    (
        transform.contrasts.iter().map(|c| c.value).collect(),
        transform.contrasts.iter().map(|c| (c.gradient[0], c.gradient[1])).collect(),
        match &transform.covariance {
            Availability::Available(values) => Some(values.clone()),
            Availability::Unavailable(_) => None,
        },
        intervals,
        slot,
        (0..transform.contrasts.len()).map(|i| transform.se(i)).collect(),
    )
}

fn parse_scales(scales: &[String]) -> PyResult<Vec<ReportingScale>> {
    scales.iter().map(|name| ReportingScale::parse(name).map_err(estimation_err)).collect()
}

/// Put a mean-outcome pair on the declared scales. `covariance` is
/// `(var(active), cov, var(control))` as the source published it, or `None`. A `level`
/// returns the delta-method Wald interval of each scale with its calibration slot.
#[pyfunction]
#[pyo3(signature=(mean_active, mean_control, scales, *, covariance=None, level=None))]
#[allow(clippy::needless_pass_by_value)]
fn transform_mean_pair(
    mean_active: f64,
    mean_control: f64,
    scales: Vec<String>,
    covariance: Option<(f64, f64, f64)>,
    level: Option<f64>,
) -> PyResult<Transformed> {
    check_level(level)?;
    let pair = MeanPair::new(mean_active, mean_control, covariance.map(|(a, c, b)| [a, c, b]));
    let scales = parse_scales(&scales)?;
    let ctx = execution_context(0, None, None);
    let DescriptiveOutcome::Transform(transform) =
        evaluate(DescriptiveRequest::TransformMeanPair { pair, scales }, &ctx)?
    else {
        return Err(unexpected());
    };
    Ok(transformed(&transform, level))
}

/// Put the raw arm means of a binary-treatment sample on the declared scales, with the
/// independent-groups covariance of the two arm means. Returns the arm summaries and the
/// transformed family.
#[pyfunction]
#[pyo3(signature=(outcome, treatment, scales, *, level=None, cancel=None))]
#[allow(clippy::needless_pass_by_value)]
fn transform_raw_arms(
    py: Python<'_>,
    outcome: Vec<f64>,
    treatment: Vec<f64>,
    scales: Vec<String>,
    level: Option<f64>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<(Arm, Arm, Transformed)> {
    check_level(level)?;
    let scales = parse_scales(&scales)?;
    let ctx = execution_context(0, None, cancel);
    crate::detach_catch(py, move || {
        let DescriptiveOutcome::RawArmsTransform(raw, transform) =
            evaluate(DescriptiveRequest::RawArmsTransform { outcome, treatment, scales }, &ctx)?
        else {
            return Err(unexpected());
        };
        Ok((arm(&raw.active), arm(&raw.control), transformed(&transform, level)))
    })
}

/// The exceedance event `1{y > c}` of an outcome at each threshold, one vector per threshold;
/// a missing outcome stays missing. Handed to an external learner as the outcome column.
#[pyfunction]
#[allow(clippy::needless_pass_by_value)]
fn exceedance_outcome(
    py: Python<'_>,
    outcome: Vec<f64>,
    thresholds: Vec<f64>,
) -> Vec<Bound<'_, numpy::PyArray1<f64>>> {
    thresholds
        .into_iter()
        .map(|threshold| {
            numpy::PyArray1::from_vec(
                py,
                antecedent::estimate::exceedance_indicator(&outcome, threshold),
            )
        })
        .collect()
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(raw_vs_adjusted, module)?)?;
    module.add_function(wrap_pyfunction!(attribute_gap_to_columns, module)?)?;
    module.add_function(wrap_pyfunction!(raw_contrast_from_arms, module)?)?;
    module.add_function(wrap_pyfunction!(transform_mean_pair, module)?)?;
    module.add_function(wrap_pyfunction!(transform_raw_arms, module)?)?;
    module.add_function(wrap_pyfunction!(exceedance_outcome, module)?)?;
    Ok(())
}
