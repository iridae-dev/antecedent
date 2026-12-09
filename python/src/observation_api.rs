//! Python boundary for explicit outcome-observation mechanisms.

use crate::NumericColumn;
use std::sync::Arc;

use antecedent::data::TableView;
use antecedent::estimate::{
    ObservationEstimatorOptions, ObservationMechanismEstimator, SelectedOutcomeCorrection,
};
use antecedent::prelude::VariableId;
use antecedent::query::{
    CausalQuery, ContinuousDomain, GridSpec, ObservationAssumption, ObservationSpec,
    ResponseFunctional, ResponseQuery,
};
use pyo3::{prelude::*, types::PyList};

use crate::{dag_from_named_edges, detach_catch, numeric_columns_to_batch, py_err};

#[pyclass(skip_from_py_object)]
pub(crate) struct ObservationAdjustedOutcomeResult {
    values: Arc<[f64]>,
    #[pyo3(get)]
    weights: Vec<f64>,
    #[pyo3(get)]
    method: String,
}

#[pymethods]
impl ObservationAdjustedOutcomeResult {
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.values.iter().copied())
    }
}

#[pyclass(skip_from_py_object)]
pub(crate) struct ObservationResponseResult {
    #[pyo3(get)]
    treatments: Vec<String>,
    #[pyo3(get)]
    outcomes: Vec<String>,
    #[pyo3(get)]
    points: Vec<Vec<f64>>,
    #[pyo3(get)]
    values: Vec<Vec<f64>>,
    #[pyo3(get)]
    scalar: Option<f64>,
    #[pyo3(get)]
    matrix: Option<Vec<Vec<f64>>>,
    #[pyo3(get)]
    uncertainty_kind: String,
    #[pyo3(get)]
    lower: Option<Vec<Vec<f64>>>,
    #[pyo3(get)]
    upper: Option<Vec<Vec<f64>>>,
    #[pyo3(get)]
    level: Option<f64>,
    #[pyo3(get)]
    standard_error: Option<f64>,
    #[pyo3(get)]
    replicates: Option<u32>,
    #[pyo3(get)]
    artifact_id: Option<String>,
    #[pyo3(get)]
    support_status: String,
    #[pyo3(get)]
    support_minima: Vec<f64>,
    #[pyo3(get)]
    support_maxima: Vec<f64>,
    #[pyo3(get)]
    support_point_status: Vec<String>,
    #[pyo3(get)]
    diagnostic_ids: Vec<String>,
    #[pyo3(get)]
    diagnostic_values: Vec<Vec<f64>>,
    #[pyo3(get)]
    diagnostic_details: Vec<String>,
    #[pyo3(get)]
    diagnostic_scopes: Vec<String>,
    #[pyo3(get)]
    warnings: Vec<String>,
    #[pyo3(get)]
    identification: String,
    #[pyo3(get)]
    adjustment_set: Vec<String>,
    #[pyo3(get)]
    assumptions: Vec<String>,
    #[pyo3(get)]
    provenance_id: String,
}

#[derive(Clone)]
pub(crate) struct ObservationArgs {
    pub(crate) kind: String,
    pub(crate) latent: String,
    pub(crate) observed: Option<String>,
    pub(crate) censoring: Option<String>,
    pub(crate) event: Option<String>,
    pub(crate) lower: Option<String>,
    pub(crate) upper: Option<String>,
    pub(crate) indicator: Option<String>,
    pub(crate) assumption_kind: String,
    pub(crate) assumption_variables: Vec<String>,
    pub(crate) structural_model: Option<String>,
}

#[pyfunction]
#[pyo3(signature = (
    names, columns, treatment, outcome, observation_kind, latent, *, observed=None,
    censoring=None, event=None, lower=None, upper=None, indicator=None,
    assumption_kind, assumption_variables=Vec::new(), structural_model=None,
    delayed_entry=None, correction="aipw", observation_probability_floor=None,
    censoring_survival_floor=0.01, crossfit_folds=5
))]
#[allow(clippy::too_many_arguments)]
fn observation_adjusted_outcome(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    treatment: String,
    outcome: String,
    observation_kind: String,
    latent: String,
    observed: Option<String>,
    censoring: Option<String>,
    event: Option<String>,
    lower: Option<String>,
    upper: Option<String>,
    indicator: Option<String>,
    assumption_kind: String,
    assumption_variables: Vec<String>,
    structural_model: Option<String>,
    delayed_entry: Option<String>,
    correction: &str,
    observation_probability_floor: Option<f64>,
    censoring_survival_floor: f64,
    crossfit_folds: usize,
) -> PyResult<ObservationAdjustedOutcomeResult> {
    let batch = numeric_columns_to_batch(&names, &columns)?;
    drop(columns);
    let correction = parse_correction(correction)?;
    let args = ObservationArgs {
        kind: observation_kind,
        latent,
        observed,
        censoring,
        event,
        lower,
        upper,
        indicator,
        assumption_kind,
        assumption_variables,
        structural_model,
    };
    // Built on the calling thread: the Execution's policy (memory limit, work limits) is
    // thread-local and does not follow the detached call. The crossfit folds are assigned by
    // row position, so no draw reads the seed.
    let ctx = crate::execution_api::context(0);
    detach_catch(py, move || {
        let loaded = batch.loaded()?;
        let data = loaded.data;
        let query =
            build_query(data.schema(), &treatment, &outcome, &args, Arc::from([0.0_f64, 1.0_f64]))?;
        let delayed_entry = delayed_entry
            .as_deref()
            .map(|name| data.schema().id_of(name).map_err(py_err))
            .transpose()?;
        let estimator = ObservationMechanismEstimator::new(ObservationEstimatorOptions {
            selected_correction: correction,
            observation_probability_floor,
            censoring_survival_floor,
            crossfit_folds,
        });
        let adjusted = antecedent::Study::compile_observation_adjusted_outcome(
            &data,
            &query,
            delayed_entry,
            estimator.options,
            &ctx,
        )
        .and_then(|compiled| compiled.adjust(&ctx))
        .map_err(py_err)?;
        Ok(ObservationAdjustedOutcomeResult {
            values: adjusted.values,
            weights: adjusted.weights,
            method: adjusted.method.to_string(),
        })
    })
}

#[pyfunction]
#[pyo3(signature = (
    names, columns, edges, treatment, outcome, grid, observation_kind, latent, *,
    observed=None, censoring=None, event=None, lower=None, upper=None, indicator=None,
    assumption_kind, assumption_variables=Vec::new(), structural_model=None,
    delayed_entry=None, correction="aipw", observation_probability_floor=None,
    censoring_survival_floor=0.01, crossfit_folds=5, accepted=false, seed=1, threads=None,
    options=None
))]
#[allow(clippy::too_many_arguments)]
fn prepare_observation_response(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    edges: Vec<(String, String)>,
    treatment: String,
    outcome: String,
    grid: Vec<f64>,
    observation_kind: String,
    latent: String,
    observed: Option<String>,
    censoring: Option<String>,
    event: Option<String>,
    lower: Option<String>,
    upper: Option<String>,
    indicator: Option<String>,
    assumption_kind: String,
    assumption_variables: Vec<String>,
    structural_model: Option<String>,
    delayed_entry: Option<String>,
    correction: &str,
    observation_probability_floor: Option<f64>,
    censoring_survival_floor: f64,
    crossfit_folds: usize,
    accepted: bool,
    seed: u64,
    threads: Option<u32>,
    options: Option<Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<crate::prepared_api::PyPreparedAnalysis> {
    let mut opts = crate::prepared_options::PrepareOptions::parse(options.as_ref())?;
    opts.refuse_unread_declarations("an observation-corrected response")?;
    let batch = numeric_columns_to_batch(&names, &columns)?;
    drop(columns);
    let correction = parse_correction(correction)?;
    let args = ObservationArgs {
        kind: observation_kind,
        latent,
        observed,
        censoring,
        event,
        lower,
        upper,
        indicator,
        assumption_kind,
        assumption_variables,
        structural_model,
    };
    detach_catch(py, move || {
        let loaded = batch.loaded()?;
        let data = loaded.data;
        let dag = dag_from_named_edges(data.schema(), &edges)?;
        let query = build_query(data.schema(), &treatment, &outcome, &args, Arc::from(grid))?;
        let delayed_entry = delayed_entry
            .as_deref()
            .map(|name| data.schema().id_of(name).map_err(py_err))
            .transpose()?;
        let builder = if accepted {
            antecedent::Study::tabular(data.clone()).graph(antecedent::AcceptedGraph::from(dag))
        } else {
            antecedent::Study::tabular(data.clone()).graph(dag)
        };
        let mut query = query;
        if let Some(population) = opts.target_population.clone() {
            query.target_population = population;
        }
        let mut builder = opts
            .apply(builder.query(CausalQuery::Response(query)))
            .observation_options(ObservationEstimatorOptions {
                selected_correction: correction,
                observation_probability_floor,
                censoring_survival_floor,
                crossfit_folds,
            });
        if let Some(entry) = delayed_entry {
            builder = builder.observation_delayed_entry(entry);
        }
        let study = opts.apply_inference(builder)?.build().map_err(py_err)?;
        let prepared = study.prepare(&opts.ctx(seed, threads)).map_err(py_err)?;
        Ok(crate::prepared_api::PyPreparedAnalysis::from_study(prepared, names))
    })
}

#[pyfunction]
#[pyo3(signature = (
    names, columns, treatment, outcome, observation_kind, latent, means, sigma, *,
    observed=None, censoring=None, event=None, lower=None, upper=None, indicator=None,
    assumption_kind, assumption_variables=Vec::new(), structural_model=None
))]
#[allow(clippy::too_many_arguments)]
fn gaussian_observation_log_likelihood(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    treatment: String,
    outcome: String,
    observation_kind: String,
    latent: String,
    means: Vec<f64>,
    sigma: f64,
    observed: Option<String>,
    censoring: Option<String>,
    event: Option<String>,
    lower: Option<String>,
    upper: Option<String>,
    indicator: Option<String>,
    assumption_kind: String,
    assumption_variables: Vec<String>,
    structural_model: Option<String>,
) -> PyResult<f64> {
    let batch = numeric_columns_to_batch(&names, &columns)?;
    drop(columns);
    let args = ObservationArgs {
        kind: observation_kind,
        latent,
        observed,
        censoring,
        event,
        lower,
        upper,
        indicator,
        assumption_kind,
        assumption_variables,
        structural_model,
    };
    detach_catch(py, move || {
        let loaded = batch.loaded()?;
        let data = loaded.data;
        let query =
            build_query(data.schema(), &treatment, &outcome, &args, Arc::from([0.0_f64, 1.0_f64]))?;
        ObservationMechanismEstimator::default()
            .gaussian_log_likelihood(&data, &query, &means, sigma)
            .map_err(py_err)
    })
}

fn build_query(
    schema: &antecedent::prelude::CausalSchema,
    treatment: &str,
    outcome: &str,
    args: &ObservationArgs,
    grid: Arc<[f64]>,
) -> PyResult<ResponseQuery> {
    if outcome != args.latent {
        return Err(crate::value_err(
            "response query outcome must equal the observation mechanism's latent outcome",
        ));
    }
    let treatment = schema.id_of(treatment).map_err(py_err)?;
    let latent = schema.id_of(&args.latent).map_err(py_err)?;
    if treatment == latent {
        return Err(crate::value_err("treatment and outcome must be distinct"));
    }
    let functional = ResponseFunctional::MeanCurve {
        outcome: latent,
        treatment: ContinuousDomain::new(treatment, GridSpec::Values(grid)),
    };
    let observation = build_observation(schema, args, latent)?;
    let assumption = build_assumption(schema, args)?;
    Ok(ResponseQuery::new(functional).with_observation(observation, [assumption]))
}

pub(crate) fn build_observation(
    schema: &antecedent::prelude::CausalSchema,
    args: &ObservationArgs,
    latent: VariableId,
) -> PyResult<ObservationSpec> {
    let required = |value: &Option<String>, label: &str| -> PyResult<VariableId> {
        let name =
            value.as_deref().ok_or_else(|| crate::value_err(format!("{label} is required")))?;
        schema.id_of(name).map_err(py_err)
    };
    let optional = |value: &Option<String>| -> PyResult<Option<VariableId>> {
        value.as_deref().map(|name| schema.id_of(name).map_err(py_err)).transpose()
    };
    match args.kind.as_str() {
        "complete" => Ok(ObservationSpec::Complete),
        "right_censored" => Ok(ObservationSpec::RightCensored {
            latent,
            observed: required(&args.observed, "observed")?,
            censoring: required(&args.censoring, "censoring")?,
            event: required(&args.event, "event")?,
        }),
        "left_censored" => Ok(ObservationSpec::LeftCensored {
            latent,
            observed: required(&args.observed, "observed")?,
            censoring: required(&args.censoring, "censoring")?,
            event: required(&args.event, "event")?,
        }),
        "interval_censored" => Ok(ObservationSpec::IntervalCensored {
            latent,
            lower: required(&args.lower, "lower")?,
            upper: required(&args.upper, "upper")?,
        }),
        "truncated" => Ok(ObservationSpec::Truncated {
            latent,
            observed: required(&args.observed, "observed")?,
            lower: optional(&args.lower)?,
            upper: optional(&args.upper)?,
        }),
        "selected" => Ok(ObservationSpec::Selected {
            latent,
            observed: required(&args.observed, "observed")?,
            indicator: required(&args.indicator, "indicator")?,
        }),
        _ => Err(crate::value_err("unknown observation mechanism")),
    }
}

pub(crate) fn build_assumption(
    schema: &antecedent::prelude::CausalSchema,
    args: &ObservationArgs,
) -> PyResult<ObservationAssumption> {
    let variables = || {
        args.assumption_variables
            .iter()
            .map(|name| schema.id_of(name).map_err(py_err))
            .collect::<PyResult<Vec<_>>>()
            .map(Arc::from)
    };
    match args.assumption_kind.as_str() {
        "independent_given" => Ok(ObservationAssumption::IndependentGiven(variables()?)),
        "outcome_independent_given" => {
            Ok(ObservationAssumption::OutcomeIndependentGiven(variables()?))
        }
        "structural" => Ok(ObservationAssumption::Structural(Arc::from(
            args.structural_model
                .as_deref()
                .ok_or_else(|| crate::value_err("structural_model is required"))?,
        ))),
        _ => Err(crate::value_err("unknown observation assumption")),
    }
}

fn parse_correction(value: &str) -> PyResult<SelectedOutcomeCorrection> {
    match value {
        "ipw" => Ok(SelectedOutcomeCorrection::Ipw),
        "aipw" => Ok(SelectedOutcomeCorrection::Aipw),
        _ => Err(crate::value_err("correction must be 'ipw' or 'aipw'")),
    }
}

pub(crate) fn maybe_with_observation(
    query: ResponseQuery,
    schema: &antecedent::prelude::CausalSchema,
    args: Option<&ObservationArgs>,
) -> PyResult<ResponseQuery> {
    let Some(args) = args else {
        return Ok(query);
    };
    if args.kind.is_empty() || args.kind == "complete" {
        return Ok(query);
    }
    let latent = schema.id_of(&args.latent).map_err(py_err)?;
    let observation = build_observation(schema, args, latent)?;
    let assumption = build_assumption(schema, args)?;
    Ok(query.with_observation(observation, [assumption]))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ObservationAdjustedOutcomeResult>()?;
    m.add_class::<ObservationResponseResult>()?;
    m.add_function(wrap_pyfunction!(prepare_observation_response, m)?)?;
    m.add_function(wrap_pyfunction!(observation_adjusted_outcome, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_observation_log_likelihood, m)?)?;
    Ok(())
}
