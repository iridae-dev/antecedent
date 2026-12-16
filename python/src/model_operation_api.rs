//! The native side of the `antecedent.analyze` query forms `ArrowStrengths`,
//! `PopulationContrast`, `DoSampling`, `FittedModelEvaluation`, `InterventionalMean`,
//! `SimultaneousCounterfactual` and `NestedCounterfactualMean`.
//!
//! `ArrowStrengths`, `DoSampling` and `FittedModelEvaluation` are operations of a prepared study
//! on its own fitted model (`PreparedStudy::model_operation`, program families
//! `FittedModelAttribution` / `FittedModelSimulation`). The population do-contrast runs the
//! compiled `Attribute` route (`AttributeTarget::PopulationDoContrast`), and the two means and
//! the nested counterfactual the compiled `Simulate` route, each with its contract and claim.
//! Each fits the standard mechanism program on the supplied graph (the fit `fit_gcm` makes with
//! no selection keyword). The seeds are chosen so that a call with
//! `seed` reproduces the numbers of the corresponding `FittedGcm` method run with the same seed:
//! the population do-contrast and the model evaluation take `seed` itself, and the do-samplers and
//! the interventional mean take the seed of the stream the method drew from.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashMap;
use std::sync::Arc;

use antecedent::analysis::model_operation::ModelOperationAnswer;
use antecedent::data::TableView;
use antecedent::execution::{CausalRng, RngFactory, StreamDomain};
use antecedent::prelude::{ExecutionContext, TabularData, VariableId};
use antecedent::query::{
    ArrowStrengthsTarget, AttributeQuery, AttributeTarget, CausalQuery, DoSamplerMethod,
    DoSamplerTarget, ModelEvaluationTarget, ModelOperation, NestedCounterfactualTarget,
    PopulationDoContrastTarget, SimulateQuery, SimulationTarget,
};
use antecedent::{
    AttributionOutcome, CompiledExecution, MechanismProgram, PreparedStudy, SimulationOutcome,
    Study,
};
use pyo3::prelude::*;
use pyo3::types::PyList;

use crate::NumericColumn;
use crate::compiled_route_api::{RouteHandle, RouteRecord, outcome_mismatch};
use crate::gcm_api::PyFittedGcm;
use crate::gcm_estimand_api::{
    PyArrowStrength, PyDoSample, PyModelEvaluation, PyPopulationDoContrast, hard_interventions,
};
use crate::{
    dag_from_named_edges, detach_catch, py_err, py_execution_context, py_msg, resolve_user_threads,
    tabular_from_numpy_receipt,
};

/// Stream index of `FittedGcm.interventional_mean`.
const INTERVENTIONAL_MEAN_STREAM: u64 = 0x1A1E;
/// Stream index of `FittedGcm.do_sample`.
const DO_SAMPLE_STREAM: u64 = 0xD05A;

/// The seed whose generator starts where the counterfactual stream `index` of `seed` starts.
fn stream_seed(seed: u64, index: u64) -> u64 {
    let stream = RngFactory::from_seed(seed).stream_for(StreamDomain::Counterfactual, index);
    // `CausalRng::from_seed(s)` starts at `s ^ from_seed(0).state()`.
    stream.state() ^ CausalRng::from_seed(0).state()
}

/// The answer of a fitted-model operation and the compiled route that produced it.
#[pyclass(skip_from_py_object, name = "ModelOperationAnswer")]
pub struct PyModelOperationAnswer {
    /// The operation: `arrow_strengths`, `population_do_contrast`, `do_sample`,
    /// `model_evaluation`, `interventional_mean`, `simultaneous_counterfactual` or
    /// `nested_counterfactual`.
    #[pyo3(get)]
    pub kind: String,
    /// The engine's answer: a list of `ArrowStrength`, a `PopulationDoContrast`, a `DoSample`,
    /// a `ModelEvaluation`, or a float for the means.
    #[pyo3(get)]
    pub value: Py<PyAny>,
    /// The compiled query route the answer ran under (contract, claim, inspection record): the
    /// `Attribute` route of the do-contrast, the `Simulate` route of the means; `None` for an
    /// operation of a prepared study, which reports its program instead.
    #[pyo3(get)]
    pub route: RouteHandle,
    /// The program family the answer ran under.
    #[pyo3(get)]
    pub program_route: String,
    /// Hex identity of the lowered program the answer ran under.
    #[pyo3(get)]
    pub program_identity: Option<String>,
}

#[pymethods]
impl PyModelOperationAnswer {
    fn __repr__(&self) -> String {
        format!("ModelOperationAnswer(kind={:?})", self.kind)
    }
}

/// The table, graph and run settings of one operation.
struct Input {
    data: TabularData,
    edges: Vec<(String, String)>,
    seed: u64,
    threads: Option<u32>,
}

impl Input {
    fn load(
        names: &[String],
        columns: Vec<NumericColumn<'_>>,
        edges: Vec<(String, String)>,
        seed: u64,
        threads: Option<u32>,
    ) -> PyResult<Self> {
        let loaded = tabular_from_numpy_receipt(names, &columns)?;
        drop(columns);
        Ok(Self { data: loaded.data, edges, seed, threads })
    }

    fn id(&self, name: &str) -> PyResult<VariableId> {
        self.data.schema().id_of(name).map_err(py_err)
    }

    fn dispatch(
        self,
        py: Python<'_>,
        prepare_only: bool,
        query: CausalQuery,
        execute: impl Fn(&Arc<PreparedStudy>, &ExecutionContext) -> PyResult<PyModelOperationAnswer>
        + Send
        + Sync
        + 'static,
    ) -> PyResult<OperationOutput> {
        detach_catch(py, move || {
            let ctx = py_execution_context(self.seed, resolve_user_threads(self.threads));
            let dag = dag_from_named_edges(self.data.schema(), &self.edges)?;
            let study = Study::tabular(self.data)
                .graph(dag)
                .query(query)
                .mechanisms(MechanismProgram::standard())
                .build()
                .map_err(py_err)?;
            let study = Arc::new(study.prepare(&ctx).map_err(py_err)?);
            if prepare_only {
                Ok(OperationOutput::Plan(PreparedModelOperation {
                    study,
                    seed: self.seed,
                    execute: Box::new(execute),
                }))
            } else {
                execute(&study, &ctx).map(OperationOutput::Answer)
            }
        })
    }
}

#[derive(IntoPyObject)]
enum OperationOutput {
    Plan(PreparedModelOperation),
    Answer(PyModelOperationAnswer),
}

type RunOperation = dyn Fn(&Arc<PreparedStudy>, &ExecutionContext) -> PyResult<PyModelOperationAnswer>
    + Send
    + Sync;

/// The target contains the operation's stream seed. Changing it needs a new binding.
#[pyclass(frozen, module = "antecedent._native")]
struct PreparedModelOperation {
    study: Arc<PreparedStudy>,
    seed: u64,
    execute: Box<RunOperation>,
}

#[pymethods]
impl PreparedModelOperation {
    #[pyo3(signature = (*, threads=None))]
    fn run(&self, py: Python<'_>, threads: Option<u32>) -> PyResult<PyModelOperationAnswer> {
        detach_catch(py, || {
            let ctx = py_execution_context(self.seed, resolve_user_threads(threads));
            (self.execute)(&self.study, &ctx)
        })
    }
}

fn model_record(study: &Arc<PreparedStudy>, ctx: &ExecutionContext) -> PyResult<RouteRecord> {
    let execution = CompiledExecution::run_prepared(Arc::clone(study), ctx).map_err(py_err)?;
    Ok(RouteRecord { execution: Arc::new(execution), ctx: ctx.clone(), mechanism_lineage: None })
}

fn answer(
    py: Python<'_>,
    kind: &str,
    value: Py<PyAny>,
    route: &RouteRecord,
) -> PyResult<PyModelOperationAnswer> {
    answer_on(py, kind, value, route, "GcmSimulateDag")
}

/// An answer of the compiled query route `program_route`.
fn answer_on(
    py: Python<'_>,
    kind: &str,
    value: Py<PyAny>,
    route: &RouteRecord,
    program_route: &str,
) -> PyResult<PyModelOperationAnswer> {
    Ok(PyModelOperationAnswer {
        kind: kind.to_owned(),
        value,
        route: crate::compiled_route_api::route_object(py, Some(route))?,
        program_route: program_route.to_owned(),
        program_identity: route.execution.lowered_identity().map(|digest| digest.to_hex()),
    })
}

/// An operation answered by a prepared study, with the program it ran under.
struct Operated {
    answer: ModelOperationAnswer,
    route: String,
    identity: String,
    fit_route: Option<String>,
}

fn operated(
    py: Python<'_>,
    kind: &str,
    value: Py<PyAny>,
    run: &Operated,
) -> PyModelOperationAnswer {
    let _ = py;
    PyModelOperationAnswer {
        kind: kind.to_owned(),
        value,
        route: None,
        program_route: run.route.clone(),
        program_identity: Some(run.identity.clone()),
    }
}

/// The study whose fitted model an operation reads: the supplied rows and DAG under the standard
/// mechanism program. Its own question is an empty interventional sample; the operation does not
/// read it, and it neither changes the study nor enters the operation's answer.
fn carrier() -> CausalQuery {
    CausalQuery::Simulate(SimulateQuery::new(SimulationTarget::InterventionalSample {
        interventions: Arc::from([]),
        draws: 1,
        seed: 0,
    }))
}

fn run_operation(
    prepared: &PreparedStudy,
    operation: &ModelOperation,
    ctx: &ExecutionContext,
) -> PyResult<Operated> {
    let compiled = prepared.model_operation(operation, ctx).map_err(py_err)?;
    let route = compiled.lowered().route().to_owned();
    let identity = compiled.lowered().identity().to_hex();
    let fit_route = crate::gcm_estimand_api::join_fit_route(
        compiled.fit_diagnostics().iter().map(|d| d.message.as_ref()),
    );
    Ok(Operated { answer: compiled.into_answer(), route, identity, fit_route })
}

fn name_of(names: &[String], id: VariableId) -> String {
    names.get(id.as_usize()).cloned().unwrap_or_else(|| format!("V{}", id.raw()))
}

/// The model-implied strength of every edge, through the compiled `Attribute` route.
#[pyfunction]
#[pyo3(signature = (names, columns, edges, *, seed=1, threads=None, prepare_only=false))]
fn model_operation_arrow_strengths(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    edges: Vec<(String, String)>,
    seed: u64,
    threads: Option<u32>,
    prepare_only: bool,
) -> PyResult<OperationOutput> {
    let input = Input::load(&names, columns, edges, seed, threads)?;
    let operation = ModelOperation::ArrowStrengths(ArrowStrengthsTarget);
    input.dispatch(py, prepare_only, carrier(), move |study, ctx| {
        let run = run_operation(study, &operation, ctx)?;
        Python::attach(|py| {
            let ModelOperationAnswer::ArrowStrengths(strengths) = &run.answer else {
                return Err(outcome_mismatch());
            };
            let items = strengths
                .iter()
                .map(|s| {
                    Py::new(
                        py,
                        PyArrowStrength {
                            parent: name_of(&names, s.parent),
                            child: name_of(&names, s.child),
                            strength: s.strength,
                            variance_contribution: s.variance_contribution,
                            coefficient: s.coefficient,
                        },
                    )
                })
                .collect::<PyResult<Vec<_>>>()?;
            let value = PyList::new(py, items)?.into_any().unbind();
            Ok(operated(py, "arrow_strengths", value, &run))
        })
    })
}

/// The population do-contrast of `parent` on `child`, through the compiled `Attribute` route
/// (`AttributeTarget::PopulationDoContrast`, with its contract and claim). Both arms draw from
/// the attribution stream of `seed`.
#[pyfunction]
#[pyo3(signature = (names, columns, edges, parent, child, delta, *, max_units=None, seed=1, threads=None, prepare_only=false))]
#[allow(clippy::too_many_arguments, reason = "the query's fields and the run settings")]
fn model_operation_population_contrast(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    edges: Vec<(String, String)>,
    parent: String,
    child: String,
    delta: f64,
    max_units: Option<crate::bridge::Limit<usize>>,
    seed: u64,
    threads: Option<u32>,
    prepare_only: bool,
) -> PyResult<OperationOutput> {
    let max_units = max_units.map(crate::bridge::Limit::get);
    crate::require_finite([("delta", delta)])?;
    if delta == 0.0 {
        return Err(crate::value_err("delta must be nonzero"));
    }
    let input = Input::load(&names, columns, edges, seed, threads)?;
    let (parent_id, child_id) = (input.id(&parent)?, input.id(&child)?);
    let target =
        PopulationDoContrastTarget { parent: parent_id, child: child_id, delta, max_units, seed };
    let query =
        CausalQuery::Attribute(AttributeQuery::new(AttributeTarget::PopulationDoContrast(target)));
    input.dispatch(py, prepare_only, query, move |study, ctx| {
        let route = model_record(study, ctx)?;
        let payload = route.execution.result().attribution().ok_or_else(outcome_mismatch)?;
        let AttributionOutcome::PopulationDoContrast(result) = &payload.outcome else {
            return Err(outcome_mismatch());
        };
        Python::attach(|py| {
            let value = Py::new(
                py,
                PyPopulationDoContrast {
                    contrast: result.contrast,
                    stderr: result.stderr,
                    parent: parent.clone(),
                    child: child.clone(),
                    delta,
                },
            )?
            .into_any();
            answer_on(py, "population_do_contrast", value, &route, "GcmAttributeDag")
        })
    })
}

/// A named do-sampler for `outcome` under hard `interventions`, through the compiled `Simulate`
/// route. The kernel-density and Metropolis-Hastings samplers start from the stream
/// `FittedGcm.do_sample` draws from under `seed`.
#[pyfunction]
#[pyo3(signature = (names, columns, edges, method, outcome, interventions, n=1000, *, bandwidth=None, proposal_sd=None, burn_in=None, thin=None, root_match_tolerance=None, seed=1, threads=None, prepare_only=false))]
#[allow(clippy::too_many_arguments, reason = "one keyword per sampler control")]
fn model_operation_do_sample(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    edges: Vec<(String, String)>,
    method: String,
    outcome: String,
    interventions: HashMap<String, f64>,
    n: usize,
    bandwidth: Option<f64>,
    proposal_sd: Option<f64>,
    burn_in: Option<usize>,
    thin: Option<usize>,
    root_match_tolerance: Option<f64>,
    seed: u64,
    threads: Option<u32>,
    prepare_only: bool,
) -> PyResult<OperationOutput> {
    crate::require_finite(interventions.iter().map(|(name, level)| (name.as_str(), *level)))?;
    let applicable = |name: &str, given: bool, methods: &[&str]| -> PyResult<()> {
        if given && !methods.contains(&method.as_str()) {
            return Err(crate::value_err(format!(
                "{name} does not apply to the {method:?} do-sampler"
            )));
        }
        Ok(())
    };
    applicable("bandwidth", bandwidth.is_some(), &["kde"])?;
    applicable("proposal_sd", proposal_sd.is_some(), &["mcmc"])?;
    applicable("burn_in", burn_in.is_some(), &["mcmc"])?;
    applicable("thin", thin.is_some(), &["mcmc"])?;
    applicable("root_match_tolerance", root_match_tolerance.is_some(), &["weighting"])?;
    let sampler = match method.as_str() {
        "weighting" => {
            if interventions.len() != 1 {
                return Err(py_msg(
                    "the weighting do-sampler targets one hard intervention do(T = t); pass \
                     exactly one",
                ));
            }
            DoSamplerMethod::Weighting { root_match_tolerance }
        }
        "kde" => DoSamplerMethod::Kde { bandwidth },
        "mcmc" => DoSamplerMethod::Mcmc { proposal_sd, burn_in, thin },
        other => {
            return Err(py_msg(format!(
                "unknown do-sampler {other:?}; choose \"weighting\", \"kde\" or \"mcmc\""
            )));
        }
    };
    let input = Input::load(&names, columns, edges, seed, threads)?;
    let outcome_id = input.id(&outcome)?;
    let ints = hard_interventions(&input.data, &interventions)?;
    let target = DoSamplerTarget {
        method: sampler,
        outcome: outcome_id,
        interventions: Arc::from(ints),
        draws: n,
        seed: stream_seed(input.seed, DO_SAMPLE_STREAM),
    };
    let operation = ModelOperation::DoSample(target);
    input.dispatch(py, prepare_only, carrier(), move |study, ctx| {
        let run = run_operation(study, &operation, ctx)?;
        Python::attach(|py| {
            let ModelOperationAnswer::DoSample(result) = &run.answer else {
                return Err(outcome_mismatch());
            };
            let value =
                Py::new(py, PyDoSample::from_result(result.clone(), run.fit_route.clone()))?
                    .into_any();
            Ok(operated(py, "do_sample", value, &run))
        })
    })
}

/// The fitted model's falsification evaluation, through the compiled `Simulate` route.
#[pyfunction]
#[pyo3(signature = (names, columns, edges, *, alpha=0.05, n_permutations=20, seed=1, threads=None, prepare_only=false))]
#[allow(clippy::too_many_arguments, reason = "the query's fields and the run settings")]
fn model_operation_evaluation(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    edges: Vec<(String, String)>,
    alpha: f64,
    n_permutations: usize,
    seed: u64,
    threads: Option<u32>,
    prepare_only: bool,
) -> PyResult<OperationOutput> {
    if !(alpha > 0.0 && alpha < 1.0) {
        return Err(crate::value_err(format!("alpha must lie in (0, 1), got {alpha}")));
    }
    let input = Input::load(&names, columns, edges, seed, threads)?;
    let target = ModelEvaluationTarget { alpha, n_permutations, seed: input.seed };
    let operation = ModelOperation::ModelEvaluation(target);
    input.dispatch(py, prepare_only, carrier(), move |study, ctx| {
        let run = run_operation(study, &operation, ctx)?;
        Python::attach(|py| {
            let ModelOperationAnswer::ModelEvaluation(report) = &run.answer else {
                return Err(outcome_mismatch());
            };
            let value = Py::new(
                py,
                PyModelEvaluation {
                    in_sample_loglik: report.in_sample_loglik,
                    zero_probability_rows: report.zero_probability_rows,
                    mean_abs_residual: report.mean_abs_residual,
                    residual_independence_p: report.residual_independence_p.to_vec(),
                    local_markov_p: report.local_markov_p.to_vec(),
                    permutation_loglik: report.permutation_loglik,
                    falsified: report.falsified,
                    alpha: report.alpha,
                    notes: report.notes.iter().map(ToString::to_string).collect(),
                    fit_route: run.fit_route.clone(),
                },
            )?
            .into_any();
            Ok(operated(py, "model_evaluation", value, &run))
        })
    })
}

/// The mean of `outcome` over `n` interventional draws, through the compiled `Simulate` route
/// (the draws of an interventional sample, averaged as the direct kernel averages them). The
/// draws start from the stream `FittedGcm.interventional_mean` draws from under `seed`.
#[pyfunction]
#[pyo3(signature = (names, columns, edges, outcome, interventions, n, *, seed=1, threads=None, prepare_only=false))]
#[allow(clippy::too_many_arguments, reason = "the query's fields and the run settings")]
fn model_operation_interventional_mean(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    edges: Vec<(String, String)>,
    outcome: String,
    interventions: HashMap<String, f64>,
    n: usize,
    seed: u64,
    threads: Option<u32>,
    prepare_only: bool,
) -> PyResult<OperationOutput> {
    crate::require_finite(interventions.iter().map(|(name, level)| (name.as_str(), *level)))?;
    let input = Input::load(&names, columns, edges, seed, threads)?;
    let outcome_id = input.id(&outcome)?;
    let ints = hard_interventions(&input.data, &interventions)?;
    let target = SimulationTarget::InterventionalSample {
        interventions: Arc::from(ints),
        draws: n,
        seed: stream_seed(seed, INTERVENTIONAL_MEAN_STREAM),
    };
    let query = SimulateQuery::new(target);
    input.dispatch(py, prepare_only, CausalQuery::Simulate(query), move |study, ctx| {
        let route = model_record(study, ctx)?;
        let simulated =
            &route.execution.result().simulation().ok_or_else(outcome_mismatch)?.outcome;
        let SimulationOutcome::Sample(batch) = simulated else {
            return Err(outcome_mismatch());
        };
        // The column of the outcome, in the model's dense order (the schema order here).
        let column = batch.column(outcome_id.as_usize()).map_err(py_err)?;
        #[allow(clippy::cast_precision_loss, reason = "a draw count")]
        let mean = column.iter().sum::<f64>() / column.len().max(1) as f64;
        Python::attach(|py| {
            answer(py, "interventional_mean", (mean).into_pyobject(py)?.into_any().unbind(), &route)
        })
    })
}

/// The mean of `outcome` when the `outer` and `inner` hard interventions hold simultaneously on
/// the abduced factual noise, through the compiled `Simulate` route. Overlapping sets are refused
/// when the query is declared.
#[pyfunction]
#[pyo3(signature = (names, columns, edges, outcome, outer, inner, *, seed=1, threads=None, prepare_only=false))]
#[allow(clippy::too_many_arguments, reason = "the query's fields and the run settings")]
fn model_operation_simultaneous_counterfactual(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    edges: Vec<(String, String)>,
    outcome: String,
    outer: HashMap<String, f64>,
    inner: HashMap<String, f64>,
    seed: u64,
    threads: Option<u32>,
    prepare_only: bool,
) -> PyResult<OperationOutput> {
    let input = Input::load(&names, columns, edges, seed, threads)?;
    let outcome_id = input.id(&outcome)?;
    let outer = hard_interventions(&input.data, &outer)?;
    let inner = hard_interventions(&input.data, &inner)?;
    let query = SimulateQuery::simultaneous_world(&outer, &inner, vec![outcome_id])
        .map_err(|e| py_err(antecedent::CausalError::from(e)))?;
    input.dispatch(py, prepare_only, CausalQuery::Simulate(query), move |study, ctx| {
        let route = model_record(study, ctx)?;
        let simulated =
            &route.execution.result().simulation().ok_or_else(outcome_mismatch)?.outcome;
        let SimulationOutcome::Counterfactual(values) = simulated else {
            return Err(outcome_mismatch());
        };
        let dense = antecedent::graph::DenseNodeId::from_raw(outcome_id.raw());
        let mean = values.outcome_mean(0, dense);
        if mean.n_used != mean.n_units {
            return Err(crate::value_err(
                "some units have no finite counterfactual outcome; their mean would average a \
                 different population",
            ));
        }
        Python::attach(|py| {
            answer(
                py,
                "simultaneous_counterfactual",
                (mean.mean).into_pyobject(py)?.into_any().unbind(),
                &route,
            )
        })
    })
}

/// The nested counterfactual mean `Y_{inner, F_{outer}}` of `outcome` over every row: the `inner`
/// hard interventions hold while each `frozen` variable keeps its value in the `outer` world, on
/// the abduced factual noise. Runs the compiled `Simulate` route
/// (`SimulationTarget::NestedCounterfactual`), with its contract and claim.
#[pyfunction]
#[pyo3(signature = (names, columns, edges, outcome, outer, inner, frozen, *, seed=1, threads=None, prepare_only=false))]
#[allow(clippy::too_many_arguments, reason = "the query's fields and the run settings")]
fn model_operation_nested_counterfactual(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    edges: Vec<(String, String)>,
    outcome: String,
    outer: HashMap<String, f64>,
    inner: HashMap<String, f64>,
    frozen: Vec<String>,
    seed: u64,
    threads: Option<u32>,
    prepare_only: bool,
) -> PyResult<OperationOutput> {
    crate::require_finite(outer.iter().map(|(name, level)| (name.as_str(), *level)))?;
    crate::require_finite(inner.iter().map(|(name, level)| (name.as_str(), *level)))?;
    let input = Input::load(&names, columns, edges, seed, threads)?;
    let outcome_id = input.id(&outcome)?;
    let frozen = frozen.iter().map(|name| input.id(name)).collect::<PyResult<Vec<_>>>()?;
    let target = NestedCounterfactualTarget {
        outer: Arc::from(hard_interventions(&input.data, &outer)?),
        inner: Arc::from(hard_interventions(&input.data, &inner)?),
        frozen: Arc::from(frozen),
        outcome: outcome_id,
    };
    let query = SimulateQuery::new(SimulationTarget::NestedCounterfactual(target));
    query.validate().map_err(|e| py_err(antecedent::CausalError::from(e)))?;
    input.dispatch(py, prepare_only, CausalQuery::Simulate(query), move |study, ctx| {
        let route = model_record(study, ctx)?;
        let simulated =
            &route.execution.result().simulation().ok_or_else(outcome_mismatch)?.outcome;
        let SimulationOutcome::NestedCounterfactual(mean) = simulated else {
            return Err(outcome_mismatch());
        };
        Python::attach(|py| {
            answer(
                py,
                "nested_counterfactual",
                (*mean).into_pyobject(py)?.into_any().unbind(),
                &route,
            )
        })
    })
}

#[pymethods]
impl PyFittedGcm {
    /// Whether `antecedent.analyze` on this model's rows and graph refits exactly these
    /// mechanisms: the model was fitted with the standard candidate set and selection rule, on a
    /// supplied graph, with no caller-wrapped mechanism.
    #[getter]
    fn analyze_refits_this_model(&self) -> bool {
        self.accepted.is_none() && self.program.label() == MechanismProgram::standard().label()
    }

    /// Whether the compiled `Counterfactual` query refits exactly these mechanisms: the model
    /// was fitted on a supplied graph with the candidate set that route selects from (the
    /// standard families plus the heterogeneity-capable ones) and the default selection rule.
    /// A model fitted from the standard candidates alone can select different mechanisms, and
    /// so different unit effects, than that route.
    #[getter]
    fn counterfactual_route_refits_this_model(&self) -> bool {
        self.accepted.is_none() && self.program.matches_counterfactual_route()
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PreparedModelOperation>()?;
    m.add_class::<PyModelOperationAnswer>()?;
    m.add_function(wrap_pyfunction!(model_operation_arrow_strengths, m)?)?;
    m.add_function(wrap_pyfunction!(model_operation_population_contrast, m)?)?;
    m.add_function(wrap_pyfunction!(model_operation_do_sample, m)?)?;
    m.add_function(wrap_pyfunction!(model_operation_evaluation, m)?)?;
    m.add_function(wrap_pyfunction!(model_operation_interventional_mean, m)?)?;
    m.add_function(wrap_pyfunction!(model_operation_simultaneous_counterfactual, m)?)?;
    m.add_function(wrap_pyfunction!(model_operation_nested_counterfactual, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stream_seed_restarts_the_stream_it_names() {
        for seed in [0, 1, 5, u64::MAX] {
            let mut stream = RngFactory::from_seed(seed)
                .stream_for(StreamDomain::Counterfactual, INTERVENTIONAL_MEAN_STREAM);
            let mut restarted = CausalRng::from_seed(stream_seed(seed, INTERVENTIONAL_MEAN_STREAM));
            for _ in 0..4 {
                assert_eq!(stream.next_u64(), restarted.next_u64());
            }
        }
    }
}
