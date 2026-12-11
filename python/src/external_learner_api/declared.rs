//! Python learners declared on a compiled study.
//!
//! [`declared_learner_ate`] declares the two registered Python providers as the study's learner
//! factories and runs the study through the compiler: the static average-effect route over the
//! declared DAG fits the configured DML, AIPW, DR-learner or causal-forest estimator with them.
//! The factories are the binding's row-isolated provider callbacks, so every fit and prediction
//! still returns its provider receipt.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::analysis::declared_learners::LearnerFactories;
use antecedent::estimate::external_learner::PredictionTask;
use pyo3::prelude::*;
use pyo3::types::PyAny;

use super::{
    CallbackState, PythonFactory, PythonReceipt, admission_error, callback_context, learner_weights,
};

/// The configured estimator a declared-learner study runs.
#[allow(
    clippy::large_enum_variant,
    reason = "one estimator is configured per call and moved into the study"
)]
enum Configured {
    Dml(antecedent::estimate::DmlAte),
    Aipw(antecedent::estimate::AipwAte),
    DrLearner(antecedent::estimate::DrLearner),
    CausalForest(antecedent::estimate::CausalForest),
}

impl Configured {
    /// Configure the estimator named by `method` using the declared score and folds.
    fn new(
        method: &str,
        score: &str,
        folds: Option<usize>,
        fold_ids: Option<&[u32]>,
        sampling: Option<antecedent::estimate::SamplingWeights>,
    ) -> PyResult<Self> {
        if fold_ids.is_some() && folds.is_some() {
            return Err(crate::value_err(
                "folds and fold_ids both declare the cross-fit plan; give one of them",
            ));
        }
        if fold_ids.is_some() && matches!(method, "aipw" | "causal_forest") {
            return Err(crate::value_err(
                "explicit fold ids are accepted for the dml and dr_learner estimators; request \
                 the cross-fitted AIPW nuisances with estimator=\"dml\" and score=\"aipw\"",
            ));
        }
        Ok(match method {
            "dml" => {
                let score = antecedent::estimate::DmlScore::parse(score).map_err(crate::py_err)?;
                let mut estimator = antecedent::estimate::DmlAte::new().with_score(score);
                if let Some(folds) = folds {
                    estimator = estimator.with_folds(folds);
                }
                if let Some(weights) = sampling {
                    estimator = estimator.with_sampling_weights(weights);
                }
                Self::Dml(estimator)
            }
            "aipw" => {
                if score != "aipw" {
                    return Err(crate::value_err("AIPW requires the AIPW score"));
                }
                if folds.is_some_and(|folds| folds != 5) {
                    return Err(crate::value_err("AIPW uses five folds"));
                }
                let mut estimator =
                    antecedent::estimate::AipwAte::new().with_bootstrap_replicates(0);
                if let Some(weights) = sampling {
                    estimator = estimator.with_sampling_weights(weights);
                }
                Self::Aipw(estimator)
            }
            "dr_learner" => {
                if score != "aipw" {
                    return Err(crate::value_err("DR learner requires the AIPW score"));
                }
                let mut estimator = antecedent::estimate::DrLearner::new();
                if let Some(folds) = folds {
                    estimator = estimator.with_folds(folds);
                }
                if let Some(weights) = sampling {
                    estimator = estimator.with_sampling_weights(weights);
                }
                Self::DrLearner(estimator)
            }
            "causal_forest" => {
                if score != "aipw" || folds.is_some_and(|folds| folds != 5) || sampling.is_some() {
                    return Err(crate::value_err(
                        "causal forest requires its five-fold AIPW score and does not support \
                         sampling weights",
                    ));
                }
                Self::CausalForest(antecedent::estimate::CausalForest::new())
            }
            _ => return Err(crate::value_err("unknown external estimator")),
        })
    }

    fn spec(&self) -> antecedent::EstimatorSpec {
        match self {
            Self::Dml(estimator) => estimator.clone().into(),
            Self::Aipw(estimator) => estimator.clone().into(),
            Self::DrLearner(estimator) => estimator.clone().into(),
            Self::CausalForest(estimator) => estimator.clone().into(),
        }
    }

    /// The analysed row ids and adjustment columns the estimator prepares on the compiled
    /// estimand. Preparation selects rows and builds the design; it fits nothing.
    fn rows_and_adjustment(
        &self,
        data: &antecedent::prelude::TabularData,
        estimand: &antecedent::prelude::IdentifiedEstimand,
        query: &antecedent::query::AverageEffectQuery,
    ) -> PyResult<(Vec<u64>, Vec<u32>)> {
        let problem = match self {
            Self::Dml(estimator) => estimator.prepare(data, estimand, query),
            Self::Aipw(estimator) => estimator.prepare(data, estimand, query),
            Self::DrLearner(estimator) => estimator.prepare(data, estimand, query),
            Self::CausalForest(estimator) => estimator.prepare(data, estimand, query),
        }
        .map_err(crate::py_err)?;
        Ok((
            problem.row_index.iter().map(|row| row.get()).collect(),
            problem.adjustment_set.iter().map(|id| id.raw()).collect(),
        ))
    }
}

/// The effect, retained rows, fold evidence and callback receipts, then the out-of-fold
/// propensity of each analysed row (when the fit keeps an AIPW score table), the compiled
/// identification, and the out-of-fold control-arm and treated-arm outcome predictions (when
/// the fit cross-fitted per-arm outcome models).
type DeclaredAte = (
    f64,
    f64,
    Vec<u64>,
    Vec<u32>,
    Vec<u32>,
    Vec<Vec<String>>,
    String,
    Option<Vec<f64>>,
    Option<Vec<f64>>,
    Vec<PythonReceipt>,
    DeclaredNuisances,
);

/// The out-of-fold propensity, the compiled identification, then the out-of-fold control-arm
/// and treated-arm outcome predictions. Grouped so the result stays a tuple Python can unpack.
type DeclaredNuisances =
    (Option<Vec<f64>>, IdentificationRecord, Option<Vec<f64>>, Option<Vec<f64>>);

/// The compiled identification of a declared-learner study as
/// `(status, method, assumption_count, derivation_step_count)`.
type IdentificationRecord = (String, String, usize, usize);

/// Run the compiled static average-effect study with two registered Python providers declared
/// as its learner factories under `identity`.
#[pyfunction]
#[pyo3(signature = (names, columns, edges, treatment_name, outcome_name, outcome, treatment, *, identity, folds=None, fold_ids=None, weights=None, seed=1, cancel=None, method="dml", score="aipw", memory_limit_bytes=None))]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn declared_learner_ate(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<numpy::PyReadonlyArray1<'_, f64>>,
    edges: Vec<(String, String)>,
    treatment_name: String,
    outcome_name: String,
    outcome: Py<PyAny>,
    treatment: Py<PyAny>,
    identity: String,
    folds: Option<usize>,
    fold_ids: Option<Vec<u32>>,
    weights: Option<numpy::PyReadonlyArray1<'_, f64>>,
    seed: u64,
    cancel: Option<crate::PyCancellationToken>,
    method: &str,
    score: &str,
    memory_limit_bytes: Option<u64>,
) -> PyResult<DeclaredAte> {
    use antecedent::data::TableView;
    if names.len() != columns.len() || names.is_empty() {
        return Err(crate::value_err("one data column is required per name"));
    }
    let outcome_weights = learner_weights(py, &outcome, "regression")?;
    let treatment_weights = learner_weights(py, &treatment, "binary_probability")?;
    let state = Arc::new(CallbackState::default());
    let ctx = callback_context(seed, cancel, memory_limit_bytes)?;
    let _input_hold = ctx
        .acquire_admission(0, super::input_bytes(&columns, weights.as_ref())?)
        .map_err(|e| admission_error(e, &ctx))?;
    let data = super::learner_table(&names, &columns)?;
    let sampling = weights
        .as_ref()
        .map(super::copy_numeric_array)
        .map(antecedent::estimate::SamplingWeights::new)
        .transpose()
        .map_err(crate::py_err)?;
    let configured = Configured::new(method, score, folds, fold_ids.as_deref(), sampling)?;
    let result: PyResult<_> = py.detach(|| {
        let t = data.schema().id_of(&treatment_name).map_err(crate::py_err)?;
        let y = data.schema().id_of(&outcome_name).map_err(crate::py_err)?;
        let dag = crate::dag_from_named_edges(data.schema(), &edges)?;
        let query = antecedent::query::AverageEffectQuery::binary_ate(t, y);
        let factories = LearnerFactories::new(
            Arc::new(PythonFactory {
                learner: outcome,
                task: PredictionTask::Regression,
                weights: outcome_weights,
                state: Arc::clone(&state),
            }),
            Arc::new(PythonFactory {
                learner: treatment,
                task: PredictionTask::BinaryProbability,
                weights: treatment_weights,
                state: Arc::clone(&state),
            }),
            identity,
        )
        .map_err(crate::py_err)?;
        let factories = match fold_ids.as_deref() {
            Some(ids) => factories.with_fold_assignment(ids.to_vec()),
            None => factories,
        };
        let study = antecedent::Study::tabular(data.clone())
            .graph(dag)
            .query(query.clone())
            .estimator(configured.spec())
            .learner_factories(factories)
            .refute(antecedent::RefuteSuite::None)
            .build()
            .map_err(crate::py_err)?;
        let compiled = study.run(&ctx).map_err(crate::py_err)?;
        let effect = compiled
            .estimate()
            .as_effect()
            .ok_or_else(|| crate::value_err("the compiled study returned no effect estimate"))?;
        let (row_ids, adjustment) =
            configured.rows_and_adjustment(&data, &compiled.estimand, &query)?;
        let fold_ids = effect.crossfit.fold_assignment.as_deref().unwrap_or(&[]).to_vec();
        let provenance = effect
            .crossfit
            .learner_provenance
            .iter()
            .map(|p| vec![p.spec.clone(), p.implementation.clone(), p.version.clone()])
            .collect();
        let assumptions = serde_json::to_string(&antecedent::io::assumptions_to_wire(
            &effect.provenance.assumptions,
        ))
        .map_err(|error| crate::value_err(error.to_string()))?;
        // The propensity exactly as the learner returned it out of fold, kept on the fit's
        // record whether or not the fit keeps a score table (a weighted fit keeps none).
        let propensity =
            effect.crossfit.raw_propensity_predictions().map(<[f64]>::to_vec).or_else(|| {
                effect.scores.table.as_ref().and_then(|table| {
                    let n = table.n_rows;
                    (table.propensities.len() == 2 * n).then(|| table.propensities[n..].to_vec())
                })
            });
        let identification = (
            format!("{:?}", compiled.identification.status),
            compiled.estimand.method.to_string(),
            effect.provenance.assumptions.len(),
            compiled.identification.derivation.steps.len(),
        );
        let (control, treated) =
            effect.crossfit.outcome_arm_predictions().map_or((None, None), |(control, treated)| {
                (Some(control.to_vec()), Some(treated.to_vec()))
            });
        Ok((
            effect.ate,
            effect.se_analytic(),
            row_ids,
            fold_ids,
            adjustment,
            provenance,
            assumptions,
            effect.heterogeneity.cate.as_deref().map(<[f64]>::to_vec),
            effect.heterogeneity.cate_se.as_deref().map(<[f64]>::to_vec),
            propensity,
            identification,
            control,
            treated,
        ))
    });
    let (
        (
            estimate,
            se,
            rows,
            fold_ids,
            adjustment,
            provenance,
            assumptions,
            cate,
            cate_se,
            e,
            identification,
            control,
            treated,
        ),
        receipts,
    ) = state.finish(result)?;
    Ok((
        estimate,
        se,
        rows,
        fold_ids,
        adjustment,
        provenance,
        assumptions,
        cate,
        cate_se,
        receipts,
        (e, identification, control, treated),
    ))
}

/// The effect of forward-origin nuisance predictions with the identification the compiler
/// derives for the declared graph.
///
/// `estimator` is `"aipw"` (arm outcome means and propensity) or `"dml"` (treatment and outcome
/// predictions). Returns `(point, standard_error, adjustment names, identification)`.
#[pyfunction]
#[pyo3(signature = (names, columns, edges, treatment_name, outcome_name, estimator, treatment, outcome, *, control_mean=None, treated_mean=None, propensity=None, treatment_hat=None, outcome_hat=None, propensity_clip=None, seed=1, cancel=None, memory_limit_bytes=None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn forward_external_effect(
    names: Vec<String>,
    columns: Vec<numpy::PyReadonlyArray1<'_, f64>>,
    edges: Vec<(String, String)>,
    treatment_name: String,
    outcome_name: String,
    estimator: &str,
    treatment: numpy::PyReadonlyArray1<'_, f64>,
    outcome: numpy::PyReadonlyArray1<'_, f64>,
    control_mean: Option<numpy::PyReadonlyArray1<'_, f64>>,
    treated_mean: Option<numpy::PyReadonlyArray1<'_, f64>>,
    propensity: Option<numpy::PyReadonlyArray1<'_, f64>>,
    treatment_hat: Option<numpy::PyReadonlyArray1<'_, f64>>,
    outcome_hat: Option<numpy::PyReadonlyArray1<'_, f64>>,
    propensity_clip: Option<f64>,
    seed: u64,
    cancel: Option<crate::PyCancellationToken>,
    memory_limit_bytes: Option<u64>,
) -> PyResult<(f64, f64, Vec<String>, IdentificationRecord)> {
    use antecedent::data::TableView;
    use antecedent::estimate::forward_external::{
        forward_aipw_effect, forward_partially_linear_effect,
    };
    if names.len() != columns.len() || names.is_empty() {
        return Err(crate::value_err("one data column is required per name"));
    }
    let slice = |value: &numpy::PyReadonlyArray1<'_, f64>| super::copy_numeric_array(value);
    let required = |value: &Option<numpy::PyReadonlyArray1<'_, f64>>, what: &str| {
        value
            .as_ref()
            .map(slice)
            .ok_or_else(|| crate::value_err(format!("the {estimator} forward effect needs {what}")))
    };
    let (t, y) = (slice(&treatment), slice(&outcome));
    let effect = match estimator {
        "aipw" => forward_aipw_effect(
            &t,
            &y,
            &required(&control_mean, "the control-arm outcome predictions")?,
            &required(&treated_mean, "the treated-arm outcome predictions")?,
            &required(&propensity, "the propensity predictions")?,
            propensity_clip,
        ),
        "dml" => forward_partially_linear_effect(
            &t,
            &y,
            &required(&treatment_hat, "the treatment predictions")?,
            &required(&outcome_hat, "the outcome predictions")?,
        ),
        _ => return Err(crate::value_err("unknown forward external estimator")),
    }
    .map_err(|error| crate::value_err(error.to_string()))?;
    let ctx = callback_context(seed, cancel, memory_limit_bytes)?;
    let data = super::learner_table(&names, &columns)?;
    let identification = {
        let t_id = data.schema().id_of(&treatment_name).map_err(crate::py_err)?;
        let y_id = data.schema().id_of(&outcome_name).map_err(crate::py_err)?;
        let dag = crate::dag_from_named_edges(data.schema(), &edges)?;
        antecedent::Study::tabular(data)
            .graph(dag)
            .query(antecedent::query::AverageEffectQuery::binary_ate(t_id, y_id))
            .identify_structure_within(&ctx)
            .map_err(crate::py_err)?
    };
    let antecedent::Identification::Point { result, .. } = &identification else {
        return Err(crate::value_err("a declared DAG identifies to a single result"));
    };
    let Some(estimand) = result.estimands.first().filter(|_| identification.is_identified()) else {
        return Err(crate::py_err(antecedent::CausalError::not_identified(
            identification.status(),
            false,
            "the origin-scoped learner route",
        )));
    };
    let adjustment = estimand
        .adjustment_set
        .iter()
        .map(|id| names.get(id.as_usize()).cloned().unwrap_or_else(|| format!("var{}", id.raw())))
        .collect();
    Ok((
        effect.point,
        effect.standard_error,
        adjustment,
        (
            format!("{:?}", result.status),
            estimand.method.to_string(),
            result.required_assumptions.len(),
            result.derivation.steps.len(),
        ),
    ))
}

type Window = (i64, Vec<usize>, Vec<usize>);

fn windows_of(windows: Vec<antecedent::estimate::forward_external::OriginWindow>) -> Vec<Window> {
    windows.into_iter().map(|w| (w.origin, w.history, w.predict)).collect()
}

/// The forward plan of a series as `(origin, history rows, scored rows)`.
#[pyfunction]
#[allow(clippy::needless_pass_by_value)]
pub(super) fn forward_origin_windows(times: Vec<i64>) -> Vec<Window> {
    windows_of(antecedent::estimate::forward_external::forward_origin_windows(&times))
}

/// One `(origin, history rows, rows after it)` window per declared origin.
#[pyfunction]
#[allow(clippy::needless_pass_by_value)]
pub(super) fn origin_windows_after(times: Vec<i64>, origins: Vec<i64>) -> PyResult<Vec<Window>> {
    antecedent::estimate::forward_external::origin_windows_after(&times, &origins)
        .map(windows_of)
        .map_err(|error| crate::value_err(error.to_string()))
}

/// Refuse an origin fit whose history does not end at the origin or whose predictions are not
/// strictly after it.
#[pyfunction]
#[allow(clippy::needless_pass_by_value)]
pub(super) fn check_origin_fit(
    times: Vec<i64>,
    origin: i64,
    history: Vec<usize>,
    predict: Vec<usize>,
) -> PyResult<()> {
    antecedent::estimate::forward_external::check_origin_fit(&times, origin, &history, &predict)
        .map_err(|error| crate::value_err(error.to_string()))
}

/// The history rows of each treatment arm (control, treated), or `None` when an arm is empty.
#[pyfunction]
#[allow(clippy::needless_pass_by_value)]
pub(super) fn forward_arm_histories(
    treatment: Vec<f64>,
    history: Vec<usize>,
) -> Option<(Vec<usize>, Vec<usize>)> {
    antecedent::estimate::forward_external::arm_histories(&treatment, &history)
}

/// The clock and covariate column positions of a learner study's series.
#[pyfunction]
#[allow(clippy::needless_pass_by_value)]
pub(super) fn forward_series_frame(
    names: Vec<String>,
    columns: Vec<numpy::PyReadonlyArray1<'_, f64>>,
    treatment: &str,
    outcome: &str,
) -> PyResult<(Vec<i64>, Vec<usize>)> {
    let columns: Vec<Vec<f64>> = columns.iter().map(super::copy_numeric_array).collect();
    antecedent::estimate::forward_external::series_frame(&names, &columns, treatment, outcome)
        .map_err(crate::py_err)
}
