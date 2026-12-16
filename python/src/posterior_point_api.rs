//! Supplied posterior means. Extract owned columns once, without a JSON round trip.
use antecedent::analysis::mechanism_discrepancy::{
    MechanismMeasurement, MechanismSummary, ParentSpec,
};
use antecedent::analysis::vector_treatment::VectorCovariance;
use antecedent::analysis::{PreparedCalculation, posterior_point as point};
use antecedent::estimate::EstimationError;
use pyo3::{IntoPyObjectExt, prelude::*};

type Plan<T> = PreparedCalculation<T, EstimationError>;
enum Program {
    Scalar(Plan<f64>),
    Vector(Plan<Vec<f64>>),
    Pair(Plan<(f64, f64)>),
    Coefficients(Plan<(Vec<f64>, Vec<f64>)>),
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedPosteriorPoint(Program);

#[pymethods]
impl PreparedPosteriorPoint {
    fn run(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let ctx = crate::execution_api::context(0);
        macro_rules! evaluate {
            ($program:expr) => {
                crate::detach_catch(py, || {
                    $program.run(&ctx).map_err(|e| crate::py_err(antecedent::CausalError::from(e)))
                })?
                .into_py_any(py)
            };
        }
        match &self.0 {
            Program::Scalar(p) => evaluate!(p),
            Program::Vector(p) => evaluate!(p),
            Program::Pair(p) => evaluate!(p),
            Program::Coefficients(p) => evaluate!(p),
        }
    }
}

type Design = (usize, usize, Vec<f64>, Vec<f64>, f64);
fn design((n_rows, first_treatment, gram, xty, rss): Design) -> point::DesignSummary {
    point::DesignSummary { n_rows, first_treatment, gram, xty, rss }
}
type Columns = Vec<(String, Vec<f64>)>;
fn columns(values: Columns) -> Vec<point::NamedColumn<'static>> {
    values.into_iter().map(|(name, data)| point::NamedColumn::new(name, data)).collect()
}
type Treatment = (String, Vec<f64>, Vec<String>, String);
type Categorical = (
    Vec<f64>,
    String,
    Columns,
    Vec<String>,
    Vec<String>,
    bool,
    String,
    usize,
    Vec<(String, String)>,
    Option<String>,
    String,
);
type Mechanism =
    (String, String, String, Vec<(String, String)>, String, usize, Vec<f64>, Vec<f64>, f64);

#[pyfunction]
fn posterior_point_prepare(
    kind: &str,
    inputs: &Bound<'_, PyAny>,
    scale: f64,
) -> PyResult<PreparedPosteriorPoint> {
    use point::{
        DirichletNamespace as D, LocalQuadraticNamespace as Q, ScalarNamespace as S,
        ScoreNamespace as C,
    };
    let ctx = crate::execution_api::context(0);
    let request = point::PosteriorRequest::IndependentNormal { scale };
    let invalid = || crate::value_err("invalid posterior point declaration or namespace");
    let scalar = |name: &str| {
        Ok::<_, PyErr>(match name {
            "refresh" => S::Refresh,
            "constancy" => S::Constancy,
            "scenario_covariance" => S::ScenarioCovariance,
            _ => return Err(invalid()),
        })
    };
    let program = match kind {
        "normal_mean" => {
            let (values, ns): (Vec<f64>, String) = inputs.extract()?;
            Program::Scalar(
                point::prepare_normal_mean(values, request, scalar(&ns)?, &ctx)
                    .map_err(crate::py_err)?,
            )
        }
        "known_variance" => {
            let (value, variance, ns): (f64, f64, String) = inputs.extract()?;
            Program::Scalar(
                point::prepare_known_variance(value, variance, request, scalar(&ns)?, &ctx)
                    .map_err(crate::py_err)?,
            )
        }
        "covariance_entries" => {
            let (entries, variances) = inputs.extract()?;
            Program::Vector(
                point::prepare_covariance_entries(entries, variances, request, &ctx)
                    .map_err(crate::py_err)?,
            )
        }
        "dirichlet_mean" | "dirichlet_supported" => {
            let (values, ns): (Vec<f64>, String) = inputs.extract()?;
            let namespace = match ns.as_str() {
                "decision" => D::Decision,
                "functional_inverse" => D::FunctionalInverse,
                "finite_action_inverse" => D::FiniteActionInverse,
                "binary_recovery" => D::BinaryRecovery,
                "chain_recovery" => D::ChainRecovery,
                "multi_source" => D::MultiSource,
                "two_step_temporal" => D::TwoStepTemporal,
                "admg_conditional" => D::AdmgConditional,
                "initial_state" => D::InitialState,
                "msm" => D::Msm,
                _ => return Err(invalid()),
            };
            let bind = if kind == "dirichlet_mean" {
                point::prepare_dirichlet_mean
            } else {
                point::prepare_dirichlet_supported
            };
            Program::Vector(bind(values, request, namespace, &ctx).map_err(crate::py_err)?)
        }
        "learned_continuous" => Program::Scalar(
            point::prepare_learned_continuous(inputs.extract()?, request, &ctx)
                .map_err(crate::py_err)?,
        ),
        "smoothed_dose" => Program::Vector(
            point::prepare_smoothed_dose(inputs.extract()?, request, &ctx)
                .map_err(crate::py_err)?,
        ),
        "score_contrast" => {
            let (control, treated, ns): (Vec<f64>, Vec<f64>, String) = inputs.extract()?;
            let namespace = match ns.as_str() {
                "penalized" => C::Penalized,
                "clustered" => C::Clustered,
                "batch_retarget" => C::BatchRetarget,
                "learned_continuous" => C::LearnedContinuous,
                "smoothed_dose" => C::SmoothedDose,
                _ => return Err(invalid()),
            };
            Program::Scalar(
                point::prepare_score_contrast(control, treated, request, namespace, &ctx)
                    .map_err(crate::py_err)?,
            )
        }
        "local_quadratic" => {
            let (dose, outcome, at, bandwidth, ns): (Vec<f64>, Vec<f64>, f64, f64, String) =
                inputs.extract()?;
            let namespace = match ns.as_str() {
                "quadratic_dose" => Q::QuadraticDose,
                "dose_grid" => Q::DoseGrid,
                _ => return Err(invalid()),
            };
            Program::Pair(
                point::prepare_local_quadratic(
                    dose, outcome, at, bandwidth, request, namespace, &ctx,
                )
                .map_err(crate::py_err)?,
            )
        }
        "mediation_coefficients" => {
            let (m, y) = inputs.extract()?;
            Program::Coefficients(
                point::prepare_mediation_coefficients(design(m), design(y), request, &ctx)
                    .map_err(crate::py_err)?,
            )
        }
        "latent_class" => Program::Vector(
            point::prepare_latent_class(
                inputs.extract::<Vec<Design>>()?.into_iter().map(design).collect(),
                request,
                &ctx,
            )
            .map_err(crate::py_err)?,
        ),
        "marginal_structural_model" => Program::Scalar(
            point::prepare_marginal_structural_model(
                crate::msm_sensitivity_api::strata_of(inputs.extract()?),
                request,
                &ctx,
            )
            .map_err(crate::py_err)?,
        ),
        "mechanism_coefficients" => {
            let (label, node, node_unit, parents, protocol_id, n, xtx, xty, yty): Mechanism =
                inputs.extract()?;
            let measurement = MechanismMeasurement {
                node,
                node_unit,
                protocol_id,
                parents: parents
                    .into_iter()
                    .map(|(name, unit)| ParentSpec { name, unit })
                    .collect(),
            };
            Program::Vector(
                point::prepare_mechanism_coefficients(
                    MechanismSummary { label, measurement, n, xtx, xty, yty },
                    request,
                    &ctx,
                )
                .map_err(crate::py_err)?,
            )
        }
        "vector_treatment" => {
            let (outcome, row_snapshot, adjustment, treatments): (
                Vec<f64>,
                String,
                Columns,
                Vec<Treatment>,
            ) = inputs.extract()?;
            let input = point::VectorTreatmentInput {
                outcome: outcome.into(),
                row_snapshot: row_snapshot.into(),
                adjustment: columns(adjustment),
                treatments: treatments
                    .into_iter()
                    .map(|(name, values, set, snapshot)| point::TreatmentColumn {
                        name: name.into(),
                        values: values.into(),
                        adjustment_set: set.into_iter().map(Into::into).collect(),
                        row_snapshot: snapshot.into(),
                    })
                    .collect(),
            };
            Program::Vector(
                point::prepare_vector_treatment(input, request, &ctx).map_err(crate::py_err)?,
            )
        }
        "categorical_treatment" => {
            let (
                outcome,
                row_snapshot,
                adjustment,
                levels,
                declared_levels,
                ordered,
                reference,
                min_level_rows,
                pairwise,
                direction,
                cov,
            ): Categorical = inputs.extract()?;
            let input = point::CategoricalTreatmentInput {
                outcome: outcome.into(),
                row_snapshot: row_snapshot.into(),
                adjustment: columns(adjustment),
                levels: levels.into(),
            };
            let monotonicity = match direction.as_deref() {
                None => None,
                Some("non_decreasing") => Some(point::MonotonicityDirection::NonDecreasing),
                Some("non_increasing") => Some(point::MonotonicityDirection::NonIncreasing),
                _ => return Err(invalid()),
            };
            let covariance = match cov.as_str() {
                "model_based" => VectorCovariance::ModelBased,
                "hc0" => VectorCovariance::Hc0,
                "hc1" => VectorCovariance::Hc1,
                "hc2" => VectorCovariance::Hc2,
                "hc3" => VectorCovariance::Hc3,
                _ => return Err(invalid()),
            };
            let spec = point::CategoricalTreatmentSpec {
                declared_levels,
                reference,
                min_level_rows,
                pairwise,
                monotonicity,
                covariance,
                scale: if ordered {
                    point::LevelScale::Ordered
                } else {
                    point::LevelScale::Unordered
                },
            };
            Program::Vector(
                point::prepare_categorical_treatment(input, spec, request, &ctx)
                    .map_err(crate::py_err)?,
            )
        }
        _ => return Err(invalid()),
    };
    Ok(PreparedPosteriorPoint(program))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PreparedPosteriorPoint>()?;
    module.add_function(wrap_pyfunction!(posterior_point_prepare, module)?)
}
