//! Keyword defaults of the native methods, read by Python.
//!
//! Python keyword signatures take their numbers from `antecedent._native.method_defaults()`
//! instead of repeating them. A default with an engine configuration is read from that
//! configuration's own constructor; one that exists only as a binding keyword is a constant
//! here, and a test ties it to the binding signature that applies it.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::latent_class_effects::LatentClassConfig;
use antecedent::analysis::nonlinear_mediation::NonlinearMediationConfig;
use antecedent::estimate::{FactorizedJointConfig, RidgeTuning};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Prior standard deviation of every logit coefficient of the treatment-score posterior.
const TREATMENT_SCORE_PRIOR_SD: f64 = 2.0;
/// Posterior draws of a treatment-score or pooled-measurement posterior.
const POSTERIOR_DRAWS: usize = 4000;
/// Score clipping bound of the treatment-score posterior.
const TREATMENT_SCORE_CLIP: f64 = 0.05;
/// Prior standard deviation of the temporal treatment-score intercept and slope.
const TEMPORAL_SCORE_PRIOR_SD: f64 = 1.0;
/// Replicates of a target refutation.
const REFUTE_REPLICATES: usize = 30;
/// Subsample fraction of a target refutation.
const REFUTE_SUBSET_FRACTION: f64 = 0.8;
/// Mediation sensitivity bound of a target refutation.
const REFUTE_MEDIATION_RHO_BAR: f64 = 0.1;
/// Replicates of a joint-panel experiment.
const PANEL_EXPERIMENT_REPLICATES: usize = 199;
/// Permutations of an intrinsic-influence attribution.
const INFLUENCE_PERMUTATIONS: usize = 200;
/// Outer Monte Carlo draws of an intrinsic-influence attribution.
const INFLUENCE_OUTER_DRAWS: usize = 200;
/// Inner Monte Carlo draws of an intrinsic-influence attribution.
const INFLUENCE_INNER_DRAWS: usize = 40;
/// Replicates of an intrinsic-influence attribution.
const INFLUENCE_REPLICATES: usize = 4;
/// Interval level of an intrinsic-influence attribution.
const INFLUENCE_LEVEL: f64 = 0.95;
/// Largest source count of an intrinsic-influence attribution.
const INFLUENCE_MAX_SOURCES: usize = 64;
/// Permutations of a fitted-model falsification evaluation.
const EVALUATION_PERMUTATIONS: usize = 20;

fn section<'py>(
    py: Python<'py>,
    table: &Bound<'py, PyDict>,
    name: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let section = PyDict::new(py);
    table.set_item(name, &section)?;
    Ok(section)
}

/// Keyword defaults of the native methods, grouped by method.
#[pyfunction]
fn method_defaults(py: Python<'_>) -> PyResult<Py<PyAny>> {
    let table = PyDict::new(py);

    let joint = FactorizedJointConfig::new(RidgeTuning::default());
    let cells = section(py, &table, "joint_cells")?;
    cells.set_item("folds", joint.folds)?;
    cells.set_item("inner_folds", RidgeTuning::default().inner_folds())?;
    cells.set_item("clip", joint.clip)?;
    cells.set_item("min_cell_ess", joint.min_cell_ess)?;
    cells.set_item("normalization_tolerance", joint.normalization_tolerance)?;
    cells.set_item("ordering_tolerance_sd", joint.ordering_tolerance_sd)?;

    let score = section(py, &table, "treatment_score")?;
    score.set_item("prior_sd", TREATMENT_SCORE_PRIOR_SD)?;
    score.set_item("draws", POSTERIOR_DRAWS)?;
    score.set_item("clip", TREATMENT_SCORE_CLIP)?;

    let temporal = section(py, &table, "temporal_score")?;
    temporal.set_item("intercept_sd", TEMPORAL_SCORE_PRIOR_SD)?;
    temporal.set_item("slope_sd", TEMPORAL_SCORE_PRIOR_SD)?;
    temporal.set_item("draws", POSTERIOR_DRAWS)?;

    let pooled = section(py, &table, "pooled_measurement")?;
    pooled.set_item("draws", POSTERIOR_DRAWS)?;

    let latent = LatentClassConfig::new(2, 0);
    let classes = section(py, &table, "latent_class")?;
    classes.set_item("restarts", latent.restarts)?;
    classes.set_item("max_iterations", latent.max_iterations)?;
    classes.set_item("tolerance", latent.tolerance)?;
    classes.set_item("min_class_weight", latent.min_class_weight)?;
    classes.set_item("min_separation", latent.min_separation)?;
    classes.set_item("variance_floor", latent.variance_floor)?;
    classes.set_item("bootstrap_replicates", latent.bootstrap_replicates)?;

    let mediation = NonlinearMediationConfig::default();
    let nonlinear = section(py, &table, "nonlinear_mediation")?;
    nonlinear.set_item("seed", mediation.seed)?;
    nonlinear.set_item("bootstrap_replicates", mediation.bootstrap_replicates)?;

    let refute = section(py, &table, "refute_target")?;
    refute.set_item("replicates", REFUTE_REPLICATES)?;
    refute.set_item("subset_fraction", REFUTE_SUBSET_FRACTION)?;
    refute.set_item("mediation_rho_bar", REFUTE_MEDIATION_RHO_BAR)?;

    let panel = section(py, &table, "joint_panel_experiment")?;
    panel.set_item("replicates", PANEL_EXPERIMENT_REPLICATES)?;

    let influence = section(py, &table, "intrinsic_influence")?;
    influence.set_item("n_permutations", INFLUENCE_PERMUTATIONS)?;
    influence.set_item("outer_draws", INFLUENCE_OUTER_DRAWS)?;
    influence.set_item("inner_draws", INFLUENCE_INNER_DRAWS)?;
    influence.set_item("replicates", INFLUENCE_REPLICATES)?;
    influence.set_item("level", INFLUENCE_LEVEL)?;
    influence.set_item("max_sources", INFLUENCE_MAX_SOURCES)?;

    let evaluation = section(py, &table, "model_evaluation")?;
    evaluation.set_item("n_permutations", EVALUATION_PERMUTATIONS)?;

    Ok(table.into_any().unbind())
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(method_defaults, module)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A constant that a binding signature also spells must equal that spelling.
    fn assert_spelled(source: &str, keyword: &str, value: String) {
        assert!(
            source.contains(&format!("{keyword}={value}")),
            "the binding signature must default {keyword} to {value}"
        );
    }

    #[test]
    fn binding_signatures_spell_the_constants_they_apply() {
        let score = include_str!("prepared_api/treatment_score.rs");
        assert_spelled(score, "prior_sd", format!("{TREATMENT_SCORE_PRIOR_SD:?}"));
        assert_spelled(score, "draws", POSTERIOR_DRAWS.to_string());
        assert_spelled(score, "clip", format!("{TREATMENT_SCORE_CLIP:?}"));
        assert_spelled(score, "intercept_sd", format!("{TEMPORAL_SCORE_PRIOR_SD:?}"));
        assert_spelled(score, "slope_sd", format!("{TEMPORAL_SCORE_PRIOR_SD:?}"));
        let target = include_str!("target_validation_api.rs");
        assert_spelled(target, "replicates", REFUTE_REPLICATES.to_string());
        assert_spelled(target, "subset_fraction", format!("{REFUTE_SUBSET_FRACTION:?}"));
        let influence = include_str!("intrinsic_influence_api.rs");
        assert_spelled(influence, "n_permutations", INFLUENCE_PERMUTATIONS.to_string());
        assert_spelled(influence, "outer_draws", INFLUENCE_OUTER_DRAWS.to_string());
        assert_spelled(influence, "inner_draws", INFLUENCE_INNER_DRAWS.to_string());
        assert_spelled(influence, "max_sources", INFLUENCE_MAX_SOURCES.to_string());
        let experiment = include_str!("joint_panel_api/experiment.rs");
        assert_spelled(experiment, "replicates", PANEL_EXPERIMENT_REPLICATES.to_string());
        let evaluation = include_str!("model_operation_api.rs");
        assert_spelled(evaluation, "n_permutations", EVALUATION_PERMUTATIONS.to_string());
    }
}
