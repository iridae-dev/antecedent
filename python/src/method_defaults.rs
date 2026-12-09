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
use antecedent::gcm::continuous_cyclic::OdePolicy;
use antecedent::gcm::nonlinear_equilibrium::SolvePolicy;
use antecedent::inference::GlmOptions;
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
/// Largest source count of an intrinsic-influence attribution: the default of the compiled
/// attribution query, passed through as a caller-overridable `max_sources` argument.
const INFLUENCE_MAX_SOURCES: usize = 64;
/// Significance level of a graph falsification.
const FALSIFICATION_SIGNIFICANCE: f64 = 0.05;
/// Permutations of a graph falsification.
const FALSIFICATION_PERMUTATIONS: usize = 200;
/// Fewest permutations a graph falsification reports on.
const FALSIFICATION_MIN_PERMUTATIONS: usize = 20;
/// Replicates of a graph-falsification conditional-independence test.
const FALSIFICATION_CI_REPLICATES: usize = 199;
/// Budget-solve tolerance of an inverse outcome.
const INVERSE_TOLERANCE: f64 = 1e-9;
/// Posterior draws of a dose-grid posterior.
const DOSE_GRID_DRAWS: usize = 4000;
/// Seed of a dose-grid posterior.
const DOSE_GRID_SEED: u64 = 0;
/// Simultaneous-band replicates of a dose-grid estimate.
const DOSE_GRID_BAND_REPLICATES: usize = 2000;
/// Simultaneous-band seed of a dose-grid estimate.
const DOSE_GRID_BAND_SEED: u64 = 1;
/// Nominal level of a decision-reliability interval.
const RELIABILITY_LEVEL: f64 = 0.95;
/// Initial step of a local cyclic coordinate fit.
const CYCLIC_FIT_INITIAL_STEP: f64 = 0.2;
/// Tolerance of a local cyclic coordinate fit.
const CYCLIC_FIT_TOLERANCE: f64 = 1e-5;
/// Sweep bound of a local cyclic coordinate fit.
const CYCLIC_FIT_MAX_SWEEPS: usize = 500;
/// Learning rate of a cyclic gradient fit.
const CYCLIC_GRADIENT_LEARNING_RATE: f64 = 0.1;
/// Score tolerance of a cyclic gradient fit.
const CYCLIC_GRADIENT_SCORE_TOLERANCE: f64 = 1e-6;
/// Iteration bound of a cyclic gradient fit.
const CYCLIC_GRADIENT_MAX_ITERATIONS: usize = 1000;
/// Chains of a cyclic conditional-structure posterior.
const CYCLIC_POSTERIOR_CHAINS: usize = 4;
/// Warmup draws of a cyclic conditional-structure posterior.
const CYCLIC_POSTERIOR_WARMUP: usize = 500;
/// Retained draws of a cyclic conditional-structure posterior.
const CYCLIC_POSTERIOR_DRAWS: usize = 1000;
/// Proposal scale of a cyclic conditional-structure posterior.
const CYCLIC_POSTERIOR_PROPOSAL_SCALE: f64 = 0.05;
/// Smallest Youden index (sensitivity plus specificity minus one) a binary misclassification
/// model may carry.
pub(crate) const MIN_YOUDEN: f64 = crate::measured_exposure_api::DEFAULT_MIN_YOUDEN;
/// Smallest reliability a continuous or replicated measurement model may carry.
const MIN_RELIABILITY: f64 = 0.1;
/// Smallest net detection of a binary exposure detection.
const MIN_NET_DETECTION: f64 = 0.1;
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

    let measurement = section(py, &table, "measurement_model")?;
    measurement.set_item("min_youden", MIN_YOUDEN)?;
    measurement.set_item("min_reliability", MIN_RELIABILITY)?;
    measurement.set_item("min_net_detection", MIN_NET_DETECTION)?;

    let falsification = section(py, &table, "graph_falsification")?;
    falsification.set_item("significance", FALSIFICATION_SIGNIFICANCE)?;
    falsification.set_item("n_permutations", FALSIFICATION_PERMUTATIONS)?;
    falsification.set_item("min_permutations", FALSIFICATION_MIN_PERMUTATIONS)?;
    falsification.set_item("ci_replicates", FALSIFICATION_CI_REPLICATES)?;

    section(py, &table, "inverse_outcome")?.set_item("tolerance", INVERSE_TOLERANCE)?;

    let dose = section(py, &table, "dose_grid")?;
    dose.set_item("draws", DOSE_GRID_DRAWS)?;
    dose.set_item("seed", DOSE_GRID_SEED)?;
    dose.set_item("band_replicates", DOSE_GRID_BAND_REPLICATES)?;
    dose.set_item("band_seed", DOSE_GRID_BAND_SEED)?;

    section(py, &table, "decision_reliability")?.set_item("level", RELIABILITY_LEVEL)?;

    let glm = GlmOptions::default();
    let glm_section = section(py, &table, "glm")?;
    glm_section.set_item("max_iter", glm.max_iter)?;
    glm_section.set_item("tolerance", glm.tol)?;

    let solve = SolvePolicy::default();
    let solve_section = section(py, &table, "cyclic_solve")?;
    solve_section.set_item("tolerance", solve.tolerance)?;
    solve_section.set_item("max_iterations", solve.max_iterations)?;
    solve_section.set_item("condition_warning", solve.condition_warning)?;
    solve_section.set_item("spectral_iterations", solve.spectral_iterations)?;

    let ode = OdePolicy::default();
    let ode_section = section(py, &table, "cyclic_ode")?;
    ode_section.set_item("absolute_tolerance", ode.absolute_tolerance)?;
    ode_section.set_item("relative_tolerance", ode.relative_tolerance)?;
    ode_section.set_item("initial_step", ode.initial_step)?;
    ode_section.set_item("max_steps", ode.max_steps)?;

    let fit = section(py, &table, "cyclic_fit")?;
    fit.set_item("initial_step", CYCLIC_FIT_INITIAL_STEP)?;
    fit.set_item("tolerance", CYCLIC_FIT_TOLERANCE)?;
    fit.set_item("max_sweeps", CYCLIC_FIT_MAX_SWEEPS)?;
    fit.set_item("learning_rate", CYCLIC_GRADIENT_LEARNING_RATE)?;
    fit.set_item("score_tolerance", CYCLIC_GRADIENT_SCORE_TOLERANCE)?;
    fit.set_item("max_iterations", CYCLIC_GRADIENT_MAX_ITERATIONS)?;

    let posterior = section(py, &table, "cyclic_posterior")?;
    posterior.set_item("chains", CYCLIC_POSTERIOR_CHAINS)?;
    posterior.set_item("warmup", CYCLIC_POSTERIOR_WARMUP)?;
    posterior.set_item("draws", CYCLIC_POSTERIOR_DRAWS)?;
    posterior.set_item("proposal_scale", CYCLIC_POSTERIOR_PROPOSAL_SCALE)?;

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
        let falsification = include_str!("prepared_api/graph_falsification.rs");
        assert_spelled(falsification, "significance", format!("{FALSIFICATION_SIGNIFICANCE:?}"));
        assert_spelled(falsification, "n_permutations", FALSIFICATION_PERMUTATIONS.to_string());
        assert_spelled(
            falsification,
            "min_permutations",
            FALSIFICATION_MIN_PERMUTATIONS.to_string(),
        );
        assert_spelled(falsification, "ci_replicates", FALSIFICATION_CI_REPLICATES.to_string());
        let inverse = include_str!("inverse_outcome_api.rs");
        assert_spelled(inverse, "tolerance", format!("{INVERSE_TOLERANCE:?}"));
        let evaluation = include_str!("model_operation_api.rs");
        assert_spelled(evaluation, "n_permutations", EVALUATION_PERMUTATIONS.to_string());
    }
}
