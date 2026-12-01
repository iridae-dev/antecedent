//! The graphless units: one row per exact design-family method, with the run-time thresholds a
//! study must meet for the row to admit it.
//!
//! A row is keyed by family, design, method and inference claim. It names the compiled route
//! that runs it, the assignment unit its thresholds count, the estimators whose results it
//! admits, and every threshold; a threshold left out does not constrain. The claim a row makes
//! (estimand, scope, limitations) is not here: it is hand-authored beside the other claims.
//!
//! Rows stay sorted by key; adding a graphless unit is one row here.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

/// One graphless unit: its key, its route, its estimators and its run-time thresholds.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "one flat support row; the requires_* flags are independent gates"
)]
pub struct GraphlessSupportRow {
    pub family: &'static str,
    pub design: &'static str,
    pub method: &'static str,
    pub inference_claim: &'static str,
    /// The `PlanRoute::as_str` name of the compiled route that runs the row.
    pub route: &'static str,
    /// `unit`, `cluster` or `sequence`: what the assignment thresholds count.
    pub assignment_unit: &'static str,
    /// The estimators whose results the row admits.
    pub estimators: &'static [&'static str],
    pub min_rows: usize,
    pub min_assignment_units_per_arm: usize,
    pub min_blocks: usize,
    pub min_block_arm: usize,
    pub min_factorial_cell: usize,
    pub min_action_rows: usize,
    pub min_reported_intervals: usize,
    pub min_policy_matches: usize,
    pub min_reference_matches: usize,
    pub min_bin_rows: usize,
    pub min_bin_arm_rows: usize,
    pub min_group_rows: usize,
    pub min_group_arm_rows: usize,
    pub min_local_rows: usize,
    /// Bootstrap replicates or posterior draws that produced the interval.
    pub min_interval_resamples: usize,
    pub min_effective_sample_size: f64,
    pub min_dose_density: f64,
    pub min_expected_arm_units: f64,
    /// Absolute first-stage estimate over its standard error.
    pub min_first_stage_t: f64,
    /// Largest normalized kernel weight; zero for no bound.
    pub max_normalized_weight: f64,
    /// Most fitted covariates; zero for no bound.
    pub max_covariates: usize,
    pub min_probability: f64,
    pub all_reported_intervals: bool,
    pub requires_uncoupled_constraints: bool,
    pub requires_disjoint_nuisance_training: bool,
    pub requires_rank_ownership: bool,
    pub requires_balanced_sequences: bool,
    pub requires_known_density: bool,
}

impl GraphlessSupportRow {
    /// A row that constrains nothing; every table row overrides its key, route and unit.
    const UNBOUNDED: Self = Self {
        family: "",
        design: "",
        method: "",
        inference_claim: "",
        route: "",
        assignment_unit: "",
        estimators: &[],
        min_rows: 0,
        min_assignment_units_per_arm: 0,
        min_blocks: 0,
        min_block_arm: 0,
        min_factorial_cell: 0,
        min_action_rows: 0,
        min_reported_intervals: 0,
        min_policy_matches: 0,
        min_reference_matches: 0,
        min_bin_rows: 0,
        min_bin_arm_rows: 0,
        min_group_rows: 0,
        min_group_arm_rows: 0,
        min_local_rows: 0,
        min_interval_resamples: 0,
        min_effective_sample_size: 0.0,
        min_dose_density: 0.0,
        min_expected_arm_units: 0.0,
        min_first_stage_t: 0.0,
        max_normalized_weight: 0.0,
        max_covariates: 0,
        min_probability: 0.0,
        all_reported_intervals: false,
        requires_uncoupled_constraints: false,
        requires_disjoint_nuisance_training: false,
        requires_rank_ownership: false,
        requires_balanced_sequences: false,
        requires_known_density: false,
    };
}

/// Expand the rows `(family, design, method, inference_claim) { field: value, ... }` into
/// [`GRAPHLESS_ROWS`].
macro_rules! graphless_rows {
    ($(($family:literal, $design:literal, $method:literal, $claim:literal) {
        $($field:ident: $value:expr),* $(,)?
    })*) => {
        /// Every graphless unit, sorted by key.
        #[doc(hidden)]
        pub const GRAPHLESS_ROWS: &[GraphlessSupportRow] = &[$(GraphlessSupportRow {
            family: $family,
            design: $design,
            method: $method,
            inference_claim: $claim,
            $($field: $value,)*
            ..GraphlessSupportRow::UNBOUNDED
        },)*];
    };
}

graphless_rows! {
    ("association", "cross_section_linear_slope", "bootstrap_row", "slope_95_studentized_spread") {
        route: "AssociationStatic",
        assignment_unit: "unit",
        min_rows: 100,
        min_reported_intervals: 1,
        min_interval_resamples: 399,
    }
    ("association", "cross_section_linear_slope", "conjugate_normal_inverse_gamma", "slope_95_posterior_equal_tailed_interval") {
        route: "AssociationStatic",
        assignment_unit: "unit",
        min_rows: 100,
        min_reported_intervals: 1,
    }
    ("association", "cross_section_linear_slope", "sandwich_leverage_student", "slope_standard_error_95_normal_reference_interval") {
        route: "AssociationStatic",
        assignment_unit: "unit",
        min_rows: 100,
        min_reported_intervals: 1,
    }
    ("association", "series_linear_slope", "bayesian_bootstrap", "slope_95_posterior_equal_tailed_interval") {
        route: "AssociationTemporal",
        assignment_unit: "sequence",
        min_rows: 100,
        min_reported_intervals: 1,
        min_interval_resamples: 400,
    }
    ("association", "series_linear_slope", "bootstrap_circular_block", "slope_95_fixed_b_percentile_spread") {
        route: "AssociationTemporal",
        assignment_unit: "sequence",
        min_rows: 100,
        min_reported_intervals: 1,
        min_interval_resamples: 399,
    }
    ("association", "series_linear_slope", "sandwich_newey_west", "slope_standard_error_95_normal_reference_interval") {
        route: "AssociationTemporal",
        assignment_unit: "sequence",
        min_rows: 100,
        min_reported_intervals: 1,
    }
    ("complier_effect", "bernoulli", "bayesian_bootstrap_wald_ratio", "pointwise_95_posterior_quantiles") {
        route: "RandomizedEffect",
        assignment_unit: "unit",
        estimators: &["bayesian.complier_effect"],
        min_rows: 300,
        min_reported_intervals: 1,
        min_expected_arm_units: 150.0,
        min_probability: 0.5,
    }
    ("complier_effect", "bernoulli", "wald_ratio_influence", "pointwise_95_normal_interval") {
        route: "RandomizedEffect",
        assignment_unit: "unit",
        estimators: &["randomized.wald_cace_late"],
        min_rows: 400,
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    ("complier_effect", "bernoulli_one_sided", "wald_ratio_influence", "pointwise_95_normal_interval") {
        route: "RandomizedEffect",
        assignment_unit: "unit",
        estimators: &["randomized.wald_cace_late"],
        min_rows: 400,
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    ("continuous_dose_policy", "fixed_group_kernel", "inverse_density_kernel_paired_scores", "policy_reference_incremental_pointwise_95_normal_intervals") {
        route: "ContinuousDoseResponse",
        assignment_unit: "unit",
        estimators: &["policy.triangular_kernel_inverse_density"],
        min_rows: 600,
        min_reported_intervals: 3,
        min_group_rows: 300,
        min_local_rows: 80,
        min_effective_sample_size: 50.0,
        min_dose_density: 0.2,
        max_normalized_weight: 0.05,
        all_reported_intervals: true,
        requires_known_density: true,
    }
    ("continuous_dose_policy", "fixed_group_kernel", "quadratic_group_dose_conjugate_posterior", "policy_reference_incremental_pointwise_95_posterior_quantiles") {
        route: "ContinuousDoseResponse",
        assignment_unit: "unit",
        estimators: &["bayesian.continuous_dose_policy"],
        min_rows: 200,
        min_reported_intervals: 3,
        min_group_rows: 100,
        min_local_rows: 35,
        all_reported_intervals: true,
    }
    ("difference_in_differences", "augmented_panel", "whole_cluster_bootstrap_supplied_nuisance_held_fixed", "pointwise_95_normal_interval") {
        route: "PanelDid",
        assignment_unit: "cluster",
        min_rows: 200,
        min_assignment_units_per_arm: 85,
        min_blocks: 200,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
        min_probability: 0.25,
    }
    ("difference_in_differences", "covariate_adjusted_two_period", "doubly_robust_cluster_multiplier_refit", "pointwise_95_student_interval") {
        route: "PanelDid",
        assignment_unit: "cluster",
        min_rows: 400,
        min_assignment_units_per_arm: 85,
        min_blocks: 200,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
        max_covariates: 1,
        min_probability: 0.1,
    }
    ("difference_in_differences", "covariate_adjusted_two_period", "inverse_probability_weighting_cluster_multiplier_refit", "pointwise_95_student_interval") {
        route: "PanelDid",
        assignment_unit: "cluster",
        min_rows: 400,
        min_assignment_units_per_arm: 85,
        min_blocks: 200,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
        max_covariates: 1,
        min_probability: 0.1,
    }
    ("difference_in_differences", "covariate_adjusted_two_period", "outcome_regression_cluster_multiplier_refit", "pointwise_95_student_interval") {
        route: "PanelDid",
        assignment_unit: "cluster",
        min_rows: 400,
        min_assignment_units_per_arm: 85,
        min_blocks: 200,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
        max_covariates: 1,
        min_probability: 0.1,
    }
    ("difference_in_differences", "panel_2x2", "cluster_change_scores_cr1", "pointwise_95_normal_interval") {
        route: "PanelDid",
        assignment_unit: "cluster",
        estimators: &["panel_did"],
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 1,
    }
    ("difference_in_differences", "panel_2x2", "normal_inverse_gamma_change_score_posterior_prior_scale_100", "pointwise_95_posterior_quantiles") {
        route: "PanelDid",
        assignment_unit: "unit",
        estimators: &["bayesian.panel_did"],
        min_rows: 44,
        min_assignment_units_per_arm: 22,
        min_reported_intervals: 1,
    }
    ("difference_in_differences", "repeated_cross_section_2x2", "four_cell_cluster_scores_cr1", "pointwise_95_normal_interval") {
        route: "PanelDid",
        assignment_unit: "cluster",
        min_assignment_units_per_arm: 30,
        min_blocks: 4,
        min_block_arm: 30,
        min_reported_intervals: 1,
    }
    ("difference_in_differences", "staggered_event_study", "never_treated_event_study_cluster_cr1", "post_adoption_event_time_pointwise_95_normal_intervals") {
        route: "PanelDid",
        assignment_unit: "cluster",
        min_assignment_units_per_arm: 24,
        min_reported_intervals: 1,
    }
    ("difference_in_differences", "staggered_heterogeneity_robust", "bayesian_bootstrap_callaway_santanna_not_yet_treated", "simple_aggregate_pointwise_95_posterior_quantiles") {
        route: "PanelDid",
        assignment_unit: "cluster",
        min_rows: 675,
        min_assignment_units_per_arm: 35,
        min_blocks: 135,
        min_reported_intervals: 1,
        min_interval_resamples: 2000,
    }
    ("difference_in_differences", "staggered_heterogeneity_robust", "callaway_santanna_never_treated_cluster_bootstrap_refit", "simple_aggregate_pointwise_95_student_interval") {
        route: "PanelDid",
        assignment_unit: "cluster",
        min_rows: 675,
        min_assignment_units_per_arm: 35,
        min_blocks: 135,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
    }
    ("difference_in_differences", "staggered_heterogeneity_robust", "callaway_santanna_not_yet_treated_cluster_multiplier_refit", "simple_aggregate_pointwise_95_student_interval") {
        route: "PanelDid",
        assignment_unit: "cluster",
        min_rows: 675,
        min_assignment_units_per_arm: 35,
        min_blocks: 135,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
    }
    ("difference_in_differences", "staggered_heterogeneity_robust", "imputation_not_yet_treated_cluster_multiplier_refit", "simple_aggregate_pointwise_95_student_interval") {
        route: "PanelDid",
        assignment_unit: "cluster",
        min_rows: 675,
        min_assignment_units_per_arm: 35,
        min_blocks: 135,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
    }
    ("difference_in_differences", "staggered_heterogeneity_robust", "sun_abraham_never_treated_cluster_multiplier_refit", "simple_aggregate_pointwise_95_student_interval") {
        route: "PanelDid",
        assignment_unit: "cluster",
        min_rows: 675,
        min_assignment_units_per_arm: 35,
        min_blocks: 135,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
    }
    ("history_match", "within_period_history_outcome_model", "conjugate_gaussian_period_outcome_model_prior_scale_10", "pointwise_95_posterior_quantiles") {
        route: "HistoryMatch",
        assignment_unit: "unit",
        estimators: &["bayesian.period_history_outcome_model"],
        min_rows: 135,
        min_assignment_units_per_arm: 50,
        min_blocks: 3,
        min_reported_intervals: 1,
        min_interval_resamples: 2000,
    }
    ("history_match", "within_period_nearest_history", "period_newey_west_fixed_b", "pointwise_95_fixed_b_interval") {
        route: "HistoryMatch",
        assignment_unit: "cluster",
        estimators: &["matching.period_history_contrast"],
        min_blocks: 8,
        min_block_arm: 25,
        min_reported_intervals: 1,
    }
    ("interference", "cluster_randomization_total", "cluster_student_reference_posterior", "exposure_contrast_pointwise_95_posterior_quantiles") {
        route: "InterferenceDag",
        assignment_unit: "cluster",
        estimators: &["interference.cluster_bayesian_bootstrap"],
        min_assignment_units_per_arm: 9,
        min_reported_intervals: 1,
    }
    ("interference", "cluster_randomization_total", "cluster_total_neyman_welch", "exposure_contrast_pointwise_95_student_interval") {
        route: "InterferenceDag",
        assignment_unit: "cluster",
        estimators: &["interference.cluster_neyman"],
        min_assignment_units_per_arm: 8,
        min_reported_intervals: 1,
    }
    ("interference", "observational_known_exposure", "observational_known_exposure_cluster_t", "exposure_contrast_pointwise_95_student_interval") {
        route: "InterferenceDag",
        assignment_unit: "cluster",
        estimators: &["interference.observational_ipw"],
        min_assignment_units_per_arm: 8,
        min_blocks: 30,
        min_reported_intervals: 1,
        requires_known_density: true,
    }
    ("interference", "two_stage_saturation", "saturation_cluster_neyman_welch", "exposure_contrast_pointwise_95_student_interval") {
        route: "InterferenceDag",
        assignment_unit: "cluster",
        estimators: &["interference.saturation_exact"],
        min_assignment_units_per_arm: 24,
        min_blocks: 2,
        min_block_arm: 8,
        min_reported_intervals: 1,
    }
    ("iv_bounds", "binary_instrument", "imbens_manski_row_bootstrap", "identified_set_endpoints_95_imbens_manski_interval") {
        route: "IvBounds",
        assignment_unit: "unit",
        estimators: &["iv_bounds.balke_pearl"],
        min_rows: 500,
        min_reported_intervals: 1,
        min_interval_resamples: 399,
    }
    ("iv_bounds", "binary_instrument", "posterior_endpoint_quantiles", "identified_set_endpoints_95_posterior_quantiles") {
        route: "IvBounds",
        assignment_unit: "unit",
        estimators: &["bayesian.iv_bounds.endpoint_bootstrap"],
        min_rows: 500,
        min_reported_intervals: 1,
        min_interval_resamples: 400,
    }
    ("local_polynomial_ratio", "fuzzy_jump", "joint_local_linear_gaussian_posterior_prior_scale_100", "pointwise_95_posterior_quantiles") {
        route: "LocalPolynomialRatio",
        assignment_unit: "unit",
        estimators: &["bayesian.local_ratio"],
        min_assignment_units_per_arm: 80,
        min_reported_intervals: 1,
        min_interval_resamples: 2000,
        min_first_stage_t: 6.33,
    }
    ("local_polynomial_ratio", "fuzzy_jump", "local_quadratic_cubic_rbc_hc0_delta", "pointwise_95_normal_interval") {
        route: "LocalPolynomialRatio",
        assignment_unit: "unit",
        estimators: &["local_ratio"],
        min_assignment_units_per_arm: 5,
        min_reported_intervals: 1,
    }
    ("local_polynomial_ratio", "fuzzy_jump", "local_quadratic_cubic_rbc_hc0_delta_declared_bandwidth_with_diagnostics", "pointwise_95_normal_interval") {
        route: "LocalPolynomialRatio",
        assignment_unit: "unit",
        min_assignment_units_per_arm: 150,
        min_reported_intervals: 1,
        min_first_stage_t: 5.5,
    }
    ("local_polynomial_ratio", "fuzzy_jump", "local_quadratic_cubic_rbc_hc0_delta_mse_optimal_bandwidth", "pointwise_95_normal_interval") {
        route: "LocalPolynomialRatio",
        assignment_unit: "unit",
        min_rows: 600,
        min_assignment_units_per_arm: 114,
        min_reported_intervals: 1,
        min_first_stage_t: 4.8,
    }
    ("local_polynomial_ratio", "regression_kink", "joint_local_linear_gaussian_posterior_prior_scale_100", "pointwise_95_posterior_quantiles") {
        route: "LocalPolynomialRatio",
        assignment_unit: "unit",
        estimators: &["bayesian.local_ratio"],
        min_assignment_units_per_arm: 80,
        min_reported_intervals: 1,
        min_interval_resamples: 2000,
        min_first_stage_t: 8.77,
    }
    ("local_polynomial_ratio", "regression_kink", "local_quartic_slope_rbc_hc0_delta", "pointwise_95_normal_interval") {
        route: "LocalPolynomialRatio",
        assignment_unit: "unit",
        min_assignment_units_per_arm: 6,
        min_reported_intervals: 1,
    }
    ("local_polynomial_ratio", "regression_kink", "local_quartic_slope_rbc_hc0_delta_mse_optimal_bandwidth", "pointwise_95_normal_interval") {
        route: "LocalPolynomialRatio",
        assignment_unit: "unit",
        min_rows: 600,
        min_assignment_units_per_arm: 99,
        min_reported_intervals: 1,
        min_first_stage_t: 4.46,
    }
    ("local_polynomial_ratio", "temporal_fuzzy_jump", "local_quadratic_cubic_rbc_prewhitened_block_bayesian_bootstrap", "pointwise_95_posterior_quantiles") {
        route: "LocalPolynomialRatio",
        assignment_unit: "unit",
        min_assignment_units_per_arm: 149,
        min_reported_intervals: 1,
        min_interval_resamples: 500,
        min_first_stage_t: 1_000_000.0,
    }
    ("local_polynomial_ratio", "temporal_fuzzy_jump", "local_quadratic_cubic_rbc_prewhitened_block_bootstrap", "pointwise_95_student_interval") {
        route: "LocalPolynomialRatio",
        assignment_unit: "unit",
        min_assignment_units_per_arm: 149,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
        min_first_stage_t: 1_000_000.0,
    }
    ("local_polynomial_ratio", "temporal_regression_kink", "local_quartic_slope_rbc_prewhitened_block_bayesian_bootstrap", "pointwise_95_posterior_quantiles") {
        route: "LocalPolynomialRatio",
        assignment_unit: "unit",
        min_assignment_units_per_arm: 149,
        min_reported_intervals: 1,
        min_interval_resamples: 500,
        min_first_stage_t: 16.6,
    }
    ("local_polynomial_ratio", "temporal_regression_kink", "local_quartic_slope_rbc_prewhitened_block_bootstrap", "pointwise_95_student_interval") {
        route: "LocalPolynomialRatio",
        assignment_unit: "unit",
        min_assignment_units_per_arm: 149,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
        min_first_stage_t: 16.6,
    }
    ("longitudinal_regime", "fitted_q_binary_baseline_h2_external_split_gaussian_v1", "fold_owned_subject_refit_percentile", "fixed_regime_value_pointwise_95_percentile_interval") {
        route: "LongitudinalRegime",
        assignment_unit: "unit",
        estimators: &["longitudinal.g_formula_regime"],
        min_rows: 800,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
        min_probability: 0.5,
    }
    ("longitudinal_regime", "fitted_q_binary_baseline_h2_internal_crossfit_gaussian_v1", "fold_owned_subject_refit_percentile", "fixed_regime_value_pointwise_95_percentile_interval") {
        route: "LongitudinalRegime",
        assignment_unit: "unit",
        estimators: &["longitudinal.g_formula_regime"],
        min_rows: 800,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
        min_probability: 0.5,
    }
    ("longitudinal_regime", "fixed_h2_four_schedules_vs_never_treat_gaussian_v1", "paired_schedule_score_max_t", "simultaneous_95_fixed_schedule_contrasts") {
        route: "LongitudinalRegime",
        assignment_unit: "unit",
        estimators: &["longitudinal.ipw_regime"],
        min_rows: 800,
        min_reported_intervals: 3,
        min_interval_resamples: 199,
        min_probability: 0.5,
        all_reported_intervals: true,
    }
    ("longitudinal_regime", "known_sequential_randomized_additive_msm", "stabilized_ipw_cr1_scores", "intercept_and_period_effects_pointwise_95_normal_intervals") {
        route: "LongitudinalRegime",
        assignment_unit: "unit",
        estimators: &["longitudinal.ipw_regime", "longitudinal.marginal_structural_model"],
        min_rows: 300,
        min_reported_intervals: 3,
        min_effective_sample_size: 150.0,
        min_probability: 0.4,
        all_reported_intervals: true,
    }
    ("longitudinal_regime", "known_sequential_randomized_four_period", "subject_excluded_q_sequential_dr_scores", "conditional_q_pointwise_95_normal_interval") {
        route: "LongitudinalRegime",
        assignment_unit: "unit",
        estimators: &["longitudinal.sequential_dr_regime"],
        min_rows: 2400,
        min_reported_intervals: 1,
        min_probability: 0.45,
        requires_disjoint_nuisance_training: true,
    }
    ("longitudinal_regime", "known_sequential_randomized_three_period", "subject_excluded_q_sequential_dr_scores", "conditional_q_pointwise_95_normal_interval") {
        route: "LongitudinalRegime",
        assignment_unit: "unit",
        estimators: &["longitudinal.sequential_dr_regime"],
        min_rows: 800,
        min_reported_intervals: 1,
        min_probability: 0.5,
        requires_disjoint_nuisance_training: true,
    }
    ("longitudinal_regime", "known_sequential_randomized_two_period", "fixed_known_q_g_formula_scores", "conditional_q_pointwise_95_normal_interval") {
        route: "LongitudinalRegime",
        assignment_unit: "unit",
        estimators: &["longitudinal.g_formula_regime"],
        min_rows: 300,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    ("longitudinal_regime", "known_sequential_randomized_two_period", "subject_excluded_q_sequential_dr_bayesian_bootstrap", "conditional_q_pointwise_95_posterior_quantiles") {
        route: "LongitudinalRegime",
        assignment_unit: "unit",
        estimators: &["bayesian.sequential_regime_value"],
        min_rows: 200,
        min_reported_intervals: 1,
        min_interval_resamples: 2000,
        min_probability: 0.5,
    }
    ("longitudinal_regime", "known_sequential_randomized_two_period", "subject_excluded_q_sequential_dr_scores", "conditional_q_pointwise_95_normal_interval") {
        route: "LongitudinalRegime",
        assignment_unit: "unit",
        estimators: &["longitudinal.sequential_dr_regime"],
        min_rows: 300,
        min_reported_intervals: 1,
        min_probability: 0.4,
        requires_disjoint_nuisance_training: true,
    }
    ("longitudinal_regime", "learned_h2_four_schedules_tied_gaussian_v1", "held_out_schedule_value_and_paired_score_max_t", "pointwise_95_selected_value_and_simultaneous_95_optimum_set") {
        route: "LongitudinalRegime",
        assignment_unit: "unit",
        estimators: &["longitudinal.ipw_regime"],
        min_rows: 400,
        min_reported_intervals: 7,
        min_interval_resamples: 199,
        min_probability: 0.5,
        all_reported_intervals: true,
    }
    ("longitudinal_regime", "learned_h2_four_schedules_unique_gaussian_v1", "held_out_schedule_value_and_paired_score_max_t", "pointwise_95_selected_value_and_simultaneous_95_optimum_set") {
        route: "LongitudinalRegime",
        assignment_unit: "unit",
        estimators: &["longitudinal.ipw_regime"],
        min_rows: 400,
        min_reported_intervals: 7,
        min_interval_resamples: 199,
        min_probability: 0.5,
        all_reported_intervals: true,
    }
    ("policy_value", "binary_aipw", "fixed_held_out_randomized_aipw_scores", "paired_policy_incremental_pointwise_95_normal_intervals") {
        route: "PolicyValue",
        assignment_unit: "unit",
        min_rows: 300,
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 2,
        min_policy_matches: 10,
        min_reference_matches: 10,
        min_probability: 0.5,
        all_reported_intervals: true,
        requires_uncoupled_constraints: true,
        requires_disjoint_nuisance_training: true,
    }
    ("policy_value", "binary_aipw_crossfit", "fixed_crossfit_randomized_aipw_scores", "paired_policy_incremental_pointwise_95_normal_intervals") {
        route: "PolicyValue",
        assignment_unit: "unit",
        estimators: &["randomized.dr_policy"],
        min_rows: 300,
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 2,
        min_policy_matches: 10,
        min_reference_matches: 10,
        min_probability: 0.5,
        all_reported_intervals: true,
        requires_uncoupled_constraints: true,
    }
    ("policy_value", "binary_aipw_uplift", "fixed_held_out_randomized_aipw_frozen_rank_scores", "paired_policy_incremental_and_all_uplift_pointwise_95_normal_intervals") {
        route: "PolicyValue",
        assignment_unit: "unit",
        min_assignment_units_per_arm: 50,
        min_reported_intervals: 3,
        min_policy_matches: 10,
        min_reference_matches: 10,
        min_bin_rows: 300,
        min_bin_arm_rows: 50,
        min_probability: 0.5,
        all_reported_intervals: true,
        requires_uncoupled_constraints: true,
        requires_disjoint_nuisance_training: true,
        requires_rank_ownership: true,
    }
    ("policy_value", "binary_ipw", "fixed_randomized_ipw_scores", "paired_policy_incremental_pointwise_95_normal_intervals") {
        route: "PolicyValue",
        assignment_unit: "unit",
        estimators: &["randomized.ipw_policy"],
        min_rows: 120,
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 2,
        min_policy_matches: 10,
        min_reference_matches: 10,
        min_probability: 0.5,
        all_reported_intervals: true,
        requires_uncoupled_constraints: true,
    }
    ("policy_value", "binary_ipw", "fixed_randomized_ipw_scores_bayesian_bootstrap", "incremental_pointwise_95_posterior_quantiles") {
        route: "PolicyValue",
        assignment_unit: "unit",
        estimators: &["bayesian.binary_policy_value"],
        min_rows: 200,
        min_assignment_units_per_arm: 80,
        min_reported_intervals: 1,
        min_policy_matches: 80,
        min_reference_matches: 80,
        min_interval_resamples: 2000,
        min_probability: 0.5,
    }
    ("policy_value", "binary_ipw_regret", "fixed_randomized_ipw_finite_class_scores", "finite_class_regret_simultaneous_95_normal_interval") {
        route: "PolicyValue",
        assignment_unit: "unit",
        estimators: &["randomized.ipw_policy"],
        min_rows: 400,
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 2,
        min_policy_matches: 10,
        min_reference_matches: 10,
        min_probability: 0.2,
        all_reported_intervals: true,
        requires_uncoupled_constraints: true,
    }
    ("policy_value", "binary_ipw_uplift", "fixed_randomized_ipw_frozen_rank_scores", "paired_policy_incremental_and_all_uplift_pointwise_95_normal_intervals") {
        route: "PolicyValue",
        assignment_unit: "unit",
        min_assignment_units_per_arm: 50,
        min_reported_intervals: 3,
        min_policy_matches: 10,
        min_reference_matches: 10,
        min_bin_rows: 300,
        min_bin_arm_rows: 50,
        min_probability: 0.5,
        all_reported_intervals: true,
        requires_uncoupled_constraints: true,
        requires_rank_ownership: true,
    }
    ("policy_value", "multi_action_ipw", "fixed_randomized_multi_action_ipw_scores", "paired_policy_incremental_pointwise_95_normal_intervals") {
        route: "PolicyValue",
        assignment_unit: "unit",
        estimators: &["randomized.multi_action_ipw_policy"],
        min_rows: 300,
        min_action_rows: 50,
        min_reported_intervals: 2,
        min_policy_matches: 10,
        min_reference_matches: 10,
        min_probability: 0.2,
        all_reported_intervals: true,
        requires_uncoupled_constraints: true,
    }
    ("policy_value", "multi_action_ipw_cate", "fixed_randomized_multi_action_ipw_fixed_group_scores", "paired_policy_incremental_and_all_cate_pointwise_95_normal_intervals") {
        route: "PolicyValue",
        assignment_unit: "unit",
        estimators: &["randomized.multi_action_ipw_policy_net"],
        min_rows: 300,
        min_action_rows: 50,
        min_reported_intervals: 3,
        min_policy_matches: 10,
        min_reference_matches: 10,
        min_group_rows: 300,
        min_group_arm_rows: 50,
        min_probability: 0.2,
        all_reported_intervals: true,
        requires_uncoupled_constraints: true,
    }
    ("randomized_effect", "bernoulli", "ancova_hc0", "pointwise_95_normal_interval") {
        route: "RandomizedEffect",
        assignment_unit: "unit",
        estimators: &["randomized.ancova_itt"],
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 1,
        min_expected_arm_units: 40.0,
        max_covariates: 2,
        min_probability: 0.2,
    }
    ("randomized_effect", "bernoulli", "estimated_cuped_ht_score", "pointwise_95_normal_interval") {
        route: "RandomizedEffect",
        assignment_unit: "unit",
        estimators: &["randomized.estimated_cuped_ht_itt"],
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 1,
        min_expected_arm_units: 40.0,
        min_probability: 0.2,
    }
    ("randomized_effect", "bernoulli", "fixed_cuped_ht_score", "pointwise_95_normal_interval") {
        route: "RandomizedEffect",
        assignment_unit: "unit",
        estimators: &["randomized.fixed_cuped_ht_itt"],
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 1,
        min_expected_arm_units: 40.0,
        min_probability: 0.2,
    }
    ("randomized_effect", "bernoulli", "gaussian_ipow_modular_posterior", "conditional_pseudo_posterior_pointwise_95_quantiles") {
        route: "RandomizedEffect",
        assignment_unit: "unit",
        min_rows: 6,
        min_assignment_units_per_arm: 3,
        min_action_rows: 3,
        min_reported_intervals: 1,
        all_reported_intervals: true,
    }
    ("randomized_effect", "bernoulli", "independent_action_ht_score", "pointwise_95_normal_interval") {
        route: "RandomizedEffect",
        assignment_unit: "unit",
        estimators: &["randomized.ht_itt"],
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 1,
        min_expected_arm_units: 40.0,
        min_probability: 0.2,
    }
    ("randomized_effect", "cluster", "estimated_cuped_cluster_totals", "pointwise_95_normal_interval") {
        route: "RandomizedEffect",
        assignment_unit: "cluster",
        estimators: &["randomized.cluster_estimated_cuped_itt"],
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 1,
    }
    ("randomized_effect", "cluster", "fixed_cuped_cluster_totals", "pointwise_95_normal_interval") {
        route: "RandomizedEffect",
        assignment_unit: "cluster",
        estimators: &["randomized.cluster_fixed_cuped_itt"],
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 1,
    }
    ("randomized_effect", "cluster", "neyman_unit_weighted_cluster_totals", "pointwise_95_normal_interval") {
        route: "RandomizedEffect",
        assignment_unit: "cluster",
        estimators: &["randomized.neyman_itt"],
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 1,
    }
    ("randomized_effect", "complete", "bernoulli_arm_superpopulation_posterior", "pointwise_95_posterior_quantiles") {
        route: "RandomizedEffect",
        assignment_unit: "unit",
        min_rows: 150,
        min_assignment_units_per_arm: 75,
        min_reported_intervals: 1,
    }
    ("randomized_effect", "complete", "gaussian_arm_finite_population_posterior", "pointwise_95_posterior_quantiles") {
        route: "RandomizedEffect",
        assignment_unit: "unit",
        estimators: &["bayesian.randomized_finite_population"],
        min_rows: 150,
        min_assignment_units_per_arm: 75,
        min_reported_intervals: 1,
    }
    ("randomized_effect", "complete", "gaussian_arm_superpopulation_posterior", "pointwise_95_posterior_quantiles") {
        route: "RandomizedEffect",
        assignment_unit: "unit",
        estimators: &["bayesian.randomized_superpopulation"],
        min_rows: 150,
        min_assignment_units_per_arm: 75,
        min_reported_intervals: 1,
    }
    ("randomized_effect", "complete", "gaussian_ipow_modular_posterior", "conditional_pseudo_posterior_pointwise_95_quantiles") {
        route: "RandomizedEffect",
        assignment_unit: "unit",
        min_rows: 6,
        min_assignment_units_per_arm: 3,
        min_action_rows: 3,
        min_reported_intervals: 1,
        all_reported_intervals: true,
    }
    ("randomized_effect", "complete", "neyman_difference_in_means", "pointwise_95_normal_interval") {
        route: "RandomizedEffect",
        assignment_unit: "unit",
        estimators: &["randomized.neyman_itt"],
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 1,
    }
    ("randomized_effect", "factorial_2x2", "fixed_cell_neyman_contrasts", "three_pointwise_95_normal_intervals") {
        route: "RandomizedEffect",
        assignment_unit: "unit",
        estimators: &["randomized.neyman_itt"],
        min_factorial_cell: 30,
        min_reported_intervals: 3,
        all_reported_intervals: true,
    }
    ("randomized_effect", "factorial_2x2_bernoulli", "independent_factor_ht_young_bound_contrasts", "three_pointwise_95_normal_intervals") {
        route: "RandomizedEffect",
        assignment_unit: "unit",
        estimators: &["randomized.factorial_bernoulli_ht"],
        min_factorial_cell: 30,
        min_action_rows: 30,
        min_reported_intervals: 3,
        min_probability: 0.04,
        all_reported_intervals: true,
    }
    ("randomized_effect", "multi_arm", "independent_action_ht_scores", "all_action_pointwise_95_normal_intervals") {
        route: "RandomizedEffect",
        assignment_unit: "unit",
        estimators: &["randomized.ht_itt"],
        min_rows: 400,
        min_action_rows: 30,
        min_reported_intervals: 2,
        min_probability: 0.2,
        all_reported_intervals: true,
    }
    ("randomized_effect", "stratified", "blocked_neyman_difference_in_means", "pointwise_95_normal_interval") {
        route: "RandomizedEffect",
        assignment_unit: "unit",
        estimators: &["randomized.neyman_itt"],
        min_assignment_units_per_arm: 60,
        min_blocks: 4,
        min_block_arm: 15,
        min_reported_intervals: 1,
    }
    ("randomized_effect", "switchback", "compound_symmetric_gaussian_sequence_posterior", "pointwise_95_posterior_quantiles") {
        route: "RandomizedEffect",
        assignment_unit: "sequence",
        estimators: &["bayesian.switchback_effect"],
        min_rows: 276,
        min_blocks: 23,
        min_action_rows: 110,
        min_reported_intervals: 1,
        min_probability: 0.5,
        requires_balanced_sequences: true,
    }
    ("randomized_effect", "switchback", "independent_sequence_ht_score", "pointwise_95_student_interval") {
        route: "RandomizedEffect",
        assignment_unit: "sequence",
        estimators: &["randomized.switchback_ht_itt"],
        min_blocks: 30,
        min_action_rows: 30,
        min_reported_intervals: 1,
        min_probability: 0.2,
        requires_balanced_sequences: true,
    }
    ("sequential_contrast", "two_decision_always_versus_never", "crossfit_augmented_scores_bayesian_bootstrap", "pointwise_95_posterior_quantiles") {
        route: "SequentialContrast",
        assignment_unit: "unit",
        estimators: &["bayesian.sequential_crossfit_contrast"],
        min_rows: 200,
        min_reported_intervals: 1,
        min_interval_resamples: 2000,
        min_probability: 0.05,
    }
    ("sequential_contrast", "two_decision_always_versus_never", "crossfit_augmented_scores_wald", "pointwise_95_normal_interval") {
        route: "SequentialContrast",
        assignment_unit: "unit",
        estimators: &["sequential.crossfit_contrast.wald"],
        min_rows: 200,
        min_reported_intervals: 1,
        min_probability: 0.05,
    }
    ("survival", "binary_entry_and_censoring_strata_two_arm_individual_randomized", "arm_stratified_subject_bootstrap_stratified_censoring_refit", "simultaneous_95_standardized_survival_difference_band") {
        route: "Survival",
        assignment_unit: "unit",
        min_rows: 2000,
        min_assignment_units_per_arm: 1000,
        min_reported_intervals: 1,
        min_interval_resamples: 399,
        all_reported_intervals: true,
    }
    ("survival", "delayed_entry_two_arm_individual_randomized", "arm_stratified_subject_bootstrap_ipcw_product_limit", "cumulative_incidence_difference_at_horizon_pointwise_95_percentile_interval") {
        route: "Survival",
        assignment_unit: "unit",
        min_rows: 400,
        min_assignment_units_per_arm: 200,
        min_reported_intervals: 1,
        min_interval_resamples: 299,
        all_reported_intervals: true,
        requires_known_density: true,
    }
    ("survival", "delayed_entry_two_arm_individual_randomized", "arm_stratified_subject_bootstrap_ipcw_product_limit", "rmst_and_horizon_survival_pointwise_95_percentile_intervals") {
        route: "Survival",
        assignment_unit: "unit",
        min_rows: 400,
        min_assignment_units_per_arm: 200,
        min_reported_intervals: 2,
        all_reported_intervals: true,
        requires_known_density: true,
    }
    ("survival", "delayed_entry_two_arm_individual_randomized", "arm_stratified_subject_bootstrap_ipcw_supremum_band", "simultaneous_95_cumulative_incidence_difference_band") {
        route: "Survival",
        assignment_unit: "unit",
        min_rows: 400,
        min_assignment_units_per_arm: 200,
        min_reported_intervals: 1,
        min_interval_resamples: 399,
        all_reported_intervals: true,
        requires_known_density: true,
    }
    ("survival", "delayed_entry_two_arm_individual_randomized", "arm_stratified_subject_bootstrap_ipcw_supremum_band", "simultaneous_95_survival_difference_band") {
        route: "Survival",
        assignment_unit: "unit",
        min_rows: 400,
        min_assignment_units_per_arm: 200,
        min_reported_intervals: 1,
        min_interval_resamples: 399,
        all_reported_intervals: true,
        requires_known_density: true,
    }
    ("survival", "delayed_entry_two_arm_individual_randomized", "arm_stratified_subject_bootstrap_product_limit", "cumulative_incidence_difference_at_horizon_pointwise_95_percentile_interval") {
        route: "Survival",
        assignment_unit: "unit",
        estimators: &["randomized.survival_product_limit"],
        min_rows: 320,
        min_assignment_units_per_arm: 160,
        min_reported_intervals: 1,
        min_interval_resamples: 299,
        all_reported_intervals: true,
    }
    ("survival", "delayed_entry_two_arm_individual_randomized", "arm_stratified_subject_bootstrap_product_limit", "rmst_and_horizon_survival_pointwise_95_percentile_intervals") {
        route: "Survival",
        assignment_unit: "unit",
        estimators: &["randomized.survival_product_limit"],
        min_rows: 320,
        min_assignment_units_per_arm: 160,
        min_reported_intervals: 2,
        all_reported_intervals: true,
    }
    ("survival", "delayed_entry_two_arm_individual_randomized", "arm_stratified_subject_bootstrap_supremum_band", "simultaneous_95_cumulative_incidence_difference_band") {
        route: "Survival",
        assignment_unit: "unit",
        min_rows: 320,
        min_assignment_units_per_arm: 160,
        min_reported_intervals: 1,
        min_interval_resamples: 399,
        all_reported_intervals: true,
    }
    ("survival", "delayed_entry_two_arm_individual_randomized", "arm_stratified_subject_bootstrap_supremum_band", "simultaneous_95_survival_difference_band") {
        route: "Survival",
        assignment_unit: "unit",
        min_rows: 320,
        min_assignment_units_per_arm: 160,
        min_reported_intervals: 1,
        min_interval_resamples: 399,
        all_reported_intervals: true,
    }
    ("survival", "two_arm_individual_randomized", "arm_stratified_subject_bootstrap_ipcw_product_limit", "rmst_and_horizon_survival_pointwise_95_percentile_intervals") {
        route: "Survival",
        assignment_unit: "unit",
        min_rows: 320,
        min_assignment_units_per_arm: 160,
        min_reported_intervals: 2,
        all_reported_intervals: true,
        requires_known_density: true,
    }
    ("survival", "two_arm_individual_randomized", "arm_stratified_subject_bootstrap_product_limit", "rmst_and_horizon_survival_pointwise_95_percentile_intervals") {
        route: "Survival",
        assignment_unit: "unit",
        estimators: &["randomized.survival_product_limit"],
        min_rows: 240,
        min_assignment_units_per_arm: 120,
        min_reported_intervals: 2,
        all_reported_intervals: true,
    }
    ("survival", "two_arm_individual_randomized", "arm_stratified_subject_bootstrap_supremum_band", "simultaneous_95_cumulative_incidence_difference_band") {
        route: "Survival",
        assignment_unit: "unit",
        min_rows: 160,
        min_assignment_units_per_arm: 80,
        min_reported_intervals: 1,
    }
    ("survival", "two_arm_individual_randomized", "arm_stratified_subject_bootstrap_supremum_band", "simultaneous_95_survival_difference_band") {
        route: "Survival",
        assignment_unit: "unit",
        min_rows: 160,
        min_assignment_units_per_arm: 80,
        min_reported_intervals: 1,
    }
    ("survival", "two_arm_individual_randomized", "piecewise_exponential_gamma_posterior", "rmst_and_horizon_survival_pointwise_95_posterior_quantiles") {
        route: "Survival",
        assignment_unit: "unit",
        estimators: &["bayesian.piecewise_survival"],
        min_rows: 200,
        min_assignment_units_per_arm: 80,
        min_reported_intervals: 2,
        all_reported_intervals: true,
    }
    ("synthetic_control", "single_treated_unit", "simplex_dirichlet_donor_weight_posterior", "average_effect_pointwise_95_posterior_quantiles") {
        route: "SyntheticControl",
        assignment_unit: "sequence",
        estimators: &["bayesian.synthetic_control"],
        min_rows: 30,
        min_blocks: 10,
        min_reported_intervals: 1,
    }
    ("synthetic_control", "single_treated_unit", "simplex_dirichlet_posterior_predictive_path", "per_period_and_average_95_posterior_predictive_intervals") {
        route: "SyntheticControl",
        assignment_unit: "sequence",
        min_rows: 30,
        min_blocks: 10,
        min_reported_intervals: 2,
        all_reported_intervals: true,
    }
    ("synthetic_control", "single_treated_unit", "simplex_donor_weights_conformal_test_inversion", "per_period_and_constant_effect_95_conformal_sets") {
        route: "SyntheticControl",
        assignment_unit: "sequence",
        min_rows: 39,
        min_blocks: 10,
        min_reported_intervals: 2,
        all_reported_intervals: true,
    }
    ("synthetic_control", "staggered_multi_unit", "simplex_donor_weights_placebo_variance", "post_weighted_average_pointwise_95_normal_interval") {
        route: "SyntheticControl",
        assignment_unit: "sequence",
        estimators: &["synthetic_control"],
        min_rows: 20,
        min_assignment_units_per_arm: 3,
        min_blocks: 15,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
    }
    ("temporal_design", "categorical", "bayesian_bootstrap_over_clusters", "pointwise_95_posterior_quantiles") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["bayesian.temporal_design.excursion"],
        min_rows: 750,
        min_blocks: 125,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    ("temporal_design", "categorical", "cluster_robust_ratio_normal", "holm_family_wise_error_control") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["temporal_design.excursion"],
        min_rows: 750,
        min_blocks: 125,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    ("temporal_design", "categorical", "cluster_robust_ratio_normal", "pointwise_95_normal_interval") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["temporal_design.excursion"],
        min_rows: 750,
        min_blocks: 125,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    ("temporal_design", "categorical", "cluster_robust_ratio_normal", "simultaneous_95_sup_t_band") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["temporal_design.excursion"],
        min_rows: 750,
        min_blocks: 125,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    ("temporal_design", "continuous_dose", "bayesian_bootstrap_over_clusters", "pointwise_95_posterior_quantiles") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["bayesian.temporal_design.excursion"],
        min_rows: 1200,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_local_rows: 180,
    }
    ("temporal_design", "continuous_dose", "cluster_robust_ratio_normal", "pointwise_95_normal_interval") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["temporal_design.excursion"],
        min_rows: 1200,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_local_rows: 180,
    }
    ("temporal_design", "dose_grid", "bayesian_bootstrap_local_quadratic_projection", "pointwise_95_posterior_quantiles") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        min_rows: 1200,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_local_rows: 180,
    }
    ("temporal_design", "dose_grid", "cluster_robust_local_quadratic_bias_aware", "pointwise_95_normal_interval") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        min_rows: 1200,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_local_rows: 180,
    }
    ("temporal_design", "dose_grid", "cluster_robust_local_quadratic_bias_aware", "simultaneous_95_sup_t_band") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        min_rows: 1200,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_local_rows: 180,
    }
    ("temporal_design", "factorial", "bayesian_bootstrap_over_clusters", "pointwise_95_posterior_quantiles") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["bayesian.temporal_design.excursion"],
        min_rows: 750,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    ("temporal_design", "factorial", "cluster_robust_ratio_normal", "holm_family_wise_error_control") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["temporal_design.excursion"],
        min_rows: 750,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    ("temporal_design", "factorial", "cluster_robust_ratio_normal", "pointwise_95_normal_interval") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["temporal_design.excursion"],
        min_rows: 750,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    ("temporal_design", "factorial", "cluster_robust_ratio_normal", "simultaneous_95_sup_t_band") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["temporal_design.excursion"],
        min_rows: 750,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    ("temporal_design", "interference", "bayesian_bootstrap_over_clusters", "pointwise_95_posterior_quantiles") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["bayesian.temporal_design.excursion"],
        min_rows: 1200,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_probability: 0.25,
    }
    ("temporal_design", "interference", "cluster_robust_ratio_normal", "holm_family_wise_error_control") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["temporal_design.excursion"],
        min_rows: 1200,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_probability: 0.25,
    }
    ("temporal_design", "interference", "cluster_robust_ratio_normal", "pointwise_95_normal_interval") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["temporal_design.excursion"],
        min_rows: 1200,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_probability: 0.25,
    }
    ("temporal_design", "interference", "cluster_robust_ratio_normal", "simultaneous_95_sup_t_band") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["temporal_design.excursion"],
        min_rows: 1200,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_probability: 0.25,
    }
    ("temporal_design", "multi_arm", "bayesian_bootstrap_over_clusters", "pointwise_95_posterior_quantiles") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["bayesian.temporal_design.excursion"],
        min_rows: 750,
        min_blocks: 125,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    ("temporal_design", "multi_arm", "cluster_robust_ratio_normal", "holm_family_wise_error_control") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["temporal_design.excursion"],
        min_rows: 750,
        min_blocks: 125,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    ("temporal_design", "multi_arm", "cluster_robust_ratio_normal", "pointwise_95_normal_interval") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["temporal_design.excursion"],
        min_rows: 750,
        min_blocks: 125,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    ("temporal_design", "multi_arm", "cluster_robust_ratio_normal", "simultaneous_95_sup_t_band") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["temporal_design.excursion"],
        min_rows: 750,
        min_blocks: 125,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    ("temporal_design", "quantile", "bayesian_bootstrap_over_units_weighted_quantile", "pointwise_95_posterior_quantiles") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        min_rows: 600,
        min_blocks: 100,
        min_reported_intervals: 1,
        min_probability: 0.4,
    }
    ("temporal_design", "quantile", "whole_procedure_cluster_bootstrap_percentile", "pointwise_95_percentile_interval") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        min_rows: 600,
        min_blocks: 100,
        min_reported_intervals: 1,
        min_probability: 0.4,
    }
    ("temporal_design", "regime_survival", "joint_likelihood_parametric_g_formula_posterior", "pointwise_95_posterior_quantiles") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["bayesian.temporal_design.regime_survival"],
        min_blocks: 600,
        min_reported_intervals: 1,
    }
    ("temporal_design", "regime_survival", "whole_procedure_subject_bootstrap_refitting_hazard_and_confounder_transition_models", "pointwise_95_percentile_interval") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["temporal_design.regime_survival"],
        min_blocks: 600,
        min_reported_intervals: 1,
    }
    ("temporal_design", "smoothed_dose", "bayesian_bootstrap_over_clusters", "pointwise_95_posterior_quantiles") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["bayesian.temporal_design.excursion"],
        min_rows: 1200,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_local_rows: 180,
    }
    ("temporal_design", "smoothed_dose", "cluster_robust_ratio_normal", "pointwise_95_normal_interval") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["temporal_design.excursion"],
        min_rows: 1200,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_local_rows: 180,
    }
    ("temporal_design", "smoothed_dose", "cluster_robust_ratio_normal", "simultaneous_95_sup_t_band") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["temporal_design.excursion"],
        min_rows: 1200,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_local_rows: 180,
    }
    ("temporal_design", "two_arm", "bayesian_bootstrap_over_clusters", "pointwise_95_posterior_quantiles") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["bayesian.temporal_design.excursion"],
        min_rows: 1350,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_probability: 0.35,
    }
    ("temporal_design", "two_arm", "bayesian_bootstrap_with_beta_validation_draws", "pointwise_95_posterior_quantiles") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        min_rows: 600,
        min_blocks: 100,
        min_reported_intervals: 1,
        min_probability: 0.5,
    }
    ("temporal_design", "two_arm", "cluster_robust_ratio_normal", "pointwise_95_normal_interval") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        estimators: &["temporal_design.excursion"],
        min_rows: 1350,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_probability: 0.35,
    }
    ("temporal_design", "two_arm", "cluster_robust_ratio_normal_with_validation_delta", "pointwise_95_normal_interval") {
        route: "TemporalDesign",
        assignment_unit: "sequence",
        min_rows: 600,
        min_blocks: 100,
        min_reported_intervals: 1,
        min_probability: 0.5,
    }
}

#[cfg(test)]
mod tests {
    use super::GRAPHLESS_ROWS;

    #[test]
    fn rows_are_sorted_unique_and_complete() {
        let key = |row: &super::GraphlessSupportRow| {
            (row.family, row.design, row.method, row.inference_claim)
        };
        assert!(GRAPHLESS_ROWS.windows(2).all(|pair| key(&pair[0]) < key(&pair[1])));
        for row in GRAPHLESS_ROWS {
            assert!(!row.route.is_empty(), "{:?}", key(row));
            assert!(
                matches!(row.assignment_unit, "unit" | "cluster" | "sequence"),
                "{:?}",
                key(row)
            );
            assert!((0.0..=1.0).contains(&row.min_probability), "{:?}", key(row));
        }
    }
}
