//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "preference_decision_compiled_joint_law_engineering.rs"]
mod preference_decision_compiled_joint_law_engineering;
#[path = "preference_decision_compiled_outcomes.rs"]
mod preference_decision_compiled_outcomes;
#[path = "preference_decision_compiled_plan_facts.rs"]
mod preference_decision_compiled_plan_facts;
#[path = "preference_decision_compiled_program_identity.rs"]
mod preference_decision_compiled_program_identity;
#[path = "preference_decision_compiled_structures.rs"]
mod preference_decision_compiled_structures;
#[path = "preference_decision_compiled_unit_keys_engineering.rs"]
mod preference_decision_compiled_unit_keys_engineering;
#[path = "preference_decision_facade_truth_engineering.rs"]
mod preference_decision_facade_truth_engineering;
#[path = "preflight_reproducers.rs"]
mod preflight_reproducers;
#[path = "prepared_adjusted_retarget_engineering.rs"]
mod prepared_adjusted_retarget_engineering;
#[path = "prepared_analysis_engineering.rs"]
mod prepared_analysis_engineering;
#[path = "prepared_rebind_custom_validators.rs"]
mod prepared_rebind_custom_validators;
#[path = "prepared_refresh_fits.rs"]
mod prepared_refresh_fits;
#[path = "prepared_refresh_row_rebind.rs"]
mod prepared_refresh_row_rebind;
#[path = "prepared_retained_refresh.rs"]
mod prepared_retained_refresh;
#[path = "production_replicates.rs"]
mod production_replicates;
#[path = "projection_wide.rs"]
mod projection_wide;
#[path = "propagation_chain_known_truth_engineering.rs"]
mod propagation_chain_known_truth_engineering;
#[path = "proposal_arrival.rs"]
mod proposal_arrival;
#[path = "provider_callbacks_engineering.rs"]
mod provider_callbacks_engineering;
#[path = "provider_composition_interval_engineering.rs"]
mod provider_composition_interval_engineering;
#[path = "provider_law_composition.rs"]
mod provider_law_composition;
#[path = "quasi_rollout_routes_engineering.rs"]
mod quasi_rollout_routes_engineering;
#[path = "randomized_design_boundaries.rs"]
mod randomized_design_boundaries;
#[path = "randomized_design_missing_policies.rs"]
mod randomized_design_missing_policies;
#[path = "randomized_interval_measurement_engineering.rs"]
mod randomized_interval_measurement_engineering;
#[path = "randomized_precision_intervals.rs"]
mod randomized_precision_intervals;
#[path = "randomized_quantile_artifact.rs"]
mod randomized_quantile_artifact;
#[path = "randomized_quantile_known_truth.rs"]
mod randomized_quantile_known_truth;
#[path = "randomized_trial_route.rs"]
mod randomized_trial_route;
#[path = "rank_drop_estimate_engineering.rs"]
mod rank_drop_estimate_engineering;
#[path = "recalc_adjusted_engineering.rs"]
mod recalc_adjusted_engineering;
#[path = "recalc_attempt.rs"]
mod recalc_attempt;
#[path = "recalc_attempt_exact_effect.rs"]
mod recalc_attempt_exact_effect;
#[path = "recalc_bayesian_engineering.rs"]
mod recalc_bayesian_engineering;
#[path = "recalc_bayesian_standing.rs"]
mod recalc_bayesian_standing;
#[path = "recalc_cell.rs"]
mod recalc_cell;
#[path = "recalc_composite.rs"]
mod recalc_composite;
#[path = "recalc_external.rs"]
mod recalc_external;
#[path = "recalc_joint_bayesian_standing.rs"]
mod recalc_joint_bayesian_standing;
#[path = "recalc_receipt.rs"]
mod recalc_receipt;
#[path = "refit_point_only_engineering.rs"]
mod refit_point_only_engineering;
#[path = "refusal_fields_existing_sites.rs"]
mod refusal_fields_existing_sites;
#[path = "refusal_remedy.rs"]
mod refusal_remedy;
#[path = "refute_second_click.rs"]
mod refute_second_click;
#[path = "refute_validator_not_applicable.rs"]
mod refute_validator_not_applicable;
#[path = "refuter_error_rates_measurement_engineering.rs"]
mod refuter_error_rates_measurement_engineering;
#[path = "release_not_supported.rs"]
mod release_not_supported;
#[path = "released_surface.rs"]
mod released_surface;
#[path = "repeated_measures_posterior_facade.rs"]
mod repeated_measures_posterior_facade;
#[path = "report.rs"]
mod report;
#[path = "resampling_accuracy.rs"]
mod resampling_accuracy;
#[path = "response_cells_known_truth.rs"]
mod response_cells_known_truth;
#[path = "response_curve_posterior_validation_truth_engineering.rs"]
mod response_curve_posterior_validation_truth_engineering;
#[path = "response_curve_validation_known_truth_engineering.rs"]
mod response_curve_validation_known_truth_engineering;
#[path = "response_curve_validation_routes_known_truth_engineering.rs"]
mod response_curve_validation_routes_known_truth_engineering;
#[path = "response_facade_engineering.rs"]
mod response_facade_engineering;
