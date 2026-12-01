//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "compiled_twins_graph_falsification.rs"]
mod compiled_twins_graph_falsification;
#[path = "compiled_twins_input_decisions.rs"]
mod compiled_twins_input_decisions;
#[path = "compiled_twins_interference.rs"]
mod compiled_twins_interference;
#[path = "compiled_twins_interference_designs.rs"]
mod compiled_twins_interference_designs;
#[path = "compiled_twins_interval_families_engineering.rs"]
mod compiled_twins_interval_families_engineering;
#[path = "compiled_twins_iv_bounds.rs"]
mod compiled_twins_iv_bounds;
#[path = "compiled_twins_joint_panel.rs"]
mod compiled_twins_joint_panel;
#[path = "compiled_twins_learner_factories.rs"]
mod compiled_twins_learner_factories;
#[path = "compiled_twins_local_cyclic.rs"]
mod compiled_twins_local_cyclic;
#[path = "compiled_twins_longitudinal_regime.rs"]
mod compiled_twins_longitudinal_regime;
#[path = "compiled_twins_lowered_publishers.rs"]
mod compiled_twins_lowered_publishers;
#[path = "compiled_twins_measurement_recovery.rs"]
mod compiled_twins_measurement_recovery;
#[path = "compiled_twins_mediation_summary.rs"]
mod compiled_twins_mediation_summary;
#[path = "compiled_twins_net_ipw_constraints.rs"]
mod compiled_twins_net_ipw_constraints;
#[path = "compiled_twins_policy_transport.rs"]
mod compiled_twins_policy_transport;
#[path = "compiled_twins_policy_value.rs"]
mod compiled_twins_policy_value;
#[path = "compiled_twins_prior_composition.rs"]
mod compiled_twins_prior_composition;
#[path = "compiled_twins_prior_selection.rs"]
mod compiled_twins_prior_selection;
#[path = "compiled_twins_randomized_engineering.rs"]
mod compiled_twins_randomized_engineering;
#[path = "compiled_twins_randomized_policy.rs"]
mod compiled_twins_randomized_policy;
#[path = "compiled_twins_selective_and_observed_engineering.rs"]
mod compiled_twins_selective_and_observed_engineering;
#[path = "compiled_twins_sensitivity.rs"]
mod compiled_twins_sensitivity;
#[path = "compiled_twins_sensitivity_ranges_engineering.rs"]
mod compiled_twins_sensitivity_ranges_engineering;
#[path = "compiled_twins_sequential_evaluation.rs"]
mod compiled_twins_sequential_evaluation;
#[path = "compiled_twins_split_effect.rs"]
mod compiled_twins_split_effect;
#[path = "compiled_twins_staggered_did.rs"]
mod compiled_twins_staggered_did;
#[path = "compiled_twins_static.rs"]
mod compiled_twins_static;
#[path = "compiled_twins_static_bootstrap.rs"]
mod compiled_twins_static_bootstrap;
#[path = "compiled_twins_supplied_sensitivity_engineering.rs"]
mod compiled_twins_supplied_sensitivity_engineering;
#[path = "compiled_twins_survival_ipcw.rs"]
mod compiled_twins_survival_ipcw;
#[path = "compiled_twins_temporal_prediction.rs"]
mod compiled_twins_temporal_prediction;
#[path = "compiled_twins_tradeoff_decisions.rs"]
mod compiled_twins_tradeoff_decisions;
#[path = "compiled_twins_transport_assumption_range.rs"]
mod compiled_twins_transport_assumption_range;
#[path = "compiled_twins_transport_families_engineering.rs"]
mod compiled_twins_transport_families_engineering;
#[path = "compiled_twins_transport_supplied_engineering.rs"]
mod compiled_twins_transport_supplied_engineering;
#[path = "compiled_twins_transported_path_specific.rs"]
mod compiled_twins_transported_path_specific;
#[path = "compiled_twins_trial_joint_learners_engineering.rs"]
mod compiled_twins_trial_joint_learners_engineering;
#[path = "compiled_twins_trial_transport.rs"]
mod compiled_twins_trial_transport;
#[path = "compiled_twins_z_mechanism_sensitivity_engineering.rs"]
mod compiled_twins_z_mechanism_sensitivity_engineering;
#[path = "compiled_twins_z_transport.rs"]
mod compiled_twins_z_transport;
#[path = "compiled_units.rs"]
mod compiled_units;
#[path = "compiler_consistency.rs"]
mod compiler_consistency;
#[path = "complier_effect_graphless_facade_truth.rs"]
mod complier_effect_graphless_facade_truth;
#[path = "complier_effect_route.rs"]
mod complier_effect_route;
#[path = "composed_spread_consumers_facade.rs"]
mod composed_spread_consumers_facade;
#[path = "composed_uncertainty_facade_engineering.rs"]
mod composed_uncertainty_facade_engineering;
#[path = "composition_cohort_decision_engineering.rs"]
mod composition_cohort_decision_engineering;
#[path = "composition_cross_surface_slices.rs"]
mod composition_cross_surface_slices;
#[path = "composition_facade_engineering.rs"]
mod composition_facade_engineering;
#[path = "composition_ledger_decision_engineering.rs"]
mod composition_ledger_decision_engineering;
#[path = "composition_release_fixture_engineering.rs"]
mod composition_release_fixture_engineering;
#[path = "composition_verification_facade_engineering.rs"]
mod composition_verification_facade_engineering;
#[path = "conditional_effect_admg_validation_truth_engineering.rs"]
mod conditional_effect_admg_validation_truth_engineering;
#[path = "conditional_ipcw.rs"]
mod conditional_ipcw;
#[path = "context_effects.rs"]
mod context_effects;
#[path = "continuous_dose_policy_graphless_facade_truth.rs"]
mod continuous_dose_policy_graphless_facade_truth;
#[path = "continuous_dose_policy_route.rs"]
mod continuous_dose_policy_route;
