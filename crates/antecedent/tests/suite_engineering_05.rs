//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "continuous_measurement_facade_engineering.rs"]
mod continuous_measurement_facade_engineering;
#[path = "continuous_program_search_reliability.rs"]
mod continuous_program_search_reliability;
#[path = "continuous_treatment_routing.rs"]
mod continuous_treatment_routing;
#[path = "cost_expansion_cells_engineering.rs"]
mod cost_expansion_cells_engineering;
#[path = "count_conjugate_calibration_engineering.rs"]
mod count_conjugate_calibration_engineering;
#[path = "count_fitted_observation_facade_engineering.rs"]
mod count_fitted_observation_facade_engineering;
#[path = "counterfactual_class_route.rs"]
mod counterfactual_class_route;
#[path = "counterfactual_contrasts.rs"]
mod counterfactual_contrasts;
#[path = "counterfactual_id_lifecycle_engineering.rs"]
mod counterfactual_id_lifecycle_engineering;
#[path = "counterfactual_noise_posterior.rs"]
mod counterfactual_noise_posterior;
#[path = "cpdag_ate_numeric_pins_engineering.rs"]
mod cpdag_ate_numeric_pins_engineering;
#[path = "cross_surface_cyclic_feedback.rs"]
mod cross_surface_cyclic_feedback;
#[path = "cross_surface_horizon.rs"]
mod cross_surface_horizon;
#[path = "cross_surface_prepared_journey.rs"]
mod cross_surface_prepared_journey;
#[path = "cross_surface_previous_release.rs"]
mod cross_surface_previous_release;
#[path = "cross_surface_refresh_withdrawal.rs"]
mod cross_surface_refresh_withdrawal;
#[path = "cross_surface_retention_refresh.rs"]
mod cross_surface_retention_refresh;
#[path = "cross_world_class_truth_engineering.rs"]
mod cross_world_class_truth_engineering;
#[path = "cross_world_dag_validation_truth_engineering.rs"]
mod cross_world_dag_validation_truth_engineering;
#[cfg(feature = "calibration-internal")]
#[path = "cross_world_edge_contrast_engineering.rs"]
mod cross_world_edge_contrast_engineering;
#[path = "cross_world_execution_facade.rs"]
mod cross_world_execution_facade;
#[path = "cross_world_execution_facade_truth_engineering.rs"]
mod cross_world_execution_facade_truth_engineering;
#[path = "cross_world_posterior_truth_engineering.rs"]
mod cross_world_posterior_truth_engineering;
#[path = "cross_world_temporal_truth_engineering.rs"]
mod cross_world_temporal_truth_engineering;
#[path = "cyclic_dag_regression.rs"]
mod cyclic_dag_regression;
#[path = "cyclic_family_fixtures.rs"]
mod cyclic_family_fixtures;
#[path = "cyclic_independent_consumer.rs"]
mod cyclic_independent_consumer;
#[path = "dag_path_specific_functional_effect_route_evidence.rs"]
mod dag_path_specific_functional_effect_route_evidence;
#[path = "data_diagnostics_engineering.rs"]
mod data_diagnostics_engineering;
#[path = "data_modalities_engineering.rs"]
mod data_modalities_engineering;
#[path = "dbn_mediation_horizon_mass.rs"]
mod dbn_mediation_horizon_mass;
#[path = "dbn_posterior_atom_identity_engineering.rs"]
mod dbn_posterior_atom_identity_engineering;
#[path = "dbn_sustained_validation.rs"]
mod dbn_sustained_validation;
#[path = "decision_claims.rs"]
mod decision_claims;
#[path = "decision_evidence_workflow_engineering.rs"]
mod decision_evidence_workflow_engineering;
#[path = "decision_exit_gate.rs"]
mod decision_exit_gate;
#[path = "decision_facade_truth_engineering.rs"]
mod decision_facade_truth_engineering;
#[path = "decision_reliability_derived_facade_engineering.rs"]
mod decision_reliability_derived_facade_engineering;
#[path = "decision_reliability_facade.rs"]
mod decision_reliability_facade;
#[path = "dense_prior_hydration.rs"]
mod dense_prior_hydration;
#[path = "dependence_aware_estimators.rs"]
mod dependence_aware_estimators;
#[path = "derivative_calibration_engineering.rs"]
mod derivative_calibration_engineering;
#[path = "derivative_refuter_known_truth_engineering.rs"]
mod derivative_refuter_known_truth_engineering;
#[path = "derivative_validation_on_classes.rs"]
mod derivative_validation_on_classes;
#[path = "derived_treatment_engineering.rs"]
mod derived_treatment_engineering;
#[path = "descriptive_fallback_engineering.rs"]
mod descriptive_fallback_engineering;
#[path = "design_ar_precision_calibration_engineering.rs"]
mod design_ar_precision_calibration_engineering;
#[path = "design_facade_truth_engineering.rs"]
mod design_facade_truth_engineering;
#[path = "design_state.rs"]
mod design_state;
#[path = "difference_in_differences_graphless_facade_truth.rs"]
mod difference_in_differences_graphless_facade_truth;
#[path = "dirichlet_update_exact_engineering.rs"]
mod dirichlet_update_exact_engineering;
#[path = "discovered_transport_calibration_engineering.rs"]
mod discovered_transport_calibration_engineering;
#[path = "discovered_transport_facade_engineering.rs"]
mod discovered_transport_facade_engineering;
#[path = "discovery_admission.rs"]
mod discovery_admission;
#[path = "discretized_composition_facade.rs"]
mod discretized_composition_facade;
#[path = "distribution_route_evidence.rs"]
mod distribution_route_evidence;
#[path = "distribution_validation_route_evidence_engineering.rs"]
mod distribution_validation_route_evidence_engineering;
