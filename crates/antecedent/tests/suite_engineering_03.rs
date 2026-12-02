//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "checked_graph_posterior_effect_route_evidence.rs"]
mod checked_graph_posterior_effect_route_evidence;
#[path = "checked_graph_posterior_response_route_evidence.rs"]
mod checked_graph_posterior_response_route_evidence;
#[path = "checked_interference_lifecycle.rs"]
mod checked_interference_lifecycle;
#[path = "checked_propensity_route_evidence.rs"]
mod checked_propensity_route_evidence;
#[path = "checked_static_class_response_route_evidence.rs"]
mod checked_static_class_response_route_evidence;
#[path = "checked_static_dag_response_route_evidence.rs"]
mod checked_static_dag_response_route_evidence;
#[path = "checked_static_estimators_route_evidence.rs"]
mod checked_static_estimators_route_evidence;
#[path = "checked_static_mediation_route_evidence.rs"]
mod checked_static_mediation_route_evidence;
#[path = "checked_temporal_class_effect_route_evidence_engineering.rs"]
mod checked_temporal_class_effect_route_evidence_engineering;
#[path = "checked_temporal_class_mediation_route_evidence_engineering.rs"]
mod checked_temporal_class_mediation_route_evidence_engineering;
#[path = "checked_temporal_class_response_route_evidence.rs"]
mod checked_temporal_class_response_route_evidence;
#[path = "checked_temporal_dag_effect_route_evidence.rs"]
mod checked_temporal_dag_effect_route_evidence;
#[path = "checked_temporal_dag_response_route_evidence.rs"]
mod checked_temporal_dag_response_route_evidence;
#[path = "checked_temporal_mediation_route_evidence_engineering.rs"]
mod checked_temporal_mediation_route_evidence_engineering;
#[path = "checked_transport_trial_route_evidence.rs"]
mod checked_transport_trial_route_evidence;
#[path = "checked_unknown_tiered_average_lifecycle.rs"]
mod checked_unknown_tiered_average_lifecycle;
#[path = "claims_03_dbn_posterior_truth.rs"]
mod claims_03_dbn_posterior_truth;
#[path = "class_and_design_validation_suites.rs"]
mod class_and_design_validation_suites;
#[path = "class_attribution_known_truth_engineering.rs"]
mod class_attribution_known_truth_engineering;
#[path = "class_attribution_route.rs"]
mod class_attribution_route;
#[path = "class_aware_conditional_numeric_pins_engineering.rs"]
mod class_aware_conditional_numeric_pins_engineering;
#[path = "class_aware_response_numeric_pins.rs"]
mod class_aware_response_numeric_pins;
#[path = "class_derivative_known_truth_engineering.rs"]
mod class_derivative_known_truth_engineering;
#[path = "class_derivative_response.rs"]
mod class_derivative_response;
#[path = "class_graph_posterior_derivative_known_truth_engineering.rs"]
mod class_graph_posterior_derivative_known_truth_engineering;
#[path = "class_posterior_ate_engineering.rs"]
mod class_posterior_ate_engineering;
#[path = "class_prior_contract.rs"]
mod class_prior_contract;
#[path = "class_route_artifacts.rs"]
mod class_route_artifacts;
#[path = "cluster_dml_measurement_engineering.rs"]
mod cluster_dml_measurement_engineering;
#[path = "cluster_dml_retarget_engineering.rs"]
mod cluster_dml_retarget_engineering;
#[path = "cohort_decision.rs"]
mod cohort_decision;
#[path = "compile_from_decision.rs"]
mod compile_from_decision;
#[path = "compiled_robust_decisions_engineering.rs"]
mod compiled_robust_decisions_engineering;
#[path = "compiled_twins_cell_saturated.rs"]
mod compiled_twins_cell_saturated;
#[path = "compiled_twins_claim_decisions.rs"]
mod compiled_twins_claim_decisions;
#[path = "compiled_twins_class_envelopes.rs"]
mod compiled_twins_class_envelopes;
#[path = "compiled_twins_class_identifiers.rs"]
mod compiled_twins_class_identifiers;
#[path = "compiled_twins_conditional_temporal.rs"]
mod compiled_twins_conditional_temporal;
#[path = "compiled_twins_counterfactual_seal.rs"]
mod compiled_twins_counterfactual_seal;
#[path = "compiled_twins_cyclic_posterior.rs"]
mod compiled_twins_cyclic_posterior;
#[path = "compiled_twins_decision_reliability_doors.rs"]
mod compiled_twins_decision_reliability_doors;
#[path = "compiled_twins_decisions.rs"]
mod compiled_twins_decisions;
#[path = "compiled_twins_descriptive.rs"]
mod compiled_twins_descriptive;
#[path = "compiled_twins_design_planning_engineering.rs"]
mod compiled_twins_design_planning_engineering;
#[path = "compiled_twins_discovery.rs"]
mod compiled_twins_discovery;
#[path = "compiled_twins_discovery_engines_engineering.rs"]
mod compiled_twins_discovery_engines_engineering;
#[path = "compiled_twins_discovery_validation.rs"]
mod compiled_twins_discovery_validation;
#[path = "compiled_twins_discovery_validation_engineering.rs"]
mod compiled_twins_discovery_validation_engineering;
#[path = "compiled_twins_discretized_bridge.rs"]
mod compiled_twins_discretized_bridge;
#[path = "compiled_twins_dose_feedback_engineering.rs"]
mod compiled_twins_dose_feedback_engineering;
#[path = "compiled_twins_factorial_ipw.rs"]
mod compiled_twins_factorial_ipw;
#[path = "compiled_twins_fitted_mechanism_transport.rs"]
mod compiled_twins_fitted_mechanism_transport;
#[path = "compiled_twins_fitted_model_queries.rs"]
mod compiled_twins_fitted_model_queries;
#[path = "compiled_twins_gcm_attribution_engineering.rs"]
mod compiled_twins_gcm_attribution_engineering;
#[path = "compiled_twins_gcm_engineering.rs"]
mod compiled_twins_gcm_engineering;
#[path = "compiled_twins_gcm_model_operations.rs"]
mod compiled_twins_gcm_model_operations;
#[path = "compiled_twins_graph_falsification.rs"]
mod compiled_twins_graph_falsification;
#[path = "compiled_twins_input_decisions.rs"]
mod compiled_twins_input_decisions;
