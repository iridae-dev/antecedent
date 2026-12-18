//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "estimate_response_kennedy_dr_declarations.rs"]
mod estimate_response_kennedy_dr_declarations;
#[path = "estimate_uncertainty_reference.rs"]
mod estimate_uncertainty_reference;
#[cfg(feature = "development")]
#[path = "estimator_support_enumeration.rs"]
mod estimator_support_enumeration;
#[path = "estimator_validity_snapshot.rs"]
mod estimator_validity_snapshot;
#[cfg(feature = "development")]
#[path = "events_engineering.rs"]
mod events_engineering;
#[path = "evidence_ledger_facade_engineering.rs"]
mod evidence_ledger_facade_engineering;
#[path = "evidence_plan_study.rs"]
mod evidence_plan_study;
#[path = "evidence_synthesis_measurement_engineering.rs"]
mod evidence_synthesis_measurement_engineering;
#[path = "examples_run_engineering.rs"]
mod examples_run_engineering;
#[path = "experiment_planning_engineering.rs"]
mod experiment_planning_engineering;
#[path = "external_prior_composition_known_truth_engineering.rs"]
mod external_prior_composition_known_truth_engineering;
#[path = "facade_gaps.rs"]
mod facade_gaps;
#[path = "facade_route_replay.rs"]
mod facade_route_replay;
#[path = "factorial_ipw_known_truth_engineering.rs"]
mod factorial_ipw_known_truth_engineering;
#[path = "family_contract_conformance.rs"]
mod family_contract_conformance;
#[path = "fitted_model_support_routes.rs"]
mod fitted_model_support_routes;
#[path = "flagship_decision_fixture.rs"]
mod flagship_decision_fixture;
#[path = "flagship_shared_parameter_engineering.rs"]
mod flagship_shared_parameter_engineering;
#[path = "frontdoor_iv_route_evidence.rs"]
mod frontdoor_iv_route_evidence;
#[path = "frontdoor_known_truth.rs"]
mod frontdoor_known_truth;
#[path = "functional_effect_average_dag_known_truth.rs"]
mod functional_effect_average_dag_known_truth;
#[path = "functional_graph_posterior_mixture_truth_engineering.rs"]
mod functional_graph_posterior_mixture_truth_engineering;
#[path = "functional_validation.rs"]
mod functional_validation;
#[cfg(feature = "measurement-internal")]
#[path = "gcm.rs"]
mod gcm;
#[path = "gcm_bayesian_refit_reference.rs"]
mod gcm_bayesian_refit_reference;
#[path = "generated_composition_engineering.rs"]
mod generated_composition_engineering;
#[path = "generic_aipw_precision_engineering.rs"]
mod generic_aipw_precision_engineering;
#[path = "graph_imputation_known_truth_engineering.rs"]
mod graph_imputation_known_truth_engineering;
#[path = "graph_interchange.rs"]
mod graph_interchange;
#[path = "graph_posterior_attribution_routes.rs"]
mod graph_posterior_attribution_routes;
#[path = "graph_posterior_cross_world_routes.rs"]
mod graph_posterior_cross_world_routes;
#[path = "graph_posterior_derivative_known_truth_engineering.rs"]
mod graph_posterior_derivative_known_truth_engineering;
#[path = "graph_posterior_exposure_routes.rs"]
mod graph_posterior_exposure_routes;
#[path = "graph_posterior_functional_routes.rs"]
mod graph_posterior_functional_routes;
#[path = "graph_posterior_repeated_atoms.rs"]
mod graph_posterior_repeated_atoms;
#[path = "graph_posterior_temporal_pag_mediation.rs"]
mod graph_posterior_temporal_pag_mediation;
#[path = "graph_posterior_weighted_target_engineering.rs"]
mod graph_posterior_weighted_target_engineering;
#[path = "graph_posterior_weighted_target_measurement_engineering.rs"]
mod graph_posterior_weighted_target_measurement_engineering;
#[path = "graph_typed_inputs.rs"]
mod graph_typed_inputs;
#[path = "graphless_route_selection_engineering.rs"]
mod graphless_route_selection_engineering;
#[cfg(feature = "development")]
#[path = "hawkes_marks_engineering.rs"]
mod hawkes_marks_engineering;
#[path = "horizon_composition_engineering.rs"]
mod horizon_composition_engineering;
#[path = "horizon_one_equivalence.rs"]
mod horizon_one_equivalence;
#[path = "horizon_one_static.rs"]
mod horizon_one_static;
#[path = "host_contract.rs"]
mod host_contract;
#[path = "identity_contract.rs"]
mod identity_contract;
#[path = "integrated_schedule_decision_engineering.rs"]
mod integrated_schedule_decision_engineering;
#[path = "interface_contract_facade.rs"]
mod interface_contract_facade;
#[path = "interference_estimators_known_truth_engineering.rs"]
mod interference_estimators_known_truth_engineering;
#[path = "interference_interval_route.rs"]
mod interference_interval_route;
#[path = "intervention_response_class_validation_truth_engineering.rs"]
mod intervention_response_class_validation_truth_engineering;
#[path = "interventional_distribution_class_route_evidence_engineering.rs"]
mod interventional_distribution_class_route_evidence_engineering;
#[path = "inverse_composition_refusals_facade.rs"]
mod inverse_composition_refusals_facade;
#[path = "inverse_forward_sources_facade_engineering.rs"]
mod inverse_forward_sources_facade_engineering;
#[path = "joint_class_response.rs"]
mod joint_class_response;
#[path = "joint_law_propagation_facade_engineering.rs"]
mod joint_law_propagation_facade_engineering;
