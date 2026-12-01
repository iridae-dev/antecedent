//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "named_composed_prior_engineering.rs"]
mod named_composed_prior_engineering;
#[path = "nan_cell_ingest.rs"]
mod nan_cell_ingest;
#[path = "native_claim_support_and_horizon_draws.rs"]
mod native_claim_support_and_horizon_draws;
#[path = "native_claims_engineering.rs"]
mod native_claims_engineering;
#[path = "native_coordinate_parity.rs"]
mod native_coordinate_parity;
#[path = "native_response_claims_exact_engineering.rs"]
mod native_response_claims_exact_engineering;
#[path = "nested_counterfactual_route_evidence_engineering.rs"]
mod nested_counterfactual_route_evidence_engineering;
#[path = "numeric_pins_engineering.rs"]
mod numeric_pins_engineering;
#[path = "observation_query_facade_engineering.rs"]
mod observation_query_facade_engineering;
#[path = "observation_recovery_lifecycle.rs"]
mod observation_recovery_lifecycle;
#[path = "observation_structural_support_engineering.rs"]
mod observation_structural_support_engineering;
#[path = "observational_interference_route.rs"]
mod observational_interference_route;
#[path = "observational_survival_policy_routes_engineering.rs"]
mod observational_survival_policy_routes_engineering;
#[path = "one_shot_checked_aipw.rs"]
mod one_shot_checked_aipw;
#[path = "ordinary_contract_compiled.rs"]
mod ordinary_contract_compiled;
#[path = "pag.rs"]
mod pag;
#[path = "pag_admg_numeric_pins_engineering.rs"]
mod pag_admg_numeric_pins_engineering;
#[path = "pag_direct_identification_engineering.rs"]
mod pag_direct_identification_engineering;
#[path = "pag_identified_envelope_numeric_pins_engineering.rs"]
mod pag_identified_envelope_numeric_pins_engineering;
#[path = "graphless_route_selection_engineering.rs"]
mod graphless_route_selection_engineering;
#[path = "panel_did_route.rs"]
mod panel_did_route;
#[path = "panel_link_contrast_route.rs"]
mod panel_link_contrast_route;
#[path = "path_specific_admg_route_engineering.rs"]
mod path_specific_admg_route_engineering;
#[path = "path_specific_edge_gformula_pins.rs"]
mod path_specific_edge_gformula_pins;
#[path = "path_specific_mixed_graph_route_evidence_engineering.rs"]
mod path_specific_mixed_graph_route_evidence_engineering;
#[path = "path_specific_pag_route.rs"]
mod path_specific_pag_route;
#[path = "patient_surrogate_engineering.rs"]
mod patient_surrogate_engineering;
#[path = "per_population_discovery_facade.rs"]
mod per_population_discovery_facade;
#[path = "period_refresh_contract.rs"]
mod period_refresh_contract;
#[path = "period_refresh_lifecycle.rs"]
mod period_refresh_lifecycle;
#[path = "period_refresh_reference_engineering.rs"]
mod period_refresh_reference_engineering;
#[path = "plan_view.rs"]
mod plan_view;
#[path = "plan_view_stages.rs"]
mod plan_view_stages;
#[path = "point_only_routes.rs"]
mod point_only_routes;
#[cfg(feature = "calibration-internal")]
#[path = "policy_python_parity_engineering.rs"]
mod policy_python_parity_engineering;
#[cfg(feature = "calibration-internal")]
#[path = "policy_value_error_calibration.rs"]
mod policy_value_error_calibration;
#[path = "policy_value_graphless_facade_truth.rs"]
mod policy_value_graphless_facade_truth;
#[path = "policy_value_route.rs"]
mod policy_value_route;
#[path = "pooled_structure_and_prior_selection_engineering.rs"]
mod pooled_structure_and_prior_selection_engineering;
#[path = "population_support.rs"]
mod population_support;
#[path = "portable_predictor_resume.rs"]
mod portable_predictor_resume;
#[path = "posterior_boundaries_facade_engineering.rs"]
mod posterior_boundaries_facade_engineering;
#[path = "posterior_mean_decision.rs"]
mod posterior_mean_decision;
#[path = "practitioner_facade.rs"]
mod practitioner_facade;
#[path = "practitioner_scale_calibration_engineering.rs"]
mod practitioner_scale_calibration_engineering;
#[path = "predictive_assessment_facade_engineering.rs"]
mod predictive_assessment_facade_engineering;
#[path = "predictive_assessment_facade_truth_engineering.rs"]
mod predictive_assessment_facade_truth_engineering;
#[path = "predictive_score_interval_facade_engineering.rs"]
mod predictive_score_interval_facade_engineering;
#[path = "preference_decision_class_weighting_engineering.rs"]
mod preference_decision_class_weighting_engineering;
#[path = "preference_decision_compiled.rs"]
mod preference_decision_compiled;
#[path = "preference_decision_compiled_atoms.rs"]
mod preference_decision_compiled_atoms;
#[path = "preference_decision_compiled_chain_binding_engineering.rs"]
mod preference_decision_compiled_chain_binding_engineering;
#[path = "preference_decision_compiled_class_marks.rs"]
mod preference_decision_compiled_class_marks;
#[path = "preference_decision_compiled_design_engineering.rs"]
mod preference_decision_compiled_design_engineering;
#[path = "preference_decision_compiled_evidence_basis.rs"]
mod preference_decision_compiled_evidence_basis;
#[path = "preference_decision_compiled_joint_law_engineering.rs"]
mod preference_decision_compiled_joint_law_engineering;
#[path = "preference_decision_compiled_outcomes.rs"]
mod preference_decision_compiled_outcomes;
