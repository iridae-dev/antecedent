//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "response_curve_validation_known_truth_engineering.rs"]
mod response_curve_validation_known_truth_engineering;
#[path = "response_curve_validation_routes_known_truth_engineering.rs"]
mod response_curve_validation_routes_known_truth_engineering;
#[path = "response_facade_engineering.rs"]
mod response_facade_engineering;
#[path = "retained_score_precision_engineering.rs"]
mod retained_score_precision_engineering;
#[path = "rollout_artifact_engineering.rs"]
mod rollout_artifact_engineering;
#[path = "rollout_design_support_rows.rs"]
mod rollout_design_support_rows;
#[path = "route_diagnostics.rs"]
mod route_diagnostics;
#[path = "route_evidence_joint_law_propagation.rs"]
mod route_evidence_joint_law_propagation;
#[path = "route_evidence_observation_query.rs"]
mod route_evidence_observation_query;
#[path = "rpcmci_regime_learning_engineering.rs"]
mod rpcmci_regime_learning_engineering;
#[path = "sample_split_analysis_facade_engineering.rs"]
mod sample_split_analysis_facade_engineering;
#[path = "sample_split_analysis_reference.rs"]
mod sample_split_analysis_reference;
#[path = "sample_split_effect_facade_engineering.rs"]
mod sample_split_effect_facade_engineering;
#[path = "sample_split_parent_set_effect_calibration_engineering.rs"]
mod sample_split_parent_set_effect_calibration_engineering;
#[path = "sample_split_parent_set_effect_facade_engineering.rs"]
mod sample_split_parent_set_effect_facade_engineering;
#[path = "sample_split_weighted_acceptance.rs"]
mod sample_split_weighted_acceptance;
#[path = "sample_split_weighted_effect_calibration_engineering.rs"]
mod sample_split_weighted_effect_calibration_engineering;
#[path = "sampling_assumption_union_cancellation.rs"]
mod sampling_assumption_union_cancellation;
#[path = "sampling_design_declaration.rs"]
mod sampling_design_declaration;
#[path = "sampling_weight_routes.rs"]
mod sampling_weight_routes;
#[path = "saturation_interference_route.rs"]
mod saturation_interference_route;
#[path = "scenario_claims_exact_engineering.rs"]
mod scenario_claims_exact_engineering;
#[path = "scenario_class_route_boundaries.rs"]
mod scenario_class_route_boundaries;
#[path = "scenario_dependence_declarations.rs"]
mod scenario_dependence_declarations;
#[path = "scenario_equivalence_class_estimators.rs"]
mod scenario_equivalence_class_estimators;
#[path = "scenario_invalid_input_refusals.rs"]
mod scenario_invalid_input_refusals;
#[path = "scenario_iv_route_boundaries.rs"]
mod scenario_iv_route_boundaries;
#[path = "scenario_route_declarations.rs"]
mod scenario_route_declarations;
#[path = "scenario_treatment_levels.rs"]
mod scenario_treatment_levels;
#[path = "schema_binding.rs"]
mod schema_binding;
#[path = "scientific_bridge_facade_engineering.rs"]
mod scientific_bridge_facade_engineering;
#[path = "scientific_bridge_interval_calibration_engineering.rs"]
mod scientific_bridge_interval_calibration_engineering;
#[path = "scientific_bridge_interval_facade_engineering.rs"]
mod scientific_bridge_interval_facade_engineering;
#[path = "scientific_bridge_interval_reference.rs"]
mod scientific_bridge_interval_reference;
#[path = "selective_discovery_facade_engineering.rs"]
mod selective_discovery_facade_engineering;
#[path = "sensitivity_capability_calibration_engineering.rs"]
mod sensitivity_capability_calibration_engineering;
#[path = "sequential_evaluation_facade.rs"]
mod sequential_evaluation_facade;
#[path = "shared_workspace.rs"]
mod shared_workspace;
#[path = "smoothed_dose_lifecycle_engineering.rs"]
mod smoothed_dose_lifecycle_engineering;
#[path = "smoothed_dose_posterior_facade_engineering.rs"]
mod smoothed_dose_posterior_facade_engineering;
#[path = "source_evidence.rs"]
mod source_evidence;
#[path = "source_evidence_exact_engineering.rs"]
mod source_evidence_exact_engineering;
#[path = "source_projection.rs"]
mod source_projection;
#[path = "source_projection_engineering.rs"]
mod source_projection_engineering;
#[path = "specification_conformance_engineering.rs"]
mod specification_conformance_engineering;
#[path = "staged_attribution_transport_interference_engineering.rs"]
mod staged_attribution_transport_interference_engineering;
#[path = "staged_bayesian_basis_gcomp.rs"]
mod staged_bayesian_basis_gcomp;
#[path = "staged_derivatives_engineering.rs"]
mod staged_derivatives_engineering;
#[path = "staged_static_kinds_engineering.rs"]
mod staged_static_kinds_engineering;
#[path = "staleness_facade_engineering.rs"]
mod staleness_facade_engineering;
#[path = "standing_claim_attested.rs"]
mod standing_claim_attested;
#[path = "standing_demand.rs"]
mod standing_demand;
#[path = "standing_route_calibration.rs"]
mod standing_route_calibration;
#[path = "standing_support_transport.rs"]
mod standing_support_transport;
#[path = "static_adjustment_known_truth.rs"]
mod static_adjustment_known_truth;
#[path = "static_calibration_engineering.rs"]
mod static_calibration_engineering;
#[path = "static_class_bounds.rs"]
mod static_class_bounds;
