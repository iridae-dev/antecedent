//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "bayesian_temporal_white_innovation_known_truth.rs"]
mod bayesian_temporal_white_innovation_known_truth;
#[path = "bounds_association_measurement_engineering.rs"]
mod bounds_association_measurement_engineering;
#[path = "bounds_association_statements_measurement_engineering.rs"]
mod bounds_association_statements_measurement_engineering;
#[path = "bounds_association_support.rs"]
mod bounds_association_support;
#[path = "build_quasi_experimental_synthetic_dependence.rs"]
mod build_quasi_experimental_synthetic_dependence;
#[path = "build_small_gaps_class_nonfinite.rs"]
mod build_small_gaps_class_nonfinite;
#[path = "callback_downstream_exact_engineering.rs"]
mod callback_downstream_exact_engineering;
#[path = "callback_nested_overlap_facade.rs"]
mod callback_nested_overlap_facade;
#[path = "cancellation_expansion_cells.rs"]
mod cancellation_expansion_cells;
#[path = "categorical_treatment_facade_truth_engineering.rs"]
mod categorical_treatment_facade_truth_engineering;
#[path = "categorical_treatment_posterior_facade.rs"]
mod categorical_treatment_posterior_facade;
#[path = "cells_00_iv_regime.rs"]
mod cells_00_iv_regime;
#[path = "cells_00_panel_did_serial.rs"]
mod cells_00_panel_did_serial;
#[path = "cells_00_sustained_declarations.rs"]
mod cells_00_sustained_declarations;
#[path = "cells_00_time_varying_panel.rs"]
mod cells_00_time_varying_panel;
#[path = "cells_01_panel_search_inputs.rs"]
mod cells_01_panel_search_inputs;
#[path = "cells_01_pulse_refuter_boundaries.rs"]
mod cells_01_pulse_refuter_boundaries;
#[path = "cells_03_quantile_missing.rs"]
mod cells_03_quantile_missing;
#[path = "cells_04_attribution_conditional.rs"]
mod cells_04_attribution_conditional;
#[path = "cells_04_joint_intervention_engineering.rs"]
mod cells_04_joint_intervention_engineering;
#[path = "cells_05_transport_projection.rs"]
mod cells_05_transport_projection;
#[path = "cells_06_adaptive.rs"]
mod cells_06_adaptive;
#[path = "cells_06_joint_panel_broader.rs"]
mod cells_06_joint_panel_broader;
#[path = "cells_07_joint_panel.rs"]
mod cells_07_joint_panel;
#[path = "cells_07_scenarios.rs"]
mod cells_07_scenarios;
#[path = "checked_admg_graph_posterior_effect_route_evidence.rs"]
mod checked_admg_graph_posterior_effect_route_evidence;
#[path = "checked_attribution_route_evidence.rs"]
mod checked_attribution_route_evidence;
#[path = "checked_bayesian_class_conditional_route_evidence.rs"]
mod checked_bayesian_class_conditional_route_evidence;
#[path = "checked_bayesian_class_graph_posterior_effect_route_evidence.rs"]
mod checked_bayesian_class_graph_posterior_effect_route_evidence;
#[path = "checked_bayesian_conditional_multimodifier_lifecycle.rs"]
mod checked_bayesian_conditional_multimodifier_lifecycle;
#[path = "checked_bayesian_conditional_route_evidence.rs"]
mod checked_bayesian_conditional_route_evidence;
#[path = "checked_bayesian_counterfactual_route_evidence.rs"]
mod checked_bayesian_counterfactual_route_evidence;
#[path = "checked_bayesian_dag_ate_route_evidence.rs"]
mod checked_bayesian_dag_ate_route_evidence;
#[path = "checked_bayesian_dag_graph_posterior_ate_route_evidence.rs"]
mod checked_bayesian_dag_graph_posterior_ate_route_evidence;
#[path = "checked_bayesian_specialist_route_evidence.rs"]
mod checked_bayesian_specialist_route_evidence;
#[path = "checked_bayesian_static_class_effect_route_evidence.rs"]
mod checked_bayesian_static_class_effect_route_evidence;
#[path = "checked_bayesian_static_dag_response_route_evidence.rs"]
mod checked_bayesian_static_dag_response_route_evidence;
#[path = "checked_bayesian_temporal_class_effect_route_evidence_engineering.rs"]
mod checked_bayesian_temporal_class_effect_route_evidence_engineering;
#[path = "checked_bayesian_temporal_dag_lifecycle.rs"]
mod checked_bayesian_temporal_dag_lifecycle;
#[path = "checked_bayesian_temporal_response_route_evidence.rs"]
mod checked_bayesian_temporal_response_route_evidence;
#[path = "checked_cell_aipw_response_route_evidence.rs"]
mod checked_cell_aipw_response_route_evidence;
#[path = "checked_claim_obligations_engineering.rs"]
mod checked_claim_obligations_engineering;
#[path = "checked_claim_synthesis_engineering.rs"]
mod checked_claim_synthesis_engineering;
#[path = "checked_class_graph_posterior_effect_route_evidence.rs"]
mod checked_class_graph_posterior_effect_route_evidence;
#[path = "checked_codetermined_cell_aipw_response_route_evidence.rs"]
mod checked_codetermined_cell_aipw_response_route_evidence;
#[path = "checked_conditional_effect_route_evidence.rs"]
mod checked_conditional_effect_route_evidence;
#[path = "checked_counterfactual_route_evidence.rs"]
mod checked_counterfactual_route_evidence;
#[path = "checked_derivative_response_route_evidence.rs"]
mod checked_derivative_response_route_evidence;
#[path = "checked_graph_posterior_conditional_route_evidence.rs"]
mod checked_graph_posterior_conditional_route_evidence;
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
