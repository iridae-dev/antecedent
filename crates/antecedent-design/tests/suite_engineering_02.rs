//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "inverse_forward_source_engineering.rs"]
mod inverse_forward_source_engineering;
#[path = "inverse_observational_scenarios.rs"]
mod inverse_observational_scenarios;
#[path = "inverse_observational_scenarios_engineering.rs"]
mod inverse_observational_scenarios_engineering;
#[path = "inverse_query_artifact.rs"]
mod inverse_query_artifact;
#[path = "inverse_query_engineering.rs"]
mod inverse_query_engineering;
#[path = "model_distinguish_reference.rs"]
mod model_distinguish_reference;
#[path = "native_authority_exact.rs"]
mod native_authority_exact;
#[path = "native_authority_exact_engineering.rs"]
mod native_authority_exact_engineering;
#[path = "obligations_exact_engineering.rs"]
mod obligations_exact_engineering;
#[path = "paired_draws_alignment.rs"]
mod paired_draws_alignment;
#[path = "preference_artifact.rs"]
mod preference_artifact;
#[path = "preference_cancellation.rs"]
mod preference_cancellation;
#[path = "preference_certified_engineering.rs"]
mod preference_certified_engineering;
#[path = "preference_choice_model_engineering.rs"]
mod preference_choice_model_engineering;
#[path = "preference_contract.rs"]
mod preference_contract;
#[path = "preference_decision_engineering.rs"]
mod preference_decision_engineering;
#[path = "preference_decision_structural_engineering.rs"]
mod preference_decision_structural_engineering;
#[path = "preference_evaluation.rs"]
mod preference_evaluation;
#[path = "preference_model.rs"]
mod preference_model;
#[path = "preference_set_learning_engineering.rs"]
mod preference_set_learning_engineering;
#[path = "preference_shape_learning_engineering.rs"]
mod preference_shape_learning_engineering;
#[path = "prior_signal_engineering.rs"]
mod prior_signal_engineering;
#[path = "proposal_receipt.rs"]
mod proposal_receipt;
#[path = "proposal_receipt_exact_engineering.rs"]
mod proposal_receipt_exact_engineering;
#[path = "ranking_statement_reference.rs"]
mod ranking_statement_reference;
#[path = "repair_artifact.rs"]
mod repair_artifact;
#[path = "repair_facade.rs"]
mod repair_facade;
#[path = "repair_search_exact_engineering.rs"]
mod repair_search_exact_engineering;
#[path = "route_evidence_sequential_evaluation.rs"]
mod route_evidence_sequential_evaluation;
#[path = "sensitivity_decision_engineering.rs"]
mod sensitivity_decision_engineering;
#[path = "sequential_evaluation_engineering.rs"]
mod sequential_evaluation_engineering;
#[path = "sequential_evaluation_interval_construction.rs"]
mod sequential_evaluation_interval_construction;
#[path = "sequential_off_policy_interval_measurement_engineering.rs"]
mod sequential_off_policy_interval_measurement_engineering;
#[path = "signal_provider.rs"]
mod signal_provider;
#[path = "signal_provider_bayes_exact_engineering.rs"]
mod signal_provider_bayes_exact_engineering;
#[path = "structured_refusals.rs"]
mod structured_refusals;
#[path = "structured_refusals_exact.rs"]
mod structured_refusals_exact;
#[path = "structured_refusals_exact_engineering.rs"]
mod structured_refusals_exact_engineering;
#[path = "study_candidate.rs"]
mod study_candidate;
#[path = "study_candidate_exact_engineering.rs"]
mod study_candidate_exact_engineering;
#[path = "transport_sensitivity_engineering.rs"]
mod transport_sensitivity_engineering;
#[path = "transported_bridge_engineering.rs"]
mod transported_bridge_engineering;
#[path = "transported_decision_artifact_exact.rs"]
mod transported_decision_artifact_exact;
#[path = "transported_decision_artifact_exact_engineering.rs"]
mod transported_decision_artifact_exact_engineering;
#[path = "transported_evaluation_engineering.rs"]
mod transported_evaluation_engineering;
#[path = "transported_route_variants.rs"]
mod transported_route_variants;
#[path = "transported_synthesis_engineering.rs"]
mod transported_synthesis_engineering;
#[path = "transported_verify_replay.rs"]
mod transported_verify_replay;
#[path = "value_of_information.rs"]
mod value_of_information;
#[path = "winners_curse_reference.rs"]
mod winners_curse_reference;
