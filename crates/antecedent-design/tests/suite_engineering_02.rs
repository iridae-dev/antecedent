//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "decision_structural.rs"]
mod decision_structural;
#[path = "decision_structural_artifact.rs"]
mod decision_structural_artifact;
#[path = "decision_transported_source.rs"]
mod decision_transported_source;
#[path = "decision_transported_source_engineering.rs"]
mod decision_transported_source_engineering;
#[path = "design_oracle_engineering.rs"]
mod design_oracle_engineering;
#[path = "design_ranking.rs"]
mod design_ranking;
#[path = "design_ranking_artifact.rs"]
mod design_ranking_artifact;
#[path = "design_ranking_exact.rs"]
mod design_ranking_exact;
#[path = "design_ranking_replay_reference.rs"]
mod design_ranking_replay_reference;
#[path = "effect_width_reference.rs"]
mod effect_width_reference;
#[path = "evsi_conjugate_reference.rs"]
mod evsi_conjugate_reference;
#[path = "evsi_engineering.rs"]
mod evsi_engineering;
#[path = "external_provider_exact.rs"]
mod external_provider_exact;
#[path = "external_provider_exact_engineering.rs"]
mod external_provider_exact_engineering;
#[path = "graph_entropy_channel_reference.rs"]
mod graph_entropy_channel_reference;
#[path = "identity_properties_decision_contract.rs"]
mod identity_properties_decision_contract;
#[path = "inverse_forward_source_engineering.rs"]
mod inverse_forward_source_engineering;
#[path = "inverse_observational_scenarios.rs"]
mod inverse_observational_scenarios;
#[path = "inverse_query_artifact.rs"]
mod inverse_query_artifact;
#[path = "model_distinguish_reference.rs"]
mod model_distinguish_reference;
#[path = "native_authority_exact.rs"]
mod native_authority_exact;
#[path = "native_authority_exact_engineering.rs"]
mod native_authority_exact_engineering;
#[path = "obligations_exact.rs"]
mod obligations_exact;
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
