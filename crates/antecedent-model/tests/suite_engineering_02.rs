//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "mechanism_transport_identity_fields.rs"]
mod mechanism_transport_identity_fields;
#[path = "noise_replay.rs"]
mod noise_replay;
#[path = "observation_query.rs"]
mod observation_query;
#[path = "observation_query_aggregates_engineering.rs"]
mod observation_query_aggregates_engineering;
#[path = "observation_query_engineering.rs"]
mod observation_query_engineering;
#[path = "observation_query_monte_carlo.rs"]
mod observation_query_monte_carlo;
#[path = "ou_lyapunov_reference.rs"]
mod ou_lyapunov_reference;
#[path = "program_expression_reference.rs"]
mod program_expression_reference;
#[path = "registry_family_selection_reference.rs"]
mod registry_family_selection_reference;
#[path = "registry_gaussian_process_reference.rs"]
mod registry_gaussian_process_reference;
#[path = "registry_glm_reference.rs"]
mod registry_glm_reference;
#[path = "registry_linear_families_reference.rs"]
mod registry_linear_families_reference;
#[path = "registry_state_space_reference.rs"]
mod registry_state_space_reference;
#[path = "registry_tree_ensemble_reference.rs"]
mod registry_tree_ensemble_reference;
#[path = "registry_tree_fit_wiring_reference.rs"]
mod registry_tree_fit_wiring_reference;
#[path = "registry_weighted_refit_reference.rs"]
mod registry_weighted_refit_reference;
#[path = "route_evidence_observation_query.rs"]
mod route_evidence_observation_query;
#[path = "scm_oracle.rs"]
mod scm_oracle;
#[path = "scm_oracle_engineering.rs"]
mod scm_oracle_engineering;
#[path = "scm_replay_reference.rs"]
mod scm_replay_reference;
#[path = "sparse_equilibrium_scale.rs"]
mod sparse_equilibrium_scale;
#[path = "transport_obstruction_agreement.rs"]
mod transport_obstruction_agreement;
#[path = "typed_mechanism_transport.rs"]
mod typed_mechanism_transport;
#[path = "typed_mechanism_transport_engineering.rs"]
mod typed_mechanism_transport_engineering;
#[path = "typed_mechanism_transport_reference.rs"]
mod typed_mechanism_transport_reference;
