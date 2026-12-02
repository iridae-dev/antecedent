//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "acyclic_joint_model_reference.rs"]
mod acyclic_joint_model_reference;
#[path = "cyclic_general_systems_reference.rs"]
mod cyclic_general_systems_reference;
#[path = "cyclic_world.rs"]
mod cyclic_world;
#[path = "discretized_scm_artifact.rs"]
mod discretized_scm_artifact;
#[path = "discretized_scm_engineering.rs"]
mod discretized_scm_engineering;
#[path = "discretized_scm_reference.rs"]
mod discretized_scm_reference;
#[path = "discretized_scm_reference_engineering.rs"]
mod discretized_scm_reference_engineering;
#[path = "evidence_requirement_reference_engineering.rs"]
mod evidence_requirement_reference_engineering;
#[path = "external_mechanism_reference.rs"]
mod external_mechanism_reference;
#[path = "gcm_sampling_reference_engineering.rs"]
mod gcm_sampling_reference_engineering;
#[path = "graph_falsification_reference.rs"]
mod graph_falsification_reference;
#[path = "intervention_programs_engineering.rs"]
mod intervention_programs_engineering;
#[path = "lgssm_joint_gaussian_reference.rs"]
mod lgssm_joint_gaussian_reference;
#[path = "linear_equilibrium_reference.rs"]
mod linear_equilibrium_reference;
#[path = "linear_gaussian_evaluation_reference_engineering.rs"]
mod linear_gaussian_evaluation_reference_engineering;
#[path = "mechanism_composition_engineering.rs"]
mod mechanism_composition_engineering;
#[path = "mechanism_operations.rs"]
mod mechanism_operations;
#[path = "mechanism_selection_engineering.rs"]
mod mechanism_selection_engineering;
#[path = "mechanism_selection_point_only.rs"]
mod mechanism_selection_point_only;
#[path = "mechanism_transport_engineering.rs"]
mod mechanism_transport_engineering;
#[path = "mechanism_transport_identity_fields.rs"]
mod mechanism_transport_identity_fields;
#[path = "noise_replay.rs"]
mod noise_replay;
#[path = "observation_query_engineering.rs"]
mod observation_query_engineering;
#[path = "observation_query_monte_carlo.rs"]
mod observation_query_monte_carlo;
#[path = "ou_lyapunov_reference.rs"]
mod ou_lyapunov_reference;
#[path = "registry_family_selection_reference_engineering.rs"]
mod registry_family_selection_reference_engineering;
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
#[path = "scm_oracle_engineering.rs"]
mod scm_oracle_engineering;
#[path = "scm_replay_reference.rs"]
mod scm_replay_reference;
#[path = "sparse_equilibrium_scale.rs"]
mod sparse_equilibrium_scale;
#[path = "transport_obstruction_agreement_engineering.rs"]
mod transport_obstruction_agreement_engineering;
#[path = "typed_mechanism_transport.rs"]
mod typed_mechanism_transport;
#[path = "typed_mechanism_transport_engineering.rs"]
mod typed_mechanism_transport_engineering;
#[path = "typed_mechanism_transport_reference.rs"]
mod typed_mechanism_transport_reference;
