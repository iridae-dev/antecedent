//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "acyclic_joint_model_reference.rs"]
mod acyclic_joint_model_reference;
#[path = "cyclic_general_systems_reference.rs"]
mod cyclic_general_systems_reference;
#[path = "cyclic_world.rs"]
mod cyclic_world;
#[path = "discretized_scm.rs"]
mod discretized_scm;
#[path = "discretized_scm_artifact.rs"]
mod discretized_scm_artifact;
#[path = "discretized_scm_engineering.rs"]
mod discretized_scm_engineering;
#[path = "discretized_scm_reference.rs"]
mod discretized_scm_reference;
#[path = "discretized_scm_reference_engineering.rs"]
mod discretized_scm_reference_engineering;
#[path = "evidence_requirement_reference.rs"]
mod evidence_requirement_reference;
#[path = "external_mechanism_reference.rs"]
mod external_mechanism_reference;
#[path = "finite_law_conditioning_reference.rs"]
mod finite_law_conditioning_reference;
#[path = "gcm_sampling_reference.rs"]
mod gcm_sampling_reference;
#[path = "graph_falsification_reference.rs"]
mod graph_falsification_reference;
#[path = "intervention_programs.rs"]
mod intervention_programs;
#[path = "intervention_programs_engineering.rs"]
mod intervention_programs_engineering;
#[path = "lgssm_joint_gaussian_reference.rs"]
mod lgssm_joint_gaussian_reference;
#[path = "linear_equilibrium_reference.rs"]
mod linear_equilibrium_reference;
#[path = "linear_gaussian_evaluation_reference.rs"]
mod linear_gaussian_evaluation_reference;
#[path = "mechanism_composition.rs"]
mod mechanism_composition;
#[path = "mechanism_composition_engineering.rs"]
mod mechanism_composition_engineering;
#[path = "mechanism_operations.rs"]
mod mechanism_operations;
#[path = "mechanism_selection.rs"]
mod mechanism_selection;
#[path = "mechanism_selection_engineering.rs"]
mod mechanism_selection_engineering;
#[path = "mechanism_selection_point_only.rs"]
mod mechanism_selection_point_only;
#[path = "mechanism_transport.rs"]
mod mechanism_transport;
