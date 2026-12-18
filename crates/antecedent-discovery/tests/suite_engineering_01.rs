//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "bootstrap_stability_reference.rs"]
mod bootstrap_stability_reference;
#[path = "ci_screened_posterior_reference.rs"]
mod ci_screened_posterior_reference;
#[path = "ci_search_threads.rs"]
mod ci_search_threads;
#[path = "dag_posterior_conformance_engineering.rs"]
mod dag_posterior_conformance_engineering;
#[path = "discovery_jpcmci_plus_two_env_edges.rs"]
mod discovery_jpcmci_plus_two_env_edges;
#[path = "discovery_notears_chain.rs"]
mod discovery_notears_chain;
#[path = "discovery_pc_parcorr.rs"]
mod discovery_pc_parcorr;
#[path = "discovery_pcmci_multivar.rs"]
mod discovery_pcmci_multivar;
#[path = "edge_prior_reference.rs"]
mod edge_prior_reference;
#[path = "edge_prior_reference_engineering.rs"]
mod edge_prior_reference_engineering;
#[path = "exact_marginals_reference.rs"]
mod exact_marginals_reference;
#[path = "exact_pag_posterior_reference.rs"]
mod exact_pag_posterior_reference;
#[path = "fci_pag_class_exhaustive.rs"]
mod fci_pag_class_exhaustive;
#[path = "graph_posterior_wide_engineering.rs"]
mod graph_posterior_wide_engineering;
#[path = "jpcmci_plus_dsep_oracle.rs"]
mod jpcmci_plus_dsep_oracle;
#[path = "jpcmci_plus_oracle_matrix_engineering.rs"]
mod jpcmci_plus_oracle_matrix_engineering;
#[path = "lpcmci_evidence_reconciliation.rs"]
mod lpcmci_evidence_reconciliation;
#[path = "lpcmci_oracle_matrix_engineering.rs"]
mod lpcmci_oracle_matrix_engineering;
#[path = "multi_dataset_constraints_reference.rs"]
mod multi_dataset_constraints_reference;
#[path = "multiplicity_oracle_engineering.rs"]
mod multiplicity_oracle_engineering;
#[path = "notears_missing.rs"]
mod notears_missing;
#[path = "notears_reference.rs"]
mod notears_reference;
#[path = "rpcmci_fixed_regime_oracle.rs"]
mod rpcmci_fixed_regime_oracle;
#[path = "rpcmci_fixed_regime_oracle_engineering.rs"]
mod rpcmci_fixed_regime_oracle_engineering;
#[path = "selective_discovery.rs"]
mod selective_discovery;
#[path = "selective_populations_and_split.rs"]
mod selective_populations_and_split;
#[path = "selective_populations_and_split_engineering.rs"]
mod selective_populations_and_split_engineering;
#[path = "static_discovery_oracle_engineering.rs"]
mod static_discovery_oracle_engineering;
#[path = "wide_structure_posterior_acceptance.rs"]
mod wide_structure_posterior_acceptance;
