//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "admg_msep_exhaustive.rs"]
mod admg_msep_exhaustive;
#[path = "cpdag_mec_exhaustive.rs"]
mod cpdag_mec_exhaustive;
#[path = "dsep_exhaustive.rs"]
mod dsep_exhaustive;
#[path = "latent_projection_claims_02_reference.rs"]
mod latent_projection_claims_02_reference;
#[path = "mec_uniform_sampling_engineering.rs"]
mod mec_uniform_sampling_engineering;
#[path = "oracle_closure.rs"]
mod oracle_closure;
#[path = "pag_completion_exhaustive.rs"]
mod pag_completion_exhaustive;
#[path = "sigma_separation_walk_reference.rs"]
mod sigma_separation_walk_reference;
#[path = "temporal_cpdag_invariants_reference.rs"]
mod temporal_cpdag_invariants_reference;
