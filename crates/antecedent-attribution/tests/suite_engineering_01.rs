//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "anomaly_arrow_reference_engineering.rs"]
mod anomaly_arrow_reference_engineering;
#[path = "distribution_change_reference_engineering.rs"]
mod distribution_change_reference_engineering;
#[path = "feature_relevance_reference_engineering.rs"]
mod feature_relevance_reference_engineering;
#[path = "intrinsic_influence.rs"]
mod intrinsic_influence;
#[path = "latent_block_witness.rs"]
mod latent_block_witness;
#[path = "mechanism_change_size.rs"]
mod mechanism_change_size;
#[path = "population_do_contrast_reference_engineering.rs"]
mod population_do_contrast_reference_engineering;
#[path = "root_cause_ranking.rs"]
mod root_cause_ranking;
#[path = "shapley_reference.rs"]
mod shapley_reference;
#[path = "unit_change_mc_error.rs"]
mod unit_change_mc_error;
