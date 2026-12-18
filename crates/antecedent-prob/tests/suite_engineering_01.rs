//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "bayes_posterior_oracle.rs"]
mod bayes_posterior_oracle;
#[path = "conjugate_counts_oracle.rs"]
mod conjugate_counts_oracle;
#[path = "dense_v0_sequential.rs"]
mod dense_v0_sequential;
#[path = "external_prior_quadrature.rs"]
mod external_prior_quadrature;
#[path = "finite_belief_reference.rs"]
mod finite_belief_reference;
#[path = "mcmc_arviz_oracle.rs"]
mod mcmc_arviz_oracle;
#[path = "prior_support_oracle.rs"]
mod prior_support_oracle;
#[path = "prior_support_oracle_engineering.rs"]
mod prior_support_oracle_engineering;
