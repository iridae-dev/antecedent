//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "bayesian_basis_engineering.rs"]
mod bayesian_basis_engineering;
#[path = "bayesian_basis_reference.rs"]
mod bayesian_basis_reference;
#[path = "nested_markov_bayesian_reference.rs"]
mod nested_markov_bayesian_reference;
#[path = "nested_markov_bayesian_refusals.rs"]
mod nested_markov_bayesian_refusals;
#[path = "recipe_execution.rs"]
mod recipe_execution;
