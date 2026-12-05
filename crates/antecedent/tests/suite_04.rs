//! Consolidated integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "dbn_posterior_atom_identity.rs"]
mod dbn_posterior_atom_identity;
#[path = "decision_evidence_workflow.rs"]
mod decision_evidence_workflow;
#[path = "decision_reliability_derived_facade.rs"]
mod decision_reliability_derived_facade;
#[path = "derived_treatment.rs"]
mod derived_treatment;
#[path = "discovered_transport_facade.rs"]
mod discovered_transport_facade;
#[path = "effect_constancy_consumers.rs"]
mod effect_constancy_consumers;
#[path = "evidence_ledger_facade.rs"]
mod evidence_ledger_facade;
#[path = "examples_run.rs"]
mod examples_run;
