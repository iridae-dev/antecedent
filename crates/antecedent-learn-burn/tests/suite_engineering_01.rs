//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "accelerator_acceptance.rs"]
mod accelerator_acceptance;
#[path = "device_cpu_agreement.rs"]
mod device_cpu_agreement;
