//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "arrow_cdi_zero_copy_gate.rs"]
mod arrow_cdi_zero_copy_gate;
#[path = "arrow_copy_gate.rs"]
mod arrow_copy_gate;
#[cfg(all(feature = "parquet", feature = "ipc"))]
#[path = "file_source.rs"]
mod file_source;
#[path = "jpcmci_plus_pooled_frame_reference.rs"]
mod jpcmci_plus_pooled_frame_reference;
#[path = "resample_law_reference.rs"]
mod resample_law_reference;
#[path = "source_setters.rs"]
mod source_setters;
#[path = "surrogate_reference.rs"]
mod surrogate_reference;
