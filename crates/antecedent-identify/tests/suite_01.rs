//! Consolidated integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "cpdag_completion.rs"]
mod cpdag_completion;
#[path = "discovered_transport.rs"]
mod discovered_transport;
#[path = "meta_transport_scm.rs"]
mod meta_transport_scm;
#[path = "mixed_source_external_parity.rs"]
mod mixed_source_external_parity;
#[path = "z_transport_negative_evidence.rs"]
mod z_transport_negative_evidence;
