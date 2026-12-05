//! Consolidated integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "cells_04_joint_intervention.rs"]
mod cells_04_joint_intervention;
#[path = "checked_claim_synthesis.rs"]
mod checked_claim_synthesis;
