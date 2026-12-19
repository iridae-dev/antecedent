//! The engineering suite: properties of the machinery, never of the science.
//!
//! Each module is one area. A test states one property and the defect it catches, builds
//! its inputs in-process, reads no record or file under assurance/ or release/, and runs
//! over every member of the set its area covers, taken from the code's own registry.
#![allow(clippy::all, reason = "each area carries its own lint scope")]

mod e1_containers;
mod e2_admission;
mod e3_persistence;
mod e4_execution;
mod e5_routing;
mod e6_refusals;
mod e7_ingestion;
mod e8_callbacks;
mod e9_storage;
mod support;
