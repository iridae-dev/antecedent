//! The device and CPU backends start from the same host-drawn weights and see the same
//! full-batch data in the same order, so their out-of-fold predictions agree to float noise.
//! The agreement checks live in `accelerator_acceptance.rs` and the policy device tests.
#![cfg(feature = "wgpu")]
