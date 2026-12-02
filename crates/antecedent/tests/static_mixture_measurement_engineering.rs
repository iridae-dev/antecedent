//! Engineering tests of the surface `static_mixture_measurement.rs` covers. `static_mixture_measurement.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

mod common;

/// Replicate seed of the frequentist and Bayesian sweeps: `BASE + r · STRIDE`.
/// The stride must stay odd and bigger than 1 — see [`uniform`].
const SEED_STRIDE: u64 = 7_919;
const FREQUENTIST_SEED_BASE: u64 = 0x19C0_0000;
const BAYESIAN_SEED_BASE: u64 = 0x19B0_0000;

/// The pinned `seed | 1` conditioning in [`uniform`] maps the two seeds `2k`
/// and `2k + 1` onto one stream, so two replicates would silently share a
/// dataset and the effective replicate count would halve while the gate still
/// divided by `n_sim()`. The stride keeps that from happening; this asserts it
/// instead of leaving it to be true by accident.
///
/// Not `#[ignore]`: it is the guard on the conditioning, so it runs on every
/// PR, and it costs nothing — it generates no data.
#[test]
fn replicate_seeds_stay_distinct_under_the_pinned_conditioning() {
    // More than any gate run uses, so the property holds past the current N.
    const PROBE: u64 = 4_000;
    assert_eq!(SEED_STRIDE % 2, 1, "an even stride repeats one bit-0 class forever");
    for base in [FREQUENTIST_SEED_BASE, BAYESIAN_SEED_BASE] {
        let mut streams = std::collections::HashSet::with_capacity(PROBE as usize);
        for r in 0..PROBE {
            let seed = base + r * SEED_STRIDE;
            assert!(
                streams.insert(seed | 1),
                "replicates before {r} already used the stream of seed {seed:#x}: \
                 `seed | 1` collides, so two replicates share one dataset"
            );
        }
    }
}
