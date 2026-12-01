//! Engineering tests of the surface `graphless_interference_saturation_known_truth.rs` covers. `graphless_interference_saturation_known_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "fixture builds small nonnegative cluster and unit counters"
)]

use std::sync::Arc;

use antecedent_core::{
    AssignmentDesign, ExposureLevel, ExposureMapping, InterferenceFunctional, InterferenceQuery,
    VariableId,
};
use antecedent_data::{NetworkData, NetworkEdge, TabularData};
use antecedent_estimate::estimate_saturation_interference;

const CLUSTERS: usize = 48;
const SIZE: usize = 3;
const EXPOSURE_PROBABILITY: f64 = 0.26;

fn spread(key: u64) -> f64 {
    let mut z = key.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

#[allow(
    dead_code,
    reason = "a shape shared with graphless_interference_saturation_known_truth.rs, whose tests use the rest"
)]
struct Fixture {
    network: NetworkData,
    assignment: Vec<bool>,
    high: Vec<bool>,
    query: InterferenceQuery,
}

fn fixture(outcome_of: impl Fn(usize, f64, f64) -> f64) -> Fixture {
    let edges: Vec<NetworkEdge> = (0..CLUSTERS)
        .flat_map(|c| {
            (0..SIZE).flat_map(move |w| {
                let first = c * SIZE;
                [1, 2].map(|k| {
                    NetworkEdge::new((first + (w + k) % SIZE) as u64, (first + w) as u64, 1.0)
                })
            })
        })
        .collect();
    // Alternate high and low clusters; 24 each.
    let high: Vec<bool> = (0..CLUSTERS).map(|c| c % 2 == 0).collect();
    let mut assignment = vec![false; CLUSTERS * SIZE];
    for (c, &is_high) in high.iter().enumerate() {
        let slot = c / 2;
        for w in 0..SIZE {
            let i = c * SIZE + w;
            assignment[i] = if is_high {
                // Half of the high clusters are fully treated; the rest are mixed.
                slot % 2 == 0 || spread(i as u64) < 0.8
            } else {
                // Half of the low clusters are fully untreated; the rest are mixed.
                slot % 2 != 0 && spread(500 + i as u64) < 0.2
            };
        }
    }
    let outcomes: Vec<f64> = (0..CLUSTERS * SIZE)
        .map(|i| {
            let c = i / SIZE;
            let w = i % SIZE;
            let first = c * SIZE;
            let own = f64::from(assignment[i]);
            let nbr = f64::midpoint(
                f64::from(assignment[first + (w + 1) % SIZE]),
                f64::from(assignment[first + (w + 2) % SIZE]),
            );
            outcome_of(i, own, nbr)
        })
        .collect();
    let table = TabularData::from_f64_columns([("y", outcomes.as_slice())]).unwrap();
    let network = NetworkData::try_new(table, edges).unwrap();
    let query = InterferenceQuery::new(
        AssignmentDesign::TwoStageSaturation {
            clusters: Arc::from(
                (0..CLUSTERS * SIZE).map(|i| (i / SIZE) as u32).collect::<Vec<_>>(),
            ),
            low_probability: 0.2,
            high_probability: 0.8,
            high_clusters: CLUSTERS / 2,
            realized_saturation: Arc::from(
                (0..CLUSTERS * SIZE)
                    .map(|i| if high[i / SIZE] { 0.8 } else { 0.2 })
                    .collect::<Vec<_>>(),
            ),
        },
        ExposureMapping::NeighborFraction,
        InterferenceFunctional::ExposureContrast {
            outcome: VariableId::from_raw(0),
            from: ExposureLevel { own: 0.0, neighbors: 0.0 },
            to: ExposureLevel { own: 1.0, neighbors: 1.0 },
        },
    );
    Fixture { network, assignment, high, query }
}

#[test]
fn saturation_total_contrast_recovers_the_planted_exposure_effect_exactly() {
    // y depends on the exposure only: 1 + 2 own + 3 neighbours + own * neighbours.
    let f = fixture(|_, own, nbr| 1.0 + 2.0 * own + 3.0 * nbr + own * nbr);
    let result = estimate_saturation_interference(&f.query, &f.network, &f.assignment).unwrap();
    // y(1, 1) - y(0, 0) = 7 - 1: every exposed unit of a level has the same outcome, so the
    // Hajek mean of each level is that outcome whatever the assignment.
    assert!((result.estimate.contrast.hajek - 6.0).abs() < 1e-12);
    assert!(result.estimate.minimum_exposure_probability > 0.0);
    assert!((result.estimate.minimum_exposure_probability - EXPOSURE_PROBABILITY).abs() < 1e-12);
}
