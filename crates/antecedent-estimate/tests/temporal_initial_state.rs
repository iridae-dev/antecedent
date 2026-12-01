//! Uncertain pre-action state of the finite two-step sequence.
//!
//! The truth is the enumerated two-step dynamic SCM of the dependent-interval
//! test: a pre-action state `s0`, a first action `a1`, a step-2 covariate `l`
//! drawn from `P(l = 1 | s0, a1)`, a second action `a2` and a binary outcome with
//! mean `m(s0, a1, l, a2)`. For the sequence `(0, 0)` the response given `s0` is
//! `0.7 * 0.3 + 0.3 * 0.4 = 0.33` at `s0 = 0` and `0.8 * 0.4 + 0.2 * 0.7 = 0.46`
//! at `s0 = 1`. The target initial-state law is `P(s0 = 1) = 0.7`, so the
//! marginalized effect is `0.3 * 0.33 + 0.7 * 0.46 = 0.421`, whereas fixing `s0` at
//! its mode gives `0.46`. The panel itself is half `s0 = 0`, so its observed-state
//! mean (`0.395`) is a third, different quantity.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "enumerated binary SCM fixtures use bounded nonnegative counts and indices"
)]

use antecedent_estimate::temporal_dependent_interval::{
    SequenceHistory, TemporalUnitPanel, UnitHistories,
};
use antecedent_estimate::temporal_initial_state::{
    InitialStateLaw,
    InitialStatePopulation, InitialStateSpec, MarginalizedQuery,
};

/// `P(l = 1 | s0, a1)` in tenths, indexed `[s0][a1]`.
const P_L1: [[u64; 2]; 2] = [[3, 7], [2, 8]];
/// Outcome mean in tenths, indexed `[s0][a1][l][a2]`.
const M10: [[[[i64; 2]; 2]; 2]; 2] =
    [[[[3, 4], [4, 6]], [[3, 5], [5, 7]]], [[[4, 3], [7, 6]], [[6, 3], [5, 7]]]];
const SEQUENCE: [u32; 2] = [0, 0];

/// Response given `s0` enumerated from the SCM tables.
fn truth_given_state(s0: usize) -> f64 {
    let p1 = P_L1[s0][0] as f64 / 10.0;
    (0..2)
        .map(|l| {
            let pl = if l == 1 { p1 } else { 1.0 - p1 };
            pl * M10[s0][0][l][0] as f64 / 10.0
        })
        .sum()
}

fn panel() -> TemporalUnitPanel {
    let mut units = Vec::new();
    for unit in 0..20_usize {
        let shift: i64 = if unit % 2 == 0 { 2 } else { -2 };
        let mut histories = Vec::new();
        for s0 in 0..2_usize {
            for a1 in 0..2_usize {
                let n_one = 20 * P_L1[s0][a1];
                for l in 0..2_usize {
                    let n_l = if l == 1 { n_one } else { 200 - n_one };
                    for a2 in 0..2_usize {
                        let n_cell = n_l / 2;
                        let ones = n_cell / 10 * (M10[s0][a1][l][a2] + shift) as u64;
                        for k in 0..n_cell {
                            histories.push(SequenceHistory::two_step(
                                histories.len() as u64,
                                s0 as u32,
                                a1 as u32,
                                l as u32,
                                a2 as u32,
                                if k < ones { 1.0 } else { 0.0 },
                            ));
                        }
                    }
                }
            }
        }
        units.push(UnitHistories { unit_id: unit as u64, histories });
    }
    TemporalUnitPanel::new("initial-state-panel", Some(units)).unwrap()
}

fn law(population: InitialStatePopulation, snapshot: &str, p1: f64) -> InitialStateLaw {
    InitialStateLaw::new(population, snapshot, vec![(0, 1.0 - p1), (1, p1)]).unwrap()
}

fn target_query(p1: f64) -> MarginalizedQuery {
    let law = law(InitialStatePopulation::Target, "target-state", p1);
    MarginalizedQuery::new(SEQUENCE, InitialStateSpec::Law(law)).unwrap()
}

#[test]
fn initial_state_sum_equals_the_hand_enumerated_target_sum() {
    let p = panel();
    let result = target_query(0.7).effect(&p).unwrap();
    let hand = 0.3 * 0.33 + 0.7 * 0.46;
    let enumerated = 0.3 * truth_given_state(0) + 0.7 * truth_given_state(1);
    assert!((hand - 0.421_f64).abs() < 1e-12 && (enumerated - 0.421_f64).abs() < 1e-12);
    assert!((result.value - 0.421).abs() < 1e-12, "{}", result.value);
    assert_eq!(result.contributions.len(), 2);
    for (contribution, (s0, mass, response)) in
        result.contributions.iter().zip([(0_u32, 0.3, 0.33), (1, 0.7, 0.46)])
    {
        assert_eq!(contribution.s0, s0);
        assert!((contribution.mass - mass).abs() < 1e-12);
        assert!((contribution.response - response).abs() < 1e-12);
    }
    assert_eq!(result.state_snapshot_id, "target-state");
    assert_eq!(result.panel_snapshot_id, "initial-state-panel");
    assert_eq!(result.inference_claim, "point_only");
    assert_eq!(result.sequence, SEQUENCE);
}

