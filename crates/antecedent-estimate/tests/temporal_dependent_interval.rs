//! Dependence-preserving interval of the finite two-step sequence.
//!
//! The truth is an enumerated two-step dynamic SCM written out below: a pre-action
//! state `s0`, a first action `a1` randomized given `s0`, a step-2 covariate `l`
//! drawn from `P(l = 1 | s0, a1)`, a second action `a2` randomized given the
//! history, and a binary outcome with mean `m(s0, a1, l, a2)`. The panel is an
//! exact-count one: every unit holds all four `(s0, a1)` blocks in the SCM's
//! proportions, and a unit-level effect shifts every cell mean by plus or minus
//! 0.2 (equal numbers of each sign), so units are strongly dependent and the
//! population mean is exactly the SCM's.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "enumerated binary SCM fixtures use bounded nonnegative counts and indices"
)]

use antecedent_core::ExecutionContext;
use antecedent_estimate::temporal_dependent_interval::{
    DependentIntervalConfig, INTERVAL_CLAIM,
    SequenceHistory, TemporalUnitPanel, UnitHistories, dependent_unit_interval,
    interval_calibration_status,
};
use antecedent_estimate::temporal_initial_state::{
    FixedStateQuery, InitialStateLaw, InitialStatePopulation, InitialStateSpec, MarginalizedQuery,
};

/// `P(l = 1 | s0, a1)` in tenths, indexed `[s0][a1]`.
const P_L1: [[u64; 2]; 2] = [[3, 7], [2, 8]];
/// Outcome mean in tenths, indexed `[s0][a1][l][a2]`.
const M10: [[[[i64; 2]; 2]; 2]; 2] =
    [[[[3, 4], [4, 6]], [[3, 5], [5, 7]]], [[[4, 3], [7, 6]], [[6, 3], [5, 7]]]];
const SEQUENCE: [u32; 2] = [0, 0];
/// The target initial-state law: state 1 is the mode.
const TARGET: [(u32, f64); 2] = [(0, 0.3), (1, 0.7)];

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

/// Response given `s0` enumerated from the SCM tables.
fn truth_given_state(sequence: [u32; 2], s0: usize) -> f64 {
    let (a1, a2) = (sequence[0] as usize, sequence[1] as usize);
    let p1 = P_L1[s0][a1] as f64 / 10.0;
    (0..2)
        .map(|l| {
            let pl = if l == 1 { p1 } else { 1.0 - p1 };
            pl * M10[s0][a1][l][a2] as f64 / 10.0
        })
        .sum()
}

/// All histories of unit `unit` (sign of the unit effect from its parity).
fn unit_rows(unit: usize) -> Vec<(u32, u32, u32, u32, f64)> {
    let shift: i64 = if unit.is_multiple_of(2) { 2 } else { -2 };
    let mut rows = Vec::new();
    for s0 in 0..2_usize {
        for a1 in 0..2_usize {
            let n_one = 20 * P_L1[s0][a1];
            for l in 0..2_usize {
                let n_l = if l == 1 { n_one } else { 200 - n_one };
                for a2 in 0..2_usize {
                    let n_cell = n_l / 2;
                    let ones = n_cell / 10 * (M10[s0][a1][l][a2] + shift) as u64;
                    for k in 0..n_cell {
                        let y = if k < ones { 1.0 } else { 0.0 };
                        rows.push((s0 as u32, a1 as u32, l as u32, a2 as u32, y));
                    }
                }
            }
        }
    }
    rows
}

fn history(time_id: u64, row: (u32, u32, u32, u32, f64)) -> SequenceHistory {
    SequenceHistory::two_step(time_id, row.0, row.1, row.2, row.3, row.4)
}

/// Complete repeated-unit histories for the studentized SCM fixture.
fn panel(units: usize) -> TemporalUnitPanel {
    let out = (0..units)
        .map(|unit| {
            let histories = unit_rows(unit)
                .into_iter()
                .enumerate()
                .map(|(t, row)| history(t as u64, row))
                .collect();
            UnitHistories { unit_id: unit as u64, histories }
        })
        .collect();
    TemporalUnitPanel::new("dynamic-scm-panel", Some(out)).unwrap()
}

fn config(seed: u64) -> DependentIntervalConfig {
    DependentIntervalConfig { replicates: 200, seed, ..DependentIntervalConfig::default() }
}

fn target_query() -> MarginalizedQuery {
    let law = InitialStateLaw::new(InitialStatePopulation::Target, "target-state", TARGET.to_vec())
        .unwrap();
    MarginalizedQuery::new(SEQUENCE, InitialStateSpec::Law(law)).unwrap()
}

fn target_truth() -> f64 {
    TARGET.iter().map(|(s0, mass)| mass * truth_given_state(SEQUENCE, *s0 as usize)).sum()
}

#[test]
fn dynamic_scm_interval_point_equals_enumerated_truth() {
    let p = panel(30);
    assert_eq!(p.unit_count(), 30);
    assert_eq!(p.history_count(), 30 * 800);
    for (s0, hand) in [(0_u32, 0.33), (1, 0.46)] {
        let fixed = FixedStateQuery { sequence: SEQUENCE.to_vec(), s0 }.effect(&p).unwrap().value;
        assert!((fixed - truth_given_state(SEQUENCE, s0 as usize)).abs() < 1e-12);
        assert!((fixed - hand).abs() < 1e-12, "{fixed} vs hand-enumerated {hand}");
    }
    let interval = dependent_unit_interval(
        &p,
        &antecedent_estimate::temporal_dependent_interval::BalancedTemporalEstimator::Marginalized(
            target_query(),
        ),
        &config(7),
        &ctx(),
    )
    .unwrap();
    assert!((target_truth() - 0.421).abs() < 1e-12);
    assert!((interval.point - 0.421).abs() < 1e-12, "point {}", interval.point);
    assert_eq!(interval.estimand, "marginalized_initial_state");
}

#[test]
fn dynamic_scm_studentized_interval_covers_independent_truth() {
    let truth = target_truth();
    let by_unit = dependent_unit_interval(
        &panel(30),
        &antecedent_estimate::temporal_dependent_interval::BalancedTemporalEstimator::Marginalized(
            target_query(),
        ),
        &config(7),
        &ctx(),
    )
    .unwrap();

    assert_eq!(by_unit.units, 30);
    assert_eq!(by_unit.failed, 0);
    assert_eq!(by_unit.replicates.len(), 200);
    assert!((by_unit.point - truth).abs() < 1e-12);
    // Analytic direction: the unit effect moves the whole value by +-0.2, so the
    // replicate sd across 30 whole units is about 0.2 * 2 * sqrt(0.25 / 30) = 0.037
    // (95% width about 0.14).
    assert!(by_unit.width() > 0.12 && by_unit.width() < 0.16, "width {}", by_unit.width());
    assert!(by_unit.contains(truth), "[{}, {}] misses {truth}", by_unit.lower, by_unit.upper);
    assert_eq!(by_unit.claim, INTERVAL_CLAIM);
    assert_eq!(by_unit.calibration, interval_calibration_status());
    assert_eq!(by_unit.calibration, "not_measured");
    assert!((by_unit.level - 0.95).abs() < 1e-12);
}

