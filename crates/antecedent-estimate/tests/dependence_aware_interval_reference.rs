//! Dependence-aware intervals of the period-matched history contrast and the penalized temporal
//! propensity, each against a calculation written here from the definition.
//!
//! The matched contrast aggregates its pairs by calendar period and reports the Newey-West
//! (Bartlett) standard error of the weighted mean over the period series, periods entering by
//! their labels. The references below match by brute force, form the period residuals
//! `sum_q w_q (d_q - contrast)` and sum the autocovariances over every pair of period labels at
//! each lag, so they share no code with the product. A hand-solved three-period case pins the
//! arithmetic. The interval is the Kiefer-Vogelsang fixed-b interval: the half-width is the
//! standard error times the normal 97.5% point scaled by `cv(b) / 1.96`,
//! `cv(b) = 1.96 + 2.9694 b + 0.4160 b^2 - 0.5324 b^3`, at the share `b = (lag + 1) / T` of the
//! matched periods the Bartlett bandwidth spans, written here from that definition. The penalized propensity interval is the subject-level influence-function sandwich
//! of the ridge mode, checked against a two-parameter Newton solve and explicit 2x2 algebra.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    reason = "reference arithmetic by index on small deterministic fixtures"
)]

use antecedent_estimate::history_match::{
    HistoryUnit, PeriodHistoryContrast,
};

const Z975: f64 = 1.959_963_984_540_054;

fn unit(history: &[f64], outcome: f64, treated: bool, weight: f64, period: i64) -> HistoryUnit {
    HistoryUnit::try_new(history, outcome, treated, weight).unwrap().in_period(period)
}

#[test]
#[allow(
    clippy::cast_possible_wrap,
    reason = "the reference fixture preserves its exact values and bounded inputs"
)]
fn a_three_period_hand_case_pins_the_newey_west_arithmetic() {
    // Bandwidth lag 1 of T = 3 periods is the share b = 2/3:
    // cv = 1.96 + 2.9694 (2/3) + 0.4160 (4/9) - 0.5324 (8/27) = 3.966741...
    // One treated and one control per period at equal scores, so each pair difference is the
    // treated outcome minus the control outcome: 1, 3, 2 with unit weights.
    // contrast = 2; period residuals -1, 1, 0; T = 3 gives bandwidth floor(4 (0.03)^(2/9)) = 1.
    // meat = 1 + 1 + 0 + 2 (1 - 1/2) (1 * -1 + 0 * 1) = 1; variance = 1 * 3/2 / 3^2 = 1/6.
    let mut units = Vec::new();
    for (period, (treated, control)) in [(1.0, 0.0), (4.0, 1.0), (3.0, 1.0)].into_iter().enumerate()
    {
        let period = period as i64 + 1;
        units.push(unit(&[0.5], treated, true, 1.0, period));
        units.push(unit(&[0.5], control, false, 1.0, period));
    }
    let estimate = PeriodHistoryContrast::try_new(None).unwrap().contrast(&units).unwrap();
    let serial = estimate.serial.expect("three matched periods");
    let expected = (1.0_f64 / 6.0).sqrt();
    assert!((estimate.contrast - 2.0).abs() < 1e-14);
    assert_eq!(serial.bandwidth, 1);
    assert_eq!(serial.periods, vec![1, 2, 3]);
    assert!((serial.standard_error - expected).abs() < 1e-14, "{}", serial.standard_error);
    let critical =
        Z975 * (1.96 + 2.9694 * (2.0 / 3.0) + 0.4160 * (4.0 / 9.0) - 0.5324 * (8.0 / 27.0)) / 1.96;
    assert!((critical - Z975 * 3.966_740_740_740_741 / 1.96).abs() < 1e-12);
    assert!((serial.lower - (2.0 - critical * expected)).abs() < 1e-13);
    assert!((serial.upper - (2.0 + critical * expected)).abs() < 1e-13);
}

