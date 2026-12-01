//! The compiled fixed-shift MNAR candidate, through `Study::prepare_mnar_fixed_shift` and its
//! measured interval, against the independent reference derivation of the kernel check.
//!
//! Each arm contributes its observed mean, moved by `(1 - pi) * shift` for the treated arm (`pi`
//! the arm's observed share), and the variance `shift^2 pi (1 - pi) / n + s^2 / n_obs`, `s^2` the
//! sample variance of its observed outcomes. The point is the treated-minus-control difference,
//! its standard error the root of the summed variances, and the reported interval the normal
//! interval `point -/+ 1.959964 se`. Designs are balanced and unbalanced, at declared shifts on
//! both sides of zero.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::cast_precision_loss, reason = "small counts convert exactly")]

use antecedent::Study;
use antecedent_core::ExecutionContext;
use antecedent_core::mnar_fixed_shift::{FixedShiftSource, SamplingPremise, SourceRow};

const UNIT: &str = "mnar_fixed_shift.compiled_candidate";
/// The 97.5% point of the standard normal law.
const Z: f64 = 1.959_963_984_540_054;

/// Control arm `(assigned, observed)` then treated arm, outcomes `((7 i) mod 11) / 3 + treated`.
fn rows(control: (usize, usize), treated: (usize, usize)) -> Vec<SourceRow> {
    let arm = |first: u64, is_treated: bool, (assigned, observed): (usize, usize)| {
        (0..assigned)
            .map(move |i| SourceRow {
                subject_id: first + i as u64,
                treated: is_treated,
                outcome: (i < observed).then(|| {
                    f64::from(u32::try_from((i * 7) % 11).unwrap()) / 3.0
                        + f64::from(u8::from(is_treated))
                }),
            })
            .collect::<Vec<_>>()
    };
    let mut rows = arm(0, false, control);
    rows.extend(arm(100_000, true, treated));
    rows
}

fn build(shift: f64, rows: Vec<SourceRow>) -> FixedShiftSource {
    FixedShiftSource::new(
        "facade_truth".into(),
        0,
        1,
        SamplingPremise::IndependentRandomizedArms,
        shift,
        rows,
    )
    .unwrap()
}

/// The reference derivation: `(point, standard error)`.
fn reference(rows: &[SourceRow], shift: f64) -> (f64, f64) {
    let arm = |treated: bool, shift: f64| {
        let assigned = rows.iter().filter(|r| r.treated == treated).count() as f64;
        let y: Vec<f64> =
            rows.iter().filter(|r| r.treated == treated).filter_map(|r| r.outcome).collect();
        let n_obs = y.len() as f64;
        let mean = y.iter().sum::<f64>() / n_obs;
        let var = y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n_obs - 1.0);
        let pi = n_obs / assigned;
        (mean + (1.0 - pi) * shift, shift * shift * pi * (1.0 - pi) / assigned + var / n_obs)
    };
    let (t, tv) = arm(true, shift);
    let (c, cv) = arm(false, 0.0);
    (t - c, (tv + cv).sqrt())
}

#[test]
fn the_measured_interval_matches_the_reference_derivation_across_designs_and_shifts() {
    let ctx = ExecutionContext::for_tests(5);
    for design in [rows((30, 24), (40, 28)), rows((15, 8), (35, 18)), rows((40, 40), (60, 59))] {
        let scale = build(0.0, design.clone()).pooled_outcome_sd();
        for multiple in [-1.9, -0.4, 0.3, 1.0, 2.0] {
            let shift = multiple * scale;
            let prepared = Study::prepare_mnar_fixed_shift(build(shift, design.clone()), &ctx)
                .expect("the declared-shift source compiles");
            let support = prepared.plan_view().unit_support().expect("bound to a unit");
            assert_eq!(support.unit(), UNIT);
            let measured = prepared.measured_interval(&ctx).expect("the interval is reported");
            let scalars = &measured.report().scalars;
            assert_eq!(scalars.len(), 1, "one declared-shift effect");
            let scalar = &scalars[0];
            let (point, se) = reference(&design, shift);
            assert!(se > 0.0);
            assert!((scalar.point - point).abs() < 1e-9, "point {} vs {point}", scalar.point);
            assert!((scalar.lower - (point - Z * se)).abs() < 1e-9, "lower {}", scalar.lower);
            assert!((scalar.upper - (point + Z * se)).abs() < 1e-9, "upper {}", scalar.upper);
        }
    }
    antecedent::evidence_unit!("capability", UNIT);
}
