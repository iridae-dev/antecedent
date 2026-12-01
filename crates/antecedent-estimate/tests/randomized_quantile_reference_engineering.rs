//! Engineering tests of the surface `randomized_quantile_reference.rs` covers. `randomized_quantile_reference.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_estimate::randomized_quantile::{
    randomized_quantile_effect, randomized_quantile_effect_on_grid,
};

const NORMAL_975: f64 = 1.959_963_984_540_054;

fn design() -> (Vec<f64>, Vec<bool>) {
    let mut outcome: Vec<f64> = (1..=20).map(f64::from).collect();
    outcome.extend((3..=22).map(f64::from));
    let treated: Vec<bool> = (0..40).map(|row| row >= 20).collect();
    (outcome, treated)
}

fn close(got: f64, want: f64, what: &str) {
    assert!((got - want).abs() < 1e-9, "{what}: {got} vs {want}");
}

#[test]
fn declared_grid_matches_the_hand_derivation_of_value_influence_and_interval() {
    let (outcome, treated) = design();
    let grid = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0];
    let effect = randomized_quantile_effect_on_grid(&outcome, &treated, &grid, 0.5).unwrap();
    close(effect.control_quantile, 10.0, "control quantile");
    close(effect.treated_quantile, 12.0, "treated quantile");
    close(effect.difference, 2.0, "difference");
    // Siddiqui sparsity densities, not the bracket slope 1/20.
    close(effect.densities[0], 1.0 / 19.0, "control density");
    close(effect.densities[1], 1.0 / 19.0, "treated density");
    assert_eq!((effect.n_control, effect.n_treated), (20, 20));

    // The paper influence, row by row.
    for (row, value) in effect.influence.iter().enumerate() {
        let y = outcome[row];
        let want = if row < 20 {
            // Minus the control quantile influence.
            if y <= 10.0 { 19.0 } else { -19.0 }
        } else if y <= 10.0 {
            -19.0
        } else if y <= 15.0 {
            3.8
        } else {
            19.0
        };
        close(*value, want, &format!("influence of row {row}"));
    }
    assert!(effect.influence.iter().sum::<f64>().abs() < 1e-9, "the influence is centered");

    // Interval construction: se = sqrt(sum of squares / ((n - 1) n)), interval = est -/+ z * se.
    let se = (12_707.2_f64 / (39.0 * 40.0)).sqrt();
    close(effect.se, se, "standard error");
    close(effect.interval_95[0], 2.0 - NORMAL_975 * se, "interval lower end");
    close(effect.interval_95[1], 2.0 + NORMAL_975 * se, "interval upper end");
}

#[test]
fn unsupported_inputs_are_refused() {
    let (outcome, treated) = design();
    let grid = [0.0, 5.0, 10.0, 15.0];
    // The control distribution function stops at 3/4 on this grid, below the level 0.9.
    assert!(randomized_quantile_effect_on_grid(&outcome, &treated, &grid, 0.9).is_err());
    // The level must lie in (0, 1).
    assert!(randomized_quantile_effect(&outcome, &treated, 1.0).is_err());
    assert!(randomized_quantile_effect(&outcome, &treated, 0.0).is_err());
    // An arm of five rows carries no estimable distribution function.
    let mut small = vec![false; 40];
    for flag in small.iter_mut().take(5) {
        *flag = true;
    }
    assert!(randomized_quantile_effect(&outcome, &small, 0.5).is_err());
    // Misaligned and non-finite rows.
    assert!(randomized_quantile_effect(&outcome[..39], &treated, 0.5).is_err());
    let mut bad = outcome.clone();
    bad[3] = f64::NAN;
    assert!(randomized_quantile_effect(&bad, &treated, 0.5).is_err());
}
