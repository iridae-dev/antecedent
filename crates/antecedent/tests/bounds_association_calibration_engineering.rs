//! Engineering tests of the surface `bounds_association_calibration.rs` covers. `bounds_association_calibration.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    reason = "row indices and counts convert exactly at these sizes"
)]

mod common;

// ------------------------------------------------------------------ bounds

/// Population shares of the always-takers, never-takers and compliers.
const TYPE_SHARE: [f64; 3] = [0.2, 0.3, 0.5];
/// `P(Y(1) = 1)` within each type.
const OUTCOME_UNDER_TREATMENT: [f64; 3] = [0.7, 0.4, 0.8];
/// `P(Y(0) = 1)` within each type.
const OUTCOME_UNDER_CONTROL: [f64; 3] = [0.5, 0.3, 0.4];

/// Treatment taken by a type (0 always, 1 never, 2 complier) under instrument value `z`.
fn treatment_of(kind: usize, z: usize) -> usize {
    match kind {
        0 => 1,
        1 => 0,
        _ => z,
    }
}

/// The exact observed law `P(Y=y, D=d | Z=z)` of the mixture; cells within an arm are ordered
/// `(0,0), (1,0), (0,1), (1,1)` as `(y, d)`.
fn response_type_mixture_population_law() -> [[f64; 4]; 2] {
    let mut cells = [[0.0; 4]; 2];
    for z in 0..2 {
        for kind in 0..3 {
            let d = treatment_of(kind, z);
            let p1 =
                if d == 1 { OUTCOME_UNDER_TREATMENT[kind] } else { OUTCOME_UNDER_CONTROL[kind] };
            cells[z][1 + 2 * d] += TYPE_SHARE[kind] * p1;
            cells[z][2 * d] += TYPE_SHARE[kind] * (1.0 - p1);
        }
    }
    cells
}

/// Lower Balke-Pearl bound of `E[Y(1) - Y(0)]` from the observed law, in closed form.
fn balke_pearl_lower(cells: &[[f64; 4]; 2]) -> f64 {
    let p = |y: usize, d: usize, z: usize| cells[z][y + 2 * d];
    [
        p(1, 1, 1) + p(0, 0, 0) - 1.0,
        p(1, 1, 0) + p(0, 0, 1) - 1.0,
        p(1, 1, 0) - p(1, 1, 1) - p(1, 0, 1) - p(0, 1, 0) - p(1, 0, 0),
        p(1, 1, 1) - p(1, 1, 0) - p(1, 0, 0) - p(0, 1, 1) - p(1, 0, 1),
        -p(0, 1, 1) - p(1, 0, 1),
        -p(0, 1, 0) - p(1, 0, 0),
        p(0, 0, 1) - p(0, 1, 1) - p(1, 0, 1) - p(0, 1, 0) - p(0, 0, 0),
        p(0, 0, 0) - p(0, 1, 0) - p(1, 0, 0) - p(0, 1, 1) - p(0, 0, 1),
    ]
    .into_iter()
    .fold(f64::NEG_INFINITY, f64::max)
}

/// The true sharp lower and upper bounds of the average effect on the population law. The
/// upper bound is the negated lower bound of the law with the outcome relabelled.
fn true_effect_bounds() -> (f64, f64) {
    let law = response_type_mixture_population_law();
    let mut flipped = [[0.0; 4]; 2];
    for z in 0..2 {
        for d in 0..2 {
            for y in 0..2 {
                flipped[z][(1 - y) + 2 * d] = law[z][y + 2 * d];
            }
        }
    }
    (balke_pearl_lower(&law), -balke_pearl_lower(&flipped))
}

#[test]
fn the_population_bounds_are_the_sharp_set_of_the_mixture() {
    // The sharp endpoints of this law (the optima of the linear program over the 16 response
    // types, which the closed form reproduces) and the average effect of the mixture inside them.
    let (lower, upper) = true_effect_bounds();
    assert!((lower - 0.05).abs() < 1e-12 && (upper - 0.55).abs() < 1e-12, "{lower}, {upper}");
    let truth: f64 = (0..3)
        .map(|k| TYPE_SHARE[k] * (OUTCOME_UNDER_TREATMENT[k] - OUTCOME_UNDER_CONTROL[k]))
        .sum();
    assert!(lower < truth && truth < upper);
}

// ------------------------------------------------------------- association

