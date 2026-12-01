//! Linear programs with hand-derivable answers, degenerate and cycling-prone programs,
//! certificates rechecked by the verifier, vertex enumeration and conflicting constraint groups.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_stats::linear_program::{
    ConstraintSense, LinearConstraint, LinearProgram, LpOptions,
    LpOutcome, LpSolution, maximize, solve,
};

const INF: f64 = f64::INFINITY;

fn le(coefficients: &[f64], rhs: f64) -> LinearConstraint {
    LinearConstraint { coefficients: coefficients.to_vec(), sense: ConstraintSense::AtMost, rhs }
}

fn program(
    objective: &[f64],
    constraints: Vec<LinearConstraint>,
    lower: &[f64],
    upper: &[f64],
) -> LinearProgram {
    LinearProgram {
        objective: objective.to_vec(),
        constraints,
        lower: lower.to_vec(),
        upper: upper.to_vec(),
    }
}

fn close(got: f64, want: f64, what: &str) {
    assert!((got - want).abs() <= 1e-9 * (1.0 + want.abs()), "{what}: got {got}, want {want}");
}

fn optimal(outcome: LpOutcome) -> LpSolution {
    match outcome {
        LpOutcome::Optimal(solution) => solution,
        other => panic!("expected an optimum, got {other:?}"),
    }
}

fn options() -> LpOptions {
    LpOptions::default()
}

fn production() -> LinearProgram {
    // max 3x + 5y, x <= 4, 2y <= 12, 3x + 2y <= 18, x, y >= 0: optimum 36 at (2, 6).
    program(
        &[-3.0, -5.0],
        vec![le(&[1.0, 0.0], 4.0), le(&[0.0, 2.0], 12.0), le(&[3.0, 2.0], 18.0)],
        &[0.0, 0.0],
        &[INF, INF],
    )
}

#[test]
fn textbook_production_program_has_its_known_optimum_and_active_set() {
    let solution = optimal(solve(&production(), options()).unwrap());
    close(solution.objective, -36.0, "objective");
    close(solution.x[0], 2.0, "x");
    close(solution.x[1], 6.0, "y");
    assert_eq!(solution.active, vec![1, 2]);

    let mut positive = production();
    positive.objective = vec![3.0, 5.0];
    let maximum = optimal(maximize(&positive, options()).unwrap());
    close(maximum.objective, 36.0, "maximum");
}

