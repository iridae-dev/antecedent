//! Engineering tests of the surface `factorial_ipw_known_truth.rs` covers. `factorial_ipw_known_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::prelude::ExecutionContext;
use antecedent::{EstimatorId, RandomizedEffectEstimate, RandomizedEffectQuery, Study};
use antecedent_core::{RandomizationDesign, VariableId};
use antecedent_data::TabularData;

fn labels(prefix: &str, n: usize) -> Vec<Arc<str>> {
    (0..n).map(|i| Arc::<str>::from(format!("{prefix}-{i}"))).collect()
}

fn run_factorial(y: &[f64], cells: &[usize], rows: &[Vec<f64>]) -> RandomizedEffectEstimate {
    let n = y.len();
    let query = RandomizedEffectQuery::with_design(
        RandomizationDesign::MultiArm {
            assignment: Arc::from(cells.to_vec()),
            probabilities: rows.to_vec().into(),
            arms: ["a0b0", "a0b1", "a1b0", "a1b1"].map(Arc::<str>::from).into(),
        },
        VariableId::from_raw(0),
        cells.iter().map(|cell| *cell != 0).collect::<Vec<_>>(),
        (0..n).map(|i| rows[i][cells[i]]).collect::<Vec<_>>(),
        labels("unit", n),
        labels("row", n),
        ("a0b0", "a0b1"),
    );
    let data = TabularData::from_f64_columns([("outcome", y)]).unwrap();
    Study::tabular(data)
        .query(query)
        .estimator(EstimatorId::RandomizedFactorialBernoulliHt)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(5))
        .unwrap()
        .into_randomized_effect()
        .unwrap()
}

#[test]
fn factorial_route_matches_the_hand_computed_cells_and_contrasts() {
    // Two rows per cell, both factors at one half, so every cell probability is 1/4 and each
    // observed row contributes 4y to its cell sum. Cell sums 16, 16, 16, 48 over n = 8 give
    // means 2, 2, 2, 6; the main effects are 2 and 2 and the interaction 4. Each cell variance
    // is (1/64)(3/4)(16) sum y^2: 15/8, 3/2, 3 and 111/8, so both main-effect bounds are their
    // sum 81/4 and the interaction bound is 81.
    let cells = [0, 0, 1, 1, 2, 2, 3, 3];
    let y = [1.0, 3.0, 2.0, 2.0, 4.0, 0.0, 5.0, 7.0];
    let rows = vec![vec![0.25; 4]; 8];
    let fit = run_factorial(&y, &cells, &rows);
    let means: Vec<f64> = fit.multi_arm_values.iter().map(|(_, mean, _, _)| *mean).collect();
    let variances: Vec<f64> =
        fit.multi_arm_values.iter().map(|(_, _, variance, _)| *variance).collect();
    antecedent_test_support::assert_all_bits_eq(&means, &[2.0, 2.0, 2.0, 6.0]);
    antecedent_test_support::assert_all_bits_eq(&variances, &[1.875, 1.5, 3.0, 13.875]);
    antecedent_test_support::assert_bits_eq(fit.effect, 2.0);
    assert_eq!(fit.second_factor_effect.map(f64::to_bits), Some(2.0_f64.to_bits()));
    assert_eq!(fit.factorial_interaction.map(f64::to_bits), Some(4.0_f64.to_bits()));
    antecedent_test_support::assert_bits_eq(fit.variance_upper_bound, 20.25);
    assert_eq!(fit.second_factor_variance.map(f64::to_bits), Some(20.25_f64.to_bits()));
    assert_eq!(fit.factorial_interaction_variance.map(f64::to_bits), Some(81.0_f64.to_bits()));
    assert_eq!((fit.control_units, fit.treatment_units), (4, 4));
    assert!(fit.interval_95.is_none(), "two rows per cell publish no interval");
}
