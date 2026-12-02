//! Estimator validity: for every coordinate with a compile recipe, the estimators whose declared
//! target covers it (declarative, nothing executes) are exactly the estimators its recipe admits.
//! The admitted estimators of every coordinate are the generated recipe inventory
//! (`assurance/support/generated/matrix_recipes.toml`).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::strategy_table::{EstimatorId, estimator_targets_cell};
use antecedent::support::{axis_product, cell_coordinate, recipe};

#[test]
fn the_recipe_admits_exactly_the_estimators_whose_declared_target_covers_the_coordinate() {
    let mut recipes = 0_usize;
    for cell in axis_product() {
        let Ok(found) = recipe(cell) else { continue };
        let mut valid: Vec<&'static str> = EstimatorId::ALL
            .iter()
            .filter(|estimator| estimator_targets_cell(cell, **estimator).is_ok())
            .map(EstimatorId::as_str)
            .collect();
        valid.sort_unstable();
        let mut admitted: Vec<&'static str> =
            found.estimators().iter().map(EstimatorId::as_str).collect();
        admitted.sort_unstable();
        assert_eq!(
            valid,
            admitted,
            "{}: the recipe admits other estimators than target it",
            cell_coordinate(cell)
        );
        recipes += 1;
    }
    assert!(recipes > 0, "no coordinate has a compile recipe");
}
