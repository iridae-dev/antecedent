//! Estimators for adaptively collected data: values against independent
//! oracles, typed refusals, closed guarantee routes and cancellation.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;
use antecedent_estimate::adaptive_inference::{
    Estimand, OutcomeModelPrior, WeightScheme, WeightedHistory, WeightedOptions,
    adaptively_weighted_estimate,
};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: expected {expected}, got {actual} (tolerance {tolerance})"
    );
}

#[test]
fn a_subject_size_multiplier_reweights_the_scores() {
    let assigned = [0_usize, 1, 0, 1];
    let probabilities = [0.5; 8];
    let outcomes = [0.0, 1.0, 0.0, 1.0];
    let multiplier = [1.0, 3.0, 1.0, 1.0];
    let base = WeightedHistory {
        arms: 2,
        assigned: &assigned,
        probabilities: &probabilities,
        outcomes: &outcomes,
        multiplier: None,
    };
    let weighted = WeightedHistory { multiplier: Some(&multiplier), ..base };
    let options = WeightedOptions {
        scheme: WeightScheme::Uniform,
        prior: OutcomeModelPrior { mean: 0.5, strength: 1.0 },
        probability_floor: 0.1,
    };
    let estimand = Estimand::ArmMean(1);
    let plain = adaptively_weighted_estimate(&base, estimand, &options, &ctx()).unwrap();
    let sized = adaptively_weighted_estimate(&weighted, estimand, &options, &ctx()).unwrap();
    assert!((plain.estimate - sized.estimate).abs() > 1e-6);
    // Hand calculation (the same augmented scores as the hand-checked sibling above): arm-1
    // scores 0.5, 1.5, 0.75, 1.25 under the prior-shrunk running mean, so the uniform estimate
    // is 4 / 4 = 1 and the measurement-weighted one (0.5 + 3 * 1.5 + 0.75 + 1.25) / 6 = 7 / 6.
    close(plain.estimate, 1.0, 1e-12, "uniform subject mean");
    close(sized.estimate, 7.0 / 6.0, 1e-12, "measurement-weighted subject mean");
    assert!(sized.effective_units < plain.effective_units);
    let bad = [1.0, 0.0, 1.0, 1.0];
    let refused = adaptively_weighted_estimate(
        &WeightedHistory { multiplier: Some(&bad), ..base },
        estimand,
        &options,
        &ctx(),
    );
    assert_eq!(
        refused.unwrap_err().detail,
        antecedent_core::reason_details::adaptive_inference::INPUT_INVALID
    );
}
