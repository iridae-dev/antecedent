//! Engineering tests of the surface `graphless_randomized_cuped_known_truth.rs` covers. `graphless_randomized_cuped_known_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_estimate::randomized_scores::cuped_ht_effect;

fn close(got: f64, want: f64, tol: f64, what: &str) {
    assert!((got - want).abs() <= tol * (1.0 + want.abs()), "{what}: got {got}, want {want}");
}

#[test]
fn cuped_ht_contrast_slope_and_standard_error_match_the_closed_form() {
    let assignment = [true, false, true, false, true, false, true, false];
    let covariate = [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]; // same distribution in both arms
    let outcome: Vec<f64> =
        assignment.iter().zip(&covariate).map(|(&a, &x)| 2.0 * f64::from(a) + 3.0 * x).collect();
    let got = cuped_ht_effect(&outcome, &covariate, &assignment, &[0.5]).unwrap();

    // Slope: pooled Cov(y, x) / Var(x) = 3, since a is uncorrelated with x.
    close(got.beta, 3.0, 1e-12, "pooled slope");
    // Adjusted outcome 2a + 3 mean(x) = 2a + 7.5: treated 9.5, control 7.5. Scores are
    // 9.5 / 0.5 = 19 and -7.5 / 0.5 = -15 and the contrast is (4 * 19 - 4 * 15) / 8 = 2.
    close(got.effect, 2.0, 1e-12, "adjusted contrast equals the planted effect");
    // Variance of the mean score: sum (score - 2)^2 / (n (n - 1)) = 8 * 17^2 / 56 = 289 / 7.
    close(got.standard_error, (289.0_f64 / 7.0).sqrt(), 1e-12, "score standard error");

    // The same quantities from the definitions with unbalanced, non-constant propensities.
    let outcome2 = [1.0, 4.0, 2.5, 3.0, 7.0, 2.0, 5.5, 0.5];
    let covariate2 = [0.5, 2.0, 1.0, 3.5, 4.0, 1.5, 2.5, 0.0];
    let assignment2 = [true, false, true, true, false, false, true, false];
    let p = [0.5, 0.4, 0.6, 0.5, 0.3, 0.5, 0.45, 0.55];
    let n = 8.0;
    let (my, mx) = (outcome2.iter().sum::<f64>() / n, covariate2.iter().sum::<f64>() / n);
    let beta = outcome2.iter().zip(&covariate2).map(|(y, x)| (y - my) * (x - mx)).sum::<f64>()
        / covariate2.iter().map(|x| (x - mx).powi(2)).sum::<f64>();
    let scores: Vec<f64> = (0..8)
        .map(|i| {
            let adjusted = outcome2[i] - beta * (covariate2[i] - mx);
            if assignment2[i] { adjusted / p[i] } else { -adjusted / (1.0 - p[i]) }
        })
        .collect();
    let effect = scores.iter().sum::<f64>() / n;
    let variance = scores.iter().map(|s| (s - effect).powi(2)).sum::<f64>() / (n * (n - 1.0));
    let got = cuped_ht_effect(&outcome2, &covariate2, &assignment2, &p).unwrap();
    close(got.beta, beta, 1e-12, "slope");
    close(got.effect, effect, 1e-12, "contrast");
    close(got.standard_error, variance.sqrt(), 1e-12, "standard error");
}

