//! Independent oracles for summary-data synthesis: hand-calculated pooling,
//! DerSimonian-Laird on a worked example, REML against a likelihood grid,
//! hierarchical borrowing against numerical integration, and the dependence
//! envelope against a brute-force correlation grid.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_stats::synthesis::{
    MeanPrior, TauPrior,
    fixed_effect_gls, fixed_effect_inverse_variance, hierarchical_normal_borrowing,
    pooled_dependence_envelope, random_effects_dersimonian_laird, random_effects_reml,
};

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: expected {expected}, got {actual} (tolerance {tolerance})"
    );
}

/// Gaussian elimination with partial pivoting: solves `a x = b` (row-major
/// `k x k`). Deliberately unrelated to the library's Cholesky path.
fn solve_dense(a: &[f64], b: &[f64], k: usize) -> Vec<f64> {
    let mut m: Vec<Vec<f64>> = (0..k)
        .map(|i| {
            let mut row = a[i * k..(i + 1) * k].to_vec();
            row.push(b[i]);
            row
        })
        .collect();
    for col in 0..k {
        let pivot =
            (col..k).max_by(|&i, &j| m[i][col].abs().total_cmp(&m[j][col].abs())).expect("pivot");
        m.swap(col, pivot);
        for row in (col + 1)..k {
            let factor = m[row][col] / m[col][col];
            for c in col..=k {
                let value = m[col][c];
                m[row][c] -= factor * value;
            }
        }
    }
    let mut x = vec![0.0; k];
    for i in (0..k).rev() {
        let mut sum = m[i][k];
        for (j, &xj) in x.iter().enumerate().take(k).skip(i + 1) {
            sum -= m[i][j] * xj;
        }
        x[i] = sum / m[i][i];
    }
    x
}

/// Brute-force GLS for an equicorrelated covariance: `(estimate, variance)`.
fn brute_force_gls(y: &[f64], s: &[f64], rho: f64) -> (f64, f64) {
    let k = y.len();
    let mut cov = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            cov[i * k + j] = if i == j { s[i] * s[i] } else { rho * s[i] * s[j] };
        }
    }
    let ones = vec![1.0; k];
    let x = solve_dense(&cov, &ones, k);
    let denominator: f64 = x.iter().sum();
    let estimate: f64 = x.iter().zip(y).map(|(w, v)| w * v).sum::<f64>() / denominator;
    (estimate, 1.0 / denominator)
}

// -- fixed effect --------------------------------------------------------------------------

/// Q = sum w (y - mu)^2 = 1 * 0.4^2 + (1/4) * 1.6^2 = 0.16 + 0.64 = 0.8, df = 1.
#[test]
fn inverse_variance_pooling_and_q_match_hand_values() {
    let fit = fixed_effect_inverse_variance(&[1.0, 3.0], &[1.0, 4.0]).expect("pool");
    close(fit.estimate, 1.4, 1e-12, "estimate");
    close(fit.variance, 0.8, 1e-12, "variance");
    close(fit.heterogeneity_q, 0.8, 1e-12, "Q");
    assert_eq!(fit.degrees_of_freedom, 1);
    let diagonal = fixed_effect_gls(&[1.0, 3.0], &[1.0, 0.0, 0.0, 4.0]).expect("diagonal GLS");
    close(diagonal.estimate, fit.estimate, 1e-12, "GLS diagonal estimate");
    close(diagonal.heterogeneity_q, 0.8, 1e-12, "GLS diagonal Q");
}

// -- random effects ------------------------------------------------------------------------

/// For k = 2 the restricted likelihood depends on u = v1 + v2 + 2 tau^2 only through
/// log u + d^2/u, minimised at u = d^2, so tau^2 = (d^2 - (v1 + v2)) / 2; the method of
/// moments gives the same number: y = (0, 3), v = (1, 1): (9 - 2)/2 = 7/2.
#[test]
fn two_study_reml_and_moments_agree_with_the_closed_form() {
    let y = [0.0, 3.0];
    let v = [1.0, 1.0];
    let reml = random_effects_reml(&y, &v).expect("fit");
    let dl = random_effects_dersimonian_laird(&y, &v).expect("fit");
    close(reml.tau_squared, 3.5, 1e-10, "REML tau^2");
    close(dl.tau_squared, 3.5, 1e-12, "DL tau^2");
    // equal variances: the pooled mean is the midpoint for any tau^2
    close(reml.estimate, 1.5, 1e-12, "estimate");
    // variance = 1 / (2 / (1 + 3.5)) = 9/4
    close(reml.variance, 2.25, 1e-9, "variance");
}

/// k = 3 REML against a brute-force maximisation of the restricted log-likelihood
/// `-1/2 [sum log(v + t) + log W + sum w (y - mu)^2]` on a fine grid (step 1e-4).
#[test]
fn reml_matches_a_likelihood_grid() {
    let y = [0.0, 2.0, 6.0];
    let v = [1.0, 2.0, 4.0];
    let log_likelihood = |t: f64| {
        let w: Vec<f64> = v.iter().map(|a| 1.0 / (a + t)).collect();
        let total: f64 = w.iter().sum();
        let mu: f64 = w.iter().zip(&y).map(|(a, b)| a * b).sum::<f64>() / total;
        -0.5 * (v.iter().map(|a| (a + t).ln()).sum::<f64>()
            + total.ln()
            + w.iter().zip(&y).map(|(a, b)| a * (b - mu) * (b - mu)).sum::<f64>())
    };
    let mut best = (0.0, f64::NEG_INFINITY);
    for step in 0..=300_000 {
        let t = f64::from(step) * 1e-4;
        let value = log_likelihood(t);
        if value > best.1 {
            best = (t, value);
        }
    }
    let fit = random_effects_reml(&y, &v).expect("fit");
    close(fit.tau_squared, best.0, 2e-4, "REML tau^2 vs grid");
    // independent value from a separate bisection of the score: 6.1442331122877
    close(fit.tau_squared, 6.144_233_112_287_695, 1e-9, "REML tau^2");
    close(fit.estimate, 2.316_509_187_449_771, 1e-9, "REML estimate");
    close(fit.variance, 2.767_495_902_004_193, 1e-9, "REML variance");
}

// -- hierarchical borrowing ----------------------------------------------------------------

/// A three-point tau prior (0, 1, 3 with probabilities 0.2, 0.5, 0.3). The posterior over
/// tau is proportional to prior x marginal likelihood, the marginal likelihood being the
/// integral of prod `N(y_i`; mu, `v_i` + tau^2) over mu (flat prior) or against N(1, 4); the
/// expected numbers come from Simpson integration with 40001 nodes over `mu_hat` +- 40 sd,
/// independent of the closed-form `log` marginal in the library.
#[test]
fn hierarchical_mixture_matches_numerical_integration() {
    let y = [0.0, 2.0, 6.0];
    let v = [1.0, 2.0, 4.0];
    let prior = TauPrior { support: vec![0.0, 1.0, 3.0], probabilities: vec![0.2, 0.5, 0.3] };

    let flat = hierarchical_normal_borrowing(&y, &v, MeanPrior::Flat, &prior).expect("fit");
    let flat_post = [0.086_654_132_365_457_08, 0.452_320_524_159_984_25, 0.461_025_343_474_558_65];
    for (a, b) in flat.tau_posterior.iter().zip(flat_post) {
        close(*a, b, 1e-9, "flat tau posterior");
    }
    close(flat.mean, 2.048_310_559_640_661, 1e-9, "flat mean");
    close(flat.variance, 2.326_010_099_248_764, 1e-9, "flat variance");
    close(flat.study_means[0], 0.643_081_568_029_725_4, 1e-9, "flat study 0 mean");

    let normal = hierarchical_normal_borrowing(
        &y,
        &v,
        MeanPrior::Normal { mean: 1.0, variance: 4.0 },
        &prior,
    )
    .expect("fit");
    let normal_post = [0.105_702_436_657_962_72, 0.505_806_923_033_306_8, 0.388_490_640_308_730_43];
    for (a, b) in normal.tau_posterior.iter().zip(normal_post) {
        close(*a, b, 1e-9, "normal tau posterior");
    }
    close(normal.mean, 1.649_812_318_907_936, 1e-9, "normal mean");
    close(normal.variance, 1.207_401_505_896_837_3, 1e-9, "normal variance");
    close(normal.study_means[0], 0.629_489_188_035_437_9, 1e-9, "normal study 0 mean");
}

// -- dependence envelope -------------------------------------------------------------------

/// Compare the exact envelope with a 20001-point brute-force grid of full-matrix GLS.
/// The exact extreme is at least as extreme as any grid value and within the grid's
/// second-order resolution of the best grid value.
#[test]
fn the_envelope_agrees_with_brute_force_grids() {
    let cases: [(&[f64], &[f64], f64, f64); 4] = [
        (&[1.0, 3.0], &[1.0, 2.0], 0.2, 0.8),
        (&[0.5, -0.4, 1.7], &[0.6, 1.3, 2.2], -0.4, 0.7),
        (&[2.0, 1.0, 4.0, 0.0], &[1.0, 0.5, 1.5, 3.0], -0.3, 0.85),
        (&[2.0, 1.0, 4.0, 0.0], &[1.0, 0.5, 1.5, 3.0], 0.05, 0.95),
    ];
    for (y, s, lo, hi) in cases {
        let envelope = pooled_dependence_envelope(y, s, lo, hi).expect("envelope");
        let mut grid_est = (f64::INFINITY, f64::NEG_INFINITY);
        let mut grid_var = (f64::INFINITY, f64::NEG_INFINITY);
        let n = 20_000;
        for step in 0..=n {
            let rho = lo + (hi - lo) * f64::from(step) / f64::from(n);
            let (e, v) = brute_force_gls(y, s, rho);
            grid_est = (grid_est.0.min(e), grid_est.1.max(e));
            grid_var = (grid_var.0.min(v), grid_var.1.max(v));
        }
        let slack = 1e-6;
        assert!(envelope.estimate_min <= grid_est.0 + 1e-12);
        assert!(envelope.estimate_max >= grid_est.1 - 1e-12);
        assert!(envelope.variance_min <= grid_var.0 + 1e-12);
        assert!(envelope.variance_max >= grid_var.1 - 1e-12);
        close(envelope.estimate_min, grid_est.0, slack, "estimate min vs grid");
        close(envelope.estimate_max, grid_est.1, slack, "estimate max vs grid");
        close(envelope.variance_min, grid_var.0, slack, "variance min vs grid");
        close(envelope.variance_max, grid_var.1, slack, "variance max vs grid");
        // the reported argmax reproduces the reported extreme through the full matrix
        let (e, v) = brute_force_gls(y, s, envelope.rho_at_variance_max);
        close(v, envelope.variance_max, 1e-10, "variance at its argmax");
        let _ = e;
    }
}

