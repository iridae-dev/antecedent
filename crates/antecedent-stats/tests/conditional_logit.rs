//! Conditional logit: closed-form maxima, invariances, derivative checks, the cluster sandwich,
//! varying set sizes and every refusal.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_stats::{
    ConditionalLogitDesign, ConditionalLogitFit, ConditionalLogitOptions, fit_conditional_logit,
};

/// Owned choice data: row-major features, set boundaries, chosen indices and cluster labels.
#[derive(Clone, Debug)]
struct Data {
    features: Vec<f64>,
    p: usize,
    starts: Vec<usize>,
    chosen: Vec<usize>,
    clusters: Option<Vec<u32>>,
}

impl Data {
    fn design(&self) -> ConditionalLogitDesign<'_> {
        ConditionalLogitDesign {
            features: &self.features,
            n_features: self.p,
            set_starts: &self.starts,
            chosen: &self.chosen,
            clusters: self.clusters.as_deref(),
        }
    }

    fn from_sets(p: usize, sets: &[(Vec<Vec<f64>>, usize)], clusters: Option<Vec<u32>>) -> Self {
        let mut features = Vec::new();
        let mut starts = vec![0];
        let mut chosen = Vec::new();
        for (rows, c) in sets {
            for row in rows {
                features.extend_from_slice(row);
            }
            starts.push(starts.last().copied().unwrap() + rows.len());
            chosen.push(*c);
        }
        Self { features, p, starts, chosen, clusters }
    }

}

fn fit(data: &Data) -> ConditionalLogitFit {
    fit_conditional_logit(&data.design(), ConditionalLogitOptions::default())
        .unwrap_or_else(|e| panic!("fit refused: {e}"))
}

fn close(got: f64, want: f64, tol: f64) -> bool {
    (got - want).abs() <= tol * want.abs().max(1.0)
}

/// Two options per set with feature values `base` and `base + d`; option 1 is chosen in `a`
/// sets and option 0 in `b` sets.
fn binary(a: usize, b: usize, base: f64, d: f64, clusters: Option<Vec<u32>>) -> Data {
    let mut sets = Vec::new();
    for _ in 0..a {
        sets.push((vec![vec![base], vec![base + d]], 1));
    }
    for _ in 0..b {
        sets.push((vec![vec![base], vec![base + d]], 0));
    }
    Data::from_sets(1, &sets, clusters)
}

#[test]
fn two_options_one_feature_has_the_closed_form_maximum() {
    // With two options the model is a logistic regression through the origin on the feature
    // difference d: P(option 1) = 1 / (1 + exp(-beta d)). With a choices of option 1 among n
    // the maximum is p = a / n, beta = ln(a / b) / d, and the information is n p (1 - p) d^2.
    let (a, b, d) = (6, 2, 0.5);
    let data = binary(a, b, 1.0, d, None);
    let fit = fit(&data);
    let n = (a + b) as f64;
    let p = a as f64 / n;
    let beta = (a as f64 / b as f64).ln() / d;
    assert!(close(fit.coefficients[0], beta, 1e-10), "{:?}", fit.coefficients);
    let ll = a as f64 * p.ln() + b as f64 * (1.0 - p).ln();
    assert!(close(fit.log_likelihood, ll, 1e-12));
    assert!(close(fit.null_log_likelihood, -n * 2.0_f64.ln(), 1e-15));
    let info = n * p * (1.0 - p) * d * d;
    assert!(close(fit.information[0], info, 1e-10));
    assert!(close(fit.covariance[0], 1.0 / info, 1e-10));
    assert!(fit.cluster_covariance.is_none());
    assert!(fit.iterations > 0);
    assert!(fit.gradient_norm <= 1e-12 * n * d);
}

#[test]
fn cluster_sandwich_matches_the_hand_formula_in_the_two_option_case() {
    // Sets 0..6 choose option 1 (score (1 - p) d), sets 6..8 choose option 0 (score -p d).
    let (a, b, d) = (6, 2, 0.5);
    let n = (a + b) as f64;
    let p = a as f64 / n;
    let info = n * p * (1.0 - p) * d * d;
    let s1 = (1.0 - p) * d;
    let s0 = -p * d;

    // Every set its own cluster: the meat a s1^2 + b s0^2 equals the information, so the
    // sandwich equals the model covariance times the finite-cluster correction 8 / 7.
    let own = fit(&binary(a, b, 0.25, d, Some((0..8).collect())));
    let meat = a as f64 * s1 * s1 + b as f64 * s0 * s0;
    assert!(close(meat, info, 1e-14));
    let sandwich = own.cluster_covariance.unwrap();
    assert!(close(sandwich[0], 8.0 / 7.0 * meat / (info * info), 1e-10));
    assert!(close(sandwich[0], 8.0 / 7.0 * own.covariance[0], 1e-10));

    // Repeated clusters: {0, 6}, {1, 7}, {2, 3}, {4, 5}; four clusters, correction 4 / 3.
    let paired = fit(&binary(a, b, 0.25, d, Some(vec![0, 1, 2, 2, 3, 3, 0, 1])));
    let sums = [s1 + s0, s1 + s0, 2.0 * s1, 2.0 * s1];
    let meat: f64 = sums.iter().map(|s| s * s).sum();
    let sandwich = paired.cluster_covariance.unwrap();
    assert!(close(sandwich[0], 4.0 / 3.0 * meat / (info * info), 1e-10));
    assert!((sandwich[0] - paired.covariance[0]).abs() > 0.1 * paired.covariance[0]);
}

