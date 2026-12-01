//! Oracles for the exact participant-aware posterior.
//!
//! The references are independent of the implementation under test: the beta-binomial mass is the
//! gamma-function form (`betaln`), the integrals are dense midpoint sums over the success
//! probability (and over the correlation when it is estimated) computed in Python with
//! numpy/scipy, and the two-arm case is an arbitrary-precision nested quadrature (mpmath, 25
//! digits). At a zero correlation the posterior is also compared with the conjugate Beta route.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::needless_range_loop,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::unreadable_literal,
    clippy::excessive_precision,
    reason = "the oracles index per-arm columns and weight counts, and the references are printed digits of an independent computation"
)]

use antecedent_stats::adaptive_inference::{
    AdaptiveInferenceError as Error, ArmEvidence, CorrelationModel,
    CorrelationPrior, ExactPosterior, PosteriorRequest,
    exact_posterior,
};

fn never() -> bool {
    false
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: expected {expected} got {actual} (tolerance {tolerance})"
    );
}

fn close_all(actual: &[f64], expected: &[f64], tolerance: f64, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        close(*a, *e, tolerance, &format!("{what}[{i}]"));
    }
}

struct Case {
    responses: u32,
    priors: Vec<(f64, f64)>,
    counts: Vec<Vec<u64>>,
}

impl Case {
    fn posterior(
        &self,
        correlation: CorrelationModel,
        margin: Option<f64>,
    ) -> Result<ExactPosterior, Error> {
        let arms: Vec<ArmEvidence<'_>> = self
            .priors
            .iter()
            .zip(&self.counts)
            .map(|(p, c)| ArmEvidence { prior_alpha: p.0, prior_beta: p.1, counts: c })
            .collect();
        exact_posterior(
            &PosteriorRequest {
                responses: self.responses,
                correlation,
                arms: &arms,
                exceedance_margin: margin,
            },
            &never,
        )
    }
}

fn three_responses() -> Case {
    Case {
        responses: 3,
        priors: vec![(1.0, 1.0), (2.0, 3.0), (1.0, 1.0)],
        counts: vec![vec![3, 5, 4, 2], vec![1, 3, 6, 6], vec![2, 2, 5, 9]],
    }
}

fn six_responses() -> Case {
    Case {
        responses: 6,
        priors: vec![(3.0, 4.0), (1.0, 1.0), (1.0, 1.0)],
        counts: vec![
            vec![2, 3, 5, 8, 9, 7, 6],
            vec![1, 2, 4, 7, 10, 9, 7],
            vec![0, 1, 3, 6, 11, 12, 7],
        ],
    }
}

#[test]
fn the_estimated_correlation_is_integrated_jointly_with_the_arm_means() {
    let case = three_responses();
    let got = case
        .posterior(
            CorrelationModel::Estimated(CorrelationPrior { alpha: 2.0, beta: 6.0 }),
            Some(0.05),
        )
        .unwrap();
    close_all(&got.mean, &[0.457_212_074_963, 0.64570832464, 0.715_712_231_232], 2e-6, "mean");
    close_all(&got.sd, &[0.0870269136015, 0.0754783178173, 0.0715557369654], 2e-6, "sd");
    close_all(
        &got.probability_best,
        &[0.00539347084645, 0.247_187_689_525, 0.747_418_839_467],
        2e-6,
        "best",
    );
    close_all(
        &got.expected_loss,
        &[0.274_162_973_384, 0.0856667237071, 0.0156628171144],
        2e-6,
        "loss",
    );
    close_all(&got.exceedance, &[0.882_986_880_044, 0.964_580_934_209], 2e-6, "exceedance");
    close(got.correlation_mean, 0.220_994_523_757, 2e-6, "correlation mean");
    close(got.correlation_sd, 0.0812951634713, 2e-6, "correlation sd");
    assert!(got.probability_error < 1e-9, "{}", got.probability_error);

    let six = six_responses()
        .posterior(
            CorrelationModel::Estimated(CorrelationPrior { alpha: 1.0, beta: 1.0 }),
            Some(0.02),
        )
        .unwrap();
    close_all(&six.mean, &[0.593_197_754_449, 0.65575372049, 0.702_162_916_005], 2e-6, "mean");
    close_all(
        &six.probability_best,
        &[0.0131855744412, 0.192_072_426_964, 0.794_741_997_287],
        2e-6,
        "best",
    );
    close_all(&six.exceedance, &[0.774_216_693_659, 0.94569006946], 2e-6, "exceedance");
    close(six.correlation_mean, 0.143_041_976_189, 2e-6, "correlation mean");
    close(six.correlation_sd, 0.0353875875276, 2e-6, "correlation sd");
    assert!(six.probability_error < 1e-9, "{}", six.probability_error);
}

