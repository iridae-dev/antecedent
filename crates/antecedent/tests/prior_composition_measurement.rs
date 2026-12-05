//! External prior composition against the precision and count formulas.
//!
//! Gaussian: precision `1/v0 + sum alpha/v` and the precision-weighted mean.
//! Beta: `a + sum alpha k`, `b + sum alpha (n - k)`.
//! Gamma: `shape + sum alpha S`, `rate + sum alpha E`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::Study;
use antecedent_core::ExecutionContext;
use antecedent_prob::{
    BetaHyperparameters, ExternalPriorSource, ExternalPriorWeight, GammaHyperparameters,
    GaussianCoefficientPrior, PriorSet, PriorSpec,
};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn gaussian(mean: &[f64], variance: &[f64]) -> PriorSet {
    let mut prior = PriorSet::new();
    prior.push(PriorSpec::GaussianCoefficients(GaussianCoefficientPrior {
        mean: Arc::from(mean.to_vec()),
        variance: Arc::from(variance.to_vec()),
    }));
    prior
}

fn source(
    id: &str,
    mean: &[f64],
    variance: &[f64],
    alpha: f64,
    ess: Option<f64>,
) -> ExternalPriorSource {
    ExternalPriorSource {
        id: Arc::from(id),
        prior: gaussian(mean, variance),
        weight: ExternalPriorWeight::power(alpha).expect("discount"),
        ess,
    }
}

/// Precision-weighted product of `N(m0, v0)` with `N(m, v)^alpha`.
fn tempered(m0: f64, v0: f64, parts: &[(f64, f64, f64)]) -> (f64, f64) {
    let mut precision = 1.0 / v0;
    let mut weighted = m0 / v0;
    for &(mean, variance, alpha) in parts {
        precision += alpha / variance;
        weighted += alpha * mean / variance;
    }
    (weighted / precision, 1.0 / precision)
}

#[doc = "antecedent-measurement-group 2099 once"]
#[doc = "antecedent-measurement-assay capability:associational.external_prior_composition prior.external_composition.values.1 cov.prior_composition.not_applicable.frequentist.none.l95.prior_composition_matches_the_precision_and_count_updates.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn prior_composition_matches_the_precision_and_count_updates() {
    let unit = "associational.external_prior_composition";
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "prior_composition_matches_the_precision_and_count_updates",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", unit)
    .for_product("prior.external_composition.values.1");
    let construction = Construction {
        query: "PriorComposition".into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: String::new(),
        interval_method: "none".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let ctx = ExecutionContext::for_tests(1);
    let one = Study::compile_external_prior_composition(
        vec![source("a", &[2.0], &[1.0], 0.5, Some(40.0))],
        gaussian(&[0.0], &[4.0]),
        &ctx,
    )
    .expect("one-source program")
    .compose(&ctx)
    .expect("one-source composition");
    let one_coef = one.prior.gaussian_coefficients().expect("gaussian");
    let two = Study::compile_external_prior_composition(
        vec![
            source("a", &[2.0, -1.0], &[1.0, 0.5], 0.5, Some(40.0)),
            source("b", &[3.0, 0.0], &[2.0, 1.0], 0.25, Some(80.0)),
        ],
        gaussian(&[0.0, 1.0], &[4.0, 2.0]),
        &ctx,
    )
    .expect("two-source program")
    .compose(&ctx)
    .expect("two-source composition");
    let two_coef = two.prior.gaussian_coefficients().expect("gaussian");
    let beta = Study::compile_beta_power_prior_composition(
        BetaHyperparameters { alpha: 1.0, beta: 1.0 },
        vec![(30, 100, 0.5), (12, 40, 0.25)],
        &ctx,
    )
    .expect("beta program")
    .compose(&ctx)
    .expect("beta composition");
    let gamma = Study::compile_gamma_power_prior_composition(
        GammaHyperparameters { shape: 2.0, rate: 1.0 },
        vec![(50, 25.0, 0.4), (10, 8.0, 1.0)],
        &ctx,
    )
    .expect("gamma program")
    .compose(&ctx)
    .expect("gamma composition");
    let (m1, v1) = tempered(0.0, 4.0, &[(2.0, 1.0, 0.5)]);
    let (m20, v20) = tempered(0.0, 4.0, &[(2.0, 1.0, 0.5), (3.0, 2.0, 0.25)]);
    let (m21, v21) = tempered(1.0, 2.0, &[(-1.0, 0.5, 0.5), (0.0, 1.0, 0.25)]);
    let values = vec![
        one_coef.mean[0],
        one_coef.variance[0],
        two_coef.mean[0],
        two_coef.variance[0],
        two_coef.mean[1],
        two_coef.variance[1],
        beta.alpha,
        beta.beta,
        gamma.shape,
        gamma.rate,
    ];
    let expected = [m1, v1, m20, v20, m21, v21, 19.0, 43.0, 32.0, 19.0];
    assert!(
        values.iter().zip(expected).all(|(got, want)| (got - want).abs() < 1e-12),
        "{values:?} vs {expected:?}"
    );
    tally.bind_validation(
        &construction,
        ScopeFacts {
            row_count: 2,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}
