//! Nested-Markov pilot against an enumerated latent-variable law.
//!
//! `P(X1 = 1) = 0.4` and the latent is Bernoulli(0.3). The observed cells are the
//! sum of that law over the latent, and `P(X1 = 0)` is 0.6. The contrast of
//! `X4` under `do(X2)` is the same sum with `X2` set.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::Study;
use antecedent::estimate::nested_markov_bayesian::{Options, Prior};
use antecedent::estimate::nested_markov_binary::{
    AdmgDeclaration, FitOptions, NestedMarkovInput, Regime, RegimeCounts,
    published_nested_markov_pilot,
};
use antecedent_core::ExecutionContext;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const LATENT: f64 = 0.3;

fn level(probability: f64, value: usize) -> f64 {
    if value == 1 { probability } else { 1.0 - probability }
}

fn p2(x1: usize, latent: usize) -> f64 {
    0.2 + 0.3 * x1 as f64 + 0.4 * latent as f64
}

fn p3(x2: usize) -> f64 {
    0.25 + 0.5 * x2 as f64
}

fn p4(x3: usize, latent: usize) -> f64 {
    0.15 + 0.35 * x3 as f64 + 0.3 * latent as f64
}

fn scm_law() -> [f64; 16] {
    let mut law = [0.0; 16];
    for x1 in 0..2 {
        for x2 in 0..2 {
            for x3 in 0..2 {
                for x4 in 0..2 {
                    let mut mass = 0.0;
                    for latent in 0..2 {
                        mass += level(0.4, x1)
                            * level(LATENT, latent)
                            * level(p2(x1, latent), x2)
                            * level(p3(x2), x3)
                            * level(p4(x3, latent), x4);
                    }
                    law[x1 * 8 + x2 * 4 + x3 * 2 + x4] = mass;
                }
            }
        }
    }
    law
}

fn truth_mean(x2: usize) -> f64 {
    let mut mean = 0.0;
    for x3 in 0..2 {
        for latent in 0..2 {
            mean += level(p3(x2), x3) * level(LATENT, latent) * p4(x3, latent);
        }
    }
    mean
}

/// The pilot fitted to the exact observational law of a binary SCM with a latent confounder of
/// `x2` and `x4` (counts `law x 10^6`) returns that law cell for cell, the root margin `0.6`,
/// and model and plug-in contrasts equal to the latent sum `E[x4 | do(x2 = 1)] - E[x4 | do(x2 =
/// 0)]` written out over `x3` and the latent.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_pilot_fit_of_an_exact_law_is_the_latent_sum() {
    antecedent::evidence_unit!("capability", "discovery.binary_nested_markov_pilot");
    let ctx = ExecutionContext::for_tests(1);
    let law = scm_law();
    let input = NestedMarkovInput {
        graph: AdmgDeclaration::selected(),
        regimes: vec![RegimeCounts {
            regime: Regime::Observational,
            levels: vec![2, 2, 2, 2],
            cells: law.iter().map(|probability| probability * 1.0e6).collect(),
        }],
    };
    let report = published_nested_markov_pilot(&input, &FitOptions::default(), &ctx).unwrap();
    for (cell, (got, want)) in report.fit.cells.iter().zip(law).enumerate() {
        assert!((got - want).abs() <= 1e-9, "cell {cell}: {got} vs {want}");
    }
    assert!((report.fit.parameters.a - 0.6).abs() <= 1e-9, "{}", report.fit.parameters.a);
    let contrast = truth_mean(1) - truth_mean(0);
    assert!((report.comparison.model_contrast - contrast).abs() <= 1e-9);
    assert!((report.comparison.plugin_contrast - contrast).abs() <= 1e-9);
}

#[doc = "antecedent-measurement-group 2152 once"]
#[doc = "antecedent-measurement-assay capability:discovery.binary_nested_markov_pilot binary_nested_markov_pilot.1 cov.nested_markov_pilot.not_applicable.frequentist.none.l95.fitted_law_matches_the_latent_sum.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn fitted_law_matches_the_latent_sum() {
    antecedent::evidence_unit!("capability", "discovery.binary_nested_markov_pilot");
    let ctx = ExecutionContext::for_tests(1);
    let law = scm_law();
    let input = NestedMarkovInput {
        graph: AdmgDeclaration::selected(),
        regimes: vec![RegimeCounts {
            regime: Regime::Observational,
            levels: vec![2, 2, 2, 2],
            cells: law.iter().map(|probability| probability * 1.0e6).collect(),
        }],
    };
    let report = published_nested_markov_pilot(&input, &FitOptions::default(), &ctx).unwrap();
    let contrast = truth_mean(1) - truth_mean(0);
    let mut got = report.fit.cells.to_vec();
    got.extend([
        report.fit.parameters.a,
        report.comparison.model_contrast,
        report.comparison.plugin_contrast,
    ]);
    let mut want = law.to_vec();
    want.extend([0.6, contrast, contrast]);
    assert!(
        got.iter().zip(&want).all(|(got, want)| (got - want).abs() <= 1e-9),
        "{got:?} vs {want:?}"
    );
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "fitted_law_matches_the_latent_sum",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", "discovery.binary_nested_markov_pilot")
    .for_product("binary_nested_markov_pilot.1");
    tally.bind_validation(
        &Construction {
            query: "NestedMarkovPilot".into(),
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
            unit: Some("capability\tdiscovery.binary_nested_markov_pilot".into()),
        },
        ScopeFacts {
            row_count: got.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&got, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

fn score_exact(
    unit: &str,
    product: &'static str,
    test: &'static str,
    query: &str,
    inference: &str,
    got: &[f64],
    passed: bool,
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product);
    tally.bind_validation(
        &Construction {
            query: query.into(),
            graph_class: "NotApplicable".into(),
            structure: "fixed".into(),
            modality: "tabular".into(),
            inference: inference.into(),
            estimator: String::new(),
            interval_method: "none".into(),
            se_kind: String::new(),
            dependence: "iid".into(),
            posterior: String::new(),
            functional: String::new(),
            identification: "point".into(),
            reported_level: LEVEL,
            unit: Some(format!("capability\t{unit}")),
        },
        ScopeFacts {
            row_count: got.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&got.to_vec(), passed);
    tally.assert_exact_fixture("within_the_reference_tolerance");
}

#[doc = "antecedent-measurement-group 2305 once"]
#[doc = "antecedent-measurement-assay capability:structural.nested_markov_posterior binary_nested_markov_pilot.posterior cov.nested_markov_posterior.not_applicable.bayesian.none.l95.posterior_means_match_the_independent_quadrature.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn posterior_means_match_the_independent_quadrature() {
    // The posterior means of the eleven coordinates, the two do(X2) means and their contrast
    // for an asymmetric count table under the default Beta kernels. The reference integrates the
    // singleton coordinates as Beta posteriors and the eight coupled ones by quadrature
    // (`crates/antecedent-learn/tests/oracle_data/nested_markov_asymmetric_means.py`), with no
    // sampler, seed or production summary code.
    let test = "posterior_means_match_the_independent_quadrature";
    let counts: [u64; 16] = [3, 1, 2, 5, 1, 4, 2, 1, 6, 2, 1, 3, 2, 1, 4, 2];
    let reference = [
        0.476_190_476_190_476_16,
        0.52,
        0.473_684_210_526_315_76,
        0.579_274_240_452_427_9,
        0.552_023_413_415_480_8,
        0.585_038_393_290_0,
        0.450_696_311_434_962_5,
        0.439_015_118_629_108_4,
        0.193_930_740_050_160_05,
        0.357_158_283_200_337_4,
        0.173_311_247_994_847_2,
        0.479_445_806_000_372_7,
        0.485_667_965_581_031_2,
        0.006_222_159_580_658_5,
    ];
    let ctx = ExecutionContext::for_tests(0);
    let input = NestedMarkovInput {
        graph: AdmgDeclaration::selected(),
        regimes: vec![RegimeCounts {
            regime: Regime::Observational,
            levels: vec![2, 2, 2, 2],
            cells: counts.iter().map(|&count| count as f64).collect(),
        }],
    };
    let artifact = Study::compile_nested_markov_posterior(
        input,
        FitOptions::default(),
        Prior::default(),
        Options { seed: 4242, draws: 4096, warmup: 2048, ..Options::default() },
        &ctx,
    )
    .unwrap_or_else(|error| panic!("{test}: {error}"))
    .fit(&ctx)
    .unwrap_or_else(|error| panic!("{test}: {error}"));
    let got = artifact.posterior.mean.to_vec();
    let passed = got.len() == reference.len()
        && got
            .iter()
            .zip(&reference)
            .enumerate()
            .all(|(k, (got, want))| (got - want).abs() < if k < 3 { 0.012 } else { 0.015 });
    assert!(passed, "{test}: {got:?} vs {reference:?}");
    score_exact(
        "structural.nested_markov_posterior",
        "binary_nested_markov_pilot.posterior",
        test,
        "NestedMarkovPosterior",
        "Bayesian",
        &got,
        passed,
    );
}

#[doc = "antecedent-measurement-group 2306 once"]
#[doc = "antecedent-measurement-assay capability:structural.nested_markov_fisher_interval binary_nested_markov_fisher.1 cov.nested_markov_fisher.not_applicable.frequentist.none.l95.fisher_covariance_matches_the_stratified_algebra.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn fisher_covariance_matches_the_stratified_algebra() {
    // X1 and X2 fair, P(M = 0 | X2) = 0.75 / 0.25, P(Y = 0 | M) = 0.8 / 0.4, N = 16000. The
    // contrast is 0.2, and the multinomial delta method on the saturated (X2, M, Y) table gives
    // N times the covariance of (mean0, mean1, contrast) as
    // [[0.34, 0.2, -0.14], [0.2, 67/150, 37/150], [-0.14, 37/150, 29/75]], pinned by the
    // dual-number reference of `assurance/verification/conformance/transport/nested_fisher`.
    let test = "fisher_covariance_matches_the_stratified_algebra";
    let n = 16_000.0_f64;
    let mut cells = Vec::with_capacity(16);
    for _x1 in 0..2 {
        for x2 in 0..2 {
            for m in 0..2 {
                for y in 0..2 {
                    let p_m0 = if x2 == 0 { 0.75 } else { 0.25 };
                    let p_y0 = if m == 0 { 0.8 } else { 0.4 };
                    let p_m = if m == 0 { p_m0 } else { 1.0 - p_m0 };
                    let p_y = if y == 0 { p_y0 } else { 1.0 - p_y0 };
                    cells.push((n * 0.25 * p_m * p_y).round());
                }
            }
        }
    }
    let input = NestedMarkovInput {
        graph: AdmgDeclaration::selected(),
        regimes: vec![RegimeCounts { regime: Regime::Observational, levels: vec![2; 4], cells }],
    };
    let ctx = ExecutionContext::for_tests(17);
    let artifact = Study::compile_nested_markov_fisher(input, FitOptions::default(), 0.95, &ctx)
        .unwrap_or_else(|error| panic!("{test}: {error}"))
        .fit(&ctx)
        .unwrap_or_else(|error| panic!("{test}: {error}"));
    let expected =
        [[0.34, 0.2, -0.14], [0.2, 67.0 / 150.0, 37.0 / 150.0], [-0.14, 37.0 / 150.0, 29.0 / 75.0]];
    let mut got = Vec::with_capacity(11);
    let mut passed = true;
    for (row, want) in artifact.effect_covariance.iter().zip(expected) {
        for (value, truth) in row.iter().zip(want) {
            passed &= (value - truth / n).abs() < 1e-12;
            got.push(value * n);
        }
    }
    let radius = 1.959_963_984_540_054 * (29.0 / 75.0 / n).sqrt();
    passed &= (artifact.interval_candidates[2][0] - (0.2 - radius)).abs() < 1e-10;
    passed &= (artifact.interval_candidates[2][1] - (0.2 + radius)).abs() < 1e-10;
    passed &= artifact.parameter_covariance.len() == 121;
    got.extend(artifact.interval_candidates[2]);
    assert!(passed, "{test}: {got:?}");
    score_exact(
        "structural.nested_markov_fisher_interval",
        "binary_nested_markov_fisher.1",
        test,
        "NestedMarkovFisher",
        "Frequentist",
        &got,
        passed,
    );
}
