//! Nested-Markov pilot against an enumerated latent-variable law.
//!
//! `P(X1 = 1) = 0.4` and the latent is Bernoulli(0.3). The observed cells are the
//! sum of that law over the latent, and `P(X1 = 0)` is 0.6. The contrast of
//! `X4` under `do(X2)` is the same sum with `X2` set.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent::estimate::nested_markov_binary::{
    AdmgDeclaration, FitOptions, NestedMarkovInput, Regime, RegimeCounts,
    published_nested_markov_pilot,
};
use antecedent_core::ExecutionContext;

use common::calibration::{Construction, CoverageTally, RecordKey, ScopeFacts};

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

#[doc = "antecedent-calibration-group 2152 once"]
#[doc = "antecedent-calibration-assay capability:identify.binary_nested_markov binary_nested_markov_pilot.1 cov.nested_markov_pilot.not_applicable.frequentist.none.l95.fitted_law_matches_the_latent_sum.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn fitted_law_matches_the_latent_sum() {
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
    .measures("capability", "identify.binary_nested_markov")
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
            unit: Some("capability\tidentify.binary_nested_markov".into()),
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
