//! The declared-grid median of arms `1..=20` and `3..=22` is 10 and 12.
//!
//! The effect is 2, both Siddiqui densities are 1/19, and the interval is that
//! effect plus or minus `1.959963984540054` times `sqrt(12707.2 / (39 * 40))`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::published_randomized_quantile_on_grid;
use antecedent_core::ExecutionContext;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const NORMAL_975: f64 = 1.959_963_984_540_054;

fn hand_median() -> Vec<f64> {
    let mut outcome: Vec<f64> = (1..=20).map(f64::from).collect();
    outcome.extend((3..=22).map(f64::from));
    let treated: Vec<bool> = (0..40).map(|row| row >= 20).collect();
    let effect = published_randomized_quantile_on_grid(
        &outcome,
        &treated,
        &[0.0, 5.0, 10.0, 15.0, 20.0, 25.0],
        0.5,
        &ExecutionContext::for_tests(21_560),
    )
    .expect("the declared grid publishes the median effect");
    let se = (12_707.2_f64 / (39.0 * 40.0)).sqrt();
    let want =
        [10.0, 12.0, 2.0, 1.0 / 19.0, 1.0 / 19.0, se, 2.0 - NORMAL_975 * se, 2.0 + NORMAL_975 * se];
    let got = vec![
        effect.control_quantile,
        effect.treated_quantile,
        effect.difference,
        effect.densities[0],
        effect.densities[1],
        effect.se,
        effect.interval_95[0],
        effect.interval_95[1],
    ];
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-9), "{got:?} vs {want:?}");
    got
}

#[doc = "antecedent-measurement-group 2156 once"]
#[doc = "antecedent-measurement-assay capability:design_based.randomized_quantile_grid randomized_quantile.median_effect cov.randomized_quantile_median.not_applicable.frequentist.none.l95.declared_grid_matches_the_hand_median_interval.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn declared_grid_matches_the_hand_median_interval() {
    let got = hand_median();
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "declared_grid_matches_the_hand_median_interval",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", "design_based.randomized_quantile_grid")
    .for_product("randomized_quantile.median_effect");
    tally.bind_validation(
        &Construction {
            query: "RandomizedQuantileMedian".into(),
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
            unit: Some("capability\tdesign_based.randomized_quantile_grid".into()),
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
