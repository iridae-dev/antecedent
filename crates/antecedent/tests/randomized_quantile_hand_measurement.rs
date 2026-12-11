//! The declared-grid median of arms `1..=20` and `3..=22` is 10 and 12.
//!
//! The effect is 2, both Siddiqui densities are 1/19, and the interval is that
//! effect plus or minus `1.959963984540054` times `sqrt(12707.2 / (39 * 40))`.
//!
//! The coverage test scores the published 95% interval of the same declared-grid route on a
//! randomized binary treatment with a known median effect.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "row indices and grid positions convert exactly at these sizes"
)]

mod common;

use antecedent::analysis::published_randomized_quantile_on_grid;
use antecedent_core::ExecutionContext;

use common::measurement::{
    Construction, CoverageTally, RecordKey, ScopeFacts, gaussian, grid_n, grid_seed,
    map_replicates, n_sim, stream_seed, unit_uniform,
};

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

/// Base row count of the coverage design (scaled by the measurement grid).
const BASE_ROWS: usize = 400;
const SEED_BASE: u64 = 0x0C47_0002;
/// The median treatment effect of the design: the treated arm's median minus the control's.
const TRUTH: f64 = 0.5;
/// First point and spacing of the declared outcome grid, and its point count.
const GRID_START: f64 = -5.0;
const GRID_STEP: f64 = 0.25;
const GRID_POINTS: usize = 45;

/// The declared outcome grid, `-5` to `6` in steps of `0.25`. It is fixed from the design's
/// law, not from a sample: it runs past the 0.99998 quantile of the wider treated arm
/// (`0.5 + 1.3 * 4.2 = 5.96`) and of the control arm on the low side (`-4.2` against `-5`),
/// so every arm distribution function on it runs from near 0 to near 1 and brackets the
/// median.
fn declared_grid() -> Vec<f64> {
    (0..GRID_POINTS).map(|i| GRID_START + GRID_STEP * i as f64).collect()
}

/// One dataset of the design: arm flags and outcomes.
fn arms_and_outcomes(n: usize, seed: u64) -> (Vec<bool>, Vec<f64>) {
    let mut noise = gaussian(seed);
    let mut treated = vec![false; n];
    let mut outcome = vec![0.0; n];
    for i in 0..n {
        let active = unit_uniform(stream_seed(seed, i as u64)) < 0.5;
        treated[i] = active;
        let (shift, scale) = if active { (0.5, 1.3) } else { (0.0, 1.0) };
        outcome[i] = shift + scale * noise();
    }
    (treated, outcome)
}

/// The published 95% interval of one dataset, or `None` when the route refuses it.
fn published_interval(n: usize, seed: u64) -> Option<(f64, f64)> {
    let (treated, outcome) = arms_and_outcomes(n, seed);
    let effect = published_randomized_quantile_on_grid(
        &outcome,
        &treated,
        &declared_grid(),
        0.5,
        &ExecutionContext::for_tests(seed),
    )
    .ok()?;
    Some((effect.interval_95[0], effect.interval_95[1]))
}

/// Coverage of the published 95% interval of the declared-grid median effect.
///
/// Design and truth: treatment `t ~ Bernoulli(1/2)` independent of everything else and the
/// outcome `y = 0.5 t + (1 + 0.3 t) e` with `e ~ N(0, 1)`. Each arm's outcome law is
/// symmetric about its location, so the arm medians are `0` (control) and `0.5` (treated)
/// and the median treatment effect is exactly `0.5`. Rows are on the three-point grid around
/// 400, `n_sim()` datasets, with the declared grid fixed from the law above. A dataset the
/// route refuses is a skip and counts as a miss, never a free pass.
///
/// Scored: whether `interval_95`, the normal interval on the influence standard error with
/// each arm's Siddiqui density, covers `0.5`.
#[doc = "antecedent-measurement-group 2730 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.randomized_quantile_grid randomized_quantile.median_effect cov.randomized_quantile_median.not_applicable.frequentist.analytic_se.l95.declared_grid_median_effect_analytic_interval.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn declared_grid_median_effect_analytic_interval() {
    let n = grid_n(BASE_ROWS);
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "declared_grid_median_effect_analytic_interval",
            dgp: "bernoulli_half_gaussian_arms_known_median_effect",
            interval: "analytic_se",
        },
        LEVEL,
    )
    .measures("capability", "design_based.randomized_quantile_grid")
    .for_product("randomized_quantile.median_effect");
    let runs = map_replicates(n_sim(), |rep| published_interval(n, grid_seed(SEED_BASE + rep)));
    for run in &runs {
        let Some(interval) = run else {
            tally.skip();
            continue;
        };
        tally.bind_validation(
            &Construction {
                query: "RandomizedQuantileMedian".into(),
                graph_class: "NotApplicable".into(),
                structure: "fixed".into(),
                modality: "tabular".into(),
                inference: "Frequentist".into(),
                estimator: String::new(),
                interval_method: "analytic_se".into(),
                se_kind: String::new(),
                dependence: "iid".into(),
                posterior: String::new(),
                functional: String::new(),
                identification: "point".into(),
                reported_level: LEVEL,
                unit: Some("capability\tdesign_based.randomized_quantile_grid".into()),
            },
            ScopeFacts {
                row_count: n as u64,
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
            "not_applicable",
        );
        tally.record(Some(*interval), TRUTH);
    }
    tally.assert();
}
