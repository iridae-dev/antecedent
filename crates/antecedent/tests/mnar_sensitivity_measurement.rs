//! Fixed missing-outcome shift.
//!
//! Treated outcomes `1..=6` are observed and four are missing. Control outcomes
//! `0..=4` are observed and five are missing. The missing-at-random effect is
//! `1.5`. A treated-only pattern-mixture shift has slope `0.4`, so the effect
//! at `delta = 2` is `2.3`, the sign tips at `-3.75`, and a decision to act
//! above `1` tips at `-1.25`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::mnar_sensitivity::{
    ArmLoading, MnarConclusionKind, MnarData, MnarDecision, MnarMechanism, MnarModel,
    MnarSensitivitySpec, mnar_sensitivity_in,
};

use common::measurement::{
    Construction, CoverageTally, RecordKey, ScopeFacts, gaussian, grid_n, grid_seed,
    map_replicates, n_sim, stream_seed, unit_uniform,
};

const LEVEL: f64 = 0.95;

fn shift_rows() -> (Vec<f64>, Vec<Option<f64>>) {
    let mut treatment = vec![1.0; 10];
    treatment.extend(vec![0.0; 10]);
    let mut outcome: Vec<Option<f64>> = (1..=6).map(f64::from).map(Some).collect();
    outcome.extend([None; 4]);
    outcome.extend((0..=4).map(f64::from).map(Some));
    outcome.extend([None; 5]);
    (treatment, outcome)
}

#[doc = "antecedent-measurement-group 2025 once"]
#[doc = "antecedent-measurement-assay capability:design_based.missing_outcome_departure_sensitivity mnar_sensitivity.1 cov.mnar_sensitivity.not_applicable.frequentist.none.l95.shift_matches_the_fixture.v2_validation_not_applicable.hand"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn shift_matches_the_fixture() {
    let test = "shift_matches_the_fixture";
    let unit = "design_based.missing_outcome_departure_sensitivity";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "treated_only_shift", interval: "none" },
        LEVEL,
    )
    .labelled("hand")
    .measures("capability", unit)
    .for_product("mnar_sensitivity.1");
    let construction = Construction {
        query: "MnarSensitivity".into(),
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
    let scope = ScopeFacts {
        row_count: 20,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let (treatment, outcome) = shift_rows();
    let mut spec = MnarSensitivitySpec::new(
        MnarMechanism {
            model: MnarModel::DeltaPatternMixture,
            loading: ArmLoading::treated_only(),
        },
        -10.0,
        10.0,
    );
    spec.decisions = vec![MnarDecision { name: "treat".into(), threshold: 1.0 }];
    for returned in map_replicates(1, |_| -> Vec<f64> {
        let result = mnar_sensitivity_in(
            &MnarData::new(&treatment, &outcome),
            &spec,
            &antecedent_core::ExecutionContext::for_tests(0),
        )
        .unwrap();
        let at_two =
            result.grid.iter().find(|point| (point.parameter - 2.0).abs() <= 1e-12).unwrap();
        let sign = result.tipping.iter().find(|tip| tip.kind == MnarConclusionKind::Sign).unwrap();
        vec![
            result.mar.effect,
            result.mar.treated_mean,
            result.mar.control_mean,
            at_two.effect,
            sign.negative.unwrap().parameter,
            result.decisions[0].tipping.negative.unwrap().parameter,
        ]
    }) {
        let expected = [1.5, 3.5, 2.0, 2.3, -3.75, -1.25];
        let tolerance = [1e-12, 1e-12, 1e-12, 1e-12, 1e-9, 1e-9];
        let matched = returned.len() == expected.len()
            && returned
                .iter()
                .zip(expected)
                .zip(tolerance)
                .all(|((got, want), tol)| (got - want).abs() <= tol);
        assert!(matched, "hand shift: {returned:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

/// Base row count of the tilt coverage design (scaled by the measurement grid).
const TILT_BASE_ROWS: usize = 400;
const TILT_SEED_BASE: u64 = 0x0C47_2731;
/// The declared tilt parameter, the one point of the grid the interval is scored at.
const TILT_THETA: f64 = 0.5;
/// Per-arm outcome law and observed fraction of the design, treated first then control:
/// `(mean, standard deviation, probability an outcome is observed)`.
const TILT_TREATED: (f64, f64, f64) = (1.0, 1.5, 0.7);
const TILT_CONTROL: (f64, f64, f64) = (0.0, 1.0, 0.8);

/// The full-population mean of one arm at the declared tilt: the observed share keeps the
/// observed mean and the missing share takes the tilted mean.
const fn tilted_arm_mean((mean, sd, observed): (f64, f64, f64)) -> f64 {
    observed * mean + (1.0 - observed) * (mean + TILT_THETA * sd * sd)
}

/// The tilted contrast the design fixes: `1.3375 - 0.1 = 1.2375`.
const TILT_TRUTH: f64 = tilted_arm_mean(TILT_TREATED) - tilted_arm_mean(TILT_CONTROL);

/// One dataset of the tilt design: treatment and outcomes with the missing ones `None`.
fn tilt_rows(n: usize, seed: u64) -> (Vec<f64>, Vec<Option<f64>>) {
    let mut noise = gaussian(seed);
    let mut treatment = vec![0.0; n];
    let mut outcome = vec![None; n];
    for i in 0..n {
        let unit = stream_seed(seed, i as u64);
        let treated = unit_uniform(stream_seed(unit, 1)) < 0.5;
        let (mean, sd, observed) = if treated { TILT_TREATED } else { TILT_CONTROL };
        let value = mean + sd * noise();
        treatment[i] = f64::from(u8::from(treated));
        if unit_uniform(stream_seed(unit, 2)) < observed {
            outcome[i] = Some(value);
        }
    }
    (treatment, outcome)
}

/// The reported 95% sampling interval at the declared tilt for one dataset, or `None` when the
/// route refuses it.
fn tilt_interval(n: usize, seed: u64) -> Option<(f64, f64)> {
    let (treatment, outcome) = tilt_rows(n, seed);
    let spec = MnarSensitivitySpec {
        grid_points: 2,
        ..MnarSensitivitySpec::new(
            MnarMechanism {
                model: MnarModel::ExponentialTiltingSelection,
                loading: ArmLoading::common(),
            },
            0.0,
            TILT_THETA,
        )
    };
    let result = mnar_sensitivity_in(
        &MnarData::new(&treatment, &outcome),
        &spec,
        &antecedent_core::ExecutionContext::for_tests(seed),
    )
    .ok()?;
    let point = result.grid.iter().find(|point| (point.parameter - TILT_THETA).abs() <= 1e-12)?;
    let sampling = point.sampling.as_ref()?;
    Some((sampling.lower, sampling.upper))
}

/// Coverage of the reported 95% sampling interval at one declared exponential tilt.
///
/// Design and truth: treatment `t ~ Bernoulli(1/2)`; the outcome of arm `a` is
/// `N(m_a, s_a^2)` with `(m, s) = (1, 1.5)` treated and `(0, 1)` control, and each outcome is
/// observed independently with probability `0.7` (treated) and `0.8` (control), so the observed
/// law is the Gaussian. The analysis declares the exponential tilting selection model with
/// common loading and the parameter `theta = 0.5`: the missing-pattern law of arm `a` is the
/// observed law tilted by `exp(theta y)`, which for a Gaussian is `N(m_a + theta s_a^2, s_a^2)`.
/// With `pi_a` the observed fraction, `mu_a = pi_a m_a + (1 - pi_a)(m_a + theta s_a^2)`, so
/// `mu_1 = 0.7 * 1 + 0.3 * (1 + 0.5 * 2.25) = 1.3375`, `mu_0 = 0.1` and the contrast is `1.2375`. The
/// module's tilt weights `exp(theta (y - anchor))` are proportional to `exp(theta y)` and its
/// `g_a` is the weighted mean of the observed outcomes, the sample version of the tilted mean.
/// A grid whose upper end is the declared parameter makes that point the one scored; every
/// replicate whose route refuses is a skip and counts as a miss, never a free pass.
///
/// Scored: whether the sampling interval conditional on `theta`, the delta-method normal
/// interval on the effect at that grid point, covers the tilted contrast.
#[doc = "antecedent-measurement-group 2731 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.missing_outcome_departure_sensitivity mnar_sensitivity.1 cov.mnar_sensitivity.not_applicable.frequentist.delta_normal.l95.tilt_sampling_interval_covers_the_tilted_contrast.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn tilt_sampling_interval_covers_the_tilted_contrast() {
    let n = grid_n(TILT_BASE_ROWS);
    let unit = "design_based.missing_outcome_departure_sensitivity";
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "tilt_sampling_interval_covers_the_tilted_contrast",
            dgp: "bernoulli_half_gaussian_arms_known_tilted_contrast",
            interval: "delta_normal",
        },
        LEVEL,
    )
    .measures("capability", unit)
    .for_product("mnar_sensitivity.1");
    let runs = map_replicates(n_sim(), |rep| tilt_interval(n, grid_seed(TILT_SEED_BASE + rep)));
    for run in &runs {
        let Some(interval) = run else {
            tally.skip();
            continue;
        };
        tally.bind_validation(
            &Construction {
                query: "MnarSensitivity".into(),
                graph_class: "NotApplicable".into(),
                structure: "fixed".into(),
                modality: "tabular".into(),
                inference: "Frequentist".into(),
                estimator: String::new(),
                interval_method: "delta_normal".into(),
                se_kind: String::new(),
                dependence: "iid".into(),
                posterior: String::new(),
                functional: String::new(),
                identification: "point".into(),
                reported_level: LEVEL,
                unit: Some(format!("capability\t{unit}")),
            },
            ScopeFacts {
                row_count: n as u64,
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
            "not_applicable",
        );
        tally.record(Some(*interval), TILT_TRUTH);
    }
    tally.assert();
}
