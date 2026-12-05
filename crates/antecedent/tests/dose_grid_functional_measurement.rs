//! Fixed dose-grid level.
//!
//! The table is exactly `1 + 0.5 d + 0.25 d²`. The local quadratic at four
//! doses recovers those levels.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::dose_grid_functional::{
    DoseClaimsWire, DoseFunctionalWire, DoseGridFunctional, DoseGridRequestWire,
};
use antecedent_core::ExecutionContext;

use common::measurement::{
    Construction, CoverageTally, RecordKey, ScopeFacts, gaussian, grid_n, grid_seed,
    map_replicates, n_sim, stream_seed, uniform,
};

const LEVEL: f64 = 0.95;
const ROWS: usize = 201;
const EXPECTED: [(f64, f64); 4] = [(0.5, 1.3125), (1.0, 1.75), (2.0, 3.0), (3.5, 5.8125)];

fn request() -> DoseGridRequestWire {
    let dose: Vec<f64> = (0..ROWS).map(|i| f64::from(u16::try_from(i).unwrap()) / 50.0).collect();
    let outcome: Vec<f64> = dose.iter().map(|dose| 1.0 + 0.5 * dose + 0.25 * dose * dose).collect();
    DoseGridRequestWire {
        design: "randomized_dose".into(),
        quadratic_mean: false,
        functional: DoseFunctionalWire { kind: "level".into(), from: None, to: None },
        grid: EXPECTED.iter().map(|(dose, _)| *dose).collect(),
        bandwidth: 0.4,
        bandwidth_range: (0.1, 1.0),
        minimum_local_ess: 10.0,
        claims: DoseClaimsWire {
            pointwise_level: true,
            derivative: false,
            simultaneous_band: false,
        },
        dose,
        outcome,
        bias_aware: None,
        sampling_weights: None,
        cluster: None,
        serial_lag: None,
    }
}

#[allow(
    clippy::float_cmp,
    reason = "This fixture compares exact levels, retained fields, or arithmetic identities."
)]
#[doc = "antecedent-measurement-group 2033 once"]
#[doc = "antecedent-measurement-assay capability:design_based.dose_grid_functional_estimate dose_grid_functional.1 cov.dose_grid_functional.not_applicable.frequentist.none.l95.local_quadratic_matches_the_levels.v2_validation_not_applicable.exact_quadratic"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn local_quadratic_matches_the_levels() {
    let test = "local_quadratic_matches_the_levels";
    let unit = "design_based.dose_grid_functional_estimate";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "exact_quadratic_table", interval: "none" },
        LEVEL,
    )
    .labelled("exact_quadratic")
    .measures("capability", unit)
    .for_product("dose_grid_functional.1");
    let construction = Construction {
        query: "DoseGridFunctional".into(),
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
        row_count: u64::try_from(ROWS).unwrap(),
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    for returned in map_replicates(1, |_| {
        let result =
            DoseGridFunctional::evaluate_with_context(request(), &ExecutionContext::for_tests(0))
                .unwrap();
        let levels = &result.result().levels;
        let mut values = Vec::new();
        for point in levels {
            values.push(point.dose);
            values.push(point.value);
            values.push(f64::from(point.support == "supported"));
        }
        values
    }) {
        let matched = returned.len() == EXPECTED.len() * 3
            && returned.chunks(3).zip(EXPECTED).all(|(got, (dose, value))| {
                (got[0] - dose).abs() <= 1e-12 && (got[1] - value).abs() <= 1e-7 && got[2] == 1.0
            });
        assert!(matched, "exact quadratic: {returned:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("within_1e-7_of_the_quadratic");
}

// ---------------------------------------------------------------------------------------------
// Repeated sampling: point accuracy of the local-quadratic dose-grid functionals.
//
// Design: `dose ~ Uniform[0, 4]` (density 1/4), `outcome = 1 + 0.5 d + 0.25 d^2 + N(0, 0.3^2)`.
// The conditional mean is exactly quadratic, so the local-quadratic fit has no smoothing bias
// and the error of each functional is its sampling error. The Gaussian kernel at bandwidth `h`
// has the large-sample variance `sigma^2 R(K*) / (n h^(1 + 2 nu) f)` (`nu` the derivative order,
// `f` the dose density), with the equivalent-kernel roughness `R(K*)`:
//   level (nu = 0):      K*(u) = (3 - u^2)/2 phi(u),  R = 27 / (32 sqrt(pi));
//   derivative (nu = 1): K*(u) = u phi(u),            R = 1 / (4 sqrt(pi)).
// Doses 1, 2 and 3 sit at least 2.5 bandwidths inside the support, so the boundary adds
// nothing, and the two contrast doses are 5 bandwidths apart, so their errors are independent
// (the contrast has `sqrt(2)` times the level's standard deviation). A replicate succeeds when
// every published point is within three design standard errors of the exact value, the rule
// whose pass probability for a correct estimator is about 0.997 per point against the 0.95 the
// record gates.
// ---------------------------------------------------------------------------------------------

const NOISE_SD: f64 = 0.3;
const BANDWIDTH: f64 = 0.4;
const DOSE_DENSITY: f64 = 0.25;
const SAMPLED_ROWS: usize = 2000;
const SAMPLED_DOSES: [f64; 3] = [1.0, 2.0, 3.0];
const SAMPLED_DGP: &str = "randomized_uniform_dose_exact_quadratic_mean_gaussian_noise";

fn quadratic(dose: f64) -> f64 {
    1.0 + 0.5 * dose + 0.25 * dose * dose
}

fn quadratic_slope(dose: f64) -> f64 {
    0.5 + 0.5 * dose
}

fn level_unit_sd() -> f64 {
    let roughness = 27.0 / (32.0 * std::f64::consts::PI.sqrt());
    NOISE_SD * (roughness / (BANDWIDTH * DOSE_DENSITY)).sqrt()
}

fn derivative_unit_sd() -> f64 {
    let roughness = 1.0 / (4.0 * std::f64::consts::PI.sqrt());
    NOISE_SD * (roughness / (BANDWIDTH.powi(3) * DOSE_DENSITY)).sqrt()
}

fn sampled_request(
    rows: usize,
    seed: u64,
    functional: DoseFunctionalWire,
    grid: Vec<f64>,
    claims: DoseClaimsWire,
) -> DoseGridRequestWire {
    let mut next = uniform(seed, 0xD05E);
    let mut noise = gaussian(stream_seed(seed, 0xE44));
    let dose: Vec<f64> = (0..rows).map(|_| 4.0 * next()).collect();
    let outcome: Vec<f64> = dose.iter().map(|&dose| quadratic(dose) + NOISE_SD * noise()).collect();
    DoseGridRequestWire {
        design: "randomized_dose".into(),
        quadratic_mean: false,
        functional,
        grid,
        bandwidth: BANDWIDTH,
        bandwidth_range: (0.1, 1.0),
        minimum_local_ess: 10.0,
        claims,
        dose,
        outcome,
        bias_aware: None,
        sampling_weights: None,
        cluster: None,
        serial_lag: None,
    }
}

fn point_construction() -> Construction {
    Construction {
        query: "DoseGridFunctional".into(),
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
        unit: Some("capability\tdesign_based.dose_grid_functional_estimate".into()),
    }
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "The fixture owns its inputs and forwards their values to the checked entry point."
)]
/// Score one functional over `n_sim()` independent samples against its exact values.
/// `read` turns a result into the published points; `truths` are the exact values and
/// `unit_sd` the design standard deviation of `sqrt(n) * error`.
fn measure_sampled_accuracy(
    test: &'static str,
    functional: DoseFunctionalWire,
    claims: DoseClaimsWire,
    grid: &[f64],
    truths: &[f64],
    unit_sd: f64,
    read: impl Fn(&antecedent::analysis::dose_grid_functional::DoseGridResultWire) -> Vec<f64> + Sync,
) {
    let n = grid_n(SAMPLED_ROWS);
    let tolerance = 3.0 * unit_sd / (n as f64).sqrt();
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: SAMPLED_DGP, interval: "none" }, LEVEL)
            .labelled("closed_form")
            .measures("capability", "design_based.dose_grid_functional_estimate")
            .for_product("dose_grid_functional.1");
    let runs = map_replicates(n_sim(), |rep| {
        let seed = grid_seed(stream_seed(0xD05E_0000, rep));
        let request = sampled_request(n, seed, functional.clone(), grid.to_vec(), claims);
        DoseGridFunctional::evaluate_with_context(request, &ExecutionContext::for_tests(seed))
            .ok()
            .map(|evaluated| read(evaluated.result()))
    });
    for run in runs {
        let Some(points) = run else {
            tally.skip();
            continue;
        };
        tally.bind_validation(
            &point_construction(),
            ScopeFacts {
                row_count: n as u64,
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
            "not_applicable",
        );
        let success = points.len() == truths.len()
            && points.iter().zip(truths).all(|(point, truth)| (point - truth).abs() <= tolerance);
        tally.record_performance(&points, success);
    }
    tally.assert_performance("points_within_three_design_standard_errors");
}

#[doc = "antecedent-measurement-group 2580 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.dose_grid_functional_estimate dose_grid_functional.1 cov.dose_grid_functional.not_applicable.frequentist.none.l95.dose_grid_level_recovers_the_quadratic_under_random_noise.v2_validation_not_applicable.closed_form"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn dose_grid_level_recovers_the_quadratic_under_random_noise() {
    let truths: Vec<f64> = SAMPLED_DOSES.iter().map(|&dose| quadratic(dose)).collect();
    measure_sampled_accuracy(
        "dose_grid_level_recovers_the_quadratic_under_random_noise",
        DoseFunctionalWire { kind: "level".into(), from: None, to: None },
        DoseClaimsWire { pointwise_level: true, derivative: false, simultaneous_band: false },
        &SAMPLED_DOSES,
        &truths,
        level_unit_sd(),
        |result| result.levels.iter().map(|point| point.value).collect(),
    );
}

#[doc = "antecedent-measurement-group 2581 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.dose_grid_functional_estimate dose_grid_functional.1 cov.dose_grid_functional.not_applicable.frequentist.none.l95.dose_grid_derivative_recovers_the_slope_under_random_noise.v2_validation_not_applicable.closed_form"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn dose_grid_derivative_recovers_the_slope_under_random_noise() {
    let truths: Vec<f64> = SAMPLED_DOSES.iter().map(|&dose| quadratic_slope(dose)).collect();
    measure_sampled_accuracy(
        "dose_grid_derivative_recovers_the_slope_under_random_noise",
        DoseFunctionalWire { kind: "derivative".into(), from: None, to: None },
        DoseClaimsWire { pointwise_level: false, derivative: true, simultaneous_band: false },
        &SAMPLED_DOSES,
        &truths,
        derivative_unit_sd(),
        |result| result.derivatives.iter().map(|point| point.value).collect(),
    );
}

#[doc = "antecedent-measurement-group 2582 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.dose_grid_functional_estimate dose_grid_functional.1 cov.dose_grid_functional.not_applicable.frequentist.none.l95.dose_grid_contrast_recovers_the_difference_under_random_noise.v2_validation_not_applicable.closed_form"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn dose_grid_contrast_recovers_the_difference_under_random_noise() {
    // m(3) - m(1) = 4.75 - 1.75 = 3.
    measure_sampled_accuracy(
        "dose_grid_contrast_recovers_the_difference_under_random_noise",
        DoseFunctionalWire { kind: "contrast".into(), from: Some(1.0), to: Some(3.0) },
        DoseClaimsWire { pointwise_level: true, derivative: false, simultaneous_band: false },
        &[],
        &[quadratic(3.0) - quadratic(1.0)],
        std::f64::consts::SQRT_2 * level_unit_sd(),
        |result| result.contrast.iter().map(|contrast| contrast.estimate).collect(),
    );
}
