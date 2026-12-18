//! Engineering tests of the surface `foundations_oracle.rs` covers. `foundations_oracle.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

use std::fs;
use std::path::{Path, PathBuf};

use antecedent_core::CausalRng;
use antecedent_kernels::fill_standard_normal;
use antecedent_stats::{
    DenseLinearAlgebra, FaerBackend, LeastSquaresWorkspace, SandwichKind, coefficient_covariance,
    fit_wls, mean_var,
};
use serde_json::Value;

fn fixture(name: &str) -> Value {
    let path = PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR")
            .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
            .leak() as &'static str,
    )
    .join("../../assurance/verification/conformance/stats")
    .join(name)
    .join("expected.json");
    let raw = fs::read_to_string(path).expect("read oracle fixture");
    let expected: Value = serde_json::from_str(&raw).expect("parse oracle fixture");
    require_cases(&expected);
    expected
}

fn require_cases(expected: &Value) {
    if let Some(cases) = expected.get("cases") {
        assert!(!cases.as_array().expect("oracle cases must be an array").is_empty());
    }
}

fn floats(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
}

fn rowmajor(value: &Value) -> Vec<Vec<f64>> {
    value.as_array().unwrap().iter().map(floats).collect()
}

fn colmajor(rows: &[Vec<f64>]) -> Vec<f64> {
    let nrows = rows.len();
    let ncols = rows[0].len();
    let mut out = vec![0.0; nrows * ncols];
    for r in 0..nrows {
        for c in 0..ncols {
            out[c * nrows + r] = rows[r][c];
        }
    }
    out
}

fn close(actual: f64, expected: f64, atol: f64, rtol: f64) -> bool {
    (actual - expected).abs() <= atol + rtol * expected.abs()
}

fn assert_slice_close(actual: &[f64], expected: &[f64], atol: f64, rtol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(close(a, e, atol, rtol), "{label}[{i}] {a} vs {e}");
    }
}

fn flatten_matrix(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().flat_map(floats).collect()
}

#[test]
fn oracle_comparisons_reject_corrupted_points_predictions_rss_and_covariance() {
    let expected = fixture("ols_wls_grid");
    let original = &expected["cases"][0];
    for field in ["coefficients", "fitted", "rss", "covariance_hc3"] {
        let mut corrupted = original.clone();
        match field {
            "coefficients" | "fitted" => {
                corrupted[field][0] = Value::from(corrupted[field][0].as_f64().unwrap() + 1.0);
            }
            "covariance_hc3" => {
                corrupted[field][0][0] =
                    Value::from(corrupted[field][0][0].as_f64().unwrap() + 1.0);
            }
            _ => corrupted[field] = Value::from(corrupted[field].as_f64().unwrap() + 1.0),
        }
        let rejected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            assert_least_squares_case(
                &corrupted,
                &mut LeastSquaresWorkspace::default(),
                1e-9,
                1e-9,
            );
        }));
        assert!(rejected.is_err(), "corrupted {field} passed its actual oracle assertion");
    }
}

fn assert_least_squares_case(
    case: &Value,
    workspace: &mut LeastSquaresWorkspace,
    atol: f64,
    rtol: f64,
) {
    let name = case["name"].as_str().unwrap();
    let rows = rowmajor(&case["x_rowmajor"]);
    let nrows = rows.len();
    let ncols = rows[0].len();
    let x = colmajor(&rows);
    let y = floats(&case["y"]);
    if name == "rank_deficient_oracle_pseudoinverse" {
        let error = FaerBackend.least_squares(&x, nrows, ncols, &y, workspace).unwrap_err();
        assert!(matches!(error, antecedent_stats::StatsError::RankDeficient { .. }));
        return;
    }

    let fit = if let Some(weights) = case["weights"].as_array() {
        let weights: Vec<f64> = weights.iter().map(|v| v.as_f64().unwrap()).collect();
        fit_wls(&x, nrows, ncols, &y, &weights, &FaerBackend, workspace).unwrap()
    } else {
        FaerBackend.least_squares(&x, nrows, ncols, &y, workspace).unwrap()
    };

    let fitted: Vec<f64> = (0..nrows)
        .map(|r| (0..ncols).map(|c| x[c * nrows + r] * fit.coefficients[c]).sum::<f64>())
        .collect();
    if name != "ill_conditioned" {
        assert_slice_close(&fitted, &floats(&case["fitted"]), atol, rtol, name);
    }
    if case["covariance_hc3"].is_array() {
        let residuals: Vec<f64> = y.iter().zip(&fitted).map(|(y, fitted)| y - fitted).collect();
        let covariance =
            coefficient_covariance(&x, nrows, ncols, &residuals, SandwichKind::Hc3).unwrap();
        assert_slice_close(&covariance, &flatten_matrix(&case["covariance_hc3"]), atol, rtol, name);
    }

    let reference_coefficients = floats(&case["coefficients"]);
    if name == "ill_conditioned" {
        let reference_fitted = floats(&case["fitted"]);
        assert_slice_close(&fitted, &reference_fitted, 2e-8, 2e-8, name);
    } else {
        assert_slice_close(&fit.coefficients, &reference_coefficients, atol, rtol, name);
    }

    if case["weights"].is_array() {
        assert!(close(fit.rss, case["weighted_rss"].as_f64().unwrap(), atol, rtol));
    } else {
        assert!(close(fit.rss, case["rss"].as_f64().unwrap(), 2e-9, 2e-9));
    }
}

#[test]
fn fixture_provenance_distinguishes_retained_and_historical_generators() {
    for name in ["descriptive", "ols_wls", "sandwich_covariance", "glm_irls", "rng_gaussian", "gam"]
    {
        let expected = fixture(name);
        let reference = &expected["reference"];
        if reference["generator_retained"] == true {
            let root = Path::new(
                std::env::var("CARGO_MANIFEST_DIR")
                    .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
                    .leak() as &'static str,
            )
            .join("../..");
            assert!(reference["command"].as_str().unwrap().contains("uv run --frozen --script"));
            assert!(
                root.join("assurance/verification/conformance/stats/ols_wls/reference.py")
                    .is_file()
            );
            assert!(root.join(reference["environment_lock"].as_str().unwrap()).is_file());
            assert!(expected["historical_reference"]["installed_metadata_sha256"].is_object());
        } else {
            assert_eq!(reference["generator_retained"], false);
            assert!(reference["command"].as_str().unwrap().contains("uv run --python 3.12"));
            assert!(reference["installed_metadata_sha256"].is_object());
        }
    }
}

fn correlation(x: &[f64], y: &[f64]) -> f64 {
    let mx = x.iter().sum::<f64>() / x.len() as f64;
    let my = y.iter().sum::<f64>() / y.len() as f64;
    let mut cross = 0.0;
    let mut sx = 0.0;
    let mut sy = 0.0;
    for (&a, &b) in x.iter().zip(y) {
        cross += (a - mx) * (b - my);
        sx += (a - mx) * (a - mx);
        sy += (b - my) * (b - my);
    }
    cross / (sx * sy).sqrt()
}

#[test]
fn rng_stream_and_gaussian_sampler_match_frozen_scipy_battery() {
    let expected = fixture("rng_gaussian");
    assert_eq!(expected["reference"]["available"].as_bool(), Some(true));
    let n = expected["generation"]["n"].as_u64().unwrap() as usize;
    let uniform_seed = expected["generation"]["uniform_seed"].as_u64().unwrap();
    let normal_seed = expected["generation"]["normal_seed"].as_u64().unwrap();

    let mut uniform_rng = CausalRng::from_seed(uniform_seed);
    let uniforms: Vec<f64> = (0..n).map(|_| uniform_rng.next_f64()).collect();
    let mut normal_rng = CausalRng::from_seed(normal_seed);
    let mut normals = vec![0.0; n];
    fill_standard_normal(&mut normal_rng, &mut normals);

    let (uniform_mean, uniform_variance) = mean_var(&uniforms);
    assert!(close(uniform_mean, expected["uniform"]["mean"].as_f64().unwrap(), 1e-12, 1e-12));
    assert!(close(
        uniform_variance,
        expected["uniform"]["population_variance"].as_f64().unwrap(),
        1e-12,
        1e-12
    ));
    let lag1 = correlation(&uniforms[..n - 1], &uniforms[1..]);
    assert!(close(lag1, expected["uniform"]["lag1_correlation"].as_f64().unwrap(), 1e-12, 1e-12));

    let mut bins = [0usize; 20];
    for &u in &uniforms {
        let bin = ((u * 20.0).floor() as i32).clamp(0, 19);
        bins[usize::try_from(bin).expect("bin in 0..20")] += 1;
    }
    let oracle_bins: Vec<usize> = expected["uniform"]["bin20_counts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    assert_eq!(bins.as_slice(), oracle_bins);

    // The screening p-values below are read from the fixture, so the statistics they come from
    // are recomputed here from the product stream: bin and pair chi-squares and the uniform
    // Kolmogorov-Smirnov distance must equal the fixture statistics.
    let count = n as f64;
    let bin_chi: f64 =
        bins.iter().map(|&c| (c as f64 - count / 20.0).powi(2) / (count / 20.0)).sum();
    assert!(close(bin_chi, expected["uniform"]["bin20_chi_square"].as_f64().unwrap(), 1e-9, 1e-9));
    let mut cells = [[0usize; 10]; 10];
    for pair in uniforms.chunks_exact(2) {
        #[allow(clippy::cast_sign_loss, reason = "uniform draws are nonnegative")]
        let row = ((pair[0] * 10.0) as usize).min(9);
        #[allow(clippy::cast_sign_loss, reason = "uniform draws are nonnegative")]
        let column = ((pair[1] * 10.0) as usize).min(9);
        cells[row][column] += 1;
    }
    let expected_cell = (n / 2) as f64 / 100.0;
    let pair_chi: f64 =
        cells.iter().flatten().map(|&c| (c as f64 - expected_cell).powi(2) / expected_cell).sum();
    assert!(close(
        pair_chi,
        expected["uniform"]["pair_10x10_chi_square"].as_f64().unwrap(),
        1e-9,
        1e-9
    ));
    let mut sorted = uniforms.clone();
    sorted.sort_by(f64::total_cmp);
    let distance = sorted
        .iter()
        .enumerate()
        .map(|(i, &u)| ((i + 1) as f64 / count - u).max(u - i as f64 / count))
        .fold(0.0, f64::max);
    assert!(close(distance, expected["uniform"]["ks_statistic"].as_f64().unwrap(), 1e-12, 1e-12));

    let (normal_mean, normal_variance) = mean_var(&normals);
    assert!(close(normal_mean, expected["normal"]["mean"].as_f64().unwrap(), 1e-12, 1e-12));
    assert!(close(
        normal_variance,
        expected["normal"]["population_variance"].as_f64().unwrap(),
        1e-12,
        1e-12
    ));
    for (threshold, key) in [(1.0, "gt_1"), (2.0, "gt_2"), (3.0, "gt_3")] {
        let actual = normals.iter().filter(|&&z| z.abs() > threshold).count();
        let oracle = expected["normal"]["absolute_tail_counts"][key].as_u64().unwrap() as usize;
        assert_eq!(actual, oracle, "{key}");
    }

    let acceptance = &expected["acceptance"];
    assert!(
        expected["uniform"]["ks_p_value"].as_f64().unwrap()
            >= acceptance["uniform_ks_p_min"].as_f64().unwrap()
    );
    assert!(
        expected["uniform"]["bin20_p_value"].as_f64().unwrap()
            >= acceptance["uniform_bin20_p_min"].as_f64().unwrap()
    );
    assert!(
        expected["uniform"]["pair_10x10_p_value"].as_f64().unwrap()
            >= acceptance["uniform_pair_p_min"].as_f64().unwrap()
    );
    assert!(
        expected["normal"]["ks_p_value"].as_f64().unwrap()
            >= acceptance["normal_ks_p_min"].as_f64().unwrap()
    );
    assert!(
        expected["normal"]["normaltest_p_value"].as_f64().unwrap()
            >= acceptance["normaltest_p_min"].as_f64().unwrap()
    );
}
