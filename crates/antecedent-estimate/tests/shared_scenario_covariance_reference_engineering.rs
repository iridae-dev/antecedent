//! Engineering tests of the surface `shared_scenario_covariance_reference.rs` covers. `shared_scenario_covariance_reference.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "tiny integer fixtures"
)]

use std::sync::{Arc, Mutex};

use antecedent_core::ExecutionContext;
use antecedent_estimate::scenario_covariance::{
    RowDependence, ScenarioRowEstimator, SharedRowBootstrapOptions,
    covariance_estimator_moments, shared_row_bootstrap_covariance,
};
use serde_json::Value;

fn reference() -> Value {
    serde_json::from_str(include_str!("oracle_data/shared_scenario_covariance_reference.json"))
        .unwrap()
}

fn near(got: f64, want: f64, scale: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-11 * (want.abs() + scale) + 1e-300,
        "{what}: {got} vs {want} (scale {scale})"
    );
}

fn units(n: usize) -> Vec<Arc<str>> {
    (0..n)
        .map(|i| {
            let id: Arc<str> = Arc::from(format!("u{i}"));
            id
        })
        .collect()
}

#[test]
fn moment_routine_matches_rational_reference() {
    let reference = reference();
    for case in reference["moment_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let rows = case["replicates"].as_array().unwrap();
        let k = rows[0].as_array().unwrap().len();
        let flat: Vec<f64> = rows
            .iter()
            .flat_map(|r| r.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()))
            .collect();
        let weights: Vec<f64> =
            case["weights"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        let (cov, var) = covariance_estimator_moments(
            &flat,
            &weights,
            k,
            case["correction"].as_f64().unwrap(),
            case["n_rows"].as_u64().unwrap() as usize,
        )
        .unwrap();
        for i in 0..k {
            for j in 0..k {
                near(
                    cov[i * k + j],
                    case["covariance"][i][j]["value"].as_f64().unwrap(),
                    1e-6,
                    name,
                );
                near(
                    var[i * k + j],
                    case["entry_sampling_variance"][i][j]["value"].as_f64().unwrap(),
                    1e-6,
                    name,
                );
            }
        }
    }
}

#[test]
fn bootstrap_covariance_equals_the_corrected_covariance_of_the_recorded_replicates() {
    // Integer-valued estimators, so the recomputation below is exact in i128.
    let a = [3_i64, 0, 5, 5, 1, 9];
    let b = [2_i64, 7, 0, 1, 1, 4];
    let n = a.len();
    let seen: Arc<Mutex<Vec<Vec<u32>>>> = Arc::default();
    let record = Arc::clone(&seen);
    let first = ScenarioRowEstimator::new("a", "snap", units(n), move |c: &[u32]| {
        record.lock().unwrap().push(c.to_vec());
        Ok(c.iter().zip(&a).map(|(&v, &w)| f64::from(v) * w as f64).sum())
    });
    let second = ScenarioRowEstimator::new("b", "snap", units(n), move |c: &[u32]| {
        Ok(c.iter().zip(&b).map(|(&v, &w)| f64::from(v) * w as f64).sum())
    })
    .with_dependence(RowDependence::SharedRows);
    let r = 500_usize;
    let options = SharedRowBootstrapOptions { replicates: r, seed: 17, max_failure_fraction: 0.0 };
    let got = shared_row_bootstrap_covariance(
        &[first, second],
        &options,
        &ExecutionContext::for_tests(1),
    )
    .unwrap();
    let counts = seen.lock().unwrap().clone();
    assert_eq!(counts.len(), r);
    let (mut sa, mut sb, mut saa, mut sab, mut sbb) = (0_i128, 0_i128, 0_i128, 0_i128, 0_i128);
    let mut per_row = vec![0_u64; n];
    for c in &counts {
        assert_eq!(c.iter().map(|&v| u64::from(v)).sum::<u64>(), n as u64);
        for (acc, &v) in per_row.iter_mut().zip(c) {
            *acc += u64::from(v);
        }
        let x: i128 = c.iter().zip(&a).map(|(&v, &w)| i128::from(v) * i128::from(w)).sum();
        let y: i128 = c.iter().zip(&b).map(|(&v, &w)| i128::from(v) * i128::from(w)).sum();
        sa += x;
        sb += y;
        saa += x * x;
        sab += x * y;
        sbb += y * y;
    }
    // Sum of (x - mean)(y - mean) = sxy - sx sy / R; covariance = that / (R - 1).
    let rr = r as i128;
    let cov = |sxy: i128, sx: i128, sy: i128| (rr * sxy - sx * sy) as f64 / (rr * (rr - 1)) as f64;
    near(got.entry(0, 0), cov(saa, sa, sa), 1.0, "var a");
    near(got.entry(0, 1), cov(sab, sa, sb), 1.0, "cov ab");
    near(got.entry(1, 1), cov(sbb, sb, sb), 1.0, "var b");
    near(got.means[0], sa as f64 / r as f64, 1.0, "mean a");
    // Each row is drawn with expected count one: 500 replicates give a standard deviation of
    // about 0.04 for the mean count; six of them is a deterministic sanity bound.
    for (i, total) in per_row.iter().enumerate() {
        let mean = *total as f64 / r as f64;
        assert!((mean - 1.0).abs() < 0.25, "row {i} mean count {mean}");
    }
}
