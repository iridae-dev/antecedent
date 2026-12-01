//! Engineering tests of the surface `mechanism_ridge_exact.rs` covers. `mechanism_ridge_exact.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_estimate::mechanism_discrepancy::{
    DiscrepancyOptions, MechanismMeasurement, ParentSpec, PopulationSample, SampleDependence,
    test_mechanism_discrepancy,
};
use antecedent_estimate::posterior_mean::{PosteriorRequest, mechanism_coefficient_posterior};

const TOLERANCE: f64 = 1e-10;

fn close(actual: f64, expected: f64, what: &str) {
    assert!((actual - expected).abs() <= TOLERANCE, "{what}: {actual} vs {expected}");
}

fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&i, &j| a[i][col].abs().partial_cmp(&a[j][col].abs()).unwrap())
            .unwrap();
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in col + 1..n {
            let factor = a[row][col] / a[col][col];
            for k in col..n {
                let delta = factor * a[col][k];
                a[row][k] -= delta;
            }
            let delta = factor * b[col];
            b[row] -= delta;
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let tail: f64 = (row + 1..n).map(|k| a[row][k] * x[k]).sum();
        x[row] = (b[row] - tail) / a[row][row];
    }
    x
}

/// Ordinary least squares on explicit design rows (intercept column included).
fn ols(rows: &[Vec<f64>], y: &[f64]) -> Vec<f64> {
    let p = rows[0].len();
    let mut gram = vec![vec![0.0; p]; p];
    let mut rhs = vec![0.0; p];
    for (row, target) in rows.iter().zip(y) {
        for i in 0..p {
            rhs[i] += row[i] * target;
            for j in 0..p {
                gram[i][j] += row[i] * row[j];
            }
        }
    }
    solve(gram, rhs)
}

/// Ridge posterior mean by data augmentation, with the OLS residual variance plugged in.
fn augmented_ridge(parents: &[&[f64]], y: &[f64], scale: f64) -> Vec<f64> {
    let n = y.len();
    let p = parents.len() + 1;
    let rows: Vec<Vec<f64>> = (0..n)
        .map(|i| std::iter::once(1.0).chain(parents.iter().map(|column| column[i])).collect())
        .collect();
    let fit = ols(&rows, y);
    let rss: f64 = rows
        .iter()
        .zip(y)
        .map(|(row, target)| {
            let predicted: f64 = row.iter().zip(&fit).map(|(x, b)| x * b).sum();
            (target - predicted).powi(2)
        })
        .sum();
    let sigma2 = rss / (n - p) as f64;
    let lambda = sigma2 / (scale * scale);
    let mut augmented = rows;
    let mut targets = y.to_vec();
    for slope in 1..p {
        let mut pseudo = vec![0.0; p];
        pseudo[slope] = lambda.sqrt();
        augmented.push(pseudo);
        targets.push(0.0);
    }
    ols(&augmented, &targets)
}

fn measurement(parents: &[&str]) -> MechanismMeasurement {
    MechanismMeasurement {
        node: "V".into(),
        node_unit: "mg".into(),
        parents: parents
            .iter()
            .map(|name| ParentSpec { name: (*name).into(), unit: "u".into() })
            .collect(),
        protocol_id: "protocol-1".into(),
    }
}

fn sample(label: &str, y: &[f64], parents: &[(&str, &[f64])]) -> PopulationSample {
    let names: Vec<&str> = parents.iter().map(|(name, _)| *name).collect();
    PopulationSample {
        label: label.into(),
        measurement: measurement(&names),
        outcome: y.to_vec(),
        parent_values: parents.iter().map(|(_, values)| values.to_vec()).collect(),
        unit_ids: vec![],
    }
}

fn options() -> DiscrepancyOptions {
    DiscrepancyOptions {
        compare_intercept: true,
        alpha: 0.05,
        power: 0.8,
        dependence: SampleDependence::Independent,
    }
}

/// Source posterior mean through the discrepancy route, for each prior scale.
fn route_posterior(source: &PopulationSample, target: &PopulationSample, scale: f64) -> Vec<f64> {
    let result = test_mechanism_discrepancy(source, target, &options()).unwrap();
    mechanism_coefficient_posterior(
        &result.source_summary,
        PosteriorRequest::IndependentNormal { scale },
    )
    .unwrap()
}

#[test]
fn two_parent_mechanism_posterior_is_the_exact_ridge_solution() {
    let a = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    let b = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    let ys = [3.0, 2.0, 5.0, 1.0, 0.0, 4.5];
    let yt = [4.5, 2.5, 6.5, 1.0, 0.0, 5.0];
    let source = sample("source", &ys, &[("a", &a), ("b", &b)]);
    let target = sample("target", &yt, &[("a", &a), ("b", &b)]);
    for scale in [0.5, 1.0, 3.0] {
        let posterior = route_posterior(&source, &target, scale);
        let augmented = augmented_ridge(&[&a, &b], &ys, scale);
        assert_eq!(posterior.len(), 3);
        for (index, (got, want)) in posterior.iter().zip(&augmented).enumerate() {
            close(*got, *want, &format!("coefficient {index}, s = {scale}"));
        }
    }
    // The slope vector at a small prior scale is strictly shorter than at a large one.
    let norm = |v: &[f64]| v[1] * v[1] + v[2] * v[2];
    let tight = route_posterior(&source, &target, 0.5);
    let loose = route_posterior(&source, &target, 3.0);
    assert!(norm(&tight) < norm(&loose));
}
