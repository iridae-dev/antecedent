//! Ordered covariance and cluster sandwich calculations for conditional choice models.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

pub(super) fn symmetrise(m: &mut [f64], p: usize) {
    for i in 0..p {
        for j in 0..i {
            let mean = 0.5 * (m[i * p + j] + m[j * p + i]);
            m[i * p + j] = mean;
            m[j * p + i] = mean;
        }
    }
}

/// `A B` for row-major `p x p` matrices.
fn matmul(a: &[f64], b: &[f64], p: usize) -> Vec<f64> {
    let mut out = vec![0.0; p * p];
    for i in 0..p {
        for k in 0..p {
            let aik = a[i * p + k];
            for j in 0..p {
                out[i * p + j] += aik * b[k * p + j];
            }
        }
    }
    out
}

/// `C / (C - 1) H^-1 (sum_c s_c s_c') H^-1`, with `s_c` the sum of the per-set scores of cluster
/// `c` and `C` the number of clusters. Clusters are visited in ascending label order.
pub(super) fn cluster_sandwich(
    covariance: &[f64],
    set_scores: &[f64],
    clusters: &[u32],
    p: usize,
) -> Vec<f64> {
    let mut sums: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
    for (s, &label) in clusters.iter().enumerate() {
        let entry = sums.entry(label).or_insert_with(|| vec![0.0; p]);
        for (e, v) in entry.iter_mut().zip(&set_scores[s * p..(s + 1) * p]) {
            *e += v;
        }
    }
    let mut meat = vec![0.0; p * p];
    for score in sums.values() {
        for i in 0..p {
            for j in 0..p {
                meat[i * p + j] += score[i] * score[j];
            }
        }
    }
    let mut sandwich = matmul(&matmul(covariance, &meat, p), covariance, p);
    symmetrise(&mut sandwich, p);
    let correction = finite_cluster_correction(sums.len());
    for value in &mut sandwich {
        *value *= correction;
    }
    sandwich
}

/// `C / (C - 1)` for `C` clusters, one for a single cluster: the finite-cluster correction of the
/// sandwich for a maximum-likelihood estimator (Cameron and Miller, 2015, *A Practitioner's
/// Guide to Cluster-Robust Inference*).
#[allow(clippy::cast_precision_loss, reason = "cluster counts are far below 2^53")]
fn finite_cluster_correction(clusters: usize) -> f64 {
    if clusters < 2 { 1.0 } else { clusters as f64 / (clusters as f64 - 1.0) }
}
