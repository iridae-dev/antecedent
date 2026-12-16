//! Dense row-major helpers for the state-space kernel.
//!
//! Every matrix is a flat `Vec<f64>` in row-major order. Nothing here allocates inside a
//! per-period loop of the kernel: callers pass output buffers.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::error::ModelError;

pub(super) fn shape(message: String) -> ModelError {
    ModelError::Shape { message }
}

pub(super) fn numerical(message: String) -> ModelError {
    ModelError::Numerical { message }
}

/// `out = a * b` for `a` of `m x k` and `b` of `k x n`. `out` has `m * n` entries and is
/// overwritten.
pub(super) fn matmul(a: &[f64], m: usize, k: usize, b: &[f64], n: usize, out: &mut [f64]) {
    out[..m * n].fill(0.0);
    for i in 0..m {
        for p in 0..k {
            let aip = a[i * k + p];
            if aip.abs() <= 0.0 {
                continue;
            }
            for j in 0..n {
                out[i * n + j] += aip * b[p * n + j];
            }
        }
    }
}

/// `out = a * b'` for `a` of `m x k` and `b` of `n x k`. `out` has `m * n` entries and is
/// overwritten.
pub(super) fn matmul_nt(a: &[f64], m: usize, k: usize, b: &[f64], n: usize, out: &mut [f64]) {
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            for p in 0..k {
                sum += a[i * k + p] * b[j * k + p];
            }
            out[i * n + j] = sum;
        }
    }
}

/// The transpose of an `m x n` matrix.
#[cfg(test)]
pub(super) fn transpose(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            out[j * m + i] = a[i * n + j];
        }
    }
    out
}

/// `out = a' x` for `a` of `m x n` and `x` of length `m`; `out` has length `n`.
pub(super) fn matvec_t(a: &[f64], m: usize, n: usize, x: &[f64], out: &mut [f64]) {
    out[..n].fill(0.0);
    for i in 0..m {
        let xi = x[i];
        if xi.abs() <= 0.0 {
            continue;
        }
        for j in 0..n {
            out[j] += a[i * n + j] * xi;
        }
    }
}

/// Replace a square matrix by `(a + a') / 2`.
pub(super) fn symmetrize(a: &mut [f64], n: usize) {
    for i in 0..n {
        for j in 0..i {
            let mean = 0.5 * (a[i * n + j] + a[j * n + i]);
            a[i * n + j] = mean;
            a[j * n + i] = mean;
        }
    }
}

/// The largest diagonal entry of a square matrix (zero for an empty matrix).
pub(super) fn max_diagonal(a: &[f64], n: usize) -> f64 {
    let mut best = 0.0_f64;
    for i in 0..n {
        best = best.max(a[i * n + i]);
    }
    best
}

/// A lower-triangular `l` with `l l' = a` for a symmetric positive semidefinite `a`.
///
/// A pivot at or below `1e-12` of the largest diagonal entry is treated as zero and its column
/// is left zero, which is exact for a semidefinite matrix; the column of `a` below such a
/// pivot must then vanish, otherwise `a` is not semidefinite. Returns `None` for a non-finite
/// entry, a negative pivot beyond that tolerance, or a column that does not vanish.
pub(super) fn psd_factor(a: &[f64], n: usize) -> Option<Vec<f64>> {
    if n.checked_mul(n) != Some(a.len()) || a.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let scale = max_diagonal(a, n);
    let tol = 1e-12 * scale;
    let mut l = vec![0.0_f64; n * n];
    for j in 0..n {
        let mut pivot = a[j * n + j];
        for k in 0..j {
            pivot -= l[j * n + k] * l[j * n + k];
        }
        if pivot < -tol {
            return None;
        }
        // Use the unused upper triangle as contiguous column scratch.
        // Each residual sees exactly the original sequence of subtractions.
        let (previous, rest) = l.split_at_mut(j * n);
        let (current, below) = rest.split_at_mut(n);
        let (prefix, residuals) = current.split_at_mut(j + 1);
        for (sum, row) in residuals.iter_mut().zip(a[(j + 1) * n..].chunks_exact(n)) {
            *sum = row[j];
        }
        for (&weight, col) in prefix.iter().zip(previous.chunks_exact(n)) {
            for (sum, &entry) in residuals.iter_mut().zip(&col[j + 1..]) {
                *sum -= entry * weight;
            }
        }
        if pivot > tol {
            let root = pivot.sqrt();
            prefix[j] = root;
            for (sum, row) in residuals.iter_mut().zip(below.chunks_exact_mut(n)) {
                *sum /= root;
                row[j] = *sum;
            }
        } else {
            if residuals.iter().any(|sum| sum.abs() > 1e-9 * scale) {
                return None;
            }
            residuals.fill(0.0);
        }
    }
    for (i, row) in l.chunks_exact_mut(n.max(1)).enumerate() {
        row[i + 1..].fill(0.0);
    }
    Some(l)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "the products are the exact integers of the 2 by 2 fixture"
    )]
    fn matmul_and_transposed_products_agree_with_hand_values() {
        // [[1,2],[3,4]] * [[5,6],[7,8]] = [[19,22],[43,50]]
        let a = [1.0, 2.0, 3.0, 4.0];
        let b = [5.0, 6.0, 7.0, 8.0];
        let mut out = [0.0; 4];
        matmul(&a, 2, 2, &b, 2, &mut out);
        assert_eq!(out, [19.0, 22.0, 43.0, 50.0]);
        // a * b' = [[1*5+2*6, 1*7+2*8],[3*5+4*6, 3*7+4*8]] = [[17,23],[39,53]]
        matmul_nt(&a, 2, 2, &b, 2, &mut out);
        assert_eq!(out, [17.0, 23.0, 39.0, 53.0]);
        assert_eq!(transpose(&a, 2, 2), vec![1.0, 3.0, 2.0, 4.0]);
        // a' * [1, 1] = [4, 6]
        let mut v = [0.0; 2];
        matvec_t(&a, 2, 2, &[1.0, 1.0], &mut v);
        assert_eq!(v, [4.0, 6.0]);
    }

    #[test]
    fn psd_factor_handles_singular_and_refuses_indefinite() {
        // [[1,1],[1,1]] = l l' with l = [[1,0],[1,0]].
        let l = psd_factor(&[1.0, 1.0, 1.0, 1.0], 2).expect("semidefinite");
        assert!((l[0] - 1.0).abs() < 1e-15 && (l[2] - 1.0).abs() < 1e-15);
        assert!(l[1].abs() < 1e-15 && l[3].abs() < 1e-15);
        // The zero matrix factors to zero.
        assert_eq!(psd_factor(&[0.0; 4], 2).expect("zero"), vec![0.0; 4]);
        // [[1,2],[2,1]] has eigenvalue -1.
        assert!(psd_factor(&[1.0, 2.0, 2.0, 1.0], 2).is_none());
        // diag(1, 0) with an off-diagonal entry under the zero pivot is not semidefinite.
        assert!(psd_factor(&[0.0, 1.0, 1.0, 1.0], 2).is_none());
        // [[4,2],[2,3]]: l = [[2,0],[1,sqrt 2]].
        let l = psd_factor(&[4.0, 2.0, 2.0, 3.0], 2).expect("definite");
        assert!((l[0] - 2.0).abs() < 1e-15);
        assert!((l[2] - 1.0).abs() < 1e-15);
        assert!((l[3] - 2.0_f64.sqrt()).abs() < 1e-15);
    }
    fn scalar_factor(a: &[f64], n: usize) -> Option<Vec<f64>> {
        if n.checked_mul(n) != Some(a.len()) || a.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let scale = max_diagonal(a, n);
        let tol = 1e-12 * scale;
        let mut l = vec![0.0_f64; n * n];
        for j in 0..n {
            let mut pivot = a[j * n + j];
            for k in 0..j {
                pivot -= l[j * n + k] * l[j * n + k];
            }
            if pivot < -tol {
                return None;
            }
            if pivot > tol {
                let root = pivot.sqrt();
                l[j * n + j] = root;
                for i in (j + 1)..n {
                    let mut sum = a[i * n + j];
                    for k in 0..j {
                        sum -= l[i * n + k] * l[j * n + k];
                    }
                    l[i * n + j] = sum / root;
                }
            } else {
                for i in (j + 1)..n {
                    let mut sum = a[i * n + j];
                    for k in 0..j {
                        sum -= l[i * n + k] * l[j * n + k];
                    }
                    if sum.abs() > 1e-9 * scale {
                        return None;
                    }
                }
            }
        }
        Some(l)
    }

    #[test]
    fn psd_column_scratch_matches_scalar_factor_bits() {
        for n in [0usize, 1, 3, 7, 8, 17, 64, 129] {
            for rank in [0, n / 2, n] {
                let mut a = vec![0.0; n * n];
                for i in 0..n {
                    for j in 0..=i {
                        let term = |r: usize, k: usize| ((r * 47 + k * 13 + r * k) as f64).sin();
                        a[i * n + j] = (0..rank).map(|k| term(i, k) * term(j, k)).sum();
                    }
                }
                for delta in [0.0, 1e-12, 0.5, -1.0] {
                    let mut b = a.clone();
                    for i in 0..n {
                        b[i * n + i] += delta;
                    }
                    let bits = |v: Vec<f64>| v.into_iter().map(f64::to_bits).collect::<Vec<_>>();
                    assert_eq!(psd_factor(&b, n).map(bits), scalar_factor(&b, n).map(bits));
                }
            }
        }
    }
}
