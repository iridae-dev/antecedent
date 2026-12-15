//! Symmetric equilibration and Gauss-Jordan elimination.
//!
//! One pivot policy for partial-correlation solves, dense inversion, and the
//! conjugate posterior precision.
//!
//! # Pivot policy
//!
//! 1. **Scales.** For a finite positive diagonal `a_ii`, `d_i` is the power of
//!    two nearest `sqrt(a_ii)` (`2^{round(1/2 log2 a_ii)}`, exponent clamped to
//!    `[-1000, 1000]`). A power of two divides exactly in `f64`. Any other
//!    diagonal uses `d_i = 1`.
//! 2. **Equilibrated matrix.** `B = D^{-1} A D^{-1}`.
//! 3. **Elimination.** Gauss-Jordan with partial pivoting. The scale `s` is
//!    `max_i |b_ii|` when that is positive, and `max_ij |b_ij|` when every
//!    diagonal is zero, so a zero diagonal with a real off-diagonal pivot is
//!    not declared singular before pivoting. The matrix is singular when `s`
//!    is non-finite or not positive, or when the best remaining pivot is
//!    non-finite or `<= EQUILIBRATED_PIVOT_FLOOR * s` (`1e-12`). Equality with
//!    the floor is singular. On a partial-correlation Gram the diagonal is
//!    already 1, so `s` is that diagonal and the elimination matches the
//!    previous in-place solver.
//! 4. **Undo.** `x = D^{-1} x_tilde`. An inverse is `A^{-1} = D^{-1} B^{-1} D^{-1}`.
//!
//! Cholesky keeps its own `64 eps` floor. That is a different algorithm.
//! [`invert_square`] and [`gauss_jordan_solve`] on the same equilibrated
//! entries share this accept/reject predicate.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

/// Pivot floor on a matrix whose diagonal is order 1.
///
/// Multiplied by the scale inside [`gauss_jordan_solve`].
pub const EQUILIBRATED_PIVOT_FLOOR: f64 = 1e-12;

/// Diagonal scales `D` for `B = D^{-1} A D^{-1}`.
///
/// `a` is row-major `n x n`. A short buffer yields an empty vector.
#[must_use]
pub fn symmetric_scales(a: &[f64], n: usize) -> Vec<f64> {
    let nn = n.saturating_mul(n);
    if n == 0 || a.len() < nn {
        return Vec::new();
    }
    (0..n)
        .map(|j| {
            let diag = a[j * n + j];
            if diag.is_finite() && diag > 0.0 {
                2.0_f64.powi(sqrt_scale_exponent(diag))
            } else {
                1.0
            }
        })
        .collect()
}

/// Power-of-two exponent of `sqrt(diag)`.
///
/// Away from a half-integer this is `(0.5 * log2(diag)).round()`, so ordinary
/// diagonals keep that scale. Within `1e-8` of a tie the binary exponent decides,
/// because `log2` of a value next to a power of two can round onto the wrong side.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the exponent is clamped to [-1000, 1000] before it is cast"
)]
fn sqrt_scale_exponent(diag: f64) -> i32 {
    let approx = (0.5 * diag.log2()).round();
    if !diag.is_normal() {
        return approx.clamp(-1000.0, 1000.0) as i32;
    }
    let half = 0.5 * diag.log2();
    let frac = half - half.floor();
    if (frac - 0.5).abs() > 1e-8 {
        return approx.clamp(-1000.0, 1000.0) as i32;
    }
    let bits = diag.to_bits();
    let exp = ((bits >> 52) as i32 & 0x7ff) - 1023;
    let mant = bits & ((1_u64 << 52) - 1);
    let correct = if mant == 0 {
        round_half_away(f64::from(exp) * 0.5)
    } else if exp >= 0 {
        if exp % 2 == 0 { exp / 2 } else { exp / 2 + 1 }
    } else if exp % 2 == 0 {
        exp / 2
    } else {
        (exp + 1) / 2
    };
    correct.clamp(-1000, 1000)
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "half-log exponents of a finite f64 lie well inside i32"
)]
fn round_half_away(value: f64) -> i32 {
    value.round() as i32
}

/// Write `B = D^{-1} A D^{-1}` into `out`.
pub fn equilibrate_into(a: &[f64], scales: &[f64], n: usize, out: &mut [f64]) {
    let nn = n.saturating_mul(n);
    if scales.len() < n || a.len() < nn || out.len() < nn {
        return;
    }
    for i in 0..n {
        for j in 0..n {
            // Use one division when the scale product is representable. This preserves
            // mixed-scale entries that successive division could underflow prematurely.
            // Fall back to dividing by the larger scale first only when the product
            // itself overflows or underflows.
            out[i * n + j] = divide_by_scale_pair(a[i * n + j], scales[i], scales[j]);
        }
    }
}

/// Divide by two positive scales without losing a representable result to the scale product.
#[must_use]
pub fn divide_by_scale_pair(value: f64, left: f64, right: f64) -> f64 {
    let product = left * right;
    if product.is_finite() && product > 0.0 {
        value / product
    } else if left >= right {
        value / left / right
    } else {
        value / right / left
    }
}

/// In-place Gauss-Jordan with partial pivoting on `nrhs` right-hand sides.
///
/// Right-hand side `k` occupies `rhs[k * n .. (k + 1) * n]`. Returns `false`
/// when the pivot policy declares the matrix singular.
#[must_use]
pub fn gauss_jordan_solve(a: &mut [f64], rhs: &mut [f64], n: usize, nrhs: usize) -> bool {
    gauss_jordan_solve_with_pivot(a, rhs, n, nrhs).is_some()
}

/// [`gauss_jordan_solve`] that also reports the smallest accepted pivot as a fraction of the
/// matrix scale (the largest diagonal magnitude). `None` exactly when the solve refuses.
///
/// For a unit-diagonal Gram this is an inexpensive conditioning indicator: a small value
/// means the matrix is close to the refusal floor and the solution has lost digits.
#[must_use]
pub fn gauss_jordan_solve_with_pivot(
    a: &mut [f64],
    rhs: &mut [f64],
    n: usize,
    nrhs: usize,
) -> Option<f64> {
    eliminate::<true, false>(a, rhs, n, nrhs)
}

// Public callers observe the entire reduced matrix. Private solves discard
// it, so they only need the active suffix: completed columns never feed
// later pivot searches, factors, or right-hand sides.
fn eliminate<const KEEP_MATRIX: bool, const ROW_RHS: bool>(
    a: &mut [f64],
    rhs: &mut [f64],
    n: usize,
    nrhs: usize,
) -> Option<f64> {
    // Inversion starts with identity in either layout. Keep its RHS rows
    // contiguous during elimination and unscale the result in place.
    let index = |row: usize, k: usize| if ROW_RHS { row * nrhs + k } else { k * n + row };
    let nn = n.saturating_mul(n);
    if n == 0 || a.len() < nn || rhs.len() < nrhs.saturating_mul(n) {
        return None;
    }
    let rhs_cells = n.saturating_mul(nrhs);
    if a[..nn].iter().chain(&rhs[..rhs_cells]).any(|value| !value.is_finite()) {
        return None;
    }
    let mut diag_scale = 0.0_f64;
    let mut entry_scale = 0.0_f64;
    for i in 0..n {
        diag_scale = diag_scale.max(a[i * n + i].abs());
        for j in 0..n {
            entry_scale = entry_scale.max(a[i * n + j].abs());
        }
    }
    let scale = if diag_scale > 0.0 { diag_scale } else { entry_scale };
    if !(scale.is_finite() && scale > 0.0) {
        return None;
    }
    let tol = EQUILIBRATED_PIVOT_FLOOR * scale;
    let mut smallest = f64::INFINITY;
    for col in 0..n {
        let mut best_row = col;
        let mut best = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > best {
                best = v;
                best_row = row;
            }
        }
        if !best.is_finite() || best <= tol {
            return None;
        }
        smallest = smallest.min(best);
        if best_row != col {
            for j in 0..n {
                a.swap(col * n + j, best_row * n + j);
            }
            for k in 0..nrhs {
                rhs.swap(index(col, k), index(best_row, k));
            }
        }
        let pivot = a[col * n + col];
        for j in (if KEEP_MATRIX { 0 } else { col })..n {
            a[col * n + j] /= pivot;
        }
        for k in 0..nrhs {
            rhs[index(col, k)] /= pivot;
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = a[row * n + col];
            let first = if KEEP_MATRIX { 0 } else { col + 1 };
            for j in first..n {
                a[row * n + j] =
                    crate::numeric::cancel_axpy(a[row * n + j], factor, a[col * n + j]);
            }
            for k in 0..nrhs {
                rhs[index(row, k)] =
                    crate::numeric::cancel_axpy(rhs[index(row, k)], factor, rhs[index(col, k)]);
            }
        }
    }
    if a[..nn].iter().chain(&rhs[..rhs_cells]).any(|value| !value.is_finite()) {
        return None;
    }
    Some(smallest / scale)
}

/// Invert a small dense row-major matrix.
///
/// Equilibrates with [`symmetric_scales`], inverts with [`gauss_jordan_solve`],
/// and unscales. `None` on a short or non-finite buffer, a zero dimension, or a
/// singular pivot under the module policy, or an inverse that is not representable as
/// finite `f64` values.
#[must_use]
pub fn invert_square(a_in: &[f64], n: usize) -> Option<Vec<f64>> {
    let nn = n.checked_mul(n)?;
    if n == 0 || a_in.len() < nn || a_in[..nn].iter().any(|v| !v.is_finite()) {
        return None;
    }
    let scales = symmetric_scales(a_in, n);
    if scales.len() != n || scales.iter().any(|d| !(d.is_finite() && *d > 0.0)) {
        return None;
    }
    let mut a = vec![0.0; nn];
    equilibrate_into(a_in, &scales, n, &mut a);
    let mut rhs = vec![0.0; nn];
    for j in 0..n {
        rhs[j * n + j] = 1.0;
    }
    eliminate::<false, true>(&mut a, &mut rhs, n, n)?;
    let mut inv = rhs;
    for i in 0..n {
        for j in 0..n {
            // As above, do not form a scale product that can overflow.
            inv[i * n + j] = divide_by_scale_pair(inv[i * n + j], scales[i], scales[j]);
        }
    }
    if inv.iter().any(|value| !value.is_finite()) {
        return None;
    }
    Some(inv)
}

/// Solve `A x = b` for a small dense row-major matrix without forming its inverse.
///
/// The same equilibration and pivot policy as [`invert_square`], so the two refuse the same
/// matrices; the solution is the elimination applied to `b` directly, not the inverse
/// multiplied by `b`, so it can differ from `invert_square(a) * b` in the last bits. `None` on a
/// short or non-finite buffer, a zero dimension, a singular pivot, or a solution that is not
/// finite.
///
/// Internal to compiled execution; not a supported entry point.
#[doc(hidden)]
#[must_use]
pub fn solve_square(a_in: &[f64], n: usize, b: &[f64]) -> Option<Vec<f64>> {
    let nn = n.checked_mul(n)?;
    if n == 0
        || a_in.len() < nn
        || b.len() < n
        || a_in[..nn].iter().chain(&b[..n]).any(|v| !v.is_finite())
    {
        return None;
    }
    let scales = symmetric_scales(a_in, n);
    if scales.len() != n || scales.iter().any(|d| !(d.is_finite() && *d > 0.0)) {
        return None;
    }
    let mut a = vec![0.0; nn];
    equilibrate_into(a_in, &scales, n, &mut a);
    let mut rhs: Vec<f64> =
        b[..n].iter().zip(&scales).map(|(value, scale)| value / scale).collect();
    eliminate::<false, false>(&mut a, &mut rhs, n, 1)?;
    let x: Vec<f64> = rhs.iter().zip(&scales).map(|(value, scale)| value / scale).collect();
    x.iter().all(|value| value.is_finite()).then_some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve_square_matches_the_inverse_product_and_refuses_the_same_matrices() {
        let a = [100.0, 1.5e8, -2.0, 1.5e8, 9e14, 3.0, -2.0, 3.0, 5.0];
        let b = [1.0, -2.0, 0.5];
        let inverse = invert_square(&a, 3).unwrap();
        let x = solve_square(&a, 3, &b).unwrap();
        for i in 0..3 {
            let product: f64 = (0..3).map(|j| inverse[i * 3 + j] * b[j]).sum();
            assert!((x[i] - product).abs() <= 1e-9 * product.abs().max(x[i].abs()).max(1e-300));
        }
        let singular = [1.0, 2.0, 2.0, 4.0];
        assert!(invert_square(&singular, 2).is_none());
        assert!(solve_square(&singular, 2, &[1.0, 1.0]).is_none());
        assert!(solve_square(&[1.0, 0.0, 0.0, 1.0], 2, &[1.0]).is_none());
    }

    #[test]
    fn solve_refuses_nonfinite_entries_and_unrepresentable_solutions() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for slot in 0..4 {
                let mut matrix = [1.0, 0.0, 0.0, 1.0];
                matrix[slot] = value;
                assert!(
                    gauss_jordan_solve_with_pivot(&mut matrix, &mut [1.0, 2.0], 2, 1).is_none()
                );
            }
            assert!(
                gauss_jordan_solve_with_pivot(&mut [1.0, 0.0, 0.0, 1.0], &mut [value, 1.0], 2, 1)
                    .is_none()
            );
        }
        assert!(gauss_jordan_solve_with_pivot(&mut [1e-300], &mut [1e300], 1, 1).is_none());
        let mut rhs = [3.0, 4.0];
        assert!(gauss_jordan_solve_with_pivot(&mut [1.0, 0.0, 0.0, 1.0], &mut rhs, 2, 1).is_some());
        assert_eq!(rhs.map(f64::to_bits), [3.0_f64, 4.0].map(f64::to_bits));
    }

    #[test]
    fn power_of_two_scales_match_the_conjugate_formula() {
        let a = [100.0, 0.0, 0.0, 9e14];
        assert_eq!(symmetric_scales(&a, 2), [8.0, 2.0_f64.powi(25)]);
        assert_eq!(symmetric_scales(&[0.0, 1.0, 1.0, 4.0], 2), [1.0, 2.0]);
    }

    #[test]
    fn solve_with_pivot_reports_the_smallest_relative_pivot() {
        let mut a = [1.0, 0.0, 0.0, 1e-6];
        let mut rhs = [1.0, 1.0];
        let pivot = gauss_jordan_solve_with_pivot(&mut a, &mut rhs, 2, 1).expect("regular");
        assert_eq!(pivot.to_bits(), 1e-6_f64.to_bits());
        assert_eq!(rhs.map(f64::to_bits), [1.0_f64, 1e6].map(f64::to_bits));
        let mut singular = [1.0, 0.0, 0.0, 1e-13];
        assert!(gauss_jordan_solve_with_pivot(&mut singular, &mut [1.0, 1.0], 2, 1).is_none());
        assert!(!gauss_jordan_solve(&mut [1.0, 0.0, 0.0, 1e-13], &mut [1.0, 1.0], 2, 1));
    }

    #[test]
    fn invert_and_solve_agree_on_singularity() {
        let cases: &[&[f64]] = &[
            &[4.0, 1.0, 1.0, 3.0],
            &[100.0, 0.0, 0.0, 9e14],
            &[100.0, 1.5e8, 1.5e8, 9e14],
            &[1.0, 3e6, 3e6, 9e12],
            &[1e10, 1e10, 1e10, 1e10 + 1e-6],
            &[1.0, f64::NAN, f64::NAN, 1.0],
            &[0.0, 1.0, 1.0, 0.0],
        ];
        for a_in in cases {
            let inverted = invert_square(a_in, 2);
            let scales = symmetric_scales(a_in, 2);
            let mut b = vec![0.0; 4];
            equilibrate_into(a_in, &scales, 2, &mut b);
            let mut rhs = [1.0, 0.0];
            let solved = if a_in.iter().any(|v| !v.is_finite()) {
                false
            } else {
                gauss_jordan_solve(&mut b, &mut rhs, 2, 1)
            };
            assert_eq!(inverted.is_some(), solved, "verdict split on {a_in:?}");
        }
    }

    #[test]
    fn invert_square_handles_diagonal_and_permutation_edge_cases() {
        // (case, matrix, dimension, expected inverse or None, relative tolerance,
        // absolute tolerance where the expected entry is zero)
        #[allow(clippy::type_complexity)]
        let cases: [(&str, &[f64], usize, Option<&[f64]>, f64, f64); 6] = [
            (
                "heterogeneous diagonal stays exact",
                &[100.0, 0.0, 0.0, 9e14],
                2,
                Some(&[0.01, 0.0, 0.0, 1.0 / 9e14]),
                1e-13,
                1e-30,
            ),
            ("scale product overflows (1x1)", &[1e308], 1, Some(&[1e-308]), 1e-12, 0.0),
            (
                "scale product overflows (2x2)",
                &[1e308, 0.0, 0.0, 1e308],
                2,
                Some(&[1e-308, 0.0, 0.0, 1e-308]),
                1e-12,
                0.0,
            ),
            ("tiny diagonal with representable inverse", &[1e-308], 1, Some(&[1e308]), 1e-12, 0.0),
            ("tiny diagonal with unrepresentable inverse", &[1e-320], 1, None, 0.0, 0.0),
            (
                "zero-diagonal permutation",
                &[0.0, 1.0, 1.0, 0.0],
                2,
                Some(&[0.0, 1.0, 1.0, 0.0]),
                1e-15,
                1e-15,
            ),
        ];
        for (name, a, n, expected, rel, zero_tol) in cases {
            let inv = invert_square(a, n);
            let Some(expected) = expected else {
                assert!(inv.is_none(), "{name}: expected a refusal, got {inv:?}");
                continue;
            };
            let inv = inv.unwrap_or_else(|| panic!("{name}: expected an inverse"));
            assert_eq!(inv.len(), expected.len(), "{name}: {inv:?}");
            for (i, (got, want)) in inv.iter().zip(expected).enumerate() {
                let tol = if *want == 0.0 { zero_tol } else { rel * want.abs() };
                assert!(
                    got.is_finite() && (got - want).abs() <= tol,
                    "{name}: entry {i} is {got:e}, expected {want:e} (tol {tol:e}): {inv:?}"
                );
            }
        }
    }

    #[test]
    fn mixed_scales_preserve_representable_subnormal_entries() {
        let scales = [2.0_f64.powi(512), 2.0_f64.powi(-511)];
        let off_diagonal = 1e-320;
        let mut equilibrated = [0.0; 4];
        equilibrate_into(&[0.0, off_diagonal, off_diagonal, 0.0], &scales, 2, &mut equilibrated);

        let expected = off_diagonal / 2.0;
        assert!(
            equilibrated[1] > 0.0,
            "mixed-scale entry was prematurely underflowed: {equilibrated:?}"
        );
        assert_eq!(equilibrated[1].to_bits(), expected.to_bits());
        assert_eq!(equilibrated[2].to_bits(), expected.to_bits());
    }
}
