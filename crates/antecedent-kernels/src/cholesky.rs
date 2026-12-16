//! Dense Cholesky factorization of symmetric positive-definite matrices.
//!
//! The one implementation shared by the statistics and Bayesian crates. A pivot
//! must be finite and positive *and* not lost to cancellation relative to the
//! diagonal it was reduced from, so NaN input and numerically singular matrices
//! are refused instead of yielding a factor that looks valid.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

/// Why a Cholesky factorization was refused.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CholeskyError {
    /// The input or output buffer is shorter than `n²`.
    BufferTooShort,
    /// The pivot at `index` is NaN/infinite, non-positive, or no larger than
    /// rounding noise on the diagonal entry it was reduced from.
    NotPositiveDefinite {
        /// Zero-based diagonal position of the failing pivot.
        index: usize,
    },
}

// Four columns share an already solved prefix. Interleave the prefix
// reductions, then finish the dependent triangle one column at a time.
// The caller still commits entries in scalar order, including on refusal.
#[inline]
fn factor_prefix(a: &[f64], l: &[f64], n: usize, i: usize, j: usize) -> [f64; 4] {
    reduce_four(&a[i * n + j..], &l[i * n..i * n + j], l, n, j)
}

// Reduce four contiguous right-hand sides against consecutive factor rows.
#[inline]
fn reduce_four(dst: &[f64], x: &[f64], l: &[f64], n: usize, j: usize) -> [f64; 4] {
    let mut sums = [dst[0], dst[1], dst[2], dst[3]];
    let row = |r: usize| &l[r * n..r * n + j];
    let (b, c, d, e) = (row(j), row(j + 1), row(j + 2), row(j + 3));
    for k in 0..j {
        sums[0] -= x[k] * b[k];
        sums[1] -= x[k] * c[k];
        sums[2] -= x[k] * d[k];
        sums[3] -= x[k] * e[k];
    }
    sums
}

/// Lower-triangular Cholesky factor of an SPD matrix (row-major `n×n`), written
/// into `l` (upper triangle zeroed).
///
/// A pivot `s = aᵢᵢ − Σₖ lᵢₖ²` is accepted only when it is finite and exceeds
/// `64·ε·aᵢᵢ`: below that the subtraction has cancelled to rounding noise, the
/// matrix is singular to working precision, and any inverse or solve from it is
/// noise. A NaN entry reaches some pivot and is refused there.
///
/// # Errors
///
/// [`CholeskyError::BufferTooShort`] or [`CholeskyError::NotPositiveDefinite`].
pub fn cholesky_spd_into(a: &[f64], n: usize, l: &mut [f64]) -> Result<(), CholeskyError> {
    cholesky_spd_pivots_into(a, n, l).map(|_| ()).map_err(|refusal| refusal.error)
}

/// A refused factorization together with the relative size of the pivot that failed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CholeskyRefusal {
    /// Why the factorization was refused.
    pub error: CholeskyError,
    /// The failing pivot `sᵢ / aᵢᵢ`, reduced from a diagonal entry floored at the smallest
    /// positive `f64`; `NaN` when the pivot is NaN or the buffer was too short.
    pub ratio: f64,
}

/// [`cholesky_spd_into`] with the pivot diagnostics a caller reports.
///
/// On success returns the smallest relative pivot `minᵢ sᵢ / aᵢᵢ` (a floor on how far the
/// matrix is from singular, 1 for the identity); on refusal returns the failing position
/// and its relative pivot. The acceptance rule is exactly that of [`cholesky_spd_into`].
///
/// # Errors
///
/// A [`CholeskyRefusal`] carrying [`CholeskyError::BufferTooShort`] or
/// [`CholeskyError::NotPositiveDefinite`].
pub fn cholesky_spd_pivots_into(
    a: &[f64],
    n: usize,
    l: &mut [f64],
) -> Result<f64, CholeskyRefusal> {
    if n < 64 {
        cholesky_spd_pivots_into_ordered::<false>(a, n, l)
    } else {
        cholesky_spd_pivots_into_ordered::<true>(a, n, l)
    }
}
fn cholesky_spd_pivots_into_ordered<const BLOCK: bool>(
    a: &[f64],
    n: usize,
    l: &mut [f64],
) -> Result<f64, CholeskyRefusal> {
    let nn = n.saturating_mul(n);
    if a.len() < nn || l.len() < nn {
        return Err(CholeskyRefusal { error: CholeskyError::BufferTooShort, ratio: f64::NAN });
    }
    l[..nn].fill(0.0);
    let rel_tol = 64.0 * f64::EPSILON;
    let mut smallest = f64::INFINITY;
    for i in 0..n {
        let bulk = i / 4 * 4;
        let mut sums = [0.0; 4];
        for j in 0..=i {
            let (mut sum, start) = if BLOCK && j < bulk {
                if j % 4 == 0 {
                    sums = factor_prefix(a, l, n, i, j);
                }
                (sums[j % 4], j / 4 * 4)
            } else {
                (a[i * n + j], 0)
            };
            for k in start..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                let diagonal = a[i * n + i];
                let floor = rel_tol * diagonal.max(0.0);
                if !(sum.is_finite() && sum > 0.0 && sum > floor) {
                    return Err(CholeskyRefusal {
                        error: CholeskyError::NotPositiveDefinite { index: i },
                        ratio: sum / diagonal.abs().max(f64::MIN_POSITIVE),
                    });
                }
                smallest = smallest.min(sum / diagonal.abs().max(f64::MIN_POSITIVE));
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(smallest)
}

/// Lower-triangular factor of a symmetric positive *semi*-definite matrix (row-major
/// `n×n`), written into `l`; a rank-deficient direction becomes a zero column.
///
/// The one PSD-tolerant variant, for correlation and covariance matrices that are
/// singular by construction (perfectly collinear scores). With `scale = maxᵢ aᵢᵢ` and
/// `slack = tolerance · scale`, a pivot below `−slack` refuses the matrix as indefinite; a
/// pivot at or below `slack` is a rank-deficient direction whose column is zero, and every
/// entry below it must then lie within `slack` of zero (otherwise the matrix is
/// indefinite). Use [`cholesky_spd_into`] when singularity must be refused.
///
/// # Errors
///
/// [`CholeskyError::BufferTooShort`], or [`CholeskyError::NotPositiveDefinite`] (at the
/// offending position) for a non-finite entry or an indefinite matrix.
pub fn cholesky_psd_into(
    a: &[f64],
    n: usize,
    tolerance: f64,
    l: &mut [f64],
) -> Result<(), CholeskyError> {
    if n < 64 {
        cholesky_psd_into_ordered::<false>(a, n, tolerance, l)
    } else {
        cholesky_psd_into_ordered::<true>(a, n, tolerance, l)
    }
}
fn cholesky_psd_into_ordered<const BLOCK: bool>(
    a: &[f64],
    n: usize,
    tolerance: f64,
    l: &mut [f64],
) -> Result<(), CholeskyError> {
    let nn = n.saturating_mul(n);
    if a.len() < nn || l.len() < nn {
        return Err(CholeskyError::BufferTooShort);
    }
    l[..nn].fill(0.0);
    let scale = (0..n).map(|i| a[i * n + i]).fold(0.0_f64, f64::max);
    let slack = tolerance * scale;
    if !(scale.is_finite() && slack.is_finite()) {
        return Err(CholeskyError::NotPositiveDefinite { index: 0 });
    }
    for i in 0..n {
        let bulk = i / 4 * 4;
        let mut sums = [0.0; 4];
        for j in 0..=i {
            let (mut sum, start) = if BLOCK && j < bulk {
                if j % 4 == 0 {
                    sums = factor_prefix(a, l, n, i, j);
                }
                (sums[j % 4], j / 4 * 4)
            } else {
                (a[i * n + j], 0)
            };
            for k in start..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if !sum.is_finite() {
                return Err(CholeskyError::NotPositiveDefinite { index: i });
            }
            if i == j {
                if sum < -slack {
                    return Err(CholeskyError::NotPositiveDefinite { index: i });
                }
                l[i * n + j] = if sum <= slack { 0.0 } else { sum.sqrt() };
            } else if l[j * n + j] > 0.0 {
                l[i * n + j] = sum / l[j * n + j];
            } else if sum.abs() > slack {
                return Err(CholeskyError::NotPositiveDefinite { index: i });
            }
        }
    }
    Ok(())
}

/// Lower bound on the 2-norm condition number from a Cholesky factor:
/// `(max Lᵢᵢ / min Lᵢᵢ)²`.
///
/// The true κ₂ can be larger (`[[1, .999], [.999, 1]]` gives 500 against 1999),
/// so this is a floor: a large value proves ill-conditioning, a small one does
/// not prove good conditioning. Any non-finite or non-positive diagonal gives
/// `+∞`.
#[must_use]
pub fn cholesky_condition_lower_bound(chol: &[f64], n: usize) -> f64 {
    let mut min_d = f64::INFINITY;
    let mut max_d = 0.0_f64;
    for i in 0..n {
        let d = chol[i * n + i];
        if !(d.is_finite() && d > 0.0) {
            return f64::INFINITY;
        }
        min_d = min_d.min(d);
        max_d = max_d.max(d);
    }
    let ratio = max_d / min_d;
    ratio * ratio
}

/// Forward substitution `L y = b` for a lower-triangular row-major `L` (`n×n`).
///
/// Divides by the diagonal as stored; callers that need a positive-diagonal
/// guard check it first. `b` and `y` must hold at least `n` entries.
pub fn forward_solve_into(chol: &[f64], n: usize, b: &[f64], y: &mut [f64]) {
    let bulk = if n >= 32 { n / 4 * 4 } else { 0 };
    for base in (0..bulk).step_by(4) {
        let sums = reduce_four(&b[base..], &y[..base], chol, n, base);
        for (offset, mut acc) in sums.into_iter().enumerate() {
            let i = base + offset;
            for j in base..i {
                acc -= chol[i * n + j] * y[j];
            }
            y[i] = acc / chol[i * n + i];
        }
    }
    for i in bulk..n {
        let mut acc = b[i];
        for j in 0..i {
            acc -= chol[i * n + j] * y[j];
        }
        y[i] = acc / chol[i * n + i];
    }
}

/// Back substitution `Lᵀ x = y` for a lower-triangular row-major `L` (`n×n`).
///
/// `y` and `x` must hold at least `n` entries; `x` is fully overwritten.
pub fn back_solve_into(chol: &[f64], n: usize, y: &[f64], x: &mut [f64]) {
    for i in (0..n).rev() {
        let mut acc = y[i];
        for j in (i + 1)..n {
            acc -= chol[j * n + i] * x[j];
        }
        x[i] = acc / chol[i * n + i];
    }
}

/// Solve `L Lᵀ x = b` from a lower-triangular Cholesky factor, writing into `x`.
///
/// `y` is forward-substitution scratch of length `n`. No buffer or pivot
/// validation: the factor is assumed to come from [`cholesky_spd_into`].
pub fn chol_solve_into(chol: &[f64], n: usize, b: &[f64], y: &mut [f64], x: &mut [f64]) {
    forward_solve_into(chol, n, b, y);
    back_solve_into(chol, n, y, x);
}

#[inline]
fn subtract_row(row: &mut [f64], factor: f64, source: &[f64]) {
    for (v, &x) in row.iter_mut().zip(source) {
        *v -= factor * x;
    }
}

// Keep each destination in a register across four consecutive source
// rows. The order of all four subtractions is observable.
#[inline]
fn subtract_four(row: &mut [f64], factors: [f64; 4], source: &[f64], n: usize) {
    let (a, rest) = source.split_at(n);
    let (b, rest) = rest.split_at(n);
    let (c, d) = rest.split_at(n);
    let d = &d[..n];
    for i in 0..row.len() {
        row[i] -= factors[0] * a[i];
        row[i] -= factors[1] * b[i];
        row[i] -= factors[2] * c[i];
        row[i] -= factors[3] * d[i];
    }
}

/// Inverse `A⁻¹` (row-major `n×n`) from the Cholesky factor of SPD `A`, solving
/// all identity columns together without refactorization.
#[must_use]
pub fn chol_inverse(chol: &[f64], n: usize) -> Vec<f64> {
    let mut inv = vec![0.0; n * n];
    // With finite factors and positive pivots the forward solve of I
    // has +0 above its diagonal: +0 minus either signed zero is +0.
    // Keep full rows for exceptional inputs where that argument fails.
    let triangular = n >= 64
        && (0..n).all(|i| {
            chol[i * n + i] > 0.0 && chol[i * n..=i * n + i].iter().all(|v| v.is_finite())
        });
    for i in 0..n {
        let (before, tail) = inv.split_at_mut(i * n);
        let row = &mut tail[..n];
        row[i] = 1.0;
        let bulk = if n >= 32 { i / 4 * 4 } else { 0 };
        for j in (0..bulk).step_by(4) {
            let f = &chol[i * n + j..i * n + j + 4];
            let width = if triangular { j + 4 } else { n };
            subtract_four(&mut row[..width], [f[0], f[1], f[2], f[3]], &before[j * n..], n);
        }
        for j in bulk..i {
            subtract_row(row, chol[i * n + j], &before[j * n..(j + 1) * n]);
        }
        for v in row {
            *v /= chol[i * n + i];
        }
    }
    for i in (0..n).rev() {
        let (row, after) = inv[i * n..].split_at_mut(n);
        let remaining = n - i - 1;
        let bulk = if n >= 32 { remaining / 4 * 4 } else { 0 };
        for offset in (0..bulk).step_by(4) {
            let f = |k: usize| chol[(i + 1 + offset + k) * n + i];
            subtract_four(row, [f(0), f(1), f(2), f(3)], &after[offset * n..], n);
        }
        for offset in bulk..remaining {
            subtract_row(row, chol[(i + 1 + offset) * n + i], &after[offset * n..(offset + 1) * n]);
        }
        for v in row {
            *v /= chol[i * n + i];
        }
    }
    inv
}

/// Lower Cholesky factor `L` (row-major `p x p`) of the Gram matrix `XᵀX` of a column-major
/// `n x p` design, or `None` when the design is rank deficient.
///
/// The factorization runs on the column-equilibrated Gram (unit diagonal, so each pivot reads
/// as the share of its column the preceding ones leave unexplained): a column's scale cannot
/// hide or fake a rank loss. A zero column, a pivot at or below
/// `max(n, p) · ε`, or a non-finite entry refuses the design. Columns whose squared norms
/// overflow or underflow to zero use a separate scale and scaled norm. The returned factor is
/// in original column units, with finite entries and a positive diagonal. Returns `None`
/// when `design` holds fewer than `n * p` entries.
#[must_use]
pub fn design_gram_cholesky(design: &[f64], n: usize, p: usize) -> Option<Vec<f64>> {
    if p == 0 {
        return Some(Vec::new());
    }
    if design.len() < n.checked_mul(p)? {
        return None;
    }
    let column = |c: usize| &design[c * n..(c + 1) * n];
    let mut norms: Vec<f64> =
        (0..p).map(|c| column(c).iter().map(|v| v * v).sum::<f64>().sqrt()).collect();
    if norms.iter().all(|norm| norm.is_finite() && *norm > 0.0) {
        return factor_design_gram::<false>(design, n, &norms, &[]);
    }
    factor_design_gram_with_scaled_norms(design, n, &mut norms)
}

#[cold]
#[inline(never)]
fn factor_design_gram_with_scaled_norms(
    design: &[f64],
    n: usize,
    norms: &mut [f64],
) -> Option<Vec<f64>> {
    if norms.iter().any(|norm| norm.is_nan()) {
        return None;
    }
    let mut scales = vec![1.0; norms.len()];
    for (c, norm) in norms.iter_mut().enumerate() {
        if norm.is_infinite() || *norm == 0.0 {
            let values = &design[c * n..(c + 1) * n];
            let scale = values.iter().fold(0.0_f64, |largest, value| largest.max(value.abs()));
            if !scale.is_finite() || scale == 0.0 {
                return None;
            }
            scales[c] = scale;
            *norm = values
                .iter()
                .map(|value| {
                    let v = value / scale;
                    v * v
                })
                .sum::<f64>()
                .sqrt();
        }
    }
    // A column norm may itself exceed f64::MAX even when every entry of its
    // Cholesky row fits. Keep the two scale factors separate until that row is built.
    factor_design_gram::<true>(design, n, norms, &scales)
}

fn factor_design_gram<const SCALED: bool>(
    design: &[f64],
    n: usize,
    norms: &[f64],
    scales: &[f64],
) -> Option<Vec<f64>> {
    let p = norms.len();
    let column = |c: usize| &design[c * n..(c + 1) * n];
    let normalize = |value: f64, c: usize| {
        if SCALED { (value / scales[c]) / norms[c] } else { value / norms[c] }
    };
    let mut l = vec![0.0; p * p];
    // Keep a bounded panel of normalized observations. Accumulate in the
    // original observation order across panel boundaries, including the
    // initial negative zero used by Iterator::sum for floating point.
    let panel = n.min(256);
    let mut scratch = vec![0.0; panel * p];
    l.fill(-0.0);
    for start in (0..n).step_by(panel.max(1)) {
        let len = (n - start).min(panel);
        for (c, dst) in scratch.chunks_exact_mut(panel).enumerate() {
            for (to, &from) in dst.iter_mut().zip(&column(c)[start..start + len]) {
                *to = normalize(from, c);
            }
        }
        for i in 0..p {
            let left = &scratch[i * panel..i * panel + len];
            // Interleave independent dots to hide add latency. Never split
            // one reduction into lanes, which would change its rounding.
            let bulk = (i + 1) / 4 * 4;
            for j in (0..bulk).step_by(4) {
                let col = |c: usize| &scratch[c * panel..c * panel + len];
                let (b, c, d, e) = (col(j), col(j + 1), col(j + 2), col(j + 3));
                let dst = &mut l[i * p + j..i * p + j + 4];
                let mut sums = [dst[0], dst[1], dst[2], dst[3]];
                for k in 0..len {
                    sums[0] += left[k] * b[k];
                    sums[1] += left[k] * c[k];
                    sums[2] += left[k] * d[k];
                    sums[3] += left[k] * e[k];
                }
                dst.copy_from_slice(&sums);
            }
            for j in bulk..=i {
                let right = &scratch[j * panel..j * panel + len];
                let dot = &mut l[i * p + j];
                for (&a, &b) in left.iter().zip(right) {
                    *dot += a * b;
                }
            }
        }
    }
    let floor = n.max(p) as f64 * f64::EPSILON;
    for i in 0..p {
        l[i * p + i + 1..(i + 1) * p].fill(0.0);
        for j in 0..=i {
            let mut acc = l[i * p + j];
            for q in 0..j {
                acc -= l[i * p + q] * l[j * p + q];
            }
            if i == j {
                if !(acc.is_finite() && acc > floor) {
                    return None;
                }
                l[i * p + i] = acc.sqrt();
            } else {
                l[i * p + j] = acc / l[j * p + j];
            }
        }
    }
    for i in 0..p {
        for j in 0..=i {
            l[i * p + j] *= norms[i];
            if SCALED {
                l[i * p + j] *= scales[i];
            }
        }
        if SCALED && l[i * p + i] == 0.0 {
            return None;
        }
        // The first diagonal is the original column norm. Classify its overflow
        // midpoint before accepting or rejecting the rounded rescaling.
        if SCALED && i == 0 && l[0] >= 0.5 * f64::MAX {
            if crate::numeric::squared_norm_overflows_f64(column(0).iter().copied(), 1, false) {
                return None;
            }
            l[0] = l[0].min(f64::MAX);
        }
    }
    l.iter().all(|v| v.is_finite()).then_some(l)
}

#[cfg(test)]
mod tests {
    #[test]
    fn inverse_matches_independent_identity_solves_bit_for_bit() {
        for n in [31, 32, 33, 63, 64, 65, 66, 67, 97] {
            let mut factor = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..i {
                    factor[i * n + j] = match (i * 3 + j) % 7 {
                        0 => -0.0,
                        1 => f64::from_bits(1),
                        _ => {
                            f64::from(u32::try_from((i * 97 + j * 19) % 53).unwrap()) / 100.0 - 0.21
                        }
                    };
                }
                factor[i * n + i] = 1.25;
            }
            let mut rhs = vec![0.; n];
            let mut y = rhs.clone();
            let mut x = rhs.clone();
            for pivot in [1.25, -1.25] {
                factor[n + 1] = pivot;
                let inverse = chol_inverse(&factor, n);
                for col in 0..n {
                    rhs[col] = 1.;
                    chol_solve_into(&factor, n, &rhs, &mut y, &mut x);
                    rhs[col] = 0.;
                    for row in 0..n {
                        assert_eq!(
                            inverse[row * n + col].to_bits(),
                            x[row].to_bits(),
                            "{n} ({row},{col})"
                        );
                    }
                }
            }
        }
    }
    #[test]
    fn design_panels_match_ordered_products_and_empty_designs() {
        assert_eq!(design_gram_cholesky(&[], usize::MAX, 0), Some(Vec::new()));
        for n in [255, 256, 257, 513] {
            let p = 9;
            let data: Vec<_> = (0..n * p)
                .map(|i| {
                    let v = u32::try_from(i).unwrap().wrapping_mul(2_654_435_761);
                    f64::from(v.rotate_left(v % 31)) / f64::from(u32::MAX) - 0.5
                })
                .collect();
            let columns: Vec<_> = data.chunks_exact(n).collect();
            let norms: Vec<_> =
                columns.iter().map(|col| col.iter().map(|x| x * x).sum::<f64>().sqrt()).collect();
            let mut gram = vec![0.0; p * p];
            for i in 0..p {
                for j in 0..=i {
                    gram[i * p + j] = columns[i]
                        .iter()
                        .zip(columns[j])
                        .map(|(x, y)| (x / norms[i]) * (y / norms[j]))
                        .sum();
                }
            }
            let mut reference = vec![0.0; p * p];
            cholesky_spd_into(&gram, p, &mut reference).unwrap();
            let actual = design_gram_cholesky(&data, n, p).unwrap();
            for (i, (a, b)) in actual.iter().zip(reference).enumerate() {
                assert_eq!(a.to_bits(), (b * norms[i / p]).to_bits());
            }
        }
    }

    #[test]
    fn blocked_factors_preserve_pivots_and_partial_outputs() {
        for n in 64..=71 {
            let mut a = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..=i {
                    a[i * n + j] =
                        if i == j { 10.0 } else { ((i * 11 + j * 7) % 13) as f64 / 100.0 };
                }
            }
            for bad in [false, true] {
                if bad {
                    a[(n - 2) * n + n - 2] = -1.0;
                }
                let mut expected = vec![1.0; n * n];
                let mut actual = expected.clone();
                assert_eq!(
                    super::cholesky_spd_pivots_into_ordered::<false>(&a, n, &mut expected),
                    super::cholesky_spd_pivots_into(&a, n, &mut actual)
                );
                assert!(expected.iter().zip(&actual).all(|(x, y)| x.to_bits() == y.to_bits()));
                assert_eq!(
                    super::cholesky_psd_into_ordered::<false>(&a, n, 1e-12, &mut expected),
                    super::cholesky_psd_into(&a, n, 1e-12, &mut actual)
                );
                assert!(expected.iter().zip(&actual).all(|(x, y)| x.to_bits() == y.to_bits()));
            }
        }
    }
    use super::*;

    #[test]
    fn factors_hand_matrix() {
        // [[4, 2], [2, 5]] = L L' with L = [[2, 0], [1, 2]].
        let mut l = [9.0; 4];
        cholesky_spd_into(&[4.0, 2.0, 2.0, 5.0], 2, &mut l).unwrap();
        assert_eq!(l.map(f64::to_bits), [2.0_f64, 0.0, 1.0, 2.0].map(f64::to_bits));
    }

    #[test]
    fn design_gram_factor_reproduces_the_gram_and_refuses_rank_loss() {
        // Columns of very different scale: the factor must still satisfy L L' = X'X.
        let n = 5;
        let design = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0e3, 2.0e3, 3.0e3, 4.0e3];
        let l = design_gram_cholesky(&design, n, 2).expect("full rank");
        let gram = |i: usize, j: usize| -> f64 {
            (0..n).map(|r| design[i * n + r] * design[j * n + r]).sum()
        };
        for i in 0..2 {
            for j in 0..=i {
                let rebuilt: f64 = (0..=j).map(|q| l[i * 2 + q] * l[j * 2 + q]).sum();
                assert!((rebuilt - gram(i, j)).abs() <= 1e-9 * gram(i, i).max(gram(j, j)));
            }
        }
        let collinear = [1.0, 2.0, 3.0, 4.0, 5.0, 2.0, 4.0, 6.0, 8.0, 10.0];
        assert!(design_gram_cholesky(&collinear, n, 2).is_none());
        assert!(design_gram_cholesky(&[1.0, f64::NAN, 2.0, 3.0], 2, 2).is_none());
        assert!(design_gram_cholesky(&[1.0, 2.0], 2, 2).is_none());
    }

    #[test]
    fn design_gram_factor_handles_overflowing_norms_with_finite_entries() {
        let w = 1e200_f64;
        assert!((w * w).is_infinite());
        let factor = design_gram_cholesky(&[w], 1, 1).unwrap();
        assert_eq!(factor[0].to_bits(), w.to_bits());

        // The second column's norm is unrepresentable, but its projection onto
        // the first column and its orthogonal residual each have length w.
        let w = 1.3e308_f64;
        assert!(w.hypot(w).is_infinite());
        let factor = design_gram_cholesky(&[1.0, 0.0, w, w], 2, 2).unwrap();
        assert_eq!(factor[0].to_bits(), 1.0_f64.to_bits());
        for got in [factor[2], factor[3]] {
            assert!((got / w - 1.0).abs() <= 2.0 * f64::EPSILON);
        }
        assert!(design_gram_cholesky(&[w, w], 2, 1).is_none());
        assert!(design_gram_cholesky(&[1.0, 1.0, w, w], 2, 2).is_none());
        assert!(design_gram_cholesky(&[f64::INFINITY], 1, 1).is_none());
    }

    #[test]
    fn design_gram_factor_classifies_the_first_diagonal_overflow_midpoint() {
        let below = [f64::from_bits(0x7fd6_2aa2_22e8_419c), f64::from_bits(0x7fee_04f3_e490_ff47)];
        let above = [f64::from_bits(0x7fe8_11a9_621c_0fa0), f64::from_bits(0x7fe5_1667_fdc1_b1ef)];
        assert!(design_gram_cholesky(&below, 2, 1).unwrap()[0].is_finite());
        assert!(design_gram_cholesky(&above, 2, 1).is_none());
    }

    #[test]
    fn design_gram_factor_handles_underflowing_norms_with_positive_diagonal() {
        let w = 1e-200_f64;
        assert_eq!((w * w).to_bits(), 0.0_f64.to_bits());
        let factor = design_gram_cholesky(&[w], 1, 1).unwrap();
        assert_eq!(factor[0].to_bits(), w.to_bits());

        let tiny = f64::from_bits(1);
        let factor = design_gram_cholesky(&[1.0, 0.0, 0.0, tiny], 2, 2).unwrap();
        assert_eq!(factor[3].to_bits(), 1);
        assert!(design_gram_cholesky(&[1.0, 0.001, tiny, 0.0], 2, 2).is_none());
        assert!(design_gram_cholesky(&[0.0], 1, 1).is_none());
        assert!(design_gram_cholesky(&[1.0, 1.0, w, w], 2, 2).is_none());
    }

    #[test]
    fn non_spd_inputs_and_short_buffers_are_refused_with_the_failing_index() {
        use CholeskyError::{BufferTooShort, NotPositiveDefinite};
        let nan = f64::NAN;
        // Second pivot is 1 - 1² = 0 exactly; a rounding-level remainder is noise
        // against a unit diagonal, so refuse it too.
        let cases: [(&str, [f64; 4], usize, CholeskyError); 6] = [
            ("nan diagonal", [nan, 0.0, 0.0, 1.0], 4, NotPositiveDefinite { index: 0 }),
            // NaN off-diagonal poisons the next pivot.
            ("nan off-diagonal", [1.0, nan, nan, 1.0], 4, NotPositiveDefinite { index: 1 }),
            (
                "infinite diagonal",
                [f64::INFINITY, 0.0, 0.0, 1.0],
                4,
                NotPositiveDefinite { index: 0 },
            ),
            ("exactly singular", [1.0, 1.0, 1.0, 1.0], 4, NotPositiveDefinite { index: 1 }),
            (
                "rounding-level pivot",
                [1.0, 1.0, 1.0, 1.0 + 1e-17],
                4,
                NotPositiveDefinite { index: 1 },
            ),
            ("short output buffer", [1.0, 0.0, 0.0, 1.0], 3, BufferTooShort),
        ];
        for (name, a, buffer_len, expected) in cases {
            let mut l = vec![0.0; buffer_len];
            assert_eq!(cholesky_spd_into(&a, 2, &mut l), Err(expected), "{name}");
        }
        // A small but resolvable pivot (1e-8 relative) is still accepted.
        let mut l = [0.0; 4];
        assert!(cholesky_spd_into(&[1.0, 1.0, 1.0, 1.0 + 1e-8], 2, &mut l).is_ok());
    }

    #[test]
    fn pivot_diagnostics_report_the_smallest_and_the_failing_relative_pivot() {
        let mut l = [0.0; 4];
        // [[4, 2], [2, 5]]: pivots 4 and 5 - 1 = 4, relative 1 and 4/5.
        let smallest = cholesky_spd_pivots_into(&[4.0, 2.0, 2.0, 5.0], 2, &mut l).unwrap();
        assert!((smallest - 0.8).abs() < 1e-15, "{smallest}");
        // [[1, 1], [1, 1 + 1e-8]]: the second pivot is 1e-8 against a diagonal of 1 + 1e-8.
        let ok = cholesky_spd_pivots_into(&[1.0, 1.0, 1.0, 1.0 + 1e-8], 2, &mut l).unwrap();
        assert!((ok - 1e-8 / (1.0 + 1e-8)).abs() < 1e-12, "{ok}");
        // Singular: refused at index 1 with a relative pivot at rounding level.
        let refused = cholesky_spd_pivots_into(&[1.0, 1.0, 1.0, 1.0], 2, &mut l).unwrap_err();
        assert_eq!(refused.error, CholeskyError::NotPositiveDefinite { index: 1 });
        assert!(refused.ratio.abs() < 1e-15, "{}", refused.ratio);
        // Indefinite: [[1, 2], [2, 1]] has pivot 1 - 4 = -3.
        let indefinite = cholesky_spd_pivots_into(&[1.0, 2.0, 2.0, 1.0], 2, &mut l).unwrap_err();
        assert!((indefinite.ratio + 3.0).abs() < 1e-15, "{}", indefinite.ratio);
        let short = cholesky_spd_pivots_into(&[1.0, 0.0, 0.0, 1.0], 2, &mut [0.0; 3]);
        assert_eq!(short.unwrap_err().error, CholeskyError::BufferTooShort);
    }

    #[test]
    fn psd_variant_zeroes_rank_deficient_directions_and_refuses_indefinite_matrices() {
        let mut l = [9.0; 4];
        // Perfectly correlated pair: [[1, 1], [1, 1]] = L L' with L = [[1, 0], [1, 0]].
        cholesky_psd_into(&[1.0, 1.0, 1.0, 1.0], 2, 1e-10, &mut l).unwrap();
        assert_eq!(l.map(f64::to_bits), [1.0_f64, 0.0, 1.0, 0.0].map(f64::to_bits));
        // A full-rank matrix factors as the SPD factorization does.
        let mut spd = [0.0; 4];
        cholesky_spd_into(&[4.0, 2.0, 2.0, 5.0], 2, &mut spd).unwrap();
        cholesky_psd_into(&[4.0, 2.0, 2.0, 5.0], 2, 1e-10, &mut l).unwrap();
        assert_eq!(l.map(f64::to_bits), spd.map(f64::to_bits));
        // Indefinite, and a zero pivot with a non-zero entry below it, are refused.
        assert_eq!(
            cholesky_psd_into(&[1.0, 2.0, 2.0, 1.0], 2, 1e-10, &mut l),
            Err(CholeskyError::NotPositiveDefinite { index: 1 })
        );
        assert_eq!(
            cholesky_psd_into(&[0.0, 0.5, 0.5, 1.0], 2, 1e-10, &mut l),
            Err(CholeskyError::NotPositiveDefinite { index: 1 })
        );
        assert!(cholesky_psd_into(&[f64::NAN, 0.0, 0.0, 1.0], 2, 1e-10, &mut l).is_err());
        // The slack is relative to the largest diagonal entry.
        assert!(cholesky_psd_into(&[1e8, 1e8, 1e8, 1e8 - 1e-4], 2, 1e-10, &mut l).is_ok());
        assert!(cholesky_psd_into(&[1.0, 1.0, 1.0, 1.0 - 1e-4], 2, 1e-10, &mut l).is_err());
    }

    #[test]
    fn condition_bound_matches_hand_and_rejects_nan() {
        // Diagonals 4 and 1 -> (4/1)² = 16.
        assert_eq!(
            cholesky_condition_lower_bound(&[4.0, 0.0, 3.0, 1.0], 2).to_bits(),
            16.0_f64.to_bits()
        );
        assert!(cholesky_condition_lower_bound(&[f64::NAN, 0.0, 0.0, 1.0], 2).is_infinite());
        assert!(cholesky_condition_lower_bound(&[1.0, 0.0, 0.0, 0.0], 2).is_infinite());
    }

    #[test]
    fn solve_and_inverse_match_hand_values() {
        // A = [[4, 2], [2, 5]]; A⁻¹ = [[5, -2], [-2, 4]] / 16; b = [1, 2] → x = [1/16, 6/16].
        let a = [4.0, 2.0, 2.0, 5.0];
        let mut l = [0.0; 4];
        cholesky_spd_into(&a, 2, &mut l).unwrap();
        let (mut y, mut x) = ([0.0; 2], [0.0; 2]);
        chol_solve_into(&l, 2, &[1.0, 2.0], &mut y, &mut x);
        assert!((x[0] - 1.0 / 16.0).abs() < 1e-15 && (x[1] - 6.0 / 16.0).abs() < 1e-15);
        let inv = chol_inverse(&l, 2);
        let expected = [5.0 / 16.0, -2.0 / 16.0, -2.0 / 16.0, 4.0 / 16.0];
        for (g, e) in inv.iter().zip(expected) {
            assert!((g - e).abs() < 1e-15);
        }
    }
}
