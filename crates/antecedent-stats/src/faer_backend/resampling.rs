//! Exact pairs-bootstrap solves in a QR-orthonormalized basis.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;
use faer::linalg::householder::{
    apply_block_householder_sequence_on_the_left_in_place_scratch,
    apply_block_householder_sequence_on_the_left_in_place_with_conj,
};
#[cfg(antecedent_numerical_integrity)]
use faer::reborrow::Reborrow as _;
use faer::reborrow::ReborrowMut as _;

use super::{
    Conj, FactorScratch, Mat, MemStack, StatsError, factor_equilibrated, serial_scope,
    solve_equilibrated, write_column_scales, write_residuals,
};

/// One immutable QR basis for repeated row-resampled least squares.
///
/// Replicate multiplicities come from the original row-index stream. Only
/// demonstrably well-conditioned systems use the small solve; `None` requests
/// the caller's original pivoted QR, including its numerical-rank policy.
pub struct ResampledLeastSquares {
    basis: ResamplingBasis,
    residuals: Vec<f64>,
    anchor: Vec<f64>,
    r: Mat<f64>,
    permutation: Vec<usize>,
    scales: Vec<f64>,
}

enum ResamplingBasis {
    // Narrow outer products consume all coefficients of one source row at a time.
    Rows { values: Vec<f64>, columns: usize },
    // The wider solve uses faer's column-major matrix product.
    Columns(Mat<f64>),
}

const WIDE_BASIS_COLUMNS: usize = 16;

/// Worker-owned count and small-system scratch for a pairs bootstrap.
#[derive(Default)]
pub struct ResampledLeastSquaresWorkspace {
    counts: Vec<usize>,
    gram: Vec<f64>,
    rhs: Vec<f64>,
    weighted_basis: Vec<f64>,
}

/// Fixed widths let the compiler unroll the triangular update for small designs.
/// Each coefficient still accumulates in ascending source-row order.
fn accumulate_fixed_width<const P: usize>(
    values: &[f64],
    residuals: &[f64],
    ws: &mut ResampledLeastSquaresWorkspace,
) {
    let (rows, _) = values.as_chunks::<P>();
    let (gram, _) = ws.gram.as_chunks_mut::<P>();
    let rhs = <&mut [f64; P]>::try_from(ws.rhs.as_mut_slice()).expect("one entry per column");
    for ((row, &residual), &count) in rows.iter().zip(residuals).zip(&ws.counts) {
        if count == 0 {
            continue;
        }
        let weight = count as f64;
        for i in 0..P {
            let weighted = weight * row[i];
            rhs[i] += weighted * residual;
            for j in i..P {
                gram[i][j] += weighted * row[j];
            }
        }
    }
}

fn accumulate_packed_rows(
    values: &[f64],
    residuals: &[f64],
    p: usize,
    ws: &mut ResampledLeastSquaresWorkspace,
) {
    for ((row, &residual), &count) in values.chunks_exact(p).zip(residuals).zip(&ws.counts) {
        if count == 0 {
            continue;
        }
        let weight = count as f64;
        for (i, ((&value, rhs), gram_row)) in
            row.iter().zip(&mut ws.rhs).zip(ws.gram.chunks_exact_mut(p)).enumerate()
        {
            let weighted = weight * value;
            *rhs += weighted * residual;
            for (gram, &value) in gram_row[i..].iter_mut().zip(&row[i..]) {
                *gram += weighted * value;
            }
        }
    }
}

impl ResampledLeastSquares {
    /// Prepare a bounded QR basis for an immutable source design.
    ///
    /// Returns `None` for small, large, budget-constrained, offset-dominated or
    /// poorly conditioned designs. No approximate resampling law is introduced.
    #[must_use]
    pub fn prepare(
        x: &[f64],
        n: usize,
        p: usize,
        y: &[f64],
        ctx: &ExecutionContext,
    ) -> Option<Self> {
        let cells = n.checked_mul(p)?;
        let retained = cells.checked_add(n)?.checked_add(4 * p + p * p)?.checked_mul(8)?;
        if n < 256
            || !(2..=32).contains(&p)
            || cells > 4_000_000
            || y.len() != n
            || x.len() < cells
            || ctx.kernel_policy.force_scalar
            || !ctx.cache_policy.enabled
            || ctx.cancellation.is_cancelled()
            || ctx.admission.byte_budget() != u64::MAX
            || ctx.cache_policy.max_bytes.is_some_and(|cap| retained as u64 > cap)
            || x[..cells].iter().chain(y).any(|v| !v.is_finite())
        {
            return None;
        }
        let mut scales = Vec::new();
        write_column_scales(x, n, p, &mut scales);
        let scope = serial_scope();
        let mut scratch = FactorScratch::new();
        let factor = factor_equilibrated(x, n, p, &scales, scope, &mut scratch).ok()?;
        let (rank, rcond) = factor.rank_and_rcond(n);
        if rank < p || rcond? < 1e-5 || ctx.cancellation.is_cancelled() {
            return None;
        }
        let anchor = solve_equilibrated(&factor, x, y, &scales, scope, &mut scratch).ok()?;
        let mut residuals = vec![0.0; n];
        let rss = write_residuals(x, n, p, y, &anchor, &mut residuals);
        let rms = (rss / n as f64).sqrt();
        let max_y = y.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));
        if !rms.is_finite() || rms == 0.0 || max_y / rms > 1e6 {
            return None;
        }
        let required = apply_block_householder_sequence_on_the_left_in_place_scratch::<f64>(
            n,
            factor.q_coeff.as_ref().nrows(),
            p,
        );
        scratch.ensure(scope, required).ok()?;
        let mut basis = Mat::from_fn(n, p, |i, j| if i == j { 1.0 } else { 0.0 });
        apply_block_householder_sequence_on_the_left_in_place_with_conj(
            factor.matrix.as_ref(),
            factor.q_coeff.as_ref(),
            Conj::No,
            basis.as_mut(),
            faer::Par::Seq,
            MemStack::new(scratch.buffer_mut().ok()?),
        );
        #[cfg(antecedent_numerical_integrity)]
        if super::numerical_integrity::admit("resampling_qr_basis", n, p, p.saturating_mul(2)) {
            let design = Mat::from_fn(n, p, |row, col| x[col * n + row] / scales[col]);
            super::numerical_integrity::qr_factor(
                "resampling_qr_basis",
                design.as_ref(),
                factor.matrix.as_ref(),
                basis.as_ref(),
                |col| factor.perm_forward[col],
            );
        }
        if ctx.cancellation.is_cancelled() {
            return None;
        }
        // The prepared resampling representation only needs the small R triangle.
        let mut r = Mat::<f64>::zeros(p, p);
        r.copy_from_triangular_upper(factor.matrix.as_ref().get(..p, ..p));
        // Keep the original QR-basis admission threshold. The compact layout must not
        // promote an input that formerly used the numerically distinct pivoted-QR fallback.
        let permutation = factor.perm_forward.into_vec();
        let actual_bytes = usize::try_from(basis.col_stride())
            .ok()?
            .checked_mul(p)?
            .checked_add(usize::try_from(r.col_stride()).ok()?.checked_mul(p)?)?
            .checked_add(residuals.capacity())?
            .checked_add(anchor.capacity())?
            .checked_add(scales.capacity())?
            .checked_add(permutation.capacity())?
            .checked_mul(size_of::<f64>())?
            .checked_add(size_of::<Self>())?;
        if ctx.cache_policy.max_bytes.is_some_and(|cap| actual_bytes as u64 > cap) {
            return None;
        }
        let basis = if p < WIDE_BASIS_COLUMNS {
            let mut values = Vec::with_capacity(cells);
            for row in 0..n {
                values.extend((0..p).map(|column| basis[(row, column)]));
            }
            ResamplingBasis::Rows { values, columns: p }
        } else {
            ResamplingBasis::Columns(basis)
        };
        Some(Self { basis, residuals, anchor, r, permutation, scales })
    }

    /// Solve a row map with its exact integer multiplicities.
    ///
    /// `Ok(None)` requires pivoted-QR fallback. Rejected small systems are not
    /// counted as completed fits. No rows, uncertainty draws or rank failures
    /// are silently discarded.
    ///
    /// # Errors
    /// Execution-attempt failure, as for the ordinary least-squares backend.
    #[allow(
        clippy::too_many_lines,
        reason = "one routine owns the guarded resampled solve and fallback"
    )]
    pub fn try_coefficients(
        &self,
        rows: &[usize],
        ws: &mut ResampledLeastSquaresWorkspace,
    ) -> Result<Option<Vec<f64>>, StatsError> {
        let n = self.residuals.len();
        let p = match &self.basis {
            ResamplingBasis::Rows { columns, .. } => *columns,
            ResamplingBasis::Columns(basis) => basis.ncols(),
        };
        if rows.len() != n || rows.iter().any(|&r| r >= n) {
            return Ok(None);
        }
        ws.counts.resize(n, 0);
        ws.counts.fill(0);
        for &row in rows {
            ws.counts[row] += 1;
        }
        ws.gram.resize(p * p, 0.0);
        ws.gram.fill(0.0);
        ws.rhs.resize(p, 0.0);
        ws.rhs.fill(0.0);
        if let ResamplingBasis::Columns(basis) = &self.basis {
            // Pack DQ by columns, then use a serial blocked matrix product.
            // The scalar row-wise outer products stride across n-row columns
            // for every multiply; that dominates the 100,000-row p=22 case.
            ws.weighted_basis.resize(n * p, 0.0);
            for col in 0..p {
                let weighted = &mut ws.weighted_basis[col * n..(col + 1) * n];
                let column = basis.col_as_slice(col);
                for ((slot, &value), &count) in weighted.iter_mut().zip(column).zip(&ws.counts) {
                    *slot = value * count as f64;
                }
                // A slice dot avoids a bounds-checked RHS write on every row
                // and uses faer's contiguous SIMD reduction on the packed column.
                ws.rhs[col] = faer::linalg::matmul::dot::inner_prod(
                    faer::ColRef::from_slice(weighted).transpose(),
                    Conj::No,
                    faer::ColRef::from_slice(&self.residuals),
                    Conj::No,
                );
                #[cfg(antecedent_numerical_integrity)]
                super::numerical_integrity::dot(
                    "resampling_rhs_dot",
                    weighted,
                    &self.residuals,
                    ws.rhs[col],
                );
            }
            let weighted = faer::MatRef::from_column_major_slice(&ws.weighted_basis, n, p);
            let gram = faer::MatMut::from_row_major_slice_mut(&mut ws.gram, p, p);
            weighted_gram(gram, basis.as_ref(), weighted);
        } else if let ResamplingBasis::Rows { values, .. } = &self.basis {
            match p {
                2 => accumulate_fixed_width::<2>(values, &self.residuals, ws),
                3 => accumulate_fixed_width::<3>(values, &self.residuals, ws),
                4 => accumulate_fixed_width::<4>(values, &self.residuals, ws),
                5 => accumulate_fixed_width::<5>(values, &self.residuals, ws),
                6 => accumulate_fixed_width::<6>(values, &self.residuals, ws),
                7 => accumulate_fixed_width::<7>(values, &self.residuals, ws),
                _ => accumulate_packed_rows(values, &self.residuals, p, ws),
            }
        }
        for i in 0..p {
            for j in i + 1..p {
                ws.gram[j * p + i] = ws.gram[i * p + j];
            }
        }
        // Gershgorin bounds in an orthonormal basis. This explicitly avoids
        // normal equations in the original, potentially badly scaled design.
        let mut lower = f64::INFINITY;
        let mut upper = 0.0_f64;
        for i in 0..p {
            let radius: f64 = (0..p).filter(|&j| j != i).map(|j| ws.gram[i * p + j].abs()).sum();
            lower = lower.min(ws.gram[i * p + i] - radius);
            upper = upper.max(ws.gram[i * p + i] + radius);
        }
        if !lower.is_finite() || lower <= 0.05 || upper / lower > 100.0 {
            return Ok(None);
        }
        let Some(chol) = crate::gram::cholesky_spd(&ws.gram, p) else {
            return Ok(None);
        };
        let Some(mut delta) = crate::gram::chol_solve(&chol, p, &ws.rhs) else {
            return Ok(None);
        };
        let mut defect = 0.0_f64;
        let mut scale = 0.0_f64;
        for i in 0..p {
            let product: f64 = (0..p).map(|j| ws.gram[i * p + j] * delta[j]).sum();
            defect = defect.max((product - ws.rhs[i]).abs());
            scale = scale.max(
                ws.rhs[i].abs()
                    + (0..p).map(|j| (ws.gram[i * p + j] * delta[j]).abs()).sum::<f64>(),
            );
        }
        if !defect.is_finite() || defect > 64.0 * p as f64 * f64::EPSILON * scale {
            return Ok(None);
        }
        for i in (0..p).rev() {
            let tail: f64 = (i + 1..p).map(|j| self.r[(i, j)] * delta[j]).sum();
            delta[i] = (delta[i] - tail) / self.r[(i, i)];
        }
        let mut coefficients = self.anchor.clone();
        for (i, &change) in delta.iter().enumerate() {
            let original = self.permutation[i];
            coefficients[original] += change / self.scales[original];
        }
        if coefficients.iter().any(|v| !v.is_finite()) {
            return Ok(None);
        }
        antecedent_core::execution_attempt::run_operation(
            antecedent_core::execution_attempt::Operation::LeastSquaresSolve,
            || {
                crate::fit_counts::completed_solve();
                Ok(Some(coefficients))
            },
        )
    }
}

fn weighted_gram(
    mut gram: faer::MatMut<'_, f64>,
    basis: faer::MatRef<'_, f64>,
    weighted: faer::MatRef<'_, f64>,
) {
    let columns = basis.ncols();
    if cfg!(all(target_os = "macos", target_arch = "aarch64"))
        && (32..=64).contains(&columns)
        && basis.nrows() >= 4096
    {
        // The lower half is overwritten by the upper half before the solve.
        // On Apple Silicon both products use GEMM's fixed inner blocking
        // through 64 columns. Above 64, dense GEMM can group the sum differently.
        use faer::linalg::matmul::triangular::{BlockStructure, matmul};
        matmul(
            gram.rb_mut(),
            BlockStructure::TriangularUpper,
            faer::Accum::Replace,
            basis.transpose(),
            BlockStructure::Rectangular,
            weighted,
            BlockStructure::Rectangular,
            1.0,
            faer::Par::Seq,
        );
    } else {
        faer::linalg::matmul::matmul(
            gram.rb_mut(),
            faer::Accum::Replace,
            basis.transpose(),
            weighted,
            1.0,
            faer::Par::Seq,
        );
    }
    #[cfg(antecedent_numerical_integrity)]
    super::numerical_integrity::product(
        "resampling_gram",
        basis.transpose(),
        weighted,
        gram.rb(),
        true,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FaerBackend;

    #[test]
    fn wide_gram_preserves_the_dense_upper_triangle() {
        // Include both dispatch boundaries, an odd width, and ragged inner
        // dimensions. At width 65 faer's dense kernel can change reduction order.
        for (n, p) in [
            (4095, 32),
            (4096, 31),
            (4096, 32),
            (10_003, 32),
            (10_003, 33),
            (10_003, 63),
            (10_003, 64),
            (10_003, 65),
        ] {
            let basis = Mat::<f64>::from_fn(n, p, |row, col| {
                let phase = (row * 17 + col * 371) as f64 * 0.031;
                phase.sin() / (1 + (row + col) % 29) as f64
            });
            let weighted: Vec<_> = (0..n * p)
                .map(|index| {
                    let (col, row) = (index / n, index % n);
                    basis[(row, col)] * ((row * 17 + 3) % 7) as f64
                })
                .collect();
            let weighted = faer::MatRef::from_column_major_slice(&weighted, n, p);
            let mut reference = vec![0.0; p * p];
            let mut candidate = vec![0.0; p * p];
            faer::linalg::matmul::matmul(
                faer::MatMut::from_row_major_slice_mut(&mut reference, p, p),
                faer::Accum::Replace,
                basis.as_ref().transpose(),
                weighted,
                1.0,
                faer::Par::Seq,
            );
            weighted_gram(
                faer::MatMut::from_row_major_slice_mut(&mut candidate, p, p),
                basis.as_ref(),
                weighted,
            );
            for i in 0..p {
                for j in i..p {
                    let index = i * p + j;
                    assert_eq!(
                        candidate[index].to_bits(),
                        reference[index].to_bits(),
                        "n={n} p={p} i={i} j={j}"
                    );
                }
            }
        }
    }

    #[test]
    fn packed_gram_keeps_the_original_accumulation_bits() {
        let p = 3;
        let n = 257;
        let rows: Vec<_> = (0..n * p).map(|i| (i as f64 * 0.13).sin()).collect();
        let residuals: Vec<_> = (0..n).map(|i| (i as f64 * 0.11).cos()).collect();
        let counts: Vec<_> = (0..n).map(|i| i % 7).collect();
        let mut gram = vec![0.0; p * p];
        let mut rhs = vec![0.0; p];
        for r in 0..n {
            if counts[r] == 0 {
                continue;
            }
            for i in 0..p {
                rhs[i] += counts[r] as f64 * rows[r * p + i] * residuals[r];
                for j in i..p {
                    gram[i * p + j] += counts[r] as f64 * rows[r * p + i] * rows[r * p + j];
                }
            }
        }
        let workspace = || ResampledLeastSquaresWorkspace {
            counts: counts.clone(),
            gram: vec![0.0; p * p],
            rhs: vec![0.0; p],
            ..Default::default()
        };
        let mut fixed = workspace();
        accumulate_fixed_width::<3>(&rows, &residuals, &mut fixed);
        let mut generic = workspace();
        accumulate_packed_rows(&rows, &residuals, p, &mut generic);
        for actual in [fixed, generic] {
            assert!(gram.iter().zip(actual.gram).all(|(a, b)| a.to_bits() == b.to_bits()));
            assert!(rhs.iter().zip(actual.rhs).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    fn compare_scaled_same_pairs_resamples() {
        let n = 512;
        let p = 3;
        let mut x = vec![0.0; n * p];
        let mut y = vec![0.0; n];
        for i in 0..n {
            x[i] = 1e-3 * (i as f64 * 0.31).sin();
            x[n + i] = 100.0;
            x[2 * n + i] = (i as f64 * 0.17).cos();
            y[i] = 0.2 + 17.0 * x[i] + 1.5 * x[2 * n + i] + (i as f64 * 0.71).sin();
        }
        let ctx = ExecutionContext::production(19, 1);
        let prepared = ResampledLeastSquares::prepare(&x, n, p, &y, &ctx).unwrap();
        let mut ws = ResampledLeastSquaresWorkspace::default();
        let mut state = 7u64;
        let mut accepted = 0;
        for _ in 0..64 {
            let rows: Vec<_> = (0..n)
                .map(|_| {
                    state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    let mut z = state;
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    usize::try_from((z ^ (z >> 31)) % n as u64).unwrap()
                })
                .collect();
            let source = &x;
            let bx: Vec<_> =
                (0..p).flat_map(|c| rows.iter().map(move |&i| source[c * n + i])).collect();
            let by: Vec<_> = rows.iter().map(|&i| y[i]).collect();
            let expected = FaerBackend.least_squares_coefficients(&bx, n, p, &by).unwrap();
            if let Some(actual) = prepared.try_coefficients(&rows, &mut ws).unwrap() {
                accepted += 1;
                for (a, b) in actual.iter().zip(expected) {
                    assert!((a - b).abs() <= 1e-9 * (1.0 + b.abs()), "{actual:?}, reference {b}");
                }
            }
        }
        assert_eq!(accepted, 64);
        assert!(prepared.try_coefficients(&vec![0; n], &mut ws).unwrap().is_none());
        let offset: Vec<_> = y.iter().map(|v| v + 1e12).collect();
        assert!(ResampledLeastSquares::prepare(&x, n, p, &offset, &ctx).is_none());
        let mut bounded = ctx;
        bounded.cache_policy = antecedent_core::CachePolicy::enabled(Some(0));
        assert!(ResampledLeastSquares::prepare(&x, n, p, &y, &bounded).is_none());
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the test generator samples indices from a nonnegative bounded uniform value"
    )]
    fn compare_wide_resamples(n: usize, replicates: usize) {
        let p = 22;
        let mut state = 317_u64;
        let mut uniform = || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        let mut x = vec![0.0; n * p];
        let mut y = vec![0.0; n];
        for row in 0..n {
            x[row] = 1.0;
            x[n + row] = f64::from(uniform() < 0.5);
            y[row] = 0.3 * x[n + row] + uniform() - 0.5;
            for col in 2..p {
                x[col * n + row] = uniform() - 0.5;
                y[row] += x[col * n + row] / col as f64;
            }
        }
        let maps: Vec<Vec<usize>> = (0..replicates)
            .map(|_| (0..n).map(|_| (uniform() * n as f64) as usize).collect())
            .collect();
        let mut bx = vec![0.0; n * p];
        let mut by = vec![0.0; n];
        let begin = std::time::Instant::now();
        let reference: Vec<_> = maps
            .iter()
            .map(|rows| {
                for col in 0..p {
                    for (row, &source) in rows.iter().enumerate() {
                        bx[col * n + row] = x[col * n + source];
                    }
                }
                for (row, &source) in rows.iter().enumerate() {
                    by[row] = y[source];
                }
                FaerBackend.least_squares_coefficients(&bx, n, p, &by).unwrap()
            })
            .collect();
        let reference_time = begin.elapsed();
        let begin = std::time::Instant::now();
        let ctx = ExecutionContext::production(19, 1);
        let prepared = ResampledLeastSquares::prepare(&x, n, p, &y, &ctx)
            .expect("the practitioner shape must use the prepared solver");
        let mut ws = ResampledLeastSquaresWorkspace::default();
        for (rows, expected) in maps.iter().zip(&reference) {
            let actual = prepared
                .try_coefficients(rows, &mut ws)
                .unwrap()
                .expect("well-conditioned resamples must not fall back");
            for (a, b) in actual.iter().zip(expected) {
                assert!((a - b).abs() <= 1e-10 * (1.0 + b.abs()), "{a} != {b}");
            }
        }
        eprintln!(
            "pairs bootstrap n={n} p={p} replicates={replicates}: QR {reference_time:?}, prepared including setup {:?}",
            begin.elapsed()
        );
        let singular = vec![0; n];
        assert!(prepared.try_coefficients(&singular, &mut ws).unwrap().is_none());
        let mut bounded = ctx.clone();
        bounded.cache_policy = antecedent_core::CachePolicy::enabled(Some(1024));
        assert!(ResampledLeastSquares::prepare(&x, n, p, &y, &bounded).is_none());
        assert!(
            ResampledLeastSquares::prepare(&x, n, p, &y, &ExecutionContext::for_tests(19))
                .is_none()
        );
    }

    #[test]
    fn prepared_resamples_match_full_qr_and_keep_the_singular_fallback() {
        let cases: [(&str, fn()); 2] = [
            ("same pairs with permutation and scaling", compare_scaled_same_pairs_resamples),
            ("wide pairs", || compare_wide_resamples(4096, 12)),
        ];
        for (case, run) in cases {
            eprintln!("prepared resamples case: {case}");
            run();
        }
    }

    #[test]
    #[ignore = "performance comparison at the full practitioner shape"]
    fn practitioner_pairs_bootstrap_matches_full_qr() {
        compare_wide_resamples(100_000, 32);
    }
}
