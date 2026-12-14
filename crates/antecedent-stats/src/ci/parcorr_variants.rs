//! Robust, weighted, and multivariate partial-correlation CI tests.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{ExecutionContext, StreamDomain};
use antecedent_kernels::sanitize_weight;

use super::block_shuffle::{
    copy_shuffled_blocks, query_stream_salt, residual_null_pvalue, shuffled_block_order,
};
use super::parcorr::PartialCorrelation;
use super::residualize::{ZDesign, residual_is_uninformative, weighted_pearson};
use super::types::{
    CiBatchRequest, CiBatchResult, CiResult, CiWorkspace, ConditionalIndependenceTest,
    ConfidenceMethod, PreparedCiTest, SignificanceMethod,
};
use crate::error::StatsError;
use crate::gram::{chol_log_det, cholesky_spd};
use crate::special::normal_ppf;

/// Smallest admissible pivot of the Cholesky factor of a unit-diagonal block scatter: the
/// conditional sd of a standardised column given the others. Below it the block is rank
/// deficient to working precision (`R² > 1 − 1e-12`).
const BLOCK_PIVOT_MIN: f64 = 1e-6;

/// A leading canonical correlation this close to 1 is what a failed Cholesky of `I − A Aᵀ`
/// may legitimately mean; anything smaller is a numerical failure, not perfect dependence.
const PERFECT_DEPENDENCE_EIGEN: f64 = 1.0 - 1e-9;

/// Midranks of a finite column (ties share the average rank), the shared kernel midrank owner
/// behind a finiteness refusal.
pub(crate) fn rank_column(col: &[f64], out: &mut [f64]) -> Result<(), StatsError> {
    if col.iter().any(|v| !v.is_finite()) {
        return Err(StatsError::Shape { message: "non-finite values in rank transform" });
    }
    antecedent_kernels::midranks_into(col, out)
        .map_err(|_| StatsError::Shape { message: "rank buffer length mismatch" })?;
    Ok(())
}

/// Van der Waerden normal scores `Φ⁻¹(rank / (n + 1))` of a column (midranks for ties).
///
/// Ranks alone give a partial *Spearman* correlation, whose null is not exactly the Student-t
/// one even under a Gaussian copula (`ρ_xz = ρ_yz = 0.9` gives a nonzero partial Spearman
/// under conditional independence). The normal-score transform maps a Gaussian copula back to
/// Gaussian margins, which is what the partial-correlation reference assumes.
pub(crate) fn normal_scores_column(col: &[f64], out: &mut [f64]) -> Result<(), StatsError> {
    rank_column(col, out)?;
    let denom = col.len() as f64 + 1.0;
    for v in out.iter_mut() {
        *v = normal_ppf(*v / denom);
    }
    Ok(())
}

/// Kish effective sample size after the same [`sanitize_weight`] the weighted
/// statistic applies: `n_eff = (Σw)² / Σw²`. Zero / non-finite / negative
/// weights contribute nothing and cannot inflate df.
fn kish_effective_n(weights: &[f64]) -> f64 {
    let clean: Vec<f64> = weights.iter().map(|&w| sanitize_weight(w)).collect();
    antecedent_kernels::kish_ess(&clean)
}

/// Robust (nonparanormal) partial correlation: van der Waerden normal scores of each column,
/// then ordinary partial correlation.
#[derive(Clone, Debug, Default)]
pub struct RobustPartialCorrelation {
    inner: PartialCorrelation,
}

impl RobustPartialCorrelation {
    /// Construct.
    #[must_use]
    pub fn new() -> Self {
        Self { inner: PartialCorrelation::new() }
    }
}

impl ConditionalIndependenceTest for RobustPartialCorrelation {
    fn test_batch(
        &self,
        prepared: &PreparedCiTest,
        request: &CiBatchRequest<'_>,
        workspace: &mut CiWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<CiBatchResult, StatsError> {
        prepared.ensure_compatible(request)?;
        let request = &prepared.bind_request(request);
        let n = request.nrows()?;
        let mut ranked: Vec<Vec<f64>> = request.columns.iter().map(|_| vec![0.0; n]).collect();
        for (c, col) in request.columns.iter().enumerate() {
            normal_scores_column(col, &mut ranked[c])?;
        }
        let refs: Vec<&[f64]> = ranked.iter().map(Vec::as_slice).collect();
        let req = CiBatchRequest {
            columns: &refs,
            queries: request.queries,
            z_flat: request.z_flat,
            significance: request.significance,
            confidence: request.confidence,
        };
        self.inner.test_batch(prepared, &req, workspace, ctx)
    }

    fn attainable_p(&self) -> super::types::AttainableP {
        super::types::AttainableP::AnalyticOrBlockShuffle
    }
}

/// Weighted partial correlation: weighted least-squares residualization on `[1 | Z]`
/// followed by weighted Pearson correlation of the residuals.
///
/// Row scaling by `sqrt(w)` alone is *not* used because the downstream kernel regresses
/// on an unscaled intercept and centers with unweighted means, which is invalid for
/// heterogeneous weights.
#[derive(Clone, Debug)]
pub struct WeightedPartialCorrelation {
    /// Per-row weights. By default their length must equal a batch's row count; see
    /// [`Self::aligned_to_series_end`] for lagged discovery frames.
    pub weights: Vec<f64>,
    /// When set, `weights` may be longer than a batch: lagged discovery frames drop leading
    /// rows, so the *last* `nrows` weights are used (frame row `i` observes series time
    /// `offset + i`, which suffix alignment matches).
    pub align_to_series_end: bool,
}

impl WeightedPartialCorrelation {
    /// Construct with one weight per row of every batch this test sees; a batch of any other
    /// length is a [`StatsError::Shape`] rather than a silently misaligned weighting.
    #[must_use]
    pub fn new(weights: Vec<f64>) -> Self {
        Self { weights, align_to_series_end: false }
    }

    /// Construct for lagged frames: `weights` covers the whole series and a batch's rows are
    /// its trailing `nrows` observations. The caller asserts the frame drops only leading rows.
    #[must_use]
    pub fn aligned_to_series_end(weights: Vec<f64>) -> Self {
        Self { weights, align_to_series_end: true }
    }

    fn weights_for(&self, n: usize) -> Result<&[f64], StatsError> {
        let m = self.weights.len();
        if self.align_to_series_end {
            if m < n {
                return Err(StatsError::Shape { message: "weights length < nrows" });
            }
            Ok(&self.weights[m - n..])
        } else if m == n {
            Ok(&self.weights)
        } else {
            Err(StatsError::Shape {
                message: "weights length differs from nrows (use aligned_to_series_end for \
                          lagged frames)",
            })
        }
    }
}

impl ConditionalIndependenceTest for WeightedPartialCorrelation {
    fn series_aligned_weights_len(&self) -> Option<usize> {
        self.align_to_series_end.then_some(self.weights.len())
    }

    fn test_batch(
        &self,
        prepared: &PreparedCiTest,
        request: &CiBatchRequest<'_>,
        _workspace: &mut CiWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<CiBatchResult, StatsError> {
        prepared.ensure_compatible(request)?;
        let request = &prepared.bind_request(request);
        let n = request.nrows()?;
        let weights = self.weights_for(n)?;
        super::residualize::ensure_valid_weights(weights)?;
        let magnitude = weights.iter().copied().fold(0.0, f64::max);
        // All of the fit, shuffled statistic and degrees of freedom depend only
        // on relative weights. Remove common scales that can break raw moments.
        let scaled;
        let weights = if magnitude > 0.0 && !(1e-130..=1e130).contains(&magnitude) {
            scaled = weights.iter().map(|weight| weight / magnitude).collect::<Vec<_>>();
            scaled.as_slice()
        } else {
            weights
        };
        let policy = &ctx.kernel_policy;
        let mut results = Vec::with_capacity(request.queries.len());
        for q in request.queries {
            let z = &request.z_flat[q.z_start..q.z_start + q.z_len];
            let design = ZDesign::fit(request.columns, z, Some(weights), n)?;
            let ex = design.residuals(request.columns[q.x])?;
            let ey = design.residuals(request.columns[q.y])?;
            let r = weighted_pearson(policy, &ex, &ey, weights)?
                .ok_or(StatsError::Shape { message: "degenerate weighted correlation" })?;
            let df = kish_effective_n(weights) - 2.0 - (q.z_len as f64);
            let result = match request.significance {
                SignificanceMethod::Analytic => {
                    if df <= 0.0 {
                        return Err(StatsError::Shape { message: "non-positive residual df" });
                    }
                    let p = crate::ci::analytic::analytic_parcorr_pvalue(r, df);
                    let ci = match request.confidence {
                        ConfidenceMethod::None => None,
                        ConfidenceMethod::Analytic { level } => {
                            Some(crate::ci::analytic::analytic_parcorr_ci(r, df, level))
                        }
                    };
                    CiResult { statistic: r, p_value: p, df, ci }
                }
                SignificanceMethod::BlockShuffle { replicates, block_size } => {
                    if block_size == 0 || replicates == 0 {
                        return Err(StatsError::Shape {
                            message: "block shuffle needs positive block_size and replicates",
                        });
                    }
                    // Block-permute the weighted X residual (weights stay aligned with rows):
                    // the same residual null as unweighted ParCorr, valid with a non-empty Z.
                    let mut rng = ctx.rng.stream_for(
                        StreamDomain::StatsCi,
                        0x77C1_u64 ^ query_stream_salt(&[q.x], &[q.y], z),
                    );
                    let p = residual_null_pvalue(
                        policy,
                        &ex,
                        &ey,
                        Some(weights),
                        replicates,
                        block_size,
                        &mut rng,
                    )?;
                    CiResult { statistic: r, p_value: p, df, ci: None }
                }
            };
            results.push(result);
        }
        Ok(CiBatchResult { results })
    }

    fn attainable_p(&self) -> super::types::AttainableP {
        super::types::AttainableP::AnalyticOrBlockShuffle
    }
}

/// Multivariate partial correlation via block residualization and first canonical
/// correlation.
///
/// Each column of X and Y is residualized against Z by OLS; the leading canonical
/// correlation between residual blocks is the dependence statistic. When both blocks
/// are scalar this reduces to ordinary partial correlation.
///
/// ## Significance for block (`px > 1` or `py > 1`) queries
///
/// The analytic p-value is Bartlett's chi-square test on Wilks' Lambda, combining
/// **all** `min(px, py)` canonical correlations:
///
/// ```text
/// Λ    = Π (1 − ρ_i²)
/// chi2 = -[(n - q) - (px + py + 1)/2] · ln Λ,   df = px · py
/// ```
///
/// with `q = |Z| + 1` the rank of the partialled-out design. `BlockShuffle`
/// significance permutes whole rows of the X residual block and recomputes `Λ` from
/// scratch per replicate.
///
/// The reported `statistic` remains the leading canonical correlation `ρ₁` — an
/// interpretable dependence strength on `[0, 1]` that downstream link scoring can
/// compare across edges. The chi-square is not comparable across block shapes, so it
/// is not surfaced as the statistic. No confidence interval is reported for block
/// queries: `ρ₁` is a maximum over linear combinations of both blocks, so its null
/// distribution is not the Fisher-z one a naive interval would assume.
///
/// **History.** Before this was corrected, both paths were badly anti-conservative.
/// The analytic path reapplied the bivariate `ParCorr` t-test to `ρ₁` alone with an
/// ad hoc `df` shift, and the shuffle path permuted a *fixed* leading-CCA projection
/// estimated once on the observed sample — a direction chosen to maximize the
/// observed correlation, so it stayed favourable under permutation. Measured Type I
/// at nominal α = 0.05 was ≈0.34 at `px = py = 2` and ≈0.81 at `px = py = 3`, rising
/// with `n`. It is now ≈0.05 across shapes; see `multivariate_block_calibration_gate`
/// in `crate::ci::calibration` (internal calibration suite, run via `assurance/measurement.sh`).
#[derive(Clone, Debug, Default)]
pub struct MultivariatePartialCorrelation {
    inner: PartialCorrelation,
}

/// Column indexes of one multivariate block test: the `X` and `Y` blocks and the conditioning
/// columns, all into the `columns` passed alongside.
#[derive(Debug, Clone, Copy)]
pub struct BlockTest<'a> {
    /// Columns of the `X` block.
    pub x_cols: &'a [usize],
    /// Columns of the `Y` block.
    pub y_cols: &'a [usize],
    /// Conditioning columns.
    pub z_flat: &'a [usize],
}

impl MultivariatePartialCorrelation {
    /// Construct.
    #[must_use]
    pub fn new() -> Self {
        Self { inner: PartialCorrelation::new() }
    }

    /// Test independence of two multivariate blocks given Z columns.
    ///
    /// `x_cols` / `y_cols` are indexes into `columns`; Z via `z_flat`.
    ///
    /// # Errors
    ///
    /// Shape failures.
    pub fn test_blocks(
        &self,
        columns: &[&[f64]],
        blocks: &BlockTest<'_>,
        significance: SignificanceMethod,
        workspace: &mut CiWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<CiResult, StatsError> {
        let BlockTest { x_cols, y_cols, z_flat } = *blocks;
        if x_cols.is_empty() || y_cols.is_empty() {
            return Err(StatsError::Shape { message: "empty X or Y block" });
        }
        // Scalar path: exact partial correlation.
        if x_cols.len() == 1 && y_cols.len() == 1 {
            let n = columns[0].len();
            let mut owned: Vec<Vec<f64>> = Vec::with_capacity(2 + z_flat.len());
            owned.push(columns[x_cols[0]].to_vec());
            owned.push(columns[y_cols[0]].to_vec());
            for &z in z_flat {
                if columns[z].len() != n {
                    return Err(StatsError::Shape { message: "column length mismatch" });
                }
                owned.push(columns[z].to_vec());
            }
            let refs: Vec<&[f64]> = owned.iter().map(Vec::as_slice).collect();
            let z_idx: Vec<usize> = (2..2 + z_flat.len()).collect();
            return self.inner.test_one(&refs, &z_idx, significance, workspace, ctx);
        }

        let n = columns[0].len();
        for &c in x_cols.iter().chain(y_cols.iter()).chain(z_flat.iter()) {
            if columns[c].len() != n {
                return Err(StatsError::Shape { message: "column length mismatch" });
            }
        }
        // A column that is both tested and conditioned on (or on both sides of the test) is
        // residualised on itself: the leftover is rounding noise, and its scatter is still
        // positive, so Wilks' Lambda would be computed from noise.
        if x_cols.iter().any(|c| y_cols.contains(c)) {
            return Err(StatsError::Shape { message: "X and Y blocks share a column" });
        }
        if z_flat.iter().any(|c| x_cols.contains(c) || y_cols.contains(c)) {
            return Err(StatsError::Shape {
                message: "conditioning set contains a tested (X or Y) column",
            });
        }

        let rx = residualize_block(columns, x_cols, z_flat, n)?;
        let ry = residualize_block(columns, y_cols, z_flat, n)?;
        let px = x_cols.len();
        let py = y_cols.len();
        let observed = residual_canonical(&rx, &ry, n, px, py)?;

        match significance {
            SignificanceMethod::Analytic => {
                // Bartlett's chi-square on Wilks' Lambda, over *all* min(px, py)
                // canonical correlations:
                //
                //     chi2 = -[(n - q) - (px + py + 1)/2] * ln Λ,  df = px * py
                //
                // where q = |Z| + 1 is the rank of the design already partialled
                // out (intercept included), so `n - q` is the residual sample size
                // entering the canonical-correlation analysis.
                let q = z_flat.len() as f64 + 1.0;
                let n_resid = n as f64 - q;
                let df = (px * py) as f64;
                let multiplier = n_resid - f64::midpoint((px + py) as f64, 1.0);
                if multiplier <= 0.0 {
                    return Err(StatsError::Shape { message: "non-positive residual df" });
                }
                let chi2 = -multiplier * observed.ln_lambda;
                let p = crate::special::gamma_q(df / 2.0, chi2.max(0.0) / 2.0);
                Ok(CiResult {
                    // The reported statistic stays the leading canonical
                    // correlation: it is the interpretable dependence strength on a
                    // [0, 1] scale, and downstream link scoring compares it across
                    // edges. Significance comes from the chi-square above, which is
                    // on a different scale and not comparable across block shapes.
                    statistic: observed.leading_rho,
                    p_value: p,
                    df,
                    // No interval. A Fisher-z CI on ρ would be anti-conservative for
                    // exactly the reason the old p-value was: ρ is a maximum over
                    // linear combinations of both blocks, not a single bivariate
                    // correlation, so its null distribution is not the Fisher-z one.
                    ci: None,
                })
            }
            SignificanceMethod::BlockShuffle { replicates, block_size } => {
                if block_size == 0 || replicates == 0 {
                    return Err(StatsError::Shape {
                        message: "block shuffle needs positive block_size and replicates",
                    });
                }
                // Permute whole rows of the X residual block and recompute Wilks'
                // Lambda from scratch each replicate.
                //
                // The previous implementation projected onto the leading canonical
                // directions once, on the observed sample, and then permuted that
                // fixed one-dimensional score. Those directions were chosen to
                // maximize the observed correlation, so they stayed favourable under
                // permutation and the null was under-dispersed -- the same
                // anti-conservative bias the analytic path had. Re-deriving the
                // canonical structure inside every replicate is what makes this an
                // honest permutation test.
                let mut rng = ctx.rng.stream_for(
                    StreamDomain::StatsCi,
                    0x77C2_u64 ^ query_stream_salt(x_cols, y_cols, z_flat),
                );
                let mut order = Vec::new();
                let mut permuted = vec![0.0; n * px];
                let mut at_least_as_extreme = 0u32;
                for _ in 0..replicates {
                    let width = shuffled_block_order(n, block_size, &mut rng, &mut order);
                    for (source, target) in rx.chunks_exact(n).zip(permuted.chunks_exact_mut(n)) {
                        copy_shuffled_blocks(source, target, width, &order);
                    }
                    // Smaller Lambda means stronger dependence, so "at least as
                    // extreme" is <=.
                    if residual_canonical(&permuted, &ry, n, px, py)?.ln_lambda
                        <= observed.ln_lambda
                    {
                        at_least_as_extreme += 1;
                    }
                }
                let p = (f64::from(at_least_as_extreme) + 1.0) / (f64::from(replicates) + 1.0);
                Ok(CiResult {
                    statistic: observed.leading_rho,
                    p_value: p,
                    df: (px * py) as f64,
                    ci: None,
                })
            }
        }
    }
}

impl ConditionalIndependenceTest for MultivariatePartialCorrelation {
    fn test_batch(
        &self,
        prepared: &PreparedCiTest,
        request: &CiBatchRequest<'_>,
        workspace: &mut CiWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<CiBatchResult, StatsError> {
        prepared.ensure_compatible(request)?;
        let request = &prepared.bind_request(request);
        // Scalar queries: exact ParCorr. Block queries go through test_blocks via pairwise wrapper.
        self.inner.test_batch(prepared, request, workspace, ctx)
    }

    fn attainable_p(&self) -> super::types::AttainableP {
        super::types::AttainableP::AnalyticOrBlockShuffle
    }
}

/// Residualize each column in `idxs` against the Z design (intercept + Z columns), through
/// the shared [`ZDesign`] (centred and scaled, so offset-invariant like scalar `ParCorr`).
///
/// A column that is constant, or explained by Z to working precision, is refused: what remains
/// of it is rounding residue whose scatter is still positive.
fn residualize_block(
    columns: &[&[f64]],
    idxs: &[usize],
    z_flat: &[usize],
    n: usize,
) -> Result<Vec<f64>, StatsError> {
    let design = ZDesign::fit(columns, z_flat, None, n)?;
    let mut out = Vec::with_capacity(n * idxs.len());
    for &c in idxs {
        let resid = design.residuals(columns[c])?;
        if residual_is_uninformative(&columns[c][..n], &resid) {
            return Err(StatsError::Shape {
                message: "a block column is constant or fully explained by the conditioning set",
            });
        }
        out.extend_from_slice(&resid);
    }
    Ok(out)
}

/// Canonical dependence of two residual blocks (col-major `n×px`, `n×py`).
///
/// `Λ = Π (1 − ρ_i²)` over all `min(px, py)` canonical correlations. The leading
/// ρ and Λ are taken from the same unregularized whitened Gram matrix so the
/// reported statistic and Wilks p-value cannot disagree on degeneracy.
///
/// Computed by whitening each block against its own scatter matrix and taking the
/// determinant of `I − A Aᵀ`, where `A = Lx⁻¹ Sxy Ly⁻ᵀ` is the whitened
/// cross-covariance whose singular values are exactly the canonical correlations.
///
/// The tempting shortcut is the Schur-complement identity
/// `Λ = det(S) / (det(Sxx)·det(Syy))` on the joint scatter `S` of `[Rx Ry]`, but it
/// is numerically fragile in precisely the case that matters: as dependence
/// approaches perfect, `det(S) → 0` and the joint Cholesky fails outright, turning
/// "overwhelmingly significant" into an error. Whitening keeps every intermediate
/// bounded — the singular values of `A` live in `[0, 1]` — so strong dependence
/// degrades smoothly to `Λ → 0` instead of blowing up.
///
/// `Λ` is invariant to a common divisor of the scatter matrices, so raw
/// cross-products are used without scaling by `n`.
struct ResidualCanonical {
    ln_lambda: f64,
    leading_rho: f64,
}

fn residual_canonical(
    rx: &[f64],
    ry: &[f64],
    n: usize,
    px: usize,
    py: usize,
) -> Result<ResidualCanonical, StatsError> {
    let cross = |a: &[f64], pa: usize, b: &[f64], pb: usize| {
        let mut out = vec![0.0; pa * pb];
        for i in 0..pa {
            for j in 0..pb {
                let mut s = 0.0;
                for r in 0..n {
                    s += a[i * n + r] * b[j * n + r];
                }
                out[i * pb + j] = s;
            }
        }
        out
    };
    // Forward substitution: return L^-1 * M for lower-triangular L (row-major, d x d)
    // and M (d x cols, row-major).
    let forward = |l: &[f64], d: usize, m: &[f64], cols: usize| {
        let mut out = vec![0.0; d * cols];
        for c in 0..cols {
            for i in 0..d {
                let mut acc = m[i * cols + c];
                for j in 0..i {
                    acc -= l[i * d + j] * out[j * cols + c];
                }
                out[i * cols + c] = acc / l[i * d + i];
            }
        }
        out
    };

    let degenerate =
        || StatsError::Shape { message: "singular residual block in multivariate ParCorr" };
    let sxx = cross(rx, px, rx, px);
    let syy = cross(ry, py, ry, py);
    let sxy = cross(rx, px, ry, py);
    // A block that is internally rank-deficient is a real degeneracy in the caller's
    // data, not a numerical artifact, so this stays an error.
    // Λ and the canonical correlations are invariant to column scaling; work on the
    // unit-diagonal (correlation-scale) scatter so rank deficiency is judged relative to each
    // column's own variance, not against an absolute zero.
    let dx: Vec<f64> = (0..px).map(|i| sxx[i * px + i].sqrt()).collect();
    let dy: Vec<f64> = (0..py).map(|i| syy[i * py + i].sqrt()).collect();
    if dx.iter().chain(dy.iter()).any(|d| !(d.is_finite() && *d > 0.0)) {
        return Err(degenerate());
    }
    let (mut sxx, mut syy, mut sxy) = (sxx, syy, sxy);
    for i in 0..px {
        for j in 0..px {
            sxx[i * px + j] /= dx[i] * dx[j];
        }
        for j in 0..py {
            sxy[i * py + j] /= dx[i] * dy[j];
        }
    }
    for i in 0..py {
        for j in 0..py {
            syy[i * py + j] /= dy[i] * dy[j];
        }
    }
    let lx = cholesky_spd(&sxx, px).ok_or_else(degenerate)?;
    let ly = cholesky_spd(&syy, py).ok_or_else(degenerate)?;
    if (0..px).any(|i| lx[i * px + i] < BLOCK_PIVOT_MIN)
        || (0..py).any(|i| ly[i * py + i] < BLOCK_PIVOT_MIN)
    {
        return Err(degenerate());
    }

    // b = Lx^-1 Sxy, then a^T = Ly^-1 b^T, so a = Lx^-1 Sxy Ly^-T.
    let b = forward(&lx, px, &sxy, py);
    let mut bt = vec![0.0; py * px];
    for i in 0..px {
        for j in 0..py {
            bt[j * px + i] = b[i * py + j];
        }
    }
    let at = forward(&ly, py, &bt, px);

    // Work in whichever of A A^T / A^T A is smaller; both have the same nonzero
    // eigenvalues, namely the squared canonical correlations.
    let k = px.min(py);
    let mut gram = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            let mut s = 0.0;
            if px <= py {
                // (A A^T)_ij = sum_m at[m*px+i] * at[m*px+j]
                for m in 0..py {
                    s += at[m * px + i] * at[m * px + j];
                }
            } else {
                // (A^T A)_ij with A^T stored row-major as `at` (py x px).
                for m in 0..px {
                    s += at[i * px + m] * at[j * px + m];
                }
            }
            gram[i * k + j] = s;
        }
    }

    let mut eye_minus = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            eye_minus[i * k + j] = f64::from(u8::from(i == j)) - gram[i * k + j];
        }
    }

    // Cholesky failing here means some canonical correlation has reached 1 to
    // working precision: the blocks are perfectly dependent. That is a valid
    // answer (Λ = 0, chi-square = +inf, p = 0), not an error, so floor Λ at the
    // smallest positive normal rather than propagating a failure.
    let leading_eigen = leading_psd_eigenvalue(&gram, k)?;
    let ln_lambda = if let Some(l) = cholesky_spd(&eye_minus, k) {
        chol_log_det(&l, k)
    } else {
        // The Cholesky failure only means "rho reached 1" if some canonical correlation
        // did; otherwise it is a numerical failure that must not become p = 0.
        if leading_eigen < PERFECT_DEPENDENCE_EIGEN {
            return Err(StatsError::Shape {
                message: "canonical correlation factorization failed without perfect dependence",
            });
        }
        f64::MIN_POSITIVE.ln()
    };
    Ok(ResidualCanonical { ln_lambda, leading_rho: leading_eigen.sqrt().min(1.0) })
}

/// Largest eigenvalue of a small symmetric positive semidefinite Gram matrix.
///
/// Taken from the symmetric eigendecomposition. A power iteration from a fixed start vector
/// returns a wrong value when that vector is orthogonal to the leading eigenvector (an
/// exchangeable block with a difference-direction dependence gives `[[g, -g], [-g, g]]`, whose
/// product with the uniform start is exactly zero and was reported as no dependence at all),
/// and converges slowly when the two leading eigenvalues are close.
fn leading_psd_eigenvalue(gram: &[f64], k: usize) -> Result<f64, StatsError> {
    if k == 0 {
        return Ok(0.0);
    }
    if k == 1 {
        return Ok(gram[0].max(0.0));
    }
    let (values, _) = crate::covariance::symmetric_eigen(gram, k)?;
    Ok(values.into_iter().fold(0.0_f64, f64::max))
}

#[cfg(test)]
mod tests {
    #[test]
    fn review_ranks_preserve_distinct_values_under_rescaling() {
        let mut ranks = [0.0; 4];
        rank_column(&[3e-20, 1e-20, 1e-20, 2e-20], &mut ranks).unwrap();
        assert!(
            ranks
                .iter()
                .zip([4.0_f64, 1.5, 1.5, 3.0].iter())
                .all(|(p, q)| p.to_bits() == q.to_bits())
        );
    }

    #[test]
    fn review_rank_column_refuses_nonfinite() {
        let mut ranks = [0.0; 3];
        let err = rank_column(&[1.0, f64::NAN, 2.0], &mut ranks).unwrap_err();
        assert!(matches!(err, StatsError::Shape { .. }));
        assert!(ranks.iter().all(|&r| r == 0.0), "must not publish finite ranks on error");
        let err = rank_column(&[1.0, f64::INFINITY, 2.0], &mut ranks).unwrap_err();
        assert!(matches!(err, StatsError::Shape { .. }));
    }

    use super::*;
    use crate::ci::types::CiQuery;
    use antecedent_core::KernelPolicy;

    #[test]
    fn review_robust_refuses_nan_before_statistic() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let y = [1.0, f64::NAN, 3.0, 4.0];
        let cols: [&[f64]; 2] = [&x, &y];
        let queries = [CiQuery { x: 0, y: 1, z_start: 0, z_len: 0 }];
        let req = CiBatchRequest {
            columns: &cols,
            queries: &queries,
            z_flat: &[],
            significance: SignificanceMethod::Analytic,
            confidence: ConfidenceMethod::default(),
        };
        let mut ws = CiWorkspace::default();
        let ctx = ExecutionContext::for_tests(1);
        let err =
            RobustPartialCorrelation::new().test_batch_adhoc(&req, &mut ws, &ctx).unwrap_err();
        assert!(matches!(err, StatsError::Shape { .. }));
    }

    #[test]
    fn robust_detects_monotonic_dependence() {
        let n = 200usize;
        let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let y: Vec<f64> = x.iter().map(|&v| v.powi(3)).collect();
        let cols: [&[f64]; 2] = [&x, &y];
        let queries = [CiQuery { x: 0, y: 1, z_start: 0, z_len: 0 }];
        let req = CiBatchRequest {
            columns: &cols,
            queries: &queries,
            z_flat: &[],
            significance: SignificanceMethod::Analytic,
            confidence: ConfidenceMethod::default(),
        };
        let mut ws = CiWorkspace::default();
        let ctx = ExecutionContext::for_tests(1);
        let out = RobustPartialCorrelation::new().test_batch_adhoc(&req, &mut ws, &ctx).unwrap();
        assert!(out.results[0].p_value < 1e-3);
    }

    #[test]
    fn review_weighted_correlation_is_scale_invariant() {
        let x = [1.0, 1.0 + 1e-9, 1.0 + 2e-9];
        let y = [2.0, 2.1, 2.2];
        let w = [1.0, 1.0, 1.0];
        let policy = KernelPolicy::default_policy();
        let r1 = weighted_pearson(&policy, &x, &y, &w).unwrap().expect("unit-scale correlation");
        let scale = 1e-4;
        let xs: Vec<f64> = x.iter().map(|v| v * scale).collect();
        let ys: Vec<f64> = y.iter().map(|v| v * scale).collect();
        let r2 = weighted_pearson(&policy, &xs, &ys, &w).unwrap().expect("small-scale correlation");
        assert!((r1 - r2).abs() < 1e-12, "r1={r1} r2={r2}");
    }

    #[test]
    fn review_weighted_df_uses_kish_effective_n() {
        let n = 40usize;
        let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let y: Vec<f64> = (0..n).map(|i| 0.5 * i as f64 + 0.1).collect();
        let cols: [&[f64]; 2] = [&x, &y];
        let queries = [CiQuery { x: 0, y: 1, z_start: 0, z_len: 0 }];
        let req = CiBatchRequest {
            columns: &cols,
            queries: &queries,
            z_flat: &[],
            significance: SignificanceMethod::Analytic,
            confidence: ConfidenceMethod::default(),
        };
        let mut ws = CiWorkspace::default();
        let ctx = ExecutionContext::for_tests(9);

        let equal = WeightedPartialCorrelation::new(vec![1.0; n])
            .test_batch_adhoc(&req, &mut ws, &ctx)
            .unwrap();
        let unweighted_df = (n as f64) - 2.0;
        assert!(
            (equal.results[0].df - unweighted_df).abs() < 1e-12,
            "equal weights must reproduce unweighted df; got {}",
            equal.results[0].df
        );

        // One weight near 1, the rest near 0 (still enough mass that df > 0).
        let mut concentrated = vec![0.02; n];
        concentrated[0] = 1.0;
        let sum: f64 = concentrated.iter().sum();
        let sum_sq: f64 = concentrated.iter().map(|w| w * w).sum();
        let expected_n_eff = (sum * sum) / sum_sq;
        let expected_df = expected_n_eff - 2.0;
        assert!(expected_n_eff < 4.0, "fixture n_eff={expected_n_eff}");
        assert!(expected_df > 0.0);

        let out = WeightedPartialCorrelation::new(concentrated.clone())
            .test_batch_adhoc(&req, &mut ws, &ctx)
            .unwrap();
        let r = out.results[0].statistic;
        let df = out.results[0].df;
        let p = out.results[0].p_value;
        assert!((df - expected_df).abs() < 1e-12, "df={df} expected={expected_df}");
        assert!(df < unweighted_df / 5.0);
        let p_naive = crate::ci::analytic::analytic_parcorr_pvalue(r, unweighted_df);
        assert!(
            p > p_naive,
            "Kish df must inflate the p-value vs n−2−|Z|; p={p} p_naive={p_naive} df={df} r={r}"
        );

        // Explicit zeros must not inflate df (same positive mass as five unit weights).
        let mut with_zeros = vec![0.0; n];
        for w in &mut with_zeros[..5] {
            *w = 1.0;
        }
        assert!((kish_effective_n(&with_zeros) - 5.0).abs() < 1e-12);
        let zero_padded = WeightedPartialCorrelation::new(with_zeros)
            .test_batch_adhoc(&req, &mut ws, &ctx)
            .unwrap();
        assert!((zero_padded.results[0].df - 3.0).abs() < 1e-12);
    }

    #[test]
    fn weighted_unit_matches_parcorr() {
        let n = 100usize;
        let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let y: Vec<f64> = (0..n).map(|i| 2.0 * i as f64).collect();
        let w = vec![1.0; n];
        let cols: [&[f64]; 2] = [&x, &y];
        let queries = [CiQuery { x: 0, y: 1, z_start: 0, z_len: 0 }];
        let req = CiBatchRequest {
            columns: &cols,
            queries: &queries,
            z_flat: &[],
            significance: SignificanceMethod::Analytic,
            confidence: ConfidenceMethod::default(),
        };
        let mut ws = CiWorkspace::default();
        let ctx = ExecutionContext::for_tests(2);
        let a = PartialCorrelation::new().test_batch_adhoc(&req, &mut ws, &ctx).unwrap();
        let b = WeightedPartialCorrelation::new(w).test_batch_adhoc(&req, &mut ws, &ctx).unwrap();
        assert!((a.results[0].statistic - b.results[0].statistic).abs() < 1e-9);
    }

    #[test]
    fn weighted_correlation_ignores_extreme_common_weight_scales() {
        let series = [-1.0, 0.0, 1.0, 0.0];
        let request = CiBatchRequest {
            columns: &[&series, &series],
            queries: &[CiQuery { x: 0, y: 1, z_start: 0, z_len: 0 }],
            z_flat: &[],
            significance: SignificanceMethod::Analytic,
            confidence: ConfidenceMethod::None,
        };
        for weight in [1.0, 1e-200, 1e150, 1e155, 1e308] {
            let result = WeightedPartialCorrelation::new(vec![weight; 4])
                .test_batch_adhoc(
                    &request,
                    &mut CiWorkspace::default(),
                    &ExecutionContext::for_tests(1),
                )
                .unwrap();
            assert!((result.results[0].statistic - 1.0).abs() < 1e-14);
            assert!((result.results[0].df - 2.0).abs() < 1e-14);
        }
    }

    #[test]
    fn weighted_independent_nonzero_means_near_zero() {
        // Independent columns with large common offsets and heterogeneous weights must
        // not produce spurious correlation (regression test for the sqrt-w scaling bug).
        let n = 200usize;
        let x: Vec<f64> = (0..n).map(|i| 10.0 + ((i * 37 + 11) % 17) as f64 * 0.01).collect();
        let y: Vec<f64> = (0..n).map(|i| 10.0 + ((i * 53 + 5) % 19) as f64 * 0.01).collect();
        let w: Vec<f64> = (0..n).map(|i| 0.1 + ((i * 29 + 3) % 23) as f64 * 0.5).collect();
        let cols: [&[f64]; 2] = [&x, &y];
        let queries = [CiQuery { x: 0, y: 1, z_start: 0, z_len: 0 }];
        let req = CiBatchRequest {
            columns: &cols,
            queries: &queries,
            z_flat: &[],
            significance: SignificanceMethod::Analytic,
            confidence: ConfidenceMethod::default(),
        };
        let mut ws = CiWorkspace::default();
        let ctx = ExecutionContext::for_tests(7);
        let out = WeightedPartialCorrelation::new(w).test_batch_adhoc(&req, &mut ws, &ctx).unwrap();
        assert!(
            out.results[0].statistic.abs() < 0.2,
            "spurious weighted correlation: {}",
            out.results[0].statistic
        );
        assert!(out.results[0].p_value > 0.01, "p={}", out.results[0].p_value);
    }

    /// NaN, infinite or negative weights are refused, not silently zeroed: a zeroed row drops
    /// out of the fit with nothing in the result saying so. Explicit zero weights still work.
    #[test]
    fn weighted_refuses_nonfinite_or_negative_weights() {
        let n = 80usize;
        let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let y: Vec<f64> = (0..n).map(|i| ((i * 7) % 11) as f64).collect();
        let z: Vec<f64> = (0..n).map(|i| ((i * 5) % 13) as f64).collect();
        let cols: [&[f64]; 3] = [&x, &y, &z];
        let z_flat = [2usize];
        let ctx = ExecutionContext::for_tests(8);
        let mut ws = CiWorkspace::default();
        for z_len in [0usize, 1] {
            let queries = [CiQuery { x: 0, y: 1, z_start: 0, z_len }];
            let req = CiBatchRequest {
                columns: &cols,
                queries: &queries,
                z_flat: &z_flat,
                significance: SignificanceMethod::Analytic,
                confidence: ConfidenceMethod::default(),
            };
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -2.0] {
                let mut w = vec![1.0; n];
                w[7] = bad;
                let err = WeightedPartialCorrelation::new(w)
                    .test_batch_adhoc(&req, &mut ws, &ctx)
                    .unwrap_err();
                assert!(matches!(err, StatsError::Shape { .. }), "{bad}: {err:?}");
            }
            let mut w = vec![1.0; n];
            w[7] = 0.0;
            assert!(
                WeightedPartialCorrelation::new(w).test_batch_adhoc(&req, &mut ws, &ctx).is_ok()
            );
        }
    }

    #[test]
    fn review_leading_rho_matches_wilks_when_one_canonical() {
        let n = 120usize;
        let x: Vec<f64> = (0..n).map(|i| (i as f64) * 0.03).collect();
        let y1: Vec<f64> = x.iter().map(|&v| 0.7 * v + 0.05 * v.sin()).collect();
        let y2: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.11).cos()).collect();
        let cols: [&[f64]; 3] = [&x, &y1, &y2];
        let rx = residualize_block(&cols, &[0], &[], n).unwrap();
        let ry = residualize_block(&cols, &[1, 2], &[], n).unwrap();
        let canon = residual_canonical(&rx, &ry, n, 1, 2).unwrap();
        let expected = (1.0 - canon.ln_lambda.exp()).max(0.0).sqrt();
        assert!(
            (canon.leading_rho - expected).abs() < 1e-12,
            "rho={} wilks-implied={}",
            canon.leading_rho,
            expected
        );
        let mut ws = CiWorkspace::default();
        let ctx = ExecutionContext::for_tests(11);
        let out = MultivariatePartialCorrelation::new()
            .test_blocks(
                &cols,
                &BlockTest { x_cols: &[0], y_cols: &[1, 2], z_flat: &[] },
                SignificanceMethod::Analytic,
                &mut ws,
                &ctx,
            )
            .unwrap();
        assert!((out.statistic - canon.leading_rho).abs() < 1e-12);
    }

    #[test]
    fn multivariate_scalar_matches_parcorr() {
        let n = 150usize;
        let x: Vec<f64> = (0..n).map(|i| (i as f64) * 0.01).collect();
        let y: Vec<f64> = x.iter().map(|&v| 0.8 * v + 0.1).collect();
        let z: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
        let cols: [&[f64]; 3] = [&x, &y, &z];
        let mut ws = CiWorkspace::default();
        let ctx = ExecutionContext::for_tests(3);
        let a = PartialCorrelation::new()
            .test_one(&cols, &[2], SignificanceMethod::Analytic, &mut ws, &ctx)
            .unwrap();
        let b = MultivariatePartialCorrelation::new()
            .test_blocks(
                &cols,
                &BlockTest { x_cols: &[0], y_cols: &[1], z_flat: &[2] },
                SignificanceMethod::Analytic,
                &mut ws,
                &ctx,
            )
            .unwrap();
        assert!((a.statistic - b.statistic).abs() < 1e-8);
    }

    use crate::test_util::centered_uniform as lcg_unit;

    fn analytic_req<'a>(
        cols: &'a [&'a [f64]],
        queries: &'a [CiQuery],
        z_flat: &'a [usize],
    ) -> CiBatchRequest<'a> {
        CiBatchRequest {
            columns: cols,
            queries,
            z_flat,
            significance: SignificanceMethod::Analytic,
            confidence: ConfidenceMethod::None,
        }
    }

    /// Normal scores of the ranks of [3, 1, 2] are Φ⁻¹(3/4), Φ⁻¹(1/4), Φ⁻¹(1/2) — a partial
    /// Spearman on plain ranks has no such transform.
    #[test]
    fn robust_uses_van_der_waerden_normal_scores() {
        let mut out = [0.0; 3];
        normal_scores_column(&[3.0, 1.0, 2.0], &mut out).unwrap();
        let q75 = 0.674_489_750_196_081_7;
        assert!((out[0] - q75).abs() < 1e-9, "{out:?}");
        assert!((out[1] + q75).abs() < 1e-9, "{out:?}");
        assert!(out[2].abs() < 1e-12, "{out:?}");
        // Ties take the midrank: ranks [1.5, 1.5, 3] -> Φ⁻¹(0.375), Φ⁻¹(0.375), Φ⁻¹(0.75).
        normal_scores_column(&[5.0, 5.0, 9.0], &mut out).unwrap();
        assert!((out[0] - out[1]).abs() < 1e-15);
        assert!((out[0] + 0.318_639_363_964_375_1).abs() < 1e-9, "{out:?}");
        assert!((out[2] - q75).abs() < 1e-9, "{out:?}");
    }

    /// The robust statistic itself, against an independent 60-digit reference: van der Waerden
    /// scores of the midranks of every column (ties present), residualisation of x and y on
    /// `[1, z]`, Pearson correlation of the residuals, and the two-sided Student-t p-value with
    /// `n - 2 - |Z|` degrees of freedom.
    #[test]
    fn robust_partial_correlation_matches_the_independent_reference_statistic_and_p_value() {
        let x = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 3.5, 8.0, 7.0];
        let y = [2.0, 7.0, 1.0, 8.0, 2.0, 8.0, 1.0, 8.0, 2.0, 8.5, 4.0, 5.0];
        let z = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let cols: [&[f64]; 3] = [&x, &y, &z];
        let queries = [CiQuery { x: 0, y: 1, z_start: 0, z_len: 1 }];
        let z_flat = [2usize];
        let ctx = ExecutionContext::for_tests(1);
        let mut ws = CiWorkspace::default();
        let out = RobustPartialCorrelation::new()
            .test_batch_adhoc(&analytic_req(&cols, &queries, &z_flat), &mut ws, &ctx)
            .unwrap();
        let result = &out.results[0];
        assert!(
            (result.statistic - (-0.049_863_723_895_505_89)).abs() < 1e-12,
            "statistic {}",
            result.statistic
        );
        assert!(
            (result.p_value - 0.884_242_941_130_385_5).abs() < 1e-10,
            "p-value {}",
            result.p_value
        );
    }

    /// Weighted / multivariate residualisation used uncentred normal equations and refused a
    /// well-posed design ("singular Z design") once Z sat ~3e4 sd's from zero.
    #[test]
    fn weighted_and_multivariate_are_offset_invariant_in_conditioning() {
        let n = 90usize;
        let z0 = lcg_unit(n, 21);
        let x: Vec<f64> = lcg_unit(n, 22).iter().zip(&z0).map(|(e, z)| 0.8 * z + e).collect();
        let y: Vec<f64> = lcg_unit(n, 23).iter().zip(&z0).map(|(e, z)| -0.6 * z + e).collect();
        let x2: Vec<f64> = lcg_unit(n, 24).iter().zip(&z0).map(|(e, z)| 0.3 * z + e).collect();
        let w: Vec<f64> = (0..n).map(|i| 0.5 + (i % 5) as f64).collect();
        let ctx = ExecutionContext::for_tests(3);
        let mut ws = CiWorkspace::default();
        let queries = [CiQuery { x: 0, y: 1, z_start: 0, z_len: 1 }];
        let z_flat = [2usize];

        let base_cols: [&[f64]; 3] = [&x, &y, &z0];
        let base_w = WeightedPartialCorrelation::new(w.clone())
            .test_batch_adhoc(&analytic_req(&base_cols, &queries, &z_flat), &mut ws, &ctx)
            .unwrap();
        let base_cols4: [&[f64]; 4] = [&x, &x2, &y, &z0];
        let base_m = MultivariatePartialCorrelation::new()
            .test_blocks(
                &base_cols4,
                &BlockTest { x_cols: &[0, 1], y_cols: &[2], z_flat: &[3] },
                SignificanceMethod::Analytic,
                &mut ws,
                &ctx,
            )
            .unwrap();
        for offset in [1e3, 1e5, 1.7e9] {
            let z: Vec<f64> = z0.iter().map(|v| v + offset).collect();
            let cols: [&[f64]; 3] = [&x, &y, &z];
            let wt = WeightedPartialCorrelation::new(w.clone())
                .test_batch_adhoc(&analytic_req(&cols, &queries, &z_flat), &mut ws, &ctx)
                .unwrap_or_else(|e| panic!("weighted refused offset {offset}: {e}"));
            let tol = 1e-8 + 100.0 * f64::EPSILON * offset;
            assert!(
                (wt.results[0].statistic - base_w.results[0].statistic).abs() < tol,
                "weighted offset {offset}: {} vs {}",
                wt.results[0].statistic,
                base_w.results[0].statistic
            );
            let cols4: [&[f64]; 4] = [&x, &x2, &y, &z];
            let mv = MultivariatePartialCorrelation::new()
                .test_blocks(
                    &cols4,
                    &BlockTest { x_cols: &[0, 1], y_cols: &[2], z_flat: &[3] },
                    SignificanceMethod::Analytic,
                    &mut ws,
                    &ctx,
                )
                .unwrap_or_else(|e| panic!("multivariate refused offset {offset}: {e}"));
            assert!(
                (mv.statistic - base_m.statistic).abs() < tol,
                "multivariate offset {offset}: {} vs {}",
                mv.statistic,
                base_m.statistic
            );
        }
    }

    #[test]
    fn weights_of_the_wrong_length_are_refused_unless_series_aligned() {
        let n = 30usize;
        let x = lcg_unit(n, 31);
        let y = lcg_unit(n, 32);
        let cols: [&[f64]; 2] = [&x, &y];
        let queries = [CiQuery { x: 0, y: 1, z_start: 0, z_len: 0 }];
        let mut ws = CiWorkspace::default();
        let ctx = ExecutionContext::for_tests(4);
        let long: Vec<f64> = (0..n + 7).map(|i| 1.0 + (i % 4) as f64).collect();
        let req = analytic_req(&cols, &queries, &[]);
        let err = WeightedPartialCorrelation::new(long.clone())
            .test_batch_adhoc(&req, &mut ws, &ctx)
            .unwrap_err();
        assert!(matches!(err, StatsError::Shape { .. }), "{err:?}");
        let short: Vec<f64> = long[..n - 1].to_vec();
        for aligned in [false, true] {
            let t = if aligned {
                WeightedPartialCorrelation::aligned_to_series_end(short.clone())
            } else {
                WeightedPartialCorrelation::new(short.clone())
            };
            assert!(t.test_batch_adhoc(&req, &mut ws, &ctx).is_err(), "aligned={aligned}");
        }
        let suffix = long[7..].to_vec();
        let exact =
            WeightedPartialCorrelation::new(suffix).test_batch_adhoc(&req, &mut ws, &ctx).unwrap();
        let aligned = WeightedPartialCorrelation::aligned_to_series_end(long)
            .test_batch_adhoc(&req, &mut ws, &ctx)
            .unwrap();
        assert_eq!(exact.results[0].statistic.to_bits(), aligned.results[0].statistic.to_bits());
    }

    /// Weighted block null with a conditioning set: exact enumeration of the 3! arrangements of
    /// the weighted X residual (weights stay with their rows).
    #[test]
    fn weighted_block_shuffle_with_z_matches_exact_enumeration() {
        let z = [0.3, -1.1, 0.8, 1.9, -0.7, 0.2];
        let x = [3.1, -2.9, 2.6, 6.1, -2.0, 1.1];
        let y = [0.5, -1.3, 1.0, 1.6, -0.2, 1.4];
        let w = [1.0, 2.0, 0.5, 3.0, 1.5, 1.0];
        let sw: f64 = w.iter().sum();
        let wmean = |v: &[f64]| v.iter().zip(&w).map(|(a, b)| a * b).sum::<f64>() / sw;
        let wresid = |t: &[f64]| {
            let (mz, mt) = (wmean(&z), wmean(t));
            let szz: f64 = (0..6).map(|i| w[i] * (z[i] - mz) * (z[i] - mz)).sum();
            let szt: f64 = (0..6).map(|i| w[i] * (z[i] - mz) * (t[i] - mt)).sum();
            (0..6).map(|i| (t[i] - mt) - (szt / szz) * (z[i] - mz)).collect::<Vec<f64>>()
        };
        let wcorr = |a: &[f64], b: &[f64]| {
            let (ma, mb) = (wmean(a), wmean(b));
            let sab: f64 = (0..6).map(|i| w[i] * (a[i] - ma) * (b[i] - mb)).sum();
            let saa: f64 = (0..6).map(|i| w[i] * (a[i] - ma) * (a[i] - ma)).sum();
            let sbb: f64 = (0..6).map(|i| w[i] * (b[i] - mb) * (b[i] - mb)).sum();
            sab / (saa * sbb).sqrt()
        };
        let (rx, ry) = (wresid(&x), wresid(&y));
        let observed = wcorr(&rx, &ry).abs();
        let mut extreme = 0usize;
        for order in [[0usize, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
            let mut px: Vec<f64> = Vec::new();
            for b in order {
                px.extend_from_slice(&rx[2 * b..2 * b + 2]);
            }
            if wcorr(&px, &ry).abs() >= observed * (1.0 - 1e-12) {
                extreme += 1;
            }
        }
        let exact = extreme as f64 / 6.0;
        let cols: [&[f64]; 3] = [&x, &y, &z];
        let queries = [CiQuery { x: 0, y: 1, z_start: 0, z_len: 1 }];
        let req = CiBatchRequest {
            columns: &cols,
            queries: &queries,
            z_flat: &[2],
            significance: SignificanceMethod::BlockShuffle { replicates: 6000, block_size: 2 },
            confidence: ConfidenceMethod::None,
        };
        let mut ws = CiWorkspace::default();
        let ctx = ExecutionContext::for_tests(9);
        let out = WeightedPartialCorrelation::new(w.to_vec())
            .test_batch_adhoc(&req, &mut ws, &ctx)
            .unwrap();
        assert!(
            (out.results[0].p_value - exact).abs() < 0.03,
            "p={} exact={exact}",
            out.results[0].p_value
        );
    }

    #[test]
    fn multivariate_refuses_overlapping_x_y_z_blocks() {
        let n = 50usize;
        let a = lcg_unit(n, 41);
        let b = lcg_unit(n, 42);
        let c = lcg_unit(n, 43);
        let cols: [&[f64]; 3] = [&a, &b, &c];
        let mut ws = CiWorkspace::default();
        let ctx = ExecutionContext::for_tests(5);
        let mv = MultivariatePartialCorrelation::new();
        let sig = SignificanceMethod::Analytic;
        assert!(
            mv.test_blocks(
                &cols,
                &BlockTest { x_cols: &[0, 1], y_cols: &[1, 2], z_flat: &[] },
                sig,
                &mut ws,
                &ctx
            )
            .is_err()
        );
        assert!(
            mv.test_blocks(
                &cols,
                &BlockTest { x_cols: &[0, 1], y_cols: &[2], z_flat: &[1] },
                sig,
                &mut ws,
                &ctx
            )
            .is_err()
        );
        assert!(
            mv.test_blocks(
                &cols,
                &BlockTest { x_cols: &[0, 1], y_cols: &[2], z_flat: &[] },
                sig,
                &mut ws,
                &ctx
            )
            .is_ok()
        );
    }

    /// A rank-deficient block (x2 = 2 x1) is a degeneracy, judged relative to the block's own
    /// variance, not an absolute zero the rounding residue happens to clear.
    #[test]
    fn multivariate_refuses_collinear_blocks() {
        let n = 60usize;
        let x1 = lcg_unit(n, 51);
        let x2: Vec<f64> = x1.iter().map(|v| 2.0 * v).collect();
        let y = lcg_unit(n, 52);
        let cols: [&[f64]; 3] = [&x1, &x2, &y];
        let mut ws = CiWorkspace::default();
        let ctx = ExecutionContext::for_tests(6);
        let err = MultivariatePartialCorrelation::new()
            .test_blocks(
                &cols,
                &BlockTest { x_cols: &[0, 1], y_cols: &[2], z_flat: &[] },
                SignificanceMethod::Analytic,
                &mut ws,
                &ctx,
            )
            .unwrap_err();
        assert!(matches!(err, StatsError::Shape { .. }), "{err:?}");
    }

    /// Perfect dependence between blocks is a valid p ≈ 0, not an error.
    #[test]
    fn multivariate_perfect_block_dependence_reports_zero_p() {
        let n = 80usize;
        let x1 = lcg_unit(n, 61);
        let x2 = lcg_unit(n, 62);
        let y1 = x1.clone();
        let y2 = lcg_unit(n, 63);
        let cols: [&[f64]; 4] = [&x1, &x2, &y1, &y2];
        let mut ws = CiWorkspace::default();
        let ctx = ExecutionContext::for_tests(7);
        let out = MultivariatePartialCorrelation::new()
            .test_blocks(
                &cols,
                &BlockTest { x_cols: &[0, 1], y_cols: &[2, 3], z_flat: &[] },
                SignificanceMethod::Analytic,
                &mut ws,
                &ctx,
            )
            .unwrap();
        assert!(out.p_value < 1e-12, "p={}", out.p_value);
        assert!((out.statistic - 1.0).abs() < 1e-6, "rho={}", out.statistic);
    }
}
