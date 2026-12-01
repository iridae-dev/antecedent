//! Sandwich / HAC coefficient covariance estimators.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg_attr(
    test,
    allow(
        clippy::cast_possible_truncation,
        reason = "test fixtures compare exact constants and index with small literals"
    )
)]

use crate::cluster::{
    bartlett_weight, effective_nw_lag, intern_cluster_tuples, multiway_subset_masks,
    panel_hac_meat_matrix, validate_panel_hac,
};
use crate::error::StatsError;

/// Sandwich / HAC covariance kind.
#[derive(Clone, Copy, Debug)]
pub enum SandwichKind<'a> {
    /// Classical `σ² (XᵀX)⁻¹`.
    Homoskedastic,
    /// HC0 (White).
    Hc0,
    /// HC1: HC0 · n/(n−p).
    Hc1,
    /// HC2: leverage-adjusted.
    Hc2,
    /// HC3: jackknife-style leverage adjustment.
    Hc3,
    /// One-way cluster-robust.
    Cluster {
        /// Cluster id per row (length `nrows`).
        groups: &'a [u32],
    },
    /// Multiway cluster-robust (Cameron–Gelbach–Miller 2011 inclusion–exclusion).
    Multiway {
        /// One group-id slice per clustering dimension (each length `nrows`).
        dimensions: &'a [&'a [u32]],
    },
    /// Newey–West (1987) HAC with a Bartlett kernel. The effective maximum
    /// lag is `min(lag, nrows - 1)` and the weights use that effective bandwidth,
    /// `1 - ell / (effective_lag + 1)`, matching [`crate::effective_nw_lag`].
    NeweyWest {
        /// Requested maximum lag (inclusive), capped to the available row span.
        lag: usize,
    },
    /// Panel cluster + within-unit temporal HAC (Arellano 1987-style).
    ///
    /// Lag products use explicit integer `time` labels within each unit.
    /// Cross-unit lag products are never formed. Finite-sample cluster DF
    /// correction uses `G = #units`.
    ///
    /// `lag = 0` is **not** "no serial correlation": it is the full Arellano cluster meat
    /// `Σ_g s_g s_g'`, which keeps every within-unit cross product at weight 1 and so allows
    /// arbitrary within-unit dependence. `lag = L ≥ 1` is a Bartlett-truncated within-unit HAC
    /// (weights `1 − ℓ/(L_eff+1) < 1`, lags beyond `L_eff` dropped) and therefore accounts
    /// for *less* dependence than `lag = 0`. A requested lag above the panel's widest time
    /// span is capped; see [`crate::panel_effective_lag`]. `(unit, time)` must be unique at
    /// every lag.
    PanelClusterHac {
        /// Unit id per row (length `nrows`).
        groups: &'a [u32],
        /// Calendar / index time per row (length `nrows`); unique with `groups`.
        time: &'a [i64],
        /// Bartlett max lag within each unit (`0` = full cluster meat, see above).
        lag: usize,
    },
}

/// Coefficient covariance `p×p` (row-major) from design + residuals.
///
/// Consumes retained residuals and `X` only — does not refit.
/// Bread is `(XᵀX)⁻¹` (OLS / working-residual sandwich).
///
/// # Errors
///
/// Shape mismatch, empty design, or singular bread matrix.
pub fn coefficient_covariance(
    x_colmajor: &[f64],
    nrows: usize,
    ncols: usize,
    residuals: &[f64],
    kind: SandwichKind<'_>,
) -> Result<Vec<f64>, StatsError> {
    coefficient_covariance_in(
        x_colmajor,
        nrows,
        ncols,
        residuals,
        kind,
        &crate::execution_quote::open_execution(),
    )
}

/// [`coefficient_covariance`] against `ctx`'s execution budget.
///
/// Multiway clustering quotes `(2^d − 1) · n` before the inclusion–exclusion. A miss is
/// [`StatsError::Search`] and the subsets are not entered.
///
/// # Errors
/// Shape mismatch, empty design, singular bread matrix, or a quote the execution does not hold.
pub fn coefficient_covariance_in(
    x_colmajor: &[f64],
    nrows: usize,
    ncols: usize,
    residuals: &[f64],
    kind: SandwichKind<'_>,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<Vec<f64>, StatsError> {
    sandwich_from_multipliers(x_colmajor, nrows, ncols, residuals, None, kind, ctx)
}

/// HC2 variance of one OLS coefficient with its Bell–McCaffrey degrees of freedom.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Hc2Coefficient {
    /// HC2 sandwich variance of the coefficient.
    pub variance: f64,
    /// Satterthwaite degrees of freedom of the variance estimate under homoskedastic errors.
    pub degrees_of_freedom: f64,
}

/// HC2 variance of coefficient `coefficient` and its Bell–McCaffrey (2002) degrees of freedom,
/// the small-sample reference of Imbens and Kolesár (2016).
///
/// With `w = X (XᵀX)⁻¹ e_c`, leverages `h_i` and `M = I − H`, the HC2 variance is the quadratic
/// form `εᵀ A ε` in the errors with `A = M D M`, `D = diag(w_i² / (1 − h_i))`. Its mean under
/// homoskedastic errors is `σ² Σ w_i²`, so the Satterthwaite degrees of freedom are
/// `(tr A)² / tr(A²)`, with `tr A = Σ w_i²` and
/// `tr(A²) = Σ_i d_i² (1 − 2 h_i) + tr((BS)²)` for `B = (XᵀX)⁻¹`, `S = Σ d_i x_i x_iᵀ`, which
/// costs `O(n p²)` rather than forming `M`. For an intercept and a binary regressor the variance
/// is `s₁²/n₁ + s₀²/n₀` and the degrees of freedom reduce to Welch's with equal arm variances.
///
/// # Errors
///
/// Shape mismatch, a singular design, a row of leverage 1 (HC2 is undefined there), or degrees
/// of freedom that are not finite and positive.
pub fn hc2_coefficient_bell_mccaffrey(
    x_colmajor: &[f64],
    nrows: usize,
    ncols: usize,
    residuals: &[f64],
    coefficient: usize,
) -> Result<Hc2Coefficient, StatsError> {
    if coefficient >= ncols {
        return Err(StatsError::Shape { message: "coefficient index outside the design" });
    }
    let covariance =
        coefficient_covariance(x_colmajor, nrows, ncols, residuals, SandwichKind::Hc2)?;
    let variance = covariance[coefficient * ncols + coefficient];
    // In the orthogonalised coordinates `z_i = Tᵀ x_i` (`B = T Tᵀ`): `w_i = z_i · T[c, :]`,
    // `h_i = |z_i|²`, and `tr((BS)²) = |Σ d_i z_i z_iᵀ|_F²`, so no Gram matrix is formed.
    let basis = sandwich_basis(x_colmajor, nrows, ncols, None)?;
    let selector = &basis.t[coefficient * ncols..(coefficient + 1) * ncols];
    let (mut trace, mut diagonal) = (0.0, 0.0);
    let mut weighted_gram = vec![0.0; ncols * ncols];
    for (i, h) in basis.hat.iter().enumerate() {
        let w: f64 = (0..ncols).map(|a| selector[a] * basis.z[a * nrows + i]).sum();
        let d = w * w / (1.0 - h);
        trace += w * w;
        diagonal += d * d * (1.0 - 2.0 * h);
        accumulate_xx(&mut weighted_gram, &basis.z, nrows, ncols, i, d);
    }
    let product_trace: f64 = weighted_gram.iter().map(|v| v * v).sum();
    let degrees_of_freedom = trace * trace / (diagonal + product_trace);
    if !(variance.is_finite() && degrees_of_freedom.is_finite() && degrees_of_freedom > 0.0) {
        return Err(StatsError::Backend(
            "Bell–McCaffrey degrees of freedom are not finite and positive".into(),
        ));
    }
    Ok(Hc2Coefficient { variance, degrees_of_freedom })
}

/// Score / GLM sandwich: meat from score multipliers `u_i` (`s_i = u_i x_i`),
/// bread `(XᵀWX)⁻¹` with diagonal Fisher weights `w`.
///
/// For identity-Gaussian with `u = y−μ` and `w = 1` and a robust `kind` this matches
/// [`coefficient_covariance`]. Does not refit.
///
/// [`SandwichKind::Homoskedastic`] is refused on this path: the model-based GLM covariance
/// is `φ (XᵀWX)⁻¹` and this function has no dispersion `φ`, so returning the bare Fisher
/// bread would silently assume `φ = 1`. Callers with a known dispersion scale the bread
/// themselves; every other kind is dispersion-free.
///
/// # Errors
///
/// Shape mismatch, empty design, singular bread matrix, or `Homoskedastic`.
pub fn score_coefficient_covariance(
    x_colmajor: &[f64],
    nrows: usize,
    ncols: usize,
    score_multipliers: &[f64],
    fisher_weights: &[f64],
    kind: SandwichKind<'_>,
) -> Result<Vec<f64>, StatsError> {
    if fisher_weights.len() != nrows {
        return Err(StatsError::Shape { message: "fisher_weights length != nrows" });
    }
    if matches!(kind, SandwichKind::Homoskedastic) {
        return Err(StatsError::Shape {
            message: "score covariance has no Homoskedastic form: it needs a dispersion, \
                      use a robust kind or scale (X'WX)^-1 by the model dispersion",
        });
    }
    sandwich_from_multipliers(
        x_colmajor,
        nrows,
        ncols,
        score_multipliers,
        Some(fisher_weights),
        kind,
        &crate::execution_quote::open_execution(),
    )
}

fn sandwich_from_multipliers(
    x_colmajor: &[f64],
    nrows: usize,
    ncols: usize,
    multipliers: &[f64],
    fisher_weights: Option<&[f64]>,
    kind: SandwichKind<'_>,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<Vec<f64>, StatsError> {
    if multipliers.len() != nrows {
        return Err(StatsError::Shape { message: "score/residual length != nrows" });
    }
    if x_colmajor.len() < nrows.saturating_mul(ncols) {
        return Err(StatsError::Shape { message: "X buffer too short" });
    }
    if nrows == 0 || ncols == 0 {
        return Err(StatsError::Shape { message: "covariance needs positive dimensions" });
    }

    if x_colmajor[..nrows * ncols].iter().chain(multipliers).any(|v| !v.is_finite()) {
        return Err(StatsError::Backend("covariance inputs must be finite".into()));
    }
    if fisher_weights.is_some_and(|w| w.iter().any(|v| !v.is_finite() || *v < 0.0)) {
        return Err(StatsError::Backend("Fisher weights must be finite and nonnegative".into()));
    }

    // Factor the (weighted) design instead of inverting its Gram matrix: the Gram matrix
    // squares the condition number, which loses every digit of a design with a large common
    // offset or near-collinear columns. `z` are the design rows in coordinates where the
    // information matrix is the identity, and `t` maps them back to coefficients.
    let basis = sandwich_basis(x_colmajor, nrows, ncols, fisher_weights)?;
    let SandwichBasis { z, t, hat } = basis;
    let (x_colmajor, bread) = (z.as_slice(), t.as_slice());

    match kind {
        SandwichKind::Homoskedastic => {
            if fisher_weights.is_some() {
                // Unreachable through the public entry points (the score path refuses
                // `Homoskedastic`); a bare Fisher bread would assume dispersion 1.
                return Err(StatsError::Shape {
                    message: "homoskedastic covariance needs a dispersion on the score path",
                });
            }
            if nrows <= ncols {
                return Err(StatsError::Shape { message: "non-positive residual df" });
            }
            let rss: f64 = multipliers.iter().map(|e| e * e).sum();
            let sigma2 = rss / (nrows as f64 - ncols as f64);
            Ok(congruence(bread, &identity(ncols), ncols).iter().map(|v| v * sigma2).collect())
        }
        SandwichKind::Hc0 | SandwichKind::Hc1 | SandwichKind::Hc2 | SandwichKind::Hc3 => {
            let meat = hc_meat(x_colmajor, nrows, ncols, multipliers, &hat, kind)?;
            Ok(congruence(bread, &meat, ncols))
        }
        SandwichKind::Cluster { groups } => {
            if groups.len() != nrows {
                return Err(StatsError::Shape { message: "cluster groups length != nrows" });
            }
            let meat = cluster_meat(x_colmajor, nrows, ncols, multipliers, groups)?;
            let g = distinct_count(groups);
            let scale = cluster_finite_sample(nrows, ncols, g)?;
            let meat: Vec<f64> = meat.iter().map(|v| v * scale).collect();
            Ok(congruence(bread, &meat, ncols))
        }
        SandwichKind::Multiway { dimensions } => {
            if dimensions.is_empty() {
                return Err(StatsError::Shape { message: "multiway needs ≥1 dimension" });
            }
            for d in dimensions {
                if d.len() != nrows {
                    return Err(StatsError::Shape {
                        message: "multiway dimension length != nrows",
                    });
                }
            }
            let meat = multiway_meat(x_colmajor, nrows, ncols, multipliers, dimensions, ctx)?;
            Ok(congruence(bread, &meat, ncols))
        }
        SandwichKind::NeweyWest { lag } => {
            let meat = newey_west_meat(x_colmajor, nrows, ncols, multipliers, lag)?;
            Ok(congruence(bread, &meat, ncols))
        }
        SandwichKind::PanelClusterHac { groups, time, lag } => {
            if groups.len() != nrows {
                return Err(StatsError::Shape { message: "panel HAC groups length != nrows" });
            }
            if time.len() != nrows {
                return Err(StatsError::Shape { message: "panel HAC time length != nrows" });
            }
            // lag = 0 is Arellano/cluster meat (Σ_g s_g s_g'), not White Σ u_it². The same
            // (unit, time) uniqueness contract applies as for lag ≥ 1.
            if lag == 0 {
                validate_panel_hac(multipliers, groups, time)?;
                let meat = cluster_meat(x_colmajor, nrows, ncols, multipliers, groups)?;
                let g = distinct_count(groups);
                let scale = cluster_finite_sample(nrows, ncols, g)?;
                let meat: Vec<f64> = meat.iter().map(|v| v * scale).collect();
                return Ok(congruence(bread, &meat, ncols));
            }
            let (meat, g) =
                panel_hac_meat_matrix(x_colmajor, nrows, ncols, multipliers, groups, time, lag)?;
            let scale = cluster_finite_sample(nrows, ncols, g)?;
            let meat: Vec<f64> = meat.iter().map(|v| v * scale).collect();
            Ok(congruence(bread, &meat, ncols))
        }
    }
}

/// A leverage within this distance of 1 is treated as exactly 1 (HC2/HC3 undefined).
const LEVERAGE_SATURATION: f64 = 1e-8;

#[allow(
    clippy::needless_range_loop,
    reason = "index-based loop over parallel arrays; the subscript also names the matrix coordinate"
)]
fn hc_meat(
    x_colmajor: &[f64],
    nrows: usize,
    ncols: usize,
    multipliers: &[f64],
    leverage: &[f64],
    kind: SandwichKind<'_>,
) -> Result<Vec<f64>, StatsError> {
    let hat = match kind {
        SandwichKind::Hc2 | SandwichKind::Hc3 => {
            let hat = leverage.to_vec();
            // `h_ii = 1` (a row that alone identifies a coefficient, e.g. its own dummy)
            // makes the residual exactly 0 and the `e²/(1−h)` adjustment 0/0: the estimator
            // is undefined there. Clamping `h` would inflate rounding-noise residuals by
            // `1/(1−h)²`, so refuse instead and name the rows.
            let saturated: Vec<usize> = (0..nrows)
                .filter(|&i| {
                    hat[i]
                        .partial_cmp(&(1.0 - LEVERAGE_SATURATION))
                        .is_none_or(std::cmp::Ordering::is_gt)
                })
                .collect();
            if !saturated.is_empty() {
                let shown: Vec<String> =
                    saturated.iter().take(5).map(ToString::to_string).collect();
                return Err(StatsError::Backend(format!(
                    "HC2/HC3 are undefined for {} row(s) with leverage 1 (rows {}{}); \
                     use HC0/HC1 or drop the saturated rows",
                    saturated.len(),
                    shown.join(", "),
                    if saturated.len() > shown.len() { ", …" } else { "" },
                )));
            }
            Some(hat)
        }
        _ => None,
    };
    let mut meat = vec![0.0; ncols * ncols];
    for i in 0..nrows {
        let e = multipliers[i];
        let adj = match kind {
            SandwichKind::Hc0 | SandwichKind::Hc1 => e * e,
            SandwichKind::Hc2 => {
                let h = hc_leverage(hat.as_deref(), i)?;
                (e * e) / (1.0 - h)
            }
            SandwichKind::Hc3 => {
                let h = hc_leverage(hat.as_deref(), i)?;
                let d = 1.0 - h;
                (e * e) / (d * d)
            }
            SandwichKind::Homoskedastic
            | SandwichKind::Cluster { .. }
            | SandwichKind::Multiway { .. }
            | SandwichKind::NeweyWest { .. }
            | SandwichKind::PanelClusterHac { .. } => {
                return Err(StatsError::Shape { message: "HC meat is only defined for HC0–HC3" });
            }
        };
        accumulate_xx(&mut meat, x_colmajor, nrows, ncols, i, adj);
    }
    if matches!(kind, SandwichKind::Hc1) {
        if nrows <= ncols {
            return Err(StatsError::Shape { message: "non-positive residual df" });
        }
        let scale = nrows as f64 / (nrows as f64 - ncols as f64);
        for v in &mut meat {
            *v *= scale;
        }
    }
    Ok(meat)
}

fn hc_leverage(hat: Option<&[f64]>, row: usize) -> Result<f64, StatsError> {
    let h = hat.ok_or(StatsError::Shape { message: "HC2/HC3 leverage vector missing" })?;
    h.get(row)
        .copied()
        .ok_or(StatsError::Shape { message: "HC2/HC3 leverage vector is shorter than the design" })
        .map(|v| v.max(0.0))
}

#[allow(
    clippy::unnecessary_wraps,
    reason = "returns Result to match the fallible sibling paths it is dispatched alongside"
)]
fn cluster_meat(
    x_colmajor: &[f64],
    nrows: usize,
    ncols: usize,
    residuals: &[f64],
    groups: &[u32],
) -> Result<Vec<f64>, StatsError> {
    // Map cluster id → score sum vector.
    let mut order: Vec<usize> = (0..nrows).collect();
    order.sort_by_key(|&i| groups[i]);
    let mut meat = vec![0.0; ncols * ncols];
    let mut score = vec![0.0; ncols];
    let mut idx = 0usize;
    while idx < nrows {
        let g = groups[order[idx]];
        score.fill(0.0);
        while idx < nrows && groups[order[idx]] == g {
            let i = order[idx];
            let e = residuals[i];
            for c in 0..ncols {
                score[c] += e * x_colmajor[c * nrows + i];
            }
            idx += 1;
        }
        for a in 0..ncols {
            for b in 0..ncols {
                meat[a * ncols + b] += score[a] * score[b];
            }
        }
    }
    Ok(meat)
}

fn cluster_finite_sample(n: usize, p: usize, g: usize) -> Result<f64, StatsError> {
    // Standard cluster DF correction: (G/(G−1)) · ((n−1)/(n−p)).
    if g < 2 {
        return Err(StatsError::FewClusters {
            clusters: u64::try_from(g).unwrap_or(u64::MAX),
            minimum: 2,
            rendered: "shape error: cluster-robust variance requires at least 2 clusters",
        });
    }
    if n <= p {
        return Err(StatsError::Shape { message: "non-positive residual df" });
    }
    Ok((g as f64 / (g as f64 - 1.0)) * ((n as f64 - 1.0) / (n as f64 - p as f64)))
}

fn multiway_meat(
    x_colmajor: &[f64],
    nrows: usize,
    ncols: usize,
    residuals: &[f64],
    dimensions: &[&[u32]],
    ctx: &antecedent_core::ExecutionContext,
) -> Result<Vec<f64>, StatsError> {
    // Two-way: V1 + V2 − V12. General: inclusion–exclusion over non-empty subsets.
    let d = dimensions.len();
    if d == 0 {
        return Err(StatsError::Shape { message: "multiway needs ≥1 dimension" });
    }
    let _lease = crate::cluster::admit_multiway(d, nrows, ctx)?;
    let mut meat = vec![0.0; ncols * ncols];
    let mut abs_diag = vec![0.0; ncols];
    let mut combined = vec![0u32; nrows];
    for (mask, sign) in multiway_subset_masks(d) {
        let g = intern_cluster_tuples(dimensions, mask, &mut combined)?;
        let part = cluster_meat(x_colmajor, nrows, ncols, residuals, &combined)?;
        let scale = cluster_finite_sample(nrows, ncols, g)?;
        for k in 0..meat.len() {
            meat[k] += sign * scale * part[k];
        }
        for j in 0..ncols {
            abs_diag[j] += (sign * scale * part[j * ncols + j]).abs();
        }
    }
    // CGM meat can be indefinite with nonnegative diagonals; refuse rather than
    // project onto the PSD cone (downstream SE clamps would otherwise publish 0).
    ensure_multiway_meat_psd(&meat, ncols, &abs_diag)?;
    Ok(meat)
}

/// Refuse a multiway meat with any eigenvalue materially below zero.
///
/// Tolerance is `64 ε` times the scale of the diagonal (max absolute IE
/// contribution to any diagonal entry), matching scalar inclusion–exclusion.
/// Matrices that are PSD within that tolerance are left unchanged.
fn ensure_multiway_meat_psd(
    meat: &[f64],
    ncols: usize,
    abs_diag: &[f64],
) -> Result<(), StatsError> {
    if ncols == 0 {
        return Ok(());
    }
    let mat = faer::Mat::<f64>::from_fn(ncols, ncols, |r, c| meat[r * ncols + c]);
    let (values, _) = crate::faer_backend::symmetric_eigen_in_scope(
        mat.as_ref(),
        crate::faer_backend::serial_scope(),
    )
    .map_err(|_| StatsError::Backend("multiway meat eigendecomposition failed".into()))?;
    let eigs: Vec<f64> = (0..ncols).map(|k| values.as_ref().column_vector()[k]).collect();
    let scale = abs_diag.iter().copied().fold(0.0_f64, f64::max);
    let tol = 64.0 * f64::EPSILON * scale;
    for &lam in &eigs {
        if lam < -tol {
            return Err(StatsError::NonPositiveVariance {
                message: "multiway inclusion-exclusion meat is not positive semidefinite",
            });
        }
    }
    Ok(())
}

/// Eigendecomposition of a symmetric row-major `d x d` matrix (lower triangle read).
///
/// Returns the eigenvalues in nondecreasing order and the eigenvectors as the columns of a
/// row-major matrix (`vectors[row * d + k]` is component `row` of eigenvector `k`).
///
/// # Errors
///
/// A shape mismatch, a non-finite entry, or a backend failure to converge.
pub fn symmetric_eigen(matrix: &[f64], d: usize) -> Result<(Vec<f64>, Vec<f64>), StatsError> {
    if matrix.len() != d * d || matrix.iter().any(|v| !v.is_finite()) {
        return Err(StatsError::Shape {
            message: "symmetric eigendecomposition needs a finite d x d matrix",
        });
    }
    let mat = faer::Mat::<f64>::from_fn(d, d, |r, c| matrix[r * d + c]);
    let (eig_values, eig_vectors) = crate::faer_backend::symmetric_eigen_in_scope(
        mat.as_ref(),
        crate::faer_backend::serial_scope(),
    )?;
    let values = (0..d).map(|k| eig_values.as_ref().column_vector()[k]).collect();
    let mut vectors = vec![0.0; d * d];
    for r in 0..d {
        for k in 0..d {
            vectors[r * d + k] = eig_vectors[(r, k)];
        }
    }
    Ok((values, vectors))
}

fn newey_west_meat(
    x_colmajor: &[f64],
    nrows: usize,
    ncols: usize,
    residuals: &[f64],
    lag: usize,
) -> Result<Vec<f64>, StatsError> {
    let rows: Vec<usize> = (0..nrows).collect();
    newey_west_meat_on_rows(x_colmajor, nrows, ncols, residuals, &rows, lag)
}

/// Newey–West meat restricted to an ordered row subset (panel unit time path).
#[allow(
    clippy::unnecessary_wraps,
    reason = "returns Result to match the fallible sibling paths it is dispatched alongside"
)]
fn newey_west_meat_on_rows(
    x_colmajor: &[f64],
    nrows: usize,
    ncols: usize,
    residuals: &[f64],
    rows: &[usize],
    lag: usize,
) -> Result<Vec<f64>, StatsError> {
    let t_len = rows.len();
    let mut scores = vec![0.0; t_len * ncols];
    for (t, &i) in rows.iter().enumerate() {
        let e = residuals[i];
        for c in 0..ncols {
            scores[t * ncols + c] = e * x_colmajor[c * nrows + i];
        }
    }
    let mut meat = vec![0.0; ncols * ncols];
    for t in 0..t_len {
        for a in 0..ncols {
            for b in 0..ncols {
                meat[a * ncols + b] += scores[t * ncols + a] * scores[t * ncols + b];
            }
        }
    }
    let l_max = effective_nw_lag(lag, t_len.saturating_sub(1));
    for ell in 1..=l_max {
        let w = bartlett_weight(ell, l_max);
        let mut gamma = vec![0.0; ncols * ncols];
        for t in ell..t_len {
            for a in 0..ncols {
                for b in 0..ncols {
                    gamma[a * ncols + b] += scores[t * ncols + a] * scores[(t - ell) * ncols + b];
                }
            }
        }
        for a in 0..ncols {
            for b in 0..ncols {
                let g_ab = gamma[a * ncols + b];
                let g_ba = gamma[b * ncols + a];
                meat[a * ncols + b] += w * (g_ab + g_ba);
            }
        }
    }
    Ok(meat)
}

fn accumulate_xx(
    meat: &mut [f64],
    x_colmajor: &[f64],
    nrows: usize,
    ncols: usize,
    row: usize,
    weight: f64,
) {
    for a in 0..ncols {
        let xa = x_colmajor[a * nrows + row];
        for b in 0..ncols {
            meat[a * ncols + b] += weight * xa * x_colmajor[b * nrows + row];
        }
    }
}

fn identity(n: usize) -> Vec<f64> {
    let mut m = vec![0.0; n * n];
    for i in 0..n {
        m[i * n + i] = 1.0;
    }
    m
}

/// `T M Tᵀ` for row-major `p×p` matrices: the covariance of the coefficients from a meat `M`
/// formed in the orthogonalised coordinates (`T Tᵀ` is the bread).
fn congruence(t: &[f64], meat: &[f64], ncols: usize) -> Vec<f64> {
    let mut tmp = vec![0.0; ncols * ncols];
    for i in 0..ncols {
        for j in 0..ncols {
            let mut s = 0.0;
            for k in 0..ncols {
                s += t[i * ncols + k] * meat[k * ncols + j];
            }
            tmp[i * ncols + j] = s;
        }
    }
    let mut out = vec![0.0; ncols * ncols];
    for i in 0..ncols {
        for j in 0..ncols {
            let mut s = 0.0;
            for k in 0..ncols {
                s += tmp[i * ncols + k] * t[j * ncols + k];
            }
            out[i * ncols + j] = s;
        }
    }
    out
}

/// The design in coordinates where its information matrix is the identity.
struct SandwichBasis {
    /// `Z = X T`, `nrows × ncols` column-major: `x_iᵀ (XᵀWX)⁻¹ x_i = |z_i|²` and the score
    /// `u_i x_i` of row `i` is `u_i z_i` in these coordinates.
    z: Vec<f64>,
    /// `T = D⁻¹ R⁻¹` (row-major `ncols × ncols`) from the QR factorisation
    /// `√W X D⁻¹ = Q R` of the column-equilibrated design, so that `(XᵀWX)⁻¹ = T Tᵀ`.
    t: Vec<f64>,
    /// Leverage `h_i = w_i x_iᵀ (XᵀWX)⁻¹ x_i` (`w_i = 1` unweighted).
    hat: Vec<f64>,
}

/// A column of the equilibrated design whose component orthogonal to the earlier columns is
/// below this multiple of its length carries no information; the bread is then singular.
fn basis_rank_tolerance(nrows: usize) -> f64 {
    64.0 * f64::EPSILON * (nrows.max(1) as f64).sqrt()
}

/// Householder QR of the column-equilibrated, weight-scaled design.
///
/// Refuses a design with fewer rows than columns or a numerically dependent column.
#[allow(
    clippy::too_many_lines,
    reason = "the QR basis and rank checks form one numerical procedure"
)]
fn sandwich_basis(
    x_colmajor: &[f64],
    nrows: usize,
    ncols: usize,
    weights: Option<&[f64]>,
) -> Result<SandwichBasis, StatsError> {
    let singular = || StatsError::Backend("singular sandwich bread".into());
    if nrows < ncols {
        return Err(singular());
    }
    let root = |r: usize| weights.map_or(1.0, |w| w[r].sqrt());
    // Column scales of the weighted design, then the equilibrated copy to factor.
    let mut scale = vec![1.0; ncols];
    let mut a = vec![0.0; nrows * ncols];
    for c in 0..ncols {
        let column = &x_colmajor[c * nrows..(c + 1) * nrows];
        let norm = column.iter().enumerate().fold(0.0_f64, |m, (r, v)| m.hypot(v * root(r)));
        if norm > 0.0 && norm.is_finite() {
            scale[c] = norm;
        }
        for r in 0..nrows {
            a[c * nrows + r] = column[r] * root(r) / scale[c];
        }
    }
    let mut tau = vec![0.0; ncols];
    for k in 0..ncols {
        let (head, tail) = a.split_at_mut((k + 1) * nrows);
        let col = &mut head[k * nrows..];
        let norm = col[k..].iter().fold(0.0_f64, |m, v| m.hypot(*v));
        if norm == 0.0 {
            return Err(singular());
        }
        let alpha = if col[k] >= 0.0 { -norm } else { norm };
        let v0 = col[k] - alpha;
        for v in &mut col[k + 1..] {
            *v /= v0;
        }
        tau[k] = -v0 / alpha;
        col[k] = alpha;
        for later in tail.chunks_exact_mut(nrows) {
            let mut dot = later[k];
            for i in k + 1..nrows {
                dot += col[i] * later[i];
            }
            let f = tau[k] * dot;
            later[k] -= f;
            for i in k + 1..nrows {
                later[i] -= f * col[i];
            }
        }
    }
    let tol = basis_rank_tolerance(nrows);
    if (0..ncols)
        .any(|k| a[k * nrows + k].abs().partial_cmp(&tol) != Some(std::cmp::Ordering::Greater))
    {
        return Err(singular());
    }
    // R⁻¹ by back substitution (upper triangular, row-major), then T = D⁻¹ R⁻¹.
    let r = |i: usize, j: usize| a[j * nrows + i];
    let mut t = vec![0.0; ncols * ncols];
    for j in 0..ncols {
        for i in (0..=j).rev() {
            let mut s = if i == j { 1.0 } else { 0.0 };
            for k in i + 1..=j {
                s -= r(i, k) * t[k * ncols + j];
            }
            t[i * ncols + j] = s / r(i, i);
        }
    }
    for (i, row) in t.chunks_exact_mut(ncols).enumerate() {
        for v in row {
            *v /= scale[i];
        }
    }
    // Explicit thin Q: apply the reflectors to the first `ncols` unit vectors.
    let mut q = vec![0.0; nrows * ncols];
    for j in 0..ncols {
        let qj = &mut q[j * nrows..(j + 1) * nrows];
        qj[j] = 1.0;
        for k in (0..ncols).rev() {
            let col = &a[k * nrows..(k + 1) * nrows];
            let mut dot = qj[k];
            for i in k + 1..nrows {
                dot += col[i] * qj[i];
            }
            let f = tau[k] * dot;
            qj[k] -= f;
            for i in k + 1..nrows {
                qj[i] -= f * col[i];
            }
        }
    }
    // Rows of Z: q_i / sqrt(w_i), or a triangular solve where the weight vanishes.
    let mut z = q;
    let mut hat = vec![0.0; nrows];
    for row in 0..nrows {
        let w = weights.map_or(1.0, |w| w[row]);
        if w > 0.0 {
            let rw = w.sqrt();
            hat[row] = (0..ncols).map(|c| z[c * nrows + row].powi(2)).sum::<f64>();
            for c in 0..ncols {
                z[c * nrows + row] /= rw;
            }
        } else {
            // Zero weight: the row has leverage 0 and `zᵀ = xᵀ T` by direct product.
            for c in 0..ncols {
                z[c * nrows + row] =
                    (0..ncols).map(|k| x_colmajor[k * nrows + row] * t[k * ncols + c]).sum();
            }
        }
    }
    Ok(SandwichBasis { z, t, hat })
}

fn distinct_count(groups: &[u32]) -> usize {
    let mut v = groups.to_vec();
    v.sort_unstable();
    v.dedup();
    v.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn covariance_rejects_nonfinite_inputs_and_negative_information() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                coefficient_covariance(&[1.0, bad], 2, 1, &[1.0, -1.0], SandwichKind::Hc0).is_err()
            );
            assert!(
                coefficient_covariance(&[1.0, 1.0], 2, 1, &[1.0, bad], SandwichKind::Hc0).is_err()
            );
        }
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(
                score_coefficient_covariance(
                    &[1.0, 1.0],
                    2,
                    1,
                    &[1.0, -1.0],
                    &[bad, 2.0],
                    SandwichKind::Hc0
                )
                .is_err()
            );
        }
    }

    #[test]
    fn bell_mccaffrey_refuses_a_saturated_row_and_a_bad_coefficient() {
        // One treated row alone identifies the treatment coefficient: leverage 1.
        let x = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
        assert!(hc2_coefficient_bell_mccaffrey(&x, 4, 2, &[0.0, 0.5, -0.5, 0.0], 1).is_err());
        assert!(hc2_coefficient_bell_mccaffrey(&x, 4, 2, &[0.0, 0.5, -0.5, 0.0], 2).is_err());
    }

    #[test]
    #[allow(clippy::type_complexity)]
    fn sandwich_refusals_carry_their_error_variants() {
        type Check = fn(&StatsError) -> bool;
        // Row 0 is the only one with d = 1, so it carries its own dummy: h00 = 1 and its
        // residual is 0. HC2/HC3 are 0/0 there; HC0/HC1 remain defined.
        let x_sat = vec![1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
        let e_sat = [0.0, 0.3, -0.1, -0.2];
        // n = p = 2 gives a residual df of 0.
        let x_df = vec![1.0, 1.0, 0.0, 1.0];
        let e_df = vec![1.0, -1.0];
        // One cluster.
        let x_one = vec![1.0, 1.0, 1.0, 0.0, 1.0, 2.0];
        let e_one = vec![0.5, -0.2, 0.1];
        let groups_one = [0u32, 0, 0];
        // One-cluster panel.
        let x_panel = vec![1.0; 6];
        let e_panel = vec![1.0, -1.0, 0.5, -0.5, 0.25, -0.25];
        let groups_panel = [0u32; 6];
        let time_panel = [0i64, 1, 2, 3, 4, 5];
        // Multiway with a singleton dimension.
        let x_multi = vec![1.0; 4];
        let e_multi = vec![1.0, -1.0, 0.5, -0.5];
        let dim_a = [0u32, 0, 1, 1];
        let dim_b = [0u32, 0, 0, 0];
        let dims: [&[u32]; 2] = [&dim_a, &dim_b];

        let leverage: Check =
            |e| matches!(e, StatsError::Backend(m) if m.contains("leverage 1 (rows 0"));
        let shape: Check = |e| matches!(e, StatsError::Shape { .. });
        let few_clusters: Check = |e| matches!(e, StatsError::FewClusters { .. });
        let mut cases: Vec<(String, Result<Vec<f64>, StatsError>, Option<Check>)> = Vec::new();
        for kind in [SandwichKind::Hc2, SandwichKind::Hc3] {
            cases.push((
                format!("{kind:?} at saturated leverage"),
                coefficient_covariance(&x_sat, 4, 2, &e_sat, kind),
                Some(leverage),
            ));
        }
        cases.push((
            "Hc0 at saturated leverage stays defined".into(),
            coefficient_covariance(&x_sat, 4, 2, &e_sat, SandwichKind::Hc0),
            None,
        ));
        cases.push((
            "score path without dispersion".into(),
            score_coefficient_covariance(
                &[1.0; 4],
                4,
                1,
                &[0.1, -0.2, 0.3, -0.1],
                &[1.0; 4],
                SandwichKind::Homoskedastic,
            ),
            Some(shape),
        ));
        for kind in [SandwichKind::Homoskedastic, SandwichKind::Hc1] {
            cases.push((
                format!("{kind:?} with zero residual df"),
                coefficient_covariance(&x_df, 2, 2, &e_df, kind),
                Some(shape),
            ));
        }
        cases.push((
            "Hc0 with zero residual df stays defined".into(),
            coefficient_covariance(&x_df, 2, 2, &e_df, SandwichKind::Hc0),
            None,
        ));
        cases.push((
            "one cluster".into(),
            coefficient_covariance(
                &x_one,
                3,
                2,
                &e_one,
                SandwichKind::Cluster { groups: &groups_one },
            ),
            Some(few_clusters),
        ));
        cases.push((
            "one panel cluster".into(),
            coefficient_covariance(
                &x_panel,
                6,
                1,
                &e_panel,
                SandwichKind::PanelClusterHac { groups: &groups_panel, time: &time_panel, lag: 1 },
            ),
            Some(few_clusters),
        ));
        cases.push((
            "multiway singleton dimension".into(),
            coefficient_covariance(
                &x_multi,
                4,
                1,
                &e_multi,
                SandwichKind::Multiway { dimensions: &dims },
            ),
            Some(few_clusters),
        ));
        for (case, result, check) in cases {
            match (result, check) {
                (Ok(_), None) => {}
                (Err(err), Some(check)) => assert!(check(&err), "{case}: {err:?}"),
                (Ok(_), Some(_)) => panic!("{case}: expected a refusal"),
                (Err(err), None) => panic!("{case}: expected a result, got {err:?}"),
            }
        }
    }

    /// Two units with residuals [1, 2] and [3, 4] at times 0, 1 and an intercept only. Lag-1
    /// products within units are 2 and 12 (weight 1/2), so the panel meat is 30 + 14 = 44 and,
    /// with factor G/(G-1) = 2, Var = 88/16. Stacked Newey-West on [1, 2, 3, 4] also bridges
    /// the seam (2 * 3 = 6): meat 30 + 20 = 50, Var = 50/16.
    #[test]
    fn panel_cluster_hac_does_not_bridge_the_unit_seam_unlike_stacked_newey_west() {
        let x = vec![1.0; 4];
        let e = [1.0, 2.0, 3.0, 4.0];
        let groups = [0u32, 0, 1, 1];
        let time = [0i64, 1, 0, 1];
        let panel = coefficient_covariance(
            &x,
            4,
            1,
            &e,
            SandwichKind::PanelClusterHac { groups: &groups, time: &time, lag: 1 },
        )
        .unwrap();
        let stacked =
            coefficient_covariance(&x, 4, 1, &e, SandwichKind::NeweyWest { lag: 1 }).unwrap();
        assert!((panel[0] - 88.0 / 16.0).abs() < 1e-13, "panel {}", panel[0]);
        assert!((stacked[0] - 50.0 / 16.0).abs() < 1e-13, "stacked {}", stacked[0]);
    }

    #[test]
    fn two_way_intercept_only_matches_inclusion_exclusion() {
        // e = 1..4, A = {01|23}, B = {02|13}. Each subset uses its own G and the factor
        // G/(G−1) (p = 1): V_A = 2·(3²+7²) = 116, V_B = 2·(4²+6²) = 104,
        // V_AB (G = 4, singleton cells) = 4/3 · 30 = 40 ⇒ meat = 180, Var = 180/16.
        let x = vec![1.0; 4];
        let e = [1.0, 2.0, 3.0, 4.0];
        let dim_a = [0u32, 0, 1, 1];
        let dim_b = [0u32, 1, 0, 1];
        let dims: [&[u32]; 2] = [&dim_a, &dim_b];
        let cov =
            coefficient_covariance(&x, 4, 1, &e, SandwichKind::Multiway { dimensions: &dims })
                .unwrap();
        assert!((cov[0] - 11.25).abs() < 1e-13, "{}", cov[0]);
    }

    #[test]
    fn cluster_se_exceeds_homoskedastic_under_correlation() {
        let n = 80usize;
        let mut x = vec![0.0; n * 2];
        let mut e = vec![0.0; n];
        let mut groups = vec![0u32; n];
        for i in 0..n {
            let g = (i / 8) as u32;
            groups[i] = g;
            let t = (i % 8) as f64 / 7.0;
            x[i] = 1.0;
            x[n + i] = t;
            // Strong within-cluster residual shock + small idiosyncratic noise.
            e[i] = f64::from(g) * 1.5 + if i % 2 == 0 { 0.05 } else { -0.05 };
        }
        let homo = coefficient_covariance(&x, n, 2, &e, SandwichKind::Homoskedastic).unwrap();
        let cl = coefficient_covariance(&x, n, 2, &e, SandwichKind::Cluster { groups: &groups })
            .unwrap();
        let se_homo = homo[0].sqrt();
        let se_cl = cl[0].sqrt();
        assert!(se_cl > se_homo, "cluster intercept SE {se_cl} should exceed homo {se_homo}");
    }

    #[test]
    fn panel_hac_intercept_only_matches_closed_form() {
        // Units e = [1,2,3] and [1,−1,2] at t = 0,1,2; Σe² = 20. Lag 1 (weight ½):
        // products 2+6 and −1−2 sum to 5 ⇒ meat 20 + 2·½·5 = 25; G = 2 ⇒ factor 2;
        // Var = 50/36. Lag 0 is the full cluster meat (6² + 2²)·2 = 80 ⇒ 80/36, which is
        // *larger* than lag 1: lag 0 keeps all cross products at weight 1.
        let x = vec![1.0; 6];
        let e = [1.0, 2.0, 3.0, 1.0, -1.0, 2.0];
        let groups = [0u32, 0, 0, 1, 1, 1];
        let time = [0i64, 1, 2, 0, 1, 2];
        let at = |lag| {
            coefficient_covariance(
                &x,
                6,
                1,
                &e,
                SandwichKind::PanelClusterHac { groups: &groups, time: &time, lag },
            )
            .unwrap()[0]
        };
        assert!((at(1) - 50.0 / 36.0).abs() < 1e-14, "{}", at(1));
        assert!((at(0) - 80.0 / 36.0).abs() < 1e-14, "{}", at(0));
    }

    #[test]
    fn panel_hac_lag_zero_rejects_duplicate_unit_time() {
        let x = vec![1.0; 4];
        let e = [1.0, 2.0, 3.0, 4.0];
        let groups = [0u32, 0, 1, 1];
        let time = [0i64, 0, 0, 1]; // (unit 0, time 0) twice
        for lag in [0usize, 1] {
            let err = coefficient_covariance(
                &x,
                4,
                1,
                &e,
                SandwichKind::PanelClusterHac { groups: &groups, time: &time, lag },
            )
            .unwrap_err();
            assert!(err.to_string().contains("unique (cluster, time)"), "lag={lag} err={err}");
        }
    }

    #[test]
    fn panel_hac_time_labels_at_i64_min_do_not_overflow() {
        // `time − ℓ` would overflow at i64::MIN. Units e = [1,2] and [3,4] at (MIN, MIN+1):
        // lag-1 products 2 and 12, weight ½ ⇒ meat 30 + 14 = 44; G = 2 ⇒ 88; Var = 88/16.
        let x = vec![1.0; 4];
        let e = [1.0, 2.0, 3.0, 4.0];
        let groups = [0u32, 0, 1, 1];
        let time = [i64::MIN, i64::MIN + 1, i64::MIN, i64::MIN + 1];
        let cov = coefficient_covariance(
            &x,
            4,
            1,
            &e,
            SandwichKind::PanelClusterHac { groups: &groups, time: &time, lag: 1 },
        )
        .unwrap();
        assert!((cov[0] - 5.5).abs() < 1e-13, "{}", cov[0]);
    }

    #[test]
    fn panel_effective_lag_reports_the_cap() {
        let groups = [0u32, 0, 1, 1];
        let time = [0i64, 3, 0, 1];
        assert_eq!(crate::panel_effective_lag(&groups, &time, 10), 3);
        assert_eq!(crate::panel_effective_lag(&groups, &time, 2), 2);
    }

    #[test]
    fn score_sandwich_unit_weights_matches_residual() {
        let x = vec![1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 2.0, 3.0];
        let e = vec![1.0, -0.5, 0.25, -0.75];
        let w = vec![1.0, 1.0, 1.0, 1.0];
        let a = coefficient_covariance(&x, 4, 2, &e, SandwichKind::Hc0).unwrap();
        let b = score_coefficient_covariance(&x, 4, 2, &e, &w, SandwichKind::Hc0).unwrap();
        for (u, v) in a.iter().zip(b.iter()) {
            assert!((u - v).abs() < 1e-12, "a={a:?} b={b:?}");
        }
    }

    #[test]
    fn multiway_refuses_indefinite_two_way_meat() {
        // Two-way IE meat with nonnegative diagonals but a negative eigenvalue
        // (indefinite). Diagonals alone would pass; full PSD check must refuse.
        let n = 8usize;
        let x = vec![
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, // intercept
            0.0625, 0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125, 0.9375,
        ];
        let e = [-1.5, -1.25, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25];
        let dim_a = [0u32, 0, 0, 0, 1, 1, 1, 1];
        let dim_b = [0u32, 1, 0, 1, 0, 1, 0, 1];
        let dims: [&[u32]; 2] = [&dim_a, &dim_b];
        let err =
            coefficient_covariance(&x, n, 2, &e, SandwichKind::Multiway { dimensions: &dims })
                .unwrap_err();
        assert!(
            matches!(
                err,
                StatsError::NonPositiveVariance {
                    message: "multiway inclusion-exclusion meat is not positive semidefinite"
                }
            ),
            "err={err}"
        );
    }

    #[test]
    fn multiway_one_way_cluster_remains_psd() {
        let n = 8usize;
        let x = vec![
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, // intercept
            0.0625, 0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125, 0.9375,
        ];
        let e = [-1.5, -1.25, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25];
        let dim_a = [0u32, 0, 0, 0, 1, 1, 1, 1];
        let dims: [&[u32]; 1] = [&dim_a];
        let cov =
            coefficient_covariance(&x, n, 2, &e, SandwichKind::Multiway { dimensions: &dims })
                .unwrap();
        assert!(cov.iter().all(|v| v.is_finite()));
        assert!(cov[0] > 0.0 && cov[3] > 0.0);
    }

    #[test]
    fn panel_hac_lag_zero_matches_cluster() {
        let n = 8usize;
        let x = vec![1.0; n];
        let e = vec![1.0, 0.5, 0.25, -1.0, -0.5, -0.25, 0.75, 0.4];
        let groups = [0u32, 0, 0, 0, 1, 1, 1, 1];
        let time = [0i64, 1, 2, 3, 0, 1, 2, 3];
        let panel = coefficient_covariance(
            &x,
            n,
            1,
            &e,
            SandwichKind::PanelClusterHac { groups: &groups, time: &time, lag: 0 },
        )
        .unwrap();
        let cluster =
            coefficient_covariance(&x, n, 1, &e, SandwichKind::Cluster { groups: &groups })
                .unwrap();
        assert!((panel[0] - cluster[0]).abs() < 1e-12);
    }
}
