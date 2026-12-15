//! Weighted least squares and two-stage least squares.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::error::StatsError;
use crate::linalg::{DenseLinearAlgebra, LeastSquaresFit, LeastSquaresWorkspace};
use crate::special::student_t_ppf;

/// Fit weighted least squares by row-scaling with `sqrt(weight)`.
///
/// `weights` length = `nrows`. Weights must be finite and non-negative.
/// Zero is allowed and drops that row (scale factor 0); negatives and non-finite
/// values are rejected as upstream errors rather than coerced.
///
/// # Errors
///
/// Shape mismatch, invalid weights, or backend failure.
pub fn fit_wls(
    x_colmajor: &[f64],
    nrows: usize,
    ncols: usize,
    y: &[f64],
    weights: &[f64],
    backend: &impl DenseLinearAlgebra,
    workspace: &mut LeastSquaresWorkspace,
) -> Result<LeastSquaresFit, StatsError> {
    if y.len() != nrows || weights.len() != nrows {
        return Err(StatsError::Shape { message: "y/weights length != nrows" });
    }
    if x_colmajor.len() < nrows.saturating_mul(ncols) {
        return Err(StatsError::Shape { message: "X buffer too short" });
    }
    let mut root = vec![0.0; nrows];
    let mut y_w = vec![0.0; nrows];
    for r in 0..nrows {
        let wr = weights[r];
        if !(wr.is_finite() && wr >= 0.0) {
            return Err(StatsError::Shape {
                message: "WLS weights must be finite and non-negative",
            });
        }
        root[r] = wr.sqrt();
        y_w[r] = y[r] * root[r];
    }
    backend.row_scaled_least_squares(x_colmajor, nrows, ncols, &root, &y_w, workspace)
}

/// Weak-instrument diagnostic: joint significance of the excluded instruments in the
/// first-stage regression of the endogenous variable on `[instruments | exogenous]`.
///
/// [`fit_2sls`] never hard-fails on a weak instrument (only on an exactly
/// degenerate first stage). Supported IV uncertainty is the Anderson–Rubin set in
/// [`Self::anderson_rubin`], not a Wald / pretest SE.
#[derive(Clone, Debug, PartialEq)]
pub struct FirstStageDiagnostics {
    /// F-statistic for the joint null that all excluded-instrument coefficients are zero,
    /// controlling for the included exogenous regressors.
    pub f_statistic: f64,
    /// Numerator degrees of freedom (number of excluded instruments).
    pub df1: usize,
    /// Denominator degrees of freedom (first-stage residual df, `n − (df1 + x_ncols)`).
    pub df2: usize,
    /// Partial R² attributable to the excluded instruments:
    /// `(RSS_restricted − RSS_full) / RSS_restricted`.
    pub partial_r2: f64,
    /// Homoskedastic Anderson–Rubin confidence set for the structural treatment
    /// coefficient at [`Self::anderson_rubin`]'s third component (nominal level).
    ///
    /// `(lower, upper, level)`. Endpoints may be infinite when the non-rejection set
    /// is an unbounded ray or the whole line. `None` when the set is empty, a union of
    /// disjoint components, or when AR was withheld (see [`Self::uncertainty_withheld`]).
    pub anderson_rubin: Option<(f64, f64, f64)>,
    /// Why a supported IV uncertainty product was withheld (AR union / empty set /
    /// non-homoskedastic SE kind / numerical failure).
    pub uncertainty_withheld: Option<&'static str>,
}

/// Result of two-stage least squares.
#[derive(Clone, Debug)]
pub struct TwoSlsFit {
    /// First-stage coefficients (full instrument set `[Z | X]` → endogenous).
    pub first_stage: LeastSquaresFit,
    /// Second-stage coefficients (fitted endogenous + covariates → outcome).
    pub second_stage: LeastSquaresFit,
    /// Fitted endogenous values used in stage 2.
    pub fitted_endogenous: Vec<f64>,
    /// Structural residual sum of squares `‖y − Tβ̂ − Xγ̂‖²` using the *actual*
    /// endogenous values (not the fitted ones). This is the σ̂² numerator for the
    /// conventional 2SLS analytic standard error.
    pub structural_rss: f64,
    /// Structural residuals `e_i = y_i − T_i β̂ − X_i γ̂` (same as RSS terms).
    pub structural_residuals: Vec<f64>,
    /// Weak-instrument diagnostic for the excluded instrument set (see
    /// [`FirstStageDiagnostics`]).
    pub first_stage_diagnostics: FirstStageDiagnostics,
}

/// Two-stage least squares.
///
/// Stage 1: `endogenous ~ [instruments | exogenous]` — the full instrument set. Included
/// exogenous regressors instrument themselves, so `exogenous` (column-major, may be
/// empty / intercept-only) is appended to the excluded instruments in the first-stage
/// design. Pass the intercept in exactly one of the two blocks.
/// Stage 2: `y ~ [fitted_endogenous | exogenous]`.
///
/// Convention: stage-2 design is `[fitted_T | X]` with `1 + x_ncols` columns; the treatment
/// coefficient is `second_stage.coefficients[0]`.
///
/// # Errors
///
/// Shape mismatch or backend failure.
pub fn fit_2sls(
    blocks: &IvBlocks<'_>,
    endogenous: &[f64],
    y: &[f64],
    backend: &impl DenseLinearAlgebra,
    workspace: &mut LeastSquaresWorkspace,
) -> Result<TwoSlsFit, StatsError> {
    let IvBlocks { nrows: z_nrows, instruments_colmajor, z_ncols, exogenous_colmajor, x_ncols } =
        *blocks;
    if endogenous.len() != z_nrows || y.len() != z_nrows {
        return Err(StatsError::Shape { message: "endogenous/y length != nrows" });
    }
    if exogenous_colmajor.len() < z_nrows.saturating_mul(x_ncols) {
        return Err(StatsError::Shape { message: "exogenous buffer too short" });
    }
    if instruments_colmajor.len() < z_nrows.saturating_mul(z_ncols) {
        return Err(StatsError::Shape { message: "instrument buffer too short" });
    }
    // Full instrument set: excluded instruments plus included exogenous regressors.
    let stage1_ncols = z_ncols + x_ncols;
    let mut x1 = vec![0.0; z_nrows * stage1_ncols];
    x1[..z_nrows * z_ncols].copy_from_slice(&instruments_colmajor[..z_nrows * z_ncols]);
    x1[z_nrows * z_ncols..].copy_from_slice(&exogenous_colmajor[..z_nrows * x_ncols]);
    let first_stage = backend.least_squares(&x1, z_nrows, stage1_ncols, endogenous, workspace)?;
    let first_stage_diagnostics =
        first_stage_f_test(blocks, endogenous, first_stage.rss, backend, workspace)?;
    let mut fitted = vec![0.0; z_nrows];
    for r in 0..z_nrows {
        let mut pred = 0.0;
        for c in 0..stage1_ncols {
            pred += x1[c * z_nrows + r] * first_stage.coefficients[c];
        }
        fitted[r] = pred;
    }
    let stage2_ncols = 1 + x_ncols;
    let mut x2 = vec![0.0; z_nrows * stage2_ncols];
    for r in 0..z_nrows {
        x2[r] = fitted[r];
        for c in 0..x_ncols {
            x2[(1 + c) * z_nrows + r] = exogenous_colmajor[c * z_nrows + r];
        }
    }
    let second_stage = backend.least_squares(&x2, z_nrows, stage2_ncols, y, workspace)?;
    // Structural residuals evaluate the second-stage coefficients at the ACTUAL
    // endogenous values; `second_stage.rss` uses fitted T and is not σ̂².
    let mut structural_residuals = vec![0.0; z_nrows];
    let mut structural_rss = 0.0;
    for r in 0..z_nrows {
        let mut pred = second_stage.coefficients[0] * endogenous[r];
        for c in 0..x_ncols {
            pred += exogenous_colmajor[c * z_nrows + r] * second_stage.coefficients[1 + c];
        }
        let e = y[r] - pred;
        structural_residuals[r] = e;
        structural_rss += e * e;
    }
    Ok(TwoSlsFit {
        first_stage,
        second_stage,
        fitted_endogenous: fitted,
        structural_rss,
        structural_residuals,
        first_stage_diagnostics,
    })
}

/// The column-major instrument and included-exogenous blocks of one
/// instrumental-variable problem over `nrows` rows.
#[derive(Clone, Copy, Debug)]
pub struct IvBlocks<'a> {
    /// Rows shared by every block.
    pub nrows: usize,
    /// Excluded instruments, `nrows × z_ncols`.
    pub instruments_colmajor: &'a [f64],
    /// Excluded instrument columns.
    pub z_ncols: usize,
    /// Included exogenous regressors (may carry the intercept), `nrows × x_ncols`.
    pub exogenous_colmajor: &'a [f64],
    /// Included exogenous columns.
    pub x_ncols: usize,
}

/// Joint structural-feature IV fit. Every endogenous feature is projected on
/// the complete instrument space; interactions must be actual feature columns,
/// never products of separately projected treatment columns.
#[derive(Clone, Debug)]
pub struct JointTwoSlsFit {
    /// One first-stage fit per actual endogenous structural feature.
    pub first_stages: Vec<LeastSquaresFit>,
    /// Joint coefficient fit, endogenous features first, included exogenous last.
    pub second_stage: LeastSquaresFit,
    /// Column-major projected endogenous structural features.
    pub fitted_endogenous: Vec<f64>,
    /// Residuals at actual structural features, rather than first-stage predictions.
    pub structural_residuals: Vec<f64>,
    /// Sum of squared structural residuals.
    pub structural_rss: f64,
    /// Per-feature excluded-instrument first-stage diagnostics. These marginal
    /// diagnostics do not replace the joint projected-design rank requirement.
    pub first_stage_diagnostics: Vec<FirstStageDiagnostics>,
}

/// Estimate a joint linear structural response from explicit instrument moments.
/// Requires full rank of both the complete instrument design and the projected
/// joint structural design. The identified target is the coefficient vector of
/// the declared structural moment model. This routine makes no generic LATE or
/// population-ATE claim under heterogeneous effects.
///
/// # Errors
/// Invalid/nonfinite shapes, insufficient instrument rank, insufficient joint
/// structural rank, or numerical backend failure.
pub fn fit_joint_2sls(
    blocks: &IvBlocks<'_>,
    endogenous_colmajor: &[f64],
    endogenous_columns: usize,
    y: &[f64],
    backend: &impl DenseLinearAlgebra,
    workspace: &mut LeastSquaresWorkspace,
) -> Result<JointTwoSlsFit, StatsError> {
    let n = blocks.nrows;
    let q = blocks
        .z_ncols
        .checked_add(blocks.x_ncols)
        .ok_or(StatsError::Shape { message: "joint IV dimension overflow" })?;
    let p = endogenous_columns
        .checked_add(blocks.x_ncols)
        .ok_or(StatsError::Shape { message: "joint IV dimension overflow" })?;
    if n == 0
        || endogenous_columns == 0
        || q < p
        || n <= q
        || endogenous_colmajor.len() != n.saturating_mul(endogenous_columns)
        || y.len() != n
        || blocks.instruments_colmajor.len() != n.saturating_mul(blocks.z_ncols)
        || blocks.exogenous_colmajor.len() != n.saturating_mul(blocks.x_ncols)
        || endogenous_colmajor
            .iter()
            .chain(y)
            .chain(blocks.instruments_colmajor)
            .chain(blocks.exogenous_colmajor)
            .any(|v| !v.is_finite())
    {
        return Err(StatsError::Shape {
            message: "invalid joint IV dimensions, finite data or instrument count",
        });
    }
    let mut instruments = Vec::with_capacity(n * q);
    instruments.extend_from_slice(blocks.instruments_colmajor);
    instruments.extend_from_slice(blocks.exogenous_colmajor);
    let mut projected = Vec::with_capacity(n * endogenous_columns);
    let mut first_stages = Vec::with_capacity(endogenous_columns);
    let mut diagnostics = Vec::with_capacity(endogenous_columns);
    let mut full = backend.shared_least_squares_fit(&instruments, n, q);
    let mut restricted = (blocks.x_ncols != 0)
        .then(|| backend.shared_least_squares_fit(blocks.exogenous_colmajor, n, blocks.x_ncols));
    for feature in endogenous_colmajor.chunks_exact(n) {
        let fit = full(feature, workspace)?;
        if fit.rank != q {
            return Err(StatsError::RankDeficient { rank: fit.rank, ncols: q });
        }
        let restricted_rss = match &mut restricted {
            Some(fit) => fit(feature, workspace)?.rss,
            None => feature.iter().map(|v| v * v).sum(),
        };
        diagnostics.push(first_stage_diagnostics(blocks, fit.rss, restricted_rss));
        for row in 0..n {
            projected.push((0..q).map(|c| instruments[c * n + row] * fit.coefficients[c]).sum());
        }
        first_stages.push(fit);
    }
    drop((full, restricted));
    let mut structural_projection = projected.clone();
    structural_projection.extend_from_slice(blocks.exogenous_colmajor);
    let second_stage = backend.least_squares(&structural_projection, n, p, y, workspace)?;
    if second_stage.rank != p {
        return Err(StatsError::RankDeficient { rank: second_stage.rank, ncols: p });
    }
    let mut actual = Vec::with_capacity(n * p);
    actual.extend_from_slice(endogenous_colmajor);
    actual.extend_from_slice(blocks.exogenous_colmajor);
    let structural_residuals = (0..n)
        .map(|row| {
            y[row] - (0..p).map(|c| actual[c * n + row] * second_stage.coefficients[c]).sum::<f64>()
        })
        .collect::<Vec<_>>();
    let structural_rss = structural_residuals.iter().map(|e| e * e).sum();
    Ok(JointTwoSlsFit {
        first_stages,
        second_stage,
        fitted_endogenous: projected,
        structural_residuals,
        structural_rss,
        first_stage_diagnostics: diagnostics,
    })
}

#[cfg(test)]
mod joint_iv_tests {
    use super::*;
    use crate::FaerBackend;
    struct FreshFaer;

    impl DenseLinearAlgebra for FreshFaer {
        fn least_squares(
            &self,
            x: &[f64],
            rows: usize,
            cols: usize,
            y: &[f64],
            workspace: &mut LeastSquaresWorkspace,
        ) -> Result<LeastSquaresFit, StatsError> {
            FaerBackend.least_squares(x, rows, cols, y, workspace)
        }
    }

    fn assert_same_joint_fit(reference: &JointTwoSlsFit, candidate: &JointTwoSlsFit) {
        let bits = |values: &[f64]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
        let source = reference.first_stages.iter().chain([&reference.second_stage]);
        let target = candidate.first_stages.iter().chain([&candidate.second_stage]);
        for (old, new) in source.zip(target) {
            assert_eq!(bits(&old.coefficients), bits(&new.coefficients));
            assert_eq!(bits(&old.residuals), bits(&new.residuals));
            assert_eq!(old.rss.to_bits(), new.rss.to_bits());
            assert_eq!(old.rank, new.rank);
            assert_eq!(old.diagnostics, new.diagnostics);
        }
        assert_eq!(bits(&reference.fitted_endogenous), bits(&candidate.fitted_endogenous));
        assert_eq!(bits(&reference.structural_residuals), bits(&candidate.structural_residuals));
        assert_eq!(reference.structural_rss.to_bits(), candidate.structural_rss.to_bits());
        for (old, new) in
            reference.first_stage_diagnostics.iter().zip(&candidate.first_stage_diagnostics)
        {
            assert_eq!(old.f_statistic.to_bits(), new.f_statistic.to_bits());
            assert_eq!(old.partial_r2.to_bits(), new.partial_r2.to_bits());
            assert_eq!((old.df1, old.df2), (new.df1, new.df2));
            assert_eq!(old.uncertainty_withheld, new.uncertainty_withheld);
            assert_eq!(old.anderson_rubin, new.anderson_rubin);
        }
    }

    #[test]
    #[ignore = "comparative release performance probe"]
    fn measure_shared_iv_factors() {
        use std::{hint::black_box, time::Instant};

        for (nrows, features, controls) in [(256, 2, 2), (4_096, 8, 8), (16_384, 12, 12)] {
            let mut rng = antecedent_core::CausalRng::from_seed(23);
            let mut draw = || antecedent_kernels::standard_normal(&mut rng);
            let instruments: Vec<_> = (0..nrows * features).map(|_| draw()).collect();
            let exogenous: Vec<_> = (0..nrows * controls).map(|_| draw()).collect();
            let endogenous: Vec<_> = (0..nrows * features)
                .map(|i| 0.8 * instruments[i] + 0.3 * exogenous[i % exogenous.len()] + draw())
                .collect();
            let outcomes: Vec<_> = (0..nrows).map(|i| 1.3 * endogenous[i] + draw()).collect();
            let blocks = IvBlocks {
                nrows,
                instruments_colmajor: &instruments,
                z_ncols: features,
                exogenous_colmajor: &exogenous,
                x_ncols: controls,
            };
            let run = |reuse| {
                let mut ws = LeastSquaresWorkspace::default();
                if reuse {
                    let joint = fit_joint_2sls(
                        &blocks,
                        &endogenous,
                        features,
                        &outcomes,
                        &FaerBackend,
                        &mut ws,
                    )
                    .unwrap();
                    let ar = anderson_rubin_confidence_set(
                        &blocks,
                        &outcomes,
                        &endogenous[..nrows],
                        0.95,
                        &FaerBackend,
                        &mut ws,
                    )
                    .unwrap();
                    (joint, ar)
                } else {
                    let joint = fit_joint_2sls(
                        &blocks,
                        &endogenous,
                        features,
                        &outcomes,
                        &FreshFaer,
                        &mut ws,
                    )
                    .unwrap();
                    let ar = anderson_rubin_confidence_set(
                        &blocks,
                        &outcomes,
                        &endogenous[..nrows],
                        0.95,
                        &FreshFaer,
                        &mut ws,
                    )
                    .unwrap();
                    (joint, ar)
                }
            };
            let (reference, (ref_interval, ref_reason)) = run(false);
            let (candidate, (new_interval, new_reason)) = run(true);
            assert_same_joint_fit(&reference, &candidate);
            assert_eq!(ref_reason, new_reason);
            let interval_bits = |interval: Option<(f64, f64, f64)>| {
                interval.map(|(lo, hi, level)| [lo.to_bits(), hi.to_bits(), level.to_bits()])
            };
            assert_eq!(interval_bits(ref_interval), interval_bits(new_interval));

            let mut samples = [Vec::new(), Vec::new()];
            for trial in 0..10 {
                for j in [trial % 2, 1 - trial % 2] {
                    let start = Instant::now();
                    black_box(run(j == 1));
                    samples[j].push(start.elapsed().as_nanos());
                }
            }
            println!(
                "SHARED_IV rows={nrows} features={features} controls={controls} samples_ns={samples:?}"
            );
        }
    }

    #[test]
    fn endogenous_joint_features_require_their_own_instrument_rank() {
        let mut features = vec![Vec::new(); 3];
        let mut instruments = vec![Vec::new(); 3];
        let mut y = Vec::new();
        for a in [-1.0, 1.0] {
            for b in [-1.0, 1.0] {
                for u in [-1.0, 1.0] {
                    let d1 = a + u;
                    let d2 = b + 0.5 * u;
                    for (column, v) in features.iter_mut().zip([d1, d2, d1 * d2]) {
                        column.push(v);
                    }
                    for (column, v) in instruments.iter_mut().zip([a, b, a * b]) {
                        column.push(v);
                    }
                    y.push(1.0 + 2.0 * d1 + 3.0 * d2 + 4.0 * d1 * d2 + u);
                }
            }
        }
        let features = features.concat();
        let z = instruments.concat();
        let exogenous = vec![1.0; 8];
        let blocks = IvBlocks {
            nrows: 8,
            instruments_colmajor: &z,
            z_ncols: 3,
            exogenous_colmajor: &exogenous,
            x_ncols: 1,
        };
        let mut workspace = LeastSquaresWorkspace::default();
        let fit = fit_joint_2sls(&blocks, &features, 3, &y, &FaerBackend, &mut workspace).unwrap();
        for (actual, truth) in fit.second_stage.coefficients.iter().zip([2.0, 3.0, 4.0, 1.0]) {
            assert!((actual - truth).abs() < 1e-11);
        }
        // The independent reference is the population moment equation E[Zu]=0
        // on this complete balanced enumeration. OLS is confounded by u.
        assert!((fit.structural_rss - 8.0).abs() < 1e-10);
        let weaker = IvBlocks { instruments_colmajor: &z[..16], z_ncols: 2, ..blocks };
        assert!(fit_joint_2sls(&weaker, &features, 3, &y, &FaerBackend, &mut workspace).is_err());
        // Full instrument rank alone is insufficient: these actual structural
        // feature columns have the same instrument projection.
        let mut duplicate = features.clone();
        duplicate[8..16].copy_from_slice(&features[..8]);
        assert!(fit_joint_2sls(&blocks, &duplicate, 3, &y, &FaerBackend, &mut workspace).is_err());
    }
}

/// Partial F-test for the excluded-instrument block of a first-stage regression:
/// compares the unrestricted fit `[instruments | exogenous]` (`full_rss`, already
/// computed by the caller) against a restricted fit on `exogenous` alone (or the
/// zero model when `x_ncols == 0`, i.e. `RSS = Σ endogenous²`).
fn first_stage_f_test(
    blocks: &IvBlocks<'_>,
    endogenous: &[f64],
    full_rss: f64,
    backend: &impl DenseLinearAlgebra,
    workspace: &mut LeastSquaresWorkspace,
) -> Result<FirstStageDiagnostics, StatsError> {
    let IvBlocks { nrows, x_ncols, exogenous_colmajor, .. } = *blocks;
    let restricted_rss = if x_ncols == 0 {
        endogenous.iter().map(|v| v * v).sum::<f64>()
    } else {
        let restricted =
            backend.least_squares(exogenous_colmajor, nrows, x_ncols, endogenous, workspace)?;
        restricted.rss
    };
    Ok(first_stage_diagnostics(blocks, full_rss, restricted_rss))
}

fn first_stage_diagnostics(
    blocks: &IvBlocks<'_>,
    full_rss: f64,
    restricted_rss: f64,
) -> FirstStageDiagnostics {
    let df1 = blocks.z_ncols;
    let df2 = blocks.nrows.saturating_sub(blocks.z_ncols + blocks.x_ncols);
    let f_statistic = if df1 == 0 || df2 == 0 {
        f64::NAN
    } else if full_rss > 0.0 {
        let statistic = ((restricted_rss - full_rss) / df1 as f64) / (full_rss / df2 as f64);
        let cancelled = !statistic.is_finite()
            || full_rss <= (restricted_rss - full_rss).abs() * 2f64.powi(-40);
        if cancelled {
            let ratio = restricted_rss / full_rss;
            let stable = (ratio - 1.0) * (df2 as f64 / df1 as f64);
            if stable.is_finite() { stable } else { f64::INFINITY }
        } else {
            statistic
        }
    } else {
        f64::INFINITY
    };
    let partial_r2 = if restricted_rss > 0.0 {
        ((restricted_rss - full_rss) / restricted_rss).max(0.0)
    } else {
        0.0
    };
    FirstStageDiagnostics {
        f_statistic,
        df1,
        df2,
        partial_r2,
        anderson_rubin: None,
        uncertainty_withheld: None,
    }
}

/// Upper `level` critical value of `F(d1, d2)`: `P(F ≤ f) = level`.
///
/// For `d1 == 1` this is exactly `t_{d2, (1+level)/2}²`. Otherwise it bisects the
/// regularized incomplete-beta F CDF.
#[must_use]
pub fn f_critical(level: f64, d1: usize, d2: usize) -> f64 {
    if d1 == 0 || d2 == 0 || !(level.is_finite() && (0.0..1.0).contains(&level)) {
        return f64::NAN;
    }
    if d1 == 1 {
        let t = student_t_ppf(0.5 + 0.5 * level, d2 as f64);
        return t * t;
    }
    let a = 0.5 * d1 as f64;
    let b = 0.5 * d2 as f64;
    let mut lo = 0.0;
    let mut hi = 1.0;
    while f_cdf(hi, a, b) < level {
        hi *= 2.0;
        if !hi.is_finite() || hi > 1e14 {
            return f64::INFINITY;
        }
    }
    for _ in 0..120 {
        let mid = 0.5 * (lo + hi);
        if f_cdf(mid, a, b) < level {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn f_cdf(f: f64, a: f64, b: f64) -> f64 {
    if !(f.is_finite() && f >= 0.0) {
        return f64::NAN;
    }
    // P(F ≤ f) = I_{d1 f / (d1 f + d2)}(d1/2, d2/2) with a=d1/2, b=d2/2.
    let x = (2.0 * a * f) / (2.0 * a * f + 2.0 * b);
    crate::special::regularized_incomplete_beta(x, a, b)
}

/// Critical value for [`anderson_rubin_statistic`] (`k · F`) at finite-sample level
/// `F_{k, df, level}`: accept when `anderson_rubin_statistic ≤ anderson_rubin_kf_critical`.
#[must_use]
pub fn anderson_rubin_kf_critical(level: f64, k: usize, df: usize) -> f64 {
    k as f64 * f_critical(level, k, df)
}

/// Homoskedastic Anderson–Rubin statistic for `H₀: β = beta0`.
///
/// Forms `ỹ = y − beta0 · t` and returns `k · F` from the partial F-test that the
/// excluded instruments are jointly insignificant in `ỹ ~ [Z | X]`. Compare against
/// [`anderson_rubin_kf_critical`] (finite-sample `k · F_{k, df, level}`), not a bare χ².
///
/// # Errors
///
/// Shape mismatch or backend failure.
pub fn anderson_rubin_statistic(
    blocks: &IvBlocks<'_>,
    y: &[f64],
    t: &[f64],
    beta0: f64,
    backend: &impl DenseLinearAlgebra,
    workspace: &mut LeastSquaresWorkspace,
) -> Result<f64, StatsError> {
    let IvBlocks { nrows: z_nrows, instruments_colmajor, z_ncols, exogenous_colmajor, x_ncols } =
        *blocks;
    if y.len() != z_nrows || t.len() != z_nrows {
        return Err(StatsError::Shape { message: "y/t length != nrows" });
    }
    if instruments_colmajor.len() < z_nrows.saturating_mul(z_ncols) {
        return Err(StatsError::Shape { message: "instruments buffer too short" });
    }
    if exogenous_colmajor.len() < z_nrows.saturating_mul(x_ncols) {
        return Err(StatsError::Shape { message: "exogenous buffer too short" });
    }
    let mut y_star = vec![0.0; z_nrows];
    for i in 0..z_nrows {
        y_star[i] = y[i] - beta0 * t[i];
    }
    let stage_ncols = z_ncols + x_ncols;
    let mut xz = vec![0.0; z_nrows * stage_ncols];
    xz[..z_nrows * z_ncols].copy_from_slice(&instruments_colmajor[..z_nrows * z_ncols]);
    if x_ncols > 0 {
        xz[z_nrows * z_ncols..].copy_from_slice(&exogenous_colmajor[..z_nrows * x_ncols]);
    }
    let full = backend.least_squares(&xz, z_nrows, stage_ncols, &y_star, workspace)?;
    let restricted_rss = if x_ncols == 0 {
        y_star.iter().map(|v| v * v).sum::<f64>()
    } else {
        backend.least_squares(exogenous_colmajor, z_nrows, x_ncols, &y_star, workspace)?.rss
    };
    let k = z_ncols;
    let df = z_nrows.saturating_sub(stage_ncols);
    if k == 0 || df == 0 {
        return Ok(f64::NAN);
    }
    if full.rss <= 0.0 {
        return Ok(if restricted_rss > full.rss { f64::INFINITY } else { 0.0 });
    }
    let f = ((restricted_rss - full.rss) / k as f64) / (full.rss / df as f64);
    Ok(k as f64 * f.max(0.0))
}

/// The magnitudes of the terms that make up each coefficient of the Anderson–Rubin quadratic
/// `A β² + B β + C`, used as the scale of every degeneracy test.
///
/// `A`, `B` and `C` carry the units of `t²`, `t·y` and `y²`, so no single absolute threshold can
/// separate "zero" from "small" for all data: a treatment measured in units of `1e-9` has an `A`
/// far below any fixed constant yet is not degenerate. Each coefficient is therefore compared with
/// the sum of the absolute values of the two terms it is the difference of.
#[derive(Clone, Copy, Debug)]
struct QuadraticScales {
    a: f64,
    b: f64,
    c: f64,
}

/// Relative size below which a difference of like terms is treated as rounding noise.
const QUADRATIC_REL_EPS: f64 = 1e-12;
/// Relative size of the discriminant below which the roots are treated as a double root: the
/// rounding of the two products it is the difference of, not a statistical tolerance, so a
/// genuinely narrow acceptance interval (relative width down to about `1e-7`) keeps its width.
const DISCRIMINANT_REL_EPS: f64 = 4.0 * f64::EPSILON;

/// Invert `A β² + B β + C ≤ 0` into an Anderson–Rubin acceptance set.
///
/// The roots use the cancellation-free pairing `q = -(B + sign(B) √Δ) / 2`, `β = q / A` and
/// `β = C / q`, which keeps both roots accurate when `A` is small against `B`.
fn classify_quadratic_le_zero(
    a: f64,
    b: f64,
    c: f64,
    scales: QuadraticScales,
) -> Result<QuadraticAcceptance, StatsError> {
    if [a, b, c, scales.a, scales.b, scales.c].iter().any(|value| !value.is_finite()) {
        return Err(StatsError::Backend(
            "Anderson–Rubin quadratic exceeds the numeric range".into(),
        ));
    }
    if a.abs() <= QUADRATIC_REL_EPS * scales.a {
        // Linear (or constant): B β + C ≤ 0.
        if b.abs() <= QUADRATIC_REL_EPS * scales.b {
            return Ok(if c <= QUADRATIC_REL_EPS * scales.c {
                QuadraticAcceptance::WholeLine
            } else {
                QuadraticAcceptance::Empty
            });
        }
        let root = -c / b;
        return Ok(if b > 0.0 {
            QuadraticAcceptance::Ray { lo: f64::NEG_INFINITY, hi: root }
        } else {
            QuadraticAcceptance::Ray { lo: root, hi: f64::INFINITY }
        });
    }
    // A common rescaling leaves the acceptance set unchanged. Preserve the
    // original arithmetic while the discriminant and its tolerance have range.
    let magnitude = a.abs().max(b.abs()).max(c.abs());
    let disc_magnitude = (b * b) + 4.0 * (a * c).abs();
    let (a, b, c) = if !disc_magnitude.is_finite()
        || disc_magnitude < f64::MIN_POSITIVE / DISCRIMINANT_REL_EPS
    {
        (a / magnitude, b / magnitude, c / magnitude)
    } else {
        (a, b, c)
    };
    let disc = b * b - 4.0 * a * c;
    let tolerance = DISCRIMINANT_REL_EPS * (b * b + 4.0 * (a * c).abs());
    if disc < -tolerance {
        // No real roots: sign follows A.
        return Ok(if a < 0.0 {
            QuadraticAcceptance::WholeLine
        } else {
            QuadraticAcceptance::Empty
        });
    }
    if disc <= tolerance {
        // Double root: a single point when A > 0; whole line when A < 0.
        let root = -b / (2.0 * a);
        return Ok(if a > 0.0 {
            QuadraticAcceptance::Interval { lo: root, hi: root }
        } else {
            QuadraticAcceptance::WholeLine
        });
    }
    let sqrt_disc = disc.sqrt();
    let q = -0.5 * (b + if b < 0.0 { -sqrt_disc } else { sqrt_disc });
    let (r1, r2) = (q / a, c / q);
    if r1.is_nan() || r2.is_nan() {
        return Err(StatsError::Backend("Anderson–Rubin roots are indeterminate".into()));
    }
    let (lo, hi) = if r1 <= r2 { (r1, r2) } else { (r2, r1) };
    Ok(if a > 0.0 { QuadraticAcceptance::Interval { lo, hi } } else { QuadraticAcceptance::Union })
}

#[derive(Clone, Debug)]
enum QuadraticAcceptance {
    Empty,
    WholeLine,
    Interval {
        lo: f64,
        hi: f64,
    },
    Ray {
        lo: f64,
        hi: f64,
    },
    /// Accepts (−∞, lo] ∪ [hi, ∞).
    Union,
}

/// Confidence-set triple, if one exists, plus the reason code when it does not.
type ArConfidenceSet = (Option<(f64, f64, f64)>, Option<&'static str>);

/// Invert the homoskedastic Anderson–Rubin test at `level` by solving the exact
/// quadratic inequality in β after residualizing on the exogenous block (including
/// the intercept).
///
/// After Frisch–Waugh, `N(β) = ‖P_Z ỹ(β)‖²` and `D(β) = ‖M_Z ỹ(β)‖²` are quadratic in
/// β. Acceptance `F(β) ≤ F_{k, df, level}` rearranges to `A β² + B β + C ≤ 0`. The
/// critical value is the finite-sample F quantile (not a probe-grid χ² screen).
///
/// # Errors
///
/// Shape mismatch or backend failure while residualizing / projecting.
pub fn anderson_rubin_confidence_set(
    blocks: &IvBlocks<'_>,
    y: &[f64],
    t: &[f64],
    level: f64,
    backend: &impl DenseLinearAlgebra,
    workspace: &mut LeastSquaresWorkspace,
) -> Result<ArConfidenceSet, StatsError> {
    let IvBlocks { nrows: z_nrows, instruments_colmajor, z_ncols, exogenous_colmajor, x_ncols } =
        *blocks;
    if z_ncols == 0 {
        return Ok((None, Some("anderson_rubin_requires_excluded_instruments")));
    }
    if !(level.is_finite() && (0.0..1.0).contains(&level)) {
        return Ok((None, Some("anderson_rubin_invalid_level")));
    }
    if y.len() != z_nrows || t.len() != z_nrows {
        return Err(StatsError::Shape { message: "y/t length != nrows" });
    }
    if instruments_colmajor.len() < z_nrows.saturating_mul(z_ncols) {
        return Err(StatsError::Shape { message: "instruments buffer too short" });
    }
    if exogenous_colmajor.len() < z_nrows.saturating_mul(x_ncols) {
        return Err(StatsError::Shape { message: "exogenous buffer too short" });
    }
    let df = z_nrows.saturating_sub(z_ncols + x_ncols);
    if df == 0 {
        return Ok((None, Some("anderson_rubin_critical_value_failed")));
    }
    let f_crit = f_critical(level, z_ncols, df);
    if !f_crit.is_finite() {
        return Ok((None, Some("anderson_rubin_critical_value_failed")));
    }
    // Compare k·F to k·F_crit ⇔ df·N ≤ (k·F_crit)·D.
    let c = z_ncols as f64 * f_crit;

    let mut residualized = (x_ncols != 0)
        .then(|| backend.shared_least_squares_fit(exogenous_colmajor, z_nrows, x_ncols));
    let mut residualize = |column: &[f64]| match &mut residualized {
        Some(fit) => fit(column, workspace).map(|fit| fit.residuals),
        None => Ok(column.to_vec()),
    };
    let y_star = residualize(y)?;
    let t_star = residualize(t)?;
    let mut z_star = vec![0.0; z_nrows * z_ncols];
    for (col, out) in
        instruments_colmajor.chunks_exact(z_nrows).zip(z_star.chunks_exact_mut(z_nrows))
    {
        out.copy_from_slice(&residualize(col)?);
    }
    drop(residualized);

    let mut project = backend.shared_least_squares_fit(&z_star, z_nrows, z_ncols);
    let fit_y = project(&y_star, workspace)?;
    let fit_t = project(&t_star, workspace)?;
    drop(project);
    let yy: f64 = y_star.iter().map(|v| v * v).sum();
    let tt: f64 = t_star.iter().map(|v| v * v).sum();
    let yt: f64 = y_star.iter().zip(t_star.iter()).map(|(a, b)| a * b).sum();
    let m_yy = fit_y.rss;
    let m_tt = fit_t.rss;
    let m_yt: f64 = fit_y.residuals.iter().zip(fit_t.residuals.iter()).map(|(a, b)| a * b).sum();
    let n_yy = (yy - m_yy).max(0.0);
    let n_tt = (tt - m_tt).max(0.0);
    let n_yt = yt - m_yt;

    let df_f = df as f64;
    let a = df_f * n_tt - c * m_tt;
    let b = -2.0 * df_f * n_yt + 2.0 * c * m_yt;
    let c0 = df_f * n_yy - c * m_yy;

    match classify_quadratic_le_zero(
        a,
        b,
        c0,
        QuadraticScales {
            a: df_f * n_tt.abs() + c * m_tt.abs(),
            b: 2.0 * df_f * n_yt.abs() + 2.0 * c * m_yt.abs(),
            c: df_f * n_yy.abs() + c * m_yy.abs(),
        },
    )? {
        QuadraticAcceptance::Empty => Ok((None, Some("anderson_rubin_set_empty"))),
        QuadraticAcceptance::WholeLine => {
            Ok((Some((f64::NEG_INFINITY, f64::INFINITY, level)), None))
        }
        QuadraticAcceptance::Interval { lo, hi } | QuadraticAcceptance::Ray { lo, hi } => {
            Ok((Some((lo, hi, level)), None))
        }
        QuadraticAcceptance::Union => Ok((None, Some("anderson_rubin_set_is_union"))),
    }
}

/// The sufficient statistics of one instrumental-variable problem: the Gram matrix of the
/// columns `[exogenous | excluded instruments | endogenous]` (in that order, row-major), their
/// cross-products with the outcome, and the outcome's sum of squares.
///
/// Two-stage least squares, its first-stage test and the Anderson–Rubin set are all functions
/// of these moments, so one streamed pass over the rows reduces a problem of any length to a
/// `p × p` matrix. The moments are normal-equation quantities and square the design's
/// condition number: the results agree with the column-pivoted-QR fits to a tolerance set by
/// that condition number, not bit for bit.
#[derive(Clone, Copy, Debug)]
pub struct IvMoments<'a> {
    /// Gram matrix, `p × p` row-major with `p = x_ncols + z_ncols + 1`.
    pub gram: &'a [f64],
    /// Cross-products of each of the `p` columns with the outcome.
    pub cross_outcome: &'a [f64],
    /// Outcome sum of squares.
    pub outcome_sum_squares: f64,
    /// Included exogenous columns (the intercept counts).
    pub x_ncols: usize,
    /// Excluded instrument columns.
    pub z_ncols: usize,
    /// Rows the moments were accumulated over.
    pub nrows: usize,
}

/// Two-stage least squares from [`IvMoments`].
#[derive(Clone, Debug)]
pub struct TwoSlsMomentFit {
    /// Second-stage coefficients: the endogenous coefficient first, then the exogenous block.
    pub coefficients: Vec<f64>,
    /// Structural residual sum of squares at the actual endogenous values, clamped at zero.
    pub structural_rss: f64,
    /// Whether the residual sums of squares are resolved above the rounding noise of the raw
    /// moments they are formed from (`yy − 2b'xy + b'Gb` and `tt − π'G`). `false` means a
    /// residual sum of squares is within `64 ε` of the magnitude of its terms: the clamped
    /// value is not informative and the first-stage `F` is reported as `NaN`, not `+∞`.
    pub rss_resolved: bool,
    /// Weak-instrument diagnostic for the excluded instruments.
    pub first_stage_diagnostics: FirstStageDiagnostics,
}

impl IvMoments<'_> {
    fn width(&self) -> usize {
        self.x_ncols + self.z_ncols + 1
    }

    fn check(&self) -> Result<(), StatsError> {
        let p = self.width();
        if self.gram.len() != p * p || self.cross_outcome.len() != p {
            return Err(StatsError::Shape {
                message: "IV moments do not match their column counts",
            });
        }
        if self.z_ncols == 0 {
            return Err(StatsError::Shape { message: "IV moments need an excluded instrument" });
        }
        Ok(())
    }

    fn entry(&self, row: usize, column: usize) -> f64 {
        self.gram[row * self.width() + column]
    }

    /// The Gram submatrix over `rows` x `columns`, row-major.
    fn submatrix(&self, rows: &[usize], columns: &[usize]) -> Vec<f64> {
        let mut out = Vec::with_capacity(rows.len() * columns.len());
        for &row in rows {
            for &column in columns {
                out.push(self.entry(row, column));
            }
        }
        out
    }
}

fn rank_deficient(ncols: usize) -> StatsError {
    StatsError::RankDeficient { rank: ncols.saturating_sub(1), ncols }
}

/// `A⁻¹ b` for a small symmetric positive-definite `A` (`n × n`, row-major).
fn solve_small(a: &[f64], b: &[f64], n: usize) -> Result<Vec<f64>, StatsError> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let inverse = crate::gram::invert_square(a, n).ok_or_else(|| rank_deficient(n))?;
    Ok((0..n).map(|row| (0..n).map(|col| inverse[row * n + col] * b[col]).sum()).collect())
}

/// Two-stage least squares, its structural residual sum of squares and the first-stage
/// excluded-instrument test, from the moments of one pass over the rows.
///
/// Matches [`fit_2sls`] with the same blocks: stage one regresses the endogenous column on
/// `[excluded instruments | exogenous]`, stage two regresses the outcome on
/// `[fitted endogenous | exogenous]`.
///
/// # Errors
///
/// Moments that do not match their column counts, or a singular instrument or exogenous block.
pub fn fit_2sls_from_moments(moments: &IvMoments<'_>) -> Result<TwoSlsMomentFit, StatsError> {
    moments.check()?;
    let (x, z) = (moments.x_ncols, moments.z_ncols);
    let t = x + z;
    let all_instruments: Vec<usize> = (0..t).collect();
    let exogenous: Vec<usize> = (0..x).collect();
    let g_instruments = moments.submatrix(&all_instruments, &all_instruments);
    let g_instruments_t: Vec<f64> =
        all_instruments.iter().map(|&row| moments.entry(row, t)).collect();
    let pi = solve_small(&g_instruments, &g_instruments_t, t)?;
    let g_tt = moments.entry(t, t);
    let rss_full = g_tt - pi.iter().zip(&g_instruments_t).map(|(a, b)| a * b).sum::<f64>();
    let rss_restricted = if x == 0 {
        g_tt
    } else {
        let g_x = moments.submatrix(&exogenous, &exogenous);
        let g_xt: Vec<f64> = exogenous.iter().map(|&row| moments.entry(row, t)).collect();
        let beta = solve_small(&g_x, &g_xt, x)?;
        g_tt - beta.iter().zip(&g_xt).map(|(a, b)| a * b).sum::<f64>()
    };
    let df1 = z;
    let df2 = moments.nrows.saturating_sub(z + x);
    // `tt − π'G` cancels catastrophically when the instruments explain the endogenous column
    // almost exactly: below rounding of its own terms the residual is noise, and dividing by
    // it would report an "infinitely strong" instrument.
    let first_stage_resolved = rss_full > 64.0 * f64::EPSILON * g_tt.abs();
    let f_statistic = if df1 == 0 || df2 == 0 || !first_stage_resolved {
        f64::NAN
    } else {
        ((rss_restricted - rss_full) / df1 as f64) / (rss_full / df2 as f64)
    };
    let partial_r2 = if rss_restricted > 0.0 {
        ((rss_restricted - rss_full) / rss_restricted).max(0.0)
    } else {
        0.0
    };
    // Second stage: regress the outcome on [fitted endogenous | exogenous].
    let width = 1 + x;
    let mut normal = vec![0.0; width * width];
    let mut rhs = vec![0.0; width];
    let g_pi: Vec<f64> =
        (0..t).map(|col| (0..t).map(|row| pi[row] * g_instruments[row * t + col]).sum()).collect();
    normal[0] = pi.iter().zip(&g_pi).map(|(a, b)| a * b).sum();
    rhs[0] = pi.iter().enumerate().map(|(row, weight)| weight * moments.cross_outcome[row]).sum();
    for c in 0..x {
        // fitted endogenous with exogenous column c: π' G[instruments, c]
        let cross = g_pi[c];
        normal[1 + c] = cross;
        normal[(1 + c) * width] = cross;
        rhs[1 + c] = moments.cross_outcome[c];
        for d in 0..x {
            normal[(1 + c) * width + 1 + d] = moments.entry(c, d);
        }
    }
    let coefficients = solve_small(&normal, &rhs, width)?;
    // Structural residuals use the actual endogenous column.
    let structural_columns: Vec<usize> = std::iter::once(t).chain(0..x).collect();
    let mut quadratic = 0.0;
    let mut linear = 0.0;
    for (i, &row) in structural_columns.iter().enumerate() {
        linear += coefficients[i] * moments.cross_outcome[row];
        for (j, &col) in structural_columns.iter().enumerate() {
            quadratic += coefficients[i] * coefficients[j] * moments.entry(row, col);
        }
    }
    let structural_raw = moments.outcome_sum_squares - 2.0 * linear + quadratic;
    let structural_magnitude =
        moments.outcome_sum_squares.abs() + 2.0 * linear.abs() + quadratic.abs();
    let structural_resolved = structural_raw > 64.0 * f64::EPSILON * structural_magnitude;
    let structural_rss = structural_raw.max(0.0);
    Ok(TwoSlsMomentFit {
        coefficients,
        structural_rss,
        rss_resolved: first_stage_resolved && structural_resolved,
        first_stage_diagnostics: FirstStageDiagnostics {
            f_statistic,
            df1,
            df2,
            partial_r2,
            anderson_rubin: None,
            uncertainty_withheld: None,
        },
    })
}

/// Homoskedastic Anderson–Rubin confidence set from [`IvMoments`].
///
/// The same exact quadratic inversion as [`anderson_rubin_confidence_set`]; the residualized
/// cross-products it needs are Schur complements of the moments.
///
/// # Errors
///
/// Moments that do not match their column counts, or a singular exogenous or instrument block.
#[allow(clippy::too_many_lines, reason = "the confidence set keeps its analytic cases together")]
pub fn anderson_rubin_confidence_set_from_moments(
    moments: &IvMoments<'_>,
    level: f64,
) -> Result<ArConfidenceSet, StatsError> {
    moments.check()?;
    let (x, z) = (moments.x_ncols, moments.z_ncols);
    if !(level.is_finite() && (0.0..1.0).contains(&level)) {
        return Ok((None, Some("anderson_rubin_invalid_level")));
    }
    let df = moments.nrows.saturating_sub(z + x);
    if df == 0 {
        return Ok((None, Some("anderson_rubin_critical_value_failed")));
    }
    let f_crit = f_critical(level, z, df);
    if !f_crit.is_finite() {
        return Ok((None, Some("anderson_rubin_critical_value_failed")));
    }
    let c = z as f64 * f_crit;
    // Variables: the z instruments, the endogenous column, the outcome, each residualized on
    // the exogenous block: S = G_vv − G_vx G_xx⁻¹ G_xv.
    let t = x + z;
    let exogenous: Vec<usize> = (0..x).collect();
    let variables: Vec<usize> = (x..=t).collect(); // instruments then endogenous
    let v = variables.len();
    let outcome_entry = |row: usize| moments.cross_outcome[row];
    // Moments of [instruments, endogenous, outcome] (v + 1 variables).
    let total = v + 1;
    let mut raw = vec![0.0; total * total];
    for (i, &row) in variables.iter().enumerate() {
        for (j, &col) in variables.iter().enumerate() {
            raw[i * total + j] = moments.entry(row, col);
        }
        raw[i * total + v] = outcome_entry(row);
        raw[v * total + i] = outcome_entry(row);
    }
    raw[v * total + v] = moments.outcome_sum_squares;
    if x > 0 {
        let g_x = moments.submatrix(&exogenous, &exogenous);
        let inverse = crate::gram::invert_square(&g_x, x).ok_or_else(|| rank_deficient(x))?;
        // G_x,var for each of the v + 1 variables.
        let cross: Vec<Vec<f64>> =
            (0..total)
                .map(|k| {
                    exogenous
                        .iter()
                        .map(|&row| {
                            if k < v {
                                moments.entry(row, variables[k])
                            } else {
                                outcome_entry(row)
                            }
                        })
                        .collect()
                })
                .collect();
        for i in 0..total {
            for j in 0..total {
                let mut correction = 0.0;
                for a in 0..x {
                    for b in 0..x {
                        correction += cross[i][a] * inverse[a * x + b] * cross[j][b];
                    }
                }
                raw[i * total + j] -= correction;
            }
        }
    }
    let at = |i: usize, j: usize| raw[i * total + j];
    let z_idx: Vec<usize> = (0..z).collect();
    let (t_idx, y_idx) = (z, z + 1);
    let mut s_zz = Vec::with_capacity(z * z);
    for &i in &z_idx {
        for &j in &z_idx {
            s_zz.push(at(i, j));
        }
    }
    let s_zt: Vec<f64> = z_idx.iter().map(|&i| at(i, t_idx)).collect();
    let s_zy: Vec<f64> = z_idx.iter().map(|&i| at(i, y_idx)).collect();
    let alpha_t = solve_small(&s_zz, &s_zt, z)?;
    let alpha_y = solve_small(&s_zz, &s_zy, z)?;
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(p, q)| p * q).sum::<f64>();
    let yy = at(y_idx, y_idx);
    let tt = at(t_idx, t_idx);
    let yt = at(t_idx, y_idx);
    let n_yy = dot(&alpha_y, &s_zy);
    let n_tt = dot(&alpha_t, &s_zt);
    let n_yt = dot(&alpha_t, &s_zy);
    let m_yy = yy - n_yy;
    let m_tt = tt - n_tt;
    let m_yt = yt - n_yt;
    let (n_yy, n_tt) = (n_yy.max(0.0), n_tt.max(0.0));
    let df_f = df as f64;
    let a = df_f * n_tt - c * m_tt;
    let b = -2.0 * df_f * n_yt + 2.0 * c * m_yt;
    let c0 = df_f * n_yy - c * m_yy;
    Ok(
        match classify_quadratic_le_zero(
            a,
            b,
            c0,
            QuadraticScales {
                a: df_f * n_tt.abs() + c * m_tt.abs(),
                b: 2.0 * df_f * n_yt.abs() + 2.0 * c * m_yt.abs(),
                c: df_f * n_yy.abs() + c * m_yy.abs(),
            },
        )? {
            QuadraticAcceptance::Empty => (None, Some("anderson_rubin_set_empty")),
            QuadraticAcceptance::WholeLine => {
                (Some((f64::NEG_INFINITY, f64::INFINITY, level)), None)
            }
            QuadraticAcceptance::Interval { lo, hi } | QuadraticAcceptance::Ray { lo, hi } => {
                (Some((lo, hi, level)), None)
            }
            QuadraticAcceptance::Union => (None, Some("anderson_rubin_set_is_union")),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::faer_backend::FaerBackend;

    fn iv_blocks<'a>(
        z: &'a [f64],
        nrows: usize,
        z_ncols: usize,
        x: &'a [f64],
        x_ncols: usize,
    ) -> IvBlocks<'a> {
        IvBlocks { nrows, instruments_colmajor: z, z_ncols, exogenous_colmajor: x, x_ncols }
    }

    #[test]
    fn wls_matches_ols_with_unit_weights() {
        let n = 20usize;
        let mut x = vec![0.0; n * 2];
        let mut y = vec![0.0; n];
        for i in 0..n {
            x[i] = 1.0;
            x[n + i] = i as f64;
            y[i] = 1.0 + 2.0 * (i as f64);
        }
        let w = vec![1.0; n];
        let mut ws = LeastSquaresWorkspace::default();
        let ols = FaerBackend.least_squares(&x, n, 2, &y, &mut ws).unwrap();
        let wls = fit_wls(&x, n, 2, &y, &w, &FaerBackend, &mut ws).unwrap();
        assert!((ols.coefficients[0] - wls.coefficients[0]).abs() < 1e-10);
        assert!((ols.coefficients[1] - wls.coefficients[1]).abs() < 1e-10);
    }

    #[test]
    fn wls_rejects_negative_and_nonfinite_weights() {
        let n = 4usize;
        let x = vec![1.0; n * 2];
        let y = vec![1.0, 2.0, 3.0, 4.0];
        let mut ws = LeastSquaresWorkspace::default();
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
            let mut w = vec![1.0; n];
            w[1] = bad;
            let err = fit_wls(&x, n, 2, &y, &w, &FaerBackend, &mut ws).unwrap_err();
            assert!(matches!(err, StatsError::Shape { .. }), "weight {bad}: {err:?}");
        }
    }

    #[test]
    fn wls_zero_weight_drops_row() {
        // Zero weight is an explicit drop-row policy: omitting the zero-weight
        // observation must match fitting on the complementary subset with unit weights.
        let n = 4usize;
        let mut x_full = vec![0.0; n * 2];
        let y_full = [1.0, 10.0, 3.0, 4.0];
        for i in 0..n {
            x_full[i] = 1.0;
            x_full[n + i] = i as f64;
        }
        let w = [1.0, 0.0, 1.0, 1.0];
        let mut ws = LeastSquaresWorkspace::default();
        let wls = fit_wls(&x_full, n, 2, &y_full, &w, &FaerBackend, &mut ws).unwrap();

        let n_sub = 3usize;
        let mut x_sub = vec![0.0; n_sub * 2];
        let y_sub = [1.0, 3.0, 4.0];
        for (j, i) in [0usize, 2, 3].into_iter().enumerate() {
            x_sub[j] = 1.0;
            x_sub[n_sub + j] = i as f64;
        }
        let ols = FaerBackend.least_squares(&x_sub, n_sub, 2, &y_sub, &mut ws).unwrap();
        assert!((ols.coefficients[0] - wls.coefficients[0]).abs() < 1e-10);
        assert!((ols.coefficients[1] - wls.coefficients[1]).abs() < 1e-10);
    }

    #[test]
    fn first_stage_diagnostics_strong_vs_weak_instrument() {
        // Same DGP shape (Z -> T -> Y, intercept-only exogenous block), varied only by how
        // strongly Z drives T. Strong: T = Z + small noise (first stage explains most of
        // T's variance). Weak: T = 0.001*Z + large noise (first stage explains ~none of
        // it). The F-statistic must separate these cases sharply.
        let n = 200usize;
        let mut z = vec![0.0; n];
        let mut x = vec![0.0; n];
        for i in 0..n {
            z[i] = (i as f64) / n as f64 - 0.5;
            x[i] = 1.0;
        }

        let mut t_strong = vec![0.0; n];
        let mut y_strong = vec![0.0; n];
        let mut t_weak = vec![0.0; n];
        let mut y_weak = vec![0.0; n];
        for i in 0..n {
            let small_noise = 0.01 * ((i % 7) as f64 - 3.0);
            let large_noise = 1.0 * ((i % 7) as f64 - 3.0);
            t_strong[i] = z[i] + small_noise;
            y_strong[i] = 2.0 * t_strong[i] + 0.01 * ((i % 5) as f64 - 2.0);
            t_weak[i] = 0.001 * z[i] + large_noise;
            y_weak[i] = 2.0 * t_weak[i] + 0.01 * ((i % 5) as f64 - 2.0);
        }

        let mut ws = LeastSquaresWorkspace::default();
        let strong =
            fit_2sls(&iv_blocks(&z, n, 1, &x, 1), &t_strong, &y_strong, &FaerBackend, &mut ws)
                .unwrap();
        let weak =
            fit_2sls(&iv_blocks(&z, n, 1, &x, 1), &t_weak, &y_weak, &FaerBackend, &mut ws).unwrap();

        assert_eq!(strong.first_stage_diagnostics.df1, 1);
        assert_eq!(strong.first_stage_diagnostics.df2, n - 2);
        assert_eq!(weak.first_stage_diagnostics.df1, 1);
        assert_eq!(weak.first_stage_diagnostics.df2, n - 2);

        assert!(
            strong.first_stage_diagnostics.f_statistic > 1000.0,
            "strong F={}",
            strong.first_stage_diagnostics.f_statistic
        );
        assert!(
            weak.first_stage_diagnostics.f_statistic < 5.0,
            "weak F={}",
            weak.first_stage_diagnostics.f_statistic
        );
        assert!(strong.first_stage_diagnostics.partial_r2 > 0.9);
        assert!(weak.first_stage_diagnostics.partial_r2 < 0.1);
    }

    #[test]
    fn anderson_rubin_quadratic_respects_extreme_common_scales() {
        for scale in [1.0, 1e-200, 1e200] {
            let QuadraticAcceptance::Interval { lo, hi } = classify_quadratic_le_zero(
                scale,
                -5.0 * scale,
                6.0 * scale,
                QuadraticScales { a: scale, b: 5.0 * scale, c: 6.0 * scale },
            )
            .unwrap() else {
                panic!("expected [2, 3]")
            };
            assert!((lo - 2.0).abs() < 1e-13);
            assert!((hi - 3.0).abs() < 1e-13);
        }
    }

    #[test]
    fn anderson_rubin_confidence_set_is_invariant_to_common_outcome_and_treatment_units() {
        let z = [1.0, -1.0, 0.0, 0.0];
        let blocks = iv_blocks(&z, 4, 1, &[], 0);
        let y = [2.1, -1.9, -0.1, -0.1];
        let t = [1.0, -1.0, 0.1, -0.1];
        for scale in [1.0, 1e-100, 1e100] {
            let (set, why) = anderson_rubin_confidence_set(
                &blocks,
                &y.map(|v| v * scale),
                &t.map(|v| v * scale),
                0.95,
                &FaerBackend,
                &mut LeastSquaresWorkspace::default(),
            )
            .unwrap();
            let (lo, hi, _) = set.expect("finite confidence set");
            assert!(why.is_none());
            assert!((lo - 1.606_716_2).abs() < 1e-7, "{lo}");
            assert!((hi - 2.533_041_5).abs() < 1e-7, "{hi}");
        }
    }

    #[test]
    fn anderson_rubin_at_true_beta_matches_reduced_form_test() {
        // Tiny just-identified fixture: Z drives T, Y = 2T + noise. At the true
        // β = 2, ỹ = Y − 2T is pure noise orthogonal to Z (up to the same noise),
        // so the AR statistic equals k·F from the reduced-form regression of ỹ on Z.
        let n = 8usize;
        let z = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let t = [0.1, 0.2, 0.0, 0.3, 1.1, 0.9, 1.2, 0.8];
        let y: Vec<f64> =
            t.iter().enumerate().map(|(i, &ti)| 2.0 * ti + 0.05 * (i as f64 - 3.5)).collect();
        let x = [1.0; 8];
        let mut ws = LeastSquaresWorkspace::default();
        let ar = anderson_rubin_statistic(
            &iv_blocks(&z, n, 1, &x, 1),
            &y,
            &t,
            2.0,
            &FaerBackend,
            &mut ws,
        )
        .unwrap();

        let y_star: Vec<f64> = y.iter().zip(t).map(|(yi, ti)| yi - 2.0 * ti).collect();
        let mut xz = vec![0.0; n * 2];
        xz[..n].copy_from_slice(&z);
        xz[n..].copy_from_slice(&x);
        let full = FaerBackend.least_squares(&xz, n, 2, &y_star, &mut ws).unwrap();
        let restricted = FaerBackend.least_squares(&x, n, 1, &y_star, &mut ws).unwrap();
        let df = n - 2;
        let f = ((restricted.rss - full.rss) / 1.0) / (full.rss / df as f64);
        let expected = f;
        assert!((ar - expected).abs() < 1e-10, "AR={ar} reduced-form k·F={expected}");
    }

    #[test]
    fn anderson_rubin_confidence_set_is_finite_and_covers_the_true_beta_across_fixtures() {
        struct Case {
            label: &'static str,
            n: usize,
            beta: f64,
            t_slope: f64,
            t_noise: f64,
            y_modulus: usize,
            y_noise: f64,
            max_width: Option<f64>,
            min_width: Option<f64>,
            off_mesh: bool,
        }
        let cases = [
            // Strong first stage, small noise: the set covers the truth.
            Case {
                label: "strong fixture",
                n: 200,
                beta: 2.0,
                t_slope: 1.0,
                t_noise: 0.01,
                y_modulus: 5,
                y_noise: 0.01,
                max_width: None,
                min_width: None,
                off_mesh: false,
            },
            // True beta 2.05 with a strong first stage and tiny residual noise so the 95% AR
            // set is narrower than the old 0.1 probe mesh and contains no mesh point. A grid
            // inversion would report empty; the quadratic must publish a finite interval.
            Case {
                label: "narrow interval off the old mesh",
                n: 400,
                beta: 2.05,
                t_slope: 3.0,
                t_noise: 1e-6,
                y_modulus: 5,
                y_noise: 1e-6,
                max_width: Some(0.1),
                min_width: None,
                off_mesh: true,
            },
            // Half-width well past 20 must stay finite: the old grid promoted any outermost
            // accepting probe to infinity. A strong first stage keeps A > 0 (a connected
            // finite set) while huge outcome noise puts the roots far past +-20.
            Case {
                label: "large finite interval",
                n: 200,
                beta: 2.0,
                t_slope: 1.0,
                t_noise: 0.02,
                y_modulus: 11,
                y_noise: 40.0,
                max_width: None,
                min_width: Some(40.0),
                off_mesh: false,
            },
        ];
        for case in cases {
            let n = case.n;
            let mut z = vec![0.0; n];
            let mut t = vec![0.0; n];
            let mut y = vec![0.0; n];
            let x = vec![1.0; n];
            for i in 0..n {
                let zi = (i as f64) / n as f64 - 0.5;
                z[i] = zi;
                t[i] = case.t_slope * zi + case.t_noise * ((i % 7) as f64 - 3.0);
                y[i] = case.beta * t[i]
                    + case.y_noise * ((i % case.y_modulus) as f64 - (case.y_modulus / 2) as f64);
            }
            let mut ws = LeastSquaresWorkspace::default();
            let (ar, reason) = anderson_rubin_confidence_set(
                &iv_blocks(&z, n, 1, &x, 1),
                &y,
                &t,
                0.95,
                &FaerBackend,
                &mut ws,
            )
            .unwrap();
            let label = case.label;
            assert!(reason.is_none(), "{label}: unexpected withhold: {reason:?}");
            let (lo, hi, level) = ar.expect("connected AR set");
            assert_eq!(level.to_bits(), 0.95_f64.to_bits(), "{label}");
            assert!(lo.is_finite() && hi.is_finite(), "{label}: expected finite [{lo}, {hi}]");
            assert!(
                lo <= case.beta && case.beta <= hi,
                "{label}: AR [{lo}, {hi}] should cover {}",
                case.beta
            );
            if let Some(max_width) = case.max_width {
                assert!(hi - lo < max_width, "{label}: width {} not below {max_width}", hi - lo);
            }
            if let Some(min_width) = case.min_width {
                assert!(hi - lo > min_width, "{label}: width {} not above {min_width}", hi - lo);
            }
            if case.off_mesh {
                // No 0.1-mesh point lies in [lo, hi], so a grid inversion would fail.
                let mesh_hit = (0..=400).any(|i| {
                    let p = -20.0 + 0.1 * f64::from(i);
                    lo <= p && p <= hi
                });
                assert!(!mesh_hit, "{label}: fixture must miss the 0.1 mesh; got [{lo}, {hi}]");
            }
        }
    }

    #[test]
    fn twosls_first_stage_includes_exogenous_regressors() {
        // Y = 2T + 1.5X + u with X correlated with T beyond Z; projecting T on [1, Z]
        // only (the old first stage) is inconsistent here.
        let n = 400usize;
        let mut z = vec![0.0; n];
        let mut t = vec![0.0; n];
        let mut y = vec![0.0; n];
        let mut x = vec![0.0; n * 2];
        for i in 0..n {
            let zi = (i as f64) / n as f64 - 0.5;
            let xi = ((i % 13) as f64 - 6.0) / 6.0;
            let e = 0.01 * ((i % 7) as f64 - 3.0);
            z[i] = zi;
            t[i] = zi + 0.8 * xi + e;
            y[i] = 2.0 * t[i] + 1.5 * xi + 0.01 * ((i % 5) as f64 - 2.0);
            x[i] = 1.0;
            x[n + i] = xi;
        }
        let mut ws = LeastSquaresWorkspace::default();
        let fit = fit_2sls(&iv_blocks(&z, n, 1, &x, 2), &t, &y, &FaerBackend, &mut ws).unwrap();
        assert!(
            (fit.second_stage.coefficients[0] - 2.0).abs() < 0.05,
            "beta_T={}",
            fit.second_stage.coefficients[0]
        );
        assert!((fit.second_stage.coefficients[2] - 1.5).abs() < 0.05);
    }

    /// Gram of `[exogenous | instruments | endogenous]` and its cross-products with `y`.
    fn moments_of(
        x: &[f64],
        x_ncols: usize,
        z: &[f64],
        z_ncols: usize,
        t: &[f64],
        y: &[f64],
    ) -> (Vec<f64>, Vec<f64>, f64) {
        let n = y.len();
        let mut columns: Vec<&[f64]> = Vec::new();
        for c in 0..x_ncols {
            columns.push(&x[c * n..(c + 1) * n]);
        }
        for c in 0..z_ncols {
            columns.push(&z[c * n..(c + 1) * n]);
        }
        columns.push(t);
        let p = columns.len();
        let mut gram = vec![0.0; p * p];
        for i in 0..p {
            for j in 0..p {
                gram[i * p + j] = columns[i].iter().zip(columns[j]).map(|(a, b)| a * b).sum();
            }
        }
        let cross = columns.iter().map(|c| c.iter().zip(y).map(|(a, b)| a * b).sum()).collect();
        (gram, cross, y.iter().map(|v| v * v).sum())
    }

    fn iv_fixture(
        n: usize,
        instruments: usize,
        covariates: usize,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let noise = |i: usize, k: usize| {
            (((i * 31 + k * 977) as f64 * 12.9898).sin() * 43758.5453).fract() - 0.5
        };
        let x_ncols = 1 + covariates;
        let mut x = vec![1.0; n * x_ncols];
        for c in 1..x_ncols {
            for i in 0..n {
                x[c * n + i] = noise(i, c) * 2.0;
            }
        }
        let mut z = vec![0.0; n * instruments];
        for c in 0..instruments {
            for i in 0..n {
                z[c * n + i] = noise(i, 10 + c) * 3.0;
            }
        }
        let mut t = vec![0.0; n];
        let mut y = vec![0.0; n];
        for i in 0..n {
            let u = noise(i, 50);
            t[i] = 0.4 * x[n + i] + (0..instruments).map(|c| 0.8 * z[c * n + i]).sum::<f64>() + u;
            y[i] = 1.0 + 2.0 * t[i] + 0.3 * x[n + i] + 1.5 * u + 0.2 * noise(i, 77);
        }
        (x, z, t, y)
    }

    #[test]
    fn the_moment_fit_equals_the_column_pivoted_fit_coefficients_diagnostics_and_ar_set() {
        for (instruments, covariates) in [(1, 1), (2, 2), (3, 1)] {
            let n = 500;
            let (x, z, t, y) = iv_fixture(n, instruments, covariates);
            let x_ncols = 1 + covariates;
            let blocks = iv_blocks(&z, n, instruments, &x, x_ncols);
            let mut ws = LeastSquaresWorkspace::default();
            let resident = fit_2sls(&blocks, &t, &y, &FaerBackend, &mut ws).unwrap();
            let (gram, cross, yy) = moments_of(&x, x_ncols, &z, instruments, &t, &y);
            let moments = IvMoments {
                gram: &gram,
                cross_outcome: &cross,
                outcome_sum_squares: yy,
                x_ncols,
                z_ncols: instruments,
                nrows: n,
            };
            let streamed = fit_2sls_from_moments(&moments).unwrap();
            let close = |a: f64, b: f64, what: &str| {
                assert!(
                    (a - b).abs() <= 1e-7 * a.abs().max(b.abs()).max(1.0),
                    "{what}: {a} vs {b}"
                );
            };
            for (got, want) in streamed.coefficients.iter().zip(&resident.second_stage.coefficients)
            {
                close(*got, *want, "coefficient");
            }
            close(streamed.structural_rss, resident.structural_rss, "structural rss");
            let (got, want) =
                (&streamed.first_stage_diagnostics, &resident.first_stage_diagnostics);
            close(got.f_statistic, want.f_statistic, "first-stage F");
            close(got.partial_r2, want.partial_r2, "partial r2");
            assert_eq!((got.df1, got.df2), (want.df1, want.df2));
            let (set, reason) = anderson_rubin_confidence_set_from_moments(&moments, 0.95).unwrap();
            let (want_set, want_reason) =
                anderson_rubin_confidence_set(&blocks, &y, &t, 0.95, &FaerBackend, &mut ws)
                    .unwrap();
            assert_eq!(reason, want_reason);
            match (set, want_set) {
                (Some((lo, hi, level)), Some((want_lo, want_hi, want_level))) => {
                    close(lo, want_lo, "AR lower");
                    close(hi, want_hi, "AR upper");
                    assert_eq!(level.to_bits(), want_level.to_bits());
                }
                (None, None) => {}
                other => panic!("AR sets disagree: {other:?}"),
            }
        }
    }

    #[test]
    fn moments_without_an_excluded_instrument_or_with_a_singular_block_are_refused() {
        let gram = vec![1.0, 0.0, 0.0, 1.0];
        let moments = IvMoments {
            gram: &gram,
            cross_outcome: &[0.0, 0.0],
            outcome_sum_squares: 1.0,
            x_ncols: 1,
            z_ncols: 0,
            nrows: 10,
        };
        assert!(fit_2sls_from_moments(&moments).is_err());
        let singular = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let moments = IvMoments {
            gram: &singular,
            cross_outcome: &[0.0, 0.0, 0.0],
            outcome_sum_squares: 1.0,
            x_ncols: 1,
            z_ncols: 1,
            nrows: 10,
        };
        assert!(fit_2sls_from_moments(&moments).is_err());
    }
}
