//! Shared cluster / multiway / panel-HAC primitives.
//!
//! Exact tuple interning (no lossy `u32` packing), Cameron–Gelbach–Miller (2011) subset
//! signs, Bartlett/`L_eff` helpers, and within-unit panel HAC meat.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{HashMap, HashSet};

use crate::error::StatsError;

/// Historical clustering-dimension count. Not enforced: multiway quotes `(2^d − 1) · n`
/// against the execution.
#[deprecated(
    since = "3.1.0",
    note = "no longer enforced: multiway work is quoted against the execution context; removed in 4.0"
)]
pub const MAX_CLUSTER_DIMENSIONS: usize = 20;

/// Historical `(2^d − 1) · n` ceiling. Not enforced: multiway work is quoted against the
/// execution.
#[deprecated(
    since = "3.1.0",
    note = "no longer enforced: multiway work is quoted against the execution context; removed in 4.0"
)]
pub const MAX_MULTIWAY_WORK: u64 = 1 << 32;

/// Row-interning work `(2^d − 1) · n` of a `d`-dimensional multiway meat over `n` rows, or `None`
/// on overflow.
#[must_use]
pub fn multiway_work(d: usize, n: usize) -> Option<u64> {
    let subsets = 1u64.checked_shl(u32::try_from(d).ok()?)?.checked_sub(1)?;
    subsets.checked_mul(u64::try_from(n).ok()?)
}

const MULTIWAY_UNEVALUATED: &str = "multiway clustering inclusion-exclusion of (2^d - 1) * n";

/// Quote `(2^d − 1) · n` against `ctx` and lease the bytes. The subsets are not entered on a miss.
///
/// # Errors
/// The dimension count is not a representable shift, the work overflows, or the quote does not
/// fit the execution.
pub fn admit_multiway(
    d: usize,
    n: usize,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<antecedent_core::execution::AdmissionLease, StatsError> {
    if d == 0 || d >= usize::BITS as usize {
        return Err(StatsError::search(crate::execution_quote::unrepresentable_quote(
            MULTIWAY_UNEVALUATED,
        )));
    }
    let Some(work) = multiway_work(d, n) else {
        return Err(StatsError::search(crate::execution_quote::unrepresentable_quote(
            MULTIWAY_UNEVALUATED,
        )));
    };
    let Some(bytes) = work.checked_mul(8) else {
        return Err(StatsError::search(crate::execution_quote::unrepresentable_quote(
            MULTIWAY_UNEVALUATED,
        )));
    };
    crate::execution_quote::admit_execution_quote(
        ctx,
        work.max(1),
        work,
        bytes,
        MULTIWAY_UNEVALUATED,
    )
    .map_err(StatsError::search)
}

/// Dimensions held inline in a cluster key; more spill to a heap slice.
const INLINE_CLUSTER_LABELS: usize = 4;

/// Exact cluster-label key for up to [`INLINE_CLUSTER_LABELS`] selected dims.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct ClusterTuple {
    labels: [u32; INLINE_CLUSTER_LABELS],
    len: u8,
}

/// Intern selected dimension labels into dense ids `0..G-1`.
///
/// For each row, builds the tuple of labels where `subset_mask` bits are set and
/// assigns a unique dense id via [`HashMap`] with exact key equality (never
/// arithmetic `u32` packing).
///
/// # Errors
///
/// Empty / too many dimensions, bad mask, or length mismatch.
#[allow(
    clippy::needless_range_loop,
    reason = "index-based loop over parallel arrays; the subscript also names the matrix coordinate"
)]
pub fn intern_cluster_tuples(
    dimensions: &[&[u32]],
    subset_mask: usize,
    out_ids: &mut [u32],
) -> Result<usize, StatsError> {
    let d = dimensions.len();
    if d == 0 || d >= usize::BITS as usize {
        return Err(StatsError::Shape {
            message: "cluster tuple interning needs a representable nonempty subset mask",
        });
    }
    if subset_mask == 0 || subset_mask >= (1usize << d) {
        return Err(StatsError::Shape {
            message: "subset_mask must be a nonempty subset of the dimensions",
        });
    }
    let n = out_ids.len();
    for dim in dimensions {
        if dim.len() != n {
            return Err(StatsError::Shape {
                message: "cluster dimension length != out_ids length",
            });
        }
    }

    let mut selected = Vec::with_capacity(d);
    for i in 0..d {
        if (subset_mask & (1usize << i)) != 0 {
            selected.push(i);
        }
    }
    let k = selected.len();

    let mut next = 0u32;
    if k <= INLINE_CLUSTER_LABELS {
        let mut map: HashMap<ClusterTuple, u32> = HashMap::new();
        for r in 0..n {
            let mut labels = [0u32; INLINE_CLUSTER_LABELS];
            for j in 0..k {
                labels[j] = dimensions[selected[j]][r];
            }
            // `k <= 4`, so the narrowing cannot truncate.
            let key = ClusterTuple { labels, len: u8::try_from(k).expect("at most four labels") };
            let id = *map.entry(key).or_insert_with(|| {
                let id = next;
                next = next.saturating_add(1);
                id
            });
            out_ids[r] = id;
        }
    } else {
        // Wide tuples: the key is a heap slice, looked up through a reused scratch row.
        let mut map: HashMap<Box<[u32]>, u32> = HashMap::new();
        let mut scratch = vec![0u32; k];
        for r in 0..n {
            for j in 0..k {
                scratch[j] = dimensions[selected[j]][r];
            }
            let id = if let Some(&id) = map.get(scratch.as_slice()) {
                id
            } else {
                let id = next;
                next = next.saturating_add(1);
                map.insert(scratch.clone().into_boxed_slice(), id);
                id
            };
            out_ids[r] = id;
        }
    }
    Ok(usize::try_from(next).unwrap_or(usize::MAX))
}

/// Sign for Cameron–Gelbach–Miller term: `(-1)^{|S|+1}` → `+1` odd, `-1` even.
#[must_use]
pub(crate) fn multiway_subset_sign(subset_mask: usize) -> f64 {
    if subset_mask.count_ones() % 2 == 1 { 1.0 } else { -1.0 }
}

/// Iterate nonempty subset masks `1..(1<<d)` with CGM signs.
pub fn multiway_subset_masks(d: usize) -> impl Iterator<Item = (usize, f64)> {
    let n_sub = 1usize << d;
    (1..n_sub).map(|mask| (mask, multiway_subset_sign(mask)))
}

/// Effective Newey–West / Bartlett max lag: `min(requested, max_span)`.
///
/// For a single series use `max_span = T - 1`. For panel HAC use
/// `max_g (max t_g − min t_g)`.
#[must_use]
pub fn effective_nw_lag(requested: usize, max_span: usize) -> usize {
    requested.min(max_span)
}

/// Few-cluster reference distribution for a mean or a cluster-robust SE over `clusters`
/// independent clusters: the ratio `t_{G−1}(q) / z(q)` at the two-sided `level`
/// (`q = (1 + level) / 2`).
///
/// A cluster-by-unit (Arellano) variance, or the variance of a mean of `G` iid cluster
/// estimates, has `G − 1` degrees of freedom; `estimate ± z(q) · ratio · se` is then the
/// `t_{G−1}` interval (Cameron & Miller 2015, §VI). `NaN` below two clusters or outside
/// `0 < level < 1`.
#[must_use]
pub fn few_cluster_t_ratio(clusters: usize, level: f64) -> f64 {
    if clusters < 2 || !(level > 0.0 && level < 1.0) {
        return f64::NAN;
    }
    let q = 0.5 * (1.0 + level);
    crate::special::student_t_ppf(q, (clusters - 1) as f64) / crate::special::normal_ppf(q)
}

/// Bartlett kernel weight `1 − ℓ/(L_eff+1)` for lag `ℓ ≥ 1`.
#[must_use]
pub fn bartlett_weight(lag: usize, l_eff: usize) -> f64 {
    if lag == 0 || l_eff == 0 {
        return 0.0;
    }
    1.0 - (lag as f64) / ((l_eff as f64) + 1.0)
}

/// Sum signed inclusion–exclusion terms with FP-tolerant non-positive clamp.
///
/// Clamps a tiny negative result to 0 when `|neg| ≤ 64 ε Σ|term|`; otherwise
/// returns [`StatsError::NonPositiveVariance`].
///
/// # Errors
///
/// Materially negative IE residual.
pub fn combine_inclusion_exclusion(terms: &[f64]) -> Result<f64, StatsError> {
    let sum: f64 = terms.iter().sum();
    if sum >= 0.0 {
        return Ok(sum);
    }
    let abs_sum: f64 = terms.iter().map(|t| t.abs()).sum();
    let tol = 64.0 * f64::EPSILON * abs_sum;
    if (-sum) <= tol {
        Ok(0.0)
    } else {
        Err(StatsError::NonPositiveVariance {
            message: "multiway inclusion-exclusion meat is materially negative",
        })
    }
}

/// Validate panel HAC inputs: equal lengths, finite `u`, unique `(cluster, time)`.
pub(crate) fn validate_panel_hac(
    u: &[f64],
    clusters: &[u32],
    time: &[i64],
) -> Result<usize, StatsError> {
    let n = u.len();
    if clusters.len() != n || time.len() != n {
        return Err(StatsError::Shape { message: "panel HAC u/clusters/time length mismatch" });
    }
    if n == 0 {
        return Err(StatsError::Shape { message: "panel HAC needs at least one row" });
    }
    if u.iter().any(|v| !v.is_finite()) {
        return Err(StatsError::Shape {
            message: "panel HAC requires finite influence/score values",
        });
    }
    let mut seen: HashSet<(u32, i64)> = HashSet::with_capacity(n);
    for i in 0..n {
        if !seen.insert((clusters[i], time[i])) {
            return Err(StatsError::Shape {
                message: "panel HAC requires unique (cluster, time) pairs",
            });
        }
    }
    Ok(n)
}

/// One-way cluster meat `M = Σ_g s_g²` and cluster count `G` for a scalar score sequence,
/// with `s_g = Σ_{i∈g} (values_i − mean)`.
///
/// This is the `p = 1` case of the matrix cluster meat used by
/// [`coefficient_covariance`](crate::coefficient_covariance) with the score demeaned at
/// `mean` (influence-function sequences have `E ψ ≠ 0` and must be demeaned; regression
/// scores already sum to zero and pass `mean = 0`). Finite-sample factors are the caller's.
///
/// # Errors
///
/// Length mismatch.
pub fn cluster_meat_scalar(
    values: &[f64],
    groups: &[u32],
    mean: f64,
) -> Result<(f64, usize), StatsError> {
    let n = values.len();
    if groups.len() != n {
        return Err(StatsError::Shape { message: "cluster meat groups length != values length" });
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| groups[i]);
    let mut meat = 0.0;
    let mut group_count = 0usize;
    let mut idx = 0usize;
    while idx < n {
        let g = groups[order[idx]];
        let mut s = 0.0;
        while idx < n && groups[order[idx]] == g {
            s += values[order[idx]] - mean;
            idx += 1;
        }
        meat += s * s;
        group_count += 1;
    }
    Ok((meat, group_count))
}

/// Newey–West meat `Σ_t d_t² + 2 Σ_{ℓ=1}^{L_eff} w_ℓ Σ_t d_t d_{t−ℓ}` for an already
/// demeaned scalar series, Bartlett weights with `L_eff = min(lag, T − 1)`. Consecutive
/// entries are unit-spaced time. The `p = 1` case of the matrix Newey–West meat.
#[must_use]
pub fn newey_west_meat_scalar(demeaned: &[f64], lag: usize) -> f64 {
    let n = demeaned.len();
    let mut meat: f64 = demeaned.iter().map(|d| d * d).sum();
    let l_eff = effective_nw_lag(lag, n.saturating_sub(1));
    for ell in 1..=l_eff {
        let gamma: f64 = (ell..n).map(|t| demeaned[t] * demeaned[t - ell]).sum();
        meat += 2.0 * bartlett_weight(ell, l_eff) * gamma;
    }
    meat
}

/// Effective panel HAC lag `min(requested, max_g (max t_g − min t_g))` actually used by
/// [`panel_hac_meat_scalar`] / [`panel_hac_meat_matrix`]. A requested lag beyond the panel's
/// widest time span is silently capped there; report this value alongside the requested one.
#[must_use]
#[cfg(test)]
pub(crate) fn panel_effective_lag(clusters: &[u32], time: &[i64], requested: usize) -> usize {
    effective_nw_lag(requested, panel_max_time_span(clusters, time))
}

/// Global panel bandwidth span: `max_g (max t_g − min t_g)`.
fn panel_max_time_span(clusters: &[u32], time: &[i64]) -> usize {
    let mut bounds: HashMap<u32, (i64, i64)> = HashMap::new();
    for (&c, &t) in clusters.iter().zip(time.iter()) {
        bounds
            .entry(c)
            .and_modify(|(lo, hi)| {
                *lo = (*lo).min(t);
                *hi = (*hi).max(t);
            })
            .or_insert((t, t));
    }
    bounds
        .values()
        .map(|&(lo, hi)| usize::try_from(hi.saturating_sub(lo)).unwrap_or(0))
        .max()
        .unwrap_or(0)
}

/// Scalar within-unit panel HAC meat `M` and unit count `G`.
///
/// `demeaned` must already be demeaned (`ψ − ψ̄`). Lag products use explicit
/// integer time labels within each cluster; missing times do not invent
/// adjacencies.
///
/// # Errors
///
/// Shape / uniqueness / finiteness validation failures.
pub fn panel_hac_meat_scalar(
    demeaned: &[f64],
    clusters: &[u32],
    time: &[i64],
    max_lag: usize,
) -> Result<(f64, usize), StatsError> {
    let nrows = validate_panel_hac(demeaned, clusters, time)?;
    let max_span = panel_max_time_span(clusters, time);
    let l_eff = effective_nw_lag(max_lag, max_span);

    let mut order: Vec<usize> = (0..nrows).collect();
    order.sort_by_key(|&row| (clusters[row], time[row]));

    let mut meat = 0.0;
    let mut unit_count = 0usize;
    let mut idx = 0usize;
    while idx < nrows {
        let unit_id = clusters[order[idx]];
        let start = idx;
        while idx < nrows && clusters[order[idx]] == unit_id {
            idx += 1;
        }
        unit_count += 1;
        let rows = &order[start..idx];
        // time → demeaned value (unique by validation).
        let mut by_time: HashMap<i64, f64> = HashMap::with_capacity(rows.len());
        for &row in rows {
            by_time.insert(time[row], demeaned[row]);
            meat += demeaned[row] * demeaned[row];
        }
        for ell in 1..=l_eff {
            let weight = bartlett_weight(ell, l_eff);
            let ell_i = i64::try_from(ell).unwrap_or(i64::MAX);
            for &row in rows {
                // `checked_sub`: a time label near `i64::MIN` has no lagged partner.
                let Some(lag_time) = time[row].checked_sub(ell_i) else {
                    continue;
                };
                if let Some(&lagged) = by_time.get(&lag_time) {
                    meat += 2.0 * weight * demeaned[row] * lagged;
                }
            }
        }
    }
    Ok((meat, unit_count))
}

/// Matrix within-unit panel HAC meat (`ncols×ncols` row-major) and unit count `G`.
///
/// Score row `i` is `residuals[i] * x_i`. Same time-lag rules as
/// [`panel_hac_meat_scalar`].
///
/// # Errors
///
/// Shape / uniqueness validation failures.
pub(crate) fn panel_hac_meat_matrix(
    x_colmajor: &[f64],
    nrows: usize,
    ncols: usize,
    residuals: &[f64],
    clusters: &[u32],
    time: &[i64],
    max_lag: usize,
) -> Result<(Vec<f64>, usize), StatsError> {
    if residuals.len() != nrows {
        return Err(StatsError::Shape { message: "panel HAC residual length != nrows" });
    }
    if x_colmajor.len() < nrows.saturating_mul(ncols) {
        return Err(StatsError::Shape { message: "panel HAC X buffer too short" });
    }
    // Reuse scalar validation on residual finiteness + (c,t) uniqueness.
    let _ = validate_panel_hac(residuals, clusters, time)?;
    let max_span = panel_max_time_span(clusters, time);
    let l_eff = effective_nw_lag(max_lag, max_span);

    let mut scores = vec![0.0; nrows * ncols];
    for row in 0..nrows {
        let residual = residuals[row];
        for col in 0..ncols {
            scores[row * ncols + col] = residual * x_colmajor[col * nrows + row];
        }
    }

    let mut order: Vec<usize> = (0..nrows).collect();
    order.sort_by_key(|&row| (clusters[row], time[row]));

    let mut meat = vec![0.0; ncols * ncols];
    let mut unit_count = 0usize;
    let mut idx = 0usize;
    while idx < nrows {
        let unit_id = clusters[order[idx]];
        let start = idx;
        while idx < nrows && clusters[order[idx]] == unit_id {
            idx += 1;
        }
        unit_count += 1;
        let rows = &order[start..idx];
        let mut by_time: HashMap<i64, usize> = HashMap::with_capacity(rows.len());
        for &row in rows {
            by_time.insert(time[row], row);
            for col_a in 0..ncols {
                for col_b in 0..ncols {
                    meat[col_a * ncols + col_b] +=
                        scores[row * ncols + col_a] * scores[row * ncols + col_b];
                }
            }
        }
        for ell in 1..=l_eff {
            let weight = bartlett_weight(ell, l_eff);
            let ell_i = i64::try_from(ell).unwrap_or(i64::MAX);
            for &row in rows {
                let Some(lag_time) = time[row].checked_sub(ell_i) else {
                    continue;
                };
                let Some(&lag_row) = by_time.get(&lag_time) else {
                    continue;
                };
                for col_a in 0..ncols {
                    for col_b in 0..ncols {
                        let gamma_ab =
                            scores[row * ncols + col_a] * scores[lag_row * ncols + col_b];
                        let gamma_ba =
                            scores[row * ncols + col_b] * scores[lag_row * ncols + col_a];
                        meat[col_a * ncols + col_b] += weight * (gamma_ab + gamma_ba);
                    }
                }
            }
        }
    }
    Ok((meat, unit_count))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_meats_match_closed_form_and_the_matrix_meat() {
        // S = [3, -3, 1] at mean 0 gives sum S^2 = 19, G = 3; at mean 1/4 each cluster of two
        // loses 1/2: S = [2.5, -3.5, 0.5] gives 6.25 + 12.25 + 0.25 = 18.75.
        let v = [1.0, 2.0, -1.0, -2.0, 0.5, 0.5];
        let g = [0u32, 0, 1, 1, 2, 2];
        assert_eq!(cluster_meat_scalar(&v, &g, 0.0).unwrap(), (19.0, 3));
        let (m, count) = cluster_meat_scalar(&v, &g, 0.25).unwrap();
        assert!((m - 18.75).abs() < 1e-14 && count == 3);
        assert!(cluster_meat_scalar(&v, &g[..5], 0.0).is_err());
        // d = [1,2,3], lag 1: 14 + 2 * 1/2 * 8 = 22. A lag beyond T - 1 is capped at 2
        // (weights 2/3, 1/3): 14 + 2 * (2/3 * 8 + 1/3 * 3).
        assert!((newey_west_meat_scalar(&[1.0, 2.0, 3.0], 1) - 22.0).abs() < 1e-14);
        let capped = 14.0 + 2.0 * (2.0 / 3.0 * 8.0 + 1.0 / 3.0 * 3.0);
        assert!((newey_west_meat_scalar(&[1.0, 2.0, 3.0], 9) - capped).abs() < 1e-13);
    }

    #[test]
    fn few_cluster_t_ratio_is_the_t_over_z_critical_value() {
        // t_{2}(0.975) = 4.302653, t_{29}(0.975) = 2.045230, z(0.975) = 1.959964.
        assert!((few_cluster_t_ratio(3, 0.95) - 4.302_653 / 1.959_964).abs() < 1e-5);
        assert!((few_cluster_t_ratio(30, 0.95) - 2.045_230 / 1.959_964).abs() < 1e-5);
        // t_{1}(0.95) = 6.313752, z(0.95) = 1.644854.
        assert!((few_cluster_t_ratio(2, 0.90) - 6.313_752 / 1.644_854).abs() < 1e-5);
        assert!(few_cluster_t_ratio(1, 0.95).is_nan());
        assert!(few_cluster_t_ratio(5, 1.0).is_nan());
        assert!((few_cluster_t_ratio(100_000, 0.95) - 1.0).abs() < 1e-4);
    }

    #[test]
    fn effective_nw_lag_and_bartlett_golden_weights() {
        // L_eff = min(requested, max_span); weights use capped denominator.
        assert_eq!(effective_nw_lag(2, 4), 2);
        assert_eq!(effective_nw_lag(4, 4), 4);
        assert_eq!(effective_nw_lag(10, 4), 4);
        assert_eq!(effective_nw_lag(0, 4), 0);
        assert_eq!(effective_nw_lag(3, 0), 0);

        let l_eff = 4usize;
        assert!((bartlett_weight(1, l_eff) - 0.8).abs() < 1e-15);
        assert!((bartlett_weight(2, l_eff) - 0.6).abs() < 1e-15);
        assert!((bartlett_weight(3, l_eff) - 0.4).abs() < 1e-15);
        assert!((bartlett_weight(4, l_eff) - 0.2).abs() < 1e-15);
        // Oversized requested lag must not change weights once L_eff is capped.
        assert!((bartlett_weight(1, effective_nw_lag(10, 4)) - 0.8).abs() < 1e-15);
        assert!((bartlett_weight(0, l_eff) - 0.0).abs() < 1e-15);
        assert!((bartlett_weight(1, 0) - 0.0).abs() < 1e-15);
    }

    #[test]
    fn intern_distinguishes_packing_collision() {
        // Lossy pack: (1,0) and (0, 1_000_003) both → 1_000_003.
        let dim_a = [1u32, 0];
        let dim_b = [0u32, 1_000_003];
        let dims: [&[u32]; 2] = [&dim_a, &dim_b];
        let mut out = [0u32; 2];
        let groups = intern_cluster_tuples(&dims, 0b11, &mut out).unwrap();
        assert_eq!(groups, 2);
        assert_ne!(out[0], out[1]);
    }

    #[test]
    fn subset_signs_match_cgm() {
        // 3-way: A,B,C +, AB,AC,BC −, ABC +
        assert!((multiway_subset_sign(0b001) - 1.0).abs() < 1e-15);
        assert!((multiway_subset_sign(0b010) - 1.0).abs() < 1e-15);
        assert!((multiway_subset_sign(0b100) - 1.0).abs() < 1e-15);
        assert!((multiway_subset_sign(0b011) + 1.0).abs() < 1e-15);
        assert!((multiway_subset_sign(0b101) + 1.0).abs() < 1e-15);
        assert!((multiway_subset_sign(0b110) + 1.0).abs() < 1e-15);
        assert!((multiway_subset_sign(0b111) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn inclusion_exclusion_clamps_rounding_noise_and_refuses_a_material_negative() {
        // (case, terms, whether the combine is a clamped, near-zero success)
        let cases = [
            ("tiny negative is rounding noise", [1.0, -1.0 + 1e-18], true),
            ("material negative is refused", [1.0, -2.0], false),
        ];
        for (case, terms, clamps) in cases {
            let combined = combine_inclusion_exclusion(&terms);
            if clamps {
                let value = combined.unwrap();
                assert!(value.abs() < 1e-15, "{case}: {value}");
            } else {
                assert!(
                    matches!(combined, Err(StatsError::NonPositiveVariance { .. })),
                    "{case}: {combined:?}"
                );
            }
        }
    }

    #[test]
    fn panel_missing_time_skips_lag() {
        // One unit, times 0 and 2 (gap at 1): lag-1 product must be zero.
        let demeaned = [1.0, -1.0];
        let clusters = [0u32, 0];
        let time = [0i64, 2];
        let (meat0, units) = panel_hac_meat_scalar(&demeaned, &clusters, &time, 0).unwrap();
        assert_eq!(units, 1);
        assert!((meat0 - 2.0).abs() < 1e-12);
        let (meat1, _) = panel_hac_meat_scalar(&demeaned, &clusters, &time, 1).unwrap();
        // L_eff = min(1, 2-0) = 1, but (t=2,t-1=1) missing → no lag term.
        assert!((meat1 - 2.0).abs() < 1e-12);
    }

    #[test]
    fn panel_relabel_and_permute_units_invariant() {
        let demeaned = [1.0, -0.5, 0.25, 0.5, -0.5, 0.5];
        let clusters = [10u32, 10, 10, 20, 20, 20];
        let time = [0i64, 1, 2, 0, 1, 2];
        let (meat0, units) = panel_hac_meat_scalar(&demeaned, &clusters, &time, 2).unwrap();
        assert_eq!(units, 2);

        // Relabel clusters.
        let clusters_relabel = [3u32, 3, 3, 7, 7, 7];
        let (meat_relabel, _) =
            panel_hac_meat_scalar(&demeaned, &clusters_relabel, &time, 2).unwrap();
        assert!((meat0 - meat_relabel).abs() < 1e-12);

        // Swap complete units in row order.
        let demeaned_swap = [0.5, -0.5, 0.5, 1.0, -0.5, 0.25];
        let clusters_swap = [20u32, 20, 20, 10, 10, 10];
        let (meat_swap, _) =
            panel_hac_meat_scalar(&demeaned_swap, &clusters_swap, &time, 2).unwrap();
        assert!((meat0 - meat_swap).abs() < 1e-12);

        // Global row shuffle with explicit (c,t).
        let perm = [5usize, 2, 0, 4, 1, 3];
        let demeaned_perm: Vec<f64> = perm.iter().map(|&i| demeaned[i]).collect();
        let clusters_perm: Vec<u32> = perm.iter().map(|&i| clusters[i]).collect();
        let time_perm: Vec<i64> = perm.iter().map(|&i| time[i]).collect();
        let (meat_perm, _) =
            panel_hac_meat_scalar(&demeaned_perm, &clusters_perm, &time_perm, 2).unwrap();
        assert!((meat0 - meat_perm).abs() < 1e-12);
    }

    #[test]
    fn panel_ar1_matches_direct_reference() {
        // One unit, consecutive times, AR structure in demeaned values.
        let demeaned = [1.0, 0.5, 0.25, 0.125];
        let clusters = [0u32; 4];
        let time = [0i64, 1, 2, 3];
        let lag = 2usize;
        let (meat, units) = panel_hac_meat_scalar(&demeaned, &clusters, &time, lag).unwrap();
        assert_eq!(units, 1);
        // Direct: γ0 + 2 k1 γ1 + 2 k2 γ2 with L_eff=2.
        let l_eff = 2usize;
        let mut reference = 0.0;
        for &value in &demeaned {
            reference += value * value;
        }
        for ell in 1..=l_eff {
            let weight = bartlett_weight(ell, l_eff);
            let mut gamma = 0.0;
            for t_idx in ell..demeaned.len() {
                gamma += demeaned[t_idx] * demeaned[t_idx - ell];
            }
            reference += 2.0 * weight * gamma;
        }
        assert!((meat - reference).abs() < 1e-12);
    }

    #[test]
    fn three_way_cgm_seven_signed_terms() {
        // Tiny 3-way fixture; verify IE equals hand-built signed one-way meats.
        let psi = [1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 1.5, -1.5];
        let dim_a = [0u32, 0, 0, 0, 1, 1, 1, 1];
        let dim_b = [0u32, 0, 1, 1, 0, 0, 1, 1];
        let dim_c = [0u32, 1, 0, 1, 0, 1, 0, 1];
        let dims: [&[u32]; 3] = [&dim_a, &dim_b, &dim_c];
        let psi_mean: f64 = psi.iter().sum::<f64>() / psi.len() as f64;
        let mut combined = [0u32; 8];
        let mut terms = Vec::new();
        for (mask, sign) in multiway_subset_masks(3) {
            let groups = intern_cluster_tuples(&dims, mask, &mut combined).unwrap();
            assert!(groups >= 2);
            // Cluster meat with Arellano c_G.
            let mut order: Vec<usize> = (0..8).collect();
            order.sort_by_key(|&row| combined[row]);
            let mut sum_sq = 0.0;
            let mut group_count = 0usize;
            let mut idx = 0usize;
            while idx < 8 {
                let group_id = combined[order[idx]];
                let mut score = 0.0;
                while idx < 8 && combined[order[idx]] == group_id {
                    score += psi[order[idx]] - psi_mean;
                    idx += 1;
                }
                sum_sq += score * score;
                group_count += 1;
            }
            let correction = group_count as f64 / (group_count as f64 - 1.0);
            terms.push(sign * correction * sum_sq);
        }
        assert_eq!(terms.len(), 7);
        let ie_meat = combine_inclusion_exclusion(&terms).unwrap();
        assert!(ie_meat >= 0.0);
        // Permuting dimensions must leave the IE meat unchanged.
        let dims_perm: [&[u32]; 3] = [&dim_c, &dim_a, &dim_b];
        let mut terms_perm = Vec::new();
        for (mask, sign) in multiway_subset_masks(3) {
            let _ = intern_cluster_tuples(&dims_perm, mask, &mut combined).unwrap();
            let mut order: Vec<usize> = (0..8).collect();
            order.sort_by_key(|&row| combined[row]);
            let mut sum_sq = 0.0;
            let mut group_count = 0usize;
            let mut idx = 0usize;
            while idx < 8 {
                let group_id = combined[order[idx]];
                let mut score = 0.0;
                while idx < 8 && combined[order[idx]] == group_id {
                    score += psi[order[idx]] - psi_mean;
                    idx += 1;
                }
                sum_sq += score * score;
                group_count += 1;
            }
            let correction = group_count as f64 / (group_count as f64 - 1.0);
            terms_perm.push(sign * correction * sum_sq);
        }
        let ie_meat_perm = combine_inclusion_exclusion(&terms_perm).unwrap();
        assert!((ie_meat - ie_meat_perm).abs() < 1e-10);
    }

    #[test]
    fn wide_tuples_are_interned_exactly_beyond_four_dimensions() {
        let a: Vec<u32> = vec![0, 0, 1, 1, 0];
        let b: Vec<u32> = vec![0, 1, 0, 1, 0];
        let c: Vec<u32> = vec![0, 0, 0, 0, 0];
        let d: Vec<u32> = vec![1, 1, 1, 1, 1];
        let e: Vec<u32> = vec![2, 2, 2, 2, 2];
        let dims: [&[u32]; 5] = [&a, &b, &c, &d, &e];
        let mut ids = vec![0u32; 5];
        let groups = intern_cluster_tuples(&dims, 0b11111, &mut ids).unwrap();
        // Rows 0 and 4 share the tuple (0, 0, 0, 1, 2); the other three are distinct.
        assert_eq!(groups, 4);
        assert_eq!(ids[0], ids[4]);
        assert_ne!(ids[1], ids[2]);
        assert_eq!(multiway_work(5, 100), Some(31 * 100));
        assert!(multiway_work(70, 1).is_none());
    }
}
