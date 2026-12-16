//! Partial-correlation kernels.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::numeric::CompensatedSum;

/// Compensated column mean. A non-finite entry makes the mean non-finite, which every caller
/// already turns into a refusal through [`constant_column`], so the fallback that
/// `crate::numeric::mean` applies to infinities is not needed here.
fn column_mean(values: &[f64]) -> f64 {
    CompensatedSum::of(values.iter().copied()) / values.len() as f64
}

fn paired_means(x: &[f64], y: &[f64]) -> [f64; 2] {
    debug_assert_eq!(x.len(), y.len());
    CompensatedSum::parallel_totals(x.iter().zip(y).map(|(&a, &b)| [a, b]))
        .map(|sum| sum / x.len() as f64)
}

/// Gram, coefficient and residual buffers of one solve.
#[derive(Clone, Debug, Default)]
struct SolveScratch {
    /// `XtX` / Gram (`p^2`).
    gram: Vec<f64>,
    /// The Gram as formed, kept because the elimination overwrites `gram` and a refinement
    /// step solves against the same matrix again (`p^2`).
    gram_formed: Vec<f64>,
    /// Coefficients of X then Y (`2p`).
    beta: Vec<f64>,
    /// Refinement corrections of X then Y (`2p`).
    correction: Vec<f64>,
    /// Residual of X.
    rx: Vec<f64>,
    /// Residual of Y.
    ry: Vec<f64>,
}

/// Smallest Gram pivot (relative to the unit diagonal) above which the normal-equation
/// solution is already accurate to rounding and no refinement is run.
///
/// The Gram of unit-scaled columns squares the design's condition number, so a pivot `q`
/// costs roughly `eps / q` of relative accuracy in the coefficients. Below this threshold
/// (about 1e-4, i.e. a conditioning column explained to 99.99% by the others) one
/// corrected-semi-normal-equations step recovers the digits the Gram lost. The decision
/// depends on the Gram alone, so the lone and shared-batch paths always agree on it.
const REFINE_PIVOT: f64 = 1e-4;

impl SolveScratch {
    fn prepare(&mut self, n: usize, ncols: usize) {
        let need_gram = ncols.saturating_mul(ncols);
        if self.gram.len() < need_gram {
            self.gram.resize(need_gram, 0.0);
        }
        if self.gram_formed.len() < need_gram {
            self.gram_formed.resize(need_gram, 0.0);
        }
        if self.beta.len() < 2 * ncols {
            self.beta.resize(2 * ncols, 0.0);
        }
        if self.correction.len() < 2 * ncols {
            self.correction.resize(2 * ncols, 0.0);
        }
        if self.rx.len() < n {
            self.rx.resize(n, 0.0);
        }
        if self.ry.len() < n {
            self.ry.resize(n, 0.0);
        }
    }

    /// Solve the normal equations for X and Y (Gram and `X'x`, `X'y` already stored in
    /// `gram` and `beta`) and leave the residuals of both targets in `rx` and `ry`.
    ///
    /// When the elimination reports a small pivot, one step of corrected semi-normal
    /// equations is applied: the residual is formed from the design itself, not the Gram,
    /// and the correction `G d = Z'r` is solved against the same factorized matrix. That
    /// removes the squared-conditioning error of the Gram solve while the Gram stays shared
    /// across a batch. `false` when the Gram is singular under the pivot policy.
    fn solve<'a>(
        &mut self,
        cols: &(impl ExactSizeIterator<Item = &'a [f64]> + Clone),
        targets: [(&[f64], f64); 2],
    ) -> bool {
        let n = targets[0].0.len();
        let ncols = cols.len();
        let nn = ncols * ncols;
        self.gram_formed[..nn].copy_from_slice(&self.gram[..nn]);
        let Some(pivot) = solve_inplace(&mut self.gram[..nn], &mut self.beta[..2 * ncols], ncols)
        else {
            return false;
        };
        residual_pair(targets, cols, &self.beta[..2 * ncols], &mut self.rx[..n], &mut self.ry[..n]);
        if pivot >= REFINE_PIVOT {
            return true;
        }
        for (c, col) in cols.clone().enumerate() {
            self.correction[c] = dot(col, &self.rx[..n]);
            self.correction[ncols + c] = dot(col, &self.ry[..n]);
        }
        self.gram[..nn].copy_from_slice(&self.gram_formed[..nn]);
        if solve_inplace(&mut self.gram[..nn], &mut self.correction[..2 * ncols], ncols).is_none() {
            return false;
        }
        for (b, d) in self.beta[..2 * ncols].iter_mut().zip(&self.correction[..2 * ncols]) {
            *b += d;
        }
        residual_pair(targets, cols, &self.beta[..2 * ncols], &mut self.rx[..n], &mut self.ry[..n]);
        true
    }
}

/// Scratch for residualization and Pearson correlation.
///
/// `design` stays public so a caller can check that a batch reused the same
/// allocation. The Gram, coefficients, and residuals are crate-private.
#[derive(Clone, Debug, Default)]
pub struct ParCorrWorkspace {
    /// Design matrix column-major `[Z…]` (`n * p`). Every column is centered and scaled
    /// to unit sum of squares, which is the implicit intercept: X and Y are residualized
    /// on `[1, Z…]` in a scale-free basis. A constant or collinear column is a refusal,
    /// not a ridge.
    pub design: Vec<f64>,
    scratch: SolveScratch,
    column_offsets: Vec<usize>,
    capacity_n: usize,
    capacity_p: usize,
}

impl ParCorrWorkspace {
    /// Ensure capacity for `n` rows and `p` covariates (no intercept column).
    pub fn prepare(&mut self, n: usize, p: usize) {
        let ncols = p.max(1);
        let need_design = n.saturating_mul(ncols);
        if self.design.len() < need_design {
            self.design.resize(need_design, 0.0);
        }
        self.scratch.prepare(n, ncols);
        self.capacity_n = self.capacity_n.max(n);
        self.capacity_p = self.capacity_p.max(p);
    }

    /// Retained row capacity.
    #[must_use]
    pub const fn capacity_n(&self) -> usize {
        self.capacity_n
    }

    /// Retained covariate capacity.
    #[must_use]
    pub const fn capacity_p(&self) -> usize {
        self.capacity_p
    }
}

/// One batch query: column indexes into a shared column list.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ParCorrQuery {
    /// Index of X column.
    pub x: usize,
    /// Index of Y column.
    pub y: usize,
    /// Start index into a shared flat conditioning-index buffer.
    pub z_start: usize,
    /// Number of conditioning columns.
    pub z_len: usize,
}

/// Pearson correlation of two equal-length slices (population formula).
///
/// `None` for fewer than two points, a non-finite column, or an effectively
/// constant column (see `constant_column`).
#[must_use]
fn pearson(x: &[f64], y: &[f64]) -> Option<f64> {
    pearson_floored(x, y, None)
}

/// [`pearson`] with optional explicit constant-column floors on the centered sums of
/// squares of `x` and `y`. `None` judges each column against its own magnitude.
fn pearson_floored(x: &[f64], y: &[f64], floors: Option<(f64, f64)>) -> Option<f64> {
    debug_assert_eq!(x.len(), y.len());
    let n = x.len();
    if n < 2 {
        return None;
    }
    let nf = n as f64;
    let [mx, my] = paired_means(x, y);
    let [cxx, cyy, cxy] = CompensatedSum::parallel_totals(x.iter().zip(y).map(|(&a, &b)| {
        let dx = a - mx;
        let dy = b - my;
        [dx * dx, dy * dy, dx * dy]
    }));
    // When the mean is close to the precision of the observations, subtract an
    // observed origin before computing it. This retains fractional centered means
    // that cannot be represented at the original offset.
    if floors.is_none() {
        let translate = |v: &[f64], mean: f64, css: f64| {
            // A zero origin cannot improve centering. If the squares
            // underflow, fall through to scaling instead of recurring forever.
            (v[0] != 0.0
                && mean.is_finite()
                && css.is_finite()
                && mean.abs() * 2f64.powi(-40) > (css / nf).sqrt())
            .then(|| v.iter().map(|value| value - v[0]).collect::<Vec<_>>())
        };
        let xs = translate(x, mx, cxx);
        let ys = translate(y, my, cyy);
        if xs.is_some() || ys.is_some() {
            return pearson(xs.as_deref().unwrap_or(x), ys.as_deref().unwrap_or(y));
        }
    }
    if floors.is_none() && (!cxx.is_normal() || !cyy.is_normal()) {
        let x_scaled = rescale_extreme_column(x);
        let y_scaled = rescale_extreme_column(y);
        if x_scaled.is_some() || y_scaled.is_some() {
            return pearson(x_scaled.as_deref().unwrap_or(x), y_scaled.as_deref().unwrap_or(y));
        }
    }
    let (floor_x, floor_y) = floors.unwrap_or((raw_floor(mx, nf), raw_floor(my, nf)));
    if constant_column(cxx, floor_x) || constant_column(cyy, floor_y) {
        return None;
    }
    let product = cxx * cyy;
    let r = if product.is_normal() { cxy / product.sqrt() } else { cxy / cxx.sqrt() / cyy.sqrt() };
    r.is_finite().then_some(r)
}

fn rescale_extreme_column(values: &[f64]) -> Option<Vec<f64>> {
    if values.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let magnitude = values.iter().map(|value| value.abs()).fold(0.0, f64::max);
    (magnitude > 0.0 && !(1e-130..=1e130).contains(&magnitude))
        .then(|| values.iter().map(|value| value / magnitude).collect())
}

/// Centered sum of squares below which a residual is rounding noise, as a fraction of
/// the raw column's own centered sum of squares (a relative sd of `1e-10`).
const RESIDUAL_REL_TOL: f64 = 1e-10;

/// Floor for a raw column: its centered sum of squares must exceed what representing
/// the mean alone can leave behind (`n * (eps * mean)^2`). Purely relative, so the
/// verdict does not depend on the data's units.
fn raw_floor(mean: f64, nf: f64) -> f64 {
    nf * (f64::EPSILON * mean).powi(2)
}

/// Floor for the residual of `raw` after regression on Z: relative to the *raw*
/// column's centered sum of squares, because the residual's own mean is ~0 and says
/// nothing about the scale the rounding noise lives at. A raw column that is itself
/// constant or non-finite has no variation to explain: any residual is noise.
fn residual_floor(raw: &[f64], mean: f64) -> f64 {
    let nf = raw.len() as f64;
    let css = CompensatedSum::of(raw.iter().map(|v| (v - mean) * (v - mean)));
    if constant_column(css, raw_floor(mean, nf)) {
        f64::INFINITY
    } else {
        RESIDUAL_REL_TOL * RESIDUAL_REL_TOL * css
    }
}

/// Effectively-constant test on a centered sum of squares. Also true for a non-finite
/// sum, so callers that must tell noise from NaN check finiteness separately.
fn constant_column(css: f64, floor: f64) -> bool {
    !(css.is_finite() && css > floor)
}

/// Center each conditioning column and scale it to unit sum of squares.
///
/// Singularity is then a property of the correlation Gram, not of the column units.
/// A constant or non-finite column returns `false` so the caller refuses the test
/// instead of ridge-shrinking that column toward zero.
fn build_design(z_cols: &[&[f64]], n: usize, design: &mut [f64]) -> bool {
    // A lone query has no scaled-column cache. Process adjacent
    // columns together while preserving order within each reduction.
    let mut pairs = z_cols.chunks_exact(2);
    for (p, pair) in pairs.by_ref().enumerate() {
        let (a, b) = design[2 * p * n..(2 * p + 2) * n].split_at_mut(n);
        let [ma, mb] = paired_means(pair[0], pair[1]);
        for i in 0..n {
            a[i] = pair[0][i] - ma;
            b[i] = pair[1][i] - mb;
        }
        let [aa, bb] =
            CompensatedSum::parallel_totals(a.iter().zip(b.iter()).map(|(&x, &y)| [x * x, y * y]));
        for (raw, out, mean, css) in [(pair[0], a, ma, aa), (pair[1], b, mb, bb)] {
            if !css.is_normal() {
                if !scale_column(raw, n, out) {
                    return false;
                }
            } else {
                if constant_column(css, raw_floor(mean, n as f64)) {
                    return false;
                }
                let scale = css.sqrt();
                for v in out {
                    *v /= scale;
                }
            }
        }
    }
    if let [z] = pairs.remainder() {
        return scale_column(z, n, &mut design[(z_cols.len() - 1) * n..]);
    }
    true
}

/// One column of [`build_design`]: centered and scaled to unit sum of squares into `out`.
fn scale_column(z: &[f64], n: usize, out: &mut [f64]) -> bool {
    let nf = n as f64;
    let values = &z[..n];
    let [sum] = CompensatedSum::parallel_totals(values.iter().map(|&v| [v]));
    // Non-finite input always produces a non-finite compensated sum.
    // A finite column can also overflow here, so retain its rescaling path.
    if !sum.is_finite() && values.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let mean = sum / nf;
    for (slot, &value) in out.iter_mut().zip(values) {
        *slot = value - mean;
    }
    let [css] = CompensatedSum::parallel_totals(out[..n].iter().map(|d| [d * d]));
    if !css.is_normal()
        && let Some(scaled) = rescale_extreme_column(&z[..n])
    {
        return scale_column(&scaled, n, out);
    }
    if constant_column(css, raw_floor(mean, nf)) {
        return false;
    }
    let scale = css.sqrt();
    for v in out.iter_mut().take(n) {
        *v /= scale;
    }
    true
}

/// Number of independent accumulators in the canonical dot product.
const DOT_LANES: usize = 4;

/// Sum of `term(0) .. term(len)` over [`DOT_LANES`] independent accumulators.
///
/// Element `i` goes to lane `i % DOT_LANES`; the lanes are combined as
/// `(l0 + l1) + (l2 + l3)` and the remaining `len % DOT_LANES` elements are then added
/// in index order. Independent accumulators break the serial add dependency so the loop
/// pipelines and vectorises, and this fixed order is the one reduction every Gram entry,
/// target product and refinement product uses, so the lone and shared-batch paths stay
/// bit-identical.
#[allow(
    clippy::inline_always,
    reason = "Inlining enables the measured fixed-order vectorized reduction."
)]
#[inline(always)]
fn lane_sum(len: usize, term: impl Fn(usize) -> f64) -> f64 {
    let blocks = len / DOT_LANES;
    let mut lanes = [0.0_f64; DOT_LANES];
    for b in 0..blocks {
        let base = b * DOT_LANES;
        for (k, lane) in lanes.iter_mut().enumerate() {
            *lane += term(base + k);
        }
    }
    let mut acc = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for i in blocks * DOT_LANES..len {
        acc += term(i);
    }
    acc
}

/// Canonical dot product of two equal-length slices (see [`lane_sum`]).
fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    lane_sum(a.len().min(b.len()), |i| a[i] * b[i])
}

fn form_gram(design: &[f64], n: usize, ncols: usize, gram: &mut [f64]) {
    gram.fill(0.0);
    for c1 in 0..ncols {
        let a = &design[c1 * n..(c1 + 1) * n];
        for c2 in c1..ncols {
            let acc = dot(a, &design[c2 * n..(c2 + 1) * n]);
            gram[c1 * ncols + c2] = acc;
            gram[c2 * ncols + c1] = acc;
        }
    }
}

fn form_xty(design: &[f64], y: &[f64], y_mean: f64, ncols: usize, out: &mut [f64]) {
    let n = y.len();
    for c in 0..ncols {
        let col = &design[c * n..(c + 1) * n];
        out[c] = centered_dot(col, y, y_mean);
    }
}

fn centered_dot(col: &[f64], y: &[f64], y_mean: f64) -> f64 {
    lane_sum(col.len().min(y.len()), |r| col[r] * (y[r] - y_mean))
}

/// Gauss–Jordan with partial pivoting on the two right-hand sides (X then Y) stored back
/// to back (`ncols` each). Columns are already unit-scaled, so the pivot floor is relative
/// to a correlation Gram (diagonals are 1) and a mixed-scale conditioning column is not
/// declared singular.
///
/// Pivoting and the row operations depend on the Gram alone, so each right-hand side
/// sees exactly the operations a solve of that vector by itself would apply, and one
/// elimination serving X and Y returns bit-identical coefficients to two. A Cholesky
/// factorization would not: it rounds differently and its pivot floor (`64 eps`) is a
/// different refusal contract.
///
/// The diagonal is already 1, so [`crate::gram::symmetric_scales`] would be the
/// identity. The pivot floor is [`crate::gram::EQUILIBRATED_PIVOT_FLOOR`] times
/// that diagonal: the same predicate [`crate::gram::invert_square`] applies
/// after equilibration. Returns the smallest accepted pivot, `None` when singular.
fn solve_inplace(gram: &mut [f64], rhs: &mut [f64], ncols: usize) -> Option<f64> {
    crate::gram::gauss_jordan_solve_with_pivot(gram, rhs, ncols, 2)
}

// A shared conditioning slice feeds both predictions. Each target
// retains its own sequence of multiply, add and final subtraction.
fn residual_pair<'a>(
    targets: [(&[f64], f64); 2],
    cols: &(impl Iterator<Item = &'a [f64]> + Clone),
    beta: &[f64],
    rx: &mut [f64],
    ry: &mut [f64],
) {
    let [(x, mx), (y, my)] = targets;
    let width = beta.len() / 2;
    rx.fill(0.0);
    ry.fill(0.0);
    let mut columns = cols.clone();
    for c in (0..width).step_by(2) {
        let Some(first) = columns.next() else { break };
        let (ax, ay) = (beta[c], beta[c + width]);
        if let Some(second) = columns.next() {
            let (bx, by) = (beta[c + 1], beta[c + 1 + width]);
            for ((u, v), (&a, &b)) in rx.iter_mut().zip(ry.iter_mut()).zip(first.iter().zip(second))
            {
                *u = (*u + a * ax) + b * bx;
                *v = (*v + a * ay) + b * by;
            }
        } else {
            for ((u, v), &a) in rx.iter_mut().zip(ry.iter_mut()).zip(first) {
                *u += a * ax;
                *v += a * ay;
            }
        }
    }
    for (r, &v) in rx.iter_mut().zip(x) {
        *r = (v - mx) - *r;
    }
    for (r, &v) in ry.iter_mut().zip(y) {
        *r = (v - my) - *r;
    }
}

/// Partial correlation of X and Y given the Z columns: the design and its Gram are formed
/// once and a single elimination yields both coefficient vectors.
///
/// `empty_z` is the plain Pearson kernel used when there is nothing to condition on, and
/// `corr` the floored one applied to the residuals.
fn partial_correlation_impl(
    x: &[f64],
    y: &[f64],
    z_cols: &[&[f64]],
    workspace: &mut ParCorrWorkspace,
    empty_z: fn(&[f64], &[f64]) -> Option<f64>,
    corr: FlooredPearson,
) -> Option<f64> {
    if x.len() != y.len() || x.len() < 3 {
        return None;
    }
    let n = x.len();
    if z_cols.is_empty() {
        return empty_z(x, y);
    }
    for col in z_cols {
        if col.len() != n {
            return None;
        }
    }
    workspace.prepare(n, z_cols.len());
    let ncols = z_cols.len();
    let design = &mut workspace.design[..n * ncols];
    if !build_design(z_cols, n, design) {
        return None;
    }
    let scratch = &mut workspace.scratch;
    form_gram(design, n, ncols, &mut scratch.gram[..ncols * ncols]);
    let [mx, my] = paired_means(x, y);
    let floors = (residual_floor(x, mx), residual_floor(y, my));
    let x_scaled = (!floors.0.is_normal()).then(|| rescale_extreme_column(x)).flatten();
    let y_scaled = (!floors.1.is_normal()).then(|| rescale_extreme_column(y)).flatten();
    let (x, mx, floor_x) = x_scaled.as_deref().map_or((x, mx, floors.0), |scaled| {
        let mean = column_mean(scaled);
        (scaled, mean, residual_floor(scaled, mean))
    });
    let (y, my, floor_y) = y_scaled.as_deref().map_or((y, my, floors.1), |scaled| {
        let mean = column_mean(scaled);
        (scaled, mean, residual_floor(scaled, mean))
    });
    form_xty(design, x, mx, ncols, &mut scratch.beta[..ncols]);
    form_xty(design, y, my, ncols, &mut scratch.beta[ncols..2 * ncols]);
    if !scratch.solve(&design.chunks_exact(n), [(x, mx), (y, my)]) {
        return None;
    }
    pearson_after_residualize(&scratch.rx[..n], &scratch.ry[..n], (floor_x, floor_y), corr)
}

/// A Pearson kernel taking optional per-column constant-column floors.
type FlooredPearson = fn(&[f64], &[f64], Option<(f64, f64)>) -> Option<f64>;

/// Pearson on residuals, restoring `Some(0.0)` only for finite constant residuals.
///
/// `constant_column` returns true for both non-finite css and a finite near-zero css,
/// so a bare `pearson(..).or(Some(0.0))` would turn NaN input into false independence.
/// Residuals are judged against the raw columns' scale (see [`residual_floor`]).
fn pearson_after_residualize(
    rx: &[f64],
    ry: &[f64],
    floors: (f64, f64),
    corr: FlooredPearson,
) -> Option<f64> {
    match corr(rx, ry, Some(floors)) {
        Some(r) => Some(r),
        // A raw column with no variation has no correlation with anything: undefined, not
        // independent. Only a residual that Z explains away is trivially independent.
        None if !(floors.0.is_finite() && floors.1.is_finite()) => None,
        None if rx.iter().chain(ry.iter()).all(|v| v.is_finite()) => Some(0.0),
        None => None,
    }
}

/// Same reduction as [`pearson`].
///
/// A chunked accumulator was kept here so the portable path could vectorise.
/// The partial sums are a different addition order from [`pearson`], so the two
/// paths disagreed in the last bits and neither was benchmarked as a replacement
/// for the other. One reduction is canonical.
fn pearson_fused(x: &[f64], y: &[f64]) -> Option<f64> {
    pearson(x, y)
}

fn pearson_fused_floored(x: &[f64], y: &[f64], floors: Option<(f64, f64)>) -> Option<f64> {
    pearson_floored(x, y, floors)
}

/// Cap on the retained scaled conditioning columns of one batch (`f64` count, 128 MiB).
const SHARED_POOL_LIMIT: usize = 1 << 24;

/// Where a conditioning column's scaled copy lives in the pool.
#[derive(Clone, Copy)]
enum ColumnSlot {
    Unseen,
    /// Constant, non-finite or otherwise refused by [`scale_column`].
    Refused,
    At(usize),
}

/// Largest number of dense cache cells (`Option<f64>`, 16 bytes each) a [`PairCache`] holds
/// before it falls back to a sparse map keyed by the pair actually requested.
const DENSE_CACHE_CELLS: usize = 1 << 16;

/// Memo of one `f64` per ordered `(row, col)` column pair of a batch.
///
/// Dense and indexed directly when the `rows * cols` grid fits [`DENSE_CACHE_CELLS`]; sparse
/// otherwise, because a batch over very many columns usually touches only a few pairs. The
/// stored values are produced by the same loops either way, so the choice never changes a result.
enum PairCache {
    Dense { cols: usize, cells: Vec<Option<f64>> },
    Sparse(HashMap<(usize, usize), f64>),
}

impl PairCache {
    fn new(rows: usize, cols: usize) -> Self {
        match rows.checked_mul(cols) {
            Some(cells) if cells <= DENSE_CACHE_CELLS => {
                Self::Dense { cols, cells: vec![None; cells] }
            }
            _ => Self::Sparse(HashMap::new()),
        }
    }

    fn get(&self, key: (usize, usize)) -> Option<f64> {
        match self {
            Self::Dense { cols, cells } => cells[key.0 * cols + key.1],
            Self::Sparse(map) => map.get(&key).copied(),
        }
    }

    fn insert(&mut self, key: (usize, usize), value: f64) {
        match self {
            Self::Dense { cols, cells } => cells[key.0 * *cols + key.1] = Some(value),
            Self::Sparse(map) => {
                map.insert(key, value);
            }
        }
    }
}

/// Outcome of answering a query from [`SharedDesign`].
enum Served {
    Answer(Option<f64>),
    /// The pool is full or the shapes are unusual; answer with the lone kernel.
    Lone,
}

/// Lazily reuse the exact partial-correlation products across batches over one
/// immutable frame. Cells initialize independently so concurrent targets need no
/// shared solve scratch and only synchronize when they ask for the same product.
#[doc(hidden)]
pub struct FrameParCorr<'a> {
    columns: Vec<&'a [f64]>,
    scaled: Vec<OnceLock<Option<Vec<f64>>>>,
    gram: Vec<OnceLock<f64>>,
    target_dot: Vec<OnceLock<f64>>,
    means: Vec<OnceLock<f64>>,
    floors: Vec<OnceLock<f64>>,
}

impl<'a> FrameParCorr<'a> {
    /// Maximum retained storage, including columns scaled lazily. Returns
    /// `None` if the frame is too large for the shared dense cache.
    #[must_use]
    pub fn cache_bytes(rows: usize, columns: usize) -> Option<usize> {
        const MAX_BYTES: usize = 8 * 1024 * 1024;
        let cells = columns.checked_mul(columns)?;
        if rows < 3 || columns == 0 || cells > DENSE_CACHE_CELLS {
            return None;
        }
        let scaled = rows.checked_mul(columns)?.checked_mul(size_of::<f64>())?;
        let by_column = size_of::<&[f64]>()
            + size_of::<OnceLock<Option<Vec<f64>>>>()
            + 2 * size_of::<OnceLock<f64>>();
        let bytes =
            scaled.checked_add(cells * 2 * size_of::<OnceLock<f64>>() + columns * by_column)?;
        (bytes <= MAX_BYTES).then_some(bytes)
    }

    /// Build a session for equal-length borrowed columns within the cache cap.
    #[must_use]
    pub fn new(columns: Vec<&'a [f64]>) -> Option<Self> {
        let rows = columns.first()?.len();
        let ncols = columns.len();
        Self::cache_bytes(rows, ncols)?;
        if columns.iter().any(|column| column.len() != rows) {
            return None;
        }
        let float_cells = |n| std::iter::repeat_with(OnceLock::new).take(n).collect::<Vec<_>>();
        Some(Self {
            columns,
            scaled: std::iter::repeat_with(OnceLock::new).take(ncols).collect(),
            gram: float_cells(ncols * ncols),
            target_dot: float_cells(ncols * ncols),
            means: float_cells(ncols),
            floors: float_cells(ncols),
        })
    }

    /// The immutable columns this session caches.
    #[must_use]
    pub fn columns(&self) -> &[&[f64]] {
        &self.columns
    }

    /// Answer queries over this frame with the ordinary batch reduction.
    ///
    /// # Errors
    /// An invalid query or output shape.
    pub fn batch(
        &self,
        queries: &[ParCorrQuery],
        z_flat: &[usize],
        out: &mut [Option<f64>],
        workspace: &mut ParCorrWorkspace,
        mode: ParCorrMode,
    ) -> Result<(), crate::view::ViewError> {
        partial_correlation_batch_impl(
            &self.columns,
            queries,
            z_flat,
            out,
            workspace,
            mode,
            Some(self),
        )
    }

    fn scaled(&self, index: usize) -> Option<&[f64]> {
        self.scaled[index]
            .get_or_init(|| {
                let col = self.columns[index];
                let mut values = vec![0.0; col.len()];
                scale_column(col, col.len(), &mut values).then_some(values)
            })
            .as_deref()
    }

    fn pair_index(&self, (first, second): (usize, usize)) -> usize {
        first * self.columns.len() + second
    }
}

/// What the queries of one batch share: scaled conditioning columns, their pairwise
/// Gram entries and their products with the X/Y targets.
///
/// Each stored value is produced by the loop a lone query would run on the same column
/// data, so a query answered from here is bit-identical to one answered alone.
struct SharedDesign<'a> {
    n: usize,
    frame: Option<&'a FrameParCorr<'a>>,
    pool: Vec<f64>,
    slot: Vec<ColumnSlot>,
    gram_pair: PairCache,
    target_dot: PairCache,
    target_mean: Vec<Option<f64>>,
    target_floor: Vec<Option<f64>>,
}

impl<'a> SharedDesign<'a> {
    fn new(n: usize, columns: usize, frame: Option<&'a FrameParCorr<'a>>) -> Self {
        let local = if frame.is_none() { columns } else { 0 };
        Self {
            n,
            frame,
            pool: Vec::new(),
            slot: vec![ColumnSlot::Unseen; local],
            gram_pair: PairCache::new(local, local),
            target_dot: PairCache::new(local, local),
            target_mean: vec![None; local],
            target_floor: vec![None; local],
        }
    }

    /// Scaled copy of column `idx`; `Err(true)` when refused, `Err(false)` when the pool
    /// is full and the caller must answer the query without the cache.
    fn column(&mut self, columns: &[&[f64]], idx: usize) -> Result<usize, bool> {
        if let Some(frame) = self.frame {
            return frame.scaled(idx).map(|_| idx).ok_or(true);
        }
        let slot = self.slot[idx];
        match slot {
            ColumnSlot::At(off) => Ok(off),
            ColumnSlot::Refused => Err(true),
            ColumnSlot::Unseen => {
                let off = self.pool.len();
                if off.saturating_add(self.n) > SHARED_POOL_LIMIT {
                    return Err(false);
                }
                self.pool.resize(off + self.n, 0.0);
                if scale_column(columns[idx], self.n, &mut self.pool[off..off + self.n]) {
                    self.slot[idx] = ColumnSlot::At(off);
                    Ok(off)
                } else {
                    self.pool.truncate(off);
                    self.slot[idx] = ColumnSlot::Refused;
                    Err(true)
                }
            }
        }
    }

    fn scaled(&self, off: usize) -> &[f64] {
        self.frame.map_or_else(
            || &self.pool[off..off + self.n],
            |frame| frame.scaled(off).expect("conditioning column already accepted"),
        )
    }

    fn gram_entry(&mut self, key: (usize, usize), offs: (usize, usize)) -> f64 {
        if let Some(frame) = self.frame {
            return *frame.gram[frame.pair_index(key)]
                .get_or_init(|| dot(self.scaled(offs.0), self.scaled(offs.1)));
        }
        if let Some(v) = self.gram_pair.get(key) {
            return v;
        }
        let (a, b) = (self.scaled(offs.0), self.scaled(offs.1));
        let acc = dot(a, b);
        self.gram_pair.insert(key, acc);
        acc
    }

    fn target_entry(&mut self, y: &[f64], mean: f64, idx: usize, target: usize, off: usize) -> f64 {
        if let Some(frame) = self.frame {
            return *frame.target_dot[frame.pair_index((idx, target))]
                .get_or_init(|| centered_dot(self.scaled(off), y, mean));
        }
        if let Some(v) = self.target_dot.get((idx, target)) {
            return v;
        }
        let acc = centered_dot(self.scaled(off), y, mean);
        self.target_dot.insert((idx, target), acc);
        acc
    }

    /// The partial correlation of one query from shared pieces, or [`Served::Lone`] when
    /// the query must take the lone path.
    fn query(
        &mut self,
        columns: &[&[f64]],
        q: &ParCorrQuery,
        z_flat: &[usize],
        workspace: &mut ParCorrWorkspace,
        corr: FlooredPearson,
    ) -> Served {
        let n = self.n;
        let (x, y) = (columns[q.x], columns[q.y]);
        let z_idx = &z_flat[q.z_start..q.z_start + q.z_len];
        let ncols = z_idx.len();
        if x.len() != n || y.len() != n || z_idx.iter().any(|&zi| columns[zi].len() != n) {
            return Served::Lone;
        }
        let offs = &mut workspace.column_offsets;
        offs.clear();
        for &zi in z_idx {
            match self.column(columns, zi) {
                Ok(off) => offs.push(off),
                Err(true) => return Served::Answer(None),
                Err(false) => return Served::Lone,
            }
        }
        let scratch = &mut workspace.scratch;
        scratch.prepare(n, ncols);
        for c1 in 0..ncols {
            for c2 in c1..ncols {
                let key = (z_idx[c1].min(z_idx[c2]), z_idx[c1].max(z_idx[c2]));
                let v = self.gram_entry(key, (offs[c1], offs[c2]));
                scratch.gram[c1 * ncols + c2] = v;
                scratch.gram[c2 * ncols + c1] = v;
            }
        }
        let [mx, my] = [q.x, q.y].map(|idx| {
            let mean = || column_mean(columns[idx]);
            match self.frame {
                Some(frame) => *frame.means[idx].get_or_init(mean),
                None => *self.target_mean[idx].get_or_insert_with(mean),
            }
        });
        let floors = [(q.x, mx), (q.y, my)].map(|(idx, mean)| {
            let floor = || residual_floor(columns[idx], mean);
            match self.frame {
                Some(frame) => *frame.floors[idx].get_or_init(floor),
                None => *self.target_floor[idx].get_or_insert_with(floor),
            }
        });
        if (!floors[0].is_normal() && rescale_extreme_column(x).is_some())
            || (!floors[1].is_normal() && rescale_extreme_column(y).is_some())
        {
            // Targets at the range limit need a scale before forming products.
            // Use the ordinary conditioning solve with those scaled targets.
            return Served::Lone;
        }
        for c in 0..ncols {
            scratch.beta[c] = self.target_entry(x, mx, z_idx[c], q.x, offs[c]);
            scratch.beta[ncols + c] = self.target_entry(y, my, z_idx[c], q.y, offs[c]);
        }
        if !scratch.solve(&offs.iter().map(|&o| self.scaled(o)), [(x, mx), (y, my)]) {
            return Served::Answer(None);
        }
        Served::Answer(pearson_after_residualize(
            &scratch.rx[..n],
            &scratch.ry[..n],
            (floors[0], floors[1]),
            corr,
        ))
    }
}

/// Scalar reference partial correlation.
#[must_use]
pub(crate) fn partial_correlation_scalar(
    x: &[f64],
    y: &[f64],
    z_cols: &[&[f64]],
    workspace: &mut ParCorrWorkspace,
) -> Option<f64> {
    partial_correlation_impl(x, y, z_cols, workspace, pearson, pearson_floored)
}

/// Portable optimized partial correlation (shared Gram, fused Pearson).
#[must_use]
pub(crate) fn partial_correlation_portable(
    x: &[f64],
    y: &[f64],
    z_cols: &[&[f64]],
    workspace: &mut ParCorrWorkspace,
) -> Option<f64> {
    partial_correlation_impl(x, y, z_cols, workspace, pearson_fused, pearson_fused_floored)
}

/// Which reduction a batch selects.
///
/// [`Self::Native`] and [`Self::Portable`] both call the scalar Pearson
/// reduction. The names stay so a kernel policy can still request a mode; they
/// no longer select different arithmetic.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ParCorrMode {
    /// Canonical reduction.
    Native,
    /// Same reduction as [`Self::Native`].
    Portable,
}

impl ParCorrMode {
    /// Whether this selects the portable kernel.
    #[must_use]
    pub const fn is_portable(self) -> bool {
        matches!(self, Self::Portable)
    }
}

impl From<bool> for ParCorrMode {
    fn from(portable: bool) -> Self {
        if portable { Self::Portable } else { Self::Native }
    }
}

/// Run a batch of [`ParCorrQuery`] items against shared columns, in order.
///
/// `z_flat` holds the concatenated conditioning indexes. Repeated conditioning
/// columns in one batch are scaled once. [`ParCorrMode::Native`] and
/// [`ParCorrMode::Portable`] perform the same arithmetic.
///
/// # Errors
///
/// [`crate::view::ViewError::InvalidShape`] when the output length or column lengths
/// differ, a query/conditioning column is out of range, or a conditioning range is
/// invalid. Invalid requests leave `out` untouched.
pub fn partial_correlation_batch(
    columns: &[&[f64]],
    queries: &[ParCorrQuery],
    z_flat: &[usize],
    out: &mut [Option<f64>],
    workspace: &mut ParCorrWorkspace,
    mode: ParCorrMode,
) -> Result<(), crate::view::ViewError> {
    partial_correlation_batch_impl(columns, queries, z_flat, out, workspace, mode, None)
}

fn partial_correlation_batch_impl(
    columns: &[&[f64]],
    queries: &[ParCorrQuery],
    z_flat: &[usize],
    out: &mut [Option<f64>],
    workspace: &mut ParCorrWorkspace,
    mode: ParCorrMode,
    frame: Option<&FrameParCorr<'_>>,
) -> Result<(), crate::view::ViewError> {
    if out.len() != queries.len() {
        return Err(crate::view::ViewError::InvalidShape {
            message: "partial correlation out.len() must equal queries.len()",
        });
    }
    let rows = columns.first().map_or(0, |column| column.len());
    if columns.iter().any(|column| column.len() != rows) {
        return Err(crate::view::ViewError::InvalidShape {
            message: "partial correlation columns must have equal lengths",
        });
    }
    for query in queries {
        if query.x >= columns.len() || query.y >= columns.len() {
            return Err(crate::view::ViewError::InvalidShape {
                message: "partial correlation query column out of range",
            });
        }
        let conditioning = query
            .z_start
            .checked_add(query.z_len)
            .and_then(|end| z_flat.get(query.z_start..end))
            .ok_or(crate::view::ViewError::InvalidShape {
                message: "partial correlation conditioning range out of bounds",
            })?;
        if conditioning.iter().any(|&column| column >= columns.len()) {
            return Err(crate::view::ViewError::InvalidShape {
                message: "partial correlation conditioning column out of range",
            });
        }
    }
    // A retained frame can already own all the products a lone query
    // needs. Only build a fresh cache when several queries can share it.
    let mut shared = None;
    let corr: FlooredPearson =
        if mode.is_portable() { pearson_fused_floored } else { pearson_floored };
    let mut z_bufs: Vec<&[f64]> = Vec::new();
    for (qi, q) in queries.iter().enumerate() {
        // A short lookback bounds misses independently of batch size.
        // Match ordered column indices, including the full conditioning
        // slice. Neither permuting Z nor exchanging X/Y is bit-neutral.
        if rows >= 64
            && let Some(previous) = (qi.saturating_sub(16)..qi).rev().find(|&j| {
                let p = &queries[j];
                p.x == q.x
                    && p.y == q.y
                    && p.z_len == q.z_len
                    && z_flat[p.z_start..p.z_start + p.z_len]
                        == z_flat[q.z_start..q.z_start + q.z_len]
            })
        {
            out[qi] = out[previous];
            continue;
        }
        // Unconditioned batches never use the conditioning pool or its pair tables.
        if q.z_len > 0 && rows >= 3 && (frame.is_some() || queries.len() > 1) {
            let design =
                shared.get_or_insert_with(|| SharedDesign::new(rows, columns.len(), frame));
            if let Served::Answer(r) = design.query(columns, q, z_flat, workspace, corr) {
                out[qi] = r;
                continue;
            }
        }
        z_bufs.clear();
        let end = q.z_start + q.z_len;
        for &zi in &z_flat[q.z_start..end] {
            z_bufs.push(columns[zi]);
        }
        let r = if mode.is_portable() {
            partial_correlation_portable(columns[q.x], columns[q.y], &z_bufs, workspace)
        } else {
            partial_correlation_scalar(columns[q.x], columns[q.y], &z_bufs, workspace)
        };
        out[qi] = r;
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::cast_sign_loss, reason = "Bounded nonnegative fixture indices are intentional.")]
mod tests {
    use antecedent_core::ToleranceClass;

    use super::*;

    #[test]
    fn underflow_after_translation_reaches_rescaling() {
        let y = [0.0, 1.0, 2.0, 3.0];
        for origin in [0.0, 1e-200] {
            let x = y.map(|v| origin + v * 1e-200);
            assert!((pearson(&x, &y).unwrap() - 1.0).abs() < 1e-14);
        }
    }

    #[test]
    fn extreme_scales_keep_pearson_and_partial_correlation_defined() {
        for scale in [1e-200, 1e-100, 1e100, 1e200] {
            let x = [-scale, 0.0, scale, 0.0];
            let z = [0.0, -scale, 0.0, scale];
            let y = [-1.0, 0.0, 1.0, 0.0];
            assert!((pearson(&x, &y).unwrap() - 1.0).abs() < 1e-14);
            let mut workspace = ParCorrWorkspace::default();
            let r = partial_correlation_scalar(&x, &y, &[&z], &mut workspace).unwrap();
            assert!((r - 1.0).abs() < 1e-14);
            let frame = FrameParCorr::new(vec![&x, &y, &z]).unwrap();
            let mut out = [None];
            let q = ParCorrQuery { x: 0, y: 1, z_start: 0, z_len: 1 };
            frame.batch(&[q], &[2], &mut out, &mut workspace, ParCorrMode::Native).unwrap();
            assert_eq!(out.map(|r| r.map(f64::to_bits)), [Some(r.to_bits())]);
        }
    }

    #[test]
    fn frame_cache_reuses_products_with_identical_batch_bits() {
        let n = 509;
        let x: Vec<_> = (0..n).map(|row| (row as f64 * 0.13).sin()).collect();
        let y: Vec<_> = (0..n).map(|row| (row as f64 * 0.27).cos()).collect();
        let z: Vec<_> = (0..n).map(|row| (row as f64 * 0.01).cos()).collect();
        let w: Vec<_> = (0..n).map(|row| (row as f64 * 0.43).sin()).collect();
        let constant = vec![2.0; n];
        let frame = FrameParCorr::new(vec![&x, &y, &z, &w, &constant]).unwrap();
        let mut scratch = ParCorrWorkspace::default();
        for conditioning in [[2, 3], [3, 2], [4, 3], [2, 3]] {
            let queries = [
                ParCorrQuery { x: 0, y: 1, z_start: 0, z_len: 2 },
                ParCorrQuery { x: 1, y: 0, z_start: 0, z_len: 2 },
                ParCorrQuery { x: 0, y: 1, z_start: 0, z_len: 0 },
            ];
            let mut plain = [None; 3];
            let mut cached = [None; 3];
            let mode = ParCorrMode::Portable;
            partial_correlation_batch(
                frame.columns(),
                &queries,
                &conditioning,
                &mut plain,
                &mut scratch,
                mode,
            )
            .unwrap();
            frame.batch(&queries, &conditioning, &mut cached, &mut scratch, mode).unwrap();
            assert_eq!(plain.map(|v| v.map(f64::to_bits)), cached.map(|v| v.map(f64::to_bits)));
        }
        // The large-frame fallback never creates an unbounded shared cache.
        assert!(FrameParCorr::cache_bytes(100_000, 256).is_none());
    }

    #[test]
    fn batch_query_indices_are_checked_before_writing_any_result() {
        let first = [1.0, 2.0, 3.0, 4.0];
        let second = [4.0, 1.0, 3.0, 2.0];
        let columns = [&first[..], &second[..]];
        let valid = ParCorrQuery { x: 0, y: 1, z_start: 0, z_len: 0 };
        for bad in [
            ParCorrQuery { x: 2, ..valid },
            ParCorrQuery { y: 2, ..valid },
            ParCorrQuery { z_start: usize::MAX, z_len: 1, ..valid },
            ParCorrQuery { z_start: 2, ..valid },
            ParCorrQuery { z_len: 1, ..valid },
        ] {
            for mode in [ParCorrMode::Native, ParCorrMode::Portable] {
                let mut out = [Some(0.25), Some(0.5)];
                let result = partial_correlation_batch(
                    &columns,
                    &[valid, bad],
                    &[2],
                    &mut out,
                    &mut ParCorrWorkspace::default(),
                    mode,
                );
                assert!(result.is_err());
                assert_eq!(out, [Some(0.25), Some(0.5)]);
            }
        }
        assert!(
            partial_correlation_batch(
                &[&first, &second[..3]],
                &[valid],
                &[],
                &mut [None],
                &mut ParCorrWorkspace::default(),
                ParCorrMode::Native,
            )
            .is_err()
        );
    }

    fn reference_residual(y: &[f64], cols: &[&[f64]], beta: &[f64], out: &mut [f64]) {
        let y_mean = column_mean(y);
        for (r, slot) in out.iter_mut().enumerate() {
            let mut prediction = 0.0;
            for (column, coefficient) in cols.iter().zip(beta) {
                prediction += column[r] * coefficient;
            }
            *slot = (y[r] - y_mean) - prediction;
        }
    }

    /// The solve with each target eliminated by itself: Gram formed and eliminated once
    /// for X and again for Y, each with its own refinement decision. The joint
    /// elimination and the shared-batch cache must reproduce it bit for bit.
    fn two_solve_reference(
        x: &[f64],
        y: &[f64],
        z_cols: &[&[f64]],
        corr: FlooredPearson,
    ) -> Option<f64> {
        let n = x.len();
        let ncols = z_cols.len();
        let mut design = vec![0.0; n * ncols];
        if !build_design(z_cols, n, &mut design) {
            return None;
        }
        let cols: Vec<&[f64]> = design.chunks_exact(n).collect();
        let mut residuals = Vec::new();
        for target in [x, y] {
            let mut gram = vec![0.0; ncols * ncols];
            let mut beta = vec![0.0; ncols];
            form_gram(&design, n, ncols, &mut gram);
            form_xty(&design, target, column_mean(target), ncols, &mut beta);
            let formed = gram.clone();
            let pivot = crate::gram::gauss_jordan_solve_with_pivot(&mut gram, &mut beta, ncols, 1)?;
            let mut out = vec![0.0; n];
            reference_residual(target, &cols, &beta, &mut out);
            if pivot < REFINE_PIVOT {
                let mut correction: Vec<f64> = cols.iter().map(|c| dot(c, &out)).collect();
                let mut again = formed;
                crate::gram::gauss_jordan_solve_with_pivot(&mut again, &mut correction, ncols, 1)?;
                for (b, d) in beta.iter_mut().zip(&correction) {
                    *b += d;
                }
                reference_residual(target, &cols, &beta, &mut out);
            }
            residuals.push(out);
        }
        let floors = (residual_floor(x, column_mean(x)), residual_floor(y, column_mean(y)));
        pearson_after_residualize(&residuals[0], &residuals[1], floors, corr)
    }

    #[test]
    fn lane_dot_matches_compensated_sum_and_handles_every_tail() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut unit = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        for len in 0..40 {
            let a: Vec<f64> = (0..len).map(|_| unit()).collect();
            let b: Vec<f64> = (0..len).map(|_| unit()).collect();
            let exact = CompensatedSum::of(a.iter().zip(&b).map(|(p, q)| p * q));
            let got = dot(&a, &b);
            assert!((got - exact).abs() <= 1e-14 * (1.0 + f64::from(len)), "len {len}");
            // Fixed order: a repeat is bit-identical.
            assert_eq!(got.to_bits(), dot(&a, &b).to_bits());
        }
        assert_eq!((dot(&[], &[])).abs().to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn refinement_restores_orthogonality_of_residuals_on_a_near_collinear_design() {
        let n = 400;
        let z1: Vec<f64> = (0..n).map(|i| (0.37 * f64::from(i)).sin()).collect();
        let z2: Vec<f64> =
            (0..n).map(|i| z1[i as usize] + 2e-4 * (1.9 * f64::from(i)).cos()).collect();
        let x: Vec<f64> = (0..n)
            .map(|i| 3.0 * z1[i as usize] - 2.0 * z2[i as usize] + (0.7 * f64::from(i)).sin())
            .collect();
        let y: Vec<f64> = (0..n).map(|i| z2[i as usize] + (1.1 * f64::from(i)).cos()).collect();
        let z_cols: [&[f64]; 2] = [&z1, &z2];
        let nn = n as usize;
        let mut design = vec![0.0; nn * 2];
        assert!(build_design(&z_cols, nn, &mut design));
        let cols: Vec<&[f64]> = design.chunks_exact(nn).collect();
        let mut scratch = SolveScratch::default();
        scratch.prepare(nn, 2);
        form_gram(&design, nn, 2, &mut scratch.gram[..4]);
        form_xty(&design, &x, column_mean(&x), 2, &mut scratch.beta[..2]);
        form_xty(&design, &y, column_mean(&y), 2, &mut scratch.beta[2..4]);
        // Unrefined normal-equation solution, for comparison.
        let mut gram = scratch.gram[..4].to_vec();
        let mut beta = scratch.beta[..4].to_vec();
        let pivot = solve_inplace(&mut gram, &mut beta, 2).expect("regular");
        assert!(pivot < REFINE_PIVOT, "the design must exercise refinement: {pivot}");
        let mut plain = vec![0.0; nn];
        reference_residual(&x, &cols, &beta[..2], &mut plain);
        let skew = |r: &[f64]| cols.iter().map(|c| dot(c, r).abs()).fold(0.0, f64::max);
        assert!(
            scratch.solve(&cols.iter().copied(), [(&x, column_mean(&x)), (&y, column_mean(&y))])
        );
        assert!(skew(&scratch.rx[..nn]) <= skew(&plain));
        assert!(skew(&scratch.rx[..nn]) <= 1e-12, "{}", skew(&scratch.rx[..nn]));
        assert!(skew(&scratch.ry[..nn]) <= 1e-12, "{}", skew(&scratch.ry[..nn]));
    }

    #[test]
    fn shared_elimination_and_batch_cache_are_bit_identical_to_two_solves() {
        let mut state = 0xA076_1D64_78BD_642F_u64;
        let mut unit = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let n = 60;
        let p = 7;
        let mut cols: Vec<Vec<f64>> = (0..p)
            .map(|j| {
                let scale = 10f64.powi(i32::try_from(j).unwrap() - 3);
                (0..n).map(|_| scale * unit() + 1e3 * scale).collect()
            })
            .collect();
        // Column 4 near-collinear with 3, column 5 non-finite, column 6 constant.
        for r in 0..n {
            cols[4][r] = cols[3][r] * 2.0 + 1e-9 * unit();
        }
        cols[5][7] = f64::NAN;
        cols[6] = vec![3.0; n];
        let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        let mut queries = Vec::new();
        let mut z_flat = Vec::new();
        for x in 0..p {
            for y in 0..p {
                for z in [vec![], vec![2], vec![2, 3], vec![3, 4], vec![2, 5], vec![1, 6, 3]] {
                    if x == y || z.contains(&x) || z.contains(&y) {
                        continue;
                    }
                    let z_start = z_flat.len();
                    z_flat.extend(&z);
                    queries.push(ParCorrQuery { x, y, z_start, z_len: z.len() });
                }
            }
        }
        let mut ws = ParCorrWorkspace::default();
        for (mode, corr) in [
            (ParCorrMode::Portable, pearson_fused_floored as FlooredPearson),
            (ParCorrMode::Native, pearson_floored as FlooredPearson),
        ] {
            let mut out = vec![None; queries.len()];
            partial_correlation_batch(&refs, &queries, &z_flat, &mut out, &mut ws, mode).unwrap();
            let mut some = 0;
            for (q, got) in queries.iter().zip(&out) {
                let z: Vec<&[f64]> =
                    z_flat[q.z_start..q.z_start + q.z_len].iter().map(|&i| refs[i]).collect();
                let single = if mode.is_portable() {
                    partial_correlation_portable(refs[q.x], refs[q.y], &z, &mut ws)
                } else {
                    partial_correlation_scalar(refs[q.x], refs[q.y], &z, &mut ws)
                };
                let reference = if z.is_empty() {
                    if mode.is_portable() {
                        pearson_fused(refs[q.x], refs[q.y])
                    } else {
                        pearson(refs[q.x], refs[q.y])
                    }
                } else {
                    two_solve_reference(refs[q.x], refs[q.y], &z, corr)
                };
                assert_eq!(got.map(f64::to_bits), reference.map(f64::to_bits), "batch {q:?}");
                assert_eq!(single.map(f64::to_bits), reference.map(f64::to_bits), "single {q:?}");
                some += usize::from(reference.is_some());
            }
            assert!(some > 20 && some < queries.len(), "mix of answers and refusals: {some}");
        }
    }

    #[test]
    fn pearson_retains_fractional_mean_at_large_offset() {
        let x = [0.0, 2.0, 2.0, 3.0].map(|v| v + 4_503_599_627_370_496.0);
        let y = [-1.0, 0.0, 0.0, 1.0];
        let expected = 3.0 / 9.5_f64.sqrt();
        let mut workspace = ParCorrWorkspace::default();
        for f in [partial_correlation_scalar, partial_correlation_portable] {
            let actual = f(&x, &y, &[], &mut workspace).unwrap();
            assert!((actual - expected).abs() < 2e-15, "{actual} vs {expected}");
        }
    }

    #[test]
    fn pearson_perfect() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let y = [2.0, 4.0, 6.0, 8.0];
        assert!(ToleranceClass::StableFloat.close(pearson(&x, &y).unwrap(), 1.0));
    }

    #[test]
    fn parcorr_removes_confounder() {
        let n = 200usize;
        let z: Vec<f64> = (0..n).map(|i| ((i as f64) - 99.5) / 50.0).collect();
        let x: Vec<f64> = (0..n).map(|i| z[i] + ((i % 3) as f64 - 1.0) * 0.1).collect();
        let y: Vec<f64> = (0..n).map(|i| z[i] + ((i % 5) as f64 - 2.0) * 0.1).collect();
        let mut ws = ParCorrWorkspace::default();
        let raw = pearson(&x, &y).unwrap();
        let partial = partial_correlation_scalar(&x, &y, &[&z], &mut ws).unwrap();
        assert!(raw > 0.9);
        assert!(partial.abs() < 0.2, "partial={partial}");
    }

    fn one_z_intercept_oracle(x: &[f64], y: &[f64], z: &[f64]) -> f64 {
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let mx = mean(x);
        let my = mean(y);
        let mz = mean(z);
        let z_ss = z.iter().map(|v| (v - mz).powi(2)).sum::<f64>();
        let bx = x.iter().zip(z).map(|(a, b)| (a - mx) * (b - mz)).sum::<f64>() / z_ss;
        let by = y.iter().zip(z).map(|(a, b)| (a - my) * (b - mz)).sum::<f64>() / z_ss;
        let rx: Vec<_> = x.iter().zip(z).map(|(a, b)| (a - mx) - bx * (b - mz)).collect();
        let ry: Vec<_> = y.iter().zip(z).map(|(a, b)| (a - my) - by * (b - mz)).collect();
        pearson(&rx, &ry).unwrap()
    }

    #[test]
    fn parcorr_is_translation_invariant_and_matches_intercept_oracle() {
        let x = [
            -0.427_007, -1.147_988, 1.561_491, -1.892_812, 1.154_907, 0.455_615, -1.952_965,
            0.823_206,
        ];
        let y = [
            -2.391_322, -2.619_455, -1.515_701, -3.279_834, -1.518_526, -2.738_805, -2.950_828,
            -2.147_493,
        ];
        let z = [
            -0.704_669, -1.396_603, 0.603_738, -1.710_255, 0.143_528, -0.537_244, -1.768_004,
            0.029_743,
        ];
        let z_shifted: Vec<_> = z.iter().map(|v| v + 100.0).collect();
        let oracle = one_z_intercept_oracle(&x, &y, &z);
        let mut ws_scalar = ParCorrWorkspace::default();
        let mut ws_portable = ParCorrWorkspace::default();
        let scalar = partial_correlation_scalar(&x, &y, &[&z], &mut ws_scalar).unwrap();
        let translated = partial_correlation_scalar(&x, &y, &[&z_shifted], &mut ws_scalar).unwrap();
        let portable =
            partial_correlation_portable(&x, &y, &[&z_shifted], &mut ws_portable).unwrap();
        assert!((scalar - translated).abs() <= 1e-12, "{scalar} vs {translated}");
        assert!((scalar - oracle).abs() <= 1e-12, "{scalar} vs {oracle}");
        assert!((portable - oracle).abs() <= 1e-12, "{portable} vs {oracle}");
    }

    #[test]
    fn parcorr_is_translation_invariant_in_batch_and_across_seeded_offsets() {
        // Batch path: a large fixed shift of the conditioning column.
        let n = 100usize;
        let z: Vec<_> = (0..n).map(|i| (i as f64 * 0.17).sin() + 3.0).collect();
        let z_shifted: Vec<_> = z.iter().map(|v| v - 10_000.0).collect();
        let x: Vec<_> = (0..n).map(|i| 1.5 * z[i] + (i as f64 * 0.31).cos()).collect();
        let y: Vec<_> = (0..n).map(|i| -0.7 * z[i] + (i as f64 * 0.23).sin()).collect();
        let queries = [ParCorrQuery { x: 0, y: 1, z_start: 0, z_len: 1 }];
        let z_flat = [2usize];
        let mut base = [None];
        let mut shifted = [None];
        let mut ws = ParCorrWorkspace::default();
        partial_correlation_batch(
            &[&x, &y, &z],
            &queries,
            &z_flat,
            &mut base,
            &mut ws,
            ParCorrMode::Native,
        )
        .unwrap();
        partial_correlation_batch(
            &[&x, &y, &z_shifted],
            &queries,
            &z_flat,
            &mut shifted,
            &mut ws,
            ParCorrMode::Portable,
        )
        .unwrap();
        assert!((base[0].unwrap() - shifted[0].unwrap()).abs() <= 1e-10, "batch shift");

        {
            // Seeded random offsets on the scalar and portable paths.
            let n = 96usize;
            let z: Vec<_> = (0..n).map(|i| (i as f64 * 0.19).sin() + 0.01 * i as f64).collect();
            let x: Vec<_> = (0..n).map(|i| 0.8 * z[i] + (i as f64 * 0.37).cos() - 2.0).collect();
            let y: Vec<_> = (0..n).map(|i| -1.2 * z[i] + (i as f64 * 0.29).sin() + 4.0).collect();
            let mut ws = ParCorrWorkspace::default();
            let reference = partial_correlation_scalar(&x, &y, &[&z], &mut ws).unwrap();
            let mut rng = antecedent_core::CausalRng::from_seed(0x5eed_cafe_f00d_beef);
            for _ in 0..100 {
                let unit = rng.next_f64();
                let offset = -10_000.0 + 20_000.0 * unit;
                let shifted: Vec<_> = z.iter().map(|value| value + offset).collect();
                let scalar = partial_correlation_scalar(&x, &y, &[&shifted], &mut ws).unwrap();
                let portable = partial_correlation_portable(&x, &y, &[&shifted], &mut ws).unwrap();
                assert!((scalar - reference).abs() <= 1e-10, "offset={offset}");
                assert!((portable - reference).abs() <= 1e-10, "offset={offset}");
            }
        }
    }

    #[test]
    fn scalar_portable_differential() {
        let n = 128usize;
        let z: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
        let x: Vec<f64> = (0..n).map(|i| z[i] + 0.1 * (i as f64)).collect();
        let y: Vec<f64> = (0..n).map(|i| 2.0 * z[i] + 0.05 * (i as f64)).collect();
        let mut ws_s = ParCorrWorkspace::default();
        let mut ws_p = ParCorrWorkspace::default();
        let s = partial_correlation_scalar(&x, &y, &[&z], &mut ws_s).unwrap();
        let p = partial_correlation_portable(&x, &y, &[&z], &mut ws_p).unwrap();
        assert_eq!(s.to_bits(), p.to_bits());
    }

    #[test]
    fn batch_reuses_workspace() {
        let n = 64usize;
        let c0: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let c1: Vec<f64> = (0..n).map(|i| (i as f64) * 0.5).collect();
        let c2: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
        let columns: [&[f64]; 3] = [&c0, &c1, &c2];
        let queries = [
            ParCorrQuery { x: 0, y: 1, z_start: 0, z_len: 1 },
            ParCorrQuery { x: 0, y: 2, z_start: 1, z_len: 0 },
        ];
        let z_flat = [2usize];
        let mut out = [None; 2];
        let mut ws = ParCorrWorkspace::default();
        partial_correlation_batch(
            &columns,
            &queries,
            &z_flat,
            &mut out,
            &mut ws,
            ParCorrMode::Native,
        )
        .unwrap();
        let cap_n = ws.capacity_n();
        let cap_p = ws.capacity_p();
        for _ in 0..20 {
            partial_correlation_batch(
                &columns,
                &queries,
                &z_flat,
                &mut out,
                &mut ws,
                ParCorrMode::Portable,
            )
            .unwrap();
            assert_eq!(ws.capacity_n(), cap_n);
            assert_eq!(ws.capacity_p(), cap_p);
        }
        assert!(out[0].is_some());
    }

    /// Non-empty Z + a NaN in X/Y must not collapse to r = 0 (false independence);
    /// a finite exact residual (Z explains the variable) must still yield Some(0.0).
    #[test]
    fn parcorr_nan_with_nonempty_z_is_not_independence() {
        let z = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let y = [0.1, -0.2, 0.3, -0.1, 0.2, -0.3, 0.1, -0.2];
        let mut x = [0.2, -0.1, 0.4, -0.3, 0.1, -0.4, 0.2, -0.1];
        x[3] = f64::NAN;
        let mut ws = ParCorrWorkspace::default();
        let scalar = partial_correlation_scalar(&x, &y, &[&z], &mut ws);
        let portable = partial_correlation_portable(&x, &y, &[&z], &mut ws);
        assert_ne!(scalar, Some(0.0), "scalar NaN-in-X must not report r=0");
        assert_ne!(portable, Some(0.0), "portable NaN-in-X must not report r=0");
        assert!(scalar.is_none() || !scalar.unwrap().is_finite());
        assert!(portable.is_none() || !portable.unwrap().is_finite());

        let mut y_nan = y;
        y_nan[1] = f64::NAN;
        let x_clean = [0.2, -0.1, 0.4, -0.3, 0.1, -0.4, 0.2, -0.1];
        let scalar_y = partial_correlation_scalar(&x_clean, &y_nan, &[&z], &mut ws);
        let portable_y = partial_correlation_portable(&x_clean, &y_nan, &[&z], &mut ws);
        assert_ne!(scalar_y, Some(0.0), "scalar NaN-in-Y must not report r=0");
        assert_ne!(portable_y, Some(0.0), "portable NaN-in-Y must not report r=0");

        // Y is an affine function of Z → zero Y residual, finite X residual leftover.
        let y_exact: Vec<f64> = z.iter().map(|&zi| 2.0 * zi + 1.0).collect();
        let x_var: Vec<f64> =
            z.iter().enumerate().map(|(i, &zi)| zi + ((i % 3) as f64 - 1.0) * 0.5).collect();
        assert_eq!(
            partial_correlation_scalar(&x_var, &y_exact, &[&z], &mut ws),
            Some(0.0),
            "scalar: finite exact Y residual ⇒ r=0"
        );
        assert_eq!(
            partial_correlation_portable(&x_var, &y_exact, &[&z], &mut ws),
            Some(0.0),
            "portable: finite exact Y residual ⇒ r=0"
        );

        // Both residuals constant and finite (X and Y both affine in Z).
        let x_exact: Vec<f64> = z.iter().map(|&zi| -0.5 * zi + 3.0).collect();
        assert_eq!(
            partial_correlation_scalar(&x_exact, &y_exact, &[&z], &mut ws),
            Some(0.0),
            "scalar: both residuals finite-constant ⇒ r=0"
        );
        assert_eq!(
            partial_correlation_portable(&x_exact, &y_exact, &[&z], &mut ws),
            Some(0.0),
            "portable: both residuals finite-constant ⇒ r=0"
        );

        // Clean finite independent sample still yields a finite correlation.
        let n = 64usize;
        let z_ok: Vec<f64> = (0..n).map(|i| (i as f64) * 0.17).collect();
        let x_ok: Vec<f64> = (0..n).map(|i| ((i * 3) % 7) as f64 - 3.0).collect();
        let y_ok: Vec<f64> = (0..n).map(|i| ((i * 5) % 11) as f64 - 5.0).collect();
        let r = partial_correlation_scalar(&x_ok, &y_ok, &[&z_ok], &mut ws);
        assert!(r.is_some_and(f64::is_finite), "finite independent sample → finite r, got {r:?}");
    }

    type Columns = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

    fn confounded_columns(n: usize, scale: f64, noise: f64) -> Columns {
        let z1: Vec<f64> = (0..n).map(|i| (0.37 * i as f64).sin()).collect();
        let z2: Vec<f64> = (0..n).map(|i| (0.81 * i as f64).cos()).collect();
        let e: Vec<f64> = (0..n).map(|i| (1.7 * i as f64 + 0.3).cos()).collect();
        let x = (0..n).map(|i| scale * (0.3 * z1[i] + 0.7 * z2[i] + noise * e[i])).collect();
        let y = (0..n).map(|i| scale * (z1[i] - z2[i] + noise * e[i])).collect();
        (z1, z2, x, y)
    }

    #[test]
    fn exactly_explained_column_is_independent_at_every_unit_scale() {
        // X is an exact linear function of (Z1, Z2): its residual is rounding noise whose
        // size scales with X. The verdict must not depend on the data's units.
        let mut ws = ParCorrWorkspace::default();
        let n = 200;
        for scale in [1.0, 1e3, 1e6] {
            let (z1, z2, x, _) = confounded_columns(n, scale, 0.0);
            let y: Vec<f64> = (0..n).map(|i| (2.3 * i as f64).sin() + 0.5 * z1[i]).collect();
            let scalar = partial_correlation_scalar(&x, &y, &[&z1, &z2], &mut ws);
            let portable = partial_correlation_portable(&x, &y, &[&z1, &z2], &mut ws);
            assert_eq!(scalar, Some(0.0), "scalar at scale {scale}");
            assert_eq!(portable, Some(0.0), "portable at scale {scale}");
        }
    }

    #[test]
    fn small_unit_residual_variation_is_not_mistaken_for_constant() {
        // Both residuals equal 1e-3 * scale * (e projected off Z), so the partial
        // correlation is exactly 1 in exact arithmetic. At scale 1e-14 that residual sd
        // (~1e-17) is far below any absolute epsilon, yet it is 1e-3 of the column's own
        // spread, so it is real variation and must be correlated, not reported as r = 0.
        let mut ws = ParCorrWorkspace::default();
        for scale in [1.0, 1e-14] {
            let (z1, z2, x, y) = confounded_columns(200, scale, 1e-3);
            let scalar = partial_correlation_scalar(&x, &y, &[&z1, &z2], &mut ws).unwrap();
            let portable = partial_correlation_portable(&x, &y, &[&z1, &z2], &mut ws).unwrap();
            assert!((scalar - 1.0).abs() < 1e-8, "scalar at scale {scale}: {scalar}");
            assert!((portable - 1.0).abs() < 1e-8, "portable at scale {scale}: {portable}");
        }
    }

    #[test]
    fn near_collinear_conditioning_matches_well_conditioned_reparametrization() {
        // Z2 = Z1 + 1e-5 * w: the unit-scaled Gram has a pivot near 1e-10, so the plain
        // normal-equation solve loses most digits. The span of (Z1, Z2) equals that of
        // (Z1, w), which is well conditioned, so both must give the same partial
        // correlation, and the batch path must reproduce the lone one bit for bit.
        let n = 300;
        let z1: Vec<f64> = (0..n).map(|i| (0.37 * i as f64).sin()).collect();
        let w: Vec<f64> = (0..n).map(|i| (1.3 * i as f64 + 0.2).cos()).collect();
        let z2: Vec<f64> = (0..n).map(|i| z1[i] + 1e-5 * w[i]).collect();
        let e1: Vec<f64> = (0..n).map(|i| (2.9 * i as f64 + 0.5).sin()).collect();
        let e2: Vec<f64> = (0..n).map(|i| (4.1 * i as f64 + 1.1).cos()).collect();
        let x: Vec<f64> =
            (0..n).map(|i| 2.0 * z1[i] - 3.0 * z2[i] + 0.5 * e1[i] + 0.2 * e2[i]).collect();
        let y: Vec<f64> = (0..n).map(|i| z1[i] + z2[i] + 0.4 * e1[i] - 0.3 * e2[i]).collect();
        let mut ws = ParCorrWorkspace::default();
        let near = partial_correlation_scalar(&x, &y, &[&z1, &z2], &mut ws).unwrap();
        let oracle = partial_correlation_scalar(&x, &y, &[&z1, &w], &mut ws).unwrap();
        assert!((near - oracle).abs() < 1e-7, "refined {near} vs reparametrized {oracle}");

        let columns: [&[f64]; 5] = [&x, &y, &z1, &z2, &w];
        let queries = [
            ParCorrQuery { x: 0, y: 1, z_start: 0, z_len: 2 },
            ParCorrQuery { x: 0, y: 1, z_start: 0, z_len: 2 },
        ];
        let z_flat = [2usize, 3];
        let mut out = [None; 2];
        partial_correlation_batch(
            &columns,
            &queries,
            &z_flat,
            &mut out,
            &mut ws,
            ParCorrMode::Native,
        )
        .unwrap();
        assert_eq!(out[0].map(f64::to_bits), Some(near.to_bits()));
        assert_eq!(out[1].map(f64::to_bits), Some(near.to_bits()));
    }

    #[test]
    fn raw_columns_in_tiny_units_are_not_constant() {
        let x: Vec<f64> = (0..20).map(|i| 1e-20 * f64::from(i)).collect();
        let y: Vec<f64> = (0..20).map(|i| 1e-20 * f64::from(i * i)).collect();
        let r = pearson(&x, &y).expect("tiny-unit columns vary");
        let xs: Vec<f64> = (0..20).map(f64::from).collect();
        let ys: Vec<f64> = (0..20).map(|i| f64::from(i * i)).collect();
        let oracle = pearson(&xs, &ys).unwrap();
        assert!((r - oracle).abs() < 1e-12, "{r} vs {oracle}");
        assert!(pearson(&[3.0; 20], &y).is_none(), "a genuinely constant column stays None");
    }

    #[test]
    fn mixed_scale_conditioning_column_is_actually_partialled_out() {
        // A 0/1 flag next to a column whose sd is ~1e8 used to fail the Gram pivot
        // (tol = 1e-12 * max diagonal) and get ridge-shrunk to ~0, so the partial
        // correlation collapsed to the marginal correlation through the flag.
        let n = 160;
        let z_big: Vec<f64> = (0..n).map(|i| 1e8 * (0.17 * i as f64).sin()).collect();
        let z_flag: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 0.0 } else { 1.0 }).collect();
        let ex: Vec<f64> = (0..n).map(|i| (0.9 * i as f64).sin()).collect();
        let ey: Vec<f64> = (0..n).map(|i| (1.3 * i as f64).cos()).collect();
        let x: Vec<f64> = (0..n).map(|i| 4.0 * z_flag[i] + ex[i]).collect();
        let y: Vec<f64> = (0..n).map(|i| 4.0 * z_flag[i] + ey[i]).collect();
        let mut ws = ParCorrWorkspace::default();
        let partial = partial_correlation_scalar(&x, &y, &[&z_big, &z_flag], &mut ws)
            .expect("mixed-scale Z is a valid design");
        let flag_only =
            partial_correlation_scalar(&x, &y, &[&z_flag], &mut ws).expect("flag-only design");
        let marginal = pearson(&x, &y).expect("marginal");
        assert!(
            (partial - flag_only).abs() < 1e-4,
            "partial {partial} should match conditioning on the flag alone ({flag_only}), not the marginal {marginal}"
        );
        assert!(
            marginal.abs() - partial.abs() > 0.2,
            "conditioning on the flag must move the correlation: marginal {marginal}, partial {partial}"
        );
        let portable = partial_correlation_portable(&x, &y, &[&z_big, &z_flag], &mut ws)
            .expect("portable mixed-scale");
        assert!((portable - partial).abs() < 1e-8, "{portable} vs {partial}");
    }

    #[test]
    fn collinear_conditioning_columns_are_refused() {
        let n = 40;
        let z1: Vec<f64> = (0..n).map(f64::from).collect();
        let z2: Vec<f64> = z1.iter().map(|v| 2.0 * v + 3.0).collect();
        let x: Vec<f64> = (0..n).map(|i| f64::from(i).sin()).collect();
        let y: Vec<f64> = (0..n).map(|i| f64::from(i).cos()).collect();
        let mut ws = ParCorrWorkspace::default();
        assert!(partial_correlation_scalar(&x, &y, &[&z1, &z2], &mut ws).is_none());
        assert!(partial_correlation_portable(&x, &y, &[&z1, &z2], &mut ws).is_none());
    }
}
