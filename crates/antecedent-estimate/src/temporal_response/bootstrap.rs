//! Joint circular-block bootstrap of the response surface.

use crate::temporal_block::{
    AlignedRows, GappedAlignedRows, RowBlockDraws, aligned_block_bootstrap, common_time_window,
    gapped_aligned_block_bootstrap,
};
use crate::util::BOOTSTRAP_MAX_FAILURE_FRAC;
use antecedent_core::ExecutionContext;
use antecedent_data::fill_circular_block_indexes;
use antecedent_stats::{DenseLinearAlgebra, FaerBackend, LeastSquaresWorkspace};

use super::{band::HORIZON_BOOTSTRAP_STREAM, surface::FittedHorizon};

/// Fill `out` with a circular-block resample; reuses `out`'s allocation.
pub fn circular_block_positions_into(
    m: usize,
    block: usize,
    rng: &mut antecedent_core::CausalRng,
    out: &mut Vec<usize>,
) {
    out.clear();
    if m == 0 {
        return;
    }
    let block = block.clamp(1, m);
    out.resize(m, 0);
    if fill_circular_block_indexes(m, block, rng, out).is_err() {
        out.clear();
    }
}

/// Joint bootstrap draws of every horizon's fit.
///
/// The surface evaluates `cbar(a)'β` at many cells, so each replicate keeps the whole
/// coefficient vector and the resampled design column means for every horizon, rather
/// than collapsing to a single SE the way [`crate::util::bootstrap_se_with_scratch`] does. Failure
/// accounting matches that helper: too few survivors, or more than
/// [`BOOTSTRAP_MAX_FAILURE_FRAC`] soft failures, means no bootstrap SE is reported.
pub(super) struct SurfaceBootstrap {
    /// `draws[r]` is flattened `[coefs_h, means_h]` per horizon in horizon order.
    pub(super) draws: Vec<Vec<f64>>,
    /// `ncols[h]` is horizon `h`'s design column count (each horizon occupies `2 * p`).
    ncols: Vec<usize>,
    pub(super) cancelled: bool,
}

impl SurfaceBootstrap {
    /// Why these replicates are not converted to a declared law.
    ///
    /// The same vectors are a circular-block bootstrap of the fit or a Bayesian-bootstrap
    /// posterior of the surface. This struct does not record which, so a declaration would have
    /// to choose a basis the replicates do not state. Each replicate is the coefficients and the
    /// resampled design-column means of every horizon, split by that horizon's column count, and
    /// [`Self::horizon_fit`] re-evaluates the surface from that split. A flat draws law drops the
    /// split. Cancellation is retained so a truncated run is not published as a completed resample.
    #[must_use]
    pub(super) const fn declared_law_reason() -> &'static str {
        "surface replicates are a block bootstrap or a Bayesian-bootstrap posterior, without \
         recording which, and each replicate keeps every horizon's coefficients and design-column \
         means split by that horizon's column count"
    }

    pub(super) fn horizon_fit<'a>(&self, flat: &'a [f64], h: usize) -> (&'a [f64], &'a [f64]) {
        let mut off = 0;
        for (i, &p) in self.ncols.iter().enumerate() {
            if i == h {
                return (&flat[off..off + p], &flat[off + p..off + 2 * p]);
            }
            off += 2 * p;
        }
        (&[], &[])
    }
}

/// Joint circular-block bootstrap of the whole dose × horizon surface.
///
/// Serially dependent lag-aligned rows are resampled in blocks (never row by row):
/// an iid pairs bootstrap misses the autocovariance of the level's mean component and
/// cannot support a simultaneous band. Each replicate resamples circular blocks of
/// consecutive series times over the window every horizon can evaluate
/// ([`aligned_block_bootstrap`]), refits every horizon on its own lag-aligned rows at
/// those same times, and keeps the replicate only if every horizon fit succeeds, so
/// each kept replicate is one draw of the whole surface on one calendar resample.
/// Blocks resample lag-aligned tuples, so no replicate row straddles a block junction.
///
/// Returns `None` when no bootstrap was requested, when fewer than two replicates
/// survived, or when singular resamples pushed the failure fraction past the crate-wide
/// threshold. Callers then publish no band and must say so.
pub(super) fn bootstrap_surface(
    horizons: &[FittedHorizon],
    rows: &[AlignedRows],
    block_length: usize,
    replicates: u32,
    ctx: &ExecutionContext,
) -> Option<SurfaceBootstrap> {
    if replicates == 0 || horizons.is_empty() || rows.iter().any(|r| r.rows == 0) {
        return None;
    }
    let mut refit = SurfaceRefit::new(horizons);
    let boot = aligned_block_bootstrap(
        rows,
        block_length,
        replicates,
        HORIZON_BOOTSTRAP_STREAM,
        ctx,
        |maps| refit.run(horizons, maps),
    )?;
    refit.finish(boot)
}

/// Resample stream base of the Bayesian block-weight draws of the joint surface.
const HORIZON_BAYES_STREAM: u64 = 0x7E51_u64;

/// Joint Bayesian block bootstrap of the whole dose × horizon surface: the posterior over the
/// surface given the empirical law of the time-aligned lag windows.
///
/// Each replicate draws one Exp(1) weight per block of `block_length` consecutive series times
/// of the window every horizon can evaluate, shared by every horizon, and refits every horizon
/// by weighted least squares on its own lag-aligned rows at those times (the row weights and
/// the weighted design column means). A kept replicate is therefore one draw of the whole
/// surface under one weight vector, coupled across horizons, which independent per-horizon
/// fits are not. Returns `None` on the conditions [`bootstrap_surface`] does.
pub(super) fn bayesian_bootstrap_surface(
    horizons: &[FittedHorizon],
    rows: &[AlignedRows],
    block_length: usize,
    replicates: u32,
    ctx: &ExecutionContext,
) -> Option<SurfaceBootstrap> {
    if replicates == 0 || horizons.is_empty() || rows.iter().any(|r| r.rows == 0) {
        return None;
    }
    let (start, len) = common_time_window(rows)?;
    let block = block_length.clamp(1, len);
    let mut block_weights = vec![0.0; len.div_ceil(block)];
    let mut weights = Vec::with_capacity(len);
    bayesian_surface_draws(horizons, replicates, ctx, |refit, rng| {
        antecedent_kernels::fill_bayesian_bootstrap_weights(rng, &mut block_weights, false);
        weights.clear();
        for &weight in &block_weights {
            weights.extend(std::iter::repeat_n(weight, block.min(len - weights.len())));
        }
        refit.run_weighted(horizons, rows, start, &weights)
    })
}

/// [`bayesian_bootstrap_surface`] for horizons fit on a series with missing time points.
///
/// The weights fall on blocks of the original time axis over the window every design covers: one
/// Exp(1) weight per `block_length` consecutive series times, shared by every horizon and by
/// every time of the block that is intact in **every** design (an observed position). A time
/// inside a gap carries no row, so a block never joins times across a gap and a gap never
/// receives a weight. Each horizon is refit by weighted least squares on its own intact rows at
/// those times.
pub(super) fn bayesian_bootstrap_surface_gapped(
    horizons: &[FittedHorizon],
    rows: &[GappedAlignedRows],
    block_length: usize,
    replicates: u32,
    ctx: &ExecutionContext,
) -> Option<SurfaceBootstrap> {
    if replicates == 0 || horizons.is_empty() {
        return None;
    }
    let start = rows.iter().map(|d| d.first_time).max()?;
    let end = rows.iter().map(|d| d.first_time + d.complete.len()).min()?;
    if end <= start {
        return None;
    }
    // The observed positions: times intact in every design, and each design's row for them.
    let mut times = Vec::new();
    let mut row_of: Vec<Vec<usize>> = rows.iter().map(|_| Vec::new()).collect();
    let mut seen: Vec<usize> = vec![0; rows.len()];
    for (design, count) in rows.iter().zip(seen.iter_mut()) {
        *count = design.complete[..start - design.first_time].iter().filter(|c| **c).count();
    }
    for time in start..end {
        let mut usable = true;
        for design in rows {
            usable &= design.complete[time - design.first_time];
        }
        if usable {
            times.push(time);
            for ((design, count), out) in rows.iter().zip(&seen).zip(row_of.iter_mut()) {
                let before = design.complete[start - design.first_time..time - design.first_time]
                    .iter()
                    .filter(|c| **c)
                    .count();
                out.push(count + before);
            }
        }
    }
    if times.len() < 2 {
        return None;
    }
    let block = block_length.clamp(1, end - start);
    let mut block_weights = vec![0.0; (end - start).div_ceil(block)];
    let mut weights = Vec::with_capacity(times.len());
    bayesian_surface_draws(horizons, replicates, ctx, |refit, rng| {
        antecedent_kernels::fill_bayesian_bootstrap_weights(rng, &mut block_weights, false);
        weights.clear();
        weights.extend(times.iter().map(|t| block_weights[(t - start) / block]));
        refit.run_weighted_rows(horizons, &row_of, &weights)
    })
}

// Both Bayesian surfaces retain the same stream, cancellation and failure policy;
// callers supply the aligned or gapped block-weight construction.
fn bayesian_surface_draws(
    horizons: &[FittedHorizon],
    replicates: u32,
    ctx: &ExecutionContext,
    mut draw: impl FnMut(&mut SurfaceRefit, &mut antecedent_core::CausalRng) -> Option<Vec<f64>>,
) -> Option<SurfaceBootstrap> {
    let mut refit = SurfaceRefit::new(horizons);
    let mut draws = Vec::with_capacity(replicates as usize);
    let (mut attempted, mut cancelled) = (0u32, false);
    for replicate in 0..replicates {
        if ctx.cancellation.is_cancelled() {
            cancelled = true;
            break;
        }
        attempted += 1;
        let mut rng = ctx.rng.stream_for(
            antecedent_core::StreamDomain::TemporalBlock,
            antecedent_core::derive_stream(HORIZON_BAYES_STREAM, u64::from(replicate)),
        );
        if let Some(flat) = draw(&mut refit, &mut rng)
            && flat.iter().all(|x| x.is_finite())
        {
            draws.push(flat);
        }
    }
    finish_surface_draws(draws, attempted, cancelled, refit.ncols)
}

/// [`bootstrap_surface`] for horizons fit on a series with missing time points: one block plan
/// on the original window axis over the windows every horizon reads, keeping the times intact
/// in every horizon, with every horizon refit on those same times
/// ([`gapped_aligned_block_bootstrap`]).
pub(super) fn bootstrap_surface_gapped(
    horizons: &[FittedHorizon],
    rows: &[GappedAlignedRows],
    block_length: usize,
    replicates: u32,
    ctx: &ExecutionContext,
) -> Option<SurfaceBootstrap> {
    if replicates == 0 || horizons.is_empty() {
        return None;
    }
    let mut refit = SurfaceRefit::new(horizons);
    let boot = gapped_aligned_block_bootstrap(
        rows,
        block_length,
        replicates,
        HORIZON_BOOTSTRAP_STREAM,
        ctx,
        |maps| refit.run(horizons, maps),
    )?;
    refit.finish(boot)
}

/// Buffers and shape of the per-replicate refit of every horizon.
struct SurfaceRefit {
    ols_ws: LeastSquaresWorkspace,
    x_boot: Vec<f64>,
    y_boot: Vec<f64>,
    ncols: Vec<usize>,
}

impl SurfaceRefit {
    fn new(horizons: &[FittedHorizon]) -> Self {
        Self {
            ols_ws: LeastSquaresWorkspace::default(),
            x_boot: Vec::new(),
            y_boot: Vec::new(),
            ncols: horizons.iter().map(|fitted| fitted.prepared.design.ncols).collect(),
        }
    }

    /// Every horizon's coefficients and design column means on its resampled rows.
    fn run(&mut self, horizons: &[FittedHorizon], maps: &[Vec<usize>]) -> Option<Vec<f64>> {
        let mut flat = Vec::new();
        for (fitted, map) in horizons.iter().zip(maps) {
            let design = &fitted.prepared.design;
            let (n, p, m) = (design.nrows, design.ncols, map.len());
            if m <= p {
                return None;
            }
            self.x_boot.resize(m * p, 0.0);
            self.y_boot.resize(m, 0.0);
            for (i, &src) in map.iter().enumerate() {
                self.y_boot[i] = design.outcome[src];
            }
            for c in 0..p {
                let column = &design.matrix[c * n..(c + 1) * n];
                for (i, &src) in map.iter().enumerate() {
                    self.x_boot[c * m + i] = column[src];
                }
            }
            let fit = FaerBackend
                .least_squares(&self.x_boot, m, p, &self.y_boot, &mut self.ols_ws)
                .ok()?;
            flat.extend(fit.coefficients);
            flat.extend(
                (0..p).map(|c| self.x_boot[c * m..(c + 1) * m].iter().sum::<f64>() / m as f64),
            );
        }
        Some(flat)
    }

    /// Every horizon's weighted-least-squares coefficients and weighted design column means,
    /// the lag-aligned rows at series times `start..start + weights.len()` weighted by
    /// `weights`.
    fn run_weighted(
        &mut self,
        horizons: &[FittedHorizon],
        rows: &[AlignedRows],
        start: usize,
        weights: &[f64],
    ) -> Option<Vec<f64>> {
        let row_of: Vec<Vec<usize>> = horizons
            .iter()
            .zip(rows)
            .map(|(_, aligned)| {
                let offset = start.checked_sub(aligned.first_time)?;
                Some((0..weights.len()).map(|i| offset + i).collect())
            })
            .collect::<Option<_>>()?;
        self.run_weighted_rows(horizons, &row_of, weights)
    }

    /// [`Self::run_weighted`] on explicit rows: `row_of[h][i]` is the row of horizon `h`'s design
    /// that carries weight `weights[i]`.
    fn run_weighted_rows(
        &mut self,
        horizons: &[FittedHorizon],
        row_of: &[Vec<usize>],
        weights: &[f64],
    ) -> Option<Vec<f64>> {
        let m = weights.len();
        let total: f64 = weights.iter().sum();
        if !(total.is_finite() && total > 0.0) {
            return None;
        }
        let root: Vec<f64> = weights.iter().map(|w| w.sqrt()).collect();
        let mut flat = Vec::new();
        for (fitted, rows) in horizons.iter().zip(row_of) {
            let design = &fitted.prepared.design;
            let (n, p) = (design.nrows, design.ncols);
            if m <= p || rows.len() != m || rows.iter().any(|&r| r >= n) {
                return None;
            }
            self.x_boot.resize(m * p, 0.0);
            self.y_boot.resize(m, 0.0);
            for (i, &r) in root.iter().enumerate() {
                self.y_boot[i] = design.outcome[rows[i]] * r;
            }
            let mut means = Vec::with_capacity(p);
            for c in 0..p {
                let column = &design.matrix[c * n..(c + 1) * n];
                let mut weighted_sum = 0.0;
                for (i, &r) in root.iter().enumerate() {
                    let value = column[rows[i]];
                    self.x_boot[c * m + i] = value * r;
                    weighted_sum += weights[i] * value;
                }
                means.push(weighted_sum / total);
            }
            let fit = FaerBackend
                .least_squares(&self.x_boot, m, p, &self.y_boot, &mut self.ols_ws)
                .ok()?;
            flat.extend(fit.coefficients);
            flat.extend(means);
        }
        Some(flat)
    }

    fn finish(self, boot: RowBlockDraws) -> Option<SurfaceBootstrap> {
        finish_surface_draws(boot.draws, boot.attempted, boot.cancelled, self.ncols)
    }
}

// Unattempted replicates after cancellation are not failures. Both surface
// routes require two successful draws and limit failures among attempts.
fn finish_surface_draws(
    draws: Vec<Vec<f64>>,
    attempted: u32,
    cancelled: bool,
    ncols: Vec<usize>,
) -> Option<SurfaceBootstrap> {
    if draws.len() < 2 {
        return None;
    }
    let failed = f64::from(attempted) - draws.len() as f64;
    if failed / f64::from(attempted) > BOOTSTRAP_MAX_FAILURE_FRAC {
        return None;
    }
    Some(SurfaceBootstrap { draws, ncols, cancelled })
}

#[cfg(test)]
mod tests {
    use super::SurfaceBootstrap;

    #[test]
    fn surface_replicates_keep_the_horizon_split_a_draws_law_would_drop() {
        let reason = SurfaceBootstrap::declared_law_reason();
        assert!(reason.contains("column count"));
        assert!(reason.contains("Bayesian-bootstrap"));
    }
}

/// Unbiased sample SD of column `cell` across `draws`.
pub(super) fn sample_std_cell(draws: &[Vec<f64>], cell: usize) -> f64 {
    let column: Vec<f64> = draws.iter().map(|draw| draw[cell]).collect();
    antecedent_stats::sample_std(&column)
}
