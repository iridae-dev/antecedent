//! The bootstrap of a discrete table drawn as cell counts rather than row indexes.
//!
//! `n` iid row draws put `Multinomial(n, p̂)` rows in the cells of the table, and a cell-count
//! statistic reads the rows only through those counts, so a replicate can be drawn and
//! evaluated at a cost in the number of cells instead of `n`. The loops here mirror the row
//! loops in [`super::rows`]: the replicate stream is keyed by the same
//! `derive_stream(stream_base, replicate)`, cancellation stops the loop the same way, and a
//! replicate that yields no finite value counts as failed. One replicate evaluates several
//! statistics (one per curve level) on the same drawn table, each with its own failure count.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CausalRng, ExecutionContext, StreamDomain, derive_stream};

use super::{BootstrapSeResult, finalize_bootstrap_se_ex};
use crate::error::EstimationError;
use crate::util::scratch::admit_bootstrap_scratch;

/// Per-replicate draw: fill the buffer with one count per cell from the replicate's stream.
pub(crate) type DrawCounts<'a> = &'a (dyn Fn(&mut CausalRng, &mut Vec<u64>) + Sync);
/// Per-replicate evaluation of every statistic on the drawn counts (`None` = failed).
pub(crate) type EvaluateCounts<'a> =
    &'a (dyn Fn(&[u64]) -> Result<Vec<Option<f64>>, EstimationError> + Sync);

/// The bootstrap standard errors of `width` statistics evaluated on `replicates` count tables.
///
/// # Errors
///
/// Scratch admission refusal, or an evaluation error (which aborts the bootstrap, as a row
/// replicate's error does).
pub(crate) fn bootstrap_cell_counts(
    ctx: &ExecutionContext,
    replicates: u32,
    stream_base: u64,
    (cells, width): (usize, usize),
    draw: DrawCounts<'_>,
    evaluate: EvaluateCounts<'_>,
) -> Result<Vec<BootstrapSeResult>, EstimationError> {
    let cancelled =
        || (0..width).map(|_| finalize_bootstrap_se_ex(&[], 0, true, false)).collect::<Vec<_>>();
    if replicates == 0 || cells == 0 {
        return Ok(vec![BootstrapSeResult::skipped(); width]);
    }
    if ctx.cancellation.is_cancelled() {
        return Ok(cancelled());
    }
    let n_rep = replicates as usize;
    let Some(scratch) = admit_bootstrap_scratch(ctx, cells.saturating_mul(2), n_rep)? else {
        return Ok(cancelled());
    };
    let workers = scratch.workers();
    if ctx.cancellation.is_cancelled() {
        return Ok(cancelled());
    }
    let one = |r: usize, buffer: &mut Vec<u64>| -> Result<Vec<Option<f64>>, EstimationError> {
        let mut rng =
            ctx.rng.stream_for(StreamDomain::Resample, derive_stream(stream_base, r as u64));
        draw(&mut rng, buffer);
        let mut values = evaluate(buffer)?;
        values.resize(width, None);
        for value in &mut values {
            *value = value.filter(|v| v.is_finite());
        }
        Ok(values)
    };
    let mut per_replicate: Vec<Option<Vec<Option<f64>>>> = Vec::with_capacity(n_rep);
    let mut stopped = false;
    if workers > 1 {
        let first_cancel = std::sync::atomic::AtomicUsize::new(usize::MAX);
        let values = ctx.map_indexed_with_scratch_if_free(
            n_rep,
            Vec::<u64>::new,
            |r, inner, buffer: &mut Vec<u64>| {
                if inner.cancellation.is_cancelled() {
                    first_cancel.fetch_min(r, std::sync::atomic::Ordering::Relaxed);
                    return Ok::<Option<Vec<Option<f64>>>, EstimationError>(None);
                }
                one(r, buffer).map(Some)
            },
        )?;
        let stop = first_cancel.load(std::sync::atomic::Ordering::Relaxed);
        stopped = stop != usize::MAX || ctx.cancellation.is_cancelled();
        per_replicate.extend(values.into_iter().take(stop.min(n_rep)));
    } else {
        let mut buffer = Vec::new();
        for r in 0..n_rep {
            if ctx.cancellation.is_cancelled() {
                stopped = true;
                break;
            }
            per_replicate.push(Some(one(r, &mut buffer)?));
            if let Some(progress) = &ctx.progress {
                progress.report((r + 1) as f64 / n_rep as f64, "bootstrap");
            }
            if ctx.cancellation.is_cancelled() {
                stopped = true;
                break;
            }
        }
    }
    let attempted = u32::try_from(per_replicate.iter().flatten().count()).unwrap_or(u32::MAX);
    Ok((0..width)
        .map(|level| {
            let ates: Vec<f64> = per_replicate
                .iter()
                .flatten()
                .filter_map(|values| values.get(level).copied().flatten())
                .collect();
            finalize_bootstrap_se_ex(&ates, attempted, stopped, false)
        })
        .collect())
}
