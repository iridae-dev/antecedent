//! Run-aware temporal block resampling, v2.
//!
//! The primary generator consumes exactly one draw for each legacy block.
//! Whenever that block crosses a source-run boundary, each subsequent segment
//! uses a deterministic derived stream keyed by the primary draw, block index,
//! run index and segment index. A bootstrap segment starts within its source
//! run and wraps circularly within that run; an overall end-to-start wrap is a
//! distinct derived segment even for one run. Short runs are supported without
//! dropping samples. The effective weights deliberately differ from v1.

use crate::AttributionError;
use antecedent_core::execution::{AdmissionError, AdmissionLease};
use antecedent_core::{CausalRng, ExecutionContext, TemporalBudget, derive_stream};
use std::ops::{Deref, Range};

/// Version of the complete-window run-aware block and substream law.
pub const TEMPORAL_BLOCK_LAW_VERSION: u16 = 2;
const SEGMENT_DOMAIN: u64 = 0x7465_6d70_5f73_6567;

/// Sampled weights and the admission retained for their lifetime.
pub struct RunWeights {
    values: Vec<f64>,
    lease: AdmissionLease,
}
impl Deref for RunWeights {
    type Target = [f64];
    fn deref(&self) -> &Self::Target {
        &self.values
    }
}

/// Drawn compact row positions in block order and their retained admission.
pub struct RunRows {
    values: Vec<usize>,
    _lease: AdmissionLease,
}
impl Deref for RunRows {
    type Target = [usize];
    fn deref(&self) -> &Self::Target {
        &self.values
    }
}

fn setup(
    n: usize,
    runs: &[Range<usize>],
    block: usize,
    budget: &mut TemporalBudget,
    ctx: &ExecutionContext,
) -> Result<(usize, RunWeights), AttributionError> {
    if ctx.cancellation.is_cancelled() {
        return Err(AttributionError::Cancelled);
    }
    let run_work = u64::try_from(runs.len())
        .map_err(|_| AttributionError::Budget { message: "temporal run count overflow".into() })?;
    budget
        .charge_work(run_work)
        .map_err(|e| AttributionError::Budget { message: e.to_string() })?;
    let mut end = 0;
    for run in runs {
        if ctx.cancellation.is_cancelled() {
            return Err(AttributionError::Cancelled);
        }
        if run.start != end || run.start >= run.end || run.end > n {
            return Err(AttributionError::InvalidInput {
                message: "temporal runs must partition the compact rows",
            });
        }
        end = run.end;
    }
    if n == 0 || end != n || block == 0 {
        return Err(AttributionError::InvalidInput {
            message: "temporal block resampling needs nonempty rows and positive block length",
        });
    }
    let width = u64::from(usize::BITS - runs.len().leading_zeros());
    let work = u64::try_from(n).ok().and_then(|n| n.checked_mul(width + 8)).ok_or_else(|| {
        AttributionError::Budget { message: "temporal resampling work overflow".into() }
    })?;
    budget.charge_work(work).map_err(|e| AttributionError::Budget { message: e.to_string() })?;
    let per_row = (std::mem::size_of::<f64>() + std::mem::size_of::<usize>()) as u64;
    let bytes = u64::try_from(n)
        .ok()
        .and_then(|n| n.checked_mul(per_row))
        .and_then(|v| v.checked_add(1024))
        .ok_or_else(|| AttributionError::Budget {
            message: "temporal resampling bytes overflow".into(),
        })?;
    if bytes > budget.limits().max_bytes {
        return Err(AttributionError::Budget { message: "temporal resampling byte limit".into() });
    }
    let lease = ctx.acquire_admission(0, bytes).map_err(|e| match e {
        AdmissionError::Cancelled => AttributionError::Cancelled,
        other => AttributionError::Budget { message: other.to_string() },
    })?;
    let mut values = Vec::new();
    values.try_reserve_exact(n).map_err(|_| AttributionError::Budget {
        message: "temporal resampling allocation refused".into(),
    })?;
    for _ in 0..n {
        if ctx.cancellation.is_cancelled() {
            return Err(AttributionError::Cancelled);
        }
        values.push(0.0);
    }
    Ok((block.min(n), RunWeights { values, lease }))
}
fn segment_rng(
    primary: u64,
    replicate: u64,
    block: usize,
    run: usize,
    segment: usize,
) -> CausalRng {
    let mut key = derive_stream(SEGMENT_DOMAIN, replicate);
    key = derive_stream(key, primary);
    key = derive_stream(key, block as u64);
    key = derive_stream(key, run as u64);
    CausalRng::from_seed(derive_stream(key, segment as u64))
}
fn exponential(rng: &mut CausalRng) -> f64 {
    let mut value = [0.0];
    antecedent_kernels::fill_bayesian_bootstrap_weights(rng, &mut value, false);
    value[0]
}
fn run_at(runs: &[Range<usize>], row: usize) -> usize {
    runs.partition_point(|run| run.end <= row)
}

/// Bayesian block weights with separate draws for disconnected segments.
///
/// # Errors
/// Invalid run partitions, limits, or cancellation.
pub fn bayesian_run_weights(
    n: usize,
    block: usize,
    runs: &[Range<usize>],
    replicate: u64,
    rng: &mut CausalRng,
    budget: &mut TemporalBudget,
    ctx: &ExecutionContext,
) -> Result<RunWeights, AttributionError> {
    let (block, mut output) = setup(n, runs, block, budget, ctx)?;
    for (block_index, start) in (0..n).step_by(block).enumerate() {
        let end = start.saturating_add(block).min(n);
        let primary = exponential(rng);
        let mut row = start;
        let mut segment = 0;
        while row < end {
            if ctx.cancellation.is_cancelled() {
                return Err(AttributionError::Cancelled);
            }
            let run = run_at(runs, row);
            let until = runs[run].end.min(end);
            let weight = if segment == 0 {
                primary
            } else {
                let mut derived =
                    segment_rng(primary.to_bits(), replicate, block_index, run, segment);
                exponential(&mut derived)
            };
            for chunk in output.values[row..until].chunks_mut(1024) {
                if ctx.cancellation.is_cancelled() {
                    return Err(AttributionError::Cancelled);
                }
                chunk.fill(weight);
            }
            row = until;
            segment += 1;
        }
    }
    Ok(output)
}

/// Circular block counts, splitting disconnected run segments into independent
/// derived streams without changing the number of primary block draws.
///
/// # Errors
/// Invalid run partitions, limits, or cancellation.
pub fn bootstrap_run_counts(
    n: usize,
    block: usize,
    runs: &[Range<usize>],
    replicate: u64,
    rng: &mut CausalRng,
    budget: &mut TemporalBudget,
    ctx: &ExecutionContext,
) -> Result<RunWeights, AttributionError> {
    let (block, mut output) = setup(n, runs, block, budget, ctx)?;
    visit_bootstrap_rows(n, block, runs, replicate, rng, ctx, |row| output.values[row] += 1.0)?;
    Ok(output)
}
/// Draw compact row positions in their block order, preserving the primary
/// stream while deriving separate streams at disconnected run boundaries.
///
/// # Errors
/// Invalid runs, resource limits, or cancellation.
pub fn bootstrap_run_rows(
    n: usize,
    block: usize,
    runs: &[Range<usize>],
    replicate: u64,
    rng: &mut CausalRng,
    budget: &mut TemporalBudget,
    ctx: &ExecutionContext,
) -> Result<RunRows, AttributionError> {
    let (block, admitted) = setup(n, runs, block, budget, ctx)?;
    let mut values = Vec::new();
    values.try_reserve_exact(n).map_err(|_| AttributionError::Budget {
        message: "temporal resampling row allocation refused".into(),
    })?;
    visit_bootstrap_rows(n, block, runs, replicate, rng, ctx, |row| values.push(row))?;
    Ok(RunRows { values, _lease: admitted.lease })
}

/// Visit each drawn row in block order. `setup` has validated and admitted the run plan.
#[allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "the generator draws nonnegative indices within the admitted run"
)]
fn visit_bootstrap_rows(
    n: usize,
    block: usize,
    runs: &[Range<usize>],
    replicate: u64,
    rng: &mut CausalRng,
    ctx: &ExecutionContext,
    mut visit: impl FnMut(usize),
) -> Result<(), AttributionError> {
    let mut drawn = 0;
    let mut block_index = 0;
    while drawn < n {
        if ctx.cancellation.is_cancelled() {
            return Err(AttributionError::Cancelled);
        }
        let u = rng.next_f64();
        let start = ((u * n as f64) as usize).min(n - 1);
        let take = block.min(n - drawn);
        let mut consumed = 0;
        let mut segment = 0;
        while consumed < take {
            if ctx.cancellation.is_cancelled() {
                return Err(AttributionError::Cancelled);
            }
            let source =
                if consumed >= n - start { consumed - (n - start) } else { start + consumed };
            let run = run_at(runs, source);
            let segment_len = (runs[run].end - source).min(take - consumed);
            let chosen = if segment == 0 {
                source
            } else {
                let mut derived = segment_rng(u.to_bits(), replicate, block_index, run, segment);
                runs[run].start
                    + ((derived.next_f64() * (runs[run].end - runs[run].start) as f64) as usize)
                        .min(runs[run].end - runs[run].start - 1)
            };
            for offset in 0..segment_len {
                if ctx.cancellation.is_cancelled() {
                    return Err(AttributionError::Cancelled);
                }
                let len = runs[run].end - runs[run].start;
                let base = chosen - runs[run].start;
                let within =
                    if offset >= len - base { offset - (len - base) } else { base + offset };
                visit(runs[run].start + within);
            }
            consumed += segment_len;
            segment += 1;
        }
        drawn += take;
        block_index += 1;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::float_cmp, reason = "the test checks exact boundary values")]
    fn segmented_weights_keep_primary_draws_and_primary_stream_position() {
        let ctx = ExecutionContext::for_tests(4);
        let runs = [0..2, 2..5, 5..8];
        // Weights and the generator left behind, for a given replicate.
        let draw = |replicate: u64| {
            let mut budget = TemporalBudget::new(ctx.temporal_materialization_limits());
            let mut rng = CausalRng::from_seed(41);
            let weights =
                bayesian_run_weights(8, 4, &runs, replicate, &mut rng, &mut budget, &ctx).unwrap();
            (weights.to_vec(), rng)
        };
        let (actual, mut actual_rng) = draw(7);

        // One primary draw per block (two blocks of four rows), in order.
        let mut primary = CausalRng::from_seed(41);
        let first = antecedent_kernels::bayesian_bootstrap_weights(&mut primary, 1, false)[0];
        let second = antecedent_kernels::bayesian_bootstrap_weights(&mut primary, 1, false)[0];
        assert_eq!(&actual[0..2], &[first, first]);
        assert_eq!(actual[4], second);
        // A block crossing a run boundary gets a separate draw for each further segment.
        assert_eq!(actual[2], actual[3]);
        assert_eq!(&actual[5..8], &[actual[5]; 3]);
        assert_ne!(actual[2].to_bits(), first.to_bits());
        assert_ne!(actual[5].to_bits(), second.to_bits());
        // The primary generator advanced by exactly the block draws, however many segments.
        assert_eq!(actual_rng.next_u64(), primary.next_u64());

        // The derived segments are deterministic in the replicate; the primary draws are not
        // affected by it.
        let (again, _) = draw(7);
        assert_eq!(again, actual);
        let (other, _) = draw(8);
        assert_eq!(&other[0..2], &actual[0..2]);
        assert_eq!(other[4], actual[4]);
        assert_ne!(other[2].to_bits(), actual[2].to_bits());
    }

    #[test]
    #[allow(clippy::float_cmp, reason = "the test checks exact boundary values")]
    fn block_counts_preserve_mass_and_primary_draw_count_after_splits() {
        let ctx = ExecutionContext::for_tests(4);
        let mut budget = TemporalBudget::new(ctx.temporal_materialization_limits());
        let mut split_rng = CausalRng::from_seed(9);
        let counts =
            bootstrap_run_counts(10, 4, &[0..3, 3..7, 7..10], 7, &mut split_rng, &mut budget, &ctx)
                .unwrap();
        assert_eq!(counts.iter().sum::<f64>(), 10.0);
        assert!(counts.iter().all(|n| *n >= 0.0 && n.fract() == 0.0));
        let mut original_rng = CausalRng::from_seed(9);
        for _ in 0..3 {
            let _ = original_rng.next_f64();
        }
        assert_eq!(split_rng.next_u64(), original_rng.next_u64());
        let mut rows_rng = CausalRng::from_seed(9);
        let rows =
            bootstrap_run_rows(10, 4, &[0..3, 3..7, 7..10], 7, &mut rows_rng, &mut budget, &ctx)
                .unwrap();
        let mut from_rows = [0.0; 10];
        for &row in rows.iter() {
            from_rows[row] += 1.0;
        }
        assert_eq!(&*counts, &from_rows);
        let _ = rows_rng.next_u64();
        assert_eq!(rows_rng.next_u64(), split_rng.next_u64());
    }
    #[test]
    #[allow(
        clippy::single_range_in_vec_init,
        reason = "the fixture explicitly supplies one contiguous run"
    )]
    #[allow(
        clippy::cast_sign_loss,
        reason = "the generator draws nonnegative indices within the admitted run"
    )]
    fn single_run_wrap_keeps_mass_and_does_not_advance_the_primary_stream() {
        // A start past row 0 forces the block to wrap from the end of the run back to its start.
        let seed = (0..100_u64)
            .find(|&seed| {
                let mut r = CausalRng::from_seed(seed);
                (r.next_f64() * 3.0) as usize > 0
            })
            .unwrap();
        let ctx = ExecutionContext::for_tests(0);
        let draw = || {
            let mut budget = TemporalBudget::new(ctx.temporal_materialization_limits());
            let mut rng = CausalRng::from_seed(seed);
            let counts =
                bootstrap_run_counts(3, 3, &[0..3], 5, &mut rng, &mut budget, &ctx).unwrap();
            (counts.to_vec(), rng)
        };
        let (result, mut rng) = draw();
        assert_eq!(result.iter().sum::<f64>().to_bits(), 3.0_f64.to_bits());
        assert_eq!(draw().0, result, "the wrap is deterministic");
        // The wrap segment is drawn from a derived stream: the primary generator only advanced
        // by the one block draw.
        let mut primary = CausalRng::from_seed(seed);
        let _ = primary.next_f64();
        assert_eq!(rng.next_u64(), primary.next_u64());
    }

    #[test]
    #[allow(
        clippy::single_range_in_vec_init,
        reason = "the fixture explicitly supplies one contiguous run"
    )]
    fn one_row_runs_and_retained_lease_remain_bounded() {
        let pool = antecedent_core::execution::AdmissionPool::fixed(1, 4096);
        let ctx = ExecutionContext::for_tests(0).with_admission(pool.clone());
        let mut budget = TemporalBudget::new(ctx.temporal_materialization_limits());
        let before = pool.available().bytes();
        let mut rng = CausalRng::from_seed(17);
        let result =
            bootstrap_run_counts(4, 4, &[0..1, 1..2, 2..3, 3..4], 2, &mut rng, &mut budget, &ctx)
                .unwrap();
        assert_eq!(&*result, &[1.0; 4]);
        assert!(pool.available().bytes() < before);
        drop(result);
        assert_eq!(pool.available().bytes(), before);
        let rows =
            bootstrap_run_rows(4, 4, &[0..1, 1..2, 2..3, 3..4], 2, &mut rng, &mut budget, &ctx)
                .unwrap();
        assert!(pool.available().bytes() < before);
        drop(rows);
        assert_eq!(pool.available().bytes(), before);
        assert!(matches!(
            bootstrap_run_counts(500, 1, &[0..500], 2, &mut rng, &mut budget, &ctx),
            Err(AttributionError::Budget { .. })
        ));
        assert_eq!(pool.available().bytes(), before);
        ctx.cancellation.cancel();
        assert!(matches!(
            bayesian_run_weights(4, 2, &[0..4], 0, &mut rng, &mut budget, &ctx),
            Err(AttributionError::Cancelled)
        ));
        assert!(matches!(
            bootstrap_run_counts(4, 2, &[0..4], 0, &mut rng, &mut budget, &ctx),
            Err(AttributionError::Cancelled)
        ));
        assert!(matches!(
            bootstrap_run_rows(4, 2, &[0..4], 0, &mut rng, &mut budget, &ctx),
            Err(AttributionError::Cancelled)
        ));
        assert_eq!(pool.available().bytes(), before);
    }
}
