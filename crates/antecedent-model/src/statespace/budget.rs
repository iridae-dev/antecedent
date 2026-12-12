//! Work and memory admission for the state-space kernels.
//!
//! Every entry point quotes its dominant work against the execution context's composition
//! work limit and its storage against the memory limit before allocating, and holds an
//! admission lease for the bytes while it runs. No size is capped here beyond what the
//! context declares.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;
use antecedent_core::execution::AdmissionLease;

use crate::error::{ModelError, admission_error};

const WORK_MESSAGE: &str = "state-space work exceeds the composition work limit";
const MEMORY_MESSAGE: &str = "state-space storage exceeds the memory limit";

pub(super) fn check_cancelled(ctx: &ExecutionContext) -> Result<(), ModelError> {
    if ctx.cancellation.is_cancelled() { Err(ModelError::Cancelled) } else { Ok(()) }
}

fn to_u64(value: u128) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

/// Bytes of `count` doubles.
pub(super) fn f64_bytes(count: u128) -> u128 {
    count.saturating_mul(8)
}

/// Refuse `work` over the composition work limit and `bytes` over the memory limit, observing
/// cancellation first; returns the bytes as `u64` (saturating).
fn check_limits(ctx: &ExecutionContext, work: u128, bytes: u128) -> Result<u64, ModelError> {
    check_cancelled(ctx)?;
    let work_limit = ctx.composition_work_limit();
    if work > u128::from(work_limit) {
        return Err(ModelError::WorkLimit {
            message: WORK_MESSAGE,
            required_work: to_u64(work),
            limit_work: work_limit,
        });
    }
    let required = to_u64(bytes);
    if let Some(limit) = ctx.memory_limit_bytes() {
        if bytes > u128::from(limit) {
            return Err(ModelError::ResourceLimit {
                message: MEMORY_MESSAGE,
                required_bytes: required,
                limit_bytes: limit,
            });
        }
    }
    Ok(required)
}

/// Quote `work` and `bytes` against the context without holding anything: the same refusals as
/// [`admit`], and a refusal when the pool's free bytes are fewer than `bytes`.
pub(super) fn quote(ctx: &ExecutionContext, work: u128, bytes: u128) -> Result<(), ModelError> {
    let required = check_limits(ctx, work, bytes)?;
    let available = ctx.admission().available().bytes();
    if required > available {
        return Err(ModelError::ResourceLimit {
            message: MEMORY_MESSAGE,
            required_bytes: required,
            limit_bytes: available,
        });
    }
    Ok(())
}

/// [`quote`] when a context is given; no limit applies without one.
pub(super) fn quote_in(
    ctx: Option<&ExecutionContext>,
    work: u128,
    bytes: u128,
) -> Result<(), ModelError> {
    match ctx {
        Some(ctx) => quote(ctx, work, bytes),
        None => Ok(()),
    }
}

/// Dominant work and storage of the passes of a nowcast on an augmented state of `n`
/// coordinates (`nb` of them base states) with `r` disturbances over `horizon` periods and
/// `rows` observed rows: three passes of the forward recursion, and the dense working sets.
pub(super) fn run_quote(
    n: usize,
    nb: usize,
    r: usize,
    horizon: usize,
    rows: usize,
) -> (u128, u128) {
    let (n, nb, r) = (n as u128, nb as u128, r as u128);
    let (horizon, rows) = (horizon as u128, rows as u128);
    let square = n.saturating_mul(n);
    let cube = square.saturating_mul(n);
    let work = horizon
        .saturating_mul(cube.saturating_mul(2).saturating_add(square.saturating_mul(r)))
        .saturating_add(rows.saturating_mul(square).saturating_mul(6))
        .saturating_mul(3);
    let bytes = square
        .saturating_mul(64)
        .saturating_add(
            horizon.saturating_mul(nb.saturating_mul(nb.saturating_add(1))).saturating_mul(16),
        )
        .saturating_add(rows.saturating_mul(n).saturating_mul(16));
    (work, bytes)
}

/// Quote `work` (logical operations) and `bytes` and take the byte lease.
///
/// Refuses before anything is allocated with [`ModelError::WorkLimit`] when the work exceeds
/// the composition work limit, or with [`ModelError::ResourceLimit`] when the bytes exceed the
/// memory limit or the pool's free bytes. Cancellation is observed first.
pub(super) fn admit(
    ctx: &ExecutionContext,
    work: u128,
    bytes: u128,
) -> Result<AdmissionLease, ModelError> {
    let required = check_limits(ctx, work, bytes)?;
    ctx.acquire_admission(0, required).map_err(|error| {
        admission_error(error, MEMORY_MESSAGE, required, || ctx.admission().available().bytes())
    })
}

/// Dominant work of one forward pass over `horizon` periods: the dense time update
/// (`2 n^3 + n^2 r`) per period and the scalar updates (`6 n^2 + 2 n nnz`) per row.
pub(super) fn forward_work(n: usize, r: usize, horizon: usize, rows: usize, nnz: usize) -> u128 {
    let n = n as u128;
    let per_period = n.saturating_mul(n).saturating_mul(n).saturating_mul(2)
        + n.saturating_mul(n).saturating_mul(r as u128);
    let per_scalar = n.saturating_mul(n).saturating_mul(6);
    (horizon as u128)
        .saturating_mul(per_period)
        .saturating_add((rows as u128).saturating_mul(per_scalar))
        .saturating_add(n.saturating_mul(nnz as u128).saturating_mul(2))
}

/// Dominant work of one backward pass: `T' N T` (`2 n^3`) per period, the state covariance
/// (`nb n^2`), and the scalar updates of `N` (`4 n^2`) per row.
pub(super) fn backward_work(n: usize, nb: usize, horizon: usize, rows: usize) -> u128 {
    let n = n as u128;
    let per_period = n
        .saturating_mul(n)
        .saturating_mul(n)
        .saturating_mul(2)
        .saturating_add(n.saturating_mul(n).saturating_mul(nb as u128).saturating_mul(2));
    (horizon as u128)
        .saturating_mul(per_period)
        .saturating_add((rows as u128).saturating_mul(n.saturating_mul(n).saturating_mul(4)))
}

/// Extra work of the lag-one smoothed covariances: three `n^3` products per period.
pub(super) fn lag_one_work(n: usize, horizon: usize) -> u128 {
    let n = n as u128;
    (horizon as u128).saturating_mul(n.saturating_mul(n).saturating_mul(n).saturating_mul(3))
}

/// Work of `draws` simulation-smoother draws: per period a transition fill and product
/// (`2 n^2`), the shock product (`n r`), and per row the scalar passes (`4 n`).
pub(super) fn draw_work(
    n: usize,
    r: usize,
    horizon: usize,
    rows: usize,
    nnz: usize,
    draws: usize,
) -> u128 {
    let n = n as u128;
    let per_period =
        n.saturating_mul(n).saturating_mul(4) + n.saturating_mul(r as u128).saturating_mul(2);
    let per_draw = (horizon as u128)
        .saturating_mul(per_period)
        .saturating_add((rows as u128).saturating_mul(n.saturating_mul(4)))
        .saturating_add((nnz as u128).saturating_mul(4));
    per_draw.saturating_mul(draws as u128)
}

/// Bytes of the retained gains and scalar records of the tape: `n + 5` doubles per row.
pub(super) fn tape_bytes(n: usize, rows: usize) -> u128 {
    f64_bytes((rows as u128).saturating_mul(n as u128 + 5))
}

/// Bytes of the predicted `(a_t, P_t)` retained at every `interval`-th period of `horizon`,
/// plus one recomputed block of `interval` periods when `interval > 1`.
pub(super) fn state_store_bytes(n: usize, horizon: usize, interval: usize) -> u128 {
    let per_period = (n as u128).saturating_mul(n as u128 + 1);
    if interval <= 1 {
        return f64_bytes((horizon as u128).saturating_mul(per_period));
    }
    let stored = (horizon as u128).div_ceil(interval as u128);
    f64_bytes((stored + interval as u128).saturating_mul(per_period))
}

/// The checkpoint interval for the retained filter states: 1 (every `P_t` stored) when that
/// fits next to `other_bytes` within the memory limit, otherwise `ceil(sqrt(horizon))`, which
/// minimises checkpoints plus one recomputed block.
///
/// # Errors
/// [`ModelError::ResourceLimit`] when even the checkpointed plan does not fit.
pub(super) fn plan_checkpoints(
    n: usize,
    horizon: usize,
    other_bytes: u128,
    limit: Option<u64>,
) -> Result<usize, ModelError> {
    let Some(limit) = limit else {
        return Ok(1);
    };
    let limit = u128::from(limit);
    if other_bytes.saturating_add(state_store_bytes(n, horizon, 1)) <= limit {
        return Ok(1);
    }
    let mut interval = 2usize;
    while interval.saturating_mul(interval) < horizon {
        interval += 1;
    }
    let required = other_bytes.saturating_add(state_store_bytes(n, horizon, interval));
    if required <= limit {
        Ok(interval)
    } else {
        Err(ModelError::ResourceLimit {
            message: MEMORY_MESSAGE,
            required_bytes: to_u64(required),
            limit_bytes: to_u64(limit),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_plan_is_full_when_it_fits_and_sqrt_when_it_does_not() {
        // n = 3, horizon = 100: full storage is 100 * 3 * 4 doubles = 9600 bytes.
        assert_eq!(plan_checkpoints(3, 100, 0, None).expect("unbounded"), 1);
        assert_eq!(plan_checkpoints(3, 100, 0, Some(9_600)).expect("fits"), 1);
        // 9599 bytes does not fit; interval 10: (10 + 10) * 12 doubles = 1920 bytes.
        assert_eq!(plan_checkpoints(3, 100, 0, Some(9_599)).expect("checkpointed"), 10);
        // Below the checkpointed need it refuses.
        assert!(matches!(
            plan_checkpoints(3, 100, 0, Some(1_000)),
            Err(ModelError::ResourceLimit { .. })
        ));
    }

    #[test]
    fn admission_refuses_work_and_memory_before_allocating() {
        let ctx = ExecutionContext::for_tests(1).with_composition_work_limit(100);
        assert_eq!(
            admit(&ctx, 101, 8).err(),
            Some(ModelError::WorkLimit {
                message: WORK_MESSAGE,
                required_work: 101,
                limit_work: 100
            })
        );
        assert!(admit(&ctx, 100, 8).is_ok());
        let ctx = ExecutionContext::for_tests(1).with_memory_limit(Some(64));
        assert!(matches!(admit(&ctx, 1, 65), Err(ModelError::ResourceLimit { .. })));
    }

    #[test]
    fn a_quote_refuses_like_an_admission_and_holds_nothing() {
        let ctx = ExecutionContext::for_tests(1)
            .with_composition_work_limit(100)
            .with_memory_limit(Some(64));
        assert_eq!(
            quote(&ctx, 101, 8).err(),
            Some(ModelError::WorkLimit {
                message: WORK_MESSAGE,
                required_work: 101,
                limit_work: 100
            })
        );
        assert_eq!(
            quote(&ctx, 1, 65).err(),
            Some(ModelError::ResourceLimit {
                message: MEMORY_MESSAGE,
                required_bytes: 65,
                limit_bytes: 64
            })
        );
        let before = ctx.admission().available().bytes();
        assert!(quote(&ctx, 100, 64).is_ok());
        assert_eq!(ctx.admission().available().bytes(), before);
        assert!(quote_in(None, u128::MAX, u128::MAX).is_ok());
        assert!(quote_in(Some(&ctx), 101, 8).is_err());
    }

    #[test]
    fn a_quote_observes_cancellation_first() {
        let ctx = ExecutionContext::for_tests(1);
        ctx.cancellation.cancel();
        assert_eq!(quote(&ctx, 1, 1).err(), Some(ModelError::Cancelled));
    }

    #[test]
    fn the_run_quote_counts_three_forward_passes_and_the_working_sets() {
        // n = 2, nb = 1, r = 1, horizon = 3, rows = 2.
        // Work: 3 * (3 * (2 * 8 + 4 * 1) + 2 * 4 * 6) = 3 * (60 + 48) = 324.
        // Bytes: 4 * 64 + 3 * (1 * 2) * 16 + 2 * 2 * 16 = 256 + 96 + 64 = 416.
        assert_eq!(run_quote(2, 1, 1, 3, 2), (324, 416));
    }
}
