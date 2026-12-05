//! Quote structural state and work against the execution before a procedure is entered.
//!
//! A miss is a [`SearchReceipt`]. Its summary names the bound, the consumed work, and what
//! was not entered. The procedure is not entered, so the consumed counts are absent.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::execution::{AdmissionError, AdmissionLease, ExecutionContext};
use antecedent_core::{SearchBudget, SearchLimits, SearchReceipt, SearchStop};

/// An execution with no declared byte limit. Any representable quote is admitted.
#[must_use]
pub fn open_execution() -> ExecutionContext {
    ExecutionContext::for_tests(0)
}

/// Receipt for a quote that cannot be represented. The procedure was not entered.
#[must_use]
pub fn unrepresentable_quote(unevaluated: &str) -> SearchReceipt {
    SearchReceipt {
        stop: SearchStop::Operations,
        operations_limit: 1,
        depth_limit: 1,
        memory_limit_bytes: Some(0),
        operations_consumed: None,
        depth_reached: None,
        explored: Vec::new(),
        unevaluated: vec![unevaluated.to_owned()],
    }
}

/// Admit `quoted_operations` at one level over `bytes` of live state, and lease those bytes.
///
/// The operation limit is `operation_limit` (at least one). Memory is the context's pool,
/// or unlimited when the pool declares none. Hold the lease for the work.
///
/// # Errors
///
/// The receipt of a stop before the work is entered.
pub fn admit_execution_quote(
    ctx: &ExecutionContext,
    operation_limit: u64,
    quoted_operations: u64,
    bytes: u64,
    unevaluated: &str,
) -> Result<AdmissionLease, SearchReceipt> {
    let memory = ctx.memory_limit_bytes().unwrap_or(u64::MAX);
    let operations = usize::try_from(operation_limit).unwrap_or(usize::MAX).max(1);
    let budget = match SearchBudget::with_memory(SearchLimits { operations, depth: 1 }, memory, ctx)
    {
        Ok(budget) => budget,
        Err(mut receipt) => {
            receipt.unevaluated = vec![unevaluated.to_owned()];
            return Err(receipt);
        }
    };
    if let Err(stop) = budget.admits(1, bytes, quoted_operations) {
        return Err(budget.receipt(stop, Vec::new(), vec![unevaluated.to_owned()]));
    }
    budget
        .lease_storage(bytes)
        .map_err(|stop| budget.receipt(stop, Vec::new(), vec![unevaluated.to_owned()]))
}

/// Admit the quote without leasing. The caller keeps its own leases.
///
/// # Errors
///
/// The receipt of a stop before the work is entered.
pub fn probe_execution_quote(
    ctx: &ExecutionContext,
    operation_limit: u64,
    quoted_operations: u64,
    bytes: u64,
    unevaluated: &str,
) -> Result<(), SearchReceipt> {
    let memory = ctx.memory_limit_bytes().unwrap_or(u64::MAX);
    let operations = usize::try_from(operation_limit).unwrap_or(usize::MAX).max(1);
    let budget = match SearchBudget::with_memory(SearchLimits { operations, depth: 1 }, memory, ctx)
    {
        Ok(budget) => budget,
        Err(mut receipt) => {
            receipt.unevaluated = vec![unevaluated.to_owned()];
            return Err(receipt);
        }
    };
    budget
        .admits(1, bytes, quoted_operations)
        .map_err(|stop| budget.receipt(stop, Vec::new(), vec![unevaluated.to_owned()]))
}

/// Whether the quote would be admitted, without leasing and without treating cancellation as a
/// size miss. Cancellation is `Ok` so a caller that already reports cancellation can enter and
/// report it.
#[must_use]
pub fn execution_quote_fits(
    ctx: &ExecutionContext,
    operation_limit: u64,
    quoted_operations: u64,
    bytes: u64,
) -> bool {
    if ctx.cancellation.is_cancelled() {
        return true;
    }
    let memory = ctx.memory_limit_bytes().unwrap_or(u64::MAX);
    let operations = usize::try_from(operation_limit).unwrap_or(usize::MAX).max(1);
    let Ok(budget) = SearchBudget::with_memory(SearchLimits { operations, depth: 1 }, memory, ctx)
    else {
        return false;
    };
    budget.admits(1, bytes, quoted_operations).is_ok()
}

/// Bytes leased for one quoted piece of work. Dropping the hold releases them.
///
/// A later [`WorkLease::charge`] of a larger quote leases only the growth, so a subdivision
/// can raise its quote without giving the bytes back in between. The growth is folded into
/// the lease already held on that pool, so the hold is one admission per pool however many
/// times it is charged, and dropping it after any number of charges is one release.
#[must_use = "dropping the hold releases the quote"]
pub struct WorkLease {
    /// One live lease per admission pool charged. Their byte sum is the quote charged so far.
    #[allow(dead_code, reason = "retained so drop releases the quote")]
    leases: Vec<AdmissionLease>,
    /// The execution with no byte limit that charges without a context draw on, made once.
    open: Option<ExecutionContext>,
    held: u64,
}

impl WorkLease {
    /// A hold that has leased nothing.
    pub fn new() -> Self {
        Self { leases: Vec::new(), open: None, held: 0 }
    }

    /// Lease `operations` of work over `state_bytes` of live state.
    ///
    /// The quote is `operations * 16 + state_bytes`. Absent `ctx` is an execution with no
    /// byte limit. Bytes already held by this lease stay held when the quote is refused.
    ///
    /// # Errors
    ///
    /// The receipt of a stop before the additional bytes are leased.
    pub fn charge(
        &mut self,
        ctx: Option<&ExecutionContext>,
        operations: u64,
        state_bytes: u64,
        unevaluated: &str,
    ) -> Result<(), SearchReceipt> {
        let Some(bytes) = operations.checked_mul(16).and_then(|tail| tail.checked_add(state_bytes))
        else {
            return Err(unrepresentable_quote(unevaluated));
        };
        if bytes <= self.held {
            return Ok(());
        }
        let host = match ctx {
            Some(ctx) => ctx,
            None => self.open.get_or_insert_with(open_execution),
        };
        probe_execution_quote(host, operations.max(1), operations, bytes, unevaluated)?;
        let delta = bytes - self.held;
        let mut lease = host
            .acquire_admission(0, delta)
            .map_err(|error| admission_receipt(host, unevaluated, error))?;
        // Fold the growth into the lease already held on this pool; a lease on a pool this
        // hold has not charged yet is kept as that pool's lease.
        for held in &self.leases {
            match held.absorb(lease) {
                Ok(()) => {
                    self.held = bytes;
                    return Ok(());
                }
                Err(unabsorbed) => lease = unabsorbed,
            }
        }
        self.leases.push(lease);
        self.held = bytes;
        Ok(())
    }
}

impl Default for WorkLease {
    fn default() -> Self {
        Self::new()
    }
}

fn admission_receipt(
    ctx: &ExecutionContext,
    unevaluated: &str,
    error: AdmissionError,
) -> SearchReceipt {
    let stop = match error {
        AdmissionError::Cancelled => SearchStop::Cancelled,
        _ => SearchStop::Memory,
    };
    let memory = ctx.memory_limit_bytes().unwrap_or(u64::MAX);
    match SearchBudget::with_memory(SearchLimits { operations: 1, depth: 1 }, memory, ctx) {
        Ok(budget) => budget.receipt(stop, Vec::new(), vec![unevaluated.to_owned()]),
        Err(mut receipt) => {
            receipt.stop = stop;
            receipt.unevaluated = vec![unevaluated.to_owned()];
            receipt
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use antecedent_core::execution::AdmissionPool;

    fn pool_context(bytes: u64) -> (ExecutionContext, AdmissionPool) {
        let pool = AdmissionPool::fixed(1, bytes);
        (ExecutionContext::for_tests(0).with_admission(pool.clone()), pool)
    }

    #[test]
    fn growing_charges_hold_one_lease_and_release_the_exact_total() {
        let (ctx, pool) = pool_context(10_000);
        let mut hold = WorkLease::new();
        // Quotes 16 + 4, then 32 + 10, then a smaller one that leases nothing.
        hold.charge(Some(&ctx), 1, 4, "step").unwrap();
        assert_eq!(pool.available().bytes(), 10_000 - 20);
        hold.charge(Some(&ctx), 2, 10, "step").unwrap();
        assert_eq!(pool.available().bytes(), 10_000 - 42);
        hold.charge(Some(&ctx), 1, 0, "step").unwrap();
        assert_eq!(pool.available().bytes(), 10_000 - 42);
        assert_eq!(hold.leases.len(), 1);
        assert_eq!(hold.leases[0].remainder().bytes(), 42);
        assert_eq!(hold.held, 42);
        drop(hold);
        assert_eq!(pool.available().bytes(), 10_000);
    }

    #[test]
    fn each_charge_is_refused_at_the_limit_and_keeps_what_is_held() {
        // The quote is checked against the byte limit, and only the growth against what the
        // pool still has free, at every charge.
        let (ctx, pool) = pool_context(100);
        let other = ctx.acquire_admission(0, 30).unwrap();
        let mut hold = WorkLease::new();
        hold.charge(Some(&ctx), 2, 18, "step").unwrap();
        assert_eq!(pool.available().bytes(), 20);
        // 70 bytes fit the limit, but the 20 more are exactly what is free.
        hold.charge(Some(&ctx), 4, 6, "step").unwrap();
        assert_eq!(pool.available().bytes(), 0);
        // 71 bytes would need one more than the pool has free.
        let refused = hold.charge(Some(&ctx), 4, 7, "step").unwrap_err();
        assert_eq!(refused.stop, SearchStop::Memory);
        assert_eq!(refused.unevaluated, vec!["step".to_owned()]);
        assert_eq!(hold.held, 70);
        assert_eq!(pool.available().bytes(), 0);
        drop(other);
        // A quote above the limit is refused before anything is leased.
        let refused = hold.charge(Some(&ctx), 7, 0, "big").unwrap_err();
        assert_eq!(refused.stop, SearchStop::Memory);
        assert_eq!(pool.available().bytes(), 30);
        hold.charge(Some(&ctx), 6, 4, "step").unwrap();
        assert_eq!(pool.available().bytes(), 0);
        drop(hold);
        assert_eq!(pool.available().bytes(), 100);
    }

    #[test]
    fn a_cancelled_execution_refuses_growth_and_keeps_what_is_held() {
        let (ctx, pool) = pool_context(1_000);
        let mut hold = WorkLease::new();
        hold.charge(Some(&ctx), 1, 0, "step").unwrap();
        ctx.cancellation.cancel();
        let refused = hold.charge(Some(&ctx), 2, 0, "step").unwrap_err();
        assert_eq!(refused.stop, SearchStop::Cancelled);
        assert_eq!(pool.available().bytes(), 1_000 - 16);
        drop(hold);
        assert_eq!(pool.available().bytes(), 1_000);
    }

    #[test]
    fn charges_on_two_pools_hold_one_lease_each() {
        let (first, first_pool) = pool_context(1_000);
        let (second, second_pool) = pool_context(1_000);
        let mut hold = WorkLease::new();
        hold.charge(Some(&first), 1, 0, "step").unwrap();
        hold.charge(Some(&second), 2, 0, "step").unwrap();
        hold.charge(Some(&first), 3, 0, "step").unwrap();
        hold.charge(None, 4, 0, "step").unwrap();
        hold.charge(None, 5, 0, "step").unwrap();
        assert_eq!(hold.leases.len(), 3);
        assert_eq!(first_pool.available().bytes(), 1_000 - 16 - 16);
        assert_eq!(second_pool.available().bytes(), 1_000 - 16);
        let total: u64 = hold.leases.iter().map(|lease| lease.remainder().bytes()).sum();
        assert_eq!(total, 80);
        drop(hold);
        assert_eq!(first_pool.available().bytes(), 1_000);
        assert_eq!(second_pool.available().bytes(), 1_000);
    }

    #[test]
    fn many_charges_drop_in_linear_time() {
        // One lease per charge made the drop quadratic in the number of charges; a hold
        // folds every charge into one lease, so 200,000 charges drop at once.
        let (ctx, pool) = pool_context(u64::MAX - 1);
        let started = std::time::Instant::now();
        let mut hold = WorkLease::new();
        for operations in 1..=200_000 {
            hold.charge(Some(&ctx), operations, 0, "step").unwrap();
        }
        assert_eq!(hold.leases.len(), 1);
        drop(hold);
        assert_eq!(pool.available().bytes(), u64::MAX - 1);
        let elapsed = started.elapsed();
        assert!(elapsed < std::time::Duration::from_secs(10), "{elapsed:?}");
    }
}
