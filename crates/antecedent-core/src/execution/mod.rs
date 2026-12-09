//! Execution context: parallelism, determinism, RNG, budgets, kernel policy.
//!
//! No core algorithm creates a global thread pool, uses an implicit global RNG,
//! or selects architecture-specific behavior outside [`KernelPolicy`].
//!
//! CPU and RAM admission is a shared lease. Taking a lease decrements the
//! budget. The [`AdmissionPool`] byte capacity is also the planner limit that
//! [`ExecutionContext::memory_limit_bytes`] reports; there is no second memory account.
//! [`ExecutionContext::map_indexed`] takes one [`AdmissionPool`] lease for its
//! workers and returns that lease on success, failure, and cancellation. A
//! child lease is drawn from its parent's remainder, release returns that
//! remainder. Cancellation stops new work; live owners retain their reservations
//! until release or drop. Byte products and sums that
//! do not fit in `u64` are refused.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod admission;
mod budget;
mod cancel;
mod checkpoint;
mod context;
mod pipeline;
mod request;
mod rng;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod worker_tests;

pub use admission::{
    AdmissionError, AdmissionLease, AdmissionPool, AdmissionRemainder, AdmissionRequest,
    checked_byte_product, checked_byte_sum,
};
pub use budget::{
    ARCH_SIMD_COMPILED, AdaptiveBootstrapBudget, AdaptiveDrawBudget, CacheBudget, CachePolicy,
    DEFAULT_USER_THREAD_CAP, Determinism, DeviceAccess, KernelPolicy, MonteCarloBudget,
    MonteCarloError, NonZeroThreadCount, Parallelism, default_user_threads,
};
pub use cancel::{CancellationToken, ProgressSink, WeakCancellationToken};
#[doc(hidden)]
pub use checkpoint::{
    CheckpointBinding, CheckpointEligibility, CheckpointRefusal, DETAIL_BINDING_MISMATCH,
    DETAIL_CONFLICTING_DELIVERY, DETAIL_INVALID_WORK, DETAIL_MALFORMED, DETAIL_NOT_ELIGIBLE,
    Delivery, ReductionGuarantee, StreamGuarantee, UNIT_CHECKPOINT_TAG, UnitCheckpoint,
    WorkUnitGuarantee,
};
pub use context::{ExecutionContext, RandomizationTestLimits};
pub use pipeline::{MapExecutionError, PipelineReceipt, PipelineStep};
pub use request::{ExecutionReceipt, ExecutionRequestState, RequestIdentity};
pub use rng::{
    CausalRng, GOLDEN_GAMMA, INDEX_GAMMA, RngFactory, StreamDomain, derive_stream, mix64,
    splitmix64,
};
