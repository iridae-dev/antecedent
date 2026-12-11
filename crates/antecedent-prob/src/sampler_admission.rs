// SPDX-License-Identifier: MIT OR Apache-2.0
//! Admission of a sampler request against the execution context.
//!
//! A sampler's size is not bounded by any fixed count. Its work is quoted before any chain
//! starts and compared with the HMC work limit of the context, and the bytes of its retained
//! draws and workspace are leased from the context's admission pool. A request that does not
//! fit is refused with a message that names the quantity and the way to fit it; nothing is
//! allocated and nothing is sampled.

use antecedent_core::ExecutionContext;
use antecedent_core::execution::AdmissionLease;

use crate::metropolis::MetropolisError;

/// The quoted cost of one sampler request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct SamplerQuote {
    /// Sampler operations: `chains * (setup + (warmup + draws) * transition)`, saturating. The
    /// target's own cost is charged as `parameters` operations inside `transition`.
    pub(crate) work: u128,
    /// Bytes the retained draws and the workspace hold while the sampler runs.
    pub(crate) bytes: u128,
}

impl SamplerQuote {
    /// The quote of `chains` chains of `warmup + draws` transitions that each cost `transition`
    /// operations after a one-off `setup` per chain, holding `bytes` bytes.
    pub(crate) fn new(
        chains: usize,
        warmup: usize,
        draws: usize,
        setup: u128,
        transition: u128,
        bytes: u128,
    ) -> Self {
        let transitions = (warmup as u128).saturating_add(draws as u128);
        let per_chain = setup.saturating_add(transitions.saturating_mul(transition));
        Self { work: (chains as u128).saturating_mul(per_chain), bytes }
    }
}

/// Admit `quote` for the sampler `sampler` against `ctx`: refuse a cancelled context first,
/// then work above the HMC work limit, then lease the bytes from the admission pool. The lease
/// is held while the sampler runs.
///
/// # Errors
///
/// [`MetropolisError::Cancelled`] when `ctx` is cancelled; [`MetropolisError::Resource`] when
/// the quoted work exceeds the HMC work limit or the pool cannot fund the bytes.
pub(crate) fn admit(
    ctx: &ExecutionContext,
    sampler: &str,
    quote: SamplerQuote,
) -> Result<AdmissionLease, MetropolisError> {
    admit_work(ctx, sampler, quote.work)?;
    let bytes = u64::try_from(quote.bytes).map_err(|_| {
        MetropolisError::Resource(format!(
            "the retained draws of {sampler} overflow the byte count"
        ))
    })?;
    crate::metropolis::admit_draws(ctx, bytes)
}

/// Refuse a cancelled context, then `work` operations above the HMC work limit of `ctx`.
///
/// # Errors
///
/// [`MetropolisError::Cancelled`] when `ctx` is cancelled; [`MetropolisError::Resource`] when
/// `work` exceeds the HMC work limit.
pub(crate) fn admit_work(
    ctx: &ExecutionContext,
    sampler: &str,
    work: u128,
) -> Result<(), MetropolisError> {
    if ctx.cancellation.is_cancelled() {
        return Err(MetropolisError::Cancelled);
    }
    let limit = ctx.hmc_work_limit();
    if work > u128::from(limit) {
        return Err(MetropolisError::Resource(format!(
            "{sampler} needs {work} operations, above the HMC work limit {limit}; next attempt: \
             request fewer chains, iterations or parameters, or raise the HMC work limit"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quote_multiplies_chains_transitions_and_setup() {
        let quote = SamplerQuote::new(3, 10, 20, 5, 7, 99);
        assert_eq!(quote.work, 3 * (5 + 30 * 7));
        assert_eq!(quote.bytes, 99);
    }

    #[test]
    fn quote_saturates_instead_of_wrapping() {
        let quote = SamplerQuote::new(usize::MAX, usize::MAX, usize::MAX, u128::MAX, u128::MAX, 0);
        assert_eq!(quote.work, u128::MAX);
    }
}
