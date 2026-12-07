//! Shared mechanics of compiled operations that checkpoint independent work units.
//!
//! A compiled family that declares a [`CheckpointEligibility`] runs a bounded number of its
//! units per step, or every unit not yet held when no limit is given. A step either returns the
//! retained state of the units completed so far, which carries computation state and no claim,
//! or, when every unit is held, reduces them in unit order and publishes the family's result. This module holds what the families share: the
//! typed refusals, the merge of delivered state and the pending-state record.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;
use antecedent_core::execution::{
    CheckpointBinding, CheckpointEligibility, CheckpointRefusal, DETAIL_INVALID_WORK,
    DETAIL_NOT_ELIGIBLE, UnitCheckpoint,
};
use antecedent_io::IoError;

/// Retained state of an unfinished checkpointed operation. It holds no result.
#[doc(hidden)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PendingUnits {
    /// Opaque checkpoint bytes.
    pub bytes: Vec<u8>,
    /// Identity of the bytes, retained independently of them.
    pub identity: String,
    /// Units completed.
    pub completed: u64,
    /// Units the operation has.
    pub total: u64,
}

impl PendingUnits {
    pub(crate) fn of(checkpoint: &UnitCheckpoint) -> Self {
        let (bytes, identity) = checkpoint.encode();
        Self { bytes, identity, completed: checkpoint.completed(), total: checkpoint.total() }
    }
}

/// Retained checkpoint state: its bytes and the identity retained apart from them.
#[doc(hidden)]
pub type RetainedUnits<'a> = (&'a [u8], &'a str);

/// A checkpoint refusal as an artifact refusal, named by its registered detail.
pub(crate) fn refusal(refusal: &CheckpointRefusal) -> IoError {
    let code = if refusal.detail == DETAIL_NOT_ELIGIBLE {
        antecedent_core::reason_code!("route_not_supported")
    } else {
        antecedent_core::reason_code!("invalid_argument")
    };
    IoError::Refused { code, message: refusal.to_string() }
}

/// Cancellation observed before the operation publishes.
pub(crate) fn cancelled() -> IoError {
    IoError::Refused {
        code: antecedent_core::reason_code!("cancelled_no_claim"),
        message: format!(
            "{}: cancellation was observed; no result is claimed and the retained checkpoint is \
             unchanged",
            antecedent_core::reason_details::unit_checkpoint::CANCELLED
        ),
    }
}

pub(crate) fn check_cancelled(ctx: &ExecutionContext) -> Result<(), IoError> {
    if ctx.cancellation.is_cancelled() { Err(cancelled()) } else { Ok(()) }
}

/// Admit `eligibility` and the request for `work` units. `None` asks for every unit not yet
/// held.
pub(crate) fn admit(eligibility: &CheckpointEligibility, work: Option<u64>) -> Result<(), IoError> {
    eligibility.admit().map_err(|r| refusal(&r))?;
    if work == Some(0) {
        return Err(refusal(&CheckpointRefusal {
            detail: DETAIL_INVALID_WORK,
            message: "a step needs at least one unit of work".to_owned(),
        }));
    }
    Ok(())
}

/// The units one step runs: the first `work` units not yet held, or every unit not yet held
/// when `work` is `None`.
pub(crate) fn runnable(state: &UnitCheckpoint, work: Option<u64>) -> Vec<u64> {
    state.pending(work.unwrap_or(u64::MAX))
}

/// The union of every delivered checkpoint of the operation bound by `binding`: units held by
/// more than one delivery contribute once, and a unit delivered with two payloads is refused.
pub(crate) fn restore(
    binding: CheckpointBinding,
    deliveries: &[RetainedUnits<'_>],
    max_payload: usize,
) -> Result<UnitCheckpoint, IoError> {
    let mut state = UnitCheckpoint::new(binding);
    for (bytes, identity) in deliveries {
        let delivered = UnitCheckpoint::decode(bytes, identity, binding, max_payload)
            .map_err(|r| refusal(&r))?;
        state.merge(&delivered).map_err(|r| refusal(&r))?;
    }
    Ok(state)
}
