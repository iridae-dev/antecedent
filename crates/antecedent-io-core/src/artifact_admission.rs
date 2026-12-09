//! The byte admission every artifact reader shares.
//!
//! An artifact reader that has no execution context protects itself from untrusted bytes with
//! the format's default size ceiling. A reader that has a context uses the context's memory
//! limit instead, tighter or larger, and the default only when the context sets none. Writers
//! apply no fixed ceiling.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;
use antecedent_core::execution::AdmissionLease;

use crate::IoError;

/// The ceiling a reader applies to untrusted bytes when no memory limit is set: the largest of
/// the former per-format defaults. A memory limit replaces it, whether larger or smaller.
pub const DEFAULT_UNTRUSTED_ARTIFACT_BYTES: usize = 80 * 1024 * 1024;

/// The ceiling for a memory limit that may be absent: the limit itself when one is set (so a
/// small limit tightens the read and a large one raises it), otherwise
/// [`DEFAULT_UNTRUSTED_ARTIFACT_BYTES`]. Every untrusted-artifact reader derives its ceiling
/// here.
#[must_use]
pub fn artifact_byte_ceiling_for(memory_limit: Option<u64>) -> usize {
    memory_limit.map_or(DEFAULT_UNTRUSTED_ARTIFACT_BYTES, |limit| {
        // A limit above the address space cannot be exceeded by any in-memory artifact.
        usize::try_from(limit).unwrap_or(usize::MAX)
    })
}

/// The most artifact bytes `ctx` admits: its memory limit when set, otherwise
/// [`DEFAULT_UNTRUSTED_ARTIFACT_BYTES`].
///
/// A reader passes it where the format's default ceiling would otherwise go, so the artifact's
/// own over-size refusal reports it.
#[must_use]
pub fn artifact_byte_ceiling(ctx: &ExecutionContext) -> usize {
    artifact_byte_ceiling_for(ctx.memory_limit_bytes())
}

/// [`artifact_byte_ceiling`] for a caller with no context in hand: the active workflow's memory
/// limit, or [`DEFAULT_UNTRUSTED_ARTIFACT_BYTES`] when no workflow is active or it sets none.
/// Exporters and format sniffers use the same ceiling.
#[must_use]
pub fn artifact_byte_ceiling_ambient() -> usize {
    artifact_byte_ceiling_for(antecedent_core::numerical_admission::memory_limit_bytes())
}

/// Admit `len` artifact bytes (and their decoded form, estimated at four times the encoded
/// size) against the context's memory limit, returning the lease that holds them.
///
/// # Errors
/// [`IoError::Admission`] when the context cannot admit the bytes or is cancelled.
pub fn admit_artifact_bytes(ctx: &ExecutionContext, len: usize) -> Result<AdmissionLease, IoError> {
    let bytes = u64::try_from(len).unwrap_or(u64::MAX).saturating_mul(4);
    ctx.acquire_admission(0, bytes).map_err(IoError::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_small_memory_limit_sets_the_ceiling_and_refuses_the_bytes() {
        let ctx = ExecutionContext::production_default(0).with_memory_limit(Some(1024));
        assert_eq!(artifact_byte_ceiling(&ctx), 1024);
        assert!(admit_artifact_bytes(&ctx, 16).is_ok());
        assert!(matches!(admit_artifact_bytes(&ctx, 4096), Err(IoError::Admission(_))));
    }

    #[test]
    fn outside_a_workflow_the_ambient_ceiling_is_the_untrusted_default_and_a_workflow_limit_replaces_it()
     {
        assert_eq!(artifact_byte_ceiling_ambient(), DEFAULT_UNTRUSTED_ARTIFACT_BYTES);
        let ctx = ExecutionContext::production_default(0).with_memory_limit(Some(1 << 30));
        let inside =
            antecedent_core::numerical_admission::with_context(&ctx, artifact_byte_ceiling_ambient);
        assert_eq!(inside, 1 << 30);
    }

    #[test]
    fn no_memory_limit_falls_back_to_the_untrusted_default() {
        let ctx = ExecutionContext::production_default(0);
        assert_eq!(artifact_byte_ceiling(&ctx), DEFAULT_UNTRUSTED_ARTIFACT_BYTES);
        assert_eq!(artifact_byte_ceiling_for(None), DEFAULT_UNTRUSTED_ARTIFACT_BYTES);
    }
}
