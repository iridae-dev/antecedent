//! Bounded source-data envelope for independent native Bayesian prior replay.
//! This envelope alone grants no posterior authority: the facade re-executes the
//! checked source Study and compares its original posterior artifact.
// SPDX-License-Identifier: MIT OR Apache-2.0
use crate::IoError;
use serde::{Deserialize, Serialize};
/// Checked source envelope format marker.
pub const BOUND_PRIOR_MAGIC: &[u8] = b"ANTBOUNDPRIOR1";
/// Default ceiling on source envelope bytes read without an execution context; a caller with a
/// context reads through [`BoundBayesianPriorWire::decode_in`], where the context's memory limit
/// is the ceiling.
#[deprecated(
    since = "3.1.0",
    note = "the default readers are bounded by the ambient memory limit; removed in 4.0"
)]
pub const BOUND_PRIOR_MAX_BYTES: usize = 16_000_000;
/// Bounded source Gaussian prior declaration.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum BoundPriorSpecWire {
    /// Finite native coefficient prior.
    Gaussian {
        /// Means in original coefficient order.
        mean: Vec<f64>,
        /// Prior scale variances.
        variance: Vec<f64>,
    },
    /// Fixed source residual variance.
    KnownVariance(f64),
    /// Original source inverse-gamma variance prior.
    InvGamma {
        /// Shape.
        shape: f64,
        /// Scale.
        scale: f64,
    },
    /// Original bounded coefficient correlation matrix.
    Correlation {
        /// Dimension.
        dim: usize,
        /// Row-major matrix.
        matrix: Vec<f64>,
    },
}
/// Original source inputs and native issued posterior used for fresh-process replay.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BoundBayesianPriorWire {
    /// Original graph-order IEEE-754 value bits, preserving missing payloads exactly.
    pub columns: Vec<(String, Vec<u64>)>,
    /// Original directed graph edges.
    pub edges: Vec<(u32, u32)>,
    /// Original treatment id.
    pub treatment: u32,
    /// Original outcome id.
    pub outcome: u32,
    /// Actual source sampling count.
    pub draws: usize,
    /// Original explicit-count declaration.
    pub draws_explicit: bool,
    /// Original native source stream seed.
    pub seed: u64,
    /// Original isotropic prior scale.
    pub prior_scale: f64,
    /// Bounded explicit source coefficient/variance priors, when present.
    pub prior: Option<Vec<BoundPriorSpecWire>>,
    /// Independently recomputable source physical content digest.
    pub source_snapshot: [u8; 32],
    /// Original native posterior artifact, not caller-projected draw JSON.
    pub posterior: Vec<u8>,
}
impl BoundBayesianPriorWire {
    /// Encode a bounded original source declaration. The consumer still replays it.
    /// # Errors
    /// Invalid encoding.
    pub fn export(&self) -> Result<Vec<u8>, IoError> {
        let mut bytes = BOUND_PRIOR_MAGIC.to_vec();
        ciborium::into_writer(self, &mut bytes).map_err(|e| IoError::Convert(e.to_string()))?;
        // No sealed identity of its own (`source_snapshot` digests the source data); the content digest identifies it.
        crate::compiled_study::export_family_artifact(FAMILY_KIND, &[], &bytes)
    }
    /// Decode under the ambient memory limit (the active workflow's, or the untrusted-bytes default outside one), the default ceiling for bytes read without
    /// a context; no scientific authority is granted by decoding. A caller with an execution
    /// context reads through [`Self::decode_in`], which raises the ceiling to the context's memory
    /// limit.
    /// # Errors
    /// Missing marker, corrupt body, or oversize input.
    pub fn decode(bytes: &[u8]) -> Result<Self, IoError> {
        Self::decode_within(bytes, crate::artifact_admission::artifact_byte_ceiling_ambient())
    }

    /// [`Self::decode`] under the execution context: the context's memory limit is the byte
    /// ceiling, and the bytes are admitted against it for the decode.
    /// # Errors
    /// As [`Self::decode`], and an admission refusal when the context cannot admit the bytes.
    pub fn decode_in(
        bytes: &[u8],
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, IoError> {
        let _lease = crate::artifact_admission::admit_artifact(ctx, bytes)?;
        Self::decode_within(bytes, crate::artifact_admission::artifact_byte_ceiling(ctx))
    }

    /// [`Self::decode_in`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` before they are read.
    ///
    /// # Errors
    /// As [`Self::decode_in`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn decode_expecting_in(
        bytes: &[u8],
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, IoError> {
        crate::compiled_study::load_family_expecting(bytes, retained, |bytes| {
            Self::decode_in(bytes, ctx)
        })
    }

    fn decode_within(bytes: &[u8], max_bytes: usize) -> Result<Self, IoError> {
        let family = crate::compiled_study::open_family_artifact(bytes, FAMILY_KIND)?;
        let bytes = family.bytes.as_slice();
        if bytes.len() > max_bytes || !bytes.starts_with(BOUND_PRIOR_MAGIC) {
            return Err(IoError::Convert("unverified Bayesian prior source envelope".into()));
        }
        ciborium::from_reader(&bytes[BOUND_PRIOR_MAGIC.len()..])
            .map_err(|e| IoError::Convert(e.to_string()))
    }

    /// As [`Self::decode`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::decode`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn decode_expecting(
        bytes: &[u8],
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        crate::compiled_study::load_family_expecting(bytes, retained, Self::decode)
    }
}

/// Kind of the study-container node that holds the encoding.
// doc(hidden): the facade checks a bound prior by this kind.
#[doc(hidden)]
pub const FAMILY_KIND: &str = "bayesian_prior_recalc";

#[cfg(test)]
mod retained_tests {
    use super::*;
    use crate::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};

    #[test]
    fn bayesian_prior_recalc_artifact_expecting_binds_the_retained_bytes() {
        let (fixture, retained) = crate::compiled_study::retained_fixture();
        let bytes: &[u8] = &fixture;

        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        // BoundBayesianPriorWire::decode_expecting
        assert_eq!(
            format!("{:?}", BoundBayesianPriorWire::decode_expecting(bytes, &retained).err()),
            format!("{:?}", BoundBayesianPriorWire::decode(bytes).err()),
        );
        let refused =
            format!("{:?}", BoundBayesianPriorWire::decode_expecting(bytes, &other).err());
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }

    #[test]
    fn bayesian_prior_recalc_artifact_expecting_binds_the_retained_bytes_with_a_context_refuses_other_bytes()
     {
        let (fixture, _retained) = crate::compiled_study::retained_fixture();
        let bytes: &[u8] = &fixture;

        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        let ctx = antecedent_core::ExecutionContext::production_default(0);
        let refused = BoundBayesianPriorWire::decode_expecting_in(bytes, &other, &ctx)
            .err()
            .map(|error| format!("{error:?}"));
        let refused = refused.expect("other bytes are refused");
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }

    #[test]
    fn bayesian_prior_recalc_artifact_in_refuses_over_a_small_memory_limit() {
        let ctx =
            antecedent_core::ExecutionContext::production_default(0).with_memory_limit(Some(1024));
        let mut bytes = BOUND_PRIOR_MAGIC.to_vec();
        bytes.resize(4096, 0);
        assert!(BoundBayesianPriorWire::decode_in(&bytes, &ctx).is_err());
    }
}
