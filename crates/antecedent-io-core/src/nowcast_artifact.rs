//! Nowcasting observation models and probabilistic reconciliation: declaration, execution and a
//! replayable artifact.
//!
//! A nowcast is a declared linear-Gaussian state-space model (fixed parameters; the route does
//! not estimate them), series observed at their own frequencies through window aggregates of
//! its latent series (a sum, a mean or an end-of-window value over a declared window of the
//! base clock), a ragged edge (values that are not observed are skipped, never imputed, padded
//! or cut back), and target functionals whose joint predictive law is returned. A reconciliation
//! over a declared aggregation structure composes with it: the predictive law is sampled, the
//! same minimum-trace map is applied to every joint draw, and the reconciled draws are checked
//! for coherence with the structure. Nowcast and reconciliation are one plan with one identity
//! and one artifact.
//!
//! # Artifact
//!
//! Format version 1, feature `nowcast_v1`, bytes `ANTNOWCAST1` followed by CBOR. The artifact
//! keeps the whole declaration (parameters, data and targets as IEEE bit patterns), the plan
//! identity and the stored result (the law's moments and identities, the filter summaries, the
//! lineage and checks of the reconciliation). A consumer trusts none of it: it verifies the
//! seal, recompiles the declaration under the context's budgets, recomputes the plan identity,
//! reruns the route and accepts only a result whose every stored bit equals the rerun. The
//! reconciled draws are reproduced by seed and compared by content digest.
//!
//! The expected identity is established separately from the bytes: a
//! [`RetainedArtifactIdentity`] of the artifact bytes ([`consume_expecting_in`]) or the plan
//! identity ([`consume_with_identity_in`]).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod compile;
mod declaration;
mod refusal;
mod result;

use serde::{Deserialize, Serialize};

use antecedent_core::{CanonicalWriter, ExecutionContext};

use crate::IoError;
use crate::artifact_admission::{admit_artifact, artifact_byte_ceiling};
use crate::retained_artifact::{RetainedArtifactIdentity, bind_retained_artifact};

pub use compile::{CompiledNowcast, CompiledReconciliation, compile};
pub use declaration::{
    ErrorCovarianceDeclaration, LatentSeries, NowcastDeclaration, NowcastScope, NowcastTarget,
    ObservedSeries, ReconciliationDeclaration, StateSpaceDeclaration, StructureRow, StructureTerm,
    TargetTerm, WindowKind,
};
pub use refusal::{NowcastRefusal, details};
#[doc(hidden)]
pub use result::reconcile_law;
pub use result::{
    InconsistentScalar, InconsistentScalarWire, NowcastResult, NowcastResultWire, Reconciliation,
    ReconciliationResultWire,
};

use refusal::{artifact_invalid, artifact_refused, from_io, resource};

/// Byte marker ahead of the encoded artifact.
pub const NOWCAST_ARTIFACT_MAGIC: &[u8] = b"ANTNOWCAST1";
/// The artifact format version this reader writes and accepts.
pub const NOWCAST_ARTIFACT_VERSION: u32 = 1;
/// The required feature (and kind) of the accepted format.
pub const NOWCAST_ARTIFACT_FEATURE: &str = "nowcast_v1";
const TAG_SEAL: &str = "antecedent.nowcast.artifact.seal.v1";

/// The versioned artifact.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NowcastArtifactWire {
    /// Format version.
    pub version: u32,
    /// Required feature markers.
    pub required_features: Vec<String>,
    /// The artifact kind.
    pub kind: String,
    /// The declaration the result was computed from.
    pub declaration: NowcastDeclaration,
    /// The stored result.
    pub result: NowcastResultWire,
    /// The plan identity, as hex.
    pub identity: String,
    /// Digest of every other field.
    pub seal: String,
}

impl NowcastArtifactWire {
    /// The seal of the other fields.
    ///
    /// # Errors
    /// Encoding failure.
    pub fn expected_seal(&self) -> Result<String, IoError> {
        let mut bytes = Vec::new();
        ciborium::into_writer(
            &(
                &self.version,
                &self.required_features,
                &self.kind,
                &self.declaration,
                &self.result,
                &self.identity,
            ),
            &mut bytes,
        )
        .map_err(IoError::cbor_encode)?;
        Ok(CanonicalWriter::digest_bytes_hex(TAG_SEAL, &bytes))
    }

    /// The artifact of a result.
    ///
    /// # Errors
    /// Encoding failure.
    pub fn of_result(result: &NowcastResult) -> Result<Self, IoError> {
        let mut wire = Self {
            version: NOWCAST_ARTIFACT_VERSION,
            required_features: vec![NOWCAST_ARTIFACT_FEATURE.to_owned()],
            kind: NOWCAST_ARTIFACT_FEATURE.to_owned(),
            declaration: result.nowcast_declaration().clone(),
            result: result.to_wire(),
            identity: result.plan_identity().to_hex(),
            seal: String::new(),
        };
        wire.seal = wire.expected_seal()?;
        Ok(wire)
    }

    /// Encode the artifact.
    ///
    /// # Errors
    /// Encoding failure.
    pub fn encode(&self) -> Result<Vec<u8>, IoError> {
        let mut bytes = NOWCAST_ARTIFACT_MAGIC.to_vec();
        ciborium::into_writer(self, &mut bytes).map_err(IoError::cbor_encode)?;
        Ok(bytes)
    }

    /// Decode artifact bytes under the context: the bytes are admitted against its memory
    /// limit, bounded by its byte ceiling before decoding, and refused unless the marker,
    /// version, feature, kind and seal verify. The declaration is not yet interpreted.
    ///
    /// # Errors
    /// A typed refusal for oversize or unreadable bytes, another format, or a seal that does not
    /// verify.
    pub fn decode_in(bytes: &[u8], ctx: &ExecutionContext) -> Result<Self, NowcastRefusal> {
        let _lease = admit_artifact(ctx, bytes).map_err(|error| from_io(&error))?;
        let ceiling = artifact_byte_ceiling(ctx);
        if bytes.len() > ceiling {
            return Err(resource(format!(
                "the artifact of {} bytes exceeds the byte ceiling of {ceiling} the context admits",
                bytes.len()
            )));
        }
        let body = bytes
            .strip_prefix(NOWCAST_ARTIFACT_MAGIC)
            .ok_or_else(|| artifact_invalid("the bytes are not a nowcast artifact"))?;
        let mut reader = std::io::Cursor::new(body);
        let wire: Self = ciborium::from_reader(&mut reader)
            .map_err(|error| artifact_invalid(format!("the artifact does not decode: {error}")))?;
        if reader.position() != body.len() as u64 {
            return Err(artifact_invalid("the artifact has trailing bytes"));
        }
        if wire.version != NOWCAST_ARTIFACT_VERSION
            || wire.required_features != [NOWCAST_ARTIFACT_FEATURE]
            || wire.kind != NOWCAST_ARTIFACT_FEATURE
        {
            return Err(artifact_invalid(
                "the artifact is another format version or requires another feature",
            ));
        }
        let seal = wire.expected_seal().map_err(|error| from_io(&error))?;
        if seal != wire.seal {
            return Err(artifact_invalid("the artifact seal does not verify"));
        }
        Ok(wire)
    }

    /// [`Self::decode_in`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` before they are read.
    ///
    /// # Errors
    /// As [`Self::decode_in`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn decode_expecting_in(
        bytes: &[u8],
        retained: &RetainedArtifactIdentity,
        ctx: &ExecutionContext,
    ) -> Result<Self, NowcastRefusal> {
        crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
            Self::decode_in(bytes, ctx)
        })
    }

    /// Replay the artifact: bound the declared draw counts by the context's byte ceiling,
    /// recompile the declaration, recompute the plan identity, rerun the route and require the
    /// stored result to equal the rerun in every bit.
    ///
    /// `expected_identity` is the plan identity the consumer holds independently of the bytes.
    ///
    /// # Errors
    /// A typed refusal when the declaration no longer compiles, the identity is not the stored
    /// or the expected one, a budget is exceeded, or the stored result is not the replay.
    #[doc(hidden)]
    pub fn replay_in(
        &self,
        expected_identity: Option<&str>,
        ctx: &ExecutionContext,
    ) -> Result<NowcastResult, NowcastRefusal> {
        if let Some(plan) = &self.declaration.reconciliation {
            let width = self
                .declaration
                .targets
                .len()
                .saturating_add(plan.aggregates.len())
                .saturating_add(plan.bottom.len().saturating_mul(2));
            let bytes = (plan.draws as u128).saturating_mul(width as u128).saturating_mul(24);
            let ceiling = artifact_byte_ceiling(ctx);
            if bytes > ceiling as u128 {
                return Err(resource(format!(
                    "{} reconciled draws of {width} coordinates need {bytes} bytes, above the \
                     byte ceiling of {ceiling} the context admits",
                    plan.draws
                )));
            }
        }
        let compiled = compile(&self.declaration, ctx)?;
        let identity = compiled.identity().to_hex();
        if identity != self.identity {
            return Err(artifact_refused(
                "the declaration does not hash to the stored plan identity",
            ));
        }
        if expected_identity.is_some_and(|expected| expected != identity) {
            return Err(artifact_refused(
                "the plan identity is not the identity the consumer retained",
            ));
        }
        let result = compiled.execute(ctx)?;
        if result.to_wire() != self.result {
            return Err(artifact_refused("the stored result is not the replay of the declaration"));
        }
        Ok(result)
    }
}

impl NowcastResult {
    /// The result as a sealed, replayable artifact.
    ///
    /// # Errors
    /// A typed refusal when encoding fails.
    pub fn export(&self) -> Result<Vec<u8>, NowcastRefusal> {
        NowcastArtifactWire::of_result(self)
            .and_then(|wire| wire.encode())
            .map_err(|error| artifact_invalid(error.to_string()))
    }
}

/// Independently consume a nowcast artifact: verify the seal, recompile the declaration,
/// recompute the plan identity and replay the route to identical result bits.
///
/// # Errors
/// A typed refusal for bytes that are not an artifact, a declaration that no longer compiles, a
/// stored result that is not the replay, or a budget or cancellation refusal.
#[doc(hidden)]
pub fn consume_in(bytes: &[u8], ctx: &ExecutionContext) -> Result<NowcastResult, NowcastRefusal> {
    NowcastArtifactWire::decode_in(bytes, ctx)?.replay_in(None, ctx)
}

/// [`consume_in`], admitting only the artifact the consumer retained: the bytes bind to
/// `retained` before they are read.
///
/// # Errors
/// As [`consume_in`], and `external_binding_mismatch` when the bytes are not the retained
/// artifact.
#[doc(hidden)]
pub fn consume_expecting_in(
    bytes: &[u8],
    retained: &RetainedArtifactIdentity,
    ctx: &ExecutionContext,
) -> Result<NowcastResult, NowcastRefusal> {
    bind_retained_artifact(bytes, retained).map_err(|error| from_io(&error))?;
    consume_in(bytes, ctx)
}

/// [`consume_in`], requiring the plan identity the consumer holds independently of the bytes.
///
/// # Errors
/// As [`consume_in`], and a refusal when the plan identity is not `expected_identity`.
#[doc(hidden)]
pub fn consume_with_identity_in(
    bytes: &[u8],
    expected_identity: &str,
    ctx: &ExecutionContext,
) -> Result<NowcastResult, NowcastRefusal> {
    NowcastArtifactWire::decode_in(bytes, ctx)?.replay_in(Some(expected_identity), ctx)
}

#[cfg(test)]
mod decode_expecting_tests {
    use super::*;

    #[test]
    fn other_bytes_are_refused_before_the_nowcast_artifact_is_read() {
        let bytes = b"not a nowcast artifact";
        let ctx = ExecutionContext::for_tests(1);
        let other = RetainedArtifactIdentity::of_bytes(b"other");
        let refused = NowcastArtifactWire::decode_expecting_in(bytes, &other, &ctx).unwrap_err();
        assert_eq!(refused.code(), "external_binding_mismatch");
        assert!(
            refused.to_string().contains(crate::retained_artifact::RETAINED_ARTIFACT_REFUSAL),
            "{refused}"
        );

        let same = RetainedArtifactIdentity::of_bytes(bytes);
        let decoded = NowcastArtifactWire::decode_expecting_in(bytes, &same, &ctx).unwrap_err();
        assert_ne!(decoded.code(), "external_binding_mismatch");
        assert!(
            !decoded.to_string().contains(crate::retained_artifact::RETAINED_ARTIFACT_REFUSAL),
            "{decoded}"
        );
    }
}
