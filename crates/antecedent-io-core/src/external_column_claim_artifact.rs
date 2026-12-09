//! Portable artifact for a row-level column bound to a checked contract.
//!
//! A response grid names one coordinate per value; a column of thousands of
//! rows (one conditional effect per unit) has one scientific quantity and a
//! value per row. The artifact keeps that quantity, the provider's identity,
//! lineage and trust, and the column's size, digest and support counts. It
//! does not carry the rows: the consumer holds the column and checks it against
//! the digest, so a changed value is a changed claim. Native estimation is
//! never claimed.

use antecedent_contract::{BoundExternalClaim, ColumnClaim};
use serde::{Deserialize, Serialize};

use crate::error::IoError;
use crate::external_claim_artifact::{
    EXTERNAL_CLAIM_METADATA_VERSION, ExternalClaimIdentity, values_digest,
};

/// Default ceiling on the artifact bytes accepted before decode allocation when no execution
/// context is in hand. A caller with a context reads through
/// [`ExternalColumnClaimArtifact::from_bytes_in`], where the context's memory limit is the
/// ceiling.
pub const MAX_EXTERNAL_COLUMN_CLAIM_ARTIFACT_BYTES: usize = 1024 * 1024;
/// Former intake default for the rows one column claim covers; the ceiling is now derived from
/// the byte ceiling.
#[deprecated(
    since = "3.1.0",
    note = "no longer enforced; the byte ceiling bounds the rows; removed in 4.0"
)]
pub const MAX_EXTERNAL_COLUMN_ROWS: u64 = 16 * 1024 * 1024;

/// Intake bounds for a column claim. The defaults are
/// the ambient byte ceiling, which also bounds the rows (each claimed row stands for at least one
/// byte of the column it names); a consumer
/// with a larger budget passes its own to [`ExternalColumnClaimArtifact::from_bytes_with_limits`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExternalColumnIntakeLimits {
    /// Most container bytes.
    pub max_bytes: usize,
    /// Most rows one column claim covers.
    pub max_rows: u64,
}

impl ExternalColumnIntakeLimits {
    /// The bounds a read under `ctx` applies: the context's memory limit (or the untrusted
    /// default) is the byte ceiling and bounds the claimed rows.
    #[must_use]
    pub fn in_context(ctx: &antecedent_core::ExecutionContext) -> Self {
        Self::from_byte_ceiling(crate::artifact_admission::artifact_byte_ceiling(ctx))
    }

    fn from_byte_ceiling(max_bytes: usize) -> Self {
        Self { max_bytes, max_rows: u64::try_from(max_bytes).unwrap_or(u64::MAX) }
    }
}

impl Default for ExternalColumnIntakeLimits {
    fn default() -> Self {
        Self::from_byte_ceiling(crate::artifact_admission::artifact_byte_ceiling_ambient())
    }
}

const ARTIFACT_KIND: &str = crate::artifact_kinds::EXTERNAL_COLUMN_CLAIM;
const META_SECTION: &str = "external_column_claim.meta";
const LABELS: [&str; 5] =
    ["supported", "weak_overlap", "extrapolative", "outside_empirical_support", "missing_evidence"];

/// Rows carrying one support label.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ColumnSupportCountWire {
    /// `SupportStatus` name.
    pub status: String,
    /// Rows with this label.
    pub rows: u64,
}

/// The column facts a consumer must agree on, beside the shared claim identity.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ColumnIdentityWire {
    /// Number of rows.
    pub rows: u64,
    /// Element type of the column; always `f64`.
    pub dtype: String,
    /// Rows per support label, weakest label last, labels with no rows omitted.
    pub support: Vec<ColumnSupportCountWire>,
}

/// Everything a consumer must independently agree on before trusting a column.
///
/// `claim.values_blake3` is the digest of the column's values, so the column
/// itself is part of the identity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExternalColumnIdentity {
    /// Provider, contract, lineage, trust and the one row-level quantity.
    pub claim: ExternalClaimIdentity,
    /// Size, element type and support of the column.
    pub column: ColumnIdentityWire,
}

impl ExternalColumnIdentity {
    fn from_claim(
        claim: &BoundExternalClaim,
        causal_contract_id: &str,
        max_rows: u64,
    ) -> Result<Self, IoError> {
        let Some(column) = claim.column() else {
            return Err(IoError::Convert("claim is not a row-level column".into()));
        };
        let value = Self {
            claim: ExternalClaimIdentity::from_claim_with_digest(
                claim,
                causal_contract_id,
                column.values_blake3().to_owned(),
            )?,
            column: ColumnIdentityWire::from(column),
        };
        value.validate(max_rows)?;
        Ok(value)
    }

    fn validate(&self, max_rows: u64) -> Result<(), IoError> {
        self.claim.validate()?;
        let column = &self.column;
        if self.claim.quantities.len() != 1 {
            return Err(IoError::Convert("a column claim has exactly one quantity".into()));
        }
        if column.dtype != ColumnClaim::DTYPE {
            return Err(IoError::Convert(format!("unsupported column dtype `{}`", column.dtype)));
        }
        if column.rows == 0 || column.rows > max_rows {
            return Err(IoError::TooLarge);
        }
        let positions: Option<Vec<usize>> = column
            .support
            .iter()
            .map(|count| LABELS.iter().position(|label| *label == count.status))
            .collect();
        let ordered = positions.is_some_and(|at| at.windows(2).all(|pair| pair[0] < pair[1]));
        let total = column.support.iter().try_fold(0_u64, |sum, count| sum.checked_add(count.rows));
        if !ordered
            || column.support.is_empty()
            || column.support.iter().any(|count| count.rows == 0)
            || total != Some(column.rows)
        {
            return Err(IoError::Convert("invalid column support counts".into()));
        }
        let worst = column.support.last().map(|count| count.status.as_str());
        if self.claim.point_status.len() != 1 || Some(self.claim.point_status[0].as_str()) != worst
        {
            return Err(IoError::Convert("column support label is not its worst row".into()));
        }
        Ok(())
    }
}

impl From<&ColumnClaim> for ColumnIdentityWire {
    fn from(column: &ColumnClaim) -> Self {
        Self {
            rows: column.rows() as u64,
            dtype: ColumnClaim::DTYPE.to_owned(),
            support: column
                .support_counts()
                .iter()
                .map(|(status, rows)| ColumnSupportCountWire {
                    status: status.as_str().to_owned(),
                    rows: *rows as u64,
                })
                .collect(),
        }
    }
}

/// Stored metadata of a column claim.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExternalColumnClaimMetadata {
    /// Metadata format version.
    pub version: u16,
    /// Complete scientific, provider and column identity.
    pub identity: ExternalColumnIdentity,
    /// Always false: the numbers were computed outside Antecedent.
    pub native_estimation: bool,
}

/// A validated column claim: identity and digest, never the rows.
#[derive(Clone, Debug, PartialEq)]
pub struct ExternalColumnClaimArtifact {
    metadata: ExternalColumnClaimMetadata,
}

fn validate(meta: &ExternalColumnClaimMetadata, max_rows: u64) -> Result<(), IoError> {
    if meta.version != EXTERNAL_CLAIM_METADATA_VERSION {
        return Err(IoError::UnsupportedVersion { version: u32::from(meta.version) });
    }
    if meta.native_estimation {
        return Err(IoError::Convert("external claim cannot be native estimation".into()));
    }
    meta.identity.validate(max_rows)
}

impl ExternalColumnClaimArtifact {
    /// The column claim of a bound row-level result.
    ///
    /// # Errors
    /// A claim that is not a column, a blank contract id or an invalid
    /// coordinate refuses.
    pub fn from_bound_claim(
        claim: &BoundExternalClaim,
        causal_contract_id: &str,
    ) -> Result<Self, IoError> {
        Self::from_bound_claim_with_limits(
            claim,
            causal_contract_id,
            &ExternalColumnIntakeLimits::default(),
        )
    }

    /// [`Self::from_bound_claim`] under the caller's intake bounds instead of
    /// the byte-ceiling defaults.
    ///
    /// # Errors
    /// As [`Self::from_bound_claim`]; a column over `limits.max_rows` is `TooLarge`.
    pub fn from_bound_claim_with_limits(
        claim: &BoundExternalClaim,
        causal_contract_id: &str,
        limits: &ExternalColumnIntakeLimits,
    ) -> Result<Self, IoError> {
        let metadata = ExternalColumnClaimMetadata {
            version: EXTERNAL_CLAIM_METADATA_VERSION,
            identity: ExternalColumnIdentity::from_claim(
                claim,
                causal_contract_id,
                limits.max_rows,
            )?,
            native_estimation: false,
        };
        validate(&metadata, limits.max_rows)?;
        Ok(Self { metadata })
    }

    /// Bound metadata.
    #[must_use]
    pub fn metadata(&self) -> &ExternalColumnClaimMetadata {
        &self.metadata
    }

    /// Name of the external execution that produced the numbers.
    #[must_use]
    pub fn provenance_label(&self) -> String {
        let id = &self.metadata.identity.claim;
        format!("external:{}/{}@{}#{}", id.provider_id, id.object_id, id.version_id, id.snapshot_id)
    }

    /// Whether `values` is exactly the column this claim is bound to.
    #[must_use]
    pub fn covers(&self, values: &[f64]) -> bool {
        values.len() as u64 == self.metadata.identity.column.rows
            && values_digest(values) == self.metadata.identity.claim.values_blake3
    }

    /// Serialize through the checksummed sectioned container.
    ///
    /// # Errors
    /// A blank artifact id refuses; the byte size and the row count have no fixed ceiling.
    pub fn to_bytes(&self, artifact_id: &str) -> Result<Vec<u8>, IoError> {
        self.encode(artifact_id, self.metadata.identity.column.rows, None)
    }

    /// [`Self::to_bytes`] under the caller's intake bounds.
    ///
    /// # Errors
    /// As [`Self::to_bytes`]; a bound of `limits` exceeded refuses.
    pub fn to_bytes_with_limits(
        &self,
        artifact_id: &str,
        limits: &ExternalColumnIntakeLimits,
    ) -> Result<Vec<u8>, IoError> {
        self.encode(artifact_id, limits.max_rows, Some(limits.max_bytes))
    }

    fn encode(
        &self,
        artifact_id: &str,
        max_rows: u64,
        max_bytes: Option<usize>,
    ) -> Result<Vec<u8>, IoError> {
        validate(&self.metadata, max_rows)?;
        crate::artifact_codec::encode_sectioned_io(
            &crate::ArtifactContainer {
                kind: ARTIFACT_KIND,
                note: "external_column_claim",
                max_bytes,
                artifact_id,
                library_version: env!("CARGO_PKG_VERSION"),
            },
            META_SECTION,
            &self.metadata,
            &[],
            "unsupported external column claim layout",
        )
    }

    /// Load and check against an independently retained identity.
    ///
    /// # Errors
    /// Oversized, truncated, corrupt, incompatible or semantically changed
    /// artifacts refuse.
    ///
    /// The byte ceiling is the ambient memory limit (the active workflow's, or the untrusted-bytes default outside one), the default for
    /// bytes read without a context; a caller with an execution context reads through
    /// [`Self::from_bytes_in`], which raises the ceiling to the context's memory limit.
    pub fn from_bytes(bytes: &[u8], expected: &ExternalColumnIdentity) -> Result<Self, IoError> {
        Self::from_bytes_within(
            bytes,
            expected,
            crate::artifact_admission::artifact_byte_ceiling_ambient(),
        )
    }

    /// [`Self::from_bytes`] under the execution context: the context's memory limit is the byte
    /// ceiling, and the bytes are admitted against it for the decode.
    ///
    /// # Errors
    /// As [`Self::from_bytes`], and an admission refusal when the context cannot admit the bytes.
    pub fn from_bytes_in(
        bytes: &[u8],
        expected: &ExternalColumnIdentity,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, IoError> {
        let _lease = crate::artifact_admission::admit_artifact(ctx, bytes)?;
        Self::from_bytes_with_limits(bytes, expected, &ExternalColumnIntakeLimits::in_context(ctx))
    }

    /// [`Self::from_bytes_in`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` before they are read.
    ///
    /// # Errors
    /// As [`Self::from_bytes_in`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn from_bytes_expecting_in(
        bytes: &[u8],
        expected: &ExternalColumnIdentity,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, IoError> {
        crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes_in(bytes, expected, ctx)
        })
    }

    /// As [`Self::from_bytes`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::from_bytes`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn from_bytes_expecting(
        bytes: &[u8],
        expected: &ExternalColumnIdentity,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes(bytes, expected)
        })
    }

    /// [`Self::from_bytes`] under the caller's byte bound instead of the default ceiling.
    ///
    /// # Errors
    /// As [`Self::from_bytes`]; a file over `max_bytes` is `TooLarge`.
    pub fn from_bytes_within(
        bytes: &[u8],
        expected: &ExternalColumnIdentity,
        max_bytes: usize,
    ) -> Result<Self, IoError> {
        Self::from_bytes_with_limits(
            bytes,
            expected,
            &ExternalColumnIntakeLimits { max_bytes, ..ExternalColumnIntakeLimits::default() },
        )
    }

    /// As [`Self::from_bytes_within`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::from_bytes_within`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn from_bytes_within_expecting(
        bytes: &[u8],
        expected: &ExternalColumnIdentity,
        max_bytes: usize,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes_within(bytes, expected, max_bytes)
        })
    }

    /// [`Self::from_bytes`] under the caller's intake bounds instead of the defaults.
    ///
    /// # Errors
    /// As [`Self::from_bytes`]; a bound of `limits` exceeded is `TooLarge`.
    pub fn from_bytes_with_limits(
        bytes: &[u8],
        expected: &ExternalColumnIdentity,
        limits: &ExternalColumnIntakeLimits,
    ) -> Result<Self, IoError> {
        let max_bytes = limits.max_bytes;
        if bytes.len() > max_bytes {
            return Err(IoError::TooLarge);
        }
        expected.validate(limits.max_rows)?;
        let (metadata, []): (ExternalColumnClaimMetadata, _) =
            crate::artifact_codec::decode_sectioned_io(
                ARTIFACT_KIND,
                max_bytes,
                META_SECTION,
                &[],
                "unsupported external column claim layout",
                bytes,
            )?;
        if metadata.identity != *expected {
            return Err(IoError::Refused {
                code: antecedent_core::reason_code!("external_binding_mismatch"),
                message: "external_column_claim.identity_expected: claim identity differs from the consumer's checked contract".into(),
            });
        }
        validate(&metadata, limits.max_rows)?;
        Ok(Self { metadata })
    }

    /// As [`Self::from_bytes_with_limits`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::from_bytes_with_limits`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn from_bytes_with_limits_expecting(
        bytes: &[u8],
        expected: &ExternalColumnIdentity,
        limits: &ExternalColumnIntakeLimits,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes_with_limits(bytes, expected, limits)
        })
    }
}

#[cfg(test)]
mod memory_limit_tests {
    use super::*;

    #[test]
    fn external_column_claim_artifact_in_refuses_over_a_small_memory_limit() {
        let ctx =
            antecedent_core::ExecutionContext::production_default(0).with_memory_limit(Some(1024));
        let bytes = vec![0u8; 4096];
        let identity = ExternalColumnIdentity {
            claim: crate::external_claim_artifact::retained_tests::placeholder_identity(),
            column: ColumnIdentityWire { rows: 0, dtype: "f64".into(), support: vec![] },
        };
        assert!(ExternalColumnClaimArtifact::from_bytes_in(&bytes, &identity, &ctx).is_err());
    }
}

#[cfg(test)]
mod retained_tests {
    use super::*;
    use crate::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one generated check per loader of this module, kept together"
    )]
    fn external_column_claim_artifact_expecting_binds_the_retained_bytes() {
        let bytes: &[u8] = b"not an artifact";
        let retained = RetainedArtifactIdentity::of_bytes(bytes);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        // ExternalColumnClaimArtifact::from_bytes_expecting
        assert_eq!(
            format!(
                "{:?}",
                ExternalColumnClaimArtifact::from_bytes_expecting(
                    bytes,
                    &ExternalColumnIdentity {
                        claim: crate::external_claim_artifact::retained_tests::placeholder_identity(
                        ),
                        column: ColumnIdentityWire {
                            rows: 0,
                            dtype: "f64".into(),
                            support: vec![]
                        }
                    },
                    &retained
                )
                .err()
            ),
            format!(
                "{:?}",
                ExternalColumnClaimArtifact::from_bytes(
                    bytes,
                    &ExternalColumnIdentity {
                        claim: crate::external_claim_artifact::retained_tests::placeholder_identity(
                        ),
                        column: ColumnIdentityWire {
                            rows: 0,
                            dtype: "f64".into(),
                            support: vec![]
                        }
                    }
                )
                .err()
            ),
        );
        let refused = format!(
            "{:?}",
            ExternalColumnClaimArtifact::from_bytes_expecting(
                bytes,
                &ExternalColumnIdentity {
                    claim: crate::external_claim_artifact::retained_tests::placeholder_identity(),
                    column: ColumnIdentityWire { rows: 0, dtype: "f64".into(), support: vec![] }
                },
                &other
            )
            .err()
        );
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
        // ExternalColumnClaimArtifact::from_bytes_within_expecting
        assert_eq!(
            format!(
                "{:?}",
                ExternalColumnClaimArtifact::from_bytes_within_expecting(
                    bytes,
                    &ExternalColumnIdentity {
                        claim: crate::external_claim_artifact::retained_tests::placeholder_identity(
                        ),
                        column: ColumnIdentityWire {
                            rows: 0,
                            dtype: "f64".into(),
                            support: vec![]
                        }
                    },
                    1 << 20,
                    &retained
                )
                .err()
            ),
            format!(
                "{:?}",
                ExternalColumnClaimArtifact::from_bytes_within(
                    bytes,
                    &ExternalColumnIdentity {
                        claim: crate::external_claim_artifact::retained_tests::placeholder_identity(
                        ),
                        column: ColumnIdentityWire {
                            rows: 0,
                            dtype: "f64".into(),
                            support: vec![]
                        }
                    },
                    1 << 20
                )
                .err()
            ),
        );
        let refused = format!(
            "{:?}",
            ExternalColumnClaimArtifact::from_bytes_within_expecting(
                bytes,
                &ExternalColumnIdentity {
                    claim: crate::external_claim_artifact::retained_tests::placeholder_identity(),
                    column: ColumnIdentityWire { rows: 0, dtype: "f64".into(), support: vec![] }
                },
                1 << 20,
                &other
            )
            .err()
        );
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
        // ExternalColumnClaimArtifact::from_bytes_with_limits_expecting
        assert_eq!(
            format!(
                "{:?}",
                ExternalColumnClaimArtifact::from_bytes_with_limits_expecting(
                    bytes,
                    &ExternalColumnIdentity {
                        claim: crate::external_claim_artifact::retained_tests::placeholder_identity(
                        ),
                        column: ColumnIdentityWire {
                            rows: 0,
                            dtype: "f64".into(),
                            support: vec![]
                        }
                    },
                    &ExternalColumnIntakeLimits::default(),
                    &retained
                )
                .err()
            ),
            format!(
                "{:?}",
                ExternalColumnClaimArtifact::from_bytes_with_limits(
                    bytes,
                    &ExternalColumnIdentity {
                        claim: crate::external_claim_artifact::retained_tests::placeholder_identity(
                        ),
                        column: ColumnIdentityWire {
                            rows: 0,
                            dtype: "f64".into(),
                            support: vec![]
                        }
                    },
                    &ExternalColumnIntakeLimits::default()
                )
                .err()
            ),
        );
        let refused = format!(
            "{:?}",
            ExternalColumnClaimArtifact::from_bytes_with_limits_expecting(
                bytes,
                &ExternalColumnIdentity {
                    claim: crate::external_claim_artifact::retained_tests::placeholder_identity(),
                    column: ColumnIdentityWire { rows: 0, dtype: "f64".into(), support: vec![] }
                },
                &ExternalColumnIntakeLimits::default(),
                &other
            )
            .err()
        );
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }

    #[test]
    fn external_column_claim_artifact_expecting_binds_the_retained_bytes_with_a_context_refuses_other_bytes()
     {
        let bytes: &[u8] = b"not an artifact";
        let _retained = RetainedArtifactIdentity::of_bytes(bytes);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        let ctx = antecedent_core::ExecutionContext::production_default(0);
        for refused in [ExternalColumnClaimArtifact::from_bytes_expecting_in(
            bytes,
            &ExternalColumnIdentity {
                claim: crate::external_claim_artifact::retained_tests::placeholder_identity(),
                column: ColumnIdentityWire { rows: 0, dtype: "f64".into(), support: vec![] },
            },
            &other,
            &ctx,
        )
        .err()
        .map(|error| format!("{error:?}"))]
        {
            let refused = refused.expect("other bytes are refused");
            assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
        }
    }
}
