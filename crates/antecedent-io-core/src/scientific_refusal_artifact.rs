//! The saved form of a scientific refusal.
//!
//! Kind `scientific_refusal_v1`: one JSON body (sorted keys, a `format` marker and a
//! domain-separated digest of everything else, kept under `identity`) inside a one-family study
//! container. A refusal states what the library declined to claim; saving it keeps that
//! statement, not a result. A consumer opens the container first, parses the family text under
//! the artifact ceiling, checks the `format` marker, the field layout, the digest and the
//! retained identity, and returns the record unchanged. Nothing is recomputed: a refusal has no
//! computation behind it, so the digest is the only claim the saved form makes.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::IoError;
use crate::artifact_admission::admit_artifact_bytes;
use crate::canonical_json::canonical_json_value_digest;
use crate::compiled_study::{export_family_artifact, open_family_artifact};

/// The artifact kind and the body's `format` marker.
pub const SCIENTIFIC_REFUSAL_KIND: &str = "scientific_refusal_v1";
const DOMAIN: &str = "scientific_refusal.v1";
const VERSION: u64 = 1;

/// The stored body of a scientific refusal, field for field (without its identity).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScientificRefusalRecord {
    /// The artifact format marker.
    pub format: String,
    /// The encoding version.
    pub version: u64,
    /// The stable reason code.
    pub code: String,
    /// The human message.
    pub message: String,
    /// The stable detail id, when the refusal states one.
    pub detail: Option<String>,
    /// The stage that refused, when it states one.
    pub stage: Option<String>,
    /// What would let the request proceed, when stated.
    pub remedy: Option<String>,
    /// The thing the refusal is about, as JSON.
    pub offending: Value,
    /// Every further named field the refusal carries.
    pub fields: Map<String, Value>,
    /// The operation that was refused, when it states one.
    pub operation: Option<String>,
}

/// A refusal artifact as it is exported or read back: the record and its identity.
#[derive(Clone, Debug, PartialEq)]
pub struct SavedScientificRefusal {
    /// The record the artifact holds.
    pub record: ScientificRefusalRecord,
    /// The domain-separated digest of the record, which the container retains.
    pub identity: String,
}

impl ScientificRefusalRecord {
    /// The record of a refusal with these fields.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        code: &str,
        message: &str,
        detail: Option<&str>,
        stage: Option<&str>,
        remedy: Option<&str>,
        offending: Value,
        fields: Map<String, Value>,
        operation: Option<&str>,
    ) -> Self {
        Self {
            format: SCIENTIFIC_REFUSAL_KIND.to_owned(),
            version: VERSION,
            code: code.to_owned(),
            message: message.to_owned(),
            detail: detail.map(str::to_owned),
            stage: stage.map(str::to_owned),
            remedy: remedy.map(str::to_owned),
            offending,
            fields,
            operation: operation.map(str::to_owned),
        }
    }

    /// Seal the record into a study container; returns the container and the identity it
    /// retains.
    ///
    /// # Errors
    /// A blank code, a non-finite number or excessive nesting (which the canonical digest
    /// refuses), a body over the artifact ceiling, or a container refusal.
    pub fn export(&self) -> Result<(Vec<u8>, String), IoError> {
        if self.code.is_empty() {
            return Err(IoError::Convert("a refusal artifact needs a code".into()));
        }
        let Value::Object(mut body) = serde_json::to_value(self).map_err(|error| {
            IoError::Convert(format!("refusal contains a non-portable field: {error}"))
        })?
        else {
            return Err(IoError::Convert("the refusal body is not an object".into()));
        };
        let identity =
            canonical_json_value_digest(DOMAIN, &Value::Object(body.clone())).map_err(|error| {
                IoError::Convert(format!("refusal contains a non-portable field: {error}"))
            })?;
        body.insert("identity".to_owned(), Value::String(identity.clone()));
        let text = serde_json::to_vec(&Value::Object(body))
            .map_err(|error| IoError::Convert(error.to_string()))?;
        let container =
            export_family_artifact(SCIENTIFIC_REFUSAL_KIND, &[identity.as_str()], text)?;
        Ok((container, identity))
    }

    /// Open a saved refusal.
    ///
    /// `bytes` must be the study container `export` wrote; `expected_identity` is the identity
    /// the consumer retained independently of the bytes.
    ///
    /// # Errors
    /// `compiled_study.retired_format` for bare bytes, another family's container or a damaged
    /// container; a conversion refusal for a body that is not JSON, names another format or
    /// version, carries other fields, has a digest that does not match its content, or has an
    /// identity other than the retained one.
    pub fn consume(
        bytes: &[u8],
        expected_identity: Option<&str>,
        ctx: &ExecutionContext,
    ) -> Result<SavedScientificRefusal, IoError> {
        let family = open_family_artifact(bytes, SCIENTIFIC_REFUSAL_KIND)?;
        let _lease = admit_artifact_bytes(ctx, family.bytes.len())?;
        let malformed = |why: &str| IoError::Convert(format!("refusal artifact: {why}"));
        let Ok(Value::Object(mut body)) = serde_json::from_slice::<Value>(&family.bytes) else {
            return Err(malformed("not a JSON object"));
        };
        let stored = body.remove("identity");
        let digest = canonical_json_value_digest(DOMAIN, &Value::Object(body.clone()))
            .map_err(|_| malformed("invalid values"))?;
        let record: Self = serde_json::from_value(Value::Object(body))
            .map_err(|_| malformed("invalid fields or layout"))?;
        if record.format != SCIENTIFIC_REFUSAL_KIND
            || record.version != VERSION
            || record.code.is_empty()
        {
            return Err(malformed("invalid fields or layout"));
        }
        if stored.as_ref().and_then(Value::as_str) != Some(digest.as_str()) {
            return Err(malformed("identity does not match the content"));
        }
        if expected_identity.is_some_and(|expected| expected != digest) {
            return Err(malformed(
                "identity differs from independently retained expected_identity",
            ));
        }
        Ok(SavedScientificRefusal { record, identity: digest })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refusal() -> ScientificRefusalRecord {
        let mut fields = Map::new();
        fields.insert("expected".into(), serde_json::json!({"rows": 3}));
        fields.insert("supplied".into(), serde_json::json!(null));
        ScientificRefusalRecord::new(
            "invalid_argument",
            "the request cannot be answered",
            Some("study.example_detail"),
            Some("estimate"),
            None,
            serde_json::json!(["treatment", 1, 1.5]),
            fields,
            Some("analyze"),
        )
    }

    #[test]
    fn export_then_consume_gives_the_same_refusal() {
        let ctx = ExecutionContext::for_tests(1);
        let record = refusal();
        let (container, identity) = record.export().expect("exports");
        let saved =
            ScientificRefusalRecord::consume(&container, Some(&identity), &ctx).expect("consumes");
        assert_eq!(saved.record, record);
        assert_eq!(saved.identity, identity);
    }

    #[test]
    fn an_integer_and_a_float_of_one_value_keep_distinct_identities() {
        let mut other = refusal();
        other.offending = serde_json::json!(["treatment", 1.0, 1.5]);
        assert_ne!(refusal().export().expect("exports").1, other.export().expect("exports").1);
    }

    #[test]
    fn a_resealed_edit_does_not_admit_under_the_original_identity() {
        let ctx = ExecutionContext::for_tests(1);
        let (_, identity) = refusal().export().expect("exports");
        let mut edited = refusal();
        edited.message = "another message".to_owned();
        let (container, _) = edited.export().expect("exports");
        assert!(ScientificRefusalRecord::consume(&container, None, &ctx).is_ok());
        let refused = ScientificRefusalRecord::consume(&container, Some(&identity), &ctx)
            .expect_err("another identity refuses");
        assert!(refused.to_string().contains("independently retained"));
    }

    #[test]
    fn an_edited_body_without_its_identity_refuses() {
        let ctx = ExecutionContext::for_tests(1);
        let (container, identity) = refusal().export().expect("exports");
        let family = open_family_artifact(&container, SCIENTIFIC_REFUSAL_KIND).expect("opens");
        let edited = String::from_utf8(family.bytes).expect("utf-8").replacen(
            "the request cannot",
            "the request can",
            1,
        );
        let rewrapped =
            export_family_artifact(SCIENTIFIC_REFUSAL_KIND, &[identity.as_str()], edited)
                .expect("wraps");
        let refused = ScientificRefusalRecord::consume(&rewrapped, None, &ctx)
            .expect_err("a tampered body refuses");
        assert!(refused.to_string().contains("does not match the content"));
    }

    #[test]
    fn an_extra_field_refuses() {
        let ctx = ExecutionContext::for_tests(1);
        let (container, identity) = refusal().export().expect("exports");
        let family = open_family_artifact(&container, SCIENTIFIC_REFUSAL_KIND).expect("opens");
        let edited = String::from_utf8(family.bytes).expect("utf-8").replacen(
            "\"code\"",
            "\"extra\":1,\"code\"",
            1,
        );
        let rewrapped =
            export_family_artifact(SCIENTIFIC_REFUSAL_KIND, &[identity.as_str()], edited)
                .expect("wraps");
        assert!(ScientificRefusalRecord::consume(&rewrapped, None, &ctx).is_err());
    }

    #[test]
    fn bare_bytes_refuse_as_the_retired_format() {
        let ctx = ExecutionContext::for_tests(1);
        let refused = ScientificRefusalRecord::consume(b"{\"format\":\"x\"}", None, &ctx)
            .expect_err("bare bytes refuse");
        assert!(refused.to_string().contains("compiled_study.retired_format"));
    }
}
