//! The saved form of a descriptive raw-versus-adjusted comparison.
//!
//! Kind `descriptive_comparison_v1`: a JSON body of the two arms' sufficient statistics
//! `[count, mean, sum of squared deviations]`, the adjusted estimate, and the raw difference,
//! Welch standard error and gap, with a digest of the content, inside a one-family study
//! container. A consumer opens the container, checks the digest and the retained identity,
//! re-derives the raw contrast from the stored arms ([`RawContrast::from_arms`]) and accepts
//! only the identical stored values.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::descriptive_comparison::{ArmSummary, RawContrast};
use crate::saved_descriptive_artifact::{SavedDescriptiveError, open_body, seal_body};

/// The artifact kind and the body's `format` marker.
pub const DESCRIPTIVE_COMPARISON_KIND: &str = "descriptive_comparison_v1";
const DOMAIN: &str = "antecedent.descriptive.report.v2";
const SCALE: &str = "mean_difference";
const CLAIM: &str = "point_only";
const INTERPRETATION: &str = "descriptive_not_causal_decomposition";

/// The stored body of a descriptive comparison, field for field.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DescriptiveComparisonRecord {
    /// The artifact format marker.
    pub format: String,
    /// The reporting scale (always `mean_difference`).
    pub scale: String,
    /// The claim (always `point_only`).
    pub claim: String,
    /// The stated interpretation.
    pub interpretation: String,
    /// The active arm as `[count, mean, sum of squared deviations]`.
    pub active: (u64, f64, f64),
    /// The control arm as `[count, mean, sum of squared deviations]`.
    pub control: (u64, f64, f64),
    /// The adjusted estimate it was set beside.
    pub adjusted_estimate: f64,
    /// The adjusted estimate's standard error, when carried.
    pub adjusted_standard_error: Option<f64>,
    /// `mean(active) - mean(control)`.
    pub raw_difference: f64,
    /// The raw Welch standard error, when both arms have two rows.
    pub raw_standard_error: Option<f64>,
    /// `raw_difference - adjusted_estimate`.
    pub gap: f64,
}

impl DescriptiveComparisonRecord {
    /// The record of a comparison whose arms, adjusted estimate and derived values are given.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        scale: &str,
        claim: &str,
        interpretation: &str,
        active: (u64, f64, f64),
        control: (u64, f64, f64),
        adjusted_estimate: f64,
        adjusted_standard_error: Option<f64>,
        raw_difference: f64,
        raw_standard_error: Option<f64>,
        gap: f64,
    ) -> Self {
        Self {
            format: DESCRIPTIVE_COMPARISON_KIND.to_owned(),
            scale: scale.to_owned(),
            claim: claim.to_owned(),
            interpretation: interpretation.to_owned(),
            active,
            control,
            adjusted_estimate,
            adjusted_standard_error,
            raw_difference,
            raw_standard_error,
            gap,
        }
    }

    /// Seal the record into a study container; returns the container and its content digest.
    ///
    /// # Errors
    /// A non-finite number, which JSON cannot carry, or a container refusal.
    pub fn export(&self) -> Result<(Vec<u8>, String), SavedDescriptiveError> {
        let numbers = [
            self.active.1,
            self.active.2,
            self.control.1,
            self.control.2,
            self.adjusted_estimate,
            self.raw_difference,
            self.gap,
        ]
        .into_iter()
        .chain(self.adjusted_standard_error)
        .chain(self.raw_standard_error);
        if numbers.into_iter().any(|number| !number.is_finite()) {
            return Err(SavedDescriptiveError::malformed("a stored number must be finite"));
        }
        let body = serde_json::to_value(self)
            .map_err(|error| SavedDescriptiveError::malformed(error.to_string()))?;
        seal_body(DESCRIPTIVE_COMPARISON_KIND, DOMAIN, body)
    }

    /// Open a saved comparison and replay it.
    ///
    /// `bytes` must be the study container `export` wrote; `expected_identity` is the digest
    /// the consumer retained. The digest, the fields and the stored result are all checked.
    ///
    /// # Errors
    /// [`SavedDescriptiveError::Container`] for bare bytes (`compiled_study.retired_format`),
    /// another family or a damaged container; `Malformed` for a tampered or ill formed body;
    /// `ResultMismatch` when the stored result does not reproduce.
    pub fn consume(
        bytes: &[u8],
        expected_identity: Option<&str>,
        ctx: &ExecutionContext,
    ) -> Result<Self, SavedDescriptiveError> {
        let (body, _) =
            open_body(bytes, DESCRIPTIVE_COMPARISON_KIND, DOMAIN, expected_identity, ctx)?;
        let record: Self = serde_json::from_value(Value::Object(body)).map_err(|_| {
            SavedDescriptiveError::malformed("unexpected fields, scale, claim or interpretation")
        })?;
        if record.claim != CLAIM || record.scale != SCALE || record.interpretation != INTERPRETATION
        {
            return Err(SavedDescriptiveError::malformed(
                "unexpected fields, scale, claim or interpretation",
            ));
        }
        let active = arm("active", record.active)?;
        let control = arm("control", record.control)?;
        if !record.adjusted_estimate.is_finite() {
            return Err(SavedDescriptiveError::malformed(
                "adjusted_estimate must be a finite number",
            ));
        }
        if record.adjusted_standard_error.is_some_and(|se| !(se.is_finite() && se >= 0.0)) {
            return Err(SavedDescriptiveError::malformed(
                "adjusted_standard_error must be a non-negative number or null",
            ));
        }
        let raw = RawContrast::from_arms(active, control);
        if record.raw_difference != raw.difference
            || record.raw_standard_error != raw.se.available().copied()
            || record.gap != raw.difference - record.adjusted_estimate
        {
            return Err(SavedDescriptiveError::ResultMismatch(
                "the stored result does not reproduce from its sufficient statistics".to_owned(),
            ));
        }
        Ok(record)
    }
}

fn arm(name: &str, (n, mean, m2): (u64, f64, f64)) -> Result<ArmSummary, SavedDescriptiveError> {
    if n >= 1 && mean.is_finite() && m2.is_finite() && m2 >= 0.0 {
        if let Ok(n) = usize::try_from(n) {
            return Ok(ArmSummary { n, mean, m2 });
        }
    }
    Err(SavedDescriptiveError::malformed(format!(
        "{name} must be [count >= 1, mean, non-negative sum of squares]"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn comparison() -> DescriptiveComparisonRecord {
        let active = ArmSummary { n: 4, mean: 3.0, m2: 2.0 };
        let control = ArmSummary { n: 5, mean: 1.5, m2: 4.0 };
        let raw = RawContrast::from_arms(active, control);
        DescriptiveComparisonRecord::new(
            SCALE,
            CLAIM,
            INTERPRETATION,
            (4, 3.0, 2.0),
            (5, 1.5, 4.0),
            1.0,
            Some(0.25),
            raw.difference,
            raw.se.available().copied(),
            raw.difference - 1.0,
        )
    }

    #[test]
    fn export_then_consume_gives_the_same_comparison() {
        let ctx = ExecutionContext::for_tests(1);
        let record = comparison();
        let (container, digest) = record.export().expect("exports");
        let back = DescriptiveComparisonRecord::consume(&container, Some(&digest), &ctx)
            .expect("consumes");
        assert_eq!(back, record);
    }

    #[test]
    fn a_tampered_body_refuses() {
        let ctx = ExecutionContext::for_tests(1);
        let mut record = comparison();
        let (_, digest) = record.export().expect("exports");
        // A resealed edit keeps the digest valid but cannot reproduce from the arms.
        record.gap += 1.0;
        let (container, _) = record.export().expect("exports");
        let refused = DescriptiveComparisonRecord::consume(&container, None, &ctx);
        assert!(matches!(refused, Err(SavedDescriptiveError::ResultMismatch(_))));
        // The retained identity of the original does not admit the edited one.
        let refused = DescriptiveComparisonRecord::consume(&container, Some(&digest), &ctx);
        assert!(matches!(refused, Err(SavedDescriptiveError::Malformed(_))));
    }

    #[test]
    fn an_edited_body_without_its_digest_refuses() {
        let ctx = ExecutionContext::for_tests(1);
        let (container, digest) = comparison().export().expect("exports");
        let family = antecedent_io_core::compiled_study::open_family_artifact(
            &container,
            DESCRIPTIVE_COMPARISON_KIND,
        )
        .expect("opens");
        let edited =
            String::from_utf8(family.bytes).expect("utf-8").replacen("point_only", "point_onlx", 1);
        let rewrapped = antecedent_io_core::compiled_study::export_family_artifact(
            DESCRIPTIVE_COMPARISON_KIND,
            &[digest.as_str()],
            edited,
        )
        .expect("wraps");
        let refused = DescriptiveComparisonRecord::consume(&rewrapped, None, &ctx);
        assert!(matches!(refused, Err(SavedDescriptiveError::Malformed(_))));
    }

    #[test]
    fn bare_bytes_refuse_as_the_retired_format() {
        let ctx = ExecutionContext::for_tests(1);
        let refused = DescriptiveComparisonRecord::consume(b"{\"format\":\"x\"}", None, &ctx)
            .expect_err("bare bytes refuse");
        assert!(refused.to_string().contains("compiled_study.retired_format"));
    }
}
