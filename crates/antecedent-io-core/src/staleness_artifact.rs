//! Portable staleness baseline: the summary of a plan's data that new data is compared with.
//!
//! The baseline is written once by the producer of a plan (or of an exported result) and read
//! by a consumer that holds only these bytes and new data. It carries no rows except a bounded
//! uniform subsample of the numeric covariates, so a consumer can test for drift without the
//! producer and without the original data. Everything a staleness diagnostic reads is here:
//! the schema, the plan's roles, per-column moments, quantile bins, level counts, missingness
//! counts, the joint moments and subsample of the covariates, the propensity overlap summary,
//! the recorded assumption checks, and (for a Bayesian plan) the sufficient statistics of the
//! outcome regression.
//!
//! The seal is a digest of every other field. [`StalenessBaselineWire::consume`] refuses bytes
//! whose seal, marker, version, feature or kind does not verify, so a tampered or truncated
//! baseline is never read as a valid one.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::IoError;
use serde::{Deserialize, Serialize};

mod admitted;
pub use admitted::AdmittedStalenessBaseline;

/// Byte marker ahead of the encoded baseline.
pub const STALENESS_BASELINE_MAGIC: &[u8] = b"ANTSTALEBASE1";
/// The default largest encoded baseline accepted before decoding when it is read without an
/// execution context; a caller with a context reads through
/// [`StalenessBaselineWire::consume_in`] or [`StalenessBaselineWire::consume_admitted`], which
/// take the ceiling from the context's memory limit. Export applies no fixed ceiling.
#[deprecated(
    since = "3.1.0",
    note = "the default readers are bounded by the ambient memory limit; removed in 4.0"
)]
pub const STALENESS_BASELINE_MAX_BYTES: usize = 64_000_000;
/// Wire format version of a baseline whose missingness patterns fit one 64-bit word.
pub const STALENESS_BASELINE_VERSION: u32 = 1;
/// Wire format version of a baseline that stores wide missingness patterns (more than 64 plan
/// columns). A reader of version 1 refuses it; the narrow encoding is unchanged, so every
/// baseline that fits one word keeps its bytes and its seal.
pub const STALENESS_BASELINE_WIDE_VERSION: u32 = 2;
/// Required feature of a staleness baseline.
pub const STALENESS_BASELINE_FEATURE: &str = "staleness_baseline_v1";
/// Additional required feature of a baseline that records the conditional independencies the
/// plan's graph implies. A baseline without them keeps its bytes and its seal.
pub const STALENESS_IMPLICATIONS_FEATURE: &str = "staleness_graph_implications_v1";
/// Most plan columns whose missingness patterns are stored as one 64-bit word.
pub const NARROW_PATTERN_COLUMNS: usize = 64;

/// Numeric summary of one column over its observed rows.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct NumericProfileWire {
    /// Mean of the observed values.
    pub mean: f64,
    /// Centered sum of squares of the observed values.
    pub m2: f64,
    /// Smallest observed value.
    pub min: f64,
    /// Largest observed value.
    pub max: f64,
    /// Interior quantile bin edges, ascending and distinct. `edges.len() + 1` bins.
    pub edges: Vec<f64>,
    /// Observed count per bin (a value equal to an edge falls in the upper bin).
    pub bin_counts: Vec<u64>,
}

/// One categorical level and its observed count.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct LevelCountWire {
    /// Level label.
    pub label: String,
    /// Observed rows at this level.
    pub count: u64,
}

/// Profile of one schema column.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct StalenessColumnWire {
    /// Column name.
    pub name: String,
    /// Declared value type label (`continuous`, `binary`, `categorical`, ...).
    pub value_type: String,
    /// Storage kind label (`float64`, `int64`, `boolean`, `categorical`, ...).
    pub storage: String,
    /// Role in the plan (`treatment`, `outcome`, `adjustment`, `period` or `other`).
    pub role: String,
    /// Observed rows.
    pub n_valid: u64,
    /// Missing rows.
    pub n_missing: u64,
    /// Numeric summary, for a column read as numbers.
    pub numeric: Option<NumericProfileWire>,
    /// Level counts, for a categorical column.
    pub levels: Option<Vec<LevelCountWire>>,
}

/// Joint moments and a uniform subsample of the numeric covariates (complete rows only).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct JointProfileWire {
    /// Covariates, in order.
    pub columns: Vec<String>,
    /// Complete rows summarized.
    pub n: u64,
    /// Mean vector.
    pub mean: Vec<f64>,
    /// Row-major centered scatter matrix.
    pub m2: Vec<f64>,
    /// Row-major subsample, `subsample_rows × columns.len()`.
    pub subsample: Vec<f64>,
    /// Rows in the subsample.
    pub subsample_rows: u64,
}

/// Counts of the missingness patterns over the plan's columns.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct MissingPatternWire {
    /// Columns the pattern bits refer to (bit `i` set means column `i` is missing).
    pub columns: Vec<String>,
    /// `(pattern, count)` in ascending pattern order, for at most [`NARROW_PATTERN_COLUMNS`]
    /// columns (empty otherwise).
    pub patterns: Vec<(u64, u64)>,
    /// `(pattern words, count)` in ascending pattern order, for more than
    /// [`NARROW_PATTERN_COLUMNS`] columns: word `w` holds the bits of columns `64 w ..`, least
    /// significant bit first, and trailing zero words are omitted. Absent (and not encoded) for a
    /// narrow plan.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub wide_patterns: Vec<(Vec<u64>, u64)>,
}

impl MissingPatternWire {
    /// Every pattern as trimmed words with its count, narrow or wide, in ascending order.
    #[must_use]
    pub fn word_patterns(&self) -> Vec<(Vec<u64>, u64)> {
        let mut out: Vec<(Vec<u64>, u64)> = self
            .patterns
            .iter()
            .map(|(p, c)| (if *p == 0 { Vec::new() } else { vec![*p] }, *c))
            .collect();
        out.extend(self.wide_patterns.iter().map(|(words, c)| {
            let mut words = words.clone();
            while words.last() == Some(&0) {
                words.pop();
            }
            (words, *c)
        }));
        out
    }
}

/// Propensity overlap of the treatment on the stored adjustment set.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OverlapSummaryWire {
    /// Complete rows the propensity was fitted on.
    pub n: u64,
    /// Fraction of rows whose propensity lies outside `[epsilon, 1 - epsilon]`.
    pub extreme_fraction: f64,
    /// Effective sample size of the inverse-propensity weights divided by `n`.
    pub ess_ratio: f64,
    /// Smallest fitted propensity.
    pub min_propensity: f64,
    /// Largest fitted propensity.
    pub max_propensity: f64,
    /// Largest inverse-propensity weight.
    pub max_weight: f64,
    /// Largest absolute weighted standardized mean difference of the adjustment set.
    pub max_weighted_smd: f64,
    /// Positivity margin the extreme fraction was counted with.
    pub epsilon: f64,
}

/// One assumption check recorded on the plan's data, with the threshold it was judged by.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RecordedCheckWire {
    /// Check name.
    pub name: String,
    /// What a failure invalidates: `identification`, `design` or `target`.
    pub level: String,
    /// Statistic on the plan's data.
    pub statistic: f64,
    /// Threshold the statistic was judged by.
    pub threshold: f64,
    /// `at_most` (pass when the statistic is at most the threshold) or `at_least`.
    pub direction: String,
    /// Whether the check passed on the plan's data.
    pub passed: bool,
}

/// Sufficient statistics of the outcome regression of a Bayesian plan.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OutcomeModelWire {
    /// Design columns after the intercept (treatment, then the adjustment set).
    pub design: Vec<String>,
    /// Outcome column.
    pub outcome: String,
    /// Complete rows summarized.
    pub n: u64,
    /// Row-major `XᵀX` with the intercept first.
    pub xtx: Vec<f64>,
    /// `Xᵀy`.
    pub xty: Vec<f64>,
    /// `yᵀy`.
    pub yty: f64,
}

/// The sealed baseline of one plan's data snapshot.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct StalenessBaselineWire {
    /// Format version.
    pub version: u32,
    /// Required features.
    pub required_features: Vec<String>,
    /// Artifact kind.
    pub kind: String,
    /// Identity of the plan the baseline describes.
    pub plan_identity: String,
    /// Content identity of the data snapshot the baseline summarizes.
    pub snapshot: String,
    /// Identity of the policy the baseline was built under (bins, subsample, margins).
    pub policy: String,
    /// Treatment column, when the plan has one.
    pub treatment: Option<String>,
    /// Outcome column, when the plan has one.
    pub outcome: Option<String>,
    /// Stored adjustment set.
    pub adjustment: Vec<String>,
    /// Whether the plan is Bayesian.
    pub bayesian: bool,
    /// Column whose values define observation periods, when declared.
    pub period_column: Option<String>,
    /// Rows of the snapshot.
    pub rows: u64,
    /// Rows complete on the plan's columns.
    pub complete_rows: u64,
    /// Treatment arms (levels of a treatment with few distinct values) and their counts over
    /// the complete rows; empty for a continuous treatment or a plan without one.
    pub arms: Vec<LevelCountWire>,
    /// Column profiles in schema order.
    pub columns: Vec<StalenessColumnWire>,
    /// Joint covariate moments and subsample.
    pub joint: Option<JointProfileWire>,
    /// Missingness patterns over the plan's columns.
    pub missing: Option<MissingPatternWire>,
    /// Propensity overlap summary.
    pub overlap: Option<OverlapSummaryWire>,
    /// Recorded assumption checks.
    pub checks: Vec<RecordedCheckWire>,
    /// Outcome regression statistics of a Bayesian plan.
    pub outcome_model: Option<OutcomeModelWire>,
    /// Conditional independencies the plan's graph implies, tested on the plan's data. Absent
    /// (and not encoded) for a plan that declares no graph.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub implications: Option<GraphImplicationsWire>,
    /// Digest of every other field.
    pub seal: String,
}

/// Artifact kind of a staleness baseline.
pub const STALENESS_BASELINE_KIND: &str = crate::artifact_kinds::STALENESS_BASELINE;

/// The original wire order with an empty seal, borrowed for identity hashing.
struct Unsealed<'a>(&'a StalenessBaselineWire);

impl Serialize for Unsealed<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let wire = self.0;
        let fields = if wire.implications.is_some() { 22 } else { 21 };
        let mut state = serializer.serialize_struct("StalenessBaselineWire", fields)?;
        macro_rules! fields {
            ($($field:ident),* $(,)?) => {
                $(state.serialize_field(stringify!($field), &wire.$field)?;)*
            };
        }
        fields!(
            version,
            required_features,
            kind,
            plan_identity,
            snapshot,
            policy,
            treatment,
            outcome,
            adjustment,
            bayesian,
            period_column,
            rows,
            complete_rows,
            arms,
            columns,
            joint,
            missing,
            overlap,
            checks,
            outcome_model
        );
        if let Some(implications) = &wire.implications {
            state.serialize_field("implications", implications)?;
        }
        state.serialize_field("seal", "")?;
        state.end()
    }
}

impl StalenessBaselineWire {
    /// The seal this baseline should carry: the digest of every field but the seal.
    ///
    /// # Errors
    /// Encoding failure.
    pub fn expected_seal(&self) -> Result<String, IoError> {
        let unsealed = Unsealed(self);
        let digest = crate::identity::payload_digest_of(STALENESS_BASELINE_KIND, &unsealed)?;
        Ok(antecedent_core::SemanticDigest::from_bytes(digest).to_hex())
    }

    /// Stamp version, feature, kind and seal.
    ///
    /// # Errors
    /// Encoding failure.
    pub fn sealed(mut self) -> Result<Self, IoError> {
        self.version = if self.missing.as_ref().is_some_and(|m| !m.wide_patterns.is_empty()) {
            STALENESS_BASELINE_WIDE_VERSION
        } else {
            STALENESS_BASELINE_VERSION
        };
        self.required_features = self.expected_features();
        self.kind = STALENESS_BASELINE_KIND.into();
        self.seal = self.expected_seal()?;
        Ok(self)
    }

    /// Check version, feature, kind and seal.
    ///
    /// # Errors
    /// The first field that does not verify.
    pub fn verify(&self) -> Result<(), IoError> {
        let wide = self.missing.as_ref().is_some_and(|m| !m.wide_patterns.is_empty());
        let expected =
            if wide { STALENESS_BASELINE_WIDE_VERSION } else { STALENESS_BASELINE_VERSION };
        if self.version != expected {
            return Err(IoError::Convert(format!(
                "staleness baseline version {} is not {expected}",
                self.version
            )));
        }
        if self.required_features != self.expected_features() {
            return Err(IoError::Convert("staleness baseline requires an unknown feature".into()));
        }
        if self.kind != STALENESS_BASELINE_KIND {
            return Err(IoError::Convert(format!(
                "artifact kind {} is not a staleness baseline",
                self.kind
            )));
        }
        if let Some(joint) = &self.joint {
            let dim = joint.columns.len();
            let square = dim.checked_mul(dim);
            let sample =
                usize::try_from(joint.subsample_rows).ok().and_then(|rows| rows.checked_mul(dim));
            if joint.mean.len() != dim
                || square != Some(joint.m2.len())
                || sample != Some(joint.subsample.len())
            {
                return Err(IoError::Convert(
                    "staleness baseline joint profile shape is invalid".into(),
                ));
            }
        }
        if let Some(model) = &self.outcome_model {
            let p = model.design.len().checked_add(1);
            let square = p.and_then(|p| p.checked_mul(p));
            if p != Some(model.xty.len()) || square != Some(model.xtx.len()) {
                return Err(IoError::Convert(
                    "staleness baseline outcome model shape is invalid".into(),
                ));
            }
        }
        if self.seal != self.expected_seal()? {
            return Err(IoError::Convert("staleness baseline seal does not verify".into()));
        }
        Ok(())
    }

    /// Encode a sealed baseline.
    ///
    /// # Errors
    /// The baseline does not verify or encoding fails.
    pub fn export(&self) -> Result<Vec<u8>, IoError> {
        self.verify()?;
        let mut bytes = STALENESS_BASELINE_MAGIC.to_vec();
        ciborium::into_writer(self, &mut bytes).map_err(IoError::cbor_encode)?;
        crate::compiled_study::export_family_artifact(FAMILY_KIND, &[&self.seal], &bytes)
    }

    /// Decode and verify a baseline.
    ///
    /// # Errors
    /// Oversize input, a missing marker, a corrupt body, or a field that does not verify.
    ///
    /// The byte ceiling is the ambient memory limit (the active workflow's, or the untrusted-bytes default outside one) for bytes read without an execution context;
    /// a caller with a context reads through [`Self::consume_in`], which raises it to the
    /// context's memory limit.
    pub fn consume(bytes: &[u8]) -> Result<Self, IoError> {
        Self::consume_within_ceiling(
            bytes,
            crate::artifact_admission::artifact_byte_ceiling_ambient(),
        )
    }

    /// [`Self::consume`] under the execution context: the byte ceiling is the context's memory
    /// limit, and the bytes are admitted against it for the decode.
    ///
    /// # Errors
    /// As [`Self::consume`]; bytes the context cannot admit are an admission refusal.
    pub fn consume_in(
        bytes: &[u8],
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, IoError> {
        let _lease = crate::artifact_admission::admit_artifact(ctx, bytes)?;
        Self::consume_within_ceiling(bytes, crate::artifact_admission::artifact_byte_ceiling(ctx))
    }

    /// [`Self::consume_in`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` before they are read.
    ///
    /// # Errors
    /// As [`Self::consume_in`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn consume_expecting_in(
        bytes: &[u8],
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, IoError> {
        crate::compiled_study::load_family_expecting(bytes, retained, |bytes| {
            Self::consume_in(bytes, ctx)
        })
    }

    fn consume_within_ceiling(bytes: &[u8], ceiling: usize) -> Result<Self, IoError> {
        if bytes.len() > ceiling {
            return Err(IoError::Convert("staleness baseline exceeds the byte limit".into()));
        }
        let family = crate::compiled_study::open_family_artifact(bytes, FAMILY_KIND)?;
        let bytes = family.bytes.as_slice();
        let body = bytes
            .strip_prefix(STALENESS_BASELINE_MAGIC)
            .ok_or_else(|| IoError::Convert("bytes are not a staleness baseline".into()))?;
        let mut reader = std::io::Cursor::new(body);
        let wire: Self = ciborium::from_reader(&mut reader).map_err(IoError::cbor_decode)?;
        if reader.position() != body.len() as u64 {
            return Err(IoError::Convert("staleness baseline has trailing bytes".into()));
        }
        wire.verify()?;
        Ok(wire)
    }

    /// As [`Self::consume`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::consume`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn consume_expecting(
        bytes: &[u8],
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        crate::compiled_study::load_family_expecting(bytes, retained, Self::consume)
    }
}

/// One conditional independence the plan's graph implies, with its test on one snapshot.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ImpliedIndependenceWire {
    /// First column.
    pub x: String,
    /// Second column.
    pub y: String,
    /// Columns held fixed.
    pub given: Vec<String>,
    /// Test statistic on the snapshot; absent when the test could not be formed.
    pub statistic: Option<f64>,
    /// p-value of independence on the snapshot; absent when the test could not be formed.
    pub p_value: Option<f64>,
}

/// The conditional independencies a plan's graph implies among its measured columns.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct GraphImplicationsWire {
    /// Name of the conditional-independence test the statistics come from.
    pub test: String,
    /// Why no implication is listed, when the graph could not be read for them.
    pub unavailable: Option<String>,
    /// One entry per pair of columns the graph separates.
    pub items: Vec<ImpliedIndependenceWire>,
}

impl StalenessBaselineWire {
    /// The features a baseline with these fields requires of its reader.
    #[must_use]
    pub fn expected_features(&self) -> Vec<String> {
        let mut features = vec![STALENESS_BASELINE_FEATURE.to_owned()];
        if self.implications.is_some() {
            features.push(STALENESS_IMPLICATIONS_FEATURE.to_owned());
        }
        features
    }
}

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "staleness_baseline";

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal() -> StalenessBaselineWire {
        StalenessBaselineWire {
            version: 0,
            required_features: Vec::new(),
            kind: String::new(),
            plan_identity: "plan".into(),
            snapshot: "snap".into(),
            policy: "policy".into(),
            treatment: Some("t".into()),
            outcome: Some("y".into()),
            adjustment: vec!["z".into()],
            bayesian: false,
            period_column: None,
            rows: 3,
            complete_rows: 3,
            arms: Vec::new(),
            columns: vec![StalenessColumnWire {
                name: "z".into(),
                value_type: "continuous".into(),
                storage: "float64".into(),
                role: "adjustment".into(),
                n_valid: 3,
                n_missing: 0,
                numeric: Some(NumericProfileWire {
                    mean: 1.0,
                    m2: 2.0,
                    min: 0.0,
                    max: 2.0,
                    edges: vec![1.0],
                    bin_counts: vec![1, 2],
                }),
                levels: None,
            }],
            joint: None,
            missing: None,
            overlap: None,
            checks: Vec::new(),
            outcome_model: None,
            implications: None,
            seal: String::new(),
        }
    }

    fn wrapped(raw: &[u8]) -> Vec<u8> {
        crate::compiled_study::export_family_artifact(FAMILY_KIND, &[], raw).unwrap()
    }

    fn inner(container: &[u8]) -> Vec<u8> {
        crate::compiled_study::open_family_artifact(container, FAMILY_KIND).unwrap().bytes
    }

    #[test]
    fn graph_implications_need_their_feature_and_leave_other_baselines_unchanged() {
        let plain = minimal().sealed().unwrap();
        assert_eq!(plain.required_features, [STALENESS_BASELINE_FEATURE]);
        let mut with = minimal();
        with.implications = Some(GraphImplicationsWire {
            test: "parcorr".into(),
            unavailable: None,
            items: vec![
                ImpliedIndependenceWire {
                    x: "t".into(),
                    y: "z".into(),
                    given: vec!["y".into()],
                    statistic: Some(0.25),
                    p_value: Some(0.5),
                },
                ImpliedIndependenceWire {
                    x: "t".into(),
                    y: "y".into(),
                    given: Vec::new(),
                    statistic: None,
                    p_value: None,
                },
            ],
        });
        let with = with.sealed().unwrap();
        assert_eq!(
            with.required_features,
            [STALENESS_BASELINE_FEATURE, STALENESS_IMPLICATIONS_FEATURE]
        );
        assert_ne!(with.seal, plain.seal);
        let bytes = with.export().unwrap();
        assert_eq!(StalenessBaselineWire::consume(&bytes).unwrap(), with);
        let ctx = antecedent_core::ExecutionContext::for_tests(17);
        assert_eq!(StalenessBaselineWire::consume_admitted(&bytes, &ctx).unwrap().wire(), &with);
        // The implications enter the seal, and the feature cannot be dropped.
        let mut edited = with.clone();
        edited.implications.as_mut().unwrap().items[0].given.clear();
        assert!(edited.verify().is_err());
        let mut unmarked = with.clone();
        unmarked.required_features.truncate(1);
        assert!(unmarked.verify().is_err());
    }

    #[test]
    fn resealed_staleness_profiles_require_safe_matrix_and_sample_shapes() {
        let joint = JointProfileWire {
            columns: vec!["x".into(), "z".into()],
            n: 3,
            mean: vec![1.0, 2.0],
            m2: vec![1.0, 0.0, 0.0, 1.0],
            subsample: vec![1.0, 2.0],
            subsample_rows: 1,
        };
        let outcome = OutcomeModelWire {
            design: vec!["x".into()],
            outcome: "y".into(),
            n: 3,
            xtx: vec![1.0, 0.0, 0.0, 1.0],
            xty: vec![1.0, 2.0],
            yty: 3.0,
        };
        let mut valid = minimal();
        valid.joint = Some(joint);
        valid.outcome_model = Some(outcome);
        let valid = valid.sealed().unwrap();
        let bytes = valid.export().unwrap();
        assert_eq!(StalenessBaselineWire::consume(&bytes).unwrap(), valid);
        let mut malformed = Vec::new();
        let mut v = valid.clone();
        v.joint.as_mut().unwrap().m2.pop();
        malformed.push(v);
        let mut v = valid.clone();
        v.joint.as_mut().unwrap().mean.pop();
        malformed.push(v);
        let mut v = valid.clone();
        v.joint.as_mut().unwrap().subsample_rows = u64::MAX;
        malformed.push(v);
        let mut v = valid.clone();
        v.outcome_model.as_mut().unwrap().xtx.pop();
        malformed.push(v);
        let mut v = valid.clone();
        v.outcome_model.as_mut().unwrap().xty.pop();
        malformed.push(v);
        for v in malformed {
            let v = v.sealed().unwrap();
            assert!(matches!(v.verify(), Err(IoError::Convert(_))));
            let mut bytes = STALENESS_BASELINE_MAGIC.to_vec();
            ciborium::into_writer(&v, &mut bytes).unwrap();
            let bytes = wrapped(&bytes);
            assert!(StalenessBaselineWire::consume(&bytes).is_err());
            assert!(
                StalenessBaselineWire::consume_admitted(
                    &bytes,
                    &antecedent_core::ExecutionContext::for_tests(1)
                )
                .is_err()
            );
        }
    }

    #[test]
    fn narrow_patterns_keep_version_one_and_wide_patterns_need_version_two() {
        let mut narrow = minimal();
        narrow.missing = Some(MissingPatternWire {
            columns: vec!["z".into()],
            patterns: vec![(0, 2), (1, 1)],
            wide_patterns: Vec::new(),
        });
        let narrow = narrow.sealed().unwrap();
        assert_eq!(narrow.version, STALENESS_BASELINE_VERSION);
        assert_eq!(StalenessBaselineWire::consume(&narrow.export().unwrap()).unwrap(), narrow);
        let ctx = antecedent_core::ExecutionContext::for_tests(17);
        assert_eq!(
            StalenessBaselineWire::consume_admitted(&narrow.export().unwrap(), &ctx)
                .unwrap()
                .wire(),
            &narrow,
        );

        let mut wide = minimal();
        wide.missing = Some(MissingPatternWire {
            columns: (0..70).map(|k| format!("c{k}")).collect(),
            patterns: Vec::new(),
            wide_patterns: vec![(Vec::new(), 2), (vec![0, 1 << 5], 1)],
        });
        let wide = wide.sealed().unwrap();
        assert_eq!(wide.version, STALENESS_BASELINE_WIDE_VERSION);
        let back = StalenessBaselineWire::consume(&wide.export().unwrap()).unwrap();
        assert_eq!(back, wide);
        assert_eq!(
            StalenessBaselineWire::consume_admitted(&wide.export().unwrap(), &ctx).unwrap().wire(),
            &wide,
        );
        let patterns = back.missing.as_ref().unwrap().word_patterns();
        assert_eq!(patterns, vec![(Vec::new(), 2), (vec![0, 1 << 5], 1)]);
        // A wide baseline stamped with the narrow version does not verify.
        let mut wrong = wide.clone();
        wrong.version = STALENESS_BASELINE_VERSION;
        assert!(wrong.verify().is_err());
    }

    #[test]
    fn a_sealed_baseline_round_trips_and_a_tampered_one_is_refused() {
        let sealed = minimal().sealed().expect("seal");
        let bytes = sealed.export().expect("export");
        assert_eq!(StalenessBaselineWire::consume(&bytes).expect("consume"), sealed);

        let mut tampered = sealed.clone();
        tampered.rows = 4;
        assert!(tampered.export().is_err(), "an edited field breaks the seal");
        let mut raw = STALENESS_BASELINE_MAGIC.to_vec();
        ciborium::into_writer(&tampered, &mut raw).expect("encode");
        assert!(StalenessBaselineWire::consume(&wrapped(&raw)).is_err());
        assert!(StalenessBaselineWire::consume(&raw).is_err(), "bare bytes are not a container");
        assert!(StalenessBaselineWire::consume(b"not a baseline").is_err());
        assert!(StalenessBaselineWire::consume(&bytes[..bytes.len() - 3]).is_err());
        let body = inner(&bytes);
        let mut trailing = body.clone();
        trailing.push(0);
        assert!(StalenessBaselineWire::consume(&wrapped(&trailing)).is_err());
        trailing.extend_from_slice(&body);
        assert!(StalenessBaselineWire::consume(&wrapped(&trailing)).is_err());
    }

    #[test]
    fn borrowed_seal_hash_is_identical_to_the_historical_cloned_wire() {
        let wire = minimal().sealed().unwrap();
        let mut old = wire.clone();
        old.seal.clear();
        let bytes = crate::identity::payload_digest_of(STALENESS_BASELINE_KIND, &old).unwrap();
        assert_eq!(
            wire.expected_seal().unwrap(),
            antecedent_core::SemanticDigest::from_bytes(bytes).to_hex()
        );
    }

    #[test]
    fn admitted_decode_preserves_long_strings_and_missing_optional_fields() {
        let mut wire = minimal();
        wire.columns[0].name = "long-label-".repeat(1000);
        let wire = wire.sealed().unwrap();
        let bytes = wire.export().unwrap();
        let ctx = antecedent_core::ExecutionContext::for_tests(17);
        let owner = StalenessBaselineWire::consume_admitted(&bytes, &ctx).unwrap();
        assert_eq!(owner.wire(), &wire);
        assert_eq!(owner.wire().columns[0].name.capacity(), wire.columns[0].name.len());
        let inner_bytes = inner(&bytes);
        let body = inner_bytes.strip_prefix(STALENESS_BASELINE_MAGIC).unwrap();
        let mut value: ciborium::Value = ciborium::from_reader(body).unwrap();
        let ciborium::Value::Map(fields) = &mut value else {
            panic!("baseline map");
        };
        fields.retain(|(key, _)| key.as_text() != Some("joint"));
        let mut omitted = STALENESS_BASELINE_MAGIC.to_vec();
        ciborium::into_writer(&value, &mut omitted).unwrap();
        let omitted = wrapped(&omitted);
        assert_eq!(StalenessBaselineWire::consume(&omitted).unwrap(), wire);
        assert_eq!(StalenessBaselineWire::consume_admitted(&omitted, &ctx).unwrap().wire(), &wire);
    }

    #[test]
    fn exact_decoded_budget_and_arc_owner_follow_real_buffer_lifetime() {
        use antecedent_core::ExecutionContext;
        use antecedent_core::execution::AdmissionPool;
        use std::mem::size_of;
        use std::sync::Arc;

        let wire = minimal().sealed().unwrap();
        let encoded = wire.export().unwrap();
        // Independent fixture accounting: one feature String slot, one adjustment
        // String slot, one inline column, one edge, two bin counts, and text bytes.
        let payload = 2 * size_of::<String>()
            + size_of::<StalenessColumnWire>()
            + size_of::<f64>()
            + 2 * size_of::<u64>()
            + STALENESS_BASELINE_FEATURE.len()
            + STALENESS_BASELINE_KIND.len()
            + "plan".len()
            + "snap".len()
            + "policy".len()
            + "t".len()
            + "y".len()
            + "z".len()
            + "z".len()
            + "continuous".len()
            + "float64".len()
            + "adjustment".len()
            + 64;
        let exact = u64::try_from(payload + 64).unwrap();
        // The pool's capacity is the memory limit, which also bounds the encoded input, so the
        // pool holds the input's own bytes as ballast and `exact` remains for decoded storage.
        let input = u64::try_from(encoded.len()).unwrap();
        let pool = AdmissionPool::fixed(1, exact + input);
        let ctx = ExecutionContext::for_tests(17).with_admission(pool.clone());
        let _input = ctx.acquire_admission(0, input).unwrap();
        let owner = Arc::new(StalenessBaselineWire::consume_admitted(&encoded, &ctx).unwrap());
        assert_eq!(owner.wire(), &wire);
        assert_eq!(owner.wire().columns.capacity(), 1);
        assert_eq!(owner.wire().columns[0].numeric.as_ref().unwrap().edges.capacity(), 1);
        assert_eq!(pool.available().bytes(), 64, "only verification scratch was released");
        let shared = Arc::clone(&owner);
        drop(owner);
        ctx.cancellation.cancel();
        assert_eq!(pool.available().bytes(), 64, "cancellation cannot release live buffers");
        assert_eq!(shared.wire().rows, 3);
        drop(shared);
        assert_eq!(pool.available().bytes(), exact);

        let small = AdmissionPool::fixed(1, exact - 1 + input);
        let ctx = ExecutionContext::for_tests(17).with_admission(small.clone());
        let _input = ctx.acquire_admission(0, input).unwrap();
        assert!(matches!(
            StalenessBaselineWire::consume_admitted(&encoded, &ctx),
            Err(IoError::StreamBudgetRefused { .. })
        ));
        assert_eq!(
            small.available().bytes(),
            exact - 1,
            "failed verification admission drops decoded storage"
        );
    }

    #[test]
    fn malformed_collection_lengths_and_cancellation_leave_no_admission_behind() {
        use antecedent_core::ExecutionContext;
        use antecedent_core::execution::{AdmissionPool, CancellationToken};
        let mut encoded = STALENESS_BASELINE_MAGIC.to_vec();
        // {"columns": [<u64::MAX elements>]} with no element payload. A generic
        // Vec size hint must never become an allocation before schema validation.
        encoded.extend_from_slice(b"\xa1\x67columns\x9b\xff\xff\xff\xff\xff\xff\xff\xff");
        let encoded = wrapped(&encoded);
        let capacity = u64::try_from(encoded.len()).unwrap();
        let pool = AdmissionPool::fixed(1, capacity);
        let ctx = ExecutionContext::for_tests(17).with_admission(pool.clone());
        assert!(matches!(
            StalenessBaselineWire::consume_admitted(&encoded, &ctx),
            Err(IoError::Convert(_))
        ));
        assert_eq!(pool.available().bytes(), capacity);

        let bytes = minimal().sealed().unwrap().export().unwrap();
        for checks in [0, 8, 64] {
            let pool = AdmissionPool::fixed(1, 1_000_000);
            let mut ctx = ExecutionContext::for_tests(17).with_admission(pool.clone());
            ctx.cancellation = CancellationToken::cancel_after_checks(checks);
            assert!(matches!(
                StalenessBaselineWire::consume_admitted(&bytes, &ctx),
                Err(IoError::StreamCancelled)
            ));
            assert_eq!(pool.available().bytes(), 1_000_000);
        }
    }
}

#[cfg(test)]
mod retained_tests {
    use super::*;
    use crate::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};

    #[test]
    fn staleness_artifact_expecting_binds_the_retained_bytes() {
        let (fixture, retained) = crate::compiled_study::retained_fixture();
        let bytes: &[u8] = &fixture;

        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        // StalenessBaselineWire::consume_expecting
        assert_eq!(
            format!("{:?}", StalenessBaselineWire::consume_expecting(bytes, &retained).err()),
            format!("{:?}", StalenessBaselineWire::consume(bytes).err()),
        );
        let refused =
            format!("{:?}", StalenessBaselineWire::consume_expecting(bytes, &other).err());
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }

    #[test]
    fn staleness_artifact_expecting_binds_the_retained_bytes_with_a_context_refuses_other_bytes() {
        let (fixture, _retained) = crate::compiled_study::retained_fixture();
        let bytes: &[u8] = &fixture;

        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        let ctx = antecedent_core::ExecutionContext::production_default(0);
        let refused = StalenessBaselineWire::consume_expecting_in(bytes, &other, &ctx)
            .err()
            .map(|error| format!("{error:?}"));
        let refused = refused.expect("other bytes are refused");
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }
}

#[cfg(test)]
mod memory_limit_tests {
    use super::*;

    #[test]
    fn a_small_memory_limit_refuses_an_oversized_baseline() {
        let ctx =
            antecedent_core::ExecutionContext::production_default(0).with_memory_limit(Some(1024));
        assert!(StalenessBaselineWire::consume_in(&[0_u8; 4096], &ctx).is_err());
        assert!(StalenessBaselineWire::consume_admitted(&[0_u8; 4096], &ctx).is_err());
    }
}
