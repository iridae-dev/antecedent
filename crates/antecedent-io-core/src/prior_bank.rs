//! External prior bank: catalog metadata and compatibility filtering.
//!
//! Metadata wraps existing posterior artifacts — it is not a new draw format.
//! Compatibility never panics on mismatch.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;

use antecedent_core::IdentificationStatus;
use serde::{Deserialize, Serialize};

use crate::container::{EncodedArtifact, SectionBytes, section_descriptor};
use crate::convert::{from_cbor, to_cbor};
use crate::error::IoError;
use crate::posterior::{
    CausalPosteriorWire, PosteriorQuantityWire, decode_posterior_meta_from_bytes,
    decode_posterior_meta_from_path,
};

/// Section id for prior-source metadata attached to a posterior artifact.
pub const PRIOR_SOURCE_META_SECTION: &str = "prior_source.meta";

/// Estimand fingerprint for catalog matching (query kind + treatment/outcome names,
/// plus the temporal coordinates of a temporal estimand).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(deny_unknown_fields)]
pub struct EstimandFingerprint {
    /// Query kind tag (e.g. `"ate"`, `"average_effect"`).
    pub query_kind: String,
    /// Treatment variable name.
    pub treatment: String,
    /// Outcome variable name.
    pub outcome: String,
    /// Lag / window / horizon coordinates of a temporal estimand (`None` = static).
    ///
    /// Metadata without this field decodes as `None`; a
    /// temporal target then rejects it ([`CompatibilityRejectReason::TemporalCoordinatesMissing`])
    /// unless the source declares an explicit [`PriorMapping::NamedParameters`] bridge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temporal: Option<Box<TemporalCoordinates>>,
}

impl EstimandFingerprint {
    /// Construct from owned string-likes.
    #[must_use]
    pub fn new(
        query_kind: impl Into<String>,
        treatment: impl Into<String>,
        outcome: impl Into<String>,
    ) -> Self {
        Self {
            query_kind: query_kind.into(),
            treatment: treatment.into(),
            outcome: outcome.into(),
            temporal: None,
        }
    }

    /// Attach temporal coordinates (Pulse / Sustained / temporal response estimands).
    #[must_use]
    pub fn with_temporal(mut self, temporal: TemporalCoordinates) -> Self {
        self.temporal = Some(Box::new(temporal));
        self
    }
}

/// Temporal coordinates a banked temporal coefficient posterior is bound to.
///
/// Two temporal estimands transfer by identical coefficient subspace (or by effect
/// functional) only when these match; a lag-1 Pulse posterior never binds onto a
/// lag-2 target without an explicit named mapping.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(deny_unknown_fields)]
pub struct TemporalCoordinates {
    /// Treatment lags relative to the outcome, ascending (`[1]` for a lag-1 Pulse or
    /// single-step Sustained window, `[1, 2]` for a two-step Sustained window).
    pub treatment_lags: Vec<u32>,
    /// Horizon steps of the outcome.
    pub horizon: u32,
    /// Optional lag-aware design coefficient names (e.g. `coef_pressure@lag1`),
    /// compared only when both sides declare them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coefficient_names: Vec<String>,
}

impl TemporalCoordinates {
    /// Coordinates from treatment lags (sorted and deduplicated) and a horizon.
    #[must_use]
    pub fn new(treatment_lags: impl IntoIterator<Item = u32>, horizon: u32) -> Self {
        let mut treatment_lags: Vec<u32> = treatment_lags.into_iter().collect();
        treatment_lags.sort_unstable();
        treatment_lags.dedup();
        Self { treatment_lags, horizon, coefficient_names: Vec::new() }
    }

    /// Attach lag-aware coefficient names.
    #[must_use]
    pub fn with_coefficient_names(
        mut self,
        names: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.coefficient_names = names.into_iter().map(Into::into).collect();
        self
    }

    fn matches(&self, other: &Self) -> bool {
        self.treatment_lags == other.treatment_lags
            && self.horizon == other.horizon
            && (self.coefficient_names.is_empty()
                || other.coefficient_names.is_empty()
                || self.coefficient_names == other.coefficient_names)
    }
}

/// Role of a design variable in a prior-source summary.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
#[serde(deny_unknown_fields)]
pub enum DesignVariableRole {
    /// Treatment.
    Treatment,
    /// Outcome.
    Outcome,
    /// Covariate / adjustment.
    Covariate,
    /// Other / uncategorized.
    Other,
}

/// One variable in a design schema summary.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(deny_unknown_fields)]
pub struct DesignVariableSummary {
    /// Variable name.
    pub name: String,
    /// Role in the source design.
    pub role: DesignVariableRole,
}

impl DesignVariableSummary {
    /// Construct a summary row.
    #[must_use]
    pub fn new(name: impl Into<String>, role: DesignVariableRole) -> Self {
        Self { name: name.into(), role }
    }
}

/// Declared bridge from a banked source into a target design (hydrate is P4B).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case", tag = "kind")]
#[serde(deny_unknown_fields)]
pub enum PriorMapping {
    /// Identical coefficient subspace (sequential Bayes).
    IdenticalCoefficientSubspace,
    /// Effect-functional transfer via a named source quantity.
    EffectFunctional {
        /// Source effect / quantity name (e.g. `"ate"`).
        source_quantity: String,
    },
    /// Explicit source→target quantity name pairs.
    NamedParameters {
        /// `(source_name, target_name)` pairs.
        pairs: Vec<(String, String)>,
    },
}

/// Metadata for one prior-bank source (CBOR section or sidecar).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PriorSourceMeta {
    /// Artifact id (matches container manifest when attached).
    pub artifact_id: String,
    /// Estimand at fit time.
    pub estimand: EstimandFingerprint,
    /// Caller-chosen tags (product / context / population are conventions).
    #[serde(default)]
    pub tags: BTreeMap<String, String>,
    /// Design schema summary (variable names + roles).
    #[serde(default)]
    pub design: Vec<DesignVariableSummary>,
    /// Identification status string at fit time (same tags as posterior wire).
    pub identification: String,
    /// Optional contrast-coding summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contrast: Option<String>,
    /// Optional free-form provenance map.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub provenance: BTreeMap<String, String>,
    /// Optional declared mapping for heterogeneous designs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declared_mapping: Option<PriorMapping>,
}

impl PriorSourceMeta {
    /// Builder with required fields; tags / design / optional fields default empty.
    #[must_use]
    pub fn new(
        artifact_id: impl Into<String>,
        estimand: EstimandFingerprint,
        identification: impl Into<String>,
    ) -> Self {
        Self {
            artifact_id: artifact_id.into(),
            estimand,
            tags: BTreeMap::new(),
            design: Vec::new(),
            identification: identification.into(),
            contrast: None,
            provenance: BTreeMap::new(),
            declared_mapping: None,
        }
    }

    /// Attach caller tags.
    #[must_use]
    pub fn with_tags(mut self, tags: BTreeMap<String, String>) -> Self {
        self.tags = tags;
        self
    }

    /// Attach design summary.
    #[must_use]
    pub fn with_design(mut self, design: Vec<DesignVariableSummary>) -> Self {
        self.design = design;
        self
    }

    /// Attach declared mapping.
    #[must_use]
    pub fn with_mapping(mut self, mapping: PriorMapping) -> Self {
        self.declared_mapping = Some(mapping);
        self
    }
}

/// Where the posterior draws live for a catalog entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PriorArtifactBody {
    /// In-memory container bytes.
    Bytes(Arc<[u8]>),
    /// Path to a packed artifact on disk.
    Path(PathBuf),
}

/// One catalog entry: meta + posterior bytes or path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PriorSourceRef {
    /// Source metadata.
    pub meta: PriorSourceMeta,
    /// Posterior artifact body (optional when only meta is known).
    pub artifact: Option<PriorArtifactBody>,
}

impl PriorSourceRef {
    /// Meta-only entry (compatibility uses meta + optional quantity probe).
    #[must_use]
    pub fn from_meta(meta: PriorSourceMeta) -> Self {
        Self { meta, artifact: None }
    }

    /// Entry with in-memory artifact bytes.
    #[must_use]
    pub fn with_bytes(meta: PriorSourceMeta, bytes: impl Into<Arc<[u8]>>) -> Self {
        Self { meta, artifact: Some(PriorArtifactBody::Bytes(bytes.into())) }
    }

    /// Entry with a filesystem path.
    #[must_use]
    pub fn with_path(meta: PriorSourceMeta, path: impl Into<PathBuf>) -> Self {
        Self { meta, artifact: Some(PriorArtifactBody::Path(path.into())) }
    }
}

/// Target design for catalog filtering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetDesign {
    /// Target estimand.
    pub estimand: EstimandFingerprint,
    /// Variable names required to be present on the source design (or mappable).
    pub variables: BTreeSet<String>,
    /// Optional tag filters: source must match all listed key→value pairs.
    pub tags: BTreeMap<String, String>,
    /// When true, unidentified source fits may be accepted (`AllowUnidentifiedAsPrior`).
    pub allow_unidentified: bool,
}

impl TargetDesign {
    /// Construct a target with estimand + required variables.
    #[must_use]
    pub fn new(
        estimand: EstimandFingerprint,
        variables: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        Self {
            estimand,
            variables: variables.into_iter().map(Into::into).collect(),
            tags: BTreeMap::new(),
            allow_unidentified: false,
        }
    }

    /// Require tag equality filters.
    #[must_use]
    pub fn with_tags(mut self, tags: BTreeMap<String, String>) -> Self {
        self.tags = tags;
        self
    }

    /// Allow unidentified source fits as priors.
    #[must_use]
    pub fn allow_unidentified(mut self) -> Self {
        self.allow_unidentified = true;
        self
    }
}

/// Structured rejection reason (stable for conformance JSON).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case", tag = "code")]
#[serde(deny_unknown_fields)]
pub enum CompatibilityRejectReason {
    /// The posterior did not establish complete, converged retained mass.
    IncompletePosterior,
    /// Source fit was unidentified and caller did not opt in.
    UnidentifiedSource {
        /// Identification tag from meta.
        identification: String,
    },
    /// Estimand fingerprint mismatch with no declared mapping.
    EstimandMismatch {
        /// Source estimand.
        source: EstimandFingerprint,
        /// Target estimand.
        target: EstimandFingerprint,
    },
    /// Declared mapping references unknown source quantity names.
    MappingNamesUnknown {
        /// Missing source quantity names.
        missing: Vec<String>,
    },
    /// Required treatment/outcome absent from source design.
    MissingCoreVariables {
        /// Missing names.
        missing: Vec<String>,
    },
    /// Tag filter not satisfied.
    TagMismatch {
        /// Tag key that failed.
        key: String,
        /// Expected value.
        expected: String,
        /// Observed value (empty if absent).
        observed: String,
    },
    /// Posterior artifact unreadable when quantity probe was required.
    ArtifactUnreadable {
        /// Error message.
        message: String,
    },
    /// Temporal target, but the source carries no temporal coordinates
    /// and declares no explicit named mapping: its lag cannot be verified.
    TemporalCoordinatesMissing {
        /// Target temporal coordinates.
        target: Box<TemporalCoordinates>,
    },
    /// Source and target temporal coordinates (lag / window / horizon / coefficient
    /// names) differ and no explicit named mapping bridges them.
    TemporalCoordinatesMismatch {
        /// Source temporal coordinates (`None` when the source is static).
        source: Option<Box<TemporalCoordinates>>,
        /// Target temporal coordinates (`None` when the target is static).
        target: Option<Box<TemporalCoordinates>>,
    },
}

/// Result of checking one source against a target design.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case", tag = "status")]
#[serde(deny_unknown_fields)]
pub enum CompatibilityReport {
    /// Fully compatible for bank use under the declared rules.
    Compatible {
        /// Source artifact id.
        artifact_id: String,
    },
    /// Partially compatible: some gaps, but a bridge may exist.
    Partial {
        /// Source artifact id.
        artifact_id: String,
        /// Missing durable names / variables.
        missing: Vec<String>,
        /// Quantities that remain mappable (e.g. named effects).
        mappable: Vec<String>,
    },
    /// Rejected with a structured reason.
    Rejected {
        /// Source artifact id.
        artifact_id: String,
        /// Why.
        reason: CompatibilityRejectReason,
    },
}

impl CompatibilityReport {
    /// Artifact id for this report.
    #[must_use]
    pub fn artifact_id(&self) -> &str {
        match self {
            Self::Compatible { artifact_id }
            | Self::Partial { artifact_id, .. }
            | Self::Rejected { artifact_id, .. } => artifact_id,
        }
    }

    /// Whether this report is not a hard reject.
    #[must_use]
    pub const fn is_usable(&self) -> bool {
        matches!(self, Self::Compatible { .. } | Self::Partial { .. })
    }
}

/// Catalog of prior sources.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PriorCatalog {
    /// Sources in insertion order.
    pub sources: Vec<PriorSourceRef>,
}

impl PriorCatalog {
    /// Empty catalog.
    #[must_use]
    pub fn new() -> Self {
        Self { sources: Vec::new() }
    }

    /// Build from sources.
    #[must_use]
    pub fn from_sources(sources: Vec<PriorSourceRef>) -> Self {
        Self { sources }
    }

    /// Push a source.
    pub fn push(&mut self, source: PriorSourceRef) {
        self.sources.push(source);
    }

    /// Filter sources for compatibility with `target`.
    ///
    /// Returns one report per source in catalog order. Never panics on mismatch.
    #[must_use]
    pub fn filter_compatible(&self, target: &TargetDesign) -> Vec<CompatibilityReport> {
        self.sources.iter().map(|s| assess_compatibility(s, target)).collect()
    }

    /// First source `filter_compatible` marks [`CompatibilityReport::Compatible`].
    ///
    /// Incompatible catalogs fail closed: Partial and Rejected do not count.
    ///
    /// # Errors
    ///
    /// [`IoError::Convert`] when no Compatible source exists.
    pub fn require_compatible(&self, target: &TargetDesign) -> Result<&PriorSourceRef, IoError> {
        self.require_transfer_source(target, false)
    }

    /// First source `filter_compatible` marks usable (Compatible or Partial).
    ///
    /// Mapped / effect-level transfer may ride a Partial source when an effect
    /// remains mappable. Fully rejected catalogs still fail closed.
    ///
    /// # Errors
    ///
    /// [`IoError::Convert`] when every source is Rejected (or the catalog is empty).
    pub fn require_usable(&self, target: &TargetDesign) -> Result<&PriorSourceRef, IoError> {
        self.require_transfer_source(target, true)
    }

    fn require_transfer_source(
        &self,
        target: &TargetDesign,
        allow_partial: bool,
    ) -> Result<&PriorSourceRef, IoError> {
        let reports = self.filter_compatible(target);
        let chosen = reports.iter().position(|report| {
            matches!(report, CompatibilityReport::Compatible { .. })
                || (allow_partial && matches!(report, CompatibilityReport::Partial { .. }))
        });
        let Some(index) = chosen else {
            return Err(IoError::Convert(format!(
                "prior catalog is incompatible with the target cell; \
                 PriorCatalog.filter_compatible refused every source ({})",
                format_compatibility_reports(&reports)
            )));
        };
        self.sources
            .get(index)
            .ok_or_else(|| IoError::Convert("compatible report missing catalog source".into()))
    }

    /// Rank previously obtained reports by caller similarity scores.
    ///
    /// Stable sort: higher score first; unknown ids keep relative order at the end
    /// (score treated as −∞). Rejected reports are dropped.
    #[must_use]
    pub fn rank(
        &self,
        reports: &[CompatibilityReport],
        scores: &[(String, f64)],
    ) -> Vec<CompatibilityReport> {
        let score_map: BTreeMap<&str, f64> =
            scores.iter().map(|(id, s)| (id.as_str(), *s)).collect();
        let mut usable: Vec<(CompatibilityReport, f64, usize)> = reports
            .iter()
            .cloned()
            .enumerate()
            .filter(|(_, r)| r.is_usable())
            .map(|(i, r)| {
                let s = score_map.get(r.artifact_id()).copied().unwrap_or(f64::NEG_INFINITY);
                (r, s, i)
            })
            .collect();
        usable.sort_by(|a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.2.cmp(&b.2))
        });
        usable.into_iter().map(|(r, _, _)| r).collect()
    }
}

/// Encode [`PriorSourceMeta`] as CBOR bytes.
///
/// # Errors
///
/// CBOR encode failure.
pub fn encode_prior_source_meta(meta: &PriorSourceMeta) -> Result<Vec<u8>, IoError> {
    to_cbor(meta)
}

/// Decode [`PriorSourceMeta`] from CBOR bytes.
///
/// # Errors
///
/// CBOR decode failure.
pub fn decode_prior_source_meta(bytes: &[u8]) -> Result<PriorSourceMeta, IoError> {
    from_cbor(bytes)
}

/// As [`decode_prior_source_meta`], admitting only the artifact the consumer retained.
///
/// The bytes bind to `retained`
/// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
///
/// # Errors
///
/// As [`decode_prior_source_meta`], and `external_binding_mismatch` when the bytes are not the
/// retained artifact.
pub fn decode_prior_source_meta_expecting(
    bytes: &[u8],
    retained: &crate::retained_artifact::RetainedArtifactIdentity,
) -> Result<PriorSourceMeta, IoError> {
    crate::retained_artifact::load_expecting(bytes, retained, decode_prior_source_meta)
}

/// Attach (or replace) a `prior_source.meta` section on an encoded posterior artifact.
///
/// # Errors
///
/// CBOR encode failure, or artifact is not a `CausalPosterior`.
pub fn attach_prior_source_meta(
    mut artifact: EncodedArtifact,
    meta: &PriorSourceMeta,
) -> Result<EncodedArtifact, IoError> {
    if artifact.manifest.artifact_kind != crate::wire::ArtifactKind::CausalPosterior {
        return Err(IoError::Convert(format!(
            "expected CausalPosterior, got {:?}",
            artifact.manifest.artifact_kind
        )));
    }
    let bytes = encode_prior_source_meta(meta)?;
    let desc = section_descriptor(PRIOR_SOURCE_META_SECTION, "application/cbor", &bytes);
    if let Some(pos) = artifact.sections.iter().position(|s| s.id == PRIOR_SOURCE_META_SECTION) {
        artifact.sections[pos] = SectionBytes::new(PRIOR_SOURCE_META_SECTION, bytes);
        if let Some(mpos) =
            artifact.manifest.sections.iter().position(|s| s.id == PRIOR_SOURCE_META_SECTION)
        {
            artifact.manifest.sections[mpos] = desc;
        } else {
            artifact.manifest.sections.push(desc);
        }
    } else {
        artifact.sections.push(SectionBytes::new(PRIOR_SOURCE_META_SECTION, bytes));
        artifact.manifest.sections.push(desc);
    }
    if !meta.artifact_id.is_empty() {
        artifact.manifest.artifact_id.clone_from(&meta.artifact_id);
    }
    Ok(artifact)
}

/// Extract `prior_source.meta` if present.
///
/// # Errors
///
/// CBOR decode failure when the section exists but is malformed.
pub fn extract_prior_source_meta(
    artifact: &EncodedArtifact,
) -> Result<Option<PriorSourceMeta>, IoError> {
    let Some(sec) = artifact.sections.iter().find(|s| s.id == PRIOR_SOURCE_META_SECTION) else {
        return Ok(None);
    };
    Ok(Some(decode_prior_source_meta(&sec.data)?))
}

/// Check the declared status for transfer, independently of mass completeness.
#[must_use]
pub fn identification_ok_for_prior(identification: &str, allow_unidentified: bool) -> bool {
    if allow_unidentified {
        return true;
    }
    matches!(
        crate::analysis_wire::identification_status_from_any(identification),
        Some(
            IdentificationStatus::NonparametricallyIdentified
                | IdentificationStatus::IdentifiedUnderParametricRestrictions
        )
    )
}

fn estimands_match(a: &EstimandFingerprint, b: &EstimandFingerprint) -> bool {
    a.query_kind == b.query_kind && a.treatment == b.treatment && a.outcome == b.outcome
}

/// Temporal coordinates must agree unless the source declares an explicit named
/// mapping. Index-only (identical subspace) and effect-functional transfer both bind
/// by position / treatment coefficient, so a lag mismatch fails closed.
fn check_temporal_coordinates(
    source: &PriorSourceMeta,
    target: &TargetDesign,
    artifact_id: &str,
) -> Option<CompatibilityReport> {
    if matches!(source.declared_mapping, Some(PriorMapping::NamedParameters { .. })) {
        return None;
    }
    let reason = match (&source.estimand.temporal, &target.estimand.temporal) {
        (_, None) if source.estimand.temporal.is_none() => return None,
        (None, Some(target)) => {
            CompatibilityRejectReason::TemporalCoordinatesMissing { target: target.clone() }
        }
        (Some(s), Some(t)) if s.matches(t) => return None,
        (source, target) => CompatibilityRejectReason::TemporalCoordinatesMismatch {
            source: source.clone(),
            target: target.clone(),
        },
    };
    Some(CompatibilityReport::Rejected { artifact_id: artifact_id.into(), reason })
}

fn design_names(meta: &PriorSourceMeta) -> BTreeSet<&str> {
    meta.design.iter().map(|d| d.name.as_str()).collect()
}

fn load_posterior_wire(source: &PriorSourceRef) -> Result<Option<CausalPosteriorWire>, IoError> {
    let Some(body) = &source.artifact else {
        return Ok(None);
    };
    match body {
        PriorArtifactBody::Bytes(bytes) => Ok(Some(decode_posterior_meta_from_bytes(bytes)?)),
        PriorArtifactBody::Path(path) => Ok(Some(decode_posterior_meta_from_path(path)?)),
    }
}

fn quantity_names(wire: &CausalPosteriorWire) -> (Vec<String>, bool, Vec<String>) {
    let mut effects = Vec::new();
    let mut named_coefs = Vec::new();
    let mut has_unnamed_coef = false;
    for q in &wire.quantities {
        match q {
            PosteriorQuantityWire::Coefficient { name, .. } => match name {
                Some(n) if !n.is_empty() => named_coefs.push(n.clone()),
                _ => has_unnamed_coef = true,
            },
            PosteriorQuantityWire::Effect { name } | PosteriorQuantityWire::Scalar { name } => {
                effects.push(name.clone());
            }
            PosteriorQuantityWire::ResidualVariance => {}
        }
    }
    let mut all = named_coefs;
    all.extend(effects.iter().cloned());
    (all, has_unnamed_coef, effects)
}

fn mapping_source_names(mapping: &PriorMapping) -> Vec<String> {
    match mapping {
        PriorMapping::IdenticalCoefficientSubspace => Vec::new(),
        PriorMapping::EffectFunctional { source_quantity } => {
            vec![source_quantity.clone()]
        }
        PriorMapping::NamedParameters { pairs } => pairs.iter().map(|(s, _)| s.clone()).collect(),
    }
}

fn check_tag_filters(
    source: &PriorSourceMeta,
    target: &TargetDesign,
    artifact_id: &str,
) -> Option<CompatibilityReport> {
    for (k, expected) in &target.tags {
        match source.tags.get(k) {
            Some(obs) if obs == expected => {}
            Some(obs) => {
                return Some(CompatibilityReport::Rejected {
                    artifact_id: artifact_id.into(),
                    reason: CompatibilityRejectReason::TagMismatch {
                        key: k.clone(),
                        expected: expected.clone(),
                        observed: obs.clone(),
                    },
                });
            }
            None => {
                return Some(CompatibilityReport::Rejected {
                    artifact_id: artifact_id.into(),
                    reason: CompatibilityRejectReason::TagMismatch {
                        key: k.clone(),
                        expected: expected.clone(),
                        observed: String::new(),
                    },
                });
            }
        }
    }
    None
}

fn missing_variables(
    source: &PriorSourceMeta,
    target: &TargetDesign,
) -> (Vec<String>, Vec<String>) {
    let source_vars = design_names(source);
    let core = [target.estimand.treatment.as_str(), target.estimand.outcome.as_str()];
    let missing_core: Vec<String> =
        core.iter().filter(|n| !source_vars.contains(**n)).map(|s| (*s).to_string()).collect();
    let mut missing: Vec<String> =
        target.variables.iter().filter(|v| !source_vars.contains(v.as_str())).cloned().collect();
    missing.extend(missing_core.iter().cloned());
    missing.sort();
    missing.dedup();
    (missing_core, missing)
}

/// `None` = mapping ok; `Some(report)` = early Partial or Rejected.
fn validate_declared_mapping(
    mapping: &PriorMapping,
    wire: Option<&CausalPosteriorWire>,
    qty_set: &BTreeSet<&str>,
    effect_names: &[String],
    artifact_id: &str,
) -> Option<CompatibilityReport> {
    let needed = mapping_source_names(mapping);
    if needed.is_empty() {
        return None;
    }
    if wire.is_none() {
        let mut mappable = effect_names.to_vec();
        if mappable.is_empty() {
            mappable.clone_from(&needed);
        }
        return Some(CompatibilityReport::Partial {
            artifact_id: artifact_id.into(),
            missing: needed,
            mappable,
        });
    }
    let unknown: Vec<String> =
        needed.into_iter().filter(|n| !qty_set.contains(n.as_str())).collect();
    if unknown.is_empty() {
        None
    } else {
        Some(CompatibilityReport::Rejected {
            artifact_id: artifact_id.into(),
            reason: CompatibilityRejectReason::MappingNamesUnknown { missing: unknown },
        })
    }
}

fn assess_compatibility(source: &PriorSourceRef, target: &TargetDesign) -> CompatibilityReport {
    let id = source.meta.artifact_id.clone();

    if let Some(reject) = check_tag_filters(&source.meta, target, &id) {
        return reject;
    }

    if !identification_ok_for_prior(source.meta.identification.as_str(), target.allow_unidentified)
    {
        return CompatibilityReport::Rejected {
            artifact_id: id,
            reason: CompatibilityRejectReason::UnidentifiedSource {
                identification: source.meta.identification.clone(),
            },
        };
    }

    if let Some(reject) = check_temporal_coordinates(&source.meta, target, &id) {
        return reject;
    }

    let estimand_ok = estimands_match(&source.meta.estimand, &target.estimand);
    if !estimand_ok && source.meta.declared_mapping.is_none() {
        return CompatibilityReport::Rejected {
            artifact_id: id,
            reason: CompatibilityRejectReason::EstimandMismatch {
                source: source.meta.estimand.clone(),
                target: target.estimand.clone(),
            },
        };
    }

    let (missing_core, mut missing) = missing_variables(&source.meta, target);
    if missing_core.len() == 2 {
        let effect_only =
            matches!(source.meta.declared_mapping, Some(PriorMapping::EffectFunctional { .. }));
        if !effect_only {
            return CompatibilityReport::Rejected {
                artifact_id: id,
                reason: CompatibilityRejectReason::MissingCoreVariables { missing: missing_core },
            };
        }
    }

    // An attached artifact that cannot be read is never treated as a meta-only entry: its
    // quantity names are unknown, so no transfer may rest on it.
    let wire = match load_posterior_wire(source) {
        Ok(w) => w,
        Err(e) => {
            return CompatibilityReport::Rejected {
                artifact_id: id,
                reason: CompatibilityRejectReason::ArtifactUnreadable { message: e.to_string() },
            };
        }
    };

    if let Some(w) = &wire
        && !identification_ok_for_prior(&w.identification, target.allow_unidentified)
    {
        return CompatibilityReport::Rejected {
            artifact_id: id,
            reason: CompatibilityRejectReason::UnidentifiedSource {
                identification: w.identification.clone(),
            },
        };
    }

    if wire.as_ref().is_some_and(|w| !w.has_complete_mass() || !w.converged) {
        return CompatibilityReport::Rejected {
            artifact_id: id,
            reason: CompatibilityRejectReason::IncompletePosterior,
        };
    }

    let (qty_names, has_unnamed_coef, effect_names) = match &wire {
        Some(w) => quantity_names(w),
        None => (Vec::new(), true, Vec::new()),
    };
    let qty_set: BTreeSet<&str> = qty_names.iter().map(String::as_str).collect();

    if let Some(mapping) = &source.meta.declared_mapping
        && let Some(early) =
            validate_declared_mapping(mapping, wire.as_ref(), &qty_set, &effect_names, &id)
    {
        return early;
    }

    let mut mappable = effect_names;
    if has_unnamed_coef && estimand_ok {
        if !missing.iter().any(|m| m == "durable_coef_names") {
            missing.push("durable_coef_names".into());
        }
        if missing.len() == 1 && missing[0] == "durable_coef_names" {
            return CompatibilityReport::Partial {
                artifact_id: id,
                missing: vec!["durable_coef_names".into()],
                mappable,
            };
        }
        return CompatibilityReport::Partial { artifact_id: id, missing, mappable };
    }

    if !missing.is_empty() {
        if mappable.is_empty()
            && let Some(PriorMapping::EffectFunctional { source_quantity }) =
                &source.meta.declared_mapping
        {
            mappable.push(source_quantity.clone());
        }
        return CompatibilityReport::Partial { artifact_id: id, missing, mappable };
    }

    CompatibilityReport::Compatible { artifact_id: id }
}

fn format_compatibility_reports(reports: &[CompatibilityReport]) -> String {
    if reports.is_empty() {
        return "empty catalog".into();
    }
    reports
        .iter()
        .map(|report| match report {
            CompatibilityReport::Compatible { artifact_id } => {
                format!("{artifact_id}:compatible")
            }
            CompatibilityReport::Partial { artifact_id, .. } => format!("{artifact_id}:partial"),
            CompatibilityReport::Rejected { artifact_id, reason } => {
                format!("{artifact_id}:rejected:{reason:?}")
            }
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// Whether a posterior wire has at least one named effect quantity.
#[must_use]
pub fn posterior_has_named_effect(wire: &CausalPosteriorWire) -> bool {
    wire.quantities
        .iter()
        .any(|q| matches!(q, PosteriorQuantityWire::Effect { name } if !name.is_empty()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::posterior::{PosteriorQuantityWire, encode_posterior_artifact};

    fn ate_estimand() -> EstimandFingerprint {
        EstimandFingerprint::new("ate", "t", "y")
    }

    fn design_tyz() -> Vec<DesignVariableSummary> {
        vec![
            DesignVariableSummary::new("t", DesignVariableRole::Treatment),
            DesignVariableSummary::new("y", DesignVariableRole::Outcome),
            DesignVariableSummary::new("z", DesignVariableRole::Covariate),
        ]
    }

    fn mini_posterior(artifact_id: &str, coef_names: Option<Vec<&str>>) -> EncodedArtifact {
        let mut quantities = Vec::new();
        if let Some(names) = coef_names {
            for (i, n) in names.into_iter().enumerate() {
                quantities.push(PosteriorQuantityWire::Coefficient {
                    index: u32::try_from(i).expect("coef index fits u32"),
                    name: Some(n.into()),
                });
            }
        } else {
            for i in 0..2u32 {
                quantities.push(PosteriorQuantityWire::Coefficient { index: i, name: None });
            }
        }
        quantities.push(PosteriorQuantityWire::Effect { name: "ate".into() });
        let n_q = quantities.len();
        let meta = CausalPosteriorWire {
            quantities,
            n_draws: 3,
            mean: vec![0.0; n_q],
            sd: vec![1.0; n_q],
            q025: vec![-0.95; n_q],
            q975: vec![0.95; n_q],
            identification: "NonparametricallyIdentified".into(),
            unidentified_mass: 0.0,
            unevaluable_mass: Some(0.0),
            subsampled_out_mass: 0.0,
            backend_id: "laplace".into(),
            converged: true,
            hessian_condition: 1.0,
            draws_encoding: "f64_le_colmajor".into(),
            treatment_contrast: None,
            preparation: None,
        };
        // Draws (-1, 0, 1) per quantity: mean 0, sample SD 1, type-7 quantiles -0.95 / 0.95.
        let draws = (0..n_q).flat_map(|_| [-1.0f64, 0.0, 1.0]).collect::<Vec<_>>();
        encode_posterior_artifact(&meta, &draws, artifact_id, "0.1.0").unwrap()
    }

    #[test]
    fn prior_source_meta_cbor_round_trip() {
        let mut tags = BTreeMap::new();
        tags.insert("product".into(), "widget".into());
        let meta = PriorSourceMeta::new("src-a", ate_estimand(), "NonparametricallyIdentified")
            .with_tags(tags)
            .with_design(design_tyz())
            .with_mapping(PriorMapping::EffectFunctional { source_quantity: "ate".into() });
        let bytes = encode_prior_source_meta(&meta).unwrap();
        let back = decode_prior_source_meta(&bytes).unwrap();
        assert_eq!(back, meta);
    }

    fn pulse_fingerprint(lag: u32) -> EstimandFingerprint {
        EstimandFingerprint::new("pulse", "t", "y").with_temporal(
            TemporalCoordinates::new([lag], 1)
                .with_coefficient_names(["intercept".to_string(), format!("coef_t@lag{lag}")]),
        )
    }

    fn temporal_catalog(
        estimand: EstimandFingerprint,
        mapping: Option<PriorMapping>,
    ) -> PriorCatalog {
        let art = mini_posterior("pulse", Some(vec!["intercept", "coef_t@lag1"]));
        let mut buf = Vec::new();
        art.write_to(&mut buf).unwrap();
        let mut meta = PriorSourceMeta::new("pulse", estimand, "NonparametricallyIdentified")
            .with_design(design_tyz());
        if let Some(mapping) = mapping {
            meta = meta.with_mapping(mapping);
        }
        PriorCatalog::from_sources(vec![PriorSourceRef::with_bytes(meta, buf)])
    }

    #[test]
    fn temporal_fingerprint_rejects_lag_mismatch_and_missing_coordinates() {
        let target = TargetDesign::new(pulse_fingerprint(2), ["t", "y"]);
        // Lag-1 source onto a lag-2 target: identical-subspace / effect transfer fails closed.
        for mapping in [
            None,
            Some(PriorMapping::IdenticalCoefficientSubspace),
            Some(PriorMapping::EffectFunctional { source_quantity: "ate".into() }),
        ] {
            let reports =
                temporal_catalog(pulse_fingerprint(1), mapping).filter_compatible(&target);
            assert!(
                matches!(
                    &reports[0],
                    CompatibilityReport::Rejected {
                        reason: CompatibilityRejectReason::TemporalCoordinatesMismatch { .. },
                        ..
                    }
                ),
                "{reports:?}"
            );
        }
        // Metadata with no temporal field onto a temporal target fails closed.
        let legacy = temporal_catalog(EstimandFingerprint::new("pulse", "t", "y"), None);
        let err = legacy.require_usable(&target).unwrap_err();
        assert!(err.to_string().contains("TemporalCoordinatesMissing"), "{err}");
        // An explicit named mapping is the declared bridge.
        let named = temporal_catalog(
            pulse_fingerprint(1),
            Some(PriorMapping::NamedParameters {
                pairs: vec![("coef_t@lag1".into(), "coef_t@lag2".into())],
            }),
        );
        assert!(named.require_usable(&target).is_ok());
        // Same lag still transfers.
        let same = TargetDesign::new(pulse_fingerprint(1), ["t", "y"]);
        assert!(temporal_catalog(pulse_fingerprint(1), None).require_usable(&same).is_ok());
    }

    #[test]
    fn legacy_estimand_meta_decodes_without_temporal_coordinates() {
        #[derive(Serialize)]
        struct LegacyEstimand {
            query_kind: String,
            treatment: String,
            outcome: String,
        }
        let bytes = to_cbor(&LegacyEstimand {
            query_kind: "pulse".into(),
            treatment: "t".into(),
            outcome: "y".into(),
        })
        .unwrap();
        let decoded: EstimandFingerprint = from_cbor(&bytes).unwrap();
        assert_eq!(decoded, EstimandFingerprint::new("pulse", "t", "y"));
        let temporal = pulse_fingerprint(3);
        let round: EstimandFingerprint = from_cbor(&to_cbor(&temporal).unwrap()).unwrap();
        assert_eq!(round, temporal);
    }

    #[test]
    fn attach_and_extract_prior_source_meta_section() {
        let art = mini_posterior("bank-1", Some(vec!["intercept", "coef_t"]));
        let meta = PriorSourceMeta::new("bank-1", ate_estimand(), "NonparametricallyIdentified")
            .with_design(design_tyz());
        let attached = attach_prior_source_meta(art, &meta).unwrap();
        let got = extract_prior_source_meta(&attached).unwrap().expect("meta section");
        assert_eq!(got.artifact_id, "bank-1");
        assert_eq!(got.design.len(), 3);
    }

    #[test]
    fn filter_matching_named_coefs_compatible() {
        let art = mini_posterior("match", Some(vec!["intercept", "coef_t", "coef_z"]));
        let mut buf = Vec::new();
        art.write_to(&mut buf).unwrap();
        let meta = PriorSourceMeta::new("match", ate_estimand(), "NonparametricallyIdentified")
            .with_design(design_tyz());
        let catalog = PriorCatalog::from_sources(vec![PriorSourceRef::with_bytes(meta, buf)]);
        let target = TargetDesign::new(ate_estimand(), ["t", "y", "z"]);
        let reports = catalog.filter_compatible(&target);
        assert!(matches!(
            &reports[0],
            CompatibilityReport::Compatible { artifact_id } if artifact_id == "match"
        ));
    }

    #[test]
    fn artifact_compatibility_refuses_unknown_or_incomplete_posterior_mass() {
        let artifact = mini_posterior("mass", Some(vec!["intercept", "coef_t", "coef_z"]));
        let (original, draws) = crate::posterior::decode_posterior_artifact(&artifact).unwrap();
        let target = TargetDesign::new(ate_estimand(), ["t", "y", "z"]);
        for (unevaluable, unidentified, omitted, converged, accepted) in [
            (Some(0.0), 0.0, 0.0, true, true),
            (None, 0.0, 0.0, true, false),
            (Some(0.1), 0.0, 0.0, true, false),
            (Some(0.0), 0.1, 0.0, true, false),
            (Some(0.0), 0.0, 0.1, true, false),
            (Some(0.0), 0.0, 0.0, false, false),
        ] {
            let mut wire = original.clone();
            wire.unevaluable_mass = unevaluable;
            wire.unidentified_mass = unidentified;
            wire.subsampled_out_mass = omitted;
            wire.converged = converged;
            let artifact = encode_posterior_artifact(&wire, &draws, "mass", "0.1.0").unwrap();
            let mut bytes = Vec::new();
            artifact.write_to(&mut bytes).unwrap();
            let meta = PriorSourceMeta::new("mass", ate_estimand(), "NonparametricallyIdentified")
                .with_design(design_tyz());
            let report = assess_compatibility(&PriorSourceRef::with_bytes(meta, bytes), &target);
            if accepted {
                assert!(report.is_usable(), "{report:?}");
            } else {
                assert!(
                    matches!(
                        report,
                        CompatibilityReport::Rejected {
                            reason: CompatibilityRejectReason::IncompletePosterior,
                            ..
                        }
                    ),
                    "{report:?}"
                );
            }
        }
    }

    #[test]
    fn a_path_entry_reads_its_artifact_when_filtered_and_fails_closed_when_it_cannot() {
        let dir = std::env::temp_dir().join(format!(
            "antecedent-prior-bank-{}-{}",
            std::process::id(),
            line!()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("prior.antecedent");
        let write = |names: Option<Vec<&str>>| {
            let mut buf = Vec::new();
            mini_posterior("on-disk", names).write_to(&mut buf).unwrap();
            std::fs::write(&path, buf).unwrap();
        };
        let meta = PriorSourceMeta::new("on-disk", ate_estimand(), "NonparametricallyIdentified")
            .with_design(design_tyz());
        let catalog = PriorCatalog::from_sources(vec![PriorSourceRef::with_path(meta, &path)]);
        let target = TargetDesign::new(ate_estimand(), ["t", "y", "z"]);
        let report = |catalog: &PriorCatalog| catalog.filter_compatible(&target).remove(0);

        // The file is read at filter time, as in-memory bytes would be.
        write(Some(vec!["intercept", "coef_t", "coef_z"]));
        assert!(matches!(report(&catalog), CompatibilityReport::Compatible { .. }));
        assert!(catalog.require_compatible(&target).is_ok());
        // A changed file changes the verdict: the entry holds the path, not a snapshot.
        write(None);
        assert!(matches!(report(&catalog), CompatibilityReport::Partial { .. }));
        // Invalid bytes and a missing file are unreadable, whatever mapping is declared.
        std::fs::write(&path, b"not an artifact").unwrap();
        let unreadable = |r: &CompatibilityReport| {
            matches!(
                r,
                CompatibilityReport::Rejected {
                    reason: CompatibilityRejectReason::ArtifactUnreadable { .. },
                    ..
                }
            )
        };
        assert!(unreadable(&report(&catalog)));
        std::fs::remove_file(&path).unwrap();
        assert!(unreadable(&report(&catalog)));
        assert!(catalog.require_usable(&target).is_err(), "an unreadable source is never usable");
        let mapped = PriorSourceMeta::new("on-disk", ate_estimand(), "NonparametricallyIdentified")
            .with_design(design_tyz())
            .with_mapping(PriorMapping::EffectFunctional { source_quantity: "ate".into() });
        let mapped = PriorCatalog::from_sources(vec![PriorSourceRef::with_path(mapped, &path)]);
        assert!(unreadable(&report(&mapped)));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn filter_wrong_estimand_rejected() {
        let meta = PriorSourceMeta::new(
            "wrong",
            EstimandFingerprint::new("ate", "t", "other_y"),
            "NonparametricallyIdentified",
        )
        .with_design(design_tyz());
        let catalog = PriorCatalog::from_sources(vec![PriorSourceRef::from_meta(meta)]);
        let target = TargetDesign::new(ate_estimand(), ["t", "y"]);
        let reports = catalog.filter_compatible(&target);
        assert!(matches!(
            &reports[0],
            CompatibilityReport::Rejected {
                reason: CompatibilityRejectReason::EstimandMismatch { .. },
                ..
            }
        ));
    }

    #[test]
    fn filter_unnamed_coefs_partial() {
        let art = mini_posterior("unnamed", None);
        let mut buf = Vec::new();
        art.write_to(&mut buf).unwrap();
        let meta = PriorSourceMeta::new("unnamed", ate_estimand(), "NonparametricallyIdentified")
            .with_design(design_tyz());
        let catalog = PriorCatalog::from_sources(vec![PriorSourceRef::with_bytes(meta, buf)]);
        let target = TargetDesign::new(ate_estimand(), ["t", "y", "z"]);
        let reports = catalog.filter_compatible(&target);
        match &reports[0] {
            CompatibilityReport::Partial { artifact_id, missing, mappable } => {
                assert_eq!(artifact_id, "unnamed");
                assert!(missing.iter().any(|m| m == "durable_coef_names"));
                assert!(mappable.iter().any(|m| m == "ate"));
            }
            other => panic!("expected Partial, got {other:?}"),
        }
    }

    #[test]
    fn filter_unidentified_rejected_unless_allowed() {
        let meta =
            PriorSourceMeta::new("uid", ate_estimand(), "NotIdentified").with_design(design_tyz());
        let catalog = PriorCatalog::from_sources(vec![PriorSourceRef::from_meta(meta)]);
        let target = TargetDesign::new(ate_estimand(), ["t", "y"]);
        let reports = catalog.filter_compatible(&target);
        assert!(matches!(
            &reports[0],
            CompatibilityReport::Rejected {
                reason: CompatibilityRejectReason::UnidentifiedSource { .. },
                ..
            }
        ));
        let allowed = target.allow_unidentified();
        let reports2 = catalog.filter_compatible(&allowed);
        assert!(reports2[0].is_usable());
    }

    #[test]
    fn filter_partially_identified_rejected_unless_allowed() {
        let meta = PriorSourceMeta::new("pid", ate_estimand(), "PartiallyIdentified")
            .with_design(design_tyz());
        let catalog = PriorCatalog::from_sources(vec![PriorSourceRef::from_meta(meta)]);
        let target = TargetDesign::new(ate_estimand(), ["t", "y"]);
        let reports = catalog.filter_compatible(&target);
        assert!(matches!(
            &reports[0],
            CompatibilityReport::Rejected {
                reason: CompatibilityRejectReason::UnidentifiedSource { .. },
                ..
            }
        ));
    }

    #[test]
    fn rank_orders_by_score() {
        let reports = vec![
            CompatibilityReport::Compatible { artifact_id: "a".into() },
            CompatibilityReport::Partial {
                artifact_id: "b".into(),
                missing: vec![],
                mappable: vec!["ate".into()],
            },
            CompatibilityReport::Rejected {
                artifact_id: "c".into(),
                reason: CompatibilityRejectReason::EstimandMismatch {
                    source: ate_estimand(),
                    target: ate_estimand(),
                },
            },
        ];
        let catalog = PriorCatalog::new();
        let ranked = catalog.rank(&reports, &[("b".into(), 0.9), ("a".into(), 0.2)]);
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].artifact_id(), "b");
        assert_eq!(ranked[1].artifact_id(), "a");
    }

    #[test]
    fn filter_table_driven_matrix() {
        let cases: Vec<(PriorSourceMeta, TargetDesign, &str)> = vec![
            (
                PriorSourceMeta::new("ok", ate_estimand(), "NonparametricallyIdentified")
                    .with_design(design_tyz())
                    .with_mapping(PriorMapping::IdenticalCoefficientSubspace),
                TargetDesign::new(ate_estimand(), ["t", "y"]),
                "compatible_or_partial",
            ),
            (
                PriorSourceMeta::new("bad_tags", ate_estimand(), "NonparametricallyIdentified")
                    .with_design(design_tyz()),
                TargetDesign::new(ate_estimand(), ["t", "y"])
                    .with_tags(BTreeMap::from([("product".into(), "gadget".into())])),
                "tag_reject",
            ),
        ];
        for (meta, target, kind) in cases {
            let catalog = PriorCatalog::from_sources(vec![PriorSourceRef::from_meta(meta)]);
            let r = &catalog.filter_compatible(&target)[0];
            match kind {
                "compatible_or_partial" => assert!(r.is_usable(), "{r:?}"),
                "tag_reject" => assert!(matches!(
                    r,
                    CompatibilityReport::Rejected {
                        reason: CompatibilityRejectReason::TagMismatch { .. },
                        ..
                    }
                )),
                _ => unreachable!(),
            }
        }
    }

    fn bytes_catalog(id: &str, names: Option<Vec<&str>>) -> PriorCatalog {
        let mut buf = Vec::new();
        mini_posterior(id, names).write_to(&mut buf).unwrap();
        let meta = PriorSourceMeta::new(id, ate_estimand(), "NonparametricallyIdentified")
            .with_design(design_tyz());
        PriorCatalog::from_sources(vec![PriorSourceRef::with_bytes(meta, buf)])
    }

    fn meta_catalog(meta: PriorSourceMeta) -> PriorCatalog {
        PriorCatalog::from_sources(vec![PriorSourceRef::from_meta(meta)])
    }

    fn is_unidentified_rejection(report: &CompatibilityReport) -> bool {
        matches!(
            report,
            CompatibilityReport::Rejected {
                reason: CompatibilityRejectReason::UnidentifiedSource { .. },
                ..
            }
        )
    }

    #[test]
    #[allow(clippy::too_many_lines, reason = "a table-driven case list or fixture-heavy check")]
    fn filter_reports_each_source_and_target_outcome() {
        type Expect = fn(&CompatibilityReport) -> bool;
        let cases: [(&str, PriorCatalog, TargetDesign, Expect); 8] = [
            (
                "named coefficients match the target",
                bytes_catalog("match", Some(vec!["intercept", "coef_t", "coef_z"])),
                TargetDesign::new(ate_estimand(), ["t", "y", "z"]),
                |r| {
                    matches!(
                        r,
                        CompatibilityReport::Compatible { artifact_id } if artifact_id == "match"
                    )
                },
            ),
            (
                "a different outcome is an estimand mismatch",
                meta_catalog(
                    PriorSourceMeta::new(
                        "wrong",
                        EstimandFingerprint::new("ate", "t", "other_y"),
                        "NonparametricallyIdentified",
                    )
                    .with_design(design_tyz()),
                ),
                TargetDesign::new(ate_estimand(), ["t", "y"]),
                |r| {
                    matches!(
                        r,
                        CompatibilityReport::Rejected {
                            reason: CompatibilityRejectReason::EstimandMismatch { .. },
                            ..
                        }
                    )
                },
            ),
            (
                "unnamed coefficients are partial",
                bytes_catalog("unnamed", None),
                TargetDesign::new(ate_estimand(), ["t", "y", "z"]),
                |r| {
                    matches!(
                        r,
                        CompatibilityReport::Partial { artifact_id, missing, mappable }
                            if artifact_id == "unnamed"
                                && missing.iter().any(|m| m == "durable_coef_names")
                                && mappable.iter().any(|m| m == "ate")
                    )
                },
            ),
            (
                "an unidentified source is rejected",
                meta_catalog(
                    PriorSourceMeta::new("uid", ate_estimand(), "NotIdentified")
                        .with_design(design_tyz()),
                ),
                TargetDesign::new(ate_estimand(), ["t", "y"]),
                is_unidentified_rejection,
            ),
            (
                "an unidentified source is usable when the target allows it",
                meta_catalog(
                    PriorSourceMeta::new("uid", ate_estimand(), "NotIdentified")
                        .with_design(design_tyz()),
                ),
                TargetDesign::new(ate_estimand(), ["t", "y"]).allow_unidentified(),
                CompatibilityReport::is_usable,
            ),
            (
                "a partially identified source is rejected",
                meta_catalog(
                    PriorSourceMeta::new("pid", ate_estimand(), "PartiallyIdentified")
                        .with_design(design_tyz()),
                ),
                TargetDesign::new(ate_estimand(), ["t", "y"]),
                is_unidentified_rejection,
            ),
            (
                "a declared coefficient subspace is usable",
                meta_catalog(
                    PriorSourceMeta::new("ok", ate_estimand(), "NonparametricallyIdentified")
                        .with_design(design_tyz())
                        .with_mapping(PriorMapping::IdenticalCoefficientSubspace),
                ),
                TargetDesign::new(ate_estimand(), ["t", "y"]),
                CompatibilityReport::is_usable,
            ),
            (
                "a tag mismatch is rejected",
                meta_catalog(
                    PriorSourceMeta::new("bad_tags", ate_estimand(), "NonparametricallyIdentified")
                        .with_design(design_tyz()),
                ),
                TargetDesign::new(ate_estimand(), ["t", "y"])
                    .with_tags(BTreeMap::from([("product".into(), "gadget".into())])),
                |r| {
                    matches!(
                        r,
                        CompatibilityReport::Rejected {
                            reason: CompatibilityRejectReason::TagMismatch { .. },
                            ..
                        }
                    )
                },
            ),
        ];
        for (case, catalog, target, expect) in cases {
            let reports = catalog.filter_compatible(&target);
            assert!(expect(&reports[0]), "{case}: {:?}", reports[0]);
        }
    }

    #[test]
    fn require_compatible_fails_closed_on_estimand_mismatch() {
        let catalog = PriorCatalog::from_sources(vec![PriorSourceRef::from_meta(
            PriorSourceMeta::new(
                "wrong",
                EstimandFingerprint::new("ate", "t", "other_y"),
                "NonparametricallyIdentified",
            )
            .with_design(design_tyz()),
        )]);
        let err =
            catalog.require_compatible(&TargetDesign::new(ate_estimand(), ["t", "y"])).unwrap_err();
        assert!(err.to_string().contains("incompatible"), "{err}");
        assert!(catalog.require_usable(&TargetDesign::new(ate_estimand(), ["t", "y"])).is_err());
    }

    #[test]
    fn duplicate_artifact_ids_cannot_select_a_rejected_source() {
        let rejected = PriorSourceMeta::new(
            "duplicate",
            EstimandFingerprint::new("ate", "t", "other_y"),
            "NonparametricallyIdentified",
        )
        .with_design(design_tyz());
        let compatible =
            PriorSourceMeta::new("duplicate", ate_estimand(), "NonparametricallyIdentified")
                .with_design(design_tyz());
        let catalog = PriorCatalog::from_sources(vec![
            PriorSourceRef::from_meta(rejected),
            PriorSourceRef::from_meta(compatible),
        ]);

        let chosen =
            catalog.require_usable(&TargetDesign::new(ate_estimand(), ["t", "y"])).unwrap();
        assert_eq!(chosen.meta.estimand, ate_estimand());
    }
}

#[cfg(test)]
mod retained_tests {
    use super::*;
    use crate::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};

    #[test]
    fn prior_bank_expecting_binds_the_retained_bytes() {
        let bytes: &[u8] = b"not an artifact";
        let retained = RetainedArtifactIdentity::of_bytes(bytes);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        // decode_prior_source_meta_expecting
        assert_eq!(
            format!("{:?}", decode_prior_source_meta_expecting(bytes, &retained).err()),
            format!("{:?}", decode_prior_source_meta(bytes).err()),
        );
        let refused = format!("{:?}", decode_prior_source_meta_expecting(bytes, &other).err());
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }
}
