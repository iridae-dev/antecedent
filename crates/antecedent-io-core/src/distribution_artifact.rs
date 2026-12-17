//! Bounded, portable aligned-draw artifact for the frozen joint-distribution cell.
//!
//! The v1 layout has two named axes, `draw` then `quantity`, and f64 values
//! stored draw-major: draw `i` occupies `i * n_quantities..(i + 1) * n_quantities`.
//! A row is one joint realization only when alignment is explicitly `Joint`.
//! The caller must supply an independently retained expected identity on load;
//! an artifact's own checksum cannot establish its causal premises after resealing.
//!
//! Evidence is the optional section `distribution.evidence`. Its absence is the
//! undeclared marker, including every artifact stored before the section existed,
//! and it is not a declared empty set. The section is outside [`DistributionIdentity`],
//! so declaring evidence does not move the identity a consumer retains, and an
//! artifact that leaves evidence undeclared keeps the bytes it had without the section.

use antecedent_contract::ScientificQuantity;
use antecedent_core::SemanticDigest;
use antecedent_stats::result_law::LawEvidence;
use serde::{Deserialize, Serialize};

use crate::container::EncodedArtifact;
use crate::error::IoError;
use crate::posterior::{
    CausalPosteriorWire, PosteriorQuantityWire, decode_posterior_artifact, validate_posterior_meta,
};
use crate::quantity_wire::{DistributionMeaningWire, ScientificQuantityWire};
/// Default ceiling on the artifact bytes accepted before any decode allocation when no execution
/// context is in hand. A caller with a context reads through
/// [`DistributionArtifact::from_bytes_in`], where the context's memory limit is the ceiling.
pub const MAX_DISTRIBUTION_ARTIFACT_BYTES: usize = 16 * 1024 * 1024;
/// Former intake default for the number of draws; intake bounds now derive from the byte
/// ceiling (see [`DistributionIntakeLimits`]).
#[deprecated(
    since = "3.1.0",
    note = "no longer enforced; the byte ceiling bounds the draw count; removed in 4.0"
)]
pub const MAX_DISTRIBUTION_DRAWS: usize = 100_000;
/// Former intake default for the number of scalar coordinates; intake bounds now derive from
/// the byte ceiling (see [`DistributionIntakeLimits`]).
#[deprecated(
    since = "3.1.0",
    note = "no longer enforced; the byte ceiling bounds the coordinate count; removed in 4.0"
)]
pub const MAX_DISTRIBUTION_COORDINATES: usize = 1_024;

/// Intake bounds for a distribution artifact. The defaults derive from the byte ceiling (the
/// active workflow's memory limit, or the untrusted-artifact default): the draw and coordinate
/// counts are the most one `f64` column or row of that many bytes could hold, and the byte
/// check on `draws x coordinates` bounds the product. A consumer passes its own to
/// [`DistributionArtifact::new_within`] and [`DistributionArtifact::from_bytes_within`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DistributionIntakeLimits {
    /// Most container bytes, and the most bytes the draw table may occupy.
    pub max_bytes: usize,
    /// Most draws.
    pub max_draws: usize,
    /// Most scalar coordinates.
    pub max_coordinates: usize,
}

impl DistributionIntakeLimits {
    /// The bounds a read under `ctx` applies: the context's memory limit (or the untrusted
    /// default when it sets none) is the byte ceiling, and the draw and coordinate counts follow
    /// from it at eight bytes per value.
    #[must_use]
    pub fn in_context(ctx: &antecedent_core::ExecutionContext) -> Self {
        Self::from_byte_ceiling(crate::artifact_admission::artifact_byte_ceiling(ctx))
    }

    /// The bounds a ceiling of `max_bytes` implies: no fixed count caps, since the `draws x
    /// coordinates x 8` byte check against the ceiling already bounds the table.
    #[must_use]
    pub fn from_byte_ceiling(max_bytes: usize) -> Self {
        let values = (max_bytes / 8).max(1);
        Self { max_bytes, max_draws: values, max_coordinates: values }
    }

    /// The bounds a writer applies to `resident_bytes` it already holds: the table is admitted
    /// at its own size, so writing what was computed never refuses on size.
    pub(crate) fn for_writing(resident_bytes: usize) -> Self {
        Self::from_byte_ceiling(resident_bytes.max(8))
    }
}

impl Default for DistributionIntakeLimits {
    fn default() -> Self {
        Self::from_byte_ceiling(crate::artifact_admission::artifact_byte_ceiling_ambient())
    }
}

const ARTIFACT_KIND: &str = crate::artifact_kinds::JOINT_DISTRIBUTION;
const META_SECTION: &str = "distribution.meta";
const DRAW_SECTION: &str = "distribution.draws";
const METHOD_SECTION: &str = "distribution.method_provenance";
const EVIDENCE_SECTION: &str = "distribution.evidence";
const LAYOUT_ERROR: &str = "unsupported distribution artifact layout";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DistributionMethods {
    evidence_digest: String,
    provenance: crate::MethodProvenanceWire,
}

/// Declared ledger identities. The section is omitted when evidence is undeclared.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EvidenceSection {
    identities: Vec<String>,
}

/// Whether equal draw indices are a paired joint realization.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DrawAlignment {
    /// Each row is one joint realization across every coordinate.
    Joint,
    /// The columns are independently sampled marginals; row pairing is invalid.
    IndependentMarginals,
}

/// Claim carried by a finite draw set; this is not itself a calibration result.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DistributionCalibration {
    /// Exact finite law supplied by a checked provider.
    Exact,
    /// Descriptive point summaries only.
    PointOnly,
    /// A separately cited, coordinate-specific calibration record exists.
    Measured,
    /// Inferential calibration is absent.
    NotMeasured,
}

/// Source trust label preserved without upgrading it during load.
///
/// The artifact codec stores `external_attested`; a declaration built from the
/// shared provider-trust vocabulary says `externally_attested`, which reads as
/// the same level. Only the stored spelling is written.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DistributionTrust {
    /// Native route separately supported at its exact coordinate.
    NativeSupported,
    /// External provider attestation only.
    #[serde(alias = "externally_attested")]
    ExternalAttested,
    /// One external object verified for an exact request fingerprint.
    /// `verified_external` is the legacy spelling of the same status.
    #[serde(alias = "verified_external")]
    VerifiedExtension,
    /// No provider verification claim.
    Unverified,
}

/// Source and execution lineage bound to every distribution object.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DistributionProvenance {
    /// Stable source or study ID.
    pub source_id: String,
    /// Stable provider object ID.
    pub provider_id: String,
    /// RNG algorithm, seed and stream ID, or `deterministic_exact`.
    pub rng_id: String,
    /// Data snapshot or exact-law ID.
    pub snapshot_id: String,
    /// Independently checked causal-contract ID.
    pub causal_contract_id: String,
}

impl DistributionProvenance {
    /// Provenance of draws supplied by `identity`: the provider and snapshot are
    /// the object's own, so a distribution cannot restate them differently.
    ///
    /// The study, random stream and checked contract are not part of a provider
    /// object's identity, so the caller names them.
    #[must_use]
    pub fn from_provider(
        identity: &antecedent_contract::ProviderObjectIdentity,
        source_id: impl Into<String>,
        rng_id: impl Into<String>,
        causal_contract_id: impl Into<String>,
    ) -> Self {
        Self {
            source_id: source_id.into(),
            provider_id: identity.provider_id.clone(),
            rng_id: rng_id.into(),
            snapshot_id: identity.snapshot_id.clone(),
            causal_contract_id: causal_contract_id.into(),
        }
    }
}

/// Scientific identity a producer and independent consumer agree on.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DistributionIdentity {
    /// Random-quantity meaning of each draw.
    pub semantic: DistributionMeaningWire,
    /// Quantities in exact artifact column order.
    pub quantities: Vec<ScientificQuantityWire>,
    /// Whether rows are genuinely paired joint realizations.
    pub alignment: DrawAlignment,
    /// Stable source/study ID.
    pub source_id: String,
    /// Stable provider object ID.
    pub provider_id: String,
    /// RNG algorithm, seed and stream identity, or `deterministic_exact`.
    pub rng_id: String,
    /// Data snapshot or exact-law identity.
    pub snapshot_id: String,
    /// Independently checked causal-contract identity.
    pub causal_contract_id: String,
}

impl DistributionIdentity {
    /// Build a portable identity from checked core quantity coordinates.
    ///
    /// # Errors
    /// Empty/duplicate coordinates or missing source identities are refused.
    pub fn new(
        semantic: DistributionMeaningWire,
        quantities: &[ScientificQuantity],
        alignment: DrawAlignment,
        provenance: DistributionProvenance,
    ) -> Result<Self, IoError> {
        for quantity in quantities {
            quantity.validate().map_err(|_| IoError::Convert("invalid quantity".into()))?;
        }
        let value = Self {
            semantic,
            quantities: quantities.iter().map(ScientificQuantityWire::from).collect(),
            alignment,
            source_id: provenance.source_id,
            provider_id: provenance.provider_id,
            rng_id: provenance.rng_id,
            snapshot_id: provenance.snapshot_id,
            causal_contract_id: provenance.causal_contract_id,
        };
        value.validate()?;
        Ok(value)
    }

    fn validate(&self) -> Result<(), IoError> {
        self.validate_within(
            (crate::artifact_admission::artifact_byte_ceiling_ambient() / 8).max(1),
        )
    }

    fn validate_within(&self, max_coordinates: usize) -> Result<(), IoError> {
        if self.quantities.is_empty() || self.quantities.len() > max_coordinates {
            return Err(IoError::TooLarge);
        }
        for quantity in &self.quantities {
            ScientificQuantity::try_from(quantity.clone())
                .map_err(|error| IoError::Convert(error.into()))?;
        }
        let mut ids = std::collections::HashSet::new();
        if self.quantities.iter().any(|quantity| {
            !ids.insert((
                &quantity.variable_id,
                &quantity.population_id,
                &quantity.regime_id,
                quantity.horizon,
                &quantity.functional_id,
                &quantity.conditioning,
                &quantity.transform_id,
            ))
        }) {
            return Err(IoError::Convert("duplicate quantity coordinate".into()));
        }
        if [
            &self.source_id,
            &self.provider_id,
            &self.rng_id,
            &self.snapshot_id,
            &self.causal_contract_id,
        ]
        .into_iter()
        .any(|identity| identity.trim().is_empty())
        {
            return Err(IoError::Convert("missing distribution provenance identity".into()));
        }
        Ok(())
    }
}

/// Stored metadata; the numerical section is separate f64 LE draw-major bytes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DistributionMetadata {
    /// Metadata format version.
    pub version: u16,
    /// Complete scientific and provider identity.
    pub identity: DistributionIdentity,
    /// Named axes in physical order.
    pub axes: [String; 2],
    /// Shape in physical order: `[n_draws, n_quantities]`.
    pub shape: [usize; 2],
    /// Optional nonnegative per-draw weights; normalized on evaluation.
    pub weights: Option<Vec<f64>>,
    /// Per-coordinate support; absent means every coordinate is supported.
    pub supported: Option<Vec<bool>>,
    /// Declared inferential calibration status.
    pub calibration: DistributionCalibration,
    /// Provider trust status; loading never upgrades it.
    pub trust: DistributionTrust,
    /// Complete source metadata when converted from a posterior-draw artifact.
    /// The source's backend, diagnostics and treatment contrast are retained.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub legacy_posterior: Option<CausalPosteriorWire>,
    /// Exact source-to-target binding used in a checked conversion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub legacy_bindings: Option<Vec<LegacyPosteriorBinding>>,
}

/// A validated finite draw set plus its bound metadata.
#[derive(Clone, Debug)]
pub struct DistributionArtifact {
    metadata: DistributionMetadata,
    draws: Vec<f64>,
    method_provenance: Option<crate::MethodProvenanceWire>,
    evidence: LawEvidence,
}

impl PartialEq for DistributionArtifact {
    fn eq(&self, other: &Self) -> bool {
        self.metadata == other.metadata
            && self.draws == other.draws
            && self.evidence == other.evidence
    }
}

/// Explicit source-to-target quantity binding for a posterior-draw conversion.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LegacyPosteriorBinding {
    /// Exact quantity declared by the posterior-draw wire.
    pub source: PosteriorQuantityWire,
    /// Fully named scientific coordinate.
    pub target: ScientificQuantityWire,
}

/// Convert column-major posterior draws into a distinct joint artifact.
///
/// Every source quantity must have one explicit target binding. Coefficients
/// without stable names, mixed parameter/effect schemas and summary-only
/// posteriors are refused. The posterior-draw reader checks summaries against draws first.
/// The caller supplies the expected identity from a separate causal contract:
/// posterior-draw metadata lacks population, regime and snapshot coordinates.
/// Conversion preserves draw alignment but grants no provider trust or
/// inferential calibration to the new artifact.
///
/// # Errors
/// Invalid source draws, positional or partial bindings, a changed source ID,
/// and incompatible posterior meanings are refused.
pub fn convert_legacy_posterior(
    legacy: &EncodedArtifact,
    expected: DistributionIdentity,
    bindings: &[LegacyPosteriorBinding],
) -> Result<DistributionArtifact, IoError> {
    convert_legacy_posterior_within(
        legacy,
        expected,
        bindings,
        crate::artifact_admission::artifact_byte_ceiling_ambient(),
    )
}

/// [`convert_legacy_posterior`] under the execution context: the context's memory limit is the
/// ceiling on the source bytes and the converted draw table, and the source bytes are admitted
/// against it for the conversion.
///
/// # Errors
/// As [`convert_legacy_posterior`], and an admission refusal when the context cannot admit the
/// source bytes.
pub fn convert_legacy_posterior_in(
    legacy: &EncodedArtifact,
    expected: DistributionIdentity,
    bindings: &[LegacyPosteriorBinding],
    ctx: &antecedent_core::ExecutionContext,
) -> Result<DistributionArtifact, IoError> {
    let source_bytes = legacy.sections.iter().try_fold(0usize, |total, section| {
        total.checked_add(section.data.len()).ok_or(IoError::TooLarge)
    })?;
    let _lease = crate::artifact_admission::admit_artifact_bytes(ctx, source_bytes)?;
    convert_legacy_posterior_within(
        legacy,
        expected,
        bindings,
        crate::artifact_admission::artifact_byte_ceiling(ctx),
    )
}

fn convert_legacy_posterior_within(
    legacy: &EncodedArtifact,
    expected: DistributionIdentity,
    bindings: &[LegacyPosteriorBinding],
    max_bytes: usize,
) -> Result<DistributionArtifact, IoError> {
    expected.validate()?;
    if expected.alignment != DrawAlignment::Joint
        || expected.source_id != legacy.manifest.artifact_id
    {
        return Err(IoError::Refused {
            code: antecedent_core::reason_code!("quantity_semantics_mismatch"),
            message: "aligned_joint_draws.legacy_source: conversion requires the named source artifact and joint alignment".into(),
        });
    }
    let source_bytes = legacy.sections.iter().try_fold(0usize, |total, section| {
        total.checked_add(section.data.len()).ok_or(IoError::TooLarge)
    })?;
    if source_bytes > max_bytes {
        return Err(IoError::TooLarge);
    }
    let (old, colmajor) = decode_posterior_artifact(legacy)?;
    if old.draws_encoding != "f64_le_colmajor"
        || old.quantities.len() != bindings.len()
        || old.quantities.len() != expected.quantities.len()
        || old.n_draws as usize > (max_bytes / 8).max(1)
    {
        return Err(IoError::Convert(
            "legacy posterior needs complete, explicitly bound draws".into(),
        ));
    }
    if !old.converged || !old.has_complete_mass() {
        return Err(IoError::Convert(
            "legacy posterior with failed fit or unresolved structural mass cannot be converted"
                .into(),
        ));
    }
    let allowed = match expected.semantic {
        DistributionMeaningWire::ParameterPosterior => old.quantities.iter().all(|quantity| {
            matches!(quantity, PosteriorQuantityWire::ResidualVariance)
                || matches!(quantity, PosteriorQuantityWire::Coefficient { name: Some(name), .. } if !name.trim().is_empty())
        }),
        DistributionMeaningWire::CausalFunctionalPosterior => old.quantities.iter().all(
            |quantity| matches!(quantity, PosteriorQuantityWire::Effect { name } if !name.trim().is_empty()),
        ),
        _ => false,
    };
    if !allowed {
        return Err(IoError::Refused {
            code: antecedent_core::reason_code!("distribution_meaning_mismatch"),
            message: "distribution_meaning.legacy_posterior: source quantity kinds do not support the requested posterior meaning".into(),
        });
    }
    let mut source_columns = Vec::with_capacity(expected.quantities.len());
    for target in &expected.quantities {
        let candidates: Vec<_> =
            bindings.iter().filter(|binding| &binding.target == target).collect();
        if candidates.len() != 1 {
            return Err(IoError::Refused {
                code: antecedent_core::reason_code!("quantity_semantics_mismatch"),
                message: "aligned_joint_draws.legacy_binding: every target quantity needs exactly one named source".into(),
            });
        }
        let source = &candidates[0].source;
        let columns: Vec<_> =
            old.quantities.iter().enumerate().filter(|(_, quantity)| *quantity == source).collect();
        if columns.len() != 1 || source_columns.contains(&columns[0].0) {
            return Err(IoError::Refused {
                code: antecedent_core::reason_code!("quantity_semantics_mismatch"),
                message: "aligned_joint_draws.legacy_binding: source quantity is missing, ambiguous or reused".into(),
            });
        }
        source_columns.push(columns[0].0);
    }
    let n_draws = old.n_draws as usize;
    let width = expected.quantities.len();
    let cells = n_draws.checked_mul(width).ok_or(IoError::TooLarge)?;
    if cells.checked_mul(8).ok_or(IoError::TooLarge)? > max_bytes {
        return Err(IoError::TooLarge);
    }
    let mut drawmajor = vec![0.0; cells];
    for draw in 0..n_draws {
        for (target, source) in source_columns.iter().enumerate() {
            drawmajor[draw * width + target] = colmajor[source * n_draws + draw];
        }
    }
    DistributionArtifact::new_within(
        DistributionMetadata {
            version: 1,
            identity: expected,
            axes: ["draw".into(), "quantity".into()],
            shape: [n_draws, width],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::NotMeasured,
            trust: DistributionTrust::Unverified,
            legacy_posterior: Some(old),
            legacy_bindings: Some(bindings.to_vec()),
        },
        drawmajor,
        &DistributionIntakeLimits { max_bytes, ..DistributionIntakeLimits::default() },
    )
}

impl DistributionArtifact {
    /// Validate and own one finite distribution artifact.
    ///
    /// # Errors
    /// Shape, values, weights, masks and identities are checked; the byte size and the draw and
    /// coordinate counts have no fixed ceiling.
    pub fn new(metadata: DistributionMetadata, draws: Vec<f64>) -> Result<Self, IoError> {
        let limits = DistributionIntakeLimits::for_writing(draws.len().saturating_mul(8));
        Self::new_within(metadata, draws, &limits)
    }

    /// [`Self::new`] under the caller's intake bounds instead of the `MAX_DISTRIBUTION_*`
    /// defaults.
    ///
    /// # Errors
    /// As [`Self::new`]; a bound of `limits` exceeded is `TooLarge`.
    pub fn new_within(
        metadata: DistributionMetadata,
        draws: Vec<f64>,
        limits: &DistributionIntakeLimits,
    ) -> Result<Self, IoError> {
        validate(&metadata, &draws, limits)?;
        Ok(Self { metadata, draws, method_provenance: None, evidence: LawEvidence::undeclared() })
    }

    /// Bound metadata, including semantic tag, axes and provenance.
    #[must_use]
    pub fn metadata(&self) -> &DistributionMetadata {
        &self.metadata
    }

    /// Meaning of the finite draw set.
    #[must_use]
    pub fn semantic(&self) -> DistributionMeaningWire {
        self.metadata.identity.semantic
    }

    /// Physical axis order of the numerical buffer.
    #[must_use]
    pub fn axes(&self) -> [&str; 2] {
        [&self.metadata.axes[0], &self.metadata.axes[1]]
    }

    /// Physical shape: draws by quantities.
    #[must_use]
    pub fn shape(&self) -> [usize; 2] {
        self.metadata.shape
    }

    /// Number of aligned or marginal draw rows.
    #[must_use]
    pub fn n_draws(&self) -> usize {
        self.metadata.shape[0]
    }

    /// Pairing identity of this artifact's draws: a digest of the source,
    /// provider, rng stream, data snapshot, causal contract and draw count.
    /// Two artifacts whose rows are realizations of one joint law share it;
    /// artifacts of different simulations do not, so index pairing across
    /// them is refused by `check_rows_pairable_across`.
    ///
    /// # Errors
    /// `joint_law_required` for independently sampled marginals, whose rows
    /// are not paired; an encoding failure otherwise.
    pub fn alignment_identity(&self) -> Result<String, IoError> {
        let identity = &self.metadata.identity;
        if identity.alignment != DrawAlignment::Joint {
            return Err(IoError::Refused {
                code: antecedent_core::reason_code!("joint_law_required"),
                message: "joint_law_propagation.index_pairing_refused: independently sampled marginals have no pairing identity".into(),
            });
        }
        crate::artifact_codec::digest_hex(
            antecedent_core::IdentityDomain::Program,
            &(
                "joint_law_alignment_v1",
                &identity.source_id,
                &identity.provider_id,
                &identity.rng_id,
                &identity.snapshot_id,
                &identity.causal_contract_id,
                self.n_draws() as u64,
            ),
        )
    }

    /// The alignment of this artifact's draws as the joint-law rule reads
    /// it: the pairing identity for one joint law, independent marginals
    /// otherwise. Callers pairing several artifacts compare these through
    /// `check_rows_pairable_across`, never a constant.
    ///
    /// # Errors
    /// A joint artifact whose pairing identity cannot be encoded.
    pub fn input_alignment(&self) -> Result<antecedent_contract::InputAlignment, IoError> {
        match self.metadata.identity.alignment {
            DrawAlignment::Joint => Ok(antecedent_contract::InputAlignment::Aligned {
                alignment_id: self.alignment_identity()?,
            }),
            DrawAlignment::IndependentMarginals => {
                Ok(antecedent_contract::InputAlignment::IndependentMarginals)
            }
        }
    }

    /// Scientific coordinates in exact column order.
    #[must_use]
    pub fn quantities(&self) -> &[ScientificQuantityWire] {
        &self.metadata.identity.quantities
    }

    /// Read-only draw-major numerical buffer.
    #[must_use]
    pub fn draws(&self) -> &[f64] {
        &self.draws
    }

    /// The source producer's retained method snapshot.
    #[must_use]
    pub const fn method_provenance(&self) -> Option<&crate::MethodProvenanceWire> {
        self.method_provenance.as_ref()
    }

    /// Attach the producer's descriptive method records to this evidence.
    #[doc(hidden)]
    #[must_use]
    pub fn with_method_provenance(mut self, provenance: crate::MethodProvenanceWire) -> Self {
        self.method_provenance = Some(provenance);
        self
    }

    /// The evidence the stored law rests on.
    ///
    /// Absence of the evidence section, which is every artifact stored before this
    /// carriage, reads as [`LawEvidence::undeclared`]. A declared empty set is
    /// [`LawEvidence::none`] and is a different statement. These identities are not
    /// part of [`DistributionIdentity`].
    #[must_use]
    pub const fn evidence(&self) -> &LawEvidence {
        &self.evidence
    }

    /// Carry `evidence` on this artifact.
    ///
    /// Undeclared evidence writes no section, so the bytes of an artifact that does
    /// not declare evidence stay the bytes of the layout without one.
    #[must_use]
    pub fn with_evidence(mut self, evidence: LawEvidence) -> Self {
        self.evidence = evidence;
        self
    }

    fn method_binding(&self, draw_bytes: &[u8]) -> Result<String, IoError> {
        let metadata = crate::to_cbor(&self.metadata)?;
        Ok(antecedent_core::CanonicalWriter::new("antecedent.distribution_methods.v1")
            .bytes(&metadata)
            .bytes(draw_bytes)
            .finish_hex())
    }

    /// Serialize through the existing checksummed sectioned container.
    ///
    /// # Errors
    /// Invalid metadata is refused; the byte size and the draw and coordinate counts have no
    /// fixed ceiling.
    pub fn to_bytes(&self, artifact_id: &str) -> Result<Vec<u8>, IoError> {
        let limits = DistributionIntakeLimits::for_writing(self.draws.len().saturating_mul(8));
        self.encode(artifact_id, &limits, None)
    }

    /// [`Self::to_bytes`] under the caller's intake bounds instead of the `MAX_DISTRIBUTION_*`
    /// defaults.
    ///
    /// # Errors
    /// As [`Self::to_bytes`]; a bound of `limits` exceeded is refused.
    pub fn to_bytes_within(
        &self,
        artifact_id: &str,
        limits: &DistributionIntakeLimits,
    ) -> Result<Vec<u8>, IoError> {
        self.encode(artifact_id, limits, Some(limits.max_bytes))
    }

    fn encode(
        &self,
        artifact_id: &str,
        limits: &DistributionIntakeLimits,
        container_max_bytes: Option<usize>,
    ) -> Result<Vec<u8>, IoError> {
        validate(&self.metadata, &self.draws, limits)?;
        let draw_bytes = crate::artifact_codec::f64s_to_le_bytes(&self.draws);
        let mut sections = vec![crate::OutSection {
            id: DRAW_SECTION,
            content_type: crate::CONTENT_BYTES,
            bytes: &draw_bytes,
        }];
        let method_bytes;
        if let Some(provenance) = self.method_provenance() {
            method_bytes = crate::to_cbor(&DistributionMethods {
                evidence_digest: self.method_binding(&draw_bytes)?,
                provenance: provenance.clone(),
            })?;
            sections.push(crate::OutSection {
                id: METHOD_SECTION,
                content_type: crate::CONTENT_CBOR,
                bytes: &method_bytes,
            });
        }
        let evidence_bytes;
        if self.evidence.is_declared() {
            let identities: Vec<String> =
                self.evidence.identities().iter().map(SemanticDigest::to_hex).collect();
            evidence_bytes = crate::to_cbor(&EvidenceSection { identities })?;
            sections.push(crate::OutSection {
                id: EVIDENCE_SECTION,
                content_type: crate::CONTENT_CBOR,
                bytes: &evidence_bytes,
            });
        }
        crate::artifact_codec::encode_sectioned_io(
            &crate::ArtifactContainer {
                kind: ARTIFACT_KIND,
                note: "aligned_joint_distribution",
                max_bytes: container_max_bytes,
                artifact_id,
                library_version: env!("CARGO_PKG_VERSION"),
            },
            META_SECTION,
            &self.metadata,
            &sections,
            LAYOUT_ERROR,
        )
    }

    /// Load and check against an independently retained scientific identity.
    ///
    /// The expected identity must come from the consumer's own causal contract,
    /// not from the artifact under inspection. A resealed change in population,
    /// regime, axes, quantity order, provider or snapshot then fails.
    ///
    /// # Errors
    /// Oversized, truncated, corrupt, incompatible or semantically changed
    /// artifacts are refused before any numerical operation.
    ///
    /// The byte ceiling is the ambient memory limit (the active workflow's, or the untrusted-bytes default outside one), the default for bytes read
    /// without a context; a caller with an execution context reads through
    /// [`Self::from_bytes_in`], which raises the ceiling to the context's memory limit.
    pub fn from_bytes(bytes: &[u8], expected: &DistributionIdentity) -> Result<Self, IoError> {
        Self::from_bytes_within(bytes, expected, &DistributionIntakeLimits::default())
    }

    /// [`Self::from_bytes`] under the execution context: the context's memory limit is the byte
    /// ceiling, and the bytes are admitted against it for the decode.
    ///
    /// # Errors
    /// As [`Self::from_bytes`], and an admission refusal when the context cannot admit the bytes.
    pub fn from_bytes_in(
        bytes: &[u8],
        expected: &DistributionIdentity,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, IoError> {
        let _lease = crate::artifact_admission::admit_artifact(ctx, bytes)?;
        Self::from_bytes_within(bytes, expected, &DistributionIntakeLimits::in_context(ctx))
    }

    /// [`Self::from_bytes_in`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` before they are read.
    ///
    /// # Errors
    /// As [`Self::from_bytes_in`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn from_bytes_expecting_in(
        bytes: &[u8],
        expected: &DistributionIdentity,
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
        expected: &DistributionIdentity,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes(bytes, expected)
        })
    }

    /// [`Self::from_bytes`] under the caller's intake bounds instead of the
    /// `MAX_DISTRIBUTION_*` defaults.
    ///
    /// # Errors
    /// As [`Self::from_bytes`]; a bound of `limits` exceeded is `TooLarge`.
    pub fn from_bytes_within(
        bytes: &[u8],
        expected: &DistributionIdentity,
        limits: &DistributionIntakeLimits,
    ) -> Result<Self, IoError> {
        if bytes.len() > limits.max_bytes {
            return Err(IoError::TooLarge);
        }
        expected.validate_within(limits.max_coordinates)?;
        let (meta_bytes, draw_bytes, method_bytes, evidence_bytes) =
            open_distribution(bytes, limits.max_bytes)
                .map_err(|error| error.into_io(LAYOUT_ERROR))?;
        let metadata: DistributionMetadata = crate::from_cbor(&meta_bytes)?;
        if metadata.identity != *expected {
            return Err(IoError::Refused {
                code: antecedent_core::reason_code!("quantity_semantics_mismatch"),
                message: "aligned_joint_draws.identity_expected: distribution identity differs from expected causal contract".into(),
            });
        }
        validate_metadata(&metadata, limits)?;
        if draw_bytes.len() != metadata.shape[0] * metadata.shape[1] * 8 {
            return Err(IoError::Convert("distribution draw payload length mismatch".into()));
        }
        let draws = crate::artifact_codec::f64s_from_le_bytes(&draw_bytes);
        let mut artifact = Self::new_within(metadata, draws, limits)?;
        if let Some(method_payload) = method_bytes
            && let Ok(methods) = crate::from_cbor::<DistributionMethods>(&method_payload)
            && methods.provenance.format == crate::METHOD_PROVENANCE_FORMAT
            && artifact
                .method_binding(&draw_bytes)
                .is_ok_and(|digest| digest == methods.evidence_digest)
        {
            artifact.method_provenance = Some(methods.provenance);
        }
        if let Some(evidence_payload) = evidence_bytes {
            artifact.evidence = evidence_from_section(&evidence_payload)?;
        }
        Ok(artifact)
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
        expected: &DistributionIdentity,
        limits: &DistributionIntakeLimits,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes_within(bytes, expected, limits)
        })
    }

    /// Finite weighted mean of one supported coordinate.
    ///
    /// # Errors
    /// Out-of-range or masked coordinates are refused.
    pub fn mean(&self, coordinate: usize) -> Result<f64, IoError> {
        self.require_coordinate(coordinate)?;
        let width = self.metadata.shape[1];
        let value: f64 = self
            .weights()
            .enumerate()
            .map(|(draw, weight)| weight * self.draws[draw * width + coordinate])
            .sum();
        if !value.is_finite() {
            return Err(IoError::Convert("distribution mean overflow".into()));
        }
        Ok(value)
    }

    /// Equal-tailed posterior draw interval using the type-7 quantile rule.
    /// This describes posterior draw mass; it makes no coverage claim.
    ///
    /// # Errors
    /// Non-posterior meanings, weighted draws, invalid mass and masked
    /// coordinates are refused.
    pub fn posterior_equal_tailed_interval(
        &self,
        coordinate: usize,
        mass: f64,
    ) -> Result<(f64, f64), IoError> {
        self.require_coordinate(coordinate)?;
        if !matches!(
            self.metadata.identity.semantic,
            DistributionMeaningWire::ParameterPosterior
                | DistributionMeaningWire::CausalFunctionalPosterior
        ) {
            return Err(IoError::Refused {
                code: antecedent_core::reason_code!("distribution_meaning_mismatch"),
                message: "distribution_meaning.posterior_interval: posterior draws required".into(),
            });
        }
        if self.metadata.weights.is_some() || !mass.is_finite() || mass <= 0.0 || mass >= 1.0 {
            return Err(IoError::Convert(
                "posterior interval requires unweighted draws and mass in (0,1)".into(),
            ));
        }
        let width = self.metadata.shape[1];
        let mut sorted: Vec<f64> =
            self.draws.chunks_exact(width).map(|row| row[coordinate]).collect();
        sorted.sort_by(f64::total_cmp);
        let tail = (1.0 - mass) / 2.0;
        Ok((
            antecedent_kernels::quantile_type7_sorted(&sorted, tail),
            antecedent_kernels::quantile_type7_sorted(&sorted, 1.0 - tail),
        ))
    }

    /// Finite weighted population covariance of aligned joint coordinates.
    ///
    /// # Errors
    /// Independent marginals and unsupported coordinates are refused.
    pub fn covariance(&self, left: usize, right: usize) -> Result<f64, IoError> {
        self.require_joint(left, right)?;
        let (left_mean, right_mean) = (self.mean(left)?, self.mean(right)?);
        let width = self.metadata.shape[1];
        let value: f64 = self
            .weights()
            .enumerate()
            .map(|(draw, weight)| {
                weight
                    * (self.draws[draw * width + left] - left_mean)
                    * (self.draws[draw * width + right] - right_mean)
            })
            .sum();
        if !value.is_finite() {
            return Err(IoError::Convert("distribution covariance overflow".into()));
        }
        Ok(value)
    }

    /// Expected value of a two-coordinate nonlinear function on aligned draws.
    ///
    /// # Errors
    /// Independent marginals, masked coordinates and non-finite function
    /// outputs are refused.
    pub fn joint_expectation(
        &self,
        left: usize,
        right: usize,
        function: impl Fn(f64, f64) -> f64,
    ) -> Result<f64, IoError> {
        self.require_joint(left, right)?;
        let width = self.metadata.shape[1];
        let mut value = 0.0;
        for (draw, weight) in self.weights().enumerate() {
            let output =
                function(self.draws[draw * width + left], self.draws[draw * width + right]);
            if !output.is_finite() {
                return Err(IoError::Convert(
                    "nonlinear function returned a non-finite value".into(),
                ));
            }
            value += weight * output;
        }
        if !value.is_finite() {
            return Err(IoError::Convert("nonlinear expectation overflow".into()));
        }
        Ok(value)
    }

    /// Probability of an interventional outcome exceeding a threshold.
    ///
    /// An observational conditional distribution requires a separately checked
    /// causal-equivalence proof before it can be bound to an intervention.
    ///
    /// # Errors
    /// Wrong distribution meaning, regime or masked coordinate is refused.
    pub fn interventional_probability_above(
        &self,
        coordinate: usize,
        threshold: f64,
    ) -> Result<f64, IoError> {
        self.require_coordinate(coordinate)?;
        if !threshold.is_finite() {
            return Err(IoError::Convert("non-finite outcome threshold".into()));
        }
        if matches!(
            self.metadata.identity.semantic,
            DistributionMeaningWire::PosteriorPredictive
                | DistributionMeaningWire::EmpiricalOutcome
        ) {
            return Err(IoError::Refused {
                code: antecedent_core::reason_code!("quantity_semantics_mismatch"),
                message: "distribution_meaning.observational_not_interventional: an observational outcome law lacks a checked interventional equivalence".into(),
            });
        }
        if self.metadata.identity.semantic != DistributionMeaningWire::InterventionalPredictive {
            return Err(IoError::Refused {
                code: antecedent_core::reason_code!("distribution_meaning_mismatch"),
                message: "distribution_meaning.incompatible_operation: interventional outcome threshold requires interventional predictive draws".into(),
            });
        }
        if self.metadata.identity.quantities[coordinate].regime_id == "observational"
            || self.metadata.identity.quantities[coordinate].role != "outcome"
            || self.metadata.identity.quantities[coordinate].functional_id != "outcome"
        {
            return Err(IoError::Refused {
                code: antecedent_core::reason_code!("quantity_semantics_mismatch"),
                message: "aligned_joint_draws.outcome_coordinate: outcome probability requires an interventional outcome coordinate".into(),
            });
        }
        let width = self.metadata.shape[1];
        Ok(self
            .weights()
            .enumerate()
            .filter(|(draw, _)| self.draws[draw * width + coordinate] > threshold)
            .map(|(_, weight)| weight)
            .sum())
    }

    fn require_coordinate(&self, coordinate: usize) -> Result<(), IoError> {
        if coordinate >= self.metadata.shape[1] {
            return Err(IoError::Convert("distribution coordinate out of range".into()));
        }
        if self.metadata.supported.as_ref().is_some_and(|mask| !mask[coordinate]) {
            return Err(IoError::Convert("distribution coordinate unsupported".into()));
        }
        Ok(())
    }

    fn require_joint(&self, left: usize, right: usize) -> Result<(), IoError> {
        self.require_coordinate(left)?;
        self.require_coordinate(right)?;
        // The joint-law propagation rule decides whether rows are paired.
        let alignment = match self.metadata.identity.alignment {
            DrawAlignment::Joint => antecedent_contract::InputAlignment::Aligned {
                alignment_id: "declared_pairing".to_owned(),
            },
            DrawAlignment::IndependentMarginals => {
                antecedent_contract::InputAlignment::IndependentMarginals
            }
        };
        if antecedent_contract::check_rows_pairable(&alignment).is_err() {
            return Err(IoError::Refused {
                code: antecedent_core::reason_code!("joint_law_required"),
                message: "aligned_joint_draws.marginals_not_joint: independent marginals do not define covariance or nonlinear joint expectations".into(),
            });
        }
        Ok(())
    }

    fn weights(&self) -> impl Iterator<Item = f64> + '_ {
        let sum = self
            .metadata
            .weights
            .as_ref()
            .map_or(self.metadata.shape[0] as f64, |weights| weights.iter().sum());
        (0..self.metadata.shape[0]).map(move |index| {
            self.metadata.weights.as_ref().map_or(1.0, |weights| weights[index]) / sum
        })
    }
}

fn evidence_from_section(bytes: &[u8]) -> Result<LawEvidence, IoError> {
    let section: EvidenceSection = crate::from_cbor(bytes)?;
    let mut identities = Vec::with_capacity(section.identities.len());
    for hex in section.identities {
        let raw = antecedent_core::digest_from_lower_hex(&hex).ok_or_else(|| {
            IoError::Convert("distribution evidence identity is not a lowercase digest".into())
        })?;
        identities.push(SemanticDigest::from_bytes(raw));
    }
    Ok(LawEvidence::declared(identities))
}

type DistributionSections = (Vec<u8>, Vec<u8>, Option<Vec<u8>>, Option<Vec<u8>>);

fn open_distribution(
    bytes: &[u8],
    max_bytes: usize,
) -> Result<DistributionSections, crate::CodecError> {
    const LAYOUTS: &[&[&str]] = &[
        &[META_SECTION, DRAW_SECTION, METHOD_SECTION, EVIDENCE_SECTION],
        &[META_SECTION, DRAW_SECTION, EVIDENCE_SECTION],
        &[META_SECTION, DRAW_SECTION, METHOD_SECTION],
        &[META_SECTION, DRAW_SECTION],
    ];
    let mut last = crate::CodecError::Layout;
    for layout in LAYOUTS {
        match crate::decode_container(ARTIFACT_KIND, max_bytes, layout, bytes) {
            Ok(sections) => {
                let mut meta = None;
                let mut draws = None;
                let mut method = None;
                let mut evidence = None;
                for (id, payload) in layout.iter().copied().zip(sections) {
                    match id {
                        META_SECTION => meta = Some(payload),
                        DRAW_SECTION => draws = Some(payload),
                        METHOD_SECTION => method = Some(payload),
                        EVIDENCE_SECTION => evidence = Some(payload),
                        _ => {}
                    }
                }
                return Ok((
                    meta.ok_or(crate::CodecError::Layout)?,
                    draws.ok_or(crate::CodecError::Layout)?,
                    method,
                    evidence,
                ));
            }
            Err(crate::CodecError::Layout) => last = crate::CodecError::Layout,
            Err(other) => return Err(other),
        }
    }
    Err(last)
}

fn validate_metadata(
    meta: &DistributionMetadata,
    limits: &DistributionIntakeLimits,
) -> Result<(), IoError> {
    if meta.version != 1 {
        return Err(IoError::UnsupportedVersion { version: u32::from(meta.version) });
    }
    meta.identity.validate_within(limits.max_coordinates)?;
    if meta.axes != ["draw", "quantity"]
        || meta.shape[0] == 0
        || meta.shape[0] > limits.max_draws
        || meta.shape[1] != meta.identity.quantities.len()
    {
        return Err(IoError::Convert("invalid distribution axes or shape".into()));
    }
    let cells = meta.shape[0].checked_mul(meta.shape[1]).ok_or(IoError::TooLarge)?;
    if cells.checked_mul(8).ok_or(IoError::TooLarge)? > limits.max_bytes {
        return Err(IoError::TooLarge);
    }
    if let Some(weights) = &meta.weights {
        let sum: f64 = weights.iter().sum();
        if weights.len() != meta.shape[0]
            || weights.iter().any(|weight| !weight.is_finite() || *weight < 0.0)
            || !sum.is_finite()
            || sum <= 0.0
        {
            return Err(IoError::Convert("invalid distribution weights".into()));
        }
    }
    if meta.supported.as_ref().is_some_and(|mask| mask.len() != meta.shape[1]) {
        return Err(IoError::Convert("distribution support mask length mismatch".into()));
    }
    if meta.legacy_posterior.is_some() != meta.legacy_bindings.is_some() {
        return Err(IoError::Convert(
            "legacy posterior receipt needs its quantity bindings".into(),
        ));
    }
    if let Some(legacy) = &meta.legacy_posterior {
        if !matches!(
            meta.identity.semantic,
            DistributionMeaningWire::ParameterPosterior
                | DistributionMeaningWire::CausalFunctionalPosterior
        ) || meta.identity.alignment != DrawAlignment::Joint
            || meta.weights.is_some()
            || meta.supported.is_some()
            || meta.trust != DistributionTrust::Unverified
            || meta.calibration != DistributionCalibration::NotMeasured
            || legacy.n_draws as usize != meta.shape[0]
            || legacy.quantities.len() != meta.shape[1]
            || !legacy.converged
            || !legacy.has_complete_mass()
            || legacy.draws_encoding != "f64_le_colmajor"
        {
            return Err(IoError::Convert("incompatible legacy posterior receipt".into()));
        }
        let valid_kinds = match meta.identity.semantic {
            DistributionMeaningWire::ParameterPosterior => legacy.quantities.iter().all(|q| {
                matches!(q, PosteriorQuantityWire::ResidualVariance)
                    || matches!(q, PosteriorQuantityWire::Coefficient { name: Some(name), .. } if !name.trim().is_empty())
            }),
            DistributionMeaningWire::CausalFunctionalPosterior => legacy.quantities.iter().all(
                |q| matches!(q, PosteriorQuantityWire::Effect { name } if !name.trim().is_empty()),
            ),
            _ => false,
        };
        if !valid_kinds {
            return Err(IoError::Convert("incompatible legacy posterior quantity kinds".into()));
        }
    }
    Ok(())
}

fn validate(
    meta: &DistributionMetadata,
    draws: &[f64],
    limits: &DistributionIntakeLimits,
) -> Result<(), IoError> {
    validate_metadata(meta, limits)?;
    let invalid_draws = || IoError::Convert("invalid distribution draw values or length".into());
    if draws.len() != meta.shape[0] * meta.shape[1] {
        return Err(invalid_draws());
    }
    let Some((legacy, bindings)) =
        meta.legacy_posterior.as_ref().zip(meta.legacy_bindings.as_ref())
    else {
        if draws.iter().any(|value| !value.is_finite()) {
            return Err(invalid_draws());
        }
        return Ok(());
    };
    // A legacy posterior reads every draw once more to transpose it, so finiteness is checked in
    // that pass. A binding refusal found before the pass ends still reports a non-finite draw
    // first, as the standalone check did.
    let refuse = |message: &str| {
        if draws.iter().any(|value| !value.is_finite()) {
            invalid_draws()
        } else {
            IoError::Convert(message.into())
        }
    };
    let n_draws = meta.shape[0];
    let width = meta.shape[1];
    if bindings.len() != width {
        return Err(refuse("legacy posterior binding count mismatch"));
    }
    let mut colmajor = vec![0.0; draws.len()];
    let mut seen = vec![false; width];
    let mut finite = true;
    for (target, quantity) in meta.identity.quantities.iter().enumerate() {
        let matches: Vec<_> =
            bindings.iter().filter(|binding| binding.target == *quantity).collect();
        if matches.len() != 1 {
            return Err(refuse("legacy posterior target binding missing or ambiguous"));
        }
        let source = &matches[0].source;
        let columns: Vec<_> =
            legacy.quantities.iter().enumerate().filter(|(_, q)| *q == source).collect();
        if columns.len() != 1 || seen[columns[0].0] {
            return Err(refuse("legacy posterior source binding missing or ambiguous"));
        }
        let source_column = columns[0].0;
        seen[source_column] = true;
        for draw in 0..n_draws {
            let value = draws[draw * width + target];
            finite &= value.is_finite();
            colmajor[source_column * n_draws + draw] = value;
        }
    }
    if !finite {
        return Err(invalid_draws());
    }
    validate_posterior_meta(legacy, Some(&colmajor))
}

#[cfg(test)]
mod tests {
    use antecedent_contract::{QuantityRole, ScientificQuantity};

    use super::*;
    use crate::container::{SectionBytes, section_descriptor};

    fn quantity(id: &str) -> ScientificQuantity {
        ScientificQuantity {
            variable_id: format!("schema:{id}"),
            variable_name: id.into(),
            role: QuantityRole::Outcome,
            units: "dimensionless".into(),
            population_id: "target".into(),
            regime_id: "do(a=1)".into(),
            horizon: 0,
            functional_id: "outcome".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        }
    }

    fn fixture(alignment: DrawAlignment) -> DistributionArtifact {
        let identity = DistributionIdentity::new(
            DistributionMeaningWire::InterventionalPredictive,
            &[quantity("x"), quantity("y")],
            alignment,
            DistributionProvenance {
                source_id: "study".into(),
                provider_id: "provider".into(),
                rng_id: "deterministic_exact".into(),
                snapshot_id: "snapshot".into(),
                causal_contract_id: "checked-contract".into(),
            },
        )
        .unwrap();
        DistributionArtifact::new(
            DistributionMetadata {
                version: 1,
                identity,
                axes: ["draw".into(), "quantity".into()],
                shape: [2, 2],
                weights: None,
                supported: None,
                calibration: DistributionCalibration::Exact,
                trust: DistributionTrust::Unverified,
                legacy_posterior: None,
                legacy_bindings: None,
            },
            vec![0.0, 0.0, 1.0, 2.0],
        )
        .unwrap()
    }

    #[test]
    fn provenance_takes_provider_and_snapshot_from_the_provider_identity() {
        let object = antecedent_contract::ProviderObjectIdentity {
            provider_id: "registry-name".into(),
            object_id: "effect".into(),
            version_id: "spec-digest".into(),
            snapshot_id: "rows-1".into(),
            request_id: "request-1".into(),
        };
        let provenance =
            DistributionProvenance::from_provider(&object, "study", "seed-7", "contract");
        assert_eq!(provenance.provider_id, "registry-name");
        assert_eq!(provenance.snapshot_id, "rows-1");
        assert_eq!(provenance.source_id, "study");
        assert_eq!(provenance.rng_id, "seed-7");
        assert_eq!(provenance.causal_contract_id, "contract");
    }

    #[test]
    fn enumerated_joint_values_round_trip_with_independent_expected_identity() {
        let original = fixture(DrawAlignment::Joint);
        let bytes = original.to_bytes("joint-fixture").unwrap();
        let loaded = DistributionArtifact::from_bytes(&bytes, &original.metadata.identity).unwrap();
        assert_eq!(loaded.metadata(), original.metadata());
        assert_eq!(loaded.semantic(), DistributionMeaningWire::InterventionalPredictive);
        assert_eq!(loaded.axes(), ["draw", "quantity"]);
        assert_eq!(loaded.shape(), [2, 2]);
        assert_eq!(loaded.n_draws(), 2);
        assert_eq!(loaded.quantities(), original.quantities());
        assert_eq!(loaded.draws(), original.draws());
        assert_eq!(loaded.metadata().axes, ["draw", "quantity"]);
        assert!((loaded.mean(0).unwrap() - 0.5).abs() < 1e-12);
        assert!((loaded.mean(1).unwrap() - 1.0).abs() < 1e-12);
        assert!((loaded.covariance(0, 1).unwrap() - 0.5).abs() < 1e-12);
        assert!((loaded.joint_expectation(0, 1, |x, y| x * y).unwrap() - 1.0).abs() < 1e-12);
        assert!((loaded.interventional_probability_above(1, 1.0).unwrap() - 0.5).abs() < 1e-12);
        assert_eq!(loaded.evidence(), &LawEvidence::undeclared());
        assert_ne!(loaded.evidence(), &LawEvidence::none());
        assert!(
            !bytes
                .windows(EVIDENCE_SECTION.len())
                .any(|window| window == EVIDENCE_SECTION.as_bytes())
        );
    }

    #[test]
    fn declared_evidence_round_trips_without_moving_the_retained_identity() {
        let original = fixture(DrawAlignment::Joint);
        let bare = original.to_bytes("joint-fixture").unwrap();
        let still_undeclared = original.clone().with_evidence(LawEvidence::undeclared());
        assert_eq!(still_undeclared.to_bytes("joint-fixture").unwrap(), bare);
        assert_eq!(still_undeclared.metadata().identity, original.metadata().identity);

        let none = original.clone().with_evidence(LawEvidence::none());
        let none_bytes = none.to_bytes("joint-fixture").unwrap();
        let loaded_none =
            DistributionArtifact::from_bytes(&none_bytes, &original.metadata.identity).unwrap();
        assert_eq!(loaded_none.evidence(), &LawEvidence::none());
        assert_eq!(loaded_none.metadata().identity, original.metadata().identity);
        assert_ne!(loaded_none.evidence(), &LawEvidence::undeclared());

        let evidence = LawEvidence::declared(vec![
            SemanticDigest::from_bytes([9; 32]),
            SemanticDigest::from_bytes([4; 32]),
            SemanticDigest::from_bytes([9; 32]),
        ]);
        let declared = original.clone().with_evidence(evidence.clone());
        assert_eq!(declared.metadata().identity, original.metadata().identity);
        let bytes = declared.to_bytes("joint-fixture").unwrap();
        assert_ne!(bytes, bare);
        let loaded = DistributionArtifact::from_bytes(&bytes, &original.metadata.identity).unwrap();
        assert_eq!(
            loaded.evidence(),
            &LawEvidence::declared(vec![
                SemanticDigest::from_bytes([4; 32]),
                SemanticDigest::from_bytes([9; 32]),
            ])
        );
        assert_eq!(loaded.draws(), original.draws());

        let with_method = declared.clone().with_method_provenance(crate::method_provenance(
            Some("backdoor.adjustment"),
            Some("aipw"),
        ));
        let both = with_method.to_bytes("joint-fixture").unwrap();
        let loaded_both =
            DistributionArtifact::from_bytes(&both, &original.metadata.identity).unwrap();
        assert_eq!(loaded_both.evidence(), declared.evidence());
        assert!(loaded_both.method_provenance().is_some());
    }

    #[test]
    fn a_corrupt_evidence_section_is_refused() {
        let original = fixture(DrawAlignment::Joint).with_evidence(LawEvidence::none());
        let mut encoded =
            EncodedArtifact::read_from(original.to_bytes("joint-fixture").unwrap().as_slice())
                .unwrap();
        let bad =
            crate::to_cbor(&EvidenceSection { identities: vec!["not-a-digest".into()] }).unwrap();
        let evidence_at =
            encoded.sections.iter().position(|section| section.id == EVIDENCE_SECTION).unwrap();
        encoded.manifest.sections[evidence_at] =
            section_descriptor(EVIDENCE_SECTION, crate::CONTENT_CBOR, &bad);
        encoded.sections[evidence_at] = SectionBytes::new(EVIDENCE_SECTION, bad);
        let mut bytes = Vec::new();
        encoded.write_to(&mut bytes).unwrap();
        assert!(DistributionArtifact::from_bytes(&bytes, &original.metadata().identity).is_err());
    }

    #[test]
    fn method_snapshot_round_trips_only_with_its_draws() {
        let original = fixture(DrawAlignment::Joint);
        let methods = crate::method_provenance(Some("backdoor.adjustment"), Some("aipw"));
        let published = original.clone().with_method_provenance(methods.clone());
        let bytes = published.to_bytes("joint-fixture").unwrap();
        let loaded = DistributionArtifact::from_bytes(&bytes, &original.metadata.identity).unwrap();
        assert_eq!(loaded, original);
        assert_eq!(loaded.method_provenance(), Some(&methods));

        let mut resealed = EncodedArtifact::read_from(bytes.as_slice()).unwrap();
        let mut draws = resealed.sections[1].data.to_vec();
        draws[..8].copy_from_slice(&0.25_f64.to_le_bytes());
        resealed.manifest.sections[1] =
            section_descriptor(DRAW_SECTION, crate::CONTENT_BYTES, &draws);
        resealed.sections[1] = SectionBytes::new(DRAW_SECTION, draws);
        let mut changed = Vec::new();
        resealed.write_to(&mut changed).unwrap();
        let loaded =
            DistributionArtifact::from_bytes(&changed, &original.metadata.identity).unwrap();
        assert_eq!(loaded.draws()[0].to_bits(), 0.25_f64.to_bits());
        assert!(loaded.method_provenance().is_none());
    }

    #[test]
    fn marginal_draws_and_wrong_semantics_refuse_before_value_evaluation() {
        let marginal = fixture(DrawAlignment::IndependentMarginals);
        assert_eq!(
            marginal.covariance(0, 1).unwrap_err().reason_code(),
            Some("joint_law_required")
        );
        assert_eq!(
            marginal.joint_expectation(0, 1, |x, y| x * y).unwrap_err().reason_code(),
            Some("joint_law_required")
        );
        let mut meta = fixture(DrawAlignment::Joint).metadata;
        meta.identity.semantic = DistributionMeaningWire::CausalFunctionalPosterior;
        let posterior = DistributionArtifact::new(meta, vec![0.0, 0.0, 1.0, 2.0]).unwrap();
        assert_eq!(
            posterior.interventional_probability_above(1, 1.0).unwrap_err().reason_code(),
            Some("distribution_meaning_mismatch")
        );
    }

    #[test]
    fn expected_contract_rejects_resealed_identity_and_corruption() {
        let original = fixture(DrawAlignment::Joint);
        let bytes = original.to_bytes("joint-fixture").unwrap();
        let mut changed = original.metadata.clone();
        changed.identity.snapshot_id = "other-snapshot".into();
        let resealed = DistributionArtifact::new(changed, original.draws.clone())
            .unwrap()
            .to_bytes("joint-fixture")
            .unwrap();
        assert_eq!(
            DistributionArtifact::from_bytes(&resealed, &original.metadata.identity)
                .unwrap_err()
                .reason_code(),
            Some("quantity_semantics_mismatch")
        );
        let mut corrupt = bytes.clone();
        *corrupt.last_mut().unwrap() ^= 1;
        assert!(DistributionArtifact::from_bytes(&corrupt, &original.metadata.identity).is_err());
        assert!(
            DistributionArtifact::from_bytes(
                &bytes[..bytes.len() - 1],
                &original.metadata.identity
            )
            .is_err()
        );
        assert!(
            DistributionArtifact::from_bytes(&vec![0u8; 4096], &original.metadata.identity)
                .is_err()
        );
    }

    #[test]
    fn every_quantity_dimension_is_checked_against_the_consumer_contract() {
        let original = fixture(DrawAlignment::Joint);
        for changed_dimension in 0..8 {
            let mut changed = original.metadata.clone();
            let quantity = &mut changed.identity.quantities[0];
            match changed_dimension {
                0 => quantity.variable_id = "schema:other".into(),
                1 => quantity.units = "kg".into(),
                2 => quantity.population_id = "source".into(),
                3 => quantity.regime_id = "observational".into(),
                4 => quantity.horizon = 1,
                5 => quantity.functional_id = "mean".into(),
                6 => quantity.conditioning.push(crate::quantity_wire::QuantityConditionWire {
                    variable_id: "schema:z".into(),
                    value_id: "high".into(),
                }),
                7 => quantity.transform_id = "log".into(),
                _ => unreachable!(),
            }
            let resealed = DistributionArtifact::new(changed, original.draws.clone())
                .unwrap()
                .to_bytes("changed-coordinate")
                .unwrap();
            assert!(
                DistributionArtifact::from_bytes(&resealed, &original.metadata.identity).is_err(),
                "changed dimension {changed_dimension} was accepted"
            );
        }
        let mut newer = original.metadata.clone();
        newer.version = 2;
        assert!(DistributionArtifact::new(newer, original.draws.clone()).is_err());

        let mut encoded =
            EncodedArtifact::read_from(original.to_bytes("version-fixture").unwrap().as_slice())
                .unwrap();
        let mut newer = original.metadata.clone();
        newer.version = 2;
        let meta_bytes = crate::convert::to_cbor(&newer).unwrap();
        encoded.manifest.sections[0] =
            section_descriptor(META_SECTION, "application/cbor", &meta_bytes);
        encoded.sections[0] = SectionBytes::new(META_SECTION, meta_bytes);
        let mut resealed_version = Vec::new();
        encoded.write_to(&mut resealed_version).unwrap();
        assert!(matches!(
            DistributionArtifact::from_bytes(&resealed_version, &original.metadata.identity),
            Err(IoError::UnsupportedVersion { version: 2 })
        ));
    }

    #[test]
    #[allow(clippy::float_cmp, reason = "the restored moments are the exact stored values")]
    fn restored_calibration_never_unmasks_distribution_coordinates() {
        let source = fixture(DrawAlignment::Joint);
        let masks = [
            None,
            Some(vec![true, true]),
            Some(vec![true, false]),
            Some(vec![false, true]),
            Some(vec![false, false]),
        ];
        // Calibration is a declared label here, not a verified calibration record.
        for calibration in [
            DistributionCalibration::Exact,
            DistributionCalibration::PointOnly,
            DistributionCalibration::Measured,
            DistributionCalibration::NotMeasured,
        ] {
            for mask in &masks {
                let mut metadata = source.metadata.clone();
                metadata.calibration = calibration;
                metadata.supported = mask.clone();
                let input = DistributionArtifact::new(metadata, source.draws.clone()).unwrap();
                let loaded = DistributionArtifact::from_bytes(
                    &input.to_bytes("calibration-support").unwrap(),
                    &input.metadata.identity,
                )
                .unwrap();
                assert_eq!(
                    loaded.metadata().calibration,
                    calibration,
                    "restored_distribution_calibration"
                );
                assert_eq!(
                    &loaded.metadata().supported,
                    mask,
                    "restored_distribution_support_mask"
                );
                for (coordinate, expected_mean) in [(0, 0.5), (1, 1.0)] {
                    let supported = mask.as_ref().is_none_or(|values| values[coordinate]);
                    if supported {
                        assert_eq!(
                            loaded.mean(coordinate).unwrap(),
                            expected_mean,
                            "restored_supported_coordinate_mean"
                        );
                    } else {
                        assert!(
                            matches!(loaded.mean(coordinate), Err(IoError::Convert(message))
                            if message == "distribution coordinate unsupported"),
                            "restored_unsupported_coordinate_refusal"
                        );
                        assert!(
                            matches!(loaded.posterior_equal_tailed_interval(coordinate, 0.95),
                            Err(IoError::Convert(message))
                                if message == "distribution coordinate unsupported"),
                            "restored_support_precedes_interval_meaning"
                        );
                    }
                }
                if mask.as_ref().is_none_or(|values| values[0] && values[1]) {
                    assert_eq!(
                        loaded.covariance(0, 1).unwrap(),
                        0.5,
                        "restored_supported_joint_covariance"
                    );
                } else {
                    assert!(
                        matches!(loaded.covariance(0, 1), Err(IoError::Convert(message))
                        if message == "distribution coordinate unsupported"),
                        "restored_unsupported_joint_refusal"
                    );
                }
            }
        }
    }

    #[test]
    fn weights_mask_and_reordered_draws_are_preserved() {
        let original = fixture(DrawAlignment::Joint);
        let mut meta = original.metadata.clone();
        meta.weights = Some(vec![1.0, 3.0]);
        meta.supported = Some(vec![true, false]);
        let weighted = DistributionArtifact::new(meta, vec![1.0, 2.0, 0.0, 0.0]).unwrap();
        let bytes = weighted.to_bytes("weighted").unwrap();
        let loaded = DistributionArtifact::from_bytes(&bytes, &weighted.metadata.identity).unwrap();
        assert!((loaded.mean(0).unwrap() - 0.25).abs() < 1e-12);
        assert!(loaded.mean(1).is_err());
        assert!(loaded.covariance(0, 1).is_err());
        assert!(loaded.posterior_equal_tailed_interval(0, 0.95).is_err());

        let reversed =
            DistributionArtifact::new(original.metadata.clone(), vec![0.0, 2.0, 1.0, 0.0]).unwrap();
        let reloaded = DistributionArtifact::from_bytes(
            &reversed.to_bytes("reordered").unwrap(),
            &original.metadata.identity,
        )
        .unwrap();
        assert_eq!(reloaded.draws(), reversed.draws());
        assert!((reloaded.covariance(0, 1).unwrap() + 0.5).abs() < 1e-12);
        assert!(reloaded.joint_expectation(0, 1, |x, y| x * y).unwrap().abs() < 1e-12);
    }

    struct LegacyFixture {
        old: crate::posterior::CausalPosteriorWire,
        source_quantities: Vec<PosteriorQuantityWire>,
        encoded: EncodedArtifact,
        identity: DistributionIdentity,
        bindings: Vec<LegacyPosteriorBinding>,
    }

    fn legacy_fixture() -> LegacyFixture {
        use crate::posterior::{CausalPosteriorWire, encode_posterior_artifact};

        let source_quantities = vec![
            PosteriorQuantityWire::Coefficient { index: 0, name: Some("beta_x".into()) },
            PosteriorQuantityWire::Coefficient { index: 1, name: Some("beta_y".into()) },
        ];
        let old = CausalPosteriorWire {
            quantities: source_quantities.clone(),
            n_draws: 3,
            mean: vec![1.0, 2.0],
            sd: vec![1.0, 2.0],
            q025: vec![0.05, 0.1],
            q975: vec![1.95, 3.9],
            identification: "NonparametricallyIdentified".into(),
            unidentified_mass: 0.0,
            subsampled_out_mass: 0.0,
            unevaluable_mass: Some(0.0),
            backend_id: "conjugate".into(),
            converged: true,
            hessian_condition: 1.0,
            draws_encoding: "f64_le_colmajor".into(),
            treatment_contrast: None,
            preparation: None,
        };
        let encoded = encode_posterior_artifact(
            &old,
            &[0.0, 1.0, 2.0, 0.0, 2.0, 4.0],
            "source-posterior",
            "2.2.0",
        )
        .unwrap();
        let coefficient = |name: &str| ScientificQuantity {
            variable_id: format!("schema:{name}"),
            variable_name: name.into(),
            role: QuantityRole::Covariate,
            units: "dimensionless".into(),
            population_id: "target".into(),
            regime_id: "do(a=1)".into(),
            horizon: 0,
            functional_id: "coefficient".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        };
        let beta_y = coefficient("beta_y");
        let beta_x = coefficient("beta_x");
        let identity = DistributionIdentity::new(
            DistributionMeaningWire::ParameterPosterior,
            &[beta_y.clone(), beta_x.clone()],
            DrawAlignment::Joint,
            DistributionProvenance {
                source_id: "source-posterior".into(),
                provider_id: "legacy-conversion".into(),
                rng_id: "source-posterior-draws".into(),
                snapshot_id: "checked-snapshot".into(),
                causal_contract_id: "checked-contract".into(),
            },
        )
        .unwrap();
        let bindings = vec![
            LegacyPosteriorBinding {
                source: source_quantities[0].clone(),
                target: ScientificQuantityWire::from(&beta_x),
            },
            LegacyPosteriorBinding {
                source: source_quantities[1].clone(),
                target: ScientificQuantityWire::from(&beta_y),
            },
        ];
        LegacyFixture { old, source_quantities, encoded, identity, bindings }
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one complete legacy wire fixture checks named conversion, covariance, replay and adjacent refusals"
    )]
    fn legacy_posterior_conversion_uses_named_bindings_and_keeps_joint_covariance() {
        use crate::posterior::{CausalPosteriorWire, encode_posterior_artifact};

        let source_quantities = vec![
            PosteriorQuantityWire::Coefficient { index: 0, name: Some("beta_x".into()) },
            PosteriorQuantityWire::Coefficient { index: 1, name: Some("beta_y".into()) },
        ];
        let old = CausalPosteriorWire {
            quantities: source_quantities.clone(),
            n_draws: 3,
            mean: vec![1.0, 2.0],
            sd: vec![1.0, 2.0],
            q025: vec![0.05, 0.1],
            q975: vec![1.95, 3.9],
            identification: "NonparametricallyIdentified".into(),
            unidentified_mass: 0.0,
            subsampled_out_mass: 0.0,
            unevaluable_mass: Some(0.0),
            backend_id: "conjugate".into(),
            converged: true,
            hessian_condition: 1.0,
            draws_encoding: "f64_le_colmajor".into(),
            treatment_contrast: None,
            preparation: None,
        };
        let encoded = encode_posterior_artifact(
            &old,
            &[0.0, 1.0, 2.0, 0.0, 2.0, 4.0],
            "source-posterior",
            "2.2.0",
        )
        .unwrap();
        let coefficient = |name: &str| ScientificQuantity {
            variable_id: format!("schema:{name}"),
            variable_name: name.into(),
            role: QuantityRole::Covariate,
            units: "dimensionless".into(),
            population_id: "target".into(),
            regime_id: "do(a=1)".into(),
            horizon: 0,
            functional_id: "coefficient".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        };
        let beta_y = coefficient("beta_y");
        let beta_x = coefficient("beta_x");
        let identity = DistributionIdentity::new(
            DistributionMeaningWire::ParameterPosterior,
            &[beta_y.clone(), beta_x.clone()],
            DrawAlignment::Joint,
            DistributionProvenance {
                source_id: "source-posterior".into(),
                provider_id: "legacy-conversion".into(),
                rng_id: "source-posterior-draws".into(),
                snapshot_id: "checked-snapshot".into(),
                causal_contract_id: "checked-contract".into(),
            },
        )
        .unwrap();
        let bindings = vec![
            LegacyPosteriorBinding {
                source: source_quantities[0].clone(),
                target: ScientificQuantityWire::from(&beta_x),
            },
            LegacyPosteriorBinding {
                source: source_quantities[1].clone(),
                target: ScientificQuantityWire::from(&beta_y),
            },
        ];
        let converted = convert_legacy_posterior(&encoded, identity.clone(), &bindings).unwrap();
        assert_eq!(converted.draws(), &[0.0, 0.0, 2.0, 1.0, 4.0, 2.0]);
        assert!((converted.covariance(0, 1).unwrap() - 4.0 / 3.0).abs() < 1e-12);
        assert!(
            (converted.joint_expectation(0, 1, |x, y| x * y).unwrap() - 10.0 / 3.0).abs() < 1e-12
        );
        assert_eq!(converted.metadata().trust, DistributionTrust::Unverified);
        assert_eq!(converted.metadata().calibration, DistributionCalibration::NotMeasured);
        assert_eq!(converted.metadata().legacy_posterior.as_ref(), Some(&old));
        let converted_bytes = converted.to_bytes("converted").unwrap();
        let reloaded = DistributionArtifact::from_bytes(&converted_bytes, &identity).unwrap();
        assert_eq!(reloaded.metadata().legacy_posterior.as_ref(), Some(&old));
        assert_eq!(reloaded.metadata().legacy_bindings.as_deref(), Some(bindings.as_slice()));
        assert_eq!(reloaded.draws(), converted.draws());
        for invalid_mass in [0.0, -0.1, 1.0, f64::NAN] {
            assert!(reloaded.posterior_equal_tailed_interval(0, invalid_mass).is_err());
        }
        let (lower, upper) = reloaded.posterior_equal_tailed_interval(0, 0.95).unwrap();
        assert!((lower - old.q025[1]).abs() < 1e-12);
        assert!((upper - old.q975[1]).abs() < 1e-12);

        let mut changed_draws = converted.draws().to_vec();
        changed_draws[0] = 10.0;
        assert!(DistributionArtifact::new(converted.metadata().clone(), changed_draws).is_err());
        let mut resealed = EncodedArtifact::read_from(converted_bytes.as_slice()).unwrap();
        let mut changed_bytes = resealed.sections[1].data.to_vec();
        changed_bytes[..8].copy_from_slice(&10.0_f64.to_le_bytes());
        resealed.manifest.sections[1] =
            section_descriptor(DRAW_SECTION, "application/octet-stream", &changed_bytes);
        resealed.sections[1] = SectionBytes::new(DRAW_SECTION, changed_bytes);
        let mut resealed_draws = Vec::new();
        resealed.write_to(&mut resealed_draws).unwrap();
        assert!(DistributionArtifact::from_bytes(&resealed_draws, &identity).is_err());
        let mut changed_binding = converted.metadata().clone();
        changed_binding.legacy_bindings.as_mut().unwrap()[1].source = source_quantities[0].clone();
        assert!(DistributionArtifact::new(changed_binding, converted.draws().to_vec()).is_err());
        let mut upgraded = converted.metadata().clone();
        upgraded.trust = DistributionTrust::NativeSupported;
        assert!(DistributionArtifact::new(upgraded, converted.draws().to_vec()).is_err());

        assert!(convert_legacy_posterior(&encoded, identity.clone(), &bindings[..1]).is_err());
        let mut wrong_meaning = identity.clone();
        wrong_meaning.semantic = DistributionMeaningWire::Bootstrap;
        assert_eq!(
            convert_legacy_posterior(&encoded, wrong_meaning, &bindings).unwrap_err().reason_code(),
            Some("distribution_meaning_mismatch")
        );
        let mut wrong_source = identity.clone();
        wrong_source.source_id = "other-posterior".into();
        assert_eq!(
            convert_legacy_posterior(&encoded, wrong_source, &bindings).unwrap_err().reason_code(),
            Some("quantity_semantics_mismatch")
        );
        let mut unnamed = old.clone();
        unnamed.quantities[0] = PosteriorQuantityWire::Coefficient { index: 0, name: None };
        let unnamed_source = encode_posterior_artifact(
            &unnamed,
            &[0.0, 1.0, 2.0, 0.0, 2.0, 4.0],
            "source-posterior",
            "2.2.0",
        )
        .unwrap();
        assert_eq!(
            convert_legacy_posterior(&unnamed_source, identity, &bindings)
                .unwrap_err()
                .reason_code(),
            Some("distribution_meaning_mismatch")
        );
        let mut oversized = encoded;
        oversized.sections[1].data = std::sync::Arc::from(vec![0u8; 4096]);
        assert_eq!(
            convert_legacy_posterior_within(
                &oversized,
                reloaded.metadata.identity.clone(),
                &bindings,
                1024
            )
            .unwrap_err(),
            IoError::TooLarge
        );
    }

    #[test]
    fn a_converted_legacy_posterior_round_trips_with_its_source_and_bindings() {
        let LegacyFixture { old, encoded, identity, bindings, .. } = legacy_fixture();
        let converted = convert_legacy_posterior(&encoded, identity.clone(), &bindings).unwrap();
        let converted_bytes = converted.to_bytes("converted").unwrap();
        let reloaded = DistributionArtifact::from_bytes(&converted_bytes, &identity).unwrap();
        assert_eq!(reloaded.metadata().legacy_posterior.as_ref(), Some(&old));
        assert_eq!(reloaded.metadata().legacy_bindings.as_deref(), Some(bindings.as_slice()));
        assert_eq!(reloaded.draws(), converted.draws());
        for invalid_mass in [0.0, -0.1, 1.0, f64::NAN] {
            assert!(reloaded.posterior_equal_tailed_interval(0, invalid_mass).is_err());
        }
        let (lower, upper) = reloaded.posterior_equal_tailed_interval(0, 0.95).unwrap();
        assert!((lower - old.q025[1]).abs() < 1e-12);
        assert!((upper - old.q975[1]).abs() < 1e-12);
    }

    #[test]
    fn legacy_promotion_requires_explicit_zero_unevaluable_mass() {
        use crate::posterior::encode_posterior_artifact;
        let LegacyFixture { old, encoded, identity, bindings, .. } = legacy_fixture();
        let converted = convert_legacy_posterior(&encoded, identity.clone(), &bindings).unwrap();
        for mass in [None, Some(0.25)] {
            let mut changed = old.clone();
            changed.unevaluable_mass = mass;
            let source = encode_posterior_artifact(
                &changed,
                &[0.0, 1.0, 2.0, 0.0, 2.0, 4.0],
                "source-posterior",
                "2.2.0",
            )
            .unwrap();
            assert_eq!(convert_legacy_posterior(&source, identity.clone(), &bindings).err(),
                Some(IoError::Convert("legacy posterior with failed fit or unresolved structural mass cannot be converted".into())),
                "legacy_admission_unevaluable_guard: {mass:?}");
            let mut metadata = converted.metadata().clone();
            metadata.legacy_posterior.as_mut().unwrap().unevaluable_mass = mass;
            assert_eq!(
                DistributionArtifact::new(metadata, converted.draws().to_vec()).err(),
                Some(IoError::Convert("incompatible legacy posterior receipt".into())),
                "legacy_receipt_unevaluable_guard: {mass:?}"
            );
        }
    }

    #[test]
    fn a_converted_legacy_posterior_refuses_changed_draws_bindings_or_trust() {
        let LegacyFixture { source_quantities, encoded, identity, bindings, .. } = legacy_fixture();
        let converted = convert_legacy_posterior(&encoded, identity.clone(), &bindings).unwrap();
        let converted_bytes = converted.to_bytes("converted").unwrap();

        let mut changed_draws = converted.draws().to_vec();
        changed_draws[0] = 10.0;
        assert!(DistributionArtifact::new(converted.metadata().clone(), changed_draws).is_err());
        let mut resealed = EncodedArtifact::read_from(converted_bytes.as_slice()).unwrap();
        let mut changed_bytes = resealed.sections[1].data.to_vec();
        changed_bytes[..8].copy_from_slice(&10.0_f64.to_le_bytes());
        resealed.manifest.sections[1] =
            section_descriptor(DRAW_SECTION, "application/octet-stream", &changed_bytes);
        resealed.sections[1] = SectionBytes::new(DRAW_SECTION, changed_bytes);
        let mut resealed_draws = Vec::new();
        resealed.write_to(&mut resealed_draws).unwrap();
        assert!(DistributionArtifact::from_bytes(&resealed_draws, &identity).is_err());
        let mut changed_binding = converted.metadata().clone();
        changed_binding.legacy_bindings.as_mut().unwrap()[1].source = source_quantities[0].clone();
        assert!(DistributionArtifact::new(changed_binding, converted.draws().to_vec()).is_err());
        let mut upgraded = converted.metadata().clone();
        upgraded.trust = DistributionTrust::NativeSupported;
        assert!(DistributionArtifact::new(upgraded, converted.draws().to_vec()).is_err());
    }

    #[test]
    fn legacy_conversion_refuses_partial_bindings_a_wrong_identity_unnamed_sources_and_oversize() {
        use crate::posterior::encode_posterior_artifact;

        let LegacyFixture { old, encoded, identity, bindings, .. } = legacy_fixture();
        assert!(convert_legacy_posterior(&encoded, identity.clone(), &bindings[..1]).is_err());
        let mut wrong_meaning = identity.clone();
        wrong_meaning.semantic = DistributionMeaningWire::Bootstrap;
        assert_eq!(
            convert_legacy_posterior(&encoded, wrong_meaning, &bindings).unwrap_err().reason_code(),
            Some("distribution_meaning_mismatch")
        );
        let mut wrong_source = identity.clone();
        wrong_source.source_id = "other-posterior".into();
        assert_eq!(
            convert_legacy_posterior(&encoded, wrong_source, &bindings).unwrap_err().reason_code(),
            Some("quantity_semantics_mismatch")
        );
        let mut unnamed = old;
        unnamed.quantities[0] = PosteriorQuantityWire::Coefficient { index: 0, name: None };
        let unnamed_source = encode_posterior_artifact(
            &unnamed,
            &[0.0, 1.0, 2.0, 0.0, 2.0, 4.0],
            "source-posterior",
            "2.2.0",
        )
        .unwrap();
        assert_eq!(
            convert_legacy_posterior(&unnamed_source, identity.clone(), &bindings)
                .unwrap_err()
                .reason_code(),
            Some("distribution_meaning_mismatch")
        );
        let mut oversized = encoded;
        oversized.sections[1].data = std::sync::Arc::from(vec![0u8; 4096]);
        assert_eq!(
            convert_legacy_posterior_within(&oversized, identity, &bindings, 1024).unwrap_err(),
            IoError::TooLarge
        );
    }

    #[test]
    fn the_shared_trust_spelling_reads_as_the_stored_level_and_only_the_stored_one_is_written() {
        let read: DistributionTrust = serde_json::from_str("\"externally_attested\"").unwrap();
        assert_eq!(read, DistributionTrust::ExternalAttested);
        assert_eq!(serde_json::to_string(&read).unwrap(), "\"external_attested\"");
        assert!(serde_json::from_str::<DistributionTrust>("\"native\"").is_err());
    }

    #[test]
    fn a_small_memory_limit_refuses_the_context_reader() {
        let original = fixture(DrawAlignment::Joint);
        let ctx =
            antecedent_core::ExecutionContext::production_default(0).with_memory_limit(Some(1024));
        let bytes = vec![0u8; 4096];
        assert!(
            DistributionArtifact::from_bytes_in(&bytes, &original.metadata.identity, &ctx).is_err()
        );
    }

    #[test]
    fn caller_intake_limits_refuse_what_the_defaults_admit() {
        let original = fixture(DrawAlignment::Joint);
        let identity = original.metadata.identity.clone();
        let defaults = DistributionIntakeLimits::default();
        let bytes = original.to_bytes_within("limits", &defaults).unwrap();
        assert!(DistributionArtifact::from_bytes_within(&bytes, &identity, &defaults).is_ok());
        for tight in [
            DistributionIntakeLimits { max_draws: 1, ..defaults },
            DistributionIntakeLimits { max_coordinates: 1, ..defaults },
        ] {
            assert!(DistributionArtifact::from_bytes_within(&bytes, &identity, &tight).is_err());
            assert!(original.to_bytes_within("limits", &tight).is_err());
            assert!(
                DistributionArtifact::new_within(
                    original.metadata.clone(),
                    original.draws.clone(),
                    &tight
                )
                .is_err()
            );
        }
        let small = DistributionIntakeLimits { max_bytes: bytes.len() - 1, ..defaults };
        assert!(DistributionArtifact::from_bytes_within(&bytes, &identity, &small).is_err());
        assert!(original.to_bytes_within("limits", &small).is_err());
        let cells = DistributionIntakeLimits { max_bytes: 8, ..defaults };
        assert!(
            DistributionArtifact::new_within(
                original.metadata.clone(),
                original.draws.clone(),
                &cells
            )
            .is_err()
        );
    }

    #[test]
    fn distribution_artifact_expecting_binds_the_retained_bytes() {
        use crate::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};
        let original = fixture(DrawAlignment::Joint);
        let identity = original.metadata.identity.clone();
        let bytes = original.to_bytes("retained-fixture").unwrap();
        let retained = RetainedArtifactIdentity::of_bytes(&bytes);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        let limits = DistributionIntakeLimits::default();
        let bound =
            DistributionArtifact::from_bytes_expecting(&bytes, &identity, &retained).unwrap();
        assert_eq!(bound.metadata(), original.metadata());
        assert_eq!(bound.draws(), original.draws());
        let within = DistributionArtifact::from_bytes_within_expecting(
            &bytes, &identity, &limits, &retained,
        )
        .unwrap();
        assert_eq!(within.metadata(), original.metadata());
        for refused in [
            DistributionArtifact::from_bytes_expecting(&bytes, &identity, &other).err(),
            DistributionArtifact::from_bytes_within_expecting(&bytes, &identity, &limits, &other)
                .err(),
        ] {
            let refused = format!("{refused:?}");
            assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
        }
    }

    #[test]
    fn distribution_artifact_expecting_binds_the_retained_bytes_with_a_context_refuses_other_bytes()
    {
        use crate::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};
        let original = fixture(DrawAlignment::Joint);
        let identity = original.metadata.identity.clone();
        let bytes = original.to_bytes("retained-fixture").unwrap();
        let _retained = RetainedArtifactIdentity::of_bytes(&bytes);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        let ctx = antecedent_core::ExecutionContext::production_default(0);
        let refused =
            DistributionArtifact::from_bytes_expecting_in(&bytes, &identity, &other, &ctx)
                .err()
                .map(|error| format!("{error:?}"));
        let refused = refused.expect("other bytes are refused");
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }
}
