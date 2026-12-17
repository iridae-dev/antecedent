//! Wire types and encode/decode for columnar posterior artifacts .
//!
//! Draws live in an Arrow-IPC (or raw f64 LE) numerical section; metadata is CBOR.
//! Internal Rust structs are never serialized directly.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use serde::{Deserialize, Serialize};

use crate::container::{ArtifactManifest, EncodedArtifact, SectionBytes, section_descriptor};
use crate::convert::{from_cbor, to_cbor};

use crate::error::IoError;
use crate::replay_tolerance::{ReplayNonFinite, ReplayScale, ReplayTolerance};
use crate::wire::{ArtifactKind, ProvenanceWire, SemanticVersion};

/// Scoped format for posteriors that report nonzero unevaluable mass.
pub const UNEVALUABLE_MASS_FORMAT: crate::wire::FormatVersion =
    crate::wire::FormatVersion { major: 0, minor: 6 };

const LEGACY_META: &str = "posterior.meta";
const EXTENDED_META: &str = "posterior.meta.v2";
const DRAWS: &str = "posterior.draws";

// A distinct section also protects old direct decoders that bypass migration.
fn metadata_section(manifest: &ArtifactManifest) -> Result<&'static str, IoError> {
    check_posterior_format(manifest)?;
    let (selected, other) = if manifest.format_version == UNEVALUABLE_MASS_FORMAT {
        (EXTENDED_META, LEGACY_META)
    } else {
        (LEGACY_META, EXTENDED_META)
    };
    if manifest.sections.iter().any(|d| d.id == other) {
        return Err(IoError::Convert("posterior metadata contradicts its format".into()));
    }
    Ok(selected)
}

fn check_posterior_format(manifest: &ArtifactManifest) -> Result<(), IoError> {
    let version = manifest.format_version;
    let minimum = manifest.minimum_reader_version;
    if version == UNEVALUABLE_MASS_FORMAT
        && minimum == version
        && manifest.artifact_kind == ArtifactKind::CausalPosterior
    {
        return Ok(());
    }
    if !crate::migrate::is_supported_source(version)
        || (minimum.major, minimum.minor)
            > (crate::migrate::STABLE_FORMAT.major, crate::migrate::STABLE_FORMAT.minor)
    {
        return Err(IoError::UnsupportedFormat { major: version.major, minor: version.minor });
    }
    Ok(())
}

fn check_mass_format(
    meta: &CausalPosteriorWire,
    manifest: &ArtifactManifest,
) -> Result<(), IoError> {
    if meta.unevaluable_mass.is_some_and(|mass| mass != 0.0)
        != (manifest.format_version == UNEVALUABLE_MASS_FORMAT)
    {
        return Err(IoError::Convert(
            "posterior format 0.6 requires and preserves nonzero unevaluable mass".into(),
        ));
    }
    Ok(())
}

/// Quantity kind on the wire.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PosteriorQuantityWire {
    /// Coefficient index.
    Coefficient {
        /// Index.
        index: u32,
        /// Optional name.
        name: Option<String>,
    },
    /// Residual variance.
    ResidualVariance,
    /// Named effect.
    Effect {
        /// Name.
        name: String,
    },
    /// Named scalar.
    Scalar {
        /// Name.
        name: String,
    },
}

/// CBOR metadata for a posterior artifact.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct CausalPosteriorWire {
    /// Schema quantities in column order.
    pub quantities: Vec<PosteriorQuantityWire>,
    /// Number of draws.
    pub n_draws: u32,
    /// Per-quantity mean.
    pub mean: Vec<f64>,
    /// Per-quantity SD.
    pub sd: Vec<f64>,
    /// 2.5% quantile.
    pub q025: Vec<f64>,
    /// 97.5% quantile.
    pub q975: Vec<f64>,
    /// Identification status tag.
    pub identification: String,
    /// Unidentified graph mass retained.
    pub unidentified_mass: f64,
    /// Failed graph mass, or absent when a historical artifact did not report it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unevaluable_mass: Option<f64>,
    /// Identified graph mass a latency tier left out of the envelope subsample
    /// (never evaluated; not unidentified). Omitted when zero; artifacts written
    /// before this field decode as zero.
    #[serde(default, skip_serializing_if = "is_zero_mass")]
    pub subsampled_out_mass: f64,
    /// Backend id.
    pub backend_id: String,
    /// Whether Laplace/conjugate reported convergence.
    pub converged: bool,
    /// Hessian condition (NaN if analytic).
    pub hessian_condition: f64,
    /// Draw encoding: `f64_le_colmajor` in section `posterior.draws`.
    pub draws_encoding: String,
    /// Source treatment contrast `active − control`, when the posterior is an
    /// identity-link effect. Used by effect-functional hydrate (`ATE / Δ`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub treatment_contrast: Option<f64>,
    /// How the columns the fit read were prepared, when the estimator recorded a receipt.
    /// A physical fact about the run, so it takes no part in any identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preparation: Option<PosteriorPreparationWire>,
}

impl CausalPosteriorWire {
    /// Whether the posterior reports zero mass outside the evaluated mixture.
    /// This does not establish convergence, identification or authority to reuse draws.
    #[must_use]
    pub fn has_complete_mass(&self) -> bool {
        self.unidentified_mass == 0.0
            && self.unevaluable_mass == Some(0.0)
            && self.subsampled_out_mass == 0.0
    }
}

/// Preparation receipt summary recorded on a posterior.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PosteriorPreparationWire {
    /// Stable name of the preparation backend.
    pub backend: String,
    /// Stable name of the end-to-end route bound.
    pub route_bound: String,
    /// Rows the estimator read; absent when it was handed a scan.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows_admitted: Option<u64>,
    /// Lower-case hex digest of the preparation plan.
    pub receipt_digest: String,
    /// Payload bytes the preparation admitted; absent when the writer recorded none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub admitted_bytes: Option<u64>,
    /// Byte budget the payload was compared with; absent when none was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_bytes: Option<u64>,
    /// What the estimator was given (`finite`, `materialized_from_scan`, `scan`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delivery: Option<String>,
}

#[allow(clippy::trivially_copy_pass_by_ref, reason = "serde's skip_serializing_if passes `&T`")]
fn is_zero_mass(mass: &f64) -> bool {
    *mass == 0.0
}

/// Validate a posterior's summary metadata and, when supplied, its stored draws.
///
/// # Errors
/// Returns an error when the metadata or draws violate the posterior wire contract.
pub fn validate_posterior_meta(
    meta: &CausalPosteriorWire,
    draws: Option<&[f64]>,
) -> Result<(), IoError> {
    let quantities = meta.quantities.len();
    if quantities == 0
        || meta.mean.len() != quantities
        || meta.sd.len() != quantities
        || meta.q025.len() != quantities
        || meta.q975.len() != quantities
    {
        return Err(IoError::Convert(
            "posterior summaries must match a non-empty quantity schema".into(),
        ));
    }
    if meta
        .mean
        .iter()
        .chain(&meta.sd)
        .chain(&meta.q025)
        .chain(&meta.q975)
        .any(|value| !value.is_finite())
        || meta.sd.iter().any(|value| *value < 0.0)
        || meta.q025.iter().zip(&meta.q975).any(|(lower, upper)| lower > upper)
    {
        return Err(IoError::Convert(
            "posterior summaries must be finite with non-negative SD and ordered quantiles".into(),
        ));
    }
    if !meta.unidentified_mass.is_finite() || !(0.0..=1.0).contains(&meta.unidentified_mass) {
        return Err(IoError::Convert("posterior unidentified mass must lie in [0,1]".into()));
    }
    if !meta.subsampled_out_mass.is_finite()
        || !(0.0..=1.0).contains(&meta.subsampled_out_mass)
        || meta.unidentified_mass + meta.subsampled_out_mass > 1.0 + 1e-9
    {
        return Err(IoError::Convert(
            "posterior subsampled-out mass must lie in [0,1] and not exceed the mass left \
             after unidentified mass"
                .into(),
        ));
    }
    if meta.unevaluable_mass.is_some_and(|mass| {
        !mass.is_finite()
            || !(0.0..=1.0).contains(&mass)
            || meta.unidentified_mass + meta.subsampled_out_mass + mass > 1.0 + 1e-9
    }) {
        return Err(IoError::Convert("posterior unevaluable mass must lie in [0,1] and the reported masses must sum to at most one".into()));
    }
    if meta.backend_id.trim().is_empty() || meta.n_draws == 0 {
        return Err(IoError::Convert(
            "posterior backend id must be non-blank and draw count must be positive".into(),
        ));
    }
    if crate::analysis_wire::identification_status_from_any(&meta.identification).is_none() {
        return Err(IoError::Convert(format!(
            "unknown posterior identification status `{}`",
            meta.identification
        )));
    }
    if !matches!(meta.draws_encoding.as_str(), "none" | "f64_le_colmajor") {
        return Err(IoError::Convert(format!(
            "unknown posterior draws encoding `{}`",
            meta.draws_encoding
        )));
    }
    if let Some(draws) = draws {
        validate_draw_count(meta, draws.len())?;
        if !draws.is_empty() {
            let mut scratch = Vec::with_capacity(meta.n_draws as usize);
            for (quantity, column) in draws.chunks_exact(meta.n_draws as usize).enumerate() {
                scratch.clear();
                scratch.extend_from_slice(column);
                validate_draw_column(meta, quantity, &mut scratch)?;
            }
        }
    }
    Ok(())
}

fn validate_draw_count(meta: &CausalPosteriorWire, count: usize) -> Result<(), IoError> {
    let expected = if meta.draws_encoding == "none" {
        0
    } else {
        usize::try_from(meta.n_draws)
            .ok()
            .and_then(|count| count.checked_mul(meta.quantities.len()))
            .ok_or(IoError::TooLarge)?
    };
    if count != expected {
        return Err(IoError::Convert(format!(
            "posterior draws length {count} != expected {expected}"
        )));
    }
    Ok(())
}

/// Verify one draw column with the summary kernels used by the producer, with a relative
/// tolerance of 1e-9. The column is scratch space for sorting the quantiles.
fn validate_draw_column(
    meta: &CausalPosteriorWire,
    quantity: usize,
    column: &mut [f64],
) -> Result<(), IoError> {
    use antecedent_kernels::{PosteriorReduceOp, quantile_type7_sorted, reduce_posterior_draws};
    const SUMMARY: ReplayTolerance =
        ReplayTolerance::new(1e-9, ReplayScale::LargerOrOne, ReplayNonFinite::Refuse);

    if column.iter().any(|value| !value.is_finite()) {
        return Err(IoError::Convert("posterior draws must be finite".into()));
    }
    let policy = antecedent_core::KernelPolicy::default_policy();
    let mean = reduce_posterior_draws(column, PosteriorReduceOp::Mean, &policy).unwrap_or(f64::NAN);
    let sd = reduce_posterior_draws(column, PosteriorReduceOp::Std, &policy).unwrap_or(f64::NAN);
    column.sort_by(f64::total_cmp);
    let agrees = |lower, upper| {
        SUMMARY.close(meta.q025[quantity], lower) && SUMMARY.close(meta.q975[quantity], upper)
    };
    // A Laplace posterior can publish the exchangeable-rank interval below its measured
    // draw count. Both accepted intervals are computed from the same stored draws.
    let interval =
        agrees(quantile_type7_sorted(column, 0.025), quantile_type7_sorted(column, 0.975)) || {
            let (lower, upper) = antecedent_stats::equal_tail_interval_sorted(
                column,
                0.95,
                antecedent_stats::QuantileRule::ExchangeableRank,
            );
            agrees(lower, upper)
        };
    if !interval
        || !SUMMARY.close(meta.mean[quantity], mean)
        || !SUMMARY.close(meta.sd[quantity], sd)
    {
        return Err(IoError::Convert(format!(
            "posterior summaries for quantity {quantity} disagree with the embedded draws"
        )));
    }
    Ok(())
}

/// Check draw bytes that have already been read.
///
/// Callers hash the on-wire bytes and accept a declared `uncompressed_size` only when it
/// equals this logical length. Means, deviations and quantiles are recomputed with the same
/// kernels as full numerical decoding. Summary-only artifacts (`draws_encoding = "none"`)
/// carry an empty, checksummed draw section and no draw-derived claims to recompute.
fn validate_draw_bytes(meta: &CausalPosteriorWire, draw_bytes: &[u8]) -> Result<(), IoError> {
    if !draw_bytes.len().is_multiple_of(size_of::<f64>()) {
        return Err(IoError::Convert("posterior.draws not multiple of 8".into()));
    }
    let count = draw_bytes.len() / size_of::<f64>();
    validate_draw_count(meta, count)?;
    if count == 0 {
        return Ok(());
    }
    let rows = meta.n_draws as usize;
    let width = rows.checked_mul(size_of::<f64>()).ok_or(IoError::TooLarge)?;
    let mut scratch = Vec::with_capacity(rows);
    for (quantity, column) in draw_bytes.chunks_exact(width).enumerate() {
        scratch.clear();
        scratch.extend(column.as_chunks::<8>().0.iter().copied().map(f64::from_le_bytes));
        validate_draw_column(meta, quantity, &mut scratch)?;
    }
    Ok(())
}

fn draw_uncompressed_size(manifest: &ArtifactManifest) -> Result<usize, IoError> {
    let declared = manifest
        .sections
        .iter()
        .find(|section| section.id == DRAWS)
        .ok_or_else(|| IoError::Convert("missing posterior.draws".into()))?
        .uncompressed_size;
    usize::try_from(declared).map_err(|_| IoError::TooLarge)
}

fn require_draw_length(declared: usize, actual: usize) -> Result<(), IoError> {
    if actual != declared {
        return Err(IoError::ManifestMismatch {
            message: "posterior.draws length disagrees with the descriptor",
        });
    }
    Ok(())
}

/// Read `posterior.draws`, verify its on-wire checksum and framed length, and refuse metadata
/// whose summaries disagree with those bytes.
fn admit_verified_draws<R: std::io::Read + std::io::Seek>(
    reader: &mut crate::reader::ArtifactReader<R>,
    meta: &CausalPosteriorWire,
) -> Result<(), IoError> {
    let declared = draw_uncompressed_size(reader.manifest())?;
    let access = reader.load_section(DRAWS)?;
    let bytes = access.as_bytes();
    require_draw_length(declared, bytes.len())?;
    validate_draw_bytes(meta, bytes)
}

/// Encode a posterior artifact (CBOR meta + little-endian f64 column-major draws).
///
/// # Errors
///
/// CBOR / IO failures.
pub fn encode_posterior_artifact(
    meta: &CausalPosteriorWire,
    draws_colmajor: &[f64],
    artifact_id: &str,
    library_version: &str,
) -> Result<EncodedArtifact, IoError> {
    validate_posterior_meta(meta, Some(draws_colmajor))?;
    let summary_only = meta.draws_encoding == "none";
    if summary_only {
        if !draws_colmajor.is_empty() {
            return Err(IoError::Convert(
                "summary posterior encoding expects empty draws payload".into(),
            ));
        }
    } else {
        let expected = meta.n_draws as usize * meta.quantities.len();
        if draws_colmajor.len() != expected {
            return Err(IoError::Convert(format!(
                "draws length {} != n_draws*n_quantities {}",
                draws_colmajor.len(),
                expected
            )));
        }
    }
    let meta_bytes = to_cbor(meta)?;
    let draw_bytes = crate::artifact_codec::f64s_to_le_bytes(draws_colmajor);
    let extended = meta.unevaluable_mass.is_some_and(|mass| mass != 0.0);
    let section = if extended { EXTENDED_META } else { LEGACY_META };
    let meta_desc = section_descriptor(section, "application/cbor", &meta_bytes);
    let draw_desc = section_descriptor("posterior.draws", "application/octet-stream", &draw_bytes);
    let format = if extended { UNEVALUABLE_MASS_FORMAT } else { crate::migrate::STABLE_FORMAT };
    Ok(EncodedArtifact {
        manifest: ArtifactManifest {
            format_version: format,
            minimum_reader_version: format,
            artifact_kind: ArtifactKind::CausalPosterior,
            library_version: SemanticVersion::from_crate_version(library_version)?,
            artifact_id: artifact_id.into(),
            sections: vec![meta_desc, draw_desc],
            provenance: ProvenanceWire { note: "causal_posterior".into() },
        },
        sections: vec![
            SectionBytes::new(section, meta_bytes),
            SectionBytes::new("posterior.draws", draw_bytes),
        ],
    })
}

/// Decode a posterior artifact into metadata + column-major draws.
///
/// # Errors
///
/// Missing sections or format errors.
pub fn decode_posterior_artifact(
    artifact: &EncodedArtifact,
) -> Result<(CausalPosteriorWire, Vec<f64>), IoError> {
    let (meta, draw_bytes) = posterior_sections(artifact)?;
    let draws = crate::artifact_codec::f64s_from_le_bytes(draw_bytes);
    validate_posterior_meta(&meta, Some(&draws))?;
    Ok((meta, draws))
}

fn posterior_sections(artifact: &EncodedArtifact) -> Result<(CausalPosteriorWire, &[u8]), IoError> {
    require_posterior_kind(&artifact.manifest.artifact_kind)?;
    let section = |id| {
        artifact
            .sections
            .iter()
            .find(|section| section.id == id)
            .ok_or_else(|| IoError::Convert(format!("missing {id}")))
    };
    let id = metadata_section(&artifact.manifest)?;
    let meta = decode_posterior_meta(&section(id)?.data)?;
    check_mass_format(&meta, &artifact.manifest)?;
    let draws = section("posterior.draws")?.data.as_ref();
    if !draws.len().is_multiple_of(size_of::<f64>()) {
        return Err(IoError::Convert("posterior.draws not multiple of 8".into()));
    }
    Ok((meta, draws))
}

/// Validate the body and summaries without materializing a float64 draw matrix.
pub(crate) fn validate_causal_posterior_bytes(bytes: &[u8]) -> Result<(), IoError> {
    let artifact = crate::migrate::read_and_migrate(bytes)?;
    let (meta, draws) = posterior_sections(&artifact)?;
    validate_draw_bytes(&meta, draws)
}

/// Decode posterior metadata from a seekable artifact.
///
/// The draw section is read, checksummed, and checked against the metadata. The draws
/// themselves are not returned.
///
/// # Errors
///
/// Missing `posterior.meta` or `posterior.draws`, wrong kind, a draw checksum or length
/// mismatch, summaries that disagree with the draws, or IO/framing failures.
pub fn decode_posterior_meta_from_seek<R: std::io::Read + std::io::Seek>(
    r: R,
) -> Result<CausalPosteriorWire, IoError> {
    let mut reader = crate::reader::ArtifactReader::open_seek(r)?;
    load_posterior_meta(&mut reader)
}

fn load_posterior_meta<R: std::io::Read + std::io::Seek>(
    reader: &mut crate::reader::ArtifactReader<R>,
) -> Result<CausalPosteriorWire, IoError> {
    require_posterior_kind(&reader.manifest().artifact_kind)?;
    let id = metadata_section(reader.manifest())?;
    let meta = {
        let access = reader.load_section(id)?;
        decode_posterior_meta(access.as_bytes())?
    };
    check_mass_format(&meta, reader.manifest())?;
    admit_verified_draws(reader, &meta)?;
    Ok(meta)
}

fn check_section_extent(
    index: &[crate::reader::SectionIndexEntry],
    len: u64,
) -> Result<(), IoError> {
    if let Some(section) = index.last()
        && section
            .file_offset
            .checked_add(u64::from(section.on_wire_len))
            .is_none_or(|end| end > len)
    {
        return Err(IoError::io("artifact ends inside a declared section"));
    }
    Ok(())
}

fn require_posterior_kind(kind: &ArtifactKind) -> Result<(), IoError> {
    if *kind != ArtifactKind::CausalPosterior {
        return Err(IoError::Convert(format!("expected CausalPosterior, got {kind:?}")));
    }
    Ok(())
}

fn decode_posterior_meta(bytes: &[u8]) -> Result<CausalPosteriorWire, IoError> {
    let meta = from_cbor(bytes)?;
    validate_posterior_meta(&meta, None)?;
    Ok(meta)
}

/// Decode posterior metadata from a file path.
///
/// The draw section is read and verified; it is not returned.
///
/// # Errors
///
/// Same as [`decode_posterior_meta_from_seek`].
pub fn decode_posterior_meta_from_path(
    path: impl AsRef<std::path::Path>,
) -> Result<CausalPosteriorWire, IoError> {
    let file = std::fs::File::open(path).map_err(IoError::from)?;
    let len = file.metadata().map_err(IoError::from)?.len();
    let mut reader = crate::reader::ArtifactReader::open_seek(file)?;
    check_section_extent(reader.index(), len)?;
    load_posterior_meta(&mut reader)
}

/// As [`decode_posterior_meta_from_seek`], admitting only the artifact the consumer retained.
///
/// The bytes from the current position of `r` are copied under the container limits and bound
/// to `retained`. The draw section is verified; it is not returned.
///
/// # Errors
///
/// As [`decode_posterior_meta_from_seek`], and `external_binding_mismatch` when the bytes are
/// not the retained artifact.
pub fn decode_posterior_meta_from_seek_expecting<R: std::io::Read + std::io::Seek>(
    r: R,
    retained: &crate::retained_artifact::RetainedArtifactIdentity,
) -> Result<CausalPosteriorWire, IoError> {
    let bytes = crate::reader::read_bounded_artifact_input(
        r,
        &crate::container::ContainerLimits::untrusted(),
    )?;
    crate::retained_artifact::bind_retained_artifact(&bytes, retained)?;
    read_selective_posterior_meta(bytes.as_slice())
}

/// As [`decode_posterior_meta_from_path`], admitting only the artifact the consumer retained.
///
/// The whole file is bounded and bound to `retained` before metadata decoding.
///
/// # Errors
///
/// As [`decode_posterior_meta_from_path`], and `external_binding_mismatch` when the bytes are
/// not the retained artifact.
pub fn decode_posterior_meta_from_path_expecting(
    path: impl AsRef<std::path::Path>,
    retained: &crate::retained_artifact::RetainedArtifactIdentity,
) -> Result<CausalPosteriorWire, IoError> {
    let file = std::fs::File::open(path).map_err(IoError::from)?;
    decode_posterior_meta_from_seek_expecting(file, retained)
}

/// Read and validate posterior metadata from retained bytes.
///
/// The draw section's checksum, framed length and summary claims are verified from the
/// bytes that were hashed. The draws are not returned. A declared `uncompressed_size` is
/// not used as the draw count unless it equals that verified length.
///
/// # Errors
///
/// Invalid container, unsupported format, a metadata or draw checksum failure, a draw
/// length that disagrees with the descriptor, summaries that disagree with the draws,
/// or invalid metadata.
pub fn decode_posterior_meta_from_bytes(bytes: &[u8]) -> Result<CausalPosteriorWire, IoError> {
    let mut reader = crate::reader::ArtifactReader::open_seek(std::io::Cursor::new(bytes))?;
    check_section_extent(reader.index(), bytes.len() as u64)?;
    load_posterior_meta(&mut reader)
}

/// As [`decode_posterior_meta_from_bytes`], admitting only the artifact the consumer retained.
///
/// # Errors
///
/// As [`decode_posterior_meta_from_bytes`], and `external_binding_mismatch` when the bytes
/// differ from the retained artifact.
pub fn decode_posterior_meta_from_bytes_expecting(
    bytes: &[u8],
    retained: &crate::retained_artifact::RetainedArtifactIdentity,
) -> Result<CausalPosteriorWire, IoError> {
    crate::retained_artifact::load_expecting(bytes, retained, decode_posterior_meta_from_bytes)
}

fn read_selective_posterior_meta(r: impl std::io::Read) -> Result<CausalPosteriorWire, IoError> {
    let mut artifact = EncodedArtifact::read_selective(
        r,
        &std::collections::HashSet::from([LEGACY_META, EXTENDED_META, DRAWS]),
    )?;
    let id = metadata_section(&artifact.manifest)?;
    // Share the verified draw bytes (no second copy) before migration drops the section.
    // `read_selective` has already hashed those on-wire bytes and checked the framed length.
    let declared = draw_uncompressed_size(&artifact.manifest)?;
    let draw_bytes = artifact
        .sections
        .iter()
        .find(|section| section.id == DRAWS)
        .ok_or_else(|| IoError::Convert("missing posterior.draws".into()))?
        .data
        .clone();
    require_draw_length(declared, draw_bytes.len())?;
    // Migration only needs the metadata section. Posterior metadata has no v0.1 schema
    // section to upgrade.
    artifact.manifest.sections.retain(|section| section.id == id);
    artifact.sections.retain(|section| section.id == id);
    let artifact = crate::migrate::migrate_artifact(artifact)?;
    require_posterior_kind(&artifact.manifest.artifact_kind)?;
    let section = artifact
        .sections
        .iter()
        .find(|section| section.id == id)
        .ok_or_else(|| IoError::Convert("missing posterior.meta".into()))?;
    let meta = decode_posterior_meta(&section.data)?;
    check_mass_format(&meta, &artifact.manifest)?;
    validate_draw_bytes(&meta, &draw_bytes)?;
    Ok(meta)
}

/// Decode posterior wire metadata + draws (Python / tooling consumers).
///
/// Summary artifacts return an empty draws vector.
///
/// # Errors
///
/// IO failures.
pub fn decode_causal_posterior_bytes(
    bytes: &[u8],
) -> Result<(CausalPosteriorWire, Vec<f64>), IoError> {
    let artifact = crate::migrate::read_and_migrate(bytes)?;
    decode_posterior_artifact(&artifact)
}

/// As [`decode_causal_posterior_bytes`], admitting only the artifact the consumer retained.
///
/// The bytes bind to `retained`
/// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
///
/// # Errors
///
/// As [`decode_causal_posterior_bytes`], and `external_binding_mismatch` when the bytes are not the
/// retained artifact.
pub fn decode_causal_posterior_bytes_expecting(
    bytes: &[u8],
    retained: &crate::retained_artifact::RetainedArtifactIdentity,
) -> Result<(CausalPosteriorWire, Vec<f64>), IoError> {
    crate::retained_artifact::load_expecting(bytes, retained, decode_causal_posterior_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_meta() -> CausalPosteriorWire {
        CausalPosteriorWire {
            quantities: vec![PosteriorQuantityWire::Effect { name: "ate".into() }],
            n_draws: 3,
            mean: vec![1.0],
            sd: vec![0.1],
            // Type-7 quantiles of the draws (0.9, 1.0, 1.1): 0.9 + 0.05 * 0.1 and 1.0 + 0.95 * 0.1.
            q025: vec![0.905],
            q975: vec![1.095],
            identification: "NonparametricallyIdentified".into(),
            unidentified_mass: 0.0,
            unevaluable_mass: None,
            subsampled_out_mass: 0.0,
            backend_id: "laplace".into(),
            converged: true,
            hessian_condition: 10.0,
            draws_encoding: "f64_le_colmajor".into(),
            treatment_contrast: None,
            preparation: None,
        }
    }

    #[test]
    #[ignore = "native posterior serialization microbenchmark"]
    fn serialization_benchmark_posterior() {
        let mut meta = valid_meta();
        meta.n_draws = 131_072;
        meta.sd[0] = 0.0;
        meta.q025[0] = 1.0;
        meta.q975[0] = 1.0;
        let draws = vec![1.0; meta.n_draws as usize];
        let save = || {
            let artifact = encode_posterior_artifact(&meta, &draws, "test-post", "0.1.0").unwrap();
            let mut bytes = Vec::new();
            artifact.write_to(&mut bytes).unwrap();
            bytes
        };
        let file = save();
        let mut samples = [0; 21];
        for elapsed in &mut samples {
            let start = std::time::Instant::now();
            std::hint::black_box(save());
            *elapsed = start.elapsed().as_nanos();
        }
        samples.sort_unstable();
        println!("BENCH posterior {} {} {}", samples[10], file.len(), blake3::hash(&file));
    }

    #[test]
    fn posterior_artifact_round_trip() {
        let meta = valid_meta();
        let draws = vec![0.9, 1.0, 1.1];
        let art = encode_posterior_artifact(&meta, &draws, "test-post", "0.1.0").unwrap();
        let mut buf = Vec::new();
        art.write_to(&mut buf).unwrap();
        let decoded = EncodedArtifact::read_from(buf.as_slice()).unwrap();
        let (meta2, draws2) = decode_posterior_artifact(&decoded).unwrap();
        assert_eq!(meta2.n_draws, 3);
        assert_eq!(draws2, draws);
        assert_eq!(meta2.backend_id, "laplace");
    }

    #[test]
    fn subsampled_out_mass_is_optional_on_the_wire_and_round_trips() {
        let draws = vec![0.9, 1.0, 1.1];
        let round_trip = |meta: &CausalPosteriorWire| {
            let art = encode_posterior_artifact(meta, &draws, "subsampled", "0.1.0").unwrap();
            let mut buf = Vec::new();
            art.write_to(&mut buf).unwrap();
            decode_posterior_artifact(&EncodedArtifact::read_from(buf.as_slice()).unwrap())
                .unwrap()
                .0
        };
        // A zero share stays off the wire, so older readers and artifacts agree.
        let zero = valid_meta();
        let bytes = to_cbor(&zero).unwrap();
        let value: ciborium::Value = ciborium::from_reader(bytes.as_slice()).unwrap();
        let keys: Vec<String> = value
            .as_map()
            .unwrap()
            .iter()
            .filter_map(|(key, _)| key.as_text().map(str::to_owned))
            .collect();
        assert!(keys.iter().any(|key| key == "unidentified_mass"));
        assert!(keys.iter().all(|key| key != "subsampled_out_mass"));
        assert!(keys.iter().all(|key| key != "unevaluable_mass"));
        let historical: CausalPosteriorWire = from_cbor(&bytes).unwrap();
        assert_eq!(historical.unevaluable_mass, None);
        assert_eq!(to_cbor(&historical).unwrap(), bytes);
        assert!(round_trip(&zero).subsampled_out_mass.abs() < f64::EPSILON);

        let mut split = valid_meta();
        split.identification = "GraphDependent".into();
        split.unidentified_mass = 0.1;
        split.subsampled_out_mass = 0.4;
        split.unevaluable_mass = Some(0.2);
        let decoded = round_trip(&split);
        assert_eq!(decoded.unevaluable_mass, Some(0.2));
        assert!((decoded.subsampled_out_mass - 0.4).abs() < f64::EPSILON);
        assert!((decoded.unidentified_mass - 0.1).abs() < f64::EPSILON);

        for bad in [-0.1, 1.5, f64::NAN, 0.95] {
            let mut invalid = split.clone();
            invalid.subsampled_out_mass = bad;
            assert!(encode_posterior_artifact(&invalid, &draws, "bad", "0.1.0").is_err(), "{bad}");
        }
        for bad in [-0.1, 1.1, f64::NAN, f64::INFINITY, 0.6] {
            let mut invalid = split.clone();
            invalid.unevaluable_mass = Some(bad);
            assert!(encode_posterior_artifact(&invalid, &draws, "bad", "0.1.0").is_err());
        }
    }

    #[test]
    fn nonzero_unevaluable_mass_requires_scoped_format_on_all_readers() {
        use std::io::Cursor;
        let mut meta = valid_meta();
        meta.unevaluable_mass = Some(0.2);
        let artifact = encode_posterior_artifact(&meta, &[0.9, 1.0, 1.1], "mass", "0.1.0").unwrap();
        assert!(artifact.sections.iter().all(|section| section.id != LEGACY_META));
        assert_eq!(artifact.manifest.format_version, UNEVALUABLE_MASS_FORMAT);
        assert_eq!(artifact.manifest.minimum_reader_version, UNEVALUABLE_MASS_FORMAT);
        let mut bytes = Vec::new();
        artifact.write_to(&mut bytes).unwrap();
        assert_eq!(decode_causal_posterior_bytes(&bytes).unwrap().0.unevaluable_mass, Some(0.2));
        assert_eq!(decode_posterior_meta_from_bytes(&bytes).unwrap().unevaluable_mass, Some(0.2));
        assert_eq!(
            decode_posterior_meta_from_seek(Cursor::new(&bytes)).unwrap().unevaluable_mass,
            Some(0.2)
        );
        let retained = crate::retained_artifact::RetainedArtifactIdentity::of_bytes(&bytes);
        let other = crate::retained_artifact::RetainedArtifactIdentity::of_bytes(b"other");
        assert_eq!(
            decode_posterior_meta_from_seek_expecting(Cursor::new(&bytes), &retained)
                .unwrap()
                .unevaluable_mass,
            Some(0.2)
        );
        assert!(decode_posterior_meta_from_seek_expecting(Cursor::new(&bytes), &other).is_err());
        let path = std::env::temp_dir()
            .join(format!("antecedent-posterior-mass-{}.bin", std::process::id()));
        {
            use std::io::Write as _;
            std::fs::File::create_new(&path).unwrap().write_all(&bytes).unwrap();
        }
        assert_eq!(decode_posterior_meta_from_path(&path).unwrap().unevaluable_mass, Some(0.2));
        assert_eq!(
            decode_posterior_meta_from_path_expecting(&path, &retained).unwrap().unevaluable_mass,
            Some(0.2)
        );
        assert!(decode_posterior_meta_from_path_expecting(&path, &other).is_err());
        let _ = std::fs::remove_file(path);
        for bad_kind in [true, false] {
            let mut invalid = artifact.clone();
            if bad_kind {
                invalid.manifest.artifact_kind = ArtifactKind::ModelBundle;
            } else {
                invalid.manifest.minimum_reader_version = crate::migrate::STABLE_FORMAT;
            }
            let mut bytes = Vec::new();
            invalid.write_to(&mut bytes).unwrap();
            assert!(decode_causal_posterior_bytes(&bytes).is_err());
            assert!(decode_posterior_meta_from_bytes(&bytes).is_err());
            assert!(decode_posterior_meta_from_seek(Cursor::new(&bytes)).is_err());
        }
        let mut downgraded = artifact;
        downgraded.manifest.format_version = crate::migrate::STABLE_FORMAT;
        downgraded.manifest.minimum_reader_version = crate::migrate::STABLE_FORMAT;
        let mut bytes = Vec::new();
        downgraded.write_to(&mut bytes).unwrap();
        assert!(decode_causal_posterior_bytes(&bytes).is_err());
        assert!(decode_posterior_meta_from_bytes(&bytes).is_err());
        assert!(decode_posterior_meta_from_seek(Cursor::new(&bytes)).is_err());
    }

    #[test]
    fn posterior_rejects_invalid_mass_and_summary_shape() {
        let draws = vec![0.9, 1.0, 1.1];
        let mut invalid_mass = valid_meta();
        invalid_mass.unidentified_mass = 1.1;
        assert!(encode_posterior_artifact(&invalid_mass, &draws, "bad", "0.9.0").is_err());

        let mut invalid_summary = valid_meta();
        invalid_summary.q975.clear();
        assert!(encode_posterior_artifact(&invalid_summary, &draws, "bad", "0.9.0").is_err());

        let mut invalid_encoding = valid_meta();
        invalid_encoding.draws_encoding = "opaque".into();
        assert!(encode_posterior_artifact(&invalid_encoding, &draws, "bad", "0.9.0").is_err());
    }

    #[test]
    fn posterior_summaries_must_describe_the_embedded_draws() {
        // Draws (-1, 0, 1): mean 0, sample SD 1, type-7 quantiles -0.95 / 0.95.
        let draws = vec![-1.0, 0.0, 1.0];
        let mut consistent = valid_meta();
        consistent.mean = vec![0.0];
        consistent.sd = vec![1.0];
        consistent.q025 = vec![-0.95];
        consistent.q975 = vec![0.95];
        encode_posterior_artifact(&consistent, &draws, "ok", "0.1.0").unwrap();

        // Summary reader would see 5 +- 0.5 while a draw reader sees 0 +- 1.
        let mut shifted = consistent.clone();
        shifted.mean = vec![5.0];
        shifted.q025 = vec![4.5];
        shifted.q975 = vec![5.5];
        let error =
            encode_posterior_artifact(&shifted, &draws, "bad", "0.1.0").unwrap_err().to_string();
        assert!(error.contains("disagree with the embedded draws"), "{error}");

        // Quantiles, mean and SD are all exact functions of the draws: no sampling slack.
        let mut narrowed = consistent.clone();
        narrowed.q975 = vec![0.5];
        assert!(encode_posterior_artifact(&narrowed, &draws, "bad", "0.1.0").is_err());
        let mut near_mean = consistent.clone();
        near_mean.mean = vec![0.1];
        assert!(encode_posterior_artifact(&near_mean, &draws, "bad", "0.1.0").is_err());
        let mut near_sd = consistent;
        near_sd.sd = vec![1.2];
        assert!(encode_posterior_artifact(&near_sd, &draws, "bad", "0.1.0").is_err());

        // Summary-only artifacts have no draws to compare against.
        let mut summary = valid_meta();
        summary.draws_encoding = "none".into();
        summary.mean = vec![5.0];
        let summary_art = encode_posterior_artifact(&summary, &[], "summary", "0.1.0").unwrap();
        let mut summary_bytes = Vec::new();
        summary_art.write_to(&mut summary_bytes).unwrap();
        assert_eq!(decode_posterior_meta_from_bytes(&summary_bytes).unwrap().mean, vec![5.0]);
        assert!(decode_causal_posterior_bytes(&summary_bytes).unwrap().1.is_empty());
    }

    #[test]
    fn posterior_meta_expecting_binds_the_retained_bytes() {
        use crate::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};
        let art =
            encode_posterior_artifact(&valid_meta(), &[0.9, 1.0, 1.1], "retained-meta", "0.1.0")
                .unwrap();
        let mut buf = Vec::new();
        art.write_to(&mut buf).unwrap();
        let retained = RetainedArtifactIdentity::of_bytes(&buf);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        let plain = decode_posterior_meta_from_seek(std::io::Cursor::new(buf.clone())).unwrap();
        let bound =
            decode_posterior_meta_from_seek_expecting(std::io::Cursor::new(buf.clone()), &retained)
                .unwrap();
        assert_eq!(bound, plain);
        let refused =
            decode_posterior_meta_from_seek_expecting(std::io::Cursor::new(buf.clone()), &other)
                .unwrap_err();
        assert!(refused.to_string().contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");

        let prefix = b"prefix";
        let mut prefixed = prefix.to_vec();
        prefixed.extend_from_slice(&buf);
        let mut positioned = std::io::Cursor::new(prefixed);
        positioned.set_position(prefix.len() as u64);
        assert_eq!(
            decode_posterior_meta_from_seek_expecting(positioned, &retained).unwrap(),
            plain
        );

        let mut extended = buf.clone();
        extended.extend_from_slice(b"tail");
        let refused =
            decode_posterior_meta_from_seek_expecting(std::io::Cursor::new(&extended), &retained)
                .unwrap_err();
        assert!(refused.to_string().contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
        assert_eq!(decode_posterior_meta_from_bytes_expecting(&buf, &retained).unwrap(), plain);
        let refused = decode_posterior_meta_from_bytes_expecting(&extended, &retained).unwrap_err();
        assert!(refused.to_string().contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");

        let path = std::env::temp_dir()
            .join(format!("antecedent-retained-posterior-{}.bin", std::process::id()));
        std::fs::write(&path, &buf).unwrap();
        assert_eq!(decode_posterior_meta_from_path_expecting(&path, &retained).unwrap(), plain);
        let refused = decode_posterior_meta_from_path_expecting(&path, &other).unwrap_err();
        assert!(refused.to_string().contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn posterior_meta_only_skips_draws() {
        use std::io::Cursor;

        let meta = CausalPosteriorWire {
            quantities: vec![PosteriorQuantityWire::Effect { name: "ate".into() }],
            n_draws: 8192,
            mean: vec![0.5],
            sd: vec![0.0],
            q025: vec![0.5],
            q975: vec![0.5],
            identification: "NonparametricallyIdentified".into(),
            unidentified_mass: 0.0,
            unevaluable_mass: None,
            subsampled_out_mass: 0.0,
            backend_id: "laplace".into(),
            converged: true,
            hessian_condition: 1.0,
            draws_encoding: "f64_le_colmajor".into(),
            treatment_contrast: None,
            preparation: None,
        };
        let draws = vec![0.5f64; 8192];
        let art = encode_posterior_artifact(&meta, &draws, "meta-only", "0.1.0").unwrap();
        let mut buf = Vec::new();
        art.write_to(&mut buf).unwrap();
        let mut reader = crate::reader::ArtifactReader::open_seek(Cursor::new(&buf)).unwrap();
        let got = decode_posterior_meta_from_seek(Cursor::new(&buf)).unwrap();
        assert_eq!(got.n_draws, 8192);
        assert_eq!(got.backend_id, "laplace");
        assert_eq!(decode_posterior_meta_from_bytes(&buf).unwrap(), got);
        let (full_meta, full_draws) = decode_causal_posterior_bytes(&buf).unwrap();
        assert_eq!(full_meta, got);
        assert_eq!(draws, full_draws);
        validate_causal_posterior_bytes(&buf).unwrap();
        let path = std::env::temp_dir()
            .join(format!("antecedent-posterior-meta-only-{}.bin", std::process::id()));
        std::fs::write(&path, &buf).unwrap();
        assert_eq!(decode_posterior_meta_from_path(&path).unwrap(), got);
        std::fs::write(&path, &buf[..buf.len() - 1]).unwrap();
        assert!(decode_posterior_meta_from_path(&path).is_err());
        std::fs::remove_file(path).unwrap();

        // The generic reader can still load metadata alone. Posterior admission
        // (the decode above) reads `posterior.draws` and checks it.
        let _ = reader.load_section("posterior.meta").unwrap();
        let stats = reader.stats();
        let draws_bytes = (8192 * std::mem::size_of::<f64>()) as u64;
        assert_eq!(stats.sections_loaded, 1);
        assert!(
            stats.bytes_loaded < draws_bytes,
            "meta-only load read {} bytes (draws section is {draws_bytes})",
            stats.bytes_loaded
        );
        assert!(stats.sections_skipped >= 1);
    }

    fn catalog_posterior() -> (CausalPosteriorWire, EncodedArtifact, Vec<u8>) {
        let mut meta = valid_meta();
        // Complete retained mass, so a metadata-only success is Compatible.
        meta.unevaluable_mass = Some(0.0);
        let art = encode_posterior_artifact(&meta, &[0.9, 1.0, 1.1], "src", "0.1.0").unwrap();
        let mut bytes = Vec::new();
        art.write_to(&mut bytes).unwrap();
        (meta, art, bytes)
    }

    fn catalog_report(
        bytes: &[u8],
        path: Option<&std::path::Path>,
    ) -> crate::prior_bank::CompatibilityReport {
        use crate::prior_bank::{
            DesignVariableRole, DesignVariableSummary, EstimandFingerprint, PriorCatalog,
            PriorSourceMeta, PriorSourceRef, TargetDesign,
        };
        let estimand = EstimandFingerprint::new("ate", "t", "y");
        let meta = PriorSourceMeta::new("src", estimand.clone(), "NonparametricallyIdentified")
            .with_design(vec![
                DesignVariableSummary::new("t", DesignVariableRole::Treatment),
                DesignVariableSummary::new("y", DesignVariableRole::Outcome),
            ]);
        let source = match path {
            Some(path) => PriorSourceRef::with_path(meta, path),
            None => PriorSourceRef::with_bytes(meta, bytes.to_vec()),
        };
        let catalog = PriorCatalog::from_sources(vec![source]);
        catalog.filter_compatible(&TargetDesign::new(estimand, ["t", "y"])).remove(0)
    }

    fn write_container(manifest: &ArtifactManifest, payloads: &[&[u8]]) -> Vec<u8> {
        let manifest_bytes = to_cbor(manifest).unwrap();
        let mut out = Vec::new();
        out.extend_from_slice(crate::container::MAGIC);
        out.extend_from_slice(&crate::container::CONTAINER_VERSION.to_le_bytes());
        out.extend_from_slice(&u32::try_from(manifest_bytes.len()).unwrap().to_le_bytes());
        out.extend_from_slice(&manifest_bytes);
        for payload in payloads {
            out.extend_from_slice(&u32::try_from(payload.len()).unwrap().to_le_bytes());
            out.extend_from_slice(payload);
        }
        out
    }

    /// Every metadata-only entry `PriorCatalog` can reach, plus the other public
    /// metadata decoders, must refuse. Full numerical decoding refuses too.
    fn assert_admission_refuses(label: &str, bytes: &[u8]) {
        use std::io::Cursor;

        use crate::prior_bank::CompatibilityReport;
        use crate::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};

        let refuse = |result: Result<CausalPosteriorWire, IoError>| {
            let err = result.unwrap_err();
            assert!(!err.to_string().contains(RETAINED_ARTIFACT_REFUSAL), "{label}: {err}");
        };
        refuse(decode_posterior_meta_from_bytes(bytes));
        refuse(decode_posterior_meta_from_seek(Cursor::new(bytes)));
        let retained = RetainedArtifactIdentity::of_bytes(bytes);
        refuse(decode_posterior_meta_from_bytes_expecting(bytes, &retained));
        refuse(decode_posterior_meta_from_seek_expecting(Cursor::new(bytes.to_vec()), &retained));
        assert!(decode_causal_posterior_bytes(bytes).is_err(), "{label}");
        let path = std::env::temp_dir()
            .join(format!("antecedent-posterior-admit-{label}-{}.bin", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        refuse(decode_posterior_meta_from_path(&path));
        refuse(decode_posterior_meta_from_path_expecting(&path, &retained));
        for report in [catalog_report(bytes, None), catalog_report(bytes, Some(&path))] {
            assert!(
                !matches!(report, CompatibilityReport::Compatible { .. }),
                "{label}: {report:?}"
            );
            assert!(!report.is_usable(), "{label}: {report:?}");
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn posterior_meta_refuses_checksum_corrupt_draws() {
        let (_meta, _art, mut bytes) = catalog_posterior();
        assert!(matches!(
            catalog_report(&bytes, None),
            crate::prior_bank::CompatibilityReport::Compatible { .. }
        ));
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        assert_admission_refuses("checksum", &bytes);
    }

    #[test]
    fn posterior_meta_refuses_declared_draw_size_that_disagrees_with_the_frame() {
        let (_meta, art, honest) = catalog_posterior();
        assert_eq!(decode_posterior_meta_from_bytes(&honest).unwrap().n_draws, 3);
        let mut manifest = art.manifest.clone();
        let meta = art.sections[0].data.as_ref().to_vec();
        let mut draws = art.sections[1].data.as_ref().to_vec();
        assert!(
            manifest.sections[1].compression.is_none(),
            "the lie is about an uncompressed frame"
        );
        assert_eq!(manifest.sections[1].uncompressed_size, draws.len() as u64);
        // Framed payload grows. compressed_size and the checksum follow the bytes that
        // are actually hashed. uncompressed_size still matches n_draws, which is what a
        // metadata reader used to trust.
        draws.extend_from_slice(&0u64.to_le_bytes());
        manifest.sections[1].compressed_size = draws.len() as u64;
        manifest.sections[1].blake3 = *blake3::hash(&draws).as_bytes();
        let bytes = write_container(&manifest, &[&meta, &draws]);
        assert_ne!(u64::try_from(draws.len()).unwrap(), manifest.sections[1].uncompressed_size);
        assert_admission_refuses("draw-size", &bytes);
    }

    #[test]
    fn posterior_meta_refuses_summary_claims_that_disagree_with_draws() {
        let (meta, art, honest) = catalog_posterior();
        assert!(matches!(
            catalog_report(&honest, None),
            crate::prior_bank::CompatibilityReport::Compatible { .. }
        ));
        let reseal = |changed: CausalPosteriorWire| {
            let meta_bytes = to_cbor(&changed).unwrap();
            let mut art = art.clone();
            let id = art.sections[0].id.clone();
            let content_type = art.manifest.sections[0].content_type.clone();
            art.manifest.sections[0] = section_descriptor(&id, &content_type, &meta_bytes);
            art.sections[0] = SectionBytes::new(id, meta_bytes);
            let mut buf = Vec::new();
            art.write_to(&mut buf).unwrap();
            buf
        };
        let mut mean = meta.clone();
        mean.mean[0] = 5.0;
        let mut deviation = meta.clone();
        deviation.sd[0] = 3.0;
        let mut quantile = meta.clone();
        quantile.q975[0] = 4.0;
        // A converged point interval the draws do not support.
        let mut converged = meta;
        assert!(converged.converged);
        converged.q025[0] = converged.mean[0];
        converged.q975[0] = converged.mean[0];
        for (label, changed) in [
            ("mean", mean),
            ("deviation", deviation),
            ("quantile", quantile),
            ("converged", converged),
        ] {
            assert_admission_refuses(label, &reseal(changed));
        }
    }

    #[test]
    fn posterior_meta_refuses_a_missing_draw_section() {
        let (_meta, mut art, _honest) = catalog_posterior();
        assert_eq!(art.sections.pop().unwrap().id, "posterior.draws");
        art.manifest.sections.pop();
        let mut bytes = Vec::new();
        art.write_to(&mut bytes).unwrap();
        assert_admission_refuses("absent-draws", &bytes);
    }
}

#[cfg(test)]
mod retained_tests {
    use super::*;
    use crate::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};

    #[test]
    fn posterior_expecting_binds_the_retained_bytes() {
        let bytes: &[u8] = b"not an artifact";
        let retained = RetainedArtifactIdentity::of_bytes(bytes);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        // decode_causal_posterior_bytes_expecting
        assert_eq!(
            format!("{:?}", decode_causal_posterior_bytes_expecting(bytes, &retained).err()),
            format!("{:?}", decode_causal_posterior_bytes(bytes).err()),
        );
        let refused = format!("{:?}", decode_causal_posterior_bytes_expecting(bytes, &other).err());
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }
}
