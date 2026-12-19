//! Selective artifact reader with skip / mmap.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashMap;
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;

use crate::container::{
    ArtifactManifest, ContainerLimits, EncodedArtifact, SectionBytes, decode_on_wire_arc,
    decode_on_wire_arc_owned, read_header_and_manifest_with,
};
use crate::error::IoError;
use crate::mmap_file::map_file_readonly;

/// Bytes a seekable source may carry beyond the manifest and declared section bounds (the
/// container header and the section length prefixes) before it is too large to hash.
const SEEK_FRAMING_ALLOWANCE: u64 = 1 << 20;

/// Index entry for one section payload inside a seekable/mmap artifact.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SectionIndexEntry {
    /// Section id.
    pub id: String,
    /// Absolute file offset of on-wire bytes (after the `u32` length prefix).
    pub file_offset: u64,
    /// On-wire length in bytes.
    pub on_wire_len: u32,
}

/// Counters for selective load / mmap (DESIGN rule 22).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SectionLoadStats {
    /// Sections whose payloads were never materialized.
    pub sections_skipped: u64,
    /// Sections loaded into owned logical bytes.
    pub sections_loaded: u64,
    /// On-wire bytes skipped (seek or stream discard).
    pub bytes_skipped: u64,
    /// On-wire bytes read into memory for load.
    pub bytes_loaded: u64,
    /// Mapped (zero-copy) logical views issued.
    pub mmap_views: u64,
    /// Sections that required decompression.
    pub decompressions: u64,
}

/// Immutable artifact bytes: an owned snapshot, or a file-backed map.
#[derive(Clone, Debug)]
enum ArtifactBacking {
    Owned(Arc<[u8]>),
    /// A file snapshot read straight into its final allocation.
    OwnedVec(Arc<Vec<u8>>),
    Mapped(Arc<Mmap>),
}

impl ArtifactBacking {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes.as_ref(),
            Self::OwnedVec(bytes) => bytes.as_slice(),
            Self::Mapped(mmap) => mmap.as_ref(),
        }
    }
}

/// Zero-copy view into an uncompressed section.
#[derive(Clone, Debug)]
pub struct MappedSection {
    backing: ArtifactBacking,
    start: usize,
    len: usize,
    /// Section id.
    pub id: String,
}

impl MappedSection {
    /// Borrow the on-wire (== logical, uncompressed) bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.backing.as_slice()[self.start..self.start + self.len]
    }
}

impl AsRef<[u8]> for MappedSection {
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl PartialEq for MappedSection {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.as_bytes() == other.as_bytes()
    }
}

impl Eq for MappedSection {}

/// Access to a section's logical payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SectionAccess {
    /// Owned / shared logical bytes (possibly decompressed).
    Shared(Arc<[u8]>),
    /// Mmap view of an uncompressed on-wire section.
    Mapped(MappedSection),
}

impl SectionAccess {
    /// Borrow logical bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Shared(a) => a.as_ref(),
            Self::Mapped(m) => m.as_bytes(),
        }
    }

    /// Clone into a shared owned buffer (copies mapped views).
    #[must_use]
    pub fn into_shared(self) -> Arc<[u8]> {
        match self {
            Self::Shared(a) => a,
            Self::Mapped(m) => Arc::from(m.as_bytes()),
        }
    }
}

enum SeekableInput<R> {
    Source(R),
    Retained(Cursor<Vec<u8>>),
}

impl<R: Read> Read for SeekableInput<R> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Source(source) => source.read(buffer),
            Self::Retained(bytes) => bytes.read(buffer),
        }
    }
}

impl<R: Seek> Seek for SeekableInput<R> {
    fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
        match self {
            Self::Source(source) => source.seek(position),
            Self::Retained(bytes) => bytes.seek(position),
        }
    }
}

/// Bounds for one untrusted artifact whose caller passed no explicit limit.
pub(crate) const UNTRUSTED_LIMITS: ContainerLimits = ContainerLimits::untrusted();

fn input_cap(limits: &ContainerLimits) -> u64 {
    (limits.max_manifest_bytes as u64)
        .saturating_add(limits.max_total_uncompressed_bytes)
        .saturating_add(SEEK_FRAMING_ALLOWANCE)
}

/// Open `path` and refuse, from its metadata length, a file past the bound before any byte
/// is read. The read that follows is still capped, since the length can change.
fn open_bounded_file(path: &Path, limits: &ContainerLimits) -> Result<File, IoError> {
    let file = File::open(path).map_err(IoError::from)?;
    if file.metadata().map_err(IoError::from)?.len() > input_cap(limits) {
        return Err(IoError::TooLarge);
    }
    Ok(file)
}

pub(crate) fn read_bounded_artifact_input(
    input: impl Read,
    limits: &ContainerLimits,
) -> Result<Vec<u8>, IoError> {
    let cap = input_cap(limits);
    let mut bytes = Vec::new();
    input.take(cap.saturating_add(1)).read_to_end(&mut bytes).map_err(IoError::from)?;
    if bytes.len() as u64 > cap {
        return Err(IoError::TooLarge);
    }
    Ok(bytes)
}

/// Seekable selective reader: indexes sections without materializing payloads.
pub struct ArtifactReader<R> {
    manifest: ArtifactManifest,
    index: Vec<SectionIndexEntry>,
    by_id: HashMap<String, usize>,
    inner: SeekableInput<R>,
    stats: SectionLoadStats,
    loaded: Vec<bool>,
    /// Decompressed payloads, kept so a repeated load of a compressed section
    /// neither re-reads nor re-decompresses it.
    decoded: Vec<Option<Arc<[u8]>>>,
    limits: ContainerLimits,
}

impl<R: Read + Seek> ArtifactReader<R> {
    /// Open a seekable source: parse manifest and record section offsets without loading payloads.
    ///
    /// # Errors
    ///
    /// IO / framing / CBOR failures.
    pub fn open_seek(inner: R) -> Result<Self, IoError> {
        Self::open_seek_with_limits(inner, ContainerLimits::untrusted())
    }

    /// [`Self::open_seek`] under the caller's container bounds, which also bound every later
    /// section load.
    ///
    /// # Errors
    ///
    /// As [`Self::open_seek`]; a bound of `limits` exceeded is [`IoError::TooLarge`].
    pub fn open_seek_with_limits(inner: R, limits: ContainerLimits) -> Result<Self, IoError> {
        Self::from_input(SeekableInput::Source(inner), limits)
    }

    fn from_input(mut inner: SeekableInput<R>, limits: ContainerLimits) -> Result<Self, IoError> {
        let (manifest, index, mut stats) = index_seekable(&mut inner, &limits)?;
        stats.bytes_skipped = index.iter().map(|e| u64::from(e.on_wire_len)).sum();
        stats.sections_skipped = index.len() as u64;
        let by_id = index_by_id(&index);
        let loaded = vec![false; index.len()];
        let decoded = vec![None; index.len()];
        Ok(Self { manifest, index, by_id, inner, stats, loaded, decoded, limits })
    }

    /// As [`Self::open_seek`], admitting only the artifact the consumer retained.
    ///
    /// The bytes from the current position to the end of `inner` bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before the container is parsed;
    /// the reader then uses those same bytes.
    ///
    /// # Errors
    ///
    /// As [`Self::open_seek`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn open_seek_expecting(
        inner: R,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        Self::open_seek_with_limits_expecting(inner, UNTRUSTED_LIMITS, retained)
    }

    /// As [`Self::open_seek_with_limits`], admitting only the artifact the consumer retained.
    ///
    /// The bytes from the current position to the end of `inner` bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before the container is parsed;
    /// the reader then uses those same bytes. A source longer than the container bounds
    /// allow is [`IoError::TooLarge`] before it is hashed.
    ///
    /// # Errors
    ///
    /// As [`Self::open_seek_with_limits`], and `external_binding_mismatch` when the bytes are
    /// not the retained artifact.
    pub fn open_seek_with_limits_expecting(
        inner: R,
        limits: ContainerLimits,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        let bytes = read_bounded_artifact_input(inner, &limits)?;
        crate::retained_artifact::bind_retained_artifact(&bytes, retained)?;
        Self::from_input(SeekableInput::Retained(Cursor::new(bytes)), limits)
    }

    /// Manifest (always available after open).
    #[must_use]
    pub fn manifest(&self) -> &ArtifactManifest {
        &self.manifest
    }

    /// Section index (offsets into the source).
    #[must_use]
    pub fn index(&self) -> &[SectionIndexEntry] {
        &self.index
    }

    /// Load / skip statistics.
    #[must_use]
    pub fn stats(&self) -> SectionLoadStats {
        self.stats
    }

    /// Load one section's logical bytes (verify + decompress as needed).
    ///
    /// # Errors
    ///
    /// Unknown section, IO, checksum, or decompress failures.
    pub fn load_section(&mut self, id: &str) -> Result<SectionAccess, IoError> {
        let pos = self.lookup_pos(id)?;
        if let Some(cached) = &self.decoded[pos] {
            self.stats.sections_loaded += 1;
            return Ok(SectionAccess::Shared(Arc::clone(cached)));
        }
        let on_wire_len = self.index[pos].on_wire_len;
        let on_wire = self.read_verified_on_wire(pos, id)?;
        let desc = &self.manifest.sections[pos];
        let (logical, decompressed) = decode_on_wire_arc_owned(
            on_wire,
            desc.compression.as_deref(),
            &desc.id,
            desc.uncompressed_size,
            self.limits.max_section_bytes,
        )?;
        if decompressed {
            self.decoded[pos] = Some(Arc::clone(&logical));
        }
        note_loaded(&mut self.stats, &mut self.loaded[pos], on_wire_len, decompressed);
        Ok(SectionAccess::Shared(logical))
    }

    /// Read and checksum section `pos`'s on-wire bytes into a fresh buffer.
    fn read_verified_on_wire(&mut self, pos: usize, id: &str) -> Result<Vec<u8>, IoError> {
        let SectionIndexEntry { file_offset, on_wire_len, .. } = self.index[pos];
        self.inner.seek(SeekFrom::Start(file_offset)).map_err(IoError::from)?;
        let len = usize::try_from(on_wire_len).map_err(|_| IoError::TooLarge)?;
        if len > self.limits.max_section_bytes
            || u64::try_from(len).unwrap_or(u64::MAX) > self.limits.max_total_uncompressed_bytes
        {
            return Err(IoError::TooLarge);
        }
        let on_wire = crate::container::read_exact_len(&mut self.inner, len)?;
        let hash = blake3::hash(&on_wire);
        if hash.as_bytes() != &self.manifest.sections[pos].blake3 {
            return Err(IoError::ChecksumMismatch { section: id.into() });
        }
        Ok(on_wire)
    }

    /// Load several sections by id; others remain skipped.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::load_section`] errors.
    #[deprecated(since = "3.1.0", note = "no supported use; removed in 4.0")]
    pub fn load_sections(&mut self, ids: &[&str]) -> Result<Vec<(String, SectionAccess)>, IoError> {
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            let access = self.load_section(id)?;
            out.push(((*id).to_string(), access));
        }
        Ok(out)
    }

    /// Materialize every section into an [`EncodedArtifact`].
    ///
    /// # Errors
    ///
    /// Load failures for any section.
    #[deprecated(since = "3.1.0", note = "no supported use; removed in 4.0")]
    pub fn into_encoded_artifact(mut self) -> Result<EncodedArtifact, IoError> {
        let ids: Vec<String> = self.index.iter().map(|e| e.id.clone()).collect();
        let mut sections = Vec::with_capacity(ids.len());
        for id in ids {
            let access = self.load_section(&id)?;
            sections.push(SectionBytes::new(id, access.into_shared()));
        }
        Ok(EncodedArtifact { manifest: self.manifest, sections })
    }

    fn lookup_pos(&self, id: &str) -> Result<usize, IoError> {
        self.by_id
            .get(id)
            .copied()
            .ok_or_else(|| IoError::Convert(format!("unknown section `{id}`")))
    }
}

/// Artifact reader over an owned snapshot or a file-backed map.
pub struct MappedArtifactReader {
    backing: ArtifactBacking,
    manifest: ArtifactManifest,
    index: Vec<SectionIndexEntry>,
    by_id: HashMap<String, usize>,
    stats: SectionLoadStats,
    /// Per-section BLAKE3-verification memo. Sound for an owned snapshot
    /// (immutable bytes) and for a mapped file only while the caller upholds
    /// the immutability contract of [`Self::open_path_mapped`].
    verified: Vec<bool>,
    loaded: Vec<bool>,
    /// Decompressed payloads, kept so a repeated load of a compressed section
    /// is not decompressed again.
    decoded: Vec<Option<Arc<[u8]>>>,
    limits: ContainerLimits,
}

impl MappedArtifactReader {
    /// Read `path` into an owned snapshot and index sections.
    ///
    /// The snapshot is independent of later writes to the path.
    ///
    /// # Errors
    ///
    /// IO, bad magic, or manifest errors.
    pub fn open_path(path: impl AsRef<Path>) -> Result<Self, IoError> {
        Self::open_path_with_limits(path, ContainerLimits::untrusted())
    }

    /// [`Self::open_path`] under the caller's container bounds.
    ///
    /// # Errors
    ///
    /// As [`Self::open_path`]; a bound of `limits` exceeded is [`IoError::TooLarge`].
    pub fn open_path_with_limits(
        path: impl AsRef<Path>,
        limits: ContainerLimits,
    ) -> Result<Self, IoError> {
        // Bound the read before any parse. A file past the container caps is
        // [`IoError::TooLarge`] after at most one byte beyond the cap, not after
        // `std::fs::read` has resident the whole file.
        let bytes =
            read_bounded_artifact_input(open_bounded_file(path.as_ref(), &limits)?, &limits)?;
        Self::from_backing(ArtifactBacking::OwnedVec(Arc::new(bytes)), limits)
    }

    /// As [`Self::open_path`], admitting only the artifact the consumer retained.
    ///
    /// The bytes read from `path` bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before the container is parsed.
    ///
    /// # Errors
    ///
    /// As [`Self::open_path`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn open_path_expecting(
        path: impl AsRef<Path>,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        Self::open_path_with_limits_expecting(path, UNTRUSTED_LIMITS, retained)
    }

    /// As [`Self::open_path_with_limits`], admitting only the artifact the consumer retained.
    ///
    /// The bytes read from `path` bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before the container is parsed.
    ///
    /// # Errors
    ///
    /// As [`Self::open_path_with_limits`], and `external_binding_mismatch` when the bytes are
    /// not the retained artifact.
    pub fn open_path_with_limits_expecting(
        path: impl AsRef<Path>,
        limits: ContainerLimits,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        let bytes =
            read_bounded_artifact_input(open_bounded_file(path.as_ref(), &limits)?, &limits)?;
        crate::retained_artifact::bind_retained_artifact(&bytes, retained)?;
        Self::from_backing(ArtifactBacking::OwnedVec(Arc::new(bytes)), limits)
    }

    /// Memory-map `path` without copying payloads.
    ///
    /// # Safety
    ///
    /// The file at `path` must not be modified or truncated by any process for
    /// the entire lifetime of the reader and every [`MappedSection`] derived
    /// from it. Opening one descriptor read-only does not establish that.
    ///
    /// # Errors
    ///
    /// IO, bad magic, or manifest errors.
    #[allow(
        unsafe_code,
        reason = "memory map of a caller-owned file; the caller guarantees it is not mutated while mapped"
    )]
    pub unsafe fn open_path_mapped(path: impl AsRef<Path>) -> Result<Self, IoError> {
        // SAFETY: the caller upholds the file-immutability contract of this function.
        unsafe { Self::open_path_mapped_with_limits(path, ContainerLimits::untrusted()) }
    }

    /// [`Self::open_path_mapped`] under the caller's container bounds.
    ///
    /// # Safety
    ///
    /// As [`Self::open_path_mapped`].
    ///
    /// # Errors
    ///
    /// As [`Self::open_path_mapped`]; a bound of `limits` exceeded is [`IoError::TooLarge`].
    #[allow(
        unsafe_code,
        reason = "memory map of a caller-owned file; the caller guarantees it is not mutated while mapped"
    )]
    pub unsafe fn open_path_mapped_with_limits(
        path: impl AsRef<Path>,
        limits: ContainerLimits,
    ) -> Result<Self, IoError> {
        // The length is checked before the file is mapped, not after.
        let file = open_bounded_file(path.as_ref(), &limits)?;
        // SAFETY: caller upholds file immutability for the map lifetime.
        let mmap = Arc::new(unsafe { map_file_readonly(&file)? });
        // SAFETY: `from_mmap_with_limits` carries the same file-immutability contract as
        // `map_file_readonly` above; the caller of this function upholds it for the map.
        unsafe { Self::from_mmap_with_limits(mmap, limits) }
    }

    /// As [`Self::open_path_mapped`], admitting only the artifact the consumer retained.
    ///
    /// The mapped bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before the container is parsed.
    ///
    /// # Safety
    ///
    /// As [`Self::open_path_mapped`].
    ///
    /// # Errors
    ///
    /// As [`Self::open_path_mapped`], and `external_binding_mismatch` when the bytes are not
    /// the retained artifact.
    #[allow(
        unsafe_code,
        reason = "memory map of a caller-owned file; the caller guarantees it is not mutated while mapped"
    )]
    pub unsafe fn open_path_mapped_expecting(
        path: impl AsRef<Path>,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        // SAFETY: the caller upholds the file-immutability contract of this function.
        unsafe { Self::open_path_mapped_with_limits_expecting(path, UNTRUSTED_LIMITS, retained) }
    }

    /// As [`Self::open_path_mapped_with_limits`], admitting only the artifact the consumer
    /// retained.
    ///
    /// The mapped bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before the container is parsed.
    ///
    /// # Safety
    ///
    /// As [`Self::open_path_mapped`].
    ///
    /// # Errors
    ///
    /// As [`Self::open_path_mapped_with_limits`], and `external_binding_mismatch` when the
    /// bytes are not the retained artifact.
    #[allow(
        unsafe_code,
        reason = "memory map of a caller-owned file; the caller guarantees it is not mutated while mapped"
    )]
    pub unsafe fn open_path_mapped_with_limits_expecting(
        path: impl AsRef<Path>,
        limits: ContainerLimits,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        // The length is checked before the file is mapped, not after.
        let file = open_bounded_file(path.as_ref(), &limits)?;
        // SAFETY: caller upholds file immutability for the map lifetime.
        let mmap = Arc::new(unsafe { map_file_readonly(&file)? });
        // SAFETY: as in `open_path_mapped_with_limits`; the caller upholds the contract.
        unsafe { Self::from_mmap_with_limits_expecting(mmap, limits, retained) }
    }

    /// Index an owned byte snapshot.
    ///
    /// # Errors
    ///
    /// Bad magic, version, CBOR, or section framing.
    pub fn from_bytes(bytes: Arc<[u8]>) -> Result<Self, IoError> {
        Self::from_bytes_with_limits(bytes, ContainerLimits::untrusted())
    }

    /// [`Self::from_bytes`] under the caller's container bounds.
    ///
    /// # Errors
    ///
    /// As [`Self::from_bytes`]; a bound of `limits` exceeded is [`IoError::TooLarge`].
    pub fn from_bytes_with_limits(
        bytes: Arc<[u8]>,
        limits: ContainerLimits,
    ) -> Result<Self, IoError> {
        Self::from_backing(ArtifactBacking::Owned(bytes), limits)
    }

    /// As [`Self::from_bytes`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained` ([`crate::retained_artifact::bind_retained_artifact`])
    /// before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::from_bytes`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn from_bytes_expecting(
        bytes: Arc<[u8]>,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        Self::from_bytes_with_limits_expecting(bytes, UNTRUSTED_LIMITS, retained)
    }

    /// As [`Self::from_bytes_with_limits`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained` ([`crate::retained_artifact::bind_retained_artifact`])
    /// before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::from_bytes_with_limits`], and `external_binding_mismatch` when the bytes are
    /// not the retained artifact.
    pub fn from_bytes_with_limits_expecting(
        bytes: Arc<[u8]>,
        limits: ContainerLimits,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        crate::retained_artifact::bind_retained_artifact(&bytes, retained)?;
        Self::from_bytes_with_limits(bytes, limits)
    }

    /// Index an already-mapped buffer.
    ///
    /// # Safety
    ///
    /// The mapped file must remain unmodified for the lifetime of the reader
    /// and every view derived from it.
    ///
    /// # Errors
    ///
    /// Bad magic, version, CBOR, or section framing.
    #[allow(
        unsafe_code,
        reason = "memory map of a caller-owned file; the caller guarantees it is not mutated while mapped"
    )]
    pub unsafe fn from_mmap(mmap: Arc<Mmap>) -> Result<Self, IoError> {
        // SAFETY: forwarded; the caller upholds the same contract.
        unsafe { Self::from_mmap_with_limits(mmap, ContainerLimits::untrusted()) }
    }

    /// [`Self::from_mmap`] under the caller's container bounds.
    ///
    /// # Safety
    ///
    /// As [`Self::from_mmap`].
    ///
    /// # Errors
    ///
    /// As [`Self::from_mmap`]; a bound of `limits` exceeded is [`IoError::TooLarge`].
    #[allow(
        unsafe_code,
        reason = "memory map of a caller-owned file; the caller guarantees it is not mutated while mapped"
    )]
    pub unsafe fn from_mmap_with_limits(
        mmap: Arc<Mmap>,
        limits: ContainerLimits,
    ) -> Result<Self, IoError> {
        Self::from_backing(ArtifactBacking::Mapped(mmap), limits)
    }

    /// As [`Self::from_mmap`], admitting only the artifact the consumer retained.
    ///
    /// The mapped bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before they are parsed.
    ///
    /// # Safety
    ///
    /// As [`Self::from_mmap`].
    ///
    /// # Errors
    ///
    /// As [`Self::from_mmap`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    #[allow(
        unsafe_code,
        reason = "memory map of a caller-owned file; the caller guarantees it is not mutated while mapped"
    )]
    pub unsafe fn from_mmap_expecting(
        mmap: Arc<Mmap>,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        // SAFETY: forwarded; the caller upholds the same contract.
        unsafe { Self::from_mmap_with_limits_expecting(mmap, UNTRUSTED_LIMITS, retained) }
    }

    /// As [`Self::from_mmap_with_limits`], admitting only the artifact the consumer retained.
    ///
    /// The mapped bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before they are parsed.
    ///
    /// # Safety
    ///
    /// As [`Self::from_mmap`].
    ///
    /// # Errors
    ///
    /// As [`Self::from_mmap_with_limits`], and `external_binding_mismatch` when the bytes are
    /// not the retained artifact.
    #[allow(
        unsafe_code,
        reason = "memory map of a caller-owned file; the caller guarantees it is not mutated while mapped"
    )]
    pub unsafe fn from_mmap_with_limits_expecting(
        mmap: Arc<Mmap>,
        limits: ContainerLimits,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        crate::retained_artifact::bind_retained_artifact(&mmap[..], retained)?;
        // SAFETY: forwarded; the caller upholds the same contract.
        unsafe { Self::from_mmap_with_limits(mmap, limits) }
    }

    fn from_backing(backing: ArtifactBacking, limits: ContainerLimits) -> Result<Self, IoError> {
        // A caller-supplied map is bounded here, before any byte of it is parsed.
        if backing.as_slice().len() as u64 > input_cap(&limits) {
            return Err(IoError::TooLarge);
        }
        let mut cursor = Cursor::new(backing.as_slice());
        let (manifest, index, mut stats) = index_seekable(&mut cursor, &limits)?;
        stats.bytes_skipped = index.iter().map(|e| u64::from(e.on_wire_len)).sum();
        stats.sections_skipped = index.len() as u64;
        let by_id = index_by_id(&index);
        let verified = vec![false; index.len()];
        let loaded = vec![false; index.len()];
        let decoded = vec![None; index.len()];
        Ok(Self { backing, manifest, index, by_id, stats, verified, loaded, decoded, limits })
    }

    /// Manifest.
    #[must_use]
    pub fn manifest(&self) -> &ArtifactManifest {
        &self.manifest
    }

    /// Section index.
    #[must_use]
    pub fn index(&self) -> &[SectionIndexEntry] {
        &self.index
    }

    /// Load statistics.
    #[must_use]
    pub fn stats(&self) -> SectionLoadStats {
        self.stats
    }

    /// Zero-copy view of an **uncompressed** section.
    ///
    /// # Errors
    ///
    /// Unknown id, compressed section, or checksum mismatch.
    pub fn load_section_mapped(&mut self, id: &str) -> Result<MappedSection, IoError> {
        let pos = self.lookup_pos(id)?;
        if self.manifest.sections[pos].compression.is_some() {
            return Err(IoError::MappedCompressed { section: id.into() });
        }
        let (start, len) = self.locate_section(pos, id)?;
        let expected = usize::try_from(self.manifest.sections[pos].uncompressed_size)
            .map_err(|_| IoError::TooLarge)?;
        if len != expected {
            return Err(IoError::ManifestMismatch { message: "uncompressed mmap size mismatch" });
        }
        // The same section bound every other reader applies: a mapped view allocates
        // nothing, but its consumers read the whole section.
        if len > self.limits.max_section_bytes {
            return Err(IoError::TooLarge);
        }
        self.stats.mmap_views += 1;
        let on_wire_len = self.index[pos].on_wire_len;
        note_loaded(&mut self.stats, &mut self.loaded[pos], on_wire_len, false);
        Ok(MappedSection { backing: self.backing.clone(), start, len, id: id.into() })
    }

    /// Load logical bytes (decompress when needed). Copies on-wire into a heap buffer.
    ///
    /// # Errors
    ///
    /// Unknown section, checksum, or decompress failures.
    pub fn load_section(&mut self, id: &str) -> Result<SectionAccess, IoError> {
        let pos = self.lookup_pos(id)?;
        if self.manifest.sections[pos].compression.is_none() {
            return Ok(SectionAccess::Mapped(self.load_section_mapped(id)?));
        }
        if let Some(cached) = &self.decoded[pos] {
            self.stats.sections_loaded += 1;
            return Ok(SectionAccess::Shared(Arc::clone(cached)));
        }
        let (start, len) = self.locate_section(pos, id)?;
        let on_wire = &self.backing.as_slice()[start..start + len];
        let desc = &self.manifest.sections[pos];
        let (logical, decompressed) = decode_on_wire_arc(
            on_wire,
            desc.compression.as_deref(),
            &desc.id,
            desc.uncompressed_size,
            self.limits.max_section_bytes,
        )?;
        if decompressed {
            self.decoded[pos] = Some(Arc::clone(&logical));
        }
        let on_wire_len = self.index[pos].on_wire_len;
        note_loaded(&mut self.stats, &mut self.loaded[pos], on_wire_len, decompressed);
        Ok(SectionAccess::Shared(logical))
    }

    /// On-wire byte range of section `pos`, verified once.
    fn locate_section(&mut self, pos: usize, id: &str) -> Result<(usize, usize), IoError> {
        let entry = &self.index[pos];
        let start = usize::try_from(entry.file_offset).map_err(|_| IoError::TooLarge)?;
        let len = usize::try_from(entry.on_wire_len).map_err(|_| IoError::TooLarge)?;
        let end = start
            .checked_add(len)
            .filter(|end| *end <= self.backing.as_slice().len())
            .ok_or_else(|| IoError::io("mmap section range out of bounds"))?;
        if !self.verified[pos] {
            let hash = blake3::hash(&self.backing.as_slice()[start..end]);
            if hash.as_bytes() != &self.manifest.sections[pos].blake3 {
                return Err(IoError::ChecksumMismatch { section: id.into() });
            }
            self.verified[pos] = true;
        }
        Ok((start, len))
    }

    fn lookup_pos(&self, id: &str) -> Result<usize, IoError> {
        self.by_id
            .get(id)
            .copied()
            .ok_or_else(|| IoError::Convert(format!("unknown section `{id}`")))
    }
}

/// Count load work on every call, but remove a section from the skipped set only once.
fn note_loaded(stats: &mut SectionLoadStats, loaded: &mut bool, bytes: u32, decompressed: bool) {
    stats.sections_loaded += 1;
    stats.bytes_loaded += u64::from(bytes);
    if decompressed {
        stats.decompressions += 1;
    }
    if !*loaded {
        *loaded = true;
        stats.sections_skipped -= 1;
        stats.bytes_skipped -= u64::from(bytes);
    }
}

fn index_by_id(index: &[SectionIndexEntry]) -> HashMap<String, usize> {
    let mut by_id = HashMap::with_capacity(index.len());
    for (i, entry) in index.iter().enumerate() {
        by_id.entry(entry.id.clone()).or_insert(i);
    }
    by_id
}

fn index_seekable<R: Read + Seek>(
    r: &mut R,
    limits: &ContainerLimits,
) -> Result<(ArtifactManifest, Vec<SectionIndexEntry>, SectionLoadStats), IoError> {
    let (manifest, r) = read_header_and_manifest_with(r, limits)?;
    let mut index = Vec::with_capacity(manifest.sections.len());
    scan_sections(r, &manifest, |id, file_offset, on_wire_len| {
        index.push(SectionIndexEntry { id: id.to_owned(), file_offset, on_wire_len });
    })?;
    Ok((manifest, index, SectionLoadStats::default()))
}

/// Validate the same section framing for random access, ordered decode
/// and kind inspection. Only random access needs a named index.
pub(crate) fn scan_sections<R: Read + Seek>(
    r: &mut R,
    manifest: &ArtifactManifest,
    mut visit: impl FnMut(&str, u64, u32),
) -> Result<(), IoError> {
    for desc in &manifest.sections {
        let mut len_buf = [0u8; 4];
        r.read_exact(&mut len_buf).map_err(IoError::from)?;
        let on_wire_len = u32::from_le_bytes(len_buf);
        let expected = u32::try_from(desc.compressed_size).map_err(|_| IoError::TooLarge)?;
        if on_wire_len != expected {
            return Err(IoError::ManifestMismatch { message: "section size mismatch" });
        }
        let file_offset = r.stream_position().map_err(IoError::from)?;
        r.seek(SeekFrom::Current(i64::from(on_wire_len))).map_err(IoError::from)?;
        visit(&desc.id, file_offset, on_wire_len);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::io::{Cursor, Write};
    use std::sync::Arc;

    use antecedent_core::VERSION;

    use super::*;
    use crate::container::{ArtifactManifest, CompressPolicy, EncodedArtifact, pack_section};
    use crate::wire::{ArtifactKind, FormatVersion, ProvenanceWire, SemanticVersion};

    fn artifact_with_blob() -> EncodedArtifact {
        let meta = b"meta".to_vec();
        let blob = vec![0xEFu8; 48 * 1024];
        let (d0, s0) =
            pack_section("meta", "application/octet-stream", meta, CompressPolicy::Never);
        let (d1, s1) =
            pack_section("blob", "application/octet-stream", blob, CompressPolicy::Never);
        EncodedArtifact {
            manifest: ArtifactManifest {
                format_version: FormatVersion { major: 0, minor: 2 },
                minimum_reader_version: FormatVersion { major: 0, minor: 2 },
                artifact_kind: ArtifactKind::Other("test".into()),
                library_version: SemanticVersion::from_crate_version(VERSION).unwrap(),
                artifact_id: "reader-test".into(),
                sections: vec![d0, d1],
                provenance: ProvenanceWire { note: "t".into() },
            },
            sections: vec![s0, s1],
        }
    }

    #[test]
    fn open_seek_loads_meta_only() {
        let art = artifact_with_blob();
        let mut buf = Vec::new();
        art.write_to(&mut buf).unwrap();
        let mut reader = ArtifactReader::open_seek(Cursor::new(buf)).unwrap();
        assert_eq!(reader.index().len(), 2);
        assert_eq!(reader.stats().sections_skipped, 2);
        let meta = reader.load_section("meta").unwrap();
        assert_eq!(meta.as_bytes(), b"meta");
        assert_eq!(reader.stats().sections_loaded, 1);
        assert!(reader.stats().bytes_loaded < 48 * 1024);
    }

    #[test]
    fn repeated_loads_keep_unvisited_sections_skipped() {
        let mut bytes = Vec::new();
        artifact_with_blob().write_to(&mut bytes).unwrap();
        let mut seek = ArtifactReader::open_seek(Cursor::new(&bytes)).unwrap();
        let mut mapped = MappedArtifactReader::from_bytes(Arc::from(bytes.clone())).unwrap();
        for _ in 0..3 {
            seek.load_section("meta").unwrap();
            mapped.load_section("meta").unwrap();
            for stats in [seek.stats(), mapped.stats()] {
                assert_eq!(stats.sections_skipped, 1);
                assert_eq!(stats.bytes_skipped, 48 * 1024);
            }
        }
        assert_eq!(seek.stats().sections_loaded, 3);
        assert_eq!(mapped.stats().mmap_views, 3);
        seek.load_section("blob").unwrap();
        mapped.load_section("blob").unwrap();
        for stats in [seek.stats(), mapped.stats()] {
            assert_eq!(stats.sections_skipped, 0);
            assert_eq!(stats.bytes_skipped, 0);
            assert_eq!(stats.sections_loaded, 4);
        }
    }

    #[test]
    fn mmap_uncompressed_section() {
        let art = artifact_with_blob();
        let dir = std::env::temp_dir();
        let path = dir.join(format!("causal-mmap-{}.bin", std::process::id()));
        {
            let mut f = File::create(&path).unwrap();
            art.write_to(&mut f).unwrap();
        }
        let mut reader = MappedArtifactReader::open_path(&path).unwrap();
        let mapped = reader.load_section_mapped("blob").unwrap();
        assert_eq!(mapped.as_bytes().len(), 48 * 1024);
        assert_eq!(mapped.as_bytes()[0], 0xEF);
        // Zero-copy accounting: exactly one mapped view, no owned-load or
        // decompression counters disturbed (DESIGN rule 22).
        assert_eq!(reader.stats().mmap_views, 1);
        assert_eq!(reader.stats().decompressions, 0);
        // A second view of the same section reuses the memoized verification
        // (no re-hash) and still counts as a view with identical bytes.
        let again = reader.load_section_mapped("blob").unwrap();
        assert_eq!(again.as_bytes(), mapped.as_bytes());
        assert_eq!(reader.stats().mmap_views, 2);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn reader_expecting_binds_the_retained_bytes() {
        use crate::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};
        let art = artifact_with_blob();
        let mut written = Vec::new();
        art.write_to(&mut written).unwrap();
        let path = std::env::temp_dir().join(format!("causal-retained-{}.bin", std::process::id()));
        std::fs::write(&path, &written).unwrap();
        let retained = RetainedArtifactIdentity::of_bytes(&written);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        let mut bound = MappedArtifactReader::open_path_expecting(&path, &retained).unwrap();
        assert_eq!(bound.load_section_mapped("blob").unwrap().as_bytes().len(), 48 * 1024);
        assert!(
            MappedArtifactReader::open_path_with_limits_expecting(
                &path,
                ContainerLimits::default(),
                &retained
            )
            .is_ok()
        );
        for refused in [
            MappedArtifactReader::open_path_expecting(&path, &other).err(),
            MappedArtifactReader::open_path_with_limits_expecting(
                &path,
                ContainerLimits::default(),
                &other,
            )
            .err(),
        ] {
            let refused = format!("{refused:?}");
            assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn retained_seek_reader_uses_the_bytes_it_bound() {
        struct ReadOnce(Cursor<Vec<u8>>);
        impl Read for ReadOnce {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                self.0.read(buffer)
            }
        }
        impl Seek for ReadOnce {
            fn seek(&mut self, _: SeekFrom) -> std::io::Result<u64> {
                Err(std::io::Error::other("this source cannot be reread"))
            }
        }

        let mut bytes = Vec::new();
        artifact_with_blob().write_to(&mut bytes).unwrap();
        let retained = crate::retained_artifact::RetainedArtifactIdentity::of_bytes(&bytes);
        let mut reader =
            ArtifactReader::open_seek_expecting(ReadOnce(Cursor::new(bytes)), &retained).unwrap();
        assert_eq!(reader.load_section("blob").unwrap().as_bytes().len(), 48 * 1024);
    }

    #[test]
    #[allow(
        unsafe_code,
        reason = "maps a temp file this test writes and never modifies while mapped"
    )]
    fn reader_byte_and_map_forms_bind_the_retained_bytes() {
        use crate::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};
        let art = artifact_with_blob();
        let mut written = Vec::new();
        art.write_to(&mut written).unwrap();
        let retained = RetainedArtifactIdentity::of_bytes(&written);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        let shared: Arc<[u8]> = Arc::from(written.clone());
        let refused = |error: Option<IoError>| {
            let text = format!("{error:?}");
            assert!(text.contains(RETAINED_ARTIFACT_REFUSAL), "{text}");
        };

        let mut bound =
            MappedArtifactReader::from_bytes_expecting(shared.clone(), &retained).unwrap();
        assert_eq!(bound.load_section_mapped("blob").unwrap().as_bytes().len(), 48 * 1024);
        assert!(
            MappedArtifactReader::from_bytes_with_limits_expecting(
                shared.clone(),
                ContainerLimits::default(),
                &retained
            )
            .is_ok()
        );
        refused(MappedArtifactReader::from_bytes_expecting(shared.clone(), &other).err());
        refused(
            MappedArtifactReader::from_bytes_with_limits_expecting(
                shared,
                ContainerLimits::default(),
                &other,
            )
            .err(),
        );

        // A seekable source is bound from its current position and the bound snapshot is read.
        let mut seek =
            ArtifactReader::open_seek_expecting(Cursor::new(written.clone()), &retained).unwrap();
        assert_eq!(seek.load_section("meta").unwrap().as_bytes(), b"meta");
        assert!(
            ArtifactReader::open_seek_with_limits_expecting(
                Cursor::new(written.clone()),
                ContainerLimits::default(),
                &retained
            )
            .is_ok()
        );
        refused(ArtifactReader::open_seek_expecting(Cursor::new(written.clone()), &other).err());

        let path =
            std::env::temp_dir().join(format!("causal-retained-mapped-{}.bin", std::process::id()));
        std::fs::write(&path, &written).unwrap();
        // SAFETY: the test owns the temp file and does not modify it while it is mapped.
        let mut mapped =
            unsafe { MappedArtifactReader::open_path_mapped_expecting(&path, &retained) }.unwrap();
        assert_eq!(mapped.load_section_mapped("blob").unwrap().as_bytes().len(), 48 * 1024);
        drop(mapped);
        // SAFETY: as above.
        refused(unsafe { MappedArtifactReader::open_path_mapped_expecting(&path, &other) }.err());
        // SAFETY: as above.
        refused(
            unsafe {
                MappedArtifactReader::open_path_mapped_with_limits_expecting(
                    &path,
                    ContainerLimits::default(),
                    &other,
                )
            }
            .err(),
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn open_path_snapshot_survives_file_replacement() {
        let art = artifact_with_blob();
        let dir = std::env::temp_dir();
        let path = dir.join(format!("causal-owned-{}.bin", std::process::id()));
        {
            let mut f = File::create(&path).unwrap();
            art.write_to(&mut f).unwrap();
        }
        let mut reader = MappedArtifactReader::open_path(&path).unwrap();
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(b"not-an-artifact").unwrap();
        }
        let mapped = reader.load_section_mapped("blob").unwrap();
        assert_eq!(mapped.as_bytes().len(), 48 * 1024);
        assert_eq!(mapped.as_bytes()[0], 0xEF);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn mapped_rejects_compressed() {
        let payload = vec![0u8; 16 * 1024];
        let (d0, s0) =
            pack_section("blob", "application/octet-stream", payload, CompressPolicy::Always);
        let art = EncodedArtifact {
            manifest: ArtifactManifest {
                format_version: FormatVersion { major: 0, minor: 2 },
                minimum_reader_version: FormatVersion { major: 0, minor: 2 },
                artifact_kind: ArtifactKind::Other("test".into()),
                library_version: SemanticVersion::from_crate_version(VERSION).unwrap(),
                artifact_id: "zstd".into(),
                sections: vec![d0],
                provenance: ProvenanceWire { note: "t".into() },
            },
            sections: vec![s0],
        };
        let dir = std::env::temp_dir();
        let path = dir.join(format!("causal-mmap-zstd-{}.bin", std::process::id()));
        {
            let mut f = File::create(&path).unwrap();
            art.write_to(&mut f).unwrap();
        }
        let mut reader = MappedArtifactReader::open_path(&path).unwrap();
        let err = reader.load_section_mapped("blob").unwrap_err();
        assert!(matches!(err, IoError::MappedCompressed { .. }));
        let shared = reader.load_section("blob").unwrap();
        assert_eq!(shared.as_bytes().len(), 16 * 1024);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn selective_read_matches_seek_meta() {
        let art = artifact_with_blob();
        let mut buf = Vec::new();
        art.write_to(&mut buf).unwrap();
        let mut want = HashSet::new();
        want.insert("meta");
        let partial = EncodedArtifact::read_selective(buf.as_slice(), &want).unwrap();
        assert_eq!(partial.sections.len(), 1);
        assert_eq!(partial.sections[0].id, "meta");
    }

    /// Truncated on-wire payload for a compressed mapped section must return
    /// `Err` from `load_section` (io-6), not panic on the slice.
    #[test]
    fn mapped_load_section_truncated_compressed_returns_err() {
        let payload = vec![0u8; 16 * 1024];
        let (d0, s0) =
            pack_section("blob", "application/octet-stream", payload, CompressPolicy::Always);
        let art = EncodedArtifact {
            manifest: ArtifactManifest {
                format_version: FormatVersion { major: 0, minor: 2 },
                minimum_reader_version: FormatVersion { major: 0, minor: 2 },
                artifact_kind: ArtifactKind::Other("test".into()),
                library_version: SemanticVersion::from_crate_version(VERSION).unwrap(),
                artifact_id: "zstd-trunc".into(),
                sections: vec![d0],
                provenance: ProvenanceWire { note: "t".into() },
            },
            sections: vec![s0],
        };
        let mut buf = Vec::new();
        art.write_to(&mut buf).unwrap();
        // Leave the section length prefix intact so indexing succeeds, but shorten
        // the on-wire payload so `start + len` exceeds the backing slice.
        assert!(buf.len() > 16, "artifact must be large enough to truncate");
        buf.truncate(buf.len() - 8);
        let mut reader = MappedArtifactReader::from_bytes(Arc::from(buf)).unwrap();
        let err = reader.load_section("blob").unwrap_err();
        assert!(
            matches!(err, IoError::Io(_)),
            "truncated mapped compressed section must be Err, got {err:?}"
        );
    }

    #[test]
    #[allow(unsafe_code, reason = "the test file is private and unmodified while mapped")]
    fn a_mapped_open_refuses_a_file_past_the_cap_before_mapping_it() {
        let limits = ContainerLimits {
            max_manifest_bytes: 64,
            max_section_bytes: 32,
            max_total_uncompressed_bytes: 32,
        };
        let cap = usize::try_from(input_cap(&limits)).unwrap();
        let path = std::env::temp_dir().join(format!(
            "causal-bounded-map-{}-{}.bin",
            std::process::id(),
            cap
        ));
        std::fs::write(&path, vec![0u8; cap + 1]).unwrap();
        // SAFETY: the file is private to this test and not modified while open.
        let refused = unsafe { MappedArtifactReader::open_path_mapped_with_limits(&path, limits) };
        assert!(matches!(refused, Err(IoError::TooLarge)));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn open_path_with_limits_refuses_a_file_past_the_cap_without_reading_it_all() {
        let limits = ContainerLimits {
            max_manifest_bytes: 64,
            max_section_bytes: 32,
            max_total_uncompressed_bytes: 32,
        };
        let cap = (limits.max_manifest_bytes as u64)
            .saturating_add(limits.max_total_uncompressed_bytes)
            .saturating_add(SEEK_FRAMING_ALLOWANCE);
        let path = std::env::temp_dir().join(format!(
            "causal-bounded-open-{}-{}.bin",
            std::process::id(),
            cap
        ));
        {
            let mut file = File::create(&path).unwrap();
            // One byte past the bounded read. The reader must stop at the cap
            // (`TooLarge`) rather than parse a fully resident copy.
            file.write_all(&vec![0u8; usize::try_from(cap).unwrap() + 1]).unwrap();
        }
        let err = match MappedArtifactReader::open_path_with_limits(&path, limits) {
            Ok(_opened) => panic!("a file past the cap must be refused"),
            Err(err) => err,
        };
        assert!(matches!(err, IoError::TooLarge), "{err:?}");
        let _ = std::fs::remove_file(&path);

        let art = artifact_with_blob();
        let under = std::env::temp_dir()
            .join(format!("causal-bounded-open-under-{}.bin", std::process::id()));
        {
            let mut file = File::create(&under).unwrap();
            art.write_to(&mut file).unwrap();
        }
        let wide = ContainerLimits {
            max_manifest_bytes: 1024 * 1024,
            max_section_bytes: 1024 * 1024,
            max_total_uncompressed_bytes: 4 * 1024 * 1024,
        };
        let mut opened = MappedArtifactReader::open_path_with_limits(&under, wide).unwrap();
        assert_eq!(opened.load_section_mapped("meta").unwrap().as_bytes(), b"meta");
        let _ = std::fs::remove_file(&under);
    }
}
