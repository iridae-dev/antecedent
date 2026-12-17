//! Decode cost of each Arrow IPC record batch, read from message metadata alone.
//!
//! An IPC reader materializes a record batch at the size its writer chose: the
//! whole message body is read into one buffer (every column, projected or not),
//! compressed buffers are inflated into new allocations next to it, and each
//! array node adds structure overhead. The admission pool must hold that
//! before the reader runs, so the cost is derived here from the message
//! flatbuffers (the file footer's block table, or the message framing of a
//! stream) without reading a single body byte, except the eight-byte
//! uncompressed-length prefix of each buffer of a compressed batch. A metadata
//! buffer is allocated only after its length has been checked against the bytes
//! still in the file and leased from the caller's admission pool.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::io::{Read, Seek, SeekFrom};
use std::ops::Deref;
use std::path::Path;

use antecedent_core::ExecutionContext;
use antecedent_core::execution::AdmissionLease;
use arrow_array::{RecordBatch, RecordBatchOptions, make_array};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer, alloc::ALIGNMENT};
use arrow_data::ArrayData;
use arrow_ipc::{MessageHeader, root_as_footer, root_as_message};
use arrow_schema::{ArrowError, DataType};

use super::error::FileSourceError;
use super::held::HeldFile;
use super::provider::format_error;

/// Bytes charged per array node for the array structure, its `Arc`s and the
/// offset or validity bookkeeping a decoder builds next to the data buffers.
pub(crate) const NODE_OVERHEAD_BYTES: u64 = 256;

// A footer or message metadata block is read only when it lies inside the file, so the file's
// own length bounds the read; a length that runs past it is a corrupt length and is refused.
const CONTINUATION: u32 = 0xFFFF_FFFF;
const MAGIC: &[u8; 6] = b"ARROW1";
// Arrow's mutable buffer rounds allocation capacity to at least a 64-byte multiple.
const BUFFER_CAPACITY_MULTIPLE: usize = if ALIGNMENT > 64 { ALIGNMENT } else { 64 };

/// Decode cost of every record batch of a file, in order, and of its dictionaries.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct IpcCosts {
    /// Bytes the reader holds while it decodes each record batch.
    pub batches: Vec<u64>,
    /// Bytes of all dictionary batches, which stay resident while the reader lives.
    pub dictionaries: u64,
}

pub(crate) fn scan_file(
    held: &HeldFile,
    compact: bool,
    ctx: &ExecutionContext,
    chunk_rows: usize,
) -> Result<IpcCosts, FileSourceError> {
    let path = held.path();
    let pool = Pool::new(ctx, chunk_rows);
    let mut file = held.cursor()?;
    let length = held.metadata()?.len();
    let footer_bytes = read_footer_bytes(&mut file, length, path, &pool)?;
    let footer = root_as_footer(&footer_bytes).map_err(|error| format_error(path, &error))?;
    let mut costs = IpcCosts::default();
    if let Some(dictionaries) = footer.dictionaries() {
        for block in dictionaries {
            let cost = block_cost(
                &mut file,
                block.offset(),
                block.bodyLength(),
                length,
                path,
                false,
                &pool,
            )?;
            costs.dictionaries = checked_sum(costs.dictionaries, cost, path)?;
        }
    }
    if let Some(blocks) = footer.recordBatches() {
        for block in blocks {
            let cost = block_cost(
                &mut file,
                block.offset(),
                block.bodyLength(),
                length,
                path,
                compact,
                &pool,
            )?;
            costs.batches.push(cost);
        }
    }
    Ok(costs)
}

pub(super) fn read_footer_bytes(
    file: &mut (impl Read + Seek),
    length: u64,
    path: &Path,
    pool: &Pool<'_>,
) -> Result<ChargedBuffer, FileSourceError> {
    if length < 12 + 6 {
        return Err(format_error(path, &"the file is shorter than an Arrow IPC file trailer"));
    }
    let mut trailer = [0_u8; 10];
    read_at(file, length - 10, &mut trailer, path)?;
    if &trailer[4..] != MAGIC {
        return Err(format_error(path, &"the file does not end with the Arrow IPC magic"));
    }
    let footer_len =
        u64::from(u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]));
    if footer_len == 0 || footer_len > length - 10 {
        return Err(format_error(path, &"the footer length is outside the file"));
    }
    let mut footer_bytes = charge(pool, footer_len, path)?;
    read_at(file, length - 10 - footer_len, &mut footer_bytes.bytes, path)?;
    Ok(footer_bytes)
}

pub(crate) fn scan_stream(
    held: &HeldFile,
    compact: bool,
    ctx: &ExecutionContext,
    chunk_rows: usize,
) -> Result<IpcCosts, FileSourceError> {
    let path = held.path();
    let pool = Pool::new(ctx, chunk_rows);
    let mut file = held.cursor()?;
    let length = held.metadata()?.len();
    let mut costs = IpcCosts::default();
    let mut position = 0_u64;
    while position + 4 <= length {
        let (message_start, meta_len) = read_prefix(&mut file, position, length, path)?;
        if meta_len == 0 {
            break;
        }
        let (kind, cost, body) =
            message_cost(&mut file, message_start, meta_len, length, path, compact, &pool)?;
        let next = message_start
            .checked_add(meta_len)
            .and_then(|end| end.checked_add(body))
            .filter(|end| *end <= length)
            .ok_or_else(|| format_error(path, &"a message body runs past the end of the file"))?;
        match kind {
            Kind::Batch => costs.batches.push(cost),
            Kind::Dictionary => {
                costs.dictionaries = checked_sum(costs.dictionaries, cost, path)?;
            }
            Kind::Other => {}
        }
        position = next;
    }
    Ok(costs)
}

#[derive(Clone, Copy)]
enum Kind {
    Batch,
    Dictionary,
    Other,
}

/// Start of the metadata and its byte length, from the framing at `position`.
pub(super) fn read_prefix(
    file: &mut (impl Read + Seek),
    position: u64,
    length: u64,
    path: &Path,
) -> Result<(u64, u64), FileSourceError> {
    let mut word = [0_u8; 4];
    read_at(file, position, &mut word, path)?;
    let first = u32::from_le_bytes(word);
    let (start, len) = if first == CONTINUATION {
        if position + 8 > length {
            return Err(format_error(path, &"a message prefix is cut off"));
        }
        read_at(file, position + 4, &mut word, path)?;
        (position + 8, u32::from_le_bytes(word))
    } else {
        (position + 4, first)
    };
    Ok((start, u64::from(len)))
}

pub(super) fn read_metadata(
    file: &mut (impl Read + Seek),
    meta_start: u64,
    meta_len: u64,
    length: u64,
    path: &Path,
    pool: &Pool<'_>,
) -> Result<ChargedBuffer, FileSourceError> {
    if meta_start.checked_add(meta_len).is_none_or(|end| end > length) {
        return Err(format_error(path, &"a message's metadata runs past the end of the file"));
    }
    // Lease before the buffer exists. A framing length inside a sparse file is
    // otherwise a multi-gigabyte allocation the pool has not seen.
    let mut bytes = charge(pool, meta_len, path)?;
    read_at(file, meta_start, &mut bytes.bytes, path)?;
    Ok(bytes)
}

/// Admission pool a metadata buffer is charged to, and the chunk size a refusal names.
pub(super) struct Pool<'a> {
    ctx: &'a ExecutionContext,
    chunk_rows: usize,
}

impl<'a> Pool<'a> {
    pub(super) fn new(ctx: &'a ExecutionContext, chunk_rows: usize) -> Self {
        Self { ctx, chunk_rows }
    }
}

/// A metadata buffer whose bytes are leased for as long as the buffer lives.
pub(super) struct ChargedBuffer {
    pub(super) bytes: Vec<u8>,
    _lease: Option<AdmissionLease>,
}

impl Deref for ChargedBuffer {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}

/// Lease `len` bytes, then allocate them. The lease is refused before the buffer exists.
fn charge(pool: &Pool<'_>, len: u64, path: &Path) -> Result<ChargedBuffer, FileSourceError> {
    let size = usize_of(len, path)?;
    let lease =
        super::admit_file_bytes(pool.ctx, super::MemoryStage::ChunkDecode, len, pool.chunk_rows)?;
    Ok(ChargedBuffer { bytes: vec![0_u8; size], _lease: Some(lease) })
}

/// Cost of the message framed at `offset` in a file-format block.
fn block_cost(
    file: &mut (impl Read + Seek),
    offset: i64,
    declared_body: i64,
    length: u64,
    path: &Path,
    compact: bool,
    pool: &Pool<'_>,
) -> Result<u64, FileSourceError> {
    let offset = u64::try_from(offset)
        .map_err(|_| format_error(path, &"a footer block has a negative offset"))?;
    let declared_body = u64::try_from(declared_body)
        .map_err(|_| format_error(path, &"a footer block has a negative body length"))?;
    if offset + 4 > length {
        return Err(format_error(path, &"a footer block lies outside the file"));
    }
    let (meta_start, meta_len) = read_prefix(file, offset, length, path)?;
    let (_, cost, actual) = message_cost(file, meta_start, meta_len, length, path, compact, pool)?;
    // The footer's declared body must agree with the message, or a hostile
    // footer could understate what the reader will allocate.
    if actual != declared_body {
        return Err(format_error(path, &"a footer block disagrees with its message body length"));
    }
    Ok(cost)
}

fn message_cost(
    file: &mut (impl Read + Seek),
    meta_start: u64,
    meta_len: u64,
    length: u64,
    path: &Path,
    compact: bool,
    pool: &Pool<'_>,
) -> Result<(Kind, u64, u64), FileSourceError> {
    let bytes = read_metadata(file, meta_start, meta_len, length, path, pool)?;
    let message = root_as_message(&bytes).map_err(|error| format_error(path, &error))?;
    let body = u64::try_from(message.bodyLength())
        .map_err(|_| format_error(path, &"a message records a negative body length"))?;
    let body_start = meta_start
        .checked_add(meta_len)
        .ok_or_else(|| format_error(path, &"a message offset overflows"))?;
    let (kind, batch) = if message.header_type() == MessageHeader::RecordBatch {
        (Kind::Batch, message.header_as_record_batch())
    } else if message.header_type() == MessageHeader::DictionaryBatch {
        (Kind::Dictionary, message.header_as_dictionary_batch().and_then(|d| d.data()))
    } else {
        return Ok((Kind::Other, 0, body));
    };
    let Some(batch) = batch else {
        return Err(format_error(path, &"a batch message carries no record batch header"));
    };
    let nodes = batch.nodes().map_or(0, |nodes| nodes.len() as u64);
    let mut inflated = 0_u64;
    if batch.compression().is_some()
        && let Some(buffers) = batch.buffers()
    {
        for buffer in buffers {
            let (offset, len) = (buffer.offset(), buffer.length());
            let (Ok(offset), Ok(len)) = (u64::try_from(offset), u64::try_from(len)) else {
                return Err(format_error(path, &"a buffer has a negative extent"));
            };
            if len < 8 {
                continue;
            }
            let at = body_start
                .checked_add(offset)
                .filter(|at| at.checked_add(8).is_some_and(|end| end <= length))
                .ok_or_else(|| format_error(path, &"a buffer lies outside the file"))?;
            let mut prefix = [0_u8; 8];
            read_at(file, at, &mut prefix, path)?;
            // A length of -1 marks a buffer stored uncompressed.
            let uncompressed = u64::try_from(i64::from_le_bytes(prefix)).unwrap_or(len - 8);
            inflated = checked_sum(inflated, uncompressed, path)?;
        }
    }
    let structure = nodes
        .checked_mul(NODE_OVERHEAD_BYTES)
        .ok_or_else(|| format_error(path, &"an array node count overflows"))?;
    // Each retained view can be copied before dropping the body. Charge the sum of
    // buffer extents, even when several metadata entries overlap the same body bytes.
    let detach = if compact && matches!(kind, Kind::Batch) {
        batch.buffers().into_iter().flatten().try_fold(
            checked_sum(structure, inflated, path)?,
            |total, buffer| {
                let (Ok(offset), Ok(len)) =
                    (u64::try_from(buffer.offset()), u64::try_from(buffer.length()))
                else {
                    return Err(format_error(path, &"a buffer has a negative extent"));
                };
                if offset.checked_add(len).is_none_or(|end| end > body) {
                    return Err(format_error(path, &"a buffer lies outside the message body"));
                }
                let padded = checked_sum(len, (BUFFER_CAPACITY_MULTIPLE - 1) as u64, path)?;
                checked_sum(total, padded, path)
            },
        )?
    } else {
        0
    };
    let cost = [meta_len, body, inflated, structure, detach]
        .into_iter()
        .try_fold(0_u64, u64::checked_add)
        .ok_or_else(|| format_error(path, &"a batch decode cost overflows"))?;
    Ok((kind, cost, body))
}

/// Separate the selected columns from the upstream decoder's shared message body.
pub(super) fn compact_projection(batch: &RecordBatch) -> Result<RecordBatch, ArrowError> {
    let columns = batch
        .columns()
        .iter()
        .map(|column| compact_array(&column.to_data()).map(make_array))
        .collect::<Result<_, _>>()?;
    let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
    RecordBatch::try_new_with_options(batch.schema(), columns, &options)
}

fn compact_array(data: &ArrayData) -> Result<ArrayData, ArrowError> {
    let buffers = data.buffers().iter().map(compact_buffer).collect();
    let nulls = data.nulls().map(|nulls| {
        let bits = compact_buffer(nulls.buffer());
        NullBuffer::new(BooleanBuffer::new(bits, nulls.offset(), nulls.len()))
    });
    let children = if matches!(data.data_type(), DataType::Dictionary(_, _)) {
        // Dictionary values are decoded from separate messages and shared across batches.
        data.child_data().to_vec()
    } else {
        data.child_data().iter().map(compact_array).collect::<Result<_, _>>()?
    };
    data.clone().into_builder().buffers(buffers).nulls(nulls).child_data(children).build()
}

fn compact_buffer(buffer: &Buffer) -> Buffer {
    let aligned_capacity =
        buffer.len().saturating_add(BUFFER_CAPACITY_MULTIPLE - 1) & !(BUFFER_CAPACITY_MULTIPLE - 1);
    if buffer.ptr_offset() != 0 || buffer.capacity() > aligned_capacity {
        Buffer::from_slice_ref(buffer.as_slice())
    } else {
        buffer.clone()
    }
}

pub(super) fn read_at(
    file: &mut (impl Read + Seek),
    position: u64,
    buffer: &mut [u8],
    path: &Path,
) -> Result<(), FileSourceError> {
    file.seek(SeekFrom::Start(position)).map_err(|error| io(path, &error))?;
    file.read_exact(buffer)
        .map_err(|_| format_error(path, &"the file ends inside an Arrow IPC message"))
}

fn checked_sum(left: u64, right: u64, path: &Path) -> Result<u64, FileSourceError> {
    left.checked_add(right).ok_or_else(|| format_error(path, &"a decode cost overflows"))
}

fn usize_of(value: u64, path: &Path) -> Result<usize, FileSourceError> {
    usize::try_from(value).map_err(|_| format_error(path, &"a metadata length overflows usize"))
}

fn io(path: &Path, error: &std::io::Error) -> FileSourceError {
    FileSourceError::Io { path: path.to_path_buf(), message: error.to_string() }
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use super::{CONTINUATION, scan_file, scan_stream};
    use crate::file_source::FileSourceError;
    use arrow_array::{Float64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};

    struct Remove(PathBuf);

    impl Drop for Remove {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn scratch(name: &str) -> (Remove, PathBuf) {
        let path =
            std::env::temp_dir().join(format!("antecedent-ipc-scan-{}-{name}", std::process::id()));
        (Remove(path.clone()), path)
    }

    #[test]
    fn a_framing_length_above_the_memory_limit_is_refused_before_allocation() {
        // Four gigabytes minus one byte: the largest metadata length the 32-bit frame can name.
        // Allocating it would exhaust this process. The refusal is the assertion that it was not.
        let meta_len = u32::MAX;
        let (_remove, path) = scratch("framing");
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(&CONTINUATION.to_le_bytes()).unwrap();
        file.write_all(&meta_len.to_le_bytes()).unwrap();
        file.set_len(8 + u64::from(meta_len)).unwrap();
        drop(file);

        let ctx = antecedent_core::ExecutionContext::for_tests(1).with_memory_limit(Some(64));
        let held = super::super::held::HeldFile::open_path(&path).unwrap();
        let error = scan_stream(&held, false, &ctx, 1).unwrap_err();
        match error {
            FileSourceError::MemoryRefused { required_bytes, available_bytes, stage, .. } => {
                assert_eq!(required_bytes, u64::from(meta_len));
                assert_eq!(available_bytes, 64);
                assert_eq!(stage, crate::file_source::MemoryStage::ChunkDecode);
            }
            other => panic!("a framing length above the limit must be refused, found {other}"),
        }
    }

    #[test]
    fn a_message_inside_the_limit_keeps_the_unlimited_decode_cost() {
        let (_remove, path) = scratch("fits");
        write_stream(&path);
        let unlimited = antecedent_core::ExecutionContext::for_tests(1);
        let limited = unlimited.clone().with_memory_limit(Some(1 << 20));
        let held = super::super::held::HeldFile::open_path(&path).unwrap();
        let open = scan_stream(&held, false, &unlimited, 8).unwrap();
        let bounded = scan_stream(&held, false, &limited, 8).unwrap();
        assert_eq!(open, bounded);
        let file = std::env::temp_dir()
            .join(format!("antecedent-ipc-scan-{}-file.arrow", std::process::id()));
        let _remove_file = Remove(file.clone());
        write_file(&file);
        let held_file = super::super::held::HeldFile::open_path(&file).unwrap();
        assert_eq!(
            scan_file(&held_file, false, &unlimited, 8).unwrap(),
            scan_file(&held_file, false, &limited, 8).unwrap()
        );
    }

    fn write_stream(path: &Path) {
        let schema = batch().schema();
        let mut writer =
            arrow_ipc::writer::StreamWriter::try_new(std::fs::File::create(path).unwrap(), &schema)
                .unwrap();
        writer.write(&batch()).unwrap();
        writer.finish().unwrap();
    }

    fn write_file(path: &Path) {
        let schema = batch().schema();
        let mut writer =
            arrow_ipc::writer::FileWriter::try_new(std::fs::File::create(path).unwrap(), &schema)
                .unwrap();
        writer.write(&batch()).unwrap();
        writer.finish().unwrap();
    }

    fn batch() -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Float64, false)]));
        RecordBatch::try_new(schema, vec![Arc::new(Float64Array::from(vec![1.0, 2.0]))]).unwrap()
    }
}
