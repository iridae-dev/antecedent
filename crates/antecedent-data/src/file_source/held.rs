//! One admitted file descriptor.
//!
//! Dataset entries are opened from the directory descriptor with `O_NOFOLLOW`, so a
//! symlink cannot name a file outside that directory. Inspection, cost calculation,
//! and decoding then read that descriptor. A later replacement of the path is a
//! different file and is not what was admitted.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use super::{FileSourceError, TableFileFormat};

/// A file admitted at [`super::TableFile::open`], read through its descriptor.
#[derive(Debug)]
pub(super) struct HeldFile {
    path: PathBuf,
    file: File,
}

impl HeldFile {
    /// Open `path` once. A symlink in the final component is followed here and then
    /// forgotten: later reads use the descriptor, not the path.
    #[cfg(test)]
    pub(super) fn open_path(path: &Path) -> Result<Self, FileSourceError> {
        let file = File::open(path).map_err(|error| io_error(path, &error))?;
        Self::from_opened(path, file)
    }

    pub(super) fn from_opened(path: &Path, file: File) -> Result<Self, FileSourceError> {
        let meta = file.metadata().map_err(|error| io_error(path, &error))?;
        if !meta.file_type().is_file() {
            return Err(io_message(path, "the path is not a regular file"));
        }
        Ok(Self { path: path.to_path_buf(), file })
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }

    pub(super) fn metadata(&self) -> Result<std::fs::Metadata, FileSourceError> {
        self.file.metadata().map_err(|error| io_error(&self.path, &error))
    }

    /// An independent read cursor. Positions are not the descriptor's shared offset.
    pub(super) fn cursor(&self) -> Result<FileCursor, FileSourceError> {
        let file = self.file.try_clone().map_err(|error| io_error(&self.path, &error))?;
        Ok(FileCursor { file, pos: 0 })
    }
}

/// Cursor over an admitted descriptor. Reads use positional I/O.
#[derive(Debug)]
pub(super) struct FileCursor {
    file: File,
    pos: u64,
}

impl Read for FileCursor {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let n = pread(&self.file, buf, self.pos)?;
        self.pos += u64::try_from(n).unwrap_or(0);
        Ok(n)
    }
}

impl Seek for FileCursor {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        let next = match from {
            SeekFrom::Start(position) => Some(position),
            SeekFrom::Current(delta) => apply_delta(self.pos, delta),
            SeekFrom::End(delta) => apply_delta(self.file.metadata()?.len(), delta),
        };
        self.pos = next.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid seek to a negative or overflowing position",
            )
        })?;
        Ok(self.pos)
    }
}

/// Sequential reader over one admitted descriptor, with its own position.
#[cfg(feature = "parquet")]
pub(super) struct PositionalRead {
    file: File,
    pos: u64,
}

#[cfg(feature = "parquet")]
impl Read for PositionalRead {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let n = pread(&self.file, buf, self.pos)?;
        self.pos += u64::try_from(n).unwrap_or(0);
        Ok(n)
    }
}

#[cfg(feature = "parquet")]
impl parquet::file::reader::Length for FileCursor {
    fn len(&self) -> u64 {
        self.file.metadata().map_or(0, |meta| meta.len())
    }
}

#[cfg(feature = "parquet")]
impl parquet::file::reader::ChunkReader for FileCursor {
    type T = PositionalRead;

    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        Ok(PositionalRead { file: self.file.try_clone()?, pos: start })
    }

    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<bytes::Bytes> {
        let mut buffer = vec![0_u8; length];
        let read = pread(&self.file, &mut buffer, start)?;
        if read != length {
            return Err(parquet::errors::ParquetError::EOF(format!(
                "Expected to read {length} bytes, read only {read}"
            )));
        }
        Ok(buffer.into())
    }
}

fn apply_delta(base: u64, delta: i64) -> Option<u64> {
    if let Ok(forward) = u64::try_from(delta) {
        base.checked_add(forward)
    } else {
        base.checked_sub(delta.unsigned_abs())
    }
}

/// Parquet files that are regular directory entries, in file-name order.
pub(super) fn list_dataset(directory: &Path, dir: &File) -> Result<Vec<HeldFile>, FileSourceError> {
    let meta = dir.metadata().map_err(|error| io_error(directory, &error))?;
    if !meta.is_dir() {
        return Err(io_message(directory, "the path is not a directory"));
    }
    let listed = std::fs::read_dir(directory).map_err(|error| io_error(directory, &error))?;
    let mut files = Vec::new();
    for entry in listed {
        let entry = entry.map_err(|error| io_error(directory, &error))?;
        let name = entry.file_name();
        let hidden =
            name.to_str().is_some_and(|text| text.starts_with('.') || text.starts_with('_'));
        if hidden {
            continue;
        }
        let path = directory.join(&name);
        if TableFileFormat::from_path(&path) != Some(TableFileFormat::Parquet) {
            continue;
        }
        if let Some(file) = open_contained(directory, dir, &name)? {
            files.push(file);
        }
    }
    files.sort_by(|left, right| left.path.cmp(&right.path));
    if files.is_empty() {
        return Err(FileSourceError::EmptyDataset { path: directory.to_path_buf() });
    }
    Ok(files)
}

fn open_contained(
    directory: &Path,
    dir: &File,
    name: &std::ffi::OsStr,
) -> Result<Option<HeldFile>, FileSourceError> {
    let path = directory.join(name);
    if !is_direct_name(name) {
        return Err(io_message(
            &path,
            "a dataset entry must name a file directly inside the directory",
        ));
    }
    let file = match open_child(directory, dir, name) {
        Ok(file) => file,
        Err(error) if is_unfollowed_symlink(&error) => return Err(symlink_refused(&path)),
        Err(error) => return Err(io_error(&path, &error)),
    };
    let meta = file.metadata().map_err(|error| io_error(&path, &error))?;
    let kind = meta.file_type();
    if kind.is_symlink() {
        return Err(symlink_refused(&path));
    }
    if !kind.is_file() {
        return Ok(None);
    }
    Ok(Some(HeldFile { path, file }))
}

fn symlink_refused(path: &Path) -> FileSourceError {
    io_message(
        path,
        "a dataset entry must be a regular file directly inside the directory; symbolic links are not followed",
    )
}

pub(super) fn io_error(path: &Path, error: &std::io::Error) -> FileSourceError {
    FileSourceError::Io { path: path.to_path_buf(), message: error.to_string() }
}

fn io_message(path: &Path, message: &str) -> FileSourceError {
    FileSourceError::Io { path: path.to_path_buf(), message: message.to_owned() }
}

#[cfg(unix)]
fn pread(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(buf, offset)
}

#[cfg(windows)]
fn pread(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_read(buf, offset)
}

#[cfg(unix)]
fn is_direct_name(name: &std::ffi::OsStr) -> bool {
    use std::os::unix::ffi::OsStrExt;
    let bytes = name.as_bytes();
    !bytes.is_empty() && bytes != b"." && bytes != b".." && !bytes.contains(&b'/')
}

#[cfg(windows)]
fn is_direct_name(name: &std::ffi::OsStr) -> bool {
    let text = name.to_string_lossy();
    !text.is_empty() && text != "." && text != ".." && !text.contains(['/', '\\'])
}

#[cfg(unix)]
fn is_unfollowed_symlink(error: &io::Error) -> bool {
    error.raw_os_error() == Some(libc::ELOOP)
}

#[cfg(not(unix))]
fn is_unfollowed_symlink(_error: &io::Error) -> bool {
    false
}

#[cfg(unix)]
#[allow(
    unsafe_code,
    reason = "openat with O_NOFOLLOW binds a dataset entry to the admitted directory descriptor"
)]
fn open_child(_directory: &Path, dir: &File, name: &std::ffi::OsStr) -> io::Result<File> {
    use std::ffi::CString;
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::ffi::OsStrExt;

    let c_name = CString::new(name.as_bytes()).map_err(|_| {
        io::Error::new(io::ErrorKind::InvalidInput, "dataset entry name contains a NUL byte")
    })?;
    // SAFETY: `dir` is the admitted directory. `c_name` is one path component, not `.` or
    // `..` and not containing `/`. `O_NOFOLLOW` refuses a symlink instead of resolving it,
    // and `O_NONBLOCK` keeps a fifo from blocking before the file type is checked. The fd
    // is owned by the `File` returned below, which closes it.
    let fd = unsafe {
        libc::openat(
            dir.as_raw_fd(),
            c_name.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `openat` returned a new descriptor owned by this function.
    Ok(unsafe { File::from_raw_fd(fd) })
}

#[cfg(windows)]
fn open_child(directory: &Path, _dir: &File, name: &std::ffi::OsStr) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    // Do not follow a reparse point; the caller rejects symbolic links.
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(directory.join(name))
}
