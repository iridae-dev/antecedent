"""The functions one instrumented run executed, read from the binary's coverage mapping.

`llvm-cov export` decodes the mapping of every function in a binary and renders all of
them, executed or not, on every run: hundreds of thousands of functions, seconds of
work and gigabytes of memory per run of a large test binary. A run only ever reports
the functions its profile has counters for, and a function without counters has an
execution count of zero, which `evidence_capture.region_coverage` drops. So this
module indexes a binary's coverage mapping once per process and, per run, decodes the
mapping of just the functions in the run's profile, returning the same `functions`
entries `llvm-cov export` would for them.

It follows LLVM's reader (`CoverageMappingReader.cpp`, `CoverageMapping.cpp`): the
`__llvm_covmap` filename tables, the `__llvm_covfun` function records deduplicated by
name (a real record replaces a dummy one), counters looked up by name and structural
hash, counter expressions, the expansion-region count pass, and the function count
taken from its first non-branch region. Anything outside what it reproduces exactly
(an unknown object or mapping version, MC/DC regions, a relative filename, a profile
with value or bitmap data) raises `Unsupported`, and the caller uses `llvm-cov export`.
"""
from __future__ import annotations

import hashlib
import mmap
import os
import struct
import threading
import zlib
from pathlib import Path


class Unsupported(Exception):
    """The binary or profile needs `llvm-cov export`."""


# CovMapVersion values (zero-based): Version6 (5) separates the compilation directory,
# Version7 (6) adds MC/DC regions, Version8 (7) extends their parameters.
_VERSIONS = frozenset({5, 6, 7})
# CounterMappingRegion kinds.
_CODE, _EXPANSION, _SKIPPED, _GAP, _BRANCH, _MCDC_DECISION, _MCDC_BRANCH = range(7)
_UINT_MAX = (1 << 32) - 1
_U64 = 1 << 64
_I64_MAX = (1 << 63) - 1


def name_ref(name: bytes) -> int:
    """The MD5 name reference LLVM keys function records by."""
    return int.from_bytes(hashlib.md5(name).digest()[:8], "little")


def _uleb(data, pos: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        if pos >= len(data):
            raise Unsupported("truncated LEB128")
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, pos
        shift += 7


def _sections(data) -> dict[str, tuple[int, int, int]]:
    """Section name -> (file offset, size, address) of a 64-bit little-endian Mach-O or ELF."""
    magic = bytes(data[:4])
    found: dict[str, tuple[int, int, int]] = {}
    if magic == b"\xcf\xfa\xed\xfe":
        ncmds = struct.unpack_from("<I", data, 16)[0]
        pos = 32
        for _ in range(ncmds):
            cmd, size = struct.unpack_from("<II", data, pos)
            if cmd == 0x19:  # LC_SEGMENT_64
                nsects = struct.unpack_from("<I", data, pos + 64)[0]
                for i in range(nsects):
                    at = pos + 72 + 80 * i
                    name = bytes(data[at:at + 16]).rstrip(b"\0").decode()
                    addr, length, offset = struct.unpack_from("<QQI", data, at + 32)
                    found[name] = (offset, length, addr)
            pos += size
        return found
    if magic == b"\x7fELF" and data[4] == 2 and data[5] == 1:
        shoff = struct.unpack_from("<Q", data, 0x28)[0]
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
        headers = [struct.unpack_from("<IIQQQQ", data, shoff + i * shentsize) for i in range(shnum)]
        names = headers[shstrndx][4]
        for name_at, _type, _flags, addr, offset, length in headers:
            end = data.find(b"\0", names + name_at)
            found[bytes(data[names + name_at:end]).decode()] = (offset, length, addr)
        return found
    raise Unsupported("not a 64-bit little-endian Mach-O or ELF object")


def _names(data) -> set[int]:
    """Name references of every function name in `__llvm_prf_names`."""
    refs: set[int] = set()
    pos = 0
    while pos < len(data):
        if data[pos] == 0:  # padding between name blobs
            pos += 1
            continue
        uncompressed, pos = _uleb(data, pos)
        compressed, pos = _uleb(data, pos)
        if compressed:
            blob = zlib.decompress(bytes(data[pos:pos + compressed]))
            if len(blob) != uncompressed:
                raise Unsupported("function names decompress to an unexpected length")
            pos += compressed
        else:
            blob = bytes(data[pos:pos + uncompressed])
            pos += uncompressed
        md5 = hashlib.md5
        refs.update(int.from_bytes(md5(name).digest()[:8], "little") for name in blob.split(b"\x01"))
    return refs


def _filenames(data: bytes) -> list[str]:
    """One translation unit's filename table: the compilation directory, then absolute paths."""
    count, pos = _uleb(data, 0)
    if not count:
        raise Unsupported("empty filename table")
    uncompressed, pos = _uleb(data, pos)
    compressed, pos = _uleb(data, pos)
    if compressed:
        data, pos = zlib.decompress(data[pos:pos + compressed]), 0
        if len(data) != uncompressed:
            raise Unsupported("filenames decompress to an unexpected length")
    names = []
    for _ in range(count):
        length, pos = _uleb(data, pos)
        names.append(data[pos:pos + length].decode())
        pos += length
    # LLVM joins a relative name to the compilation directory and removes dots; only
    # absolute names are read here.
    if any(not name.startswith("/") for name in names[1:]):
        raise Unsupported("relative filename in the coverage mapping")
    return names


def _is_dummy(mapping: bytes) -> bool:
    """LLVM's dummy record: one file, no expressions, one region with a zero counter."""
    files, pos = _uleb(mapping, 0)
    if files != 1:
        return False
    _, pos = _uleb(mapping, pos)
    expressions, pos = _uleb(mapping, pos)
    if expressions:
        return False
    regions, pos = _uleb(mapping, pos)
    if regions != 1:
        return False
    return _uleb(mapping, pos)[0] == 0


class _Function:
    __slots__ = ("files", "expressions", "regions")

    def __init__(self, mapping: bytes, table: list[str]):
        files, pos = _uleb(mapping, 0)
        self.files = []
        for _ in range(files):
            index, pos = _uleb(mapping, pos)
            if index >= len(table):
                raise Unsupported("filename index out of range")
            self.files.append(table[index])
        count, pos = _uleb(mapping, pos)
        # Expressions default to subtraction; a reference to one sets its kind.
        self.expressions = [[0, None, None] for _ in range(count)]
        for expression in self.expressions:
            expression[1], pos = self._counter(mapping, pos)
            expression[2], pos = self._counter(mapping, pos)
        # [kind, counter, false counter, file, expanded file, line, column, end line, end column]
        self.regions: list[list] = []
        for file in range(files):
            pos = self._sub_array(mapping, pos, file, files)
        if pos != len(mapping):
            raise Unsupported("trailing bytes in a function mapping")
        # An expansion region counts as the first region of the file it expands,
        # propagated through nested expansions.
        for _ in range(files):
            expanding: dict[int, list] = {}
            for region in self.regions:
                if region[0] == _EXPANSION:
                    expanding[region[4]] = region
            for region in self.regions:
                outer = expanding.pop(region[3], None)
                if outer is not None:
                    outer[1] = region[1]

    def _decode(self, value: int):
        tag, index = value & 3, value >> 2
        if tag == 0:
            return None
        if tag == 1:
            return ("c", index)
        if index >= len(self.expressions):
            raise Unsupported("counter expression out of range")
        self.expressions[index][0] = tag - 2  # 0 subtract, 1 add
        return ("e", index)

    def _counter(self, mapping: bytes, pos: int):
        value, pos = _uleb(mapping, pos)
        return self._decode(value), pos

    def _sub_array(self, mapping: bytes, pos: int, file: int, files: int) -> int:
        count, pos = _uleb(mapping, pos)
        line = 0
        for _ in range(count):
            encoded, pos = _uleb(mapping, pos)
            kind, counter, false_counter, expanded = _CODE, None, None, 0
            if encoded & 3:
                counter = self._decode(encoded)
            elif encoded & 4:
                kind, expanded = _EXPANSION, encoded >> 3
                if expanded >= files:
                    raise Unsupported("expanded file out of range")
            else:
                region_kind = encoded >> 3
                if region_kind == _SKIPPED:
                    kind = _SKIPPED
                elif region_kind == _BRANCH:
                    kind = _BRANCH
                    counter, pos = self._counter(mapping, pos)
                    false_counter, pos = self._counter(mapping, pos)
                elif region_kind != _CODE:
                    raise Unsupported(f"region kind {region_kind}")
            delta, pos = _uleb(mapping, pos)
            column, pos = _uleb(mapping, pos)
            lines, pos = _uleb(mapping, pos)
            end_column, pos = _uleb(mapping, pos)
            if max(delta, column, lines, end_column) > _UINT_MAX:
                raise Unsupported("region location out of range")
            line += delta
            if end_column & (1 << 31):
                kind, end_column = _GAP, end_column & ~(1 << 31)
            if column == 0 and end_column == 0:
                column, end_column = 1, _UINT_MAX
            if (line, column) > (line + lines, end_column):
                raise Unsupported("region ends before it starts")
            self.regions.append([kind, counter, false_counter, file, expanded,
                                 line, column, line + lines, end_column])
        return pos

    def export(self, counts: list[int]) -> dict | None:
        """The function's `llvm-cov export` entry under `counts`, or `None` where LLVM skips it."""
        memo: dict[int, int] = {}

        def evaluate(counter) -> int | None:
            if counter is None:
                return 0
            if counter[0] == "c":
                return counts[counter[1]] if counter[1] < len(counts) else None
            stack = [counter[1]]
            while stack:
                top = stack[-1]
                if top in memo:
                    stack.pop()
                    continue
                kind, left, right = self.expressions[top]
                values, pending = [], False
                for side in (left, right):
                    if side is None:
                        values.append(0)
                    elif side[0] == "c":
                        if side[1] >= len(counts):
                            return None
                        values.append(counts[side[1]])
                    elif side[1] in memo:
                        values.append(memo[side[1]])
                    else:
                        if side[1] in stack:
                            raise Unsupported("cyclic counter expression")
                        stack.append(side[1])
                        pending = True
                if not pending:
                    stack.pop()
                    value = values[0] + values[1] if kind else values[0] - values[1]
                    # int64 arithmetic, as LLVM evaluates.
                    memo[top] = (value + (1 << 63)) % _U64 - (1 << 63)
            return memo[counter[1]]

        regions, count = [], None
        for kind, counter, false_counter, file, expanded, line, column, end_line, end_column in self.regions:
            value = evaluate(counter)
            if value is None or evaluate(false_counter) is None:
                return None
            if kind == _BRANCH:
                continue
            value = min(value % _U64, _I64_MAX)
            if count is None:
                count = value
            regions.append([line, column, end_line, end_column, value, file, expanded, kind])
        return {"count": count or 0, "filenames": list(self.files), "regions": regions}


class CoverageIndex:
    """One binary's coverage mapping, indexed by function name reference."""

    def __init__(self, binary: str):
        with open(binary, "rb") as handle, \
                mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
            self._read(data)

    def _read(self, data) -> None:
        sections = _sections(data)
        if "__llvm_covmap" not in sections or "__llvm_covfun" not in sections \
                or "__llvm_prf_names" not in sections:
            raise Unsupported("no coverage mapping sections")
        offset, size, addr = sections["__llvm_covmap"]
        self._tables: dict[int, list[str]] = {}
        version, pos = None, 0
        while pos < size:
            records, filenames_size, coverage_size, header_version = struct.unpack_from("<4I", data, offset + pos)
            if header_version not in _VERSIONS or records or coverage_size \
                    or version not in (None, header_version):
                raise Unsupported(f"coverage mapping version {header_version}")
            version = header_version
            raw = bytes(data[offset + pos + 16:offset + pos + 16 + filenames_size])
            self._tables.setdefault(name_ref(raw), _filenames(raw))
            pos += 16 + filenames_size
            pos += -(addr + pos) % 8
        names_offset, names_size, _ = sections["__llvm_prf_names"]
        known = _names(data[names_offset:names_offset + names_size])
        offset, size, addr = sections["__llvm_covfun"]
        # The function records, copied out of the mapping once: decoding reads them per run.
        data, offset = data[offset:offset + size], 0
        self._covfun = data
        header = struct.Struct("<QIQQ")
        self._records: dict[int, tuple[int, int, int, int]] = {}
        pos = 0
        while pos < size:
            if pos + header.size > size:
                raise Unsupported("truncated function record")
            ref, length, func_hash, filenames_ref = header.unpack_from(data, offset + pos)
            start = offset + pos + header.size
            if pos + header.size + length > size:
                raise Unsupported("function record overruns its section")
            if filenames_ref not in self._tables:
                raise Unsupported("function record without a filename table")
            record = (func_hash, start, length, filenames_ref)
            old = self._records.get(ref)
            if old is None:
                if ref not in known:
                    raise Unsupported("function record without a name")
                self._records[ref] = record
            elif old[0] == 0 and _is_dummy(data[old[1]:old[1] + old[2]]) \
                    and not (func_hash == 0 and _is_dummy(data[start:start + length])):
                self._records[ref] = record
            pos += header.size + length
            pos += -(addr + pos) % 8

    def functions(self, profile: dict[int, dict[int, list[int]]]) -> list[dict]:
        """`llvm-cov export` function entries of every function the profile has counters for.

        `profile` maps name reference -> structural hash -> counters. A function whose
        name the profile lacks has zero counts, and one whose hash it lacks is skipped:
        neither contributes an executed region, so neither is returned."""
        out = []
        for ref, by_hash in profile.items():
            record = self._records.get(ref)
            if record is None or record[0] not in by_hash:
                continue
            func_hash, start, length, filenames_ref = record
            function = _Function(self._covfun[start:start + length], self._tables[filenames_ref])
            entry = function.export(by_hash[func_hash])
            if entry is not None:
                out.append(entry)
        return out


def read_text_profile(text: str) -> dict[int, dict[int, list[int]]]:
    """Name reference -> structural hash -> counters, from `llvm-profdata merge --text`."""
    lines = text.split("\n")
    profile: dict[int, dict[int, list[int]]] = {}
    i = 0
    while i < len(lines):
        if not lines[i]:
            i += 1
            continue
        name = lines[i]
        if name.startswith((":", "#")) or lines[i + 1:i + 2] != ["# Func Hash:"] \
                or lines[i + 3:i + 4] != ["# Num Counters:"] or lines[i + 5:i + 6] != ["# Counter Values:"]:
            raise Unsupported("unexpected text profile layout")
        func_hash, counters = int(lines[i + 2]), int(lines[i + 4])
        values = [int(value) for value in lines[i + 6:i + 6 + counters]]
        i += 6 + counters
        if len(values) != counters or (i < len(lines) and lines[i]):
            raise Unsupported("text profile record with value or bitmap data")
        by_hash = profile.setdefault(name_ref(name.encode()), {})
        if func_hash in by_hash:
            raise Unsupported("duplicate profile record")
        by_hash[func_hash] = values
    return profile


_CACHE: dict[tuple[str, int, int], CoverageIndex | None] = {}
_CACHE_LOCK = threading.Lock()
# Indexes a worker keeps, least recently used dropped first. A run queues its tasks longest
# first across many binaries, so a worker meets the same few binaries again and again; with
# two kept, nearly every task rebuilt its binary's index (most of a second each).
CACHE_SIZE = 6
# Indexes built, for tests that bound them.
BUILT = [0]


def index_for(binary: str) -> CoverageIndex | None:
    """The binary's index, built once per process (the last `CACHE_SIZE` binaries used are
    kept); `None` when it needs `llvm-cov export`."""
    try:
        stat = os.stat(binary)
    except OSError:
        return None
    key = (str(Path(binary)), stat.st_size, stat.st_mtime_ns)
    with _CACHE_LOCK:
        if key not in _CACHE:
            BUILT[0] += 1
            try:
                index = CoverageIndex(binary)
            except (Unsupported, OSError, ValueError, struct.error, zlib.error, UnicodeDecodeError):
                index = None
            while len(_CACHE) >= CACHE_SIZE:
                _CACHE.pop(next(iter(_CACHE)))
            _CACHE[key] = index
        else:
            _CACHE[key] = _CACHE.pop(key)  # most recently used last
        return _CACHE[key]
