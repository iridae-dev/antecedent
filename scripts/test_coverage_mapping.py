"""Decoding a run's executed functions from a binary's coverage mapping."""
import hashlib
import struct
import subprocess
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import coverage_mapping as cm
import evidence_capture as ec


def uleb(value: int) -> bytes:
    out = bytearray()
    while True:
        byte, value = value & 0x7F, value >> 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def counter(index: int) -> int:
    return (index << 2) | 1


def subtract(expression: int) -> int:
    return (expression << 2) | 2


def add(expression: int) -> int:
    return (expression << 2) | 3


def region(encoded: int, delta: int, column: int, lines: int, end_column: int) -> bytes:
    return b"".join(uleb(v) for v in (encoded, delta, column, lines, end_column))


def mapping(files: list[int], expressions: list[tuple[int, int]], regions: list[list[bytes]]) -> bytes:
    out = uleb(len(files)) + b"".join(uleb(f) for f in files)
    out += uleb(len(expressions)) + b"".join(uleb(a) + uleb(b) for a, b in expressions)
    for sub in regions:
        out += uleb(len(sub)) + b"".join(sub)
    return out


def filenames(names: list[str], compress: bool = True) -> bytes:
    body = b"".join(uleb(len(n.encode())) + n.encode() for n in names)
    packed = zlib.compress(body) if compress else b""
    return uleb(len(names)) + uleb(len(body)) + uleb(len(packed)) + (packed or body)


def macho(sections: dict[str, bytes]) -> bytes:
    """A minimal 64-bit Mach-O with one segment holding `sections`, each 8-aligned."""
    header_size = 32 + 72 + 80 * len(sections)
    payload, layout = bytearray(), []
    for name, data in sections.items():
        payload += b"\0" * (-(header_size + len(payload)) % 8)
        layout.append((name, header_size + len(payload), len(data)))
        payload += data
    command = struct.pack("<II16sQQQQIIII", 0x19, 72 + 80 * len(sections), b"__LLVM_COV",
                          0, 0, 0, 0, 0, 0, len(sections), 0)
    for name, offset, size in layout:
        command += struct.pack("<16s16sQQIIIIIIII", name.encode(), b"__LLVM_COV",
                               offset, size, offset, 3, 0, 0, 0, 0, 0, 0)
    head = struct.pack("<IiiIIIII", 0xFEEDFACF, 0, 0, 2, 1, len(command), 0, 0)
    return head + command + bytes(payload)


def covmap(table: bytes, version: int = 6) -> bytes:
    data = struct.pack("<4I", 0, len(table), 0, version) + table
    return data + b"\0" * (-len(data) % 8)


def covfun(records: list[tuple[bytes, int, bytes, bytes]]) -> bytes:
    """`(name, structural hash, filename table, mapping)` records, each 8-aligned."""
    out = bytearray()
    for name, func_hash, table, data in records:
        out += struct.pack("<QIQQ", cm.name_ref(name), len(data), func_hash, cm.name_ref(table)) + data
        out += b"\0" * (-len(out) % 8)
    return bytes(out)


def names_section(names: list[bytes]) -> bytes:
    joined = b"\x01".join(names)
    packed = zlib.compress(joined)
    return uleb(len(joined)) + uleb(len(packed)) + packed


TABLE = filenames(["/build", "/src/a.rs", "/src/b.rs"])

# fn f: file 0 is a.rs with a body region (counter 0), a branch arm (counter 1), an
# else arm (counter 0 - counter 1), a gap and an expansion of file 1 (b.rs), whose
# only region runs on counter 1.
F = mapping([1, 2], [(counter(0), counter(1))], [
    [region(counter(0), 1, 1, 4, 2), region(counter(1), 1, 5, 0, 9),
     region(subtract(0), 1, 5, 0, 9), region(counter(1), 0, 9, 0, 10 | (1 << 31)),
     region((1 << 3) | 4, 1, 5, 0, 12)],
    [region(counter(1), 7, 3, 0, 8)],
])
DUMMY = mapping([1], [], [[region(0, 1, 1, 0, 2)]])


def index(records, names=None, table=TABLE, version=6):
    binary = macho({"__llvm_prf_names": names_section(names or [r[0] for r in records]),
                    "__llvm_covfun": covfun(records), "__llvm_covmap": covmap(table, version)})
    with tempfile.NamedTemporaryFile(delete=False) as handle:
        handle.write(binary)
    try:
        return cm.CoverageIndex(handle.name)
    finally:
        Path(handle.name).unlink()


class DecodingTests(unittest.TestCase):
    def test_executed_functions_match_the_llvm_cov_export_entries(self):
        functions = index([(b"f", 7, TABLE, F)]).functions({cm.name_ref(b"f"): {7: [5, 2]}})
        self.assertEqual(functions, [{"count": 5, "filenames": ["/src/a.rs", "/src/b.rs"], "regions": [
            [1, 1, 5, 2, 5, 0, 0, 0], [2, 5, 2, 9, 2, 0, 0, 0], [3, 5, 3, 9, 3, 0, 0, 0],
            [3, 9, 3, 10, 2, 0, 0, 3], [4, 5, 4, 12, 2, 0, 1, 1], [7, 3, 7, 8, 2, 1, 0, 0]]}])
        coverage = ec.region_coverage({"data": [{"functions": functions}]})
        self.assertEqual(coverage, {"/src/a.rs": {(1, 1), (2, 5), (3, 5)}, "/src/b.rs": {(7, 3)}})

    def test_a_function_is_found_by_name_and_structural_hash_only(self):
        coverage = index([(b"f", 7, TABLE, F)])
        self.assertEqual(coverage.functions({cm.name_ref(b"f"): {8: [5, 2]}}), [])
        self.assertEqual(coverage.functions({cm.name_ref(b"g"): {7: [5, 2]}}), [])

    def test_a_counter_outside_the_profile_skips_the_function(self):
        self.assertEqual(index([(b"f", 7, TABLE, F)]).functions({cm.name_ref(b"f"): {7: [5]}}), [])

    def test_a_real_record_replaces_a_dummy_and_not_the_reverse(self):
        profile = {cm.name_ref(b"f"): {7: [5, 2]}}
        self.assertEqual(len(index([(b"f", 0, TABLE, DUMMY), (b"f", 7, TABLE, F)]).functions(profile)), 1)
        self.assertEqual(index([(b"f", 7, TABLE, F), (b"f", 0, TABLE, DUMMY)]).functions(profile)[0]["count"], 5)
        self.assertEqual(index([(b"f", 9, TABLE, F), (b"f", 7, TABLE, F)]).functions(profile), [])

    def test_whole_line_regions_span_the_line(self):
        data = mapping([1], [], [[region(counter(0), 3, 0, 0, 0)]])
        functions = index([(b"f", 1, TABLE, data)]).functions({cm.name_ref(b"f"): {1: [4]}})
        self.assertEqual(functions[0]["regions"], [[3, 1, 3, (1 << 32) - 1, 4, 0, 0, 0]])

    def test_what_the_reader_does_not_reproduce_needs_llvm_cov(self):
        with self.assertRaises(cm.Unsupported):
            index([(b"f", 7, TABLE, F)], names=[b"other"])
        with self.assertRaises(cm.Unsupported):
            index([(b"f", 7, TABLE, F)], version=3)
        with self.assertRaises(cm.Unsupported):
            index([(b"f", 7, TABLE, F)], table=filenames(["/build", "src/a.rs", "/src/b.rs"]))
        decision = mapping([1], [], [[region(5 << 3, 1, 1, 0, 2)]])
        with self.assertRaises(cm.Unsupported):
            index([(b"f", 1, TABLE, decision)]).functions({cm.name_ref(b"f"): {1: [1]}})
        self.assertIsNone(cm.index_for("/nonexistent/binary"))

    def test_uncompressed_filename_tables_are_read(self):
        table = filenames(["/build", "/src/a.rs"], compress=False)
        data = mapping([1], [], [[region(counter(0), 1, 1, 0, 2)]])
        functions = index([(b"f", 1, table, data)], table=table).functions({cm.name_ref(b"f"): {1: [1]}})
        self.assertEqual(functions[0]["filenames"], ["/src/a.rs"])


class TextProfileTests(unittest.TestCase):
    def test_records_are_keyed_by_name_reference_and_hash(self):
        text = "f\n# Func Hash:\n7\n# Num Counters:\n2\n# Counter Values:\n5\n2\n\n" \
               "f\n# Func Hash:\n8\n# Num Counters:\n1\n# Counter Values:\n0\n"
        self.assertEqual(cm.read_text_profile(text), {cm.name_ref(b"f"): {7: [5, 2], 8: [0]}})

    def test_value_or_bitmap_data_needs_llvm_cov(self):
        text = "f\n# Func Hash:\n7\n# Num Counters:\n1\n# Counter Values:\n5\n# Num Bitmap Bytes:\n$1\n"
        with self.assertRaises(cm.Unsupported):
            cm.read_text_profile(text)
        with self.assertRaises(cm.Unsupported):
            cm.read_text_profile(":ir\n" + text)


class InstrumentedRunTests(unittest.TestCase):
    def run_with(self, index):
        seen = []

        def fake(cmd, **kwargs):
            seen.append(cmd)
            if cmd[0] == "/bin/t":
                Path(kwargs["env"]["LLVM_PROFILE_FILE"]).write_bytes(b"raw")
                return subprocess.CompletedProcess(cmd, 0, "test result: ok. 1 passed", "")
            if "--text" in cmd:
                Path(cmd[-1]).write_text(
                    "f\n# Func Hash:\n7\n# Num Counters:\n2\n# Counter Values:\n5\n2\n",
                    encoding="utf-8",
                )
            if cmd[1] == "export":
                return subprocess.CompletedProcess(cmd, 0, '{"data": []}', "")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with patch("coverage_mapping.index_for", return_value=index), tempfile.TemporaryDirectory() as tmp:
            result = ec.instrumented_run("/bin/t", [], cwd=Path(tmp), env={}, run=fake,
                                         tools={"llvm-profdata": "profdata", "llvm-cov": "cov"})
        return result, [cmd[1] for cmd in seen[1:]]

    def test_a_mapped_binary_needs_no_export(self):
        (status, _, coverage, problem), steps = self.run_with(index([(b"f", 7, TABLE, F)]))
        self.assertEqual((status, problem, steps), (0, None, ["merge"]))
        self.assertEqual(coverage, {"/src/a.rs": {(1, 1), (2, 5), (3, 5)}, "/src/b.rs": {(7, 3)}})

    def test_an_unmapped_binary_is_exported_by_llvm_cov(self):
        (_, _, coverage, problem), steps = self.run_with(None)
        self.assertEqual((coverage, problem, steps), ({}, None, ["merge", "export"]))


if __name__ == "__main__":
    unittest.main()


class IndexCacheTests(unittest.TestCase):
    def test_interleaved_binaries_within_the_cache_are_indexed_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            binaries = []
            for n in range(cm.CACHE_SIZE + 1):
                path = Path(tmp) / f"bin{n}"
                path.write_bytes(b"x" * (n + 1))
                binaries.append(str(path))
            saved = dict(cm._CACHE)
            cm._CACHE.clear()
            try:
                with patch.object(cm, "CoverageIndex", side_effect=lambda binary: binary):
                    before = cm.BUILT[0]
                    kept = binaries[: cm.CACHE_SIZE]
                    for _ in range(3):
                        for binary in kept:
                            self.assertEqual(cm.index_for(binary), binary)
                    self.assertEqual(cm.BUILT[0] - before, cm.CACHE_SIZE)
                    # One more binary drops the least recently used one only.
                    cm.index_for(kept[0])
                    cm.index_for(binaries[-1])
                    cm.index_for(kept[0])
                    self.assertEqual(cm.BUILT[0] - before, cm.CACHE_SIZE + 1)
                    cm.index_for(kept[1])
                    self.assertEqual(cm.BUILT[0] - before, cm.CACHE_SIZE + 2)
            finally:
                cm._CACHE.clear()
                cm._CACHE.update(saved)
