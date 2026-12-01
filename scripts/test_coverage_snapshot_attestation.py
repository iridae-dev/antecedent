"""Generated snapshots preserve timestamps and use only live attestations."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import calibration_status
import generate_support_matrix_docs as generator

write_generated = generator.write_text  # the generator's own writer, not pathlib's


class GeneratedWriteTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.destination = Path(self.temp.name) / "generated.txt"

    def pin_mtime(self, path):
        os.utime(path, ns=(1_000_000_000, 1_000_000_000))
        return path.stat().st_mtime_ns

    def test_write_generated_writes_only_when_the_bytes_differ(self):
        # (name, existing bytes or None, new content, destination passed as a str, written length,
        #  expected final bytes, mtime: "kept", "changed" or None when unchecked)
        cases = [
            (
                "identical utf-8 preserves mtime and character count",
                "known truth: α\n".encode("utf-8"), "known truth: α\n", False, len("known truth: α\n"),
                "known truth: α\n".encode("utf-8"), "kept",
            ),
            ("changed content is written", b"old\n", "new\n", False, 4, b"new\n", "changed"),
            ("a missing output is created", None, "α\n", True, None, "α\n".encode(), None),
            (
                "line ending differences are not treated as identical",
                b"value\r\n", "value\n", False, None, b"value\n", None,
            ),
        ]
        for name, existing, content, as_str, length, final, mtime in cases:
            with self.subTest(name):
                self.destination.unlink(missing_ok=True)
                before = None
                if existing is not None:
                    self.destination.write_bytes(existing)
                    before = self.pin_mtime(self.destination)
                written = write_generated(str(self.destination) if as_str else self.destination, content)
                if length is not None:
                    self.assertEqual(written, length, name)
                self.assertEqual(self.destination.read_bytes(), final, name)
                if mtime == "kept":
                    self.assertEqual(self.destination.stat().st_mtime_ns, before, name)
                elif mtime == "changed":
                    self.assertNotEqual(self.destination.stat().st_mtime_ns, before, name)

    def test_snapshot_format_is_deterministic_and_unchanged_mtime_is_preserved(self):
        snapshot = Path(self.temp.name) / "nested" / "snapshot.json"
        payload = {"label": "α", "values": [1, None]}
        expected = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        generator.write_snapshot(snapshot, payload)
        self.assertEqual(snapshot.read_bytes(), expected)
        before = self.pin_mtime(snapshot)
        generator.write_snapshot(snapshot, payload)
        self.assertEqual(snapshot.stat().st_mtime_ns, before)
        generator.write_snapshot(snapshot, {**payload, "label": "changed"})
        self.assertEqual(json.loads(snapshot.read_bytes()), {**payload, "label": "changed"})
        self.assertNotEqual(snapshot.stat().st_mtime_ns, before)


class SnapshotAttestationTests(unittest.TestCase):
    """The snapshot's attesting ids are the live `current` set and nothing cached."""

    def test_attesting_ids_come_only_from_the_live_current_set(self):
        cases = [
            ("live current set is the only authority", {"return_value": ["cov.current"]}, ["cov.current"]),
            ("an empty live set attests nothing", {"return_value": []}, []),
            ("an unreadable tree attests nothing", {"side_effect": OSError("no cargo")}, []),
        ]
        for name, behaviour, expected in cases:
            with self.subTest(name), patch.object(calibration_status, "current_ids", **behaviour):
                self.assertEqual(generator.attesting_record_ids(), expected, name)


if __name__ == "__main__":
    unittest.main()
