"""The pinned digest table of the Rust execution audits and its generator."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _rust_digest
import rust_execution_digests

ROOT = Path(__file__).resolve().parents[1]


class PinnedDigestTests(unittest.TestCase):
    def test_table_matches_the_pins_the_audits_name(self):
        self.assertEqual(rust_execution_digests.check_problems(ROOT), [])

    def test_pin_compares_as_its_digest(self):
        pinned = _rust_digest.Pin("audit.name", _rust_digest.sha_hex("x"))
        self.assertTrue(_rust_digest.sha_hex("x") == pinned)
        self.assertTrue(_rust_digest.sha_hex("y") != pinned)
        self.assertFalse(_rust_digest.sha_hex("x") != pinned)

    def test_pin_adopts_only_inside_a_selected_audit(self):
        pinned = _rust_digest.Pin("audit.name", "0" * 64)
        try:
            _rust_digest.adopting(("other.",))
            self.assertFalse(pinned == "1" * 64)
            _rust_digest.adopting(("audit.",))
            self.assertTrue(pinned == "1" * 64)
            self.assertEqual(_rust_digest.adopted(), {"audit.name": "1" * 64})
        finally:
            _rust_digest.adopting(None)

    def test_digest_ignores_whitespace_only(self):
        self.assertEqual(_rust_digest.digest("a  b\n c"), _rust_digest.digest("abc"))
        self.assertNotEqual(_rust_digest.digest("ab"), _rust_digest.digest("ac"))


if __name__ == "__main__":
    unittest.main()
