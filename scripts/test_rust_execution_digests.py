"""The pinned digest table of the Rust execution audits and its generator."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import _paths  # noqa: F401
import _rust_digest
import rust_execution_digests

ROOT = Path(__file__).resolve().parents[1]


class PinnedDigestTests(unittest.TestCase):
    def test_table_matches_the_pins_the_audits_name(self):
        self.assertEqual(rust_execution_digests.check_problems(ROOT), [])

    def test_overlapping_readers_visit_only_a_unique_compiler_definition(self):
        import rust_execution_typed_transport as transport

        fn = Mock(audit_key="reader")
        fn.name = "reader"
        definition = Mock(source=transport._FACADE)
        definition.text.return_value = "pub fn reader() { checked() }"
        with (
            patch("gate_compiled_path.Snapshots") as snapshots,
            patch("rust_execution_sources.RustExecutionSources.from_checkout") as index,
            patch("rust_execution_shared_readers.classify_shared_reader") as shared,
            patch("rust_execution_typed_transport.classify_typed_transport") as typed,
        ):
            snapshots.return_value.fns = [fn, fn, fn]
            index.return_value.resolve.side_effect = [[], [definition, definition], [definition]]
            rust_execution_digests._visit_overlapping_readers(ROOT)
            definition.text.assert_called_once_with(ROOT)
            shared.assert_called_once()
            typed.assert_called_once_with(*shared.call_args.args)
            self.assertIn("checked()", shared.call_args.args[-1])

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
            _rust_digest.commit_offers()
            self.assertEqual(_rust_digest.adopted(), {})
            _rust_digest.adopting(("audit.",))
            self.assertFalse(pinned == "1" * 64)
            _rust_digest.commit_offers()
            self.assertEqual(_rust_digest.adopted(), {"audit.name": "1" * 64})
        finally:
            _rust_digest.adopting(None)

    def test_digest_ignores_whitespace_only(self):
        self.assertEqual(_rust_digest.digest("a  b\n c"), _rust_digest.digest("abc"))
        self.assertNotEqual(_rust_digest.digest("ab"), _rust_digest.digest("ac"))

    def test_new_pin_can_only_adopt_an_existing_source_body(self):
        with patch.object(_rust_digest, "_TABLE", {}):
            with self.assertRaises(KeyError):
                _rust_digest.pin("audit.new")
            try:
                _rust_digest.adopting(("audit.",))
                pinned = _rust_digest.pin("audit.new")
                self.assertNotEqual(pinned, _rust_digest.sha_hex(""))
                self.assertFalse(pinned == _rust_digest.sha_hex("some source"))
                _rust_digest.commit_offers()
                self.assertEqual(_rust_digest.adopted(), {"audit.new": _rust_digest.sha_hex("some source")})
            finally:
                _rust_digest.adopting(None)


class WriteAuditTests(unittest.TestCase):
    """`--write --audit NAME` against a table of its own."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.root, ignore_errors=True))
        (self.root / "scripts").mkdir()
        (self.root / "engineering").mkdir()
        self.table = {
            "alpha.one": _rust_digest.sha_hex("one"),
            "alpha.two": _rust_digest.sha_hex("two"),
            "beta.one": _rust_digest.sha_hex("beta-one"),
        }
        for audit in ("alpha", "beta"):
            names = [key.partition(".")[2] for key in self.table if key.startswith(audit + ".")]
            body = "".join(f'pin("{audit}.{name}")\n' for name in names)
            (self.root / "scripts" / f"rust_execution_{audit}.py").write_text(body, encoding="utf-8")
        (self.root / "engineering" / "rust_execution_digests.json").write_text(
            _rust_digest.render_table(self.table), encoding="utf-8"
        )

    def _write(self, audits, live):
        """Run `write_table` with an audit that compares each pin with its live text."""

        def audit(root):
            for key, text in live.items():
                # The comparison is the audit: a Pin records that it was visited when compared.
                bool(_rust_digest.Pin(key, self.table[key]) == _rust_digest.sha_hex(text))
            return []

        fake = type(sys)("gate_compiled_path")
        fake.compiled_path_problems = audit
        with patch.dict(sys.modules, {"gate_compiled_path": fake}), patch.object(
            _rust_digest, "_TABLE", dict(self.table)
        ):
            code = rust_execution_digests.write_table(audits, self.root)
        written = json.loads((self.root / "engineering" / "rust_execution_digests.json").read_text(encoding="utf-8"))
        return code, written

    def test_only_the_named_audit_adopts_a_changed_text(self):
        code, written = self._write(["alpha"], {"alpha.one": "one-edited", "beta.one": "beta-edited"})
        self.assertEqual(code, 0)
        self.assertEqual(written["alpha.one"], _rust_digest.sha_hex("one-edited"))
        self.assertEqual(written["beta.one"], self.table["beta.one"])
        self.assertEqual(written["alpha.two"], self.table["alpha.two"])

    def test_a_pin_never_adopts_the_digest_of_another_pin_of_its_audit(self):
        code, written = self._write(["alpha"], {"alpha.one": "two"})
        self.assertEqual(code, 0)
        self.assertEqual(written, self.table)

    def test_an_unknown_audit_is_refused_without_writing(self):
        code, written = self._write(["gamma"], {})
        self.assertEqual(code, 2)
        self.assertEqual(written, self.table)

    def test_one_text_compared_with_several_pins_does_not_overwrite_the_first(self):
        code, written = self._write(["alpha"], {"alpha.one": "edited", "alpha.two": "edited"})
        self.assertEqual(code, 0)
        self.assertEqual(written, self.table)

    def test_an_existing_match_prevents_adopting_another_compared_source(self):
        def audit(root):
            pin = _rust_digest.Pin("alpha.one", self.table["alpha.one"])
            self.assertTrue(pin == _rust_digest.sha_hex("one"))
            self.assertFalse(pin == _rust_digest.sha_hex("different source"))
            return []

        fake = type(sys)("gate_compiled_path")
        fake.compiled_path_problems = audit
        with patch.dict(sys.modules, {"gate_compiled_path": fake}), patch.object(
            _rust_digest, "_TABLE", dict(self.table)
        ):
            self.assertEqual(rust_execution_digests.write_table(["alpha"], self.root), 0)
        written = json.loads((self.root / "engineering" / "rust_execution_digests.json").read_text(encoding="utf-8"))
        self.assertEqual(written["alpha.one"], self.table["alpha.one"])

    def test_pins_of_one_unedited_text_all_refresh(self):
        shared = _rust_digest.sha_hex("same")
        self.table["alpha.one"] = shared
        self.table["alpha.two"] = shared
        (self.root / "engineering" / "rust_execution_digests.json").write_text(
            _rust_digest.render_table(self.table), encoding="utf-8"
        )
        code, written = self._write(["alpha"], {"alpha.one": "same-edited", "alpha.two": "same-edited"})
        self.assertEqual(code, 0)
        self.assertEqual(written["alpha.one"], _rust_digest.sha_hex("same-edited"))
        self.assertEqual(written["alpha.two"], _rust_digest.sha_hex("same-edited"))
        self.assertEqual(written["beta.one"], _rust_digest.sha_hex("beta-one"))

    def test_a_pin_only_an_unedited_text_refreshes_is_not_left_behind(self):
        self.table["alpha.extra"] = _rust_digest.sha_hex("extra")
        (self.root / "scripts" / "rust_execution_alpha.py").write_text(
            'pin("alpha.one")\npin("alpha.two")\npin("alpha.extra")\n', encoding="utf-8"
        )
        (self.root / "engineering" / "rust_execution_digests.json").write_text(
            _rust_digest.render_table(self.table), encoding="utf-8"
        )

        def audit(root):
            return []

        fake = type(sys)("gate_compiled_path")
        fake.compiled_path_problems = audit
        with patch.dict(sys.modules, {"gate_compiled_path": fake}), patch.object(
            _rust_digest, "_TABLE", dict(self.table)
        ):
            code = rust_execution_digests.write_table(
                ["alpha"], self.root, unedited={"alpha.extra": "extra-edited"}
            )
        written = json.loads((self.root / "engineering" / "rust_execution_digests.json").read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        self.assertEqual(written["alpha.extra"], _rust_digest.sha_hex("extra-edited"))
        self.assertEqual(written["alpha.one"], self.table["alpha.one"])
        self.assertEqual(written["alpha.two"], self.table["alpha.two"])


if __name__ == "__main__":
    unittest.main()
