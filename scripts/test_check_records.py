"""The record entry point fails when any verification or measurement ledger is not current."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import check_records


class Currency(unittest.TestCase):
    def run_main(self, verification=0, measurement=0, definitions=0, argv=()):
        out = io.StringIO()
        with (patch.object(check_records, "verification", return_value=verification) as ver,
              patch.object(check_records, "measurement", return_value=measurement),
              patch.object(check_records, "earning_definitions", return_value=definitions),
              patch.object(check_records, "ledger_rendering", return_value=0),
              patch.object(check_records, "nix_registries", return_value=0),
              redirect_stdout(out)):
            status = check_records.main(list(argv))
        return status, out.getvalue(), ver

    def test_every_ledger_runs_and_any_failure_fails(self):
        for case in ({}, {"verification": 1}, {"measurement": 1}, {"definitions": 1}):
            with self.subTest(case):
                status, out, _ = self.run_main(**case)
                self.assertEqual(status, int(bool(case)))
                self.assertIn("not current" if case else "evidence records: current", out)

    def test_write_current_is_passed_to_the_verification_check(self):
        _, _, ver = self.run_main(argv=["--write-current", "x.json"])
        ver.assert_called_once_with(Path("x.json"))

    def test_current_assertions_are_written_only_when_all_are_current(self):
        records = check_records.verification_ledger()
        rows = "all_verification_rows" if hasattr(records, "all_verification_rows") else "all_verification_rows"
        row = {"evidence_test": "crates/c/tests/t.rs", "evidence_assertion": "a"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "current.json"
            with (patch.object(records, rows, return_value=[row]),
                  patch.object(records, "classify", return_value=([], [row])),
                  patch.object(records, "report_status", return_value=0),
                  redirect_stdout(io.StringIO())):
                self.assertEqual(check_records.verification(path), 0)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), [["crates/c/tests/t.rs", "a"]])
            path.unlink()
            with (patch.object(records, rows, return_value=[row]),
                  patch.object(records, "classify", return_value=([row], [])),
                  patch.object(records, "report_status", return_value=1),
                  redirect_stdout(io.StringIO())):
                self.assertEqual(check_records.verification(path), 1)
            self.assertFalse(path.exists())


class LedgerRendering(unittest.TestCase):
    def ledger(self, root, mutate=False):
        records = check_records.verification_ledger()
        row = {"roles": ["verification"], "commit": "c", "fingerprint": "f", "recorded_at": "t"}
        records.write_records(root, {"a::t::x": row, "a::t::y": row})
        path = root / records.RECORDS
        if mutate:
            text = path.read_text(encoding="utf-8")
            path.write_text(text.replace('commit = "c"', 'commit = "c" ', 1), encoding="utf-8")
            text = path.read_text(encoding="utf-8")
            path.write_text(text.replace('commit = "c" ', 'commit = "c"\n', 1), encoding="utf-8")

    def check(self, mutate):
        with tempfile.TemporaryDirectory() as tmp:
            self.ledger(Path(tmp), mutate)
            with redirect_stdout(io.StringIO()):
                return check_records.ledger_rendering(Path(tmp))

    def test_a_canonical_ledger_passes(self):
        self.assertEqual(self.check(False), 0)

    def test_a_non_canonical_ledger_fails(self):
        self.assertEqual(self.check(True), 1)


if __name__ == "__main__":
    unittest.main()
