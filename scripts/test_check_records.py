"""The record-currency entry point fails when any ledger is not current."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import check_records


class Currency(unittest.TestCase):
    def run_main(self, scientific=0, calibration=0, definitions=0, argv=()):
        out = io.StringIO()
        with (patch.object(check_records, "scientific", return_value=scientific) as sci,
              patch.object(check_records, "calibration", return_value=calibration),
              patch.object(check_records, "earning_definitions", return_value=definitions),
              redirect_stdout(out)):
            status = check_records.main(list(argv))
        return status, out.getvalue(), sci

    def test_every_ledger_runs_and_any_failure_fails(self):
        for case in ({}, {"scientific": 1}, {"calibration": 1}, {"definitions": 1}):
            with self.subTest(case):
                status, out, _ = self.run_main(**case)
                self.assertEqual(status, int(bool(case)))
                self.assertIn("not current" if case else "evidence records: current", out)

    def test_write_current_is_passed_to_the_scientific_check(self):
        _, _, sci = self.run_main(argv=["--write-current", "x.json"])
        sci.assert_called_once_with(Path("x.json"))

    def test_current_assertions_are_written_only_when_all_are_current(self):
        import scientific_records

        row = {"evidence_test": "crates/c/tests/t.rs", "evidence_assertion": "a"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "current.json"
            with (patch.object(scientific_records, "all_scientific_rows", return_value=[row]),
                  patch.object(scientific_records, "classify", return_value=([], [row])),
                  patch.object(scientific_records, "report_status", return_value=0),
                  redirect_stdout(io.StringIO())):
                self.assertEqual(check_records.scientific(path), 0)
            self.assertEqual(json.loads(path.read_text()), [["crates/c/tests/t.rs", "a"]])
            path.unlink()
            with (patch.object(scientific_records, "all_scientific_rows", return_value=[row]),
                  patch.object(scientific_records, "classify", return_value=([row], [])),
                  patch.object(scientific_records, "report_status", return_value=1),
                  redirect_stdout(io.StringIO())):
                self.assertEqual(check_records.scientific(path), 1)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
