import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import collect_coverage_records as collector


class CollectionDecisionRequired(unittest.TestCase):
    def test_marker_free_records_refused_and_diagnostics_are_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "family.p0.log"
            def write(record, context=True):
                log.write_text(("measurement-decision-context {}\n" if context else "") +
                               "measurement-record " + json.dumps(record) + "\n", encoding="utf-8")
            write({"id":"x"}, False)
            with self.assertRaises(SystemExit):
                collector.require_frozen_collection_decisions([log])
            write({"id":"x"})
            with self.assertRaises(SystemExit):
                collector.require_frozen_collection_decisions([log])
            write({"id":"x", "role":"named_boundary"})
            collector.require_frozen_collection_decisions([log])
            write({"id":"x", "decision_protocol":{}})
            with patch.object(collector, "validate_point_decision") as validate:
                collector.require_frozen_collection_decisions([log])
                validate.assert_called_once()
            confirmation = Path(tmp) / "family.p0.confirm.log"
            confirmation.write_text(log.read_text(encoding="utf-8"), encoding="utf-8")
            with self.assertRaises(SystemExit):
                collector.require_frozen_collection_decisions([confirmation])

    def test_exact_fixtures_require_a_passing_comparison_instead_of_a_sampling_look(self):
        record = {"role": "exact_fixture", "interval_method": "none", "replicates": 1,
                  "bound_replicates": 1, "observed": 1.0, "mcse": 0.0, "boundary": False,
                  "prefix_digests": {"1": "a" * 32}}
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "fixture.log"
            def write(row):
                log.write_text("measurement-decision-context {}\n"
                               "measurement-record " + json.dumps(row) + "\n", encoding="utf-8")
            write(record)
            collector.require_frozen_collection_decisions([log])
            for change in ({"observed": 0.0}, {"bound_replicates": 0},
                           {"replicates": 400}, {"decision_protocol": {}},
                           {"prefix_digests": {"1": "missing"}}, {"smoke": True}):
                write({**record, **change})
                with self.assertRaisesRegex(SystemExit, "one passing published comparison"):
                    collector.require_frozen_collection_decisions([log])

    def test_passing_pass_fail_gate_is_collectible_only_with_its_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "gate.p0.log"
            passed = "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured\n"
            log.write_text("measurement-decision-context {}\n" + passed, encoding="utf-8")
            collector.require_frozen_collection_decisions([log])
            log.write_text(passed, encoding="utf-8")
            with self.assertRaises(SystemExit):
                collector.require_frozen_collection_decisions([log])
            log.write_text("measurement-decision-context {}\n"
                           "test result: FAILED. 1 passed; 1 failed; 0 ignored\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                collector.require_frozen_collection_decisions([log])
            log.write_text("measurement-decision-context {}\n"
                           "test result: ok. 0 passed; 0 failed; 1 ignored\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                collector.require_frozen_collection_decisions([log])
            log.write_text("measurement-decision-context {}\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                collector.require_frozen_collection_decisions([log])

    def test_legacy_inspection_is_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "old.log"
            log.write_text("test result: ok. 1 passed; 0 failed; 0 ignored\n", encoding="utf-8")
            before = {p.name: p.read_bytes() for p in root.iterdir()}
            script = Path(collector.__file__).resolve()
            result = subprocess.run([sys.executable, str(script), "--inspect-legacy-logs", "--log-dir", str(root)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("legacy inspection only", result.stdout)
            self.assertEqual(before, {p.name: p.read_bytes() for p in root.iterdir()})
            bad = subprocess.run([sys.executable, str(script), "--inspect-legacy-logs", "--keep-not_measured", "--log-dir", str(root)], capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertEqual(before, {p.name: p.read_bytes() for p in root.iterdir()})
