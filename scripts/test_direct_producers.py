"""Check that the producer and its exact native publication join in both directions."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from direct_producers import read_claims, scientific_rows
from evidence_earning import declarations
from scientific_records import classify


class DirectProducerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.exact = (
            "@_direct_evidence.producer(native=('exact_bridge',), "
            "calibration_reason='no_interval_reported', "
            "performance=('python/tests/test_case.py', 'test_performance'), "
            "known_truth=('python/tests/test_case.py', 'test_exact'))\n"
        )
        native = self.root / "python/src/fixture.rs"
        native.parent.mkdir(parents=True)
        native.write_text(
            "#[pyfunction]\nfn exact_bridge() {}\n"
            "#[pyfunction]\nfn other_bridge() {}\n"
            "fn register() {\n"
            "  wrap_pyfunction!(exact_bridge, module);\n"
            "  wrap_pyfunction!(other_bridge, module);\n}\n",
            encoding="utf-8",
        )
        test = self.root / "python/tests/test_case.py"
        test.parent.mkdir()
        test.write_text("def test_exact():\n    assert True\ndef test_performance():\n    return {}\n", encoding="utf-8")

    def producer(self, annotation):
        source = self.root / "python/antecedent/fixture.py"
        source.parent.mkdir(exist_ok=True)
        source.write_text(
            "from . import _native, _direct_evidence\n"
            "class Result:\n    direct_evidence: object\n"
            + annotation
            + "def exact():\n    return Result(_native.exact_bridge())\n",
            encoding="utf-8",
        )
        return read_claims(self.root)

    def test_derives_exact_producer_bridge_and_assertion(self):
        claims, issues = self.producer(self.exact)
        self.assertEqual(issues, [])
        self.assertEqual(
            claims["direct", "direct.fixture.exact"]["native"],
            ["python/src/fixture.rs::exact_bridge"],
        )
        self.assertEqual(
            scientific_rows(self.root)[0]["direct_units"], ["direct.fixture.exact"]
        )

    def test_detects_annotation_removal(self):
        _, issues = self.producer("")
        self.assertIn("needs one producer annotation", issues[0])

    def test_point_only_outputs_still_require_a_performance_assay(self):
        _, issues = self.producer(self.exact.replace("performance=('python/tests/test_case.py', 'test_performance'), ", ""))
        self.assertIn("performance must name a test file and exact function", issues[0])

    def test_detects_neighbor_bridge_credit(self):
        _, issues = self.producer(
            self.exact.replace("'exact_bridge'", "'other_bridge'")
        )
        self.assertIn("differs from the calls", issues[0])

    def test_passing_neighbor_receipt_cannot_credit_exact_producer(self):
        claims, issues = self.producer(self.exact)
        self.assertEqual(issues, [])
        unit = next(iter(claims))[1]
        rows = scientific_rows(self.root)
        selector = "tests/test_case.py::test_exact"
        manifest = {"declarations": declarations(rows[0])}
        record = {
            selector: {
                "passed": True,
                "dependency_manifest": "test-manifest",
                "fingerprint": "fake",
            }
        }
        with (
            patch("scientific_records.load_records", return_value=record),
            patch("evidence_manifests.Checker") as checker,
        ):
            checker.return_value.check.side_effect = lambda *_: {
                "current": True,
                "reasons": [],
            }
            checker.return_value.load.return_value = manifest
            owed, current = classify(self.root, rows)
            self.assertFalse(current)
            self.assertEqual(
                owed[0]["manifest_reasons"], ["direct_producer_attribution_changed"]
            )
            manifest["direct_python"] = {"units": [unit]}
            owed, current = classify(self.root, rows)
        self.assertFalse(owed)
        self.assertEqual(current[0]["selector"], selector)


if __name__ == "__main__":
    unittest.main()
