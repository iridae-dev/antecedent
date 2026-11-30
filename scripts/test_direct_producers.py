"""Check that the producer and its exact native publication join in both directions."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import tempfile
import unittest
from pathlib import Path

from direct_producers import read_claims


class DirectProducerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.exact = (
            "@_direct_evidence.producer(native=('exact_bridge',), "
            "calibration_reason='no_interval_reported')\n"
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
    def test_detects_annotation_removal(self):
        _, issues = self.producer("")
        self.assertIn("needs one producer annotation", issues[0])

    def test_wrapper_cannot_declare_its_own_assay(self):
        _, issues = self.producer(self.exact.replace("native=", "performance=('a', 'b'), native="))
        self.assertIn("unexpected producer metadata", issues[0])

    def test_detects_neighbor_bridge_credit(self):
        _, issues = self.producer(
            self.exact.replace("'exact_bridge'", "'other_bridge'")
        )
        self.assertIn("differs from the calls", issues[0])
