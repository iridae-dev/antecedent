"""Exercise source witnesses for explicit diagnostics and shared neutral work."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from rust_execution_diagnostic_families import (
    _DATA,
    _ENTRIES,
    _HELPERS,
    _STALENESS,
    _TARGET,
    classify_diagnostic_families,
)
from test_evidence import rust_items

ROOT = Path(__file__).resolve().parents[1]


class DiagnosticFamilyExecutionTests(unittest.TestCase):
    def witnesses(self, key, *, root=ROOT, change=lambda text: text):
        source, owner, name = key
        contents = (ROOT / source).read_text(encoding="utf-8")
        _, items = rust_items(ROOT / source)
        signature = SimpleNamespace(impl_owner=owner, name=name)
        witnesses = []
        for item in items:
            if item.kind != "fn" or item.name != name:
                continue
            span = contents[item.start:item.body[1]]
            definition = SimpleNamespace(source=source, text=lambda _, span=span: change(span))
            witness = classify_diagnostic_families(root, signature, definition, span)
            if witness is not None:
                witnesses.append(witness)
        return witnesses

    def test_explicit_diagnostics_cannot_claim_another_family(self):
        for owner, family in (
            (None, "RetainedDataDiagnostics"),
            ("antecedent::PreparedStudy", "PreparedDataDiagnostics"),
            ("antecedent::PreparedBatch", "BatchDataDiagnostics"),
        ):
            key = (_DATA, owner, "diagnose_data")
            with self.subTest(owner=owner):
                self.assertEqual(self.witnesses(key, change=lambda text, family=family: text.replace(
                    f"ProgramCell::{family}", "ProgramCell::PredictiveCalibrationDiagnostics",
                )), [])

    def test_explicit_study_diagnostics_cannot_use_automatic_resource_fallback(self):
        key = (_DATA, "antecedent::PreparedStudy", "diagnose_data")
        self.assertEqual(self.witnesses(key, change=lambda text: text.replace(
            "evaluate(self.study(), policy, &scoped, false)",
            "evaluate(self.study(), policy, &scoped, true)",
        )), [])

    def test_diagnostics_cannot_record_a_refusal_as_a_return(self):
        keys = [entry for entry in _ENTRIES if entry[0] == _DATA]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for source in {_HELPERS[name][0] for key in keys for name in _ENTRIES[key][1]}:
                destination = root / source
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text((ROOT / source).read_text(encoding="utf-8"), encoding="utf-8")
            for key in keys:
                self.assertEqual(len(self.witnesses(key, root=root)), 1)
            source = root / _HELPERS["ProgramPublication.finish_with"][0]
            text = source.read_text(encoding="utf-8")
            self.assertIn("result.inspect(|_|", text)
            source.write_text(text.replace("result.inspect(|_|", "result.inspect_err(|_|"), encoding="utf-8")
            for key in keys:
                self.assertEqual(self.witnesses(key, root=root), [])

    def test_every_explicit_diagnostic_requires_its_exact_entry(self):
        for entry in _ENTRIES:
            with self.subTest(entry=entry):
                self.assertEqual(
                    [witness["disposition"] for witness in self.witnesses(entry)],
                    ["computed"],
                )

    def test_batch_cannot_publish_a_member_or_an_unavailable_report(self):
        key = (_DATA, "antecedent::PreparedBatch", "diagnose_data")
        self.assertEqual(self.witnesses(key, change=lambda text: text.replace(
            "evaluate(plan.study(), policy, &scoped, false).map(|report| (*report).clone())",
            "plan.diagnose_data(policy, ctx)",
        )), [])
        self.assertEqual(self.witnesses(key, change=lambda text: text.replace(
            "!reports.is_empty() && reports.iter().all(|report| report.snapshot_identity.is_some())",
            "!reports.is_empty()",
        )), [])

    def test_automatic_profiling_cannot_route_through_the_standalone_publisher(self):
        keys = [
            (_DATA, "antecedent::PreparedStudy", "diagnose_data"),
            (_DATA, "antecedent::PreparedBatch", "diagnose_data"),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for source in {_HELPERS[name][0] for key in keys for name in _ENTRIES[key][1]}:
                destination = root / source
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text((ROOT / source).read_text(encoding="utf-8"), encoding="utf-8")
            for key in keys:
                self.assertEqual(len(self.witnesses(key, root=root)), 1)
            source = root / _DATA
            text = source.read_text(encoding="utf-8").replace(
                "None => antecedent_validate::data_diagnostics::diagnose_data_unsealed(",
                "None => diagnose_data(",
            )
            source.write_text(text, encoding="utf-8")
            for key in keys:
                self.assertEqual(self.witnesses(key, root=root), [])

    def test_staleness_comparison_cannot_publish_its_intermediate_baseline(self):
        key = (_STALENESS, "antecedent::PreparedStudy", "staleness")
        self.assertEqual(self.witnesses(key, change=lambda text: text.replace(
            "self.build_staleness_baseline(policy, &scoped)?",
            "self.staleness_baseline(policy, &scoped)?",
        )), [])

    def test_empty_target_refutations_cannot_publish(self):
        for key in [entry for entry in _ENTRIES if entry[0] == _TARGET]:
            with self.subTest(entry=key):
                self.assertEqual(self.witnesses(key, change=lambda text: text.replace(
                    "if !outcome.run.reports.is_empty() {", "if true {",
                )), [])


if __name__ == "__main__":
    unittest.main()
