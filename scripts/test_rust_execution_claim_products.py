"""Exact claim publication and forwarded reliability regressions."""

from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import rust_execution_claim_products as products
from gate_compiled_path import Snapshots
from rust_execution_audit import _method_body
from rust_execution_sources import RustExecutionSources

ROOT = Path(__file__).resolve().parents[1]


class ClaimProductExecutionTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RustExecutionSources.from_checkout(ROOT)
        cls.signatures = {fn.audit_key: fn for fn in Snapshots(ROOT).fns}

    def classify(self, path):
        fn = self.signatures[path]
        definition, = self.index.resolve(path)
        body = _method_body(definition.text(ROOT), definition.name)
        return products.classify_claim_products(ROOT, fn, definition, body)

    def test_compiler_resolves_each_exact_route(self):
        for path, (_, _, _, _, disposition, _) in products._ENTRIES.items():
            with self.subTest(path=path):
                self.assertEqual(self.classify(path)["disposition"], disposition)

    def test_source_or_claim_substitution_reopens_only_its_route(self):
        original = products._entry_contents

        def changed(definition, root):
            body = original(definition, root)
            return body.replace("Some(&export.premises_digest)", "None").replace(
                "if expected != actual", "if false"
            )

        with patch.object(products, "_entry_contents", side_effect=changed):
            for path, (_, _, _, _, disposition, _) in products._ENTRIES.items():
                with self.subTest(path=path):
                    if "inverse_forward_source_typed" in path or "compose_checked_study_claims" in path:
                        self.assertIsNone(self.classify(path))
                    else:
                        self.assertEqual(self.classify(path)["disposition"], disposition)

    def test_shifted_cohort_cannot_publish_under_the_native_unit(self):
        original = products._entry_contents

        def changed(definition, root):
            return original(definition, root).replace(
                "ProgramCell::CohortDeclaredShift", "ProgramCell::CohortMeanContrast"
            )

        path = "antecedent::analysis::cohort_decision::FittedEffectModel::decision_source"
        with patch.object(products, "_entry_contents", side_effect=changed):
            self.assertIsNone(self.classify(path))

    def test_caller_repair_cannot_publish_under_the_compiled_theorem_unit(self):
        original = products._entry_contents

        def changed(definition, root):
            return original(definition, root).replace(
                "ProgramCell::CallerRepairRanking", "ProgramCell::IdentificationRepair"
            )

        path = "antecedent::analysis::repair::repair_contract"
        with patch.object(products, "_entry_contents", side_effect=changed):
            self.assertIsNone(self.classify(path))
