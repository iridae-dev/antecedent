"""Exercise scalar and vector ownership of retained sensitivity ranges."""

import unittest
from pathlib import Path
from unittest.mock import patch

import rust_execution_sensitivity_ranges as sensitivity
from gate_compiled_path import Snapshots
from rust_execution_audit import _method_body
from rust_execution_sources import RustExecutionSources

ROOT = Path(__file__).resolve().parents[1]
_SCALAR = "antecedent::PreparedStudy::sensitivity_range"
_VECTOR = "antecedent::analysis::sensitivity_range::sensitivity_vector_range"


class SensitivityRangeExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RustExecutionSources.from_checkout(ROOT)
        cls.signatures = {fn.audit_key: fn for fn in Snapshots(ROOT).fns}

    def _check(self, path, expected):
        fn = self.signatures[path]
        definition, = self.index.resolve(path)
        body = _method_body(definition.text(ROOT), definition.name)
        result = sensitivity.classify_sensitivity_ranges(ROOT, fn, definition, body)
        self.assertEqual(result and result["disposition"], expected)

    def test_exact_scalar_and_vector_gates(self):
        self._check(_SCALAR, "computed")
        self._check(_VECTOR, "computed")

    def test_retained_posterior_cannot_borrow_supplied_estimate_evidence(self):
        original = sensitivity._entry_contents

        def changed(definition, root):
            contents = original(definition, root)
            return contents.replace("ProgramCell::RetainedSensitivityEValuePosterior",
                                    "ProgramCell::SuppliedEstimateEValue")

        with patch.object(sensitivity, "_entry_contents", side_effect=changed):
            self._check(_SCALAR, None)

    def test_vector_cannot_publish_without_binding_every_coordinate(self):
        original = sensitivity._item_contents

        def changed(root, source, owner, method):
            contents = original(root, source, owner, method)
            if method == "sensitivity_vector_range_retained":
                self.assertIn("study.bind(result, ctx)?", contents)
                return contents.replace("study.bind(result, ctx)?", "study.bind(first, ctx)?")
            return contents

        with patch.object(sensitivity, "_item_contents", side_effect=changed):
            self._check(_VECTOR, None)


if __name__ == "__main__":
    unittest.main()
