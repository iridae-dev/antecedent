"""Exercise the smoothed-dose compiler-span witness and its refusal boundaries."""

from pathlib import Path
import unittest
from unittest.mock import patch

from gate_compiled_path import Snapshots
from rust_execution_audit import _method_body
from rust_execution_sources import RustExecutionSources
import rust_execution_smoothed_dose as dose

ROOT = Path(__file__).resolve().parents[1]
_POINT = "antecedent::analysis::api::consume_smoothed_dose_artifact"
_POSTERIOR = "antecedent::analysis::consume_smoothed_dose_posterior_artifact_with_context"


class SmoothedDoseExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RustExecutionSources.from_checkout(ROOT)
        cls.signatures = {fn.audit_key: fn for fn in Snapshots(ROOT).fns}

    def _check(self, path, expected):
        fn = self.signatures[path]
        definition, = self.index.resolve(path)
        body = _method_body(definition.text(ROOT), definition.name)
        result = dose.classify_smoothed_dose(ROOT, fn, definition, body)
        self.assertEqual(result and result["disposition"], expected)

    def _change(self, path, source, name, original, replacement):
        local = dose._local
        self.assertIn(original, local(ROOT, source, name))

        def changed(root, checked_source, checked_name):
            body = local(root, checked_source, checked_name)
            if (checked_source, checked_name) == (source, name):
                return body.replace(original, replacement, 1)
            return body

        with patch.object(dose, "_local", side_effect=changed):
            self._check(path, None)

    def test_prepared_and_replay_entries_use_exact_compiler_spans(self):
        for path in (
            "antecedent::StudyBuilder::smoothed_dose_transport",
            "antecedent::PreparedSmoothedDose::refresh",
            "antecedent::PreparedSmoothedDose::with_seed",
            "antecedent::Study::compile_smoothed_dose_learners",
        ):
            with self.subTest(path=path):
                self._check(path, "prepared")
        self._check(_POINT, "consumer")
        self._check(_POSTERIOR, "consumer")

    def test_live_scientific_outputs_without_ownership_stay_open(self):
        for name in ("estimate", "interval", "posterior_with_context"):
            with self.subTest(name=name):
                self._check("antecedent::PreparedSmoothedDose::" + name, None)

    def test_preparation_checks_the_local_overlap_floor(self):
        self._change(
            "antecedent::PreparedSmoothedDose::refresh", dose._ESTIMATE, "validate_smoothed_dose",
            "support.effective_sample_size < options.min_local_ess",
            "support.effective_sample_size < 0.0",
        )

    def test_point_replay_checks_the_recomputed_grid_score(self):
        self._change(
            _POINT, dose._POINT, "verify",
            "stored.estimate.to_bits() != replayed.estimate.to_bits()",
            "stored.estimate.to_bits() != stored.estimate.to_bits()",
        )

    def test_posterior_replay_checks_the_complete_recomputed_result(self):
        self._change(
            _POSTERIOR, dose._POSTERIOR, "consume",
            "if stored != recomputed", "if stored != stored",
        )


if __name__ == "__main__":
    unittest.main()
