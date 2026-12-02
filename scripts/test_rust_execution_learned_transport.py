"""Check learned transport admission, atomic publication, and archive neutrality."""

from pathlib import Path
import re
import unittest
from unittest.mock import patch

from gate_compiled_path import Snapshots
from rust_execution_audit import _method_body
from rust_execution_sources import RustExecutionSources
import rust_execution_learned_transport as learned

ROOT = Path(__file__).resolve().parents[1]
_TRIAL = "antecedent::PreparedStudy<antecedent::LearnedTrialState>::"
_CONTINUOUS = "antecedent::PreparedLearnedContinuous::"


class LearnedTransportExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RustExecutionSources.from_checkout(ROOT)
        cls.signatures = {fn.audit_key: fn for fn in Snapshots(ROOT).fns}

    def _entry(self, path):
        fn = self.signatures[path]
        definition, = self.index.resolve(path)
        return fn, definition, _method_body(definition.text(ROOT), definition.name)

    def test_compiler_spans_prove_five_live_output_boundaries(self):
        for path in (
            _TRIAL + "estimate",
            _TRIAL + "refresh",
            _CONTINUOUS + "estimate",
            _CONTINUOUS + "interval",
            _CONTINUOUS + "bootstrap_interval",
        ):
            with self.subTest(path=path):
                result = learned.classify_learned_transport(ROOT, *self._entry(path))
                self.assertEqual(result and result["disposition"], "computed")

    def test_static_publisher_inventory_can_resolve_every_owner(self):
        families = (ROOT / "crates/antecedent/src/analysis/lowering/program_families.rs").read_text(
            encoding="utf-8"
        )
        registered = set(re.findall(r'unit "([^"]+)";', families))
        owners = {evaluator.strip('"') for evaluator in learned._TRIAL_EVALUATORS}
        owners |= set(learned._CONTINUOUS_UNITS.values())
        self.assertEqual(owners & registered, owners)

    def test_trial_bootstrap_cannot_borrow_point_standing(self):
        local = learned._local

        def borrowed(root, source, name):
            body = local(root, source, name)
            if (source, name) == (learned._TRIAL, "fit_with_publication"):
                before = "ProgramCell::LearnedTrialAipwBootstrap"
                self.assertIn(before, body)
                return body.replace(before, "ProgramCell::LearnedTrialAipwPoint")
            return body

        self.assertTrue(learned._trial_output(ROOT))
        with patch.object(learned, "_local", side_effect=borrowed):
            self.assertFalse(learned._trial_output(ROOT))

    def test_refresh_cannot_publish_before_committing_candidate(self):
        fn, definition, body = self._entry(_TRIAL + "refresh")
        before = "*self = candidate;"
        self.assertIn(before, body)
        self.assertIsNone(learned.classify_learned_transport(
            ROOT, fn, definition, body.replace(before, ""),
        ))

    def test_historical_readers_verify_scores_without_current_admission(self):
        cases = (
            ("crates/antecedent-io/src/learned_trial_wire.rs",
             ("trial_to_target_effect(", "learned_trial_uncertainty(")),
            ("crates/antecedent-io/src/learned_continuous_artifact.rs",
             ("require_digest(", "learned_continuous_analytic_interval(")),
        )
        for source, expected in cases:
            with self.subTest(source=source):
                verify = learned._normalize(learned._local(ROOT, source, "verify"))
                consume = learned._normalize(learned._local(ROOT, source, "consume"))
                self.assertIn(".verify(", consume)
                for fragment in expected:
                    self.assertIn(fragment, verify)
                self.assertIsNone(re.search(r"\b(?:begin_publication|gate_program|require_supported)\(", verify + consume))


if __name__ == "__main__":
    unittest.main()
