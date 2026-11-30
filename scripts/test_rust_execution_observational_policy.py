"""Prove compiled policy routing and replay under deliberate bypass mutations."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


from pathlib import Path
import unittest
from unittest.mock import patch

from gate_compiled_path import Snapshots
from rust_execution_audit import _method_body
from rust_execution_sources import RustExecutionSources
import rust_execution_observational_policy as policy

ROOT = Path(__file__).resolve().parents[1]


class ObservationalPolicyExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RustExecutionSources.from_checkout(ROOT)
        cls.signatures = {fn.audit_key: fn for fn in Snapshots(ROOT).fns}

    def _verify(self, owner, name, expected):
        path = policy._MODULE + (f"{owner}::" if owner else "") + name
        fn = self.signatures[path]
        definition, = self.index.resolve(path)
        body = _method_body(definition.text(ROOT), definition.name)
        record = policy.classify_observational_policy(ROOT, fn, definition, body)
        self.assertEqual(record and record["disposition"], expected)

    def test_compiler_spans_cover_six_policy_boundaries(self):
        for owner, method, disposition in (
            (policy._VALUE, "evaluate", "forwarded"),
            (policy._VALUE, "evaluate_many", "forwarded"),
            (policy._POLICY, "export", "consumer"),
            (policy._SUBSAMPLE, "export", "consumer"),
            (None, "consume_compiled_observational_policy", "consumer"),
            (None, "consume_policy_subsampling", "consumer"),
        ):
            with self.subTest(owner=owner, method=method):
                self._verify(owner, method, disposition)

    def test_compiled_group_cannot_skip_the_member_gate(self):
        original = policy._typed_item

        def unguarded(root, source, method, owner):
            body = original(root, source, method, owner)
            if (owner, method) == (policy._POLICY, "execute"):
                self.assertIn("gate_program(ctx, self)", body)
                return body.replace("gate_program(ctx, self)", "gate_program(ctx, other)")
            return body

        with patch.object(policy, "_typed_item", side_effect=unguarded):
            self._verify(policy._VALUE, "evaluate_many", None)

    def test_historical_refits_cannot_run_a_live_child(self):
        original = policy._typed_item
        before = "replicate.score_retained(&scoped, PolicyReadout::Historical)"

        def publishing(root, source, method, owner):
            body = original(root, source, method, owner)
            if (owner, method) == (policy._POLICY, "cross_fitted_subsampling_candidate"):
                self.assertIn(before, body)
                return body.replace(before, "replicate.execute(&scoped)")
            return body

        with patch.object(policy, "_typed_item", side_effect=publishing):
            self._verify(None, "consume_policy_subsampling", None)

    def test_historical_calibration_does_not_raise_current_standing(self):
        original = policy._free_item
        before = "report.calibration = LEGACY_WIRE_STATUS.into();"

        def raising(root, source, method):
            body = original(root, source, method)
            if method == "matches_policy_archive":
                self.assertIn(before, body)
                return body.replace(before, "report.calibration = observational_policy_calibration().into();")
            return body

        with patch.object(policy, "_free_item", side_effect=raising):
            self._verify(None, "consume_compiled_observational_policy", None)


if __name__ == "__main__":
    unittest.main()
