"""Test exact ownership and replay classification for experimental refinement."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import rust_execution_discovered_trial as trial
from rust_execution_audit import _method_body
from rust_execution_sources import RustExecutionSources

ROOT = Path(__file__).resolve().parents[1]


class DiscoveredTrialExecutionTests(unittest.TestCase):
    def classify(self, name, body=None):
        if body is None:
            index = RustExecutionSources.from_checkout(ROOT)
            definition, = index.resolve(
                f"antecedent::analysis::discovered_transport_trial::{name}"
            )
            body = _method_body(definition.text(ROOT), name)
        definition = SimpleNamespace(source=trial._SOURCE)
        fn = SimpleNamespace(name=name, impl_owner=None)
        result = trial.classify_discovered_trial(ROOT, fn, definition, body)
        return result and result["disposition"]

    def test_exact_endpoints(self):
        cases = {
            "estimate_trial_compatible_discovered_transport": "computed",
            "estimate_trial_compatible_transport_confidence_set": "computed",
            "verify_trial_compatible_transport_estimate": "consumer",
            "verify_trial_compatible_transport_estimate_within": "consumer",
            "verify_trial_compatible_transport_confidence_set_against": "consumer",
            "verify_trial_compatible_transport_confidence_set_against_within": "consumer",
        }
        for name, disposition in cases.items():
            with self.subTest(name=name):
                self.assertEqual(self.classify(name), disposition)

    def test_set_publisher_must_use_its_exact_unit(self):
        name = "estimate_trial_compatible_transport_confidence_set"
        body = trial._free_item(ROOT, trial._SOURCE, name)
        wrong_unit = body.replace("TRIAL_CONFIDENCE_SET_UNIT", "TRIAL_ESTIMATE_UNIT")
        self.assertIsNone(self.classify(name, wrong_unit))

    def test_replay_does_not_borrow_a_live_publisher(self):
        name = "verify_trial_compatible_transport_confidence_set_against_within"
        body = trial._free_item(ROOT, trial._SOURCE, name)
        borrowed = body.replace(
            "evaluate_trial_confidence_set", "estimate_trial_compatible_transport_confidence_set"
        )
        self.assertIsNone(self.classify(name, borrowed))

    def test_estimate_consumer_requires_bounded_member_replay(self):
        original = trial._free_item

        def borrowed(root, source, name):
            body = original(root, source, name)
            if (source, name) == (trial._VERIFY, "verify_trial_member_estimate"):
                self.assertIn("Some(expected_members)", body)
                return body.replace("Some(expected_members)", "None")
            return body

        with patch.object(trial, "_free_item", side_effect=borrowed):
            self.assertIsNone(self.classify("verify_trial_compatible_transport_estimate"))


if __name__ == "__main__":
    unittest.main()
