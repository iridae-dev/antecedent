"""Test the native assessment and chain replay audit boundaries."""


import unittest
from pathlib import Path
from unittest.mock import patch

import _paths  # noqa: F401
import rust_execution_bridge_children as bridge
from gate_compiled_path import Snapshots
from rust_execution_audit import _method_body
from rust_execution_composition_families import classify_composition_families
from rust_execution_sources import RustExecutionSources

ROOT = Path(__file__).resolve().parents[1]
_API = "antecedent::analysis::"
_ASSESSMENT_CONSUME = _API + "bridge_transport_premise_assessment::consume_bridge_transport_premise_assessment"


class BridgeChildrenExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RustExecutionSources.from_checkout(ROOT)
        cls.signatures = {fn.audit_key: fn for fn in Snapshots(ROOT).fns}

    def _check(self, path, expected):
        fn = self.signatures[path]
        definition, = self.index.resolve(path)
        body = _method_body(definition.text(ROOT), definition.name)
        result = bridge.classify_bridge_children(ROOT, fn, definition, body)
        self.assertEqual(result and result["disposition"], expected)

    def _change(self, path, source, name, original, replacement):
        local = bridge._local
        self.assertIn(original, local(ROOT, source, name))

        def changed(root, checked_source, checked_name):
            body = local(root, checked_source, checked_name)
            if (checked_source, checked_name) == (source, name):
                return body.replace(original, replacement, 1)
            return body

        with patch.object(bridge, "_local", side_effect=changed):
            self._check(path, None)

    def test_preparations_and_historical_consumers_at_exact_spans(self):
        for name in (
            "compile_chain_decision", "compile_action_world_chain_decision",
            "compile_transported_law_chain_decision", "compile_chain_robust_decision",
        ):
            with self.subTest(name=name):
                self._check(_API + name, "prepared")
        self._check(bridge._ASSESSMENT_OWNER + "::calibration_candidate", "forwarded")
        self._check(bridge._ASSESSMENT_OWNER + "::export", "consumer")
        self._check(_ASSESSMENT_CONSUME, "consumer")
        self._check(_API + "consume_chain_decision", "consumer")
        self._check(_API + "consume_chain_robust_decision", "consumer")

    def test_live_chain_scoring_uses_its_own_boundary(self):
        for owner in ("ChainDecisionPlan", "ChainRobustDecisionPlan"):
            with self.subTest(owner=owner):
                path = _API + owner + "::execute"
                fn = self.signatures[path]
                definition, = self.index.resolve(path)
                body = _method_body(definition.text(ROOT), definition.name)
                result = classify_composition_families(ROOT, fn, definition, body)
                self.assertEqual(result and result["disposition"], "computed")

    def test_assessment_candidate_keeps_its_own_live_gate(self):
        self._change(
            bridge._ASSESSMENT_OWNER + "::calibration_candidate", bridge._ASSESSMENT, "execute",
            "gate_program(&scoped, self)", "gate_program(&scoped, other)",
        )

    def test_assessment_archive_requires_historical_numeric_replay(self):
        self._change(
            _ASSESSMENT_CONSUME, bridge._ASSESSMENT, "recompile_bridge_transport_premise_assessment",
            "plan.evaluate_within_program(ctx)?", "plan.execute(ctx)?",
        )

    def test_chain_preparation_does_not_execute_its_bound_plan(self):
        self._change(
            _API + "compile_chain_robust_decision", bridge._ROBUST, "prepare_robust_decision",
            "let chain = chain.within_lowered", "chain.execute(ctx)?; let chain = chain.within_lowered",
        )

    def test_action_outcome_predicate_is_bound(self):
        self._change(
            _API + "compile_chain_decision", bridge._DECISION, "require_bound_action_outcomes",
            "predictive_carrier: true", "predictive_carrier: false",
        )

    def test_an_outcome_guard_cannot_be_redirected_to_a_different_functional(self):
        original = bridge._item_contents
        for helper in ("require_bound_action_outcomes", "prepare_chain_decision"):
            def changed(root, source, owner, name, target=helper):
                body = original(root, source, owner, name)
                if name == target:
                    self.assertIn('"outcome"', body)
                    return body.replace('"outcome"', '"mean"')
                return body

            with self.subTest(helper=helper), patch.object(bridge, "_item_contents", changed):
                self._check(_API + "compile_chain_decision", None)

    def test_preparation_binds_outcome_port(self):
        self._change(
            _API + "compile_chain_decision", bridge._DECISION, "prepare_chain_decision",
            "OutcomeWorld::Interventional(None)", "OutcomeWorld::Interventional(Some(other))",
        )

    def test_chain_archive_checks_the_result_without_live_publication(self):
        for name, source, helper in (
            ("consume_chain_decision", bridge._DECISION, "replay_chain_decision"),
            ("consume_chain_robust_decision", bridge._ROBUST, "replay_chain_robust_decision"),
        ):
            with self.subTest(name=name):
                self._change(
                    _API + name, source, helper,
                    "plan.execute_within_program(ctx)?", "plan.execute(ctx)?",
                )


if __name__ == "__main__":
    unittest.main()
