"""Exercise cyclic publication, preparation, and archival boundary checks."""

import unittest
from pathlib import Path

from gate_compiled_path import Snapshots
from rust_execution_audit import _method_body
from rust_execution_cyclic import classify_cyclic
from rust_execution_sources import RustExecutionSources

ROOT = Path(__file__).resolve().parents[1]


class CyclicExecutionAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RustExecutionSources.from_checkout(ROOT)
        cls.signatures = {fn.audit_key: fn for fn in Snapshots(ROOT).fns}

    def _entry(self, path, disposition, *changes):
        definition, = self.index.resolve(path)
        body = _method_body(definition.text(ROOT), definition.name)
        fn = self.signatures[path]
        self.assertEqual(classify_cyclic(ROOT, self.index, fn, definition, body)["disposition"], disposition)
        for old, new in changes:
            with self.subTest(old=old, new=new):
                self.assertIn(old, body)
                self.assertIsNone(classify_cyclic(ROOT, self.index, fn, definition, body.replace(old, new)))

    def test_estimate_publishes_from_its_own_state(self):
        self._entry(
            "antecedent::PreparedStudy<antecedent::analysis::cyclic::CyclicPreparedState>::estimate",
            "computed",
            ("gate_program(ctx, &self.state)", "gate_program(ctx, &other.state)"),
            ("publication.finish(self.solve(ctx))", "self.solve(ctx)"),
        )

    def test_action_export_uses_one_retained_solve(self):
        self._entry(
            "antecedent::analysis::cyclic_action_world_decision::CompiledCyclicActionDecision::export",
            "consumer",
            ("source.export(artifact_id, ctx)", "self.source.export(artifact_id, ctx)"),
            ("&result.cyclic != source.report()", "&replay.cyclic != source.report()"),
            ("self.execute_once(ctx)?", "self.execute(ctx)?"),
        )

    def test_action_replay_uses_nonpublishing_execution(self):
        self._entry(
            "antecedent::analysis::cyclic_action_world_decision::consume_cyclic_action_world_decision",
            "consumer",
            ("plan.execute_once(ctx)?", "plan.execute(ctx)?"),
            ("Some(decision.lowered_program_identity)", "Some(plan.lowered.identity())"),
        )

    def test_component_replay_uses_parent_and_child_identities(self):
        self._entry(
            "antecedent::analysis::cyclic_component_composition::consume_joint_component_posterior_decision",
            "consumer",
            ("wire.program_identity != *expected_program.as_bytes()", "wire.program_identity != wire.prior_identity"),
            ("plan.posterior.lowered().identity()", "plan.lowered().identity()"),
        )

    def test_preparation_keeps_explicit_evidence_ledger(self):
        self._entry(
            "antecedent::analysis::cyclic_component_composition::prepare_vector_component_feedback_with_ledger",
            "prepared",
            ("Some(ledger)", "None"),
        )
