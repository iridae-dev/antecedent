"""Regression coverage for shared typed gates and retained artifact checks."""

import unittest
from pathlib import Path

from gate_compiled_path import Snapshots
from rust_execution_audit import _method_body
from rust_execution_handle_gates import classify_handle_gate
from rust_execution_sources import RustExecutionSources

ROOT = Path(__file__).resolve().parents[1]


class HandleGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RustExecutionSources.from_checkout(ROOT)
        cls.signatures = {fn.audit_key: fn for fn in Snapshots(ROOT).fns}

    def _prove(self, path, disposition, *mutations):
        definition, = self.index.resolve(path)
        body = _method_body(definition.text(ROOT), definition.name)
        fn = self.signatures[path]
        self.assertEqual(classify_handle_gate(ROOT, self.index, fn, definition, body)["disposition"], disposition)
        for old, new in mutations:
            self.assertIn(old, body)
            with self.subTest(old=old, new=new):
                self.assertIsNone(classify_handle_gate(
                    ROOT, self.index, fn, definition, body.replace(old, new),
                ))

    def test_imputation_decision_uses_its_own_gate(self):
        self._prove(
            "antecedent::analysis::graph_imputation_effect_decision::CompiledGraphImputationEffectDecision::execute",
            "computed",
            ("require_decision_support(ctx, self)", "require_decision_support(ctx, &self.producer)"),
            ("publication.finish(", "foreign.finish("),
        )

    def test_archived_decision_keeps_the_exact_live_receipt_and_chain(self):
        self._prove(
            "antecedent::analysis::graph_imputation_transport_decision::CompiledGraphImputationTransportDecision::export",
            "forwarded",
            ("producer_receipt: live.producer.receipt", "producer_receipt: result.producer.receipt"),
            ("chain.export(&live.decision,", "chain.export(&other.decision,"),
        )

    def test_transport_consumer_keeps_all_three_verifications(self):
        self._prove(
            "antecedent::analysis::graph_imputation_kernel_transport_decision::consume_graph_imputation_kernel_transport_decision",
            "consumer",
            ("plan.lowered.identity() != expected_program", "plan.lowered.identity() != unrelated"),
            ("live.producer.receipt != wire.producer_receipt", "live.producer.receipt != unrelated"),
            ("Some(live.decision.lowered_program_identity)", "None"),
        )

    def test_observation_consume_publishes_only_the_verified_replay(self):
        self._prove(
            "antecedent::analysis::observation_query::JointMeasuredObservationPlan::consume",
            "consumer",
            ("self.evaluate_declared(&scoped)?", "self.execute(ctx)?"),
            ("replayed.result() != produced.result()", "replayed.result() != replayed.result()"),
        )

    def test_observation_artifact_consumers_replay_under_their_family(self):
        self._prove(
            "antecedent::analysis::observation_query::ObservationClaim::from_artifact",
            "consumer",
            ("replay(&wire, expected_identity, ctx)?", "wire.consume(expected_identity, ctx).map_err(artifact_refusal)?"),
        )
        self._prove(
            "antecedent::analysis::observation_query::consume_observation_query_artifact",
            "consumer",
            ("replay(&wire, expected_identity, ctx)?", "wire.consume(expected_identity, ctx).map_err(artifact_refusal)?"),
        )

    def test_observation_artifact_expecting_forms_bind_the_retained_artifact_first(self):
        self._prove(
            "antecedent::analysis::observation_query::ObservationClaim::from_artifact_expecting",
            "consumer",
            ("antecedent_io::bind_retained_artifact(bytes, retained)", "bytes"),
        )
        self._prove(
            "antecedent::analysis::observation_query::consume_observation_query_artifact_expecting",
            "consumer",
            ("antecedent_io::bind_retained_artifact(bytes, retained)", "bytes"),
        )
