"""Check exact candidate and callback recalculation source boundaries."""

from pathlib import Path
from types import SimpleNamespace
import unittest

from rust_execution_recalc_exact import _ENTRIES, _EXTERNAL, _JOINT
from rust_execution_recalc_exact import classify_exact_recalculation
from rust_execution_sources import RustExecutionSources

ROOT = Path(__file__).resolve().parents[1]


class ExactRecalculationBoundaryTests(unittest.TestCase):
    def witnesses(self, key, *, change=lambda text: text):
        source, owner, name = key
        path = (
            f"{owner}::{name}" if owner else
            f"antecedent::analysis::recalc_joint_bayesian::{name}"
        )
        definitions = RustExecutionSources.from_checkout(ROOT).resolve(path)
        signature = SimpleNamespace(impl_owner=owner, name=name)
        witnesses = []
        for entry in definitions:
            self.assertEqual(entry.source, source)
            span = entry.text(ROOT)
            definition = SimpleNamespace(source=source, text=lambda _: change(span))
            witness = classify_exact_recalculation(ROOT, signature, definition, span)
            if witness is not None:
                witnesses.append(witness)
        return witnesses

    def test_joint_candidate_and_attested_forwarding_have_distinct_authority(self):
        for key, (_, _, disposition, _) in _ENTRIES.items():
            with self.subTest(entry=key):
                self.assertEqual(
                    [witness["disposition"] for witness in self.witnesses(key)],
                    [disposition],
                )

    def test_joint_candidate_cannot_borrow_the_measured_transport_unit(self):
        key = (_JOINT, None, "execute_joint_bayesian_with_receipt")
        self.assertEqual(self.witnesses(key, change=lambda text: text.replace(
            "ProgramCell::JointBayesianRecalculation", "ProgramCell::JointBayesianTransport",
        )), [])

    def test_external_callback_must_check_provider_identity_before_invocation(self):
        key = (_EXTERNAL, "antecedent::analysis::recalc_external::ExternalCallbackSession", "execute")
        self.assertEqual(self.witnesses(key, change=lambda text: text.replace(
            "provider.descriptor() != &request.descriptor", "false",
        )), [])


if __name__ == "__main__":
    unittest.main()
