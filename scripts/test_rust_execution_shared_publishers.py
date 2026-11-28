"""Check the shared native boundaries against changes that would evade them."""

from pathlib import Path
import unittest
from unittest.mock import patch

from gate_compiled_path import Snapshots
from rust_execution_audit import _method_body
from rust_execution_sources import RustExecutionSources
import rust_execution_shared_publishers as publishers

ROOT = Path(__file__).resolve().parents[1]


class SharedPublisherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RustExecutionSources.from_checkout(ROOT)
        cls.signatures = {fn.audit_key: fn for fn in Snapshots(ROOT).fns}

    def classify(self, path):
        fn = self.signatures[path]
        definition, = self.index.resolve(path)
        body = _method_body(definition.text(ROOT), definition.name)
        return publishers.classify_shared_publisher(ROOT, fn, definition, body)

    def test_reviewed_publications_have_concrete_compiler_locations(self):
        for (source, owner, method), (_, _, _, disposition, _) in publishers._ENTRIES.items():
            if owner is None:
                path, = (fn.audit_key for fn in self.signatures.values()
                         if fn.name == method and fn.impl_owner is None
                         and any(d.source == source for d in self.index.resolve(fn.audit_key)))
            else:
                path = f"{owner}::{method}"
            with self.subTest(path=path):
                self.assertEqual(self.classify(path)["disposition"], disposition)

    def test_adaptive_derivation_cannot_be_substituted_after_review(self):
        original = publishers._item_contents

        def changed(root, source, owner, name):
            body = original(root, source, owner, name)
            if source == publishers._REPORT and name == "derive_report":
                return body.replace("let estimand = admit", "let estimand = bypass")
            return body

        with patch.object(publishers, "_item_contents", side_effect=changed):
            self.assertIsNone(self.classify("antecedent::analysis::AdaptiveProcedure::report"))
            self.assertEqual(
                self.classify("antecedent::analysis::AdaptiveProcedure::law")["disposition"],
                "computed",
            )

    def test_ledger_commit_boundary_is_checked_for_every_synthesis(self):
        original = publishers._item_contents

        def changed(root, source, owner, name):
            body = original(root, source, owner, name)
            if source == publishers._LEDGER and name == "combine_numeric":
                return body.replace("self.ledger = staged;", "")
            return body

        with patch.object(publishers, "_item_contents", side_effect=changed):
            for name in ("pool_summaries", "random_effects", "hierarchical_borrowing", "dependence_range"):
                with self.subTest(name=name):
                    self.assertIsNone(self.classify(f"antecedent::EvidenceLedgerSession::{name}"))

    def test_probe_cannot_borrow_a_sibling_participant_owners_receipt(self):
        original = publishers._has_binding

        def changed(root, source, binding):
            if source == publishers._PARTICIPANT and binding.startswith("const PARTICIPANT_FAMILY"):
                return False
            return original(root, source, binding)

        with patch.object(publishers, "_has_binding", side_effect=changed):
            self.assertIsNone(self.classify("antecedent::analysis::ParticipantProcedure::run"))
            self.assertEqual(
                self.classify("antecedent::analysis::ParticipantProcedure::read_history")["disposition"],
                "consumer",
            )

    def test_an_incomplete_cpdag_enumeration_cannot_publish_a_result(self):
        before = "if report.receipt.is_none()"
        original = publishers._entry_contents

        def changed(definition, root):
            contents = original(definition, root)
            if definition.source == publishers._CPDAG:
                self.assertIn(before, contents)
                return contents.replace(before, "if true")
            return contents

        with patch.object(publishers, "_entry_contents", side_effect=changed):
            self.assertIsNone(self.classify("antecedent::PreparedCpdagCompletionScenarios::estimate"))

    def test_decision_evidence_reopens_if_a_shared_prerequisite_publishes(self):
        original = publishers._item_contents

        def changed(root, source, owner, name):
            contents = original(root, source, owner, name)
            if source == publishers._DECISION_EVIDENCE and name == "compile_decision_experiment":
                self.assertIn("Entry::Replay", contents)
                return contents.replace("Entry::Replay", "Entry::Public")
            return contents

        prefix = "antecedent::decision_evidence::compile_and_evidence_from_"
        with patch.object(publishers, "_item_contents", side_effect=changed):
            for design in ("matched_pairs", "joint_switchback"):
                self.assertIsNone(self.classify(prefix + design))
            self.assertEqual(self.classify(prefix + "cluster")["disposition"], "computed")


if __name__ == "__main__":
    unittest.main()
