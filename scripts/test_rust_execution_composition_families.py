"""Test the shared Rust decision and composition source witnesses."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from detail_constants import resolve_rust
from rust_execution_composition_families import _ENTRIES, _HELPERS, classify_composition_families
from test_evidence import rust_items

ROOT = Path(__file__).resolve().parents[1]


class CompositionFamilyExecutionTests(unittest.TestCase):
    def witnesses(self, key, *, root=ROOT, change=lambda text: text):
        source, owner, name = key
        contents = resolve_rust((ROOT / source).read_text(encoding="utf-8"))
        _, items = rust_items(ROOT / source)
        signature = SimpleNamespace(impl_owner=owner, name=name)
        witnesses = []
        for item in items:
            if item.kind != "fn" or item.name != name:
                continue
            span = contents[item.start:item.body[1]]
            definition = SimpleNamespace(source=source, text=lambda _, span=span: change(span))
            result = classify_composition_families(root, signature, definition, span)
            if result is not None:
                witnesses.append(result)
        return witnesses

    def test_each_reviewed_entry_resolves_only_its_concrete_span(self):
        for entry, (_, _, disposition, _) in _ENTRIES.items():
            with self.subTest(entry=entry):
                self.assertEqual(
                    [witness["disposition"] for witness in self.witnesses(entry)],
                    [disposition],
                )

    def test_choice_publisher_cannot_borrow_a_sibling_calibration(self):
        key = (
            "crates/antecedent/src/analysis/choice_inference.rs",
            "antecedent::ChoiceInferenceSession",
            "rank_studies",
        )
        self.assertEqual(self.witnesses(key, change=lambda text: text.replace(
            "propagation_chain.choice_pooled_study_ranking", "planning.choice_study_ranking",
        )), [])

    def test_losing_the_chain_prerequisite_invalidates_both_decision_witnesses(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            keys = [key for key in _ENTRIES if key[1] in {
                "antecedent::analysis::ChainDecisionPlan", "antecedent::analysis::ChainRobustDecisionPlan",
            }]
            for source in {
                _HELPERS[name][0] for key in keys for name in _ENTRIES[key][1]
            }:
                destination = root / source
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text((ROOT / source).read_text(encoding="utf-8"), encoding="utf-8")
            for key in keys:
                self.assertEqual(len(self.witnesses(key, root=root)), 1)
            source = root / "crates/antecedent/src/analysis/propagation_chain_decision.rs"
            original = source.read_text(encoding="utf-8")
            changed = original.replace(
                'UnitId::new("propagation_chain.propagation_chain")',
                'UnitId::new("propagation_chain.source_evidence_resolution")',
                1,
            )
            self.assertNotEqual(original, changed)
            source.write_text(changed, encoding="utf-8")
            for key in keys:
                self.assertEqual(self.witnesses(key, root=root), [])

    def test_unchecked_source_resume_cannot_earn_the_verification_receipt(self):
        key = ("crates/antecedent/src/analysis/source_evidence.rs", "antecedent::analysis::source_evidence::SourceResolution", "execute")
        self.assertEqual(self.witnesses(key, change=lambda text: text.replace(
            "evidence.require_same_source(&SourceEvidence::from_result_within(&bytes, &scoped)?)?;",
            "drop(bytes);",
        )), [])


if __name__ == "__main__":
    unittest.main()
