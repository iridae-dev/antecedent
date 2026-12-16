"""Test the shared Rust decision and composition source witnesses."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from detail_constants import resolve_rust
from rust_execution_composition_families import (
    _ENTRIES,
    _HELPERS,
    classify_composition_families,
)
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

    def assert_shared_mutation_rejected(self, helper, before, after):
        """Every owner must lose its witness if the shared implementation changes."""
        keys = [key for key, entry in _ENTRIES.items() if helper in entry[1]]
        self.assertTrue(keys)
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            for source in {_HELPERS[name][0] for key in keys for name in _ENTRIES[key][1]}:
                destination = root / source
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text((ROOT / source).read_text(encoding="utf-8"), encoding="utf-8")
            for key in keys:
                self.assertEqual(len(self.witnesses(key, root=root)), 1, key)
            source = root / _HELPERS[helper][0]
            text = source.read_text(encoding="utf-8")
            self.assertIn(before, text)
            source.write_text(text.replace(before, after), encoding="utf-8")
            for key in keys:
                self.assertEqual(self.witnesses(key, root=root), [], key)

    def test_internal_evidence_ranking_cannot_publish_an_independent_result(self):
        self.assert_shared_mutation_rejected(
            "execute_routes", "Some(evaluate_for_evidence_plan(value_request(",
            "Some(design_ranking::evaluate(value_request(",
        )

    def test_valuation_receipts_require_a_successful_ranking(self):
        self.assert_shared_mutation_rejected(
            "publish_valuations", "if result.is_ok() {", "if result.is_err() {",
        )

    def test_study_ranking_suppresses_nested_evsi_receipts(self):
        self.assert_shared_mutation_rejected(
            "run_study_evaluation", "DeferredPublications::capture(|| compiled.execute(",
            "publish_immediately(|| compiled.execute(",
        )

    def test_split_cannot_use_the_analysis_rows_for_discovery(self):
        self.assert_shared_mutation_rejected(
            "discover_part", "adapter.run_kernel(contract, &split.discovery, ctx)",
            "adapter.run_kernel(contract, &split.analysis, ctx)",
        )

    def test_retained_study_ranking_cannot_ignore_changed_admission(self):
        key = next(key for key in _ENTRIES if (key[1] or "").endswith("::PreparedStudyEvaluation"))
        self.assertEqual(self.witnesses(key, change=lambda text: text.replace(
            "ctx.admission().available().bytes() == self.available", "true",
        )), [])

    def test_retained_split_cannot_claim_an_interval(self):
        key = next(key for key in _ENTRIES if (key[1] or "").endswith("::PreparedSplitDiscovery"))
        self.assertEqual(self.witnesses(key, change=lambda text: text.replace(
            "publication.finish_without_interval(", "publication.finish(",
        )), [])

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
