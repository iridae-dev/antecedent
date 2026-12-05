"""Regressions for exact artifact ownership and neutral replay."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from rust_execution_artifact_families import (
    _ANALYSIS,
    _REVIEWS,
    _declaration,
    classify_artifact_family,
)

ROOT = Path(__file__).resolve().parents[1]


def classify(root, key, edit=lambda text: text):
    source, owner, name = key
    text = edit(_declaration(root, source, owner, name))
    signature = SimpleNamespace(name=name, impl_owner=owner)
    definition = SimpleNamespace(source=_ANALYSIS + source, text=lambda _: text)
    return classify_artifact_family(root, signature, definition, text)


class ArtifactFamilyTests(unittest.TestCase):
    def test_reviewed_shared_paths(self):
        for key, (disposition, _, _) in _REVIEWS.items():
            with self.subTest(key=key):
                self.assertEqual(classify(ROOT, key)["disposition"], disposition)

    def test_plain_dose_grid_and_polynomial_posterior_cannot_borrow_sibling_credit(self):
        for key, old, new in (
            (
                ("dose_grid_functional.rs", "DoseGridFunctional", "evaluate_with_context"),
                "if request.bias_aware.is_some()",
                "if request.bias_aware.is_none()",
            ),
            (
                ("bayesian_posterior_row.rs", "PreparedStudy<PosteriorRowPreparedState>", "estimate"),
                "ProgramCell::DoseGridPosteriorRow,\n            \"PreparedStudy<PosteriorRowPreparedState>::estimate\"",
                "ProgramCell::DoseGridFunctionalBayesian,\n            \"PreparedStudy<PosteriorRowPreparedState>::estimate\"",
            ),
            (
                ("bayesian_posterior_row.rs", "PreparedStudy<PosteriorRowPreparedState>", "estimate"),
                '"posterior_quantile"',
                '"analytic_se"',
            ),
        ):
            with self.subTest(key=key, old=old):
                self.assertIsNone(classify(ROOT, key, lambda text, new=new, old=old: text.replace(old, new)))

    def test_export_and_consume_cannot_publish_through_the_shared_recomputation(self):
        path = "sequential_policy_reliability.rs"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / (_ANALYSIS + path)
            source.parent.mkdir(parents=True)
            original = (ROOT / (_ANALYSIS + path)).read_text(encoding="utf-8")
            source.write_text(original.replace(
                "self.evaluate_within_program(&scoped)\n    }",
                "self.execute(&scoped)\n    }",
            ), encoding="utf-8")
            for owner, name in (
                ("SequentialPolicyReliabilityPlan", "export"),
                ("", "consume_sequential_policy_reliability"),
            ):
                with self.subTest(name=name):
                    self.assertIsNone(classify(root, (path, owner, name)))

    def test_candidate_replay_requires_the_retained_receipt(self):
        key = ("categorical_posterior_candidate.rs", "", "replay")
        self.assertIsNone(classify(
            ROOT, key, lambda text: text.replace("candidate.receipt != expected", "false"),
        ))

    def test_compiled_bias_aware_sealing_requires_success_before_receipt(self):
        key = ("compiled_dose_grid_bias_aware.rs", "Study", "seal_dose_grid_bias_aware")
        for before, after in (
            ("compiled.evaluate(&scoped)?", "compiled.execute(&scoped)?"),
            ("publication.finish(Ok(SealedDoseGridBiasAware", "Ok(SealedDoseGridBiasAware"),
        ):
            with self.subTest(before=before):
                self.assertIsNone(classify(ROOT, key, lambda text, after=after, before=before: text.replace(before, after)))


if __name__ == "__main__":
    unittest.main()
