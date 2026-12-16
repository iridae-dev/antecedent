"""Regressions for exact artifact ownership and neutral replay."""

import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from rust_execution_artifact_families import (
    _ANALYSIS,
    _BODIES,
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
    def assert_direct_mutation_rejected(self, key, before, after):
        text = _declaration(ROOT, *key)
        self.assertIn(before, text)
        self.assertNotEqual(before, after)
        self.assertIsNotNone(classify(ROOT, key))
        self.assertIsNone(classify(ROOT, key, lambda body: body.replace(before, after)))

    def assert_dependency_mutation_rejected(self, keys, path, before, after):
        # Copy every dependency so a missing helper cannot masquerade as detecting the edit.
        files = {path}
        for key in keys:
            files.add(key[0])
            files.update(helper[0] for helper in _REVIEWS[key][2])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / _ANALYSIS).mkdir(parents=True)
            for name in files:
                shutil.copyfile(ROOT / (_ANALYSIS + name), root / (_ANALYSIS + name))
            for key in keys:
                self.assertIsNotNone(classify(root, key), key)
            source = root / (_ANALYSIS + path)
            original = source.read_text(encoding="utf-8")
            self.assertEqual(original.count(before), 1, before)
            self.assertNotEqual(before, after)
            source.write_text(original.replace(before, after), encoding="utf-8")
            for key in keys:
                with self.subTest(key=key, mutation=before):
                    self.assertIsNone(classify(root, key))

    def test_all_pinned_bodies_are_reachable(self):
        dependencies = {item for _, _, helpers in _REVIEWS.values() for item in helpers}
        self.assertEqual(set(_BODIES), set(_REVIEWS) | dependencies)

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
                self.assert_direct_mutation_rejected(key, old, new)

    def test_export_and_consume_cannot_publish_through_the_shared_recomputation(self):
        path = "sequential_policy_reliability.rs"
        self.assert_dependency_mutation_rejected(
            (
                (path, "SequentialPolicyReliabilityPlan", "export"),
                (path, "", "consume_sequential_policy_reliability"),
            ),
            path,
            "self.evaluate_within_program(&scoped)\n    }",
            "self.execute(&scoped)\n    }",
        )

    def test_candidate_replay_requires_the_retained_receipt(self):
        key = ("categorical_posterior_candidate.rs", "", "replay")
        self.assert_direct_mutation_rejected(key, "candidate.receipt != expected", "false")

    def test_compiled_bias_aware_sealing_requires_success_before_receipt(self):
        path = "compiled_dose_grid_bias_aware.rs"
        keys = (
            (path, "Study", "seal_dose_grid_bias_aware"),
            ("dose_grid_functional.rs", "DoseGridFunctional", "evaluate_with_context"),
            ("dose_grid_functional.rs", "PreparedDoseGridFunctional", "run"),
        )
        for before, after in (
            ("self.evaluate(&scoped)?", "self.execute(&scoped)?"),
            (
                "publication.finish(Ok((DoseGridFunctional::from_artifact(artifact), run)))",
                "Ok((DoseGridFunctional::from_artifact(artifact), run))",
            ),
            ("request.check_bias_aware()?", "0"),
            ("RngFactory::from_seed(band_seed)", "RngFactory::from_seed(1)"),
            (
                "DoseGridArtifactWire::seal_bias_aware_fit(request, &run.fit)?",
                "DoseGridArtifactWire::seal_with_context(request, &scoped)?",
            ),
        ):
            with self.subTest(before=before):
                self.assert_dependency_mutation_rejected(keys, path, before, after)

    def test_grid_cell_cannot_credit_an_ordinary_row_as_quadratic(self):
        path = "dose_grid_functional.rs"
        self.assert_dependency_mutation_rejected(
            (
                (path, "DoseGridFunctional", "evaluate_with_context"),
                (path, "PreparedDoseGridFunctional", "run"),
            ),
            path,
            "if request.quadratic_mean {",
            "if !request.quadratic_mean {",
        )

    def test_each_private_runner_is_required_by_fresh_and_prepared_owners(self):
        for path, owner, fresh in (
            ("categorical_treatment.rs", "CategoricalTreatment", "evaluate_declared"),
            ("dose_grid_functional.rs", "DoseGridFunctional", "evaluate_with_context"),
            ("latent_class_effects.rs", "LatentClassEffects", "fit_with"),
            ("nonlinear_mediation.rs", "NonlinearMediation", "estimate_with"),
            ("temporal_counterfactual.rs", "TemporalCounterfactual", "evaluate"),
            ("vector_treatment.rs", "VectorTreatment", "evaluate_with"),
        ):
            keys = [(path, owner, fresh), (path, "Prepared" + owner, "run")]
            if owner == "CategoricalTreatment":
                keys.append((path, owner, "evaluate_with"))
            with self.subTest(owner=owner):
                self.assert_dependency_mutation_rejected(
                    keys, path, "Some(family) => family.enter(ctx),", "Some(_) => unreachable!(),"
                )

    def test_retained_run_checks_constructor_and_live_publication(self):
        path = "categorical_treatment.rs"
        keys = [(path, "PreparedCategoricalTreatment", "run")]
        self.assert_dependency_mutation_rejected(
            keys, path, "declared_question(&request, Some(&rows))", "declared_question(&request, None)",
        )
        self.assert_dependency_mutation_rejected(
            keys, "supplied_terminal.rs", "enter_lowered_program(ctx, self.cell, &self.lowered)",
            "enter_lowered_program(ctx, ProgramCell::VectorTreatmentFit, &self.lowered)",
        )


if __name__ == "__main__":
    unittest.main()
