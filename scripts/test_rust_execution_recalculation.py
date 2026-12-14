"""Regression checks for propagation-chain and recalculation audit witnesses."""

import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from _rust_source import lex
from rust_execution_audit import _method_body
from rust_execution_recalculation import _ANALYSIS, classify_recalculation
from test_evidence import _match_bracket

ROOT = Path(__file__).resolve().parents[1]


def classify(root: Path, source: str, name: str, *, owner=None, edit=lambda text: text):
    raw = (root / _ANALYSIS / source).read_text(encoding="utf-8")
    syntax = lex(raw).kept_skeleton
    start = re.search(r"\bpub\s+fn\s+" + name + r"\b", syntax).start()
    brace = syntax.index("{", start)
    declaration = edit(raw[start:_match_bracket(syntax, brace) + 1])
    signature = SimpleNamespace(name=name, impl_owner=owner)
    definition = SimpleNamespace(source=_ANALYSIS + source, text=lambda _: declaration)
    return classify_recalculation(root, signature, definition, _method_body(declaration, name))


class RecalculationExecutionTests(unittest.TestCase):
    def test_shared_recalculation_plans_and_publication(self):
        for source, owner, execute in (
            ("recalc_adjusted.rs", "AdjustedSession", "execute_adjusted_with_receipt"),
            ("recalc_cell.rs", "CellSession", "execute_cell_with_receipt"),
            ("recalc_bayesian.rs", "BayesianSession", "execute_bayesian_with_receipt"),
            ("recalc_design.rs", "DesignSession", "execute_design_with_receipt"),
            ("recalc_receipt.rs", "RecalcSession", "execute_with_receipt"),
        ):
            with self.subTest(source=source):
                self.assertEqual(classify(ROOT, source, "plan", owner=owner)["disposition"], "prepared")
                self.assertEqual(classify(ROOT, source, execute)["disposition"], "computed")
                self.assertIsNone(classify(
                    ROOT, source, execute,
                    edit=lambda body: body.replace("publication.finish", "drop(publication); Ok"),
                ))

    def test_temporal_success_publishes_current_recomputation_and_replay_does_not(self):
        source = "recalc_temporal.rs"
        execute = "execute_temporal_with_receipt"
        replay = "consume_temporal_recalc_artifact"
        self.assertEqual(classify(ROOT, source, execute)["disposition"], "computed")
        self.assertEqual(classify(ROOT, source, replay)["disposition"], "consumer")
        for name, before, after in (
            (execute, "ProgramCell::RecalculationTemporal", "ProgramCell::RecalculationComposite"),
            (execute, "publication.finish", "drop(publication); Ok"),
            (replay, "execute_temporal(", "execute_temporal_with_receipt("),
            (replay, "!wire.matches_reports", "wire.matches_reports"),
        ):
            with self.subTest(name=name, before=before):
                self.assertIsNone(classify(ROOT, source, name, edit=lambda text, after=after, before=before: text.replace(before, after)))

    def test_chain_compile_rejects_execution_planted_in_its_helper(self):
        source = "propagation_chain.rs"
        name = "compile_propagation_chain"
        self.assertEqual(classify(ROOT, source, name)["disposition"], "prepared")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / _ANALYSIS / source
            path.parent.mkdir(parents=True)
            path.write_text((ROOT / _ANALYSIS / source).read_text(encoding="utf-8").replace(
                "Ok(PropagationChainPlan { lowered: Arc::new(lowered), program, prepared })",
                "let _ = run_now(ctx)?; Ok(PropagationChainPlan { lowered: Arc::new(lowered), program, prepared })",
            ), encoding="utf-8")
            self.assertIsNone(classify(root, source, name))

    def test_dr_prediction_requires_its_declared_unit_and_successful_model_output(self):
        source, name, owner = "recalc_dr.rs", "predict", "DrSession"
        self.assertEqual(classify(ROOT, source, name, owner=owner)["disposition"], "computed")
        for before, after in (
            ("ProgramCell::RecalculationDoublyRobust", "ProgramCell::RecalculationTemporal"),
            ("publication.finish(predicted)", "predicted"),
        ):
            with self.subTest(before=before):
                self.assertIsNone(classify(
                    ROOT, source, name, owner=owner, edit=lambda text, after=after, before=before: text.replace(before, after),
                ))

    def test_dr_recalculation_uses_retained_scores_inside_its_own_publication(self):
        source, name = "recalc_dr.rs", "execute_dr_with_receipt"
        self.assertEqual(classify(ROOT, source, name)["disposition"], "computed")
        self.assertIsNone(classify(
            ROOT, source, name,
            edit=lambda text: text.replace(".retarget_retained(", ".retarget("),
        ))


if __name__ == "__main__":
    unittest.main()
