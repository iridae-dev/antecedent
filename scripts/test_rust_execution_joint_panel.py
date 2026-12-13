"""Source-proof regressions for joint-panel execution and consumption."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from rust_execution_joint_panel import (
    _PANEL,
    _design_replay,
    _entry_wrapped_output,
    _experiment_scope,
    _panel_gate,
    _panel_response_scope,
    _prepares,
    _public_scope,
    _stored_panel_output,
    _typed_item,
    _wrapper,
)
from rust_execution_joint_panel_reviews import classify_reviewed_panel
from test_evidence import rust_items

ROOT = Path(__file__).resolve().parents[1]


class JointPanelExecutionTest(unittest.TestCase):
    def test_same_typed_publication_owns_only_complete_success(self):
        source = _PANEL + "/imputed.rs"
        owner = "PreparedJointPanelImputation"
        body = _typed_item(ROOT, source, "estimate", owner)
        self.assertTrue(_panel_gate(ROOT))
        self.assertTrue(_public_scope(ROOT, source, owner, body))
        for planted in (
            body.replace("publication.finish", "let publication = other; publication.finish"),
            body.replace("publication.finish", "if diagnostic { return Ok(output()); } publication.finish"),
            body.replace("&self.program", "&self.precondition"),
            body.replace("Entry::Public", "Entry::Child"),
            body.replace("publication.finish", "fake.finish"),
        ):
            with self.subTest(planted=planted[-90:]):
                self.assertFalse(_public_scope(ROOT, source, owner, planted))

    def test_same_typed_helper_owns_retained_results(self):
        source = _PANEL + ".rs"
        owner = "PreparedStudy<JointPanelState>"
        body = _typed_item(ROOT, source, "estimate", owner)
        self.assertTrue(_wrapper(ROOT, source, owner, body))
        self.assertFalse(_wrapper(ROOT, source, "PreparedStudy<OtherState>", body))
        self.assertFalse(_wrapper(ROOT, source, owner, body.replace("Entry::Public", "Entry::Child")))

        diagnostics = _typed_item(ROOT, source, "estimate_with_nuts_diagnostics", owner)
        self.assertTrue(_wrapper(ROOT, source, owner, diagnostics))
        original = (ROOT / source).read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as temporary:
            copy = Path(temporary) / source
            copy.parent.mkdir(parents=True)
            for before, after in (
                (".map(|(result, _)| result)", ".map(|(_, diagnostics)| diagnostics)"),
                ("publication.finish(result)", "other.finish(result)"),
            ):
                with self.subTest(mutated=before):
                    self.assertIn(before, original)
                    copy.write_text(original.replace(before, after), encoding="utf-8")
                    self.assertFalse(_wrapper(Path(temporary), source, owner, body))

    def test_streamed_output_publishes_the_retargeted_program_and_context(self):
        source = _PANEL + "/streamed.rs"
        owner, name = "JointPanelResult", "project_frozen_streamed"
        body = _typed_item(ROOT, source, name, owner)
        self.assertTrue(_panel_response_scope(ROOT, owner, name, body))
        for planted in (
            body.replace("prepared.enter_publication", "self.program.enter_publication"),
            body.replace("Entry::Public", "Entry::Replay"),
            body.replace("let result = scoped", "let result = ctx"),
            body.replace("let result = scoped", "let scoped = ctx; let result = scoped"),
        ):
            self.assertFalse(_panel_response_scope(ROOT, owner, name, planted))

    def test_experiment_ranking_finishes_the_ranked_values(self):
        source = _PANEL + "/experiment/joint.rs"
        owner, name = "PanelJointExperimentResult", "rank_next_samples"
        body = _typed_item(ROOT, source, name, owner)
        self.assertTrue(_experiment_scope(ROOT, source, owner, name, body))
        self.assertFalse(_experiment_scope(
            ROOT, source, owner, name, body.replace("self.conditioned(component)", "self.conditioned(0)"),
        ))
        self.assertFalse(_experiment_scope(
            ROOT, source, owner, name, body.replace("publication.finish", "unrelated.finish"),
        ))

    def test_design_replay_checks_the_current_handle_and_historical_entry(self):
        for source, owner in (
            (_PANEL + "/designs.rs", "PreparedJointDesign"),
            (_PANEL + "/designs/native.rs", "PreparedNativeJointDesign"),
        ):
            name = "consume_current_with_limits"
            with self.subTest(owner=owner):
                body = _typed_item(ROOT, source, name, owner)
                self.assertIsNotNone(_design_replay(ROOT, source, owner, name, body))
                for planted in (
                    body.replace("Entry::Replay", "Entry::Public"),
                    body.replace("!= &wire.law", "== &wire.law"),
                ):
                    self.assertIsNone(_design_replay(ROOT, source, owner, name, planted))

    def test_selection_replay_and_public_execution_use_distinct_entries(self):
        source = _PANEL + "/selection.rs"
        owner = "PreparedRandomizedSelection"
        execute = _typed_item(ROOT, source, "execute", owner)
        self.assertTrue(_entry_wrapped_output(ROOT, source, owner, "execute", execute))
        self.assertFalse(_entry_wrapped_output(
            ROOT, source, owner, "execute", execute.replace("Entry::Public", "Entry::Replay"),
        ))

        name = "replay_randomized_selection"
        _, items = rust_items(ROOT / source)
        [item] = [item for item in items if item.kind == "fn" and item.name == name]
        definition = (ROOT / source).read_text(encoding="utf-8")[item.start:item.body[1]]
        for before, after in (
            ("Entry::Replay", "Entry::Public"),
            ("result.report() != d.report", "result.report() == d.report"),
        ):
            with self.subTest(mutated=before):
                replay = SimpleNamespace(source=source, text=lambda _: definition)
                self.assertEqual(classify_reviewed_panel(ROOT, replay, "", name)["disposition"], "consumer")
                replay.text = lambda _, after=after, before=before: definition.replace(before, after)
                self.assertIsNone(classify_reviewed_panel(ROOT, replay, "", name))

    def test_prepare_checks_lowering_and_never_fits(self):
        source = _PANEL + ".rs"
        owner = "PreparedStudy<JointPanelState>"
        body = _typed_item(ROOT, source, "compile_joint_panel_with_policy", owner)
        preparation = _typed_item(ROOT, source, "prepare_joint_panel", "Study")
        self.assertTrue(_prepares(ROOT, source, owner, body))
        self.assertTrue(_prepares(ROOT, source, "Study", preparation))
        with tempfile.TemporaryDirectory() as temporary:
            copy = Path(temporary) / source
            copy.parent.mkdir(parents=True)
            copy.write_text((ROOT / source).read_text(encoding="utf-8").replace(
                "let physical = source::physical_choice(&data)?;",
                "let physical = source::physical_choice(&data)?; let _ = estimate(ctx)?;",
            ), encoding="utf-8")
            self.assertFalse(_prepares(Path(temporary), source, owner, body))

    def test_stored_outputs_keep_current_identity_and_ledger(self):
        for source, owner in (
            (_PANEL + "/artifact.rs", "JointPanelResult"),
            (_PANEL + "/experiment.rs", "PanelExperimentResult"),
        ):
            with self.subTest(owner=owner):
                consume = _typed_item(ROOT, source, "consume_current", owner)
                export = _typed_item(ROOT, source, "export", owner)
                self.assertIsNotNone(_stored_panel_output(consume, owner, "consume_current"))
                self.assertIsNotNone(_stored_panel_output(export, owner, "export"))
                self.assertIsNone(_stored_panel_output(
                    consume.replace("!= self.artifact_program", "== self.artifact_program"),
                    owner, "consume_current",
                ))
                self.assertIsNone(_stored_panel_output(
                    "let recomputed = estimate(ctx)?;" + export, owner, "export",
                ))


if __name__ == "__main__":
    unittest.main()
