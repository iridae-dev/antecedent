"""Source-proof regressions for joint-panel execution and consumption."""
from pathlib import Path
import tempfile
import unittest

from rust_execution_joint_panel import (
    _PANEL,
    _panel_gate,
    _public_scope,
    _prepares,
    _stored_panel_output,
    _typed_item,
    _wrapper,
)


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
            copy.write_text((ROOT / source).read_text().replace(
                "let physical = source::physical_choice(&data)?;",
                "let physical = source::physical_choice(&data)?; let _ = estimate(ctx)?;",
            ))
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
