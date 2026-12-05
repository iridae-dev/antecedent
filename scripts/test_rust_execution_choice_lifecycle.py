"""Verify checked choice preparation and historical readers against exact source spans."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from rust_execution_audit import _method_body
from rust_execution_choice_lifecycle import _FACADE, _READER, classify_choice_lifecycle
from rust_execution_sources import RustExecutionSources

ROOT = Path(__file__).resolve().parents[1]


class ChoiceLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RustExecutionSources.from_checkout(ROOT)

    def check(self, name, owner=None, root=ROOT):
        [item] = self.index.resolve(name, source=_FACADE)
        fn = SimpleNamespace(impl_owner=owner, name=item.name)
        return classify_choice_lifecycle(root, fn, item, _method_body(item.text(ROOT), item.name))

    def test_checked_context_and_historical_result_are_owned_by_the_concrete_session(self):
        for name, expected in (
            ("prepare_with_context", "prepared"),
            ("consume_current", "consumer"),
        ):
            result = self.check(f"antecedent::ChoiceInferenceSession::{name}", "ChoiceInferenceSession")
            self.assertEqual(result["disposition"], expected)
        for name in ("consume_choice_inference_result_artifact", "retained_source_from_artifact"):
            self.assertEqual(self.check(f"antecedent::analysis::api::{name}")["disposition"], "consumer")

    def test_private_reader_cannot_enter_the_live_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / _READER
            target.parent.mkdir(parents=True)
            text = (ROOT / _READER).read_text(encoding="utf-8")
            altered = text.replace(
                "replay_choice_result(&contract, &spec, ctx)",
                "compute_choice_result(&contract, &spec, ctx)",
            )
            self.assertNotEqual(text, altered)
            target.write_text(altered, encoding="utf-8")
            self.assertIsNone(self.check(
                "antecedent::analysis::api::consume_choice_inference_result_artifact", root=root,
            ))


if __name__ == "__main__":
    unittest.main()
