"""The preparation census requires compiler spans and the exact shared helper."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, mock

from rust_execution_audit import _method_body
import rust_execution_shared_preparations as preparations
from rust_execution_sources import RustExecutionSources


ROOT = Path(__file__).resolve().parents[1]
ORDINARY = "antecedent::Study::compile_for_contract_decision"
TRADEOFF = "antecedent::analysis::preference_decision::compile_preference_decision_across_studies"
UNRELATED = "antecedent::analysis::descriptive_programs::compile_descriptive"


class SharedPreparationTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RustExecutionSources.from_checkout(ROOT)

    def verify(self, path, *, change_definition=None, append=""):
        definition, = self.index.resolve(path)
        fn = SimpleNamespace(
            audit_key=path, name=definition.name, impl_owner=definition.impl_owner,
        )
        body = _method_body(definition.text(ROOT), definition.name)
        if change_definition is not None:
            definition = change_definition(definition)
        return preparations.classify_shared_preparations(ROOT, fn, definition, body + append)

    def test_exact_compiler_definitions_have_verified_dispositions(self):
        for path, (_, _, _, disposition, _) in preparations._BY_PATH.items():
            with self.subTest(path=path):
                proof = self.verify(path)
                self.assertIsNotNone(proof)
                self.assertEqual(proof["disposition"], disposition)

    def test_changed_shared_lowerer_reopens_every_caller_in_its_family(self):
        read = preparations._helper

        def changed(root, source, owner, name):
            item = read(root, source, owner, name)
            if source == "execute/compile_preference.rs" and name == "compile_entries":
                return item.replace("let mut structures", "publish_early(); let mut structures", 1)
            return item

        with mock.patch.object(preparations, "_helper", side_effect=changed):
            self.assertIsNone(self.verify(ORDINARY))
            self.assertIsNone(self.verify(TRADEOFF))
            self.assertIsNotNone(self.verify(UNRELATED))

    def test_different_source_or_added_evaluation_does_not_inherit_the_witness(self):
        self.assertIsNone(self.verify(ORDINARY, append="; evaluate()?"))
        self.assertIsNone(
            self.verify(ORDINARY, change_definition=lambda d: replace(d, source="unrelated.rs"))
        )
        self.assertIsNone(
            self.verify(ORDINARY, change_definition=lambda d: replace(d, impl_owner="Other"))
        )
