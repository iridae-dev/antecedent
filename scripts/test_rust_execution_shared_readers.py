"""Reader witnesses follow exact compiler paths and reject changed validation."""
from pathlib import Path
import unittest
from unittest.mock import patch

from gate_compiled_path import Snapshots
from rust_execution_audit import _method_body
from rust_execution_shared_readers import _BY_SIGNATURE, classify_shared_reader
from rust_execution_sources import RustExecutionSources


ROOT = Path(__file__).resolve().parents[1]
_TEMPORAL = "antecedent::analysis::api::consume_temporal_transport_artifact"
_MIXED_SOURCE = "antecedent::analysis::api::consume_mixed_source_artifact"


class SharedReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RustExecutionSources.from_checkout(ROOT)
        cls.functions = {fn.audit_key: fn for fn in Snapshots(ROOT).fns}

    def classify(self, signature):
        fn = self.functions[signature]
        definition, = self.index.resolve(signature)
        body = _method_body(definition.text(ROOT), fn.name)
        return classify_shared_reader(ROOT, fn, definition, body)

    def test_reviewed_readers_use_their_exact_compiler_definitions(self):
        for signature in _BY_SIGNATURE:
            with self.subTest(signature=signature):
                self.assertEqual(
                    self.classify(signature)["disposition"], _BY_SIGNATURE[signature].disposition
                )

    def test_replacing_the_checked_dependency_invalidates_only_its_readers(self):
        original = Path.read_bytes

        def changed(path):
            content = original(path)
            if path.name == "temporal_transport_artifact.rs":
                before = b"if crate::to_cbor(&replayed)? != crate::to_cbor(&wire.report)?"
                self.assertIn(before, content)
                return content.replace(before, b"if false")
            return content

        with patch.object(Path, "read_bytes", changed):
            self.assertIsNone(self.classify(_TEMPORAL))
            self.assertIsNotNone(self.classify(_MIXED_SOURCE))

    def test_changing_the_replayed_wrapper_changes_its_exact_witness(self):
        definition, = self.index.resolve(_TEMPORAL)
        fn = self.functions[_TEMPORAL]
        text = definition.text(ROOT)
        changed = text.replace("consume_with_limits(bytes, limits, ctx)?.1", "publish(ctx)?")
        self.assertNotEqual(changed, text)
        with patch.object(type(definition), "text", return_value=changed):
            self.assertIsNone(classify_shared_reader(
                ROOT, fn, definition, _method_body(changed, fn.name)
            ))


if __name__ == "__main__":
    unittest.main()
