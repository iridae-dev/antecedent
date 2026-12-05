"""Prove the native MZ preparation/replay boundary under source mutations."""

import unittest
from pathlib import Path
from unittest.mock import patch

import rust_execution_mz_transport as mz
from gate_compiled_path import Snapshots
from rust_execution_audit import _method_body
from rust_execution_sources import RustExecutionSources

ROOT = Path(__file__).resolve().parents[1]
_CONSUMER = "antecedent::analysis::api::consume_mz_transport_artifact"


class MzTransportExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RustExecutionSources.from_checkout(ROOT)
        cls.signatures = {fn.audit_key: fn for fn in Snapshots(ROOT).fns}

    def _verify(self, path, expected):
        fn = self.signatures[path]
        definition, = self.index.resolve(path)
        body = _method_body(definition.text(ROOT), definition.name)
        result = mz.classify_mz_transport(ROOT, fn, definition, body)
        self.assertEqual(result and result["disposition"], expected)

    def test_preparations_and_reader_have_exact_source_witnesses(self):
        for path in (
            "antecedent::StudyBuilder::mz_transport",
            "antecedent::StudyBuilder::mz_transport_empirical",
            "antecedent::PreparedMzTransport::refresh",
        ):
            with self.subTest(path=path):
                self._verify(path, "prepared")
        self._verify(_CONSUMER, "consumer")

    def test_preparation_refuses_execution_added_to_compile_helper(self):
        original = mz._free_item
        before = "compile_plans(requests, |request|"

        def executing(root, source, name):
            body = original(root, source, name)
            if (source, name) == (mz._SOURCE, "compile"):
                self.assertIn(before, body)
                return body.replace(before, "execute_points(ctx)?; " + before)
            return body

        with patch.object(mz, "_free_item", side_effect=executing):
            self._verify("antecedent::PreparedMzTransport::refresh", None)

    def test_replay_requires_bit_exact_point_check(self):
        original = mz._typed_item
        before = "stored.to_bits() == fresh.to_bits()"

        def borrowed(root, source, name, owner):
            body = original(root, source, name, owner)
            if (source, name) == (mz._POINT, "replays"):
                self.assertIn(before, body)
                return body.replace(before, "stored.to_bits() == stored.to_bits()")
            return body

        with patch.object(mz, "_typed_item", side_effect=borrowed):
            self._verify(_CONSUMER, None)

    def test_bound_export_and_gated_execution_have_exact_source_witnesses(self):
        self._verify("antecedent::MzTransportResult::export_named", "consumer")
        self._verify("antecedent::PreparedMzTransport::estimate", "computed")

    def test_aliasing_output_layouts_invalidates_export_witness(self):
        original = mz._typed_item

        def borrowed(root, source, name, owner):
            body = original(root, source, name, owner)
            if (source, name) == (mz._PLAN, "with_distinct_output_layout"):
                return "{ self }"
            return body

        with patch.object(mz, "_typed_item", side_effect=borrowed):
            self._verify("antecedent::MzTransportResult::export_named", None)


if __name__ == "__main__":
    unittest.main()
