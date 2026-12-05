"""Regression tests for compiled kernel archive and replay ownership."""

import unittest
from pathlib import Path

from gate_compiled_path import Snapshots
from rust_execution_kernel_artifacts import (
    _KERNEL,
    _compact,
    _definition_body,
    _prepares_threshold,
    _verified_replay,
    classify_kernel_artifact,
)
from rust_execution_sources import RustExecutionSources

ROOT = Path(__file__).resolve().parents[1]


class KernelArtifactExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RustExecutionSources.from_checkout(ROOT)
        cls.signatures = {fn.audit_key: fn for fn in Snapshots(ROOT).fns}

    def _entry(self, module, function):
        path = f"antecedent::analysis::kernel_programs::{module}::{function}"
        source = f"{_KERNEL}{module}.rs"
        definition, = self.index.resolve(path, source=source)
        body = _definition_body(ROOT, self.index, path, source)
        return self.signatures[path], definition, body

    def test_export_uses_the_same_compiled_result_for_bytes_and_identity(self):
        fn, definition, body = self._entry("bridge_images", "CompiledBridgeImage::export_with_identity")
        verified = classify_kernel_artifact(ROOT, self.index, fn, definition, body)
        self.assertEqual(verified["disposition"], "forwarded")
        for mutated in (
            body.replace("result.identity()", "other.identity()"),
            body.replace("&result, self.lowered()", "&other, self.lowered()"),
            body.replace("self.execute(ctx)?", "another.execute(ctx)?"),
        ):
            with self.subTest(mutated=mutated):
                self.assertIsNone(classify_kernel_artifact(ROOT, self.index, fn, definition, mutated))

    def test_replay_checks_caller_expected_identities(self):
        for module in ("bridge_images", "patient_surrogate"):
            _, definition, body = self._entry(module, f"consume_{module.removesuffix('s')}")
            compact = _compact(body)
            self.assertTrue(_verified_replay(ROOT, definition.source, module, compact))
            self.assertFalse(_verified_replay(
                ROOT, definition.source, module, compact.replace("bytes,program,result", "bytes,result,result"),
            ))

    def test_threshold_only_prepares_the_retained_interval(self):
        _, definition, body = self._entry("bridge_images", "CompiledBridgeImage::compile_threshold")
        compiler = _definition_body(ROOT, self.index, "antecedent::Study::compile_bridge_image", definition.source)
        self.assertTrue(_prepares_threshold(_compact(body), compiler))
        self.assertFalse(_prepares_threshold(
            _compact(body), compiler.replace("interval.require_interval()?", "interval.evaluate(ctx)?"),
        ))
