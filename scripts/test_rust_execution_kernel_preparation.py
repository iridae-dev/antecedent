"""Regression coverage for source-derived kernel preparation ownership."""

import unittest
from pathlib import Path

from gate_compiled_path import Snapshots
from rust_execution_audit import _method_body
from rust_execution_kernel_preparation import (
    _KERNEL,
    _codec_call,
    _compiler_is_retained,
    classify_kernel_preparation,
)
from rust_execution_sources import RustExecutionSources

ROOT = Path(__file__).resolve().parents[1]


class KernelPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RustExecutionSources.from_checkout(ROOT)
        cls.signatures = {fn.audit_key: fn for fn in Snapshots(ROOT).fns}

    def _entry(self, path):
        definition, = self.index.resolve(path)
        body = _method_body(definition.text(ROOT), definition.name)
        return self.signatures[path], definition, body

    def test_shared_compiler_only_retains_input_and_lowers(self):
        source = (ROOT / _KERNEL / "mod.rs").read_text(encoding="utf-8")
        self.assertTrue(_compiler_is_retained(source))
        changed = source.replace(
            "let lowered = Arc::new(lower(shape, canonical)?);",
            "let _ = evaluate(input, ctx)?;\nlet lowered = Arc::new(lower(shape, canonical)?);",
        )
        self.assertFalse(_compiler_is_retained(changed))

    def test_prepare_requires_its_own_successful_compiler_output(self):
        fn, definition, body = self._entry("antecedent::Study::compile_beta_power_prior_composition")
        verified = classify_kernel_preparation(ROOT, self.index, fn, definition, body)
        self.assertEqual(verified["disposition"], "prepared")
        for changed in (
            body.replace("let canonical", "let _ = input.evaluate(ctx)?; let canonical"),
            body.replace("let canonical", "if cached { return Ok(previous); } let canonical"),
            body.replace("&canonical, ctx", "&canonical, fallback"),
            body.replace("{ program }", "{ program: cached }"),
        ):
            with self.subTest(changed=changed):
                self.assertIsNone(classify_kernel_preparation(ROOT, self.index, fn, definition, changed))

    def test_local_encoding_checks_reachable_helpers_and_callbacks(self):
        methods = {
            "key": ["writer.bytes(&encode(&input)); writer.finish()"],
            "encode": ["input.to_vec()"],
        }
        self.assertTrue(_codec_call("key", methods, set()))
        for changed in (
            "input.estimate(ctx)?.to_vec()",
            "input.iter().map(estimate).collect()",
            "encode(input)",
        ):
            with self.subTest(changed=changed):
                self.assertFalse(_codec_call("key", methods | {"encode": [changed]}, set()))

    def test_refresh_seals_its_rebound_preparation(self):
        fn, definition, body = self._entry(
            "antecedent::analysis::kernel_programs::z_transport::CompiledZTransport::refresh",
        )
        verified = classify_kernel_preparation(ROOT, self.index, fn, definition, body)
        self.assertEqual(verified["disposition"], "prepared")
        self.assertIsNone(classify_kernel_preparation(
            ROOT, self.index, fn, definition, body.replace("compile(prepared, ctx)", "compile(old, ctx)"),
        ))
