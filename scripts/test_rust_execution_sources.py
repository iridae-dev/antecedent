"""Rustdoc source lookup checks exact specialized owners and refuses stale spans."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gate_public_api import FORMAT_VERSION
from rust_execution_sources import INDEX, RustExecutionSources


def item(number, name, inner, line=None):
    return {"id": number, "name": name, "inner": inner, "visibility": "public", "crate_id": 0,
            "span": None if line is None else {"filename": "src/lib.rs", "begin": [line, 1],
                                              "end": [line, 16]}}


def impl(number, for_type, method):
    args = {"angle_bracketed": {"args": [{"type": {"primitive": for_type}}], "constraints": []}}
    return item(number, None, {"impl": {"for": {"resolved_path": {"id": 3, "args": args}},
                                       "items": [method]}})


class SourceIndexTest(unittest.TestCase):
    def test_scoped_methods_use_compiler_impl_and_reexport_identity(self):
        declared = {"function": {"has_body": True}}
        docs = {"root": 0, "format_version": FORMAT_VERSION, "paths": {
            "3": {"path": ["test_crate", "nested", "Plan"]},
        }, "index": {str(row["id"]): row for row in (
            item(0, "test_crate", {"module": {"items": [1, 2]}}),
            item(1, "nested", {"module": {"items": [3]}}),
            item(2, None, {"use": {"id": 3, "is_glob": False, "name": "Plan"}}),
            item(3, "Plan", {"struct": {}}),
            impl(4, "f64", 6), impl(5, "u64", 7),
            item(6, "run", declared, 1), item(7, "run", declared, 2),
        )}}
        index = RustExecutionSources.from_rustdoc("test-crate", docs)
        [float_run] = index.resolve("test_crate::Plan<f64>::run")
        [int_run] = index.resolve("test_crate::nested::Plan<u64>::run")
        self.assertEqual((float_run.start_line, int_run.start_line), (1, 2))
        self.assertEqual(float_run.impl_owner, "test_crate::Plan<f64>")
        self.assertEqual(index.resolve("run"), ())
        self.assertEqual(index.resolve("test_crate::Plan::run"), ())
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(RustExecutionSources.from_checkout(root).resolve(float_run.canonical_path), ())
            data = root / "src/lib.rs"
            data.parent.mkdir()
            data.write_text("pub fn run() {}\npub fn run() {}\n", encoding="utf-8")
            path = root / INDEX
            path.parent.mkdir()
            path.write_text(index.render(root), encoding="utf-8")
            [verified] = RustExecutionSources.from_checkout(root).resolve(float_run.canonical_path)
            self.assertEqual(verified.text(root), "pub fn run() {}")
            data.write_text("\npub fn run() {}\npub fn run() {}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "stale Rust source"):
                verified.text(root)


if __name__ == "__main__":
    unittest.main()
