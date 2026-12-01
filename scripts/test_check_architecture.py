"""Ownership gate must reject direct, transitive, aliased and platform edges."""
# SPDX-License-Identifier: MIT OR Apache-2.0

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import check_architecture as architecture
from check_architecture import (
    binding_problems,
    dependency_graph,
    problems,
    unsafe_policy_problems,
)


class ArchitectureTests(unittest.TestCase):
    def test_ownership_graph_edges_are_permitted_or_refused(self):
        cases = [
            (
                "transitive estimator dependency reports its path",
                {"antecedent-design": {"helper"}, "helper": {"antecedent-estimate"}},
                ["ownership violation: antecedent-design -> helper -> antecedent-estimate"],
            ),
            (
                "io core and prediction dependencies are permitted",
                {
                    "antecedent-design": {"antecedent-io-core"},
                    "antecedent-io-core": {"antecedent-learn"},
                    "antecedent-learn": {"antecedent-stats"},
                },
                [],
            ),
            (
                "core cannot depend on another workspace crate",
                {"antecedent-core": {"antecedent-kernels"}, "antecedent-kernels": set()},
                None,
            ),
            (
                "cycles do not hide forbidden paths or loop",
                {"antecedent-expr": {"helper"}, "helper": {"antecedent-expr", "antecedent-model"}},
                None,
            ),
        ]
        for name, graph, expected in cases:
            with self.subTest(name):
                failures = problems(graph)
                if expected is None:
                    self.assertTrue(failures, name)
                else:
                    self.assertEqual(failures, expected, name)

    def test_optional_target_build_alias_is_checked_but_dev_consumers_are_allowed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "Cargo.toml").write_text(
                """[workspace]
members = ["design"]
[workspace.dependencies]
engine = { package = "antecedent-estimate", version = "1" }
""",
                encoding="utf-8",
            )
            (root / "design").mkdir()
            manifest = root / "design/Cargo.toml"
            manifest.write_text(
                """[package]
name = "antecedent-design"
[dev-dependencies]
antecedent = "1"
[target.'cfg(windows)'.build-dependencies]
engine = { workspace = true, optional = true }
""",
                encoding="utf-8",
            )
            self.assertEqual(dependency_graph(root), {"antecedent-design": {"antecedent-estimate"}})
            self.assertTrue(problems(dependency_graph(root)))


CLEAN_MANIFEST = (
    '[package]\nname = "antecedent-py"\n\n[features]\nml-neural = ["antecedent/ml-neural"]\n\n'
    "[dependencies]\nantecedent = { workspace = true }\nserde.workspace = true\n"
)
CLEAN_SRC = (
    "use antecedent::prelude::Value;\n"
    "// antecedent_core::Value is only named in this comment\n"
    'const S: &str = "antecedent_core::Value";\n'
    'const A: &str = "_antecedent_callback_failure";\n'
)


def bindings(manifest: str, src: str) -> list[str]:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "python" / "src").mkdir(parents=True)
        (root / "python" / "Cargo.toml").write_text(manifest, encoding="utf-8")
        (root / "python" / "src" / "lib.rs").write_text(src, encoding="utf-8")
        return binding_problems(root)


class PythonBindingsUseFacade(unittest.TestCase):
    def test_the_facade_passes_and_each_internal_use_fails(self):
        # (name, manifest, source, text the failure must name or None for a clean tree)
        cases = [
            ("facade only passes", CLEAN_MANIFEST, CLEAN_SRC, None),
            (
                "internal source path fails",
                CLEAN_MANIFEST,
                CLEAN_SRC + "fn f() { let _ = antecedent_core::VERSION; }\n",
                "antecedent_core",
            ),
            (
                "internal dependency fails",
                CLEAN_MANIFEST + "antecedent-core = { workspace = true }\n",
                CLEAN_SRC,
                "antecedent-core",
            ),
            (
                "internal feature forward fails",
                CLEAN_MANIFEST.replace(
                    '["antecedent/ml-neural"]', '["antecedent-estimate/ml-neural"]'
                ),
                CLEAN_SRC,
                "antecedent-estimate",
            ),
        ]
        for name, manifest, src, named in cases:
            with self.subTest(name):
                found = bindings(manifest, src)
                if named is None:
                    self.assertEqual(found, [])
                else:
                    self.assertTrue(any(named in line for line in found), found)

    def test_a_missing_binding_manifest_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(binding_problems(Path(tmp)))


class UnsafePolicy(unittest.TestCase):
    def test_all_three_added_crates_are_enforced_and_comments_do_not_count(self):
        crates = (
            "crates/antecedent-learn",
            "crates/antecedent-learn-burn",
            "crates/antecedent-test-support",
        )
        self.assertTrue(set(crates).issubset(architecture.FORBID_CRATES))
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(architecture, "FORBID_CRATES", crates),
            patch.object(architecture, "DENY_ESCAPE_CRATES", {}),
        ):
            root = Path(tmp)
            for crate in crates:
                lib = root / crate / "src/lib.rs"
                lib.parent.mkdir(parents=True)
                lib.write_text("#![forbid(unsafe_code)]\n", encoding="utf-8")
            self.assertEqual(unsafe_policy_problems(root), [])
            for crate in crates:
                lib = root / crate / "src/lib.rs"
                lib.write_text("// #![forbid(unsafe_code)]\n", encoding="utf-8")
                found = unsafe_policy_problems(root)
                self.assertEqual(len(found), 1)
                self.assertIn(crate, found[0])
                lib.write_text("#![forbid(unsafe_code)]\n", encoding="utf-8")

    def test_a_scoped_escape_needs_deny_allow_and_its_module(self):
        crate = "crates/antecedent-data"
        escape = {crate: ("buffer.rs",)}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(architecture, "FORBID_CRATES", ()),
            patch.object(architecture, "DENY_ESCAPE_CRATES", escape),
        ):
            src = Path(tmp) / crate / "src"
            src.mkdir(parents=True)
            (src / "lib.rs").write_text("#![deny(unsafe_code)]\nmod buffer;\n", encoding="utf-8")
            (src / "buffer.rs").write_text("#![allow(unsafe_code)]\n", encoding="utf-8")
            self.assertEqual(unsafe_policy_problems(Path(tmp)), [])
            (src / "lib.rs").write_text("mod buffer;\n", encoding="utf-8")
            self.assertTrue(unsafe_policy_problems(Path(tmp)))
            (src / "lib.rs").write_text("#![deny(unsafe_code)]\n", encoding="utf-8")
            (src / "buffer.rs").write_text("fn plain() {}\n", encoding="utf-8")
            self.assertTrue(unsafe_policy_problems(Path(tmp)))
            (src / "buffer.rs").unlink()
            self.assertTrue(unsafe_policy_problems(Path(tmp)))


if __name__ == "__main__":
    unittest.main()
