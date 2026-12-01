"""Ownership gate must reject direct, transitive, aliased and platform edges."""
# SPDX-License-Identifier: MIT OR Apache-2.0

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from check_architecture import dependency_graph, problems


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


if __name__ == "__main__":
    unittest.main()
