#!/usr/bin/env python3
"""The native build identity: recipe, flavor, build environment and out-of-tree inputs."""

from __future__ import annotations

import importlib.machinery
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import native_build_identity as native


ROOT = Path(__file__).resolve().parents[1]


class FocusedFacadeSelectionTests(unittest.TestCase):
    """A focused facade selection resolves the units the full lane resolves."""

    def test_the_facade_selection_adds_the_binding_and_the_workspace_features(self):
        runner = (ROOT / "scripts/test.sh").read_text(encoding="utf-8")
        members = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
        self.assertIn('"python"', members)
        self.assertIn('focused_args=(-p antecedent-py --features "$workspace_features" "$@")', runner)


class NativeBuildIdentityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        package = self.root / "python/antecedent"
        package.mkdir(parents=True)
        suffix = importlib.machinery.EXTENSION_SUFFIXES[0]
        (package / f"_native{suffix}").write_bytes(b"extension")
        (self.root / "Cargo.toml").write_text("workspace", encoding="utf-8")
        self.source("crates/alpha/src/lib.rs", "pub fn alpha() {}\n")
        clean = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("CARGO_", "ANTECEDENT_NATIVE"))
        }
        env = patch.dict(os.environ, clean, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def source(self, relative: str, text: str) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def build(self, flavor="engineering", recipe="r1") -> None:
        with patch.dict(
            os.environ,
            {native.FLAVOR_ENV: flavor, native.RECIPE_ENV: recipe},
        ):
            native.begin_build(self.root)
            native.finish_build(self.root)

    def stamp(self) -> dict:
        return json.loads((self.root / native.STAMP).read_text(encoding="utf-8"))

    def test_flavor_recipe_and_cargo_environment_are_recorded(self):
        with patch.dict(
            os.environ,
            {
                "CARGO_INCREMENTAL": "0",
                "CARGO_PROFILE_TEST_OPT_LEVEL": "1",
                "CARGO_PROFILE_DEV_DEBUG": "0",
                "CARGO_PROFILE_RELEASE_LTO": "thin",
                "CARGO_HOME": "/not/recorded",
            },
        ):
            self.build()
        stamp = self.stamp()
        self.assertEqual(stamp["flavor"], "engineering")
        self.assertEqual(stamp["recipe"], "r1")
        self.assertEqual(
            stamp["build_environment"],
            {
                "CARGO_INCREMENTAL": "0",
                "CARGO_PROFILE_TEST_OPT_LEVEL": "1",
                "CARGO_PROFILE_DEV_DEBUG": "0",
                "CARGO_PROFILE_RELEASE_LTO": "thin",
            },
        )
        self.assertEqual(native.stamped_flavor(self.root), "engineering")

    def test_a_changed_recipe_or_flavor_fails_the_check(self):
        self.build()
        with patch.dict(os.environ, {native.RECIPE_ENV: "r1"}):
            native.check(self.root)
        with patch.dict(os.environ, {native.RECIPE_ENV: "r2"}):
            with self.assertRaisesRegex(ValueError, "different feature list"):
                native.check(self.root)
        with patch.dict(os.environ, {native.FLAVOR_ENV: "release"}):
            with self.assertRaisesRegex(ValueError, "engineering build, not release"):
                native.check(self.root)

    def test_a_check_without_a_recipe_still_detects_a_changed_environment(self):
        self.build()
        native.check(self.root)
        with patch.dict(os.environ, {"CARGO_PROFILE_TEST_OPT_LEVEL": "0"}):
            with self.assertRaisesRegex(ValueError, "stale"):
                native.check(self.root)

    def test_an_old_stamp_fails_closed(self):
        self.build()
        old = self.stamp() | {"schema": 1}
        (self.root / native.STAMP).write_text(json.dumps(old), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "older format"):
            native.check(self.root)
        with self.assertRaisesRegex(ValueError, "no recorded flavor"):
            native.stamped_flavor(self.root)

    def test_examples_are_inputs(self):
        self.source("crates/alpha/examples/demo.rs", "fn main() {}\n")
        self.build()
        self.source("crates/alpha/examples/demo.rs", "fn main() { loop {} }\n")
        with self.assertRaisesRegex(ValueError, "examples/demo.rs"):
            native.check(self.root)

    def test_an_out_of_tree_include_is_hashed_and_a_new_one_is_found(self):
        data = self.source("crates/alpha/schemas/contract.json", "{}")
        self.source(
            "crates/alpha/src/host.rs",
            'pub const C: &str = include_str!("../schemas/contract.json");\n',
        )
        self.assertIn("crates/alpha/schemas/contract.json", native.inputs(self.root))
        self.build()
        data.write_text('{"changed": true}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "contract.json"):
            native.check(self.root)
        # A new include of a file outside every hashed glob appears without editing the list.
        self.build()
        self.source("shared/table.toml", "a = 1")
        self.source(
            "crates/alpha/src/lib.rs",
            'pub const T: &[u8] = include_bytes!(\n    "../../../shared/table.toml"\n);\n',
        )
        self.assertIn("shared/table.toml", native.inputs(self.root))

    def test_test_only_modules_are_not_inputs(self):
        self.source("assurance/fixture.json", "{}")
        self.source("assurance/inline.json", "{}")
        self.source(
            "crates/alpha/src/lib.rs",
            'pub fn alpha() {}\n#[cfg(test)]\n#[path = "lib_tests.rs"]\nmod lib_tests;\n'
            '#[cfg(test)]\nmod inline { const X: &str = include_str!("../../../assurance/inline.json"); }\n',
        )
        self.source(
            "crates/alpha/src/lib_tests.rs",
            'const F: &str = include_str!("../../../assurance/fixture.json");\n',
        )
        inputs = native.inputs(self.root)
        self.assertNotIn("assurance/fixture.json", inputs)
        self.assertNotIn("assurance/inline.json", inputs)


if __name__ == "__main__":
    unittest.main()
