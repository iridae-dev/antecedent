"""Build recipes are bound by what they say: a comment or layout edit owes nothing."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import evidence_manifests as em
import evidence_recipes as recipes

NIX = """# The evidence build.
{ pkgs, src }:
let
  lock = builtins.fromJSON (builtins.readFile ../flake.lock);  /* pinned */
  tools = import (builtins.fetchTree lock.nodes.nixpkgs.locked) { system = "aarch64-darwin"; };
in pkgs.runCommand "evidence" { } ''
  # a builder comment is part of the builder
  cargo test --no-run ${if src == null then "" else "--locked"}
''
"""
LOCK = {"nodes": {"nixpkgs": {"locked": {"narHash": "sha256-aaa", "rev": "1"}, "original": {"ref": "x"}},
                  "unused": {"locked": {"narHash": "sha256-bbb"}}, "root": {"inputs": {"nixpkgs": "nixpkgs"}}},
        "root": "root", "version": 7}
POLICY = '''"""Policy."""
# reviewed
POLICY = "audit-v1"


def allowed(path):
    """Whether a path is reviewed."""
    return path in ("/bin/sh",)
'''


class FormTests(unittest.TestCase):
    def test_a_python_recipe_digest_does_not_depend_on_the_interpreter(self):
        # The 3.11 form of the tree, which every recorded digest was computed from: no
        # `type_params` (3.12) and every empty field printed (3.13 omits them).
        source = '"""Doc."""\ndef f(a: int, *, b=None) -> int:\n    """Doc."""\n    return a\n'
        self.assertEqual(
            recipes.python_tree(source),
            "Module(body=[FunctionDef(name='f', args=arguments(posonlyargs=[], "
            "args=[arg(arg='a', annotation=Name(id='int', ctx=Load()))], kwonlyargs=[arg(arg='b')], "
            "kw_defaults=[Constant(value=None)], defaults=[]), body=[Return(value=Name(id='a', "
            "ctx=Load()))], decorator_list=[], returns=Name(id='int', ctx=Load()))], type_ignores=[])",
        )

    def test_nix_digest_ignores_comments_and_layout_but_binds_code_and_string_contents(self):
        base = recipes.digest("nix", NIX.encode())
        edited = NIX.replace("# The evidence build.", "# Builds the evidence targets.\n#\n").replace(
            "/* pinned */", "").replace("{ pkgs, src }:", "{ pkgs\n, src\n}:")
        self.assertEqual(recipes.digest("nix", edited.encode()), base)
        for old, new in (('"aarch64-darwin"', '"x86_64-linux"'), ("--no-run", "--no-run --release"),
                         ("# a builder comment", "# another builder comment"), ("src == null", "src != null"),
                         ("pkgs.runCommand", "pkgs.runCommandLocal")):
            with self.subTest(old=old):
                self.assertNotEqual(recipes.digest("nix", NIX.replace(old, new).encode()), base)

    def test_a_string_is_never_taken_for_a_comment(self):
        tokens = recipes.nix_tokens('x = "a # b /* c"; y = \'\'\n  # kept ${"}"}\n\'\'; # dropped\n')
        self.assertIn('"a # b /* c"', tokens)
        self.assertTrue(any("# kept" in token for token in tokens))
        self.assertFalse(any("dropped" in token for token in tokens))
        with self.assertRaises(ValueError):
            recipes.nix_tokens('x = "unterminated')

    def test_a_lock_is_the_entries_the_recipes_read(self):
        self.assertEqual(recipes.lock_nodes([NIX]), ["nixpkgs"])
        base = recipes.digest("flake-lock", json.dumps(LOCK).encode(), nodes=["nixpkgs"])
        other = json.loads(json.dumps(LOCK))
        other["nodes"]["unused"]["locked"]["narHash"] = "sha256-ccc"
        other["nodes"]["nixpkgs"]["original"]["ref"] = "y"
        self.assertEqual(recipes.digest("flake-lock", json.dumps(other, indent=4).encode(), nodes=["nixpkgs"]), base)
        other["nodes"]["nixpkgs"]["locked"]["narHash"] = "sha256-ddd"
        self.assertNotEqual(recipes.digest("flake-lock", json.dumps(other).encode(), nodes=["nixpkgs"]), base)
        with self.assertRaises(ValueError):
            recipes.digest("flake-lock", json.dumps(LOCK).encode(), nodes=["missing"])

    def test_python_is_its_syntax_tree_without_documentation(self):
        base = recipes.digest("python", POLICY.encode())
        edited = POLICY.replace('"""Policy."""', '"""The reviewed policy.\n\nLonger."""').replace(
            "# reviewed", "# reviewed twice").replace('"""Whether a path is reviewed."""', '"""Reviewed?"""')
        self.assertEqual(recipes.digest("python", edited.encode()), base)
        self.assertNotEqual(recipes.digest("python", POLICY.replace('"audit-v1"', '"audit-v2"').encode()), base)
        self.assertNotEqual(recipes.digest("python", POLICY.replace('("/bin/sh",)', '("/bin/sh", "/tmp")').encode()), base)


class CurrencyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        for rel, text in (("assurance/nix/evidence-target.nix", NIX), ("flake.lock", json.dumps(LOCK, indent=2)),
                          ("scripts/policy.py", POLICY)):
            (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.root / rel).write_text(text, encoding="utf-8")
        em._FILE_DIGESTS.clear()
        self.entries = [recipes.entry(rel, (self.root / rel).read_bytes(), "external", recipes=[NIX])
                        for rel in ("assurance/nix/evidence-target.nix", "flake.lock", "scripts/policy.py")]

    def tearDown(self):
        self.tmp.cleanup()

    def current(self):
        em._FILE_DIGESTS.clear()
        checker = em.Checker(self.root, {})
        return [checker.recipe_current(entry) for entry in self.entries]

    def edit(self, rel, old, new):
        path = self.root / rel
        text = path.read_text(encoding="utf-8")
        self.assertIn(old, text)
        path.write_text(text.replace(old, new, 1), encoding="utf-8")

    def test_an_entry_binds_the_bytes_it_was_read_from_and_refuses_an_external_form(self):
        nix, lock, policy = self.entries
        self.assertEqual(nix["raw"], em.digest(NIX.encode()))
        self.assertEqual(nix["digest"], recipes.digest("nix", NIX.encode()))
        self.assertEqual(lock["digest"], recipes.digest("flake-lock", json.dumps(LOCK, indent=2).encode(), nodes=lock["nodes"]))
        self.assertEqual(policy["digest"], recipes.digest("python", POLICY.encode()))
        self.assertIsNone(recipes.entry("rust-toolchain.toml", b"[toolchain]\n", "external"))

    def test_comment_and_layout_edits_leave_a_record_current(self):
        self.edit("assurance/nix/evidence-target.nix", "# The evidence build.", "# Reworded.")
        self.edit("flake.lock", '"version": 7', '"version":   7')
        self.edit("scripts/policy.py", "# reviewed", "# reviewed again")
        self.assertEqual(self.current(), [True, True, True])

    def test_a_change_to_what_is_built_owes_the_record(self):
        self.edit("assurance/nix/evidence-target.nix", "--no-run", "--no-run --release")
        self.edit("flake.lock", "sha256-aaa", "sha256-zzz")
        self.edit("scripts/policy.py", "audit-v1", "audit-v2")
        self.assertEqual(self.current(), [False, False, False])
        (self.root / "flake.lock").unlink()
        self.assertEqual(self.current()[1], False)


MANIFEST = """# the package
[package]
name = "app"
version = "3.0.0"
edition = "2024"
description = "an application"
license = "MIT"

[features]
default = []
extra = []

[dependencies]
core = { path = "../core", version = "3.0.0" }
serde = "1"

[dev-dependencies]
helper = { workspace = true, features = ["test-util"] }

[[test]]
name = "mine"
required-features = ["extra"]

[[test]]
name = "theirs"

[[bench]]
name = "speed"
harness = false

[lints]
workspace = true

[profile.test]
opt-level = 2
"""


class ManifestFormTests(unittest.TestCase):
    """A `Cargo.toml` is bound as the build of one executable reads it."""

    def project(self, text=MANIFEST, **given):
        options = recipes.cargo_options(**{"selected": True, "target": "mine", "version": False, **given})
        return recipes.digest("cargo-manifest", text.encode(), options=options)

    def test_what_no_build_reads_leaves_the_binding_unchanged(self):
        base = self.project()
        for old, new in (("# the package", "# reworded\n\n"),                   # comments and layout
                         ('description = "an application"', 'description = "another"'),
                         ('license = "MIT"', 'license = "Apache-2.0"\nkeywords = ["a"]'),
                         ("[lints]\nworkspace = true", '[lints.rust]\nunsafe_code = "forbid"'),
                         ('path = "../core", version = "3.0.0"', 'path = "../core", version = "3.1.0"'),
                         ('version = "3.0.0"\nedition', 'version = "3.1.0"\nedition'),   # the package version
                         ('name = "theirs"', 'name = "theirs"\nharness = false'),         # another test target
                         ('name = "speed"\nharness = false', 'name = "speed"\nharness = true'),
                         ("[package]", '[package.metadata.docs]\nall-features = true\n\n[package]')):
            with self.subTest(new=new):
                self.assertEqual(self.project(MANIFEST.replace(old, new, 1)), base)

    def test_what_a_build_reads_owes_the_record(self):
        base = self.project()
        for old, new in (('serde = "1"', 'serde = "2"'),
                         ('edition = "2024"', 'edition = "2021"'),
                         ("extra = []", "extra = []\nmore = []"),
                         ("opt-level = 2", "opt-level = 0"),
                         ('path = "../core"', 'path = "../other"'),
                         ('required-features = ["extra"]', 'required-features = []'),   # the record's own target
                         ('features = ["test-util"]', 'features = ["test-util", "x"]'),   # a built dev-dependency
                         ("[[bench]]", "[dependencies.new]\nversion = \"1\"\n\n[[bench]]")):
            with self.subTest(new=new):
                self.assertNotEqual(self.project(MANIFEST.replace(old, new, 1)), base)

    def test_the_package_version_is_bound_only_when_a_bound_text_reads_it(self):
        bumped = MANIFEST.replace('version = "3.0.0"\nedition', 'version = "3.1.0"\nedition')
        self.assertEqual(self.project(), self.project(bumped))
        self.assertNotEqual(self.project(version=True), self.project(bumped, version=True))

    def test_development_dependencies_are_bound_only_for_a_package_whose_tests_are_built(self):
        other = MANIFEST.replace('helper = { workspace = true, features = ["test-util"] }', "helper = { workspace = true }")
        self.assertEqual(self.project(selected=False), self.project(other, selected=False))
        self.assertNotEqual(self.project(selected=True), self.project(other, selected=True))

    def test_only_the_records_own_test_target_is_bound(self):
        self.assertNotEqual(self.project(target="mine"), self.project(target="theirs"))
        self.assertEqual(self.project(MANIFEST.replace("[[bench]]", "[[test]]\nname = \"third\"\n\n[[bench]]"),
                                      target=None),
                         self.project(target=None))

    def test_a_target_discovered_without_a_declaration_is_the_one_declared_with_its_defaults(self):
        explicit = MANIFEST.replace('[[test]]\nname = "mine"\nrequired-features = ["extra"]',
                                    '[[test]]\nname = "mine"\npath = "tests/mine.rs"')
        implicit = explicit.replace('[[test]]\nname = "mine"\npath = "tests/mine.rs"\n\n', "")
        self.assertEqual(self.project(explicit, target_file=True), self.project(implicit, target_file=True))
        # Without the source file at that path nothing is discovered, so the two differ.
        self.assertNotEqual(self.project(explicit), self.project(implicit))
        # Switching discovery off leaves only the declaration, which is the same target.
        self.assertEqual(self.project(explicit, target_file=True),
                         self.project(explicit.replace("[package]", "[package]\nautotests = false"), target_file=True))
        self.assertNotEqual(self.project(explicit, target_file=True),
                            self.project(implicit.replace("[package]", "[package]\nautotests = false"), target_file=True))

    def test_discovery_is_not_an_input_of_a_binary_without_a_test_target(self):
        self.assertEqual(self.project(target=None),
                         self.project(MANIFEST.replace("[package]", "[package]\nautotests = false"), target=None))

    def test_a_workspace_manifest_drops_membership_and_metadata(self):
        root = """[workspace]
members = ["a"]
default-members = ["a"]
[workspace.package]
version = "3.0.0"
edition = "2024"
license = "MIT"
[workspace.dependencies]
a = { path = "crates/a", version = "3.0.0" }
serde = "1"
[workspace.lints.rust]
unsafe_code = "forbid"
"""
        base = self.project(root, target=None)
        for old, new in (('members = ["a"]', 'members = ["a", "b"]'), ('version = "3.0.0"\nedition', 'version = "3.1.0"\nedition'),
                         ('path = "crates/a", version = "3.0.0"', 'path = "crates/a", version = "3.1.0"'),
                         ('unsafe_code = "forbid"', 'unsafe_code = "deny"'), ('license = "MIT"', 'license = "x"')):
            with self.subTest(new=new):
                self.assertEqual(self.project(root.replace(old, new, 1), target=None), base)
        self.assertNotEqual(self.project(root.replace('"1"', '"2"'), target=None), base)
        self.assertNotEqual(self.project(root.replace('edition = "2024"', 'edition = "2021"'), target=None), base)

    def test_a_feature_that_changes_nothing_is_dropped_from_a_development_dependency(self):
        options = {"selected": True, "target": "mine", "version": False, "inert_features": {"helper": ["test-util"]}}
        dropped = recipes.digest("cargo-manifest", MANIFEST.encode(), options=options)
        plain = MANIFEST.replace('{ workspace = true, features = ["test-util"] }', "{ workspace = true }")
        self.assertEqual(dropped, recipes.digest("cargo-manifest", plain.encode(), options={**options, "inert_features": {}}))
        # Another feature of the same dependency is still read.
        other = MANIFEST.replace('["test-util"]', '["test-util", "x"]')
        self.assertNotEqual(dropped, recipes.digest("cargo-manifest", other.encode(), options=options))

    def test_a_development_dependency_that_only_repeats_a_normal_one_is_dropped(self):
        text = """[package]
name = "app"
[dependencies]
helper = { workspace = true }
[dev-dependencies]
helper = { workspace = true, features = ["test-util"] }
"""
        options = {"selected": True, "target": None, "version": False, "inert_features": {"helper": ["test-util"]}}
        without = text.replace('[dev-dependencies]\nhelper = { workspace = true, features = ["test-util"] }\n', "")
        self.assertEqual(recipes.digest("cargo-manifest", text.encode(), options=options),
                         recipes.digest("cargo-manifest", without.encode(), options=options))
        # A normal dependency that is optional, or turns defaults off, is not the same.
        for variant in ("helper = { workspace = true, optional = true }", "helper = { workspace = true, default-features = false }"):
            with self.subTest(variant=variant):
                changed = text.replace("helper = { workspace = true }", variant)
                self.assertNotEqual(recipes.digest("cargo-manifest", changed.encode(), options=options),
                                    recipes.digest("cargo-manifest", changed.replace(
                                        '[dev-dependencies]\nhelper = { workspace = true, features = ["test-util"] }\n', "").encode(),
                                        options=options))

    def test_a_malformed_manifest_or_missing_options_is_not_of_the_form(self):
        with self.assertRaises(ValueError):
            recipes.digest("cargo-manifest", b"[package\n", options=recipes.cargo_options(selected=True, target=None, version=False))
        with self.assertRaises(ValueError):
            recipes.digest("cargo-manifest", MANIFEST.encode())

    def test_an_entry_names_the_bytes_and_the_options(self):
        options = recipes.cargo_options(selected=False, target=None, version=True)
        entry = recipes.cargo_entry("crates/a/Cargo.toml", MANIFEST.encode(), options)
        self.assertEqual((entry["kind"], entry["form"], entry["raw"]), ("build_recipe", "cargo-manifest", em.digest(MANIFEST.encode())))
        self.assertEqual(entry["digest"], recipes.digest("cargo-manifest", MANIFEST.encode(), options=options))


if __name__ == "__main__":
    unittest.main()
