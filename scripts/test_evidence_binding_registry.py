"""A narrowed binding owes only the edits its route reaches, checked on a synthetic tree.

The tree is a small crate with two routes, `alpha` and `beta`, and two records earned from it:
one executes `alpha`, the other executes `beta` and its helper `invert`. Nothing reads the
committed registries. Each edit is laid over the tree for one currency check:

* An edit to the body of `invert` owes the record that executes it and no other.
* A comment in a source file, in a Nix evidence recipe, or in the policy code owes nothing,
  and no record binds a recipe or policy file by its bytes.
"""
from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)

import unittest
from pathlib import Path

import evidence_manifests as manifests
from test_evidence_reach import LIB, ROUTES, TEST, Workspace

RECIPES = ("assurance/nix/evidence-target.nix", "assurance/nix/evidence-common.nix",
           "assurance/measurement/measurement-release.nix")
POLICY = ("scripts/nix_evidence_policy.py", "scripts/compile_time_environment.py")
PIN = {"release": "1.0.0", "commit": "0" * 40}
ALPHA = (("measures_alpha", TEST, "assert!"), ("run", LIB, "match classify"),
         ("classify", LIB, "match query"), ("alpha", ROUTES, "q.x +"), ("shared", ROUTES, "{ v }"))
BETA = (("measures_alpha", TEST, "assert!"), ("run", LIB, "match classify"),
        ("classify", LIB, "match query"), ("beta", ROUTES, "invert(q.y)"), ("invert", ROUTES, "{ 1.0"))


class Overlaid(manifests.Checker):
    """A checker that reads some files from elsewhere: the checkout as it would be after an edit."""

    def __init__(self, root: Path, files: dict[str, Path]):
        super().__init__(root, {})
        self.files = files

    def path(self, rel: str) -> Path:
        return self.files.get(rel) or super().path(rel)


class RegistryTests(Workspace):
    def setUp(self):
        super().setUp()
        self.write("tools/evidence-analyzer/pin.toml", 'release = "1.0.0"\ncommit = "%s"\n' % PIN["commit"])
        for rel in (*RECIPES, *POLICY, "flake.lock"):
            self.write(rel, "# a recipe\n")
        self.alpha = self.record("alpha", ALPHA)
        self.beta = self.record("beta", BETA)

    def record(self, key: str, executed) -> tuple[dict, str]:
        _, entries = self.earn(narrow=True, executed=executed)
        binding = dict(kind="verification", key=key, fingerprint="f" * 64, measurement=None)
        manifest = dict(schema=manifests.SCHEMA, normalization=manifests.NORMALIZATION, record=binding,
                        compiler=PIN, analyzer="compiler-items-v1", inputs=entries, fallbacks=[],
                        whole_sources=[], declarations={})
        ref, _, _ = manifests.store_manifest(self.root, manifest)
        return binding, ref

    def owed_by(self, edits: dict[str, str]) -> set[str]:
        """The records whose currency check fails with `edits` laid over the tree."""
        directory = Path(self.tmp.name) / "overlay"
        directory.mkdir(exist_ok=True)
        files = {}
        for rel, text in edits.items():
            files[rel] = directory / rel.replace("/", "__")
            files[rel].write_text(text, encoding="utf-8")
        manifests._FILE_DIGESTS.clear()
        checker = Overlaid(self.root, files)
        return {binding["key"] for binding, ref in (self.alpha, self.beta)
                if not checker.check(binding, ref)["current"]}

    def test_the_records_are_current_before_any_edit(self):
        self.assertEqual(self.owed_by({}), set())

    def test_the_edit_reaches_the_record_of_the_routine_it_serves(self):
        source = (self.root / ROUTES).read_text(encoding="utf-8")
        edited = source.replace("{ 1.0 / y }", "{ let _edited = 0; 1.0 / y }")
        self.assertNotEqual(edited, source)
        self.assertIn("beta", self.owed_by({ROUTES: edited}))

    def test_the_edit_owes_no_record_of_another_route(self):
        source = (self.root / ROUTES).read_text(encoding="utf-8")
        edited = source.replace("{ 1.0 / y }", "{ let _edited = 0; 1.0 / y }")
        self.assertEqual(self.owed_by({ROUTES: edited}), {"beta"})

    def test_a_comment_in_a_source_file_owes_nothing(self):
        source = (self.root / ROUTES).read_text(encoding="utf-8")
        self.assertEqual(self.owed_by({ROUTES: "// An edit to a comment.\n" + source}), set())

    def test_a_comment_in_a_recipe_or_in_policy_code_owes_nothing(self):
        for rel in (*RECIPES, *POLICY):
            with self.subTest(rel=rel):
                text = (self.root / rel).read_text(encoding="utf-8")
                self.assertEqual(self.owed_by({rel: text + "# An edit to a comment.\n"}), set())

    def test_no_record_binds_a_recipe_by_its_bytes(self):
        checker = manifests.Checker(self.root, {})
        bound = set()
        for _, ref in (self.alpha, self.beta):
            for entry in checker.load(ref)["inputs"]:
                if entry["kind"] == "evidence_file":
                    bound.add(entry["path"])
        self.assertTrue(bound.isdisjoint({*RECIPES, *POLICY, "flake.lock"}))


if __name__ == "__main__":
    unittest.main()
