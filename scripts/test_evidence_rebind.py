"""Porting stored manifests to the narrower bindings: only the entries the bindings change are
rewritten, and what is rewritten is what the earning path writes now."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import evidence_binding as eb
import evidence_items as ei
import evidence_manifests as em
import evidence_rebind as rb
from test_evidence_binding import CARGO_C, LIB, OTHER, ROOT_CARGO, RebindCase, git


class PortCase(RebindCase):
    def tree(self, root: Path | None = None) -> rb.Tree:
        facts = tempfile.TemporaryDirectory()
        self.addCleanup(facts.cleanup)
        return rb.Tree(self.root, root or self.root, Path(facts.name), self.table)

    def port(self, manifest: dict, notes: list[str] | None = None):
        return rb.rebind(self.tree(), manifest, notes)

    def current(self, manifest: dict) -> dict:
        """The entries a manifest holds, an empty `inert` and an absent one being the same."""
        return {(e["kind"], e["path"]): {k: v for k, v in e.items() if not (k == "inert" and not v)}
                for e in manifest["inputs"]}


class PortTests(PortCase):
    def test_a_ported_manifest_is_what_the_earning_path_writes(self):
        ported = self.port(self.legacy(self.manifest))
        self.assertEqual(ported["analyzer"], em.ANALYZER)
        self.assertEqual(self.current(ported), self.current(self.manifest))

    def test_an_entry_the_bindings_do_not_change_is_copied_as_it_is(self):
        legacy = self.legacy(self.manifest)
        ported = self.port(legacy)
        old = {(e["kind"], e["path"]): e for e in legacy["inputs"]}
        for entry in ported["inputs"]:
            if entry["kind"] in ("rust_names", "evidence_file") or (
                    entry["kind"] == "rust_items" and not entry.get("inert")):
                self.assertIs(entry, old[entry["kind"], entry["path"]])

    def test_a_ported_manifest_is_current_where_it_was_built_and_flags_what_it_used_to(self):
        legacy = self.legacy(self.manifest)
        ported = self.port(legacy)
        self.assertEqual(self.flagged(ported), [])
        for rel, old, new, expected in (
            (LIB, '"alpha"', '"gamma"', []),
            (LIB, "x + 1", "x + 2", [LIB]),
            (LIB, "const _: () = {", "fn made() {}\n        const _: () = {", ["crates/c"]),
            (OTHER, "struct Q;", "struct Q;\nimpl Q { fn f(&self) {} }", []),
            (CARGO_C, "# the package under test", "# reworded", []),
            (CARGO_C, 'helper = "1"', 'helper = "2"', [CARGO_C]),
            (ROOT_CARGO, "opt-level = 2", "opt-level = 0", [ROOT_CARGO]),
        ):
            with self.subTest(rel=rel, new=new):
                git(self.root, "checkout", "-q", "--", ".")
                em._FILE_DIGESTS.clear()
                ei._PARSED.clear()
                self.edit(rel, old, new)
                self.assertEqual(sorted(x.split(":", 1)[1] for x in self.flagged(ported)), sorted(expected))
                self.assertLessEqual({x.split(":", 1)[1] for x in self.flagged(ported)},
                                     {x.split(":", 1)[1] for x in self.flagged(legacy)} | {"crates/c"})

    def test_a_manifest_already_ported_is_left_alone(self):
        self.assertIsNone(self.port(self.manifest))

    def test_a_manifest_the_bindings_change_nothing_in_is_left_alone(self):
        bare = {**self.legacy(self.manifest)}
        bare["inputs"] = [e for e in bare["inputs"] if e["kind"] in ("rust_names", "evidence_file")
                          and not e["path"].endswith("Cargo.toml")]
        self.assertIsNone(self.port(bare))

    def test_a_digest_the_build_commit_does_not_reproduce_stops_the_port(self):
        legacy = self.legacy(self.manifest)
        for kind, key, value in (("rust_items", "digest", "0" * 64), ("rust_items", "file", "1" * 64),
                                 ("rust_guards", "digest", "2" * 64), ("evidence_file", "digest", "3" * 64)):
            with self.subTest(kind=kind, key=key):
                broken = {**legacy, "inputs": [{**e, key: value} if e["kind"] == kind and e["path"] != ROOT_CARGO
                                               else e for e in legacy["inputs"]]}
                with self.assertRaises(eb.Mismatch):
                    self.port(broken)

    def test_a_guard_tree_the_commit_does_not_reproduce_is_bound_to_the_commits(self):
        legacy = self.legacy(self.manifest)
        stale = {**legacy, "inputs": [{**e, "tree": "4" * 64} if e["kind"] == "rust_guards" else e
                                      for e in legacy["inputs"]]}
        notes: list[str] = []
        ported = self.port(stale, notes)
        self.assertEqual(next(e for e in ported["inputs"] if e["kind"] == "rust_guards")["tree"],
                         next(e for e in self.manifest["inputs"] if e["kind"] == "rust_guards")["tree"])
        self.assertEqual(len(notes), 1)

    def test_what_a_commit_shares_is_read_once(self):
        tree = self.tree()
        legacy = self.legacy(self.manifest)
        first = rb.rebind(tree, legacy)
        held = len(tree.guards), len(tree.projections), len(tree.files)
        second = rb.rebind(tree, legacy)
        self.assertEqual(first, second)
        self.assertEqual((len(tree.guards), len(tree.projections), len(tree.files)), held)

    def test_the_sources_of_a_commit_are_extracted_from_git(self):
        with tempfile.TemporaryDirectory() as scratch:
            into = rb.extract_sources(self.root, self.commit, Path(scratch))
            tree = self.tree(into)
            self.assertEqual(self.current(rb.rebind(tree, self.legacy(self.manifest))), self.current(self.manifest))
            self.assertFalse(any(p.suffix not in (".rs", ".toml") for p in into.rglob("*") if p.is_file()))


class PortVersionTests(PortCase):
    version_read = True

    def test_a_manifest_keeps_the_version_when_a_bound_text_reads_it(self):
        ported = self.port(self.legacy(self.manifest))
        cargo = next(e for e in ported["inputs"] if e["kind"] == "build_recipe" and e["path"] == CARGO_C)
        self.assertTrue(cargo["options"]["version"])
        self.assertEqual(self.current(ported), self.current(self.manifest))


class WriteTests(PortCase):
    def test_a_ported_manifest_is_stored_under_its_pass(self):
        from claim_passes import read_index, write_pass
        ref = "pass:verification:t"
        write_pass(self.root, ref, rb.rebind(self.tree(), self.legacy(self.manifest)))
        self.assertIn(ref, read_index(self.root))


if __name__ == "__main__":
    unittest.main()
