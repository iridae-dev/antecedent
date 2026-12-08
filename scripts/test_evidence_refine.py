"""Rebinding an earned record to the current binding rules, without running anything.

The records here are earned over a small git repository with the item inventory written by
hand, rewritten to the form an earlier policy stored, and rebound from the commit they were
built at. Every rule is also exercised against the edit it must still catch.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import evidence_items as ei
import evidence_manifests as em
import evidence_recipes as recipes
import evidence_refine as er
import rust_items as ri

LIB = "crates/c/src/lib.rs"
TEST = "crates/c/tests/t.rs"
OTHER = "crates/c/tests/other.rs"
CARGO_C = "crates/c/Cargo.toml"
CARGO_D = "crates/d/Cargo.toml"
CARGO_IO = "crates/io/Cargo.toml"
ROOT_CARGO = "Cargo.toml"

LIB_SOURCE = """pub fn f(x: u32) -> u32 { x + 1 }

pub fn version() -> &'static str { VERSION_READ }

macro_rules! statement {
    ($e:expr, $s:literal) => {
        const _: () = {
            let _ = $e;
            let _: &str = $s;
        };
    };
}
statement! { 1u8, "alpha" }
statement! { 2u8, "beta" }
"""
TEST_SOURCE = """#[test]
fn runs() {
    assert_eq!(c::f(1), 2);
}
"""
CARGO_C_TEXT = """# the package under test
[package]
name = "c"
version = "3.0.0"
edition = "2024"
description = "a crate"

[dependencies]
d = { path = "../d", version = "3.0.0" }
io = { workspace = true }

[dev-dependencies]
helper = "1"

[[test]]
name = "t"
required-features = ["slow"]

[[test]]
name = "other"

[features]
slow = []

[lints]
workspace = true
"""
CARGO_D_TEXT = """[package]
name = "d"
version = "3.0.0"

[dev-dependencies]
quiet = "1"
"""
CARGO_IO_TEXT = """[package]
name = "io"
version = "3.0.0"

[features]
test-util = []
"""
ROOT_TEXT = """[workspace]
members = ["crates/c", "crates/d", "crates/io"]

[workspace.package]
version = "3.0.0"
edition = "2024"

[workspace.dependencies]
io = { path = "crates/io", version = "3.0.0" }

[profile.test]
opt-level = 2
"""
IO_SOURCE = '#[cfg(feature = "test-util")]\npub fn seam() {}\n\npub fn base() {}\n'
ARTIFACT = {"crate": "c", "target_kind": "test", "target_name": "t",
            "build_targets": [{"crate": "c", "kind": "test", "name": "t"}]}


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args], cwd=root, check=True,
                          capture_output=True, text=True).stdout.strip()


class RebindCase(unittest.TestCase):
    """A repository earned at one commit, then edited."""

    version_read = False

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        for rel, text in ((LIB, LIB_SOURCE.replace("VERSION_READ", 'env!("CARGO_PKG_VERSION")' if self.version_read
                                                   else '"fixed"')),
                          (TEST, TEST_SOURCE), (OTHER, "struct Q;\n"), (CARGO_C, CARGO_C_TEXT), (CARGO_D, CARGO_D_TEXT),
                          (CARGO_IO, CARGO_IO_TEXT), ("crates/io/src/lib.rs", IO_SOURCE), (ROOT_CARGO, ROOT_TEXT),
                          ("crates/d/src/lib.rs", "pub fn d() {}\n")):
            self.write(rel, text)
        git(self.root, "init", "-q")
        git(self.root, "add", ".")
        git(self.root, "commit", "-qm", "earned")
        self.commit = git(self.root, "rev-parse", "HEAD")
        ei._PARSED.clear()
        em._FILE_DIGESTS.clear()
        self.manifest, self.tables = self.earn()

    def write(self, rel: str, text: str) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        em._FILE_DIGESTS.clear()

    def edit(self, rel: str, old: str, new: str) -> None:
        text = (self.root / rel).read_text(encoding="utf-8")
        self.assertIn(old, text)
        self.write(rel, text.replace(old, new, 1))

    def inventory(self):
        lib, test = "crates/c/src/lib.rs#", "crates/c/tests/t.rs#"
        f, version = (f"{LIB}:{(self.root / LIB).read_text().index(name)}" for name in ("f(x", "version()"))
        runs = f"{TEST}:{TEST_SOURCE.index('runs')}"

        def item(key, mod, deps=(), bdeps=(), lookups=()):
            return {"t": "item", "key": key, "kind": "Fn", "mod": mod, "deps": list(deps), "bdeps": list(bdeps),
                    "lookups": list(lookups), "probes": [], "observes": False, "includes": False}
        records = [{"t": "mod", "key": lib, "file": LIB, "chain": [], "parent": None, "name": ""},
                   {"t": "mod", "key": test, "file": TEST, "chain": [], "parent": None, "name": ""},
                   item(runs, test, bdeps=[["fn", f]], lookups=[[lib, "f"]]), item(f, lib)]
        if self.version_read:
            records.append(item(runs, test, bdeps=[["fn", version]], lookups=[[lib, "version"]]))
        return ei.Inventory.read(json.dumps(r) for r in records)

    def earn(self, own_target="t"):
        """The manifest the earning path writes now, and its item tables."""
        selection = ei.Selection(self.root, self.inventory())
        selection.execute(TEST, TEST_SOURCE.index("assert_eq"))
        selection.execute(LIB, (self.root / LIB).read_text().index("x + 1"))
        if self.version_read:
            selection.execute(LIB, (self.root / LIB).read_text().index("env!"))
        checker = em.Checker(self.root, {})
        entries, tables = selection.entries(checker, ["crates/c", "crates/d", "crates/io"], "crates/c", own_target)
        for rel in (ROOT_CARGO, CARGO_C, CARGO_D, CARGO_IO):
            entries.append({"kind": "evidence_file", "path": rel, "role": "external",
                            "digest": checker.input_digest("evidence_file", rel)})
        manifest = {"schema": 1, "normalization": em.NORMALIZATION, "analyzer": em.ANALYZER, "inputs": entries,
                    "nix_build": {"source": {"commit": self.commit}, "artifact": ARTIFACT}, "fallbacks": []}
        manifest["inputs"] = er.bind_cargo(
            self.root, entries, ARTIFACT, lambda a: json.loads(tables[a]), lambda rel: ei.parse(self.root / rel),
            er.scope_rows(lambda rel: ei.parse(self.root / rel),
                          ei.Names.load(next(e for e in entries if e["kind"] == "rust_names"))))
        return manifest, tables

    def legacy(self, manifest: dict) -> dict:
        """`manifest` as the previous policy stored it: no inert macros, a guard that reads every
        file and keeps every row, whole `Cargo.toml` bytes."""
        checker = em.Checker(self.root, {})
        names = ei.Names.load(next(e for e in manifest["inputs"] if e["kind"] == "rust_names"))
        out = []
        for entry in manifest["inputs"]:
            if entry["kind"] == "rust_items":
                old = {k: v for k, v in entry.items() if k != "inert"}
                old["digest"] = ei.items_digest(ei.parse(self.root / entry["path"]), self.table(entry["table"]), old, names)
                entry = old
            elif entry["kind"] == "rust_guards":
                inert = {n for e in manifest["inputs"] if e["kind"] == "rust_items" for n in e.get("inert", ())}
                spec = {**entry["spec"], "macros": sorted(set(entry["spec"]["macros"]) - inert)}
                entry = {k: v for k, v in entry.items() if k != "own_target"}
                entry["spec"] = spec
                entry["digest"] = ei.sha(ei.canonical(ei.guard_results(self.root, checker, spec, entry["dirs"])))
            elif entry["kind"] == "build_recipe" and entry["form"] == "cargo-manifest":
                entry = {"kind": "evidence_file", "path": entry["path"], "role": "external", "digest": entry["raw"]}
            out.append(entry)
        return {**manifest, "analyzer": "compiler-items-v2", "inputs": out}

    def table(self, address):
        return json.loads(self.tables[address])

    def rebind(self, manifest, root=None):
        checker = em.Checker(self.root, {})
        return er.rebind(root or self.root, self.root, manifest, checker=checker, table=self.table, files={})

    def flagged(self, manifest: dict) -> list[str]:
        """The inputs of `manifest` that are no longer current: `Checker.check`'s per-input rules."""
        checker = em.Checker(self.root, {})
        checker.items.pending = self.tables
        names = next((e for e in manifest["inputs"] if e["kind"] == "rust_names"), None)
        out = []
        for entry in manifest["inputs"]:
            kind, path = entry["kind"], entry.get("path")
            if kind == "rust_items":
                current = checker.items.items_current(entry, names)
            elif kind == "rust_guards":
                current = checker.items.guards_current(entry, lambda: checker.items.selected_full(manifest))
            elif kind == "build_recipe":
                current = checker.recipe_current(entry)
            elif kind == "evidence_file" and path.endswith("Cargo.toml"):
                current = checker.input_digest("evidence_file", path) == entry["digest"] or \
                    checker.same_build_manifest_as_bound(path, entry["digest"], manifest)
            else:
                continue
            if not current:
                out.append(f"{kind}:{path}")
        return out


class RebindTests(RebindCase):
    def test_a_rebound_record_is_what_the_earning_path_writes(self):
        rebound = self.rebind(self.legacy(self.manifest))
        self.assertEqual(rebound, self.manifest["inputs"])

    def test_inert_macros_and_the_guard_target_are_what_the_rebinding_adds(self):
        by_kind = {(e["kind"], e["path"]): e for e in self.rebind(self.legacy(self.manifest))}
        lib = by_kind["rust_items", LIB]
        self.assertEqual(lib["inert"], ["statement"])
        guard = by_kind["rust_guards", "crates/c"]
        self.assertEqual((guard["own_target"], "statement" in guard["spec"]["macros"]), ("t", True))
        cargo = by_kind["build_recipe", CARGO_C]
        self.assertEqual((cargo["form"], cargo["raw"]), ("cargo-manifest", em.digest(CARGO_C_TEXT.encode())))
        self.assertEqual(cargo["options"], {"selected": True, "target": "t", "version": False, "target_file": True,
                                            "inert_features": {"io": ["test-util"]}})
        self.assertEqual(by_kind["build_recipe", CARGO_D]["options"]["selected"], False)

    def test_a_rebound_record_is_current_at_its_build_commit_and_flags_what_it_used_to(self):
        legacy = self.legacy(self.manifest)
        rebound = {**legacy, "analyzer": em.ANALYZER, "inputs": self.rebind(legacy)}
        self.assertEqual(self.flagged(legacy), [])
        self.assertEqual(self.flagged(rebound), [])
        self.assertEqual(er.self_check(self.root, em.Checker(self.root, {}), rebound, self.table), [])

    def test_a_record_already_rebound_is_left_alone(self):
        self.assertIsNone(self.rebind(self.manifest))

    def test_a_digest_the_build_commit_does_not_reproduce_refuses_the_rebinding(self):
        legacy = self.legacy(self.manifest)
        for kind, key, value in (("rust_items", "digest", "0" * 64), ("rust_items", "file", "1" * 64),
                                 ("rust_guards", "digest", "2" * 64), ("evidence_file", "digest", "3" * 64)):
            with self.subTest(kind=kind, key=key):
                broken = {**legacy, "inputs": [{**e, key: value} if e["kind"] == kind and e["path"] != ROOT_CARGO
                                               else e for e in legacy["inputs"]]}
                with self.assertRaises(er.Mismatch):
                    self.rebind(broken)

    def test_a_guard_tree_the_commit_does_not_reproduce_is_bound_to_the_commits(self):
        legacy = self.legacy(self.manifest)
        stale = {**legacy, "inputs": [{**e, "tree": "4" * 64} if e["kind"] == "rust_guards" else e
                                      for e in legacy["inputs"]]}
        notes: list[str] = []
        rebound = er.rebind(self.root, self.root, stale, checker=em.Checker(self.root, {}), table=self.table,
                            files={}, notes=notes)
        guard = next(e for e in rebound if e["kind"] == "rust_guards")
        self.assertEqual(guard["tree"], next(e for e in self.manifest["inputs"] if e["kind"] == "rust_guards")["tree"])
        self.assertEqual(len(notes), 1)

    def test_what_a_record_flags_now_is_inside_what_it_flagged_before(self):
        legacy = self.legacy(self.manifest)
        rebound = {**legacy, "analyzer": em.ANALYZER, "inputs": self.rebind(legacy)}
        mutations = (
            (LIB, '"alpha"', '"gamma"'),                                                # an inert row
            (LIB, 'statement! { 2u8, "beta" }', 'statement! { 2u8, "beta" }\nstatement! { 9u8, "new" }'),
            (LIB, "x + 1", "x + 2"),                                                    # a selected item
            (OTHER, "struct Q;", "struct Q;\nimpl Q { fn f(&self) {} }"),               # another target's root
            (TEST, "assert_eq!(c::f(1), 2);", "assert_eq!(c::f(1), 3);"),
            (CARGO_C, "# the package under test", "# reworded"),
            (CARGO_C, 'description = "a crate"', 'description = "b"'),
            (CARGO_C, 'version = "3.0.0"\nedition', 'version = "3.1.0"\nedition'),
            (CARGO_C, 'workspace = true', 'workspace = false'),
            (CARGO_C, 'helper = "1"', 'helper = "2"'),
            (CARGO_C, 'name = "other"', 'name = "other"\nharness = false'),
            (CARGO_C, 'path = "../d", version = "3.0.0"', 'path = "../d", version = "3.1.0"'),
            (CARGO_D, 'quiet = "1"', 'quiet = "2"'),
            (CARGO_D, 'version = "3.0.0"', 'version = "3.1.0"'),
            (ROOT_CARGO, 'members = ["crates/c", "crates/d", "crates/io"]', 'members = ["crates/c", "crates/d"]'),
            (ROOT_CARGO, "opt-level = 2", "opt-level = 0"),
        )
        for rel, old, new in mutations:
            with self.subTest(rel=rel, new=new):
                git(self.root, "checkout", "-q", "--", ".")
                em._FILE_DIGESTS.clear()
                ei._PARSED.clear()
                self.edit(rel, old, new)
                before, after = set(self.flagged(legacy)), set(self.flagged(rebound))
                self.assertLessEqual({x.split(":", 1)[1] for x in after}, {x.split(":", 1)[1] for x in before})

    def test_the_binding_loses_nothing_it_was_for(self):
        legacy = self.legacy(self.manifest)
        rebound = {**legacy, "analyzer": em.ANALYZER, "inputs": self.rebind(legacy)}
        for rel, old, new, expected in (
            (LIB, '"alpha"', '"gamma"', []),
            (LIB, "x + 1", "x + 2", [LIB]),
            # The definition of an inert macro was never bound before; now its guard binds it.
            (LIB, "const _: () = {", "fn made() {}\n        const _: () = {", ["crates/c"]),
            (OTHER, "struct Q;", "struct Q;\nimpl Q { fn f(&self) {} }", []),
            (CARGO_C, "# the package under test", "# reworded", []),
            (CARGO_D, 'quiet = "1"', 'quiet = "2"', []),
            (CARGO_C, 'helper = "1"', 'helper = "2"', [CARGO_C]),
            (ROOT_CARGO, "opt-level = 2", "opt-level = 0", [ROOT_CARGO]),
        ):
            with self.subTest(rel=rel, new=new):
                git(self.root, "checkout", "-q", "--", ".")
                em._FILE_DIGESTS.clear()
                ei._PARSED.clear()
                self.edit(rel, old, new)
                self.assertEqual(sorted(x.split(":", 1)[1] for x in self.flagged(rebound)), sorted(expected))

    def test_a_corrupted_rebinding_fails_the_self_check(self):
        rebound = {**self.manifest, "inputs": [{**e, "digest": "5" * 64} if e["kind"] in ("rust_items", "rust_guards")
                                               else e for e in self.manifest["inputs"]]}
        failed = er.self_check(self.root, em.Checker(self.root, {}), rebound, self.table)
        self.assertEqual(sorted(failed), sorted(f"{e['kind']}:{e['path']}" for e in rebound["inputs"]
                                                if e["kind"] in ("rust_items", "rust_guards")))


class VersionReadTests(RebindCase):
    version_read = True

    def test_the_package_version_is_bound_only_when_a_bound_text_reads_it(self):
        reads = {e["path"]: e["options"]["version"] for e in self.manifest["inputs"] if e["kind"] == "build_recipe"}
        self.assertTrue(reads[CARGO_C])
        for old, new in (('version = "3.0.0"\nedition', 'version = "3.1.0"\nedition'),):
            self.edit(CARGO_C, old, new)
        self.assertEqual(self.flagged(self.manifest), [CARGO_C and f"build_recipe:{CARGO_C}"])

    def test_a_manifest_read_as_data_keeps_its_bytes(self):
        self.edit(LIB, '"alpha"', '"alpha"')  # unchanged bytes: the earned text now reads the manifest as data
        self.write(LIB, (self.root / LIB).read_text().replace("pub fn f(x: u32) -> u32 { x + 1 }",
                                                              'pub fn f(x: u32) -> u32 { let _ = include_str!("../Cargo.toml"); x + 1 }'))
        git(self.root, "commit", "-qam", "reads the manifest")
        self.commit = git(self.root, "rev-parse", "HEAD")
        manifest, self.tables = self.earn()
        self.assertTrue(any(e["kind"] == "evidence_file" and e["path"] == CARGO_C for e in manifest["inputs"]))


class NoVersionReadTests(RebindCase):
    def test_a_version_bump_owes_nothing_when_no_bound_text_reads_it(self):
        self.edit(CARGO_C, 'version = "3.0.0"\nedition', 'version = "3.1.0"\nedition')
        self.edit(ROOT_CARGO, 'version = "3.0.0"\nedition', 'version = "3.1.0"\nedition')
        self.assertEqual(self.flagged(self.manifest), [])


class FeatureTests(RebindCase):
    def with_dev_dependency(self):
        self.edit(CARGO_C, 'helper = "1"', 'helper = "1"\nio = { workspace = true, features = ["test-util"] }')

    def test_a_feature_nothing_switches_off_is_not_an_input(self):
        self.with_dev_dependency()
        self.assertEqual(self.flagged(self.manifest), [])
        options = next(e for e in self.manifest["inputs"] if e["path"] == CARGO_C)["options"]
        self.assertEqual(options.get("inert_features"), {"io": ["test-util"]})

    def test_a_negated_feature_is_one(self):
        for source in ('#[cfg(not(feature = "test-util"))]\npub fn seam() {}\n',
                       '#[cfg(all(unix, not(feature = "test-util")))]\npub fn seam() {}\n',
                       'pub fn seam() -> bool { cfg!(feature = "test-util") }\n',
                       '#[cfg_attr(feature = "test-util", derive(Debug))]\npub struct S;\n',
                       'pub fn seam() { let _ = option_env!("CARGO_FEATURE_TEST_UTIL"); }\n'):
            with self.subTest(source=source):
                self.tearDown()
                self.setUp()
                self.write("crates/io/src/lib.rs", IO_SOURCE + source)
                manifest, self.tables = self.earn()
                self.with_dev_dependency()
                self.assertEqual(self.flagged(manifest), [f"build_recipe:{CARGO_C}"])
                self.assertNotIn("inert_features", next(e for e in manifest["inputs"] if e["path"] == CARGO_C)["options"])

    def test_a_feature_a_bound_text_names_is_an_input(self):
        # An item the record selects is gated on it: enabling the feature changes that item.
        self.write(LIB, LIB_SOURCE.replace("VERSION_READ", '"fixed"').replace(
            "{ x + 1 }", '{ #[cfg(feature = "test-util")] let _seam = 0; x + 1 }'))
        manifest, self.tables = self.earn()
        self.assertNotIn("inert_features", next(e for e in manifest["inputs"] if e["path"] == CARGO_C)["options"])
        self.with_dev_dependency()
        self.assertEqual(self.flagged(manifest), [f"build_recipe:{CARGO_C}"])

    def test_a_gated_item_nothing_selects_is_not_an_input(self):
        self.write(LIB, LIB_SOURCE.replace("VERSION_READ", '"fixed"') + '#[cfg(feature = "test-util")]\npub fn g() {}\n')
        manifest, self.tables = self.earn()
        self.with_dev_dependency()
        self.assertEqual(self.flagged(manifest), [])

    def test_a_feature_that_enables_other_features_is_inert_only_if_they_are(self):
        self.write(CARGO_IO, CARGO_IO_TEXT.replace("test-util = []", 'test-util = ["more", "d/extra"]\nmore = []'))
        self.write(CARGO_D, CARGO_D_TEXT + '\n[features]\nextra = []\n')
        self.assertTrue(er.inert_feature(self.root, "io", "test-util", []))
        self.write("crates/d/src/lib.rs", 'pub fn d() {}\n#[cfg(not(feature = "extra"))]\npub fn e() {}\n')
        self.assertFalse(er.inert_feature(self.root, "io", "test-util", []))
        self.write(CARGO_IO, CARGO_IO_TEXT.replace("test-util = []", 'test-util = ["dep:serde"]'))
        self.assertFalse(er.inert_feature(self.root, "io", "test-util", []))
        self.assertFalse(er.inert_feature(self.root, "missing", "test-util", []))
        self.assertFalse(er.inert_feature(self.root, "io", "absent", []))

    def test_none_of_the_workspace_switches_test_util_off(self):
        # The rule rests on this: no crate whose `test-util` is enabled through a development
        # dependency negates it. A negation anywhere would make `inert_feature` false (above).
        repo = Path(__file__).resolve().parents[1]
        for crate in ("antecedent-io-core", "antecedent-io", "antecedent-identify"):
            directory = repo / "crates" / crate
            if not directory.is_dir():
                self.skipTest("the workspace crates are not part of this checkout")
            sources = [p.read_text(encoding="utf-8", errors="replace") for p in directory.rglob("*.rs")]
            self.assertTrue(all(er.feature_only_enables(text, "test-util") for text in sources), crate)
            self.assertTrue(er.inert_feature(repo, crate, "test-util", []), crate)


class HistoryTests(RebindCase):
    def test_a_history_in_which_the_binding_only_ever_forgets_inert_rows_is_clean(self):
        for text in ('statement! { 3u8, "gamma" }\n', "pub fn g() {}\n", "statement! { 4u8, \"delta\" }\n"):
            self.write(LIB, (self.root / LIB).read_text() + text)
            git(self.root, "commit", "-qam", "edit")
        report = er.history_check(self.root, LIB)
        self.assertEqual((report["versions"], report["violations"]), (4, []))
        self.assertGreater(report["pairs"], 0)

    def test_a_binding_that_forgets_what_it_should_not_is_reported(self):
        self.write(LIB, (self.root / LIB).read_text() + "// a comment\n")
        git(self.root, "commit", "-qam", "adds a comment")
        real, calls = ri.scope_entries, []

        def unstable(file, module, names, traits, inert=()):
            calls.append(1)
            return [*real(file, module, names, traits, inert), *([["noise", len(calls)]] if inert else [])]
        with patch.object(ri, "scope_entries", unstable):
            report = er.history_check(self.root, LIB)
        self.assertTrue(report["violations"])

    def test_manifest_history_matches_the_independent_reading(self):
        for old, new in (("# the package under test", "# reworded"), ('helper = "1"', 'helper = "2"'),
                         ('description = "a crate"', 'description = "b"')):
            self.edit(CARGO_C, old, new)
            git(self.root, "commit", "-qam", "edit")
        report = er.history_check(self.root, CARGO_C)
        self.assertEqual((report["versions"], report["violations"]), (4, []))
        with patch.object(recipes, "cargo_projection", lambda data, options: {}):
            self.assertTrue(er.history_check(self.root, CARGO_C)["violations"])


class DryRunTests(RebindCase):
    def test_extracting_a_commit_gives_the_sources_and_manifests_only(self):
        with tempfile.TemporaryDirectory() as scratch:
            tree = er.extract_sources(self.root, self.commit, Path(scratch))
            self.assertTrue((tree / LIB).is_file() and (tree / CARGO_C).is_file())
            self.assertEqual(em.digest((tree / CARGO_C).read_bytes()), em.digest(CARGO_C_TEXT.encode()))


class ManifestRuleTests(unittest.TestCase):
    """What a stored manifest may say."""

    def entry(self, **given):
        base = {"kind": "build_recipe", "path": "crates/c/Cargo.toml", "role": "external", "form": "cargo-manifest",
                "raw": "a" * 64, "digest": "b" * 64, "options": {"selected": True, "target": None, "version": False}}
        return {**base, **given}

    def valid(self, entry):
        manifest = {"schema": 1, "normalization": em.NORMALIZATION, "record": {"kind": "verification"},
                    "compiler": {"release": "1", "commit": "c"}, "analyzer": em.ANALYZER, "inputs": [entry],
                    "fallbacks": []}
        em.validate(manifest, {"kind": "verification"})

    def test_a_manifest_binding_names_its_options(self):
        self.valid(self.entry())
        self.valid(self.entry(options={"selected": False, "target": "t", "version": True, "target_file": True,
                                       "inert_features": {"io": ["test-util"]}}))
        for given in ({"options": None}, {"options": {"selected": True}},
                      {"options": {"selected": 1, "target": None, "version": False}},
                      {"options": {"selected": True, "target": 3, "version": False}},
                      {"options": {"selected": True, "target": None, "version": False, "extra": 1}},
                      {"form": "nix"}):
            with self.subTest(given=given), self.assertRaises(em.InvalidManifest):
                self.valid(self.entry(**given))

    def test_every_policy_the_checker_reads_is_listed(self):
        self.assertEqual(em.ANALYZERS, ("compiler-items-v1", "compiler-items-v2", "compiler-items-v3"))
        self.assertEqual(em.ANALYZER, "compiler-items-v3")


if __name__ == "__main__":
    unittest.main()
