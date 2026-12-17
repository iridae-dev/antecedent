"""Controls for per-selector reuse of execution observations (no cargo)."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import _paths  # noqa: F401
import site_execution as execution
import site_links

LIB = """\
const LIMIT: u32 = 3;
include!("extra.rs");
fn hit() -> u32 { LIMIT }
fn other() -> u32 { 7 }
#[test] fn checks() { assert_eq!(hit(), 3); }
#[test] fn second() { assert_eq!(hit(), 3); }
"""
FILE = "crates/example/src/lib.rs"
REF = f"unit:{FILE}::checks"


class ReuseTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.lib = self.root / FILE
        self.lib.parent.mkdir(parents=True)
        self.lib.write_text(LIB, encoding="utf-8")
        (self.lib.parent / "extra.rs").write_text("// generated\n", encoding="utf-8")
        (self.root / "Cargo.lock").write_text("lock 1", encoding="utf-8")
        (self.root / "Cargo.toml").write_text("[workspace]", encoding="utf-8")
        (self.root / "crates/example/Cargo.toml").write_text("[package]", encoding="utf-8")
        (self.root / "assurance/identity").mkdir(parents=True)
        patcher = patch.object(site_links, "attribution_key", return_value="tools-1")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.closure = self.capture()

    def index(self):
        return execution.Index(self.root)

    def capture(self):
        index = self.index()
        src, fn = execution.site_coverage.unit_items(index, REF)[0]
        entered = {(FILE, "fn:hit#0"): src.digest("fn:hit#0", "full")}
        return site_links.closure_rows(
            {REF: dict(test_source=src.digest(fn.locator, "full"), items=entered)}, index, self.root)

    def plan(self, closure="current", changed=()):
        closure = self.closure if closure == "current" else closure
        return site_links.reuse_plan(self.root, self.index(), [REF], closure, set(changed))[REF]

    def edit(self, old, new):
        self.lib.write_text(self.lib.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")

    def test_nothing_changed_is_reused(self):
        self.assertEqual(self.plan(), [])

    def test_unentered_function_change_does_not_rerun(self):
        self.edit("fn other() -> u32 { 7 }", "fn other() -> u32 { 8 }")
        self.edit("#[test] fn second() { assert_eq!(hit(), 3); }", "#[test] fn second() { assert!(true); }")
        self.assertEqual(self.plan(), [])

    def test_test_source_change_reruns(self):
        self.edit("assert_eq!(hit(), 3); }\n#[test] fn second", "assert_eq!(hit(), 4); }\n#[test] fn second")
        self.assertEqual(self.plan(), ["test changed"])

    def test_entered_item_change_reruns(self):
        self.edit("{ LIMIT }", "{ LIMIT + 1 }")
        self.assertEqual(self.plan(), [f"item changed: {FILE} fn:hit#0"])

    def test_removed_entered_item_reruns(self):
        self.edit("fn hit() -> u32 { LIMIT }\n", "")
        self.assertIn(f"item changed: {FILE} fn:hit#0", self.plan())

    def test_skeleton_change_in_an_entered_file_reruns(self):
        self.edit("LIMIT: u32 = 3", "LIMIT: u32 = 4")
        self.assertEqual(self.plan(), [f"context changed: {FILE}"])

    def test_included_file_change_reruns(self):
        (self.lib.parent / "extra.rs").write_text("const EXTRA: u32 = 1;\n", encoding="utf-8")
        self.assertEqual(self.plan(), [f"context changed: {FILE}"])

    def test_unresolvable_include_folds_the_whole_file(self):
        self.edit('include!("extra.rs");', 'include!(concat!(env!("OUT_DIR"), "/x.rs"));')
        self.closure = self.capture()
        self.assertEqual(self.plan(), [])
        self.edit("fn other() -> u32 { 7 }", "fn other() -> u32 { 9 }")
        self.assertEqual(self.plan(), [f"context changed: {FILE}"])

    def test_global_changes_rerun(self):
        for name, path, text in (("lockfile", "Cargo.lock", "lock 2"),
                                 ("manifests", "crates/example/Cargo.toml", "[package]\nname='x'"),
                                 ("build_scripts", "crates/example/build.rs", "fn main() {}")):
            with self.subTest(name=name):
                target = self.root / path
                before = target.read_text(encoding="utf-8") if target.exists() else None
                target.write_text(text, encoding="utf-8")
                self.assertEqual(self.plan(), [f"global changed: {name}"])
                if before is None:
                    target.unlink()
                else:
                    target.write_text(before, encoding="utf-8")
        with patch.object(site_links, "attribution_key", return_value="tools-2"):
            self.assertEqual(self.plan(), ["global changed: attribution"])

    def test_missing_or_foreign_closure_reruns(self):
        self.assertEqual(self.plan(closure=None), ["no closure"])
        self.assertEqual(self.plan(closure=dict(self.closure, selectors={})), ["no closure"])
        (self.root / site_links.CLOSURE).write_text("{not json", encoding="utf-8")
        self.assertIsNone(site_links.load_closure(self.root))
        (self.root / site_links.CLOSURE).write_text('{"version": 99}', encoding="utf-8")
        self.assertIsNone(site_links.load_closure(self.root))

    def test_selectors_changed_since_a_revision_rerun(self):
        self.assertEqual(self.plan(changed={REF}), ["changed since revision"])

    def test_closure_output_is_deterministic_and_round_trips(self):
        text = site_links.dump_closure(self.closure)
        self.assertEqual(text, site_links.dump_closure(self.capture()))
        (self.root / site_links.CLOSURE).write_text(text, encoding="utf-8")
        loaded = site_links.load_closure(self.root)
        self.assertEqual(loaded, self.closure | {"items": [list(r) for r in self.closure["items"]]})
        self.assertEqual(site_links.dump_closure(loaded), text)
        self.assertEqual(self.plan(closure=loaded), [])


if __name__ == "__main__":
    unittest.main()
