"""Item-level evidence: the Rust item parser, selection from an inventory, and currency.

The inventories here are written by hand in the compiler driver's format, so these
checks need no compiler.
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import evidence_items as ei
import evidence_manifests as em
import evidence_objects
import rust_items as ri

LIB = "crates/c/src/lib.rs"
EST = "crates/c/src/est.rs"
TEST = "crates/c/tests/t.rs"

LIB_SOURCE = """#![allow(dead_code)]
pub mod est;
pub use est::*;

pub const SCALE: f64 = 2.0;

pub fn helper(x: f64) -> f64 { x + 1.0 }

pub fn unused() -> u32 { line!() }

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
EST_SOURCE = """pub struct Mean { pub bias: f64 }

impl Mean {
    pub fn fit(&self) -> f64 { self.bias + crate::helper(crate::SCALE) }
    fn idle(&self) -> f64 { 0.0 }
}
"""
TEST_SOURCE = """use c::Mean;

#[test]
fn runs() {
    assert!(Mean { bias: 1.0 }.fit() > 0.0);
}
"""


def key(rel: str, source: str, needle: str) -> str:
    """A driver key: the byte offset of an item's name."""
    return f"{rel}:{len(source[:source.index(needle)].encode())}"


class ParserTests(unittest.TestCase):
    def test_locators_name_items_by_kind_name_and_container(self):
        file = ri.File(EST_SOURCE)
        self.assertEqual(list(file.by_locator),
                         ["struct:Mean#0", "impl:Mean#0", "impl:Mean#0/fn:fit#0", "impl:Mean#0/fn:idle#0"])

    def test_hashes_ignore_layout_and_comments_but_not_literals(self):
        base = ri.File('fn f() -> &str { "a b" }\n').digest("fn:f#0", "full")
        self.assertEqual(base, ri.File('// note\nfn  f()->&str{\n  "a b" }\n').digest("fn:f#0", "full"))
        self.assertNotEqual(base, ri.File('fn f() -> &str { "a  b" }\n').digest("fn:f#0", "full"))

    def test_a_signature_excludes_the_body(self):
        before = ri.File("fn f(x: u8) -> u8 { x }\n")
        self.assertEqual(before.digest("fn:f#0", "sig"), ri.File("fn f(x: u8) -> u8 { x + 1 }\n").digest("fn:f#0", "sig"))
        self.assertNotEqual(before.digest("fn:f#0", "sig"), ri.File("fn f(x: u16) -> u16 { x }\n").digest("fn:f#0", "sig"))

    def test_docs_count_only_under_a_macro_that_may_read_them(self):
        plain = "/// one\n#[derive(Debug)]\npub struct S;\n"
        self.assertEqual(ri.File(plain).digest("struct:S#0", "full"),
                         ri.File(plain.replace("one", "two")).digest("struct:S#0", "full"))
        custom = "/// one\n#[derive(Parser)]\npub struct S;\n"
        self.assertNotEqual(ri.File(custom).digest("struct:S#0", "full"),
                            ri.File(custom.replace("one", "two")).digest("struct:S#0", "full"))

    def test_use_bindings_and_impl_heads(self):
        self.assertEqual(ri.use_bindings("use a::{b as c, d::{self, e}, f::*};"), ({"c", "d", "e"}, True))
        self.assertEqual(ri.impl_parts("<T: X> Tr<T> for Vec<T> where T: Y"), ("Tr", "Vec", {"T"}))
        self.assertEqual(ri.impl_parts("<T> Tr for T")[1], "*")
        self.assertEqual(ri.impl_parts("Mean")[:2], (None, "Mean"))

    def test_generic_braces_and_where_clauses_do_not_end_a_header(self):
        file = ri.File("impl<F> T for W<F>\nwhere\n    F: Fn() -> u8,\n{\n    fn g(&self) {}\n}\n"
                       "struct S<T = ()> { t: T }\n")
        self.assertIn("impl:<F>T for W<F>where F:Fn()->u8,#0/fn:g#0", file.by_locator)
        self.assertIn("struct:S#0", file.by_locator)

    def test_an_unreadable_file_raises(self):
        with self.assertRaises(ri.ParseError):
            ri.File("fn f() {\n")

    def macro(self, source: str) -> tuple[ri.File, ri.Node]:
        file = ri.File(source)
        return file, next(n for n in file.by_locator.values() if n.kind == "macro_rules")

    def test_a_macro_of_anonymous_constants_is_const_only(self):
        const_only = ["macro_rules! m { ($e:expr) => { const _: () = { let _ = $e; }; }; }\n",
                      "macro_rules! m { ($e:expr) => { const _: () = { let _ = $e; }; };\n"
                      "  ($e:expr, $f:expr) => { const _: () = { let _: u8 = $e; let _: u8 = $f; }; } }\n",
                      'macro_rules! m { () => { const _: &str = "fn impl"; }; }\n']
        for source in const_only:
            with self.subTest(source=source):
                self.assertTrue(ri.const_only_macro(*self.macro(source)))

    def test_a_macro_that_may_define_a_name_or_an_impl_is_not_const_only(self):
        others = ["macro_rules! m { ($n:ident) => { pub fn $n() {} }; }\n",
                  "macro_rules! m { () => { const _: () = { impl X for Y {} }; }; }\n",
                  "macro_rules! m { () => { const _: () = { fn f() {} }; }; }\n",
                  "macro_rules! m { () => { const _: () = { other!(); }; }; }\n",
                  "macro_rules! m { () => { const N: u8 = 1; }; }\n",
                  "macro_rules! m { () => { const _: () = {}; }; ($n:ident) => { struct $n; }; }\n",
                  "macro_rules! m { () => { }; }\n",
                  "macro_rules! m { ($(,)?) => { $( const _: () = {}; )* }; }\n"]
        for source in others:
            with self.subTest(source=source):
                self.assertFalse(ri.const_only_macro(*self.macro(source)))

    def test_only_workspace_paths_name_an_inert_macro(self):
        for path, inert in (("statement", True), ("crate::support::statement", True), ("self::statement", True),
                            ("super::statement", True), ("other::statement", False), ("statements", False)):
            with self.subTest(path=path):
                self.assertEqual(ri.inert_invocation(path, ("statement",)), inert)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        for rel, text in ((LIB, LIB_SOURCE), (EST, EST_SOURCE), (TEST, TEST_SOURCE),
                          ("crates/c/Cargo.toml", '[package]\nname = "c"\n')):
            self.write(rel, text)
        ei._PARSED.clear()

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rel, text):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def edit(self, rel, old, new):
        path = self.root / rel
        text = path.read_text(encoding="utf-8")
        self.assertIn(old, text)
        path.write_text(text.replace(old, new, 1), encoding="utf-8")
        em._FILE_DIGESTS.clear()

    def inventory(self, observes=False):
        lib, est, test = "crates/c/src/lib.rs#", "crates/c/src/lib.rs#::est", "crates/c/tests/t.rs#"
        mean, fit, helper = key(EST, EST_SOURCE, "Mean {"), key(EST, EST_SOURCE, "fit"), key(LIB, LIB_SOURCE, "helper")
        scale, impl = key(LIB, LIB_SOURCE, "SCALE"), key(EST, EST_SOURCE, "impl Mean")

        def item(k, mod, deps=(), bdeps=(), lookups=(), probes=()):
            return {"t": "item", "key": k, "kind": "Fn", "mod": mod, "deps": list(deps), "bdeps": list(bdeps),
                    "lookups": list(lookups), "probes": list(probes), "observes": observes, "includes": False}
        records = [
            {"t": "mod", "key": lib, "file": LIB, "chain": [], "parent": None, "name": ""},
            {"t": "mod", "key": est, "file": EST, "chain": [], "parent": lib, "name": "est"},
            {"t": "mod", "key": test, "file": TEST, "chain": [], "parent": None, "name": ""},
            {"t": "glob", "mod": lib, "src": est},
            item(key(TEST, TEST_SOURCE, "runs"), test, bdeps=[["full", mean], ["fn", fit]],
                 lookups=[[test, "Mean"]],
                 probes=[{"name": "fit", "early": True, "heads": [[mean, "Mean"]], "resolved": [], "traits": []}]),
            item(key(TEST, TEST_SOURCE, "c::Mean"), test, lookups=[[lib, "Mean"]]),
            item(fit, est, deps=[["head", impl]], bdeps=[["fn", helper], ["full", scale], ["full", mean]],
                 lookups=[[lib, "helper"], [lib, "SCALE"]]),
            item(impl, est, deps=[["full", mean]], lookups=[[est, "Mean"]]),
            item(helper, lib, lookups=[[lib, "f64"]]),
            item(scale, lib, lookups=[[lib, "f64"]]),
            item(mean, est, lookups=[[est, "f64"]]),
        ]
        return ei.Inventory.read(json.dumps(r) for r in records)

    def earn(self, observes=False, callee_bodies=False, own_target=ei.LEGACY):
        selection = ei.Selection(self.root, self.inventory(observes), callee_bodies=callee_bodies)
        for rel, source, needle in ((TEST, TEST_SOURCE, "assert!"), (EST, EST_SOURCE, "self.bias +")):
            selection.execute(rel, source.index(needle))
        entries, tables = selection.entries(em.Checker(self.root, {}), ["crates/c"], "crates/c", own_target)
        evidence_objects.write(self.root, tables)
        return selection, entries

    def current(self, entries):
        checker = em.Checker(self.root, {})
        names = next(e for e in entries if e["kind"] == "rust_names")
        for entry in entries:
            if entry["kind"] == "rust_items" and not checker.items.items_current(entry, names):
                return False
            if entry["kind"] == "rust_guards" and not checker.items.guards_current(
                    entry, lambda: checker.items.selected_full({"inputs": entries})):
                return False
            if entry["kind"] == "evidence_file" and checker.input_digest("file", entry["path"]) != entry["digest"]:
                return False
        return True

    def test_selection_takes_executed_bodies_whole_and_called_functions_by_signature(self):
        selection, _ = self.earn()
        self.assertIn("full", selection.parts[EST]["impl:Mean#0/fn:fit#0"])
        self.assertEqual(selection.parts[LIB]["fn:helper#0"], {"sig"})
        self.assertEqual(selection.parts[LIB]["const:SCALE#0"], {"full"})
        self.assertIn("full", selection.parts[LIB]["mod:est#0"])
        self.assertNotIn("impl:Mean#0/fn:idle#0", selection.parts[EST])
        self.assertNotIn("fn:unused#0", selection.parts[LIB])

    def test_a_sampled_run_binds_called_functions_whole(self):
        # Coverage from a slice of the replicates: a function the executed code calls may
        # run in a replicate the slice did not, so its body is an input.
        selection, entries = self.earn(callee_bodies=True)
        self.assertIn("full", selection.parts[LIB]["fn:helper#0"])
        self.assertNotIn("impl:Mean#0/fn:idle#0", selection.parts[EST])  # never named: still out
        self.edit(LIB, "{ x + 1.0 }", "{ x + 2.0 }")
        self.assertFalse(self.current(entries))

    def test_unrelated_edits_leave_the_record_current(self):
        _, entries = self.earn()
        for rel, old, new in (
            (LIB, "{ x + 1.0 }", "{ x + 2.0 }"),                       # a called body that never ran
            (EST, "{ 0.0 }", "{ 1.0 }"),                               # an unexecuted method
            (LIB, "line!() }", "line!() + 1 }"),                       # an unexecuted position read
            (LIB, "pub const SCALE", "pub fn other() {}\n\npub const SCALE"),   # a new item
            ("crates/c/src/new.rs", None, "pub struct New;\n"),        # a new file
        ):
            with self.subTest(rel=rel, new=new):
                if old is None:
                    self.write(rel, new)
                else:
                    self.edit(rel, old, new)
                self.assertTrue(self.current(entries))

    def test_dependency_edits_owe_the_record(self):
        for rel, old, new in (
            (EST, "self.bias + crate", "self.bias * crate"),           # the executed body
            (LIB, "helper(x: f64) -> f64", "helper(x: f64) -> f32"),   # a called signature
            (LIB, "f64 = 2.0", "f64 = 3.0"),                           # a used constant
            (EST, "{ pub bias: f64 }", "{ pub bias: f64, pub n: u8 }"),  # a used type
            (EST, "    fn idle", "    pub fn fit(self) -> f64 { 0.0 }\n    fn idle"),  # an earlier method
            (LIB, "pub use est::*;", "pub use est::*;\npub struct Mean;"),  # a shadowing item
            (LIB, "pub mod est;", "#[cfg(any())]\npub mod est;"),       # the file leaves the crate
            (LIB, "#![allow(dead_code)]", "#![allow(unused)]"),         # a crate attribute
        ):
            with self.subTest(new=new):
                self.tearDown()
                self.setUp()
                _, entries = self.earn()
                self.edit(rel, old, new)
                self.assertFalse(self.current(entries))

    def test_a_position_observer_keeps_whole_files(self):
        selection, entries = self.earn(observes=True)
        self.assertIn(EST, selection.whole)
        self.edit(EST, "{ 0.0 }", "{ 1.0 }")
        self.assertFalse(self.current(entries))

    def test_an_unchanged_file_is_current_without_parsing(self):
        _, entries = self.earn()
        ei._PARSED.clear()
        self.assertTrue(self.current(entries))
        self.assertEqual(ei._PARSED, {})

    def entry_of(self, entries, rel):
        return next(e for e in entries if e["kind"] == "rust_items" and e["path"] == rel)

    def test_item_macros_that_define_nothing_leave_the_scope_row(self):
        _, entries = self.earn()
        self.assertEqual(self.entry_of(entries, LIB)["inert"], ["statement"])
        guard = next(e for e in entries if e["kind"] == "rust_guards")
        self.assertIn("statement", guard["spec"]["macros"])
        for old, new in (('"alpha"', '"gamma"'),                                          # a row nobody reads
                         ('statement! { 2u8, "beta" }', 'statement! { 2u8, "beta" }\nstatement! { 3u8, "new" }')):
            with self.subTest(new=new):
                self.edit(LIB, old, new)
                self.assertTrue(self.current(entries))

    def test_a_changed_definition_of_an_inert_macro_owes_the_record(self):
        for rel, old, new in (
            (LIB, "const _: () = {", "fn made() {}\n        const _: () = {"),            # it now defines a name
            (LIB, "let _ = $e;", "let _ = $e + 1;"),                                    # it now expands differently
            (EST, "pub struct Mean", "macro_rules! statement { () => { fn x() {} }; }\npub struct Mean"),  # a second one
        ):
            with self.subTest(new=new):
                self.tearDown()
                self.setUp()
                _, entries = self.earn()
                self.edit(rel, old, new)
                self.assertFalse(self.current(entries))

    def test_a_macro_that_may_define_names_stays_in_the_scope_row(self):
        self.edit(LIB, "const _: () = {", "fn made() {}\n        const _: () = {")   # no longer const-only
        _, entries = self.earn()
        self.assertEqual(self.entry_of(entries, LIB)["inert"], [])
        self.edit(LIB, '"alpha"', '"gamma"')
        self.assertFalse(self.current(entries))

    def test_a_macro_defined_twice_is_inert_only_when_every_definition_is(self):
        self.write("crates/c/src/other.rs", "macro_rules! statement { () => { fn x() {} }; }\n")
        _, entries = self.earn()
        self.assertEqual(self.entry_of(entries, LIB)["inert"], [])

    def test_an_unlisted_macro_path_through_another_crate_stays_in_the_row(self):
        self.edit(LIB, 'statement! { 2u8, "beta" }', 'dep::statement! { 2u8, "beta" }')
        _, entries = self.earn()
        self.edit(LIB, '"beta"', '"gamma"')
        self.assertFalse(self.current(entries))

    def other_target(self):
        self.write("crates/c/tests/other.rs", "struct Q;\nimpl Q { fn go(&self) {} }\n")
        self.write("crates/c/tests/inc.rs", "struct R;\n")
        self.edit(TEST, "#[test]", '#[path = "inc.rs"]\nmod inc;\n\n#[test]')

    def test_the_guard_reads_only_the_files_the_binary_compiles(self):
        self.other_target()
        shadow = "impl c::Mean { pub fn fit(&self) -> u8 { 0 } }\n"
        for own, rel, current in ((ei.LEGACY, "crates/c/tests/other.rs", False),   # every file is read
                                   ("t", "crates/c/tests/other.rs", True),          # another target's root
                                   ("t", "crates/c/tests/inc.rs", False),           # a file the root includes
                                   ("t", "crates/c/src/more.rs", False),            # a source file
                                   ("other", "crates/c/tests/t.rs", True),          # no other root is read
                                   (None, "crates/c/tests/other.rs", True)):        # a library's tests read no root
            with self.subTest(own=own, rel=rel):
                self.tearDown()
                self.setUp()
                self.other_target()
                _, entries = self.earn(own_target=own)
                path = self.root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text((path.read_text(encoding="utf-8") if path.exists() else "") + shadow, encoding="utf-8")
                em._FILE_DIGESTS.clear()
                self.assertEqual(self.current(entries), current)

    def test_a_guard_keeps_no_row_for_an_item_the_record_binds_whole(self):
        rows = [[["fit", "Mean", "crates/c"], [["a.rs", "impl:Mean#0/fn:fit#0"], ["b.rs", "impl:Mean#1/fn:fit#0"]]]]
        macros = [["m", [["a.rs", "macro_rules:m#0", "d"], ["c.rs", "macro_rules:m#0", "e"]]]]
        kept = ei.drop_selected([rows, [], macros], {("a.rs", "impl:Mean#0/fn:fit#0"), ("a.rs", "macro_rules:m#0")})
        self.assertEqual(kept, [[[["fit", "Mean", "crates/c"], [["b.rs", "impl:Mean#1/fn:fit#0"]]]], [],
                                [["m", [["c.rs", "macro_rules:m#0", "e"]]]]])
        same = [rows, [], macros]
        self.assertIs(ei.drop_selected(same, {("z.rs", "x")}), same)

    def test_a_manifest_without_guard_target_reads_as_it_always_did(self):
        _, entries = self.earn()
        guard = next(e for e in entries if e["kind"] == "rust_guards")
        self.assertNotIn("own_target", guard)
        self.write("crates/c/tests/other.rs", "impl c::Mean { pub fn fit(&self) -> u8 { 0 } }\n")
        self.assertFalse(self.current(entries))

    def test_names_filter_has_no_false_negatives(self):
        names = {f"name{i}" for i in range(500)}
        loaded = ei.Names.load(ei.Names.of(names).entry())
        self.assertTrue(all(n in loaded for n in names))


class SelectedFullTests(unittest.TestCase):
    def test_a_file_reads_its_locators_from_the_table_on_request(self):
        groups = {"a.rs": [("t1", ["x", "y", "z"], [0, 2]), ("t2", ["p"], [0])], "b.rs": [("t3", ["q"], [0])]}
        selected = ei._SelectedFull(groups)
        self.assertEqual(dict(selected), {"a.rs": {"x", "z", "p"}, "b.rs": {"q"}})
        self.assertEqual(selected.get("c.rs", ()), ())
        self.assertFalse(ei._SelectedFull({}))

    def test_rows_are_dropped_only_when_a_selected_item_names_one(self):
        results = [[[["m", "T", "."], [["a.rs", "f"], ["a.rs", "g"]]]], [], []]
        checker = ei.ItemChecker.__new__(ei.ItemChecker)
        checker.cache = {}
        self.assertTrue(checker._drops(results, {"a.rs": {"g"}}))
        self.assertFalse(checker._drops(results, {"a.rs": {"h"}, "b.rs": {"f"}}))
        self.assertEqual(ei.drop_selected(results, {"a.rs": {"g"}})[0][0][1], [["a.rs", "f"]])

    def test_the_kept_digest_is_the_digest_of_the_dropped_rows(self):
        results = [[[["m", "T", "."], [["a.rs", "f"], ["a.rs", "g"]]], [["n", "*", "."], []]],
                   [[["Tr", ["T"], False], [["b.rs", "é"]]]],
                   [["mac", [["a.rs", "m", "d"], ["b.rs", "file", "x"]]]]]
        checker = ei.ItemChecker.__new__(ei.ItemChecker)
        checker.cache = {}
        for selected in ({"a.rs": {"g"}}, {"a.rs": {"f", "m"}, "b.rs": {"é", "file"}}):
            self.assertEqual(checker._kept_digest(results, selected),
                             ei.sha(ei.canonical(ei.drop_selected(results, selected))))


class StoredDigestTests(unittest.TestCase):
    def test_a_stored_digest_is_read_back_by_its_key_and_a_changed_key_misses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = ei.sha(ei.canonical(["item", "v", "file-digest", {"digest": "d"}]))
            self.assertIsNone(ei._stored_digest(root, key))
            ei._store_digest(root, key, "earned")
            ei.save_digests(root)
            ei._DIGESTS.clear()
            ei._DIGESTS_USED.clear()
            self.assertEqual(ei._stored_digest(root, key), "earned")
            changed = ei.sha(ei.canonical(["item", "v", "file-digest", {"digest": "e"}]))
            self.assertIsNone(ei._stored_digest(root, changed))
            ei._DIGESTS.clear()
            ei._DIGESTS_USED.clear()

    def test_the_digest_store_is_written_under_a_unique_name_and_replaced_atomically(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            try:
                ei._store_digest(root, "k", "v")
                names = []
                original = Path.replace

                def spy(source, target):
                    names.append(source.name)
                    return original(source, target)

                for _ in range(2):
                    ei._DIGESTS[str(root)]["k"] = f"v{len(names)}"
                    ei._DIGESTS_USED[str(root)].add("k")
                    with patch.object(Path, "replace", spy):
                        ei.save_digests(root)
                self.assertEqual(len(set(names)), 2)
                self.assertTrue(all(str(os.getpid()) in name for name in names))
                self.assertEqual(list(ei._digest_path(root).parent.glob("*.tmp")), [])
                self.assertEqual(json.loads(ei._digest_path(root).read_text(encoding="utf-8")), {"k": "v1"})
            finally:
                ei._DIGESTS.clear()
                ei._DIGESTS_USED.clear()

    def test_the_digest_version_covers_every_module_that_shapes_a_digest(self):
        for name in ("evidence_items.py", "rust_items.py", "_rust_source.py",
                     "derived_outputs.py", "evidence_manifests.py"):
            self.assertIn(name, ei._DIGEST_SOURCES)
        self.assertTrue(all((Path(ei.__file__).parent / name).is_file() for name in ei._DIGEST_SOURCES))

    def test_the_closure_gate_saves_the_digests_it_earned(self):
        import gate_evidence_closure as gate

        with patch.object(gate, "_run", return_value=0), patch.object(ei, "save_digests") as save:
            self.assertEqual(gate.main(["--claims"]), 0)
        save.assert_called_once_with(gate.ROOT)

    def test_the_fingerprint_of_the_selection_follows_its_content(self):
        one = ei._SelectedFull({"a.rs": [("t1", ["x"], [0])]})
        same = ei._SelectedFull({"a.rs": [("t1", ["x"], [0])]})
        other = ei._SelectedFull({"a.rs": [("t2", ["x"], [0])]})
        self.assertEqual(ei._selected_fingerprint(one), ei._selected_fingerprint(same))
        self.assertNotEqual(ei._selected_fingerprint(one), ei._selected_fingerprint(other))


if __name__ == "__main__":
    unittest.main()
