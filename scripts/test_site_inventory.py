"""The site inventories reject deliberately broken inventories."""


import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import _paths  # noqa: F401
import site_coverage as coverage
import site_inventory as sites
import site_links
from _repo import REPO_ROOT
from formal_index import CAMPAIGN, Index

COMMON = [
    ("missing item", lambda s: s.update(item="fn:no_such_function#0")),
    ("missing file", lambda s: s.update(file="crates/no_such_crate/src/lib.rs")),
    ("unknown case", lambda s: s["checks"].append("adversarial:no.such.case")),
    ("unknown harness", lambda s: s["checks"].append("kani:no_such_harness")),
    ("unknown record", lambda s: s["checks"].append("assurance:no.such.record")),
    ("unknown unit test", lambda s: s["checks"].append(f"unit:{s['file']}::no_such_test")),
    ("unknown check kind", lambda s: s["checks"].append("lean:Antecedent.Standing.relay_le")),
    ("checked without checks", lambda s: s.update(checks=[])),
    ("listed with checks", lambda s: s.update(status="unobserved")),
    ("listed without a reason", lambda s: (s.update(status="unobserved", checks=[]), s.pop("reason", None))),
    ("listed with a reason and checks", lambda s: s.update(status="unobserved", reason="none possible")),
    ("released that is not a boolean", lambda s: s.update(released="yes")),
    ("a missing field", lambda s: s.pop("released")),
    ("an unexpected field", lambda s: s.update(prestige=1)),
]
SPECIFIC = {
    "identity": [
        ("bad class", lambda s: s["collections"][0].update({"class": "bag"})),
        ("no collections", lambda s: s.update(collections=[])),
        ("a collection with a missing field", lambda s: s["collections"][0].pop("concern")),
        ("an aeneas check", lambda s: s["checks"].append("aeneas:AntecedentRust.Standing.no_such_spec")),
    ],
    "standing": [
        ("unknown theorem", lambda s: s["checks"].append("aeneas:AntecedentRust.Standing.no_such_spec")),
        ("unknown facet", lambda s: s["facets"].append("prestige")),
        ("no facets", lambda s: s.update(facets=[])),
        ("unknown action", lambda s: s.update(action="raise")),
    ],
}


FIXTURE_SOURCE = """
pub fn write_a(w: &mut W, v: &[u32]) { for x in v { w.word(*x); } }
pub fn write_b(w: &mut W, v: &[u32]) { for x in v { w.word(*x + 1); } }
pub fn write_c(w: &mut W, v: &[u32]) { for x in v { w.word(*x + 2); } }

#[cfg(test)]
mod tests {
    #[test]
    fn checks_a() { write_a(); assert_eq!(1, 1); }
    #[test]
    fn checks_b() { write_b(); assert_eq!(2, 2); }
    #[test]
    fn checks_c() { write_c(); assert_eq!(3, 3); }
}
"""
FIXTURE_FILE = "crates/example/src/lib.rs"


def fixture_site(name, letter):
    row = dict(id=f"example.{letter}", file=FIXTURE_FILE, item=f"fn:write_{letter}#0", released=True,
               status="observed", checks=[f"unit:{FIXTURE_FILE}::checks_{letter}"])
    if name == "identity":
        row.update(feeds="the example digest", collections=[
            dict(name="words", **{"class": "set", "canonical": "sorted", "concern": ""})])
    else:
        row.update(facets=["trust"], action="restore")
    return row


class SiteInventoryTest(unittest.TestCase):
    """Runs against a planted tree, never the repository's inventories or execution records."""

    @classmethod
    def setUpClass(cls):
        cls.root = REPO_ROOT
        cls.index = Index(REPO_ROOT)
        cls.tmp = TemporaryDirectory()
        fx = cls.fx_root = Path(cls.tmp.name)
        source = fx / FIXTURE_FILE
        source.parent.mkdir(parents=True)
        source.write_text(FIXTURE_SOURCE, encoding="utf-8")
        (fx / "assurance/adversarial").mkdir(parents=True)
        (fx / CAMPAIGN).write_text("cases = []\n", encoding="utf-8")
        (fx / "assurance/proof_records.toml").write_text("records = []\n", encoding="utf-8")
        cls.fx_index = Index(fx)
        cls.data = {name: {"sites": [fixture_site(name, "a"), fixture_site(name, "b")]}
                    for name in sites.INVENTORIES}
        cls.pinned = {name: {row["id"]: coverage.evidence(row, cls.fx_index)[0] for row in data["sites"]}
                      for name, data in cls.data.items()}
        directory = fx / coverage.DIRECTORY
        directory.mkdir(parents=True)
        (directory / "site_bindings.toml").write_text("".join(
            f"[{name}]\n" + "".join(f'"{sid}" = {json.dumps(binding)}\n' for sid, binding in rows.items())
            for name, rows in cls.pinned.items()), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def load(self, inventory):
        return copy.deepcopy(self.data[inventory.name])

    def test_the_planted_inventories_resolve(self):
        for inventory in sites.INVENTORIES.values():
            with self.subTest(inventory.name):
                self.assertEqual(sites.validate(self.fx_root, inventory, self.load(inventory), self.fx_index), [])

    def test_the_committed_inventories_resolve(self):
        self.assertEqual(sites.errors(REPO_ROOT), [])

    def test_reviews_cannot_assign_their_own_links(self):
        for key in ("status", "checks", "reason"):
            with self.assertRaisesRegex(ValueError, "cannot prescribe"):
                site_links.attach({"sites": [{"id": "bad", key: "fake"}]}, [], {})

    def test_links_follow_locations_not_annotation_names(self):
        data = {"sites": [{"file": "a", "item": "f", "id": "review"},
                          {"file": "a", "item": "g", "id": "other"}]}
        result = site_links.attach(data, [], {"unit:test::x": [("a", "f")]})
        self.assertEqual(result["sites"][0]["checks"], ["unit:test::x"])
        self.assertEqual(result["sites"][1]["status"], "unobserved")

    def test_release_flag_requires_a_boolean_in_both_reviews(self):
        for name, inventory in sites.INVENTORIES.items():
            site = self.load(inventory)["sites"][0]
            with self.subTest(name):
                self.assertEqual(sites._kind_specific(inventory, site), [])
                site = dict(site, released="false")
                self.assertEqual(sites._kind_specific(inventory, site),
                                 [f"{site['id']}: released is true or false"])

    def test_broken_inventories_are_rejected(self):
        for name, inventory in sites.INVENTORIES.items():
            data = self.load(inventory)
            checked = next(i for i, s in enumerate(data["sites"]) if s["status"] == "observed")
            for case, edit in COMMON + SPECIFIC[name]:
                with self.subTest(f"{name}: {case}"):
                    broken = copy.deepcopy(data)
                    edit(broken["sites"][checked])
                    self.assertTrue(sites.validate(self.fx_root, inventory, broken, self.fx_index))

    def test_deletion_and_substitution_of_a_real_test_fail(self):
        for name, inventory in sites.INVENTORIES.items():
            with self.subTest(name):
                data = copy.deepcopy(self.load(inventory))
                first = data["sites"].pop(next(i for i, s in enumerate(data["sites"]) if s["checks"]))
                errors = sites.validate(self.fx_root, inventory, data, self.fx_index)
                self.assertTrue(any("missing site for evidence" in e for e in errors))
                other = next(c for row in reversed(data["sites"]) for c in row["checks"]
                             if c.startswith("unit:") and c not in first["checks"])
                self.assertIsNone(self.fx_index.problem(other))
                first["checks"] = [other]
                data["sites"].insert(0, first)
                errors = sites.validate(self.fx_root, inventory, data, self.fx_index)
                self.assertTrue(any("evidence changed" in e for e in errors))

    def test_review_cannot_substitute_a_test_wrapper_for_production(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "crates/example/src/lib.rs"
            path.parent.mkdir(parents=True)
            path.write_text("#[cfg(test)] fn identity() { }", encoding="utf-8")
            inventory = sites.INVENTORIES["identity"]
            row = copy.deepcopy(self.load(inventory)["sites"][0])
            row.update(file=str(path.relative_to(root)), item="fn:identity#0",
                       checks=[], status="unobserved", reason="fixture")
            errors = sites.validate(root, inventory, {"sites": [row]}, Index(root))
            self.assertTrue(any("test-only" in e for e in errors), errors)

    def test_external_test_modules_do_not_become_production(self):
        for file in ("crates/example/src/tests.rs", "crates/example/src/query_tests.rs",
                     "crates/example/src/tests/helper.rs", "crates/example/tests/query.rs",
                     "crates/antecedent-test-support/src/lib.rs", "python/tests/helper.rs"):
            self.assertFalse(coverage.production_file(Path(file)), file)
        for file in ("crates/example/src/query.rs", "python/src/native.rs"):
            self.assertTrue(coverage.production_file(Path(file)), file)

    def test_native_python_bindings_participate_in_discovery(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "python/src/native.rs"
            path.parent.mkdir(parents=True)
            path.write_text("fn change() -> ClaimKind { ClaimKind::Point }", encoding="utf-8")
            found = coverage.discover(root, Index(root))
            self.assertEqual(found["standing"], {("python/src/native.rs", "fn:change#0"): "transformation"})

    def test_source_discovery_without_inventory_hints(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "crates/example/src/lib.rs"
            path.parent.mkdir(parents=True)
            path.write_text("""
                fn new_writer(w: &mut CanonicalWriter, v: &[u32]) {
                    for i in v { w.word(*i) }
                }
                impl TagsIdentityWire {
                    fn is_canonical(&self) -> bool {
                        self.tags.windows(2).all(|p| p[0] < p[1])
                    }
                }
                fn recompute_graph(edges: Vec<Edge>) -> DagWire {
                    let mut pairs = edges;
                    pairs.sort();
                    DagWire { pairs }
                }
                fn restore_claim(bytes: &[u8]) -> ClaimEnvelope { todo!() }
                fn decode_identity(bytes: &[u8]) -> IdentityWire { todo!() }
                fn scalar_writer(w: &mut CanonicalWriter, id: u64) { w.word(id); }
                fn caller(w: &mut CanonicalWriter, xs: &[u32]) { new_writer(w, xs); }
                fn inspect(claim: &ClaimEnvelope) -> bool { claim.kind == ClaimKind::Point }
                fn change() -> ClaimKind { ClaimKind::Point }
                #[cfg(test)] mod fixtures { fn ignored(w: CanonicalWriter) {} }
                // fn phantom(w: CanonicalWriter) {}
                fn docs() { let _ = "fn phantom(w: CanonicalWriter) {}"; }
            """, encoding="utf-8")
            index = Index(root)
            found = coverage.discover(root, index)
            self.assertCountEqual(found["identity"].values(), ["collection", "canonical_form", "labelled_graph"])
            self.assertCountEqual(found["standing"].values(), ["restoration", "transformation"])
            for name in found:
                errors = coverage.reconcile(name, [], found[name], {}, self.index)
                for kind in found[name].values():
                    self.assertTrue(any(f"unregistered {kind}" in e for e in errors))

    def test_bulk_writes_follow_the_receiver_through_calls_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "crates/mock/src/lib.rs"
            path.parent.mkdir(parents=True)
            methods = ["texts", "words", "u32s", "mapped_words", "reals", "digests"]
            path.write_text("""
                fn build() -> Frame {
                    let mut out = CanonicalWriter::new("x");
                    samples.sort();
                    out.text(name(a(b()))).word(1).reals(values);
                    values.sort();
                    Frame(out.finish())
                }
                fn other(out: &mut CanonicalWriter) {
                    out.word(table.reals(xs).len());
                    unrelated.texts(words);
                    state.out.digests(bytes);
                }
                fn sorted(out: &mut CanonicalWriter) {
                    rows.sort();
                    out.texts(rows);
                }
            """ + "".join(f"fn put_{m}(w: &mut CanonicalWriter) {{ w.{m}(xs); }}" for m in methods), encoding="utf-8")
            found = coverage.discover(root, Index(root))["identity"]
            self.assertEqual({item: kind for (_, item), kind in found.items()},
                             {"fn:build#0": "collection", "fn:sorted#0": "canonical_form",
                              **{f"fn:put_{m}#0": "collection" for m in methods}})

    def test_mapped_words_is_a_collection_and_parent_spec_exclusion_is_explicit(self):
        node = type("Node", (), {"name": "encode_flags", "locator": "fn:encode_flags#0"})
        head = "fn encode_flags(writer: &mut CanonicalWriter, values: &[bool])"
        self.assertEqual(coverage.identity_mechanism(node, head, "writer.mapped_words(values, flag);"), "collection")
        self.assertIsNone(coverage.identity_mechanism(node, head, "writer.word(1);"))
        point = type("Node", (), {"name": "posterior_point_prepare"})
        self.assertEqual(coverage.standing_mechanism(point, "fn posterior_point_prepare()", "ParentSpec { name, unit }"), "demand")
        key = ("python/src/posterior_point_api.rs", "fn:posterior_point_prepare#0")
        review = {"excluded": {key[0]: {key[1]: "Mechanism parent metadata, not planner demand."}}}
        self.assertEqual(coverage.reconcile("standing", [], {key: "demand"}, review, self.index), [])
        self.assertTrue(any("unregistered demand" in e for e in coverage.reconcile("standing", [], {key: "demand"}, {}, self.index)))

    def test_new_demand_needs_no_route_row_but_transformations_still_need_review(self):
        key = ("crates/antecedent/src/new.rs", "fn:lower#0")
        def reconcile(kind):
            return coverage.reconcile("standing", [], {key: kind}, {}, self.index)
        self.assertEqual(reconcile("demand"), [])
        self.assertIn("unregistered transformation", reconcile("transformation")[0])
        body = "ClaimDemand { kind }; claim.kind = ClaimKind::Point;"
        self.assertEqual(coverage.standing_mechanism(type("Node", (), {"name": "lower"}),
                                                     "fn lower()", body), "transformation")

    def test_replacing_a_test_body_under_the_same_name_invalidates_evidence(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rel = "crates/mock/src/lib.rs"
            path = root / rel
            path.parent.mkdir(parents=True)
            row = dict(id="mock", file=rel, item="fn:compute#0", facets=["kind"],
                       action="set", checks=[f"unit:{rel}::valid"])
            prefix = "fn compute() -> bool { true } #[test] fn valid() "
            path.write_text(prefix + "{ assert!(compute()) }", encoding="utf-8")
            binding, _ = coverage.evidence(row, Index(root))
            path.write_text(prefix + "{ assert!(true) }", encoding="utf-8")
            errors = coverage.evidence_errors([row], {"mock": binding}, Index(root))
            self.assertIn("evidence changed", errors[0])

    def test_shared_comparator_self_comparison_invalidates_a_facade_binding(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rel = "crates/antecedent/src/lib.rs"
            (root / rel).parent.mkdir(parents=True)
            (root / rel).write_text("fn compute() {} #[test] fn valid() { set_laws(); }", encoding="utf-8")
            (root / rel).with_name("identity_laws.rs").write_text(
                "use antecedent_core::identity_collection_laws::compare_variants;"
            , encoding="utf-8")
            shared = root / "crates/antecedent-core/src/identity_collection_laws.rs"
            shared.parent.mkdir(parents=True)
            shared.write_text("fn compare_variants(a: bool, b: bool) { assert_eq!(a,b); }", encoding="utf-8")
            row = dict(id="mock", file=rel, item="fn:compute#0",
                       collections=[], checks=[f"unit:{rel}::valid"])
            binding, _ = coverage.evidence(row, Index(root))
            shared.write_text("fn compare_variants(a: bool, b: bool) { assert_eq!(a,a); }", encoding="utf-8")
            errors = coverage.evidence_errors([row], {"mock": binding}, Index(root))
            self.assertIn("evidence changed", errors[0])

    def test_design_integration_and_direct_calls_bind_the_shared_comparator(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            lib = "crates/antecedent-design/src/lib.rs"
            suite = "crates/antecedent-design/tests/suite.rs"
            shared = root / "crates/antecedent-core/src/identity_collection_laws.rs"
            adapter = (root / lib).with_name("identity_laws.rs")
            for path in (root / lib, root / suite, shared):
                path.parent.mkdir(parents=True, exist_ok=True)
            (root / lib).write_text("fn compute() {}", encoding="utf-8")
            (root / suite).write_text(
                "#[test] fn adapted() { antecedent_design::identity_laws::set_laws(); }"
                "#[test] fn direct() { antecedent_core::identity_collection_laws::compare_variants(); }"
            , encoding="utf-8")
            adapter.write_text("fn set_laws() { identity_collection_laws::compare_variants(); }", encoding="utf-8")
            shared.write_text("fn compare_variants(a: bool, b: bool) { assert_eq!(a,b); }", encoding="utf-8")

            def bindings():
                index = Index(root)
                return [coverage.evidence(dict(
                    id="mock", file=lib, item="fn:compute#0", collections=[],
                    checks=[f"unit:{suite}::{name}"]), index)[0] for name in ("adapted", "direct")]

            adapted, direct = bindings()
            shared.write_text("fn compare_variants(a: bool, b: bool) { assert_eq!(a,a); }", encoding="utf-8")
            changed, changed_direct = bindings()
            self.assertNotEqual(adapted, changed)
            self.assertNotEqual(direct, changed_direct)
            adapter.write_text("fn set_laws() {}", encoding="utf-8")
            self.assertNotEqual(changed, bindings()[0])

    def test_a_duplicate_id_is_rejected(self):
        for name, inventory in sites.INVENTORIES.items():
            with self.subTest(name):
                data = copy.deepcopy(self.load(inventory))
                data["sites"].append(copy.deepcopy(data["sites"][0]))
                self.assertTrue(any("duplicate id" in e for e in
                                    sites.validate(self.fx_root, inventory, data, self.fx_index)))

    def test_one_standing_item_listed_twice_is_rejected(self):
        inventory = sites.INVENTORIES["standing"]
        data = copy.deepcopy(self.load(inventory))
        data["sites"].append(copy.deepcopy(data["sites"][0]) | {"id": "duplicate.site"})
        self.assertTrue(any("listed twice" in e for e in sites.validate(self.fx_root, inventory, data, self.fx_index)))

    def writer_index(self, text, name="crates/example/src/lib.rs"):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return Index(root), name

    def site(self, name, item, classes=("set",)):
        return dict(id=item, file=name, item=f"fn:{item}#0",
                    collections=[{"name": f"c{i}", "class": c, "canonical": "", "concern": ""}
                                 for i, c in enumerate(classes)])

    def test_a_writer_that_normalizes_a_collection_locally_fails(self):
        bodies = {
            "sort": "let mut v = values.to_vec(); v.sort(); w.words(&v);",
            "sort_unstable_by_key": "let mut v = values.to_vec(); v.sort_unstable_by_key(|x| *x); w.words(&v);",
            "dedup": "let mut v = values.to_vec(); v.dedup(); w.words(&v);",
            "dedup_by_key": "v.dedup_by_key(|x| *x);",
            "local BTreeSet": "let s = BTreeSet::new(); w.words(&s);",
            "local HashSet": "let s: HashSet<u64> = values.iter().copied().collect(); w.words(&s);",
            "collected BTreeSet": "let s = values.iter().collect::<BTreeSet<_>>();",
            "local BTreeMap": "let m = BTreeMap::from([(1, 2)]);",
        }
        for name, body in bodies.items():
            with self.subTest(name):
                index, file = self.writer_index(
                    f"fn writer(w: &mut CanonicalWriter, values: &[u64]) {{ {body} }}")
                key = (file, "fn:writer#0")
                registered = [self.site(file, "writer")]
                found = coverage.reconcile("identity", registered, {key: "collection"}, {}, index)
                self.assertTrue(any("normalizes a collection locally" in e for e in found), found)
                # A discovered mechanism is held to the same rule.
                found = coverage.reconcile("identity", [], {key: "collection"}, {}, index)
                self.assertTrue(any("normalizes a collection locally" in e for e in found), found)

    def test_a_reviewed_exclusion_may_normalize_and_a_data_field_may_be_iterated(self):
        index, file = self.writer_index(
            "fn sorted(w: &mut CanonicalWriter, values: &[u64]) { let mut v = values.to_vec(); v.sort(); w.words(&v); }"
            "fn framed(w: &mut CanonicalWriter, model: &Model) { for tag in &model.tags { w.text(tag); } }"
            "fn primitive(w: &mut CanonicalWriter, values: Vec<u64>) { w.word_set(values); }")
        review = {"excluded": {file: {"fn:sorted#0": "validation only"}}}
        discovered = {(file, "fn:sorted#0"): "collection", (file, "fn:framed#0"): "collection",
                      (file, "fn:primitive#0"): "collection"}
        registered = [self.site(file, "framed"), self.site(file, "primitive")]
        self.assertEqual(coverage.reconcile("identity", registered, discovered, review, index), [])
        found = coverage.reconcile("identity", registered, discovered, {}, index)
        self.assertEqual([e for e in found if "normalizes" in e].__len__(), 1)

    def test_normalization_is_not_enforced_for_standing(self):
        index, file = self.writer_index("fn change() -> ClaimKind { v.sort(); ClaimKind::Point }")
        found = coverage.reconcile("standing", [], {(file, "fn:change#0"): "transformation"},
                                   {"excluded": {file: {"fn:change#0": "r"}}}, index)
        self.assertFalse([e for e in found if "normalizes" in e])

    def correspondence(self, text, classes, **kwargs):
        index, file = self.writer_index(text)
        sites_ = [self.site(file, name, classes.get(name, ("set",))) for name in classes]
        registry = coverage.ClassMap(index, sites_)
        return {s["id"]: coverage.class_correspondence(s, index, {"execution": {}}, registry) for s in sites_}

    def test_class_correspondence_follows_primitives(self):
        found = self.correspondence(
            "fn a(w: &mut CanonicalWriter, v: Vec<u64>) { w.word_set(v); }"
            "fn b(w: &mut CanonicalWriter, v: Vec<u64>) { w.word_multiset(v); }"
            "fn c(w: &mut CanonicalWriter, v: &[u64]) { w.sorted_set(v.to_vec(), |w, x| { w.word(*x); }); }"
            "fn d(w: &mut CanonicalWriter, v: &[u64]) { canonical_order::multiset(v.to_vec()); }"
            "fn e(w: &mut CanonicalWriter, v: &[u64]) { w.words(v); }",
            {"a": ("set",), "b": ("multiset",), "c": ("set",), "d": ("multiset",), "e": ("ordered",)})
        self.assertEqual(found["a"], ({"set"}, []))
        self.assertEqual(found["b"], ({"multiset"}, []))
        self.assertEqual(found["c"][0] & {"set"}, {"set"})
        self.assertEqual(found["c"][1], [])
        self.assertEqual(found["d"], ({"multiset"}, []))
        self.assertEqual(found["e"], ({"ordered"}, []))

    def test_class_correspondence_reports_mismatches(self):
        found = self.correspondence(
            "fn a(w: &mut CanonicalWriter, v: Vec<u64>) { w.word_set(v); }"
            "fn b(w: &mut CanonicalWriter, v: &[u64]) { w.words(v); }"
            "fn c(w: &mut CanonicalWriter, v: Vec<u64>) { w.word_multiset(v); }"
            "fn d(w: &mut CanonicalWriter, v: &[u64]) { let mut x = v.to_vec(); x.sort(); w.words(&x); }",
            {"a": ("multiset",), "b": ("set",), "c": ("set",), "d": ("ordered",)})
        problems = {sid: " | ".join(p) for sid, (_, p) in found.items()}
        self.assertIn("declared multiset collection but no multiset primitive", problems["a"])
        self.assertIn("set primitive reached with no declared set collection", problems["a"])
        self.assertIn("declared set collection but no set primitive", problems["b"])
        self.assertIn("multiset primitive reached with no declared multiset", problems["c"])
        self.assertIn("declared set collection but no set primitive", problems["c"])
        self.assertIn("local normalization: .sort(", problems["d"])

    def test_class_correspondence_follows_unregistered_helpers_transitively(self):
        found = self.correspondence(
            "fn outer(w: &mut CanonicalWriter, v: Vec<u64>) { first(w, v); }"
            "fn first(w: &mut CanonicalWriter, v: Vec<u64>) { second(w, v); }"
            "fn second(w: &mut CanonicalWriter, v: Vec<u64>) { w.word_set(v); }"
            "fn lone(w: &mut CanonicalWriter, v: Vec<u64>) { w.words(&v); }",
            {"outer": ("set",), "lone": ("set",)})
        self.assertEqual(found["outer"], ({"set"}, []))
        self.assertEqual(found["lone"][0], {"ordered"})
        self.assertTrue(found["lone"][1])

    def test_a_helper_reaching_multiset_does_not_satisfy_set(self):
        found = self.correspondence(
            "fn outer(w: &mut CanonicalWriter, v: Vec<u64>) { helper(w, v); }"
            "fn helper(w: &mut CanonicalWriter, v: Vec<u64>) { w.word_multiset(v); }",
            {"outer": ("set",)})
        self.assertTrue(any("declared set collection but no set primitive" in p for p in found["outer"][1]))

    def test_a_call_cycle_terminates_and_still_reaches_the_primitive(self):
        found = self.correspondence(
            "fn outer(w: &mut CanonicalWriter, v: Vec<u64>) { ping(w, v); }"
            "fn ping(w: &mut CanonicalWriter, v: Vec<u64>) { pong(w, v); }"
            "fn pong(w: &mut CanonicalWriter, v: Vec<u64>) { if v.is_empty() { ping(w, v); } else { w.word_set(v); } }"
            "fn loops(w: &mut CanonicalWriter, v: Vec<u64>) { loops(w, v); }",
            {"outer": ("set",), "loops": ("set",)})
        self.assertEqual(found["outer"][1], [])
        self.assertTrue(found["loops"][1])

    def test_a_callee_is_found_by_type_and_module_before_name(self):
        found = self.correspondence(
            "struct A; struct B;"
            "impl A { fn put(&self, w: &mut CanonicalWriter, v: Vec<u64>) { w.word_set(v); } }"
            "impl B { fn put(&self, w: &mut CanonicalWriter, v: Vec<u64>) { w.word_multiset(v); } }"
            "fn via_type(w: &mut CanonicalWriter, a: &A, v: Vec<u64>) { a.put(w, v); }"
            "fn via_path(w: &mut CanonicalWriter, v: Vec<u64>) { A::put(&A, w, v); }",
            {"via_type": ("set",), "via_path": ("set",)})
        self.assertEqual(found["via_type"][1], [])
        self.assertEqual(found["via_path"][1], [])

    def test_a_site_reaches_an_implementor_through_an_impl_trait_receiver(self):
        found = self.correspondence(
            "trait Canonical { fn encode(&self, w: &mut CanonicalWriter); }"
            "struct Decl;"
            "impl Decl { fn field(&mut self, name: &str, value: &(impl Canonical + ?Sized)) { value.encode(&mut CanonicalWriter::new()); } }"
            "struct Inner;"
            "impl Canonical for Inner { fn encode(&self, w: &mut CanonicalWriter) { w.word_multiset(vec![1]); } }"
            "struct Other;"
            "impl Canonical for Other { fn encode(&self, w: &mut CanonicalWriter) { w.word_set(vec![1]); } }"
            "struct Input { inner: Inner }"
            "fn site(input: &Input) { let mut d = Decl; d.field(\"n\", &input.inner); }",
            {"site": ("multiset",)})
        self.assertEqual(found["site"][1], [])

    def test_a_parameter_named_like_a_function_is_not_a_call(self):
        found = self.correspondence(
            "fn outer(w: &mut CanonicalWriter, helper: impl Fn()) { helper(); }"
            "fn helper() { let w: CanonicalWriter; w.word_set(v); }",
            {"outer": ("set",)})
        self.assertTrue(found["outer"][1])

    def test_ordered_primitives_reach_ordered_and_are_owed_only_behind_the_flag(self):
        text = ("fn ord(w: &mut CanonicalWriter, v: &[u64]) { w.words(v); }"
                "fn raw(w: &mut CanonicalWriter, v: &[u64]) { for x in v { w.word(*x); } }")
        original = coverage.REQUIRE_COLLECTION_PRIMITIVES
        coverage.REQUIRE_COLLECTION_PRIMITIVES = False
        try:
            found = self.correspondence(text, {"ord": ("ordered",), "raw": ("ordered",)})
            self.assertEqual(found["ord"], ({"ordered"}, []))
            self.assertEqual(found["raw"], (set(), []))
            coverage.REQUIRE_COLLECTION_PRIMITIVES = True
            found = self.correspondence(text, {"ord": ("ordered",), "raw": ("ordered",)})
        finally:
            coverage.REQUIRE_COLLECTION_PRIMITIVES = original
        self.assertEqual(found["ord"][1], [])
        self.assertTrue(any("declared ordered collection but no ordered primitive" in p for p in found["raw"][1]))

    def test_a_loop_writing_collection_elements_fails_behind_the_flag(self):
        loop = "fn s(w: &mut CanonicalWriter, v: &[u64]) { w.word(v.len() as u64); for x in v { w.word(*x); } }"
        primitive = "fn s(w: &mut CanonicalWriter, v: &[u64]) { w.words(v); }"
        fixed = "fn s(w: &mut CanonicalWriter, p: &Pair) { for x in [p.a, p.b] { w.word(x); } for i in 0..3 { w.byte(i); } }"
        lookup = ("fn s(w: &mut CanonicalWriter, v: &[u64]) { let mut seen = Vec::new(); "
                  "for x in v { seen.push(*x); } w.words(&seen); }")
        iterator = "fn s(w: &mut CanonicalWriter, v: &[u64]) { v.iter().for_each(|x| { w.word(*x); }); }"
        original = coverage.REQUIRE_COLLECTION_PRIMITIVES
        try:
            for flag in (False, True):
                coverage.REQUIRE_COLLECTION_PRIMITIVES = flag
                found = {name: self.correspondence(text, {"s": ("ordered",)})["s"][1]
                         for name, text in dict(loop=loop, primitive=primitive, fixed=fixed,
                                                lookup=lookup, iterator=iterator).items()}
                complaints = {n: [p for p in ps if "loop" in p] for n, ps in found.items()}
                if not flag:
                    self.assertFalse(any(complaints.values()), complaints)
                    continue
                self.assertTrue(complaints["loop"] and "use a collection primitive" in complaints["loop"][0])
                self.assertIn("s writes", complaints["loop"][0])
                self.assertTrue(complaints["iterator"])
                for name in ("primitive", "fixed", "lookup"):
                    self.assertEqual(complaints[name], [], name)
        finally:
            coverage.REQUIRE_COLLECTION_PRIMITIVES = original

    def test_a_getter_and_a_per_iteration_writer_are_not_collection_loops(self):
        getter = ("fn s(w: &mut CanonicalWriter, v: &[Row]) { w.word(1); "
                  "for r in v { let d = r.digest(); seen.push(d); } w.words(&seen); }")
        local = ("fn s(w: &mut CanonicalWriter, n: u64) { w.word(n); "
                 "for i in 0..n { let mut k = CanonicalWriter::new(\"key\"); k.word(i).word(n); "
                 "let d = k.finish(); seen.push(d); } w.digests(&seen); }")
        leaking = ("fn s(w: &mut CanonicalWriter, n: &[u64]) { "
                   "for i in n { let mut k = CanonicalWriter::new(\"key\"); k.word(*i); w.word(*i); } }")
        original = coverage.REQUIRE_COLLECTION_PRIMITIVES
        coverage.REQUIRE_COLLECTION_PRIMITIVES = True
        try:
            found = {name: [p for p in self.correspondence(text, {"s": ("ordered",)})["s"][1] if "loop" in p]
                     for name, text in dict(getter=getter, local=local, leaking=leaking).items()}
        finally:
            coverage.REQUIRE_COLLECTION_PRIMITIVES = original
        self.assertEqual(found["getter"], [])
        self.assertEqual(found["local"], [])
        self.assertTrue(found["leaking"])

    def combined(self, text, combiner, classes=("multiset",), item="impl:Ledger#0/fn:fingerprint#0"):
        index, file = self.writer_index(text)
        site = self.site(file, "site", classes) | dict(item=item)
        site["collections"][0]["combiner"] = dict(
            file=file, item=combiner, reason="a wrapping sum is commutative and associative")
        registry = coverage.ClassMap(index, [site])
        return coverage.class_correspondence(site, index, {"execution": {}}, registry)[1], index, site

    def test_a_reviewed_commutative_combiner_realizes_a_multiset_only_when_reached(self):
        mixer = ("struct Lanes([u64; 2]); impl Lanes { fn add(&mut self, d: [u64; 2]) { self.0[0] += d[0]; } }"
                 "struct Ledger { rows: Lanes }"
                 "impl Ledger { fn record(&mut self, d: [u64; 2]) { self.rows.add(d); }"
                 " fn fingerprint(&self, w: &mut CanonicalWriter) { w.word(self.rows.0[0]); } }"
                 "struct Other { x: u64 } impl Other { fn read(&self, w: &mut CanonicalWriter) { w.word(self.x); } }"
                 "fn unrelated() { }")
        # (the site below is Ledger::fingerprint, which records through a method of its own type)
        problems, index, site = self.combined(mixer, "impl:Lanes#0/fn:add#0")
        # Reached only through a method of the site's own type.
        self.assertEqual(problems, [])
        self.assertEqual(sites._combiner_errors(site, index), [])
        # A site of another type does not reach the combiner.
        site["item"] = "impl:Other#0/fn:read#0"
        problems = coverage.class_correspondence(site, index, {"execution": {}}, coverage.ClassMap(index, [site]))[1]
        self.assertTrue(any("no multiset primitive is reached" in p for p in problems))
        # A combiner that is never called does not count.
        problems, _, _ = self.combined(mixer, "fn:unrelated#0")
        self.assertTrue(any("no multiset primitive is reached" in p for p in problems))

    def test_a_combiner_is_checked_for_shape_class_and_target(self):
        text = "impl Lanes { fn add(&mut self) { } } fn site(w: &mut CanonicalWriter) { }"
        _, index, site = self.combined(text, "impl:Lanes#0/fn:add#0", item="fn:site#0")
        self.assertEqual(sites._combiner_errors(site, index), [])
        for name, change in {
            "an unknown item": lambda c, s: c["combiner"].update(item="impl:Lanes#0/fn:missing#0"),
            "a missing reason": lambda c, s: c["combiner"].update(reason=" "),
            "an extra key": lambda c, s: c["combiner"].update(extra="x"),
            "an ordered collection": lambda c, s: c.update({"class": "ordered"}),
        }.items():
            with self.subTest(name):
                broken = copy.deepcopy(site)
                change(broken["collections"][0], broken)
                self.assertTrue(sites._combiner_errors(broken, index), name)

    def test_sorting_then_refusing_repeats_is_a_set(self):
        found = self.correspondence(
            "fn a(w: &mut CanonicalWriter, v: Vec<u64>) -> Result<(), E> { let v = canonical_order::multiset(v);"
            " if !canonical_order::is_set(&v) { return Err(E); } w.words(&v); Ok(()) }",
            {"a": ("set",)})
        self.assertEqual(found["a"][1], [])

    def test_an_ambiguous_callee_is_reported_not_guessed(self):
        index, file = self.writer_index(
            "mod a { fn encode(w: &mut CanonicalWriter, v: Vec<u64>) { w.word_set(v); } }"
            "mod b { fn encode(w: &mut CanonicalWriter, v: Vec<u64>) { w.word_multiset(v); } }"
            "fn outer(w: &mut CanonicalWriter, v: Vec<u64>) { encode(w, v); }")
        sites_ = [dict(self.site(file, "ea"), item="mod:a#0/fn:encode#0"),
                  dict(self.site(file, "eb", ("multiset",)), item="mod:b#0/fn:encode#0"),
                  self.site(file, "outer")]
        registry = coverage.ClassMap(index, sites_)
        _, problems = coverage.class_correspondence(sites_[2], index, {"execution": {}}, registry)
        self.assertTrue(any("ambiguous callee encode" in p for p in problems), problems)

    def test_execution_confirms_a_class_only_with_the_site_and_primitive_entered_together(self):
        core = "crates/antecedent-core/src/identity.rs"
        index, file = self.writer_index("fn a() {}")
        site = self.site(file, "a")
        primitive = (core, "impl:CanonicalWriter#0/fn:word_set#0")
        snapshot = {"execution": {"unit:x::one": [[file, "fn:a#0"], list(primitive)],
                                  "unit:x::two": [list(primitive)]}}
        with_primitives = {primitive: "set", (core, "impl:CanonicalWriter#0/fn:word_multiset#0"): "multiset"}
        original = coverage.primitive_items
        coverage.primitive_items = lambda _index: with_primitives
        try:
            self.assertEqual(coverage.confirmed_classes(site, index, snapshot), {"set"})
            snapshot["execution"]["unit:x::one"] = [[file, "fn:a#0"]]
            self.assertEqual(coverage.confirmed_classes(site, index, snapshot), set())
        finally:
            coverage.primitive_items = original

    def test_primitive_items_name_the_writer_methods_and_order_functions(self):
        found = coverage.primitive_items(self.index)
        names = {item.rpartition("/")[2] for _, item in found}
        self.assertLessEqual({"fn:word_set#0", "fn:digest_multiset#0", "fn:set#0", "fn:is_multiset#0"}, names)
        self.assertEqual({cls for cls in found.values()}, {"set", "multiset", "ordered"})

    def test_a_structured_bound_is_validated(self):
        inventory = sites.INVENTORIES["identity"]
        data = copy.deepcopy(self.load(inventory))
        row = data["sites"][0]
        for bound in (dict(kind="bounded", reason="finite"), dict(kind="external", reason="r"),
                      dict(kind="assigned", reason="r", owner="FA-14")):
            self.assertEqual(sites._kind_specific(inventory, dict(row, bound=bound)), [])
        for bound in (dict(kind="unknown", reason="r"), dict(kind="bounded", reason=" "),
                      dict(kind="assigned", reason="r", owner="FA-10"),
                      dict(kind="assigned", reason="r", owner="FA-1")):
            with self.subTest(bound):
                self.assertTrue(sites._kind_specific(inventory, dict(row, bound=bound)))
        collection = dict(row["collections"][0], bound=dict(kind="waived", reason="r"))
        self.assertTrue(sites._kind_specific(inventory, dict(row, collections=[collection])))
        self.assertEqual(sites._kind_specific(
            inventory, dict(row, collections=[dict(row["collections"][0], bound=dict(kind="bounded", reason="r"))])), [])

    def test_an_empty_inventory_is_rejected(self):
        for inventory in sites.INVENTORIES.values():
            with self.subTest(inventory.name):
                self.assertTrue(sites.validate(self.fx_root, inventory, {"sites": []}, self.fx_index))


if __name__ == "__main__":
    unittest.main()
