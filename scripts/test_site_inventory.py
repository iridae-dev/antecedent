"""The site inventories reject deliberately broken inventories."""


import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import _paths  # noqa: F401
import site_coverage as coverage
import site_inventory as sites
import site_links
from _repo import REPO_ROOT, load_toml
from formal_index import Index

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


class SiteInventoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = REPO_ROOT
        cls.index = Index(cls.root)
        cls.snapshot = load_toml(cls.root / site_links.BINDINGS)

    def test_the_committed_inventories_resolve(self):
        self.assertEqual(sites.errors(self.root), [])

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
            site = sites.load_toml(self.root / inventory.path)["sites"][0]
            with self.subTest(name):
                self.assertEqual(sites._kind_specific(inventory, site), [])
                site = dict(site, released="false")
                self.assertEqual(sites._kind_specific(inventory, site),
                                 [f"{site['id']}: released is true or false"])

    def test_broken_inventories_are_rejected(self):
        for name, inventory in sites.INVENTORIES.items():
            data = sites.load(self.root, inventory, self.snapshot)
            checked = next(i for i, s in enumerate(data["sites"]) if s["status"] == "observed")
            for case, edit in COMMON + SPECIFIC[name]:
                with self.subTest(f"{name}: {case}"):
                    broken = copy.deepcopy(data)
                    edit(broken["sites"][checked])
                    self.assertTrue(sites.validate(self.root, inventory, broken, self.index))

    def test_deletion_and_substitution_of_a_real_test_fail(self):
        for name, inventory in sites.INVENTORIES.items():
            with self.subTest(name):
                data = copy.deepcopy(sites.load(self.root, inventory, self.snapshot))
                first = data["sites"].pop(next(i for i, s in enumerate(data["sites"]) if s["checks"]))
                errors = sites.validate(self.root, inventory, data, self.index)
                self.assertTrue(any("missing site for evidence" in e for e in errors))
                other = next(c for row in reversed(data["sites"]) for c in row["checks"]
                             if c.startswith("unit:") and c not in first["checks"])
                self.assertIsNone(self.index.problem(other))
                first["checks"] = [other]
                data["sites"].insert(0, first)
                errors = sites.validate(self.root, inventory, data, self.index)
                self.assertTrue(any("evidence changed" in e for e in errors))

    def test_review_cannot_substitute_a_test_wrapper_for_production(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "crates/example/src/lib.rs"
            path.parent.mkdir(parents=True)
            path.write_text("#[cfg(test)] fn identity() { }", encoding="utf-8")
            inventory = sites.INVENTORIES["identity"]
            row = copy.deepcopy(sites.load(self.root, inventory, self.snapshot)["sites"][0])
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
            """ + "".join(f"fn put_{m}(w: &mut CanonicalWriter) {{ w.{m}(xs); }}" for m in methods))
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
                data = copy.deepcopy(sites.load(self.root, inventory, self.snapshot))
                data["sites"].append(copy.deepcopy(data["sites"][0]))
                self.assertTrue(any("duplicate id" in e for e in
                                    sites.validate(self.root, inventory, data, self.index)))

    def test_one_standing_item_listed_twice_is_rejected(self):
        inventory = sites.INVENTORIES["standing"]
        data = copy.deepcopy(sites.load(self.root, inventory, self.snapshot))
        data["sites"].append(copy.deepcopy(data["sites"][0]) | {"id": "duplicate.site"})
        self.assertTrue(any("listed twice" in e for e in sites.validate(self.root, inventory, data, self.index)))

    def test_an_empty_inventory_is_rejected(self):
        for inventory in sites.INVENTORIES.values():
            with self.subTest(inventory.name):
                self.assertTrue(sites.validate(self.root, inventory, {"sites": []}, self.index))


if __name__ == "__main__":
    unittest.main()
