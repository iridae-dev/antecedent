"""Integrity checks for the FA-9 review inventory."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import _paths  # noqa: F401
import limitations as limits
from _repo import load_toml


class LimitationsTest(unittest.TestCase):
    def setUp(self):
        self.live = {"identity/writer": limits.Obligation("source", "property", "one")}
        self.checked = limits.checkpoint(self.live)

    def test_rust_campaign_inputs_follow_shared_modules_and_embedded_fixtures(self):
        import adversarial
        import hashlib

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            tests = root / "assurance/adversarial/tests"
            tests.mkdir(parents=True)
            target = tests / "selected.rs"
            helper = tests / "common/mod.rs"
            helper.parent.mkdir()
            fixture = tests / "common/expected.txt"
            unrelated = tests / "unrelated.rs"
            target.write_text('mod common; #[test] fn selected() { common::check(); }')
            helper.write_text('pub fn check() { assert_eq!(include_str!("expected.txt"), "ok"); }')
            fixture.write_text("ok")
            unrelated.write_text("fn unused() {}")
            case = {"id": "case", "runner": "rust", "test": "selected"}

            def binding():
                paths, selection = limits.campaign_inputs(root, case)
                self.assertIsNone(selection)
                self.assertEqual(set(paths), {target, helper, fixture})
                return [(p.relative_to(root), hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths]

            with patch.object(adversarial, "_case_files", return_value=(target,)):
                original = binding()
                unrelated.write_text("fn changed() {}")
                self.assertEqual(original, binding())
                helper.write_text('pub fn check() { let _ = include_str!("expected.txt"); }')
                changed_helper = binding()
                self.assertNotEqual(original, changed_helper)
                fixture.write_text("changed")
                self.assertNotEqual(changed_helper, binding())

    def test_real_campaign_shared_oracle_and_generator_are_bound(self):
        import adversarial

        root = limits.REPO_ROOT.resolve()
        cases = {case["id"]: case for case in adversarial.load(root)["cases"]}
        examples = {
            "identity_sites.io_artifacts.temporal_recalc_premises":
                "assurance/adversarial/tests/common/mod.rs",
            "composition.sequences_replayed":
                "crates/antecedent-stats/examples/composition_acceptance.rs",
        }
        for case, expected in examples.items():
            with self.subTest(case=case):
                paths, _ = limits.campaign_inputs(root, cases[case])
                self.assertIn(root / expected, paths)

    def test_exclusion_is_bound_to_the_reviewed_production_body(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = "crates/example/src/lib.rs"
            path = root / file
            path.parent.mkdir(parents=True)
            row = {"file": file, "items": ["fn:check#0"], "reason": "validation only"}

            def scan(text):
                path.write_text(text, encoding="utf-8")
                return list(limits.review_annotations(
                    "identity", {"non_sites": [row]}, {"identity": {}}, limits.sites.Index(root)
                ))

            base = scan("fn check() {}")
            self.assertEqual(base, scan("fn check() {} fn unrelated() {}"))
            self.assertEqual(base, scan("fn check() {} #[test] fn example() { check(); }"))
            caller = scan("fn check() {} fn invoke() { check(); }")
            self.assertNotEqual(base, caller)
            self.assertNotEqual(caller, scan("fn check() {} fn invoke() { check(); check(); }"))
            self.assertNotEqual(base, scan("fn check() {} fn invoke() { delegate(check); }"))
            self.assertEqual(base, scan('fn check() {} fn unrelated() { log("check()"); }'))
            self.assertNotEqual(base, scan("fn check() { encode(); }"))
            with self.assertRaisesRegex(ValueError, "no Rust item"):
                scan("fn renamed() {}")
            with self.assertRaisesRegex(ValueError, "test-only"):
                scan("#[cfg(test)] fn check() {}")
            row["items"] = []
            with self.assertRaisesRegex(ValueError, "nonempty items"):
                scan("fn check() {}")

    def test_all_exclusion_annotations_resolve_to_production(self):
        base = limits.REPO_ROOT / "assurance/identity"
        index = limits.sites.Index(limits.REPO_ROOT)
        decisions = load_toml(base / "site_candidates.toml")
        for kind in limits.sites.INVENTORIES:
            data = load_toml(base / f"{kind}_sites.toml")
            rows = list(limits.review_annotations(kind, data, decisions, index))
            self.assertEqual(len(rows), len({key for key, _, _ in rows}))
            for key, reason, token in rows:
                self.assertTrue(token, key)
                limits.disposition(key, limits.Obligation("review", reason, token))

    def test_operation_scope_requires_direct_evidence_and_a_reason(self):
        import operation_records

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "impl.rs"
            path.write_text("fn combine() {}")
            item = {"file": "impl.rs", "items": ["fn:combine#0"]}
            check = {"kind": "verified_implementation", "tool": "aeneas",
                     "theorems": ["combine"], "rust_items": [item]}
            record = {"id": "identity.combine", "operations": ["combine"],
                      "scope": "all valid inputs", "checks": [check], "trusted": []}
            index = limits.sites.Index(root, records={"records": [record]})
            op = dict(id="combine", file="impl.rs", item="fn:combine#0", implementation={},
                      limitations=[], empty={"limitations": "translated in scope"})

            def rows():
                return list(limits.operation_obligations(index, [op], {record["id"]: "proof"}))

            op["justification"] = operation_records.record_justification(index.records, op)
            self.assertEqual(rows()[0][0], "operation_scope/combine")
            op["empty"]["limitations"] = " "
            with self.assertRaisesRegex(ValueError, "reason"):
                rows()
            op["empty"]["limitations"] = "translated in scope"
            check["model_items"] = check.pop("rust_items")
            with self.assertRaisesRegex(ValueError, "stale operation"):
                rows()
            op["justification"] = operation_records.record_justification(index.records, op)
            with self.assertRaisesRegex(ValueError, "code-bound"):
                rows()
            with self.assertRaisesRegex(ValueError, "missing operation records"):
                list(limits.operation_obligations(index, [], {}))

    def test_operation_review_tracks_its_own_linked_evidence(self):
        import operation_records

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "impl.rs").write_text("fn combine() {}")
            (root / "test.py").write_text("def selected(): assert 1 == 1")
            record = {"id": "identity.combine", "operations": ["combine"], "checks": []}
            index = limits.sites.Index(root, records={"records": [record]})
            op = dict(id="combine", file="impl.rs", item="fn:combine#0", implementation={},
                      limitations=["finite fixtures"], tests=["python:test.py::selected"])
            op["justification"] = operation_records.record_justification(index.records, op)

            def binding(linked="one", unrelated="one"):
                evidence = {"identity.combine": linked, "identity.other": unrelated}
                [(key, detail, inputs)] = limits.operation_obligations(index, [op], evidence)
                return limits.digest([key, detail, inputs])

            before = binding()
            self.assertEqual(before, binding(unrelated="two"))
            self.assertNotEqual(before, binding(linked="two"))
            (root / "test.py").write_text("def selected(): assert 1 != 1")
            self.assertNotEqual(before, binding())
            with self.assertRaisesRegex(ValueError, "duplicate operation"):
                list(limits.operation_obligations(index, [op, op], {"identity.combine": "one"}))

    def test_operation_assertions_bind_only_selected_items(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for filename, kind, body in (
                ("test.py", "python", "def selected(): assert 1 == 1\ndef other(): assert 2 == 2\n"),
                ("test.rs", "unit", "#[test] fn selected() { assert!(1 == 1); } #[test] fn other() { assert!(2 == 2); }"),
            ):
                def binding(text, filename=filename, kind=kind):
                    (root / filename).write_text(text)
                    return limits.operation_test_binding(limits.sites.Index(root), f"{kind}:{filename}::selected")

                original = binding(body)
                self.assertEqual(original, binding(body.replace("2 == 2", "2 == 3")))
                self.assertNotEqual(original, binding(body.replace("1 == 1", "1 == 0")))
                with self.assertRaisesRegex(ValueError, "test"):
                    binding(body.replace("selected", "gone"))

    def test_operation_python_binding_follows_only_referenced_helpers(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "test.py"
            ref = "python:test.py::selected"
            text = ("EXPECTED = 1\ndef helper(): return EXPECTED\n"
                    "def unused(): return 2\ndef selected(): assert helper() == 1\n")

            def binding(source):
                path.write_text(source)
                return limits.operation_test_binding(limits.sites.Index(root), ref)

            original = binding(text)
            self.assertNotEqual(original, binding(text.replace("EXPECTED = 1", "EXPECTED = 3")))
            self.assertNotEqual(original, binding(text.replace("return EXPECTED", "return 1")))
            self.assertEqual(original, binding(text.replace("return 2", "return 3")))

    def test_operation_rust_binding_follows_same_file_helpers_transitively(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "test.rs"
            ref = "unit:test.rs::selected"
            text = ("fn leaf() -> bool { true } fn helper() -> bool { leaf() } "
                    "fn unrelated() -> bool { true } "
                    "#[test] fn selected() { assert!(helper()); }")

            def binding(source):
                path.write_text(source)
                return limits.operation_test_binding(limits.sites.Index(root), ref)

            original = binding(text)
            self.assertNotEqual(original, binding(text.replace("{ true } fn helper", "{ false } fn helper")))
            self.assertNotEqual(original, binding(text.replace("{ leaf() }", "{ !leaf() }")))
            self.assertEqual(original, binding(text.replace("unrelated() -> bool { true }", "unrelated() -> bool { false }")))

    def test_operation_owners_include_every_family_and_correspondence_gap(self):
        key = "operation/combine/limit"

        def obligation(records, checks):
            return limits.Obligation("source", dict(records=records, checks=checks), "one")

        direct = [{"record": "identity.combine", "binds": "code"}]
        same_family = ["identity.combine", "identity.associations"]
        model = {"record": "identity.associations", "binds": "model"}
        split = obligation(same_family, direct + [model])
        self.assertEqual(limits.disposition(key, split), ("assigned", ["FA-10", "FA-18"]))
        with patch.object(limits, "OPEN_WORK", {"FA-10"}), self.assertRaisesRegex(ValueError, "FA-18"):
            limits.checkpoint({key: split})
        both = obligation(same_family, direct + [dict(model, binds="code")])
        self.assertEqual(limits.disposition(key, both), ("assigned", ["FA-10"]))
        mixed = obligation(["identity.combine", "ledger.entry"], direct)
        self.assertEqual(limits.disposition(key, mixed), ("assigned", ["FA-10", "FA-15", "FA-18"]))
        with (
            patch.object(limits, "OPEN_WORK", {"FA-10", "FA-18"}),
            self.assertRaisesRegex(ValueError, "FA-15"),
        ):
            limits.checkpoint({key: mixed})
        for checks, expected in [(direct, ["FA-10"]), ([{"binds": "model"}], ["FA-10", "FA-18"])]:
            row = obligation(["identity.combine"], checks)
            self.assertEqual(limits.disposition(key, row), ("assigned", expected))
        tests = obligation([], [{"kind": "test", "test": "python:test.py::selected"}])
        self.assertEqual(limits.disposition(key, tests), ("assigned", ["FA-18"]))
        with self.assertRaisesRegex(ValueError, "unclassified"):
            limits.disposition(key, obligation(["unknown.property"], direct))

    def test_kernel_inputs_follow_shared_assertions_and_target_features(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "crates/example"
            src = package / "src"
            src.mkdir(parents=True)
            (package / "Cargo.toml").write_text('[package]\nname = "real"\n[features]\ndevelopment = []\n')
            adapter = src / "lib.rs"
            adapter.write_text("#[test] fn selected() { check(); }")
            helper = src / "compare.rs"
            helper.write_text('fn check() { assert_eq!(a,b,"coordinates: role"); }')
            other = root / "crates/other/src"
            other.mkdir(parents=True)
            (other / "lib.rs").write_text(helper.read_text())
            case = dict(id="case", runner="kernel", test="selected", assertion="coordinates:")
            files, selection = limits.campaign_inputs(root, case)
            self.assertEqual(set(files), {adapter, helper})
            self.assertEqual(selection, (("real", None, ""), ["--features", "development"]))
            manifest = package / "Cargo.toml"
            manifest.write_text(manifest.read_text() + '[dev-dependencies]\nother = { path = "../other" }\n')
            self.assertEqual(set(limits.campaign_inputs(root, case)[0]), {adapter, helper, other / "lib.rs"})
            with self.assertRaisesRegex(ValueError, "missing kernel assertion"):
                limits.campaign_inputs(root, dict(case, assertion="absent:"))

    def test_control_candidates_require_same_selector_and_production_body(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = "crates/example/src/lib.rs"
            path = root / file
            path.parent.mkdir(parents=True)
            path.write_text("fn first() { bind(1); } fn second() { bind(2); } "
                            "#[test] fn selected() { first(); second(); }")
            case = dict(id="case", runner="kernel", test="selected")
            mutation = dict(id="omit", file=file, old="bind(1)", new="bind(0)", caught_by=["case"])
            index = limits.sites.Index(root, campaign=dict(cases=[case], mutations=[mutation]))
            first, second = (file, "fn:first#0"), (file, "fn:second#0")
            ref = f"unit:{file}::selected"
            for runs in ({}, {ref: [second]}, {ref + "_other": [first]}, {"assurance:proof": [first]}):
                self.assertEqual(limits.direct_control_candidates(index, runs), {})
            self.assertEqual(limits.direct_control_candidates(index, {ref: [first, second]}),
                             {first: [dict(mutation="omit", case="case", selector=ref)]})

    def test_whole_function_anchor_uses_innermost_changed_body(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = "crates/example/src/lib.rs"
            path = root / file
            path.parent.mkdir(parents=True)
            original = "fn outer() { fn writer() { bind(1); } writer(); }"
            path.write_text(original + " #[test] fn selected() { outer(); }")
            case = dict(id="case", runner="kernel", test="selected")
            mutation = dict(id="omit", file=file, old=original,
                            new=original.replace("bind(1)", "bind(0)"), caught_by=["case"])
            index = limits.sites.Index(root, campaign=dict(cases=[case], mutations=[mutation]))
            outer = file, "fn:outer#0"
            ref = f"unit:{file}::selected"
            self.assertEqual(limits.direct_control_candidates(index, {ref: [outer]}), {})
            mutation["new"] = original.replace("writer();", "other();")
            self.assertEqual(limits.direct_control_candidates(index, {ref: [outer]}),
                             {outer: [dict(mutation="omit", case="case", selector=ref)]})
            mutation["new"] = original.replace("bind(1)", "bind( 1 )")
            self.assertEqual(limits.direct_control_candidates(index, {ref: [outer]}), {})

    def test_cross_file_comparator_hit_does_not_assign_a_writer_control(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = "crates/example/src/writer.rs"
            adapter = "crates/example/src/check.rs"
            comparator = "crates/example/src/comparator.rs"
            for name, text in [(source, "fn writer() { encode(1); }"),
                               (adapter, "#[test] fn selected() { writer(); compare(); }"),
                               (comparator, "fn compare() { assert!(true); }")]:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            case = dict(id="case", runner="kernel", test="selected")
            mutant = dict(id="omit", file=source, old="encode(1)", new="encode(0)", caught_by=["case"])
            index = limits.sites.Index(root, campaign=dict(cases=[case], mutations=[mutant]))
            ref = f"unit:{adapter}::selected"
            writer = (source, "fn:writer#0")
            shared = (comparator, "fn:compare#0")
            self.assertEqual(limits.direct_control_candidates(index, {ref: [shared]}), {})
            self.assertEqual(limits.direct_control_candidates(index, {ref: [writer, shared]}),
                             {writer: [dict(mutation="omit", case="case", selector=ref)]})

    def test_stale_profile_is_rejected_before_it_can_support_candidate_reporting(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = "crates/example/src/lib.rs"
            path = root / file
            path.parent.mkdir(parents=True)
            path.write_text("fn writer() { encode(1); } #[test] fn selected() { writer(); }")
            ref = f"unit:{file}::selected"
            case = dict(id="case", runner="kernel", test="selected")
            mutant = dict(id="omit", file=file, old="encode(1)", new="encode(0)", caught_by=["case"])
            index = limits.sites.Index(root, campaign=dict(cases=[case], mutations=[mutant]))
            snapshot = {"attribution": "current", "targets": {"example/lib": "old"},
                        "execution": {ref: [[file, "fn:writer#0"]]}}
            capture = Mock(root=root)
            capture.key.return_value = "new"
            with patch.object(limits.sites.site_links, "attribution_key", return_value="current"):
                errors = limits.sites.site_links.snapshot_errors(index, snapshot, capture)
            self.assertTrue(any("stale" in error for error in errors))
            with (
                patch.object(limits.sites, "load_toml", return_value=snapshot),
                patch.object(limits.sites.site_links, "attribution_key", return_value="current"),
                patch.object(limits.sites.site_links.execution, "Capture", return_value=capture),
                patch.object(limits, "direct_control_candidates") as join,
                self.assertRaisesRegex(ValueError, "stale"),
            ):
                limits.discover(root, index=index)
            join.assert_not_called()

    def test_unregistered_source_cannot_receive_a_review_checkpoint(self):
        sites = limits.sites
        source = ("crates/example/src/lib.rs", "fn:writer#0")
        with (
            patch.object(sites.coverage, "discover", return_value={"identity": {source: "collection"}}),
            patch.object(sites, "load_toml", return_value={"identity": {}, "standing": {}}),
            patch.object(sites, "load", return_value={"sites": []}),
            patch.object(sites, "validate", return_value=[]),
            self.assertRaisesRegex(ValueError, "unregistered collection candidate"),
        ):
            sites.checked_inventories(Path("."), Mock(), {}, ("identity",))

    def test_source_discovery_requires_a_production_digest(self):
        index = Mock()
        index.item_problem.return_value = None
        index.parsed.return_value.by_locator = {"fn:writer#0": Mock()}
        index.parsed.return_value.digest.return_value = None
        with (
            patch.object(limits.sites.coverage, "_production", return_value=True),
            self.assertRaisesRegex(ValueError, "missing production digest"),
        ):
            limits.review_target(index, "crates/example/src/lib.rs", "fn:writer#0")

    def test_assignment_lifecycle(self):
        self.assertEqual(limits.validate(self.live, self.checked), [])
        with (
            patch.object(limits, "OPEN_WORK", set()),
            self.assertRaisesRegex(ValueError, "no open assignment"),
        ):
            limits.validate(self.live, self.checked)

    def test_source_drift(self):
        self.live["identity/writer"] = limits.Obligation("source", "property", "different")
        self.assertIn("stale", limits.validate(self.live, self.checked)[0])
        self.assertIn("missing", limits.validate(self.live, {})[0])
        self.assertIn("orphan", limits.validate({}, self.checked)[0])

    def test_no_credit_for_relabelling(self):
        for key in ("bogus/writer", "proof/novel.rule/limitations/id", "source/unknown/item"):
            with self.assertRaisesRegex(ValueError, "no open assignment"):
                limits.disposition(key, self.live["identity/writer"])
        with self.assertRaisesRegex(ValueError, "exclusion needs"):
            limits.disposition("excluded/identity/item", limits.Obligation("source", " ", "one"))

    def test_unit_index_cannot_create_units_or_hide_a_new_one(self):
        with patch("derived_units.units", return_value={("matrix", "new")}), \
             patch("unit_index.load", return_value={("matrix", "retired"): {}}), \
             patch("pathlib.Path.is_file", return_value=True):
            rows = list(limits.unit_report(limits.REPO_ROOT))
        self.assertEqual([(r["id"], r["compiled"], r["indexed"]) for r in rows],
                         [("new", True, False), ("retired", False, True)])

    def test_review_uses_unique_suffix_and_every_shared_site(self):
        text = "## Additional review\n| Standing site | Scope |\n| `a`, `b` | independent |"
        ids = {"standing": {"one.a", "two.b"}}
        self.assertEqual([x[1] for x in limits.reviews(text, ids)], ["one.a", "two.b"])
        ids["standing"].add("two.a")
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            list(limits.reviews(text, ids))

    def test_review_requires_distinct_sites_and_substantive_fields(self):
        names = {"identity": {"writer"}, "standing": {"reader"}}
        block = (
            "## Identity\n### `writer`\n- **Scope** finite strings\n"
            "- **Control** swap roles\n- **Limits** digest collisions\n"
        )
        tables = (
            "## Additional review\n| Identity site | Scope |\n| --- | --- |\n"
            "| `writer` | independent framing |\n| Standing site | Scope |\n"
            "| --- | --- |\n| `reader` | lost obligations |"
        )
        self.assertEqual(len(list(limits.reviews(block, names))), 4)
        self.assertEqual([sid for _, sid, _ in limits.reviews(tables, names)], ["writer", "reader"])
        for invalid in (
            block + tables,
            block.replace("Identity", "Unknown"),
            block.replace("swap roles", ""),
            block.replace("Limits", "Other"),
            block.replace("Scope", "Control"),
            tables.replace("independent framing", ""),
            tables.replace("`writer`", "writer"),
            tables.replace("`writer`", "`writer`, `writer`"),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                list(limits.reviews(invalid, names))

    def test_discovery_rejects_an_unchecked_execution_snapshot(self):
        with (
            patch.object(limits.sites, "checked_snapshot", side_effect=ValueError("stale execution")),
            self.assertRaisesRegex(ValueError, "stale execution"),
        ):
            limits.discover(limits.REPO_ROOT)

    def test_discovery_reports_current_bindings(self):
        rows = limits.discover(limits.REPO_ROOT)
        for family in ("identity", "standing", "review", "proof", "operation", "operation_scope", "mutation", "case"):
            self.assertTrue(any(key.startswith(family + "/") for key in rows), family)
        for row in rows.values():
            if isinstance(row.detail, dict) and "property" in row.detail:
                self.assertIn("concern", row.detail)
