"""Integrity checks for the FA-9 review inventory."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import _paths  # noqa: F401
import limitations as limits
from _repo import load_toml


FILE = "crates/example/src/lib.rs"
OTHER = "crates/example/src/other.rs"
SWITCH = {"outcome": "detected", "strength": "switch_hit"}
TEXTUAL = {"outcome": "detected", "strength": "textual"}
PRIMITIVE = "crates/antecedent-core/src/identity.rs"
FRAMING = "identity.canonical_framing_injective"


def identity_site(sid, classes=("set",), **extra):
    return dict(id=sid, file=FILE, item=f"fn:{sid}#0",
                collections=[dict(name=f"c{n}", **{"class": c, "canonical": "", "concern": ""})
                             for n, c in enumerate(classes)], **extra)


def standing_site(sid, action="restore", facets=("trust",), **extra):
    return dict(id=sid, file=FILE, item=f"fn:{sid}#0", action=action, facets=list(facets), **extra)


def build(identity=(), standing=(), *, entered=(), files=(), generated=(), results=None, campaign=(),
          records=(FRAMING,), reached=("set",), problems=(), decisions=None):
    """An evidence fixture: `entered` lists the site ids an executed selector entered."""
    execution = {f"unit:{FILE}::t_{sid}": sorted([[FILE, f"fn:{sid}#0"], *([f, "fn:x#0"] for f in files)])
                 for sid in entered}
    return limits.Evidence(
        index=None, snapshot={"execution": execution},
        inventories={"identity": {"sites": list(identity)}, "standing": {"sites": list(standing)}},
        campaign={"mutations": list(campaign)}, generated=list(generated), results=dict(results or {}),
        records=[{"id": r} for r in records], decisions=decisions,
        correspondence=lambda site: (set(reached), list(problems)))


def primitive_controls():
    mutations = [dict(id=f"primitive.{p}", file=PRIMITIVE, property=p, caught_by=[])
                 for p in ("order", "multiplicity")]
    return mutations, {m["id"]: {"outcome": "detected", "strength": "formal"} for m in mutations}


def omissions(sid, n=2):
    return [dict(id=f"generated.omission.{sid}.{i}", file=FILE, generated="omission",
                 site=f"identity/{sid}", property="omission") for i in range(n)]


def row(detail="property", source=FILE):
    return limits.Obligation(source, detail, "one")


def failed(found):
    return sorted(r["code"] for r in found.reasons)


class DispositionTest(unittest.TestCase):
    def identity(self, **changes):
        campaign, results = primitive_controls()
        generated = omissions("writer")
        results = results | {m["id"]: SWITCH for m in generated}
        args = dict(identity=[identity_site("writer")], entered=["writer"], generated=generated,
                    results=results, campaign=campaign)
        args.update(changes)
        return build(**args)

    def evaluate(self, ctx, key="identity/writer", detail="property"):
        return limits.evaluate(key, row(detail), ctx)

    def test_identity_resolves_only_when_all_four_criteria_hold(self):
        found = self.evaluate(self.identity())
        self.assertEqual((found.state, found.reasons), ("resolved", ()))

    def test_identity_failures_name_exactly_the_failed_criteria(self):
        campaign, results = primitive_controls()
        generated = omissions("writer")
        good = results | {m["id"]: SWITCH for m in generated}
        cases = {
            "a": dict(entered=[]),
            "b": dict(problems=["declared set collection but no set primitive is reached"]),
            "c": dict(results=good | {generated[0]["id"]: TEXTUAL}),
            "c survivor": dict(results=good | {generated[0]["id"]: {"outcome": "undetected"}}),
            "c absent": dict(results={k: v for k, v in good.items() if k != generated[1]["id"]}),
            "d order undetected": dict(results=good | {"primitive.order": {"outcome": "undetected"}}),
            "d multiplicity missing": dict(campaign=campaign[:1]),
            "d record": dict(records=[]),
        }
        for name, change in cases.items():
            with self.subTest(name):
                found = self.evaluate(self.identity(**change))
                self.assertEqual((found.state, found.owners), ("open", ("FA-10",)))
                self.assertEqual(failed(found), [name[0]])
        both = self.evaluate(self.identity(entered=[], records=[]))
        self.assertEqual(failed(both), ["a", "d"])

    def test_primitive_controls_are_owed_only_for_unordered_classes(self):
        ordered = self.identity(reached=("ordered",), campaign=[], records=[])
        self.assertEqual(self.evaluate(ordered).state, "resolved")
        multiset = self.identity(reached=("multiset",), records=[])
        self.assertEqual(failed(self.evaluate(multiset)), ["d"])

    def test_a_site_bound_replaces_open_and_never_resolved(self):
        bound = dict(kind="external", reason="trusted collaborator")
        site = identity_site("writer", bound=bound)
        found = self.evaluate(self.identity(identity=[site], entered=[]))
        self.assertEqual((found.state, found.reason, failed(found)), ("external", bound["reason"], ["a"]))
        assigned = dict(kind="assigned", reason="owed", owner="FA-13")
        found = self.evaluate(self.identity(identity=[identity_site("writer", bound=assigned)], entered=[]))
        self.assertEqual((found.state, found.owners), ("assigned", ("FA-13",)))
        for owner in ("FA-10", "FA-99", None):
            bad = dict(kind="assigned", reason="owed", owner=owner)
            with self.subTest(owner), self.assertRaises(ValueError):
                self.evaluate(self.identity(identity=[identity_site("writer", bound=bad)], entered=[]))

    def standing(self, **changes):
        campaign = [dict(id="restore.control", file=OTHER, property="restoration", caught_by=[]),
                    dict(id="trust.control", file=OTHER, property="stale_authority", caught_by=[])]
        generated = [dict(id="generated.standing.reader.1", file=OTHER, generated="restoration",
                          site="standing/reader", property="premise")]
        results = {"restore.control": TEXTUAL, "trust.control": TEXTUAL, generated[0]["id"]: SWITCH}
        args = dict(standing=[standing_site("reader")], entered=["reader"], generated=generated,
                    results=results, campaign=campaign, files=[OTHER])
        args.update(changes)
        return build(**args)

    def test_standing_resolves_with_entry_mutations_and_matching_controls(self):
        found = self.evaluate(self.standing(), "standing/reader")
        self.assertEqual((found.state, found.reasons), ("resolved", ()))

    def test_standing_failures(self):
        generated = self.standing().generated["standing/reader"]
        cases = {
            "entered": dict(entered=[]),
            "no mutations": dict(generated=[]),
            "weak mutation": dict(results={"restore.control": TEXTUAL, "trust.control": TEXTUAL,
                                           generated[0]["id"]: TEXTUAL}),
            "no restoration control": dict(results={"trust.control": TEXTUAL, generated[0]["id"]: SWITCH}),
            "no trust control": dict(results={"restore.control": TEXTUAL, generated[0]["id"]: SWITCH}),
            "control outside executed code": dict(files=[]),
        }
        codes = {"entered": "entered", "no mutations": "mutations", "weak mutation": "mutations"}
        for name, change in cases.items():
            with self.subTest(name):
                found = self.evaluate(self.standing(**change), "standing/reader")
                self.assertEqual((found.state, found.owners), ("open", ("FA-11",)))
                self.assertIn(codes.get(name, "controls"), failed(found))

    def test_a_missing_standing_mutation_set_is_its_own_reason(self):
        found = self.evaluate(self.standing(generated=[]), "standing/reader")
        self.assertIn("no generated standing mutation", found.reasons[0]["detail"])

    def test_source_rows_inherit_the_state_of_the_registered_site(self):
        ctx = self.identity()
        key = f"source/identity/{FILE}/fn:writer#0"
        self.assertEqual(limits.evaluate(key, row({}), ctx).state, "resolved")
        open_ctx = self.identity(entered=[])
        found = limits.evaluate(key, row({}), open_ctx)
        self.assertEqual((found.state, found.owners, failed(found)), ("open", ("FA-10",), ["a"]))
        unregistered = f"source/identity/{FILE}/fn:other#0"
        found = limits.evaluate(unregistered, row({}), ctx)
        self.assertEqual((found.state, failed(found)), ("open", ["unregistered"]))
        ctx.decisions = {"identity": {"excluded": {FILE: {"fn:other#0": "validation only"}}}}
        self.assertEqual(limits.evaluate(unregistered, row({}), ctx).state, "inapplicable")

    def test_review_is_bounded_by_its_limits_when_the_site_is_resolved(self):
        lines = ["### `writer`", "- **Scope** s", "- **Control** c", "- **Limits** No third-field permutation."]
        found = limits.evaluate("review/identity/writer", row(lines), self.identity())
        self.assertEqual((found.state, found.reason), ("bounded", "No third-field permutation."))
        lines[-1] = "- **Assumptions** Closed vocabulary."
        found = limits.evaluate("review/identity/writer", row(lines), self.identity())
        self.assertEqual(found.reason, "Closed vocabulary.")
        found = limits.evaluate("review/identity/writer", row(lines), self.identity(entered=[]))
        self.assertEqual((found.state, failed(found)), ("open", ["a"]))

    def test_collection_concern_is_open_until_it_is_bounded(self):
        key = "collection/writer/c0"
        found = limits.evaluate(key, row("unsorted tail"), self.identity())
        self.assertEqual((found.state, found.owners, failed(found)), ("open", ("FA-10",), ["concern"]))
        for bound, state in ((dict(kind="bounded", reason="finite"), "bounded"),
                             (dict(kind="assigned", reason="owed", owner="FA-14"), "assigned")):
            site = identity_site("writer")
            site["collections"][0]["bound"] = bound
            found = limits.evaluate(key, row("unsorted tail"), self.identity(identity=[site]))
            self.assertEqual(found.state, state)
        site["collections"][0]["bound"] = dict(kind="assigned", reason="owed", owner="FA-12")
        with self.assertRaisesRegex(ValueError, "FA-12"):
            limits.evaluate(key, row("unsorted tail"), self.identity(identity=[site]))

    def test_cases_and_mutations_follow_current_results(self):
        results = {"base": {"outcome": "passed"}, "broken": {"outcome": "failed"},
                   "caught": SWITCH, "weak": TEXTUAL, "survivor": {"outcome": "undetected"},
                   "pending": {"outcome": "unexecuted"}}
        ctx = build(results=results)

        def got(key):
            return limits.evaluate(key, row(), ctx)

        self.assertEqual(got("case/base").state, "resolved")
        self.assertEqual(failed(got("case/broken")), ["baseline"])
        self.assertEqual(failed(got("case/absent")), ["stale"])
        self.assertIn("not executed at current sources", got("case/absent").reasons[0]["detail"])
        caught = got("mutation/caught")
        self.assertEqual((caught.state, caught.strength), ("resolved", "switch_hit"))
        self.assertEqual(got("mutation/weak").strength, "textual")
        survivor = got("mutation/survivor")
        self.assertEqual((survivor.state, survivor.owners, failed(survivor)), ("open", ("FA-12",), ["survivor"]))
        self.assertEqual(failed(got("mutation/pending")), ["unexecuted"])
        self.assertEqual(failed(got("mutation/absent")), ["stale"])

    def test_the_checkpoint_binds_state_and_reasons(self):
        live = limits.Live({"identity/writer": row(), "mutation/m": row()})
        def context(entered, outcome):
            ctx = self.identity(entered=entered)
            ctx.results["m"] = outcome
            return ctx

        live.context = context(["writer"], SWITCH)
        before = limits.checkpoint(live)
        live.context = context(["writer"], TEXTUAL)
        self.assertNotEqual(before["mutation"], limits.checkpoint(live)["mutation"])
        self.assertEqual(before["identity"], limits.checkpoint(live)["identity"])
        live.context = context([], SWITCH)
        self.assertNotEqual(before["identity"], limits.checkpoint(live)["identity"])
        self.assertEqual(before["mutation"], limits.checkpoint(live)["mutation"])

    def test_summary_counts_owners_states_and_open_reasons(self):
        live = limits.Live({"identity/writer": row(), "mutation/m": row(), "mutation/n": row()})
        live.context = self.identity(entered=[])
        live.context.results.update({"m": SWITCH, "n": {"outcome": "undetected"}})
        report = limits.summary(live)
        self.assertEqual(report["by_state"], {"open": 2, "resolved": 1})
        self.assertEqual(report["by_owner"]["FA-10"], {"open": 1})
        self.assertEqual(dict(report["top_open_reasons"]), {"identity/a": 1, "mutation/survivor": 1})


class StructuredLimitationTest(unittest.TestCase):
    def test_bounds_accept_each_kind_and_reject_the_rest(self):
        entries = limits.limitation_entries
        reserved = limits.EVIDENCE_OWNERS
        for bound in (dict(kind="bounded", reason="r"), dict(kind="external", reason="r"),
                      dict(kind="assigned", reason="r", owner="FA-14")):
            self.assertEqual(entries.bound_problems(bound, limits.OPEN_WORK, reserved), [])
        bad = [dict(kind="waived", reason="r"), dict(kind="bounded", reason=" "), dict(kind="bounded"),
               dict(kind="assigned", reason="r"), dict(kind="assigned", reason="r", owner="FA-99"),
               dict(kind="assigned", reason="r", owner="FA-10"), dict(kind="assigned", reason="r", owner="FA-12"),
               dict(kind="bounded", reason="r", owner="FA-14"), dict(kind="bounded", reason="r", extra=1), "text"]
        for bound in bad:
            with self.subTest(bound):
                self.assertTrue(entries.bound_problems(bound, limits.OPEN_WORK, reserved))
        closed = {"FA-10"}
        self.assertTrue(entries.bound_problems(dict(kind="assigned", reason="r", owner="FA-14"), closed))

    def test_the_inventory_rejects_an_invalid_bound(self):
        self.assertEqual(limits.sites.bound_errors("site", dict(kind="bounded", reason="finite")), [])
        for bound in (dict(kind="waived", reason="r"), dict(kind="bounded", reason=""),
                      dict(kind="assigned", reason="r", owner="FA-10")):
            self.assertTrue(limits.sites.bound_errors("site", bound), bound)

    def test_both_limitation_forms_have_one_text(self):
        entries = limits.limitation_entries
        structured = dict(text="finite fixtures", disposition="bounded")
        self.assertEqual(entries.text(structured), entries.text("finite fixtures"))
        self.assertEqual(entries.entry_problems(structured), [])
        self.assertEqual(entries.entry_problems("finite fixtures"), [])
        for bad in ("", " ", dict(text="x", disposition="waived"), dict(text="x", disposition="assigned"),
                    dict(text="", disposition="bounded"), dict(text="x"),
                    dict(text="x", disposition="bounded", owner="FA-14"), 3):
            self.assertTrue(entries.entry_problems(bad), bad)
        self.assertTrue(entries.entry_problems(dict(text="x", disposition="assigned", owner="FA-99"),
                                               limits.OPEN_WORK))

    def test_structured_proof_limitations_carry_their_disposition(self):
        key = "proof/identity.combine/limitations/abc"
        text = "finite fixtures"
        self.assertEqual(limits.disposition(key, row(text)), ("assigned", ["FA-10"]))
        self.assertEqual(limits.disposition(key, row(dict(text=text, disposition="bounded"))), ("bounded", text))
        self.assertEqual(limits.disposition(key, row(dict(text=text, disposition="external"))), ("external", text))
        self.assertEqual(limits.disposition(key, row(dict(text=text, disposition="assigned", owner="FA-14"))),
                         ("assigned", ["FA-14"]))
        with self.assertRaisesRegex(ValueError, "not open work"):
            limits.disposition(key, row(dict(text=text, disposition="assigned", owner="FA-99")))

    def test_structured_operation_limitations_keep_their_row_identifier(self):
        import operation_records

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "impl.rs").write_text("fn combine() {}", encoding="utf-8")
            (root / "test.py").write_text("def selected(): assert 1 == 1", encoding="utf-8")
            record = {"id": "identity.combine", "operations": ["combine"], "checks": []}
            index = limits.sites.Index(root, records={"records": [record]})
            text = "finite fixtures"

            def keys(entry):
                op = dict(id="combine", file="impl.rs", item="fn:combine#0", implementation={},
                          limitations=[entry], tests=["python:test.py::selected"])
                op["justification"] = operation_records.record_justification(index.records, op)
                [(key, detail, _)] = limits.operation_obligations(index, [op], {"identity.combine": "one"})
                return key, detail

            plain, detail = keys(text)
            structured, found = keys(dict(text=text, disposition="external"))
            self.assertEqual(plain, structured)
            self.assertEqual(limits.disposition(plain, limits.Obligation("s", detail, "b"))[0], "assigned")
            self.assertEqual(limits.disposition(structured, limits.Obligation("s", found, "b")), ("external", text))
            with self.assertRaisesRegex(ValueError, "disposition"):
                keys(dict(text=text, disposition="waived"))


class LimitationsTest(unittest.TestCase):
    def setUp(self):
        self.live = limits.Live({"identity/writer": limits.Obligation("source", "property", "one")})
        self.live.context = build([identity_site("writer")], entered=["writer"])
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
            target.write_text('mod common; #[test] fn selected() { common::check(); }', encoding="utf-8")
            helper.write_text('pub fn check() { assert_eq!(include_str!("expected.txt"), "ok"); }', encoding="utf-8")
            fixture.write_text("ok", encoding="utf-8")
            unrelated.write_text("fn unused() {}", encoding="utf-8")
            case = {"id": "case", "runner": "rust", "test": "selected"}

            def binding():
                paths, selection = limits.campaign_inputs(root, case)
                self.assertIsNone(selection)
                self.assertEqual(set(paths), {target, helper, fixture})
                return [(p.relative_to(root), hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths]

            with patch.object(adversarial, "_case_files", return_value=(target,)):
                original = binding()
                unrelated.write_text("fn changed() {}", encoding="utf-8")
                self.assertEqual(original, binding())
                helper.write_text('pub fn check() { let _ = include_str!("expected.txt"); }', encoding="utf-8")
                changed_helper = binding()
                self.assertNotEqual(original, changed_helper)
                fixture.write_text("changed", encoding="utf-8")
                self.assertNotEqual(changed_helper, binding())

    def test_a_path_module_generator_is_bound_to_the_campaign_case(self):
        import adversarial

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            tests = root / "assurance/adversarial/tests"
            tests.mkdir(parents=True)
            generator = root / "crates/example/examples/acceptance.rs"
            generator.parent.mkdir(parents=True)
            target = tests / "replay.rs"
            target.write_text(
                '#[path = "../../../crates/example/examples/acceptance.rs"]\nmod acceptance;\n'
                "#[test] fn replay() { acceptance::run(); }",
                encoding="utf-8",
            )
            generator.write_text("pub fn run() {}", encoding="utf-8")
            case = {"id": "case", "runner": "rust", "test": "replay"}
            with patch.object(adversarial, "_case_files", return_value=(target,)):
                paths, selection = limits.campaign_inputs(root, case)
            self.assertIsNone(selection)
            self.assertIn(generator, paths)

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
            path.write_text("fn combine() {}", encoding="utf-8")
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
            (root / "impl.rs").write_text("fn combine() {}", encoding="utf-8")
            (root / "test.py").write_text("def selected(): assert 1 == 1", encoding="utf-8")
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
            (root / "test.py").write_text("def selected(): assert 1 != 1", encoding="utf-8")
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
                    (root / filename).write_text(text, encoding="utf-8")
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
                path.write_text(source, encoding="utf-8")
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
                path.write_text(source, encoding="utf-8")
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
            (package / "Cargo.toml").write_text('[package]\nname = "real"\n[features]\ndevelopment = []\n', encoding="utf-8")
            adapter = src / "lib.rs"
            adapter.write_text("#[test] fn selected() { check(); }", encoding="utf-8")
            helper = src / "compare.rs"
            helper.write_text('fn check() { assert_eq!(a,b,"coordinates: role"); }', encoding="utf-8")
            other = root / "crates/other/src"
            other.mkdir(parents=True)
            (other / "lib.rs").write_text(helper.read_text(encoding="utf-8"), encoding="utf-8")
            case = dict(id="case", runner="kernel", test="selected", assertion="coordinates:")
            files, selection = limits.campaign_inputs(root, case)
            self.assertEqual(set(files), {adapter, helper})
            self.assertEqual(selection, (("real", None, ""), ["--features", "development"]))
            manifest = package / "Cargo.toml"
            manifest.write_text(manifest.read_text(encoding="utf-8") + '[dev-dependencies]\nother = { path = "../other" }\n', encoding="utf-8")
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
                            "#[test] fn selected() { first(); second(); }", encoding="utf-8")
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
            path.write_text(original + " #[test] fn selected() { outer(); }", encoding="utf-8")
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
                path.write_text(text, encoding="utf-8")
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
            path.write_text("fn writer() { encode(1); } #[test] fn selected() { writer(); }", encoding="utf-8")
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
                limits.disposition(key, self.live["identity/writer"], self.live.context)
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
