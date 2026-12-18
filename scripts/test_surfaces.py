"""Surface elements are derived from code; their standing follows their records."""


import contextlib
import hashlib
import io
import json
import re
import unittest
from pathlib import Path
from unittest import mock

import _paths  # noqa: F401
import adversarial
import carry_spans
import surfaces
from _repo import REPO_ROOT, load_toml


def surface(sid, kind, units=(("matrix", "A/Dag/explicit/Frequentist/none"),), names=()):
    return surfaces.Surface(id=sid, kind=kind, crate="antecedent", units=frozenset(units),
                            names=frozenset(names))


def span(origin, sid):
    """A carry span from `origin` to the fake current fingerprint of `sid` (fuzz)."""
    return carry_spans.make_span("judgment", origin, fake(sid, "fuzz"), "r", "a")


def fake(sid, evidence):
    return hashlib.sha256(f"{sid}:{evidence}:now".encode()).hexdigest()


class FakeFingerprints:
    def __init__(self, root):
        pass

    def of(self, item, evidence):
        return fake(item.id, evidence)


class StandingTest(unittest.TestCase):
    def standing(self, records, items):
        with mock.patch.object(surfaces, "Fingerprints", FakeFingerprints):
            return surfaces.standing(REPO_ROOT, items, records)

    def test_a_surface_no_unit_reaches_owes_nothing(self):
        self.assertEqual(self.standing({"record": [], "reason": []},
                                       [surface("format:x", "format", units=())]), {})

    def test_records_reasons_and_carries_decide_each_kind_of_evidence(self):
        item = surface("entry:a::B::c", "entry")
        cases = {
            "owed": ({"record": [], "reason": []}, "owed"),
            "current": ({"record": [{"surface": item.id, "evidence": "fuzz",
                                     "fingerprint": fake(item.id, "fuzz")}],
                         "reason": []}, "current"),
            "flagged": ({"record": [{"surface": item.id, "evidence": "fuzz", "fingerprint": "old"}],
                         "reason": []}, "flagged"),
            "carried": ({"record": [{"surface": item.id, "evidence": "fuzz", "fingerprint": "f" * 64,
                                     "carry": span("f" * 64, item.id)}],
                         "reason": []}, "current"),
            "carried to an older fingerprint": (
                {"record": [{"surface": item.id, "evidence": "fuzz", "fingerprint": "f" * 64,
                             "carry": span("f" * 64, "other")}], "reason": []}, "flagged"),
            "carried from another earn": (
                {"record": [{"surface": item.id, "evidence": "fuzz", "fingerprint": "e" * 64,
                             "carry": span("f" * 64, item.id)}], "reason": []}, "flagged"),
            "reason": ({"record": [],
                        "reason": [{"surface": item.id, "evidence": "fuzz", "reason": "r",
                                    "author": "a"}]}, "reason"),
        }
        for name, (records, expected) in cases.items():
            with self.subTest(name):
                state = self.standing(records, [item])[item.id]
                self.assertEqual(state["fuzz"], expected)
                self.assertEqual(state["adversarial"], "owed")

    def test_current_and_carried_records_cannot_omit_a_marked_catcher(self):
        item = surface("entry:a::B::c", "entry")
        item.mutations = ["m"]
        campaign = {"cases": [{"id": "ordinary", "runner": "rust"},
                              {"id": "marked", "runner": "kernel", "assertion": "property"}],
                    "mutations": [{"id": "m", "caught_by": ["ordinary", "marked"]}]}
        def state(detected, *, fingerprint=None, carry=None):
            record = {"surface": item.id, "evidence": "adversarial",
                      "fingerprint": fingerprint or fake(item.id, "adversarial"),
                      "ran": json.dumps({"detected_by": {"m": detected}})}
            if carry:
                record["carry"] = carry
            with mock.patch.object(adversarial, "load", return_value=campaign):
                return self.standing({"record": [record], "reason": []}, [item])[item.id]["adversarial"]
        self.assertEqual(state(["ordinary"]), "flagged")
        self.assertEqual(state(["marked"]), "current")
        self.assertEqual(state(["marked", "marked"]), "flagged")
        self.assertEqual(state(["marked", "unrelated"]), "flagged")
        old = "a" * 64
        current = fake(item.id, "adversarial")
        carry = carry_spans.make_span("judgment", old, current, "r", "a")
        self.assertEqual(state(["ordinary"], fingerprint=old, carry=carry), "flagged")
        self.assertEqual(state(["marked"], fingerprint=old, carry=carry), "current")

    def test_the_build_refuses_what_is_owed_or_flagged_only(self):
        self.assertEqual(surfaces.missing({"fuzz": "owed", "adversarial": "flagged"}),
                         ["fuzz owed", "adversarial flagged"])
        self.assertEqual(surfaces.missing({"fuzz": "current", "adversarial": "reason"}), [])


class RenderTest(unittest.TestCase):
    def test_units_reached_by_unearned_entries_are_grouped_and_sorted(self):
        unit_a = ("matrix", "A/Dag/explicit/Frequentist/none")
        unit_b = ("capability", "b.unit")
        items = [
            surface("entry:x::Y::run", "entry", units=(unit_a, unit_b)),
            surface("entry:x::Y::go", "entry", units=(unit_a,)),
            surface("entry:x::Z::done", "entry", units=(unit_b,)),
            surface("format:k_v1", "format", units=(unit_a,)),
            surface("format:earned_v1", "format", units=(unit_a,)),
        ]
        states = {
            "entry:x::Y::run": {"fuzz": "owed", "adversarial": "owed"},
            "entry:x::Y::go": {"fuzz": "flagged", "adversarial": "current"},
            "entry:x::Z::done": {"fuzz": "current", "adversarial": "reason"},
            "format:k_v1": {"fuzz": "owed", "adversarial": "current"},
            "format:earned_v1": {"fuzz": "current", "adversarial": "current"},
        }
        formats = surfaces.render_formats(items, states)
        text = surfaces.render_entries(items, states)
        self.assertIn('FormatStanding { kind: "k_v1", surface: "format:k_v1", '
                      'missing: &["surface format:k_v1: fuzz owed"] }', formats)
        self.assertNotIn("earned_v1", formats)
        self.assertNotIn("FormatStanding", text)
        self.assertNotIn("UnitEntries {", formats)
        rows = re.findall(r'UnitEntries \{ unit: "([^"]+)", group: (\d+) \}', text)
        self.assertEqual([unit for unit, _ in rows], sorted(unit for unit, _ in rows))
        groups = dict(rows)
        self.assertEqual(set(groups), {"capability:b.unit", "matrix:A/Dag/explicit/Frequentist/none"})
        messages = re.findall(r'^    "(surface records [^"]+)",$', text, re.M)
        self.assertIn("entry:x::Y::go, entry:x::Y::run", messages[int(groups["matrix:A/Dag/explicit/Frequentist/none"])])
        self.assertNotIn("Z::done", text)


class StandingFilesTest(unittest.TestCase):
    def test_the_standing_is_two_files_written_only_when_their_content_changes(self):
        import tempfile

        unit = ("capability", "b.unit")
        items = [surface("entry:x::Y::run", "entry", units=(unit,)),
                 surface("format:k_v1", "format", units=(unit,))]
        states = {"entry:x::Y::run": {"fuzz": "owed", "adversarial": "current"},
                  "format:k_v1": {"fuzz": "owed", "adversarial": "current"}}
        self.assertNotEqual(surfaces.FORMATS_RS, surfaces.ENTRIES_RS)
        self.assertEqual(surfaces.FORMATS_RS.parts[:2], ("crates", "antecedent-io-core"))
        self.assertEqual(surfaces.ENTRIES_RS.parts[:2], ("crates", "antecedent"))
        formats = surfaces.render_formats(items, states)
        entries = surfaces.render_entries(items, states)
        self.assertEqual(formats, surfaces.render_formats(items, states))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for path, text in ((surfaces.FORMATS_RS, formats), (surfaces.ENTRIES_RS, entries)):
                self.assertTrue(surfaces._compare_or_write(root, path, text, True))
            before = (root / surfaces.FORMATS_RS).stat().st_mtime_ns
            # A refresh that changes no format row leaves the formats file untouched.
            moved = {**states, "entry:x::Y::run": {"fuzz": "current", "adversarial": "current"}}
            self.assertEqual(surfaces.render_formats(items, moved), formats)
            self.assertNotEqual(surfaces.render_entries(items, moved), entries)
            for path, text in ((surfaces.FORMATS_RS, surfaces.render_formats(items, moved)),
                               (surfaces.ENTRIES_RS, surfaces.render_entries(items, moved))):
                self.assertTrue(surfaces._compare_or_write(root, path, text, True))
            self.assertEqual((root / surfaces.FORMATS_RS).stat().st_mtime_ns, before)
            self.assertEqual((root / surfaces.FORMATS_RS).read_text(encoding="utf-8"), formats)


class AttachTest(unittest.TestCase):
    def test_an_entry_needs_its_function_and_owner_and_a_module_its_path(self):
        entry = surface("entry:antecedent::Study::run", "entry", names=("run", "Study"))
        self.assertTrue(surfaces._calls("let r = Study::new().run(&ctx);", entry))
        self.assertFalse(surfaces._calls("fn run() {}", entry))
        boundary = surface("boundary:antecedent_contract::claim", "boundary",
                           names=("antecedent_contract::claim::", "relay_status_change"))
        self.assertTrue(surfaces._calls("use antecedent_contract::claim::X;", boundary))
        self.assertTrue(surfaces._calls("relay_status_change(a, b)", boundary))
        self.assertFalse(surfaces._calls("claim(a)", boundary))
        fmt = surface("format:design_ranking_v1", "format", names=("design_ranking_v1",))
        self.assertTrue(surfaces._calls('kind == "design_ranking_v1"', fmt))
        self.assertFalse(surfaces._calls("design_ranking_v1_reader", fmt))


class DirectAttachmentTest(unittest.TestCase):
    def test_an_entry_is_credited_only_by_a_source_that_calls_it(self):
        entry = surface("entry:a::Fit::run", "entry", names=("Fit", "run"))
        entry.files = ["crates/a/src/fit.rs"]
        self.assertTrue(surfaces.exercises(REPO_ROOT, "Fit::new().run(&data)", entry, set()))
        self.assertFalse(surfaces.exercises(REPO_ROOT, "let t = TabularData::new(cols);", entry,
                                            {REPO_ROOT / "crates/a/src/fit.rs"}))

    def test_a_boundary_is_credited_only_through_its_own_files(self):
        boundary = surface("boundary:x::private_step", "boundary",
                           names=("x::private_step::", "run_private_step_now"))
        boundary.files = ["crates/x/src/private_step.rs"]
        own = REPO_ROOT / "crates/x/src/private_step.rs"
        caller = REPO_ROOT / "crates/x/src/public_api.rs"
        self.assertTrue(surfaces.exercises(REPO_ROOT, "step_type()", boundary, {own}))
        self.assertFalse(surfaces.exercises(REPO_ROOT, "public_api_call()", boundary, {caller}),
                         "a file that calls the boundary does not credit it")

    def test_a_mutation_attaches_only_to_the_surfaces_whose_own_code_it_is_in(self):
        entry = surface("entry:a::Fit::run", "entry", names=("Fit", "run"))
        entry.files = ["crates/a/src/fit.rs"]
        other = surface("entry:a::Other::run", "entry", names=("Other", "run"))
        other.files = ["crates/a/src/other.rs"]
        campaign = {"cases": [{"id": "c", "runner": "rust", "test": "t"}],
                    "mutations": [{"id": "m", "file": "crates/a/src/fit.rs", "caught_by": ["c"]}]}
        with mock.patch.object(surfaces, "fuzz_targets", return_value={}), \
                mock.patch.object(surfaces, "case_text", return_value="Other::new().run()"):
            surfaces.attach(REPO_ROOT, [entry, other], campaign)
        self.assertEqual((entry.mutations, entry.cases), (["m"], []))
        self.assertEqual((other.mutations, other.cases), ([], ["c"]),
                         "the case that catches m does not carry m to the surface it probes")


class BindingTest(unittest.TestCase):
    def test_a_record_binds_its_own_code_and_evidence_sources_only(self):
        prints = surfaces.Fingerprints(REPO_ROOT)
        item = surface("boundary:antecedent-io-core", "boundary")
        item.files = ["crates/antecedent-io-core/src/distribution_artifact.rs"]
        item.fuzz = ["artifact_reader"]
        fuzz = prints.parts(item, "fuzz")
        self.assertEqual(set(fuzz["code"]), set(item.files))
        self.assertEqual(set(fuzz["sources"]), {"assurance/fuzz/fuzz_targets/artifact_reader.rs"})
        self.assertNotIn("crates", fuzz)
        estimator = REPO_ROOT / "crates/antecedent-estimate/src/aipw.rs"
        with mock.patch.object(prints, "digest",
                               side_effect=lambda path, root: "changed" if path == estimator else "same"):
            changed = prints.of(item, "fuzz")
        with mock.patch.object(prints, "digest", side_effect=lambda path, root: "same"):
            self.assertEqual(prints.of(item, "fuzz"), changed, "an estimator change flags nothing")
            own = REPO_ROOT / item.files[0]
        with mock.patch.object(prints, "digest",
                               side_effect=lambda path, root: "changed" if path == own else "same"):
            self.assertNotEqual(prints.of(item, "fuzz"), changed, "its own file flags it")


class PublicationTest(unittest.TestCase):
    def test_a_route_publishing_a_new_type_makes_it_a_result_type(self):
        import publications

        types = publications.publication_types(REPO_ROOT, public_only=True)
        # A compiled family publishes its result through `publication.finish(..)`.
        self.assertIn("VectorTreatment", types)
        self.assertIn("VectorTreatmentFit", types["VectorTreatment"])
        self.assertNotIn("TabularData", types)
        self.assertEqual(publications.result_words("Result<impl Clone, Self::Item> "), set())

    def test_the_bypass_audit_seed_holds_what_routes_publish(self):
        import gate_compiled_path

        manifest = load_toml(REPO_ROOT / surfaces.COMPILED_PATH)
        seed = gate_compiled_path.derived_result_seed(
            REPO_ROOT, manifest, gate_compiled_path.Snapshots(REPO_ROOT))
        self.assertTrue({"VectorTreatment", "StudyResult", "EffectEstimate"} <= seed)
        self.assertFalse({"TabularData", "SemanticDigest"} & seed)


class DerivedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.surfaces = surfaces.derive(REPO_ROOT)

    def test_every_kind_is_derived_and_ids_are_unique(self):
        ids = [item.id for item in self.surfaces]
        self.assertEqual(len(ids), len(set(ids)))
        for kind in surfaces.KINDS:
            self.assertTrue(any(item.kind == kind and item.units for item in self.surfaces), kind)

    def test_the_study_path_reaches_the_matrix_and_every_mutation_its_boundary(self):
        study = next(item for item in self.surfaces
                     if "antecedent::PreparedStudy::estimate" in item.members)
        self.assertTrue(any(kind == "matrix" for kind, _ in study.units))
        campaign = load_toml(REPO_ROOT / surfaces.CAMPAIGN)
        attached = {m for item in self.surfaces for m in item.mutations}
        self.assertEqual(attached, {m["id"] for m in campaign["mutations"]})
        on_boundary = {m for item in self.surfaces if item.kind == "boundary" for m in item.mutations}
        for mutation in campaign["mutations"]:
            if surfaces.refuses(surfaces.production_text(REPO_ROOT / mutation["file"])):
                self.assertIn(mutation["id"], on_boundary)

    def test_a_boundary_refuses_and_an_identity_module_is_not_one(self):
        self.assertTrue(surfaces.refuses("fn f(x: u8) -> Option<u8> { if x == 0 { return None; } Some(x) }"))
        self.assertTrue(surfaces.refuses("Err(CausalError::Compile { message })"))
        self.assertFalse(surfaces.refuses("fn digest(w: &mut Writer, v: &[u8]) { w.frame(v); }"))
        for item in self.surfaces:
            if item.kind == "boundary":
                text = "".join(surfaces.production_text(REPO_ROOT / f) for f in item.files)
                self.assertTrue(surfaces.refuses(text), item.id)

    def test_entry_surfaces_are_the_distinct_lowered_route_sets(self):
        entries = [item for item in self.surfaces if item.kind == "entry"]
        compiled = [item for item in entries if not item.standalone]
        keys = [tuple(item.lowers_to) for item in compiled]
        self.assertEqual(len(keys), len(set(keys)))
        members = [member for item in entries for member in item.members]
        self.assertEqual(len(members), len(set(members)), "an entry point is in one entry surface")
        for item in compiled:
            self.assertEqual(item.id, surfaces.entry_id(item.lowers_to))

    def test_one_boundary_per_crate_and_a_low_crate_reaches_fewer_units(self):
        bounds = {item.crate: item for item in self.surfaces if item.kind == "boundary"}
        self.assertEqual(sorted(item.id for item in bounds.values()),
                         sorted(f"boundary:{crate}" for crate in bounds))
        self.assertLess(len(bounds["antecedent-core"].units), len(bounds["antecedent"].units))

    def test_every_audited_entry_point_reaches_a_unit_or_owes_its_own_standing(self):
        for item in self.surfaces:
            if item.kind == "entry":
                self.assertTrue(item.in_closure, item.id)
                if item.standalone:
                    self.assertTrue(item.reason, item.id)
                    self.assertEqual(item.members, [item.id.removeprefix("entry:")])
                    self.assertEqual(item.lowers_to, [])

    def test_every_format_reaches_a_unit_or_states_why_not(self):
        for item in self.surfaces:
            if item.kind == "format":
                self.assertTrue(item.units or item.reason, item.id)

    def test_the_committed_files_are_what_the_generator_writes(self):
        self.assertEqual(surfaces.generate(REPO_ROOT, write=False), 0)


class GroupingTest(unittest.TestCase):
    def test_standalone_entry_points_owe_individual_standing(self):
        first = surfaces.Surface("entry:kernel::first", "entry", "kernel", standalone=True)
        second = surfaces.Surface("entry:kernel::second", "entry", "kernel", standalone=True)
        grouped = surfaces.group_entries([first, second])
        self.assertEqual([item.id for item in grouped], [first.id, second.id])
        self.assertTrue(all(item.in_closure for item in grouped))
        self.assertEqual([item.members for item in grouped], [["kernel::first"], ["kernel::second"]])

    def test_entry_points_with_one_lowered_set_form_one_surface(self):
        def point(path, lowers_to, crate="antecedent", fuzz=()):
            item = surface(f"entry:{path}", "entry", units=(("capability", r) for r in lowers_to))
            item.lowers_to, item.crate, item.fuzz = list(lowers_to), crate, list(fuzz)
            return item

        grouped = surfaces.group_entries([
            point("antecedent::A::run", ["R1", "R2"], fuzz=["t1"]),
            point("python/antecedent/a.py::run", ["R2", "R1"], crate="antecedent-py", fuzz=["t2"]),
            point("antecedent::B::run", ["R3"]),
        ])
        by_id = {item.id: item for item in grouped}
        self.assertEqual(set(by_id), {surfaces.entry_id(["R1", "R2"]), "entry:R3"})
        pair = by_id[surfaces.entry_id(["R1", "R2"])]
        self.assertEqual(pair.members, ["antecedent::A::run", "python/antecedent/a.py::run"])
        self.assertEqual((pair.fuzz, pair.crates), (["t1", "t2"], ["antecedent", "antecedent-py"]))
        self.assertEqual(surfaces.entry_id(["R1", "R2"]), surfaces.entry_id(["R1", "R2"]))
        self.assertTrue(surfaces.entry_id(["R1", "R2"]).startswith("entry:R1+1~"))

    def test_a_boundary_reaches_the_units_living_in_its_crate_or_below(self):
        graph = {"low": {"dir": "crates/low", "deps": set(), "dev": set()},
                 "mid": {"dir": "crates/mid", "deps": {"low"}, "dev": set()},
                 "side": {"dir": "crates/side", "deps": set(), "dev": set()}}
        located = {("u", "low"): frozenset({"antecedent", "low"}),
                   ("u", "mid"): frozenset({"antecedent", "mid"}),
                   ("u", "side"): frozenset({"antecedent", "side"})}
        modules = [surface(f"boundary:{crate}::m", "boundary", units=()) for crate in graph]
        for module, crate in zip(modules, graph, strict=False):
            module.crate, module.mutations = crate, [f"m_{crate}"]
        with mock.patch("evidence_fingerprint.load_metadata", return_value={}), \
                mock.patch("evidence_fingerprint.workspace_graph", return_value=graph), \
                mock.patch.object(surfaces, "unit_crates", return_value=located):
            bounds = {item.id: item for item in surfaces.group_boundaries(REPO_ROOT, modules)}
        self.assertEqual({sid: sorted(u[1] for u in item.units) for sid, item in bounds.items()},
                         {"boundary:low": ["low"], "boundary:mid": ["low", "mid"],
                          "boundary:side": ["side"]})
        self.assertEqual(bounds["boundary:mid"].members, ["mid::m"])


def earnable(sid, fuzz=(), cases=(), mutations=()):
    item = surface(sid, "entry")
    item.fuzz, item.cases, item.mutations = list(fuzz), list(cases), list(mutations)
    return item


class EarnTest(unittest.TestCase):
    """`earn` runs each fuzz target and each mutation once, however many surfaces share it, and
    writes the records file once; a failure withholds only the surfaces that depend on it."""

    ITEMS = [earnable("entry:s1", fuzz=["t1", "t2"], cases=["a"], mutations=["m1"]),
             earnable("entry:s2", fuzz=["t2", "t3"], cases=["a", "b"], mutations=["m1", "m2"]),
             earnable("entry:s3", fuzz=["t1"], cases=["b"], mutations=["m2", "m3"]),
             earnable("entry:s4", fuzz=[], cases=[])]

    def earn(self, ids, evidence, fuzz_failures=(), campaign=None, heads=("head", "head"),
             states=None, **kwargs):
        self.built, self.fuzzed, self.campaigns, self.writes = [], [], [], []
        head_values = iter(heads)

        def run_target(root, target, seconds, log):
            self.fuzzed.append(target)
            return target not in fuzz_failures

        def run_campaign(root, campaign_, cases, mutations, **kw):
            self.campaigns.append((cases, mutations))
            return campaign

        patches = [
            mock.patch.object(surfaces, "derive", return_value=list(self.ITEMS)),
            mock.patch.object(surfaces, "Fingerprints", FakeFingerprints),
            mock.patch.object(surfaces, "_clean_head", side_effect=lambda root: next(head_values)),
            mock.patch.object(surfaces, "_build_fuzz", side_effect=lambda root, targets: self.built.append((root, targets)) or True),
            mock.patch.object(surfaces, "_run_fuzz_target", side_effect=run_target),
            mock.patch.object(surfaces, "_write_records", side_effect=lambda root, rows: self.writes.append(rows)),
            mock.patch.object(adversarial, "run_campaign", side_effect=run_campaign),
            mock.patch.object(surfaces, "standing", return_value=states or {}),
            mock.patch.dict(surfaces.os.environ, {"CI": ""}),
        ]
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            return surfaces.earn(REPO_ROOT, ids, evidence, 5, jobs=3, **kwargs)

    def recorded(self):
        return [(row["surface"], row["evidence"]) for rows in self.writes for row in rows]

    def test_each_fuzz_target_runs_once_and_a_failed_target_withholds_its_surfaces(self):
        status = self.earn(["entry:s1", "entry:s2", "entry:s3"], ["fuzz"], fuzz_failures={"t3"})
        self.assertEqual(self.built, [(REPO_ROOT, ["t1", "t2", "t3"])])
        self.assertEqual(sorted(self.fuzzed), ["t1", "t2", "t3"])
        self.assertEqual(len(self.writes), 1)
        self.assertEqual(self.recorded(), [("entry:s1", "fuzz"), ("entry:s3", "fuzz")])
        row = self.writes[0][0]
        self.assertEqual(row["fingerprint"], fake("entry:s1", "fuzz"))
        self.assertEqual(row["commit"], "head")
        self.assertEqual(row["ran"], '{"outcome": "no crash", "seconds": 5, "targets": ["t1", "t2"]}')
        self.assertEqual(status, 1)

    def test_each_mutation_runs_once_and_an_undetected_one_withholds_its_surfaces(self):
        outcomes = {"a": "passed", "b": "passed"}
        results = {"m1": ("detected", ["a"]), "m2": ("detected", ["b"]), "m3": ("undetected", [])}
        status = self.earn(["entry:s1", "entry:s2", "entry:s3"], ["adversarial"],
                           campaign=(outcomes, results))
        self.assertEqual(self.campaigns, [({"a", "b"}, {"m1", "m2", "m3"})])
        self.assertEqual(len(self.writes), 1)
        self.assertEqual(self.recorded(), [("entry:s1", "adversarial"), ("entry:s2", "adversarial")])
        self.assertEqual(self.writes[0][1]["ran"],
                         '{"cases": ["a", "b"], "detected_by": {"m1": ["a"], "m2": ["b"]}}')
        self.assertEqual(status, 1)

    def test_all_earns_every_owed_or_flagged_surface_of_each_kind_in_one_write(self):
        states = {"entry:s1": {"fuzz": "owed", "adversarial": "current"},
                  "entry:s2": {"fuzz": "flagged", "adversarial": "reason"},
                  "entry:s3": {"fuzz": "current", "adversarial": "owed"}}
        outcomes = {"a": "passed", "b": "passed"}
        results = {"m1": ("detected", ["a"]), "m2": ("detected", ["b"]), "m3": ("detected", ["b"])}
        status = self.earn([], ["fuzz", "adversarial"], campaign=(outcomes, results), states=states,
                           all_owed=True)
        self.assertEqual(sorted(self.fuzzed), ["t1", "t2", "t3"])
        self.assertEqual(self.campaigns, [({"b"}, {"m2", "m3"})])
        self.assertEqual(len(self.writes), 1)
        self.assertEqual(sorted(self.recorded()), [("entry:s1", "fuzz"), ("entry:s2", "fuzz"),
                                                   ("entry:s3", "adversarial")])
        self.assertEqual(status, 0)

    def test_a_surface_with_a_current_record_is_not_run_again(self):
        states = {"entry:s1": {"fuzz": "current", "adversarial": "owed"},
                  "entry:s3": {"fuzz": "flagged", "adversarial": "owed"}}
        self.assertEqual(self.earn(["entry:s1", "entry:s3"], ["fuzz"], states=states), 0)
        self.assertEqual(self.fuzzed, ["t1"])
        self.assertEqual(self.built, [(REPO_ROOT, ["t1"])])
        self.assertEqual(self.recorded(), [("entry:s3", "fuzz")])

    def test_a_dirty_or_moved_checkout_records_nothing(self):
        self.assertEqual(self.earn(["entry:s1"], ["fuzz"], heads=(None,)), 2)
        self.assertEqual((self.fuzzed, self.writes), ([], []))
        self.assertEqual(self.earn(["entry:s1"], ["fuzz"], heads=("head", "moved")), 2)
        self.assertEqual(self.writes, [])
        with mock.patch.dict(surfaces.os.environ, {"CI": "true"}):
            self.assertEqual(surfaces.earn(REPO_ROOT, ["entry:s1"], ["fuzz"], 5), 2)

    def test_a_surface_with_nothing_to_run_is_withheld(self):
        self.assertEqual(self.earn(["entry:s4"], ["fuzz", "adversarial"],
                                   campaign=({}, {})), 1)
        self.assertEqual((self.fuzzed, self.campaigns, self.writes), ([], [], []))


if __name__ == "__main__":
    unittest.main()


class CarrySpanTest(unittest.TestCase):
    def row(self, start, end, reason="r"):
        return {"surface": "s", "evidence": "fuzz", "from_fingerprint": start * 64, "to_fingerprint": end * 64,
                "reason": reason, "author": "a"}

    def test_a_chain_collapses_to_the_path_from_the_earn_to_the_current_fingerprint(self):
        rows = [self.row("a", "b", "one"), self.row("a", "x", "stale"), self.row("b", "c", "two"),
                self.row("z", "c", "from another earn")]
        path = surfaces.collapse_carries(rows, "a" * 64, "c" * 64)
        self.assertEqual([row["reason"] for row in path], ["one", "two"])
        span = carry_spans.collapse(path, "a" * 64, "earn", None)
        self.assertEqual((span["from_fingerprint"], span["to_fingerprint"], span["reason"]),
                         ("a" * 64, "c" * 64, "one\ntwo"))
        self.assertTrue(carry_spans.valid_span(span))

    def test_a_record_current_by_fingerprint_or_without_a_link_keeps_no_span(self):
        rows = [self.row("a", "b")]
        self.assertEqual(surfaces.collapse_carries(rows, "a" * 64, "a" * 64), [])
        self.assertEqual(surfaces.collapse_carries(rows, "q" * 64, "c" * 64), [])

    def test_with_no_path_to_the_current_fingerprint_the_last_link_from_the_earn_stays(self):
        rows = [self.row("a", "b", "first"), self.row("a", "c", "second")]
        self.assertEqual([r["reason"] for r in surfaces.collapse_carries(rows, "a" * 64, "d" * 64)], ["second"])

    def test_records_render_with_one_inline_span_and_read_back(self):
        import tomllib

        record = {"surface": "s", "evidence": "fuzz", "fingerprint": "a" * 64, "commit": "c1",
                  "carry": carry_spans.make_span("judgment", "a" * 64, "b" * 64, 'why "so"\nmore', "me",
                                                 from_commit="c1", to_commit="c2")}
        text = surfaces.render_records("# h\n", [record], [])
        self.assertEqual(text.count("carry = {"), 1)
        self.assertNotIn("[[carry]]", text)
        self.assertEqual(tomllib.loads(text)["record"][0]["carry"], record["carry"])

    def test_a_new_carry_replaces_the_span_and_plan_writes_nothing(self):
        item = surface("entry:a::B::c", "entry")
        row = {"surface": item.id, "evidence": "fuzz", "fingerprint": "f" * 64, "commit": "c1",
               "carry": carry_spans.make_span("judgment", "f" * 64, "e" * 64, "old", "a")}
        written = []
        records = {"record": [row], "reason": [], "legacy_carry": []}
        patches = [mock.patch.object(surfaces, "derive", return_value=[item]),
                   mock.patch.object(surfaces, "load_records", return_value=records),
                   mock.patch.object(surfaces, "Fingerprints", FakeFingerprints),
                   mock.patch.object(FakeFingerprints, "parts", lambda self, s, e: {"code": {"x.rs": "d"}},
                                     create=True),
                   mock.patch.object(surfaces, "changed_since", return_value=["x.rs"]),
                   mock.patch.object(surfaces, "_git", lambda root, *args: "" if args[0] == "status" else "c2"),
                   mock.patch.object(surfaces, "_write_records", lambda root, rows: written.extend(rows))]
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(surfaces.carry(REPO_ROOT, [], ["fuzz"], "", "", plan=True), 0)
            self.assertIn("changed: x.rs", out.getvalue())
            self.assertEqual(written, [])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(surfaces.carry(REPO_ROOT, [item.id], ["fuzz"], "reviewed", "me"), 0)
        (new,) = written
        self.assertEqual((new["carry"]["reason"], new["carry"]["from_fingerprint"], new["carry"]["to_fingerprint"],
                          new["carry"]["covers"], new["carry"]["to_commit"]),
                         ("reviewed", "f" * 64, fake(item.id, "fuzz"), ["x.rs"], "c2"))
