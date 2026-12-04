"""Surface elements are derived from code; their standing follows their records."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import contextlib
import io
import re
import unittest
from unittest import mock

import adversarial

import surfaces
from _repo import REPO_ROOT, load_toml


def surface(sid, kind, units=(("matrix", "A/Dag/explicit/Frequentist/none"),), names=()):
    return surfaces.Surface(id=sid, kind=kind, crate="antecedent", units=frozenset(units),
                            names=frozenset(names))


class FakeFingerprints:
    def __init__(self, root):
        pass

    def of(self, item, evidence):
        return f"{item.id}:{evidence}:now"


class StandingTest(unittest.TestCase):
    def standing(self, records, items):
        with mock.patch.object(surfaces, "Fingerprints", FakeFingerprints):
            return surfaces.standing(REPO_ROOT, items, records)

    def test_a_surface_no_unit_reaches_owes_nothing(self):
        self.assertEqual(self.standing({"record": [], "reason": [], "carry": []},
                                       [surface("format:x", "format", units=())]), {})

    def test_records_reasons_and_carries_decide_each_kind_of_evidence(self):
        item = surface("entry:a::B::c", "entry")
        cases = {
            "owed": ({"record": [], "reason": [], "carry": []}, "owed"),
            "current": ({"record": [{"surface": item.id, "evidence": "fuzz",
                                     "fingerprint": f"{item.id}:fuzz:now"}],
                         "reason": [], "carry": []}, "current"),
            "flagged": ({"record": [{"surface": item.id, "evidence": "fuzz", "fingerprint": "old"}],
                         "reason": [], "carry": []}, "flagged"),
            "carried": ({"record": [{"surface": item.id, "evidence": "fuzz", "fingerprint": "old"}],
                         "reason": [], "carry": [{"surface": item.id, "evidence": "fuzz",
                                                  "from_fingerprint": "old",
                                                  "to_fingerprint": f"{item.id}:fuzz:now"}]},
                        "current"),
            "reason": ({"record": [], "carry": [],
                        "reason": [{"surface": item.id, "evidence": "fuzz", "reason": "r",
                                    "author": "a"}]}, "reason"),
        }
        for name, (records, expected) in cases.items():
            with self.subTest(name):
                state = self.standing(records, [item])[item.id]
                self.assertEqual(state["fuzz"], expected)
                self.assertEqual(state["adversarial"], "owed")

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
        text = surfaces.render_standing(items, states)
        self.assertIn('FormatStanding { kind: "k_v1", surface: "format:k_v1", '
                      'missing: &["surface format:k_v1: fuzz owed"] }', text)
        self.assertNotIn("earned_v1", text)
        rows = re.findall(r'UnitEntries \{ unit: "([^"]+)", group: (\d+) \}', text)
        self.assertEqual([unit for unit, _ in rows], sorted(unit for unit, _ in rows))
        groups = dict(rows)
        self.assertEqual(set(groups), {"capability:b.unit", "matrix:A/Dag/explicit/Frequentist/none"})
        messages = re.findall(r'^    "(surface records [^"]+)",$', text, re.M)
        self.assertIn("entry:x::Y::go, entry:x::Y::run", messages[int(groups["matrix:A/Dag/explicit/Frequentist/none"])])
        self.assertNotIn("Z::done", text)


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


class CreditTest(unittest.TestCase):
    def test_building_an_input_type_credits_an_entry_and_a_turbofish_alone_does_not(self):
        entry = surfaces.Surface(id="entry:a::Fit::run", kind="entry", crate="antecedent",
                                 names=frozenset({"Fit", "run"}),
                                 inputs=frozenset({"TabularData"}))
        named: dict = {}
        for text in ("let t = TabularData::from_f64_columns(cols);",
                     "let t: TabularData = serde_json::from_slice::<TabularData>(data)?;",
                     "let t = TabularData { columns };"):
            self.assertTrue(surfaces.exercises(REPO_ROOT, text, entry, set(), named), text)
        for text in ("let _ = size_of::<TabularData>();", "let _: Vec<TabularData> = v;"):
            self.assertFalse(surfaces.exercises(REPO_ROOT, text, entry, set(), named), text)

    def test_a_boundary_is_credited_one_hop_through_a_file_the_source_enters(self):
        boundary = surface("boundary:x::private_step", "boundary",
                           names=("x::private_step::", "run_private_step_now"))
        boundary.files = ["crates/x/src/private_step.rs"]
        entered_file = REPO_ROOT / "crates/x/src/public_api.rs"
        index = surfaces.source_index(REPO_ROOT)
        with mock.patch.dict(index.texts, {entered_file: "fn api() { run_private_step_now() }"}):
            self.assertTrue(surfaces.exercises(REPO_ROOT, "public_api_call()", boundary,
                                               {entered_file}, {}))
            self.assertFalse(surfaces.exercises(REPO_ROOT, "public_api_call()", boundary, set(), {}))

    def test_a_file_names_a_module_by_a_path_relative_to_its_crate_or_module(self):
        boundary = surface("boundary:x::analysis::lowering::step", "boundary",
                           names=("x::analysis::lowering::step::",))
        index = surfaces.source_index(REPO_ROOT)
        cases = {
            "crates/x/src/analysis/compiled_step.rs": ("crate::analysis::lowering::step::lower(a)", True),
            "crates/x/src/analysis/lowering/mod.rs": ("mod step;\nuse step::lower;", True),
            "crates/x/src/analysis/lowering/other.rs": ("super::step::lower(a)", True),
            "crates/x/src/analysis/execute/run.rs": ("super::super::lowering::step::lower(a)", True),
            "crates/x/src/analysis/unrelated.rs": ("crate::analysis::lowering::stepper::go(a)", False),
        }
        for rel, (text, expected) in cases.items():
            path = REPO_ROOT / rel
            with mock.patch.dict(index.texts, {path: text}):
                self.assertIs(surfaces._file_names(REPO_ROOT, path, boundary), expected, rel)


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
        keys = [tuple(item.lowers_to) for item in entries]
        self.assertEqual(len(keys), len(set(keys)))
        members = [member for item in entries for member in item.members]
        self.assertEqual(len(members), len(set(members)), "an entry point is in one entry surface")
        for item in entries:
            self.assertEqual(item.id, surfaces.entry_id(item.lowers_to))

    def test_one_boundary_per_crate_and_a_low_crate_reaches_fewer_units(self):
        bounds = {item.crate: item for item in self.surfaces if item.kind == "boundary"}
        self.assertEqual(sorted(item.id for item in bounds.values()),
                         sorted(f"boundary:{crate}" for crate in bounds))
        self.assertLess(len(bounds["antecedent-core"].units), len(bounds["antecedent"].units))

    def test_every_audited_entry_point_reaches_a_unit(self):
        for item in self.surfaces:
            if item.kind == "entry":
                self.assertTrue(item.units, item.id)

    def test_every_format_reaches_a_unit_or_states_why_not(self):
        for item in self.surfaces:
            if item.kind == "format":
                self.assertTrue(item.units or item.reason, item.id)

    def test_the_committed_files_are_what_the_generator_writes(self):
        self.assertEqual(surfaces.generate(REPO_ROOT, write=False), 0)


class GroupingTest(unittest.TestCase):
    def test_entry_points_with_one_lowered_set_form_one_surface(self):
        def point(path, lowers_to, crate="antecedent", fuzz=()):
            item = surface(f"entry:{path}", "entry", units=((("capability", r) for r in lowers_to)))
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
        for module, crate in zip(modules, graph):
            module.crate, module.mutations = crate, [f"m_{crate}"]
        with mock.patch("evidence_fingerprint.load_metadata", return_value={}), \
                mock.patch("evidence_fingerprint.workspace_graph", return_value=graph), \
                mock.patch.object(surfaces, "unit_crates", return_value=located):
            bounds = {item.id: item for item in surfaces.group_boundaries(REPO_ROOT, modules)}
        self.assertEqual({sid: sorted(u[1] for u in item.units) for sid, item in bounds.items()},
                         {"boundary:low": ["low"], "boundary:mid": ["low", "mid"],
                          "boundary:side": ["side"]})
        self.assertEqual(bounds["boundary:mid"].members, ["mid::m"])

    def test_a_boundary_binds_its_crate_closure_and_an_entry_also_the_units(self):
        from evidence_fingerprint import closure

        graph = {"antecedent-core": {"deps": set(), "dev": set()},
                 "antecedent-stats": {"deps": {"antecedent-core"}, "dev": set()},
                 "antecedent-graph": {"deps": {"antecedent-core"}, "dev": set()},
                 "antecedent": {"deps": {"antecedent-stats", "antecedent-graph"}, "dev": set()}}
        prints = object.__new__(surfaces.Fingerprints)
        prints.root, prints.closure, prints.tree_files = REPO_ROOT, closure, lambda d: []
        prints.fp = mock.Mock(graph=graph, shared=lambda: "s", crate_digest=lambda name: name,
                              _tree=lambda files: "files")
        reached = frozenset({("capability", "x")})
        bound = surface("boundary:antecedent-graph", "boundary", units=reached)
        bound.crate = "antecedent-graph"
        entry = surface("entry:x", "entry", units=reached)
        entry.crate, entry.crates = "antecedent-graph", ["antecedent-graph"]
        with mock.patch.object(surfaces, "load_toml", return_value={"cases": [], "mutations": []}):
            self.assertEqual(sorted(prints.parts(bound, "adversarial")["crates"]),
                             ["antecedent-core", "antecedent-graph"],
                             "a change in antecedent-stats leaves the graph boundary current")
            self.assertEqual(sorted(prints.parts(entry, "adversarial")["crates"]), sorted(graph))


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
            mock.patch.object(surfaces, "_build_fuzz", side_effect=lambda root: self.built.append(root) or True),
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
        self.assertEqual(len(self.built), 1)
        self.assertEqual(sorted(self.fuzzed), ["t1", "t2", "t3"])
        self.assertEqual(len(self.writes), 1)
        self.assertEqual(self.recorded(), [("entry:s1", "fuzz"), ("entry:s3", "fuzz")])
        row = self.writes[0][0]
        self.assertEqual(row["fingerprint"], "entry:s1:fuzz:now")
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
