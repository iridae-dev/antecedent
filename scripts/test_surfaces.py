"""Surface elements are derived from code; their standing follows their records."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import re
import unittest
from unittest import mock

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

        manifest = surfaces.load_toml(REPO_ROOT / surfaces.COMPILED_PATH)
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
        by_id = {item.id: item for item in self.surfaces}
        study = by_id["entry:antecedent::PreparedStudy::estimate"]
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


if __name__ == "__main__":
    unittest.main()
