"""Producer closure finds every record no producer could earn, and only those.

Mutation self-tests: each removes or breaks one producer and shows the gap appears, then
restores it and shows the gap closes.
"""

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import copy
import tempfile
import textwrap
import unittest
from functools import cache
from pathlib import Path

import producer_closure as pc

MATRIX = ("matrix", "AverageEffect/Dag/explicit/Frequentist/none")
CAPABILITY = ("capability", "demo.unit")


def facts(**overrides) -> pc.Facts:
    """A closed world: every record of every subject has a runnable producer."""
    base = pc.Facts(
        units={MATRIX, CAPABILITY},
        indexed={MATRIX, CAPABILITY},
        publishes={MATRIX: True, CAPABILITY: True},
        verification={MATRIX: [pc.Producer("t.rs::a", "traced:returned")],
                      CAPABILITY: [pc.Producer("t.rs::b", "declared")]},
        measurement={MATRIX: ["g: a"], CAPABILITY: ["g: b"]},
        claims={MATRIX: [], CAPABILITY: []},
        surfaces=[
            {"id": "entry:demo::run", "kind": "entry", "units": 2, "fuzz": ["f"], "cases": ["c"]},
            {"id": "boundary:demo::m", "kind": "boundary", "units": 2, "fuzz": ["f"], "cases": ["c"]},
            {"id": "format:blob", "kind": "format", "units": 0, "no_unit": "no route publishes into it"},
        ],
        fuzz_targets={"f"},
        cases={"c": True},
        boundary_refuses={"boundary:demo::m": True},
        operations={"demo::op": {"listed": True, "item_problem": None,
                                 "producers": [{"source": "r:lean", "missing": []}]}},
    )
    for name, value in overrides.items():
        setattr(base, name, value)
    return base


def categories(f: pc.Facts) -> set[tuple[str, str, str]]:
    gaps, _ = pc.closure(f)
    return {(g.record, g.subject, g.category) for g in gaps}


class ClosureMutationTest(unittest.TestCase):
    def test_the_closed_world_has_no_gap_and_states_its_reasons(self):
        gaps, reasoned = pc.closure(facts())
        self.assertEqual(gaps, [])
        self.assertEqual(reasoned["no_unit_formats"], [{"surface": "format:blob", "reason": "no route publishes into it"}])

    def test_removing_a_verification_producer_opens_a_gap(self):
        f = facts()
        del f.verification[CAPABILITY]
        self.assertIn(("verification", CAPABILITY[1], "no_producer"), categories(f))

    def test_a_producer_that_cannot_run_does_not_close_the_record(self):
        f = facts()
        f.verification[MATRIX] = [pc.Producer("t.rs::a", "declared", "is #[ignore]d as writer")]
        self.assertIn(("verification", MATRIX[1], "producer_unrunnable"), categories(f))
        f.verification[MATRIX].append(pc.Producer("t.rs::c", "declared"))
        self.assertNotIn(("verification", MATRIX[1], "producer_unrunnable"), categories(f))

    def test_measurement_is_owed_only_by_a_publisher(self):
        f = facts()
        del f.measurement[CAPABILITY]
        self.assertIn(("measurement", CAPABILITY[1], "no_producer"), categories(f))
        f.publishes[CAPABILITY] = False
        self.assertNotIn(("measurement", CAPABILITY[1], "no_producer"), categories(f))
        self.assertEqual(pc.closure(f)[1]["no_measurement_owed"], ["capability:demo.unit"])

    def test_a_unit_needs_a_claim_composed_from_stated_operations(self):
        self.assertIn(("claim", MATRIX[1], "no_claim"), categories(facts(claims={CAPABILITY: []})))
        self.assertIn(("claim", MATRIX[1], "operation_unstated"),
                      categories(facts(claims={MATRIX: ["route StaticAteDag"], CAPABILITY: []})))

    def test_a_surface_without_fuzz_or_cases_is_a_gap(self):
        f = facts()
        f.surfaces[0] = {**f.surfaces[0], "fuzz": [], "cases": []}
        found = categories(f)
        self.assertIn(("fuzz", "entry:demo::run", "no_producer"), found)
        self.assertIn(("adversarial", "entry:demo::run", "no_producer"), found)

    def test_attached_producers_that_do_not_exist_are_unrunnable(self):
        found = categories(facts(fuzz_targets=set(), cases={"c": False}))
        self.assertIn(("fuzz", "entry:demo::run", "producer_unrunnable"), found)
        self.assertIn(("adversarial", "boundary:demo::m", "producer_unrunnable"), found)

    def test_an_entry_reaching_no_unit_and_a_boundary_refusing_nothing_are_reported(self):
        f = facts(boundary_refuses={"boundary:demo::m": False})
        f.surfaces[0] = {**f.surfaces[0], "units": 0}
        found = categories(f)
        self.assertIn(("fuzz", "entry:demo::run", "entry_reaches_no_unit"), found)
        self.assertIn(("adversarial", "boundary:demo::m", "boundary_refuses_nothing"), found)

    def test_a_format_without_its_derived_reason_is_a_gap(self):
        f = facts()
        f.surfaces[2] = {"id": "format:blob", "kind": "format", "units": 0}
        self.assertIn(("fuzz", "format:blob", "reaches_no_unit"), categories(f))

    def test_an_operation_needs_a_resolving_justification_and_item(self):
        f = facts()
        f.operations["demo::op"]["producers"][0]["missing"] = ["theorem Demo.gone"]
        self.assertIn(("operation", "demo::op", "producer_unresolved"), categories(f))
        f.operations["demo::op"]["producers"] = []
        f.operations["demo::op"]["item_problem"] = "no fn op"
        found = categories(f)
        self.assertIn(("operation", "demo::op", "no_producer"), found)
        self.assertIn(("operation", "demo::op", "item_missing"), found)

    def test_derived_and_indexed_units_must_agree(self):
        found = categories(facts(indexed={MATRIX}))
        self.assertIn(("verification", CAPABILITY[1], "unit_not_indexed"), found)
        found = categories(facts(indexed={MATRIX, CAPABILITY, ("matrix", "Gone/Dag/x/y/z")}))
        self.assertIn(("verification", "Gone/Dag/x/y/z", "indexed_not_derived"), found)


CARGO = """\
[package]
name = "demo"
version = "0.0.0"

[features]
gated = []
"""


class ScannerMutationTest(unittest.TestCase):
    """Declarations and runnability read from source, on a throwaway tree."""

    def tree(self, test_source: str) -> Path:
        directory = Path(tempfile.mkdtemp(prefix="producer-closure-"))
        self.addCleanup(__import__("shutil").rmtree, directory, True)
        (directory / "crates/demo/tests").mkdir(parents=True)
        (directory / "crates/demo/src").mkdir(parents=True)
        (directory / "crates/demo/Cargo.toml").write_text(CARGO, encoding="utf-8")
        (directory / "crates/demo/src/lib.rs").write_text("", encoding="utf-8")
        (directory / "crates/demo/tests/demo.rs").write_text(textwrap.dedent(test_source), encoding="utf-8")
        return directory.resolve()

    def producers(self, source: str, units=frozenset({CAPABILITY, MATRIX})):
        root = self.tree(source)
        found, unresolved = pc.declared_producers(root, set(units))
        return found, unresolved

    def test_a_literal_declaration_is_a_producer_and_removing_it_opens_the_gap(self):
        source = """
            #[test]
            fn backs_the_unit() {
                let value = run().unwrap();
                antecedent::evidence_unit!("capability", "demo.unit");
            }
        """
        found, _ = self.producers(source)
        self.assertEqual([p.test for p in found[CAPABILITY]], ["crates/demo/tests/demo.rs::backs_the_unit"])
        self.assertIsNone(found[CAPABILITY][0].unrunnable)
        found, _ = self.producers(source.replace('antecedent::evidence_unit!("capability", "demo.unit");', ""))
        self.assertNotIn(CAPABILITY, found)
        self.assertIn(("verification", CAPABILITY[1], "no_producer"),
                      categories(facts(verification={MATRIX: [pc.Producer("x", "declared")], **found})))

    def test_constants_templates_and_helper_parameters_resolve_to_derived_units(self):
        found, unresolved = self.producers("""
            const UNIT: &str = "demo.unit";

            fn declare(id: &str) {
                antecedent::evidence_unit!("matrix", id);
            }

            #[test]
            fn by_constant() {
                ok().unwrap();
                antecedent::evidence_unit!("capability", UNIT);
            }

            #[test]
            fn by_template_through_a_helper() {
                ok().unwrap();
                declare(&format!("AverageEffect/Dag/{}/Frequentist/none", "explicit"));
            }
        """)
        self.assertEqual(unresolved, [])
        self.assertEqual([p.test.rpartition("::")[2] for p in found[CAPABILITY]], ["by_constant"])
        self.assertEqual([p.test.rpartition("::")[2] for p in found[MATRIX]], ["by_template_through_a_helper"])

    def test_a_template_resolves_through_loops_lets_and_optional_parameters(self):
        units = {("construction", f"{q}/Dag/explicit/{i}/none#{k}")
                 for q in ("A", "B") for i in ("Frequentist", "Bayesian") for k in ("kept", "other")}
        found, unresolved = self.producers("""
            fn declare(query: &str, construction: Option<&'static str>, bayes: bool) {
                let inference = if bayes { "Bayesian" } else { "Frequentist" };
                if let Some(key) = construction {
                    let id = format!("{query}/Dag/explicit/{inference}/none#{key}");
                    antecedent::evidence_unit!("construction", &id);
                }
            }

            #[test]
            fn sweep() {
                ok().unwrap();
                for (query, bayes) in [("A", true), ("A", false)] {
                    declare(query, Some("kept"), bayes);
                }
                declare("A", None, false);
            }
        """, units)
        self.assertEqual(unresolved, [])
        self.assertEqual(sorted(i for _, i in found),
                         ["A/Dag/explicit/Bayesian/none#kept", "A/Dag/explicit/Frequentist/none#kept"])

    def test_a_stamped_record_id_is_uncredited_and_not_a_gap(self):
        found, unresolved = self.producers("""
            #[test]
            fn runtime() {
                let unit = result().unwrap().unit();
                antecedent::evidence_unit!("capability", &unit.record_id());
            }
        """)
        self.assertEqual(found, {})
        self.assertEqual(len(unresolved), 1)
        row = unresolved[0]
        self.assertTrue(pc._stamped_declaration(row))
        f = facts()
        f.unresolved_declarations = [row]
        self.assertFalse(any(g.category == "declaration_unresolved" for g in pc.closure(f)[0]))
        f.unresolved_declarations = [{**row, "args": ['"matrix"', "computed_id"]}]
        self.assertTrue(any(g.category == "declaration_unresolved" for g in pc.closure(f)[0]))

    def test_a_runtime_id_is_reported_unresolved_not_credited(self):
        found, unresolved = self.producers("""
            #[test]
            fn runtime() {
                let unit = result().unwrap().unit();
                antecedent::evidence_unit!("capability", &unit.record_id());
            }
        """)
        self.assertEqual(found, {})
        self.assertEqual(len(unresolved), 1)

    def test_an_ignored_writer_a_disabled_feature_and_a_refusal_only_test_cannot_run(self):
        found, _ = self.producers("""
            #[test]
            #[ignore = "writes the golden file"]
            fn writer() {
                ok().unwrap();
                antecedent::evidence_unit!("capability", "demo.unit");
            }

            #[cfg(feature = "gated")]
            #[test]
            fn gated() {
                ok().unwrap();
                antecedent::evidence_unit!("capability", "demo.unit");
            }

            #[test]
            fn refuses() {
                assert!(run().is_err());
                antecedent::evidence_unit!("capability", "demo.unit");
            }

            #[test]
            #[ignore = "verification assertion"]
            fn earned_by_the_verification_lane() {
                ok().unwrap();
                antecedent::evidence_unit!("matrix", "AverageEffect/Dag/explicit/Frequentist/none");
            }
        """)
        why = {p.test.rpartition("::")[2]: p.unrunnable for p in found[CAPABILITY]}
        self.assertIn("writer", why["writer"])
        self.assertIn("gated", why["gated"])
        self.assertIn("refusal", why["refuses"])
        self.assertIsNone(found[MATRIX][0].unrunnable)
        self.assertIn(("verification", CAPABILITY[1], "producer_unrunnable"),
                      categories(facts(verification={**found})))


@cache
def real_facts() -> pc.Facts:
    return pc.gather(pc.ROOT)


class HarnessCoverageTest(unittest.TestCase):
    """Matrix coverage derived from the harness registry and shard tests, on a throwaway tree."""

    REGISTRY = """
        pub const FIXTURES: &[Fixture] = &[
            Fixture {
                queries: &[Q::AverageEffect],
                graph_classes: &[G::Dag, G::Cpdag],
                inference: None,
                prepare: average::prepare,
            },
        ];
    """
    SHARD = """
        #[test]
        #[ignore = "verification: earn through assurance/verification/verification_records.py"]
        fn average_effect() {
            matrix_harness::run(SupportQuery::AverageEffect);
        }
    """
    UNITS = {("matrix", "AverageEffect/Dag/explicit/Frequentist/none"),
             ("matrix", "AverageEffect/Pag/explicit/Frequentist/none"),
             ("matrix", "ConditionalEffect/Dag/explicit/Frequentist/none")}

    def tree(self, registry=REGISTRY, shard=SHARD, module="pub fn prepare(case: &Case) {}") -> Path:
        directory = Path(tempfile.mkdtemp(prefix="producer-closure-harness-"))
        self.addCleanup(__import__("shutil").rmtree, directory, True)
        fixtures = directory / "crates/antecedent/tests/matrix_harness/fixtures"
        fixtures.mkdir(parents=True)
        (directory / "crates/antecedent/src").mkdir(parents=True)
        (directory / "crates/antecedent/src/lib.rs").write_text("", encoding="utf-8")
        (directory / "crates/antecedent/Cargo.toml").write_text(
            '[package]\nname = "antecedent"\n\n[[test]]\nname = "matrix_harness_effects"\n'
            'path = "tests/matrix_harness_effects.rs"\n', encoding="utf-8")
        (fixtures / "mod.rs").write_text(textwrap.dedent(registry), encoding="utf-8")
        (fixtures / "average.rs").write_text(module, encoding="utf-8")
        (directory / "crates/antecedent/tests/matrix_harness_effects.rs").write_text(
            textwrap.dedent(shard), encoding="utf-8")
        return directory.resolve()

    def test_a_unit_is_credited_where_a_fixture_key_meets_a_shard_query(self):
        found, problems = pc.harness_producers(self.tree(), self.UNITS)
        self.assertEqual(problems, [])
        self.assertEqual(set(found), {("matrix", "AverageEffect/Dag/explicit/Frequentist/none")})
        producer = found[("matrix", "AverageEffect/Dag/explicit/Frequentist/none")][0]
        self.assertEqual(producer.test, "crates/antecedent/tests/matrix_harness_effects.rs::average_effect")
        self.assertIsNone(producer.unrunnable)

    def test_no_shard_test_or_no_prepare_credits_nothing(self):
        found, _ = pc.harness_producers(self.tree(shard="fn helper() {}"), self.UNITS)
        self.assertEqual(found, {})
        found, problems = pc.harness_producers(self.tree(module=""), self.UNITS)
        self.assertEqual(found, {})
        self.assertEqual(len(problems), 1)

    def test_a_key_served_twice_is_a_problem_not_a_producer(self):
        twice = self.REGISTRY.replace("];", """    Fixture {
                queries: &[Q::AverageEffect],
                graph_classes: &[G::Dag],
                inference: None,
                prepare: average::prepare,
            },
        ];""")
        found, problems = pc.harness_producers(self.tree(registry=twice), self.UNITS)
        self.assertNotIn(("matrix", "AverageEffect/Dag/explicit/Frequentist/none"), found)
        self.assertTrue(any("served by 2 fixtures" in p for p in problems))


class TreeMutationTest(unittest.TestCase):
    """The same mutations on the facts gathered from this tree."""

    def test_removing_a_real_producer_opens_exactly_that_gap(self):
        base = real_facts()
        before = categories(base)
        key = next(k for k in sorted(base.units) if base.verification.get(k)
                   and any(not p.unrunnable for p in base.verification[k]))
        mutated = copy.copy(base)
        mutated.verification = {k: v for k, v in base.verification.items() if k != key}
        self.assertEqual(categories(mutated) - before, {("verification", key[1], "no_producer")})

    def test_removing_a_real_measurement_group_opens_exactly_that_gap(self):
        base = real_facts()
        before = categories(base)
        key = next(k for k in sorted(base.units) if base.publishes.get(k) and base.measurement.get(k))
        mutated = copy.copy(base)
        mutated.measurement = {k: v for k, v in base.measurement.items() if k != key}
        self.assertEqual(categories(mutated) - before, {("measurement", key[1], "no_producer")})

    def test_removing_a_real_fuzz_target_opens_its_surfaces_gaps(self):
        base = real_facts()
        target = "entry_handles"
        self.assertIn(target, base.fuzz_targets)
        only = [s["id"] for s in base.surfaces if s.get("fuzz") == [target] and s.get("units")]
        self.assertTrue(only, "the target is the only fuzz producer of some surface")
        mutated = copy.copy(base)
        mutated.fuzz_targets = base.fuzz_targets - {target}
        opened = categories(mutated) - categories(base)
        self.assertEqual(opened, {("fuzz", sid, "producer_unrunnable") for sid in only})

    def test_every_construction_has_a_runnable_verification_producer(self):
        base = real_facts()
        for key in (k for k in base.units if k[0] == "construction"):
            self.assertTrue(any(not p.unrunnable for p in base.verification.get(key, [])), key)

    def test_only_derived_verification_tests_produce_verification(self):
        import verification_tests as vt

        rows, _ = vt.derive(pc.ROOT)
        tests = {f"{r['evidence_test']}::{r['evidence_assertion']}" for r in rows}
        producers = {p.test for ps in real_facts().verification.values() for p in ps}
        self.assertTrue(producers)
        self.assertLessEqual(producers, tests)

    def test_every_gap_names_a_known_record_kind(self):
        gaps, _ = pc.closure(real_facts())
        self.assertTrue({g.record for g in gaps} <= set(pc.RECORD_KINDS))


if __name__ == "__main__":
    unittest.main()
