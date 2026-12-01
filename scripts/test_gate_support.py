"""A unit is supported only while every scientific check it cites has a current passing record."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)

import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import gate_support
import generate_support_matrix_docs as generator
import unit_index


class FakeLedger(gate_support.Ledger):
    """Records current for exactly the (test, assertion) pairs given; everything else is owed."""

    def __init__(self, current=()):
        self.current = set(current)

    def owed(self, test, name):
        return None if (test, name) in self.current else f"fake::{test}::{name}"

    def counts(self):
        return len(self.current), 0


class FakeProvenance:
    """Provenance that resolves every synthetic estimator, module and capability."""

    def __init__(self, stems=("cap.synthetic",)):
        self.stems = set(stems)
        self.estimators = {"synthetic.est": {"variant": "Synthetic", "identifiers": [],
                                             "provenance": ("synthetic", "synthetic")}}

    def estimator(self, wire_id):
        return None if wire_id in self.estimators else f"estimator {wire_id!r} is not a closed EstimatorId"

    def module(self, module):
        return ["synthetic"]

    def method(self, unit):
        return {"unit": unit, "records": ["cap.synthetic"]} if unit.startswith("fam:") else None


SYNTHETIC_CHECKS = {
    ("tests/truth.py", "cell_truth"),
    ("tests/truth.py", "row_truth"),
    ("tests/truth.py", "cap_truth_a"),
    ("tests/truth.py", "cap_truth_b"),
}


class SyntheticEvidence(unittest.TestCase):
    """A temporary tree with synthetic claims, inline truth and checks; no live evidence."""

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        (root / "tests").mkdir()
        (root / "tests/truth.py").write_text("def cell_truth():\n    assert True\n", encoding="utf-8")
        for target, value in (
            ("ROOT", root),
            ("calibration_simulations", lambda: set()),
            ("test_problems", lambda path, name, scientific=False:
                [] if (path, name) in SYNTHETIC_CHECKS else [f"{path}: no test {name}"]),
        ):
            patcher = patch.object(gate_support, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.prov = FakeProvenance()
        self.cell = {
            "query": "AverageEffect", "graph_class": "Dag", "structure": "explicit",
            "inference": "Frequentist", "validation": "none", "estimators": ["synthetic.est"],
            "evidence_kind": "internal_known_truth", "known_truth_fixture": "tests/truth.py",
            "evidence_test": "tests/truth.py", "evidence_assertion": "cell_truth",
        }
        self.cited = ("tests/truth.py", "cell_truth")
        self.row = {"family": "fam", "design": "des", "method": "meth", "inference_claim": "point",
                    "independent_check": "tests/truth.py::row_truth"}
        self.record = {"id": "cap.synthetic", "fixtures": [
            {"id": f"fx.{name}", "role": "truth", "evidence_kind": "internal_known_truth",
             "evidence_test": "tests/truth.py", "evidence_assertion": name}
            for name in ("cap_truth_a", "cap_truth_b")
        ]}


class CompilerOwnedCapabilities(unittest.TestCase):
    def test_optional_publication_requires_a_literal_gate_and_matching_receipt(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "crates/antecedent/src/statistical.rs"
            source.parent.mkdir(parents=True)
            text = (
                'fn estimate() {\n'
                ' let publication = match estimator {\n'
                '   Estimator::Bayes => begin_publication(Some(ctx), &SupportKey::Unit('
                'UnitId::new("estimate.posterior")), entry).map(Some),\n'
                '   Estimator::Point => Ok(None),\n'
                ' }?;\n'
                ' let estimate = evaluate()?;\n'
                ' if let Some(receipt) = publication { receipt.returned(); }\n'
                ' Ok(estimate)\n'
                '}\n'
            )
            source.write_text(text, encoding="utf-8")
            self.assertEqual(
                gate_support.standalone_capability_publishers(root), {"estimate.posterior"},
            )
            source.write_text(text.replace("receipt.returned()", "other.returned()"), encoding="utf-8")
            self.assertFalse(gate_support.standalone_capability_publishers(root))
            source.write_text(text.replace(
                "receipt.returned()", "let receipt = other(); receipt.returned()",
            ), encoding="utf-8")
            self.assertFalse(gate_support.standalone_capability_publishers(root))
            source.write_text(text.replace("Ok(None)", "other_gate().map(Some)"), encoding="utf-8")
            problems = []
            self.assertFalse(gate_support.standalone_capability_publishers(root, problems=problems))
            self.assertEqual(problems, [
                "crates/antecedent/src/statistical.rs::estimate: unresolved standalone publication match",
            ])

    def test_publication_match_requires_a_literal_gate_in_every_arm(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "crates/antecedent/src/compose.rs"
            source.parent.mkdir(parents=True)
            source_text = (
                'fn compose() {\n'
                ' let publication = match &numbers {\n'
                '   Wire::Point { .. } => begin_publication(None, &SupportKey::Unit('
                'UnitId::new("compose.point")), "point"),\n'
                '   Wire::Spread { .. } => begin_publication(Some(ctx), &SupportKey::Unit('
                'UnitId::new("compose.spread")), "spread"),\n'
                ' }?;\n'
                ' let product = evaluate(numbers)?;\n'
                ' publication.finish(Ok(product))\n'
                '}\n'
            )
            source.write_text(source_text, encoding="utf-8")
            self.assertEqual(
                gate_support.standalone_capability_publishers(root),
                {"compose.point", "compose.spread"},
            )
            source.write_text(source_text.replace(
                'UnitId::new("compose.spread")', 'unverified_owner',
            ), encoding="utf-8")
            problems = []
            self.assertFalse(gate_support.standalone_capability_publishers(root, problems=problems))
            self.assertEqual(problems, [
                "crates/antecedent/src/compose.rs::compose: unresolved standalone publication match",
            ])

    def test_typed_native_publication_is_a_rust_product_with_both_debts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / gate_support.RAW_NATIVE_SOURCE
            source.parent.mkdir(parents=True)
            declaration = (
                '\nraw_products! {\n    Point => "raw_native.rust_point", "example::point";\n}\n'
            )
            source.write_text(declaration, encoding="utf-8")
            raw = gate_support.raw_native_claims(root)
            binding = root / "python/src/point.rs"
            binding.parent.mkdir(parents=True)
            binding.write_text(
                '#[pyfunction]\nfn rust_point() { crate::direct_publication::capture('
                'antecedent::support::raw_native::rust_point().unwrap()) }', encoding="utf-8"
            )
            self.assertIn("expected Rust success boundary", gate_support.raw_native_publication_problems(root)[0])
            source.write_text(declaration + 'fn rust_point() { let publication = RawNativeProduct::Point.begin(None)?; Ok(publication.finish(1)) }', encoding="utf-8")
            self.assertEqual(gate_support.raw_native_publication_problems(root), [])
            cited = declaration.replace('"example::point";', '"example::point", "independent_truth";')
            source.write_text(cited + 'fn rust_point() { let publication = RawNativeProduct::Point.begin(None)?; Ok(publication.finish(1)) }', encoding="utf-8")
            self.assertIn("does not call the Rust publisher", gate_support.raw_native_publication_problems(root)[0])
            assertion = root / gate_support.RAW_NATIVE_TESTS
            assertion.parent.mkdir()
            assertion.write_text('#[test]\nfn independent_truth() { assert_eq!(rust_point().unwrap().0, 1); }', encoding="utf-8")
            self.assertEqual(gate_support.raw_native_publication_problems(root), [])
        key = ("capability", "raw_native.rust_point")
        self.assertEqual(set(raw), {key})
        self.assertTrue(unit_index.publishes_product(key[0], raw[key]))
        self.assertEqual(raw[key]["status"], "not_supported")
        self.assertEqual(raw[key]["rust_operation"], "example::point")
        self.assertIn("independent Rust check", raw[key]["scientific_debt"])

    def test_closed_metadata_cannot_hide_a_compiled_product(self):
        import gate_unit_claims

        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "crates/antecedent/src/interval.rs"
            source.parent.mkdir(parents=True)
            source.write_text(
                'const CLOSED: UnitId = UnitId::new("interval.refusal");\n'
                'const UNUSED: UnitId = UnitId::new("interval.unused");\n'
                'fn produce() {\n'
                ' let unit = UnitId::new("interval.product");\n'
                ' let public = match begin_publication(None, &SupportKey::Unit(unit), "point") {\n'
                '     Ok(public) => public, Err(error) => return Err(error),\n'
                ' };\n'
                ' public.finish(Ok(42))\n'
                '}\n'
                'fn refuse() {\n'
                ' let unused = begin_publication(None, &SupportKey::Unit(CLOSED), "point")?;\n'
                ' Err(NoTheorem)\n'
                '}\n',
                encoding="utf-8",
            )
            publishers = gate_support.standalone_capability_publishers(root)
            for relative in (
                "crates/antecedent/src/strategy_table/ids.rs",
                gate_support.PROGRAM_FAMILIES_SOURCE,
                gate_support.PLAN_ROUTE_SOURCE,
            ):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            with (patch.object(gate_unit_claims, "load_toml", return_value={}),
                  patch.object(gate_support, "parse_estimators", return_value={}),
                  patch.object(unit_index, "temporal_modality_checks", return_value={}),
                  patch.object(unit_index, "construction_units", return_value={})):
                self.assertEqual(gate_unit_claims.unit_claim_problems(root), [
                    "standalone capability interval.product: claim is owed",
                ])
        self.assertEqual(publishers, {"interval.product"})
        metadata = {"status": "not_supported", "support_unit": False}
        self.assertTrue(gate_support.capability_product(
            {**metadata, "id": "interval.product"}, publishers,
        ))
        self.assertFalse(gate_support.capability_product(
            {**metadata, "id": "interval.refusal"}, publishers,
        ))

    def test_measured_claim_false_owes_no_product_even_when_compiled(self):
        declared = {
            "id": "interval.product",
            "status": "supported",
            "inference_claim": "none",
            "inference_outputs": [],
            "rust_publication": "crates/example.rs",
            "measured_claim": False,
        }
        owed = {key: value for key, value in declared.items() if key != "measured_claim"}
        scored = {
            **owed,
            "inference_claim": "interval",
            "inference_outputs": [{
                "id": "wald",
                "public_producers": ["route.interval"],
                "allocated_coverage_records": ["cov.wald"],
            }],
        }
        with patch.object(gate_support, "compiled_capability_publishers", return_value={"interval.product"}):
            self.assertFalse(unit_index.publishes_product("capability", declared))
            self.assertTrue(unit_index.publishes_product("capability", owed))
            self.assertTrue(unit_index.publishes_product("capability", scored))
        declared_states = unit_index.performance_states(declared, [], set(), set(), True)
        owed_states = unit_index.performance_states(owed, [], set(), set(), True)
        self.assertEqual(declared_states, ({}, {}, "not_applicable"))
        self.assertEqual(owed_states[2], "owed")

    def test_count_candidate_remains_product_despite_legacy_status(self):
        import evidence_residue

        row = evidence_residue.claim_sources()["capability", "forecast.event_count_interval"]
        self.assertEqual(row["status"], "not_supported")
        self.assertTrue(unit_index.publishes_product("capability", row))
        self.assertIn(
            ("crates/antecedent/tests/events.rs", "recursive_count_candidate_matches_forecast_rank_slots"),
            {(ref["evidence_test"], ref["evidence_assertion"])
             for ref in gate_support.capability_citations(row)[0]},
        )

    def test_ambiguous_unit_constant_is_explicit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "crates/antecedent/src/interval.rs"
            source.parent.mkdir(parents=True)
            source.write_text(
                'mod first { const LIVE: UnitId = UnitId::new("interval.first"); }\n'
                'mod second { const LIVE: UnitId = UnitId::new("interval.second"); }\n'
                'fn produce() {\n'
                ' let public = begin_publication(None, &SupportKey::Unit(LIVE), "point")?;\n'
                ' public.finish(Ok(42))\n'
                '}\n',
                encoding="utf-8",
            )
            problems = []
            self.assertFalse(gate_support.standalone_capability_publishers(root, problems=problems))
            self.assertEqual(problems, [
                "crates/antecedent/src/interval.rs::produce: "
                "ambiguous typed unit LIVE: interval.first, interval.second",
            ])


class OwedRecordsMakeUnitsNotSupported(SyntheticEvidence):
    def test_an_owed_record_makes_the_cell_not_supported_with_its_selector(self):
        unit = gate_support.check_cell(self.cell, self.prov, FakeLedger())
        self.assertFalse(unit.supported)
        self.assertTrue(unit.owed_only)
        self.assertEqual(unit.problems, [f"flagged: fake::{self.cited[0]}::{self.cited[1]}"])
        self.assertEqual(gate_support.cause(unit.problems[0]), gate_support.OWED)

    def test_a_current_record_keeps_the_cell_supported(self):
        unit = gate_support.check_cell(self.cell, self.prov, FakeLedger([self.cited]))
        self.assertTrue(unit.supported, unit.problems)
        self.assertEqual(unit.owed, [])

    def test_an_owed_record_does_not_hide_another_missing_check(self):
        broken = {**self.cell, "evidence_assertion": "no_such_test_exists"}
        unit = gate_support.check_cell(broken, self.prov, FakeLedger())
        self.assertFalse(unit.supported)
        self.assertFalse(unit.owed_only)

    def test_a_graphless_row_follows_its_record(self):
        owed = gate_support.check_graphless(self.row, self.prov, FakeLedger())
        current = gate_support.check_graphless(
            self.row, self.prov, FakeLedger([("tests/truth.py", "row_truth")]),
        )
        self.assertTrue(owed.owed_only, owed.problems)
        self.assertTrue(current.supported, current.problems)

    def test_a_capability_needs_every_independent_fixture_current(self):
        good = gate_support.independent_fixtures(self.record)[0]
        pairs = [(f["evidence_test"], f["evidence_assertion"]) for f in good]
        self.assertEqual(len(set(pairs)), 2)
        self.assertTrue(gate_support.check_capability(self.record, self.prov, FakeLedger(pairs)).supported)
        partial = gate_support.check_capability(self.record, self.prov, FakeLedger(pairs[:1]))
        self.assertTrue(partial.owed_only)

    def test_summary_splits_owed_from_other_reasons(self):
        owed = gate_support.check_cell(self.cell, self.prov, FakeLedger())
        broken = gate_support.check_cell({**self.cell, "evidence_assertion": "nope"}, self.prov, FakeLedger())
        ok = gate_support.check_cell(self.cell, self.prov, FakeLedger([self.cited]))
        summary = gate_support.summarize(
            {"matrix": [owed, broken, ok], "graphless": [], "capabilities": []}
        )
        self.assertEqual((summary["total"], summary["not_supported"]), (1, 2))
        self.assertEqual((summary["not_supported_owed"], summary["not_supported_other"]), (1, 1))

    def test_derived_status_is_pure_function_of_the_unit(self):
        owed = gate_support.derived_status(gate_support.check_cell(self.cell, self.prov, FakeLedger()))
        current = gate_support.derived_status(
            gate_support.check_cell(self.cell, self.prov, FakeLedger([self.cited])),
        )
        self.assertEqual(owed["status"], "not_supported")
        self.assertTrue(owed["missing_evidence"][0].startswith("flagged: "))
        self.assertEqual(current, {"status": "supported", "missing_evidence": []})
        self.assertEqual(set(owed), set(gate_support.DERIVED_STATUS_FIELDS))


class GraphlessMethodProvenance(unittest.TestCase):
    """A graphless unit's provenance is the method records compiled_units.toml declares for it."""

    def test_declared_records_unavailable_and_missing_declarations(self):
        row = {"family": "fam", "design": "des", "method": "meth", "inference_claim": "point"}
        prov = FakeProvenance()
        self.assertFalse([p for p in gate_support.check_graphless(row, prov).problems
                          if p.startswith("no provenance")])
        for declared, expected in (
            (None, "declares no method provenance"),
            ({"unit": "u", "unavailable": "no retained record"}, "no retained record"),
            ({"unit": "u", "records": ["absent.record"]}, "no provenance record absent.record"),
        ):
            with self.subTest(expected=expected), patch.object(prov, "method", return_value=declared):
                problems = gate_support.check_graphless(row, prov).problems
                self.assertTrue(any(p.startswith("no provenance") and expected in p for p in problems), problems)


class EmbeddedStatusFollowsTheLedger(unittest.TestCase):
    def test_one_measured_product_does_not_attest_other_products_or_criteria(self):
        source = {
            "inference_outputs": [
                {"id": "point", "public_producers": ["route.point"],
                 "allocated_coverage_records": ["point_error"]},
                {"id": "decision", "public_producers": ["route.decide"],
                 "allocated_coverage_records": ["decision_agreement", "decision_regret"]},
                {"id": "interval", "public_producers": ["route.interval"],
                 "allocated_coverage_records": ["interval_95"]},
                {"id": "new.output", "closed_producers": ["route.closed"]},
            ],
        }
        assays, products, summary = unit_index.performance_states(
            source, ["interval_95", "decision_agreement", "other_owner"],
            {"interval_95", "decision_agreement"}, {"interval_95", "point_error", "other_owner"}, True,
        )
        self.assertEqual(assays, {
            "decision_agreement": "flagged", "decision_regret": "owed",
            "interval_95": "current", "point_error": "owed",
        })
        self.assertEqual({name: product["state"] for name, product in products.items()}, {
            "point": "owed", "decision": "flagged", "interval": "current", "new.output": "owed",
        })
        self.assertEqual(summary, "flagged")
        with patch.object(generator, "load", return_value={"support": []}):
            snapshot = generator.unit_status_snapshot(
                {"graphless": [], "capabilities": []},
                {("capability", "mixed"): {
                    "state": {"calibration": "calibrated", "calibration_evidence": summary},
                    "performance_assays": assays,
                }},
                constructions=[],
            )
        self.assertEqual(snapshot["performance_assays"], {"capability:mixed": assays})

    def test_an_exact_assay_does_not_attest_an_undeclared_unit_scope(self):
        assays, products, summary = unit_index.performance_states(
            {}, ["interval_95"], {"interval_95"}, {"interval_95"}, True,
        )
        self.assertEqual((assays, products, summary), ({"interval_95": "current"}, {}, "flagged"))

    def test_source_declared_assay_earns_only_with_its_own_current_receipt(self):
        declared = {"cov.trial": "exact_interval"}
        cases = [(set(), set(), "owed"), ({"cov.trial"}, set(), "flagged"),
                 ({"cov.trial"}, {"cov.trial"}, "current")]
        for returned, current, expected in cases:
            with self.subTest(expected=expected):
                assays, products, summary = unit_index.performance_states(
                    None, [], returned, current, True, source_assays=declared,
                )
                self.assertEqual(assays, {"cov.trial": expected})
                self.assertEqual(products, {"exact_interval": {"assays": ["cov.trial"], "state": expected}})
                self.assertEqual(summary, expected)

    def test_migrated_assay_is_retained_as_history_for_its_old_unit(self):
        original = ("capability", "transport.path.exact")
        owner = ("capability", "transport.path.sampled")
        historical = ["cov.interval"]
        owners = {"cov.interval": owner}
        eligible = unit_index.measurements_for_unit(historical, owners, original)
        self.assertEqual(eligible, set())
        self.assertEqual(historical, ["cov.interval"])
        self.assertEqual(
            unit_index.measurements_for_unit(historical, owners, owner), {"cov.interval"},
        )
        self.assertEqual(
            unit_index.performance_states({}, list(eligible), eligible, eligible, True),
            ({}, {}, "owed"),
        )

    def test_performance_currency_is_independent_of_interval_calibration(self):
        indexed = {
            ("capability", "point"): {
                "state": {"calibration": "no_interval_reported", "calibration_evidence": "current"}
            },
            ("capability", "interval"): {
                "state": {"calibration": "measured_below_nominal", "calibration_evidence": "current"}
            },
            ("capability", "decision"): {
                "state": {"calibration": "not_measured", "calibration_evidence": "flagged"}
            },
            ("capability", "future"): {
                "state": {"calibration": "no_interval_reported", "calibration_evidence": "owed"}
            },
            ("graphless", "descriptive"): {
                "state": {"calibration": "not_measured", "calibration_evidence": "not_applicable"}
            },
        }
        with patch.object(generator, "load", return_value={"support": []}):
            snapshot = generator.unit_status_snapshot(
                {"graphless": [], "capabilities": []}, indexed, constructions=[],
            )
        self.assertEqual(snapshot["performance_evidence"], {
            "capability:point": "current",
            "capability:interval": "current",
            "capability:decision": "flagged",
            "capability:future": "owed",
        })
        self.assertEqual(snapshot["calibration"]["capability:point"], "no_interval_reported")
        self.assertEqual(snapshot["calibration"]["capability:interval"], "measured_below_nominal")
        self.assertNotIn("capability:decision", snapshot["calibration"])

    def test_named_candidates_can_run_before_their_first_earned_pass(self):
        owed = gate_support.Unit("capability", "method", ["flagged: exact assertion"])
        result = {"graphless": [], "capabilities": [owed]}
        with patch.object(generator, "load", return_value={"support": []}):
            snapshot = generator.unit_status_snapshot(
                result, {}, constructions=[], candidates={("capability", "method"): "supported"},
            )
            foreign = generator.unit_status_snapshot(
                result, {}, constructions=[], candidates={("graphless", "method"): "supported"},
            )
        self.assertEqual(snapshot["capabilities"], [{
            "id": "method", "status": "not_supported", "missing_evidence": owed.problems, "candidate": True,
        }])
        self.assertFalse(foreign["capabilities"][0]["candidate"])

    def test_snapshot_emits_the_derived_status_and_keeps_evidence_separate(self):
        cell = dict(query="AverageEffect", graph_class="Dag", structure="explicit",
                    inference="Frequentist", validation="none", calibration=[], estimators=["explicit"])
        ident = gate_support.cell_ident(cell)
        owed = {"status": "not_supported", "missing_evidence": ["flagged: x::y"]}
        with (
            patch.object(generator, "load", return_value={"record": []}),
            patch.object(generator.external_evidence, "routes", return_value={}),
        ):
            with_status = generator.support_snapshot([], [], [cell], {ident: owed})["supported"][0]
            no_ledger = generator.support_snapshot([], [], [cell])["supported"][0]
        self.assertEqual(with_status["status"], "not_supported")
        self.assertEqual(with_status["missing_evidence"], ["flagged: x::y"])
        self.assertEqual(no_ledger["status"], "not_supported")
        self.assertEqual(no_ledger["missing_evidence"], [ident])
        self.assertFalse(no_ledger["candidate"])
        stripped = {k: v for k, v in with_status.items() if k not in gate_support.DERIVED_STATUS_FIELDS}
        self.assertEqual(stripped, {k: v for k, v in no_ledger.items() if k not in gate_support.DERIVED_STATUS_FIELDS})


class EvidenceOnlyMode(unittest.TestCase):
    def test_evidence_only_ignores_ledger_currency(self):
        class Boom(gate_support.Ledger):
            def __init__(self):
                pass

            def owed(self, test, name):
                raise AssertionError("the ledger must not be read")

        with patch.object(gate_support, "Ledger", Boom):
            result = gate_support.evaluate(evidence_only=True)
        summary = gate_support.summarize(result)
        self.assertEqual(summary["not_supported_owed"], 0)
        self.assertEqual(result["records_current_owed"], (0, 0))
        self.assertTrue(gate_support.headline(summary).startswith("Structurally eligible candidate units"))
        self.assertEqual(summary["constructions"], sum(u.supported for u in result["constructions"]))


class DevelopmentStandingReadsTheRecipeOnly(unittest.TestCase):
    def test_evidence_problems_never_remove_a_recipe(self):
        evidence = [
            "no provenance: estimator 'x': no provenance record for x",
            "no independent check: reference_review stale fixture inputs",
            "flagged: exact assertion",
        ]
        result = {
            "matrix": [
                gate_support.Unit("matrix", "covered", list(evidence)),
                gate_support.Unit("matrix", "bare", ["no provenance: the cell names no estimator"],
                                  recipe=["the cell names no estimator"]),
            ],
            "graphless": [gate_support.Unit("graphless", "row", list(evidence))],
            "capabilities": [gate_support.Unit("capability", "cap", list(evidence))],
            "constructions": [],
        }
        self.assertEqual(unit_index.recipe_states(result), {
            ("matrix", "covered"): "supported",
            ("matrix", "bare"): "not_supported",
            ("graphless", "row"): "supported",
            ("capability", "cap"): "supported",
        })
        self.assertTrue(all(state == "not_supported"
                            for state in unit_index.structural_states(result).values()))

    def test_route_gaps_are_recipe_gaps(self):
        prov = FakeProvenance()
        cell = gate_support.check_cell({"estimators": ["no_such_estimator"]}, prov)
        self.assertTrue(cell.recipe)
        row = {"family": "none", "design": "none", "method": "none", "inference_claim": "none"}
        unit = gate_support.check_graphless(row, prov)
        self.assertEqual(unit.recipe, ["compiled_units.toml declares no method provenance for this unit"])


def earned(links):
    """The exact-pass links a verified record store would earn: here, the given ones."""
    return patch.object(unit_index, "earned_publication_links",
                        return_value={name: dict(entry) for name, entry in links["passes"].items()})


class ExecutableLinkCurrency(unittest.TestCase):
    def test_construction_migration_binds_the_actual_reference_definition(self):
        import evidence_residue as residue

        parent = ("matrix", "PulseEffect/TemporalDag/explicit/Frequentist/none")
        child_key = "panel_temporal_effect_dag"
        child = ("construction", f"{parent[1]}#{child_key}")
        sources = {parent: dict(zip(unit_index.CELL_AXES, parent[1].split("/"), strict=True))}
        baseline = {"kind": "matrix", "id": "previous_panel", "evidence": {
            "old": {"scientific": {}, "calibration": ["cov.previous"]},
        }}
        items = {("matrix", "previous_panel"): baseline}
        target = ":".join(child)
        digest = residue.unit_digest(sources, child)
        self.assertIsNotNone(digest)
        migration = {
            "kind": "same",
            "item": "matrix:previous_panel",
            "baseline_digest": residue.item_digest(baseline),
            "evidence": "record:cov.previous",
            "units": [target],
            "unit_digests": {target: digest},
            "reason": "The historical measurement was reviewed against this exact claim.",
            "author": "fixture",
        }
        self.assertEqual(residue.resolution_problems([migration], items, sources), [])
        references = unit_index.temporal_modality_references(gate_support.ROOT)
        route, original = references[child_key]
        revised = {
            **references,
            child_key: (route, tuple(
                (check.replace("panel_stacked_estimate", "other_panel_estimate"), scope)
                for check, scope in original
            )),
        }
        with patch.object(unit_index, "temporal_modality_references", return_value=revised):
            self.assertTrue(any("claim source changed" in problem
                                for problem in residue.resolution_problems([migration], items, sources)))
        unsupported = ("construction", f"{parent[1]}#made_up_scope")
        self.assertIsNone(residue.unit_digest(sources, unsupported))

    def test_series_evidence_cannot_admit_panel_or_multi_environment_effects(self):
        parent = ("matrix", "PulseEffect/TemporalDag/explicit/Frequentist/none")
        cell = dict(zip(gate_support.CELL_AXES, parent[1].split("/"), strict=True))
        sources = {parent: cell}
        constructed = unit_index.construction_units(sources)
        children = [key for key in constructed if key[1].endswith((
            "#panel_temporal_effect_dag", "#multi_environment_temporal_effect",
        ))]
        self.assertEqual(len(children), 2)
        pass_id = "test::single_series_truth"
        candidates = {key: "supported" for key in [parent, *children]}
        links = {"passes": {pass_id: {"returned": [list(parent)]}},
                 "records": {}, "unadmitted_records": []}
        with (
            patch("evidence_residue.claim_sources", return_value=sources),
            patch("evidence_residue.load_resolutions", return_value=[]),
            patch("evidence_baseline.load", return_value={"items": []}),
            patch.object(unit_index, "read", return_value={}),
            patch.object(unit_index, "cited_passes", return_value={parent: {pass_id}}),
            patch.object(unit_index, "recorded_scientific_passes", return_value={pass_id}),
            earned(links),
        ):
            data = unit_index.build(attesting_ids=[], candidates=candidates, links=links,
                                    verified_links=links, ledger_current={pass_id})
        indexed = unit_index.resolve(data)
        self.assertEqual(indexed[parent]["state"]["support"], "supported")
        for key in children:
            with self.subTest(unit=key):
                self.assertEqual(indexed[key]["state"]["support"], "not_supported")
                self.assertEqual(indexed[key]["state"]["scientific"], "owed")
                self.assertEqual(indexed[key]["state"]["calibration_evidence"], "owed")

    def test_a_current_pass_only_grants_support_while_its_execution_link_is_current(self):
        key = ("graphless", "design:kind:method")
        pass_id = "test::known_truth"
        sources = {key: {"calibration_reason": "no_interval_reported"}}
        candidates = {key: "supported"}
        empty = {"passes": {}, "records": {}, "unadmitted_records": []}
        credited = {**empty, "passes": {pass_id: {"returned": [list(key)]}}}
        citation = {**empty, "passes": {pass_id: {"cited": [list(key)]}}}
        gate_only = {**empty, "passes": {pass_id: {"executed": [list(key)], "declared": [list(key)]}}}
        with (
            patch("evidence_residue.claim_sources", return_value=sources),
            patch("evidence_residue.load_resolutions", return_value=[]),
            patch("evidence_baseline.load", return_value={"items": []}),
            patch.object(unit_index, "read", return_value={}),
            patch.object(unit_index, "cited_passes", return_value={key: {pass_id}}),
            patch.object(unit_index, "recorded_scientific_passes", return_value={pass_id}),
        ):
            expected = [
                # The claim source cites a check below the facade, so today's citation links the
                # recorded pass even when no link was retained: still not executed, so flagged.
                (empty, empty, "flagged", False),
                (citation, citation, "flagged", False),
                (gate_only, gate_only, "flagged", False),
                (credited, credited, "current", True),
                (credited, empty, "flagged", False),
            ]
            for stored, verified, science, supported in expected:
                with self.subTest(stored=stored, verified=verified, science=science), earned(verified):
                    data = unit_index.build(
                        attesting_ids=[], candidates=candidates, links=stored,
                        verified_links=verified, ledger_current={pass_id},
                    )
                    index = unit_index.resolve(data)
                    unit = gate_support.Unit(*key)
                    result = {"graphless": [unit], "evidence_only": True}
                    unit_index.scientific_support(result, index)
                    self.assertEqual(index[key]["state"]["scientific"], science)
                    self.assertEqual(index[key]["scientific_executed"], [pass_id] if supported else [])
                    if verified["passes"]:
                        self.assertEqual(index[key]["scientific_current"], [pass_id])
                    self.assertEqual(unit.supported, supported)
                    self.assertEqual(index[key]["state"]["calibration_evidence"], "owed")
                    self.assertFalse(result["evidence_only"])

    def test_a_non_product_unit_can_use_an_explicit_execution_decision(self):
        key = ("capability", "engineering")
        pass_id = "test::known_truth"
        sources = {key: {"support_unit": False}}
        links = {"passes": {pass_id: {"declared": [list(key)], "executed": [list(key)]}},
                 "records": {}, "unadmitted_records": []}
        with (
            patch("evidence_residue.claim_sources", return_value=sources),
            patch("evidence_residue.load_resolutions", return_value=[]),
            patch("evidence_baseline.load", return_value={"items": []}),
            patch.object(unit_index, "read", return_value={}),
            patch.object(unit_index, "cited_passes", return_value={key: {pass_id}}),
            patch.object(unit_index, "recorded_scientific_passes", return_value={pass_id}),
            earned(links),
        ):
            data = unit_index.build(attesting_ids=[], candidates={key: "supported"}, links=links,
                                    verified_links=links, ledger_current={pass_id})
        unit = unit_index.resolve(data)[key]
        self.assertEqual(unit["scientific_executed"], [pass_id])
        self.assertEqual(unit["state"]["scientific"], "current")
        self.assertEqual(unit["state"]["calibration_evidence"], "not_applicable")

    def test_a_cited_kernel_pass_backs_only_a_unit_that_publishes_no_result(self):
        kernel = "antecedent-contract::lib::ledger::union_matches_the_hand_count"
        facade = "antecedent::suite_01::ledger::union_matches_the_hand_count"
        contract = ("capability", "ledger.contract")
        publisher = ("graphless", "design:kind:method")
        sources = {contract: {"support_unit": False},
                   publisher: {"calibration_reason": "no_interval_reported"}}
        cases = [
            (contract, kernel, "current", [kernel]),
            (contract, facade, "flagged", []),
            (publisher, kernel, "flagged", []),
        ]
        for key, pass_id, science, executed in cases:
            links = {"passes": {pass_id: {"cited": [list(key)]}}, "records": {}, "unadmitted_records": []}
            with (
                self.subTest(unit=key, check=pass_id),
                patch("evidence_residue.claim_sources", return_value={key: sources[key]}),
                patch("evidence_residue.load_resolutions", return_value=[]),
                patch("evidence_baseline.load", return_value={"items": []}),
                patch.object(unit_index, "read", return_value={}),
                patch.object(unit_index, "cited_passes", return_value={key: {pass_id}}),
                patch.object(unit_index, "recorded_scientific_passes", return_value={pass_id}),
                earned(links),
            ):
                data = unit_index.build(attesting_ids=[], candidates={key: "supported"}, links=links,
                                        verified_links=links, ledger_current={pass_id})
                unit = unit_index.resolve(data)[key]
                self.assertEqual(unit["scientific_current"], [pass_id])
                self.assertEqual(unit["scientific_executed"], executed)
                self.assertEqual(unit["state"]["scientific"], science)

    def test_retained_citations_follow_the_claim_source(self):
        kernel = "antecedent-model::typed::refit_matches_the_target_fit"
        facade = "antecedent::suite_09::typed::refit_is_carried"
        old, new = ("capability", "typed.transport"), ("capability", "typed.composition")
        retained = {kernel: {"cited": [list(old)]}, facade: {"cited": [list(old)]},
                    "antecedent-model::typed::uncited": {"cited": [list(old)]},
                    "antecedent-model::typed::returned": {"returned": [list(old)]}}
        required = {new: {kernel, facade, "antecedent-model::typed::returned"}}
        self.assertEqual(unit_index.current_citations(retained, required), {
            kernel: {"cited": [list(new)]},
            facade: {},
            "antecedent-model::typed::uncited": {},
            "antecedent-model::typed::returned": {"returned": [list(old)]},
        })
        self.assertEqual(unit_index.current_citations({}, required)[kernel], {"cited": [list(new)]})

    def test_historical_resolution_cannot_transfer_current_performance(self):
        source = ("graphless", "design:kind:source")
        migrated = ("graphless", "design:kind:successor")
        claim = {"calibration_reason": "no_interval_reported"}
        record = {"id": "cov.point", "interval_method": "none", "test": "crates/c/tests/t.rs::point"}
        resolution = {"kind": "same", "units": [":".join(migrated)], "evidence": "record:cov.point"}
        links = {"passes": {}, "records": {"cov.point": {"returned": [list(source)]}},
                 "unadmitted_records": []}
        with (
            patch("evidence_residue.claim_sources",
                  return_value={source: {**claim, "coverage_records": ["cov.point"]}, migrated: claim}),
            patch("evidence_residue.load_resolutions", return_value=[resolution]),
            patch("evidence_residue.resolution_problems", return_value=[]),
            patch("evidence_baseline.load", return_value={"items": []}),
            patch.object(unit_index, "read", return_value={"record": [record]}),
        ):
            data = unit_index.build(support=False, attesting_ids=["cov.point"], links=links,
                                    verified_links=links)
        index = unit_index.resolve(data)
        self.assertEqual(index[source]["calibration_current"], ["cov.point"])
        self.assertEqual(index[source]["state"]["calibration_evidence"], "current")
        self.assertEqual(index[migrated]["calibration"], ["cov.point"])
        self.assertEqual(index[migrated]["calibration_current"], [])
        self.assertEqual(index[migrated]["state"]["calibration_evidence"], "flagged")

    def test_migrated_selector_cannot_grant_current_credit_through_smoke(self):
        key = ("matrix", "InterventionResponse/Dag/explicit/Frequentist/none")
        cell = dict(zip(gate_support.CELL_AXES, key[1].split("/"), strict=True))
        test = "crates/c/tests/t.rs::response"
        old = {"id": "cov.old", "interval_method": "analytic_se", "test": test}
        links = {"passes": {}, "records": {old["id"]: {"returned": [list(key)]}}}
        definition = {"cov.new": {"test": test}}
        rust_group = {"assays": [(":".join(key), "response", "cov.new")], "label": "t: response"}
        with (
            patch("evidence_residue.claim_sources", return_value={key: cell}),
            patch("evidence_residue.load_resolutions", return_value=[]),
            patch("evidence_baseline.load", return_value={"items": []}),
            patch("collect_coverage_records.source_assays", return_value=definition),
            patch("calibration_source_groups.source_groups", return_value={1: rust_group}),
            patch.object(unit_index, "read", return_value={"record": [old]}),
        ):
            data = unit_index.build(support=False, attesting_ids=[old["id"]],
                                    links=links, verified_links=links)
        unit = unit_index.resolve(data)[key]
        self.assertEqual(unit["calibration"], [old["id"]])
        self.assertEqual(unit["calibration_current"], [])
        self.assertEqual(unit["performance_assays"], {"cov.new": "owed"})



class CitedChecksAreRows(unittest.TestCase):
    def test_temporal_modality_references_preserve_the_earlier_exact_cell(self):
        key = "panel_temporal_effect_dag"
        primary = dict(zip(unit_index.CELL_AXES,
                           ("PulseEffect", "TemporalDag", "explicit", "Frequentist", "none"),
                           strict=True))
        expanded = {**primary, "query": "SustainedEffect", "structure": "accepted",
                    "inference": "Bayesian", "validation": "full"}
        for cell, expected in [(primary, "panel_stacked_estimate_with_cluster_se"),
                               (expanded, "panel_dag_effect_validation_known_truth")]:
            with self.subTest(cell=cell):
                binding = unit_index.construction_binding(cell, key)
                self.assertEqual(binding["exact_check"].rsplit("::", 1)[1], expected)
        self.assertIsNone(unit_index.construction_binding({**expanded, "query": "ResponseCurve"}, key))

    def test_every_rust_check_the_rule_cites_is_a_scientific_row(self):
        """A cited check with no scientific row could never earn its record."""
        import scientific_records

        rows = {(r["evidence_test"], r["evidence_assertion"])
                for r in scientific_records.all_scientific_rows(gate_support.ROOT)}
        cited = {(r["evidence_test"], r["evidence_assertion"]) for r in gate_support.cited_checks()
                 if r["evidence_test"].endswith(".rs")}
        self.assertTrue(cited)
        self.assertEqual(cited - rows, set())


class CitationsResolveToTheirDefiningFile(unittest.TestCase):
    """The generator's calibration-simulation exclusion and the cited-test gate key a citation
    on the file that defines the test, so a citation by module file and one by child module
    file name the same test."""

    def test_a_module_file_citation_resolves_to_the_child_module_file(self):
        import tempfile
        from pathlib import Path

        import test_evidence

        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / "value.rs"
            parent.write_text("pub fn own() {}\n#[cfg(test)]\nmod tests;\nmod other;\n", encoding="utf-8")
            (Path(tmp) / "value").mkdir()
            (Path(tmp) / "value" / "tests.rs").write_text(
                "use super::*;\n#[test]\nfn child_check() {}\n#[test]\nfn twice() {}\n",
                encoding="utf-8",
            )
            (Path(tmp) / "value" / "other.rs").write_text("fn twice() {}\n", encoding="utf-8")
            child = test_evidence.rust_defining_file(parent, "child_check")
            self.assertEqual(child.resolve(), (Path(tmp) / "value" / "tests.rs").resolve())
            self.assertEqual(test_evidence.rust_defining_file(parent, "own"), parent)
            self.assertIsNone(test_evidence.rust_defining_file(parent, "twice"), "ambiguous child")
            self.assertIsNone(test_evidence.rust_defining_file(parent, "absent"))

    def test_the_generator_refuses_a_simulation_cited_by_its_module_file(self):
        import generate_graphless_support as graphless
        import test_evidence

        simulation = next(
            r for r in test_evidence.registered_calibration_simulations()
            if r["evidence_test"] == "crates/antecedent-estimate/src/policy_value/tests.rs"
        )
        citation = f"crates/antecedent-estimate/src/policy_value.rs::{simulation['evidence_assertion']}"
        source = graphless.citation_source(citation)
        self.assertEqual(source, (simulation["evidence_test"], simulation["evidence_assertion"]))
        self.assertIn(source, graphless.calibration_simulations())
        row = next(r for r in graphless.load_rows() if r["family"] == "policy_value")
        with (
            patch.object(graphless, "load_toml", return_value={"support": [{**row, "known_truth_test": citation}]}),
            self.assertRaisesRegex(ValueError, "is a calibration simulation"),
        ):
            graphless.load_rows()

    def test_the_gate_resolves_and_excludes_by_the_defining_file(self):
        import generate_graphless_support as graphless

        cited = gate_support.graphless_cited()
        self.assertEqual(len(cited), len(set(cited)))
        for path, function in cited:
            relative = path.relative_to(gate_support.ROOT).as_posix()
            self.assertNotIn((relative, function), graphless.calibration_simulations(), relative)
            self.assertEqual(gate_support.test_evidence.rust_defining_file(path, function), path)
        simulation = sorted(graphless.calibration_simulations())[0]
        found = gate_support.graphless_cited_problems(
            [(gate_support.ROOT / simulation[0], simulation[1])], graphless.calibration_simulations()
        )
        self.assertEqual(len(found), 1)
        self.assertIn("calibration simulation is excluded", found[0])


class TransportRegistryCorruptionsFail(unittest.TestCase):
    """Each narrow corruption of the committed transport registry, alone, adds a failure."""

    CASES = {
        "missing counterexample": (
            r'^id = "transport_budget_refusal\.counterexample"$[\s\S]*?^limits.*$\n', ""),
        "unknown assertion": (
            r"exhausted_identification_budget_is_an_error_never_a_negative_witness", "no_such_test"),
        "counterexample reuses positive": (
            r"two_population_district_recursion_fails_truth_under_kernel_population_substitution",
            "three_node_selection_graphs_agree_with_full_experimental_oracle"),
        "unlabelled evidence class": (
            r'^evidence_class = "theoretical_witness"', 'evidence_class = "proof"'),
    }

    def test_each_corruption_adds_a_failure(self):
        import re

        registry = gate_support.ROOT / "assurance/support/transport_stages.toml"
        text = registry.read_text(encoding="utf-8")
        baseline = set(gate_support.transport_problems(registry))
        with TemporaryDirectory() as tmp:
            for label, (pattern, replacement) in self.CASES.items():
                with self.subTest(label=label):
                    broken = re.sub(pattern, replacement, text, flags=re.M)
                    self.assertNotEqual(broken, text, f"corruption {label!r} changed nothing")
                    case = Path(tmp) / "case.toml"
                    case.write_text(broken, encoding="utf-8")
                    added = set(gate_support.transport_problems(case)) - baseline
                    self.assertTrue(added, f"{label!r} passed the transport contract")


class CapabilityRecordChecks(unittest.TestCase):
    def test_prerequisite_and_ledger_checks_fail_on_broken_input(self):
        import check_evidence_ledger
        import check_prerequisites

        check_prerequisites.self_test()
        check_evidence_ledger.self_test()

    def test_ordinary_structure_refuses_synthetic_overrides(self):
        for name in gate_support.CAPABILITY_OVERRIDES:
            with self.subTest(name=name), patch.dict("os.environ", {name: "override"}), \
                    patch.object(gate_support, "start_capability_checks") as started:
                found = gate_support.structure_problems()
                self.assertEqual(found, [f"capability records: {name} is not allowed for ordinary checks"])
                started.assert_not_called()

    def test_a_failing_capability_check_reports_its_failures(self):
        class Done:
            def __init__(self, code, out):
                self.returncode, self.out = code, out

            def communicate(self):
                return self.out, None

        found = gate_support.capability_problems([
            ("ok.py", Done(0, "fine\nall checked\n")),
            ("records.py", Done(1, "Capability record gate FAILED:\n - r: broken [rule]\n")),
            ("silent.py", Done(2, "")),
        ])
        self.assertEqual(found, ["records.py: r: broken [rule]", "silent.py: exit 2"])


if __name__ == "__main__":
    unittest.main()
