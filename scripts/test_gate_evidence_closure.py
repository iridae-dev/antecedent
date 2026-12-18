"""Closure of the unit index, publisher claims and the open-capability list."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import gate_evidence_closure as closure
import gate_support
import unit_index as ui

CELL = ("matrix", "Q/Dag/explicit/Frequentist/none")
LABEL = f"{CELL[0]}:{CELL[1]}"


def unit(ident, problems):
    made = gate_support.Unit("capability", ident)
    made.problems.extend(problems)
    return made


class Routes(unittest.TestCase):
    ROUTES = ({"Bound", "Decided", "Other"}, {"Bound": "capability\tb"})
    RAN = {"Decided": ["matrix\tx"], "Other": ["capability\ty"], "Bound": ["capability\tb"]}

    def test_every_returnable_route_is_traced_and_owned(self):
        routes, ran = self.ROUTES, self.RAN
        self.assertEqual(closure.route_problems({"routes": ran}, routes), [])
        self.assertEqual(closure.route_problems({"routes": ran, "unowned_routes": ["Other"]}, routes), [
            "route Other: returned a result without a producing unit"])
        self.assertEqual(closure.route_problems({"routes": {"Decided": []}}, routes), [
            "route Decided: returned a result without a producing unit", "route Bound: no traced test executes it",
            "route Other: no traced test executes it"])
        self.assertEqual(closure.route_problems({"routes": {**ran, "Gone": ["matrix\tx"]}}, routes), [
            "route Gone: traced but not a compiled route"])
        self.assertIn("differs from its compiler binding", closure.route_problems(
            {"routes": {**ran, "Bound": ["capability\ty"]}}, routes)[0])
        self.assertNotEqual(closure.route_problems({"routes": ran}, (set(), {})), [])


class Measurement(unittest.TestCase):
    def test_a_stated_reason_must_agree_with_the_published_intervals(self):
        reasons = {CELL: "no_interval_reported", ("matrix", "other"): "boundary_record",
                   ("capability", "c"): "no_interval_reported"}
        published = {CELL: {"bootstrap_se", "analytic_se"}, ("matrix", "other"): {"analytic_se"}}
        self.assertEqual(closure.interval_problems(reasons, published), [
            f"{LABEL}: states no_interval_reported while its publisher returned analytic_se, bootstrap_se intervals"])
        self.assertEqual(closure.interval_problems(reasons, {}), [])
        self.assertEqual(closure.interval_problems({CELL: None}, published, set()), [
            f"{LABEL}: publishes an interval and owes a measurement record or reason"])
        self.assertEqual(closure.interval_problems({CELL: None}, published, {CELL}), [])
        self.assertEqual(closure.interval_problems({CELL: "support_not_admitted"}, published, set()), [])

    def test_reasons_are_derived_for_cells_and_contradictions_fail(self):
        self.assertEqual(ui.measurement_reason("matrix", {}, [], ["none"]), "no_interval_reported")
        self.assertEqual(ui.measurement_reason("graphless", {}, [], ["none"]), "no_interval_reported")
        self.assertEqual(ui.measurement_reason("matrix", {}, []), "estimator_grid_not_measured")
        self.assertIsNone(ui.measurement_reason("matrix", {"interval": ["analytic"]}, ["r"]))
        self.assertEqual(ui.measurement_reason("construction", None, []), "estimator_grid_not_measured")
        self.assertEqual(ui.measurement_reason("graphless", {"measurement_reason": "x"}, []),
                         "estimator_grid_not_measured")
        self.assertEqual(ui.measurement_reason("capability", {"measurement_reason": "x"}, []), "x")
        # A record measuring an interval method shows the unit publishes one, whatever the traces saw.
        self.assertIsNone(ui.measurement_reason("matrix", {}, ["r"], ["none"], interval_measured=True))
        self.assertEqual(ui.measurement_reason("matrix", {}, ["r"], ["none"]), "no_interval_reported")
        unmeasured = {"measurement_reason": "estimator_grid_not_measured"}
        self.assertIsNone(ui.measurement_reason("capability", unmeasured, ["r"]))
        self.assertEqual(ui.measurement_reason("capability", unmeasured, []), "estimator_grid_not_measured")
        index = {
            CELL: {"measurement": [], "measurement_reason": "estimator_grid_not_measured"},
            ("graphless", "g"): {"measurement": ["r1"], "measurement_reason": "estimator_grid_not_measured"},
            ("graphless", "h"): {"measurement": ["r1", "r2"], "measurement_reason": "no_interval_reported"},
            ("capability", "b"): {"measurement": [], "measurement_reason": "boundary_record"},
        }
        sources = {CELL: {"measurement_reason": "estimator_grid_not_measured"}}
        self.assertEqual(closure.reason_problems(index, sources, {"r2"}), [
            "capability:b: states boundary_record and no coverage record measures it",
            "graphless:g: states estimator_grid_not_measured while 1 coverage record(s) measure it",
            "graphless:h: states no_interval_reported while 1 coverage record(s) measure it",
            f"{LABEL}: declares measurement_reason; a cell's reason is derived from its interval "
            "declaration and records",
        ])
        self.assertEqual(closure.reason_problems(index, {}, set())[1:], [
            "graphless:g: states estimator_grid_not_measured while 1 coverage record(s) measure it"])

    def test_published_intervals_come_from_attachments_and_returns(self):
        constructed = ("construction", CELL[1] + "#refit")
        record = {"id": "r1", "interval_method": "bootstrap_se"}
        observed = {"intervals": {"\t".join(CELL): ["none"], "\t".join(constructed): ["bootstrap_se"]}}
        self.assertEqual(closure.published_intervals(
            {CELL: {"measurement": ["r2"]}, constructed: {"measurement": ["r1"]}},
            [record, {"id": "r2", "interval_method": "none"}], observed,
        ), {constructed: {"bootstrap_se"}})
        self.assertEqual(closure.published_intervals({CELL: {"measurement": []}}, [record]), {})
        self.assertEqual(closure.published_intervals(
            {CELL: {"measurement": []}}, [], {"intervals": {"\t".join(CELL): ["none", "bootstrap_se"]}},
        ), {CELL: {"bootstrap_se"}})

    def test_a_point_publisher_owes_performance_evidence(self):
        point = ("capability", "point_fixture")
        self.assertTrue(ui.publishes_product("capability", {
            "id": "point_fixture", "rust_publication": "crates/antecedent/src/support/raw_native.rs",
            "inference_claim": "point_only", "measurement_reason": "no_interval_reported",
        }))
        self.assertFalse(ui.publishes_product("capability", {"id": "not.lowered"}))
        self.assertFalse(ui.publishes_product("matrix", None))
        point_unit = {"publishes_product": True, "state": {"measurement_evidence": "owed"}}
        refusal_unit = {"publishes_product": False, "state": {"measurement_evidence": "not_applicable"}}
        self.assertEqual(closure.performance_problems({point: point_unit, CELL: refusal_unit}), [
            "capability:point_fixture: output performance evidence owed"])

    def test_crate_source_never_states_measurement_as_a_literal(self):
        for line in ('measurement: "not_measured",', 'pub const X_MEASUREMENT: &str = "not_measured";',
                     '|| wire.measurement != "not_measured"', '("measurement", "not_measured".to_owned()),',
                     '"measurement":"not_measured"'):
            self.assertTrue(closure.MEASUREMENT_LITERAL.search(line), line)
        for line in ('Self::NotMeasured => "not_measured",', '"calibrated" | "not_measured"',
                     'pub const NOT_MEASURED: &str = "not_measured";'):
            self.assertFalse(closure.MEASUREMENT_LITERAL.search(line), line)
        source = 'a\n#[cfg(test)]\nmod tests {\n    fn f() { x }\n}\nb\n'
        self.assertEqual(closure.without_test_modules(source).splitlines()[5], "b")
        self.assertNotIn("x", closure.without_test_modules(source))


class Verification(unittest.TestCase):
    CHECK = "crate::target::independent_check"

    def test_a_supported_unit_needs_a_current_pass_that_exercised_it(self):
        check = self.CHECK
        probe = {"verification": [], "verification_current": [],
                 "state": {"support": "not_supported", "verification": "owed"}}
        self.assertEqual(closure.verification_problems({CELL: probe}, {check}, {CELL}), [
            f"{LABEL}: current verification evidence owed",
            f"verification pass {check}: referenced by no unit or verified operation",
        ])
        self.assertEqual(closure.verification_problems({CELL: probe}, {check}, {CELL}, {check}), [
            f"{LABEL}: current verification evidence owed",
        ])
        self.assertEqual(ui.verification_state({check}, set(), set(), set()), ("owed", {check}))
        current = dict(probe, verification=[check], verification_current=[check], verification_executed=[check],
                       state={"support": "supported", "verification": "current"})
        self.assertEqual(closure.verification_problems({CELL: current}, {check}, {CELL}), [])
        self.assertEqual(
            closure.verification_problems({CELL: dict(current, verification_executed=[])}, {check}, {CELL}),
            [f"{LABEL}: supported without a current verification pass that exercised this unit"])
        self.assertEqual(ui.verification_state({check}, {check}, {check}, {check}), ("current", set()))
        self.assertEqual(ui.verification_state({check}, {"other"}, {"other"}, {"other"}), ("current", set()))
        self.assertEqual(ui.verification_state({check}, {check}, set(), set()), ("flagged", {check}))
        stale = dict(current, verification_current=[], state={"support": "not_supported", "verification": "flagged"})
        self.assertEqual(closure.verification_problems({CELL: stale}, {check}, {CELL}), [
            f"{LABEL}: current verification evidence owed"])
        self.assertIn(f"{LABEL}: {check} has no passing verification record",
                      closure.verification_problems({CELL: current}, set(), {CELL}))

    def test_a_construction_unit_follows_its_estimator(self):
        weighted_cell = "InterventionResponse/Dag/explicit/Frequentist/none"
        base = dict(zip(ui.CELL_AXES, weighted_cell.split("/"), strict=True))
        construction = ("construction", f"{weighted_cell}#weighted_or_dependent_cell_aipw_interval")
        source = ("matrix", weighted_cell)
        self.assertIn(construction, ui.construction_units({source: {**base, "estimators": ["cell.aipw"]}}))
        self.assertNotIn(construction, ui.construction_units(
            {source: {**base, "estimators": ["response.intervention_gcomp"]}}))


class PublisherClaims(unittest.TestCase):
    def test_a_calibration_declaration_is_a_record_a_reason_or_no_interval(self):
        interval = {"inference_claim": "95% interval"}
        self.assertFalse(closure.declares_measurement(interval))
        self.assertTrue(closure.declares_measurement(interval, measured=True))
        self.assertTrue(closure.declares_measurement(interval, reason="estimator_grid_not_measured"))
        self.assertTrue(closure.declares_measurement(interval, reason="no_interval_reported"))
        # A record list on a row is not a declaration: the unit index links records.
        self.assertFalse(closure.declares_measurement({**interval, "coverage_records": ["cov.x"]}))
        self.assertTrue(closure.declares_measurement({"inference_claim": "point estimate"}))
        self.assertTrue(closure.declares_measurement({"inference_claim": "identified set of offsets on the dataset"}))
        self.assertFalse(closure.declares_measurement({"inference_claim": "a credible set"}))
        self.assertFalse(closure.declares_measurement({"inference_claim": "effect_pointwise_95_student_interval"}))
        self.assertFalse(closure.declares_measurement({"routes": [{"claim": "interval"}]}))
        self.assertTrue(closure.declares_measurement({"routes": [{"claim": "assumption_range"}]}))
        self.assertTrue(closure.declares_measurement({"routes": [{"claim": "structural_envelope"}]}))

    def test_the_index_supplies_record_counts_and_reasons(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "assurance").mkdir()
            (root / "assurance" / "unit_index.json").write_text(json.dumps({"units": [
                {"kind": "graphless", "id": "a:b", "measurement": [0], "measurement_reason": None},
                {"kind": "matrix", "id": "c", "measurement": [], "measurement_reason": "no_interval_reported"},
            ]}), encoding="utf-8")
            self.assertEqual(closure.indexed_measurement(root), {
                ("graphless", "a:b"): (1, None), ("matrix", "c"): (0, "no_interval_reported")})


class OpenCapabilities(unittest.TestCase):
    def test_meaningful_cells_without_a_recipe_are_open(self):
        import derived_units
        from unit_index import recipe_refusal_text

        cell = "TransportQuery/TemporalDag/explicit/Frequentist/none"
        detail = "support_recipe.static_design_on_temporal_graph"
        with patch.object(derived_units, "refused", return_value={cell: detail}):
            items = closure.open_items(gate_items=[])
        self.assertIn(("matrix", cell, recipe_refusal_text()[detail]), items)

    def test_lists_unsupported_units_with_the_gates_reasons(self):
        result = {
            "capabilities": [
                unit("a.supported", []),
                unit("b.no_provenance", ["no provenance: names nothing", "no provenance: names nothing"]),
                unit("c.no_check", ["no independent check: no truth or parity fixture"]),
            ]
        }
        with patch.object(gate_support, "evaluate", return_value=result) as evaluate:
            items = closure.gate_unsupported_capabilities()
        evaluate.assert_called_once_with(evidence_only=True)
        self.assertEqual(items, [
            ("capability", "b.no_provenance", "no provenance: names nothing"),
            ("capability", "c.no_check", "no independent check: no truth or parity fixture"),
        ])

    def test_a_declared_open_record_is_not_listed_twice(self):
        declared = {"id": "x.declared", "closed_question": "q", "guarantee": "g"}
        real = closure.load_toml

        def fake(path):
            if path.name == "capability_records.toml":
                return {"record": [declared]}
            return real(path)

        with patch.object(closure, "load_toml", side_effect=fake):
            items = closure.open_items(
                gate_items=[("capability", "x.gate_only", "no provenance"), ("capability", "x.declared", "dup")]
            )
        ids = [i[1] for i in items if i[0] == "capability"]
        self.assertNotIn("x.declared", ids)
        self.assertIn(("closed", "x.declared", "q"), items)
        self.assertEqual(ids.count("x.gate_only"), 1)

    def test_require_zero_fails_on_an_open_unit_and_passes_when_nothing_is_open(self):
        cases = [
            ("a gate-unsupported unit fails", [("capability", "u", "no provenance")], 1),
            ("a closed question has no unit to verify", [("closed", "q", "no recipe")], 0),
            ("a meaningful cell without a recipe fails", [("matrix", "c", "no recipe")], 1),
            ("nothing open passes", [], 0),
        ]
        for name, open_items, expected in cases:
            with self.subTest(name):
                out = io.StringIO()
                with patch.object(closure, "open_items", return_value=open_items), redirect_stdout(out):
                    self.assertEqual(closure.main(["--require-zero"]), expected, name)
                    if open_items:
                        # Listing without --require-zero reports the same items without failing.
                        self.assertEqual(closure.main(["--open"]), 0)
                if expected:
                    kind, ident, reason = open_items[0]
                    self.assertIn(f"{kind:12s} {ident}: {reason}", out.getvalue())

    def test_modes_are_exclusive(self):
        with patch("sys.stderr", io.StringIO()):
            self.assertEqual(closure.main(["--open", "--require-zero"]), 2)
        with patch.object(closure, "unit_claim_problems", return_value=["estimator e: claim is owed"]), \
                patch("sys.stderr", io.StringIO()) as err:
            self.assertEqual(closure.main(["--claims"]), 1)
        self.assertIn("unit claims: estimator e: claim is owed", err.getvalue())


class IntervalMethodCoverage(unittest.TestCase):
    SOURCE = """
        pub const fn as_str(self) -> &'static str {
            match self {
                Self::AnalyticSe => "analytic_se",
                Self::BootstrapSe => "bootstrap_se",
                Self::None => "none",
            }
        }
        #[cfg(test)]
        mod tests { Self::Hidden => "hidden" }
    """

    def test_a_method_needs_a_record_or_a_reason(self):
        table = {"records": [{"interval_method": "analytic_se"}],
                 "interval_method_reasons": [{"method": "BootstrapSe", "reason": None},
                                             {"method": "None", "reason": "no interval"}]}
        self.assertEqual(closure.interval_method_problems(self.SOURCE, table), [
            "IntervalMethod::BootstrapSe: needs a coverage record or an interval_method_reasons "
            "reason"])
        table["interval_method_reasons"][0]["reason"] = "not measured"
        self.assertEqual(closure.interval_method_problems(self.SOURCE, table), [])


if __name__ == "__main__":
    unittest.main()
