"""Regression checks for portable trace attribution, source currency and missing runs."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path

_assurance_sys.path.extend(
    str(root / directory)
    for here in (_assurance_path(__file__).resolve(),)
    for root in (here.parents[2 if here.parent.name in {"measurement", "verification", "identity"} else 1],)
    for directory in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity")
    if str(root / directory) not in _assurance_sys.path
)

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import evidence_links as links
from evidence_trace_receipts import TraceInputs, digest, observations
from test_verification_records import Fixture


class SourceTests(Fixture):
    def test_inflight_addition_to_nested_dependency_source_invalidates_build(self):
        self.write("crates/leaf/src/nested/first.rs", "fn first() {}")
        with patch("evidence_fingerprint.load_metadata", return_value=self.metadata):
            inputs = TraceInputs(self.root)
        inputs.target_key("top", self.root / "crates/top/tests/t.rs", (), [], [], {})
        inputs.check_unchanged()
        self.write("crates/leaf/src/nested/second.rs", "fn second() {}")
        with self.assertRaisesRegex(ValueError, "trace inputs changed"):
            inputs.check_unchanged()

    def test_key_binds_dependencies_but_reuses_unrelated_targets(self):
        src = self.root / "crates/top/tests/t.rs"
        def key():
            with patch("evidence_fingerprint.load_metadata", return_value=self.metadata):
                inputs = TraceInputs(self.root)
            return inputs.target_key("top", src, (), ["check_top"], [], {})
        original = key()
        self.write("crates/other/src/lib.rs", "fn other() { }")
        self.assertEqual(key(), original)
        self.write("crates/leaf/src/lib.rs", "fn new_leaf() { }")
        self.assertNotEqual(key(), original)
        other = key()
        self.write("crates/top/tests/t.rs", "#[test] fn check_new() {}")
        self.assertNotEqual(key(), other)

    def test_a_path_helper_binds_only_the_directories_its_callers_name(self):
        self.write("crates/leaf/src/lib.rs",
                   "use std::path::{Path, PathBuf};\n"
                   "pub fn conformance_dir(relative: &str) -> PathBuf {\n"
                   '    Path::new(env!("CARGO_MANIFEST_DIR"))\n'
                   '        .join("../../assurance/verification/conformance")\n'
                   "        .join(relative)\n}\n")
        self.write("crates/top/tests/t.rs",
                   "use leaf::{conformance_dir};\n"
                   '#[test]\nfn check_top() { let _ = conformance_dir("a").join("expected.json"); }\n')
        src = self.root / "crates/top/tests/t.rs"

        def key():
            with patch("evidence_fingerprint.load_metadata", return_value=self.metadata):
                inputs = TraceInputs(self.root)
            return inputs.target_key("top", src, (), [], [], {})

        original = key()
        self.write("assurance/verification/conformance/b/expected.json", '{"x": 3}')
        self.assertEqual(key(), original)
        self.write("assurance/verification/conformance/a/expected.json", '{"x": 4}')
        self.assertNotEqual(key(), original)
        # Any use other than a literal call binds the whole directory.
        self.write("crates/top/tests/t.rs",
                   "use leaf::conformance_dir;\n"
                   '#[test]\nfn check_top() { let _ = conformance_dir(&format!("{}", "a")); }\n')
        dynamic = key()
        self.write("assurance/verification/conformance/b/expected.json", '{"x": 5}')
        self.assertNotEqual(key(), dynamic)


class ReceiptTests(unittest.TestCase):
    def test_trace_snapshot_uses_no_release_measurement_records(self):
        import generate_support_matrix_docs as generator

        def structural(directory):
            for name in ("support_matrix.json", "unit_support_status.json"):
                (directory / name).write_text("{}\n", encoding="utf-8")

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(generator, "write_attribution_snapshots", side_effect=structural),
            patch.object(generator, "load", side_effect=AssertionError("trace consulted the release ledger")),
        ):
            folder = Path(directory)
            links.attribution_snapshots(folder)
            self.assertEqual((folder / "coverage_records.json").read_text(encoding="utf-8"),
                             links.render(generator.coverage_snapshot(attesting_ids=[], records=[])))

    def test_scored_publications_need_no_second_smoke_run(self):
        rows = [
            {"id": "cov.scored", "test": "scored.rs::assay", "result_unit": ["capability", "owner"]},
            {"id": "cov.diagnostic", "test": "diagnostic.rs::assay"},
            {"id": "cov.legacy", "test": "legacy.rs::assay"},
        ]
        ledgers = {"verification_records": [], "coverage_records": rows}
        measured = {"cov.scored": {"returned": [["capability", "owner"]]}, "cov.diagnostic": {}}
        links.selectors_by_target.cache_clear()
        self.addCleanup(links.selectors_by_target.cache_clear)
        with (
            patch.object(links, "registry", side_effect=ledgers.__getitem__),
            patch.object(links, "measurement_receipt_links", return_value=measured),
            patch.object(links, "coverage_test", return_value=("legacy", "assay")),
            patch.object(links, "cited_units", return_value={}),
            patch.object(links, "claimable_units", return_value={"capability\towner"}),
            patch("evidence_audit.all_verification_rows", return_value=[]),
        ):
            self.assertEqual(links.wanted_targets(), ["legacy"])
            projection, problems = links.project({})
        self.assertEqual(problems, [])
        self.assertEqual(projection["unadmitted_records"], ["cov.diagnostic"])
        self.assertEqual(links.unpack(projection)["records"], {
            "cov.scored": {"executed": [("capability", "owner")], "returned": [("capability", "owner")]},
            "cov.diagnostic": {}, "cov.legacy": {},
        })

    def test_standalone_return_supplies_only_the_exact_unit_witness(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "standalone.tsv"
            path.write_text(
                "unit\tsuite\ttarget\tcapability\texact\tsupported\n"
                "unit\tsuite\ttarget\tcapability\tneighbor\tsupported\n"
                "unit-return\tsuite\ttarget\tcapability\texact\n",
                encoding="utf-8",
            )
            report = observations(path, "suite", {"target"})
        self.assertEqual(report["routes"], {})
        entry = links.linked(report["tests"]["target"])
        self.assertEqual(entry["returned"], {"capability\texact"})

    def test_a_marked_return_carries_no_product_and_an_unmarked_one_a_value(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "products.tsv"
            path.write_text(
                "product\tsuite\ttarget\tcapability\tdecision\tnone\n"
                "interval\tsuite\ttarget\tcapability\tdecision\tnone\n"
                "unit-return\tsuite\ttarget\tcapability\tdecision\n"
                "product\tsuite\ttarget\tcapability\treceipt\tnone\n"
                "route\tsuite\ttarget\tReceiptRoute\tcapability\treceipt\n"
                "unit-return\tsuite\ttarget\tcapability\testimate\n"
                "product\tsuite\ttarget\tcapability\tmixed\tnone\n"
                "unit-return\tsuite\ttarget\tcapability\tmixed\n"
                "unit-return\tsuite\ttarget\tcapability\tmixed\n",
                encoding="utf-8",
            )
            report = observations(path, "suite", {"target"})
        self.assertEqual(report["products"], {
            "capability\tdecision": ["none"],
            "capability\treceipt": ["none"],
            "capability\testimate": ["value"],
            "capability\tmixed": ["none", "value"],
        })
        self.assertEqual(report["tests"]["target"]["returned"],
                         ["capability\tdecision", "capability\testimate", "capability\tmixed",
                          "capability\treceipt"])

    def test_diagnostic_return_observes_the_route_without_crediting_its_owner(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "event.tsv"
            path.write_text(
                "unit\tsuite\ttarget\tmatrix\tbase\tsupported\n"
                "route-diagnostic\tsuite\ttarget\tKnownRoute\tmatrix\tbase\tmatrix\tbase\n",
                encoding="utf-8",
            )
            report = observations(path, "suite", {"target"})
        self.assertEqual(report["routes"], {"KnownRoute": ["matrix\tbase"]})
        self.assertNotIn("returned", report["tests"]["target"])
        self.assertEqual(report["tests"]["target"]["refused"], ["matrix\tbase"])
        self.assertFalse(links.linked(report["tests"]["target"])["executed"])

    def test_binding_receipts_cannot_credit_a_rust_product(self):
        selector = "tests/test_binding.py::test_result"
        ledgers = {"verification_records": [{"test": selector, "passed": True}],
                   "coverage_records": [{"test": "python/" + selector, "id": "cov.binding"}]}
        with patch.object(links, "registry", side_effect=ledgers.__getitem__), \
                patch.object(links, "cited_units", return_value={}), \
                patch.object(links, "claimable_units", return_value=set()):
            projected, problems = links.project({})
        self.assertEqual(problems, [])
        decoded = links.unpack(projected)
        self.assertFalse(decoded["passes"].get(selector))
        self.assertFalse(decoded["records"].get("cov.binding"))

    def test_outside_graphless_scope_does_not_observe_or_credit_a_publication(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "trace.tsv"
            path.write_text(
                "route-outside-graphless-scope\tsuite\ttarget\tScopeDeclined\n"
                "route\tsuite\ttarget\tMissingPublisher\t-\t-\n",
                encoding="utf-8",
            )
            report = observations(path, "suite", {"target"})
        self.assertEqual(report["tests"]["target"]["outside_graphless_scope"], ["ScopeDeclined"])
        self.assertNotIn("ScopeDeclined", report["routes"])
        self.assertEqual(report["unowned_routes"], ["MissingPublisher"])
        self.assertFalse(report["tests"]["target"].get("returned"))

    def test_missing_evidence_is_not_an_observed_refusal(self):
        self.assertEqual(links.record_link({}, "r", set()), ({}, False))
        _, unadmitted = links.record_link({"records": {"r": []}}, "r", set())
        self.assertFalse(unadmitted)
        facts = {"refused": ["matrix\tx"], "records": {"r": []}}
        entry, unadmitted = links.record_link(facts, "r", set())
        self.assertTrue(unadmitted)
        self.assertEqual(entry["refused"], {"matrix\tx"})

    def test_only_a_completed_target_can_supply_a_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "trace.tsv"
            path.write_text("record\tsuite\ta\tr\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no successful test"):
                observations(path, "suite", {"b"})
            facts = observations(path, "suite", {"a"})
            pin = links.compiler_pin()
            toolchain = {"release": pin["release"], "commit-hash": pin["commit"],
                         "host": "fixture", "cargo": "cargo " + pin["release"] + " (fixture)"}
            receipt = {"status": "ok", "inputs": "first", "toolchain": toolchain, **facts}
            receipt["digest"] = digest(receipt)
            self.assertTrue(links.current_receipt(receipt, "first"))
            self.assertFalse(links.current_receipt(receipt, "edited"))
            receipt["tests"]["a"]["records"]["r"] = ["capability\tz"]
            self.assertFalse(links.current_receipt(receipt, "first"))
            receipt["status"] = "timeout"
            receipt["digest"] = digest({k: v for k, v in receipt.items() if k != "digest"})
            self.assertFalse(links.current_receipt(receipt, "first"))

    def test_written_trace_carry_binds_receipt_and_both_build_inputs(self):
        pin = links.compiler_pin()
        receipt = {
            "status": "ok",
            "inputs": "a" * 64,
            "toolchain": {
                "release": pin["release"],
                "commit-hash": pin["commit"],
                "host": "fixture",
                "cargo": "cargo " + pin["release"] + " (fixture)",
            },
            "tests": {"a": {}},
            "routes": {},
            "intervals": {},
            "unowned_routes": [],
        }
        receipt["digest"] = digest(receipt)
        review = {
            "receipt_digest": receipt["digest"],
            "from_source": "a" * 64,
            "to_source": "b" * 64,
        }
        self.assertTrue(links.carried_trace(receipt, "b" * 64, review))
        self.assertFalse(links.carried_trace(receipt, "c" * 64, review))
        self.assertFalse(
            links.carried_trace(receipt, "b" * 64, {**review, "from_source": "c" * 64})
        )
        self.assertFalse(
            links.carried_trace(
                receipt, "b" * 64, {**review, "receipt_digest": "c" * 64}
            )
        )
        self.assertFalse(
            links.carried_trace({**receipt, "tests": {"b": {}}}, "b" * 64, review)
        )
        self.assertTrue(links.current_receipt(receipt, "a" * 64))

    def test_a_timed_out_execution_cannot_supply_partial_events(self):
        listed = subprocess.CompletedProcess([], 0, "fixture: test\n", "")
        ignored = subprocess.CompletedProcess([], 0, "", "")
        timeout = subprocess.TimeoutExpired([], 1, output=b"test fixture ... ok\n")
        with tempfile.TemporaryDirectory() as tmp, patch.object(links, "TRACES", Path(tmp)), \
                patch.object(links, "clean_env", return_value={}), \
                patch.object(links.subprocess, "run", side_effect=[listed, ignored, timeout]):
            receipt = links.run_one("suite", "binary", timeout=1)
        self.assertEqual(receipt["status"], "timeout")
        self.assertNotIn("tests", receipt)

    def test_a_target_with_no_discovered_tests_cannot_supply_a_receipt(self):
        listed = subprocess.CompletedProcess([], 0, "0 tests, 0 benchmarks\n", "")
        with tempfile.TemporaryDirectory() as tmp, patch.object(links, "TRACES", Path(tmp)), \
                patch.object(links.subprocess, "run", return_value=listed) as run:
            receipt = links.run_one("suite", "binary")
        run.assert_called_once()
        self.assertEqual(receipt["status"], "no_tests")
        self.assertNotIn("tests", receipt)

    def test_a_declared_owed_assertion_does_not_credit_a_sibling(self):
        facts = {"refused": ["matrix\tx", "matrix\ty"], "declared": ["matrix\tx"],
                 "returned": ["matrix\tx", "matrix\ty"]}
        self.assertEqual(links.linked(facts)["returned"], {"matrix\tx"})

    def test_an_incidental_decision_cannot_own_a_returned_result(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "trace.tsv"
            path.write_text("route\tsuite\ttest\tR\t-\t-\tmatrix\tother\n"
                            "route\tsuite\ttest\tR\tcapability\tx\n", encoding="utf-8")
            observed = observations(path, "suite", {"test"})
        self.assertEqual(observed["unowned_routes"], ["R"])
        self.assertEqual(observed["routes"]["R"], ["capability\tx"])
        self.assertEqual(observed["tests"]["test"]["returned"], ["capability\tx"])

    def test_refreshing_one_target_preserves_unrelated_attachments_as_history(self):
        a, b = "antecedent::a::check", "antecedent::b::check"
        stored = {"units": ["matrix\told"], "passes": {a: {"executed": [0]}, b: {"executed": [0]}},
                  "records": {}, "intervals": {"matrix\told": ["bootstrap_se"]}, "routes": {}}
        receipt = {"routes": {}, "intervals": {}, "unowned_routes": []}
        projection = {"schema": 2, "units": ["matrix\tnew"], "about": "test",
                      "passes": {a: {"returned": [0]}, b: {}}, "records": {}, "unadmitted_records": []}
        with patch.object(links, "project", return_value=(projection, [])), \
                patch.object(links, "registry", return_value=[]):
            merged = links.publish_subset(stored, {"a": receipt})
            self.assertEqual(links.publish_subset(merged, {"a": receipt}), merged)
        published = links.unpack(merged)
        self.assertEqual(published["intervals"], {})
        self.assertEqual(published["historical_observations"]["intervals"],
                         {"matrix\told": ["bootstrap_se"]})
        self.assertEqual(published["passes"][a], {"returned": [("matrix", "new")]})
        self.assertEqual(published["passes"][b], {"executed": [("matrix", "old")]})
        self.assertEqual(links.current_link_ids(published, links.unpack(projection)), ({a}, set()))

    def test_tallies_and_test_names_are_scoped_to_package_and_target(self):
        receipts = {"suite_01": {"tests": {"x::case": {"records": {"r": []}}}},
                    "other/suite_01": {"tests": {"x::case": {}}}}
        index = links.TestIndex(receipts)
        self.assertEqual(index.match("suite_01", "x::case"), [{"records": {"r": []}}])
        self.assertEqual(index.match("other/suite_01", "x::case"), [{}])
        self.assertEqual(index.match("suite_01", "different::case"), [])

    def test_a_measured_refusal_cannot_calibrate_the_declared_unit(self):
        facts = {"refused": ["capability\tz"], "record_owners": {"r": "capability\tz"}}
        entry, unadmitted = links.record_link(facts, "r", {"capability\tz"})
        self.assertEqual(entry["refused"], {"capability\tz"})
        self.assertNotIn("returned", entry)
        self.assertTrue(unadmitted)

    def test_an_owed_unit_can_be_witnessed_scientifically_on_successful_return(self):
        facts = {"refused": ["matrix\tx"], "returned": ["matrix\tx"], "records": {"r": []}}
        self.assertEqual(links.linked(facts)["returned"], {"matrix\tx"})
        measured, _ = links.record_link(facts, "r", set())
        self.assertNotIn("returned", measured)

    def test_facade_tally_needs_the_returned_output_it_scored(self):
        x, y = "capability\tx", "capability\ty"
        facts = {"executed": [x, y], "returned": [y], "record_owners": {"r": x}}
        with self.assertRaisesRegex(ValueError, "never returned"):
            links.record_link(facts, "r", {x, y})
        kernel = {"records": {"r": [x]}}
        self.assertFalse(any(links.record_link(kernel, "r", {x})[0].values()))
        self.assertEqual(links.record_link(kernel, "r", {x}, facade=False)[0], {"declared": {x}})

    def test_construction_tally_requires_a_source_declared_construction_at_its_cell(self):
        cell = "PulseEffect/TemporalDag/explicit/Frequentist/none"
        axes = dict(zip(
            ("query", "graph_class", "structure", "inference", "validation"),
            cell.split("/"),
            strict=True,
        ))
        with patch("unit_sources.claim_sources", return_value={("matrix", cell): axes}):
            claimable = links.claimable_units()
        exact = f"construction\t{cell}#panel_temporal_effect_dag"
        sibling = f"construction\t{cell}#panel_temporal_response_dag"

        def receipt(owner):
            return {"executed": [owner], "returned": [owner], "record_owners": {"r": owner}}

        self.assertEqual(
            links.record_link(receipt(exact), "r", claimable, measured_owner=exact),
            ({"executed": {exact}, "returned": {exact}}, False),
        )
        with self.assertRaisesRegex(ValueError, "unknown evidence unit"):
            links.record_link(receipt(sibling), "r", claimable, measured_owner=sibling)
        with self.assertRaisesRegex(ValueError, "differs from returned owner"):
            links.record_link(receipt(exact), "r", claimable, measured_owner=sibling)
        # A record that is not current establishes nothing, so the mismatch attaches nothing.
        self.assertEqual(
            links.record_link(receipt(exact), "r", claimable, measured_owner=sibling, current=False),
            ({}, False),
        )

    def test_an_unbound_tally_cannot_inherit_the_test_outputs(self):
        x, y = "capability\tx", "capability\ty"
        for returned in ([x], [x, y]):
            for facade in (False, True):
                with self.subTest(returned=returned, facade=facade):
                    facts = {"executed": returned, "returned": returned,
                             "declared": returned, "records": {"r": []}}
                    entry, unadmitted = links.record_link(facts, "r", {x, y}, facade=facade)
                    self.assertFalse(any(entry.values()))
                    self.assertFalse(unadmitted)
                    data = {"passes": {}, "records": {"r": entry}}
                    self.assertEqual(links.current_link_ids(data, data)[1], set())

    def test_a_kernel_labels_historical_evidence_but_only_its_observed_output_can_attest(self):
        x, y = "capability\tx", "capability\ty"
        def project(facts, owner=None):
            entry, _ = links.record_link(facts, "r", {x, y}, facade=False, measured_owner=owner)
            data = {"passes": {}, "records": {"r": entry}}
            return entry, links.current_link_ids(data, data)[1]
        entry, current = project({"records": {"r": [x]}})
        self.assertEqual(entry, {"declared": {x}})
        self.assertEqual(current, set())
        with self.assertRaisesRegex(ValueError, "never returned"):
            project({"executed": [x, y], "returned": [y], "record_owners": {"r": x}}, x)
        receipt = {"executed": [x, y], "returned": [x, y], "record_owners": {"r": x}}
        self.assertEqual(project(receipt), ({}, set()))
        with self.assertRaisesRegex(ValueError, "differs from returned owner"):
            project(receipt, y)
        entry, current = project(receipt, x)
        self.assertEqual(entry["returned"], {x})
        self.assertEqual(current, {"r"})

    def test_sibling_science_and_calibration_scopes_stay_on_their_own_outputs(self):
        x, y = "capability\tx", "capability\ty"
        facts = {"executed": [x, y], "returned": [x, y], "record_owners": {"r": y}}
        self.assertNotIn("returned", links.verification_link(facts, set()))
        self.assertEqual(links.verification_link(facts, {x})["returned"], {x})
        facts["declared"] = [x]
        self.assertEqual(links.verification_link(facts, set())["returned"], {x})
        self.assertEqual(links.record_link(facts, "r", {x, y}, measured_owner=y)[0]["returned"], {y})
        facts["record_owners"] = {}
        facts["records"] = {"r": [y]}
        self.assertNotIn("returned", links.record_link(facts, "r", {x, y}, measured_owner=y)[0])

    def test_repeated_identical_returns_or_tallies_cannot_hide_a_different_tally(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "trace.tsv"
            event = "record-owner\tsuite\tcase\tr\tcapability\tx\n"
            returned = "unit-return\tsuite\tcase\tcapability\tx\n"
            path.write_text(returned * 2 + event * 2, encoding="utf-8")
            report = observations(path, "suite", {"case"})["tests"]["case"]
            self.assertEqual(report["returned"], ["capability\tx"])
            self.assertEqual(report["record_owners"], {"r": "capability\tx"})
            for conflict in (event.replace("\tx\n", "\ty\n"), "record\tsuite\tcase\tr\n"):
                path.write_text(event + conflict, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "conflicting emissions"):
                    observations(path, "suite", {"case"})


if __name__ == "__main__":
    unittest.main()
