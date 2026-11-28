"""Regression checks for portable trace attribution, source currency and missing runs."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import evidence_links as links
from evidence_trace_receipts import TraceInputs, digest, observations
from test_scientific_records import Fixture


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


class ReceiptTests(unittest.TestCase):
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

    def test_point_measurement_requires_matching_producer_and_prescribed_assay(self):
        test = "python/tests/cases.py::measure"
        record = {"test": test, "id": "cov.example", "dependency_manifest": "stored"}
        claims = {("direct", "first"): {"performance": test.split("::")}}
        receipt = {"schema": "python-direct-v1", "execution": "exact-performance",
                   "record_id": record["id"], "selector": test.removeprefix("python/"), "units": ["first"]}
        from unittest.mock import Mock
        checker = Mock()
        checker.prior_receipt.return_value = {"direct_python": receipt}
        self.assertEqual(links.direct_measurement_link(record, claims, checker), {"returned": {"direct\tfirst"}})
        for field, value in (("units", ["other"]), ("record_id", "another"), ("execution", "exact-assertion")):
            with patch.dict(receipt, {field: value}):
                self.assertEqual(links.direct_measurement_link(record, claims, checker), {})
        self.assertEqual(links.direct_measurement_link(record, {("direct", "first"): {}}, checker), {})

    def test_direct_receipt_must_witness_the_exact_current_binding(self):
        selector = "python/tests/test_fixture.py::test_exact"
        claim = {"evidence_test": selector.split("::")[0], "evidence_assertion": "test_exact"}
        rows = [{"test": selector, "passed": True, "fingerprint": "a" * 64}]
        claims = {("direct", "first"): claim, ("direct", "second"): claim}
        receipt = {"schema": "python-direct-v1", "execution": "exact-assertion",
                   "selector": selector, "units": ["first"]}
        with patch("evidence_fingerprint.locate", return_value={"selector": selector}), \
                patch("evidence_manifests.Checker") as mock:
            mock.return_value.prior_receipt.return_value = {"direct_python": receipt}
            self.assertEqual(links.direct_returned_units(rows, claims), {})
            receipt["units"].append("second")
            self.assertEqual(links.direct_returned_units(rows, claims),
                             {selector: {"direct\tfirst", "direct\tsecond"}})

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
            path.write_text("record\tsuite\ta\tr\n")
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

    def test_a_declared_owed_assertion_does_not_credit_a_sibling(self):
        facts = {"refused": ["matrix\tx", "matrix\ty"], "declared": ["matrix\tx"],
                 "returned": ["matrix\tx", "matrix\ty"]}
        self.assertEqual(links.linked(facts)["returned"], {"matrix\tx"})

    def test_an_incidental_decision_cannot_own_a_returned_result(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "trace.tsv"
            path.write_text("route\tsuite\ttest\tR\t-\t-\tmatrix\tother\n"
                            "route\tsuite\ttest\tR\tcapability\tx\n")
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
        facts = {"refused": ["capability\tz"], "records": {"r": ["capability\tz"]}}
        entry, unadmitted = links.record_link(facts, "r", {"capability\tz"})
        self.assertEqual(entry["refused"], {"capability\tz"})
        self.assertFalse(entry["declared"])
        self.assertFalse(entry["executed"])
        self.assertTrue(unadmitted)

    def test_an_owed_unit_can_be_witnessed_scientifically_on_successful_return(self):
        facts = {"refused": ["matrix\tx"], "returned": ["matrix\tx"], "records": {"r": []}}
        self.assertEqual(links.linked(facts)["returned"], {"matrix\tx"})
        measured, _ = links.record_link(facts, "r", set())
        self.assertFalse(measured["returned"])

    def test_facade_tally_needs_the_returned_output_it_scored(self):
        x, y = "capability\tx", "capability\ty"
        facts = {"executed": [x, y], "returned": [y], "records": {"r": [x]}}
        with self.assertRaisesRegex(ValueError, "never returned"):
            links.record_link(facts, "r", {x, y})
        kernel = {"records": {"r": [x]}}
        with self.assertRaisesRegex(ValueError, "without executing"):
            links.record_link(kernel, "r", {x})
        self.assertEqual(links.record_link(kernel, "r", {x}, facade=False)[0], {"declared": {x}})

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
        def project(facts):
            entry, _ = links.record_link(facts, "r", {x, y}, facade=False)
            data = {"passes": {}, "records": {"r": entry}}
            return entry, links.current_link_ids(data, data)[1]
        entry, current = project({"records": {"r": [x]}})
        self.assertEqual(entry, {"declared": {x}})
        self.assertEqual(current, set())
        with self.assertRaisesRegex(ValueError, "never returned"):
            project({"executed": [x, y], "returned": [y], "records": {"r": [x]}})
        entry, current = project({"executed": [x, y], "returned": [x, y], "records": {"r": [x]}})
        self.assertEqual(entry["returned"], {x})
        self.assertEqual(current, {"r"})


if __name__ == "__main__":
    unittest.main()
