"""Regression controls for exact-test coverage attribution."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import _paths  # noqa: F401
import site_execution as execution
import site_links
from _repo import REPO_ROOT, load_toml
from rust_items import File


class ExecutionTest(unittest.TestCase):
    def test_workspace_features_leave_optional_backend_disabled(self):
        features = execution.evidence_links.workspace_features
        self.assertIn("development", features("antecedent-learn"))
        self.assertNotIn("development", features("antecedent-learn-burn"))

    def test_select_requires_one_case_in_suite(self):
        names = ["left::checks", "right::checks", "right::more_checks"]
        self.assertEqual(execution.select(names, "right::", "checks"), "right::checks")
        self.assertEqual(execution.select(names, "", "checks", "src/left.rs"), "left::checks")
        for prefix in ("", "absent::"):
            with self.assertRaises(ValueError):
                execution.select(names, prefix, "checks")

    def test_utf8_positions_and_nested_helpers(self):
        text = 'fn other() { "é"; } fn target() { fn helper() {} helper(); }'
        src = File(text)
        def point(token):
            return 1, len(text[:text.index(token)].encode()) + 1
        self.assertFalse(execution.entered(src, "fn:target#0", [point("other"), point("fn helper")]))
        self.assertTrue(execution.entered(src, "fn:target#0", [point("fn target")]))

    def test_discovery_uses_execution_without_evidence_rows(self):
        path = "crates/example/src/lib.rs"
        text = "fn hit() {}\nfn missed() {}\n#[test] fn checks() { hit(); }"
        src = File(text)
        ref = f"unit:{path}::checks"
        regions = {str((REPO_ROOT / path).resolve()): {(1, 1), (3, 9)}}
        result = (0, "test checks ... ok\n1 passed; 0 failed", regions, None)
        with (
            patch.object(execution, "instrumented_run", return_value=result),
            patch.object(execution.Index, "parsed", return_value=src),
        ):
            rows = list(execution.observe("binary", REPO_ROOT, ref, None,
                                          execution.Index(REPO_ROOT), {}, {}, ["checks"]))
        self.assertEqual([row["item"] for row in rows], ["fn:hit#0"])
        self.assertNotIn("unit", rows[0])

    def test_spaced_attributes_and_changed_build_inputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "crates/example/src/lib.rs"
            path.parent.mkdir(parents=True)
            path.write_text("fn hit() {}\n#[ test ] fn checks() { hit(); }", encoding="utf-8")
            index = execution.Index(root)
            ref, = execution.test_sources(root, "example", index)
            src, fn = execution.site_coverage.unit_items(index, ref)[0]
            row = dict(selector=ref, entered=True, test="checks", test_source=src.digest(fn.locator, "full"),
                       target_key="build", file="crates/example/src/lib.rs", item="fn:hit#0",
                       source=src.digest("fn:hit#0", "full"))
            capture = Mock()
            capture.key.return_value = "build"
            site_links.validate_observation(index, row, capture)
            capture.key.return_value = "helper changed"
            with self.assertRaisesRegex(ValueError, "build inputs"):
                site_links.validate_observation(index, row, capture)
            path.write_text("fn hit() {}\n#[ test ] fn checks() {}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "test changed"):
                site_links.validate_observation(execution.Index(root), row, capture)

    def test_intermediate_caller_and_profiler_drift_reject_snapshot(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "crates/example/src/lib.rs"
            path.parent.mkdir(parents=True)
            path.write_text("fn hit() {}\n#[test] fn checks() { hit(); }", encoding="utf-8")
            ref = "unit:crates/example/src/lib.rs::checks"
            snapshot = dict(identity={}, attribution="current", targets={"example/lib": "build"},
                            execution={ref: [["crates/example/src/lib.rs", "fn:hit#0"]]})
            capture = Mock(root=root)
            capture.key.return_value = "build"
            index = execution.Index(root)
            with patch.object(site_links, "attribution_key", return_value="current"):
                self.assertEqual(site_links.snapshot_errors(index, snapshot, capture), [])
                capture.key.return_value = "changed"
                with patch.object(execution.site_inventory, "load_toml", return_value=snapshot), \
                     patch.object(execution, "Capture", return_value=capture):
                    for report in (execution.site_inventory.summary, execution.site_inventory.audit):
                        with self.assertRaisesRegex(ValueError, "stale"):
                            report("identity", root=root)
            capture.key.return_value = "build"
            with patch.object(site_links, "attribution_key", return_value="changed"):
                self.assertIn("attribution", site_links.snapshot_errors(index, snapshot, capture)[0])

    def test_refresh_reexecutes_every_selector_of_a_changed_target(self):
        capture = Mock()
        capture.key.side_effect = lambda member: {"first/lib": "changed", "next/lib": "same"}[member]
        refs = [f"unit:crates/{crate}/src/lib.rs::{name}" for crate, name in
                (("first", "a"), ("first", "b"), ("next", "c"))]
        snapshot = dict(attribution="current", targets={"first/lib": "old", "next/lib": "same"},
                        execution={ref: [["file", "item"]] for ref in refs})
        with patch.object(site_links, "attribution_key", return_value="current"):
            reusable, stale = site_links.split_targets(snapshot, capture)
            self.assertEqual(stale, refs[:2])
            self.assertEqual(reusable, {refs[2]: {("file", "item")}})
        with patch.object(site_links, "attribution_key", return_value="changed"):
            self.assertEqual(site_links.split_targets(snapshot, capture), ({}, refs))

    def test_zero_tests_or_missing_profile_cannot_confirm_entry(self):
        ref = "unit:crates/example/src/lib.rs::checks"
        for result in [(0, "0 passed; 0 failed", {}, None),
                       (0, "test checks ... ok\n1 passed; 0 failed", None, "profile missing")]:
            with (
                patch.object(execution, "instrumented_run", return_value=result),
                self.assertRaises(ValueError),
            ):
                list(execution.observe("binary", REPO_ROOT, ref, [], None, {}, {}, ["checks"]))


if __name__ == "__main__":
    unittest.main()
