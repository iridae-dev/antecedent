"""Regression controls for exact-test coverage attribution."""

import unittest
from unittest.mock import patch

import _paths  # noqa: F401
from _repo import REPO_ROOT
from rust_items import File
import site_execution as execution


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
        with patch.object(execution, "instrumented_run", return_value=result):
            with patch.object(execution.Index, "parsed", return_value=src):
                rows = list(execution.observe("binary", REPO_ROOT, ref, None,
                                              execution.Index(REPO_ROOT), {}, {}, ["checks"]))
        self.assertEqual([row["item"] for row in rows], ["fn:hit#0"])
        self.assertNotIn("unit", rows[0])

    def test_zero_tests_or_missing_profile_cannot_confirm_entry(self):
        ref = "unit:crates/example/src/lib.rs::checks"
        for result in [(0, "0 passed; 0 failed", {}, None),
                       (0, "test checks ... ok\n1 passed; 0 failed", None, "profile missing")]:
            with patch.object(execution, "instrumented_run", return_value=result):
                with self.assertRaises(ValueError):
                    list(execution.observe("binary", REPO_ROOT, ref, [], None, {}, {}, ["checks"]))


if __name__ == "__main__":
    unittest.main()
