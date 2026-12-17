"""Regression controls for exact-test coverage attribution."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import _paths  # noqa: F401
import site_execution as execution
import site_links
from _repo import REPO_ROOT, test_target as resolve_target
from rust_items import File


class ExecutionTest(unittest.TestCase):
    def test_facade_library_includes_internal_calibration_tests(self):
        features = execution.evidence_links.target_features("lib")
        self.assertTrue({"development", "measurement-internal", "evidence-trace"} <= set(features))

    def test_python_binding_selects_only_rust_library_tests(self):
        ref = "unit:python/src/adaptive_procedure_api.rs::posterior_test"
        self.assertEqual(execution.target(ref), ("antecedent-py", "", "", "posterior_test"))
        self.assertEqual(execution.test_member("antecedent-py", ""), "antecedent-py/lib")
        for path in ("python/tests/example.rs", "python/src/example.py", "python/src2/a.rs",
                     "python/src/../tests/example.rs"):
            self.assertIsNone(execution.target(f"unit:{path}::test"))
        self.assertEqual(execution.evidence_links.crate_targets("antecedent-py")["antecedent-py/lib"], "python/src")

    def test_python_test_selector_still_requires_exact_unique_libtest(self):
        ref = "unit:python/src/adaptive_procedure_api.rs::posterior_test"
        with self.assertRaises(ValueError):
            execution.select(["tests::other"], "", "posterior_test", ref)
        with self.assertRaises(ValueError):
            execution.select(["one::posterior_test", "two::posterior_test"], "", "posterior_test", ref)

    def test_python_discovery_requires_profiled_test_and_production_entry(self):
        path = "python/src/adaptive_procedure_api.rs"
        text = "fn hit() {}\nfn missed() {}\n#[test] fn checks() { hit(); }"
        src = File(text)
        ref = f"unit:{path}::checks"
        profile_path = str((REPO_ROOT / path).resolve())
        def observe(points):
            result = (0, "test checks ... ok\n1 passed; 0 failed", {profile_path: points}, None)
            with (patch.object(execution, "instrumented_run", return_value=result),
                  patch.object(execution.Index, "parsed", return_value=src)):
                return list(execution.observe("binary", REPO_ROOT, ref, None,
                                              execution.Index(REPO_ROOT), {}, {}, ["checks"]))
        rows = observe({(1, 1), (3, 9)})
        self.assertEqual([(row["file"], row["item"]) for row in rows], [(path, "fn:hit#0")])
        self.assertEqual(observe({(3, 9)}), [])
        with self.assertRaisesRegex(ValueError, "named test source absent from profile"):
            observe({(1, 1)})

    def test_entered_helpers_outside_production_are_support_rows(self):
        path = "python/src/adaptive_procedure_api.rs"
        text = "fn hit() {}\n#[cfg(test)] fn helper() {}\n#[test] fn checks() { hit(); helper(); }"
        src = File(text)
        ref = f"unit:{path}::checks"
        profile_path = str((REPO_ROOT / path).resolve())
        result = (0, "test checks ... ok\n1 passed; 0 failed", {profile_path: {(1, 1), (2, 20), (3, 9)}}, None)
        with (patch.object(execution, "instrumented_run", return_value=result),
              patch.object(execution.Index, "parsed", return_value=src)):
            rows = list(execution.observe("binary", REPO_ROOT, ref, None, execution.Index(REPO_ROOT), {}, {}, ["checks"]))
        self.assertEqual([(r["item"], r.get("support", False)) for r in rows],
                         [("fn:hit#0", False), ("fn:helper#0", True)])

    def test_python_source_discovery_excludes_integration_directory(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path in ("python/src/kept.rs", "python/tests/excluded.rs"):
                file = root / path
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text("#[test] fn checks() {}", encoding="utf-8")
            refs = list(execution.test_sources(root, "antecedent-py", execution.Index(root)))
            self.assertEqual(refs, ["unit:python/src/kept.rs::checks"])

    def test_target_uses_the_declared_module_alias_for_libtest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            crate = root / "crates/example"
            (crate / "tests").mkdir(parents=True)
            (crate / "Cargo.toml").write_text(
                '[package]\nautotests=false\n[[test]]\nname="engineering"\n', encoding="utf-8")
            target = crate / "tests/engineering.rs"
            target.write_text('#[path = "source.rs"]\nmod renamed;', encoding="utf-8")
            self.assertEqual(resolve_target("example", "source", root), ("engineering", "renamed::"))
            target.write_text('#[path = "source.rs"]\nmod shorter;', encoding="utf-8")
            self.assertEqual(resolve_target("example", "source", root), ("engineering", "shorter::"))

    def test_nested_alias_binds_both_runtime_prefixes_and_tracks_parent_edits(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            crate = root / "crates/example"
            (crate / "tests").mkdir(parents=True)
            (crate / "Cargo.toml").write_text(
                '[package]\nautotests=false\n[[test]]\nname="suite_one"\n', encoding="utf-8")
            (crate / "tests/suite_one.rs").write_text('#[path = "outer.rs"] mod group;', encoding="utf-8")
            outer = crate / "tests/outer.rs"
            outer.write_text('#[path = "inner.rs"] mod child;', encoding="utf-8")
            self.assertEqual(resolve_target("example", "inner", root), ("suite_one", "group::child::"))
            outer.write_text('#[path = "other.rs"] mod changed;', encoding="utf-8")
            self.assertEqual(resolve_target("example", "inner", root), ("inner", ""))

    def test_missing_targets_are_reported_together_before_build(self):
        with patch.object(execution.evidence_links, "crate_targets", return_value={"lib": "src"}):
            execution.check_targets({"lib": ["valid"]})
            with self.assertRaisesRegex(ValueError, r"first .*one.*second .*two"):
                execution.check_targets({"second": ["two"], "first": ["one"], "lib": ["valid"]})

    def test_new_kernel_control_discovers_unchanged_catcher_source(self):
        before = b'''[[cases]]\nid="old"\nrunner="kernel"\ntest="same"\n'''
        current = {"cases": [{"id": "old", "runner": "kernel", "test": "same"}],
                   "mutations": [{"id": "new", "caught_by": ["old"]}]}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "crates/example/src/lib.rs"
            path.parent.mkdir(parents=True)
            path.write_text("#[test] fn same() {}", encoding="utf-8")
            ref = "unit:crates/example/src/lib.rs::same"
            with patch.object(execution.subprocess, "check_output", return_value=before), \
                 patch.object(execution, "load_toml", return_value=current), \
                 patch.object(execution, "Index") as index:
                self.assertEqual(execution.changed_kernel_campaign_tests(root, "base"), {ref})
                index.assert_not_called()
                path.write_text("#[test] #[ignore] fn same() {}", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "ignored kernel test"):
                    execution.changed_kernel_campaign_tests(root, "base")

    def test_new_kernel_control_refuses_ambiguous_source(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "crates" / "example").mkdir(parents=True)
            current = {"cases": [{"id": "new", "runner": "kernel", "test": "same"}]}
            src = root / "crates/example/src"
            src.mkdir()
            for filename in ["one.rs", "two.rs"]:
                (src / filename).write_text("#[test] fn same() {}", encoding="utf-8")
            with patch.object(execution.subprocess, "check_output", return_value=b""), \
                 patch.object(execution, "load_toml", return_value=current), \
                 self.assertRaisesRegex(ValueError, "expected one source"):
                execution.changed_kernel_campaign_tests(root, "base")

    def test_changed_tests_tracks_bodies_renames_removals_and_untracked(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = "crates/example/tests/"
            old = '#[test] fn kept() { assert!(true); }\n#[test] fn removed() {}\n'
            renamed = '#[test] fn moved() {}\n'
            for name, text in [("changed.rs", '#[test] fn kept() { assert!(false); }\n#[test] fn added() {}'),
                               ("renamed.rs", renamed), ("new.rs", '#[test] fn fresh() {}\n#[test] #[ignore = "timing"] fn bench() {}')]:
                path = root / base / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            diff = (f"M\0{base}changed.rs\0R100\0{base}old.rs\0{base}renamed.rs\0"
                    f"D\0{base}deleted.rs\0").encode()
            def git(command, cwd):
                if command[1] == "diff":
                    return diff
                if command[1] == "ls-files":
                    return f"{base}new.rs\0".encode()
                return {f"base:{base}changed.rs": old, f"base:{base}old.rs": renamed,
                        f"base:{base}deleted.rs": '#[test] fn gone() {}'}[command[2]].encode()
            with patch.object(execution.subprocess, "check_output", side_effect=git):
                changed, removed, ignored = execution.changed_tests(root, "base")
            self.assertEqual(ignored, {f"unit:{base}new.rs::bench"})
            self.assertEqual(changed, {f"unit:{base}changed.rs::kept", f"unit:{base}changed.rs::added",
                                       f"unit:{base}renamed.rs::moved", f"unit:{base}new.rs::fresh"})
            self.assertEqual(removed, {f"unit:{base}changed.rs::removed", f"unit:{base}old.rs::moved",
                                       f"unit:{base}deleted.rs::gone"})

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
                       source=src.digest("fn:hit#0", "full"), attribution_key="current")
            capture = Mock()
            capture.key.return_value = "build"
            with patch.object(site_links, "attribution_key", return_value="current"):
                site_links.validate_observation(index, row, capture)
                for key in (None, "stale"):
                    changed = dict(row)
                    if key is None:
                        del changed["attribution_key"]
                    else:
                        changed["attribution_key"] = key
                    with self.assertRaisesRegex(ValueError, "attribution"):
                        site_links.validate_observation(index, changed, capture)
                with patch.object(execution, "target", return_value=("example", "suite", "module::", "checks")):
                    with self.assertRaisesRegex(ValueError, "suite prefix"):
                        site_links.validate_observation(index, row, capture)
                    site_links.validate_observation(index, dict(row, test="module::checks"), capture)
                shard = root / "trace.jsonl"
                for field in ("attribution_key", "test_source", "target_key", "test", "entered"):
                    stale = {**row, field: "stale"}
                    shard.write_text(json.dumps(row) + "\n" + json.dumps(stale), encoding="utf-8")
                    with self.subTest(field=field), self.assertRaisesRegex(ValueError, "inconsistent"):
                        site_links.observations(index, [shard], set(), capture)
                capture.key.return_value = "helper changed"
                with self.assertRaisesRegex(ValueError, "build inputs"):
                    site_links.validate_observation(index, row, capture)
                path.write_text("fn hit() {}\n#[ test ] fn checks() {}", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "test changed"):
                    site_links.validate_observation(execution.Index(root), row, capture)

    def test_changed_entered_code_and_profiler_drift_reject_snapshot(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "crates/example/src/lib.rs"
            path.parent.mkdir(parents=True)
            path.write_text("fn hit() {}\n#[test] fn checks() { hit(); }", encoding="utf-8")
            ref = "unit:crates/example/src/lib.rs::checks"
            index = execution.Index(root)
            src, fn = execution.site_coverage.unit_items(index, ref)[0]
            key = ("crates/example/src/lib.rs", "fn:hit#0")
            observed = {ref: dict(test_source=src.digest(fn.locator, "full"),
                                  items={key: src.digest(key[1], "full")})}
            with patch.object(site_links, "attribution_key", return_value="current"):
                (root / "assurance/identity").mkdir(parents=True)
                (root / site_links.CLOSURE).write_text(
                    site_links.dump_closure(site_links.closure_rows(observed, index, root)), encoding="utf-8")
                snapshot = dict(identity={}, attribution="current", execution={ref: [list(key)]})
                capture = Mock(root=root)
                self.assertEqual(site_links.snapshot_errors(index, snapshot, capture), [])
                path.write_text("fn hit() { () }\n#[test] fn checks() { hit(); }", encoding="utf-8")
                with patch.object(execution.site_inventory, "load_toml", return_value=snapshot), \
                     patch.object(execution, "Capture", return_value=capture):
                    for report in (execution.site_inventory.summary, execution.site_inventory.audit):
                        with self.assertRaisesRegex(ValueError, "stale"):
                            report("identity", root=root)
            path.write_text("fn hit() {}\n#[test] fn checks() { hit(); }", encoding="utf-8")
            with patch.object(site_links, "attribution_key", return_value="changed"):
                self.assertIn("attribution", site_links.snapshot_errors(index, snapshot, capture)[0])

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
