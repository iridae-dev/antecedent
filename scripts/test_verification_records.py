#!/usr/bin/env python3
"""Verification record fingerprints: what a change invalidates and what it leaves current."""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

_assurance_sys.path.extend(
    str(root / directory)
    for here in (_assurance_path(__file__).resolve(),)
    for root in (here.parents[2 if here.parent.name in {"measurement", "verification", "identity"} else 1],)
    for directory in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity")
    if str(root / directory) not in _assurance_sys.path
)


import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from _repo import ensure_scripts_on_path

ensure_scripts_on_path()
import verification_records as sr  # noqa: E402
from carry_spans import make_span, owing_span  # noqa: E402

LOCK = """version = 4

[[package]]
name = "antecedent-leaf"
version = "1.0.0"

[[package]]
name = "antecedent-mid"
version = "1.0.0"
dependencies = ["antecedent-leaf"]

[[package]]
name = "serde"
version = "1.0.0"
"""


def package(root: Path, name: str, deps=(), dev=()):
    return {
        "name": name,
        "manifest_path": str(root / "crates" / name / "Cargo.toml"),
        "dependencies": [{"name": d, "kind": None} for d in deps]
        + [{"name": d, "kind": "dev"} for d in dev]
        + [{"name": "serde", "kind": None}],
    }


class Fixture(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.addCleanup(self._tmp.cleanup)
        self.metadata = {
            "packages": [
                package(self.root, "leaf"),
                package(self.root, "mid", deps=["leaf"]),
                package(self.root, "top", deps=["mid"]),
                package(self.root, "other"),
            ]
        }
        for name in ("leaf", "mid", "top", "other"):
            self.write(f"crates/{name}/Cargo.toml", f'[package]\nname = "{name}"\nversion = "1.0.0"\n')
            self.write(f"crates/{name}/src/lib.rs", f"pub fn {name}() -> u8 {{ 1 }}\n")
            self.write(f"crates/{name}/tests/t.rs", f"#[test]\nfn check_{name}() {{}}\n")
        self.write("Cargo.toml", '[workspace]\nmembers = ["crates/*"]\n[workspace.package]\nversion = "1.0.0"\n')
        self.write("Cargo.lock", LOCK)
        self.write("rust-toolchain.toml", '[toolchain]\nchannel = "1.90"\n')
        self.write("assurance/verification/conformance/a/expected.json", '{"x": 1}')
        self.write("assurance/verification/conformance/b/expected.json", '{"x": 2}')

    def write(self, rel: str, text: str):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def row(self, crate: str, fixtures=()):
        return {
            "evidence_test": f"crates/{crate}/tests/t.rs",
            "evidence_assertion": f"check_{crate}",
            "roles": ["software", "verification"],
            "fixtures": list(fixtures),
        }

    def fps(self, features: str = ""):
        fp = sr.Fingerprinter(self.root, self.metadata, features)
        return {
            c: fp.fingerprint(self.row(c, ["assurance/verification/conformance/a"] if c == "mid" else ["assurance/verification/conformance/b"] if c == "top" else []))
            for c in ("leaf", "mid", "top", "other")
        }


class FingerprintTests(Fixture):
    def changed(self, before, after):
        return {k for k in before if before[k] != after[k]}

    def test_unchanged_inputs_are_stable(self):
        self.assertEqual(self.fps(), self.fps())

    def test_scientific_target_feature_mapping_is_fingerprinted(self):
        self.write("crates/top/Cargo.toml", '[package]\nname = "top"\nversion = "1.0.0"\n'
                   '[features]\na = []\nb = []\n'
                   '[package.metadata.verification-test-features]\nt = ["a"]\n')
        before_fp = sr.Fingerprinter(self.root, self.metadata, "", verification_build=True).fingerprint(self.row("top"))
        before = sr.Fingerprinter(self.root, self.metadata, "", verification_build=True).parts(self.row("top"))["features"]
        calibration_before = sr.Fingerprinter(self.root, self.metadata, "").parts(self.row("top"))["features"]
        self.write("crates/top/Cargo.toml", '[package]\nname = "top"\nversion = "1.0.0"\n'
                   '[features]\na = []\nb = []\n'
                   '[package.metadata.verification-test-features]\nt = ["a", "b"]\n')
        after_fp = sr.Fingerprinter(self.root, self.metadata, "", verification_build=True).fingerprint(self.row("top"))
        after = sr.Fingerprinter(self.root, self.metadata, "", verification_build=True).parts(self.row("top"))["features"]
        calibration_after = sr.Fingerprinter(self.root, self.metadata, "").parts(self.row("top"))["features"]
        self.assertNotEqual(before, after)
        self.assertNotEqual(before_fp, after_fp)
        self.assertEqual(calibration_before, calibration_after)

    def test_comment_and_blank_edits_do_not_invalidate(self):
        before = self.fps()
        self.write("crates/leaf/src/lib.rs", "// note\n\npub fn leaf() -> u8 { 1 } // trailing\n")
        self.assertEqual(before, self.fps())

    def test_literal_edit_invalidates(self):
        self.write("crates/leaf/src/lib.rs", 'pub fn leaf() -> &\'static str { "a" }\n')
        before = self.fps()
        self.write("crates/leaf/src/lib.rs", 'pub fn leaf() -> &\'static str { "b" }\n')
        self.assertTrue(self.changed(before, self.fps()))

    def test_leaf_source_change_owes_only_dependents(self):
        before = self.fps()
        self.write("crates/leaf/src/lib.rs", "pub fn leaf() -> u8 { 2 }\n")
        self.assertEqual(self.changed(before, self.fps()), {"leaf", "mid", "top"})

    def test_middle_change_does_not_owe_dependency(self):
        before = self.fps()
        self.write("crates/mid/src/lib.rs", "pub fn mid() -> u8 { 2 }\n")
        self.assertEqual(self.changed(before, self.fps()), {"mid", "top"})

    def test_fixture_change_owes_only_citers(self):
        before = self.fps()
        self.write("assurance/verification/conformance/a/expected.json", '{"x": 99}')
        self.assertEqual(self.changed(before, self.fps()), {"mid"})

    def test_test_file_change_owes_only_that_test(self):
        before = self.fps()
        self.write("crates/top/tests/t.rs", "#[test]\nfn check_top() { assert!(true); }\n")
        self.assertEqual(self.changed(before, self.fps()), {"top"})

    def test_lock_version_only_bump_stays_current(self):
        before = self.fps()
        self.write("Cargo.lock", LOCK.replace('version = "1.0.0"\n\n[[package]]\nname = "antecedent-mid"',
                                              'version = "1.1.0"\n\n[[package]]\nname = "antecedent-mid"'))
        self.write("Cargo.toml", '[workspace]\nmembers = ["crates/*"]\n[workspace.package]\nversion = "1.1.0"\n')
        self.assertEqual(before, self.fps())

    def test_external_dependency_change_invalidates_all(self):
        before = self.fps()
        self.write("Cargo.lock", LOCK.replace('name = "serde"\nversion = "1.0.0"', 'name = "serde"\nversion = "1.0.1"'))
        self.assertEqual(self.changed(before, self.fps()), set(before))

    def test_lock_tracks_which_external_version_a_dependency_edge_uses(self):
        lock = '''version = 4
[[package]]
name = "consumer"
version = "1.0.0"
dependencies = ["dep 1.0.0"]
[[package]]
name = "dep"
version = "1.0.0"
[[package]]
name = "dep"
version = "2.0.0"
'''
        self.write("Cargo.lock", lock)
        before = self.fps()
        self.write("Cargo.lock", lock.replace('"dep 1.0.0"', '"dep 2.0.0"'))
        self.assertEqual(self.changed(before, self.fps()), set(before))

    def test_feature_change_invalidates_all(self):
        self.assertEqual(self.changed(self.fps(), self.fps("--features x")), {"leaf", "mid", "top", "other"})

    def test_toolchain_change_invalidates_all(self):
        before = self.fps()
        self.write("rust-toolchain.toml", '[toolchain]\nchannel = "1.91"\n')
        self.assertEqual(self.changed(before, self.fps()), set(before))

    def test_dev_dependency_counts_for_the_test_crate_only(self):
        self.metadata["packages"][3] = package(self.root, "other", dev=["leaf"])
        self.metadata["packages"][2] = package(self.root, "top", deps=["other"])
        before = self.fps()
        self.write("crates/leaf/src/lib.rs", "pub fn leaf() -> u8 { 3 }\n")
        after = self.fps()
        self.assertIn("other", self.changed(before, after))
        self.assertNotIn("top", self.changed(before, after))


class RecordTests(Fixture):
    def test_withdraw_only_selected_old_passes_before_a_rerun(self):
        rows = [self.row("leaf"), self.row("top")]
        owed, _ = sr.classify(self.root, rows)
        sr.record_passes(self.root, [{**o, "fingerprint": "f", "dependency_manifest": "d" * 64} for o in owed])
        sr.withdraw_records(self.root, owed[:1])
        self.assertNotIn(owed[0]["selector"], sr.load_records(self.root))
        self.assertIn(owed[1]["selector"], sr.load_records(self.root))

    def test_a_pass_is_current_only_through_a_matching_manifest(self):
        rows = [self.row("leaf"), self.row("top")]
        owed, current = sr.classify(self.root, rows)
        self.assertEqual((len(owed), len(current)), (2, 0))
        self.assertTrue(all(o["manifest_reasons"] == ["no_manifest"] for o in owed))
        sr.record_passes(self.root, [{**owed[0], "fingerprint": "f", "dependency_manifest": "a" * 64}])
        owed, current = sr.classify(self.root, rows)
        self.assertEqual((len(owed), len(current)), (2, 0))
        self.assertTrue(any(r.startswith("manifest_owed") for r in owed[0]["manifest_reasons"]))
        text = (self.root / sr.RECORDS).read_text(encoding="utf-8")
        self.assertIn("dependency_manifest", text)
        self.assertNotIn("executed", text)

    def test_a_new_pass_is_saved_beside_records_without_a_manifest(self):
        rows = [self.row("leaf"), self.row("top")]
        sr.write_records(self.root, {"leaf::t::check_leaf": {
            "roles": ["verification"], "commit": "c", "fingerprint": "f", "recorded_at": "t"}})
        owed, _ = sr.classify(self.root, rows)
        sr.record_passes(self.root, [{**owed[1], "fingerprint": "f", "dependency_manifest": "d" * 64}])
        records = sr.load_records(self.root)
        self.assertNotIn("dependency_manifest", records["leaf::t::check_leaf"])
        self.assertEqual(records["top::t::check_top"]["dependency_manifest"], "d" * 64)
        owed, _ = sr.classify(self.root, rows)
        self.assertIn("leaf::t::check_leaf", [o["selector"] for o in owed])

    def test_native_closure_covers_python_rows(self):
        self.metadata["packages"].append({
            "name": "native", "manifest_path": str(self.root / "python/Cargo.toml"),
            "dependencies": [{"name": "leaf", "kind": None}],
        })
        self.write("python/Cargo.toml", '[package]\nname = "native"\nversion = "1.0.0"\n')
        self.write("python/src/lib.rs", "pub fn n() {}\n")
        self.write("python/antecedent/__init__.py", "x = 1\n")
        self.write("python/tests/test_a.py", "def test_a(): pass\n")
        row = {"evidence_test": "python/tests/test_a.py", "evidence_assertion": "test_a", "roles": ["verification"], "fixtures": []}
        fp1 = sr.Fingerprinter(self.root, self.metadata, "").fingerprint(row)
        self.write("crates/leaf/src/lib.rs", "pub fn leaf() -> u8 { 9 }\n")
        fp2 = sr.Fingerprinter(self.root, self.metadata, "").fingerprint(row)
        self.write("python/antecedent/__init__.py", "x = 2\n")
        fp3 = sr.Fingerprinter(self.root, self.metadata, "").fingerprint(row)
        self.write("crates/other/src/lib.rs", "pub fn other() -> u8 { 9 }\n")
        fp4 = sr.Fingerprinter(self.root, self.metadata, "").fingerprint(row)
        self.assertEqual(len({fp1, fp2, fp3}), 3)
        self.assertEqual(fp3, fp4)
        self.write("python/pyproject.toml", '[tool.pytest.ini_options]\naddopts = "-x"\n')
        self.assertNotEqual(fp4, sr.Fingerprinter(self.root, self.metadata, "").fingerprint(row))
        self.assertEqual(sr.locate(self.root, row)["selector"], "tests/test_a.py::test_a")


class ExecutionCaptureTests(Fixture):
    def fake_export(self, *rels, covered=1):
        return {
            "data": [
                {
                    "files": [
                        {"filename": str(self.root / r), "summary": {"lines": {"covered": covered}}}
                        for r in rels
                    ]
                }
            ]
        }

    def test_region_coverage_keeps_executed_code_regions_of_functions_that_ran(self):
        name = str(self.root / "crates/top/src/lib.rs")
        export = {"data": [{"functions": [
            {"count": 2, "filenames": [name], "regions": [[1, 1, 3, 2, 2, 0, 0, 0], [2, 5, 2, 9, 0, 0, 0, 0],
                                                          [4, 1, 4, 3, 1, 0, 0, 1]]},
            {"count": 0, "filenames": [name], "regions": [[7, 1, 8, 2, 0, 0, 0, 0]]}]}]}
        coverage = sr.region_coverage(export)
        self.assertEqual(coverage[str((self.root / "crates/top/src/lib.rs").resolve())], {(1, 1)})

    def test_the_capture_runs_the_exact_test_under_coverage(self):
        seen = []
        self.run_capture(["crates/top/src/lib.rs"], seen=seen)
        self.assertEqual(seen[0][:3], ["/bin/top-test", "--exact", "check_top"])

    def test_scientific_build_uses_stable_target_feature_union(self):
        self.write("crates/top/Cargo.toml", '[package]\nname = "top"\nversion = "1.0.0"\n'
                   '[features]\na = []\nb = []\n'
                   '[package.metadata.verification-test-features]\nt = ["b", "a"]\n')
        from _repo import cargo_target_feature_args, scientific_target_feature_args
        features = scientific_target_feature_args(self.root / "crates/top/Cargo.toml", ["--test", "t"])
        self.assertEqual(features[features.index("--features") + 1], "a,b")
        self.assertEqual(cargo_target_feature_args(self.root / "crates/top/Cargo.toml", ["--test", "t"]), [])

    def test_capture_executes_the_test_in_its_inline_module(self):
        self.write("crates/top/tests/t.rs", "mod truth { #[test] fn check_top() {} }\n")
        seen = []
        self.run_capture(["crates/top/src/lib.rs"], seen=seen)
        self.assertEqual(seen[0][:3], ["/bin/top-test", "--exact", "truth::check_top"])

    def run_capture(self, rels, passed=True, seen=None):
        import json
        import subprocess

        def fake(cmd, **kwargs):
            if seen is not None:
                seen.append(cmd)
            if cmd[0] == "/bin/top-test":
                text = "test result: ok. 1 passed; 0 failed" if passed else "test result: FAILED"
                return subprocess.CompletedProcess(cmd, 0 if passed else 101, text, "")
            if cmd[1] == "export":
                return subprocess.CompletedProcess(cmd, 0, json.dumps(self.fake_export(*rels)), "")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        return sr.capture_one(
            self.root, "/bin/top-test", sr.rust_execution_info(self.root, self.row("top")), {}, fake,
            llvm_tools={"llvm-profdata": "llvm-profdata", "llvm-cov": "llvm-cov"},
        )

    def test_a_failing_test_is_not_captured(self):
        self.assertIsNone(self.run_capture(["crates/top/src/lib.rs"], passed=False))


class EarnedPublicationTests(Fixture):
    def test_every_unit_owes_an_independent_assertion(self):
        import unit_index as ui

        refusal = {
            "status": "not_supported",
            "closed_question": "The requested law has no defined value.",
            "routes": [{"name": "example.law", "status": "closed"}],
            "fixtures": [{"role": "negative", "evidence_test": "test.rs",
                          "evidence_assertion": "refuses_law"}],
        }
        with patch.object(ui, "selector", return_value="antecedent::fixture::refuses_law"):
            self.assertTrue(ui.has_verification_claim(refusal, publishes=False, required=set()))
            self.assertTrue(ui.has_verification_claim(refusal, publishes=True, required=set()))
            self.assertTrue(ui.has_verification_claim(refusal, publishes=False, required={"known_value"}))
        self.assertTrue(ui.has_verification_claim({"support_unit": False}, publishes=False, required=set()))

    def test_nix_publication_trace_names_that_exact_test_and_installed_binary(self):
        name = "tests::reference"
        info = {"selector": "antecedent::lib::" + name, "libtest": name}
        trace = sr.trace_file(self.root, info["selector"])
        trace.parent.mkdir(parents=True)
        trace.write_text("unit\ttest\ttests::reference\tcapability\towner\tsupported\n"
                         "unit-return\ttest\ttests::reference\tcapability\towner\n", encoding="utf-8")
        result = sr.publication_observations(self.root, info, Path("/nix/store/build/bin/test"))
        self.assertEqual(result, {"executed": ["capability\towner"], "returned": ["capability\towner"]})
        with self.assertRaisesRegex(ValueError, "event has no successful test"):
            sr.publication_observations(self.root, info, Path("/nix/store/build/bin/sibling"))

    def test_only_the_cited_completed_nix_publication_has_standing(self):
        import unit_index as ui
        from claim_passes import pass_ref, write_pass
        from evidence_earning import binding

        selector = "antecedent::example::the_known_answer"
        ref = pass_ref("verification", selector)
        fingerprint = "a" * 64
        record = {"passed": True, "dependency_manifest": ref, "fingerprint": fingerprint}
        exact = "capability\texample.exact"
        sibling = "capability\texample.sibling"
        wrong = "capability\texample.refused"
        facts = {"executed": [exact, sibling], "returned": [exact, sibling, wrong]}
        manifest = {
            "record": binding("verification", selector, fingerprint),
            "nix_build": {"schema": "nix-build-v1", "execution": "exact-binary"},
            "verification_publication": facts,
            "inputs": [],
        }
        write_pass(self.root, ref, manifest)
        with patch.object(ui, "ROOT", self.root), patch.object(sr, "load_records", return_value={selector: record}):
            handed = {
                "returned": [
                    ["capability", "example.exact"],
                    ["capability", "example.sibling"],
                ],
            }
            self.assertEqual(ui.earned_publication_links({("capability", "example.exact"): {selector}}, self.root), {
                selector: handed,
            })
            self.assertEqual(ui.earned_publication_links({("capability", "example.refused"): {selector}}, self.root), {
                selector: handed,
            })
            self.assertEqual(ui.earned_publication_links({}, self.root), {selector: handed})
            self.assertNotIn(["capability", "example.refused"], handed["returned"])

    def test_an_uncited_publication_keeps_the_unit_it_executed(self):
        import unit_index as ui
        from claim_passes import pass_ref, write_pass
        from evidence_earning import binding

        selector = "antecedent::example::the_known_answer"
        ref = pass_ref("verification", selector)
        fingerprint = "a" * 64
        record = {"passed": True, "dependency_manifest": ref, "fingerprint": fingerprint}
        exact = "capability\texample.exact"
        facts = {"executed": [exact], "returned": [exact], "declared": [exact]}
        manifest = {
            "record": binding("verification", selector, fingerprint),
            "nix_build": {"schema": "nix-build-v1", "execution": "exact-binary"},
            "verification_publication": facts,
            "inputs": [],
        }
        write_pass(self.root, ref, manifest)
        with patch.object(ui, "ROOT", self.root), patch.object(sr, "load_records", return_value={selector: record}):
            self.assertEqual(ui.earned_publication_links({}, self.root), {
                selector: {
                    "declared": [["capability", "example.exact"]],
                    "returned": [["capability", "example.exact"]],
                },
            })
            self.assertEqual(
                ui.apply_earned_links({selector: {"declared": [["capability", "example.traced"]]}}, {selector: {}}),
                {selector: {"declared": [["capability", "example.traced"]]}},
            )


    def test_exact_lower_crate_assertion_backs_its_citation_without_witnessing_publication(self):
        import unit_index as ui
        from claim_passes import pass_ref, write_pass
        from evidence_earning import binding

        selector = "antecedent-estimate::example::known_answer"
        ref = pass_ref("verification", selector)
        fingerprint = "a" * 64
        record = {"passed": True, "dependency_manifest": ref, "fingerprint": fingerprint}
        manifest = {"record": binding("verification", selector, fingerprint), "inputs": []}
        with patch.object(ui, "ROOT", self.root), patch.object(sr, "load_records", return_value={selector: record}):
            cited = {("capability", "example.publisher"): {selector}}
            write_pass(self.root, ref, manifest)
            self.assertEqual(ui.earned_publication_links(cited, self.root), {selector: {}})
            manifest["nix_build"] = {"schema": "nix-build-v1", "execution": "exact-binary"}
            write_pass(self.root, ref, manifest)
            self.assertEqual(ui.earned_publication_links(cited, self.root), {
                selector: {"cited": [["capability", "example.publisher"]]},
            })
            self.assertEqual(ui.earned_publication_links({}, self.root), {})


class CarryForwardTests(Fixture):
    """Output digests and carry spans (carrying a pass forward)."""

    TRACE = ("route\tsuite\tm::name\tSomeRoute\tcapability\tsome.unit\n"
             f"output-v2\tsuite\tm::name\t{'b' * 64}\n"
             "unit\tsuite\tm::name\tx\n"
             "route\tsuite\tm::name\tSomeRoute\tcapability\tsecond.unit\tcapability\trefused.unit\n"
             f"output-v2\tsuite\tm::name\t{'a' * 64}\n")

    def test_the_output_digest_preserves_only_the_current_tests_results_in_order(self):
        digest = sr.trace_digest(self.TRACE, "m::name")
        self.assertRegex(digest, sr.OUTPUT_DIGEST)
        reordered = self.TRACE.replace("b" * 64, "_" * 64).replace("a" * 64, "b" * 64).replace("_" * 64, "a" * 64)
        self.assertNotEqual(sr.trace_digest(reordered, "m::name"), digest)
        self.assertIsNone(sr.trace_digest(self.TRACE, "m::other"))
        self.assertIsNone(sr.trace_digest(self.TRACE, "m::absent"))
        self.assertIsNone(sr.trace_digest("", "m::name"))

    def test_incomplete_legacy_or_unsupported_outputs_cannot_carry(self):
        for value in ("unsupported", "aaaa"):
            with self.subTest(value=value):
                self.assertIsNone(sr.trace_digest(self.TRACE.replace("a" * 64, value), "m::name"))
        self.assertIsNone(sr.trace_digest(self.TRACE.replace("output-v2", "output"), "m::name"))
        self.assertIsNone(sr.trace_digest(self.TRACE + "route-diagnostic\tsuite\tm::name\tSomeRoute\tmatrix\tbase\n", "m::name"))
        self.assertIsNone(sr.trace_digest(self.TRACE + "unit-return\tsuite\tm::name\tcapability\texact\n", "m::name"))
        self.assertIsNone(sr.trace_digest(self.TRACE.rsplit("output-v2", 1)[0], "m::name"))
        self.assertIsNone(sr.trace_digest(self.TRACE + "route\tsuite\t\tSomeRoute\t-\t-\n", "m::name"))
        self.assertIsNone(sr.trace_digest(self.TRACE.replace("\tcapability\tsecond.unit", "\t-\t-"), "m::name"))
        first_route = self.TRACE.splitlines()[0]
        self.assertIsNone(sr.trace_digest(first_route + "\n" + self.TRACE, "m::name"))

    def test_only_facade_targets_build_and_run_with_the_trace(self):
        import json
        import subprocess

        self.write("crates/antecedent/Cargo.toml", '[package]\nname = "antecedent"\nversion = "1.0.0"\n'
                   '[features]\ndevelopment = []\nevidence-trace = []\n')
        from _repo import scientific_target_feature_args
        facade = scientific_target_feature_args(self.root / "crates/antecedent/Cargo.toml", ["--test", "t"])
        self.assertEqual(facade[facade.index("--features") + 1], "development,evidence-trace")
        self.assertEqual(scientific_target_feature_args(self.root / "crates/top/Cargo.toml", ["--test", "t"]), [])
        # A lower crate with the development feature admits owed recipes as the facade does.
        self.write("crates/lower/Cargo.toml", '[package]\nname = "lower"\nversion = "1.0.0"\n'
                   '[features]\ndevelopment = []\nevidence-trace = []\n')
        lower = scientific_target_feature_args(self.root / "crates/lower/Cargo.toml", ["--test", "t"])
        self.assertEqual(lower[lower.index("--features") + 1], "development")
        seen = {}

        def fake(cmd, **kwargs):
            if cmd[0] == "/bin/suite":
                seen["trace"] = kwargs["env"].get("ANTECEDENT_EVIDENCE_TRACE")
                Path(seen["trace"]).write_text(self.TRACE, encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, "test result: ok. 1 passed; 0 failed", "")
            if cmd[1] == "export":
                return subprocess.CompletedProcess(cmd, 0, json.dumps({"data": []}), "")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        info = {"selector": "antecedent::suite::m::name", "crate": "antecedent", "libtest": "m::name"}
        sr.trace_file(self.root, info["selector"]).parent.mkdir(parents=True)
        sr.trace_file(self.root, info["selector"]).write_text("output\tsuite\tm::name\tstale\n", encoding="utf-8")
        self.assertIsNotNone(sr.capture_one(
            self.root, "/bin/suite", info, {}, fake,
            llvm_tools={"llvm-profdata": "llvm-profdata", "llvm-cov": "llvm-cov"},
        ))
        self.assertEqual(seen["trace"], str(sr.trace_file(self.root, info["selector"])))
        self.assertEqual(sr.output_digest(self.root, info), sr.trace_digest(self.TRACE, "m::name"))
        self.assertIsNone(sr.output_digest(self.root, {**info, "crate": "top"}))

    def earned(self, row, fingerprint, output, dependency="nix/test-recipe.nix"):
        import evidence_manifests as em
        from evidence_earning import binding, declarations

        selector = sr.locate(self.root, row)["selector"]
        compiler = {"release": "1.85.1", "commit": "abc"}
        self.write("tools/evidence-analyzer/pin.toml", 'release = "1.85.1"\ncommit = "abc"\n')
        receipt = {
            "schema": 1, "normalization": em.NORMALIZATION, "analyzer": em.ANALYZER,
            "record": binding("verification", selector, fingerprint), "compiler": compiler,
            "inputs": [{"kind": "file", "path": dependency, "role": "compile",
                        "digest": em.Checker(self.root).input_digest("file", dependency)}],
            "fallbacks": [], "declarations": declarations(row), "output_digest": output,
        }
        ref, _, _ = em.store_manifest(self.root, receipt)
        return [{**row, "selector": selector, "fingerprint": fingerprint, "dependency_manifest": ref,
                 "output_digest": output}]

    def test_an_equal_output_digest_replaces_the_span_end_and_a_different_one_resets_it(self):
        row = self.row("leaf")
        owed, _ = sr.classify(self.root, [row])
        selector = owed[0]["selector"]
        output = "v2:" + "a" * 64
        f1, f2, f3, f4 = (part * 64 for part in "1234")
        self.write("nix/test-recipe.nix", "{ value = 1; }\n")
        sr.record_passes(self.root, self.earned(row, f1, output))
        self.assertNotIn("carry", sr.load_records(self.root)[selector])
        for fingerprint in (f2, f3):
            previous = sr.verified_carry_records(self.root, sr.load_records(self.root), [selector])
            sr.withdraw_records(self.root, owed)
            sr.record_passes(self.root, self.earned(row, fingerprint, output), previous=previous)
        record = sr.load_records(self.root)[selector]
        self.assertEqual(record["output_digest"], output)
        span = record["carry"]
        self.assertEqual((span["kind"], span["from_fingerprint"], span["to_fingerprint"]),
                         ("output_equivalent", f1, f3), "one span from the first earn to the latest rerun")
        self.assertEqual(span["reason"], "output digest unchanged")
        self.assertTrue(sr.valid_carry(record))
        previous = sr.verified_carry_records(self.root, sr.load_records(self.root), [selector])
        self.assertEqual(list(previous), [selector])
        self.assertEqual(sr.verified_carry_records(self.root, {selector: {**record, "output_digest":
                         "v2:" + "b" * 64}}, [selector]), {})
        sr.withdraw_records(self.root, owed)
        sr.record_passes(self.root, self.earned(row, f4, "v2:" + "b" * 64), previous=previous)
        self.assertNotIn("carry", sr.load_records(self.root)[selector])
        sr.record_passes(self.root, self.earned(row, "5" * 64, None))
        self.assertNotIn("output_digest", sr.load_records(self.root)[selector])

    def test_a_judgment_is_current_only_while_the_fingerprint_matches(self):
        from types import SimpleNamespace
        from unittest import mock

        rows = [self.row("leaf"), self.row("top")]
        selector = sr.locate(self.root, rows[0])["selector"]
        f1 = "1" * 64
        output = "v2:" + "a" * 64
        self.write("nix/test-recipe.nix", "{ value = 1; }\n")
        sr.record_passes(self.root, self.earned(rows[0], f1, output))
        self.assertEqual([c["selector"] for c in sr.classify(self.root, rows)[1]], [selector])
        self.write("nix/test-recipe.nix", "{ value = 2; }\n")
        args = SimpleNamespace(only=["leaf", "top"], reason="reviewed recipe change", author="Reviewer")
        with mock.patch.object(sr, "all_verification_rows", lambda root: rows), \
                mock.patch.object(sr, "current_fingerprinter", side_effect=AssertionError("crate hashing")):
            self.assertEqual(sr.cmd_justify(self.root, args), 1, "top has no pass to carry")
            self.assertNotIn("carry", sr.load_records(self.root)[selector])
            self.assertEqual(sr.cmd_justify(self.root, SimpleNamespace(**{**vars(args), "only": ["leaf"]})), 0)
            entry = sr.load_records(self.root)[selector]["carry"]
            self.assertEqual((entry["kind"], entry["from_fingerprint"], entry["reason"], entry["author"]),
                             ("judgment", f1, "reviewed recipe change", "Reviewer"))
            self.assertEqual(entry["input_scope"], "manifest")
            self.assertEqual(entry["covers"], ["input_changed:file:nix/test-recipe.nix"])
            _, current = sr.classify(self.root, rows)
            self.assertEqual([c["selector"] for c in current], [selector])
            self.assertEqual(current[0]["manifest_reasons"][-1], "justified")
            self.write("crates/leaf/src/lib.rs", "pub fn unrelated() -> u8 { 9 }\n")
            self.write("crates/antecedent/data/matrix_admission.rs", "const OWED: &[&str] = &[];\n")
            self.assertEqual([c["selector"] for c in sr.classify(self.root, rows)[1]], [selector])
            self.write("nix/test-recipe.nix", "{ value = 3; }\n")
            self.assertEqual(sr.classify(self.root, rows)[1], [])
            self.assertEqual(sr.cmd_justify(self.root, SimpleNamespace(**{**vars(args), "only": ["leaf"]})), 0)
            replaced = sr.load_records(self.root)[selector]["carry"]
            self.assertEqual(replaced["from_fingerprint"], f1, "the new judgment still starts at the earn")
            self.assertNotEqual(replaced["to_fingerprint"], entry["to_fingerprint"])
            self.assertEqual(len(sr.classify(self.root, rows)[1]), 1)
            previous = sr.verified_carry_records(self.root, sr.load_records(self.root), [selector])
            sr.record_passes(self.root, self.earned(rows[0], "2" * 64, output), previous=previous)
            carried = sr.load_records(self.root)[selector]
            self.assertTrue(sr.valid_carry(carried))
            self.assertEqual(carried["carry"]["from_fingerprint"], f1, "a rerun spans from the original earn")
            self.assertEqual(carried["carry"]["to_fingerprint"], "2" * 64)
            sr.write_records(self.root, {selector: {**carried, "dependency_manifest": "d" * 64}})
            self.assertEqual(sr.cmd_justify(self.root, SimpleNamespace(**{**vars(args), "only": ["leaf"]})), 1)

    def test_records_round_trip_and_rows_without_carry_render_as_before(self):
        records = {
            "a::t::plain": {"roles": ["verification"], "commit": "c", "dirty": False, "fingerprint": "f",
                            "recorded_at": "t", "dependency_manifest": "pass:verification:a::t::plain"},
            "a::t::carried": {"roles": ["verification"], "commit": "c", "dirty": True, "fingerprint": "f2",
                              "recorded_at": "t", "output_digest": "aaaa",
                              "carry": make_span("judgment", "a" * 64, "b" * 64, 'quote " and \\ slash', "charles",
                                                 from_commit="c", to_commit="d", input_scope="manifest",
                                                 covers=["input_changed:file:x"])},
        }
        sr.write_records(self.root, records)
        text = (self.root / sr.RECORDS).read_text(encoding="utf-8")
        loaded = sr.load_records(self.root)
        self.assertEqual(loaded["a::t::carried"]["carry"], records["a::t::carried"]["carry"])
        self.assertNotIn("output_digest", loaded["a::t::plain"])
        sr.write_records(self.root, loaded)
        self.assertEqual((self.root / sr.RECORDS).read_text(encoding="utf-8"), text)
        self.assertTrue(text.endswith(
            '\n[[record]]\ntest = "a::t::plain"\nroles = ["verification"]\npassed = true\ncommit = "c"\n'
            'dirty = false\nfingerprint = "f"\nrecorded_at = "t"\n'
            'dependency_manifest = "pass:verification:a::t::plain"\n'))

    def test_the_committed_ledger_rows_render_byte_identically(self):
        committed = Path(__file__).resolve().parents[1] / sr.RECORDS
        if not committed.is_file():
            self.skipTest("no committed ledger")
        if "\ncarry = [" in committed.read_text(encoding="utf-8"):
            self.skipTest("the committed ledger still holds chain-shaped carries: run carry_spans.py migrate")
        self.write(sr.RECORDS, committed.read_text(encoding="utf-8"))
        sr.write_records(self.root, sr.load_records(self.root))
        rendered, original = (self.root / sr.RECORDS).read_text(encoding="utf-8"), committed.read_text(encoding="utf-8")
        if "\n[[record]]" not in original:
            # An empty ledger (every pass owed) renders no rows either.
            self.assertNotIn("\n[[record]]", rendered)
            return
        self.assertEqual(rendered[rendered.index("\n[[record]]"):], original[original.index("\n[[record]]"):])

    def test_status_reports_spans_by_kind_and_judged_and_owing_records(self):
        import contextlib
        import io

        output = "v2:" + "a" * 64
        equal = make_span("output_equivalent", "a" * 64, "b" * 64, "output digest unchanged", "s")
        judged = make_span("judgment", "b" * 64, "c" * 64, "why", "charles", input_scope="manifest", covers=[])
        owing = owing_span("b" * 64, None)
        base = {"fingerprint": "b" * 64, "output_digest": output}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            sr.report_carry({"x": {**base, "carry": equal}, "y": {**base, "carry": judged},
                             "o": {**base, "carry": owing},
                             "old": {**base, "output_digest": "abcd", "carry": equal},
                             "chain": {**base, "carry": [equal]}, "z": {}}, {"x"})
        text = out.getvalue()
        self.assertIn("carried passes by span: judgment: 1, output_equivalent: 1", text)
        self.assertIn("judged: y", text)
        self.assertNotIn("judged: x", text)
        self.assertIn("owes a span judgment: o", text)
        self.assertNotIn("chain", text.replace("never a chain", ""))
        self.assertNotIn("historical, unverified output equivalence: x", text)


class SpanTests(Fixture):
    """A record holds at most one span; a pass whose span is not valid is flagged."""

    def test_a_chain_shaped_or_inconsistent_carry_is_invalid_and_flags_the_record(self):
        earn, other = "1" * 64, "2" * 64
        output = "v2:" + "a" * 64
        record = {"fingerprint": earn, "commit": "c", "output_digest": output}
        judged = make_span("judgment", earn, other, "r", "a", input_scope="manifest", covers=[])
        equal = make_span("output_equivalent", other, earn, "r", "a")
        self.assertTrue(sr.valid_carry(record))
        self.assertTrue(sr.valid_carry({**record, "carry": judged}))
        self.assertTrue(sr.valid_carry({**record, "carry": equal}))
        self.assertFalse(sr.valid_carry({**record, "carry": [judged]}), "a list is the earlier chain shape")
        self.assertFalse(sr.valid_carry({**record, "carry": {**judged, "from_fingerprint": other}}),
                         "a judgment starts at the record's own earn")
        self.assertFalse(sr.valid_carry({**record, "carry": {**equal, "to_fingerprint": other}}),
                         "an equivalence ends at the rerun that holds the digest")
        self.assertFalse(sr.valid_carry({**record, "output_digest": None, "carry": equal}))
        self.assertFalse(sr.valid_carry({**record, "carry": {**judged, "from_commit": "other"}}))
        row = self.row("leaf")
        self.write("nix/test-recipe.nix", "{ value = 1; }\n")
        sr.record_passes(self.root, CarryForwardTests.earned(self, row, earn, output))
        ledger = self.root / sr.RECORDS
        ledger.write_text(ledger.read_text(encoding="utf-8") + f"carry = [{sr.render_span(judged)}]\n",
                          encoding="utf-8")
        self.assertIsInstance(sr.load_records(self.root)[sr.locate(self.root, row)["selector"]]["carry"], list)
        owed, _ = sr.classify(self.root, [row])
        self.assertIn("invalid_carry_span", owed[0]["manifest_reasons"])

    def test_a_span_that_owes_its_judgment_is_flagged_and_justify_clears_it_by_replacing(self):
        from types import SimpleNamespace
        from unittest import mock

        row = self.row("leaf")
        selector = sr.locate(self.root, row)["selector"]
        output = "v2:" + "a" * 64
        f1 = "1" * 64
        self.write("nix/test-recipe.nix", "{ value = 1; }\n")
        sr.record_passes(self.root, CarryForwardTests.earned(self, row, f1, output))
        records = sr.load_records(self.root)
        records[selector]["carry"] = owing_span(f1, records[selector]["commit"])
        sr.write_records(self.root, records)
        _, current = sr.classify(self.root, [row])
        self.assertEqual([c["selector"] for c in current], [selector], "its own earn still matches")
        self.write("nix/test-recipe.nix", "{ value = 2; }\n")
        owed, _ = sr.classify(self.root, [row])
        self.assertIn("span_judgment_owed", owed[0]["manifest_reasons"])
        args = SimpleNamespace(only=["leaf"], reason="reviewed over earn to tip", author="Reviewer")
        with mock.patch.object(sr, "all_verification_rows", lambda root: [row]):
            self.assertEqual(sr.cmd_justify(self.root, args), 0)
        span = sr.load_records(self.root)[selector]["carry"]
        self.assertNotIn("owes", span)
        self.assertEqual((span["from_fingerprint"], span["covers"]), (f1, ["input_changed:file:nix/test-recipe.nix"]))
        self.assertEqual([c["selector"] for c in sr.classify(self.root, [row])[1]], [selector])


class OneScientificEntryPoint(unittest.TestCase):
    """Verification assertions run in one place; the lanes and gates do not duplicate it."""

    root = Path(__file__).resolve().parents[1]

    def read(self, relative: str) -> str:
        return (self.root / relative).read_text(encoding="utf-8")

    def test_the_verification_recipe_builds_optimized_and_records_no_gate_session(self):
        records = self.read("assurance/verification/verification_records.py")
        recipe = self.read("assurance/nix/evidence-common.nix")
        self.assertIn("CARGO_PROFILE_TEST_OPT_LEVEL=2", recipe)
        self.assertIn("CARGO_PROFILE_TEST_DEBUG=line-tables-only", recipe)
        self.assertNotIn("GateSession", records)

    def test_workspace_features_match_the_engineering_lane(self):
        from _repo import WORKSPACE_TEST_FEATURES

        runner = self.read("scripts/test.sh")
        line = next(ln for ln in runner.splitlines() if ln.startswith("workspace=("))
        declared = line.split("--features ", 1)[1].rstrip(")").split(",")
        # The lane also builds the optional learner and Gaussian-process features of the
        # two crates that own them; every other feature is the workspace test build's.
        optional = ("antecedent-learn/", "antecedent-model/")
        self.assertEqual(sorted(f for f in declared if not f.startswith(optional)), sorted(WORKSPACE_TEST_FEATURES))

    def test_evidence_audit_has_no_second_runner(self):
        self.assertNotIn("run-scientific", self.read("scripts/evidence_audit.py"))
        self.assertIn("verification.sh\" run", self.read("scripts/test.sh"))

    def test_no_registry_row_selects_tests_by_substring(self):
        for path in sorted((self.root / "parity").rglob("*.toml")):
            self.assertNotIn("composition_filter", path.read_text(encoding="utf-8"), path.as_posix())

    def test_ledger_wrappers_only_resolve_their_rows(self):
        self.assertNotIn("cargo test", self.read("scripts/gate_gcm_conformance.sh").replace("cargo bench", ""))


class OnlyAndCurrencyGates(unittest.TestCase):
    """`--only` selection, per-batch recording, and CI executing neither lane."""

    root = Path(__file__).resolve().parents[1]

    def read(self, relative: str) -> str:
        return (self.root / relative).read_text(encoding="utf-8")

    def test_only_matches_substring_or_glob_on_selector_path_and_id(self):
        item = {"selector": "p::t::mod::name", "evidence_test": "crates/p/tests/t.rs", "id": "cap.one"}
        self.assertTrue(sr.matches_only(item, []))
        self.assertTrue(sr.matches_only(item, ["mod::name"]))
        self.assertTrue(sr.matches_only(item, ["p::t::*::name"]))
        self.assertTrue(sr.matches_only(item, ["crates/p/tests"]))
        self.assertTrue(sr.matches_only(item, ["cap.one"]))
        self.assertFalse(sr.matches_only(item, ["other"]))

    def test_run_records_after_every_batch(self):
        body = self.read("assurance/verification/verification_records.py")
        loop = body[body.index("for (crate, target), todo in sorted(groups.items())"):]
        self.assertLess(loop.index("record_passes"), loop.index("return failed"))

    def test_ci_checks_records_and_executes_neither_lane(self):
        gate = self.read("engineering/gates.toml")
        self.assertIn('"scripts/check_records.py"', gate)
        self.assertNotIn("test.sh", gate)
        self.assertNotIn("test.sh verification", self.read("scripts/gate_release_candidate.sh"))
        workflow = self.read(".github/workflows/ci.yml")
        job = workflow[workflow.index("\n  records:"):workflow.index("\n  python-lint:")]
        self.assertNotIn("nextest", job)
        self.assertIn("gates.py run --section records", job)


if __name__ == "__main__":
    unittest.main()


class ExactTestNameTests(unittest.TestCase):
    def test_module_prefix_belongs_to_the_selected_cargo_target(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "crates/c/tests/reference.rs"
            source.parent.mkdir(parents=True)
            source.write_text("#[test]\nfn hand_calculation() {}\n", encoding="utf-8")
            row = {"evidence_test": "crates/c/tests/reference.rs"}
            suite = source.with_name("suite_01.rs")
            with (
                patch("test_evidence.target_root", return_value=(suite, "c", ["--test", "suite_01"])),
                patch("test_evidence.module_path", return_value="reference::"),
            ):
                self.assertEqual(sr.exact_test_name(root, row, {
                    "selector": "c::reference::hand_calculation",
                    "target": ["--test", "reference"],
                }), "hand_calculation")
                self.assertEqual(sr.exact_test_name(root, row, {
                    "selector": "c::suite_01::reference::hand_calculation",
                    "target": ["--test", "suite_01"],
                }), "reference::hand_calculation")

    def test_inline_modules_are_part_of_the_name_and_a_missing_test_stops(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "crates/c/src/analysis/execute.rs"
            source.parent.mkdir(parents=True)
            source.write_text(
                "pub fn run() {}\n#[cfg(test)]\nmod tests {\n    mod only {\n"
                "        #[test]\n        fn pinned_truth() {}\n    }\n}\n#[test]\nfn top_level() {}\n",
                encoding="utf-8",
            )
            row = {"evidence_test": "crates/c/src/analysis/execute.rs"}
            info = {"selector": "c::lib::analysis::execute::pinned_truth"}
            self.assertEqual(sr.exact_test_name(root, row, info), "analysis::execute::tests::only::pinned_truth")
            info = {"selector": "c::lib::analysis::execute::top_level"}
            self.assertEqual(sr.exact_test_name(root, row, info), "analysis::execute::top_level")
            with self.assertRaises(sr.SelectorError):
                sr.exact_test_name(root, row, {"selector": "c::lib::analysis::execute::absent"})

    def test_a_run_that_matches_no_test_is_an_error_not_a_failure(self):
        from types import SimpleNamespace

        def run(*_args, **_kwargs):
            return SimpleNamespace(returncode=0, stdout="\nrunning 0 tests\n\ntest result: ok. 0 passed\n", stderr="")
        info = {"selector": "c::lib::m::t", "crate": "c", "libtest": "m::t"}
        with self.assertRaises(sr.SelectorError):
            sr.capture_one(Path("/tmp"), "/bin/test", info, {}, run,
                           llvm_tools={"llvm-profdata": "llvm-profdata", "llvm-cov": "llvm-cov"})
