"""Run locally with python3 -m unittest discover -s tools/numerical-integrity."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from checks import SourceCoverage, branch_gaps, check_references, gaps, read_faer_report, unit_coverage
from run import Site, oracle_packages, read_inventory
from shadow import PASS_FLAGS, WARNING, diagnostics, group_diagnostics, preflight, streamed_diagnostics, summarize_diagnostics
from shadow_link import instrument_test
from shadow_split import build_preparation_pass, llvm_tools
from triage import batch_replays, triage, triage_batches


def site(kind="comparison"):
    return Site("fixture", "guard", "lib.rs", 1, 0, "lib.rs", 3, 5, 3, 9, kind)


def profile(count, outcomes):
    return {"data": [{"files": [{
        "filename": "/fixture/lib.rs",
        "segments": [[3, 1, count, True, True, False], [3, 10, 0, False, False, False]],
        "branches": [[3, 5, 3, 9, *outcomes, 0, 0, 4]],
    }]}]}


class NumericalIntegrityTests(unittest.TestCase):
    def test_compiler_discovery_distinguishes_types_and_sees_new_branches(self):
        driver_source = Path(__file__).with_name("driver.rs")
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            driver = folder / "driver"
            subprocess.run(
                ["rustc", "--edition", "2024", "-C", "rpath=yes", str(driver_source), "-o", driver],
                env={**os.environ, "RUSTC_BOOTSTRAP": "1"}, check=True,
            )
            rustc = subprocess.check_output(["rustup", "which", "rustc"], text=True).strip()
            source = folder / "fixture.rs"
            source.write_text(
                "pub fn integer(a: u64, b: u64) -> u64 { a + b }\n"
                "pub fn numeric(a: f64, b: f64) -> f64 { a + b }\n"
                "pub fn new_fallback(a: f64, b: f64) -> f64 {\n"
                "    if a.is_finite() { a / b } else { a - b }\n"
                "}\n"
            )
            subprocess.run(
                [driver, rustc, "--edition", "2024", "--crate-type", "lib", "--emit", "metadata",
                 "--cfg", 'feature="example"', "--out-dir", folder, source],
                env={**os.environ, "ANTECEDENT_NUMERIC_ROOT": work,
                     "ANTECEDENT_NUMERIC_INVENTORY": work}, check=True,
            )
            _, sites, configurations = read_inventory(folder)
            self.assertEqual(configurations, {"fixture": [{"target": "host", "features": ("example",)}]})
            self.assertEqual(
                {(site.routine, site.kind) for site in sites},
                {("numeric", "add-sub"), ("new_fallback", "comparison"),
                 ("new_fallback", "mul-div"), ("new_fallback", "add-sub")},
            )

    def test_compiler_executes_higher_precision_shadow(self):
        tool = Path(__file__).resolve().parent
        host = subprocess.check_output(["rustc", "-vV"], text=True)
        if not any(target in host for target in ("aarch64-apple-darwin", "x86_64-unknown-linux-gnu")):
            self.skipTest("portable shadow control has only been set up on Apple Silicon and x86 Linux")
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            obj = folder / "shadow.o"
            binary = folder / "shadow-control"
            subprocess.run(
                ["rustc", "--edition", "2024", *PASS_FLAGS, "--emit", "obj", "-o", obj,
                 tool / "fixtures" / "shadow_input.rs"], check=True,
            )
            subprocess.run(
                ["rustc", "--edition", "2024", "-C", f"link-arg={obj}", "-o", binary,
                 tool / "fixtures" / "shadow_control.rs"],
                env={**os.environ, "RUSTC_BOOTSTRAP": "1"}, check=True,
            )
            actual = subprocess.check_output([binary], text=True)
            self.assertIn("binary64 result 0, compiler-generated binary128 shadow 1", actual)

    def test_shadow_preparation_materializes_relocations_on_phi_edges(self):
        clang = os.environ.get("ANTECEDENT_TEST_NSAN_CLANG")
        if not clang:
            self.skipTest("set ANTECEDENT_TEST_NSAN_CLANG to a Linux LLVM installation")
        tools = llvm_tools(clang)
        fixture = Path(__file__).with_name("fixtures") / "shadow_relocation.ll"
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            plugin = build_preparation_pass(folder, tools)
            result = subprocess.check_output(
                [tools["opt"], f"-load-pass-plugin={plugin}",
                 "-passes=antecedent-nsan-prepare,nsan,verify", "-S", fixture], text=True,
            )
        self.assertIn("phi fp128", result)
        self.assertIn("store fp128", result)
        self.assertNotIn("double bitcast (i64 ptrtoint", result)

    def test_shadow_detaches_runtime_diagnostics_from_test_failures(self):
        stderr = "old line\nWARNING: NumericalStabilitySanitizer: comparison results depend on precision\nstack\n"
        self.assertEqual(len(diagnostics(stderr)), 1)
        self.assertIn("stack", diagnostics(stderr)[0])
        self.assertEqual(list(streamed_diagnostics(stderr.splitlines(keepends=True))), diagnostics(stderr))
        with self.assertRaisesRegex(ValueError, "requires an x86_64 Linux GNU host"):
            preflight("clang", Path.cwd(), Path.cwd(), "host: aarch64-apple-darwin", None)

    def test_shadow_link_replaces_only_the_rust_test_object(self):
        with tempfile.TemporaryDirectory() as work:
            directory = Path(work)
            output = directory / "workspace_test-aabb"
            source = directory / f"{output.name}.workspace_test.hash-cgu.0.rcgu.o"
            auxiliary = directory / f"{output.name}.startup.rcgu.o"
            ir = output.with_suffix(".ll")
            ir.touch()
            cache = directory / "shadow"
            cache.mkdir()

            def compile_module(input_ir, destination, tools, plugin):
                self.assertEqual(input_ir, ir)
                destination.touch()
                return {"with_shadow_ir": ["test_body"]}

            command = [str(auxiliary), str(source), "-o", str(output)]
            with patch("shadow_link.split_module", side_effect=compile_module):
                linked = instrument_test(command, cache, {}, None)
            self.assertEqual(linked, [str(auxiliary), str(cache / source.name), "-o", str(output)])
            self.assertEqual(json.loads((cache / f"test-{output.name}.json").read_text()),
                             {output.name: {"with_shadow_ir": ["test_body"]}})
            second = directory / f"{output.name}.workspace_test.hash-cgu.1.rcgu.o"
            for object_path in (source, second):
                object_path.with_suffix(".ll").touch()
            def compile_split(input_ir, destination, tools, plugin):
                self.assertIn(input_ir, (source.with_suffix(".ll"), second.with_suffix(".ll")))
                destination.touch()
                return {"with_shadow_ir": ["test_body"]}

            command = [str(auxiliary), str(source), str(second), "-o", str(output)]
            with patch("shadow_link.split_module", side_effect=compile_split):
                linked = instrument_test(command, cache, {}, None)
            self.assertEqual(linked, [str(auxiliary), str(cache / source.name), str(cache / second.name),
                                      "-o", str(output)])

    def test_shadow_unit_timeout_preserves_warnings_without_a_profile(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            binary = folder / "fixture"
            artifact = json.dumps({"reason": "compiler-artifact", "executable": str(binary),
                                   "profile": {"test": True}, "target": {"kind": ["lib"], "name": "fixture"},
                                   "manifest_path": str(folder / "Cargo.toml")})

            def warn_then_timeout(command, *, stdout, timeout, **_):
                stdout.write(f"test math::slow ... {WARNING} inconsistent shadow results\n")
                raise subprocess.TimeoutExpired(command, timeout)

            with patch("checks.llvm_tools", return_value=("fixture", [None, None])), patch(
                "checks.subprocess.run", side_effect=warn_then_timeout,
            ):
                report, _ = unit_coverage(artifact, folder, folder, [site()], shadow=True, shadow_timeout=30)
            self.assertEqual(report["unit_tests"], {"fixture": "timed_out"})
            self.assertIn("fixture", report["unavailable_profiles"])
            self.assertEqual(report["shadow_review_leads"][0]["test"], "math::slow")

    def test_batch_triage_prefers_a_representable_loss_and_reuses_the_build(self):
        lines = [
            "test changed_branch ... " + WARNING + " floating-point comparison results depend on precision\n",
            "    #0 0x0 in fixture::branch crates/fixture/src/lib.rs:52:10\n",
            "ok\n",
            "test lost_value ... " + WARNING + " inconsistent shadow results while checking return value\n",
            "double precision (native): dec: 0.0 hex: 0x0p+0\n",
            "shadow truncated to double : dec: 0.0 hex: 0x0.0000000000001p-1022\n",
            "    #0 0x0 in fixture::reduction crates/fixture/src/lib.rs:32:4\n",
            "ok\n",
        ]
        groups = group_diagnostics(streamed_diagnostics(lines, unit_tests=True), Path('/fixture'), keep_example=True)
        for group in groups:
            group.update(cases=["fixture"], replay_library="fixture")
        report = {"packages": ["fixture"], "unit_test_baseline": {
            "unit_tests": {"fixture": "passed"}, "shadow_review_leads": groups,
        }}
        ranked = triage(report)
        self.assertEqual([(row["test"], row["priority"]) for row in ranked],
                         [("lost_value", 1), ("changed_branch", 2)])
        commands = batch_replays(ranked, "clang", 2)
        self.assertEqual(len(commands), 1)
        self.assertTrue(commands[0].endswith("-p fixture --unit-test lost_value --unit-test changed_branch"))
        merged = triage_batches([report, report])
        self.assertEqual(len(merged), 2)
        self.assertEqual([row["occurrences"] for row in merged], [2, 2])

    def test_shadow_scope_discovers_new_oracle_files(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            checks = folder / "checks"
            checks.mkdir()
            (checks / "new_crate.rs").touch()
            libraries = {"new-crate": ("new_crate", []), "other": ("other", [])}
            self.assertEqual(oracle_packages(libraries, folder), {"new-crate": ("new_crate", [])})

    def test_shadow_groups_warning_addresses_at_the_same_workspace_site(self):
        def event(address, line):
            return (f"{WARNING} inconsistent shadow results while checking store to address {address}\n"
                    f"    #0 0x123 in solver /workspace/crates/kernel/src/lib.rs:{line}:2")
        leads = summarize_diagnostics(
            {"a": [event("0x10", 11), event("0x11", 11)], "b": [event("0x12", 12)]},
            Path("/workspace"),
        )
        self.assertEqual([(item["location"], item["count"], item["cases"]) for item in leads],
                         [("crates/kernel/src/lib.rs:11:2", 2, ["a"]),
                          ("crates/kernel/src/lib.rs:12:2", 1, ["b"])])

    def test_faer_report_preserves_failed_and_unchecked_status(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "faer.tsv"
            path.write_text(
                "pivoted_qr\t7\t3\tfailed\tfaer_backend.rs\t10\t1\tscaled error=0.1\n"
                "thin_svd\t2000\t2000\tunchecked\tfaer_backend.rs\t20\t2\twork limit\n"
            )
            events = read_faer_report(path)
            self.assertEqual([event["status"] for event in events], ["failed", "unchecked"])
            self.assertEqual(events[0]["columns"], 3)
            self.assertEqual(events[1]["location"], ["faer_backend.rs", 20, 2])

    def test_corrupt_unit_profile_keeps_other_units_in_report(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            entries = []
            for name in ("broken", "working"):
                (folder / f"unit-{name}.profraw").touch()
                entries.append(json.dumps({
                    "reason": "compiler-artifact", "executable": str(folder / name),
                    "profile": {"test": True}, "target": {"kind": ["lib"], "name": name},
                    "manifest_path": str(folder / "Cargo.toml"),
                }))
            with (patch("checks.llvm_tools", return_value=("host", ("llvm-profdata", "llvm-cov"))),
                  patch("checks.run", return_value=subprocess.CompletedProcess([], 0, "")),
                  patch("checks.profile_coverage", side_effect=[
                      subprocess.CalledProcessError(1, ["llvm-profdata"]),
                      SourceCoverage(profile(1, (1, 0)), Path("/fixture")),
                  ])):
                result, _ = unit_coverage("\n".join(entries), folder, folder, [site()])
        self.assertEqual(result["unavailable_profiles"], {"broken": "llvm-profdata exited with 1"})
        self.assertEqual(result["unit_tests"], {"broken": "passed", "working": "passed"})
        self.assertEqual(result["source_coverage_by_crate"]["fixture"]["source_sites_reached"], 1)

    def test_inventory_removes_duplicate_compiler_rows(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            row = "crate\tfixture\nsite\tfixture\tguard\tlib.rs\t1\t0\tlib.rs\t3\t5\t3\t9\tcomparison\n"
            for process in ("first", "second"):
                (folder / f"{process}.tsv").write_text(row)
            self.assertEqual(read_inventory(folder), (["fixture"], [site()], {}))

    def test_no_credit_for_absent_or_zero_count_regions(self):
        absent = SourceCoverage({"data": []}, Path("/fixture"))
        missed = SourceCoverage(profile(0, (0, 0)), Path("/fixture"))
        self.assertFalse(absent.reached(site()))
        self.assertFalse(missed.reached(site()))
        unreached, regimes, counts = gaps([site()], {"ordinary": [absent, missed]})
        self.assertEqual(unreached, [site()])
        self.assertEqual(regimes[0]["candidate_regimes_unobserved"],
                         ["boundary", "nonfinite", "ordinary"])
        self.assertEqual(counts["fixture"]["source_sites_reached"], 0)

    def test_two_independently_run_oracles_cover_opposite_branches(self):
        yes = SourceCoverage(profile(1, (1, 0)), Path("/fixture"))
        no = SourceCoverage(profile(1, (0, 1)), Path("/fixture"))
        self.assertEqual(branch_gaps([site()], {"ordinary": [yes]})[0]["missing"], ["false"])
        self.assertEqual(branch_gaps([site()], {"ordinary": [yes], "boundary": [no]}), [])

    def test_cyclic_test_helpers_resolve_the_oracle_call(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            (folder / "test.tsv").write_text(
                "helper\tordinary__test\thelper\n"
                "helper\thelper\tordinary__test\n"
                "reference\thelper\tcrates/kernels/src/lib.rs\t4\t26\n"
            )
            self.assertEqual(check_references(folder)["ordinary__test"],
                             [("crates/kernels/src/lib.rs", 4, 26)])


if __name__ == "__main__":
    unittest.main()
