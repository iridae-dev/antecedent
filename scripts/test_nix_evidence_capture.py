"""Mocked Nix capture checks: no verification assertion is executed."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)

import argparse
import unittest
from pathlib import Path
from unittest.mock import patch

import nix_evidence_capture as nix_capture
import verification_records


class NixCaptureTest(unittest.TestCase):
    root = Path("/tmp/nix-capture-fixture")
    row = {"evidence_test": "crates/toy/src/lib.rs", "evidence_assertion": "toy"}
    info = {"lang": "rust", "selector": "toy::lib::toy", "crate": "toy", "target": ["--lib"]}
    source = {"commit": "abc", "store_path": "/nix/store/source", "nar_hash": "nar"}
    artifact = {"source": "/nix/store/source", "source_nar_hash": "nar", "output": "/nix/store/output",
                "crate": "toy", "target_kind": "lib", "target_name": "", "binary": "targets/toy/lib/lib/bin/test"}
    built = {"source": source, "artifact": artifact, "sandbox_verified": False, "evidence_authorized": False}

    def test_cli_earns_owed_rust_rows_from_the_nix_build(self):
        row = {"selector": "crates/toy/src/lib.rs::t", "evidence_test": "crates/toy/src/lib.rs"}
        with patch.object(verification_records, "require_compile_environment", create=True), \
             patch("evidence_earning.require_compile_environment"), \
             patch.object(verification_records, "all_verification_rows", return_value=[row]), \
             patch.object(verification_records, "classify", return_value=([row], [])), \
             patch.object(verification_records, "earn_rust", return_value=0) as earn:
            args = argparse.Namespace(only=None, all=False)
            self.assertEqual(verification_records.cmd_run(self.root, args), 0)
        earn.assert_called_once()
        self.assertNotIn("backend", earn.call_args.kwargs)

    def test_binding_assertion_is_refused_before_any_earning(self):
        direct = {"selector": "tests/test_toy.py::test_toy", "evidence_test": "python/tests/test_toy.py"}
        with (patch("evidence_earning.require_compile_environment"),
              patch.object(verification_records, "all_verification_rows", return_value=[direct]),
              patch.object(verification_records, "classify", return_value=([direct], [])),
              patch.object(verification_records, "earn_rust") as earn,
              self.assertRaisesRegex(ValueError, "Rust test")):
            verification_records.cmd_run(self.root, argparse.Namespace())
        earn.assert_not_called()

    def test_capture_uses_exact_artifact_binary_and_rechecks_before_after(self):
        capture = {"/nix/store/source/crates/toy/src/lib.rs": {1}}
        mapped = {"/tmp/nix-capture-fixture/crates/toy/src/lib.rs": {1}}
        with patch.object(verification_records, "locate", return_value=self.info), \
             patch.object(verification_records, "exact_test_name", return_value="toy"), \
             patch.object(verification_records, "capture_one", return_value=capture) as execute, \
             patch.object(nix_capture, "materialize_committed_source", return_value={"commit": "abc"}), \
             patch.object(nix_capture, "import_committed_snapshot", return_value=self.source), \
             patch.object(nix_capture, "verify_committed_snapshot") as verify, \
             patch.object(nix_capture, "_clean_head", return_value=("abc", "sha1")) as clean, \
             patch.object(nix_capture, "recheck_artifact") as recheck, \
             patch.object(nix_capture, "map_coverage_sources", return_value=mapped) as remap:
            result = nix_capture.capture_built_target(self.root, [self.row], self.built)
        self.assertEqual(execute.call_args.args[1], "/nix/store/output/targets/toy/lib/lib/bin/test")
        self.assertEqual(execute.call_args.kwargs["llvm_tools"], {
            "llvm-profdata": "/nix/store/output/bin/llvm-profdata", "llvm-cov": "/nix/store/output/bin/llvm-cov"})
        self.assertEqual(result["coverage"][self.info["selector"]], mapped)
        self.assertFalse(result["sandbox_verified"])
        self.assertFalse(result["evidence_authorized"])
        # The checkout is checked before and after; the snapshot only when the run ends.
        self.assertEqual(verify.call_count, 0)
        self.assertEqual(clean.call_count, 2)
        self.assertEqual(recheck.call_count, 2)
        remap.assert_called_once()

    def test_capture_rechecks_on_exception_and_never_publishes(self):
        with (
            patch.object(verification_records, "locate", return_value=self.info),
            patch.object(verification_records, "exact_test_name", return_value="toy"),
            patch.object(verification_records, "capture_one", side_effect=RuntimeError("fixture failure")),
            patch.object(verification_records, "record_passes") as record,
            patch.object(nix_capture, "materialize_committed_source", return_value={"commit": "abc"}),
            patch.object(nix_capture, "import_committed_snapshot", return_value=self.source),
            patch.object(nix_capture, "verify_committed_snapshot") as verify,
            patch.object(nix_capture, "_clean_head", return_value=("abc", "sha1")) as clean,
            patch.object(nix_capture, "recheck_artifact") as recheck,
            self.assertRaisesRegex(RuntimeError, "fixture failure"),
        ):
            nix_capture.capture_built_target(self.root, [self.row], self.built)
        self.assertEqual(verify.call_count, 0)
        self.assertEqual(clean.call_count, 2)
        self.assertEqual(recheck.call_count, 2)
        record.assert_not_called()

    def test_unexpected_evidence_authorization_is_refused(self):
        built = {**self.built, "evidence_authorized": True}
        with (
            patch.object(verification_records, "locate", return_value=self.info),
            patch.object(verification_records, "exact_test_name", return_value="toy"),
            patch.object(verification_records, "capture_one") as execute,
            self.assertRaisesRegex(ValueError, "authorize"),
        ):
            nix_capture.capture_built_target(self.root, [self.row], built)
        execute.assert_not_called()

    def test_python_and_mixed_targets_refuse_before_capture(self):
        python = {"lang": "python", "crate": None, "target": [], "selector": "test_a.py::test_a"}
        other = {"lang": "rust", "crate": "other", "target": ["--lib"], "selector": "other::lib::toy"}
        with patch.object(verification_records, "locate", return_value=python), \
             patch.object(verification_records, "exact_test_name", return_value="toy"), \
             patch.object(verification_records, "capture_one") as execute:
            with self.assertRaisesRegex(ValueError, "Python"):
                nix_capture.capture_built_target(self.root, [self.row], self.built)
            execute.assert_not_called()
        with patch.object(verification_records, "locate", side_effect=[self.info, other]), \
             patch.object(verification_records, "exact_test_name", return_value="toy"), \
             patch.object(verification_records, "capture_one") as execute:
            with self.assertRaisesRegex(ValueError, "one Cargo target"):
                nix_capture.capture_built_target(self.root, [self.row, self.row], self.built)
            execute.assert_not_called()

    def run_targets(self, count: int, heads=None) -> tuple[int, int]:
        """Capture `count` targets and end the run; full snapshot checks and checkout checks."""
        clean = {"return_value": ("abc", "sha1")} if heads is None else {"side_effect": heads}
        with (
            patch.dict(nix_capture._SNAPSHOTS, clear=True),
            patch.object(verification_records, "locate", return_value=self.info),
            patch.object(verification_records, "exact_test_name", return_value="toy"),
            patch.object(verification_records, "capture_one", return_value={}),
            patch.object(nix_capture, "materialize_committed_source", return_value={"commit": "abc"}),
            patch.object(nix_capture, "import_committed_snapshot", return_value=self.source),
            patch.object(nix_capture, "verify_committed_snapshot") as verify,
            patch.object(nix_capture, "_clean_head", **clean) as checkout,
            patch.object(nix_capture, "recheck_artifact"),
            patch.object(nix_capture, "map_coverage_sources", return_value={}),
        ):
            for _ in range(count):
                nix_capture.capture_built_target(self.root, [self.row], self.built)
            self.assertEqual(nix_capture.verify_run_snapshots(self.root), 1)
        return verify.call_count, checkout.call_count

    def test_a_run_checks_its_snapshot_in_full_a_fixed_number_of_times(self):
        # The snapshot is this run's own copy of one commit: it is walked and hashed once at
        # the end of the run however many targets ran; each target checks the checkout.
        one, one_checkouts = self.run_targets(1)
        many, many_checkouts = self.run_targets(231)
        self.assertEqual(one, many)
        self.assertEqual(many, 1)
        self.assertEqual((one_checkouts, many_checkouts), (2, 462))

    def test_a_checkout_change_during_a_target_is_refused_before_results(self):
        with self.assertRaisesRegex(ValueError, "checkout HEAD changed"):
            self.run_targets(1, heads=[("abc", "sha1"), ("def", "sha1")])



if __name__ == "__main__":
    unittest.main()
