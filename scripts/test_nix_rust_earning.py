"""Nix Rust earning orchestration with disposable, mocked test captures."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)

import contextlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import evidence_earning
from claim_passes import pass_ref, write_pass
from evidence_manifests import manifest_id, stored_form
import evidence_platforms
import nix_artifact_identity
import nix_evidence_build
import nix_evidence_capture
import nix_evidence_engineering_fixture
import nix_evidence_source
import verification_records as verification


class NixRustEarning(unittest.TestCase):
    def test_one_build_serves_every_target_and_each_tracks_its_own_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "assurance/verification").mkdir(parents=True)
            rows = [{"name": "a"}, {"name": "b"}]
            seen = []
            marks = []

            def locate(_, row):
                name = row["name"]
                return {"lang": "rust", "crate": name, "target": ["--lib"], "selector": name + "::lib::test"}

            def build(_, targets, *, deps_targets, check_reproducible, allowed_outputs, reuse_built_targets):
                self.assertTrue(reuse_built_targets)
                self.assertFalse(check_reproducible)
                self.assertEqual(deps_targets, [("a", "lib", ""), ("b", "lib", "")])
                seen.append((sorted(targets), dict(allowed_outputs)))
                return {(crate, kind, name): {
                    "source": {"commit": "head", "store_path": "/nix/store/source"},
                    "artifact": {"output": "/nix/store/shared", "binary": f"targets/{crate}/lib/lib/bin/test"}}
                    for crate, kind, name in targets}

            class Snapshot:
                def __init__(self, _, row, binding, fp, *, nix_build, allowed_outputs, prepared):
                    # Each row is snapshotted inside its own target's checks.
                    self.nix_policy = prepared.policy(nix_build)
                    self.name = row["name"]
                    self.manifest = {"record": {"fingerprint": "fp"}}

                def mark_nix_executed(self, binary):
                    marks.append(binary)

                def publish(self):
                    manifest = {**self.manifest, "name": self.name, "inputs": []}
                    stored, _ = stored_form(manifest)
                    self.outputs = [write_pass(root, pass_ref("verification", self.name + "::lib::test"),
                                               manifest)]
                    return manifest_id(stored)

            def ledger(*args, **kwargs):
                (root / "assurance/verification/records.toml").write_text("own ledger", encoding="utf-8")
                return len(args[1])

            def capture(_, target_rows, built, run, **kwargs):
                return {"coverage": {row["name"] + "::lib::test": {} for row in target_rows}, "failures": []}

            with contextlib.ExitStack() as stack:
                enter = stack.enter_context
                enter(patch.object(verification, "locate", side_effect=locate))
                enter(patch.object(verification, "exact_test_name", return_value="test"))
                preflight = enter(patch.object(nix_evidence_engineering_fixture, "run_fixture"))
                enter(patch.object(verification, "Fingerprinter"))
                enter(patch.object(verification, "withdraw_records", side_effect=ledger))
                record = enter(patch.object(verification, "record_passes", side_effect=ledger))
                enter(patch.object(verification, "output_digest", return_value="v2:" + "a" * 64))
                enter(patch.object(evidence_earning, "Snapshot", Snapshot))
                enter(patch.object(evidence_earning, "select_items"))
                enter(patch.object(evidence_earning, "require_compile_environment"))
                enter(patch.object(evidence_earning, "_validated_build", return_value={"policy": 1}))
                enter(patch.object(evidence_earning, "_git_status", return_value=b""))
                recheck = enter(patch.object(nix_artifact_identity, "recheck_artifact"))
                enter(patch.object(nix_evidence_build, "build_committed_targets", side_effect=build))
                enter(patch.object(verification, "all_verification_rows", return_value=rows))
                enter(patch.object(nix_evidence_capture, "capture_built_target", side_effect=capture))
                enter(patch.object(evidence_platforms, "earning_platform"))
                enter(patch.object(evidence_platforms, "require_sandbox"))
                enter(patch.object(evidence_platforms, "validate_build"))
                enter(patch.object(nix_evidence_source, "_clean_head", return_value=("head", "sha1")))
                self.assertEqual(verification.earn_rust(root, rows), 0)
            # The boundary preflight runs once, before the derivation is built.
            preflight.assert_called_once_with()
            # Each target's artifact is re-checked once before and once after its snapshots.
            self.assertEqual(sorted(call.args[1]["binary"] for call in recheck.call_args_list),
                             ["targets/a/lib/lib/bin/test"] * 2 + ["targets/b/lib/lib/bin/test"] * 2)
            # One derivation, built from a clean checkout before any record is written.
            self.assertEqual(seen, [([("a", "lib", ""), ("b", "lib", "")], {})])
            # Targets are captured concurrently and recorded as each completes.
            self.assertEqual(sorted(marks), ["/nix/store/shared/targets/a/lib/lib/bin/test",
                                             "/nix/store/shared/targets/b/lib/lib/bin/test"])
            self.assertEqual(record.call_args.kwargs["source_state"], ("head", False))
            self.assertEqual(record.call_args.args[1][0]["output_digest"], "v2:" + "a" * 64)

    def test_policy_failure_precedes_withdrawal_and_capture(self):
        info = {"lang": "rust", "crate": "a", "target": ["--lib"], "selector": "a::lib::test"}
        with (
            patch.object(verification, "locate", return_value=info),
            patch.object(verification, "exact_test_name", return_value="test"),
            patch.object(nix_evidence_engineering_fixture, "run_fixture"),
            patch.object(verification, "Fingerprinter"),
            patch.object(verification, "withdraw_records") as withdraw,
            patch.object(evidence_earning, "require_compile_environment"),
            patch.object(nix_evidence_build, "build_committed_targets", return_value={("a", "lib", ""): {}}),
            patch.object(verification, "all_verification_rows", return_value=[{}]),
            patch.object(nix_evidence_capture, "capture_built_target") as capture,
            patch.object(evidence_platforms, "earning_platform"),
            patch.object(evidence_platforms, "require_sandbox"),
            patch.object(evidence_earning, "_validated_build", side_effect=RuntimeError("unreviewed")),
            patch.object(nix_evidence_source, "_clean_head", return_value=("head", "sha1")),
            self.assertRaisesRegex(RuntimeError, "unreviewed"),
        ):
            verification.earn_rust(Path("/tmp"), [{}])
        withdraw.assert_not_called()
        capture.assert_not_called()

    def test_a_weak_sandbox_refuses_before_the_preflight_or_the_build(self):
        info = {"lang": "rust", "crate": "a", "target": ["--lib"], "selector": "a::lib::test"}
        with (
            patch.object(verification, "locate", return_value=info),
            patch.object(verification, "exact_test_name", return_value="test"),
            patch.object(nix_evidence_engineering_fixture, "run_fixture") as preflight,
            patch.object(evidence_earning, "require_compile_environment"),
            patch.object(nix_evidence_build, "build_committed_targets") as built,
            patch.object(verification, "all_verification_rows", return_value=[{}]),
            patch.object(evidence_platforms, "earning_platform", return_value=evidence_platforms.DARWIN),
            patch.object(evidence_platforms, "require_sandbox",
                         side_effect=evidence_platforms.UnreviewedPlatform("sandbox")),
            patch.object(nix_evidence_source, "_clean_head", return_value=("head", "sha1")),
            self.assertRaisesRegex(evidence_platforms.UnreviewedPlatform, "sandbox"),
        ):
            verification.earn_rust(Path("/tmp"), [{}])
        preflight.assert_not_called()
        built.assert_not_called()


if __name__ == "__main__":
    unittest.main()
