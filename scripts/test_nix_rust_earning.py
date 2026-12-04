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
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import evidence_capture
import evidence_earning
from claim_passes import pass_ref, write_pass
from evidence_manifests import manifest_id, stored_form
import evidence_platforms
import nix_artifact_identity
import measurement_runner
import nix_evidence_build
import nix_evidence_capture
import nix_evidence_engineering_fixture
import nix_evidence_source
import verification_records as verification


class _TracedLock:
    """`CHECKOUT_LOCK`, recording which threads take it and for how long."""

    def __init__(self):
        self.lock = threading.RLock()
        self.threads = set()

    def __enter__(self):
        self.lock.acquire()
        self.threads.add(threading.current_thread().name)
        return self

    def __exit__(self, *exc):
        self.lock.release()

    acquire = __enter__

    def release(self):
        self.lock.release()

    def held(self) -> bool:
        return self.lock._is_owned()


class NixRustEarning(unittest.TestCase):
    def earn(self, root: Path, targets: dict[str, int], *, test_seconds: float = 0.0,
             record_seconds: dict[str, float] | None = None, heads=None, workers: int = 4) -> dict:
        """Earn `targets` (crate -> rows) with doubled tests and records; what was observed."""
        (root / "assurance/verification").mkdir(parents=True, exist_ok=True)
        rows = [{"name": f"{crate}{i}", "crate": crate} for crate, count in targets.items() for i in range(count)]
        seen = {"marks": [], "running": 0, "peak": 0, "during_recording": 0, "recording": 0,
                "checks": 0, "checks_unlocked": 0, "calls_locked": 0, "records": [], "published": []}
        guard = threading.Lock()
        lock = _TracedLock()

        def locate(_, row):
            return {"lang": "rust", "crate": row["crate"], "target": ["--lib"],
                    "selector": row["name"] + "::lib::test"}

        def build(_, wanted, *, deps_targets, check_reproducible, allowed_outputs, reuse_built_targets,
                  deps_features):
            self.assertTrue(reuse_built_targets)
            # Every verification target is in the shared dependency build.
            self.assertTrue(set(wanted) <= set(deps_targets))
            self.assertEqual(deps_features, {})
            self.assertFalse(check_reproducible)
            seen["built"] = (sorted(wanted), dict(allowed_outputs))
            return {(crate, kind, name): {
                "source": {"commit": "head", "store_path": "/nix/store/source", "nar_hash": "nar"},
                "artifact": {"output": "/nix/store/shared", "binary": f"targets/{crate}/lib/lib/bin/test",
                             "crate": crate, "target_kind": kind, "target_name": name,
                             "source": "/nix/store/source", "source_nar_hash": "nar"},
                "sandbox_verified": False, "evidence_authorized": False}
                for crate, kind, name in wanted}

        class Snapshot:
            def __init__(self, _, row, binding, fp, *, nix_build, allowed_outputs, prepared):
                # Each row is snapshotted inside its own target's checks.
                self.nix_policy = prepared.policy(nix_build)
                self.name = row["name"]
                self.manifest = {"record": {"fingerprint": "fp"}}

            def mark_nix_executed(self, binary, *, checkout_checked=False):
                seen["marks"].append((binary, checkout_checked))

            def publish(self, *, checkout_checked=False, stage=False):
                self.stored = {**self.manifest, "name": self.name, "inputs": []}
                if not stage:
                    self.write_staged()
                return manifest_id(stored_form(self.stored)[0])

            def write_staged(self):
                assert lock.held(), "a pass is written only under the checkout lock"
                seen["published"].append(self.name)
                self.outputs = [write_pass(root, pass_ref("verification", self.name + "::lib::test"),
                                           self.stored)]
                return self.outputs

        def ledger(*args, **kwargs):
            (root / "assurance/verification/records.toml").write_text("own ledger", encoding="utf-8")
            return len(args[1])

        def record(*args, **kwargs):
            assert lock.held(), "records are written only under the checkout lock"
            seen["records"].append([item["selector"] for item in args[1]])
            seen["record_kwargs"] = kwargs
            seen["record_rows"] = args[1]
            return ledger(*args, **kwargs)

        def test(*args, **kwargs):
            with guard:
                seen["running"] += 1
                seen["peak"] = max(seen["peak"], seen["running"])
                seen["during_recording"] += bool(seen["recording"])
            time.sleep(test_seconds)
            with guard:
                seen["running"] -= 1
            return {}

        def digest(_, info):
            # The slow part of recording a row, run outside the lock.
            assert not lock.held()
            with guard:
                seen["recording"] += 1
            time.sleep((record_seconds or {}).get(info["crate"], 0.0))
            with guard:
                seen["recording"] -= 1
            return "v2:" + "a" * 64

        commits = iter(heads) if heads is not None else None

        def clean(*args, **kwargs):
            seen["checks"] += 1
            seen["checks_unlocked"] += not lock.held()
            return (next(commits) if commits is not None else "head"), "sha1"

        real_run = subprocess.run

        def counted(*args, **kwargs):
            seen["calls_locked"] += lock.held()
            return real_run(*args, **kwargs)

        try:
            with contextlib.ExitStack() as stack:
                enter = stack.enter_context
                enter(patch.object(evidence_capture, "CAPTURE_WORKERS", workers))
                enter(patch.object(evidence_capture, "_THREADS", None))
                stack.callback(lambda: evidence_capture._THREADS and evidence_capture._THREADS.shutdown())
                enter(patch.object(nix_evidence_capture, "CHECKOUT_LOCK", lock))
                enter(patch.object(subprocess, "run", side_effect=counted))
                enter(patch.object(verification, "locate", side_effect=locate))
                enter(patch.object(verification, "exact_test_name", return_value="test"))
                enter(patch.object(verification, "capture_one", side_effect=test))
                seen["preflight"] = enter(patch.object(nix_evidence_engineering_fixture, "run_fixture"))
                enter(patch.object(verification, "Fingerprinter"))
                enter(patch.object(verification, "withdraw_records", side_effect=ledger))
                enter(patch.object(verification, "record_passes", side_effect=record))
                enter(patch.object(verification, "output_digest", side_effect=digest))
                enter(patch.object(evidence_earning, "Snapshot", Snapshot))
                enter(patch.object(evidence_earning, "select_items"))
                enter(patch.object(evidence_earning, "require_compile_environment"))
                enter(patch.object(evidence_earning, "_validated_build", return_value={"policy": 1}))
                enter(patch.object(evidence_earning, "_git_status", return_value=b""))
                seen["recheck"] = enter(patch.object(nix_artifact_identity, "recheck_artifact"))
                seen["recheck_capture"] = enter(patch.object(nix_evidence_capture, "recheck_artifact"))
                enter(patch.object(nix_evidence_capture, "_verified_snapshot", return_value=(root, "head")))
                seen["verify_run"] = enter(patch.object(nix_evidence_capture, "verify_run_snapshots"))
                enter(patch.object(nix_evidence_capture, "map_coverage_sources", return_value={}))
                enter(patch.object(nix_evidence_build, "build_committed_targets", side_effect=build))
                enter(patch.object(verification, "all_verification_rows", return_value=rows))
                # No measurement group: the dependency build lists the verification targets.
                enter(patch.object(measurement_runner, "load_groups", return_value=[]))
                enter(patch.object(evidence_platforms, "earning_platform"))
                enter(patch.object(evidence_platforms, "require_sandbox"))
                enter(patch.object(evidence_platforms, "validate_build"))
                enter(patch.object(nix_evidence_source, "_clean_head", return_value=("head", "sha1")))
                enter(patch.object(nix_evidence_capture, "_clean_head", side_effect=clean))
                seen["result"] = verification.earn_rust(root, rows)
        finally:
            seen["lock_threads"] = lock.threads
        return seen

    def test_one_build_serves_every_target_and_each_tracks_its_own_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            seen = self.earn(root, {"a": 1, "b": 1})
            self.assertEqual(seen["result"], 0)
            # The boundary preflight runs once, before the derivation is built.
            seen["preflight"].assert_called_once_with()
            # Each target's artifact is re-checked around its snapshots and around its run.
            self.assertEqual(sorted(call.args[1]["binary"] for call in seen["recheck"].call_args_list),
                             ["targets/a/lib/lib/bin/test"] * 2 + ["targets/b/lib/lib/bin/test"] * 2)
            self.assertEqual(sorted(call.args[1]["binary"] for call in seen["recheck_capture"].call_args_list),
                             ["targets/a/lib/lib/bin/test"] * 2 + ["targets/b/lib/lib/bin/test"] * 2)
            # One derivation, built from a clean checkout before any record is written.
            self.assertEqual(seen["built"], ([("a", "lib", ""), ("b", "lib", "")], {}))
            # Every row is bound to its executable, the checkout checked once per target.
            self.assertEqual(sorted(seen["marks"]), [("/nix/store/shared/targets/a/lib/lib/bin/test", True),
                                                     ("/nix/store/shared/targets/b/lib/lib/bin/test", True)])
            # Records are written together, at the end of this short run.
            self.assertEqual([sorted(batch) for batch in seen["records"]], [["a0::lib::test", "b0::lib::test"]])
            self.assertEqual(seen["record_kwargs"]["source_state"], ("head", False))
            self.assertEqual(seen["record_rows"][0]["output_digest"], "v2:" + "a" * 64)
            seen["verify_run"].assert_called_once()

    def test_tests_run_concurrently_and_while_a_target_is_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            seen = self.earn(Path(directory).resolve(), {"a": 1, "b": 4, "c": 4, "d": 4},
                             test_seconds=0.2, record_seconds={"a": 1.0})
            self.assertEqual(seen["result"], 0)
            # Up to the slot count at once, and tests kept starting while `a` was recorded.
            self.assertEqual(seen["peak"], 4)
            self.assertGreaterEqual(seen["during_recording"], 4)
            # Only the recording thread ever takes the checkout lock; tests never do.
            self.assertEqual(seen["lock_threads"], {threading.main_thread().name})

    def test_each_target_checks_the_checkout_once_and_runs_nothing_else_under_the_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            targets = {f"t{i}": 2 for i in range(30)}
            seen = self.earn(Path(directory).resolve(), targets)
            self.assertEqual(seen["result"], 0)
            # One check (one `git status`) per target before its writes, one per records write.
            flushes = len(seen["records"])
            self.assertEqual(flushes, 2)  # after 20 targets, then the last 10
            self.assertEqual(seen["checks"], len(targets) + 1)
            self.assertEqual(seen["checks_unlocked"], 0)
            self.assertEqual(seen["calls_locked"], 0)
            self.assertEqual(sum(map(len, seen["records"])), 60)

    def test_a_checkout_change_mid_run_is_refused_before_the_next_write(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            seen = {}
            with self.assertRaisesRegex(ValueError, "checkout HEAD changed"):
                seen = self.earn(root, {"a": 1, "b": 1, "c": 1}, workers=1,
                                 heads=["head", "moved", "moved", "moved"])
            # The first target was written; nothing after the change, and no record at all.
            passes = (root / "assurance/passes.json").read_text(encoding="utf-8")
            self.assertEqual(passes.count("::lib::test"), 1)
            self.assertEqual((root / "assurance/verification/records.toml").read_text(encoding="utf-8"),
                             "own ledger")  # as withdrawn: no record was written
            self.assertEqual(seen, {})

    def test_policy_failure_precedes_withdrawal_and_capture(self):
        info = {"lang": "rust", "crate": "a", "target": ["--lib"], "selector": "a::lib::test"}
        with (
            patch.object(verification, "locate", return_value=info),
            patch.object(verification, "exact_test_name", return_value="test"),
            patch.object(nix_evidence_engineering_fixture, "run_fixture"),
            patch.object(verification, "Fingerprinter"),
            patch.object(verification, "withdraw_records") as withdraw,
            patch.object(evidence_earning, "require_compile_environment"),
            patch.object(nix_evidence_build, "build_committed_targets",
                         return_value={("a", "lib", ""): {"source": {"commit": "head"}}}),
            patch.object(verification, "all_verification_rows", return_value=[{}]),
            patch.object(measurement_runner, "load_groups", return_value=[]),
            patch.object(nix_evidence_capture, "prepare_built_target") as capture,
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
            patch.object(measurement_runner, "load_groups", return_value=[]),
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
