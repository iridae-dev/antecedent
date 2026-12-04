"""Capture exact assertions from a verified Nix-built Rust target.

The verification runner owns authorization and publication. This module executes
the selected test binaries and returns their coverage for the runner to verify.
"""
from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import os
import subprocess
import tempfile
import threading
import types
from pathlib import Path

import evidence_capture
from nix_artifact_identity import recheck_artifact, target_binary
from nix_evidence_source import (
    _clean_head,
    import_committed_snapshot,
    map_coverage_sources,
    materialize_committed_source,
    verify_committed_snapshot,
)


VERIFICATION_TIMINGS = Path("target") / "verification-timings.tsv"


def _capture(root: Path, binary: str, info: dict, env: dict[str, str], run,
             tools: dict[str, str]) -> dict[str, set[int]] | None:
    import time

    from verification_records import capture_one
    begin = time.monotonic()
    if run is subprocess.run:
        result = capture_one(root, binary, info, env, llvm_tools=tools)
        # Wall times order later runs longest first (`evidence_capture.longest_first`).
        evidence_capture.record_duration(root / VERIFICATION_TIMINGS, info["selector"], time.monotonic() - begin)
        return result
    return capture_one(root, binary, info, env, run, llvm_tools=tools)


# Held while the checkout is checked, and by a caller while it writes and allows run
# outputs: a check never sees a written output not yet allowed. Test execution never
# takes it: a test runs a store executable, not the checkout.
CHECKOUT_LOCK = threading.RLock()

# The verified committed snapshot of each commit, materialized and imported once per
# process: every target of one run is checked against the same commit.
_SNAPSHOTS: dict[tuple[str, str], tuple[tempfile.TemporaryDirectory, Path, str]] = {}


# Full checks of a materialized snapshot made here: the snapshot is this process's own
# temporary copy of one commit, checked in full when it is made (materializing and importing
# it check it too) and once more by `verify_run_snapshots` when the run ends. Between, a run
# checks only the checkout, before each write (`_checkout_at`).
SNAPSHOT_VERIFICATIONS = [0]


def _verify_snapshot(root: Path, snapshot: Path, commit: str, allowed_outputs: dict[str, str] | None) -> None:
    SNAPSHOT_VERIFICATIONS[0] += 1
    verify_committed_snapshot(root, snapshot, commit, allowed_outputs=allowed_outputs)


def _checkout_at(root: Path, commit: str, allowed_outputs: dict[str, str] | None) -> None:
    """The checkout is clean but for this run's verified outputs, at the snapshot's commit:
    one `git status`, not a walk of the snapshot. Called under `CHECKOUT_LOCK`, right
    before a write."""
    if _clean_head(root, allowed_outputs)[0] != commit:
        raise ValueError("checkout HEAD changed since source snapshot")


def verify_run_snapshots(root: Path, allowed_outputs: dict[str, str] | None = None) -> int:
    """Check every snapshot this process made for `root` in full against the checkout; the
    number checked. A run calls it once, after its last target."""
    key_root = str(root.resolve())
    with CHECKOUT_LOCK:
        held = [(snapshot, commit) for (owner, _), (_, snapshot, commit) in _SNAPSHOTS.items()
                if owner == key_root]
        for snapshot, commit in held:
            _verify_snapshot(root.resolve(), snapshot, commit, allowed_outputs)
    return len(held)


def _verified_snapshot(root: Path, source: dict, allowed_outputs: dict[str, str] | None) -> tuple[Path, str]:
    key = (str(root), source["commit"])
    with CHECKOUT_LOCK:
        return _snapshot_locked(root, source, allowed_outputs, key)


def _snapshot_locked(root: Path, source: dict, allowed_outputs: dict[str, str] | None,
                     key: tuple[str, str]) -> tuple[Path, str]:
    if key not in _SNAPSHOTS:
        directory = tempfile.TemporaryDirectory(prefix="antecedent-nix-capture-")
        snapshot = Path(directory.name) / "snapshot"
        commit = materialize_committed_source(root, snapshot, allowed_outputs=allowed_outputs)["commit"]
        if commit != source["commit"]:
            directory.cleanup()
            raise ValueError("checkout changed after the Nix build")
        imported = import_committed_snapshot(root, snapshot, commit, allowed_outputs=allowed_outputs)
        if imported != source:
            directory.cleanup()
            raise ValueError("verified source import differs from the Nix build")
        _SNAPSHOTS[key] = (directory, snapshot, commit)
    _, snapshot, commit = _SNAPSHOTS[key]
    return snapshot, commit


def prepare_built_target(root: Path, rows: list[dict], built: dict, *,
                         allowed_outputs: dict[str, str] | None = None) -> dict:
    """Check a previously built target and resolve its rows, before any of them runs.

    A test runs the store executable, not the checkout: nothing here, nor in its
    execution, takes `CHECKOUT_LOCK`. The checkout is checked against the run's verified
    snapshot when the snapshot is made, before every write of results, and in full when
    the run ends (`verify_run_snapshots`)."""
    from verification_records import exact_test_name, locate

    if not rows:
        raise ValueError("at least one Rust assertion is required")
    root = root.resolve()
    infos = [{**locate(root, row)} for row in rows]
    for row, info in zip(rows, infos, strict=True):
        if info["lang"] == "rust":
            info["libtest"] = exact_test_name(root, row, info)
    if any(info["lang"] != "rust" for info in infos):
        raise ValueError("Nix Rust capture does not accept Python assertions")
    crate, target = infos[0]["crate"], tuple(infos[0]["target"])
    if any(info["crate"] != crate or tuple(info["target"]) != target for info in infos):
        raise ValueError("Nix Rust capture requires one Cargo target")
    artifact = built["artifact"]
    expected = ("lib", "") if target == ("--lib",) else (
        ("test", target[1]) if len(target) == 2 and target[0] == "--test" else None
    )
    if expected is None or (artifact.get("crate"), artifact.get("target_kind"), artifact.get("target_name")) != (crate, *expected):
        raise ValueError("Nix build target differs from the requested assertions")
    if built.get("sandbox_verified") is not False or built.get("evidence_authorized") is not False:
        raise ValueError("unpublished Nix capture cannot attest or authorize evidence")
    source, artifact = built["source"], built["artifact"]
    if artifact["source"] != source["store_path"] or artifact["source_nar_hash"] != source["nar_hash"]:
        raise ValueError("Nix build source and artifact identity disagree")
    _verified_snapshot(root, source, allowed_outputs)
    recheck_artifact(root, artifact)
    output = Path(artifact["output"])
    return {"root": root, "built": built, "infos": infos, "binary": str(target_binary(artifact)),
            "tools": {name: str(output / "bin" / name) for name in ("llvm-profdata", "llvm-cov")}}


def submit_rows(prepared: dict, infos: list[dict], run=subprocess.run) -> list:
    """Queue `infos` (rows of the prepared target) on the shared capture slots."""
    from verification_records import capture_one
    local = run is not subprocess.run or not isinstance(capture_one, types.FunctionType)
    env = os.environ.copy()
    return [evidence_capture.submit(_capture, prepared["root"], prepared["binary"], info, env, run,
                                    prepared["tools"], local=local)
            for info in infos]


def finish_built_target(prepared: dict, captured: list, *, continue_on_failure: bool = False) -> dict:
    """The coverage of a target whose rows have all run, `captured` in its rows' order.
    The store artifact is checked again even after a failure: no result is returned if it
    changed while its rows ran."""
    built = prepared["built"]
    recheck_artifact(prepared["root"], built["artifact"])
    results: dict[str, dict[str, set[int]]] = {}
    failures: list[str] = []
    for info, coverage in zip(prepared["infos"], captured, strict=True):
        if coverage is None:
            if continue_on_failure:
                failures.append(info["selector"])
                continue
            raise RuntimeError(f"diagnostic assertion did not pass: {info['selector']}")
        results[info["selector"]] = map_coverage_sources(coverage, Path(built["source"]["store_path"]),
                                                        prepared["root"])
    return {"coverage": results, "failures": failures, "build": built, "sandbox_verified": False,
            "evidence_authorized": False}


def capture_built_target(root: Path, rows: list[dict], built: dict, run=subprocess.run,
                         *, continue_on_failure: bool = False,
                         allowed_outputs: dict[str, str] | None = None) -> dict:
    """Capture a previously built target, rechecking its executable before and after.

    The caller is responsible for creating snapshots before execution and for
    validating the build's audited policy before publishing any records.
    """
    prepared = prepare_built_target(root, rows, built, allowed_outputs=allowed_outputs)
    futures = submit_rows(prepared, prepared["infos"], run)
    try:
        captured = [future.result() for future in futures]
    except BaseException:
        recheck_artifact(prepared["root"], built["artifact"])
        raise
    return finish_built_target(prepared, captured, continue_on_failure=continue_on_failure)
