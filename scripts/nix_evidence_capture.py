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


# Held while the checkout is read against its committed snapshot, and by a caller while
# it writes and allows run outputs: a check never sees a written output not yet allowed.
CHECKOUT_LOCK = threading.RLock()

# The verified committed snapshot of each commit, materialized and imported once per
# process: every target of one run is checked against the same commit.
_SNAPSHOTS: dict[tuple[str, str], tuple[tempfile.TemporaryDirectory, Path, str]] = {}


# Full checks of a materialized snapshot made here: the snapshot is this process's own
# temporary copy of one commit, checked in full when it is made (materializing and importing
# it check it too) and once more by `verify_run_snapshots` when the run ends. Each target
# checks only the checkout (`_checkout_at`).
SNAPSHOT_VERIFICATIONS = [0]


def _verify_snapshot(root: Path, snapshot: Path, commit: str, allowed_outputs: dict[str, str] | None) -> None:
    SNAPSHOT_VERIFICATIONS[0] += 1
    verify_committed_snapshot(root, snapshot, commit, allowed_outputs=allowed_outputs)


def _checkout_at(root: Path, commit: str, allowed_outputs: dict[str, str] | None) -> None:
    """The checkout is clean but for this run's verified outputs, at the snapshot's commit:
    one `git status`, not a walk of the snapshot. Called under `CHECKOUT_LOCK`."""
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


def capture_built_target(root: Path, rows: list[dict], built: dict, run=subprocess.run,
                         *, continue_on_failure: bool = False,
                         allowed_outputs: dict[str, str] | None = None) -> dict:
    """Capture a previously built target, rechecking its committed source and executable.

    The caller is responsible for creating snapshots before execution and for
    validating the build's audited policy before publishing any records.
    """
    from verification_records import capture_one, exact_test_name, locate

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
    output = Path(artifact["output"])
    tools = {name: str(output / "bin" / name) for name in ("llvm-profdata", "llvm-cov")}
    results: dict[str, dict[str, set[int]]] = {}
    failures: list[str] = []
    snapshot, commit = _verified_snapshot(root, source, allowed_outputs)
    env = os.environ.copy()
    binary = str(target_binary(artifact))
    with CHECKOUT_LOCK:
        _checkout_at(root, commit, allowed_outputs)
    # The store artifact is not the checkout: its check holds no checkout lock.
    recheck_artifact(root, artifact)
    try:
        # Rows are independent test processes, queued behind every earlier submission
        # (`evidence_capture`). The source and artifact are checked before and after.
        from verification_records import capture_one
        local = run is not subprocess.run or not isinstance(capture_one, types.FunctionType)
        futures = [evidence_capture.submit(_capture, root, binary, info, env, run, tools, local=local)
                   for info in infos]
        captured = [future.result() for future in futures]
    finally:
        # Recheck even on a test or coverage failure; no result is returned if
        # the checkout or artifact changed while the batch ran.
        recheck_artifact(root, artifact)
        with CHECKOUT_LOCK:
            _checkout_at(root, commit, allowed_outputs)
    for info, coverage in zip(infos, captured, strict=True):
        if coverage is None:
            if continue_on_failure:
                failures.append(info["selector"])
                continue
            raise RuntimeError(f"diagnostic assertion did not pass: {info['selector']}")
        results[info["selector"]] = map_coverage_sources(coverage, Path(source["store_path"]), root)
    return {"coverage": results, "failures": failures, "build": built, "sandbox_verified": False,
            "evidence_authorized": False}
