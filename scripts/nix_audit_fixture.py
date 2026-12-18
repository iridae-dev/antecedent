"""Synthetic Cargo.lock and Nix compile-time audit registries for the policy tests.

The tests of the audit logic build their own lock and registries in a temporary
root, so they never depend on the state of the repository's reviewed registries.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import evidence_platforms as platforms
import nix_evidence_policy as policy

REGISTRY_PACKAGES = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta")
WORKSPACE_PACKAGE = ("workspace-helper", "0.1.0")


def checksum(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def lock_text() -> str:
    lines = ["version = 4", ""]
    for name in REGISTRY_PACKAGES:
        lines += ["[[package]]", f'name = "{name}"', 'version = "1.0.0"',
                  'source = "registry+https://github.com/rust-lang/crates.io-index"',
                  f'checksum = "{checksum(name)}"', ""]
    name, version = WORKSPACE_PACKAGE
    lines += ["[[package]]", f'name = "{name}"', f'version = "{version}"', ""]
    return "\n".join(lines)


def _row(name: str, version: str, mode: str, kinds: list[str], path: str, features: list[str],
         state: str, checksum_value: str | None) -> dict:
    return {
        "name": name, "version": version, "mode": mode, "target_kind": kinds, "target_path": path,
        "features": features, "platform": None, "checksum": checksum_value,
        "source_projection": state,
        "repo_source_review": {"categories": ["package-files-or-tool-process"], "projection": state,
                               "reason": "Synthetic review of the package's helper role.",
                               "observed_package_source_inputs": []},
    }


def rows() -> list[dict]:
    """A build script (its compile and its run), a proc macro and a workspace helper per package."""
    out = []
    for index, name in enumerate(REGISTRY_PACKAGES):
        state = "complete-source" if index % 3 == 2 else "reviewed-safe"
        value = checksum(name)
        out.append(_row(name, "1.0.0", "build", ["custom-build"], "build.rs", ["std"], state, value))
        out.append(_row(name, "1.0.0", "run-custom-build", ["custom-build"], "build.rs", ["std"], state, value))
        if index % 2 == 0:
            out.append(_row(name, "1.0.0", "build", ["proc-macro"], "src/lib.rs", [], state, value))
    helper, version = WORKSPACE_PACKAGE
    out.append(_row(helper, version, "build", ["custom-build"], "build.rs", ["default"], "complete-source", None))
    out.append(_row(helper, version, "run-custom-build", ["custom-build"], "build.rs", ["default"],
                    "complete-source", None))
    return sorted(out, key=lambda row: json.dumps(policy._signature(row)))


def registry(platform: platforms.Platform, lock: bytes, *, with_rows: list[dict] | None = None) -> dict:
    return {"schema": 1, "policy": platform.policy, "target": platform.target,
            "cargo_lock_sha256": hashlib.sha256(lock).hexdigest(),
            "scope": platform.scope or "Synthetic scoped source audit for the tests.",
            "units": json.loads(json.dumps(rows() if with_rows is None else with_rows))}


def write(root: Path, targets=None) -> dict[str, dict]:
    """Write the lock and the registry of each platform in `targets` (all by default) under `root`."""
    lock = lock_text()
    (root / "Cargo.lock").write_text(lock, encoding="utf-8")
    written = {}
    for target in targets or platforms.PLATFORMS:
        platform = platforms.PLATFORMS[target]
        written[target] = registry(platform, lock.encode())
        path = root / platform.registry
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(written[target]), encoding="utf-8")
    return written
