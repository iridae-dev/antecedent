"""Earn an exact direct-producer assertion on the source-bound Nix Python runtime."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

from evidence_manifests import (
    ANALYZER,
    NORMALIZATION,
    SCHEMA,
    Checker,
    canonical,
    digest,
)
from evidence_platforms import (
    DARWIN,
    UnreviewedPlatform,
    earning_platform,
    require_sandbox,
)
from nix_evidence_policy import validate_units
from nix_evidence_source import _clean_head
from nix_python_evidence_identity import inspect_python_wheel
from nix_python_runtime_build import build_committed_python_runtime
from nix_python_runtime_identity import inspect_python_runtime

LOAD_EXACT_TARGET = """
import importlib.util
import inspect
import os
from pathlib import Path
import sys

site, expected_extension, path, name = sys.argv[1:5]
site, path = Path(site).resolve(), Path(path).resolve(strict=True)
sys.path.insert(0, str(site))
import antecedent
from antecedent import _native
assert Path(antecedent.__file__).resolve() == site / 'antecedent' / '__init__.py'
assert Path(_native.__file__).resolve() == site / expected_extension
sys.path.append(str(path.parent))
spec = importlib.util.spec_from_file_location('_antecedent_direct_assertion', path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
target = getattr(module, name)
assert inspect.isfunction(target) and target.__name__ == name
assert Path(target.__code__.co_filename).resolve() == path
assert not inspect.signature(target).parameters
"""

RUNNER = (
    LOAD_EXACT_TARGET
    + """
Path(os.environ['ANTECEDENT_DIRECT_EVIDENCE_TRACE']).unlink(missing_ok=True)
assert target() is None
"""
)


def selected_units(text: str, expected: dict[str, list[str]]) -> bool:
    observed = set()
    for line in text.splitlines():
        event = json.loads(line)
        if not isinstance(event, dict) or not isinstance(event.get("unit"), str):
            return False
        unit = event["unit"]
        if unit in expected and event.get("native") == expected[unit]:
            observed.add(unit)
    return observed == set(expected)


def capture(
    build: dict, row: dict, expected: dict[str, list[str]], *, run=subprocess.run
) -> None:
    """Run one exact no-argument assertion; a success must publish each producer it claims."""
    with tempfile.TemporaryDirectory(prefix="antecedent-direct-test-") as tmp:
        trace = Path(tmp) / "trace.jsonl"
        done = run(
            exact_command(build, row, RUNNER),
            cwd=tmp,
            env={"ANTECEDENT_DIRECT_EVIDENCE_TRACE": str(trace)},
            text=True,
            capture_output=True,
            timeout=300,
            check=False,
        )
        if done.returncode:
            raise RuntimeError(
                f"exact Python assertion failed\n{done.stdout[-1000:]}\n{done.stderr[-2000:]}"
            )
        if not trace.is_file() or not selected_units(
            trace.read_text(encoding="utf-8"), expected
        ):
            raise RuntimeError(
                "exact Python assertion did not publish each cited direct producer"
            )


def exact_command(build: dict, row: dict, script: str) -> list[str]:
    runtime, wheel, source = build["runtime"], build["wheel"], build["source"]
    path = Path(source["store_path"]) / row["evidence_test"]
    site = Path(runtime["output"]) / "site"
    return [
        runtime["interpreter"],
        "-I",
        "-B",
        "-c",
        script,
        str(site),
        wheel["extension_filename"],
        str(path),
        row["evidence_assertion"],
    ]


def verify_runtime(root: Path, build: dict, allowed: dict[str, str]) -> dict:
    """Revalidate locally reviewed daemon policy, committed source and both Nix artifacts."""
    require_sandbox(DARWIN)
    source, wheel, runtime = (build[key] for key in ("source", "wheel", "runtime"))
    if _clean_head(root, allowed)[0] != source["commit"]:
        raise ValueError("checkout differs from committed Python build")
    if inspect_python_wheel(root, wheel["output"], source["store_path"]) != wheel:
        raise ValueError("Python wheel changed")
    if (
        inspect_python_runtime(
            root, runtime["output"], source["store_path"], wheel["output"]
        )
        != runtime
    ):
        raise ValueError("Python runtime changed")
    if (
        wheel["source_nar_hash"] != source["nar_hash"]
        or runtime["source_nar_hash"] != source["nar_hash"]
    ):
        raise ValueError("Python artifacts differ from committed source")
    policy = validate_units(root, wheel["compiler_graph"])
    if policy["source_projection"] == "unresolved":
        raise ValueError("Python build has unresolved compiler-unit reviews")
    return policy


def manifest_inputs(checker: Checker, row: dict, build: dict) -> list[dict]:
    """Bind the exact fixture, producer and bridge plus their Python/Rust build closure."""
    directories = {"crates", "python/antecedent", "python/src", "python/tests", "nix"}
    files = {
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        ".cargo/config.toml",
        ".cargo/config",
        "python/Cargo.toml",
        "python/build.rs",
        "python/pyproject.toml",
        "python/uv.lock",
        "tools/evidence-analyzer/pin.toml",
        "scripts/direct_producers.py",
        "scripts/nix_python_scientific.py",
        "scripts/evidence_platforms.py",
        "scripts/nix_compile_time_inventory.py",
        "scripts/nix_evidence_source.py",
        "scripts/nix_python_engineering_fixture.py",
        "scripts/nix_python_runtime_build.py",
        "scripts/nix_python_evidence_build.py",
        "scripts/nix_python_runtime_identity.py",
        "scripts/nix_python_evidence_identity.py",
        *DARWIN.policy_sources,
        *build["wheel"]["recipe_sha256"],
        row["evidence_test"],
    }
    for fixture in row.get("fixtures", []):
        if checker.path(fixture).is_dir():
            directories.add(fixture)
        else:
            files.add(fixture)
    inputs = []
    for directory in sorted(directories):
        files.update(checker.members(directory))
        inputs.append(
            {
                "kind": "membership",
                "path": directory,
                "role": "compile",
                "digest": checker.input_digest("membership", directory),
            }
        )
    inputs.extend(
        {
            "kind": "evidence_file",
            "path": path,
            "role": "compile",
            "digest": checker.input_digest("evidence_file", path),
        }
        for path in sorted(files)
    )
    return inputs


def runtime_receipt(row: dict, build: dict, policy: dict, execution: str) -> dict:
    wheel, runtime = build["wheel"], build["runtime"]
    source = build["source"]
    return {
        "schema": "python-direct-v1",
        "execution": execution,
        "selector": row["selector"],
        "units": row["direct_units"],
        "source": source,
        "wheel": {
            key: wheel[key]
            for key in (
                "output",
                "derivation",
                "output_nar_hash",
                "wheel_sha256",
                "extension_sha256",
                "recipe_sha256",
            )
        },
        "runtime": {
            key: runtime[key]
            for key in (
                "output",
                "derivation",
                "output_nar_hash",
                "interpreter",
                "runtime_recipe_sha256",
            )
        },
        "compiler_graph_sha256": digest(canonical(wheel["compiler_graph"])),
        "policy": policy,
    }


def earned_manifest(root: Path, row: dict, build: dict, policy: dict) -> dict:
    from evidence_earning import binding, declarations

    inputs = manifest_inputs(Checker(root), row, build)
    receipt = runtime_receipt(row, build, policy, "exact-assertion")
    fingerprint = digest(
        canonical([inputs, declarations(row), row["direct_units"], receipt])
    )
    return {
        "schema": SCHEMA,
        "normalization": NORMALIZATION,
        "analyzer": ANALYZER,
        "compiler": {
            "release": build["wheel"]["rustc"],
            "commit": build["wheel"]["rustc_commit"],
        },
        "record": binding("scientific", row["selector"], fingerprint),
        "inputs": inputs,
        "fallbacks": [],
        "declarations": declarations(row),
        "direct_python": receipt,
    }


def prepare_runtime(root: Path) -> tuple[dict, dict]:
    from evidence_earning import require_compile_environment
    from nix_python_engineering_fixture import run_fixture

    root = root.resolve()
    if earning_platform(root) is not DARWIN:
        raise UnreviewedPlatform(
            "exact Python evidence requires the reviewed aarch64-darwin runtime"
        )
    require_sandbox(DARWIN)
    require_compile_environment(root)
    commit, _ = _clean_head(root)
    run_fixture()
    build = build_committed_python_runtime(root)
    if build["source"]["commit"] != commit:
        raise ValueError("Python runtime build used a different source commit")
    return build, verify_runtime(root, build, {})


def earn(root: Path, rows: list[dict], *, allowed_outputs: dict[str, str] | None = None) -> int:
    from claim_passes import pass_ref, write_pass
    from direct_producers import claims
    from scientific_records import (
        RECORDS,
        _remember_nix_output,
        record_passes,
        withdraw_records,
    )

    root = root.resolve()
    build, policy = prepare_runtime(root)
    commit = build["source"]["commit"]
    allowed = {} if allowed_outputs is None else allowed_outputs
    prepared = [(row, earned_manifest(root, row, build, policy)) for row in rows]
    units = claims(root)
    withdraw_records(root, rows)
    if (root / RECORDS).is_file():
        _remember_nix_output(root, allowed, RECORDS)
    passed = []
    for row, manifest in prepared:
        expected = {
            unit: [path.rsplit("::", 1)[1] for path in units["direct", unit]["native"]]
            for unit in row["direct_units"]
        }
        try:
            capture(build, row, expected)
        except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as error:
            print(f"FAIL: {row['selector']}: {error}")
            continue
        passed.append((row, manifest))
    if verify_runtime(root, build, allowed) != policy:
        raise ValueError("Python runtime policy changed during execution")
    earned = []
    for row, manifest in passed:
        if manifest_inputs(Checker(root), row, build) != manifest["inputs"]:
            raise ValueError("Python evidence inputs changed during execution")
        ref = pass_ref("scientific", row["selector"])
        write_pass(root, ref, manifest)
        earned.append(
            {
                **row,
                "fingerprint": manifest["record"]["fingerprint"],
                "dependency_manifest": ref,
            }
        )
    record_passes(root, earned, source_state=(commit, False))
    if (root / RECORDS).is_file():
        _remember_nix_output(root, allowed, RECORDS)
    _clean_head(root, allowed)
    return len(rows) - len(earned)
