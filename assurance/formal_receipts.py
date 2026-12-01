"""Earn and verify formal passes in the shared evidence store."""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import io
import os
import subprocess
import tarfile
import tempfile
from contextlib import contextmanager
from pathlib import Path

import claim_passes
import evidence_manifests as evidence

POLICY = "formal-source-trees-v1"
TOOLS = {"machine_checked_proof": "lean", "verified_implementation": "lean+aeneas",
         "bounded_model_check": "kani", "campaign": "campaign"}
# Capture whole source trees until both compiler frontends report a complete closure.
RUST_INPUTS = (".cargo", "crates", "python")
RUST_FILES = ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml")
RECIPE_FILES = ("assurance/proofs.py", "assurance/formal_receipts.py")


def git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=root)


@contextmanager
def committed_source(root: Path):
    """Run in a fresh archive so local configuration and ignored build products cannot enter."""
    head = git(root, "rev-parse", "HEAD").decode().strip()
    if git(root, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("earning formal evidence requires a clean checkout")
    if git(root, "rev-parse", "HEAD").decode().strip() != head:
        raise ValueError("HEAD changed while selecting the source commit")
    with tempfile.TemporaryDirectory(prefix="antecedent-formal-") as directory:
        snapshot = Path(directory)
        with tarfile.open(fileobj=io.BytesIO(git(root, "archive", head))) as archive:
            archive.extractall(snapshot, filter="data")
        yield snapshot, head
        if git(root, "rev-parse", "HEAD").decode().strip() != head or git(
            root, "status", "--porcelain", "--untracked-files=all"
        ):
            raise ValueError("checkout changed while earning formal evidence")


def binding(record: dict) -> dict:
    definition = {key: value for key, value in record.items() if key != "result"}
    return {"kind": "formal", "key": record["id"],
            "fingerprint": evidence.digest(evidence.canonical(definition))}


def campaign_record() -> dict:
    return {"id": "adversarial_campaign", "checks": [{"kind": "campaign"}]}


def inputs(checker: evidence.Checker, record: dict) -> list[dict]:
    paths = {"assurance/proofs/toolchain.toml", *RECIPE_FILES}
    trees = {"assurance/proofs/Antecedent"}
    paths.update(("assurance/proofs/Antecedent.lean", "assurance/proofs/lean-toolchain", "assurance/proofs/lakefile.toml",
                  "assurance/proofs/lake-manifest.json"))
    kinds = {check["kind"] for check in record["checks"]}
    paths.update(model["file"] for check in record["checks"]
                 for model in check.get("model_items", []))
    if kinds - {"machine_checked_proof"}:
        trees.update(RUST_INPUTS)
        paths.update(RUST_FILES)
    if "verified_implementation" in kinds:
        trees.add("assurance/proofs/rust")
    if "bounded_model_check" in kinds:
        trees.add("assurance/proofs/kani")
    if "campaign" in kinds:
        paths.update(("assurance/adversarial/adversarial_campaign.toml", "scripts/adversarial.py", "assurance/proofs/python-version"))
        trees.update(("assurance/proofs/rust", "assurance/proofs/kani", "assurance/adversarial", "assurance/verification/conformance", "spec"))
    entries = [*(("file", path) for path in sorted(paths)),
               *(("tree", path) for path in sorted(trees))]
    return [{"kind": kind, "path": path, "role": "execution",
             "digest": checker.input_digest(kind, path)} for kind, path in entries]


def manifest(record: dict, head: str, execution: dict, checker: evidence.Checker) -> dict:
    return {
        "schema": evidence.SCHEMA,
        "normalization": evidence.NORMALIZATION,
        "record": binding(record),
        "commit": head,
        "compiler": {key: checker.pin[key] for key in ("release", "commit")},
        "analyzer": POLICY,
        "inputs": inputs(checker, record),
        "fallbacks": [],
        "formal_execution": execution,
    }


def publish(root: Path, manifests: list[dict]) -> None:
    updates = {}
    for receipt in manifests:
        address, _, _ = evidence.store_manifest(root, receipt)
        updates[claim_passes.pass_ref("formal", receipt["record"]["key"])] = address
    claim_passes.write_index(root, lambda index: index.update(updates))


def owed(root: Path, records: list[dict]) -> dict[str, list[str]]:
    """Each record without a current, complete receipt, with the reasons it owes one."""
    checker = evidence.Checker(root)
    owing: dict[str, list[str]] = {}
    for record in records:
        ref = claim_passes.pass_ref("formal", record["id"])
        verdict = checker.check(binding(record), ref)
        if not verdict["current"]:
            owing[record["id"]] = list(verdict["reasons"])
            continue
        receipt = checker.load(ref)
        # Check completeness as well as freshness. A pass cannot omit a required input or tool.
        reasons = []
        if sorted(receipt["inputs"], key=lambda input: input["path"]) != sorted(
            inputs(checker, record), key=lambda input: input["path"]
        ):
            reasons.append("incomplete formal input coverage")
        expected = {TOOLS[entry["kind"]] for entry in record["checks"]}
        if set(receipt["formal_execution"]) != expected:
            reasons.append("incomplete formal execution")
        if reasons:
            owing[record["id"]] = reasons
    return owing


def check(root: Path, records: list[dict]) -> list[str]:
    return [f"{rid}: {reason}" for rid, reasons in owed(root, records).items() for reason in reasons]


def clean_environment() -> dict[str, str]:
    """Keep compiler and package resolution on the repository's recipes."""
    excluded = ("CARGO_", "RUST", "CHARON_", "EXTRACT_", "LEAN_", "LAKE_",
                "PYTHONPATH", "PYTHONHOME", "PYO3_", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")
    return {key: value for key, value in os.environ.items()
            if not key.startswith(excluded) or key in {"CARGO_HOME", "RUSTUP_HOME"}}
