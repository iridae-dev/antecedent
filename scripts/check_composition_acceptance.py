#!/usr/bin/env python3
"""Check the generated composition table against production admission and the Lean names.

The table is ``contract/composition_acceptance.json``. The Rust example regenerates
it from ``TableOperation::specification`` and compares every pair and reachable
triple with production admission. This check also requires those operation names
to be the names in ``Antecedent.Composition`` and the standing effect of every group to
be the one the Lean model computes for it.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import lean_packages

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "contract" / "composition_acceptance.json"
LEAN = ROOT / "assurance" / "proofs" / "Antecedent" / "Composition.lean"
NAME = re.compile(r"\| \.(\w+) => \"([a-z_]+)\"")


def lean_names() -> list[str]:
    text = LEAN.read_text(encoding="utf-8")
    body = text.split("def Operation.name", 1)[1].split("theorem names_match", 1)[0]
    return [spelling for _, spelling in NAME.findall(body)]


def lean_standings() -> dict[str, str]:
    """Group id to standing effect, as the Lean model's trace program states it."""
    proofs = ROOT / "assurance" / "proofs"
    lean_packages.require(["assurance/proofs"])
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch) / "composition_traces.json"
        subprocess.run(
            ["lake", "env", "lean", "--run", "CompositionTraces.lean", str(out)],
            cwd=proofs,
            check=True,
        )
        groups = json.loads(out.read_text(encoding="utf-8"))["groups"]
    return {group["id"]: group["standing"] for group in groups}


def main() -> int:
    env = os.environ.copy()
    command = [
        "cargo",
        "run",
        "--offline",
        "--locked",
        "-p",
        "antecedent-stats",
        "--example",
        "composition_acceptance",
        "--",
        "--check",
        str(TABLE.relative_to(ROOT)),
    ]
    result = subprocess.run(command, cwd=ROOT, env=env, check=False)
    if result.returncode != 0:
        return result.returncode
    table = json.loads(TABLE.read_text(encoding="utf-8"))
    operations = []
    for spec in table["specifications"]:
        if spec["operation"] not in operations:
            operations.append(spec["operation"])
    expected = lean_names()
    if operations != expected:
        print(
            f"composition table operations {operations} are not the Lean names {expected}",
            file=sys.stderr,
        )
        return 1
    declared = {spec["id"]: spec["effect"]["standing"] for spec in table["specifications"]}
    modelled = lean_standings()
    if declared != modelled:
        differing = sorted(k for k in declared.keys() | modelled.keys() if declared.get(k) != modelled.get(k))
        print(f"standing effect differs between production and Lean for {differing}", file=sys.stderr)
        return 1
    for spec in table["specifications"]:
        effect = spec.get("effect")
        fields = {
            "reading", "alignment", "standing", "output", "law_outputs",
            "coordinates", "obligations", "meaning",
        }
        if not effect or not fields <= set(effect):
            print(f"{spec['id']} has an incomplete output effect", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
