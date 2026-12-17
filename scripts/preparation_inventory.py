"""Cross-check prepared operations against the scientific unit index and binding sources.

This is a source inventory. A binding calling a compiler may execute its product
immediately. A missing direct call may be hidden behind another Rust function.
Neither counts as proof of a reusable Python handle.
"""

from __future__ import annotations

import ast
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FACADE = ROOT / "crates/antecedent/src"
ANALYSIS = FACADE / "analysis"
PYTHON = ROOT / "python/antecedent"


def public_plans():
    """Include expanded macros, generic specializations and hand-written plans.

    The checked-in facade snapshot is produced by gate_public_api.py. Include
    evaluation verbs even on receivers without a lowered() accessor. They are
    candidates for review, including some consumers of already fitted results.
    """
    snapshot = ROOT / "release/public_api/antecedent.txt"
    receivers = {}
    for line in snapshot.read_text(encoding="utf-8").splitlines():
        if not line.startswith("pub fn <"):
            continue
        receiver, sep, signature = line[len("pub fn <") :].partition(">::fn ")
        if not sep:
            continue
        method = re.match(r"\w+", signature)
        if method:
            receivers.setdefault(receiver, set()).add(method.group())
    return {
        receiver: sorted(methods)
        for receiver, methods in sorted(receivers.items())
        if "lowered" in methods
        or any(
            method.partition("_")[0]
            in {"execute", "run", "fit", "estimate", "search", "evaluate"}
            for method in methods
        )
    }


def inventory():
    units = json.loads((ROOT / "assurance/unit_index.json").read_text(encoding="utf-8"))["units"]
    separators = {
        "matrix": "/",
        "construction": "/",
        "graphless": ":",
        "capability": ".",
    }
    families = Counter(
        (u["kind"], u["id"].partition(separators[u["kind"]])[0]) for u in units
    )
    registry = (
        (ANALYSIS / "prepared/execution.rs")
        .read_text(encoding="utf-8")
        .split("sealed_executions! {", 1)[1]
        .split("\n}", 1)[0]
    )
    routes = sorted(re.findall(r"^    (\w+)\(", registry, re.MULTILINE))
    bindings = {}
    for p in (ROOT / "python/src").rglob("*.rs"):
        for symbol in set(
            re.findall(r"\b((?:compile|prepare)_\w+)\s*\(", p.read_text(encoding="utf-8"))
        ):
            bindings.setdefault(symbol, []).append(str(p.relative_to(ROOT)))
    compilers = []
    generic = []
    terminals = []
    for p in sorted(FACADE.rglob("*.rs")):
        source = p.read_text(encoding="utf-8")
        path = str(p.relative_to(ROOT))
        for block in re.findall(r"compiled_terminal!\s*\{(.*?)\n\}", source, re.DOTALL):
            terminals.extend(
                (path, n) for n in re.findall(r"^\s*(\w+)\s*\{", block, re.MULTILINE)
            )
        for symbol in re.findall(
            r"\bpub fn ((?:compile|prepare)(?:_\w+)?)\s*(?:<|\()", source
        ):
            if symbol in {"compile", "prepare"}:
                generic.append((path, symbol))
                continue
            compilers.append((path, symbol, sorted(bindings.get(symbol, []))))
    python = []
    families_with_compilers = {}
    for p in sorted(PYTHON.rglob("*.py")):
        for node in ast.parse(p.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.ClassDef):
                methods = [
                    m.name
                    for m in node.body
                    if isinstance(m, ast.FunctionDef) and not m.name.startswith("_")
                ]
                for member in node.body:
                    if (
                        isinstance(member, ast.Assign)
                        and isinstance(member.value, ast.Name)
                        and member.value.id == "execute"
                    ):
                        methods.extend(
                            target.id
                            for target in member.targets
                            if isinstance(target, ast.Name) and target.id == "run"
                        )
                if (
                    node.name.startswith(("Prepared", "Compiled"))
                    or "prepare" in methods
                    or "compile" in methods
                ):
                    python.append((str(p.relative_to(ROOT)), node.name, methods))
            elif (
                isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "prepare"
                    for target in node.targets
                )
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "_FamilyPreparation"
            ):
                path = str(p.relative_to(ROOT))
                families_with_compilers[path] = [
                    ast.unparse(arg) for arg in node.value.args
                ]
                python.append((path, "prepare", []))
            elif isinstance(node, ast.FunctionDef) and node.name.startswith(
                ("prepare", "compile")
            ):
                python.append((str(p.relative_to(ROOT)), node.name, []))
    return {
        "scientific_families": [(k, f, n) for (k, f), n in sorted(families.items())],
        "sealed_operations": routes,
        "compiled_terminals": terminals,
        "public_plan_and_execution_candidates": public_plans(),
        "rust_compile_or_prepare_methods": generic,
        "named_rust_compilers_and_possible_bindings": compilers,
        "python_preparation_entries": python,
        "python_family_compilers": families_with_compilers,
    }


if __name__ == "__main__":
    print(json.dumps(inventory(), indent=2))
