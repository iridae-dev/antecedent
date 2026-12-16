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
ANALYSIS = ROOT / "crates/antecedent/src/analysis"
PYTHON = ROOT / "python/antecedent"


def inventory():
    units = json.loads((ROOT / "assurance/unit_index.json").read_text())["units"]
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
        .read_text()
        .split("sealed_executions! {", 1)[1]
        .split("\n}", 1)[0]
    )
    routes = sorted(re.findall(r"^    (\w+)\(", registry, re.MULTILINE))
    bindings = {}
    for p in (ROOT / "python/src").rglob("*.rs"):
        for symbol in set(
            re.findall(r"\b((?:compile|prepare)_\w+)\s*\(", p.read_text())
        ):
            bindings.setdefault(symbol, []).append(str(p.relative_to(ROOT)))
    compilers = []
    generic = []
    terminals = []
    for p in sorted(ANALYSIS.rglob("*.rs")):
        source = p.read_text()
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
    for p in sorted(PYTHON.rglob("*.py")):
        for node in ast.parse(p.read_text()).body:
            if isinstance(node, ast.ClassDef):
                methods = [
                    m.name
                    for m in node.body
                    if isinstance(m, ast.FunctionDef) and not m.name.startswith("_")
                ]
                if (
                    node.name.startswith(("Prepared", "Compiled"))
                    or "prepare" in methods
                    or "compile" in methods
                ):
                    python.append((str(p.relative_to(ROOT)), node.name, methods))
            elif isinstance(node, ast.FunctionDef) and node.name.startswith(
                ("prepare", "compile")
            ):
                python.append((str(p.relative_to(ROOT)), node.name, []))
    return {
        "scientific_families": [(k, f, n) for (k, f), n in sorted(families.items())],
        "sealed_operations": routes,
        "compiled_terminals": terminals,
        "rust_compile_or_prepare_methods": generic,
        "named_rust_compilers_and_possible_bindings": compilers,
        "python_preparation_entries": python,
    }


if __name__ == "__main__":
    print(json.dumps(inventory(), indent=2))
