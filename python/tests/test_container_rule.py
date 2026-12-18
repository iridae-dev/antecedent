"""Rust writes and opens every study container; Python passes containers through.

The binding opens the container under the family's kind before any family reader sees it
(``bridge::family_input``). Python never unwraps a container to call native code: an unwrap in
Python splits one rule into a per-family guess about what each native reader takes.
"""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "antecedent"
# The protocol module owns the container format itself: wrapping at export and reading a
# container's declared family for inspection.
OWNER = PACKAGE / "_artifact_protocol.py"


def _modules():
    for path in sorted(PACKAGE.rglob("*.py")):
        if path != OWNER:
            yield path, ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _native_names(tree: ast.Module) -> tuple[set[str], set[str]]:
    """Names bound to the extension module, and names bound to its functions."""
    modules, functions = {"_native"}, set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[-1] == "_native":
                functions.update(alias.asname or alias.name for alias in node.names)
            else:
                modules.update(
                    alias.asname or alias.name for alias in node.names if alias.name == "_native"
                )
        elif isinstance(node, ast.Import):
            modules.update(
                alias.asname
                for alias in node.names
                if alias.name.endswith("_native") and alias.asname
            )
    return modules, functions


def _is_native_call(node: ast.Call, names: tuple[set[str], set[str]]) -> bool:
    modules, functions = names
    func = node.func
    if isinstance(func, ast.Name):
        return func.id in functions
    while isinstance(func, ast.Attribute):
        if isinstance(func.value, ast.Name) and func.value.id in modules:
            return True
        func = func.value
    return False


def test_no_module_unwraps_a_container_before_native_code():
    found = []
    for path, tree in _modules():
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, (ast.Name, ast.Attribute))
                and (getattr(node.func, "id", None) or getattr(node.func, "attr", None))
                in {"family_bytes", "_family_payload_bytes"}
            ):
                found.append(f"{path.relative_to(PACKAGE.parent)}:{node.lineno}")
    assert not found, "pass the container to native code, never its family bytes:\n" + "\n".join(
        found
    )


def test_no_native_call_takes_family_data():
    found = []
    for path, tree in _modules():
        names = _native_names(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _is_native_call(node, names):
                for arg in [*node.args, *(k.value for k in node.keywords)]:
                    for inner in ast.walk(arg):
                        if isinstance(inner, ast.Attribute) and inner.attr == "family_data":
                            found.append(f"{path.relative_to(PACKAGE.parent)}:{inner.lineno}")
    assert not found, "pass the container (`.data`) to native code:\n" + "\n".join(found)


def test_no_module_wraps_a_container():
    # Rust writes every container at the native producer; Python passes it through.
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and (getattr(node.func, "id", None) or getattr(node.func, "attr", None))
                == "wrap_family_artifact"
            ):
                found.append(f"{path.relative_to(PACKAGE.parent)}:{node.lineno}")
    assert not found, "a native producer writes the container, never Python:\n" + "\n".join(found)
