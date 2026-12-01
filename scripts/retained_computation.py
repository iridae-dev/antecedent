"""Retained routes keep their own family computation.

`gate_retained_routes` proves a route has a lowered program and a sealed operation. This module
checks what those do not:

* **Family computation.** A sealed operation that is not the program-only wrapper
  (`CheckedRouteOperation`) must reach a computation crate (`antecedent_estimate`,
  `antecedent_stats`, ...) from its own module, or from the `execute_checked_*` method it
  calls, and must not call the generic dispatcher (`execute_on`, `execute_tabular`).
* **Wrapper executors.** A cell whose only serving operation is the wrapper must name, in
  `WRAPPER_FAMILY_EXECUTORS`, the family executor that computes it, and that executor must
  refuse a plan with no lowered program for its cell itself, not only through the dispatcher.

Each function returns messages; none builds or runs anything.
"""

from __future__ import annotations

import functools
import re
from pathlib import Path

from _rust_source import rust_mask

SRC = "crates/antecedent/src"
ANALYSIS = f"{SRC}/analysis"
EXECUTION = f"{ANALYSIS}/prepared/execution.rs"
WRAPPER_TYPE = "CheckedRouteOperation"

# A computation crate: a path into one of these is the family's statistical or physical work.
FAMILY_COMPUTE = re.compile(
    r"\bantecedent_(?:estimate|stats|prob|kernels|learn|counterfactual|discovery|validate|"
    r"design|dynamics|bayes)\w*::"
)
# The generic dispatcher. A sealed operation that calls it is a wrapper, not the family.
GENERIC_DISPATCH = re.compile(r"\b(?:execute_on|execute_tabular)\s*\(")
_CFG_TEST = re.compile(r"#\s*\[\s*cfg\s*\(\s*(?:test|all\s*\(\s*test\b[^\]]*)\)\s*\]")

# Cells whose only serving operation is the wrapper, and the family executor that computes
# them: (file, function). The executor must require its lowered program for the cell itself.
WRAPPER_FAMILY_EXECUTORS: dict[str, tuple[str, str]] = {}
# What proves an executor refuses a plan with no lowered program for its cell.
LOWERED_GUARD = re.compile(
    r"\b(?:require_lowered|retained_refusal|lowered_analysis|expected_cell)\b"
)

def _read(root: Path, rel: str) -> str:
    path = root / rel
    return path.read_text(encoding="utf-8") if path.is_file() else ""


@functools.cache
def _masked(path: Path) -> str:
    """`rust_mask` of a file, computed once per process and path."""
    return rust_mask(path.read_text(encoding="utf-8"))


@functools.cache
def _live_path(path: Path) -> str:
    return _blank_tests(_masked(path))


def _blank_tests(masked: str) -> str:
    out = list(masked)
    for attribute in _CFG_TEST.finditer(masked):
        brace = masked.find("{", attribute.end())
        semicolon = masked.find(";", attribute.end())
        if semicolon != -1 and (brace == -1 or semicolon < brace):
            end = semicolon + 1
        elif brace == -1:
            continue
        else:
            depth, end = 0, len(masked)
            for index in range(brace, len(masked)):
                depth += (masked[index] == "{") - (masked[index] == "}")
                if depth == 0:
                    end = index + 1
                    break
        for index in range(attribute.start(), end):
            if out[index] != "\n":
                out[index] = " "
    return "".join(out)


def _live(root: Path, rel: str) -> str:
    """The non-test code of `rel` with comments and literal contents blanked."""
    path = root / rel
    return _live_path(path) if path.is_file() else ""


_CALLED = re.compile(
    r"\b((?:execute|run|estimate|compute|fit|evaluate|posterior|sample|draw)_[a-z0-9_]+)\s*[(:]"
)


@functools.cache
def _index(path: Path) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Type names, function names and called execute/run/fit names of one file."""
    text = _masked(path)
    types = frozenset(re.findall(r"\b(?:struct|enum|type)\s+([A-Za-z_][A-Za-z0-9_]*)", text))
    functions = frozenset(re.findall(r"\bfn\s+([a-z_][a-z0-9_]*)", text))
    called = frozenset(_CALLED.findall(_live_path(path)))
    return types, functions, called


@functools.cache
def _definitions(files: tuple[Path, ...]) -> dict[str, tuple[Path, ...]]:
    found: dict[str, list[Path]] = {}
    for path in files:
        for name in _index(path)[1]:
            found.setdefault(name, []).append(path)
    return {name: tuple(paths) for name, paths in found.items()}


def _is_test_file(path: Path) -> bool:
    return path.name == "tests.rs" or path.name.endswith("_tests.rs") or "tests" in path.parts[:-1]


def sealed_payloads(root: Path) -> dict[str, str]:
    """Sealed operation kind -> the operation type it holds."""
    text = rust_mask(_read(root, EXECUTION))
    start = text.find("sealed_executions! {\n")
    block = text[start : text.find("\n}", start)] if start >= 0 else ""
    pairs = re.findall(r"^    ([A-Z][A-Za-z0-9]*)\((?:Box<)?([\w:]+?)>?\),", block, re.M)
    return {kind: path.split("::")[-1] for kind, path in pairs}


def wrapper_kinds(payloads: dict[str, str]) -> set[str]:
    return {kind for kind, type_name in payloads.items() if type_name == WRAPPER_TYPE}


def _source_files(root: Path) -> list[Path]:
    return [
        path
        for path in sorted((root / SRC).rglob("*.rs"))
        if not _is_test_file(path.relative_to(root))
    ]


def _defining_files(files: list[Path], type_name: str) -> list[Path]:
    return [path for path in files if type_name in _index(path)[0]]


def _impl_text(root: Path, type_name: str) -> str:
    """The body of `impl SealedOperation for <type>` in the sealed-operation modules."""
    out: list[str] = []
    pattern = re.compile(rf"\bimpl\s+SealedOperation\s+for\s+{re.escape(type_name)}\b[^{{]*{{")
    for path in sorted((root / ANALYSIS / "prepared" / "sealed").glob("*.rs")):
        text = _live_path(path)
        for match in pattern.finditer(text):
            depth, end = 1, len(text)
            for index in range(match.end(), len(text)):
                depth += (text[index] == "{") - (text[index] == "}")
                if depth == 0:
                    end = index
                    break
            out.append(text[match.end() : end])
    return "\n".join(out)


def _module_files(
    root: Path, files: list[Path], defining: list[Path], impl_text: str = ""
) -> list[Path]:
    """The defining files, the directory module of each, and, two calls deep, the files
    defining the execute/run/estimate/fit functions those files call."""
    chosen = list(defining)
    for path in defining:
        directory = path.with_suffix("")
        if directory.is_dir():
            chosen.extend(sorted(directory.rglob("*.rs")))
    definitions = _definitions(tuple(files))
    frontier = set(chosen)
    for round_ in range(2):
        called: set[str] = set(_CALLED.findall(impl_text)) if round_ == 0 else set()
        for path in frontier:
            called |= _index(path)[2]
        found = {path for name in called for path in definitions.get(name, ())} - set(chosen)
        chosen.extend(sorted(found))
        frontier = found
    return sorted(set(chosen))


def family_computation_problems(root: Path) -> list[str]:
    payloads = sealed_payloads(root)
    if not payloads:
        return [
            f"{EXECUTION}: sealed_executions! block not found; update the family-computation gate"
        ]
    wrappers = wrapper_kinds(payloads)
    files = _source_files(root)
    problems: list[str] = []
    for kind, type_name in sorted(payloads.items()):
        if kind in wrappers:
            continue
        defining = _defining_files(files, type_name)
        if not defining:
            problems.append(
                f"sealed operation {kind}: the module defining {type_name} was not found"
            )
            continue
        impl_text = _impl_text(root, type_name)
        module = _module_files(root, files, defining, impl_text)
        # The generic dispatcher is checked in the operation's own files; the family
        # computation is searched through the functions it calls.
        own = [
            path
            for path in module
            if path in set(defining)
            or any(
                parent == path.parent or parent in path.parents
                for parent in [d.with_suffix("") for d in defining if d.with_suffix("").is_dir()]
            )
        ]
        own_live = "\n".join(_live(root, str(path.relative_to(root))) for path in own) + impl_text
        live = "\n".join(_live(root, str(path.relative_to(root))) for path in module) + impl_text
        names = ", ".join(str(path.relative_to(root)) for path in defining)
        if not FAMILY_COMPUTE.search(live):
            problems.append(
                f"sealed operation {kind} ({names}) reaches no computation crate from its own "
                "module or its execute_checked_* method; a retained family operation computes "
                "its family, it does not wrap a generic executor"
            )
        if "route: CheckedRouteOperation" in own_live and (
            len(re.findall(r"require_program\(&(?:call\.)?handle\.plan\)", impl_text)) < 2
        ):
            problems.append(
                f"sealed operation {kind} ({names}) is sealed to a lowered program but its click "
                "does not require, in both its table and series clicks, that the plan still carries it"
            )
        if GENERIC_DISPATCH.search(own_live):
            problems.append(
                f"sealed operation {kind} ({names}) calls the generic dispatcher; it must run "
                "its own family computation"
            )
    return problems


def wrapper_executor_problems(root: Path) -> list[str]:
    problems: list[str] = []
    for cell, (rel, function) in sorted(WRAPPER_FAMILY_EXECUTORS.items()):
        live = _live(root, rel)
        match = re.search(rf"\bfn\s+{re.escape(function)}\b", live)
        if not match:
            problems.append(f"{cell}: family executor {function} not found in {rel}")
            continue
        brace = live.find("{", match.end())
        depth, end = 0, len(live)
        for index in range(brace, len(live)):
            depth += (live[index] == "{") - (live[index] == "}")
            if depth == 0:
                end = index + 1
                break
        body = live[match.start() : end]
        if not LOWERED_GUARD.search(body):
            problems.append(
                f"{cell}: {function} ({rel}) does not require its own lowered program; a plan "
                "with no program for the cell must be refused by the family executor itself"
            )
        files = _source_files(root)
        module = _module_files(root, files, [root / rel])
        if not any(
            FAMILY_COMPUTE.search(_live(root, str(path.relative_to(root)))) for path in module
        ):
            problems.append(f"{cell}: {rel} reaches no computation crate")
    return problems


def retained_computation_problems(root: Path) -> list[str]:
    return family_computation_problems(root) + wrapper_executor_problems(root)
