#!/usr/bin/env python3
"""Enforce crate structure: ownership, unsafe policy and the Python binding boundary.

* Production crate ownership, including optional and target dependencies. Dev
  dependencies may exercise independent consumers. Production and build
  dependencies must obey the same rules under every feature/platform selection.
* Unsafe policy: every listed crate carries `#![forbid(unsafe_code)]`; the two
  crates with a scoped escape carry `#![deny(unsafe_code)]` and allow it only in
  their named modules.
* The Python bindings consume the public `antecedent` facade only: a Rust source
  under `python/src` that names an internal crate path (`antecedent_<crate>`)
  outside comments and string literals fails, and so does a `python/Cargo.toml`
  that depends on, or forwards a feature to, an internal crate (any
  `antecedent-<crate>`; the facade `antecedent` is the one allowed).
"""
# SPDX-License-Identifier: MIT OR Apache-2.0

from __future__ import annotations

import re
import sys
from collections import deque
from pathlib import Path

from _repo import REPO_ROOT, load_toml
from _rust_source import has_lint_attribute


def dependency_graph(root: Path) -> dict[str, set[str]]:
    workspace = load_toml(root / "Cargo.toml")["workspace"]
    inherited = workspace.get("dependencies", {})
    graph: dict[str, set[str]] = {}
    for member in workspace["members"]:
        for directory in root.glob(member):
            data = load_toml(directory / "Cargo.toml")
            dependencies: set[str] = set()
            for table in [data, *data.get("target", {}).values()]:
                for kind in ("dependencies", "build-dependencies"):
                    for alias, spec in table.get(kind, {}).items():
                        spec = spec if isinstance(spec, dict) else {}
                        if spec.get("workspace"):
                            spec = inherited[alias]
                            spec = spec if isinstance(spec, dict) else {}
                        dependencies.add(spec.get("package", alias))
            graph[data["package"]["name"]] = dependencies
    return graph


def problems(graph: dict[str, set[str]]) -> list[str]:
    boundaries = {
        "antecedent-core": set(graph) - {"antecedent-core"},
        "antecedent-contract": {"antecedent-estimate", "antecedent-model", "antecedent"},
        "antecedent-expr": {"antecedent-estimate", "antecedent-model", "antecedent"},
        "antecedent-design": {
            "antecedent-estimate",
            "antecedent-validate",
            "antecedent-io",
            "antecedent",
        },
        "antecedent-io-core": {
            "antecedent-estimate",
            "antecedent-validate",
            "antecedent-io",
            "antecedent",
        },
        # Learners supply predictions; causal estimators and their facade consume them.
        "antecedent-learn": {"antecedent-estimate", "antecedent-validate", "antecedent"},
        "antecedent-learn-burn": {"antecedent-estimate", "antecedent-validate", "antecedent"},
    }
    found = []
    for owner, forbidden in boundaries.items():
        pending = deque([(owner, [owner])])
        seen = {owner}
        while pending:
            current, chain = pending.popleft()
            for dependency in sorted(graph.get(current, ())):
                if dependency in seen:
                    continue
                seen.add(dependency)
                path = [*chain, dependency]
                if dependency in forbidden:
                    found.append("ownership violation: " + " -> ".join(path))
                pending.append((dependency, path))
    return found


# -- Unsafe policy -------------------------------------------------------------------------

FORBID_CRATES = [
    "crates/antecedent-core",
    "crates/antecedent-contract",
    "crates/antecedent-graph",
    "crates/antecedent-expr",
    "crates/antecedent-identify",
    "crates/antecedent-io",
    "crates/antecedent-stats",
    "crates/antecedent-prob",
    "crates/antecedent-estimate",
    "crates/antecedent-validate",
    "crates/antecedent-model",
    "crates/antecedent-counterfactual",
    "crates/antecedent-attribution",
    "crates/antecedent-design",
    "crates/antecedent-state",
    "crates/antecedent-discovery",
    "crates/antecedent-learn",
    "crates/antecedent-learn-burn",
    "crates/antecedent-test-support",
    "crates/antecedent",
]

DENY_ESCAPE_CRATES = {
    "crates/antecedent-data": ("buffer.rs", "arrow_ffi.rs"),
    "crates/antecedent-io-core": ("mmap_file.rs",),
}


def forbid_unsafe_problems(root: Path) -> list[str]:
    problems = []
    for crate in FORBID_CRATES:
        lib = root / crate / "src" / "lib.rs"
        if not lib.is_file():
            problems.append(f"{crate} missing src/lib.rs")
            continue
        if not has_lint_attribute(lib.read_text(encoding="utf-8"), "forbid", "unsafe_code", inner=True):
            problems.append(f"{crate} missing #![forbid(unsafe_code)]")
    return problems


def unsafe_policy_problems(root: Path) -> list[str]:
    missing = forbid_unsafe_problems(root)
    for crate, allow_mods in DENY_ESCAPE_CRATES.items():
        lib = root / crate / "src" / "lib.rs"
        text = lib.read_text(encoding="utf-8")
        if not has_lint_attribute(text, "deny", "unsafe_code", inner=True):
            missing.append(f"{crate} missing #![deny(unsafe_code)] (scoped unsafe escape)")
        if not has_lint_attribute(text, "allow", "unsafe_code") and not any(
            has_lint_attribute(
                (root / crate / "src" / m).read_text(encoding="utf-8"),
                "allow",
                "unsafe_code",
            )
            for m in allow_mods
            if (root / crate / "src" / m).exists()
        ):
            missing.append(f"{crate} missing allow(unsafe_code) for scoped escape modules")
        for mod_name in allow_mods:
            if not (root / crate / "src" / mod_name).exists():
                missing.append(f"{crate} expected unsafe escape module missing: {mod_name}")
    return missing


# -- Python bindings use the facade ----------------------------------------------------------

INTERNAL_IDENT = re.compile(r"\bantecedent_[A-Za-z0-9_]+(?=\s*::)|(?<=extern crate )antecedent_[A-Za-z0-9_]+")
INTERNAL_DEP = re.compile(r"^(?:dep:)?antecedent-[A-Za-z0-9_-]+")
DEP_TABLES = ("dependencies", "dev-dependencies", "build-dependencies")


def code_only(src: str) -> str:
    """Blank comments, string literals and char literals, keeping line structure."""
    out = list(src)
    n = len(src)
    i = 0

    def blank(a: int, b: int) -> None:
        for k in range(a, b):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        if src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            blank(i, j)
            i = j
        elif src.startswith("/*", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if src.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif src.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            blank(i, j)
            i = j
        elif src[i] == "r" and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")) and re.match(r'r#*"', src[i:i + 40]):
            m = re.match(r'r(#*)"', src[i:])
            end = src.find('"' + m.group(1), i + m.end())
            j = n if end < 0 else end + 1 + len(m.group(1))
            blank(i, j)
            i = j
        elif src[i] == '"':
            j = i + 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            j = min(j + 1, n)
            blank(i, j)
            i = j
        elif src[i] == "'":
            m = re.match(r"'(\\[^']*|[^\\'])'", src[i:i + 12])
            if m:
                blank(i, i + m.end())
                i += m.end()
            else:
                i += 1
        else:
            i += 1
    return "".join(out)


def binding_source_problems(path: Path, rel: str) -> list[str]:
    errors = []
    code = code_only(path.read_text(encoding="utf-8"))
    for lineno, line in enumerate(code.splitlines(), 1):
        for m in INTERNAL_IDENT.finditer(line):
            errors.append(f"{rel}:{lineno}: internal crate path `{m.group(0)}`; use the `antecedent` facade")
    return errors


def binding_manifest_problems(path: Path, rel: str) -> list[str]:
    errors = []
    manifest = load_toml(path)

    def tables(doc):
        for t in DEP_TABLES:
            yield t, doc.get(t, {})
        for tname, target in doc.get("target", {}).items():
            for t in DEP_TABLES:
                yield f"target.{tname}.{t}", target.get(t, {})

    for label, deps in tables(manifest):
        for name in deps:
            pkg = deps[name].get("package", name) if isinstance(deps[name], dict) else name
            for candidate in (name, pkg):
                if INTERNAL_DEP.match(candidate) and candidate != "antecedent":
                    errors.append(f"{rel}: [{label}] depends on internal crate `{candidate}`; depend on `antecedent` only")
                    break
    for feature, members in manifest.get("features", {}).items():
        for member in members:
            if INTERNAL_DEP.match(member):
                errors.append(f"{rel}: feature `{feature}` forwards to internal crate via `{member}`; forward through `antecedent/...`")
    return errors


def binding_problems(root: Path) -> list[str]:
    errors = []
    manifest = root / "python" / "Cargo.toml"
    if not manifest.is_file():
        return [f"{manifest}: missing"]
    errors += binding_manifest_problems(manifest, "python/Cargo.toml")
    for path in sorted((root / "python" / "src").rglob("*.rs")):
        errors += binding_source_problems(path, path.relative_to(root).as_posix())
    return errors


def main() -> int:
    failures = [
        *problems(dependency_graph(REPO_ROOT)),
        *unsafe_policy_problems(REPO_ROOT),
        *binding_problems(REPO_ROOT),
    ]
    for failure in failures:
        print(failure)
    if not failures:
        print(
            "architecture OK: crate dependency boundaries, unsafe policy and the "
            "Python binding boundary hold"
        )
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
