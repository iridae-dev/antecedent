#!/usr/bin/env python3
"""Record/check local native build inputs, including dirty sources and binary bytes.

A commit stamp alone misses edits in a working tree. Stamps are written only
after a successful build, never by the check operation. This is a conservative
build-input guard, not a claim of binary reproducibility.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.machinery
import json
import os
import platform
import re
import sys
from pathlib import Path

from _repo import REPO_ROOT

STAMP = "target/native-build-identity/stamp.json"
PENDING = "target/native-build-identity/pending.json"
SCHEMA = 2
FLAVORS = ("engineering", "release")
# The build recipe (feature list, Cargo overrides) and flavor come from scripts/test.sh.
RECIPE_ENV = "ANTECEDENT_NATIVE_RECIPE"
FLAVOR_ENV = "ANTECEDENT_NATIVE_FLAVOR"
RECORDED_ENV_PREFIXES = (
    "CARGO_PROFILE_RELEASE_",
    "CARGO_PROFILE_TEST_",
    "CARGO_PROFILE_DEV_",
)
RECORDED_ENV = {
    "RUSTFLAGS",
    "CARGO_ENCODED_RUSTFLAGS",
    "RUSTUP_TOOLCHAIN",
    "CARGO_BUILD_TARGET",
    "CARGO_INCREMENTAL",
}

_INCLUDE = re.compile(r'\binclude(?:_str|_bytes)?!\s*\(\s*"([^"]+)"')
_TEST_MODULE = re.compile(
    r"#\[cfg\(test\)\]\s*((?:#\[[^\]]*\]\s*)*)(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*;"
)
_PATH_ATTRIBUTE = re.compile(r'#\[path\s*=\s*"([^"]+)"\s*\]')


def _test_only_files(sources: list[Path]) -> set[Path]:
    """Files compiled only under cfg(test): `#[cfg(test)] mod name;` and its children."""
    found: set[Path] = set()
    for source in sources:
        text = source.read_text(encoding="utf-8", errors="replace")
        base = (
            source.parent
            if source.name in ("mod.rs", "lib.rs", "main.rs")
            else source.parent / source.stem
        )
        for attributes, name in _TEST_MODULE.findall(text):
            explicit = _PATH_ATTRIBUTE.search(attributes)
            candidates = (
                [source.parent / explicit.group(1)]
                if explicit
                else [base / f"{name}.rs", base / name / "mod.rs"]
            )
            for candidate in candidates:
                if candidate.is_file():
                    found.add(candidate)
                    found.update(candidate.parent.rglob("*.rs") if candidate.name == "mod.rs" else [])
            child = base / name
            if not explicit and child.is_dir():
                found.update(child.rglob("*.rs"))
    return found


def external_includes(root: Path) -> set[Path]:
    """Files that library code includes from outside crates/*/src and python/src.

    Derived from `include_str!`/`include_bytes!`/`include!` literals in the Rust sources,
    resolved relative to the including file. Test-only modules (`#[cfg(test)] mod x;` and
    anything after `#[cfg(test)]` in a file) are not part of the extension and are skipped.
    """
    sources = [
        p
        for pattern in ("crates/*/src/**/*.rs", "python/src/**/*.rs")
        for p in root.glob(pattern)
        if p.is_file()
    ]
    skipped = _test_only_files(sources)
    found: set[Path] = set()
    for source in sources:
        if source in skipped:
            continue
        text = source.read_text(encoding="utf-8", errors="replace")
        cut = text.find("#[cfg(test)]")
        if cut >= 0:
            text = text[:cut]
        parts = source.relative_to(root).parts
        tree = root.joinpath(*parts[:3] if parts[0] == "crates" else parts[:2])
        for literal in _INCLUDE.findall(text):
            target = Path(os.path.normpath(source.parent / literal))
            # Sources under crates/*/src and python/src are hashed already.
            if target.is_file() and tree not in target.parents:
                found.add(target)
    return found


def inputs(root: Path) -> dict[str, str]:
    files = set()
    for pattern in (
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        ".cargo/*.toml",
        "crates/*/Cargo.toml",
        "crates/*/build.rs",
        "crates/*/src/**/*",
        "crates/*/data/**/*",
        "python/Cargo.toml",
        "python/build.rs",
        "python/src/**/*",
        "python/pyproject.toml",
        # The engineering extension builds the examples too.
        "crates/*/examples/**/*",
        "python/examples/**/*",
    ):
        files.update(p for p in root.glob(pattern) if p.is_file())
    files.update(external_includes(root))
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(files)
    }


def extension(root: Path) -> Path:
    # Follow this interpreter's extension-loader precedence. Another Python
    # ABI's cached extension may coexist without being importable here.
    for suffix in importlib.machinery.EXTENSION_SUFFIXES:
        candidate = root / "python/antecedent" / f"_native{suffix}"
        if candidate.is_file():
            return candidate
    raise ValueError("no native extension matches this interpreter; rebuild it")


def identity(root: Path, flavor: str | None = None, recipe: str | None = None) -> dict:
    binary = extension(root)
    flavor = flavor if flavor is not None else os.environ.get(FLAVOR_ENV)
    recipe = recipe if recipe is not None else os.environ.get(RECIPE_ENV)
    if flavor is not None and flavor not in FLAVORS:
        raise ValueError(f"unknown native build flavor {flavor!r}")
    return {
        "schema": SCHEMA,
        "flavor": flavor,
        "recipe": recipe,
        "inputs": inputs(root),
        "filename": binary.name,
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "python_abi": sys.implementation.cache_tag,
        "machine": platform.machine(),
        "system": platform.system(),
        "build_environment": {
            k: v
            for k, v in os.environ.items()
            if k in RECORDED_ENV or k.startswith(RECORDED_ENV_PREFIXES)
        },
    }


def check(root: Path) -> None:
    stamp = root / STAMP
    if not stamp.is_file():
        raise ValueError(
            "native build identity missing; run bash scripts/test.sh python"
        )

    stored = json.loads(stamp.read_text(encoding="utf-8"))
    if stored.get("schema") != SCHEMA:
        raise ValueError(
            "native build identity is from an older format; run bash scripts/test.sh python"
        )
    expected_recipe = os.environ.get(RECIPE_ENV)
    expected_flavor = os.environ.get(FLAVOR_ENV)
    if expected_flavor is not None and stored.get("flavor") != expected_flavor:
        raise ValueError(
            f"native extension is a {stored.get('flavor')} build, not {expected_flavor}; "
            "run bash scripts/test.sh python"
        )
    if expected_recipe is not None and stored.get("recipe") != expected_recipe:
        raise ValueError(
            "native extension was built with a different feature list, Cargo overrides or "
            "flavor; run bash scripts/test.sh python"
        )
    current = identity(root, stored.get("flavor"), stored.get("recipe"))
    if stored != current:
        changed = sorted(
            k
            for k in stored.get("inputs", {}).keys() | current["inputs"].keys()
            if stored.get("inputs", {}).get(k) != current["inputs"].get(k)
        )
        before, after = stored.get("build_environment", {}), current["build_environment"]
        changed += sorted(
            f"build environment {k}"
            for k in before.keys() | after.keys()
            if before.get(k) != after.get(k)
        )
        changed += sorted(
            k
            for k in stored.keys() | current.keys()
            if k not in ("inputs", "build_environment") and stored.get(k) != current.get(k)
        )
        detail = ", ".join(changed[:5]) or "extension identity"
        raise ValueError(
            f"native extension is stale ({detail}); run bash scripts/test.sh python"
        )


def stamped_flavor(root: Path) -> str:
    stamp = root / STAMP
    if not stamp.is_file():
        raise ValueError("native build identity missing")
    stored = json.loads(stamp.read_text(encoding="utf-8"))
    flavor = stored.get("flavor") if stored.get("schema") == SCHEMA else None
    if flavor not in FLAVORS:
        raise ValueError("native build identity has no recorded flavor")
    return flavor


def begin_build(root: Path) -> None:
    (root / PENDING).parent.mkdir(parents=True, exist_ok=True)
    (root / PENDING).write_text(
        json.dumps(inputs(root), sort_keys=True), encoding="utf-8"
    )


def finish_build(root: Path) -> None:
    pending = root / PENDING
    if not pending.is_file():
        raise ValueError("native build input snapshot missing; begin before building")
    recorded_inputs = json.loads(pending.read_text(encoding="utf-8"))
    completed = identity(root)
    if recorded_inputs != completed["inputs"]:
        raise ValueError(
            "native inputs changed during the build; rebuild from stable sources"
        )
    (root / STAMP).write_text(json.dumps(completed, indent=2) + "\n", encoding="utf-8")
    pending.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("begin", "stamp", "check", "flavor"))
    args = parser.parse_args()
    try:
        if args.command == "begin":
            begin_build(REPO_ROOT)
        elif args.command == "stamp":
            finish_build(REPO_ROOT)
        elif args.command == "flavor":
            print(stamped_flavor(REPO_ROOT))
            return 0
        else:
            check(REPO_ROOT)
    except (ValueError, OSError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(f"native build identity {args.command}: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
