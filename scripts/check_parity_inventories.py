#!/usr/bin/env python3
"""Crate unsafe policy and the hot-path baseline registry.

The pending/done capability catalogs are retired. Support is
``assurance/support``; a combination's evidence is a verification record.
"""

import sys
from pathlib import Path

import gate_hot_path_baselines as hp
from _rust_source import has_lint_attribute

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


def problems(root: Path = Path(".")) -> list[str]:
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
    missing += hp.registry_problems()
    return missing


def main() -> int:
    found = problems()
    if found:
        print("crate policy FAILED:")
        for problem in found:
            print(" -", problem)
        return 1
    print("crate policy OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
