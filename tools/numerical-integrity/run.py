#!/usr/bin/env python3
"""Generate and inspect Antecedent's typed binary64 arithmetic inventory."""

import argparse
import collections
import dataclasses
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


TOOL = Path(__file__).resolve().parent
ROOT = TOOL.parents[1]


@dataclasses.dataclass(frozen=True, order=True)
class Site:
    crate: str
    routine: str
    owner_file: str
    owner_line: int
    owner_byte: int
    file: str
    line: int
    column: int
    end_line: int
    end_column: int
    kind: str


def read_inventory(directory):
    crates = set()
    sites = set()
    for path in directory.glob("*.tsv"):
        for row in path.read_text().splitlines():
            record, *fields = row.split("\t")
            if record == "crate" and len(fields) == 1:
                crates.add(fields[0])
            elif record == "site" and len(fields) == 11:
                crate, routine, owner_file, owner_line, byte, file, line, col, end, end_col, kind = fields
                sites.add(Site(crate, routine, owner_file, int(owner_line), int(byte),
                               file, int(line), int(col), int(end), int(end_col), kind))
            else:
                raise ValueError(f"{path}: invalid inventory record {row!r}")
    if not crates or not sites:
        raise ValueError("the compiler emitted no binary64 inventory")
    return sorted(crates), sorted(sites)


def execute(command, *, env=None, capture=False):
    return subprocess.run(command, cwd=ROOT, env=env, check=True, text=True,
                          stdout=subprocess.PIPE if capture else sys.stderr)


def packages(requested, offline):
    command = ["cargo", "metadata", "--locked", "--format-version", "1", "--no-deps"]
    if offline:
        command.append("--offline")
    metadata = json.loads(execute(command, capture=True).stdout)
    members = set(metadata["workspace_members"])
    libraries = {
        pkg["name"]: target["name"]
        for pkg in metadata["packages"] if pkg["id"] in members
        for target in pkg["targets"] if set(target["kind"]) & {"lib", "cdylib", "rlib"}
    }
    selected = set(requested) if requested else set(libraries) - {"antecedent-test-support"}
    missing = selected - libraries.keys()
    if missing:
        raise ValueError(f"workspace library packages not found: {', '.join(sorted(missing))}")
    return {package: libraries[package] for package in sorted(selected)}


def collect(args, work):
    selected = packages(args.package, args.offline)
    directory = work / "inventory"
    directory.mkdir()
    driver = work / "driver"
    env = os.environ.copy()
    execute(
        ["rustc", "--edition", "2024", "-C", "rpath=yes", str(TOOL / "driver.rs"), "-o", str(driver)],
        env={**env, "RUSTC_BOOTSTRAP": "1"},
    )
    command = ["cargo", "check", "--locked", "--lib"]
    for package in selected:
        command.extend(["-p", package])
    if args.offline:
        command.append("--offline")
    if args.features:
        command.extend(["--features", args.features])
    if args.no_default_features:
        command.append("--no-default-features")
    if args.target:
        command.extend(["--target", args.target])
    execute(command, env={
        **env,
        "ANTECEDENT_NUMERIC_ROOT": str(ROOT),
        "ANTECEDENT_NUMERIC_INVENTORY": str(directory),
        "CARGO_TARGET_DIR": str(work / "target"),
        "RUSTC_WORKSPACE_WRAPPER": str(driver),
    })
    crates, sites = read_inventory(directory)
    missing = set(selected.values()) - set(crates)
    if missing:
        raise ValueError(f"compiler did not report requested libraries: {', '.join(sorted(missing))}")
    return {
        "compiler": execute(["rustc", "-vV"], capture=True).stdout.strip(),
        "target": args.target,
        "packages": sorted(selected),
        "features": args.features,
        "default_features": not args.no_default_features,
        "crates": crates,
        "sites": sites,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", "-p", action="append", default=[], help="select a workspace library")
    parser.add_argument("--features", help="Cargo features for the selected libraries")
    parser.add_argument("--no-default-features", action="store_true")
    parser.add_argument("--target", help="explicit Rust compilation target")
    parser.add_argument("--offline", action="store_true", help="resolve dependencies from Cargo's cache")
    parser.add_argument("--json", action="store_true", help="write the complete inventory to stdout")
    args = parser.parse_args()
    try:
        with tempfile.TemporaryDirectory(prefix="antecedent-binary64-") as work:
            result = collect(args, Path(work))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"binary64 inventory: {error}", file=sys.stderr)
        return 2
    sites = result["sites"]
    if args.json:
        result["sites"] = [dataclasses.asdict(site) for site in sites]
        print(json.dumps(result, indent=2))
    else:
        counts = collections.Counter(site.kind for site in sites)
        routines = {(site.crate, site.owner_file, site.owner_byte) for site in sites}
        print(f"{len(sites)} binary64 sites in {len(routines)} bodies across {len(result['crates'])} crates")
        for kind, count in sorted(counts.items()):
            print(f"{count:7} {kind}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
