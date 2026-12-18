#!/usr/bin/env python3
"""Offline-first Lean package cache for the proof projects.

`lake` fetches a project's git packages from GitHub when `.lake/packages` lacks them, and a
fresh worktree lacks them (the directory is untracked). Sandboxed builds cannot fetch, so
every script that runs `lake` first calls `ensure`, which materializes each package at the
revision the project's lake-manifest.json pins from a machine-wide cache, and never touches
the network.

    ~/.cache/antecedent-verifiers/lake/<package>/<rev>/   (root: ANTECEDENT_LEAN_CACHE)

Each entry is a git checkout at exactly that revision, `.git` kept so lake sees the
revision, with whatever build outputs it was seeded with (Mathlib's, so it is not rebuilt).
A worktree gets a copy-on-write clone, never a symlink: lake writes build outputs inside
packages, and worktrees must not share mutable directories.

    python3 scripts/lean_packages.py seed --from ~/Desktop/antecedent   # once per machine, offline
    python3 scripts/lean_packages.py fetch                              # or: once, with network
    python3 scripts/lean_packages.py ensure                             # per worktree, offline
    python3 scripts/lean_packages.py ensure --check                     # report only

`--project` (repeatable, repository-relative) selects `assurance/proofs` and/or
`assurance/proofs/rust`; the default is both.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECTS = ("assurance/proofs", "assurance/proofs/rust")


def cache_root() -> Path:
    override = os.environ.get("ANTECEDENT_LEAN_CACHE")
    return Path(override).expanduser() if override else Path.home() / ".cache/antecedent-verifiers/lake"


def packages(project: Path) -> list[dict]:
    """The git packages a project's manifest pins: name, url, rev."""
    manifest = json.loads((project / "lake-manifest.json").read_text(encoding="utf-8"))
    base = manifest.get("packagesDir", ".lake/packages")
    return [
        {"name": p["name"], "url": p["url"], "rev": p["rev"], "dir": project / base / p["name"]}
        for p in manifest.get("packages", [])
        if p.get("type") == "git"
    ]


def git(directory: Path, *args: str) -> str | None:
    result = subprocess.run(["git", "-C", str(directory), *args], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def head(directory: Path) -> str | None:
    return git(directory, "rev-parse", "HEAD") if (directory / ".git").exists() else None


def dirty(directory: Path) -> bool:
    return bool(git(directory, "status", "--porcelain", "--untracked-files=no"))


def entry(package: dict) -> Path:
    return cache_root() / package["name"] / package["rev"]


def clone_tree(source: Path, dest: Path) -> None:
    """Copy-on-write clone where the filesystem offers one, else a plain copy."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    attempts = []
    if platform.system() == "Darwin":
        attempts.append(["cp", "-c", "-R", str(source), str(dest)])
    else:
        attempts.append(["cp", "-R", "--reflink=auto", str(source), str(dest)])
    for command in attempts:
        if subprocess.run(command, capture_output=True).returncode == 0:
            return
        shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(source, dest, symlinks=True)


def project_dir(name: str, root: Path) -> Path:
    return (root / name).resolve()


def ensure(projects: list[str], root: Path, check: bool = False) -> list[str]:
    """Problems found (empty when every package is in place); materializes unless `check`."""
    problems = []
    for name in projects:
        for package in packages(project_dir(name, root)):
            target, rev = package["dir"], package["rev"]
            where = f"{name}: {package['name']}@{rev[:12]}"
            if target.exists():
                found = head(target)
                if found == rev:
                    continue
                problems.append(f"{where}: {target} is at {found or 'no git revision'}; "
                                "refusing to overwrite it (move it aside to have it restored)")
                continue
            if not entry(package).is_dir():
                problems.append(f"{where}: missing and not cached; populate the cache with "
                                "`python3 scripts/lean_packages.py seed --from <checkout>` (offline) "
                                "or `python3 scripts/lean_packages.py fetch` (network)")
                continue
            if check:
                problems.append(f"{where}: cached but not materialized in {target.parent}")
            else:
                clone_tree(entry(package), target)
                print(f"materialized {where}")
    return problems


def seed(source: Path, projects: list[str], root: Path) -> list[str]:
    """Populate the cache from another checkout's packages; mismatches are skipped."""
    messages = []
    for name in projects:
        for package in packages(project_dir(name, root)):
            candidate = project_dir(name, source) / package["dir"].relative_to(project_dir(name, root))
            if entry(package).is_dir():
                continue
            found = head(candidate) if candidate.is_dir() else None
            if found != package["rev"]:
                messages.append(f"skipped {name}: {package['name']}: {candidate} is at "
                                f"{found or 'nothing'}, manifest pins {package['rev'][:12]}")
            elif dirty(candidate):
                messages.append(f"skipped {name}: {package['name']}: {candidate} has local changes")
            else:
                clone_tree(candidate, entry(package))
                print(f"cached {package['name']}@{package['rev'][:12]}")
    return messages


def fetch(projects: list[str], root: Path) -> list[str]:
    """Clone every uncached package at its revision (needs network)."""
    problems = []
    for name in projects:
        for package in packages(project_dir(name, root)):
            if entry(package).is_dir():
                continue
            temporary = entry(package).with_name(package["rev"] + ".partial")
            shutil.rmtree(temporary, ignore_errors=True)
            temporary.parent.mkdir(parents=True, exist_ok=True)
            steps = [["git", "clone", "--quiet", package["url"], str(temporary)],
                     ["git", "-C", str(temporary), "checkout", "--quiet", package["rev"]]]
            if all(subprocess.run(step).returncode == 0 for step in steps):
                temporary.rename(entry(package))
                print(f"fetched {package['name']}@{package['rev'][:12]}")
            else:
                shutil.rmtree(temporary, ignore_errors=True)
                problems.append(f"{name}: {package['name']}: clone or checkout failed")
    return problems


def require(projects: list[str] | None = None, root: Path = ROOT) -> None:
    """For scripts that run lake: stop with the guidance if the packages are not in place."""
    problems = ensure(list(projects or PROJECTS), root)
    if problems:
        raise SystemExit("Lean packages are not available offline:\n  " + "\n  ".join(problems))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("ensure", "seed", "fetch"))
    parser.add_argument("--project", action="append", choices=PROJECTS, help="default: both")
    parser.add_argument("--from", dest="source", type=Path, help="seed: the checkout to copy from")
    parser.add_argument("--check", action="store_true", help="ensure: report only, change nothing")
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    projects = args.project or list(PROJECTS)
    if args.command == "seed":
        if not args.source:
            parser.error("seed needs --from <checkout>")
        problems = seed(args.source.expanduser(), projects, args.root)
    elif args.command == "fetch":
        problems = fetch(projects, args.root)
    else:
        problems = ensure(projects, args.root, check=args.check)
    for problem in problems:
        print(problem, file=sys.stderr)
    # Seed skips are informational unless the cache is still incomplete.
    if args.command == "seed":
        return 0 if _cached(projects, args.root) else 1
    return 1 if problems else 0


def _cached(projects: list[str], root: Path) -> bool:
    return all(entry(p).is_dir() for name in projects for p in packages(project_dir(name, root)))


if __name__ == "__main__":
    sys.exit(main())
