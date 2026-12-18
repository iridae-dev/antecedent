#!/usr/bin/env python3
"""Seed a new worktree's Cargo target directory from a warm one.

A fresh worktree compiles every workspace crate, however warm another worktree is: its
sources are newer than any artifact, and Cargo decides freshness by modification time.
Reusing only the registry dependencies saves little, because the workspace crates are
most of the build. This clones the seed target directory (an APFS or reflink clone where
the filesystem offers one, so it costs no space until either side writes) and then gives
every tracked file whose content is the same in both checkouts the seed's modification
time. Cargo then sees exactly the seed's state for unchanged sources and rebuilds what
differs: a changed file keeps its new time, and anything Cargo also fingerprints (flags,
features, profile, toolchain, environment it tracks) is checked as usual.

Cargo does not rebuild a unit when CARGO_MANIFEST_DIR changes, and a unit that read it
through env! (test fixtures, conformance files) holds the seed checkout's absolute path.
Every unit whose dep-info or build-script output names the seed checkout therefore loses
its fingerprint and is rebuilt here; they are test binaries and test support, so nothing a
library links is affected beyond them.

    python3 scripts/seed_target.py --from ~/Desktop/antecedent

run inside the new worktree; add `--with-lean` to also run `lean_packages.py ensure` there, so the
proof projects find their Lean packages offline (the cache is filled once per machine with
`lean_packages.py seed --from <checkout>`; see assurance/proofs/README.md). The seed target is the seed checkout's `target/` unless
--from-target names another; the destination is CARGO_TARGET_DIR or this checkout's
`target/`, and must not exist yet. Seed from a checkout that is not building.
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path


def tracked_blobs(checkout: Path) -> dict[str, str]:
    """Index blob id of every tracked file, keyed by repository-relative path."""
    out = subprocess.run(
        ["git", "-C", str(checkout), "ls-files", "-s", "-z"], check=True, capture_output=True
    ).stdout
    blobs = {}
    for entry in out.split(b"\0"):
        if not entry:
            continue
        meta, _, path = entry.partition(b"\t")
        mode, blob, _stage = meta.split(b" ")
        if mode != b"160000":  # submodule entries are directories
            blobs[os.fsdecode(path)] = blob.decode()
    return blobs


def modified(checkout: Path) -> set[str]:
    """Tracked paths whose working-tree content differs from the index."""
    out = subprocess.run(
        ["git", "-C", str(checkout), "diff", "--name-only", "-z"], check=True, capture_output=True
    ).stdout
    return {os.fsdecode(p) for p in out.split(b"\0") if p}


def same_content(seed: Path, dest: Path) -> list[str]:
    """Tracked paths identical in both working trees, by index blob and a clean working copy."""
    seed_blobs, dest_blobs = tracked_blobs(seed), tracked_blobs(dest)
    dirty = modified(seed) | modified(dest)
    return sorted(
        path
        for path, blob in dest_blobs.items()
        if seed_blobs.get(path) == blob and path not in dirty
    )


def align_times(seed: Path, dest: Path, paths: list[str]) -> int:
    """Give each destination file its seed counterpart's modification time."""
    aligned = 0
    for path in paths:
        source, target = seed / path, dest / path
        try:
            seed_stat = source.stat()
            dest_stat = target.lstat()
        except FileNotFoundError:
            continue
        if target.is_symlink():
            continue
        os.utime(target, ns=(dest_stat.st_atime_ns, seed_stat.st_mtime_ns))
        aligned += 1
    return aligned


def names_checkout(text: str, checkout_roots: set[str], target_roots: set[str]) -> bool:
    """Whether text names a path in the checkout, not counting its target directory."""
    for target in target_roots:
        text = text.replace(target, "")
    return any(re.search(re.escape(root) + r"(?=[/\s=:]|$)", text, re.M) for root in checkout_roots)


def invalidate_seed_paths(target: Path, seed: Path, seed_target: Path) -> list[str]:
    """Drop the fingerprints of units whose recorded inputs name the seed checkout."""
    roots = {str(seed), str(seed.resolve())}
    targets = {str(seed_target), str(seed_target.resolve())}
    hashes: set[str] = set()
    for profile in ("debug", "release"):
        base = target / profile
        for dep_info in (base / "deps").glob("*.d"):
            if names_checkout(dep_info.read_text(encoding="utf-8", errors="replace"), roots, targets):
                hashes.add(dep_info.stem.rpartition("-")[2])
        for output in (base / "build").glob("*/output"):
            if names_checkout(output.read_text(encoding="utf-8", errors="replace"), roots, targets):
                hashes.add(output.parent.name.rpartition("-")[2])
    dropped = []
    for profile in ("debug", "release"):
        for unit in sorted((target / profile / ".fingerprint").glob("*-*")):
            if unit.name.rpartition("-")[2] in hashes:
                shutil.rmtree(unit)
                dropped.append(unit.name)
    return dropped


def clone_tree(source: Path, dest: Path) -> None:
    """Copy-on-write clone where the filesystem supports one, else a plain copy; times kept."""
    if platform.system() == "Darwin":
        command = ["cp", "-c", "-R", "-p", str(source), str(dest)]
    else:
        command = ["cp", "--reflink=auto", "-R", "-p", str(source), str(dest)]
    if subprocess.run(command).returncode != 0:
        shutil.rmtree(dest, ignore_errors=True)
        raise SystemExit(f"could not clone {source}")


def toplevel(path: Path) -> Path:
    out = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "--show-toplevel"], check=True, capture_output=True, text=True
    ).stdout
    return Path(out.strip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="seed", type=Path, required=True, help="the warm checkout")
    parser.add_argument("--from-target", type=Path, help="its target directory (default: <checkout>/target)")
    parser.add_argument("--to", type=Path, default=Path.cwd(), help="the new checkout (default: here)")
    parser.add_argument("--with-lean", action="store_true", help="also materialize the Lean packages offline")
    args = parser.parse_args(argv)

    seed, dest = toplevel(args.seed.expanduser()), toplevel(args.to.expanduser())
    if seed.resolve() == dest.resolve():
        raise SystemExit("seed and destination are the same checkout")
    seed_target = (args.from_target or seed / "target").expanduser()
    dest_target = Path(os.environ["CARGO_TARGET_DIR"]).expanduser() if os.environ.get("CARGO_TARGET_DIR") else dest / "target"
    if not (seed_target / "debug").is_dir() and not (seed_target / "release").is_dir():
        raise SystemExit(f"{seed_target} holds no build")
    if dest_target.exists():
        raise SystemExit(f"{dest_target} exists; seed only an empty destination")

    if args.with_lean:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import lean_packages

        lean_packages.require(root=dest)  # stops with the cache-populating command if it is not seeded
    dest_target.parent.mkdir(parents=True, exist_ok=True)
    clone_tree(seed_target, dest_target)
    # Run receipts and timing reports describe the seed's runs, not this checkout's.
    for stale in ("test-performance", "cargo-timings"):
        shutil.rmtree(dest_target / stale, ignore_errors=True)
    dropped = invalidate_seed_paths(dest_target, seed, seed_target)
    aligned = align_times(seed, dest, same_content(seed, dest))
    print(
        f"seeded {dest_target} from {seed_target}: {aligned} unchanged tracked files keep the seed's "
        f"times; {len(dropped)} units that name the seed checkout will rebuild"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
