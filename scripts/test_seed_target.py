#!/usr/bin/env python3
"""Seeding a worktree target: only unchanged, clean tracked files take the seed's times."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import _paths  # noqa: F401
import seed_target


def git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


class SeedTargetTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(subprocess.run, ["rm", "-rf", str(self.tmp)])
        self.seed = self.tmp / "seed"
        self.seed.mkdir()
        git(self.seed, "init", "-q")
        for name in ("same.rs", "changed.rs", "dirty.rs"):
            (self.seed / name).write_text(f"fn {name[:-3]}() {{}}\n")
        git(self.seed, "add", ".")
        git(self.seed, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "seed")
        self.dest = self.tmp / "dest"
        git(self.seed, "worktree", "add", "-q", "--detach", str(self.dest))
        (self.dest / "changed.rs").write_text("fn other() {}\n")
        git(self.dest, "add", "changed.rs")
        (self.seed / "dirty.rs").write_text("fn edited() {}\n")
        old = 1_000_000_000 * 10**9
        for name in ("same.rs", "changed.rs", "dirty.rs"):
            os.utime(self.seed / name, ns=(old, old))
        target = self.seed / "target/debug"
        target.mkdir(parents=True)
        (target / "artifact").write_text("built\n")
        (self.seed / "target/test-performance").mkdir()

    def mtime(self, name: str) -> int:
        return (self.dest / name).stat().st_mtime_ns

    def test_only_identical_clean_files_take_the_seed_time(self):
        self.assertEqual(seed_target.same_content(self.seed, self.dest), ["same.rs"])
        env = dict(os.environ)
        env.pop("CARGO_TARGET_DIR", None)
        subprocess.run(
            ["python3", str(Path(seed_target.__file__)), "--from", str(self.seed), "--to", str(self.dest)],
            check=True, capture_output=True, env=env,
        )
        self.assertEqual(self.mtime("same.rs"), (self.seed / "same.rs").stat().st_mtime_ns)
        self.assertNotEqual(self.mtime("changed.rs"), (self.seed / "changed.rs").stat().st_mtime_ns)
        self.assertNotEqual(self.mtime("dirty.rs"), (self.seed / "dirty.rs").stat().st_mtime_ns)
        self.assertEqual((self.dest / "target/debug/artifact").read_text(), "built\n")
        self.assertFalse((self.dest / "target/test-performance").exists())

    def test_units_that_name_the_seed_checkout_lose_their_fingerprints(self):
        target = self.tmp / "copy"
        deps, prints = target / "debug/deps", target / "debug/.fingerprint"
        deps.mkdir(parents=True)
        seed_target_dir = self.seed / "target"
        units = {
            "suite-aaaaaaaaaaaaaaaa": f"# env-dep:CARGO_MANIFEST_DIR={self.seed}/crates/p\n",
            "lib-bbbbbbbbbbbbbbbb": f"{seed_target_dir}/debug/deps/lib-bbbbbbbbbbbbbbbb.d: crates/p/src/lib.rs\n",
            "sibling-cccccccccccccccc": f"# env-dep:CARGO_MANIFEST_DIR={self.seed}-other/crates/p\n",
        }
        for unit, text in units.items():
            (deps / f"{unit}.d").write_text(text)
            (prints / unit.replace("suite", "pkg")).mkdir(parents=True)
        dropped = seed_target.invalidate_seed_paths(target, self.seed, seed_target_dir)
        self.assertEqual(dropped, ["pkg-aaaaaaaaaaaaaaaa"])
        self.assertTrue((prints / "lib-bbbbbbbbbbbbbbbb").is_dir())
        self.assertTrue((prints / "sibling-cccccccccccccccc").is_dir())

    def test_an_existing_destination_is_refused(self):
        (self.dest / "target").mkdir()
        with patch.dict(os.environ, {}, clear=False), self.assertRaises(SystemExit):
            os.environ.pop("CARGO_TARGET_DIR", None)
            seed_target.main(["--from", str(self.seed), "--to", str(self.dest)])


if __name__ == "__main__":
    unittest.main()
