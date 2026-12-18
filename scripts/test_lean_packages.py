"""The Lean package cache materializes pinned packages offline and never overwrites."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _paths  # noqa: F401
import lean_packages

PROJECT = "assurance/proofs"


def run(*command: str, cwd: Path) -> str:
    return subprocess.run(command, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def fake_package(path: Path, content: str = "x\n") -> str:
    path.mkdir(parents=True)
    run("git", "init", "-q", cwd=path)
    (path / "a.lean").write_text(content, encoding="utf-8")
    (path / ".lake").mkdir()
    (path / ".lake/built").write_text("o\n", encoding="utf-8")
    run("git", "add", "a.lean", cwd=path)
    run("git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c", cwd=path)
    return run("git", "rev-parse", "HEAD", cwd=path)


class LeanPackagesTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.tmp = Path(scratch.name)
        patch = mock.patch.dict(os.environ, {"ANTECEDENT_LEAN_CACHE": str(self.tmp / "cache")})
        patch.start()
        self.addCleanup(patch.stop)
        self.main = self.tmp / "main"
        self.rev = fake_package(self.main / PROJECT / ".lake/packages/dep")
        self.work = self.tmp / "work"
        (self.work / PROJECT).mkdir(parents=True)
        manifest = {"packagesDir": ".lake/packages", "packages": [
            {"type": "git", "name": "dep", "url": "https://example.invalid/dep", "rev": self.rev}]}
        for root in (self.main, self.work):
            (root / PROJECT / "lake-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def main_call(self, *args):
        return lean_packages.main([*args, "--project", PROJECT, "--root", str(self.work)])

    def test_missing_cache_fails_with_the_command(self):
        problems = lean_packages.ensure([PROJECT], self.work)
        self.assertEqual(len(problems), 1)
        self.assertIn("lean_packages.py seed", problems[0])
        with self.assertRaises(SystemExit):
            lean_packages.require([PROJECT], self.work)
        self.assertFalse((self.work / PROJECT / ".lake").exists())

    def test_seed_then_ensure_clones_with_build_outputs(self):
        self.assertEqual(self.main_call("seed", "--from", str(self.main)), 0)
        self.assertEqual(self.main_call("ensure", "--check"), 1)
        self.assertEqual(self.main_call("ensure"), 0)
        target = self.work / PROJECT / ".lake/packages/dep"
        self.assertEqual(lean_packages.head(target), self.rev)
        self.assertTrue((target / ".lake/built").exists())
        self.assertFalse(target.is_symlink())
        self.assertEqual(self.main_call("ensure", "--check"), 0)

    def test_seed_skips_a_wrong_revision(self):
        manifest = self.work / PROJECT / "lake-manifest.json"
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["packages"][0]["rev"] = "0" * 40
        manifest.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(self.main_call("seed", "--from", str(self.main)), 1)
        self.assertFalse((self.tmp / "cache/dep").exists())

    def test_wrong_revision_is_never_overwritten(self):
        wrong = self.work / PROJECT / ".lake/packages/dep"
        # Other content, so its commit differs even when made in the same second.
        fake_package(wrong, "other\n")
        (wrong / "a.lean").write_text("changed\n", encoding="utf-8")
        problems = lean_packages.ensure([PROJECT], self.work)
        self.assertEqual(len(problems), 1)
        self.assertIn("refusing", problems[0])
        self.assertEqual((wrong / "a.lean").read_text(encoding="utf-8"), "changed\n")


if __name__ == "__main__":
    unittest.main()
