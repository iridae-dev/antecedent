"""Disposable engineering checks for Nix source and coverage helpers."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)

import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from nix_evidence_source import (
    RUN_OUTPUT_FILES,
    build_input,
    import_committed_snapshot,
    map_coverage_sources,
    materialize_committed_source,
    verify_committed_snapshot,
)


REPO = Path(__file__).resolve().parents[1]


class BuildSourceExclusionTest(unittest.TestCase):
    """Every path left out of the build source is one no compiled code or test reads."""

    def tracked(self, *pathspec: str) -> list[str]:
        out = subprocess.run(["git", "ls-files", "-z", "--", *pathspec], cwd=REPO, check=True,
                             capture_output=True).stdout.decode()
        return [p for p in out.split("\0") if p]

    def test_no_compiled_source_or_recipe_names_an_excluded_path(self):
        excluded = [p for p in self.tracked("assurance", "scripts") if not build_input(p)]
        self.assertTrue(set(RUN_OUTPUT_FILES) - {"assurance/passes.json"} <= set(excluded))
        readers = [p for p in self.tracked("crates", "python/src", "tools", "Cargo.toml",
                                           "assurance/nix", "assurance/measurement/measurement-release.nix",
                                           "flake.nix")
                   if p.endswith((".rs", ".toml", ".nix")) and build_input(p)]
        comment = ("//", "#[doc", "#[ignore", "#")
        # A path a crate reads is spelled from the repository root (`../../assurance/...`).
        # `scripts/` paths appear in crates only inside messages that name a generator.
        names = {p for p in excluded if p.startswith("assurance/")}
        found = {}
        for rel in readers:
            for number, line in enumerate((REPO / rel).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                code = line.strip()
                if code.startswith(comment) or "assurance/" not in code:
                    continue
                for name in names:
                    # Any code that spells an excluded path may read it at run time.
                    if name in code:
                        found.setdefault(name, []).append(f"{rel}:{number}")
        self.assertEqual(found, {})

    def test_every_included_file_is_a_build_input(self):
        import re
        include = re.compile(r'include_(?:str|bytes)!\(\s*"([^"]+)"')
        for rel in self.tracked("crates", "python/src", "tools"):
            if not rel.endswith(".rs"):
                continue
            text = (REPO / rel).read_text(encoding="utf-8", errors="replace")
            for target in include.findall(text):
                resolved = (REPO / rel).parent.joinpath(target).resolve()
                if resolved.is_relative_to(REPO):
                    self.assertTrue(build_input(resolved.relative_to(REPO).as_posix()), f"{rel}: {target}")

    def test_pipeline_python_is_excluded_but_conformance_scripts_stay(self):
        self.assertFalse(build_input("assurance/measurement/measurement_runner.py"))
        self.assertFalse(build_input("assurance/verification/verification_records.py"))
        self.assertTrue(build_input("assurance/verification/conformance/stats/ols_wls/reference.py"))
        self.assertTrue(build_input("assurance/measurement/records.toml"))
        self.assertTrue(build_input("assurance/measurement/measurement_groups.toml"))


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "repo"
        self.root.mkdir()
        self.git("init", "-q")
        self.git("config", "user.name", "Fixture")
        self.git("config", "user.email", "fixture@example.test")
        self.git("config", "commit.gpgsign", "false")
        (self.root / "sub").mkdir()
        (self.root / "sub" / "source.rs").write_text("fn main() {}\n", encoding="utf-8")
        self.git("add", "sub/source.rs")
        self.git("commit", "-qm", "fixture")
        self.destination = Path(self.tmp.name) / "snapshot"

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True).stdout

    def test_committed_tree_is_copied_with_its_commit_identity(self):
        result = materialize_committed_source(self.root, self.destination)
        self.assertEqual(result["commit"], self.git("rev-parse", "HEAD").decode().strip())
        self.assertEqual((self.destination / "sub/source.rs").read_bytes(), (self.root / "sub/source.rs").read_bytes())

    def test_committed_evidence_outputs_stay_out_of_the_build_source(self):
        outputs = ["assurance/verification/records.toml", "assurance/passes.json",
                   "assurance/evidence_objects/ab.txt", "scripts/earn.py"]
        for rel in outputs + ["assurance/measurement/records.toml", "assurance/verification/kept.toml"]:
            (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.root / rel).write_text("x\n", encoding="utf-8")
        self.git("add", "assurance", "scripts")
        self.git("commit", "-qm", "records")
        result = materialize_committed_source(self.root, self.destination)
        verify_committed_snapshot(self.root, self.destination, result["commit"])
        for rel in outputs:
            self.assertFalse((self.destination / rel).exists(), rel)
        # Data a test compiles in stays, as do the other committed sources.
        self.assertTrue((self.destination / "assurance/measurement/records.toml").is_file())
        self.assertTrue((self.destination / "sub/source.rs").is_file())

    def test_a_shard_corrupted_after_a_passing_check_is_refused(self):
        from evidence_objects import Store, address_of
        from nix_evidence_source import _clean_head
        root, body = self.root.resolve(), b"object"
        shard = Store(root).put({address_of(body): body})[0]
        head = _clean_head(root)[0]
        self.assertEqual(_clean_head(root)[0], head)  # the remembered verdict
        with (root / shard).open("ab") as stream:
            stream.write(b"0" * 64 + b" not its address\n")
        with self.assertRaisesRegex(ValueError, "no tracked or untracked changes"):
            _clean_head(root)

    def test_a_clean_check_runs_one_git_command_however_many_outputs_are_dirty(self):
        from unittest.mock import patch

        import nix_evidence_source
        from claim_passes import pass_ref, write_pass
        from evidence_objects import Store, address_of
        root = self.root.resolve()
        store = Store(root)
        committed = store.put({address_of(b"committed"): b"committed"})[0]
        self.git("add", committed)
        self.git("commit", "-qm", "objects")
        real, calls = subprocess.run, []

        def counted(command, *args, **kwargs):
            calls.append(command[:2])
            return real(command, *args, **kwargs)

        head = nix_evidence_source._clean_head(root)[0]
        for round in range(3):
            for number in range(40):
                body = f"object {round} {number}".encode()
                store.put({address_of(body): body})
            write_pass(root, pass_ref("verification", f"a.rs::t{round}"), {"inputs": [], "round": round})
            calls.clear()
            with patch.object(nix_evidence_source.subprocess, "run", side_effect=counted):
                self.assertEqual(nix_evidence_source._clean_head(root), (head, "sha1"))
            # One `git status`; the committed outputs were read once, by the first check.
            self.assertEqual(calls, [["git", "status"]])
        # A shard whose committed lines are rewritten is refused, though its tail is valid.
        data = (root / committed).read_bytes()
        (root / committed).write_bytes(data.replace(b"committed", b"Committed", 1))
        with self.assertRaisesRegex(ValueError, "no tracked or untracked changes"):
            nix_evidence_source._clean_head(root)

    def test_dirty_or_untracked_source_refuses_without_creating_snapshot(self):
        (self.root / "untracked").write_text("x", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checkout"):
            materialize_committed_source(self.root, self.destination)
        self.assertFalse(self.destination.exists())

    def test_only_exact_run_output_bytes_can_be_allowed(self):
        ledger = self.root / "assurance/verification/records.toml"
        ledger.parent.mkdir(parents=True)
        ledger.write_text("run output", encoding="utf-8")
        allowed = {"assurance/verification/records.toml": hashlib.sha256(ledger.read_bytes()).hexdigest()}
        result = materialize_committed_source(self.root, self.destination, allowed_outputs=allowed)
        verify_committed_snapshot(self.root, self.destination, result["commit"], allowed_outputs=allowed)
        ledger.write_text("other edit", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checkout"):
            verify_committed_snapshot(self.root, self.destination, result["commit"], allowed_outputs=allowed)

    def test_allowlist_cannot_whitelist_arbitrary_source_edits(self):
        path = self.root / "sub/source.rs"
        path.write_text("changed", encoding="utf-8")
        allowed = {"sub/source.rs": hashlib.sha256(path.read_bytes()).hexdigest()}
        with self.assertRaisesRegex(ValueError, "checkout"):
            materialize_committed_source(self.root, self.destination, allowed_outputs=allowed)

    def test_export_substitution_and_omission_cannot_silently_change_snapshot(self):
        (self.root / ".gitattributes").write_text("sub/source.rs export-ignore\n", encoding="utf-8")
        self.git("add", ".gitattributes")
        self.git("commit", "-qm", "ignore from archive")
        with self.assertRaisesRegex(ValueError, "membership"):
            materialize_committed_source(self.root, self.destination)
        self.assertFalse(self.destination.exists())

    def test_symlinked_committed_input_is_refused(self):
        (self.root / "link").symlink_to("sub/source.rs")
        self.git("add", "link")
        self.git("commit", "-qm", "link")
        with self.assertRaisesRegex(ValueError, "unsupported"):
            materialize_committed_source(self.root, self.destination)

    def test_verification_refuses_changed_snapshot_and_checkout(self):
        commit = materialize_committed_source(self.root, self.destination)["commit"]
        verify_committed_snapshot(self.root, self.destination, commit)
        path = self.destination / "sub/source.rs"
        path.write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "differs"):
            verify_committed_snapshot(self.root, self.destination, commit)
        path.write_bytes((self.root / "sub/source.rs").read_bytes())
        (self.destination / "unexpected").mkdir()
        with self.assertRaisesRegex(ValueError, "membership"):
            verify_committed_snapshot(self.root, self.destination, commit)
        (self.destination / "unexpected").rmdir()
        (self.root / "sub/source.rs").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checkout"):
            verify_committed_snapshot(self.root, self.destination, commit)

    def test_import_checks_git_and_nar_before_and_after(self):
        commit = materialize_committed_source(self.root, self.destination)["commit"]
        good_hash = "sha256-" + "A" * 43 + "="
        store = "/nix/store/" + "1" * 32 + "-antecedent-source"
        commands = []

        def fake_run(command, **kwargs):
            commands.append(command)
            return SimpleNamespace(stdout=store if "add-path" in command else good_hash)

        result = import_committed_snapshot(self.root, self.destination, commit, run=fake_run)
        self.assertEqual(result, {"commit": commit, "store_path": store, "nar_hash": good_hash})
        self.assertEqual(sum("hash" in command for command in commands), 3)
        self.assertTrue(all("--offline" in command for command in commands))

    def test_import_refuses_mismatched_store_and_mutated_snapshot(self):
        commit = materialize_committed_source(self.root, self.destination)["commit"]
        store = "/nix/store/" + "1" * 32 + "-antecedent-source"
        calls = 0

        def mismatched(command, **kwargs):
            nonlocal calls
            if "add-path" in command:
                return SimpleNamespace(stdout=store)
            calls += 1
            return SimpleNamespace(stdout="sha256-" + ("B" if calls == 2 else "A") * 43 + "=")

        with self.assertRaisesRegex(ValueError, "differs"):
            import_committed_snapshot(self.root, self.destination, commit, run=mismatched)

        def mutating(command, **kwargs):
            if "add-path" in command:
                (self.destination / "sub/source.rs").write_text("changed", encoding="utf-8")
                return SimpleNamespace(stdout=store)
            return SimpleNamespace(stdout="sha256-" + "A" * 43 + "=")

        with self.assertRaisesRegex(ValueError, "differs"):
            import_committed_snapshot(self.root, self.destination, commit, run=mutating)

    def test_import_rejects_invalid_store_path_and_nar_hash(self):
        commit = materialize_committed_source(self.root, self.destination)["commit"]
        good_hash = "sha256-" + "A" * 43 + "="
        def fake_run(command, **kwargs):
            return SimpleNamespace(stdout="/tmp/untrusted" if "add-path" in command else good_hash)
        with self.assertRaisesRegex(ValueError, "store path"):
            import_committed_snapshot(self.root, self.destination, commit, run=fake_run)
        with self.assertRaisesRegex(ValueError, "NAR hash"):
            import_committed_snapshot(self.root, self.destination, commit,
                                      run=lambda *a, **k: SimpleNamespace(stdout="fake"))

    def test_coverage_maps_only_matching_snapshot_sources(self):
        materialize_committed_source(self.root, self.destination)
        snapshot_file = self.destination / "sub/source.rs"
        checkout_file = self.root / "sub/source.rs"
        coverage = {str(snapshot_file): {3, 7}, "/external/dependency.rs": {2}}
        self.assertEqual(map_coverage_sources(coverage, self.destination, self.root), {str(checkout_file.resolve()): {3, 7}})
        checkout_file.write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "differs"):
            map_coverage_sources(coverage, self.destination, self.root)

    def test_unreadable_external_coverage_path_is_outside_the_snapshot(self):
        materialize_committed_source(self.root, self.destination)
        locked = self.root.parent / f"{self.root.name}-locked"
        locked.mkdir()
        try:
            locked.chmod(0)
            coverage = {str(self.destination / "sub/source.rs"): {3}, str(locked / "out/codegen.rs"): {1}}
            self.assertEqual(map_coverage_sources(coverage, self.destination, self.root),
                             {str((self.root / "sub/source.rs").resolve()): {3}})
        finally:
            locked.chmod(0o700)
            locked.rmdir()

    def test_virtual_coverage_maps_only_verified_snapshot_bytes(self):
        materialize_committed_source(self.root, self.destination)
        target = self.root / "sub/source.rs"
        coverage = {"/antecedent-source/sub/source.rs": {2, 4}}
        self.assertEqual(map_coverage_sources(coverage, self.destination, self.root),
                         {str(target.resolve()): {2, 4}})
        with self.assertRaisesRegex(ValueError, "invalid"):
            map_coverage_sources({"/antecedent-source/../outside.rs": {1}}, self.destination, self.root)
        target.write_text("modified", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "differs"):
            map_coverage_sources(coverage, self.destination, self.root)

    def test_coverage_does_not_follow_source_or_checkout_symlinks(self):
        materialize_committed_source(self.root, self.destination)
        snapshot_file = self.destination / "sub/source.rs"
        checkout_file = self.root / "sub/source.rs"
        checkout_file.unlink()
        checkout_file.symlink_to(snapshot_file)
        with self.assertRaisesRegex(ValueError, "symlink"):
            map_coverage_sources({str(snapshot_file): {1}}, self.destination, self.root)


if __name__ == "__main__":
    unittest.main()
