"""The adversarial campaign check rejects a broken campaign; a surface run reports its outcome."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import contextlib
import copy
import io
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import adversarial
from _repo import REPO_ROOT


class AdversarialCheckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = REPO_ROOT
        cls.campaign = adversarial.load(cls.root)

    def test_the_committed_campaign_is_declared_correctly(self):
        self.assertEqual(adversarial.errors(self.root), [])

    def test_a_broken_campaign_fails(self):
        def kind(c):
            c["cases"][0]["kind"] = "decorative"

        def runner(c):
            c["cases"][0]["runner"] = "no_such_runner"

        def test(c):
            c["cases"][0]["test"] = "no_such_test_anywhere"

        def duplicate(c):
            c["cases"].append(copy.deepcopy(c["cases"][0]))

        def no_mutations(c):
            c["mutations"] = []

        def absent_text(c):
            c["mutations"][0]["old"] = "text that is not in the file at all"

        def unknown_catcher(c):
            c["mutations"][0]["caught_by"] = ["no.such.case"]

        def no_catcher(c):
            c["mutations"][0]["caught_by"] = []

        def no_negative(c):
            c["cases"] = [case for case in c["cases"] if case["kind"] != "invalid"]

        for edit in (kind, runner, test, duplicate, no_mutations, absent_text, unknown_catcher,
                     no_catcher, no_negative):
            with self.subTest(edit.__name__):
                broken = copy.deepcopy(self.campaign)
                edit(broken)
                self.assertTrue(adversarial.validate(self.root, broken))

    def test_a_surface_outcome_records_its_cases_and_detections(self):
        outcomes = {"a": "passed", "b": "passed"}
        results = {"m1": ("detected", ["a"]), "m2": ("undetected", [])}
        self.assertEqual(adversarial.surface_outcome({"a", "b"}, {"m1"}, outcomes, results),
                         {"cases": ["a", "b"], "detected_by": {"m1": ["a"]}})

    def test_a_surface_outcome_fails_on_a_failed_case_or_an_undetected_mutation(self):
        results = {"m1": ("detected", ["a"]), "m2": ("undetected", []), "m3": ("unexecuted", [])}
        self.assertIsNone(adversarial.surface_outcome({"a"}, set(), {"a": "failed"}, results))
        self.assertIsNone(adversarial.surface_outcome({"a"}, set(), {}, results))
        for mutation in ("m2", "m3", "m4"):
            with self.subTest(mutation):
                self.assertIsNone(adversarial.surface_outcome({"a"}, {mutation}, {"a": "passed"}, results))


    def test_selected_cases_run_only_their_tests_in_their_own_binary(self):
        commands = []

        def run_group(root, runner, spec, cases, env=None):
            commands.append(spec["command"])
            return {case["id"]: "passed" for case in cases}

        cases = [case for case in self.campaign["cases"] if case["runner"] in ("rust", "python")]
        rust = next(case for case in cases if case["runner"] == "rust")
        python = next((case for case in cases if case["runner"] == "python"), None)
        only = {rust["id"]} | ({python["id"]} if python else set())
        with mock.patch.object(adversarial, "prepare", return_value=True), \
                mock.patch.object(adversarial, "_run_group", side_effect=run_group):
            adversarial.run_cases(self.root, self.campaign, only)
        stems = [path.stem for path in adversarial._case_files(self.root, "rust", rust["test"])]
        self.assertIn(self.campaign["runners"]["rust"]["command"]
                      + ["--test", stems[0], "--", rust["test"]], commands)
        if python:
            self.assertIn(self.campaign["runners"]["python"]["command"] + ["-k", python["test"]],
                          commands)

def _git(root, *args):
    return subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                           *args], cwd=root, check=True, capture_output=True, text=True).stdout


class CampaignRunTest(unittest.TestCase):
    """`run_campaign` against a small committed repository, with the case runner stubbed: the
    stub reads the source it is handed, so a mutation is detected only where it was applied."""

    ONE, TWO = "alpha\nbeta\n", "gamma\n"

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="adversarial-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.root = self.tmp / "repo"
        self.base = self.tmp / "checkouts"
        files = {
            "crates/one/src/lib.rs": self.ONE,
            "crates/two/src/lib.rs": self.TWO,
            "assurance/adversarial/tests/first.rs": "fn case_a() {}\nfn case_b() {}\n",
            "assurance/adversarial/tests/second.rs": "fn case_c() {}\n",
            f"{adversarial.GENERATED_LEAN}/Funs.lean": "-- generated\n",
            ".gitignore": "/target/\n",
        }
        for name, text in files.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text, encoding="utf-8")
        _git(self.root, "init", "-q")
        _git(self.root, "add", "-A")
        _git(self.root, "commit", "-q", "-m", "fixture")
        self.campaign = {
            "runners": {"rust": {"directory": "assurance/adversarial", "command": ["true"]}},
            "cases": [{"id": "a", "kind": "preserving", "runner": "rust", "test": "case_a"},
                      {"id": "b", "kind": "changing", "runner": "rust", "test": "case_b"},
                      {"id": "c", "kind": "invalid", "runner": "rust", "test": "case_c"}],
            # m3's catching case never notices it: it is planted and goes undetected.
            "mutations": [{"id": "m1", "file": "crates/one/src/lib.rs", "old": "alpha", "new": "x",
                           "caught_by": ["a"]},
                          {"id": "m2", "file": "crates/one/src/lib.rs", "old": "beta", "new": "x",
                           "caught_by": ["b"]},
                          {"id": "m3", "file": "crates/two/src/lib.rs", "old": "gamma", "new": "x",
                           "caught_by": ["c"]}],
        }
        self.calls = []

    def stub_run_cases(self, root, campaign, only=None, env=None, done=None):
        root = Path(root).resolve()
        self.assertTrue(root.is_relative_to(self.base.resolve()), "a case ran outside a worktree")
        self.assertEqual((self.root / "crates/one/src/lib.rs").read_text(encoding="utf-8"), self.ONE,
                         "the source checkout was written")
        self.calls.append((root, frozenset(only), dict(env or {})))
        text = (root / "crates/one/src/lib.rs").read_text(encoding="utf-8")
        watched = {"a": "alpha", "b": "beta"}
        outcomes = {case: "failed" if case in watched and watched[case] not in text else "passed"
                    for case in only}
        if done:
            done(sorted(only))
        return outcomes

    def run_campaign(self, cases, mutations, workers=2, keep=False):
        out = io.StringIO()
        with mock.patch.object(adversarial, "run_cases", self.stub_run_cases), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            result = adversarial.run_campaign(self.root, self.campaign, cases, mutations,
                                              workers=workers, base=self.base, keep=keep,
                                              interval=3600)
        return result, out.getvalue()

    def test_each_case_and_mutation_runs_once_and_never_in_the_source_checkout(self):
        (outcomes, results), printed = self.run_campaign({"a", "b", "c"}, {"m1", "m2", "m3"})
        self.assertEqual(outcomes, {"a": "passed", "b": "passed", "c": "passed"})
        self.assertEqual(results, {"m1": ("detected", ["a"]), "m2": ("detected", ["b"]),
                                   "m3": ("undetected", [])})
        unmutated = sorted(sorted(call[1]) for call in self.calls[:2])
        self.assertEqual(unmutated, [["a", "b"], ["c"]], "the cases run once, by test binary")
        mutated = sorted(sorted(call[1]) for call in self.calls[2:])
        self.assertEqual(mutated, [["a"], ["b"], ["c"]], "each mutation runs exactly once")
        for root, _only, env in self.calls:
            self.assertEqual(env, {"CARGO_TARGET_DIR": str(root / "target"), "CARGO_INCREMENTAL": "1"})
        by_mutation = {next(iter(only)): root for root, only, _ in self.calls[2:]}
        self.assertEqual(by_mutation["a"], by_mutation["b"],
                         "mutations of one crate and test binary run in one worktree")
        self.assertEqual((self.root / "crates/one/src/lib.rs").read_text(encoding="utf-8"), self.ONE)
        self.assertEqual(_git(self.root, "status", "--porcelain", "--untracked-files=all"), "")
        self.assertEqual(list(self.base.iterdir()), [], "the worktrees this run created are removed")
        self.assertIn("cases 3/3, mutations 3/3", printed)

    def test_kept_worktrees_are_reused_at_the_new_commit(self):
        self.run_campaign({"a"}, set(), workers=1, keep=True)
        kept = sorted(self.base.iterdir())
        self.assertEqual(len(kept), 1)
        (self.root / "crates/two/src/lib.rs").write_text("gamma\ndelta\n", encoding="utf-8")
        _git(self.root, "commit", "-q", "-am", "next")
        self.run_campaign({"c"}, set(), workers=1, keep=True)
        self.assertEqual(sorted(self.base.iterdir()), kept)
        self.assertEqual(_git(kept[0], "rev-parse", "HEAD"), _git(self.root, "rev-parse", "HEAD"))
        _git(self.root, "worktree", "remove", "--force", str(kept[0]))

    def test_a_mutation_whose_catching_case_fails_unmutated_is_not_run(self):
        self.ONE = "beta\n"
        (self.root / "crates/one/src/lib.rs").write_text(self.ONE, encoding="utf-8")
        _git(self.root, "commit", "-q", "-am", "no alpha")
        self.campaign["mutations"] = self.campaign["mutations"][1:]
        self.campaign["mutations"][0]["caught_by"] = ["a"]
        (outcomes, results), _ = self.run_campaign({"a"}, {"m2"})
        self.assertEqual(outcomes, {"a": "failed"})
        self.assertEqual(results, {"m2": ("unexecuted", [])})
        self.assertEqual(len(self.calls), 1, "only the unmutated run")

    def test_a_dirty_source_checkout_is_refused(self):
        (self.root / "crates/one/src/lib.rs").write_text("edited\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.run_campaign({"a"}, {"m1"})
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
