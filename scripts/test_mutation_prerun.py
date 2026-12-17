"""Mutation pre-run: selection of never-run mutations, sharding, baseline gating, resumption,
restoring a file a killed run left mutated, and the survivors report. No runner executes:
the campaign's apply-and-run step is replaced."""


import argparse
import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import _paths  # noqa: F401
import adversarial
import mutation_prerun as mp

CAMPAIGN = {
    "runners": {"rust": {}},
    "cases": [{"id": "c1", "runner": "rust"}, {"id": "c2", "runner": "rust"}],
    "mutations": [
        {"id": "m_b", "file": "src/b.rs", "old": "x", "new": "y", "caught_by": ["c1"]},
        {"id": "m_a2", "file": "src/a.rs", "old": "x", "new": "y", "caught_by": ["c2"]},
        {"id": "m_a1", "file": "src/a.rs", "old": "x", "new": "y", "caught_by": ["c1", "c2"]},
    ],
}
RECORDS = {"record": [
    {"surface": "s", "evidence": "adversarial", "ran": {"cases": ["c1"], "detected_by": {"m_b": ["c1"]}}},
    {"surface": "s", "evidence": "fuzz", "ran": {"targets": ["t"], "detected_by": {"m_a1": []}}},
]}


class SelectionTests(unittest.TestCase):
    def test_never_run_excludes_recorded_detections_only(self):
        self.assertEqual(mp.recorded_mutations(RECORDS, CAMPAIGN), {"m_b"})
        self.assertEqual(mp.recorded_mutations({"record": [
            {"evidence": "adversarial", "ran": json.dumps({"detected_by": {"m_a2": ["c2"]}})}]}, CAMPAIGN), {"m_a2"})
        chosen = mp.order(mp.select(CAMPAIGN, RECORDS, "never-run"))
        self.assertEqual([m["id"] for m in chosen], ["m_a1", "m_a2"])
        self.assertEqual(len(mp.select(CAMPAIGN, RECORDS, "all")), 3)
        self.assertEqual([m["id"] for m in mp.select(CAMPAIGN, {}, "never-run", {"m_b"})], ["m_b"])
        with self.assertRaises(SystemExit):
            mp.select(CAMPAIGN, {}, "all", {"no_such"})

    def test_recorded_detection_requires_every_marked_catcher(self):
        campaign = {**CAMPAIGN, "cases": [
            {"id": "c1", "runner": "rust"},
            {"id": "c2", "runner": "kernel", "assertion": "property"},
        ]}
        mutation = campaign["mutations"][2]
        def records(detected):
            return {"record": [{"evidence": "adversarial", "ran": {
                "detected_by": {"m_a1": detected}}}]}
        self.assertNotIn("m_a1", mp.recorded_mutations(records(["c1"]), campaign))
        self.assertIn("m_a1", mp.recorded_mutations(records(["c2"]), campaign))
        self.assertIn("m_a1", mp.recorded_mutations(records(["c1", "c2"]), campaign))
        for invalid in ([], ["c2", "c2"], ["c2", "unknown"], "c2"):
            self.assertNotIn("m_a1", mp.recorded_mutations(records(invalid), campaign))
        self.assertIn(mutation, mp.select(campaign, records(["c1"]), "never-run"))

    def test_shards_partition(self):
        ids = [f"m{i}" for i in range(50)]
        for count in (1, 2, 4, 7):
            owners = [sum(mp.in_shard(i, (k, count)) for k in range(1, count + 1)) for i in ids]
            self.assertEqual(owners, [1] * len(ids))
        with self.assertRaises(argparse.ArgumentTypeError):
            mp.parse_shard("3/2")

    def test_baseline_problems(self):
        self.assertEqual(mp.baseline_problems({"c1": "passed", "c2": "passed"}, CAMPAIGN["mutations"][2]), [])
        self.assertEqual(mp.baseline_problems({"c1": "failed"}, CAMPAIGN["mutations"][2]),
                         ["c1 failed unmutated", "c2 not run unmutated"])


class RunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.root, self.checkout = base / "root", base / "checkout"
        for tree in (self.root, self.checkout):
            (tree / "src").mkdir(parents=True)
            (tree / "src/a.rs").write_text("fn a() { x }\n", encoding="utf-8")
            (tree / "src/b.rs").write_text("fn b() { x }\n", encoding="utf-8")
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def args(self, **extra):
        return argparse.Namespace(out=Path("out"), shard=(1, 1), checkout=str(self.checkout),
                                  select="all", ids=None, retry=False, **extra)

    def run_cmd(self, verdicts, baseline):
        @contextmanager
        def source(root, checkout):
            yield checkout, "abc123"

        def mutate(root, campaign, mutation):
            self.calls.append(mutation["id"])
            return verdicts[mutation["id"]]

        with patch.object(mp, "load", return_value=(CAMPAIGN, {})), \
             patch.object(adversarial, "load", return_value=CAMPAIGN), \
             patch.object(adversarial, "_git_text", side_effect=lambda root, *args: "abc123" if args[0] == "rev-parse" else ""), \
             patch.object(adversarial, "validate", return_value=[]), \
             patch.object(adversarial, "disposable_source", source), \
             patch.object(adversarial, "run_cases", return_value=baseline), \
             patch.object(adversarial, "_mutate", mutate):
            return mp.cmd_run(self.root, self.args())

    def test_run_records_verdicts_gates_on_baseline_and_resumes(self):
        verdicts = {"m_a1": ("detected", ["c1"]), "m_a2": ("undetected", []), "m_b": ("detected", ["c1"])}
        status = self.run_cmd(verdicts, {"c1": "passed", "c2": "failed"})
        self.assertEqual(status, 0)
        # c2 fails unmutated: m_a1 and m_a2 are unexecuted without being applied.
        self.assertEqual(self.calls, ["m_b"])
        results = mp.verified_results(self.root / "out/shard-1-of-1/results.jsonl", "abc123", CAMPAIGN)
        self.assertEqual({k: v["verdict"] for k, v in results.items()},
                         {"m_a1": "unexecuted", "m_a2": "unexecuted", "m_b": "detected"})
        self.assertIn("c2 failed unmutated", results["m_a2"]["reason"])
        self.calls.clear()
        self.run_cmd(verdicts, {})
        self.assertEqual(self.calls, [])  # everything finished; the baseline is cached by head
        baseline = json.loads((self.root / "out/shard-1-of-1/baseline.json").read_text(encoding="utf-8"))
        self.assertEqual(baseline["head"], "abc123")

    def test_survivor_is_reported(self):
        verdicts = {"m_a1": ("detected", ["c2"]), "m_a2": ("undetected", []), "m_b": ("detected", ["c1"])}
        self.run_cmd(verdicts, {"c1": "passed", "c2": "passed"})
        self.assertEqual(self.calls, ["m_a1", "m_a2", "m_b"])
        with patch.object(adversarial, "load", return_value=CAMPAIGN), \
             patch.object(adversarial, "_git_text", side_effect=lambda root, *args: "abc123" if args[0] == "rev-parse" else ""):
            mp.cmd_report(self.root, argparse.Namespace(out=Path("out")))
        summary = json.loads((self.root / "out/summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["survivors"], ["m_a2"])
        self.assertEqual(summary["verdicts"], {"detected": 2, "undetected": 1})
        self.assertIn("`m_a2` in `src/a.rs`", (self.root / "out/survivors.md").read_text(encoding="utf-8"))

    def test_a_killed_mutation_restores_only_the_expected_bytes(self):
        directory = self.root / "out/shard-1-of-1"
        directory.mkdir(parents=True)
        (directory / "in_flight.orig").write_text("fn a() { x }\n", encoding="utf-8")
        (directory / "in_flight.json").write_text(
            json.dumps({"id": "m_a1", "file": "src/a.rs", "head": "abc123",
                        "checkout": str(self.checkout.resolve())}), encoding="utf-8"
        )
        (self.checkout / "src/a.rs").write_text("fn a() { y }\n", encoding="utf-8")
        def git(root, *args):
            return b"fn a() { x }\n" if args[0] == "show" else b" M src/a.rs\0"
        with patch.object(adversarial, "_git_text", side_effect=lambda root, *args: "abc123" if args[0] == "rev-parse" else ""), \
             patch.object(adversarial.formal_receipts, "git", side_effect=git):
            mp.restore_in_flight(self.root, self.checkout, directory, "abc123", CAMPAIGN)
        self.assertEqual((self.checkout / "src/a.rs").read_text(encoding="utf-8"), "fn a() { x }\n")
        self.assertFalse((directory / "in_flight.json").exists())

    def test_old_commit_and_orphan_results_are_rejected_even_when_finished(self):
        path = self.root / "out/shard-1-of-1/results.jsonl"
        path.parent.mkdir(parents=True)
        row = dict(id="m_b", file="src/b.rs", caught_by=["c1"], verdict="detected",
                   detected_by=["c1"], head="old")
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "stale"):
            mp.verified_results(path, "abc123", CAMPAIGN)
        row.update(id="removed", head="abc123")
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "orphaned"):
            mp.verified_results(path, "abc123", CAMPAIGN)

    def test_invalid_detection_cannot_be_hidden_by_a_later_result(self):
        path = self.root / "results.jsonl"
        row = dict(id="m_b", file="src/b.rs", caught_by=["c1"], verdict="detected",
                   detected_by=["c1"], head="abc123")
        for invalid in ([], ["c2"], ["c1", "c1"]):
            with self.subTest(detected_by=invalid):
                path.write_text(json.dumps(dict(row, detected_by=invalid)) + "\n" + json.dumps(row), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "malformed"):
                    mp.verified_results(path, "abc123", CAMPAIGN)

    def test_completed_result_missing_a_marked_catcher_is_not_reused(self):
        campaign = {**CAMPAIGN, "cases": [
            {"id": "c1", "runner": "rust"},
            {"id": "c2", "runner": "kernel", "assertion": "property"},
        ]}
        path = self.root / "results.jsonl"
        row = dict(id="m_a1", file="src/a.rs", caught_by=["c1", "c2"],
                   verdict="detected", detected_by=["c1"], head="abc123")
        path.write_text(json.dumps(row), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "malformed"):
            mp.verified_results(path, "abc123", campaign)
        row["detected_by"] = ["c2"]
        path.write_text(json.dumps(row), encoding="utf-8")
        self.assertEqual(mp.verified_results(path, "abc123", campaign)["m_a1"], row)
        row.update(verdict="undetected", detected_by=[])
        path.write_text(json.dumps(row), encoding="utf-8")
        self.assertEqual(mp.verified_results(path, "abc123", campaign)["m_a1"], row)

    def test_report_rejects_duplicate_shard_results(self):
        row = dict(id="m_b", file="src/b.rs", caught_by=["c1"], verdict="detected",
                   detected_by=["c1"], head="abc123")
        for shard in (1, 2):
            path = self.root / f"out/shard-{shard}-of-2/results.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(row), encoding="utf-8")
        with patch.object(adversarial, "load", return_value=CAMPAIGN), \
             patch.object(adversarial, "_git_text", side_effect=["abc123", ""]), \
             self.assertRaisesRegex(ValueError, "duplicate mutation"):
            mp.cmd_report(self.root, self.args())

    def test_recovery_refuses_concurrent_edits_and_wrong_checkout(self):
        directory = self.root / "out/shard-1-of-1"
        directory.mkdir(parents=True)
        (directory / "in_flight.orig").write_text("fn a() { x }\n", encoding="utf-8")
        marker = directory / "in_flight.json"
        state = {"id": "m_a1", "file": "src/a.rs", "head": "abc123",
                 "checkout": str(self.checkout.resolve())}
        marker.write_text(json.dumps(state), encoding="utf-8")
        (self.checkout / "src/a.rs").write_text("concurrent change\n", encoding="utf-8")
        def git(root, *args):
            return b"fn a() { x }\n" if args[0] == "show" else b" M src/a.rs\0"
        with patch.object(adversarial, "_git_text", side_effect=lambda root, *args: "abc123" if args[0] == "rev-parse" else ""), \
             patch.object(adversarial.formal_receipts, "git", side_effect=git):
            with self.assertRaisesRegex(ValueError, "unexpected changes"):
                mp.restore_in_flight(self.root, self.checkout, directory, "abc123", CAMPAIGN)
            state["checkout"] = "/wrong"
            marker.write_text(json.dumps(state), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checkout"):
                mp.restore_in_flight(self.root, self.checkout, directory, "abc123", CAMPAIGN)
        self.assertEqual((self.checkout / "src/a.rs").read_text(encoding="utf-8"), "concurrent change\n")

    def test_recovery_refuses_other_dirty_files_and_preserves_mutant(self):
        directory = self.root / "out/shard-1-of-1"
        directory.mkdir(parents=True)
        (directory / "in_flight.orig").write_text("fn a() { x }\n", encoding="utf-8")
        (directory / "in_flight.json").write_text(json.dumps({
            "id": "m_a1", "file": "src/a.rs", "head": "abc123",
            "checkout": str(self.checkout.resolve()),
        }), encoding="utf-8")
        (self.checkout / "src/a.rs").write_text("fn a() { y }\n", encoding="utf-8")
        def git(root, *args):
            return b"fn a() { x }\n" if args[0] == "show" else b" M src/a.rs\0 M src/b.rs\0"
        with patch.object(adversarial, "_git_text", side_effect=lambda root, *args: "abc123" if args[0] == "rev-parse" else ""), \
             patch.object(adversarial.formal_receipts, "git", side_effect=git), \
             self.assertRaisesRegex(ValueError, "unexpected changes"):
            mp.restore_in_flight(self.root, self.checkout, directory, "abc123", CAMPAIGN)
        self.assertEqual((self.checkout / "src/a.rs").read_text(encoding="utf-8"), "fn a() { y }\n")


if __name__ == "__main__":
    unittest.main()
