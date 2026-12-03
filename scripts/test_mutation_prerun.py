"""Mutation pre-run: selection of never-run mutations, sharding, baseline gating, resumption,
restoring a file a killed run left mutated, and the survivors report. No runner executes:
the campaign's apply-and-run step is replaced."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)

import argparse
import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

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
        self.assertEqual(mp.recorded_mutations(RECORDS), {"m_b"})
        self.assertEqual(mp.recorded_mutations({"record": [
            {"evidence": "adversarial", "ran": json.dumps({"detected_by": {"m_a2": ["c2"]}})}]}), {"m_a2"})
        chosen = mp.order(mp.select(CAMPAIGN, RECORDS, "never-run"))
        self.assertEqual([m["id"] for m in chosen], ["m_a1", "m_a2"])
        self.assertEqual(len(mp.select(CAMPAIGN, RECORDS, "all")), 3)
        self.assertEqual([m["id"] for m in mp.select(CAMPAIGN, {}, "never-run", {"m_b"})], ["m_b"])
        with self.assertRaises(SystemExit):
            mp.select(CAMPAIGN, {}, "all", {"no_such"})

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
        results = mp.read_results(self.root / "out/shard-1-of-1/results.jsonl")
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
        mp.cmd_report(self.root, argparse.Namespace(out=Path("out")))
        summary = json.loads((self.root / "out/summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["survivors"], ["m_a2"])
        self.assertEqual(summary["verdicts"], {"detected": 2, "undetected": 1})
        self.assertIn("`m_a2` in `src/a.rs`", (self.root / "out/survivors.md").read_text(encoding="utf-8"))

    def test_a_killed_mutation_is_restored_on_the_next_start(self):
        directory = self.root / "out/shard-1-of-1"
        directory.mkdir(parents=True)
        (directory / "in_flight.orig").write_text("fn a() { x }\n", encoding="utf-8")
        (directory / "in_flight.json").write_text(
            json.dumps({"id": "m_a1", "file": "src/a.rs"}), encoding="utf-8"
        )
        (self.checkout / "src/a.rs").write_text("fn a() { y }\n", encoding="utf-8")
        mp.restore_in_flight(self.checkout, directory)
        self.assertEqual((self.checkout / "src/a.rs").read_text(encoding="utf-8"), "fn a() { x }\n")
        self.assertFalse((directory / "in_flight.json").exists())


if __name__ == "__main__":
    unittest.main()
