#!/usr/bin/env python3
"""Replay comparison and carry planning on fixture data.

Pure Python: nothing here builds or runs a replicate.
"""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = (
    _assurance_here.parents[2]
    if _assurance_here.parent.name in {"measurement", "verification", "identity"}
    else _assurance_here.parents[1]
)
for _assurance_rel in (
    "scripts",
    "assurance",
    "assurance/measurement",
    "assurance/verification",
    "assurance/identity",
):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import copy
import math
import unittest

import measurement_probe as probe
import measurement_replay as replay

EARN = "a" * 40
TIP = "c" * 40
GROUP = {
    "index": 7,
    "label": "h: fn",
    "safe": "h:_fn".replace(":", "_"),
    "grid": True,
    "build_target": ["pkg", "test", "tgt"],
}


def digest(point: int, k: int) -> str:
    return f"{point:02x}{k:030x}"


def record(rid="cov.a", observed=0.95, replicates=400, role="gated", prefixes=probe.PREFIXES):
    mcse = math.sqrt(observed * (1 - observed) / replicates)
    return {
        "id": rid,
        "nominal": 0.9,
        "measurement_sha": EARN,
        "test": "t.rs::fn",
        "result_unit": ["capability", "route.x"],
        "role": role,
        "grid": [
            {
                "point": p,
                "observed": observed,
                "mcse": mcse,
                "replicates": replicates,
                "boundary": False,
                "role": role,
            }
            for p in probe.GRID_POINTS
        ],
        "probe": {
            f"p{p}": {str(k): digest(p, k) for k in prefixes} for p in probe.GRID_POINTS
        },
    }


def observed(rec, k, flip=None):
    out = {}
    for p in probe.GRID_POINTS:
        digests = {str(q): digest(p, q) for q in (1, *probe.PREFIXES) if q <= k}
        if flip == (p, 32):
            digests = {q: ("x" * 32 if q != "10" else d) for q, d in digests.items()}
        out[p] = digests
    return out


def run_file(rec, k, status=0, measured=TIP, flip=None, repeat=None, problems=None):
    points = {}
    for p, digests in observed(rec, k, flip).items():
        points[str(p)] = {
            "status": status,
            "measured_at": measured,
            "observed": {rec["id"]: digests},
            "construction_problems": {rec["id"]: problems} if problems else {},
        }
        if repeat is not None:
            points[str(p)]["repeat_identical"] = repeat
    return {"schema": replay.SCHEMA, "sha": TIP, "group": GROUP["label"], "points": points}


def plan_for(records, refused=None, **kw):
    matches = {r["id"]: [GROUP] for r in records}
    return replay.build_plan(records, matches, refused or {}, **kw)


class ReplayKTest(unittest.TestCase):
    def test_rounds_up_to_the_shortest_stored_prefix(self):
        self.assertEqual(replay.replay_k(record(), 1), (10, None))
        self.assertEqual(replay.replay_k(record(), 11), (32, None))

    def test_no_prefix_long_enough(self):
        k, why = replay.replay_k(record(), 5000)
        self.assertIsNone(k)
        self.assertIn("5000", why)

    def test_no_stored_digests(self):
        rec = record()
        del rec["probe"]
        self.assertIsNone(replay.replay_k(rec)[0])

    def test_exact_fixture_replays_its_one_comparison(self):
        rec = record(role="exact_fixture", prefixes=(1,))
        self.assertEqual(replay.replay_k(rec, 1), (1, None))

    def test_bounded_uses_the_margin(self):
        rec = record(observed=0.99)
        k, _ = replay.replay_k(rec, bounded=True)
        self.assertEqual(k, probe.bounded_k(rec))
        thin = record(observed=0.8555)
        self.assertIsNone(replay.replay_k(thin, bounded=True)[0])


class PlanTest(unittest.TestCase):
    def test_refusals_and_tasks(self):
        a, b, c = record("cov.a"), record("cov.b"), record("cov.c")
        plan = replay.build_plan(
            [a, b, c],
            {"cov.a": [GROUP], "cov.b": [GROUP]},
            {"cov.b": "earned on another platform"},
        )
        self.assertEqual(plan["records"]["cov.a"]["k"], 10)
        self.assertEqual(plan["records"]["cov.b"]["refused"], "earned on another platform")
        self.assertIn("no measurement group", plan["records"]["cov.c"]["refused"])
        self.assertEqual([t["point"] for t in plan["tasks"]], [0, 1, 2])

    def test_a_task_runs_at_its_longest_record(self):
        a, b = record("cov.a"), record("cov.b")
        plan = replay.build_plan(
            [a, b], {"cov.a": [GROUP], "cov.b": [GROUP]}, {}, replicates=1
        )
        plan["records"]["cov.b"]["k"] = 100
        self.assertTrue(all(t["k"] == 10 for t in plan["tasks"]))
        again = replay.build_plan([a, b], {"cov.a": [GROUP], "cov.b": [GROUP]}, {}, replicates=40)
        self.assertTrue(all(t["k"] == 100 for t in again["tasks"]))

    def test_earn_spans_count_distinct_commits(self):
        rows = [{"measurement_sha": "a"}, {"measurement_sha": "b"}, {"measurement_sha": "a"}]
        self.assertEqual(replay.earn_spans(rows), {"a": 2, "b": 1})

    def test_shards_partition_every_task_once_and_balance(self):
        tasks = [
            {"group_index": i, "point": 0, "seconds": s}
            for i, s in enumerate([100, 90, 10, 10, 10, 10, 5, 5])
        ]
        parts = replay.split_shards(tasks, 3)
        self.assertEqual(sorted(t["group_index"] for p in parts for t in p), list(range(8)))
        loads = [sum(t["seconds"] for t in p) for p in parts]
        self.assertLessEqual(max(loads) - min(loads), 100)
        self.assertEqual(parts, replay.split_shards(tasks, 3))

    def test_parse_shard(self):
        self.assertEqual(replay.parse_shard("2/5"), (2, 5))
        self.assertEqual(replay.parse_shard(None), (1, 1))
        with self.assertRaises(SystemExit):
            replay.parse_shard("6/5")

    def test_estimate_uses_timings_then_the_default(self):
        plan = plan_for([record()])
        label = "h: fn [grid point 0]"
        summary = replay.plan_summary(plan, 8, {label: 400.0}, shards=2)
        self.assertEqual(summary["estimate"]["tasks"], 3)
        self.assertEqual(summary["estimate"]["timed_tasks"], 1)
        self.assertEqual(summary["builds_at_earn_commits"], 0)
        self.assertEqual(summary["builds_at_tip"], 1)
        self.assertEqual(len(summary["shard_wall_seconds"]), 2)
        self.assertIn("estimated replay", replay.describe_plan(summary))


class CompareTest(unittest.TestCase):
    def compare(self, rec, run, refused=None):
        plan = plan_for([rec], refused)
        runs = {GROUP["label"]: run} if run else {}
        return replay.compare_plan(plan, [rec], runs, TIP)["records"][0]

    def test_identical(self):
        rec = record()
        row = self.compare(rec, run_file(rec, 10))
        self.assertEqual(row["verdict"], replay.IDENTICAL)
        self.assertEqual(row["owner"], "capability:route.x")
        self.assertEqual(row["earn"], EARN)

    def test_differs_names_group_point_and_prefix(self):
        rec = record()
        plan = plan_for([rec], replicates=11)
        run = run_file(rec, 32, flip=(1, 32))
        out = replay.compare_plan(plan, [rec], {GROUP["label"]: run}, TIP)
        row = out["records"][0]
        self.assertEqual(row["verdict"], replay.DIFFERS)
        self.assertIn("grid point 1", row["first_difference"])
        self.assertIn("first 32", row["first_difference"])
        self.assertEqual(out["counts"][replay.DIFFERS], 1)
        owed = replay.owed_lines(out)
        self.assertEqual(len(owed), 2)
        self.assertTrue(owed[1].startswith("h: fn\tcapability:route.x\tcov.a\tdiffers"))

    def test_construction_difference_is_a_difference(self):
        rec = record()
        row = self.compare(rec, run_file(rec, 10, problems="grid point 0: measurement differs in estimator"))
        self.assertEqual(row["verdict"], replay.DIFFERS)
        self.assertIn("estimator", row["first_difference"])

    def test_missing_without_a_run(self):
        rec = record()
        self.assertEqual(self.compare(rec, None)["verdict"], replay.MISSING)

    def test_partial_run_is_missing(self):
        rec = record()
        run = run_file(rec, 10)
        del run["points"]["2"]
        self.assertEqual(self.compare(rec, run)["verdict"], replay.MISSING)

    def test_refused(self):
        rec = record()
        row = self.compare(rec, None, refused={rec["id"]: "earned on another platform"})
        self.assertEqual(row["verdict"], replay.REFUSED)
        self.assertIn("another platform", row["detail"])

    def test_failed_or_foreign_commit_runs_are_refused(self):
        rec = record()
        self.assertEqual(self.compare(rec, run_file(rec, 10, status=1))["verdict"], replay.REFUSED)
        self.assertEqual(self.compare(rec, run_file(rec, 10, measured="d" * 40))["verdict"], replay.REFUSED)

    def test_nondeterministic_replicates_are_refused(self):
        rec = record()
        row = self.compare(rec, run_file(rec, 10, repeat=False))
        self.assertEqual(row["verdict"], replay.REFUSED)
        self.assertIn("not deterministic", row["detail"])
        self.assertEqual(self.compare(rec, run_file(rec, 10, repeat=True))["verdict"], replay.IDENTICAL)

    def test_run_file_data_flags_a_repeat_that_differs(self):
        result = {
            "status": 0,
            "measured_at": TIP,
            "observed": {("cov.a", 0): {"10": "aa"}},
            "construction_problems": {},
        }
        other = copy.deepcopy(result)
        other["observed"][("cov.a", 0)]["10"] = "bb"
        same = replay.run_file_data(TIP, {"label": "g"}, {0: result}, {}, {0: copy.deepcopy(result)})
        diff = replay.run_file_data(TIP, {"label": "g"}, {0: result}, {}, {0: other})
        self.assertTrue(same["points"]["0"]["repeat_identical"])
        self.assertFalse(diff["points"]["0"]["repeat_identical"])
        self.assertEqual(same["points"]["0"]["observed"], {"cov.a": {"10": "aa"}})

    def test_comparison_digest_tracks_content(self):
        rec = record()
        plan = plan_for([rec])
        one = replay.compare_plan(plan, [rec], {GROUP["label"]: run_file(rec, 10)}, TIP)
        two = replay.compare_plan(plan, [rec], {}, TIP)
        self.assertEqual(replay.comparison_digest(one), replay.comparison_digest(copy.deepcopy(one)))
        self.assertNotEqual(replay.comparison_digest(one), replay.comparison_digest(two))


class CarryTest(unittest.TestCase):
    def test_split_by_whether_the_replay_covers_the_bound(self):
        wide = record("cov.wide", observed=0.99)  # margin 0.09 -> needs 34 -> prefix 100
        thin = record("cov.thin", observed=0.95)  # margin 0.05 -> needs 60 -> prefix 100
        exact = record("cov.exact", role="exact_fixture", prefixes=(1,))
        plan = replay.build_plan(
            [wide, thin, exact],
            {r["id"]: [GROUP] for r in (wide, thin, exact)},
            {},
            replicates=1,
        )
        runs = {
            GROUP["label"]: {
                "schema": replay.SCHEMA,
                "sha": TIP,
                "group": GROUP["label"],
                "points": {},
            }
        }
        for rec in (wide, thin, exact):
            data = run_file(rec, plan["records"][rec["id"]]["k"])
            for point, entry in data["points"].items():
                runs[GROUP["label"]]["points"].setdefault(point, {**entry, "observed": {}, "construction_problems": {}})
                runs[GROUP["label"]]["points"][point]["observed"][rec["id"]] = entry["observed"][rec["id"]]
        comparison = replay.compare_plan(plan, [wide, thin, exact], runs, TIP)
        self.assertEqual(comparison["counts"][replay.IDENTICAL], 3)
        attest, judge = replay.carry_plan(comparison, [wide, thin, exact])
        self.assertEqual([r["id"] for r in attest], ["cov.exact"])
        self.assertEqual(sorted(r["id"] for r in judge), ["cov.thin", "cov.wide"])

    def test_bounded_replay_is_an_attestation(self):
        rec = record(observed=0.99)
        plan = plan_for([rec], bounded=True)
        comparison = replay.compare_plan(plan, [rec], {GROUP["label"]: run_file(rec, plan["records"]["cov.a"]["k"])}, TIP)
        attest, judge = replay.carry_plan(comparison, [rec])
        self.assertEqual((len(attest), len(judge)), (1, 0))

    def test_only_identical_records_carry(self):
        rec = record()
        comparison = replay.compare_plan(plan_for([rec]), [rec], {}, TIP)
        self.assertEqual(replay.carry_plan(comparison, [rec]), ([], []))

    def test_reason_cites_the_comparison_and_the_span(self):
        rec = record()
        comparison = replay.compare_plan(plan_for([rec]), [rec], {GROUP["label"]: run_file(rec, 10)}, TIP)
        digest = replay.comparison_digest(comparison)
        text = replay.carry_reason(comparison["records"][0], digest, TIP)
        for needle in (EARN, TIP, digest, "first 10 replicates", "h: fn"):
            self.assertIn(needle, text)


if __name__ == "__main__":
    unittest.main()
