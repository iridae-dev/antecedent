#!/usr/bin/env python3
"""Probe sizing, digest comparison and attestation rows.

Pure Python: nothing here builds or runs a replicate.
"""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

# scripts/_paths.py holds the import path of the tooling; find it, then import it.
_assurance_sys.path.insert(
    0,
    str(next(p for p in _assurance_path(__file__).resolve().parents if (p / "scripts" / "_paths.py").is_file()) / "scripts"),
)
import _paths  # noqa: E402, F401


import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import measurement_probe as probe  # noqa: E402
import collect_coverage_records as collector  # noqa: E402

MEASURED = "a" * 40
PROBED = "b" * 40
HEAD = "c" * 40
RECORD_ID = "cov.example"
FINGERPRINT = "f" * 64


def digest(point: int, k: int) -> str:
    return f"{point:02x}{k:030x}"


def probe_table(prefixes=probe.PREFIXES) -> dict:
    return {
        f"p{p}": {str(k): digest(p, k) for k in prefixes} for p in probe.GRID_POINTS
    }


def grid_entry(
    point: int, observed=0.95, replicates=400, boundary=False, role="gated"
) -> dict:
    mcse = math.sqrt(observed * (1 - observed) / replicates)
    return {
        "point": point,
        "n_min": 100 * (point + 1),
        "n_max": 100 * (point + 1),
        "observed": observed,
        "mcse": mcse,
        "replicates": replicates,
        "boundary": boundary,
        "role": role,
    }


def record(**extra) -> dict:
    base = {
        "id": RECORD_ID,
        "nominal": 0.95,
        "measurement_sha": MEASURED,
        "test": "crates/antecedent/tests/example_measurement.rs::example",
        "dgp": "crates/antecedent/tests/example_measurement.rs::dgp",
        "grid": [grid_entry(p) for p in probe.GRID_POINTS],
        "probe": probe_table(),
    }
    return base | extra


def row(**extra) -> dict:
    base = {
        "record_id": RECORD_ID,
        "measurement_sha": MEASURED,
        "sha": PROBED,
        "fingerprint": FINGERPRINT,
        "k": 100,
        "bound": 3 / 100,
        "result": "pass",
    }
    return base | extra


class SizingTests(unittest.TestCase):
    def test_acceptance_floor_is_the_band_then_the_precision_floor(self) -> None:
        mcse400 = math.sqrt(0.95 * 0.05 / 400)
        self.assertAlmostEqual(probe.acceptance_floor(0.95, 400), 0.95 - 3 * mcse400)
        mcse2000 = math.sqrt(0.95 * 0.05 / 2000)
        # From 1000 replicates the 2-MCSE floor is tighter than the 3-MCSE band.
        self.assertAlmostEqual(probe.acceptance_floor(0.95, 2000), 0.95 - 2 * mcse2000)

    def test_margin_is_observed_minus_floor_at_the_worst_point(self) -> None:
        rec = record(
            grid=[grid_entry(0, 0.95), grid_entry(1, 0.94), grid_entry(2, 0.96)]
        )
        floor = probe.acceptance_floor(0.95, 400)
        self.assertAlmostEqual(probe.record_margin(rec), 0.94 - floor)

    def test_boundary_point_margin_is_three_mcse(self) -> None:
        entry = grid_entry(0, 0.80, boundary=True, role="named_boundary")
        rec = record(grid=[entry, grid_entry(1), grid_entry(2)])
        self.assertAlmostEqual(probe.point_margin(rec, entry), 3 * entry["mcse"])

    def test_bounded_k_is_the_smallest_stored_prefix_at_least_three_over_margin(
        self,
    ) -> None:
        rec = record()
        margin = probe.record_margin(rec)
        need = math.ceil(3 / margin)
        self.assertEqual(probe.required_k(rec), need)
        expected = next(k for k in probe.PREFIXES if k >= need)
        self.assertEqual(probe.bounded_k(rec), expected)
        self.assertGreaterEqual(3 / expected, 0)
        self.assertLessEqual(3 / expected, margin)

    def test_bounded_k_uses_a_prefix_stored_at_every_grid_point(self) -> None:
        table = probe_table()
        del table["p1"]["100"]
        rec = record(probe=table)
        self.assertNotIn(100, probe.stored_prefixes(rec))
        self.assertEqual(probe.bounded_k(rec), 320)

    def test_a_margin_beyond_the_longest_prefix_is_owed(self) -> None:
        rec = record(grid=[grid_entry(p, 0.9185) for p in probe.GRID_POINTS])
        self.assertGreater(probe.required_k(rec), probe.PREFIXES[-1])
        self.assertIsNone(probe.bounded_k(rec))

    def test_a_record_at_or_below_its_floor_is_owed(self) -> None:
        rec = record(grid=[grid_entry(p, 0.90) for p in probe.GRID_POINTS])
        self.assertLessEqual(probe.record_margin(rec), 0)
        self.assertIsNone(probe.required_k(rec))
        self.assertIsNone(probe.bounded_k(rec))

    def test_a_record_without_digests_is_owed_without_a_run(self) -> None:
        rec = record()
        del rec["probe"]
        self.assertEqual(probe.stored_prefixes(rec), [])
        for mode in ("quick", "bounded"):
            (item,) = probe.plan([rec], mode)
            self.assertIsNone(item.k)
            self.assertIn("no digests", item.owed_reason)

    def test_an_exact_fixture_is_replayed_at_its_one_comparison(self) -> None:
        rec = record(
            role="exact_fixture",
            fixed_design=True,
            grid=[grid_entry(1, observed=1.0, replicates=1, role="exact_fixture")],
            probe={"p1": {"1": digest(1, 1)}},
        )
        for mode in ("quick", "bounded"):
            (item,) = probe.plan([rec], mode)
            self.assertEqual(item.k, 1)
            self.assertIsNone(item.owed_reason)
        self.assertEqual(probe.attestation_problems([row(k=1, bound=3.0)], [rec]), [])
        self.assertTrue(probe.attestation_problems([row(k=10, bound=0.3)], [rec]))
        ordinary = record()
        self.assertTrue(probe.attestation_problems([row(k=1, bound=3.0)], [ordinary]))

    def test_plan_modes(self) -> None:
        rec = record()
        (quick,) = probe.plan([rec], "quick")
        (bounded,) = probe.plan([rec], "bounded")
        self.assertEqual(quick.k, probe.QUICK_K)
        self.assertEqual(bounded.k, probe.bounded_k(rec))
        hard = record(grid=[grid_entry(p, 0.9185) for p in probe.GRID_POINTS])
        (owed,) = probe.plan([hard], "bounded")
        self.assertIsNone(owed.k)
        self.assertIn("longest stored prefix", owed.owed_reason)


class CompareTests(unittest.TestCase):
    def observed(self, k: int) -> dict:
        return {
            p: {str(j): digest(p, j) for j in probe.PREFIXES if j <= k}
            for p in probe.GRID_POINTS
        }

    def test_identical_digests_match(self) -> None:
        self.assertEqual(probe.compare(record(), self.observed(100), 100), [])

    def test_a_changed_prefix_is_located(self) -> None:
        seen = self.observed(100)
        seen[1]["32"] = "0" * 32
        problems = probe.compare(record(), seen, 100)
        self.assertEqual(problems, ["grid point 1: the first 32 replicates differ"])

    def test_a_late_divergence_shows_only_at_the_long_prefix(self) -> None:
        seen = self.observed(100)
        seen[2]["100"] = "f" * 32
        self.assertEqual(
            probe.compare(record(), seen, 100),
            ["grid point 2: the first 100 replicates differ"],
        )
        # The same run judged at k = 32 cannot see it.
        self.assertEqual(probe.compare(record(), seen, 32), [])

    def test_a_missing_point_or_a_short_run_does_not_match(self) -> None:
        seen = self.observed(100)
        del seen[0]
        self.assertTrue(
            any("grid point 0" in p for p in probe.compare(record(), seen, 100))
        )
        short = self.observed(32)
        problems = probe.compare(record(), short, 100)
        self.assertEqual(len(problems), 3)
        self.assertTrue(all("fewer than 100" in p for p in problems))

    def test_a_prefix_the_record_never_stored_cannot_match(self) -> None:
        self.assertTrue(probe.compare(record(), self.observed(100), 50))


class AttestationTests(unittest.TestCase):
    def test_a_passing_row_of_enough_replicates_covers(self) -> None:
        self.assertTrue(probe.covers(record(), row()))

    def test_rejections(self) -> None:
        rec = record()
        need = probe.bounded_k(rec)
        cases = {
            "mismatch result": row(result="mismatch"),
            "another record": row(record_id="cov.other"),
            "another measurement": row(measurement_sha="d" * 40),
            "too few replicates": row(k=10, bound=0.3) if need > 10 else None,
            "a bound that is not 3/k": row(bound=0.5),
            "a k that was never stored": row(k=50, bound=3 / 50),
            "a boolean bound": row(bound=True),
        }
        for label, candidate in cases.items():
            if candidate is None:
                continue
            with self.subTest(label):
                self.assertFalse(probe.covers(rec, candidate))

    def test_a_record_with_no_stored_digests_is_never_covered(self) -> None:
        rec = record()
        del rec["probe"]
        self.assertFalse(probe.covers(rec, row()))

    def test_problems_flag_malformed_and_orphaned_rows(self) -> None:
        rec = record()
        self.assertEqual(probe.attestation_problems([row()], [rec]), [])
        self.assertTrue(probe.attestation_problems([{"record_id": RECORD_ID}], [rec]))
        self.assertTrue(probe.attestation_problems([row(result="maybe")], [rec]))
        self.assertTrue(probe.attestation_problems([row(k=7, bound=3 / 7)], [rec]))
        self.assertTrue(probe.attestation_problems([row(bound=0.5)], [rec]))
        self.assertTrue(probe.attestation_problems([row(sha="short")], [rec]))
        self.assertTrue(probe.attestation_problems([row(fingerprint="short")], [rec]))
        legacy = row()
        del legacy["fingerprint"]
        self.assertTrue(probe.attestation_problems([legacy], [rec]))
        self.assertTrue(probe.attestation_problems([row(record_id="cov.gone")], [rec]))
        self.assertTrue(
            probe.attestation_problems([row(measurement_sha="e" * 40)], [rec])
        )

    def test_merge_keeps_the_longest_pass_and_a_mismatch_erases_the_rest(self) -> None:
        bounded = row(k=100, bound=0.03)
        quick = row(k=10, bound=0.3)
        self.assertEqual(probe.merge_results([bounded], [quick]), [bounded])
        longer = row(k=320, bound=3 / 320)
        self.assertEqual(probe.merge_results([bounded], [longer]), [longer])
        later = row(sha=HEAD, k=10, bound=0.3)
        self.assertEqual(len(probe.merge_results([bounded], [later])), 2)
        miss = row(sha=HEAD, result="mismatch")
        self.assertEqual(probe.merge_results([bounded, later], [miss]), [miss])
        other = row(record_id="cov.other")
        self.assertIn(other, probe.merge_results([other], [miss]))

    def test_rows_round_trip_through_the_file(self) -> None:
        import tomllib

        rows = [row(), row(record_id="cov.b", k=320, bound=3 / 320, result="mismatch")]
        parsed = tomllib.loads(probe.render_attestations(rows))["attestation"]
        self.assertEqual(
            sorted(parsed, key=lambda r: r["record_id"]),
            sorted(rows, key=lambda r: r["record_id"]),
        )
        mine = [r for r in parsed if r["record_id"] == RECORD_ID]
        self.assertEqual(probe.attestation_problems(mine, [record()]), [])

    def test_pruning_drops_rows_of_replaced_measurements(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "attestations.toml"
            path.write_text(
                probe.render_attestations([row(), row(record_id="cov.b")]),
                encoding="utf-8",
            )
            dropped = probe.prune_attestations([record()], path)
            self.assertEqual(dropped, 1)
            self.assertIn("cov.example", path.read_text(encoding="utf-8"))
            self.assertNotIn("cov.b", path.read_text(encoding="utf-8"))
            self.assertEqual(
                probe.prune_attestations([record(measurement_sha="f" * 40)], path), 1
            )

    def test_log_parsing(self) -> None:
        digests = {"10": digest(1, 10)}
        line = (
            'measurement-record {"id": "cov.example", "grid_point": 1, "prefix_digests": '
            + str(digests).replace("'", '"')
            + "}"
        )
        seen, measured = probe.parse_log(
            f"noise\n{line}\nmeasurement-measured-at {HEAD}\n"
        )
        self.assertEqual(seen, {("cov.example", 1): digests})
        self.assertEqual(measured, HEAD)

    def test_matching_prefix_cannot_attest_another_construction_or_denominator(self):
        old = {"id": "cov.example", "functional": "", "grid": [{"point": 1}]}
        line = "measurement-record " + json.dumps(
            {
                "id": "cov.example",
                "grid_point": 1,
                "functional": "posterior_average",
                "prefix_digests": {"10": "unchanged"},
            }
        )
        extra = 'measurement-design-counts {"id":"cov.example","grid_point":1,"counts":{"interval_counts":{"attempted":10,"returned":9,"covered":8}}}'
        observed, _, problems = probe.probe_output(line + "\n" + extra, [old])
        self.assertEqual(observed["cov.example", 1], {"10": "unchanged"})
        self.assertIn("functional", problems["cov.example", 1])
        self.assertIn("interval_counts", problems["cov.example", 1])

    def test_matching_prefix_cannot_attest_a_record_scored_under_another_owner_unit(self):
        old = {
            "id": "cov.example",
            "grid": [{"point": 1}],
            "result_unit": ["graphless", "family:pointwise"],
        }
        payload = {
            "id": "cov.example",
            "grid_point": 1,
            "prefix_digests": {"10": "unchanged"},
            "result_unit": ["graphless", "family:band"],
        }
        _, _, problems = probe.probe_output(
            "measurement-record " + json.dumps(payload), [old]
        )
        self.assertIn("result_unit", problems["cov.example", 1])
        payload["result_unit"] = ["graphless", "family:pointwise"]
        _, _, problems = probe.probe_output(
            "measurement-record " + json.dumps(payload), [old]
        )
        self.assertEqual(problems, {})


class JudgeTests(unittest.TestCase):
    class Group:
        safe = "suite__test"
        label = "suite: test"

    def run_judge(self, observed_for) -> tuple[list[dict], dict]:
        rec = record()
        (item,) = probe.plan([rec], "bounded")
        tasks = [
            probe.Task(self.Group(), point, item.k, [rec])
            for point in probe.GRID_POINTS
        ]
        results = {
            task.stem: {
                "status": 0,
                "measured_at": HEAD,
                "observed": {(RECORD_ID, task.point): observed_for(task.point, item.k)},
            }
            for task in tasks
        }
        return probe.judge([item], tasks, results, HEAD, {RECORD_ID: FINGERPRINT})

    def test_matching_digests_write_a_covering_pass_row(self) -> None:
        rows, verdicts = self.run_judge(
            lambda p, k: {str(j): digest(p, j) for j in probe.PREFIXES if j <= k}
        )
        (written,) = rows
        self.assertEqual((written["result"], written["sha"]), ("pass", HEAD))
        self.assertEqual(written["fingerprint"], FINGERPRINT)
        self.assertTrue(probe.covers(record(), written))
        self.assertTrue(verdicts[RECORD_ID].startswith("pass"))

    def test_a_mismatch_writes_a_mismatch_row_that_covers_nothing(self) -> None:
        rows, verdicts = self.run_judge(
            lambda p, k: {
                str(j): digest(p, j + (p == 2)) for j in probe.PREFIXES if j <= k
            }
        )
        (written,) = rows
        self.assertEqual(written["result"], "mismatch")
        self.assertFalse(probe.covers(record(), written))
        self.assertTrue(verdicts[RECORD_ID].startswith("flagged (mismatch)"))


class CollectorTests(unittest.TestCase):
    def points(self, table) -> list[dict]:
        return [
            {"grid_point": p, "prefix_digests": table(p)} for p in probe.GRID_POINTS
        ]

    def test_probe_table_keeps_each_points_digests(self) -> None:
        table = collector.probe_table(
            RECORD_ID, self.points(lambda p: {str(k): "ab" * 16 for k in (100, 10)})
        )
        self.assertEqual(sorted(table), ["p0", "p1", "p2"])
        self.assertEqual(list(table["p0"]), ["10", "100"])

    def test_lines_without_digests_leave_the_record_without_a_probe(self) -> None:
        self.assertIsNone(collector.probe_table(RECORD_ID, self.points(lambda p: None)))

    def test_malformed_digests_are_refused(self) -> None:
        for bad in ({"7": "ab" * 16}, {"10": "xyz"}, {}):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                collector.probe_table(RECORD_ID, self.points(lambda p, bad=bad: bad))

    def test_the_probe_is_written_after_the_role_as_a_nested_table(self) -> None:
        text = collector.toml_value(
            "probe",
            {"p0": {"10": "ab" * 16}, "p1": {"10": "cd" * 16}, "p2": {"10": "ef" * 16}},
        )
        import tomllib

        parsed = tomllib.loads(f"probe = {text}")["probe"]
        self.assertEqual(parsed["p1"]["10"], "cd" * 16)
        self.assertIn("probe", collector.OPTIONAL_FIELDS)
        self.assertIn("prefix_digests", collector.POINT_FIELDS)


class UnprobedTests(unittest.TestCase):
    """A record nothing was compared for is unprobed, never a mismatch."""

    class Group:
        safe = "suite__test"
        label = "suite: test"

    def judged(self, tasks_of, observed_for):
        rec = record()
        (item,) = probe.plan([rec], "bounded")
        tasks = tasks_of(rec, item)
        results = {
            task.stem: {
                "status": 0,
                "measured_at": HEAD,
                "observed": {(RECORD_ID, task.point): observed_for(task.point, item.k)},
            }
            for task in tasks
        }
        return item, tasks, results, probe.judge(
            [item], tasks, results, HEAD, {RECORD_ID: FINGERPRINT}
        )

    def all_points(self, rec, item):
        return [probe.Task(self.Group(), point, item.k, [rec]) for point in probe.GRID_POINTS]

    def test_a_record_no_group_measures_is_unprobed(self) -> None:
        _, _, _, (rows, verdicts) = self.judged(lambda rec, item: [], lambda p, k: {})
        self.assertEqual(rows, [])
        self.assertTrue(verdicts[RECORD_ID].startswith("unprobed: no gate group"))

    def test_a_run_short_of_its_prefix_is_unprobed_and_run_longer(self) -> None:
        item, tasks, results, (rows, verdicts) = self.judged(
            self.all_points, lambda p, k: {"10": digest(p, 10)}
        )
        self.assertEqual(rows, [])
        self.assertTrue(verdicts[RECORD_ID].startswith("unprobed: "), verdicts)
        again = probe.short_tasks(tasks, results)
        self.assertEqual(len(again), len(tasks))
        self.assertTrue(all(task.replicates > item.k for task in again))
        self.assertEqual(probe.short_tasks(again, results), [])

    def test_a_short_run_whose_reached_prefix_differs_is_a_mismatch(self) -> None:
        _, _, _, (rows, verdicts) = self.judged(
            self.all_points, lambda p, k: {"10": "changed"}
        )
        self.assertEqual([row["result"] for row in rows], ["mismatch"])
        self.assertIn("first 10 replicates differ", verdicts[RECORD_ID])


class ResumeTests(unittest.TestCase):
    """Which finished runs a later probe keeps."""

    DECISION = '{"id":"example"}'

    class Group:
        safe = "suite__test"
        label = "suite: test"

    def finished(self, directory: Path, **changes) -> probe.Task:
        import hashlib

        task = probe.Task(self.Group(), 1, 100, [record()])
        stem = directory / task.stem
        saved = {
            "status": 0,
            "k": 100,
            "sha": HEAD,
            "decision_context": hashlib.sha256(self.DECISION.encode()).hexdigest(),
            "seconds": 1.0,
        }
        saved.update(changes)
        stem.with_name(stem.name + probe.RESULT_SUFFIX).write_text(json.dumps(saved))
        stem.with_name(stem.name + ".log").write_text(f"measurement-measured-at {HEAD}\n")
        stem.with_name(stem.name + ".coverage.json").write_text("{}")
        return task

    def kept(self, directory: Path, task: probe.Task) -> dict:
        return probe.kept_results([task], directory, HEAD, self.DECISION)

    def test_a_finished_run_of_this_commit_is_kept(self) -> None:
        with tempfile.TemporaryDirectory() as scratch:
            task = self.finished(Path(scratch))
            kept = self.kept(Path(scratch), task)
            self.assertEqual(kept[task.stem]["status"], 0)
            self.assertEqual(kept[task.stem]["measured_at"], HEAD)

    def test_a_failed_run_keeps_its_failure(self) -> None:
        with tempfile.TemporaryDirectory() as scratch:
            task = self.finished(Path(scratch), status=1)
            self.assertEqual(self.kept(Path(scratch), task)[task.stem]["status"], 1)

    def test_another_commit_context_or_a_shorter_run_is_not_kept(self) -> None:
        for change in ({"sha": PROBED}, {"decision_context": "other"}, {"k": 32}):
            with tempfile.TemporaryDirectory() as scratch:
                task = self.finished(Path(scratch), **change)
                self.assertEqual(self.kept(Path(scratch), task), {}, change)

    def test_a_run_stopped_before_its_coverage_is_not_kept(self) -> None:
        with tempfile.TemporaryDirectory() as scratch:
            task = self.finished(Path(scratch))
            (Path(scratch) / f"{task.stem}.coverage.json").unlink()
            self.assertEqual(self.kept(Path(scratch), task), {})

    def test_short_runs_take_one_thread_and_no_run_exceeds_the_cores(self) -> None:
        self.assertEqual(probe.task_threads(1, 10), 1)
        self.assertEqual(probe.task_threads(320, 10), 2)
        self.assertEqual(probe.task_threads(1000, 10), 5)
        self.assertEqual(probe.task_threads(1000, 2), 2)


if __name__ == "__main__":
    unittest.main()


class BindingStructureTests(unittest.TestCase):
    def test_passing_probes_are_bound_in_one_call_without_per_row_publication(
        self,
    ) -> None:
        import ast

        tree = ast.parse(Path(probe.__file__).read_text(encoding="utf-8"))
        functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        main = functions["bind_passes"]
        entry = [
            node.func.id
            for node in ast.walk(functions["main"])
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        ]
        self.assertEqual(entry.count("bind_passes"), 1)
        called = [
            node.func.id
            if isinstance(node.func, ast.Name)
            else getattr(node.func, "attr", "")
            for node in ast.walk(main)
            if isinstance(node, ast.Call)
        ]
        self.assertEqual(called.count("bind_records"), 1)
        self.assertEqual(called.count("RunEvidence"), 1)
        for per_row in (
            "publish_executed",
            "_remember_nix_output",
            "Snapshot",
            "write_index",
        ):
            self.assertNotIn(per_row, called)
        loops = [
            n for n in ast.walk(main) if isinstance(n, (ast.For, ast.comprehension))
        ]
        for loop in loops:
            inner = [c for c in ast.walk(loop) if isinstance(c, ast.Call)]
            names = {getattr(c.func, "id", getattr(c.func, "attr", "")) for c in inner}
            self.assertNotIn("bind_records", names)
