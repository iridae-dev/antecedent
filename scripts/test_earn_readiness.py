"""Earn readiness: probe inventory, nextest selection and parsing, resumable shards, pilot sampling
and the stratified cost estimate. No Cargo build runs: nextest is replaced by recorded output."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)

import argparse
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import earn_readiness as er


def selector(package="antecedent", target="--lib", libtest="m::t", **extra):
    args = ["--lib"] if target == "--lib" else ["--test", target]
    return {"package": package, "target_args": args, "libtest": libtest,
            "features": ["development"], "ignored": False, **extra}


PLAN = {"work": [
    {"unit": "matrix:A/B/c/d/e", "lane": "verification", "status": "missing_definition",
     "reason": "missing_independent_assertion", "record": None, "product": None, "selector": None},
    {"unit": "capability:x", "lane": "verification", "status": "runnable", "reason": "evidence_owed",
     "record": "antecedent::lib::m::t", "product": None, "selector": selector()},
    {"unit": "capability:x", "lane": "measurement", "status": "runnable", "reason": "evidence_owed",
     "record": "cov.a", "product": "p", "selector": selector(
         target="x_measurement", libtest="cover_a", ignored=True, group="x_measurement: cover_a", grid=True)},
    {"unit": "capability:x", "lane": "measurement", "status": "runnable", "reason": "evidence_owed",
     "record": "cov.b", "product": "p", "selector": selector(
         target="x_measurement", libtest="cover_a", ignored=True, group="x_measurement: cover_a", grid=True)},
    {"unit": "capability:y", "lane": "measurement", "status": "missing_definition",
     "reason": "unresolved_assay_selector", "record": "cov.c", "product": "q", "selector": None},
]}


def fake_producer(root, test, cache):
    if test.startswith("python/"):
        return None, f"producer {test} is not a Rust test"
    rel, _, name = test.rpartition("::")
    return er.Probe("verification", "antecedent", Path(rel).stem, name, ["development"]), None


class InventoryTests(unittest.TestCase):
    def inventory(self):
        producers = {"matrix:A/B/c/d/e": [("crates/antecedent/tests/matrix_harness_a.rs::shard_a", None),
                                          ("crates/antecedent/tests/matrix_harness_b.rs::shard_b", "an #[ignore] no lane runs"),
                                          ("python/tests/test_x.py::test_y", None)]}
        with patch.object(er, "_producer_probe", fake_producer):
            return er.build_inventory(Path("."), PLAN, producers)

    def test_units_records_and_probes(self):
        inv = self.inventory()
        self.assertEqual(set(inv["units"]), {"verification\tmatrix:A/B/c/d/e", "verification\tcapability:x",
                                             "measurement\tcapability:x", "measurement\tcapability:y"})
        matrix = inv["units"]["verification\tmatrix:A/B/c/d/e"]
        self.assertEqual(matrix["probes"], ["antecedent::matrix_harness_a::shard_a"])
        self.assertTrue(any("#[ignore]" in r for r in matrix["unrunnable"]))
        self.assertTrue(any("not a Rust test" in r for r in matrix["unrunnable"]))
        # Two owed records of one group share one probe.
        self.assertEqual(inv["units"]["measurement\tcapability:x"]["probes"],
                         ["antecedent::x_measurement::cover_a"])
        self.assertEqual(len(inv["records"]), 3)
        self.assertIsNone(inv["records"]["capability:y\tcov.c"]["probe"])
        summary = er.inventory_summary(inv)
        self.assertEqual(summary["measurement_records"], 3)
        self.assertEqual(summary["measurement_groups"], 1)
        self.assertEqual(summary["units_without_runnable_producer"], {"measurement": 1})

    def test_unit_verdicts(self):
        inv = self.inventory()
        units = inv["units"]
        ok = {"status": er.PASS}
        bad = {"status": er.FAIL, "reason": "panicked at x"}
        self.assertEqual(er.unit_verdict(units["verification\tmatrix:A/B/c/d/e"], {})[0], er.PENDING)
        self.assertEqual(er.unit_verdict(units["verification\tmatrix:A/B/c/d/e"],
                                         {"antecedent::matrix_harness_a::shard_a": ok})[0], er.PASS)
        verdict, reason = er.unit_verdict(units["measurement\tcapability:x"],
                                          {"antecedent::x_measurement::cover_a": bad})
        self.assertEqual((verdict, "panicked at x" in reason), (er.FAIL, True))
        y = {**units["measurement\tcapability:y"], "missing": 1}
        self.assertEqual(er.unit_verdict(y, {})[0], er.CANT_START)
        empty = {"unit": "u", "lane": "verification", "probes": [], "unrunnable": ["no producer here"]}
        self.assertEqual(er.unit_verdict(empty, {}), (er.CANT_START, "no producer here"))


class NextestTests(unittest.TestCase):
    PROBES = [
        {"package": "antecedent", "target": "lib", "libtest": "a::b::t1", "features": ["development"]},
        {"package": "antecedent", "target": "x_measurement", "libtest": "cover_a",
         "features": ["development", "measurement-internal"]},
        {"package": "antecedent-stats", "target": "oracle", "libtest": "t.2", "features": []},
    ]

    def test_filterset_is_exact_per_target(self):
        text = er.filterset(self.PROBES)
        self.assertIn("(package(=antecedent) and kind(lib) and test(/^(?:a::b::t1)$/))", text)
        self.assertIn("binary(=x_measurement) and test(/^(?:cover_a)$/)", text)
        self.assertIn(r"test(/^(?:t\.2)$/)", text)
        self.assertEqual(text.count(" or ("), 2)

    def test_command_builds_only_the_needed_targets(self):
        build = er.nextest_command(self.PROBES, profile="earn-dry-run", jobs=8, no_run=True)
        self.assertEqual(build[-1], "--no-run")
        self.assertIn("--lib", build)
        self.assertEqual([build[i + 1] for i, a in enumerate(build) if a == "--test"], ["oracle", "x_measurement"])
        features = build[build.index("--features") + 1].split(",")
        self.assertEqual(features, ["antecedent/development", "antecedent/measurement-internal"])
        run = er.nextest_command(self.PROBES, profile="earn-dry-run", jobs=8)
        # A subset run keeps the whole scope's build arguments and narrows only the filter.
        subset = er.nextest_command(self.PROBES[:1], profile="earn-dry-run", jobs=8, scope=self.PROBES)
        self.assertEqual(subset[:subset.index("--no-fail-fast")], run[:run.index("--no-fail-fast")])
        self.assertNotIn("cover_a", subset[-1])
        for flag in ("--ignore-default-filter", "--no-fail-fast", "-E"):
            self.assertIn(flag, run)
        self.assertEqual(run[run.index("--run-ignored") + 1], "all")

    def test_status_lines(self):
        self.assertEqual(er.parse_status("        PASS [   0.012s] antecedent a::b::t1"),
                         (er.PASS, 0.012, "antecedent", "a::b::t1"))
        self.assertEqual(er.parse_status("        FAIL [  12.500s] (  3/840) antecedent::x_measurement cover_a"),
                         (er.FAIL, 12.5, "antecedent::x_measurement", "cover_a"))
        self.assertEqual(er.parse_status("     TIMEOUT [ 600.001s] antecedent::x slow")[0], er.FAIL)
        self.assertEqual(er.parse_status("     SIGSEGV [   1.000s] antecedent::x crash")[0], er.FAIL)
        self.assertIsNone(er.parse_status("        SLOW [> 60.000s] antecedent::x slow"))
        self.assertIsNone(er.parse_status("    Starting 3 tests across 2 binaries"))
        self.assertIsNone(er.parse_status("thread 'x' panicked at src/lib.rs:1:1:"))

    def test_failure_reason_and_build_error(self):
        lines = ["--- STDERR: antecedent::x cover_a ---\n", "running 1 test\n",
                 "thread 'cover_a' panicked at tests/x.rs:9:5:\n", "boom\n"]
        self.assertIn("panicked at", er.failure_reason(lines))
        self.assertEqual(er.failure_reason([]), "failed with no output")
        self.assertIn("error[E0425]", er.build_error("   Compiling x\nerror[E0425]: cannot find value\n"))


class FakePopen:
    def __init__(self, lines, code):
        self.stdout = io.StringIO("".join(lines))
        self.code = code
        self.pid = 0

    def wait(self):
        return self.code


class ShardRunTests(unittest.TestCase):
    PROBES = NextestTests.PROBES

    def run_once(self, directory, lines, code=100, build_code=0):
        results = directory / "results.jsonl"
        with patch.object(er.subprocess, "run", return_value=argparse.Namespace(
                returncode=build_code, stdout="", stderr="error: could not compile `x`\n")), \
             patch.object(er.subprocess, "Popen", return_value=FakePopen(lines, code)):
            status = er.run_nextest(Path("."), self.PROBES, results=results, log=directory / "log",
                                    profile="earn-dry-run", env={}, jobs=2, lock=[])
        return status, er.read_results(results)

    def test_outcomes_failure_reason_and_missing_tests(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            status, rows = self.run_once(directory, [
                "        PASS [   0.010s] antecedent a::b::t1\n",
                "        FAIL [   2.000s] antecedent::x_measurement cover_a\n",
                "--- STDERR: antecedent::x_measurement cover_a ---\n",
                "thread 'cover_a' panicked at tests/x.rs:1:1:\n",
            ])
            self.assertEqual(status, 0)
            self.assertEqual(rows["antecedent::lib::a::b::t1"]["status"], er.PASS)
            failed = rows["antecedent::x_measurement::cover_a"]
            self.assertEqual((failed["status"], failed["seconds"]), (er.FAIL, 2.0))
            self.assertIn("panicked at", failed["reason"])
            self.assertEqual(rows["antecedent-stats::oracle::t.2"]["status"], er.CANT_START)
            builds = [json.loads(line) for line in (directory / "builds.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(builds[0]["probes"], 3)

    def test_interrupted_run_leaves_unrun_probes_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            status, rows = self.run_once(Path(tmp), ["        PASS [   0.010s] antecedent a::b::t1\n"], code=-15)
            self.assertEqual(status, -15)
            self.assertEqual(set(rows), {"antecedent::lib::a::b::t1"})

    def test_build_failure_is_cant_start_for_every_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            status, rows = self.run_once(Path(tmp), [], build_code=101)
            self.assertEqual(status, 1)
            self.assertEqual({r["status"] for r in rows.values()}, {er.CANT_START})
            self.assertTrue(all("could not compile" in r["reason"] for r in rows.values()))

    def test_dry_run_resumes_and_shards_partition(self):
        probes = {er._key(p): {**p, "lane": "verification", "ignored": False, "group": None, "grid": False}
                  for p in self.PROBES}
        for count in (1, 2, 3, 5):
            owners = [sum(er.in_shard(key, (i, count)) for i in range(1, count + 1)) for key in probes]
            self.assertEqual(owners, [1] * len(probes))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            directory = er.shard_dir(out, (1, 1))
            directory.mkdir(parents=True)
            (directory / "results.jsonl").write_text(
                json.dumps({"probe": "antecedent::lib::a::b::t1", "status": er.PASS}) + "\n"
                + json.dumps({"probe": "antecedent::x_measurement::cover_a", "status": er.FAIL}) + "\n"
                + '{"probe": "torn', encoding="utf-8")
            seen = {}

            def fake_run(root_, todo, **kwargs):
                seen["keys"] = sorted(er._key(p) for p in todo)
                seen["scope"] = len(kwargs["scope"])
                seen["env"] = kwargs["env"]
                return 0

            args = argparse.Namespace(out=out, refresh=False, shard=(1, 1), retry_failed=False,
                                      jobs=2, replicates=4, lock=None)
            with patch.object(er, "load_inventory", return_value={"probes": probes}), \
                 patch.object(er, "run_nextest", fake_run), patch.object(er, "git_changes", return_value=set()):
                self.assertEqual(er.cmd_dry_run(root, args), 0)
                self.assertEqual(seen["keys"], ["antecedent-stats::oracle::t.2"])
                self.assertEqual(seen["scope"], 3)  # the build covers every probe, not the rest only
                self.assertEqual(seen["env"]["ANTECEDENT_MEASUREMENT_SMOKE"], "1")
                self.assertEqual(seen["env"]["ANTECEDENT_MEASUREMENT_NSIM"], "4")
                args.retry_failed = True
                er.cmd_dry_run(root, args)
                self.assertIn("antecedent::x_measurement::cover_a", seen["keys"])

    def test_dry_run_runs_each_probe_at_every_point_the_earn_runs_it_at(self):
        once = {"package": "antecedent", "target": "o_measurement", "libtest": "once", "features": [],
                "lane": "measurement", "ignored": True, "group": "o_measurement: once", "grid": False}
        grid = {**once, "target": "g_measurement", "libtest": "grid", "group": "g_measurement: grid", "grid": True}
        probes = {er._key(p): p for p in (once, grid)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            calls = []

            def fake_run(root_, todo, **kwargs):
                calls.append((kwargs["env"].get("ANTECEDENT_MEASUREMENT_GRID_POINT"), kwargs["tag"],
                              sorted(er._key(p) for p in todo)))
                return 0

            args = argparse.Namespace(out=out, refresh=False, shard=(1, 1), retry_failed=False,
                                      jobs=2, replicates=4, lock=None)
            with patch.object(er, "load_inventory", return_value={"probes": probes}), \
                 patch.object(er, "run_nextest", fake_run), patch.object(er, "git_changes", return_value=set()):
                self.assertEqual(er.cmd_dry_run(root, args), 0)
        # The one-run group leaves the grid point unset (the harness's base point); the grid group
        # runs at 0, 1 and 2, each outcome tagged with its point.
        self.assertEqual(calls, [
            (None, {}, [er._key(once)]),
            ("0", {"point": "0"}, [er._key(grid)]),
            ("1", {"point": "1"}, [er._key(grid)]),
            ("2", {"point": "2"}, [er._key(grid)]),
        ])
        key = er._key(grid)
        outcomes = {f"{key}@0": {"status": er.PASS}, f"{key}@1": {"status": er.PASS}}
        self.assertIsNone(er.probe_outcome(outcomes, key, grid))  # point 2 not run yet
        outcomes[f"{key}@2"] = {"status": er.FAIL, "reason": "panicked at n=4000"}
        worst = er.probe_outcome(outcomes, key, grid)
        self.assertEqual(worst["status"], er.FAIL)
        self.assertIn("grid point 2", worst["reason"])
        self.assertIsNone(er.probe_outcome({f"{key}@0": {"status": er.PASS}}, er._key(once), once))

    def test_a_unit_absent_from_the_publisher_inventory_cannot_start(self):
        plan = {"work": [{**PLAN["work"][2], "publisher_inventory": "absent"}]}
        inventory = er.build_inventory(Path("."), plan, {})
        entry = inventory["units"]["measurement\tcapability:x"]
        self.assertEqual(entry["unpublished"], ["cov.a"])
        self.assertEqual(inventory["records"]["capability:x\tcov.a"]["publisher_inventory"], "absent")
        key = entry["probes"][0]
        passing = {f"{key}@{p}": {"status": er.PASS} for p in "012"}
        verdict, reason = er.unit_verdict(entry, passing, inventory["probes"])
        self.assertEqual(verdict, er.CANT_START)
        self.assertIn("publisher inventory", reason)

    def test_guard_fails_when_a_tracked_file_changes(self):
        with patch.object(er, "git_changes", side_effect=[{"a"}, {"a", "assurance/x.toml"}]):
            self.assertEqual(er.guarded(Path("."), lambda: 0), 3)
        with patch.object(er, "git_changes", side_effect=[{"a"}, {"a"}]):
            self.assertEqual(er.guarded(Path("."), lambda: 0), 0)

    def test_lock_prefix(self):
        with tempfile.NamedTemporaryFile(suffix=".sh") as lock:
            self.assertEqual(er.lock_prefix(lock.name), ["bash", lock.name])
        with patch.dict(er.os.environ, {}, clear=True):
            self.assertEqual(er.lock_prefix(None), [])
        with self.assertRaises(SystemExit):
            er.lock_prefix("/no/such/lock.sh")


class PilotTests(unittest.TestCase):
    def test_sample_is_stratified_seeded_and_covers_every_stratum(self):
        strata = {"verification|matrix|antecedent": [f"v{i}" for i in range(100)],
                  "measurement|capability|antecedent": [f"m{i}" for i in range(50)],
                  "verification|capability|antecedent-design": ["d0"]}
        sample = er.stratified_sample(strata, 0.04, "seed")
        self.assertEqual({s: len(v) for s, v in sample.items()},
                         {"verification|matrix|antecedent": 4, "measurement|capability|antecedent": 2,
                          "verification|capability|antecedent-design": 1})
        self.assertEqual(sample, er.stratified_sample(strata, 0.04, "seed"))
        self.assertNotEqual(sample, er.stratified_sample(strata, 0.04, "other"))

    def test_runs_split_by_grid_point_and_replicates(self):
        probes = [{"lane": "verification", "group": None, "grid": False, "key": "v"},
                  {"lane": "measurement", "group": "g: a", "grid": True, "key": "a"},
                  {"lane": "measurement", "group": "g: b", "grid": False, "key": "b"}]
        with patch("measurement_runner.first_pass_nsim", lambda g, p, a, **k: 2000 if p == 1 else k["first"]):
            runs = er.pilot_runs(probes, {"g: a": object(), "g: b": object()}, None, 400, 2000)
        self.assertEqual({k: [p["key"] for p in v] for k, v in runs.items()},
                         {(None, None): ["v"], ("0", 400): ["a"], ("1", 2000): ["a"],
                          ("2", 400): ["a"], ("base", 400): ["b"]})

    def test_stratified_total_and_band(self):
        exact = er.stratified_total({"a": 2, "b": 3}, {"a": [1.0, 3.0], "b": [5.0, 5.0, 5.0]})
        self.assertAlmostEqual(exact["total"], 19.0)
        self.assertAlmostEqual(exact["high"], 19.0)  # every task timed: no sampling error
        sampled = er.stratified_total({"a": 100, "b": 10}, {"a": [1.0, 3.0], "b": [4.0]})
        self.assertAlmostEqual(sampled["total"], 240.0)
        self.assertLess(sampled["low"], 240.0)
        self.assertGreater(sampled["high"], 240.0)
        self.assertGreaterEqual(sampled["low"], 8.0)
        unseen = er.stratified_total({"a": 10, "c": 5}, {"a": [2.0, 2.0]})
        self.assertAlmostEqual(unseen["total"], 30.0)
        self.assertEqual(unseen["unobserved_tasks"], 5)

    def test_lpt_packs_longest_first(self):
        bins = er.lpt({"a": 10.0, "b": 6.0, "c": 5.0, "d": 4.0, "e": 1.0}, 2)
        self.assertEqual(sorted(b["seconds"] for b in bins), [12.0, 14.0])
        self.assertEqual(sum(len(b["tasks"]) for b in bins), 5)

    def test_task_costs_sum_points_and_add_recheck(self):
        inventory = {"probes": {
            "p::m::t": {"lane": "measurement", "target": "m", "group": "m: t", "grid": True},
            "p::lib::v": {"lane": "verification", "target": "lib", "group": None, "grid": False}}}
        timings = [{"probe": "p::m::t", "point": "0", "status": er.PASS, "seconds": 10.0},
                   {"probe": "p::m::t", "point": "1", "status": er.PASS, "seconds": 20.0},
                   {"probe": "p::m::t", "point": "2", "status": er.FAIL, "seconds": 30.0},
                   {"probe": "p::lib::v", "point": None, "status": er.PASS, "seconds": 2.0},
                   {"probe": "p::lib::v", "point": None, "status": er.CANT_START}]
        costs, per_point = er.task_costs(inventory, timings, {"m": 0.5}, 4.0)
        self.assertAlmostEqual(costs["p::m::t"], 60.0 + 60.0 * 0.5 * 4.0)
        self.assertAlmostEqual(costs["p::lib::v"], 2.0)
        self.assertEqual(per_point["p::m::t"], {"0": 10.0, "1": 20.0, "2": 30.0})


if __name__ == "__main__":
    unittest.main()
