"""The build benchmark driver: critical path, statistics, the threshold rule, anchors, edits."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import _paths  # noqa: F401
from _repo import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "performance"))
import build_bench as bb  # noqa: E402
import rustc_timing_wrapper as wrapper  # noqa: E402


def unit(crate, start, end, deps=(), extra="-aaaaaaaaaaaaaaaa", types=("lib",)):
    return {
        "crate": crate, "types": list(types), "extra": extra, "start": start, "end": end,
        "externs": [
            {"name": d, "path": f"/t/deps/lib{d}-{'b' * 16}.rlib"} for d in deps
        ],
        "status": 0, "manifest_dir": "/repo/x",
    }


def record(workload="w", scenario="s", cache="warm", **fields):
    base = {
        "workload": workload, "scenario": scenario, "cache": cache, "warmup": False,
        "exit_status": 0, "commit": "c1", "toolchain": {"rustc": "r"}, "host": {"m": 1},
        "features": "f", "profile": "p", "jobs": None, "env": {},
        "wall_s": 10.0, "cpu_s": 20.0, "peak_rss_bytes": 100, "rebuilt_count": 5,
        "critical_path_s": 8.0, "top_units": [], "artifacts": {},
    }
    return base | fields


class CriticalPathTest(unittest.TestCase):
    def test_longest_chain_is_not_the_sum_of_overlapping_units(self):
        b = "b" * 16
        log = [
            unit("core", 0, 2, extra=f"-{b}"),
            unit("left", 2, 5, deps=["core"], extra=f"-{b}"),
            unit("right", 2, 3, deps=["core"], extra=f"-{b}"),
            unit("top", 5, 6, deps=["left", "right"], extra=f"-{b}"),
            unit("unrelated", 0, 4, extra=f"-{b}"),
        ]
        seconds, chain = bb.critical_path(log)
        self.assertEqual(seconds, 6.0)
        self.assertEqual(chain, ["core:lib", "left:lib", "top:lib"])

    def test_edges_outside_the_run_are_ignored_and_empty_is_zero(self):
        self.assertEqual(bb.critical_path([]), (0.0, []))
        seconds, chain = bb.critical_path([unit("a", 0, 3, deps=["missing"])])
        self.assertEqual((seconds, chain), (3.0, ["a:lib"]))

    def test_a_dependency_cycle_terminates(self):
        b = "b" * 16
        log = [unit("a", 0, 1, deps=["b"], extra=f"-{b}"), unit("b", 0, 1, deps=["a"], extra=f"-{b}")]
        seconds, _ = bb.critical_path(log)
        self.assertGreater(seconds, 0)


class WrapperParseTest(unittest.TestCase):
    def test_probes_are_not_recorded(self):
        self.assertIsNone(wrapper.parse_invocation(["-vV"]))
        self.assertIsNone(wrapper.parse_invocation(["-", "--crate-name", "___", "--print=file-names"]))

    def test_a_compile_is_described(self):
        args = ["--crate-name", "foo_bar", "--crate-type", "lib", "--crate-type", "rlib", "-C",
                "extra-filename=-0123456789abcdef", "--out-dir", "/t/deps", "--extern",
                "serde=/t/deps/libserde-aaaaaaaaaaaaaaaa.rlib", "--extern", "noprelude:x"]
        info = wrapper.parse_invocation(args)
        self.assertEqual(info["crate"], "foo_bar")
        self.assertEqual(info["types"], ["lib", "rlib"])
        self.assertEqual(info["extra"], "-0123456789abcdef")
        self.assertEqual([e["name"] for e in info["externs"]], ["serde", "x"])
        self.assertEqual(bb.dependency_keys(info), ["serde-aaaaaaaaaaaaaaaa"])


class StatisticsTest(unittest.TestCase):
    def test_median_spread_and_mad(self):
        values = [10.0, 11.0, 12.0, 20.0, 9.0]
        d = bb.describe(values)
        self.assertEqual((d["n"], d["median"], d["min"], d["max"]), (5, 11.0, 9.0, 20.0))
        self.assertAlmostEqual(d["spread"], 11.0 / 11.0)
        self.assertEqual(d["mad"], 1.0)

    def test_maxrss_normalization(self):
        self.assertEqual(bb.normalize_maxrss(4096, "darwin"), 4096)
        self.assertEqual(bb.normalize_maxrss(4096, "linux"), 4096 * 1024)

    def test_summary_excludes_warmups_and_failures(self):
        rows = [record(wall_s=10), record(wall_s=12), record(wall_s=1000, warmup=True),
                record(wall_s=500, exit_status=1)]
        groups = bb.grouped(rows)
        self.assertEqual(bb.summarize_group(groups[("w", "s", "warm", "")])["wall_s"]["n"], 2)
        self.assertIn("wall s", bb.render_summary(groups, markdown=True))

    def test_alternating_runs_are_a_separate_group(self):
        rows = [record(wall_s=10), record(wall_s=11), record(wall_s=30, alternate="rust"),
                record(wall_s=32, alternate="rust")]
        groups = bb.grouped(rows)
        self.assertEqual(sorted(groups), [("w", "s", "warm", ""), ("w", "s", "warm", "rust")])
        self.assertEqual(
            bb.summarize_group(groups[("w", "s", "warm", "rust")])["wall_s"]["median"], 31
        )
        text = bb.render_summary(groups, markdown=False)
        self.assertIn("w/s/warm (after rust)", text)
        self.assertIn("| alternate |", bb.render_summary(groups, markdown=True))

    def test_compare_matches_only_the_same_alternate(self):
        base = [record(alternate="rust", wall_s=10 + i) for i in range(3)]
        head = [record(alternate="", wall_s=10 + i) for i in range(3)]
        self.assertEqual(bb.compare_groups(base, head), [])
        self.assertTrue(bb.compare_groups(base, [record(alternate="rust", wall_s=5)] * 3))

    def test_alternate_needs_the_warm_cache_and_a_known_workload(self):
        import argparse

        config = bb.load_config()
        base = dict(scenario="noop", workload="focused-test", target_dir="/tmp/bb-alt-test",
                    out="/tmp/bb-alt-test.jsonl", jobs=None, allow_disabled=False, repeat=1)
        for cache, alternate in (("cold", "engineering-compile"), ("warm", "no-such-workload")):
            args = argparse.Namespace(cache=cache, alternate=alternate, **base)
            with self.assertRaises(bb.BenchError):
                bb.Session(args, config)

    def test_runs_that_differ_are_not_mixed(self):
        for field, value in (("commit", "c2"), ("toolchain", {"rustc": "x"}), ("host", {"m": 2}),
                             ("features", "g"), ("profile", "q"), ("jobs", 4)):
            with self.assertRaises(bb.BenchError, msg=field):
                bb.grouped([record(), record(**{field: value})])
        self.assertEqual(len(bb.grouped([record(), record(scenario="other", commit="c2")])), 2)


class ThresholdTest(unittest.TestCase):
    def test_floor_of_three_percent(self):
        base, head = [100.0] * 4, [102.0] * 4
        self.assertEqual(bb.meaningful(base, head)[0], "within noise")
        self.assertEqual(bb.meaningful(base, [104.0] * 4)[0], "regression")
        self.assertEqual(bb.meaningful(base, [90.0] * 4)[0], "gain")

    def test_a_noisy_side_raises_the_threshold(self):
        base = [100.0, 100.0, 100.0, 100.0]
        noisy = [80.0, 100.0, 120.0, 100.0]  # spread 40%
        verdict, change, threshold = bb.meaningful(base, noisy)
        self.assertEqual((verdict, change, threshold), ("within noise", 0.0, 0.4))
        self.assertEqual(bb.meaningful(base, [40.0, 60.0, 50.0, 55.0])[0], "gain")

    def test_too_few_runs_is_never_a_verdict(self):
        self.assertEqual(bb.meaningful([100.0, 100.0], [10.0, 10.0])[0], "insufficient runs")

    def test_compare_refuses_other_hosts_and_reports_each_metric(self):
        base = [record(wall_s=10.0 + i * 0.01) for i in range(3)]
        head = [record(wall_s=5.0 + i * 0.01, commit="c2") for i in range(3)]
        rows = bb.compare_groups(base, head)
        wall = next(r for r in rows if r["metric"] == "wall_s")
        self.assertEqual(wall["verdict"], "gain")
        self.assertIn("gain", bb.render_compare(rows))
        with self.assertRaises(bb.BenchError):
            bb.compare_groups(base, [record(host={"m": 9}, commit="c2")] * 3)


class ScenarioConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = bb.load_config()

    def test_declared_workloads_and_scenarios(self):
        for name in ("release-rust", "release-wheel", "focused-test", "engineering-compile",
                     "engineering-extension", "evidence-target"):
            self.assertIn(name, self.config["workloads"])
        for name in ("noop", "facade-body", "numerical-kernel", "native-binding", "codec",
                     "standing-refresh"):
            self.assertIn(name, self.config["scenarios"])

    def test_every_anchor_occurs_once_in_its_real_file(self):
        for name, scenario in self.config["scenarios"].items():
            if "file" not in scenario:
                continue
            text = (REPO_ROOT / scenario["file"]).read_text(encoding="utf-8")
            self.assertEqual(text.count(scenario["anchor"]), 1, name)
            self.assertIn("{n}", scenario["template"], name)
            first, second = bb.apply_edit(text, scenario, 1), bb.apply_edit(text, scenario, 2)
            self.assertNotEqual(first, text, name)
            self.assertNotEqual(first, second, name)

    def test_the_focused_test_suite_exists(self):
        argv = self.config["workloads"]["focused-test"]["argv"]
        suite = argv[argv.index("--test") + 1]
        self.assertTrue((REPO_ROOT / "crates/antecedent/tests" / f"{suite}.rs").exists())


class EditRoundTripTest(unittest.TestCase):
    EDIT = {"file": "a.rs", "mode": "insert_after", "anchor": "fn body() {",
            "template": "let _ = core::hint::black_box({n}u64);"}

    def test_insert_keeps_indentation_and_restores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = "mod m {\n    fn body() {\n        work();\n    }\n}\n"
            (root / "a.rs").write_text(original, encoding="utf-8")
            backup = root / "results.jsonl.edit-backup.json"
            with bb.EditSession(root, self.EDIT, backup) as session:
                patch = session.apply(3)
                edited = (root / "a.rs").read_text(encoding="utf-8")
                self.assertIn("        let _ = core::hint::black_box(3u64);\n        work();", edited)
                self.assertIn("+        let _ = core::hint::black_box(3u64);", patch)
                self.assertTrue(backup.exists())
                session.apply(4)
                self.assertNotIn("3u64", (root / "a.rs").read_text(encoding="utf-8"))
            self.assertEqual((root / "a.rs").read_text(encoding="utf-8"), original)
            self.assertFalse(backup.exists())

    def test_restore_after_an_exception_and_from_the_backup_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = "fn body() {\n}\n"
            (root / "a.rs").write_text(original, encoding="utf-8")
            backup = root / "backup.json"
            with self.assertRaises(RuntimeError):
                with bb.EditSession(root, self.EDIT, backup) as session:
                    session.apply(1)
                    raise RuntimeError("boom")
            self.assertEqual((root / "a.rs").read_text(encoding="utf-8"), original)
            # a crashed run leaves the backup; a second session refuses until it is restored
            backup.write_text(json.dumps({str(root / "a.rs"): original}), encoding="utf-8")
            (root / "a.rs").write_text("damaged", encoding="utf-8")
            with self.assertRaises(bb.BenchError):
                with bb.EditSession(root, self.EDIT, backup):
                    pass
            bb.restore_from_backup(backup)
            self.assertEqual((root / "a.rs").read_text(encoding="utf-8"), original)

    def test_replace_mode_and_ambiguous_anchor(self):
        edit = {"mode": "replace", "anchor": "old\"", "template": "new {n}\""}
        self.assertEqual(bb.apply_edit('x old" y', edit, 2), 'x new 2" y')
        with self.assertRaises(bb.BenchError):
            bb.apply_edit('old" old"', edit, 1)


class InventoryTest(unittest.TestCase):
    members = {"antecedent": "crates/antecedent", "antecedent-io-core": "crates/antecedent-io-core",
               "antecedent-py": "python"}

    def test_a_path_belongs_to_the_member_with_the_longest_directory(self):
        self.assertEqual(bb.owner_of("crates/antecedent/src/lib.rs", self.members), "antecedent")
        self.assertEqual(bb.owner_of("crates/antecedent-io-core/src/a.rs", self.members), "antecedent-io-core")
        self.assertEqual(bb.owner_of("python/src/lib.rs", self.members), "antecedent-py")
        self.assertEqual(bb.owner_of("docs/x.md", self.members), "")

    def test_only_rust_inputs_count_as_a_members_edits(self):
        commits = [{"python/src/lib.rs"}, {"python/antecedent/api.py"}, {"python/Cargo.toml", "README.md"}]
        self.assertEqual(bb.edit_frequency(commits, self.members, "python/src/x.rs"), ("antecedent-py", 2))

    def test_a_data_scenario_counts_the_commits_that_changed_its_file(self):
        data = "crates/antecedent-io-core/data/standing.rs"
        commits = [{data}, {"crates/antecedent-io-core/src/a.rs"}, {data, "x"}]
        self.assertEqual(bb.edit_frequency(commits, self.members, data), (data, 2))

    def test_the_report_names_the_median_runs_path_and_weights_edits(self):
        config = {"scenarios": {"body": {"file": "crates/antecedent/src/lib.rs"}, "noop": {}}}
        runs = [
            record("lane", "body", wall_s=float(w), critical_path=["a:lib", "b:bin"], rebuilt_count=2,
                   unit_seconds=[["b:bin", float(w) - 1], ["a:lib", 1.0]])
            for w in (10, 30, 20)
        ] + [record("lane", "noop", wall_s=1.0, critical_path=[], rebuilt_count=0)]
        text = bb.render_inventory(bb.grouped(runs), config, [{"crates/antecedent/src/lib.rs"}] * 360,
                                   self.members, "2026-01-01")
        self.assertIn("| lane/body/warm | 20.0 | 2 | a:lib 1 > b:bin 19 | b:bin 19, a:lib 1 |", text)
        self.assertIn("| body | antecedent | 360 | lane/body/warm | 20.0 | 2 |", text)
        self.assertNotIn("| noop |", text)


if __name__ == "__main__":
    unittest.main()
