"""Run with python -m unittest discover -s benchmarks/comparative."""

import unittest
from unittest.mock import patch

from run import measure


class RunnerTests(unittest.TestCase):
    def test_published_scaling_tables(self):
        import json
        from pathlib import Path

        from report import render

        root = Path(__file__).parent
        rows = json.loads((root / "scaling.json").read_text())
        specialists = json.loads((root / "specialist.json").read_text())
        sampling = json.loads((root / "sampling.json").read_text())
        table = render(
            json.loads((root / "report.json").read_text()), rows, specialists, sampling
        )
        for case in specialists:
            self.assertIn(f"| {case['case']} |", table)
        self.assertIn("| NUTS |", table)
        self.assertIn("| HMC |", table)
        self.assertEqual(table, (root / "report.md").read_text())
        section = table.split("## Discovery scaling and Kalman results")[1].split(
            "## Timing boundaries"
        )[0]
        self.assertEqual(
            sum(
                line.startswith(
                    ("| PC ", "| FCI ", "| PCMCI ", "| Filter ", "| Smoother ")
                )
                for line in section.splitlines()
            ),
            sum(
                "external" in row.get("ns", {}) and row["check"] == "matched"
                for row in rows
            ),
        )
        self.assertNotIn("Prepared discovery", table)
        self.assertNotIn("Untimed setup observations", table)

    def test_no_unpaired_or_failed_specialist_timings(self):
        from report import specialist_tables

        rows = [
            {"check": "matched", "case": "unpaired", "ns": {"antecedent": [2]}},
            {
                "check": "different",
                "case": "mismatch",
                "ns": {"antecedent": [2], "external": [1]},
            },
        ]
        lines = specialist_tables(rows, [{"matched": False, "method": "rejected"}])
        for name in ("unpaired", "mismatch", "REJECTED"):
            self.assertNotIn(name, "\n".join(lines))
        with self.assertRaisesRegex(ValueError, "four validated pairs"):
            specialist_tables([], [{"matched": True, "runs": []}])

    def test_paired_timing(self):
        order = []
        checks = []

        def factory(n):
            def call(key):
                order.append(key)
                return key

            return (
                lambda: call("a"),
                lambda: call("b"),
                lambda a, b: checks.append(a + b),
            )

        # Two warmups, then A=2 B=8 and B=4 A=2.
        ticks = [0, 1] * 4 + [10, 12, 15, 23, 30, 34, 35, 37]
        with patch("run.time.perf_counter_ns", side_effect=ticks):
            result = measure(factory, 1000, 2)
        self.assertEqual("".join(order), "abbaabba")
        self.assertEqual(checks, ["ab"] * 4)
        self.assertEqual(len(result["pairs_ns"]), 2)
        self.assertEqual(result["median_external_over_antecedent"], 3)

    def test_late_mismatch_rejects_case(self):
        values = iter([1, 1, 1, 2])
        with self.assertRaises(AssertionError):
            measure(
                lambda n: (lambda: 1, lambda: next(values), self.assertEqual), 1000, 2
            )


class ReportTests(unittest.TestCase):
    def test_refuses_wrong_build(self):
        import contextlib
        import io

        import run

        for optimized, flavor in [(False, "development"), (True, "release")]:
            with (
                patch("run._native") as native,
                patch("sys.argv", ["run.py", "--output", "unused.json"]),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as exc,
            ):
                native.__build_optimized__ = optimized
                native.build_flavor.return_value = flavor
                run.main()
            self.assertEqual(exc.exception.code, 2)

    def test_mismatch_suppresses_ratio_and_continues(self):
        import json
        import tempfile
        from pathlib import Path

        import run

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "report.json"
            args = [
                "run.py",
                "--output",
                str(output),
                "--cases",
                "pc",
                "--repeats",
                "2",
            ]
            with (
                patch("run._native") as native,
                patch("sys.argv", args),
                patch(
                    "run.measure",
                    side_effect=[
                        ValueError("mismatch"),
                        {"median_external_over_antecedent": 2, "median_ms": {}},
                    ],
                ),
                patch("builtins.print"),
            ):
                native.__file__ = __file__
                native.__build_optimized__ = True
                native.build_flavor.return_value = "development"
                self.assertEqual(run.main(), 1)
            bad, good = json.loads(output.read_text())["results"]
            self.assertIn("mismatch", bad["error"])
            self.assertNotIn("median_external_over_antecedent", bad)
            self.assertEqual(good["median_external_over_antecedent"], 2)


class RustTests(unittest.TestCase):
    def test_worker_times_and_order(self):
        from contextlib import nullcontext
        from itertools import permutations
        from pathlib import Path

        order = []
        checks = []

        def call(name):
            order.append(name)
            return name

        def factory(n):
            return (
                lambda: call("python"),
                lambda: call("external"),
                lambda a, b: checks.append((a, b)),
                ([],),
            )

        with patch("run.worker", return_value=nullcontext(lambda: (12, call("rust")))):
            row = measure(factory, 1000, 6, case="toy", rust=Path("unused"))
        self.assertEqual(
            order[6:],
            [
                v
                for cycle in permutations(["python", "external", "rust"])
                for v in cycle
            ],
        )
        self.assertEqual(checks, [("python", "external"), ("rust", "external")] * 8)
        self.assertEqual(row["median_ms"]["rust"], 12 / 1e6)
        self.assertTrue(all(p["rust"] == 12 for p in row["pairs_ns"]))

    def test_rust_failure_discards_timings(self):
        from contextlib import nullcontext

        with (
            patch("run.worker", return_value=nullcontext(lambda: (12, 2))),
            self.assertRaises(AssertionError),
        ):
            measure(
                lambda n: (lambda: 1, lambda: 1, self.assertEqual, ([],)),
                1000,
                6,
                case="toy",
                rust=True,
            )


class TableTests(unittest.TestCase):
    def test_paired_factors_show_direction_and_wins(self):
        from report import relative

        row = {
            "pairs_ns": [{"external": 8, "rust": 4, "antecedent": 24}] * 2
            + [{"external": 1, "rust": 3, "antecedent": 1}]
        }
        self.assertEqual(relative(row, "rust"), "2.00× faster (2/3)")
        self.assertEqual(relative(row, "antecedent"), "3.00× slower (0/3)")


class PreparationTests(unittest.TestCase):
    def test_retains_executed_branch(self):
        from types import SimpleNamespace

        from prepared import Retained

        declaration = object()
        snapshot = object()
        initial = SimpleNamespace(study=snapshot)
        rerun = SimpleNamespace(ate=2.0)
        with (
            patch("prepared.ant.prepare", return_value=declaration) as prepare,
            patch(
                "prepared.ant.estimate", side_effect=[initial, rerun, rerun]
            ) as estimate,
            patch("prepared.require_success", side_effect=lambda x: x),
        ):
            call = Retained("ate", {}, query="test")
            self.assertEqual(call(), 2)
            self.assertEqual(call(), 2)
        prepare.assert_called_once()
        self.assertEqual(
            [x.args[0] for x in estimate.call_args_list],
            [declaration, snapshot, snapshot],
        )
        self.assertEqual(set(call.setup_ms), {"declaration", "first_execution"})

    def test_fresh_comparator_setup_is_untimed(self):
        from prepared import Fresh

        clock = [0]

        def make():
            clock[0] += 100
            return execute

        def execute():
            clock[0] += 5
            return 2

        with patch("run.time.perf_counter_ns", side_effect=lambda: clock[0]):
            row = measure(lambda n: (execute, Fresh(make), self.assertEqual), 1000, 2)
        self.assertEqual(row["pairs_ns"], [{"antecedent": 5, "external": 5}] * 2)
        self.assertEqual(clock[0], 440)

    def test_worker_requires_preparation_handshake(self):
        import io
        from pathlib import Path
        from unittest.mock import MagicMock

        from rust_worker import worker

        process = MagicMock()
        process.stdin = io.BytesIO()
        process.stdout = io.BytesIO(b"five-v1 study 123000\n17 1.5\n19\n")
        process.wait.return_value = 0
        with patch("rust_worker.subprocess.Popen") as popen:
            popen.return_value.__enter__.return_value = process
            with worker(Path("unused"), "adjustment", 100, 1, []) as call:
                self.assertEqual(call.setup_ms, 0.123)
                self.assertEqual(call.path_kind, "study")
                self.assertEqual(call(), (17, 1.5))
                self.assertEqual(call(prepared=True), (19, 1.5))
                self.assertEqual(process.stdin.getvalue(), b"HRP")
            process.stdin = io.BytesIO()
            process.stdout = io.BytesIO(b"17 1.5\n")
            with (
                self.assertRaises(RuntimeError),
                worker(Path("unused"), "adjustment", 100, 1, []),
            ):
                self.fail("old executable accepted")


class FiveColumnTests(unittest.TestCase):
    def test_each_path_runs_and_is_checked(self):
        from contextlib import nullcontext

        from prepared import Retained

        def rust(prepared=False):
            return (3 if prepared else 5), 1

        rust.path_kind = "study"
        checks = []
        with (
            patch("prepared.ant.prepare") as prepare,
            patch("prepared.ant.estimate") as estimate,
            patch("prepared.require_success", side_effect=lambda x: x),
            patch("run.worker", return_value=nullcontext(rust)),
        ):
            estimate.return_value.ate = 1
            left = Retained("ate", {})
            row = measure(
                lambda n: (left, lambda: 1, lambda a, b: checks.append((a, b)), ([],)),
                1000,
                3,
                case="adjustment",
                rust=True,
            )
        self.assertEqual(prepare.call_count, 6)
        self.assertEqual(estimate.call_count, 11)
        self.assertEqual(checks, [(1, 1)] * 20)
        self.assertEqual(row["median_ms"]["prepared_rust"], 3e-6)
        self.assertEqual(row["median_ms"]["rust"], 5e-6)
        self.assertIn("prepared_python", row["median_ms"])

    def test_missing_paths_are_explicit(self):
        from report import render

        times = {"external": 1, "antecedent": 2, "rust": 3}
        row = {
            "case": "posterior",
            "rows": 100,
            "external": "scipy",
            "median_ms": times,
            "pairs_ns": [times],
            "rust_path": "operation",
        }
        report = {
            "protocol": "five-v2",
            "results": [row],
            "versions": {"scipy": "1"},
            "platform": "test",
            "python": "3",
            "rustc": "1",
            "checkout": "abc",
            "warmups": 2,
            "repeats": 1,
        }
        table = render(report)
        self.assertIn(
            "| External baseline | Python | Direct Rust | Prepared Python | Prepared Rust |",
            table,
        )
        self.assertIn(
            "| **1.000 ms (1.00×)** ✅ | 2.000 ms (0.50×) | 3.000 ms (0.33×) | — | — |",
            table,
        )
        self.assertEqual(table.count("## 100 rows"), 1)


class BoundOperationTests(unittest.TestCase):
    def test_setup_once_and_every_execution_checked(self):
        from unittest.mock import Mock

        from prepared import Bound

        bind = Mock(return_value=object())
        execute = Mock(return_value=42)
        check = Mock()
        left = Bound(lambda: 42, bind, execute)
        row = measure(lambda n: (left, lambda: 42, check), 1000, 6, case="pc")
        bind.assert_called_once_with()
        self.assertEqual(execute.call_count, 8)
        execute.assert_called_with(bind.return_value)
        self.assertEqual(check.call_count, 16)
        self.assertEqual(set(row["python_setup_ms"]), {"declaration"})
        self.assertIn("prepared_python", row["median_ms"])
