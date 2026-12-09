"""The measurement runner: the group table, first-pass replicates, test arguments and one
(group, grid point) measurement with its recheck."""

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


import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import measurement_runner as cr
from _repo import REPO_ROOT
from measurement_case_audit import declaration_problem


def group(
    tests=("one",),
    grid=True,
    ignored=True,
    label="suite: one",
    target="suite",
    whole=False,
):
    return cr.GroupSpec(1, label, "antecedent", target, (), tests, ignored, grid, whole)


class TableTests(unittest.TestCase):
    def test_audited_declarations_require_every_exact_tally(self):
        first = ("matrix:one", "band", "cov.one")
        second = ("matrix:one", "point", "cov.two")
        declared = replace(group(), assays=(first, second))
        completed = {
            "assay_declarations": [list(first), list(second)],
            "rows": [{}, {}],
        }
        self.assertIsNone(declaration_problem(declared, completed))
        self.assertIn(
            "Missing",
            declaration_problem(
                declared,
                completed | {"assay_declarations": [list(first)]},
            ),
        )
        self.assertIn(
            "emitted tallies 3 of 2",
            declaration_problem(
                declared,
                completed | {"rows": [{}, {}, {}]},
            ),
        )

    def test_declared_product_and_interval_match_key_are_independent(self):
        source = "crates/antecedent/tests/suite.rs"
        declared = replace(
            group(), source=source, assays=(("capability:scheme", "band", "cov.one"),)
        )
        row = {
            "id": "cov.one",
            "test": f"{source}::one",
            "result_unit": ["capability", "scheme"],
            "functional": "fixed_reference.v1",
            "assay_product": "band",
            "grid_point": 1,
            "replicates": 2,
            "bound_replicates": 2,
        }

        def problem(receipt):
            return cr.source_assay_problem(
                declared, f"measurement-record {json.dumps(receipt)}", 1
            )

        self.assertIsNone(problem(row))
        self.assertIn("differs", problem(row | {"assay_product": "sibling"}))
        self.assertIn(
            "differs", problem(row | {"result_unit": ["capability", "other"]})
        )
        self.assertIn("invalid assay_product", problem(row | {"assay_product": " "}))

    def test_frozen_build_targets_cover_both_phases_and_preserve_default_selection(
        self,
    ):
        a, b, c = [group(label=name, target=name) for name in ("a", "b", "c")]
        groups = [a, b, c]
        first, second = [cr.Task(a, 1)], [cr.Task(b, 0)]
        planned = '["b", "a"]'
        for tasks in (first, second, first + second):
            self.assertEqual(
                cr.build_target_selection(groups, tasks, planned),
                [a.build_target, b.build_target],
            )
        self.assertEqual(
            cr.build_target_selection(groups, first, None), [a.build_target]
        )
        self.assertEqual(
            cr.build_target_selection(groups, first + second, None),
            [a.build_target, b.build_target],
        )
        with patch.dict(
            cr.os.environ, {"ANTECEDENT_MEASUREMENT_BUILD_GROUPS": planned}
        ):
            self.assertEqual(
                cr.build_target_selection(groups, first, None),
                [a.build_target, b.build_target],
            )
        for invalid in ('["a"]', '["absent"]', '"a"', "[2]"):
            with self.assertRaises(ValueError):
                cr.build_target_selection(groups, first + second, invalid)

    def test_the_table_lists_every_gate_group_in_order(self):
        from measurement_family import MANIFEST_PATH

        groups = cr.load_groups(REPO_ROOT)
        frozen = json.loads((REPO_ROOT / MANIFEST_PATH).read_text(encoding="utf-8"))[
            "groups"
        ]
        scheduled = [
            {"index": g.index, "label": g.label, "grid": g.grid} for g in groups
        ]
        self.assertEqual(
            scheduled,
            [row for row in frozen if row["label"] != f"reserved slot {row['index']}"],
        )
        self.assertEqual(len({g.label for g in groups}), len(groups))
        self.assertTrue(all(g.tests for g in groups))


class FirstPassTests(unittest.TestCase):
    acceptance = cr.Acceptance(
        frozenset({"bound", "grid", "point"}),
        frozenset({"grid"}),
        frozenset({("point", 2)}),
    )

    def nsim(self, test, point, **kw):
        return cr.first_pass_nsim(
            group(label=f"suite: {test}"),
            point,
            self.acceptance,
            first=400,
            acceptance_nsim=2000,
            smoke=kw.get("smoke", False),
            parent_protocol=kw.get("parent", "2"),
        )

    def test_bound_tests_run_the_acceptance_count_at_their_bound_points(self):
        self.assertEqual(self.nsim("plain", 1), 400)
        self.assertEqual(self.nsim("bound", 1), 2000)
        self.assertEqual(self.nsim("bound", 0), 400)  # only the base point is bound
        self.assertEqual(self.nsim("grid", 0), 2000)  # bound at all three sizes
        self.assertEqual(self.nsim("point", 2), 2000)  # an explicit non-base binding
        self.assertEqual(self.nsim("point", 0), 400)
        self.assertEqual(self.nsim("bound", 1, smoke=True), 400)

    def test_a_fixed_budget_target_runs_its_budget_at_every_point(self):
        fixed = group(
            label="adaptive_whole_procedure_measurement: case",
            target="adaptive_whole_procedure_measurement",
        )
        nsim = lambda point, smoke=False: cr.first_pass_nsim(  # noqa: E731
            fixed, point, self.acceptance, first=400, acceptance_nsim=2000, smoke=smoke
        )
        self.assertEqual([nsim(p) for p in (0, 1, 2)], [2000, 2000, 2000])
        self.assertEqual(nsim(0, smoke=True), 400)


class ArgumentTests(unittest.TestCase):
    def test_arguments_are_those_cargo_passed_to_libtest(self):
        self.assertEqual(
            cr.libtest_args(group()),
            ["one", "--exact", "--ignored", "--nocapture", "--test-threads", "1"],
        )
        self.assertEqual(
            cr.libtest_args(group(tests=None)),
            ["--ignored", "--nocapture", "--test-threads", "1"],
        )
        self.assertEqual(
            cr.libtest_args(group(tests=None), ["a", "b"])[:3], ["a", "b", "--exact"]
        )
        self.assertNotIn("--ignored", cr.libtest_args(group(ignored=False)))


class MeasureFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def spec(self, g, **kw):
        from dataclasses import asdict

        return {
            "group": asdict(g),
            "point": 1,
            "stem": str(self.dir / "suite_one.p1"),
            "binary": "/bin/test",
            "cwd": str(self.dir),
            "env": {"PATH": "/bin"},
            "tools": {},
            "first_nsim": 400,
            "recheck_nsim": 2000,
            "smoke": False,
            "sha": "a" * 40,
            "decision_context": "{}",
            **kw,
        }


class MeasureTests(MeasureFixture):
    def test_explicit_multitest_group_rechecks_only_the_test_that_asked(self):
        outputs = iter(
            [
                "measurement-recheck requested\nmeasurement-recheck-test coverage\n"
                "test result: ok. 2 passed; 0 failed\n",
                "test result: ok. 1 passed; 0 failed\n",
            ]
        )

        def fake(binary, args, **kwargs):
            return 0, next(outputs), {}, None

        with patch("evidence_capture.instrumented_run", side_effect=fake) as run:
            result = cr.measure(self.spec(group(tests=("coverage", "disclosure"))))
        self.assertEqual((result["status"], result["rechecked"]), (0, True))
        self.assertEqual(run.call_args.args[1][:2], ["coverage", "--exact"])
        self.assertIn(
            "measurement-rechecked-test coverage\n",
            (self.dir / "suite_one.p1.recheck.log").read_text(encoding="utf-8"),
        )

    def test_a_recheck_extends_the_first_pass_and_both_logs_are_stamped(self):
        calls = []
        outputs = iter(
            [
                "test t2 ... measurement-recheck please\nmeasurement-recheck-test t2\ntest result: ok. 2 passed; 0 failed\n",
                "test result: ok. 1 passed; 0 failed\n",
            ]
        )

        def fake(binary, args, *, cwd, env, tools, merge_output):
            calls.append((args, env))
            return 0, next(outputs), {"src.rs": {(len(calls), 1)}}, None

        with patch("evidence_capture.instrumented_run", fake):
            result = cr.measure(self.spec(group(tests=None)))
        self.assertEqual(result["status"], 0)
        self.assertTrue(result["rechecked"])
        self.assertEqual(result["coverage"], {"src.rs": {(1, 1), (2, 1)}})
        first, recheck = calls
        self.assertEqual(first[1]["ANTECEDENT_MEASUREMENT_NSIM"], "400")
        self.assertEqual(first[1]["ANTECEDENT_MEASUREMENT_GRID_POINT"], "1")
        self.assertEqual(recheck[1]["ANTECEDENT_MEASUREMENT_NSIM"], "2000")
        self.assertEqual(recheck[1]["ANTECEDENT_MEASUREMENT_REPLICATE_START"], "400")
        self.assertEqual(
            recheck[1]["ANTECEDENT_MEASUREMENT_PRIOR_TALLIES"],
            str(self.dir / "suite_one.p1.tallies.jsonl"),
        )
        self.assertEqual(recheck[0][:2], ["t2", "--exact"])  # only the test that asked
        log = (self.dir / "suite_one.p1.log").read_text(encoding="utf-8")
        self.assertTrue(
            log.endswith(
                f"measurement-measured-at {'a' * 40}\nmeasurement-decision-context {{}}\n"
            )
        )
        again = (self.dir / "suite_one.p1.recheck.log").read_text(encoding="utf-8")
        self.assertIn("measurement-rechecked-test t2\n", again)

    def test_a_long_first_pass_does_not_raise_recheck_workers(self):
        calls = []
        outputs = iter(
            [
                "measurement-recheck please\ntest result: ok. 1 passed; 0 failed\n",
                "test result: ok. 1 passed; 0 failed\n",
            ]
        )

        def fake(binary, args, *, cwd, env, tools, merge_output):
            calls.append(env["ANTECEDENT_MEASUREMENT_THREADS"])
            return 0, next(outputs), {"src.rs": {(1, 1)}}, None

        env = {"PATH": "/bin", "ANTECEDENT_MEASUREMENT_THREADS": "4"}
        with patch("evidence_capture.instrumented_run", fake):
            result = cr.measure(self.spec(group(), env=env))
        self.assertEqual(result["status"], 0)
        self.assertEqual(calls, ["4", "4"])
        self.assertEqual(cr.recheck_threads(4), 4)
        self.assertEqual(cr.recheck_threads(1), 1)

    def test_a_whole_run_test_rechecks_by_one_whole_run_not_an_extension(self):
        calls = []
        outputs = iter(
            [
                "measurement-recheck please\ntest result: ok. 1 passed; 0 failed\n",
                "test result: ok. 1 passed; 0 failed\n",
            ]
        )

        def fake(binary, args, *, cwd, env, tools, merge_output):
            calls.append((args, env))
            return 0, next(outputs), {"src.rs": {(len(calls), 1)}}, None

        with patch("evidence_capture.instrumented_run", fake):
            result = cr.measure(self.spec(group(whole=True), shards=4))
        self.assertEqual(result["status"], 0)
        self.assertTrue(result["rechecked"])
        _, recheck = calls
        self.assertEqual(recheck[1]["ANTECEDENT_MEASUREMENT_NSIM"], "2000")
        self.assertNotIn("ANTECEDENT_MEASUREMENT_REPLICATE_START", recheck[1])
        self.assertNotIn("ANTECEDENT_MEASUREMENT_PRIOR_TALLIES", recheck[1])

    def test_duplicate_tally_keys_run_each_look_whole(self):
        from measurement_shards import END_ENV, PRIOR_ENV, START_ENV, TALLY_ENV

        whole_looks = []
        tally = '{"key":"same interval","record":{"validation":"cheap"}}\n'
        tally += '{"key":"same interval","record":{"validation":"full"}}\n'

        def fake(binary, args, *, cwd, env, tools, merge_output):
            Path(env[TALLY_ENV]).write_text(tally, encoding="utf-8")
            result = "test result: ok. 1 passed; 0 failed\n"
            if END_ENV in env:
                return 0, result, {}, None
            self.assertNotIn(START_ENV, env)
            self.assertNotIn(PRIOR_ENV, env)
            whole_looks.append(
                (
                    env["ANTECEDENT_MEASUREMENT_NSIM"],
                    env["ANTECEDENT_MEASUREMENT_THREADS"],
                )
            )
            if len(whole_looks) == 1:
                result = "measurement-recheck please\n" + result
            return 0, result, {}, None

        with patch("evidence_capture.instrumented_run", fake):
            result = cr.measure(self.spec(group(), shards=2))
        self.assertEqual((result["status"], result["rechecked"]), (0, True))
        self.assertEqual(whole_looks, [("400", "2"), ("2000", "2")])

    def test_a_run_with_no_passed_test_fails_and_is_not_rechecked(self):
        with patch(
            "evidence_capture.instrumented_run",
            return_value=(0, "measurement-recheck x\nrunning 0 tests\n", {}, None),
        ):
            result = cr.measure(self.spec(group()))
        self.assertEqual(result["status"], 1)
        self.assertFalse(result["rechecked"])
        self.assertIn("no test ran", result["problems"][0])

    def test_a_smoke_run_is_never_rechecked(self):
        with patch(
            "evidence_capture.instrumented_run",
            return_value=(
                0,
                "measurement-recheck x\ntest result: ok. 1 passed\n",
                {},
                None,
            ),
        ) as run:
            result = cr.measure(self.spec(group(), smoke=True))
        self.assertEqual(
            (result["status"], result["rechecked"], run.call_count), (0, False, 1)
        )


ASK = "measurement-recheck please\nmeasurement-recheck-test {test}\n"
PASSED = "test result: ok. 1 passed; 0 failed\n"


class InterimLookTests(MeasureFixture):
    """A protocol that registers a look between the first pass and the final recheck."""

    def run_measure(self, outputs, g=None, **kw):
        """Run `measure` over scripted outputs; returns the result and each call's (args, env)."""
        calls = []
        scripted = iter(outputs)

        def fake(binary, args, *, cwd, env, tools, merge_output):
            calls.append((args, env))
            tallies = env.get("ANTECEDENT_MEASUREMENT_TALLY_OUT")
            if tallies:
                Path(tallies).write_text(
                    '{"key":"k","at":%s}\n' % env["ANTECEDENT_MEASUREMENT_NSIM"],
                    encoding="utf-8",
                )
            return 0, next(scripted), {"src.rs": {(len(calls), 1)}}, None

        with patch("evidence_capture.instrumented_run", fake):
            result = cr.measure(
                self.spec(g or group(tests=None), interim_nsim=1000, **kw)
            )
        return result, calls

    def test_a_job_back_within_tolerance_at_the_interim_look_is_decided_there(self):
        result, calls = self.run_measure([ASK.format(test="t") + PASSED, PASSED])
        self.assertEqual(
            (result["status"], result["rechecked"], result["decided_nsim"]),
            (0, True, 1000),
        )
        self.assertEqual(
            [c[1]["ANTECEDENT_MEASUREMENT_NSIM"] for c in calls], ["400", "1000"]
        )
        interim = calls[1][1]
        self.assertEqual(interim["ANTECEDENT_MEASUREMENT_REPLICATE_START"], "400")
        self.assertEqual(
            interim["ANTECEDENT_MEASUREMENT_PRIOR_TALLIES"],
            str(self.dir / "suite_one.p1.tallies.jsonl"),
        )
        # The interim look is the verdict the collector takes, under the recheck's names.
        self.assertTrue((self.dir / "suite_one.p1.recheck.log").is_file())
        self.assertTrue((self.dir / "suite_one.p1.recheck.tallies.jsonl").is_file())
        for name in ("interim.log", "interim.tallies.jsonl", "interim-pass.json"):
            self.assertFalse((self.dir / f"suite_one.p1.{name}").exists(), name)
        text = (self.dir / "suite_one.p1.recheck.log").read_text(encoding="utf-8")
        self.assertIn("measurement-rechecked-test t\n", text)
        self.assertTrue(
            text.endswith(
                f"measurement-measured-at {'a' * 40}\nmeasurement-decision-context {{}}\n"
            )
        )

    def test_a_job_still_asking_at_the_interim_look_extends_it_to_the_final_look(self):
        result, calls = self.run_measure(
            [ASK.format(test="t") + PASSED, ASK.format(test="t") + PASSED, PASSED]
        )
        self.assertEqual((result["status"], result["decided_nsim"]), (0, 2000))
        self.assertEqual(
            [c[1]["ANTECEDENT_MEASUREMENT_NSIM"] for c in calls],
            ["400", "1000", "2000"],
        )
        final = calls[2][1]
        self.assertEqual(final["ANTECEDENT_MEASUREMENT_REPLICATE_START"], "1000")
        self.assertEqual(
            final["ANTECEDENT_MEASUREMENT_PRIOR_TALLIES"],
            str(self.dir / "suite_one.p1.interim.tallies.jsonl"),
        )
        self.assertEqual(
            final["ANTECEDENT_MEASUREMENT_TALLY_OUT"],
            str(self.dir / "suite_one.p1.recheck.tallies.jsonl"),
        )
        # The interim raw decisions stay beside the final look's, both stamped.
        interim = (self.dir / "suite_one.p1.interim.log").read_text(encoding="utf-8")
        self.assertIn("measurement-recheck please", interim)
        self.assertIn(f"measurement-measured-at {'a' * 40}", interim)
        self.assertNotIn(
            "measurement-recheck please",
            (self.dir / "suite_one.p1.recheck.log").read_text(encoding="utf-8"),
        )

    def test_each_look_reruns_only_the_tests_the_look_before_it_asked_about(self):
        two = group(tests=("a", "b", "c"))
        first = (
            "measurement-recheck x\nmeasurement-recheck-test a\nmeasurement-recheck-test b\n"
            + PASSED
        )
        second = "measurement-recheck x\nmeasurement-recheck-test b\n" + PASSED
        result, calls = self.run_measure([first, second, PASSED], g=two)
        self.assertEqual(result["decided_nsim"], 2000)
        self.assertEqual(calls[1][0][:3], ["a", "b", "--exact"])
        self.assertEqual(calls[2][0][:2], ["b", "--exact"])
        self.assertIn(
            "measurement-rechecked-test a\n",
            (self.dir / "suite_one.p1.interim.log").read_text(encoding="utf-8"),
        )
        self.assertNotIn(
            "measurement-rechecked-test a\n",
            (self.dir / "suite_one.p1.recheck.log").read_text(encoding="utf-8"),
        )

    def test_a_whole_run_group_rechecks_directly_at_the_final_look(self):
        result, calls = self.run_measure(
            [ASK.format(test="t") + PASSED, PASSED], g=group(whole=True)
        )
        self.assertEqual((result["status"], result["decided_nsim"]), (0, 2000))
        self.assertEqual(
            [c[1]["ANTECEDENT_MEASUREMENT_NSIM"] for c in calls], ["400", "2000"]
        )
        self.assertNotIn("ANTECEDENT_MEASUREMENT_REPLICATE_START", calls[1][1])
        self.assertFalse((self.dir / "suite_one.p1.interim.log").exists())

    def test_a_test_whose_records_need_the_final_look_rechecks_directly_at_it(self):
        name = "bayesian_synthetic_control_posterior_interval_forty_donors"
        g = group(tests=(name,), label=f"graphless_wider_range_measurement: {name}")
        panel = (
            "owner",
            "synthetic_control/posterior_average+donors=40+post_periods=5",
            "cov.one",
        )
        self.assertTrue(cr._final_look_only(replace(g, assays=(panel,))))
        self.assertFalse(
            cr._final_look_only(replace(g, assays=(("owner", "other", "cov.two"),)))
        )
        # A group with no declared assays names no panel functional and keeps the interim look.
        self.assertFalse(cr._final_look_only(g))
        self.assertFalse(cr._final_look_only(replace(g, assays=())))
        with patch.object(cr, "_final_look_only", return_value=True):
            result, calls = self.run_measure(
                [ASK.format(test=name) + PASSED, PASSED], g=g
            )
        self.assertEqual(result["decided_nsim"], 2000)
        self.assertEqual(
            [c[1]["ANTECEDENT_MEASUREMENT_NSIM"] for c in calls], ["400", "2000"]
        )
        self.assertEqual(calls[1][1]["ANTECEDENT_MEASUREMENT_REPLICATE_START"], "400")

    def test_the_panel_slots_carry_the_panel_assays_in_the_source_definitions(self):
        from measurement_decision import PANEL_NOMINAL_FUNCTIONALS

        by_index = {g.index: g for g in cr.load_groups(REPO_ROOT)}
        for index, name in (
            (1683, "bayesian_synthetic_control_posterior_interval_forty_donors"),
            (
                1684,
                "bayesian_synthetic_control_predictive_path_average_interval_forty_donors",
            ),
        ):
            declared = by_index[index]
            self.assertEqual(declared.tests, (name,))
            self.assertTrue(
                any(
                    functional in PANEL_NOMINAL_FUNCTIONALS
                    for _, functional, _ in declared.assays
                )
            )
            self.assertTrue(cr._final_look_only(declared))
            self.assertEqual(
                cr._interim_look(
                    {"interim_nsim": 1000, "first_nsim": 400, "recheck_nsim": 2000},
                    declared,
                ),
                0,
            )

    def test_a_sharded_job_shards_each_extension_from_the_look_before_it(self):
        from measurement_shards import END_ENV, PRIOR_ENV, START_ENV, TALLY_ENV

        tally = '{"key":"same interval","record":{"validation":"cheap"}}\n'
        tally += '{"key":"same interval","record":{"validation":"full"}}\n'
        looks = []

        def fake(binary, args, *, cwd, env, tools, merge_output):
            Path(env[TALLY_ENV]).write_text(tally, encoding="utf-8")
            result = "test result: ok. 1 passed; 0 failed\n"
            if END_ENV in env:
                return 0, result, {}, None
            looks.append(
                (env["ANTECEDENT_MEASUREMENT_NSIM"], START_ENV in env, PRIOR_ENV in env)
            )
            return (
                0,
                ("measurement-recheck please\n" if len(looks) < 3 else "") + result,
                {},
                None,
            )

        with patch("evidence_capture.instrumented_run", fake):
            result = cr.measure(self.spec(group(), shards=2, interim_nsim=1000))
        # Duplicate tally keys cannot be merged, so every look reruns whole, in order, to the end.
        self.assertEqual((result["status"], result["decided_nsim"]), (0, 2000))
        self.assertEqual([look[0] for look in looks], ["400", "1000", "2000"])
        self.assertTrue(all(not start and not prior for _, start, prior in looks))

    def test_an_interim_failure_is_the_verdict_and_does_not_extend(self):
        calls = []
        outputs = iter(
            [ASK.format(test="t") + PASSED, "test result: FAILED. 0 passed; 1 failed\n"]
        )

        def fake(binary, args, *, cwd, env, tools, merge_output):
            calls.append(env["ANTECEDENT_MEASUREMENT_NSIM"])
            return 1 if len(calls) == 2 else 0, next(outputs), {}, None

        with patch("evidence_capture.instrumented_run", fake):
            result = cr.measure(self.spec(group(tests=None), interim_nsim=1000))
        self.assertEqual(result["status"], 1)
        self.assertEqual(calls, ["400", "1000"])
        self.assertIn(
            "FAILED",
            (self.dir / "suite_one.p1.recheck.log").read_text(encoding="utf-8"),
        )

    def test_the_interim_look_is_used_only_between_the_first_pass_and_the_final_look(
        self,
    ):
        spec = self.spec(group(), interim_nsim=1000)
        self.assertEqual(cr._interim_look(spec, group()), 1000)
        self.assertEqual(cr._interim_look({**spec, "first_nsim": 1000}, group()), 0)
        self.assertEqual(cr._interim_look({**spec, "first_nsim": 2000}, group()), 0)
        self.assertEqual(cr._interim_look({**spec, "recheck_nsim": 1000}, group()), 0)
        self.assertEqual(cr._interim_look({**spec, "interim_nsim": 0}, group()), 0)
        self.assertEqual(cr._interim_look(spec, group(whole=True)), 0)

    def test_no_interim_look_rechecks_exactly_as_before(self):
        outputs = iter([ASK.format(test="t") + PASSED, PASSED])
        seen = []

        def fake(binary, args, *, cwd, env, tools, merge_output):
            seen.append(env["ANTECEDENT_MEASUREMENT_NSIM"])
            return 0, next(outputs), {}, None

        with patch("evidence_capture.instrumented_run", fake):
            result = cr.measure(self.spec(group(tests=None)))
        self.assertEqual((seen, result["decided_nsim"]), (["400", "2000"], 2000))


class InterimResumeTests(MeasureFixture):
    def scripted(self, attempts, interrupt_on):
        def plain(argv, *, cwd, env, text, stdout, stderr):
            replicates = env["ANTECEDENT_MEASUREMENT_NSIM"]
            attempts.append(replicates)
            if len(attempts) == interrupt_on:
                raise InterruptedError("interrupted")
            Path(env["ANTECEDENT_MEASUREMENT_TALLY_OUT"]).write_text(
                f'{{"key":"at {replicates}"}}\n', encoding="utf-8"
            )
            asks = "measurement-recheck x\n" if replicates in ("400", "1000") else ""
            return SimpleNamespace(
                returncode=0, stdout=asks + "test result: ok. 1 passed\n"
            )

        return plain

    def test_an_interrupted_final_look_resumes_from_the_validated_first_and_interim_looks(
        self,
    ):
        attempts = []
        spec = self.spec(group(), release_binary="/bin/release", interim_nsim=1000)
        slice_result = (0, "test result: ok. 1 passed; 0 failed\n", {}, None)
        with (
            patch("subprocess.run", self.scripted(attempts, interrupt_on=3)),
            patch("evidence_capture.instrumented_run", return_value=slice_result),
        ):
            with self.assertRaises(InterruptedError):
                cr.measure(spec)
            self.assertEqual(attempts, ["400", "1000", "2000"])
            log, interim = (
                self.dir / "suite_one.p1.log",
                self.dir / "suite_one.p1.interim.log",
            )
            first_bytes, interim_bytes = log.read_bytes(), interim.read_bytes()
            self.assertTrue((self.dir / "suite_one.p1.interim-pass.json").is_file())
            result = cr.measure(spec)
            self.assertEqual((result["status"], result["decided_nsim"]), (0, 2000))
            self.assertEqual(
                attempts, ["400", "1000", "2000", "2000"]
            )  # only the final look reran
            self.assertEqual(
                (log.read_bytes(), interim.read_bytes()), (first_bytes, interim_bytes)
            )

            # A damaged interim look is rerun, from the intact first pass.
            (self.dir / "suite_one.p1.interim.tallies.jsonl").write_text(
                "damaged", encoding="utf-8"
            )
            self.assertEqual(cr.measure(spec)["status"], 0)
            self.assertEqual(attempts[-2:], ["1000", "2000"])
            # A damaged first pass reruns every look.
            (self.dir / "suite_one.p1.tallies.jsonl").write_text(
                "damaged", encoding="utf-8"
            )
            self.assertEqual(cr.measure(spec)["status"], 0)
            self.assertEqual(attempts[-3:], ["400", "1000", "2000"])

    def test_a_recovered_published_result_checks_whichever_look_decided(self):
        test = "exact_test"
        assays = (("capability:a", "result", "record"),)
        measured = replace(group(tests=(test,)), assays=assays)
        spec = self.spec(
            measured,
            release_binary="/bin/release",
            resume_publications=True,
            interim_nsim=1000,
        )
        stem = Path(spec["stem"])

        def publish():
            stem.with_suffix(".p1.publication.json").write_text(
                json.dumps(
                    {
                        "sha": spec["sha"],
                        "binary": spec["release_binary"],
                        "test": test,
                        "assays": [list(assay) for assay in assays],
                    }
                ),
                encoding="utf-8",
            )

        def write_log(suffix, replicates, asks=False):
            decision = {
                "measured_at": spec["sha"],
                "test": test,
                "grid_point": 1,
                "decision_protocol": {"planned_replicates": replicates},
            }
            stem.with_suffix(suffix).write_text(
                ("measurement-recheck requested\n" if asks else "")
                + f"measurement-decision {json.dumps(decision)}\ntest result: ok. 1 passed; 0 failed\n"
                f"measurement-measured-at {spec['sha']}\nmeasurement-decision-context {{}}\n",
                encoding="utf-8",
            )

        def scenario(recheck, interim=None):
            # A rescoring removes the logs it replaces, so each scenario writes its own.
            for suffix in (".p1.log", ".p1.interim.log", ".p1.recheck.log"):
                stem.with_suffix(suffix).unlink(missing_ok=True)
            publish()
            write_log(".p1.log", 400, asks=True)
            if interim is not None:
                write_log(".p1.interim.log", *interim)
            write_log(".p1.recheck.log", *recheck)

        with (
            patch.object(cr, "source_assay_problem", return_value=None),
            patch.object(
                cr, "capture_regions", return_value=({"src.rs": {(7, 1)}}, None)
            ),
            patch("subprocess.run", side_effect=RuntimeError("new simulation")),
        ):
            scenario((1000,))  # decided at the interim look
            self.assertTrue(cr.measure(spec)["recovered"])
            scenario((1000, True))  # asked again but never extended
            with self.assertRaisesRegex(RuntimeError, "new simulation"):
                cr.measure(spec)
            scenario((2000,))  # extended, but the interim look it extended is gone
            with self.assertRaisesRegex(RuntimeError, "new simulation"):
                cr.measure(spec)
            scenario((2000,), interim=(1000,))  # the interim look did not ask again
            with self.assertRaisesRegex(RuntimeError, "new simulation"):
                cr.measure(spec)
            scenario((2000,), interim=(1000, True))
            self.assertTrue(cr.measure(spec)["recovered"])


class ReleaseMeasureTests(MeasureFixture):
    def test_a_published_recheck_recovers_without_rescoring(self):
        test = "exact_test"
        assays = (("capability:a", "result", "record"),)
        measured = replace(group(tests=(test,)), assays=assays)
        spec = self.spec(
            measured, release_binary="/bin/release", resume_publications=True
        )
        stem = Path(spec["stem"])
        publication = stem.with_suffix(".p1.publication.json")
        publication.write_text(
            json.dumps(
                {
                    "sha": spec["sha"],
                    "binary": spec["release_binary"],
                    "test": test,
                    "assays": [list(assay) for assay in assays],
                }
            ),
            encoding="utf-8",
        )

        def write_log(suffix, replicates, asks=""):
            decision = {
                "measured_at": spec["sha"],
                "test": test,
                "grid_point": 1,
                "decision_protocol": {"planned_replicates": replicates},
            }
            stem.with_suffix(suffix).write_text(
                f"{asks}measurement-decision {json.dumps(decision)}\ntest result: ok. 1 passed; 0 failed\n"
                f"measurement-measured-at {spec['sha']}\nmeasurement-decision-context {{}}\n",
                encoding="utf-8",
            )

        write_log(".p1.log", 400, "measurement-recheck requested\n")
        write_log(".p1.recheck.log", 2000)
        with (
            patch.object(cr, "source_assay_problem", return_value=None),
            patch.object(
                cr, "capture_regions", return_value=({"src.rs": {(7, 1)}}, None)
            ),
            patch(
                "subprocess.run", side_effect=RuntimeError("new simulation")
            ) as score,
        ):
            result = cr.measure(spec)
            self.assertEqual(
                (result["status"], result["rechecked"], result["recovered"]),
                (0, True, True),
            )
            score.assert_not_called()
            write_log(".p1.recheck.log", 400)
            with self.assertRaisesRegex(RuntimeError, "new simulation"):
                cr.measure(spec)

    def test_prepared_coverage_reuses_only_an_intact_slice_for_the_same_grid(self):
        spec = self.spec(group(), release_binary="/bin/release")
        original = {"src.rs": {(4, 1)}}
        output = "test result: ok. 1 passed; 0 failed\n"
        with patch.object(
            cr, "coverage_slice", return_value=(output, original, None)
        ) as run:
            self.assertEqual(
                cr.capture_regions({**spec, "capture_only": True}), (original, None)
            )
            cache = self.dir / "suite_one.p1.coverage-slice.json"
            self.assertTrue(cache.is_file())
            self.assertEqual(cr.capture_regions(spec), (original, None))
            run.assert_called_once()
            self.assertEqual(cr.capture_regions({**spec, "point": 2}), (original, None))
            self.assertEqual(run.call_count, 2)
            corrupted = json.loads(cache.read_text(encoding="utf-8"))
            corrupted["regions"]["src.rs"] = [[99, 1]]
            cache.write_text(json.dumps(corrupted), encoding="utf-8")
            self.assertEqual(cr.capture_regions(spec), (original, None))
            self.assertEqual(run.call_count, 3)

    def test_interrupted_recheck_reuses_only_an_intact_first_pass(self):
        attempts = []

        def plain(argv, *, cwd, env, text, stdout, stderr):
            replicates = env["ANTECEDENT_MEASUREMENT_NSIM"]
            attempts.append(replicates)
            if replicates == "400":
                Path(env["ANTECEDENT_MEASUREMENT_TALLY_OUT"]).write_text(
                    '{"key":"first pass"}\n', encoding="utf-8"
                )
                return SimpleNamespace(
                    returncode=0,
                    stdout="measurement-recheck x\ntest result: ok. 1 passed\n",
                )
            if len(attempts) == 2:
                raise InterruptedError("interrupted during recheck")
            return SimpleNamespace(returncode=0, stdout="test result: ok. 1 passed\n")

        spec = self.spec(group(), release_binary="/bin/release")
        slice_result = (0, "test result: ok. 1 passed; 0 failed\n", {}, None)
        with (
            patch("subprocess.run", plain),
            patch("evidence_capture.instrumented_run", return_value=slice_result),
        ):
            with self.assertRaises(InterruptedError):
                cr.measure(spec)
            log = self.dir / "suite_one.p1.log"
            first_pass = log.read_bytes()
            spec["env"]["ANTECEDENT_MEASUREMENT_THREADS"] = "2"
            self.assertEqual(cr.measure(spec)["status"], 0)
            self.assertEqual(attempts, ["400", "2000", "2000"])
            self.assertEqual(log.read_bytes(), first_pass)

            (self.dir / "suite_one.p1.tallies.jsonl").write_text(
                "damaged", encoding="utf-8"
            )
            self.assertEqual(cr.measure(spec)["status"], 0)
            self.assertEqual(attempts[-2:], ["400", "2000"])

    def test_replicates_run_on_the_release_binary_and_a_slice_gives_the_coverage(self):
        runs = []

        class Done:
            def __init__(self, stdout):
                self.returncode, self.stdout = 0, stdout

        def plain(argv, **kw):
            runs.append((argv[0], kw["env"]))
            return Done(
                "measurement-recheck x\ntest result: ok. 1 passed; 0 failed\n"
                if len(runs) == 1
                else "test result: ok. 1 passed; 0 failed\n"
            )

        def instrumented(
            binary, args, *, cwd, env, tools, merge_output, failed_runs_count
        ):
            self.assertTrue(failed_runs_count)
            runs.append((binary, env))
            return (
                0,
                "test result: ok. 1 passed; 0 failed\n",
                {"src.rs": {(7, 1)}},
                None,
            )

        with (
            patch("subprocess.run", plain),
            patch("evidence_capture.instrumented_run", instrumented),
        ):
            result = cr.measure(
                self.spec(
                    group(),
                    release_binary="/bin/release",
                    env={"PATH": "/bin", "ANTECEDENT_MEASUREMENT_THREADS": "4"},
                )
            )
        self.assertEqual((result["status"], result["rechecked"]), (0, True))
        (first, a), (recheck, b), (sliced, c) = runs
        self.assertEqual(
            (first, recheck, sliced), ("/bin/release", "/bin/release", "/bin/test")
        )
        self.assertEqual(
            (a["ANTECEDENT_MEASUREMENT_NSIM"], b["ANTECEDENT_MEASUREMENT_NSIM"]),
            ("400", "2000"),
        )
        self.assertEqual(a["ANTECEDENT_MEASUREMENT_THREADS"], "4")
        # The slice is a smoke run of a few replicates on one thread, writing no tallies.
        self.assertEqual(
            (
                c["ANTECEDENT_MEASUREMENT_NSIM"],
                c["ANTECEDENT_MEASUREMENT_SMOKE"],
                c["ANTECEDENT_MEASUREMENT_THREADS"],
            ),
            (str(cr.SLICE_NSIM), "1", "1"),
        )
        self.assertNotIn("ANTECEDENT_MEASUREMENT_TALLY_OUT", c)
        self.assertEqual(c["ANTECEDENT_MEASUREMENT_GRID_POINT"], "1")
        self.assertEqual(result["coverage"], {"src.rs": {(7, 1)}})

    def test_an_unreadable_slice_fails_the_measurement(self):
        class Done:
            returncode, stdout = 0, "test result: ok. 1 passed; 0 failed\n"

        with (
            patch("subprocess.run", return_value=Done()),
            patch(
                "evidence_capture.instrumented_run",
                return_value=(0, "", None, "no profile"),
            ),
        ):
            result = cr.measure(self.spec(group(), release_binary="/bin/release"))
        self.assertEqual(result["status"], 1)
        self.assertIn("coverage slice", result["problems"][0])

    def test_a_slice_whose_assertion_fails_still_gives_the_coverage(self):
        class Done:
            returncode, stdout = 0, "test result: ok. 1 passed; 0 failed\n"

        sliced = (
            101,
            "test t ... its own output\nFAILED\ntest result: FAILED. 0 passed; 1 failed\n",
            {"src.rs": {(3, 1)}},
            None,
        )
        with (
            patch("subprocess.run", return_value=Done()),
            patch("evidence_capture.instrumented_run", return_value=sliced),
        ):
            result = cr.measure(self.spec(group(), release_binary="/bin/release"))
        self.assertEqual((result["status"], result["problems"]), (0, []))
        self.assertEqual(result["coverage"], {"src.rs": {(3, 1)}})

    def test_only_formal_scoring_uses_a_publications_only_trace(self):
        assayed = replace(
            group(),
            assays=(("capability:x", "p", "cov.x"),),
            source="crates/a/tests/suite.rs",
        )
        seen = []

        class Done:
            returncode, stdout = 0, "test result: ok. 1 passed; 0 failed\n"

        def plain(argv, **kw):
            env = kw["env"]
            seen.append(
                (
                    "ANTECEDENT_EVIDENCE_TRACE" in env,
                    env.get("ANTECEDENT_MEASUREMENT_PUBLICATIONS_ONLY") == "1",
                )
            )
            return Done()

        sliced = (
            0,
            "test result: ok. 1 passed; 0 failed\n",
            {"src.rs": {(1, 1)}},
            None,
        )
        for smoke, preflight, traced, compact in (
            (True, False, False, False),
            (True, True, True, False),
            (False, False, True, True),
        ):
            seen.clear()
            with (
                patch("subprocess.run", plain),
                patch("evidence_capture.instrumented_run", return_value=sliced),
                patch.object(cr, "source_assay_problem", return_value=None),
                patch.object(
                    cr,
                    "source_publication_problem",
                    return_value="cov.x: the exact scoring test "
                    "did not return capability:x",
                ) as check,
            ):
                result = cr.measure(
                    self.spec(
                        assayed,
                        release_binary="/bin/release",
                        smoke=smoke,
                        preflight=preflight,
                    )
                )
            self.assertEqual(seen, [(traced, compact)])
            self.assertEqual(check.called, traced)
            self.assertEqual(result["status"], 1 if traced else 0)
            if traced:
                self.assertIn("did not return capability:x", result["problems"][0])

    def test_passing_release_preflight_does_not_repeat_the_run_for_coverage(self):
        assayed = replace(
            group(),
            assays=(("capability:x", "p", "cov.x"),),
            source="crates/a/tests/suite.rs",
        )

        class Done:
            returncode, stdout = 0, "test result: ok. 1 passed; 0 failed\n"

        with (
            patch("subprocess.run", return_value=Done()) as release,
            patch("evidence_capture.instrumented_run") as instrumented,
            patch.object(cr, "source_assay_problem", return_value=None),
            patch.object(
                cr, "source_publication_problem", return_value=None
            ) as publication,
        ):
            result = cr.measure(
                self.spec(
                    assayed, release_binary="/bin/release", smoke=True, preflight=True
                )
            )

        release.assert_called_once()
        publication.assert_called_once()
        instrumented.assert_not_called()
        self.assertEqual((result["status"], result["coverage"]), (0, {}))

    def test_exact_publisher_can_use_one_instrumented_replicate_with_a_fallback(self):
        assayed = replace(
            group(),
            assays=(("capability:x", "p", "cov.x"),),
            source="crates/a/tests/suite.rs",
        )
        spec = self.spec(assayed, release_binary="/bin/release")
        sample = (
            0,
            "test result: ok. 1 passed; 0 failed\n",
            {"src.rs": {(1, 1)}},
            None,
        )
        for problem, expected_counts in (
            (None, ["1"]),
            ("publisher not traced", ["1", str(cr.SLICE_NSIM)]),
        ):
            with (
                self.subTest(problem=problem),
                patch(
                    "evidence_capture.instrumented_run", return_value=sample
                ) as instrumented,
                patch.object(cr, "source_assay_problem", return_value=None),
                patch.object(cr, "source_publication_problem", return_value=problem),
            ):
                _, regions, _ = cr.coverage_slice(spec, assayed, {})
                self.assertEqual(regions, sample[2])
                self.assertEqual(
                    [
                        call.kwargs["env"]["ANTECEDENT_MEASUREMENT_NSIM"]
                        for call in instrumented.call_args_list
                    ],
                    expected_counts,
                )
                self.assertIn(
                    "ANTECEDENT_EVIDENCE_TRACE",
                    instrumented.call_args_list[0].kwargs["env"],
                )


class ResumedBuildRecordTests(unittest.TestCase):
    def test_a_resumed_run_keeps_the_build_records_of_the_jobs_it_reuses(self):
        import contextlib
        import json

        spec = group()
        record = {"artifact": {"output": "/nix/store/x", "binary": "bin/suite"}}
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp)
            (logs / cr.BUILDS).write_text(
                json.dumps({"antecedent|test|earlier": {"kept": True}}),
                encoding="utf-8",
            )
            with (
                patch("nix_evidence_source._clean_head", return_value=("a" * 40, None)),
                patch.object(cr, "build_features", return_value={}),
                patch(
                    "nix_evidence_build.evidence_deps_targets", return_value=([], {})
                ),
                patch(
                    "nix_evidence_build.build_committed_targets",
                    return_value={spec.build_target: record},
                ),
                patch(
                    "nix_evidence_build.Progress", lambda *a: contextlib.nullcontext()
                ),
                patch("evidence_earning._validated_build"),
                patch.object(
                    cr.Acceptance,
                    "load",
                    return_value=cr.Acceptance(frozenset(), frozenset(), frozenset()),
                ),
                patch("evidence_capture.configure"),
                patch.object(cr, "_dispatch", return_value=iter(())),
            ):
                cr.execute(
                    logs,
                    [cr.Task(spec, 0)],
                    env={},
                    log_dir=logs,
                    jobs=1,
                    first_nsim=8,
                    recheck_nsim=9,
                    smoke=True,
                    release=False,
                    groups=[spec],
                )
            builds = json.loads((logs / cr.BUILDS).read_text(encoding="utf-8"))
        self.assertEqual(
            builds,
            {
                "antecedent|test|earlier": {"kept": True},
                "antecedent|test|suite": record,
            },
        )


class LogLineTests(unittest.TestCase):
    def test_a_measurement_line_joined_to_the_progress_prefix_starts_its_own_line(self):
        joined = "test t ... measurement-decision {}\nok\ntest u ... ok\n"
        self.assertEqual(
            cr.log_lines(joined),
            "test t ... \nmeasurement-decision {}\nok\ntest u ... ok\n",
        )


class RecordBindingTests(unittest.TestCase):
    def test_records_map_to_the_stems_that_emitted_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "g.p0.log").write_text(
                'measurement-record {"id": "r1"}\n', encoding="utf-8"
            )
            (d / "g.p0.recheck.log").write_text(
                'measurement-record {"id": "r1"}\n', encoding="utf-8"
            )
            (d / "g.p1.log").write_text(
                'measurement-record {"id": "r1"}\nmeasurement-record {"id": "r2"}\n',
                encoding="utf-8",
            )
            self.assertEqual(
                cr.record_runs(d), {"r1": {"g.p0", "g.p1"}, "r2": {"g.p1"}}
            )

    def test_executed_regions_are_reported_at_checkout_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, root, store = (
                Path(tmp) / "logs",
                Path(tmp).resolve() / "root",
                Path(tmp).resolve() / "store",
            )
            for base in (root, store):
                (base / "crates/a/src").mkdir(parents=True)
                (base / "crates/a/src/lib.rs").write_text(
                    "fn f() {}\n", encoding="utf-8"
                )
            d.mkdir()
            group = cr.GroupSpec(
                index=1,
                label="l",
                package="a",
                target="lib",
                features=(),
                tests=None,
                ignored=True,
                grid=True,
            )
            (d / f"{group.safe}.p0.coverage.json").write_text(
                '{"/antecedent-source/crates/a/src/lib.rs": [[1, 1]]}', encoding="utf-8"
            )
            (d / cr.BUILDS).write_text(
                json.dumps({"a|lib|": {"source": {"store_path": str(store)}}}),
                encoding="utf-8",
            )
            with patch.object(cr, "load_groups", return_value=[group]):
                built, regions = cr.run_evidence(root, d, {f"{group.safe}.p0"})
            self.assertEqual(regions, {str(root / "crates/a/src/lib.rs"): {(1, 1)}})
            self.assertEqual(built["source"]["store_path"], str(store))


class EvidenceOnceTests(unittest.TestCase):
    """What binding many records reads, it reads once per run."""

    def fixture(self, tmp: Path, groups: int = 3):
        d, root, store = tmp / "logs", tmp.resolve() / "root", tmp.resolve() / "store"
        for base in (root, store):
            (base / "crates/a/src").mkdir(parents=True)
            (base / "crates/a/src/lib.rs").write_text("fn f() {}\n", encoding="utf-8")
        d.mkdir()
        specs = [
            cr.GroupSpec(
                index=i,
                label=f"t: g{i}",
                package="a",
                target="t",
                features=(),
                tests=(f"g{i}",),
                ignored=True,
                grid=False,
            )
            for i in range(1, groups + 1)
        ]
        for spec in specs:
            (d / f"{spec.safe}.coverage.json").write_text(
                '{"/antecedent-source/crates/a/src/lib.rs": [[1, 1]]}', encoding="utf-8"
            )
        graph = {"units": [], "roots": []}
        (d / cr.BUILDS).write_text(
            json.dumps(
                {
                    "a|test|t": {
                        "source": {"store_path": str(store)},
                        "compiler_graph": graph,
                    }
                }
            ),
            encoding="utf-8",
        )
        return d, root, specs

    def test_groups_and_builds_are_read_once_and_one_target_shares_one_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, root, specs = self.fixture(Path(tmp))
            loads, parses = cr.LOAD_GROUPS_CALLS[0], cr.BUILD_PARSES[0]
            with patch.object(cr, "load_groups", wraps=lambda root: specs) as load:
                evidence = cr.RunEvidence(root, d)
                built = [
                    cr.run_evidence(root, d, {spec.safe}, evidence)[0] for spec in specs
                ]
            load.assert_called_once()
            self.assertEqual(cr.BUILD_PARSES[0] - parses, 1)
            self.assertEqual(
                cr.LOAD_GROUPS_CALLS[0], loads
            )  # the wrapped table was not re-read
            # One object per target: what is cached by its identity is computed once.
            self.assertTrue(all(b is built[0] for b in built))
            self.assertIs(built[0]["compiler_graph"], built[1]["compiler_graph"])
            with patch.object(cr, "load_groups") as reload:
                cr.RunEvidence(root, d, specs)
            reload.assert_not_called()

    def test_each_stems_coverage_is_mapped_once(self):
        import nix_evidence_source

        with tempfile.TemporaryDirectory() as tmp:
            d, root, specs = self.fixture(Path(tmp), groups=1)
            evidence = cr.RunEvidence(root, d, specs)
            with patch.object(
                nix_evidence_source,
                "map_coverage_sources",
                wraps=nix_evidence_source.map_coverage_sources,
            ) as mapped:
                for _ in range(5):
                    _, regions = evidence({specs[0].safe})
            self.assertEqual(mapped.call_count, 1)
            self.assertEqual(regions, {str(root / "crates/a/src/lib.rs"): {(1, 1)}})


class BindRecordsTests(unittest.TestCase):
    """`bind_records`: one preparation of every target, one staged snapshot per shared input
    set, one checkout check right before one write of objects and of the pass index."""

    def run_bind(self, items, builds, workers=1):
        import claim_passes
        import evidence_earning
        import evidence_items
        import evidence_manifests
        import evidence_objects
        import nix_evidence_capture

        events = []

        class Evidence:
            def __init__(self):
                self.builds = builds

            def target(self, stems):
                return sorted(stems)[0].split(".")[0]

            def __call__(self, stems):
                return self.builds[self.target(stems)], {"/c.rs": {(1, 1)}}

        class Snap:
            made = 0

            def __init__(self, root, row, binding, fp, **kwargs):
                Snap.made += 1
                self.manifest = {"record": binding}
                self.prepared = kwargs["prepared"]
                events.append(
                    (
                        "snapshot",
                        row["evidence_test"] if "evidence_test" in row else None,
                    )
                )

            def verify_commit(self, sha):
                events.append(("verify", sha))

        class Prep:
            def __init__(self, root, allowed):
                self.allowed_outputs = allowed

            def targets(self, opened):
                events.append(("targets", len(opened)))
                import contextlib

                return contextlib.nullcontext()

            @property
            def checker(self):
                return None

        def staged(snapshot, built, coverage, **kwargs):
            self.assertEqual(kwargs, {"checkout_checked": True, "stage": True})
            events.append(("publish", None))

        def restaged(snapshot, fields):
            return (
                "addr-" + fields["record"]["key"],
                {"obj-" + fields["record"]["key"]: b"x"},
                {},
            )

        @__import__("contextlib").contextmanager
        def pinned(root, commit):
            events.append(("pin", commit))
            yield

        with (
            patch("evidence_fingerprint.test_target", return_value=("t", "")),
            patch.object(evidence_earning, "Snapshot", Snap),
            patch.object(evidence_earning, "Preparation", Prep),
            patch.object(evidence_earning, "publish_executed", staged),
            patch.object(evidence_earning, "restage", restaged),
            patch.object(evidence_manifests, "pinned_checkout", pinned),
            patch.object(evidence_items, "load_inventory"),
            patch.object(
                nix_evidence_capture,
                "_checkout_at",
                side_effect=lambda *a: events.append(("checkout", a[1])),
            ) as checkout,
            patch.object(
                evidence_objects,
                "write",
                side_effect=lambda root, o: events.append(("write", len(o))),
            ),
            patch.object(
                claim_passes,
                "write_index",
                side_effect=lambda root, change: events.append(("index", None)),
            ),
        ):
            result = cr.bind_records(
                Path("/repo"),
                "c" * 40,
                items,
                Evidence(),
                None,
                label="test",
                workers=workers,
            )
        return result, events, Snap.made, checkout

    def test_one_snapshot_per_shared_inputs_and_one_checkout_check_before_one_write(
        self,
    ):
        artifact = {
            "output": "/nix/store/x",
            "crate": "a",
            "target_kind": "test",
            "target_name": "t",
        }
        builds = {"a": {"artifact": artifact}, "b": {"artifact": artifact}}

        def item(rid, stems, test="crates/a/tests/t.rs::f", dgp=""):
            return {
                "id": rid,
                "kind": "measurement",
                "binding": {"key": rid},
                "test": test,
                "dgp": dgp,
                "stems": frozenset(stems),
            }

        items = [
            item("r1", {"a.p0"}),
            item("r2", {"a.p0"}),
            item("r3", {"a.p0"}),
            item("r4", {"a.p1"}),
            item("r5", {"b"}),
            item("r6", {"b"}, dgp="other"),
        ]
        result, events, made, checkout = self.run_bind(items, builds)
        self.assertEqual(sorted(result), ["r1", "r2", "r3", "r4", "r5", "r6"])
        self.assertEqual(result["r2"], ("pass:measurement:r2", "addr-r2"))
        # (a.p0), (a.p1), (b, ""), (b, "other"): four shared input sets, four snapshots.
        self.assertEqual(made, 4)
        kinds = [kind for kind, _ in events]
        self.assertEqual(kinds.count("targets"), 1)
        self.assertEqual(kinds.count("pin"), 1)
        checkout.assert_called_once()
        self.assertEqual(kinds[-3:], ["checkout", "write", "index"])
        self.assertEqual(kinds.count("write"), 1)
        self.assertEqual(kinds.count("index"), 1)

    def test_one_large_target_can_use_several_workers_without_splitting_shared_inputs(
        self,
    ):
        build = {
            "a": {
                "artifact": {
                    "output": "/nix/store/x",
                    "crate": "a",
                    "target_kind": "test",
                    "target_name": "t",
                }
            }
        }
        items = [
            {
                "id": f"r{i}",
                "kind": "measurement",
                "binding": {"key": f"r{i}"},
                "test": f"crates/a/tests/t.rs::f{i // 2}",
                "stems": frozenset({"a.p0"}),
            }
            for i in range(10)
        ]
        partition = []

        class Pool:
            def imap_unordered(self, worker, tasks):
                partition.extend(len(chunk) for _, chunk in tasks)
                return map(worker, reversed(tasks))

            def close(self):
                pass

            def join(self):
                pass

        with patch(
            "multiprocessing.get_context",
            return_value=SimpleNamespace(Pool=lambda _: Pool()),
        ):
            result, events, made, checkout = self.run_bind(items, build, workers=3)
        self.assertEqual(partition, [2, 2, 1])
        self.assertEqual(made, 5)
        self.assertEqual(set(result), {item["id"] for item in items})
        self.assertEqual(events.count(("write", 10)), 1)
        checkout.assert_called_once()

    def test_a_refused_record_writes_nothing(self):
        builds = {
            "a": {
                "artifact": {
                    "output": "/nix/store/x",
                    "crate": "a",
                    "target_kind": "test",
                    "target_name": "t",
                }
            }
        }

        def refuse(built):
            raise ValueError("witness differs")

        items = [
            {
                "id": "r1",
                "kind": "measurement",
                "binding": {"key": "r1"},
                "test": "crates/a/tests/t.rs::f",
                "stems": frozenset({"a"}),
                "check": refuse,
            }
        ]
        with self.assertRaisesRegex(ValueError, "witness"):
            self.run_bind(items, builds)

    def test_artifact_mismatch_is_rejected_before_preparing_builds(self):
        mismatched = {
            "artifact": {
                "crate": "a",
                "target_kind": "test",
                "target_name": "different",
            }
        }
        item = {"id": "r1", "test": "crates/a/tests/t.rs::f", "stems": frozenset({"a"})}
        with (
            patch("evidence_fingerprint.test_target", return_value=("t", "")),
            patch("evidence_earning.Preparation") as prepare,
            self.assertRaisesRegex(
                RuntimeError, "does not match the evidence assertion a::t::f"
            ),
        ):
            cr.bind_records(
                Path("/repo"),
                "c" * 40,
                [item],
                SimpleNamespace(builds={"a": mismatched}, target=lambda stems: "a"),
                None,
                label="test",
            )
        prepare.assert_not_called()

    def test_workers_are_bounded_whatever_the_cores(self):
        with (
            patch.object(cr.os, "cpu_count", return_value=64),
            patch.dict(cr.os.environ, {}, clear=False),
        ):
            cr.os.environ.pop("ANTECEDENT_BIND_WORKERS", None)
            self.assertEqual(cr.bind_workers(100), cr.BIND_WORKERS)
            self.assertEqual(cr.bind_workers(2), 2)
            with patch.dict(cr.os.environ, {"ANTECEDENT_BIND_WORKERS": "2"}):
                self.assertEqual(cr.bind_workers(100), 2)


class BuildKeyingTests(MeasureFixture):
    def test_capture_first_uses_one_build_then_runs_the_simulations(self):
        import evidence_capture
        import evidence_earning
        import measurement_family
        import measurement_preflight
        import nix_evidence_build
        import nix_evidence_source

        spec = group()
        tasks = [
            cr.Task(spec, point, threads=2, shards=2, nsim=400) for point in (0, 1)
        ]
        built = {
            spec.build_target: {
                "artifact": {"output": "/nix/store/instrumented", "binary": "bin/test"},
                "release": {"output": "/nix/store/release", "binary": "bin/test"},
            }
        }
        phases = []

        def dispatch(items, _budget):
            phases.append([bool(spec.get("capture_only")) for _, spec in items])
            for task, spec in items:
                if spec.get("capture_only"):
                    self.assertEqual((task.threads, task.shards), (1, 1))
                    yield task, {"problem": None}
                else:
                    self.assertEqual((task.threads, task.shards), (2, 2))
                    yield task, {"status": 0, "coverage": {"src.rs": {(2, 1)}}}

        with (
            patch.object(measurement_preflight, "validate_inherited"),
            patch.object(measurement_family, "current_config"),
            patch.object(
                nix_evidence_source, "_clean_head", return_value=("a" * 40, "sha1")
            ),
            patch.object(
                nix_evidence_build, "evidence_deps_targets", return_value=([], {})
            ),
            patch.object(
                nix_evidence_build, "build_committed_targets", return_value=built
            ) as build,
            patch.object(nix_evidence_build, "attach_release_builds") as attach,
            patch.object(evidence_earning, "_validated_build"),
            patch.object(evidence_capture, "configure"),
            patch.object(cr, "build_features", return_value={}),
            patch.object(cr.Acceptance, "load"),
            patch.object(cr, "_dispatch", side_effect=dispatch),
        ):
            results = cr.execute(
                self.dir,
                tasks,
                env={},
                log_dir=self.dir / "logs",
                jobs=2,
                first_nsim=400,
                recheck_nsim=2000,
                groups=[spec],
                capture_first=True,
            )
        self.assertEqual(phases, [[True, True], [False, False]])
        self.assertEqual(set(results), {task.key for task in tasks})
        build.assert_called_once()
        attach.assert_called_once()

    def test_a_run_shares_the_dependency_build_and_reuses_a_superset_build(self):
        import nix_evidence_build
        import nix_evidence_source

        class Stop(Exception):
            pass

        seen = {}

        def built(root, targets, **kwargs):
            seen.update(kwargs, targets=targets)
            raise Stop

        spec = group()
        with (
            patch.object(
                nix_evidence_source, "_clean_head", return_value=("c" * 40, "sha1")
            ),
            patch.object(
                nix_evidence_build,
                "evidence_deps_targets",
                return_value=(
                    [("antecedent", "test", "suite"), ("v", "lib", "")],
                    {"x": ["f"]},
                ),
            ) as deps,
            patch.object(
                nix_evidence_build, "build_committed_targets", side_effect=built
            ),
            patch.object(cr, "build_features", return_value={}),
            patch.object(cr, "load_groups") as load,
            self.assertRaises(Stop),
        ):
            cr.execute(
                Path("/repo"),
                [cr.Task(spec, None)],
                env={},
                log_dir=Path("/unused"),
                jobs=1,
                first_nsim=1,
                recheck_nsim=2,
                smoke=True,
                groups=[spec],
            )
        load.assert_not_called()
        self.assertIs(deps.call_args.args[1][0], spec)
        self.assertTrue(seen["reuse_built_targets"])
        self.assertEqual(
            seen["deps_targets"], [("antecedent", "test", "suite"), ("v", "lib", "")]
        )
        self.assertEqual(seen["deps_features"], {"x": ["f"]})
        self.assertEqual(seen["targets"], [("antecedent", "test", "suite")])


class BudgetTests(unittest.TestCase):
    def test_a_short_task_can_use_workers_while_the_next_wide_task_waits(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor

        import evidence_capture
        from measurement_groups import SimulationBudget

        backfilled = threading.Event()
        first = cr.Task(group(), 0, threads=3)
        wide = cr.Task(group(), 1, threads=4)
        short = cr.Task(group(), 2)

        def measure(spec):
            if spec["task"] == first:
                return backfilled.wait(timeout=2)
            if spec["task"] == short:
                backfilled.set()
            return True

        specs = [(task, {"task": task}) for task in (first, wide, short)]
        budget = SimulationBudget(4)
        with (
            ThreadPoolExecutor(max_workers=3) as pool,
            patch.object(
                evidence_capture,
                "submit",
                side_effect=lambda f, spec: pool.submit(measure, spec),
            ),
        ):
            done = {task.point: result for task, result in cr._dispatch(specs, budget)}
        self.assertEqual(done, {0: True, 1: True, 2: True})
        self.assertEqual(budget.available, 4)

    def test_a_task_is_submitted_only_when_its_workers_fit_the_budget(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor

        import evidence_capture
        import measurement_groups

        running, peak, lock = [0], [0], threading.Lock()

        def measure(spec):
            with lock:
                running[0] += spec["workers"]
                peak[0] = max(peak[0], running[0])
            threading.Event().wait(0.02)
            with lock:
                running[0] -= spec["workers"]
            return {"status": 0}

        pool = ThreadPoolExecutor(max_workers=8)
        tasks = [
            cr.Task(group(), None, threads=t, shards=s)
            for t, s in ((3, 1), (1, 3), (2, 1), (1, 1), (4, 1), (1, 2))
        ]
        specs = [(task, {"workers": cr.task_workers(task)}) for task in tasks]
        budget = measurement_groups.SimulationBudget(4)
        with (
            patch.object(
                evidence_capture,
                "submit",
                side_effect=lambda f, spec: pool.submit(measure, spec),
            ),
        ):
            done = list(cr._dispatch(specs, budget))
        pool.shutdown()
        self.assertEqual(len(done), len(tasks))
        self.assertLessEqual(peak[0], 4)
        self.assertEqual(budget.available, 4)


if __name__ == "__main__":
    unittest.main()
