"""The adversarial campaign check rejects a broken campaign; a surface run reports its outcome."""


import contextlib
import copy
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _paths  # noqa: F401
import adversarial
from _repo import REPO_ROOT


class AdversarialCheckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = REPO_ROOT
        cls.campaign = adversarial.load(cls.root)

    def test_development_python_baseline_is_isolated_and_never_earns_evidence(self):
        campaign = {"runners": {"python": {"directory": "python", "command": [
            "uv", "run", "--no-sync", "python", "-m", "pytest", "tests/test_case.py"]}},
            "cases": [{"id": "one", "runner": "python", "test": "test_one"},
                      {"id": "two", "runner": "python", "test": "test_two"}]}
        with mock.patch.object(adversarial, "load", return_value=campaign), \
             mock.patch.object(adversarial, "validate", return_value=[]), \
             mock.patch.object(adversarial, "setup", return_value=True) as setup, \
             mock.patch.object(adversarial, "prepare") as prepare, \
             mock.patch.object(adversarial, "_run_group", side_effect=[{"one": "passed"}, {"two": "passed"}]) as run, \
             contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(adversarial.python_dev_baseline(self.root), 0)
        prepare.assert_not_called()
        self.assertIn("build_flavor() == 'development'", setup.call_args.args[0][-1])
        self.assertEqual(run.call_count, 2)
        for call, name in zip(run.call_args_list, ["test_one", "test_two"], strict=True):
            command = call.args[2]["command"]
            self.assertEqual(command[-2:], ["-k", name])
            self.assertNotIn("uv", command)
            self.assertEqual(call.args[4]["ANTECEDENT_ALLOW_DEBUG_NATIVE"], "1")
        self.assertIn("no evidence credit", output.getvalue())

    def test_development_python_baseline_refuses_wrong_build(self):
        campaign = {"runners": {"python": {}}, "cases": [{"id": "one", "runner": "python", "test": "test_one"}]}
        with mock.patch.object(adversarial, "load", return_value=campaign), \
             mock.patch.object(adversarial, "validate", return_value=[]), \
             mock.patch.object(adversarial, "setup", return_value=False), \
             mock.patch.object(adversarial, "_run_group") as run:
            self.assertEqual(adversarial.python_dev_baseline(self.root), 1)
        run.assert_not_called()

    def test_development_python_baseline_rejects_nonpassing_cases_and_extra_flags(self):
        campaign = {"runners": {"python": {"directory": "python", "command": [
            "uv", "run", "--no-sync", "python", "-m", "pytest", "tests/test_case.py"]}},
            "cases": [{"id": "one", "runner": "python", "test": "test_one"}]}
        with mock.patch.object(adversarial, "load", return_value=campaign), \
             mock.patch.object(adversarial, "validate", return_value=[]), \
             mock.patch.object(adversarial, "setup", return_value=True), \
             mock.patch.object(adversarial, "_run_group", return_value={"one": "not run"}), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(adversarial.python_dev_baseline(self.root), 1)
        with contextlib.redirect_stderr(io.StringIO()), \
             mock.patch.object(adversarial, "python_dev_baseline") as run:
            self.assertEqual(adversarial.main(["python-dev-baseline", "--mutations"]), 2)
        run.assert_not_called()

    def test_the_committed_campaign_is_declared_correctly(self):
        self.assertEqual(adversarial.errors(self.root), [])

    def test_textual_environment_clears_an_inherited_or_supplied_switch(self):
        with mock.patch.object(adversarial, "clean_environment", return_value={"ANTECEDENT_MUTANT": "17"}):
            self.assertNotIn("ANTECEDENT_MUTANT", adversarial._environment({"ANTECEDENT_MUTANT": "42"}))

    def test_facade_schemata_routes_suite_and_requires_exact_switch_hit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            package = root / "crates/antecedent"
            tests = package / "tests"
            tests.mkdir(parents=True)
            (package / "Cargo.toml").write_text('[package]\nname = "antecedent"\n', encoding="utf-8")
            (tests / "suite_demo.rs").write_text('#[path = "member.rs"] mod member;', encoding="utf-8")
            (tests / "member.rs").write_text('proptest! { #[test] fn selected(x in 0..3) {} }', encoding="utf-8")
            case = {"id": "one", "runner": "facade", "test": "selected"}
            campaign = {"cases": [case], "runners": {}}
            build = adversarial.SchemataBuild(root, campaign, root, {"one"})
            build.executables = {"facade:test:suite_demo": [(package, root / "exe")]}
            listed = mock.Mock(returncode=0, stdout="member::selected: test\n")
            with mock.patch.object(adversarial.subprocess, "run", return_value=listed), \
                 mock.patch.object(build, "_invoke", return_value=("test member::selected ... ok\n", 0)) as invoke:
                self.assertEqual(build.run(["one"], 42), {"one": "passed"})
                self.assertEqual(invoke.call_args.args[2], ["member::selected", "--exact"])
                self.assertTrue(invoke.call_args.kwargs["require_hit"])
            with mock.patch.object(adversarial.subprocess, "run", return_value=listed), \
                 mock.patch.object(build, "_invoke", return_value=("mutant guard was not observed", -1)):
                self.assertEqual(build.run(["one"], 42), {"one": "not run"})
            listed.stdout += "member::other::selected: test\n"
            with mock.patch.object(adversarial.subprocess, "run", return_value=listed), \
                 mock.patch.object(build, "_invoke") as invoke:
                self.assertEqual(build.run(["one"], 42), {"one": "not run"})
                invoke.assert_not_called()

    def test_facade_schemata_ignores_other_package_and_non_test_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            package = root / "crates/antecedent"
            artifacts = [
                {"reason": "compiler-artifact", "manifest_path": str(path / "Cargo.toml"),
                 "target": {"name": name, "kind": [kind]}, "profile": {"test": test},
                 "executable": str(root / exe)}
                for path, name, kind, test, exe in [
                    (package, "suite_demo", "test", True, "suite"),
                    (package, "antecedent", "lib", True, "lib"),
                    (package, "antecedent", "bin", True, "bin"),
                    (root / "crates/other", "suite_demo", "test", True, "other"),
                ]]
            build = adversarial.SchemataBuild(root, {"cases": [], "runners": {}}, root, set())
            proc = mock.Mock(returncode=0, stdout="\n".join(map(json.dumps, artifacts)), stderr="")
            with mock.patch.object(build, "commands", return_value=[("facade", ["cargo"], root)]), \
                 mock.patch.object(adversarial.subprocess, "run", return_value=proc):
                self.assertEqual(build.build(), [])
            self.assertEqual(set(build.executables), {"facade:test:suite_demo", "facade:lib"})

    def test_kernel_schemata_routes_cargo_artifacts_by_package_and_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("one", "two"):
                package = root / "crates" / name
                package.mkdir(parents=True)
                (package / "Cargo.toml").write_text(f'[package]\nname = "{name}"\n', encoding="utf-8")
            artifacts = [
                {"reason": "compiler-artifact", "manifest_path": str(root / "crates" / package / "Cargo.toml"),
                 "target": {"name": target, "kind": [kind]}, "executable": str(root / executable)}
                for package, target, kind, executable in [
                    ("one", "shared", "test", "one-test"),
                    ("two", "shared", "test", "two-test"),
                    ("one", "one", "lib", "one-lib"),
                    ("one", "one", "bin", "unrelated-bin"),
                    ("one", "lib", "test", "named-lib-test"),
                ]
            ]
            build = adversarial.SchemataBuild(root, {"cases": [], "runners": {}}, root, set())
            process = mock.Mock(returncode=0, stdout="\n".join(map(json.dumps, artifacts)), stderr="")
            with mock.patch.object(build, "commands", return_value=[("kernel", ["cargo"], root)]), \
                 mock.patch.object(adversarial.subprocess, "run", return_value=process):
                self.assertEqual(build.build(), [])
            for key, executable in [("kernel:one:test:shared", "one-test"),
                                    ("kernel:two:test:shared", "two-test"),
                                    ("kernel:one:lib", "one-lib"),
                                    ("kernel:one:test:lib", "named-lib-test")]:
                self.assertEqual([exe for _, exe in build.executables[key]], [root / executable])

    def test_kernel_integration_targets_follow_cargo_suite_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "crates" / "example"
            tests = package / "tests"
            tests.mkdir(parents=True)
            (package / "Cargo.toml").write_text('[package]\nname = "real"\n', encoding="utf-8")
            (tests / "suite_small.rs").write_text('#[path = "member.rs"] mod member;', encoding="utf-8")
            (tests / "member.rs").write_text('#[test] fn check_scope() {}', encoding="utf-8")
            case = {"id": "test", "test": "check_scope", "assertion": "property"}
            self.assertEqual(adversarial._kernel_target(root, case), ("real", "suite_small", "member::"))

    def test_kernel_features_follow_selected_cargo_target_in_both_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "crates" / "example"
            tests = package / "tests"
            tests.mkdir(parents=True)
            (package / "Cargo.toml").write_text(
                '[package]\nname = "real"\n[features]\ndevelopment = []\nspecial = []\n'
                '[[test]]\nname = "suite_small"\nrequired-features = ["special"]\n', encoding="utf-8")
            (tests / "suite_small.rs").write_text('#[path = "member.rs"] mod member;', encoding="utf-8")
            (tests / "member.rs").write_text('#[test] fn check_scope() {}', encoding="utf-8")
            case = {"id": "test", "runner": "kernel", "test": "check_scope", "assertion": "property"}
            spec = {"command": ["cargo", "test"], "directory": ".", "case_args": ["--", "{test}"]}
            self.assertEqual(adversarial._kernel_features(root, case), ["--features", "development,special"])
            build = adversarial.SchemataBuild(root, {"cases": [case], "runners": {"kernel": spec}}, root, {"test"})
            self.assertEqual(build.commands()[0][1], ["cargo", "test", "-p", "real", "--test", "suite_small",
                                                      "--features", "development,special", "--no-run", "--message-format=json"])
            process = mock.Mock(returncode=0)
            process.communicate.return_value = ("test member::check_scope ... ok\n", "")
            with mock.patch.object(adversarial.subprocess, "Popen", return_value=process) as run:
                self.assertEqual(adversarial._run_group(root, "kernel", spec, [case]), {"test": "passed"})
            self.assertIn("development,special", run.call_args.args[0])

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

        def duplicate_mutation(c):
            c["mutations"].append(copy.deepcopy(c["mutations"][0]))

        def unchanged_mutation(c):
            c["mutations"][0]["new"] = c["mutations"][0]["old"]

        def duplicate_catcher(c):
            c["mutations"][0]["caught_by"] *= 2

        def absent_text(c):
            c["mutations"][0]["old"] = "text that is not in the file at all"

        def unknown_catcher(c):
            c["mutations"][0]["caught_by"] = ["no.such.case"]

        def no_catcher(c):
            c["mutations"][0]["caught_by"] = []

        def missing_python_marker(c):
            case = next(case for case in c["cases"] if case["id"] == "ledger.transport_change_changes_identity")
            case.pop("assertion", None)

        def missing_replay(c):
            c["cases"] = [case for case in c["cases"] if case["id"] != "compiler.static_linear_handoff"]

        def missing_development(c):
            c["runners"]["facade"]["command"].remove("development")

        def no_negative(c):
            c["cases"] = [case for case in c["cases"] if case["kind"] != "invalid"]

        for edit in (kind, runner, test, duplicate, no_mutations, duplicate_mutation,
                     unchanged_mutation, duplicate_catcher, absent_text, unknown_catcher,
                     no_catcher, missing_python_marker, no_negative, missing_replay, missing_development):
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

    def test_any_error_in_a_lean_case_module_fails_it_and_a_broken_import_leaves_it_not_run(self):
        name = "AntecedentRust.Framing"
        reports = {
            "/x/rust/AntecedentRust/Framing.lean:483:2: error: `simp` made no progress": "failed",
            "AntecedentRust/Framing.lean:9:4: error(lean.unknownIdentifier): Unknown": "not run",
            "AntecedentRust/Framing.lean:24:0: error: unknown module prefix 'X'": "not run",
            "error: AntecedentRust/Extracted/Framing/Funs.lean:3:1: unsolved goals": "not run",
            "error: AntecedentRust/Framing.lean: bad import 'X'": "not run",
            "Other/AntecedentRust/Framing.lean.bak:1:1: error: x": "not run",
        }
        for output, outcome in reports.items():
            with self.subTest(output):
                self.assertEqual(adversarial._outcomes("aeneas", output, 1, [name]), {name: outcome})
        self.assertEqual(adversarial._outcomes("lean", "", 0, [name]), {name: "passed"})
        proof_failure = "AntecedentRust/Framing.lean:5:2: error: unsolved goals"
        for extra in ("Other.lean:2:1: error: unsolved goals", "error: build failed"):
            self.assertEqual(adversarial._outcomes("aeneas", proof_failure + "\n" + extra, 1, [name]),
                             {name: "not run"})
        self.assertEqual(adversarial._outcomes("aeneas", proof_failure, 0, [name]), {name: "not run"})
        # A diagnostic followed by an abnormal exit is not a completed proof check.
        for code in (2, 124, 137, -9):
            self.assertEqual(adversarial._outcomes("aeneas", proof_failure, code, [name]),
                             {name: "not run"})


    def test_kernel_checkpoint_requires_every_selected_detection(self):
        campaign = {
            "cases": [{"id": "c", "runner": "kernel"}, {"id": "other", "runner": "rust"}],
            "mutations": [{"id": "m", "caught_by": ["c"]}, {"id": "x", "caught_by": ["other"]}],
        }
        plan = mock.Mock(sites={"m": 1}, refused={}, files=["file"])
        schema = mock.Mock(cases={"c": campaign["cases"][0]})
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(adversarial, "_git_text", return_value=""),
            mock.patch.object(adversarial, "load", return_value=campaign),
            mock.patch.object(adversarial, "validate", return_value=[]),
            mock.patch.object(adversarial, "SchemataPlan", return_value=plan),
            mock.patch.object(adversarial, "build_schemata", return_value=(schema, plan)) as build,
        ):
            for baseline, verdict, status in [
                ("passed", ("detected", ["c"]), 0),
                ("failed", ("detected", ["c"]), 1),
                ("passed", ("undetected", []), 1),
                ("passed", ("unexecuted", []), 1),
                ("passed", ("detected", []), 1),
                ("passed", ("detected", ["other"]), 1),
            ]:
                schema.baseline.return_value = {"c": baseline}
                schema.mutants.return_value = {"m": verdict}
                self.assertEqual(adversarial.schemata_report(
                    self.root, build=True, kernel_only=True, base=Path(tmp), jobs=1), status)
                self.assertEqual(build.call_args.args[3], campaign["mutations"][:1])
            plan.sites.clear()
            self.assertEqual(adversarial.schemata_report(
                self.root, build=True, kernel_only=True, base=Path(tmp)), 1)

    def test_python_setup_and_execution_share_a_private_environment(self):
        case = next(c for c in self.campaign["cases"] if c["runner"] == "python")
        with (
            mock.patch.object(adversarial, "prepare", return_value=True) as setup,
            mock.patch.object(adversarial, "_run_group", return_value={}) as run,
        ):
            adversarial.run_cases(self.root, self.campaign, {case["id"]}, {"UV_PROJECT_ENVIRONMENT": "shared"})
        env = setup.call_args.args[-1]
        self.assertEqual(env["UV_PROJECT_ENVIRONMENT"], str(self.root / "target/adversarial-python"))
        self.assertEqual(run.call_args.args[-1], env)

    def test_python_development_diagnostic_uses_unoptimized_test_wrapper(self):
        case = next(c for c in self.campaign["cases"] if c["runner"] == "python")
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(adversarial, "_run_group", return_value={case["id"]: "passed"}) as run, \
             mock.patch.object(adversarial, "setup", return_value=True) as setup:
            environment = Path(tmp) / "environment"
            outcomes = adversarial.run_cases(self.root, self.campaign, {case["id"]},
                                             diagnostic_python_environment=environment)
            self.assertEqual(outcomes[case["id"]], "passed")
            spec = run.call_args.args[2]
            self.assertEqual(spec["command"][:3], ["bash", str(self.root / "scripts/test.sh"), "python"])
            self.assertNotIn("--release", spec["command"])
            env = run.call_args.args[-1]
            self.assertEqual(env["CARGO_PROFILE_TEST_OPT_LEVEL"], "0")
            self.assertEqual(env["PYO3_PYTHON"], str(environment / "bin/python"))
            self.assertIn("'development'", setup.call_args.args[0][-1])
            self.assertEqual(env["ANTECEDENT_SKIP_NATIVE_BUILD"], "0")
            setup.return_value = False
            outcomes = adversarial.run_cases(self.root, self.campaign, {case["id"]},
                                             diagnostic_python_environment=environment)
            self.assertEqual(outcomes[case["id"]], "not run")

    def test_development_mutation_requires_passing_baseline_and_private_environment(self):
        case = {"id": "py", "runner": "python"}
        mutation = {"id": "m", "caught_by": ["py"]}
        campaign = {"cases": [case], "mutations": [mutation]}
        @contextlib.contextmanager
        def source(root, checkout):
            yield checkout, "head"
        with tempfile.TemporaryDirectory() as tmp:
            checkout = Path(tmp) / "checkout"
            checkout.mkdir()
            with mock.patch.object(adversarial, "disposable_source", side_effect=source), \
                 mock.patch.object(adversarial, "load", return_value=campaign), \
                 mock.patch.object(adversarial, "validate", return_value=[]), \
                 mock.patch.object(adversarial, "run_cases", return_value={"py": "passed"}) as baseline, \
                 mock.patch.object(adversarial, "_mutate", return_value=("detected", ["py"])) as mutate:
                self.assertEqual(adversarial.python_dev_mutation(self.root, checkout, "m"), 0)
                environment = baseline.call_args.kwargs["diagnostic_python_environment"]
                self.assertEqual(mutate.call_args.kwargs["diagnostic_python_environment"], environment)
                self.assertFalse(environment.exists())
                campaign["cases"].append({"id": "companion", "runner": "rust"})
                mutation["caught_by"].append("companion")
                baseline.return_value = {"py": "passed", "companion": "passed"}
                mutate.return_value = ("detected", ["companion"])
                self.assertEqual(adversarial.python_dev_mutation(self.root, checkout, "m"), 1)
            with mock.patch.object(adversarial, "disposable_source", side_effect=source), \
                 mock.patch.object(adversarial, "load", return_value=campaign), \
                 mock.patch.object(adversarial, "validate", return_value=[]), \
                 mock.patch.object(adversarial, "run_cases", return_value={"py": "not run"}), \
                 mock.patch.object(adversarial, "_mutate") as mutate:
                self.assertEqual(adversarial.python_dev_mutation(self.root, checkout, "m"), 1)
                mutate.assert_not_called()

    def test_python_runner_consumes_only_its_fresh_report(self):
        case = next(c for c in self.campaign["cases"] if c["runner"] == "python" and c.get("assertion"))
        spec = self.campaign["runners"]["python"]
        source, = adversarial._case_files(self.root, "python", case["test"])
        module = ".".join(source.relative_to(self.root / spec["directory"]).with_suffix("").parts)
        reports = []

        def start(command, **kwargs):
            self.assertNotIn("PYTEST_ADDOPTS", kwargs["env"])
            self.assertNotIn("PYTEST_PLUGINS", kwargs["env"])
            report, = [Path(arg.split("=", 1)[1]) for arg in command if arg.startswith("--junitxml=")]
            self.assertFalse(report.exists())
            if not reports:
                report.write_text(
                    f'<testsuite><testcase classname="{module}" name="{case["test"]}">'
                    f'<failure message="AssertionError: {case["assertion"]}"/></testcase></testsuite>'
                , encoding="utf-8")
            reports.append(report)
            proc = mock.Mock(returncode=1)
            proc.communicate.return_value = ("E   assert fake", "")
            return proc

        env = {"PYTEST_ADDOPTS": "-k unrelated", "PYTEST_PLUGINS": "other"}
        with mock.patch.object(adversarial.subprocess, "Popen", side_effect=start):
            for expected in ("failed", "not run"):
                outcome = adversarial._run_group(self.root, "python", spec, [case], env)
                self.assertEqual(outcome, {case["id"]: expected})
                self.assertFalse(reports[-1].exists())

    def test_pytest_requires_the_selected_assertion_and_a_consistent_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.xml"
            def read(body, code, marker="property:"):
                path.write_text(f'<testsuites><testsuite>{body}</testsuite></testsuites>', encoding="utf-8")
                return adversarial._pytest_outcomes(path, code, ["target"], "tests.example", marker)["target"]
            ok = '<testcase classname="tests.example" name="target"/>'
            failed = '<testcase classname="tests.example" name="target"><failure message="AssertionError: property:">trace</failure></testcase>'
            self.assertEqual(read(ok, 0), "passed")
            self.assertEqual(read(failed, 1), "failed")
            for body, code in [(ok, 1), (failed, 0), (failed, 2), (ok + ok, 0),
                               ('<testcase classname="tests.example" name="target"><error message="setup"/></testcase>', 1),
                               ('<testcase classname="tests.example" name="target"><skipped/></testcase>', 0),
                               ('<testcase classname="tests.example" name="target"><failure message="ValueError: unrelated"/>'
                                '<system-out>E   assert fake</system-out></testcase>', 1),
                               (failed.replace("property:", "other: property:"), 1),
                               (failed.replace("property:", "property: extra"), 1),
                               (failed.replace('name="target"', 'name="other"'), 1)]:
                self.assertEqual(read(body, code), "not run", body)
            self.assertEqual(read(failed, 1, ""), "not run")
            path.write_text("invalid XML", encoding="utf-8")
            self.assertEqual(adversarial._pytest_outcomes(path, 1, ["target"], "tests.example"), {"target": "not run"})
            path.write_text('<testsuite><testcase classname="tests.other" name="target"/></testsuite>', encoding="utf-8")
            self.assertEqual(adversarial._pytest_outcomes(path, 0, ["target"], "tests.example"),
                             {"target": "not run"})
            self.assertEqual(adversarial._outcomes("python", "E assert fake\nFAILED x::target", 1, ["target"]),
                             {"target": "not run"})

    def test_kani_requires_one_selected_harness_and_an_assertion_failure(self):
        def read(output, code):
            return adversarial._outcomes("kani", output, code, ["target"])["target"]

        header = "Checking harness graph::target...\n"
        ok = header + "VERIFICATION:- SUCCESSFUL"
        failed = header + "Failed Checks: assertion failed: a == b\nVERIFICATION:- FAILED"
        self.assertEqual(read(ok, 0), "passed")
        self.assertEqual(read(failed, 1), "failed")
        for text, code in [(ok, 1), (failed, 0), (failed, 2), (failed, -9),
                           (failed.replace("target", "other"), 1), (ok + "\n" + failed, 1),
                           (failed.replace("assertion failed:", "unwinding assertion"), 1),
                           (header + "VERIFICATION:- FAILED", 1)]:
            self.assertEqual(read(text, code), "not run", text)

    def test_unmarked_failure_cannot_mask_a_surviving_property(self):
        campaign = {"cases": [{"id": "legacy"}, {"id": "a", "assertion": "order"},
                              {"id": "b", "assertion": "role"}, {"id": "c", "assertion": "other"}]}
        mutation = {"caught_by": ["legacy", "a", "b"]}
        required = adversarial.required_markers(campaign, mutation)
        self.assertEqual(required, {"a", "b"})
        results = {"legacy": "failed", "a": "failed"}
        self.assertEqual(adversarial._verdict(results, required), ("unexecuted", []))
        results["b"] = "passed"
        self.assertEqual(adversarial._verdict(results, required), ("undetected", []))
        results.update(b="failed", legacy="passed")
        self.assertEqual(adversarial._verdict(results, required), ("detected", ["a", "b"]))

    def test_mutation_verdict_requires_every_catcher_to_run(self):
        self.assertEqual(adversarial._verdict({}), ("unexecuted", []))
        self.assertEqual(adversarial._verdict({"a": "failed", "b": "not run"}), ("unexecuted", []))
        self.assertEqual(adversarial._verdict({"a": "failed", "b": "passed"}), ("detected", ["a"]))
        self.assertEqual(adversarial._verdict({"a": "passed"}), ("undetected", []))

    def test_runner_does_not_count_compile_skip_or_unrelated_failure(self):
        for output, code in [("error: could not compile", 101),
                             ("test suite::target ... ok", 101),
                             ("test suite::target ... ignored", 0),
                             ("test suite::other ... FAILED", 101),
                             ("test suite::target ... FAILED", -1),
                             ("test suite::target ... FAILED", 124),
                             ("test suite::target ... FAILED\nerror: could not compile", 101),
                             ("test suite::target ... FAILED\ntest other::target ... ok", 101),
                             ("test suite::target ... FAILED\ntest other ... FAILED", 101),
                             ("test suite::target ... FAILED", 0)]:
            with self.subTest(output=output):
                self.assertEqual(adversarial._outcomes("rust", output, code, ["target"]),
                                 {"target": "not run"})
    def test_legacy_rust_assertions_bind_to_selected_source(self):
        for runner, directory in (("rust", "assurance/adversarial"),
                                  ("facade", "crates/antecedent")):
            with self.subTest(runner=runner), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                path = root / directory / "tests/law.rs"
                path.parent.mkdir(parents=True)
                path.write_text(
                    '#[test]\nfn target() {\n'
                    '    assert_eq!(1, 2);\n'
                    '    panic!("assertion failed: spoof");\n'
                    '}\n#[test]\nfn sibling() {\n'
                    '    assert_eq!(1, 2);\n}\n'
                , encoding="utf-8")
                def classify(location, message="assertion `left == right` failed", compiled=None):
                    output = ("test suite::target ... FAILED\n---- suite::target stdout ----\n"
                              f"thread 'suite::target' panicked at {location}:\n{message}\n")
                    return adversarial._outcomes(runner, output, 101, ["target"],
                                                 kernel_root=root, compiled=compiled)["target"]

                self.assertEqual(classify("tests/law.rs:3:5"), "failed")
                self.assertEqual(classify(f"{directory}/tests/law.rs:3:5"), "failed")
                self.assertEqual(classify("tests/law.rs:4:5", "assertion failed: spoof"), "not run")
                self.assertEqual(classify("tests/law.rs:8:5"), "not run")
                self.assertEqual(classify("tests/law.rs:3:6"), "not run")
                self.assertEqual(classify("../tests/law.rs:3:5"), "not run")
                self.assertEqual(classify("tests/missing.rs:3:5"), "not run")
                self.assertEqual(classify("tests/law.rs:3:5", "called unwrap"), "not run")
                output = ("test suite::target ... FAILED\n---- suite::target stdout ----\n"
                          "thread 'other::target' panicked at tests/law.rs:3:5:\n"
                          "assertion `left == right` failed\n")
                self.assertEqual(adversarial._outcomes(runner, output, 101, ["target"],
                                                       kernel_root=root), {"target": "not run"})
                shifted = {f"{directory}/tests/law.rs": "\n" + path.read_text(encoding="utf-8")}
                self.assertEqual(classify("tests/law.rs:3:5", compiled=shifted), "not run")
                self.assertEqual(classify("tests/law.rs:4:5", compiled=shifted), "failed")

    def test_legacy_facade_allows_test_only_library_helpers_and_rejects_production(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "crates/antecedent/src"
            src.mkdir(parents=True)
            (src / "lib.rs").write_text(
                '#[cfg(test)] mod helper;\nmod implementation;\n'
                '#[test] fn target() { helper::compare(); }', encoding="utf-8")
            for module in ("helper", "implementation"):
                (src / f"{module}.rs").write_text('pub fn compare() { assert!(false); }', encoding="utf-8")
            for module, expected in (("helper", "failed"), ("implementation", "not run")):
                panic = (f"test target ... FAILED\n---- target stdout ----\n"
                         f"thread 'target' panicked at src/{module}.rs:1:20:\nassertion failed: false")
                self.assertEqual(adversarial._outcomes("facade", panic, 101, ["target"],
                                                      kernel_root=root), {"target": expected})

    def test_legacy_custom_assertion_requires_a_matching_literal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "crates/antecedent/tests/law.rs"
            path.parent.mkdir(parents=True)
            path.write_text(
                '#[test] fn target() {\n'
                '    assert!(items.is_empty(), "unexpected demands: {items:#?}");\n'
                '    assert!(false, "{}", label);\n'
                '    panic!("unexpected demands: {items:#?}");\n'
                '    assert!(false, "fixed label");\n}\n', encoding="utf-8")
            def classify(line, message):
                output = ("test target ... FAILED\n---- target stdout ----\n"
                          f"thread 'target' panicked at tests/law.rs:{line}:5:\n{message}\n")
                return adversarial._outcomes("facade", output, 101, ["target"],
                                             kernel_root=root)["target"]
            self.assertEqual(classify(2, "unexpected demands: ["), "failed")
            self.assertEqual(classify(2, "other demands: ["), "not run")
            self.assertEqual(classify(2, "assertion failed: unrelated"), "not run")
            self.assertEqual(classify(3, "unexpected demands: ["), "not run")
            self.assertEqual(classify(4, "unexpected demands: ["), "not run")
            self.assertEqual(classify(5, "fixed label"), "failed")
            self.assertEqual(classify(5, "fixed label suffix"), "not run")

    def test_legacy_proptest_assertion_uses_inner_location(self):
        for runner, directory in (("rust", "assurance/adversarial"),
                                  ("facade", "crates/antecedent")):
            with self.subTest(runner=runner), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                path = root / directory / "tests/law.rs"
                path.parent.mkdir(parents=True)
                path.write_text(
                    'proptest! {\n    #[test]\n    fn target(x in 0..3) {\n'
                    '        prop_assert_eq!(x, 1);\n'
                    '    }\n    #[test]\n    fn sibling(x in 0..3) {\n'
                    '        prop_assert_eq!(x, 2);\n    }\n}\n'
                , encoding="utf-8")
                def classify(inner="tests/law.rs:4", outer="tests/law.rs:1:1"):
                    output = ("test suite::target ... FAILED\n---- suite::target stdout ----\n"
                              f"thread 'suite::target' panicked at {outer}:\n"
                              "Test failed: assertion failed: `(left == right)`\n"
                              f"  left: `0`,\n right: `1` at {inner}.\n"
                              "minimal failing input: x = 0\n")
                    return adversarial._outcomes(runner, output, 101, ["target"],
                                                 kernel_root=root)["target"]

                self.assertEqual(classify(), "failed")
                self.assertEqual(classify(inner="tests/law.rs:8"), "not run")
                self.assertEqual(classify(inner="tests/law.rs:3"), "not run")
                self.assertEqual(classify(inner="../tests/law.rs:4"), "not run")
                self.assertEqual(classify(outer="tests/missing.rs:1:1"), "not run")

    def test_kernel_custom_message_requires_the_selected_assertion_location(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "crates/example/src/lib.rs"
            path.parent.mkdir(parents=True)
            path.write_text(
                '#[test]\nfn target() {\n'
                '    assert!(matches!(f(1, 2), Ok(_)), "property: {detail}");\n'
                '    panic!("property");\n'
                '    assert!(false, "unrelated: {}", "property");\n'
                '    assert!(false, "{}", "property");\n'
                '    assert!(false, "property_other");\n'
                '}\n#[test]\nfn sibling() { assert!(false, "property"); }\n'
            , encoding="utf-8")

            def verdict(line=3, column=5, file="crates/example/src/lib.rs", message="property: detail"):
                output = ("test target ... FAILED\n---- target stdout ----\n"
                          f"thread 'target' panicked at {file}:{line}:{column}:\n{message}\n")
                return adversarial._outcomes("kernel", output, 101, ["target"],
                                             marker="property", kernel_root=root)["target"]

            self.assertEqual(verdict(), "failed")
            for line in (0, 4, 5, 6, 7, 100):
                self.assertEqual(verdict(line), "not run")
            self.assertEqual(verdict(10, 16), "not run")
            self.assertEqual(verdict(column=6), "not run")
            self.assertEqual(verdict(file="../src/lib.rs"), "not run")
            self.assertEqual(verdict(message="property_other"), "not run")
            self.assertEqual(verdict(message="called unwrap: property"), "not run")

    def test_kernel_comparison_requires_the_compiled_assertion_and_literal_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "crates/example/src/lib.rs"
            path.parent.mkdir(parents=True)
            source = (
                '#[test] fn target() { helper(); }\n'
                'fn helper() {\n'
                '    assert_eq!(f(1, 2), 3, "property: {detail}");\n'
                '    panic!("assertion `left == right` failed: property");\n'
                '    assert_eq!(0, 1, "{}", "property");\n'
                '    assert_ne!(1, 1, "property");\n'
                '}\n'
            )
            path.write_text(source, encoding="utf-8")
            relative = path.relative_to(root).as_posix()
            selected = ("test target ... FAILED\n---- target stdout ----\n"
                        "thread 'target' panicked at " + relative + ":{line}:5:\n"
                        "assertion `left {op} right` failed: {message}\n")

            def verdict(line=3, op="==", message="property", extra="", compiled=None):
                output = extra + selected.format(line=line, op=op, message=message)
                return adversarial._outcomes("kernel", output, 101, ["target"],
                    marker="property", kernel_root=root, compiled=compiled)["target"]

            self.assertEqual(verdict(), "failed")
            self.assertEqual(verdict(message="property: details"), "failed")
            self.assertEqual(verdict(message="property GraphDependent"), "failed")
            for suffix in ("_other", "2", "-other"):
                self.assertEqual(verdict(message="property" + suffix), "not run")
            for line in (4, 5, 6):
                self.assertEqual(verdict(line), "not run")
            self.assertEqual(verdict(6, "!="), "failed")
            for status in ("ok", "ignored"):
                self.assertEqual(verdict(extra=f"test target_helper ... {status}\n"), "not run")
            shifted = {relative: "\n" + source}
            self.assertEqual(verdict(3, compiled=shifted), "not run")
            self.assertEqual(verdict(4, compiled=shifted), "failed")
            output = selected.format(line=3, op="==", message="property")
            self.assertEqual(adversarial._outcomes("kernel", output, 101, ["target"],
                                                   marker="property"), {"target": "not run"})

    def test_kernel_runner_requires_unique_package_and_property_diagnostic(self):
        spec = {"command": ["cargo", "test"], "directory": ".", "case_args": ["--", "{test}"]}
        case = {"id": "test", "test": "target", "assertion": "ordered mismatch:"}
        report = ("test child::target ... FAILED\n---- child::target stdout ----\n"
                  "thread 'child::target' panicked at crates/folder/src/lib.rs:3:4:\n"
                  "assertion `left == right` failed: ordered mismatch: rows")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "crates" / "folder"
            package.mkdir(parents=True)
            (package / "Cargo.toml").write_text('[package]\nname = "real-package"\n', encoding="utf-8")
            source = package / "src/lib.rs"
            integration = package / "tests" / "nested.rs"
            for path in (source, integration):
                path.parent.mkdir(parents=True)
                path.write_text('#[test]\nfn target() {\n   assert_eq!(0, 1, "ordered mismatch: rows");\n}', encoding="utf-8")
            process = mock.Mock(returncode=101)
            with mock.patch.object(adversarial.subprocess, "Popen", return_value=process) as run, \
                 mock.patch.object(adversarial, "_case_files", return_value=(source,)) as resolve:
                process.communicate.return_value = (report, "")
                self.assertEqual(adversarial._run_group(root, "kernel", spec, [case]), {"test": "failed"})
                self.assertEqual(run.call_args.args[0],
                                 ["cargo", "test", "-p", "real-package", "--lib", "--", "target"])
                for wrong in ("other", "unordered", "setup failed for ordered"):
                    with self.subTest(wrong=wrong):
                        process.communicate.return_value = (report.replace("ordered", wrong), "")
                        self.assertEqual(adversarial._run_group(root, "kernel", spec, [case]),
                                         {"test": "not run"})
                resolve.return_value = (source, source)
                run.reset_mock()
                self.assertEqual(adversarial._run_group(root, "kernel", spec, [case]), {"test": "not run"})
                run.assert_not_called()

                report = report.replace("src/lib.rs", "tests/nested.rs")
                resolve.return_value = (integration,)
                process.communicate.return_value = (report, "")
                with mock.patch.object(adversarial, "test_target", return_value=("suite", "nested::")):
                    self.assertEqual(adversarial._run_group(root, "kernel", spec, [case]), {"test": "not run"})
                    process.communicate.return_value = (report.replace("child::", "nested::"), "")
                    self.assertEqual(adversarial._run_group(root, "kernel", spec, [case]), {"test": "failed"})
                    self.assertEqual(run.call_args.args[0],
                                     ["cargo", "test", "-p", "real-package", "--test", "suite", "--", "target"])

    def test_timeout_cannot_count_as_detection(self):
        proc = mock.Mock(pid=123)
        proc.communicate.side_effect = [subprocess.TimeoutExpired("runner", 1), ("", "")]
        spec = {"command": ["runner"], "directory": ".", "timeout": 1}
        with mock.patch.object(adversarial.subprocess, "Popen", return_value=proc), \
             mock.patch.object(adversarial.os, "killpg"):
            self.assertEqual(adversarial._run_group(Path("."), "rust", spec,
                             [{"id": "a", "test": "target"}]), {"a": "not run"})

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
                           "property": "admission", "caught_by": ["a"]},
                          {"id": "m2", "file": "crates/one/src/lib.rs", "old": "beta", "new": "x",
                           "property": "admission", "caught_by": ["b"]},
                          {"id": "m3", "file": "crates/two/src/lib.rs", "old": "gamma", "new": "x",
                           "property": "admission", "caught_by": ["c"]}],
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

    def test_dirty_checkout_after_mutant_never_keeps_detection(self):
        original = self.stub_run_cases
        def dirty(root, campaign, only=None, env=None, done=None):
            result = original(root, campaign, only, env, done)
            if result.get("a") == "failed":
                (root / "crates/two/src/lib.rs").write_text("unexpected edit\n", encoding="utf-8")
            return result
        with mock.patch.object(adversarial, "run_cases", side_effect=dirty), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            _, results = adversarial.run_campaign(self.root, self.campaign, {"a"}, {"m1"},
                                                   workers=1, base=self.base, keep=False,
                                                   schemata=False)
        self.assertEqual(results["m1"], ("unexecuted", []))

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


FIXTURE = r"""
pub const fn limit() -> u32 { 3 }

pub struct Wire {
    pub n_draws: u64,
}

macro_rules! twice {
    ($x:expr) => {{ fn inner() -> u32 { 2 } $x * inner() }};
}

/// Doc comments, `{` braces in comments and strings, raw strings, lifetimes and chars.
pub fn score<'a>(xs: &'a [f64], label: &str) -> Result<f64, String> {
    // a { brace in a comment
    let sep = '{';
    let raw = r#"he said "}" "#;
    if xs.is_empty() || label.len() < 2 {
        return Err(format!("no values for {label} \
                            ({sep}{raw})"));
    }
    let message = "two
lines";
    let total: f64 = xs.iter().sum();
    'outer: for x in xs {
        if *x < 0.0 { break 'outer; }
    }
    Ok(total / xs.len() as f64 + message.len() as f64 * 0.0)
}

impl Wire {
    pub fn draws(&self) -> u64 {
        fn clamp(n: u64) -> u64 { n.min(10) }
        let n = clamp(self.n_draws);
        match n {
            0 => 1,
            k => k * 2,
        }
    }
}
"""

SHAPES = {
    "operator": ("label.len() < 2", "label.len() <= 2"),
    "condition": ("xs.is_empty() || ", "false || "),
    "statement_dropped": ("        if *x < 0.0 { break 'outer; }\n", ""),
    "statement_added": ("let total: f64 = xs.iter().sum();", "let total: f64 = xs.iter().sum::<f64>() + 1.0;"),
    "returned_value": ("Ok(total / xs.len() as f64", "Ok(total * xs.len() as f64"),
    "match_arm": ("0 => 1,", "0 => 0,"),
    "nested_function": ("n.min(10)", "n.max(10)"),
    "outer_of_nested": ("k => k * 2,", "k => k + 2,"),
    "literal": ('"two\nlines"', '"two\nlines!"'),
}
REFUSED = {
    "const_fn": ("{ 3 }", "{ 4 }"),
    "field": ("pub n_draws: u64,", "#[serde(skip)]\n    pub n_draws: u64,"),
    "macro": ("{ 2 }", "{ 3 }"),
    "comment_only": ("// a { brace in a comment", "// another comment"),
}


class SchemataTest(unittest.TestCase):
    """Mutant schemata: with a mutation's switch set the rewritten file is that textual mutant,
    token for token; with no switch set it is the original; line numbers do not move."""

    def test_kernel_guard_hit_is_per_invocation_and_must_match_switch(self):
        build = adversarial.SchemataBuild(Path("."), {"cases": [], "runners": {}}, Path("."), set())
        paths = []
        def invoke(hit):
            def start(*args, **kwargs):
                path = Path(kwargs["env"][adversarial.SCHEMATA_HIT])
                paths.append(path)
                proc = mock.Mock(returncode=101)
                def communicate(timeout):
                    if hit is not None:
                        path.write_text(hit, encoding="utf-8")
                    return "test target ... FAILED", ""
                proc.communicate.side_effect = communicate
                return proc
            with mock.patch.object(adversarial.subprocess, "Popen", side_effect=start):
                return build._invoke(Path("exe"), Path("."), ["target"], 42, 30, require_hit=True)
        self.assertEqual(invoke("42")[1], 101)
        self.assertEqual(invoke(None)[1], -1)
        self.assertEqual(invoke("41")[1], -1)
        self.assertEqual(len(set(paths)), 3)
        self.assertTrue(all(not path.exists() for path in paths))

    def test_unobserved_guard_cannot_be_a_detection(self):
        self.assertEqual(adversarial._verdict({"target": "not run"}), ("unexecuted", []))
        self.assertIn("create_new(true)", adversarial.SCHEMATA_HELPER)
        self.assertIn(adversarial.SCHEMATA_HIT, adversarial.SCHEMATA_HELPER)

    def test_colliding_switches_are_both_refused(self):
        mutations = [{"id": name, "file": "crates/example/src/lib.rs", "caught_by": ["a"]}
                     for name in ("one", "two")]
        with mock.patch.object(adversarial, "schema_switch", return_value=7), \
             mock.patch.object(adversarial, "_included_sources", return_value=set()):
            plan = adversarial.SchemataPlan(Path("."), mutations)
        self.assertEqual(set(plan.refused), {"one", "two"})
        self.assertFalse(plan.sites)

    def mutants(self, shapes):
        out = {}
        for name, (old, new) in shapes.items():
            self.assertEqual(FIXTURE.count(old), 1, name)
            out[name] = FIXTURE.replace(old, new, 1)
        return out

    def test_each_switch_is_its_textual_mutant_and_no_switch_the_original(self):
        mutants = self.mutants(SHAPES)
        rewritten, sites, refused = adversarial.schematize(FIXTURE, mutants)
        self.assertEqual(refused, {})
        self.assertEqual(set(sites), set(SHAPES))
        tokens = adversarial._token_texts
        self.assertEqual(tokens(adversarial.resolve_schemata(rewritten, 0)), tokens(FIXTURE))
        for name, mutant in mutants.items():
            with self.subTest(name):
                on = adversarial.resolve_schemata(rewritten, adversarial.schema_switch(name))
                self.assertEqual(tokens(on), tokens(mutant))
                self.assertNotEqual(tokens(on), tokens(FIXTURE))
        self.assertEqual(rewritten.count("\n"), FIXTURE.count("\n"), "line numbers must not move")
        for before, after in zip(FIXTURE.splitlines(), rewritten.splitlines(), strict=False):
            # Only a guarded body's first line (the guards) and last line (one more brace) change.
            self.assertTrue(after == before or "__antecedent_mutant" in after
                            or after.replace("}}", "}", 1) == before, (before, after))

    def test_each_mutation_alone_matches_too(self):
        for name, mutant in self.mutants(SHAPES).items():
            with self.subTest(name):
                rewritten, sites, refused = adversarial.schematize(FIXTURE, {name: mutant})
                self.assertEqual((set(sites), refused), ({name}, {}))
                switch = adversarial.schema_switch(name)
                self.assertEqual(adversarial._token_texts(adversarial.resolve_schemata(rewritten, switch)),
                                 adversarial._token_texts(mutant))
                self.assertEqual(adversarial._token_texts(adversarial.resolve_schemata(rewritten, switch + 1)),
                                 adversarial._token_texts(FIXTURE))

    def test_an_edit_outside_a_runtime_function_body_is_refused(self):
        rewritten, sites, refused = adversarial.schematize(FIXTURE, self.mutants(REFUSED))
        self.assertEqual(sites, {})
        self.assertEqual(rewritten, FIXTURE)
        self.assertEqual(refused, {
            "const_fn": "the mutated function is a const fn",
            "field": "the mutation is not inside a function body",
            "macro": "the mutated function is inside a macro",
            "comment_only": "the mutation changes no token",
        })

    def test_a_multi_line_string_keeps_its_value_on_one_line(self):
        self.assertEqual(adversarial.one_line('"a\nb"'), '"a\\nb"')
        self.assertEqual(adversarial.one_line('"a \\\n     b"'), '"a b"')
        self.assertEqual(adversarial.one_line('"a\\\\"'), '"a\\\\"')
        self.assertEqual(adversarial.one_line('r"a\nb"'), 'r"a\nb"')

    def test_missing_source_index_does_not_allow_switches(self):
        with mock.patch.object(adversarial.subprocess, "run") as grep:
            grep.return_value = mock.Mock(returncode=128, stderr="no repository")
            with self.assertRaisesRegex(ValueError, "cannot check embedded"):
                adversarial._included_sources(Path("."))
            grep.return_value = mock.Mock(returncode=1, stdout="")
            self.assertEqual(adversarial._included_sources(Path(".")), set())

    def test_every_committed_rust_mutation_schematizes_exactly(self):
        campaign = adversarial.load(REPO_ROOT)
        runner = {case["id"]: case["runner"] for case in campaign["cases"]}
        eligible = [m for m in campaign["mutations"]
                    if all(runner[c] in adversarial.SCHEMATA_RUNNERS for c in m["caught_by"])]
        plan = adversarial.SchemataPlan(REPO_ROOT, eligible)
        self.assertGreater(len(plan.sites), 0.9 * len(eligible))
        tokens = adversarial._token_texts
        for name, text in plan.files.items():
            original = (REPO_ROOT / name).read_text(encoding="utf-8")
            with self.subTest(name):
                self.assertEqual(text.count("\n") - original.count("\n"),
                                 text.count(adversarial.SCHEMATA_HELPER) * adversarial.SCHEMATA_HELPER.count("\n"))
                self.assertEqual(tokens(adversarial.resolve_schemata(text, 0)), tokens(original))
        by_id = {m["id"]: m for m in eligible}
        for mid, (name, switch, _body, _chain) in plan.sites.items():
            mutation = by_id[mid]
            original = (REPO_ROOT / name).read_text(encoding="utf-8")
            mutant = original.replace(mutation["old"], mutation["new"], 1)
            with self.subTest(mid):
                self.assertEqual(tokens(adversarial.resolve_schemata(plan.files[name], switch)), tokens(mutant))

    def test_a_compiler_error_is_attributed_to_the_mutant_body_or_its_chain(self):
        mutants = self.mutants({k: SHAPES[k] for k in ("operator", "condition", "match_arm")})
        rewritten, sites, _ = adversarial.schematize(FIXTURE, mutants)
        plan = adversarial.SchemataPlan.__new__(adversarial.SchemataPlan)
        plan.sites = {mid: ("f.rs", adversarial.schema_switch(mid), body, chain)
                      for mid, (body, chain) in sites.items()}
        body = sites["operator"][0]
        self.assertEqual(plan.attribute_error([("f.rs", body[0] + 1, body[0] + 2)]), {"operator"})
        chain = sites["operator"][1]
        self.assertEqual(plan.attribute_error([("f.rs", chain[1] - 2, chain[1] - 1)]), {"operator", "condition"})
        self.assertEqual(plan.attribute_error([("f.rs", 0, 1)]), set())
        self.assertEqual(plan.attribute_error([("g.rs", body[0] + 1, body[0] + 2)]), set())

    def test_the_copy_is_synced_writing_only_what_changed(self):
        tmp = Path(tempfile.mkdtemp(prefix="schemata-test-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        root, copy = tmp / "repo", tmp / "copy"
        (root / "src").mkdir(parents=True)
        (root / "src/a.rs").write_text("fn a() {}\n", encoding="utf-8")
        (root / "src/b.rs").write_text("fn b() {}\n", encoding="utf-8")
        _git(root, "init", "-q")
        _git(root, "add", "-A")
        _git(root, "commit", "-q", "-m", "fixture")
        head = _git(root, "rev-parse", "HEAD").strip()
        copy.mkdir()
        self.assertEqual(adversarial.sync_copy(root, head, copy, {"src/a.rs": "fn a() { 1; }\n"}), 2)
        self.assertEqual((copy / "src/a.rs").read_text(encoding="utf-8"), "fn a() { 1; }\n")
        self.assertEqual((copy / "src/b.rs").read_text(encoding="utf-8"), "fn b() {}\n")
        self.assertEqual(adversarial.sync_copy(root, head, copy, {"src/a.rs": "fn a() { 1; }\n"}), 0)
        # After the build the commit's text is shown; the next sync puts the schema back with the
        # time it was built at, so nothing is rebuilt.
        built_at = (copy / "src/a.rs").stat().st_mtime_ns
        adversarial.show_originals(root, head, copy, {"src/a.rs": "fn a() { 1; }\n"})
        self.assertEqual((copy / "src/a.rs").read_text(encoding="utf-8"), "fn a() {}\n")
        self.assertEqual(adversarial.sync_copy(root, head, copy, {"src/a.rs": "fn a() { 1; }\n"}), 0)
        self.assertEqual((copy / "src/a.rs").read_text(encoding="utf-8"), "fn a() { 1; }\n")
        self.assertEqual((copy / "src/a.rs").stat().st_mtime_ns, built_at)
        adversarial.show_originals(root, head, copy, {"src/a.rs": "fn a() { 1; }\n"})
        self.assertEqual(adversarial.sync_copy(root, head, copy, {"src/a.rs": "fn a() { 2; }\n"}), 1)
        self.assertEqual((copy / "src/a.rs").read_text(encoding="utf-8"), "fn a() { 2; }\n")
        (root / "src/b.rs").write_text("fn b() { 2; }\n", encoding="utf-8")
        (root / "src/a.rs").unlink()
        _git(root, "add", "-A")
        _git(root, "commit", "-q", "-m", "next")
        head = _git(root, "rev-parse", "HEAD").strip()
        self.assertEqual(adversarial.sync_copy(root, head, copy, {}), 1)
        self.assertFalse((copy / "src/a.rs").exists())
        self.assertEqual((copy / "src/b.rs").read_text(encoding="utf-8"), "fn b() { 2; }\n")


class SchemataRunTest(unittest.TestCase):
    """`run_campaign` sends schematized mutations to the schemata build and the rest one by one."""

    def test_schematized_mutations_never_reach_a_worktree(self):
        campaign = {
            "runners": {"rust": {}, "kani": {}},
            "cases": [{"id": "a", "runner": "rust", "test": "fixture_case_a"},
                      {"id": "k", "runner": "kani", "test": "fixture_case_k"}],
            "mutations": [{"id": "s", "file": "f.rs", "caught_by": ["a"]},
                          {"id": "t", "file": "f.rs", "caught_by": ["a"]},
                          {"id": "u", "file": "f.rs", "caught_by": ["k"]}],
        }
        calls = []

        class Plan:
            sites = {"s": ("f.rs", 7, (0, 1), (0, 2))}
            refused = {"t": "the mutation is not inside a function body"}

            def __init__(self, *args, **kwargs):
                pass

        class Build:
            def baseline(self, jobs, progress):
                calls.append(("schemata cases",))
                progress.case_group(["a"])
                return {"a": "passed"}

            def mutants(self, mutations, plan, jobs, progress):
                calls.append(("schemata", [m["id"] for m in mutations]))
                return {m["id"]: ("detected", ["a"]) for m in mutations}

        def in_worktrees(root, head, checkouts, groups, run, progress):
            calls.append(("worktrees", groups))
            if not isinstance(groups[0][0], dict):
                for group in groups:
                    run(0, Path("unused"), group)

        def mutate(*args, **kwargs):
            raise AssertionError("no textual mutation runs here")

        root = REPO_ROOT
        with mock.patch.object(adversarial, "validate", return_value=[]), \
                mock.patch.object(adversarial, "_git_text",
                                  side_effect=lambda r, *a: "" if a[0] == "status" else "abc"), \
                mock.patch.object(adversarial, "SchemataPlan", Plan), \
                mock.patch.object(adversarial, "build_schemata", return_value=(Build(), Plan())), \
                mock.patch.object(adversarial, "disposable_checkouts", return_value=[]), \
                mock.patch.object(adversarial, "_in_worktrees", side_effect=in_worktrees), \
                mock.patch.object(adversarial, "run_cases", side_effect=lambda r, c, only, env=None,
                                  done=None: dict.fromkeys(only, "passed")), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            outcomes, results = adversarial.run_campaign(root, campaign, {"a", "k"}, {"s", "t", "u"},
                                                         base=Path(tempfile.gettempdir()) / "unused",
                                                         interval=3600)
        self.assertEqual(calls[0], ("schemata cases",))
        self.assertEqual(calls[1], ("worktrees", [["k"]]))
        self.assertEqual(calls[2], ("schemata", ["s"]))
        self.assertEqual(sorted(m["id"] for g in calls[3][1] for m in g), ["t", "u"])
        self.assertEqual(results["s"], ("detected", ["a"]))


class MutationPropertyTest(unittest.TestCase):
    """Every mutation names one property; the edit's own tokens may rule it out."""

    @classmethod
    def setUpClass(cls):
        cls.root = REPO_ROOT
        cls.campaign = adversarial.load(cls.root)

    def mutation(self, old, new, prop, file="crates/demo/src/lib.rs", **extra):
        return {"id": "m", "file": file, "old": old, "new": new, "property": prop, "caught_by": ["c"], **extra}

    def errors(self, old, new, prop, file="crates/demo/src/lib.rs", text=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / file).parent.mkdir(parents=True, exist_ok=True)
            (root / file).write_text(text if text is not None else old, encoding="utf-8")
            return adversarial.property_errors(root, self.mutation(old, new, prop, file))

    def test_every_committed_mutation_has_one_known_property(self):
        mutations = self.campaign["mutations"]
        self.assertTrue(all(m["property"] in adversarial.PROPERTIES for m in mutations))
        self.assertEqual(adversarial.errors(self.root), [])
        self.assertEqual(len(adversarial.PROPERTIES), 16)

    def test_a_missing_unknown_repeated_or_extra_field_is_refused(self):
        broken = copy.deepcopy(self.campaign)
        del broken["mutations"][0]["property"]
        broken["mutations"][1]["property"] = "vibes"
        broken["mutations"][2]["property"] = ["order", "order"]
        broken["mutations"][3]["colour"] = "red"
        errors = adversarial.validate(self.root, broken)
        ids = [m["id"] for m in broken["mutations"][:4]]
        self.assertIn(f"{ids[0]}: missing field 'property'", errors)
        self.assertTrue(any(e.startswith(f"{ids[1]}: property 'vibes' is not one of") for e in errors))
        self.assertTrue(any(e.startswith(f"{ids[2]}: a mutation names one property") for e in errors))
        self.assertIn(f"{ids[3]}: unknown field 'colour'", errors)

    def test_a_declared_property_the_edit_cannot_break_fails_validation(self):
        broken = copy.deepcopy(self.campaign)
        target = next(m for m in broken["mutations"] if m["property"] == "admission")
        target["property"] = "comparator"
        errors = adversarial.validate(self.root, broken)
        self.assertTrue(any(e.startswith(f"{target['id']}: a comparator mutation") for e in errors))

    def test_order_touches_an_ordering_token_or_lies_in_a_function_that_orders(self):
        self.assertEqual(self.errors("fn f() { v.sort(); }", "fn f() { }", "order"), [])
        self.assertEqual(self.errors("fn f() { v.iter().cmp(w) }", "fn f() { v.iter().rev() }", "order"), [])
        self.assertEqual(self.errors("fn f() { w.u32_multiset(a); }", "fn f() { w.u32s(&a); }", "order"), [])
        guarded = "fn f(v: &mut Vec<u8>, old: bool) { if old { v.sort(); } }"
        self.assertEqual(self.errors("if old {", "if !old {", "order", text=guarded), [])
        self.assertTrue(self.errors("fn f() { a + 1 }", "fn f() { a + 2 }", "order"))
        self.assertTrue(self.errors("fn f() { w.text(a); }", "fn f() { }", "order"))

    def test_multiplicity_touches_deduplication_membership_or_a_count(self):
        for old, new in (("v.dedup();", ""), ("seen.insert(x)", "true"), ("v.retain(|x| keep(x));", ""),
                         ("n == v.len()", "true"), ("set.contains(&x)", "false")):
            with self.subTest(old=old):
                self.assertEqual(self.errors(f"fn f() {{ {old} }}", f"fn f() {{ {new} }}", "multiplicity"), [])
        self.assertTrue(self.errors("fn f() { w.word(1); }", "fn f() { w.word(2); }", "multiplicity"))

    def test_omission_deletes_tokens_without_writing_anything_new(self):
        self.assertEqual(self.errors("w.word(1).text(a);", "w.word(1);", "omission"), [])
        self.assertEqual(self.errors("w.reals(&v);", "w.reals(&[]);", "omission"), [])
        self.assertEqual(self.errors("w.real(p);", "w.real(p * 0.0);", "omission"), [])
        self.assertEqual(self.errors("w.word(u64::from(m));", "w.word(0);", "omission"), [])
        self.assertTrue(self.errors("w.word(1);", "w.word(1); w.word(2);", "omission"), "nothing deleted")
        self.assertTrue(self.errors("w.text(a);", "w.digest(extra(a));", "omission"), "a new call")
        self.assertTrue(self.errors("w.real(p);", "w.real(p + 1.0);", "omission"))

    def test_comparator_is_planted_in_test_or_law_helper_code(self):
        old, new = "a.digest == b.digest", "a.digest == a.digest"
        self.assertEqual(self.errors(old, new, "comparator", "crates/demo/tests/laws.rs"), [])
        self.assertEqual(self.errors(old, new, "comparator", "crates/demo/src/identity_collection_laws.rs"), [])
        in_tests = "fn prod() {}\n#[cfg(test)]\nmod tests {\n    fn t() { assert!(a.digest == b.digest); }\n}\n"
        self.assertEqual(self.errors(old, new, "comparator", "crates/demo/src/lib.rs", text=in_tests), [])
        production = "fn prod() { assert!(a.digest == b.digest); }\n#[cfg(test)]\nmod tests {}\n"
        self.assertTrue(self.errors(old, new, "comparator", "crates/demo/src/lib.rs", text=production))

    def test_undecidable_properties_pass_as_declared(self):
        for prop in ("membership", "association", "representation", "framing", "graph", "elevation",
                     "premise", "stale_authority", "restoration", "propagation", "recomputation",
                     "admission"):
            with self.subTest(prop=prop):
                self.assertEqual(self.errors("a + 1", "a + 2", prop), [])


FIXTURE_SITE = """\
use antecedent_core::CanonicalWriter;

pub struct Item {
    pub a: u64,
    pub names: Vec<String>,
}

pub fn unrelated() -> u64 {
    1
}

pub fn write_it(item: &Item, writer: &mut CanonicalWriter) -> u64 {
    writer.word(item.a);
    debug_assert!(item.a < 10);
    assert!(item.a < 100);
    let tmp = item.a + 1;
    for name in &item.names {
        writer.text(name);
    }
    item.helper().encode(writer);
    let mut words = Vec::new();
    words.push(tmp);
    other(writer, &words);
    println!("done");
    writer.word(7);
    writer.word(7);
    let _ = tmp;
    tmp
}

pub fn no_writer(item: &Item) -> u64 {
    item.a;
    item.a
}
"""


def fixture_repository(root: Path, source: str = FIXTURE_SITE, entered=("unit:crates/demo/tests/t.rs::enters",)):
    files = {
        "crates/demo/src/lib.rs": source,
        "crates/demo/tests/t.rs": "#[test]\nfn enters() {}\n#[test]\nfn misses() {}\n",
        "assurance/identity/identity_sites.toml": (
            '[[sites]]\nid = "demo.write_it"\nfile = "crates/demo/src/lib.rs"\nitem = "fn:write_it#0"\n'
            '[[sites]]\nid = "demo.no_writer"\nfile = "crates/demo/src/lib.rs"\nitem = "fn:no_writer#0"\n'),
        "assurance/identity/standing_sites.toml": "sites = []\n",
        "assurance/identity/site_bindings.toml": "[execution]\n" + "".join(
            f'"{selector}" = [["crates/demo/src/lib.rs", "fn:write_it#0"]]\n' for selector in entered)
            + '"unit:crates/demo/tests/t.rs::misses" = [["crates/demo/src/lib.rs", "fn:unrelated#0"]]\n'
            + '"unit:python/src/lib.rs::py" = [["crates/demo/src/lib.rs", "fn:write_it#0"]]\n',
    }
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")


class GeneratedMutationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="adversarial-generated-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.addCleanup(adversarial._site_sources.cache_clear)
        self.addCleanup(adversarial._bindings.cache_clear)

    def derive(self, source=FIXTURE_SITE, **kwargs):
        fixture_repository(self.tmp, source, **kwargs)
        adversarial._site_sources.cache_clear()
        adversarial._bindings.cache_clear()
        return adversarial.generated_mutations(self.tmp)

    @staticmethod
    def deleted(mutation):
        return mutation["old"].replace(mutation["new"], "", 1).strip() if mutation["new"] else mutation["old"].strip()

    def test_only_statements_that_write_to_the_identity_qualify(self):
        mutations = self.derive()
        deleted = sorted(self.deleted(m).split("\n")[-1].strip() for m in mutations)
        self.assertEqual(sorted(m["site"] for m in mutations), ["identity/demo.write_it"] * len(mutations))
        for expected in ("writer.word(item.a);", "writer.text(name);", "item.helper().encode(writer);",
                         "other(writer, &words);", "words.push(tmp);"):
            self.assertTrue(any(expected in text for text in deleted), (expected, deleted))
        for excluded in ("debug_assert!", "assert!(item.a < 100)", "let tmp", "println!", "let _ = tmp",
                         "item.a;", "tmp"):
            self.assertFalse(any(text.startswith(excluded) or text == excluded for text in deleted), excluded)
        self.assertEqual(len(mutations), 7, "two identical writes are two mutations")

    def test_each_mutation_deletes_exactly_one_statement_and_applies_once(self):
        mutations = self.derive()
        text = (self.tmp / "crates/demo/src/lib.rs").read_text(encoding="utf-8")
        for mutation in mutations:
            self.assertEqual(text.count(mutation["old"]), 1, mutation["id"])
            mutated = text.replace(mutation["old"], mutation["new"], 1)
            removed, added = adversarial._changed_tokens(text, mutated)
            self.assertEqual(added, [], mutation["id"])
            self.assertTrue(removed and removed[-1] == ";", mutation["id"])
            start, end = adversarial.mutated_function_span(text, mutation["old"], mutation["new"])
            self.assertIn("write_it", text[start - 120:start], "the function body is the unit")
            self.assertEqual(adversarial._field_errors(mutation), [])
            self.assertEqual(adversarial.property_errors(self.tmp, mutation), [])
            self.assertEqual(mutation["property"], "omission")
            self.assertEqual(mutation["generated"], "omission")

    def test_ids_name_the_statement_and_survive_an_unrelated_edit(self):
        before = {m["id"] for m in self.derive()}
        for mutation_id in before:
            self.assertRegex(mutation_id, r"^generated\.omission\.demo\.write_it\.[0-9a-f]{12}$")
        digest = adversarial._statement_digest(["writer", ".", "text", "(", "name", ")", ";"], 0)
        self.assertIn(f"generated.omission.demo.write_it.{digest}", before)
        edited = FIXTURE_SITE.replace("pub fn unrelated() -> u64 {\n    1\n}",
                                      "// a comment\npub fn unrelated() -> u64 {\n    2 + 2\n}\npub fn extra() {}")
        self.assertEqual({m["id"] for m in self.derive(edited)}, before)
        edited = FIXTURE_SITE.replace("    writer.word(item.a);\n", "    writer.word(item.a);\n    writer.word(9);\n")
        after = {m["id"] for m in self.derive(edited)}
        self.assertEqual(after - before, {f"generated.omission.demo.write_it."
                                          f"{adversarial._statement_digest(['writer', '.', 'word', '(', '9', ')', ';'], 0)}"})
        self.assertEqual(before - after, set())

    def test_catchers_are_the_selectors_that_entered_the_site(self):
        mutations = self.derive(entered=("unit:crates/demo/tests/t.rs::enters",
                                         "unit:crates/demo/src/lib.rs::inner"))
        for mutation in mutations:
            self.assertEqual(mutation["caught_by"], ["generated.case.unit:crates/demo/src/lib.rs::inner",
                                                    "generated.case.unit:crates/demo/tests/t.rs::enters"])
        case = adversarial.generated_case("unit:crates/demo/tests/t.rs::enters")
        self.assertEqual(case, {"id": "generated.case.unit:crates/demo/tests/t.rs::enters", "kind": "changing",
                                "runner": "kernel", "test": "enters", "source": "crates/demo/tests/t.rs",
                                "generated": True})
        self.assertNotIn("assertion", case)
        self.assertTrue(adversarial._generated_case_declared(self.tmp, case))
        self.assertFalse(adversarial._generated_case_declared(
            self.tmp, adversarial.generated_case("unit:crates/demo/tests/t.rs::absent")))

    def test_a_site_nothing_entered_is_unexecuted_and_listed(self):
        mutations = self.derive(entered=())
        self.assertTrue(mutations)
        self.assertTrue(all(m["caught_by"] == [] for m in mutations))
        self.assertEqual(adversarial.site_gaps(self.tmp), ["demo.no_writer", "demo.write_it"])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            adversarial.generated_report(self.tmp, listing=True)
        self.assertIn("2 identity site(s) with no entering selector", out.getvalue())
        self.assertIn("  demo.write_it", out.getvalue())
        self.assertIn("generated.omission.demo.write_it.", out.getvalue())

    def test_an_unexecuted_mutation_is_neither_compiled_nor_skipped_silently(self):
        runner_of = {"generated.case.x": "kernel"}
        gap = {"id": "g", "generated": "omission", "caught_by": []}
        self.assertFalse(adversarial._schematized(gap, runner_of))
        self.assertTrue(adversarial._schematized({**gap, "caught_by": ["generated.case.x"]}, runner_of))
        self.assertEqual(adversarial._generated_verdict({}), ("unexecuted", []))
        self.assertEqual(adversarial._generated_verdict({"a": "passed", "b": "passed"}), ("undetected", []))
        self.assertEqual(adversarial._generated_verdict({"a": "passed", "b": "not run"}), ("inconclusive", []))
        self.assertEqual(adversarial._generated_verdict({"a": "not run", "b": "failed"}), ("detected", ["b"]))

    def test_a_generated_catcher_needs_an_assertion_macro_not_a_panic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "crates/example/src/lib.rs"
            path.parent.mkdir(parents=True)
            path.write_text('#[test] fn target() { helper(); }\n'
                            'fn helper() {\n'
                            '    assert_eq!(1, 2);\n'
                            '    panic!("assertion `left == right` failed");\n'
                            '    let _ = None::<u8>.unwrap();\n'
                            '    assert!(false);\n'
                            '    debug_assert!(false);\n'
                            '}\n', encoding="utf-8")
            report = ("test target ... FAILED\n---- target stdout ----\n"
                      "thread 'target' panicked at crates/example/src/lib.rs:{line}:{column}:\n{message}\n")

            def verdict(line, column=5, message="assertion `left == right` failed\n  left: 1\n right: 2"):
                return adversarial._outcomes("kernel", report.format(line=line, column=column, message=message),
                                             101, ["target"], marker=None, kernel_root=root,
                                             source=path)["target"]

            self.assertEqual(verdict(3), "failed")
            self.assertEqual(verdict(6, message="assertion failed: false"), "failed")
            self.assertEqual(verdict(4), "not run", "a panic is not an assertion")
            self.assertEqual(verdict(5), "not run", "an unwrap is not an assertion")
            self.assertEqual(verdict(7), "not run", "a debug assertion is not an assertion")
            self.assertEqual(verdict(3, column=6), "not run")
            # A marker-less kernel case is a refusal unless it is a generated case.
            self.assertEqual(adversarial._outcomes("kernel", report.format(line=3, column=5, message="m"), 101,
                                                   ["target"], marker="", kernel_root=root), {"target": "not run"})


class StrengthAndResultsTest(unittest.TestCase):
    CASES = [{"id": "r", "runner": "rust", "test": "t"}, {"id": "k", "runner": "kernel", "test": "t"},
             {"id": "kani", "runner": "kani", "test": "t"}, {"id": "lean", "runner": "lean", "test": "m"},
             {"id": "aeneas", "runner": "aeneas", "test": "m"}, {"id": "py", "runner": "python", "test": "t"}]

    def strength(self, caught, detected, schematized):
        campaign = {"cases": self.CASES}
        mutation = {"caught_by": caught}
        return adversarial.execution_strength(campaign, mutation, detected, schematized)

    def test_strength_is_how_the_detection_was_obtained(self):
        self.assertEqual(self.strength(["r"], ["r"], True), "switch_hit")
        self.assertEqual(self.strength(["k"], ["k"], True), "switch_hit")
        self.assertEqual(self.strength(["r"], ["r"], False), "textual")
        for runner in ("kani", "lean", "aeneas"):
            self.assertEqual(self.strength([runner], [runner], False), "formal")
        self.assertEqual(self.strength(["py"], ["py"], False), "python")

    def test_strength_is_never_upgraded(self):
        # Mixed detectors take the weakest; a textual rebuild is never a switch hit, whatever else
        # was caught; an undetected mutation reports how its catchers would have run.
        self.assertEqual(self.strength(["r", "kani"], ["r", "kani"], False), "textual")
        self.assertEqual(self.strength(["py", "kani"], ["py", "kani"], False), "python")
        self.assertEqual(self.strength(["r", "k"], ["k"], True), "switch_hit")
        self.assertEqual(self.strength(["r"], [], False), "textual")
        self.assertEqual(self.strength(["r"], [], True), "switch_hit")
        self.assertEqual(self.strength([], [], True), "textual")
        self.assertEqual(adversarial.STRENGTHS[0], "textual")

    def test_a_textual_run_reports_textual_strength(self):
        test = CampaignRunTest("test_each_case_and_mutation_runs_once_and_never_in_the_source_checkout")
        test.setUp()
        try:
            strengths = {}
            with mock.patch.object(adversarial, "run_cases", test.stub_run_cases), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                adversarial.run_campaign(test.root, test.campaign, {"a", "b", "c"}, {"m1", "m2", "m3"},
                                         workers=2, base=test.base, keep=False, schemata=False,
                                         strengths=strengths)
            self.assertEqual(strengths, {"m1": "textual", "m2": "textual", "m3": "textual"})
        finally:
            test.doCleanups()

    def fixture(self):
        tmp = Path(tempfile.mkdtemp(prefix="adversarial-results-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        files = {"crates/one/src/lib.rs": "alpha\n", "assurance/adversarial/tests/first.rs": "fn case_a() {}\n",
                 "assurance/adversarial/adversarial_campaign.toml": "# campaign\n"}
        for name, text in files.items():
            (tmp / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp / name).write_text(text, encoding="utf-8")
        campaign = {"runners": {"rust": {}}, "cases": [{"id": "a", "kind": "preserving", "runner": "rust",
                                                        "test": "case_a"}],
                    "mutations": [{"id": "m1", "file": "crates/one/src/lib.rs", "old": "alpha", "new": "x",
                                   "property": "order", "caught_by": ["a"]}]}
        return tmp, campaign

    def record(self, tmp, campaign, verdict=("detected", ["a"]), existing=None):
        document = adversarial.results_document(
            tmp, campaign, campaign["mutations"], {"a": "passed"}, {"m1": verdict}, {"m1": "switch_hit"},
            existing)
        adversarial.record(tmp, document)
        return document

    def test_a_row_binds_the_file_the_edit_the_property_and_the_catching_case(self):
        tmp, campaign = self.fixture()
        document = self.record(tmp, campaign)
        row = document["results"]["m1"]
        self.assertEqual({k: row[k] for k in ("outcome", "strength", "catchers", "property")},
                         {"outcome": "detected", "strength": "switch_hit", "catchers": ["a"], "property": "order"})
        self.assertEqual(document["baselines"]["a"]["outcome"], "passed")
        self.assertEqual(document["schema"], 1)
        self.assertEqual(set(adversarial.current_results(tmp, campaign, [])), {"m1"})
        json.loads((tmp / adversarial.RESULTS).read_text(encoding="utf-8"))

    def test_a_stale_row_is_absent(self):
        tmp, campaign = self.fixture()
        self.record(tmp, campaign)
        (tmp / "crates/one/src/lib.rs").write_text("alpha beta\n", encoding="utf-8")
        self.assertEqual(adversarial.current_results(tmp, campaign, []), {}, "the mutated file changed")
        (tmp / "crates/one/src/lib.rs").write_text("alpha\n", encoding="utf-8")
        self.assertEqual(set(adversarial.current_results(tmp, campaign, [])), {"m1"})
        (tmp / "assurance/adversarial/tests/first.rs").write_text("fn case_a() { 1; }\n", encoding="utf-8")
        self.assertEqual(adversarial.current_results(tmp, campaign, []), {}, "a catching case's source changed")
        (tmp / "assurance/adversarial/tests/first.rs").write_text("fn case_a() {}\n", encoding="utf-8")
        changed = copy.deepcopy(campaign)
        changed["mutations"][0]["new"] = "y"
        self.assertEqual(adversarial.current_results(tmp, changed, []), {}, "the edit changed")
        changed = copy.deepcopy(campaign)
        changed["mutations"][0]["property"] = "multiplicity"
        self.assertEqual(adversarial.current_results(tmp, changed, []), {}, "the property changed")
        (tmp / adversarial.RESULTS).write_text("not json", encoding="utf-8")
        self.assertEqual(adversarial.current_results(tmp, campaign, []), {})
        (tmp / adversarial.RESULTS).unlink()
        self.assertEqual(adversarial.current_results(tmp, campaign, []), {})

    def test_a_row_with_an_unknown_outcome_or_strength_is_absent(self):
        tmp, campaign = self.fixture()
        document = self.record(tmp, campaign)
        for key, value in (("outcome", "passed"), ("strength", "strong")):
            broken = copy.deepcopy(document)
            broken["results"]["m1"][key] = value
            adversarial.record(tmp, broken)
            self.assertEqual(adversarial.current_results(tmp, campaign, []), {}, key)

    def test_recording_merges_and_replaces_only_the_rows_that_ran(self):
        tmp, campaign = self.fixture()
        campaign["mutations"].append({"id": "m2", "file": "crates/one/src/lib.rs", "old": "alpha", "new": "z",
                                      "property": "order", "caught_by": ["a"]})
        first = adversarial.results_document(tmp, campaign, campaign["mutations"], {"a": "passed"},
                                             {"m1": ("detected", ["a"]), "m2": ("undetected", [])},
                                             {"m1": "textual", "m2": "textual"})
        later = adversarial.results_document(tmp, campaign, campaign["mutations"], {"a": "passed"},
                                             {"m2": ("detected", ["a"])}, {"m2": "switch_hit"}, first)
        self.assertEqual(later["results"]["m1"], first["results"]["m1"])
        self.assertEqual(later["results"]["m2"]["outcome"], "detected")
        self.assertEqual(later["results"]["m2"]["strength"], "switch_hit")
        (tmp / "crates/one/src/lib.rs").write_text("alpha beta\n", encoding="utf-8")
        replaced = adversarial.results_document(tmp, campaign, campaign["mutations"], {"a": "passed"},
                                                {"m1": ("undetected", [])}, {"m1": "textual"}, later)
        self.assertNotEqual(replaced["results"]["m1"]["binding"], later["results"]["m1"]["binding"])
        self.assertEqual(replaced["results"]["m1"]["outcome"], "undetected")
        removed = copy.deepcopy(campaign)
        removed["mutations"] = removed["mutations"][:1]
        pruned = adversarial.results_document(tmp, removed, removed["mutations"], {}, {}, {}, replaced)
        self.assertEqual(set(pruned["results"]), {"m1"}, "a mutation that no longer exists is dropped")

    def test_generated_rows_survive_a_run_without_them_and_follow_their_catchers(self):
        tmp, campaign = self.fixture()
        fixture_repository(tmp)
        adversarial._site_sources.cache_clear()
        adversarial._bindings.cache_clear()
        self.addCleanup(adversarial._site_sources.cache_clear)
        self.addCleanup(adversarial._bindings.cache_clear)
        generated = adversarial.generated_mutations(tmp)[:1]
        full = adversarial.with_generated(tmp, campaign, generated)
        gid = generated[0]["id"]
        document = adversarial.results_document(tmp, full, full["mutations"], {}, {gid: ("detected", [generated[0]["caught_by"][0]])},
                                                {gid: "switch_hit"})
        adversarial.record(tmp, document)
        self.assertEqual(set(adversarial.current_results(tmp, campaign, generated)), {gid})
        kept = adversarial.results_document(tmp, campaign, campaign["mutations"], {}, {}, {}, document)
        self.assertIn(gid, kept["results"])
        (tmp / "crates/demo/tests/t.rs").write_text("#[test]\nfn enters() { 1; }\n", encoding="utf-8")
        adversarial._site_sources.cache_clear()
        self.assertEqual(adversarial.current_results(tmp, campaign, generated), {}, "a selector's source changed")


COLLECTION_SITE = """\
use antecedent_core::canonical_order::{multiset, set};
use antecedent_core::CanonicalWriter;

pub fn write_it(items: Vec<u64>, writer: &mut CanonicalWriter, other: &Other) -> u64 {
    writer.word_set(items.clone());
    writer.words(&items);
    writer.sorted_multiset(items.clone(), put);
    let kept = antecedent_core::canonical_order::set(items.clone());
    let both = multiset(items.clone());
    let keyed = set(items.clone());
    other.set(3);
    writer.word(1);
    kept.len() as u64
}

pub fn no_writer(items: Vec<u64>) -> u64 {
    items.len() as u64
}
"""

COLLECTION_PRIMITIVES = "pub fn word_set() {}\n"


def where(source: str, line_marker: str, call: str) -> tuple[int, int]:
    """The (line, column) rustc reports for `call` on the line holding `line_marker`: the method
    name of a method call, the start of the path of a path call."""
    for number, line in enumerate(source.splitlines(), 1):
        if line_marker in line:
            return number, line.index(call) + 1
    raise AssertionError(line_marker)


class CollectionClassMutationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="adversarial-collection-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.addCleanup(adversarial._site_sources.cache_clear)
        self.addCleanup(adversarial._bindings.cache_clear)
        self.addCleanup(adversarial._entered_index.cache_clear)
        fixture_repository(self.tmp, COLLECTION_SITE)
        for name in adversarial.COLLECTION_PRIMITIVE_FILES:
            (self.tmp / name).parent.mkdir(parents=True, exist_ok=True)
            (self.tmp / name).write_text(COLLECTION_PRIMITIVES, encoding="utf-8")
        adversarial._site_sources.cache_clear()
        adversarial._bindings.cache_clear()
        self.mutations = adversarial.collection_class_mutations(self.tmp)
        self.by_id = {m["id"]: m for m in self.mutations}

    def expected(self, operator: str, line_marker: str, call: str) -> str:
        line, column = where(COLLECTION_SITE, line_marker, call)
        return f"generated.collection.demo.write_it.{operator}.{line}:{column}"

    def test_each_primitive_call_site_gets_the_operators_of_its_class(self):
        site = "demo.write_it"
        expected = {
            *(self.expected(op, "writer.word_set(", "word_set(") for op in ("as_ordered", "as_multiset", "drop_last")),
            *(self.expected(op, "writer.words(", "words(") for op in ("reverse", "drop_last")),
            *(self.expected(op, "writer.sorted_multiset(", "sorted_multiset(")
              for op in ("as_ordered", "as_set", "drop_last")),
            *(self.expected(op, "let kept", "antecedent_core::canonical_order::set(")
              for op in ("as_ordered", "as_multiset", "drop_last")),
            *(self.expected(op, "let both", "multiset(") for op in ("as_ordered", "as_set", "drop_last")),
            *(self.expected(op, "let keyed", "set(") for op in ("as_ordered", "as_multiset", "drop_last")),
        }
        self.assertEqual(set(self.by_id), expected, "a method named like a declaration, a write that is not a "
                                                   "collection and a function that is no site add nothing")
        self.assertTrue(all(f".{site}." in mid for mid in self.by_id))

    def test_a_mutation_carries_its_location_property_site_and_catchers(self):
        line, column = where(COLLECTION_SITE, "writer.words(", "words(")
        for operator, prop in (("reverse", "order"), ("drop_last", "omission")):
            mutation = self.by_id[f"generated.collection.demo.write_it.{operator}.{line}:{column}"]
            self.assertEqual(mutation, {
                "id": f"generated.collection.demo.write_it.{operator}.{line}:{column}",
                "file": "crates/demo/src/lib.rs", "site": "identity/demo.write_it", "property": prop,
                "generated": "collection_class", "location": f"crates/demo/src/lib.rs:{line}:{column}",
                "operator": operator, "primitive": "words", "statement": "writer.words(&items);",
                "caught_by": ["generated.case.unit:crates/demo/tests/t.rs::enters"]})
            self.assertEqual(adversarial._field_errors(mutation), [])
            self.assertEqual(adversarial.collection_errors(self.tmp, mutation), [])
            self.assertEqual(adversarial.collection_switch(mutation), f"crates/demo/src/lib.rs:{line}:{column}:{operator}")
        properties = {m["operator"]: m["property"] for m in self.mutations}
        self.assertEqual(properties, {"as_ordered": "order", "reverse": "order", "as_multiset": "multiplicity",
                                      "as_set": "multiplicity", "drop_last": "omission"})

    def test_a_site_no_test_entered_has_no_catcher(self):
        fixture_repository(self.tmp, COLLECTION_SITE, entered=())
        adversarial._bindings.cache_clear()
        adversarial._entered_index.cache_clear()
        mutations = adversarial.collection_class_mutations(self.tmp)
        self.assertTrue(mutations)
        self.assertTrue(all(m["caught_by"] == [] for m in mutations))
        self.assertFalse(adversarial._schematized(mutations[0], {}))

    def test_the_listing_and_the_generated_set_include_them(self):
        ids = {m["id"] for m in adversarial.generated_mutations(self.tmp)}
        self.assertTrue(set(self.by_id) <= ids)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            adversarial.generated_report(self.tmp, listing=True)
        for mid in self.by_id:
            self.assertIn(mid, out.getvalue())

    def test_a_mutation_naming_no_call_or_a_wrong_operator_is_an_error(self):
        mutation = next(m for m in self.mutations if m["primitive"] == "words" and m["operator"] == "reverse")
        self.assertEqual(adversarial.collection_errors(self.tmp, mutation), [])
        errors = adversarial.collection_errors
        self.assertTrue(errors(self.tmp, {**mutation, "operator": "as_set"}))
        self.assertTrue(errors(self.tmp, {**mutation, "operator": "as_set", "property": "multiplicity"}))
        self.assertTrue(errors(self.tmp, {**mutation, "property": "order", "operator": "drop_last"}))
        self.assertTrue(errors(self.tmp, {**mutation, "primitive": "word"}))
        self.assertTrue(errors(self.tmp, {**mutation, "location": mutation["location"] + "0"}))
        self.assertTrue(errors(self.tmp, {**mutation, "location": "crates/demo/src/lib.rs:1:1"}))
        self.assertTrue(errors(self.tmp, {**mutation, "location": "crates/other.rs:5:5"}))
        keyed = {**mutation, "primitive": "by_unique_key", "operator": "as_multiset", "property": "multiplicity"}
        self.assertIn("does not apply", errors(self.tmp, keyed)[0], "tolerating a repeated key changes nothing")

    def test_the_binding_follows_the_statement_the_primitives_and_the_operator_only(self):
        cases = adversarial._case_index(self.tmp, {"cases": []}, self.mutations)
        mutation = next(m for m in self.mutations if m["primitive"] == "words" and m["operator"] == "reverse")
        other = next(m for m in self.mutations if m["primitive"] == "words" and m["operator"] == "drop_last")
        binding = adversarial.mutation_binding(self.tmp, mutation, cases)
        self.assertNotEqual(binding, adversarial.mutation_binding(self.tmp, other, cases))
        self.assertNotEqual(binding, adversarial.mutation_binding(self.tmp, {**mutation, "statement": "x;"}, cases))
        self.assertNotEqual(binding, adversarial.mutation_binding(self.tmp, {**mutation, "location": "f:1:1"}, cases))
        self.assertEqual(binding, adversarial.mutation_binding(
            self.tmp, {**mutation, "id": "renamed", "site": "elsewhere"}, cases))
        for name in adversarial.COLLECTION_PRIMITIVE_FILES:
            path = self.tmp / name
            path.write_text(COLLECTION_PRIMITIVES + "// changed\n", encoding="utf-8")
            self.assertNotEqual(binding, adversarial.mutation_binding(self.tmp, mutation, cases), name)
            path.write_text(COLLECTION_PRIMITIVES, encoding="utf-8")
        self.assertEqual(binding, adversarial.mutation_binding(self.tmp, mutation, cases))
        # An edit elsewhere in the site file changes the file digest, so the row goes stale.
        lib = self.tmp / "crates/demo/src/lib.rs"
        lib.write_text(lib.read_text(encoding="utf-8") + "// a comment\n", encoding="utf-8")
        self.assertNotEqual(binding, adversarial.mutation_binding(self.tmp, mutation, cases))

    def test_the_run_sets_the_collection_switch_and_requires_its_hit(self):
        mutant = "crates/demo/src/lib.rs:7:12:reverse"
        script = self.tmp / "binary.sh"
        script.write_text('#!/bin/sh\n[ -n "$ANTECEDENT_MUTANT_HIT" ] && printf %s "$ANTECEDENT_COLLECTION_MUTANT" > "$ANTECEDENT_MUTANT_HIT"\n'
                          'printf "switch=%s\\n" "$ANTECEDENT_MUTANT"\n', encoding="utf-8")
        script.chmod(0o755)
        quiet = self.tmp / "quiet.sh"
        quiet.write_text('#!/bin/sh\nexit 0\n', encoding="utf-8")
        quiet.chmod(0o755)
        invoke = adversarial.SchemataBuild._invoke_binary
        with mock.patch.dict("os.environ", {"ANTECEDENT_COLLECTION_MUTANT": "stale", "ANTECEDENT_MUTANT": "9"}):
            output, code = invoke(script, self.tmp, [], mutant, 30.0, self.tmp / "hit")
            self.assertEqual((output.strip(), code), ("switch=", 0))
            output, code = invoke(quiet, self.tmp, [], mutant, 30.0, self.tmp / "hit2")
            self.assertEqual(code, -1)
            self.assertIn("not observed", output)
            # A schema number sets only the schema switch and never leaves a collection mutant set.
            output, code = invoke(script, self.tmp, [], 0, 30.0, None)
            self.assertEqual((output.strip(), code), ("switch=", 0))
        self.assertEqual((self.tmp / "hit").read_text(encoding="utf-8"), mutant)

    def test_collection_mutants_run_on_the_built_binaries_without_a_schema(self):
        mutation = next(m for m in self.mutations if m["operator"] == "reverse")
        plan = mock.Mock(sites={})
        build = adversarial.SchemataBuild(self.tmp, {"cases": [], "runners": {}}, self.tmp / "copy", set())
        seen = []

        def run(cases, switch=0, timeout=0.0):
            seen.append((cases, switch))
            return {case: "failed" for case in cases}

        with mock.patch.object(build, "run", side_effect=run):
            results = build.mutants([mutation], plan, 1, mock.MagicMock())
        self.assertEqual(seen, [(mutation["caught_by"], adversarial.collection_switch(mutation))])
        self.assertEqual(results, {mutation["id"]: ("detected", mutation["caught_by"])})
        self.assertEqual(adversarial.execution_strength({"cases": [{"id": mutation["caught_by"][0], "runner": "kernel"}]},
                                                        mutation, mutation["caught_by"], True), "switch_hit")


if __name__ == "__main__":
    unittest.main()
