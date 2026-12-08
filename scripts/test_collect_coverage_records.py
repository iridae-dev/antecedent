"""Focused guardrails for incremental coverage-record collection."""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

_assurance_sys.path.extend(
    str(root / directory)
    for here in (_assurance_path(__file__).resolve(),)
    for root in (here.parents[2 if here.parent.name in {"measurement", "verification", "identity"} else 1],)
    for directory in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity")
    if str(root / directory) not in _assurance_sys.path
)


import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from _repo import ensure_scripts_on_path, write_text

ensure_scripts_on_path()
import collect_coverage_records as collector  # noqa: E402


class RegistryPublicationTest(unittest.TestCase):
    def test_failed_registry_write_leaves_previous_bytes_readable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "coverage.toml"
            path.write_text("# previous\n", encoding="utf-8")
            with (
                patch.object(collector, 'write_text', side_effect=OSError('out of space')),
                self.assertRaises(OSError),
            ):
                collector.write_registry({}, path)
            self.assertEqual(path.read_text(encoding="utf-8"), "# previous\n")
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_concurrent_collector_reads_after_other_writer_publishes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "coverage.toml"
            path.write_text("before", encoding="utf-8")
            ready = threading.Event()
            observed = []
            def read_under_lock():
                ready.set()
                with collector.registry_lock(path):
                    observed.append(path.read_text(encoding="utf-8"))
            with collector.registry_lock(path):
                thread = threading.Thread(target=read_under_lock)
                thread.start()
                self.assertTrue(ready.wait(5))
                path.write_text("after", encoding="utf-8")
            thread.join(5)
            self.assertEqual(observed, ["after"])


class ConditionalDgpReferenceTest(unittest.TestCase):
    def test_conditional_record_labels_resolve_both_actual_branches_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "suite.rs"
            source.write_text(
                "fn measure(latent: bool) { let key = RecordKey { "
                'dgp: if latent { "latent_rows" } else { "markov_rows" }, }; }',
                encoding="utf-8",
                newline="\n",
            )
            self.assertEqual(
                collector.conditional_record_dgp_labels(source), {"latent_rows", "markov_rows"}
            )

    def test_comments_unrelated_literals_and_computed_branches_do_not_resolve(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "suite.rs"
            source.write_text(
                '// dgp: if latent { "forged" } else { "forged2" }\n'
                'fn measure() { let unrelated = "forged"; '
                'let key = RecordKey { dgp: if latent { label() } else { "computed" }, }; }',
                encoding="utf-8",
                newline="\n",
            )
            self.assertEqual(collector.conditional_record_dgp_labels(source), set())


class PassingGroupHarvestTest(unittest.TestCase):
    def test_partial_run_uses_actual_runner_verdicts_only_after_its_start(self) -> None:
        import measurement_groups as groups

        sha = "a" * 40
        good = groups.Group(1, "test: good", False, True)
        bad = groups.Group(2, "test: bad", False, True)
        prior = groups.Group(3, "test: earlier", False, False)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            timings = root / "times"
            old = f"{prior.label}\t1\t0\t{sha}\t1\t400\n".encode()
            timings.write_bytes(old)
            (root / f"{prior.safe}.log").touch()
            with timings.open("a", encoding="utf-8") as out:
                for group in (good, bad):
                    for point in group.points:
                        status = int(group is bad and point == 2)
                        out.write(f"{groups.task_label(group, point)}\t1\t{status}\t{sha}\t1\t400\n")
                        (root / f"{group.safe}.p{point}.log").touch()
            with patch.object(groups, "TIMINGS", timings), patch.object(
                groups, "gate_groups", return_value=[good, bad, prior]
            ):
                self.assertEqual(
                    collector.completed_owed_logs(root, sha, len(old)),
                    [root / f"{good.safe}.p{point}.log" for point in good.points],
                )

    def test_failed_recheck_and_incomplete_grid_skip_whole_groups(self) -> None:
        sha = "a" * 40
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def log(name: str, failed: bool = False, measured: str = sha) -> Path:
                path = root / name
                result = "FAILED. 0 passed; 1 failed;" if failed else "ok. 1 passed; 0 failed;"
                path.write_text(
                    f"test result: {result} finished in 0.1s\nmeasurement-measured-at {measured}\n",
                    encoding="utf-8",
                )
                return path

            complete = [log(f"complete.p{p}.log") for p in range(3)]
            failed = [log(f"failed.p{p}.log") for p in range(3)] + [
                log("failed.p1.recheck.log", True)
            ]
            incomplete = [log("partial.p0.log"), log("partial.p2.log")]
            wrong_sha = [log("wrong.log", measured="b" * 40)]
            unfinished = log("unfinished.log")
            unfinished.write_text("test t ... measurement-recheck t: extend\n" + unfinished.read_text(encoding="utf-8"), encoding="utf-8")
            with (patch.object(collector, "required_records_at", return_value={}),
                  patch.object(collector, "source_assays", return_value={})):
                self.assertEqual(
                    collector.passing_group_logs(
                        complete + failed + incomplete + wrong_sha + [unfinished], sha
                    ),
                    complete,
                )

    def test_malformed_whole_file_records_skip_the_entire_group(self) -> None:
        sha = "a" * 40
        with tempfile.TemporaryDirectory() as directory:
            logs = []
            for point in range(3):
                log = Path(directory) / f"whole_file.p{point}.log"
                log.write_text(
                    f"test result: ok. 2 passed; 0 failed;\nmeasurement-measured-at {sha}\n",
                    encoding="utf-8",
                )
                logs.append(log)
            with (
                patch.object(collector, "required_records_at", return_value={}),
                patch.object(collector, "source_assays", return_value={}),
                patch.object(collector, "merged_records", side_effect=SystemExit("duplicate record id")),
            ):
                self.assertEqual(collector.passing_group_logs(logs, sha), [])


class RequiredGroupRecordsTest(unittest.TestCase):
    def test_both_collection_modes_require_every_sibling_at_the_measured_revision(self) -> None:
        reported = "interval.v2_validation_none.value"
        sibling = "interval.v2_validation_none.optimum_set"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def git(*args: str) -> str:
                return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

            def commit(message: str) -> str:
                git("add", ".")
                git(
                    "-c", "user.name=Measurement Test", "-c", "user.email=measurement@example.org",
                    "-c", "commit.gpgsign=false", "commit", "-q", "-m", message,
                )
                return git("rev-parse", "HEAD")

            git("init", "-q")
            write_text(root / "README", "before the obligations ledger\n")
            historical_sha = commit("historical measurement")
            obligations = root / "assurance" / "measurement" / "measurement_obligations.toml"
            obligations.parent.mkdir(parents=True)
            write_text(
                obligations,
                f'[required_records]\n"test: both readings" = ["{reported}", "{sibling}"]\n',
            )
            measured_sha = commit("two required records")
            write_text(obligations, f'[required_records]\n"test: both readings" = ["{reported}"]\n')
            newer_sha = commit("one required record")
            log_dir = root / "logs"
            log_dir.mkdir()

            def write_log(name: str, point: int, *ids: str) -> Path:
                log = log_dir / name
                lines = [
                    "measurement-record " + json.dumps(_point(
                        point, 0.9, "named_boundary", id=rid, measured_at=measured_sha, boundary=True,
                    ))
                    for rid in ids
                ]
                lines.extend([
                    "test result: ok. 1 passed; 0 failed;",
                    f"measurement-measured-at {measured_sha}",
                    "measurement-decision-context {}",
                ])
                write_text(log, "\n".join(lines) + "\n")
                return log

            group = "test__both_readings"
            with (
                patch.object(collector, "ROOT", root),
                patch.object(collector.coverage_decision_logs, "audit_logs", return_value={}),
            ):
                self.assertEqual(collector.required_records_at(historical_sha), {})
                self.assertEqual(collector.required_records_at(newer_sha), {group: [reported]})
                incomplete = [write_log(f"{group}.p{k}.log", k, reported) for k in range(3)]
                diagnostic = write_log("diagnostic.log", 1)
                message = r"missing required measurement records:[\s\S]+optimum_set at grid point\(s\) 0, 1, 2"
                with self.assertRaisesRegex(SystemExit, message):
                    collector.load_records(measured_sha, log_dir, allow_gate_only=True)
                self.assertEqual(
                    collector.passing_group_logs(incomplete + [diagnostic], measured_sha),
                    [diagnostic],
                )
                self.assertEqual(
                    collector.load_records(
                        measured_sha, log_dir, allow_gate_only=True, selected_logs=[diagnostic],
                    ),
                    {},
                )

                # A different group's logs cannot supply the missing output.
                for point in range(3):
                    write_log(f"foreign.p{point}.log", point, sibling)
                with self.assertRaisesRegex(SystemExit, message):
                    collector.load_records(measured_sha, log_dir, allow_gate_only=True)

                complete = [write_log(f"{group}.p{k}.log", k, reported, sibling) for k in range(3)]
                logs = complete + [diagnostic]
                self.assertEqual(collector.passing_group_logs(logs, measured_sha), sorted(logs))
                bound = collector.load_records(measured_sha, log_dir, selected_logs=logs)
                self.assertEqual(set(bound), {reported, sibling})
                self.assertTrue(all(record["measurement_sha"] == measured_sha for record in bound.values()))


class FixedDesignCollectionTest(unittest.TestCase):
    def test_fixed_design_requires_an_exact_source_assay(self):
        rid = "cov.trial.v2_validation_none"
        definition = {"group": "test", "unit": ["capability", "fixture"],
                      "product": "fixture", "test": "crates/example/tests/study.rs::trial",
                      "points": [1]}
        payload = _point(1, .95, "named_boundary", id=rid, boundary=True,
                         result_unit=definition["unit"], functional=definition["product"],
                         test=definition["test"], bound_replicates=400)
        payload["replicates"] = 400
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.log"
            path.write_text("measurement-record " + json.dumps(payload) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "not measured at grid"):
                collector.merged_records([path])
            record = collector.merged_records([path], assays={rid: definition})[rid]
            self.assertEqual(collector.measurement_points(record), [1])
            self.assertEqual(record["result_unit"], definition["unit"])
            with self.assertRaisesRegex(ValueError, "defining Rust assay"):
                collector.merged_records([path], assays={rid: {**definition, "product": "sibling"}})
            foreign = {**payload, "id": "cov.legacy.v2_validation_none"}
            path.write_text("measurement-record " + json.dumps(foreign) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not a declared assay"):
                collector.merged_records([path], assays={rid: definition})


    def test_fixed_design_validates_only_its_own_probe_point(self):
        payload = _point(
            1, 1.0, "one_sided",
            interval_method="none", graph_class="Admg", inference="Frequentist",
            structure="fixed", modality="tabular", estimator="fixture",
            se_kind="", dependence="iid", posterior="", functional="point",
            identification="point", one_sided={"side": "lower", "target": "point accuracy"},
            test="crates/example/tests/study.rs::t", dgp="crates/example/tests/study.rs::dgp",
            result_unit=["capability", "fixture"], prefix_digests={"10": "a" * 32},
        )
        payload["id"] = payload["id"].replace("percentile_bootstrap", "none")
        record = collector.merge_grid(payload["id"], {1: payload}, fixed=True)
        record["measurement_sha"] = "a" * 40
        def check():
            return collector.measurement_status.record_shape_problems(
                record, collector, Path("."), resolves=lambda *args: True,
            )
        self.assertFalse(any("probe must" in problem for problem in check()))
        record["probe"]["p0"] = {"10": "b" * 32}
        self.assertTrue(any("probe must" in problem for problem in check()))


class AppendAttestedRecordsTest(unittest.TestCase):
    def test_owed_run_refreshes_stale_ids_and_retains_current_siblings(self):
        existing = {rid: {"id": rid} for rid in ("current", "by_probe", "owed")}
        measured = {rid: {"id": rid, "new": True} for rid in (*existing, "missing")}
        with patch.object(collector.measurement_status, "tree_fingerprints", return_value={
            "current": "manifest:measurement", "by_probe": "manifest:attestation", "owed": None,
        }):
            updates, replacements = collector.owed_updates(existing, measured, [])
        self.assertEqual(set(updates), {"missing", "owed"})
        self.assertEqual(replacements, ["owed"])
        merged = collector.append_attested_records(existing, updates, replace_ids=replacements)
        self.assertEqual(merged["by_probe"], existing["by_probe"])
        self.assertEqual(merged["current"], existing["current"])
        self.assertEqual(merged["owed"], measured["owed"])

    def test_append_preserves_old_rows_and_original_sha(self) -> None:
        old = {"old": {"id": "old", "measurement_sha": "old-sha", "observed": 0.8}}
        new = {"new": {"id": "new", "measurement_sha": "new-sha", "observed": 0.9}}
        merged = collector.append_attested_records(old, new)
        self.assertEqual(set(merged), {"old", "new"})
        self.assertEqual(merged["old"], old["old"])
        self.assertEqual(merged["new"], new["new"])
        self.assertEqual(set(old), {"old"})

    def test_append_refuses_collision(self) -> None:
        with self.assertRaisesRegex(SystemExit, "refuses existing record ids"):
            collector.append_attested_records({"same": {}}, {"same": {}})

    def test_replace_record_requires_explicit_collision_allowlist_and_fresh_evidence(self) -> None:
        old = {
            "changed": {"id": "changed", "measurement_sha": "old"},
            "unrelated": {"id": "unrelated", "measurement_sha": "old", "observed": 0.95},
        }
        new = {"changed": {"id": "changed", "measurement_sha": "new", "observed": 0.951}}
        merged = collector.append_attested_records(
            old, new, mode="--keep-existing", replace_ids=["changed"]
        )
        self.assertEqual(merged["changed"], new["changed"])
        self.assertIs(merged["unrelated"], old["unrelated"])
        with self.assertRaisesRegex(SystemExit, "refuses existing record ids"):
            collector.append_attested_records(old, new, mode="--keep-existing")
        for invalid in ("unrelated", "not-existing"):
            with self.assertRaisesRegex(SystemExit, "both existing and new evidence"):
                collector.append_attested_records(old, new, replace_ids=[invalid])

    def test_keep_existing_cli_preserves_stale_rows_and_previous_gate_evidence(self) -> None:
        old = {"id": "old", "measurement_sha": "old-sha"}
        new = {"id": "new", "measurement_sha": "new-sha"}
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "gates.toml"
            ledger.write_text(
                '[[gate]]\ngroup="old-gate"\npassed=1\nmeasurement_sha="old-sha"\n',
                encoding="utf-8",
            )
            argv = [
                "collector",
                "--keep-existing",
                "--no-cells",
                "--defer-generated",
                "--sha",
                "a" * 40,
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(collector, "ROOT", Path(directory)),
                patch.object(collector, "OUT", Path(directory) / "records.toml"),
                patch.object(collector, "GATES", ledger),
                patch.object(collector, "load_records", return_value={"new": new}),
                patch.object(collector, "source_assays", return_value={}),
                patch.object(collector, "required_records_at", return_value={}),
                patch.object(collector, "existing_records", return_value={"old": old}),
                patch.object(collector, "stamp_fingerprints"),
                patch.object(collector, "write_registry") as write,
                patch.object(collector, "write_gate_ledger") as gates,
                patch.object(collector, "gate_ledger", return_value={}),
                patch.object(collector.subprocess, "run") as generated,
            ):
                self.assertEqual(collector.main(), 0)
                generated.assert_not_called()
                self.assertEqual(write.call_args.args[0], {"old": old, "new": new})
                self.assertEqual(write.call_args.kwargs, {})
                self.assertEqual(old["measurement_sha"], "old-sha")
                self.assertEqual(gates.call_args.args[1]["old-gate"]["measurement_sha"], "old-sha")

    def test_defer_generated_requires_unchanged_support_cells(self) -> None:
        with (
            patch.object(sys, "argv", ["collector", "--defer-generated"]),
            self.assertRaisesRegex(SystemExit, "requires --no-cells"),
        ):
            collector.main()

    def test_python_assay_cannot_be_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "coverage.toml"
            for row in ({"test": "python/tests/test_score.py::test_score"}, {"direct_performance": {}}):
                with self.assertRaisesRegex(ValueError, "Rust assay"):
                    collector.write_registry({"record": row}, destination)
                self.assertFalse(destination.exists())


class SupportedCellSyncTest(unittest.TestCase):
    @staticmethod
    def source(inference: str = "Bayesian", bound: bool = True) -> str:
        return (
            '[[cell]]\nquery="AverageEffect"\ngraph_class="Admg"\n'
            f'structure="explicit"\ninference="{inference}"\nvalidation="none"\n'
            'estimators=["functional.effect"]\n'
            + (
                'measurement = ["frontdoor"]\nmeasurement_reason = "boundary_record"\n'
                if bound
                else 'measurement_reason = "estimator_grid_not_measured"\n'
            )
        )

    @staticmethod
    def record(estimator: str, inference: str = "Bayesian", boundary: bool = False) -> dict:
        return dict(
            id="cov.test.v2_validation_none",
            validation_schema=2,
            validation="none",
            query="AverageEffect",
            graph_class="Admg",
            structure="fixed",
            inference=inference,
            estimator=estimator,
            nominal=0.95,
            boundary=boundary,
        )

    def test_validation_requires_versioned_exact_coordinate(self) -> None:
        cell = collector.tomllib.loads(self.source())["cell"][0]
        record = self.record("functional.effect")
        self.assertTrue(collector.supported_record_matches(cell, record))
        for changes in ({"validation": "cheap"}, {"validation": "unknown"},
                        {"validation": "not_applicable"}, {"validation_schema": 1},
                        {"id": "cov.legacy"},
                        {"id": "cov.v2_validation_none.v2_validation_cheap"}):
            with self.subTest(changes=changes):
                self.assertFalse(collector.supported_record_matches(cell, {**record, **changes}))
        missing = dict(record)
        missing.pop("validation")
        self.assertFalse(collector.supported_record_matches(cell, missing))
        self.assertFalse(collector.supported_record_matches({**cell, "validation": "full"}, record))

    def test_new_accepted_measurement_requires_its_own_identity(self) -> None:
        cell = collector.tomllib.loads(self.source())["cell"][0]
        record = self.record("functional.effect")
        accepted = {**record, "structure": "accepted", "id": "cov.test.v2_validation_none.v2_structure_accepted"}
        self.assertTrue(collector.supported_record_matches({**cell, "structure": "accepted"}, accepted))
        self.assertFalse(collector.supported_record_matches(cell, accepted))
        self.assertFalse(collector.supported_record_matches({**cell, "structure": "accepted"}, {**accepted, "id": record["id"]}))

    def test_a_graph_posterior_measurement_names_its_structure(self) -> None:
        record = {**self.record("functional.effect"), "validation_schema": 2, "validation": "none",
                  "structure": "graph_posterior"}
        bare = {**record, "id": "cov.test.v2_validation_none"}
        named = {**record, "id": "cov.test.v2_validation_none.v2_structure_graph_posterior"}
        self.assertIsNotNone(collector.validation_record_problem(bare))
        self.assertIsNone(collector.validation_record_problem(named))
        self.assertIsNotNone(collector.validation_record_problem({**named, "structure": "fixed"}))

    def test_explicit_measurement_does_not_bind_an_accepted_cell(self) -> None:
        cell = collector.tomllib.loads(self.source())["cell"][0]
        record = self.record("functional.effect")
        self.assertTrue(collector.supported_record_matches(cell, record))
        self.assertFalse(collector.supported_record_matches({**cell, "structure": "accepted"}, record))

    def test_only_cell_rejects_other_validation_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "supported.toml"
            source = self.source(bound=False)
            path.write_text(source, encoding="utf-8")
            record = {**self.record("functional.effect"), "id": "cov.test.v2_validation_cheap", "validation": "cheap"}
            coordinate = ("AverageEffect", "Admg", "explicit", "Bayesian", "none")
            with patch.object(collector, "supported_cells", lambda: collector.tomllib.loads(path.read_text(encoding="utf-8"))["cell"]), self.assertRaises(SystemExit):
                collector.sync_supported_cells({"candidate": record}, only_cells={coordinate: {"candidate"}})
            self.assertEqual(path.read_text(encoding="utf-8"), source)

    def test_sync_validates_and_never_writes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "supported.toml"
            source = self.source(bound=False)
            path.write_text(source, encoding="utf-8", newline="\n")
            coordinate = ("AverageEffect", "Admg", "explicit", "Bayesian", "none")
            with patch.object(collector, "supported_cells", lambda: collector.tomllib.loads(path.read_text(encoding="utf-8"))["cell"]):
                self.assertEqual(collector.sync_supported_cells({"new": self.record("nested_markov_bayesian")}), 0)
                self.assertEqual(
                    collector.sync_supported_cells(
                        {"frontdoor": self.record("functional.effect")}, {coordinate: ["frontdoor"]}
                    ),
                    0,
                )
            self.assertEqual(path.read_text(encoding="utf-8"), source)

    def test_a_bound_measurement_list_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "supported.toml"
            path.write_text(self.source(), encoding="utf-8", newline="\n")
            with (
                patch.object(collector, "supported_cells", lambda: collector.tomllib.loads(path.read_text(encoding="utf-8"))["cell"]),
                self.assertRaisesRegex(SystemExit, "binds a measurement list"),
            ):
                collector.sync_supported_cells({"frontdoor": self.record("functional.effect")})

    def test_explicit_same_axes_foreign_estimator_refuses_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = self.source()
            path = Path(directory) / "supported.toml"
            path.write_text(source, encoding="utf-8", newline="\n")
            with (
                patch.object(collector, "supported_cells", lambda: collector.tomllib.loads(path.read_text(encoding="utf-8"))["cell"]),
                self.assertRaisesRegex(SystemExit, "not owned by the cell"),
            ):
                collector.sync_supported_cells(
                    {"new": self.record("nested_markov_bayesian")},
                    {("AverageEffect", "Admg", "explicit", "Bayesian", "none"): ["new"]},
                )
            self.assertEqual(path.read_text(encoding="utf-8"), source)

    @staticmethod
    def scientific_owner_evidence_errors(cell: dict, root: Path = collector.ROOT) -> list[str]:
        # Static resolver roots are redirected only for isolated synthetic schema fixtures.
        with patch("test_evidence.ROOT", root):
            return collector.measurement_estimator_evidence_problems(cell, root)

    @staticmethod
    def verification_owner(root: Path, *, ignored: bool = False, comment_only: bool = False) -> dict:
        source = root / "crates/owner/src/lib.rs"
        proof = root / "crates/owner/tests/owner.rs"
        source.parent.mkdir(parents=True)
        proof.parent.mkdir(parents=True)
        (root / "crates/owner/Cargo.toml").write_text(
            '[package]\nname = "owner"\nversion = "0.1.0"\nedition = "2021"\n',
            encoding="utf-8",
            newline="\n",
        )
        source.write_text(
            "// pub struct NativeOwner;" if comment_only else "pub struct NativeOwner;",
            encoding="utf-8",
            newline="\n",
        )
        proof.write_text(
            "#[test]\n"
            + ("#[ignore]\n" if ignored else "")
            + "fn verification_owner_proof() { assert_eq!(1, 1); }",
            encoding="utf-8",
            newline="\n",
        )
        return {
            "estimator": "actual.verification",
            "source": "crates/owner/src/lib.rs",
            "source_symbol": "NativeOwner",
            "evidence_test": "crates/owner/tests/owner.rs",
            "evidence_assertion": "verification_owner_proof",
        }

    def test_separate_verification_owner_does_not_change_public_selectors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cell = collector.tomllib.loads(self.source())["cell"][0]
            selectors = list(cell["estimators"])
            cell["measurement_estimators"] = [self.verification_owner(root)]
            self.assertEqual(self.scientific_owner_evidence_errors(cell, root), [])
            self.assertTrue(
                collector.supported_record_matches(cell, self.record("actual.verification"))
            )
            self.assertEqual(cell["estimators"], selectors)
            self.assertFalse(
                collector.supported_record_matches(cell, self.record("nested_markov_bayesian"))
            )

    def test_scientific_owner_requires_actual_native_code_not_comment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cell = {
                "estimators": [],
                "measurement_estimators": [self.verification_owner(root, comment_only=True)],
            }
            self.assertTrue(
                any(
                    "outside comments/tests" in error
                    for error in self.scientific_owner_evidence_errors(cell, root)
                )
            )

    def test_scientific_owner_requires_nonignored_asserting_native_proof(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entry = self.verification_owner(root, ignored=True)
            cell = {"estimators": [], "measurement_estimators": [entry]}
            self.assertTrue(
                any(
                    "ignore" in error for error in self.scientific_owner_evidence_errors(cell, root)
                )
            )
            proof = root / entry["evidence_test"]
            proof.write_text(
                "#[test] fn verification_owner_proof() {}", encoding="utf-8", newline="\n"
            )
            self.assertTrue(self.scientific_owner_evidence_errors(cell, root))

    def test_scientific_owner_malformed_or_duplicate_declarations_refuse(self) -> None:
        for entries in ["actual.verification", ["actual.verification"], [{"estimator": "forged"}]]:
            self.assertTrue(
                self.scientific_owner_evidence_errors(
                    {"estimators": [], "measurement_estimators": entries}
                )
            )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entry = self.verification_owner(root)
            self.assertTrue(
                any(
                    "duplicate" in error
                    for error in self.scientific_owner_evidence_errors(
                        {"estimators": [], "measurement_estimators": [entry, entry]}, root
                    )
                )
            )


def _point(k: int, observed: float, role: str, **extra) -> dict:
    """One grid point's `measurement-record` payload, as the harness emits it."""
    payload = {
        "id": "cov.classical_transport.admg.frequentist.percentile_bootstrap.l95.t.v2_validation_none",
        "validation_schema": 2,
        "validation": "none",
        "query": "ClassicalTransport",
        "nominal": 0.95,
        "n_min": 200 * 2**k,
        "n_max": 200 * 2**k,
        "replicates_min": 199,
        "posterior_draws_min": 0,
        "unidentified_mass_max": 0.0,
        "observed": observed,
        "mcse": 0.011,
        "replicates": 400,
        "bound_replicates": 400,
        "boundary": False,
        "role": role,
        "grid_point": k,
    }
    payload.update(extra)
    return payload


UPPER = {"side": "upper", "target": "true upper extremal bound U"}


class LogTextsTest(unittest.TestCase):
    def test_a_collection_reads_each_log_once(self):
        sha = "a" * 40
        with tempfile.TemporaryDirectory() as directory:
            logs = []
            for name in ("g1.log", "g2.p0.log", "g2.p0.recheck.log"):
                log = Path(directory) / name
                log.write_text("running 1 test\ntest result: ok. 1 passed; 0 failed; 0 ignored\n"
                               f"measurement-measured-at {sha}\n", encoding="utf-8")
                logs.append(log)
            before = collector.LOG_READS[0]
            texts = collector.log_texts(logs)
            collector.check_logs(logs, sha, texts)
            collector.gate_ledger(logs, sha, texts)
            collector.record_lines(logs, texts=texts)
            collector.drop_failed_confirmations(logs, texts)
            self.assertEqual(collector.LOG_READS[0] - before, len(logs))

    def test_a_strict_reader_still_refuses_invalid_utf8(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "g.log"
            log.write_bytes(b"ok \xff\n")
            texts = collector.log_texts([log])
            self.assertEqual(texts.lenient(log), "ok \n")
            with self.assertRaises(UnicodeDecodeError):
                texts.strict(log)


class FingerprintStampTest(unittest.TestCase):
    def test_records_measured_at_head_carry_the_fingerprint_of_their_test(self):
        records = {"a": {"id": "a", "test": "t::a"}, "b": {"id": "b", "test": "t::b"}}
        with (
            patch.object(collector.subprocess, "check_output", return_value="a" * 40 + "\n"),
            patch.object(collector.subprocess, "run") as status,
            patch('measurement_runner.record_runs', return_value={"a": {"g.p0"}}),
            patch.object(collector, "source_assays", return_value={}) as assays,
            patch('measurement_runner.RunEvidence') as evidence,
            patch('measurement_runner.bind_records',
                  return_value={"a": ("pass:measurement:a", "d" * 64)}) as bind,
            patch.object(collector.measurement_status, "tree_fingerprinter"),
            patch.object(
                collector.measurement_status,
                "identity_fingerprints",
                return_value={"a": "f" * 64, "b": None},
            ),
        ):
            status.return_value.stdout = ""
            collector.stamp_fingerprints(records, "a" * 40)
        self.assertEqual(records["a"]["fingerprint"], "f" * 64)
        self.assertEqual(records['a']['dependency_manifest'], 'pass:measurement:a')
        self.assertNotIn("fingerprint", records["b"])
        # One collection reads the groups and builds once and binds every record in one call.
        evidence.assert_called_once()
        assays.assert_called_once()
        bind.assert_called_once()
        root, sha, items = bind.call_args.args[:3]
        self.assertEqual(sha, "a" * 40)
        self.assertIs(bind.call_args.args[3], evidence.return_value)
        # The record is bound to the runs that emitted it.
        self.assertEqual([(i["id"], i["kind"], i["stems"], i["test"]) for i in items],
                         [("a", "measurement", frozenset({"g.p0"}), "t::a")])
        self.assertEqual(items[0]["binding"]["fingerprint"], "f" * 64)

    def test_given_assays_are_not_read_again(self):
        records = {"a": {"id": "a", "test": "t::a"}}
        with (
            patch.object(collector.subprocess, "check_output", return_value="a" * 40 + "\n"),
            patch.object(collector.subprocess, "run") as status,
            patch('measurement_runner.record_runs', return_value={"a": {"g.p0"}}),
            patch.object(collector, "source_assays") as assays,
            patch('measurement_runner.RunEvidence'),
            patch('measurement_runner.bind_records', return_value={}),
            patch.object(collector.measurement_status, "tree_fingerprinter"),
            patch.object(collector.measurement_status, "identity_fingerprints", return_value={"a": "f" * 64}),
        ):
            status.return_value.stdout = ""
            collector.stamp_fingerprints(records, "a" * 40, definitions={})
        assays.assert_not_called()

    def test_logs_stamped_at_another_commit_carry_no_fingerprint(self):
        records = {"a": {"id": "a"}}
        with patch.object(collector.subprocess, "check_output", return_value="b" * 40 + "\n"):
            collector.stamp_fingerprints(records, "a" * 40)
        self.assertNotIn("fingerprint", records["a"])

    def test_a_dirty_fingerprint_input_refuses_to_stamp(self):
        with (
            patch.object(collector.subprocess, "check_output", return_value="a" * 40 + "\n"),
            patch.object(collector.subprocess, "run") as status,
        ):
            status.return_value.stdout = " M crates/x/src/lib.rs\n"
            with self.assertRaisesRegex(SystemExit, "differ from HEAD"):
                collector.stamp_fingerprints({"a": {"id": "a"}}, "a" * 40)


class ConservativePointTest(unittest.TestCase):
    @staticmethod
    def point(k=0):
        return _point(
            k,
            0.959,
            "conservative_point",
            conservative_point=collector.GAUSSIAN_STUDY_T_CLAIM.copy(),
            query="PooledEffect",
            graph_class="NoGraph",
            structure="fixed",
            modality="summary",
            inference="Frequentist",
            estimator="evidence.synthesis.equal_study_gaussian",
            interval_method="independent_gaussian_study_t",
            se_kind="empirical_study_variance",
            dependence="independent",
            posterior="",
            identification="point",
            functional="pooled_mean;equal_study_gaussian;studies=5-30",
            replicates_min=0,
        )

    def test_theorem_declared_method_retains_observed_conservative_coverage(self):
        record = collector.merge_grid("gaussian", {k: self.point(k) for k in range(3)})
        self.assertEqual(record["observed"], 0.959)
        self.assertEqual(record["role"], "conservative_point")
        self.assertEqual(record["conservative_point"], collector.GAUSSIAN_STUDY_T_CLAIM)
        self.assertNotIn("one_sided", record)

    def test_registry_writes_the_fingerprint_after_the_measurement_commit(self):
        record = collector.merge_grid("gaussian", {k: self.point(k) for k in range(3)})
        record.update({key: "x" for key in collector.FIELDS if key not in record})
        record.update(measurement_sha="1" * 40, fingerprint="2" * 64)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "records.toml"
            collector.write_registry({"gaussian": record}, out)
            text = out.read_text(encoding="utf-8")
            parsed = collector.tomllib.loads(text)["record"][0]
            self.assertEqual(parsed["fingerprint"], "2" * 64)
            self.assertLess(text.index("measurement_sha ="), text.index("fingerprint ="))
            record.pop("fingerprint")
            collector.write_registry({"gaussian": record}, out)
            self.assertNotIn(
                "fingerprint", collector.tomllib.loads(out.read_text(encoding="utf-8"))["record"][0]
            )

    def test_theorem_and_target_survive_registry_serialization(self):
        record = collector.merge_grid("gaussian", {k: self.point(k) for k in range(3)})
        record.update({key: "x" for key in collector.FIELDS if key not in record})
        record.update(measurement_sha="1" * 40)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "records.toml"
            collector.write_registry({"gaussian": record}, out)
            parsed = collector.tomllib.loads(out.read_text(encoding="utf-8"))["record"][0]
        self.assertEqual(parsed["conservative_point"], collector.GAUSSIAN_STUDY_T_CLAIM)
        self.assertEqual(parsed["observed"], 0.959)

    def test_nominal_method_cannot_relabel_a_failure_as_conservative(self):
        for updates in (
            {"estimator": "evidence.synthesis.random_effects"},
            {"interval_method": "hksj_t"},
            {"se_kind": "hartung_knapp"},
            {"nominal": 0.90},
            {"posterior": "draws"},
            {"identification": "set"},
            {"conservative_point": None},
            {"conservative_point": {"target": "unreviewed"}},
            {"functional": "pooled_mean;random_effects_dl;studies=5-30"},
            {"role": "gated"},
            {"boundary": True},
            {"posterior_draws_min": 1000},
        ):
            with self.subTest(updates=updates), self.assertRaises(SystemExit):
                collector.merge_grid("bad", {k: {**self.point(k), **updates} for k in range(3)})


class OneSidedRoleTest(unittest.TestCase):
    def test_noninterval_performance_records_a_named_minimum_success_rate(self) -> None:
        criterion = {"side": "lower", "target": "selected_action_is_optimal"}
        points = {
            k: {**_point(k, 0.99, "one_sided", one_sided=criterion), "interval_method": "none"}
            for k in range(3)
        }
        record = collector.merge_grid("rid", points)
        self.assertEqual(record["interval_method"], "none")
        self.assertEqual(record["one_sided"], criterion)
        self.assertFalse(record["boundary"])
        for invalid in ({"role": "gated", "one_sided": None}, {"one_sided": UPPER}):
            with self.assertRaisesRegex(SystemExit, "minimum success-rate criterion"):
                collector.merge_grid("rid", {k: {**row, **invalid} for k, row in points.items()})

    def test_short_smoke_grid_can_finish_before_the_first_fingerprint(self) -> None:
        points = {
            k: _point(k, 0.95, "gated", replicates=8, prefix_digests={})
            for k in range(3)
        }
        self.assertNotIn("probe", collector.merge_grid("rid", points, smoke=True))
        with self.assertRaisesRegex(SystemExit, "malformed or missing prefix_digests"):
            collector.merge_grid("rid", points)
        points[0]["replicates"] = 10
        with self.assertRaisesRegex(SystemExit, "malformed or missing prefix_digests"):
            collector.merge_grid("rid", points, smoke=True)

    def test_an_exact_fixture_records_one_returned_output(self) -> None:
        payload = _point(
            1, 1.0, "exact_fixture", interval_method="none", replicates=1, bound_replicates=1,
            graph_class="Admg", inference="Frequentist", structure="fixed", modality="tabular",
            estimator="fixture", se_kind="", dependence="iid", posterior="", functional="point",
            identification="point", result_unit=["capability", "fixture"],
            test="crates/example/tests/study.rs::t", dgp="crates/example/tests/study.rs::dgp",
            prefix_digests={"1": "ab" * 16},
        )
        payload["id"] = payload["id"].replace("percentile_bootstrap", "none")
        record = collector.merge_grid(payload["id"], {1: payload}, fixed=True)
        self.assertEqual((record["role"], record["replicates"]), ("exact_fixture", 1))
        self.assertNotIn("one_sided", record)
        self.assertEqual(record["probe"]["p1"], {"1": "ab" * 16})
        record["measurement_sha"] = "a" * 40
        problems = collector.measurement_status.record_shape_problems(
            record, collector, Path("."), resolves=lambda *args: True,
        )
        self.assertFalse(any("missing" in problem or "probe must" in problem or "exact fixture" in problem for problem in problems))
        grown = {**payload, "replicates": 400, "bound_replicates": 400,
                 "prefix_digests": {"10": "cd" * 16}}
        with self.assertRaisesRegex(SystemExit, "exact fixture"):
            collector.merge_grid("rid", {1: grown}, fixed=True)
        record["probe"] = {"p1": {"10": "cd" * 16}}
        self.assertTrue(any("one comparison" in problem for problem in collector.measurement_status.record_shape_problems(
            record, collector, Path("."), resolves=lambda *args: True,
        )))

    def test_identical_exact_comparisons_can_share_one_fixed_sample_size(self) -> None:
        points = {
            k: _point(
                k, 1.0, "exact_fixture", interval_method="none", replicates=1,
                bound_replicates=1, n_min=6, n_max=6, mcse=0.0, boundary=False,
                graph_class="Admg", inference="Frequentist", structure="fixed", modality="tabular",
                estimator="fixture", se_kind="", dependence="iid", posterior="", functional="point",
                identification="point", result_unit=["capability", "fixture"],
                test="crates/example/tests/study.rs::t", dgp="crates/example/tests/study.rs::dgp",
                prefix_digests={"1": "ab" * 16},
            )
            for k in range(3)
        }
        rid = points[0]["id"].replace("percentile_bootstrap", "none")
        for payload in points.values():
            payload["id"] = rid
        record = collector.merge_grid(rid, points)
        record["measurement_sha"] = "a" * 40
        self.assertEqual((record["n_min"], record["n_max"], record["replicates"]), (6, 6, 1))
        problems = collector.measurement_status.record_shape_problems(
            record, collector, Path("."), resolves=lambda *args: True,
        )
        self.assertFalse(any("strictly increase" in problem or "exact fixture" in problem
                             for problem in problems), problems)
        points[1]["prefix_digests"] = {"1": "ac" * 16}
        with self.assertRaisesRegex(SystemExit, "does not scale"):
            collector.merge_grid(rid, points)

    def test_a_one_sided_record_keeps_its_side_and_target(self) -> None:
        points = {
            k: _point(k, obs, "one_sided", one_sided=UPPER)
            for k, obs in enumerate((0.99, 0.985, 1.0))
        }
        record = collector.merge_grid("rid", points)
        self.assertEqual(record["role"], "one_sided")
        self.assertEqual(record["one_sided"], UPPER)
        self.assertFalse(record["boundary"])
        self.assertEqual({p["role"] for p in record["grid"]}, {"one_sided"})

    def test_a_one_sided_record_must_state_its_side_and_target(self) -> None:
        points = {k: _point(k, 0.99, "one_sided") for k in range(3)}
        with self.assertRaisesRegex(SystemExit, "states one_sided"):
            collector.merge_grid("rid", points)
        bad = {
            k: _point(k, 0.99, "one_sided", one_sided={"side": "both", "target": "t"})
            for k in range(3)
        }
        with self.assertRaisesRegex(SystemExit, "side = lower|upper"):
            collector.merge_grid("rid", bad)

    def test_only_a_one_sided_record_states_a_side(self) -> None:
        points = {k: _point(k, 0.95, "gated", one_sided=UPPER) for k in range(3)}
        with self.assertRaisesRegex(SystemExit, "states one_sided"):
            collector.merge_grid("rid", points)

    def test_one_sided_does_not_mix_with_another_role(self) -> None:
        points = {k: _point(k, 0.99, "one_sided", one_sided=UPPER) for k in range(2)}
        points[2] = _point(2, 0.95, "gated", one_sided=UPPER)
        with self.assertRaisesRegex(
            SystemExit, "another construction|incompatible roles|states one_sided"
        ):
            collector.merge_grid("rid", points)

    def test_an_unknown_role_is_refused(self) -> None:
        points = {k: _point(k, 0.95, "two_sided_ish") for k in range(3)}
        with self.assertRaisesRegex(SystemExit, "unknown coverage role"):
            collector.merge_grid("rid", points)

    def test_the_registry_writes_one_sided_after_role(self) -> None:
        import tomllib

        record = collector.merge_grid(
            "rid", {k: _point(k, 0.99, "one_sided", one_sided=UPPER) for k in range(3)}
        )
        record.update({key: "x" for key in collector.FIELDS if key not in record})
        record.update(measurement_sha="1" * 40)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "records.toml"
            collector.write_registry({"rid": record}, out)
            text = out.read_text(encoding="utf-8")
            parsed = tomllib.loads(text)["record"][0]
        self.assertEqual(parsed["one_sided"], UPPER)
        self.assertLess(text.index('role = "one_sided"'), text.index("one_sided = {"))
        self.assertLess(text.index("one_sided = {"), text.index("grid = ["))


class ConfirmedPassingRangeTest(unittest.TestCase):
    """A boundary record recovers a passing range only from an independent confirmation."""

    @staticmethod
    def boundary_record(failing: tuple[int, ...], role: str = "gated") -> dict:
        points = {
            k: _point(k, 0.90 if k in failing else 0.95, role, boundary=k in failing)
            for k in range(3)
        }
        return collector.merge_grid("rid", points)

    @staticmethod
    def confirmed(record: dict, passing: tuple[int, ...], **extra) -> dict:
        collector.attach_confirmation(
            "rid", record, {k: _point(k, 0.951, record["role"], **extra) for k in passing}
        )
        return record

    def test_the_upper_passing_points_recover_their_range_and_the_failure_stays(self) -> None:
        record = self.confirmed(self.boundary_record((0,)), (1, 2))
        self.assertEqual(record["confirmed_passing_range"], [400, 800])
        self.assertTrue(record["boundary"])
        self.assertEqual(record["observed"], 0.90)
        self.assertEqual([p["point"] for p in record["confirmation"]], [1, 2])
        self.assertTrue(record["grid"][0]["boundary"])

    def test_the_lower_passing_points_recover_their_range(self) -> None:
        record = self.confirmed(self.boundary_record((2,)), (0, 1))
        self.assertEqual(record["confirmed_passing_range"], [200, 400])

    def test_a_point_the_confirmation_did_not_pass_is_not_recovered(self) -> None:
        self.assertNotIn(
            "confirmed_passing_range", self.confirmed(self.boundary_record((0,)), (2,))
        )
        self.assertNotIn("confirmed_passing_range", self.confirmed(self.boundary_record((0,)), ()))

    def test_a_middle_failure_and_a_lone_point_are_not_subranges(self) -> None:
        self.assertNotIn(
            "confirmed_passing_range", self.confirmed(self.boundary_record((1,)), (0, 2))
        )
        self.assertNotIn(
            "confirmed_passing_range", self.confirmed(self.boundary_record((0, 1)), (2,))
        )

    def test_a_named_boundary_and_a_passing_record_recover_nothing(self) -> None:
        named = self.confirmed(self.boundary_record((0,), role="named_boundary"), (1, 2))
        self.assertNotIn("confirmation", named)
        passing = collector.merge_grid("rid", {k: _point(k, 0.95, "gated") for k in range(3)})
        collector.attach_confirmation("rid", passing, {1: _point(1, 0.95, "gated")})
        self.assertNotIn("confirmation", passing)

    def test_a_confirmation_of_another_design_is_refused(self) -> None:
        record = self.boundary_record((0,))
        with self.assertRaisesRegex(SystemExit, "another construction"):
            self.confirmed(record, (1,), estimator="foreign")
        with self.assertRaisesRegex(SystemExit, "re-measures the same design"):
            self.confirmed(record, (1,), n_min=999, n_max=999)

    def test_confirmation_lines_are_collected_apart_from_the_measurement(self) -> None:
        def line(k: int, confirmation: bool, failing: bool = False) -> str:
            payload = _point(
                k, 0.90 if failing else 0.951, "gated", boundary=failing, measured_at="a" * 40
            )
            if confirmation:
                payload["confirmation"] = True
            return "measurement-record " + json.dumps(payload)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            logs = []
            for k in range(3):
                measured = root / f"g.p{k}.log"
                write_text(measured, line(k, False, failing=k == 0) + "\n")
                logs.append(measured)
            for k in (1, 2):
                confirm = root / f"g.p{k}.confirm.log"
                write_text(confirm, line(k, True) + "\n")
                logs.append(confirm)
            records = collector.merged_records(logs)
            self.assertEqual(len(records), 1)
            self.assertEqual(next(iter(records.values()))["confirmed_passing_range"], [400, 800])
            # A confirmation line in a measurement log is refused, not merged in.
            write_text(logs[0], line(0, True) + "\n")
            with self.assertRaisesRegex(SystemExit, "is a confirmation line"):
                collector.merged_records(logs)

    def test_the_registry_writes_the_confirmation_after_role(self) -> None:
        import tomllib

        record = self.confirmed(self.boundary_record((0,)), (1, 2))
        record.update({key: "x" for key in collector.FIELDS if key not in record})
        record.update(measurement_sha="1" * 40)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "records.toml"
            collector.write_registry({"rid": record}, out)
            text = out.read_text(encoding="utf-8")
            parsed = tomllib.loads(text)["record"][0]
        self.assertEqual(parsed["confirmed_passing_range"], [400, 800])
        self.assertEqual([p["point"] for p in parsed["confirmation"]], [1, 2])
        self.assertLess(text.index('role = "gated"'), text.index("confirmation = ["))
        self.assertLess(text.index("confirmed_passing_range = "), text.index("grid = ["))


class ConfirmationMatchingTest(unittest.TestCase):
    """A confirmation combines with its measurement only when every matching axis agrees."""

    CONSTRUCTION = {
        "estimator": "aipw",
        "interval_method": "bootstrap_se",
        "se_kind": "",
        "dependence": "iid",
        "functional": "all_observed.mean",
        "identification": "point",
    }

    def measured(self) -> dict:
        points = {
            k: _point(k, 0.90 if k == 0 else 0.95, "gated", boundary=k == 0, **self.CONSTRUCTION)
            for k in range(3)
        }
        return collector.merge_grid("rid", points)

    def refused(self, **changed) -> str:
        """The refusal of a confirmation whose construction differs by `changed`."""
        record = self.measured()
        confirmation = {
            k: _point(k, 0.951, "gated", **{**self.CONSTRUCTION, **changed}) for k in (1, 2)
        }
        with self.assertRaises(SystemExit) as raised:
            collector.attach_confirmation("rid", record, confirmation)
        self.assertNotIn("confirmation", record, "nothing of a refused confirmation is combined")
        self.assertNotIn("confirmed_passing_range", record)
        self.assertTrue(record["boundary"] and record["grid"][0]["boundary"])
        return str(raised.exception)

    def test_an_identical_construction_combines(self) -> None:
        record = self.measured()
        confirmation = {k: _point(k, 0.951, "gated", **self.CONSTRUCTION) for k in (1, 2)}
        collector.attach_confirmation("rid", record, confirmation)
        self.assertEqual(record["confirmed_passing_range"], [400, 800])

    def test_calibration_subrange_construction_mismatch_refused(self) -> None:
        for field, other in (
            ("estimator", "linear_regression"),
            ("interval_method", "percentile_bootstrap"),
            ("se_kind", "hc3"),
        ):
            message = self.refused(**{field: other})
            self.assertIn("another construction", message)
            self.assertIn(field, message)

    def test_calibration_subrange_estimand_mismatch_refused(self) -> None:
        message = self.refused(functional="treated.mean_difference")
        self.assertIn("another construction", message)
        self.assertIn("functional", message)

    def test_calibration_subrange_nominal_level_mismatch_refused(self) -> None:
        message = self.refused(nominal=0.90)
        self.assertIn("another construction", message)
        self.assertIn("nominal", message)

    def test_calibration_subrange_dependence_mismatch_refused(self) -> None:
        message = self.refused(dependence="panel_cluster")
        self.assertIn("another construction", message)
        self.assertIn("dependence", message)

    def test_calibration_subrange_identification_mismatch_refused(self) -> None:
        message = self.refused(identification="partial")
        self.assertIn("another construction", message)
        self.assertIn("identification", message)

    def test_calibration_subrange_attestation_mismatch_refused(self) -> None:
        def line(k: int, measured_at: str, confirmation: bool = False) -> str:
            failing = k == 0 and not confirmation
            payload = _point(
                k,
                0.90 if failing else 0.951,
                "gated",
                boundary=failing,
                measured_at=measured_at,
                **self.CONSTRUCTION,
            )
            if confirmation:
                payload["confirmation"] = True
            return "measurement-record " + json.dumps(payload)

        attested, other = "a" * 40, "b" * 40
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            logs = []
            for k in range(3):
                measured = root / f"g.p{k}.log"
                write_text(measured, line(k, attested) + "\n")
                logs.append(measured)
            for k in (1, 2):
                confirm = root / f"g.p{k}.confirm.log"
                write_text(confirm, line(k, other, confirmation=True) + "\n")
                logs.append(confirm)
            # A confirmation measured at another commit is not combined with the measurement.
            with self.assertRaisesRegex(
                SystemExit, f"says it was measured at {other}, not at {attested}"
            ):
                collector.merged_records(logs, sha=attested)
            # The same commit combines.
            for k in (1, 2):
                write_text(
                    root / f"g.p{k}.confirm.log", line(k, attested, confirmation=True) + "\n"
                )
            records = collector.merged_records(logs, sha=attested)
            self.assertEqual(next(iter(records.values()))["confirmed_passing_range"], [400, 800])


class FourPointRangeTest(unittest.TestCase):
    """The derivation of a passing range does not depend on a grid of three points."""

    SIZES = (400, 800, 1600, 3200)

    def grid(self, failing: tuple[int, ...]) -> list[dict]:
        return [
            {"point": k, "n_min": n, "n_max": n, "boundary": k in failing}
            for k, n in enumerate(self.SIZES)
        ]

    def confirmed(self, points: tuple[int, ...]) -> list[dict]:
        return [
            {"point": k, "n_min": self.SIZES[k], "n_max": self.SIZES[k], "boundary": False}
            for k in points
        ]

    def test_the_upper_three_points_recover_800_to_3200(self) -> None:
        self.assertEqual(
            collector.confirmed_passing_range(self.grid((0,)), self.confirmed((1, 2, 3))),
            [800, 3200],
        )

    def test_without_confirmation_or_with_a_gap_in_it_nothing_is_recovered(self) -> None:
        self.assertIsNone(collector.confirmed_passing_range(self.grid((0,)), []))
        self.assertIsNone(
            collector.confirmed_passing_range(self.grid((0,)), self.confirmed((1, 3)))
        )

    def test_a_failed_interior_point_is_never_inside_a_range(self) -> None:
        # 400 passed, 800 failed, 1600 and 3200 passed: only the upper run is a subrange.
        grid = self.grid((1,))
        self.assertEqual(
            collector.confirmed_passing_range(grid, self.confirmed((0, 2, 3))), [1600, 3200]
        )
        # With three points the passing ends are lone points: no range at all.
        three = self.grid((1,))[:3]
        self.assertIsNone(collector.confirmed_passing_range(three, self.confirmed((0, 2))))


class GateProtocolTest(unittest.TestCase):
    def test_ledger_keeps_only_its_looks_in_original_audit_order(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "one.log"
            log.write_text(
                'measurement-decision-context {}\n'
                'test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n', encoding="utf-8"
            )
            decisions = {
                "one.recheck.log": [{"record_id": None, "covered": 1900}],
                "foreign.log": [{"record_id": None, "covered": 123}],
                "one.log": [{"record_id": None, "covered": 380}],
            }
            with patch.object(collector.coverage_decision_logs, "audit_logs", return_value=decisions):
                row = collector.gate_ledger([log], "a" * 40)["one"]
            self.assertEqual(row["coverage_decisions"], [
                {"log": "one.recheck.log", "record_id": "", "covered": 1900},
                {"log": "one.log", "record_id": "", "covered": 380},
            ])

    def test_marker_is_observed_in_log_never_inferred_and_survives_ledger_merge(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old, new = root / "old.log", root / "new.log"
            passed = "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n"
            old.write_text(passed, encoding="utf-8")
            new.write_text(
                "CALIBRATION_GATE_PROTOCOL population_linear\n" + passed, encoding="utf-8"
            )
            rows = collector.gate_ledger([old, new], "a" * 40)
            self.assertNotIn("protocol", rows["old"])
            self.assertEqual(rows["new"]["protocol"], "population_linear")
            ledger = root / "gates.toml"
            with patch.object(collector, "GATES", ledger):
                collector.write_gate_ledger({"old": rows["old"]}, {"new": rows["new"]})
            parsed = {
                row["group"]: row
                for row in collector.tomllib.loads(ledger.read_text(encoding="utf-8"))["gate"]
            }
            self.assertEqual(parsed, rows)
            new.write_text(
                "CALIBRATION_GATE_PROTOCOL population_linear\nCALIBRATION_GATE_PROTOCOL other\n"
                + passed,
                encoding="utf-8",
            )
            with self.assertRaisesRegex(SystemExit, "conflicting"):
                collector.gate_ledger([new], "a" * 40)
            new.write_text(
                "test knn_interval ... CALIBRATION_GATE_PROTOCOL population_linear\n" + passed,
                encoding="utf-8",
            )
            self.assertEqual(
                collector.gate_ledger([new], "a" * 40)["new"]["protocol"], "population_linear"
            )


class InterimLookCollectionTest(unittest.TestCase):
    """A job's looks are `<stem>.log`, an optional `<stem>.interim.log` and `<stem>.recheck.log`."""

    def config(self):
        return collector.coverage_decision.config_for_manifest({"groups": [{"label": "one"}]})

    def record(self, test, planned, covered):
        value = collector.coverage_decision.evaluate(
            self.config(), planned, planned, covered, 0.95, False
        )
        return {
            **_point(1, covered / planned, "gated", replicates=planned, bound_replicates=planned,
                     decision_protocol=value),
            "id": f"cov.{test}.v2_validation_none",
            "test": f"crates/x/tests/s.rs::{test}",
        }

    def write(self, directory, name, records, rechecked=(), asks=()):
        text = "".join(f"measurement-recheck-test {t}\n" for t in asks) + (
            "measurement-recheck please\n" if asks else ""
        )
        text += "".join("measurement-record " + json.dumps(r) + "\n" for r in records)
        text += "".join(f"measurement-rechecked-test {t}\n" for t in rechecked)
        path = Path(directory) / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_the_successor_of_each_look(self):
        names = {"g.p1.log", "g.p1.interim.log", "g.p1.recheck.log"}
        self.assertEqual(collector.successor_log("g.p1.log", names), "g.p1.interim.log")
        self.assertEqual(collector.successor_log("g.p1.interim.log", names), "g.p1.recheck.log")
        self.assertIsNone(collector.successor_log("g.p1.recheck.log", names))
        self.assertEqual(collector.successor_log("g.p1.log", {"g.p1.log", "g.p1.recheck.log"}), "g.p1.recheck.log")
        self.assertIsNone(collector.successor_log("g.p1.log", {"g.p1.log"}))
        self.assertEqual(
            collector.successor_log("g.p1.confirm.log", {"g.p1.confirm.log", "g.p1.confirm.recheck.log"}),
            "g.p1.confirm.recheck.log",
        )
        self.assertEqual(collector.measurement_log_group(Path("g.p1.interim.log")), "g")
        self.assertEqual(collector.measurement_log_group(Path("g.p1.recheck.log")), "g")

    def test_a_point_decided_at_the_interim_look_is_collected_at_1000_replicates(self):
        with tempfile.TemporaryDirectory() as directory:
            first = self.write(directory, "g.p1.log", [self.record("a", 400, 370)], asks=["a"])
            decided = self.write(directory, "g.p1.recheck.log", [self.record("a", 1000, 944)], rechecked=["a"])
            out = collector.record_lines([first, decided])
        point = out["cov.a.v2_validation_none"][1]
        self.assertEqual(point["replicates"], 1000)
        self.assertEqual(point["decision_protocol"]["planned_replicates"], 1000)
        self.assertEqual(point["decision_protocol"]["look_weight"], 0.125)
        self.assertEqual(point["decision_protocol"]["id"], collector.coverage_decision.ID)

    def test_each_test_is_collected_from_the_last_look_that_ran_it(self):
        with tempfile.TemporaryDirectory() as directory:
            first = self.write(
                directory, "g.p1.log",
                [self.record("a", 400, 370), self.record("b", 400, 371), self.record("c", 400, 380)],
                asks=["a", "b"])
            interim = self.write(
                directory, "g.p1.interim.log",
                [self.record("a", 1000, 925), self.record("b", 1000, 944)], rechecked=["a", "b"], asks=["a"])
            final = self.write(directory, "g.p1.recheck.log", [self.record("a", 2000, 1890)], rechecked=["a"])
            out = collector.record_lines([final, interim, first])
        planned = {rid.split(".")[1]: points[1]["decision_protocol"]["planned_replicates"]
                   for rid, points in out.items()}
        self.assertEqual(planned, {"a": 2000, "b": 1000, "c": 400})
        # A job whose interim look reran the whole group leaves nothing of the first pass.
        with tempfile.TemporaryDirectory() as directory:
            first = self.write(directory, "g.p1.log", [self.record("a", 400, 370)], asks=["a"])
            interim = self.write(directory, "g.p1.interim.log", [self.record("a", 1000, 925)], asks=["a"])
            final = self.write(directory, "g.p1.recheck.log", [self.record("a", 2000, 1890)])
            out = collector.record_lines([first, interim, final])
        self.assertEqual(out["cov.a.v2_validation_none"][1]["decision_protocol"]["planned_replicates"], 2000)

    def test_a_point_that_asked_for_a_recheck_needs_the_next_look_in_the_collection(self):
        with tempfile.TemporaryDirectory() as directory:
            sha = "a" * 40
            stamp = f"test result: ok. 1 passed; 0 failed;\nmeasurement-measured-at {sha}\n"
            def log(name, asks=False):
                path = Path(directory) / name
                path.write_text(("measurement-recheck please\n" if asks else "") + stamp, encoding="utf-8")
                return path
            first, interim, final = log("g.p1.log", True), log("g.p1.interim.log", True), log("g.p1.recheck.log")
            with patch.object(collector.coverage_decision_logs, "audit_logs", return_value={}):
                collector.check_logs([first, interim, final], sha)
                with self.assertRaisesRegex(SystemExit, "g.p1.interim.log: requested recheck is missing"):
                    collector.check_logs([first, interim], sha)
                with self.assertRaisesRegex(SystemExit, "g.p1.log: requested recheck is missing"):
                    collector.check_logs([first], sha)

    def test_the_gate_ledger_row_of_a_recordless_group_lists_every_look_in_order(self):
        sha = "a" * 40
        config = self.config()
        with tempfile.TemporaryDirectory() as directory:
            def log(name, context=""):
                path = Path(directory) / name
                path.write_text(
                    f"test result: ok. 1 passed; 0 failed;\nmeasurement-measured-at {sha}\n{context}",
                    encoding="utf-8")
                return path
            context = "measurement-decision-context " + collector.coverage_decision.canonical_json(config) + "\n"
            logs = [log("g.p1.log", context), log("g.p1.interim.log"), log("g.p1.recheck.log")]
            row = lambda covered: {  # noqa: E731
                "test": "t", "name": "n", "nominal": 0.95, "record_id": None, "grid_point": 1,
                "measured_at": sha, "decision_protocol": {"covered": covered}}
            decisions = {"g.p1.log": [row(370)], "g.p1.interim.log": [row(925)], "g.p1.recheck.log": [row(1890)]}
            with patch.object(collector.coverage_decision_logs, "audit_logs", return_value=decisions):
                rows = collector.gate_ledger(logs, sha)
        self.assertEqual(list(rows), ["g.p1"])
        self.assertEqual([entry["log"] for entry in rows["g.p1"]["coverage_decisions"]],
                         ["g.p1.log", "g.p1.interim.log", "g.p1.recheck.log"])
        self.assertEqual(rows["g.p1"]["decision_protocol"], config)


class FamilyDecisionRecordTest(unittest.TestCase):
    def config(self):
        return collector.coverage_decision.config_for_manifest({"groups": [{"label": "one"}]})

    def point(self, k=0, covered=1879, planned=2000):
        value = collector.coverage_decision.evaluate(
            self.config(), planned, planned, covered, 0.95, False
        )
        return _point(k, covered / planned, "gated", replicates=planned, decision_protocol=value)

    def test_grid_persists_only_a_unanimous_exact_measured_owner(self):
        from evidence_earning import measurement_digest

        owner = ["capability", "a"]
        points = {k: {**self.point(k), "result_unit": owner} for k in range(3)}
        owned = collector.merge_grid("id", points)
        self.assertEqual(owned["result_unit"], owner)
        points[1]["result_unit"] = ["capability", "b"]
        mixed = collector.merge_grid("id", points)
        self.assertNotIn("result_unit", mixed)
        self.assertNotEqual(measurement_digest(owned), measurement_digest(mixed))
        del points[1]["result_unit"]
        self.assertNotIn("result_unit", collector.merge_grid("id", points))
        with self.assertRaisesRegex(ValueError, "invalid result_unit"):
            collector.measurement_owner({"result_unit": ["matrix", "a\tb"]})

    def test_exact_owner_requires_a_bound_attempt_for_every_score(self):
        payload = {**self.point(), "id": "id", "result_unit": ["capability", "a"],
                   "bound_replicates": 1999}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.p0.log"
            path.write_text("measurement-record " + json.dumps(payload) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "bound owner on every attempt"):
                collector.record_lines([path])

    def test_refused_replicates_keep_the_owner_within_the_skip_cap(self):
        base = {**self.point(), "id": "id", "result_unit": ["capability", "a"]}
        # 20 of 2000 refused is the cap; a skip after a bind is bound and refused.
        for bound in (1980, 1990, 2000):
            self.assertIsNone(collector.owned_attempts_problem(
                {**base, "bound_replicates": bound, "refused_replicates": 20}))
        self.assertRegex(collector.owned_attempts_problem(
            {**base, "bound_replicates": 1979, "refused_replicates": 20}), "bound owner")
        self.assertRegex(collector.owned_attempts_problem(
            {**base, "bound_replicates": 1960, "refused_replicates": 40}), "skip cap")
        self.assertRegex(collector.owned_attempts_problem(
            {**base, "bound_replicates": 2000, "refused_replicates": -1}), "invalid")

    def test_a_bad_assay_rejects_its_group_and_collects_the_others(self):
        owned = {**self.point(1), "id": "bad.v2_validation_none", "result_unit": ["capability", "a"],
                 "bound_replicates": 1000, "test": "crates/x/tests/bad.rs::t"}
        sibling = {**self.point(1), "id": "sibling.v2_validation_none", "test": "crates/x/tests/bad.rs::t"}
        good = {**self.point(1), "id": "good.v2_validation_none", "test": "crates/x/tests/good.rs::t"}
        with tempfile.TemporaryDirectory() as directory:
            bad_log = Path(directory) / "bad.log"
            good_log = Path(directory) / "good.log"
            bad_log.write_text("".join(
                "measurement-record " + json.dumps(row) + "\n" for row in (sibling, owned)),
                encoding="utf-8")
            good_log.write_text("measurement-record " + json.dumps(good) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "bound owner"):
                collector.record_lines([bad_log, good_log])
            rejected: dict[str, dict] = {}
            out = collector.record_lines([bad_log, good_log], rejected=rejected)
            self.assertEqual(set(out), {"good.v2_validation_none"})
            self.assertEqual(set(rejected), {"bad"})
            self.assertEqual(rejected["bad"]["ids"],
                             {"bad.v2_validation_none", "sibling.v2_validation_none"})
            self.assertRegex(rejected["bad"]["reasons"][0], "bad.log: record bad.* requires")

    def test_near_nominal_monte_carlo_miss_retains_exact_metadata_each_grid(self):
        points = {k: self.point(k, 1879 + k) for k in range(3)}
        record = collector.merge_grid("id", points)
        self.assertEqual(record["decision_protocol"], points[0]["decision_protocol"])
        self.assertEqual(
            [p["decision_protocol"]["covered"] for p in record["grid"]], [1879, 1880, 1881]
        )
        self.assertTrue(all(collector.grid_fields_valid(p, record) for p in record["grid"]))

    def test_auxiliary_counts_must_match_the_record_and_point(self):
        measurement = 'measurement-record {"id":"wide","grid_point":1}'
        supplement = 'measurement-design-counts {"id":"wide","grid_point":1,"counts":{"overlap_refusals":17}}'
        records = collector.study_record_lines(measurement + "\n" + supplement)
        self.assertEqual(records[0]["overlap_refusals"], 17)
        with self.assertRaisesRegex(ValueError, "no matching measurement"):
            collector.study_record_lines(measurement + "\n" + supplement.replace('"grid_point":1', '"grid_point":0'))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            collector.study_record_lines("\n".join([measurement, supplement, supplement]))

    def test_exact_panel_provenance_keeps_attempted_returned_and_covered(self):
        points = {i: self.point(i, 1880) for i in range(3)}
        for point in points.values():
            point.update(
                observed=1880 / 1993,
                replicates=1993,
                decision_protocol=collector.coverage_decision.evaluate(
                    self.config(), 2000, 1993, 1880, 0.95, False
                ),
                query="SyntheticControl",
                functional="synthetic_control/posterior_average+donors=20+post_periods=5",
                bound_replicates=1993,
                interval_counts={"attempted": 2000, "returned": 1993, "covered": 1880},
            )
        record = collector.merge_grid("id", points)
        self.assertEqual(record["grid"][1]["interval_counts"], points[1]["interval_counts"])
        self.assertTrue(all(collector.grid_fields_valid(p, record) for p in record["grid"]))
        missing_counts = dict(record["grid"][1])
        del missing_counts["interval_counts"]
        self.assertFalse(collector.grid_fields_valid(missing_counts, record))
        points[1]["interval_counts"]["covered"] += 1
        with self.assertRaisesRegex(SystemExit, "returned-interval counts"):
            collector.merge_grid("id", points)

    def test_conditional_coverage_retains_refusals_and_requires_every_return_bound(self):
        points = {k: {**self.point(k), "bound_replicates": 2000, "overlap_refusals": 100 + k}
                  for k in range(3)}
        record = collector.merge_grid("id", points)
        self.assertEqual([p["overlap_refusals"] for p in record["grid"]], [100, 101, 102])
        self.assertTrue(all(collector.grid_fields_valid(p, record) for p in record["grid"]))
        points[0]["bound_replicates"] = 1999
        with self.assertRaisesRegex(SystemExit, "bound interval"):
            collector.merge_grid("id", points)
        del points[0]["overlap_refusals"]
        with self.assertRaisesRegex(SystemExit, "different coverage denominators"):
            collector.merge_grid("id", points)

    def test_panel_prediction_requires_independent_precision_and_equivalence(self):
        record = {
            "query": "SyntheticControl",
            "functional": "synthetic_control/posterior_average+donors=40+post_periods=5",
            "dgp": "wider.rs::convex_donor_panel_iid_noise",
        }

        def point(covered, returned, attempted):
            return {
                "role": "gated", "boundary": False, "n_min": 30, "n_max": 30,
                "observed": covered / returned, "replicates": returned,
                "interval_counts": {"attempted": attempted, "returned": returned, "covered": covered},
            }

        self.assertIsNone(collector.panel_prediction_problem(record, point(1895, 1993, 2000)))
        self.assertIsNotNone(collector.panel_prediction_problem(record, point(365, 400, 400)))
        self.assertIsNotNone(collector.panel_prediction_problem(record, point(1820, 1993, 2000)))
        self.assertIsNotNone(collector.panel_prediction_problem(record, point(1978, 1993, 2000)))
        self.assertIsNotNone(collector.panel_prediction_problem(record, point(1805, 1900, 2000)))
        partial = point(1895, 1993, 2000)
        partial["n_max"] = 40
        self.assertIsNotNone(collector.panel_prediction_problem(record, partial))

    def test_conditional_sequential_grid_cannot_drop_all_refusal_counts(self):
        points = {i: self.point(i) for i in range(3)}
        for p in points.values():
            p.update(query="SequentialContrast", dgp="fixture.rs::sequential_panel_wide_probabilities")
        with self.assertRaisesRegex(SystemExit, "missing overlap refusal count"):
            collector.merge_grid("id", points)
        for p in points.values():
            p.update(overlap_refusals=0, bound_replicates=p["replicates"])
        record = collector.merge_grid("id", points)
        point = dict(record["grid"][0])
        del point["overlap_refusals"]
        self.assertFalse(collector.grid_fields_valid(point, record))

    def test_named_boundary_grid_point_retains_its_separate_boundary_role(self):
        points = {k: self.point(k) for k in range(3)}
        points[0] = _point(0, 0.8, "named_boundary", boundary=True)
        record = collector.merge_grid("id", points)
        self.assertEqual(record["role"], "named_boundary")
        self.assertNotIn("decision_protocol", record)
        self.assertIn("decision_protocol", record["grid"][1])

    def test_false_counts_incompatible_final_and_mixed_family_are_rejected(self):
        bad = self.point()
        bad["decision_protocol"]["covered"] += 1
        with self.assertRaisesRegex(SystemExit, "counts|p_value|compatibility"):
            collector.merge_grid(
                "id",
                {
                    k: {**bad, "grid_point": k, "n_min": 100 * (k + 1), "n_max": 100 * (k + 1)}
                    for k in range(3)
                },
            )
        with self.assertRaisesRegex(SystemExit, "incompatible"):
            collector.merge_grid("id", {k: self.point(k, 1500) for k in range(3)})
        points = {k: self.point(k) for k in range(3)}
        del points[1]["decision_protocol"]
        with self.assertRaisesRegex(SystemExit, "mix coverage decision"):
            collector.merge_grid("id", points)

    def test_intermediate_incompatible_look_is_audited_without_claiming_a_pass(self):
        payload = self.point(0, 300, 400)
        collector.validate_point_decision(payload)
        with self.assertRaisesRegex(SystemExit, "incompatible"):
            collector.validate_point_decision(payload, final=True)

    def test_fresh_confirmation_rejected_and_optional_metadata_roundtrips(self):
        record = collector.merge_grid("id", {k: self.point(k) for k in range(3)})
        with self.assertRaisesRegex(SystemExit, "confirmation"):
            collector.attach_confirmation("id", record, {0: self.point()})
        encoded = collector.toml_value("grid", record["grid"])
        decoded = collector.tomllib.loads("grid = " + encoded)["grid"]
        self.assertEqual(decoded, record["grid"])


if __name__ == "__main__":
    unittest.main()
