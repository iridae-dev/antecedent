"""Assurance records and their single check reject deliberately broken inputs."""


import copy
import os
import sys
import threading
import unittest
from unittest import mock

import _paths  # noqa: F401
import formal_receipts
import proofs
from _repo import REPO_ROOT, load_toml


class ProofRecordsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = REPO_ROOT
        cls.data = proofs.load_records(cls.root / proofs.RECORDS)
        cls.toolchain = load_toml(cls.root / proofs.TOOLCHAIN)

    def test_the_committed_records_are_well_formed(self):
        self.assertEqual(proofs.validate(self.root, self.data, self.toolchain), [])

    def test_a_result_block_is_not_read(self):
        committed = load_toml(self.root / proofs.RECORDS)
        self.assertTrue(any("result" in record for record in committed["records"]))
        self.assertFalse(any("result" in record for record in self.data["records"]))

    def test_a_record_carries_no_result(self):
        self.assertNotIn("result", proofs.RECORD_KEYS)
        broken = copy.deepcopy(self.data)
        broken["records"][0]["result"] = {"inputs_digest": "0" * 64, "checked_commit": "0" * 40}
        self.assertTrue(proofs.validate(self.root, broken, self.toolchain))

    def test_broken_declarations_are_rejected(self):
        mutations = {
            "unknown check kind": lambda r: r["checks"][0].update(kind="verified"),
            "theorem not declared": lambda r: r["checks"][0]["theorems"].append("Antecedent.Missing.no_such"),
            "no operations": lambda r: r.update(operations=[]),
            "nothing trusted": lambda r: r.update(trusted=[]),
            "no checks": lambda r: r.update(checks=[]),
            "a file that does not exist": lambda r: r["checks"][0].update(files=["assurance/proofs/Antecedent/NoSuch.lean"]),
        }
        for name, mutate in mutations.items():
            with self.subTest(name):
                broken = copy.deepcopy(self.data)
                mutate(broken["records"][0])
                self.assertTrue(proofs.validate(self.root, broken, self.toolchain))

    def test_a_pin_that_disagrees_is_rejected(self):
        broken = copy.deepcopy(self.toolchain)
        broken["lean"] = "leanprover/lean4:v0.0.0"
        self.assertTrue(proofs.validate(self.root, self.data, broken))

    def test_owed_receipts_are_reported_with_the_command_that_earns_them(self):
        lines = proofs.owed_report({"a.record": ["manifest_owed:no pass"], "b.record": ["x"] * 5}, 4,
                                   "python3 assurance/proofs.py run")
        self.assertIn("2 of 4 owe a receipt", lines[0])
        self.assertIn("python3 assurance/proofs.py run", lines[0])
        self.assertTrue(any("owed a.record" in line for line in lines))
        self.assertTrue(any("2 more" in line for line in lines))
        self.assertEqual(proofs.owed_report({}, 4, "run"), [])

    def test_a_record_without_a_receipt_is_owed(self):
        owing = formal_receipts.owed(self.root, [{"id": "no.such.record", "checks": [{"kind": "machine_checked_proof"}]}])
        self.assertIn("no.such.record", owing)


class EarningRunTest(unittest.TestCase):
    TOOLCHAIN = {"lean": "leanprover/lean4:v4.1.0", "aeneas": "1", "kani": "0.68.0"}

    def records(self):
        def kani(*names):
            return {"kind": "bounded_model_check", "harnesses": [{"name": n} for n in names]}
        return [{"id": "r.a", "checks": [kani("h1", "h2")]},
                {"id": "r.b", "checks": [kani("h3")]},
                {"id": "r.c", "checks": [{"kind": "machine_checked_proof", "files": ["assurance/proofs/Antecedent/Standing.lean"], "theorems": ["T"]}]}]

    def fake(self, failing=(), log=None):
        lock = threading.Lock()
        def invoke(command, cwd, *, label=None):
            with lock:
                if log is not None:
                    log.append(command)
            if command[:3] == ["cargo", "kani", "--version"]:
                return "Kani Rust Verifier 0.68.0"
            if command[:3] == ["lake", "env", "lean"] and command[3] == "--version":
                return "Lean (version 4.1.0, x)"
            if command[:3] == ["lake", "env", "lean"]:
                return "'T' does not depend on any axioms"
            if command[-1] in failing:
                raise proofs.PhaseFailed("boom", "tail of " + command[-1])
            return ""
        return invoke

    def test_passing_records_are_kept_when_another_fails(self):
        with mock.patch.object(proofs, "_invoke", self.fake(failing={"h3"})):
            execution, failures = proofs._earn(REPO_ROOT, self.records(), self.TOOLCHAIN)
        self.assertEqual(set(failures), {"kani:h3"})
        self.assertIn("tail of h3", failures["kani:h3"])
        by_id = {r["id"]: proofs._record_failures(r, execution, failures) for r in self.records()}
        self.assertEqual(by_id, {"r.a": [], "r.b": ["kani:h3"], "r.c": []})

    def test_a_failed_tool_fails_only_its_records(self):
        with mock.patch.object(proofs, "_invoke", self.fake(failing={"Antecedent.Standing"})):
            execution, failures = proofs._earn(REPO_ROOT, self.records(), self.TOOLCHAIN)
        by_id = {r["id"]: proofs._record_failures(r, execution, failures) for r in self.records()}
        self.assertEqual(by_id, {"r.a": [], "r.b": [], "r.c": ["lean"]})

    def test_every_harness_runs_once_and_the_first_builds_alone(self):
        log = []
        with mock.patch.object(proofs, "_invoke", self.fake(log=log)), \
                mock.patch.dict(os.environ, {"ANTECEDENT_KANI_JOBS": "3"}):
            proofs._earn(REPO_ROOT, self.records()[:2], self.TOOLCHAIN)
        harness_runs = [c[-1] for c in log if "--harness" in c]
        self.assertEqual(harness_runs[0], "h1")
        self.assertEqual(sorted(harness_runs), ["h1", "h2", "h3"])

    def test_kani_parallelism_defaults_leave_cores_free_and_can_be_overridden(self):
        with mock.patch.dict(os.environ, {}, clear=False), mock.patch.object(os, "cpu_count", return_value=16):
            os.environ.pop("ANTECEDENT_KANI_JOBS", None)
            self.assertEqual(proofs.kani_jobs(), 4)
        with mock.patch.object(os, "cpu_count", return_value=2), \
                mock.patch.dict(os.environ, {"ANTECEDENT_KANI_JOBS": ""}):
            self.assertEqual(proofs.kani_jobs(), 1)
        with mock.patch.dict(os.environ, {"ANTECEDENT_KANI_JOBS": "6"}):
            self.assertEqual(proofs.kani_jobs(), 6)

    def test_invoke_heartbeats_and_reports_the_failure_tail(self):
        with mock.patch.object(proofs, "HEARTBEAT_SECONDS", 0.2), mock.patch("builtins.print") as shown:
            proofs._invoke([sys.executable, "-c", "import time; time.sleep(0.7)"], REPO_ROOT, label="slow")
        self.assertTrue(any("still running" in str(c.args[0]) for c in shown.call_args_list))
        with self.assertRaises(proofs.PhaseFailed) as caught, mock.patch("builtins.print"):
            proofs._invoke([sys.executable, "-c", "print('a'); raise SystemExit(3)"], REPO_ROOT)
        self.assertIn("a", caught.exception.tail)

    def test_run_publishes_only_the_records_that_passed(self):
        records = self.records()
        published = []
        source = mock.MagicMock()
        source.__enter__.return_value = (REPO_ROOT, "f" * 40)
        with mock.patch.object(formal_receipts, "committed_source", return_value=source), \
                mock.patch.object(proofs, "load_records", return_value={"records": records}), \
                mock.patch.object(proofs, "load_toml", return_value=self.TOOLCHAIN), \
                mock.patch.object(proofs, "validate", return_value=[]), \
                mock.patch.object(formal_receipts.evidence, "Checker"), \
                mock.patch.object(formal_receipts, "manifest", side_effect=lambda r, *a: {"record": r["id"]}), \
                mock.patch.object(formal_receipts, "publish", side_effect=lambda root, m: published.extend(m)), \
                mock.patch.object(proofs, "_invoke", self.fake(failing={"h3"})), \
                mock.patch("builtins.print"):
            status = proofs.run([])
        self.assertEqual(status, 1)
        self.assertEqual(sorted(m["record"] for m in published), ["r.a", "r.c"])


class BindingScopeTest(unittest.TestCase):
    """What a record's receipt binds: the proof sources and the Rust the proof is about."""

    class Checker:
        root = REPO_ROOT

        def __init__(self, changed=()):
            self.changed = tuple(changed)

        def path(self, rel):
            return REPO_ROOT / rel

        def members(self, rel):
            import subprocess
            return subprocess.run(["git", "ls-files", rel], cwd=REPO_ROOT, capture_output=True,
                                  text=True, check=True).stdout.split()

        def input_digest(self, kind, path):
            return "changed" if path.startswith(self.changed) else "same"

    @classmethod
    def setUpClass(cls):
        cls.records = {r["id"]: r for r in proofs.load_records(REPO_ROOT / proofs.RECORDS)["records"]}

    def digests(self, record_id, changed=()):
        return {(i["kind"], i["path"]): i["digest"]
                for i in formal_receipts.inputs(self.Checker(changed), self.records[record_id])}

    def test_a_change_in_an_unrelated_crate_leaves_a_kani_record_current(self):
        record = "identity.static_graph_and_law_identities"
        self.assertNotIn(("tree", "crates/antecedent-estimate/src"), self.digests(record))
        self.assertEqual(self.digests(record), self.digests(record, ("crates/antecedent-estimate/",)))
        self.assertEqual(self.digests(record), self.digests(record, ("python/",)))

    def test_a_change_in_a_closure_crate_flags_a_kani_record(self):
        record = "identity.static_graph_and_law_identities"
        self.assertNotEqual(self.digests(record), self.digests(record, ("crates/antecedent-graph/src",)))
        self.assertNotEqual(self.digests(record), self.digests(record, ("assurance/proofs/kani",)))

    def test_lean_inputs_follow_imports_and_do_not_bind_the_umbrella(self):
        proof = "assurance/proofs/Antecedent/"
        for rid in self.records:
            paths = {path for _, path in self.digests(rid)}
            self.assertNotIn(proof.rstrip("/"), paths)
            self.assertNotIn(proof.rstrip("/") + ".lean", paths)
        ledger = "ledger.machine_invariants"
        for name in ("LedgerMachine", "Revalidation"):
            self.assertNotEqual(self.digests(ledger), self.digests(ledger, (proof + name + ".lean",)))
        self.assertEqual(self.digests(ledger), self.digests(ledger, (proof + "Composition.lean",)))
        self.assertFalse(any(path.endswith(".lean") for _, path in
                             self.digests("acceptance.retained_artifact")))
        kernel = self.digests("composition.admission_kernel")
        self.assertIn(("file", proof + "Composition.lean"), kernel)
        self.assertNotIn(("file", proof + "UnitEvidence.lean"), kernel)

    def test_unsupported_imports_cannot_silently_hide_a_dependency(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as folder:
            checker = self.Checker()
            checker.path = lambda rel: Path(folder) / rel
            root = checker.path("assurance/proofs/Antecedent")
            root.mkdir(parents=True)
            main = root / "Main.lean"
            main.write_text("/- import Missing /- nested -/ -/\npublic import Antecedent.Helper\n", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                formal_receipts.lean_closure(checker, {"Antecedent.Main"})
            (root / "Helper.lean").write_text("import Std.Tactic\n", encoding="utf-8")
            self.assertEqual(len(formal_receipts.lean_closure(checker, {"Antecedent.Main"})), 2)
            main.write_text("import\n  Antecedent.Helper\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsupported Lean import"):
                formal_receipts.lean_closure(checker, {"Antecedent.Main"})

    def test_replays_bind_the_runner_package_and_its_transitive_sources(self):
        ledger = self.digests("ledger.machine_traces")
        composition = self.digests("composition.declaration_traces")
        for paths in (ledger, composition):
            self.assertIn(("tree", "crates/antecedent-core/src"), paths)
            self.assertIn(("file", "assurance/replay/Cargo.lock"), paths)
            self.assertNotIn(("tree", "crates"), paths)
            self.assertNotIn(("tree", "crates/antecedent/src"), paths)
        self.assertIn(("tree", "crates/antecedent-contract/src"), ledger)
        self.assertNotIn(("tree", "crates/antecedent-contract/src"), composition)
        self.assertIn(("tree", "crates/antecedent-kernels/src"), composition)
        self.assertNotIn(("tree", "crates/antecedent-kernels/src"), ledger)
        self.assertIn(("tree", "crates"), self.digests("compiler.handoff_traces"))

    def test_a_lean_only_record_ignores_crates(self):
        lean_only = {"id": "x", "checks": [{"kind": "machine_checked_proof", "files": ["assurance/proofs/Antecedent/Standing.lean"], "theorems": ["T"]}]}
        paths = [i["path"] for i in formal_receipts.inputs(self.Checker(), lean_only)]
        self.assertFalse([p for p in paths if p.startswith(("crates", "python", ".cargo", "Cargo"))])

    def test_nothing_binds_python_or_derived_outputs_for_a_proof(self):
        import derived_outputs
        for rid in self.records:
            paths = [i["path"] for i in formal_receipts.inputs(self.Checker(), self.records[rid])]
            self.assertFalse([p for p in paths if p == "python" or p.startswith("python/")], rid)
            self.assertFalse(set(paths) & derived_outputs.TRACE_OUTPUTS, rid)

    def test_an_aeneas_record_binds_the_extracted_crates_not_every_crate(self):
        paths = {i["path"] for i in formal_receipts.inputs(
            self.Checker(), self.records["identity.canonical_framing_injective"])}
        self.assertIn("crates/antecedent-core/src", paths)
        self.assertIn("assurance/proofs/rust/extract.sh", paths)
        self.assertIn("assurance/proofs/rust/AntecedentRust/Extracted/Framing/FunsExternal.lean", paths)
        self.assertNotIn("assurance/proofs/rust/AntecedentRust/Admission.lean", paths)
        self.assertNotIn("crates", paths)
        self.assertNotIn("crates/antecedent-graph/src", paths)


if __name__ == "__main__":
    unittest.main()
