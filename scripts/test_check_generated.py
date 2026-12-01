"""The generated-files check runs every generator once and reports every failure."""

from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from _repo import REPO_ROOT, ensure_scripts_on_path

ensure_scripts_on_path()
import check_generated as check  # noqa: E402


class TableRunner(unittest.TestCase):
    def table(self, root: Path) -> dict:
        (root / "ok.py").write_text("print('current')\n", encoding="utf-8")
        (root / "stale.py").write_text(
            "import sys\nprint('x.md: generated table is stale')\nsys.exit(1)\n", encoding="utf-8"
        )
        (root / "silent.py").write_text("import sys\nsys.exit(3)\n", encoding="utf-8")
        return {
            "ok": ["ok.py"],
            "stale": ["stale.py"],
            "silent": ["silent.py"],
            "callable-stale": lambda: ["a.toml: stale"],
            "callable-ok": lambda: [],
            "callable-raises": lambda: (_ for _ in ()).throw(ValueError("cannot render")),
        }

    def test_every_failing_entry_is_reported_and_current_ones_are_not(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            failed = check.run_all(self.table(root), root=root)
        self.assertEqual(
            sorted(failed), ["callable-raises", "callable-stale", "silent", "stale"]
        )
        self.assertEqual(failed["stale"], ["x.md: generated table is stale"])
        self.assertEqual(failed["callable-stale"], ["a.toml: stale"])
        self.assertIn("exited 3", failed["silent"][0])
        self.assertIn("cannot render", failed["callable-raises"][0])

    def test_only_selects_entries_and_jobs_do_not_change_the_verdict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            table = self.table(root)
            self.assertEqual(check.run_all(table, ["ok", "callable-ok"], root=root), {})
            serial = check.run_all(table, root=root, jobs=1)
            parallel = check.run_all(table, root=root, jobs=4)
        self.assertEqual(serial, parallel)


class RepositoryTable(unittest.TestCase):
    def test_every_command_names_an_existing_script(self) -> None:
        for name, entry in check.GENERATED.items():
            if callable(entry):
                continue
            with self.subTest(name):
                self.assertTrue((REPO_ROOT / entry[0]).is_file(), entry[0])

    def test_list_prints_every_entry_and_runs_nothing(self) -> None:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = check.main(["--list"])
        self.assertEqual(status, 0)
        self.assertEqual(
            [line.split(":")[0] for line in out.getvalue().splitlines()], list(check.GENERATED)
        )

    def test_an_unknown_entry_is_refused(self) -> None:
        with redirect_stderr(io.StringIO()):
            self.assertEqual(check.main(["--only", "no-such-entry"]), 2)

    def test_the_table_has_each_generator_once(self) -> None:
        commands = [" ".join(e) for e in check.GENERATED.values() if not callable(e)]
        self.assertEqual(len(commands), len(set(commands)))
        for expected in (
            "generate_claim_inventory.py",
            "generate_support_cell_blocks.py",
            "generate_reason_details.py",
            "generate_host_schema.py",
            "generate_method_provenance.py",
            "generate_conformance_docs.py",
            "generate_support_matrix_docs.py",
        ):
            self.assertTrue(any(expected in c for c in commands), expected)


if __name__ == "__main__":
    unittest.main()
