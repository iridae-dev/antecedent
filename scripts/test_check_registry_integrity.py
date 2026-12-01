"""The registry integrity check refuses a retired capability catalog."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from _repo import ensure_scripts_on_path

ensure_scripts_on_path()
from parity_rows import retired_catalog_problems  # noqa: E402


class RetiredCatalog(unittest.TestCase):
    def problems(self, files: dict[str, str]) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel, text in files.items():
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_text(text, encoding="utf-8")
            return retired_catalog_problems(root)

    def test_a_capabilities_table_is_refused_in_each_registry_directory(self) -> None:
        for base in ("contract", "release", "engineering", "assurance/support"):
            with self.subTest(base):
                found = self.problems({f"{base}/stale.toml": '[[capabilities]]\nid = "x"\n'})
                self.assertEqual(len(found), 1)
                self.assertIn(f"{base}/stale.toml: capability inventories are retired", found[0])

    def test_other_tables_and_directories_are_not_a_catalog(self) -> None:
        self.assertEqual(self.problems({"release/other.toml": '[[route]]\nid = "x"\n'}), [])
        self.assertEqual(self.problems({"docs/x.toml": '[[capabilities]]\nid = "x"\n'}), [])
        self.assertEqual(self.problems({"release/x.toml": '# [[capabilities]] in a comment\n'}), [])

    def test_the_repository_has_no_retired_catalog(self) -> None:
        from _repo import REPO_ROOT

        self.assertEqual(retired_catalog_problems(REPO_ROOT), [])


if __name__ == "__main__":
    unittest.main()
