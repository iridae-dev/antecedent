"""Measurement groups name exact, source-backed libtest identities."""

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

import unittest

from _repo import REPO_ROOT, ensure_scripts_on_path

ensure_scripts_on_path()
import measurement_runner as runner  # noqa: E402 -- local helper path is installed immediately above
from test_evidence import (  # noqa: E402
    libtest_name,
    rust_items,
    target_files,
)


class CalibrationExactFilters(unittest.TestCase):
    groups = runner.load_groups(REPO_ROOT)

    def test_library_groups_name_the_exact_registered_test(self):
        library = [g for g in self.groups if g.target == "lib"]
        self.assertTrue(library)
        cache = {}
        for group in library:
            with self.subTest(group=group.label):
                lib = (REPO_ROOT / "crates" / group.package / "src/lib.rs").resolve()
                if group.package not in cache:
                    names = set()
                    for path in target_files(lib, lib.parent.parent):
                        for item in rust_items(path)[1]:
                            if item.kind == "fn" and any(
                                "test" in attr for attr in item.attrs
                            ):
                                names.add(libtest_name(path, item.name, lib))
                    cache[group.package] = names
                for exact in group.tests:
                    self.assertIn(
                        exact,
                        cache[group.package],
                        f"missing exact libtest identity: {group.package}::{exact}",
                    )

    def test_whole_file_groups_name_no_exact_test(self):
        whole_file = [g for g in self.groups if g.tests is None]
        for group in whole_file:
            with self.subTest(group=group.label):
                self.assertNotEqual(
                    group.target, "lib", "a library group must name exact tests"
                )
                args = runner.libtest_args(group)
                self.assertNotIn("--exact", args)
                self.assertFalse(
                    [a for a in args if not a.startswith("--") and a != "1"]
                )


if __name__ == "__main__":
    unittest.main()
