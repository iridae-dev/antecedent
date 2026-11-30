"""Fault controls for the child-process test selector check."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import check_child_test_selectors as selectors


def tree(source: str) -> Path:
    root = Path(tempfile.mkdtemp(prefix="child-selectors-"))
    (root / "crates/p/tests").mkdir(parents=True)
    (root / "crates/p/tests/t.rs").write_text(source, encoding="utf-8")
    return root


class ChildTestSelectors(unittest.TestCase):
    def test_child_selectors_are_accepted_or_refused(self):
        cases = [
            ("a module path name with a run assertion passes", selectors.GOOD, None),
            (
                "a bare name is refused",
                selectors.GOOD.replace("module_path!()", "other()"),
                "module_path!()",
            ),
            (
                "a hard-coded module path is refused",
                selectors.GOOD.replace("module_path!()", '"suite::m"'),
                "",
            ),
            (
                "a missing run assertion is refused",
                selectors.GOOD.replace("running 1 test", "ok"),
                "running 1 test",
            ),
            (
                "files without a child spawn are ignored",
                '#[ignore = "run with --exact"]\nfn f() {}',
                None,
            ),
        ]
        for name, source, refusal in cases:
            with self.subTest(name):
                problems = selectors.check(tree(source))
                if refusal is None:
                    self.assertEqual(problems, [], name)
                else:
                    self.assertEqual(len(problems), 1, name)
                    self.assertIn(refusal, problems[0], name)

    def test_self_test_passes_and_the_repository_is_clean(self):
        self.assertEqual(selectors.self_test(), 0)
        self.assertEqual(selectors.check(selectors.REPO_ROOT), [])


if __name__ == "__main__":
    unittest.main()
