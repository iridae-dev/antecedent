"""Test-registry checker: tests compiled by no target."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from _repo import ensure_scripts_on_path

ensure_scripts_on_path()
import check_test_registry as check  # noqa: E402


def crate_with(root: Path, files: dict[str, str], manifest: str) -> Path:
    crate = root / "crates" / "demo"
    (crate / "tests").mkdir(parents=True)
    (crate / "Cargo.toml").write_text(manifest, encoding="utf-8")
    for name, text in files.items():
        (crate / "tests" / name).write_text(text, encoding="utf-8")
    return crate


MANIFEST = '[package]\nname = "demo"\nautotests = false\n\n[[test]]\nname = "suite_01"\npath = "tests/suite_01.rs"\n'


class TestTargetChecks(unittest.TestCase):
    def test_orphan_detection_follows_only_real_includes(self) -> None:
        include_outer = '#[path = "outer.rs"]\nmod outer;\n'
        orphan_of = {
            "comment": '// #[path = "orphan.rs"] mod orphan;\n',
            "string literal": 'const DECOY: &str = r#"#[path = "orphan.rs"] mod orphan;"#;\n',
            "disabled module": '#[cfg(any())]\n#[path = "orphan.rs"] mod orphan;\n',
        }
        # (name, files in tests/, manifest, extra files relative to the crate, expected orphans)
        cases = [
            *(
                (
                    f"a {kind} does not register an orphan",
                    {"suite_01.rs": declaration, "orphan.rs": ""},
                    MANIFEST,
                    {},
                    ["demo/tests/orphan.rs"],
                )
                for kind, declaration in orphan_of.items()
            ),
            (
                "an unregistered suite and its includes are orphans",
                {
                    "suite_01.rs": "",
                    "suite_02.rs": '#[path = "hidden.rs"]\nmod hidden;\n',
                    "hidden.rs": "",
                },
                MANIFEST,
                {},
                ["demo/tests/hidden.rs", "demo/tests/suite_02.rs"],
            ),
            (
                "a file included through another included file is compiled",
                {
                    "suite_01.rs": include_outer,
                    "outer.rs": '#[path = "inner.rs"]\nmod inner;\n',
                    "inner.rs": "",
                },
                MANIFEST,
                {},
                [],
            ),
            (
                "a file no target includes is an orphan",
                {"suite_01.rs": include_outer, "outer.rs": "", "lonely.rs": ""},
                MANIFEST,
                {},
                ["demo/tests/lonely.rs"],
            ),
            (
                "an include that leaves the tests directory resolves from the includer",
                {
                    "suite_01.rs": include_outer,
                    "outer.rs": '#[path = "../shared/fixture.rs"]\nmod f;\n',
                },
                MANIFEST,
                {"shared/fixture.rs": ""},
                [],
            ),
            (
                "a crate with automatic tests is not checked",
                {"lonely.rs": ""},
                '[package]\nname = "demo"\n',
                {},
                [],
            ),
        ]
        for name, files, manifest, extra, expected in cases:
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                crate = crate_with(Path(tmp), files, manifest)
                for relative, text in extra.items():
                    (crate / relative).parent.mkdir(parents=True, exist_ok=True)
                    (crate / relative).write_text(text, encoding="utf-8")
                self.assertEqual(check.orphans_of(crate), expected, name)

    def test_the_repository_has_no_orphans(self) -> None:
        crates = sorted(check.ROOT.glob("crates/*/Cargo.toml"))
        self.assertEqual([o for m in crates for o in check.orphans_of(m.parent)], [])


if __name__ == "__main__":
    unittest.main()
