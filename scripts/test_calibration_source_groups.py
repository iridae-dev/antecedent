"""Source-declared groups feed both work planning and the frozen family."""

from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import calibration_family as family
from calibration_runner import load_groups
from calibration_source_groups import source_groups


GATE = """
reserved_group_indices = [2]
[[group]]
label = "retained: old"
package = "calibration-example"
target = "retained"
tests = ["old"]
ignored = false
grid = false
"""
CARGO = """
[package]
name = "calibration-example"
autotests = false
[features]
target-feature = []
test-feature = []
[[test]]
name = "coverage_owner"
path = "tests/calibration.rs"
required-features = ["target-feature"]
"""
DECLARATION = """
#[doc = "antecedent-calibration-group 3 grid whole"]
#[cfg(feature = "test-feature")]
#[test]
#[ignore = "measurement only"]
fn exact_assay() {}
"""


class CalibrationSourceGroups(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.write(family.GATE_PATH, GATE)
        self.write(family.ACCEPTANCE_PATH, "")
        self.write("crates/calibration-example/Cargo.toml", CARGO)
        self.source = "crates/calibration-example/tests/calibration.rs"

    def write(self, relative, data):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data, encoding="utf-8")

    def test_plan_and_manifest_agree_without_cargo(self):
        self.write(self.source, DECLARATION)
        old, group = load_groups(self.root)
        self.assertEqual((old.index, old.label), (1, "retained: old"))
        self.assertEqual((group.index, group.label), (3, "coverage_owner: exact_assay"))
        self.assertEqual(group.build_target, ("calibration-example", "test", "coverage_owner"))
        self.assertEqual(group.tests, ("exact_assay",))
        self.assertEqual(group.features, ("target-feature", "test-feature"))
        self.assertTrue(group.ignored and group.whole and group.grid)

        audit = {"reviewed": True}
        with (patch.object(family, "validate_label_audit"),
              patch.object(family, "allocation_digest", return_value="0" * 64)):
            manifest = family.build_manifest(self.root, audit)
            config = family.validate_manifest(manifest, audit, self.root)
            self.assertEqual(config["family_groups"], 3)
            self.assertEqual(manifest["groups"][1], {"index": 2, "label": "reserved slot 2", "grid": False})
            self.write(self.source, DECLARATION.replace('test-feature', 'target-feature'))
            with self.assertRaisesRegex(ValueError, "complete frozen source roster"):
                family.validate_manifest(manifest, audit, self.root)

    def test_markers_in_comments_and_strings_do_not_register_tests(self):
        self.write(self.source, '/*\n' + DECLARATION + '\n*/\nconst TEXT: &str = r#"\n'
                   + DECLARATION + '\n"#;')
        self.assertEqual(source_groups(self.root), {})

    def test_invalid_or_overlapping_declarations_refuse(self):
        cases = [
            (DECLARATION.replace("3 grid", "2 grid"), "append contiguously"),
            (DECLARATION.replace("3 grid", "4 grid"), "append contiguously"),
            (DECLARATION + DECLARATION.replace("exact_assay", "another"), "repeated.*slot 3"),
            (DECLARATION.replace("grid whole", "unknown"), "invalid.*declaration"),
            (DECLARATION.replace("#[test]", ""), "top-level"),
            ("mod nested {\n" + DECLARATION + "}", "top-level"),
            (DECLARATION.replace('feature = "test-feature"', "unix"), "unsupported cfg"),
        ]
        for text, expected in cases:
            with self.subTest(expected=expected), self.assertRaisesRegex(ValueError, expected):
                self.write(self.source, text)
                load_groups(self.root)
        self.write(self.source, DECLARATION)
        self.write(family.GATE_PATH, GATE.replace('target = "retained"', 'target = "coverage_owner"')
                   .replace('tests = ["old"]\n', "").replace("ignored = false", "ignored = true"))
        with self.assertRaisesRegex(ValueError, "overlaps an existing group"):
            load_groups(self.root)

    def test_immutable_source_is_read_independently_of_checkout(self):
        self.write(self.source, DECLARATION)

        def git(*args):
            return subprocess.check_output(["git", *args], cwd=self.root, text=True).strip()

        git("init", "--quiet")
        git("add", ".")
        git("-c", "user.name=test", "-c", "user.email=test@example.com",
            "-c", "commit.gpgsign=false", "commit", "-qm", "fixture")
        sha = git("rev-parse", "HEAD")
        self.write(self.source, DECLARATION.replace("exact_assay", "changed"))
        self.assertEqual(source_groups(self.root)[3]["tests"], ["changed"])
        self.assertEqual(source_groups(self.root, sha)[3]["tests"], ["exact_assay"])

    def test_refresh_cannot_rebind_published_source_slots(self):
        existing = {"index": 3, "label": "coverage_owner: exact_assay", "grid": True}
        old = {"source_groups_sha256": "frozen", "groups": [existing]}
        for replacement in (
            {**existing, "label": "coverage_owner: replacement"},
            {**existing, "grid": False},
        ):
            with self.assertRaisesRegex(ValueError, "cannot change owners or grid"):
                family._preserve_published_source_slots(old, {"groups": [replacement]})
        with self.assertRaisesRegex(ValueError, "cannot be removed"):
            family._preserve_published_source_slots(old, {"groups": []})
        retirement = {"index": 3, "label": "reserved slot 3", "grid": False}
        family._preserve_published_source_slots(old, {"groups": [retirement]})


if __name__ == "__main__":
    unittest.main()
