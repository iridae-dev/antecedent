"""Source-declared groups feed both work planning and the frozen family."""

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
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import measurement_family as family
from measurement_runner import (
    load_groups,
    source_assay_problem,
    source_publication_problem,
)
from measurement_source_groups import source_groups
from collect_coverage_records import active_measurements, source_assays
from earning_plan import assay_selectors, plan


GATE = """
reserved_group_indices = [2]
[[group]]
label = "retained: old"
package = "measurement-example"
target = "retained"
tests = ["old"]
ignored = false
grid = false
"""
CARGO = """
[package]
name = "measurement-example"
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
#[doc = "antecedent-measurement-group 3 grid whole"]
#[cfg(feature = "test-feature")]
#[test]
#[ignore = "measurement only"]
fn exact_assay() {}
"""
ASSAY = '#[doc = "antecedent-measurement-assay capability:fixture.unit first_interval cov.fixture.first"]'


class CalibrationSourceGroups(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.write(family.GATE_PATH, GATE)
        self.write(family.ACCEPTANCE_PATH, "")
        self.write("crates/measurement-example/Cargo.toml", CARGO)
        self.source = "crates/measurement-example/tests/calibration.rs"

    def write(self, relative, data):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data, encoding="utf-8")

    def test_plan_and_manifest_agree_without_cargo(self):
        self.write(self.source, DECLARATION)
        old, group = load_groups(self.root)
        self.assertEqual((old.index, old.label), (1, "retained: old"))
        self.assertEqual((group.index, group.label), (3, "coverage_owner: exact_assay"))
        self.assertEqual(
            group.build_target, ("measurement-example", "test", "coverage_owner")
        )
        self.assertEqual(group.tests, ("exact_assay",))
        self.assertEqual(group.features, ("target-feature", "test-feature"))
        self.assertTrue(group.ignored and group.whole and group.grid)

        audit = {"reviewed": True}
        with (
            patch.object(family, "validate_label_audit"),
            patch.object(family, "allocation_digest", return_value="0" * 64),
        ):
            manifest = family.build_manifest(self.root, audit)
            config = family.validate_manifest(manifest, audit, self.root)
            self.assertEqual(config["family_groups"], 3)
            self.assertEqual(
                manifest["groups"][1],
                {"index": 2, "label": "reserved slot 2", "grid": False},
            )
            self.write(
                self.source, DECLARATION.replace("test-feature", "target-feature")
            )
            with self.assertRaisesRegex(ValueError, "complete frozen source roster"):
                family.validate_manifest(manifest, audit, self.root)

    def test_migrating_an_existing_group_preserves_permanent_slots(self):
        self.write(self.source, DECLARATION)
        old, appended = load_groups(self.root)
        self.write(family.GATE_PATH, "reserved_group_indices = [2]\ngroup = []\n")
        cargo = CARGO + '\n[[test]]\nname = "retained"\n'
        self.write("crates/measurement-example/Cargo.toml", cargo)
        self.write(
            "crates/measurement-example/tests/retained.rs",
            '#[doc = "antecedent-measurement-group 1 once"]\n#[test]\nfn old() {}\n',
        )
        migrated, still_appended = load_groups(self.root)
        self.assertEqual(migrated.index, old.index)
        self.assertEqual(migrated.label, old.label)
        self.assertEqual(migrated.build_target, old.build_target)
        self.assertEqual(migrated.tests, old.tests)
        self.assertEqual(migrated.features, old.features)
        self.assertEqual(migrated.ignored, old.ignored)
        self.assertEqual(migrated.grid, old.grid)
        self.assertEqual(migrated.whole, old.whole)
        self.assertEqual(still_appended, appended)

    def test_markers_in_comments_and_strings_do_not_register_tests(self):
        self.write(
            self.source,
            "/*\n"
            + DECLARATION
            + '\n*/\nconst TEXT: &str = r#"\n'
            + DECLARATION
            + '\n"#;',
        )
        self.assertEqual(source_groups(self.root), {})

    def test_case_tables_supply_both_the_exact_test_and_its_assays(self):
        from measurement_groups import calibration_test

        self.write(
            self.source,
            """
macro_rules! coverage_tests {
    ($(
        $(#[$attr:meta])*
        $name:ident: $family:literal, $body:expr;
    )+) => {$(
        $(#[$attr])*
        #[test]
        #[ignore = "measurement"]
        fn $name() { $body; }
    )+};
}
coverage_tests! {
    """
            + ASSAY
            + """
    #[doc = "antecedent-measurement-group 3 grid"]
    exact_assay: 0x12, { let _ = "extra_test: 0, ();"; };
    other_assay: 0x13, ();
}
""",
        )
        group = load_groups(self.root)[-1]
        self.assertEqual(group.tests, ("exact_assay",))
        self.assertEqual(
            group.assays,
            (("capability:fixture.unit", "first_interval", "cov.fixture.first"),),
        )
        with patch("test_evidence.ROOT", self.root):
            exact = calibration_test(f"{self.source}::exact_assay", self.root)
            self.assertEqual(
                exact.selector, ("measurement-example", "coverage_owner", "exact_assay")
            )
            self.assertTrue(exact.ignored)
            self.assertIsNone(calibration_test(f"{self.source}::extra_test", self.root))

    def test_inner_cargo_features_apply_only_at_file_scope(self):
        self.write(
            self.source,
            """#![cfg(all(feature = "target-feature", feature = "test-feature",))]
mod unrelated {
    #![cfg(unix)]
}
"""
            + DECLARATION.replace('#[cfg(feature = "test-feature")]\n', ""),
        )
        self.assertEqual(
            load_groups(self.root)[-1].features, ("target-feature", "test-feature")
        )

    def test_first_assay_is_runnable_before_any_record_and_checks_the_runtime_receipt(
        self,
    ):
        self.write(self.source, ASSAY + DECLARATION)
        group = load_groups(self.root)[-1]
        self.assertEqual(
            group.assays,
            (("capability:fixture.unit", "first_interval", "cov.fixture.first"),),
        )
        self.assertEqual(group.source, self.source)
        selectors = assay_selectors(self.root, [])
        unit = {
            "kind": "capability",
            "id": "fixture.unit",
            "claim": {},
            "publishes_product": True,
            "state": {"verification": "current", "measurement_evidence": "owed"},
        }
        (work,) = plan({"units": [unit]}, {}, selectors)["work"]
        self.assertEqual(
            (
                work["unit"],
                work["record"],
                work["product"],
                work["state"],
                work["status"],
            ),
            (
                "capability:fixture.unit",
                "cov.fixture.first",
                "first_interval",
                "owed",
                "runnable",
            ),
        )
        self.assertEqual(work["selector"]["libtest"], "exact_assay")
        sibling = {
            **unit,
            "id": "fixture.sibling",
            "performance_assays": {"cov.fixture.first": "owed"},
        }
        sibling_work = plan({"units": [unit, sibling]}, {}, selectors)["work"][1]
        self.assertEqual(sibling_work["status"], "missing_definition")
        payload = {
            "id": work["record"],
            "test": f"{self.source}::exact_assay",
            "functional": work["product"],
            "result_unit": ["capability", "fixture.unit"],
            "grid_point": 1,
            "replicates": 12,
            "bound_replicates": 12,
        }

        def receipt(record):
            return f"test exact_assay ... measurement-record {json.dumps(record)}\n"

        self.assertIsNone(source_assay_problem(group, receipt(payload), 1))
        self.assertIsNone(source_assay_problem(group, receipt(payload), None))
        self.assertIsNone(
            source_assay_problem(group, receipt({**payload, "grid_point": 0}), 0)
        )
        self.assertIsNotNone(source_assay_problem(group, receipt(payload), 0))
        self.assertIsNotNone(
            source_assay_problem(group, receipt({**payload, "grid_point": 0}), None)
        )
        for field, value in (
            ("result_unit", ["capability", "fixture.some_other_unit"]),
            ("functional", "some_other_product"),
            ("grid_point", 0),
            ("bound_replicates", 11),
            ("test", self.source + "::different"),
        ):
            with self.subTest(field=field):
                self.assertIsNotNone(
                    source_assay_problem(group, receipt({**payload, field: value}), 1)
                )
        self.assertIsNotNone(source_assay_problem(group, receipt(payload) * 2, 1))
        self.assertIsNotNone(source_assay_problem(group, "", 1))
        with self.assertRaisesRegex(ValueError, "unknown publishing units"):
            plan({"units": []}, {}, selectors)

    def test_exact_scoring_trace_requires_both_the_return_and_the_tally(self):
        self.write(self.source, ASSAY + DECLARATION)
        group = load_groups(self.root)[-1]
        trace = self.root / "returns.tsv"
        event = "test\texact_assay\tcapability\tfixture.unit"
        owner = "record-owner\ttest\texact_assay\tcov.fixture.first\tcapability\tfixture.unit"
        output = 'measurement-record {"id":"cov.fixture.first"}\n'
        trace.write_text(f"unit-return\t{event}\n{owner}\n")
        self.assertIsNone(
            source_publication_problem(
                group, trace, Path("/nix/store/example/bin/test"), output
            )
        )
        trace.write_text(f"unit-return\t{event}\n")
        self.assertIn(
            "scored tally",
            source_publication_problem(group, trace, Path("test"), output),
        )
        trace.write_text(
            f"{owner}\nunit-return\t{event.replace('fixture.unit', 'fixture.sibling')}\n"
        )
        self.assertIn(
            "did not return",
            source_publication_problem(group, trace, Path("test"), output),
        )

    def test_migrated_test_schedules_only_its_declared_assays(self):
        self.write(self.source, ASSAY + DECLARATION)
        test = f"{self.source}::exact_assay"
        retained = {
            "test": test,
            "id": "cov.fixture.first",
            "functional": "first_interval",
        }
        superseded = {"test": test, "id": "cov.fixture.old"}
        unrelated = {"test": f"{self.source}::unrelated", "id": "cov.fixture.unrelated"}
        definitions = source_assays(self.root)
        self.assertEqual(
            active_measurements([retained, superseded, unrelated], definitions),
            [retained, unrelated],
        )
        self.assertEqual(
            set(assay_selectors(self.root, [retained, superseded])), {retained["id"]}
        )

    def test_audit_requires_exact_returned_owner_for_each_scored_tally(self):
        from measurement_case_audit import audited_scores

        self.write(self.source, ASSAY + DECLARATION)
        group = load_groups(self.root)[-1]
        trace = self.root / "returns.tsv"
        trace.write_text(
            "unit-return\ttest\texact_assay\tcapability\tfixture.unit\n"
            "record-owner\ttest\texact_assay\tcov.first\tcapability\tfixture.unit\n",
        )
        payload = {
            "id": "cov.first",
            "test": f"{self.source}::exact_assay",
            "functional": "first_interval",
            "result_unit": ["capability", "fixture.unit"],
            "smoke": True,
            "grid_point": 1,
            "bound_replicates": 1,
            "replicates": 1,
        }

        def scored(row):
            output = (
                f"measurement-record {json.dumps(row)}\ntest result: ok. 1 passed;\n"
            )
            return audited_scores(group, output, trace, Path("test"), 1)["rows"][0][
                "exact"
            ]

        self.assertTrue(scored(payload))
        self.assertFalse(scored({**payload, "id": "cov.sibling"}))
        self.assertFalse(scored({**payload, "smoke": False}))
        with self.assertRaisesRegex(ValueError, "did not pass exactly once"):
            audited_scores(group, "test result: ok. 0 passed;", trace, Path("test"), 1)

    def test_invalid_or_overlapping_declarations_refuse(self):
        cases = [
            (DECLARATION.replace("3 grid", "2 grid"), "append contiguously"),
            (DECLARATION.replace("3 grid", "4 grid"), "append contiguously"),
            (
                DECLARATION + DECLARATION.replace("exact_assay", "another"),
                "repeated.*slot 3",
            ),
            (DECLARATION.replace("grid whole", "unknown"), "invalid.*declaration"),
            (DECLARATION.replace("#[test]", ""), "top-level"),
            ("mod nested {\n" + DECLARATION + "}", "top-level"),
            (
                DECLARATION.replace('feature = "test-feature"', "unix"),
                "unsupported cfg",
            ),
            (ASSAY + ASSAY + DECLARATION, "repeated measurement assay"),
            (
                ASSAY.replace("capability:", "invented:") + DECLARATION,
                "typed measurement assay",
            ),
        ]
        for text, expected in cases:
            with (
                self.subTest(expected=expected),
                self.assertRaisesRegex(ValueError, expected),
            ):
                self.write(self.source, text)
                load_groups(self.root)
        self.write(self.source, DECLARATION)
        self.write(
            family.GATE_PATH,
            GATE.replace('target = "retained"', 'target = "coverage_owner"')
            .replace('tests = ["old"]\n', "")
            .replace("ignored = false", "ignored = true"),
        )
        with self.assertRaisesRegex(ValueError, "overlaps an existing group"):
            load_groups(self.root)

    def test_a_macro_that_expands_to_an_ordinary_function_is_not_a_test(self):
        self.write(
            self.source,
            """
macro_rules! effect_gate {
    ($name:ident) => { fn $name() {} };
}
#[doc = "antecedent-measurement-group 3 grid"]
effect_gate!(ordinary_function, 1);
""",
        )
        with self.assertRaisesRegex(ValueError, "expands to #\\[test\\]"):
            load_groups(self.root)

    def test_an_unrelated_test_attribute_does_not_make_an_ordinary_function_a_test(
        self,
    ):
        self.write(
            self.source,
            """
macro_rules! effect_gate {
    ($name:ident, $rest:expr) => { fn $name() {} };
    (decoy) => { #[test] fn helper() {} };
}
#[doc = "antecedent-measurement-group 3 grid"]
effect_gate!(ordinary_function, 1);
""",
        )
        with self.assertRaisesRegex(ValueError, "expands to #\\[test\\]"):
            load_groups(self.root)

    def test_a_name_arrow_macro_that_expands_to_an_ordinary_function_is_not_a_test(
        self,
    ):
        self.write(
            self.source,
            """
macro_rules! dag_coverage {
    ($($name:ident => $body:expr;)*) => {$( fn $name() { $body; } )*};
    (decoy) => { #[test] fn helper() {} };
}
dag_coverage! {
    #[doc = "antecedent-measurement-group 3 grid"]
    ordinary_function => (1);
}
""",
        )
        with self.assertRaisesRegex(ValueError, "expands to #\\[test\\]"):
            load_groups(self.root)

    def test_the_invoked_arm_supplies_the_test_and_its_ignored_status(self):
        self.write(
            self.source,
            """
macro_rules! effect_gate {
    ($name:ident, $rest:expr) => { fn $name() {} };
    ($name:ident, $rest:expr, $more:expr) => {
        #[test]
        fn $name() {}
    };
}
#[doc = "antecedent-measurement-group 3 grid"]
effect_gate!(ordinary_function, 1);
""",
        )
        with self.assertRaisesRegex(ValueError, "expands to #\\[test\\]"):
            load_groups(self.root)
        self.write(
            self.source,
            """
macro_rules! effect_gate {
    ($name:ident, $rest:expr) => { fn $name() {} };
    ($name:ident, $rest:expr, $more:expr) => {
        #[test]
        fn $name() {}
    };
}
#[doc = "antecedent-measurement-group 4 grid"]
effect_gate!(active_test, 1, 2);
""",
        )
        groups = source_groups(self.root)
        self.assertEqual(groups[4]["tests"], ["active_test"])
        self.assertFalse(groups[4]["ignored"])

    def test_an_unparsed_earlier_arm_is_not_scheduled(self):
        self.write(
            self.source,
            """
macro_rules! effect_gate {
    ($name:ident, 0) => { fn $name() {} };
    ($name:ident, $rest:expr) => {
        #[test]
        #[ignore = "measurement"]
        fn $name() {}
    };
}
#[doc = "antecedent-measurement-group 3 grid"]
effect_gate!(ordinary_function, 0);
""",
        )
        with self.assertRaisesRegex(ValueError, "expands to #\\[test\\]"):
            load_groups(self.root)

    def test_an_arrow_test_without_ignore_stays_active(self):
        self.write(
            self.source,
            """
macro_rules! dag_coverage {
    ($($(#[$attr:meta])* $name:ident => $body:expr;)*) => {$(
        $(#[$attr])*
        #[test]
        fn $name() { let _ = $body; }
    )*};
    (decoy) => { #[ignore] #[test] fn helper() {} };
}
dag_coverage! {
    #[doc = "antecedent-measurement-group 5 grid"]
    active_test => (1);
}
""",
        )
        groups = source_groups(self.root)
        self.assertEqual(groups[5]["tests"], ["active_test"])
        self.assertFalse(groups[5]["ignored"])

    def test_a_macro_whose_arm_declares_the_test_is_a_test(self):
        self.write(
            self.source,
            """
macro_rules! effect_gate {
    ($name:ident, $rest:expr) => {
        #[test]
        #[ignore = "measurement"]
        fn $name() {}
    };
}
#[doc = "antecedent-measurement-group 3 grid"]
effect_gate!(real_test, 1);
""",
        )
        self.assertEqual(load_groups(self.root)[1].tests, ("real_test",))

    def test_immutable_source_is_read_independently_of_checkout(self):
        self.write(self.source, DECLARATION)

        def git(*args):
            return subprocess.check_output(
                ["git", *args], cwd=self.root, text=True
            ).strip()

        git("init", "--quiet")
        git("add", ".")
        git(
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "fixture",
        )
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
