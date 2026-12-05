"""No-build earning plans retain distinct Rust product obligations."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from measurement_groups import CalibrationTest, _macro_test
from measurement_runner import GroupSpec
from earning_plan import assay_selectors, plan, science_selectors
from test_evidence import rust_test_declaration_problems, rust_test_features


class EarningPlanTests(unittest.TestCase):
    def test_explicit_verification_assertion_can_be_ignored_by_ordinary_tests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "tests" / "example.rs"
            source.parent.mkdir()
            source.write_text('#[test]\n#[ignore = "science"]\nfn exact() { assert!(true); }\n', encoding="utf-8")
            row = {"evidence_test": "tests/example.rs", "evidence_assertion": "exact"}
            info = {"crate": "antecedent", "target": ["--test", "example"], "libtest": "exact"}
            manifest = root / "crates" / "antecedent" / "Cargo.toml"
            manifest.parent.mkdir(parents=True)
            manifest.write_text('''[package.metadata.verification-test-features]
example = ["internal"]

[features]
development = []
evidence-trace = []
internal = []
''', encoding="utf-8")
            with patch("earning_plan.all_verification_rows", return_value=[row]), \
                 patch("earning_plan.locate", return_value={"selector": "example::example::exact"}), \
                 patch("earning_plan.rust_execution_info", return_value=info):
                selector = science_selectors(root)["example::example::exact"]
            self.assertTrue(selector["ignored"])
            self.assertEqual(selector["libtest"], "exact")
            self.assertEqual(selector["features"], ["development", "evidence-trace", "internal"])

    def test_recorded_assay_requires_the_same_features_and_ignore_mode(self):
        definition = CalibrationTest(("fixture", "trial", "exact"), ("experimental",), True)
        groups = [
            GroupSpec(1, "no-feature", "fixture", "trial", (), ("exact",), True, True),
            GroupSpec(2, "not-ignored", "fixture", "trial", ("experimental",), ("exact",), False, True),
            GroupSpec(3, "exact", "fixture", "trial", ("experimental",), ("exact",), True, True),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "crates" / "fixture" / "Cargo.toml"
            manifest.parent.mkdir(parents=True)
            manifest.write_text(
                '[package.metadata.verification-test-features]\ntrial = ["trace"]\n'
                '[features]\nexperimental = []\ntrace = []\n',
                encoding="utf-8",
            )
            with patch("earning_plan.calibration_test", return_value=definition), patch(
                "earning_plan.load_groups", return_value=groups,
            ):
                selected = assay_selectors(root, [{"id": "cov.exact", "test": "source.rs::exact"}])
        self.assertEqual(selected["cov.exact"]["group"], "exact")
        self.assertEqual(selected["cov.exact"]["features"], ["experimental", "trace"])
        self.assertTrue(selected["cov.exact"]["ignored"])

    def test_inner_file_features_are_required_without_inheriting_nested_attributes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trial.rs"
            path.write_text('''//! The inner doc comment is allowed before a feature gate.
#![cfg(all(feature = "one", feature = "two",))]
mod unrelated {
    #![cfg(unix)]
}
#[test]
fn exact() {}
''', encoding="utf-8")
            self.assertEqual(rust_test_declaration_problems(path, "exact", features=True), [])
            self.assertEqual(rust_test_features(path, "exact"), ["one", "two"])
            self.assertTrue(rust_test_declaration_problems(path, "exact"))

    def test_macro_assays_require_a_unique_unconditional_top_level_test_template(self):
        template = """
macro_rules! wrapper {
    ($name:ident, $arg:expr) => { generate!($name, $arg); };
}
macro_rules! generate {
    ($name:ident, $arg:expr) => {
        #[test]
        #[ignore = "measurement"]
        fn $name() { assert!($arg); }
    };
}
"""
        examples = [
            (template + "wrapper!(exact, true);", True),
            (template + 'const IGNORE: &str = "wrapper!(exact, true);";', None),
            (template + "mod nested { wrapper!(exact, true); }", None),
            (template + "#[cfg(unix)]\nwrapper!(exact, true);", None),
            (template + "wrapper!(exact, true);\nwrapper!(exact, true);", None),
            (template.replace("#[test]", "") + "wrapper!(exact, true);", None),
        ]
        with tempfile.TemporaryDirectory() as directory:
            for index, (source, expected) in enumerate(examples):
                with self.subTest(index=index):
                    path = Path(directory) / f"trial{index}.rs"
                    path.write_text(source, encoding="utf-8")
                    self.assertIs(_macro_test(path, "exact"), expected)

    def test_exact_work_is_grouped_without_borrowing_a_sibling_assay(self):
        unit = {
            "kind": "capability",
            "id": "example",
            "claim": "typed-example",
            "publishes_product": True,
            "state": {"verification": "owed", "measurement_evidence": "flagged"},
            "verification_owed": ["assertion"],
            "performance_products": {
                "decision": {"state": "flagged", "assays": ["regret"]},
                "interval": {"state": "owed", "assays": ["coverage"]},
                "point": {"state": "owed", "assays": []},
            },
            "performance_assays": {"regret": "flagged", "coverage": "owed"},
        }
        exact = {"package": "antecedent", "target_args": ["--lib"],
                 "libtest": "test::name", "features": ["development"]}
        document = plan({"units": [unit]}, {"assertion": exact}, {"regret": exact})
        states = {row["product"]: row["status"] for row in document["work"]}
        self.assertEqual(states, {None: "runnable", "decision": "runnable",
                                  "interval": "missing_definition", "point": "missing_definition"})
        self.assertEqual([row["lane"] for row in document["builds"]], ["measurement", "verification"])
        self.assertEqual(document["builds"][0]["libtests"], ["test::name"])

    def test_current_unit_and_diagnostic_refusal_owe_no_runs(self):
        unit = {
            "kind": "capability", "id": "example", "claim": "typed-example",
            "publishes_product": True, "verification_owed": [],
            "state": {"verification": "current", "measurement_evidence": "current"},
        }
        self.assertEqual(plan({"units": [unit, {**unit, "claim": None}]}, {}, {}),
                         {"work": [], "builds": []})

    def test_historical_selectors_are_recovery_candidates_and_do_not_schedule_earning(self):
        unit = {
            "kind": "matrix",
            "id": "example",
            "claim": "typed-example",
            "publishes_product": True,
            "verification_owed": [],
            "state": {"verification": "current", "measurement_evidence": "flagged"},
            "measurement": [0, 1],
        }
        known = {"package": "antecedent", "target_args": ["--test", "legacy"],
                 "libtest": "score_example", "features": []}
        document = plan({"units": [unit], "records": ["cov.known", "cov.unknown"]},
                        {}, {"cov.known": known})
        self.assertEqual(document["builds"], [])
        row, = document["work"]
        self.assertEqual(row["status"], "missing_definition")
        self.assertEqual(row["reason"], "historical_assays_lack_eligible_return")
        self.assertEqual(row["historical_assays"], [
            {"record": "cov.known", "selector": known},
            {"record": "cov.unknown", "selector": None},
        ])

    def test_an_assay_declared_for_another_unit_is_not_a_historical_return(self):
        transport = {
            "kind": "capability",
            "id": "transport.typed_mechanism_transport",
            "claim": "typed-example",
            "publishes_product": True,
            "verification_owed": [],
            "state": {"verification": "flagged", "measurement_evidence": "owed"},
            "measurement": [0],
        }
        interval = {
            "kind": "capability",
            "id": "structural.typed_transport_interval",
            "claim": "typed-interval",
            "publishes_product": True,
            "verification_owed": [],
            "state": {"verification": "owed", "measurement_evidence": "owed"},
            "performance_assays": {"cov.typed": "owed"},
            "performance_products": {
                "mean_contrast_do_x_0_5": {"state": "owed", "assays": ["cov.typed"]},
            },
        }
        sibling = {
            "package": "antecedent", "target_args": ["--test", "typed"],
            "libtest": "typed_transported_poisson_mechanism_first_order_interval",
            "features": [],
            "declared_unit": "capability:structural.typed_transport_interval",
            "declared_product": "mean_contrast_do_x_0_5",
        }
        document = plan(
            {"units": [transport, interval], "records": ["cov.typed"]},
            {},
            {"cov.typed": sibling},
        )
        by_unit = {row["unit"]: row for row in document["work"] if row["lane"] == "measurement"}
        self.assertEqual(by_unit["capability:transport.typed_mechanism_transport"]["reason"],
                         "missing_product_declaration")
        self.assertNotIn("historical_assays", by_unit["capability:transport.typed_mechanism_transport"])
        owned = by_unit["capability:structural.typed_transport_interval"]
        self.assertEqual(owned["status"], "runnable")
        self.assertEqual(owned["product"], "mean_contrast_do_x_0_5")

    def test_a_unit_that_publishes_no_product_is_not_a_missing_product(self):
        owed = {
            "kind": "capability",
            "id": "example.point",
            "claim": "typed",
            "publishes_product": True,
            "verification_owed": ["assertion"],
            "state": {"verification": "owed", "measurement_evidence": "owed"},
        }
        missing = plan({"units": [owed]}, {}, {})
        self.assertEqual(
            [row["reason"] for row in missing["work"] if row["lane"] == "measurement"],
            ["missing_product_declaration"],
        )
        # Every traced return of this unit carried no scorable product: the index says so.
        declared = {**owed, "id": "example.unmeasured", "publishes_product": False}
        closed = plan({"units": [declared]}, {}, {})
        self.assertEqual([row["lane"] for row in closed["work"]], ["verification"])

    def test_an_assay_on_a_unit_that_publishes_no_product_stays_runnable(self):
        unit = {
            "kind": "capability",
            "id": "design_based.mixed_source_identification",
            "claim": "typed",
            "publishes_product": False,
            "verification_owed": [],
            "state": {"verification": "current", "measurement_evidence": "not_applicable"},
            "performance_assays": {"cov.mixed": "owed"},
            "performance_products": {
                "identify.mixed_source_proof_search.point": {"state": "owed", "assays": ["cov.mixed"]},
            },
        }
        assay = {
            "package": "antecedent", "target_args": ["--test", "counterfactual_capability_measurement"],
            "libtest": "proved_formula_matches_the_enumerated_chain", "features": [],
            "declared_unit": "capability:design_based.mixed_source_identification",
            "declared_product": "identify.mixed_source_proof_search.point",
        }
        document = plan({"units": [unit]}, {}, {"cov.mixed": assay})
        row, = [item for item in document["work"] if item["lane"] == "measurement"]
        self.assertEqual(row["status"], "runnable")
        self.assertEqual(row["product"], "identify.mixed_source_proof_search.point")


class PublisherInventoryTests(unittest.TestCase):
    def test_a_capability_assay_outside_the_publisher_inventory_is_listed(self):
        from earning_plan import unpublished_assay_units

        assays = {
            "cov.a": {"declared_unit": "capability:published"},
            "cov.b": {"declared_unit": "capability:absent"},
            "cov.c": {"declared_unit": "matrix:AverageEffect/Dag/explicit/Frequentist/none"},
            "cov.d": {},
        }
        self.assertEqual(unpublished_assay_units(assays, {"published"}),
                         {"capability:absent": ["cov.b"]})


    def test_an_unpublished_assay_unit_fails_the_definitions_check(self):
        import contextlib
        import io

        from earning_plan import check_definitions

        clean = {"work": [], "builds": [], "unpublished_assay_units": {}}
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(check_definitions(clean), 0)
            flagged = {**clean, "unpublished_assay_units": {"capability:absent": ["cov.b"]}}
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(check_definitions(flagged), 1)
        self.assertIn("capability:absent: absent from the compiler's publisher inventory", out.getvalue())


if __name__ == "__main__":
    unittest.main()
