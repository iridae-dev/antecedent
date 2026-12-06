"""Tests of the verification-test derivation (scripts/verification_tests.py)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import verification_tests as vt  # noqa: E402

SOURCE = '''
/// Helper that declares the unit.
fn declare() {
    antecedent::evidence_unit!("capability", "some.unit");
}

fn reads() -> &'static str {
    include_str!("../../../assurance/verification/conformance/estimate/x/expected.json")
}

/// The route recovers the planted effect.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "a [bracketed] reason"
)]
fn through_a_helper() {
    declare();
    let _ = reads();
}

#[test]
fn on_large_stack() {
    run(declare);
}

#[test]
#[ignore = "measurement"]
fn measurement_declares() {
    declare();
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn coverage_assay_declares() {
    declare();
}

#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn measurement_run_declares() {
    declare();
}

#[test]
#[ignore = "verification assertion"]
fn ignored_verification_declares() {
    declare();
}

#[test]
fn declares_nothing() {
    // evidence_unit!("capability", "in.a.comment")
    let _ = "evidence_unit!";
}
'''


class DerivationTest(unittest.TestCase):
    def test_declaring_tests_their_statement_and_fixtures_come_from_the_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests = root / "crates/p/tests"
            tests.mkdir(parents=True)
            (tests / "t.rs").write_text(SOURCE, encoding="utf-8")
            fixture = root / "assurance/verification/conformance/estimate/x"
            fixture.mkdir(parents=True)
            (fixture / "expected.json").write_text("{}", encoding="utf-8")
            vt.crate_functions.cache_clear()
            found = vt.declared_tests(root)
            vt.crate_functions.cache_clear()
        self.assertEqual(
            sorted(name for _, name in found),
            ["ignored_verification_declares", "on_large_stack", "through_a_helper"],
        )
        row = found[("crates/p/tests/t.rs", "through_a_helper")]
        self.assertEqual(row["why"], "The route recovers the planted effect.")
        self.assertEqual(row["fixtures"], ["assurance/verification/conformance/estimate/x"])

    def test_engineering_files_and_binaries_hold_no_verification_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests = root / "crates/p/tests"
            tests.mkdir(parents=True)
            (tests / "suite_engineering_01.rs").write_text(
                '#[path = "folded.rs"]\nmod folded;\n', encoding="utf-8")
            vt._engineering_suite_files.cache_clear()
            try:
                self.assertEqual(vt.lane_bases("crates/p/tests/t_engineering.rs", root), frozenset())
                self.assertEqual(vt.lane_bases("crates/p/tests/t_engineering/m.rs", root), frozenset())
                self.assertEqual(vt.lane_bases("crates/p/tests/folded.rs", root), frozenset())
                self.assertEqual(vt.lane_bases("crates/p/src/a.rs", root), frozenset({"declares"}))
                self.assertEqual(vt.lane_bases("crates/p/tests/t.rs", root),
                                 frozenset({"declares", "returns"}))
            finally:
                vt._engineering_suite_files.cache_clear()

    def test_an_engineering_test_that_declares_is_not_derived(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests = root / "crates/p/tests"
            tests.mkdir(parents=True)
            (tests / "t_engineering.rs").write_text(SOURCE, encoding="utf-8")
            (tests / "t.rs").write_text(SOURCE, encoding="utf-8")
            vt.crate_functions.cache_clear()
            vt._engineering_suite_files.cache_clear()
            try:
                rows, _ = vt.derive(root)
            finally:
                vt.crate_functions.cache_clear()
                vt._engineering_suite_files.cache_clear()
        self.assertEqual({r["evidence_test"] for r in rows}, {"crates/p/tests/t.rs"})

    def test_a_registered_measurement_simulation_is_not_derived(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests = root / "crates/p/tests"
            tests.mkdir(parents=True)
            (tests / "t.rs").write_text(SOURCE, encoding="utf-8")
            (tests / "s.rs").write_text(SOURCE, encoding="utf-8")
            (root / "crates/p/Cargo.toml").write_text(
                '[package]\nname = "p"\nversion = "0.1.0"\n[[test]]\nname = "s"\n', encoding="utf-8")
            (root / "engineering").mkdir()
            (root / "engineering/test_registry.toml").write_text(
                '[[test]]\nid = "s"\ncrate = "p"\ncargo_target = "s"\n'
                'path = "crates/p/tests/s.rs"\n'
                'measurement_simulation_assertions = ["through_a_helper"]\n', encoding="utf-8")
            vt.crate_functions.cache_clear()
            vt._engineering_suite_files.cache_clear()
            try:
                rows, _ = vt.derive(root)
            finally:
                vt.crate_functions.cache_clear()
                vt._engineering_suite_files.cache_clear()
        derived = {(r["evidence_test"], r["evidence_assertion"]) for r in rows}
        self.assertIn(("crates/p/tests/t.rs", "through_a_helper"), derived)
        self.assertNotIn(("crates/p/tests/s.rs", "through_a_helper"), derived)

    def test_the_returns_basis_reads_the_trace_receipts_without_a_record(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "assurance").mkdir()
            unit = "capability\tsome.unit"
            receipts = {
                "t": {"status": "ok", "tests": {
                    "returns_alone": {"executed": [unit], "returned": [unit]},
                    "runs_only": {"executed": [unit]},
                }},
                "t_engineering": {"status": "ok", "tests": {
                    "returns_alone": {"executed": [unit], "returned": [unit]},
                }},
                "failed": {"status": "failed", "tests": {
                    "returns_alone": {"executed": [unit], "returned": [unit]},
                }},
            }
            (root / vt.LINKS).write_text(json.dumps({"passes": {}, "receipts": receipts}), encoding="utf-8")
            self.assertEqual(vt.returning_selectors(root),
                             ["antecedent::t::returns_alone", "antecedent::t_engineering::returns_alone"])
            tests = root / "crates/antecedent/tests"
            tests.mkdir(parents=True)
            (tests / "t.rs").write_text("#[test]\nfn returns_alone() {}\n", encoding="utf-8")
            vt.crate_functions.cache_clear()
            vt._engineering_suite_files.cache_clear()
            try:
                rows, unresolved = vt.derive(root)
            finally:
                vt.crate_functions.cache_clear()
                vt._engineering_suite_files.cache_clear()
        self.assertEqual(unresolved, [])
        self.assertEqual([(r["evidence_assertion"], r["basis"]) for r in rows], [("returns_alone", ["returns"])])

    def test_bare_legacy_selector_uses_the_cargo_target_for_duplicate_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests = root / "crates/p/tests"
            tests.mkdir(parents=True)
            (tests.parent / "Cargo.toml").write_text(
                '[package]\nname = "p"\nversion = "0.1.0"\n', encoding="utf-8"
            )
            for target in ("alpha", "beta"):
                (tests / f"{target}.rs").write_text(
                    "mod inline { #[test] fn reported_value() {} }\n", encoding="utf-8"
                )
            alpha = vt.resolve_selector(root, "p::alpha::reported_value")
            beta = vt.resolve_selector(root, "p::beta::inline::reported_value")

        self.assertIsNotNone(alpha)
        self.assertIsNotNone(beta)
        self.assertEqual(alpha[0][alpha[1]].path, "crates/p/tests/alpha.rs")
        self.assertEqual(beta[0][beta[1]].path, "crates/p/tests/beta.rs")

    def test_the_generated_file_is_current(self):
        rows, unresolved = vt.derive(vt.ROOT)
        self.assertEqual(unresolved, [])
        self.assertEqual((vt.ROOT / vt.OUT).read_text(encoding="utf-8"), vt.render(rows))


if __name__ == "__main__":
    unittest.main()
