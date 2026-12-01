"""Historical method attribution is exact and remains narrower than publication."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import method_assertions as methods
import unit_index
from provenance_links import method_review_digest
from review_items import items_digest


class MethodAssertions(unittest.TestCase):
    def fixture(self, directory):
        root = Path(directory)
        source = "crates/antecedent-kernel/src/lib.rs"
        path = root / source
        path.parent.mkdir(parents=True)
        (path.parent.parent / "Cargo.toml").write_text(
            '[package]\nname="antecedent-kernel"\nversion="0.1.0"\n', encoding="utf-8"
        )
        path.write_text(
            "fn square(x: i32) -> i32 { x * x }\n"
            "#[cfg(test)] mod tests {\n"
            "#[test]\nfn squared_two() { assert_eq!(super::square(2), 4); }\n"
            "#[test]\nfn another_test() { assert_eq!(super::square(3), 9); }\n"
            "}\n", encoding="utf-8"
        )
        return root, source

    def test_review_owns_only_the_exact_bound_assertion(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(methods, "claim_rows", return_value=[]):
            root, source = self.fixture(directory)
            provenance = root / "assurance/verification/provenance/square.toml"
            provenance.parent.mkdir(parents=True)
            declaration = {"feature_id": "square"}
            parts = [
                'feature_id = "square"',
                "[method_review]",
                'status = "reviewed_with_limits"',
                'scope = "The square of a signed integer."',
                'historical_exposure = "Local review."',
                'redistribution = "Repository fixture."',
                'limitations = "One input only."',
                'assumptions = ["Exact integer arithmetic."]',
                'sources = ["Integer multiplication."]',
                'findings_resolved = ["The square of two equals four."]',
                f'record_sha256 = "{method_review_digest(declaration)}"',
            ]
            # Implementation and assertion may share a source in Rust. The review
            # schema binds distinct artifact paths, so use the real integration split.
            test_path = root / "crates/antecedent-kernel/tests/point.rs"
            test_path.parent.mkdir()
            test_path.write_text(
                "#[test] fn squared_two() { assert_eq!(2 * 2, 4); }\n"
                "#[test] fn another_test() { assert_eq!(3 * 3, 9); }\n", encoding="utf-8"
            )
            tested = test_path.relative_to(root).as_posix()
            for role, path, items in (
                ("implementation", source, ["fn square"]),
                ("assertion", tested, ["fn squared_two"]),
            ):
                part, problem = items_digest(root / path, items)
                self.assertIsNone(problem)
                parts.extend(("[[method_review.artifacts]]", f'role = "{role}"', f'path = "{path}"',
                              f"items = {json.dumps(items)}", f'sha256 = "{part}"'))
            provenance.write_text("\n".join(parts) + "\n", encoding="utf-8")
            selector = "antecedent-kernel::point::squared_two"
            by_name = {selector, "antecedent-kernel::lib::squared_two",
                       "antecedent-kernel::point::another_test"}
            with patch("test_evidence.ROOT", root):
                self.assertEqual(methods.by_selector(methods.owners(root, by_name)),
                                 {selector: ["square"]})
                # The same assertion and method labels cannot revive a stale review.
                provenance.write_text(provenance.read_text(encoding="utf-8").replace(
                    'feature_id = "square"', 'feature_id = "different_square"'), encoding="utf-8")
                self.assertEqual(methods.owners(root, by_name), {})

    def test_exact_inline_scope_does_not_take_credit_for_a_facade_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            root, source = self.fixture(directory)
            selector = "antecedent-kernel::lib::squared_two"
            row = {"id": "square", "registry": "assurance/verification/oracle_closure.toml",
                   "status": "closed",
                   "evidence_test": source, "evidence_assertion": "squared_two",
                   "evidence_kind": "internal_known_truth", "roles": ["scientific"],
                   "known_truth_reference": {
                       "kind": "closed_form", "source": source + "::squared_two",
                       "proposition": "Two squared equals four.", "tolerance": "exact",
                       "limitations": "One integer input.",
                   }}
            with patch("test_evidence.ROOT", root), patch.object(methods, "claim_rows", return_value=[
                row, {**row, "registry": "assurance/support/support_cells.toml"},
                {**row, "registry": "assurance/verification/records.toml", "known_truth_reference": {
                    **row["known_truth_reference"], "source": source + "::another_test",
                }},
            ]):
                self.assertEqual(methods.by_selector(methods.owners(root, {selector})),
                                 {selector: ["assurance/verification/oracle_closure.toml::square"]})

    def test_current_method_evidence_does_not_publish_support(self):
        selector = "antecedent-kernel::lib::squared_two"
        scope = {"id": "square", "source": "assurance/verification/provenance/square.toml",
                 "claim": "Exact integer square.", "assertions": {selector: {}}}
        links = {"passes": {}, "records": {}, "unadmitted_records": []}
        with (
            patch("evidence_residue.claim_sources", return_value={}),
            patch("evidence_residue.load_resolutions", return_value=[]),
            patch("evidence_baseline.load", return_value={"items": []}),
            patch.object(unit_index, "read", return_value={}),
            patch.object(unit_index, "cited_passes", return_value={}),
            patch.object(unit_index, "recorded_scientific_passes", return_value={selector}),
            patch.object(methods, "owners", return_value={"square": scope}),
        ):
            data = unit_index.build(attesting_ids=[], candidates={}, links=links,
                                    verified_links=links, ledger_current={selector})
        method, = unit_index.resolve(data).values()
        self.assertEqual(method["state"]["scientific"], "current")
        self.assertEqual(method["state"]["support"], "not_supported")
        self.assertFalse(method["publishes_product"])

    def test_sibling_assertion_cannot_supply_the_fixture_load(self):
        with tempfile.TemporaryDirectory() as directory:
            root, source = self.fixture(directory)
            for name in ("first", "second"):
                fixture = root / "assurance/verification/conformance" / name / "expected.json"
                fixture.parent.mkdir(parents=True)
                fixture.write_text('{"oracle":{"kind":"closed_form"}}', encoding="utf-8")
            (root / source).write_text(
                '#[test]\nfn first() { let values = shared(); assert!(!values.is_empty()); }\n'
                '#[test]\nfn second() { let values = load_expected_json(&second_dir()); assert!(values.is_object()); }\n'
                '#[test]\nfn directory_only() { let path = conformance_dir("second"); assert!(path.is_dir()); }\n'
                '#[test]\nfn load_path() { let path = PathBuf::new().join("../../assurance/verification/conformance/second/expected.json"); let data = std::fs::read_to_string(path); assert!(data.is_ok()); }\n'
                '#[test]\nfn unused_path() { let path = PathBuf::new().join("../../assurance/verification/conformance/second/expected.json"); assert!(path.is_file()); }\n'
                'fn shared() -> &\'static str { FIRST_FIXTURE }\n'
                'const FIRST_FIXTURE: &str = include_str!("../../../assurance/verification/conformance/first/expected.json");\n'
                'fn second_dir() -> PathBuf { conformance_dir("second") }\n', encoding="utf-8"
            )
            for name in ("first", "second"):
                other = "first" if name == "second" else "second"
                row = {"evidence_test": source, "evidence_assertion": name,
                       "known_truth_fixture": f"assurance/verification/conformance/{name}"}
                self.assertTrue(methods.fixture_names_assertion(root, row))
                self.assertFalse(methods.fixture_names_assertion(
                    root, {**row, "known_truth_fixture": f"assurance/verification/conformance/{other}"},
                ))
                self.assertFalse(methods.fixture_names_assertion(
                    root, {**row, "evidence_assertion": "directory_only"},
                ))
                self.assertFalse(methods.fixture_names_assertion(
                    root, {**row, "evidence_assertion": "unused_path"},
                ))
                self.assertEqual(methods.fixture_names_assertion(
                    root, {**row, "evidence_assertion": "load_path"},
                ), name == "second")
