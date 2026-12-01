"""The provenance gate refuses vacuous source and review scans."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

GATE = Path(__file__).with_name("gate_provenance_schema.py").resolve()


class ProvenanceNonempty(unittest.TestCase):
    def test_compiled_unit_can_reuse_its_declared_capability_reference(self):
        import generate_method_provenance as generator

        metadata = {
            "route": [{"unit": "owner"}, {"unit": "gap"}],
            "method_provenance": [{"unit": "gap", "unavailable": "The referenced method is different."}],
        }
        links = {}
        references = {"owner": "assurance/verification/provenance/method.toml", "gap": "assurance/verification/provenance/method.toml"}
        with patch.object(generator, "load", return_value=metadata):
            self.assertEqual(generator.declared_links({"method"}, links, references, set()), (["gap"], {}))
            self.assertEqual(links, {"owner": ["method"]})
            with self.assertRaisesRegex(ValueError, "owner"):
                generator.declared_links({"method"}, {}, {"owner": "docs/method.toml"}, set())

    def test_declared_records_follow_a_units_own_record_and_name_estimators(self):
        import generate_method_provenance as generator

        metadata = {
            "route": [{"unit": "owner"}],
            "method_provenance": [
                {"unit": "owner", "records": ["extra"]},
                {"estimator": "est", "records": ["extra"]},
            ],
        }
        links = {"owner": ["owner"]}
        with patch.object(generator, "load", return_value=metadata):
            gaps, estimators = generator.declared_links({"owner", "extra"}, links, {"owner": ""}, {"est"})
        self.assertEqual((gaps, estimators, links), ([], {"est": ["extra"]}, {"owner": ["owner", "extra"]}))
        for entry, needle in (
            ({"unit": "nobody", "records": ["extra"]}, "stale"),
            ({"estimator": "unknown", "records": ["extra"]}, "stale"),
            ({"unit": "owner", "unavailable": "none retained"}, "has a record"),
            ({"unit": "owner", "records": ["missing"]}, "unknown provenance"),
        ):
            bad = {"route": [{"unit": "owner"}], "method_provenance": [entry]}
            with patch.object(generator, "load", return_value=bad), self.assertRaisesRegex(ValueError, needle):
                generator.declared_links({"owner", "extra"}, {"owner": ["owner"]}, {"owner": ""}, {"est"})

    def test_a_graphless_row_must_name_its_method_records(self):
        import generate_method_provenance as generator

        row = {"family": "f", "design": "d", "method": "m", "inference_claim": "c"}
        metadata = {"route": [], "support": [row], "method_provenance": []}
        with patch.object(generator, "load", return_value=metadata), self.assertRaisesRegex(ValueError, "f:d:m:c"):
            generator.declared_links({"rec"}, {}, {}, set())
        metadata["method_provenance"] = [{"unit": "f:d:m:c", "records": ["rec"]}]
        links = {}
        with patch.object(generator, "load", return_value=metadata):
            generator.declared_links({"rec"}, links, {}, set())
        self.assertEqual(links, {"f:d:m:c": ["rec"]})

    def test_array_returning_generic_generator_binds_its_own_body(self):
        from review_items import items_digest

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "generator.rs"
            source.write_text("fn make<T>(x: T) -> [T; 1] { [x] }", encoding="utf-8")
            first, error = items_digest(source, ["fn make"])
            self.assertIsNone(error)
            self.assertIsNotNone(first)

    def test_runtime_citation_reports_only_current_mapping_reviews(self):
        import generate_method_provenance as generator
        from provenance_links import non_algorithm_digest
        from review_items import items_digest

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "contract.rs"
            source.write_text("fn decode() -> bool { true }\n", encoding="utf-8")
            items = ["fn decode"]
            artifact = {"role": "implementation", "path": source.name, "items": items,
                        "sha256": items_digest(source, items)[0]}
            record = {"feature_id": "contract"}
            record["non_algorithm_review"] = {
                "status": "justified_non_algorithm", "kind": "contract", "rationale": "Read the tag.",
                "no_independent_algorithm": "Decodes the declared representation.", "artifacts": [artifact],
                "record_sha256": non_algorithm_digest(record),
            }
            with patch.object(generator, "ROOT", root):
                entry = generator.record_entry("contract", record, {}, {"contract"})
                self.assertEqual(entry["digest"], record["non_algorithm_review"]["record_sha256"])
                self.assertEqual(entry["review"], "non_algorithm_review")
                source.write_text("fn decode() -> bool { false }\n", encoding="utf-8")
                self.assertEqual(generator.record_entry("contract", record, {}, {"contract"})["review"], "none")

    def run_gate(self, factory):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {
                "crates/antecedent/src/strategy_table/ids.rs": "// no pointers\n",
                "crates/antecedent-stats/src/ci/factory.rs": factory,
            }
            for name, content in files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
            return subprocess.run([sys.executable, str(GATE)], cwd=root, capture_output=True, text=True, check=False)

    def test_missing_definition_and_empty_collections_fail(self):
        result = self.run_gate("// renamed\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("pointer scan found no pointers", result.stdout)
        self.assertIn("ci_from_name definition is missing", result.stdout)
        self.assertIn("no method provenance", result.stdout)
        result = self.run_gate("pub fn ci_from_name() {}\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ci_from_name contains no names", result.stdout)


if __name__ == "__main__":
    unittest.main()
