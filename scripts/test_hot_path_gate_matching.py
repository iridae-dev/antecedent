"""Synthetic Criterion metadata tests; no benchmark or timing run."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gate_hot_path_baselines as gate


class CriterionMatching(unittest.TestCase):
    def test_parameterized_full_identity_and_unmatched_or_nan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "target/criterion/group/function/128/new"
            folder.mkdir(parents=True)
            (folder / "benchmark.json").write_text(json.dumps({"full_id": "group/function/128", "group_id": "group", "function_id": "function"}), encoding="utf-8")
            estimate = folder / "estimates.json"
            estimate.write_text(json.dumps({"mean": {"point_estimate": 500}}), encoding="utf-8")
            with patch.object(gate, "ROOT", root), patch.dict(gate.os.environ, {"GATE_CRITERION_MEANS": "1"}):
                self.assertEqual(gate.criterion_problems([("id", "group/function/128", 1.0, "us", "")]), [])
                self.assertTrue(any("matched no" in p for p in gate.criterion_problems([("id", "absent", 1.0, "us", "")])))
                estimate.write_text('{"mean":{"point_estimate":NaN}}', encoding="utf-8")
                self.assertTrue(any("nonfinite" in p for p in gate.criterion_problems([("id", "group/function/128", 1.0, "us", "")])))


class NarrativeNaming(unittest.TestCase):
    def test_a_name_inside_a_longer_identifier_is_not_named(self):
        self.assertTrue(gate._names("measured group/function on this machine", "group/function"))
        self.assertTrue(gate._names("the `function` bench.", "function"))
        self.assertFalse(gate._names("group/function_large", "group/function"))
        self.assertFalse(gate._names("outer/function", "function"))


class ReestablishMarker(unittest.TestCase):
    def record(self, **extra):
        rec = {
            "id": "x", "required": True, "established": "2026-01-01", "machine_class": "m",
            "commit": "abcdef1", "narrative": "n", "waiver": "none published",
        }
        rec.update(extra)
        return {"schema": 1, "baseline": [rec]}

    def test_marker_needs_a_reason_and_a_boolean(self):
        self.assertEqual(gate.registry_problems(self.record()), [])
        self.assertEqual(
            gate.registry_problems(self.record(reestablish=True, reestablish_reason="stale")), []
        )
        self.assertTrue(any("needs a reestablish_reason" in p for p in
                            gate.registry_problems(self.record(reestablish=True))))
        self.assertTrue(any("true or false" in p for p in
                            gate.registry_problems(self.record(reestablish="yes"))))
        self.assertTrue(any("without reestablish" in p for p in
                            gate.registry_problems(self.record(reestablish_reason="stale"))))

    def test_listing_reports_only_marked_records(self):
        data = self.record(reestablish=True, reestablish_reason="stale")
        data["baseline"].append({"id": "y", "reestablish": False})
        self.assertEqual(gate.reestablish_records(data), [("x", "stale")])


if __name__ == "__main__":
    unittest.main()
