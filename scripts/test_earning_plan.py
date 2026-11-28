"""No-build earning plans retain distinct Rust product obligations."""
import unittest

from earning_plan import plan


class EarningPlanTests(unittest.TestCase):
    def test_exact_work_is_grouped_without_borrowing_a_sibling_assay(self):
        unit = {
            "kind": "capability",
            "id": "example",
            "claim": "typed-example",
            "publishes_product": True,
            "state": {"scientific": "owed", "calibration_evidence": "flagged"},
            "scientific_owed": ["assertion"],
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
        self.assertEqual([row["lane"] for row in document["builds"]], ["calibration", "scientific"])
        self.assertEqual(document["builds"][0]["libtests"], ["test::name"])

    def test_current_unit_and_diagnostic_refusal_owe_no_runs(self):
        unit = {
            "kind": "capability", "id": "example", "claim": "typed-example",
            "publishes_product": True, "scientific_owed": [],
            "state": {"scientific": "current", "calibration_evidence": "current"},
        }
        self.assertEqual(plan({"units": [unit, {**unit, "claim": None}]}, {}, {}),
                         {"work": [], "builds": []})


if __name__ == "__main__":
    unittest.main()
