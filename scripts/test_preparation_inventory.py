"""Regression tests for the scope of the operation inventory."""

import unittest

from preparation_inventory import inventory


class PreparationInventoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = inventory()
        cls.plans = cls.index["public_plan_and_execution_candidates"]

    def test_terminal_scan_includes_sibling_modules(self):
        names = {name for _, name in self.index["compiled_terminals"]}
        self.assertIn("CompiledCounterfactualIdEvaluation", names)
        self.assertIn("CompiledCrossWorldEffect", names)
        public = {path.rsplit("::", 1)[-1] for path in self.plans}
        self.assertEqual(names - public, set())

    def test_handwritten_plan_and_distinct_prepared_states(self):
        search = "antecedent::analysis::input_decision_programs::CompiledAdaptivePolicySearch"
        self.assertIn("execute", self.plans[search])
        for state in ("ExactPreparedState", "StatisticalPreparedState"):
            self.assertIn(f"antecedent::PreparedStudy<antecedent::{state}>", self.plans)

    def test_execution_without_lowered_accessor(self):
        self.assertIn("run_prepared", self.plans["antecedent::CompiledExecution"])


if __name__ == "__main__":
    unittest.main()
