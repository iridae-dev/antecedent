"""Support generation admits methods independently of the measurement ledger."""
import unittest
from unittest.mock import patch

import generate_support_matrix_docs as generator


class SupportSnapshotRoles(unittest.TestCase):
    def test_declared_methods_and_compiler_recipe_determine_support(self):
        cell = dict(query="AverageEffect", graph_class="Dag", structure="explicit",
                    inference="Frequentist", validation="none", estimators=["explicit"])
        routes = {generator.external_evidence.coordinate(cell): {"estimator": "compiler"}}
        with (
            patch.object(generator, "load") as load,
            patch("unit_index.matrix_records") as measurements,
            patch.object(generator.external_evidence, "routes", return_value=routes),
        ):
            snapshot = generator.support_snapshot([], [], [cell] * 8)
        load.assert_not_called()
        measurements.assert_not_called()
        for result in snapshot["supported"]:
            self.assertEqual(result["estimators"], ["compiler", "explicit"])

    def test_recipe_is_not_duplicated_when_the_claim_also_names_it(self):
        cell = dict(query="AverageEffect", graph_class="Dag", structure="explicit",
                    inference="Frequentist", validation="none", estimators=["compiler", "explicit"])
        routes = {generator.external_evidence.coordinate(cell): {"estimator": "compiler"}}
        self.assertEqual(generator.cell_estimators(cell, routes), ["compiler", "explicit"])


if __name__ == "__main__":
    unittest.main()
