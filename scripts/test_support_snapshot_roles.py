"""Support generation takes the estimators from the compiler recipe, independently of the ledger."""
import unittest
from unittest.mock import patch

import generate_support_matrix_docs as generator


class SupportSnapshotRoles(unittest.TestCase):
    def test_recipe_estimators_and_route_estimator_are_reported_without_the_ledger(self):
        cell = dict(query="AverageEffect", graph_class="Dag", structure="explicit",
                    inference="Frequentist", validation="none", estimators=["explicit"])
        routes = {generator.external_evidence.coordinate(cell): {"estimator": "compiler"}}
        with (
            patch("unit_index.matrix_records") as measurements,
            patch.object(generator.external_evidence, "routes", return_value=routes),
        ):
            snapshot = generator.support_snapshot([cell] * 2)
        measurements.assert_not_called()
        self.assertEqual(len(snapshot["supported"]), 2)
        for result in snapshot["supported"]:
            self.assertEqual(result["estimators"], ["explicit"])
            self.assertEqual(result["route_estimator"], "compiler")
            self.assertEqual(result["status"], "not_supported")

    def test_a_derived_status_replaces_the_default(self):
        cell = dict(query="AverageEffect", graph_class="Dag", structure="explicit",
                    inference="Frequentist", validation="none", estimators=["explicit"])
        ident = generator.gate_support.cell_ident(cell)
        status = {ident: {"status": "supported", "missing_evidence": []}}
        with patch.object(generator.external_evidence, "routes", return_value={}):
            snapshot = generator.support_snapshot([cell], status)
        self.assertEqual(snapshot["supported"][0]["status"], "supported")


if __name__ == "__main__":
    unittest.main()
