"""Check that a decision for a dependency is distinct from its returned output."""

import unittest

from evidence_residue import residue_class


class ResidueClassificationTests(unittest.TestCase):
    def test_actual_return_to_another_unit_is_reported_as_moved(self):
        capability, cell = ("capability", "specialized"), ("matrix", "AverageEffect")
        entry = {"executed": [capability, cell], "returned": [cell]}
        self.assertEqual(residue_class(entry, capability), ("moved", ["matrix:AverageEffect"]))
        self.assertIsNone(residue_class(entry, cell))

    def test_two_decisions_alone_are_ambiguous_across_unit_kinds(self):
        capability, cell = ("capability", "specialized"), ("matrix", "AverageEffect")
        self.assertEqual(residue_class({"executed": [capability, cell]}, capability),
                         ("ambiguous", ["capability:specialized", "matrix:AverageEffect"]))

    def test_a_returned_construction_accounts_for_the_old_cell_attachment(self):
        cell, construction = ("matrix", "cell"), ("construction", "cell#custom")
        self.assertIsNone(residue_class({"executed": [cell, construction], "returned": [construction]}, cell))


if __name__ == "__main__":
    unittest.main()
