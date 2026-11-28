"""Checks for the generated support matrix and its evidence fingerprint."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from evidence_fingerprint import MATRIX_ADMISSION_SOURCE, file_digest
from render_matrix_admission import render_matrix_admission


def _row(query: str) -> dict:
    return {
        "query": query,
        "graph_class": "Dag",
        "structure": "explicit",
        "inference": "Frequentist",
        "validation": "none",
        "route_estimator": "aipw",
        "estimators": ["aipw"],
        "candidate": True,
        "status": "not_supported",
        "missing_evidence": ["scientific check"],
    }


class MatrixAdmissionTests(unittest.TestCase):
    def test_standing_does_not_change_the_structural_digest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / MATRIX_ADMISSION_SOURCE
            output.parent.mkdir(parents=True)

            def digest(matrix):
                output.write_text(render_matrix_admission(matrix))
                return file_digest(output, root)

            matrix = {"na_rules": [], "closed_rules": [], "supported": [_row("AverageEffect")]}
            before = digest(matrix)
            admitted = deepcopy(matrix)
            admitted["supported"][0].update(status="supported", missing_evidence=[])
            self.assertEqual(before, digest(admitted))
            for change in (
                {"candidate": False},
                {"query": "RiskDifference"},
                {"estimators": ["aipw", "ipow"]},
            ):
                changed = deepcopy(matrix)
                changed["supported"][0].update(change)
                self.assertNotEqual(before, digest(changed))

    def test_duplicates_cannot_enter_the_compiled_matrix(self):
        row = _row("AverageEffect")
        matrix = {"na_rules": [], "closed_rules": [], "supported": [row, row]}
        with self.assertRaisesRegex(ValueError, "duplicate coordinates"):
            render_matrix_admission(matrix)
