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
                output.write_text(render_matrix_admission(matrix), encoding="utf-8")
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

    def test_development_publishes_owed_recipes_and_release_publishes_current_ones(self):
        current = _row("RiskDifference")
        current.update(status="supported", missing_evidence=[])
        matrix = {"na_rules": [], "closed_rules": [], "supported": [_row("AverageEffect"), current]}
        text = render_matrix_admission(matrix)
        release, development = (
            text.split(f"#[cfg({attr})]\n", 1)[1].split("];", 1)[0]
            for attr in ('not(feature = "development")', 'feature = "development"')
        )
        self.assertNotIn("MATRIX_ROWS[0]", release)
        self.assertIn("MATRIX_ROWS[1]", release)
        self.assertIn("MATRIX_ROWS[0]", development)
        self.assertIn("MATRIX_ROWS[1]", development)
        self.assertIn('admitted: false, development: true, missing: &["scientific check"]', text)
        owed = _row("AverageEffect")
        owed["missing_evidence"] = []
        with self.assertRaisesRegex(ValueError, "lists no missing evidence"):
            render_matrix_admission({"na_rules": [], "closed_rules": [], "supported": [owed]})

    def test_duplicates_cannot_enter_the_compiled_matrix(self):
        row = _row("AverageEffect")
        matrix = {"na_rules": [], "closed_rules": [], "supported": [row, row]}
        with self.assertRaisesRegex(ValueError, "duplicate coordinates"):
            render_matrix_admission(matrix)
