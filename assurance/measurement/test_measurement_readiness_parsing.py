import sys as _assurance_sys
from pathlib import Path as _assurance_path

# scripts/_paths.py holds the import path of the tooling; find it, then import it.
_assurance_sys.path.insert(
    0,
    str(next(p for p in _assurance_path(__file__).resolve().parents if (p / "scripts" / "_paths.py").is_file()) / "scripts"),
)
import _paths  # noqa: E402, F401

import unittest

import measurement_status as status


class CandidateGroups(unittest.TestCase):
    def test_graph_tokens_do_not_confuse_classes(self):
        key = ("PointDerivative", "Dag", "explicit", "Frequentist")
        groups = [
            ("point_derivative_dag_frequentist", ""),
            ("point_derivative_cpdag_frequentist", ""),
            ("point_derivative_temporal_dag_frequentist", ""),
        ]
        self.assertEqual(
            status.candidate_groups(key, groups), ["point_derivative_dag_frequentist"]
        )


if __name__ == "__main__":
    unittest.main()
