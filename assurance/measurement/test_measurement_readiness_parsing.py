import sys as _assurance_sys
from pathlib import Path as _assurance_path

_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = (
    _assurance_here.parents[2]
    if _assurance_here.parent.name in {"measurement", "verification", "identity"}
    else _assurance_here.parents[1]
)
for _assurance_rel in (
    "scripts",
    "assurance",
    "assurance/measurement",
    "assurance/verification",
    "assurance/identity",
):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)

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
