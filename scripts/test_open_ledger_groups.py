#!/usr/bin/env python3
"""Open ledger rows name the gate groups that measure them, and the owed run executes those groups."""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _paths  # noqa: F401
import measurement_groups as groups  # noqa: E402
import measurement_status as status  # noqa: E402
from _repo import REPO_ROOT, load_toml  # noqa: E402


def record(test: str) -> dict:
    return {"id": f"cov.{test}", "test": f"crates/antecedent/tests/{test}"}


def recorded_groups(records: list[dict]) -> set[str]:
    """The group each fixture record measures: `suite_a.rs::first` measures `suite_a: first`."""
    labels = set()
    for row in records:
        target, _, name = row["test"].rpartition("/")[2].partition("::")
        labels.add(f"{target.removesuffix('.rs')}: {name}")
    return labels


class LedgerItemTests(unittest.TestCase):
    ROWS = [
        {"id": "pending:A", "groups": ["suite_a: first", "suite_a: second"]},
        {"id": "statement:r: s", "groups": ["suite_b: only"]},
        {"id": "cell:C", "groups": []},
    ]

    @patch.object(status, "recorded_groups", recorded_groups)
    def test_ledger_items_owe_only_rows_with_missing_or_unnamed_groups(self):
        with self.subTest(case="a row owes the groups that have no record"):
            records = [record("suite_a.rs::first"), record("suite_b.rs::only")]
            items = status.ledger_items(self.ROWS, records)
            self.assertEqual(
                [(i["id"], i["groups"], i["unwired"]) for i in items],
                [("pending:A", ["suite_a: second"], False), ("cell:C", [], True)],
            )
            self.assertTrue(all(i["kind"] == "ledger" and i["reason"] == "no_record" for i in items))
        with self.subTest(case="a row whose groups all have records is not owed"):
            records = [record("suite_a.rs::first"), record("suite_a.rs::second"), record("suite_b.rs::only")]
            self.assertEqual([i["id"] for i in status.ledger_items(self.ROWS[:2], records)], [])
        with self.subTest(case="a row naming no group is owed and unwired"):
            (item,) = status.ledger_items([{"id": "pending:X", "groups": []}], [])
            self.assertEqual((item["groups"], item["unwired"]), ([], True))


class LedgerGroupProblemTests(unittest.TestCase):
    TABLE = [{"label": "suite: one", "package": "pkg", "target": "suite", "tests": ["m::one_test"]}]

    def problems(self, groups, source=None):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            if source is not None:
                path = root / "crates/pkg/tests/suite.rs"
                path.parent.mkdir(parents=True)
                path.write_text(source, encoding="utf-8")
            return status.ledger_group_problems([{"id": "pending:A", "groups": groups}], self.TABLE, root)

    def test_a_named_group_must_be_in_the_table_and_run_a_test_that_exists(self):
        self.assertEqual(self.problems(["suite: one"], "fn one_test() {}"), [])
        self.assertEqual(self.problems([]), [])
        self.assertEqual(len(self.problems(["suite: other"], "fn one_test() {}")), 1)
        self.assertIn("does not exist", self.problems(["suite: one"])[0])
        self.assertIn("no test one_test", self.problems(["suite: one"], "fn other() {}")[0])


class CoordinateGroupProblemTests(unittest.TestCase):
    GROUPS = [
        ("grid", "mediation_effect_pag_given_bayesian_coverage"),
        ("grid", "mediation_effect_pag_graph_posterior_bayesian_coverage"),
    ]

    def test_a_coordinate_needs_a_candidate_and_a_posterior_one_only_posterior_candidates(self):
        posterior = ("MediationEffect", "Pag", "graph_posterior", "Bayesian")
        self.assertEqual(status.coordinate_group_problems([posterior], self.GROUPS), [])
        other = ("MediationEffect", "Pag", "fixed", "Bayesian")
        self.assertEqual(status.coordinate_group_problems([other], self.GROUPS), [])
        missing = ("OtherEffect", "Pag", "fixed", "Bayesian")
        self.assertEqual(len(status.coordinate_group_problems([missing], self.GROUPS)), 1)
        with patch.object(status, "candidate_groups", return_value=["grid: given"]):
            self.assertEqual(len(status.coordinate_group_problems([posterior], self.GROUPS)), 1)


class CandidateGroupTests(unittest.TestCase):
    GROUPS = [
        ("grid", "mediation_effect_pag_given_bayesian_coverage"),
        ("grid", "mediation_effect_pag_graph_posterior_bayesian_coverage"),
        ("grid", "mediation_effect_temporal_pag_graph_posterior_bayesian_coverage"),
    ]

    def test_candidate_groups_follow_the_coordinate_class(self):
        with self.subTest(case="a graph posterior coordinate is not measured by the given structure"):
            key = ("MediationEffect", "Pag", "graph_posterior", "Bayesian")
            self.assertEqual(
                status.candidate_groups(key, self.GROUPS),
                ["grid: mediation_effect_pag_graph_posterior_bayesian_coverage"],
            )
        with self.subTest(case="a given coordinate keeps every group of its class"):
            key = ("MediationEffect", "Pag", "fixed", "Bayesian")
            self.assertEqual(len(status.candidate_groups(key, self.GROUPS)), 2)


class OwedSelectionTests(unittest.TestCase):
    def test_an_open_ledger_row_selects_the_groups_it_names(self):
        labels = ["suite_new: brand_new", "suite_new: other", "suite_old: measured"]
        candidates = [groups.Group(i, label, False, True) for i, label in enumerate(labels, 1)]
        items = [
            {"kind": "ledger", "id": "pending:A", "reason": "no_record", "groups": ["suite_new: brand_new"]}
        ]
        facets = SimpleNamespace(
            current_owed=lambda: (items, {}, {}),
            load_records=lambda: [],
            split_group=lambda spec: tuple((spec.partition(": ")[0], spec.partition(": ")[2])),
        )
        with patch.dict(sys.modules, {"measurement_status": facets}):
            selection = groups.select_owed(candidates)
        self.assertEqual([g.index for g in selection.groups], [1])
        self.assertEqual(selection.reasons[1], "1 open ledger row(s) with no record")


if __name__ == "__main__":
    unittest.main()
