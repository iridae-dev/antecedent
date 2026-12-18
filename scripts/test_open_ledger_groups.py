#!/usr/bin/env python3
"""Open ledger rows name the gate groups that measure them, and the owed run executes those groups."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _paths  # noqa: F401
import measurement_groups as groups  # noqa: E402
import measurement_status as status  # noqa: E402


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
