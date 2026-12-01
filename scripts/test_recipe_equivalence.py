#!/usr/bin/env python3
"""Controls for the recipe-equivalence comparison on a small synthetic matrix."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from recipe_equivalence import compare, load_generated, load_listed, main

AXES = """
queries = ["AverageEffect", "PulseEffect"]
graph_classes = ["Dag"]
structures = ["explicit"]
inferences = ["Frequentist"]
validations = ["none", "cheap"]
"""

N_A = """
[[n_a]]
queries = ["PulseEffect"]
graph_classes = ["Dag"]
reason = "no time index"
"""

CLOSED = """
[[closed]]
queries = ["AverageEffect"]
validations = ["cheap"]
reason = "closed"
"""

CELLS = """
[[cell]]
query = "AverageEffect"
graph_class = "Dag"
structure = "explicit"
inference = "Frequentist"
validation = "none"
estimators = ["aipw", "linear.adjustment.ate"]
"""

ROUTES = """
[[route]]
coordinate = "AverageEffect:Dag:explicit:Frequentist:none"
lowering = "StaticAteDag"
"""


def write(root: Path, recipes: str) -> None:
    support = root / "assurance" / "support"
    (support / "generated").mkdir(parents=True)
    (support / "support_axes.toml").write_text(AXES, encoding="utf-8")
    (support / "support_n_a.toml").write_text(N_A, encoding="utf-8")
    (support / "support_refusal_reasons.toml").write_text(CLOSED, encoding="utf-8")
    (support / "support_cells.toml").write_text(CELLS, encoding="utf-8")
    (support / "supported_routes.toml").write_text(ROUTES, encoding="utf-8")
    (support / "generated" / "matrix_recipes.toml").write_text(recipes, encoding="utf-8")


EQUAL = """
[recipes]
"AverageEffect/Dag/explicit/Frequentist/none" = { route = "StaticAteDag", estimators = ["aipw", "linear.adjustment.ate"] }

[not_applicable]
"PulseEffect/Dag/explicit/Frequentist/none" = "family.a"
"PulseEffect/Dag/explicit/Frequentist/cheap" = "family.a"
"PulseEffect/Dag/explicit/Frequentist/full" = "family.a"

[refused]
"AverageEffect/Dag/explicit/Frequentist/cheap" = "family.b"
"""

DIFFERENT = """
[recipes]
"AverageEffect/Dag/explicit/Frequentist/none" = { route = "StaticAteMixed", estimators = ["aipw"] }
"AverageEffect/Dag/explicit/Frequentist/cheap" = { route = "StaticAteDag", estimators = ["aipw"] }

[not_applicable]

[refused]
"PulseEffect/Dag/explicit/Frequentist/none" = "family.c"
"PulseEffect/Dag/explicit/Frequentist/cheap" = "family.c"
"""


class RecipeEquivalenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_matching_files_report_no_difference(self) -> None:
        write(self.root, EQUAL)
        report = compare(load_listed(self.root), load_generated(self.root))
        self.assertTrue(report.empty())
        self.assertEqual(report.outside, {"not_applicable": 1})
        self.assertEqual(main(["--root", str(self.root), "--strict"]), 0)

    def test_every_kind_of_difference_is_reported(self) -> None:
        write(self.root, DIFFERENT)
        report = compare(load_listed(self.root), load_generated(self.root))
        self.assertEqual(
            report.widening, {"closed": ["AverageEffect/Dag/explicit/Frequentist/cheap"]}
        )
        self.assertEqual(len(report.estimators), 1)
        self.assertIn("drops ['linear.adjustment.ate']", report.estimators[0])
        self.assertEqual(len(report.routes), 1)
        self.assertEqual(len(report.refusal_kind), 2)
        self.assertEqual(report.narrowing, {})
        self.assertEqual(main(["--root", str(self.root), "--strict"]), 1)

    def test_a_listed_coordinate_the_recipe_refuses_is_narrowing(self) -> None:
        write(
            self.root,
            EQUAL.replace(
                '"AverageEffect/Dag/explicit/Frequentist/none" = { route = "StaticAteDag", '
                'estimators = ["aipw", "linear.adjustment.ate"] }',
                "",
            ).replace(
                "[refused]\n",
                '[refused]\n"AverageEffect/Dag/explicit/Frequentist/none" = "family.d"\n',
            ),
        )
        report = compare(load_listed(self.root), load_generated(self.root))
        self.assertEqual(
            report.narrowing, {"family.d": ["AverageEffect/Dag/explicit/Frequentist/none"]}
        )


if __name__ == "__main__":
    unittest.main()
