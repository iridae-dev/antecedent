#!/usr/bin/env python3
"""Controls for the claim check on a small synthetic unit set."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import check_claims
import derived_units

RECIPES = """
[recipes]
"AverageEffect/Dag/explicit/Frequentist/none" = { route = "StaticAteDag", estimators = ["aipw"] }
"AverageEffect/Dag/explicit/Frequentist/cheap" = { route = "StaticAteDag", estimators = ["aipw"] }
"PulseEffect/TemporalDag/explicit/Frequentist/none" = { route = "TemporalEffectDag", estimators = ["temporal.linear.adjustment"] }

[not_applicable]
"PulseEffect/Dag/explicit/Frequentist/none" = "support_recipe.temporal_contrast_on_static_graph"

[refused]
"""

CONSTRUCTIONS = """
units = ["AverageEffect/Dag/explicit/Frequentist/none#k"]
"""

GRAPHLESS = """
[[unit]]
route = "RandomizedEffect"
family = "randomized_effect"
design = "complete"
method = "neyman"
inference_claim = "ci95"
"""

CAPABILITIES = """
raw_products = []
units = ["transport.bridge"]

[routes]
Bridge = "transport.bridge"
"""

GOOD = """
[[claim]]
units = [{ kind = "matrix", query = ["AverageEffect"] }]
estimand = "ATE"
scope = "Dag"
limitations = "none"

[[claim]]
units = [{ kind = "matrix", query = ["PulseEffect"], graph_class = ["TemporalDag"] }]
estimand = "pulse"
scope = "series"
limitations = "none"

[[claim]]
units = [{ kind = "construction", key = "k" }]
estimand = "ATE"
scope = "k"
limitations = "none"

[[claim]]
units = [{ kind = "graphless", family = "randomized_effect", design = "complete", method = "neyman", inference_claim = "ci95" }]
estimand = "contrast"
scope = "trial"
limitations = "none"

[[claim]]
units = [{ kind = "capability", id = "transport.bridge" }]
estimand = "bridge"
scope = "two populations"
limitations = "none"
composes = [{ kind = "matrix", query = ["AverageEffect"], validation = ["none"] }]
"""


class ClaimCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        generated = self.root / derived_units.GENERATED
        generated.mkdir(parents=True)
        for rel, text in ((derived_units.RECIPES, RECIPES), (derived_units.CONSTRUCTIONS, CONSTRUCTIONS),
                          (derived_units.GRAPHLESS, GRAPHLESS), (derived_units.CAPABILITIES, CAPABILITIES)):
            (self.root / rel).write_text(text, encoding="utf-8")
        derived_units._read.cache_clear()
        check_claims.claim_of.cache_clear()

    def tearDown(self) -> None:
        derived_units._read.cache_clear()
        check_claims.claim_of.cache_clear()
        self.tmp.cleanup()

    def check(self, claims: str) -> list[str]:
        (self.root / check_claims.CLAIMS).write_text(claims, encoding="utf-8")
        return check_claims.problems(self.root)

    def test_every_unit_matched_once_passes(self) -> None:
        self.assertEqual(self.check(GOOD), [])
        claim = check_claims.claim_of(self.root)[("matrix", "AverageEffect/Dag/explicit/Frequentist/cheap")]
        self.assertEqual(claim["estimand"], "ATE")

    def test_a_unit_without_a_claim_fails(self) -> None:
        text = GOOD.replace('[{ kind = "construction", key = "k" }]', '[{ kind = "construction", key = "other" }]')
        found = self.check(text)
        self.assertIn("construction:AverageEffect/Dag/explicit/Frequentist/none#k: matches no claim", found)
        self.assertTrue(any("matches no unit" in problem for problem in found))

    def test_a_unit_with_two_claims_fails(self) -> None:
        text = GOOD.replace('query = ["PulseEffect"], graph_class = ["TemporalDag"]', 'graph_class = ["Dag", "TemporalDag"]')
        found = self.check(text)
        self.assertIn("matrix:AverageEffect/Dag/explicit/Frequentist/none: matches claims 1, 2", found)

    def test_a_claim_that_matches_no_unit_fails(self) -> None:
        text = GOOD + '\n[[claim]]\nunits = [{ kind = "capability", id = "gone" }]\nestimand = "x"\nscope = "x"\nlimitations = "x"\n'
        found = self.check(text)
        self.assertIn("claim 6: selector {'kind': 'capability', 'id': 'gone'} matches no unit", found)
        self.assertIn("claim 6: matches no unit", found)

    def test_missing_text_and_unknown_fields_fail(self) -> None:
        text = GOOD.replace('estimand = "bridge"\n', 'status = "supported"\n')
        found = self.check(text)
        self.assertIn("claim 5: estimand is missing or empty", found)
        self.assertIn("claim 5: unknown field 'status'", found)

    def test_a_composed_selector_must_match_a_unit(self) -> None:
        text = GOOD.replace('validation = ["none"]', 'validation = ["full"]')
        self.assertTrue(any("composes" in problem and "matches no unit" in problem for problem in self.check(text)))


if __name__ == "__main__":
    unittest.main()
