#!/usr/bin/env python3
"""Controls for claims composed from operation statements, on a small synthetic tree."""

from __future__ import annotations

import tempfile
import textwrap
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
"AverageEffect/Dag/explicit/Frequentist/full" = "support_recipe.validation_not_run"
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
min_rows = 20
"""

CAPABILITIES = """
raw_products = []
units = ["transport.bridge"]

[routes]
Bridge = "transport.bridge"
"""

REASONS = """
[[detail]]
id = "support_recipe.temporal_contrast_on_static_graph"
meaning = "A temporal contrast needs a temporal graph"

[[detail]]
id = "support_recipe.validation_not_run"
meaning = "This validation does not run here."
"""

IDS = """
pub enum EstimatorId {
    /// Augmented IPW.
    Aipw,
    /// Temporal linear adjustment.
    TemporalLinearAdjustment,
}

const fn identifier_data(id: IdentifierId) -> IdentifierData {
    match id {
        IdentifierId::Backdoor => IdentifierData {
            name: "backdoor",
        },
    }
}

const fn estimator_data(id: EstimatorId) -> EstimatorData {
    match id {
        EstimatorId::Aipw => EstimatorData {
            name: "aipw",
            compatible: BACKDOOR,
            provenance: same_step("aipw"),
        },
        EstimatorId::TemporalLinearAdjustment => EstimatorData {
            name: "temporal.linear.adjustment",
            compatible: BACKDOOR,
            provenance: same_step("temporal"),
        },
    }
}
"""

CONSTRUCTION = """
impl Construction {
    pub const fn key(self) -> &'static str {
        match self {
            Self::K => "k",
        }
    }
}
"""

GRAPHLESS_ROUTES = """
graphless_routes! {
    Neyman in design per "randomized_effect" {
        key: "randomized_effect" / "complete" / "neyman" / "ci95",
    }
}
"""

UNIT_CONSTS = """
pub(crate) const TRANSPORT_BRIDGE: UnitId = UnitId::new("transport.bridge");
"""

THRESHOLDS = """
pub struct GraphlessThresholds {
    /// Rows the design needs at least.
    pub min_rows: usize,
}
"""

STATEMENTS = """
crate::support::statement! {
    operation: super::RouteCell::StaticAteDag,
    states: "Average effect on a DAG.",
}

crate::support::statement! {
    operation: super::RouteCell::StaticAteDag,
    when: [crate::support::SupportValidation::Cheap],
    states: "The cheap suite is overlap.",
}

crate::support::statement! {
    operation: super::RouteCell::TemporalEffectDag,
    states: "Pulse effect on a temporal DAG.",
}

crate::support::statement! {
    operation: Construction::K,
    states: "The k construction.",
}

crate::support::statement! {
    operation: GraphlessRoute::Neyman,
    states: "Difference in means.",
}

crate::support::statement! {
    operation: crate::support::units_generated::TRANSPORT_BRIDGE,
    estimand: "bridge",
    applies: "two populations",
    states: "Bridges the trial to the target.",
    question: "Does the effect transport?",
}
"""

MATRIX_NONE = ("matrix", "AverageEffect/Dag/explicit/Frequentist/none")
MATRIX_CHEAP = ("matrix", "AverageEffect/Dag/explicit/Frequentist/cheap")


class ComposedClaims(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        src = Path("crates/antecedent/src")
        files = {
            derived_units.RECIPES: RECIPES,
            derived_units.CONSTRUCTIONS: CONSTRUCTIONS,
            derived_units.GRAPHLESS: GRAPHLESS,
            derived_units.CAPABILITIES: CAPABILITIES,
            Path("contract/reason_details.toml"): REASONS,
            Path("crates/antecedent-io-core/src/graphless_support.rs"): THRESHOLDS,
            src / "strategy_table/ids.rs": IDS,
            src / "support/construction.rs": CONSTRUCTION,
            src / "analysis/lowering/graphless_routes.rs": GRAPHLESS_ROUTES,
            src / "support/units_generated.rs": UNIT_CONSTS,
            src / "support/raw_native.rs": "",
        }
        for rel, text in files.items():
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(textwrap.dedent(text), encoding="utf-8")
        derived_units._read.cache_clear()

    def tearDown(self) -> None:
        derived_units._read.cache_clear()
        self.tmp.cleanup()

    def check(self, statements: str) -> list[str]:
        (self.root / "crates/antecedent/src/analysis/lowering/stated.rs").write_text(
            statements, encoding="utf-8")
        return check_claims.problems(self.root)

    def test_every_operation_stated_composes_every_claim(self) -> None:
        self.assertEqual(self.check(STATEMENTS), [])
        claims = check_claims.claim_of(self.root)
        none, cheap = claims[MATRIX_NONE], claims[MATRIX_CHEAP]
        self.assertEqual(none["estimand"], "AverageEffect")
        self.assertIn("Average effect on a DAG.", none["limitations"])
        self.assertIn("Estimator aipw: Augmented IPW.", none["limitations"])
        self.assertNotIn("The cheap suite is overlap.", none["limitations"])
        self.assertIn("The cheap suite is overlap.", cheap["limitations"])
        self.assertIn("route StaticAteDag; estimators aipw", none["scope"])
        self.assertIn("Refused for validation full (support_recipe.validation_not_run)",
                      none["limitations"])
        construction = claims[("construction", MATRIX_NONE[1] + "#k")]
        self.assertTrue(construction["limitations"].startswith("The k construction."))
        graphless = claims[("graphless", "randomized_effect:complete:neyman:ci95")]
        self.assertIn("rows the design needs at least: 20", graphless["limitations"])
        capability = check_claims.capability_claims(self.root)["transport.bridge"]
        self.assertEqual(capability["question"], "Does the effect transport?")
        self.assertIn("Lowered by Bridge.", capability["scope"])

    def test_an_operation_a_unit_runs_that_states_nothing_fails(self) -> None:
        text = STATEMENTS.replace("super::RouteCell::TemporalEffectDag", "super::RouteCell::StaticAteDag")
        found = self.check(text)
        self.assertIn("route TemporalEffectDag: states nothing, and 1 unit(s) run it", found)
        unit = ("matrix", "PulseEffect/TemporalDag/explicit/Frequentist/none")
        self.assertEqual(check_claims.unstated(self.root)[unit], ("route TemporalEffectDag",))

    def test_a_statement_no_unit_runs_fails(self) -> None:
        extra = STATEMENTS.split("\n\n")[0].replace("StaticAteDag", "StaticAtePag")
        found = self.check(STATEMENTS + "\n" + extra + "\n")
        self.assertTrue(any("route StaticAtePag is run by no unit" in p for p in found), found)

    def test_an_operation_that_names_nothing_fails(self) -> None:
        found = self.check(STATEMENTS.replace("Construction::K", "Construction::Gone"))
        self.assertTrue(any("'Construction::Gone' names no operation" in p for p in found), found)

    def test_one_operation_stated_twice_on_the_same_coordinates_fails(self) -> None:
        found = self.check(STATEMENTS + "\n" + STATEMENTS.split("\n\n")[0] + "\n")
        self.assertTrue(any("is stated twice for the same coordinates" in p for p in found), found)

    def test_a_refusal_detail_must_be_registered(self) -> None:
        text = STATEMENTS.replace(
            '    states: "Pulse effect on a temporal DAG.",\n',
            '    states: "Pulse effect on a temporal DAG.",\n'
            '    refuses: [reason_details::support_recipe::NOT_REGISTERED],\n')
        found = self.check(text)
        self.assertTrue(any("refuses support_recipe.not_registered, which is not registered" in p
                            for p in found), found)


if __name__ == "__main__":
    unittest.main()
