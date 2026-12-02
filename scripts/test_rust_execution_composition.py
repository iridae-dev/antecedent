"""Composition ownership needs the actual gate or the verified replay."""
from pathlib import Path
from types import SimpleNamespace
import unittest

from rust_execution_audit import _method_body
from rust_execution_composition import classify_composition
from rust_execution_sources import RustExecutionSources


ROOT = Path(__file__).resolve().parents[1]


class CompositionPublication(unittest.TestCase):
    def classify(self, source, name, text, owner=None):
        definition = SimpleNamespace(
            source=source, text=lambda _: text, impl_owner=owner,
        )
        return classify_composition(
            ROOT, SimpleNamespace(name=name), definition, _method_body(text, name),
        )

    def test_horizon_witness_rejects_a_different_unit(self):
        source = "crates/antecedent/src/analysis/horizon_composition.rs"
        text = """
        pub fn compose_horizons() -> Result<ComposedHorizons, ExternalRefusal> {
            let publication = crate::analysis::supplied_terminal::enter_family_unscoped(
                crate::planner::lowered::ProgramCell::JointLawLinearSpread,
                "antecedent.horizon_composition.compose_horizons",
                crate::analysis::supplied_terminal::rendered_question(
                    "antecedent.horizon_composition.linear.v1",
                    &[draws, &coefficients, &operation],
                ),
            )
            .map_err(publication_refusal)?;
            publication.finish(compose_linear_horizons(draws, coefficients, operation))
        }
        """
        self.assertEqual(self.classify(source, "compose_horizons", text)["disposition"], "computed")
        self.assertIsNone(self.classify(
            source, "compose_horizons", text.replace("JointLawLinearSpread", "JointLawComposedInterval"),
        ))

    def test_chain_receipt_witness_rejects_a_bypassed_terminal_comparison(self):
        index = RustExecutionSources.from_checkout(ROOT)
        definition, = index.resolve(
            "antecedent::analysis::composition::CompiledChainBundleRecomputation::execute"
        )
        text = definition.text(ROOT)
        self.assertEqual(self.classify(
            definition.source, "execute", text, definition.impl_owner,
        )["disposition"], "consumer")
        bypassed = text.replace("if &recorded != live.record()", "if false && &recorded != live.record()")
        self.assertNotEqual(text, bypassed)
        self.assertIsNone(self.classify(
            definition.source, "execute", bypassed, definition.impl_owner,
        ))
