"""Check that transport witnesses reject sibling credit and premature receipts."""

import unittest
from pathlib import Path
from unittest.mock import patch

import rust_execution_transport_families as transport
from gate_compiled_path import Snapshots
from rust_execution_audit import _method_body
from rust_execution_sources import RustExecutionSources

ROOT = Path(__file__).resolve().parents[1]
_MIXED = "antecedent::PreparedMixedSource::estimate"
_GRID = "antecedent::PreparedStudy<antecedent::analysis::TransportGridState>"
_STATISTICAL = "antecedent::PreparedStudy<antecedent::StatisticalPreparedState>"
_DISCOVERED = (
    "antecedent::analysis::compiled_discovered_transport::CompiledDiscoveredClassTransport"
)
_COHORT = "antecedent::analysis::transported_cohort"


class TransportExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RustExecutionSources.from_checkout(ROOT)
        cls.signatures = {fn.audit_key: fn for fn in Snapshots(ROOT).fns}

    def verify(self, path, expected):
        fn = self.signatures[path]
        definition, = self.index.resolve(path)
        body = _method_body(definition.text(ROOT), definition.name)
        result = transport.classify_transport_family(ROOT, fn, definition, body)
        self.assertEqual(result and result["disposition"], expected)

    def test_shared_families_use_their_verified_boundaries(self):
        for path, disposition in (
            (_MIXED, "computed"),
            (_GRID + "::refresh", "computed"),
            (_STATISTICAL + "::estimate_checked", "computed"),
            (_STATISTICAL + "::estimate_grid", "computed"),
            (_STATISTICAL + "::estimate_retained", "computed"),
            (_STATISTICAL + "::refresh", "computed"),
            (_DISCOVERED + "::execute", "computed"),
            (_COHORT + "::verify_cohort_transport", "consumer"),
            ("antecedent::Study::compile_measurement_transport", "prepared"),
            ("antecedent::StudyBuilder::measurement_model", "prepared"),
            (
                "antecedent::analysis::measured_exposure::PreparedMeasuredExposure::structure_posterior",
                "forwarded",
            ),
        ):
            with self.subTest(path=path):
                self.verify(path, disposition)

    def test_mixed_source_cannot_borrow_identification_standing(self):
        original = transport._entry_contents

        def borrow(definition, root):
            source = original(definition, root)
            return source.replace(
                "ProgramCell::MixedSourcePoint", "ProgramCell::AdmgConditionalTransport"
            )

        with patch.object(transport, "_entry_contents", side_effect=borrow):
            self.verify(_MIXED, None)

    def test_compiled_discovered_refusal_cannot_publish(self):
        original = transport._entry_contents

        def publish_before_refusal(definition, root):
            source = original(definition, root)
            self.assertIn("if publish", source)
            return source.replace("if publish", "if true")

        with patch.object(transport, "_entry_contents", side_effect=publish_before_refusal):
            self.verify(_DISCOVERED + "::execute", None)

    def test_cohort_replay_cannot_route_through_live_publisher(self):
        original = transport._entry_contents

        def call_live(definition, root):
            source = original(definition, root)
            self.assertIn("evaluate_cohort_transport(", source)
            return source.replace(
                "evaluate_cohort_transport(", "transport_cohort_effect_from_result("
            )

        with patch.object(transport, "_entry_contents", side_effect=call_live):
            self.verify(_COHORT + "::verify_cohort_transport", None)

    def test_grid_refresh_requires_shared_typed_selection(self):
        original = transport._item_contents

        def select_sibling(root, source, owner, name):
            contents = original(root, source, owner, name)
            if name == "publish_grid":
                self.assertIn("ProgramCell::TransportGridEmpirical", contents)
                return contents.replace("ProgramCell::TransportGridEmpirical",
                                        "ProgramCell::TransportGridExact")
            return contents

        with patch.object(transport, "_item_contents", side_effect=select_sibling):
            self.verify(_GRID + "::refresh", None)


    def test_statistical_posterior_cannot_use_a_sibling_provider(self):
        original = transport._item_contents

        def wrong_posterior(root, source, owner, name):
            contents = original(root, source, owner, name)
            if name == "publish_statistical_in":
                self.assertIn("ProgramCell::StatisticalStateSpacePosterior", contents)
                return contents.replace(
                    "ProgramCell::StatisticalStateSpacePosterior",
                    "ProgramCell::StatisticalEmpiricalSupportPosterior",
                )
            return contents

        with patch.object(transport, "_item_contents", side_effect=wrong_posterior):
            self.verify(_STATISTICAL + "::estimate_grid", None)


if __name__ == "__main__":
    unittest.main()
