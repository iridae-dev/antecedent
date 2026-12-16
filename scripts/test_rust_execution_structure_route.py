"""Test exact compiled structure handoffs and borrowed-provenance boundaries."""

import unittest
from pathlib import Path
from unittest.mock import patch

import rust_execution_structure_route as structure
from gate_compiled_path import Snapshots
from rust_execution_audit import _method_body
from rust_execution_sources import RustExecutionSources

ROOT = Path(__file__).resolve().parents[1]
_EXECUTION = "antecedent::CompiledExecution::"
_PANEL = "antecedent::analysis::api::panel_of_units"


class StructureExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RustExecutionSources.from_checkout(ROOT)
        cls.signatures = {fn.audit_key: fn for fn in Snapshots(ROOT).fns}

    def _entry(self, path):
        fn = self.signatures[path]
        definition, = self.index.resolve(path)
        return fn, definition, _method_body(definition.text(ROOT), definition.name)

    def _verify(self, path, disposition):
        result = structure.classify_structure_route(ROOT, *self._entry(path))
        self.assertEqual(result and result["disposition"], disposition)

    def test_exact_spans_cover_compiled_handoff_and_checked_intake(self):
        self._verify(_EXECUTION + "run", "forwarded")
        self._verify(_EXECUTION + "run_prepared", "forwarded")
        for name in ("contract_and_claim", "accept", "accept_posterior", "accept_dag"):
            with self.subTest(name=name):
                self._verify(_EXECUTION + name, "consumer")
        self._verify(_PANEL, "prepared")

    def test_compiled_wrapper_must_return_the_same_executed_result(self):
        fn, definition, body = self._entry(_EXECUTION + "run")
        handoff = "Self::run_prepared(Arc::new(prepared), ctx)"
        self.assertIn(handoff, body)
        self.assertIsNone(structure.classify_structure_route(
            ROOT, fn, definition, body.replace(handoff, "Self::run_prepared(other, ctx)"),
        ))
        fn, definition, body = self._entry(_EXECUTION + "run_prepared")
        original = "result: Arc::new(result)"
        self.assertIn(original, body)
        self.assertIsNone(structure.classify_structure_route(
            ROOT, fn, definition, body.replace(original, "result: Arc::new(other)"),
        ))

    def test_posterior_acceptance_cannot_borrow_another_claim(self):
        original = structure._free_item
        before = "executed.identities != claim.identities"

        def borrowed(root, source, name):
            body = original(root, source, name)
            if (source, name) == (structure._ACCEPTANCE, "accept_discovered_posterior"):
                self.assertIn(before, body)
                return body.replace(before, "executed.identities != executed.identities")
            return body

        with patch.object(structure, "_free_item", side_effect=borrowed):
            self._verify(_EXECUTION + "accept_posterior", None)

    def test_panel_intake_checks_common_schema(self):
        original = structure._typed_item
        before = "u.series.schema() != schema.as_ref()"

        def mixed(root, source, name, owner):
            body = original(root, source, name, owner)
            if (owner, name) == ("PanelData", "try_new"):
                self.assertIn(before, body)
                return body.replace(before, "u.series.schema() != u.series.schema()")
            return body

        with patch.object(structure, "_typed_item", side_effect=mixed):
            self._verify(_PANEL, None)

    def test_unbound_prefits_and_raw_pooled_posteriors_stay_open(self):
        for path in (
            "antecedent::MechanismProgram::with_prefit",
            "antecedent::MechanismProgram::with_wrapped_prefit",
            "antecedent::AcceptedPosterior::pooled",
            "antecedent::DiscoverySpec::pooled_posterior",
        ):
            with self.subTest(path=path):
                self._verify(path, None)


if __name__ == "__main__":
    unittest.main()
