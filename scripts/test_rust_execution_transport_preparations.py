"""Protect retained grid and scenario execution classifications against bypasses."""

import unittest
from pathlib import Path
from unittest.mock import patch

import rust_execution_transport_preparations as transport
from gate_compiled_path import Snapshots
from rust_execution_audit import _method_body
from rust_execution_sources import RustExecutionSources

ROOT = Path(__file__).resolve().parents[1]


class TransportPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RustExecutionSources.from_checkout(ROOT)
        cls.signatures = {fn.audit_key: fn for fn in Snapshots(ROOT).fns}

    def _entry(self, path):
        fn = self.signatures[path]
        definition, = self.index.resolve(path)
        return fn, definition, _method_body(definition.text(ROOT), definition.name)

    def _assert_classification(self, path, disposition):
        result = transport.classify_transport_preparation(ROOT, self.index, *self._entry(path))
        self.assertEqual(result and result["disposition"], disposition)

    def _assert_local_mutation_refused(self, path, source, name, original, replacement):
        local = transport._local
        self.assertIn(original, local(ROOT, source, name))

        def mutated(root, checked_source, checked_name):
            body = local(root, checked_source, checked_name)
            if (checked_source, checked_name) == (source, name):
                return body.replace(original, replacement, 1)
            return body

        with patch.object(transport, "_local", side_effect=mutated):
            self._assert_classification(path, None)

    def test_source_classifies_all_checked_transport_states(self):
        entries = {
            transport._GRID_OWNER: (
                "defer_execution", "deferred_snapshot", "rebind_assignments", "replace_snapshot",
            ),
            transport._DEFERRED_OWNER: ("compile", "rebind", "bind_snapshot", "with_seed", "materialize"),
            transport._BUILDER: (
                "transport_grid", "transport_scenarios", "conditional_transport_scenarios",
                "transport_scenarios_empirical",
            ),
            transport._SCENARIO_OWNER: ("refresh", "refresh_empirical"),
            transport._COMPILED_OWNER: ("refresh", "refresh_empirical"),
        }
        for owner, methods in entries.items():
            for method in methods:
                with self.subTest(method=f"{owner}::{method}"):
                    self._assert_classification(f"{owner}::{method}", "prepared")
        self._assert_classification(transport._GRID_OWNER + "::consume", "consumer")

    def test_ungated_and_current_support_replay_routes_remain_open(self):
        for path in (
            transport._GRID_OWNER + "::estimate",
            transport._GRID_OWNER + "::refresh",
            transport._SCENARIO_OWNER + "::estimate",
            "antecedent::analysis::api::consume_transport_scenarios_artifact",
        ):
            with self.subTest(path=path):
                self._assert_classification(path, None)

    def test_preparation_stops_at_compiled_point_plans(self):
        self._assert_local_mutation_refused(
            transport._DEFERRED_OWNER + "::materialize",
            transport._GRID, "compile_grid",
            "Ok(plan) => Ok(Ok(Arc::new(plan))),",
            "Ok(plan) => { plan.evaluate(ctx)?; Ok(Ok(Arc::new(plan))) },",
        )

    def test_deferred_compilers_must_check_proof_and_admission(self):
        self._assert_local_mutation_refused(
            transport._DEFERRED_OWNER + "::bind_snapshot",
            transport._DEFERRED, "compile_retained",
            "ctx.acquire_admission(0, bytes)", "ctx.acquire_admission(0, 0)",
        )

    def test_consumer_requires_verified_nested_identity_and_numeric_outcome(self):
        path = transport._GRID_OWNER + "::consume"
        self._assert_local_mutation_refused(
            path, transport._GRID, "verify_grid_points",
            "binding.seed != wire.seed", "binding.seed != binding.seed",
        )
        self._assert_local_mutation_refused(
            path, transport._GRID, "verify_grid_points",
            "actual != expected.to_failure()", "actual != actual",
        )

    def test_scenario_refresh_reuses_the_bound_decision_and_query(self):
        self._assert_local_mutation_refused(
            transport._COMPILED_OWNER + "::refresh_empirical",
            transport._ESTIMATE, "refresh_empirical",
            "self.request.clone()", "Assignment::default()",
        )


if __name__ == "__main__":
    unittest.main()
