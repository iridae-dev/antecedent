"""Exact forwarding and arrival ownership regressions."""

from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import rust_execution_recovery_arrival as routes
from gate_compiled_path import Snapshots
from rust_execution_audit import _method_body
from rust_execution_sources import RustExecutionSources

ROOT = Path(__file__).resolve().parents[1]


class RecoveryArrivalExecutionTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RustExecutionSources.from_checkout(ROOT)
        cls.signatures = {fn.audit_key: fn for fn in Snapshots(ROOT).fns}

    def classify(self, path):
        fn = self.signatures[path]
        definition, = self.index.resolve(path)
        body = _method_body(definition.text(ROOT), definition.name)
        return routes.classify_recovery_arrival(ROOT, fn, definition, body)

    def test_exact_public_routes_resolve(self):
        for path, (_, _, _, _, disposition, _) in routes._ENTRIES.items():
            with self.subTest(path=path):
                self.assertEqual(self.classify(path)["disposition"], disposition)

    def test_recovery_decision_requires_verified_witness_before_forwarding(self):
        original = routes._entry_contents

        def changed(definition, root):
            return original(definition, root).replace("verify_chain_witness", "unchecked_witness")

        with patch.object(routes, "_entry_contents", side_effect=changed):
            self.assertIsNone(self.classify(routes._RECOVERY_PREFIX + "decide"))
            self.assertEqual(
                self.classify(routes._RECOVERY_PREFIX + "recover_with_context")["disposition"],
                "forwarded",
            )

    def test_sealed_arrival_requires_completed_digest_before_publication(self):
        original = routes._entry_contents

        def changed(definition, root):
            return original(definition, root).replace("artifact.digest()?", "String::new()")

        with patch.object(routes, "_entry_contents", side_effect=changed):
            self.assertIsNone(self.classify(routes._ARRIVAL_PREFIX + "ArrivalArtifact::produce_with_limits"))
            self.assertEqual(
                self.classify(routes._ARRIVAL_PREFIX + "execute_with_limits")["disposition"],
                "computed",
            )
