"""The flagship proof must reopen when its ownership or prerequisites change."""

from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from gate_compiled_path import Snapshots
from rust_execution_audit import _method_body
from rust_execution_sources import RustExecutionSources
import rust_execution_flagship as flagship

ROOT = Path(__file__).resolve().parents[1]


class FlagshipExecutionTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RustExecutionSources.from_checkout(ROOT)
        cls.signatures = {fn.audit_key: fn for fn in Snapshots(ROOT).fns}

    def classify(self, method):
        path = f"{flagship._OWNER}::{method}"
        fn = self.signatures[path]
        definition, = self.index.resolve(path)
        body = _method_body(definition.text(ROOT), definition.name)
        return flagship.classify_flagship(ROOT, fn, definition, body)

    def test_exact_public_routes_resolve(self):
        for method in flagship._ENTRIES:
            with self.subTest(method=method):
                self.assertEqual(self.classify(method)["disposition"], "computed")

    def test_utility_cannot_borrow_the_prior_unit(self):
        original = flagship._entry_contents

        def replaced(definition, root):
            return original(definition, root).replace(
                "composition.flagship_utility_update", "composition.flagship_prior_update"
            )

        with patch.object(flagship, "_entry_contents", side_effect=replaced):
            self.assertIsNone(self.classify("utility_only"))
            self.assertEqual(self.classify("prior_change")["disposition"], "computed")

    def test_updates_require_authority_rebinding(self):
        original = flagship._item_contents

        def replaced(root, source, owner, name):
            body = original(root, source, owner, name)
            return body.replace("self.authority.rebind", "self.authority.validate") if name == "install" else body

        with patch.object(flagship, "_item_contents", side_effect=replaced):
            for method in ("utility_only", "prior_change", "period_change"):
                with self.subTest(method=method):
                    self.assertIsNone(self.classify(method))
            self.assertEqual(self.classify("execute_with_policy")["disposition"], "computed")
