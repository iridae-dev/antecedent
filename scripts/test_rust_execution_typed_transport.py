"""Regression checks for typed transport's distinct publication and replay boundaries."""

import re
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from _rust_source import lex
from rust_execution_audit import _method_body
from rust_execution_typed_transport import (
    _ADMISSION,
    _FACADE,
    _OWNER,
    _free_item,
    classify_typed_transport,
)
from test_evidence import _match_bracket

ROOT = Path(__file__).resolve().parents[1]


class TypedTransportExecutionTests(TestCase):
    def check(self, name, owner=None, *, mutate=lambda text: text):
        source = (ROOT / _FACADE).read_text(encoding="utf-8")
        syntax = lex(source).kept_skeleton
        # The first definition is the facade entry; a compiled handle may define the same name later.
        head = next(re.finditer(r"\bpub\s+fn\s+" + re.escape(name) + r"\b", syntax))
        opening = syntax.index("{", head.end())
        endpoint = _match_bracket(syntax, opening)
        item = mutate(source[head.start():endpoint + 1])
        signature = SimpleNamespace(name=name, impl_owner=owner)
        definition = SimpleNamespace(source=_FACADE, text=lambda _: item)
        return classify_typed_transport(ROOT, signature, definition, _method_body(item, name))

    def test_interval_uses_its_own_publication_and_no_sibling_receipt(self):
        self.assertEqual(self.check("interval", _OWNER)["disposition"], "computed")
        self.assertIsNone(self.check(
            "interval", _OWNER,
            mutate=lambda text: text.replace("self.inner.mean_contrast_uncertainty", "self.mean_contrast_uncertainty"),
        ))
        self.assertIsNone(self.check(
            "interval", _OWNER,
            mutate=lambda text: text.replace("transport.typed_mechanism_interval", "transport.typed_mechanism_uncertainty"),
        ))

    def test_replay_requires_the_exact_diagnostic_identity(self):
        name = "verify_typed_transport"
        self.assertEqual(self.check(name)["disposition"], "consumer")
        self.assertIsNone(self.check(
            name,
            mutate=lambda text: text.replace("request, ctx, false", "request, ctx, true"),
        ))

        def changed_identity(root, source, method):
            body = _free_item(root, source, method)
            if source == _ADMISSION and method == "identity_of":
                return body.replace(".real(check.p_value)", "")
            return body

        with patch("rust_execution_typed_transport._free_item", changed_identity):
            self.assertIsNone(self.check(name))
