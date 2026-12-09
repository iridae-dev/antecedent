"""Ensure exact counterfactual transport cannot borrow live or retained authority."""

import re
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from _rust_source import lex
from rust_execution_audit import _method_body
from rust_execution_counterfactual_transport import (
    _ARTIFACT,
    _FACADE,
    _PREPARED,
    _free_item,
    classify_counterfactual_transport,
)
from test_evidence import _match_bracket

ROOT = Path(__file__).resolve().parents[1]


class CounterfactualTransportExecutionTests(TestCase):
    def check(self, name, owner=None, *, mutate=lambda text: text):
        source = (ROOT / _FACADE).read_text(encoding="utf-8")
        syntax = lex(source).kept_skeleton
        [head] = re.finditer(r"\bpub\s+fn\s+" + re.escape(name) + r"\b", syntax)
        opening = syntax.index("{", head.end())
        endpoint = _match_bracket(syntax, opening)
        item = mutate(source[head.start():endpoint + 1])
        signature = SimpleNamespace(name=name, impl_owner=owner)
        definition = SimpleNamespace(source=_FACADE, text=lambda _: item)
        return classify_counterfactual_transport(ROOT, signature, definition, _method_body(item, name))

    def test_refresh_publishes_only_the_complete_retained_handle(self):
        self.assertEqual(self.check("refresh", _PREPARED)["disposition"], "computed")
        self.assertIsNone(self.check(
            "refresh", _PREPARED,
            mutate=lambda text: text.replace("self.evaluate_retained(&evidence, &scoped)", "self.evaluate(&evidence, &scoped)"),
        ))
        self.assertEqual(self.check("estimate", _PREPARED)["disposition"], "consumer")

    def test_replay_requires_result_and_obstruction_verification(self):
        name = "consume_counterfactual_transport_artifact"
        self.assertEqual(self.check(name)["disposition"], "consumer")

        for delegate, check in (
            ("consume_identified", "first_difference(result, &replayed)"),
            ("consume_obstructed", "check.first_value == check.second_value"),
        ):
            def changed_replay(root, source, method, check=check, delegate=delegate):
                body = _free_item(root, source, method)
                if source == _ARTIFACT and method == delegate:
                    return body.replace(check, "false")
                return body

            with self.subTest(delegate=delegate), patch(
                "rust_execution_counterfactual_transport._free_item", changed_replay,
            ):
                self.assertIsNone(self.check(name))
