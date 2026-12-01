"""Exercise source witnesses for prior admission and pre-fit resolution."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from rust_execution_prior_resolution import _ALPHA, _BUILDER, _ENTRIES
from rust_execution_prior_resolution import classify_prior_resolution
from test_evidence import rust_items

ROOT = Path(__file__).resolve().parents[1]


class PriorResolutionBoundaryTests(unittest.TestCase):
    def witnesses(self, key, *, root=ROOT, change=lambda text: text):
        source, owner, name = key
        contents = (ROOT / source).read_text(encoding="utf-8")
        _, items = rust_items(ROOT / source)
        signature = SimpleNamespace(impl_owner=owner, name=name)
        witnesses = []
        for item in items:
            if item.kind != "fn" or item.name != name:
                continue
            span = contents[item.start:item.body[1]]
            definition = SimpleNamespace(source=source, text=lambda _: change(span))
            witness = classify_prior_resolution(root, signature, definition, span)
            if witness is not None:
                witnesses.append(witness)
        return witnesses

    def test_only_the_standalone_selection_publishes_intervals(self):
        for key, (_, _, disposition, _) in _ENTRIES.items():
            with self.subTest(entry=key):
                self.assertEqual(
                    [witness["disposition"] for witness in self.witnesses(key)],
                    [disposition],
                )

    def test_builder_cannot_use_the_standalone_alpha_publisher(self):
        key = (_ALPHA, "antecedent::OutcomePriorSelection", "resolve")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for source, *_ in _ENTRIES[key][1]:
                destination = root / source
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text((ROOT / source).read_text(encoding="utf-8"), encoding="utf-8")
            self.assertEqual(len(self.witnesses(key, root=root)), 1)
            builder = root / _BUILDER
            text = builder.read_text(encoding="utf-8").replace(
                "selection.resolve_for_fit(table, query.outcome)",
                "selection.resolve(table, query.outcome)",
            )
            builder.write_text(text, encoding="utf-8")
            self.assertEqual(self.witnesses(key, root=root), [])

    def test_admitted_publisher_must_report_the_actual_interval_method(self):
        key = (_ALPHA, "antecedent::OutcomePriorSelection", "resolve")
        self.assertEqual(self.witnesses(key, change=lambda text: text.replace(
            '"alpha_selected_bias_aware"', '"alpha_selected_uniform"',
        )), [])


if __name__ == "__main__":
    unittest.main()
