"""The API page generator, on a synthetic package tree.

Nothing here reads the real package: every case builds a small tree under a temporary
directory, so the checks do not move when the package changes.
"""
# SPDX-License-Identifier: MIT OR Apache-2.0

from __future__ import annotations

import tempfile
import textwrap
import unittest
from pathlib import Path

import generate_python_api_pages as gen

FILES = {
    "python/antecedent/__init__.py": '''
        """Root."""
        from . import alpha as alpha
        from ._core import Dag, analyze

        __all__ = ["analyze", "Dag", "alpha"]
    ''',
    "python/antecedent/_core.py": '''
        def analyze(data, *, graph: list | None = None):
            """Run an analysis. It does more."""


        class Dag:
            """A graph."""

            def __init__(self, names: list[str], mode: int | None = None):
                pass
    ''',
    "python/antecedent/_impl.py": '''
        from ._deprecation import direct_path_deprecated


        def shown(x: int | None = None, *, y="a|b") -> str:
            """Return something. Then more words follow, e.g. this one."""


        def retired(x):
            """Old entry."""
            direct_path_deprecated("antecedent.alpha.retired", "antecedent.analyze")
            return x


        def conditional(x):
            """Warns only on one branch, so it stays listed."""
            if x:
                direct_path_deprecated("antecedent.alpha.conditional", "antecedent.analyze")


        class Config:
            """A dataclass-like declaration."""

            name: str
            size: int = 3
    ''',
    "python/antecedent/_deprecation.py": """
        def direct_path_deprecated(name, replacement):
            pass
    """,
    "python/antecedent/alpha.py": '''
        """Alpha module. Second sentence."""
        from ._impl import Config, conditional, retired, shown

        __all__ = ["shown", "retired", "conditional", "Config", "bare"]


        def bare():
            pass
    ''',
    "python/antecedent/beta.py": '''
        """Beta module."""
        from ._impl import shown


        def only_here(a, /, b, *rest, c=1, **kw):
            """Documented here."""


        class Thing:
            """A thing."""
    ''',
    "python/antecedent/pkg/__init__.py": '''
        """A package."""
        from .sub import Leaf

        __all__ = ["Leaf"]
    ''',
    "python/antecedent/pkg/sub.py": '''
        """A submodule."""


        class Leaf:
            """A leaf."""
    ''',
    "docs/guide.md": "# A guide\n",
    "docs/python-api.md": "# Index\n\n<!-- generated:python-api-pages:begin -->\n<!-- generated:python-api-pages:end -->\n",
}

PAGES = """
[[page]]
slug = "first"
title = "First"
scope = "the first stage."
modules = ["alpha"]
root = ["analyze", "Dag"]
featured = ["antecedent.analyze", "alpha.shown"]
see_also = ["guide.md"]
allowed_missing = 1

[[page]]
slug = "second"
title = "Second"
scope = "the second stage."
modules = ["beta", "pkg"]
allowed_missing = 0
"""


def _write(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")


def build(root: Path, pages: str = PAGES, intro: str = "An intro.\n") -> None:
    for relative, text in FILES.items():
        _write(root, relative, text)
    config = "scripts/python_api_pages"
    _write(root, f"{config}/pages.toml", pages)
    for slug in ("first", "second"):
        _write(root, f"{config}/{slug}.intro.md", intro)
        _write(root, f"{config}/{slug}.snippet.py", "x = 1\nassert x\n")


class GeneratorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def page(self, slug: str) -> str:
        outputs, _ = gen.generate(self.root)
        return outputs[gen.OUT_DIR / f"{slug}.md"]

    def test_a_name_exported_through_a_private_module_is_resolved(self) -> None:
        build(self.root)
        text = self.page("first")
        self.assertIn("Return something.", text)  # docstring of the private definition
        self.assertIn(
            "<code>(x: int &#124; None = None, *, y='a&#124;b') -&gt; str</code>", text
        )
        # Root names resolve through `from ._core import ...` and link to the root page.
        self.assertIn('href="../../python/antecedent.html#analyze"', text)
        self.assertIn("Run an analysis.", text)
        # Links name the public module, not the private file.
        self.assertIn('href="../../python/antecedent/alpha.html#shown"', text)
        self.assertNotIn("_impl", text)

    def test_a_class_signature_reads_its_constructor_or_its_fields(self) -> None:
        build(self.root)
        text = self.page("first")
        self.assertIn(
            "<code>(names: list[str], mode: int &#124; None = None)</code>", text
        )
        self.assertIn("<code>(name: str, size: int = 3)</code>", text)

    def test_a_module_without_all_lists_what_it_defines_not_what_it_imports(
        self,
    ) -> None:
        build(self.root)
        text = self.page("second")
        self.assertIn("only_here", text)
        self.assertNotIn(">shown<", text)
        self.assertIn("<code>(a, /, b, *rest, c=1, **kw)</code>", text)

    def test_a_package_lists_its_public_submodules_under_it(self) -> None:
        build(self.root)
        text = self.page("second")
        self.assertIn("### `antecedent.pkg`", text)
        self.assertIn("### `antecedent.pkg.sub`", text)

    def test_functions_come_before_classes(self) -> None:
        build(self.root)
        text = self.page("first")
        section = text[text.index("### `antecedent.alpha`") :]
        self.assertLess(section.index("#shown"), section.index("#Config"))

    def test_a_deprecated_entry_never_appears_and_a_conditional_one_does(self) -> None:
        build(self.root)
        outputs, stats = gen.generate(self.root)
        text = outputs[gen.OUT_DIR / "first.md"]
        self.assertNotIn("retired", text)
        self.assertIn("#conditional", text)
        self.assertEqual(stats["excluded"], ["alpha.retired"])

    def test_a_missing_docstring_over_the_budget_fails(self) -> None:
        build(self.root, PAGES.replace("allowed_missing = 1", "allowed_missing = 0"))
        with self.assertRaisesRegex(gen.GenerationError, r"alpha\.bare"):
            gen.generate(self.root)

    def test_a_missing_docstring_within_the_budget_passes(self) -> None:
        build(self.root)
        _, stats = gen.generate(self.root)
        self.assertEqual(stats["pages"]["first"]["missing"], ["alpha.bare"])

    def test_a_public_module_on_no_page_is_an_error(self) -> None:
        build(
            self.root, PAGES.replace('modules = ["beta", "pkg"]', 'modules = ["beta"]')
        )
        with self.assertRaisesRegex(gen.GenerationError, "on no page: pkg"):
            gen.generate(self.root)

    def test_a_module_on_two_pages_is_an_error(self) -> None:
        build(self.root, PAGES.replace('["beta", "pkg"]', '["beta", "pkg", "alpha"]'))
        with self.assertRaisesRegex(gen.GenerationError, "both `first` and `second`"):
            gen.generate(self.root)

    def test_a_listed_module_that_does_not_exist_is_an_error(self) -> None:
        build(self.root, PAGES.replace('["beta", "pkg"]', '["beta", "pkg", "ghost"]'))
        with self.assertRaisesRegex(gen.GenerationError, "ghost"):
            gen.generate(self.root)

    def test_a_root_name_on_no_page_is_an_error(self) -> None:
        build(
            self.root, PAGES.replace('root = ["analyze", "Dag"]', 'root = ["analyze"]')
        )
        with self.assertRaisesRegex(gen.GenerationError, "root names on no page: Dag"):
            gen.generate(self.root)

    def test_an_unresolvable_export_is_an_error_never_skipped(self) -> None:
        build(self.root)
        _write(
            self.root,
            "python/antecedent/beta.py",
            '"""Beta."""\nfrom ._impl import nothing_here\n__all__ = ["nothing_here"]\n',
        )
        with self.assertRaisesRegex(gen.GenerationError, "nothing_here"):
            gen.generate(self.root)

    def test_a_name_imported_from_outside_the_package_is_an_error(self) -> None:
        build(self.root)
        _write(
            self.root,
            "python/antecedent/beta.py",
            '"""Beta."""\nfrom dataclasses import replace\n__all__ = ["replace"]\n',
        )
        with self.assertRaisesRegex(gen.GenerationError, "outside the package"):
            gen.generate(self.root)

    def test_an_omitted_name_must_exist(self) -> None:
        build(
            self.root,
            PAGES.replace(
                'modules = ["alpha"]', 'modules = ["alpha"]\nomit = ["alpha.ghost"]'
            ),
        )
        with self.assertRaisesRegex(gen.GenerationError, "alpha.ghost"):
            gen.generate(self.root)

    def test_a_featured_name_must_be_on_the_page(self) -> None:
        build(self.root, PAGES.replace('"alpha.shown"', '"alpha.nope"'))
        with self.assertRaisesRegex(gen.GenerationError, "alpha.nope"):
            gen.generate(self.root)

    def test_an_introduction_or_snippet_naming_a_deprecated_entry_is_refused(
        self,
    ) -> None:
        build(self.root, intro="Call `alpha.retired` first.\n")
        with self.assertRaisesRegex(
            gen.GenerationError, "introduction names the deprecated"
        ):
            gen.generate(self.root)
        build(self.root)
        _write(
            self.root,
            "scripts/python_api_pages/first.snippet.py",
            "from antecedent.alpha import retired\nretired(1)\n",
        )
        with self.assertRaisesRegex(
            gen.GenerationError, "snippet names the deprecated"
        ):
            gen.generate(self.root)

    def test_an_overloaded_function_takes_the_implementation_and_its_docstring(
        self,
    ) -> None:
        build(self.root)
        _write(
            self.root,
            "python/antecedent/beta.py",
            '''
            """Beta."""
            from typing import overload


            @overload
            def pick(x: int) -> int: ...
            @overload
            def pick(x: str) -> str: ...
            def pick(x):
                """Pick by type."""
            ''',
        )
        text = self.page("second")
        self.assertIn("Pick by type.", text)
        self.assertEqual(text.count("#pick"), 1)

    def test_pipes_never_reach_a_table_row_unescaped(self) -> None:
        build(self.root)
        for line in self.page("first").splitlines():
            if line.startswith("| <a "):
                self.assertEqual(line.count("|"), 4, line)

    def test_the_snippet_is_wrapped_for_the_documentation_runner(self) -> None:
        build(self.root)
        text = self.page("first")
        self.assertIn("<!-- exec: api-first -->\n```python\nx = 1\nassert x\n```", text)

    def test_the_hub_block_lists_the_pages_in_order(self) -> None:
        build(self.root)
        outputs, _ = gen.generate(self.root)
        hub = outputs[gen.HUB]
        self.assertIn("- [First](api/first.md): the first stage.", hub)
        self.assertLess(hub.index("api/first.md"), hub.index("api/second.md"))

    def test_see_also_titles_come_from_the_guide(self) -> None:
        build(self.root)
        self.assertIn("- [A guide](../guide.md)", self.page("first"))

    def test_check_reports_a_stale_page_and_a_written_tree_is_current(self) -> None:
        build(self.root)
        outputs, _ = gen.generate(self.root)
        self.assertTrue(gen.stale_outputs(self.root, outputs))
        for relative, text in outputs.items():
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        self.assertEqual(gen.stale_outputs(self.root, outputs), [])
        (self.root / gen.OUT_DIR / "first.md").write_text("old\n", encoding="utf-8")
        self.assertTrue(
            any("first.md" in s for s in gen.stale_outputs(self.root, outputs))
        )
        (self.root / gen.OUT_DIR / "stray.md").write_text("x\n", encoding="utf-8")
        self.assertTrue(
            any("stray.md" in s for s in gen.stale_outputs(self.root, outputs))
        )


class PurposeTests(unittest.TestCase):
    def test_the_first_sentence_is_taken_and_roles_are_plain(self) -> None:
        doc = "Return :class:`antecedent.X` for the ``y`` column. Longer text."
        self.assertEqual(
            gen.purpose_of(doc), "Return `antecedent.X` for the `y` column."
        )

    def test_abbreviations_do_not_end_a_sentence(self) -> None:
        self.assertEqual(
            gen.purpose_of("Pick one, e.g. the first. Then go on."),
            "Pick one, e.g. the first.",
        )

    def test_a_long_first_sentence_is_cut_at_a_word(self) -> None:
        text = gen.purpose_of("word " * 80)
        self.assertLessEqual(len(text), gen.PURPOSE_LIMIT + 3)
        self.assertTrue(text.endswith("..."))

    def test_a_bracket_followed_by_a_parenthesis_cannot_become_a_link(self) -> None:
        self.assertNotIn("](", gen.markdown_cell("sum parents[p](z) * p"))
        self.assertNotIn("](", gen.code_cell("f(x)[i](j)"))

    def test_cells_escape_pipes_and_keep_code_spans(self) -> None:
        self.assertEqual(
            gen.markdown_cell("a | b and `x | y` <z>"),
            "a &#124; b and <code>x &#124; y</code> &lt;z&gt;",
        )


if __name__ == "__main__":
    unittest.main()
