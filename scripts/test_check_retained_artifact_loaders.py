"""The retained-artifact loader scan accepts bound loaders and rejects each unbound form."""


import unittest
from unittest.mock import patch

import _paths  # noqa: F401
import check_retained_artifact_loaders as scan

GOOD = (
    "impl A {\n    pub fn decode(bytes: &[u8]) -> Result<Self, IoError> { todo!() }\n"
    "    pub fn decode_expecting(bytes: &[u8], retained: &RetainedArtifactIdentity)"
    " -> Result<Self, IoError> {\n        load_expecting(bytes, retained, Self::decode)\n    }\n}\n"
)
MISSING = "pub fn consume(bytes: &[u8]) -> Result<X, IoError> { todo!() }\n"
LATE = (
    "pub fn consume(bytes: &[u8]) -> Result<X, E> { todo!() }\n"
    "pub fn consume_expecting(bytes: &[u8], retained: &RetainedArtifactIdentity) -> Result<X, E> {\n"
    "    let out = consume(bytes);\n    bind_retained_artifact(bytes, retained).map_err(E::from)?;\n    out\n}\n"
)
STREAMED = (
    "pub fn consume<R: Read>(r: R) -> Result<X, IoError> { todo!() }\n"
    "pub fn consume_expecting<R: Read>(r: R, retained: &RetainedArtifactIdentity)"
    " -> Result<X, IoError> {\n"
    "    let (out, digest) = read_bounded_hashed_input(r)?;\n"
    "    bind_retained_digest(digest, retained)?;\n    Ok(out)\n}\n"
)
UNBOUND = (
    "pub fn consume(bytes: &[u8]) -> Result<X, E> { todo!() }\n"
    "pub fn consume_expecting(bytes: &[u8], retained: &RetainedArtifactIdentity) -> Result<X, E> {\n"
    "    consume(bytes)\n}\n"
)
HIDDEN = "#[doc(hidden)]\npub fn decode_parts(bytes: &[u8]) -> Result<X, E> { todo!() }\n"
NESTED = (
    "pub fn decode_with(bytes: &[u8], supply: &dyn Fn(&R) -> Option<C>) -> Result<X, E> { todo!() }\n"
    "pub fn decode_with_expecting(bytes: &[u8], supply: &dyn Fn(&R) -> Option<C>,"
    " retained: &RetainedArtifactIdentity) -> Result<X, E> {\n    decode_with(bytes, supply)\n}\n"
)
CONTEXT_LOADER = (
    "pub fn consume_within(bytes: &[u8], ctx: &ExecutionContext) -> Result<X, E> { todo!() }\n"
)
CONTEXT_BOUND = (
    "pub fn consume_expecting_within(bytes: &[u8], retained: &RetainedArtifactIdentity,"
    " ctx: &ExecutionContext) -> Result<X, E> {\n"
    "    load_expecting(bytes, retained, |bytes| consume_within(bytes, ctx))\n}\n"
)
CONTEXT_BOUND_IN = CONTEXT_BOUND.replace("consume_expecting_within", "consume_expecting_in").replace(
    "consume_within(bytes, ctx)", "consume_in(bytes, ctx)"
)
CONTEXT_LIMITS_BOUND = (
    "pub fn consume_within_expecting(bytes: &[u8], limits: &L, retained: &RetainedArtifactIdentity)"
    " -> Result<X, E> {\n    load_expecting(bytes, retained, |bytes| consume_within(bytes, limits))\n}\n"
)
CASES = [
    ("a context loader with an expecting_within form", CONTEXT_LOADER + CONTEXT_BOUND, True),
    ("a context loader without any bound form", CONTEXT_LOADER, False),
    ("a context loader whose bound form is only the bound form itself", CONTEXT_BOUND, True),
    ("an _in loader with an expecting_in form",
     CONTEXT_LOADER.replace("consume_within", "consume_in") + CONTEXT_BOUND_IN, True),
    ("an _in loader without any bound form", CONTEXT_LOADER.replace("consume_within", "consume_in"), False),
    ("a context loader whose expecting_within form never binds",
     CONTEXT_LOADER + CONTEXT_BOUND.replace(
         "load_expecting(bytes, retained, |bytes| consume_within(bytes, ctx))", "consume_within(bytes, ctx)"),
     False),
    ("a limits loader with a within_expecting form", CONTEXT_LOADER + CONTEXT_LIMITS_BOUND, True),
    ("a context form of an exempt helper",
     "pub fn inspect_within(bytes: &[u8], ctx: &C) -> Result<X, E> { todo!() }\n"
     "pub fn inspect_in(bytes: &[u8], ctx: &C) -> Result<X, E> { todo!() }\n", True),
    ("a bound loader", GOOD, True),
    ("a loader without a bound form", MISSING, False),
    ("a bound form that binds after reading", LATE, False),
    ("a bound form that never binds", UNBOUND, False),
    ("a hidden loader", HIDDEN, True),
    ("a nested callback loader without its own binding", NESTED, False),
    ("a streamed loader binding the computed digest", STREAMED, True),
    ("a binding in a comment",
     UNBOUND.replace("    consume(bytes)", "    // bind_retained_artifact(bytes, retained)?;\n    consume(bytes)"), False),
    ("binding a different decoder",
     LATE.replace("let out = consume(bytes);", "let out = another_decoder(bytes);"), False),
    ("a binding behind a false branch",
     UNBOUND.replace("    consume(bytes)",
                     "    if false { bind_retained_artifact(bytes, retained)?; }\n    consume(bytes)"), False),
    ("a discarded binding result",
     UNBOUND.replace("    consume(bytes)", "    let _ = bind_retained_artifact(bytes, retained);\n    consume(bytes)"),
     False),
    ("delegation to an unbound form", UNBOUND.replace("    consume(bytes)", "    unverified_expecting(bytes, retained)"),
     False),
    ("delegation to an unrelated loader",
     UNBOUND.replace("    consume(bytes)", "    Unverified::load_expecting(bytes, retained, consume)"), False),
]


def problems_of(src: str, rel: str = "x.rs") -> list[str]:
    forms = scan.bound_forms(src)
    found = []
    for loader in scan.loaders(rel, src):
        candidates = scan.bound_candidates(loader)
        want = next((name for name in candidates if name in forms), candidates[0])
        if want not in forms or scan.form_problem(loader, forms[want], forms):
            found.append(want)
    return found


class RetainedLoaderScanTest(unittest.TestCase):
    def test_each_case_is_accepted_or_rejected(self):
        exempt = {("x.rs", "inspect_within"): "header probe", ("x.rs", "inspect"): "header probe"}
        with patch.dict(scan.EXEMPT, exempt):
            for name, src, accepted in CASES:
                with self.subTest(name):
                    self.assertEqual(not problems_of(src), accepted, src)

    def test_an_exemption_applies_only_to_its_own_file(self):
        src = "pub fn inspect_within(bytes: &[u8], ctx: &C) -> Result<X, E> { todo!() }\n"
        with patch.dict(scan.EXEMPT, {("x.rs", "inspect_within"): "header probe"}):
            self.assertEqual(problems_of(src, "x.rs"), [])
            self.assertNotEqual(problems_of(src, "y.rs"), [])

    def test_a_form_that_already_ends_in_expecting_is_named_retained(self):
        self.assertEqual(scan.bound_name("consume_expecting"), "consume_expecting_retained")

    def test_context_forms_are_bound_by_expecting_before_the_suffix(self):
        self.assertEqual(
            scan.bound_candidates("from_bytes_in"), ["from_bytes_expecting_in", "from_bytes_in_expecting"]
        )
        self.assertEqual(scan.bound_candidates("consume_expecting"), ["consume_expecting_retained"])

    def test_retained_forwarding_mutations(self):
        for rel, loader, destination, before, after in [
            ("antecedent-io-core/src/compiled_study.rs", "open", "open_expecting", "bytes, retained", "bytes, other"),
            ("antecedent-io-core/src/compiled_study.rs", "open", "open_expecting_with_source", "&artifact, retained", "&artifact, other"),
            ("antecedent/src/analysis/declared_law.rs", "load_distribution", "load_distribution_expecting", "bytes, retained", "bytes, other"),
            ("antecedent/src/analysis/predictive_assessment.rs", "bind_scope_record", "bind_scope_record_expecting", "bytes, retained", "bytes, other"),
            ("antecedent-io/src/predictive_assessment_artifact.rs", "bind_scope_record", "bind_scope_record_expecting", "bytes, retained", "bytes, other"),
        ]:
            with self.subTest(destination=destination, rel=rel):
                rel = "crates/" + rel
                forms = scan.bound_forms((scan.ROOT / rel).read_text(encoding="utf-8"))
                main = forms[loader + "_expecting"]
                self.assertIsNone(scan.form_problem(loader, main, forms, rel))
                self.assertIn(before, forms[destination][0])
                forms[destination][0] = forms[destination][0].replace(before, after)
                self.assertIsNotNone(scan.form_problem(loader, main, forms, rel))

    def test_the_repository_scan_runs(self):
        errors, listed = scan.problems()
        self.assertEqual(errors, [])
        self.assertTrue(listed)


if __name__ == "__main__":
    unittest.main()
