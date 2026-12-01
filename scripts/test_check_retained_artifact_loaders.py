"""The retained-artifact loader scan accepts bound loaders and rejects each unbound form."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import unittest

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
CASES = [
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


def problems_of(src: str) -> list[str]:
    forms = scan.bound_forms(src)
    found = []
    for loader in scan.loaders("x.rs", src):
        want = scan.bound_name(loader)
        if want not in forms or scan.form_problem(loader, forms[want], forms):
            found.append(want)
    return found


class RetainedLoaderScanTest(unittest.TestCase):
    def test_each_case_is_accepted_or_rejected(self):
        for name, src, accepted in CASES:
            with self.subTest(name):
                self.assertEqual(not problems_of(src), accepted, src)

    def test_a_form_that_already_ends_in_expecting_is_named_retained(self):
        self.assertEqual(scan.bound_name("consume_expecting"), "consume_expecting_retained")

    def test_the_repository_scan_runs(self):
        errors, listed = scan.problems()
        self.assertIsInstance(errors, list)
        self.assertTrue(listed)


if __name__ == "__main__":
    unittest.main()
