#!/usr/bin/env python3
"""The citation resolver accepts exact executing tests and rejects every broken citation."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from _repo import ensure_scripts_on_path

ensure_scripts_on_path()
import gate_citations  # noqa: E402

FILES = {
    "Cargo.toml": '[workspace]\nresolver = "2"\nmembers = ["crates/selftest"]\n',
    "crates/selftest/Cargo.toml": (
        '[package]\nname = "selftest"\nversion = "0.0.0"\nedition = "2021"\npublish = false\n'
    ),
    "crates/selftest/src/lib.rs": (
        "pub mod inner;\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn lib_passes() {}\n}\n"
    ),
    "crates/selftest/src/inner.rs": "#[cfg(test)]\nmod tests {\n    #[test]\n    fn lib_passes() {}\n}\n",
    "crates/selftest/tests/it.rs": (
        "#[test]\nfn it_passes() {}\n\n#[test]\n#[ignore]\nfn it_is_ignored() {}\n"
    ),
    "python/tests/test_selftest.py": "def test_passes():\n    pass\n",
}


def row(cid: str, test: str | None = None, assertion: str | None = None, **extra) -> dict:
    out = {"id": cid, **extra}
    if test is not None:
        out["evidence_test"] = test
    if assertion is not None:
        out["evidence_assertion"] = assertion
    return out


class ResolveRows(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        for rel, text in FILES.items():
            (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.root / rel).write_text(text, encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def resolve(self, rows: list[dict], **kw) -> list[str]:
        with contextlib.redirect_stdout(io.StringIO()):
            return gate_citations.resolve_rows(self.root, rows, "selftest", **kw)

    def test_exact_executing_tests_resolve(self):
        rows = [
            row("good.lib", "crates/selftest/src/lib.rs", "lib_passes"),
            row("good.inner", "crates/selftest/src/inner.rs", "lib_passes"),
            row("good.it", "crates/selftest/tests/it.rs", "it_passes"),
            row("good.py", "python/tests/test_selftest.py", "test_passes"),
            row("closed.route", status="closed"),
        ]
        self.assertEqual(self.resolve(rows), [])

    def test_each_broken_citation_fails_alone(self):
        cases = {
            "missing.assertion": row("missing.assertion", "crates/selftest/tests/it.rs", "no_such_test"),
            "filter.unsupported": row(
                "filter.unsupported", "crates/selftest/tests/it.rs", "it_passes", composition_filter="it_"
            ),
            "missing.py": row("missing.py", "python/tests/test_selftest.py", "test_absent"),
            "no.evidence": row("no.evidence"),
            "python.outside": row("python.outside", "scripts/test_x.py", "test_passes"),
            "unknown.layout": row("unknown.layout", "src/lib.rs", "lib_passes"),
            "ignored.it": row("ignored.it", "crates/selftest/tests/it.rs", "it_is_ignored"),
        }
        for cid, case in cases.items():
            with self.subTest(cid=cid):
                found = self.resolve([case])
                self.assertTrue(found, f"{cid} passed")
                self.assertTrue(all(cid in problem for problem in found), found)

    def test_an_empty_group_fails(self):
        self.assertEqual(self.resolve([]), ["selftest: no cited rows"])

    def test_only_a_verification_role_may_cite_an_isolated_test(self):
        truth = row("cap.case.truth", "crates/selftest/tests/it.rs", "it_is_ignored")
        positive = row("cap.case.positive", "crates/selftest/tests/it.rs", "it_is_ignored")
        self.assertEqual(self.resolve([truth], verification_roles=True), [])
        self.assertTrue(self.resolve([positive], verification_roles=True))
        self.assertTrue(self.resolve([truth]))


class Arguments(unittest.TestCase):
    def test_shards_are_eighths(self):
        self.assertEqual(gate_citations.parse_shard("3/8"), "3")
        for bad in ("8/8", "3/4", "x/8", "3"):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                gate_citations.parse_shard(bad)

    def test_receipts_and_shards_need_the_cargo_listing(self):
        for argv in (["--shard", "1/8"], ["--release-receipts", "x"], ["--bogus"]):
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                gate_citations.main(argv)


if __name__ == "__main__":
    unittest.main()
