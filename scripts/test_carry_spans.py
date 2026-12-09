#!/usr/bin/env python3
"""The carry span: its shape, replace-not-append, and the migration of the earlier chains."""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

_assurance_sys.path.extend(
    str(root / directory)
    for here in (_assurance_path(__file__).resolve(),)
    for root in (here.parents[2 if here.parent.name in {"measurement", "verification", "identity"} else 1],)
    for directory in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity")
    if str(root / directory) not in _assurance_sys.path
)


import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import carry_spans as cs
import measurement_judgments as judgments
import verification_records as ledger

A, B, C, D = ("a" * 64, "b" * 64, "c" * 64, "d" * 64)
DIGEST = "v2:" + "e" * 64


def link(kind: str, old: str, new: str) -> dict:
    return {"kind": kind, "from_fingerprint": old, "to_fingerprint": new,
            "reason": "r " + kind, "author": "someone"}


def record(fingerprint: str, chain=None, **extra) -> dict:
    row = {"roles": ["verification"], "commit": "c" * 40, "dirty": False, "fingerprint": fingerprint,
           "recorded_at": "t", "dependency_manifest": "pass:verification:x", "output_digest": DIGEST, **extra}
    if chain is not None:
        row["carry"] = chain
    return row


class ShapeTests(unittest.TestCase):
    def test_a_span_has_the_earn_the_end_the_kind_and_the_reason(self):
        span = cs.make_span("judgment", A, B, "why", "me", from_commit="f", to_commit="t",
                            input_scope="manifest", covers=["z", "a", "z"])
        self.assertEqual(list(span), ["kind", "from_commit", "from_fingerprint", "to_commit", "to_fingerprint",
                                      "reason", "author", "input_scope", "covers"])
        self.assertEqual(span["covers"], ["a", "z"])
        self.assertTrue(cs.valid_span(span))
        self.assertTrue(cs.valid_span(cs.make_span("output_equivalent", A, B, "same", "me")))

    def test_malformed_spans_are_refused(self):
        good = cs.make_span("judgment", A, B, "why", "me", input_scope="manifest", covers=[])
        for bad in (
            [good], {**good, "kind": "chain"}, {**good, "reason": " "}, {**good, "to_fingerprint": "xyz"},
            {**good, "extra": 1}, {**good, "input_scope": "files"}, {**good, "covers": "all"},
            {**good, "owes": "span_judgment"}, {**cs.make_span("output_equivalent", A, B, "s", "me"), "covers": []},
            {k: v for k, v in good.items() if k != "author"},
        ):
            with self.subTest(bad=bad):
                self.assertFalse(cs.valid_span(bad))

    def test_the_span_renders_as_one_inline_table_and_round_trips(self):
        span = cs.make_span("judgment", A, B, 'quote " here', "me", input_scope="manifest", covers=["input_changed:file:a"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger.write_records(root, {"t": record(A, span)})
            self.assertIn("carry = {", (root / ledger.RECORDS).read_text(encoding="utf-8"))
            self.assertEqual(ledger.load_records(root)["t"]["carry"], span)


class ReplaceTests(unittest.TestCase):
    def test_each_rerun_replaces_the_end_of_one_span_from_the_original_earn(self):
        first = record(A)
        second = record(B, digest_carry := ledger.carry_span(first, {"fingerprint": B, "output_digest": DIGEST}, "c2"))
        self.assertEqual((digest_carry["from_fingerprint"], digest_carry["to_fingerprint"]), (A, B))
        third = ledger.carry_span(second, {"fingerprint": C, "output_digest": DIGEST}, "c3")
        self.assertEqual((third["from_fingerprint"], third["to_fingerprint"], third["to_commit"]), (A, C, "c3"))
        self.assertEqual(third["from_commit"], first["commit"])
        self.assertIsNone(ledger.carry_span(first, {"fingerprint": A, "output_digest": DIGEST}, "c2"))
        self.assertIsNone(ledger.carry_span(first, {"fingerprint": B, "output_digest": "v2:" + "f" * 64}, "c2"))
        self.assertIsNone(ledger.carry_span(first, {"fingerprint": B, "output_digest": None}, "c2"))

    def test_a_judgment_after_an_equivalence_starts_at_the_records_own_earn(self):
        equal = cs.make_span("output_equivalent", A, B, "same", "me", to_commit="c" * 40)
        self.assertTrue(ledger.valid_carry(record(B, equal)))
        judged = cs.make_span("judgment", B, C, "why", "me", input_scope="manifest", covers=[])
        self.assertTrue(ledger.valid_carry(record(B, judged)))
        self.assertFalse(ledger.valid_carry(record(B, {**judged, "from_fingerprint": A})))


class MigrationTests(unittest.TestCase):
    def test_a_chain_of_equivalences_collapses_to_one_span_ending_at_the_chains_end(self):
        chain = [link("output_equivalent", A, B), link("output_equivalent", B, C), link("output_equivalent", C, D)]
        outcome, span = cs.migrate_verification(record(D, chain))
        self.assertEqual(outcome, "collapsed")
        self.assertEqual((span["kind"], span["from_fingerprint"], span["to_fingerprint"]),
                         ("output_equivalent", A, D))
        self.assertEqual(span["to_commit"], "c" * 40)
        self.assertTrue(ledger.valid_carry(record(D, span)))

    def test_a_chain_with_judgments_keeps_the_earn_the_last_end_and_every_reason(self):
        chain = [{**link("judgment", A, B), "reason": "first"}, {**link("judgment", B, C), "reason": "second"},
                 {**link("judgment", C, D), "reason": "third", "author": "last"}]
        outcome, span = cs.migrate_verification(record(A, chain), {D: "9" * 40, B: "8" * 40})
        self.assertEqual(outcome, "collapsed")
        self.assertEqual((span["kind"], span["from_fingerprint"], span["to_fingerprint"], span["author"]),
                         ("judgment", A, D, "last"))
        self.assertEqual((span["from_commit"], span["to_commit"]), ("c" * 40, "9" * 40))
        self.assertEqual(span["reason"], "first\nsecond\nthird", "oldest first")
        self.assertNotIn("owes", span)
        self.assertTrue(ledger.valid_carry(record(A, span)))
        self.assertNotIn("to_commit", cs.migrate_verification(record(A, chain))[1], "left out when git has none")

    def test_a_chain_that_ends_in_a_rerun_takes_the_equivalence_kind(self):
        chain = [link("judgment", A, B), link("output_equivalent", B, C)]
        outcome, span = cs.migrate_verification(record(C, chain))
        self.assertEqual((outcome, span["kind"], span["from_fingerprint"], span["to_fingerprint"]),
                         ("collapsed", "output_equivalent", A, C))
        self.assertIn("r judgment\nr output_equivalent", span["reason"])
        self.assertTrue(ledger.valid_carry(record(C, span)))

    def test_nothing_is_owed_by_the_conversion(self):
        for chain in ([link("judgment", A, B)], [link("judgment", A, B), link("judgment", B, C)]):
            outcome, span = cs.migrate_verification(record(A, chain))
            self.assertEqual(outcome, "collapsed")
            self.assertTrue(ledger.valid_carry(record(A, span)))
        row = {"record_id": "r", "measurement_digest": A, "measurement_receipt": B,
               "chain": [link("judgment", C, D), link("judgment", D, A)]}
        outcome, span = cs.migrate_measurement(row, "m" * 40, {A: "7" * 40})
        self.assertEqual(outcome, "collapsed")
        self.assertEqual((span["from_fingerprint"], span["to_fingerprint"], span["from_commit"], span["to_commit"]),
                         (C, A, "m" * 40, "7" * 40))
        self.assertEqual(span["reason"], "r judgment\nr judgment")
        self.assertEqual(cs.migrate_measurement({**row, "carry": span}, None)[0], "untouched")

    def test_the_end_commit_is_the_earliest_commit_that_introduced_the_fingerprint(self):
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def git(*args):
                return subprocess.run(
                    ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                    cwd=root, check=True, capture_output=True, text=True,
                ).stdout.strip()

            git("init", "-q")
            for number, text in enumerate(("x\n", f"x {A}\n", f"y {A} {B}\n")):
                (root / "f.toml").write_text(text, encoding="utf-8")
                git("add", "f.toml")
                git("commit", "-q", "-m", str(number))
            commits = git("log", "--format=%H", "--reverse", "--", "f.toml").splitlines()
            self.assertEqual(cs.introduced_commits(root, "f.toml", {A, B, C}), {A: commits[1], B: commits[2]})

    def test_records_without_a_carry_or_with_a_span_or_a_broken_chain_are_left_alone(self):
        self.assertEqual(cs.migrate_verification(record(A)), ("untouched", None))
        span = cs.make_span("judgment", A, B, "r", "a")
        self.assertEqual(cs.migrate_verification(record(A, span)), ("untouched", None))
        self.assertEqual(cs.migrate_verification(record(C, [link("judgment", A, B)])), ("invalid", None))

    def migrate(self, root: Path, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return cs.migrate_records(root, **kwargs)

    def seed(self, root: Path) -> None:
        text = ledger.HEADER
        self.records = {
            "p::t::plain": record(A),
            "p::t::equal": record(C, [link("output_equivalent", A, B), link("output_equivalent", B, C)]),
            "p::t::judged": record(A, [link("judgment", A, B), link("judgment", B, C)]),
        }
        # Written in the earlier shape: lists of inline tables.
        out = [text]
        for test, row in sorted(self.records.items()):
            out.append(f'\n[[record]]\ntest = "{test}"\nroles = ["verification"]\npassed = true\n'
                       f'commit = "{row["commit"]}"\ndirty = false\nfingerprint = "{row["fingerprint"]}"\n'
                       f'recorded_at = "t"\ndependency_manifest = "{row["dependency_manifest"]}"\n'
                       f'output_digest = "{DIGEST}"\n')
            if "carry" in row:
                terms = ",\n".join("  { " + ", ".join(f'{k} = "{v}"' for k, v in entry.items()) + " }"
                                   for entry in row["carry"])
                out.append(f"carry = [\n{terms},\n]\n")
        (root / ledger.RECORDS).parent.mkdir(parents=True)
        (root / ledger.RECORDS).write_text("".join(out), encoding="utf-8")
        (root / judgments.LEDGER).parent.mkdir(parents=True, exist_ok=True)
        (root / judgments.LEDGER).write_text(
            '[[judgment]]\nrecord_id = "m1"\nmeasurement_digest = "' + A + '"\nmeasurement_receipt = "' + B + '"\n'
            'chain = [\n  { from_fingerprint = "' + C + '", to_fingerprint = "' + D + '", reason = "r", author = "a" },\n'
            '  { from_fingerprint = "' + D + '", to_fingerprint = "' + A + '", reason = "r2", author = "a" },\n]\n',
            encoding="utf-8")

    def test_a_dry_run_counts_each_outcome_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.seed(root)
            before = {p: p.read_text(encoding="utf-8") for p in (root / ledger.RECORDS, root / judgments.LEDGER)}
            counts = self.migrate(root, write=False)
            self.assertEqual(counts["verification"], {"untouched": 1, "collapsed": 2})
            self.assertEqual(counts["measurement"], {"collapsed": 1})
            self.assertEqual({p: p.read_text(encoding="utf-8") for p in before}, before)

    def test_the_written_migration_keeps_every_record_and_leaves_the_new_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.seed(root)
            self.migrate(root, write=True)
            records = ledger.load_records(root)
            self.assertEqual(sorted(records), sorted(self.records))
            self.assertTrue(all(row["passed"] is True and row["output_digest"] == DIGEST for row in records.values()))
            self.assertTrue(all(ledger.valid_carry(row) for row in records.values()))
            self.assertNotIn("carry", records["p::t::plain"])
            self.assertEqual(records["p::t::equal"]["carry"]["kind"], "output_equivalent")
            self.assertEqual(records["p::t::judged"]["carry"]["to_fingerprint"], C)
            loaded, problems = judgments.load(root)
            self.assertEqual(problems, [])
            self.assertEqual(next(iter(loaded.values()))["carry"]["to_fingerprint"], A)
            again = self.migrate(root, write=False)
            self.assertEqual(again["verification"], {"untouched": 3})
            self.assertEqual(again["measurement"], {"untouched": 1})


if __name__ == "__main__":
    unittest.main()
