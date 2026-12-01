"""The adversarial campaign check rejects a broken campaign and a broken receipt."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import copy
import json
import unittest
from unittest import mock

import adversarial
from _repo import REPO_ROOT


class FakeChecker:
    def __init__(self, receipt):
        self.receipt = receipt

    def load(self, ref):
        return self.receipt


class AdversarialCheckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = REPO_ROOT
        cls.campaign = adversarial.load(cls.root)

    def test_the_committed_campaign_is_declared_correctly(self):
        self.assertEqual(adversarial.errors(self.root), [])

    def test_a_broken_campaign_fails(self):
        def kind(c):
            c["cases"][0]["kind"] = "decorative"

        def runner(c):
            c["cases"][0]["runner"] = "no_such_runner"

        def test(c):
            c["cases"][0]["test"] = "no_such_test_anywhere"

        def duplicate(c):
            c["cases"].append(copy.deepcopy(c["cases"][0]))

        def no_mutations(c):
            c["mutations"] = []

        def absent_text(c):
            c["mutations"][0]["old"] = "text that is not in the file at all"

        def unknown_catcher(c):
            c["mutations"][0]["caught_by"] = ["no.such.case"]

        def no_catcher(c):
            c["mutations"][0]["caught_by"] = []

        def no_negative(c):
            c["cases"] = [case for case in c["cases"] if case["kind"] != "invalid"]

        for edit in (kind, runner, test, duplicate, no_mutations, absent_text, unknown_catcher,
                     no_catcher, no_negative):
            with self.subTest(edit.__name__):
                broken = copy.deepcopy(self.campaign)
                edit(broken)
                self.assertTrue(adversarial.validate(self.root, broken))

    def receipt(self, execution):
        return {"formal_execution": {"campaign": execution}}

    def owed_with(self, receipt):
        with mock.patch.object(adversarial.formal_receipts, "owed", return_value={}), \
                mock.patch.object(adversarial.formal_receipts.evidence, "Checker",
                                  return_value=FakeChecker(receipt)):
            return adversarial.receipt_owed(self.root)

    def faithful(self):
        return {"cases": sorted(c["id"] for c in self.campaign["cases"]),
                "detected_by": {m["id"]: [m["caught_by"][0]] for m in self.campaign["mutations"]}}

    def test_a_faithful_receipt_owes_nothing(self):
        self.assertEqual(self.owed_with(self.receipt(json.dumps(self.faithful()))), {})

    def test_a_broken_receipt_is_owed(self):
        def drop_case(e):
            e["cases"].pop()

        def drop_mutation(e):
            e["detected_by"].pop(next(iter(e["detected_by"])))

        def undetected(e):
            e["detected_by"][next(iter(e["detected_by"]))] = []

        def foreign_catcher(e):
            e["detected_by"][next(iter(e["detected_by"]))] = ["no.such.case"]

        for edit in (drop_case, drop_mutation, undetected, foreign_catcher):
            with self.subTest(edit.__name__):
                execution = self.faithful()
                edit(execution)
                self.assertTrue(self.owed_with(self.receipt(json.dumps(execution))))
        for name, execution in (("not json", "{"), ("not an object", "[]"), ("absent", None)):
            with self.subTest(name):
                self.assertTrue(self.owed_with(self.receipt(execution)))

    def test_a_missing_receipt_is_owed(self):
        with mock.patch.object(adversarial.formal_receipts, "owed",
                               return_value={"adversarial_campaign": ["manifest_owed:no pass"]}):
            self.assertTrue(adversarial.receipt_owed(self.root))


if __name__ == "__main__":
    unittest.main()
