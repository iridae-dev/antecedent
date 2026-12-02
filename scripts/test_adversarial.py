"""The adversarial campaign check rejects a broken campaign; a surface run reports its outcome."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import copy
import unittest
from unittest import mock

import adversarial
from _repo import REPO_ROOT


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

    def test_a_surface_run_records_its_cases_and_detections(self):
        mutation = self.campaign["mutations"][0]
        case = mutation["caught_by"][0]
        with mock.patch.object(adversarial, "run_cases", return_value={case: "passed"}), \
                mock.patch.object(adversarial, "_mutate", return_value=("detected", [case])):
            outcome = adversarial.run_surface(self.root, self.campaign, {case}, {mutation["id"]})
        self.assertEqual(outcome, {"cases": [case], "detected_by": {mutation["id"]: [case]}})

    def test_a_surface_run_fails_on_a_failed_case_or_an_undetected_mutation(self):
        mutation = self.campaign["mutations"][0]
        case = mutation["caught_by"][0]
        with mock.patch.object(adversarial, "run_cases", return_value={case: "failed"}):
            self.assertIsNone(adversarial.run_surface(self.root, self.campaign, {case}, set()))
        for verdict in ("undetected", "unexecuted"):
            with self.subTest(verdict), \
                    mock.patch.object(adversarial, "run_cases", return_value={case: "passed"}), \
                    mock.patch.object(adversarial, "_mutate", return_value=(verdict, [])):
                self.assertIsNone(adversarial.run_surface(
                    self.root, self.campaign, {case}, {mutation["id"]}))


if __name__ == "__main__":
    unittest.main()
