"""Assurance records and their single check reject deliberately broken inputs."""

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

import formal_receipts
import proofs
from _repo import REPO_ROOT, load_toml


class ProofRecordsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = REPO_ROOT
        cls.data = proofs.load_records(cls.root / proofs.RECORDS)
        cls.toolchain = load_toml(cls.root / proofs.TOOLCHAIN)

    def test_the_committed_records_are_well_formed(self):
        self.assertEqual(proofs.validate(self.root, self.data, self.toolchain), [])

    def test_a_result_block_is_not_read(self):
        committed = load_toml(self.root / proofs.RECORDS)
        self.assertTrue(any("result" in record for record in committed["records"]))
        self.assertFalse(any("result" in record for record in self.data["records"]))

    def test_a_record_carries_no_result(self):
        self.assertNotIn("result", proofs.RECORD_KEYS)
        broken = copy.deepcopy(self.data)
        broken["records"][0]["result"] = {"inputs_digest": "0" * 64, "checked_commit": "0" * 40}
        self.assertTrue(proofs.validate(self.root, broken, self.toolchain))

    def test_broken_declarations_are_rejected(self):
        mutations = {
            "unknown check kind": lambda r: r["checks"][0].update(kind="verified"),
            "theorem not declared": lambda r: r["checks"][0]["theorems"].append("Antecedent.Missing.no_such"),
            "no operations": lambda r: r.update(operations=[]),
            "nothing trusted": lambda r: r.update(trusted=[]),
            "no checks": lambda r: r.update(checks=[]),
            "a file that does not exist": lambda r: r["checks"][0].update(files=["assurance/proofs/Antecedent/NoSuch.lean"]),
        }
        for name, mutate in mutations.items():
            with self.subTest(name):
                broken = copy.deepcopy(self.data)
                mutate(broken["records"][0])
                self.assertTrue(proofs.validate(self.root, broken, self.toolchain))

    def test_a_pin_that_disagrees_is_rejected(self):
        broken = copy.deepcopy(self.toolchain)
        broken["lean"] = "leanprover/lean4:v0.0.0"
        self.assertTrue(proofs.validate(self.root, self.data, broken))

    def test_owed_receipts_are_reported_with_the_command_that_earns_them(self):
        lines = proofs.owed_report({"a.record": ["manifest_owed:no pass"], "b.record": ["x"] * 5}, 4,
                                   "python3 assurance/proofs.py run")
        self.assertIn("2 of 4 owe a receipt", lines[0])
        self.assertIn("python3 assurance/proofs.py run", lines[0])
        self.assertTrue(any("owed a.record" in line for line in lines))
        self.assertTrue(any("2 more" in line for line in lines))
        self.assertEqual(proofs.owed_report({}, 4, "run"), [])

    def test_a_record_without_a_receipt_is_owed(self):
        owing = formal_receipts.owed(self.root, [{"id": "no.such.record", "checks": [{"kind": "machine_checked_proof"}]}])
        self.assertIn("no.such.record", owing)


if __name__ == "__main__":
    unittest.main()
