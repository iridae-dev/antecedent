"""The site inventories reject deliberately broken inventories."""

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

import site_inventory as sites
from _repo import REPO_ROOT
from formal_index import Index

COMMON = [
    ("missing item", lambda s: s.update(item="fn:no_such_function#0")),
    ("missing file", lambda s: s.update(file="crates/no_such_crate/src/lib.rs")),
    ("unknown case", lambda s: s["checks"].append("adversarial:no.such.case")),
    ("unknown harness", lambda s: s["checks"].append("kani:no_such_harness")),
    ("unknown record", lambda s: s["checks"].append("assurance:no.such.record")),
    ("unknown unit test", lambda s: s["checks"].append(f"unit:{s['file']}::no_such_test")),
    ("unknown check kind", lambda s: s["checks"].append("lean:Antecedent.Standing.relay_le")),
    ("checked without checks", lambda s: s.update(checks=[])),
    ("listed with checks", lambda s: s.update(status="listed")),
    ("listed without a reason", lambda s: (s.update(status="listed", checks=[]), s.pop("reason", None))),
    ("listed with a reason and checks", lambda s: s.update(status="listed", reason="none possible")),
    ("a missing field", lambda s: s.pop("released")),
    ("an unexpected field", lambda s: s.update(prestige=1)),
]
SPECIFIC = {
    "identity": [
        ("bad class", lambda s: s["collections"][0].update({"class": "bag"})),
        ("no collections", lambda s: s.update(collections=[])),
        ("a collection with a missing field", lambda s: s["collections"][0].pop("concern")),
        ("an aeneas check", lambda s: s["checks"].append("aeneas:AntecedentRust.Standing.no_such_spec")),
    ],
    "standing": [
        ("unknown theorem", lambda s: s["checks"].append("aeneas:AntecedentRust.Standing.no_such_spec")),
        ("unknown facet", lambda s: s["facets"].append("prestige")),
        ("no facets", lambda s: s.update(facets=[])),
        ("unknown action", lambda s: s.update(action="raise")),
        ("released that is not a boolean", lambda s: s.update(released="yes")),
    ],
}


class SiteInventoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = REPO_ROOT
        cls.index = Index(cls.root)

    def test_the_committed_inventories_resolve(self):
        self.assertEqual(sites.errors(self.root), [])

    def test_broken_inventories_are_rejected(self):
        for name, inventory in sites.INVENTORIES.items():
            data = sites.load(self.root, inventory)
            checked = next(i for i, s in enumerate(data["sites"]) if s["status"] == "checked")
            for case, edit in COMMON + SPECIFIC[name]:
                with self.subTest(f"{name}: {case}"):
                    broken = copy.deepcopy(data)
                    edit(broken["sites"][checked])
                    self.assertTrue(sites.validate(self.root, inventory, broken, self.index))

    def test_a_duplicate_id_is_rejected(self):
        for name, inventory in sites.INVENTORIES.items():
            with self.subTest(name):
                data = copy.deepcopy(sites.load(self.root, inventory))
                data["sites"].append(copy.deepcopy(data["sites"][0]))
                self.assertTrue(any("duplicate id" in e for e in
                                    sites.validate(self.root, inventory, data, self.index)))

    def test_one_standing_item_listed_twice_is_rejected(self):
        inventory = sites.INVENTORIES["standing"]
        data = copy.deepcopy(sites.load(self.root, inventory))
        data["sites"].append(copy.deepcopy(data["sites"][0]) | {"id": "duplicate.site"})
        self.assertTrue(any("listed twice" in e for e in sites.validate(self.root, inventory, data, self.index)))

    def test_an_empty_inventory_is_rejected(self):
        for inventory in sites.INVENTORIES.values():
            with self.subTest(inventory.name):
                self.assertTrue(sites.validate(self.root, inventory, {"sites": []}, self.index))


if __name__ == "__main__":
    unittest.main()
