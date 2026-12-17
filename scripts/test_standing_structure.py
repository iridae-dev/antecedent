"""Every standing site is classified from its own code, and the written table is current."""

import unittest

import _paths  # noqa: F401
import standing_structure as structure
from _repo import REPO_ROOT, load_toml


def site(action: str, name: str = "x.y", facets=("domains",)) -> dict:
    return {"id": name, "action": action, "facets": list(facets)}


class ClassifyTest(unittest.TestCase):
    def test_a_restoring_site_is_a_restoration_whatever_it_reads(self):
        self.assertEqual(structure.classify(site("restore"), "fn f() { compose_claims() }")[0], "restoration")

    def test_a_site_calling_the_derivation_rule_is_a_derivation(self):
        for call in ("derived_exceeds_parents(&p, &c)", "compose_claims(&p, op, d, None)"):
            self.assertEqual(structure.classify(site("set"), f"fn f() {{ {call}; }}")[0], "derivation")

    def test_a_site_reading_a_shared_law_names_it(self):
        kind, law = structure.classify(site("set"), "fn f(a: S) { a.status.strength_rank() }")
        self.assertEqual((kind, law), ("shared law", "identification strength order"))
        kind, law = structure.classify(site("transform"), "fn f(r: R) { Revalidation::worst(r) }")
        self.assertEqual((kind, law), ("shared law", "revalidation order"))

    def test_a_predicate_that_reads_no_law_only_refuses(self):
        self.assertEqual(structure.classify(site("check"), "fn f(x: bool) -> bool { x }")[0], "refusal")

    def test_constants_and_copies_and_branching_logic_are_told_apart(self):
        fixed = "fn f() -> D { ClaimDomains::new(DomainStatus::Unknown, DomainStatus::Unknown, DomainStatus::Unknown) }"
        self.assertEqual(structure.classify(site("set"), fixed)[0], "fixed")
        self.assertEqual(structure.classify(site("carry"), "fn f(c: &C) -> D { c.domains.clone() }")[0], "carry")
        branching = "fn f(c: &C) -> S { if c.ok { S::Unknown } else { S::Other } }"
        self.assertEqual(structure.classify(site("set"), branching)[0], "local")

    def test_comments_and_strings_do_not_name_a_law(self):
        body = 'fn f() { // compose_claims\n let s = "compose_claims"; s }'
        self.assertEqual(structure.classify(site("set"), body)[0], "local")


class TableTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = structure.rows(REPO_ROOT)

    def test_every_site_has_one_row_with_a_known_class(self):
        sites = load_toml(REPO_ROOT / structure.SITES)["sites"]
        self.assertEqual([row["id"] for row in self.table], [item["id"] for item in sites])
        self.assertTrue(all(row["class"] in structure.CLASS_ORDER for row in self.table))

    def test_the_report_summarises_every_site_and_lists_a_class(self):
        summary = structure.summary(self.table)
        self.assertTrue(summary.endswith(f"total {len(self.table):>7}") or str(len(self.table)) in summary)
        listing = structure.listing(self.table, "derivation")
        self.assertIn("contract.claim.compose_claims", listing)
        self.assertEqual(len(structure.listing(self.table, None).splitlines()), len(self.table))

    def test_nothing_is_written_to_the_repository(self):
        self.assertFalse((REPO_ROOT / "assurance/identity/standing_structure.md").exists())

    def test_the_production_callers_of_the_derivation_rule_are_derivations(self):
        by_id = {row["id"]: row for row in self.table}
        for site_id in (
            "contract.bridge.derive_bridged_claim_propagating",
            "facade.checked_claim_composition.finish_checked_claim",
            "contract.claim.compose_claims",
        ):
            self.assertEqual(by_id[site_id]["class"], "derivation", site_id)


if __name__ == "__main__":
    unittest.main()
