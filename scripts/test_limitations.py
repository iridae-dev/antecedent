"""Integrity checks for the FA-9 review inventory."""
import unittest

import _paths  # noqa: F401
import limitations as limits


class LimitationsTest(unittest.TestCase):
    def setUp(self):
        self.live = {"identity/writer": limits.Obligation("source", "property", "one")}
        self.rows = {"identity/writer": "one"}
        self.states = {"assigned": {"FA-10": self.rows}}
        self.data = {"work": {"FA-10": "open"}, "dispositions": self.states}

    def check(self, message):
        self.assertIn(message, " ".join(limits.validate(self.live, self.data)))

    def test_assignment_lifecycle(self):
        self.assertEqual(limits.validate(self.live, self.data), [])
        self.data["work"]["FA-10"] = "closed"
        self.check("closed assignment")
        self.data["work"].clear()
        self.check("unknown")

    def test_source_drift(self):
        self.rows["identity/writer"] = "other"
        self.check("stale")
        self.rows.clear()
        self.check("missing disposition")
        self.rows["old"] = "one"
        self.check("orphan disposition")

    def test_no_credit_for_relabelling(self):
        self.states.clear()
        for state in ("resolved", "external", "inapplicable", "bounded", "unknown"):
            with self.subTest(state=state):
                self.data["dispositions"] = {state: {"no action": self.rows}}
                self.assertTrue(limits.validate(self.live, self.data))

    def test_no_double_count(self):
        self.states["assigned"]["FA-11"] = self.rows.copy()
        self.data["work"]["FA-11"] = "open"
        self.check("duplicate")

    def test_review_uses_unique_suffix_and_every_shared_site(self):
        text = "## Additional review\n| Standing site | Scope |\n| `a`, `b` | independent |"
        ids = {"standing": {"one.a", "two.b"}}
        self.assertEqual([x[1] for x in limits.reviews(text, ids)], ["one.a", "two.b"])
        ids["standing"].add("two.a")
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            list(limits.reviews(text, ids))

    def test_discovery_reports_current_bindings(self):
        rows = limits.discover(limits.REPO_ROOT)
        for family in ("identity", "standing", "review", "proof", "operation", "mutation", "case"):
            self.assertTrue(any(key.startswith(family + "/") for key in rows), family)
