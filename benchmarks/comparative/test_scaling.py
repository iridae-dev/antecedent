"""Contract gates for the scaling probes."""

import unittest

from scaling import graph, kalman, timed


class ScalingTests(unittest.TestCase):
    def test_mismatch_discards_comparison_before_timing(self):
        calls = []
        row = timed(
            "gate",
            lambda: calls.append("a"),
            lambda: calls.append("b"),
            lambda a, b: "different",
            2,
        )
        self.assertEqual(calls, ["a", "b"])
        self.assertNotIn("ns", row)

    def test_repeat_mismatch_fails(self):
        checks = iter(["matched", "different"])
        with self.assertRaisesRegex(ValueError, "changed"):
            timed("changed", lambda: 1, lambda: 1, lambda a, b: next(checks), 2)

    def test_sparse_endpoints(self):
        row = graph(10, "sparse", 8, 0, 2, True)
        self.assertEqual(row["check"], "matched")
        self.assertEqual(row["edges"], 9)

    def test_missing_smoother(self):
        row = kalman(50, True, True, 2)
        self.assertEqual(len(row["ns"]["external"]), 2)
