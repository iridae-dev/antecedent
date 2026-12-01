#!/usr/bin/env python3
"""The bounds check fails on synthetic disagreements: regex-mapped and exact-record bounds."""

from __future__ import annotations

import contextlib
import io
import unittest

from _repo import ensure_scripts_on_path

ensure_scripts_on_path()
import check_limits_agreement  # noqa: E402


class BoundsSelfTest(unittest.TestCase):
    def run_quietly(self, check) -> int:
        with contextlib.redirect_stdout(io.StringIO()) as out:
            status = check()
        self.assertEqual(status, 0, out.getvalue())
        return status

    def test_regex_mapped_bounds_fail_on_each_disagreement(self):
        self.run_quietly(check_limits_agreement.self_test)

    def test_exact_record_bounds_fail_on_each_mutation(self):
        self.run_quietly(check_limits_agreement.exact_record_self_test)


if __name__ == "__main__":
    unittest.main()
