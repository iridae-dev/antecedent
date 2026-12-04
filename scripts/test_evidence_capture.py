"""The shared instrumented runner: scheduling, durations and coverage merging."""
import importlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import evidence_capture as ec


class SchedulingTests(unittest.TestCase):
    def test_longest_first_keeps_untimed_work_in_order_after_timed_work(self):
        seconds = {"b": 5.0, "d": 50.0}
        self.assertEqual(ec.longest_first(list("abcd"), seconds.get), ["d", "b", "a", "c"])

    def test_the_last_recorded_duration_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t" / "timings.tsv"
            ec.record_duration(path, "x", 1.0)
            ec.record_duration(path, "x", 9.0)
            path.open("a", encoding="utf-8").write("malformed\n")
            self.assertEqual(ec.last_durations(path), {"x": 9.0})

    def test_runs_use_every_core_but_the_recording_one(self):
        try:
            for cores, workers in ((10, 9), (2, 1), (1, 1), (None, 1)):
                with patch("os.cpu_count", return_value=cores):
                    self.assertEqual(importlib.reload(ec).CAPTURE_WORKERS, workers)
        finally:
            importlib.reload(ec)

    def test_coverage_of_several_runs_is_their_union(self):
        merged = ec.merge_coverage({"a": {(1, 1)}}, None, {"a": {(2, 1)}, "b": {(3, 3)}})
        self.assertEqual(merged, {"a": {(1, 1), (2, 1)}, "b": {(3, 3)}})


if __name__ == "__main__":
    unittest.main()
