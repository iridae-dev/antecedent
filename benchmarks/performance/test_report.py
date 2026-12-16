"""Exercise the publication checks without timing the engine."""

import json
import unittest

import report


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(report.SNAPSHOT.read_text())

    def test_published_pages(self):
        for name, text in report.render(self.data).items():
            self.assertEqual(text, (report.HERE / name).read_text())

    def test_mixed_engine(self):
        self.data["cases"]["artifact-save"]["build"]["native_sha256"] = "other"
        with self.assertRaisesRegex(ValueError, "artifact-save"):
            report.render(self.data)

    def test_incomplete_stage(self):
        self.data["cases"]["public-iv"]["stages"][0]["samples"].pop()
        with self.assertRaises(ValueError):
            report.render(self.data)

    def test_changed_fingerprint(self):
        self.data["probes"]["bridge.txt"][0] += " changed"
        with self.assertRaisesRegex(ValueError, "record fingerprints"):
            report.render(self.data)

    def test_truncated_sweep(self):
        self.data["probes"]["native_scaling.csv"].pop()
        with self.assertRaisesRegex(ValueError, "scaling grid"):
            report.render(self.data)
