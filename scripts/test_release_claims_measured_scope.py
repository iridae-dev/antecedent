import tempfile
import unittest
from pathlib import Path

import check_release_claims as release


class LiveCalibrationClaims(unittest.TestCase):
    def projection(self, coverage_ids: str):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "release/release_snapshots").mkdir(parents=True)
            (root / "assurance/support").mkdir(parents=True)
            (root / "assurance/measurement").mkdir(parents=True)
            (root / "assurance/support/capability_records.toml").write_text(
                f'[[record]]\nid="r"\ninference_claim="interval"\ncoverage_records={coverage_ids}\n'
                '[[record.routes]]\nstage="uncertainty"\nstatus="supported"\n', encoding="utf-8")
            (root / "assurance/measurement/records.toml").write_text('[[record]]\nid="c"\n', encoding="utf-8")
            return release.live_projection(root)

    def test_interval_claim_follows_whether_registered_coverage_backs_it(self):
        with self.subTest(case="registered coverage backs a per-request calibrated claim"):
            rows, present = self.projection('["c"]')
            self.assertEqual(present, {"c"})
            self.assertEqual(release.effective_claim(rows[0], present), ("calibrated", False))
            entry = release.entry_text(rows[0], present)
            self.assertIn("Claim: `calibrated`", entry)
            self.assertIn("never withheld", entry)
            self.assertNotIn("`not_supported`", entry)
        with self.subTest(case="unmeasured interval is returned without a coverage claim"):
            rows, present = self.projection('["missing"]')
            self.assertEqual(release.effective_claim(rows[0], present), ("point_only", True))
            entry = release.entry_text(rows[0], present)
            self.assertIn("`not_measured`", entry)
            self.assertNotIn("withheld", entry)
        with self.subTest(case="partially measured interval reports its available evidence"):
            rows, present = self.projection('["c", "missing"]')
            self.assertEqual(release.effective_claim(rows[0], present), ("point_only", True))
            entry = release.entry_text(rows[0], present)
            self.assertIn("1 of 2 allocated coverage records are available", entry)
            self.assertNotIn("No measured coverage record backs it", entry)
