"""Partial-grid archives preserve evidence without publishing a measurement record."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import measurement_checkpoints as checkpoints

SHA = "a" * 40


class MeasurementCheckpointTest(unittest.TestCase):
    def test_passing_point_with_missing_evidence_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lane = root / "lane"
            logs = lane / "target/measurement-records"
            logs.mkdir(parents=True)
            ledger = root / "records.toml"
            ledger.write_text("record = []\n")
            (logs / "run.json").write_text(json.dumps({"sha": SHA}))
            (logs / "evidence-builds.json").write_text("{}")
            (lane / "target/measurement-timings.tsv").write_text(
                f"suite: case [grid point 0]\t1.0\t0\t{SHA}\t1\t400\n"
            )
            with self.assertRaisesRegex(ValueError, "lack complete runner evidence"):
                checkpoints.pack(lane, ledger, root / "checkpoint.tar.gz")

    def test_round_trip_and_refusal_to_overwrite_or_change_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lane = root / "lane"
            logs = lane / "target/measurement-records"
            logs.mkdir(parents=True)
            ledger = root / "records.toml"
            ledger.write_text("record = []\n")
            (logs / "run.json").write_text(
                json.dumps({"sha": SHA, "decision_context": "frozen"})
            )
            key = "antecedent|test|suite"
            (logs / "evidence-builds.json").write_text(
                json.dumps({key: {"source": {"commit": SHA}}})
            )
            stem = "suite__case.p0"
            (logs / (stem + ".log")).write_text(
                'measurement-record {"id":"new-record"}\n'
                f"test result: ok. 1 passed; 0 failed\nmeasurement-measured-at {SHA}\n"
            )
            for ext in (".coverage.json", ".publication.json", ".tallies.jsonl"):
                (logs / (stem + ext)).write_text("{}\n")
            (lane / "target/measurement-timings.tsv").write_text(
                f"suite: case [grid point 0]\t1.0\t0\t{SHA}\t1\t400\n"
            )
            archive = root / "checkpoint.tar.gz"
            self.assertEqual(checkpoints.pack(lane, ledger, archive), 1)
            with self.assertRaisesRegex(ValueError, "archive already exists"):
                checkpoints.pack(lane, ledger, archive)
            checkout = root / "checkout"
            checkout.mkdir()
            with patch.object(
                checkpoints.subprocess, "check_output", return_value=SHA + "\n"
            ):
                self.assertEqual(checkpoints.restore(archive, checkout), 1)
                self.assertEqual(
                    json.loads(
                        (checkout / "target/measurement-records/run.json").read_text()
                    )["timings_offset"],
                    0,
                )
                self.assertEqual(checkpoints.restore(archive, checkout), 1)
                restored = checkout / "target/measurement-records" / (stem + ".log")
                self.assertEqual(
                    restored.read_bytes(), (logs / (stem + ".log")).read_bytes()
                )
                restored.write_text("different")
                with self.assertRaisesRegex(ValueError, "overwrite different evidence"):
                    checkpoints.restore(archive, checkout)
            with (
                patch.object(
                    checkpoints.subprocess, "check_output", return_value="b" * 40 + "\n"
                ),
                self.assertRaisesRegex(ValueError, "different measured commit"),
            ):
                checkpoints.restore(archive, checkout)


if __name__ == "__main__":
    unittest.main()
