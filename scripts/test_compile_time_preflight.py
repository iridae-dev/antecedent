"""Engineering checks that earning refuses unassessed ambient inputs early."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path

_assurance_sys.path.extend(
    str(root / directory)
    for here in (_assurance_path(__file__).resolve(),)
    for root in (here.parents[2 if here.parent.name in {"measurement", "verification", "identity"} else 1],)
    for directory in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity")
    if str(root / directory) not in _assurance_sys.path
)

import argparse
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import evidence_earning
import verification_records


class PreflightTests(unittest.TestCase):
    def test_an_actual_override_is_refused_without_leaking_its_value(self):
        # (override name, its value, a fragment of the value that must not appear in the refusal)
        for name, value, leak in (
            ('CC', 'private compiler', 'private compiler'),
            ('RUSTFLAGS', '--cfg secret', 'secret'),
        ):
            with self.subTest(name):
                with (
                    patch.dict(os.environ, {'HOME': '/tmp', name: value}, clear=True),
                    self.assertRaises(RuntimeError) as error,
                ):
                    evidence_earning.require_compile_environment(Path('/tmp/repo'))
                self.assertIn(f'environment override {name}', str(error.exception))
                self.assertNotIn(leak, str(error.exception))

    def test_snapshot_refuses_before_fingerprint_or_metadata(self):
        with (
            patch.object(evidence_earning, 'noncanonical_compile_environment',
                          return_value=['environment override CC']),
            patch.object(evidence_earning, 'Fingerprinter') as fingerprint,
            self.assertRaisesRegex(RuntimeError, 'unset overrides.*environment override CC'),
        ):
            evidence_earning.Snapshot(Path('/tmp/repo'), {}, {'kind': 'verification'})
        fingerprint.assert_not_called()

    def test_snapshot_refuses_changed_environment_before_publication(self):
        snapshot = object.__new__(evidence_earning.Snapshot)
        snapshot.root = Path('/tmp/repo')
        with (
            patch.object(evidence_earning, 'noncanonical_compile_environment',
                          return_value=['environment override SDKROOT']),
            self.assertRaisesRegex(RuntimeError, 'environment override SDKROOT'),
        ):
            snapshot.unchanged()

    def test_scientific_entrypoint_refuses_before_row_discovery(self):
        with (
            patch.object(evidence_earning, 'require_compile_environment',
                          side_effect=RuntimeError('ambient override')),
            patch.object(verification_records, 'all_verification_rows') as rows,
            self.assertRaisesRegex(RuntimeError, 'ambient override'),
        ):
            verification_records.cmd_run(Path('/tmp/repo'), argparse.Namespace())
        rows.assert_not_called()

    def test_direct_rust_earning_refuses_before_target_discovery(self):
        with (
            patch.object(evidence_earning, 'require_compile_environment',
                          side_effect=RuntimeError('ambient override')),
            patch.object(verification_records, 'locate') as locate,
            self.assertRaisesRegex(RuntimeError, 'ambient override'),
        ):
            verification_records.earn_rust(Path('/tmp/repo'), [{}])
        locate.assert_not_called()


if __name__ == '__main__':
    unittest.main()
