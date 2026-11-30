"""Draft Nix receipt checks; no project assertions or evidence are run."""
import copy
import unittest
from pathlib import Path
from unittest.mock import patch

import nix_manifest_binding as binding


class DraftReceiptTests(unittest.TestCase):
    def setUp(self):
        self.root, self.snapshot = Path('/tmp/repo'), Path('/tmp/snapshot')
        self.build = {
            'source': {'commit': 'a' * 40, 'store_path': '/nix/store/source', 'nar_hash': 'source-nar'},
            'artifact': {'schema': 1, 'source': '/nix/store/source', 'source_nar_hash': 'source-nar',
                         'derivation': '/nix/store/test.drv', 'output': '/nix/store/output',
                         'binary': 'targets/toy/test/fixture/bin/test',
                         'output_nar_hash': 'output-nar', 'binary_sha256': 'b' * 64,
                         'crate': 'toy', 'target_kind': 'test', 'target_name': 'fixture',
                         'features': ['feature'], 'recipe_sha256': {'flake.lock': 'c' * 64},
                         'sandbox_verified': False},
            'tools': {'rustc': '1.85.1', 'rustc_commit': 'd' * 40, 'cargo': '1.97.0'},
            'compiler_graph': {'units': [{'name': 'toy'}], 'roots': [0]},
            'sandbox_verified': False, 'evidence_authorized': False,
        }
        self.assumptions = {key: 'not verified by this fixture' for key in binding.ASSUMPTIONS}

    def test_draft_binds_all_components_but_never_authorizes_evidence(self):
        draft = binding.draft_receipt(self.build, self.assumptions)
        self.assertEqual(draft['status'], 'unverified')
        self.assertIs(draft['publication_authorized'], False)
        self.assertEqual(draft['source']['commit'], 'a' * 40)
        self.assertEqual(draft['artifact']['target_name'], 'fixture')
        self.assertEqual(draft['assumptions'], self.assumptions)
        self.build['artifact']['binary_sha256'] = 'changed'
        self.assertNotEqual(draft['artifact']['binary_sha256'], 'changed')

    def test_draft_receipt_refuses_fabricated_success_unmatched_source_and_missing_assumptions(self):
        def sandbox_verified(build, assumptions):
            build['sandbox_verified'] = True

        def unmatched_source(build, assumptions):
            build['artifact']['source_nar_hash'] = 'different'

        def missing_assumption(build, assumptions):
            del assumptions['private_tmp']

        for case, corrupt, pattern in [
            ('fabricated success', sandbox_verified, 'unverified'),
            ('unmatched source', unmatched_source, 'identity'),
            ('unrecorded trust assumption', missing_assumption, 'assumptions'),
        ]:
            with self.subTest(case=case):
                build, assumptions = copy.deepcopy(self.build), dict(self.assumptions)
                corrupt(build, assumptions)
                with self.assertRaisesRegex(binding.InvalidNixReceipt, pattern):
                    binding.draft_receipt(build, assumptions)

    def test_source_and_artifact_are_rechecked_around_the_fixture(self):
        with self.subTest(case='both sides of a passing fixture'):
            calls = []
            with patch.object(binding, 'verify_committed_snapshot', side_effect=lambda *a: calls.append('source')), \
                 patch.object(binding, 'recheck_artifact', side_effect=lambda *a: calls.append('artifact')):
                draft = binding.exercise_fixture(self.root, self.root, self.snapshot, self.build, self.assumptions,
                                                 lambda binary: calls.append(str(binary)))
            self.assertEqual(calls, ['source', 'artifact', '/nix/store/output/targets/toy/test/fixture/bin/test', 'source', 'artifact'])
            self.assertIs(draft['publication_authorized'], False)

        with self.subTest(case='changed artifact after fixture is refused'):
            with (
                patch.object(binding, 'verify_committed_snapshot'),
                patch.object(binding, 'recheck_artifact', side_effect=[None, ValueError('changed artifact')]),
                self.assertRaisesRegex(ValueError, 'changed artifact'),
            ):
                binding.exercise_fixture(self.root, self.root, self.snapshot, self.build, self.assumptions, lambda binary: None)

        with self.subTest(case='fixture failure still rechecks'):
            def fail(binary):
                raise RuntimeError('fixture failure')
            with (
                patch.object(binding, 'verify_committed_snapshot') as source,
                patch.object(binding, 'recheck_artifact') as artifact,
                self.assertRaisesRegex(RuntimeError, 'fixture failure'),
            ):
                binding.exercise_fixture(self.root, self.root, self.snapshot, self.build, self.assumptions, fail)
            self.assertEqual(source.call_count, 2)
            self.assertEqual(artifact.call_count, 2)


if __name__ == '__main__':
    unittest.main()
