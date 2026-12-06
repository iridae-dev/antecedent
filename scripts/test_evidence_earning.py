"""Production manifest integration using disposable engineering workspaces."""
import contextlib
import sys as _assurance_sys
from pathlib import Path as _assurance_path

_assurance_sys.path.extend(
    str(root / directory)
    for here in (_assurance_path(__file__).resolve(),)
    for root in (here.parents[2 if here.parent.name in {"measurement", "verification", "identity"} else 1],)
    for directory in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity")
    if str(root / directory) not in _assurance_sys.path
)

import subprocess
import unittest
from unittest.mock import patch

import measurement_status
import verification_records as verification
from evidence_earning import Snapshot, binding, measurement_binding, probe_binding
from evidence_fingerprint import Fingerprinter
from evidence_manifests import Checker
from test_verification_records import Fixture


class EarningTests(Fixture):
    def setUp(self):
        super().setUp()
        # Fixture tests exercise snapshot behavior, not the host's Cargo config.
        ambient = patch('evidence_earning.noncanonical_compile_environment', return_value=[])
        ambient.start()
        self.addCleanup(ambient.stop)
        self.write('tools/evidence-analyzer/pin.toml', 'release="1.85.1"\ncommit="abc"\nanalyzer="diagnostic"\n')

    def snapshot(self, kind='verification', key='top::t::check_top', measurement=None, record_binding=None):
        row = self.row('top')
        fp = Fingerprinter(self.root, self.metadata, '', platform=False, environ={})
        record_binding = record_binding or binding(kind, key, 'recorded-fingerprint', measurement)
        with patch('subprocess.check_output', return_value='release: 1.85.1\ncommit-hash: abc\n'):
            return Snapshot(self.root, row, record_binding, fp)

    def test_earned_verification_manifest_classifies_without_cargo_or_fingerprinting(self):
        snapshot = self.snapshot()
        ref = snapshot.publish()
        verification.record_passes(self.root, [{**self.row('top'), 'selector':'top::t::check_top',
            'fingerprint':'recorded-fingerprint', 'dependency_manifest':ref}])
        with patch.object(verification, 'Fingerprinter', side_effect=AssertionError('compiler discovery')):
            owed, current = verification.classify(self.root, [self.row('top')])
        self.assertEqual((len(owed),len(current)), (0,1))
        self.write('crates/leaf/src/lib.rs', 'pub fn leaf()->u8 { 9 }')
        owed, current = verification.classify(self.root, [self.row('top')])
        self.assertEqual((len(owed),len(current)), (1,0))

    def test_changed_input_cannot_be_published_as_a_pass(self):
        snapshot = self.snapshot()
        self.write('crates/top/src/lib.rs', 'pub fn top()->u8 { 99 }')
        with self.assertRaises(RuntimeError):
            snapshot.publish()

    def test_a_new_input_invalidates_the_pass_but_an_unrelated_change_does_not(self):
        def fixture_snapshot():
            row = self.row('top', fixtures=['assurance/verification/conformance/new'])
            fp = Fingerprinter(self.root, self.metadata, '', environ={})
            with patch('subprocess.check_output', return_value='release: 1.85.1\ncommit-hash: abc\n'):
                return Snapshot(self.root, row, binding('verification', 't', 'f'), fp)

        # (name, snapshot factory, unrelated writes that keep it current, new inputs that stale it,
        #  whether publishing again must then refuse)
        cases = [
            (
                'an added source input; an unrelated crate does not',
                self.snapshot,
                [('crates/other/src/lib.rs', 'pub fn other()->u8 { 99 }')],
                [('crates/leaf/src/new.rs', 'pub const V:u8=1;')],
                False,
            ),
            (
                'a new default build script',
                self.snapshot,
                [],
                [('crates/leaf/build.rs', 'fn main() { println!("cargo:rustc-env=VALUE=3"); }')],
                True,
            ),
            (
                'a missing fixture becoming present',
                fixture_snapshot,
                [],
                [('assurance/verification/conformance/new.json', '{"truth":2}')],
                False,
            ),
        ]
        for name, make_snapshot, unrelated, added, republish_refuses in cases:
            with self.subTest(name):
                self.setUp()  # each case starts from a pristine workspace
                snapshot = make_snapshot()
                ref = snapshot.publish()
                for path, text in unrelated:
                    self.write(path, text)
                    self.assertTrue(Checker(self.root).check(snapshot.manifest['record'], ref)['current'], name)
                for path, text in added:
                    self.write(path, text)
                self.assertFalse(Checker(self.root).check(snapshot.manifest['record'], ref)['current'], name)
                if republish_refuses:
                    with self.assertRaisesRegex(RuntimeError, 'inputs changed'):
                        snapshot.publish()

    def test_calibration_and_probe_share_production_checker(self):
        rec = dict(id='c', fingerprint='recorded-fingerprint', measurement_sha='measured')
        measurement = self.snapshot(record_binding=measurement_binding(rec))
        ref = measurement.publish()
        rec['dependency_manifest']=ref
        with patch.object(measurement_status, 'tree_fingerprinter', side_effect=AssertionError('compiler discovery')):
            now = measurement_status.tree_fingerprints([rec], root=self.root)
        self.assertEqual(measurement_status.classify([rec], [], now)['c'].status, measurement_status.CURRENT)
        changed_measurement = {**rec, 'observed':0.01}
        changed_now = measurement_status.tree_fingerprints([changed_measurement], root=self.root)
        self.assertNotEqual(measurement_status.classify([changed_measurement],[],changed_now)['c'].status,measurement_status.CURRENT)
        self.write('crates/top/src/lib.rs', 'pub fn top()->u8 { 99 }')
        now = measurement_status.tree_fingerprints([rec], root=self.root)
        self.assertNotEqual(measurement_status.classify([rec], [], now)['c'].status, measurement_status.CURRENT)

    def test_probe_binding_preserves_exact_measurement_and_prefix(self):
        row = dict(record_id='c',fingerprint='f',measurement_sha='measured',sha='probed',k=100,bound=.03,result='pass')
        snapshot = self.snapshot(record_binding=probe_binding(row))
        ref = snapshot.publish()
        self.assertTrue(Checker(self.root).check(probe_binding(row),ref)['current'])
        self.assertFalse(Checker(self.root).check(probe_binding({**row,'k':320}),ref)['current'])

    def test_compiler_mismatch_cannot_earn(self):
        fp = Fingerprinter(self.root,self.metadata,'',environ={})
        with (
            patch('subprocess.check_output', return_value='release: 9\ncommit-hash: wrong\n'),
            self.assertRaises(RuntimeError),
        ):
            Snapshot(self.root,self.row('top'),binding('verification','t','f'),fp)

    def test_earning_refuses_a_noncanonical_build_environment(self):
        for env in ({'RUSTFLAGS': '--cfg changed_verification_path'}, {'CARGO_PROFILE_TEST_OPT_LEVEL': '0'},
                    {'ANTECEDENT_VERIFICATION_FEATURES': 'x'}):
            with patch.dict('os.environ', env), self.assertRaises(RuntimeError, msg=env):
                self.snapshot()

    def test_lint_levels_and_the_checking_environment_do_not_change_currency(self):
        with patch.dict('os.environ', {'RUSTFLAGS': '-D warnings'}):
            snapshot = self.snapshot()
            ref = snapshot.publish()
        with patch.dict('os.environ', {'RUSTFLAGS': '-D warnings --cfg ci'}):
            self.assertTrue(Checker(self.root).check(snapshot.manifest['record'], ref)['current'])

    def test_a_shared_fingerprinter_keeps_each_rows_inputs_its_own(self):
        fp = Fingerprinter(self.root, self.metadata, '', platform=False, environ={})
        with patch('subprocess.check_output', return_value='release: 1.85.1\ncommit-hash: abc\n'):
            Snapshot(self.root, self.row('other'), binding('verification', 'o', 'f'), fp)
            shared = Snapshot(self.root, self.row('leaf'), binding('verification', 'l', 'f'), fp)
            alone = Snapshot(self.root, self.row('leaf'), binding('verification', 'l', 'f'))
        paths = lambda snap: sorted(i.get('path', i.get('name')) for i in snap.manifest['inputs'])  # noqa: E731
        self.assertEqual(paths(shared), paths(alone))
        self.assertFalse(any('crates/other' in p for p in paths(shared)))

    def test_compile_time_code_anywhere_in_the_graph_keeps_complete_source(self):
        import evidence_earning
        from evidence_earning import select_items
        coverage = {str((self.root / 'crates/leaf/src/lib.rs').resolve()): {(1, 1)}}
        with (
            patch.dict(evidence_earning._COMPILE_TIME, {self.root: None}),
            self.assertRaisesRegex(RuntimeError, 'Cargo metadata'),
        ):
            self.snapshot()
        for graph in ({'leaf': {'a_derive'}, 'mid': set(), 'top': set()},
                      {'leaf': set(), 'mid': set(), 'top': {'build_script_dep'}}):
            required = sorted(set().union(*graph.values()))
            import json
            self.write('assurance/fingerprint_inputs.toml', '[[input]]\nsource="crates/top/Cargo.toml"\n'
                       f'compile_time={json.dumps(required)}\ninputs=[]\nenv=[]\nwhy="assessed fixture macro"\n')
            with patch.dict(evidence_earning._COMPILE_TIME, {self.root: graph}):
                snapshot = self.snapshot()
            self.assertTrue(snapshot.opaque, graph)
            select_items(snapshot, self.root / 'no-inventory', coverage)
            self.assertFalse(any(i['kind'] == 'rust_items' for i in snapshot.manifest['inputs']))
            self.assertTrue(snapshot.manifest['fallbacks'])
        with patch.dict(evidence_earning._COMPILE_TIME, {self.root: {'leaf': set(), 'mid': set(), 'top': set()}}):
            self.assertFalse(self.snapshot().opaque)

    def test_unassessed_compile_time_reads_refuse_earning_even_under_a_nix_claim(self):
        import evidence_earning
        graph = {'leaf': set(), 'mid': set(), 'top': {'reader'}}
        nix = {'IN_NIX_SHELL': 'pure', 'NIX_BUILD_TOP': '/tmp/fake'}
        # A Nix environment claim does not waive the undeclared input boundary.
        for name, environment in (('ordinary environment', None), ('nix environment claim', nix)):
            with (
                self.subTest(name), patch.dict(evidence_earning._COMPILE_TIME, {self.root: graph}),
                patch.dict('os.environ', environment, clear=True) if environment
                else contextlib.nullcontext(),
                self.assertRaisesRegex(RuntimeError, 'undeclared compile-time input boundary'),
            ):
                self.snapshot()

    def test_reviewed_registry_assesses_the_host_compile_time_graph(self):
        import evidence_earning
        import evidence_platforms
        import nix_evidence_policy
        graph = {'leaf': set(), 'mid': set(), 'top': {'reader'}}
        self.write('assurance/nix/compile-time-reviewed.json', '{}')
        self.write('Cargo.lock', '')
        with patch.dict(evidence_earning._COMPILE_TIME, {self.root: graph}), \
             patch.dict(evidence_earning._HOST_UNITS, clear=True), \
             patch.object(evidence_platforms, 'host_target', return_value='aarch64-apple-darwin'), \
             patch.object(nix_evidence_policy, 'host_compiler_graph', return_value={}), \
             patch.object(nix_evidence_policy, 'validate_units', return_value={}) as validate:
            snapshot = self.snapshot()
        validate.assert_called_once()
        self.assertTrue(snapshot.opaque)
        paths = {i.get('path') for i in snapshot.manifest['inputs']}
        self.assertIn('assurance/nix/compile-time-reviewed.json', paths)
        self.assertIn('Cargo.lock', paths)

    def test_declared_compile_time_data_and_missing_inputs_are_guarded(self):
        import evidence_earning
        self.write('assurance/fingerprint_inputs.toml', '''[[input]]
source="crates/top/Cargo.toml"
compile_time=["reader"]
inputs=["crates/top/input.txt", "crates/top/optional.txt"]
env=[]
why="reader macro reads the consumer inputs"
''')
        self.write('crates/top/input.txt', '7')
        graph = {'leaf': set(), 'mid': set(), 'top': {'reader'}}
        with patch.dict(evidence_earning._COMPILE_TIME, {self.root: graph}):
            snapshot = self.snapshot()
        ref = snapshot.publish()
        self.assertTrue(Checker(self.root).check(snapshot.manifest['record'], ref)['current'])
        self.write('crates/top/input.txt', '8')
        self.assertFalse(Checker(self.root).check(snapshot.manifest['record'], ref)['current'])
        self.write('crates/top/input.txt', '7')
        self.write('crates/top/optional.txt', 'new input')
        self.assertFalse(Checker(self.root).check(snapshot.manifest['record'], ref)['current'])

    def test_compaction_preserves_explicit_ignored_data_inputs(self):
        self.write('crates/top/src/lib.rs', 'pub const V:&str=include_str!("data/value.txt");')
        self.write('crates/top/src/data/value.txt', '7')
        self.write('.gitignore', 'value.txt\n')
        for args in (['init','-q'], ['add','-A']):
            subprocess.run(['git', *args], cwd=self.root, check=True, capture_output=True)
        snapshot = self.snapshot()
        ref = snapshot.publish()
        self.assertTrue(any(i.get('path') == 'crates/top/src/data/value.txt'
                            for i in snapshot.manifest['inputs']))
        self.write('crates/top/src/data/value.txt', '8')
        self.assertFalse(Checker(self.root).check(snapshot.manifest['record'], ref)['current'])

    def test_earning_refuses_untracked_inputs_and_ignores_ignored_files(self):
        git = lambda *args: subprocess.run(['git', *args], cwd=self.root, check=True, capture_output=True)  # noqa: E731
        self.write('.gitignore', '*.so\n')
        git('init', '-q')
        git('add', '-A')
        self.write('crates/leaf/src/native.so', 'build product')
        ref = self.snapshot().publish()
        self.write('crates/leaf/src/scratch.rs', 'pub fn scratch() {}')
        with self.assertRaisesRegex(RuntimeError, 'untracked'):
            self.snapshot()
        (self.root / 'crates/leaf/src/scratch.rs').unlink()
        (self.root / 'crates/leaf/src/native.so').unlink()
        self.assertTrue(Checker(self.root).check(self.snapshot().manifest['record'], ref)['current'])

    def test_changed_verification_fixture_declaration_cannot_reuse_old_pass(self):
        snapshot=self.snapshot()
        ref=snapshot.publish()
        verification.record_passes(self.root,[{**self.row('top'),'selector':'top::t::check_top',
            'fingerprint':'recorded-fingerprint','dependency_manifest':ref}])
        owed,current=verification.classify(self.root,[self.row('top',fixtures=['assurance/verification/conformance/new'])])
        self.assertEqual((len(owed),len(current)),(1,0))
        self.assertIn('verification_declarations_changed',owed[0]['manifest_reasons'])



class PreparedSnapshotTests(Fixture):
    """Nix snapshots taken target by target under one `Preparation` match per-row ones."""

    HOST = 'aarch64-apple-darwin'

    def setUp(self):
        super().setUp()
        ambient = patch('evidence_earning.noncanonical_compile_environment', return_value=[])
        ambient.start()
        self.addCleanup(ambient.stop)
        self.write('tools/evidence-analyzer/pin.toml', 'release="1.85.1"\ncommit="abc"\nanalyzer="diagnostic"\n')
        self.write('assurance/nix/evidence-target.nix', '{ src }: { inherit src; }\n')
        self.write('scripts/nix_evidence_policy.py', 'POLICY = 1\n')
        self.write('.gitignore', '.cache/\n')
        self.git('init', '-q')
        self.commit()
        # The audited policy and the artifact identity stand in for a real Nix build.
        patcher = patch('evidence_earning._validated_build', return_value={'source_projection_allowed': True})
        self.validated = patcher.start()
        self.addCleanup(patcher.stop)
        patcher = patch('nix_artifact_identity.recheck_artifact')
        self.recheck = patcher.start()
        self.addCleanup(patcher.stop)
        self.fp = Fingerprinter(self.root, self.metadata, '', platform=False, environ={})

    def git(self, *args):
        return subprocess.run(['git', *args], cwd=self.root, check=True, capture_output=True, text=True).stdout

    def commit(self):
        self.git('add', '-A')
        self.git('-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '-m', 'state')

    def build(self, crate):
        return {'source': {'commit': self.git('rev-parse', 'HEAD').strip()},
                'artifact': {'crate': crate, 'target_kind': 'test', 'target_name': 't'},
                'tools': {'rustc': '1.85.1', 'rustc_commit': 'abc', 'host': self.HOST},
                'compiler_graph': {'crate': crate}}

    def snapshot_of(self, crate, built, allowed, prepared=None):
        return Snapshot(self.root, self.row(crate), binding('verification', crate, None), self.fp,
                        nix_build=built, allowed_outputs=allowed, prepared=prepared)

    @staticmethod
    def taken(snapshot):
        return {name: getattr(snapshot, name) for name in (
            'manifest', 'source_consumers', 'data_sites', 'unread_members', 'fixed_files',
            'required_inputs', 'crate_dirs', 'scope_dir', 'opaque', 'source_trees', 'nix_policy')}

    def test_prepared_snapshots_match_per_row_snapshots(self):
        from evidence_earning import Preparation
        allowed = {}
        preparation = Preparation(self.root, allowed)
        for crate in ('top', 'leaf', 'top'):
            built = self.build(crate)
            alone = self.snapshot_of(crate, built, allowed)
            with preparation.target(built):
                shared = [self.snapshot_of(crate, built, allowed, preparation) for _ in range(2)]
            for snapshot in shared:
                self.assertEqual(self.taken(snapshot), self.taken(alone))
            self.assertTrue(any(i['kind'] == 'build_recipe' for i in alone.manifest['inputs']))
        # One checker served every target of the one checkout state.
        self.assertIsNotNone(preparation._checker)

    def test_prepared_snapshots_need_their_own_targets_checks(self):
        from evidence_earning import Preparation
        allowed = {}
        preparation = Preparation(self.root, allowed)
        built = self.build('top')
        with self.assertRaisesRegex(RuntimeError, "only inside a target's checks"):
            self.snapshot_of('top', built, allowed, preparation)
        with preparation.target(built), self.assertRaisesRegex(RuntimeError, "inside their target"):
            self.snapshot_of('top', self.build('top'), allowed, preparation)  # an unchecked build
        with self.assertRaisesRegex(RuntimeError, 'its own run'):
            self.snapshot_of('top', built, {}, preparation)  # another run's outputs

    def test_scored_binary_is_checked_before_and_after_shared_preparation(self):
        from hashlib import sha256

        from evidence_earning import Preparation
        from nix_evidence_build import release_binary

        self.write('.cache/test', 'original')
        built = self.build('top')
        built['release'] = {'output': str(self.root / '.cache'), 'binary': 'test',
                            'binary_sha256': sha256(b'original').hexdigest()}
        preparation = Preparation(self.root, {})
        with patch('nix_evidence_build.release_binary', wraps=release_binary) as verified:
            with self.assertRaisesRegex(ValueError, 'release binary changed'):
                with preparation.targets([built]):
                    self.assertEqual(verified.call_count, 1)
                    preparation.policy(built)
                    preparation.policy(built)
                    self.assertEqual(verified.call_count, 1)
                    self.write('.cache/test', 'changed')
            self.assertEqual(verified.call_count, 2)

    def test_a_change_before_during_or_after_a_target_is_refused(self):
        from evidence_earning import Preparation
        allowed = {}
        preparation = Preparation(self.root, allowed)
        built = self.build('top')
        with preparation.target(built):
            self.snapshot_of('top', built, allowed, preparation)
        # A tracked edit before the next target: its checks refuse it.
        self.write('crates/top/src/lib.rs', 'pub fn top() -> u8 { 2 }\n')
        with (
            self.assertRaisesRegex(ValueError, 'no tracked or untracked changes'),
            preparation.target(built),
        ):
            self.fail('snapshots were taken from a changed checkout')
        self.git('checkout', '--', 'crates/top/src/lib.rs')
        # An edit while the target's snapshots are taken: the checks after them refuse it.
        with (
            self.assertRaisesRegex(ValueError, 'no tracked or untracked changes'),
            preparation.target(built),
        ):
            self.snapshot_of('top', built, allowed, preparation)
            self.write('crates/top/src/new.rs', 'pub const V: u8 = 1;\n')
        (self.root / 'crates/top/src/new.rs').unlink()
        # The artifact or the audited policy changing during the target is refused too.
        self.recheck.side_effect = [None, RuntimeError('Nix artifact identity changed')]
        with (
            self.assertRaisesRegex(RuntimeError, 'artifact identity changed'),
            preparation.target(built),
        ):
            self.snapshot_of('top', built, allowed, preparation)
        self.recheck.side_effect = None
        self.validated.side_effect = [{'source_projection_allowed': True}, {'source_projection_allowed': False}]
        with (
            self.assertRaisesRegex(RuntimeError, 'changed while its snapshots were taken'),
            preparation.target(built),
        ):
            self.snapshot_of('top', built, allowed, preparation)
        self.validated.side_effect = None

    def test_a_new_checkout_state_is_read_afresh(self):
        from evidence_earning import Preparation
        allowed = {}
        preparation = Preparation(self.root, allowed)
        built = self.build('top')
        with preparation.target(built):
            before = self.snapshot_of('top', built, allowed, preparation)
        self.write('crates/top/src/lib.rs', 'pub fn top() -> u8 { 2 }\n')
        self.write('crates/top/src/extra.rs', 'pub const EXTRA: u8 = 1;\n')
        self.commit()
        built = self.build('top')
        alone = self.snapshot_of('top', built, allowed)
        with preparation.target(built):
            after = self.snapshot_of('top', built, allowed, preparation)
        self.assertEqual(self.taken(after), self.taken(alone))
        self.assertNotEqual(after.manifest['inputs'], before.manifest['inputs'])

    def test_targets_opened_together_check_the_checkout_once_each_side(self):
        import nix_evidence_source
        from evidence_earning import Preparation
        allowed = {}
        preparation = Preparation(self.root, allowed)
        builds = [self.build('top'), self.build('leaf')]
        before = nix_evidence_source.CLEAN_CHECKS[0]
        with preparation.targets(builds):
            snapshots = [self.snapshot_of(c, b, allowed, preparation) for c, b in (('top', builds[0]),
                                                                                    ('leaf', builds[1]),
                                                                                    ('top', builds[0]))]
            snapshots[0].verify_commit(builds[0]['source']['commit'])
        # One checkout check before the snapshots and one after, whatever the targets.
        self.assertEqual(nix_evidence_source.CLEAN_CHECKS[0] - before, 2)
        self.assertEqual(self.recheck.call_count, 4)  # each artifact before and after
        alone = self.snapshot_of('leaf', builds[1], allowed)
        self.assertEqual(self.taken(snapshots[1]), self.taken(alone))
        with self.assertRaisesRegex(RuntimeError, "only inside a target's checks"):
            self.snapshot_of('top', builds[0], allowed, preparation)
        self.write('crates/top/src/new.rs', 'pub const V: u8 = 1;\n')
        with (
            self.assertRaisesRegex(ValueError, 'no tracked or untracked changes'),
            preparation.targets(builds),
        ):
            self.fail('snapshots were taken from a changed checkout')

    def test_another_records_pass_differs_only_in_its_record(self):
        from evidence_earning import restage
        from evidence_manifests import canonical, digest, stored_form
        allowed = {}
        built = self.build('top')
        snapshot = self.snapshot_of('top', built, allowed)
        snapshot.nix_executed = True
        snapshot.publish(stage=True, checkout_checked=True)
        other = binding('measurement', 'other', 'f' * 64)
        address, objects, manifest = restage(snapshot, {'record': other, 'measurement_publication': {'unit': 'u'}})
        stored, expected = stored_form({**snapshot.manifest, 'record': other, 'measurement_publication': {'unit': 'u'}})
        self.assertEqual(address, digest(canonical(stored)))
        self.assertEqual(objects[address], canonical(stored))
        self.assertLessEqual(set(expected), set(objects))
        self.assertEqual(manifest['record'], other)

    def test_untracked_reads_each_checkout_state_like_a_pathspec(self):
        from evidence_earning import untracked

        def by_git(paths):
            listed = self.git('ls-files', '-z', '--others', '--exclude-standard', '--', *paths)
            return sorted({p for p in listed.split('\0') if p})
        paths = ['crates/top/src', 'crates/leaf', 'crates/leaf/src/lib.rs', 'crates/to', 'Cargo.toml']
        self.assertEqual(untracked(self.root, paths), [])
        for rel in ('crates/top/src/stray.rs', 'crates/leaf/tests/new/data.json', 'crates/top2/x.rs',
                    'crates/top/src/native.so'):
            self.write(rel, 'new')
        self.write('.gitignore', '.cache/\n*.so\n')
        self.assertEqual(untracked(self.root, paths), by_git(paths))
        self.assertEqual(untracked(self.root, paths), ['crates/leaf/tests/new/data.json', 'crates/top/src/stray.rs'])
        # A file that appears later is a new checkout state, listed afresh.
        self.write('crates/top/src/later.rs', 'new')
        self.assertEqual(untracked(self.root, paths), by_git(paths))
        self.assertIn('crates/top/src/later.rs', untracked(self.root, paths))
        self.assertEqual(untracked(self.root, ['crates/*/src']), by_git(['crates/*/src']))


if __name__ == '__main__':
    unittest.main()
