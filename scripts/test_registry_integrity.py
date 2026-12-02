"""Package verification checks; no verification or measurement work executes."""
import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from registry_integrity import RegistryIntegrityError, verify_package, verify_registry


class RegistryIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.build_package()

    def build_package(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.directory = root / 'sample-1.0.0'
        self.directory.mkdir()
        (self.directory / 'src').mkdir()
        (self.directory / 'src/lib.rs').write_bytes(b'contents')
        self.archive = root / 'sample-1.0.0.crate'
        with tarfile.open(self.archive, 'w:gz', encoding="utf-8") as tar:
            data = b'contents'
            info = tarfile.TarInfo('sample-1.0.0/src/lib.rs')
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        self.checksum = hashlib.sha256(self.archive.read_bytes()).hexdigest()

    def verify(self):
        verify_package(self.directory, self.archive, self.checksum)

    def test_exact_package_and_cargo_metadata(self):
        (self.directory / '.cargo-ok').write_text('{"v":1}', encoding="utf-8")
        (self.directory / '.cargo-checksum.json').write_text(json.dumps({
            'package': self.checksum,
            'files': {'src/lib.rs': hashlib.sha256(b'contents').hexdigest()},
        }), encoding="utf-8")
        self.verify()

    def test_tampered_package_is_rejected(self):
        def tampered_archive():
            self.archive.write_bytes(self.archive.read_bytes() + b'x')

        def modified_source():
            (self.directory / 'src/lib.rs').write_bytes(b'changed!')

        def missing_source():
            (self.directory / 'src/lib.rs').unlink()

        def extra_source():
            (self.directory / 'extra').write_text('x', encoding="utf-8")

        def linked_source():
            f = self.directory / 'src/lib.rs'
            f.unlink()
            f.symlink_to(self.archive)

        def unsafe_archive_member():
            with tarfile.open(self.archive, 'w:gz', encoding="utf-8") as tar:
                info = tarfile.TarInfo('sample-1.0.0/../escape')
                info.size = 1
                tar.addfile(info, io.BytesIO(b'x'))
            self.checksum = hashlib.sha256(self.archive.read_bytes()).hexdigest()

        for case, tamper, message in [
            ('tampered archive', tampered_archive, 'archive checksum'),
            ('modified source', modified_source, 'file mismatch'),
            ('missing source', missing_source, 'membership mismatch'),
            ('extra source', extra_source, 'membership mismatch'),
            ('linked source', linked_source, 'unsupported package entry'),
            ('unsafe archive member', unsafe_archive_member, 'unsafe archive'),
        ]:
            with self.subTest(case=case):
                self.build_package()
                tamper()
                with self.assertRaisesRegex(RegistryIntegrityError, message):
                    self.verify()

    def test_registry_metadata_is_bound_to_exact_locked_package(self):
        root = Path(self.tmp.name)
        src = root / 'registry/src/index/sample-1.0.0'
        cache = root / 'registry/cache/index'
        src.parent.mkdir(parents=True)
        cache.mkdir(parents=True)
        self.directory.rename(src)
        self.archive.rename(cache / self.archive.name)
        (root / 'Cargo.lock').write_text(
            '[[package]]\nname="sample"\nversion="1.0.0"\n'
            'source="registry+test"\nchecksum="' + self.checksum + '"\n', encoding="utf-8")
        metadata = {'packages': [{'name': 'sample', 'version': '1.0.0',
                    'source': 'registry+test', 'manifest_path': str(src / 'Cargo.toml')}]}
        verify_registry(root, metadata)
        metadata['packages'][0]['source'] = 'registry+other'
        with self.assertRaisesRegex(RegistryIntegrityError, 'missing locked'):
            verify_registry(root, metadata)


if __name__ == '__main__':
    unittest.main()
