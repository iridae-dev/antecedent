#!/usr/bin/env python3
"""Same-run extension reuse fails closed before importing incompatible artifacts."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ci_python_native as native

TEST_PACKAGE_VERSION = "7.8.9"


class NativeArtifactTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "checkout"
        self.package = self.root / "python" / "antecedent"
        self.package.mkdir(parents=True)
        (self.root / "python" / "pyproject.toml").write_text(
            f'[project]\nversion = "{TEST_PACKAGE_VERSION}"\n', encoding="utf-8"
        )
        self.extension = self.package / f"_native{native.runtime_identity()['extension_suffix']}"
        self.extension.write_bytes(b"native extension bytes")
        self.artifact = Path(self.temp.name) / "artifact"
        self.site_packages = Path(self.temp.name) / "site-packages"
        self.site_packages.mkdir()
        site_patch = patch.object(
            native.sysconfig, "get_path", return_value=str(self.site_packages)
        )
        site_patch.start()
        self.addCleanup(site_patch.stop)
        import_patch = patch.object(native, "verify_import")
        import_patch.start()
        self.addCleanup(import_patch.stop)
        fresh_patch = patch.object(native, "verify_fresh_import")
        self.import_check = fresh_patch.start()
        self.addCleanup(fresh_patch.stop)
        native.stage(self.root, self.artifact, "commit-a")
        self.import_check.reset_mock()
        self.extension.unlink()

    def rewrite_manifest(self, key: str, value: object) -> None:
        path = self.artifact / native.MANIFEST
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest[key] = value
        path.write_text(json.dumps(manifest), encoding="utf-8")

    def test_installs_and_checks_import_from_matching_checkout(self) -> None:
        native.install(self.root, self.artifact, "commit-a")
        self.assertEqual(self.extension.read_bytes(), b"native extension bytes")
        self.assertEqual(
            (self.site_packages / "antecedent-ci-source.pth").read_text(encoding="utf-8"),
            str((self.root / "python").resolve()) + "\n",
        )
        self.import_check.assert_called_once_with(self.extension, TEST_PACKAGE_VERSION)

    def test_install_refuses_a_mismatched_or_tampered_artifact(self) -> None:
        def other_commit() -> None:
            pass

        def incompatible_abi() -> None:
            runtime = native.runtime_identity()
            runtime["python"] = [3, 11] if runtime["python"] != [3, 11] else [3, 12]
            self.rewrite_manifest("runtime", runtime)

        def corrupted_extension() -> None:
            (self.artifact / self.extension.name).write_bytes(b"corrupt bytes")

        def filename_outside_artifact() -> None:
            self.rewrite_manifest("filename", "../unexpected.so")

        # (name, tamper, commit, message, extension stays absent, import never attempted)
        cases = [
            ("other commit before copy or import", other_commit, "commit-b", "commit", True, True),
            ("incompatible python abi", incompatible_abi, "commit-a", "runtime", True, False),
            ("corrupted extension", corrupted_extension, "commit-a", "checksum", False, True),
            ("filename outside artifact", filename_outside_artifact, "commit-a", "filename", True, False),
        ]
        pristine = {path: path.read_bytes() for path in self.artifact.iterdir()}
        for name, tamper, commit, message, stays_absent, no_import in cases:
            with self.subTest(name):
                for path, content in pristine.items():
                    path.write_bytes(content)
                self.import_check.reset_mock()
                tamper()
                with self.assertRaisesRegex(ValueError, message):
                    native.install(self.root, self.artifact, commit)
                if stays_absent:
                    self.assertFalse(self.extension.exists(), name)
                if no_import:
                    self.import_check.assert_not_called()


if __name__ == "__main__":
    unittest.main()
