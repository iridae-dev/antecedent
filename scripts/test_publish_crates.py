"""Exercise release dependency validation without registry access or uploads."""

import json
import os
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

import set_version
from _repo import workspace_package_version

VERSION = workspace_package_version()
STALE = "0.1.0"


class PublishVersionTests(unittest.TestCase):
    def run_gate(
        self,
        requirement: str,
        kind: str | None = None,
        *,
        self_version: str | None = None,
        self_dependency: bool = False,
        private_dependency: bool = False,
        mode: str = "--dry-run",
        separate_source: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        packages = [
            {
                "id": "core",
                "name": "antecedent-core",
                "version": VERSION,
                "dependencies": [],
            },
            {
                "id": "consumer",
                "name": "antecedent-consumer",
                "version": VERSION,
                "dependencies": [
                    {
                        "name": "antecedent-consumer" if self_dependency else "antecedent-core",
                        "req": requirement,
                        "kind": kind,
                    }
                ],
            },
        ]
        if private_dependency:
            packages[0]["publish"] = []
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "consumer.toml"
            self_spec = 'path = "."'
            if self_version is not None:
                self_spec += f', version = "{self_version}"'
            manifest.write_text(
                f"[dev-dependencies]\n{'antecedent-core' if private_dependency else 'antecedent-consumer'} = {{ {self_spec} }}\n",
                encoding="utf-8",
            )
            packages[1]["manifest_path"] = str(manifest)
            cargo = Path(directory) / "cargo"
            cargo.write_text(
                "#!/usr/bin/env python3\nimport os, sys\n"
                'if "PUBLISH_TEST_SOURCE" in os.environ:\n'
                '    assert os.path.samefile(os.getcwd(), os.environ["PUBLISH_TEST_SOURCE"])\n'
                'if sys.argv[1] == "metadata":\n'
                '    print(os.environ["PUBLISH_TEST_METADATA"])\n'
                'elif sys.argv[1] == "publish":\n'
                '    print("TEST_PACKAGE_VERIFIED", " ".join(sys.argv[1:]))\n'
                "else:\n"
                '    sys.exit("unexpected cargo invocation")\n',
                encoding="utf-8",
                newline="\n",
            )
            cargo.chmod(0o755)
            env = os.environ.copy()
            env["PATH"] = directory + os.pathsep + env["PATH"]
            env["PUBLISH_TEST_METADATA"] = json.dumps(
                {"packages": packages, "workspace_members": ["core", "consumer"]}
            )
            arguments = [mode]
            if separate_source:
                source = Path(directory) / "release-source"
                source.mkdir()
                (source / "Cargo.toml").write_text(
                    f'[workspace.package]\nversion = "{VERSION}"\n', encoding="utf-8"
                )
                env["PUBLISH_TEST_SOURCE"] = str(source)
                arguments += ["--source", str(source), "--allow-dirty"]
            if mode == "--execute":
                curl = Path(directory) / "curl"
                curl.write_text(
                    "#!/usr/bin/env python3\nimport sys\n"
                    'print("200" if "/antecedent-core/" in sys.argv[-1] else "404")\n',
                    encoding="utf-8",
                    newline="\n",
                )
                curl.chmod(0o755)
                env["CARGO_REGISTRY_TOKEN"] = "test-token"
                env["PUBLISH_SLEEP_SECS"] = "0"
                env["PUBLISH_RETRY_SECS"] = "0"
            return subprocess.run(
                [
                    "bash",
                    str(Path(__file__).with_name("publish_crates.sh")),
                    *arguments,
                ],
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )

    def test_current_internal_version_packages_in_dependency_order(self) -> None:
        result = self.run_gate(f"^{VERSION}")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--dry-run --allow-dirty -p antecedent-core -p antecedent-consumer", result.stdout)
        self.assertEqual(result.stdout.count("TEST_PACKAGE_VERIFIED"), 1)
        self.assertIn("2 crate packages verified", result.stdout)
        self.assertLess(
            result.stdout.index("-p antecedent-core"),
            result.stdout.index("-p antecedent-consumer"),
        )

    def test_dependency_shapes_that_cannot_be_published_refuse(self) -> None:
        refused = "TEST_PACKAGE_VERIFIED"
        cases = [
            # (case, gate arguments, gate keywords, expected stderr, refuses before any packaging)
            ("outdated runtime dependency", (f"^{STALE}",), {}, "internal dependency version mismatch", True),
            ("outdated versioned dev dependency", (f"^{STALE}", "dev"), {}, f"expected ^{VERSION}", False),
            (
                "versioned self dev dependency",
                (f"^{VERSION}", "dev"),
                {"self_version": VERSION, "self_dependency": True},
                "versioned self dev dependency must be path-only",
                True,
            ),
            (
                "explicit wildcard self dev dependency",
                ("*", "dev"),
                {"self_version": "*", "self_dependency": True},
                "versioned self dev dependency must be path-only",
                True,
            ),
            (
                "versioned private dev dependency",
                (f"^{VERSION}", "dev"),
                {"private_dependency": True},
                "unpublished dependency antecedent-core",
                True,
            ),
            (
                "private runtime dependency",
                ("*", None),
                {"private_dependency": True},
                "path-only dev dependency",
                True,
            ),
            (
                "private build dependency",
                ("*", "build"),
                {"private_dependency": True},
                "path-only dev dependency",
                True,
            ),
            (
                "wildcard private dev dependency",
                ("*", "dev"),
                {"private_dependency": True, "self_version": "*"},
                "versioned unpublished dev dependency must be path-only",
                True,
            ),
        ]
        for case, arguments, keywords, message, before_packaging in cases:
            with self.subTest(case=case):
                result = self.run_gate(*arguments, **keywords)
                self.assertNotEqual(result.returncode, 0, case)
                self.assertIn(message, result.stderr, case)
                if before_packaging:
                    self.assertNotIn(refused, result.stdout, case)

    def test_path_only_dev_dependencies_are_omitted_and_allowed(self) -> None:
        cases = [
            # (case, gate keywords, expected stdout fragments, absent stdout fragments)
            ("unpublished path-only dev dependency", {}, [], []),
            ("path-only self dev dependency", {"self_dependency": True}, ["2 crate packages verified"], []),
            (
                "path-only private dev dependency",
                {"private_dependency": True},
                ["1 crate packages verified"],
                ["-p antecedent-core"],
            ),
        ]
        for case, keywords, present, absent in cases:
            with self.subTest(case=case):
                result = self.run_gate("*", "dev", **keywords)
                self.assertEqual(result.returncode, 0, result.stderr)
                for fragment in present:
                    self.assertIn(fragment, result.stdout, case)
                for fragment in absent:
                    self.assertNotIn(fragment, result.stdout, case)

    def test_execute_skips_published_crates_and_verifies_missing_crate(self) -> None:
        for separate_source in (False, True):
            case = "recovery from a separate source" if separate_source else "in-tree execute"
            with self.subTest(case=case):
                result = self.run_gate(f"^{VERSION}", mode="--execute", separate_source=separate_source)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("published=1 skipped=1", result.stdout)
                if separate_source:
                    self.assertIn("--allow-dirty", result.stdout)
                else:
                    self.assertIn(
                        "TEST_PACKAGE_VERIFIED publish -p antecedent-consumer --locked",
                        result.stdout,
                    )
                    self.assertNotIn("--allow-dirty", result.stdout)


class ReleaseVersionBumpTests(unittest.TestCase):
    def test_next_release_updates_workspace_pins_and_keeps_private_helper_path_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "Cargo.toml").write_text(
                '[workspace.package]\nversion = "9.8.7"\n'
                "[workspace.dependencies]\n"
                'antecedent-core = { version = "9.8.7", path = "crates/antecedent-core" }\n'
                'antecedent-test-support = { path = "crates/antecedent-test-support" }\n',
                encoding="utf-8",
            )
            (root / "python/antecedent").mkdir(parents=True)
            (root / "python/pyproject.toml").write_text(
                '[project]\nversion = "9.8.7"\n', encoding="utf-8"
            )
            (root / "python/antecedent/__init__.py").write_text(
                "from ._native import __version__ as __version__\n", encoding="utf-8"
            )
            with (
                patch.object(set_version, "ROOT", root),
                patch.object(set_version, "apply_release_snippets"),
                patch.object(set_version.subprocess, "check_call"),
            ):
                set_version.main(["set_version.py", "9.8.8", "0"])
            manifest = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
            self.assertEqual(manifest["workspace"]["package"]["version"], "9.8.8")
            self.assertEqual(
                manifest["workspace"]["dependencies"]["antecedent-core"]["version"],
                "9.8.8",
            )
            self.assertEqual(
                manifest["workspace"]["dependencies"]["antecedent-test-support"],
                {"path": "crates/antecedent-test-support"},
            )


if __name__ == "__main__":
    unittest.main()
