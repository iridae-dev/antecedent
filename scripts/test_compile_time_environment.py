"""Checks of untracked Cargo configuration and compile-time overrides."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from compile_time_environment import noncanonical_compile_environment


class CompileTimeEnvironmentTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "parent" / "project"
        self.root.mkdir(parents=True)
        self.home = Path(self.temp.name) / "home"
        self.home.mkdir()
        self.env = {"HOME": str(self.home), "PATH": "/usr/bin"}

    def test_canonical_environment_and_tracked_project_config_are_allowed(self):
        config = self.root / ".cargo" / "config.toml"
        config.parent.mkdir()
        config.write_text('[resolver]\nincompatible-rust-versions = "fallback"\n', encoding="utf-8")
        env = self.env | {"RUSTFLAGS": "-D warnings", "CARGO_PROFILE_TEST_OPT_LEVEL": "2"}
        self.assertEqual(noncanonical_compile_environment(self.root, env), [])

    def test_native_build_overrides_are_rejected_without_values(self):
        # (name, overrides, rejected names, allowed names, value fragments that must not leak)
        cases = [
            (
                "compiler, native and python overrides",
                {
                    "RUSTC_WRAPPER": "/secret/wrapper", "CC": "my-cc", "PYO3_PYTHON": "python",
                    "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER": "linker", "SDKROOT": "sdk",
                },
                ("RUSTC_WRAPPER", "CC", "PYO3_PYTHON", "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER", "SDKROOT"),
                (),
                ("/secret/wrapper",),
            ),
            (
                "zstd cannot select an ambient pkg-config",
                {"ZSTD_SYS_USE_PKG_CONFIG": "1"},
                ("ZSTD_SYS_USE_PKG_CONFIG",),
                (),
                (),
            ),
            (
                "libc build overrides",
                dict.fromkeys(("LIBC_CI", "LIBC_BUILD_VERBOSE", "RUST_LIBC_UNSTABLE_FREEBSD_VERSION"), "1"),
                ("LIBC_CI", "LIBC_BUILD_VERBOSE", "RUST_LIBC_UNSTABLE_FREEBSD_VERSION"),
                (),
                (),
            ),
            (
                "target-prefixed native overrides",
                {
                    "HOST_CC": "private compiler", "TARGET_CFLAGS": "private flags",
                    "HOST_ARFLAGS": "private ar flags", "CRATE_CC_NO_DEFAULTS": "1",
                    "NVCC": "private nvcc", "CXXSTDLIB": "private library",
                    "HOST_UNRELATED": "allowed", "TARGET_UNRELATED": "allowed",
                },
                ("HOST_CC", "TARGET_CFLAGS", "HOST_ARFLAGS", "CRATE_CC_NO_DEFAULTS", "NVCC", "CXXSTDLIB"),
                ("HOST_UNRELATED", "TARGET_UNRELATED"),
                ("private",),
            ),
        ]
        for name, overrides, rejected, allowed, secrets in cases:
            with self.subTest(name):
                issues = noncanonical_compile_environment(self.root, self.env | overrides)
                for variable in rejected:
                    self.assertIn(f"environment override {variable}", issues, name)
                for variable in allowed:
                    self.assertNotIn(f"environment override {variable}", issues, name)
                for secret in secrets:
                    self.assertNotIn(secret, str(issues), name)

    def test_parent_and_cargo_home_configs_are_rejected(self):
        parent_config = self.root.parent / ".cargo" / "config.toml"
        home_config = self.home / ".cargo" / "config"
        for path in (parent_config, home_config):
            path.parent.mkdir(parents=True)
            path.write_text('', encoding="utf-8")
        issues = noncanonical_compile_environment(self.root, self.env)
        self.assertIn(f"ambient Cargo config {parent_config.resolve()}", issues)
        self.assertIn(f"ambient Cargo config {home_config}", issues)

    def test_missing_or_symlinked_ambient_config_and_cargo_home_override(self):
        other = Path(self.temp.name) / "other"
        other.mkdir()
        (other / "config.toml").symlink_to(other / "missing")
        issues = noncanonical_compile_environment(self.root, self.env | {"CARGO_HOME": str(other)})
        self.assertIn("environment override CARGO_HOME", issues)
        self.assertIn(f"ambient Cargo config {other / 'config.toml'}", issues)


if __name__ == "__main__":
    unittest.main()
