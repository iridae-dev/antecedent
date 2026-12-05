"""Build-only diagnostic tests; no scientific target is run or recorded."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import nix_evidence_build as build
from nix_artifact_identity import ArtifactIdentityError

TOY = [{"crate": "toy", "kind": "lib", "name": "", "features": []}]


class BuildOnlyTest(unittest.TestCase):
    def test_toolchain_requires_pinned_compiler_and_reviewed_host(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pin = root / "tools/evidence-analyzer/pin.toml"
            pin.parent.mkdir(parents=True)
            pin.write_text('release = "1.85.1"\ncommit = "abc"\n', encoding="utf-8")
            out = root / "out"
            out.mkdir()
            (out / "cargo-version").write_text("cargo 1.97.0 (test)\n", encoding="utf-8")
            version = out / "rustc-version"
            version.write_text("release: 1.85.1\ncommit-hash: abc\nhost: aarch64-apple-darwin\n", encoding="utf-8")
            self.assertEqual(build._versions(root, out)["host"], "aarch64-apple-darwin")
            version.write_text("release: 1.85.1\ncommit-hash: abc\nhost: x86_64-unknown-linux-gnu\n", encoding="utf-8")
            self.assertEqual(build._versions(root, out)["host"], "x86_64-unknown-linux-gnu")
            version.write_text("release: 1.85.1\ncommit-hash: abc\nhost: x86_64-apple-darwin\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "compiler"):
                build._versions(root, out)

    def test_target_features_use_the_stable_scientific_manifest_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "crates/toy"
            package.mkdir(parents=True)
            (package / "Cargo.toml").write_text(
                '[package]\nname = "toy"\nversion = "0.1.0"\n'
                '[features]\na = []\nb = []\n'
                '[package.metadata.verification-test-features]\nsuite = ["b", "a"]\n', encoding="utf-8")
            self.assertEqual(build._target_features(root, "toy", "test", "suite"), ["a", "b"])
            with self.assertRaises(ValueError):
                build._target_features(root, "../bad", "test", "suite")

    def test_build_requests_offline_local_rebuild_and_refuses_untrusted_overrides(self):
        commands = []
        def fake_run(argv, **kwargs):
            commands.append(argv)
            return SimpleNamespace(returncode=0, stdout="/nix/store/output\n", stderr="")
        recorded = []
        with patch.object(build.subprocess, "run", side_effect=fake_run), \
             patch.object(build, "_reproducibility_key", return_value="key"), \
             patch.object(build, "_reproduced", return_value=set()), \
             patch.object(build, "_record_reproduced", side_effect=lambda root, key: recorded.append(key)):
            self.assertEqual(build._build(Path("/repo"), "/nix/store/source", TOY, "/nix/store/deps",
                                          check_reproducible=True), "/nix/store/output")
        # A new recipe or lock rebuilds the evidence derivation once and records it.
        self.assertEqual(len(commands), 2)
        self.assertIn("--offline", commands[0])
        self.assertEqual(json.loads(commands[0][commands[0].index("targetsJson") + 1]), TOY)
        self.assertIn("/nix/store/deps", commands[0][commands[0].index("depsSrc") + 1])
        self.assertIn("--rebuild", commands[1])
        self.assertNotIn("run", commands[1])
        self.assertEqual(recorded, ["key"])
        commands.clear()
        with patch.object(build.subprocess, "run", side_effect=fake_run), \
             patch.object(build, "_reproducibility_key", return_value="key"), \
             patch.object(build, "_reproduced", return_value={"key"}):
            build._build(Path("/repo"), "/nix/store/source", TOY, "/nix/store/deps", check_reproducible=True)
        # Already reproduced for this recipe and lock: one build, no rebuild.
        self.assertEqual(len(commands), 1)
        commands.clear()
        with patch.object(build.subprocess, "run", side_effect=fake_run), \
             patch.object(build, "_reproduced", return_value=set()):
            build._build(Path("/repo"), "/nix/store/source", TOY, "/nix/store/deps")
        # Not requested: one build.
        self.assertEqual(len(commands), 1)
        with (
            patch.object(build.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="/nix/store/output", stderr="warning: ignoring untrusted setting")),
            self.assertRaisesRegex(ValueError, "untrusted"),
        ):
            build._build(Path("/repo"), "/nix/store/source", TOY)
        # A failed build reports the derivation's log tail, not only its exit status.
        failed = SimpleNamespace(returncode=1, stdout="", stderr="error: builder failed\nerror[E0425]: in crate toy")
        with (
            patch.object(build.subprocess, "run", return_value=failed),
            self.assertRaisesRegex(RuntimeError, r"exit 1\):\n(.|\n)*E0425"),
        ):
            build._build(Path("/repo"), "/nix/store/source", TOY)

    def test_compiler_graph_must_match_the_selected_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = {"id": "path+fixture#toy@0.1.0", "name": "toy", "version": "0.1.0",
                       "source": None, "manifest_path": str(root / "Cargo.toml")}
            unit = {"pkg_id": package["id"], "target": {"name": "toy", "kind": ["lib"],
                    "src_path": str(root / "src/lib.rs")}, "dependencies": [], "features": ["f"],
                    "mode": "test", "platform": None, "profile": {}}
            target = root / "targets/toy/lib/lib"
            target.mkdir(parents=True)
            (target / "cargo-metadata.json").write_text(json.dumps({"packages": [package]}), encoding="utf-8")
            (target / "cargo-unit-graph.json").write_text(json.dumps({"version": 1, "roots": [0], "units": [unit]}), encoding="utf-8")
            self.assertEqual(len(build._compiler_graph(root, "toy", "lib", "", ["f"])["units"]), 1)
            other = root / "targets/other/lib/lib"
            other.mkdir(parents=True)
            for name in ("cargo-metadata.json", "cargo-unit-graph.json"):
                (other / name).write_bytes((target / name).read_bytes())
            with self.assertRaisesRegex(ValueError, "does not match"):
                build._compiler_graph(root, "other", "lib", "", [])

    def test_build_result_never_authorizes_evidence(self):
        source = {"commit": "abc", "store_path": "/nix/store/source", "nar_hash": "nar"}
        artifact = {"source_nar_hash": "nar", "sandbox_verified": False}
        with patch.object(build, "_target_features", return_value=[]), \
             patch.object(build, "earning_platform", return_value=build.PLATFORMS["aarch64-apple-darwin"]), \
             patch.object(build, "require_sandbox"), \
             patch.object(build, "materialize_committed_source", return_value={"commit": "abc"}), \
             patch.object(build, "import_committed_snapshot", return_value=source), \
             patch.object(build, "verify_committed_snapshot") as verify, \
             patch.object(build, "write_deps_source"), \
             patch.object(build, "import_deps_source", return_value="/nix/store/deps"), \
             patch.object(build, "_build", return_value="/nix/store/output"), \
             patch.object(build, "inspect_artifact", return_value=artifact), \
             patch.object(build, "_versions", return_value={"rustc": "1.85.1"}), \
             patch.object(build, "_compiler_graph", return_value={"roots": [0], "units": [{}]}), \
             patch.object(build, "_require_in_place"), \
             patch.object(build, "recheck_artifact") as recheck:
            result = build.build_committed_target(Path("/repo"), "toy", "lib")
        self.assertFalse(result["evidence_authorized"])
        self.assertFalse(result["sandbox_verified"])
        self.assertEqual(verify.call_count, 2)
        recheck.assert_called_once()

    def test_several_targets_share_one_derivation_and_keep_their_own_records(self):
        source = {"commit": "abc", "store_path": "/nix/store/source", "nar_hash": "nar"}

        def artifact(root, output, source_path, crate, kind, name, features, build_targets,
                     deps_source, deps_targets, recipes):
            self.assertEqual(recipes, build.RECIPE_FILES)
            self.assertEqual(len(build_targets), 2)
            self.assertEqual(deps_source, "/nix/store/deps")
            self.assertEqual(len(deps_targets), 3)
            return {"source_nar_hash": "nar", "sandbox_verified": False, "crate": crate}
        with patch.object(build, "_target_features", return_value=[]), \
             patch.object(build, "earning_platform", return_value=build.PLATFORMS["aarch64-apple-darwin"]), \
             patch.object(build, "require_sandbox"), \
             patch.object(build, "materialize_committed_source", return_value={"commit": "abc"}), \
             patch.object(build, "import_committed_snapshot", return_value=source), \
             patch.object(build, "verify_committed_snapshot"), \
             patch.object(build, "write_deps_source"), \
             patch.object(build, "import_deps_source", return_value="/nix/store/deps"), \
             patch.object(build, "_build", return_value="/nix/store/output") as derivation, \
             patch.object(build, "inspect_artifact", side_effect=artifact), \
             patch.object(build, "_versions", return_value={"rustc": "1.85.1"}), \
             patch.object(build, "_compiler_graph", return_value={"roots": [0], "units": [{}]}), \
             patch.object(build, "_require_in_place"), \
             patch.object(build, "recheck_artifact"):
            result = build.build_committed_targets(Path("/repo"), [("b", "test", "t"), ("a", "lib", ""), ("a", "lib", "")],
                                                   deps_targets=[("c", "lib", "")])
        derivation.assert_called_once()
        self.assertEqual(sorted(result), [("a", "lib", ""), ("b", "test", "t")])
        self.assertEqual(result[("b", "test", "t")]["artifact"]["crate"], "b")

    def test_a_verification_subset_reuses_a_verified_nix_output(self):
        source = {"commit": "abc", "store_path": "/nix/store/source", "nar_hash": "nar"}
        artifact = {"source_nar_hash": "nar", "sandbox_verified": False}
        compiled = [*TOY, {"crate": "other", "kind": "lib", "name": "", "features": []}]
        with (
            patch.object(build, "_target_features", return_value=[]),
            patch.object(build, "earning_platform", return_value=build.PLATFORMS["aarch64-apple-darwin"]),
            patch.object(build, "require_sandbox"),
            patch.object(build, "materialize_committed_source", return_value={"commit": "abc"}),
            patch.object(build, "import_committed_snapshot", return_value=source),
            patch.object(build, "verify_committed_snapshot"),
            patch.object(build, "write_deps_source"),
            patch.object(build, "import_deps_source", return_value="/nix/store/deps"),
            patch.object(build, "_reproducibility_key", return_value="recipe"),
            patch.object(build, "_recent_build", return_value=("/nix/store/cached", compiled)),
            patch.object(build, "_versions", return_value={}),
            patch.object(build, "_compiler_graph", return_value={}),
            patch.object(build, "_require_in_place"),
            patch.object(build, "recheck_artifact"),
            patch.object(build, "_remember_build"),
            patch.object(build, "validate_units") as audit_sibling,
            patch.object(build, "_build", return_value="/nix/store/new") as run_build,
            patch.object(build, "inspect_artifact", return_value=artifact) as inspect,
        ):
            wanted = [("toy", "lib", "")]
            result = build.build_committed_targets(Path("/repo"), wanted, reuse_built_targets=True)
            self.assertEqual(list(result), wanted)
            run_build.assert_not_called()
            self.assertEqual(inspect.call_args.args[1], "/nix/store/cached")
            self.assertEqual(inspect.call_args.kwargs["build_targets"], compiled)
            audit_sibling.assert_called_once()
            inspect.side_effect = [ArtifactIdentityError("stale hint"), artifact]
            result = build.build_committed_targets(Path("/repo"), wanted, reuse_built_targets=True)
            self.assertEqual(list(result), wanted)
            run_build.assert_called_once()
            self.assertEqual(inspect.call_args.args[1], "/nix/store/new")
            self.assertEqual(inspect.call_args.kwargs["build_targets"], TOY)

    def test_a_partial_selection_reuses_the_smallest_remembered_superset_build(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "nix" / "store"
            outputs = {}
            for name in ("full", "half", "other"):
                outputs[name] = store / name
                outputs[name].mkdir(parents=True)
            def target(name):
                return {"crate": "c", "kind": "test", "name": name, "features": []}
            full = [target(n) for n in ("a", "b", "c", "d")]
            with patch.object(build, "STORE", store):
                build._remember_build(root, "scope", str(outputs["full"]), full)
                build._remember_build(root, "scope", str(outputs["half"]), full[:2])
                build._remember_build(root, "other-scope", str(outputs["other"]), full)
                self.assertEqual(build._recent_build(root, "scope", [target("a")])[0], str(outputs["half"]))
                self.assertEqual(build._recent_build(root, "scope", [target("c")])[0], str(outputs["full"]))
                self.assertIsNone(build._recent_build(root, "scope", [target("z")]))
                self.assertIsNone(build._recent_build(root, "missing", [target("a")]))
                for n in range(build.RECENT_BUILDS_KEPT + 3):
                    build._remember_build(root, f"s{n}", str(outputs["other"]), full)
            self.assertEqual(len(json.loads((root / build.RECENT_BUILD).read_text(encoding="utf-8"))),
                             build.RECENT_BUILDS_KEPT)

    def test_the_dependency_build_lists_every_verification_and_measurement_target(self):
        import measurement_runner
        import verification_records
        rows = [{"r": 1}, {"r": 2}]
        infos = [{"lang": "rust", "crate": "a", "target": ["--lib"]},
                 {"lang": "rust", "crate": "a", "target": ["--test", "v"]}]
        with (
            patch.object(verification_records, "all_verification_rows", return_value=rows),
            patch.object(verification_records, "locate", side_effect=infos),
            patch.object(measurement_runner, "build_features",
                         return_value={("a", "test", "m"): ["development", "measurement-internal"]}),
        ):
            targets, features = build.evidence_deps_targets(Path("/repo"), groups=[])
        self.assertEqual(targets, [("a", "lib", ""), ("a", "test", "m"), ("a", "test", "v")])
        self.assertEqual(features, {("a", "test", "m"): ["development", "measurement-internal"]})

    def test_a_long_stage_reports_its_progress_while_it_runs(self):
        import contextlib
        import io
        import time
        out = io.StringIO()
        with (
            patch.object(build.Progress, 'interval', 0.01),
            contextlib.redirect_stdout(out),
            build.Progress('stage', lambda: '3/9 done'),
        ):
            time.sleep(0.08)
        lines = out.getvalue().splitlines()
        self.assertEqual(lines[0], "evidence build: stage")
        self.assertTrue(any("3/9 done" in line for line in lines[1:-1]))
        self.assertIn("done in", lines[-1])

    def test_a_running_nix_build_names_the_derivation_it_builds(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "nix.log"
            log.write_text("building '/nix/store/" + "a" * 32 + "-antecedent-evidence-deps-0.drv'...\n",
                           encoding="utf-8")
            self.assertIn("dependencies", build._nix_stage(log))
            with log.open("a", encoding="utf-8") as stream:
                stream.write("building '/nix/store/" + "b" * 32 + "-antecedent-evidence-targets-0.drv'...\n")
            self.assertIn("workspace", build._nix_stage(log))

    def test_a_weak_sandbox_refuses_before_the_derivation(self):
        with (
            patch.object(build, 'earning_platform', return_value=build.PLATFORMS['aarch64-apple-darwin']),
            patch.object(build, 'require_sandbox', side_effect=ValueError('sandbox')),
            patch.object(build, 'materialize_committed_source') as source,
            self.assertRaisesRegex(ValueError, 'sandbox'),
        ):
            build.build_committed_targets(Path("/repo"), [("a", "lib", "")])
        source.assert_not_called()


if __name__ == "__main__":
    unittest.main()
