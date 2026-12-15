"""Regression checks for formal pass currency and campaign outcome attribution."""


import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import _paths  # noqa: F401
import adversarial
import formal_receipts
import proofs


class FormalReceiptsTest(unittest.TestCase):
    def test_freshness_covers_unlisted_helper_models_and_trust(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            contents = {
                "tools/evidence-analyzer/pin.toml": 'release = "test"\ncommit = "test"\n',
                "crates/library/src/helper.rs": "fn helper() {}\n",
                "assurance/proofs/rust/ImportedModel.lean": "def modeled := true\n",
                "crates/library/Cargo.toml": '[package]\nname = "library"\n',
                "crates/library/src/lib.rs": "mod helper;\n",
                ".cargo/config.toml": "cargo options",
            }
            for relative in (*formal_receipts.RUST_FILES, *formal_receipts.RECIPE_FILES,
                             "assurance/proofs/toolchain.toml", "assurance/proofs/Antecedent.lean",
                             "assurance/proofs/lean-toolchain", "assurance/proofs/lakefile.toml",
                             "assurance/proofs/lake-manifest.json", "assurance/proofs/Antecedent/Proof.lean"):
                contents[relative] = "build input"
            contents["Cargo.toml"] = '[workspace]\nmembers = ["crates/library"]\n'
            for relative, body in contents.items():
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(body, encoding="utf-8")
            record = {"id": "test", "trusted": ["reviewed model"],
                      "checks": [{"kind": "verified_implementation",
                                   "rust_items": [{"file": "crates/library/src/lib.rs", "items": ["x"]}]}]}
            checker = formal_receipts.evidence.Checker(root)
            manifest = formal_receipts.manifest(record, "a" * 40, {"lean+aeneas": "test"}, checker)
            (root / "parity").mkdir(exist_ok=True)
            formal_receipts.publish(root, [manifest])
            self.assertEqual(formal_receipts.check(root, [record]), [])
            (root / "README.md").write_text("unrelated", encoding="utf-8")
            self.assertEqual(formal_receipts.check(root, [record]), [])
            for relative, diagnostic in (("crates/library/src/helper.rs", "tree:crates/library/src"),
                                         ("crates/library/Cargo.toml", "file:crates/library/Cargo.toml"),
                                         (".cargo/config.toml", "tree:.cargo"),
                                         ("assurance/proofs/rust/ImportedModel.lean", "tree:assurance/proofs/rust")):
                with self.subTest(relative=relative):
                    path = root / relative
                    path.write_text("changed", encoding="utf-8")
                    self.assertIn(diagnostic, " ".join(formal_receipts.check(root, [record])))
                    path.write_text(contents[relative], encoding="utf-8")
            changed = dict(record, trusted=["stronger assumption"])
            self.assertIn("manifest does not bind", " ".join(formal_receipts.check(root, [changed])))

            recipe = root / formal_receipts.RECIPE_FILES[0]
            recipe.write_text("equivalent recipe", encoding="utf-8")
            checker = formal_receipts.evidence.Checker(root)
            address = checker.pass_index["pass:formal:test"]
            fingerprint = formal_receipts.carry_fingerprint(
                checker, record, address, formal_receipts.inputs(checker, record)
            )
            (root / formal_receipts.CARRIES).write_text(
                f'[carry.test]\nfrom_receipt = "{address}"\nto_fingerprint = "{fingerprint}"\n'
                'reason = "reviewed recipe"\nauthor = "Reviewer"\n', encoding="utf-8",
            )
            self.assertEqual(formal_receipts.check(root, [record]), [])
            recipe.write_text("different recipe", encoding="utf-8")
            self.assertIn("input_changed", " ".join(formal_receipts.check(root, [record])))

            model = "crates/library/src/helper.rs"
            spec = {"id": "model", "checks": [{"kind": "machine_checked_proof",
                                               "model_items": [{"file": model}]}]}
            checker = formal_receipts.evidence.Checker(root)
            formal_receipts.publish(root, [
                formal_receipts.manifest(spec, "b" * 40, {"lean": "test"}, checker)
            ])
            self.assertEqual(formal_receipts.check(root, [spec]), [])
            (root / model).write_text("different production model", encoding="utf-8")
            self.assertIn(f"file:{model}", " ".join(formal_receipts.check(root, [spec])))

    def test_trace_replay_is_not_a_model_proof_and_binds_its_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rid = "ledger.machine_traces"
            replay = formal_receipts.REPLAYS[rid]
            generator = f"assurance/proofs/{replay.generator}"
            scope = {"name": "parents", "alphabet": ["one", "two"], "length": 1,
                     "prefix": ["seed"], "records": [[-1, -1, "ok"], [0, 0, "ok"], [0, 1, "ok"]]}
            contents = {
                "tools/evidence-analyzer/pin.toml": 'release = "test"\ncommit = "test"\n',
                replay.fixture: json.dumps({"scopes": [scope]}),
                replay.runner: "".join(f"#[test]\nfn {name}() {{}}\n" for name in replay.tests),
            }
            for relative in (*formal_receipts.RECIPE_FILES, *formal_receipts.RUST_FILES,
                             *replay.adapters, generator, "crates/library/src/lib.rs", ".cargo/config.toml",
                             "assurance/replay/Cargo.toml", "assurance/replay/Cargo.lock",
                             "assurance/proofs/toolchain.toml", "assurance/proofs/Antecedent.lean",
                             "assurance/proofs/lean-toolchain", "assurance/proofs/lakefile.toml",
                             "assurance/proofs/lake-manifest.json", "assurance/proofs/Antecedent/Proof.lean"):
                contents[relative] = "build input"
            for relative, body in contents.items():
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(body, encoding="utf-8")
            (root / "Cargo.toml").write_text("[workspace]\n")
            (root / "crates/library/Cargo.toml").write_text('[package]\nname = "library"\n')
            package = root / replay.package
            package.mkdir(parents=True)
            (package / "Cargo.toml").write_text(
                '[[test]]\nname = "ledger_machine_replay"\n'
                'path = "../../adversarial/tests/ledger_machine_replay.rs"\n'
                '[dependencies]\nlibrary = { path = "../../../crates/library" }\n'
            )
            check = {
                "kind": "trace_replay",
                "tool": "replay",
                "files": [generator, replay.fixture, *replay.adapters],
                "replay_test": replay.runner,
                "scopes": [{"name": "parents", "alphabet": 2, "length": 1, "prefix": 1}],
            }
            record = {"id": rid, "checks": [check]}
            self.assertEqual(proofs._trace_replay_errors(root, rid, check), [])
            manifest = package / "Cargo.toml"
            original = manifest.read_text()
            manifest.write_text(original.replace("ledger_machine_replay.rs", "other.rs"))
            self.assertIn("must compile", " ".join(proofs._trace_replay_errors(root, rid, check)))
            manifest.write_text(original)
            proved = dict(check, theorems=["Antecedent.LedgerMachine.inv_empty"])
            self.assertIn("not a proof", " ".join(proofs._trace_replay_errors(root, rid, proved)))
            wrong = dict(check, replay_test="assurance/adversarial/tests/composition_replay.rs")
            self.assertIn("wrong replay target", " ".join(proofs._trace_replay_errors(root, rid, wrong)))
            scope["records"].pop(0)
            (root / replay.fixture).write_text(json.dumps({"scopes": [scope]}), encoding="utf-8")
            self.assertIn("prefix", " ".join(proofs._trace_replay_errors(root, rid, check)))
            (root / replay.fixture).write_text(contents[replay.fixture], encoding="utf-8")
            checker = formal_receipts.evidence.Checker(root)
            run = {"lean": "test", "cargo": "test", "selection": replay.selection()}
            formal_receipts.publish(root, [
                formal_receipts.manifest(record, "c" * 40, {"replay": json.dumps(run)}, checker)
            ])
            self.assertEqual(formal_receipts.check(root, [record]), [])
            (root / "README.md").write_text("unrelated", encoding="utf-8")
            self.assertEqual(formal_receipts.check(root, [record]), [])
            for relative in (generator, replay.fixture, *replay.adapters, replay.runner,
                             "crates/library/src/lib.rs", "assurance/replay/Cargo.lock"):
                with self.subTest(relative=relative):
                    (root / relative).write_text("changed", encoding="utf-8")
                    self.assertIn("input_changed", " ".join(formal_receipts.check(root, [record])))
                    (root / relative).write_text(contents[relative], encoding="utf-8")
            run["selection"]["passed"] = 0
            self.assertFalse(formal_receipts.replay_matches(rid, json.dumps(run)))

    def test_replays_require_regeneration_and_every_selected_rust_test(self):
        for rid, replay in formal_receipts.REPLAYS.items():
            with self.subTest(rid=rid), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                fixture = root / replay.fixture
                fixture.parent.mkdir(parents=True, exist_ok=True)
                fixture.write_text("current", encoding="utf-8")

                def invoke(cmd, cwd):
                    if cmd[:2] in (["lake", "exe"], ["lake", "env"]) and "--version" not in cmd:
                        Path(cmd[-1]).write_text("current", encoding="utf-8")
                    if cmd[:2] == ["cargo", "test"]:
                        self.assertIn("--exact", cmd)
                        self.assertEqual(tuple(cmd[-len(replay.tests):]), replay.tests)
                        if replay.facade:
                            self.assertEqual(cwd, root)
                            self.assertIn("--lib", cmd)
                            self.assertEqual(cmd[cmd.index("--features") + 1], "development")
                        else:
                            self.assertEqual(cwd, root / replay.package)
                            self.assertEqual(cmd[cmd.index("--test") + 1], Path(replay.runner).stem)
                        return output
                    return "tool version"

                with patch.object(proofs, "_invoke", side_effect=invoke):
                    lines = "".join(f"test {test} ... ok\n" for test in replay.tests)
                    summary = f"test result: ok. {len(replay.tests)} passed; 0 failed; 0 ignored;"
                    output = lines + summary
                    run = proofs._replay_phase(root, rid)
                    self.assertTrue(formal_receipts.replay_matches(rid, run))
                    for output in ("test result: ok. 0 passed; 0 failed; 0 ignored;",
                                   lines.replace(replay.tests[0], "other") + summary,
                                   lines.replace("... ok", "... ignored", 1) + summary,
                                   lines + summary.replace("0 ignored", "1 ignored")):
                        with self.assertRaisesRegex(ValueError, "observed"):
                            proofs._replay_phase(root, rid)
                    fixture.write_text("stale", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "stale generated fixture"):
                        proofs._replay_phase(root, rid)
                record = {"id": rid, "checks": [{"kind": "trace_replay"}]}
                self.assertEqual(proofs._record_failures(record, {"lean": "proved"}, {}), [f"replay:{rid}"])

    def test_lean_lint_handles_nested_comments_and_strings(self):
        source = '''/- /- sorry -/ still comment -/
def message := "-- a string /-"
theorem p : True := by sorry
'''
        matches = list(proofs.UNPROVED.finditer(proofs._lean_code(source)))
        self.assertEqual([match.start() for match in matches], [source.rindex("sorry")])

    def test_translation_setup_failure_is_not_detection(self):
        names = ["AntecedentRust.Framing"]
        self.assertEqual(adversarial._outcomes("aeneas", "translator failed", 1, names),
                         {names[0]: "not run"})
        self.assertEqual(adversarial._outcomes(
            "aeneas", "AntecedentRust/Framing.lean:32:1: error: unsolved goals", 1, names
        ), {names[0]: "failed"})


if __name__ == "__main__":
    unittest.main()
