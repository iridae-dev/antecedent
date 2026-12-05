"""Regression checks for formal pass currency and campaign outcome attribution."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import tempfile
import unittest
from pathlib import Path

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
