"""Regression checks for formal pass currency and campaign outcome attribution."""

import tempfile
import unittest
from pathlib import Path

import adversarial
import assurance
import formal_receipts


class FormalReceiptsTest(unittest.TestCase):
    def test_freshness_covers_unlisted_helper_models_and_trust(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            contents = {
                "tools/evidence-analyzer/pin.toml": 'release = "test"\ncommit = "test"\n',
                "crates/library/src/helper.rs": "fn helper() {}\n",
                "formal/rust/ImportedModel.lean": "def modeled := true\n",
                "python/Cargo.toml": "python build input",
                ".cargo/config.toml": "cargo options",
            }
            for relative in (*formal_receipts.RUST_FILES, *formal_receipts.RECIPE_FILES,
                             "formal/toolchain.toml", "formal/Antecedent.lean",
                             "formal/lean-toolchain", "formal/lakefile.toml",
                             "formal/lake-manifest.json", "formal/Antecedent/Proof.lean"):
                contents[relative] = "build input"
            for relative, body in contents.items():
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(body)
            record = {"id": "test", "trusted": ["reviewed model"],
                      "checks": [{"kind": "verified_implementation"}]}
            checker = formal_receipts.evidence.Checker(root)
            manifest = formal_receipts.manifest(record, "a" * 40, {"lean+aeneas": "test"}, checker)
            (root / "parity").mkdir(exist_ok=True)
            formal_receipts.publish(root, [manifest])
            self.assertEqual(formal_receipts.check(root, [record]), [])
            (root / "README.md").write_text("unrelated")
            self.assertEqual(formal_receipts.check(root, [record]), [])
            for relative, diagnostic in (("crates/library/src/helper.rs", "tree:crates"),
                                         ("formal/rust/ImportedModel.lean", "tree:formal/rust")):
                with self.subTest(relative=relative):
                    path = root / relative
                    path.write_text("changed")
                    self.assertIn(diagnostic, " ".join(formal_receipts.check(root, [record])))
                    path.write_text(contents[relative])
            changed = dict(record, trusted=["stronger assumption"])
            self.assertIn("manifest does not bind", " ".join(formal_receipts.check(root, [changed])))

            model = "crates/library/src/helper.rs"
            spec = {"id": "model", "checks": [{"kind": "machine_checked_proof",
                                               "model_items": [{"file": model}]}]}
            checker = formal_receipts.evidence.Checker(root)
            formal_receipts.publish(root, [
                formal_receipts.manifest(spec, "b" * 40, {"lean": "test"}, checker)
            ])
            self.assertEqual(formal_receipts.check(root, [spec]), [])
            (root / model).write_text("different production model")
            self.assertIn(f"file:{model}", " ".join(formal_receipts.check(root, [spec])))

    def test_lean_lint_handles_nested_comments_and_strings(self):
        source = '''/- /- sorry -/ still comment -/
def message := "-- a string /-"
theorem p : True := by sorry
'''
        matches = list(assurance.UNPROVED.finditer(assurance._lean_code(source)))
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
