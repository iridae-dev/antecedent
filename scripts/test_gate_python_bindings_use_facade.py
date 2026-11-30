import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

GATE = Path(__file__).with_name("gate_python_bindings_use_facade.py")
CLEAN_MANIFEST = '[package]\nname = "antecedent-py"\n\n[features]\nml-neural = ["antecedent/ml-neural"]\n\n[dependencies]\nantecedent = { workspace = true }\nserde.workspace = true\n'
CLEAN_SRC = (
    "use antecedent::prelude::Value;\n"
    "// antecedent_core::Value is only named in this comment\n"
    'const S: &str = "antecedent_core::Value";\n'
    'const A: &str = "_antecedent_callback_failure";\n'
)


def run_gate(manifest: str, src: str):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "python" / "src").mkdir(parents=True)
        (root / "python" / "Cargo.toml").write_text(manifest, encoding="utf-8")
        (root / "python" / "src" / "lib.rs").write_text(src, encoding="utf-8")
        return subprocess.run([sys.executable, str(GATE), "--root", tmp], capture_output=True, text=True)


class PythonBindingsUseFacade(unittest.TestCase):
    def test_the_facade_passes_and_each_internal_use_fails(self):
        # (name, manifest, source, expected return code, text the failure must name or None)
        cases = [
            ("facade only passes", CLEAN_MANIFEST, CLEAN_SRC, 0, None),
            (
                "internal source path fails",
                CLEAN_MANIFEST,
                CLEAN_SRC + "fn f() { let _ = antecedent_core::VERSION; }\n",
                1,
                "antecedent_core",
            ),
            (
                "internal dependency fails",
                CLEAN_MANIFEST + "antecedent-core = { workspace = true }\n",
                CLEAN_SRC,
                1,
                "antecedent-core",
            ),
            (
                "internal feature forward fails",
                CLEAN_MANIFEST.replace('["antecedent/ml-neural"]', '["antecedent-estimate/ml-neural"]'),
                CLEAN_SRC,
                1,
                "antecedent-estimate",
            ),
        ]
        for name, manifest, src, returncode, named in cases:
            with self.subTest(name):
                result = run_gate(manifest, src)
                self.assertEqual(result.returncode, returncode, result.stderr)
                if named is not None:
                    self.assertIn(named, result.stderr)


if __name__ == "__main__":
    unittest.main()
