"""Exercise the exact Python assertion boundary with a disposable local interpreter fixture."""

import sys
import tempfile
import unittest
from pathlib import Path

from evidence_earning import binding
from evidence_manifests import InvalidManifest, validate_direct_python_receipt
from evidence_platforms import DARWIN
from nix_python_scientific import capture


class ExactDirectAssertionTests(unittest.TestCase):
    def setUp(self):
        scratch = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(scratch)
        package = self.root / "runtime/site/antecedent"
        package.mkdir(parents=True)
        for name in ("__init__.py", "_native.py"):
            (package / name).write_text("", encoding="utf-8")
        self.assertion = self.root / "source/python/tests/test_fixture.py"
        self.assertion.parent.mkdir(parents=True)
        self.build = {
            "runtime": {
                "output": str(self.root / "runtime"),
                "interpreter": sys.executable,
            },
            "wheel": {"extension_filename": "antecedent/_native.py"},
            "source": {"store_path": str(self.root / "source")},
        }
        self.row = {
            "evidence_test": "python/tests/test_fixture.py",
            "evidence_assertion": "test_exact",
        }
        self.expected = {"direct.fixture.exact": ["exact_bridge"]}

    def run_assertion(self, code):
        self.assertion.write_text(
            "from pathlib import Path\nimport os\nimport json\n"
            "def publish(unit, bridge):\n"
            "    with Path(os.environ['ANTECEDENT_DIRECT_EVIDENCE_TRACE']).open('a') as output:\n"
            "        print(json.dumps({'unit': unit, 'native': [bridge]}), file=output)\n"
            + code,
            encoding="utf-8",
        )
        capture(self.build, self.row, self.expected)

    def test_invokes_the_exact_assertion(self):
        self.run_assertion(
            "def test_other():\n    raise AssertionError('wrong test ran')\n"
            "def test_exact():\n    publish('direct.fixture.exact', 'exact_bridge')\n"
        )

    def test_import_time_publication_cannot_earn(self):
        with self.assertRaisesRegex(RuntimeError, "did not publish"):
            self.run_assertion(
                "publish('direct.fixture.exact', 'exact_bridge')\ndef test_exact():\n    pass\n"
            )

    def test_rejects_wrong_bridge_for_the_right_unit(self):
        with self.assertRaisesRegex(RuntimeError, "did not publish"):
            self.run_assertion(
                "def test_exact():\n    publish('direct.fixture.exact', 'other_bridge')\n"
            )

    def test_assertion_failure_overrides_correct_publication(self):
        with self.assertRaisesRegex(RuntimeError, "exact Python assertion failed"):
            self.run_assertion(
                "def test_exact():\n    publish('direct.fixture.exact', 'exact_bridge')\n"
                "    assert 1 == 2\n"
            )


class DirectPythonReceiptTests(unittest.TestCase):
    def test_complete_reviewed_source_and_exact_recipe_set_are_bound(self):
        hexdigest = "c" * 64
        nar = "sha256-" + "A" * 43 + "="
        store = "/nix/store/" + "a" * 32 + "-"
        selector = "tests/test_fixture.py::test_exact"
        record = binding("scientific", selector, hexdigest)
        wheel_recipes = dict.fromkeys(
            (
                "nix/evidence-python-wheel.nix",
                "nix/evidence-toolchain.nix",
                "flake.lock",
            ),
            hexdigest,
        )
        runtime_recipe = "nix/evidence-python-runtime.nix"
        receipt = {
            "schema": "python-direct-v1",
            "execution": "exact-assertion",
            "selector": selector,
            "units": ["direct.fixture.exact"],
            "compiler_graph_sha256": hexdigest,
            "source": {
                "commit": "d" * 40,
                "store_path": store + "antecedent-source",
                "nar_hash": nar,
            },
            "wheel": {
                "output": store + "wheel",
                "derivation": store + "wheel.drv",
                "output_nar_hash": nar,
                "wheel_sha256": hexdigest,
                "extension_sha256": hexdigest,
                "recipe_sha256": wheel_recipes,
            },
            "runtime": {
                "output": store + "runtime",
                "derivation": store + "runtime.drv",
                "output_nar_hash": nar,
                "interpreter": store + "python/bin/python3.13",
                "runtime_recipe_sha256": hexdigest,
            },
            "policy": {
                "id": DARWIN.policy,
                "target": DARWIN.target,
                "source_projection": "complete-source",
            },
        }
        inputs = [
            {"kind": "evidence_file", "path": path, "digest": hexdigest}
            for path in (*wheel_recipes, runtime_recipe, "python/tests/test_fixture.py")
        ]
        validate_direct_python_receipt(receipt, record, inputs)
        with self.assertRaises(InvalidManifest):
            validate_direct_python_receipt(receipt, record, inputs[:-1])
        receipt["policy"]["source_projection"] = "unresolved"
        with self.assertRaises(InvalidManifest):
            validate_direct_python_receipt(receipt, record, inputs)


if __name__ == "__main__":
    unittest.main()
