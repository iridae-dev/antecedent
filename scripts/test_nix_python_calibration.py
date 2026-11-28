"""Exercise the disposable direct-performance reader and its portable verifier."""

import copy
import sys
import tempfile
import unittest
from pathlib import Path

from claim_passes import pass_ref, write_pass
from evidence_earning import measurement_binding
from evidence_manifests import ANALYZER, NORMALIZATION, SCHEMA, Checker, InvalidManifest
from evidence_platforms import DARWIN
from nix_python_calibration import (
    capture,
    performance_fingerprint,
    score,
    verify_performance,
)

UNIT = "direct.fixture.estimate"
SELECTOR = "tests/fixture.py::test_exact"
PLAN = {
    "field": ["value"],
    "criterion": "absolute_error",
    "tolerance": 0.25,
    "minimum_success": 0.75,
    "sizes": [8, 16, 32],
    "replicates": 400,
    "seed": 3,
    "dgp": "dgp",
}


class DirectPerformanceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        package = self.root / "site/antecedent"
        package.mkdir(parents=True)
        (package / "__init__.py").touch()
        (package / "_native.py").touch()
        (package / "_direct_evidence.py").write_text(
            "from contextvars import ContextVar\n_observed = ContextVar('publications', default=None)\n",
            encoding="utf-8",
        )
        self.fixture = self.root / "python/tests/fixture.py"
        self.fixture.parent.mkdir(parents=True)
        self.build = {
            "runtime": {"output": str(self.root), "interpreter": sys.executable},
            "wheel": {"extension_filename": "antecedent/_native.py"},
            "source": {"store_path": str(self.root)},
        }
        self.row = {
            "evidence_test": "python/tests/fixture.py",
            "evidence_assertion": "test_exact",
        }

    def invoke(self, publication):
        plan = {k: v for k, v in PLAN.items() if k != "dgp"}
        self.fixture.write_text(
            "from types import SimpleNamespace\n"
            "from antecedent._direct_evidence import _observed\n"
            f"def test_exact():\n    return {plan!r} | {{'trial': dgp}}\n"
            "def dgp(size, seed):\n"
            f"    evidence = SimpleNamespace(unit_id={UNIT!r}, native=('estimate',))\n"
            "    result = SimpleNamespace(value=2.0, direct_evidence=evidence)\n"
            f"    {publication}\n"
            "    return result, 2.0\n",
            encoding="utf-8",
        )
        return capture(self.build, self.row, UNIT, ["estimate"], smoke=2)

    def test_smoke_scores_the_returned_object(self):
        result = self.invoke("_observed.get().append(result)")
        measured = score(SELECTOR, UNIT, "a" * 40, result, engineering=True)
        for selector, unit in (("tests/other.py::test_exact", UNIT), (SELECTOR, "direct.fixture.other")):
            sibling = score(selector, unit, "a" * 40, result, engineering=True)
            self.assertNotEqual(sibling["id"], measured["id"])
        self.assertEqual(measured["direct_performance"]["hits"], [2, 2, 2])
        self.assertEqual(measured["interval_method"], "none")
        with self.assertRaisesRegex(ValueError, "invalid frozen"):
            score(SELECTOR, UNIT, "a" * 40, result)

    def test_matching_value_and_metadata_do_not_substitute_for_publication(self):
        with self.assertRaisesRegex(RuntimeError, "did not return a published result"):
            self.invoke(
                "_observed.get().append(SimpleNamespace(value=2.0, direct_evidence=evidence))"
            )

    def test_portable_verifier_recalculates_from_raw_samples(self):
        data = {
            "plan": PLAN,
            "observations": [
                [[1.75, 2.0]] * 400,
                [[2.3, 2.0]] * 400,
                [[1.9, 2.0]] * 400,
            ],
        }
        measured = score(SELECTOR, UNIT, "b" * 40, data)
        measured["fingerprint"] = "c" * 64
        bound = measurement_binding(measured)
        self.assertEqual(measured["direct_performance"]["hits"], [400, 0, 400])
        self.assertTrue(measured["boundary"])
        receipt = {
            "selector": SELECTOR,
            "record_id": measured["id"],
            "units": [UNIT],
            "performance": data,
            "source": {"commit": "b" * 40},
        }
        verify_performance(receipt, bound)
        corrupted = copy.deepcopy(receipt)
        corrupted["performance"]["observations"][1][0] = [2.0, 2.0]
        with self.assertRaisesRegex(ValueError, "do not match"):
            verify_performance(corrupted, bound)

    def test_stored_pass_binds_exact_samples_even_with_unchanged_hits(self):
        entry_digest = "c" * 64
        recipes = dict.fromkeys(
            (
                "nix/evidence-python-wheel.nix",
                "nix/evidence-toolchain.nix",
                "flake.lock",
            ),
            entry_digest,
        )
        files = (
            *recipes,
            "nix/evidence-python-runtime.nix",
            "python/tests/fixture.py",
            "scripts/nix_python_calibration.py",
            "python/antecedent/_direct_evidence.py",
        )
        inputs = [
            {
                "kind": "evidence_file",
                "path": path,
                "role": "compile",
                "digest": entry_digest,
            }
            for path in files
        ]
        nar = "sha256-" + "A" * 43 + "="
        store = "/nix/store/" + "a" * 32 + "-"
        data = {"plan": PLAN, "observations": [[[2.0, 2.0]] * 400 for _ in range(3)]}
        measured = score(SELECTOR, UNIT, "b" * 40, data)
        receipt = {
            "schema": "python-direct-v1",
            "execution": "exact-performance",
            "selector": SELECTOR,
            "units": [UNIT],
            "record_id": measured["id"],
            "performance": data,
            "source": {
                "commit": "b" * 40,
                "store_path": store + "antecedent-source",
                "nar_hash": nar,
            },
            "wheel": {
                "output": store + "wheel",
                "derivation": store + "wheel.drv",
                "output_nar_hash": nar,
                "wheel_sha256": entry_digest,
                "extension_sha256": entry_digest,
                "recipe_sha256": recipes,
            },
            "runtime": {
                "output": store + "runtime",
                "derivation": store + "runtime.drv",
                "output_nar_hash": nar,
                "interpreter": store + "python/bin/python3.13",
                "runtime_recipe_sha256": entry_digest,
            },
            "compiler_graph_sha256": entry_digest,
            "policy": {
                "id": DARWIN.policy,
                "target": DARWIN.target,
                "source_projection": "complete-source",
            },
        }
        measured["fingerprint"] = performance_fingerprint(inputs, receipt)
        binding = measurement_binding(measured)
        manifest = {
            "schema": SCHEMA,
            "normalization": NORMALIZATION,
            "analyzer": ANALYZER,
            "compiler": {"release": "test", "commit": "revision"},
            "record": binding,
            "inputs": inputs,
            "fallbacks": [],
            "direct_python": receipt,
        }
        (self.root / "parity").mkdir()
        ref = pass_ref("calibration", measured["id"])
        write_pass(self.root, ref, manifest)
        read = Checker(self.root).prior_receipt(binding, ref)
        self.assertEqual(read["direct_python"], receipt)
        receipt["performance"]["observations"][1][0] = [2.10, 2.0]
        write_pass(self.root, ref, manifest)
        with self.assertRaises(InvalidManifest):
            Checker(self.root).prior_receipt(binding, ref)


if __name__ == "__main__":
    unittest.main()
