"""Check trajectory publication and its exact interval method."""

from pathlib import Path
import unittest
from unittest.mock import patch

from gate_compiled_path import Snapshots
from rust_execution_audit import _method_body
from rust_execution_sources import RustExecutionSources
import rust_execution_posterior_boundaries as trajectory

ROOT = Path(__file__).resolve().parents[1]
_OWNER = "antecedent::analysis::posterior_boundaries::"


class TrajectoryPublicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RustExecutionSources.from_checkout(ROOT)
        cls.signatures = {fn.audit_key: fn for fn in Snapshots(ROOT).fns}

    def _check(self, name, expected):
        path = _OWNER + name
        fn = self.signatures[path]
        definition, = self.index.resolve(path)
        body = _method_body(definition.text(ROOT), definition.name)
        result = trajectory.classify_posterior_boundaries(ROOT, fn, definition, body)
        self.assertEqual(result and result["disposition"], expected)

    def test_point_and_interval_have_exact_compiler_witnesses(self):
        self._check("trajectory_survival_contrast", "computed")
        self._check("trajectory_survival_bootstrap", "computed")

    def test_bootstrap_cannot_return_an_unrecorded_interval(self):
        original = trajectory._entry_contents

        def changed(definition, root):
            contents = original(definition, root)
            self.assertIn('publication.returned_interval(ProgramCell::TrajectorySurvivalBootstrap, "percentile_bootstrap");', contents)
            return contents.replace('publication.returned_interval(ProgramCell::TrajectorySurvivalBootstrap, "percentile_bootstrap");',
                                    "publication.returned();")

        with patch.object(trajectory, "_entry_contents", side_effect=changed):
            self._check("trajectory_survival_bootstrap", None)


if __name__ == "__main__":
    unittest.main()
