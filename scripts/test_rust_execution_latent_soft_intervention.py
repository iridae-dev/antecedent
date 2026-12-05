"""Exercise the exact latent soft intervention execution witnesses."""

import unittest
from pathlib import Path
from unittest.mock import patch

import rust_execution_latent_soft_intervention as latent
from gate_compiled_path import Snapshots
from rust_execution_audit import _method_body
from rust_execution_sources import RustExecutionSources

ROOT = Path(__file__).resolve().parents[1]


class LatentSoftInterventionExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RustExecutionSources.from_checkout(ROOT)
        cls.signatures = {fn.audit_key: fn for fn in Snapshots(ROOT).fns}

    def _check(self, path, expected):
        path = latent._OWNER + path
        fn = self.signatures[path]
        definition, = self.index.resolve(path)
        body = _method_body(definition.text(ROOT), definition.name)
        result = latent.classify_latent_soft_intervention(ROOT, fn, definition, body)
        self.assertEqual(result and result["disposition"], expected)

    def test_exact_publications_and_neutral_artifacts(self):
        for path, disposition in (
            ("PreparedLatentSoftIntervention::execute", "computed"),
            ("FittedLatentSoftIntervention::forecast", "computed"),
            ("LatentSoftInterventionForecast::action_marginal", "computed"),
            ("FittedLatentSoftIntervention::export_forecast", "consumer"),
            ("replay_forecast", "consumer"),
        ):
            with self.subTest(path=path):
                self._check(path, disposition)

    def test_replay_cannot_publish_through_the_live_fit(self):
        original = latent._entry_contents

        def changed(definition, root):
            contents = original(definition, root)
            self.assertIn("prepared.fit_retained(&scoped)?", contents)
            return contents.replace("prepared.fit_retained(&scoped)?", "prepared.execute(ctx)?")

        with patch.object(latent, "_entry_contents", side_effect=changed):
            self._check("replay_forecast", None)

    def test_marginal_cannot_bypass_the_mixture_gate(self):
        original = latent._item_contents

        def changed(root, source, owner, method):
            contents = original(root, source, owner, method)
            if method == "propagation_cell":
                self.assertIn("ProgramCell::JointLawMixture", contents)
                return contents.replace("ProgramCell::JointLawMixture", "ProgramCell::JointLawExceedance")
            return contents

        with patch.object(latent, "_item_contents", side_effect=changed):
            self._check("LatentSoftInterventionForecast::action_marginal", None)


if __name__ == "__main__":
    unittest.main()
