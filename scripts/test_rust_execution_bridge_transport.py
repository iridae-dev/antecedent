"""Keep rebuilt bridge plans and archival exports inside their own boundaries."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from rust_execution_bridge_transport import (
    _OWNERS, _SOURCE, _STANDALONE, _methods, classify_bridge_transport,
)
from rust_execution_temporal_transport import _body

ROOT = Path(__file__).resolve().parents[1]


class BridgeTransportExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / _SOURCE).read_text(encoding="utf-8")
        cls.methods, _ = _methods(ROOT, cls.source)

    def check(self, key, root=ROOT, body=None):
        owner, _, name = key.rpartition("::")
        return classify_bridge_transport(
            root,
            SimpleNamespace(name=name, impl_owner=owner),
            SimpleNamespace(source=_SOURCE),
            _body(self.methods, key) if body is None else body,
        )

    def test_all_four_archive_pairs_resolve_their_concrete_rust_program(self):
        for key, kind in [
            *((f"{owner}::export", "consumer") for owner in _OWNERS),
            *((name, "consumer" if name.startswith("consume_") else "prepared") for name in _STANDALONE),
            ("CompiledAssessedBridgePosteriorDecision::calibration_candidate", "computed"),
        ]:
            with self.subTest(key=key):
                self.assertEqual(self.check(key)["disposition"], kind)

    def test_robust_compiler_cannot_borrow_the_assessed_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / _SOURCE
            source.parent.mkdir(parents=True)
            source.write_text(self.source.replace(
                "cell: ProgramCell::AssessedBridgeRobustDecision,",
                "cell: ProgramCell::AssessedBridgeTransportDecision,",
            ), encoding="utf-8")
            self.assertIsNone(self.check("CompiledAssessedBridgeRobustDecision::export", root))
            self.assertIsNone(self.check("consume_assessed_bridge_robust_decision", root))
            self.assertEqual(self.check("consume_bridge_transport_decision", root)["disposition"], "consumer")

    def test_archive_replay_cannot_call_the_live_publication(self):
        key = "consume_assessed_bridge_posterior_decision"
        body = _body(self.methods, key)
        alternate = body.replace(
            "plan.evaluate(original,&scoped,BridgeReadout::Replay)", "plan.execute(ctx)",
        )
        self.assertNotEqual(body, alternate)
        self.assertIsNone(self.check(key, body=alternate))


if __name__ == "__main__":
    unittest.main()
