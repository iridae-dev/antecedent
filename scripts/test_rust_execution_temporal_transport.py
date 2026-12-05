"""Reject borrowed publication owners and live publication during path replay."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path

_assurance_sys.path.extend(
    str(root / directory)
    for here in (_assurance_path(__file__).resolve(),)
    for root in (here.parents[2 if here.parent.name in {"measurement", "verification", "identity"} else 1],)
    for directory in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity")
    if str(root / directory) not in _assurance_sys.path
)


import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from rust_execution_temporal_transport import (
    _SOURCE,
    _body,
    _module,
    classify_temporal_transport,
)

ROOT = Path(__file__).resolve().parents[1]


class TemporalTransportExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / _SOURCE).read_text(encoding="utf-8")
        cls.methods, _ = _module(ROOT, cls.source)

    def check(self, function, *, root=ROOT, body=None):
        owner, _, name = function.rpartition("::")
        return classify_temporal_transport(
            root, SimpleNamespace(name=name, impl_owner=owner),
            SimpleNamespace(source=_SOURCE),
            _body(self.methods, function) if body is None else body,
        )

    def test_each_replay_proof_is_bound_to_its_concrete_program(self):
        for cell, compile_suffix in (
            ("TemporalPathTransport", "temporal_path_transport"),
            ("SampledTemporalPathTransport", "sampled_temporal_path_transport"),
            ("ContinuousChainTransport", "continuous_chain_transport"),
        ):
            with self.subTest(cell=cell):
                self.assertEqual(self.check("compile_" + compile_suffix)["disposition"], "prepared")
                self.assertEqual(self.check("consume_" + compile_suffix)["disposition"], "consumer")
                self.assertEqual(self.check(f"Compiled{cell}::export")["disposition"], "consumer")

    def test_a_sampled_program_cannot_borrow_the_exact_owner(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / _SOURCE
            source.parent.mkdir(parents=True)
            source.write_text(self.source.replace(
                "cell: ProgramCell::SampledTemporalPathTransport,",
                "cell: ProgramCell::TemporalPathTransport,",
            ), encoding="utf-8")
            self.assertIsNone(self.check("consume_sampled_temporal_path_transport", root=root))
            self.assertIsNone(self.check(
                "CompiledSampledTemporalPathTransport::calibration_candidate", root=root,
            ))

    def test_replay_cannot_emit_a_live_publication(self):
        function = "consume_sampled_temporal_path_transport"
        body = _body(self.methods, function)
        changed = body.replace("compiled.evaluate(&scoped)", "compiled.execute(&scoped)")
        self.assertNotEqual(body, changed)
        self.assertIsNone(self.check(function, body=changed))


if __name__ == "__main__":
    unittest.main()
