"""Keep exact and certified tradeoff attribution bound to the same terminal code."""

import unittest
from pathlib import Path

from gate_compiled_path import Snapshots
from rust_execution_audit import _method_body
from rust_execution_sources import RustExecutionSources
from rust_execution_tradeoff import _MODULE, classify_tradeoff

ROOT = Path(__file__).resolve().parents[1]


class TradeoffExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RustExecutionSources.from_checkout(ROOT)
        cls.signatures = {fn.audit_key: fn for fn in Snapshots(ROOT).fns}

    def _prove(self, name, disposition, old, new):
        path = f"{_MODULE}::{name}"
        definition, = self.index.resolve(path)
        fn = self.signatures[path]
        body = _method_body(definition.text(ROOT), definition.name)
        self.assertEqual(classify_tradeoff(ROOT, self.index, fn, definition, body)["disposition"], disposition)
        self.assertIn(old, body)
        self.assertIsNone(classify_tradeoff(ROOT, self.index, fn, definition, body.replace(old, new)))

    def test_both_record_methods_resolve_the_receiving_compiler(self):
        for kind in ("CompiledTradeoffLawDecision", "CompiledTradeoffCertifiedLawDecision"):
            with self.subTest(kind=kind):
                self._prove(f"{kind}::record", "computed", "&self.source", "&other.source")

    def test_record_enum_delegates_both_arms(self):
        self._prove(
            "CompiledTradeoffDecision::record", "forwarded",
            "Self::Certified(program) => program.record(ctx)",
            "Self::Certified(program) => program.record(other)",
        )

    def test_accepted_preferences_keep_the_binding(self):
        self._prove(
            "compile_tradeoff_decision_with_accepted", "prepared",
            "Some(accepted.identity())", "None",
        )

    def test_structural_compilation_returns_its_lowered_program(self):
        self._prove(
            "compile_tradeoff_structural_decision", "prepared",
            "lower(TerminalSpec", "solve(TerminalSpec",
        )
