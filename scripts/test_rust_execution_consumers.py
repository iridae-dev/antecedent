"""Regression tests for conservative Rust execution classifications."""

import unittest

from rust_execution_consumers import classify_consumer


class StructuralConsumerTests(unittest.TestCase):
    def test_read_only_fields_and_pure_bindings(self):
        for body in (
            "&self.report",
            "return Some(&self.report);",
            "let report = &self.report; Ok((report, &self.audit.0))",
        ):
            with self.subTest(body=body):
                self.assertIsNotNone(classify_consumer(body, "&self, _ctx: &ExecutionContext", "T"))

    def test_carrier_construction_does_not_compute(self):
        self.assertIsNotNone(classify_consumer(
            "Ok(Self { data, graph, unused: None })", "data: Table, graph: Dag", "Result<Self, E>"
        ))
        self.assertIsNone(classify_consumer(
            "Ok(Self { data: evaluate(data), graph })", "data: Table, graph: Dag", "Result<Self, E>"
        ))

    def test_byte_reader_requires_the_standard_operation_and_byte_signature(self):
        self.assertIsNotNone(classify_consumer(
            "std::fs::read(path)", "path: &std::path::Path", "Result<Vec<u8>, std::io::Error>"
        ))
        self.assertIsNone(classify_consumer(
            "std::fs::read(path)", "path: &std::path::Path", "Result<StudyResult, std::io::Error>"
        ))
        self.assertIsNone(classify_consumer(
            "third_party::read(path)", "path: &std::path::Path", "Result<Vec<u8>, ThirdPartyError>"
        ))

    def test_retained_replay_passes_only_verified_bytes_and_execution_context(self):
        params = "bytes: &[u8], held: &RetainedArtifactIdentity, ctx: &ExecutionContext"
        self.assertIsNotNone(classify_consumer(
            "antecedent_io_core::load_expecting(bytes, held, |bound| Self::from_bytes(bound, ctx))",
            params,
            "Result<Self, IoError>",
        ))
        self.assertIsNone(classify_consumer(
            "antecedent_io_core::load_expecting(bytes, held, |bound| Self::from_bytes(bytes, ctx))",
            params,
            "Result<Self, IoError>",
        ))
        self.assertIsNone(classify_consumer(
            "antecedent_io_core::load_expecting(bytes, held, |bound| Self::from_bytes(bound, data))",
            params + ", data: TabularData",
            "Result<Self, IoError>",
        ))
        self.assertIsNone(classify_consumer(
            "antecedent_io_core::load_expecting(bytes, held, |bound| Self::from_bytes(bound, max_draws))",
            params + ", max_draws: u64",
            "Result<Self, IoError>",
        ))
        self.assertIsNone(classify_consumer(
            "antecedent_io_core::load_expecting(bytes, held, |bound| Self::from_bytes(bound, ctx))",
            params.replace("ctx: &ExecutionContext", "ctx: &fixture::ExecutionContext"),
            "Result<Self, IoError>",
        ))

    def test_ambiguous_calls_and_alternate_publications_remain_unclassified(self):
        for body in (
            "self.result()",
            "let ignored = self.evaluate(data, ctx)?; &self.report",
            "if self.ready { &self.report } else { publish(data) }",
            "&unknown.report",
            "log::info!(\"                \"); &self.report",
            "antecedent_io::to_cbor(&evaluate(data))",
        ):
            with self.subTest(body=body):
                self.assertIsNone(classify_consumer(
                    body, "&self, data: Table, ctx: &ExecutionContext", "Result<Vec<u8>, IoError>"
                ))
