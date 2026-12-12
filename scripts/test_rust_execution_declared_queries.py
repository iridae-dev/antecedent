"""Check exact authority and replay for declared observation and sensitivity routes."""

import unittest
from pathlib import Path
from unittest.mock import patch

from gate_compiled_path import Snapshots
from rust_execution_audit import _method_body
from rust_execution_declared_queries import (
    _joint_publisher,
    _local_function,
    _observation_publisher,
    classify_declared_query,
)
from rust_execution_sources import RustExecutionSources

ROOT = Path(__file__).resolve().parents[1]


class DeclaredQueryExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = RustExecutionSources.from_checkout(ROOT)
        cls.signatures = {fn.audit_key: fn for fn in Snapshots(ROOT).fns}

    def _check(self, path, expected, *mutations):
        fn = self.signatures[path]
        definition, = self.index.resolve(path)
        body = _method_body(definition.text(ROOT), definition.name)
        self.assertEqual(classify_declared_query(ROOT, self.index, fn, definition, body)["disposition"], expected)
        for old, replacement in mutations:
            self.assertIn(old, body)
            with self.subTest(old=old, replacement=replacement):
                self.assertIsNone(classify_declared_query(
                    ROOT, self.index, fn, definition, body.replace(old, replacement),
                ))

    def test_observation_families_take_their_own_units(self):
        self.assertTrue(_observation_publisher(ROOT))

        def shifted(root, source, name):
            body = _local_function(root, source, name)
            if name == "observation_family":
                body = body.replace("ProgramCell::ObservationPosteriorUpdate", "ProgramCell::DeclaredObservation")
            return body

        with patch("rust_execution_declared_queries._local_function", side_effect=shifted):
            self.assertFalse(_observation_publisher(ROOT))

    def test_observation_evidence_keeps_the_declared_reading(self):
        self._check(
            "antecedent::analysis::observation_evidence::required_observations_binary_signal",
            "computed", ("basis,", "InferenceBasis::DeclaredModel,"),
        )

    def test_joint_publisher_gates_the_bound_program(self):
        self.assertTrue(_joint_publisher(ROOT))

        def foreign(root, source, name):
            return _local_function(root, source, name).replace("gate_program(&scoped,&program)", "gate_program(&scoped,&foreign)")

        with patch("rust_execution_declared_queries._local_function", side_effect=foreign):
            self.assertFalse(_joint_publisher(ROOT))

    def test_interval_artifact_uses_the_declared_bootstrap_seed(self):
        self._check(
            "antecedent::JointSensitivityIntervalArtifact::checked",
            "computed", ("scoped.rng = RngFactory::from_seed(seed)", "scoped.rng = RngFactory::from_seed(9)"),
        )

    def test_joint_consumer_does_not_publish_unverified_replay(self):
        self._check(
            "antecedent::JointSensitivityArtifactWire::consume_with_limits",
            "consumer",
            ("Self::build_range(", "Self::checked_with_limits("),
            ("to_cbor(&expected)? != to_cbor(&wire.body)?", "to_cbor(&expected)? != to_cbor(&expected)?"),
        )
