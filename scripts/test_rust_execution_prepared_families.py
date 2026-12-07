"""Regression checks for concrete prepared-family execution boundaries."""

import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from _rust_source import lex
from rust_execution_audit import _method_body
from rust_execution_prepared_families import (
    _ANALYSIS,
    _EXECUTION,
    _helper_body,
    classify_prepared_families,
)
from test_evidence import _match_bracket

ROOT = Path(__file__).resolve().parents[1]


class PreparedFamilyExecutionTests(unittest.TestCase):
    def check(self, name, source, owner, *, root=ROOT, changed=lambda text: text):
        method = name.rsplit("::", 1)[-1]
        source_path = _EXECUTION if source == "execution.rs" else _ANALYSIS + source
        contents = (ROOT / source_path).read_text(encoding="utf-8")
        syntax = lex(contents).kept_skeleton
        [head] = re.finditer(r"\bpub\s+fn\s+" + re.escape(method) + r"\b", syntax)
        opening = syntax.index("{", head.end())
        text = changed(contents[head.start():_match_bracket(syntax, opening) + 1])
        definition = SimpleNamespace(source=source_path, text=lambda _: text)
        signature = SimpleNamespace(name=method, impl_owner=owner)
        return classify_prepared_families(root, signature, definition, _method_body(text, method))

    def test_binding_a_batch_keeps_the_requested_preparation_mode(self):
        name = "antecedent::BatchStudy::prepare_deferred"
        self.assertEqual(self.check(name, "batch.rs", "BatchStudy")["disposition"], "prepared")
        self.assertIsNone(self.check(
            name, "batch.rs", "BatchStudy",
            changed=lambda text: text.replace("queries, ctx, false", "queries, ctx, true"),
        ))

    def test_lifetime_wrapper_resolves_its_concrete_delegate(self):
        name = "antecedent::analysis::PreparedIdentificationView<'a>::materialize_with_context"
        source = "prepared/identification_view.rs"
        owner = "PreparedIdentificationView<'a>"
        self.assertEqual(self.check(name, source, owner)["disposition"], "consumer")
        self.assertIsNone(self.check(name, source, "PreparedIdentificationView<'_>"))
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            cloned = root / _ANALYSIS / source
            cloned.parent.mkdir(parents=True)
            original = (ROOT / _ANALYSIS / source).read_text(encoding="utf-8")
            changed = original.replace(
                "    fn materialize_inner(", "    fn unrelated_materialize_inner(",
            )
            self.assertNotEqual(changed, original)
            cloned.write_text(changed, encoding="utf-8")
            self.assertIsNone(self.check(name, source, owner, root=root))

    def test_current_joint_response_consumer_checks_the_exact_program(self):
        name = "antecedent::PreparedJointResponse::consume_current"
        source = "prepared/joint_response.rs"
        self.assertEqual(self.check(name, source, "PreparedJointResponse")["disposition"], "consumer")
        self.assertIsNone(self.check(
            name, source, "PreparedJointResponse",
            changed=lambda text: text.replace("historical.identity() !=", "historical.identity() =="),
        ))

    def test_retained_batch_does_not_publish_uncommitted_members(self):
        name = "antecedent::PreparedBatch::execute_retained"
        self.assertEqual(self.check(name, "batch.rs", "PreparedBatch")["disposition"], "computed")
        self.assertIsNone(self.check(
            name, "batch.rs", "PreparedBatch",
            changed=lambda text: text.replace(
                "result.map(|(ready, result)|", "publication.publish(); result.map(|(ready, result)|",
            ),
        ))

        def altered_deduplication(root, file, owner, helper):
            body = _helper_body(root, file, owner, helper)
            if helper == "write_unique_publication":
                return body.replace("if first {", "if !first {")
            return body

        with patch("rust_execution_prepared_families._helper_body", altered_deduplication):
            self.assertIsNone(self.check(name, "batch.rs", "PreparedBatch"))

    def test_statistical_requote_needs_the_exact_concrete_prepared_owner(self):
        name = "antecedent::PreparedStudy<antecedent::StatisticalPreparedState>::requote_execution"
        source = "statistical/retarget.rs"
        owner = "PreparedStudy<StatisticalPreparedState>"
        self.assertEqual(self.check(name, source, owner)["disposition"], "prepared")
        self.assertIsNone(self.check(name, source, "PreparedStudy<TransportGridState>"))
        self.assertIsNone(self.check(
            name, source, owner,
            changed=lambda text: text.replace("Ok(self.clone())", "self.estimate_retained(ctx)"),
        ))

    def test_generic_admission_wrapper_preserves_return_and_refusal(self):
        name = "antecedent::execution::run_admitted_recording_refusal"
        result = self.check(name, "execution.rs", None)
        self.assertEqual(result["disposition"], "forwarded")
        self.assertIsNone(self.check(
            name, "execution.rs", None,
            changed=lambda text: text.replace("failure.map(AdmissionRefusal::from)", "None"),
        ))

    def test_bayesian_posterior_row_prepares_without_executing(self):
        name = "antecedent::Study::prepare_posterior_row"
        source = "bayesian_posterior_row.rs"
        self.assertEqual(self.check(name, source, "Study")["disposition"], "prepared")
        self.assertIsNone(self.check(
            name, source, "Study",
            changed=lambda text: text.replace("Ok(crate::PreparedStudy", "program.artifact(ctx)?; Ok(crate::PreparedStudy"),
        ))
        self.assertIsNone(self.check(
            "antecedent::BayesianPosteriorRow::consume_with_context", source, "BayesianPosteriorRow",
        ))

    def test_policy_preparation_does_not_claim_archive_replay(self):
        source = "observational_policy.rs"
        for name in ("compile_observational_policy", "compile_policy_subsampling"):
            self.assertEqual(self.check(name, source, None)["disposition"], "prepared")
        self.assertIsNone(self.check("consume_compiled_observational_policy", source, None))
        self.assertIsNone(self.check("consume_policy_subsampling", source, None))

    def test_learned_trial_snapshot_proof_requires_the_concrete_owner_and_validation(self):
        source = "learned_trial.rs"
        name = "antecedent::PreparedStudy<antecedent::LearnedTrialState>::bind_snapshot"
        owner = "PreparedStudy<LearnedTrialState>"
        self.assertEqual(self.check(name, source, owner)["disposition"], "prepared")
        self.assertIsNone(self.check(name, source, "PreparedStudy<StatisticalPreparedState>"))
        self.assertIsNone(self.check(
            name, source, owner,
            changed=lambda text: text.replace("branch.replace_snapshot(input, ctx)?;", ""),
        ))
        self.assertIsNone(self.check("refresh", source, owner))

    def test_conditional_transport_consumer_requires_bitwise_point_replay(self):
        name = "antecedent::analysis::api::consume_admg_conditional_transport_artifact"
        source = "admg_conditional_transport.rs"
        self.assertEqual(self.check(name, source, None)["disposition"], "consumer")

        def approximate_replay(root, file, owner, name):
            body = _helper_body(root, file, owner, name)
            if owner == "AdmgConditionalPointWire" and name == "replays":
                return body.replace("stored.to_bits() == fresh.to_bits()", "stored == fresh")
            return body

        with patch("rust_execution_prepared_families._helper_body", approximate_replay):
            self.assertIsNone(self.check(name, source, None))

    def test_learned_continuous_refresh_proves_only_preparation(self):
        source = "learned_continuous.rs"
        owner = "PreparedLearnedContinuous"
        self.assertEqual(self.check("refresh", source, owner)["disposition"], "prepared")
        self.assertIsNone(self.check("bootstrap_interval", source, owner))


if __name__ == "__main__":
    unittest.main()
