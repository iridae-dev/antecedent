"""Verify exact joint Bayesian and externally attested recalculation boundaries."""

from __future__ import annotations

from _rust_digest import pin
from rust_execution_shared_publishers import _digest, _entry_contents, _item_contents


def classify_exact_recalculation(root, fn, definition, body):
    """Resolve the concrete Rust execution and its reviewed evidence boundary."""
    entry = _ENTRIES.get((definition.source, fn.impl_owner, fn.name))
    if entry is None or not body:
        return None
    fingerprint, helpers, disposition, witness = entry
    try:
        if _digest(_entry_contents(definition, root)) != fingerprint:
            return None
        for source, owner, method, expected in helpers:
            if _digest(_item_contents(root, source, owner, method)) != expected:
                return None
    except (OSError, ValueError):
        return None
    return dict(source=definition.source, disposition=disposition, witness=witness)


_JOINT = 'crates/antecedent/src/analysis/recalc_joint_bayesian.rs'
_EXTERNAL = 'crates/antecedent/src/analysis/recalc_external.rs'
_TERMINAL = 'crates/antecedent/src/analysis/supplied_terminal.rs'
_RECEIPT = 'crates/antecedent/src/analysis/recalc_receipt.rs'
_BAYES = 'crates/antecedent/src/analysis/recalc_bayesian.rs'
_ARTIFACT = 'crates/antecedent-io/src/joint_bayesian_transport_artifact.rs'

_ENTRIES = {
    (_JOINT, None, 'execute_joint_bayesian_with_receipt'): (
        pin("recalc_exact.1"),
        (
            (_TERMINAL, None, 'enter_family',
             pin("recalc_exact.terminal.enter_family")),
            (_TERMINAL, 'FamilyPublication', 'returned',
             pin("recalc_exact.terminal.FamilyPublication.returned")),
            (_JOINT, 'JointBayesianRequest', 'validate',
             pin("recalc_exact.joint.JointBayesianRequest.validate")),
            (_JOINT, 'JointBayesianRequest', 'identities',
             pin("recalc_exact.joint.JointBayesianRequest.identities")),
            (_ARTIFACT, 'JointBayesianArtifactWire', 'build',
             pin("recalc_exact.artifact.JointBayesianArtifactWire.build")),
            (_BAYES, None, 'summarize_issued_values',
             pin("recalc_exact.bayes.summarize_issued_values")),
            (_RECEIPT, 'ReceiptRecorder', 'finish',
             pin("recalc_exact.receipt.ReceiptRecorder.finish")),
        ),
        'computed',
        'Runs the checked joint transport candidate or its retained law and decision projection under exact candidate admission. A scientific return follows verified work and session commit, without a measured transport claim.',
    ),
    (_EXTERNAL, 'antecedent::analysis::recalc_external::ExternalCallbackSession', 'execute'): (
        pin("recalc_exact.9"),
        (
            (_EXTERNAL, 'ExternalCallbackRequest', 'validate',
             pin("recalc_exact.external.ExternalCallbackRequest.validate")),
            (_EXTERNAL, 'ExternalCallbackSession', 'admit_attempt',
             pin("recalc_exact.external.ExternalCallbackSession.admit_attempt")),
            (_EXTERNAL, None, 'invoke_attested_provider',
             pin("recalc_exact.external.invoke_attested_provider")),
            (_EXTERNAL, 'ExternalCallbackSession', 'bind_attested_output',
             pin("recalc_exact.external.ExternalCallbackSession.bind_attested_output")),
            (_RECEIPT, 'ReceiptRecorder', 'finish',
             pin("recalc_exact.receipt.ReceiptRecorder.finish#2")),
        ),
        'forwarded',
        "Passes through the provider's finite externally attested means after checking provider identity, response binding and replay compatibility. Its work receipt reports actual invocation or retained reuse.",
    ),
}
