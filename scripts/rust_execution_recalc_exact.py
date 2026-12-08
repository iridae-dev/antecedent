"""Verify exact joint Bayesian and externally attested recalculation boundaries."""

from __future__ import annotations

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
        '02a767ac8e0ab473cb6f0b07cc7a761bdc5399e661934bc3fdd0f21b3deadb17',
        (
            (_TERMINAL, None, 'enter_family',
             '5bd1a76af8962f46bbfda53fe71b571701e8db55fd8f569d66ab92b33da56518'),
            (_TERMINAL, 'FamilyPublication', 'returned',
             'b64a6594b8953836472086b30fa98459176f02939aeed35a10f3669d7a08dec7'),
            (_JOINT, 'JointBayesianRequest', 'validate',
             'ca8cb509bf148178f5f9123e30d1aef9fec3d8a58a559454844f463559bb134c'),
            (_JOINT, 'JointBayesianRequest', 'identities',
             '6bb32ca915a085acdd012fec67b5bbc424be253e9447962259387c4d6e20d498'),
            (_ARTIFACT, 'JointBayesianArtifactWire', 'build',
             '87ab07160616b7c96626c037c7b3304d4a11806b741d4d293d5a13657eb06084'),
            (_BAYES, None, 'summarize_issued_values',
             '726c39a327e2d1e6378ad8fb7fc400a9b32368863ef69f91f19e76e45d827bd2'),
            (_RECEIPT, 'ReceiptRecorder', 'finish',
             'd2da1f83e5eb16ec34cd3d0966703674250a0960c405a5867cbf3bfdb857b552'),
        ),
        'computed',
        'Runs the checked joint transport candidate or its retained law and decision projection under exact candidate admission. A scientific return follows verified work and session commit, without a measured transport claim.',
    ),
    (_EXTERNAL, 'antecedent::analysis::recalc_external::ExternalCallbackSession', 'execute'): (
        'faea1892db20ea0b0f471c9a1995bdfbf754ac8626dc0c675334520d3b4c94ba',
        (
            (_EXTERNAL, 'ExternalCallbackRequest', 'validate',
             'a4e69c98cac720c856130d3ad42660fe534173792dda7a94fdcf65afcae732ea'),
            (_EXTERNAL, 'ExternalCallbackSession', 'admit_attempt',
             'a4a53c6764d2b14ed02e11165a7b6c07df8226331c196155445ed475b2adf2c2'),
            (_EXTERNAL, None, 'invoke_attested_provider',
             'ad4d8ee4506de444c10b009754282e68162fbbf0eab13c7b991dec0f52a9374e'),
            (_EXTERNAL, 'ExternalCallbackSession', 'bind_attested_output',
             '04f45c17da46f3e9f78fbc034ae63942eb4b4dfea96d39133a9c1348f1ec7b52'),
            (_RECEIPT, 'ReceiptRecorder', 'finish',
             'd2da1f83e5eb16ec34cd3d0966703674250a0960c405a5867cbf3bfdb857b552'),
        ),
        'forwarded',
        "Passes through the provider's finite externally attested means after checking provider identity, response binding and replay compatibility. Its work receipt reports actual invocation or retained reuse.",
    ),
}
