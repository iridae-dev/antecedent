"""Verify the exact public alpha publisher and pre-fit prior resolver."""

from __future__ import annotations

from rust_execution_shared_publishers import _digest, _entry_contents, _item_contents


def classify_prior_resolution(root, fn, definition, body):
    """Check the concrete public source span and all reviewed preparation boundaries."""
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


_ALPHA = 'crates/antecedent/src/analysis/alpha_selection.rs'
_INFERENCE = 'crates/antecedent/src/inference.rs'
_UNIT = 'crates/antecedent/src/support/unit.rs'
_BUILDER = 'crates/antecedent/src/analysis/builder.rs'
_SELECT = 'crates/antecedent-prob/src/power_prior_alpha.rs'
_CONFLICT = 'crates/antecedent-validate/src/conflict.rs'

_ENTRIES = {
    (_ALPHA, 'antecedent::OutcomePriorSelection', 'resolve'): (
        'efd4e6ca6730d530eb69217f6773ae27c30c529b6ef8b540d9de36637c12608b',
        (
            (_UNIT, None, 'begin_publication',
             'ffbd212dbb707e6d28194ef3e79d7574fe0da3998e53a66646eb7b25b7ecb384'),
            (_UNIT, 'UnitPublication', 'returned_interval',
             'ec4296cbb05443a4b6096888d5f7efe220b7f03def0ad9126cd0c1a6a46bd9ed'),
            (_ALPHA, 'OutcomePriorSelection', 'resolve_for_fit',
             '34e0f775ad511b3fa9de6f1a73591ecaa8a6330936e88ddbe5dc7a28c3fdf1ef'),
            (_BUILDER, 'StudyBuilder', 'resolve_outcome_prior_selection',
             'd86a04cf04625bb1e25ebf8176604fda5136cf5db6ceb2127c1d88e07a93eaa3'),
            (_SELECT, None, 'select_linear_prior',
             '4f8ffe639fc0921ce77d70e4ae65b5303d5dbb5544e8b023097b66e27bd48750'),
            (_INFERENCE, None, 'outcome_prior_source_from_composed',
             '61c1fbbdb40e8421ad6cf689e06fbd891aec7b8767f61699933b415be8f23848'),
        ),
        'computed',
        "Binds the exact selection to the table's complete outcome design, reports its selected interval only after successful composition, and keeps study-builder preparation neutral.",
    ),
    (_INFERENCE, None, 'resolve_bayesian_prior_with_conflict'): (
        '11b86f4fa0dedbd2faba6e335a32a08c36d26c5ad5ec20a5942d17c25510f51f',
        (
            (_INFERENCE, None, 'resolve_unscaled_prior',
             '4903e575550b0f685f0101dba4fd2d2bb5f01e5a536d1033ac8210725d1f76b5'),
            (_INFERENCE, None, 'default_hydrate_mapping',
             '3ecf93583adf04ec1f6ed0e335858497018a71cc1fc4c9351ff7b222418ca188'),
            (_INFERENCE, None, 'hydrate_prior_from_decoded',
             '8e14a5806f7c8953031c939acf6ec699964a82a43c91facf71067586c4d4a1b7'),
            (_CONFLICT, None, 'compose_with_conflict_policy',
             '9b419a7a609845d2892514d16dfb4bf3596eff632dd9c31d680201eb31caa25d'),
        ),
        'prepared',
        'Resolves the coefficient prior in force, optional pre-fit conflict shrink and configured variance scaling for the bound design. The estimator owns any fitted posterior or published inference.',
    ),
}
