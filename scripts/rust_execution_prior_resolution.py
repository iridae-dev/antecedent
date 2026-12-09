"""Verify the exact public alpha publisher and pre-fit prior resolver."""

from __future__ import annotations

from _rust_digest import pin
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
    (_ALPHA, 'antecedent::OutcomePriorSelection', 'resolve_in'): (
        pin("prior_resolution.1"),
        (
            (_UNIT, None, 'begin_publication',
             pin("prior_resolution.unit.begin_publication")),
            (_UNIT, 'UnitPublication', 'returned_interval',
             pin("prior_resolution.unit.UnitPublication.returned_interval")),
            (_ALPHA, 'OutcomePriorSelection', 'resolve_for_fit',
             pin("prior_resolution.alpha.OutcomePriorSelection.resolve_for_fit")),
            (_BUILDER, 'StudyBuilder', 'resolve_outcome_prior_selection',
             pin("prior_resolution.builder.StudyBuilder.resolve_outcome_prior_selection")),
            (_SELECT, None, 'select_linear_prior',
             pin("prior_resolution.select.select_linear_prior")),
            (_INFERENCE, None, 'outcome_prior_source_from_composed',
             pin("prior_resolution.inference.outcome_prior_source_from_composed")),
        ),
        'computed',
        "Binds the exact selection to the table's complete outcome design, reports its selected interval only after successful composition, and keeps study-builder preparation neutral.",
    ),
    (_INFERENCE, None, 'resolve_bayesian_prior_with_conflict'): (
        pin("prior_resolution.8"),
        (
            (_INFERENCE, None, 'resolve_unscaled_prior',
             pin("prior_resolution.inference.resolve_unscaled_prior")),
            (_INFERENCE, None, 'default_hydrate_mapping',
             pin("prior_resolution.inference.default_hydrate_mapping")),
            (_INFERENCE, None, 'hydrate_prior_from_decoded',
             pin("prior_resolution.inference.hydrate_prior_from_decoded")),
            (_CONFLICT, None, 'compose_with_conflict_policy',
             pin("prior_resolution.conflict.compose_with_conflict_policy")),
        ),
        'prepared',
        'Resolves the coefficient prior in force, optional pre-fit conflict shrink and configured variance scaling for the bound design. The estimator owns any fitted posterior or published inference.',
    ),
}
