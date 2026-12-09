"""Verify the supported subject-bootstrap boundary through its Rust facade."""

from _rust_digest import pin
from rust_execution_shared_publishers import (
    _FAMILY_ENTER,
    _FAMILY_FINISH,
    _digest,
    _entry_contents,
    _has_binding,
    _item_contents,
)

_SOURCE = "crates/antecedent/src/analysis/posterior_boundaries.rs"
_ESTIMATE = "crates/antecedent-estimate/src/trajectory_survival.rs"
_TERMINAL = "crates/antecedent/src/analysis/supplied_terminal.rs"
_FAMILY_UNSCOPED = (_TERMINAL, None, "enter_family_unscoped",
                    pin("posterior_boundaries.terminal.enter_family_unscoped"))
_CONTRAST = (_ESTIMATE, None, "trajectory_survival_contrast",
             pin("posterior_boundaries.estimate.trajectory_survival_contrast"))
_ENTRIES = {
    "trajectory_survival_contrast": (
        pin("posterior_boundaries.3"),
        (_FAMILY_UNSCOPED, _FAMILY_FINISH),
        "Admits and publishes the supplied-weight product-limit regime contrast",
    ),
    "trajectory_survival_bootstrap": (
        pin("posterior_boundaries.4"),
        (
            _FAMILY_ENTER,
            (_TERMINAL, "FamilyPublication", "returned_interval",
             pin("posterior_boundaries.terminal.FamilyPublication.returned_interval")),
            (_ESTIMATE, None, "trajectory_survival_bootstrap",
             pin("posterior_boundaries.estimate.trajectory_survival_bootstrap")),
            (_ESTIMATE, None, "trajectory_work_bytes",
             pin("posterior_boundaries.estimate.trajectory_work_bytes")),
        ),
        "Admits the trajectory contrast and publishes its completed subject-bootstrap interval",
    ),
}


def classify_posterior_boundaries(root, fn, definition, body):
    """Bind exact point and interval entries, including the completed bootstrap."""
    if (definition.source != _SOURCE or fn.impl_owner is not None
            or fn.name not in _ENTRIES or not body):
        return None
    fingerprint, helpers, witness = _ENTRIES[fn.name]
    if (
        _digest(_entry_contents(definition, root)) == fingerprint
        and _has_binding(
            root, _SOURCE,
            "use crate::analysis::supplied_terminal::{enter_family, enter_family_unscoped, rendered_question};",
        )
        and all(_digest(_item_contents(root, source, owner, method)) == expected
                for source, owner, method, expected in (_CONTRAST, *helpers))
    ):
        return dict(disposition="computed", source=_SOURCE, witness=witness)
    return None
