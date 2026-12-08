"""Verify the supported subject-bootstrap boundary through its Rust facade."""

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
                    "fcf49ad5c819c1562faf018f8b6d9d3b3afba2c6540ce2bcdff96cd5e991ad95")
_CONTRAST = (_ESTIMATE, None, "trajectory_survival_contrast",
             "e5b06ca2a52a5b7b59d760223ecf431180715acc1b66588d7a1e6ebbf0d88e40")
_ENTRIES = {
    "trajectory_survival_contrast": (
        "fc2f9e23bdb6eba7bbdfab2294c9ee640c2036a0010819abf4ae709e0b1c9fdd",
        (_FAMILY_UNSCOPED, _FAMILY_FINISH),
        "Admits and publishes the supplied-weight product-limit regime contrast",
    ),
    "trajectory_survival_bootstrap": (
        "29caf84126c0919b00ab2d8f8b118f7208d7002cf21f39d627788da58ea347eb",
        (
            _FAMILY_ENTER,
            (_TERMINAL, "FamilyPublication", "returned_interval",
             "d4bcacf40585320d46ac8245818c0f11c4feb4c05864d9f962d7da8a2bae03ec"),
            (_ESTIMATE, None, "trajectory_survival_bootstrap",
             "a602ea8e8abbcaeb980ce6ceb712e96339134daa22273d994905d746cd03fec2"),
            (_ESTIMATE, None, "trajectory_work_bytes",
             "0cbe494e8974bba6b4a25e0bd8717fce08a53852c7c7952e99cf8e313f83084d"),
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
