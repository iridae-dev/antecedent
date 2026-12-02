"""Verify the supported subject-bootstrap boundary through its Rust facade."""

from rust_execution_shared_publishers import (
    _FAMILY_ENTER,
    _UNIT_BEGIN,
    _UNIT_FINISH,
    _digest,
    _entry_contents,
    _has_binding,
    _item_contents,
)

_SOURCE = "crates/antecedent/src/analysis/posterior_boundaries.rs"
_ESTIMATE = "crates/antecedent-estimate/src/trajectory_survival.rs"
_TERMINAL = "crates/antecedent/src/analysis/supplied_terminal.rs"
_CONTRAST = (_ESTIMATE, None, "trajectory_survival_contrast",
             "e5b06ca2a52a5b7b59d760223ecf431180715acc1b66588d7a1e6ebbf0d88e40")
_ENTRIES = {
    "trajectory_survival_contrast": (
        "d20ebd02b2053da790664dfaddf46a4c62d1ab80c1401f938d25f9d48e443faf",
        (_UNIT_BEGIN, _UNIT_FINISH),
        "Admits and publishes the supplied-weight product-limit regime contrast",
    ),
    "trajectory_survival_bootstrap": (
        "d5ab5a830789c011aa5a3efdfcc5b2e60c7c6a2c6670455c1b705d22db8cf2c5",
        (
            _FAMILY_ENTER,
            (_TERMINAL, "FamilyPublication", "returned_interval",
             "4122ddfde5c164b6647b5bfff640fab2648072944390bd08741f28c04e987851"),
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
        and _has_binding(root, _SOURCE, "use crate::support::unit::{SupportKey, UnitId, begin_publication};")
        and _has_binding(root, _SOURCE, "use crate::analysis::supplied_terminal::{enter_family, rendered_question};")
        and _has_binding(root, _SOURCE,
                         'const TRAJECTORY_SURVIVAL_UNIT: UnitId = UnitId::new("estimate.trajectory_survival");')
        and all(_digest(_item_contents(root, source, owner, method)) == expected
                for source, owner, method, expected in (_CONTRAST, *helpers))
    ):
        return dict(disposition="computed", source=_SOURCE, witness=witness)
    return None
