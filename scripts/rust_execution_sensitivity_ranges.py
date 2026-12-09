"""Verify per-family support and returned output of retained sensitivity ranges."""

from _rust_digest import pin
from rust_execution_shared_publishers import (
    _FAMILY_ENTER,
    _FAMILY_FINISH,
    _digest,
    _entry_contents,
    _item_contents,
)

_ANALYSIS = "crates/antecedent/src/analysis/"
_SCALAR = _ANALYSIS + "sensitivity_range.rs"
_VECTOR = _ANALYSIS + "sensitivity_range/vector.rs"
_MSM = _ANALYSIS + "sensitivity_range/msm_parameters.rs"
_BIND = (_SCALAR, "PreparedStudy", "checked_result",
         pin("sensitivity_ranges.scalar.PreparedStudy.checked_result"))
_ENTRIES = {
    (_SCALAR, "antecedent::PreparedStudy", "sensitivity_range"): (
        pin("sensitivity_ranges.2"),
        (
            (_SCALAR, "PreparedStudy", "sensitivity_range_retained",
             pin("sensitivity_ranges.scalar.PreparedStudy.sensitivity_range_retained")),
            (_MSM, "PreparedStudy", "msm_parameter_range",
             pin("sensitivity_ranges.msm.PreparedStudy.msm_parameter_range")),
        ),
        "Admits the exact sensitivity family, binds the retained compiled result and publishes the completed range",
    ),
    (_VECTOR, None, "sensitivity_vector_range"): (
        pin("sensitivity_ranges.5"),
        (
            (_VECTOR, None, "sensitivity_vector_range_retained",
             pin("sensitivity_ranges.vector.sensitivity_vector_range_retained")),
            (_SCALAR, "PreparedStudy", "bind",
             pin("sensitivity_ranges.scalar.PreparedStudy.bind")),
            (_VECTOR, None, "mediation_paths",
             pin("sensitivity_ranges.vector.mediation_paths")),
        ),
        "Admits the exact sensitivity family, binds every retained coordinate and publishes the completed joint range",
    ),
}


def classify_sensitivity_ranges(root, fn, definition, body):
    """Bind the complete request dispatch, unit selection, and successful return."""
    entry = _ENTRIES.get((definition.source, fn.impl_owner, fn.name))
    if entry is None or not body:
        return None
    fingerprint, helpers, witness = entry
    if (
        _digest(_entry_contents(definition, root)) == fingerprint
        and all(_digest(_item_contents(root, source, owner, method)) == expected
                for source, owner, method, expected in (_BIND, _FAMILY_ENTER, _FAMILY_FINISH, *helpers))
    ):
        return dict(disposition="computed", source=definition.source, witness=witness)
    return None
