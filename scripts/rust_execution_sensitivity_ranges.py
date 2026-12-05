"""Verify per-family support and returned output of retained sensitivity ranges."""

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
         "e5bf31845d8cc503edc2928b25a3e9ef208bf9f2e1aa3b2721ef24c77a5aa5ce")
_ENTRIES = {
    (_SCALAR, "antecedent::PreparedStudy", "sensitivity_range"): (
        "78f6830df401139d38ad20fdd2740e614c48807ef3844ec313dcae02c49e989a",
        (
            (_SCALAR, "PreparedStudy", "sensitivity_range_retained",
             "7ce8732557ffd0607fb1353f764cb3d71c7bcae705058a3b333a8fe7bfba116d"),
            (_MSM, "PreparedStudy", "msm_parameter_range",
             "468941214036e285e197d686d22ec33102c44308d2d6a9d6156871090980a4c3"),
        ),
        "Admits the exact sensitivity family, binds the retained compiled result and publishes the completed range",
    ),
    (_VECTOR, None, "sensitivity_vector_range"): (
        "643af7c55e01760bbf2f44894a19c5c8e6516f0f4906b8e69e2c7f9648e40639",
        (
            (_VECTOR, None, "sensitivity_vector_range_retained",
             "fb2a6b69f9fff83a1d4c5529fdbe75c1d4eb2d607df660604e3348f2bea1fae5"),
            (_SCALAR, "PreparedStudy", "bind",
             "c126a22c51e6110d9f9681c4fc66d2124ddd54cd0a02f58127ecc59e639572a7"),
            (_VECTOR, None, "mediation_paths",
             "7f87f0c77b53a5d6c73f43eea39f44a3beb423289b22809b3513d406d4fd56f1"),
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
