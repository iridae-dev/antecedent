"""DataFrame / mapping ingest errors must name columns and suggest next steps."""

from __future__ import annotations

import numpy as np
import pytest
from antecedent._data import as_columns, to_f64
from antecedent.errors import CausalTypeError, CausalValueError


def _object_dtype_frame() -> None:
    as_columns({"x": np.array([1.0, 2.0]), "city": np.array(["a", "b"], dtype=object)})


def _wide_column_frame() -> None:
    as_columns({"ok": np.array([1.0, 2.0]), "wide": np.array([[1.0, 2.0], [3.0, 4.0]])})


def _mismatched_lengths_frame() -> None:
    as_columns({"a": np.array([1.0, 2.0, 3.0]), "b": np.array([1.0, 2.0])})


def _object_column_to_f64() -> None:
    to_f64(np.array(["x", "y"], dtype=object), name="label")


@pytest.mark.parametrize(
    ("call", "error", "names", "any_of", "absent"),
    [
        (
            _object_dtype_frame,
            CausalTypeError,
            ["city"],
            ["categor", "one-hot", "exclude"],
            ["object-dtype columns are not supported"],
        ),
        (_wide_column_frame, CausalValueError, ["wide", "shape"], [], []),
        (
            _mismatched_lengths_frame,
            ValueError,
            ["column length mismatch", "a=3", "b=2"],
            [],
            [],
        ),
        (_object_column_to_f64, CausalTypeError, ["label"], [], []),
    ],
    ids=["object_dtype", "shape", "length_mismatch", "to_f64_object"],
)
def test_ingest_errors_name_the_column_and_suggest_a_next_step(
    call, error, names, any_of, absent
) -> None:
    with pytest.raises(error) as excinfo:
        call()
    msg = str(excinfo.value)
    for name in names:
        assert name in msg, name
    if any_of:
        assert any(hint in msg for hint in any_of), msg
    for forbidden in absent:
        assert forbidden not in msg, forbidden
