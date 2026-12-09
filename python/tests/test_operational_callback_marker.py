from __future__ import annotations

from antecedent import _native
from antecedent._operational_callback import (
    OPERATIONAL_CALLBACK_ATTRIBUTE,
    is_operational_callback,
    mark_operational_callback,
)


def test_the_marker_name_comes_from_the_native_layer():
    assert _native.operational_callback_attribute() == OPERATIONAL_CALLBACK_ATTRIBUTE


def test_a_marked_exception_reads_as_operational():
    error = ValueError("raised by a callback")
    assert not is_operational_callback(error)
    mark_operational_callback(error)
    assert is_operational_callback(error)
