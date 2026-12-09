"""Count limits read from Python refuse a negative or out-of-range integer as a value error."""

from __future__ import annotations

import pytest
from antecedent import _native
from antecedent.errors import CausalValueError


@pytest.mark.parametrize("bad", [-1, -(2**40), 2**80])
def test_a_negative_or_oversized_count_limit_is_a_value_error_not_an_overflow(bad):
    with pytest.raises(CausalValueError) as caught:
        _native.consume_dose_grid_artifact(b"", max_rows=bad)
    assert not isinstance(caught.value, OverflowError)
    with pytest.raises(CausalValueError):
        _native.consume_dose_grid_artifact(b"", max_grid=bad)


def test_a_valid_count_limit_still_reaches_the_native_consumer():
    # Past extraction the bytes are refused as an artifact, never as a limit.
    with pytest.raises(
        _native.CausalSerializationError, match="artifact does not decode"
    ) as caught:
        _native.consume_dose_grid_artifact(b"", max_rows=10, max_grid=10)
    assert "limit must be a nonnegative integer" not in str(caught.value)
