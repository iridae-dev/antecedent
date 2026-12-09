from __future__ import annotations

import numpy as np
import pytest
from antecedent._row_evidence import table_identity


def test_a_column_the_engine_cannot_read_is_named_when_it_is_left_out():
    rows = 6
    table = {
        "y": np.linspace(0.0, 1.0, rows),
        "t": np.arange(rows, dtype=float),
        "nested": np.empty((rows, 2)),
    }
    with pytest.warns(UserWarning, match="'nested'"):
        identity = table_identity(table, ("y", "t", "nested"))
    assert identity == table_identity({"y": table["y"], "t": table["t"]}, ("y", "t"))
