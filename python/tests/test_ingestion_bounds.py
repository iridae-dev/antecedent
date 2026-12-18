"""Ingestion copies are quoted and funded from the execution context before they are made.

Repeated aliases of one array are charged once per element, an Arrow wrapper cannot understate
the bytes it exports through its Python ``len``, and an Arrow stream is refused without
its exporter being called.
"""

from __future__ import annotations

import antecedent
import numpy as np
import pytest
from antecedent.errors import CausalDataError, CausalResourceError
from antecedent.horizon_composition import compose_horizons

pa = pytest.importorskip("pyarrow")

ROWS = 50_000
ALIASES = 40


def _execution(memory_bytes: int):
    return antecedent.Execution(
        seed=1, limits=antecedent.ResourceLimits(memory_bytes=memory_bytes)
    )


def _compose(execution):
    draws = np.random.default_rng(0).normal(size=ROWS)
    return compose_horizons(
        list(range(1, ALIASES + 1)),
        [draws] * ALIASES,
        evidence_id="e",
        alignment_id="a",
        coefficients=[1.0] * ALIASES,
        execution=execution,
    )


def test_horizon_draw_aliases_are_funded_per_copy():
    one_copy = ROWS * 8
    with pytest.raises(CausalResourceError):
        _compose(_execution(one_copy * 4))
    assert _compose(_execution(1 << 30)).n == ROWS


def test_arrow_stream_is_refused_without_calling_its_exporter():
    class Stream:
        called = False

        def __arrow_c_stream__(self, requested_schema=None):
            Stream.called = True
            raise AssertionError("the exporter must not be called")

    with pytest.raises(CausalDataError):
        antecedent._native.load_float64_arrow_c_columns(["x"], [Stream()])
    assert not Stream.called


def test_arrow_retention_is_quoted_from_the_imported_length_not_python_len():
    array = pa.array(np.arange(ROWS, dtype=np.float64))

    class Liar:
        def __len__(self):
            return 1

        def __arrow_c_array__(self, requested_schema=None):
            return array.__arrow_c_array__(requested_schema)

    snapshot = antecedent._native._TableSnapshot
    for execution in (_execution(1 << 30), _execution(64)):
        with pytest.raises(CausalResourceError):
            execution._call(snapshot, ["x"], [Liar()])


def test_numeric_column_aliases_are_funded_before_any_copy():
    column = np.zeros(ROWS)
    names = [f"c{i}" for i in range(ALIASES)]
    load = antecedent._native.load_float64_columns
    with pytest.raises(CausalResourceError):
        _execution(ROWS * 8 * 4)._call(load, names, [column] * ALIASES)
    info = _execution(1 << 30)._call(load, names, [column] * ALIASES)
    assert info.row_count == ROWS
