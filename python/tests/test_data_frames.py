"""Data-frame constructors and ingest helpers (no native calls)."""

from __future__ import annotations

import numpy as np
import pytest
from antecedent import data
from antecedent._data import (
    as_columns,
    as_multi_env_columns,
    coerce_data_args,
    ingest_columns,
    to_f64,
    try_as_arrow_c_columns,
)


def test_event_and_panel_and_multi_env_constructors():
    frame = {"a": [0.0, 1.0], "y": [2.0, 3.0]}
    with pytest.raises(ValueError, match="align_interval_ns"):
        data.event(frame, [1, 2], align_interval_ns=0)
    with pytest.raises(ValueError, match="1-d"):
        data.event(frame, [[1, 2]], align_interval_ns=1)
    with pytest.raises(ValueError, match="length"):
        data.event(frame, [1], align_interval_ns=1)
    events = data.event(frame, [10, 20], align_interval_ns=5)
    assert events.align_interval_ns == 5
    assert list(events.event_times_ns) == [10, 20]

    with pytest.raises(ValueError, match="≥1 unit"):
        data.panel([])
    with pytest.raises(ValueError, match="one ordered schema"):
        data.panel([frame, {"a": [0.0]}])
    by_id = data.panel({7: frame, 8: {"a": [4.0, 5.0], "y": [6.0, 7.0]}})
    assert by_id.unit_ids == (7, 8)
    sequential = data.panel([frame])
    assert sequential.unit_ids == (0,)

    envs = data.multi_env([frame, {"a": [1.0, 2.0], "y": [3.0, 4.0]}])
    assert envs.names == ("a", "y")
    with pytest.raises(ValueError, match="non-empty"):
        as_multi_env_columns([])
    with pytest.raises(ValueError, match="do not match"):
        as_multi_env_columns([frame, {"a": [0.0]}])


def test_mapping_columns_ingest_as_float64_and_a_sequence_is_not_a_frame():
    names, cols = as_columns({"a": [1, 2]})
    assert names == ["a"]
    assert cols[0].dtype == np.float64
    with pytest.raises(TypeError, match="mapping"):
        as_columns([1, 2])
    with pytest.raises(ValueError, match="1-d"):
        to_f64([[1.0, 2.0]])


def test_coerce_data_args_accepts_names_and_columns_or_a_mapping():
    names2, cols2 = coerce_data_args(names=["z"], columns=[[1.0, 2.0]])
    assert names2 == ["z"]
    assert list(cols2[0]) == [1.0, 2.0]
    names3, cols3 = coerce_data_args(data={"z": [1.0, 2.0]})
    assert names3 == ["z"]
    assert list(cols3[0]) == [1.0, 2.0]
    with pytest.raises(TypeError, match="names="):
        coerce_data_args()


def test_a_pandas_like_frame_ingests_through_its_columns():
    class Series:
        def to_numpy(self) -> np.ndarray:
            return np.array([1.0, 2.0])

    class Frame:
        columns = ["a"]

        def __getitem__(self, key: str) -> Series:
            return Series()

        def to_numpy(self) -> np.ndarray:
            return np.array([[1.0], [2.0]])

    frame_names, frame_cols = as_columns(Frame())
    assert frame_names == ["a"]
    assert list(frame_cols[0]) == [1.0, 2.0]


def test_arrow_c_column_probes():
    pa = pytest.importorskip("pyarrow")

    class ArrowCol:
        def __arrow_c_array__(self, requested_schema=None):
            return pa.array([1.0, 2.0]).__arrow_c_array__(requested_schema)

    mapping = {"a": ArrowCol()}
    assert try_as_arrow_c_columns(mapping)[0] == ["a"]
    assert try_as_arrow_c_columns({"a": [1.0]}) is None
    assert ingest_columns({"a": [1.0]})[0] == ["a"]
    assert ingest_columns(mapping)[0] == ["a"]

    class Table:
        column_names = ["a"]

        def column(self, i: int) -> ArrowCol:
            return ArrowCol()

    assert try_as_arrow_c_columns(Table())[0] == ["a"]

    class Schema:
        names = ["a"]

    class SchemaTable:
        schema = Schema()

        def column(self, i: int) -> ArrowCol:
            return ArrowCol()

    assert try_as_arrow_c_columns(SchemaTable())[0] == ["a"]

    class Chunked:
        # A chunked column reports its length, which the copy ledger reads to size the join.
        def __len__(self) -> int:
            return 0

        def combine_chunks(self) -> ArrowCol:
            return ArrowCol()

    class ChunkedTable:
        column_names = ["a"]

        def column(self, i: int) -> Chunked:
            return Chunked()

    assert try_as_arrow_c_columns(ChunkedTable())[0] == ["a"]

    class BadColumns:
        columns = ["a"]

        def __getitem__(self, key: str) -> None:
            raise KeyError(key)

    assert try_as_arrow_c_columns(BadColumns()) is None

    class FrameCols:
        columns = ["a"]

        def __getitem__(self, key: str) -> ArrowCol:
            return ArrowCol()

    assert try_as_arrow_c_columns(FrameCols())[0] == ["a"]


def test_an_arrow_stream_table_is_preferred_over_to_numpy():
    pytest.importorskip("pyarrow")

    class StreamTable:
        """Polars/DuckDB table-level capsule; pandas also has this in 2.1+."""

        def __arrow_c_stream__(self, requested_schema=None):
            import pyarrow as pa

            return pa.table({"a": [1.0, 2.0]}).__arrow_c_stream__(requested_schema)

        def to_numpy(self) -> np.ndarray:
            raise AssertionError("Arrow stream must be preferred over to_numpy")

    streamed = try_as_arrow_c_columns(StreamTable())
    assert streamed is not None
    assert streamed[0] == ["a"]


def test_to_f64_accepts_numeric_and_refuses_reinterpretation():
    from antecedent.errors import CausalTypeError

    np.testing.assert_array_equal(to_f64([1, 0, 1]), [1.0, 0.0, 1.0])
    np.testing.assert_array_equal(to_f64(np.array([True, False])), [1.0, 0.0])
    assert to_f64(np.array([2**53], dtype=np.int64))[0] == float(2**53)
    # Numeric strings are labels, not numbers (zip codes, ids).
    for bad in (["1", "0", "1"], np.array(["1", "2"]), np.array(["2020-01-01"], dtype="M8[D]")):
        with pytest.raises(CausalTypeError, match="not numeric") as info:
            to_f64(bad)
        assert info.value.reason_code == "invalid_argument"
    with pytest.raises(CausalTypeError, match="numeric values"):
        to_f64(np.array(["1", 2.0], dtype=object))
    with pytest.raises(CausalTypeError, match="2\\*\\*53"):
        to_f64(np.array([2**53 + 1], dtype=np.int64))
    with pytest.raises(CausalTypeError, match="2\\*\\*53"):
        to_f64(np.array([2**60], dtype=object))


def test_to_f64_maps_none_and_pandas_na_to_nan():
    class NAType:
        pass

    column = to_f64(np.array([1.0, None, NAType()], dtype=object))
    assert column[0] == 1.0
    assert np.isnan(column[1:]).all()


def test_as_columns_names_duplicate_frame_columns():
    from antecedent.errors import CausalValueError

    class Frame:
        columns = ["a", "b", "a"]

        def to_numpy(self) -> np.ndarray:
            raise NotImplementedError

    with pytest.raises(CausalValueError, match=r"duplicate column names: \['a'\]"):
        as_columns(Frame())


def test_every_arrow_route_casts_integers_and_refuses_non_numeric():
    from antecedent.errors import CausalTypeError

    pa = pytest.importorskip("pyarrow")
    ints = pa.array([1, 0, 1], type=pa.int64())
    for source in ({"t": ints}, pa.table({"t": ints})):
        names, cols = try_as_arrow_c_columns(source)
        assert names == ["t"]
        assert cols[0].type == pa.float64()
        # Every entry point (as_columns) reads Arrow tables, not only analyze().
        np.testing.assert_array_equal(as_columns(source)[1][0], [1.0, 0.0, 1.0])
    with pytest.raises(CausalTypeError, match="not numeric"):
        try_as_arrow_c_columns({"z": pa.array(["1", "2"])})
