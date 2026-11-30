"""Producers are asked for bounded record batches before their Arrow stream is exported."""

from __future__ import annotations

import pytest

pa = pytest.importorskip("pyarrow")

from antecedent._data import bounded_arrow_reader  # noqa: E402
from antecedent.errors import CausalValueError  # noqa: E402

ROWS = 2_500
LIMIT = 400


def _table() -> pa.Table:
    return pa.table({"x": [float(i) for i in range(ROWS)], "k": list(range(ROWS))})


def _check(reader: pa.RecordBatchReader) -> None:
    sizes = [batch.num_rows for batch in reader]
    assert sum(sizes) == ROWS
    assert max(sizes) <= LIMIT


def test_one_oversized_batch_reader_is_split_and_keeps_every_value() -> None:
    table = _table()
    reader = pa.RecordBatchReader.from_batches(table.schema, table.to_batches(max_chunksize=ROWS))
    rebatched = bounded_arrow_reader(reader, LIMIT)
    assert pa.Table.from_batches(list(rebatched)).equals(table)


def _pyarrow_table():
    return _table()


def _stream_exporter():
    class Exporter:
        def __arrow_c_stream__(self, requested_schema: object = None) -> object:
            return _table().to_reader(max_chunksize=ROWS).__arrow_c_stream__(requested_schema)

    return Exporter()


def _polars_frame():
    pl = pytest.importorskip("polars")
    return pl.from_arrow(_table())


def _duckdb_result():
    duckdb = pytest.importorskip("duckdb")
    connection = duckdb.connect()
    connection.register("t", _table())
    return connection.sql("select * from t")


@pytest.mark.parametrize(
    "producer",
    [_pyarrow_table, _stream_exporter, _polars_frame, _duckdb_result],
    ids=["pyarrow-table", "stream-exporter", "polars-frame", "duckdb-result"],
)
def test_every_producer_type_is_rebatched_within_the_row_bound(producer) -> None:
    _check(bounded_arrow_reader(producer(), LIMIT))


def test_a_zero_row_bound_is_refused() -> None:
    with pytest.raises(CausalValueError, match=r"max_rows must be at least one row"):
        bounded_arrow_reader(_table(), 0)
