# Bring data into Antecedent

Your data might begin as a pandas frame, NumPy arrays, an Arrow table or a Parquet dataset much larger than memory. Antecedent can work from each, but the right entry point depends on whether you want a reusable in-memory snapshot or a projected, file-backed scan. This guide follows the data from your application into a scientific study, including ownership, types, memory and identity.

## Choose an input

| What you have | Python | Rust |
| --- | --- | --- |
| Numeric columns already in memory | Pass a mapping of names to arrays, a pandas frame or an Arrow table to `ant.prepare` / `ant.analyze`; use `ant.data.table` to retain a reusable snapshot. | Build `TabularData::from_f64_columns`, or use the Arrow adapters and `TableView`. |
| Parquet file or same-schema directory | Pass a path or `ant.data.from_parquet(...)`. | Open `antecedent::analysis::file_table::TableFile`. |
| Arrow IPC file, stream or Arrow C stream | Use `ant.data.from_arrow_ipc(...)`, a supported path, or a `__arrow_c_stream__` exporter such as PyArrow, Polars or DuckDB. | Use `TableFile`, `TableStream`, or the Arrow C adapters, depending on the source. |
| CSV | Read it into a supported in-memory table first, for example with pandas. | Parse it into supported columns or use an Arrow-compatible reader. |

See [your first analysis](../start/first-analysis.md) for installing and running the Python and Rust workflows. File formats and the exact supported types are described in [Parquet, Arrow IPC and large tables](large-tables.md).

## Start with an in-memory table

In Python, a mapping is enough for a small analysis. An explicit snapshot is useful when several studies or branches share the same data:

```python
import numpy as np
import antecedent as ant

rows = ant.data.table({
    "treatment": np.array([0.0, 0.0, 1.0, 1.0]),
    "outcome": np.array([0.0, 0.0, 2.0, 2.0]),
})
print(rows.num_rows, rows.bytes_copied)

study = ant.prepare(
    rows,
    graph=[("treatment", "outcome")],
    query=ant.AverageEffect("treatment", "outcome"),
    inference=ant.Frequentist(bootstrap=0),
    refute="none",
)
```

The snapshot owns mutable numeric input so later changes to the caller's arrays do not silently change the retained table. Its read-only views can share native buffers with compatible consumers and branches. `rows.bytes_copied` and `rows.bytes_borrowed` expose the snapshot's account; `ant.data.ingestion_receipt(...)` gives a more detailed conversion and ownership account. Explicit `borrow=True` is a different contract: compatible borrowed Arrow buffers, including writable aliases, must remain unchanged for the full retained lifetime. It is not a promise that every input is zero-copy.

In Rust, the corresponding basic constructor takes named slices:

```rust
use antecedent::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let data = TabularData::from_f64_columns([
        ("treatment", &[0.0_f64, 0.0, 1.0, 1.0][..]),
        ("outcome", &[0.0_f64, 0.0, 2.0, 2.0][..]),
    ])?;
    // Use `data` with Study::tabular(data), a graph and a query.
    Ok(())
}
```

The `TableView` interface exposes typed columns and validity; Arrow `RecordBatch` and Arrow C adapters provide other ways to construct tables. See the [data API](https://docs.rs/antecedent-data/) and [bring your own table](your-data.md) for named columns, participant and cluster IDs, and a complete analysis.

## Read only what the study needs

For files, opening reads schema and footer information; execution can then plan a projection and decode needed columns in bounded chunks:

```python
import antecedent as ant

orders = ant.data.from_parquet("orders.parquet")  # a file or same-schema directory
print(orders.schema, orders.num_rows)
result = ant.analyze(
    orders,
    graph=[("age", "offer"), ("age", "sales"), ("offer", "sales")],
    query=ant.AverageEffect("offer", "sales"),
)
```

The required set is more than the outcome alone: it includes columns needed by the graph, query, estimator, validation, weights, splits and missing-data policy. A projection that removes a required column is refused. Unused columns need not be decoded. A pandas index is not implicitly turned into a data column; selected names and duplicate-name handling are described in [bring your own table](your-data.md#columns-the-analysis-reads).

In Rust, the same file layer makes the scan explicit:

```rust
use antecedent::analysis::file_table::{ReadOptions, TableFile};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let source = TableFile::open("orders.parquet")?;
    let plan = source.plan_columns(&["offer", "sales", "age"], ReadOptions::default())?;
    // Use the plan with a supported file-backed route or a reader and execution context.
    Ok(())
}
```

The default chunk size is 65,536 rows. The execution context's admission pool is charged for work as it is admitted; an insufficient budget produces a refusal instead of silently exceeding it. Some routes stream sufficient statistics, while routes that need a resident design quote and materialize it. **File-backed input does not make every estimator streaming.** Arrow IPC batches retain the size selected by their writer. [The large-table guide](large-tables.md#memory-chunks-quotes-and-refusals) explains quotes, chunk sizing and the supported capacity routes.

## Preserve meaning and know what changed

Ingestion preserves supported typed values and null masks rather than silently treating every column as a float. Narrow floats can widen exactly; integers, timestamps, booleans and categories retain their respective representations at the file layer. Unsupported nested, binary and decimal columns are refused there. An analysis may impose further numerical requirements, including refusing integers that cannot be represented exactly as binary64. Missing values need a declared [missing-data policy](missing-data.md).

A complete file scan produces a content identity over the row count, names, kinds, category domains and values. It is independent of chunk size and physical row-group layout; a changed value changes the identity. The identity is available only after a complete first scan. For studies that bind participant or cluster identities, changes to those bindings can require a new preparation rather than an observation-only rebind.

Ingestion makes the data available; it does not prove that the graph, sampling design or missingness assumptions are right. Start with [data diagnostics](data-diagnostics.md), then inspect the prepared plan and the result's assumptions. For how a study retains its input identity and how changes affect reuse, see [save, replay and compose scientific work](saved-studies.md).
