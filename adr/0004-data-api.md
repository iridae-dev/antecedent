# ADR 0004: Data, numerics and platform foundations

## Platform

- Rust edition 2024 on the toolchain pinned in `rust-toolchain.toml`.
- CPython 3.11 through 3.14.
- CI and wheel builds use these floors. The toolchain pin and this specification change
  together, with release notes.

## Linear algebra

`faer` is the default dense linear-algebra backend behind an operation-level
abstraction.

- `antecedent-stats` always depends on `faer`; it is required, not a feature flag.
- Public APIs expose library-owned matrix views. Callers never take `faer` types as the
  public causal API surface.
- Optional BLAS is additive. It never removes the default `faer` path from conformance
  testing.
- Backend swaps are measured on designated workloads.

## Data API

Public core APIs expose stable library-owned data views (`TableView`, `ColumnView`,
matrix views). Arrow is the preferred external and cross-language physical
representation, but Arrow crate types and any relational engine stay behind adapters and
are not the public causal API. `antecedent-data` provides the Arrow-backed
implementations and adapters.

- Algorithms operate on typed slices, bitmaps and prepared buffers after one dispatch at
  the column boundary.
- Materialization is explicit and recorded in execution diagnostics.
- The Arrow C Data Interface is an in-process import with an explicit lifetime. It is not
  a persistence format and not cross-process sharing. Durable array bytes are Arrow IPC
  (ADR 0002).
- Owned `f64` columns keep the invariant that a row is invalid exactly when its value is
  `NaN`. A backend that distinguishes null from a valid `NaN` compiles that policy before
  a kernel sees the column.
- The content identity of owned storage is `antecedent.data.storage.v1`. A projected or
  lazy plan does not replace that digest.
- Polars, DataFusion and DuckDB are not backends. Adopting one keeps the public view
  types and the platform floor, and edits this specification.

## Categoricals

Categoricals use dictionary-encoded `u32` category ids with immutable domains.
Missingness is a validity bitmap, never a synthetic category. Contrasts are explicit model
configuration stored in fitted artifacts. Raw category ids are never numerical magnitudes.

- Contrast coding happens during design compilation, not at column-view time.
- Unknown levels fail by default unless an `Other` level is declared.

## Temporal indexing

Temporal analysis uses stable `(VariableId, Lag)` identities and time-major dense indexes
for finite unfolding. Dense indexes are construction-time artifacts and are never
serialized. `Lag(0)` is contemporaneous; negative-lag conventions are confined to
import/export adapters.

- Graph and discovery hot paths use `DenseNodeId`, never string names.
- Serialized artifacts carry stable variable schemas and lag metadata, not dense node ids.
- A feedback schedule (ADR 0044) is likewise a construction-time dense index and does not
  change these identities.
