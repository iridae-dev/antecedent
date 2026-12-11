This stage gets your observations into a form the engine can use and checks them before you ask anything. You pass columns as a mapping of names to arrays, or point the engine at a Parquet or Arrow file. Most calls accept the plain mapping directly. `data.table` takes an owned, immutable copy once, so a study can be reused and rebound without reading the source again.

`diagnose_data` reports problems such as missing cells, constant columns, duplicate rows and thin treatment arms. It returns a report and never drops rows or changes the analysis. The `missing` module declares how a route handles missing values, and `population` names the group an effect should describe.

Next, [declare the structure](declare-structure.md) and then [declare a query](declare-queries.md).
