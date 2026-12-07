# Bring your own table

Bring a question and a table: this guide walks through an analysis using a CSV, pandas frame, mapping of NumPy arrays, or Arrow table. You will declare what the columns mean, state a causal graph, and inspect what the analysis did with your rows.

You need [Antecedent installed](../start/installation.md), numeric analysis columns, and a graph you can defend for the treatment and outcome. New to the workflow? Start with [your first analysis](../start/first-analysis.md).

The recipe below writes a temporary CSV so that it runs without a shipped dataset. Replace that path with your own file. Source: [`examples/python/your_data.py`](https://github.com/iridae-dev/antecedent/blob/v3.1.0/examples/python/your_data.py).

## Declare the meaning before estimating

| Input | Declare and check |
| --- | --- |
| Treatment | What contrast is being requested and how treatment is encoded. This recipe uses numeric 0/1. |
| Outcome | Units and observation mechanism; censoring and missingness require their own assumptions and supported routes. |
| Adjustment columns | Pre-treatment variables justified by the graph, not a convenient list of predictors. |
| Unit IDs | Stable observational or assignment units; a row index is not automatically a subject identity. |
| Target population | The default all-observed population or an explicit supported population declaration. |
| Design | For a randomized study, declare assignment probabilities and units through the experiment design API. |

<!-- example: examples/python/your_data.py -->

The simulated effect is 2. The script checks that the estimate lies within 0.3 of it. `study.inspect()` reports what preparation established before any fit. `result.answer.value` is the estimate. `result.inspect().calibration.status` says whether a measured coverage record supports its interval, and `result.measurement` what the records of its unit say about each product (see [read a result](../start/reading-a-result.md)). On your table the estimate is an effect only under the graph you declare. Nothing in the recipe tests that graph. The recipe stops at a missing required value. It does not fill or drop that value. For your data, choose and document an observation policy before preparing the analysis. See [the observation contract](../observation-contract.md).

Use numeric columns for this recipe. Inspect categorical encodings before generalizing it. See [Python workflow options](../python-options.md) for populations and data settings, and [preflight diagnostics](preflight-diagnostics.md) for fit-free checks.

## Columns the analysis reads

The table may hold more than the analysis uses. Strings, dates and identifier columns that the query, the graph and the estimator configuration do not name are never converted. They cannot refuse the numeric ingest. Columns are chosen by name. They are never chosen by position. A pandas index is not exported as a column. A filtered frame with a non-default index analyses the same rows as a reset one.

- A `Dag` or an edge list binds columns by name: the analysis reads the graph's nodes and every column the query or estimator configuration names, in the table's order.
- An `Admg`, `Pag` or `Cpdag` binds columns by name and order: the analysis reads exactly its nodes, in the graph's order, wherever they sit in the table.
- With no graph (discovery), every column is read and must be numeric.
- Design queries (panel, staggered, synthetic-control and similar) read only the columns they name; their identifier columns keep their labels.
- `ant.rebind(study, data=new_data)` reduces a new table to the prepared columns by name, so extra columns and a different column order are accepted.

A required column that is missing is refused with the column names. A selected column name that occurs twice, in a pandas frame or an Arrow table, is refused with the column names. A duplicated name among columns the analysis does not read is ignored.

## Files and large tables

`analyze`, `prepare` and `ant.rebind(study, data=...)` also take a Parquet file, a directory of Parquet files, or an Arrow IPC file or stream. Pass a path, or a handle from `antecedent.data.from_parquet` or `from_arrow_ipc`. Only the columns above are decoded, in bounded chunks charged to the admission pool. See [Parquet, Arrow IPC and large tables](large-tables.md). A path with an unrecognized extension that is not a directory is refused with `reason_code="invalid_argument"`.

## Cluster identifiers

Call `LinearAdjustment(se="cluster", cluster="site")` or `GlmAdjustment(se="cluster", cluster="site")`. That names the column of cluster labels. You do not pass `cluster_ids`. The column may hold strings or whole numbers. A missing or empty label is refused. Labels are encoded in first-seen order over the rows of the table you pass. The estimator keeps each label with its row. A row dropped for a missing treatment, outcome or adjustment value takes its label with it. A row dropped by a target-population predicate takes its label with it. `cluster_ids` must already be aligned to the rows the estimator uses.

The prepared study freezes the labels and a digest of their row assignment. The estimator identity digests them. `ant.rebind` refuses a table whose `site` column holds other labels or the same labels on other rows. The refusal happens before anything runs. The previous result stays intact. Call `ant.prepare(new_data, ...)` to declare new identifiers. The refusal carries a `receipt`:

- every row whose label moved (row, frozen label, supplied label)
- the labels a column of unique participants now repeats (a duplicate identifier on rebind)
- the standing `recompute` of any claim computed under the frozen identifiers

These estimators take named clusters the same way:

- `Aipw`
- `FrontdoorLinearTwoStage`
- `Aipw`, `DML` and `DRLearner` with `cluster_dml=`, through `ClusterDml(cluster=...)`

Other estimators take `cluster_ids` aligned to their analysis rows. Or they refuse a named cluster with the reason their variance does not read cluster labels.

`participant="pid"` on `prepare` or `analyze` names a column of participant labels (strings or whole numbers). `study.participants` returns the original label of every row of the prepared table. The labels are frozen with the study. `ant.rebind` refuses a table with other labels or another row count. `SampleSplit.participants(data, column)` returns the labels of the discovery and analysis rows by their original row ids. It refuses a participant on both sides. Transport studies have no table rows. They refuse `participant=`.

## Rebind or prepare again?

`ant.rebind` keeps the prepared scientific question and retained design. For named experimental assignments and IDs, supply outcome-only updates when the design is unchanged. Changed assignments, IDs, row order, graph or query require a new preparation for that change. [Notebook to system](notebook-to-system.md) demonstrates both operations and a refused design change.

## Where next

- [Missing values](missing-data.md): declare a missing-data policy instead of stopping at the first missing cell.
- [Sampling weights](sampling-weights.md) and [clusters](clustered-dml.md): rows that are not an independent, equally weighted sample.
- [Check a table before estimating](preflight-diagnostics.md) and [data quality diagnostics](data-diagnostics.md): fit-free checks.
- [Refusal codes and remedies](../reference/refusal-codes.md): what a refusal's `code`, `detail` and `remedy` mean.
