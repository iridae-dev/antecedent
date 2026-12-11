# Inspect data quality before estimation

Before fitting a model, inspect the table for problems that may affect the analysis: missing or non-finite values, constant columns, heavy tails, duplicate rows and nearly empty treatment arms. The report can also flag low numeric resolution and near-constant columns.

`ant.prepare(...)` collects a bounded `DataDiagnosticsReport` without fitting and stores it on `study.data_diagnostics`. To inspect a table without preparing a study, call `ant.diagnose_data(...)`.

The report describes findings in the context of the question's treatment, outcome and adjustment roles. It does not drop rows, choose an estimator, change the adjustment set, or decide identification or support. A finding invites investigation; it is not a p-value or an automatic rejection of the causal model.

```python
import numpy as np
import antecedent as ant

rows = {"t": np.arange(200, dtype=float) % 2,
        "y": np.arange(200, dtype=float) % 10}
study = ant.prepare(rows, graph=[("t", "y")],
                    query=ant.AverageEffect("t", "y"),
                    estimator="linear.adjustment.ate", refute=False)
report = study.data_diagnostics
for finding in report.findings:
    print(finding.code, finding.observation, finding.criterion, finding.next_action)
```

Each finding carries its `code` (such as `data.missingness` or `data.treatment_imbalance`),
a `severity`, the `columns` and `roles` it concerns, the measured `observation`, the
`criterion` it met, an `interpretation`, a `next_action`, and `sampled`, which says whether
the measurement came from a row sample rather than the full table.

`report.columns` contains typed column summaries. `report.checks` records every check with
a `status` of `evaluated`, `not_evaluated` (with a `reason`, such as a disabled suite or too
few observed values) or `not_applicable`. Missing values and infinities count
as non-finite. Undefined moments stay absent (`None`). Severities are `review`,
`informational` and `blocking`. `blocking` is reserved
for preflight execution requirements, such as a rank-deficient
regression design. Collecting that finding never itself refuses preparation.

Runnable example: [`examples/python/data_diagnostics.py`](https://github.com/iridae-dev/antecedent/blob/v3.2.0/examples/python/data_diagnostics.py).

Prepared inspection and `repr(study)` show bounded finding counts. Python emits
no warnings. Reports and their nested collections are immutable Python values.

## Choose checks and thresholds

```python
suite = ant.DataDiagnostics(skewness=3.0, duplicate_rows=False)
print(suite.checks)  # Native registry: stable codes, policy families and applicability.
study = ant.prepare(rows, graph=[("t", "y")],
                    query=ant.AverageEffect("t", "y"),
                    estimator="linear.adjustment.ate", refute=False,
                    data_diagnostics=suite)

# Disable automatic collection, then evaluate explicitly when needed.
quiet = study.reconfigure(data_diagnostics=False)
assert quiet.data_diagnostics is None
from antecedent.outcomes import require_success
explicit = require_success(quiet.diagnose_data(suite=suite))

# Standalone diagnostics work even when causal preparation would refuse.
standalone = ant.diagnose_data(rows, roles={"t": "treatment", "y": "outcome"},
                              contrasts={"t": (0.0, 1.0)})
```

Standalone calls return a report. Prepared calls return an `Outcome`, following
`diagnose()` and `diagnose_fit()`. `suite=` accepts a `DataDiagnostics` declaration.
`prepare_many(..., data_diagnostics=...)` accepts the same setting. It exposes a tuple of
retained member reports. Shared table profiles are computed once per compatible policy
during batch preparation. Explicit batch diagnostics return an `Outcome` containing a tuple
of reports.

| Check | Default review rule |
| --- | --- |
| Missingness | At least 5% missing/non-finite cells, with at least one missing cell |
| Constant | One distinct observed measurement |
| Near constant | Modal fraction at least 99% |
| Repeated values | Modal fraction at least 50%, unless already near constant |
| Shape | Absolute population skewness above 2; population excess kurtosis above 10 |
| Low resolution | At least 1,000 observed values, at most 20 distinct values, and distinct fraction at most 1% |
| Duplicate rows | At least one repeated row over the inspected columns, excluding its first copy |
| Treatment imbalance | Smallest declared contrast-arm fraction below 5% |

Concentration and shape checks require at least 100 observed sample values.
Constants can be described on smaller samples. Shape and resolution warnings are
scoped to suitable scalar numeric value types; binary and categorical values are
not interpreted as continuous measurements. Unspecified numeric resolution is
informational; `data.unexpected_discretization` requires a declared continuous
variable. These thresholds are descriptive defaults, not calibrated scientific
acceptance criteria. Population moments use divisor `n`; no bias correction or
normality test is implied.

## Cost and coverage

Basic counts scan every row. Shape, sample distinctness, missingness patterns and duplicate checks inspect at most 4,096 evenly spaced row indices by default. That selection is deterministic across seeds and threads; it is not a random sample or a guarantee of representativeness. Each relevant check and finding records whether it used a sample, and sampled duplicate counts and cardinality are not extrapolated to the full table.

Duplicate equality normalizes signed zero and uses one missing token for missing or non-finite cells. It preserves typed integer and categorical equality and covers all retained inspected columns. Equal rows do not establish that the records describe the same real-world observation.

Preflight relationship checks run automatically only on complete designs with
at most 4,096 rows and 64 adjustment-design columns. A wider or taller design is
explicitly not evaluated. A sample rank is never passed off as full-table rank.
Use `DataDiagnostics(max_sample_rows=None)` in an explicit call to request
full-table profiling. That also removes these bounded preflight limits. Memory admission
and cancellation still apply. Explicit calls raise operational errors when the
requested work cannot be admitted. Automatic diagnostic resource admission
failures produce unavailable coverage. They do not refuse the causal analysis.

Temporal and event inputs are profiled as retained table values. The report asserts nothing
about timestamp regularity, independent observations, or temporal model validity.
Panel and multi-environment preparations retain an explicit not-evaluated report.
Inspect individual tables with the standalone call.

## Evidence and lifecycle

`report.to_json()` exports the report, including its version, content snapshot identity,
diagnostic context, policy, measurements and coverage. Its canonical identity binds these
values. No wall-clock timestamp or execution seed enters the report identity. Diagnostic
settings do not enter the analysis identity or the claim identity.

Rebinding data and refreshing a prepared study rebuild diagnostic evidence for the
new retained snapshot. Reports already read from the original study remain
unchanged. A failed refresh publishes neither new data nor a replacement report.
In Rust, the standalone call is `antecedent::diagnose_data`. Prepared Rust handles expose
`data_diagnostics()` and `diagnose_data(&policy, &ctx)`. Configure collection with
`StudyBuilder::data_diagnostics(Some(policy))`. Disable it with `None`. Batch builders
expose the same setting.

## Related checks

[Preflight diagnostics](preflight-diagnostics.md) keep their own execution
requirements and relationship checks. [Staleness](staleness.md) compares snapshots
under its own policy. Fitted diagnostics and scientific refuters remain explicit.
This suite fits no model. It runs neither of them.
