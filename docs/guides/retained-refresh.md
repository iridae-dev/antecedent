# Keep results current: retained refresh and state publication

A long-lived analysis needs to account for both changing data and the standing of results built on them. A **retained refresh** updates the least-squares, scatter or conjugate summary as rows arrive, leave or change weight, checking each change against a fresh reconstruction. **State publication** records which results a data or premise event made stale and accepts a recomputed result through the identity of the prepared study that produced it.

Neither operation re-identifies or re-estimates by itself. Use the [staleness diagnostic](staleness.md) first to decide whether new data call for a refresh or a new preparation.

## Retained summary refresh

Runnable example: [`examples/python/retained_refresh.py`](https://github.com/iridae-dev/antecedent/blob/v3.2.0/examples/python/retained_refresh.py).

Start a refresh from a prepared study. The study's estimator decides the summary family.
`linear.adjustment.ate` keeps `ols`. `aipw` keeps `weighted_ols`. `bayesian.gcomp` under a
conjugate backend keeps `conjugate_blocks`.

```python
import numpy as np
import antecedent as ant
from antecedent.state import RefreshMutation, RefreshObservation, RetainedRefresh

t = np.tile([0.0, 1.0], 32)
z = np.repeat(np.linspace(-1.0, 1.0, 32), 2)
study = ant.prepare(
    {"t": t, "z": z, "y": 2.0 * t + z},
    graph=ant.Dag.from_edges(["t", "z", "y"], [("z", "t"), ("z", "y"), ("t", "y")]),
    query=ant.AverageEffect("t", "y"),
    estimator="linear.adjustment.ate",
    refute=False,
)
print(RetainedRefresh.family_of(study))                        # ols


def row(i: int) -> RefreshObservation:
    x = float(i % 7) / 3.0
    return RefreshObservation(i, (1.0, x), 1.0 + 2.0 * x + 0.1 * np.sin(1.7 * i))


refresh = RetainedRefresh.start(study, source="batch-0", width=2, rows=[row(i) for i in range(20)])
print(refresh.result()["beta"])

print(refresh.apply(RefreshMutation.append("batch-0", [row(i) for i in range(20, 30)])))  # updated
print(refresh.apply(RefreshMutation.window(15)))                                          # recomputed
print(refresh.apply(RefreshMutation.evict(20)))                                           # recomputed
refresh.verify()                           # cached result equals a fresh rebuild from the rows
```

An append updates the summary in place. A window, eviction, weight, mask or replacement
recomputes it from the retained rows. A refused change (an unknown source, a duplicate row id, a
wrong width, an unknown row) raises and leaves the summary exactly as it was.
`refresh.fresh_result()` rebuilds the result from the retained rows alone. That is what `verify()`
compares against.

`refresh.add_observations(source=..., rows=...)` is the same verified append entry for
other compatible summary families. A `conjugate_blocks` refresh also requires `block=...`:
a new block adds its sufficient statistics in place; an existing block is reconstructed
from retained rows. The Gaussian linear likelihood with a normal-inverse-gamma prior is the
conjugate route supported here. The posterior summary is conditional on that declared model;
it does not by itself identify or re-estimate a causal effect.

An observation is identified by its caller-declared `(source, id)`. Reusing that identity in
a different conjugate block is refused, including when a block retains only its summary. The
caller must use consistent source identities and establish independence of the new likelihood
contribution; different source names do not prove disjointness. The verified Python append
requires the rows needed for fresh reconstruction. Other summary families use the same append
interface when their retained sufficient state can serve it; operations requiring discarded
rows refuse.

## Say what you retain

A refresh that keeps every row can refit from them. One that keeps only the summary cannot.
It names what it no longer serves.

```python
from antecedent.errors import CausalStateError
from antecedent.state import RetentionPolicy

policy = RetentionPolicy.sufficient_statistics()
print(policy.result_mode, policy.no_longer_serves)
try:
    policy.require("refit_from_retained_rows")
except CausalStateError as error:
    print(error)                                   # summary-only cannot serve refit ...

summary = refresh.with_retention(policy)           # or refresh.summary_only()
print(summary.result()["beta"] == refresh.result()["beta"])
```

`RetentionPolicy.raw_history()` keeps every row. `RetentionPolicy.bounded_window(n)` keeps the
trailing `n`. A summary-only refresh refuses every change that needs rows, `verify()` included.

## Spill under the admission budget

```python
import tempfile
from antecedent.state import SpillRegistry

with tempfile.TemporaryDirectory() as directory:
    registry = SpillRegistry(directory, 1 << 20)   # budget never exceeds the execution's pool
    spilled = refresh.spill(registry, "study")
    print(spilled.mode, spilled.on_disk, registry.stats["spills"])
    back = spilled.reload()                        # an independent branch with its rows
    assert back.result().values == refresh.result().values
```

A spilled result serves a read of its disk artifact and refuses everything else until it is
reloaded. `RetainedBootstrap` keeps bootstrap replicate estimates the same way. It serves
`percentile_interval(level)` from the retained estimates.

## Publish a recomputed result into a `CausalState`

`CausalState` records what each data or premise event made stale. It never recomputes. A result is
published back only with the identities of the study that recomputed it:

```python
from antecedent.state import CausalState, publish_recomputed_results

state = CausalState(ant.Execution(cache=ant.CachePolicy.bounded(1 << 20)))  # result-cache budget
state.append_data(["x"], [np.arange(8, dtype=np.float64)])
_, query = state.register_average_effect(0, 1)
print(state.stale_queries() == [query])

identities = dict(ant.estimate(study).identities)
publish_recomputed_results(state, state.version, [(query, identities, 32)])
print(state.stale_queries())                       # []

state.append_data(["x"], [np.arange(8, dtype=np.float64)])
branch = ant.rebind(study, data={"t": t, "z": z, "y": 4.0 * t + z})
fresh = dict(ant.estimate(branch).identities)
publish_recomputed_results(state, state.version, [(query, fresh, 32)])
```

Publication refuses without changing any freshness stamp if the version advanced during recomputation, the data snapshot predates the latest data event, a premise event was answered by identical lineage, the query is unknown, or the cache budget was exceeded.

A query published this way is lineage-bound; unchecked `CausalState.refresh_results` refuses to restamp it. To compare lineages yourself, `antecedent.state.result_lineage_fingerprint(identities)` returns the 64-hex fingerprint of an outcome's identity layers.

Transported claims that rest on state queries recompute or withdraw from the same log. See
[assumption range and revalidation](assumption-range-and-revalidation.md).
