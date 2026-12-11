# From a notebook to a scientific system

![A prepared study creates separate immutable results; exported bytes and a separately retained expectation reach an independent consumer.](../assets/retained-executions.svg)

A notebook is often the beginning of a scientific workflow, not its final destination. This guide follows one reviewed question as data change, the design changes, and a result moves to another process. You will see what can be reused, when a new preparation is required, and how the consumer checks what it received.

The example uses synthetic data and the public API. It does not request a bootstrap interval; inspect a result’s actual standing before using its uncertainty downstream.

```bash
python examples/python/notebook_to_system.py
```

Install the matching package or development checkout using [installation](../start/installation.md). The [companion notebook](https://github.com/iridae-dev/antecedent/blob/v3.2.0/examples/notebooks/notebook_to_system.ipynb) presents the same journey interactively.

## 1. Prepare the question before fitting

The script declares a graph, an average effect and a synthetic table. `ant.prepare` retains identification without fitting anything. `study.inspect()` reports stage `prepared`. You see the question and its identification. The uncertainty slot is unavailable because nothing has executed yet.

## 2. Estimate and inspect an immutable execution

`ant.estimate(study)` computes the effect and returns an immutable `Outcome`. The study stays prepared. `result.refute(suite="cheap")` adds the requested diagnostics for that execution. The script asserts that refutation preserves the estimated value. Passing diagnostics does not establish that the graph is true. It does not establish that an interval is calibrated.

## 3. Rebind observations without rewriting history

`ant.rebind(study, data=...)` returns a new branch with the changed observations. In this example the updated outcome adds one unit for treated rows, so its estimated effect increases by exactly one. The earlier `result` still describes its original snapshot: refuting it afterward checks the original execution, not the new table.

## 4. Prepare again when the scientific design changes

The second study names randomized assignments and unit IDs by column. Changing the assignment column makes `ant.rebind` refuse and name `ant.prepare` as the remedy; the preceding successful result remains intact. Outcome-only rebinding, by contrast, retains the design.

`ant.prepare(changed_design, ...)` creates a new study, resolves the named declarations and repeats scientific checks. In this example, reversing the assignments reverses the effect.

## 5. Bind a mean to a consumer's scientific quantity

The composition example supplies a mixture mean. Its adapter explicitly declares units, population and regime before a decision consumes it. That binding preserves the source's standing. A mean does not supply a joint law or an interval.

## 6. Export and consume in a fresh process

`checked.export()` yields a typed artifact: bytes plus an expectation the producer can retain separately. The fresh subprocess reads the bytes and the separately retained identity. It checks that the answer is preserved. Loading never invokes a callback or recreates a live study. See [the producer/consumer recipe](saved-studies.md#across-a-process-boundary) for persistent files and invalid-consumption examples.

## Complete runnable source

<!-- example: examples/python/notebook_to_system.py -->

Expect prepared and executed inspection reports followed by `Fresh-process consumption preserved the answer and identity bindings.` The assertions check the designed numerical changes, immutable execution, refused design update, composition binding and fresh-process load.

Continue with [stop, continue or run longer](../tutorials/decide-under-uncertainty.md), [refusal and repair](refusal-recipes.md), or [the migration guide](../migration.md).
