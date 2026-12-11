# Uncertainty

A causal answer can be uncertain in different ways, and Antecedent keeps the ways apart because they call for different responses. Reporting one interval for all of them would hide which one it covers.

## Kinds of uncertainty

| Kind | What it is about | How it appears |
| --- | --- | --- |
| Sampling | The finite data behind an estimate | A standard error, bootstrap or posterior interval, with a recorded construction |
| Parameter | Fitted parameters of a model | Posterior draws or a covariance |
| Structural (graph) | Which causal structure holds, when it is discovered or only partly oriented | A posterior over graphs, or an envelope across completions of a CPDAG or PAG, with `unidentified_mass` kept visible |
| Assumption | A premise that data cannot test, such as no unmeasured confounding or invariance across populations | A declared range or sensitivity grid, and where the conclusion changes |
| Numerical | Finite computation or simulation | A Monte Carlo band or numerical error; not a sampling interval |

Priors do not upgrade an unidentified atom to an identified one, and a failed estimation on an identified graph is *unevaluable* mass, a different axis from unidentified mass.

## Structural uncertainty

Discovered structure is evidence. Antecedent keeps compatible graphs in play, reports the belief on which the effect is not identified, and refuses to invent orientations the data do not support. An exact DAG posterior assigns probability to each graph; a CPDAG or PAG stands for many completions, and enumeration weight over completions is not posterior probability unless you supply a class prior. Because the identified-conditional mean excludes the unidentified share, a lone effect estimate is incomplete when unidentified mass is large enough to change a decision. Report the split. See [graph uncertainty](../graph_uncertainty.md).

## Assumption ranges are not intervals

A sensitivity range says what a quantity could be if the assumption holds anywhere inside the declared set. It is not a probability or a confidence interval, so the routes decline to put weights on it or add it to a sampling interval. Report the sampling interval beside the range, and state where the best action switches. See [sensitivity and robustness](../sensitivity-and-robustness.md).

## Joint uncertainty for contrasts and compositions

When an answer combines several uncertain quantities, the dependence between them matters. Rows from different fits are never paired by index; a row pairing is the statement that the rows are realizations of one joint law. Linear combinations and contrasts need a covariance or an aligned joint law; nonlinear functionals need an aligned joint law, and a covariance alone does not suffice. Subtracting two marginal interval endpoints does not give the interval of the contrast. If the dependence is unknown, the request is refused with a code that names the missing declaration. See [composition-aware uncertainty](../joint-law-propagation.md).

## Reading calibration status

An interval has a construction (how it was formed) and, separately, a measurement (whether a record measured the product it belongs to, and how it performed). Read it from the result:

```python
result.measurement
```

`result.measurement.products` lists, for each product the result's unit publishes, the `kind` of measurement (`interval_coverage`, `one_sided_coverage`, `success_rate` or `exact_agreement`), the `target` it is held to, the `measured` value over its `replicates`, the `record_id`, and the record's `currency`: `current` when it measured the current code, `owed_after_change` when the code changed since, `not_measured` when no record exists. `result.measurement.is_measured` and `is_complete` say whether some or every product has a current record. When none does, `result.measurement.reason` says why (`not_measured_yet`, `publishes_no_product`, `owed_after_code_change` or `no_evidence_unit`). See [reading a result](../start/reading-a-result.md#measurement).

A measurement belongs to a unit and a product, not to the method in general. A passing diagnostic, an identified effect and a successful run do not establish it. An interval can be a useful, well-defined construction and still have no record that measures it for the setting you ran.

A result is reported whatever its measurement says; the measurement annotates it and refuses nothing. Read each result's measurement rather than assuming one; the [support matrix](../support-matrix.md) lists which constructions have measurements.

## Point-only and enclosures

Some routes return a value with no interval, because no interval claim is supported. A finite-law decision value can be exact under the supplied law and still lack a sampling interval. Others return a structural envelope or an assumption range. Each label says what the range ranges over; none is a confidence statement unless its measurement says so.
