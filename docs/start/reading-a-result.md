# Reading a result

A result is a claim: an answer together with what it was asked, what it assumed, what evidence supported it and where it stops. This page shows where each part lives on the `Outcome` that `ant.estimate` and `ant.analyze` return. The examples continue [your first analysis](first-analysis.md), whose data are simulated with a known effect of 2.

Read in this order: the kind of answer, identification, uncertainty, measurement, support status, diagnostics, the methods behind the route, then the limits. The condition under which each is true is a property of that part, not of the whole result.

| Part | Where to read it |
|---|---|
| Kind of answer, then the number | `result.answer.kind`, `result.answer.value` |
| Identification | `result.inspect().identification.summary` |
| Assumptions | `result.assumptions` |
| Uncertainty | `result.uncertainty.summary`, `result.value.interval_bindings` |
| Support | `result.support` |
| Diagnostics | `result.diagnostics` |
| Measurement | `result.measurement` (`.unit`, `.products`, `.is_measured`, `.is_complete`, `.reason`) |
| Methods | `result.citations()` |
| Refusal | `result.accepted`, `result.refusal.code` |

## The answer

Start with `result.answer.kind` before extracting a number.

| Kind | What you have | Where to look |
|---|---|---|
| `point` | One scalar estimate | `answer.value` |
| `bounds` | A range of effects allowed by the identified structures | `answer.bounds` |
| `partial` | An answer limited by incomplete identification | `answer.detail`, any `answer.bounds`, and `result.value.envelope` |
| `response` | A curve, surface or derivative | `result.response` / `result.value.estimate` |
| `structured` | Several related results, such as temporal mediation | The query's fields, such as `result.value.mediation_grid` |
| `policy_value` | The value of a policy or intervention program | `answer.value` or `answer.structured` |
| `distribution` | A distribution over outcomes rather than one number | `result.distribution` |
| `associational` | A labelled description of the observed data, never a causal effect | `result.value.association` |
| `unavailable` | No usable claim | `answer.detail` |
| `refused` | A typed refusal | `result.refusal` |

`result` is an `Outcome`. The specialized result a query produces is `result.value`, and its family-specific fields are read there. `answer`, `inspect()`, `uncertainty`, `support`, `assumptions`, `diagnostics`, `provenance`, `citations()`, `measurement`, `identities`, `export()` and `study` are read on the outcome itself. Bounds describe what the assumptions determine; they are not a confidence interval. A `partial` answer does not supply an unrestricted scalar or curve.

## Identification

`result.inspect()` reports whether the declared graph, design and evidence determine the requested quantity, and under which assumptions:

```python
report = result.inspect().to_dict()
print(report["identification"]["summary"])
print(result.assumptions)
```

Identification depends on what you declared. More observations cannot repair a missing causal assumption, and a successful run does not show that the graph is true.

## Uncertainty

`result.uncertainty` states what kind of uncertainty is reported. Three different things can be called a range:

- a **sampling interval** describes variation across repeated samples under the method's assumptions;
- a **structural range** describes variation over graphs or other structural alternatives;
- a **sensitivity range** describes how far the answer could move under a stated departure from an assumption.

These are not interchangeable. Read how each interval was formed from the executed result's bindings, which report what the execution did rather than what was requested:

```python
for binding in result.value.interval_bindings:
    print(binding.method, binding.level, binding.dependence, binding.replicates_ok)
```

`method` names the construction (`analytic_se`, `bootstrap_se`, `circular_block_se`, `posterior_quantile`, `identified_set`, `anderson_rubin` and others, or `none`), and `dependence` names the dependence rule (`iid`, `cluster`, `serial_hac` and so on). `level` is `None` when no interval was formed. See [uncertainty](../concepts/uncertainty.md).

## Measurement

`result.measurement` annotates the reported intervals and other products with what the assurance records of the unit the result ran under hold. The annotation refuses nothing: the interval is reported whatever the measurement says, and a result that does not refuse is verified.

```python
print("Measurement:", result.measurement)
for product in result.measurement.products:
    print(product.product, product.record_id, product.currency, product.kind, product.target, product.measured, product.replicates)
```

The measurement carries:

- `unit`: the evidence unit the result ran under, as `"<kind>:<record id>"`, or `None` for a result decided under none.
- `products`: one `MeasuredProduct` per assay of each published product. Each has the `product` name, the `record_id`, the `currency` of the record, and, once a record exists, the `kind`, the `target` it is held to, the `measured` value, the `replicates`, and the `measured_rows` range of sample sizes.
- `is_measured`: at least one product carries a current measurement. `is_complete`: every product does. `product(name)` returns the assays of one product.
- `reason`: why no product carries a current measurement, and `None` otherwise.

| `kind` | What `measured` is held against `target` |
|---|---|
| `interval_coverage` | Achieved coverage of an interval against its nominal level |
| `one_sided_coverage` | Achieved rate of a one-sided criterion against its target rate |
| `success_rate` | A success rate, such as recovery of a planted graph or decision correctness, against its target |
| `exact_agreement` | Agreement with hand-computed values, with a target of 1 |

| `currency` | Meaning |
|---|---|
| `current` | The record measured the current code |
| `owed_after_change` | The record exists, but the code changed since it was measured |
| `not_measured` | No record exists yet |

| `reason` | Meaning |
|---|---|
| `not_measured_yet` | No product has a record yet |
| `publishes_no_product` | A decision, derivation or receipt with no computed value to score |
| `owed_after_code_change` | Records exist but none measured the current code |
| `no_evidence_unit` | The result was decided under no evidence unit |

An implemented interval, an identified effect or a passing diagnostic does not establish that a product was measured. Measurement is recorded per unit and product. [Assurance](../concepts/assurance.md) describes what a record holds.

## Support status

"Support" names two different things; read them separately.

- **Empirical support of this answer.** `result.support` records the empirical support for the answer, for example overlap or sample size for the target population.
- **Support of the route.** A route is supported when a named combination of question, structure, evidence, inference and estimator has provenance and an independent scientific check that currently passes. A route that is not supported refuses in release builds with `not_supported` and names the missing evidence; a development build runs it and reports `would_refuse` beside the result (`result.value.would_refuse` on an effect analysis, always empty in a release build). Look a combination up in [support lookup](../support-lookup.md).

The measurement of a product is an annotation, not a condition for running. Successful execution does not upgrade the scientific claim.

## Diagnostics

`result.diagnostics` assesses the data and the estimator's fit: balance, overlap, residual checks and similar. Diagnostics can show a problem. A passing diagnostic does not prove the causal model.

## Methods and citations

`result.citations()` lists the published sources behind the route the result executed, the identification strategy and the estimator the plan resolved, once each, with the caveats (documented deviations from the published method, what the method review did not cover) of the records that cite them and each record's id and digest. `antecedent.citations.provenance_of(result)` gives the records themselves. A refusal executed no route, so it cites nothing. Provenance is descriptive: it changes no number, support status or measurement annotation. `result.provenance` is a different thing, the execution's own provenance graph. To cite the methods of a whole study, see [citing a study](../guides/citing-a-study.md).

## Limits

A result also records what it does not establish. Read the assumptions that remain active, the products whose measurement is not current, and any `partial` or `bounds` answer. An exported result preserves its contract. On load, `acceptance` reports whether the artifact is intact and, when replay was requested, what was recomputed and whether it agrees; it does not say whether the causal assumptions are true. See [results are claims](../concepts/results-are-claims.md).

## Refusals and raised errors

A valid question that the declared structure cannot answer returns an `Outcome` with a typed `refusal`: `result.accepted` is false and `result.refusal.code` names the reason. The refusal says what was asked, what is missing and what would resolve it. Missing evidence, nonidentification, an unavailable implementation, an exhausted search and an operational failure are different conditions with different remedies.

| Reason | What to inspect next |
|---|---|
| `effect_not_identified` | Review the graph and missing causal assumptions. More rows alone cannot fix identification. |
| `estimator_inference_mismatch` | Check whether the selected estimator supports the requested inference method. |
| `population_not_estimable` | Check the estimator's supported target populations. Changing the population changes the question. |
| `score_table_unavailable` | Retargeting needs prepared scores; check the supported retargeting workflow. |

These are four common reasons; [refusal codes](../reference/refusal-codes.md) is the reference catalog of codes and remedies.

Invalid arguments, cancellation, resource limits and callback failures raise `ant.CausalError` subclasses instead of returning an outcome. Opt in with `on_refusal="describe"` to keep the refusal as the primary outcome and read a separately labelled `associational` description and an `evidence_plan` beside it. See [refusals](../concepts/refusals.md) and [the fallback guide](../guides/fallback.md).
