# Results are claims

A result of `0.23` has almost no scientific meaning by itself. A claim says what was changed, for whom, relative to what, under which structure, how the quantity was identified and estimated, what data supported it, what uncertainty it represents and which assumptions remain active. Antecedent returns claims. Read the claim before projecting it to a number, a report or an API payload.

```python
result = ant.analyze(data, graph=graph, query=query)
report = result.inspect()
report.identification, report.support, report.uncertainty, report.assumptions
result.measurement, result.citations()
```

`result.answer` is the answer; `result.inspect()` is the claim around it. This sketch names the slots; the [first analysis](../start/first-analysis.md) shows them with output.

## The parts of a claim

| Part | What it says |
| --- | --- |
| Answer | The value, bounds, response or structured result, and its kind |
| Target | The estimand: the quantity the question asks for, for a stated population and time |
| Assumptions | What was taken as given |
| Evidence | The data, experiments or declared laws behind it, and their support for the requested coordinates |
| Uncertainty | Which sources are represented, how an interval was built and what the measurement records say about it (`result.measurement`) |
| Methods | The provenance records behind the route that ran: published sources, documented deviations and review scope (`result.citations()`; see [citing a study](../guides/citing-a-study.md)) |
| Limits | What the claim does not establish |

## Answer shapes

| Kind | Meaning |
| --- | --- |
| `point` | A scalar claim under its recorded contract |
| `bounds` | A range determined by the declared structural knowledge |
| `partial` | A claim with unresolved identification or structural components |
| `response` | A curve, surface, derivative or intervention response |
| `structured` | Several linked results |
| `policy_value` | The value of a policy or intervention program |
| `distribution` | A distribution over outcomes rather than one number |
| `associational` | A noncausal description, labelled as such |
| `refused` | No claim; a typed refusal states why |
| `unavailable` | No usable claim, with a reason instead of fabricated precision |

Bounds are not automatically confidence intervals, and a confidence interval does not automatically represent graph uncertainty.

## Identified and model-conditional

An **identified** effect follows from the stated assumptions and evidence through an implemented identification route. A **model-conditional** response follows from a specified or fitted model: a cyclic equilibrium, a fitted joint response, a declared structural model. A model-conditional answer can be exact and useful; it does not say the design identifies the real-world effect. A fitted response, for example, does not establish identification of a whole intervention program that the data only assigned period by period.

## The standing vocabulary

These words name different checks. Each applies to a particular object, and none stands in for the others. Read them together in `result.inspect()`.

| Term | What it lets you say |
| --- | --- |
| Implemented | The capability exists in the build you are running |
| Executes | The declared request can run |
| Identified | Stated assumptions and evidence determine the target within the named identification scope |
| Model conditional | The result follows from the specified or fitted model |
| Supported | The named combination of question, structure, evidence, inference and estimator has provenance and an independent scientific check that currently passes, so it runs. A route that is not supported refuses in release builds with `not_supported` and names the missing evidence |
| Scientific refusal | A typed refusal because the combination is outside what the route can support; the result carries the reason code |
| Development build | A build that runs a route that is not supported and reports `would_refuse` beside the result |
| Independently checked | A named calculation or proposition was compared with an appropriate independent reference |
| Measurement | An annotation on the result's published products (`result.measurement`): per product, the record, its target and measured value, and whether it measured the current code. It never decides whether a route runs |
| Loaded | A saved result is intact and its recorded answer is kept; nothing is recomputed |
| Replayed | Opt-in replay recomputed every published part of a loaded result and each agreed |
| Current authority | A supported workflow checked the current standing of its sources for present use |
| Numerically certified | A named numerical proposition was established within its domain |

Two further distinctions come up constantly. A *frozen output* of Antecedent checks change against a recorded result; it is not an independent oracle. A *loaded* artifact is intact, and a *replayed* one was also recomputed and agreed; neither means the causal assumptions are true.

For a worked account of the evidence behind these distinctions, read [How Antecedent checks its scientific methods](../guides/scientific-verification.md).

## Successful execution does not upgrade the claim

A route that runs can still be model-conditional, and its interval can still be outside its measured scope or not measured. In those cases the result keeps that status in its report and in exported artifacts. A route that is not supported does not run in a release build; a development build runs it and reports `would_refuse`. When you build on a result, read the status of the route that actually ran. The [support matrix](../support-matrix.md) and [support lookup](../support-lookup.md) say which combinations are supported; [assurance](assurance.md) says what each kind of evidence establishes.

## What a claim is not

- Not a statement that the causal model describes reality. Antecedent aims not to make a stronger claim than the declared assumptions, evidence, implemented methods and data warrant.
- Not a number that survives serialization by itself. An exported result preserves its contract; loading it recreates the report, not the dataset or a live study.
- Not a diagnostic of your graph. A passing diagnostic and an identified effect do not establish a measurement.
