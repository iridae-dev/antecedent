# Assurance

Antecedent's development applies high-assurance engineering principles. Method records name sources, implementation choices and deviations that limit published guarantees. Capability claims are tied to executing tests, with analytic checks, external comparisons, internal consistency and replay evidence labelled for what each establishes. Support and calibration have explicit scopes; CI checks whether their evidence still applies to the code. In supported workflows, results carry their assumptions, uncertainty and limits through reuse, export and downstream decisions.

This describes an engineering approach. It is not formal verification of the whole system, not a certification, and not proof that your causal model is true.

[How Antecedent checks its scientific methods](../guides/scientific-verification.md) follows the evidence end to end, with worked AIPW and arrow-strength examples, review digests and the separate requirements for calibration.

## Four kinds of evidence

These are different kinds of evidence. They do not combine into a single "validated" badge.

**Provenance.** Each method record names its source, its exposure to other implementations and the material deviations from it, and says which published conclusions transfer and which do not. For example, a route without cross-fitting does not inherit the guarantees of cross-fitted double machine learning, and a recorded comparison with another library's weighting run does not supply an external check of an augmented-weighting estimator. Records are in [provenance](https://github.com/iridae-dev/antecedent/blob/v3.1.0/assurance/verification/provenance/README.md).

**Independent checks.** A check states its proposition and its reference: an analytic truth, an independently constructed fixture, or a pinned external implementation. Internal consistency and frozen Antecedent outputs are labelled separately, and a comparison of one component establishes that component's behavior. See [provenance](https://github.com/iridae-dev/antecedent/blob/v3.1.0/assurance/verification/provenance/README.md).

**Supported combinations.** A combination of question, structure or design, evidence, inference and estimator is supported when it has provenance and an independent scientific check that currently passes; otherwise a release build refuses it with `not_supported` and names the missing evidence. The [support matrix](../support-matrix.md) lists them, and [support lookup](../support-lookup.md) finds the row for your request. The support status of the route that actually ran stays on the result.

**Measurement and calibration.** Measurement records describe how a published product performed on synthetic data. For an interval, a calibration record states the uncertainty construction, tested setting, sample sizes, coverage and Monte Carlo error. A result's calibration status depends on a matching record that still applies to the executing code. A release build refuses a producing unit when its required measurement is missing or flagged; what a current measurement reports, including below-nominal coverage or use outside its measured scope, is an annotation. CI checks evidence currency without rerunning every simulation on every change. See [uncertainty](uncertainty.md#reading-calibration-status).

## Claim vocabulary

The same words are used across the documentation, with the meanings in [results are claims](results-are-claims.md#the-standing-vocabulary): implemented, executes, identified, model conditional, supported, independently checked, calibrated, loaded, replayed, current authority, numerically certified. Avoid reading "verified" or "validated" without asking what was checked, by what, and under which conditions.

## Capability, support and scientific validity

Three propositions stay separate.

| Term | What it means | What it does not mean |
| --- | --- | --- |
| Capability | An implementation or type exists | Every combination using it is permitted |
| Supported route | A specific question, structure, evidence, inference and estimator route has provenance and an independent scientific check that currently passes, so it runs | The real-world causal assumptions are true |
| Scientific validity | The assumptions are appropriate for the real situation | Something software can establish from a successful call |

Scientific support and measurement are distinct: support is determined by verification, while release standing also requires current measurement for a unit that publishes a scientific product. The support matrix describes the measurement evidence associated with each row.

## What assurance does not cover

- Whether your assumptions hold in the real system. Software cannot establish that from a successful call.
- Combinations without executing evidence. Capabilities pages inventory what exists; the support matrix says what is supported.
- Statistical coverage where no matching record exists.
- Resource admission is not a measurement of process-wide memory.

## Where it shows up for you

Results report their identification, support, uncertainty, assumptions and calibration status in `result.inspect()`. Each result cites the published methods behind its route in `result.citations()` (see [citing a study](../guides/citing-a-study.md)) and reports what the measurement records of its unit say about each of its products in `result.measurement`. Exported artifacts carry identities and acceptance information. Refusals state which premise was not met. Those fields are the interface to the assurance machinery; you rarely need to read the records themselves.
