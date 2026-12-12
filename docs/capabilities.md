# Capabilities

This page lists what exists in Antecedent, area by area: each section names the
capabilities, their entry points and the limits each states. Read an entry as
"this is implemented", then look up whether your exact combination is supported in
the [support matrix](support-matrix.md) or [support lookup](support-lookup.md).

The inventory is not the product's mental model or a promise that every
combination can run. Read
[assurance](concepts/assurance.md#capability-support-and-scientific-validity) for the distinction between capability,
supported execution, and real-world scientific validity. The [support matrix](support-matrix.md)
is the public **support** for analysis cells. Support is one count of supported
units (matrix cells, graphless rows and capabilities outside the matrix); API
routes named here are entry points of those units and are not counted.
Presence here does not mean every
query × graph class × structure × inference × validation combination runs.
For selection guidance and product boundaries, see [Comparison](comparison.md).

Reading convention: `ant.analyze(...)` and `ant.estimate(study)` return an `Outcome`.
Where this inventory names a field of the specialized result (`result.survival`,
`result.panel_did`, `result.longitudinal_regime`, `result.interference` and similar),
read it on the outcome's value (`outcome.value.survival`); `outcome.answer`,
`outcome.inspect()`, `outcome.uncertainty`, `outcome.support`, `outcome.provenance`,
`outcome.export()` and `outcome.study` live on the outcome itself.
The [decision contract](decisions.md) connects native and external claims to
decisions, study ranking and portable bundles; [measured scalar adapters](population-time-uncertainty.md)
support specified Bayesian, nested-Markov, temporal and recovery intervals under
separate source-bound contracts, without adding arbitrary analysis-grid cells.

## Python workflow and interoperability

The [notebook-to-system journey](guides/notebook-to-system.md) connects retained
identification, staged execution and durable consumption. Studies expose
`identification` and `inspect()` before execution; each `ant.estimate(study)` returns its own immutable `Outcome`, and a changed design needs a new `ant.prepare(...)`;
all named design rebinding paths protect the prepared assignment and ID bindings.
Results support deferred refutation against their retained execution snapshot
(`outcome.study.refute(suite=...)`).

Scientific read models share immutable nested records, JSON-safe independent
`to_dict()` exports and typed inspection. Adaptive methods return named payloads;
reliability diagnostics expose typed records. Root and submodule imports preserve
static typing while modules remain lazy at runtime. Callback executions retain
session ownership and transfer through explicit export/resume.

`results.MeanSource` unifies checked mean handoffs into decision and inverse queries.
Producer-specific `as_mean_source(...)` adapters require missing scientific declarations
and preserve point-only standing. `export()` returns a typed `ExportedArtifact` (bytes via `bytes(artifact)`) retaining
expectations and export metadata, `artifacts.inspect()` reads metadata, and shared
`load(..., expected=..., context=...)` delegates to existing scientific consumers.
These conventions add no laws, intervals, calibration evidence or analysis-grid supports.
See [the migration guide](migration.md) for the 3.0 forms, and [Migrate from 3.0 to 3.1](migration-3.1.md) for compiled declarations, study resume, and the refusals a 3.1 caller reads.

## How to read capability claims

The matrix has three states:

* **supported** — the staged route has provenance, current independent scientific passes,
  and current evidence crediting them to its published result;
* **n/a** — the coordinate does not denote and is a typed impossibility;
* **not supported** — the coordinate is meaningful, but this release does not
  support it. The route refuses in release builds with a scientific refusal; a
  development build runs it and reports `would_refuse`.

Calibration status (`calibrated`, `outside_measured_scope`,
`measured_below_nominal`, `not_measured`) describes the scope of an interval
measurement. Graphless rows, capability records, and producer declarations identify
units outside the matrix. The same evidence rule applies to each published result.
The full model is in
[How Antecedent checks its scientific methods](guides/scientific-verification.md#the-evidence-model). Evidence kinds are scoped: a known-truth fixture may pin
only identification or an effect point, while an internal cross-check may establish
prepared-vs-fresh consistency without pinning the scientific target. Read each
row's `limitations`; a shared method name is not a parity claim.

A supported row means the staged runtime path, refusal boundary, and recorded evidence
contract are exercised for that coordinate. It does not mean causal assumptions were
verified from the data, intervals are universally calibrated, identification is complete
beyond the named subset, or parametric restrictions disappeared. In particular, priors
cannot convert a nonidentified estimand into an identified one.

The matrix lists earned support at analysis level. Declared candidates include
temporal policy cells: per-horizon
`TemporalMediationEffect`, multi-step and joint `Sequence` overlays,
observation-adjusted temporal curves (Frequentist IPCW pairs and the
parametric Bayesian observed-data CAR route), DBN-posterior mixtures on
the contrasts the handle already runs, and bounded prior transfer on
named Pulse / Sustained / ResponseCurve cells. It also includes retargetable
prepared AIPW scores (AllObserved iid AIPW and cell-AIPW only; `analyze()`
does not always return scores), exceedance functionals, cell-saturated joint AIPW,
`TieredBackground` as a fast path over ADMG / PAG adjustment, and joint
influence-function standard errors on static Cpdag / Pag effect and response
aggregates. Unknown tiers retain distinct canonical scenario effects.
Completions stay envelope atoms; the runtime class is not collapsed.
Static Cpdag / Pag Frequentist aggregates publish joint-IF standard errors.
A static class effect whose completions disagree — Cpdag / Pag average and
conditional effects, Frequentist and Bayesian, and an Unknown tier's canonical
scenarios — publishes the identified set over its identified completions
alongside that aggregate, with every completion's value and enumeration weight
and with unidentified, unevaluable and incomplete-search mass kept apart. A
point-identified class effect still publishes a point.
Frequentist DBN Pulse/Sustained mixtures publish shared outer-block
bootstrap uncertainty. TemporalCpdag/TemporalPag class envelopes publish a
shared circular-block mixture SE (frozen-weight aggregate over identified
atoms; unidentified mass is retained, not mixed) and Imbens–Manski
identified-set intervals with per-completion endpoints; Bayesian class envelopes
publish the product-posterior envelope quantile (completion posteriors from
distinct `StreamDomain` RNG streams) at Imbens–Manski tails; both are flagged
`truncated` over a capped
completion enumeration. Temporal PAG results retain MAG
completions and disclose finite-window audit caps. Not every meaningful
coordinate is supported: cheap/full validation of `ChangeAttribution`,
cheap/full `Counterfactual` on a `Pag` or over PAG posterior atoms, and full
validation of a `NestedCounterfactualEffect` over DAG posterior atoms refuse
with a named reason. Importability is not support. The
[support matrix](support-matrix.md) is the public support.

The two-arm randomized survival utilities cover Kaplan–Meier curves/RMST,
Aalen–Johansen cumulative incidence, delayed entry under the marginal
observation contract, and a separate caller-supplied IPCW curve/RMST route.
The randomized survival and competing-risk curves run through retained
`prepare` / `analyze` as well as the direct utilities. The unweighted route
requires marginal `IndependentGiven(())`; the retained IPCW route accepts
caller-supplied censoring survival columns and an explicit conditional
`IndependentGiven` claim. It also combines those fixed probabilities with
delayed entry under the narrower marginal `IndependentGiven(())` claim. An
explicit bootstrap count adds arm-stratified
subject-resampling pointwise intervals for RMST and fixed-horizon survival or
cause-specific incidence contrasts. For unweighted studies with at least 80
subjects per arm and 399 bootstrap draws, the retained result also reports a
simultaneous 95% band for the full survival or cause-specific incidence
difference curve. This band is distinct from the scalar pointwise intervals.
Known censoring probabilities stay fixed with their subjects and are not fit
or independently verified; simultaneous bands for this weighted path are
refused. Marginal delayed-entry studies, with or without fixed known censoring
probabilities, can report scalar pointwise intervals after their separate
repeated-sampling gates, but no simultaneous band. A separate exact
[graphless support](graphless-support-matrix.md) covers only the unweighted,
no-entry, individually randomized survival route when at least 120 subjects
per arm and 299 valid subject-bootstrap draws produce both pointwise scalar
intervals for RMST and survival at the fixed horizon. Two 2,000-study
known-truth checks run at that support boundary. The full-curve band and
competing-risk or weighted contrasts do not inherit this scalar support. See
[Survival outcomes](guides/designs/survival-outcomes.md).

## Supported coordinates

The per-query counts and the grouped supported coordinates are generated from the support registry.

<!-- generated:query-inventory:begin -->
Generated from `assurance/support/generated/support_axes.toml` and the compiler's recipes
(`assurance/support/generated/matrix_recipes.toml`) by `scripts/generate_claim_inventory.py`.
Supported coordinates are grouped only where the cell lists the full product
of the structures, inferences, and validations shown. A coordinate that is
not listed is n/a or refused; a refused coordinate's recipe refusal names its reason.
The [support matrix](support-matrix.md) is the support.
Do not edit this block by hand.

| Query | Supported | n/a | Refused |
|---|---:|---:|---:|
| AnomalyAttribution | 144 | 36 | 0 |
| AverageDerivative | 144 | 36 | 0 |
| AverageEffect | 156 | 24 | 0 |
| ChangeAttribution | 144 | 36 | 0 |
| ConditionalEffect | 90 | 90 | 0 |
| Counterfactual | 144 | 36 | 0 |
| DirectionalDerivative | 144 | 36 | 0 |
| Elasticity | 144 | 36 | 0 |
| InterferenceQuery | 144 | 36 | 0 |
| InterventionalDistribution | 144 | 36 | 0 |
| InterventionResponse | 150 | 30 | 0 |
| MediationEffect | 90 | 90 | 0 |
| NestedCounterfactualEffect | 144 | 36 | 0 |
| PathSpecificEffect | 144 | 36 | 0 |
| PointDerivative | 144 | 36 | 0 |
| PulseEffect | 72 | 108 | 0 |
| ResponseCurve | 144 | 36 | 0 |
| ResponseJacobian | 144 | 36 | 0 |
| SemiElasticity | 144 | 36 | 0 |
| SustainedEffect | 72 | 108 | 0 |
| TemporalConditionalPulse | 72 | 108 | 0 |
| TemporalConditionalSustained | 72 | 108 | 0 |
| TemporalMediationEffect | 72 | 108 | 0 |
| TransportQuery | 144 | 36 | 0 |

**Supported units: 3930 (matrix cells 3006, graphless rows 135, capabilities outside the matrix 549, constructions 240); not supported: 0 (verification evidence owed only 0, other 0).**

The table covers the 3006 supported matrix cells. The headline also counts graphless rows, capabilities outside the matrix, and constructions.

| Query | Graph class | Structures | Inferences | Validations | Cells |
|---|---|---|---|---|---:|
| AnomalyAttribution | Dag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| AnomalyAttribution | Admg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| AnomalyAttribution | Cpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| AnomalyAttribution | Pag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| AnomalyAttribution | TemporalDag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| AnomalyAttribution | TemporalCpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| AnomalyAttribution | TemporalPag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| AnomalyAttribution | TemporalAdmg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| AverageDerivative | Dag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| AverageDerivative | Admg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| AverageDerivative | Cpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| AverageDerivative | Pag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| AverageDerivative | TemporalDag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| AverageDerivative | TemporalCpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| AverageDerivative | TemporalPag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| AverageDerivative | TemporalAdmg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| AverageEffect | Dag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| AverageEffect | Admg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| AverageEffect | Cpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| AverageEffect | Pag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| AverageEffect | TemporalDag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| AverageEffect | TemporalCpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| AverageEffect | TemporalPag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| AverageEffect | TemporalAdmg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| AverageEffect | CoDetermined | explicit | Frequentist, Bayesian | none, cheap, full | 6 |
| AverageEffect | Unknown | explicit | Frequentist, Bayesian | none, cheap, full | 6 |
| ChangeAttribution | Dag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ChangeAttribution | Admg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ChangeAttribution | Cpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ChangeAttribution | Pag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ChangeAttribution | TemporalDag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ChangeAttribution | TemporalCpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ChangeAttribution | TemporalPag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ChangeAttribution | TemporalAdmg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ConditionalEffect | Dag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ConditionalEffect | Admg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ConditionalEffect | Cpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ConditionalEffect | Pag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ConditionalEffect | TemporalAdmg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| Counterfactual | Dag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| Counterfactual | Admg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| Counterfactual | Cpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| Counterfactual | Pag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| Counterfactual | TemporalDag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| Counterfactual | TemporalCpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| Counterfactual | TemporalPag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| Counterfactual | TemporalAdmg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| DirectionalDerivative | Dag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| DirectionalDerivative | Admg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| DirectionalDerivative | Cpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| DirectionalDerivative | Pag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| DirectionalDerivative | TemporalDag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| DirectionalDerivative | TemporalCpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| DirectionalDerivative | TemporalPag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| DirectionalDerivative | TemporalAdmg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| Elasticity | Dag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| Elasticity | Admg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| Elasticity | Cpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| Elasticity | Pag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| Elasticity | TemporalDag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| Elasticity | TemporalCpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| Elasticity | TemporalPag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| Elasticity | TemporalAdmg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterferenceQuery | Dag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterferenceQuery | Admg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterferenceQuery | Cpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterferenceQuery | Pag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterferenceQuery | TemporalDag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterferenceQuery | TemporalCpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterferenceQuery | TemporalPag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterferenceQuery | TemporalAdmg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterventionalDistribution | Dag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterventionalDistribution | Admg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterventionalDistribution | Cpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterventionalDistribution | Pag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterventionalDistribution | TemporalDag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterventionalDistribution | TemporalCpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterventionalDistribution | TemporalPag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterventionalDistribution | TemporalAdmg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterventionResponse | Dag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterventionResponse | Admg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterventionResponse | Cpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterventionResponse | Pag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterventionResponse | TemporalDag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterventionResponse | TemporalCpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterventionResponse | TemporalPag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterventionResponse | TemporalAdmg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| InterventionResponse | CoDetermined | explicit | Frequentist, Bayesian | none, cheap, full | 6 |
| MediationEffect | Dag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| MediationEffect | Admg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| MediationEffect | Cpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| MediationEffect | Pag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| MediationEffect | TemporalAdmg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| NestedCounterfactualEffect | Dag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| NestedCounterfactualEffect | Admg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| NestedCounterfactualEffect | Cpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| NestedCounterfactualEffect | Pag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| NestedCounterfactualEffect | TemporalDag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| NestedCounterfactualEffect | TemporalCpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| NestedCounterfactualEffect | TemporalPag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| NestedCounterfactualEffect | TemporalAdmg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| PathSpecificEffect | Dag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| PathSpecificEffect | Admg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| PathSpecificEffect | Cpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| PathSpecificEffect | Pag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| PathSpecificEffect | TemporalDag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| PathSpecificEffect | TemporalCpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| PathSpecificEffect | TemporalPag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| PathSpecificEffect | TemporalAdmg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| PointDerivative | Dag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| PointDerivative | Admg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| PointDerivative | Cpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| PointDerivative | Pag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| PointDerivative | TemporalDag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| PointDerivative | TemporalCpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| PointDerivative | TemporalPag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| PointDerivative | TemporalAdmg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| PulseEffect | TemporalDag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| PulseEffect | TemporalCpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| PulseEffect | TemporalPag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| PulseEffect | TemporalAdmg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ResponseCurve | Dag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ResponseCurve | Admg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ResponseCurve | Cpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ResponseCurve | Pag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ResponseCurve | TemporalDag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ResponseCurve | TemporalCpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ResponseCurve | TemporalPag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ResponseCurve | TemporalAdmg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ResponseJacobian | Dag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ResponseJacobian | Admg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ResponseJacobian | Cpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ResponseJacobian | Pag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ResponseJacobian | TemporalDag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ResponseJacobian | TemporalCpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ResponseJacobian | TemporalPag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| ResponseJacobian | TemporalAdmg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| SemiElasticity | Dag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| SemiElasticity | Admg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| SemiElasticity | Cpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| SemiElasticity | Pag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| SemiElasticity | TemporalDag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| SemiElasticity | TemporalCpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| SemiElasticity | TemporalPag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| SemiElasticity | TemporalAdmg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| SustainedEffect | TemporalDag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| SustainedEffect | TemporalCpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| SustainedEffect | TemporalPag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| SustainedEffect | TemporalAdmg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| TemporalConditionalPulse | TemporalDag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| TemporalConditionalPulse | TemporalCpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| TemporalConditionalPulse | TemporalPag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| TemporalConditionalPulse | TemporalAdmg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| TemporalConditionalSustained | TemporalDag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| TemporalConditionalSustained | TemporalCpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| TemporalConditionalSustained | TemporalPag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| TemporalConditionalSustained | TemporalAdmg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| TemporalMediationEffect | TemporalDag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| TemporalMediationEffect | TemporalCpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| TemporalMediationEffect | TemporalPag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| TemporalMediationEffect | TemporalAdmg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| TransportQuery | Dag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| TransportQuery | Admg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| TransportQuery | Cpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| TransportQuery | Pag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| TransportQuery | TemporalDag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| TransportQuery | TemporalCpdag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| TransportQuery | TemporalPag | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
| TransportQuery | TemporalAdmg | explicit, accepted, graph_posterior | Frequentist, Bayesian | none, cheap, full | 18 |
<!-- generated:query-inventory:end -->

## Registry claims

<!-- generated:claims:begin -->
Rendered from `release/claims.toml` by `scripts/generate_claim_inventory.py`.
Do not edit this block by hand.

### `reusable_headline`

Supported by `release/python_products.toml`.

```text
Every supported analysis outside the transport day-1 views retains a reusable study and exports a contracted execution; custom validator results travel as caller-attested, not re-verifiable, evidence, and a row-weight retarget re-executes only on its own data snapshot.
```

### `transport_not_certified_is_not_impossibility`

Supported by `assurance/support/transport_stages.toml`.

```text
A not-certified transport outcome is a conservative refusal, not a proof of impossibility.
```

### `transport_classical_completeness_is_paper_family`

Supported by `assurance/support/transport_stages.toml`.

```text
Classical sID completeness applies only to the paper experimental-information family, not to every catalog the API can represent.
```

### `transport_stage_support_is_not_analyze_cartesian`

Supported by `assurance/support/transport_stages.toml`.

```text
Stage transport routes state their contracts in `transport_stages.toml`; the analyze Cartesian cell remains trial-IPW `TransportQuery` on an explicit `Admg`.
```

### `calibrated_slot_means_a_current_matching_record`

Supported by `assurance/measurement/records.toml`.

```text
the record still attests the current code.
```

### `exact_dag_posterior_is_enumeration`

Supported by `assurance/verification/provenance/discovery.discover_static.toml`.

```text
* exact DAG posterior;
```

### `kennedy_dr_is_a_least_squares_construction`

Supported by `assurance/verification/provenance/estimate.response.kennedy_dr.toml`.

```text
a local-quadratic of the doubly robust pseudo-outcome) and needs finite
```
<!-- generated:claims:end -->

## Graph primitives

Implemented graph representations:

* DAG;
* ADMG;
* CPDAG;
* PAG;
* temporal DAG;
* temporal CPDAG;
* temporal PAG.

Graph operations:

* d-separation;
* m-separation;
* districts;
* latent projection;
* Markov-equivalence completions;
* PAG m-separation as a statement about every MAG in the class: `separated`,
  `connected`, or `undetermined` (definite-status paths first, then the
  enumerated completions; never "separated" because a path was of indefinite
  status);
* temporal unfolding;
* intervention overlays.

Static and temporal graphs have separate semantics. A static graph is not
interpreted as temporal by default. `AverageEffect` on a supplied `Cpdag` is
supported via a MEC envelope;
runtime class stays `Cpdag`. Completing the graph yourself is the `Dag`
cell. Pulse and single-step Sustained on incomplete `TemporalCpdag` /
`TemporalPag` are supported, Frequentist and Bayesian, via a completion
envelope. A fully oriented
supplied class stays that class. Completing those graphs yourself is the
`TemporalDag` coordinate.

Graph interchange is available through NetworkX, DOT, JSON, GML, and versioned
CBOR artifacts.

## Discovery

### Static

* PC
* FCI
* RFCI
* GES
* DirectLiNGAM
* NOTEARS

### Temporal and multi-context

* PCMCI
* PCMCI+
* LPCMCI
* J-PCMCI+
* regime-specific RPCMCI workflows

Runnable example: [`examples/python/temporal_discovery.py`](https://github.com/iridae-dev/antecedent/blob/v3.1.0/examples/python/temporal_discovery.py).

### Bayesian structure learning

<!-- generated:claim:exact_dag_posterior_is_enumeration:begin -->* exact DAG posterior;<!-- generated:claim:exact_dag_posterior_is_enumeration:end -->
* order MCMC;
* structure MCMC;
* CI-screened graph posterior;
* DBN posterior.

Selected posterior graph samples can be propagated into supported Bayesian
or Frequentist effect envelopes. Static graph-posterior analysis runs over DAG,
CPDAG, PAG and ADMG atoms; the [support matrix](support-matrix.md) lists the
supported graph-posterior cells of each query. For `AverageEffect`, CPDAG/PAG
posterior atoms are evaluated with the class ATE envelope and combined by
`StructuralAggregationPolicy`: a weighted mean only when estimands agree,
otherwise an identified set or `GraphDependent` result.
Completion enumeration is not posterior probability; unidentified mass is
retained. A Frequentist multi-atom aggregate publishes a joint-IF SE only for
a scalar (one-coordinate `InterventionResponse`) when atom influences align on
the shared rows; a multi-atom curve, or unaligned influences, withholds
uncertainty with `estimate.response.graph_posterior.no_uncertainty_method`. The
interval reports its measurement status in `result.measurement`.
Failed estimation mass is unevaluable, not unidentified, and makes the result
`GraphDependent`. Temporal graph-posterior analysis covers pulse, single- or
multi-step sustained effects, single-horizon Frequentist or Bayesian temporal
mediation, and supported TemporalDag / TemporalCpdag / TemporalPag /
TemporalAdmg `ResponseCurve` / `InterventionResponse` cells (see the
[support matrix](support-matrix.md)).
ADMG graph-posterior AverageEffect identifies each atom with `general.id` and
estimates `functional.effect`.

Panel Pulse/Sustained on an explicit or accepted `TemporalDag` can prepare and
refresh. Every panel route requires one time-index regularity across units, so
a horizon step means one duration everywhere, and refuses a unit with fewer
lag-aligned rows than a per-unit fit needs.

Panel Pulse / single-step Sustained fits one pooled common-coefficient
regression over the stacked unit rows: its analytic SE is the Arellano
cluster-by-unit variance with `G − 1` degrees of freedom (the SE is scaled by
`t_{G−1}/z` so `estimate ± 1.96·SE` is the t interval), and its bootstrap SE
resamples whole units, each draw its own cluster, refitting the pooled
regression. The same pooled fit answers a multi-environment Pulse /
single-step Sustained, clustered by environment. On a supplied
`TemporalCpdag` / `TemporalPag` each identified completion is fit that way and
mixed by completion mass.

Panel `ResponseCurve` / `InterventionResponse` and panel multi-step Sustained
instead average per-unit fits with equal weight: the response publishes the
between-unit pointwise band `mean ± t_{N−1}·sd/√N` over the unit surfaces (the
series simultaneous band is withheld, requested bootstrap replicates are
unused), and multi-step Sustained reports the between-unit SE on the same `t`
scale. Which estimand a result reports — pooled common coefficient or
equal-weight unit average — is named in its diagnostics and in an assumption
record. The panel support report, its per-cell status and its assumptions are
merged over every unit.

Bayesian panel response uses per-unit posterior means under the caller's
resolved prior. Bayesian panel class Pulse and multi-step panel Sustained
follow the class-prior contract: with a caller `class_prior` over an uncapped
class the completion posteriors' draws are mixed, and without one the effect
is NaN with the completion posteriors kept as atoms. Panel class response
publishes the pointwise envelope over the completions' unit-average surfaces
at every requested horizon, as the series class response does. A class-aware
multi-step Sustained refuses a discovery/estimation split and a transferred
prior. Units are not stacked onto the series class owner; a temporal class is
not completed onto the DAG executor.

Unconditional finite-discrete `InterventionalDistribution` on an ADMG is
supported via general ID (bidirected
edges stay). Python `analyze`/`prepare` reach these cells. IDC conditionals
are refused.

### Conditional independence tests

* partial correlation;
* weighted and robust partial correlation;
* regression CI;
* k-nearest-neighbour CI;
* mixed k-nearest-neighbour CI;
* symbolic conditional mutual information;
* GPDC (conditioning sets need at most 4000 rows);
* GPDC through a declared-rank Nyström kernel (`gpdc_nystrom`; any row count, a separate construction whose Type I error and power are measured by their own calibration gates);
* G²;
* oracle tests;
* Bayesian CI tests.

Multiplicity corrections include BH, BY, Bonferroni, and Holm.

Discovery stability tools include block bootstrap, lag and threshold
sensitivity, orientation stability, environment holdout, synthetic-null
checks, and permutation or phase-randomized surrogates.

## Identification

Antecedent reports whether a query is:

* nonparametrically identified;
* partially identified;
* graph-dependent;
* not identified.

Implemented identification strategies:

* backdoor adjustment;
* efficient backdoor adjustment;
* front-door identification;
* instrumental variables;
* sharp regression discontinuity, for the effect at the cutoff only (see below);
* Shpitser–Pearl ID/IDC for DAGs and ADMGs with hard `Set` interventions on
  finite domains. Every valid ID query ends either in a functional or in a
  hedge; this is checked exhaustively against enumerated SCMs on all ADMGs of
  up to four nodes (single treatment and outcome) and on a sample of larger
  joint queries, not proved. Napkin-type functionals keep a free pre-treatment
  variable: the identity holds at every supported value of it;
* line-5 hedge node-set certificates, checkable against the hedge definition
  with `HedgeCertificate::verify` (existential over the C-forest edge subsets,
  which the certificate does not store);
* bounded path-specific identification by selected-edge graph reduction;
* generalized adjustment for partial graphs;
* unfolded temporal backdoor;
* temporal mediation;
* pairwise backdoor identification for continuous-response functionals;
* sharp binary-IV Balke–Pearl ATE bounds by response-type enumeration, run as the
  compiled `IvBounds` study (`analyze(data, query=quasi.IvBounds(...))`): three 0/1
  columns and an optional weight column give an identified set, never a point, with an
  Imbens–Manski row-bootstrap interval (`Frequentist(bootstrap=...)`) or a Bayesian-bootstrap endpoint
  posterior. It is partially identified (claim kind `bounds`), is not a support-matrix cell, and no
  coverage record measures its interval (calibration `not_measured`);
* noncausal associations, run as the compiled `Association` study
  (`analyze(data, query=descriptive.Association(...))`; see
  [Noncausal associations](guides/fallback.md#describe-the-observed-data-directly)): a declared selection rule picks a
  stratified mean or probability, linear, logistic or Poisson regression, a Pearson or distance
  correlation, or a predictive model scored on held-out folds, over the rows of a table or the
  points of one series. Identification is not claimed (claim kind `associational`); the
  result is never an intervention effect, ranks no action, and is not a support-matrix cell; its
  uncertainty is labelled `not_measured`;
* classical single-source sID (Bareinboim–Pearl Figure-5 recursion, access to
  all source experiments): an independently checked symbolic distribution, an
  independently verified s-hedge `ProvenNonTransportable` certificate, or
  `NotCertified` where the recursion meets an obstruction it cannot certify;
  meta-transport does the same across sources. Completeness holds only in
  those experimental-information families;
* catalog-bound single-source transport on a sound but incomplete subset
  (direct, S-admissible / exogenous standardization, singleton c-components),
  with `NotCertified` outside that subset. Failing to bind a formula to a finite
  supplied catalog is not a non-transportability proof.

`AutoIdentifier` reports applicable strategies. It does not silently choose an
estimator.

For PAGs, Antecedent enumerates the valid MAG completions (maximal, ancestral,
same unshielded colliders, one Markov class) and identifies each; the envelope
keeps unidentified mass. `AverageEffect` and `ConditionalEffect` use generalized
adjustment after a MAG visibility check. Single-treatment `ResponseCurve` /
`InterventionResponse` try that adjustment first and then Shpitser–Pearl ID on
the completion with every *invisible* directed edge `A -> B` (Zhang 2008) also
read as `A <-> B`. Every DAG a MAG represents projects to a subgraph of that
ADMG, so a functional found there holds for all of them; a directed MAG edge is
never read as unconfounded unless it is visible. This is sound and reaches
effects no adjustment set identifies, but it is not complete: a refusal
(`identify.response.mag_id_refused`) is not a proof of non-identifiability. The
complete algorithm for PAGs, IDP (Jaber, Zhang & Bareinboim 2019), is not
implemented, and there is no PAG-native IDC. A circle-free graph that is not a
maximal ancestral graph (for example the front-door ADMG `T -> M -> Y`,
`T <-> Y`) has no completion and identifies nothing as a `Pag`; hold it as an
`Admg`. This is not a path-specific, distribution, or mediation surface.
Transport completeness is per theorem family (see
[transport scope](guides/transport-scope.md)): classical sID and meta-transport
are complete only in their experimental-information families, and the finite
catalog search is sound and incomplete.

## Estimation

### Frequentist

* a declared clustered panel or dependent time series is read by the average-effect estimators listed here and refused, with a next attempt, by every route whose error or resample treats rows as independent: natural-direct mediation and survival bootstraps, the sharp and fuzzy discontinuity estimators, the policy value, the continuous-dose response, the static structure searches, the conditional effect, average derivative and intervention response, and the Bayesian static routes;
* linear and generalized-linear outcome regression (a discrete treatment with levels beyond the contrasted pair is refused by name unless the restriction to the two levels is declared (`other_levels="exclude_undeclared"`); a clustered panel or dependent series declared with the bootstrap off requires the matching cluster or Newey-West error, and the equivalence-class (CPDAG) average-effect route applies a declared cluster or Newey-West error instead of the plain HC1 value);
* g-computation;
* inverse probability weighting;
* propensity matching (every donor tied at the nearest propensity is a match and the tied outcomes are averaged, so a discrete confounder's saturated table gives the stratified contrast whatever the row order);
* covariate-distance matching;
* covariate-distance matching averaging several nearest donors (`KnnDistanceMatching`; a separate construction from one-nearest-neighbour matching, with its own provenance record and coverage design, exact at any donor count);
* stratification;
* AIPW;
* front-door functional plug-in estimation (`frontdoor.functional`);
* linear front-door two-stage estimation (`frontdoor.linear_two_stage`);
* Wald estimation (a treatment with undeclared extra levels is refused);
* 2SLS (a treatment with undeclared extra levels is refused; matching and instrumental fits read no declared cluster or serial dependence, so a clustered-panel or dependent-time-series design with them is refused);
* sharp local-linear regression discontinuity (effect at the cutoff);
* sampling weights are read only by the average-effect estimators that declare them (and the randomized, panel and single-series temporal routes); every other static route refuses table weights with `option_not_applicable` rather than answering unweighted (see [sampling weights](guides/sampling-weights.md));
* linear conditional effect models;
* temporal adjustment;
* temporal mediation;
* functional plug-in estimation;
* continuous causal-response curves (Kennedy-style cross-fitted doubly robust
  local polynomial);
* observed-law Riesz average derivatives;
* additive-GAM plug-in Jacobians and directional derivatives (at most two
  treatment dimensions; a query over two or more treatments is identified jointly,
  by one adjustment set valid for all treatments at once, on a Dag, Admg, Cpdag or Pag,
  and is not identified when no such common set exists, since joint identification
  through the general ID algorithm is not provided);
* additive-GAM g-computation for numeric hard, shift, and stochastic
  intervention responses;
* selected-outcome IPW and cross-fitted AIPW, plus marginal right/left Kaplan–Meier
  IPCW and conditional right/left Cox IPCW, composed into point-only response
  curves under explicit observation assumptions. The same selected / KM /
  Cox pairs ride Frequentist `TemporalDag` curves at validation `none`;
  unsupported non-Complete pairs refuse at compile.

Response results keep structural identification, empirical support, and
uncertainty kind as separate axes. Pointwise and simultaneous bands are not aliases. Frequentist temporal observation curves use nuisance-refitting outer block-bootstrap bands. Bayesian temporal observations use the Gaussian observed-data SEM with latent-trajectory Gibbs sampling under declared ignorable trajectory coarsening and distinct priors. Neither substitutes complete-data intervals. Interval censoring
and truncation remain Gaussian-likelihood stages, not a causal-response MLE.
One-shot `discovery=` on response queries fails closed; discover and accept
the structure before estimating a response.
The list above is inventory. Derivative cells are supported on every static and
temporal graph class under Frequentist and Bayesian inference.
`ResponseCurve` and `InterventionResponse` are
supported on `Dag`, `Admg`, `Cpdag`, `Pag`, `TemporalDag`, `TemporalCpdag`,
`TemporalPag` and `TemporalAdmg` under Frequentist
and Bayesian inference (class graphs via the completion
envelope: generalized adjustment per completion, then, for `Pag`, the sound but
incomplete visibility-aware ID described under identification; see the
[support matrix](support-matrix.md)). That is not PAG-native (IDP) response
identification. Bayesian responses require the documented Gaussian additive models and
AllObserved population, with pointwise posterior intervals. Static Bayesian
response uses complete observations; temporal Bayesian response also supports
the five supported observation pairs through its observed-data SEM backend.
Supported Bayesian `Cpdag` / `Pag` cells keep per-completion posteriors unmixed
and publish the completion identified set when completions disagree. Frequentist
TemporalCpdag/Pag cells retain completion identified sets; DAG-posterior cells
retain atom probabilities and unidentified mass.
`ConditionalEffect` is supported on `Dag`, `Admg`, `Cpdag`, `Pag` and
`TemporalAdmg`. The public
support is that matrix, not this page. The frequentist interaction regression
(`conditional.linear.adjustment`) fits one modifier or a modifier set; its
calibration record covers the one-modifier coordinate only, so a result for a
set carries the assumption `conditional.joint_modifier_interval_uncalibrated`.
The Python `ConditionalEffect` query takes `modifier` as a column name or a
non-empty sequence of distinct names (`query.modifiers` is the normalized tuple);
empty, repeated or non-string modifiers raise `CausalValueError`. The Bayesian
conditional estimator (`conditional.bayesian`) also fits a modifier set.

Three of these carry parametric scope conditions that the estimator cannot check
at runtime:

* **Linear front-door two-stage estimation** (`frontdoor.linear_two_stage`) is the
  linear-SEM product-of-coefficients estimator. The front-door criterion supports
  the functional `E[Y|do(t)] = sum_m P(m|t) sum_t' E[Y|m,t'] P(t')`; the product of
  coefficients equals it only when `E[M|T]` is linear and `E[Y|M,T]` has no
  treatment-mediator interaction. A latent treatment-outcome confounder that
  modifies the mediator's effect breaks this (a binary example converges to 0.363
  against a true 0.315), so a result produced by this estimator is reported as
  identified under parametric restrictions, with `frontdoor.linear_path_product`
  in its identification assumptions, exactly as a Wald estimate carries the IV
  restriction; this holds under the `frontdoor` and the `auto` identifier alike.
  A `frontdoor.functional` result keeps the nonparametric claim: it evaluates the
  identified functional, and its per-arm linear outcome regression is a model of
  an observable regression, recorded at estimation scope. For a discrete treatment use
  `frontdoor.functional`, which estimates the functional itself: saturated cell
  means for discrete mediators (nothing assumed; refused when a mediator value is
  missing from an arm), or a per-arm linear outcome regression for continuous
  mediators (treatment-mediator interaction free, within-arm linearity recorded),
  with an influence-function standard error. It refuses a continuous treatment.
* **Sharp regression discontinuity identifies and estimates one effect: the
  average effect for units at the cutoff,**
  `lim_{r↓c} E[Y | R = r] − lim_{r↑c} E[Y | R = r]`. It is not the population
  average effect and not the average over the bandwidth window; with an effect
  that varies in the running variable these are different numbers. The result's
  target population is `LocalAtCutoff { running, cutoff }`: a study that selects
  `rd.sharp` and leaves the population at its default is retargeted to it, the
  `identify.rd.local_estimand` diagnostic says the population-wide effect is not
  identified, and any other target population is refused. `AutoIdentifier` uses
  a supplied design only for a query that asks for that population, and never
  infers a running variable or cutoff. The design is checked where it can be:
  the graph must make the running variable the treatment's only parent, and the
  estimator compares the treatment column with `T = 1{R ≥ c}` on every complete
  row and refuses (`rd_assignment_not_sharp`) on any violation, so imperfect
  compliance is not reported as a treatment effect (fuzzy RD is the separate
  `quasi.FuzzyRegressionDiscontinuity` route). Continuity of the
  potential-outcome regressions at the cutoff and no manipulation of the
  running variable are recorded as assumptions and are not tested. The
  estimator uses a caller-supplied bandwidth with a uniform kernel and
  reports a conventional, not bias-corrected, interval; its
  default SE is the HC1 residual sandwich, and the homoskedastic SE is an
  explicit opt-in (`RdConfig::with_se_kind`). There
  is no data-driven bandwidth selector and no Calonico–Cattaneo–Titiunik robust
  correction, so the estimate is only as defensible as the chosen bandwidth.
* **Propensity-matching standard errors** use a pooled homoskedastic variance
  proxy rather than the full Abadie–Imbens conditional variance estimator. Under
  heteroskedastic outcome variance the reported standard error is biased.
  Clustered, multiway, and HAC (Newey–West and panel cluster-HAC) standard
  errors for propensity and covariate-distance matching are refused with
  `estimator_inference_mismatch`, because no clustered influence function
  exists for this estimator. One-nearest-neighbour matching with a fixed number
  of matches is not asymptotically linear in a per-observation influence
  function. Its only linear form is the martingale representation of Abadie and
  Imbens (2006, 2012), in which each unit's residual enters with weight
  `1 + K_i` (how often it is reused as a donor), and that representation is
  proved for random samples only. A cluster sum of it would need per-unit
  residuals and per-unit conditional effects. The estimator's linear bias
  correction on the match feature does not estimate those consistently, and
  Abadie and Imbens recover only the per-unit variance from same-arm matches.
  Matching on an estimated propensity also needs the Abadie–Imbens (2016)
  estimated-score adjustment, which is not implemented. Resampling does not
  close the gap: the bootstrap (including a cluster bootstrap) is inconsistent
  for fixed-match matching (Abadie and Imbens 2008), and the wild bootstrap of
  the martingale representation (Otsu and Rai 2017) is proved for independent
  samples only. For clustered or serially dependent data use AIPW, which
  implements cluster, multiway, and HAC standard errors.

Applying the first two outside their assumed regime produces a biased estimate
with no runtime signal.

`response.kennedy_dr` is also a least-squares construction (additive GAMs plus
<!-- generated:claim:kennedy_dr_is_a_least_squares_construction:begin -->a local-quadratic of the doubly robust pseudo-outcome) and needs finite<!-- generated:claim:kennedy_dr_is_a_least_squares_construction:end -->
outcome moments. Unlike the three cases above, it reports
`response.outcome_tail_ratio` at runtime and warns
`response.heavy_tailed_outcome` when the ratio exceeds 20. That warning does
not demote `evidence_status` or `support.status`. See
[causal-responses.md](causal-responses.md#least-squares-kennedy-dr-regularity).

Frequentist interventional distributions (`functional.distribution`) publish
every atom probability with a 95% interval formed on the logit scale from that
atom's bootstrap SE, `expit(logit p̂ ± z·se / (p̂(1 − p̂)))`, so both bounds lie
in `[0, 1]`. A binary `{0, 1}` outcome's interventional mean is `P(Y = 1 | do(x))`
and carries the same interval. Rust reads them from
`InterventionalDistributionEstimate::atom_uncertainty` and `mean_interval`;
Python from `EstimateView.distribution` and `EstimateView.mean_interval`. The
mean's `se_bootstrap` is unchanged, but `mean ± z·se` is not the published
interval and can leave `[0, 1]` near the boundary. A plug-in probability of
exactly 0 or 1 has no sampling spread, so it publishes no interval and the
`estimate.distribution.interval_unavailable` warning names the atom.

#### Serially dependent rows: circular-block uncertainty

Lag-aligned rows of one time series are not independent, so temporal
Frequentist intervals do not use the iid OLS standard error or an iid row
bootstrap. Every temporal circular-block bootstrap starts from one block rule
(`antecedent_data::circular_block_length`):

```text
block = min(n, max(span, ceil(n^(1/3))))
```

`span` keeps each estimating row's lag window inside one block. It is the
unfolded `history + horizon` window for temporal-backdoor designs, the deepest
design lag + 1 for temporal mediation and multi-step sequential g-computation,
and the DBN max lag + 1 for DBN-posterior mixtures. When an estimating score
(the target's influence, a mixture's score, or any normal-equation score of any
fitted regression, residuals included) is persistently dependent, the block is
lengthened to `ceil(b_PW·n^(1/6))` (the Politis–White length at the fixed-b
testing rate), capped at `n/3` (`antecedent_estimate::dependence_block_length`).

* **TemporalDag Pulse / single-step Sustained, multi-step Sustained, and
  temporal mediation.** These resample circular blocks of consecutive
  lag-aligned rows, so every replicate row keeps its own lag window, and refit
  the design (every mechanism of the sequential g-computation) on each
  replicate. Mediation refits Total, Direct, and Mediated on the same
  replicate. No analytic SE is published (`se_analytic` is NaN). With zero
  replicates there is no SE.
* **Multi-atom temporal mixtures** (class envelopes and DBN posteriors) resample
  blocks of consecutive series times over the window every atom can evaluate;
  each atom refits its own lag-aligned rows at those times, so every atom sees
  the same replicate.

In both, the replicate SD is multiplied by the circular-Bartlett fixed-b factor
`cv(block/n) / 1.96` with `cv(b) = 1.96 + 2.4389b + 3.7072b² − 2.1055b³`
(`antecedent_estimate::circular_fixed_b_scale`), the simulated 95% fixed-b
critical value for a mean studentized by the circular Bartlett variance that the
circular-block bootstrap estimates. The Kiefer–Vogelsang polynomial is for the
non-circular Bartlett estimator and is too small at long blocks (it covers 0.942
at `b = 1/3` for a nominal 95% interval). The published SE interval is the 95%
`estimate ± 1.96·SE`; the short-series sweeps measure a nominal-0.90 interval
built from the same SE (the 95% ratio around a normal 0.90 critical value, not
the 90% fixed-b value), which covers 0.901–0.913 for `b ≤ 1/3` in the same
simulation. The replicate SD is also multiplied by the Bartlett kernel-bias
factor `1/sqrt(f)` of the interval's target scores
(`antecedent_estimate::kernel_bias_scale`, the largest over the scores of
`antecedent_estimate::kernel_bias_factor`, the same per-score factor the response
bands apply per cell): `f` is the share of a fitted autoregression's long-run
variance that the Bartlett kernel at the block length keeps, under a
Kendall-corrected AR(1) and a BIC-selected AR(q ≤ 4) (larger factor kept). A
circular block of length `ℓ` reproduces the Bartlett variance at bandwidth `ℓ`,
which the fixed-b critical value does not correct for. The
`estimate.temporal.circular_block_se` diagnostic (the shared-block diagnostic
for mixtures) records the block length, row count, fixed-b factor, and the
estimating score's effective rows: over every score of the interval (every
atom's and the mixture's for mixtures, the three contrasts for mediation), the
smaller of the lag-1 reading `n(1 − r₁)/(1 + r₁)` and the block-length reading
`n·γ̂₀ / ĝ_b` (Bartlett long-run variance at the block length).
`estimate.temporal.circular_block_se.short_series` warns below a threshold set
per SE family from a coverage sweep over AR(1) persistence and series length
([short-series thresholds](short-series-thresholds.md)): 45 for Pulse /
single-step Sustained, 40 for mediation, 40 for multi-step Sustained, and 155
for mixtures.

The sweep separates designs whose estimating score forgets within a few lags
from designs where treatment and residual are both persistent. With a
short-memory score (an MA(3) treatment, or the confounded lag DGP for
multi-step Sustained) and AR(1) residuals up to ρ = 0.95, one-series intervals
covered 0.878–0.932 at nominal 0.90 for every n from 40 to 400 (2000
replicates per cell), and the warning is quiet from n = 160. With an AR(1)
treatment as well, Pulse, mediation Total/Direct and multi-step Sustained
covered 0.778–0.896 wherever the series was short for that memory (n ≤ 60 at
ρ ≥ 0.8, up to n = 160 at ρ ≥ 0.9, n = 400 at ρ = 0.95; 19 of those 44 cells
below 0.855); the warning fires on at least 91% of the replicates of every
cell below 0.855. The mixture threshold is higher because a non-causal
completion that omits a persistent confounder is biased in finite samples
(TemporalCpdag Pulse covered 0.685–0.905 at ρ ≥ 0.9 up to n = 400,
0.685–0.878 at n ≤ 160); no block length removes a bias, and the warning is
the boundary.

Temporal response surfaces and observation / Sequence tuple bands use their own
block rule, `max(max(span, ceil(sqrt(n))), min(ceil(b_PW·n^(1/6)), n/3))` with
`b_PW` read from the level's normal-equation scores and centered covariate
columns (recorded as `response.temporal.block_length`), the same
circular-Bartlett factor, and a per-cell kernel-bias factor `1/sqrt(f)`
(`response.temporal.kernel_bias_factor`): `f` is the share of the long-run
variance of the autoregression fitted to that cell's influence (Kendall AR(1),
or the BIC-selected AR(q ≤ 4) when larger) that the block's Bartlett kernel
keeps. `response.temporal.effective_rows` carries each cell's effective rows and
`response.temporal.block.short_series` warns below 15. Their 400-replicate
coverage at nominal 0.95 is gated for iid and AR(1) ρ = 0.5 residuals and, under
an AR(1) φ = 0.9 treatment, for both the dose curve (0.945–0.948 / 0.948) and
the shift response (0.943 / 0.948; 0.910 / 0.912 before the factor). AR(1)
ρ = 0.9 residuals (0.887–0.943 pointwise, 0.877 simultaneous at n = 160;
0.900–0.922 / 0.895 at n = 400; 0.902–0.943 / 0.905 at n = 1000) remain a
boundary record, disclosed on every band as
`response.temporal.block.persistence_boundary`: the persistent part is 15% of
the residual (lag-1 autocorrelation 0.13) and its long-run ratio is not
estimable at these n by any block length or fitted autoregression.

### Bayesian

* Bayesian g-computation;
* temporal Bayesian g-computation;
* Gaussian conditional effects with linear treatment–modifier interactions;
* Gaussian temporal mediation with observed baseline-parent adjustment and
  direct/mediated/total posterior decomposition;
* static and temporal Gaussian response estimation;
* multi-step sustained sequential g-computation with shared stationary
  mechanism draws;
* conjugate Gaussian models;
* Laplace GLM approximation;
* HMC GLMs;
* graph-by-effect posterior envelopes on the exact supported DAG and
  `TemporalDag` query families described above;
* same-design prior transfer (including supported Bayesian Pulse,
  single-step Sustained, and temporal `ResponseCurve` on explicit
  `TemporalDag`, when a fixture names source cell, target cell, and
  `PriorCatalog.filter_compatible`);
* effect-level and mapped prior transfer;
* prior catalogs and compatibility filtering;
* power-prior mixtures;
* conflict-sensitive prior weighting;
* transport policies across compatible designs.

Unidentified graph-posterior mass is retained rather than silently
renormalized away. Static DAG-posterior ATE (Bayesian and Frequentist) and
temporal DBN-posterior pulse / single- and multi-step sustained paths consume frozen
known-truth mixture fixtures: the identified atoms pin the conditional effect,
unidentified mass stays visible, and priors do not upgrade structural
identification. Prepared-vs-fresh equality remains an additional execution
invariant rather than the support.

Conditional effects, temporal mediation and DBN-posterior pulse/sustained effects support query-native `cheap` and `full` validation. Multi-step Sustained refuters re-estimate the complete sequential model. Bayesian checks retain each child mechanism for PPC; full prior sensitivity refits the composed effect. Single-regression sensitivity formulas are inapplicable to composed effects, while sequential unobserved-confounder perturbations remain available. Composed mediation and
multi-step sustained posteriors support conjugate and Laplace backends; HMC
composition is refused. Per-cell evidence is in the [support matrix](support-matrix.md).

## Observation, transport, and interference

They change what identifies the estimand and are not hidden behind an
ordinary `target_population` flag: their design facts are explicit fields of
their queries. `TransportQuery` (Direct / S-admissible sID plus binary
trial-to-target IPW, Frequentist or Bayesian) and `InterferenceQuery`
(NeighborCount under Bernoulli assignment: HT/Hájek with the Young variance, or
a conjugate Gaussian finite-network posterior) run on `Dag`, `Admg`, `Cpdag`,
`Pag` and `TemporalAdmg` through `analyze` and the Rust `Study` API, and retain
a study like every other supported cell. On the GCM path, `AnomalyAttribution`
and `ChangeAttribution` run on every static and temporal graph class (see
[Attribution and diagnostics](#attribution-and-diagnostics)).

* **Observation** (`antecedent.observation`): complete, right/left/interval-
  censored, truncated, and selected mechanisms. Assumptions are declared
  separately from the recorded columns; MAR / independent censoring is never
  inferred from column presence.
* **Structural transport** (`antecedent.transport`, theorem-stage types in
  `antecedent.transport.advanced`): single-source selection
  diagrams, the `identify` stage, and `advanced.TransportQuery`, whose trial-to-target
  IPW reports separate selection and treatment overlap diagnostics
  (`result.transport_overlap`). Distinct from Bayesian prior/evidence transfer in
  `antecedent.priors`.
* **Randomized interference** (`antecedent.interference`): assignment design,
  exposure mapping, and exposure-contrast estimands with Horvitz–Thompson and
  Hájek estimates (`result.interference`). The network and realized assignment
  are fixed and supplied by the caller on `InterferenceQuery`.
  A second retained frequentist construction accepts completely randomized
  clusters with an explicit matching `PartialInterference` partition,
  `NeighborFraction`, and the total exposure contrast `(0, 0)` to `(1, 1)`.
  It requires at least two clusters per arm for a point estimate. At eight
  independent clusters per arm with positive between-cluster variation, it
  reports a pointwise 95% cluster-level Neyman/Welch interval. Fixed-population
  randomization checks cover known truth in 1,910/2,000 draws at eight clusters
  per arm and 1,933/2,000 at 40 per arm. This remains outside the support
  matrix; the Bernoulli cell's support does not transfer.
  `SaturationDesign` is a third retained construction: complete allocation of
  clusters to low/high treatment probabilities followed by independent
  Bernoulli assignment of units. With a matching `PartialInterference` partition,
  `InterferenceQuery` accepts `NeighborCount`, `NeighborFraction`, or
  `WeightedNeighborExposure` and estimates direct, spillover, or total contrasts
  from the requested exposure levels. Exact cluster-allocation and neighbor
  assignment probabilities are computed in Rust. The covariance-free variance
  proxy is descriptive. A separate pointwise 95% cluster-level interval is
  reported with at least 24 independent clusters in each saturation arm, eight
  exposed clusters at each requested level, and positive between-cluster score
  variation. Repeated-sampling checks cover direct, spillover, and total
  contrasts across neighbor fraction, count, and weighted mappings at the
  reported level. Thinner designs retain a point estimate with a specific
  interval refusal. This route remains outside the support matrix. Direct and
  retained Python routes use the same native estimator.
  `ObservedExposureDesign` is a retained observational construction on the
  same query. It requires an explicit `PartialInterference` partition, a fixed
  within-cluster network, both exposure propensities and their known or
  externally estimated provenance, plus a declared no-unmeasured-network-
  confounding assumption. It supports neighbor count, fraction, and weighted
  exposure mappings, and reports exposed-unit and cluster counts, probability
  bounds, and a descriptive cluster-robust variance. The direct utility and
  retained analysis share the native estimator. Neither the propensities nor
  network exchangeability are verified by the library. With known fixed
  propensities and the documented cluster support gates, the retained result
  reports a calibrated pointwise cluster interval while remaining outside the support matrix;
  externally fitted propensities retain a point and labeled variance only.
  `interference.estimate` remains an unsupported utility over every design and
  exposure mapping; it returns bare numbers.
* **Randomized experiment ITT** (`antecedent.experiment`): `ExperimentDesign`
  carries assignment/outcome unit IDs and known assignment for a binary
  intention-to-treat contrast into graphless `analyze` / `prepare`. The native
  Rust route retains the original `RandomizedEffect` query and experiment
  identity rather than treating it as an interference query. Bernoulli,
  complete, stratified, and cluster assignment are retained. Bernoulli uses
  a Horvitz–Thompson contrast and its assignment-design variance; complete
  randomization uses difference in means with a Neyman conservative variance;
  stratified assignment uses block-weighted differences and blockwise Neyman
  variance. Cluster assignment uses unit-weighted cluster totals and a
  conservative cluster-level Neyman variance, requiring at least two clusters
  in each arm. The result retains design type, arm counts, block labels and unit
  IDs. The retained route reports a pointwise 95% normal interval for complete
  randomization with at least 30 units per arm, cluster randomization with at
  least 30 independent clusters per arm, and stratified randomization with at
  least four blocks, 15 units per arm in every block, and 60 per arm overall.
  Bernoulli ITT reports a pointwise 95% independent-unit score interval with at
  least 30 observed and 40 expected assignments per arm (the arm's summed known
  probabilities) and both assignment probabilities at least 0.2 on every row;
  there is no row-count threshold, so 300 balanced rows, a 2:1 allocation and a
  200-row trial at probability 0.2 are supported, while an arm the design
  expects to fill with fewer than 40 rows, or that happens to realize fewer than
  30, retains its point and labeled variance without an interval and the
  diagnostic names the arm rule. The native estimator's repeated
  randomization fixtures score each reported interval against a known
  finite-population effect. Exact retained Bernoulli, complete-unit,
  complete-cluster, stratified/block, fixed-cell factorial, and independent
  multi-arm interval results are supported by the separate
  [graphless support matrix](graphless-support-matrix.md) only when their
  design-specific support gates and every claimed pointwise interval pass.
  Sparse and degenerate results remain outside the support matrix; no simultaneous coverage is
  supported.
  `CUPAC` names a caller-supplied pre-assignment prediction already aligned to the
  randomization unit. A locked coefficient uses the fixed CUPED kernel. An omitted
  coefficient on a Bernoulli design uses the same-sample CUPED kernel. An omitted
  coefficient on a cluster design fits the slope of cluster outcome totals on
  cluster prediction totals and publishes the Neyman interval of the adjusted
  totals once both arms have at least 30 clusters; that variance treats the slope
  as fixed, and its coverage is not measured. The prediction model is not fit here.
  Bernoulli ANCOVA reports a pointwise HC0 interval with one or two
  pre-assignment covariates, a common assignment probability from 0.2 through
  0.8, and 30 observed and 40 expected rows in each arm (the row count times the
  probability, and times one minus it). Fixed CUPED reports a pointwise score
  interval under the same arm support with a coefficient set independently of
  the trial outcomes; its known probabilities may vary by row. Both are exact
  separate graphless supports, backed by exact known-truth checks; their
  2,000-allocation coverage is measured as calibration, from 150 to 600 rows (ANCOVA) and 200 to 400 rows (CUPED) at the probability
  boundaries, a 2:1 allocation and 300 balanced rows, and by artifact checks.
  Where the normal interval is unsupported, a complete randomization's
  difference in means and the Bernoulli ANCOVA (one or two covariates) report a
  small-arm interval instead: the HC2 variance (for the difference in means, the
  per-arm sample-variance sum of Neyman) with a Student reference on the
  Bell-McCaffrey degrees of freedom (Bell and McCaffrey 2002; Imbens and Kolesár
  2016), conditional on the realized arm sizes. It needs 100 rows, at least two
  in each arm and positive variance, carries its own uncertainty label and
  standard-error kind (`hc2`), is never graphless-supported, and reports calibration
  `not_measured` when no coverage record covers its execution (for example a
  20-of-300 smaller arm). The Bernoulli score and fixed CUPED intervals keep
  the arm rule.
  Complete-randomization Neyman keeps its own construction and 30-unit-per-arm
  rule; contrasts among three or more actions and the receipt-adjusted contrasts
  keep their 400-row rule. Three or more ANCOVA covariates, sparse allocations, and
  zero realized variance retain point and labeled variance without an interval.
  `SwitchbackEffect` also runs through retained `analyze` with row-aligned
  sequence and period labels, known marginal assignment probabilities, and
  a sequence-clustered sandwich variance. It requires two independent
  sequences and both arms observed across the full schedule. At least 30
  independent sequences with equal observed period counts, 30 observed
  periods per arm, probabilities from 0.2 through 0.8 on every row, and
  positive variance yield a pointwise 95% Student interval and an exact
  graphless support. Six unconditional 2,000-allocation calibration cells
  include serial assignment within sequences. Sparse, unequal-length, or
  weak-probability schedules retain a point and variance without an interval.
  No carryover and no between-sequence interference remain declared
  identification assumptions, not empirical diagnostics.
  `experiment.ComplierEffect` uses the same retained randomized study path
  for independent Bernoulli encouragement with row-aligned treatment receipt.
  It reports the outcome ITT, positive receipt first stage, Wald CACE/LATE,
  and independent-unit influence variance under exclusion and monotonicity;
  it refuses zero or negative first stages and publishes no interval.
  `experiment.TreatmentOnTreated` is a distinct recipient-target query for
  one-sided Bernoulli encouragement. It requires observed zero receipt among
  controls and declared counterfactual one-sidedness and exclusion. Under
  those assumptions recipients are compliers, so its Wald point matches the
  corresponding CACE; it reports independent-unit influence variance but no
  interval or graphless support. Two-sided receipt is refused.
  `experiment.FactorialRandomization` carries a fixed four-cell 2×2 design
  through the same retained `RandomizedEffect` route. It requires at least two
  units per cell and reports both marginal main effects and their interaction
  with cellwise Neyman conservative variance estimates. With at least 30 units
  in each cell, the retained route reports separate pointwise 95% normal
  intervals for the primary and secondary main effects and their interaction;
  these are not simultaneous intervals. Smaller cells remain point-only. The
  query and artifact retain the second-factor assignment, cell counts, and
  labels. `MultiArmExperimentDesign` carries three or more named actions,
  observed assignments, distinct assignment and outcome units, and each row's
  known action-probability vector through the same retained
  `RandomizedEffect` path. It requires observed support for every action and
  independent unit-level assignment. The result retains Horvitz–Thompson arm
  means and every contrast to the first action, with covariance-free variance
  bounds. With at least 400 rows, 30 observed assignments to every action,
  and each declared action probability at least 0.2 on every row, the retained
  route also reports separate pointwise 95% score intervals for every action
  versus the first. These intervals do not have simultaneous coverage and
  receive the exact multi-arm graphless support when every contrast qualifies.
  Multi-arm combinations with CUPED, ANCOVA,
  receipt adjustment, or exact Fisher inference refuse.
  `ComplierEffect` through `analyze(data, query=...).value.randomized_effect`
  provides a randomized
  noncompliance ITT and Wald CACE/LATE point estimate with an
  influence-function variance;
  `RandomizedEffect(..., estimated_cuped=EstimatedCUPED(...))` provides
  one-covariate CUPED precision adjustment through `analyze`, with a standard
  error and the pooled slope on `adjustment_coefficient`. `RandomizedEffect(...,
  ancova_covariates=("baseline_a", "baseline_b", "baseline_c"))` carries ANCOVA
  with three or more pre-assignment covariates through the retained Rust Study
  and Python `prepare` / `analyze`
  path for independent Bernoulli assignment with a common probability. It
  fits the treatment and pre-assignment covariate coefficients jointly and
  labels its independent-row HC0 variance; with three or more covariates the
  result has no calibrated interval and is outside the support matrix, whereas
  one or two covariates receive the supported pointwise HC0 interval described
  above. ANCOVA refuses non-Bernoulli
  designs, fixed CUPED or receipt adjustment on the same query, duplicate or
  collinear covariates, and non-finite values. The direct utilities likewise
  have no support-matrix supports or calibrated interval claims. The native
  `factorial.estimate` utility handles independent-Bernoulli 2×2 factors and
  returns cell means, main effects, interaction, and variance upper bounds;
  block and multi-arm factorial designs remain gaps. The direct
  `experiment.SwitchbackEffect` utility estimates unit-period ITT with a
  sequence-clustered standard error, requires at least two independent
  sequences with both arms observed globally, and assumes no carryover. It is
  point-only and unsupported. The retained `SwitchbackEffect` route uses the
  randomized study path and preserves period identity in result artifacts;
  its supported interval has a separate exact graphless support.
  Sequentially randomized unit-period designs (two arms, several arms or
  categorical levels, a two-factor factorial, within-cluster interference and a
  continuous dose, plus the quantile excursion and static-regime survival on
  subject trajectories) run through `CausalQuery::TemporalDesign` and
  `antecedent.temporal_designs.estimate_temporal_design`, or as typed queries of
  `analyze`/`prepare` (`result.temporal_design`). Their target is the
  excursion of a decision on the outcome a declared lag later, with carryover
  inside the target; they are not support-matrix cells and their calibration is `not_measured` (see
  [the guide](guides/temporal-designs.md)). A static switchback has no target:
  switchback assignment is a sequence of periods.

```python
design = ant.experiment.ExperimentDesign(
    assignment=ant.interference.BernoulliAssignment(0.5),
    realized_assignment=assigned,
    assignment_units=account_ids,
    outcome_units=account_ids,
)
result = ant.analyze(
    {"outcome": outcome},
    query=ant.experiment.RandomizedEffect("outcome", design),
)

multi_arm = ant.experiment.MultiArmExperimentDesign(
    realized_assignment=actions,
    action_labels=("control", "low", "high"),
    assignment_probabilities=probability_rows,
    assignment_units=account_ids,
    outcome_units=account_ids,
)
multi_result = ant.analyze(
    {"outcome": outcome},
    query=ant.experiment.RandomizedEffect("outcome", multi_arm),
)
contrasts = multi_result.value.randomized_effect.multi_arm_contrasts
```

Multi-source meta-transport ([transport scope](guides/transport-scope.md)) and
cyclic/equilibrium models ([cyclic systems](guides/cyclic-systems.md)) are not
analysis-matrix cells. Observational network exposure has a retained pointwise
cluster interval only for known fixed propensities and measured cluster support;
externally fitted propensities remain point-only, and the route is outside the support matrix.

### Transported claims, decisions, inverse sources and revalidation

A value carried from one population to a declared target is a transported
response: a point (or a transported law) labelled extrapolative, with a receipt
naming the populations it was learned in and carried to, the selection-diagram
identities and the assumptions. It is never native target data, and none of
these routes supports an interval, a posterior coverage statement or a
calibration claim. Guides: [transported decisions and
measurement](guides/transported-decisions-and-measurement.md),
[inverse queries and decisions](guides/inverse-outcome.md#inverse-queries-on-composed-cohort-and-transported-sources),
[assumption range and revalidation](guides/assumption-range-and-revalidation.md).

* **Transported response and decision** (`antecedent.transported_response`):
  `TransportedResponse.declared_point` / `declared_law` /
  `from_shifted_cohort(cohort_source)` with a `TransportDeclaration`, and
  `evaluate_transported(contract, response, analysis=, demand=, support_policy=)`
  (also `Contract.evaluate_transported`). A mean answers an affine expected
  utility only; a law, probability, quantile or hard constraint on a point is
  refused, an interval is `not_supported`, and the default support policy
  refuses the extrapolative label until the policy names it.
* **Forward sources of an inverse query** (`antecedent.inverse_sources`):
  `derive_composed_source`, `cohort_forward_source`,
  `transported_forward_source`, each adapted with its own refusals and its origin
  carried into the sealed artifact; `observational_scenarios` is associational
  and ranks no action. A consumer that does not accept a transported input
  refuses it as `decision_contract_unsatisfied` / `transported_not_accepted`.
* **Assumption range** (`antecedent.transport.sensitivity`):
  `transport_sensitivity(response, family=, bound=, grid_points=, reference=,
  reference_value=)` returns the range at declared grid points; the bound is the
  caller's declaration, no probability attaches to a shift.
* **Revalidation** (`antecedent.transport.revalidation`): `TransportScene.builder`
  declares target, sources, transported claims (with their calibration standing)
  and decisions; `revalidate(previous, current, effects)` and
  `TransportClaimState.observe` classify each claim `still_valid`, `recompute`
  or `withdrawn`. Calibration established at one target is withdrawn at another.
* **Handoff to a callback** (`antecedent.transport_handoff`): `hand_to_callback`
  and `consume_for_callback` seal and re-derive one connection of a transported
  claim to a callback input that declares it accepts transported claims; the
  claim is never native target data and its calibration label is never raised.
* **Discretized composition** (`antecedent.discretized_composition`):
  `PreparedMechanismComposition.discretize(levels)` builds a finite model with a
  computed mean-error bound against the closed form; point-only, exportable, and
  re-derived bit for bit by a consumer.
* **Whole-path uncertainty** (`CrossWorldExecution.whole_path_uncertainty`): an
  uncalibrated spread of the finite cross-world row under a declared unit
  sampling, verified against its execution.

Policy, adaptive-trial, period-shift, synthesis and surrogate-bridge transport
build a transported response through `antecedent.transported_constructors`;
mechanism transport is `antecedent.typed_mechanism_transport` and
discovered-structure transport `antecedent.transport.discovered`. The
[limits page](user-facing-limits.md) states what each does not do.

## Treatment policy evaluation

`antecedent.policy.BinaryPolicy` represents fixed binary recommendations or a
deterministic top-k ranking. `PolicyValue` uses known randomized assignment
propensities to estimate value and value relative to a reference, while applying
declared treatment costs, availability, capacity, and budget limits. The caller
must supply evaluation rows held out from policy selection; the API cannot
verify that separation. Point estimates are published with this form; the interval route is described below. Learned-policy
guarantees and unrestricted regret are not claimed. `PolicyValue(..., uplift_scores=..., uplift_bin_count=...)` also
reports held-out HT contrasts and standard errors over caller-supplied ranked
score bins; it does not fit or verify cross-fitted CATE scores. These are
point results and do not add supported support-matrix cells. The same module
provides fixed multi-action recommendations with randomized
Horvitz–Thompson evaluation, per-action capacity, availability, cost, and
budget checks. It requires known positive action probabilities and does not
validate the held-out split.

`antecedent.policy.PolicyValue` runs a fixed binary policy through retained
`prepare` / `analyze` using each evaluation subject's outcome, known
assignment chance, and supplied outcome predictions. Its
recommendations, costs, capacity, budget, action availability, nuisance
predictions, and subject ownership are checked on the prepared evaluation
rows. A new evaluation sample requires a new prepare; `ant.rebind(study, data=new_data)` is
refused because those row-bound inputs cannot be verified against replacement
rows. The result reports paired row-score standard errors under independent
evaluation subjects. For fixed recommendations on independently sampled,
held-out randomized subjects with known propensities, it also reports
pointwise 95% intervals for policy value and policy-minus-reference value.
The latter uses paired score differences, including policy/reference
covariance. Binary IPW requires at least 120 subjects; held-out AIPW requires
at least 300 and nuisance predictions trained on disjoint subjects. Each
policy needs at least 10 realized assignment matches for policy and reference.
Cross-fitted nuisance predictions, potentially binding global capacity or
budget selection, smaller samples, and degenerate score variance remain
point-only. The point-only forms of `PolicyValue` stay point-only. Exact generated graphless matrix rows support paired
policy-value and incremental-value intervals only for known 0.5 Bernoulli
binary assignment (IPW or disjoint held-out AIPW), the published interval
pair, sufficient realized assignment support, and uncoupled recommendations.
Other executed interval designs remain outside the support matrix. The 2,000-replicate binary
IPW (90% and 95%) and held-out AIPW (95%) calibration tests are in
`crates/antecedent-estimate/src/policy_value.rs`; route and artifact checks
are in `crates/antecedent/tests/policy_value_route.rs`.
The same retained `PolicyValue` query can carry 2–16 prespecified binary
candidate policies and declare the subjects used to construct and select
them. The selected policy must be one candidate, its construction IDs must
be disjoint from evaluation IDs, and all candidates use the selected policy's
treatment costs and feasible actions. Under known Bernoulli assignment with
probabilities in [0.2, 0.8], at least 400 independent evaluation subjects,
and 50 observed matching assignments per candidate, the native route
estimates the gap between the best member of that finite class and the
selected member. It reports a simultaneous 95% Bonferroni interval using
paired candidate-minus-selected row scores. This target does not include
policies outside the declared class. The artifact binds candidate values,
paired standard errors, selected index, and interval endpoints, and rejects
fabricated bounds. In 2,000 known-truth allocations, the interval covered the
class regret in 1,974 draws at treatment probability 0.2 and 1,980 at 0.5.
The result is explicitly off the graphless supported matrix; training
independence and randomization remain caller-declared.
`MultiActionPolicyValue(..., baseline_groups=...)` also retains pre-treatment
group labels and reports each action-versus-control contrast within each group
as a multi-action CATE. Every group needs observed control and each action,
with known positive assignment probabilities. A pointwise 95% interval uses
the paired action-minus-control row-score variance only for a group fixed
before evaluation outcomes, at least 300 independent held-out subjects in
that group, at least 50 observed subjects in each compared arm, both compared
randomization probabilities at least 0.2 on every row, and positive score
variance. Other contrasts remain point-only. These conditional contrasts and
their interval support are frozen in the result artifact; the route does not
fit a CATE model. The four 2,000-draw known-truth group/action coverage rates
were 0.9490, 0.9440, 0.9425, and 0.9540. The
multi-action policy and incremental values have pointwise 95% intervals from
at least 300 independent randomized subjects when capacities and budgets
cannot couple recommendations across rows. The 2,000-replicate known-truth
calibration is in `crates/antecedent-estimate/src/policy_value.rs`. A
120-subject multi-action probe covered only 0.932 at nominal 0.95, so the
runtime withholds that interval below 300 subjects.
The multi-action IPW matrix row further requires every action probability at
least 0.2 and 50 observed assignments to each action. A separate fixed-group
CATE row requires all requested group/action intervals together with the
policy-value interval pair. At the measured 0.2 action-probability boundary,
the conditional CATE coverage rates were 1,896/2,000 and 1,828/1,880
supported draws; the other 120 draws lacked the required 50 observed action
assignments and remained point-only.

Retained `PolicyValue.top_k(...)` also reports pointwise 95% intervals for
fixed uplift score bins when the declared ranking-training subject IDs are
disjoint from evaluation IDs, each bin contains at least 300 independent
randomized evaluation subjects and 50 observed treated and control subjects,
and its row-score variance is positive. The two 2,000-draw known-truth bin
coverage rates were 0.9425 and 0.9515. Each bin interval is separate; there
is no simultaneous top-k band or learned-ranking guarantee. Uplift bins without declared ranking training IDs remain point-only because the query does not retain ranking
training ownership. Exact generated graphless rows support all requested
uplift-bin intervals together with the paired policy-value intervals for a
fixed precomputed binary policy with disjoint declared ranking training IDs.
`PolicyValue.top_k(...)` retains its valid bin intervals but its global
capacity selection keeps scalar policy-value intervals point-only, so this
combined row does not support that construction. Neither row authenticates
the caller's held-out split or claims simultaneous coverage.

`policy.ConditionalDoseResponse(...)` carries a fixed target-dose grid through
`prepare` / `analyze`, reporting `result.continuous_dose_response`. Baseline
group labels remain bound to the prepared row
order; the outcome, observed dose, and caller-supplied density travel as native
table columns. The retained Study route uses an Epanechnikov-kernel inverse-density
estimator. For each group and target, the result reports the local response,
row count, effective sample size, minimum density, maximum normalized weight,
and descriptive local outcome SD. These target-grid points remain point-only.
The response curve assumes conditional exchangeability, correct supplied
density, consistency, no interference, and local positivity.

The retained query can also evaluate a policy and reference that assign fixed
doses to pre-treatment groups. It reports their kernel-smoothed intervention
values and paired incremental value, with separate pointwise 95% normal
intervals when the density is declared known and the exact graphless row's
support gates hold: at least 600 evaluation rows, 300 per group, 80 in every
local window, local effective sample size 50, maximum normalized weight 0.05,
minimum density 0.2, and positive paired variance. The row and its artifact
status require all three intervals. At the 600-row support boundary, 2,000
redraws covered the three known kernel-smoothed values at rates 0.9805,
0.9765, and 0.9535. The supplied density and fixed group rules are caller
claims; neither learned policies, exact-dose potential outcomes, nor
simultaneous coverage are supported by this row. Estimated-density and sparse
results stay outside the support matrix and report no interval.

## Quasi-experimental point utilities

`antecedent.quasi.DifferenceInDifferences` estimates a repeated-cross-section
2×2 difference in differences with a native Rust kernel. The
`PanelDifferenceInDifferences` utility accepts a balanced two-period panel,
requires one pre and one post observation per subject and stable treatment,
then computes the treated-control mean difference in subject-level changes.
Both results assume parallel untreated trends, no anticipation, and no
interference; the panel utility additionally requires stable treatment within
subject. The original repeated-cross-section utility publishes a point only;
`PanelDifferenceInDifferences.repeated_cross_section(...)` also runs through
retained `prepare` / `analyze` and reports a cluster-robust standard error.
The balanced-panel route reports the same pointwise uncertainty with an
optional higher-level cluster column. Neither retained design reports a
p-value or interval. Both are marked `unsupported_point_utility` and add no
support-matrix support.
Staggered adoption and synthetic-panel designs also run through the retained
`prepare` / `analyze` flow. Fuzzy regression discontinuity and regression kink
use that flow as fixed-bandwidth, graphless local ratio queries, alongside
their direct utilities. The retained point is bias corrected by the
same native kernel and reports the declared cutoff, bandwidth, contrast type,
local counts, first stage, and HC0 standard errors for the ratio and component
contrasts. The retained result publishes a pointwise 95% normal interval when
the first stage passes its weak-stage check and the ratio SE is positive. The
fuzzy jump uses a cubic pilot; the kink uses a quartic pilot to remove the
wide-bandwidth quartic-trend bias found in stress calibration. Fixed-bandwidth
known-truth repeated sampling covered 1,898/2,000 fuzzy-jump draws and
1,906/2,000 kink draws, including a quartic-trend kink fixture. When the
weak-stage screen passes and both windows keep their bias-correction pilot
support (at least five local observations per side for the fuzzy jump, six for
the kink), the published ratio interval carries an exact graphless support
(`local_polynomial_ratio` / `fuzzy_jump` and `regression_kink`, pointwise 95%
normal) recorded in the graphless support matrix and bound into the artifact.
These routes are outside the geometric support matrix, and the support
is pointwise for the local complier ratio only; weak first stages,
undersupported windows, and arbitrary bandwidth or manipulation-robustness
selection do not inherit it and stay outside the support matrix point-only.
Staggered event studies also run through retained `prepare` / `analyze` with
`StaggeredAdoption(..., event_study=True)`; the direct utility shares its native
estimator.

`AugmentedPanelDiD` accepts one row per subject with pre/post outcomes, a
binary treatment indicator, supplied propensity, and supplied prediction of
the untreated outcome change. It uses the same native ATT estimator through
both the direct utility and retained `prepare` / `analyze` path. Unique subject
IDs and optional cluster IDs are frozen at preparation. The result reports
the propensity range and effective weighted control count. Cross-fitting is
caller-declared, and the artifact omits a standard error for this point-only
route. It remains `unsupported_point_utility` and adds no interval or
support-matrix support.

`antecedent.quasi.StaggeredAdoption` adds a balanced-panel group-time ATT
utility. Cohort 0 is explicitly never treated; for each adoption cohort and
post period, the native estimator compares outcome changes from that cohort's
immediately prior period with changes among never-treated units. It reports
treated/control counts for every comparison. These counts are descriptive
support diagnostics, not overlap tests. Parallel untreated trends by cohort,
no anticipation, absorbing treatment, valid never-treated controls, independent
clusters, and no interference are assumptions; pretrends are not tested. Both
group-time ATT and the retained event-study route report pointwise
cluster-robust standard errors by default, using subjects as clusters or an
optional higher-level cluster column. The CR1-style multiplier is `G/(G - 1)`;
at least two distinct clusters must contribute to each cohort/control
comparison. Event-study pre-adoption contrasts are descriptive only. Neither
route validates parallel trends or adds a support-matrix support. For post-
adoption event times with at least 24 independent clusters in each cohort and
never-treated group, 48 distinct clusters overall, and positive cluster SE,
the retained route reports separate pointwise 95% intervals. The first post-
adoption contrast also binds its SE and interval to the scalar result.
Pre-adoption contrasts have no interval; thin clusters remain point-only.
The intervals are not a simultaneous event-study band or a pretrend test.
Two 2,000-draw calibrations cover independent and shared-cluster shocks at
the 24-per-group boundary, alongside native artifact and public Python checks.

`antecedent.quasi.SyntheticControl` and
`SyntheticDifferenceInDifferences` use the same graphless, row-aligned
synthetic-panel preparation path. The first fits convex donor weights and
reports pre-fit error, effective donor count, and descriptive, uncalibrated
leave-one-donor-out placebos. The second fits convex donor and pre-period
weights for a difference-in-differences contrast. Both freeze unit and period
identity, execute in native Rust, and export separate result sections in
portable artifacts. They require a balanced panel, explicit treatment timing,
no anticipation or interference, and a defensible donor counterfactual or
untreated trend. Results are point-only, remain `unsupported_point_utility`,
and add no support-matrix support or calibrated interval claim.
For either synthetic method, a declared uniform one-treated-unit assignment
enables an exact Fisher sharp-null test that refits each possible treated unit,
including both unit and time weights for synthetic DiD. It reports the full
assignment distribution and a p-value for at most 32 candidate units, without
converting the effect's point estimate into an interval or a supported matrix
cell. The exact synthetic-DiD route has known-truth, oversized-pool refusal,
artifact-tamper, and public Python evidence.
The caller may prespecify a finite `sharp_null_effect` to test a nonzero
constant additive post-treatment effect. The test subtracts that effect from
the observed treated unit's post outcomes and refits every possible assignment
on the resulting untreated panel. The returned p-value carries the tested null
effect in the result and artifact. This sharp-null test requires the declared
uniform assignment; it does not validate the donor counterfactual assumption
or provide a confidence interval for a heterogeneous effect.
An optional positive `augmentation_ridge` on `SyntheticControl` fits a
donor-trained pre-to-post outcome model and corrects the simplex gap. The
retained result and artifact preserve the original gap, correction, and adjusted
point estimate. This declares outcome-model transport to the treated unit;
the adjusted effect remains point-only and outside the support matrix. Under
declared uniform one-unit assignment, its exact sharp-null p-value refits the
donor and ridge models for every candidate unit.

`RandomizedEffect.estimate` also exposes native direct utilities for other
assignment kernels. Those direct results are unsupported and publish no
interval. The retained `analyze` route supports Bernoulli, complete,
stratified, cluster, fixed-cell 2×2 factorial, and independent multi-arm
designs; unsupported
combinations refuse there.

## Longitudinal regime value

`antecedent.regimes.LongitudinalRegime` retains one outcome row per
subject and the subject's complete binary treatment history in graphless
`prepare` / `analyze`. It accepts a static action sequence or a prespecified
action matrix, known sequential randomization probabilities, optional
censoring probabilities and observed-outcome flags, unique subject IDs, and
one fold ID per subject. The study freezes these design facts, reports the
regime value and weight diagnostics, and rebinds only the aligned outcome
rows. The answer is point-only with no effect or interval placeholder.
Caller-estimated probabilities are refused on this retained path, and no
support-matrix support or cross-fitting claim is made.

`LongitudinalRegime.from_dynamic_rule(...)` resolves a binary callback
against each subject's observed history before `prepare` or `analyze`. At
decision `t`, the callback receives only actions before `t` and covariates
available through `t`; it must return a boolean. The caller must supply a
stable rule ID, version, and provenance. Rust freezes the resulting action
matrix and carries that identity through the query, result, and artifacts.
The callback itself is caller code and cannot be replayed or verified from an
artifact. A declared dropout skips later callback calls and permits absent
later covariates. The retained estimator uses the same subject-level folds,
dropout, positivity, and interval support floors as an explicit action matrix.
A change to the callback requires a new version and a new prepared study.
Omit `predecision_covariates` for a rule that reads only the period and its own past actions. This is the compiled replacement for the deprecated `regime=` callback of the `evaluate_*` functions.

Set `method="g_formula"` and provide subject-by-period conditional reward
predictions to evaluate a prespecified regime through the same retained
query, native estimator, result, and artifact path. The predictions and
subject/fold ownership are frozen with the study. The caller owns the outcome
model and must justify its predictions; Antecedent does not fit or verify it.
By default this route reports a point value. A two-period randomized study
with at least 300 independent subjects can report a pointwise 95% subject-score
interval when the caller explicitly declares the outcome predictions fixed and
known with `known_fixed_outcome_predictions=True`. The interval is conditional
on that declaration and excludes uncertainty from fitting an outcome model;
fitted predictions remain point-only. A 2,000-study known-truth fixture covered
the regime value in 1,897 studies, and a separate 2,000-replicate known-truth
coverage test at 400 subjects confirms nominal coverage of the population
regime value under the support gate. This two-period fixed-known-Q route
carries the exact graphless support-matrix support
(`graphless:longitudinal_regime/known_sequential_randomized_two_period/fixed_known_q_g_formula_scores/conditional_q_pointwise_95_normal_interval`)
when the interval publishes; longer horizons, any fitted-Q uncertainty, and the
sequential DR and MSM intervals are not supported by it.
Every regime result reports `subject_count`. A query that declares `fold_ids` also reports `fold_ownership`, and the fold-based methods report `crossfit_status`, the same values the deprecated evaluators returned.
Set `method="sequential_dr"` and provide cross-fitted Q predictions, aligned
subject and prediction fold IDs, monotone observation histories, treatment
probabilities, and conditional censoring probabilities to run the backward
recursive doubly robust score through the same retained Study path under
declared nuisance and exchangeability assumptions. The
caller owns nuisance fitting and the sequential exchangeability claim.
`excluded_fold_predictions=True` is required and is the caller's attestation
that each Q prediction came from a model trained without that subject's fold;
it cannot be verified from the predictions. The
result and artifact preserve the fold and dropout contract and weight
diagnostics. For a two-period regime with known randomization probabilities,
caller-declared Q predictions trained outside each subject's fold, at least
300 independent subjects, 200 observed endpoints, 50 observed histories
matching the regime, prescribed-action probability at least 0.4, and
remaining-observed probability at least 0.85, the retained result reports a
whole-history subject-score standard error and pointwise 95% interval.
Below those floors the value is point-only with a specific reason. Two
2,000-replicate randomized calibrations covered known truth at 0.9535 and
0.9521 after applying the support gate; one used fixed Q and the other fit
Q on subject-excluded folds. Antecedent checks prediction-fold IDs and keeps
the declaration in the query artifact, but cannot inspect model training.
This conditional interval is outside the geometric support-matrix axes,
but the two-period subject-excluded-fold route carries an exact graphless
support-matrix support
(`graphless:longitudinal_regime/known_sequential_randomized_two_period/subject_excluded_q_sequential_dr_scores/conditional_q_pointwise_95_normal_interval`).
The same retained interval is also available for a three-period randomized
regime with at least 800 independent subjects, 600 observed endpoints, 60
observed matching histories, prescribed-action probability at least 0.5,
and remaining-observed probability at least 0.9. Two 2,000-replicate
known-truth calibrations covered truth at 0.9519 among 1,997 accepted
fixed-Q studies and 0.9525 among 2,000 accepted subject-excluded-fold
fitted-Q studies. Q training remains caller-declared; four or more periods
remain point-only. The three-period subject-excluded-fold route carries the
matching graphless support
(`graphless:longitudinal_regime/known_sequential_randomized_three_period/subject_excluded_q_sequential_dr_scores/conditional_q_pointwise_95_normal_interval`);
fixed-Q, g-formula, and MSM intervals are not supported by these rows.

For retained IPW with known sequential randomization and one independent row
per subject, the native result also reports a whole-history subject-score
standard error. A pointwise 95% regime-value interval requires at least 500
subjects, 50 observed matching histories, 50 effective matching histories,
and a positive score standard error. Below those floors it gives a specific
interval refusal. A 2,000-replicate randomized two-period calibration with
independent censoring checks coverage at the reported level. This route
is outside the support-matrix axes; the `method="ipw"` regime returns a point value.

`LongitudinalRegime(..., method="ipw")` evaluates a prespecified static or
history-adaptive binary regime from subject-level treatment histories. It uses
caller-supplied sequential probabilities for treatment and remaining observed
through each period, applying a trajectory-level inverse-probability score in
native Rust. Dynamic callbacks see the subject's past treatments and
covariates through the current pre-treatment period. The result reports a
point value, matched observed fraction, effective sample size, and maximum
weight, but no standard error or interval. The caller must justify consistency,
sequential exchangeability, and treatment/censoring positivity; probability
floors only refuse near-zero supplied support and do not diagnose a causal
design. This path has no support-matrix support, does not fit nuisance
models or cross-fit. `method="g_formula"` adds a plug-in value path
from caller-supplied period-specific conditional reward predictions. It checks
probability positivity and preserves one fold ID per subject in result
provenance, but does not fit models or verify that predictions are out of fold.
`method="sequential_dr"` adds backward-recursive augmentation from
caller-supplied Q predictions, treatment/censoring probabilities, and aligned
subject/prediction fold IDs. It checks dropout monotonicity and ownership
alignment but cannot verify actual out-of-fold fitting. These three paths remain
unsupported point values without standard errors or intervals.
`LongitudinalRegime.marginal_structural_model(...)`, run through
`prepare` or `analyze` (reporting `result.longitudinal_regime`), estimates
an additive terminal-outcome MSM with one treatment coefficient per period.
Callers must provide conditional treatment probabilities and per-period
stabilizing numerator probabilities; numerator probabilities are never fitted
from the evaluation sample. Optional conditional censoring probabilities enter as
an unstabilized inverse probability. The native fit refuses positivity-floor
violations, overflow, insufficient observed subjects, or a rank-deficient
weighted design. Its CR1 subject-clustered sandwich standard errors are
pointwise. Fold IDs are preserved as subject ownership metadata when
provided, but propensity fitting and out-of-fold status are not verified.
The retained Study route preserves probability and
numerator positivity checks, assumptions, coefficients, pointwise CR1
standard errors, and query/result artifact identity. The intercept is
reported as `result.longitudinal_regime.value`. Its concise
factory does not ask for a regime action because the MSM fits period
coefficients rather than evaluating one policy. With known treatment and
censoring probabilities, at least 300 independent subjects, 200 observed
subjects, 150 effective weighted subjects, and positive coefficient standard
errors, the retained route reports pointwise 95% intervals for the intercept
and every period effect. A 2,000-replicate randomized two-period known-truth
coverage test checks all three coefficients at 95% coverage. Below those floors
it reports a specific refusal. The intervals are separate, not simultaneous.
When every reported interval publishes under this gate, the retained additive
MSM carries the exact graphless support-matrix support
(`graphless:longitudinal_regime/known_sequential_randomized_additive_msm/stabilized_ipw_cr1_scores/intercept_and_period_effects_pointwise_95_normal_intervals`);
simultaneous coverage, treatment interactions, unstabilized weights, and the
g-formula and sequential DR routes are not supported by it. Caller-supplied probability fitting
is not verified. Each row is one subject, so repeated periods cannot be split
across analysis units.

```python
query = ant.regimes.LongitudinalRegime(
    outcome="terminal_outcome",
    treatment_history=treatment_by_subject_and_period,
    actions=[False, True, True],
    treatment_probabilities=conditional_probability_of_treatment,
    subject_ids=subject_ids,
    outcome_observed=terminal_outcome_observed,
    censoring_probabilities=conditional_probability_of_remaining_observed,
    method="ipw",
)
summary = ant.analyze({"terminal_outcome": terminal_outcome}, query=query).value.longitudinal_regime
```

```python
query = ant.regimes.LongitudinalRegime.marginal_structural_model(
    outcome="terminal_outcome",
    treatment_history=treatment_by_subject_and_period,
    treatment_probabilities=conditional_treatment_probability,
    stabilizing_numerator_probabilities=[0.4, 0.3, 0.25],
    subject_ids=subject_ids,
    fold_ids=subject_fold_ids,
    outcome_observed=terminal_outcome_observed,
    censoring_probabilities=conditional_remaining_observed_probability,
)
retained = ant.analyze({"terminal_outcome": terminal_outcome}, query=query)
period_effects = retained.value.longitudinal_regime.period_effects
```

## External estimator handoff and provider contracts

`antecedent.extensibility.CausalProviderSpec` declares identification,
distributions, nuisance functions, support, inference, fold ownership, output,
artifact codec, and provenance for integrations. It is descriptive and does
not execute provider code. A separately installed Python package can expose a
zero-argument provider factory under the `antecedent.providers` entry-point
group. The caller explicitly loads it with
`providers.load_entry_point("package_provider_name")`, then passes
`ProviderQuery("package_provider_name", {...})` to `analyze`. Importing
Antecedent never discovers or executes installed providers. Loaded providers
use the same externally attested result validation as direct registration;
entry-point provenance is retained in the result. No Antecedent or Rust rebuild
is needed to install the external package. The adjustment handoff is the implemented
adapter (`handoff.adjustment` / `AdjustmentHandoff`; `handoff.econml` is an alias).
Antecedent emits certified `Y`, `T`, `W`, optional `X`, and aligned
weights under `columns(layout="econml")`, or the same arrays under
`outcome` / `treatment` / `confounders` / `modifiers` when `layout="named"`;
for temporal estimands it trims boundaries and reports row origins. `tool`
names the provenance adapter and defaults to the historical EconML spec string.
The handoff does not assign or verify cross-fitting folds—the external learner
owns them, and this is recorded as unknown to the receipt.

The separately distributed package declares its factory in `pyproject.toml`:

```toml
[project.entry-points."antecedent.providers"]
my_provider = "my_package.provider:create_provider"
```

`create_provider()` returns an object with a `CausalProviderSpec` at `.spec`
and an `execute(request)` method returning `ProviderExecution`. The provider
package can be installed or upgraded independently. The caller loads it by
name before submitting its `ProviderQuery`; an absent or ambiguous entry point
is refused, and no plugin can declare itself native supported through this path.

A spec may declare its `capabilities` (`ProviderCapability`: `sample`, `cdf`,
`quantile`, `log_probability`, `mean`, `covariance`, `conditional`,
`intervention`, `posterior_predictive`, `update`, `factor`, `evaluate_utility`)
and `meaning` (a distribution meaning). `providers.provider_object(name,
request)` then derives the `external.ProviderObject` for a registered provider,
with its provider id, query family, spec digest as version, and request digest,
and `ProviderObject.distribution_identity(...)` derives the draw identity from
it, so none of the three identity shapes is restated by hand.

A request is identified by its content. The registry's request digest is
Rust's canonical BLAKE3 digest over the request's JSON values, with NumPy
arrays and column tables (a dict of arrays, a pandas `DataFrame`, an Arrow
table) entering by dtype, shape and the digest of their bytes. Two datasets
that differ in one cell have different digests however they print. A request
with no canonical form (an arbitrary Python object, a `NaN` in a list) is
refused with `provider.request_not_canonical` and a remedy; it is never hashed
by its `repr`. The result's `request_digest_method` is `canonical_json_v2`.

A host can verify an externally attested provider as `verified_extension` by
calling `ProviderRegistry.verify(name, fixtures, evidence_origin=...)`. Each
`ProviderVerificationFixture` supplies an independent known-truth request,
expected estimate and uncertainty, assumptions, support label, provenance,
and an artifact SHA-256 digest. A caller-supplied decoder can check the artifact
round trip. The host runs every fixture through the ordinary provider runtime,
checks declared output shape and uncertainty semantics, and replays each
fixture when the provider declares deterministic behavior. Fixtures are sugar
for the one Rust verification mechanism: each becomes an exact request with
numeric probes (shape, known truth, optional uncertainty, replay) that Rust
checks and seals into a single `ProviderVerificationReceipt`, the same type
that verifies a typed `ExternalScientificObject`. Only after every
check passes does the registry store the receipt and mark that provider verified.
Only requests whose canonical digest matches one of the verified fixtures carry
`verified_extension`; every other request remains `externally_attested`.
Verified results carry the receipt digest and origin; changing the provider's
declared spec invalidates execution. The receipt exports
(`receipt.export()`), reloads only under the digest a consumer retained
(`ProviderVerificationReceipt.load(data, expected_digest=...)`), and backs a
composition input through `receipt.trust_evidence()` when the input's provider
and snapshot are ones the receipt verified. An installed
entry-point provider can use this route without rebuilding Python or Rust.
The scientific truth and independence of the reference cases remain the
caller's responsibility. Verification covers those cases and does not grant
native support or interval calibration. Every provider execution also passes
its estimate, shape, uncertainty semantics, trust, and provenance through a
fixed native Rust envelope. `ProviderAnalysisResult.export(quantity="host")`
exports this checksummed host envelope; `export()` returns the provider's
original opaque artifact byte for byte, including EconML receipts.
Opening a verified host envelope requires the host's matching spec, exact
request, and fixture-evidence digests. The envelope validates the declared
claims and artifact integrity; it does not establish the scientific truth of
an external estimator or turn a fixture into interval calibration.

```python
from antecedent.extensibility import ProviderVerificationFixture, providers

providers.load_entry_point("my_provider")
receipt = providers.verify(
    "my_provider",
    [ProviderVerificationFixture(
        name="known-effect-1",
        request={"case": "known-effect-1"},
        expected_estimate=[1.0],
        expected_uncertainty=None,
        expected_assumptions=("randomized assignment",),
        expected_support_status="both_arms",
        expected_provenance={"package": "my-provider", "version": "1.0"},
        artifact_digest="<SHA-256 of expected provider artifact>",
    )],
    evidence_origin="independent-reference-suite/v1",
)
```

`AdjustmentHandoff.attach` (alias `EconMLSpec.attach`) accepts a caller-fitted estimate and creates an artifact
binding its payload digest to the declared learner/configuration and available
identification and data-snapshot identities. A labelled effect is also bound
through `external.ExternalSpec.bind`: the identified contract, the learner as
a provider with its declared `learner_version`, `support` labels, and the lineage are
`ExternalEstimate.claim`, and a mismatch refuses with the same structured
refusal as any foreign response. `label="ate"` binds a scalar as one
coordinate; `label="cate"` binds a row-level effect array (one value per row of
`columns(data)`) as one scientific quantity and a digest of the column
(`BoundExternalColumn`), so a CATE of any length carries lineage, support counts
and a provider version without one coordinate per row. An unlabelled payload
stays an opaque attested payload. Every handoff refusal is a `ProviderRefusal`
with a registered `reason_code` and a `remedy`.
It does not rerun the learner or
verify its provenance, fold ownership, or uncertainty calibration. Loaded
external results start externally attested with calibration unavailable. They
can become verified extensions only after the host runs independent fixtures;
that bounded verification still does not calibrate intervals.

## Interventions and counterfactuals

Antecedent includes a structural causal model layer.

Supported mechanisms:

* linear-Gaussian models;
* constant mechanisms;
* discrete mechanisms;
* hierarchical linear and generalized-linear models;
* Minnesota BVAR;
* linear Gaussian state-space models;
* Gaussian-process mechanisms.

Supported interventions:

* hard interventions;
* soft interventions;
* stochastic interventions;
* sequenced interventions;
* temporal policies;
* dynamic policies;
* mechanism overrides.

Do-sampling methods include weighting, KDE, and MCMC.

Counterfactual primitives exist:

* abduction–action–prediction;
* nested counterfactuals;
* temporal trajectories;
* unit-level counterfactual analysis.

`Counterfactual` runs as a two-world GCM ITE on the supported coordinates in
the per-query inventory. Unit ITEs
are exact only for invertible additive-noise mechanisms; downstream of a
discrete or state-space mechanism a unit effect is one sampled counterfactual
that varies with the seed. Per-unit intervals (`IteResult::unit_effect_intervals`)
are published only under Bayesian inference, as the posterior quantiles of each
unit's mechanism-refit draws (`unit_posterior_quantile`). Frequentist unit effects
carry none, by design: a unit ITE is not identified from data, it depends jointly
on every fitted path mechanism and on disturbances abducted with those same
parameters, and mechanism families are selected on the same data, so a
delta-method interval would ignore selection (diagnostic
`gcm.counterfactual.uncertainty_unavailable`). With bootstrap replicates
requested, a Frequentist counterfactual publishes a mechanism-refit bootstrap
standard error for the average of the unit effects (diagnostic
`gcm.frequentist_bootstrap`): each replicate resamples independent subjects and
refits every mechanism. A pointwise interval for the
conditional average effect tau(x), a different estimand, is
[`DrLearner::fit_pointwise_profiles`](guides/heterogeneous-effects-and-policies.md#pointwise-cate-at-a-covariate-profile) (uncalibrated).
The public support is the [support matrix](support-matrix.md).

## Attribution and diagnostics

Antecedent can analyze:

* anomalous outcomes;
* distribution shifts;
* structural changes;
* mechanism changes;
* change points;
* unit-level change;
* path contributions;
* arrow strength (the cut-edge divergence, with the variance contribution beside it);
* feature relevance;
* root-cause rankings.

`AnomalyAttribution` (every structure, inference and validation) and
`ChangeAttribution` (validation `none`) run on `analyze` and the Rust `Study`
API on every static and temporal graph class. With bootstrap replicates, the
Frequentist routes publish a mechanism-refit bootstrap standard error
(`gcm.frequentist_bootstrap`). Cheap/full validation of a change attribution is
refused: a within-population resample cannot tell a sound allocation from an
unsound one. Mechanism-change and unit-change queries are not matrix cells.
The public support is the [support matrix](support-matrix.md).

Implemented techniques:

* likelihood-ratio tests;
* mean-difference tests;
* classifier-based tests;
* MMD;
* Gaussian KL divergence;
* CUSUM-style scans;
* Shapley attribution;
* coalition caching.

## Validation and sensitivity

Estimate validation:

* placebo refuters;
* random common-cause refuters;
* unobserved common-cause refuters;
* bootstrap refuters;
* data-subset refuters;
* dummy-outcome refuters;
* overlap diagnostics;
* E-values;
* graph refutation.

The functional suites refit path-specific effects on row subsets and compare
entire interventional-distribution tables, including conditional strata.
Temporal mediation uses mediator-placebo and contrast-specific stability checks.
Static `MediationEffect` cheap/full uses a mediation-native suite: placebo
mediator (indirect-effect target), random common cause on the requested contrast,
binary mediator-range overlap when applicable, and an 80% subset on `full`.
On an `Admg`, `TemporalAdmg`, `Cpdag` or `Pag` (and `TemporalMediationEffect` on a
`TemporalAdmg` or `TemporalPag`) the three components are discrete-plug-in functionals
of one table, so the suite refits them together: the sensitivity of the indirect
effect to a violation of sequential ignorability (the mediator-outcome error
correlation at which it vanishes), a mediator placebo that permutes the mediator
columns together (rotated by whole windows on a window table), the stability of
total, direct and indirect effects on the same row subsets or window stretches,
and on `full` 50% subsets and a joint bootstrap range. Over a class the suite
runs on each distinct identified member. Continuous-treatment conditional overlap reports unsupported mass under a
descriptive residual-support model; lower `comparison` values mean better
support. Passing any of these checks does not establish causal identification
or validate the structural assumptions.

Sensitivity methods:

* linear sensitivity;
* partial-linear sensitivity;
* nonparametric sensitivity (exact kernel smoother to 20000 complete cases, then the nearest-neighbour construction, reported as `sensitivity.nonparametric_neighborhood`);
* nonparametric sensitivity with a nearest-neighbour-truncated kernel (`NeighborhoodSensitivity`, validator `neighborhood_sensitivity`; any sample size, a separate construction that equals the exact smoother only when its neighbours cover every row);
* Riesz sensitivity;
* E-values on the risk-ratio, odds-ratio, hazard-ratio and standardized-mean-difference
  scales with the confidence-limit E-value; partial-R² robustness values (`RV_q`,
  `RV_{q,α}`), covariate benchmarks and the extreme-scenario curve for linear adjustment;
  Rosenbaum signed-rank bounds (exact up to 300 pairs), matched-set bounds and
  amplification; the mediator-outcome correlation range for linear mediation. Each is an
  assumption range bound to its target ([guide](guides/target-native-validation.md)).

Target-native refutation: placebo treatment and outcome, random common cause, subset and
bootstrap stability, negative controls, temporal pre-trend and anticipation, mediation
sequential ignorability, derivative finite-difference consistency and local linearity, and
Bayesian prior sensitivity and posterior-predictive checks, run on the whole target vector
with one joint statistic and through the prepared compiled program. A scalar average-effect
refutation does not certify another target; a claim refuses it.

Bayesian validation:

* prior predictive checks;
* posterior predictive checks;
* prior sensitivity;
* MCMC diagnostics;
* simulation-based calibration hooks.

Resampling support:

* IID bootstrap;
* Bayesian bootstrap;
* moving-block bootstrap;
* circular-block bootstrap;
* column permutation;
* phase-randomized surrogates.

### "Not applicable" means three different things

The words "not applicable" surface in three unrelated places. A caller who
only sees the bare phrase cannot tell which claim is being made — each is a
different strength of statement, and only one of them is permanent:

* **The support matrix's `not_applicable`** (`SupportRefusal::NotApplicable`,
  wire id `not_applicable`). This is the strongest claim in the system: the
  coordinate — a fixed (query, graph class, structure, inference, validation)
  cell — does not denote, permanently, independent of any run's data. See the
  [support matrix](support-matrix.md).
* **`antecedent-validate`'s `NotApplicable`** (`ValidationOutcome::NotApplicable`
  / `ValidationError::NotApplicable`). This is a per-run, data-dependent skip:
  a requested validator is incompatible with *this run's* problem — an
  E-value on a non-binary treatment, an MCMC diagnostic on a non-MCMC
  posterior, a refuter outside its applicable regime. The same validator can
  run cleanly on a different dataset against the same supported cell. Callers
  that only read `result.refutations` cannot see this skip — the produced
  `RefutationReport`s and the skips are two disjoint outcomes, and
  `result.refutations` carries only the former. Every execute path emits
  one `refute.validator.not_applicable` diagnostic per skipped validator into
  `result.diagnostics`, naming the validator and the reason, so the skip is
  visible instead of silently dropped. Its message states explicitly that
  the skip is per-run and data-dependent, not a permanent support-matrix
  refusal, so the two senses of "not applicable" are never mistaken for each
  other at the point a caller actually reads them.
* **The response path's NaN scalar summary**
  (`estimate.response.no_scalar_summary`). A function-valued or
  not-point-identified response has no single-number effect summary;
  `result.effect` is `NaN` and a diagnostic states the scalar reading is "not
  applicable" — the caller must read `result.response` instead. This is not
  an error and not a refusal; it says the wrong field was checked, not that
  anything failed.

None of the three imply each other. A supported cell can still emit a
per-run validator skip or a NaN scalar summary; a matrix `not_applicable`
cell never reaches either of the other two because `analyze` refuses it
before validation or estimation runs.

## Experimental design

Antecedent can rank candidate actions such as:

* measuring a variable;
* intervening on a variable;
* observing an environment;
* changing a sampling plan.

Ranking criteria:

* expected information gain;
* probability of identification;
* expected effect-interval width;
* decision utility.

The design layer supports batched Monte Carlo evaluation, common random
numbers, and early stopping. Python exposes these workflows through
`design.rank_designs`; the returned `basis` distinguishes identification,
EVSI/net value, structural sufficiency/cost and the native model objectives.
Model-based scores and Monte Carlo errors remain point estimates and diagnostics.
The [design-ranking guide](design-ranking.md) states the interpretation and
source requirements for each objective, including checked Bayesian prior reuse.

## Incremental state

`CausalState` supports stateful and online workflows.

Available components:

* explicit invalidation;
* incremental OLS;
* streaming covariance;
* particle-filter state-space models;
* local score caches;
* rolling mechanism diagnostics;
* configurable cache budgets;
* prepared analyses;
* progressive and cancellable execution;
* opt-in adaptive resampling bounded by Monte Carlo error (production evaluates the full request).

Invalidation does not automatically rerun an analysis.

`PreparedStudy` (`Study::prepare`) caches identification across the supported
prepared paths. For `AverageEffect`, an estimate click reuses prepare-time
identification (`exec.identify.cached`) on `Dag`, `Cpdag`, `Pag`, and `Admg`,
including the CPDAG MEC envelope, the generalized-adjustment PAG envelope, and
the general-ID bidirected ADMG functional. Static graph
posteriors freeze each weighted atom's
identified/unidentified status, result, and estimand; temporal DBN posteriors
also freeze each identified atom's finite-unfolding indexer. Unidentified
atoms remain unidentified and keep their original weight. Temporal response
and mediation paths retain their query-native caches. This is an
execution property, not support: refused coordinates remain refused.

The sharp-RD estimator is the deliberate identify-per-click exception.
Progress sinks receive an `identify.compute` label exactly when identification
is computed, so a prepared click's reuse is observable rather than merely
flagged. Prepared graph and query identity are immutable; a changed graph or query
requires a new prepare cycle, so no cache can cross coordinate boundaries. A
same-schema `ant.rebind` may reuse structural identification but still
re-estimates from the replacement data.

## Data support

Antecedent supports:

* tabular data;
* time series;
* panel data;
* multi-environment data;
* event data converted into temporal frames.

Python interfaces support NumPy, pandas, and Arrow CDI. Rust uses `TableView`.

## Artifacts

Durable artifact format **0.5** is current; it includes the optional
identified-set interval on structural-mixture analysis results. Format 0.4
artifacts migrate unchanged. Versioned artifacts
include:

* graphs;
* graph posteriors;
* model bundles;
* analysis traces;
* causal state.

Artifacts use schema-versioned CBOR containers with optional
Zstandard-compressed sections, selective reads, and memory-mapped access.
