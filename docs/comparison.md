# Antecedent and other causal libraries

This page helps you choose between Antecedent and DoWhy, EconML, Tigramite or causal-learn for
a given workflow. It is a selection aid, not a benchmark: it describes Antecedent from
contracts checked in this repository, states where each other project may fit better, and
makes no performance comparison. Check any statement about another project against that
project's current documentation.

Antecedent is an identification-first Rust engine with Python bindings. It keeps the query,
graph class, identification status, empirical support, inference mode and validation
contract explicit through estimation. The terms *identified*, *supported* and *calibration
status* are used here as defined in the [glossary](concepts/glossary.md).

## How Antecedent is different: epistemic type safety

Antecedent is built to make certain scientifically invalid substitutions as hard to make as type errors are in a programming language: the two things are represented as different kinds of object.

It aims to keep these pairs distinct:

- an estimated quantity and an identified one;
- a confidence interval and structural uncertainty;
- a discovered graph and a known graph;
- a search that stopped and a proof that no answer exists;
- an implemented algorithm and a supported scientific claim;
- the same numeric answer and the same causal analysis.

A result is therefore not only:

```
ATE = 0.23 ± 0.04
```

It is closer to:

```
Claim:
    question = ...
    target population = ...
    structural knowledge = ...
    identification = ...
    estimator/inference binding = ...
    empirical support = ...
    uncertainty represented = ...
    uncertainty NOT represented = ...
    assumptions = ...
    data snapshot = ...
    provenance = ...
    calibration evidence = ...
    answer shape = point | bounds | partial | response | ...
```

The answer kinds are `point`, `bounds`, `partial`, `response`, `structured`, `policy_value`, `distribution`, `associational`, `refused` and `unavailable` (see [results are claims](concepts/results-are-claims.md#answer-shapes)). A partially identified problem returns bounds or a partial answer; it is not reduced to a scalar because a consumer expects a float.

The table contrasts this design with an estimator-oriented workflow in general terms. The left column is a generalisation, not a description of any one library; individual projects differ, and several offer explicit identification or refutation steps.

| Dimension              | Typical estimator-oriented library                 | Antecedent                                                                                      |
| ---------------------- | -------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| Main object            | Estimator/model                                    | **Causal question / contract**                                                                  |
| Starting point         | `Y, T, X, W, Z`                                    | Question + structure + evidence + population                                                    |
| Identification         | Often assumed by estimator setup                   | **Explicit compiler stage**                                                                     |
| Confounders            | User chooses covariates                            | Estimator is forbidden from deciding identification                                             |
| Graph                  | Often absent or a DAG                              | DAG / ADMG / CPDAG / PAG / temporal classes remain semantically distinct                        |
| Discovery              | Often separate package                             | Discovery produces **evidence**, not automatic truth                                            |
| Structural uncertainty | Often resolved before estimation                   | Can propagate through to bounds/envelopes/partial answers                                       |
| Unsupported case       | Often an error or a documentation caveat           | **Typed refusal with a registered reason code**                                                 |
| Uncertainty            | Usually sampling/model CI                          | Sampling, parameter, structural, assumption and numerical uncertainty kept separate             |
| Output                 | Estimate/model                                     | **Claim + contract + diagnostics + provenance**                                                 |
| Reuse                  | Refit estimator                                    | Branch a prepared study with `rebind` or `reconfigure`; `branch.reuse` names what was retained  |
| Serialization          | Model/result pickle/object                         | Versioned artifact that carries the claim's contract and identities                             |
| Correctness evidence   | Project-specific                                   | Tests, method provenance records, independent checks and scoped calibration records ([assurance](concepts/assurance.md)) |


## What Antecedent is supported to run

The [support matrix](support-matrix.md) is authoritative. A capability present
in the codebase is not necessarily a supported `analyze()` combination.

The supported coordinates are the generated inventory below. Each combination
fixes the question, graph class, structure source, inference method, and
validation level. Supported does not mean interval coverage was measured: the
support matrix counts the cells with no coverage measurement for their
estimator. A successful supported Python analysis retains a study and
exports its result.

Use [supported analyses](supported-analyses.md) to find a starting point and
[capabilities](capabilities.md) for the methods behind each path. The
[release notes for 3.1.0](release-notes/v3.1.0.md) describe what is new, and the [release notes for 3.0.0](release-notes/v3.0.0.md) describe what changed in the 3.0 claims.
[Migrate from 3.0 to 3.1](migration-3.1.md) is the caller guide for this release.

<!-- generated:query-inventory:begin -->
Generated from `assurance/support/support_axes.toml`, `assurance/support/support_cells.toml`,
and `assurance/support/support_n_a.toml` by `scripts/generate_claim_inventory.py`.
Supported coordinates are grouped only where the cell lists the full product
of the structures, inferences, and validations shown. A coordinate that is
not listed is n/a or refused. Refusal is the default;
`assurance/support/support_refusal_reasons.toml` names reasons and does not create a fourth state.
The [support matrix](support-matrix.md) is the support.
Do not edit this block by hand.

| Query | Supported | n/a | Refused |
|---|---:|---:|---:|
| AnomalyAttribution | 0 | 36 | 144 |
| AverageDerivative | 0 | 36 | 144 |
| AverageEffect | 0 | 24 | 156 |
| ChangeAttribution | 0 | 36 | 144 |
| ConditionalEffect | 0 | 90 | 90 |
| Counterfactual | 0 | 36 | 144 |
| DirectionalDerivative | 0 | 36 | 144 |
| Elasticity | 0 | 36 | 144 |
| InterventionalDistribution | 0 | 36 | 144 |
| InterventionResponse | 0 | 30 | 150 |
| MediationEffect | 0 | 90 | 90 |
| NestedCounterfactualEffect | 0 | 36 | 144 |
| PathSpecificEffect | 0 | 36 | 144 |
| PointDerivative | 0 | 36 | 144 |
| PulseEffect | 0 | 108 | 72 |
| ResponseCurve | 0 | 36 | 144 |
| ResponseJacobian | 0 | 36 | 144 |
| SemiElasticity | 0 | 36 | 144 |
| SustainedEffect | 0 | 108 | 72 |
| TemporalConditionalPulse | 0 | 108 | 72 |
| TemporalConditionalSustained | 0 | 108 | 72 |
| TemporalMediationEffect | 0 | 108 | 72 |
| TransportQuery | 0 | 36 | 144 |
| InterferenceQuery | 0 | 36 | 144 |

**Supported units: 0 (matrix cells 0, graphless rows 0, capabilities outside the matrix 0, constructions 0); not supported: 3611 (scientific evidence owed only 624, other 2987).**

The table covers the 0 supported matrix cells. The headline also counts graphless rows, capabilities outside the matrix, and constructions.

| Query | Graph class | Structures | Inferences | Validations | Cells |
|---|---|---|---|---|---:|
<!-- generated:query-inventory:end -->

Some important distinctions when choosing a workflow:

- Static DAG graph-posterior paths include average effects, conditional effects,
  response curves, and one-coordinate intervention responses. Each has its own
  inference and validation restrictions.
- Temporal graph-posterior paths include Pulse and Sustained effects and
  temporal mediation on `TemporalDag`, `TemporalCpdag`, `TemporalPag` and
  `TemporalAdmg` under both inference modes at validation
  `none`/`cheap`/`full`.
- Frequentist and Bayesian envelopes on incomplete `TemporalCpdag` and
  `TemporalPag` graphs are supported for supported queries. A caller-supplied
  `ClassPrior` can provide mixture weights; enumerating completions alone does
  not assign probabilities.
- Derivatives run on `Dag`, `Cpdag`, `Pag` and `Admg` structures (explicit,
  accepted or a graph posterior) under both inference modes; a class answers
  through its identified completions.
- ADMG interventional distributions run through Python `analyze`/`prepare` and
  Rust `Study`.
- Supported anomaly and change attribution paths run through Python `analyze`/`prepare`
  and Rust `Study`; change attribution runs at validation `none` only.
- Supported transport and interference queries run through both Python `analyze`
  and Rust `Study`, with their explicit design assumptions.

`ResponseCurve` and `InterventionResponse` are supported on temporal DAG,
`TemporalCpdag` and `TemporalPag` graph-posterior cells (see the matrix for
the validation levels each admits). ADMG graph-posterior AverageEffect identifies each atom with `general.id` and
estimates `functional.effect`. These are different
requests from incomplete-class envelopes and from CPDAG/PAG graph-posterior
AverageEffect, which evaluates each atom with the class ATE envelope and
combines only under a shared estimand. Unidentified structural mass stays
visible; priors do not establish identification.

## What the repository compares externally

Antecedent is independently implemented. Selected conformance fixtures record
black-box outputs from pinned external packages:

- DoWhy 0.14 supplies scoped identification and estimation reference fixtures.
  Executing tests compare only the fields named by each evidence contract.
  Some fixtures carry a recorded DoWhy value that is intentionally not asserted;
  their limitations say so.
- Tigramite 5.2.1.30 supplies the core temporal discovery and conditional-
  independence fixtures. J-PCMCI+ and fixed-regime RPCMCI-related fixtures use
  5.2.9.7. Evidence ranges from frozen examples to behavioral comparisons and
  is not a claim of whole-library parity.
- causal-learn 0.1.4.3 supplies the frozen FCI and GES reference cases, while
  lingam 1.9.1 supplies the DirectLiNGAM order/coefficient reference in the
  same static-discovery fixture.
- statsmodels 0.14.4 supplies the conditional-effect and multiplicity
  reference outputs claimed by the capability manifests.
- bpbounds 0.1.8 supplies the canonical binary-IV Balke–Pearl bounds fixture;
  causaleffect 1.3.15 supplies formula-class references only for Antecedent's
  explicitly scoped sound catalog-bound sID subset.

Each external claim has an immutable record under `assurance/verification/baselines`, a frozen
fixture, and an executing conformance test. See
[ADR 0009](https://github.com/iridae-dev/antecedent/blob/v3.1.0/adr/0009-parity-baselines.md), the parity manifests, and each
supported row's evidence kind and limitations. A shared algorithm name is not
evidence of equivalent behavior.

## Choosing a workflow

### DoWhy

DoWhy and Antecedent overlap in model–identify–estimate–refute workflows and
graphical causal-model tooling. Evaluate DoWhy when its Python ecosystem,
examples, estimator integrations, or GCM workflows are the primary need.

Antecedent differs by making its support matrix and typed refusals part of the
runtime contract. It also carries accepted partial graphs and selected graph
posteriors into supported downstream analyses. That does not imply broad feature
parity with DoWhy.

Where the two share a semantic, the comparison is executed rather than asserted: against
the version pinned in `assurance/verification/baselines/dowhy.toml`, the suite computes DoWhy's interventional
means (constant and functional interventions), unit counterfactuals, intrinsic causal influence,
graph permutation falsification and automatic mechanism assignment at test time and checks
agreement within stated tolerances (`python/tests/test_dowhy_comparison.py`; skipped when DoWhy is
not installed). The overlap and the differences are stated on the
[intervention programs](guides/intervention-programs.md#differences-from-dowhy),
[mechanism selection](guides/mechanism-selection.md#differences-from-dowhy),
[intrinsic influence](guides/intrinsic-influence.md#differences-from-dowhy) and
[graph falsification](guides/graph-falsification.md#differences-from-dowhy) guides.

### EconML

EconML focuses on machine-learning estimators for heterogeneous treatment
effects and policy-oriented workflows. Antecedent ships native
cross-fitted DML (`estimators.DML`, AIPW or Robinson PLR) and a DR-Learner
CATE path (`estimators.DRLearner`) and a native honest causal forest
(`estimators.CausalForest`). DR-Learner reports the marginal ATE and its IID
interval from cross-fitted AIPW scores. A linear final stage also reports HC0
pointwise CATE standard errors of those orthogonal scores; penalized or
nonlinear finals withhold CATE intervals. The honest forest publishes no
`cate_se`; its per-row `cate_leaf_dispersion` is a diagnostic (the root mean of
two-sample leaf variances across trees). It omits between-tree and
adaptive-neighbourhood variability, so it is not a pointwise standard error and
`cate ± 1.96·cate_leaf_dispersion` is not a confidence band; forest CATE
predictions carry no pointwise intervals. Robinson PLR
requires a constant conditional effect to interpret its slope as the ATE.
The known-truth fixture in `assurance/verification/conformance/estimate/learner_ate/fixture.json`
covers a binary-treatment linear SCM at one sample size; it does not support
nonlinear-provider or CATE interval calibration. Read each result's calibration status and matching coverage record;
coverage for a marginal ATE does not support pointwise CATE intervals.

This is not a reimplementation of EconML's estimator set:
learners never choose the adjustment set, and the EconML handoff remains
an identification-set export.

`antecedent.handoff.adjustment(result)` emits the adjustment set and identification
status for point-identified backdoor / generalized-adjustment estimands
(`handoff.econml` is the same function),
including lag-aligned temporal columns when the certificate carries offsets.
`spec.attach(...)` records a caller-fitted estimate as attested, uncalibrated
evidence; Antecedent does not wrap the learner or inherit native calibration.
A scalar `label="ate"` effect is bound through `external.bind`, so the learner,
its declared version, support labels and lineage come along as `.claim`.
Front-door, IV, general-ID, partial-identification, and graph-posterior
results refuse rather than pretending they are a set. The adapter does not
wrap EconML learners or absorb an external CATE.

A worked handoff is in
[`examples/python/econml_cate_handoff.py`](https://github.com/iridae-dev/antecedent/blob/v3.1.0/examples/python/econml_cate_handoff.py):
Antecedent identifies and estimates ATE, then the caller optionally fits
EconML `LinearDML` on `spec.columns(data)` when `econml` is installed.


### Tigramite

Tigramite is the upstream reference used for selected PCMCI-family and
conditional-independence conformance fixtures. Evaluate it directly for
time-series discovery research, its current algorithm set, and its native
visualization workflow.

Antecedent's temporal discovery implementations are useful when discovery must
feed a supported effect, intervention, prepared-analysis, or artifact workflow in
the same engine. External comparisons are fixture-specific: for example,
fixed-label per-regime tests are not parity evidence for unsupervised RPCMCI
regime learning.

### causal-learn

causal-learn provides a broad Python causal-discovery surface. Evaluate it when
discovery itself is the endpoint or when the required discovery algorithm is
outside Antecedent's implemented set.

Graphs can be imported through supported interchange formats, but importing a
graph does not bypass Antecedent's matrix. Its graph class, query, structure
source, inference mode, and validation suite still determine whether the
downstream analysis is supported, not applicable, or refused.

## Current Antecedent boundaries

The following are current product boundaries or explicit matrix refusals:

- no reimplementation of EconML's estimator set (native DML, DRLearner, and honest causal-forest CATE; the EconML adapter emits a set, not a learner);
- no plotting module;
- no R, Julia, or JavaScript bindings;
- no complete PAG-native ID/IDC;
- transport identification is complete only within the experimental-information
  families stated in [transport scope](guides/transport-scope.md); catalog-bound
  search is sound and incomplete, and `NotCertified` is not a
  non-transportability proof;
- for incomplete-class response uncertainty, use the query-specific contracts in
  [causal responses](causal-responses.md);
- no exact DAG pseudo-posterior enumeration beyond six nodes;
- no automatic estimator choice and no prior that can rescue identification.

These statements are not interchangeable:

- **not applicable** means a matrix coordinate does not denote;
- **refused** means the coordinate is meaningful but this release does not
  support it;
- **outside product scope** names a broader capability Antecedent does not aim
  to provide in this release line.

For exact current behavior, use the [support matrix](support-matrix.md). For the
implemented building blocks behind it, use [Capabilities](capabilities.md).
