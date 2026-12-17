# Provider-supplied conditional laws

A provider-supplied conditional law is a Python object that answers questions about one
variable given its parents: its mean, seeded draws, distribution function, quantile function
or log probability. Antecedent does not own the object and cannot inspect it. What it can do
is run the object at probe points and check that the object agrees with its own declaration.
`antecedent.provider_law` declares such a law, verifies it by running it, and records what the
run showed. This page states what a passing verification means, what the result records and
when a law is refused.

Provider laws are separate from [provider callbacks](provider-callbacks.md), which store and
reuse a callback's answers under a declared replay contract. A provider law is verified once
for one exact declaration and request.

A verified law can run as one mechanism of a composed model in the Rust library
(`StudyBuilder::provider_composition`; see [Run a verified law inside a composed
model](#run-a-verified-law-inside-a-composed-model)). Python has the same composition route:
`provider_composition.compose_with_provider_laws` places a verified law beside declared
linear-Gaussian mechanisms and samples, intervenes and queries that model. Verification still
checks a provider and holds the receipt of that check.

## Declare the law

A declaration states what the law is. It is a `ProviderLawDeclaration`:

- `identity` is a `ProviderIdentity`: provider, object, version, snapshot and request. The
  receipt covers this exact request and no other.
- `quantities` names the scientific quantity the law produces (a
  `mechanism_composition.Quantity`).
- `operations` lists the operations the provider answers, among `"mean"`, `"sample"`,
  `"cdf"`, `"quantile"` and `"log_probability"`. Only the listed operations are ever looked up
  on the provider object.
- `parents` and `parent_domains` name the variables the law is conditional on, in the order
  the provider reads them, and the domain over which the law is valid for each. A domain is a
  `Support`: `Support.real()`, `Support.non_negative()`, `Support.binary()`,
  `Support.interval(lower, upper)` or `Support.categorical(levels)`. The default is the whole
  real line.
- `output_support` says where the produced value lies. `integer_valued=True` declares a count
  law within that support, and `atoms` lists the values with positive mass of an otherwise
  continuous law.
- `coupling` is `"none"`, `"additive_residual"` (with `residual_reference`, the parent values
  at which the residual is drawn) or `"rank_preserving"`. A coupling is declared and is never
  inferred from the operations.
- `closed_form_digest` names a closed form (`ClosedForm.linear_gaussian` or
  `ClosedForm.finite_table`) by its digest. The form itself is passed when the law is verified.
- `meaning` and `invariance` state what one draw means and what the provider describes as
  invariant across regimes or populations. They are information; nothing is admitted from them.

`declaration.digest()` is the canonical digest of every declared field. A change to any field is
a different declaration with a different digest.

## Verify the law by running it

The provider is an object with one method for each declared operation. Each method takes a list
of float64 arrays, one per parent in the declared order. `sample` also takes a uint64 array of
seeds; `cdf`, `quantile` and `log_probability` also take a float64 array of values or levels.
Each returns a float64 array with one value per row.

```python
import numpy as np
from antecedent import mechanism_composition as mc
from antecedent import provider_law as pl
from antecedent.execution import Execution

class Normal:
    def mean(self, parents):
        return 0.5 * parents[0]

    def sample(self, parents, seeds):
        # one reproducible standard normal draw per row, from that row's seed
        noise = [np.random.default_rng(int(seed)).standard_normal() for seed in seeds]
        return 0.5 * parents[0] + np.asarray(noise)

declaration = pl.ProviderLawDeclaration(
    identity=pl.ProviderIdentity("my-provider", "y-given-x", "v1", "snapshot-1", "request-1"),
    quantities=(mc.Quantity("Y", units="u", population_id="pop", role="outcome"),),
    operations=("mean", "sample"),
    parents=("X",),
)
law = pl.verify_provider_law(
    declaration,
    Normal(),
    plan=pl.ProbePlan(draws=2048),
    execution=Execution(seed=7),
)
law.trust, law.observation_origin
# ("verified_extension", "library_run")
```

A `ProbePlan` sets how the provider is probed: probe values per parent, draws per sampling
probe, the number of corners of the parent box, the probability levels for the quantile and
distribution function, the standard errors a sampled mean may differ from its declared value,
the tolerance of the exact checks and the range used for an unbounded parent.

**Seed.** The seed of the draws is one rule. An explicit `ProbePlan(seed=...)` wins; with no
plan seed, `execution.seed` is used. The same seed gives the same probes and the same receipt.

**Resources.** The probe buffers are admitted against the memory limit of `execution`
(`Execution(limits=ResourceLimits(memory_bytes=...))`) before they are allocated, and the
declared operations are charged to its work limit. A run the limits do not admit is refused
before the provider is called, as a `CausalResourceError` with `reason_code`
`execution_resource_limit` and `detail` `mechanism_composition.provider_law_resource_refused`.
Cancel the run with the execution's cancellation token.

A declaration that names a closed form is refused without it. Pass the form as
`closed_form=`; the form's digest must be the declared one.

## What a passing verification means

The probes show that the provider agrees with its own declaration at the probe points:

- the quantile function inverts the distribution function;
- the mean agrees with the seeded draws within their standard error;
- a seeded call repeats with the same seeds;
- the outputs lie in the declared support;
- a declared coupling round-trips;
- a declared closed form agrees with the provider;
- a declared log probability has total mass one.

This is coherence, not truth. It says nothing about whether the law is scientifically right.
Trust is `"verified_extension"`: exact-request verification by a library run, never native
support.

## What the result records

A `VerifiedProviderLaw` carries:

| Attribute | What it is |
| --- | --- |
| `declaration` and `declaration_digest` | The declaration the receipt covers and its digest. |
| `receipt_digest` | The digest of the receipt, which includes the probes and the values they observed. |
| `provider_identity` | The provider object, version, snapshot and request the law was verified at. |
| `trust` | `"verified_extension"`. |
| `observation_origin` | Who produced the observed values: `"library_run"` when the library ran the provider. A caller cannot report probe values to stand in for a run. |

### Verify again

`law.reverify(provider, plan=...)` runs the probes again for a re-presented provider, for
example one that was reloaded. The provider is verified afresh against the same declaration,
with the closed form the law was first verified with, and the result is a new
`VerifiedProviderLaw`. Passing `declaration=` with any changed field is refused, because its
digest differs from the law's.

```python
again = law.reverify(Normal(), plan=pl.ProbePlan(draws=2048), execution=Execution(seed=7))
again.declaration_digest == law.declaration_digest
# True
```

## Refusals

Every refusal is an `ExternalRefusal` with `code`, `detail`, and where it applies `offending`,
`expected`, `supplied` and `remedy`.

| Refusal | `code` | `detail` |
| --- | --- | --- |
| A provider that raises, lacks a declared method or returns the wrong shape | `callback_provider_unavailable` | `callback_protocol.provider_failed` |
| A probe that fails; `offending` names the probe and the parent point | `external_verification_failed` | `external_object_verification.failed_probe` |
| A declared closed form that was not presented | `external_verification_failed` | `external_object_verification.missing_probe` |
| A closed form whose digest is not the declared one, or a declaration changed for `reverify` | `external_binding_mismatch` | `provider_transport.identity_mismatch` |
| A malformed declaration or plan | `invalid_argument` | the declaration's own detail |
| A run the execution limits do not admit | `execution_resource_limit` | `mechanism_composition.provider_law_resource_refused` |

## Run a verified law inside a composed model

In the Rust library, `StudyBuilder::provider_composition` composes linear-Gaussian
mechanisms with one or more `VerifiedProviderLaw` values into one executable model. Each law
fills a dynamic mechanism slot and runs the provider under its declaration; every other
variable is a linear-Gaussian slot. A `ProviderCompositionRequest` names the target population
and regime, the linear-Gaussian `mechanisms`, the `provider_laws` (each a `ProviderLawInput`
with the mechanism declaration, the verified law and the provider identity the composition was
made for), the graph edges and the admissions.

A law runs only when its trust is exact-request verification by a library run of its own
declaration, and only for the provider object, version, snapshot and request the composition
names. The plan identity covers the declaration digest and receipt digest of every law, so it
changes when either changes. The parents of a law are read in the order its declaration
states, whatever order the model gathers them in. Every result carries the provider identity,
the digests, the trust and the distribution meaning of each law that ran
(`ProviderLawOrigin`); a result that ran a provider law is never native to the library.

Provider calls are admitted against the execution context: the number of evaluations against
its composition work limit, the buffers against its memory limit, and cancellation is polled
before every call.

### What can be done

- **Sampling.** `sample_in` draws rows from the observational law or under hard
  interventions. The law needs the `sample` operation declared.
- **Interventional mean.** `interventional_mean_in` estimates the mean of an outcome under
  interventions by drawing through the model and returns the Monte Carlo standard error and
  draw count. It needs at least two draws.
- **Conditional.** `conditional_in` evaluates one declared operation of one law (`Mean`, `Cdf`,
  `Quantile` or `LogProbability`) at stated parent values. The parents are named once each, in
  any order; the law reads them in its declared order.
- **Counterfactual.** `counterfactual_in` abduces each mechanism's noise from a factual row
  that names every variable once, then replays it under hard interventions. A provider law
  abduces only through its declared disturbance coupling and the operations that coupling
  needs.
- **Interval.** `interval_in(contrast, level)` returns the central interval of the law of a contrast over weighted arms of hard interventions: the middle `level` of the law under the model, with the median as the point. Where the contrast is one arm of weight one and the law declares its quantile and the arm sets every parent, the bounds are the declared quantiles; otherwise they are the empirical quantiles of rows drawn together under every arm, so the arms' draws are paired. The interval is model-based: it is the spread of the law, assuming each provider law is the law of its quantity, and it represents no estimation uncertainty of the laws' parameters. The simulation error of the quantiles comes from `interval_with_simulation_error_in`.
- **Closed form.** `closed_form(variable)` returns the closed form a law was verified against,
  when its declaration carries one and the verification presented it.

### What is refused, and why

| Request | Refusal detail | Why |
| --- | --- | --- |
| An operation the declaration does not list, under observation or under an intervention | `mechanism_composition.provider_law_operation_undeclared` | Only declared operations are called; no operation is built from another. |
| A counterfactual through a law with coupling `none` | `mechanism_composition.provider_law_coupling_undeclared` | Abduction needs the declared coupling; it is never inferred. |
| A coupling whose output support it cannot hold (an additive residual on a bounded, discrete or integer-valued output) | `mechanism_composition.provider_law_coupling_support_inadmissible` | Raised when the law is verified, before it can be composed. |
| A parent value, argument, produced value or observed value outside the declared domain or support, including a linear mechanism fitted on a domain a law's output can leave | `mechanism_composition.provider_law_region_violated` | A value outside the declared region is not evaluated or passed on. |
| A declared parameter law, a joint or cross-parameter dependence, or shared latent causes beside a provider law | `mechanism_composition.provider_law_input_not_honoured` | An executor answers only its declared operations and takes no such input, so it is refused rather than ignored. |
| An interval for a contrast through a law that declares none of the operations a draw needs (the sample, or the quantile under a rank-preserving coupling) | `mechanism_composition.provider_law_operation_undeclared` | A mean and a variance declare no distribution. Declare the operation, or state the distribution the moments stand on as an assumption by supplying a law that samples it. |
| A closed form for a law whose declaration carries none | `mechanism_composition.provider_law_closed_form_absent` | No form is fitted to a law's draws. |
| Rebuilding the composition from closed forms alone (`into_closed_form_composition`) | `mechanism_composition.provider_law_origin_not_preserved` | A closed-form composition carries no provider, version, snapshot or request identity, so its results would read as native. |
| A run the context's work or memory limit does not fund | `mechanism_composition.provider_law_resource_refused` | Reason code `execution_resource_limit`. |

A request is also refused when a law is not exact-request verified, was verified for another
provider identity, quantity or parents, or when a variable has more than one provider law.

Only linear-Gaussian mechanisms compose beside a provider law, so a finite-table mechanism is
refused as not linear-Gaussian. A law that is executed has no parameters, which is why a
parameter law or a dependence between estimates has nothing to attach to.
