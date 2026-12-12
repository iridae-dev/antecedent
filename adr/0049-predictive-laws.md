# ADR 0049: Predictive laws

A predictive law is a joint distribution over future or unobserved quantities. Every
capability here consumes or produces one, so the rules below fix what a law is, what it may
supply, what a statement about it covers, and how intervals, coherence and variance shares
are attached to it. Without them four mistakes are available and none of them warns:

- an assessment of one law, population or horizon is read as a statement about another;
- an operation a law never supplied is approximated from one it did, and the result is
  presented as the law's;
- an interval is reported without the exchangeability or dependence premise it needs, or its
  calibration is inferred from a score;
- a variance is split by layer with shares that are not additive, or that ignore the
  evidence the layers share.

How a provider's law executes as a mechanism, obligations, stacking weights, transport,
temporal models and regime rules belong to the specifications that own them. Evidence
ledger overlap, standing and earning belong to ADR 0031, and the form of verification and
measurement assertions to ADR 0042. Reference pins are governed by ADR 0008.

## A predictive law is a role

A predictive law is a role played by existing objects, not a type of its own. The objects
are:

- a mechanism or a composed model evaluated under a regime or intervention;
- retained joint draws, the distribution artifact, which pairs rows across coordinates when
  its alignment is joint (independent marginals are not a joint law);
- per-case forecast laws, the finite, closed-form, sample and provider-evaluated laws of a
  predictive assessment.

There is no parallel class hierarchy. A capability here takes the law through the object
that plays the role and reads the same coordinates, regime, horizon, provider identity and
evidence ledger as every other consumer. A law supplied by a callback takes the role
through its provider declaration, which names its identity and its fitting evidence. A
callback bound without a declaration has no identity a record can bind to, so it is
neither assessed nor given an interval.

## Identity

A law has one draw-independent identity. It is the canonical digest of:

- the declaration of the law;
- its quantity coordinates: population, regime or intervention, horizon, functional and
  units;
- the provider identity and, for an executed provider law, the declaration and receipt
  digests that the provider protocol's identity rule fixes, or the mechanism version for a
  native law;
- the intervention it is evaluated under;
- the evidence it was fitted on, as ledger identities.

Draws derive their identity from the law identity, the random stream and the draw count.
Two draw sets of one law differ in stream or count and agree in law identity. A
distribution identity that folds the random stream into the identity of the law is not a
law identity. Sets are order- and repeat-insensitive. Floats enter as their bit patterns
under a format version.

Assessment records, interval records and uncertainty budgets bind to the law identity. A
record bound to a draw set is evidence about that draw set only.

There is one provider identity type across the library: the provider, object, version,
snapshot and exact request identities of the provider contract. Crates that carry a
provider identity use that type, so a law cannot be named by two spellings that compare
unequal. An incomplete identity is refused.

## Declared operations

A law declares the operations it supplies from the external capability set: sample, CDF,
quantile, log probability or density, mean, covariance, conditional law and intervention
law, and the others the provider contract names. An operation not declared is a typed
refusal that names the law and the operation. It is never approximated from another
operation: a CDF is not recovered by counting draws, a density is not smoothed from a
sample, and a quantile is not inverted from a mean and a variance. The consumer states which
operations it needs, and the check compares the two sets before any computation.

A native law declares its operations the same way. A finite or closed-form law supplies
exactly the operations it computes exactly. A sample supplies the operations that are
defined on an empirical distribution and says so, as empirical.

A statement derived from a sample is a distinct kind, an empirical statement, and is never a
declared operation. Each carries a Monte Carlo error bound computed from the sample: for a
probability, an exact binomial interval; for a quantile, a distribution-free bracket of
order statistics whose ranks come from the binomial tails; for a mean, a Monte Carlo
standard error. Weighted or autocorrelated draws use an effective sample size in place of
the count, and the bound is then labelled asymptotic; the bound of independent equally
weighted draws is finite-sample. When the sample is too small to bracket the requested
quantile at the requested confidence, the statement says so and names the smallest size that
would. An empirical statement is labelled empirical wherever it is published, and it never
satisfies a consumer that requires a declared CDF, quantile or density.

An operation obtained from a declared operation by a certified numerical method with a stated
tolerance is that operation, declared with its tolerance, and is not an approximation from
another operation. The quantile of a finite mixture found by bracketing its exact CDF is the
quantile of the mixture, carried as a bracket no wider than the stated tolerance. Inverting a
quantile from a mean and a variance remains forbidden, because no CDF was declared.

Moments alone declare no CDF. A mean and a covariance without a declared distributional
basis supply the mean, the covariance and their exact linear maps, and nothing else. A
Gaussian law declares a CDF, quantile and density only because it names its basis: an exact
conjugate posterior, a declared model law, or an asymptotic sampling distribution. A smoothed
density from a sample remains refused.

## Scoped assessment as evidence

A calibration assessment of a law is an attesting record. It names:

- the law identity;
- the population and horizon;
- the quantities;
- the scoring rule and, for probability-integral-transform uniformity, the dependence
  design.

The scope is checked where the record is consumed. A record for another law, population,
horizon or quantity set is rejected, and a use outside the scope carries no calibration
statement from it. A matching record is not widened to a neighbouring horizon or a
sub-population; the reason is that calibration at one horizon says nothing about another.

The assessment rests on:

- **Proper scores.** The log score and the continuous ranked probability score, in the
  form the law's operations make exact: closed form for a Gaussian law, exact for a finite
  law, the energy form for a sample. A score that needs a density the law did not declare is
  a refusal, not an estimate.
- **Probability-integral-transform uniformity** with a declared dependence design: iid,
  serial with its truncation lag, or clustered. An iid declaration is refused for a temporal
  or clustered design. With no declaration, no standard error or test is reported.
- **Fixed before the cases.** The law is fixed before the cases it is assessed on. The
  cases share no observation with the evidence the law was fitted or tuned on. That is
  decided by the evidence ledger from observation identities, never by a label, and an
  overlap the ledger cannot decide is not read as held out. A law with no fit declaration
  is unverified.

An assessment is evidence about a law. It never substitutes for a coverage measurement of
an interval: a well-scored or uniform-PIT law carries no interval guarantee, and a
diagnostic that is not attesting stays labelled as a diagnostic.

## Conformal intervals

Any law that supplies a point or a quantile prediction can be given a conformal interval.
Each variant is a separate construction with its own premise and its own coverage
measurement.

| Variant | Premise stated on the interval | Guarantee |
|---------|--------------------------------|-----------|
| Split | calibration and test rows are exchangeable | marginal coverage at the stated level, finite sample |
| Rolling or weighted | nonexchangeable rows, with declared weights | marginal coverage up to a gap bounded by the declared weights |
| Adaptive | a dependent sequence, no distributional assumption | long-run coverage frequency over the sequence |
| Conformalized quantiles | as split, from a law's quantile operation | marginal coverage at the stated level |

- Each interval states the exchangeability or dependence premise it rests on. A premise the
  design cannot meet refuses the variant; it is not downgraded to another variant silently.
- The weights of the rolling variant are declared, and the bound on the coverage gap is
  computed from them and reported.
- Conditional coverage is not claimed by any variant.
- The calibration rows share no observation with the rows the law or its weights were
  fitted on. The evidence ledger decides this from observation identities. A declared
  overlap or an undecidable overlap is refused: calibrating on fitting rows makes the
  residuals optimistically small and the interval too narrow without any signal in the
  result.
- Each variant is its own unit. Its coverage is measured by repeated sampling on a known
  truth at its own design, and no other record stands in for it.

Conformal test inversion for synthetic control is a different procedure: it inverts a test
of an effect path under a permutation scheme. It shares a name and nothing else, and neither
record substitutes for the other.

## Probabilistic hierarchical reconciliation

Reconciliation takes the joint law of base forecasts at every level of a declared
aggregation structure and returns a joint law that satisfies the structure.

- The structure is a summing matrix built from declared linear aggregate operators. A
  structure is declared, not inferred from names or from the data.
- The method is sample-based minimum-trace reconciliation. The covariance estimator of the
  base forecast errors is declared and stated on the result. The shrinkage estimator is
  defined at any dimension and is the one used when the rows are few for the dimension;
  an estimator is never replaced by another silently.
- The same linear map is applied to every joint draw. Applying it to marginals, or to
  summaries and then resampling, breaks the dependence the reconciliation exists to keep.
- Reconciled draws are checked for coherence with the structure: every aggregate equals the
  operator applied to its parts within a stated numerical tolerance. A draw set that fails
  is refused.
- The reconciliation is part of the result's lineage: the structure, the covariance
  estimator, the map and the identity of the base law. The reconciled law has its own law
  identity, and an assessment of the base law does not carry over to it.
- The premise is unbiased base forecasts. It is stated on the result and not repaired by
  the method.

## Uncertainty budget

A composed result reports the share of its variance contributed by each layer: measurement,
mechanism, transport, structure choice and forecast.

- Shares are Shapley effects computed on the aligned joint draws the composition already
  produces. Layers share evidence, so they are dependent, and first-order variance shares
  are not additive under dependence. The Shapley effect is additive by construction.
- The shares sum to the total variance within a stated tolerance, and the sum, the total
  and the tolerance are reported.
- The draws are those of the composed result. A study that asks for a budget retains the
  aligned draws the budget needs, so the budget describes the result it is reported with
  and never a rerun under a different composition.
- A budget is a verified value, not an interval. It carries no coverage claim, and a share
  is not given a confidence statement.
- A layer not present in the composition has no share. A share is never apportioned to a
  layer that contributed no draws.

## Verification and measurement

- Each capability is verified against a pinned external reference where one exists, and
  against hand-derived values otherwise (ADR 0042). A pin follows ADR 0008: it is an
  oracle only, an executed reference with stored outputs, and never a source to translate.
  A permissively licensed reference is preferred.
- The pinned references are `hierarchicalforecast` (Python) for minimum-trace
  reconciliation, MAPIE (Python) for conformal intervals, and the R package `sensitivity`
  for the budget's Shapley effects. Reconciliation is compared on reconciled means and
  covariances, or on reconciled draws, under the same structure and covariance estimator.
  Split and conformalized-quantile intervals are compared on interval endpoints over a fixed
  calibration set. Shapley effects are compared on a fixed design. Each reference's version
  is fixed in the reference environment's lock.
- Calibration claims come only from coverage measurement. A scoped assessment, a coherence
  check or an uncertainty budget is verified as a value and never earns a calibration
  claim.
- Each interval variant owes its own coverage measurement. A variant without a current
  measurement is refused in a release build (ADR 0031).

## Composition

- Every capability here is reached through the compiled study path. None is a standalone
  routine that bypasses analysis, preparation or study composition.
- The capabilities compose with each other and with the stacked, transported and
  conditioned laws of the specifications that own them. A reconciled, stacked law with a
  conformal interval is one compiled study.
- A composed study replays from one artifact, with every law identity, record binding and
  lineage step in it.
- Each capability is reachable from Python, in Python idiom and not by mirroring the Rust
  API.
- Resource bounds come from the execution context's budgets and memory limit. No capability
  states a fixed maximum on cases, draws, dimensions or levels unless the science
  dictates one.
