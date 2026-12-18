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

How a provider's law executes as a mechanism, how obligations are stated, and the methods
of stacking, transport, temporal models and regime rules belong to the specifications that
own them; this record fixes what each requires of a law and what it does to the law. Evidence
ledger overlap, standing and earning belong to ADR 0031, and the form of verification and
measurement assertions to ADR 0042. Reference pins are governed by ADR 0008.

## A predictive law is a role

A predictive law is a role played by existing objects, not a type of its own. The objects
are:

- a mechanism or a composed model evaluated under a regime;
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

## What a law declares

One description serves every producer and consumer. A law that carries it is a **declared
law**, and every producer returns one and every consumer takes one. A declared law has eight
attributes.

| Attribute | Rule |
|-----------|------|
| Form and operations | The form (moments, Gaussian, mixture, table, location-scale, product, draws, set) and the set of operations it declares. For a model-backed law the set includes the operations its model declares (conditional law, intervention law). For a provider law it is the provider's declared capabilities, mapped one to one onto the operation set. The set is data on the declared law, not recomputed from a guess at its form |
| Coordinates | One quantity coordinate per column: variable and role, population, regime, horizon (clock and steps), functional, units, conditioning events and scale or transform. A law has one regime coordinate, whose identity includes the intervention schedule. A joint law over several regimes or populations (cross-world, action worlds) has per-column coordinates. Units never convert implicitly |
| Reading | Observational, interventional or counterfactual, plus a transport record when the law has been carried to another population. A reading can be unstated where the source does not establish one. A requirement for a particular reading needs affirmative provenance. |
| Subject | What the law is about: an outcome, a functional of outcomes (an effect), or a parameter. Subjects do not substitute for each other |
| Basis | What the randomness is a law of: sampling distribution, posterior, predictive (outcome with its disturbance), innovation, bootstrap, empirical, fixed-parameter conditional, plug-in, weighted belief, enumerated scenarios |
| Evidence | The observation identities, from the ledger, that the law was fitted, tuned or conditioned on. A law with undeclared evidence has evidence "undeclared" and every overlap check against it is undecidable |
| Obligations | The obligation records the law rests on, bound to its coordinates (ADR 0022). Carried through every operation and composed by the one composition rule |
| Alignment and standing | The alignment key that says which other draw sets share its rows (an exact form is its own joint law). Standing is per statement and is stated beside each published statement, never on the law |

### Reading, subject and basis

**Reading** says which world the quantity lives in.

| Reading | The law is of | Licenses |
|---------|---------------|----------|
| Observational | outcomes in the regime nature realised, including a status-quo policy as it was run | assessment against realised outcomes; conformal calibration on realised outcomes; forecasting; conditioning on recorded values |
| Interventional(regime) | outcomes under a named intervention or schedule, defined by an identified model, whether or not it was ever realised | a decision input for an action in that regime; assessment only on cases in which the regime was in force |
| Counterfactual(coupling) | outcomes in an alternate world for units whose factual outcomes were recorded, with the disturbance coupling declared | a utility that reads two worlds of one unit (regret, probability of benefit); never a marginal decision |
| Transported (flag) | any of the above carried from a source population to a target by a declared selection diagram | uses of the underlying reading, in the target population only, under the transport obligations |

A set form has an indexed family of readings, one per member.

**Subject and basis** are two ideas, and no single label carries both. Reading is a third and
is carried separately.

| Kind of law | Subject | Basis | Reading |
|-------------|---------|-------|---------|
| Parameter posterior | parameter | posterior | none |
| Causal-functional posterior | functional | posterior | interventional |
| Posterior predictive | outcome | predictive | observational |
| Interventional predictive | outcome | predictive | interventional |
| Sampling distribution of an estimator; bootstrap | the estimand's subject | sampling; bootstrap | that of the estimand |
| Empirical outcome | outcome | empirical | observational |
| Innovation | outcome disturbance | innovation | declared |
| Enumerated scenarios | outcome | enumerated | declared |
| Provider-verified external law | outcome | predictive | provider declaration |
| Fixed-parameter, plug-in, recursive refit, weighted belief | outcome | fixed-parameter conditional, plug-in, predictive over refit, weighted belief | observational unless an intervention is declared |
| Intervened law | outcome | as its source | interventional (scenario, conditional on the accepted bridge) |

The predicate that a decision's outcome input is an outcome law is a predicate on the
declaration: the subject is an outcome, the basis is predictive (it carries the disturbance,
so a parameter posterior is not one), and the reading is interventional in the regime the
action names. The predicate reads no label or string.

### One law, three carriages

The objects that carry a predictive law are three views of one declared law and convert
without loss of what the target form can hold.

The computational representation is `DeclaredLaw` in the stats crate, with
`ResultLaw` for the numerical form and `LawDeclaration` for its scientific meaning. A
producer can also offer an indexed set of laws or a state-indexed family. An operation that
needs a single law states how a member is chosen, a prior supplied, or an initial state
law bound. Model kernels retain their native Gaussian, posterior, temporal and event-path
representations. Their public law projections bind coordinates and dependence. A temporal
projection preserves row pairing and disturbance coupling, and an event-path projection
preserves path weights and names the path functional it evaluates.

| Carriage | Holds | Used for |
|----------|-------|----------|
| Computational: a result law with its declaration | the form with its exact parameters, or the draws | operations, intervals, assessment, reconciliation |
| Wire: the distribution artifact | the draws form only, with per-column coordinates, alignment, weights, support mask and the law identity it came from | export, import, the decision demand when the law arrives from outside |
| Plan: a node of the study plan (Composition) | a reference to a declared law by identity and the operation that produced it; parameters and seeds, not draws | one study identity, replay, selective recalculation |

| Conversion | Rule |
|------------|------|
| Draws law to artifact | Coordinates, weights, alignment, support and evidence are written to the format that carries the full declaration. A missing coordinate is a typed refusal. An older format can express a projection of that declaration, with any loss stated at export. |
| Exact form to artifact | The artifact holds draws of the law, with the law identity and a stream and count. The operations the form declared are recorded as "declared by the source law, not by this table". A consumer that needs a CDF takes the law, not the table |
| Artifact to declared law | A joint artifact becomes a draws law whose alignment key is declared from its alignment identity. Independent marginals become unaligned. Preserve weights and support. If an operation needs supported coordinates only, projection names the selected columns and binds their lineage. Missing evidence is undeclared. The calibration label maps to statement standing at the recorded scope. |
| Plan node to declared law and back | A node is its law's identity plus the lineage that regenerates it; replay recomputes the law and compares identity and content digest |
| Moments to artifact | Refused: moments declare no sample. Supplied by assume: a distributional basis (a declared normal law), carried as an obligation, which gives a Gaussian form |
| Location-scale to artifact | Allowed. A scalar law declaring a quantile samples exactly by the quantile transform of one declared uniform stream; this is derived, not approximated |
| Set (an envelope) to artifact | Refused: a set of laws is not a law. Supplied by assume: select one member, or declare a prior over members; the result is then a mixture under a declared prior and is labelled so |
| Per-case forecast law to declared law | Every family with an order or a finite support has a form. An unordered categorical declares a mass and a sample and no CDF; a finite joint law is a joint table. A law known only by its density, mass and CDF at the realised outcome has no form and is refused as a law; it remains scorable on its own path |

Legacy meaning labels are translated at intake, and in the conversion of earlier chain
formats (The plan), using typed provenance for facets the label omits. A predictive tag
paired with an action's regime label cannot by itself establish the interventional reading.
Where the caller declared that each action reads a quantity from its own intervention regime
(the contract of an action-world chain), that declaration is the affirmative provenance: the
reading is interventional and the declaration is carried as an obligation on every result
that reads it. With no such declaration the reading is unstated, and an interventional
outcome input refuses it with the supply assume. A parameter posterior may have an unstated reading. An unknown
evidence set remains distinct from a declared empty set.

### Set form: an envelope is not a law

A set form is an indexed family of declared laws, one per member of a declared class (graphs of
a discovered equivalence class, interval assumptions, structure candidates). It declares only
the operations that quantify over members: the range of a mean, a bound on a probability,
agreement or disagreement of members. It declares no sample, no CDF and no quantile of the set.

- A class whose members disagree yields a set form. It is never averaged into one law.
- A set collapses to one law when every member is identified and the members' lowered formulas
  or declared parameters are equal. The collapse is derived, recorded in the lineage, and
  carries the obligation that the class contains the true member.
- A set becomes a mixture only under a declared prior over members. The mixture is labelled as
  holding under that prior and carries the prior as an obligation.
- A set is never reported as a point or an interval of one estimate. Where a member is not
  identified, the set is refused as an identified quantity: the unidentified members are named.

## Identity

A law has one draw-independent identity. It is the canonical digest of:

- the declaration of the law, which includes its reading, subject, basis, transport record
  and obligations;
- its quantity coordinates: population, regime, horizon, functional and units, where the
  identity of the regime includes the intervention schedule the law is evaluated under;
- the provider identity and, for an executed provider law, the declaration and receipt
  digests that the provider protocol's identity rule fixes, or the mechanism version for a
  native law;
- the evidence it was fitted on, as ledger identities.

Two laws that differ in reading are two laws.

Draws derive their identity from the law identity, the random stream and the draw count.
Two draw sets of one law differ in stream or count and agree in law identity. A
distribution identity that folds the random stream into the identity of the law is not a
law identity. Sets are order- and repeat-insensitive. Floats enter as their bit patterns
under a format version.

An imported draw view carries a source-law reference when supplied and verified by its
binding. The executable view has its own declaration and content digest. Importing draws
of an exact law does not give the view the source's exact operations. Compare the source,
draw set or view binding that the statement actually names.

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

The operations of the result-law vocabulary and the capability vocabulary of the provider
contract map onto one set. The conditional law and the intervention law are declared by laws
that carry a model (a compiled model, a composed model, a provider conditional law, a
state-space model), never by a marginal form.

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
- For a law on a real-valued support the method is minimum-trace reconciliation, exact for a
  Gaussian base law and sample-based for retained draws. The covariance estimator of the
  base forecast errors is declared and stated on the result. The shrinkage estimator is
  defined at any dimension and is the one used when the rows are few for the dimension;
  an estimator is never replaced by another silently.
- The error rows the estimator uses are held out of the base law's fit, as decided by the
  evidence ledger. Rolling-origin error rows are a derived ledger source whose lineage names
  each origin's training rows and test rows, and overlap is decided per origin against that
  origin's training rows, not against the final fit.
- Counts are reconciled by conditioning by default. The bottom-level joint law is conditioned
  on the upper-level base laws as soft evidence, by weighting retained bottom draws with the
  upper-level mass at their implied aggregates. The output is weighted integer draws that
  satisfy the structure exactly, with the effective sample size and its asymptotic bound
  reported. The premises are that the upper-level forecasts enter as independent evidence
  about the bottom, carried as an obligation, and that the effective sample size is adequate.
  This is the condition operation applied to an aggregate. When every level is computed from
  one path law no reconciliation is needed, because the aggregate is coherent by
  construction.
- Minimum-trace on counts is available only when the analyst declares a normal approximation
  of the counts (obligation: adequate means). The result is a continuous law over the counts,
  labelled approximate, with the declaration carried as an obligation. Applied to count draws
  without it, the real-valued projection breaks the integer support and ignores that the error
  covariance of counts depends on their level; it is valid only for the reconciled means.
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
  reconciliation, MAPIE (Python) for conformal intervals, statsmodels 0.14.4 for the
  nowcast's Kalman smoother, and the R package `sensitivity` for the budget's Shapley
  effects. Reconciliation is compared on reconciled means and covariances, or on reconciled
  draws, under the same structure and covariance estimator. Split and conformalized-quantile
  intervals are compared on interval endpoints over a fixed calibration set. The nowcast is
  compared on filtered means, smoothed means, the target mean and covariance and the
  log-likelihood, and against the hand-derived local level. Shapley effects are compared on
  a fixed design. Each reference's version is fixed in the reference environment's lock.
  The `sensitivity` comparison is not yet executed.

## Methods, premises and references

These six capabilities are specified here. A pinned reference is an oracle. Where none is
named, the hand-value is the check.

### Nowcast

The method is the Kalman filter and smoother of a declared linear-Gaussian state-space model.
A missing value is skipped. A window aggregate, a sum, a mean or an end-of-window value, is
observed at the last period of its window. The result is the Gaussian law of the declared
linear reads of the state given every observation that carried information.

The premises are that the parameters are declared and fixed, that a ragged edge is missing at
random given the observed past, and that the model is the one declared. This route does not
estimate parameters.

The reference is statsmodels 0.14.4 on the same matrices, together with the hand-derived
local-level conditioning. Agreement is numerical. It is not a coverage claim.

### Temporal counterfactuals

The method replays inferred disturbances under a changed intervention. The disturbances are
held fixed, and the overlay is the only difference between the factual path and the alternate
path. For a state-space model the disturbances are the initial state, the state shocks and the
observation noise, and the overlay is a fix, a shift, an input shift or an offset replacement.
A nonlinear step uses the declared coupling. An event path replays the inferred point process
under the changed intervention.

The premise is the coupling. A rank-preserving coupling on a nonlinear mechanism carries that
premise as an obligation. No data test establishes the coupling.

The hand-value is the empty overlay. It reproduces every observed coordinate that carried
information, to rounding. A coordinate the data contradict is not rewritten to the
observation: the replay returns the value the model determines. The same identity is required
of an event path and of a nonlinear step: an unchanged intervention returns the observed path.

### Regime-aware predictive laws

The method forecasts through a discovery proposal. The predictive law is the mixture of the
within-regime laws weighted by the proposal's uncertainty over membership. Where the proposal
is a change point, the mixture is also weighted by the uncertainty over the change location.

The premise is that the regimes are a proposal. A forecast through them does not give them
standing, and a membership or a change location is not treated as known.

The hand-value is two regimes with membership probabilities `p` and `1 - p` and within-regime
means `m1` and `m0`. The predictive mean is `p m1 + (1 - p) m0`. The law that uses only the
modal regime is a different claim.

### Selection-aware stacking

The method treats the component weights as the declared functional of the validation sample.
The stacked law at the fitted weights is the mixture of the components. An interval for a
functional of that mixture resamples the validation rows that chose the weights. The interval
that treats the fitted weights as fixed is a different claim.

The premises are that the validation rows are disjoint from every component's fit, that the
selector is the one declared, and that weights carried into another population remain under
that obligation or are refit where the target has validation rows.

The hand-value is two exchangeable candidates and a selector that keeps the one with the
larger validation mean. The interval that conditions on the chosen candidate is that
candidate's interval. The selection-aware interval also covers which candidate was chosen, and
on this design it is wider.

### Surrogate index

The method extends the trial-level linear surrogate. The regressor is one continuous
surrogate or several surrogates. The response is the long-term outcome. Ordinary least squares
on the validation observations supplies the index, and the index is applied only inside the
range those observations covered. The minimum number of trials and the coefficient of
determination required of the trial-level map still apply when the index is that map.

The premise of standing is validation evidence that shares no observation with the fit. The
ledger's overlap check decides that. The index is not a causal effect unless the surrogate
assumption is carried as an obligation.

The hand-value has two parts. A validation source that shares an observation with the fit
yields no standing. One surrogate and a linear map reduce to the existing trial-level slope.

### Uncertainty budget

The method is the Shapley attribution of the variance of a composed result across the layers
that are present: measurement, mechanism, transport, structure choice and forecast. The
interaction remainder is stated. A layer that contributed no draws has no share.

The premises are that the draws are the aligned draws of the result the budget is reported
with, and that the budget is a value, not an interval and not a coverage claim.

The hand-value is additivity: the shares and the interaction remainder sum to the total
variance within the stated tolerance. The external reference is the R package `sensitivity`
on a fixed design. That comparison is not yet executed, so the hand-value is the check until
it is.
- Calibration claims come only from coverage measurement. A scoped assessment, a coherence
  check or an uncertainty budget is verified as a value and never earns a calibration
  claim.
- Each interval variant owes its own coverage measurement. A variant without a current
  measurement is refused in a release build (ADR 0031).

## Operations

Every operation has a specification declared beside its code, the way each operation states
its claim (ADR 0034). The specification states what the operation requires of each input and
what it does to the output: its form and coordinates, reading, obligations, alignment and the
standing of the statements it yields. The admission check (Composition) and the acceptance
check read it. The operation records of ADR 0029 take their `inputs`, `output`, `premises`
and `obligations` fields from it.

A law enters a plan from a **source**: an estimate from data (a posterior of parameters or of
a functional, a sampling law), a provider, or a declared model. A source declares as an output
does. Estimating from data requires identification of the estimand in the declared structure
(ADR 0021 for temporal structure); the population coordinate is that of the data.

### Requirements and effects

| Operation | Requires of its input | Output form and coordinates | Reading, obligations, alignment, standing |
|-----------|-----------------------|-----------------------------|-------------------------------------------|
| **Transport** | A declared law or model-backed law in a source population; a selection diagram over the model's graph, or over each member of a class, declared by the analyst; every quantity the target reads identified by a sound rule, or carried under an admitted invariance; the target-population evidence each identified formula needs (a mechanism a selection node points into needs target data); target covariates inside the source support; equal units and clock | A mechanism set transports to a mechanism set of the same form; a law transports by reweighting to a weighted draws law, or by re-sampling the transported model. Population becomes the target; regime, horizon, functional, units unchanged. A class whose members differ gives a set form | Reading unchanged, with a transport record (source, target, diagram identity). Obligations: each admitted invariance, no unmodelled selection, positivity, a member prior if one is used. Alignment: derived (reweight) or fresh (re-sample). Evidence: source and the target factors used. Breaks standing: no standing of the source law carries, and statements are `not_measured` at the new coordinate |
| **Condition** (value, aggregate, interval) | A law that declares the conditional law for the evidence given: exact for a Gaussian with evidence on linear functionals, for a finite joint law and for a mixture; otherwise a declared sampler and a declared likelihood of the evidence. The evidence is recorded values (never an assigned or intervened value) of coordinates in the law's own population; an aggregate only through a declared aggregate operator; an indicator of a construct only through a declared measurement model | The conditional law, form kept for exact forms, weighted draws otherwise. Population unchanged; the conditioning events are added to the coordinates; the origin of the horizon moves to the time of the evidence | Reading unchanged: an interventional law conditioned on recorded values of other variables is the interventional law given them. Obligations: measurement model, declared noise variance, missing-at-random where values are missing. The evidence rows join the law's evidence. Alignment: derived. Exact forms stay exact given the model; weighted draws carry an effective sample size and an asymptotic bound |
| **Roll forward** (forecast) | A model-backed law whose model declares dynamics (a state-space model, lagged mechanisms of a temporal graph, an event process); an initial-state law over the lagged state at the origin in the same population, or none, in which case the output is the family indexed by the initial state; a schedule of interventions (possibly empty); the clock. For an interventional reading: the structure identified at each horizon of the schedule (ADR 0021) and intervention values inside the declared domains | An exact Gaussian for a linear-Gaussian model, else draws over horizons `1..H`. Population of the model; regime = the schedule's identity; horizon = clock steps; functional and units from the model | Observational when the schedule is empty; interventional when it is non-empty and identified. Obligations: mechanisms constant over the horizon, the initial-state law, parameter treatment (fixed, plug-in or posterior), model correctness. Alignment: a new draw-index key; draws of two schedules from one stream share rows by construction and are a coupling only if declared, never a counterfactual. Statements are model-conditional |
| **Nowcast** (observation layer) | A state-space model on a latent clock, declared or fitted from ledger evidence; an observation design of declared aggregate rows (flow, mean, stock) aligned to the clock; observations with a missingness pattern; windows past the last observation are incomplete rows | An exact Gaussian law of declared aggregate rows, windows possibly past the edge; population of the model, regime observed, horizon = window set | Observational, subject outcome. Obligations: the ragged edge is missing at random given the observed past (and, for revised series, that preliminary values measure the revised ones), parameters fitted or declared, model correctness. An incomplete row is skipped as an observation, never padded or imputed. It is condition, aggregate and roll forward on one latent model, listed once because the design fixes its coordinate map |
| **Aggregate** | A declared `linear map` (Gaussian, mixture and moments exactly; draws per draw; a table only scalar, with the independent-sum rule under an independence token); for a point process, a counting functional on a declared clock. Inputs of one reading and one population, or populations declared a disjoint and exhaustive partition; equal units for a sum; windows aligned to the clock | The same form. Functional = the operator's identity; horizon = the window set; population = the declared union; units kept for sum, mean and stock | Reading and obligations carried. Alignment kept (a per-draw map keeps the key). Exact statements stay exact, empirical ones stay empirical |
| **Reconcile** | A base law jointly over every level of a declared aggregation structure that declares `linear map` (retained draws, or a Gaussian exactly); the structure as a summing matrix from declared aggregate rows, full column rank under the error covariance; an error-covariance estimator declared, estimated on held-out error rows the ledger shows disjoint from the base law's fit, per origin for rolling-origin rows; one reading and population across levels; for a count support, the count route (Probabilistic hierarchical reconciliation) | A law over all levels that satisfies the structure exactly. Form: the image of the base form (Gaussian to Gaussian, draws to draws); counts to weighted integer draws. Coordinates unchanged. New law identity | Reading unchanged. Obligations: unbiased base forecasts (discharged only by a bias assessment at held-out origins), the covariance estimator. Alignment derived. An assessment of the base law does not carry |
| **Stack, combine** | At least two laws on identical coordinates and identical reading; validation evidence disjoint from every component's fit; a scoring operation every component declares (a density or mass for the log score; a CDF or a sample for the continuous ranked probability score); a declared dependence between the components' fitting evidence | A mixture form where components are Gaussian or tables, otherwise draws from the mixture. Coordinates and reading of the components | Obligations: the union of the components', and, for weights carried to another population, that weights fitted on validation evidence in one population hold in the other. Where validation rows exist in the target the weights are refit there. Evidence: union with the validation rows. The spread includes the selection of weights. Estimates of one estimand pool by inverse-variance or joint-covariance weights; outcome laws never pool that way |
| **Intervene** | A model-backed law whose model declares the intervention law; targets that exist in the model; values inside the declared domains; the quantity identified in the model's graph (per member for a class) | The law under `do(...)`. Regime = the intervention's identity; reading interventional; population and evidence unchanged | Obligations: identification premises of the graph, positivity and domain, modularity of the intervened mechanism. Alignment: new. A bare statistical law (no model) does not declare the intervention law; see the refusal table |
| **Counterfactual** | A model-backed law with exogenous disturbances and a declared coupling (additive residual or rank-preserving), recorded factual values of the same units, an overlay; for a nonlinear mechanism the rank-preservation premise | The law of the alternate world for those units. Regime = (factual, overlay); population = those units | Reading counterfactual. Obligations: the coupling and, for nonlinear mechanisms, rank preservation. The factual and alternate draws share rows; the cross-world joint is usable. No data test supports the coupling |
| **Interval** (conformal) | A fixed predictor taken from the law: a declared mean or quantile, or the mean of retained draws labelled as an empirical predictor (the guarantee needs a predictor fixed without the calibration rows, not the law's true mean); calibration cases that are realised outcomes of the same quantity (population, regime, horizon, functional, units) or are related to the test coordinate by declared weights; calibration rows the ledger shows disjoint from the fit; the premise of the variant declared | An interval statement, not a law: bounds, level, variant, premise, coverage bound, the law identity | The reading of the calibration rows' regime. Obligation: the variant's premise (exchangeability, declared weights with distances, bounded-step sequence). The calibration rows join the evidence. Breaks standing: `not_measured` unless a coverage record at the interval's own coordinate exists. No conditional coverage; multi-horizon intervals are marginal per horizon |
| **Interval** (model-based) | A declared quantile or CDF | The central interval of the law | A statement conditional on the model, labelled so; empirical bracket for a sample-only law; no coverage claim |
| **Assess** | A law declaring the operations the score needs; realised outcomes of the same coordinates under the regime the law names; a fit declaration from the ledger; a dependence design | A scoped assessment record bound to the law identity, population, horizon, quantities and rule. Not a law | Attests the law at that scope only. Gives no interval standing. A law with no fit declaration is unverified |
| **Decide** | Through the demand seam: coordinates that match each action input; for an outcome input a law of subject outcome, predictive basis and the action's regime in interventional reading (counterfactual if the utility reads two worlds of a unit); jointly usable rows when a utility or constraint reads several columns; no masked column; for a set, a declared robust criterion | A decision result. Terminal | All upstream obligations unresolved at the decision are listed with the decision; the result states which of them could change the ranking |
| **Attribute, budget** | Aligned joint draws of the composed result and each present layer as a factor of the plan (measurement, mechanism, transport, structure choice, forecast); for change between populations or regimes, the compared laws | Shapley shares with the stated sum and tolerance; attribution of change | A verified value with no coverage claim. A layer not in the plan has no share |

### Scientific refusals and what supplies the premise

Supply: **D** derive, **T** test, **A** assume (obligation), **E** new evidence, **X** none.

| Operation | Premise that fails, as a refusal | Supply |
|-----------|----------------------------------|--------|
| Transport | A selection node points into a quantity the target reads and no target data on it | E (target data on that mechanism), or A (declared invariance) |
| | Proven non-transportability witness in the declared diagram | E (experiment in the target on the offending variable); no assumption inside the diagram lifts it. A different diagram is a different claim |
| | A member of the class is not identified | A (declared background knowledge that removes the member), E |
| | Target covariate values outside the source support | A (a declared extrapolation form, carried as an obligation), or restriction of the target |
| | Units or clock differ | A (a declared mapping bridge); never implicit |
| Condition | Evidence on a variable the plan intervened on | X (a set value is not an observation) |
| | Evidence from another population | D (transport first) |
| | An indicator offered as the construct | A (a measurement model) |
| | Exact value of an aggregate on a non-Gaussian form with no likelihood | A (a declared noise variance) |
| | Evidence the model cannot produce (impossible evidence) | X |
| Roll forward | No initial-state law: the result is the family of laws indexed by the initial state, not a refusal | D (the stationary law of the transported dynamics, if stable and the process is declared stationary at the origin) or A (a declared initial law) |
| | Interventional reading with no identified temporal structure | A (an accepted structure), E |
| | History shorter than the lag; intervention value outside the declared domain | E, A (an extrapolation form) |
| Nowcast | A window that does not align to the clock | X (declare a window that does); the clock is the coordinate |
| | Ragged edge with no missingness premise | A (missing at random given the past) |
| Aggregate | Sum over mixed units; union of populations not declared a partition | A (declared mapping; declared partition) |
| | A form with no `linear map` | D (sample, then per-draw map; the result is empirical) |
| Reconcile | Structure rank deficient under the covariance | X (the structure is not a structure) |
| | Error rows overlap the fit rows, or overlap is undecidable | E (held-out error rows) |
| | Counts with minimum-trace as the law | D (reconcile by conditioning), A (a declared normal approximation, labelled approximate) |
| | Levels of different readings | X |
| Stack | Coordinates or readings differ; validation overlaps a fit | X; E |
| | Weights from one population used in another | A (carried as an obligation); where validation rows exist in the target, the weights are refit |
| Intervene | The law declares no intervention law (a statistical forecaster) | A (ignorability given the law's conditioning set, with positivity; this derives the intervention law from the conditional law and carries both as obligations) |
| | Not identified in the graph | A (an instrument, a sensitivity bound), E |
| Counterfactual | Coupling not declared | A |
| | Units to abduct are not those of the factual record | X |
| Interval | Calibration and fit overlap, or overlap undecidable | E |
| | Calibration regime differs from the law's regime | A (residual law invariant across the two regimes, an obligation) |
| | Calibration population differs from the test population | A (declared weights with distances; the covariate-shift premise) |
| | Exchangeability not met by the design | A (a declared weighted or adaptive variant) |
| | A calibrated label requested with no coverage record at the coordinate | X (the interval is published `not_measured`) |
| Assess | The law's regime was never realised in the cases | A (a declared equivalence of regimes), E |
| | Fit undeclared | The assessment is published `unverified` |
| Decide | An observational law at an outcome input of an action | A (an intervention law, row Intervene) |
| | A parameter posterior at an outcome input | D (predictive mapping with a declared innovation law) |
| | A family indexed by the initial state | A (a declared state law) |
| | Marginals where the utility needs the joint | A (a declared dependence, ledger shared factors) |
| | A law of another population than the contract's | D (transport) |
| | A cross-world quantity from separate worlds | A (a declared coupling) |
| Attribute | A layer absent from the plan | X (it has no share) |

## Composition

### Closure

Antecedent is a compiler and evidence-aware runtime for causal, predictive and decision science.
Prediction and decision are first-class alongside causal questions: every capability is reached
through the compiler, and the runtime carries evidence standing with each result.

A result that carries a declared law is a valid input wherever a law is required. No producer,
consumer or pair has a private form that another operation cannot read.

A composition of operations is admitted or refused by one check, run before any computation:

1. **Operations.** Every operation the consumer needs is declared by the input, or derivable
   from declared operations by an exact or certified rule (Declared operations).
2. **Reading and coordinates.** The input's causal reading and quantity coordinates are the
   ones the consumer's requirement states, or are related to them by a declared map.
3. **Evidence.** The evidence of the inputs overlaps only where the operation allows, as decided
   by the evidence ledger from observation identities. An overlap the ledger cannot decide is
   not read as absent.
4. **Premises.** Every premise the operation rests on is met, or has a declared way of being
   supplied (below).

The check reads declarations only. It never reads which operation produced an input, and it
never consults a list of supported pairings, producer by consumer. A per-pair entry point, a
per-pair match or a per-pair refusal is a defect. Only science refuses.

### Premises and how they are supplied

Each premise an operation rests on names how it can be supplied:

| Supply | Meaning | Outcome when the premise is missing |
|--------|---------|-------------------------------------|
| derive | An exact or certified rule yields it from what the input declares | The operation runs the rule and records it in the lineage |
| test | A checked diagnostic can discharge it | The operation runs the check, or carries the premise as an unresolved obligation (`check_not_run`) |
| assume | Only the analyst can state it; no data can test it | The study returns an incomplete result that names the assumption (an incomplete contract with explicit obligations, ADR 0022). Once declared it is carried as an obligation record bound to its coordinate, status declared, never discharged by data |
| evidence | Only new observations can supply it | Refusal naming the evidence |
| none | No assumption or evidence in the compiler's vocabulary supplies it | Refusal |

The order of preference is derive, then test, then assume, then evidence. The compiler asks for
an assumption instead of refusing whenever one can supply the premise. A declared assumption is
never silently widened: its obligation is carried to every output that rests on it and
re-bound at each operation by the mapping the operation declares (ADR 0029).

### Two refusal classes

| Class | Meaning | Examples |
|-------|---------|----------|
| scientific | A premise of the operation is missing, an operation is undeclared and cannot be derived, readings or coordinates are incompatible, or evidence overlaps or its overlap is undecidable | no initial-state law offered to a decision; observational law offered to an interventional decision input; calibration rows that were also fitted on; a selection arrow into a quantity with no target data |
| engineering | The composition is well typed and no code path runs it | a law form with no conversion; an operation implemented for one producer only; a refusal of the form "no execution route implements this combination" |

- **A well-typed composition never receives an engineering refusal.** A composition is well
  typed when every operation's requirement is met by the declarations of its inputs, or is
  missing only premises that carry a supply other than none. A well-typed composition with no
  code path is a defect of the compiler, found by the acceptance check (Acceptance).
- Every refusal on a composition path is registered with its class. A scientific refusal names
  the operation, the premise and its supply. An engineering refusal is a registered class so
  that it can be counted and driven to zero; no refusal is unclassified.
- Two conditions are not refusals of a composition and are not classified as either class. A
  **resource** refusal names the budget and the amount needed, and leaves the composition
  undecided (execution budgets, ADR 0011 and the execution context). A **standing** refusal
  concerns records (a unit with no current verification or measurement, ADR 0031) and arises
  only in a release build. The acceptance check runs without either.

### What a result may claim

- Calibration standing attaches to a statement (an interval, a probability, a quantile), never
  to a law, and comes only from a coverage measurement at that statement's own coordinate. A
  composed interval is measured at its composed coordinate. An assessment, a coherence check,
  a budget or a component's record never stands in for it. When no measurement exists the
  statement is published with its premise and the label `not_measured`; the law it describes is
  unaffected.
- A statement that no measurement covers is a different thing from a statement that science
  forbids. The first is labelled. The second is refused.
- A composition never has better standing than its parts.
- Each operation's specification declares what it does to the standing of a statement. It
  **preserves** it (a monotone map of a measured interval), **breaks** it (the statement needs
  a measurement at its new coordinate), or makes it **unmeasurable**.
- Always retain each contributing unit's measurement or its absence, design applicability
  and declared effect. Preservation keeps the source attribution. A break or unmeasurable
  step explains lost applicability. No effect awards a chain a calibration label. Only a
  method's own applicable measurement can establish coverage at its coordinate.
- Return the composed error under ADR 0031 where justified, otherwise a reason. Neither
  outcome changes admission, calibration, obligations or the measurement trail.

- Computation under a declared assumption is a result, with the obligation attached. An
  assumption that is declared is not a premise that is met.

### The plan

A study plan is a graph. A node holds a declared law, a point or an enclosure. An edge is an
operation of the Operations section applied to the nodes it reads. The propagation chain is
extended to be the plan graph; no second graph is introduced, and the chain's compile step,
single decision point for support, retained record, ledger binding, selective recalculation,
shared-factor dependence and typed refusals with a next attempt are the plan's. A prepared
plan exports as one study container (ADR 0002): the plan, its seals, its statements outside
identity, optional node values and source content. A per-family artifact is a node of that
container, held verbatim until its operation runs on the shared path. The composition bundle
folds into the same container once the chain producers are plans; until then its node record
is the container's. No node kind is added per operation pair.

- A node is a declared law (any form, vector valued, per-column coordinates), a point, an
  enclosure or a replicate. An enclosure carries per-draw lower and upper values and is not a
  set-form family: its members are a continuum, so its operations (range of a mean, bound on
  a probability, dominance) are declared for it beside the set form. A replicate holds a
  sub-plan run once per replicate seed on the same executor; the sub-plan's identity enters
  the parent's, and its size is bounded by the execution budgets. A column of draws is the case of a draws law. A stage reads and writes whole
  laws, so the ancestry table counts nodes, not columns of a joint output. An operation
  carries ordered input references, parameters, an RNG derivation where applicable, and
  an output signature. Reading a column is an explicit projection of one node.
- There is one stage kind per operation, plus the derived-quantity and decision-utility kinds
  for per-draw scalar maps. Measurement mapping is condition under a measurement model,
  pooling is combine, and predictive mapping is roll forward with a declared innovation.
- No pairing of stage kind and operator class gates admission. The operator class describes
  the shape of a per-draw map; admission is the requirement check against the operation's
  specification. Resolve ledger authority and overlap to typed facts before calling the
  pure admission predicate.
- The chain reads readings from declarations (reading, subject and basis), not from a
  meaning label.
- A source is a declared law, a provider law, a data estimate or an imported artifact. Each
  carries its evidence; the factor list of the plan is derived from the evidence and the
  declared model, prior and disturbance factors, and is never restated by hand where the
  ledger holds the rows.
- The record retains the specification and seeds of every operation node and the draws only
  of imported sources. Replay regenerates the rest and compares identities and content
  digests.
- Costs are stated over nodes and bytes under the execution context's limits, not as fixed
  constants.
- The chain's point, spread, posterior, predictive, enclosure, interval and
  assumption-envelope readings are statements on a node's output: an interval statement, a
  set form, a predictive law. An interval statement is refused as calibrated without a
  coverage record at the composed coordinate.

**Identity, replay, ledger, recalculation.**

- **One identity.** The plan identity is the digest of its nodes' law identities, operation
  specifications and parameters, ordered input references, and declared obligations. New
  plan identities read no draw values. Support decisions never enter them (ADR 0032).
  A chain is a plan: it has the plan's identity and wire format, and no earlier chain
  identity encoding is kept beside it.
- **One artifact.** A composed study replays from one artifact, with every law identity,
  record binding and lineage step in it. A consumer retains the expected identity
  independently and recomputes; a changed obligation, coordinate or evidence set is a changed
  identity.
- **Ledger authority.** The evidence of each node's law is bound to the ledger. An observation
  source that is withdrawn, superseded or replaced makes exactly the nodes whose evidence
  contains it stale, by dependency.
- **Selective recalculation.** A change to a source, an obligation or an assumption names the
  node it concerns. The nodes that depend on it recompute, in order, and every other node keeps
  its stored value bit for bit. A change to an assumption re-reads the nodes whose obligations
  include it. Fixed-stage receipts and graph nodes use the same dependency walk. Compare
  source revisions and source content for reuse even when the scientific law identity is
  stable. A historical replay can use stored values after their current authority is lost.
- **Units.** The units of a plan are derived by the rule of ADR 0032.

**Earlier chain formats.** The plan's wire format is the only chain format. Two encodings of
one chain are the parallel structure this specification forbids, so the earlier
retained-record, deferred-draft and lowered-program formats are retired (ADR 0002). A reader
refuses a record in an earlier chain format with a typed reason that names the conversion; it
does not translate it at the format boundary, and no encoder projects back to it. Conversion
is a separate, one-way step outside the reader. It maps the record's sources, stages and input
slots to nodes and operations in order, keeps the joint row construction, factor disclosures,
deferred bindings, kernels, arithmetic and RNG order, so the converted plan recomputes the same
values, and the plan takes its own identity. The converted plan has to satisfy the typed
requirements of every operation that reads it.

### Decision as the terminal operation

A decision consumes laws through the demand seam: a source that supplies coordinates, a
receipt, draws on request in bounded slices, and the guard that an outcome input reads an
outcome law. The seam takes a plan output node directly.

- The guard is the outcome-law predicate (What a law declares) on the declaration of the
  column, evaluated per action input against the regime the action names. It is the same in
  every demand source and compares no string.
- Exact forms stream draws in slices of the budgeted size; the source never materialises the
  law.
- Where the output is a set, the decision is evaluated per member and reports whether the
  ranking is the same for every member; a ranking that differs by member is reported as
  undetermined by the class, not resolved by averaging.
- A decision over a family indexed by the initial state requires a state law.

### The compiled study

- Every capability here is reached through the compiled study path. None is a standalone
  routine that bypasses analysis, preparation or study composition.
- The capabilities compose with each other and with the stacked, transported and
  conditioned laws of the specifications that own them. A reconciled, stacked law with a
  conformal interval is one compiled study.
- Each capability is reachable from Python, in Python idiom and not by mirroring the Rust
  API.
- Resource bounds come from the execution context's budgets and memory limit. No capability
  states a fixed maximum on cases, draws, dimensions or levels unless the science
  dictates one.

## Examples

Each line marked **science** is a constraint the science imposes. Nothing here is blocked for
another reason.

### A discovered model on X, temporal observations on Y, transport, forecast, decide

Inputs: a class of graphs for X, a time series of population Y (ledger source `e_Y`), a
declared selection diagram, an action schedule family `pi_1, pi_2`, optionally recent
observations of X, and a decision contract.

1. **Source**, the dynamics in Y: parameters of the mechanisms, posterior, observational.
   Obligations: mechanisms stable and constant over the series. **Science:** the temporal
   estimand is identified per horizon on the unfolded graph; a cycle with no certifying window
   refuses.
2. **Transport**, once per member of the class, with the diagram: a member-indexed family in
   X. **Science:** a mechanism a selection node points into needs X data on it; a member with a
   non-transportability witness is not identified; selection arrows are an assumption, never
   learned from data.
3. **Collapse the family.** Members that agree give one law, with the obligations that the
   formulas are equal and the class contains the truth. Members that differ give a set form, a
   structural envelope with no probability; a mixture needs a declared prior. A member that is
   not identified makes the quantity unidentified for the class, and the refusal names the
   members.
4. **Condition on the initial state of X.** With a recent window of X the state is conditioned
   exactly. With none, a stationary law of the transported dynamics is derived only if the
   dynamics are stable and stationarity at the origin is declared (an obligation). With neither,
   the forecast is the family indexed by the initial state.
5. **Intervene** with `pi_k`, then **roll forward**: interventional, subject outcome, basis
   predictive. **Science:** the reading is interventional because the schedule is applied in the
   model, not conditioned on observed actions, the effect is identified in X's diagram at each
   horizon, and the law is of outcomes with their disturbance. Action values outside the range
   the transported mechanism was estimated over refuse unless an extrapolation form is declared.
6. **Decide** over the schedules. Each action's input is an interventional outcome law in its
   own regime; expected-utility ranking needs only these marginals. Regret and the probability
   of being best read two worlds and need a declared coupling; draws from one stream are not
   one. A family indexed by the initial state needs a state law supplied.

A set is not an estimate. If the class agrees, the user receives a law. If it does not, the
user receives the set of laws and whether the best action is the same in every member; when it
is, the decision is determined although the structure is not.

### Mixed-frequency nowcast, reconciliation, conformal interval, decision under an uncertain state

1. **Nowcast** a weekly flow series and a monthly stock with a ragged edge: a Gaussian law of
   declared aggregate rows. **Science:** windows align to the clock; incomplete rows are
   skipped, never padded.
2. **Reconcile** over a hierarchy declared as aggregate rows, with the error covariance
   estimated on held-out error rows `r_err`. **Science:** `r_err` is disjoint from the fit rows
   `r_fit` in the ledger, or the covariance is optimistic; the structure has full column rank.
3. **Interval**, adaptive or weighted conformal, on the national aggregate, with calibration
   rows `r_cal` disjoint from `r_fit`. **Science:** a time-ordered design does not meet
   exchangeability, so the variant states what it guarantees. The interval is marginal per
   level and per horizon, and coherence of intervals across levels is not claimed. It is
   `not_measured` unless this coordinate was measured.
4. **Decide** on an action whose utility reads the state `S` (the step 2 law, observational)
   and an effect `E_a` (an interventional effect law from another study).
   - The outcome under the action is `f(S, E_a)` only if the action does not move the state;
     that causal premise is the obligation `state_not_affected_by_action`. If the action moves
     the state, the plan needs the state under the intervention, and `S` is not read as an
     interventional input without one of the two.
   - The joint law of `(S, E_a)` is the product only if their evidence is disjoint. If the
     effect study's rows are among `r_fit`, `r_err` or `r_cal`, the independent product is
     refused (`evidence_double_counted`) and the plan needs joint draws that carry the shared
     factor or a declared dependence. An undeclared overlap is never read as independence.
   - If `E_a` depends on the level of `S`, the effect law is conditional on the state and the
     forecast state lies in the support the effect study covered; a scalar effect needs a
     declared or tested constancy over that range.
   - Expected utility reads the law, not the interval. An interval can bound a robust
     criterion, and its guarantee is then only marginal frequency, not a probability that this
     `S` falls in it.

### A Hawkes event forecast

1. **Source:** fit the event process on the complete part of the history. The last reporting
   delay periods are a ragged edge, and padding them biases the forecast down. Either truncate
   at the complete edge and roll the forecast through the delay zone, or condition on the
   reported events through a declared delay law, which needs reporting independent of the
   event path.
2. **Roll forward** to a path law of arrivals. **Science:** stability of the excitation is
   certified inside the stationary domain; weak identification refuses.
3. **Aggregate** per-period counts by type and windows by flow rows: integer count draws,
   coherent with the paths by construction, so statements about them are empirical with exact
   binomial brackets.
4. **Intervene** by adding events (interventional) or removing them (counterfactual).
   **Science:** adding an event is an intervention only if the excitation is causal, with no
   unmodelled common driver of the two types or an excluded shock supplying identification;
   predictive excitation licenses prediction, not the effect of releasing. Removing an event
   needs the branching structure abducted, with the random measure shared between worlds.
5. **Reconcile** counts over type and total. Levels computed from the one path law need no
   reconciliation; levels from different models reconcile by conditioning.
6. **Decide.** Each action reads the interventional count law of its own regime, with parameter
   uncertainty carried through the refit basis.

### A provider law in a composed model, conditioned on an aggregate, transported, assessed in the target

1. **Source:** a verified provider conditional law placed as a mechanism in a composed model
   with a declared linear-Gaussian mechanism. The composed law answers exactly the operations
   every mechanism supports. **Science:** a parent value outside the provider's declared domain
   refuses; it is never extrapolated.
2. **Condition** on an aggregate of Y with a declared noise variance: weighted draws, with the
   effective sample size reported. **Science:** an exact aggregate with no noise is measure
   zero and is refused until a noise variance is declared.
3. **Transport** to a target population. A provider law is a fixed object, so carrying it is
   the analyst's admission of its invariance, carried as an obligation; the provider's own
   description of what is invariant is not an admission. **Science:** target covariates lie
   inside the provider's declared domain; a selection arrow into the provider's variable
   refuses carrying it.
4. **Assess** in the target. The source-population assessment of the provider law is a record of
   another law and population, and the scope check rejects it. A target assessment attests
   predictive adequacy of the transported composed law and does not verify the invariance: a
   failure refutes the joint premise set without locating the failing premise, and a pass does
   not establish it. Held-out is decided by the ledger over the provider's fit rows (undeclared
   makes it `unverified`), the source fit rows, the target refit rows and the rows used in
   step 2.
5. **Interval**, weighted conformal with transport weights. Calibration rows are
   source-population outcomes held out of every fit and the test point is in the target. The
   guarantee holds under covariate shift only: no selection arrow into the outcome mechanism,
   covariates sufficient, and the target covariate support inside the source support. The
   weights are the density ratio, declared with total-variation distances when estimated;
   without distances no gap bound is computed. For an action regime the interval needs the
   declared invariance of the residual law across the two regimes.

### What science forbids

- **Lifted by an assumption.** A decision over an action reads the forecast of an external
  forecaster that declares sample, CDF and quantile and no intervention law. The refusal is
  scientific (operation Decide, premise `intervention_law`, supply assume), because the law is
  observational. Given the forecaster's conditioning set `Z`, an action assignment in the history
  that is unconfounded and positive given `Z` makes the intervention law the forecaster's
  conditional law at the action value. The plan then runs; the result is an interventional law
  with the obligations `ignorability(Z)` and `positivity`, unresolved, listed with every
  decision that rests on it, and discharged by no data.
- **No assumption lifts it.** A composed interval (transport, then forecast, then conformal
  interval) is requested as calibrated with only a scoped assessment of the forecast on record.
  The refusal is of the label (operation Interval, premise `coverage_standing`, supply none):
  standing comes only from a coverage measurement at the interval's own coordinate. The
  interval is published with its premise, its obligations and the label `not_measured`.
- **Lifted by evidence or a different claim.** The transport of an effect where the declared
  diagram contains a non-transportability witness. A second experiment in the target on the
  offending variable lifts it; so does a different diagram, which is a different claim about
  the world.

## Acceptance

The project enforces the composition rule mechanically. The check reads code and data only:
the operation specifications (declared beside each operation), the reason registry, a fixture
set generated from the specifications' domains, and the results of running them. It reads no
prose and makes no verification or measurement claim; it is an engineering check, not a unit
(ADR 0032), and earns no record.

1. **Registry classification.** Every refusal detail in `contract/reason_details.toml` carries
   a class (scientific, engineering, resource, standing). A scientific detail names the
   operation, the premise identifier from that operation's specification, and the supply
   (assume with the obligation id, evidence with its kind, derive with the rule, none). An
   engineering detail has a reviewed use count of zero on any composition path; the count
   gate that already holds exemptions reads the raise sites of the code. A refusal with no
   class fails the registry check.
2. **Generated compositions agree with execution.** The generated compositions are every
   ordered pair of operations and the triples the specifications make reachable: a triple is
   generated only from pairs whose output the specifications admit as the next input. Each
   carries the outcome the specifications predict. The same set is the input of the formal
   replay of compositions against the Lean rule (ADR 0029); it decides no support. Over the generated fixtures (every
   form crossed with each reading, population relation and evidence relation the
   specifications mention), the compiled plan is built and run under a development build with
   a budget that admits the fixtures. The outcome is recorded in the committed generated
   compositions (`contract/composition_acceptance.json`) and compared with it on every run. A
   composition passes when:
   - it is a result, or an incomplete result naming assumptions, or a scientific refusal whose
     premise the specification predicted;
   - the specification's prediction equals the executed outcome (this catches an engineering
     refusal and a composition admitted that the specification forbids);
   - every refusal whose supply is assume, re-run with the assumption declared, is a result
     that carries that obligation;
   - every refusal whose supply is derive is a result;
   - across each link, the coordinates, reading, obligations and standing of the output are
     those the specification declares.
3. **Converted chains run as diagnostic cases.** Each earlier check of a chain, converted to a
   composition of declared laws (ADR 0032), runs through the compiled plan and agrees with the
   outcome the specifications predict. It shows that the admitted shapes it exercises run, and
   earns no record.
4. **Closure of carriage.** Every public facade function whose return or parameter type bears a
   law is a declared law or converts to one by the conversions of One law, three carriages.
   The compiled-path classification already walks public signatures by type; a law-bearing type
   that is neither is `pending`, and release closure allows no `pending` row.
