# ADR 0031: Evidence records, standing and earning

A supported unit rests on two kinds of evidence, both bound to the code they depend on and
both flagged under the same condition: a dependency changed, and someone must decide
whether to re-earn the record or carry it forward.

- **Verification** shows that the unit computes what it claims: an executed check against
  known truth, an analytic or enumerated value, or an external reference.
- **Measurement** measures how a published output performs on synthetic data. For
  interval outputs this includes empirical coverage.

Records, schemas, tools and suites use those two names.

## One record per executable unit

- Derive units from executable operations and admitted shapes (ADR 0032). A matrix
  cell, graphless row or program family can expose several units. Its existence creates
  no record for the combination. Independent verification belongs to the method, with
  evidence of handling for the applicable shapes.
- The unit index (`assurance/unit_index.json`, generated) holds one entry per unit:
  - `claim`: the statement of what it publishes, composed from operation statements (ADR
    0034);
  - `verification`: the verification records that back it;
  - `measurement`: the synthetic performance records for its published outputs, including
    interval coverage when applicable;
  - `state`: current or flagged, over both halves.
- A record is stored once and referenced by every unit it backs.
- Support is derived from verification alone. Measurement is an annotation: no function
  that decides support reads it.

## Links come from execution

- Each contributing operation identifies its unit. A composed result retains all
  occurrences. A missing required unit identity cannot be replaced by a plan id.
- A verification test or measurement probe run with the evidence trace records the unit
  ids it executed. Current verification standing uses the exact Nix record's publication
  receipt. The generated `assurance/evidence_links.json` preserves structural,
  measurement and historical observations.
- A test backs the unit outputs it checks independently. Receiving a composed result
  establishes reachability only for its contributors. A final assertion alone cannot
  confer credit on each intermediate unit.
- A test that executes several units without being handed their results names the ones it
  asserts about with `evidence_unit!`. That declaration is the only hand-written link, and
  it sits next to the assertion.
- A unit that publishes no result has no result to carry its id: the exact current record
  of a check its claim cites, run below the facade, is the execution that backs it. A unit
  that publishes a result is backed only by a test handed that result or declaring it with
  `evidence_unit!`.
- Product workers carry the name of the thread that spawned them, so their work is traced
  to the calling test.
- Every unit that publishes a scientific output owes synthetic performance evidence. A
  point estimate or a decision is scored against known truth, and only interval publishers
  owe interval coverage. Refusing before producing a result creates no performance claim.
- A trace receipt binds its target, build inputs and the tests that completed. Attribution
  smoke runs use a fixed structural routing profile. Only the verification and measurement
  ledgers can establish current standing.
- The pinned Rust earning build admits structural candidates so that an exact numerical
  assertion can run before the unit earns its first record. Admission in that build gives
  no evidence credit, and public builds read earned standing from the snapshot.

## Closure

- Every reachable unit has an entry. Its public support requires a current verification
  record credited to that exact unit. The release gate reports missing or stale evidence.
- Every verification record is credited to a unit or to a tested operation. An
  operation-only record is current and its exact receipt selects the Rust item named by the
  operation record. Unit support still requires a current record that witnesses that unit.
- A coverage record whose test ran under trace, executed no supported unit and declared
  none is listed as unadmitted with the units its test refused.
- A unit that states it measured nothing while a measurement record references it fails.
- A matrix unit's measurement reason is derived from its interval declaration and linked
  coverage records, never declared on the claim.
- The gates check record currency and closure only. The checks a unit's claim must satisfy
  belong to verification and are applied when a record is earned.

## Missing measurement refuses, a measurement never does

A published output that owes a measurement (coverage for an interval, scoring against known
truth for a point estimate or a decision) is refused in a release build when its unit has
no current measurement record, whether missing or flagged. A development build runs it and
reports that a release build would refuse it, and why.

What a current record says never refuses. A use outside the measured range, or a result
measured below nominal, is reported on the result as an annotation. Support is still decided
by verification alone. Measurement standing is generated into the build with the rest of a
unit's standing, so the run-time check reads a constant and never looks a record up.

## What a record binds

A record binds the inputs its executed code depends on, as the current policy
(`compiler-items-v3`) reads them. Every new earn and every manifest written when a record is
carried is bound under it. A manifest of an earlier policy is read by the rules it was written
with until `evidence_rebind.py --write` ports it: the script rewrites only the entries these
rules change (scope rows of files that invoke a const-only macro, guards, `Cargo.toml`) from
the commit its Nix build used, and copies every other entry unchanged. Porting rewrites
manifests only: records, fingerprints and Nix builds are unchanged, and the old digest of an
entry it rewrites must be reproduced from the commit's bytes first. `--dry-run` reports the
records the tree flags before and after without writing.

- **Items.** The selected items of a file are bound by their normalized text. A module's
  scope row lists what decides how the names the record used resolve: matching items and
  imports, glob imports and item macros, with traits where a method is resolved.
- **Inert macros.** An item macro whose `macro_rules!` definitions under the guard
  directories are all const-only (every arm expands to `const _` items holding no item
  keyword and no macro call) defines no name and adds no impl. Its invocations are not part of
  the scope row, and its definition is bound by the macro guard, so a changed, added or
  shadowing definition still flags. The entry lists them in `inert`. A path through another
  crate is never inert.
- **Guard.** The resolution guard reads the Rust files the record's binary compiles. The
  top-level files of a crate's `tests/`, `benches/` and `examples/` are separate binaries and
  are read only for the record's own test target (`own_target`; `None` for library tests),
  plus any file a kept file names (`#[path]`, `include!`, `mod`). A guard keeps no row for an
  item the record binds whole. A guard without `own_target` reads every file and keeps every row.
- **Manifests.** A `Cargo.toml` is a `build_recipe` of form `cargo-manifest`: `raw` is its
  bytes and `digest` is its projection as the build of one executable reads it. The
  projection drops comments, `[lints]`, package metadata, workspace membership, the versions of
  path dependencies, other targets' declarations, and the development dependencies of a
  package whose tests are not built. The package version is kept only when a bound text reads
  `CARGO_PKG_*`. A manifest a bound text reads as data keeps its bytes. A feature of a
  workspace seam crate (`test-util`) is dropped from dependency specs when it only switches
  items on (no `not(...)`, `cfg!`, `cfg_attr` or build-script read of it anywhere in the crate,
  and no bound text names it).
- **Currency.** A record flagged under the current policy was flagged under the one it was
  ported from, except for an edit to the definition of an inert macro, which the guard now
  binds; the other rules only drop inputs that cannot change what the record ran.

## Carrying a record forward

A flagged record is cleared by the cheapest sufficient step:

1. **Output equivalence.** The flagged test or probe re-runs and its output digest equals the
   earned one. The record is rebound with no judgment.
2. **Judgment.** A justification records a written review of the inputs that changed.
3. **Re-earn.**

A carry is one span, for verification and measurement alike. A record holds its earn (commit,
fingerprint or manifest, `passed`, `output_digest`) and at most one `carry`: `from` is the earn
commit and fingerprint, `to` is the commit and fingerprint or manifest the record is claimed
current at, with `kind` (`output_equivalent` or `judgment`), `reason`, `author` and, for a
judgment, `input_scope` and `covers`. There is never a chain of carries:

- A new carry replaces the span's end. It never appends a link.
- A judgment covers the whole of earn to target. The tooling computes the inputs that changed
  over the record's own manifest, with the manifest checker, never only the change since the
  last carry, and records them as `covers` so the span can be reviewed.
- Output equivalence is proven against the earned digest, so a rerun that reproduces it moves
  the span's end and keeps the original earn as its start.
- A chain of earlier carries is converted by dropping its middle: the record keeps its earn and
  one span runs from the earn to the chain's last end, with the last link's kind and every
  link's reason kept, oldest first, in the span's reason. The conversion makes nothing owed.
- A measurement's output equivalence is its probe attestation, which replays the earned digest.
  A measurement judgment is one span in the judgment ledger, anchored to the measurement
  receipt and any bounded probe receipt, and replaced by the next judgment.
- Status reports carried records by span kind and lists those a judgment carries.

- A verification judgment binds the prior receipt, the assertion declaration and the
  receipt's current dependency projection. Rust item and resolution bindings use the same
  digests as receipt currency checks. An opaque input keeps its whole-file or tree
  binding. Derived admission and standing tables are assurance outputs and are excluded
  from both checks.
- The compiler route inventory supplies default estimators. For an exact verification
  receipt, only its observed matrix coordinates and the parent coordinates of observed
  constructions bind rows in that inventory. Receipts without publication observations keep
  the whole-file binding.
- A written structural trace review binds the original passing receipt digest, its source
  key and the exact current source key for the same target. It explains why the input
  changes leave the observed routes and unit ownership intact. The original observation and
  its recorded build inputs stay in the generated trace. Verification and measurement
  standing continue to use their own ledgers and currency checks.
- A widening of a claim is never a carry: it needs new evidence.

## Coverage decisions of a measurement

A coverage measurement scores a published interval by Monte Carlo and decides compatibility
with its nominal level by an exact binomial tail. The family of hypotheses is the source roster:
every gate group, three grid points, and at most 256 source-possible cells per group and point.
A protocol (`suite_coverage_fwer.v2`) fixes the looks, the replicate counts at which a cell is
tested, and each look's weight before any outcome. Each look tests a cell at
`alpha * weight / cells` with `alpha = 0.05`.

| Look (replicates) | Weight | Cutoff |
| ---: | ---: | --- |
| 400 | 0.5 | `alpha * 0.5 / cells` |
| 1000 | 0.125 | `alpha * 0.125 / cells` |
| 2000 | 0.25 | `alpha * 0.25 / cells` |
| 20000 | 0.125 | `alpha * 0.125 / cells` |

The weights sum to 1. A cell tested at every look spends at most `alpha * (sum of its weights) /
cells = alpha / cells` and the whole family at most `alpha` by Boole's inequality. An exact binomial
test is conservative under discreteness, so a cell's spend is bounded above by its cutoff at
each look. The retained protocol `suite_coverage_fwer.v1` has looks 400, 2000 and 20000 with
weights 0.5, 0.25 and 0.25; the 1000 look takes its weight from the 20000 reserve and the 400
and 2000 cutoffs are the same in both. A family manifest names its protocol. A record, a ledger
row and a family digest are validated under the protocol they name, so evidence earned under the
retained protocol stays valid and new evidence is earned under the current one.

A job runs its group at 400 replicates. A cell more than two points from its nominal level (below it
only, for a one-sided role) asks for a recheck instead of a verdict. The recheck extends the same
job to the next registered look, computing only the replicates the previous look did not, and
repeats the rule there: a job no longer asking is decided at that look (a pass at 1000
replicates is a pass with the precision of 1000 replicates), and a job still asking extends to
2000 and is decided there. The raw decision of every look stays in the evidence. A group that
pools across its replicates cannot be extended, and a record that states its own attempt
requirement (2000 attempted panels) cannot be decided earlier, so both recheck directly at 2000.
The coverage band and the precision floor and ceiling of the harness are unchanged: at 1000
replicates and above a run without a family decision applies the floor and ceiling at that count,
and a run under a family decision applies the exact decision of that look.

### Slots that run once, and slots added to the roster

A published slot keeps its index, owner and hypothesis forever; each slot owns the cells of
all three grid points whether it runs as a grid or once. A slot may change from a grid to
a single run only when its test compares exact values at one fixed law, so that the
tiled sizes repeat the same data and the size looks test nothing. Dropping those looks
adds no risk: the slot's cells and weights stay in the family, so the spend is unchanged,
and the slot is reviewed by name with its reason. The change is one way: a once slot never
returns to a grid. Five slots changed this way when the family took the registered-look
protocol:

- the reliability fixture (one fixed ranking law, compared once with the pinned reliability
  figures, whose tiled sizes repeat the same frequencies) and the decision-interval fixture
  (compared once at the base sample size, the other sizes being checked in the test);
- the vector treatment, categorical treatment and categorical monotonicity studies, each a
  deterministic comparison of returned values scored once at the base sample size, the other
  sizes being checked in the test.

Seven slots were appended to the roster for the fixtures merged with the mechanism-revision
and discovery work, taking the roster from 2718 to 2725 slots. Appending only adds
hypotheses, and each new slot brings its cells into the family at the protocol's weights, so
no published slot changes. Four run once because they compare exact or hand-computed
values at a fixed law (the revision proposals of a planted structure change against the hand
set, the interventional stack against the planted optimal action, the stacked point against
the closed-form weight and the pooled point against the hand shrinkage). Three keep the grid because
their outcome depends on the sample size and none was reviewed to run once (the stacked
contrast interval's coverage of the true contrast, and the scoped search's recovery of the
planted class and its hand-counted work).

## Measurement of composed statements

Coverage does not compose, and chains of operations are not units (ADR 0032), so a composed
statement has no record of its own. A result instead returns what the records of the
operations it ran say. Each operation is a unit with its own independent measurement record,
earned in advance on synthetic data with known truth and repeatable. Where those records
permit, a bound on the error of the composed statement follows from them by arithmetic on
record values and on diagnostics the run itself produced. Nothing is simulated on the user's
machine, nothing is computed on demand from data, and composing creates no record.

### What measurement is

A measurement record is a calibration record of a method: how the machinery that produces a
kind of statement performed on synthetic data with known truth, at a stated design. It is not
a measurement of the user's scientific quantity, and it is not the uncertainty of the answer.

- Admission and verification decide whether a computation is legitimate and independently
  verified. They enforce, and no measurement record makes an inadmissible composition valid.
- Execution states what the evidence establishes about the question, with its uncertainty and
  its assumptions. A composed query composes that uncertainty whether or not any record
  describes the composition.
- Measurement says how the method performed under controlled conditions and whether this
  computation lies inside those conditions. That a unit has a current record is required of
  the unit (Missing measurement refuses, a measurement never does). What a record says never
  refuses, widens, narrows or relabels an answer: it informs how the answer is read and which
  admissible method is chosen.

The trail below is these records, attached to the operations a plan runs. The composed error
is a further reading of them where records of the needed kind exist. A record that shows a
method performing below its claim inside its design is a finding against the method.

### What a result returns

In order of importance:

1. **The trail.** For every operation the plan ran, the operation's own measurement record: its
   unit, the operation at the input shape (ADR 0032). Each entry states:
   - the record, or that no current record exists at that input shape;
   - what the record measured and at what design: the total-variation own error `eps` with its
     exceedance `delta` and confidence `gamma`, or a coverage or calibration score at fixed
     levels exactly as that record states it, and the range of every observable the assay
     varied;
   - whether the run was inside the design, and which observable put it outside;
   - how the step treats incoming error: **exact** (it adds none and passes the incoming error
     unchanged), **non-expansive** (factor at most 1, adding its own `eps`), **amplifying** by a
     stated factor with the run-time quantities it was evaluated at, or **reset** (a conformal
     interval, below);
   - the running bound after the step, where the rule gives one.

   The trail is returned for every composition and needs no rule beyond the records
   themselves. A fixed-level coverage record appears in it as it is.
2. **The composed error.** A bound on the total variation distance between the law the plan
   computed and the ideal law (What the composed error means), the bound on the published
   statement that follows from it (From a carried bound to a statement), and its two
   confidences; or the reason none is returned (When a composed error is not returned).
3. **The conformal reset.** A terminal conformal interval takes its variant's own coverage
   record under its premise, whatever came before it. The error carried from upstream is shown
   in the trail and is not added.

The obligations of the plan are listed separately. A reason for the composed error is not a
refusal of the study: the result stands with its trail and its label.

### The trail before execution

A prepared study and a plan return the trail of the operations they will run, in the same form
a result returns it. A record is read by unit and takes nothing from a run, so the trail exists
before any of the user's data is processed.

- Known when prepared: the operations and their units, each record and what it measured,
  whether it is current, and membership in its design for every declared observable (sample
  size, dimension, horizon, level, input form).
- Known only from the run: membership for realised observables (effective sample size, evidence
  probability, weights), the factor of an amplifying step, and a composed error that depends on
  either. The prepared trail marks each of these as determined at run, and the result's trail
  fills them in. The two never disagree on an entry both state.

### What the work consists of

1. Every contributing operation carries its existing measurement record.
2. Each entry says whether the operation ran inside its measured design.
3. Records and their limits pass through composition unchanged.
4. Nothing states or implies that operations calibrated one by one make a composition
   calibrated.
5. Further error diagnostics are computed where existing evidence supports them.

The fifth is an addition where it is available. It is not a condition any operation must meet.

### What the composed error means

- A statement is the probability a law gives an event (a half-line, or an interval, of one
  real functional of the coordinates), the expectation of a bounded function of the law (a
  utility), or the ranking of actions by expected utility, published with a nominal level
  where it has one.
- The **ideal law** of a step is the law the plan defines when every source law is the true one
  and every operation is exact. It is the output of the plan's own operations at true
  parameters, and it is not nature's law: a stacked law is ideal at the population weights, a
  reconciled law at the population error covariance, and a base law that is incoherent by
  design is incoherent in the ideal plan too.
- The **statement error** is the absolute difference between the value the computed law gives a
  statement and the value the ideal law gives it.
- The **composed error** is an upper bound on the total variation distance of the computed law
  from the ideal law (The distance). A bound on the statement the last operation publishes
  follows from it, so it bounds every statement of the kinds listed under From a carried bound
  to a statement at once.
- The own error of an operation that changes an incoherent law is the distance between what
  the realised operation and the ideal operation make of the ideal input law. For reconcile the
  ideal input is the ideal base law, which is incoherent, so the error is the distance between
  the projection with the estimated covariance and the projection with the population
  covariance, and it is not zero. A projection fixes a coherent law, so a coherent input would
  give zero for any estimator, but a coherent input is not the input of a reconcile step. That
  the reconciled law is nearer nature than the base law is a question of skill, which the
  composed error does not answer.
- It is the error of the machinery under met premises. Obligations and assumptions are carried
  beside it (ADR 0022, ADR 0049) and are never folded into it: a result whose obligation is
  false has no valid error statement, and a bound is never widened or narrowed by one.
- It is not calibration standing. The label of a statement is decided as before; the bound is
  returned next to it.

### The distance

One distance between laws is carried: total variation, `TV(P, Q) = sup_A abs(P(A) - Q(A))`
over measurable events [Levin, Peres and Wilmer, Section 4.1; Polyanskiy and Wu, equation
7.3 and Theorem 7.7(a)]. It is a metric [Levin, Peres and Wilmer, Remark 4.4 (finite spaces);
Polyanskiy and Wu, Section 7.1]. The rule uses four facts, each cited:

- **Non-expansion.** For a Markov kernel `K`, `TV(PK, QK) <= TV(P, Q)`. A measurable map is the
  kernel of point masses. [Polyanskiy and Wu, Theorem 7.4, for every f-divergence on general
  spaces, with total variation the f-divergence of `f(x) = abs(x - 1) / 2`; Levin, Peres and
  Wilmer, Exercise 4.2, for finite spaces.]
- **Events and bounded functions.** `abs(P(A) - Q(A)) <= TV(P, Q)`, and for a function `u` of
  range `osc(u)`, `abs(E_P u - E_Q u) <= osc(u) * TV(P, Q)`. [Gibbs and Su; Polyanskiy and Wu,
  Theorem 7.7(a); Levin, Peres and Wilmer, Proposition 4.5.] The sources bound the difference
  for functions with `abs(f) <= 1` by `2 TV`; the function `u - c`, with `c` the midpoint of
  the range of `u`, is bounded by `osc(u) / 2` and has the same difference of expectations.
- **Joint convexity.** `TV(sum_k a_k P_k, sum_k a_k Q_k) <= sum_k a_k TV(P_k, Q_k)` for weights
  `a_k`. [Polyanskiy and Wu, Theorem 7.5(b).]
- **The triangle inequality.** [Levin, Peres and Wilmer, Remark 4.4; Polyanskiy and Wu,
  Section 7.1.]

An assay scores the distance between the output of an operation and the exactly known ideal
output. Where the forms allow, the distance is computed from its definition: the sum
`1/2 * sum_x abs(p(x) - q(x))` for finite laws [Levin, Peres and Wilmer, Proposition 4.2], and
the quadrature of `1/2 * integral abs(p - q)` for densities [Polyanskiy and Wu, equation 7.3].
A record covers every law of its form only where the distribution of the distance is the
same for every law of the form inside the design, by an invariance the operation's
specification states: the distance of a Gaussian fitted by maximum likelihood to the truth,
for example, does not move under an affine change of coordinates. Otherwise the parameters
of the input law that move the distance are observables of the design, and a run is inside
the design only where its input law's values of them are in range. A record is never stated
over a finite set of levels.

**Which laws have a total-variation record.**

| Law the step computes | `TV` between the computed and the ideal law | Record |
|-----------------------|---------------------------------------------|--------|
| An exact form: a Gaussian, a mixture of Gaussians, a table or another finite law | below 1 where the two laws dominate each other (two nondegenerate Gaussians on the same space or subspace, mixtures with the same components' supports, finite laws on the same set) | per operation, at each admitted input shape |
| Draws of a law on a finite set, against an ideal law on that set | `1/2 * sum_x abs(p_hat(x) - p(x))`, below 1 | per operation, with the size of the set in the design |
| Draws, or weighted draws, of a law with a density, against an ideal law with a density; laws on different supports (different subspaces) | `1`: the laws are mutually singular | none |
| A set form, or a family indexed by an unspecified state | no law | none |

A sampled law against a continuous truth has no total-variation record. A chain through one
returns its trail, which names the operation and its form, and no composed error, unless the
chain ends in a conformal interval, which takes its own record. A chain whose every step
computes an exact form or a finite law returns a composed error for the statements below.
No further route through a sampled law is part of the rule.

- A record at fixed levels (a coverage or calibration score of published statements) is a
  statement record. It bounds the error of the statements at its levels, and it describes no
  distance between laws. It stands in the trail as it is, and it is no total-variation record
  for the operation that carries it.
- Calibration of a probability integral transform, and coverage averaged over replications, are
  statements of that kind. A forecaster that is calibrated in that sense can differ from the
  true law [Gneiting, Balabdaoui and Raftery], so such a record never carries an error through
  a further operation.

### What a record contains

A record is per operation at each input shape its specification admits (ADR 0032). It holds:

- the **own error** `eps`: the total variation distance between the output the operation
  produces from the ideal input law and the ideal output law, bounded at an exceedance `delta`
  and a confidence `gamma`. Each replicate of the assay draws its own data, so for an
  operation that fits parameters `eps` includes the estimation error at the designed sample
  sizes. It is the order statistic of the replicate distances whose binomial tail makes
  `P(distance > eps) <= delta` hold with confidence `gamma` [Clopper and Pearson]. The assay
  plants a truth whose output law is known exactly, and scores the distance of The distance by
  its formula. An operation that is exact by form has `eps = 0`, which its specification
  states. Where the output is draws of a law on a finite set, `eps` is a declared function of
  the draw count and the size of the set, and the assay confirms the function bounds the
  measured distance across the design. A form with no total-variation record (The distance)
  has no record of this kind;
- the **transfer factor** `kappa` by which the operation scales the error of its input law: `1`
  for every map and every Markov kernel, and for conditioning a function of the run-time
  quantities stated under The composition rule;
- the **design**: the ranges of every observable the assay varied (sample size, dimension,
  horizon, draw count, size of the finite set, evidence probability, input form, weights) and
  the class of input laws. A run is inside the design when each observable of the run is in its
  range. Assumptions about the generating process are not observable and are carried as
  obligations.

A record is a measurement record in the sense of this ADR: it binds the operation's own code,
is flagged and carried like any other, and its assay scores the claim at its design (ADR 0042).
An operation that publishes only a verified value (assessment, attribution, budget) has no
error record and makes no error claim.

### The composition rule

Let `E_j` bound the total variation distance between the computed and the ideal law after step
`j`, with `E_0 = 0`. Then

    E_j <= kappa_j * E_(j-1) + eps_j

where `eps_j` is the record's own error at the ideal input and `kappa_j` is the transfer factor
of the realised operation. The bound combines two cited facts. The triangle inequality splits
the distance between the realised step applied to the computed law and the ideal step applied
to the ideal law into the distance between the realised step applied to the two laws, at most
`kappa_j * E_(j-1)`, and the distance between the realised step and the ideal step applied to
the ideal law, which is the record's `eps_j`. For a map and for every Markov kernel the first
distance is at most `E_(j-1)` by non-expansion (The distance), so `kappa_j = 1`: it needs
neither the ideal law nor the law the run computed. For conditioning the factor is below.

An operation that forms the product of several input laws sums the bounds of its inputs:
`TV(P_1 x P_2, Q_1 x Q_2) <= TV(P_1 x P_2, Q_1 x P_2) + TV(Q_1 x P_2, Q_1 x Q_2)`, and each term
is at most the distance of its differing factor by non-expansion for the kernel that appends an
independent law. The inequality needs the product form of the computed and of the ideal law,
not independence of the inputs' evidence: inputs fitted on shared data keep the bound, and
their confidences combine by Boole's inequality. A joint law read as a joint is one input with
its own bound.

| Operation | Own error `eps` | Factor `kappa` | Treatment in the trail |
|-----------|-----------------|----------------|------------------------|
| **Source**: estimate from data, fitted source; **nowcast** (a fitted state-space model's law of declared aggregate rows) | the record: estimation error at the designed sample sizes | none incoming: `E = eps`. A provider law has a bound only if its provider holds a record | non-expansive |
| **Aggregate**; **intervene** by a map; **counterfactual** abduction with identified additive disturbances and an overlay | `0` for an exact map | `1` | exact |
| **Roll forward**; **intervene** by a kernel; **counterfactual** prediction | `0` where the realised kernel is the ideal kernel; otherwise the record | `1` | exact, or non-expansive |
| **Transport** by the selection-diagram formula | the record of the formula | the product of the factors of the conditionings it contains, `1` if it contains none | non-expansive, or amplifying |
| **Condition** (value with a declared noise, aggregate, interval) and **transport** by reweighting, with a bounded nonnegative weight that the computed law gives a positive integral (the indicator of an event among them) | `0` for an exact form; otherwise the record | `2 Lmax / Zc` below | amplifying where the factor exceeds `1` |
| **Reconcile** | the distance between the projection with the estimated covariance and the projection with the population covariance, on the ideal base law, measured at the designed covariance-estimation sample sizes. Not zero | `1`: both outputs are images of the two laws under the same map, and they lie in the same subspace | non-expansive |
| **Stack, combine** | the weight error: the distance between the stack with fitted weights and with population weights, on the true components | `sum_k w_hat_k * E_k` below | non-expansive |
| **Interval** (conformal) | resets: the bound is the variant's own coverage record at its design, and the upstream bound is shown and not added | none | reset |
| **Interval** (model-based) | the statement of the delivered law | From a carried bound to a statement | terminal |
| **Decide** | terminal | From a carried bound to a statement | terminal |
| **Assess**; **attribute, budget** | none: a verified value or a share, with no law output | none | no error claim |

The rows apply to the laws that have a total-variation record (The distance). A row whose
step computes draws of a continuous law has no `eps` and no composed error.

**Conditioning.** Let the weight `L` (the likelihood of the evidence, the indicator of an
event, or a transport weight) be nonnegative and bounded by `Lmax`. Let `Zc` be its integral
against the computed law `P_hat`, which must be positive, and `Z` its integral against the ideal
law `P`. The conditional laws are `L P_hat / Zc` and `L P / Z`, and by the triangle inequality

    TV(L P_hat / Zc, L P / Z) <= (1/2) * integral L * abs(dP_hat - dP) / Zc + (1/2) * abs(Zc - Z) / Zc.

Because `0 <= L <= Lmax`, the first term is at most `Lmax * TV(P_hat, P) / Zc`, and
`abs(Zc - Z) = abs(integral L (dP_hat - dP)) <= Lmax * TV(P_hat, P)` by the bound for bounded
functions (The distance), so the distance is at most `(3/2) * Lmax / Zc` times
`TV(P_hat, P)`. The rule states the factor

    kappa_c = 2 * Lmax / Zc,

which bounds it and is the factor Sprungk's Theorem 8 gives for a strictly positive weight
(with `L / Lmax = exp(-Phi)`, `Z = Zc / Lmax`, and rescaling a weight leaves the conditional
law unchanged). It reads only the computed law and the weight, and needs no floor on
`E_(j-1)`. Conditioning on an event `A` has `L` the indicator of `A`, `Lmax = 1` and
`kappa_c = 2 / P_hat(A)`. The ideal conditional law exists when `Z > 0`, which holds whenever
`Zc > Lmax * E_(j-1)`; where it does not, `kappa_c * E_(j-1)` is at least `2` and the bound
carries no information. A step with a factor above `1` amplifies the earlier error, and is
informative only where `kappa_c * E_(j-1)` is below the largest error the statement can have.
Evidence that is an exact value of a coordinate with a density (an event of probability zero
under both laws), and a weight that is unbounded, lie outside the derivation and have no factor
(When a composed error is not returned).

**Stack, combine.** With components `P_k` and their computed counterparts `P_hat_k` with bounds
`E_k`, fitted weights `w_hat_k` and population weights `w_k`,

    TV(sum w_hat_k P_hat_k, sum w_k P_k)
        <= TV(sum w_hat_k P_hat_k, sum w_hat_k P_k) + TV(sum w_hat_k P_k, sum w_k P_k)
        <= sum_k w_hat_k * E_k + eps_stack,

by the triangle inequality, by joint convexity for the first term, and by the record for the
second: `eps_stack` is the weight error of the table, scored by the assay. By non-expansion for
the kernel from the index `k` to the component `P_k`, the second term is also at most
`1/2 * sum_k abs(w_hat_k - w_k)`. The sum needs no independence among the components. A stack
returns a bound only if every component with a positive fitted weight has one.

Conditions and consequences:

- A conformal interval's guarantee does not depend on the law it was built from, only on its
  premise: calibration cases exchangeable with the test case, passed through the same chain as
  the test case. The premise, its weights and its shift bound are obligations. The coverage
  bound beyond exchangeability needs a bound on the distance between residual vectors that
  declared weights do not supply, so a variant whose gap is not bounded by its declaration is
  outside its design.
- The two confidences combine by Boole's inequality and need no independence: the bound holds
  with probability at least `1 - sum(delta_j)` over the run's data, and the records are
  jointly valid with confidence `1 - sum(gamma_j)` [Durrett, Theorem 1.1.1(ii); Dunn]. Steps
  that share data lose sharpness, never validity.
- A factor above `1` amplifies the earlier error. The bound is a worst case over the laws the
  factor covers, and typical statement errors are smaller.

### From a carried bound to a statement

With `E` the bound on the total variation distance of the final computed law, the bound on the
statement is:

| Statement | Bound |
|-----------|-------|
| The probability of an event: `g(X) <= t` or `g(X) > t` for a real functional `g` (a one-sided statement), or `a < g(X) <= b` (an interval) | `E` |
| A central interval `[a, b]` as published: the probability of each tail event, and of the interval, under the ideal law | `E` for each |
| The expectation of a bounded function `u` with range `osc(u)` (a utility) | `osc(u) * E` |
| The regret of the action the computed law ranks first, over a finite set of actions | `2 * max_a osc(u_a) * E_a`, which is `2 * osc(u) * E` when every action reads one law |

- The statement is the probability the ideal law gives the event the published statement names,
  or the expectation it gives the utility. The bound is on that value. It does not bound where
  a quantile lies: the endpoints of a published interval are those of the computed law.
- The bound of a statement is returned as computed, and never above the largest error the
  statement can have (`1` for a probability, `osc(u)` for an expectation). A bound at that
  maximum carries no information, and the result says so.
- The regret of the action the computed law ranks first is at most twice the largest
  expected-utility error over the actions. The ranking by computed values is the choice of the
  action that minimises a perturbed objective whose values lie within that error of the true
  ones, so it loses at most twice the error [Shalev-Shwartz and Ben-David, Lemma 4.2]. Each
  expected-utility error is bounded by the third row, with the composed error `E_a` of the law
  that action reads and the range `osc(u_a)` of its utility. Where actions read different laws
  (each its own interventional law), every `E_a` comes from that action's own steps, and the
  confidences of the actions' bounds combine by Boole's inequality.
- A statement outside the rows has no bound (`statement_not_covered`): the expectation of an
  unbounded function, a mean among them, a product of two uncertain coordinates, and the
  location of a quantile.

### When a composed error is not returned

The reason is one of four, and a result names the operation and the quantity that caused it.
The trail is returned in every case.

| Reason | Meaning |
|--------|---------|
| `no_record` | an operation of the plan has no current total-variation record at its input shape. The operation and its form are named: draws of a continuous law (the total variation distance to a continuous truth is 1, so none is scored), a provider or external law whose provider holds no record, an operation never assayed, an operation whose only record is at fixed levels, a stack with a component that has none |
| `outside_design` | an observable of the run (sample size, dimension, horizon, draw count, size of the finite set, evidence probability, weights) is outside the record's range, or a premise a record names is not declared. The observable is named. A weighted conformal variant whose weights are estimated without declared distances is here |
| `no_conditioning_factor` | a conditioning or reweighting step has no factor: evidence that is an exact value of a coordinate with a density, a weight that is unbounded (a density ratio of Gaussians with different scales), or evidence to which the computed law gives probability zero. The step and its weight are named |
| `statement_not_covered` | the statement is not one of the rows of From a carried bound to a statement, or the output is a set form or a family indexed by an unspecified state, which has no law to bound, or the statement reads a law that is not the final step's. The statement and the quantity are named |

Records are never relaxed to avoid a reason, and a reason is not a refusal of the study: the
result stands with its trail and its label. A set form that agrees across its members is a
law and has a bound; members whose laws differ return the bound of each member and no bound of
the envelope.

### Direct observations of a chain

A historical score or an end-to-end experiment can challenge the rule or expose a bad
record. Retain its provenance for comparison. It cannot tighten a published bound, supply
missing unit evidence, confer support or create a measurement obligation. Derive error only
from applicable unit records and justified transfers. A conformal reset uses the terminal
method's own applicable record and retains all upstream entries.

### Arithmetic of the rule on one chain

The values below are illustrative, chosen to show the arithmetic. They are not records and
not measurements.

The plan is a fitted Gaussian base law over a hierarchy, a reconcile, a conditioning on an
aggregate with a declared noise variance, and a statement. Every law is an exact form, so every
step has a total-variation record. With `L / Lmax = exp(-Phi)`, `Lmax` is `1` in these units.
The own errors are `eps = 0.020` for the fitted base law, `0.005` for the reconcile and `0`
for the exact conditioning, and the run's evidence under the computed law is `Zc = 0.5`, so
`kappa_c = 2 * 1 / 0.5 = 4`.

- `E_1 = 0.020`; the reconcile has factor `1`, `E_2 = 1 * 0.020 + 0.005 = 0.025`; the
  conditioning has factor `4`, `E_3 = 4 * 0.025 + 0 = 0.100`.
- The probability of an event, and each tail and the interval of a central interval, is within
  `0.100`. A utility of range `2` has an expectation within `0.200`, and the regret of the
  action ranked first is at most `0.400`.
- Without the conditioning the same statements are within `0.025`, `0.050` and `0.100`. The
  conditioning step is the only amplification.
- If the base law were draws of a continuous law, the trail would show the base law with no
  total-variation record and the reason would be `no_record`, naming the source and the form.
  If the chain ended in a conformal interval, the composed error would be that variant's own
  coverage record under its premise, the trail would show the upstream steps, and nothing
  upstream would be added.

The factor `2 Lmax / Zc` can be large and is attained in order of magnitude. On three points
`a`, `c`, `b` let the weight be `1` on `a` and `c` and `0.0001` on `b`. Let the computed law
be `(0.01, 0, 0.99)` and the ideal law `(0, 0.01, 0.99)`, at total variation `0.01`. The
computed evidence is `Zc = 0.010099`, so the factor is about `198`. The two conditional laws
put `0.9902` on `a` and on `c` respectively, and are at distance `0.9902`. An input error of
`0.01` becomes an output error of nearly the largest possible, and a rule that carried the
input error unchanged through conditioning would be wrong by a factor of about `99`.

### Records the rule reads

The rule requires no record. The trail reads the calibration records units already hold, and
the conformal reset reads a variant's coverage record as it exists. No unit owes a
total-variation record, no gate asks for one, and its absence changes nothing but the reason a
composed error is not returned (`no_record`). No record of a chain is required.

Where a unit does hold a total-variation record, it is a record of the own error `eps` at a
designed exceedance and confidence, with the observables of its design varied: sample size,
dimension, horizon, draw count, size of the finite set, evidence probability and weights. An
operation that is exact by form states `eps = 0` in its specification, and a stack's record is
of its weight error.

### Sources

Each rule step is tied to a source a reader can check, marked **journal**, **refereed
proceedings** or **book**. Theorem, proposition, lemma and equation numbers are those of the
text each source was read in, named with it. An entry marked (record) was confirmed against
the publisher's bibliographic record only, and its text was not opened. A step that combines
cited facts and has no source that states the combination is listed after the sources.

| Rule step | Source | Kind |
|-----------|--------|------|
| Definition of total variation; the sum form for finite laws | Levin, Peres and Wilmer, Section 4.1 (equation 4.1) and Proposition 4.2 (finite spaces); Polyanskiy and Wu, Definition 7.1 and equation 7.3 | book |
| Triangle inequality | Levin, Peres and Wilmer, Remark 4.4 (finite spaces); Polyanskiy and Wu, Section 7.1 (total variation is a metric) | book |
| Non-expansion under a Markov kernel and a map | Polyanskiy and Wu, Theorem 7.4; Levin, Peres and Wilmer, Exercise 4.2 (stated, finite spaces) | book |
| Probability of an event and expectation of a bounded function within `osc(u) * TV` | Gibbs and Su; Polyanskiy and Wu, Theorem 7.7(a); Levin, Peres and Wilmer, Proposition 4.5 (finite spaces) | journal; book |
| Joint convexity (the stack) | Polyanskiy and Wu, Theorem 7.5(b) | book |
| Regret of the ranked-first action | Shalev-Shwartz and Ben-David, Lemma 4.2 (Section 4.1) | book |
| Boole's inequality for joint confidence | Durrett, Theorem 1.1.1(ii); Dunn (record) | book; journal |
| Conditioning factor `2 Lmax / Zc` | Sprungk, Theorem 8, second statement (a strictly positive weight); the derivation under Conditioning from the triangle inequality and the bound for bounded functions (a bounded nonnegative weight) | journal; book |
| Exact binomial bound under the order statistic of the own error | Clopper and Pearson | journal |
| Conformal records | the conformal papers below | journal; refereed proceedings |
| Fixed-level calibration records in the trail | the calibration papers below | journal |
| Reconcile as a map | the reconciliation papers below | journal |

- Levin, D. A., Peres, Y. and Wilmer, E. L. (2017). *Markov Chains and Mixing Times*, second
  edition. American Mathematical Society, Providence. ISBN 978-1-4704-2962-1. **Book.** Read in
  the authors' hosted copy of the second edition. Section 4.1: total variation as the
  maximum over events (4.1), Proposition 4.2 (one half the sum), Remark 4.4 (triangle
  inequality), Proposition 4.5 (one half the supremum over functions bounded by 1). Exercise 4.2
  states `norm(mu P - nu P)_TV <= norm(mu - nu)_TV` and leaves its proof to the reader. The
  chapter treats finite state spaces.
- Polyanskiy, Y. and Wu, Y. (2025). *Information Theory: From Coding to Learning*. Cambridge
  University Press. ISBN 978-1-108-83290-8, doi:10.1017/9781108966351. **Book.** Read in the
  authors' prepublication copy, which states that its numbering matches the printed book.
  Definition 7.1 and equation 7.3: total variation is the f-divergence of `f(x) = abs(x - 1) /
  2` and a metric; Theorem 7.4: every f-divergence is non-increasing when both laws pass through
  one channel, on general measurable spaces; Theorem 7.5(b): joint convexity; Theorem 7.7(a):
  total variation as a supremum over events and as one half the supremum over functions
  bounded by 1.
- Gibbs, A. L. and Su, F. E. (2002). On choosing and bounding probability metrics.
  *International Statistical Review* 70(3), 419–435. doi:10.1111/j.1751-5823.2002.tb00178.x
  (arXiv:math/0209021). **Journal.** Total variation as a supremum over events, as `1/2` of a
  supremum over functions bounded by 1, and as an infimum of `P(X != Y)` over couplings, so that
  the expectation of a bounded function differs by at most its range times the distance.
- Sprungk, B. (2020). On the local Lipschitz stability of Bayesian inverse problems. *Inverse
  Problems* 36(5). doi:10.1088/1361-6420/ab6f43 (arXiv:1906.07120). **Journal.** Theorem 8 of
  the arXiv text, second statement: for probability measures `mu` and `mu~` on a space `E` and
  a measurable `Phi: E -> [0, infinity)`, the posteriors with density proportional to
  `exp(-Phi)` satisfy `TV(mu_Phi, mu~_Phi) <= (2 / Z) TV(mu, mu~)`, `Z` the integral of
  `exp(-Phi)` against `mu`. The theorem needs a strictly positive weight. The rule's
  derivation under Conditioning gives the same factor for a bounded nonnegative weight, the
  indicator of an event among them, from the triangle inequality and the bound for bounded
  functions alone.
- Shalev-Shwartz, S. and Ben-David, S. (2014). *Understanding Machine Learning: From Theory to
  Algorithms*. Cambridge University Press. ISBN 978-1-107-05713-5. **Book.** Read in the
  authors' hosted copy. Lemma 4.2 (Section 4.1): if every candidate's empirical risk is within
  `epsilon / 2` of its true risk, a minimiser of the empirical risk is within `epsilon` of the
  best true risk. The rule applies it with the computed expected utilities as the empirical
  risks, negated.
- Durrett, R. (2019). *Probability: Theory and Examples*, fifth edition. Cambridge University
  Press. ISBN 978-1-108-47368-2, doi:10.1017/9781108591034. **Book.** Read in the author's
  hosted copy of the fifth edition. Theorem 1.1.1(ii): subadditivity of a measure, which is
  Boole's inequality for a probability.
- Dunn, O. J. (1961). Multiple comparisons among means. *Journal of the American Statistical
  Association* 56(293), 52–64. doi:10.1080/01621459.1961.10482090 (record). **Journal.**
  Simultaneous statements by the Bonferroni inequality.
- Clopper, C. J. and Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated
  in the case of the binomial. *Biometrika* 26(4), 404–413. doi:10.1093/biomet/26.4.404.
  **Journal.** The exact binomial interval.
- Dawid, A. P. (1984). Present position and potential developments: some personal views:
  statistical theory: the prequential approach. *Journal of the Royal Statistical Society,
  Series A* 147(2), 278–292. doi:10.2307/2981683; Diebold, F. X., Gunther, T. A. and Tay, A. S.
  (1998). Evaluating density forecasts with applications to financial risk management.
  *International Economic Review* 39(4), 863–883. doi:10.2307/2527342; Gneiting, T.,
  Balabdaoui, F. and Raftery, A. E. (2007). Probabilistic forecasts, calibration and
  sharpness. *Journal of the Royal Statistical Society, Series B* 69(2), 243–268.
  doi:10.1111/j.1467-9868.2007.00587.x. **Journal** (the three). Uniformity of the probability
  integral transform and probabilistic calibration, the property a fixed-level calibration
  record scores.
- Cook, S. R., Gelman, A. and Rubin, D. B. (2006). Validation of software for Bayesian models
  using posterior quantiles. *Journal of Computational and Graphical Statistics* 15(3),
  675–692. doi:10.1198/106186006X136976. **Journal.** Validation of Bayesian computation by
  simulation from the prior with known truth. Secondary pointer, not peer reviewed (no journal
  version found):
  Talts, S., Betancourt, M., Simpson, D., Vehtari, A. and Gelman, A. (2018). Validating
  Bayesian inference algorithms with simulation-based calibration. arXiv:1804.06788.
- Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J. and Wasserman, L. (2018).
  Distribution-free predictive inference for regression. *Journal of the American Statistical
  Association* 113(523), 1094–1111. doi:10.1080/01621459.2017.1307116. **Journal.** Marginal coverage at
  least `1 - alpha` of split conformal prediction for exchangeable data, with an upper bound
  when the residuals are continuous (Theorem 2.2 of the arXiv version). Vovk, V., Gammerman,
  A. and Shafer, G. (2005), *Algorithmic Learning in a Random World*, Springer,
  doi:10.1007/b106715, is the textbook pointer (**book**).
- Romano, Y., Patterson, E. and Candès, E. J. (2019). Conformalized quantile regression.
  *Advances in Neural Information Processing Systems* 32, 3543–3553 (arXiv:1905.03222).
  **Refereed proceedings.** Finite-sample marginal coverage of the conformalized quantile interval.
- Tibshirani, R. J., Barber, R. F., Candès, E. J. and Ramdas, A. (2019). Conformal prediction
  under covariate shift. *Advances in Neural Information Processing Systems* 32, 2530–2540
  (arXiv:1904.06019). **Refereed proceedings.** Coverage at least `1 - alpha` with the exact likelihood ratio of the
  covariates (Corollary 1 and Theorem 2 of the arXiv version). The paper has no result for an
  estimated ratio, and none is claimed.
- Barber, R. F., Candès, E. J., Ramdas, A. and Tibshirani, R. J. (2023). Conformal prediction
  beyond exchangeability. *The Annals of Statistics* 51(2), 816–845. doi:10.1214/23-AOS2276.
  **Journal.** Coverage at least `1 - alpha` minus the weighted sum of total variation distances between
  the residual vector and its swapped copies (Theorem 2 of the arXiv version, arXiv:2202.13415).
- Gibbs, I. and Candès, E. (2021). Adaptive conformal inference under distribution shift.
  *Advances in Neural Information Processing Systems* (NeurIPS 2021), arXiv:2106.00170.
  **Refereed proceedings.** The average miscoverage over `T` steps is within
  `(max(alpha_1, 1 - alpha_1) + gamma) / (T * gamma)` of the target for any data (Proposition
  4.1 of the arXiv version).
- Wickramasuriya, S. L., Athanasopoulos, G. and Hyndman, R. J. (2019). Optimal forecast
  reconciliation for hierarchical and grouped time series through trace minimization. *Journal
  of the American Statistical Association* 114(526), 804–819.
  doi:10.1080/01621459.2018.1448825; Panagiotelis, A., Athanasopoulos, G., Gamakumara, P. and
  Hyndman, R. J. (2021). Forecast reconciliation: a geometric view with new insights on bias
  correction. *International Journal of Forecasting* 37(1), 343–359; Panagiotelis, A.,
  Gamakumara, P., Athanasopoulos, G. and Hyndman, R. J. (2023). Probabilistic forecast
  reconciliation: properties, evaluation and score optimisation. *European Journal of
  Operational Research* 306(2), 693–706. doi:10.1016/j.ejor.2022.07.040. **Journal** (the
  three). Minimum-trace reconciliation as a projection onto the coherent subspace, and its
  extension to probabilistic forecasts.

**Combinations of cited facts that no source states**

Each follows from the sources above by the arithmetic written in the rule, and no publication
states it as such. A reader checks each against the two facts it combines.

- The recursion `E_j <= kappa_j * E_(j-1) + eps_j` with a different kernel at each step: the
  triangle inequality and non-expansion.
- The sum of the bounds of the inputs of a product: the triangle inequality and non-expansion
  for the kernel that appends an independent law.
- The stack bound `sum_k w_hat_k * E_k + eps_stack`: the triangle inequality, joint
  convexity, and non-expansion for the kernel from the index to the component.
- The regret bound for a ranking by computed expected utilities: the argument of Lemma 4.2 of
  Shalev-Shwartz and Ben-David with the largest expected-utility error in place of the
  uniform deviation of an empirical risk.
- The factor `2 Lmax / Zc` for a bounded nonnegative weight: the triangle inequality and the
  bound for bounded functions, as written under Conditioning. For a strictly positive weight it
  is also Theorem 8 of Sprungk with the weight divided by its supremum, which leaves the
  conditional law unchanged.
- The regret bound over actions that read different laws: the regret bound with each action's
  own composed error, and Boole's inequality for the confidences.

Without these steps the rule returns the trail, the own error of a single step, and the
statement bounds that follow from it. A chain of several steps, a product of independent
inputs, a stack, a conditioning amplification and a regret return their trail and no composed
error. The conformal reset does not use them.

## Nix sandbox

Earning requires a Nix daemon with `sandbox = true` or `sandbox = relaxed`. Under `relaxed`,
Nix builds every derivation in the same sandbox as under `true`, except one that sets
`__noChroot`, which it builds outside the sandbox. So under `relaxed`, earning accepts the
host only when no derivation in the evidence build's closure sets `__noChroot`.

- The closure is that of the inputs recipe (`assurance/nix/evidence-inputs.nix`) and the
  platform's build and release recipes, instantiated without building, with every
  derivation they require (`nix-store --query --requisites`). A derivation sets
  `__noChroot` when its environment holds a non-empty `__noChroot`, or its structured
  attributes hold a true one.
- The check runs whenever the daemon reports `relaxed`, on every platform: at `prepare`,
  before every evidence build (`require_sandbox`) and in each build's audit
  (`validate_build`). A clean closure is remembered per platform, recipe set, inputs recipe
  and `Cargo.lock`, as local state that only skips the same evaluation.
- Always required: `sandbox-fallback = false`; a root-owned configuration file with no
  include line; a daemon that reports the mode the file sets; and no exposed host path but
  the platform's reviewed sandbox paths.
- With no `__noChroot` derivation in the closure, hermeticity is that of `sandbox = true`.
  Records do not state the sandbox mode. A build receipt attests no sandbox
  (`sandbox_verified` is false) and names its trusted daemon as an assumption.

## Consequences

- Forgetting to attach evidence is a gate failure, not a silent gap.
- Measurement cannot decide support, because the status function never reads it.
- Results state which unit produced them and that unit's measurement state.
