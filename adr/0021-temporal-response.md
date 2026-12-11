# ADR 0021: Temporal queries, identification and estimation

Time is a response, not a contrast. Temporal dose-over-horizon and policy-path queries are
one scientific expansion of the response contract, not a new identification theory.

## Query spine

Temporal queries live on `CausalQuery::Response`, not on a parallel query kind.

- `ResponseFunctional::MeanCurve` has an optional temporal attachment: discrete horizons
  (steps after the policy origin), a `TemporalPolicy`
  (`crates/antecedent-core/src/intervention.rs`) and an optional `max_history_lag`. With
  the attachment, the public query name remains `ResponseCurve`.
- `ResponseFunctional::InterventionResponse` on a `TemporalDag` accepts soft
  (`constant`, `additive_shift`) overlays and a `Sequence` of those (multi-step on one
  variable, or joint at one time when identification covers every intervened coordinate).
  The identifier is `temporal.backdoor.unfolded`, and estimation is unfolded sequential
  g-computation. A nested `Sequence` and any other soft family fail closed. A multi-step
  policy never collapses to its last step.
- Positional `(treatment, outcome)` arguments are stable. Temporal fields are
  keyword-only on the Python dataclasses.
- `ResponseCurve` and `InterventionResponse` without a temporal attachment are not
  applicable on temporal graph classes. With one, they are the temporal cells.
- `PulseEffect` and `SustainedEffect` stay public names. On a `TemporalDag` they dispatch
  through `execute_temporal` directly to `TemporalLinearAdjustment`, the lower-level
  machinery the dose × horizon surface (`TemporalResponseEstimator`) is built on. They are
  not computed by slicing a surface. The two paths agree numerically as a two-point
  contrast on the shared known-truth fixture, because they share adjustment machinery,
  not because one is derived from the other. A multi-step `SustainedEffect` is refused by
  the estimator.
- Pulse, single-step sustained and the dose × horizon surface share the `Study`
  bootstrap and replicate contract: `TemporalResponseEstimator` takes `bootstrap_replicates`
  from the study. With positive replicates, pointwise standard errors are the bootstrap
  standard deviation of the g-computed level `cbar(a)'β*`. With zero, the analytic OLS
  linear-functional standard error is used.
- Python query construction reads `TemporalResponseSpec::support()` (horizon cap, allowed
  policies, default lag) and does not define those values.
- Support for temporal cells is the support model's (ADR 0032), never this document's.

## Identification

Identification reuses `TemporalBackdoorIdentifier`
(`crates/antecedent-identify/src/temporal_backdoor.rs`) over a finite unfolding. There is
no separate temporal identification algorithm.

- Prepare identifies once per unique requested horizon, `I(h)`, not once for the maximum
  horizon. An estimate call never re-identifies. A union of per-horizon adjustment sets is
  not one shared `Z`: each cell is estimated under the estimand identified for its
  horizon, and reusing a long-horizon set at a short cell estimates the confounded
  association.
- Unfolding certifies a window only when no ancestor of the treatment or outcome still has
  cut template parents at its deepest slice. When an ancestor lies on a lagged cycle,
  typically an autoregressive treatment edge `T[t-1] -> T[t]`, no finite window certifies
  and unfolding refuses by naming the cycle.
- Parent adjustment is the fallback for a single-step `PulseEffect` on one accepted
  `TemporalDag` (explicit or accepted structure; series, panel and multi-environment data
  alike): `Z = pa(T[t])`, the treatment's lagged and contemporaneous parents. In a
  temporal DAG with no latent structure every back-door path into `T[t]` enters through a
  parent, which is a non-collider on that path, and no parent descends from `T[t]`. The set
  is valid in the infinite unrolled graph and is checked against the back-door criterion
  on a window that contains every parent.
  - The result records derivation rule `temporal.parent_adjustment`, with its premises
    (causal sufficiency; every parent an oriented edge observed at its lag) as
    identification assumptions. Its identification-product identity therefore differs
    from an unfolding-derived adjustment.
  - A parent beyond `max_history_lag`, or an outcome node that is itself a parent of the
    treatment, refuses.
  - The estimand method stays `temporal.backdoor.unfolded`, and the one temporal linear
    (or Bayesian) estimator fits the declared set.
  - The fallback does not apply to multi-step `SustainedEffect` or `Sequence`
    (time-varying confounding makes parent adjustment insufficient), to response queries,
    to `TemporalCpdag` and `TemporalPag` completions (the class does not determine the
    parents), or to graph-posterior atoms, which are identified by unfolding alone.
  - The construction (`identification = point+temporal.parent_adjustment`) is part of the
    evidence key, so a parent-adjusted interval binds only to measurement records made
    for parent adjustment.

## Estimation

A temporal response estimator evaluates a dose × horizon surface (row-major
`ResponseValue::Surface` with `dimension = 2`: dose major, then horizon) by linear
g-computation on the unfolded back-door design. Supported soft and sequenced policies
evaluate through the same unfolded design with mechanism overlays. Everything else
refuses.

Result axes match the static response: structural identification, empirical support,
uncertainty kind, assumptions. Empirical support is function-valued on the same dose ×
horizon geometry as the estimate. Each cell is classified against that horizon's
lag-aligned treatment range. `SupportReport.status` summarizes the cell grid (fully
supported, partially extrapolative, no cell supported), not the union of horizon ranges,
and per-cell labels live in `SupportReport.point_status`. Static curves keep
worst-over-points.

Known-truth evidence is not a single data-generating process. It covers the unconfounded
linear surface with bands and overlays, identification under confounding (adjustment set,
method and structural estimate, with horizon-dependent `I(h)`), and mixed per-horizon
empirical support.

## Parent-only conditionals for window functionals

A pulse, sustained or conditional contrast on a `TemporalAdmg` is identified on the
unrolled window of the template: the complete identification algorithm runs on that window
as a static ADMG, and the discrete plug-in evaluates the functional it writes on the
lag-aligned window table, one row per window position.

Identification writes each district factor as `P(v | v_π)` with `v_π` every coordinate
before `v` in a topological order of the window. Reading each as an empirical table
needs every history that follows an observed prefix to be observed itself, which makes
the sample size needed grow with the history's rarest cell. The template licenses a much
smaller conditioning set, its parents.

### When the parent-only reading is licensed

Every factor of an identified window functional is a conditional `P(V | C)` of the window
law. Let `W` be the window ADMG identification ran on, `P` the coordinates of `C` that are
parents in `W` of some coordinate of `V`, and `R = C \ P`. The factor may be read as
`P(V | P)` when `V` is m-separated from `R` given `P` in `W`. The global Markov property
of ADMGs then gives `P(V | C) = P(V | P)` wherever the history has mass, for every law the
window graph represents. A history with no mass contributes nothing, because the factors
before it carry zero weight. The rewritten functional therefore has the identified
functional's value at every law in the model.

- The reading is all or nothing. If every factor passes, the plug-in evaluates the
  parent-only functional. If any factor fails, the reading is refused: the plug-in
  evaluates the identified functional unchanged, and the refusal names the first factor,
  the history coordinates it cannot drop and the parents it was tested against.
- A factor fails when a latent cause links one of its variables to a non-parent history
  coordinate (a lagged bidirected edge `w(t-1) <-> y(t)`), because its district reaches
  beyond its parents. Templates without latent causes always pass. A factor from a
  catalogued regime or population is not the window's law and refuses.
- Partial reductions, such as conditioning on a Markov blanket larger than the parents,
  are not taken. They would add an estimator that no measurement covers.
- Stationarity is not needed for the population equality, which follows from the window
  graph alone. The estimator does not pool the copies of one mechanism across periods: the
  lag-aligned table of each period already uses every series time except at most
  `periods - 1` at the ends, so pooling adds no precision.
- The conditioning sets come from the window graph (its parents and an m-separation
  query), never from a hand list.

### Estimator and interval

The estimator is the discrete plug-in with the same factor provider and dense draw tables;
only the functional it reads changes. Variables, intervention bindings, domains and
summation scopes are unchanged. A rewrite that would leave a summed coordinate in no
factor is refused rather than summing it as a constant.

- The claim is unchanged: identification, derivation and estimand are the ones the
  identification wrote. Only the plug-in, its bootstrap and posterior draws and the
  window-native refutations read the rewritten functional.
- On a graph posterior of lagged temporal-ADMG atoms the check runs per atom, on that
  atom's own window graph.
- Intervals are unchanged in kind: the circular-block bootstrap of consecutive windows
  (frequentist), and one `Exp(1)` weight per block of windows, never shorter than the
  window (Bayesian). The target of the interval is the identified functional's population
  value, and the parent-only plug-in has the smaller variance, because the cell masses
  spent on many histories are shared across few parent cells. Evaluability no longer
  limits the sample size.
- The reading covers the given, accepted and lagged-atom graph-posterior routes, through
  `analyze`, `prepare` and `Study`, in Rust and Python alike. No option selects it. The
  window disclosure (`estimate.temporal_admg.window`, and
  `estimate.graph_posterior.temporal_admg_window` on the posterior route) carries a
  `conditioning` field, `parents` or `history`, and states the reading and, when refused,
  the reason.
- Mediation on the window (the edge g-formula) does not use this reading.

## Observation models for nowcasting

A linear-Gaussian state-space model is multivariate and has a time-varying observation
operator. The latent state and the observation noise are carried as separate quantities, so
an intervention on the latent state is expressible and the filter and smoother read the two
variances apart. One merged residual would make a latent-state intervention and a change of
observation noise the same object.

The scalar helpers `kalman_filter` and `rts_smooth` (`lgssm.rs`) do not meet this: they are
scalar, merge the state and observation noise into one residual path, and have no
missing-observation path. The multivariate kernel is `antecedent-model`'s `statespace` module
(state and observation variances separate, a time-varying observation design, missing
observations, disturbance smoothing, a simulation smoother, and replay of one set of
disturbances under an overlay), with the shared linear aggregate operator in `aggregate.rs`. The
module is not yet wired into the compiled study path.

- A series observed at a different frequency from the latent clock enters through a declared
  window-aggregate operator: a sum, a mean or an end-of-window value over a declared window
  aligned to the latent clock. A window that does not align to the clock refuses.
- A ragged edge, where series stop at different dates, is a missing-observation pattern. The
  filter drops the missing coordinates from the observation operator at that time. It is
  never padded, imputed or cut back to the shortest series.
- There is one linear aggregate-operator type. The operators that define an observation
  model here define an aggregation structure for reconciliation and the aggregate evidence
  of an observation query. A second definition would let one sum mean two things across
  operations.

## General temporal counterfactuals

A temporal counterfactual is abduction, action, prediction, for multi-step and nonlinear
temporal mechanisms and for state-space models, not only the additive linear chain.

- For a state-space model the disturbances are drawn from their posterior given the observed
  path and are held fixed across worlds, so worlds differ only by the intervention.
- An event path is replayed under a changed intervention with the underlying random measure
  shared between worlds (`PreparedEventForecast::replay`, `Study::prepare_event_worlds`). Fresh randomness per
  world answers an interventional question, not a counterfactual one.
- A counterfactual with an unchanged intervention reproduces the observed path.
- A nonlinear mechanism requires the invertibility or rank-preservation premise
  (`RANK_PRESERVING_ASSUMPTION`) for abduction to be exact. Without it, abduction is
  posterior and the result says so.

## Horizon composition

A claim composed over horizons returns an interval, for a linear and for a nonlinear
composition. The parts are propagated on aligned joint draws, and the dependence declared
between them (`PropagationDependence`) is carried into the propagation; an undeclared
dependence is never independence. The interval is measured at its composed coordinate
(`ComposedCoordinate` over the horizons of the one claim), so a component's record does not
stand for it.

The composition requires joint replicates of all its horizons from one refit. A linear
composition's interval is the composed point value with the spread of the composed replicates
under the dispersion of the composition's own influence. A nonlinear composition's interval
is formed from the composed replicates' spread. A response whose horizons were fit one by one
has no joint replicates and refuses.

## CausalState

`CausalState` may register function-valued response queries. Append, replace,
intervention and assumption events invalidate cached curve results. Recomputation is
caller-driven through `refresh_results`, never an implicit rerun inside `apply`.

## Artifact format

Temporal fields on response functionals and the dose × horizon surface layout are part of
the response wire (ADR 0002). Payloads without temporal fields decode as static
responses.

## Requirements for a newly supported cell

Provenance records, frozen conformance fixtures, staged-path tests, artifact round trips
and a hot-path bench are required for every newly supported temporal cell.
