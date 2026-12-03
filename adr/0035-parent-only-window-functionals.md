# ADR 0035: Parent-only conditionals for window functionals

- Status: Accepted
- Date: 2026-12-03

## Context

A pulse, sustained or conditional contrast on a `TemporalAdmg` is identified on the
unrolled window of the template. The complete ID algorithm runs on that window as a static
ADMG, and the discrete plug-in evaluates the functional it writes on the lag-aligned window
table, one row per window position.

ID writes each district factor as a product of `P(v | v_π^(i-1))`, where `v_π^(i-1)` is
every coordinate before `v` in a topological order of the window. The plug-in reads each of
these conditionals as an empirical table. On the binary contrast process of the
temporal-window measurement this has two costs:

- The outcome factor reads the 8-coordinate history `(x, w, y)(0), (x, w, y)(1), (x, w)(2)`.
  Its rarest history cell has probability `1/1024`.
- The plug-in can be evaluated only when every such history that follows an observed prefix
  is itself observed. That fails with probability about `Σ 4·(exp(-L·p/4) - exp(-L·p))` on a
  series of `L` windows. The measurement therefore needs 16,000 windows in each half-sample
  refit, so its smallest grid point is 32,000 rows.

The template licenses a much smaller conditioning set. Its mechanism is
`P(y(t) | y(t-1), x(t), w(t))`, so the rarest conditioning cell is about `1/8`.

## Decision

### When the parent-only reading is licensed

Every factor of an identified window functional is an observational conditional `P(V | C)`
of the window law. Define:

- `W`: the window ADMG that identification ran on;
- `P`: the coordinates of `C` that are parents in `W` of some coordinate of `V`;
- `R = C \ P`.

The factor may be read as `P(V | P)` when `V` is m-separated from `R` given `P` in `W`. The
global Markov property of ADMGs then gives `P(V | C) = P(V | P)` wherever the history `C`
has mass, for every law the window graph represents. Identification already assumes that
premise. A history with no mass contributes nothing to the functional, because the factors
before it carry zero weight. So the rewritten functional has the identified functional's
value at every law in the model.

The reading is licensed when every factor passes this check. It is all or nothing:

- If every factor passes, the plug-in evaluates the parent-only functional.
- If any factor fails, the reading is refused. The plug-in evaluates the identified
  functional unchanged, and the refusal names the first factor, the history coordinates it
  cannot drop, and the parents it was tested against.

Typical outcomes:

- A factor fails when a latent cause links one of its variables to a non-parent history
  coordinate. An example is a lagged bidirected edge `w(t-1) <-> y(t)`. Such a factor's
  district reaches beyond its parents.
- Templates without latent causes always pass. So do latent causes that touch no factor's
  conditioning set.
- A factor from a catalogued regime or population is not the window's law, so it refuses
  too. No window route produces one today.

Partial reductions are not taken. An example is conditioning on a factor's Markov blanket
when it is larger than its parents. Taking them would add a third estimator that no
measurement covers.

Stationarity is not needed for the population equality, which follows from the window graph
alone. Stationarity is a declaration the template already makes: each variable has one
mechanism at every period. The route's existing premise is that every window is a draw of
one law. Under that premise, a parent-only conditional of a template mechanism estimates the
same conditional at every period.

Stationarity would also license pooling the copies of one mechanism across periods. The
estimator does not pool. In the lag-aligned window table, the copy of a mechanism at period
`p + 1` reads the same series tuples as the copy at `p`, shifted by one row. Each
period's table therefore already uses every series time except at most `periods - 1` at
the series ends. Pooling would change the estimate by `O(periods / n)` and add no
precision.

The conditioning sets come from the window graph: its parents and an m-separation query.
Nothing is listed by hand.

### Estimator

The estimator is still the discrete plug-in, using the same factor provider and the same
dense draw tables. The only change is the functional it reads. Every factor's conditioning
set is replaced by its window parents. Variables, intervention bindings, domains and
summation scopes are unchanged.

A rewrite that would leave a summed coordinate in no factor is refused. The refusal guards
against summing it as a constant.

The claim of the result is unchanged. The identification result, its derivation and its
estimand are still the ones that ID wrote. Only the plug-in, its bootstrap and posterior
draws, and the window-native refutations read the rewritten functional.

On a graph posterior of lagged temporal-ADMG atoms, the check runs separately for each
atom. It uses the window graph of that atom's own template.

### Interval

The interval procedures are unchanged:

- Frequentist: the circular-block bootstrap of consecutive windows.
- Bayesian: one `Exp(1)` weight per block of windows, with the block never shorter than the
  window.

Both now apply to the rewritten functional. Its population value is the identified
functional's, so the target of the interval is unchanged.

The variance is smaller. Each factor is a table over its parents' cells. The cell masses
that the full-history reading spends on 1,024 histories are shared across 8 cells. On the
contrast process the delta-method `sqrt(n)` standard deviation of the pulse is 0.96 for
the full-history plug-in and 0.46 for the parent-only one, both for independent windows.
The windows of one series overlap, so the variance that sets precision is the long-run
variance of each plug-in's influence, summed over the autocovariances of consecutive windows
(beyond the two-period overlap they are zero to simulation error on a 4,000,000-period
series). Overlap does not inflate the two alike. For the pulse the long-run standard
deviation is 0.928 at full history and 0.386 on window parents, a variance ratio of 0.173.
For the sustained contrast it is 1.432 against 1.183, a ratio of 0.683: its outcome reads the
treatment at two periods, so less of the history drops out. The conditional contrasts match
their unconditional ones. At the same precision the parent-only plug-in needs that fraction
of the rows, and the window-contrast measurements are sized by it.

Evaluability no longer limits the sample size. The rarest parent cell is `1/8`, so each
table is populated after a few hundred windows.

### What changes for users

- Contrasts on a `TemporalAdmg` whose window licenses the reading return new estimates and
  intervals. These differ in finite samples only, with the same population value. Much
  shorter series become evaluable.
- This covers the given, accepted and lagged-atom graph-posterior routes, through
  `analyze`, `prepare` and `Study` in Rust and Python alike. No option selects it. A
  licensed window always reads its parents, and an unlicensed one reads the identified
  history as before.
- The window disclosure (`estimate.temporal_admg.window`, and
  `estimate.graph_posterior.temporal_admg_window` on the posterior route) adds a
  `conditioning` field, `parents` or `history`. Its message states the reading and, when
  the reading is refused, the reason.
- Mediation on the window (the edge g-formula) is unchanged.
- The measurement records of the window contrasts owe new results. Their estimator output
  changes, although the population value does not.
