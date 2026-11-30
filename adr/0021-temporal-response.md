# ADR 0021 — temporal response

- Status: Accepted
- Date: 2026-08-20

## Context

Invariant 5 is still half-true after 0.5–0.6: `PulseEffect` and
`SustainedEffect` are two-point temporal contrasts. Static
`ResponseCurve` / `InterventionResponse` already carry four result axes
(identification, support, uncertainty, assumptions) on a function-valued
payload, but they are typed-impossible on temporal graph classes
(`assurance/support/support_n_a.toml`). Soft and sequenced interventions are refused
by the static g-computation path. `CausalState` registers only scalar ATE
queries. Artifact format 0.3 has no temporal-grid response functional.

0.7 makes time a response, not a contrast. It is one scientific expansion,
not a new identification theory.

## Decision

### Query spine

Temporal dose-over-horizon and policy-path queries live on
`CausalQuery::Response`, not a parallel query kind.

- `ResponseFunctional::MeanCurve` gains an optional temporal attachment:
  discrete horizons (steps after the policy origin), a
  [`TemporalPolicy`](../crates/antecedent-core/src/intervention.rs), and
  optional `max_history_lag`. When present, the public query name remains
  `ResponseCurve`.
- `ResponseFunctional::InterventionResponse` on a `TemporalDag` accepts
  Soft(`constant` / `additive_shift`) and `Sequence` of those overlays
  (multi-step on one variable, or joint at one time when identification
  covers every intervened coordinate). The identifier stays
  `temporal.backdoor.unfolded`; estimation is the same unfolded sequential
  g-computation as multi-step Sustained. Nested `Sequence` and other Soft
  families fail closed. Multi-step never collapses to the last step.
- Positional `(treatment, outcome)` arguments are unchanged. Temporal
  fields are keyword-only on the Python dataclasses.

`PulseEffect` / `SustainedEffect` remain public names. On supported
TemporalDag cells they dispatch through `execute_temporal` directly to
`TemporalLinearAdjustment`, the same lower-level estimator machinery the
dose × horizon surface (`TemporalResponseEstimator`) is built on — they are
not computed by slicing a surface the response estimator produced. The two
paths agree numerically as a two-point contrast on the shared known-truth
fixture (`assurance/verification/conformance/response/temporal_dose_horizon`); this is observed
equivalence via shared adjustment machinery, not derivation by projection,
and it is not a second estimand family. Pulse, single-step Sustained, and
the dose × horizon surface share the `Study` bootstrap / replicate
contract: `TemporalResponseEstimator` copies `bootstrap_replicates` from
the study. When replicates are positive, surface pointwise SEs are the
bootstrap SD of the g-computed level `cbar(a)'β*`; when they are zero,
the analytic OLS linear-functional SE is used.

### Identification

Reuse [`TemporalBackdoorIdentifier`](../crates/antecedent-identify/src/temporal_backdoor.rs)
over a finite unfolding. No new identification algorithm. Prepare caches
identification once per unique requested horizon — `I(h)`, not a single
`I(max h)`. Estimate clicks must not re-identify. A union of per-horizon
adjustment sets is not treated as one shared `Z`; each cell is estimated
under the estimand identified for that horizon.

Unfolding certifies a window only when no ancestor of the treatment or
outcome still has cut template parents at its deepest slice. When an
ancestor lies on a lagged cycle — typically an autoregressive treatment edge
`T[t-1] -> T[t]`, which PCMCI finds on most real series — no finite window
certifies, and unfolding refuses by naming the cycle. For a single-step
`PulseEffect` on one accepted `TemporalDag` (explicit or accepted
structure, series, panel and multi-environment data alike), the same
identifier then falls back to parent adjustment: `Z = pa(T[t])`, the
treatment's lagged and contemporaneous parents. In a temporal DAG with no
latent structure every back-door path into `T[t]` enters through a parent,
which is a non-collider on that path, and no parent descends from `T[t]`;
the set is valid in the infinite unrolled graph and is checked against the
back-door criterion on a window that contains every parent. The result
records derivation rule `temporal.parent_adjustment` and its premises as
identification assumptions (causal sufficiency; every parent an oriented
edge observed at its lag), so its identification-product identity differs
from an unfolding-derived adjustment. A parent beyond `max_history_lag`, or
an outcome node that is itself a parent of the treatment, refuses. The
estimand method stays `temporal.backdoor.unfolded` and the one temporal
linear (or Bayesian) estimator fits the declared set; there is no second
estimator. The fallback does not apply to multi-step `SustainedEffect` or
`Sequence` (time-varying confounding makes parent adjustment insufficient),
to response queries, to `TemporalCpdag` / `TemporalPag` completions (their
parents are not determined by the class), or to graph-posterior atoms, which
are identified by unfolding alone. The calibration key carries the construction (`identification = point+temporal.parent_adjustment`), so a parent-adjusted interval binds only to coverage records measured for parent adjustment.

### Estimation

A temporal response estimator evaluates a dose × horizon surface (row-major
`ResponseValue::Surface` with `dimension = 2`: dose major, then horizon)
via linear g-computation on the unfolded backdoor design. Soft /
sequenced temporal policies that are supported evaluate through the same
unfolded design with mechanism overlays; everything else refuses.

Result axes match static response: structural identification, empirical
support, uncertainty kind, assumptions. Empirical support is function-valued
on the same dose × horizon geometry as the estimate. Each cell is classified
against that horizon's lag-aligned treatment range. `SupportReport.status`
summarizes the cell grid (fully supported / partially extrapolative / no
cell supported) rather than the union of horizon ranges. Per-cell labels
live in `SupportReport.point_status`. Static curves keep worst-over-points.

Known-truth evidence is not a single DGP. `temporal_dose_horizon` pins the
unconfounded linear surface, bands, and supported intervention overlays.
`temporal_confounded_pulse` pins identification under confounding:
adjustment set `{Z@-1}` at horizon 1, method `temporal.backdoor.unfolded`,
and the structural estimate (empty `Z` recovers the confounded association).
The same fixture's `multi_horizon` contract pins horizon-dependent
identification: `I(1)={Z@-1}` and `I(2)={}` on `horizons=[1,2]`. Reusing
the long-horizon empty set at the short cell is the confounded association.
`temporal_horizon_support` pins mixed
per-horizon empirical support.

### Support matrix (0.7 supported subset)

Support:

| query | graph_class | structure | inference | validation |
|-------|-------------|-----------|-----------|------------|
| `ResponseCurve` | `TemporalDag` | `explicit`, `accepted` | `Frequentist` | `none` |
| `InterventionResponse` | `TemporalDag` | `explicit`, `accepted` | `Frequentist` | `none` |
| `PulseEffect` | `TemporalDag` | `explicit`, `accepted` | `Frequentist` | `none` |
| `SustainedEffect` | `TemporalDag` | `explicit`, `accepted` | `Frequentist` | `none` |

`PulseEffect` / single-step `SustainedEffect` dispatch through
`execute_temporal` to `TemporalLinearAdjustment` directly and agree
numerically, as a two-point contrast, with the dose × horizon surface on the
shared fixture (`assurance/verification/conformance/response/temporal_dose_horizon`) — shared
lower-level adjustment machinery, not derivation from the surface. Multi-step
Sustained remains estimator-refused. All other nearby allowlist rows stay
refused. Python query construction reads `TemporalResponseSpec::support()`
(horizon cap, allowed policies, default lag) rather than defining those
values.

Temporal CPDAG/PAG, graph-posterior response, Bayesian temporal surfaces,
and validation ≠ `none` remain refused / n/a / allowlisted as today.

`ResponseCurve` / `InterventionResponse` without a temporal attachment
remain n/a on temporal graph classes (static queries are not temporal
cells). With a temporal attachment they are the supported cells above.

### CausalState

`CausalState` may register function-valued response queries. Append /
replace / intervention / assumption events invalidate cached curve
results. Recomputation is caller-driven via `refresh_results` only — never
an implicit rerun inside `apply`.

### Artifact format

Advance `STABLE_FORMAT` from `{ major: 0, minor: 3 }` to
`{ major: 0, minor: 4 }`. Format 0.4 adds temporal fields on response
functionals and documents dose × horizon surface layout. Formats 0.1–0.3
remain migration sources; 0.3 payloads without temporal fields decode as
static responses.

## Consequences

- `assurance/support/support_n_a.toml` no longer blanket-blocks
  `ResponseCurve` / `InterventionResponse` on every temporal graph class;
  static (no temporal attachment) vs temporal cells are distinguished at
  classification time and by supported/closed/n_a predicates.
- Provenance records, frozen conformance fixtures, staged-path tests,
  artifact round trips, and a hot-path bench are merge requirements for
  every newly supported cell.
- Package version is 0.7.0.

## Note: reuse by the two-step temporal transport sequence

The two-step transport sequence (`antecedent_identify::sid::temporal_sequence`)
reuses this ADR's finite temporal machinery in exactly one place:
`unroll_two_slice` builds the explicit two-slice diagram from a lagged `TemporalDag`
template through `TemporalDag::unfold` under a `TemporalIndexer`, so parents before
the first slice are dropped and the initial state is fixed rather than modelled. That
route is exercised end to end by an executed test (identify, prepare, evaluate,
export, independently consume against the enumerated truth of a known model whose
period-1 outcome is a step-2 covariate). It is Rust-only; Python supplies the
unrolled diagram directly, so no new public route was added.

What the sequence does not reuse: the response-curve functionals, temporal artifact format 0.4
and the `TemporalDag` attachment of a response query. The sequence is a fixed-horizon
(2), hard-sequence transport claim on an explicit diagram, decided by the classical
sID route with a discrete exact provider; temporal sampling intervals, initial-state
uncertainty and new-period refresh are not supported. Its artifact is its own format
(`temporal_transport_sequence_v1`), not the 0.4 response format.
