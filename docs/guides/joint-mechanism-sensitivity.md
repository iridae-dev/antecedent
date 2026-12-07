# Joint mechanism deviations on the z route

How far could a transported effect move if both the outcome mechanism and the shared-parent distribution differ from the source? This guide derives the exact joint assumption range computed by `antecedent_validate::z_transport_joint_mechanism_sensitivity`, including its scope and limits. It also derives the sampling interval: the zero-box two-sided and positive-box one-sided targets have coverage records. The range artifact carries the range alone; the interval has a separate [replayable artifact](joint-sensitivity-interval-artifact.md).

Two records in `assurance/support/capability_records.toml` cover this page:

- `structural.joint_z_transport_mechanism_sensitivity` (supported): the exact assumption range
  only. It offers no sampling uncertainty.
- `structural.joint_z_transport_sensitivity_interval` (supported): the conservative endpoint
  bootstrap returned by the Rust and Python interval APIs, plus two coverage
  record ids. Each interval reports its calibration status, which says whether
  a current record matches its construction.

The derivation is our own. It is not taken from a source.

## Scope

The only formula is the registered surrogate z formula, the one-factor
`z_transport_mechanism_sensitivity` accepts:

    psi = sum_w P_W(w) [m(w, 1) - m(w, 0)],   m(w, x) = sum_y y P_Y(y | w, x, do(z)),

with one outcome, one binary treatment, one shared parent `W` and one cited
source regime. Two factors can deviate: the outcome kernel `P_Y` (contaminated
per `(w, x)` stratum, as in the one-factor route) and the shared parent marginal `P_W`. The
treatment is set by intervention and is never a factor.

Refused by design, each with a `joint_sensitivity.*` detail:

- a total budget coupling the fractions (`sum eps <= B`): `budget_coupling`;
- a fixed-graph parent-mechanism perturbation: `fixed_graph_parent`. The one-factor
  fixed-graph call requires the supplied target parent law. Perturbing it
  would contradict supplied target evidence.
- the fixed-graph conditional-mechanism joint problem: `fixed_graph_conditional`;
- source-target discrepancy diagnostics: `source_target_discrepancy`;
- no factor or more than two factors: `factor_count`. The formula has two
  factors, so a third declaration is always a duplicate or an out-of-scope
  factor. It refuses by count before its kind is examined.

## Declared bounds

At most {{bound:structural.joint_z_transport_mechanism_sensitivity.max_factors}} factors declared (the outcome kernel and the shared parent marginal), {{bound:structural.joint_z_transport_mechanism_sensitivity.runtime_max_parent_levels}} parent levels, {{bound:structural.joint_z_transport_mechanism_sensitivity.runtime_max_outcome_categories}} outcome categories,
a frontier grid of 1 to {{bound:structural.joint_z_transport_mechanism_sensitivity.runtime_max_frontier_points}} points, at most {{bound:structural.joint_z_transport_mechanism_sensitivity.max_operations}} search operations, a bisection depth of
{{bound:structural.joint_z_transport_mechanism_sensitivity.max_bisection_iterations}} iterations per frontier line, and a declared memory cap of at most 512 MiB (default
64 MiB). The public interval admits 2 to {{bound:structural.joint_z_transport_sensitivity_interval.max_bootstrap_internal}} bootstrap replicates and any level strictly inside (0, 1). The measured setting (level 0.95, at least 199 replicates) decides only the interval's calibration status, never whether it is reported. A request outside the public bounds refuses as
`joint_sensitivity.bounds_exceeded`.

The runtime ceilings bound what is admitted and do not establish numerical verification or calibration up to those ceilings.

The parent-level and outcome-category bounds are checked on the law's shape,
after the proof, formula and provider checks and before any cell of the law is
read. The other bounds are checked on the declared spec before anything else.

## Contamination class

Each declared factor `i` is box-independently contaminated,

    Q_i = (1 - eps_i) P_i + eps_i R_i,   0 <= eps_i <= e_i,   R_i in its simplex,

and `R_Y` is free separately in each `(w, x)` stratum.

**Factor normalization is enforced, not repaired.** The class is defined only on
distributions. Each kernel row is a conditional of the law, normalized by its
stratum mass and re-checked by the one-factor evaluator (`|sum - 1| <= 1e-10`). The
shared parent marginal is the law's own mass, which a caller's loose
`LawTolerance` can leave far from one. It must have unit mass within `1e-10`, or
the call refuses (`transport_support_failure` /
`joint_sensitivity.incomplete_kernel`). It is then used as read, not
renormalized. The range, the frontier and both axis values share one scale.
Replacements are simplex vertices, so every `Q_i` is a distribution
(`factor_normalization_is_enforced_and_every_stage_reads_one_scale`).

The outcome values `y` are the numeric values of the law's `Y` axis, the
outcome levels the cited joint lists. They are not a declared outcome domain.
So `y_max - y_min` below is the spread of those listed levels: a replacement
kernel can move mass only among them. An outcome level with no mass in the
source still counts if the law lists it.

## Derivation

**Containment.** For `e > 0`, the set `{(1 - eps) P + eps R : eps <= e}` equals
the set at `eps = e`. Write
`(1 - eps) P + eps R = (1 - e) P + e [((e - eps) P + eps R) / e]`. The bracket is
a distribution. So the extremal range over the box is attained at the corner
`eps = e`, and there is no continuous fraction optimization.

**Multilinearity.** Given every other replacement, `psi` is linear in each `R_i`.
Its extrema over the product of simplices are therefore attained at
product-polytope vertices. For a fixed `Q_W >= 0`, the kernel optimum decouples
by stratum. The maximum puts all replacement mass on `y_max` in the active arm
and on `y_min` in the control arm:

    D+(w) = (1 - e_Y) Delta(w) + e_Y (y_max - y_min),   Delta(w) = m(w,1) - m(w,0) at the source,

and then the parent optimum puts `R_W` on `argmax_w D+(w)`:

    U = (1 - e_W) sum_w P_W(w) D+(w) + e_W max_w D+(w).

The lower end is symmetric: use `D-(w) = (1 - e_Y) Delta(w) - e_Y (y_max - y_min)` and take the minimum over `w`. The cost is O(strata × categories). The unchanged one-factor `DiscreteKernelSensitivity` evaluator computes `A = sum_w P_W(w) D+(w)`; the parent stage then gives `U = A + e_W max(max_w D+(w) - A, 0)`. The clamp removes rounding only, since the maximum is at least the average exactly.

At `e_W = 0`, the kernel stage is returned unchanged. A single kernel factor is therefore bit-equal to the one-factor output for every law this route accepts. The one-factor route also accepts laws with parent mass far from one; this joint route refuses them.

**Numerical check (not a proof).** The test
`exact_range_equals_brute_force_vertex_enumeration`
(`crates/antecedent-validate/tests/joint_mechanism_sensitivity.rs`) enumerates
every vertex (fraction corners, every parent vertex, every per-stratum outcome
vertex) on 40 seeded models and agrees with the closed form at 1e-12. It also
checks 8000 random interior points.

**Monotonicity and nesting.** `max_w D+ >= sum_w P_W D+` and
`y_max - y_min >= Delta(w)`. So `U` is non-decreasing in each fraction, and `L`
is symmetrically non-increasing. Nested boxes give nested ranges
(`nested_boxes_give_nested_ranges`, 480 seeded comparisons).

**Tipping.** Take a threshold above the baseline. The set of deviations that
reach it is an up-set of the box. With the parent fraction fixed, `U` is convex
and piecewise linear in the kernel fraction: it is a max over `w` of functions
linear in `e_Y`. With the kernel fraction fixed, `U` is linear in the parent
fraction.

The frontier is a family of axis-parallel lines, not a ray from the origin. Each
line holds the parent fraction at one value of a grid of 1 to 33 points and
searches the kernel fraction on `[0, e_Y]`. No closed-form root is used. Each
line's first crossing is bracketed by bisection, and a resolved line carries a
bracket `[lower, upper]`. The response does not reach the threshold at `lower`
and does at `upper`. "Reaches" is `U >= threshold` above the baseline and
`L <= threshold` below it. `upper - lower <= tolerance`, which lies between
1e-12 and 1e-2. The bracket is the unresolved region.

The bracket is certified against the floating-point evaluation of `U` (or `L`)
by the closed form, the same evaluation that reports the range. It is not
certified in exact arithmetic. When the true crossing lies within a few
rounding errors of `lower` or `upper`, exact arithmetic could place it just
outside the bracket.

On the axes the one-factor analytic values are reported:

- the kernel axis uses `DiscreteKernelSensitivity` on the kernel;
- the parent axis uses it on `P_W` with the outcome values `Delta(w)`, which is
  the one-factor root-mechanism construction.

Tests check that each value lies in its bracket, and that each frontier bracket
is certified by brute-force vertex enumeration as well as by the closed form
(some admissible joint deviation reaches the threshold at `upper`. None does
below `lower`). A threshold below the baseline is symmetric, using `L`.

**Budget.** All charges go to one `antecedent_core::SearchBudget`. It carries
cumulative live-state bytes, a memory cap that is always present, and
cancellation. What is charged:

- **Reading the law.** One operation is charged per parent level, before that
  level's three passes over every cell of the law. The charge carries the byte
  estimate of the factors held for a law of that shape. This is the only
  metered work before the range.
- **The range.** The closed-form range itself is not charged. It costs
  O(levels x categories) on factors already read.
- **Bracketing.** Each bracketing line is charged once at depth 0 on entry.
  Each bisection step is charged at depth equal to its iteration, and each
  resolved line adds its bytes to the cumulative live state.

The proof, formula and provider checks, and the shape bounds, run before the
read and are not charged. The effective memory cap is the smaller of the
declared cap (default 64 MiB, at most 512 MiB) and the execution context's hard
limit.

A stop while reading the law refuses (`transport_budget_cancel` /
`joint_sensitivity.budget`) with its receipt. A stop during bracketing keeps the
exact range and marks the remaining lines `unevaluated`, with the receipt. A
cancelled frontier is not exported, because it does not replay.

## What is claimed

- The range is exact within the declared box-independent contamination class:
  every value in it is attained and nothing outside it is. It is an assumption
  range. It is not a sharp identification claim beyond those assumptions, and it
  is never a confidence interval.
- The claim is conditional on the one-factor checked z derivation and catalog binding,
  which the existing route verifies.
- The guarantee `exact_range_complete_within_declared_contamination_class`
  covers the range only. Sampling uncertainty is not offered by the range
  record, and the sampling method below is paper-inherited.

## Sampling uncertainty

Record `structural.joint_z_transport_sensitivity_interval` covers the Rust and Python functions that
return the endpoint interval. Its coverage records are measured by
the calibration gate (`assurance/measurement/measurement_groups.toml`, over the sample-size grid). The
interval's calibration status reports whether a record matches the current
construction. This section states the composition and its measured scope.

There is one composition: the percentile bootstrap of the exact endpoints,

    [ q_{(1-a)/2}(L*_b),  q_{(1+a)/2}(U*_b) ],

where each replicate is an iid row bootstrap of the cited count table, on the
same stream as the one-factor nominal z interval, and gets its own exact range.

Fix any true deviation `delta0` in the box. On every replicate,
`L*_b <= psi*_b(delta0) <= U*_b`. So the interval contains the pointwise
percentile interval of `psi(delta0)`. Its coverage of `psi(delta0)` is at
least that interval's coverage.

The mathematical containment argument gives a one-sided at-least-nominal target
for a fixed interior deviation if the pointwise percentile bootstrap is
consistent. That consistency is **paper-inherited** and unverified here. The
measured scope is narrower. The zero box is an ordinary two-sided percentile
record. The positive box measures only the upper extremal truth with a
one-sided upper target. No positive-box two-sided claim or empirical coverage
claim for arbitrary interior deviations follows from these records.

References, from abstracts only (the theorem statements were not verified):

- Zhao, Small and Bhattacharya, arXiv 1711.11286, on percentile-bootstrap
  sensitivity intervals with at-least-nominal coverage;
- Fang and Santos, arXiv 1404.3763, on bootstrap failure for maps that are not
  fully differentiable, such as a tied max over `w`. The dominance argument
  above does not need the endpoints themselves to be consistent.

In Rust, call `PreparedZTransport::joint_mechanism_sensitivity_interval`.
In Python, call `antecedent.transport.advanced.joint_mechanism_sensitivity_interval`.
Both return a `JointSensitivityInterval` with its calibration status (iterating
the Python object yields `(lower, upper, coverage_target)`). The range artifact does not carry this
interval. Its consumer refuses an interval added to it. Export the interval
as its own [replayable artifact](joint-sensitivity-interval-artifact.md). No
external truth or arbitrary interior two-sided coverage is claimed.

**How the coverage is measured.** Two records, both measured at the
extremal-vertex truth:

1. **Zero box** (`z_joint_sensitivity_zero_box`). Here the composition is
   exactly the percentile bootstrap, so this is an ordinary two-sided `gated`
   record: level +- 3 MCSE, with the precision floor and ceiling.
2. **Positive box** (`z_joint_sensitivity_positive_box`). This is a
   `one_sided` record with side `upper`. Its truth is `psi(delta0)` at the
   vertex that attains `U` on the true law: the true upper extremal bound, not
   the interior point `delta0 = 0`, which every box contains and which is the
   easiest point to cover. Coverage is scored as containment in the interval,
   whose upper endpoint `q_{(1+a)/2}(U*)` binds. The acceptance is one-sided:
   at least `level - 3 MCSE`, and from 1000 replicates at least the precision
   floor `level - 2 MCSE`. It has no upper band and no ceiling, because
   over-coverage is what a conservative interval claims.

The `one_sided` role is defined in three places:

- `CoverageTally::assert_one_sided` in
  `crates/antecedent/tests/common/measurement.rs`;
- `assurance/measurement/measurement_status.py --check`, which requires each `one_sided` record to
  state `one_sided = { side, target }` and checks each grid point against the
  floor;
- `scripts/collect_coverage_records.py`, which keeps the side and target when
  it merges a record over its grid points.

The non-ignored test
`the_calibration_truths_are_the_extremal_vertex_of_the_true_law` checks the
truth against the exact range on the true law.
`the_one_sided_role_accepts_over_coverage_and_refuses_a_shortfall` checks the
acceptance rule.

## Artifact (version 3)

The artifact is a separate wire from the v2 one-factor artifact. The v2 artifact
is unchanged and refuses version 3. The v3 reader refuses version 2.

**Contents:**

- the embedded baseline point artifact;
- the perturbation definition and limits;
- the exact range with its vertex witnesses;
- the axis tipping points and frontier brackets;
- the optimization receipt;
- the interpretation and the inference claim;
- the declared sampling method (withheld, no interval);
- a premises digest and a separate data digest.

**What the consumer checks, in order:**

1. Stored limits against its own maxima, the producer's 512 MiB memory-cap
   ceiling and its own hard memory limit, and `effective <= declared` for the
   memory cap, all before any work.
2. Both digests.
3. The interval and inference-claim labels.
4. It replays the baseline, recomputes the body under the stored limits and
   effective memory cap, and compares it bit for bit.

**What replay does not protect against:**

- a producer that forges the baseline laws consistently (the point artifact's
  own consumer checks only that its laws reproduce its point);
- a self-consistent but scientifically wrong choice of declared perturbation;
- a re-sealed change of the declared memory cap that stays at or above the
  stored effective cap and within the consumer's maxima. The numbers depend
  only on the effective cap. A producer whose context has a hard limit writes
  an effective cap below the declared one, so replay cannot re-derive the
  declared cap. The premises digest binds it against unsealed edits. The test
  `a_resealed_declared_memory_cap_is_bound_by_the_premises_digest_not_by_replay`
  pins this behaviour.

Replay proves the numbers follow from the stored premises, not that the premises
are right.

Implementation limits are listed in [supported input bounds](../supported-bounds.md).

The endpoint-bootstrap interval has a [separate replayable artifact](joint-sensitivity-interval-artifact.md). It leaves the range artifact unchanged and does not turn an assumption range into a confidence interval.
