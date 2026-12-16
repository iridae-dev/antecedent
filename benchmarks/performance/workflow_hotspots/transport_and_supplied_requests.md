# Transport, supplied inputs and the nested-Markov point pilot

## Initial measurements at `bb69af1c62`

These 3.2.0 measurements use focused optimized native bindings on macOS arm64,
CPython 3.11.5, cached release dependencies, Rust optimization level 2 and thin
LTO. Run [transport](python_transport_terminals.py) and
[supplied requests](python_prepared_requests.py) with `python/tests` on
`PYTHONPATH`. Use `--baseline` on the earlier binding and no flag on the
current one. The second output column is a SHA-256 fingerprint. The remaining
columns give preparation, one fresh call and a run on a retained program.

All timings are microseconds per Python operation including result construction.
Each cell is the median of three process medians. Each process times 11
preparations, then 31 fresh calls and 31 retained runs with the order alternating.
The earlier binding runs 31 fresh calls. Fixtures, export for comparison and
fingerprinting are outside the timer. A dash means no earlier entry point.
The two ratios compare retained runs to current and earlier fresh calls. Small
timing differences across builds or runs on a shared machine are inconclusive.

| Workload | Earlier fresh | Prepare | Fresh | Run | Fresh / run | Earlier / run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bound | 341.08 | 116.83 | 313.58 | 182.38 | 1.72× | 1.87× |
| supplied | — | 70.33 | 231.58 | 157.75 | 1.47× | — |
| range-3 | 115.25 | 31.92 | 127.62 | 87.71 | 1.46× | 1.31× |
| range-101 | 392.71 | 30.04 | 410.75 | 355.33 | 1.16× | 1.11× |
| mechanism, exact | 160.42 | 144.79 | 209.21 | 62.04 | 3.37× | 2.59× |
| mechanism, empirical | 153.83 | 143.92 | 212.42 | 71.83 | 2.96× | 2.14× |
| categorical | 2140.50 | 103.12 | 2241.46 | 2067.88 | 1.08× | 1.04× |
| vector | 525.12 | 82.38 | 636.29 | 493.83 | 1.29× | 1.06× |
| categorical-9000 | 5923.58 | 2741.00 | 6219.38 | 3159.33 | 1.97× | 1.87× |
| vector-6000 | 1108.17 | 261.58 | 1209.21 | 920.92 | 1.31× | 1.20× |
| multi-1200 | 2628.38 | 258.42 | 2681.75 | 2369.75 | 1.13× | 1.11× |
| survival-1200 | 7617.58 | 469.00 | 7638.08 | 7157.08 | 1.07× | 1.06× |
| latent | 323.42 | 104.92 | 368.33 | 257.04 | 1.43× | 1.26× |
| mediation | 396.67 | 85.83 | 450.08 | 336.88 | 1.34× | 1.18× |
| smoother | 236.08 | 108.25 | 225.62 | 166.00 | 1.36× | 1.42× |
| quadratic | 220.29 | 88.00 | 251.92 | 162.67 | 1.55× | 1.35× |
| band | 1815.75 | 112.79 | 1801.83 | 1694.67 | 1.06× | 1.07× |
| fixed | 253.33 | 112.25 | 295.79 | 167.50 | 1.77× | 1.51× |
| constancy | 225.29 | 95.38 | 314.08 | 199.42 | 1.57× | 1.13× |
| review-transport | 232.83 | 300.25 | 287.50 | 66.38 | 4.33× | 3.51× |
| review-prior | 301.79 | 393.67 | 377.25 | 72.42 | 5.21× | 4.17× |
| review-policy | 499.25 | 362.71 | 517.42 | 196.62 | 2.63× | 2.54× |
| pilot-saturated | — | 87.62 | 139.83 | 111.62 | 1.25× | — |
| pilot-projected | — | 71.71 | 5906.62 | 5869.83 | 1.01× | — |

Repeated reviews benefit most from retained verification. They run 2.54–4.17×
as fast as the earlier fresh calls. On 9,000 categorical rows, the
retained run takes 3.16 ms compared with 5.92 ms earlier. The constrained
likelihood fit takes almost the same time either way. Its optimizer still
executes on every call.

There is a cold-call cost. Some routes now dispatch preparation and execution
through separate interruptible native workers. For example, a fresh constancy
test rose from 225 to 314 µs, while a retained run took 199 µs. A fresh exact
mechanism sensitivity call rose from 160 to 209 µs, while a retained run
took 62 µs. Use the retained path when repeating a declaration. These
measurements do not establish an improvement on every first call.

## What the rows include

- The bound transport row starts from a prepared analysis and preserves the
  admissible decision rules and exportable causal binding. The supplied row
  compares preparation plus execution to reuse of an ordinary contract. It
  reports a point under supplied assumptions and has no bound-analysis
  authority. Both rerun support checks. The additive assumption ranges use
  3 and 101 grid points. The two mechanism rows retain a completed Z-transport
  baseline for exact and empirical inputs. A later estimate on the stage
  leaves the retained baseline unchanged.
- The treatment fixtures include 9 and 9,000 categorical rows and 6 and
  6,000 vector rows. The larger cases reuse a single-thread execution policy
  even on the fresh path. Multi-level treatment and observational survival use
  1,200 rows with fixed fold seeds. Latent class and nonlinear mediation use
  their closed-form fixtures with zero bootstrap replicates. The 201-row dose
  grid includes the smoother, an exact quadratic premise, and a bias-aware
  fit with 500 declared multiplier replicates and seed 7. Numerical work,
  publication and artifact sealing still occur at execution.
- Fixed-population temporal counterfactuals retain their original histories
  and mechanisms. Effect constancy uses correlated partitions. The three
  advisory reviews verify the original effect-constancy evidence at preparation,
  then recompute the declared contrast, prior ranking or policy review.
  Existing fresh reviews call the original direct consumers. Prepared reviews
  also enter the published support gate on every run. Agreement on admitted
  examples does not grant transport identification, transfer authority or
  policy generalization.
- The likelihood pilot compares the original published Rust entry to the
  retained program on two 16-cell observational tables. Uniform counts permit
  the saturated fit. One perturbed cell requires constrained fitting. The
  report separates identification, likelihood and inference standing. This
  point comparison makes no interval claim.

## Checks and API

All 21 common rows matched the earlier binding's signatures. The harness
compares exported bytes where available, including both transport ranges,
and exact JSON for full reports without exports. For bound decisions it
also compares both identities. For the new supplied route it compares the
identity and a utility, and the tests compare all three utility values by
float bits. Both pilot rows compare every reported field. The independent
direct dose-grid oracle checks the compiled band's numerical bits and
artifact bytes, also under a different execution seed.

Use the existing arguments with `transported_response.prepare` or
`prepare_supplied`, `transport.sensitivity.prepare`, and the estimated stage's
`prepare_mechanism_sensitivity`. Treatment, observational survival, latent
class, nonlinear mediation and dose-grid modules expose `prepare`. The
quadratic declaration uses `dose_grid.prepare_quadratic`. Temporal operations
use `temporal.prepare_effect_constancy` and
`temporal_counterfactual.prepare_fixed_population`. The advisory review module
offers `prepare_transport_diagnostic`, `prepare_prior_ranking` and
`prepare_policy_review`. The point pilot uses
`transport.advanced.prepare(advanced.binary_nested_markov_pilot, graph=..., regimes=...)`.
Each handle has `run()`. An execution override changes physical controls while
the retained declaration keeps its fold or band seed. These are preparation
entry points for the current families. Root composition remains a separate
part of Y-16.

## Follow-up on one-shot calls

Effect constancy and assumption ranges now send a validated declaration
straight to the native one-shot function. The Python entry and the prepared
entry share validation and result handling. The one-shot entry avoids
constructing a Python execution policy and program handle for a single call.
The numerical kernels, diagnostic reports and publication gates are unchanged.

[Run the paired check](python_fresh_dispatch.py) with `python/tests` on
`PYTHONPATH`. Each process alternates 151 calls per path on the same optimized
binding. Explicit means a new Python preparation followed immediately by
`run()` on each iteration. Fresh means a direct one-shot call. The earlier
column uses `--baseline` against the pre-retention binding. Each cell is the
median of five process medians, in µs. Process order alternated between
builds. All five exported-byte SHA-256 fingerprints matched across builds.

| Operation | Earlier | Explicit | Fresh | Explicit minus fresh |
| --- | ---: | ---: | ---: | ---: |
| vector | 405.46 | 449.08 | 450.62 | -1.54 |
| vector-6000 | 982.04 | 1062.83 | 1067.12 | -4.29 |
| constancy | 189.62 | 247.96 | 233.17 | 14.79 |
| range-3 | 90.38 | 109.75 | 97.67 | 12.08 |
| range-101 | 329.04 | 357.71 | 339.96 | 17.75 |

The vector rows are controls. The original implementation remains in place
because the alternate Python dispatch changed median time by less than 1%.
All five trials favored direct Python dispatch for constancy and both range
sizes. These changes recover part of the one-shot cost. The earlier binding
still completed all five fresh calls faster in this comparison. The current
Rust constancy and vector entries still use separate interruptible workers
for lowering and fitting. Z-transport mechanism sensitivity already dispatches
directly to its single stage method, so this Python change cannot remove
its extra worker either.
