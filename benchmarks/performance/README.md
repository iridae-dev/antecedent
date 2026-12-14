# Focused performance investigation

These probes diagnose performance results. They are not a full control,
hardware, row-capacity or exact-capacity grid. Generated measurements, timing
dumps and local reports belong under `benchmarks/performance/investigations/`,
which is ignored by Git; retain the reusable harness and tests in the repository.

The [bit-identical performance comparisons](bit-identical-optimizations.md)
record before/after runs for optimization work and reruns of affected controls
from the [hot-path baseline registry](../../benches/baselines/baselines.toml).
The [3.2.0 review](3.2.0-review.md) records matched reruns on the combined
release branch and the grouped forest accuracy review.
The [3.2.0 follow-up](3.2.0-follow-up.md) records the shared bootstrap and QR
reruns, including temporal pulse and the 32-column public fits, and the tiered
NOTEARS comparison. The [MCMC performance report](mcmc-performance.md) records
paired timings and exact replay checks. The [compiler efficiency report](compiler-efficiency.md)
records expression lowering, allocation counts, and end-to-end route timings.
Each report identifies the comparison builds for its measurements.
The [shared primitives report](3.2.0-shared-primitives.md) records the six
correctness fixes, their historical verification scope, and independent
before/after benchmarks and exact-output checks for the consolidations.
The [numerical overflow report](3.2.0-numerical-overflow.md) records the
three follow-up fixes, independent release replays, and additional reproductions.
The [wider numerical range report](3.2.0-wider-numerical-range.md) records the fixes from the
follow-up scan, their independent replays, and paired native timings.

First check that the intended Python environment imports the checkout:

```sh
python/.venv/bin/python -c 'import antecedent, antecedent._native; print(antecedent.__file__); print(antecedent._native.__file__)'
```

For an editable checkout, rebuild/install the matching optimized extension:

```sh
env -u CONDA_PREFIX UV_CACHE_DIR=/tmp/antecedent-uv-cache VIRTUAL_ENV="$PWD/python/.venv" python/.venv/bin/maturin develop --release --manifest-path python/Cargo.toml --no-default-features -j 4
```

When repairing an already installed editable environment with its dependencies in
place, add `--skip-install` to rebuild the extension in place. This avoids invoking
the package installer; verify imports and run the workflow tests afterward.

The Python probe includes complete bootstrap or Gaussian posterior uncertainty.
It fails on import errors, cancellation, early stopping, incomplete replicate/draw
counts or failed known-truth checks. One declared warmup precedes each cell;
every measured repeat, native stage time, effort count and extension hash is
retained. A portable posterior fingerprint is computed after the timed repeats.
Use the same `development` feature setting for both builds and check reported
`would_refuse` entries when running with it. A `prepared_estimate` is the existing public operation, with its actual
work measured; it is not assumed to be a zero-refit lookup. Unavailable native
counters are listed explicitly rather than supplied as invented zeros.

```sh
python/.venv/bin/python benchmarks/performance/python_workflows.py --rows 10000 --threads 1 --repeats 7 --bootstrap 199 --draws 400 --output /tmp/python-n10000-t1.json
```

Add `--profile /tmp/prepared.prof --profile-repeats 1000` to profile additional
complete prepared Bayesian calls after the timed cells. Inspect with
`python/.venv/bin/python -m pstats /tmp/prepared.prof`. Profiler times identify
costs; use the unprofiled samples for performance comparisons.

To compare the public payloads for connected staggered DiD imputation,
unbalanced Sun–Abraham, causal forests, full Bayesian refutation and linear
omitted-variable-bias sensitivity, run the same harness once with each build
installed. The first run writes the reference bytes. The second fails if any
payload differs. Use matching Python dependencies and build features.

```sh
python benchmarks/performance/compare_specialist_artifacts.py /tmp/specialist-before
python benchmarks/performance/compare_specialist_artifacts.py /tmp/specialist-after --compare /tmp/specialist-before
```

Pass `--timing-repeats 9` to time the original public fixtures and retain
every elapsed sample in `timings.json`. The first fit warms each fixture and
provides its reference payload. Each timed fit must reproduce those bytes.
Serialization runs outside the timing interval.

Rust first-answer benchmark IDs bind row and thread counts. Its existing control
uses 199 bootstrap replicates and 400 posterior draws at rows >= 10000.

```sh
cargo bench -p antecedent --bench user_path --no-run
USER_PATH_N=10000 USER_PATH_THREADS=1 target/release/deps/user_path-<hash> --bench user_path_dag_ate_bayesian_laplace --sample-size 20 --warm-up-time 0.5 --measurement-time 2
```

Compile before measuring; run the built executable directly when collecting
process RSS. `time cargo bench` can report the compiler's peak. Keep thread,
row, uncertainty, seed and fixture settings matched across versions. A 10000-row
run and a 100000-row run are different cells, not a regression comparison.

The discovery benchmarks explicitly fund the requested admission-pool workers.
PCMCI checks complete serial/parallel scientific output agreement before timing.
`ci_search` retains all five wall-clock samples and reports their median.
It uses production kernel/cache settings; set `CI_SEARCH_REFERENCE=1` for the
original scalar, uncached CI route. Graph decisions and CI counts must agree;
floating-point score digests can differ within the numerical tolerance.

Set `CI_SEARCH_NOTEARS=1` to run the NOTEARS fixtures instead. Run the same
optimized development build configuration on each revision and compare the
`NOTEARS_BITS` lines byte for byte. The benchmark includes unrestricted
controls and 32- and 64-variable graphs with one variable per tier.

```sh
CI_SEARCH_NOTEARS=1 cargo bench -p antecedent-discovery --features development --bench ci_search
```

For wider public Python models, add `--covariates 30 --family gaussian_bayes`.
This exercises a 32-column regression and retains the complete result and all
posterior draws. Keep width matched in comparisons.
Use `--covariates 30 --family bootstrap` for the wide bootstrap comparison in
the 3.2.0 follow-up.

Gaussian prepared ATEs retain an immutable design and its Gaussian sufficient
statistics, not a posterior result. Every call resolves the current prior and
regenerates its requested draws. Changed values, validity, masks, weights or
schema invalidate the source binding; changed inference configurations start a
new workspace. `exec.design.cached` makes a reused design observable. This
retention charges buffer capacities and metadata against the cache byte cap,
including Python's default 4 MB cap, with one bounded-shape entry per handle.
Finite execution-memory/admission policies use the ordinary path. It does not claim reuse across new-data refreshes or arbitrary
retargets. Linear prepared calls also keep the checked design for the identical
immutable table binding. Eligible OLS bootstraps prepare an orthonormal QR basis,
accumulate exact resample multiplicities, and solve the small conditioned system.
Rejected preparations and replicates use the original coefficient-only pivoted
QR. The resampling law, replicate count and rank-failure accounting are unchanged.

The capability matrix adds logit Laplace, Gaussian HMC, cross-fitted DML,
nonlinear dose grids, cyclic joint interventions and shared-world counterfactuals,
nonlinear interventional fitting and refresh, cyclic identification/oracle
discovery, ODE trajectories, OU stationary laws, bounded constraint solutions,
and artifact replay including a fresh CPU process. Each capability has its own
known-truth checks, dimensions and effort record. A failure aborts the run.
`--threads` controls the static fitting cases; other cases explicitly record
that they use their public API's default thread policy.

```sh
python/.venv/bin/python benchmarks/performance/capability_workflows.py --validate --output /tmp/capability-preflight.json
```

The default invocation only lists capabilities. `--validate` executes correctness
preflight without collecting timings. After builds and preflight finish, use
`--measure --repeats 9 --output benchmarks/performance/investigations/capabilities.json`
on a quiet machine. Keep before/after cases and dimensions matched and retain
every repeat. HMC reports its actual draws, including the backend's publication
floor. Cold, prepared, refresh, replay and process-startup cells are separate;
the prepared cyclic lanes can reuse fitted/precomputed products. Artifact
creation and Python result construction belong to their complete public calls.

This is a diagnostic matrix, not full performance acceptance for every
family. The existing `user_path` and `transport` Rust benches remain separate
controls; temporal/panel inference, transport, matching, mediation and posterior
response grids need their own representative workload sizes. No aggregate score
substitutes for a capability's own correctness and effort checks.

The ignored Rust `prepare::design_measurement::measure_direct_design` test
provides an isolated preparation comparison. Compile before running it. The
probe requires `CLASSIC_MEASURE=1`; `CLASSIC_REVERSE=1` reverses reference/candidate
order. It is a diagnostic probe, not release calibration or evidence of a
performance improvement on its own.

The [grouped causal forest benchmark](grouped-causal-forest.md) records
pointwise bias, experimental coverage, runtime and bit equality. The
[prepared Bayesian sampler benchmark](sampler-compilation.md) records panel and
cyclic fit timing and serialized replay.
