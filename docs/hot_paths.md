# Designated hot paths

Index of designated hot paths with Criterion bench targets, baseline docs,
allocation/memory contracts, and owning crates.

| Hot path | Owner crate | Bench | Baseline | Allocation / memory contract |
|----------|-------------|-------|----------|------------------------------|
| Sample gather | `antecedent-kernels` | `gather` | [gather.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/gather.md) | Dispatch entry; no per-index heap |
| Kernel reductions | `antecedent-kernels` | `reductions` | [kernel_reductions.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/kernel_reductions.md) | Reuse out/table buffers; scalar↔portable differential |
| Graph reachability | `antecedent-graph` | `traversal` | [graph_traversal.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/graph_traversal.md) | Reusable `GraphWorkspace` |
| d-separation | `antecedent-graph` | `dseparation` | [dseparation.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/dseparation.md) | Batch / witness APIs; workspace reuse |
| Adjustment search | `antecedent-identify` | `adjustment` | [adjustment.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/adjustment.md) | Minimal-set enumeration budgets |
| Partial correlation batch | `antecedent-kernels` / `antecedent-stats` | `partial_correlation` | [partial_correlation.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/partial_correlation.md) | Reusable `ParCorrWorkspace` |
| PCMCI discovery | `antecedent-discovery` | `pcmci` | [pcmci.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/pcmci.md) | LaggedFrame + DiscoveryWorkspace; no per-CI plan rebuild |
| CI / orientation | `antecedent-stats` / `antecedent-discovery` | `ci_framework`, `orientation` | [ci_orientation.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/ci_orientation.md) | Batch CI; mask complete-case |
| Propensity bootstrap | `antecedent-estimate` | `propensity_bootstrap` | [propensity.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/propensity.md) | Workspace buffer reuse across replicates |
| Progressive estimate execute | `antecedent` | (conformance) `latency_tiers` | — | StageClock + ProgressSink + `StageResultSink` payloads; effort on `ExecutionPerformanceRecord` |
| Cancel mid-bootstrap | `antecedent-estimate` / `antecedent` | (conformance) `latency_tiers::cancel_mid_bootstrap_yields_partial_not_silent_full` | — | Soft partial SE; `cancelled` flag; no silent full result |
| Adaptive bootstrap | `antecedent-estimate` / `antecedent` | (conformance) `latency_tiers::adaptive_bootstrap_pin_stable_count_and_se`, `production_replicates` | — | Opt-in only (`ExecutionContext::production` and `for_tests` both evaluate the full request). When enabled, the stop is a Monte Carlo error bound, not a convergence heuristic: after `AdaptiveBootstrapBudget::required_replicates()` successes (`max(min_replicates, ⌈1 + 1/(2ε²)⌉)`, the count at which the relative MC SE of a bootstrap SE, `≈ 1/√(2(B−1))`, is `≤ ε`); `early_stopped` + actual `bootstrap_replicates_ok` |
| Adaptive Bayesian draws | `antecedent-estimate` / `antecedent` | (conformance) `latency_tiers::adaptive_draws_preserve_exact_nig_count_and_width` | — | Opt-in only. When enabled, Laplace MVN redraws stop once the effect-draw ESS reaches `ess_target`; `early_stopped` + actual `n_draws` |
| Prepared re-estimate | `antecedent` | (conformance) `prepared_analysis` | — | Compile-once `PreparedStudy`; identify-once cache (`exec.identify.cached`); temporal response caches `I(h)` per requested horizon; schema-gated refresh; 2nd shot skips compile and identification |
| Discover-once / estimate-many | `antecedent` / Python | (conformance) `latency_tiers::discovered_graph_builds_under_every_latency_tier`, `test_accepted_graph` | — | Python `prepare` / `analyze` refuse an unexecuted discovery configuration and name `ant.discovery.discover` (the Rust builder cannot express the combination); `AcceptedGraph` version stable across estimate clicks |
| Shared estimate→refute workspace | `antecedent` | (conformance) `shared_workspace` | — | `StaticEstimateWorkspaces` for linear / propensity / AIPW across estimate→refute |
| Interactive graph×effect subsample | `antecedent-estimate` / `antecedent` | (unit) `envelope::interactive_subsample_mass_accounting_honest`; (conformance) `response_facade::interactive_graph_posterior_*`, `response_facade::interactive_bayesian_*` | — | Identified atoms left out of the subsample are never fit (DBN-posterior envelopes fit first and leave them out of the mixture). Every subsampling path reports their mass as `subsampled_out_mass` (not unidentified, not unevaluable) and stays `GraphDependent`: the Frequentist graph-posterior ATE in its envelope diagnostic, graph-posterior responses on `StructuralResponseMixture`, and the Bayesian graph-posterior, DBN-posterior and CPDAG/PAG class envelopes on `CausalPosterior` (and its artifact). The `estimate.envelope.interactive_subsample` diagnostic lists the skipped atom keys and where their mass is reported |
| Arrow CDI interactive estimate | Python / `antecedent-data` | (conformance) `test_arrow_interactive_smoke` | — | PyArrow tables enter through CDI whenever `try_as_arrow_c_columns` succeeds (no population kwargs); pandas/dict go through `as_columns`. A study, rebind or click retains its data, so Arrow buffers are copied once into owned storage (a writable NumPy alias behind an Arrow array cannot change a retained study); that copy, like the NumPy copy of dict/pandas columns, is funded from the `Execution` memory pool before it is made and the lease is held by the retained table itself, whatever its column types, until the last holder drops (`CausalResourceError` when `memory_bytes` cannot fund it); only the `load_float64_arrow_c_columns` probe, `refute` on supplied data and `table(..., borrow=True)` borrow. `latency=interactive` is the intended consumer, not a gate on the ingest path |
| Post-ID column projection | `antecedent-data` / `antecedent` | (conformance) `projection_wide` | — | Wide sheet → gather T/Y/Z only; ATE matches; `exec.project.columns` diagnostic |
| Batch multi-query | `antecedent` / Python | (conformance) `batch_analysis`, `test_analyze_many`; (integration) `batch_analyze_many` | — | One table ingest, N AverageEffect queries; identical cross-fitted propensity/outcome fits shared across queries; bit-identical to solo |
| Refute second click | `antecedent` / Python | (conformance) `refute_second_click`, `test_prepared_refute_second_click` | — | Prepared estimate then `refute(suite)`; ATE frozen; validation replaced |
| Matching index | `antecedent-stats` | `matching` | [matching.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/matching.md) | Exact at any size: sorted search for 1-d absolute distance, k-d tree for Euclidean (bounded by the `ExecutionContext` memory limit and cancellation); `O(n)` index memory and `O(k)` per-query candidates; retain index on compatible fits |
| m-separation / PAG orient | `antecedent-graph` / `antecedent-discovery` | `mseparation`, `pag_orientation` | [pag.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/pag.md) | Sparse + stress fixtures |
| RPCMCI / temporal mediation | `antecedent-discovery` / `antecedent-estimate` | `rpcmci`, `temporal_mediation` | [regime_mediation.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/regime_mediation.md) | Multi-env plans must not clone sibling series |
| Shapley attribution | `antecedent-attribution` | `shapley` | [shapley.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/shapley.md) | Coalition cache; exact size gates |
| Design ranking / state append | `antecedent-design` / `antecedent-state` | `design_rank`, `state_append` | [design_state.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/design_state.md) | MonteCarloBudget; CacheBudget refuse |
| Laplace GLM fit | `antecedent-prob` | `laplace_glm` | [laplace_glm.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/laplace_glm.md) | `LaplaceWorkspace` grow-only reuse (asserted in bench) |
| HMC GLM fit | `antecedent-prob` | `hmc` | [hmc.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/hmc.md) | `LaplaceWorkspace` grow-only reuse (asserted in bench); `--test` smoke is not a publication gate |
| MCMC diagnostics | `antecedent-prob` | `mcmc_stats` | [mcmc_stats.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/mcmc_stats.md) | Per-statistic Geyer / rank-normalized R̂ (no FFT) |
| GCM interventional sample | `antecedent-model` | `sample_overlay` | [sample_overlay.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/sample_overlay.md) | `MechanismWorkspace` grow-only reuse (asserted in bench) |
| Linear-Gaussian counterfactual | `antecedent-counterfactual` | `counterfactual_batch` | [counterfactual_batch.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/counterfactual_batch.md) | Full-column and `unit_rows` predict; streaming ≡ retained |
| Program-executed interventional sample | `antecedent-model` | `policy_sampling` | [policy_sampling.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/policy_sampling.md) | One `ExecutionContext` and `MechanismWorkspace` across draws (asserted in bench); a value-program policy costs at most 1.1x a plain draw (asserted in bench) |
| Program-executed counterfactual | `antecedent-counterfactual` | `counterfactual_batch` | [counterfactual_batch.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/counterfactual_batch.md) | Outcomes-only streaming ≡ retained bit for bit; the time a value program adds is at most 6x the same expression as a direct loop (both asserted in bench) |
| Batch coalition noise replay | `antecedent-model` | `noise_replay` | [noise_replay.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/noise_replay.md) | Model borrowed, never cloned; one replayer scratch footprint across coalitions; at most 1.1x the per-draw model-cloning baseline (asserted in bench) |
| Posterior functional eval | `antecedent-estimate` | `posterior_functional` | [posterior_functional.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/posterior_functional.md) | Eval workspace grow-only reuse (asserted in bench) |
| Kennedy response curve | `antecedent-estimate` | `response_interference` | [response_interference.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/response_interference.md) | O(n)/fold GAM predictions (additive offset hoist); allocation-free `predict_row`. Same fixture with opt-in simultaneous band (`kennedy_curve_n4k_grid5_simultaneous`: explicit bandwidth + 100 wild-multiplier replicates) |
| Temporal dose × horizon response | `antecedent-estimate` / `antecedent` | `temporal_response` | [temporal_response.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/temporal_response.md) | Prepare-once identification/indexer; multi-horizon estimate reuses fitted lag design across doses |
| Bayesian temporal response / sustained window | `antecedent-estimate` | `temporal_response` | [temporal_response.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/temporal_response.md) | Retain grid-sized response summaries or draw-sized window effects; shared moving-block resamples across mechanisms; prepared identification outside fit |
| Bayesian temporal mediation | `antecedent-estimate` | `temporal_mediation` | [regime_mediation.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/regime_mediation.md) | Two prepared designs and reusable posterior workspace; composed output retains four quantities per draw |
| Randomized interference MC | `antecedent-estimate` / `antecedent-stats` | `response_interference` | [response_interference.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/response_interference.md) | `AssignmentSampler` buffer reuse; O(n+clusters)/draw; validate network once |
| Temporal Pulse / Sustained without replicates | `antecedent-estimate` / `antecedent` | `temporal_zero_replicates` | [temporal_zero_replicates.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/temporal_zero_replicates.md) | Dependence-aware block length (score refits + Politis–White scans, O(n^1.5)) only when replicates are drawn; the rule length otherwise; refuters reuse the published length |
| Transport identify / catalog / eval / bootstrap | `antecedent` / `antecedent-identify` / `antecedent-expr` | `transport` | [transport.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/transport.md) | Identification by graph width and district count; catalog search by regime count; exact evaluation by joint cardinality; empirical-table bootstrap cost. Inspection stays off this path. |
| Recipe resolution / route selection | `antecedent` | `user_path` (`recipe_axis_product_enumerate`, `recipe_resolve_all_coordinates`, `recipe_classify_all_coordinates`, `recipe_supported_cells_enumerate`, `recipe_construction_units_enumerate`, `recipe_coordinate/<family>`) | [compiled_routes.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/compiled_routes.md) | Data-free: `support::recipe` resolves every axis coordinate (the product of the query, graph-class, matrix-structure, inference and validation axes, 4,320 today) without data; one representative coordinate per route family; the route a study runs on its data is read by `Study::compile` (`route_family/*/compile`). No allocation assertion |
| Compile plus execute per route family | `antecedent` | `user_path` (`route_family/{static_adjustment,temporal,mediation,gcm_attribution,graph_posterior,graphless,construction}/{compile,study_run,compiled_execution}`) | [compiled_routes.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/compiled_routes.md) | One representative study per family through `Study::compile`, `Study::run` and `CompiledExecution::run`; fixture built outside the timed loop; the lowered route is printed once per family. `construction` is the mechanism-refit bootstrap of a change attribution |
| Replicate and draw loops | `antecedent` | `user_path` (`replicates/{ate_bootstrap,temporal_bootstrap,graph_posterior_bootstrap,attribution_bootstrap,ate_laplace_draws,graph_posterior_conjugate_draws,attribution_bayesian_draws}/{small,medium}`) | [compiled_routes.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/compiled_routes.md) | Throughput is the replicate or draw count, so the per-replicate cost reads directly. `attribution_bootstrap` and `attribution_bayesian_draws` run `attribute_replicates` (bootstrap counts and Dirichlet row weights) and the `mechanism_refit_reference` of the checked attribution |
| Compiler overhead vs raw estimator | `antecedent` | `user_path` (`compiler_overhead/{raw_prepare,raw_fit_bootstrap<R>,compiled_compile,compiled_prepare,compiled_estimate_prepared,compiled_estimate_retained,compiled_study_run,compiled_execution_run}`) | [compiled_routes.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/compiled_routes.md) | The same propensity-weighting bootstrap fit through `PropensityWeighting::fit` and through each stage of the compiled path; the difference is what the compiler adds. Raw fit reuses `PropensityEstimationWorkspace` (asserted in `propensity_bootstrap`) |
| User-path latency with refutation | `antecedent` | `user_path` (`user_path_refutation/{average_derivative_bayesian,directional_derivative_bayesian,pulse_window_bayesian,temporal_mediation_bayesian,counterfactual_bayesian,counterfactual_class_bayesian,interference_ht_hajek,interference_cluster_neyman,front_door_curve_bayesian,front_door_curve_frequentist,admg_functional_bayesian,admg_functional_frequentist,path_specific_bayesian,path_specific_frequentist}/{full,cheap}`) | [user_path_refutation.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/user_path_refutation.md) | One analysis per route at library defaults with the Full and the Cheap refutation suite, at the base row count of the route's measurement test; `Study::run` latency including refutation. Re-record with `scripts/record_user_path_refutation.py --run` |
| Cross-fitted neural nuisances | `antecedent-learn` (feature `ml-neural`) | (example) `neural_crossfit_benchmark` | [neural_crossfit.md](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/neural_crossfit.md) | Fold assignment plus each fit-and-predict pass, including the Burn adapter's fold materialization and prediction transfer back to row order; a timing baseline, not a Criterion gate |
| Release workload allocations | `antecedent` | `cohesion_allocations` | — | Native allocator accounting of fixed release workloads; no speedup claim, none published |
| DBN-posterior Pulse | `antecedent` | `dbn_posterior_pulse` | — | DBN-posterior Pulse query end to end; none published |
| Transport measurement | `antecedent` | `transport_measured` | — | Allocator bytes and calls, live-byte peak and resident peak of the `transport_statistical` example; writes `measurement.json`, timing stays with `transport` |
| Threaded Shapley | `antecedent-attribution` | `parallel_shapley` | — | Coalition values and per-unit rows on worker threads; serial and threaded runs bit-identical (unit-tested) |
| Inverse query / EVSI / exact ranking | `antecedent-design` | `inverse_evsi` | — | Finite inverse query, EVSI evaluation and exact-objective ranking without per-constraint, per-candidate or per-draw rebuilds |
| CI search | `antecedent-discovery` | `ci_search` | — | PC and PCMCI+ / LPCMCI contemporaneous phases; prints CI-test count and a digest of the links per thread count |
| FCI search | `antecedent-discovery` | `fci_search` | — | One complete `Fci::run` with an omitted common cause; median of retained repeats and the CI-test count |
| Propensity bootstrap measurement | `antecedent-estimate` | `propensity_bootstrap_measured` | — | Allocator and resident-set measurement of the `propensity_bootstrap` fit; timing stays with the Criterion bench |
| Surgical graph rebuild | `antecedent-graph` | `surgery` | — | `Admg::copy_filtered` as IDC removes incoming edges of intervened nodes |
| Temporal unfold | `antecedent-graph` | `unfold` | — | Temporal unfold and materialize |
| HMC logistic fit | `antecedent-prob` | `hmc_logistic` | — | One complete `fit_hmc_glm` including the ESS, split-R̂ and divergence gate; median of retained repeats |
| Laplace GLM measurement | `antecedent-prob` | `laplace_glm_measured` | — | Allocator and resident-set measurement of the `laplace_glm` fit; timing stays with the Criterion bench |
| Dense layout crossover | `antecedent-stats` | `blas_layout` | — | Reference loop against `faer` across worker counts and storage layouts, each checked against an independent reference; output in the format of `engineering/blas_layout/layout.toml` |
| Linear algebra | `antecedent-stats` | `linalg` | — | faer substrate microbenchmarks |
| Spatial matching index | `antecedent-stats` | `matching_spatial` | — | Bounding-box tree against split-plane tree and linear scan; every index checked against the scan's donors and distance bits first |
| Portable dense kernels | `antecedent-stats` | `portable_layout` | — | Four dense kernels on borrowed vector/bitmap views or `ColumnMajorDesign` |
| Refuter replicate loops | `antecedent-validate` | `refuters` | — | Replicate throughput of the effect refuters per thread count; prints the bits of each report's numbers |

## Development feature

A release build refuses a route that has no current verification record, so the `antecedent`
benches that run studies (`user_path`, `staged_handle`, `temporal_zero_replicates`,
`transport`) must be built with the development feature to measure every route:

```bash
cargo bench -p antecedent --features development --bench user_path
```

A development build runs each route and lists what a release build would refuse; the timed
work is the same.

## Smoke commands

The `benches` section of `scripts/gate_release.sh` smokes every bench target of
the workspace in one cargo invocation (`--test` mode); a pull request that
touches no bench file or `[[bench]]` entry skips it. To smoke one target:

```bash
cargo bench -p antecedent-kernels --bench gather -- --test
cargo bench -p antecedent-kernels --bench reductions -- --test
cargo bench -p antecedent-graph --bench traversal -- --test
cargo bench -p antecedent-graph --bench dseparation -- --test
cargo bench -p antecedent-identify --bench adjustment -- --test
cargo bench -p antecedent-kernels --bench partial_correlation -- --test
cargo bench -p antecedent-discovery --bench pcmci -- --test
cargo bench -p antecedent-attribution --bench shapley -- --test
cargo bench -p antecedent-design --bench design_rank -- --test
cargo bench -p antecedent-state --bench state_append -- --test
cargo bench -p antecedent-estimate --bench response_interference -- --test
cargo bench -p antecedent-estimate --bench temporal_response -- --test
cargo bench -p antecedent-prob --bench laplace_glm -- --test
cargo bench -p antecedent-prob --bench hmc -- --test
cargo bench -p antecedent-prob --bench mcmc_stats -- --test
cargo bench -p antecedent-model --bench sample_overlay -- --test
cargo bench -p antecedent-counterfactual --bench counterfactual_batch -- --test
cargo bench -p antecedent-model --bench policy_sampling -- --test
cargo bench -p antecedent-model --bench noise_replay -- --test
cargo bench -p antecedent --bench staged_handle -- --test
cargo bench -p antecedent --bench user_path -- --test
cargo bench -p antecedent --bench temporal_zero_replicates -- --test
cargo bench -p antecedent --bench transport -- --test
```

Absolute timings in baseline files are machine-class references (Apple M1). A record whose
numbers no longer describe the code path carries `reestablish = true` and a
`reestablish_reason` in `benches/baselines/baselines.toml`; `python3
scripts/gate_hot_path_baselines.py --reestablish` lists them. The marker never fails the gate;
re-measuring a record replaces its numbers and removes the marker.
CI does not compare absolute timings with them: `scripts/gate_hot_path_baselines.py` checks only
that each linked baseline file exists and records a wall time or the statement "none
published", because shared runners cannot enforce M1 times. Comparing
Criterion means with the documented budgets is a manual step on the reference
machine (`GATE_CRITERION_MEANS=1`), and a regression beyond a budget is
reviewed by hand, not blocked automatically. Only rows marked "asserted in
bench" carry an allocation assertion; other rows record a baseline without
one. Relative regressions are checked separately: a pull request labelled `perf`
runs the `bench-regression` CI job, which benchmarks the gather, reductions,
traversal, d-separation, adjustment and PCMCI targets at the base and the head
commit in one job and fails when the head is more than 25% slower beyond noise
(`scripts/bench_regression.py`). Every baseline file carries an `Established`, `Machine class` and `Commit`
line (`scripts/gate_hot_path_baselines.py` requires them); where the original
measurement did not record one, the line says so and gives what version-control
history supports: the commit that added the file and its date, never a guessed
machine or measured commit.

## Python↔Rust ingest overhead

The Criterion table above measures Rust hot paths. For choosing among **dict /
pandas / Arrow** inputs on the Python facade, run the local sanity script
(not a merge gate; absolute ms are machine noise):

```bash
python examples/python/bench_python_overhead.py
python examples/python/bench_python_overhead.py --smoke   # few iters
```

The printed table has columns `workload`, `format`, `iters`, `ingest_ms`,
`total_ms`, `native_est_ms`. `ingest_ms` times `try_as_arrow_c_columns` /
`as_columns` alone; `total_ms` is the end-to-end `analyze` (or PCMCI)
call; `native_est_ms ≈ total_ms − ingest_ms` (ingest also runs inside the
call, so treat it as a lower bound on non-ingest work).

How to read it alongside the Arrow CDI row above:

- Prefer **Arrow** (CDI) for interactive / hot-loop estimates when you
  already hold a PyArrow table — one ownership copy per column, no Python
  conversion. Zero-copy borrowing is an explicit `table(..., borrow=True)`.
- Prefer a **dict of float64 NumPy arrays** when you control the producer and
  want minimal Python conversion without an Arrow dependency.
- **pandas** is correct and convenient, but `as_columns` / `to_f64` copies;
  avoid re-wrapping the same frame on every click in a tight loop when
  ingest shows up as a large share of `total_ms`.

Besides the two ingest workloads, the script times the compiled routes through the Python
API on the same fixed fixtures (`--workload routes`, included in `both`): static adjustment,
temporal pulse, mediation, change attribution (fitted model, Bayesian draws and bootstrap
replicates), graph posterior and the graphless association. Each reports `prepare_ms`
(`ant.prepare`), `estimate_ms` (`estimate()` on the prepared handle) and `total_ms`
(`ant.analyze`), which mirror the Rust `route_family` and `replicates` groups, so the Python
overhead of a route reads as `total_ms` less the matching Criterion time.

This script does not replace Criterion baselines or latency-tier tests.

Arrow borrowing follows the [C Data Interface immutability convention](https://arrow.apache.org/docs/format/CDataInterface.html#mutability).
Keep exported buffers unchanged while a study or data handle retains them, including
any writable NumPy alias backing an Arrow array. Cached content identities and fitted
preparations rely on that premise; the interface does not detect external writes.
Use new buffers and `ant.rebind(study, data=new_data)` for changed observations.

## Staged execution

Cached derivative estimation and refitted GCM unit counterfactual execution are
measured in `crates/antecedent/benches/staged_handle.rs`.
[Baseline](https://github.com/iridae-dev/antecedent/blob/v3.1.0/benches/baselines/staged_handle.md). Preparation is excluded from
these timings; supplied-data estimation remains inside each iteration.
The same target also smokes inspect, capability, and metadata-only artifact
reads (`inspect_n400`, `capability_n400`, `metadata_only_artifact_read`;
none published). Inspection must not clone datasets or rerun identification.
