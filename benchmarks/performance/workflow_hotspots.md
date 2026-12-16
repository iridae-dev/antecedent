# Temporal mediation, adjustment and forecast reconciliation

The comparative profiles point to the score kernel bias factor, data diagnostics during preparation, and generation and reconciliation of predictive draws. The measurements below isolate these stages on arm64 macOS. They compare Antecedent revisions and do not estimate the third-party ratios. Baseline 49e06db6c1, optimized rustc 1.97.1 with thin LTO. Times are median batch microseconds across 11 alternating process pairs unless specified. Each process emits deterministic results, checked byte for byte by the runner.

Use the [builder](workflow_hotspots/build.py) with matching release dependencies in target/release/deps. Set uppercase crate names with suffix _RLIB to resolve ambiguous versions. Select the probe with the first argument.

```sh
b=benchmarks/performance
out=$(mktemp -d)
kind=ar
python3 "$b/workflow_hotspots/build.py" "$kind" 49e06db6c1 "$out/start"
python3 "$b/workflow_hotspots/build.py" "$kind" - "$out/end"
python3 "$b/pair_resampling.py" "$out/start" "$out/end" '' 11
python3 "$b/workflow_hotspots/build.py" "$kind" - "$out/tests" --test
"$out/tests"
```

## Temporal mediation product checks

The ar probe times floor(200000 / rows) kernel bias factors per batch at block length 32. Four independent magnitude maxima preserve the original product and addition order and avoid the branch per product. A nonfinite product necessarily yields a nonfinite ordinary sum. The original scaled compensated fallback remains. Factor and lagged dot bits matched, including cancellation, unequal lengths, overflow, signed zeros and nonfinite inputs. All nine module tests passed.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| bias-1024 | 16437 | 14875 | 1.11× |
| bias-1025 | 16360 | 14883 | 1.10× |
| bias-4097 | 14690 | 12822 | 1.15× |
| bias-10000 | 15963 | 13460 | 1.19× |
| bias-50000 | 15797 | 12383 | 1.28× |

## Shared bound across autocovariance lags

Against 510ea22d10. The square of the maximum series magnitude bounds every rounded product. Only sums meeting that conservative guard take the simple four-lane result. Others run the original exact per-product test and scaled fallback. The scores cases use seeded AR(1) scores. Bias cases are oscillatory, with more time spent on autocorrelation tails. Ten tests passed, including all lags at five scales.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| scores-1024 | 3091 | 2598 | 1.19× |
| bias-1024 | 14937 | 14300 | 1.04× |
| scores-1025 | 3116 | 2560 | 1.22× |
| bias-1025 | 14808 | 14294 | 1.04× |
| scores-4097 | 3435 | 2723 | 1.26× |
| bias-4097 | 12834 | 12062 | 1.06× |
| scores-10000 | 4025 | 3134 | 1.28× |
| bias-10000 | 13549 | 12614 | 1.07× |
| scores-50000 | 5690 | 4427 | 1.29× |
| bias-50000 | 12387 | 11072 | 1.12× |

## Linear adjustment column diagnostics

The diagnostics probe measures six complete sealed reports with default policy, a maximum sample of 4,096 and a full-table snapshot. Case 0 uses continuous columns, case 1 repeats seven values with missingness. Signed zero cases are also checked. Sorting scalar tokens as u64 preserves exact signed integer and float equality rules. Vector tokens retain lexicographic sorting. All serialized reports including identities matched. Eight tests passed.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| profile-1000x3-0 | 1086 | 920 | 1.18× |
| profile-1000x3-1 | 984 | 925 | 1.06× |
| profile-10000x3-0 | 4891 | 3951 | 1.24× |
| profile-10000x3-1 | 4053 | 3824 | 1.06× |
| profile-10000x6-0 | 7849 | 6016 | 1.30× |
| profile-10000x6-1 | 7025 | 6567 | 1.07× |
| profile-100000x4-0 | 11724 | 10430 | 1.12× |
| profile-100000x4-1 | 11085 | 10740 | 1.03× |
| profile-4096x12-0 | 12756 | 9311 | 1.37× |
| profile-4096x12-1 | 12563 | 11297 | 1.11× |

## Infer unique rows from column frequencies

Against 9984abd6f7, a fully distinct sampled column proves uniqueness. Complete samples have only the empty missing pattern. Preserve finding order and fall back for ambiguous cases. All nine focused tests passed and serialized reports matched.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| profile-1000x3-0 | 913 | 452 | 2.02× |
| profile-1000x3-1 | 948 | 941 | 1.01× |
| profile-10000x3-0 | 4026 | 2000 | 2.01× |
| profile-10000x3-1 | 3964 | 3999 | 0.99× |
| profile-10000x6-0 | 6232 | 3679 | 1.69× |
| profile-10000x6-1 | 6613 | 6912 | 0.96× |
| profile-100000x4-0 | 10810 | 8472 | 1.28× |
| profile-100000x4-1 | 10987 | 11049 | 0.99× |
| profile-4096x12-0 | 9377 | 6073 | 1.54× |
| profile-4096x12-1 | 11792 | 11924 | 0.99× |

## Verify exact identity rows directly

Use forecast for the probe. Eight calls per batch with a Gaussian base law and one total above the bottom series. Project includes coherence verification. Exact finite matches on verified identity rows need no further reduction. Mismatches retain the original tolerance and error checks. All 47 focused tests passed. Paired outputs include every base, bottom and projected draw, law identities and coherence statistics. Draw alone is an unchanged control.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| draw-8192x3 | 4127 | 4197 | 0.98× |
| project-8192x3 | 3511 | 2925 | 1.20× |
| combined-8192x3 | 7658 | 7085 | 1.08× |
| draw-4096x5 | 3454 | 3618 | 0.95× |
| project-4096x5 | 3967 | 3237 | 1.23× |
| combined-4096x5 | 7408 | 6774 | 1.09× |
| draw-2048x9 | 3306 | 3390 | 0.98× |
| project-2048x9 | 4332 | 3668 | 1.18× |
| combined-2048x9 | 7598 | 6997 | 1.09× |
| draw-512x25 | 2785 | 2820 | 0.99× |
| project-512x25 | 4255 | 3626 | 1.17× |
| combined-512x25 | 7004 | 6489 | 1.08× |

## Project directly into bottom draws

Against 9cf92315b3, solve into the bottom output and handle a verified identity suffix directly in both matrix products. The transpose still adds bottom contributions last. The forward product keeps the initial positive zero addition. All 47 tests passed.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| draw-8192x3 | 4137 | 4169 | 0.99× |
| project-8192x3 | 2828 | 2588 | 1.09× |
| combined-8192x3 | 6911 | 6732 | 1.03× |
| draw-4096x5 | 3500 | 3583 | 0.98× |
| project-4096x5 | 3217 | 2351 | 1.37× |
| combined-4096x5 | 6701 | 5962 | 1.12× |
| draw-2048x9 | 3392 | 3410 | 0.99× |
| project-2048x9 | 3615 | 2993 | 1.21× |
| combined-2048x9 | 6892 | 6412 | 1.07× |
| draw-512x25 | 2823 | 2798 | 1.01× |
| project-512x25 | 3613 | 3352 | 1.08× |
| combined-512x25 | 6415 | 6116 | 1.05× |

## Temporal mediation against baseline

Both bias kernel changes together. Ten focused tests passed.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| scores-1024 | 4553 | 2598 | 1.75× |
| bias-1024 | 16507 | 14441 | 1.14× |
| scores-1025 | 4588 | 2571 | 1.78× |
| bias-1025 | 16384 | 14456 | 1.13× |
| scores-4097 | 5555 | 2851 | 1.95× |
| bias-4097 | 14790 | 12099 | 1.22× |
| scores-10000 | 6503 | 3243 | 2.01× |
| bias-10000 | 15967 | 12764 | 1.25× |
| scores-50000 | 9122 | 4419 | 2.06× |
| bias-50000 | 15839 | 11107 | 1.43× |

## Adjustment diagnostics against baseline

Both diagnostic changes together. Mode 0 has continuous values and mode 1 has repeated values with missingness.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| profile-1000x3-0 | 1077 | 445 | 2.42× |
| profile-1000x3-1 | 975 | 934 | 1.04× |
| profile-10000x3-0 | 4941 | 1776 | 2.78× |
| profile-10000x3-1 | 3959 | 3800 | 1.04× |
| profile-10000x6-0 | 7798 | 3460 | 2.25× |
| profile-10000x6-1 | 7075 | 6554 | 1.08× |
| profile-100000x4-0 | 11790 | 8391 | 1.41× |
| profile-100000x4-1 | 11176 | 10942 | 1.02× |
| profile-4096x12-0 | 12955 | 5813 | 2.23× |
| profile-4096x12-1 | 12633 | 11447 | 1.10× |

## Forecast reconciliation against baseline

Both projection changes together. Gaussian draws retain the same stream and arithmetic. The unchanged draw control varied by up to 5%.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| draw-8192x3 | 4106 | 4179 | 0.98× |
| project-8192x3 | 3541 | 2566 | 1.38× |
| combined-8192x3 | 7632 | 6690 | 1.14× |
| draw-4096x5 | 3417 | 3589 | 0.95× |
| project-4096x5 | 3844 | 2320 | 1.66× |
| combined-4096x5 | 7350 | 5879 | 1.25× |
| draw-2048x9 | 3265 | 3426 | 0.95× |
| project-2048x9 | 4185 | 3005 | 1.39× |
| combined-2048x9 | 7593 | 6296 | 1.21× |
| draw-512x25 | 2735 | 2811 | 0.97× |
| project-512x25 | 4212 | 3367 | 1.25× |
| combined-512x25 | 6836 | 6078 | 1.12× |

## Linear adjustment with a prepared study

The prepared probe links the existing release facade. The revision argument selects its fixture only. These measurements used libantecedent-9f812653a132cedf.rlib before the diagnostic changes. They isolate API choices and cannot measure the effect of those changes. Build with kind=prepared and run the executable directly. Each timing on stderr covers five calls. The table gives median microseconds per call across eleven processes.

The confounded SCM uses seed 73, an explicit graph, linear adjustment, default diagnostics, no bootstrap and no refuters. The retained estimate matched the full run's ATE bits. The other table uses seed 74 and the same schema, constructed once outside timing and reused for all five calls.

| Rows | Full run | Prepare | Retained estimate | Estimate on other table |
| ---: | ---: | ---: | ---: | ---: |
| 1000 | 501.8 | 351.4 | 61.0 | 126.0 |
| 10000 | 2049.4 | 1287.2 | 354.4 | 957.6 |
| 100000 | 12056.8 | 5022.0 | 3333.4 | 9432.8 |

At 10,000 rows full run time was 5.78× the retained estimate time and 2.14× the other-table estimate time. Retained estimates can reuse the original fit. For a comparison that refits a prepared regression design, time preparation separately on both sides and rotate equivalent same-schema tables through prepared.estimate. Report retained reuse separately. Preparation still counts toward one-off latency.

## Gaussian draws in independent lanes

Use kind=gaussian against 9fe23e59f9. Eight calls per batch include factorization and DrawsLaw construction. Each group of eight streams uses the same individual seeds and cosine samples with sequential triangular sums. The scalar remainder is retained. The seven-draw control took 2 µs more per eight calls. Compared every sample byte and law digest for seeds 73, zero and u64::MAX, including zero covariance and signed zero. All 48 focused tests passed including an independent scalar replay across batch boundaries.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| draw-24576x1 | 4662 | 4517 | 1.03× |
| draw-12288x2 | 4187 | 3883 | 1.08× |
| draw-8192x3 | 4031 | 3847 | 1.05× |
| draw-4096x5 | 3377 | 3175 | 1.06× |
| draw-2048x9 | 3120 | 2764 | 1.13× |
| draw-512x25 | 2605 | 1904 | 1.37× |
| draw-256x64 | 5635 | 2910 | 1.94× |
| draw-128x128 | 10797 | 5321 | 2.03× |
| draw-64x256 | 34361 | 22402 | 1.53× |
| draw-7x9 | 13 | 15 | 0.87× |

## Covariance factorization for wide draws

Against 4abc9e26a4. Store previous columns in the unused upper triangle, update independent residuals contiguously in the same subtraction order, then restore positive zeros. No extra matrix allocation. All 49 tests passed including scalar factor bit and rejection comparisons at zero, partial and full rank. Small dimensions showed little change.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| draw-24576x1 | 4448 | 4535 | 0.98× |
| draw-12288x2 | 3888 | 3930 | 0.99× |
| draw-8192x3 | 3887 | 3810 | 1.02× |
| draw-4096x5 | 3122 | 3107 | 1.00× |
| draw-2048x9 | 2664 | 2596 | 1.03× |
| draw-512x25 | 1852 | 1855 | 1.00× |
| draw-256x64 | 2840 | 2751 | 1.03× |
| draw-128x128 | 5234 | 3818 | 1.37× |
| draw-64x256 | 22213 | 9297 | 2.39× |
| draw-7x9 | 14 | 16 | 0.88× |

## Bounded parallel Gaussian draws

Against f30e8aac68 with four permitted workers on both sides. Use DRAW_WORKERS=1 for serial runs (earlier tables), default 4 here. The context grants available workers. Output ranges are disjoint and stream offsets are global. A serial fallback covers unavailable scratch or CPU capacity. All 50 focused tests passed including prefix and alignment checks with one to eight workers. Serial and four-worker probe outputs also matched byte for byte.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| draw-24576x1 | 4401 | 2234 | 1.97× |
| draw-12288x2 | 3880 | 2058 | 1.89× |
| draw-8192x3 | 3782 | 2003 | 1.89× |
| draw-4096x5 | 3031 | 1708 | 1.77× |
| draw-2048x9 | 2664 | 1646 | 1.62× |
| draw-512x25 | 1823 | 1312 | 1.39× |
| draw-256x64 | 2683 | 1681 | 1.60× |
| draw-128x128 | 3859 | 2295 | 1.68× |
| draw-64x256 | 9455 | 7229 | 1.31× |
| draw-7x9 | 19 | 18 | 1.06× |
| draw-65539x3 | 31100 | 10254 | 3.03× |
| draw-8192x25 | 30468 | 9617 | 3.17× |
| draw-2048x128 | 51198 | 15587 | 3.28× |

## Gaussian draws against the original implementation

All three changes against 9fe23e59f9, four workers permitted on both sides. Includes factorization and output construction. No approximation to log or cosine and no use of the discarded sine component.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| draw-24576x1 | 4617 | 2253 | 2.05× |
| draw-12288x2 | 4132 | 2103 | 1.96× |
| draw-8192x3 | 4028 | 1887 | 2.13× |
| draw-4096x5 | 3387 | 1703 | 1.99× |
| draw-2048x9 | 3128 | 1572 | 1.99× |
| draw-512x25 | 2665 | 1383 | 1.93× |
| draw-256x64 | 5783 | 1682 | 3.44× |
| draw-128x128 | 10862 | 2376 | 4.57× |
| draw-64x256 | 34339 | 7241 | 4.74× |
| draw-7x9 | 15 | 15 | 1.00× |
| draw-65539x3 | 32073 | 10072 | 3.18× |
| draw-8192x25 | 42708 | 9573 | 4.46× |
| draw-2048x128 | 142859 | 15654 | 9.13× |

## Retained batch execution and diagnostic lifecycle

Against d0a8f08716. The lifecycle probe measures five calls per batch at 10,000 rows, with bootstrap and refutation off. Batch measures one already prepared linear adjustment. Simulation is a retained unit-effects query including admission and compiled execution. The runner compares ATE bits, the printed primary simulation estimate and both complete serialized diagnostic reports.

These are focused comparisons. We linked the changed facade against cached release dependencies using rustc with facade opt-level 0 and thin LTO at link opt-level 1. Two unrelated facade modules (conformal_interval and declared_law) used the versions immediately preceding 50b652f2e5 for compatibility with the cached dependencies. To repeat with release artifacts, build kind=lifecycle and set ANTECEDENT_RLIB to each revision's facade. The builder revision argument alone does not select a facade.

Preparation, including deferred preparation, owns the automatic report. Execution-only requotes keep the same report. An estimate on another table leaves the original handle unchanged. Explicit rebind creates new evidence and refresh computes it once before publishing the replacement. Temporary contract or validation handles need no independent report. The lifecycle regression failed on the baseline and passed after the change, including seed changes and a new snapshot.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| batch | 7358 | 2724 | 2.70× |
| simulation | 9678 | 9613 | 1.01× |

## Retained fitted mechanisms

Against b567d86e7c, same lifecycle probe. The identity-only admission plan validates the diagnostics policy without scanning rows. A fitted model can share one neutral profile for bounded automatic diagnostics under an unlimited memory budget. Reuse requires matching snapshot, schema and policy. Query roles, contrast support, relationships and the sealed report are bound for the new declaration. All eight diagnostics tests passed. Batch is the unchanged control.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| batch | 2268 | 2316 | 0.98× |
| simulation | 8662 | 1998 | 4.34× |

## Diagnostics against the original lifecycle

Both changes against d0a8f08716, same five-call batches and focused build. These are native comparisons with default diagnostics enabled. The simulation includes admission, compilation and execution of unit effects on a retained model. The probe excludes Python wrapping.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| batch | 5946 | 2281 | 2.61× |
| simulation | 8548 | 1992 | 4.29× |

### What to time in comparative benchmarks

The [one-call compiled route](../../crates/antecedent/src/analysis/structure_route.rs) prepares the study and then calls estimate_retained. The Python [discovery and fitted-model routes](../../python/src/compiled_route_api.rs) enter that same one-call path. These measurements include preparation even though the entry point is called CompiledExecution. A first PC or FCI call on a new study still owes one diagnostic report.

| Question | Timed region | Interpretation |
| --- | --- | --- |
| What does the complete scientific call cost? | CompiledExecution::run | Includes preparation, diagnostics and estimation |
| What does preparation cost? | Study::prepare or prepare_deferred | Report which one was used. Deferred preparation postpones fitting |
| What does execution on retained rows cost? | PreparedStudy::estimate_retained or PreparedBatch::execute_retained | May reuse retained fits and scores |
| What does a refit on different rows cost? | PreparedStudy::estimate on compatible replacement data | The retained report continues to describe the prepared snapshot |
| What does evidence for new observations cost? | rebind_data or refresh | A new binding needs current diagnostic evidence |

Compare execution on an already materialized handle with the corresponding third-party execution stage. Report cold preparation and Python result wrapping separately. Explicit diagnose_data requests remain independent. These controls do not remove estimator-specific scientific checks or the cost of recording the result.

## Retain deterministic temporal mediation fits

The comparative native driver at 91a0aa9d3b uses P for a retained estimate. Compare 99e760be23 with the focused updated facade using the existing release dependencies and a thin LTO link. One worker, development enabled, no bootstrap, seeds 73 through 79. Median microseconds per call, seven first calls and 77 subsequent calls per size with alternating order. All total, direct and mediated float bits matched across workers. The four horizon engineering tests passed, including alternating replacement series and cancellation. The bounded prepared fit store retains the fitted horizon and its score diagnostics. Each call still performs routing, validation and result assembly. Bootstrap fits remain independent.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| first-1000 | 1820.5 | 1778.0 | 1.02× |
| retained-1000 | 189.5 | 48.8 | 3.88× |
| first-10000 | 3429.0 | 3322.5 | 1.03× |
| retained-10000 | 1697.6 | 65.8 | 25.80× |
| first-30000 | 7644.3 | 7687.0 | 0.99× |
| retained-30000 | 5796.2 | 102.3 | 56.66× |

## Reuse standard Gaussian shocks across forecasts

Against 99e760be23 with one worker and caching enabled. Eight calls per batch. New-seed changes the stream every call. Draw and combined repeat it. One repeated seed and dimension can retain at most 1 MiB per caller thread, limited by cache policy. The first sighting uses the uncached path. Finite memory budgets bypass reuse. The cache contains only standard normals. Every call factors its covariance, applies its own mean and factor and builds a new law. The probe compares draw bytes, identities and coherence. All 51 tests passed including different means, covariances, prefixes, seeds, disabled caching and tiny budgets.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| new-seed-1000x3 | 525 | 520 | 1.01× |
| draw-1000x3 | 337 | 85 | 3.96× |
| project-1000x3 | 361 | 370 | 0.98× |
| combined-1000x3 | 669 | 391 | 1.71× |
| new-seed-10000x3 | 5013 | 4917 | 1.02× |
| draw-10000x3 | 4999 | 270 | 18.51× |
| project-10000x3 | 3265 | 3224 | 1.01× |
| combined-10000x3 | 8240 | 3514 | 2.34× |
| new-seed-4096x5 | 3341 | 3321 | 1.01× |
| draw-4096x5 | 3165 | 581 | 5.45× |
| project-4096x5 | 2371 | 2362 | 1.00× |
| combined-4096x5 | 5539 | 2582 | 2.15× |
| new-seed-2048x9 | 2899 | 2859 | 1.01× |
| draw-2048x9 | 2697 | 534 | 5.05× |
| project-2048x9 | 3027 | 3070 | 0.99× |
| combined-2048x9 | 5778 | 3277 | 1.76× |
| new-seed-512x25 | 2033 | 1971 | 1.03× |
| draw-512x25 | 1832 | 445 | 4.12× |
| project-512x25 | 3417 | 3355 | 1.02× |
| combined-512x25 | 5308 | 3624 | 1.46× |

## Single-total reconciliation

Against 7bc0739db5. The same one-worker probe measures eight calls per batch. For one unweighted total above one to eight children in identity order, contiguous products replace sparse indexing. The triangular solves and independent compensated coherence checks still run. All 52 focused tests passed, including bit comparisons with the generic unit variance solver for one through nine children. The 25-series case retains the general path. These times exclude the nowcast facade and Python export.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| new-seed-1000x3 | 513 | 514 | 1.00× |
| draw-1000x3 | 84 | 85 | 0.99× |
| project-1000x3 | 357 | 173 | 2.06× |
| combined-1000x3 | 392 | 204 | 1.92× |
| new-seed-10000x3 | 4895 | 4858 | 1.01× |
| draw-10000x3 | 271 | 264 | 1.03× |
| project-10000x3 | 3244 | 1307 | 2.48× |
| combined-10000x3 | 3505 | 1546 | 2.27× |
| new-seed-4096x5 | 3271 | 3296 | 0.99× |
| draw-4096x5 | 581 | 581 | 1.00× |
| project-4096x5 | 2363 | 946 | 2.50× |
| combined-4096x5 | 2558 | 1125 | 2.27× |
| new-seed-2048x9 | 2847 | 2847 | 1.00× |
| draw-2048x9 | 532 | 530 | 1.00× |
| project-2048x9 | 3086 | 1291 | 2.39× |
| combined-2048x9 | 3246 | 1457 | 2.23× |
| new-seed-512x25 | 2002 | 2011 | 1.00× |
| draw-512x25 | 451 | 450 | 1.00× |
| project-512x25 | 3374 | 3410 | 0.99× |
| combined-512x25 | 3611 | 3601 | 1.00× |

## Exact scalar multiplicities

Six sealed profiles per batch, 17 alternating pairs against the previous diagnostic implementation. A bounded index table checks full keys and falls back to sorting after 64 probes or outside 128–65,535 observations. All ten tests passed, including maximal multiplicity and forced collisions. Continuous samples benefit most. Repeated values with missingness show small losses in some shapes.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| profile-1000x3-0 | 466 | 417 | 1.12× |
| profile-1000x3-1 | 969 | 959 | 1.01× |
| profile-10000x3-0 | 1842 | 1688 | 1.09× |
| profile-10000x3-1 | 3855 | 3983 | 0.97× |
| profile-10000x6-0 | 3590 | 3246 | 1.11× |
| profile-10000x6-1 | 6573 | 6581 | 1.00× |
| profile-100000x4-0 | 8439 | 8233 | 1.03× |
| profile-100000x4-1 | 11020 | 10976 | 1.00× |
| profile-4096x12-0 | 5953 | 5340 | 1.11× |
| profile-4096x12-1 | 11429 | 11675 | 0.98× |

## Complete-column scan

Same six reports and 17 alternating pairs after bounded counting. Check validity and finite blocks first, then gather complete floating columns in the original sample order. Incomplete tables still need the exact row union. All ten tests passed and report bytes matched. The last missing-data baseline was unusually noisy and its ratio should not be extrapolated.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| profile-1000x3-0 | 418 | 296 | 1.41× |
| profile-1000x3-1 | 967 | 972 | 0.99× |
| profile-10000x3-0 | 1701 | 978 | 1.74× |
| profile-10000x3-1 | 3881 | 3908 | 0.99× |
| profile-10000x6-0 | 3265 | 1920 | 1.70× |
| profile-10000x6-1 | 6573 | 6580 | 1.00× |
| profile-100000x4-0 | 8360 | 1591 | 5.25× |
| profile-100000x4-1 | 11137 | 11361 | 0.98× |
| profile-4096x12-0 | 5470 | 3736 | 1.46× |
| profile-4096x12-1 | 34265 | 12120 | 2.83× |

## Retained linear fit evidence

Five operations per batch, 11 alternating pairs. A checked homoskedastic OLS operation without bootstrap shares complete-case cross-products across clones of one schema and table digest. A new binding gets an empty slot. The probe compares ATE bits and the full debug representation of both data snapshots including moments, and checks rejection of a mismatched retained result. Record timing includes cloning the handle. Fresh studies and different data still compute fresh evidence.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| run-1000 | 1992 | 1930 | 1.03× |
| prepare-1000 | 1247 | 1189 | 1.05× |
| retained-1000 | 315 | 192 | 1.64× |
| record-1000 | 678 | 537 | 1.26× |
| other-1000 | 687 | 628 | 1.09× |
| run-10000 | 7410 | 7305 | 1.01× |
| prepare-10000 | 3517 | 3477 | 1.01× |
| retained-10000 | 1790 | 207 | 8.65× |
| record-10000 | 3640 | 2018 | 1.80× |
| other-10000 | 4704 | 4638 | 1.01× |
| run-100000 | 56377 | 56134 | 1.00× |
| prepare-100000 | 22269 | 22118 | 1.01× |
| retained-100000 | 16271 | 296 | 54.97× |
| record-100000 | 33218 | 17147 | 1.94× |
| other-100000 | 44696 | 44632 | 1.00× |

## Python result freezing

Median of 121 alternating pairs of model_copy on the same live result from each 10,000-row study, seed 73. Both implementations shared the retained-container registry. Sorted JSON from every copy matched the source, including diagnostics. Exact immutable scalar fields need neither replacement nor retention. Subclasses still go through recursive freezing. All 85 result tests passed. These are isolated copy times, not total Python execution times.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| adjustment | 110.00 | 94.50 | 1.16× |
| mediation | 119.12 | 103.88 | 1.15× |
| survival | 124.54 | 102.46 | 1.22× |

## Freezing fresh execution records

From the same three studies, capture reasoning slots once with _execution_slots, then alternate freeze implementations 251 times using the same retained-container registry. Mutable JSON lists and dictionaries are never retained frozen containers. Their exact built-in scalar leaves can be copied directly. Every frozen payload serialized identically to its input with sorted keys and mapping proxies converted to dictionaries. All 85 result tests passed.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| adjustment | 165.67 | 127.83 | 1.30× |
| mediation | 138.38 | 108.79 | 1.27× |
| survival | 95.00 | 75.12 | 1.26× |

## Combined forecast changes against 99e760be23

21 alternating pairs after linking finished, eight operations per batch on one worker. All emitted bits matched. Combined includes draw generation and projection. It excludes the nowcast facade and Python. Changing the seed measures generation alone and does not benefit materially from retained variates.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| new-seed-1000x3 | 504 | 493 | 1.02× |
| draw-1000x3 | 352 | 83 | 4.24× |
| project-1000x3 | 348 | 163 | 2.13× |
| combined-1000x3 | 637 | 194 | 3.28× |
| new-seed-10000x3 | 4922 | 4785 | 1.03× |
| draw-10000x3 | 4755 | 260 | 18.29× |
| project-10000x3 | 3142 | 1263 | 2.49× |
| combined-10000x3 | 7874 | 1502 | 5.24× |
| new-seed-4096x5 | 3226 | 3165 | 1.02× |
| draw-4096x5 | 3071 | 556 | 5.52× |
| project-4096x5 | 2312 | 903 | 2.56× |
| combined-4096x5 | 5354 | 1079 | 4.96× |
| new-seed-2048x9 | 2808 | 2753 | 1.02× |
| draw-2048x9 | 2625 | 507 | 5.18× |
| project-2048x9 | 2972 | 1240 | 2.40× |
| combined-2048x9 | 5568 | 1421 | 3.92× |
| new-seed-512x25 | 1961 | 1944 | 1.01× |
| draw-512x25 | 1796 | 432 | 4.16× |
| project-512x25 | 3296 | 3301 | 1.00× |
| combined-512x25 | 5091 | 3516 | 1.45× |

## Python comparative reruns

The comparative runner (checkout 413c7933ce) used 30 repetitions after two warmups at each size, single thread, development mode. Entries are median milliseconds in two runs, with build order reversed on the repeat. External times are from the corresponding updated run. The baseline was the installed optimized 99e760be23 build. The focused extension linked the changed IO, analysis and Python bindings through 3f2c4c19ea with existing release dependencies. It did not include the new validate and model libraries, so discovery and forecast require integrated retiming. Different compilation profiles also affect these numbers.

| Operation | Rows | Baseline | Updated | External |
| --- | ---: | ---: | ---: | ---: |
| Conformal | 1,000 | .079 / .084 | .055 / .056 | MAPIE .186 / .188 |
| Conformal | 10,000 | .419 / .453 | .185 / .197 | MAPIE .268 / .308 |
| Mediation prepared | 1,000 | 1.627 / 1.690 | 1.591 / 1.608 | NumPy .123 / .130 |
| Mediation prepared | 10,000 | 3.086 / 3.538 | 1.724 / 1.636 | NumPy .525 / .533 |
| Adjustment prepared | 1,000 | 1.456 / 1.761 | 1.406 / 1.513 | statsmodels .147 / .175 |
| Adjustment prepared | 10,000 | 2.093 / 2.242 | 2.049 / 1.862 | statsmodels .514 / .494 |

Fresh 10,000-row mediation went from 4.548 / 5.309 to 5.274 / 5.074 ms. Fresh adjustment went from 4.500 / 4.751 to 4.801 / 4.530 ms. Neither showed consistent improvement. The NumPy regression covers a narrower calculation. A profile of 60 updated prepared adjustment calls attributed 35 ms to native record generation, 20 ms to native estimation and 77 ms inclusive to Python result initialization.

At seed 73, compare the sorted JSON of two successive calls at both sizes for adjustment, mediation, survival and conformal. All 16 matched between builds including execution records where available. Only stage_timings and wall_time_ns were excluded. The comparison retains signed zeros and round-trip finite floats. Separate Rust probes check floating-point bits directly.

## Prepared compiled searches

Build the discovery probe with workflow_hotspots/build.py discovery - /tmp/discovery using compatible optimized libraries. Run /tmp/discovery for medians of 31 alternating pairs per size in microseconds, including construction of the compiled execution. The fresh column prepares and executes. The retained column runs the same native search on an existing Arc of the checked study. Both preserve the graph, links, sorted separating sets, review state, lowered identity and acceptance decisions. The probe checks pointer identity and repeats the execution. Measurements used the focused optimized facade with cached dependencies while other linking was active.

| Batch | Before µs | After µs | Speedup |
| --- | ---: | ---: | ---: |
| pc-1000 | 266.38 | 138.12 | 1.93× |
| fci-1000 | 313.08 | 182.00 | 1.72× |
| pc-10000 | 1078.33 | 654.46 | 1.65× |
| fci-10000 | 1698.00 | 1242.42 | 1.37× |

## Python prepared discovery

Run `python benchmarks/performance/workflow_hotspots/python_discovery.py` against the optimized extension. Setup is the median of 11 preparations. Searches are medians of 31 alternating pairs at seed 73 with one worker. Both paths use the same search and produce the same contract and claim. The first run below overlapped a linker job and includes a PCMCI regression. Setup and fresh runs are separately timed.

| Method and rows | Setup µs | Fresh µs | Retained µs | Speedup |
| --- | ---: | ---: | ---: | ---: |
| PC-1000 | 3890.9 | 1127.5 | 436.9 | 2.58× |
| FCI-1000 | 629.8 | 1261.8 | 563.0 | 2.24× |
| GES-1000 | 295.0 | 1263.6 | 594.9 | 2.12× |
| PCMCI-1000 | 723.0 | 1260.4 | 619.1 | 2.04× |
| PC-10000 | 1886.5 | 1254.1 | 666.5 | 1.88× |
| FCI-10000 | 1760.0 | 2511.8 | 869.2 | 2.89× |
| GES-10000 | 771.5 | 2564.2 | 973.3 | 2.63× |
| PCMCI-10000 | 1758.3 | 1844.5 | 2841.2 | 0.65× |

### Repeat after linking

Same protocol, repeated with the focused extension that also includes the nowcast bindings (opt-level 2, thin LTO). Setup is outside execution. Cached release dependencies predate the latest model and validation kernel optimizations. Compare paths within each run. PCMCI improved in this run.

| Method and rows | Setup µs | Fresh µs | Retained µs | Speedup |
| --- | ---: | ---: | ---: | ---: |
| PC-1000 | 271.1 | 372.6 | 178.7 | 2.09× |
| FCI-1000 | 248.5 | 376.7 | 186.7 | 2.02× |
| GES-1000 | 237.4 | 409.8 | 227.3 | 1.80× |
| PCMCI-1000 | 228.4 | 390.3 | 215.1 | 1.81× |
| PC-10000 | 661.3 | 911.1 | 327.0 | 2.79× |
| FCI-10000 | 659.4 | 933.0 | 340.7 | 2.74× |
| GES-10000 | 679.7 | 1316.1 | 682.0 | 1.93× |
| PCMCI-10000 | 649.8 | 1592.1 | 967.7 | 1.65× |

## Python nowcast preparation and forecast replay

Run `python benchmarks/performance/workflow_hotspots/python_nowcast.py` with that same extension. Median setup over 11 calls, then 31 alternating execution pairs. Filter labels give the clock length. The two filter-1 entries repeat the same declaration for the two draw workloads. Draw and reconciliation labels give clock length and draw count. Every filter export and every draw buffer matched byte for byte. Reconciliation also checks law identities and maximum violation. Preparation saves the most when the retained history is long. For a single period and 10,000 draws, execution still dominates.

| Operation | Setup µs | Fresh µs | Retained µs | Speedup |
| --- | ---: | ---: | ---: | ---: |
| filter-1 | 233.8 | 291.5 | 112.9 | 2.58× |
| draw-1-1000 | 106.0 | 144.7 | 94.5 | 1.53× |
| reconcile-1-1000 | 104.5 | 266.0 | 216.9 | 1.23× |
| filter-1 | 229.0 | 287.4 | 111.5 | 2.58× |
| draw-1-10000 | 82.9 | 715.1 | 659.5 | 1.08× |
| reconcile-1-10000 | 96.8 | 1451.3 | 1394.0 | 1.04× |
| filter-100 | 693.8 | 968.6 | 342.6 | 2.83× |
| draw-100-10000 | 468.0 | 1075.2 | 657.5 | 1.64× |
| reconcile-100-10000 | 465.3 | 1812.8 | 1353.1 | 1.34× |

## Python declared-law graphs

The graph rows of `workflow_hotspots/python_nowcast.py` run a forecast and a dependent reconciliation. The columns give the clock length and draw count, median setup over 11 calls, and median execution over 31 alternating pairs. Each result includes the exported artifact and complete draw arrays. All artifact bytes matched. These measurements overlap the sensitivity extension build. The larger cases spend most of their time executing and exporting the nodes.

| Operation | Setup µs | Fresh µs | Retained µs | Speedup |
| --- | ---: | ---: | ---: | ---: |
| graph-1-1000 | 280.6 | 1508.2 | 1241.1 | 1.22× |
| graph-1-10000 | 311.8 | 10919.5 | 10649.0 | 1.03× |
| graph-100-10000 | 763.4 | 11458.0 | 10583.5 | 1.08× |

## Python supplied sensitivity programs

Run `workflow_hotspots/python_sensitivity.py` against the optimized extension. Setup is the median of 11 preparations. Execution uses 31 alternating pairs per operation. The same checked Rust program type executes in both paths and each run publishes its own report. The twin tests compare exact floating-point bytes, measurements and program identifiers for scalar, vector, posterior and matched-design forms. The 100-pair signed-rank calculation dominates preparation, whereas retaining 1,000-row inputs saves conversion and preparation for the marginal structural model and predictive checks. Another extension was compiling during these timings.

| Operation | Setup µs | Fresh µs | Retained µs | Speedup |
| --- | ---: | ---: | ---: | ---: |
| matched_design_sensitivity | 81.5 | 5714.8 | 5686.4 | 1.00× |
| supplied_evalue | 68.8 | 111.5 | 83.5 | 1.34× |
| supplied_omitted_variable_bias | 70.4 | 138.5 | 131.1 | 1.06× |
| supplied_mediation_sensitivity_vector | 68.0 | 123.6 | 111.3 | 1.11× |
| supplied_msm_parameter_sensitivity | 228.2 | 372.0 | 180.5 | 2.06× |
| supplied_prior_sensitivity_target | 543.6 | 563.1 | 110.8 | 5.08× |
| supplied_posterior_predictive_target | 547.7 | 847.3 | 348.9 | 2.43× |

### Single-table Bayesian discovery

Run `workflow_hotspots/python_posterior.py` with the optimized Python extension.
Medians in µs for 400 observations, one thread, seed 73, 11 setup samples
and 31 alternating fresh and retained pairs. The suffix gives the column count.
Seven columns exercise exact edge marginals. Each timed call runs the solver.
The focused build used the same cached core dependencies as the nowcast measurements.

| Search | Prepare | Fresh | Retained run | Speedup |
| --- | ---: | ---: | ---: | ---: |
| ExactDagPosterior-3 | 235.8 | 359.0 | 214.8 | 1.67× |
| ExactPagPosterior-3 | 203.5 | 523.7 | 373.3 | 1.40× |
| ExactDagPosterior-7 | 267.8 | 1274.2 | 1047.1 | 1.22× |
| DbnPosterior-3 | 217.6 | 1372.0 | 1185.9 | 1.16× |

The focused discovery suite passed 83 tests. Single-table comparisons include
two execution seeds, bitwise posterior weights, marginal and chain diagnostics,
claims, contracts, mutation of source columns and a separate diagnostics refusal.
Pooled imputation searches are outside this measurement.

### Retained searches over multiple imputations

The extended `workflow_hotspots/python_posterior.py` uses the same sampling
protocol as above with 400 rows per completed table. Medians in µs include
repeating all searches and computing the pooled distribution. The single-table
measurements were repeated alongside the pooled workloads. A focused native
build was running concurrently.

| Tables | Search | Prepare | Fresh | Retained run | Speedup |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | ExactDagPosterior-3 | 228.0 | 328.0 | 190.2 | 1.72× |
| 1 | ExactPagPosterior-3 | 198.4 | 488.1 | 353.3 | 1.38× |
| 1 | ExactDagPosterior-7 | 282.6 | 1258.8 | 1001.1 | 1.26× |
| 1 | DbnPosterior-3 | 212.0 | 1549.5 | 1223.3 | 1.27× |
| 3 | ExactDagPosterior-3 | 606.4 | 938.2 | 464.0 | 2.02× |
| 3 | ExactDagPosterior-7 | 644.9 | 3652.6 | 2874.2 | 1.27× |
| 3 | DbnPosterior-3 | 480.0 | 7904.8 | 7163.7 | 1.10× |
| 3 | OrderMcmc-2 | 402.2 | 12250.2 | 11751.4 | 1.04× |

111 focused tests passed. The pooled checks cover all five methods with two seeds,
source mutation, bitwise weights, marginals and diagnostics, the absence of a
single-route contract, and refusals for incompatible declarations. Seven-column
exact marginal pooling also checks log evidence and imputation count.

### Bootstrap stability with per-run policy checks

`workflow_hotspots/python_stability.py` times three columns, 20 resamples, one
thread and seed 73. Times are medians in µs over 11 setup samples and 21
alternating fresh and retained pairs. Both paths rerun the reference search
and every resample. A focused Rust compilation was running concurrently.

| Base | Rows | Prepare | Fresh | Retained run | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| pc | 400 | 601.5 | 2245.2 | 1752.7 | 1.28× |
| pcmci | 400 | 577.5 | 7062.4 | 6815.2 | 1.04× |
| pc | 10000 | 2045.8 | 11732.1 | 9370.5 | 1.25× |
| pcmci | 10000 | 1931.7 | 32315.8 | 31440.0 | 1.03× |

177 focused tests passed. All eleven base methods were compared at two seeds,
including exact frequency bits, endpoint marks, success and failure counts,
claims and contracts. Tighter conditioning, replicate and MCMC work budgets
refused both fresh and retained runs. Reusing the plan after refusal succeeded.

### Temporal discovery validation

`workflow_hotspots/python_discovery_validation.py` times three variables, one
thread and seed 73. Times are medians in µs over 11 setup samples and 21
alternating fresh and retained pairs. The alpha grid has three points, the
bootstrap has 20 resamples, and holdout uses two environments of the indicated
size. A focused native build was running concurrently.

| Check | Rows | Prepare | Fresh | Retained run | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| alpha | 400 | 114.2 | 400.3 | 288.3 | 1.39× |
| block_bootstrap | 400 | 104.7 | 3674.2 | 3499.4 | 1.05× |
| environment_holdout | 400 | 165.4 | 556.8 | 389.6 | 1.43× |
| alpha | 10000 | 117.8 | 4121.6 | 3932.0 | 1.05× |
| block_bootstrap | 10000 | 120.7 | 58529.3 | 58407.0 | 1.00× |
| environment_holdout | 10000 | 146.5 | 4732.6 | 4567.1 | 1.04× |

All 3 Rust validation tests and 199 focused Python tests passed. Ten serialized
reports from the previous binding matched the new binding byte for byte,
including route and lowered program identity. Two seeds were checked against
fresh runs with exact floating-point comparisons. The 10,000-row bootstrap
showed no meaningful speedup. Resampling and validation still run each time.

### Native preparation of fitted-model operations

`workflow_hotspots/python_model_operations.py` times a three-variable DAG under
seed 5 on one thread. All timed estimates include mechanism fitting.
Medians in µs use 11 setup samples and 21 alternating pairs. A focused native
build was active during these measurements. The original Python snapshot path
was measured before the change under variable compilation load.

| Original operation | Rows | Prepare | Fresh | Repeated | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| ArrowStrengths | 400 | 141.0 | 1593.5 | 1283.1 | 1.24× |
| PopulationContrast | 400 | 127.4 | 1927.4 | 1466.6 | 1.31× |
| InterventionalMean | 400 | 366.4 | 1978.8 | 1352.1 | 1.46× |
| ArrowStrengths | 4000 | 119.9 | 2763.3 | 4012.5 | 0.69× |
| PopulationContrast | 4000 | 124.2 | 3563.8 | 2917.2 | 1.22× |
| InterventionalMean | 4000 | 125.6 | 3359.8 | 3453.5 | 0.97× |

| Native preparation | Rows | Prepare | Fresh | Repeated | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| ArrowStrengths | 400 | 350.9 | 616.0 | 252.3 | 2.44× |
| PopulationContrast | 400 | 434.0 | 836.2 | 348.4 | 2.40× |
| InterventionalMean | 400 | 340.0 | 678.6 | 315.6 | 2.15× |
| ArrowStrengths | 4000 | 661.2 | 2120.7 | 1367.9 | 1.55× |
| PopulationContrast | 4000 | 1020.5 | 2884.4 | 1789.9 | 1.61× |
| InterventionalMean | 4000 | 656.1 | 2234.1 | 1455.9 | 1.53× |

Ratios compare fresh and repeated calls in each run. Load varied between
builds, so the two tables do not establish an absolute cross-build speedup.
All 58 focused tests passed. Nine baseline signatures matched, including
program identities, route inspection, contract, claim and numerical bits.
The tests also exercise source mutation, rebind, seed changes and reuse with
the native constructor disabled after preparation.

### Supplied decision reliability

`workflow_hotspots/python_reliability.py` measures three candidates under a
shared simulation law, one thread and seed 19. Times are medians in µs over
7 setup samples and 15 alternating pairs. Each assessment produces a fresh
sealed artifact. The fresh path includes serializing and parsing all utility
draws. A focused Rust build was active during these measurements.

| Operation | Draws | Prepare | Fresh | Retained run | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| rank | 400 | 2991.6 | 3022.6 | 121.6 | 24.86× |
| assess | 400 | 4612.6 | 6238.8 | 3385.2 | 1.84× |
| derive_uncertainty | 400 | 3033.2 | 4014.5 | 1148.1 | 3.50× |
| rank | 10000 | 67321.9 | 68025.4 | 796.4 | 85.41× |
| assess | 10000 | 107294.2 | 76600.7 | 8588.6 | 8.92× |
| derive_uncertainty | 10000 | 69752.0 | 81751.2 | 3570.6 | 22.90× |

All 69 standard focused tests passed. The six baseline output signatures for
supplied and producer evidence matched, including artifact bytes, inspection
and report bits. The extra measurement-only calibration test failed on both
the old and new bindings. This build returns `not_measured` where that test
requires a measured coverage record. No standing or calibration was granted.

### Reuse the canonical decision draw encoding

Repeating the supplied decision benchmark above with the same extension and
sampling protocol after retaining the input JSON on DecisionDraws. Fresh calls
still parse the draw document and compile. Prepared calls reuse that program.
The original array-to-carrier construction is outside both timings. Medians in
µs, under concurrent compilation as in the original run.

| Operation | Draws | Prepare | Fresh | Retained run | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| rank | 400 | 161.1 | 183.2 | 108.4 | 1.69× |
| assess | 400 | 190.1 | 3421.5 | 3352.1 | 1.02× |
| derive_uncertainty | 400 | 190.2 | 1298.7 | 1181.8 | 1.10× |
| rank | 10000 | 1446.8 | 2078.9 | 787.2 | 2.64× |
| assess | 10000 | 1446.0 | 9873.7 | 8467.2 | 1.17× |
| derive_uncertainty | 10000 | 1501.2 | 4598.3 | 3167.3 | 1.45× |

At 10,000 draws the fresh ranking median fell from 68,025 to 2,079 µs.
A second run recorded 2,049 µs. The fresh path no longer serializes, parses
and serializes the whole utility matrix again. The ranking kernel still runs.
All 70 standard focused tests passed, including independent mutable exports.
All six assessment, ranking and derivation signatures matched the pre-change
extension and Python layer. The separate measurement-only gate remains as above.

### Policy evaluation and sequential reliability

Run `python benchmarks/performance/workflow_hotspots/python_policy.py` with the
optimized extension. Medians in µs for seven preparations and 15 alternating
pairs at one thread. Each timed result was exported outside the timer and
compared byte for byte. Five reference exports also matched the prior binding.
The focused build reused cached optimized dependencies.

| Operation | Prepare | Fresh | Retained run | Fresh / run |
| --- | ---: | ---: | ---: | ---: |
| 100 refits, 300 rows | 205.5 | 15331.0 | 15047.4 | 1.02× |
| Held out, 1200 rows | 318.1 | 658.3 | 433.7 | 1.52× |
| Held out, 10000 rows | 1870.8 | 4836.8 | 3116.5 | 1.55× |
| 128 rollouts | 156.4 | 1642.0 | 1503.6 | 1.09× |
| 1024 rollouts | 147.2 | 4123.0 | 3941.9 | 1.05× |
| Bundle replay, 128 rollouts | 94.5 | 3542.3 | 3459.3 | 1.02× |

Held-out evaluation benefits most from retaining the checked inputs. Refits,
rollouts and bundle replay still run each time. Differences near 1× should be
treated as neutral.

### Prepared chain decisions

With the optimized binding and `python/tests` on PYTHONPATH, run
`python benchmarks/performance/workflow_hotspots/python_chain_preparation.py`.
Medians of 60 rotating triples at one thread were 695.4 µs for compilation
plus execution, 523.0 µs for retained `execute`, and 547.9 µs for retained
`run`. All 180 exports matched outside the timed regions. The 1.27× ratio
against fresh execution reflects reuse already possible with the compiler.
Both retained names refer to the same method. The spread between them is
measurement noise during concurrent work.

### Transport study planning

Run `PYTHONPATH=python/tests python benchmarks/performance/workflow_hotspots/python_study_planning.py`
in an environment with the optimized extension and test dependencies. On the
mixed-source front-door fixture, medians in µs over 11 preparations and 30
alternating pairs at one thread were as follows.

| Candidates | Prepare | Fresh | Retained run | Fresh / run |
| --- | ---: | ---: | ---: | ---: |
| 1 | 117.7 | 741.1 | 636.4 | 1.16× |
| 2 | 87.8 | 999.8 | 917.3 | 1.09× |
| 3 | 66.7 | 1145.3 | 1039.7 | 1.10× |

The compiled program retains the catalog and candidate declarations. Every
run repeats the budgeted search. All 180 exports matched their reference
outside the timed regions. The three-candidate export also matched the prior
binding byte for byte. The focused extension reused optimized dependencies.

### Contract preparation on an already prepared study

Run `python benchmarks/performance/workflow_hotspots/python_contract.py` with
`python/tests` on PYTHONPATH. Median µs across 24 rotating triples with a fixed
study seed. The full decision payload matched in every case. The mean-grid
source still refuses export. The two retained methods share one implementation.

| Rows | Compile + execute | Retained execute | Retained run | Fresh / run |
| --- | ---: | ---: | ---: | ---: |
| 240 | 912.6 | 667.1 | 660.1 | 1.38× |
| 10,000 | 1375.5 | 1067.9 | 1072.8 | 1.28× |

These are the repeat after linking. During linking the respective triples
were 3034/2029/1113 and 3728/2938/2310 µs. The large spread between identical
methods makes the concurrent figures unreliable for estimating gains.

### Bounded graph imputation

Run `python benchmarks/performance/workflow_hotspots/python_graph_imputation.py`.
Medians of 16 alternating pairs on two variables, two imputations, two
iterations and 100 draws with seed 14 on one thread. All receipts, results and
exports matched the retained-class reference. The savings come from reusing
the program, also possible through the explicit constructor.

| Rows | Fresh µs | Retained µs | Fresh / run | During linking |
| --- | ---: | ---: | ---: | ---: |
| 12 | 452.1 | 113.1 | 4.00× | 4.03× |
| 120 | 528.2 | 144.9 | 3.64× | 3.76× |

### Inverse outcomes

With `python/tests` on PYTHONPATH run
`python benchmarks/performance/workflow_hotspots/python_inverse.py`.
Medians in µs over nine preparations and 24 alternating pairs with seed 4
and one thread. The published forward grid is outside both timings. Checked
full sorted JSON payloads including identities and independently reran
verification outside the timer. The `--signatures` digests also matched the
prior binding for all three grids. Focused extension with cached dependencies.

| Actions | Prepare | Fresh | Retained run | Fresh / run |
| --- | ---: | ---: | ---: | ---: |
| 5 | 30.9 | 77.8 | 57.1 | 1.36× |
| 100 | 259.7 | 870.8 | 732.2 | 1.19× |
| 1000 | 2478.2 | 9137.6 | 7940.4 | 1.15× |

### Graph selection per imputation

Run `python benchmarks/performance/workflow_hotspots/python_selection.py` with
`python/tests` on PYTHONPATH. Medians in µs over nine preparations and 16
alternating pairs with four imputations, three iterations, 200 draws, seed 2
and one thread. Optimized focused build with cached dependencies during other
compilation. All serialized result fields matched. Both `--signatures`
digests matched the previous binding.

| Rows | Prepare | Fresh | Retained run | Fresh / run |
| --- | ---: | ---: | ---: | ---: |
| 500 | 423.5 | 12723.7 | 12549.3 | 1.01× |
| 2000 | 997.5 | 23411.9 | 19663.5 | 1.19× |

Treat 500 rows as neutral. The integrated Rust test counted one builder call
per completed table per run, checked per-table points and all three variance
components by bits, and compared the stack to independent per-table fits.
These development measurements do not grant interval or release support.

### Selective discovery sessions

Run `python benchmarks/performance/workflow_hotspots/python_selective.py` with
`python/tests` on PYTHONPATH. Median µs for ten preparations and twenty
balanced timed pairs after a cold comparison. One thread with fixed contract
seeds. The two sides use separate sessions and identical request sequences.
Reports and outcomes including work, evidence and identities matched outside
timing. The ten `--signatures` digests also matched the prior binding.

| Request | Prepare | Fresh binding | Retained run | Fresh / run |
| --- | ---: | ---: | ---: | ---: |
| PC repeated | 927.6 | 1547.7 | 624.4 | 2.48× |
| FCI varying alpha | 926.9 | 6344.6 | 5465.3 | 1.16× |
| PCMCI varying alpha | 428.1 | 1876.4 | 1469.2 | 1.28× |
| Two populations | 271.8 | 2481.9 | 2164.8 | 1.15× |

PC and FCI use 10,000 rows, PCMCI uses 2,000 observations, and each
population has 4,000 rows. PC can reuse all statistics on both sides.
FCI and PCMCI alternate two alpha values. Population searches start with a
fresh driver on both sides. Focused optimized build with cached dependencies
during compilation.

### Event draws from a fixed, accepted excitation

Run `workflow_hotspots/python_events.py` with the optimized binding and
`python/tests` on PYTHONPATH. Single thread, median µs, five staged setups
and twelve alternating pairs. Setup includes fitting, diagnostic assessment,
bridge acceptance and law preparation. The combined program was already
compiled and repeats the fit and bridge on every run.

| History | Staged setup | Combined run | Retained law run | Repeat speedup |
| --- | ---: | ---: | ---: | ---: |
| Catalog | 2899.8 | 2182.4 | 120.1 | 18.17× |
| Marked | 30513.8 | 29584.9 | 172.3 | 171.69× |

These gains require a fixed accepted fit. They measure avoided work on
repeat simulations and say nothing about the speed of a fresh fit.
The benchmark compares readings, acceptance reports and serialized paths.
Staged programs have distinct identities. Eight catalog and four marked
combined signatures matched the previous binding byte for byte. Four
Rust and 108 Python tests passed, including withholding and parameter bits.
Focused optimized build with cached dependencies as above.

### Supplied inverse evidence, supported sources and observational scenarios

Run `workflow_hotspots/python_inverse_query.py` with the optimized binding
and python/tests on PYTHONPATH. Median µs for 9 preparations and 51 alternating
pairs. The fresh column includes binding on this revision. Both columns
include result construction. Export comparisons and signature checks are
outside the timer.

| Question | Prepare | Fresh | Retained | Repeat speedup |
| --- | ---: | ---: | ---: | ---: |
| Supplied law, 1 scenario | 80.0 | 142.0 | 105.2 | 1.35× |
| Supplied law, 8 scenarios | 116.8 | 357.1 | 318.5 | 1.12× |
| Mean baseline, 10 points | 25.5 | 25.0 | 14.2 | 1.76× |
| Mean baseline, 1,000 points | 817.8 | 1128.0 | 367.1 | 3.07× |
| Composed source | 76.7 | 198.6 | 128.2 | 1.55× |
| Observational | 48.7 | 78.6 | 39.3 | 2.00× |

Earlier one-shot medians in row order were 134.2, 370.3, 23.2, 1092.6,
185.4 and 71.1 µs on the preceding binding. These separate runs show
some increases for fresh calls. Forcing the supplied-law one-shot through
the retained compiler cost 192.2 µs for one scenario, so fresh evaluation
keeps direct sealing. Both paths share the evidence conversion. The
prepared plan seals on every run, including binding the original sources
at export, and still enforces the query budget.

Thirteen Rust tests passed. The combined Python suite passed 214 tests.
Twelve SHA-256 artifact signatures and the serialized observational
report matched the old binding, including restricted evaluation budgets,
common claims and separate claims by action. Focused optimized builds
used the cached dependencies described above.

### Cross-world contrasts and counterfactual law evaluation

Run `workflow_hotspots/python_cross_world.py` with the optimized binding
and python/tests on PYTHONPATH. Median µs for 7 setups and 21 alternating
pairs. The cross-world programs fit and issue a new artifact every time.
For the last two rows, both paths start with the same identified functional.
Only the retained path binds the law before timing execution.

| Operation | Prepare | Fresh | Retained | Repeat speedup |
| --- | ---: | ---: | ---: | ---: |
| Linear Gaussian, 300 rows | 124.3 | 423.9 | 359.0 | 1.18× |
| Nonseparable basis, 300 rows | 104.3 | 593.3 | 533.4 | 1.11× |
| Linear Gaussian, 10,000 rows | 1108.6 | 8680.2 | 7547.5 | 1.15× |
| Nonseparable basis, 10,000 rows | 1179.2 | 15543.8 | 14397.3 | 1.08× |
| Exact probabilities | 77.8 | 163.0 | 129.2 | 1.26× |
| Empirical counts | 76.1 | 153.0 | 122.8 | 1.25× |

The preceding binding's one-shot medians were 428.2, 624.3, 8901.0,
15688.2, 163.0 and 157.6 µs in row order. Entering the native worker
twice raised fresh probability evaluation to 200.9 µs in an intermediate
build. The final implementation keeps a single entry for fresh calls.
Setup can outweigh the saving on a single evaluation.

The combined focused suite passed 215 Python tests. Compared with the
previous binding, the 16 combinations of mechanism and edge subset,
three exact laws and one count table kept identical artifact SHA-256
signatures. The harness also compared point and probability bits where
applicable. The benchmark checks the full bytes after each timed run.
Focused optimized builds used cached dependencies as above.

### Design rankings and evidence plans

Run `workflow_hotspots/python_design.py` with the optimized binding and
python/tests on PYTHONPATH. Median µs for 9 preparations and 31 alternating
pairs. The previous binding ran the same fresh questions separately.
The ratio compares fresh and retained execution on the updated binding.
Result signatures and applicable artifact bytes were checked outside timing.

| Question | Previous fresh | Prepare | Fresh | Retained | Repeat speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 structures | 48.7 | 23.7 | 56.9 | 40.0 | 1.42× |
| 100 structures | 1590.5 | 234.5 | 1629.9 | 1402.6 | 1.16× |
| Theorem search | 1056.7 | 103.0 | 933.7 | 867.4 | 1.08× |
| Search and valuation | 1231.8 | 183.1 | 1254.0 | 1148.4 | 1.09× |
| Information value | 741.2 | 172.9 | 754.2 | 627.4 | 1.20× |
| Identification gate and value | 605.2 | 75.7 | 591.2 | 551.7 | 1.07× |
| Declared plans | 122.7 | 71.0 | 149.7 | 106.7 | 1.40× |
| Bound plans | 107.5 | 57.8 | 95.6 | 72.3 | 1.32× |
| Structural costs | 397.2 | 93.2 | 354.3 | 268.2 | 1.32× |

Some fresh calls were slower, particularly the small declared ranking.
This comparison measures reuse on fixed questions. Valuation after a gate
still requires the surviving set, and every theorem route is checked again.
All twelve old report, artifact and flag signatures matched. Twelve Rust
tests and 250 focused Python tests passed, including callback counts, binding
mutations, budget exhaustion, cancellation, retries and declared seeds.
The focused optimized build used cached dependencies as above. Development
mode allows measurement of routes whose release support remains withheld.

### Contract-bound study ranking

Same python_design.py protocol and cached dependencies. Each case includes
one blind registry and distinct cohorts varying cost and sample size.
Times in µs include the full ranking record and all refusals.

| Candidates | Previous fresh | Prepare | Fresh | Retained | Fresh / retained |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 208.7 | 108.8 | 261.1 | 157.6 | 1.66× |
| 5 | 405.6 | 168.7 | 518.9 | 346.4 | 1.50× |
| 9 | 713.4 | 296.4 | 798.9 | 523.7 | 1.53× |

The split adds a second native call to fresh execution. Fresh calls
regressed 12–28% in this run. Reuse beats the previous fresh path by
1.17–1.36×. All three separate baseline comparisons (including duplicate
semantic candidate IDs) matched byte for byte as sorted JSON with finite
round-trip floats and measurement metadata. 252 Python tests passed,
including changed budgets, cancelled searches, retries and mutable inputs.

### Study-bound information value

Run `workflow_hotspots/python_study_value.py` with python/tests and the
optimized binding on PYTHONPATH. Median µs for nine preparations and 31
alternating fresh and retained pairs. The previous binding at 9b5f12395e
ran the same fresh questions separately. Both used the cached dependencies
described above. Each call includes valuation, sealing and independent replay.

| Candidates | Previous fresh | Prepare | Fresh | Retained | Fresh / retained |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 592.3 | 357.9 | 599.6 | 326.5 | 1.84× |
| 2 | 738.5 | 362.7 | 734.7 | 435.8 | 1.69× |
| 8 | 1733.0 | 488.8 | 1645.5 | 1170.5 | 1.41× |

The lowered identity, complete sorted finite JSON report and exported
bytes matched on every call and all three previous-binding signatures
matched. Eight Rust tests and 254 focused Python tests passed. Changed
admission capacity or prior cancellation triggers study recompilation to
preserve the original refusal and its stage. The measurements use the
same capacity across runs. Repeated declaration checks and scoring remain
in the timed path. The fresh one-candidate timing rose by 1.2%.

### Experiment planning

Run `workflow_hotspots/python_planning.py` with python/tests and the
optimized binding on PYTHONPATH. Median µs for 9 preparations and 31
alternating pairs. The previous binding at f30c72f913 ran separately.
Focused optimized builds used cached dependencies as above.

| Complete randomization | Previous fresh | Prepare | Fresh | Retained | Fresh / retained |
| --- | ---: | ---: | ---: | ---: | ---: |
| Evaluate 200 units | 132.2 | 83.4 | 129.6 | 106.7 | 1.21× |
| Sample size | 558.0 | 72.9 | 544.9 | 521.5 | 1.04× |
| Minimum detectable effect | 183.4 | 72.2 | 181.3 | 159.2 | 1.14× |
| 64 simulated replicates | 408.0 | 99.1 | 395.4 | 357.8 | 1.11× |

Every result matched the original sorted finite JSON signature including
the measurement record and simulation. The simulation repeats on every
call. Tests exercised changed thread counts, cancellation, a one-byte
budget and retry. The sample size solver dominates its case.

### Prior-to-signal adaptation

Same python_planning.py protocol and f30c72f913 baseline as experiment
planning. Median µs for a retained two-state original posterior, varying
the number of mapped draws. Diagnostics and the complete downstream
ranking artifact were compared outside the timed adaptation.

| Resolution | Previous fresh | Prepare | Fresh | Retained | Fresh / retained |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 112.3 | 76.1 | 118.8 | 37.8 | 3.14× |
| 1,024 | 126.2 | 71.6 | 131.5 | 48.1 | 2.73× |

Fresh calls slowed by 4–6% in this run. Both previous-binding signatures
matched, including source digests and evidence lineage. All 287 focused
Python tests passed across the two families, including refusals for
undeclared transport, reused evidence and insufficient memory.

### Supplied claims and identified sets

Run `workflow_hotspots/python_robust_decision.py` with python/tests and the
optimized binding on PYTHONPATH. Median µs for 9 preparations and 31
alternating fresh and retained pairs. The separate previous binding was
2c650352f8. Focused optimized builds reused cached dependencies as above.

| Decision | Previous fresh | Prepare | Fresh | Retained | Fresh / retained |
| --- | ---: | ---: | ---: | ---: | ---: |
| Point | 182.1 | 62.7 | 172.5 | 125.3 | 1.38× |
| Two graphs | 223.8 | 60.8 | 224.9 | 163.2 | 1.38× |
| Posterior weights | 225.1 | 64.7 | 212.5 | 158.3 | 1.34× |
| Identified intervals | 87.6 | 49.7 | 88.8 | 45.8 | 1.94× |
| 32 graphs | 1281.0 | 198.8 | 1225.8 | 995.8 | 1.23× |

All five previous-binding signatures matched. Checks outside timing compare
sorted finite JSON reports and complete exported bytes where available.
Execution still adapts and scores the claims and seals the robust artifact.
Fresh two-graph and interval timings rose 0.5% and 1.3% respectively.
280 focused tests passed with one measurement-only case deselected by
the standard configuration. Replay retained the external receipts after
the caller cleared its original input collections and support mapping.

### Ordinary decisions on supplied evidence

Run `workflow_hotspots/python_contract_sources.py` with python/tests and
the optimized binding on PYTHONPATH. Median µs for 9 preparations and
31 alternating pairs. Previous fresh timings came from 883dac7564 in a
separate process. The focused optimized builds used cached dependencies.

| Supplied source | Previous fresh | Prepare | Fresh | Retained | Fresh / retained |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 joint draws | 128.2 | 63.5 | 128.4 | 73.8 | 1.74× |
| 4,000 joint draws | 383.1 | 122.4 | 385.3 | 265.8 | 1.45× |
| Response curve | 1527.2 | 1414.5 | 1539.1 | 169.1 | 9.10× |
| Scalar effect | 207.5 | 133.6 | 225.5 | 121.7 | 1.85× |
| Two structures | 202.7 | 73.1 | 198.5 | 141.6 | 1.40× |

All five previous signatures matched. The checks include full decision
bodies, exported artifacts where available, and source evidence bytes for
mean decisions. Source projection for the curve is paid at preparation.
Scoring and validation of the original evidence repeat. Fresh scalar
effects took 8.7% longer, and the other fresh increases were below 1%.
338 focused Python tests passed with one measurement-only case deselected.
The tests include changed cohort means, extrapolation acceptance, cancelled
and memory-limited runs, retry, and the original source execution identity.

### Trade-off decisions

Run `workflow_hotspots/python_tradeoff.py` with python/tests and the
optimized binding on PYTHONPATH. Median µs for 9 preparations and 31
alternating pairs. Previous fresh timings came from 31317a6d5a in a
separate process. The focused builds used cached dependencies as above.

| Route and source | Previous fresh | Prepare | Fresh | Retained | Fresh / retained |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact, joint | 252.9 | 153.5 | 263.9 | 113.8 | 2.32× |
| Exact, two structures | 381.9 | 162.2 | 385.5 | 231.3 | 1.67× |
| Certified, joint | 204.7 | 138.5 | 215.1 | 77.5 | 2.78× |
| Certified, two structures | 302.1 | 145.7 | 300.3 | 152.0 | 1.98× |
| Explicit viewpoints | 264.3 | 157.1 | 272.5 | 111.9 | 2.44× |
| Exact, means | 257.8 | 184.4 | 274.5 | 91.5 | 3.00× |

Six previous signatures matched. Each comparison includes the sorted
finite JSON body and exported bytes for joint-law decisions outside
timing. Every run repeats the scoring and structural checks. Fresh
timings increased by up to 6.5% for means. Tests cover both cancellation
details, resource refusal, retries and the restrictions on export.

### Identified utility interval

Run `workflow_hotspots/python_utility_interval.py` in the same environment
as the trade-off benchmark. Median µs for 31 preparations and 101
alternating pairs. The 31317a6d5a binding measured 42.3 µs fresh for a
single input interval. Preparation took 40.5 µs, a fresh call 45.1 µs
and repeated native enclosure 5.7 µs (7.96×). The fresh call regressed
6.7%. This small example chiefly measures the cost of binding a contract.
The complete finite JSON utility matched the previous binding.

The combined decision suite passed 342 tests with one measurement-only
case deselected. Checks include mutable inputs, retained support labels,
hard exclusions, resource refusal and repeated unknown-action errors.

### Preference learning and acceptance

Run `workflow_hotspots/python_preference_learning.py` with the optimized
binding and python/tests on PYTHONPATH. Median µs for 9 preparations and
31 alternating pairs. Previous fresh timings came from 027db0f83a in a
separate process using the same cached dependencies. The range case has
one choice record. The noisy-choice fit uses 400 records, 500 measure
draws and seed 7.

| Operation | Previous fresh | Prepare | Fresh | Retained | Fresh / retained |
| --- | ---: | ---: | ---: | ---: | ---: |
| Learn range | 258.2 | 66.4 | 269.6 | 215.5 | 1.25× |
| Accept range | 230.3 | 67.0 | 214.1 | 218.0 | 0.98× |
| Relearn range | 224.0 | 63.3 | 220.9 | 207.0 | 1.07× |
| Fit choice model | 4743.5 | 3286.9 | 4764.3 | 1467.3 | 3.25× |
| Accept choice model | 4856.4 | 3294.0 | 4961.0 | 1720.3 | 2.88× |
| Relearn choice model | 4941.3 | 3353.3 | 4966.7 | 1736.0 | 2.86× |

All six previous signatures matched including sorted finite JSON reports,
measure draws and exported acceptance bytes. Fitting repeats on every run.
The smallest acceptance case was 1.8% slower with retention. The largest
fresh increase was 4.4% for range learning. Tests exercised contradictory
records, decider selection, cancellation, budget refusal, review items and
the clearing of acknowledgements on a new version.

### Accepted preferences in prepared trade-off decisions

`workflow_hotspots/python_accepted_tradeoff.py` compares the original
general compiler at 027db0f83a with the reviewed native handle. Median µs
in separate blocks of nine preparations and 31 executions per path.
Decision JSON and exported artifacts matched both baseline signatures.

| Case | Previous fresh | Previous retained | Fresh | Prepare | Retained | Fresh / retained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reviewed | 324.7 | 151.9 | 319.9 | 165.0 | 155.3 | 2.06× |
| Weighted | 542.0 | 152.3 | 563.9 | 416.3 | 177.9 | 3.17× |

The first weighted retained run took 16.8% longer. Two repeats reversing
process order measured 173.7 and 179.6 µs previously versus 173.5 and
179.1 µs now. Reviewed retained runs measured 126.1 and 133.1 µs previously
versus 133.1 and 147.8 µs now. The change binds the reviewed identity.
There is no demonstrated speedup over the former retained path.
The combined focused suite passed 479 tests with one measurement test
deselected, including explicit measures and structural sources.

### Classical transport catalog inspection

`workflow_hotspots/python_catalog_inspection.py` times a checked two-node
derivation and varies available and proposed regimes. Median µs across
three paired processes per build, each taking medians of 101 calls and
51 preparations. The previous binding used `--baseline` and the same
cached release dependencies. A separate native binding was compiling
during timing. Absolute latency varied considerably under load.

| Proposed | Target observed | Steps | Previous fresh | Fresh | Prepare | Run | Fresh / run |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Yes | 100000 | 220.7 | 199.3 | 165.0 | 107.5 | 1.85× |
| 16 | No | 100000 | 754.4 | 752.1 | 759.6 | 151.5 | 4.96× |
| 64 | Yes | 100000 | 2206.5 | 1583.7 | 1376.0 | 174.4 | 9.08× |
| 16 | No | 1 | 747.9 | 734.2 | 627.3 | 174.0 | 4.22× |

The last row measures a budget refusal. All four SHA-256 signatures of
sorted JSON reports or the exception class and message matched across
builds. Every run repeats the search. Tests cover a cancelled policy,
retry, independent report contents and the original evidence ordering.
The transport and public API suites passed 607 tests with six deselected.

### Support-aware decisions and input functionals

`workflow_hotspots/python_composition.py` compares the prior optimized
binding (`--baseline`) with the new binding using the same cached release
dependencies. Median µs over three paired process runs after compilation,
31 evaluations or 15 preparations per block. The mean grid omits one
action. Joint sources use three supported coordinates and seeded draws.
Functionals are the mean grid's expectation or the joint law's probability.

| Input | Operation | Previous fresh | Fresh | Prepare | Run | Fresh / run |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Means | Support | 131.5 | 126.5 | 59.5 | 68.9 | 1.83× |
| Means | Expectation | 70.3 | 71.5 | 59.7 | 11.5 | 6.21× |
| 128 draws | Support | 146.4 | 148.8 | 64.6 | 83.7 | 1.78× |
| 128 draws | Probability | 89.7 | 90.9 | 66.1 | 22.6 | 4.02× |
| 10,000 draws | Support | 642.5 | 648.3 | 214.8 | 424.7 | 1.53× |
| 10,000 draws | Probability | 396.7 | 397.1 | 217.8 | 166.5 | 2.39× |

During a concurrent native build the same comparisons ranged from 1.56×
to 6.29× and fresh probability calls took up to 11.4% longer. After
compilation fresh probability calls differed by at most 1.4%. All six
signatures matched across builds and calls. Checks outside timing cover
the support report or value, standard error, source mode and available
law artifact bytes. The focused run passed 344 tests with four deselected.
All eight prepared cases passed after adding a separate joint regret
refusal check. They include native evidence export and independent replay
of five original-law functionals.

### Z-transport failure snapshots and evidence planning

`workflow_hotspots/python_z_planning.py` times a checked graph with a
missing experimental regime. Median µs over three paired processes,
31 calls and 15 preparations per block, same cached release dependencies
and prior binding with `--baseline`. The two eight-candidate cases supply
a snapshot that must match the stage and catalog. The single candidate
case derives it from the stage.

| Operation | Previous fresh | Fresh | Prepare | Run | Fresh / run |
| --- | ---: | ---: | ---: | ---: | ---: |
| Failure snapshot | 98.3 | 109.1 | 28.0 | 87.7 | 1.24× |
| Assess one of one | 196.0 | 197.0 | 138.3 | 55.5 | 3.55× |
| Assess one of eight | 368.5 | 355.3 | 294.6 | 59.1 | 6.01× |
| Assess all eight | 424.8 | 425.5 | 289.0 | 134.0 | 3.17× |

The first implementation launched a separate worker for lowering. Under
concurrent compilation fresh snapshot latency reached 385.6 µs against
202.8 µs previously. The final implementation releases the GIL for
lowering and keeps the interruptible worker for scientific execution.
The final fresh snapshot still costs 11% more. Prepared plans reuse
checked declarations and repeat the candidate assessment. Snapshot
bytes, report signatures including budget receipts, and ordered exported
proposal bytes matched across all builds. The transport suite passed
609 tests with six deselected, including replay, malformed snapshot
refusal, cancellation and retry.

Repeating the classical catalog measurements above after compilation
gave 1.32×, 3.15×, 8.30× and 3.94× in table order. Previous fresh,
fresh, prepare and run medians in µs were respectively
81.7/81.5/69.7/61.8, 257.5/256.2/219.7/81.3,
749.8/759.3/716.3/91.5 and 248.3/244.5/218.4/62.0.
All four signatures matched again.

The combined transport, composition and API run on the final focused
binding passed 862 tests with ten deselected by the default marker filter.

### Root preparation for discovery and estimation

Run `python_discovery.py --root` with the optimized Python binding. The setup
median includes constructing Discover and preparing the data (11 samples).
Fresh and retained medians use 31 alternating pairs with seed 73 and one
thread. Diagnostics stay enabled. These are within-library comparisons
using cached release dependencies. The root tests also compare exported
estimation bytes and raw discovery signatures and enforce graph review.

| Search and rows | Setup µs | Fresh µs | Run µs | Fresh / run |
| --- | ---: | ---: | ---: | ---: |
| PC-1000 | 381.4 | 339.0 | 175.2 | 1.94× |
| FCI-1000 | 222.9 | 347.5 | 183.2 | 1.90× |
| GES-1000 | 256.4 | 387.2 | 221.0 | 1.75× |
| PCMCI-1000 | 228.8 | 377.1 | 215.2 | 1.75× |
| PC-10000 | 639.1 | 902.2 | 323.6 | 2.79× |
| FCI-10000 | 691.4 | 900.2 | 334.6 | 2.69× |
| GES-10000 | 632.5 | 1234.9 | 648.7 | 1.90× |
| PCMCI-10000 | 672.4 | 1563.4 | 969.8 | 1.61× |

### Retaining typed mechanism programs

Run `python_typed_mechanisms.py --baseline` on the prior optimized binding
and omit the flag on the new binding. Private compiler timings exclude Python
composition. Medians across three runs, each with nine setup and 21 execution
samples, in µs. Focused optimized builds reused cached dependencies.
Signatures cover parameter bytes, transport receipts and seeded contrast
outputs. Fresh transport rose by 4.8%. Large intervals showed no speedup.

| Workload | Prior fresh | Fresh | Setup | Run | Fresh / run |
| --- | ---: | ---: | ---: | ---: | ---: |
| fit-demand | 6123.417 | 6347.791 | 5814.375 | 446.916 | 14.2× |
| refit-demand | 6938.25 | 7066.083 | 6790.125 | 435.958 | 16.21× |
| fit-orders | 6400.083 | 6637.959 | 6001.375 | 744.792 | 8.91× |
| refit-orders | 7235.625 | 7347.333 | 6677.5 | 754.667 | 9.74× |
| transport | 142.041 | 148.917 | 100.542 | 100.208 | 1.49× |
| mean_contrast-256 | 124.584 | 124.125 | 81.625 | 96.041 | 1.29× |
| mean_contrast-10000 | 1583.833 | 1567.125 | 94.5 | 1544.0 | 1.01× |
| mean_contrast_uncertainty-256 | 406.208 | 372.75 | 80.625 | 351.042 | 1.06× |
| mean_contrast_uncertainty-10000 | 10875.792 | 10712.125 | 93.542 | 10561.0 | 1.01× |
| interval-256 | 358.583 | 350.791 | 85.625 | 329.959 | 1.06× |
| interval-10000 | 10761.666 | 10403.875 | 94.666 | 10458.792 | 0.99× |

### Python composition of forecast and reconciliation

With the optimized binding and cached dependencies, the two-series fixture
from `python/tests/test_nowcast.py` took 272.7 µs to prepare, 548.9 µs to
prepare and execute, and 246.8 µs to execute again (2.22×). These are
medians across 11 batches of 100 calls per case, excluding declaration
construction. Reproduce with the tests directory on PYTHONPATH.

```python
from statistics import median
from timeit import repeat
import antecedent as ant
from test_nowcast import pair_declaration, plan

request = ant.Reconcile(ant.Forecast(pair_declaration()), plan())
prepared = ant.prepare(request)
for operation in (lambda: ant.prepare(request), lambda: ant.prepare(request).run(), prepared.run):
    print(median(repeat(operation, number=100, repeat=11)) * 10000)
```

The native plan includes node names in its identity. Supply the original
names to reproduce an existing graph's bytes. Repeated references share one
producer. Separately constructed producers remain distinct.

### Estimation feeding a decision

Run `python_composed_decision.py` with the optimized binding and `python/tests`
on PYTHONPATH. Seven batches of five calls, median per call in µs. A fixed
64-draw conjugate response curve with two doses uses seed 11. Preparation
includes data binding. Each run fits again. The script compares inspection
and serialized decision bodies against the direct contract compiler. These
are reuse ratios using cached dependencies, without an external comparator.

| Rows | Contract | Prepare | Prepare and run | Run | Reuse |
| ---: | --- | ---: | ---: | ---: | ---: |
| 240 | Ordinary | 1304.0 | 2157.0 | 735.6 | 2.93× |
| 240 | Trade-off | 1224.1 | 2101.4 | 746.5 | 2.82× |
| 10000 | Ordinary | 1529.2 | 2627.5 | 1192.6 | 2.20× |
| 10000 | Trade-off | 1506.9 | 3208.5 | 1337.7 | 2.40× |

### Sensitivity surface and confounder valuation

Run `python_sensitivity_surface.py` with `python/tests` on PYTHONPATH, adding
`--baseline` on the prior optimized binding. Each cell reports the median of
three runs of 15 rotating batches of five calls, in µs. Focused optimized
bindings reused release dependencies. Concurrent compilation affected timing,
especially between processes. The reuse factor uses fresh and retained times
from the same binding. The hashes of the decision bodies, and of the value
frames including prior and source identities, matched across bindings.

| Operation and grid size | Prior fresh | Fresh | Bind | Run | Reuse |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decision 3 | 141.7 | 169.7 | 56.6 | 101.8 | 1.67× |
| Value 3 | 141.6 | 141.4 | 33.0 | 120.1 | 1.18× |
| Decision 101 | 2072.2 | 2011.3 | 64.7 | 1963.8 | 1.02× |
| Value 101 | 1978.5 | 1865.7 | 42.2 | 1847.2 | 1.01× |

Small fresh decision timings ranged from 153.5 to 249.9 µs in the new
binding. The median rose 20% against the previous process. The large-grid
work is still evaluated and rendered on every run. The tests cover
cancellation and reuse, subranges, unsupported sampling composition and
invalid prior length.

### Retained operation coverage

The following reports separate binding from repeated execution on macOS
arm64. Python measurements use CPython 3.11 and focused optimized native
bindings. For a single request compare the fresh columns. For a fixed
declaration used repeatedly, include binding once and the run cost for
each execution. Changes to live sources still require validation.

- [Supplied calculations and live sessions](workflow_hotspots/supplied_calculations.md)
  measured the 10,000-observation Rust normal mean at 216.73 µs published,
  196.00 µs to bind and 26.03 µs per retained run. Python took 324.26 µs
  fresh and 75.76 µs per retained run. Conditional ranking stayed near parity.
- [Evidence and predictive operations](workflow_hotspots/evidence_and_predictive.md)
  measured 1,000-case empirical CRPS at 1,197.21 µs fresh, 1,204.71 µs
  to bind and 18.96 µs to run. The first call costs more with preparation.
- [Joint laws and supplied requests](workflow_hotspots/joint_and_supplied.md)
  includes discovery, diagnostics and comparisons of result identities.
- [Supplied decisions](workflow_hotspots/supplied_decisions.md) records
  how much time remains in ranking after binding.
- [Transport and supplied requests](workflow_hotspots/transport_and_supplied_requests.md)
  includes the projected likelihood pilot, where repeated execution gained
  only 1.01×. The scientific calculation still runs on each request.

### Python forecast delivery and evidence access

[Forecast export probe](workflow_hotspots/python_forecast_export.py), optimized
development builds on macOS arm64, one thread, median µs over 101 calls after
three warmups. Baseline b120a53481. Each call reconciles a prepared nowcast.
The report column includes delivery plus reading content digest, law identity
and maximum violation. SHA-256 over all draw bytes and these fields agreed
before and after in every group.

| Draws | Stream | Array before | Array after | Report before | Report after |
|---:|---|---:|---:|---:|---:|
| 1,000 | Fixed | 185.08 | 93.12 | 185.17 | 143.96 |
| 1,000 | Cache disabled | 177.42 | 133.88 | 177.58 | 185.50 |
| 1,000 | Changing seed | 205.00 | 156.79 | 205.21 | 208.04 |
| 10,000 | Fixed | 1123.38 | 278.12 | 1123.50 | 553.00 |
| 10,000 | Cache disabled | 1073.33 | 807.54 | 1073.58 | 1082.79 |
| 10,000 | Changing seed | 1132.50 | 842.04 | 1132.67 | 1117.58 |

The execution context now retains eligible standard normals across temporary
workers. Projection and coherence checks still run for each request. Rust
retains a bounded original sample for deferred report encoding independently
of NumPy storage. Explicit memory limits and oversized samples use eager
encoding. With new seeds or disabled reuse, full access costs about the same
and can be slightly slower. Array-only calls avoid the encoding work.

### Fresh adjustment with diagnostics

Same builds and thread limits as the forecast probe. Using the comparative
adjustment fixture, time ant.prepare and ant.estimate separately on every
iteration, with no retained study across iterations. Medians in µs over 100
calls after three warmups, excluding success extraction and ATE access.

| Rows | Prepare before | Prepare after | Estimate before | Estimate after |
|---:|---:|---:|---:|---:|
| 1,000 | 962 | 852 | 1583 | 1492 |
| 10,000 | 1521 | 1379 | 2547 | 2170 |

These are combined measurements for Python declaration retention and Rust
evidence generation. Python binds cached signatures and detaches declarations
once. Rust reuses the checked design for matching inputs and computes one
triangle of the Gram matrix in original row order. Changed inputs still rebind.
The [comparative report](../comparative/report.md) times the complete fresh
call against statsmodels fitting an already constructed design.

### Attaching the executed Python study

The completed branch needs its own private study reference. A shallow Pydantic
copy preserves the validated, frozen result fields without repeating post-init
and traversing the scientific evidence. Public model updates retain their usual
validation and freeze behavior. The regression test checks that the original
result has no attached study and that the shared contract rejects mutation.

In the comparative adjustment fixture (optimized macOS arm64, 120 calls per
path after five warmups, baseline eb81c31096, median ms), the fresh path
includes preparation and the retained path uses the executed study. ATE bits
matched at both sizes. These isolated timings exclude the external reference.

| Rows | Fresh before | Fresh after | Retained before | Retained after |
|---:|---:|---:|---:|---:|
| 1,000 | 2.427 | 2.197 | 1.274 | 1.141 |
| 10,000 | 3.839 | 3.357 | 1.621 | 1.448 |

## Sequential DR and sharp regression discontinuity

On macOS arm64, run [the stage probe](workflow_hotspots/python_regime_rd.py)
in the specialist environment with benchmarks/comparative on PYTHONPATH.
Each cell gives median preparation / estimation milliseconds over 12 calls
after two warmups. The probe constructs the query outside the timer. The
[external comparison](../comparative/report.md#specialist-comparisons)
includes query construction. Stage medians do not sum to those fresh calls.

| Fixture | 2286dbc1e4 | Python retention only | 096479df33 |
| --- | ---: | ---: | ---: |
| DR, 2 decisions | 10.826 / 6.198 | 2.338 / 5.521 | 2.389 / 4.712 |
| DR, 8 decisions | 22.130 / 15.028 | 4.766 / 14.203 | 4.768 / 10.972 |
| DR, 16 decisions | 37.427 / 27.563 | 7.955 / 25.796 | 8.033 / 19.428 |
| RD, 1,000 rows | 0.843 / 4.538 | 0.783 / 4.461 | 0.791 / 3.711 |
| RD, 10,000 rows | 1.145 / 30.954 | 1.258 / 31.549 | 1.302 / 24.634 |

Six profiled 16-decision calls made 5.68 million Python calls, dominated by
retaining, freezing and replaying declarations. Sharing detached immutable
scalar rows removes repeated walks. Live reasoning now reads a projection of
identification evidence without duplicating the query. Full records remain available.

In six profiled 10,000-row RD calls the native estimator took 180 of 204 ms.
With 0, 50, 100 and 200 bootstrap refits, estimation took 2.662, 9.814, 17.464
and 31.900 ms before and 2.946, 8.468, 13.983 and 24.682 ms after. These
controls isolate the cost of resampling. The default retains 199 refits,
the same seeded draws, row order, pivoted QR, rank checks and residual sum
of squares. Dense four-column gathers reuse buffers and refits omit the
unused residual vector.

All nine result fingerprints matched across revisions, including the complete
execution record bytes and excluding only clock fields. A separate exact
comparison covered the five default fixtures and 12 seeded RD cases with
large offsets, varying sample sizes, two workers and four variance estimators.

Fresh specialist calls with query construction, median milliseconds over
12 timed calls per implementation from separate baseline and optimized runs.
The baseline was remeasured before editing. The optimized run used cf672574ab.

| Fixture | 2286dbc1e4 | Optimized | Speedup |
| --- | ---: | ---: | ---: |
| DR, 2 decisions | 24.175 | 8.579 | 2.82× |
| DR, 8 decisions | 49.973 | 17.968 | 2.78× |
| DR, 16 decisions | 86.954 | 30.915 | 2.81× |
| RD, 1,000 rows | 5.525 | 4.540 | 1.22× |
| RD, 10,000 rows | 32.513 | 25.724 | 1.26× |

## Fresh estimator performance defects

The [stage probe](workflow_hotspots/python_regime_rd.py) now splits the estimation
column above into three parts. Run with the specialist environment and the same
thread limits as the comparison. The table shows medians in ms at 1e9aa5bbeb.
Execution includes dispatch and native estimation outside the Python result
wrapper. Evidence includes native record construction, JSON interchange and
reasoning slots. Other wrapping includes freezing the report. The probe times
the original functions and checks fresh versus explicitly prepared fingerprints.
All 16 fingerprints also matched ba0350b233 across revisions. Columns are
independent medians, excluding fixture and query construction.

| Fixture | Prepare | Execute | Evidence | Other wrapping |
| --- | ---: | ---: | ---: | ---: |
| Sharp RD, 1k | 0.912 | 2.850 | 0.492 | 0.583 |
| Sharp RD, 10k | 1.161 | 23.076 | 0.426 | 0.562 |
| Panel, 1k subjects | 2.534 | 1.459 | 1.863 | 0.468 |
| Panel, 10k subjects | 21.718 | 13.768 | 18.073 | 1.436 |
| Matching, 1k | 0.783 | 0.831 | 0.318 | 0.457 |
| Matching, 10k | 1.228 | 5.135 | 0.387 | 0.522 |
| Matching, 100k | 3.949 | 55.209 | 0.490 | 0.629 |
| Adjustment, 1k | 0.777 | 0.416 | 0.402 | 0.485 |
| Adjustment, 10k | 1.384 | 0.847 | 0.716 | 0.528 |
| DR, 2 decisions | 2.404 | 1.253 | 2.377 | 1.210 |
| DR, 8 decisions | 4.933 | 2.992 | 6.429 | 1.758 |
| DR, 16 decisions | 8.397 | 5.332 | 12.011 | 2.509 |

- Panel preparation fell from 29.870 to 21.718 ms at 10k subjects after
  vectorizing binary checks and converting integer identifiers in bulk.
  Whole calls fell from 62.080 to 55.749 ms in the isolated paired rerun.
  The live record still carries 587,079 bytes including the panel design.
- DR's live record grows from 109,164 to 694,258 bytes. The target carries the
  row-level declaration. Reducing the cost of that round trip alone would
  leave both preparation and execution slower than the reference.
- Matching at 10k spends about 2.1 ms outside execution. That fixed cost is
  less significant at 100k. At 1k even execution alone needs attention.
- Fresh adjustment reconstructs the study and its scientific record. The
  statsmodels fixture receives a preassembled design and fits OLS. At 10k
  preparation alone exceeds the reference. The remaining execution cost
  also exceeds it, so Python packaging cannot explain the entire gap.
- RD at 10k takes 1.820, 7.207, 12.355 and 22.948 ms outside wrapping with
  0, 50, 100 and 200 bootstrap refits. With 199 default refits, about 21 ms
  is attributable to resampling. Even eliminating the wrapper would leave
  the dominant cost. These controls do not replace the default comparison.

## Shared native evidence construction

Compare f13bbcbf0d with 1ff0f159a8 on macOS arm64, optimized development
builds. In the specialist environment, run the [stage probe](workflow_hotspots/python_regime_rd.py)
with `--records` and benchmarks/comparative on PYTHONPATH. Each call rebuilds
a native execution record on an already executed handle and returns JSON to
Python. Live uses the reasoning projection, full includes the identification
query. Neither timing includes Python parsing, estimation or artifact export.

After one warmup per mode, alternate modes for 24 calls each, checking exact
record equality on each call outside timing. Values are means of the two
process medians in ms, run in baseline, optimized, optimized, baseline order.
Regime sizes count decisions, panel sizes count subjects, others count rows.

| Case | Live before | Live after | Speedup | Full before | Full after | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| regime · 2 | 1.3499 | 1.0732 | 1.26× | 1.6668 | 1.3878 | 1.20× |
| regime · 8 | 3.7111 | 2.8153 | 1.32× | 4.6517 | 3.7655 | 1.24× |
| regime · 16 | 6.8123 | 4.9838 | 1.37× | 8.6800 | 6.8765 | 1.26× |
| rd · 1000 | 0.1744 | 0.1639 | 1.06× | 0.1820 | 0.1690 | 1.08× |
| panel · 1000 | 1.4500 | 1.0619 | 1.37× | 1.6212 | 1.2407 | 1.31× |
| matching · 1000 | 0.1569 | 0.1413 | 1.11× | 0.1666 | 0.1486 | 1.12× |
| adjustment · 1000 | 0.2137 | 0.1956 | 1.09× | 0.2222 | 0.2024 | 1.10× |
| rd · 10000 | 0.1797 | 0.1666 | 1.08× | 0.1877 | 0.1748 | 1.07× |
| panel · 10000 | 12.9111 | 9.4981 | 1.36× | 14.7049 | 11.2400 | 1.31× |
| matching · 10000 | 0.1565 | 0.1509 | 1.04× | 0.1636 | 0.1547 | 1.06× |
| adjustment · 10000 | 0.5120 | 0.4867 | 1.05× | 0.5172 | 0.4940 | 1.05× |
| matching · 100000 | 0.1565 | 0.1442 | 1.09× | 0.1626 | 0.1503 | 1.08× |

The canonical CBOR stream is buffered in 16 KiB batches before hashing.
Claim assembly moves execution observations aside during hashing and restores
them before returning the body. The emitted contract consumes that claim's
identities, reasoning, execution wire and seal once. There is no cross-call cache.

The timings measure the combined changes. All 12 fixtures matched across
all four processes for SHA-256 fingerprints covering live and full record
bytes, exported artifact bytes and result data excluding clock fields.
All 16 ordinary stage probe fingerprints matched as well. In that separate
run, 16-decision DR preparation fell from 8.022 to 5.941 ms, execution outside
wrapping from 5.264 to 3.228 ms and live evidence including Python conversion
from 11.640 to 9.485 ms. JSON conversion and Python report construction remain
substantial even after reducing native digest work.

## Direct Rust to Python execution records

At c7b0cefab8 the ordinary and quantity-labelled result paths transfer the
projected record directly into Python containers. They still use the same
native value tree as the compatibility JSON method. This removes formatting,
UTF-8 text transfer and parsing. It retains the full contract and leaves
claim generation, scientific diagnostics, sealing and artifact export intact.

Run the [stage probe](workflow_hotspots/python_regime_rd.py) with `--bridge`
in the specialist environment on macOS arm64 with the optimized development
extension. For each frozen result, compare the direct method with the same
build's compatibility JSON method plus Python decoding. Both return Python
objects. Check the ordered scalar representation at warmup and equality
after each timed call. Alternate order within 24 pairs per mode. Each cell
is the median of three process medians in ms. Live uses the reasoning
projection. Full includes the identification query. Sizes denote decisions
for regime, subjects for panel and rows otherwise.

| Case | Live JSON | Live direct | Speedup | Full JSON | Full direct | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| regime · 2 | 1.8412 | 0.9486 | 1.94× | 2.8414 | 1.1217 | 2.53× |
| regime · 8 | 5.1877 | 2.3299 | 2.23× | 8.7964 | 2.9693 | 2.96× |
| regime · 16 | 9.7893 | 4.1058 | 2.38× | 16.0596 | 4.9120 | 3.27× |
| rd · 1000 | 0.2514 | 0.1824 | 1.38× | 0.2655 | 0.1913 | 1.39× |
| panel · 1000 | 1.3332 | 1.1364 | 1.17× | 1.7084 | 1.3294 | 1.29× |
| matching · 1000 | 0.2216 | 0.1599 | 1.39× | 0.2319 | 0.1617 | 1.43× |
| adjustment · 1000 | 0.3073 | 0.2251 | 1.37× | 0.3285 | 0.2400 | 1.37× |
| rd · 10000 | 0.2534 | 0.1854 | 1.37× | 0.2570 | 0.1793 | 1.43× |
| panel · 10000 | 11.2166 | 9.7241 | 1.15× | 14.3538 | 11.4310 | 1.26× |
| matching · 10000 | 0.2389 | 0.1726 | 1.38× | 0.2398 | 0.1750 | 1.37× |
| adjustment · 10000 | 0.6097 | 0.5337 | 1.14× | 0.6370 | 0.5443 | 1.17× |
| matching · 100000 | 0.2318 | 0.1686 | 1.37× | 0.2358 | 0.1636 | 1.44× |

Against 5e499f45a6, all 16 stage fingerprints and all 12 sets of result,
live and full record, and exported artifact fingerprints matched. In the
separate stage probe, reasoning including Python slot construction fell
from 9.966 to 4.410 ms for 16 decisions and 15.562 to 13.989 ms for 10k
panel subjects. The bridge benchmark isolates transfer cost. Preparation,
estimation and freezing the final report remain outside its timer.

## Direct transfer of row-aligned evidence columns

Use the same `--bridge` probe as above. The direct columns below compare the
previous direct transfer to aa444faa11 with the Rust dependencies held at
e2ae244b08. Both builds used optimized development settings with thin LTO.
Each cell is the median of three process medians (24 calls per mode, ms).
Process order and [paired workflow results](../comparative/specialist.md#panel-and-longitudinal-column-transfer)
are recorded separately. Only panel and regime use this optimization.

| Case | Live before | Live after | Speedup | Full before | Full after | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| regime · 2 | 0.9638 | 0.8094 | 1.19× | 1.1439 | 0.9798 | 1.17× |
| regime · 8 | 2.3274 | 2.0034 | 1.16× | 2.8210 | 2.4629 | 1.15× |
| regime · 16 | 4.0077 | 3.5360 | 1.13× | 4.8483 | 4.2780 | 1.13× |
| panel · 1000 | 1.0814 | 0.9839 | 1.10× | 1.2402 | 1.1352 | 1.09× |
| panel · 10000 | 9.6223 | 8.2778 | 1.16× | 11.3058 | 9.9477 | 1.14× |

The bridge transfers long scalar vectors directly from an owned presentation
copy after sealing. It still returns the complete eager query. Ordered JSON
comparisons checked scalar types and field order. The 12 sets of result,
record and artifact fingerprints and all 16 stage fingerprints matched.

## Compiled declaration reuse

The compiled program and evidence frame share the population-bound query.
An unchanged question reuses its digest. Retargeting still derives the
original question identity separately. Evidence construction borrows the
identification certificate until it needs owned fields for export.

Compared the compiler at `9075c4362a` with `e0b84e8ef3` on macOS arm64 using
the same release development dependencies from the shared checkout.
Five process pairs alternated build order. Each process took the median of
12 fresh runs after two warmups. Cells show medians across processes in ms
before → after (speedup). [Raw process medians](workflow_hotspots/declarations.json)

| Fixture | Prepare + estimate | First record | Repeat record |
|---|---:|---:|---:|
| panel-1000 | 2.052 → 1.958 (1.05×) | 0.857 → 0.697 (1.23×) | 0.663 → 0.585 (1.13×) |
| panel-10000 | 19.027 → 18.364 (1.04×) | 8.126 → 6.545 (1.24×) | 6.476 → 5.662 (1.14×) |
| regime-2 | 1.317 → 1.168 (1.13×) | 0.664 → 0.619 (1.07×) | 0.620 → 0.612 (1.01×) |
| regime-8 | 3.247 → 2.827 (1.15×) | 1.693 → 1.659 (1.02×) | 1.661 → 1.657 (1.00×) |
| regime-16 | 5.836 → 4.975 (1.17×) | 3.085 → 3.032 (1.02×) | 3.025 → 3.023 (1.00×) |

Panel sizes count subjects with two rows each. Regime sizes count decisions
for 1,000 subjects. Timing starts after input and study construction.
Both records use the same retained estimate. Repeat regime record times
were effectively unchanged. Outside timing, all five CBOR records and five
exported artifacts matched byte for byte between builds. First and repeat
records also matched.

Run the same probe against both libraries in separate output directories.

```sh
cargo build --offline --locked --release -p antecedent --features development,measurement-internal,ml-full,ml-neural --lib
b=benchmarks/performance/workflow_hotspots
out=$(mktemp -d)
ANTECEDENT_RLIB=target/release/libantecedent.rlib python3 "$b/build.py" declarations - "$out/probe"
"$out/probe" "$out"
```
