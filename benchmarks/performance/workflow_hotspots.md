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
