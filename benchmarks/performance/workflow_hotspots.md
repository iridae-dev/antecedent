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
