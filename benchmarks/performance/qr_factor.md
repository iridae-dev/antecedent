# Pivoted QR measurements

Baseline 94ea32a9e5 on arm64 macOS. Each candidate runs against the original factor and solve outputs before timing. Times are median batch microseconds in alternating process order. The pivot timer excludes matrix construction. The factor timer includes equilibration and gathering. The solve timer includes validation, factorization, rank checks, solution and residual sum of squares. Gather is an unchanged control.

## Incremental measurements

Each step compares against the previous retained implementation. Step 1 uses 51 pairs following a noisy 13-pair pilot.

| Batch | Before µs | After µs | Ratio |
| --- | ---: | ---: | ---: |
| **1. skip pivot bookkeeping for single-column QR factors** | | | |
| gather-32x1 | 269 | 276 | 0.97× |
| factor-32x1 | 1366 | 1173 | 1.16× |
| solve-32x1 | 5579 | 5393 | 1.03× |
| pivot-32x1 | 1143 | 924 | 1.24× |
| gather-128x1 | 592 | 590 | 1.00× |
| factor-128x1 | 2214 | 2004 | 1.10× |
| solve-128x1 | 7753 | 7632 | 1.02× |
| pivot-128x1 | 1912 | 1707 | 1.12× |
| gather-1024x1 | 385 | 387 | 0.99× |
| factor-1024x1 | 1092 | 1070 | 1.02× |
| solve-1024x1 | 2972 | 2934 | 1.01× |
| pivot-1024x1 | 976 | 943 | 1.03× |
