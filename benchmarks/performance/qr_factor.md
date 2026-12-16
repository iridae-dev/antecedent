# Pivoted QR measurements

Baseline 94ea32a9e5 on arm64 macOS. Each candidate runs against the original factor and solve outputs before timing. Times are median batch microseconds in alternating process order. The pivot timer excludes matrix construction. The factor timer includes equilibration and gathering. The solve timer includes validation, factorization, rank checks, solution and residual sum of squares. Gather is an unchanged control.

## Incremental measurements

Each step compares against the previous retained implementation. Step 1 uses 51 pairs following a noisy 13-pair pilot. Steps 2–4 use 13 pairs each. Step 4 lists the eligible widths.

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
| **2. stream row-scaled QR equilibration into the factor workspace** | | | |
| weighted-32x1 | 5170 | 5416 | 0.95× |
| weighted-128x1 | 7588 | 6744 | 1.13× |
| weighted-1024x1 | 3635 | 2681 | 1.36× |
| weighted-32x2 | 6628 | 6003 | 1.10× |
| weighted-128x2 | 5515 | 4494 | 1.23× |
| weighted-129x2 | 6787 | 6396 | 1.06× |
| weighted-1024x2 | 7496 | 5512 | 1.36× |
| weighted-4096x2 | 7308 | 5202 | 1.40× |
| weighted-1024x5 | 9876 | 7529 | 1.31× |
| weighted-4097x9 | 15277 | 12729 | 1.20× |
| weighted-2048x4 | 7291 | 4723 | 1.54× |
| weighted-2048x8 | 7288 | 5364 | 1.36× |
| weighted-2048x16 | 9880 | 7965 | 1.24× |
| weighted-2048x24 | 9092 | 7508 | 1.21× |
| weighted-2048x64 | 9086 | 8288 | 1.10× |
| weighted-4096x8 | 7962 | 5749 | 1.38× |
| weighted-4096x24 | 8812 | 7266 | 1.21× |
| weighted-4096x64 | 21831 | 18571 | 1.18× |
| weighted-6144x24 | 13908 | 14101 | 0.99× |
| weighted-8192x32 | 31809 | 12736 | 2.50× |
| weighted-8192x5 | 14813 | 7885 | 1.88× |
| weighted-16384x16 | 19492 | 8473 | 2.30× |
| weighted-2049x24 | 10804 | 9163 | 1.18× |
| **3. vectorize finite input checks before weighted QR** | | | |
| weighted-32x1 | 4969 | 4923 | 1.01× |
| weighted-128x1 | 6891 | 6268 | 1.10× |
| weighted-1024x1 | 3232 | 2204 | 1.47× |
| weighted-32x2 | 7916 | 5924 | 1.34× |
| weighted-128x2 | 5735 | 4527 | 1.27× |
| weighted-129x2 | 7075 | 5628 | 1.26× |
| weighted-1024x2 | 5816 | 5023 | 1.16× |
| weighted-4096x2 | 5517 | 4475 | 1.23× |
| weighted-1024x5 | 8450 | 7070 | 1.20× |
| weighted-4097x9 | 14084 | 12505 | 1.13× |
| weighted-2048x4 | 4863 | 4396 | 1.11× |
| weighted-2048x8 | 5956 | 5449 | 1.09× |
| weighted-2048x16 | 8821 | 7884 | 1.12× |
| weighted-2048x24 | 8334 | 8126 | 1.03× |
| weighted-2048x64 | 8677 | 7920 | 1.10× |
| weighted-4096x8 | 6467 | 6276 | 1.03× |
| weighted-4096x24 | 7468 | 6705 | 1.11× |
| weighted-4096x64 | 20349 | 20260 | 1.00× |
| weighted-6144x24 | 12793 | 11780 | 1.09× |
| weighted-8192x32 | 13353 | 12848 | 1.04× |
| weighted-8192x5 | 7514 | 8201 | 0.92× |
| weighted-16384x16 | 8491 | 9339 | 0.91× |
| weighted-2049x24 | 7831 | 8075 | 0.97× |
| **4. store short QR pivot permutations inline** | | | |
| pivot-32x1 | 970 | 671 | 1.45× |
| pivot-128x1 | 1691 | 1499 | 1.13× |
| pivot-1024x1 | 933 | 889 | 1.05× |
| pivot-32x2 | 1772 | 1517 | 1.17× |
| pivot-128x2 | 1673 | 1575 | 1.06× |
| pivot-129x2 | 2557 | 2442 | 1.05× |
| pivot-1024x2 | 3044 | 3005 | 1.01× |
| pivot-4096x2 | 2921 | 2940 | 0.99× |
| pivot-2048x4 | 2894 | 2884 | 1.00× |
