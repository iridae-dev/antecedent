# Pivoted QR measurements

Baseline 94ea32a9e5 on arm64 macOS. Each candidate runs against the original factor and solve outputs before timing. Times are median batch microseconds in alternating process order. The pivot timer excludes matrix construction. The factor timer includes equilibration and gathering. The solve timer includes validation, factorization, rank checks, solution and residual sum of squares. Gather is an unchanged control.

## Results through 864aba855e

The main improvement inside the pivot loop was on short, narrow designs. A single column has no pivot choice. The specialized path uses the original scaled norm, Householder routine and triangular rescaling. Degenerate norms and unusual strides retain the general path. Permutations of up to four entries now stay inline. Prepared resampling still stores a vector and checks its capacity against the existing cache budget.

With matrix preparation excluded, the 32 × 1 pivot batch fell from 1,141 to 669 µs (1.71×). The 128 × 1 and 128 × 2 batches improved 1.24× and 1.14×. The general multi-column reflector computation is still Faer's. There is no consistent evidence of faster wide pivot arithmetic.

The larger gains came from row-scaled QR. Input checks now scan contiguous slices, the maximum absolute bit pattern detects nonfinite products while finding each weighted scale, and the factor workspace is filled column by column. Multiplication still precedes division by the column scale. In 31 pairs, the 1,024 × 2 and 4,096 × 2 weighted solves improved 1.57× and 1.61×. The 2,048 × 24 solve improved 1.24×. The ordinary bootstrap route enters QR with weights already applied. Its complete refit timings changed by only 1–2% across 101 pairs.

All 161 timed cases and extra factor checks matched the starting implementation. The focused test binary passed 41 tests. One full-size performance comparison remained ignored. No workspace build or calibration run was needed.

### Longer paired comparisons

The weighted rows include the entire row-scaled solve. The three bootstrap rows time complete unpenalized refits. The design and data-only RSS rows from the bootstrap harness are controls. The latter is a separate ridge component. Timings on this shared machine varied considerably, even for unchanged controls. Treat the largest ratios cautiously.

| Batch | Before µs | After µs | Ratio |
| --- | ---: | ---: | ---: |
| weighted-32x1 | 5551 | 4424 | 1.25× |
| weighted-128x1 | 8115 | 5973 | 1.36× |
| weighted-1024x1 | 3653 | 2234 | 1.64× |
| weighted-32x2 | 6370 | 5804 | 1.10× |
| weighted-128x2 | 5563 | 4145 | 1.34× |
| weighted-129x2 | 6816 | 5471 | 1.25× |
| weighted-1024x2 | 7702 | 4902 | 1.57× |
| weighted-4096x2 | 7148 | 4447 | 1.61× |
| weighted-1024x5 | 9844 | 6847 | 1.44× |
| weighted-4097x9 | 15069 | 10976 | 1.37× |
| weighted-2048x4 | 6700 | 4172 | 1.61× |
| weighted-2048x8 | 7290 | 4895 | 1.49× |
| weighted-2048x16 | 9847 | 7640 | 1.29× |
| weighted-2048x24 | 9023 | 7248 | 1.24× |
| weighted-2048x64 | 9052 | 7873 | 1.15× |
| weighted-4096x8 | 8150 | 5287 | 1.54× |
| weighted-4096x24 | 11195 | 6793 | 1.65× |
| weighted-4096x64 | 39723 | 20302 | 1.96× |
| weighted-6144x24 | 32095 | 23652 | 1.36× |
| weighted-8192x32 | 28993 | 25081 | 1.16× |
| weighted-8192x5 | 20712 | 10140 | 2.04× |
| weighted-16384x16 | 14134 | 8657 | 1.63× |
| weighted-2049x24 | 12302 | 8709 | 1.41× |
| bootstrap-128 | 757 | 740 | 1.02× |
| design-bootstrap-128 | 694 | 695 | 1.00× |
| rss-bootstrap-128 | 538 | 539 | 1.00× |
| bootstrap-1024 | 1175 | 1153 | 1.02× |
| design-bootstrap-1024 | 1214 | 1221 | 0.99× |
| rss-bootstrap-1024 | 597 | 592 | 1.01× |
| bootstrap-4097 | 1904 | 1893 | 1.01× |
| design-bootstrap-4097 | 1777 | 1765 | 1.01× |
| rss-bootstrap-4097 | 982 | 961 | 1.02× |

## Methods

The [builder](qr_factor/build.py) compiles the stats crate with the selected Git revision of faer_backend.rs, rustc 1.97.1, optimization and thin LTO. Both sides use the same release dependencies and [probe](qr_factor/probe.rs). Run from the repository root with the compatible release libraries under target/release and target/release/deps.

```sh
set -e
b=benchmarks/performance
out=$(mktemp -d)
python3 "$b/qr_factor/build.py" 94ea32a9e5 "$out/start"
python3 "$b/qr_factor/build.py" 864aba855e "$out/end"
python3 "$b/pair_resampling.py" "$out/start" "$out/end" '' 7
python3 "$b/pair_resampling.py" "$out/start" "$out/end" weighted- 31
python3 "$b/pair_resampling.py" "$out/start" "$out/end" bootstrap- 101
"$out/end" overhead >/dev/null
```

The full comparison includes 23 matrix shapes and 4,500 additional cases with 1–3 columns. Cases include zero columns, ties, rank deficiency, signed zero, extreme scale differences and near collinearity. Each shape also runs after normalization and with separate row weights. The paired runner compares complete stdout bytes on every invocation. It checks every stored QR and Householder entry, both permutations, rank and reciprocal condition estimate, coefficient bits, RSS bits and refusals on the direct factors. The weighted path additionally checks the in-place factor buffer, rank, reciprocal condition estimate and coefficients. No accuracy tolerances are used.

Batch sizes vary by shape and are fixed across revisions. The pivot timer starts after matrix construction with the same recommended block size and serial scope as the production solver. The direct Faer control preallocates coefficient storage, both permutations and scratch. The production timer includes result allocations and workspace checks. The control alternates the order of the two implementations within one process for 13 pairs. The ratios in the control table are production time divided by direct library time. Near one means little measurable overhead. This comparison does not establish a hardware ceiling.

## Experiments excluded from production

- A two-column specialization changed a negative zero in the upper triangle of a 2 × 2 identity fixture with negative-zero off-diagonal entries. The fitted coefficients agreed. The stored factor failed the bit check, and larger two-column cases also slowed down.
- Offsetting page-aligned column strides improved several exploratory shapes. A separate 13-pair comparison found at most 1.05× at the targeted widths and a slowdown to 0.92× for 2,048 × 8. The extra storage was not justified.
- Skipping equilibration for unit-scale inputs gave little consistent gain. Faer's squared norm also uses a different accumulation order from its scaled norm. The production path keeps the original scaled norm, reflector construction, rank tolerance and scratch admission.

## Direct Faer comparison

Two runs show the effect of contention. For example, the small 32 × 2 case took 34% and 41% longer than the preallocated library control. The wider cases varied in both directions. The preallocated control excludes the cost of owning and returning the factors. Ratios below one on the unchanged wide path are a warning about timing variability.

| Rows × columns | Direct µs | Production µs | Ratio | Direct repeat µs | Production repeat µs | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 × 1 | 583 | 669 | 1.15× | 585 | 690 | 1.18× |
| 128 × 1 | 1322 | 1471 | 1.11× | 1322 | 1486 | 1.12× |
| 1024 × 1 | 891 | 906 | 1.02× | 887 | 912 | 1.03× |
| 32 × 2 | 1139 | 1524 | 1.34× | 1136 | 1598 | 1.41× |
| 128 × 2 | 1481 | 2015 | 1.36× | 1648 | 1836 | 1.11× |
| 129 × 2 | 4706 | 4182 | 0.89× | 2212 | 2458 | 1.11× |
| 1024 × 2 | 5244 | 4980 | 0.95× | 2738 | 3028 | 1.11× |
| 4096 × 2 | 2888 | 3580 | 1.24× | 4323 | 3869 | 0.89× |
| 1024 × 5 | 10262 | 11953 | 1.16× | 4978 | 5993 | 1.20× |
| 4097 × 9 | 19972 | 16218 | 0.81× | 14678 | 14690 | 1.00× |
| 2048 × 4 | 3433 | 6954 | 2.03× | 2869 | 2882 | 1.00× |
| 2048 × 8 | 4711 | 5451 | 1.16× | 7386 | 3813 | 0.52× |
| 2048 × 16 | 6428 | 19271 | 3.00× | 6431 | 8330 | 1.30× |
| 2048 × 24 | 6473 | 7210 | 1.11× | 9667 | 8172 | 0.85× |
| 2048 × 64 | 7354 | 7361 | 1.00× | 8041 | 9407 | 1.17× |
| 4096 × 8 | 6777 | 6629 | 0.98× | 4174 | 4170 | 1.00× |
| 4096 × 24 | 7319 | 13156 | 1.80× | 5817 | 8024 | 1.38× |
| 4096 × 64 | 55374 | 42246 | 0.76× | 29282 | 37952 | 1.30× |
| 6144 × 24 | 13100 | 13239 | 1.01× | 26586 | 9266 | 0.35× |
| 8192 × 32 | 24909 | 23862 | 0.96× | 13119 | 27854 | 2.12× |
| 8192 × 5 | 12157 | 13559 | 1.12× | 5261 | 5276 | 1.00× |
| 16384 × 16 | 6450 | 10338 | 1.60× | 7362 | 9509 | 1.29× |
| 2049 × 24 | 10517 | 9522 | 0.91× | 16731 | 6753 | 0.40× |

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

## Combined seven-pair comparison

The unit rows repeat the factor and solve timers after normalizing the input columns. Gather measures the matrix copy and equilibration alone. All rows use the batch counts in the probe. These elapsed times overlap and cannot be summed.

| Batch | Before µs | After µs | Ratio |
| --- | ---: | ---: | ---: |
| gather-32x1 | 263 | 242 | 1.09× |
| factor-32x1 | 1475 | 936 | 1.58× |
| solve-32x1 | 5314 | 5289 | 1.00× |
| unit-factor-32x1 | 1353 | 1002 | 1.35× |
| unit-solve-32x1 | 5240 | 4950 | 1.06× |
| weighted-32x1 | 5298 | 4411 | 1.20× |
| pivot-32x1 | 1141 | 669 | 1.71× |
| gather-128x1 | 587 | 586 | 1.00× |
| factor-128x1 | 2311 | 1962 | 1.18× |
| solve-128x1 | 8358 | 7242 | 1.15× |
| unit-factor-128x1 | 2300 | 1943 | 1.18× |
| unit-solve-128x1 | 7492 | 6963 | 1.08× |
| weighted-128x1 | 8058 | 5973 | 1.35× |
| pivot-128x1 | 1878 | 1510 | 1.24× |
| gather-1024x1 | 377 | 380 | 0.99× |
| factor-1024x1 | 1107 | 1051 | 1.05× |
| solve-1024x1 | 2931 | 2891 | 1.01× |
| unit-factor-1024x1 | 1114 | 1057 | 1.05× |
| unit-solve-1024x1 | 3460 | 2888 | 1.20× |
| weighted-1024x1 | 3682 | 2187 | 1.68× |
| pivot-1024x1 | 970 | 841 | 1.15× |
| gather-32x2 | 365 | 339 | 1.08× |
| factor-32x2 | 2131 | 1848 | 1.15× |
| solve-32x2 | 6311 | 6032 | 1.05× |
| unit-factor-32x2 | 2135 | 1920 | 1.11× |
| unit-solve-32x2 | 6349 | 6178 | 1.03× |
| weighted-32x2 | 6176 | 5512 | 1.12× |
| pivot-32x2 | 1776 | 1615 | 1.10× |
| gather-128x2 | 477 | 480 | 0.99× |
| factor-128x2 | 1903 | 1790 | 1.06× |
| solve-128x2 | 4760 | 4747 | 1.00× |
| unit-factor-128x2 | 1834 | 1772 | 1.03× |
| unit-solve-128x2 | 4732 | 4734 | 1.00× |
| weighted-128x2 | 5346 | 4098 | 1.30× |
| pivot-128x2 | 1659 | 1455 | 1.14× |
| gather-129x2 | 484 | 482 | 1.00× |
| factor-129x2 | 2747 | 2639 | 1.04× |
| solve-129x2 | 6223 | 6084 | 1.02× |
| unit-factor-129x2 | 2759 | 2646 | 1.04× |
| unit-solve-129x2 | 6218 | 6094 | 1.02× |
| weighted-129x2 | 6841 | 5514 | 1.24× |
| pivot-129x2 | 2540 | 2442 | 1.04× |
| gather-1024x2 | 740 | 730 | 1.01× |
| factor-1024x2 | 3291 | 3256 | 1.01× |
| solve-1024x2 | 5702 | 5599 | 1.02× |
| unit-factor-1024x2 | 3271 | 3247 | 1.01× |
| unit-solve-1024x2 | 5658 | 5645 | 1.00× |
| weighted-1024x2 | 7517 | 4906 | 1.53× |
| pivot-1024x2 | 3037 | 3016 | 1.01× |
| gather-4096x2 | 732 | 721 | 1.02× |
| factor-4096x2 | 3176 | 3168 | 1.00× |
| solve-4096x2 | 5168 | 10357 | 0.50× |
| unit-factor-4096x2 | 3194 | 4343 | 0.74× |
| unit-solve-4096x2 | 5525 | 5150 | 1.07× |
| weighted-4096x2 | 8545 | 4422 | 1.93× |
| pivot-4096x2 | 2916 | 3069 | 0.95× |
| gather-1024x5 | 928 | 948 | 0.98× |
| factor-1024x5 | 18851 | 5409 | 3.49× |
| solve-1024x5 | 31301 | 12151 | 2.58× |
| unit-factor-1024x5 | 12584 | 5329 | 2.36× |
| unit-solve-1024x5 | 13058 | 7315 | 1.79× |
| weighted-1024x5 | 24374 | 6776 | 3.60× |
| pivot-1024x5 | 8066 | 18654 | 0.43× |
| gather-4097x9 | 1328 | 1324 | 1.00× |
| factor-4097x9 | 16538 | 19237 | 0.86× |
| solve-4097x9 | 20597 | 20481 | 1.01× |
| unit-factor-4097x9 | 9489 | 9987 | 0.95× |
| unit-solve-4097x9 | 26133 | 15846 | 1.65× |
| weighted-4097x9 | 22036 | 11924 | 1.85× |
| pivot-4097x9 | 9288 | 8580 | 1.08× |
| gather-2048x4 | 732 | 731 | 1.00× |
| factor-2048x4 | 3143 | 6940 | 0.45× |
| solve-2048x4 | 5177 | 18933 | 0.27× |
| unit-factor-2048x4 | 5223 | 4701 | 1.11× |
| unit-solve-2048x4 | 6004 | 4625 | 1.30× |
| weighted-2048x4 | 19305 | 4213 | 4.58× |
| pivot-2048x4 | 4314 | 2891 | 1.49× |
| gather-2048x8 | 779 | 741 | 1.05× |
| factor-2048x8 | 6421 | 3915 | 1.64× |
| solve-2048x8 | 8431 | 5381 | 1.57× |
| unit-factor-2048x8 | 4562 | 8145 | 0.56× |
| unit-solve-2048x8 | 5234 | 17612 | 0.30× |
| weighted-2048x8 | 7770 | 11569 | 0.67× |
| pivot-2048x8 | 5312 | 3699 | 1.44× |
| gather-2048x16 | 775 | 773 | 1.00× |
| factor-2048x16 | 8654 | 6666 | 1.30× |
| solve-2048x16 | 12481 | 9430 | 1.32× |
| unit-factor-2048x16 | 10187 | 8670 | 1.17× |
| unit-solve-2048x16 | 16029 | 21063 | 0.76× |
| weighted-2048x16 | 13474 | 15479 | 0.87× |
| pivot-2048x16 | 6437 | 6336 | 1.02× |
| gather-2048x24 | 574 | 574 | 1.00× |
| factor-2048x24 | 9682 | 9355 | 1.03× |
| solve-2048x24 | 24280 | 7330 | 3.31× |
| unit-factor-2048x24 | 7346 | 11012 | 0.67× |
| unit-solve-2048x24 | 7796 | 21142 | 0.37× |
| weighted-2048x24 | 13137 | 7747 | 1.70× |
| pivot-2048x24 | 6382 | 6829 | 0.93× |
| gather-2048x64 | 380 | 425 | 0.89× |
| factor-2048x64 | 7482 | 12019 | 0.62× |
| solve-2048x64 | 31839 | 10054 | 3.17× |
| unit-factor-2048x64 | 11337 | 13196 | 0.86× |
| unit-solve-2048x64 | 24909 | 13461 | 1.85× |
| weighted-2048x64 | 31611 | 7882 | 4.01× |
| pivot-2048x64 | 7540 | 10700 | 0.70× |
| gather-4096x8 | 789 | 788 | 1.00× |
| factor-4096x8 | 4394 | 11159 | 0.39× |
| solve-4096x8 | 5574 | 12738 | 0.44× |
| unit-factor-4096x8 | 4524 | 7188 | 0.63× |
| unit-solve-4096x8 | 12337 | 5766 | 2.14× |
| weighted-4096x8 | 9704 | 8366 | 1.16× |
| pivot-4096x8 | 4177 | 7630 | 0.55× |
| gather-4096x24 | 570 | 573 | 0.99× |
| factor-4096x24 | 20651 | 13753 | 1.50× |
| solve-4096x24 | 10596 | 10367 | 1.02× |
| unit-factor-4096x24 | 8096 | 6183 | 1.31× |
| unit-solve-4096x24 | 11342 | 23400 | 0.48× |
| weighted-4096x24 | 32924 | 7065 | 4.66× |
| pivot-4096x24 | 7734 | 8539 | 0.91× |
| gather-4096x64 | 765 | 766 | 1.00× |
| factor-4096x64 | 39434 | 44934 | 0.88× |
| solve-4096x64 | 40875 | 35464 | 1.15× |
| unit-factor-4096x64 | 30819 | 24645 | 1.25× |
| unit-solve-4096x64 | 52569 | 41912 | 1.25× |
| weighted-4096x64 | 45337 | 15477 | 2.93× |
| pivot-4096x64 | 49821 | 33360 | 1.49× |
| gather-6144x24 | 860 | 893 | 0.96× |
| factor-6144x24 | 22403 | 24563 | 0.91× |
| solve-6144x24 | 11467 | 16847 | 0.68× |
| unit-factor-6144x24 | 31606 | 14598 | 2.17× |
| unit-solve-6144x24 | 25271 | 44599 | 0.57× |
| weighted-6144x24 | 48857 | 11894 | 4.11× |
| pivot-6144x24 | 29859 | 21985 | 1.36× |
| gather-8192x32 | 752 | 765 | 0.98× |
| factor-8192x32 | 20398 | 13378 | 1.52× |
| solve-8192x32 | 12892 | 22715 | 0.57× |
| unit-factor-8192x32 | 17096 | 42388 | 0.40× |
| unit-solve-8192x32 | 37300 | 23758 | 1.57× |
| weighted-8192x32 | 41933 | 16717 | 2.51× |
| pivot-8192x32 | 13902 | 10417 | 1.33× |
| gather-8192x5 | 963 | 928 | 1.04× |
| factor-8192x5 | 6683 | 5533 | 1.21× |
| solve-8192x5 | 19139 | 7428 | 2.58× |
| unit-factor-8192x5 | 9965 | 5644 | 1.77× |
| unit-solve-8192x5 | 11303 | 11112 | 1.02× |
| weighted-8192x5 | 27601 | 11803 | 2.34× |
| pivot-8192x5 | 5382 | 5263 | 1.02× |
| gather-16384x16 | 761 | 755 | 1.01× |
| factor-16384x16 | 11811 | 7029 | 1.68× |
| solve-16384x16 | 32378 | 15958 | 2.03× |
| unit-factor-16384x16 | 6651 | 8860 | 0.75× |
| unit-solve-16384x16 | 7922 | 7901 | 1.00× |
| weighted-16384x16 | 18850 | 21517 | 0.88× |
| pivot-16384x16 | 7745 | 12586 | 0.62× |
| gather-2049x24 | 574 | 581 | 0.99× |
| factor-2049x24 | 15333 | 13970 | 1.10× |
| solve-2049x24 | 20579 | 7453 | 2.76× |
| unit-factor-2049x24 | 9066 | 6557 | 1.38× |
| unit-solve-2049x24 | 8902 | 10041 | 0.89× |
| weighted-2049x24 | 17881 | 21496 | 0.83× |
| pivot-2049x24 | 8202 | 6400 | 1.28× |

## Small two-column follow-up

Rebuilt 3ab511703a with the same probe as each candidate. The probe now reads coefficient views element by element in the same column-major order so both storage representations emit identical bytes. Each step uses 31 alternating pairs with selector `32x2`, 4,096 calls per batch. The separate `overhead` run compares 13 alternating batches with preallocated Faer. Times are median µs. Full unfiltered probe output also matched byte for byte.

| Change | Pivot | Factor | Solve | Weighted solve | Direct Faer / production pivot |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inline Householder blocks up to 2 × 2 | 1338 → 1193 | 1601 → 1457 | 4891 → 4723 | 4456 → 4237 | 947 / 1332 → 961 / 1195 |
| Defer scratch error string until failure | 1217 → 1088 | 1473 → 1339 | 4780 → 4662 | 4348 → 4170 | 967 / 1069 |
| Combined, 3ab511703a → f1c466de89 | 1410 → 1115 | 1684 → 1393 | 5147 → 4840 | 4708 → 4331 | 998 / 1113 |

The combined run saved 21% of pivot time, 17% of factor time and 6–8% of solve time. Gather stayed flat (319 → 320 µs). Relative to preallocated Faer, the 32 × 2 overhead fell from 41% to 11–12%, about 25–28 ns per call remaining. At 128 × 2 the repeat measured 1179 / 1225 µs (4%). Production still checks scratch capacity and alignment and returns owned factors. These timings do not isolate the cost of each remaining operation. Forced inlining, a dedicated two-column setup branch and splitting scratch replacement from the capacity check each changed pivot time by at most 2% in separate paired runs and were dropped.

The two-column arithmetic, pivot decisions and scratch admission are unchanged. Both production commits matched all unfiltered probe bytes against the baseline, including 4,500 extra inputs. The focused backend test binary passed 42 tests with one existing performance test ignored. The new direct comparison checks raw factors, coefficient blocks and both permutations for signed-zero identity, dependent and pivot-swapping inputs on either side of the block-size transition.
