# Bootstrap least-squares solver

The bounded [probe](bootstrap_solver/probe.rs) isolates the zero-ridge weighted Gaussian refit backend from design assembly and statistical calibration. Each call starts from a materialized square-root-weighted, column-major design and response. Columns include the intercept. The reference is a5ab2fbb8e on arm64 macOS. Elapsed microseconds are medians of seven alternating pairs (31 for step 2 and 21 for the step 3 RHS repeat). Each stage compares against its predecessor. Larger ratios indicate faster execution.

## Combined result through f3fd7302f7

Across 31 alternating pairs, solving for coefficients and the residual sum of squares (RSS) was 1.09–1.26× faster. Complete unpenalized Gaussian refits improved 1.09–1.21×. These include constructing the design, solving and reporting the noise scale. They exclude resampling and attribution. On the 1,024-row, four-parent fixture, a batch of 32 refits fell from 1,396 to 1,157 µs.

The `solve` rows name dimensions including the intercept. The `bootstrap` rows use 128, 1,024 and 4,097 observations with 1, 4 and 8 parents. The separate `design-bootstrap` and `rss-bootstrap` rows are controls from the [refit harness](assurance_cost/refit.rs). The latter measures the model's data-only RSS used for ridge fits. The zero-ridge path uses the backend RSS measured below.

| Batch | Before µs | After µs | Ratio |
| --- | ---: | ---: | ---: |
| solve-128x2 | 5810 | 5221 | 1.11× |
| solve-1024x2 | 7483 | 6122 | 1.22× |
| solve-4096x2 | 7073 | 5605 | 1.26× |
| solve-1024x5 | 9444 | 8070 | 1.17× |
| solve-4097x9 | 13519 | 12409 | 1.09× |
| solve-2048x24 | 9141 | 7988 | 1.14× |
| bootstrap-128 | 898 | 755 | 1.19× |
| design-bootstrap-128 | 750 | 708 | 1.06× |
| rss-bootstrap-128 | 588 | 539 | 1.09× |
| bootstrap-1024 | 1396 | 1157 | 1.21× |
| design-bootstrap-1024 | 1276 | 1248 | 1.02× |
| rss-bootstrap-1024 | 645 | 680 | 0.95× |
| bootstrap-4097 | 2205 | 2016 | 1.09× |
| design-bootstrap-4097 | 1930 | 2109 | 0.92× |
| rss-bootstrap-4097 | 1059 | 1051 | 1.01× |

## What changed

1. Form eight independent predictions together. Each uses the original column order and cancellation threshold. Compensated recovery remains per row, and squared residuals enter the total in input order. The final partial block uses the scalar implementation.
2. Take the unsigned maximum of absolute binary64 encodings per design column. After removing the sign bit, every nonfinite encoding exceeds every finite magnitude. One scan computes the exact scale and detects invalid columns. Zero columns still use scale one.
3. Validate response finiteness across adjacent entries and copy the response directly when the scaling factor is exactly one. Extreme responses retain power-of-two scaling and iterative refinement.

The QR implementation, pivoting, numerical rank policy and admission accounting are unchanged. Filling a zero-initialized QR matrix column by column was 1–5% slower in a 31-pair factorization repeat. Testing cancellation once per block gave no consistent full-solve gain. Both experiments were dropped.

## Checks and reproduction

All 1,721 solver output records matched the initial implementation byte for byte. Successful outputs encode every coefficient and RSS via `to_bits()`. Errors include the rank when refused. Each timed fixture also compares the compact result against the full least-squares fit. Additional inputs cover 1–35 rows and 1–10 columns, underdetermined and duplicate-column designs, nearly exact responses, extreme scales and NaNs. The full refit comparison includes intercepts, coefficient arrays, noise scales, designs and targets. Targeted unit tests exercise compensation through block boundaries and nonfinite design and response entries at every lane.

Run from the root with the same compatible release dependencies in target/release and target/release/deps. The [builder](bootstrap_solver/build.py) compiles the stats crate with the selected backend source and injects probes for private phases. It uses rustc 1.97.1, optimization and thin LTO. Both sides use the same outer refit and dependency artifacts. No assurance tests are invoked.

```sh
set -e
out=$(mktemp -d)
b=benchmarks/performance
python3 "$b/bootstrap_solver/build.py" a5ab2fbb8e "$out/before"
python3 "$b/bootstrap_solver/build.py" f3fd7302f7 "$out/after"
for selector in solve- bootstrap-; do
    python3 "$b/pair_resampling.py" "$out/before" "$out/after" "$selector" 31
done
python3 "$b/pair_resampling.py" "$out/before" "$out/after" '' 7
```

## Component comparison

This separate seven-pair run times overlapping phases. The coefficients row includes factorization and the RHS solve. The scales row measures the standalone scaling helper as a control, while the optimized validation scan is inside the coefficients row. QR includes gathering the matrix and reuses scratch. RHS uses an already factored matrix. RSS measures the compact solver's residual computation. Measurements on the shared machine vary with scheduling. In particular the 4,097 × 9 coefficient-only row slowed in this run. Use the longer paired solve measurements for the complete operation.

Factorization remains the largest measured cost on wider designs. At 2,048 × 24 it took 6,505 µs against 7,330 µs for the whole solve in this run. These phase timings do not establish a hardware limit.

| Batch | Before µs | After µs | Ratio |
| --- | ---: | ---: | ---: |
| solve-128x2 | 5985 | 4826 | 1.24× |
| coefficients-128x2 | 4419 | 4148 | 1.07× |
| scales-128x2 | 107 | 107 | 1.00× |
| qr-128x2 | 1856 | 1846 | 1.01× |
| rhs-128x2 | 653 | 667 | 0.98× |
| rss-128x2 | 1002 | 496 | 2.02× |
| solve-1024x2 | 7681 | 5988 | 1.28× |
| coefficients-1024x2 | 5544 | 4742 | 1.17× |
| scales-1024x2 | 224 | 224 | 1.00× |
| qr-1024x2 | 3522 | 3549 | 0.99× |
| rhs-1024x2 | 764 | 775 | 0.99× |
| rss-1024x2 | 2149 | 944 | 2.28× |
| solve-4096x2 | 6610 | 5140 | 1.29× |
| coefficients-4096x2 | 4762 | 4377 | 1.09× |
| scales-4096x2 | 203 | 221 | 0.92× |
| qr-4096x2 | 3193 | 3453 | 0.92× |
| rhs-4096x2 | 625 | 643 | 0.97× |
| rss-4096x2 | 2025 | 1026 | 1.97× |
| solve-1024x5 | 8844 | 8411 | 1.05× |
| coefficients-1024x5 | 7397 | 6670 | 1.11× |
| scales-1024x5 | 260 | 254 | 1.02× |
| qr-1024x5 | 5812 | 5327 | 1.09× |
| rhs-1024x5 | 743 | 704 | 1.06× |
| rss-1024x5 | 1542 | 669 | 2.30× |
| solve-4097x9 | 13734 | 11480 | 1.20× |
| coefficients-4097x9 | 11464 | 12536 | 0.91× |
| scales-4097x9 | 341 | 342 | 1.00× |
| qr-4097x9 | 9680 | 8961 | 1.08× |
| rhs-4097x9 | 971 | 886 | 1.10× |
| rss-4097x9 | 1712 | 720 | 2.38× |
| solve-2048x24 | 8760 | 7330 | 1.20× |
| coefficients-2048x24 | 7453 | 7032 | 1.06× |
| scales-2048x24 | 151 | 150 | 1.01× |
| qr-2048x24 | 7160 | 6505 | 1.10× |
| rhs-2048x24 | 368 | 360 | 1.02× |
| rss-2048x24 | 1233 | 284 | 4.34× |

## Incremental measurements

| Batch | Before µs | After µs | Ratio |
| --- | ---: | ---: | ---: |
| **1. batch bootstrap residual predictions with ordered compensation and RSS** | | | |
| solve-128x2 | 7072 | 5437 | 1.30× |
| solve-1024x2 | 8731 | 6552 | 1.33× |
| solve-4096x2 | 7168 | 6763 | 1.06× |
| solve-1024x5 | 9983 | 9396 | 1.06× |
| solve-4097x9 | 13386 | 13845 | 0.97× |
| solve-2048x24 | 9138 | 8311 | 1.10× |
| rss-128x2 | 1043 | 507 | 2.06× |
| rss-1024x2 | 2072 | 978 | 2.12× |
| rss-4096x2 | 2343 | 947 | 2.47× |
| rss-1024x5 | 1534 | 674 | 2.28× |
| rss-4097x9 | 1762 | 776 | 2.27× |
| rss-2048x24 | 1177 | 287 | 4.10× |
| **2. validate finite QR columns through their maximum magnitude bits** | | | |
| solve-128x2 | 5515 | 4954 | 1.11× |
| solve-1024x2 | 6560 | 6386 | 1.03× |
| solve-4096x2 | 6163 | 5576 | 1.11× |
| solve-1024x5 | 7872 | 8012 | 0.98× |
| solve-4097x9 | 12284 | 11582 | 1.06× |
| solve-2048x24 | 7852 | 7942 | 0.99× |
| **3. stream finite response checks and copy unscaled QR responses** | | | |
| solve-128x2 | 5192 | 5431 | 0.96× |
| solve-1024x2 | 6335 | 6153 | 1.03× |
| solve-4096x2 | 5817 | 5603 | 1.04× |
| solve-1024x5 | 7987 | 7915 | 1.01× |
| solve-4097x9 | 12275 | 11956 | 1.03× |
| solve-2048x24 | 7951 | 7990 | 1.00× |
| rhs-128x2 | 722 | 679 | 1.06× |
| rhs-1024x2 | 815 | 773 | 1.05× |
| rhs-4096x2 | 672 | 612 | 1.10× |
| rhs-1024x5 | 783 | 705 | 1.11× |
| rhs-4097x9 | 971 | 884 | 1.10× |
| rhs-2048x24 | 361 | 342 | 1.06× |
