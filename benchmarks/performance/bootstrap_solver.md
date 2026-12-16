# Bootstrap least-squares solver

The bounded [probe](bootstrap_solver/probe.rs) isolates the zero-ridge weighted Gaussian refit backend from design assembly and statistical calibration. Each call starts from a materialized square-root-weighted, column-major design and response. Columns include the intercept. The reference is a5ab2fbb8e on arm64 macOS. Elapsed microseconds are medians of seven alternating pairs (31 for step 2 under heavy concurrent load). Each stage compares against its predecessor. Larger ratios indicate faster execution.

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
