# Ordered kernel sweep

Starting point `d3e5a66c28`, Apple arm64, rustc 1.97.1. Each row compares
the starting executable with the build at that change. Times are median
nanoseconds per call across seven batches of at least 15 ms, baseline first.
These are warm single-process kernel measurements, not application speedups
or evidence that hardware limits have been reached. Every row passed
`cmp` on the entire first output buffer, including signed zeros.

Build in each checkout with the same [driver](kernel_sweep.rs).

```sh
cargo build --release -p antecedent-kernels
rustc --edition 2024 -O -C lto=thin benchmarks/performance/kernel_sweep.rs \
  --extern antecedent_kernels=target/release/libantecedent_kernels.rlib \
  -L dependency=target/release/deps -o /tmp/sweep
/tmp/sweep inv 129 /tmp/output.bits
```

N is matrix width, design width for gram (4096 observations), or side
length of a flattened N² rank sample. Factors use the lower triangle
of a diagonally dominant fixture. Scratch is reused where the API allows.

| Operation | N | Before ns | After ns |
| --- | ---: | ---: | ---: |
| inv | 8 | 1857 | 387 |
| inv | 32 | 49342 | 10314 |
| inv | 129 | 7968729 | 604471 |
| inv | 256 | 58378125 | 14458375 |
| gram | 2 | 26170 | 26092 |
| gram | 8 | 269069 | 176116 |
| gram | 33 | 4256656 | 1997244 |
| gram | 64 | 11678020 | 7799417 |
| gram (four dots) | 8 | 250329 | 128938 |
| gram (four dots) | 33 | 3318341 | 1050677 |
| gram (four dots) | 64 | 12376708 | 3402158 |
| gram (vs e692522960) | 8 | 163247 | 125244 |
| gram (vs e692522960) | 33 | 1978796 | 1382316 |
| gram (vs e692522960) | 64 | 6721583 | 3610158 |
| spd | 32 | 5958 | 6591 |
| spd | 64 | 41611 | 64022 |
| spd (repeat) | 64 | 44029 | 31169 |
| spd (repeat) | 64 | 42420 | 30676 |
| spd (repeat) | 64 | 42726 | 33142 |
| spd | 129 | 625830 | 179662 |
| spd | 256 | 10682354 | 2819442 |
| psd | 32 | 6558 | 7409 |
| psd | 64 | 43820 | 39181 |
| psd | 129 | 442435 | 179975 |
| psd | 256 | 5690430 | 3519854 |
| fwd | 32 | 472 | 298 |
| fwd | 64 | 2012 | 875 |
| fwd | 129 | 9502 | 3201 |
| fwd | 256 | 36642 | 11486 |
| fwd | 511 | 403833 | 158435 |
| solve | 8 | 2716 | 2092 |
| solve | 32 | 56573 | 36632 |
| solve | 99 | 1486166 | 872335 |
| square | 8 | 2644 | 2463 |
| square | 32 | 130602 | 127283 |
| square | 99 | 2962951 | 2410898 |
| square (row RHS) | 32 | 144967 | 117052 |
| square (row RHS) | 99 | 3968864 | 2877244 |
| square (row RHS) | 192 | 79509792 | 40384417 |
| square (vs a3de2a4431) | 32 | 99869 | 83861 |
| square (vs a3de2a4431) | 99 | 2525812 | 2431059 |
| square (vs a3de2a4431) | 192 | 18480458 | 15907166 |
