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

## Process CPU time

Concurrent load caused substantial variation in wall time. The following
comparisons use the same release settings with the driver's optional
`cpu` argument after the output path on macOS. Each batch uses at least
15 ms of process CPU time, sampled every four calls. The reference library
was built from the starting kernel sources with rustc -O, one codegen
unit, embedded bitcode and the same release antecedent-core dependency.
Use the final driver in both builds. CPU time still includes cache contention
and frequency changes. Ratios near one are inconclusive.

Scatter updates reuse the matrix and reset the mean before each update.
The first call's matrix is compared in full. At 193 and 257 dimensions
the tiled prototype was 8% slower. The shipped path keeps simple loops
except for widths of at least 256 with a whole KiB row stride.
Counts uses N² observations and 16 levels per axis. Scalar pairs fills N²
distances. The input setup and output file writes are outside timing.

| Operation | N | Before CPU ns | After CPU ns |
| --- | ---: | ---: | ---: |
| scatter | 256 | 54778 | 37445 |
| scatter | 384 | 113683 | 91284 |
| scatter | 511 | 141222 | 139574 |
| scatter | 512 | 634583 | 172920 |
| scatter | 768 | 508343 | 348795 |
| scalar-pairs | 32 | 533 | 261 |
| scalar-pairs | 129 | 7429 | 2896 |
| scalar-pairs | 256 | 58777 | 9194 |
| scalar-pairs | 511 | 130655 | 43477 |
| scalar-pairs | 512 | 558678 | 41725 |
| counts | 32 | 3509 | 3176 |
| counts | 128 | 52381 | 46881 |
| counts | 256 | 217375 | 188625 |
| counts | 512 | 812150 | 784300 |
| counts | 1024 | 3486125 | 2980250 |
| diffuse | 32 | 1482 | 1024 |
| diffuse | 128 | 22024 | 14803 |
| diffuse | 256 | 88831 | 58773 |
| diffuse | 512 | 369840 | 231808 |
| rank | 96 | 276625 | 184357 |
| rank | 128 | 543781 | 334187 |
| rank | 256 | 2568750 | 1438750 |
| rank | 384 | 6440250 | 3470500 |
| rank | 512 | 12280250 | 7260500 |
