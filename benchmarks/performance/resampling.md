# Non-Bayesian kernel comparisons

Starting revision 31b3fcc0bc. The survival workload extends [native scaling](native-scaling-results.md) at 512 subjects per arm, 299 interval draws and 399 band draws. Dense varies exit times, late adds delayed entry, and fixed and wide use subject-specific censoring on 5 and 65 grid points. The distance probe compares direct and prepared dependence scores. Rows show median wall microseconds including estimator allocations on the local Mac. We alternated order over five pairs, increasing to 15 for stage 12 after a noisy five-pair run (one CIF band ratio was 0.85×). Local load varies, so use the final comparison for cumulative effects. Stage tables show selected affected paths. Every pair compares all returned floats as integer bit patterns and all support fields. These fixtures cannot establish equivalence for every possible input.

Build each revision with the same probe from this directory, running from the repository root. For quick stage checks we compiled the two stats source modules directly with the unchanged quantile and core dependencies. For the integrated comparison use the library build below. Pass an empty selector for all cases.

```sh
cargo build --release -p antecedent-stats
rustc --edition 2024 -O -C lto=thin benchmarks/performance/resampling.rs -L dependency=target/release/deps --extern antecedent_stats=target/release/libantecedent_stats.rlib -o /tmp/candidate
python3 benchmarks/performance/pair_resampling.py /tmp/baseline /tmp/candidate '' 5
```

## Final library comparison

The final build (1f59b83ec9) matched the original release library on every output field in all 36 cases. The following table compares five paired runs with concurrent local builds. Treat single-digit microsecond results as parity checks because of timer resolution. The ratios describe native calls, excluding data preparation by the language bindings and report generation. They do not measure a hardware ceiling. Stages overlap, particularly for delayed entry, so their ratios cannot be multiplied.

| Workload | Original µs | Final µs | Ratio |
| --- | ---: | ---: | ---: |
| conditional-9-rmst | 9069 | 2212 | 4.10× |
| conditional-9-cif | 8933 | 2166 | 4.12× |
| conditional-257-rmst | 200687 | 7529 | 26.66× |
| conditional-257-cif | 188488 | 7562 | 24.93× |
| ordinary-rmst-interval | 6119 | 2794 | 2.19× |
| ordinary-rmst-band | 9563 | 3566 | 2.68× |
| ordinary-cif-interval | 12949 | 2466 | 5.25× |
| ordinary-cif-band | 12262 | 3292 | 3.72× |
| dense-rmst-interval | 12214 | 3031 | 4.03× |
| dense-rmst-band | 17797 | 4297 | 4.14× |
| dense-cif-interval | 19652 | 3065 | 6.41× |
| dense-cif-band | 20821 | 4142 | 5.03× |
| late-rmst-interval | 12324 | 2947 | 4.18× |
| late-rmst-band | 134514 | 4042 | 33.28× |
| late-cif-interval | 13792 | 2879 | 4.79× |
| late-cif-band | 120622 | 3979 | 30.31× |
| fixed-rmst-interval | 21051 | 4118 | 5.11× |
| fixed-rmst-band | 32462 | 5419 | 5.99× |
| fixed-cif-interval | 22335 | 4342 | 5.14× |
| fixed-cif-band | 33603 | 6295 | 5.34× |
| wide-rmst-interval | 149690 | 24804 | 6.03× |
| wide-rmst-band | 265281 | 38561 | 6.88× |
| wide-cif-interval | 187447 | 28761 | 6.52× |
| wide-cif-band | 246648 | 40282 | 6.12× |
| dcor-31-false | 13 | 4 | 3.25× |
| dcor-31-false-prepared | 6 | 1 | 6.00× |
| dcor-31-true | 9 | 8 | 1.12× |
| dcor-31-true-prepared | 4 | 1 | 4.00× |
| dcor-4096-false | 1502 | 509 | 2.95× |
| dcor-4096-false-prepared | 974 | 309 | 3.15× |
| dcor-4096-true | 1304 | 453 | 2.88× |
| dcor-4096-true-prepared | 819 | 280 | 2.92× |
| dcor-65536-false | 46032 | 17503 | 2.63× |
| dcor-65536-false-prepared | 33561 | 9297 | 3.61× |
| dcor-65536-true | 47913 | 12675 | 3.78× |
| dcor-65536-true-prepared | 32266 | 6371 | 5.06× |

## Scope and numerical checks

- The conditional workload uses 1,024 subjects split across eight cells, delayed entry, a fitted censoring curve per cell and 399 whole-grid refits. Grid labels 9 and 257 denote horizons. Only observed knots enter the sweep. The baseline did a full cell scan per knot. The new implementation bins starts and exits, then visits the grid in order. Both implementations refit the censoring distribution on every draw.
- Unweighted draws tabulate integer counts and integrate RMST only at each arm’s sampled events. Pointwise draws may lose coverage between events. Bands require coverage across the original grid. The unit test `count_draws_match_reconstructed_subjects` compares 1,024 draws with explicitly reconstructed subjects, including RNG state, rejected draws, RMST, final contrasts and suprema.
- Fixed censoring keeps a transposed grid of reciprocals in place of the old sampled grid and gathers by subject. It preserves the order of every nonzero summand. Time-zero exits on unweighted inputs and malformed pointwise source data retain the general estimator path.
- In the distance labels, true denotes tied left inputs. The prepared case keeps a rank vector for the fixed right series. The GPDC null probe holds the left residual fixed and recomputes the right series after each shuffle, including centering. Its timer covers preparation, scoring and shuffling, excluding GP regression and p-value calculation. The comparison checks all 100 score bit patterns per size.
- [Additional parity cases](resampling_parity.rs) compare 1,024 interval calls across unequal arms, rare causes, delayed entry, fixed censoring, invalid inputs and signed zero. They also compare 768 direct and prepared distance scores, including extreme scales. Save stdout from both builds and compare with `cmp`. The two source-module builds produced identical files, including error messages. These checks cover measured inputs, with no change to compiler floating-point settings.

To reproduce the parity run use the release command above with `resampling_parity.rs`. To reproduce the isolated permutation step, copy [distance_null.rs](distance_null.rs) and each revision’s `crates/antecedent-stats/src/dcor.rs` to a temporary directory and run the following there. The change between b62f83e39b and 00e2cce7a1 includes reuse of the variance and cross-term row sums.

```sh
rustc --edition 2024 -O distance_null.rs -o /tmp/null-before
# Replace dcor.rs with the second revision before compiling again.
rustc --edition 2024 -O --cfg prepared distance_null.rs -o /tmp/null-after
# From the repository root
python3 benchmarks/performance/pair_resampling.py /tmp/null-before /tmp/null-after '' 5
```

## Incremental measurements

| Workload | Before µs | After µs | Ratio |
| --- | ---: | ---: | ---: |
| **1. reuse at-risk witnesses across delayed-entry band grids** | | | |
| late-rmst-band | 98219 | 19586 | 5.01× |
| late-cif-band | 108284 | 21204 | 5.11× |
| **2. validate fixed censoring grids once per bootstrap** | | | |
| wide-rmst-interval | 133772 | 85322 | 1.57× |
| wide-rmst-band | 173543 | 107253 | 1.62× |
| wide-cif-interval | 125887 | 76890 | 1.64× |
| wide-cif-band | 190803 | 139081 | 1.37× |
| **3. index time-major censoring weights in draw order** | | | |
| wide-rmst-interval | 79087 | 71713 | 1.10× |
| wide-rmst-band | 167405 | 96345 | 1.74× |
| wide-cif-interval | 212395 | 79381 | 2.68× |
| wide-cif-band | 276674 | 106009 | 2.61× |
| **4. accumulate weighted risk sets without materializing row lists** | | | |
| wide-rmst-interval | 76541 | 51886 | 1.48× |
| wide-rmst-band | 100243 | 71624 | 1.40× |
| wide-cif-interval | 76281 | 57718 | 1.32× |
| wide-cif-band | 99828 | 71978 | 1.39× |
| **5. tabulate resampled exits on the observed event grid** | | | |
| dense-rmst-interval | 9553 | 2859 | 3.34× |
| dense-rmst-band | 13764 | 3793 | 3.63× |
| dense-cif-interval | 10525 | 2758 | 3.82× |
| dense-cif-band | 14707 | 3694 | 3.98× |
| ordinary-rmst-interval | 8080 | 2385 | 3.39× |
| ordinary-rmst-band | 13643 | 4407 | 3.10× |
| ordinary-cif-interval | 6634 | 2376 | 2.79× |
| ordinary-cif-band | 8614 | 3944 | 2.18× |
| **6. sweep delayed entries with exact per-grid counts** | | | |
| late-rmst-interval | 13462 | 3309 | 4.07× |
| late-rmst-band | 17014 | 4341 | 3.92× |
| late-cif-interval | 16437 | 3583 | 4.59× |
| late-cif-band | 18655 | 3801 | 4.91× |
| **7. derive distance ranks from existing sorted indices** | | | |
| dcor-4096-false | 1367 | 508 | 2.69× |
| dcor-4096-false-prepared | 874 | 304 | 2.88× |
| dcor-4096-true | 1284 | 452 | 2.84× |
| dcor-4096-true-prepared | 753 | 264 | 2.85× |
| dcor-65536-false | 43386 | 11489 | 3.78× |
| dcor-65536-false-prepared | 30705 | 7352 | 4.18× |
| dcor-65536-true | 46893 | 12201 | 3.84× |
| dcor-65536-true-prepared | 30003 | 7540 | 3.98× |
| **8. prepare the fixed GPDC residual across permutations** | | | |
| null-1024 | 12241 | 7909 | 1.55× |
| null-8192 | 113552 | 72405 | 1.57× |
| **9. sweep conditional censoring strata once per refit** | | | |
| conditional-9-rmst | 8798 | 1966 | 4.48× |
| conditional-9-cif | 8108 | 1841 | 4.40× |
| conditional-257-rmst | 414404 | 8162 | 50.77× |
| conditional-257-cif | 562646 | 6171 | 91.18× |
| **10. encode fixed risk membership in the bootstrap weights** | | | |
| wide-rmst-interval | 52029 | 30109 | 1.73× |
| wide-rmst-band | 76733 | 41307 | 1.86× |
| wide-cif-interval | 79487 | 28883 | 2.75× |
| wide-cif-band | 185184 | 40053 | 4.62× |
| **11. bucket weighted events in draw order without sorting** | | | |
| fixed-rmst-interval | 10193 | 5903 | 1.73× |
| fixed-rmst-band | 8785 | 7427 | 1.18× |
| fixed-cif-interval | 7522 | 5334 | 1.41× |
| fixed-cif-band | 12182 | 7142 | 1.71× |
| **12. reuse stratified arm layouts across subject draws** | | | |
| fixed-rmst-interval | 5132 | 3836 | 1.34× |
| fixed-rmst-band | 6597 | 5187 | 1.27× |
| fixed-cif-interval | 5232 | 4328 | 1.21× |
| fixed-cif-band | 7206 | 5818 | 1.24× |

## Verification scope

The optimized stats library built successfully. All nine survival and distance-correlation unit tests passed in a focused Rust test harness linked to release dependencies, including the exact rational offset oracle and the draw comparison. The final library also matched the original source-module parity file byte for byte. Clippy completed with one unrelated warning in stacking.rs. The full stats suite was waiting on another build’s Cargo lock at reporting time. No full-suite pass is claimed.
