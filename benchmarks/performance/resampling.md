# Non-Bayesian kernel comparisons

Starting revision 31b3fcc0bc. The survival workload extends [native scaling](native-scaling-results.md) at 512 subjects per arm, 299 interval draws and 399 band draws. Dense varies exit times, late adds delayed entry, and fixed and wide use subject-specific censoring on 5 and 65 grid points. The distance probe compares direct and prepared dependence scores. Each row gives median wall microseconds from five alternating pairs on this Mac, including estimator allocations. Local load varies, so use the final comparison for cumulative effects. Stage tables show selected affected paths. Every pair compares all returned floats as integer bit patterns and all support fields. These fixtures cannot establish equivalence for every possible input.

Build each revision with the same probe from this directory, running from the repository root. For quick stage checks we compiled the two stats source modules directly with the unchanged quantile and core dependencies. For the integrated comparison use the library build below. Pass an empty selector for all cases.

```sh
cargo build --release -p antecedent-stats
rustc --edition 2024 -O -C lto=thin benchmarks/performance/resampling.rs -L dependency=target/release/deps --extern antecedent_stats=target/release/libantecedent_stats.rlib -o /tmp/candidate
python3 benchmarks/performance/pair_resampling.py /tmp/baseline /tmp/candidate '' 5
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
