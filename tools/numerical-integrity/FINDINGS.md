# Prioritized numerical fixes

Each item has an independently calculable expected result and a standalone replay. The order favors failures that can affect otherwise ordinary data after a change of origin or that can silently corrupt a reusable accumulator.

| Order | Fix item | Observed result and expected result | Acceptance |
| --- | --- | --- | --- |
| 1 | Shifted CUSUM in [divergence.rs](../../crates/antecedent-stats/src/divergence.rs) | A change of origin made the four-value case return `0` instead of `0.75`. The shifted integer sweep mismatched 293 of 320 exact answers. The unshifted sweep passed. | Preserve shift invariance on the exact sweep, interior-prefix selection, and the zero result for constant inputs. |
| 2 | Streaming Welford at the binary64 range limits in [welford.rs](../../crates/antecedent-kernels/src/welford.rs) | A first observation of `2^1023` with weight 2 produces `NaN` scatter. A subsequent adjacent observation with weight `2^-1000` reports zero sample variance instead of `2^942`. Two opposite unit-weight observations at magnitude `2^1023` produce an infinite mean instead of zero. | Initialize zero scatter for a finite first observation. Preserve the representable weighted variance and the exact mean for both opposite-value orders. The opposite-value scatter is positive infinity. |
| 3 | Beta moments in [conjugate_moment_match.rs](../../crates/antecedent-prob/src/conjugate_moment_match.rs) | Balanced shapes `2^600` and `2^-600` yield `NaN` variance instead of `2^-603` and `1/4`, respectively. Balanced shapes `2^1023` yield mean zero instead of `1/2`. | Preserve the finite or subnormal results across shape-product overflow and underflow and shape-sum overflow. Keep the ordinary Beta(2,2) outputs bit-identical. |
| 4 | Extreme Student-t survival probability in [special.rs](../../crates/antecedent-stats/src/special.rs) | At one degree of freedom and `t = 1e163`, the beta argument underflows and the survival probability returns zero. The Cauchy identity gives approximately `3.1830988618379072e-164`. | Preserve representable tails when the intermediate beta argument rounds to zero. Exercise multiple positive degrees of freedom before choosing the repair. |

## Replays

Run a single row from the repository root with its package and case filter.

| Item | Command |
| --- | --- |
| CUSUM | `python3 tools/numerical-integrity/run.py -p antecedent-stats --case '*cusum*'` |
| Welford | `python3 tools/numerical-integrity/run.py -p antecedent-kernels --case '*welford*'` |
| Beta moments | `python3 tools/numerical-integrity/run.py -p antecedent-prob --case '*beta*'` |
| Student-t | `python3 tools/numerical-integrity/run.py -p antecedent-stats --case '*student_t*'` |

The native x86-64 NSan run reproduced the CUSUM and Student-t failures and suggested the wider Welford range checks. The adjacent-value Welford case itself passed. The sample standard deviation and gamma warnings occurred in range-recovery guards, and their exact output checks passed. The rank-deficient, ridge, and ordinary faer cases passed their output checks, and all 22 faer boundary checks passed. Compiler crashes and instrumentation exclusions remain coverage gaps. A failing independent output check is the entry criterion for this fix list.
