//! Shared permutation machinery for the CI family: block permutations, query-keyed RNG
//! streams, and the residual block null used by every partial-correlation variant.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CausalRng, KernelPolicy};
use antecedent_kernels::{shuffle, unbiased_index};

use super::residualize::{weighted_pearson_against_fixed, weighted_pearson_fixed_side};
use crate::error::StatsError;

/// Relative slack when comparing a permuted statistic to the observed one: two arrangements
/// with the same mathematical `|r|` differ in the last bits, and an exact `>=` would count
/// one of them and drop the other.
const TIE_REL_TOL: f64 = 1e-12;

/// A stable 64-bit key for one CI query, independent of its position in a batch.
///
/// The conditioning set is an unordered set, so it is sorted before hashing; `x` and `y` are
/// hashed in the given order because the null permutes one of them. Two calls with the same
/// data, seed and query therefore draw the same permutations wherever the query sits in a
/// batch.
pub(crate) fn query_stream_salt(x: &[usize], y: &[usize], z: &[usize]) -> u64 {
    let mut h = antecedent_core::Fnv1a64::new();
    let mut mix = |v: u64| {
        h.fold(v);
    };
    for part in [x, y] {
        mix(part.len() as u64);
        for &c in part {
            mix(c as u64);
        }
    }
    let mut zs = z.to_vec();
    zs.sort_unstable();
    mix(zs.len() as u64);
    for c in zs {
        mix(c as u64);
    }
    h.finish()
}

/// Shuffle the indices of contiguous blocks and return their effective width.
pub(crate) fn shuffled_block_order(
    n: usize,
    block_size: usize,
    rng: &mut CausalRng,
    order: &mut Vec<usize>,
) -> usize {
    let width = block_size.max(1).min(n.max(1));
    order.clear();
    order.extend(0..n.div_ceil(width));
    shuffle(rng, order);
    width
}

/// Copy full runs in shuffled order. The final source block may be shorter.
pub(crate) fn copy_shuffled_blocks<T: Copy>(
    source: &[T],
    target: &mut [T],
    width: usize,
    order: &[usize],
) {
    if width == 1 {
        for (dst, &src) in target.iter_mut().zip(order) {
            *dst = source[src];
        }
        return;
    }
    let mut remaining = target;
    for &block in order {
        let start = block * width;
        let len = width.min(source.len() - start);
        let (run, rest) = remaining.split_at_mut(len);
        run.copy_from_slice(&source[start..start + len]);
        remaining = rest;
    }
}

/// Reusable buffers for permuting a column replicate after replicate.
#[derive(Debug)]
pub(crate) struct PermutationScratch<T> {
    order: Vec<usize>,
    snapshot: Vec<T>,
}

impl<T> Default for PermutationScratch<T> {
    fn default() -> Self {
        Self { order: Vec::new(), snapshot: Vec::new() }
    }
}

/// Permute `y` in place by contiguous blocks, retaining row order within each block.
pub(crate) fn block_permute_contiguous<T: Copy>(
    y: &mut [T],
    block_size: usize,
    rng: &mut CausalRng,
    scratch: &mut PermutationScratch<T>,
) {
    let width = shuffled_block_order(y.len(), block_size, rng, &mut scratch.order);
    scratch.snapshot.clear();
    scratch.snapshot.extend_from_slice(y);
    copy_shuffled_blocks(&scratch.snapshot, y, width, &scratch.order);
}

/// Whether a permuted discrete-table statistic reaches the observed one.
///
/// Two count tables that differ only by relabeling or transposition have the same statistic as a
/// real number but sum their terms in a different order, so the floating-point values can differ
/// in the last bits. Counted strictly, the permutations that tie the observed table (often a large
/// share of a small table's null) fall below it at random and the p-value is too small. A relative
/// slack of `1e-12` is far above summation rounding and far below the gap between the statistics
/// of genuinely different tables at any realistic sample size.
#[must_use]
pub(crate) fn null_reaches_observed(null: f64, observed: f64) -> bool {
    null >= observed - 1e-12 * observed.abs().max(1.0)
}

/// Add-one permutation p-value `(1 + #{null ≥ observed}) / (1 + replicates)`.
pub(crate) fn add_one_pvalue(exceedances: u32, replicates: usize) -> f64 {
    (1.0 + f64::from(exceedances)) / (1.0 + replicates as f64)
}

/// The shared permutation-null loop of the discrete and nonparametric CI tests: permute `y`
/// `replicates` times and count how many permuted statistics reach the observed one.
///
/// With `block_size > 1` each replicate is a contiguous block permutation of the whole column;
/// otherwise `y` is Fisher–Yates shuffled within each stratum of `strata` (row-index groups,
/// disjoint), so the link between `y` and the conditioning set is preserved under the null.
/// `y` is permuted as stored (integer codes stay integer codes: no conversion per replicate),
/// and `reaches_observed` receives the permuted column and says whether the permuted statistic
/// is at least the observed one.
///
/// # Errors
///
/// The first error `reaches_observed` returns.
pub(crate) fn permutation_null_exceedances<T: Copy, E>(
    replicates: usize,
    y: &mut [T],
    strata: &[Vec<usize>],
    block_size: usize,
    rng: &mut CausalRng,
    mut reaches_observed: impl FnMut(&[T]) -> Result<bool, E>,
) -> Result<u32, E> {
    let mut scratch = PermutationScratch::default();
    let mut exceedances = 0u32;
    for _ in 0..replicates {
        if block_size > 1 {
            block_permute_contiguous(y, block_size, rng, &mut scratch);
        } else {
            for rows in strata {
                for i in (1..rows.len()).rev() {
                    let j = unbiased_index(rng, i + 1);
                    y.swap(rows[i], rows[j]);
                }
            }
        }
        if reaches_observed(y)? {
            exceedances = exceedances.saturating_add(1);
        }
    }
    Ok(exceedances)
}

/// Block-permutation p-value for the partial correlation, from residuals.
///
/// `rx` and `ry` are X and Y residualised on the conditioning set (with the same weights as
/// `weights`, when given). The null block-permutes the X residual and recomputes the
/// (weighted) correlation with the fixed Y residual, so it is the same construction for the
/// scalar, weighted and multivariate paths. Residualising *before* permuting is what makes a
/// block-preserving null valid with a non-empty Z: permuting raw X would break X's Z-driven
/// structure that the observed residual does not share, and the null would be too dispersed
/// or too tight depending on the sign of the mismatch. With an empty Z the residuals are the
/// centred columns and this is the plain block permutation of X.
///
/// Add-one p-value `(1 + #{|r*| ≥ |r|}) / (1 + replicates)`.
///
/// # Errors
///
/// [`StatsError::Shape`] when a residual has no variance.
#[allow(
    clippy::trivially_copy_pass_by_ref,
    reason = "kept by reference to match the shared kernel-policy plumbing"
)]
pub(crate) fn residual_null_pvalue(
    policy: &KernelPolicy,
    rx: &[f64],
    ry: &[f64],
    weights: Option<&[f64]>,
    replicates: u32,
    block_size: usize,
    rng: &mut CausalRng,
) -> Result<f64, StatsError> {
    let n = rx.len();
    let ones;
    let w: &[f64] = if let Some(w) = weights {
        w
    } else {
        ones = vec![1.0; n];
        &ones
    };
    let degenerate = StatsError::Shape { message: "block-shuffle null: degenerate residual" };
    // `ry` is fixed across replicates: its weighted mean and centred sum of squares are
    // computed once, not once per permutation.
    let fixed = weighted_pearson_fixed_side(policy, ry, w)?.ok_or_else(|| degenerate.clone())?;
    let observed = weighted_pearson_against_fixed(policy, rx, ry, w, fixed)?
        .ok_or_else(|| degenerate.clone())?
        .abs();
    let mut order = Vec::new();
    let mut shuffled = vec![0.0; n];
    let mut extreme = 0u32;
    for _ in 0..replicates {
        let width = shuffled_block_order(n, block_size, rng, &mut order);
        copy_shuffled_blocks(rx, &mut shuffled, width, &order);
        let r = weighted_pearson_against_fixed(policy, &shuffled, ry, w, fixed)?
            .ok_or_else(|| degenerate.clone())?;
        if r.abs() >= observed * (1.0 - TIE_REL_TOL) {
            extreme += 1;
        }
    }
    Ok((f64::from(extreme) + 1.0) / (f64::from(replicates) + 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use antecedent_core::ExecutionContext;

    #[test]
    fn copied_blocks_match_expanded_row_permutation_and_rng() {
        let ctx = ExecutionContext::for_tests(5);
        let mut reference_rng = ctx.rng.stream(1);
        let mut rng = ctx.rng.stream(1);
        let mut order = Vec::new();
        let mut scratch = PermutationScratch::default();
        for (n, block_size) in [(0usize, 1usize), (10, 3), (12, 4), (7, 1), (5, 9), (4, 0)] {
            let source: Vec<_> = (0..n).collect();
            for _ in 0..5 {
                let width = block_size.max(1).min(n.max(1));
                let mut blocks: Vec<_> = (0..n.div_ceil(width)).collect();
                shuffle(&mut reference_rng, &mut blocks);
                let reference: Vec<_> =
                    blocks.into_iter().flat_map(|b| b * width..((b + 1) * width).min(n)).collect();
                let mut copied = vec![usize::MAX; n];
                let width = shuffled_block_order(n, block_size, &mut rng, &mut order);
                copy_shuffled_blocks(&source, &mut copied, width, &order);
                assert_eq!(copied, reference, "n={n} block_size={block_size}");
            }
            let mut reference_rng = ctx.rng.stream(2);
            let mut rng = ctx.rng.stream(2);
            let mut in_place = source.clone();
            for _ in 0..5 {
                let width = shuffled_block_order(n, block_size, &mut reference_rng, &mut order);
                let previous = in_place.clone();
                let expected: Vec<_> = order
                    .iter()
                    .flat_map(|&b| previous[b * width..((b + 1) * width).min(n)].iter().copied())
                    .collect();
                block_permute_contiguous(&mut in_place, block_size, &mut rng, &mut scratch);
                assert_eq!(in_place, expected);
            }
            assert_eq!(rng.next_u64(), reference_rng.next_u64());
        }
        assert_eq!(rng.next_u64(), reference_rng.next_u64());
    }

    #[test]
    fn query_salt_ignores_conditioning_order_but_separates_queries() {
        let a = query_stream_salt(&[0], &[1], &[4, 2, 3]);
        assert_eq!(a, query_stream_salt(&[0], &[1], &[2, 3, 4]));
        assert_ne!(a, query_stream_salt(&[0], &[1], &[2, 3]));
        assert_ne!(a, query_stream_salt(&[0], &[2], &[2, 3, 4]));
        assert_ne!(a, query_stream_salt(&[1], &[0], &[2, 3, 4]));
    }

    #[test]
    fn residual_null_matches_exact_enumeration_of_block_arrangements() {
        // n = 6, block 2 => 3 blocks => 3! = 6 arrangements. With many replicates the
        // add-one p-value converges to the exact fraction of arrangements with |r*| >= |r|.
        let rx = [1.0, -2.0, 0.5, 3.0, -1.5, -1.0];
        let ry = [0.7, 0.1, -1.2, 2.0, -0.4, -1.2];
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let corr = |a: &[f64], b: &[f64]| {
            let (ma, mb) = (mean(a), mean(b));
            let sab: f64 = a.iter().zip(b).map(|(p, q)| (p - ma) * (q - mb)).sum();
            let saa: f64 = a.iter().map(|p| (p - ma) * (p - ma)).sum();
            let sbb: f64 = b.iter().map(|q| (q - mb) * (q - mb)).sum();
            sab / (saa * sbb).sqrt()
        };
        let observed = corr(&rx, &ry).abs();
        let mut extreme = 0usize;
        for order in [[0usize, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
            let mut x: Vec<f64> = Vec::new();
            for b in order {
                x.extend_from_slice(&rx[2 * b..2 * b + 2]);
            }
            if corr(&x, &ry).abs() >= observed * (1.0 - 1e-12) {
                extreme += 1;
            }
        }
        let exact = extreme as f64 / 6.0;
        let ctx = ExecutionContext::for_tests(11);
        let mut rng = ctx.rng.stream(3);
        let reps = 6000u32;
        let p =
            residual_null_pvalue(&ctx.kernel_policy, &rx, &ry, None, reps, 2, &mut rng).unwrap();
        // Add-one smoothing biases by <= 1/(reps+1); Monte Carlo SE <= 0.0065.
        assert!((p - exact).abs() < 0.03, "p={p} exact={exact}");
    }
}
