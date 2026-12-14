//! Index-plan drawing: block, cluster, stationary and declared-design fills.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    CausalRng, DataError, DeclaredSamplingDesign, GlobalId, PermutationScheme, ResamplingPlan,
    ResamplingRule, SamplingDesignDeclaration, SamplingDesignError, SplittingRule, row_id, row_pos,
    unbiased_index,
};

/// Draw repeatedly with one bound, retaining the rejection limit and index mapping of
/// `unbiased_index`. The reciprocal quotient is exact or one below the quotient, so
/// one correction gives the original remainder without a division per draw.
struct FixedIndex {
    bound: u64,
    reciprocal: u64,
    limit: u64,
}

impl FixedIndex {
    fn new(bound: usize) -> Self {
        let bound = u64::try_from(bound).expect("usize fits into u64");
        let reciprocal = u64::MAX / bound;
        Self { bound, reciprocal, limit: reciprocal * bound }
    }

    fn draw(&self, rng: &mut CausalRng) -> usize {
        loop {
            let value = rng.next_u64();
            if value < self.limit {
                let high = (u128::from(value) * u128::from(self.reciprocal)) >> 64;
                let quotient = u64::try_from(high).expect("the high half of a product fits");
                let remainder = value - quotient * self.bound;
                let index =
                    if remainder >= self.bound { remainder - self.bound } else { remainder };
                return usize::try_from(index).expect("the index is below the usize bound");
            }
        }
    }
}

pub(super) fn design_independent_of_time_column(
    declaration: SamplingDesignDeclaration,
) -> DeclaredSamplingDesign {
    let with_column = SamplingDesignDeclaration::new(declaration.design(), true);
    let without_column = SamplingDesignDeclaration::new(declaration.design(), false);
    let selected = if declaration.time_column_present() { with_column } else { without_column };
    debug_assert_eq!(with_column.design(), without_column.design());
    selected.design()
}

pub(super) fn refuse_row_iid(design: DeclaredSamplingDesign) -> DataError {
    match design.apply_resampling(ResamplingRule::RowIid) {
        Err(error) => declared_design_error(error),
        Ok(_) => DataError::unsupported("a row-IID draw", "a trajectory design refuses it"),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "private helper shared by the two grouped draws; each argument is a distinct input of the one draw"
)]
pub(super) fn draw_grouped_units(
    design: DeclaredSamplingDesign,
    resampling: ResamplingRule,
    splitting: SplittingRule,
    n: usize,
    unit_ids: Option<&[u32]>,
    embargo: u32,
    missing_units_are_a_row_bootstrap: bool,
    rng: &mut CausalRng,
    out: &mut Vec<GlobalId>,
) -> Result<(), DataError> {
    design.apply_resampling(resampling).map_err(declared_design_error)?;
    design.apply_splitting_with_embargo(splitting, embargo).map_err(declared_design_error)?;
    if n == 0 {
        return Err(DataError::invalid_value("resample n", "must be greater than zero"));
    }
    let Some(ids) = unit_ids else {
        if missing_units_are_a_row_bootstrap {
            return Err(refuse_row_iid(design));
        }
        return Err(DataError::precondition("clustered resampling", "cluster_ids"));
    };
    if ids.len() != n {
        return Err(DataError::LengthMismatch {
            expected: n,
            actual: ids.len(),
            context: "cluster_ids",
        });
    }
    let clusters = ClusterIndex::build(ids)?;
    out.clear();
    fill_cluster_bootstrap(&clusters, rng, out)
}

pub(super) fn draw_contiguous_block(
    design: DeclaredSamplingDesign,
    n: usize,
    block_length: usize,
    embargo: u32,
    rng: &mut CausalRng,
    out: &mut Vec<GlobalId>,
) -> Result<(), DataError> {
    design.apply_resampling(ResamplingRule::ContiguousBlock).map_err(declared_design_error)?;
    let split = design
        .apply_splitting_with_embargo(SplittingRule::ContiguousBlock, embargo)
        .map_err(declared_design_error)?;
    fill_embargoed_contiguous_block(n, block_length, split.embargo(), rng, out)
}

pub(super) fn declared_design_error(error: SamplingDesignError) -> DataError {
    DataError::SamplingDesign(error)
}

pub(super) fn fill_embargoed_contiguous_block(
    n: usize,
    length: usize,
    embargo: u32,
    rng: &mut CausalRng,
    out: &mut Vec<GlobalId>,
) -> Result<(), DataError> {
    if n == 0 {
        return Err(DataError::invalid_value("resample n", "must be greater than zero"));
    }
    let embargo = usize::try_from(embargo).map_err(|_| DataError::overflow("embargo as usize"))?;
    let margin = embargo.checked_mul(2).ok_or_else(|| DataError::overflow("twice the embargo"))?;
    if margin >= n {
        return Err(DataError::invalid_value("embargo", "leaves no observation to draw"));
    }
    let span = n - margin;
    if length == 0 || length > span {
        return Err(if length == 0 {
            DataError::invalid_value("block length", "must be greater than zero")
        } else {
            DataError::exceeds_limit(
                "block length (series length left after the embargo)",
                u64::try_from(length).unwrap_or(u64::MAX),
                u64::try_from(span).unwrap_or(u64::MAX),
            )
        });
    }
    // Drawn straight into the output: no intermediate index buffer per replicate.
    out.clear();
    out.resize(span, row_id(0)?);
    let drawn = fill_block_slice(span, length, false, rng, out, |index| row_id(embargo + index));
    if drawn.is_err() {
        out.clear();
    }
    drawn
}

/// Validate the plan / shape and, for clustered plans, build the replicate-invariant
/// cluster index once.
pub(super) fn prepare_clusters(
    plan: ResamplingPlan,
    n: usize,
    cluster_ids: Option<&[u32]>,
) -> Result<Option<ClusterIndex>, DataError> {
    if n == 0 {
        return Err(DataError::invalid_value("resample n", "must be greater than zero"));
    }
    if plan.is_weight_plan() {
        return Err(DataError::unsupported(
            "BayesianBootstrap index draws",
            "BayesianBootstrap yields weights; use fill_resample_weights",
        ));
    }
    if !plan.needs_clusters() {
        return Ok(None);
    }
    let Some(ids) = cluster_ids else {
        return Err(DataError::precondition("clustered resampling", "cluster_ids"));
    };
    if ids.len() != n {
        return Err(DataError::LengthMismatch {
            expected: n,
            actual: ids.len(),
            context: "cluster_ids",
        });
    }
    Ok(Some(ClusterIndex::build(ids)?))
}

/// Cluster membership in CSR form: rows sorted (stably) by cluster label, with
/// `offsets[c]..offsets[c + 1]` delimiting cluster `c` (labels ascending).
pub(super) struct ClusterIndex {
    members: Vec<GlobalId>,
    offsets: Vec<usize>,
}

impl ClusterIndex {
    fn build(cluster_ids: &[u32]) -> Result<Self, DataError> {
        let n = cluster_ids.len();
        let mut keyed = Vec::with_capacity(n);
        for (index, &label) in cluster_ids.iter().enumerate() {
            keyed.push((label, row_id(index)?));
        }
        keyed.sort_by_key(|(label, _)| *label);
        let mut offsets = vec![0usize];
        for k in 1..n {
            if keyed[k].0 != keyed[k - 1].0 {
                offsets.push(k);
            }
        }
        offsets.push(n);
        let members = keyed.into_iter().map(|(_, id)| id).collect();
        Ok(Self { members, offsets })
    }

    fn n_clusters(&self) -> usize {
        self.offsets.len() - 1
    }

    fn cluster(&self, c: usize) -> &[GlobalId] {
        &self.members[self.offsets[c]..self.offsets[c + 1]]
    }
}

pub(super) fn fill_indexes_prepared(
    plan: ResamplingPlan,
    n: usize,
    clusters: Option<&ClusterIndex>,
    rng: &mut CausalRng,
    out: &mut Vec<GlobalId>,
) -> Result<(), DataError> {
    out.clear();
    if let ResamplingPlan::ClusterBootstrap { .. } = plan {
        let Some(clusters) = clusters else {
            return Err(DataError::precondition("clustered resampling", "cluster_ids"));
        };
        out.reserve(n);
        return fill_cluster_bootstrap(clusters, rng, out);
    }
    // Every other plan writes exactly `n` ids: draw them in place.
    out.resize(n, row_id(0)?);
    let drawn = fill_indexes_row(plan, n, clusters, rng, out);
    if drawn.is_err() {
        out.clear();
    }
    drawn
}

/// Fill the length-`n` slice `out` with one replicate's row ids, for every plan that writes
/// exactly `n` ids. A cluster bootstrap whose clusters do not total `n` rows is refused.
pub(super) fn fill_indexes_row(
    plan: ResamplingPlan,
    n: usize,
    clusters: Option<&ClusterIndex>,
    rng: &mut CausalRng,
    out: &mut [GlobalId],
) -> Result<(), DataError> {
    match plan {
        ResamplingPlan::IidBootstrap => {
            if out.is_empty() {
                return Ok(());
            }
            let index = FixedIndex::new(n);
            for slot in out.iter_mut() {
                *slot = row_id(index.draw(rng))?;
            }
        }
        ResamplingPlan::BayesianBootstrap => {
            return Err(DataError::unsupported(
                "BayesianBootstrap index draws",
                "BayesianBootstrap yields weights; use fill_resample_weights",
            ));
        }
        ResamplingPlan::MovingBlock { length } | ResamplingPlan::CircularBlock { length } => {
            fill_block_slice(
                n,
                length,
                matches!(plan, ResamplingPlan::CircularBlock { .. }),
                rng,
                out,
                row_id,
            )?;
        }
        ResamplingPlan::StationaryBlock { expected_length } => {
            fill_stationary(expected_length, rng, out)?;
        }
        ResamplingPlan::ClusterBootstrap { .. } => {
            let Some(clusters) = clusters else {
                return Err(DataError::precondition("clustered resampling", "cluster_ids"));
            };
            fill_cluster_bootstrap_row(clusters, rng, out)?;
        }
        ResamplingPlan::Permutation(PermutationScheme::Full) => {
            for (index, slot) in out.iter_mut().enumerate() {
                *slot = row_id(index)?;
            }
            // Fisher–Yates
            for i in (1..n).rev() {
                let j = unbiased_index(rng, i + 1);
                out.swap(i, j);
            }
        }
        ResamplingPlan::Permutation(PermutationScheme::WithinCluster) => {
            let Some(clusters) = clusters else {
                return Err(DataError::precondition("clustered resampling", "cluster_ids"));
            };
            fill_within_cluster_permutation(clusters, rng, out)?;
        }
    }
    Ok(())
}

/// Fill `out` (`len = n`) with circular-block row indexes.
///
/// Same RNG stream and index law as [`fill_resample_indexes`] with
/// [`ResamplingPlan::CircularBlock`].
///
/// # Errors
///
/// Zero series length, zero block length, `length > n`, or `out.len() != n`.
pub fn fill_circular_block_indexes(
    n: usize,
    length: usize,
    rng: &mut CausalRng,
    out: &mut [usize],
) -> Result<(), DataError> {
    if n == 0 {
        return Err(DataError::invalid_value("resample n", "must be greater than zero"));
    }
    if out.len() != n {
        return Err(DataError::LengthMismatch {
            expected: n,
            actual: out.len(),
            context: "fill_circular_block_indexes out",
        });
    }
    fill_block_slice(n, length, true, rng, out, Ok)
}

pub(super) fn fill_block_slice<T: Copy>(
    n: usize,
    length: usize,
    circular: bool,
    rng: &mut CausalRng,
    out: &mut [T],
    cast: impl Fn(usize) -> Result<T, DataError>,
) -> Result<(), DataError> {
    if length == 0 {
        return Err(DataError::invalid_value("block length", "must be greater than zero"));
    }
    if length > n {
        return Err(DataError::exceeds_limit(
            "block length (series length)",
            u64::try_from(length).unwrap_or(u64::MAX),
            u64::try_from(n).unwrap_or(u64::MAX),
        ));
    }
    let n_starts = if circular { n } else { n.saturating_sub(length).saturating_add(1) };
    let index = FixedIndex::new(n_starts);
    if length == 1 {
        for slot in &mut out[..n] {
            *slot = cast(index.draw(rng))?;
        }
        return Ok(());
    }
    let mut written = 0;
    while written < n {
        let start = index.draw(rng);
        let take = length.min(n - written);
        // A block is no longer than the series, so it wraps at most once.
        write_block(n, start, &mut out[written..written + take], &cast)?;
        written += take;
    }
    Ok(())
}

fn write_block<T>(
    n: usize,
    start: usize,
    out: &mut [T],
    cast: &impl Fn(usize) -> Result<T, DataError>,
) -> Result<(), DataError> {
    let (tail, head) = out.split_at_mut(out.len().min(n - start));
    for (offset, slot) in tail.iter_mut().enumerate() {
        *slot = cast(start + offset)?;
    }
    for (offset, slot) in head.iter_mut().enumerate() {
        *slot = cast(offset)?;
    }
    Ok(())
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "the block length is a non-negative integer-valued f64 below the series length"
)]
pub(super) fn fill_stationary(
    expected_length: f64,
    rng: &mut CausalRng,
    out: &mut [GlobalId],
) -> Result<(), DataError> {
    let n = out.len();
    if !(expected_length.is_finite() && expected_length >= 1.0) {
        return Err(DataError::invalid_value(
            "stationary expected_length",
            "must be finite and at least 1",
        ));
    }
    if out.is_empty() {
        return Ok(());
    }
    // Geometric block length with mean L: P(L=k) = p(1-p)^{k-1}, p = 1/L, drawn by inverting
    // the survival function P(L > k) = (1-p)^k: one uniform per block, and none at all when
    // p = 1 (every block is a single row).
    let p = 1.0 / expected_length;
    let log_continue = (-p).ln_1p();
    let index = FixedIndex::new(n);
    let mut written = 0usize;
    while written < n {
        let len = if p >= 1.0 {
            1
        } else {
            // `1 - U` lies in (0, 1], so its logarithm is finite. L = 1 + floor(ln(1-U) / ln(1-p)).
            let extra = ((1.0 - rng.next_f64()).ln() / log_continue).floor();
            if extra >= (n - 1) as f64 {
                n
            } else {
                // `extra` is a non-negative integer-valued f64 below `n`.
                extra as usize + 1
            }
        };
        let start = index.draw(rng);
        let take = len.min(n - written);
        write_block(n, start, &mut out[written..written + take], &row_id)?;
        written += take;
    }
    Ok(())
}

pub(super) fn fill_cluster_bootstrap(
    clusters: &ClusterIndex,
    rng: &mut CausalRng,
    out: &mut Vec<GlobalId>,
) -> Result<(), DataError> {
    let g = clusters.n_clusters();
    if g == 0 {
        return Err(DataError::empty("clusters"));
    }
    // G IID draws from the empirical cluster distribution. Conditioning on
    // exactly n rows changes that distribution when clusters have unequal sizes.
    let index = FixedIndex::new(g);
    for _ in 0..g {
        let c = index.draw(rng);
        out.extend_from_slice(clusters.cluster(c));
    }
    Ok(())
}

/// [`fill_cluster_bootstrap`] into a fixed-width row: the drawn clusters must total
/// `out.len()` rows, as equal-sized clusters do.
fn fill_cluster_bootstrap_row(
    clusters: &ClusterIndex,
    rng: &mut CausalRng,
    out: &mut [GlobalId],
) -> Result<(), DataError> {
    let g = clusters.n_clusters();
    if g == 0 {
        return Err(DataError::empty("clusters"));
    }
    let mut written = 0usize;
    let index = FixedIndex::new(g);
    for _ in 0..g {
        let c = index.draw(rng);
        let members = clusters.cluster(c);
        let end = written + members.len();
        if end > out.len() {
            return Err(DataError::LengthMismatch {
                expected: out.len(),
                actual: end,
                context: "cluster bootstrap row",
            });
        }
        out[written..end].copy_from_slice(members);
        written = end;
    }
    if written != out.len() {
        return Err(DataError::LengthMismatch {
            expected: out.len(),
            actual: written,
            context: "cluster bootstrap row",
        });
    }
    Ok(())
}

pub(super) fn fill_within_cluster_permutation(
    clusters: &ClusterIndex,
    rng: &mut CausalRng,
    out: &mut [GlobalId],
) -> Result<(), DataError> {
    for (index, slot) in out.iter_mut().enumerate() {
        *slot = row_id(index)?;
    }
    // Shuffle each cluster's member rows among the slots that cluster occupies.
    let mut vals: Vec<GlobalId> = Vec::new();
    for c in 0..clusters.n_clusters() {
        let members = clusters.cluster(c);
        vals.clear();
        vals.extend_from_slice(members);
        for i in (1..vals.len()).rev() {
            let j = unbiased_index(rng, i + 1);
            vals.swap(i, j);
        }
        for (k, &pos) in members.iter().enumerate() {
            out[row_pos(pos)?] = vals[k];
        }
    }
    Ok(())
}

/// Smallest integer `k` with `k³ ≥ n` (`0` for `n = 0`), without floating-point rounding.
#[must_use]
pub(super) fn integer_cube_root_ceil(n: usize) -> usize {
    if n <= 1 {
        return n;
    }
    let (mut low, mut high) = (1usize, n);
    while low < high {
        let middle = low + (high - low) / 2;
        if middle.saturating_mul(middle).saturating_mul(middle) >= n {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    low
}

/// Block length shared by every temporal circular-block bootstrap:
/// `max(structural_span, ⌈n^{1/3}⌉)`, capped at `n` (and at least 1).
///
/// `structural_span` is the number of consecutive time slices one estimating
/// row reads (the unfolded window, `history + horizon`, or `max_lag + 1` for a
/// lagged design), so a block never splits a single row's lag window. The
/// `⌈n^{1/3}⌉` floor is the MSE-rate block growth for the variance of a smooth
/// mean (Hall, Horowitz & Jing 1995); it is a rule of thumb, not a data-driven
/// choice, and it under-represents long-memory dependence at small `n`.
#[must_use]
pub fn circular_block_length(structural_span: usize, n: usize) -> usize {
    structural_span.max(integer_cube_root_ceil(n)).min(n).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_bound_draws_match_reference_and_stream_position() {
        for bound in [1, 2, 3, 10_000, usize::MAX / 2 + 2, usize::MAX] {
            let index = FixedIndex::new(bound);
            let mut reference = CausalRng::from_seed(13);
            let mut actual = reference.clone();
            for _ in 0..10_000 {
                assert_eq!(index.draw(&mut actual), unbiased_index(&mut reference, bound));
            }
            assert_eq!(actual.next_u64(), reference.next_u64());
        }
    }
}
