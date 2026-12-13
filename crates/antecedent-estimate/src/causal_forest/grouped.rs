//! Experimental half-sample groups for the native honest forest.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{ExecutionContext, StreamDomain, TargetPopulation, derive_stream};

use super::{
    CausalForest, ForestData, Node, NodeRows, PreparedPropensityProblem, Row, SUBSAMPLE_FRACTION,
    TreeShape, best_split, fill_cate, fill_honest, grow_from, grow_tree_from, subsample,
};
use crate::{EstimationError, arm::TreatmentArm};

const HALF_SAMPLE_STREAM: u64 = 0xC0F0_2000;
const HONEST_TREE_STREAM: u64 = 0xC0F0_3000;

/// Predictions at fixed profiles from an experimental grouped causal forest.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupedCate {
    /// Number of independently drawn half-sample groups.
    pub groups: usize,
    /// Number of honest trees grown per group.
    pub trees_per_group: usize,
    /// Number of training rows in each half-sample.
    pub rows_per_group: usize,
    /// Points in the caller's order.
    pub points: Vec<GroupedCatePoint>,
}

/// Prediction and experimental uncertainty components at one profile.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroupedCatePoint {
    /// Estimated effect from contributing trees, if supported.
    pub estimate: Option<f64>,
    /// Groups in which every tree contributes a finite prediction or linearized score.
    pub complete_groups: usize,
    /// Variance calculation when every group is complete and the moments are finite.
    pub variance: Option<GroupedCateVariance>,
}

/// Within and between group variance, before any calibration for coverage or bias.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroupedCateVariance {
    /// Sample variance of the group means.
    pub between_group_variance: f64,
    /// Estimated tree Monte Carlo contribution to the variance of a group mean.
    pub within_group_noise: f64,
    /// Difference between the two components, after adjusting the half-sample fraction.
    /// This can be negative when tree noise exceeds the estimated between-group variation.
    pub sampling_variance: f64,
}

impl GroupedCateVariance {
    /// Square root of a positive sampling variance estimate. This is an experimental
    /// standard error for a fixed profile, without a confidence interval or a coverage claim.
    #[must_use]
    pub fn candidate_standard_error(self) -> Option<f64> {
        (self.sampling_variance.is_finite() && self.sampling_variance > 0.0)
            .then(|| self.sampling_variance.sqrt())
    }
}

impl CausalForest {
    /// Experimental pointwise variance for finite caller-fixed profiles.
    ///
    /// Profiles have one value per prepared adjustment column, in its existing order. Rows
    /// must be IID; causal interpretation also requires overlap and valid adjustment at the
    /// requested profiles. Every group draws a separate half-sample without replacement.
    /// Its trees randomly divide those rows between split selection and leaf estimation.
    /// The ANOVA correction follows the bootstrap of little bags idea from Athey, Tibshirani
    /// and Wager (2019), §4.1. The native leaf-contrast forest can retain approximation
    /// bias, including bias from its ancestor fallback and uncentered differences in means.
    /// The variance calculation measures sampling variability without correcting that bias.
    ///
    /// # Errors
    ///
    /// Refuses clustered, weighted, nonbinary, non-honest and non-AllObserved fits, invalid
    /// profiles, invalid group or tree shape, and execution cancellation or admission failure.
    pub fn grouped_cate(
        &self,
        problem: &PreparedPropensityProblem,
        profiles: &[&[f64]],
        trees_per_group: usize,
        ctx: &ExecutionContext,
    ) -> Result<GroupedCate, EstimationError> {
        self.grouped_cate_inner::<false>(problem, profiles, trees_per_group, ctx)
    }

    pub(super) fn grouped_cate_inner<const ORIGINAL: bool>(
        &self,
        problem: &PreparedPropensityProblem,
        profiles: &[&[f64]],
        trees_per_group: usize,
        ctx: &ExecutionContext,
    ) -> Result<GroupedCate, EstimationError> {
        self.check_grouped_input(problem, profiles, trees_per_group)?;
        let groups = self.n_trees / trees_per_group;
        let n = problem.nrows;
        let p = problem.covariates.len();
        let rows_per_group = n.div_ceil(2);
        // The design and group predictions coexist. Admit them together so concurrent
        // fits cannot hold one reservation while waiting for the other.
        let scratch_bytes = n
            .checked_mul(p)
            .and_then(|cells| cells.checked_mul(size_of::<f64>()))
            .and_then(|design_bytes| {
                groups
                    .checked_mul(profiles.len())
                    .and_then(|cells| cells.checked_mul(size_of::<Moments>()))
                    .and_then(|group_bytes| design_bytes.checked_add(group_bytes))
            })
            .ok_or(EstimationError::ResampleBuffer(
                crate::ResampleBufferFault::DrawBufferOverflow,
            ))?;
        let _scratch = crate::util::admit_array::<u8>(ctx, scratch_bytes, 1)?;
        let x: Vec<f64> = problem.covariates.iter().flat_map(|col| col.iter().copied()).collect();
        let data =
            ForestData { x: &x, n, p, y: &problem.outcome, t: &problem.treatment, clusters: None };
        let shape = TreeShape {
            min_leaf: self.min_leaf,
            max_depth: self.max_depth,
            max_cuts: self.max_cuts,
        };
        let bag_moments = ctx.map_indexed(groups, |group, inner| {
            grow_group::<ORIGINAL>(data, shape, group, trees_per_group, profiles, inner)
        })?;
        // For an odd number of rows the bag is slightly larger than half. Use the
        // finite-population fraction correction h / (n - h), which is one at exactly half.
        let half_scale = rows_per_group as f64 / (n - rows_per_group) as f64;
        let points = (0..profiles.len())
            .map(|point| {
                summarize_groups(
                    bag_moments.iter().map(|bag| bag[point]),
                    trees_per_group,
                    half_scale,
                )
            })
            .collect();
        Ok(GroupedCate { groups, trees_per_group, rows_per_group, points })
    }
    pub(super) fn check_grouped_input(
        &self,
        problem: &PreparedPropensityProblem,
        profiles: &[&[f64]],
        trees_per_group: usize,
    ) -> Result<(), EstimationError> {
        self.require_row_units()?;
        if !self.honesty
            || self.units.spec.is_some()
            || problem.fold_units.is_some()
            || problem.sampling_weights.is_some()
            || problem.target_weights.is_some()
        {
            return Err(EstimationError::unsupported(
                "grouped CATE requires honest trees and IID unweighted rows",
            ));
        }
        if !matches!(problem.target_population, TargetPopulation::AllObserved) {
            return Err(EstimationError::TargetPopulation);
        }
        if trees_per_group < 2
            || self.n_trees / trees_per_group < 2
            || !self.n_trees.is_multiple_of(trees_per_group)
        {
            return Err(EstimationError::data_msg(
                "grouped CATE needs at least two groups of at least two trees, with no remainder",
            ));
        }
        let n = problem.nrows;
        let rows_per_group = n.div_ceil(2);
        if u32::try_from(n).is_err()
            || self.min_leaf == 0
            || self.max_depth == 0
            || self.max_cuts == Some(0)
            || rows_per_group < self.min_leaf.saturating_mul(2)
        {
            return Err(EstimationError::data_msg(
                "grouped CATE needs valid tree limits and two honest halves in each group",
            ));
        }
        let y = problem.outcome.as_ref();
        let t = problem.treatment.as_ref();
        if y.len() != n
            || t.len() != n
            || y.iter().any(|value| !value.is_finite())
            || t.iter().any(|&value| TreatmentArm::exact(value).is_none())
            || !t.contains(&0.0)
            || !t.contains(&1.0)
        {
            return Err(EstimationError::data_msg(
                "grouped CATE needs finite outcomes and aligned observations from both binary arms",
            ));
        }
        let p = problem.covariates.len();
        if problem.adjustment_set.len() != p
            || problem
                .covariates
                .iter()
                .any(|col| col.len() != n || col.iter().any(|v| !v.is_finite()))
            || profiles.is_empty()
            || profiles.iter().any(|row| row.len() != p || row.iter().any(|v| !v.is_finite()))
        {
            return Err(EstimationError::data_msg(
                "grouped CATE needs finite training covariates and fixed profiles of the same width",
            ));
        }

        Ok(())
    }
}

/// Visit partition and estimation rows for every tree in a group, in fixed stream order.
#[allow(
    clippy::cast_possible_truncation,
    reason = "a residue modulo the slice bound fits in usize"
)]
pub(super) fn for_group_trees(
    n: usize,
    min_leaf: usize,
    group: usize,
    trees_per_group: usize,
    ctx: &ExecutionContext,
    mut tree: impl FnMut(&[Row], &[Row], &mut antecedent_core::CausalRng),
) -> Result<(), EstimationError> {
    let mut group_rng =
        ctx.rng.stream_for(StreamDomain::Estimate, derive_stream(HALF_SAMPLE_STREAM, group as u64));
    let bag = subsample(n, SUBSAMPLE_FRACTION, min_leaf, &mut group_rng)?;
    let mut rows = Vec::with_capacity(bag.len());
    for tree_index in 0..trees_per_group {
        if ctx.cancellation.is_cancelled() {
            return Err(EstimationError::unsupported(
                "execution cancelled while growing grouped CATE trees",
            ));
        }
        let tree_index = group * trees_per_group + tree_index;
        let mut rng = ctx.rng.stream_for(
            StreamDomain::Estimate,
            derive_stream(HONEST_TREE_STREAM, tree_index as u64),
        );
        rows.clear();
        rows.extend_from_slice(&bag);
        for end in (1..rows.len()).rev() {
            let swap = (rng.next_u64() % (end as u64 + 1)) as usize;
            rows.swap(end, swap);
        }
        let (placement, estimation) = rows.split_at(rows.len() / 2);
        tree(placement, estimation, &mut rng);
    }
    Ok(())
}

fn grow_group<const ORIGINAL: bool>(
    data: ForestData<'_>,
    shape: TreeShape,
    group: usize,
    trees_per_group: usize,
    profiles: &[&[f64]],
    ctx: &ExecutionContext,
) -> Result<Vec<Moments>, EstimationError> {
    let mut moments = vec![Moments::default(); profiles.len()];
    for_group_trees(
        data.n,
        shape.min_leaf,
        group,
        trees_per_group,
        ctx,
        |placement, estimation, rng| {
            let root = NodeRows::presorted(placement.to_vec(), &data);
            let mut node = if ORIGINAL {
                grow_from(root, 0, &data, shape, rng)
            } else {
                grow_tree_from(root, 0, &data, shape, rng, &best_split, &|_| Node::leaf(None))
            };
            if ORIGINAL {
                fill_cate(&mut node, estimation, &data, None);
            } else {
                fill_honest::<false>(&mut node, estimation, &data, None);
            }
            for (profile, moments) in profiles.iter().zip(&mut moments) {
                if let Some(prediction) = node.predict_leaf(profile, 1, data.p, 0)
                    && prediction.cate.is_finite()
                {
                    moments.push(prediction.cate);
                }
            }
        },
    )?;
    Ok(moments)
}

#[derive(Clone, Copy, Default)]
pub(super) struct Moments {
    count: usize,
    mean: f64,
    squared_deviations: f64,
}

impl Moments {
    pub(super) fn push(&mut self, value: f64) {
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / self.count as f64;
        self.squared_deviations += delta * (value - self.mean);
    }

    fn sample_variance(self) -> f64 {
        self.squared_deviations / (self.count - 1) as f64
    }
}

pub(super) fn summarize_groups(
    bags: impl Iterator<Item = Moments>,
    trees_per_group: usize,
    half_scale: f64,
) -> GroupedCatePoint {
    let mut between = Moments::default();
    let mut within = 0.0;
    let mut tree_count = 0;
    let mut group_count = 0;
    let mut estimate = 0.0;
    for bag in bags {
        group_count += 1;
        if bag.count > 0 {
            tree_count += bag.count;
            estimate += (bag.mean - estimate) * (bag.count as f64 / tree_count as f64);
        }
        if bag.count == trees_per_group {
            between.push(bag.mean);
            within += bag.sample_variance();
        }
    }
    let complete_groups = between.count;
    let variance = if complete_groups >= 2 && complete_groups == group_count {
        let between_group_variance = between.sample_variance();
        let within_group_noise = within / tree_count as f64;
        let sampling_variance = (between_group_variance - within_group_noise) * half_scale;
        (between_group_variance.is_finite()
            && within_group_noise.is_finite()
            && sampling_variance.is_finite())
        .then_some(GroupedCateVariance {
            between_group_variance,
            within_group_noise,
            sampling_variance,
        })
    } else {
        None
    };
    GroupedCatePoint {
        estimate: (tree_count > 0 && estimate.is_finite()).then_some(estimate),
        complete_groups,
        variance,
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp, reason = "the ANOVA and square-root fixture values are exact")]
mod tests {
    use super::{Moments, summarize_groups};

    fn within(values: &[f64]) -> Moments {
        let mut moments = Moments::default();
        for &value in values {
            moments.push(value);
        }
        moments
    }

    #[test]
    fn subtracts_within_group_noise_from_the_between_group_variance() {
        let result = summarize_groups(
            [within(&[0.0, 2.0]), within(&[4.0, 6.0]), within(&[8.0, 10.0])].into_iter(),
            2,
            1.0,
        );
        assert_eq!(result.estimate, Some(5.0));
        assert_eq!(result.complete_groups, 3);
        let variance = result.variance.unwrap();
        assert_eq!(variance.between_group_variance, 16.0);
        assert_eq!(variance.within_group_noise, 1.0);
        assert_eq!(variance.sampling_variance, 15.0);
        assert_eq!(variance.candidate_standard_error(), Some(15.0f64.sqrt()));
    }

    #[test]
    fn incomplete_or_noise_dominated_groups_do_not_supply_a_standard_error() {
        let result = summarize_groups(
            [within(&[0.0, 2.0]), within(&[4.0, 6.0]), within(&[8.0]), within(&[])].into_iter(),
            2,
            1.0,
        );
        assert!(result.estimate.is_some());
        assert_eq!(result.complete_groups, 2);
        assert!(result.variance.is_none());

        let result =
            summarize_groups([within(&[0.0, 4.0]), within(&[1.0, 3.0])].into_iter(), 2, 1.0);
        let variance = result.variance.unwrap();
        assert!(variance.sampling_variance < 0.0);
        assert!(variance.candidate_standard_error().is_none());
    }
}
