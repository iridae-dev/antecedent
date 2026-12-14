//! Benchmark-only comparison of the grouped forest with an orthogonal local-linear score.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CausalRng, ExecutionContext};
use antecedent_learn::{LearnerSpec, LinearSpec, LogisticSpec, PredictionTask};
use antecedent_stats::gram::{chol_solve, cholesky_spd};

use super::grouped::{Moments, for_group_trees, summarize_groups};
use super::{
    CausalForest, ForestData, GroupedCate, GroupedCatePoint, MIN_CUTS, Node, NodeRows,
    PreparedPropensityProblem, Row, Split, TreeShape, candidate_thresholds, choose_features,
    grow_tree_from, ix,
};
use crate::EstimationError;
use crate::learn_nuisance::{NuisanceDesign, cross_fit_nuisance, retained_fold_ids};
use crate::util::admit_array;

const MIN_ARM_ROWS: usize = 2;
const MAX_INTERCEPT_LEVERAGE: f64 = 10.0;

/// Nuisance learners and slope regularization for grouped local-linear CATE.
#[derive(Clone, Copy, Debug)]
pub(super) struct LocalLinearForestOptions {
    /// Number of stratified folds when the prepared problem has no recorded fold plan.
    pub folds: usize,
    /// Learner for the conditional outcome mean E[Y | X].
    pub outcome: LearnerSpec,
    /// Probability learner for E[W | X].
    pub treatment: LearnerSpec,
    /// Nonnegative slope penalty in units of local residual treatment information. Features
    /// are scaled by their observed training ranges. The intercept is unpenalized.
    pub slope_ridge: f64,
}

impl Default for LocalLinearForestOptions {
    fn default() -> Self {
        Self {
            folds: 5,
            outcome: LearnerSpec::Linear(LinearSpec::default()),
            treatment: LearnerSpec::Logistic(LogisticSpec::default()),
            slope_ridge: 1e-5,
        }
    }
}

impl CausalForest {
    /// Estimate CATE at caller-fixed profiles using out-of-fold nuisance residuals.
    ///
    /// Split selection uses the heterogeneity of a residual-on-residual treatment score.
    /// The honest estimation rows supply forest-weighted local-linear moments. A tree
    /// uses the deepest ancestor with at least two observations per arm; each contributing
    /// tree has equal total weight. Profiles outside the coordinate ranges or with an
    /// unstable intercept are withheld.
    ///
    /// Cross-fitting excludes each row from its own nuisance fit. Different rows can still
    /// share data through those fits. The grouped variance is a linearization of the
    /// local solve conditional on the fitted nuisances and remains experimental.
    ///
    /// # Errors
    ///
    /// See [`Self::grouped_cate`] for input restrictions. Also refuses invalid options,
    /// unusable nuisance predictions, and designs whose local moments exceed admission.
    #[allow(
        clippy::too_many_lines,
        reason = "keeps the grouped solve and its fallback on the same workspace"
    )]
    pub(super) fn grouped_local_linear_cate(
        &self,
        problem: &PreparedPropensityProblem,
        profiles: &[&[f64]],
        trees_per_group: usize,
        options: LocalLinearForestOptions,
        ctx: &ExecutionContext,
    ) -> Result<GroupedCate, EstimationError> {
        self.check_grouped_input(problem, profiles, trees_per_group)?;
        if options.folds < 2 || !options.slope_ridge.is_finite() || options.slope_ridge < 0.0 {
            return Err(EstimationError::data_msg("invalid local-linear CATE nuisance options"));
        }
        let folds = retained_fold_ids(problem, options.folds, ctx)?;
        let design = NuisanceDesign::of(problem);
        let m = cross_fit_nuisance(
            options.outcome,
            PredictionTask::Regression,
            design,
            &problem.outcome,
            None,
            folds.clone(),
            ctx,
        )?;
        let e = cross_fit_nuisance(
            options.treatment,
            PredictionTask::BinaryProbability,
            design,
            &problem.treatment,
            None,
            folds,
            ctx,
        )?;
        let n = problem.nrows;
        let p = problem.covariates.len();
        let q = p + 1;
        let stride = q
            .checked_mul(q + 1)
            .ok_or_else(|| EstimationError::data_msg("local-linear CATE dimension overflow"))?;
        let tree_profiles = self.n_trees.checked_mul(profiles.len()).ok_or_else(|| {
            EstimationError::data_msg("local-linear CATE prediction dimension overflow")
        })?;
        // Admit the coexisting rows and moment buffers together so one fit cannot hold
        // part of its request while waiting indefinitely for the rest.
        let cells = tree_profiles
            .checked_mul(stride)
            .and_then(|moments| n.checked_mul(p + 4).and_then(|rows| moments.checked_add(rows)))
            .ok_or_else(|| {
                EstimationError::data_msg("local-linear CATE buffer dimension overflow")
            })?;
        let _scratch = admit_array::<f64>(ctx, cells, 1)?;
        let mut scores = Vec::with_capacity(n);
        for i in 0..n {
            let propensity = e.predictions[i];
            let w = problem.treatment[i] - propensity;
            let y = problem.outcome[i] - m.predictions[i];
            if !(propensity > 0.0 && propensity < 1.0 && (w * y).is_finite()) {
                return Err(EstimationError::data_msg(
                    "local-linear CATE requires finite residuals and interior out-of-fold propensities",
                ));
            }
            scores.push(Score { ww: w * w, wy: w * y });
        }
        let x: Vec<_> =
            problem.covariates.iter().flat_map(|column| column.iter().copied()).collect();
        let bounds: Vec<_> = problem
            .covariates
            .iter()
            .map(|column| {
                column
                    .iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &x| (lo.min(x), hi.max(x)))
            })
            .collect();
        let scale: Vec<_> = bounds.iter().map(|&(lo, hi)| hi - lo).collect();
        if scale.iter().any(|s| !s.is_finite()) {
            return Err(EstimationError::data_msg("local-linear CATE covariate range overflow"));
        }
        let supported: Vec<_> = profiles
            .iter()
            .map(|profile| profile.iter().zip(&bounds).all(|(&x, &(lo, hi))| x >= lo && x <= hi))
            .collect();
        let data =
            ForestData { x: &x, n, p, y: &problem.outcome, t: &problem.treatment, clusters: None };
        let shape = TreeShape {
            min_leaf: self.min_leaf,
            max_depth: self.max_depth,
            max_cuts: self.max_cuts,
        };
        let groups = self.n_trees / trees_per_group;
        let bags = ctx.map_indexed(groups, |group, inner| {
            let mut moments = vec![0.0; trees_per_group * profiles.len() * stride];
            let mut slots = moments.chunks_exact_mut(profiles.len() * stride);
            let mut z = vec![1.0; q];
            for_group_trees(
                n,
                shape.min_leaf,
                group,
                trees_per_group,
                inner,
                |placement, honest, rng| {
                    let root = grow_tree_from(
                        NodeRows::presorted(placement.to_vec(), &data),
                        0,
                        &data,
                        shape,
                        rng,
                        &|node, data, shape, rng| residual_split(node, data, shape, rng, &scores),
                        &|_| Node::leaf(None),
                    );
                    let tree = slots.next().expect("one moment block per tree");
                    for (i, dst) in tree.chunks_exact_mut(stride).enumerate() {
                        if supported[i]
                            && let Some(rows) =
                                supported_leaf(&root, honest.to_vec(), &data, profiles[i])
                        {
                            local_moments(dst, &mut z, &rows, &data, profiles[i], &scale, &scores);
                        }
                    }
                },
            )?;
            Ok::<_, EstimationError>(moments)
        })?;
        let rows_per_group = n.div_ceil(2);
        let half_scale = rows_per_group as f64 / (n - rows_per_group) as f64;
        let points = (0..profiles.len())
            .map(|i| {
                let tree_width = profiles.len() * stride;
                let rows = |bag: usize| {
                    bags[bag]
                        .chunks_exact(tree_width)
                        .map(move |tree| &tree[i * stride..(i + 1) * stride])
                };
                pool_point(&rows, groups, trees_per_group, q, options.slope_ridge, half_scale)
            })
            .collect();
        Ok(GroupedCate { groups, trees_per_group, rows_per_group, points })
    }
}

#[derive(Clone, Copy, Default)]
struct Score {
    ww: f64,
    wy: f64,
}

#[derive(Clone, Copy, Default)]
struct SplitMoment {
    score: Score,
    treated: usize,
}

impl SplitMoment {
    fn add(&mut self, score: Score, treated: bool) {
        self.score.ww += score.ww;
        self.score.wy += score.wy;
        self.treated += usize::from(treated);
    }
}

fn residual_split(
    node: &NodeRows,
    data: &ForestData<'_>,
    shape: TreeShape,
    rng: &mut CausalRng,
    scores: &[Score],
) -> Option<Split> {
    let max_cuts = shape.max_cuts.unwrap_or_else(|| MIN_CUTS.max(node.len().isqrt()));
    let mut best = None;
    let mut best_score = f64::NEG_INFINITY;
    let mut values = Vec::with_capacity(node.len());
    for feature in choose_features(data.p, rng) {
        let order = &node.by_feature[feature];
        let column = &data.x[feature * data.n..][..data.n];
        values.clear();
        values.extend(order.iter().map(|&row| column[ix(row)]));
        let mut total = SplitMoment::default();
        for &row in order {
            let i = ix(row);
            total.add(scores[i], data.t[i] > 0.0);
        }
        let mut left = SplitMoment::default();
        let mut split = 0;
        for threshold in candidate_thresholds(&values, max_cuts) {
            while split < order.len() && values[split] <= threshold {
                let i = ix(order[split]);
                left.add(scores[i], data.t[i] > 0.0);
                split += 1;
            }
            let right_n = order.len() - split;
            let right_treated = total.treated - left.treated;
            if split < shape.min_leaf
                || right_n < shape.min_leaf
                || left.treated < MIN_ARM_ROWS
                || split - left.treated < MIN_ARM_ROWS
                || right_treated < MIN_ARM_ROWS
                || right_n - right_treated < MIN_ARM_ROWS
            {
                continue;
            }
            let left_ww = left.score.ww;
            let right_ww = total.score.ww - left_ww;
            if left_ww <= 0.0 || right_ww <= 0.0 {
                continue;
            }
            let delta = left.score.wy / left_ww - (total.score.wy - left.score.wy) / right_ww;
            let score = (left_ww / total.score.ww) * right_ww * delta.powi(2);
            if score.is_finite() && score > best_score {
                best_score = score;
                best = Some(Split { feature, threshold });
            }
        }
    }
    best
}

fn has_arms(rows: &[Row], data: &ForestData<'_>) -> bool {
    let treated = rows.iter().filter(|&&row| data.t[ix(row)] > 0.0).count();
    treated >= MIN_ARM_ROWS && rows.len() - treated >= MIN_ARM_ROWS
}

fn supported_leaf(
    mut node: &Node,
    mut rows: Vec<Row>,
    data: &ForestData<'_>,
    profile: &[f64],
) -> Option<Vec<Row>> {
    if !has_arms(&rows, data) {
        return None;
    }
    let mut child_rows = Vec::with_capacity(rows.len());
    while let Node::Split { feature, threshold, left, right } = node {
        let go_left = profile[*feature] <= *threshold;
        child_rows.extend(
            rows.iter()
                .copied()
                .filter(|&row| (data.x[*feature * data.n + ix(row)] <= *threshold) == go_left),
        );
        if !has_arms(&child_rows, data) {
            break;
        }
        std::mem::swap(&mut rows, &mut child_rows);
        child_rows.clear();
        node = if go_left { left } else { right };
    }
    Some(rows)
}

fn local_moments(
    dst: &mut [f64],
    z: &mut [f64],
    rows: &[Row],
    data: &ForestData<'_>,
    profile: &[f64],
    scale: &[f64],
    scores: &[Score],
) {
    let q = z.len();
    let (a, b) = dst.split_at_mut(q * q);
    for &row in rows {
        let i = ix(row);
        for (j, (&center, &width)) in profile.iter().zip(scale).enumerate() {
            z[j + 1] = if width > 0.0 { (data.x[j * data.n + i] - center) / width } else { 0.0 };
        }
        for j in 0..q {
            let wz = scores[i].ww * z[j];
            for k in 0..=j {
                a[j * q + k] += wz * z[k];
            }
            b[j] += scores[i].wy * z[j];
        }
    }
    let count = rows.len() as f64;
    for j in 0..q {
        for k in 0..=j {
            a[j * q + k] /= count;
            a[k * q + j] = a[j * q + k];
        }
        b[j] /= count;
    }
    if dst.iter().any(|v| !v.is_finite()) {
        dst.fill(0.0);
    }
}

fn pool_point<'a, I: Iterator<Item = &'a [f64]>>(
    rows: &impl Fn(usize) -> I,
    groups: usize,
    trees_per_group: usize,
    q: usize,
    ridge: f64,
    half_scale: f64,
) -> GroupedCatePoint {
    let mut total = vec![0.0; q * (q + 1)];
    let mut trees = 0;
    for tree in (0..groups).flat_map(rows).filter(|tree| tree[0] > 0.0) {
        trees += 1;
        for (sum, &value) in total.iter_mut().zip(tree) {
            *sum += (value - *sum) / f64::from(trees);
        }
    }
    let missing = GroupedCatePoint { estimate: None, complete_groups: 0, variance: None };
    if trees == 0 {
        return missing;
    }
    let (a, b) = total.split_at_mut(q * q);
    let penalty = ridge * a[0];
    for j in 1..q {
        a[j * q + j] += penalty;
    }
    let Some(chol) = cholesky_spd(a, q) else { return missing };
    let Some(beta) = chol_solve(&chol, q, b) else { return missing };
    let mut unit = vec![0.0; q];
    unit[0] = 1.0;
    let Some(influence) = chol_solve(&chol, q, &unit) else { return missing };
    let leverage = influence[0] * a[0];
    if !beta[0].is_finite() || !leverage.is_finite() || leverage > MAX_INTERCEPT_LEVERAGE {
        return missing;
    }
    let mut point = summarize_groups(
        (0..groups).map(|g| {
            let mut moments = Moments::default();
            for tree in rows(g).filter(|tree| tree[0] > 0.0) {
                let (a, b) = tree.split_at(q * q);
                let mut score = 0.0;
                for j in 0..q {
                    let fitted =
                        a[j * q..][..q].iter().zip(&beta).map(|(a, beta)| a * beta).sum::<f64>();
                    let penalty = if j > 0 { ridge * a[0] * beta[j] } else { 0.0 };
                    score += influence[j] * (b[j] - fitted - penalty);
                }
                if score.is_finite() {
                    moments.push(score);
                }
            }
            moments
        }),
        trees_per_group,
        half_scale,
    );
    point.estimate = Some(beta[0]);
    point
}
