//! Honest causal forest CATE (`CausalForest`).
//!
//! Trees split to maximize treatment-effect heterogeneity; honesty estimates
//! leaf CATEs as an uncentered within-leaf difference in means on a held-out
//! half of each subsample, then predicts those leaf values in-sample. This is
//! not GRF local centering. Learners never choose the adjustment set.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg_attr(
    test,
    allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "test fixtures compare exact constants and index with small literals"
    )
)]

use std::sync::Arc;

use antecedent_core::{
    AssumptionSet, AverageEffectQuery, CausalRng, ExecutionContext, StreamDomain, TargetPopulation,
};
use antecedent_data::{TableView, TabularData};
use antecedent_expr::IdentifiedEstimand;

use crate::adjustment::EffectEstimate;
use crate::arm::TreatmentArm;
use crate::cluster_dml_aipw::DeclaredUnits;
use crate::dml::DmlAte;
use crate::error::EstimationError;
use crate::prepare::{require_adjustment_shaped, validate_ate_query_with_targets};
use crate::propensity::{
    PreparedPropensityProblem, default_propensity_overlap, prepare_propensity_problem_with_registry,
};

mod grouped;
#[cfg(test)]
mod local_linear;
pub use grouped::{GroupedCate, GroupedCatePoint, GroupedCateVariance};
#[cfg(test)]
use local_linear::LocalLinearForestOptions;

const SUBSAMPLE_FRACTION: f64 = 0.5;
/// Floor of the candidate cut count per feature; larger nodes scale it with the node size.
const MIN_CUTS: usize = 16;

/// Native honest causal forest with a cross-fitted AIPW marginal ATE.
///
/// **Clusters.** With a declared independence unit ([`Self::units`]) rows are no longer
/// exchangeable draws, so the forest respects the unit at every stage: each tree is grown on a
/// subsample of whole clusters, honesty splits those clusters (not their rows) between the
/// placement of splits and the estimation of leaf effects, so no cluster informs both, and the
/// marginal ATE is the whole-cluster cross-fitted AIPW score with its cluster-sandwich
/// standard error. The per-row leaf dispersion stays a descriptive measure of effect
/// heterogeneity, not a sampling standard error.
#[derive(Clone, Debug, PartialEq)]
pub struct CausalForest {
    /// Number of trees.
    pub n_trees: usize,
    /// Minimum samples in a child node (both arms still required).
    pub min_leaf: usize,
    /// Maximum tree depth.
    pub max_depth: usize,
    /// Honest sample split (splitting vs estimation).
    pub honesty: bool,
    /// Candidate split cut points per feature at every node. `None` scales the count with the
    /// node size (at least 16, otherwise the square root of the node's rows), so large nodes are
    /// split on a finer histogram.
    pub max_cuts: Option<usize>,
    /// Declared independence unit of the rows. Without a declaration rows are the unit.
    pub units: DeclaredUnits,
}

impl Default for CausalForest {
    fn default() -> Self {
        Self::new()
    }
}

impl CausalForest {
    /// Two hundred honest trees, depth 8, min-leaf 8.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            n_trees: 200,
            min_leaf: 8,
            max_depth: 8,
            honesty: true,
            max_cuts: None,
            units: DeclaredUnits {
                spec: None,
                first: None,
                first_source: None,
                second: None,
                second_source: None,
            },
        }
    }

    /// Declare the independence unit: whole-cluster subsampling, honesty and cross-fitting over
    /// the unit labels set with [`Self::with_cluster_ids`] or [`Self::with_source_cluster_ids`].
    #[must_use]
    pub fn with_cluster_dml(mut self, spec: crate::cluster_dml_aipw::ClusterDml) -> Self {
        self.units.spec = Some(spec);
        self
    }

    /// Cluster label of every analysed row.
    #[must_use]
    pub fn with_cluster_ids(mut self, labels: Vec<u32>) -> Self {
        self.units.first = Some(labels);
        self
    }

    /// Cluster label of every row of the source table.
    #[must_use]
    pub fn with_source_cluster_ids(mut self, labels: Vec<u32>) -> Self {
        self.units.first_source = Some(labels);
        self
    }

    /// Tree count.
    #[must_use]
    pub const fn with_n_trees(mut self, n_trees: usize) -> Self {
        self.n_trees = n_trees;
        self
    }

    /// Minimum child size.
    #[must_use]
    pub const fn with_min_leaf(mut self, min_leaf: usize) -> Self {
        self.min_leaf = min_leaf;
        self
    }

    /// Maximum depth.
    #[must_use]
    pub const fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Fix the number of candidate cut points per feature (`None` scales with node size).
    #[must_use]
    pub const fn with_max_cuts(mut self, max_cuts: Option<usize>) -> Self {
        self.max_cuts = max_cuts;
        self
    }

    /// Honesty (Wager–Athey sample split).
    #[must_use]
    pub const fn with_honesty(mut self, honesty: bool) -> Self {
        self.honesty = honesty;
        self
    }

    /// Prepare the adjustment design for honest CATE trees and the AIPW marginal score.
    ///
    /// # Errors
    ///
    /// Non-adjustment estimand or prepare failure.
    pub fn prepare(
        &self,
        data: &TabularData,
        estimand: &IdentifiedEstimand,
        query: &AverageEffectQuery,
    ) -> Result<PreparedPropensityProblem, EstimationError> {
        require_adjustment_shaped(estimand, "CausalForest requires an adjustment-shaped estimand")?;
        validate_ate_query_with_targets(query)?;
        self.require_row_units()?;
        self.units.check_source_rows(data.row_count())?;
        let mut problem = prepare_propensity_problem_with_registry(
            data,
            estimand,
            query,
            default_propensity_overlap(),
            None,
        )?;
        self.units.declare(
            &mut problem,
            query.outcome_functional == antecedent_core::OutcomeFunctional::Mean,
            default_propensity_overlap(),
        )?;
        Ok(problem)
    }

    /// A forest has one cluster dimension: a dyadic declaration, or labels without a declared
    /// unit, are refused.
    fn require_row_units(&self) -> Result<(), EstimationError> {
        if self.units.has_second() {
            return Err(crate::sampling_weights::unsupported_route(
                "a causal forest has one cluster dimension; a dyadic unit has no whole-cluster \
                 subsample",
            ));
        }
        let labelled = self.units.first.is_some() || self.units.first_source.is_some();
        if labelled != self.units.spec.is_some() {
            return Err(EstimationError::unsupported(
                "causal-forest clusters need both the unit labels and the cluster declaration",
            ));
        }
        Ok(())
    }

    /// The marginal-ATE estimator on the forest's nuisances and units.
    fn marginal(&self, n: usize) -> DmlAte {
        let mut dml = DmlAte::new().with_folds(5.min(n));
        dml.units = self.units.clone();
        dml
    }

    /// Cross-fitted AIPW score table of the marginal ATE [`Self::fit`] reports. That ATE is the
    /// [`DmlAte`] orthogonal AIPW score, so this is [`DmlAte::score_table`] on the same
    /// nuisances; the forest's CATE contributes no score.
    ///
    /// # Errors
    ///
    /// A target other than `AllObserved` or a failed nuisance fit.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled StaticAteDag route, which runs this kernel function with the same inputs"
    )]
    pub fn score_table(
        &self,
        problem: &PreparedPropensityProblem,
        ctx: &ExecutionContext,
    ) -> Result<Option<crate::scores::ScoreTable>, EstimationError> {
        self.score_table_kernel(problem, ctx)
    }

    #[doc(hidden)]
    pub fn score_table_kernel(
        &self,
        problem: &PreparedPropensityProblem,
        ctx: &ExecutionContext,
    ) -> Result<Option<crate::scores::ScoreTable>, EstimationError> {
        if !matches!(problem.target_population, TargetPopulation::AllObserved) {
            return Err(EstimationError::TargetPopulation);
        }
        self.marginal(problem.nrows).score_table_kernel(problem, ctx)
    }

    /// Grow CATE trees and estimate the marginal ATE with cross-fitted AIPW.
    ///
    /// # Errors
    ///
    /// Empty design, a target other than `AllObserved`, or a grow failure.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled StaticAteDag route, which runs this kernel function with the same inputs"
    )]
    pub fn fit(
        &self,
        problem: &PreparedPropensityProblem,
        ctx: &ExecutionContext,
        assumptions: AssumptionSet,
    ) -> Result<EffectEstimate, EstimationError> {
        self.fit_kernel(problem, ctx, assumptions)
    }

    #[doc(hidden)]
    pub fn fit_kernel(
        &self,
        problem: &PreparedPropensityProblem,
        ctx: &ExecutionContext,
        assumptions: AssumptionSet,
    ) -> Result<EffectEstimate, EstimationError> {
        self.fit_internal(problem, ctx, assumptions, None)
    }

    /// Fit the forest and its marginal AIPW estimate with caller-supplied nuisance factories.
    ///
    /// The CATE trees remain native; supplied factories affect the cross-fitted marginal ATE.
    /// # Errors
    /// Returns the same route, factory, fold, prediction and resource errors as DML and the forest.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled StaticAteDag route, which runs this kernel function with the same inputs"
    )]
    pub fn fit_with_factories(
        &self,
        problem: &PreparedPropensityProblem,
        ctx: &ExecutionContext,
        assumptions: AssumptionSet,
        outcome: &dyn antecedent_learn::LearnerFactory,
        treatment: &dyn antecedent_learn::LearnerFactory,
    ) -> Result<EffectEstimate, EstimationError> {
        self.fit_with_factories_kernel(problem, ctx, assumptions, outcome, treatment)
    }

    #[doc(hidden)]
    pub fn fit_with_factories_kernel(
        &self,
        problem: &PreparedPropensityProblem,
        ctx: &ExecutionContext,
        assumptions: AssumptionSet,
        outcome: &dyn antecedent_learn::LearnerFactory,
        treatment: &dyn antecedent_learn::LearnerFactory,
    ) -> Result<EffectEstimate, EstimationError> {
        self.fit_internal(problem, ctx, assumptions, Some((outcome, treatment)))
    }

    fn fit_internal(
        &self,
        problem: &PreparedPropensityProblem,
        ctx: &ExecutionContext,
        assumptions: AssumptionSet,
        factories: Option<(
            &dyn antecedent_learn::LearnerFactory,
            &dyn antecedent_learn::LearnerFactory,
        )>,
    ) -> Result<EffectEstimate, EstimationError> {
        if !matches!(problem.target_population, TargetPopulation::AllObserved) {
            return Err(EstimationError::TargetPopulation);
        }
        if self.n_trees == 0 {
            return Err(EstimationError::data_msg("CausalForest requires at least one tree"));
        }
        if self.min_leaf == 0 || self.max_depth == 0 || self.max_cuts == Some(0) {
            return Err(EstimationError::data_msg(
                "CausalForest min_leaf and max_depth must be ≥ 1",
            ));
        }
        let n = problem.nrows;
        // Trees index rows as `u32`; a larger table would wrap subsample indices.
        if u32::try_from(n).is_err() {
            return Err(EstimationError::data_msg("CausalForest rows exceed u32 index capacity"));
        }
        if n < self.min_leaf.saturating_mul(2) {
            return Err(EstimationError::data_msg(
                "CausalForest needs more complete-case rows than 2 × min_leaf",
            ));
        }
        let p = problem.covariates.len();
        let mut x = vec![0.0; n.saturating_mul(p)];
        for (j, col) in problem.covariates.iter().enumerate() {
            if col.len() != n {
                return Err(EstimationError::data_msg("covariate column length != nrows"));
            }
            x[j * n..(j + 1) * n].copy_from_slice(col.as_ref());
        }
        let y = problem.outcome.as_ref();
        let t = problem.treatment.as_ref();
        if !t.iter().all(|&ti| ti.abs() <= 1e-12 || (ti - 1.0).abs() <= 1e-12) {
            return Err(EstimationError::data_msg(
                "CausalForest requires binary treatment in {0, 1}",
            ));
        }
        self.require_row_units()?;
        let cluster_rows = self
            .units
            .labels(&problem.row_index)?
            .0
            .map(|labels| crate::util::ClusterRows::new(&labels))
            .transpose()?;
        let data = ForestData {
            x: &x,
            n,
            p,
            y,
            t,
            clusters: cluster_rows.as_ref().map(crate::util::ClusterRows::members),
        };
        let shape = TreeShape {
            min_leaf: self.min_leaf,
            max_depth: self.max_depth,
            max_cuts: self.max_cuts,
        };
        let honesty = self.honesty;
        let trees = ctx.map_indexed(self.n_trees, |b, inner| {
            let mut rng = inner.rng.stream_for(
                StreamDomain::Estimate,
                antecedent_core::derive_stream(0xC0F0_0000, b as u64),
            );
            grow_tree(&data, shape, honesty, &mut rng)
        })?;
        let ForestCate { cate, hits, leaf_dispersion, se_complete } =
            aggregate_forest_cate(&trees, &x, n, p);
        // Variation across fitted CATEs is heterogeneity, not sampling
        // uncertainty in the ATE. Use the orthogonal marginal score instead.
        let mut effect = if let Some((outcome, treatment)) = factories {
            self.marginal(n).fit_with_factories_kernel(
                problem,
                ctx,
                assumptions,
                outcome,
                treatment,
            )?
        } else {
            self.marginal(n).fit_kernel(problem, ctx, assumptions)?
        };
        let model = portable_forest(&trees, problem, p);
        model.validate()?;
        effect.heterogeneity.fitted_effect = Some(Arc::new(model));
        if hits.contains(&0.0) {
            return Err(EstimationError::data_msg(
                "CausalForest has no honest two-arm estimate for a row; increase tree count or sample size",
            ));
        }
        Ok(effect
            .with_cate(Some(Arc::from(cate)))
            .with_cate_leaf_dispersion(se_complete.then_some(Arc::from(leaf_dispersion))))
    }
}

/// Portable form of the grown forest: every tree's nodes, averaged at prediction.
fn portable_forest(
    trees: &[Node],
    problem: &PreparedPropensityProblem,
    columns: usize,
) -> crate::FittedEffect {
    let portable_trees = trees
        .iter()
        .map(|tree| {
            let mut nodes = Vec::new();
            tree.portable_nodes(&mut nodes);
            nodes
        })
        .collect();
    let features: Vec<u32> = problem.adjustment_set.iter().map(|v| v.raw()).collect();
    let covariate_columns: Vec<&[f64]> = problem.covariates.iter().map(|c| &c[..]).collect();
    let support = if covariate_columns.len() == features.len() {
        antecedent_learn::EffectSupport::from_rows(&covariate_columns, None)
    } else {
        None
    };
    crate::FittedEffect {
        version: 1,
        features,
        support,
        intercept: false,
        predictor: antecedent_learn::PortablePredictor {
            version: 1,
            columns,
            provenance: antecedent_learn::LearnerProvenance {
                spec: "causal_forest".into(),
                implementation: "antecedent".into(),
                version: env!("CARGO_PKG_VERSION").into(),
            },
            model: antecedent_learn::PredictionMap::Trees {
                trees: portable_trees,
                base: 0.0,
                average: true,
                logistic: false,
                probability: false,
            },
        },
    }
}

/// Per-row forest CATE, its leaf-hit counts, and its standard error.
struct ForestCate {
    cate: Vec<f64>,
    hits: Vec<f64>,
    leaf_dispersion: Vec<f64>,
    /// Every row had at least one tree with a two-sample leaf variance.
    se_complete: bool,
}

/// Average the per-tree leaf CATEs (and honest leaf variances) at every row.
fn aggregate_forest_cate(trees: &[Node], x: &[f64], n: usize, p: usize) -> ForestCate {
    let mut cate = vec![0.0; n];
    let mut hits = vec![0.0; n];
    let mut se_ss = vec![0.0; n];
    let mut se_hits = vec![0.0; n];
    for tree in trees {
        for i in 0..n {
            if let Some(LeafEstimate { cate: tau, se }) = tree.predict_leaf(x, n, p, i) {
                cate[i] += tau;
                hits[i] += 1.0;
                if let Some(leaf_se) = se {
                    se_ss[i] += leaf_se * leaf_se;
                    se_hits[i] += 1.0;
                }
            }
        }
    }
    let mut leaf_dispersion = vec![0.0; n];
    let mut se_complete = true;
    for i in 0..n {
        if hits[i] > 0.0 {
            cate[i] /= hits[i];
        }
        // Sqrt of the mean of honest two-sample leaf variances over trees
        // that had both arms with n≥2. Trees that only return a point
        // (single-observation arm) contribute to the CATE, not the SE.
        if se_hits[i] > 0.0 {
            leaf_dispersion[i] = leaf_dispersion_from_leaf_ses(se_ss[i], se_hits[i]);
        } else {
            se_complete = false;
        }
    }
    ForestCate { cate, hits, leaf_dispersion, se_complete }
}

#[derive(Clone, Debug)]
enum Node {
    Leaf { cate: Option<f64>, se: Option<f64> },
    Split { feature: usize, threshold: f64, left: Box<Node>, right: Box<Node> },
}

impl Node {
    /// The leaf carrying an estimate (or none when an arm is empty).
    fn leaf(estimate: Option<LeafEstimate>) -> Self {
        Self::Leaf { cate: estimate.map(|e| e.cate), se: estimate.and_then(|e| e.se) }
    }

    fn portable_nodes(&self, nodes: &mut Vec<antecedent_learn::PredictionNode>) -> usize {
        use antecedent_learn::PredictionNode;
        let index = nodes.len();
        nodes.push(PredictionNode::Leaf { value: None });
        nodes[index] = match self {
            Self::Leaf { cate, .. } => PredictionNode::Leaf { value: *cate },
            Self::Split { feature, threshold, left, right } => {
                let left = left.portable_nodes(nodes);
                let right = right.portable_nodes(nodes);
                PredictionNode::Split {
                    feature: *feature,
                    threshold: *threshold,
                    inclusive: true,
                    left,
                    right,
                    missing: right,
                }
            }
        };
        index
    }

    fn predict_leaf(&self, x: &[f64], n: usize, p: usize, row: usize) -> Option<LeafEstimate> {
        match self {
            Self::Leaf { cate, se } => cate.map(|tau| LeafEstimate { cate: tau, se: *se }),
            Self::Split { feature, threshold, left, right } => {
                if *feature >= p {
                    return None;
                }
                let v = x[*feature * n + row];
                if v <= *threshold {
                    left.predict_leaf(x, n, p, row)
                } else {
                    right.predict_leaf(x, n, p, row)
                }
            }
        }
    }
}

/// The rows a forest is grown on: column-major covariates (`n × p`) with the outcome and
/// the binary treatment.
#[derive(Clone, Copy)]
struct ForestData<'a> {
    x: &'a [f64],
    n: usize,
    p: usize,
    y: &'a [f64],
    t: &'a [f64],
    /// The rows of each declared cluster, when rows are not the independence unit.
    clusters: Option<&'a [Vec<antecedent_data::GlobalId>]>,
}

/// Stopping rules shared by every tree of the forest.
#[derive(Clone, Copy)]
struct TreeShape {
    min_leaf: usize,
    max_depth: usize,
    max_cuts: Option<usize>,
}

/// Physical row index of the prepared design. [`CausalForest::fit`] checks that the table fits
/// in `u32`, and every tree converts its sampled rows to this type once, at the start of
/// growing, so the split search and the partitioning index columns directly.
type Row = u32;

/// `row` as a slice index; a `u32` index is lossless on every supported target.
#[allow(
    clippy::cast_possible_truncation,
    reason = "u32 to usize is lossless on 32- and 64-bit targets"
)]
const fn ix(row: Row) -> usize {
    row as usize
}

/// Convert sampled row identities to physical indices, refusing an identity outside the table.
fn physical_rows(
    rows: &[antecedent_data::GlobalId],
    n: usize,
) -> Result<Vec<Row>, EstimationError> {
    rows.iter()
        .map(|id| {
            Row::try_from(id.get())
                .ok()
                .filter(|&row| ix(row) < n)
                .ok_or_else(|| EstimationError::data_msg("CausalForest row id exceeds the table"))
        })
        .collect()
}

/// The estimate of one leaf: its treatment-effect difference in means and, with two or more
/// rows in each arm, the standard error of that difference.
#[derive(Clone, Copy, Debug, PartialEq)]
struct LeafEstimate {
    cate: f64,
    se: Option<f64>,
}

/// The slot of an arm in the `[sum, count]` pairs of [`arm_sums`]: treated rows first.
fn arm_slot(treatment: f64) -> usize {
    if TreatmentArm::of(treatment).is_treated() { 0 } else { 2 }
}

/// The rows of one tree node in node order, together with, for every feature, the same rows
/// ordered by that feature's value (ties keep node order). The orders are built once at the
/// root and carried down by stable partitioning, so no node sorts.
struct NodeRows {
    rows: Vec<Row>,
    by_feature: Vec<Vec<Row>>,
}

/// A chosen split: rows with `feature <= threshold` go left.
#[derive(Clone, Copy, Debug)]
struct Split {
    feature: usize,
    threshold: f64,
}

/// Stable partition of `rows` by `goes_left`.
fn partition_rows(rows: &[Row], goes_left: impl Fn(Row) -> bool) -> (Vec<Row>, Vec<Row>) {
    let mut left = Vec::new();
    let mut right = Vec::new();
    for &row in rows {
        if goes_left(row) {
            left.push(row);
        } else {
            right.push(row);
        }
    }
    (left, right)
}

impl NodeRows {
    /// The root node over `rows`, presorting every feature once. A stable sort keeps tied
    /// values in node-row order, which fixes the scan order of the split search.
    fn presorted(rows: Vec<Row>, data: &ForestData<'_>) -> Self {
        let ForestData { x, n, p, .. } = *data;
        let by_feature = (0..p)
            .map(|feature| {
                let column = &x[feature * n..(feature + 1) * n];
                let mut order = rows.clone();
                order.sort_by(|&a, &b| column[ix(a)].total_cmp(&column[ix(b)]));
                order
            })
            .collect();
        Self { rows, by_feature }
    }

    fn len(&self) -> usize {
        self.rows.len()
    }

    /// The two children of this node under `split`; every order stays sorted.
    fn split(&self, data: &ForestData<'_>, split: Split) -> (Self, Self) {
        let ForestData { x, n, .. } = *data;
        let Split { feature, threshold } = split;
        let goes_left = |row: Row| x[feature * n + ix(row)] <= threshold;
        let (left_rows, right_rows) = partition_rows(&self.rows, goes_left);
        let mut left_orders = Vec::with_capacity(self.by_feature.len());
        let mut right_orders = Vec::with_capacity(self.by_feature.len());
        for order in &self.by_feature {
            let (l, r) = partition_rows(order, goes_left);
            left_orders.push(l);
            right_orders.push(r);
        }
        (
            Self { rows: left_rows, by_feature: left_orders },
            Self { rows: right_rows, by_feature: right_orders },
        )
    }
}

fn grow_tree(
    data: &ForestData<'_>,
    shape: TreeShape,
    honesty: bool,
    rng: &mut CausalRng,
) -> Result<Node, EstimationError> {
    let ForestData { n, y, t, clusters, .. } = *data;
    let TreeShape { min_leaf, .. } = shape;
    let (split_idx, est_idx) = if let Some(members) = clusters {
        let (placement, estimation) = cluster_subsample(members, SUBSAMPLE_FRACTION, honesty, rng);
        (physical_rows(&placement, n)?, physical_rows(&estimation, n)?)
    } else {
        let sample = subsample(n, SUBSAMPLE_FRACTION, min_leaf, rng)?;
        if sample.len() < min_leaf.saturating_mul(2) {
            return Ok(Node::leaf(leaf_stat(y, t, &sample)));
        }
        if honesty {
            let mid = sample.len() / 2;
            (sample[..mid].to_vec(), sample[mid..].to_vec())
        } else {
            (sample.clone(), sample)
        }
    };
    let mut root = grow_from(NodeRows::presorted(split_idx, data), 0, data, shape, rng);
    fill_cate(&mut root, &est_idx, data, None);
    Ok(root)
}

/// Rows of a subsample of whole clusters, drawn without replacement: about `frac` of the
/// clusters. With honesty the sampled clusters are halved, one half placing splits and the
/// other estimating leaf effects, so no cluster contributes to both; otherwise both sets are
/// every sampled row.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "frac is in (0, 1], so the rounded count is a non-negative integer no larger than the cluster count; a u64 draw reduced modulo rest is below rest"
)]
fn cluster_subsample(
    members: &[Vec<antecedent_data::GlobalId>],
    frac: f64,
    honesty: bool,
    rng: &mut CausalRng,
) -> (Vec<antecedent_data::GlobalId>, Vec<antecedent_data::GlobalId>) {
    let groups = members.len();
    let mut order: Vec<usize> = (0..groups).collect();
    let want = ((groups as f64) * frac).round() as usize;
    // Honesty needs a cluster on each side.
    let k = want.clamp(2.min(groups), groups);
    for i in 0..k {
        let rest = groups - i;
        let j = i + (rng.next_u64() as usize % rest);
        order.swap(i, j);
    }
    order.truncate(k);
    let rows_of = |clusters: &[usize]| -> Vec<antecedent_data::GlobalId> {
        clusters.iter().flat_map(|&g| members[g].iter().copied()).collect()
    };
    if honesty {
        let (placement, estimation) = order.split_at(k / 2);
        (rows_of(placement), rows_of(estimation))
    } else {
        let all = rows_of(&order);
        (all.clone(), all)
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "frac is in (0, 1], so the rounded count is a non-negative integer no larger than n; a u64 draw reduced modulo rest is below rest"
)]
fn subsample(
    n: usize,
    frac: f64,
    min_leaf: usize,
    rng: &mut CausalRng,
) -> Result<Vec<Row>, EstimationError> {
    let rows = Row::try_from(n)
        .map_err(|_| EstimationError::data_msg("CausalForest rows exceed u32 index capacity"))?;
    let mut idx: Vec<Row> = (0..rows).collect();
    let want = ((n as f64) * frac).round() as usize;
    let k = want.clamp(min_leaf.saturating_mul(2).min(n), n);
    for i in 0..k {
        let rest = n - i;
        let j = i + (rng.next_u64() as usize % rest);
        idx.swap(i, j);
    }
    idx.truncate(k);
    Ok(idx)
}

fn grow_from(
    node: NodeRows,
    depth: usize,
    data: &ForestData<'_>,
    shape: TreeShape,
    rng: &mut CausalRng,
) -> Node {
    grow_tree_from(node, depth, data, shape, rng, &best_split, &|rows| {
        Node::leaf(leaf_stat(data.y, data.t, rows))
    })
}

/// Grow the same stable partitions with a caller-provided split score and leaf payload.
fn grow_tree_from(
    node: NodeRows,
    depth: usize,
    data: &ForestData<'_>,
    shape: TreeShape,
    rng: &mut CausalRng,
    split_at: &impl Fn(&NodeRows, &ForestData<'_>, TreeShape, &mut CausalRng) -> Option<Split>,
    leaf: &impl Fn(&[Row]) -> Node,
) -> Node {
    if depth >= shape.max_depth || node.len() < shape.min_leaf.saturating_mul(2) || data.p == 0 {
        return leaf(&node.rows);
    }
    let Some(split) = split_at(&node, data, shape, rng) else {
        return leaf(&node.rows);
    };
    let (left, right) = node.split(data, split);
    drop(node);
    Node::Split {
        feature: split.feature,
        threshold: split.threshold,
        left: Box::new(grow_tree_from(left, depth + 1, data, shape, rng, split_at, leaf)),
        right: Box::new(grow_tree_from(right, depth + 1, data, shape, rng, split_at, leaf)),
    }
}

/// The split that maximizes the weighted squared difference of the children's effects over a
/// random feature subset, scanning each chosen feature's presorted order.
fn best_split(
    node: &NodeRows,
    data: &ForestData<'_>,
    shape: TreeShape,
    rng: &mut CausalRng,
) -> Option<Split> {
    let ForestData { x, n, p, y, t, .. } = *data;
    let TreeShape { min_leaf, max_cuts, .. } = shape;
    let max_cuts = max_cuts.unwrap_or_else(|| MIN_CUTS.max(node.len().isqrt()));
    let feats = choose_features(p, rng);
    let mut best_score = f64::NEG_INFINITY;
    let mut best: Option<Split> = None;
    let mut values: Vec<f64> = Vec::with_capacity(node.len());
    for &feat in &feats {
        let order = &node.by_feature[feat];
        let column = &x[feat * n..(feat + 1) * n];
        values.clear();
        values.extend(order.iter().map(|&row| column[ix(row)]));
        let cuts = candidate_thresholds(&values, max_cuts);
        let mut total = [0.0; 4];
        for &row in order {
            let i = ix(row);
            let arm = arm_slot(t[i]);
            total[arm] += y[i];
            total[arm + 1] += 1.0;
        }
        let mut left_sums = [0.0; 4];
        let mut split = 0;
        for thr in cuts {
            while split < order.len() && values[split] <= thr {
                let i = ix(order[split]);
                let arm = arm_slot(t[i]);
                left_sums[arm] += y[i];
                left_sums[arm + 1] += 1.0;
                split += 1;
            }
            if split < min_leaf || order.len() - split < min_leaf {
                continue;
            }
            let right_sums = std::array::from_fn(|i| total[i] - left_sums[i]);
            let Some(tl) = tau_from_sums(left_sums) else { continue };
            let Some(tr) = tau_from_sums(right_sums) else { continue };
            let nl = split as f64;
            let nr = (order.len() - split) as f64;
            let nn = (nl + nr).max(1.0);
            let score = (nl * nr / nn.powi(2)) * (tl - tr).powi(2);
            if score > best_score {
                best_score = score;
                best = Some(Split { feature: feat, threshold: thr });
            }
        }
    }
    best
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "the mtry count is ceil(sqrt(p)) for a feature count p, far below usize::MAX, and the u64 draw is reduced modulo the remaining feature range so truncating it on a 32-bit target still yields a valid index"
)]
#[allow(clippy::cast_sign_loss, reason = "ceil(sqrt(p)) of a feature count is non-negative")]
fn choose_features(p: usize, rng: &mut CausalRng) -> Vec<usize> {
    if p == 0 {
        return Vec::new();
    }
    let mut feats: Vec<usize> = (0..p).collect();
    if p <= 4 {
        return feats;
    }
    let mtry = (p as f64).sqrt().ceil() as usize;
    for i in 0..mtry {
        let j = i + (rng.next_u64() as usize % (p - i));
        feats.swap(i, j);
    }
    feats.truncate(mtry);
    feats
}

/// Midpoints between distinct consecutive values of an ascending value list, thinned to at
/// most about `max_cuts` candidates.
fn candidate_thresholds(sorted: &[f64], max_cuts: usize) -> Vec<f64> {
    if sorted.len() < 2 {
        return Vec::new();
    }
    let mut vals: Vec<f64> = sorted.to_vec();
    vals.dedup_by(|a, b| (*a).partial_cmp(&*b) == Some(std::cmp::Ordering::Equal));
    if vals.len() < 2 {
        return Vec::new();
    }
    let mut cuts = Vec::new();
    let gaps = vals.len() - 1;
    let stride = gaps.div_ceil(max_cuts).max(1);
    let mut i = 0;
    while i < gaps {
        let lower = vals[i];
        let upper = vals[i + 1];
        let midpoint = 0.5 * lower + 0.5 * upper;
        cuts.push(if midpoint >= upper { lower } else { midpoint.max(lower) });
        i += stride;
    }
    cuts
}

fn fill_cate(node: &mut Node, rows: &[Row], data: &ForestData<'_>, parent: Option<LeafEstimate>) {
    fill_honest::<true>(node, rows, data, parent);
}

fn fill_honest<const DISPERSION: bool>(
    node: &mut Node,
    rows: &[Row],
    data: &ForestData<'_>,
    parent: Option<LeafEstimate>,
) {
    let ForestData { x, n, p, y, t, .. } = *data;
    let own = if DISPERSION {
        leaf_stat(y, t, rows)
    } else {
        tau_from_sums(arm_sums(y, t, rows)).map(|cate| LeafEstimate { cate, se: None })
    };
    if !DISPERSION && own.is_none() {
        // Descendants use subsets of these honest rows. If either arm is absent,
        // every descendant has the same ancestor fallback.
        *node = Node::leaf(parent);
        return;
    }
    let honest = own.or(parent);
    match node {
        Node::Leaf { cate, se } => {
            *cate = honest.map(|h| h.cate);
            *se = honest.and_then(|h| h.se);
        }
        Node::Split { feature, threshold, left, right } => {
            if *feature >= p {
                return;
            }
            let (feature, threshold) = (*feature, *threshold);
            let (l, r) = partition_rows(rows, |row| x[feature * n + ix(row)] <= threshold);
            fill_honest::<DISPERSION>(left, &l, data, honest);
            fill_honest::<DISPERSION>(right, &r, data, honest);
        }
    }
}

fn arm_sums(y: &[f64], t: &[f64], rows: &[Row]) -> [f64; 4] {
    let mut sums = [0.0; 4];
    for &row in rows {
        let i = ix(row);
        let arm = arm_slot(t[i]);
        sums[arm] += y[i];
        sums[arm + 1] += 1.0;
    }
    sums
}

fn tau_from_sums([s1, n1, s0, n0]: [f64; 4]) -> Option<f64> {
    if n1 < 1.0 || n0 < 1.0 { None } else { Some(s1 / n1 - s0 / n0) }
}

/// The difference in arm means of `rows` and, with at least two rows in each arm, its standard
/// error; `None` when either arm is empty.
fn leaf_stat(y: &[f64], t: &[f64], rows: &[Row]) -> Option<LeafEstimate> {
    let [s1, n1, s0, n0] = arm_sums(y, t, rows);
    let tau = tau_from_sums([s1, n1, s0, n0])?;
    if n1 < 2.0 || n0 < 2.0 {
        return Some(LeafEstimate { cate: tau, se: None });
    }
    // Two-pass sums of squares about each arm's mean: the raw second moment minus n·mean² loses
    // every digit of the variance once the outcome sits far from zero.
    let (m1, m0) = (s1 / n1, s0 / n0);
    let mut q1 = 0.0;
    let mut q0 = 0.0;
    for &row in rows {
        let i = ix(row);
        if TreatmentArm::of(t[i]).is_treated() {
            q1 += (y[i] - m1) * (y[i] - m1);
        } else {
            q0 += (y[i] - m0) * (y[i] - m0);
        }
    }
    let v1 = q1 / (n1 - 1.0);
    let v0 = q0 / (n0 - 1.0);
    let var = v1.max(0.0) / n1 + v0.max(0.0) / n0;
    Some(LeafEstimate { cate: tau, se: var.is_finite().then_some(var.sqrt()) })
}

/// Leaf-dispersion diagnostic from summed leaf SEs: `sqrt(mean of leaf variances)`.
///
/// `se_ss` accumulates `leaf_se²` and `se_hits` counts trees that supplied an SE.
fn leaf_dispersion_from_leaf_ses(se_ss: f64, se_hits: f64) -> f64 {
    (se_ss / se_hits).max(0.0).sqrt()
}

#[cfg(test)]
mod tests {
    mod measurement;

    #[test]
    fn threshold_candidates_keep_small_and_adjacent_finite_values() {
        use super::candidate_thresholds;
        let values = [0.0, 1e-15, 2e-15, 3e-15];
        let cuts = candidate_thresholds(&values, 10);
        assert_eq!(cuts.len(), 3);
        assert!(
            cuts.iter().zip(values.windows(2)).all(|(cut, pair)| *cut >= pair[0] && *cut < pair[1])
        );
        let upper = f64::from_bits(1.0_f64.to_bits() + 1);
        assert_eq!(candidate_thresholds(&[1.0, upper], 10), vec![1.0]);
        let extreme = candidate_thresholds(&[-f64::MAX, -f64::MAX / 2.0, f64::MAX], 10);
        assert_eq!(extreme.len(), 2);
        assert!(extreme[0].is_finite() && extreme[0] >= -f64::MAX && extreme[0] < -f64::MAX / 2.0);
        assert!(extreme[1].is_finite() && extreme[1] >= -f64::MAX / 2.0 && extreme[1] < f64::MAX);
    }

    use std::sync::Arc;

    use antecedent_core::{
        AverageEffectQuery, CausalSchemaBuilder, ExecutionContext, MeasurementSpec, RoleHint,
        SmallRoleSet, ValueType, VariableId,
    };
    use antecedent_data::{
        Float64Column, OwnedColumn, OwnedColumnarStorage, TabularData, ValidityBitmap,
    };
    use antecedent_expr::{ExprId, IdentifiedEstimand};
    use antecedent_kernels::standard_normal;

    use super::*;

    #[test]
    fn honest_leaf_never_reuses_split_outcomes() {
        let mut node = Node::Leaf { cate: Some(999.0), se: None };
        let data = ForestData { x: &[], n: 1, p: 0, y: &[10.0], t: &[1.0], clusters: None };
        fill_cate(&mut node, &[0], &data, None);
        assert!(node.predict_leaf(&[], 1, 0, 0).is_none());
        let parent = LeafEstimate { cate: 2.0, se: Some(0.5) };
        fill_cate(&mut node, &[0], &data, Some(parent));
        assert_eq!(node.predict_leaf(&[], 1, 0, 0), Some(parent));
    }

    #[test]
    fn presorted_orders_are_stable_and_survive_a_split() {
        // Rows 0..6 carry feature values with ties; the node lists them out of table order.
        let x = [3.0, 1.0, 2.0, 1.0, 3.0, 2.0];
        let (y, t) = ([0.0; 6], [0.0; 6]);
        let data = ForestData { x: &x, n: 6, p: 1, y: &y, t: &t, clusters: None };
        let node = NodeRows::presorted(vec![5, 0, 3, 1, 4, 2], &data);
        // Tied values keep node order: value 1 -> rows 3, 1; value 2 -> 5, 2; value 3 -> 0, 4.
        assert_eq!(node.by_feature[0], [3, 1, 5, 2, 0, 4]);
        let (left, right) = node.split(&data, Split { feature: 0, threshold: 2.0 });
        assert_eq!(left.rows, [5, 3, 1, 2]);
        assert_eq!(left.by_feature[0], [3, 1, 5, 2]);
        assert_eq!(right.rows, [0, 4]);
        assert_eq!(right.by_feature[0], [0, 4]);
    }

    fn interaction_scm(n: usize, seed: u64) -> (TabularData, IdentifiedEstimand, Vec<f64>) {
        let mut rng =
            ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Estimate, 0x51u64);
        let mut z = vec![0.0; n];
        let mut t = vec![0.0; n];
        let mut y = vec![0.0; n];
        for i in 0..n {
            let zi = standard_normal(&mut rng);
            let p = antecedent_kernels::sigmoid(-0.3 + 0.6 * zi);
            let ti = if rng.next_f64() < p { 1.0 } else { 0.0 };
            z[i] = zi;
            t[i] = ti;
            y[i] = (1.0 + zi) * ti + 0.4 * zi + standard_normal(&mut rng) * 0.4;
        }
        let mut b = CausalSchemaBuilder::new();
        b.add_variable(
            "t",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::TreatmentCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        b.add_variable(
            "y",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        b.add_variable(
            "z",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        let schema = b.build().unwrap();
        let cols = vec![
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(0),
                    Arc::from(t),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(1),
                    Arc::from(y),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(2),
                    Arc::from(z.clone()),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            ),
        ];
        let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
        (
            TabularData::new(storage),
            IdentifiedEstimand::backdoor(
                "backdoor.adjustment",
                Arc::from([VariableId::from_raw(2)]),
                ExprId::from_raw(0),
            ),
            z,
        )
    }

    #[test]
    fn grouped_cate_is_thread_deterministic_without_changing_the_default_fit() {
        let (data, estimand, _) = interaction_scm(500, 7);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let estimator = CausalForest::new().with_n_trees(80).with_max_depth(4);
        let prepared = estimator.prepare(&data, &estimand, &query).unwrap();
        let serial = ExecutionContext::for_tests(2);
        let mut parallel = ExecutionContext::for_tests(2)
            .with_admission(antecedent_core::execution::AdmissionPool::fixed(4, u64::MAX));
        parallel.parallelism =
            antecedent_core::Parallelism::bounded(std::num::NonZeroU32::new(4).unwrap());
        let legacy_bytes = |effect: EffectEstimate| {
            let model = effect.heterogeneity.fitted_effect.unwrap();
            let cate = effect.heterogeneity.cate.unwrap();
            let dispersion = effect.heterogeneity.cate_leaf_dispersion.unwrap();
            serde_json::to_vec(&(model.as_ref(), cate.as_ref(), dispersion.as_ref())).unwrap()
        };
        let default_before =
            legacy_bytes(estimator.fit_kernel(&prepared, &serial, AssumptionSet::new()).unwrap());
        let profiles: &[&[f64]] = &[&[-0.75], &[0.0], &[0.75]];
        let first = estimator.grouped_cate(&prepared, profiles, 4, &serial).unwrap();
        let second = estimator.grouped_cate(&prepared, profiles, 4, &parallel).unwrap();
        assert_eq!((first.groups, first.trees_per_group, first.rows_per_group), (20, 4, 250));
        let bits = |report: GroupedCate| {
            report
                .points
                .into_iter()
                .map(|point| {
                    let variance = point.variance.unwrap();
                    assert_eq!(point.complete_groups, 20);
                    (
                        [
                            point.estimate.unwrap().to_bits(),
                            variance.between_group_variance.to_bits(),
                            variance.within_group_noise.to_bits(),
                            variance.sampling_variance.to_bits(),
                        ],
                        variance.candidate_standard_error().map(f64::to_bits),
                    )
                })
                .collect::<Vec<_>>()
        };
        let reference =
            estimator.grouped_cate_inner::<true>(&prepared, profiles, 4, &serial).unwrap();
        assert_eq!(bits(first), bits(reference.clone()));
        assert_eq!(bits(second), bits(reference));
        assert_eq!(
            default_before,
            legacy_bytes(estimator.fit_kernel(&prepared, &serial, AssumptionSet::new()).unwrap())
        );
    }

    #[test]
    fn grouped_cate_refuses_unsupported_shapes_and_independence_units() {
        let (data, estimand, _) = interaction_scm(100, 8);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let estimator = CausalForest::new().with_n_trees(12);
        let mut prepared = estimator.prepare(&data, &estimand, &query).unwrap();
        let ctx = ExecutionContext::for_tests(3);
        assert!(estimator.grouped_cate(&prepared, &[&[0.0]], 5, &ctx).is_err());
        assert!(estimator.grouped_cate(&prepared, &[&[]], 4, &ctx).is_err());
        assert!(estimator.grouped_cate(&prepared, &[&[f64::NAN]], 4, &ctx).is_err());
        assert!(
            estimator
                .clone()
                .with_honesty(false)
                .grouped_cate(&prepared, &[&[0.0]], 4, &ctx)
                .is_err()
        );
        let design_only_budget = (prepared.nrows * size_of::<f64>()) as u64;
        let tight_ctx = ctx.clone().with_admission(
            antecedent_core::execution::AdmissionPool::fixed(1, design_only_budget),
        );
        assert!(matches!(
            estimator.grouped_cate(&prepared, &[&[0.0]], 4, &tight_ctx),
            Err(EstimationError::ResampleBuffer(crate::ResampleBufferFault::DrawBufferAdmission(
                _
            )))
        ));
        prepared.fold_units = Some(Arc::from(vec![0; prepared.nrows]));
        assert!(estimator.grouped_cate(&prepared, &[&[0.0]], 4, &ctx).is_err());
    }

    #[test]
    #[ignore = "measurement: release benchmark for experimental grouped CATE coverage and runtime"]
    #[allow(
        clippy::too_many_lines,
        reason = "coverage and alternating timing share the configuration"
    )]
    fn grouped_cate_coverage_and_runtime() {
        use std::{hint::black_box, time::Instant};

        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let estimator = CausalForest::new().with_n_trees(200).with_max_depth(6);
        let trees_per_group = 4;
        let points = [-0.75, 0.0, 0.75];
        let values = points.map(|x| [x]);
        let profiles = values.each_ref().map(<[f64; 1]>::as_slice);
        let repetitions = 128;
        for (scenario, slope) in [("constant", 0.0), ("heterogeneous", 1.0)] {
            let (mut measured, mut covered) = ([0; 3], [0; 3]);
            let (mut bias, mut squared_errors, mut width) = ([0.0; 3], [0.0; 3], [0.0; 3]);
            for replicate in 0..repetitions {
                let (data, estimand, z) = interaction_scm(800, 700_000 + replicate);
                let mut prepared = estimator.prepare(&data, &estimand, &query).unwrap();
                if slope == 0.0 {
                    prepared.outcome = prepared
                        .outcome
                        .iter()
                        .zip(z.iter().zip(prepared.treatment.iter()))
                        .map(|(y, (x, t))| y - x * t)
                        .collect();
                }
                let ctx = ExecutionContext::for_tests(800_000 + replicate);
                let result =
                    estimator.grouped_cate(&prepared, &profiles, trees_per_group, &ctx).unwrap();
                for (j, point) in result.points.into_iter().enumerate() {
                    let error = point.estimate.unwrap() - (1.0 + slope * points[j]);
                    bias[j] += error;
                    squared_errors[j] += error * error;
                    if let Some(se) = point
                        .variance
                        .and_then(super::grouped::GroupedCateVariance::candidate_standard_error)
                    {
                        measured[j] += 1;
                        covered[j] += usize::from(error.abs() <= 1.959_963_984_540_054 * se);
                        width[j] += 2.0 * 1.959_963_984_540_054 * se;
                    }
                }
            }
            eprintln!("{scenario} scenario, {repetitions} repetitions, n=800");
            for (j, x) in points.into_iter().enumerate() {
                eprintln!(
                    "x={x:+.2} covered {}/{} offered ({} total), bias {:.4}, RMSE {:.4}, average width {:.4}",
                    covered[j],
                    measured[j],
                    repetitions,
                    bias[j] / repetitions as f64,
                    (squared_errors[j] / repetitions as f64).sqrt(),
                    width[j] / f64::from(measured[j]),
                );
            }
        }

        let (data, estimand, _) = interaction_scm(4_000, 900_000);
        let prepared = estimator.prepare(&data, &estimand, &query).unwrap();
        let ctx = ExecutionContext::for_tests(900_001);
        let x: Vec<_> = prepared.covariates.iter().flat_map(|col| col.iter().copied()).collect();
        let forest_data = ForestData {
            x: &x,
            n: prepared.nrows,
            p: prepared.covariates.len(),
            y: &prepared.outcome,
            t: &prepared.treatment,
            clusters: None,
        };
        let shape = TreeShape {
            min_leaf: estimator.min_leaf,
            max_depth: estimator.max_depth,
            max_cuts: estimator.max_cuts,
        };
        let plain = || {
            ctx.map_indexed(estimator.n_trees, |b, inner| {
                let mut rng = inner.rng.stream_for(
                    StreamDomain::Estimate,
                    antecedent_core::derive_stream(0xC0F0_0000, b as u64),
                );
                let tree = grow_tree(&forest_data, shape, true, &mut rng)?;
                Ok::<_, EstimationError>(
                    profiles.map(|row| tree.predict_leaf(row, 1, forest_data.p, 0)),
                )
            })
            .unwrap()
        };
        let grouped =
            || estimator.grouped_cate(&prepared, &profiles, trees_per_group, &ctx).unwrap();
        black_box(plain());
        black_box(grouped());
        let (mut plain_ms, mut grouped_ms) = (Vec::new(), Vec::new());
        for index in 0..9 {
            for ordinary in [index % 2 == 0, index % 2 != 0] {
                let start = Instant::now();
                if ordinary {
                    black_box(plain());
                    plain_ms.push(start.elapsed().as_secs_f64() * 1_000.0);
                } else {
                    black_box(grouped());
                    grouped_ms.push(start.elapsed().as_secs_f64() * 1_000.0);
                }
            }
        }
        plain_ms.sort_by(f64::total_cmp);
        grouped_ms.sort_by(f64::total_cmp);
        eprintln!(
            "n=4000, 200 trees, 3 fixed profiles, single-thread: plain {:.3} ms ({plain_ms:?}), grouped {:.3} ms ({grouped_ms:?})",
            plain_ms[4], grouped_ms[4],
        );
    }

    #[test]
    fn caller_factories_match_builtin_marginal_and_native_forest() {
        use antecedent_learn::{PredictionTask, resolve_for};
        let (data, estimand, _) = interaction_scm(500, 7);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let estimator = CausalForest::new().with_n_trees(80).with_max_depth(4).with_min_leaf(8);
        let prep = estimator.prepare(&data, &estimand, &query).unwrap();
        let defaults = DmlAte::new();
        let outcome = resolve_for(defaults.outcome, PredictionTask::Regression).unwrap();
        let treatment = resolve_for(defaults.treatment, PredictionTask::BinaryProbability).unwrap();
        let ctx = ExecutionContext::for_tests(2);
        let expected = estimator.fit_kernel(&prep, &ctx, AssumptionSet::new()).unwrap();
        let actual = estimator
            .fit_with_factories_kernel(
                &prep,
                &ctx,
                AssumptionSet::new(),
                outcome.as_ref(),
                treatment.as_ref(),
            )
            .unwrap();
        assert!((actual.ate - expected.ate).abs() < 1e-12);
        assert_eq!(actual.heterogeneity.cate, expected.heterogeneity.cate);
    }

    #[test]
    fn interaction_recovers_monotone_cate() {
        let (data, estimand, z) = interaction_scm(500, 7);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let est = CausalForest::new().with_n_trees(80).with_max_depth(4).with_min_leaf(8);
        let prep = est.prepare(&data, &estimand, &query).unwrap();
        let effect =
            est.fit_kernel(&prep, &ExecutionContext::for_tests(2), AssumptionSet::new()).unwrap();
        let cate = effect.heterogeneity.cate.as_ref().expect("cate");
        assert_eq!(cate.len(), z.len());
        let model = effect.heterogeneity.fitted_effect.as_ref().expect("portable forest");
        let predicted = model
            .predict(&prep.adjustment_set, &[&z], z.len(), &ExecutionContext::for_tests(2))
            .unwrap();
        assert_eq!(predicted.as_slice(), cate.as_ref());
        assert!(effect.se_analytic() > 0.0);
        assert!(effect.scores.influence.as_ref().unwrap().iter().sum::<f64>().abs() < 1e-8);
        let mut pairs: Vec<(f64, f64)> =
            z.iter().zip(cate.iter()).map(|(&zi, &c)| (zi, c)).collect();
        pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let q = pairs.len() / 4;
        let lo = pairs[..q].iter().map(|p| p.1).sum::<f64>() / q as f64;
        let hi = pairs[3 * q..].iter().map(|p| p.1).sum::<f64>() / (pairs.len() - 3 * q) as f64;
        assert!(hi > lo + 0.15, "cate should rise with z: lo={lo} hi={hi}");
        assert!(effect.heterogeneity.cate_se.is_none(), "a forest publishes no pointwise SE");
        let se =
            effect.heterogeneity.cate_leaf_dispersion.as_ref().expect("honest leaf dispersion");
        assert_eq!(se.len(), cate.len());
        assert!(se.iter().all(|&s| s.is_finite() && s >= 0.0));
        assert!(se.iter().any(|&s| s > 0.0));
    }
    #[test]
    fn honest_cluster_subsample_never_puts_a_cluster_on_both_sides() {
        let members: Vec<Vec<antecedent_data::GlobalId>> = (0..12u64)
            .map(|g| (g * 5..g * 5 + 5).map(antecedent_data::GlobalId::new).collect())
            .collect();
        let owner = |row: antecedent_data::GlobalId| row.get() / 5;
        let mut rng = ExecutionContext::for_tests(5).rng.stream_for(StreamDomain::Estimate, 1);
        for _ in 0..50 {
            let (placement, estimation) = cluster_subsample(&members, 0.5, true, &mut rng);
            let side = |rows: &[antecedent_data::GlobalId]| -> std::collections::BTreeSet<u64> {
                rows.iter().map(|r| owner(*r)).collect()
            };
            let (p, e) = (side(&placement), side(&estimation));
            assert!(p.is_disjoint(&e), "a cluster informs both splitting and estimation");
            assert_eq!(p.len() + e.len(), 6, "about half the clusters are sampled");
            // Whole clusters only.
            assert_eq!(placement.len(), 5 * p.len());
            assert_eq!(estimation.len(), 5 * e.len());
        }
        let (all_a, all_b) = cluster_subsample(&members, 0.5, false, &mut rng);
        assert_eq!(all_a, all_b);
        assert_eq!(all_a.len() % 5, 0);
    }
}
