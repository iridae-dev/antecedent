//! Population retargeting from a frozen AIPW score table.
//!
//! `θ_a = Σ w_i φ_i^a / Σ w_i` with no refit. Valid only when `w` is a
//! function of the certified adjustment set (`depends_on` is declared).
//! Treatment, intervened coordinates, and their descendants are refused.
//! Weighted overlap failure is a support refusal, not a hard error.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg_attr(
    test,
    allow(
        clippy::cast_possible_truncation,
        reason = "test fixtures compare exact constants and index with small literals"
    )
)]

use std::sync::Arc;

use antecedent_core::{Diagnostic, DiagnosticKind, DiagnosticSeverity, VariableId};
use antecedent_graph::{Admg, BitSet, Dag, DenseNodeId, GraphWorkspace, NodeRef};

use crate::crossfit_aipw::{WeightedSupport, weighted_support};
use crate::error::{EstimationError, ExactF64, RefusalFields};
use crate::joint_if::{JointCovariance, monotone_decreasing};
use crate::scores::{LinearContrast, ScoreSummary, ScoreTable};

/// Minimum Kish `n_eff` per arm under target weights.
pub(crate) const MIN_WEIGHTED_ARM_N_EFF: f64 = 10.0;

/// Largest target-weighted share of rows whose raw held-out propensity lies outside the
/// applied clip band `[clip, 1 − clip]` (default `DEFAULT_PROPENSITY_CLIP`) for weighted
/// overlap to pass.
/// Such rows are the ones whose inverse-probability weight a clipped fit changes by a factor
/// of at least the clip's reciprocal; a target concentrated on them is not supported.
pub(crate) const MAX_EXTREME_PROPENSITY_SHARE: f64 = 0.10;

/// The one weighted-overlap gate shared by the score-table and legacy supports: per-arm Kish
/// counts, the raw propensity range (when propensities were supplied), and the target-weighted
/// share of extreme propensities.
pub(crate) fn overlap_gate(
    n_eff_by_arm: &[f64],
    min_n_eff: f64,
    range: Option<(f64, f64)>,
    range_required: bool,
    extreme_share: f64,
) -> bool {
    !n_eff_by_arm.is_empty()
        && n_eff_by_arm.iter().all(|&n| n >= min_n_eff)
        && (!range_required || range.is_some())
        && range.is_none_or(|(lo, hi)| lo > 1e-6 && hi < 1.0 - 1e-6)
        && extreme_share <= MAX_EXTREME_PROPENSITY_SHARE
}

/// Target-weighted share of rows (over `w > 0`) with any listed propensity outside the
/// `[clip, 1 − clip]` band. `columns` yields one propensity slice per score column.
pub(crate) fn extreme_propensity_share<'a>(
    columns: impl Iterator<Item = &'a [f64]>,
    weights: &[f64],
    clip: f64,
) -> f64 {
    let mass: f64 = weights.iter().filter(|w| **w > 0.0).sum();
    if mass <= 0.0 {
        return 0.0;
    }
    let (lo, hi) = (clip, 1.0 - clip);
    let columns: Vec<&[f64]> = columns.collect();
    let extreme: f64 = weights
        .iter()
        .enumerate()
        .filter(|(_, w)| **w > 0.0)
        .filter(|(i, _)| columns.iter().any(|c| c.get(*i).is_some_and(|&p| p < lo || p > hi)))
        .map(|(_, w)| *w)
        .sum();
    extreme / mass
}

/// Why retargeting was refused.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RetargetRefusal {
    /// `depends_on` names the treatment, an intervened coordinate, or a descendant.
    IllegalDependence,
    /// `depends_on` is not a subset of the certified adjustment set.
    OutsideAdjustmentSet,
    /// Weighted overlap / effective sample size failed.
    WeightedOverlap,
    /// Descendant closure cannot be computed without a directed graph.
    DescendantClosureUnavailable,
    /// Nonconstant weights were supplied with an empty `depends_on`.
    UndeclaredNonconstantWeights,
}

impl RetargetRefusal {
    /// Stable support-matrix / error token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IllegalDependence => {
                "retarget depends_on must not include the treatment, an intervened coordinate, or a descendant"
            }
            Self::OutsideAdjustmentSet => {
                "retarget weights must be a function of the certified adjustment set"
            }
            Self::WeightedOverlap => {
                "retarget refused: weighted overlap failed under the declared target weights"
            }
            Self::DescendantClosureUnavailable => {
                "retarget depends_on descendant closure requires a directed graph (DAG or ADMG); refusing rather than skipping the descendant check"
            }
            Self::UndeclaredNonconstantWeights => {
                "nonempty depends_on is required for nonconstant target weights"
            }
        }
    }
    /// Structured diagnostics of this refusal: stage, a short reason and the remedy. None of
    /// them needs a fitted score, so the numeric entries stay absent (see
    /// [`weighted_overlap_fields`] for the overlap figures a failed support gate measured).
    #[must_use]
    pub fn fields(self) -> RefusalFields {
        let (reason, remedy) = match self {
            Self::IllegalDependence => (
                "weights_depend_on_treatment_or_descendant",
                "declare depends_on over adjustment-set columns that are neither the treatment, \
                 an intervened coordinate, nor a descendant of either",
            ),
            Self::OutsideAdjustmentSet => (
                "weights_outside_adjustment_set",
                "restrict depends_on to columns of the certified adjustment set",
            ),
            Self::WeightedOverlap => (
                "weighted_overlap_failed",
                "declare target weights that both arms of the plan's scores support",
            ),
            Self::DescendantClosureUnavailable => (
                "descendant_closure_unavailable",
                "supply a directed graph (DAG or ADMG) so the descendant check can run",
            ),
            Self::UndeclaredNonconstantWeights => (
                "undeclared_nonconstant_weights",
                "declare depends_on for nonconstant weights, or pass constant weights",
            ),
        };
        RefusalFields {
            stage: Some("retarget".to_string()),
            reason: Some(reason.to_string()),
            remedy: Some(remedy.to_string()),
            ..RefusalFields::default()
        }
    }

    /// The refusal as an estimator error: the same message as [`Self::as_str`], carrying
    /// [`Self::fields`].
    pub(crate) fn error(self) -> EstimationError {
        EstimationError::unsupported_with_fields(self.as_str(), self.fields())
    }
}

/// Structured diagnostics of a failed weighted-overlap gate on `table`'s support under the
/// target `weights`; see [`weighted_support_fields`]. The propensity quantiles are those of the
/// finite raw held-out propensities of rows the target weights (`w > 0`), over every score
/// column; a table that holds no propensities (or no such row) reports none.
#[must_use]
pub fn weighted_overlap_fields(
    table: &ScoreTable,
    weights: &[f64],
    support: &WeightedSupport,
) -> RefusalFields {
    // The arms `support.n_eff_by_arm` is ordered by: the table's observed arms, or the binary
    // pair when the support came from a raw treatment column.
    let arms: Vec<u32> = if table.observed_arm.len() == table.n_rows {
        table
            .columns
            .iter()
            .map(|c| c.arm)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect()
    } else {
        vec![0, 1]
    };
    let mut fields = weighted_support_fields(&arms, support);
    if table.observed_arm.len() == table.n_rows && weights.len() == table.n_rows {
        let mut scores: Vec<f64> = table
            .propensities
            .chunks(table.n_rows.max(1))
            .flat_map(|column| column.iter().zip(weights))
            .filter(|(p, w)| **w > 0.0 && p.is_finite())
            .map(|(p, _)| *p)
            .collect();
        scores.sort_by(f64::total_cmp);
        fields.propensity_quantiles = crate::overlap::nearest_rank_quantiles(&scores);
    }
    fields
}

/// Structured diagnostics of a failed weighted-overlap gate: per-arm Kish `n_eff` (`arms`
/// names the arms `support.n_eff_by_arm` is ordered by) and the raw propensity range under
/// the target weights, plus which condition failed. An arm count is reported only for arms
/// the support measured, and the propensity extrema only when propensities were supplied; an
/// entry the support did not compute stays absent (never zero). [`WeightedSupport`] holds no
/// quantiles; [`weighted_overlap_fields`] adds them from the table.
#[must_use]
pub fn weighted_support_fields(arms: &[u32], support: &WeightedSupport) -> RefusalFields {
    let labels: Vec<String> = arms
        .iter()
        .map(|&arm| match (arm, arms.len()) {
            (0, 2) => "control".to_string(),
            (1, 2) => "active".to_string(),
            _ => format!("arm {arm}"),
        })
        .collect();
    let arm_ess: Vec<(String, ExactF64)> = support
        .n_eff_by_arm
        .iter()
        .enumerate()
        .map(|(i, &n)| (labels.get(i).cloned().unwrap_or_else(|| format!("arm {i}")), ExactF64(n)))
        .collect();
    let reason = if arm_ess.is_empty() {
        "arm_support_not_computed"
    } else if arm_ess.iter().any(|(_, n)| n.0 < MIN_WEIGHTED_ARM_N_EFF) {
        "arm_effective_sample_size_below_minimum"
    } else if support.propensity_range.is_none() {
        "propensity_range_unavailable"
    } else if support.propensity_range.is_some_and(|(lo, hi)| lo <= 1e-6 || hi >= 1.0 - 1e-6) {
        "propensity_range_touches_zero_or_one"
    } else {
        "extreme_propensity_share_above_limit"
    };
    RefusalFields {
        reason: Some(reason.to_string()),
        arm_ess,
        propensity_min: support.propensity_range.map(|(lo, _)| ExactF64(lo)),
        propensity_max: support.propensity_range.map(|(_, hi)| ExactF64(hi)),
        ..RetargetRefusal::WeightedOverlap.fields()
    }
}

/// Directed-edge descendant queries. Bidirected and circle marks are ignored.
pub trait DirectedAncestry {
    /// Nodes in dense order.
    fn nodes(&self) -> &[NodeRef];
    /// Directed descendants of `nodes`, including `nodes` themselves.
    fn descendants_of(&self, nodes: &[DenseNodeId], out: &mut BitSet, ws: &mut GraphWorkspace);
}

impl DirectedAncestry for Dag {
    fn nodes(&self) -> &[NodeRef] {
        Dag::nodes(self)
    }

    fn descendants_of(&self, nodes: &[DenseNodeId], out: &mut BitSet, ws: &mut GraphWorkspace) {
        Dag::descendants_of(self, nodes, out, ws);
    }
}

impl DirectedAncestry for Admg {
    fn nodes(&self) -> &[NodeRef] {
        Admg::nodes(self)
    }

    fn descendants_of(&self, nodes: &[DenseNodeId], out: &mut BitSet, ws: &mut GraphWorkspace) {
        Admg::descendants_of(self, nodes, out, ws);
    }
}

/// Result of `plan.retarget(weights, depends_on)`.
#[derive(Clone, Debug, PartialEq)]
pub struct RetargetResult {
    /// Per-column `E_Q[μ_a(X)]` (and per-threshold `F_a` / exceedance).
    pub summary: ScoreSummary,
    /// Arm 1 minus arm 0 for means or one scalar exceedance threshold.
    /// A threshold grid has no single scalar contrast.
    pub contrast: Option<LinearContrast>,
    /// Joint IF covariance (same object as `summary.covariance`).
    pub covariance: JointCovariance,
    /// Weighted support (per-arm `n_eff`, propensity range under `w`).
    pub support: WeightedSupport,
    /// Declared weight parents.
    pub depends_on: Arc<[VariableId]>,
    /// Whether monotone rearrangement was applied to an exceedance grid.
    pub monotone_rearranged: bool,
    /// Diagnostics (rearrangement, overlap).
    pub diagnostics: Vec<Diagnostic>,
    /// `Some(df)` when [`Self::covariance`] and [`Self::contrast`] were replaced by their
    /// cluster-summed counterparts (cluster-DML score table, labels declared on the plan);
    /// `df` is the few-cluster reference degrees of freedom. `None`: the iid plug-in.
    pub cluster_reference_df: Option<usize>,
}

/// Validate `depends_on` against the frozen certificate and graph.
///
/// Empty `depends_on` is legal here; [`retarget`] refuses it when `weights`
/// are nonconstant. Nonempty `depends_on` needs a directed graph (DAG or
/// ADMG) so descendant closure can be checked along directed edges only.
///
/// # Errors
///
/// Illegal dependence or weights that are not a function of the adjustment set.
pub fn check_depends_on(
    depends_on: &[VariableId],
    table: &ScoreTable,
    graph: Option<&dyn DirectedAncestry>,
) -> Result<(), EstimationError> {
    check_target_dependencies(
        depends_on,
        table.treatment,
        &table.intervened,
        &table.adjustment_set,
        graph,
    )
}

/// Validate target-weight parents for a retained fitted model or a score table.
/// Treatment, intervened variables and their directed descendants cannot determine
/// target weights; every parent must lie in the certified adjustment set.
///
/// # Errors
/// A forbidden role, missing directed graph, or parent outside the adjustment set.
pub fn check_target_dependencies(
    depends_on: &[VariableId],
    treatment: VariableId,
    intervened: &[VariableId],
    adjustment_set: &[VariableId],
    graph: Option<&dyn DirectedAncestry>,
) -> Result<(), EstimationError> {
    for &v in depends_on {
        if v == treatment || intervened.contains(&v) {
            return Err(RetargetRefusal::IllegalDependence.error());
        }
        if !adjustment_set.contains(&v) {
            return Err(RetargetRefusal::OutsideAdjustmentSet.error());
        }
    }
    if depends_on.is_empty() {
        return Ok(());
    }
    let Some(graph) = graph else {
        return Err(RetargetRefusal::DescendantClosureUnavailable.error());
    };
    if descendant_of_intervened(depends_on, treatment, intervened, graph)? {
        return Err(RetargetRefusal::IllegalDependence.error());
    }
    Ok(())
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "pos indexes the graph's node list, and dense node ids are u32 by construction"
)]
fn descendant_of_intervened(
    depends_on: &[VariableId],
    treatment: VariableId,
    intervened: &[VariableId],
    graph: &dyn DirectedAncestry,
) -> Result<bool, EstimationError> {
    let mut sources = vec![treatment];
    sources.extend(intervened.iter().copied());
    let mut ws = GraphWorkspace::default();
    let mut out = BitSet::default();
    let mut dense = Vec::with_capacity(sources.len());
    for &id in &sources {
        let Some(pos) = graph.nodes().iter().position(|n| n.variable() == id) else {
            return Err(RetargetRefusal::DescendantClosureUnavailable.error());
        };
        let Ok(raw) = u32::try_from(pos) else {
            return Err(RetargetRefusal::DescendantClosureUnavailable.error());
        };
        dense.push(DenseNodeId::from_raw(raw));
    }
    graph.descendants_of(&dense, &mut out, &mut ws);
    for &v in depends_on {
        if let Some(pos) = graph.nodes().iter().position(|n| n.variable() == v)
            && out.contains(DenseNodeId::from_raw(pos as u32))
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Constant relative weights leave the target unchanged, regardless of their scale.
fn weights_are_constant(weights: &[f64]) -> bool {
    let Some(&first) = weights.first() else {
        return true;
    };
    if !first.is_finite() {
        return false;
    }
    weights.iter().all(|&w| w.is_finite() && w.to_bits() == first.to_bits())
}

/// Whether `weights` change the target relative to a constant population.
#[must_use]
pub fn changes_target(weights: &[f64]) -> bool {
    !weights_are_constant(weights)
}

/// Estimate `E_Q[μ_a(X)]` from frozen scores. Does not refit nuisances.
///
/// `overlap_failed` is `true` when weighted support fails; the caller should
/// map that to a support refusal rather than a hard error.
///
/// # Errors
///
/// Illegal `depends_on`, weight shape, or empty mass.
pub fn retarget(
    table: &ScoreTable,
    weights: &[f64],
    depends_on: &[VariableId],
    graph: Option<&dyn DirectedAncestry>,
    treatment: Option<&[f64]>,
    propensity: Option<&[f64]>,
) -> Result<(RetargetResult, bool), EstimationError> {
    if weights.len() != table.n_rows {
        return Err(EstimationError::data_msg(
            "retarget weights must align with the prepared score-table rows; next attempt: \
             supply one weight per complete-case row of the score table",
        ));
    }
    if table.nuisance_provenance.contains("sampling_weights") {
        return Err(crate::sampling_weights::unsupported_route(
            "these scores were fitted for a weighted population: a retarget reweights them \
             with its own target weights and would drop the sampling weights they were \
             fitted and must be summarized under. Next attempt: retarget scores fitted without \
             sampling weights, or fold the target weights into the table's weights",
        ));
    }
    if depends_on.is_empty() && !weights_are_constant(weights) {
        return Err(RetargetRefusal::UndeclaredNonconstantWeights.error());
    }
    check_depends_on(depends_on, table, graph)?;

    let (summary, monotone_rearranged, mut diagnostics) =
        summarize_functional(table, Some(weights))?;

    let contrast = ate_contrast(table, &summary)?;
    let support = if table.observed_arm.len() == table.n_rows {
        score_weighted_support(table, weights)
    } else {
        match treatment {
            Some(t) if t.len() == table.n_rows => {
                weighted_support(t, weights, propensity, MIN_WEIGHTED_ARM_N_EFF)
            }
            _ => WeightedSupport {
                n_eff: summary.n_eff,
                n_eff_by_arm: Vec::new(),
                propensity_range: None,
                overlap_ok: false,
            },
        }
    };
    let overlap_failed = !support.overlap_ok;
    if overlap_failed {
        diagnostics.push(Diagnostic::new(
            "retarget.weighted_overlap_failed",
            DiagnosticKind::Support,
            DiagnosticSeverity::Warning,
            RetargetRefusal::WeightedOverlap.as_str(),
        ));
    }
    Ok((
        RetargetResult {
            covariance: summary.covariance.clone(),
            summary,
            contrast,
            support,
            depends_on: Arc::from(depends_on.to_vec()),
            monotone_rearranged,
            diagnostics,
            cluster_reference_df: None,
        },
        overlap_failed,
    ))
}

/// Target-local support over every observed joint cell, using raw held-out propensities.
#[must_use]
pub(crate) fn score_weighted_support(table: &ScoreTable, weights: &[f64]) -> WeightedSupport {
    let arms: std::collections::BTreeSet<_> = table.columns.iter().map(|c| c.arm).collect();
    // The retained-output admission counts one value per arm. Allocate that
    // capacity explicitly: collection growth differs across supported toolchains.
    let mut n_eff_by_arm = Vec::with_capacity(arms.len());
    n_eff_by_arm.extend(arms.iter().map(|&arm| {
        let w: Vec<_> = weights
            .iter()
            .zip(table.observed_arm.iter())
            .filter_map(|(&w, &a)| (a == arm).then_some(w))
            .collect();
        crate::joint_if::kish_n_eff(&w)
    }));
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for column in table.propensities.chunks(table.n_rows.max(1)) {
        for (&p, &w) in column.iter().zip(weights) {
            if w > 0.0 {
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }
    }
    let range = lo.is_finite().then_some((lo, hi));
    // The band the fit actually clipped to; an unclipped table is judged against the
    // library default band.
    let extreme_share = extreme_propensity_share(
        table.propensities.chunks(table.n_rows.max(1)),
        weights,
        table.propensity_clip.unwrap_or(crate::overlap::DEFAULT_PROPENSITY_CLIP),
    );
    let overlap_ok = weights.len() == table.n_rows
        && table.observed_arm.len() == table.n_rows
        && overlap_gate(&n_eff_by_arm, MIN_WEIGHTED_ARM_N_EFF, range, true, extreme_share);
    WeightedSupport {
        n_eff: crate::joint_if::kish_n_eff(weights),
        n_eff_by_arm,
        propensity_range: range,
        overlap_ok,
    }
}

fn ate_contrast(
    table: &ScoreTable,
    summary: &ScoreSummary,
) -> Result<Option<LinearContrast>, EstimationError> {
    // Mean columns, or one scalar exceedance threshold. A grid has no single
    // scalar contrast and must not silently choose its first threshold.
    let threshold = if table.columns.iter().any(|c| c.threshold.is_none()) {
        None
    } else {
        let Some(first) = table.columns.first() else { return Ok(None) };
        if table.columns.iter().any(|c| c.threshold != first.threshold) {
            return Ok(None);
        }
        first.threshold
    };
    let column_for =
        |arm| table.columns.iter().position(|c| c.arm == arm && c.threshold == threshold);
    let (Some(control), Some(active)) = (column_for(0), column_for(1)) else {
        return Ok(None);
    };
    let mut c = vec![0.0; table.n_columns()];
    c[control] = -1.0;
    c[active] = 1.0;
    Ok(Some(table.linear_contrast(summary, &c)?))
}

/// Summarize scores and rearrange an exceedance grid when present.
///
/// # Errors
///
/// Weight length mismatch or empty mass.
pub fn summarize_functional(
    table: &ScoreTable,
    weights: Option<&[f64]>,
) -> Result<(ScoreSummary, bool, Vec<Diagnostic>), EstimationError> {
    summarize_functional_with(table, weights, None)
}

/// [`summarize_functional`] with the covariance read under a declared dependence.
///
/// # Errors
///
/// Weight length mismatch, empty mass, or a dependence that does not fit the rows.
pub fn summarize_functional_with(
    table: &ScoreTable,
    weights: Option<&[f64]>,
    dependence: Option<&crate::score_dependence::ScoreDependence>,
) -> Result<(ScoreSummary, bool, Vec<Diagnostic>), EstimationError> {
    antecedent_core::execution_attempt::run_operation(
        antecedent_core::execution_attempt::Operation::LawSummary,
        || {
            let mut summary = table.summarize_with(weights, dependence)?;
            let mut diagnostics = Vec::new();
            let monotone_rearranged = rearrange_exceedance(&mut summary, table, &mut diagnostics);
            Ok((summary, monotone_rearranged, diagnostics))
        },
    )
}

/// `F_a(c) = 1 - P(Y(a) > c)` for every threshold column, in table order.
#[must_use]
pub fn exceedance_cdf_values(summary: &ScoreSummary, table: &ScoreTable) -> Option<Arc<[f64]>> {
    let values: Vec<f64> = table
        .columns
        .iter()
        .enumerate()
        .filter(|(_, col)| col.threshold.is_some())
        .map(|(j, _)| 1.0 - summary.means[j])
        .collect();
    if values.is_empty() { None } else { Some(values.into()) }
}

fn rearrange_exceedance(
    summary: &mut ScoreSummary,
    table: &ScoreTable,
    diagnostics: &mut Vec<Diagnostic>,
) -> bool {
    let mut by_arm: std::collections::BTreeMap<u32, Vec<(usize, f64)>> =
        std::collections::BTreeMap::new();
    for (j, col) in table.columns.iter().enumerate() {
        if let Some(c) = col.threshold {
            by_arm.entry(col.arm).or_default().push((j, c));
        }
    }
    if by_arm.is_empty() {
        return false;
    }
    let mut means = summary.means.to_vec();
    let mut changed = false;
    for grid in by_arm.values_mut() {
        grid.sort_by(|a, b| a.1.total_cmp(&b.1));
        let raw: Vec<f64> = grid.iter().map(|(j, _)| means[*j]).collect();
        let adj = monotone_decreasing(&raw);
        for (slot, value) in grid.iter().zip(adj) {
            let bounded = value.clamp(0.0, 1.0);
            changed |= means[slot.0].total_cmp(&bounded).is_ne();
            means[slot.0] = bounded;
        }
    }
    if !changed {
        return false;
    }
    summary.means = Arc::from(means);
    diagnostics.push(Diagnostic::new(
        "estimate.exceedance.monotone_rearranged",
        DiagnosticKind::Scientific,
        DiagnosticSeverity::Info,
        "exceedance means and F_a(c) use bounded isotonic projection; joint covariance and score-inference bands describe the raw AIPW scores, not the rearranged means",
    ));
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scores::ScoreColumn;

    fn table() -> ScoreTable {
        ScoreTable {
            observed_arm: Arc::from([0, 1, 0, 1]),
            propensities: Arc::from([]),
            observed_outcome: Arc::from([0.0, 1.0, 0.0, 1.0]),
            n_rows: 4,
            row_index: Arc::from([
                antecedent_data::GlobalId::new(0),
                antecedent_data::GlobalId::new(1),
                antecedent_data::GlobalId::new(2),
                antecedent_data::GlobalId::new(3),
            ]),
            fold_ids: Arc::from([0, 1, 0, 1]),
            n_folds: 2,
            scores: Arc::from([0.0, 0.0, 0.0, 0.0, 1.0, 3.0, 1.0, 3.0]),
            columns: Arc::from([
                ScoreColumn { arm: 0, threshold: None },
                ScoreColumn { arm: 1, threshold: None },
            ]),
            adjustment_set: Arc::from([VariableId::from_raw(2)]),
            nuisance_provenance: Arc::from("aipw.crossfit.v1"),
            propensity_clip: None,
            treatment: VariableId::from_raw(0),
            intervened: Arc::from([]),
            preparation: None,
        }
    }

    fn refusal_reason(error: &EstimationError) -> Option<String> {
        error.refusal_fields().and_then(|fields| fields.reason.clone())
    }

    #[test]
    fn attempt_observer_records_actual_score_summary_and_invalid_mass() {
        use antecedent_core::execution_attempt::{Operation, observe_execution};
        let table = table();
        let source_scores = table.scores.as_ptr();
        let summarized = observe_execution(|| summarize_functional(&table, None));
        let (summary, _, _) = summarized.result.unwrap();
        assert!((summary.means[1] - 2.0).abs() < f64::EPSILON);
        assert_eq!(summarized.report.counts(Operation::LawSummary).completed, 1);
        let refused = observe_execution(|| summarize_functional(&table, Some(&[0.0; 4])));
        assert!(refused.result.is_err());
        assert_eq!(refused.report.counts(Operation::LawSummary).attempted, 1);
        assert_eq!(refused.report.counts(Operation::LawSummary).failed, 1);
        assert_eq!(refused.report.counts(Operation::LawSummary).completed, 0);
        assert_eq!(table.scores.as_ptr(), source_scores);
        let retry = observe_execution(|| summarize_functional(&table, None));
        assert!((retry.result.unwrap().0.means[1] - 2.0).abs() < f64::EPSILON);
        assert_eq!(retry.report.counts(Operation::LawSummary).completed, 1);
        assert_eq!(retry.report.counts(Operation::LeastSquaresSolve).attempted, 0);
    }

    #[test]
    fn review_tiny_nonconstant_weights_still_change_the_target() {
        let weights = [1e-16, 2e-16, 1e-16, 1e-16];
        assert!(changes_target(&weights));
        let err = retarget(&table(), &weights, &[], None, None, None).unwrap_err();
        assert_eq!(
            refusal_reason(&err),
            RetargetRefusal::UndeclaredNonconstantWeights.fields().reason
        );
    }

    #[test]
    fn review_mean_contrast_uses_arm_identity_not_column_order() {
        let mut t = table();
        t.columns = Arc::from([
            ScoreColumn { arm: 1, threshold: None },
            ScoreColumn { arm: 0, threshold: None },
        ]);
        t.scores = Arc::from([1.0, 3.0, 1.0, 3.0, 0.0, 0.0, 0.0, 0.0]);
        let (result, _) = retarget(&t, &[1.0; 4], &[], None, None, None).unwrap();
        assert!((result.contrast.unwrap().value - 2.0).abs() < 1e-12);
    }

    #[test]
    fn depends_on_refusals_carry_their_structured_reason() {
        let t = table();
        let nonconstant =
            retarget(&t, &[1.0, 2.0, 1.0, 1.0], &[], None, Some(&[0.0, 1.0, 0.0, 1.0]), None)
                .unwrap_err();
        let cases = [
            (
                "treatment in depends_on",
                check_depends_on(&[VariableId::from_raw(0)], &t, None).unwrap_err(),
                RetargetRefusal::IllegalDependence,
            ),
            (
                "nonempty depends_on without a directed graph",
                check_depends_on(&[VariableId::from_raw(2)], &t, None).unwrap_err(),
                RetargetRefusal::DescendantClosureUnavailable,
            ),
            (
                "nonconstant weights with an empty depends_on",
                nonconstant,
                RetargetRefusal::UndeclaredNonconstantWeights,
            ),
        ];
        for (case, error, expected) in cases {
            assert_eq!(refusal_reason(&error), expected.fields().reason, "{case}: {error}");
        }
    }

    #[test]
    fn admg_depends_on_uses_directed_descendants_only() {
        let t = table();
        let mut g = Admg::with_variables(3);
        g.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(0)).unwrap();
        g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        g.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
        // A bidirected edge to the treatment makes variable 2 a confounded neighbour, not a
        // directed descendant, so weights may depend on it.
        check_depends_on(&[VariableId::from_raw(2)], &t, Some(&g)).unwrap();
        // The same variable reached by a directed edge from the treatment is a descendant.
        let mut descendant = Admg::with_variables(3);
        descendant.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
        let err = check_depends_on(&[VariableId::from_raw(2)], &t, Some(&descendant)).unwrap_err();
        assert!(err.to_string().contains("descendant"), "{err}");
    }

    #[test]
    fn retarget_matches_weighted_mean() {
        let t = table();
        let w = [1.0, 1.0, 1.0, 1.0];
        let (out, failed) = retarget(&t, &w, &[], None, Some(&[0.0, 1.0, 0.0, 1.0]), None).unwrap();
        // Four rows cannot meet the supported Kish-arm floor; the means still retarget.
        let _ = failed;
        assert!((out.summary.means[1] - 2.0).abs() < 1e-12);
        assert!((out.contrast.unwrap().value - 2.0).abs() < 1e-12);
        assert!(exceedance_cdf_values(&out.summary, &t).is_none());
    }

    #[test]
    fn exceedance_cdf_is_one_minus_threshold_means() {
        let mut t = table();
        t.columns = Arc::from([
            ScoreColumn { arm: 0, threshold: Some(0.0) },
            ScoreColumn { arm: 1, threshold: Some(0.0) },
            ScoreColumn { arm: 0, threshold: Some(1.0) },
            ScoreColumn { arm: 1, threshold: Some(1.0) },
        ]);
        t.scores = Arc::from([
            0.8, 0.8, 0.8, 0.8, 0.4, 0.4, 0.4, 0.4, 0.6, 0.6, 0.6, 0.6, 0.2, 0.2, 0.2, 0.2,
        ]);
        let summary = t.summarize(None).unwrap();
        let cdf = exceedance_cdf_values(&summary, &t).unwrap();
        assert_eq!(cdf.len(), 4);
        assert!((cdf[0] - 0.2).abs() < 1e-12);
        assert!((cdf[1] - 0.6).abs() < 1e-12);
        assert!((cdf[2] - 0.4).abs() < 1e-12);
        assert!((cdf[3] - 0.8).abs() < 1e-12);
    }

    #[test]
    fn extreme_propensity_share_is_target_weighted_and_gates_overlap() {
        // 100 rows; the first 15 have raw propensity 0.005 (below the 0.01 default clip).
        let propensity: Vec<f64> = (0..100).map(|i| if i < 15 { 0.005 } else { 0.5 }).collect();
        let uniform = vec![1.0; 100];
        let share =
            extreme_propensity_share(std::iter::once(propensity.as_slice()), &uniform, 0.01);
        assert!((share - 0.15).abs() < 1e-12, "share {share}");
        assert!(!overlap_gate(&[50.0, 50.0], 10.0, Some((0.005, 0.5)), true, share));
        // Only 5 extreme rows: within the declared bound.
        let mild: Vec<f64> = (0..100).map(|i| if i < 5 { 0.005 } else { 0.5 }).collect();
        let share = extreme_propensity_share(std::iter::once(mild.as_slice()), &uniform, 0.01);
        assert!((share - 0.05).abs() < 1e-12);
        assert!(overlap_gate(&[50.0, 50.0], 10.0, Some((0.005, 0.5)), true, share));
        // A target that lives on the extreme rows fails even though few rows are extreme.
        let mut concentrated = vec![0.0; 100];
        concentrated[..5].fill(1.0);
        concentrated[5..10].fill(1.0);
        let share = extreme_propensity_share(std::iter::once(mild.as_slice()), &concentrated, 0.01);
        assert!((share - 0.5).abs() < 1e-12);
        assert!(!overlap_gate(&[50.0, 50.0], 10.0, Some((0.005, 0.5)), true, share));
        // The hard range bound still applies.
        assert!(!overlap_gate(&[50.0, 50.0], 10.0, Some((1e-7, 0.5)), true, 0.0));
    }

    #[test]
    fn table_support_measures_the_extreme_share_against_the_applied_clip() {
        // 100 rows, alternating arms; 20 rows have raw propensity 0.03 for the treated
        // column. Against the default 0.01 band they are interior (share 0); a fit that
        // clipped at 0.05 changed the weights of exactly those rows, so the gate must see
        // them as the 20% extreme share and refuse.
        let n = 100usize;
        let arm: Vec<u32> = (0..n).map(|i| (i % 2) as u32).collect();
        let treated: Vec<f64> = (0..n).map(|i| if i < 20 { 0.03 } else { 0.5 }).collect();
        let mut propensities = treated.iter().map(|p| 1.0 - p).collect::<Vec<_>>();
        propensities.extend(treated.iter().copied());
        let mut t = table();
        t.n_rows = n;
        t.observed_arm = arm.into();
        t.observed_outcome = vec![0.0; n].into();
        t.row_index = (0..n)
            .map(|i| antecedent_data::GlobalId::new(u64::try_from(i).unwrap()))
            .collect::<Vec<_>>()
            .into();
        t.fold_ids = (0..n).map(|i| (i % 2) as u32).collect::<Vec<_>>().into();
        t.scores = vec![0.0; 2 * n].into();
        t.propensities = propensities.into();
        let weights = vec![1.0; n];
        t.propensity_clip = Some(crate::overlap::DEFAULT_PROPENSITY_CLIP);
        assert!(score_weighted_support(&t, &weights).overlap_ok);
        t.propensity_clip = Some(0.05);
        assert!(!score_weighted_support(&t, &weights).overlap_ok);
    }

    #[test]
    fn legacy_and_table_supports_apply_the_same_propensity_gate() {
        let treatment: Vec<f64> = (0..40).map(|i| f64::from(i % 2)).collect();
        let weights = vec![1.0; 40];
        let mut propensity = vec![0.5; 40];
        assert!(
            crate::crossfit_aipw::weighted_support(&treatment, &weights, Some(&propensity), 10.0)
                .overlap_ok
        );
        propensity[0] = 1e-7;
        assert!(
            !crate::crossfit_aipw::weighted_support(&treatment, &weights, Some(&propensity), 10.0)
                .overlap_ok
        );
    }
}
