//! Anomaly attribution via ancestor-noise Shapley (Budhathoki, Minorics, Bloebaum & Janzing 2022).
//!
//! # Scoring
//!
//! The anomaly score is the information-theoretic (IT) score of Budhathoki, Janzing,
//! Bloebaum & Ng (ICML 2022): `−log P(τ(Y) ≥ τ(y))`, the negative log of a **tail
//! probability** under the target's own marginal, with `τ` a two-sided outlierness
//! measure. See the internal `OutlierTail` accumulator.
//!
//! It is deliberately not `−log p(y | parents)`, the negative log **density**, which this
//! module previously returned. A density is not a probability: it is unbounded, it carries
//! the units of `1/y`, and it moves under any rescaling of the target. Two points equally
//! extreme in their own distributions score differently purely because of the fitted
//! `σ` — the normalizer contributes `−ln σ`, so the same standardized residual shifts by
//! `ln(100) ≈ 4.6` nats between `σ = 0.01` and `σ = 1`. A tail probability has none of
//! those defects: it is in `(0, 1]`, dimensionless, and invariant to affine
//! (location–scale) changes of the target.
//!
//! The invariance is affine only, not "any monotone reparameterization": the tail is a
//! *Gaussian* tail of a median/MAD z-score, so it is calibrated for roughly symmetric,
//! light-tailed targets and over-scores the long tail of a skewed or heavy-tailed one (the
//! upper tail of a log-normal target reads as astronomically rare).
//!
//! # Shapley reference
//!
//! Budhathoki et al. (2022) average out-of-coalition players over the noise distribution.
//! This implementation uses the cheaper **point-mass reference**: a player outside the
//! coalition has its noise term set to its mechanism's own median
//! ([`antecedent_model::reference_noise_of`]) — `0` for centred additive noise, `0.5` for a
//! categorical node's `U(0,1)` CDF-bin draw. Shapley efficiency then gives
//! `Σφ = score(y) − v(∅)`, where `v(∅)` is the score of the target
//! reconstructed with *every* noise term at the reference; it is published per row as
//! [`AnomalyScores::baseline_scores`] so the contributions visibly account for the score.
//! A non-finite target or reconstructed coalition value is an error, never a score of `0`
//! ("perfectly ordinary").
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{
    AnomalyAttributionQuery, AnomalyReference, ComponentId, ExecutionContext, ShapleyConfig,
    StreamDomain, VariableId,
};
use antecedent_counterfactual::{AbductionMissingPolicy, CounterfactualEngine};
use antecedent_data::{TableView, TabularData};
use antecedent_graph::{BitSet, DenseNodeId, GraphWorkspace};
use antecedent_model::{
    CompiledCausalModel, MechanismWorkspace, NoiseBatchMut, ParentGatherPlan, ValueBatchMut,
    evaluate_batch_topo, reference_noise_of,
};

use crate::coalition::{Coalition, ensure_player_bitset};
use crate::error::AttributionError;
use crate::shapley::{CoalitionPayoff, estimate_shapley};

/// Two-sided outlier tail for one target's marginal, on a Gaussian reference whose location
/// and scale are estimated robustly from the observed values.
///
/// Scores a value by how far into the tail its outlierness falls:
/// `−log P(|Z| ≥ |z|)` with `z = (y − median) / (1.4826 · MAD)` and `Z` standard normal.
///
/// Two-sided because "anomalous" here means unusually far from the bulk in either
/// direction; a one-sided tail would score a large negative excursion as perfectly
/// ordinary. The median is the centre rather than the mean so that the outliers being
/// scored do not drag the reference point toward themselves.
///
/// The reference location and scale are the **median** and `1.4826 · MAD`, both robust: the
/// very outliers being scored must not drag the reference toward themselves, which a mean and
/// a sample SD would let them do.
///
/// The tail is evaluated on a Gaussian reference rather than by empirical rank. A rank-based
/// tail `(1 + k) / (1 + n)` is bounded by `ln(1 + n)` and takes only `n + 1` distinct values,
/// which is fatal here for two reasons: the genuine outlier saturates against the merely
/// edge-of-range observations (in a 30-row linear ramp with one 100× excursion, the smallest
/// ordinary value scores 2.34 against the outlier's 2.74), and every coalition reconstruction
/// lands in the same rank bucket, so all Shapley differences collapse to exactly zero. A
/// continuous tail keeps the score monotone in outlierness and keeps the attribution alive.
struct OutlierTail {
    center: f64,
    scale: f64,
}

impl OutlierTail {
    fn from_reference(values: &[f64]) -> Self {
        let mut finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
        if finite.is_empty() {
            return Self { center: 0.0, scale: 1.0 };
        }
        let center = select_median(&mut finite);
        let mut dev = finite;
        for value in &mut dev {
            *value = (*value - center).abs();
        }
        // 1.4826 · MAD is the consistent estimator of σ for a Gaussian.
        let mad = select_median(&mut dev);
        let scale = if mad > 0.0 {
            1.482_602_218_505_602 * mad
        } else {
            // Degenerate bulk (≥ half the values identical). Fall back to the mean absolute
            // deviation so a genuine excursion is still scored rather than divided by zero.
            // Preserve the sorted fallback sum, including its rounding.
            let n = dev.len();
            // Absolute deviations are nonnegative. Leading zeros make no
            // contribution, but still count in the denominator.
            dev.retain(|&x| x != 0.0);
            dev.sort_unstable_by(f64::total_cmp);
            let mean_abs = dev.iter().sum::<f64>() / n as f64;
            if mean_abs > 0.0 { mean_abs } else { 1.0 }
        };
        Self { center, scale }
    }

    /// A fixed reference at `(center, scale)`, bypassing the sample median/MAD.
    ///
    /// # Errors
    ///
    /// A non-finite `center`, or a non-finite or non-positive `scale`: the tail
    /// transform divides by `scale`, so a zero/negative/NaN reference is not a
    /// valid location–scale.
    fn fixed(center: f64, scale: f64) -> Result<Self, AttributionError> {
        if !center.is_finite() || !scale.is_finite() || scale <= 0.0 {
            return Err(AttributionError::invalid_input(
                "anomaly fixed reference requires a finite center and a finite positive scale",
            ));
        }
        Ok(Self { center, scale })
    }

    /// `−log P(|Z| ≥ |z|)` for the standardized deviation `z = (y − center) / scale`.
    ///
    /// Zero for a value sitting at the centre, growing without bound into the tail — and
    /// dimensionless, so rescaling the target leaves it unchanged.
    ///
    /// # Errors
    ///
    /// A non-finite value (a missing target, or a coalition reconstruction that overflowed):
    /// its outlierness is unknown, which must not be reported as "not anomalous".
    fn score(&self, y: f64) -> Result<f64, AttributionError> {
        if !y.is_finite() {
            return Err(AttributionError::invalid_input(
                "anomaly score requires finite target and reconstructed values",
            ));
        }
        let z = ((y - self.center) / self.scale).abs();
        // Two-sided Gaussian tail. `norm_sf` underflows to 0 past z ≈ 38, so switch to the
        // log-space asymptotic `2Φ(−z) ≈ 2φ(z)/z` there instead of returning `+∞`.
        let two_sided = 2.0 * antecedent_kernels::norm_sf(z);
        let score = if two_sided > f64::MIN_POSITIVE {
            -two_sided.ln()
        } else {
            // Mills ratio `Φ(−z) = φ(z)/z · (1 − 1/z² + 3/z⁴ − 15/z⁶ + 105/z⁸ − …)`. Here
            // `z > 38`, so `1/z² < 7e-4` and the omitted term is below 1e-14; dropping the
            // whole series would understate the tail score by about `1/z²`.
            let s = (z * z).recip();
            let series = s * (-1.0 + s * (3.0 + s * (-15.0 + s * (105.0 - 945.0 * s))));
            0.5 * z * z + z.ln() + 0.5 * std::f64::consts::TAU.ln()
                - std::f64::consts::LN_2
                - series.ln_1p()
        };
        // A standardized deviation so large that `z²` overflows is an unknown outlierness, not
        // an infinite score that would turn every Shapley difference into NaN.
        if score.is_finite() {
            Ok(score)
        } else {
            Err(AttributionError::invalid_input(
                "anomaly score requires a standardized deviation small enough to score",
            ))
        }
    }
}

// Use the original type-7 interpolation on the central order statistics.
fn select_median(values: &mut [f64]) -> f64 {
    let n = values.len();
    if n < 32 {
        values.sort_by(f64::total_cmp);
        return antecedent_kernels::median_sorted(values);
    }
    let (left, upper, _) = values.select_nth_unstable_by(n / 2, f64::total_cmp);
    if n.is_multiple_of(2) {
        let lower = left.iter().copied().max_by(f64::total_cmp).expect("nonempty lower half");
        antecedent_kernels::median_sorted(&[lower, *upper])
    } else {
        *upper
    }
}

/// Per-unit anomaly score for a target variable, with noise-term attribution.
#[derive(Clone, Debug, PartialEq)]
pub struct AnomalyScores {
    /// Target variable.
    pub target: VariableId,
    /// Row indices scored.
    pub rows: Arc<[usize]>,
    /// IT scores: `−log P(|Z| ≥ |z|)` for the standardized deviation of the value from the
    /// target's robust marginal centre (Gaussian reference on a median/MAD z-score). Higher
    /// = more anomalous; `0` at the centre. A tail probability, not a density, so an affine
    /// change of the target's scale or location does not affect it.
    pub scores: Arc<[f64]>,
    /// Score of the target reconstructed with every noise term at the point-mass reference
    /// (`0`): `v(∅)` of the Shapley game, per row. Efficiency holds as
    /// `scores[row] − baseline_scores[row] = Σ_j noise_contributions[row, j]`.
    pub baseline_scores: Arc<[f64]>,
    /// Sum of the absolute values of the row's Shapley attributions, `Σ_j |φ_j|`: a measure
    /// of how much attribution mass the row carries, not a residual.
    pub abs_contribution_sum: Arc<[f64]>,
    /// Ancestor (incl. target) components used as Shapley players.
    pub noise_components: Arc<[ComponentId]>,
    /// Row-major Shapley attributions: `rows.len() * noise_components.len()`.
    pub noise_contributions: Arc<[f64]>,
}

/// Score anomalies and attribute them to ancestor noise terms via Shapley
/// (Budhathoki, Minorics, Bloebaum & Janzing 2022): replace noise coordinates outside the
/// coalition with the point-mass reference `0` and redistribute the target's IT score
/// (see the module docs for why that is a tail probability and not a density, and for the
/// reference distribution).
///
/// Runs serially; see [`score_anomalies_with`] for a thread budget.
///
/// # Errors
///
/// Size limit, out-of-range `unit_rows`, non-finite target or reconstructed values, or
/// data/model failures.
pub fn score_anomalies(
    model: &CompiledCausalModel,
    data: &TabularData,
    query: &AnomalyAttributionQuery,
) -> Result<Vec<AnomalyScores>, AttributionError> {
    score_anomalies_with(model, data, query, &ExecutionContext::for_tests(0xA10A))
}

/// [`score_anomalies`] under an [`ExecutionContext`]: rows are independent exact-Shapley
/// problems (deterministic given the row), so they are scored in parallel up to the context's
/// thread budget, and a cancelled context stops the run. The result does not depend on the
/// thread count.
///
/// # Errors
///
/// As [`score_anomalies`]; the lowest-index failing row's error when several fail.
pub fn score_anomalies_with(
    model: &CompiledCausalModel,
    data: &TabularData,
    query: &AnomalyAttributionQuery,
    ctx: &ExecutionContext,
) -> Result<Vec<AnomalyScores>, AttributionError> {
    score_anomalies_grouped(model, data, query, None, ctx)
}

/// [`score_anomalies_with`] whose Shapley players are noise blocks rather than single noise
/// terms: every ancestor of a target belongs to exactly one block, and a coalition restores the
/// factual noise of all the members of a block at once. A block is the set of mechanisms whose
/// noise terms a latent common cause may tie together (a c-component of the ancestral
/// sub-graph), which cannot be set to the reference one at a time without leaving the joint law
/// of the noise. The component of a block is its member with the smallest variable id.
///
/// # Errors
///
/// As [`score_anomalies`]. A block member that is not an ancestor of the target is ignored; an
/// ancestor that no block names, or that two blocks name, is an
/// [`AttributionError::InvalidInput`].
pub fn score_anomalies_blocks_with(
    model: &CompiledCausalModel,
    data: &TabularData,
    query: &AnomalyAttributionQuery,
    blocks: &[Vec<VariableId>],
    ctx: &ExecutionContext,
) -> Result<Vec<AnomalyScores>, AttributionError> {
    score_anomalies_grouped(model, data, query, Some(blocks), ctx)
}

#[allow(
    clippy::too_many_lines,
    reason = "one pass per target: abduct once, then exact Shapley per row over the player groups"
)]
fn score_anomalies_grouped(
    model: &CompiledCausalModel,
    data: &TabularData,
    query: &AnomalyAttributionQuery,
    blocks: Option<&[Vec<VariableId>]>,
    ctx: &ExecutionContext,
) -> Result<Vec<AnomalyScores>, AttributionError> {
    query.validate()?;
    let n = data.row_count();
    let rows =
        crate::population::resolve_unit_rows(query.unit_rows.as_deref(), n, query.max_units)?;

    let engine = CounterfactualEngine::from_ref(model);
    let mut ctx = ctx.clone();
    let exo = engine.abduct_kernel(data, AbductionMissingPolicy::Error, &ctx)?;
    // The exact-Shapley payoff is deterministic given (row, mask), so the
    // coalition cache changes nothing numerically — but a context without it forces
    // 2^k·(1 + k/2) evaluations per row instead of 2^k.
    ctx.cache_policy = antecedent_core::CachePolicy::enabled(Some(16 << 20));
    let ctx = &ctx;
    let shapley = ShapleyConfig::exact();

    let mut out = Vec::with_capacity(query.targets.len());
    for &target in query.targets.iter() {
        let dense = model
            .dense_of(target)
            .ok_or_else(|| AttributionError::missing_var("target", target))?;
        let players_dense = ancestor_nodes(model, dense);
        // Each ancestor is its own player, or a member of the noise block that holds it.
        let (players, group_bit): (Vec<ComponentId>, Vec<usize>) = match blocks {
            None => (
                players_dense
                    .iter()
                    .map(|&d| {
                        ComponentId::from_variable(model.output_layout.variables[d.as_usize()])
                    })
                    .collect(),
                (0..players_dense.len()).collect(),
            ),
            Some(blocks) => crate::latent_blocks::group_players(model, &players_dense, blocks)?,
        };
        ensure_player_bitset(players.len())?;
        // Player membership by dense node, so the per-coalition noise fill is O(nodes).
        let mut is_player = vec![false; model.n_nodes()];
        for d in &players_dense {
            is_player[d.as_usize()] = true;
        }

        let y_all = data.float64_values(target)?;
        // Reference distribution for the IT score. `Empirical` estimates the robust
        // median / 1.4826·MAD from the target's observed marginal; `Fixed` injects a
        // known `(center, scale)` so the mean anomaly score is a fixed functional of
        // the target's law rather than of the realized sample's median/MAD.
        let tail = match query.reference {
            AnomalyReference::Empirical => OutlierTail::from_reference(&y_all),
            AnomalyReference::Fixed { center, scale } => {
                OutlierTail::fixed(center.to_f64(), scale.to_f64())?
            }
        };

        let (eval_order, eval_gathers): (Vec<DenseNodeId>, Vec<ParentGatherPlan>) = model
            .node_order
            .iter()
            .zip(model.parent_gathers.iter())
            .filter(|(node, _)| is_player[node.as_usize()])
            .map(|(&node, gather)| {
                (
                    node,
                    ParentGatherPlan { child: gather.child, parents: Arc::clone(&gather.parents) },
                )
            })
            .unzip();

        let per_row = ctx.map_indexed(rows.len(), |ui, worker| {
            let row = rows[ui];
            let n_nodes = model.n_nodes();
            let mut player_reference = Vec::with_capacity(players_dense.len());
            let mut player_factual = Vec::with_capacity(players_dense.len());
            let mut noise_buf = vec![0.0; n_nodes];
            for node in 0..n_nodes {
                if !is_player[node] {
                    noise_buf[node] = exo.noise[node * exo.n_units + row];
                }
            }
            for &node in &players_dense {
                let reference = reference_noise_of(model.mechanisms.get(node));
                player_factual.push(exo.noise[node.as_usize() * exo.n_units + row]);
                noise_buf[node.as_usize()] = reference;
                player_reference.push(reference);
            }
            let mut payoff = NoiseShapleyPayoff {
                model,
                target: dense,
                players: &players_dense,
                group_bit: &group_bit,
                eval_order: &eval_order,
                eval_gathers: &eval_gathers,
                player_reference,
                player_factual,
                tail: &tail,
                noise_buf,
                value_buf: vec![0.0; n_nodes],
                ws: MechanismWorkspace::default(),
            };
            // Factual IT score: how far into the target's marginal tail this value falls.
            let score = tail.score(y_all[row])?;
            // v(∅): every noise term at the reference. Exact Shapley efficiency makes
            // score(y) − v(∅) equal Σφ, so publishing v(∅) closes the accounting.
            let baseline = payoff.value(&Coalition::empty())?;
            let est = estimate_shapley(&players, &shapley, &mut payoff, worker)?;
            Ok::<_, AttributionError>((score, baseline, est.values))
        })?;
        let mut scores = Vec::with_capacity(rows.len());
        let mut baselines = Vec::with_capacity(rows.len());
        let mut abs_sums = Vec::with_capacity(rows.len());
        let mut contrib = Vec::with_capacity(rows.len() * players.len());
        for (score, baseline, values) in per_row {
            scores.push(score);
            baselines.push(baseline);
            abs_sums.push(values.iter().map(|v| v.abs()).sum::<f64>());
            contrib.extend_from_slice(&values);
        }

        out.push(AnomalyScores {
            target,
            rows: Arc::from(rows.clone()),
            scores: Arc::from(scores),
            baseline_scores: Arc::from(baselines),
            abs_contribution_sum: Arc::from(abs_sums),
            noise_components: Arc::from(players),
            noise_contributions: Arc::from(contrib),
        });
    }
    Ok(out)
}

fn ancestor_nodes(model: &CompiledCausalModel, target: DenseNodeId) -> Vec<DenseNodeId> {
    let mut ws = GraphWorkspace::default();
    let mut anc = BitSet::with_len(model.n_nodes());
    model.graph.ancestors_of(&[target], &mut anc, &mut ws);
    let mut nodes = Vec::new();
    for gather in model.parent_gathers.iter() {
        if anc.contains(gather.child) {
            nodes.push(gather.child);
        }
    }
    if nodes.is_empty() {
        nodes.push(target);
    }
    nodes
}

struct NoiseShapleyPayoff<'a> {
    model: &'a CompiledCausalModel,
    target: DenseNodeId,
    players: &'a [DenseNodeId],
    /// The coalition bit of each entry of `players`: its own position for a single noise term,
    /// the position of its block when noise terms are grouped.
    group_bit: &'a [usize],
    /// Ancestor nodes in topological order, with gathers aligned to that order.
    eval_order: &'a [DenseNodeId],
    eval_gathers: &'a [ParentGatherPlan],
    /// Median reference noise of each player, fixed for the row.
    player_reference: Vec<f64>,
    /// Factual exogenous noise of each player, fixed for the row.
    player_factual: Vec<f64>,
    tail: &'a OutlierTail,
    noise_buf: Vec<f64>,
    value_buf: Vec<f64>,
    ws: MechanismWorkspace,
}

impl CoalitionPayoff for NoiseShapleyPayoff<'_> {
    fn fork<'a>(&'a self) -> Option<Box<dyn CoalitionPayoff + Send + 'a>> {
        // Every player's noise is rewritten from the coalition on each call, and the buffers are
        // scratch: the value is a pure function of the coalition.
        Some(Box::new(NoiseShapleyPayoff {
            model: self.model,
            target: self.target,
            players: self.players,
            group_bit: self.group_bit,
            eval_order: self.eval_order,
            eval_gathers: self.eval_gathers,
            player_reference: self.player_reference.clone(),
            player_factual: self.player_factual.clone(),
            tail: self.tail,
            noise_buf: self.noise_buf.clone(),
            value_buf: vec![0.0; self.value_buf.len()],
            ws: MechanismWorkspace::default(),
        }))
    }

    fn value(&mut self, coalition: &Coalition) -> Result<f64, AttributionError> {
        let n_nodes = self.model.n_nodes();
        // Reference and factual noise are fixed for the row. A coalition only
        // swaps player slots; non-ancestors keep factual noise and are not evaluated.
        for (i, &node) in self.players.iter().enumerate() {
            self.noise_buf[node.as_usize()] = if coalition.contains(self.group_bit[i]) {
                self.player_factual[i]
            } else {
                self.player_reference[i]
            };
        }

        self.value_buf.fill(0.0);
        let noise = NoiseBatchMut::new(1, n_nodes, &mut self.noise_buf)?;
        let mut values = ValueBatchMut::new(1, n_nodes, &mut self.value_buf)?;
        evaluate_batch_topo(
            self.eval_order,
            self.eval_gathers,
            &self.model.mechanisms.slots,
            &noise,
            &mut values,
            &mut self.ws,
        )?;
        // Payoff = the IT score of the *reconstructed* target value, scored against the same
        // marginal tail as the factual value. Shapley then redistributes the anomaly score
        // itself rather than the reconstructed Y level, and every coalition value is
        // commensurable because they all use one fixed reference distribution.
        self.tail.score(self.value_buf[self.target.as_usize()])
    }
}

/// Arrow strength for a linear-family edge, in nats: the Kullback-Leibler divergence between
/// the model's joint distribution and the joint obtained by cutting the edge (Janzing et al.
/// 2013, *Quantifying causal influences*, Section 6, "Causal strength for linear structural
/// equations").
///
/// Cutting `parent -> child` feeds the child an independent copy of the parent drawn from the
/// parent's marginal and leaves every other input and mechanism untouched. For
/// `child = beta * parent + (other parents) + noise` with noise variance `sigma^2`, the cut
/// conditional of the child given its retained inputs has the same mean up to the shift
/// `beta * (parent - E parent)` and variance `beta^2 Var(parent) + sigma^2`, so
///
/// `strength = 1/2 * ln(1 + beta^2 Var(parent) / sigma^2) = -1/2 * ln(1 - r)`
///
/// with `r = beta^2 Var(parent) / (beta^2 Var(parent) + sigma^2)`. The value does not depend
/// on how the parents are correlated: the divergence averages the squared mean shift
/// `beta^2 (parent - E parent)^2`, which involves the parent's marginal variance only. For a
/// child whose only parent is this one, `beta^2 Var(parent) + sigma^2 = Var(child)` and the
/// expression is the paper's `-1/2 ln(1 - beta^2 Var(parent) / Var(child))`; with further
/// parents the denominator of `r` excludes their variance, because they stay connected.
///
/// It is zero for a zero coefficient or a parent without variance, scale-free (rescaling the
/// child leaves it unchanged), grows without bound as `r -> 1`, and is not defined when the
/// child's noise variance is zero while the edge carries variance: the cut joint is then not
/// absolutely continuous with respect to the original and the divergence is infinite.
/// [`arrow_strengths`] refuses such a model instead of returning an infinite number.
///
/// [`Self::variance_contribution`] keeps the first-order quantity `beta^2 Var(parent)` that this
/// crate reported as the strength before the logarithmic measure was implemented. It ranks
/// edges by variance and is unbounded, but it is not the cited measure and not a share of the
/// child's variance.
///
/// `Var(parent)` is implied by the model, not measured from data: variances propagate in
/// topological order from the roots' own noise.
///
/// Non-linear mechanisms error — use [`population_do_contrast`] for interventional
/// influence.
#[derive(Clone, Debug)]
pub struct ArrowStrength {
    /// Parent variable.
    pub parent: VariableId,
    /// Child variable.
    pub child: VariableId,
    /// The cited causal strength `1/2 * ln(1 + beta^2 Var(parent) / sigma^2)` in nats, with
    /// `sigma^2` the child's noise variance: the divergence of the joint from the joint with
    /// this arrow cut. Non-negative and scale-free.
    pub strength: f64,
    /// `beta^2 * Var(parent)`: the variance the edge contributes to the child, in the child's
    /// squared units. The numerator of the first-order approximation of [`Self::strength`].
    pub variance_contribution: f64,
    /// The edge coefficient itself, retained because it carries the *sign* and direction
    /// of the effect that the (non-negative) strength deliberately discards.
    pub coefficient: f64,
}

/// `1/2 * ln(1 + signal / noise)` for an edge contributing `signal = beta^2 Var(parent)` to a
/// child with noise variance `noise = sigma^2`, refusing the cases where it is infinite.
fn cut_edge_divergence(signal: f64, noise: f64) -> Result<f64, AttributionError> {
    if !signal.is_finite() || !noise.is_finite() || signal < 0.0 || noise < 0.0 {
        return Err(AttributionError::invalid_input(
            "arrow strength requires finite, non-negative edge and noise variances",
        ));
    }
    if signal == 0.0 {
        return Ok(0.0);
    }
    if noise == 0.0 {
        return Err(AttributionError::invalid_input(
            "arrow strength is infinite when the child has no noise variance beyond its parents",
        ));
    }
    let ratio = signal / noise;
    if !ratio.is_finite() {
        return Err(AttributionError::invalid_input(
            "arrow strength requires an edge variance that is finite relative to the child's noise",
        ));
    }
    Ok(0.5 * ratio.ln_1p())
}

/// Model-implied variance of every node, indexed by dense id.
///
/// Linear-family mechanisms compose as `Var(j) = Σ_i Σ_l β_i β_l Cov(pa_i, pa_l) + σ_j²`, so
/// the full covariance has to be carried along in topological order — the diagonal alone is
/// not enough once a node has two parents that share an ancestor.
fn model_implied_variances(model: &CompiledCausalModel) -> Result<Vec<f64>, AttributionError> {
    use antecedent_model::MechanismSlot;

    let n = model.n_nodes();
    let mut cov = vec![0.0; n * n];
    let mut settled: Vec<DenseNodeId> = Vec::with_capacity(n);

    for &node in model.node_order.iter() {
        let j = node.as_usize();
        let gather =
            model.gather_for(node).ok_or(AttributionError::MissingArtifact("missing gather"))?;

        // (parent dense index, coefficient) pairs plus this node's own noise variance.
        let (betas, own_var): (Vec<(usize, f64)>, f64) = match model.mechanisms.get(node) {
            MechanismSlot::LinearGaussian { coeffs, sigma, .. }
            | MechanismSlot::HierarchicalLinear { coeffs, sigma, .. }
            | MechanismSlot::Bvar { coeffs, sigma, .. } => (
                gather
                    .parents
                    .iter()
                    .enumerate()
                    .map(|(i, &p)| {
                        coeffs
                            .get(i)
                            .map(|&b| (p.as_usize(), b))
                            .ok_or(AttributionError::MechanismCoeffMismatch)
                    })
                    .collect::<Result<Vec<_>, _>>()?,
                sigma * sigma,
            ),
            // Deterministic: contributes no variance and depends on nothing.
            MechanismSlot::Constant { .. } => (Vec::new(), 0.0),
            // An unconditional categorical ignores its parents entirely, so it behaves as an
            // independent draw with the variance of its own support.
            MechanismSlot::Discrete { support, probs, logit_coeffs: None } => {
                let total: f64 = probs.iter().sum();
                if total <= 0.0 || !total.is_finite() {
                    return Err(AttributionError::NonLinearGaussianMechanism);
                }
                let mean: f64 = support.iter().zip(probs.iter()).map(|(s, p)| s * p / total).sum();
                let var: f64 = support
                    .iter()
                    .zip(probs.iter())
                    .map(|(s, p)| (s - mean) * (s - mean) * p / total)
                    .sum();
                (Vec::new(), var)
            }
            // Parent-conditional discrete, GP, LGSSM, unfitted: no closed-form variance.
            _ => return Err(AttributionError::NonLinearGaussianMechanism),
        };

        // Cross-covariances with everything already settled (all parents are among them,
        // since `node_order` is topological).
        for &prev in &settled {
            let k = prev.as_usize();
            let c: f64 = betas.iter().map(|&(p, b)| b * cov[p * n + k]).sum();
            cov[j * n + k] = c;
            cov[k * n + j] = c;
        }

        let mut var = own_var;
        for &(p, bp) in &betas {
            for &(q, bq) in &betas {
                var += bp * bq * cov[p * n + q];
            }
        }
        cov[j * n + j] = var;
        settled.push(node);
    }

    Ok((0..n).map(|i| cov[i * n + i]).collect())
}

/// Compute arrow strengths for all edges in the compiled model: the cut-edge divergence
/// [`ArrowStrength::strength`] and the variance contribution
/// [`ArrowStrength::variance_contribution`] of each.
///
/// # Errors
///
/// [`AttributionError::InvalidInput`] when an edge carries variance into a child with no noise
/// variance of its own (the divergence is infinite) or a variance is not finite.
///
/// [`AttributionError::NonLinearGaussianMechanism`] when a child with parents is not a
/// linear-family mechanism, or when any node's variance is not available in closed form
/// (the strength of an edge depends on its parent's variance, so an unusable mechanism
/// anywhere upstream makes the answer unavailable rather than approximate).
pub fn arrow_strengths(
    model: &CompiledCausalModel,
) -> Result<Vec<ArrowStrength>, AttributionError> {
    let variances = model_implied_variances(model)?;
    let mut out = Vec::new();
    for gather in model.parent_gathers.iter() {
        let child_var = model.output_layout.variables[gather.child.as_usize()];
        if gather.parents.is_empty() {
            continue;
        }
        let (antecedent_model::MechanismSlot::LinearGaussian { coeffs, sigma, .. }
        | antecedent_model::MechanismSlot::HierarchicalLinear { coeffs, sigma, .. }
        | antecedent_model::MechanismSlot::Bvar { coeffs, sigma, .. }) =
            model.mechanisms.get(gather.child)
        else {
            return Err(AttributionError::NonLinearGaussianMechanism);
        };
        for (i, &p) in gather.parents.iter().enumerate() {
            let parent = model.output_layout.variables[p.as_usize()];
            // A short coefficient vector is a corrupt store, not a zero edge.
            let beta = coeffs.get(i).copied().ok_or(AttributionError::MechanismCoeffMismatch)?;
            let variance_contribution = beta * beta * variances[p.as_usize()];
            let strength = cut_edge_divergence(variance_contribution, sigma * sigma)?;
            out.push(ArrowStrength {
                parent,
                child: child_var,
                strength,
                variance_contribution,
                coefficient: beta,
            });
        }
    }
    Ok(out)
}

/// Population do-contrast of parent on child with its Monte Carlo error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PopulationDoContrast {
    /// Signed contrast `E[Y | do(X = μ + δ/2)] − E[Y | do(X = μ − δ/2)]`; the sign is the
    /// direction of the effect.
    pub contrast: f64,
    /// Standard error of [`Self::contrast`] from the paired per-draw differences. Both arms
    /// replay the same exogenous noise, so it is exactly `0` for additive-noise mechanisms
    /// and `+∞` when fewer than two draws were made.
    pub stderr: f64,
}

/// Population do-contrast of parent on child: `E[Y|do(X=μ+δ/2)] − E[Y|do(X=μ−δ/2)]`.
///
/// Both interventional arms replay the same random stream (common random numbers), so the
/// exogenous noise cancels in every per-draw difference. Independent streams would make a
/// null edge read `E|N(0, 2σ²/n)| = 2σ/√(πn) > 0` — a phantom influence that shrinks only as
/// `1/√n`.
///
/// This is **not** intrinsic (noise-based) causal influence.
///
/// # Errors
///
/// Size / model failures.
pub fn population_do_contrast(
    model: &CompiledCausalModel,
    data: &TabularData,
    parent: VariableId,
    child: VariableId,
    delta: f64,
    max_units: usize,
    ctx: &ExecutionContext,
) -> Result<PopulationDoContrast, AttributionError> {
    use antecedent_core::{Intervention, Value};
    use antecedent_model::sample_interventional;
    use antecedent_stats::Welford;

    let n = data.row_count().min(max_units);
    if data.row_count() > max_units {
        return Err(AttributionError::SizeLimit {
            kind: "units",
            requested: data.row_count(),
            max: max_units,
        });
    }
    // One identically seeded stream per arm: common random numbers.
    let mut rng_hi = ctx.rng.stream_for(StreamDomain::Attribution, 0x1C1_u64);
    let mut rng_lo = ctx.rng.stream_for(StreamDomain::Attribution, 0x1C1_u64);
    let mut ws = MechanismWorkspace::default();
    let child_dense =
        model.dense_of(child).ok_or_else(|| AttributionError::missing_var("child", child))?;
    let pcol = data.float64_values(parent)?;
    let pmean = pcol.iter().sum::<f64>() / pcol.len().max(1) as f64;
    let hi = sample_interventional(
        model,
        &[Intervention::set(parent, Value::f64(pmean + 0.5 * delta))],
        n.max(1),
        &mut rng_hi,
        &mut ws,
        ctx,
    )?;
    let lo = sample_interventional(
        model,
        &[Intervention::set(parent, Value::f64(pmean - 0.5 * delta))],
        n.max(1),
        &mut rng_lo,
        &mut ws,
        ctx,
    )?;
    let hi_col = hi.column(child_dense.as_usize())?;
    let lo_col = lo.column(child_dense.as_usize())?;
    let mut diff = Welford::new();
    for (h, l) in hi_col.iter().zip(lo_col) {
        diff.push(h - l);
    }
    Ok(PopulationDoContrast { contrast: diff.mean(), stderr: diff.stderr_of_mean() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use antecedent_core::{
        CausalSchemaBuilder, MeasurementSpec, RoleHint, SmallRoleSet, ValueType,
    };
    use antecedent_data::column::{Float64Column, ValidityBitmap};
    use antecedent_data::{OwnedColumn, OwnedColumnarStorage};
    use antecedent_graph::{Dag, DenseNodeId};
    use antecedent_model::{
        CompiledCausalModel, CompiledMechanismStore, MechanismRegistry, MechanismSlot,
        SelectionPolicy,
    };
    use serde::Deserialize;

    /// Build the anomaly fixture with the outcome scaled by `y_scale`.
    fn scaled_anomaly_fixture(n: usize, y_scale: f64) -> (CompiledCausalModel, TabularData) {
        let mut b = CausalSchemaBuilder::new();
        for name in ["x", "y"] {
            b.add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(RoleHint::Context),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
        }
        let schema = b.build().unwrap();
        let xv: Vec<f64> = (0..n).map(|i| i as f64 * 0.1).collect();
        let mut yv: Vec<f64> = xv.iter().map(|x| (1.0 + 2.0 * x) * y_scale).collect();
        yv[n - 1] = 100.0 * y_scale; // same anomaly, same standardized deviation
        let validity = ValidityBitmap::all_valid(n);
        let cols = vec![
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(0), Arc::from(xv), validity.clone())
                    .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(1), Arc::from(yv), validity).unwrap(),
            ),
        ];
        let data =
            TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap());
        let mut g = Dag::with_variables(2);
        g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        let compiled = CompiledCausalModel::compile(g).unwrap();
        let (store, _) = MechanismRegistry::standard()
            .assign_and_fit_kernel(&compiled, &data, SelectionPolicy::BestScore)
            .unwrap();
        (compiled.with_mechanisms(store), data)
    }

    /// `unit_rows` equal to `n` must be [`AttributionError::PopulationOutOfRange`],
    /// not a panic on `y_all[row]` / exo indexing.
    #[test]
    fn score_anomalies_rejects_out_of_range_unit_row() {
        let n = 12usize;
        let (model, data) = scaled_anomaly_fixture(n, 1.0);
        let q = AnomalyAttributionQuery::new([VariableId::from_raw(1)], 100).with_unit_rows([n]);
        let err = score_anomalies(&model, &data, &q).unwrap_err();
        assert_eq!(err, AttributionError::PopulationOutOfRange { kind: "row", index: n, limit: n });
    }

    /// Rows are independent deterministic problems: any thread budget returns bitwise the
    /// serial result, and a bad row is the same typed error.
    #[test]
    fn threaded_scoring_reproduces_the_serial_result() {
        let n = 12usize;
        let (model, data) = scaled_anomaly_fixture(n, 1.0);
        let q = AnomalyAttributionQuery::new([VariableId::from_raw(1)], 100);
        let serial = score_anomalies(&model, &data, &q).unwrap();
        let threaded_ctx = ExecutionContext::production(0xA10A, 4);
        let threaded = score_anomalies_with(&model, &data, &q, &threaded_ctx).unwrap();
        assert_eq!(serial, threaded);
        assert_eq!(serial[0].rows.len(), n);
    }

    /// The IT score must be invariant to the target's scale.
    ///
    /// This is the property that separates a tail probability from a density and the reason
    /// the finding was raised. `−log p(y | parents)` includes the normalizer `−ln σ`, so
    /// multiplying the outcome by 100 shifts every score by `ln(100) ≈ 4.605` even though
    /// nothing about the data's shape — or which unit is anomalous — has changed. A tail
    /// probability is dimensionless and cannot move.
    #[test]
    fn it_score_is_invariant_to_target_scale() {
        let n = 30usize;
        let q = AnomalyAttributionQuery::new([VariableId::from_raw(1)], 100);

        let (m1, d1) = scaled_anomaly_fixture(n, 1.0);
        let (m2, d2) = scaled_anomaly_fixture(n, 100.0);
        let s1 = score_anomalies(&m1, &d1, &q).unwrap();
        let s2 = score_anomalies(&m2, &d2, &q).unwrap();

        for row in 0..n {
            let a = s1[0].scores[row];
            let b = s2[0].scores[row];
            assert!(
                (a - b).abs() < 1e-6 * a.abs().max(1.0),
                "row {row}: score moved under a pure rescaling of Y ({a} vs {b}); a density \
                 would shift by ln(100) = {}",
                100.0_f64.ln()
            );
        }

        // And the score must still separate the anomaly from the bulk, not merely be stable.
        assert!(
            s1[0].scores[n - 1] > 10.0 * s1[0].scores[0],
            "anomaly {} should dwarf an ordinary row {}",
            s1[0].scores[n - 1],
            s1[0].scores[0]
        );
    }

    /// A non-finite target value is an error, not an "ordinary" score of 0.
    #[test]
    fn score_refuses_non_finite_values() {
        let tail = OutlierTail { center: 0.0, scale: 1.0 };
        assert!(tail.score(f64::NAN).is_err());
        assert!(tail.score(f64::INFINITY).is_err());
        assert!(tail.score(f64::NEG_INFINITY).is_err());
    }

    /// A finite value at the centre scores exactly 0, and `|z| = 1` has two-sided tail
    /// `2Φ(−1) = 0.317310507862914`, so the score is its negative log.
    #[test]
    fn outlier_tail_score_is_the_negative_log_two_sided_tail() {
        let tail = OutlierTail { center: 0.0, scale: 1.0 };
        assert_eq!((tail.score(0.0).unwrap()).abs().to_bits(), 0.0_f64.to_bits());
        let expected = -(0.317_310_507_862_914_1_f64).ln();
        assert!((tail.score(-1.0).unwrap() - expected).abs() < 1e-9);
    }

    /// Fixture whose fitted outcome mechanism is replaced by `y = slope·x + N(0, 1)`.
    fn linear_outcome_model(slope: f64) -> (CompiledCausalModel, TabularData) {
        let (model, data) = scaled_anomaly_fixture(30, 1.0);
        let store = CompiledMechanismStore {
            slots: Arc::from([
                MechanismSlot::LinearGaussian { intercept: 0.0, coeffs: Arc::from([]), sigma: 1.0 },
                MechanismSlot::LinearGaussian {
                    intercept: 0.0,
                    coeffs: Arc::from([slope]),
                    sigma: 1.0,
                },
            ]),
        };
        (model.with_mechanisms(store), data)
    }

    /// Both arms replay the same noise, so the contrast is exactly `slope · δ` with the
    /// sign of the effect. Independent arms would read `E|N(0, 2σ²/n)|` (≈ 0.21 at σ = 1,
    /// n = 30) for a null edge and could flip the sign of a small one.
    #[test]
    fn do_contrast_is_signed_and_noise_free_under_crn() {
        let ctx = ExecutionContext::for_tests(3);
        let x = VariableId::from_raw(0);
        let y = VariableId::from_raw(1);

        let (model, data) = linear_outcome_model(-3.0);
        let c = population_do_contrast(&model, &data, x, y, 2.0, 100, &ctx).unwrap();
        assert!((c.contrast - (-6.0)).abs() < 1e-9, "contrast={}", c.contrast);
        assert!(c.stderr < 1e-9, "stderr={}", c.stderr);

        let (null_model, null_data) = linear_outcome_model(0.0);
        let c0 = population_do_contrast(&null_model, &null_data, x, y, 2.0, 100, &ctx).unwrap();
        assert!(c0.contrast.abs() < 1e-12, "null edge read {}", c0.contrast);
    }

    /// A coefficient vector shorter than the parent list is a corrupt store, not a zero edge.
    #[test]
    fn arrow_strength_refuses_short_coefficient_vector() {
        let (model, _) = scaled_anomaly_fixture(30, 1.0);
        let store = CompiledMechanismStore {
            slots: Arc::from([
                MechanismSlot::LinearGaussian { intercept: 0.0, coeffs: Arc::from([]), sigma: 1.0 },
                MechanismSlot::LinearGaussian {
                    intercept: 0.0,
                    coeffs: Arc::from([]), // y has one parent
                    sigma: 1.0,
                },
            ]),
        };
        let model = model.with_mechanisms(store);
        assert_eq!(arrow_strengths(&model).unwrap_err(), AttributionError::MechanismCoeffMismatch);
    }

    #[test]
    fn anomaly_and_arrow_strength() {
        let n = 30usize;
        let mut b = CausalSchemaBuilder::new();
        b.add_variable(
            "x",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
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
        let schema = b.build().unwrap();
        let xv: Vec<f64> = (0..n).map(|i| i as f64 * 0.1).collect();
        let mut yv: Vec<f64> = xv.iter().map(|x| 1.0 + 2.0 * x).collect();
        yv[n - 1] = 100.0; // anomaly
        let validity = ValidityBitmap::all_valid(n);
        let cols = vec![
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(0), Arc::from(xv), validity.clone())
                    .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(1), Arc::from(yv), validity).unwrap(),
            ),
        ];
        let data =
            TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap());
        let mut g = Dag::with_variables(2);
        g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        let compiled = CompiledCausalModel::compile(g).unwrap();
        let (store, _) = MechanismRegistry::standard()
            .assign_and_fit_kernel(&compiled, &data, SelectionPolicy::BestScore)
            .unwrap();
        let model = compiled.with_mechanisms(store);
        let q = AnomalyAttributionQuery::new([VariableId::from_raw(1)], 100);
        let scores = score_anomalies(&model, &data, &q).unwrap();
        assert!(scores[0].scores[n - 1] > scores[0].scores[0]);
        assert!(!scores[0].noise_components.is_empty());
        // Anomalous unit should attribute primarily to Y's own noise.
        let y_idx = scores[0]
            .noise_components
            .iter()
            .position(|c| c.variable() == VariableId::from_raw(1))
            .expect("y player");
        let y_phi =
            scores[0].noise_contributions[(n - 1) * scores[0].noise_components.len() + y_idx];
        assert!(y_phi.abs() > 0.0, "y attribution={y_phi}");
        // Exact Shapley efficiency: Σφ = score(y) − v(∅), with v(∅) published per row.
        let n_p = scores[0].noise_components.len();
        let row = n - 1;
        let phi_sum: f64 = (0..n_p).map(|j| scores[0].noise_contributions[row * n_p + j]).sum();
        let abs_sum: f64 =
            (0..n_p).map(|j| scores[0].noise_contributions[row * n_p + j].abs()).sum();
        let accounted = scores[0].scores[row] - scores[0].baseline_scores[row];
        assert!(
            (phi_sum - accounted).abs() < 1e-6 * accounted.abs().max(1.0),
            "Σφ={phi_sum} but score − v(∅) = {accounted}"
        );
        assert!((abs_sum - scores[0].abs_contribution_sum[row]).abs() < 1e-9);
        let arrows = arrow_strengths(&model).unwrap();
        assert!(!arrows.is_empty());
        assert!(arrows.iter().any(|a| a.variance_contribution > 0.5), "arrows={arrows:?}");
        assert!(arrows.iter().all(|a| a.strength.is_finite() && a.strength >= 0.0));
    }

    #[derive(Deserialize)]
    struct ArrowFixture {
        parents: Vec<FixtureParent>,
        child: FixtureChild,
        edges: Vec<ExpectedEdge>,
        correlated_parents: CorrelatedBlock,
        tolerance: FixtureTolerance,
    }

    #[derive(Deserialize)]
    struct CorrelatedBlock {
        nodes: Vec<String>,
        sigma: std::collections::BTreeMap<String, f64>,
        edges: Vec<CorrelatedEdge>,
    }

    #[derive(Deserialize)]
    struct CorrelatedEdge {
        parent: String,
        child: String,
        coefficient: f64,
        variance_contribution: f64,
        strength: f64,
    }

    #[derive(Deserialize)]
    struct FixtureParent {
        raw: u32,
        sigma: f64,
        variance: f64,
    }

    #[derive(Deserialize)]
    struct FixtureChild {
        sigma: f64,
    }

    #[derive(Deserialize)]
    struct FixtureTolerance {
        absolute: f64,
    }

    #[derive(Deserialize)]
    struct ExpectedEdge {
        parent_raw: u32,
        child_raw: u32,
        coefficient: f64,
        variance_contribution: f64,
        strength: f64,
    }

    /// The variance contribution is `β²·Var(parent)`, and the fixture is built so `|β|` ranks
    /// the two edges the wrong way round; the strength is the cited cut-edge divergence.
    ///
    /// Parent 0 has the smaller coefficient (0.75 against 2.5) but a variance four orders of
    /// magnitude larger (100 against 0.001), so it genuinely dominates the child by ~9000×.
    /// Ranking by `|β|` puts parent 1 first, which is exactly backwards. The fixture's
    /// previous revision could not catch this: it built both parents as `Constant{0.0}`,
    /// which has no variance at all, so every edge's true strength was 0 and only the
    /// coefficient was observable.
    #[test]
    fn arrow_strength_is_variance_weighted_not_bare_coefficient() {
        let fixture: ArrowFixture = serde_json::from_str(include_str!(
            "../../../assurance/verification/conformance/attribution/arrow_strength/expected.json"
        ))
        .unwrap();
        let mut graph = Dag::with_variables(3);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
        graph.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
        let compiled = CompiledCausalModel::compile(graph).unwrap();
        let coefficients: Vec<f64> = fixture.edges.iter().map(|edge| edge.coefficient).collect();
        // Roots are linear-Gaussian with no parents, so each carries variance sigma^2.
        let root = |sigma: f64| MechanismSlot::LinearGaussian {
            intercept: 0.0,
            coeffs: Arc::from([]),
            sigma,
        };
        let model = compiled.with_mechanisms(CompiledMechanismStore {
            slots: Arc::from([
                root(fixture.parents[0].sigma),
                root(fixture.parents[1].sigma),
                MechanismSlot::LinearGaussian {
                    intercept: 1.0,
                    coeffs: Arc::from(coefficients),
                    sigma: fixture.child.sigma,
                },
            ]),
        });

        // The propagated variances must match the pinned closed form first; the strengths
        // depend on them.
        let variances = model_implied_variances(&model).unwrap();
        for p in &fixture.parents {
            let got = variances[p.raw as usize];
            assert!(
                (got - p.variance).abs() < fixture.tolerance.absolute,
                "Var(node {}) = {got}, expected {}",
                p.raw,
                p.variance
            );
        }

        let actual = arrow_strengths(&model).unwrap();
        assert_eq!(actual.len(), fixture.edges.len());
        for expected in &fixture.edges {
            let got = actual
                .iter()
                .find(|edge| {
                    edge.parent == VariableId::from_raw(expected.parent_raw)
                        && edge.child == VariableId::from_raw(expected.child_raw)
                })
                .unwrap();
            assert!(
                (got.variance_contribution - expected.variance_contribution).abs()
                    < fixture.tolerance.absolute,
                "edge {}→{} variance contribution {} != expected {}",
                expected.parent_raw,
                expected.child_raw,
                got.variance_contribution,
                expected.variance_contribution
            );
            assert!(
                (got.strength - expected.strength).abs() < fixture.tolerance.absolute,
                "edge {}→{} strength {} != expected {}",
                expected.parent_raw,
                expected.child_raw,
                got.strength,
                expected.strength
            );
            assert!((got.coefficient - expected.coefficient).abs() < fixture.tolerance.absolute);
        }

        // The ranking must follow influence, not coefficient magnitude.
        let by_parent = |raw: u32| {
            actual.iter().find(|e| e.parent == VariableId::from_raw(raw)).expect("edge present")
        };
        let (e0, e1) = (by_parent(0), by_parent(1));
        assert!(
            e0.strength > e1.strength && e0.variance_contribution > e1.variance_contribution,
            "parent 0 (beta={}, var=100) must outrank parent 1 (beta={}, var=0.001); got {} vs {}",
            e0.coefficient,
            e1.coefficient,
            e0.strength,
            e1.strength
        );
        assert!(
            e0.coefficient.abs() < e1.coefficient.abs(),
            "fixture must keep |beta| pointing the other way, or it proves nothing"
        );
    }

    fn linear_slot(coeffs: &[f64], sigma: f64) -> MechanismSlot {
        MechanismSlot::LinearGaussian { intercept: 0.0, coeffs: Arc::from(coeffs), sigma }
    }

    /// `x → y` with `Var(x) = vx`, `y = beta·x + N(0, sy²)`.
    fn single_parent(vx: f64, beta: f64, sy: f64) -> CompiledCausalModel {
        let mut graph = Dag::with_variables(2);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        CompiledCausalModel::compile(graph).unwrap().with_mechanisms(CompiledMechanismStore {
            slots: Arc::from([linear_slot(&[], vx.sqrt()), linear_slot(&[beta], sy)]),
        })
    }

    /// With one parent the strength is the cited `−½·ln(1 − β²Var(x)/Var(y))`, here with
    /// `β²Var(x) = 3` and `Var(y) = 4`: `½·ln 4`.
    #[test]
    fn single_parent_strength_is_the_cited_logarithmic_form() {
        let arrows = arrow_strengths(&single_parent(3.0, 1.0, 1.0)).unwrap();
        assert_eq!(arrows.len(), 1);
        let want = 0.5 * 4.0_f64.ln();
        assert!((arrows[0].strength - want).abs() < 1e-14, "{}", arrows[0].strength);
        assert!((arrows[0].variance_contribution - 3.0).abs() < 1e-14);
    }

    /// Rescaling the child (coefficient and noise) leaves the strength unchanged and scales
    /// the variance contribution by the square of the factor.
    #[test]
    fn strength_is_invariant_to_rescaling_the_child() {
        let base = arrow_strengths(&single_parent(2.0, 0.7, 0.9)).unwrap()[0].clone();
        for factor in [1e-3, 0.5, 8.0, 1e3] {
            let scaled = arrow_strengths(&single_parent(2.0, 0.7 * factor, 0.9 * factor)).unwrap()
                [0]
            .clone();
            assert!(
                (scaled.strength - base.strength).abs() < 1e-12 * (1.0 + base.strength),
                "factor {factor}: {} vs {}",
                scaled.strength,
                base.strength
            );
            let ratio = scaled.variance_contribution / base.variance_contribution;
            assert!((ratio / (factor * factor) - 1.0).abs() < 1e-12, "factor {factor}");
        }
    }

    /// As `r = β²Var/(β²Var + σ²) → 1` the strength grows like `−½·ln(1 − r)` without bound.
    #[test]
    fn strength_diverges_as_the_explained_share_approaches_one() {
        let mut previous = 0.0;
        for k in 1..=8 {
            let noise = 10.0_f64.powi(-k);
            let s = arrow_strengths(&single_parent(1.0, 1.0, noise)).unwrap()[0].strength;
            // `1 − r = σ²/(1 + σ²)` computed from the exact complement.
            let want = -0.5 * (noise * noise / (1.0 + noise * noise)).ln();
            assert!((s - want).abs() < 1e-12 * want.abs().max(1.0), "k={k}: {s} vs {want}");
            assert!(s > previous);
            previous = s;
        }
        assert!(previous > 9.0);
    }

    /// Two uncorrelated parents `x`, `z` of `y = x + z + N(0, 1)`, all unit variance. The joint
    /// covariance `Σ` has determinant 1 and the covariance with `x → y` cut has determinant 2
    /// and `tr(Σ_cut⁻¹Σ) = 3`, so the divergence is `½·ln 2`; the normalised form with
    /// `Var(y) = 3` would give `½·ln(3/2)`, which is not the divergence.
    #[test]
    fn strength_with_another_parent_matches_the_exact_divergence() {
        let mut graph = Dag::with_variables(3);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
        graph.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
        let model =
            CompiledCausalModel::compile(graph).unwrap().with_mechanisms(CompiledMechanismStore {
                slots: Arc::from([
                    linear_slot(&[], 1.0),
                    linear_slot(&[], 1.0),
                    linear_slot(&[1.0, 1.0], 1.0),
                ]),
            });
        for arrow in arrow_strengths(&model).unwrap() {
            assert!((arrow.strength - 0.5 * 2.0_f64.ln()).abs() < 1e-14, "{}", arrow.strength);
            assert!((arrow.variance_contribution - 1.0).abs() < 1e-14);
        }
    }

    /// Correlated parents (diamond with a chord) against the independent exact divergences of
    /// the conformance fixture, including the edge whose variance contribution exceeds
    /// `Var(child)`.
    #[test]
    fn correlated_parent_strengths_match_the_exact_divergence() {
        let fixture: ArrowFixture = serde_json::from_str(include_str!(
            "../../../assurance/verification/conformance/attribution/arrow_strength/expected.json"
        ))
        .unwrap();
        let block = fixture.correlated_parents;
        let index = |name: &str| block.nodes.iter().position(|n| n == name).unwrap() as u32;
        let mut graph = Dag::with_variables(block.nodes.len() as u32);
        for e in &block.edges {
            graph
                .insert_directed(
                    DenseNodeId::from_raw(index(&e.parent)),
                    DenseNodeId::from_raw(index(&e.child)),
                )
                .unwrap();
        }
        let compiled = CompiledCausalModel::compile(graph).unwrap();
        let slots: Vec<MechanismSlot> = block
            .nodes
            .iter()
            .enumerate()
            .map(|(child, name)| {
                let gather = compiled.gather_for(DenseNodeId::from_raw(child as u32)).unwrap();
                let coeffs: Vec<f64> = gather
                    .parents
                    .iter()
                    .map(|p| {
                        block
                            .edges
                            .iter()
                            .find(|e| index(&e.parent) as usize == p.as_usize() && e.child == *name)
                            .unwrap()
                            .coefficient
                    })
                    .collect();
                linear_slot(&coeffs, block.sigma[name])
            })
            .collect();
        let model = compiled.with_mechanisms(CompiledMechanismStore { slots: Arc::from(slots) });
        let got = arrow_strengths(&model).unwrap();
        assert_eq!(got.len(), block.edges.len());
        for want in &block.edges {
            let e = got
                .iter()
                .find(|e| {
                    e.parent == VariableId::from_raw(index(&want.parent))
                        && e.child == VariableId::from_raw(index(&want.child))
                })
                .expect("edge");
            assert!((e.strength - want.strength).abs() < 1e-12, "{}→{}", want.parent, want.child);
            assert!(
                (e.variance_contribution - want.variance_contribution).abs() < 1e-12,
                "{}→{}",
                want.parent,
                want.child
            );
        }
    }

    /// A child with no noise variance of its own makes the divergence infinite: refused, not
    /// returned as an infinity. A zero edge into such a child is still a zero strength.
    #[test]
    fn strength_refuses_a_noiseless_child_unless_the_edge_is_null() {
        let err = arrow_strengths(&single_parent(1.0, 1.0, 0.0)).unwrap_err();
        assert!(matches!(err, AttributionError::InvalidInput { .. }), "{err:?}");
        let null_edge = arrow_strengths(&single_parent(1.0, 0.0, 0.0)).unwrap();
        assert_eq!((null_edge[0].strength).abs().to_bits(), 0.0_f64.to_bits());
        let no_variance_parent = arrow_strengths(&single_parent(0.0, 3.0, 0.0)).unwrap();
        assert_eq!((no_variance_parent[0].strength).abs().to_bits(), 0.0_f64.to_bits());
        let overflow = arrow_strengths(&single_parent(1e300, 1e10, 1e-10)).unwrap_err();
        assert!(matches!(overflow, AttributionError::InvalidInput { .. }), "{overflow:?}");
    }

    /// Variance must compose through a chain, not just come off the roots.
    ///
    /// `x → m → y` with `Var(x) = 4`, `m = 3x + N(0, 1)` gives `Var(m) = 9·4 + 1 = 37`, so the
    /// `m → y` edge with `β = 2` has variance contribution `4·37 = 148`. A diagonal-only propagation that
    /// forgot to carry `m`'s inherited variance would report `4·1 = 4`.
    #[test]
    fn variance_propagates_through_a_chain() {
        let mut graph = Dag::with_variables(3);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        graph.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
        let compiled = CompiledCausalModel::compile(graph).unwrap();
        let model = compiled.with_mechanisms(CompiledMechanismStore {
            slots: Arc::from([
                MechanismSlot::LinearGaussian { intercept: 0.0, coeffs: Arc::from([]), sigma: 2.0 },
                MechanismSlot::LinearGaussian {
                    intercept: 0.0,
                    coeffs: Arc::from([3.0]),
                    sigma: 1.0,
                },
                MechanismSlot::LinearGaussian {
                    intercept: 0.0,
                    coeffs: Arc::from([2.0]),
                    sigma: 1.0,
                },
            ]),
        });
        let variances = model_implied_variances(&model).unwrap();
        assert!((variances[0] - 4.0).abs() < 1e-12, "Var(x)={}", variances[0]);
        assert!((variances[1] - 37.0).abs() < 1e-12, "Var(m)={}", variances[1]);
        assert!((variances[2] - 149.0).abs() < 1e-12, "Var(y)={}", variances[2]);

        let arrows = arrow_strengths(&model).unwrap();
        let m_to_y = arrows
            .iter()
            .find(|e| e.parent == VariableId::from_raw(1) && e.child == VariableId::from_raw(2))
            .unwrap();
        assert!(
            (m_to_y.variance_contribution - 148.0).abs() < 1e-12,
            "m→y variance contribution={}",
            m_to_y.variance_contribution
        );
        // The m → y noise is N(0, 1), so the strength is ½·ln(1 + 148).
        assert!((m_to_y.strength - 0.5 * 149.0_f64.ln()).abs() < 1e-12);
    }
}
