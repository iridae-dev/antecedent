//! Observational and interventional batch sampling.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{
    CausalRng, ExecutionContext, Intervention, MechanismOverride, StochasticPolicy,
};
use antecedent_kernels::{kish_ess, normalize_log_weights, standard_normal};

use crate::batch::{MechanismWorkspace, ParentBatch, ValueBatch, ValueBatchMut};
use crate::compile::{CompiledCausalModel, MechanismSlot, ParentGatherPlan};
use crate::error::ModelError;
use crate::mechanism::{evaluate_column, sample_column};
use crate::overlay::{InterventionOverlay, ModelView};
use crate::program::{ProgramKind, apply_node_program};

/// Sample `n_rows` observational draws from a fitted model.
///
/// # Errors
///
/// Unfitted mechanisms or shape errors.
pub fn sample_observational(
    model: &CompiledCausalModel,
    n_rows: usize,
    rng: &mut CausalRng,
    ws: &mut MechanismWorkspace,
    ctx: &ExecutionContext,
) -> Result<ValueBatch, ModelError> {
    let view = ModelView::observational(model);
    sample_with_overlay_admitted(&view, n_rows, rng, ws, None, Some(ctx))
}

/// Lease `rows * width` `f64` cells before the sampler allocates them.
///
/// With a context the lease is taken on its pool; without one the workflow account bound by
/// [`antecedent_core::numerical_admission`] is charged, and a direct call outside any
/// workflow has no pool and returns `None`. Hold the lease until the buffer is dropped.
pub(crate) fn admit_cells(
    ctx: Option<&ExecutionContext>,
    rows: usize,
    width: usize,
) -> Result<Option<antecedent_core::execution::AdmissionLease>, ModelError> {
    let required = rows
        .checked_mul(width)
        .and_then(|cells| cells.checked_mul(size_of::<f64>()))
        .and_then(|bytes| u64::try_from(bytes).ok());
    let Some(bytes) = required else {
        return Err(ModelError::ResourceLimit {
            message: "sample buffer",
            required_bytes: u64::MAX,
            limit_bytes: ctx.and_then(ExecutionContext::memory_limit_bytes).unwrap_or(u64::MAX),
        });
    };
    let outcome = match ctx {
        Some(ctx) => Some(ctx.acquire_admission(0, bytes)),
        None => antecedent_core::numerical_admission::acquire(bytes),
    };
    outcome.transpose().map_err(|error| {
        crate::error::admission_error(error, "sample buffer", bytes, || {
            ctx.map_or(0, |ctx| ctx.admission().available().bytes())
        })
    })
}

/// Sample observational draws into a caller-owned column-major buffer.
///
/// `values` must be at least `n_rows * n_nodes`. The buffer is overwritten,
/// not grown; coalition loops can reuse one allocation across masks.
///
/// # Errors
///
/// Unfitted mechanisms, `n_rows == 0`, or a short buffer.
pub fn sample_observational_into(
    model: &CompiledCausalModel,
    n_rows: usize,
    rng: &mut CausalRng,
    ws: &mut MechanismWorkspace,
    values: &mut [f64],
    ctx: &ExecutionContext,
) -> Result<(), ModelError> {
    let view = ModelView::observational(model);
    sample_with_overlay_polled(&view, n_rows, rng, ws, values, Some(ctx))
}

/// Sample under interventions (compiled to an overlay; model is not cloned).
///
/// # Errors
///
/// Overlay / mechanism failures.
pub fn sample_interventional(
    model: &CompiledCausalModel,
    interventions: &[Intervention],
    n_rows: usize,
    rng: &mut CausalRng,
    ws: &mut MechanismWorkspace,
    ctx: &ExecutionContext,
) -> Result<ValueBatch, ModelError> {
    let overlay = InterventionOverlay::from_interventions(model, interventions)?;
    let view = ModelView::with_overlay(model, overlay);
    sample_with_overlay_ctx(&view, n_rows, rng, ws, Some(ctx))
}

/// Core ancestral sampler with overlay.
///
/// # Errors
///
/// Mechanism failures, or an overlay with a node both hard-set and shifted
/// (see [`InterventionOverlay::validate`]).
pub fn sample_with_overlay(
    view: &ModelView<'_>,
    n_rows: usize,
    rng: &mut CausalRng,
    ws: &mut MechanismWorkspace,
) -> Result<ValueBatch, ModelError> {
    sample_with_overlay_ctx(view, n_rows, rng, ws, None)
}

/// [`sample_with_overlay`] under an execution context, so a value program polls the
/// context's cancellation token and honours its memory limit.
fn sample_with_overlay_ctx(
    view: &ModelView<'_>,
    n_rows: usize,
    rng: &mut CausalRng,
    ws: &mut MechanismWorkspace,
    ctx: Option<&ExecutionContext>,
) -> Result<ValueBatch, ModelError> {
    sample_with_overlay_admitted(view, n_rows, rng, ws, ctx, ctx)
}

/// [`sample_with_overlay_ctx`] that charges the output to `admit` and polls `poll`.
fn sample_with_overlay_admitted(
    view: &ModelView<'_>,
    n_rows: usize,
    rng: &mut CausalRng,
    ws: &mut MechanismWorkspace,
    poll: Option<&ExecutionContext>,
    admit: Option<&ExecutionContext>,
) -> Result<ValueBatch, ModelError> {
    let n_nodes = view.model.n_nodes();
    let _admitted = admit_cells(admit, n_rows, n_nodes)?;
    let mut values_buf = vec![0.0; n_rows.saturating_mul(n_nodes)];
    sample_with_overlay_polled(view, n_rows, rng, ws, &mut values_buf, poll)?;
    Ok(ValueBatch { n_rows, n_nodes, values: std::sync::Arc::from(values_buf) })
}

/// Ancestral sample into a caller-owned column-major buffer.
///
/// # Errors
///
/// Shape, overlay, or mechanism failures.
pub fn sample_with_overlay_into(
    view: &ModelView<'_>,
    n_rows: usize,
    rng: &mut CausalRng,
    ws: &mut MechanismWorkspace,
    values: &mut [f64],
) -> Result<(), ModelError> {
    sample_with_overlay_polled(view, n_rows, rng, ws, values, None)
}

fn sample_with_overlay_polled(
    view: &ModelView<'_>,
    n_rows: usize,
    rng: &mut CausalRng,
    ws: &mut MechanismWorkspace,
    values: &mut [f64],
    ctx: Option<&ExecutionContext>,
) -> Result<(), ModelError> {
    if n_rows == 0 {
        return Err(ModelError::Shape { message: "n_rows must be > 0".into() });
    }
    // Overlays reaching here need not have come from `from_interventions` — this is a
    // public entry point taking a caller-built `ModelView`, so the invariant the hard-set
    // branch below relies on is re-established rather than assumed.
    view.overlay.validate()?;
    let model = view.model;
    let n_nodes = model.n_nodes();
    let mut values = ValueBatchMut::new(n_rows, n_nodes, values)?;
    let overlay = view.overlay.as_ref();

    // Gather target hoisted out of the node loop (grow-only) so the parent
    // batch borrows a buffer disjoint from `ws` — `sample_column` needs
    // `&mut ws` while parents stay alive, which previously forced a fresh
    // `to_vec` per node.
    let mut parent_buf: Vec<f64> = Vec::new();
    let eval = NodeEvaluation { model, overlay, ctx };
    for gather in overlay.gathers(model) {
        let need = gather.n_parents().max(1).saturating_mul(n_rows);
        if parent_buf.len() < need {
            parent_buf.resize(need, 0.0);
        }
        gather.gather(values.values, n_rows, &mut parent_buf);
        let parents = ParentBatch {
            n_rows,
            n_parents: gather.n_parents(),
            values: &parent_buf[..gather.n_parents().saturating_mul(n_rows)],
        };
        evaluate_node(eval, gather, parents, NodeNoise::Draw(rng), &mut values, ws)?;
    }

    Ok(())
}

/// Where a node's exogenous noise comes from when [`evaluate_node`] fills its column.
pub enum NodeNoise<'a> {
    /// Draw the noise inline from the sampler's single sequential stream.
    Draw(&'a mut CausalRng),
    /// Read the noise from a retained column. Stochastic policies, which have no
    /// retained noise, draw from `policy_rng`.
    Column {
        /// Retained noise for this node, one value per row.
        noise: &'a [f64],
        /// Stream driving a stochastic-policy node.
        policy_rng: &'a mut CausalRng,
    },
}

/// What [`evaluate_node`] evaluates a node against: the compiled model, the overlay, and
/// the optional execution context a value program polls for cancellation and memory.
#[derive(Clone, Copy)]
pub struct NodeEvaluation<'a> {
    /// Compiled plan.
    pub model: &'a CompiledCausalModel,
    /// Intervention overlay.
    pub overlay: &'a InterventionOverlay,
    /// Context for cancellation and the hard memory limit (`None`: unpolled).
    pub ctx: Option<&'a ExecutionContext>,
}

/// Fill one node's column under an overlay: the single statement of the per-node
/// precedence shared by forward sampling, conditional sampling, noise replay and
/// counterfactual world evaluation, so they cannot diverge.
///
/// Precedence: a hard set wins outright; then an assignment program (the mechanism is
/// not evaluated); then a stochastic policy (plus shift); then a soft mechanism override
/// (which must share the fitted noise semantics) or the fitted mechanism, evaluated on
/// drawn or retained noise, plus the additive shift; last a transform program, which
/// replaces the generated value and so keeps the node's noise and incoming edges.
/// `values` holds the batch built so far: a program reads other nodes' columns from it,
/// and the dependency order ([`InterventionOverlay::gathers`]) guarantees they are final.
///
/// # Errors
///
/// Cross-family soft override, mechanism failures, program failures or shape errors.
pub fn evaluate_node(
    eval: NodeEvaluation<'_>,
    gather: &ParentGatherPlan,
    parents: ParentBatch<'_>,
    noise: NodeNoise<'_>,
    values: &mut ValueBatchMut<'_>,
    ws: &mut MechanismWorkspace,
) -> Result<(), ModelError> {
    evaluate_node_impl(eval, gather, NodeParents::Gathered(parents), noise, values, ws)
}

/// Evaluate one node with its parent values already present in the world.
/// Linear replay borrows disjoint columns. Other mechanisms gather only after
/// the overlay has determined that the mechanism needs its parents.
///
/// # Errors
/// As for [`evaluate_node`].
#[doc(hidden)]
pub fn evaluate_node_from_world(
    eval: NodeEvaluation<'_>,
    gather: &ParentGatherPlan,
    parent_buf: &mut Vec<f64>,
    noise: NodeNoise<'_>,
    values: &mut ValueBatchMut<'_>,
    ws: &mut MechanismWorkspace,
) -> Result<(), ModelError> {
    evaluate_node_impl(eval, gather, NodeParents::InWorld(parent_buf), noise, values, ws)
}

enum NodeParents<'a> {
    Gathered(ParentBatch<'a>),
    InWorld(&'a mut Vec<f64>),
}

fn evaluate_node_impl(
    eval: NodeEvaluation<'_>,
    gather: &ParentGatherPlan,
    parents: NodeParents<'_>,
    noise: NodeNoise<'_>,
    values: &mut ValueBatchMut<'_>,
    ws: &mut MechanismWorkspace,
) -> Result<(), ModelError> {
    let NodeEvaluation { model, overlay, ctx } = eval;
    let node = gather.child;
    let idx = node.as_usize();
    let n_rows = match &parents {
        NodeParents::Gathered(batch) => batch.n_rows,
        NodeParents::InWorld(_) => values.n_rows,
    };
    if let Some(v) = overlay.hard_set[idx] {
        values.column_mut(idx)?.fill(v);
        return Ok(());
    }
    let program = overlay.program_at(idx);
    if let Some(assign) = program.filter(|p| p.kind() == ProgramKind::Assign) {
        return apply_node_program(assign, values, idx, &mut ws.program_scratch, ctx);
    }
    // Keep the output shape check ahead of policy and soft-override validation.
    values.column_mut(idx)?;
    if let Some(policy) = &overlay.stochastic[idx] {
        let rng = match noise {
            NodeNoise::Draw(rng) => rng,
            NodeNoise::Column { policy_rng, .. } => policy_rng,
        };
        sample_stochastic(policy, n_rows, rng, values.column_mut(idx)?)?;
    } else {
        let existing = model.mechanisms.get(node);
        let owned;
        let slot = if let Some(soft) = &overlay.soft[idx] {
            refuse_cross_family_soft(existing, soft)?;
            owned = soft_to_slot(soft, gather.n_parents())?;
            &owned
        } else {
            existing
        };
        match (parents, noise, slot) {
            (
                NodeParents::InWorld(_),
                NodeNoise::Column { noise, .. },
                MechanismSlot::LinearGaussian { intercept, coeffs, .. }
                | MechanismSlot::HierarchicalLinear { intercept, coeffs, .. }
                | MechanismSlot::Bvar { intercept, coeffs, .. },
            ) => {
                if noise.len() < n_rows {
                    return Err(ModelError::Shape { message: "evaluate buffers too short".into() });
                }
                if coeffs.len() != gather.n_parents() {
                    return Err(ModelError::Shape {
                        message: "linear gaussian coeff length != n_parents".into(),
                    });
                }
                let (before, child_and_after) = values.values.split_at_mut(idx * n_rows);
                let (out, after) = child_and_after.split_at_mut(n_rows);
                let columns: Vec<_> = gather
                    .parents
                    .iter()
                    .map(|parent| {
                        let parent = parent.as_usize();
                        let (data, column) = if parent < idx {
                            (&*before, parent)
                        } else {
                            (&*after, parent - idx - 1)
                        };
                        &data[column * n_rows..(column + 1) * n_rows]
                    })
                    .collect();
                crate::mechanism::evaluate_linear_with_noise(
                    *intercept, coeffs, &columns, noise, out,
                );
            }
            (parents, noise, slot) => {
                let parents = match parents {
                    NodeParents::Gathered(batch) => batch,
                    NodeParents::InWorld(buf) => {
                        let len = gather.n_parents().saturating_mul(n_rows);
                        if buf.len() < len {
                            buf.resize(len, 0.0);
                        }
                        gather.gather(values.values, n_rows, buf);
                        ParentBatch { n_rows, n_parents: gather.n_parents(), values: &buf[..len] }
                    }
                };
                let out = values.column_mut(idx)?;
                match noise {
                    NodeNoise::Draw(rng) => sample_column(slot, parents, rng, out, ws)?,
                    NodeNoise::Column { noise, .. } => {
                        evaluate_column(slot, parents, noise, out, ws)?;
                    }
                }
            }
        }
    }
    apply_shift(values.column_mut(idx)?, overlay.shifts[idx]);
    if let Some(transform) = program {
        apply_node_program(transform, values, idx, &mut ws.program_scratch, ctx)?;
    }
    Ok(())
}

/// Soft overrides must share noise semantics with the fitted mechanism. Reusing a
/// Discrete Uniform(0,1) residual as an additive Gaussian U (or the reverse) is not
/// a well-defined counterfactual.
///
/// # Errors
///
/// [`ModelError::Unsupported`] when the fitted slot and override disagree on noise kind.
pub fn refuse_cross_family_soft(
    existing: &MechanismSlot,
    soft: &MechanismOverride,
) -> Result<(), ModelError> {
    let have = noise_kind_slot(existing);
    let want = noise_kind_override(soft.family_id.as_ref());
    if have == "any" || have == want {
        return Ok(());
    }
    Err(ModelError::Unsupported {
        message: format!(
            "cross-family soft override refused: fitted `{have}` vs override `{}` (`{want}`)",
            soft.family_id
        ),
    })
}

fn noise_kind_slot(slot: &MechanismSlot) -> &'static str {
    match slot {
        MechanismSlot::Dynamic { mechanism, .. }
            if mechanism.noise_meaning() == crate::compile::DynamicNoiseMeaning::UnitUniform =>
        {
            // Its noise is a unit-interval rank, which no other family's override reads.
            "dynamic_unit_uniform"
        }
        MechanismSlot::Vacant | MechanismSlot::Pending { .. } | MechanismSlot::Dynamic { .. } => {
            "any"
        }
        MechanismSlot::LinearGaussian { .. }
        | MechanismSlot::HierarchicalLinear { .. }
        | MechanismSlot::LinearBasis { .. }
        | MechanismSlot::TreeAdditive { .. }
        | MechanismSlot::Bvar { .. } => "additive_gaussian",
        MechanismSlot::Discrete { .. }
        | MechanismSlot::DiscreteBasis { .. }
        | MechanismSlot::TreeCategorical { .. } => "discrete",
        MechanismSlot::Constant { .. } => "constant",
        MechanismSlot::LinearGaussianStateSpace { .. }
        | MechanismSlot::ConditionalLinearGaussianStateSpace { .. } => "lgssm",
        MechanismSlot::GaussianProcess { .. } => "gaussian_process",
    }
}

fn noise_kind_override(family_id: &str) -> &'static str {
    match family_id {
        "linear_gaussian" | "hierarchical_linear" | "bvar" | "additive_shift" => {
            "additive_gaussian"
        }
        "discrete" => "discrete",
        "constant" => "constant",
        "lgssm" | "conditional_lgssm" => "lgssm",
        "gaussian_process" => "gaussian_process",
        _ => "unknown",
    }
}

/// Observed node values a conditional interventional sample is clamped to
/// (`values[i]` is the evidence for `nodes[i]`).
#[derive(Debug, Clone, Copy)]
pub struct ConditionEvidence<'a> {
    /// Conditioning nodes.
    pub nodes: &'a [antecedent_graph::DenseNodeId],
    /// Observed value of each conditioning node.
    pub values: &'a [f64],
}

/// Sample under interventions conditioned on observed node values.
///
/// Strategy:
/// 1. **Rejection sampling** when conditions match within `1e-9` (exact / discrete).
/// 2. **Forward likelihood-weighting SIR** when rejection under-accepts: walk the mutilated
///    graph in topological order, clamp each conditioned node to its evidence value while
///    accumulating `∏_c p(condition_c | parents_c)`, sample every other node (including
///    descendants of evidence) from its mechanism given already-clamped parents, then
///    resample. A propose-then-clamp path would leave descendants drawn under the
///    unconditioned proposal parents — those draws are not conditional.
///
/// Conditioning nodes must not be hard-intervened.
///
/// # Errors
///
/// Empty condition, intervened condition nodes, density failures, or empty weights.
pub fn sample_conditional_interventional(
    model: &CompiledCausalModel,
    interventions: &[Intervention],
    evidence: &ConditionEvidence<'_>,
    n_rows: usize,
    rng: &mut CausalRng,
    ws: &mut MechanismWorkspace,
    ctx: &ExecutionContext,
) -> Result<ValueBatch, ModelError> {
    let (batch, report) = sample_conditional_interventional_reported(
        model,
        interventions,
        evidence,
        n_rows,
        rng,
        ws,
        ctx,
    )?;
    if let Some(shortfall) = report.ess_shortfall() {
        return Err(ModelError::Numerical {
            message: format!(
                "conditional do: likelihood weights are degenerate (effective sample size \
                 {:.2} of {} particles, need at least {:.1}, after growing the particle set \
                 {LW_MAX_PARTICLE_GROWTH}x); the evidence is too far in the tail of the model \
                 to condition on by likelihood weighting",
                shortfall.effective_sample_size, report.particles, shortfall.floor
            ),
        });
    }
    Ok(batch)
}

/// How a conditional draw was produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConditionalSampleMethod {
    /// Exact-match rejection sampling (discrete or point-mass evidence).
    Rejection,
    /// Likelihood weighting followed by systematic resampling.
    LikelihoodWeighting,
}

/// A likelihood-weighting pass that stopped before its Kish effective sample size reached the
/// floor, at the largest particle set the growth budget allows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EssShortfall {
    /// Kish effective sample size reached by the final particle set.
    pub effective_sample_size: f64,
    /// Effective sample size the pass required.
    pub floor: f64,
}

/// Diagnostics of one conditional draw (see [`sample_conditional_interventional_reported`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConditionalSampleReport {
    /// Method that produced the rows.
    pub method: ConditionalSampleMethod,
    /// Particles (or candidate rows) the final pass used.
    pub particles: usize,
    /// Kish effective sample size of the final weights (`None` for rejection sampling,
    /// whose accepted rows are unweighted).
    pub effective_sample_size: Option<f64>,
    /// Effective sample size the pass required (`None` for rejection sampling).
    pub ess_floor: Option<f64>,
}

impl ConditionalSampleReport {
    /// The shortfall against the effective-sample-size floor, or `None` when the floor was met
    /// (always `None` for rejection sampling).
    #[must_use]
    pub fn ess_shortfall(&self) -> Option<EssShortfall> {
        match (self.effective_sample_size, self.ess_floor) {
            (Some(effective_sample_size), Some(floor))
                if !(effective_sample_size.is_finite() && effective_sample_size >= floor) =>
            {
                Some(EssShortfall { effective_sample_size, floor })
            }
            _ => None,
        }
    }
}

/// [`sample_conditional_interventional`] that returns what the draw achieved instead of
/// refusing a likelihood-weighting pass whose effective sample size stays below its floor.
///
/// The rows are then a resample of the largest particle set the growth budget allows; inspect
/// [`ConditionalSampleReport::ess_shortfall`] before treating them as an adequate sample of the
/// conditional law. Unusable weights (all zero or non-finite) are still an error.
///
/// # Errors
///
/// Empty condition, intervened condition nodes, density failures, or empty weights.
pub fn sample_conditional_interventional_reported(
    model: &CompiledCausalModel,
    interventions: &[Intervention],
    evidence: &ConditionEvidence<'_>,
    n_rows: usize,
    rng: &mut CausalRng,
    ws: &mut MechanismWorkspace,
    ctx: &ExecutionContext,
) -> Result<(ValueBatch, ConditionalSampleReport), ModelError> {
    let ConditionEvidence { nodes: condition_nodes, values: condition_values } = *evidence;
    if condition_nodes.is_empty() || condition_values.len() != condition_nodes.len() {
        return Err(ModelError::Shape {
            message: "conditional interventional sampling needs matching condition_nodes/values"
                .into(),
        });
    }
    if n_rows == 0 {
        return Err(ModelError::Shape { message: "n_rows must be > 0".into() });
    }
    let overlay = InterventionOverlay::from_interventions(model, interventions)?;
    for &node in condition_nodes {
        let idx = node.as_usize();
        if idx >= model.n_nodes() {
            return Err(ModelError::Shape { message: "condition node out of range".into() });
        }
        if overlay.hard_set[idx].is_some() {
            return Err(ModelError::Unsupported {
                message: "cannot condition on a hard-intervened node".into(),
            });
        }
        // A soft/stochastic override on a condition node would make the importance weight
        // below (`sample_conditional_interventional_lw`) inconsistent: the proposal draws
        // for that node come from `overlay.soft`/`overlay.stochastic`, but the weight is
        // computed against the model's *original* mechanism
        // (`log_prob_column(model.mechanisms.get(node), ...)`), which never consults the
        // overlay. That mismatch would silently bias the conditional estimate instead of
        // erroring, so reject it here — matching the hard-set posture above — rather than
        // letting it through.
        if overlay.soft[idx].is_some() || overlay.stochastic[idx].is_some() {
            return Err(ModelError::Unsupported {
                message: "cannot condition on a soft- or stochastic-intervened node".into(),
            });
        }
        // A program rewrites the node's value after (or instead of) its mechanism, so the
        // density the weight is computed from would no longer describe the clamped node.
        if overlay.program_at(idx).is_some() {
            return Err(ModelError::Unsupported {
                message: "cannot condition on a node carrying a value program".into(),
            });
        }
    }

    let n_nodes = model.n_nodes();
    // Exact-match rejection only makes sense for evidence with positive probability, i.e.
    // conditioning nodes whose mechanism is discrete (or a point mass). For a continuous
    // condition the acceptance probability is zero, so drawing candidates would burn the
    // whole attempt budget for nothing: go straight to likelihood weighting.
    let discrete_evidence = condition_nodes.iter().all(|&node| {
        matches!(
            model.mechanisms.get(node),
            MechanismSlot::Discrete { .. }
                | MechanismSlot::DiscreteBasis { .. }
                | MechanismSlot::TreeCategorical { .. }
                | MechanismSlot::Constant { .. }
        )
    });
    if discrete_evidence {
        let _accepted_admitted = admit_cells(Some(ctx), n_rows, n_nodes)?;
        let mut accepted = vec![0.0; n_rows * n_nodes];
        let mut got = 0usize;
        let max_attempts = n_rows.saturating_mul(100).max(100);
        // Overlay built once; candidates are drawn in batches (one workspace preparation
        // and one allocation per batch, not per candidate row).
        let overlay = InterventionOverlay::from_interventions(model, interventions)?;
        let view = ModelView::with_overlay(model, overlay);
        let batch_rows = n_rows.clamp(256, 65_536);
        let mut drawn = 0usize;
        while got < n_rows && drawn < max_attempts {
            let rows = batch_rows.min(max_attempts - drawn);
            let batch = sample_with_overlay_ctx(&view, rows, rng, ws, Some(ctx))?;
            drawn += rows;
            let cond_cols: Vec<&[f64]> = condition_nodes
                .iter()
                .map(|node| batch.column(node.as_usize()))
                .collect::<Result<_, _>>()?;
            for r in 0..rows {
                if got >= n_rows {
                    break;
                }
                let matches_evidence = cond_cols
                    .iter()
                    .zip(condition_values)
                    .all(|(col, &target)| (col[r] - target).abs() <= 1e-9);
                if !matches_evidence {
                    continue;
                }
                for node in 0..n_nodes {
                    accepted[node * n_rows + got] = batch.column(node)?[r];
                }
                got += 1;
            }
        }
        if got >= n_rows {
            let _ = ctx;
            let report = ConditionalSampleReport {
                method: ConditionalSampleMethod::Rejection,
                particles: drawn,
                effective_sample_size: None,
                ess_floor: None,
            };
            return Ok((ValueBatch { n_rows, n_nodes, values: accepted.into() }, report));
        }
    }

    // Likelihood-weighting / SIR for continuous conditions.
    sample_conditional_interventional_lw(model, interventions, evidence, n_rows, rng, ws, ctx)
}

fn sample_conditional_interventional_lw(
    model: &CompiledCausalModel,
    interventions: &[Intervention],
    evidence: &ConditionEvidence<'_>,
    n_rows: usize,
    rng: &mut CausalRng,
    ws: &mut MechanismWorkspace,
    ctx: &ExecutionContext,
) -> Result<(ValueBatch, ConditionalSampleReport), ModelError> {
    let ConditionEvidence { nodes: condition_nodes, values: condition_values } = *evidence;
    let n_nodes = model.n_nodes();
    let base_particles = n_rows.saturating_mul(20).max(64);
    let overlay = InterventionOverlay::from_interventions(model, interventions)?;
    overlay.validate()?;

    let mut is_condition = vec![false; n_nodes];
    let mut condition_at = vec![0.0; n_nodes];
    for (ci, &node) in condition_nodes.iter().enumerate() {
        let idx = node.as_usize();
        is_condition[idx] = true;
        condition_at[idx] = condition_values[ci];
    }

    // Likelihood weighting with a Kish effective-sample-size floor fixed by the base particle
    // count. Evidence in a mechanism's tail concentrates the weights on a few particles; the
    // ESS grows about linearly with the particle count, so the particle set is redrawn (from
    // the same RNG stream) at double the size until the floor is met, up to
    // `LW_MAX_PARTICLE_GROWTH` times the base count. Evidence the base set already
    // represents draws no extra particles.
    let ess_floor = (0.05 * base_particles as f64).max(2.0);
    let mut n_particles = base_particles;
    let mut ess;
    let (particle_buf, weights) = loop {
        let (particle_buf, log_w) = weighted_particles(
            NodeEvaluation { model, overlay: &overlay, ctx: Some(ctx) },
            ClampedEvidence { is_condition: &is_condition, at: &condition_at },
            n_particles,
            rng,
            ws,
        )?;
        let weights = normalized_weights(&log_w)?;
        ess = kish_ess(&weights);
        if ess.is_finite() && ess >= ess_floor {
            break (particle_buf, weights);
        }
        if n_particles >= base_particles.saturating_mul(LW_MAX_PARTICLE_GROWTH) {
            // Out of growth budget: keep the largest set and report the shortfall.
            break (particle_buf, weights);
        }
        n_particles = n_particles.saturating_mul(2);
    };

    // Systematic resampling.
    let _accepted_admitted = admit_cells(Some(ctx), n_rows, n_nodes)?;
    let mut accepted = vec![0.0; n_rows * n_nodes];
    let u0 = rng.next_f64() / n_rows as f64;
    let mut cdf = 0.0;
    let mut idx = 0usize;
    for i in 0..n_rows {
        let target = u0 + i as f64 / n_rows as f64;
        while idx + 1 < n_particles && cdf + weights[idx] < target {
            cdf += weights[idx];
            idx += 1;
        }
        for node in 0..n_nodes {
            accepted[node * n_rows + i] = particle_buf[node * n_particles + idx];
        }
        // Evidence nodes stay at the conditioned values (already clamped above).
        for (ci, &node) in condition_nodes.iter().enumerate() {
            accepted[node.as_usize() * n_rows + i] = condition_values[ci];
        }
    }
    let _ = ctx;
    let report = ConditionalSampleReport {
        method: ConditionalSampleMethod::LikelihoodWeighting,
        particles: n_particles,
        effective_sample_size: Some(ess),
        ess_floor: Some(ess_floor),
    };
    Ok((ValueBatch { n_rows, n_nodes, values: accepted.into() }, report))
}

/// Largest multiple of the base particle count conditional likelihood weighting grows to
/// (by doubling) before it stops and reports an effective-sample-size shortfall.
const LW_MAX_PARTICLE_GROWTH: usize = 64;

/// Evidence a likelihood-weighted pass clamps: which nodes, and to what value.
#[derive(Clone, Copy)]
struct ClampedEvidence<'a> {
    is_condition: &'a [bool],
    at: &'a [f64],
}

/// One likelihood-weighted particle set: column-major particles and their log-weights.
///
/// Forward likelihood weighting: clamp evidence in topo order and sample every other node
/// (incl. descendants of evidence) from mechanisms given those clamps. Propose-from-do then
/// overwrite evidence leaves descendants drawn under the unconditioned proposal parents — not
/// a conditional draw.
fn weighted_particles(
    eval: NodeEvaluation<'_>,
    evidence: ClampedEvidence<'_>,
    n_particles: usize,
    rng: &mut CausalRng,
    ws: &mut MechanismWorkspace,
) -> Result<(Vec<f64>, Vec<f64>), ModelError> {
    use crate::mechanism::log_prob_column;

    let NodeEvaluation { model, overlay, .. } = eval;
    let ClampedEvidence { is_condition, at: condition_at } = evidence;

    let n_nodes = model.n_nodes();
    // Particles, log-weights, density scratch, and the clamped column.
    let _admitted = admit_cells(eval.ctx, n_particles, n_nodes.saturating_add(3))?;
    let mut particle_buf = vec![0.0; n_particles.saturating_mul(n_nodes)];
    let mut log_w = vec![0.0; n_particles];
    let mut lp_buf = vec![0.0; n_particles];
    let mut parent_buf: Vec<f64> = Vec::new();

    {
        let mut values = ValueBatchMut::new(n_particles, n_nodes, &mut particle_buf)?;
        for gather in overlay.gathers(model) {
            let node = gather.child;
            let idx = node.as_usize();
            let need = gather.n_parents().max(1).saturating_mul(n_particles);
            if parent_buf.len() < need {
                parent_buf.resize(need, 0.0);
            }
            gather.gather(values.values, n_particles, &mut parent_buf);
            let parents = ParentBatch {
                n_rows: n_particles,
                n_parents: gather.n_parents(),
                values: &parent_buf[..gather.n_parents().saturating_mul(n_particles)],
            };

            if is_condition[idx] {
                let c = condition_at[idx];
                values.column_mut(idx)?.fill(c);
                let conditioned = vec![c; n_particles];
                log_prob_column(model.mechanisms.get(node), &conditioned, parents, &mut lp_buf)?;
                for p in 0..n_particles {
                    if !lp_buf[p].is_finite() {
                        return Err(ModelError::Unsupported {
                            message: format!(
                                "conditional do: mechanism for node {node:?} cannot provide a finite density \
                                 for likelihood weighting"
                            ),
                        });
                    }
                    log_w[p] += lp_buf[p];
                }
                continue;
            }

            evaluate_node(eval, gather, parents, NodeNoise::Draw(rng), &mut values, ws)?;
        }
    }

    Ok((particle_buf, log_w))
}

/// Self-normalised importance weights from log-weights, refusing an all-non-finite or
/// zero-mass weight vector (no particle can then represent the conditional law).
fn normalized_weights(log_w: &[f64]) -> Result<Vec<f64>, ModelError> {
    normalize_log_weights(log_w).map_err(|why| ModelError::Unsupported {
        message: format!("conditional do: likelihood weights unusable: {why}"),
    })
}

/// Shape of a posterior-predictive sample: coefficient draws and rows sampled per draw.
#[derive(Debug, Clone, Copy)]
pub struct PredictiveDraws {
    /// Rows sampled for each coefficient draw.
    pub rows_per_draw: usize,
    /// Coefficient draws.
    pub n_draws: usize,
}

/// Posterior-predictive interventional sampling: for each coefficient draw block,
/// refresh `LinearGaussian` slots then sample. `draw_updater` mutates slots in place.
///
/// # Errors
///
/// Updater / sample failures.
pub fn sample_posterior_predictive<F>(
    model: &mut CompiledCausalModel,
    interventions: &[Intervention],
    draws: PredictiveDraws,
    rng: &mut CausalRng,
    ws: &mut MechanismWorkspace,
    mut draw_updater: F,
    ctx: &ExecutionContext,
) -> Result<ValueBatch, ModelError>
where
    F: FnMut(usize, &mut CompiledCausalModel) -> Result<(), ModelError>,
{
    let PredictiveDraws { rows_per_draw: n_rows_per_draw, n_draws } = draws;
    let n_nodes = model.n_nodes();
    let total_rows = n_rows_per_draw.saturating_mul(n_draws);
    let _admitted = admit_cells(Some(ctx), total_rows, n_nodes)?;
    let mut all = vec![0.0; total_rows * n_nodes];
    for d in 0..n_draws {
        draw_updater(d, model)?;
        let batch = sample_interventional(model, interventions, n_rows_per_draw, rng, ws, ctx)?;
        for node in 0..n_nodes {
            let src = batch.column(node)?;
            let dest_row0 = d * n_rows_per_draw;
            let dest = node * total_rows + dest_row0;
            all[dest..dest + n_rows_per_draw].copy_from_slice(src);
        }
    }
    Ok(ValueBatch { n_rows: total_rows, n_nodes, values: all.into() })
}

fn apply_shift(out: &mut [f64], shift: f64) {
    if shift != 0.0 {
        for v in out.iter_mut() {
            *v += shift;
        }
    }
}

/// Convert a soft [`MechanismOverride`] into a concrete mechanism slot.
///
/// `additive_shift` is rejected here — [`InterventionOverlay::from_interventions`] maps it
/// onto overlay shifts so sampling paths share noise semantics.
///
/// # Errors
///
/// Unknown family or shape mismatches.
pub fn soft_to_slot(
    soft: &MechanismOverride,
    n_parents: usize,
) -> Result<MechanismSlot, ModelError> {
    let family = soft.family_id.as_ref();
    if let Some(bad) = soft.parameters.iter().position(|p| !p.is_finite()) {
        return Err(ModelError::Numerical {
            message: format!(
                "soft override `{family}` parameter {bad} is not finite ({})",
                soft.parameters[bad]
            ),
        });
    }
    match family {
        "constant" => {
            match &soft.parameters[..] {
                [v] => Ok(MechanismSlot::Constant { value: *v }),
                _ => Err(ModelError::Shape {
                    message: "constant override needs exactly one value".into(),
                }),
            }
        }
        "additive_shift" => Err(ModelError::Unsupported {
            message: "additive_shift soft overrides must be applied as Intervention::Shift / overlay shifts"
                .into(),
        }),
        "linear_gaussian" => {
            if soft.parameters.len() < 2 + n_parents {
                return Err(ModelError::Shape {
                    message: "linear_gaussian override needs intercept, coeffs..., sigma".into(),
                });
            }
            let intercept = soft.parameters[0];
            let coeffs = std::sync::Arc::from(soft.parameters[1..=n_parents].to_vec());
            let sigma = positive(soft.parameters[1 + n_parents], "linear_gaussian sigma")?;
            Ok(MechanismSlot::LinearGaussian { intercept, coeffs, sigma })
        }
        "hierarchical_linear" => {
            if soft.parameters.len() < 3 + n_parents {
                return Err(ModelError::Shape {
                    message: "hierarchical_linear override needs intercept, coeffs..., sigma, shrinkage"
                        .into(),
                });
            }
            let intercept = soft.parameters[0];
            let coeffs = std::sync::Arc::from(soft.parameters[1..=n_parents].to_vec());
            let sigma = positive(soft.parameters[1 + n_parents], "hierarchical_linear sigma")?;
            let shrinkage = soft.parameters[2 + n_parents];
            if shrinkage < 0.0 {
                return Err(ModelError::Numerical {
                    message: format!("hierarchical_linear shrinkage must be >= 0, got {shrinkage}"),
                });
            }
            Ok(MechanismSlot::HierarchicalLinear { intercept, coeffs, sigma, shrinkage })
        }
        "bvar" => {
            if soft.parameters.len() < 2 + n_parents {
                return Err(ModelError::Shape {
                    message: "bvar override needs intercept, coeffs..., sigma".into(),
                });
            }
            let intercept = soft.parameters[0];
            let coeffs = std::sync::Arc::from(soft.parameters[1..=n_parents].to_vec());
            let sigma = positive(soft.parameters[1 + n_parents], "bvar sigma")?;
            Ok(MechanismSlot::Bvar { intercept, coeffs, sigma })
        }
        "discrete" => soft_discrete_slot(soft, n_parents),
        "conditional_lgssm" => {
            if soft.parameters.len() != 5 + n_parents {
                return Err(ModelError::Shape { message: "conditional_lgssm override needs intercept, coeffs..., a, process_std, obs_std, initial_mean".into() });
            }
            let k = 1 + n_parents;
            Ok(MechanismSlot::ConditionalLinearGaussianStateSpace {
                intercept: soft.parameters[0],
                coeffs: std::sync::Arc::from(soft.parameters[1..k].to_vec()),
                a: soft.parameters[k],
                process_std: positive(soft.parameters[k + 1], "conditional_lgssm process_std")?,
                obs_std: positive(soft.parameters[k + 2], "conditional_lgssm obs_std")?,
                initial_mean: soft.parameters[k + 3],
            })
        }
        "lgssm" => {
            if soft.parameters.len() < 4 {
                return Err(ModelError::Shape {
                    message: "lgssm override needs a, process_std, obs_std, initial_mean".into(),
                });
            }
            Ok(MechanismSlot::LinearGaussianStateSpace {
                a: soft.parameters[0],
                process_std: positive(soft.parameters[1], "lgssm process_std")?,
                obs_std: positive(soft.parameters[2], "lgssm obs_std")?,
                initial_mean: soft.parameters[3],
            })
        }
        "gaussian_process" => soft_gp_slot(soft, n_parents),
        other => Err(ModelError::Unsupported {
            message: format!("unknown soft override family {other}"),
        }),
    }
}

/// A strictly positive scale parameter. A non-positive one is refused, not clamped to a
/// tiny value: `sigma = -1` silently becoming a near-deterministic mechanism reports a
/// counterfactual the caller never asked for.
fn positive(value: f64, what: &str) -> Result<f64, ModelError> {
    if value > 0.0 {
        Ok(value)
    } else {
        Err(ModelError::Numerical {
            message: format!("soft override {what} must be finite and > 0, got {value}"),
        })
    }
}

/// A non-negative integer-valued parameter (a count or a size).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the guard admits only non-negative integral values up to u32::MAX, which fit usize on every supported target"
)]
fn count_param(value: f64, what: &str) -> Result<usize, ModelError> {
    if value >= 0.0 && value.fract() == 0.0 && value <= f64::from(u32::MAX) {
        Ok(value as usize)
    } else {
        Err(ModelError::Shape {
            message: format!("soft override {what} must be a non-negative integer, got {value}"),
        })
    }
}

fn soft_discrete_slot(
    soft: &MechanismOverride,
    n_parents: usize,
) -> Result<MechanismSlot, ModelError> {
    if soft.parameters.is_empty() {
        return Err(ModelError::Shape {
            message: "discrete override needs k, support..., probs/logits...".into(),
        });
    }
    let k = count_param(soft.parameters[0], "discrete k")?;
    if k == 0 {
        return Err(ModelError::Shape { message: "discrete override k must be > 0".into() });
    }
    if soft.parameters.len() < 1 + k {
        return Err(ModelError::Shape { message: "discrete override truncated support".into() });
    }
    let support: std::sync::Arc<[f64]> = std::sync::Arc::from(soft.parameters[1..=k].to_vec());
    let rest = &soft.parameters[1 + k..];
    if rest.len() == k {
        if rest.iter().any(|p| *p < 0.0) || rest.iter().sum::<f64>() <= 0.0 {
            return Err(ModelError::Numerical {
                message: "discrete override probabilities must be non-negative with a positive sum"
                    .into(),
            });
        }
        Ok(MechanismSlot::Discrete {
            support,
            probs: std::sync::Arc::from(rest.to_vec()),
            logit_coeffs: None,
        })
    } else if rest.len() == k * (1 + n_parents) {
        Ok(MechanismSlot::Discrete {
            support,
            probs: std::sync::Arc::from(vec![1.0 / k as f64; k]),
            logit_coeffs: Some(std::sync::Arc::from(rest.to_vec())),
        })
    } else {
        Err(ModelError::Shape {
            message: format!(
                "discrete override expects {k} probs or {} logits after support, got {}",
                k * (1 + n_parents),
                rest.len()
            ),
        })
    }
}

fn soft_gp_slot(soft: &MechanismOverride, n_parents: usize) -> Result<MechanismSlot, ModelError> {
    if soft.parameters.len() < 5 {
        return Err(ModelError::Shape {
            message: "gaussian_process override truncated header".into(),
        });
    }
    let length_scale = positive(soft.parameters[0], "gaussian_process length_scale")?;
    let variance = soft.parameters[1];
    if variance < 0.0 {
        return Err(ModelError::Numerical {
            message: format!("gaussian_process variance must be >= 0, got {variance}"),
        });
    }
    let noise_std = positive(soft.parameters[2], "gaussian_process noise_std")?;
    let n_train = count_param(soft.parameters[3], "gaussian_process n_train")?;
    let n_par = count_param(soft.parameters[4], "gaussian_process n_parents")?;
    if n_par != n_parents {
        return Err(ModelError::Shape {
            message: format!("gaussian_process override n_parents {n_par} != gather {n_parents}"),
        });
    }
    // Sizes come from user parameters: checked arithmetic, never a wrapped index.
    let x_len = n_train.checked_mul(n_par);
    let need = x_len.and_then(|x| x.checked_add(n_train)).and_then(|s| s.checked_add(5));
    let (Some(x_len), Some(need)) = (x_len, need) else {
        return Err(ModelError::Shape {
            message: "gaussian_process override size overflows".into(),
        });
    };
    if soft.parameters.len() < need {
        return Err(ModelError::Shape {
            message: format!(
                "gaussian_process override needs {need} params, got {}",
                soft.parameters.len()
            ),
        });
    }
    let x_train = std::sync::Arc::from(soft.parameters[5..5 + x_len].to_vec());
    let alpha = std::sync::Arc::from(soft.parameters[5 + x_len..need].to_vec());
    Ok(MechanismSlot::GaussianProcess {
        length_scale,
        variance,
        noise_std,
        // The packed layout carries no prior mean: an override is a zero-mean GP.
        mean: 0.0,
        x_train,
        n_train,
        n_parents: n_par,
        alpha,
        fit: crate::compile::GaussianProcessFit::Exact,
    })
}

/// Draw values from a stochastic intervention policy into `out`.
///
/// # Errors
///
/// Invalid policy parameters, a short output slice, or an unsupported policy variant.
/// Refusal occurs before the output or RNG is changed.
#[allow(
    clippy::needless_range_loop,
    reason = "index-based loop over parallel arrays; the subscript also names the matrix coordinate"
)]
pub fn sample_stochastic(
    policy: &StochasticPolicy,
    n_rows: usize,
    rng: &mut CausalRng,
    out: &mut [f64],
) -> Result<(), ModelError> {
    policy.validate().map_err(|error| ModelError::Unsupported { message: error.to_string() })?;
    if out.len() < n_rows {
        return Err(ModelError::Shape {
            message: format!("stochastic policy needs {n_rows} output values, got {}", out.len()),
        });
    }
    match policy {
        StochasticPolicy::Bernoulli { p } => {
            for i in 0..n_rows {
                out[i] = if rng.next_f64() < *p { 1.0 } else { 0.0 };
            }
            Ok(())
        }
        StochasticPolicy::Gaussian { mean, variance } => {
            let s = variance.sqrt();
            for i in 0..n_rows {
                out[i] = mean + s * standard_normal(rng);
            }
            Ok(())
        }
        StochasticPolicy::Categorical { probs } => {
            let raw_sum: f64 = probs.iter().sum();
            // Normal totals retain the existing distribution and stream. For an
            // overflowing or subnormal total, scale by the largest positive entry
            // before summation so normalization cannot overflow or collapse to zero.
            let scale = if raw_sum.is_finite() && raw_sum >= f64::MIN_POSITIVE {
                1.0
            } else {
                probs.iter().copied().fold(0.0_f64, f64::max)
            };
            let sum = if scale.to_bits() == 1.0_f64.to_bits() {
                raw_sum
            } else {
                probs.iter().map(|p| p / scale).sum()
            };
            // The last positive category is the rounding fallback: a zero-mass
            // trailing category must never be selected.
            let fallback = probs.iter().rposition(|p| *p > 0.0).expect("validated policy") as f64;
            for i in 0..n_rows {
                let u = rng.next_f64() * sum;
                let mut acc = 0.0;
                let mut chosen = fallback;
                for (k, &p) in probs.iter().enumerate() {
                    acc += p / scale;
                    if u < acc {
                        chosen = k as f64;
                        break;
                    }
                }
                out[i] = chosen;
            }
            Ok(())
        }
        _ => Err(ModelError::Unsupported { message: "unknown stochastic policy".into() }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::{MechanismRegistry, SelectionPolicy};
    use antecedent_core::{
        CausalSchemaBuilder, ExecutionContext, Intervention, MeasurementSpec, RoleHint,
        SmallRoleSet, Value, ValueType, VariableId,
    };
    use antecedent_data::column::{Float64Column, ValidityBitmap};
    use antecedent_data::{OwnedColumn, OwnedColumnarStorage, TabularData};
    use antecedent_graph::{Dag, DenseNodeId};
    use std::sync::Arc;

    #[test]
    fn replay_borrows_ordered_parents_and_preserves_coefficient_order() {
        let v = DenseNodeId::from_raw;
        let mut graph = Dag::with_variables(3);
        graph.insert_directed(v(2), v(1)).unwrap();
        graph.insert_directed(v(0), v(1)).unwrap();
        let model = CompiledCausalModel::compile(graph).unwrap();
        let mut slots = vec![MechanismSlot::Vacant; 3];
        let gather = model.parent_gathers.iter().find(|g| g.n_parents() == 2).unwrap().clone();
        slots[gather.child.as_usize()] = MechanismSlot::LinearGaussian {
            intercept: -0.5,
            coeffs: Arc::from([1.125, -2.0]),
            sigma: 1.0,
        };
        let model = model.with_mechanisms(crate::CompiledMechanismStore { slots: slots.into() });
        let view = ModelView::observational(&model);
        let eval = NodeEvaluation { model: &model, overlay: &view.overlay, ctx: None };
        let mut borrowed = [0.0; 9];
        for (&parent, input) in gather.parents.iter().zip([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]) {
            let start = 3 * parent.as_usize();
            borrowed[start..start + 3].copy_from_slice(&input);
        }
        let noise = [-0.0, 0.125, -0.75];
        let mut rng = CausalRng::from_seed(99);
        let mut ws = MechanismWorkspace::default();
        let mut parent_buf = Vec::new();
        evaluate_node_from_world(
            eval,
            &gather,
            &mut parent_buf,
            NodeNoise::Column { noise: &noise, policy_rng: &mut rng },
            &mut ValueBatchMut::new(3, 3, &mut borrowed).unwrap(),
            &mut ws,
        )
        .unwrap();
        let start = 3 * gather.child.as_usize();
        let actual: [f64; 3] = borrowed[start..start + 3].try_into().unwrap();
        assert_eq!(actual.map(f64::to_bits), [-7.375, -8.125, -9.875].map(f64::to_bits));
        assert!(parent_buf.is_empty());
    }

    fn fitted_chain() -> CompiledCausalModel {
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
        let yv: Vec<f64> = xv.iter().map(|x| 1.0 + 2.0 * x).collect();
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
        compiled.with_mechanisms(store)
    }

    #[test]
    fn stochastic_sampler_rejects_invalid_policies_and_short_output_before_mutation() {
        let invalid = [
            StochasticPolicy::bernoulli(f64::NAN),
            StochasticPolicy::bernoulli(-0.1),
            StochasticPolicy::bernoulli(1.1),
            StochasticPolicy::gaussian(f64::INFINITY, 1.0),
            StochasticPolicy::gaussian(0.0, 0.0),
            StochasticPolicy::gaussian(0.0, -1.0),
            StochasticPolicy::gaussian(0.0, f64::NAN),
            StochasticPolicy::categorical(Vec::<f64>::new()),
            StochasticPolicy::categorical(vec![0.0, 0.0]),
            StochasticPolicy::categorical(vec![1.0, -1.0]),
            StochasticPolicy::categorical(vec![1.0, f64::NAN]),
            StochasticPolicy::categorical(vec![1.0, f64::INFINITY]),
        ];
        for policy in invalid {
            let mut rng = CausalRng::from_seed(12);
            let before = rng.state();
            let mut out = [7.0; 4];
            assert!(matches!(
                sample_stochastic(&policy, 4, &mut rng, &mut out),
                Err(ModelError::Unsupported { .. })
            ));
            assert!(out.iter().zip([7.0_f64; 4].iter()).all(|(x, y)| x.to_bits() == y.to_bits()));
            assert_eq!(rng.state(), before);
        }
        let mut rng = CausalRng::from_seed(12);
        let before = rng.state();
        let mut out = [7.0; 2];
        assert!(matches!(
            sample_stochastic(&StochasticPolicy::bernoulli(0.5), 3, &mut rng, &mut out),
            Err(ModelError::Shape { .. })
        ));
        assert!(out.iter().zip([7.0_f64; 2].iter()).all(|(x, y)| x.to_bits() == y.to_bits()));
        assert_eq!(rng.state(), before);
    }

    #[test]
    fn invalid_stochastic_policies_are_refused_before_any_sampling_or_mutation() {
        let invalid = [
            StochasticPolicy::bernoulli(f64::NAN),
            StochasticPolicy::bernoulli(-0.1),
            StochasticPolicy::bernoulli(1.1),
            StochasticPolicy::gaussian(f64::INFINITY, 1.0),
            StochasticPolicy::gaussian(0.0, 0.0),
            StochasticPolicy::gaussian(0.0, -1.0),
            StochasticPolicy::gaussian(0.0, f64::NAN),
            StochasticPolicy::categorical(Vec::<f64>::new()),
            StochasticPolicy::categorical(vec![0.0, 0.0]),
            StochasticPolicy::categorical(vec![1.0, -1.0]),
            StochasticPolicy::categorical(vec![1.0, f64::NAN]),
            StochasticPolicy::categorical(vec![1.0, f64::INFINITY]),
        ];
        for policy in invalid {
            let mut rng = CausalRng::from_seed(12);
            let before = rng.state();
            let mut out = [7.0; 4];
            assert!(matches!(
                sample_stochastic(&policy, 4, &mut rng, &mut out),
                Err(ModelError::Unsupported { .. })
            ));
            assert!(out.iter().zip([7.0_f64; 4].iter()).all(|(x, y)| x.to_bits() == y.to_bits()));
            assert_eq!(rng.state(), before);
        }
        let mut rng = CausalRng::from_seed(12);
        let before = rng.state();
        let mut out = [7.0; 2];
        assert!(matches!(
            sample_stochastic(&StochasticPolicy::bernoulli(0.5), 3, &mut rng, &mut out),
            Err(ModelError::Shape { .. })
        ));
        assert!(out.iter().zip([7.0_f64; 2].iter()).all(|(x, y)| x.to_bits() == y.to_bits()));
        assert_eq!(rng.state(), before);

        // A manually populated overlay is refused before any node is sampled.
        let model = fitted_chain();
        let mut overlay = InterventionOverlay::observational(model.n_nodes());
        overlay.stochastic[1] = Some(StochasticPolicy::categorical(Vec::<f64>::new()));
        let view = ModelView::with_overlay(&model, overlay);
        let mut rng = CausalRng::from_seed(5);
        let before = rng.state();
        let mut ws = MechanismWorkspace::default();
        let mut out = vec![7.0; 2 * model.n_nodes()];
        assert!(
            matches!(
                sample_with_overlay_into(&view, 2, &mut rng, &mut ws, &mut out),
                Err(ModelError::Unsupported { .. })
            ),
            "overlay policy case"
        );
        assert!(out.iter().all(|x| x.to_bits() == 7.0_f64.to_bits()));
        assert_eq!(rng.state(), before);
    }

    #[test]
    fn stochastic_sampler_handles_valid_degenerate_and_extreme_categorical_weights() {
        for (policy, expected) in [
            (StochasticPolicy::bernoulli(0.0), 0.0_f64),
            (StochasticPolicy::bernoulli(1.0), 1.0),
            (StochasticPolicy::categorical(vec![1e-300, 0.0]), 0.0),
            (StochasticPolicy::categorical(vec![0.0, f64::from_bits(1)]), 1.0),
            (StochasticPolicy::categorical(vec![0.0, 1.0, 0.0]), 1.0),
        ] {
            let mut rng = CausalRng::from_seed(4);
            let mut out = [9.0; 65];
            sample_stochastic(&policy, 64, &mut rng, &mut out).unwrap();
            assert!(out[..64].iter().all(|&x| x.to_bits() == expected.to_bits()));
            assert_eq!(out[64].to_bits(), 9.0_f64.to_bits());
        }
        let mut rng = CausalRng::from_seed(4);
        let mut out = [0.0; 256];
        sample_stochastic(&StochasticPolicy::categorical(vec![1.0, 3.0]), 256, &mut rng, &mut out)
            .unwrap();
        let ones = out.iter().filter(|&&x| x.to_bits() == 1.0_f64.to_bits()).count();
        assert!((150..=225).contains(&ones));
        let mut rng = CausalRng::from_seed(4);
        sample_stochastic(
            &StochasticPolicy::categorical(vec![f64::MAX, f64::MAX, 0.0]),
            256,
            &mut rng,
            &mut out,
        )
        .unwrap();
        assert!(out.contains(&0.0));
        assert!(out.contains(&1.0));
        assert!(out.iter().all(|x| *x == 0.0 || x.to_bits() == 1.0_f64.to_bits()));
        let mut rng = CausalRng::from_seed(4);
        sample_stochastic(&StochasticPolicy::gaussian(1.0, 4.0), 256, &mut rng, &mut out).unwrap();
        assert!(out.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn categorical_scale_extremes_match_independent_threshold_with_same_seed() {
        let seed = 483;
        let mut oracle_rng = CausalRng::from_seed(seed);
        let expected: Vec<f64> =
            (0..512).map(|_| if oracle_rng.next_f64() < 0.25 { 0.0 } else { 1.0 }).collect();
        let weights = [
            [1.0, 3.0],
            [1e-300, 3e-300],
            [f64::from_bits(1), f64::from_bits(3)],
            [f64::MAX / 3.0, f64::MAX],
        ];
        for probabilities in weights {
            let mut rng = CausalRng::from_seed(seed);
            let mut actual = vec![0.0; expected.len()];
            sample_stochastic(
                &StochasticPolicy::categorical(probabilities.to_vec()),
                actual.len(),
                &mut rng,
                &mut actual,
            )
            .unwrap();
            assert_eq!(actual, expected, "weights {probabilities:?}");
            assert_eq!(rng.state(), oracle_rng.state());
        }
    }

    #[test]
    fn manually_populated_overlay_rejects_bad_policy_before_any_node_is_sampled() {
        let model = fitted_chain();
        let mut overlay = InterventionOverlay::observational(model.n_nodes());
        overlay.stochastic[1] = Some(StochasticPolicy::categorical(Vec::<f64>::new()));
        let view = ModelView::with_overlay(&model, overlay);
        let mut rng = CausalRng::from_seed(5);
        let before = rng.state();
        let mut ws = MechanismWorkspace::default();
        let mut out = vec![7.0; 2 * model.n_nodes()];
        assert!(matches!(
            sample_with_overlay_into(&view, 2, &mut rng, &mut ws, &mut out),
            Err(ModelError::Unsupported { .. })
        ));
        assert!(out.iter().all(|x| x.to_bits() == 7.0_f64.to_bits()));
        assert_eq!(rng.state(), before);
    }

    #[test]
    fn hard_intervention_fixes_column() {
        let model = fitted_chain();
        let mut rng = CausalRng::from_seed(1);
        let mut ws = MechanismWorkspace::default();
        let t = VariableId::from_raw(0);
        let batch = sample_interventional(
            &model,
            &[Intervention::set(t, Value::f64(3.0))],
            20,
            &mut rng,
            &mut ws,
            &ExecutionContext::for_tests(1),
        )
        .unwrap();
        let col = batch.column(0).unwrap();
        assert!(col.iter().all(|&v| (v - 3.0).abs() < 1e-12));
    }

    /// Conditioning on a node that is *also* named with a `Stochastic` (or `Soft`) override
    /// must be refused, matching the existing hard-set posture.
    ///
    /// Without this check, `sample_conditional_interventional_lw` would draw the condition
    /// node's proposal values from the overlay's stochastic policy, but weight them under
    /// `model.mechanisms.get(node)` -- the model's *original*, un-overridden mechanism. That
    /// mismatch between what generated the draws and what scores them is an internally
    /// inconsistent importance weight, silently biasing the conditional estimate instead of
    /// erroring.
    #[test]
    fn conditioning_on_stochastic_intervened_node_is_refused() {
        let model = fitted_chain();
        let mut rng = CausalRng::from_seed(1);
        let mut ws = MechanismWorkspace::default();
        let y = VariableId::from_raw(1);
        let y_node = DenseNodeId::from_raw(1);
        let err = sample_conditional_interventional(
            &model,
            &[Intervention::Stochastic {
                variable: y,
                policy: StochasticPolicy::Gaussian { mean: 0.0, variance: 1.0 },
            }],
            &ConditionEvidence { nodes: &[y_node], values: &[0.5] },
            10,
            &mut rng,
            &mut ws,
            &ExecutionContext::for_tests(1),
        )
        .unwrap_err();
        assert!(matches!(err, ModelError::Unsupported { .. }), "expected Unsupported, got {err:?}");
    }

    /// Condition on the middle of X→Y→Z and check the *unconditioned* child Z.
    /// Propose-then-clamp overwrites Y but leaves Z drawn under proposal parents;
    /// forward LW must redraw Z given Y fixed at the evidence, so the sample mean
    /// of Z sits on the linear-Gaussian conditional mean, not on E[Z | do(X)].
    #[test]
    fn conditional_do_lw_redraws_descendant_under_clamped_evidence() {
        let model = fitted_three_chain();
        let z_slot = model.mechanisms.get(DenseNodeId::from_raw(2));
        let MechanismSlot::LinearGaussian { intercept, coeffs, sigma } = z_slot else {
            panic!("expected LinearGaussian Z mechanism, got {z_slot:?}");
        };
        assert_eq!(coeffs.len(), 1, "Z should have a single parent Y");
        let y_cond = 0.0_f64;
        // Under do(X=1) the chain mean for Y is near 2; conditioning far from that
        // separates E[Z | Y=y_cond] from the propose-then-clamp mean E[Z | do(X)].
        let conditional_mean = intercept + coeffs[0] * y_cond;
        let interventional_mean = {
            let y_slot = model.mechanisms.get(DenseNodeId::from_raw(1));
            let MechanismSlot::LinearGaussian { intercept: y_int, coeffs: y_coeffs, .. } = y_slot
            else {
                panic!("expected LinearGaussian Y mechanism, got {y_slot:?}");
            };
            let e_y_do = y_int + y_coeffs[0] * 1.0;
            intercept + coeffs[0] * e_y_do
        };
        assert!(
            (conditional_mean - interventional_mean).abs() > 0.5,
            "test needs separated targets: cond={conditional_mean} do={interventional_mean}"
        );

        let mut rng = CausalRng::from_seed(11);
        let mut ws = MechanismWorkspace::default();
        let x = VariableId::from_raw(0);
        let y_node = DenseNodeId::from_raw(1);
        let n_rows = 2_048usize;
        let batch = sample_conditional_interventional(
            &model,
            &[Intervention::set(x, Value::f64(1.0))],
            &ConditionEvidence { nodes: &[y_node], values: &[y_cond] },
            n_rows,
            &mut rng,
            &mut ws,
            &ExecutionContext::for_tests(1),
        )
        .expect("conditional do should succeed");
        let y = batch.column(1).unwrap();
        assert!(y.iter().all(|&v| (v - y_cond).abs() < 1e-12), "evidence column Y must be clamped");
        let z = batch.column(2).unwrap();
        let z_mean = z.iter().sum::<f64>() / n_rows as f64;
        // Monte Carlo SE ≈ sigma / sqrt(n); allow a few SEs plus fitting slack.
        let tol = 4.0 * sigma / (n_rows as f64).sqrt() + 0.05;
        assert!(
            (z_mean - conditional_mean).abs() < tol,
            "Z mean {z_mean} should sit on E[Z|Y={y_cond}]={conditional_mean} (tol {tol}); \
             propose-then-clamp would land near E[Z|do(X)]={interventional_mean}"
        );
        assert!(
            (z_mean - interventional_mean).abs() > (z_mean - conditional_mean).abs() + 0.25,
            "Z mean {z_mean} is closer to the do-proposal mean {interventional_mean} than to \
             the clamped conditional mean {conditional_mean}"
        );
    }

    /// Tail evidence on `Y` concentrates the likelihood weights of the base particle set
    /// (ESS ≈ 8 of 1280, below the floor of 64). The sampler grows the particle set until the
    /// floor is met and returns the correct Gaussian conditional: `E[X | Y = y]` in closed form
    /// for the fitted `X → Y` pair, and `E[Z | Y = y] = a_z + b_z·y`. Evidence hundreds of
    /// standard deviations out is still refused once the growth cap is reached.
    #[test]
    fn conditional_do_lw_grows_particles_for_tail_evidence() {
        let model = fitted_three_chain();
        let linear = |i: u32| match model.mechanisms.get(DenseNodeId::from_raw(i)) {
            MechanismSlot::LinearGaussian { intercept, coeffs, sigma } => {
                (*intercept, coeffs.first().copied().unwrap_or(0.0), *sigma)
            }
            other => panic!("expected LinearGaussian, got {other:?}"),
        };
        let ((mx, _, sx), (ay, by, sy), (az, bz, sz)) = (linear(0), linear(1), linear(2));
        let y_node = DenseNodeId::from_raw(1);
        let run = |value: f64| {
            let mut rng = CausalRng::from_seed(5);
            let mut ws = MechanismWorkspace::default();
            sample_conditional_interventional(
                &model,
                &[],
                &ConditionEvidence { nodes: &[y_node], values: &[value] },
                64,
                &mut rng,
                &mut ws,
                &ExecutionContext::for_tests(1),
            )
        };
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;

        // y = 7.5 is ~3.6 marginal standard deviations above the mean of Y.
        let y = 7.5;
        let batch = run(y).unwrap();
        let prior_var = sx * sx;
        let x_expected = mx + by * prior_var * (y - ay - by * mx) / (by * by * prior_var + sy * sy);
        let x_mean = mean(batch.column(0).unwrap());
        assert!((x_mean - x_expected).abs() < 0.05, "E[X|Y] {x_mean} vs {x_expected}");
        let z_mean = mean(batch.column(2).unwrap());
        assert!((z_mean - (az + bz * y)).abs() < 4.0 * sz / 8.0, "E[Z|Y] {z_mean}");

        let far = ay + by * mx + 1_000.0 * sy;
        let err = run(far).unwrap_err();
        assert!(
            matches!(&err, ModelError::Numerical { message } if message.contains("effective sample size")),
            "expected a degeneracy refusal at the cap, got {err:?}"
        );
    }

    fn fitted_three_chain() -> CompiledCausalModel {
        let n = 80usize;
        let mut b = CausalSchemaBuilder::new();
        for (name, hint) in
            [("x", RoleHint::Context), ("y", RoleHint::Context), ("z", RoleHint::OutcomeCandidate)]
        {
            b.add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(hint),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
        }
        let schema = b.build().unwrap();
        // Small noise so LinearGaussian fits with usable residual density for LW.
        let xv: Vec<f64> = (0..n).map(|i| i as f64 * 0.05).collect();
        let yv: Vec<f64> = xv
            .iter()
            .enumerate()
            .map(|(i, x)| 0.5 + 1.5 * x + 0.15 * ((i % 7) as f64 - 3.0) / 3.0)
            .collect();
        let zv: Vec<f64> = yv
            .iter()
            .enumerate()
            .map(|(i, y)| -0.25 + 0.8 * y + 0.12 * ((i % 5) as f64 - 2.0) / 2.0)
            .collect();
        let validity = ValidityBitmap::all_valid(n);
        let cols = vec![
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(0), Arc::from(xv), validity.clone())
                    .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(1), Arc::from(yv), validity.clone())
                    .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(2), Arc::from(zv), validity).unwrap(),
            ),
        ];
        let data =
            TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap());
        let mut g = Dag::with_variables(3);
        g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        g.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
        let compiled = CompiledCausalModel::compile(g).unwrap();
        let (store, _) = MechanismRegistry::standard()
            .assign_and_fit_kernel(&compiled, &data, SelectionPolicy::BestScore)
            .unwrap();
        compiled.with_mechanisms(store)
    }

    #[test]
    fn observational_into_matches_allocating_sample() {
        let model = fitted_chain();
        let ctx = ExecutionContext::for_tests(1);
        let n_rows = 16usize;
        let n_nodes = model.n_nodes();
        let mut rng_a = CausalRng::from_seed(7);
        let mut rng_b = CausalRng::from_seed(7);
        let mut ws_a = MechanismWorkspace::default();
        let mut ws_b = MechanismWorkspace::default();
        let batch = sample_observational(&model, n_rows, &mut rng_a, &mut ws_a, &ctx).unwrap();
        let mut buf = vec![0.0; n_rows * n_nodes];
        sample_observational_into(&model, n_rows, &mut rng_b, &mut ws_b, &mut buf, &ctx).unwrap();
        assert_eq!(&*batch.values, buf.as_slice());
        sample_observational_into(&model, n_rows, &mut rng_b, &mut ws_b, &mut buf, &ctx).unwrap();
        assert_eq!(buf.len(), n_rows * n_nodes);
    }

    #[test]
    fn a_unit_uniform_dynamic_node_refuses_every_other_familys_soft_override() {
        use crate::provider_law::LawCoupling;
        use crate::provider_law::test_support::{logistic_slot, plain_slot};
        use antecedent_core::MechanismOverride;
        let overrides = [
            MechanismOverride::named("linear_gaussian", vec![0.0, 1.0, 1.0]),
            MechanismOverride::named("discrete", vec![0.5]),
            MechanismOverride::constant(1.0),
        ];
        for coupling in [LawCoupling::RankPreserving, LawCoupling::None] {
            let slot = logistic_slot(coupling);
            assert_eq!(noise_kind_slot(&slot), "dynamic_unit_uniform");
            for soft in &overrides {
                assert!(refuse_cross_family_soft(&slot, soft).is_err(), "{}", soft.family_id);
            }
        }
        // A residual dynamic node keeps today's label and accepts any override.
        for slot in [logistic_slot(LawCoupling::AdditiveResidual), plain_slot()] {
            assert_eq!(noise_kind_slot(&slot), "any");
            for soft in &overrides {
                assert!(refuse_cross_family_soft(&slot, soft).is_ok());
            }
        }
    }
}
