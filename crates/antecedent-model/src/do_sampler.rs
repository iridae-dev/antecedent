//! Do-samplers: weighting, KDE, and MCMC.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{CausalRng, ExecutionContext, Intervention, VariableId};
use antecedent_data::{TableView, TabularData};
use antecedent_kernels::standard_normal;

use crate::batch::{MechanismWorkspace, ParentBatch};
use crate::compile::CompiledCausalModel;
use crate::error::ModelError;
use crate::mechanism::log_prob_column;
use crate::sample::sample_interventional;

/// Result of a do-sampler run.
#[derive(Clone, Debug)]
pub struct DoSampleResult {
    /// Sampled (or reweighted observational) outcomes for the target variable.
    pub values: Arc<[f64]>,
    /// Per-value weights, empty when the sampler carries none.
    ///
    /// The scale depends on the route and is part of the contract: the confounded branch of
    /// [`WeightingDoSampler`] returns importance weights **normalized to sum to one** (with
    /// [`Self::ess`] reporting their concentration); the root-treatment branch returns
    /// **unit weights** (every matched unit counts once, so averages are plain empirical
    /// means and an ESS would equal the matched count); [`KdeDoSampler`] returns `1/n`.
    /// Use [`WeightingDoSampler::weighted_mean`] rather than assuming a scale.
    pub weights: Arc<[f64]>,
    /// Sampler id.
    pub method: Arc<str>,
    /// Diagnostics notes.
    pub notes: Vec<Arc<str>>,
    /// MCMC accept rate when applicable.
    pub accept_rate: Option<f64>,
    /// Gaussian KDE bandwidth when the result carries a density estimate.
    pub bandwidth: Option<f64>,
    /// Effective sample size of the (normalized) importance weights, `1 / Σwᵢ²`.
    ///
    /// Populated for the confounded / kernel-weighted branch of [`WeightingDoSampler`],
    /// where post-normalization concentration is otherwise invisible to the caller (the
    /// per-unit `1e6` cap only bounds pre-normalization weights, not how much of the
    /// normalized mass ends up on a handful of units). `None` for branches where every
    /// contributing unit already carries equal weight (root-treatment exact match, KDE
    /// draws) and an ESS would be redundant with `n`.
    pub ess: Option<f64>,
}

/// Weighting do-sampler for hard `do(T=t)`.
///
/// - **Root treatment:** empirical outcomes among units with `|T − t| ≤ root_match_tolerance`
///   (default [`DEFAULT_ROOT_MATCH_TOLERANCE`]). A tolerance of `0.0` is exact matching, which
///   is the right reading for a discrete treatment; a positive tolerance is a continuous
///   neighbourhood approximation and should be chosen from the treatment's resolution.
/// - **Confounded continuous treatment:** Horvitz–Thompson (1952) with a **shrinking** Gaussian
///   kernel on the treatment margin (Silverman 1986 bandwidth) over the fitted conditional
///   density `f(T∣parents)`: `wᵢ ∝ Kₕ(Tᵢ − t) / f(Tᵢ∣parents)`. Hard interventions have a
///   Dirac interventional law, so the kernel is the localization numerator (there is no
///   separate `lp_do` term). Raw weights are capped at `1e6` before normalization; this
///   truncation changes the estimate, and its activation count is reported in `notes`.
/// - **Density unavailable:** if the fitted treatment mechanism cannot supply `f(T∣parents)`
///   (e.g. an unfitted slot), `estimate` refuses rather than silently reporting an unweighted
///   kernel estimate as IPW. A unit whose fitted density is non-finite is dropped from the
///   weighted estimate and the drop count is recorded in `notes`.
#[derive(Clone, Debug)]
pub struct WeightingDoSampler {
    /// Treatment variable.
    pub treatment: VariableId,
    /// Outcome variable.
    pub outcome: VariableId,
    /// Half-width of the absolute window around the intervention value that selects units
    /// of a root treatment (see the type docs).
    pub root_match_tolerance: f64,
}

/// Default root-treatment matching window: a numerical-equality neighbourhood for treatments
/// stored as exact levels.
pub const DEFAULT_ROOT_MATCH_TOLERANCE: f64 = 1e-9;

impl WeightingDoSampler {
    /// Construct.
    #[must_use]
    pub fn new(treatment: VariableId, outcome: VariableId) -> Self {
        Self { treatment, outcome, root_match_tolerance: DEFAULT_ROOT_MATCH_TOLERANCE }
    }

    /// Replace the root-treatment matching window (`0.0` matches exactly).
    #[must_use]
    pub fn with_root_match_tolerance(mut self, tolerance: f64) -> Self {
        self.root_match_tolerance = tolerance;
        self
    }

    /// Estimate E[Y | do(T=t)] via matching / Horvitz–Thompson (1952) on fitted model densities.
    ///
    /// # Errors
    ///
    /// Missing columns or unfitted treatment mechanism; cancellation; the context's memory
    /// limit exceeded by the working buffers.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled FittedModelSimulation route, which runs this kernel function with the same inputs"
    )]
    pub fn estimate(
        &self,
        model: &CompiledCausalModel,
        data: &TabularData,
        treatment_value: f64,
        ctx: &ExecutionContext,
    ) -> Result<DoSampleResult, ModelError> {
        self.estimate_kernel(model, data, treatment_value, ctx)
    }

    #[doc(hidden)]
    pub fn estimate_kernel(
        &self,
        model: &CompiledCausalModel,
        data: &TabularData,
        treatment_value: f64,
        ctx: &ExecutionContext,
    ) -> Result<DoSampleResult, ModelError> {
        if ctx.cancellation.is_cancelled() {
            return Err(ModelError::Cancelled);
        }
        let t_dense = model
            .dense_of(self.treatment)
            .ok_or_else(|| ModelError::Shape { message: "treatment not in model".into() })?;
        let y = data.float64_cow(self.outcome).map_err(ModelError::from)?;
        let t = data.float64_cow(self.treatment).map_err(ModelError::from)?;
        let n = y.len();
        let gather = model
            .gather_for(t_dense)
            .ok_or_else(|| ModelError::Shape { message: "missing gather for treatment".into() })?;

        // Working buffers: weights, values and the fitted log-density (three columns) plus the
        // parent matrix of the confounded branch, charged before they are allocated.
        let _admitted = crate::sample::admit_cells(Some(ctx), n, 3 + gather.n_parents())?;
        let mut weights = vec![0.0; n];
        let mut values = Vec::with_capacity(n);
        let mut notes = Vec::new();

        if gather.n_parents() == 0 {
            // Root treatment: empirical outcomes among units within the matching window.
            if !(self.root_match_tolerance.is_finite() && self.root_match_tolerance >= 0.0) {
                return Err(ModelError::Numerical {
                    message: "weighting sampler: root match tolerance must be finite and >= 0"
                        .into(),
                });
            }
            let mut selected = 0usize;
            for i in 0..n {
                if (t[i] - treatment_value).abs() <= self.root_match_tolerance {
                    values.push(y[i]);
                    weights[selected] = 1.0;
                    selected += 1;
                }
            }
            weights.truncate(selected);
            if selected == 0 {
                return Err(ModelError::Numerical {
                    message: "weighting sampler: no observational units match do-value".into(),
                });
            }
            notes.push(Arc::from(format!(
                "root treatment: {selected} units matched within +/-{:e} (unit weights)",
                self.root_match_tolerance
            )));
            return Ok(DoSampleResult {
                values: Arc::from(values),
                weights: Arc::from(weights),
                method: Arc::from("do_weighting"),
                notes,
                accept_rate: None,
                bandwidth: None,
                ess: None,
            });
        }

        // Confounded: IPW using Gaussian propensity from fitted treatment mechanism.
        let (values, mut weights, dropped_nonfinite, capped, bw) =
            confounded_ipw_weights(model, data, gather, t_dense, &t, &y, treatment_value)?;
        if dropped_nonfinite > 0 {
            notes.push(Arc::from(format!(
                "dropped {dropped_nonfinite} of {n} units with non-finite treatment density"
            )));
        }
        if capped > 0 {
            notes.push(Arc::from(format!(
                "capped {capped} of {n} raw IPW weights at 1e6 before normalization"
            )));
        }
        let wsum: f64 = weights.iter().sum();
        if wsum.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return Err(ModelError::Numerical {
                message: "weighting sampler: zero weight mass".into(),
            });
        }
        for w in &mut weights {
            *w /= wsum;
        }
        // ESS of the normalized weights, `1 / Σwᵢ²` (Kish 1965), same convention as
        // `antecedent-state::particle_filter::ParticleFilter::ess`. The per-unit `1e6` cap
        // above only bounds each weight *before* normalization; it does nothing to stop the
        // normalized mass from concentrating on one or two units when `treatment_value` sits
        // in the tail of the observed support (global Silverman bandwidth, not locally
        // adaptive). We surface that concentration here rather than staying silent about it,
        // because a caller reading only `weighted_mean` has no other way to tell a
        // well-supported estimate from one that is effectively a single observation.
        let ess = antecedent_kernels::kish_ess(&weights);
        // Flag degeneracy as a note instead of a hard error: this is a diagnostic, not a
        // correctness failure, and different callers have different tolerance for a low-ESS
        // estimate (e.g. exploratory analysis vs. a gated production report). A note keeps
        // `estimate()` infallible for callers that already handle low support, while still
        // making the condition impossible to miss for anyone inspecting `notes`/`ess`.
        let min_ess_floor = (n as f64 * 0.05).max(2.0);
        if ess < min_ess_floor {
            notes.push(Arc::from(format!(
                "degenerate weighting: ess={ess:.3} of n={n} (< floor {min_ess_floor:.3}); \
                 estimate is dominated by a handful of units"
            )));
        }
        notes.push(Arc::from(format!("IPW / Silverman-kernel weighting (bandwidth={bw:.6})")));
        Ok(DoSampleResult {
            values: Arc::from(values),
            weights: Arc::from(weights),
            method: Arc::from("do_weighting"),
            notes,
            accept_rate: None,
            bandwidth: Some(bw),
            ess: Some(ess),
        })
    }

    /// Weighted mean of the sampler result.
    ///
    /// Empty outcomes, zero total weight, and a weight vector whose length differs
    /// from the outcomes are all `NaN`.
    #[must_use]
    pub fn weighted_mean(result: &DoSampleResult) -> f64 {
        if result.values.is_empty() {
            return f64::NAN;
        }
        if result.weights.is_empty() {
            return result.values.iter().sum::<f64>() / result.values.len() as f64;
        }
        antecedent_kernels::scalar::weighted_mean(&result.values, &result.weights)
            .ok()
            .flatten()
            .unwrap_or(f64::NAN)
    }
}

/// KDE do-sampler: sample from interventional SCM then smooth the outcome with a Gaussian KDE.
#[derive(Clone, Debug)]
pub struct KdeDoSampler {
    /// Outcome variable.
    pub outcome: VariableId,
    /// Bandwidth (Silverman's (1986) rule if None).
    pub bandwidth: Option<f64>,
}

impl KdeDoSampler {
    /// Construct.
    #[must_use]
    pub fn new(outcome: VariableId) -> Self {
        Self { outcome, bandwidth: None }
    }

    /// Draw interventional samples and return KDE-ready values (+ bandwidth note).
    ///
    /// # Errors
    ///
    /// Sampling failures.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled FittedModelSimulation route, which runs this kernel function with the same inputs"
    )]
    pub fn sample(
        &self,
        model: &CompiledCausalModel,
        interventions: &[Intervention],
        n_draws: usize,
        rng: &mut CausalRng,
        ws: &mut MechanismWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<DoSampleResult, ModelError> {
        self.sample_kernel(model, interventions, n_draws, rng, ws, ctx)
    }

    #[doc(hidden)]
    pub fn sample_kernel(
        &self,
        model: &CompiledCausalModel,
        interventions: &[Intervention],
        n_draws: usize,
        rng: &mut CausalRng,
        ws: &mut MechanismWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<DoSampleResult, ModelError> {
        let batch = sample_interventional(model, interventions, n_draws, rng, ws, ctx)?;
        // The result copies the outcome column and carries one weight per draw.
        let _admitted = crate::sample::admit_cells(Some(ctx), n_draws, 2)?;
        let dense = model
            .dense_of(self.outcome)
            .ok_or_else(|| ModelError::Shape { message: "outcome not in model".into() })?;
        let col = batch.column(dense.as_usize())?;
        let bw = self.bandwidth.unwrap_or_else(|| silverman_bandwidth(col));
        Ok(DoSampleResult {
            values: Arc::from(col.to_vec()),
            weights: Arc::from(vec![1.0 / n_draws as f64; n_draws]),
            method: Arc::from("do_kde"),
            notes: Vec::new(),
            accept_rate: None,
            bandwidth: Some(bw),
            ess: None,
        })
    }

    /// Evaluate KDE density at `x` given sampler values.
    #[must_use]
    pub fn density(result: &DoSampleResult, x: f64) -> f64 {
        let bw = result.bandwidth.unwrap_or(1.0).max(1e-8);
        let n = result.values.len() as f64;
        let inv = 1.0 / (bw * (2.0 * std::f64::consts::PI).sqrt());
        let mut dens = 0.0;
        for &v in result.values.iter() {
            dens += gaussian_kernel(x, v, bw, inv);
        }
        dens / n.max(1.0)
    }
}

fn gaussian_kernel(x: f64, center: f64, bandwidth: f64, normalization: f64) -> f64 {
    let z = (x - center) / bandwidth;
    normalization * (-0.5 * z * z).exp()
}

const SMALL_PILOT_SUPPORT: usize = 16;

struct PilotKde<'a> {
    values: &'a [f64],
    bandwidth: f64,
    normalization: f64,
    support: Vec<f64>,
    positions: Vec<u8>,
}

impl<'a> PilotKde<'a> {
    fn new(values: &'a [f64], bandwidth: f64) -> Self {
        let bandwidth = bandwidth.max(1e-8);
        let normalization = 1.0 / (bandwidth * (2.0 * std::f64::consts::PI).sqrt());
        let mut support = Vec::<f64>::new();
        let mut positions = Vec::new();
        for &value in values {
            let at = if let Some(at) = support.iter().position(|v| v.to_bits() == value.to_bits()) {
                at
            } else {
                if support.len() == SMALL_PILOT_SUPPORT || !value.is_finite() {
                    positions.clear();
                    break;
                }
                let at = support.len();
                support.push(value);
                at
            };
            positions.push(u8::try_from(at).expect("pilot support fits u8"));
        }
        Self { values, bandwidth, normalization, support, positions }
    }

    fn density(&self, x: f64) -> f64 {
        let mut sum = 0.0;
        if !self.positions.is_empty() && x.is_finite() {
            let mut terms = [0.0; SMALL_PILOT_SUPPORT];
            for (term, &center) in terms.iter_mut().zip(&self.support) {
                *term = gaussian_kernel(x, center, self.bandwidth, self.normalization);
            }
            // Reuse the kernel values, but keep the additions in pilot order.
            for &at in &self.positions {
                sum += terms[usize::from(at)];
            }
        } else {
            for &center in self.values {
                sum += gaussian_kernel(x, center, self.bandwidth, self.normalization);
            }
        }
        sum / (self.values.len() as f64).max(1.0)
    }
}

/// Horvitz–Thompson weights for the confounded branch of [`WeightingDoSampler::estimate`].
///
/// Returns the retained outcome values, their unnormalized weights, how many units were
/// dropped for having a non-finite fitted treatment density, and the kernel bandwidth used.
///
/// # Errors
///
/// The treatment mechanism's density cannot be evaluated at all (e.g. an unfitted slot):
/// propagated rather than swallowed, since a bare kernel fallback would not be the
/// requested importance-weighted estimate.
#[allow(
    clippy::type_complexity,
    reason = "the return type preserves the scientific operation structure"
)]
fn confounded_ipw_weights(
    model: &CompiledCausalModel,
    data: &TabularData,
    gather: &crate::compile::ParentGatherPlan,
    t_dense: antecedent_graph::DenseNodeId,
    t: &[f64],
    y: &[f64],
    treatment_value: f64,
) -> Result<(Vec<f64>, Vec<f64>, usize, usize, f64), ModelError> {
    let n = y.len();
    let slot = model.mechanisms.get(t_dense);
    let mut parent_cols = Vec::new();
    for &p in gather.parents.iter() {
        let var = model.output_layout.variables[p.as_usize()];
        parent_cols.push(data.float64_cow(var).map_err(ModelError::from)?);
    }
    let n_par = gather.n_parents();
    let mut parent_mat = vec![0.0; n * n_par];
    for (pi, col) in parent_cols.iter().enumerate() {
        for r in 0..n {
            parent_mat[pi * n + r] = col[r];
        }
    }
    let parents = ParentBatch { n_rows: n, n_parents: n_par, values: &parent_mat };
    let mut lp_obs = vec![0.0; n];
    // A failure here means the treatment mechanism cannot supply p(t | parents) at all
    // (e.g. the slot was never fitted). That is not "no density family" — it is the
    // requested importance weighting being impossible — so it must refuse rather than
    // quietly falling back to a bare kernel and still calling the result IPW.
    log_prob_column(slot, t, parents, &mut lp_obs)?;
    let bw = silverman_bandwidth(t).max(1e-8);
    let inv_norm = 1.0 / (bw * (2.0 * std::f64::consts::PI).sqrt());
    let mut weights = Vec::with_capacity(n);
    let mut values = Vec::with_capacity(n);
    let mut dropped_nonfinite = 0usize;
    let mut capped = 0usize;
    for i in 0..n {
        // A row whose fitted density is non-finite (e.g. zero probability under the model)
        // cannot be importance-weighted; including it at the bare kernel weight would
        // silently mix an unweighted unit into a weighted estimate. Drop it instead — the
        // caller reports the count.
        if !lp_obs[i].is_finite() {
            dropped_nonfinite += 1;
            continue;
        }
        let z = (t[i] - treatment_value) / bw;
        let kernel = inv_norm * (-0.5 * z * z).exp();
        let dens = lp_obs[i].exp().max(1e-300);
        let raw_weight = kernel / dens;
        capped += usize::from(raw_weight > 1e6);
        weights.push(raw_weight.min(1e6));
        values.push(y[i]);
    }
    Ok((values, weights, dropped_nonfinite, capped, bw))
}

/// Silverman bandwidth of a sampled outcome margin, from the shared rule in
/// `antecedent-stats`. A sample too short for a spread estimate gets unit width;
/// a degenerate (constant or non-finite) sample gets a spike-sized width so the KDE
/// stays concentrated where the samples are instead of being smeared.
fn silverman_bandwidth(x: &[f64]) -> f64 {
    if x.len() < 2 {
        return 1.0;
    }
    antecedent_stats::silverman_bandwidth(x).unwrap_or(1e-8)
}

/// Random-walk Metropolis–Hastings on the **outcome margin**.
///
/// The chain targets a Silverman (1986) Gaussian KDE fitted to a pilot batch of interventional
/// ancestral draws — a smoothed proxy of the interventional law of `outcome`, not the
/// joint mechanism density. Proposals are Gaussian random walks (`proposal_sd`); this is
/// **not** independent MH, and is exact for the interventional law only in the large-pilot
/// / vanishing-bandwidth limit of that KDE proxy.
#[derive(Clone, Debug)]
pub struct McmcDoSampler {
    /// Outcome variable to record.
    pub outcome: VariableId,
    /// Proposal standard deviation.
    pub proposal_sd: f64,
    /// Burn-in iterations.
    pub burn_in: usize,
    /// Thinning.
    pub thin: usize,
}

impl Default for McmcDoSampler {
    fn default() -> Self {
        Self { outcome: VariableId::from_raw(0), proposal_sd: 0.5, burn_in: 100, thin: 2 }
    }
}

impl McmcDoSampler {
    /// Construct targeting `outcome`.
    #[must_use]
    pub fn new(outcome: VariableId) -> Self {
        Self { outcome, ..Self::default() }
    }

    /// Run random-walk MH against a KDE of interventional pilot draws (see type docs).
    ///
    /// # Errors
    ///
    /// Sampling / density failures.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled FittedModelSimulation route, which runs this kernel function with the same inputs"
    )]
    pub fn sample(
        &self,
        model: &CompiledCausalModel,
        interventions: &[Intervention],
        n_samples: usize,
        rng: &mut CausalRng,
        ws: &mut MechanismWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<DoSampleResult, ModelError> {
        self.sample_kernel(model, interventions, n_samples, rng, ws, ctx)
    }

    #[doc(hidden)]
    pub fn sample_kernel(
        &self,
        model: &CompiledCausalModel,
        interventions: &[Intervention],
        n_samples: usize,
        rng: &mut CausalRng,
        ws: &mut MechanismWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<DoSampleResult, ModelError> {
        if !self.proposal_sd.is_finite() || self.proposal_sd <= 0.0 {
            return Err(ModelError::Shape {
                message: "the MCMC proposal_sd must be finite and positive".into(),
            });
        }
        let iters = n_samples
            .checked_mul(self.thin.max(1))
            .and_then(|kept| kept.checked_add(self.burn_in))
            .filter(|&iters| u64::try_from(iters).is_ok_and(|iters| iters <= ctx.fit_work_limit()))
            .ok_or_else(|| ModelError::Shape {
                message: "burn_in + n_samples * thin exceeds the execution fit work limit".into(),
            })?;
        // Every step evaluates a KDE over the whole pilot: bound the chain by that work, not
        // only by its length.
        let pilot_len = n_samples.max(64);
        if u64::try_from(iters)
            .ok()
            .zip(u64::try_from(pilot_len).ok())
            .and_then(|(iters, pilot)| iters.checked_mul(pilot))
            .is_none_or(|work| work > ctx.fit_work_limit())
        {
            return Err(ModelError::Shape {
                message:
                    "the chain length times the pilot size exceeds the execution fit work limit"
                        .into(),
            });
        }
        let pilot = sample_interventional(model, interventions, pilot_len, rng, ws, ctx)?;
        let dense = model
            .dense_of(self.outcome)
            .ok_or_else(|| ModelError::Shape { message: "outcome not in model".into() })?;
        let pilot_col = pilot.column(dense.as_usize())?;
        let pilot_bw = silverman_bandwidth(pilot_col);
        let mut current = pilot_col[0];
        let mut accepted = 0usize;
        let mut total = 0usize;
        // The retained chain and up to one center index per pilot observation.
        let _admitted =
            crate::sample::admit_cells(Some(ctx), n_samples.saturating_add(pilot_len), 1)?;
        let mut out = Vec::with_capacity(n_samples);
        // Degenerate pilot (near-zero bandwidth) → independent draws from the pilot
        // empirical measure (random-walk MH cannot move).
        let degenerate =
            pilot_bw < 1e-6 || pilot_col.iter().all(|&v| (v - pilot_col[0]).abs() < 1e-12);

        // `current` changes only on accept, so its density is carried across
        // iterations instead of re-summing the O(pilot) KDE twice per step —
        // an exact 2× on the dominant cost of the chain.
        let kde = (!degenerate).then(|| PilotKde::new(pilot_col, pilot_bw));
        let mut p_cur = kde.as_ref().map_or(f64::NAN, |kde| kde.density(current).max(1e-300));
        for i in 0..iters {
            if i % 4096 == 0 && ctx.cancellation.is_cancelled() {
                return Err(ModelError::Cancelled);
            }
            if let Some(kde) = &kde {
                let z = standard_normal(rng);
                let prop = current + self.proposal_sd * z;
                let p_prop = kde.density(prop).max(1e-300);
                let accept = (p_prop / p_cur).min(1.0);
                total += 1;
                if rng.next_f64() < accept {
                    current = prop;
                    p_cur = p_prop;
                    accepted += 1;
                }
            } else {
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "next_f64 is in [0, 1), so the floored index is non-negative and below pilot_col.len()"
                )]
                let idx = (rng.next_f64() * pilot_col.len() as f64).floor() as usize
                    % pilot_col.len().max(1);
                current = pilot_col[idx];
                accepted += 1;
                total += 1;
            }
            if i >= self.burn_in && (i - self.burn_in).is_multiple_of(self.thin.max(1)) {
                out.push(current);
                if out.len() == n_samples {
                    break;
                }
            }
        }
        let rate = accepted as f64 / total.max(1) as f64;
        Ok(DoSampleResult {
            values: Arc::from(out),
            weights: Arc::from([]),
            method: Arc::from("do_mcmc"),
            notes: vec![Arc::from(format!("mh_accept_rate={rate}"))],
            accept_rate: Some(rate),
            bandwidth: Some(pilot_bw),
            ess: None,
        })
    }
}

/// Historical ceiling on the random-walk chain length (burn-in plus thinned draws).
#[deprecated(
    since = "3.1.0",
    note = "no longer enforced: the chain length is charged to the fit work limit of the execution context; removed in 4.0"
)]
pub const MAX_MCMC_ITERATIONS: usize = 1_000_000_000;

/// Historical ceiling on the KDE density evaluations (chain steps times pilot size).
#[deprecated(
    since = "3.1.0",
    note = "no longer enforced: the evaluations are charged to the fit work limit of the execution context; removed in 4.0"
)]
pub const MAX_MCMC_KDE_EVALUATIONS: u64 = 10_000_000_000;

/// Convenience: interventional mean of a variable from ancestral sampling.
///
/// # Errors
///
/// Sampling failures.
pub fn interventional_mean(
    model: &CompiledCausalModel,
    interventions: &[Intervention],
    outcome: VariableId,
    n_draws: usize,
    rng: &mut CausalRng,
    ws: &mut MechanismWorkspace,
    ctx: &ExecutionContext,
) -> Result<f64, ModelError> {
    let batch = sample_interventional(model, interventions, n_draws, rng, ws, ctx)?;
    let dense = model
        .dense_of(outcome)
        .ok_or_else(|| ModelError::Shape { message: "outcome not in model".into() })?;
    let col = batch.column(dense.as_usize())?;
    Ok(col.iter().sum::<f64>() / col.len().max(1) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::MechanismSlot;
    use crate::registry::{MechanismRegistry, SelectionPolicy};
    use antecedent_core::{
        CausalSchemaBuilder, MeasurementSpec, RoleHint, SmallRoleSet, Value, ValueType,
    };
    use antecedent_data::column::{Float64Column, ValidityBitmap};
    use antecedent_data::{OwnedColumn, OwnedColumnarStorage};
    use antecedent_graph::{Dag, DenseNodeId};

    fn binary_treatment_scm() -> (CompiledCausalModel, TabularData) {
        let n = 80usize;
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
        let schema = b.build().unwrap();
        let mut t = vec![0.0; n];
        let mut y = vec![0.0; n];
        for i in 0..n {
            t[i] = if i % 2 == 0 { 1.0 } else { 0.0 };
            y[i] = 2.0 * t[i];
        }
        let validity = ValidityBitmap::all_valid(n);
        let cols = vec![
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(0), Arc::from(t), validity.clone())
                    .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(1), Arc::from(y), validity).unwrap(),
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

    #[test]
    fn weighted_mean_of_a_short_weight_vector_is_nan() {
        let result = DoSampleResult {
            values: Arc::from([1.0, 2.0]),
            weights: Arc::from([1.0]),
            method: Arc::from("test"),
            notes: Vec::new(),
            accept_rate: None,
            bandwidth: None,
            ess: None,
        };
        assert!(WeightingDoSampler::weighted_mean(&result).is_nan());
    }

    #[test]
    fn weighting_recovers_treated_mean() {
        let (model, data) = binary_treatment_scm();
        let ctx = ExecutionContext::for_tests(1);
        let sampler = WeightingDoSampler::new(VariableId::from_raw(0), VariableId::from_raw(1));
        let res = sampler.estimate_kernel(&model, &data, 1.0, &ctx).unwrap();
        let mean = WeightingDoSampler::weighted_mean(&res);
        assert!((mean - 2.0).abs() < 1e-9, "mean={mean}");
    }

    /// `z -> t -> y`, `z -> y`: `t` is a confounded continuous treatment with a fitted
    /// conditional density `f(t | z)`, so `WeightingDoSampler::estimate` takes the
    /// Horvitz-Thompson / kernel branch (`gather.n_parents() > 0`).
    fn confounded_continuous_scm(n: usize) -> (CompiledCausalModel, TabularData) {
        let mut b = CausalSchemaBuilder::new();
        for name in ["z", "t", "y"] {
            b.add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
        }
        let schema = b.build().unwrap();
        let mut z = vec![0.0; n];
        let mut t = vec![0.0; n];
        let mut y = vec![0.0; n];
        for i in 0..n {
            // Confounder spread evenly over roughly [-5, 5]; t is z plus small residual noise
            // (keeps the fitted conditional density non-degenerate); y depends on both.
            z[i] = (i as f64 - (n as f64) / 2.0) * (10.0 / n as f64);
            t[i] = z[i] + 0.1 * (i as f64 * 0.7).sin();
            y[i] = t[i] + 0.5 * z[i] + 0.05 * (i as f64 * 0.3).cos();
        }
        let validity = ValidityBitmap::all_valid(n);
        let cols = vec![
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(0), Arc::from(z), validity.clone())
                    .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(1), Arc::from(t), validity.clone())
                    .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(2), Arc::from(y), validity).unwrap(),
            ),
        ];
        let data =
            TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap());
        let mut g = Dag::with_variables(3);
        g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
        g.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
        let compiled = CompiledCausalModel::compile(g).unwrap();
        let (store, _) = MechanismRegistry::standard()
            .assign_and_fit_kernel(&compiled, &data, SelectionPolicy::BestScore)
            .unwrap();
        (compiled.with_mechanisms(store), data)
    }

    #[test]
    fn weighting_reports_when_raw_ipw_weights_are_capped() {
        // Fit on a narrow-noise treatment mechanism, then evaluate observations with
        // treatment far from that mechanism's conditional mean at z=0.
        let (model, _) = confounded_continuous_scm(200);
        let n = 20;
        let mut schema = CausalSchemaBuilder::new();
        for name in ["z", "t", "y"] {
            schema
                .add_variable(
                    name,
                    ValueType::Continuous,
                    SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
                    None,
                    None,
                    MeasurementSpec::default(),
                )
                .unwrap();
        }
        let valid = ValidityBitmap::all_valid(n);
        let columns = vec![
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(0), Arc::from(vec![0.0; n]), valid.clone())
                    .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(1),
                    Arc::from((0..n).map(|i| 2.0 + i as f64 * 0.01).collect::<Vec<_>>()),
                    valid.clone(),
                )
                .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(2), Arc::from(vec![1.0; n]), valid)
                    .unwrap(),
            ),
        ];
        let data = TabularData::new(
            OwnedColumnarStorage::try_new(schema.build().unwrap(), columns, None, None).unwrap(),
        );
        let result = WeightingDoSampler::new(VariableId::from_raw(1), VariableId::from_raw(2))
            .estimate_kernel(&model, &data, 2.1, &ExecutionContext::for_tests(1))
            .unwrap();
        assert!(
            result
                .notes
                .iter()
                .any(|note| note.contains("raw IPW weights at 1e6 before normalization")),
            "{:?}",
            result.notes
        );
        assert!((result.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    /// Regression test for the confounded-continuous-treatment ESS gap: the weighting
    /// sampler must report a small effective sample size when `treatment_value` sits far
    /// into the tail of the observed treatment support (the global Silverman bandwidth
    /// makes the kernel tiny everywhere but relatively largest for the one or two nearest
    /// `T_i`, so the self-normalized weights concentrate almost entirely on them), and a
    /// healthy ESS close to `n` when `treatment_value` is well inside the support.
    #[test]
    fn weighting_ess_flags_tail_degeneracy() {
        let n = 200usize;
        let (model, data) = confounded_continuous_scm(n);
        let ctx = ExecutionContext::for_tests(1);
        let sampler = WeightingDoSampler::new(VariableId::from_raw(1), VariableId::from_raw(2));

        // Well-supported: treatment_value near the center of the observed t range.
        let healthy = sampler.estimate_kernel(&model, &data, 0.0, &ctx).unwrap();
        let healthy_ess = healthy.ess.expect("weighted branch must report ess");

        // Tail: treatment_value far beyond the observed t range (~[-5, 5]), but not so far
        // that every kernel weight underflows to zero (which would instead trip the
        // "zero weight mass" error path, not the degeneracy path this test targets).
        let degenerate = sampler.estimate_kernel(&model, &data, 20.0, &ctx).unwrap();
        let degenerate_ess = degenerate.ess.expect("weighted branch must report ess");

        assert!(
            healthy_ess > 0.2 * n as f64,
            "expected healthy ess to be a healthy fraction of n={n}, got {healthy_ess}"
        );
        assert!(
            degenerate_ess < 0.05 * n as f64,
            "expected degenerate ess << n={n}, got {degenerate_ess}"
        );
        assert!(
            degenerate_ess < healthy_ess,
            "degenerate ess ({degenerate_ess}) should be far below healthy ess ({healthy_ess})"
        );
        assert!(
            degenerate.notes.iter().any(|n| n.contains("degenerate weighting")),
            "expected a degeneracy note, got {:?}",
            degenerate.notes
        );
        assert!(
            !healthy.notes.iter().any(|n| n.contains("degenerate weighting")),
            "healthy case should not be flagged as degenerate, got {:?}",
            healthy.notes
        );
    }

    /// When the treatment mechanism's density is unavailable (here: the slot was never
    /// fitted), `WeightingDoSampler::estimate` must not silently fall back to an unweighted
    /// kernel estimate and still call it `IPW / Silverman-kernel weighting`. The confounded
    /// association it would otherwise return is not the requested importance-weighted
    /// estimate, and nothing in `notes` says the density computation failed.
    #[test]
    fn weighting_surfaces_a_density_failure_instead_of_silently_falling_back() {
        let n = 200usize;
        let (model, data) = confounded_continuous_scm(n);
        let t_dense = model.dense_of(VariableId::from_raw(1)).unwrap();
        // Simulate a treatment mechanism whose density could not be evaluated (e.g. a slot
        // that was never fitted), leaving everything else about the compiled model intact.
        let broken_store = model.mechanisms.with_replaced(t_dense, MechanismSlot::Vacant).unwrap();
        let broken_model = model.with_mechanisms(broken_store);

        let ctx = ExecutionContext::for_tests(1);
        let sampler = WeightingDoSampler::new(VariableId::from_raw(1), VariableId::from_raw(2));
        let result = sampler.estimate_kernel(&broken_model, &data, 0.0, &ctx);

        match result {
            Err(_) => {} // honest refusal: acceptable
            Ok(res) => {
                // If it doesn't refuse outright, it must not claim to be the requested IPW
                // estimate: the method/notes must disclose that density weighting failed.
                assert!(
                    !res.notes.iter().any(|note| note.contains("IPW")),
                    "density computation failed but the result is still labelled IPW: {:?}",
                    res.notes
                );
            }
        }
    }

    /// `t -> y` with a binary treatment and a continuous outcome, fitted on `n = 40` rows.
    fn continuous_outcome_scm() -> CompiledCausalModel {
        fitted_outcome_scm(ValueType::Continuous)
    }

    fn fitted_outcome_scm(value_type: ValueType) -> CompiledCausalModel {
        let discrete = value_type == ValueType::Binary;
        let n = 40;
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
            value_type,
            SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        let schema = b.build().unwrap();
        let mut t = vec![0.0; n];
        let mut y = vec![0.0; n];
        for i in 0..n {
            t[i] = if i % 2 == 0 { 1.0 } else { 0.0 };
            // Continuous noise keeps Y off the discrete auto-path and gives KDE spread for MH.
            y[i] = if discrete {
                f64::from((i * 3) % 7 < 2 + i % 2 * 2)
            } else {
                2.0 * t[i] + 0.05 * ((i as f64) - 20.0)
            };
        }
        let validity = ValidityBitmap::all_valid(n);
        let cols = vec![
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(0), Arc::from(t), validity.clone())
                    .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(1), Arc::from(y), validity).unwrap(),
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
    fn kde_and_mcmc_run() {
        let n = 40;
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
        let schema = b.build().unwrap();
        let mut t = vec![0.0; n];
        let mut y = vec![0.0; n];
        for i in 0..n {
            t[i] = if i % 2 == 0 { 1.0 } else { 0.0 };
            // Continuous noise keeps Y off the discrete auto-path and gives KDE spread for MH.
            y[i] = 2.0 * t[i] + 0.05 * ((i as f64) - 20.0);
        }
        let validity = ValidityBitmap::all_valid(n);
        let cols = vec![
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(0), Arc::from(t), validity.clone())
                    .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(VariableId::from_raw(1), Arc::from(y), validity).unwrap(),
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

        let ctx = ExecutionContext::for_tests(1);
        let mut rng = CausalRng::from_seed(3);
        let mut ws = MechanismWorkspace::default();
        let iv = [Intervention::set(VariableId::from_raw(0), Value::f64(1.0))];
        let kde = KdeDoSampler::new(VariableId::from_raw(1))
            .sample_kernel(&model, &iv, 40, &mut rng, &mut ws, &ctx)
            .unwrap();
        assert_eq!(kde.values.len(), 40);
        let mcmc = McmcDoSampler::new(VariableId::from_raw(1))
            .sample_kernel(&model, &iv, 30, &mut rng, &mut ws, &ctx)
            .unwrap();
        assert_eq!(mcmc.values.len(), 30);
        assert!(mcmc.accept_rate.unwrap() > 0.0);

        // Unusable chain controls are refused before any sampling work.
        let outcome = VariableId::from_raw(1);
        let wrapping = McmcDoSampler { thin: 1 << 63, ..McmcDoSampler::new(outcome) };
        let nan_step = McmcDoSampler { proposal_sd: f64::NAN, ..McmcDoSampler::new(outcome) };
        let endless = McmcDoSampler { burn_in: usize::MAX, ..McmcDoSampler::new(outcome) };
        for sampler in [wrapping, nan_step, endless] {
            assert!(sampler.sample_kernel(&model, &iv, 30, &mut rng, &mut ws, &ctx).is_err());
        }
    }

    #[test]
    #[ignore = "timing harness: interventional Metropolis timing and exact replay"]
    fn interventional_mcmc_benchmark() {
        use antecedent_core::{CanonicalWriter, SemanticDigest};
        use std::time::Instant;

        let iv = [Intervention::set(VariableId::from_raw(0), Value::f64(1.0))];
        let ctx = ExecutionContext::for_tests(1);
        for (kind, model) in [
            ("continuous", continuous_outcome_scm()),
            ("binary", fitted_outcome_scm(ValueType::Binary)),
        ] {
            for n in [256, 4096] {
                for round in 0..8 {
                    let mut rng = CausalRng::from_seed(3);
                    let sampler = McmcDoSampler::new(VariableId::from_raw(1));
                    let begin = Instant::now();
                    let result = sampler
                        .sample_kernel(
                            &model,
                            &iv,
                            n,
                            &mut rng,
                            &mut MechanismWorkspace::default(),
                            &ctx,
                        )
                        .unwrap();
                    let elapsed = begin.elapsed().as_nanos();
                    let mut record = CanonicalWriter::new("antecedent.bench.interventional_mcmc");
                    record.text(&format!("{result:?}")).word(rng.next_u64());
                    let digest = SemanticDigest::from_bytes(record.finish());
                    println!("DO_MCMC {kind}-{n} {round} {elapsed} {digest}");
                }
            }
        }
    }

    #[test]
    fn prepared_pilot_density_keeps_the_original_sum_order() {
        let repeated: Vec<f64> = (0..256).map(|i| f64::from((i * 13 + 19) % 5) - 2.0).collect();
        let continuous: Vec<f64> = (0..256).map(|i| (f64::from(i) / 80.0).sin()).collect();
        for values in [repeated, continuous] {
            let raw = DoSampleResult {
                values: Arc::from(values),
                weights: Arc::from([]),
                method: Arc::from("pilot"),
                notes: Vec::new(),
                accept_rate: None,
                bandwidth: Some(0.3),
                ess: None,
            };
            let prepared = PilotKde::new(&raw.values, raw.bandwidth.unwrap());
            for x in [-50.0, -0.5, -0.0, 0.1, 0.9, 2.0, 4.0, 20.0] {
                assert_eq!(KdeDoSampler::density(&raw, x).to_bits(), prepared.density(x).to_bits());
            }
        }
    }

    #[test]
    fn mcmc_refuses_unusable_chain_controls_before_sampling() {
        let model = continuous_outcome_scm();
        let ctx = ExecutionContext::for_tests(1);
        let mut rng = CausalRng::from_seed(3);
        let mut ws = MechanismWorkspace::default();
        let iv = [Intervention::set(VariableId::from_raw(0), Value::f64(1.0))];
        let outcome = VariableId::from_raw(1);
        let cases = [
            ("wrapping thinning", McmcDoSampler { thin: 1 << 63, ..McmcDoSampler::new(outcome) }),
            (
                "non-finite proposal step",
                McmcDoSampler { proposal_sd: f64::NAN, ..McmcDoSampler::new(outcome) },
            ),
            (
                "endless burn-in",
                McmcDoSampler { burn_in: usize::MAX, ..McmcDoSampler::new(outcome) },
            ),
        ];
        for (case, sampler) in cases {
            let result = sampler.sample_kernel(&model, &iv, 30, &mut rng, &mut ws, &ctx);
            assert!(
                matches!(result, Err(ModelError::Shape { .. })),
                "{case}: refused as a shape error before any sampling work"
            );
        }
    }
}
