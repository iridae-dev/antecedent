// SPDX-License-Identifier: MIT OR Apache-2.0
//! Hamiltonian Monte Carlo for explicit log-density targets with an exact gradient.
//!
//! The target supplies its log density and gradient at a point; the sampler runs a fixed
//! number of leapfrog steps per transition with a jittered step, adapts the step by Nesterov
//! dual averaging (Hoffman & Gelman 2014, alg. 5) during warmup and keeps the averaged step
//! for every retained draw. The kinetic energy uses the identity metric, so the caller passes
//! a target already scaled to roughly unit width (for example whitened at a posterior mode).
//! A trajectory whose energy error is not finite or exceeds [`DIVERGENCE`] is rejected.
//!
//! [`sample_nuts_dispersed_parallel`] and [`nuts_step`] replace the fixed trajectory with the
//! No-U-Turn sampler (Hoffman & Gelman 2014) with multinomial sampling of the trajectory
//! (Betancourt 2017): the trajectory doubles until it turns back on itself, so it crosses a
//! long curved ridge that a fixed number of leapfrog steps traverses only slowly.
//!
//! Draws use the layout of [`crate::metropolis::MetropolisDraws`], and every chain's streams
//! are keyed by its index, so the output is bit-identical for every thread count.
//! The sampler does not certify mixing: the caller gates the draws on R-hat and ESS.
//!
//! No count is capped. Each sampler quotes its work, `chains * (warmup + draws) * leapfrog
//! steps per transition * parameters` operations (a No-U-Turn transition is quoted at its
//! deepest trajectory, `2^max_depth - 1` steps, and a tempered one at every rung of its
//! ladder), against the HMC work limit of the execution context, and leases the retained
//! draws, `chains * draws * parameters * 8` bytes plus workspace, from its admission pool
//! before any chain starts.

use antecedent_core::{CausalRng, ExecutionContext};
use antecedent_kernels::standard_normal;

use crate::metropolis::{MetropolisDraws, MetropolisError};
use crate::sampler_admission::{SamplerQuote, admit};

mod diagnostics;

use diagnostics::{ChainAccumulator, StopReason, TrajectoryDiagnostics};
pub use diagnostics::{NutsChainDiagnostics, NutsDiagnostics, NutsPhaseDiagnostics};

/// The most trajectory doublings a No-U-Turn transition can declare: the steps of a trajectory
/// of `2^depth` states are counted in a `usize`, so a deeper declaration cannot be represented
/// (62 where `usize` has 64 bits).
const MAX_REPRESENTABLE_DEPTH: u32 = usize::BITS - 2;

/// Bytes of the retained draws of `chains` chains of `draws` draws of `parameters` values plus
/// `workspace_words` words of workspace.
fn retained_bytes(
    parameters: usize,
    chains: usize,
    draws: usize,
    workspace_words: usize,
) -> Result<u64, MetropolisError> {
    parameters
        .checked_mul(chains)
        .and_then(|words| words.checked_mul(draws))
        .and_then(|words| words.checked_add(workspace_words))
        .and_then(|words| words.checked_mul(size_of::<f64>()))
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or_else(|| {
            MetropolisError::Resource(
                "the retained draws overflow the byte count; next attempt: request fewer chains, \
                 draws or parameters"
                    .into(),
            )
        })
}

/// Operations of one No-U-Turn transition over `parameters` coordinates at its deepest
/// trajectory: `(2^max_depth - 1)` leapfrog steps of `parameters` operations each, for each of
/// `replicas` replicas.
fn nuts_transition_work(parameters: usize, max_depth: u32, replicas: usize) -> u128 {
    nuts_steps_at_most(max_depth)
        .saturating_mul(parameters as u128)
        .saturating_mul(replicas as u128)
}

/// Admit the work of a caller-driven chain loop that takes `transitions_per_chain` transitions
/// on each of `chains` chains, each of at most `steps_per_transition` gradient evaluations over
/// `parameters` coordinates (a No-U-Turn transition of depth `max_depth` takes at most
/// `2^max_depth - 1`), against the HMC work limit of `ctx`. Nothing is leased: the caller admits
/// the memory its loop retains.
///
/// # Errors
/// [`MetropolisError::Cancelled`] when `ctx` is cancelled; [`MetropolisError::Resource`] when the
/// quoted work exceeds the HMC work limit.
pub fn admit_chain_work(
    ctx: &ExecutionContext,
    sampler: &str,
    chains: usize,
    transitions_per_chain: usize,
    steps_per_transition: u128,
    parameters: usize,
) -> Result<(), MetropolisError> {
    let per_transition = steps_per_transition.saturating_mul(parameters as u128);
    let work = (chains as u128)
        .saturating_mul(transitions_per_chain as u128)
        .saturating_mul(per_transition);
    crate::sampler_admission::admit_work(ctx, sampler, work)
}

/// Gradient evaluations of a No-U-Turn transition declared to `max_depth` doublings, at most:
/// `2^max_depth - 1`, saturating at the deepest representable declaration.
#[must_use]
pub fn nuts_steps_at_most(max_depth: u32) -> u128 {
    (1_u128 << max_depth.min(MAX_REPRESENTABLE_DEPTH)) - 1
}

/// Energy error beyond which a trajectory counts as divergent and is rejected.
pub const DIVERGENCE: f64 = 1000.0;

/// Chains, schedule and leapfrog settings of [`sample_gradient_hmc_dispersed_parallel`].
#[derive(Clone, Copy, Debug)]
pub struct GradientHmcOptions {
    /// Independent semantic chain streams, at least 2 (the execution context's work and memory
    /// limits bound the count).
    pub chains: usize,
    /// Discarded iterations per chain, during which the step is adapted.
    pub warmup: usize,
    /// Retained draws per chain, at least 8.
    pub draws: usize,
    /// Leapfrog steps per transition, at least 1.
    pub leapfrog_steps: u32,
    /// Step the adaptation starts from.
    pub initial_step: f64,
    /// Acceptance probability the dual averaging targets.
    pub target_accept: f64,
}

impl Default for GradientHmcOptions {
    fn default() -> Self {
        Self {
            chains: 4,
            warmup: 1000,
            draws: 1000,
            leapfrog_steps: 16,
            initial_step: 0.2,
            target_accept: 0.8,
        }
    }
}

/// Log density and gradient of the target at one point; `None` outside its support.
pub type GradientTarget<'a> = dyn Fn(&[f64]) -> Option<(f64, Vec<f64>)> + Sync + 'a;

/// Nesterov dual averaging of the leapfrog step during warmup.
#[derive(Clone, Copy, Debug)]
pub struct StepAdaptation {
    mu: f64,
    h_bar: f64,
    log_step_bar: f64,
    iteration: f64,
    target_accept: f64,
    /// Step the next warmup transition uses.
    pub step: f64,
}

impl StepAdaptation {
    /// Adaptation from `initial_step` toward `target_accept`.
    #[must_use]
    pub fn new(initial_step: f64, target_accept: f64) -> Self {
        Self {
            mu: (10.0 * initial_step).ln(),
            h_bar: 0.0,
            log_step_bar: initial_step.ln(),
            iteration: 0.0,
            target_accept,
            step: initial_step,
        }
    }

    /// Fold one warmup transition's acceptance probability into the step.
    pub fn update(&mut self, accept_prob: f64) {
        const GAMMA: f64 = 0.05;
        const T0: f64 = 10.0;
        const KAPPA: f64 = 0.75;
        self.iteration += 1.0;
        let m = self.iteration;
        let eta = 1.0 / (m + T0);
        self.h_bar = (1.0 - eta) * self.h_bar + eta * (self.target_accept - accept_prob);
        let log_step = (self.mu - m.sqrt() / GAMMA * self.h_bar).clamp(-20.0, 5.0);
        let weight = m.powf(-KAPPA);
        self.log_step_bar = weight * log_step + (1.0 - weight) * self.log_step_bar;
        self.step = log_step.exp();
    }

    /// The averaged step every retained transition uses.
    #[must_use]
    pub fn finalize(&self) -> f64 {
        self.log_step_bar.exp()
    }
}

/// One transition's outcome.
#[derive(Clone, Debug)]
pub struct Transition {
    /// Whether the proposal was accepted.
    pub accepted: bool,
    /// Metropolis acceptance probability of the proposal (0 for a divergent trajectory).
    pub accept_prob: f64,
}

/// One HMC transition from `position` (log density `logp`, gradient `gradient`), updating all
/// three in place when the proposal is accepted. The executed step is `step` jittered by a
/// uniform factor in `[0.8, 1.2]`.
#[allow(clippy::ptr_arg, reason = "retain the public transition function pointer signature")]
pub fn transition(
    position: &mut Vec<f64>,
    logp: &mut f64,
    gradient: &mut Vec<f64>,
    step: f64,
    leapfrog_steps: u32,
    target: &GradientTarget<'_>,
    rng: &mut CausalRng,
) -> Result<Transition, MetropolisError> {
    let mut scratch = vec![0.0; 2 * position.len()];
    transition_with_scratch::<0, _>(
        position,
        logp,
        gradient,
        step,
        leapfrog_steps,
        target,
        rng,
        &mut scratch,
    )
}

// Proposal and momentum are private to the chain. Rejections leave the
// current state untouched, so the same storage can serve every trajectory.
#[inline]
#[allow(clippy::too_many_arguments, reason = "transition inputs plus reusable chain storage")]
fn transition_with_scratch<
    const N: usize,
    F: Fn(&[f64]) -> Option<(f64, Vec<f64>)> + Sync + ?Sized,
>(
    position: &mut [f64],
    logp: &mut f64,
    gradient: &mut Vec<f64>,
    step: f64,
    leapfrog_steps: u32,
    target: &F,
    rng: &mut CausalRng,
    scratch: &mut [f64],
) -> Result<Transition, MetropolisError> {
    let dim = if N == 0 { position.len() } else { N };
    let scratch = &mut scratch[..2 * dim];
    let (q, p) = scratch.split_at_mut(dim);
    q.copy_from_slice(position);
    let step = step * (0.8 + 0.4 * rng.next_f64());
    for pi in &mut *p {
        *pi = standard_normal(rng);
    }
    let kinetic = 0.5 * p.iter().map(|p| p * p).sum::<f64>();
    let mut proposal_logp = *logp;
    let mut proposal_gradient = [0.0; N];
    let mut dynamic_gradient = None;
    for (pi, gi) in p.iter_mut().zip(gradient.iter()) {
        *pi += 0.5 * step * gi;
    }
    let mut diverged = false;
    for leap in 0..leapfrog_steps {
        for (qi, pi) in q.iter_mut().zip(p.iter()) {
            *qi += step * pi;
        }
        let Some((value, next)) = target(q) else {
            diverged = true;
            break;
        };
        if value.is_nan() || value == f64::INFINITY || next.len() != dim {
            return Err(MetropolisError::Invalid("nonfinite target"));
        }
        // Copy small gradients immediately so an inlined target's temporary
        // Vec can be eliminated. Wider targets move only the final Vec.
        if N != 0 {
            proposal_gradient.copy_from_slice(&next);
        }
        let g = if N == 0 { next.as_slice() } else { &proposal_gradient };
        if !value.is_finite() || g.iter().any(|g| !g.is_finite()) {
            diverged = true;
            break;
        }
        proposal_logp = value;
        let factor = if leap + 1 == leapfrog_steps { 0.5 } else { 1.0 };
        for (pi, gi) in p.iter_mut().zip(g) {
            *pi += factor * step * gi;
        }
        if N == 0 && leap + 1 == leapfrog_steps {
            dynamic_gradient = Some(next);
        }
    }
    let energy_error = if diverged {
        f64::INFINITY
    } else {
        let proposal_kinetic = 0.5 * p.iter().map(|v| v * v).sum::<f64>();
        (-*logp + kinetic) - (-proposal_logp + proposal_kinetic)
    };
    if !energy_error.is_finite() || -energy_error > DIVERGENCE {
        return Ok(Transition { accepted: false, accept_prob: 0.0 });
    }
    let accept_prob = energy_error.exp().min(1.0);
    let accepted = rng.next_f64() < accept_prob;
    if accepted {
        position.copy_from_slice(q);
        *logp = proposal_logp;
        if let Some(next) = dynamic_gradient {
            *gradient = next;
        } else if N != 0 {
            gradient.copy_from_slice(&proposal_gradient);
        }
    }
    Ok(Transition { accepted, accept_prob })
}

/// Sample a target with HMC, each chain starting at `center` plus an independent Gaussian
/// offset of standard deviation `spread` (a start outside the support is redrawn at most 64
/// times, then the target is refused). Chains run under `ctx.parallelism`; the lowest-index
/// failure is reported.
///
/// A concrete target lets the compiler inline the gradient evaluation for small
/// models. A borrowed [`GradientTarget`] is also accepted.
pub fn sample_gradient_hmc_dispersed_parallel<
    F: Fn(&[f64]) -> Option<(f64, Vec<f64>)> + Sync + ?Sized,
>(
    center: &[f64],
    spread: f64,
    options: GradientHmcOptions,
    ctx: &ExecutionContext,
    target: &F,
) -> Result<MetropolisDraws, MetropolisError> {
    let p = center.len();
    if p == 0
        || options.chains < 2
        || options.draws < 8
        || options.leapfrog_steps == 0
        || !(options.initial_step.is_finite() && options.initial_step > 0.0)
        || !(options.target_accept > 0.0 && options.target_accept < 1.0)
        || !(spread.is_finite() && spread > 0.0)
        || center.iter().any(|v| !v.is_finite())
    {
        return Err(MetropolisError::Invalid("shape"));
    }
    let bytes = retained_bytes(p, options.chains, options.draws, p.saturating_mul(8))?;
    let transition = u128::from(options.leapfrog_steps).saturating_mul(p as u128);
    let quote = SamplerQuote::new(
        options.chains,
        options.warmup,
        options.draws,
        0,
        transition,
        u128::from(bytes),
    );
    let _lease = admit(ctx, "Hamiltonian Monte Carlo", quote)?;
    let chains = ctx.map_indexed(options.chains, |chain, _inner| {
        run_chain(chain, center, spread, options, ctx, target)
    })?;
    let mut samples = Vec::with_capacity(p * options.chains * options.draws);
    let mut accepted = Vec::with_capacity(options.chains);
    for (chain_samples, count) in chains {
        samples.extend_from_slice(&chain_samples);
        accepted.push(count);
    }
    Ok(MetropolisDraws { samples, accepted })
}

fn run_chain<F: Fn(&[f64]) -> Option<(f64, Vec<f64>)> + Sync + ?Sized>(
    chain: usize,
    center: &[f64],
    spread: f64,
    options: GradientHmcOptions,
    ctx: &ExecutionContext,
    target: &F,
) -> Result<(Vec<f64>, usize), MetropolisError> {
    let p = center.len();
    let mut rng =
        ctx.rng.stream(antecedent_core::derive_stream(0x4847_4d43_4348_4e53, chain as u64));
    let mut start_rng =
        ctx.rng.stream(antecedent_core::derive_stream(0x4847_4d43_5354_5254, chain as u64));
    let mut start = None;
    for _ in 0..64 {
        let q: Vec<f64> =
            center.iter().map(|x| x + spread * standard_normal(&mut start_rng)).collect();
        if let Some((value, gradient)) = target(&q)
            && value.is_finite()
            && gradient.len() == p
            && gradient.iter().all(|g| g.is_finite())
        {
            start = Some((q, value, gradient));
            break;
        }
    }
    let (mut q, mut logp, mut gradient) =
        start.ok_or(MetropolisError::Invalid("dispersed start density"))?;
    let mut adaptation = StepAdaptation::new(options.initial_step, options.target_accept);
    let mut step = options.initial_step;
    let mut samples = Vec::with_capacity(p * options.draws);
    let mut scratch = vec![0.0; 2 * p];
    // Dispatch once per chain. Zero selects the runtime-width kernel.
    let advance = match p {
        1 => transition_with_scratch::<1, _>,
        2 => transition_with_scratch::<2, _>,
        3 => transition_with_scratch::<3, _>,
        4 => transition_with_scratch::<4, _>,
        _ => transition_with_scratch::<0, _>,
    };
    let mut acceptance = 0_usize;
    for iteration in 0..options.warmup + options.draws {
        if ctx.cancellation.is_cancelled() {
            return Err(MetropolisError::Cancelled);
        }
        if iteration == options.warmup && options.warmup > 0 {
            step = adaptation.finalize();
        } else if iteration < options.warmup {
            step = adaptation.step;
        }
        let outcome = advance(
            &mut q,
            &mut logp,
            &mut gradient,
            step,
            options.leapfrog_steps,
            target,
            &mut rng,
            &mut scratch,
        )?;
        if iteration < options.warmup {
            adaptation.update(outcome.accept_prob);
        } else {
            acceptance += usize::from(outcome.accepted);
            samples.extend_from_slice(&q);
        }
    }
    Ok((samples, acceptance))
}

/// Chains, schedule and trajectory limit of [`sample_nuts_dispersed_parallel`].
#[derive(Clone, Copy, Debug)]
pub struct NutsOptions {
    /// Independent semantic chain streams, at least 2 (the execution context's work and memory
    /// limits bound the count).
    pub chains: usize,
    /// Discarded iterations per chain, during which the step is adapted.
    pub warmup: usize,
    /// Retained draws per chain, at least 8.
    pub draws: usize,
    /// Most trajectory doublings per transition, from 1 to 62: at most `2^max_depth - 1`
    /// leapfrog steps. The caller declares it; the execution context's work limit bounds it,
    /// because a transition is quoted at its deepest trajectory. A trajectory that reaches it
    /// without turning back is a saturated tree, which the caller reads as a diagnostic.
    pub max_depth: u32,
    /// Step the adaptation starts from.
    pub initial_step: f64,
    /// Mean acceptance statistic the dual averaging targets.
    pub target_accept: f64,
}

/// One end of a No-U-Turn trajectory: position, momentum, log density and its gradient.
#[derive(Clone)]
struct Phase {
    q: Vec<f64>,
    p: Vec<f64>,
    logp: f64,
    gradient: Vec<f64>,
}

impl Phase {
    /// A placeholder for the ends of a subtree that is invalid: its ends are never read.
    const fn empty() -> Self {
        Self { q: Vec::new(), p: Vec::new(), logp: 0.0, gradient: Vec::new() }
    }
}

/// A subtree: the momentum at its end adjacent to the tree it extends (`inner_p`), its far end
/// (`outer`), its multinomial proposal (position, log density and gradient; the momentum is
/// not kept), the log of its total weight and its summed momentum.
struct Subtree {
    inner_p: Vec<f64>,
    outer: Phase,
    // None on a viable subtree means the selected proposal is its
    // outer endpoint. Defer copying it until the endpoint must survive.
    proposal: Option<Phase>,
    proposal_energy: f64,
    log_weight: f64,
    momentum: Vec<f64>,
    stop: Option<StopReason>,
    accept_sum: f64,
    steps: usize,
}

fn log_add(a: f64, b: f64) -> f64 {
    if a.is_infinite() && a < 0.0 {
        return b;
    }
    if b.is_infinite() && b < 0.0 {
        return a;
    }
    let high = a.max(b);
    high + ((a - high).exp() + (b - high).exp()).ln()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Whether a trajectory with summed momentum `rho` and end momenta `start`, `end` has turned
/// back on itself (the identity-metric No-U-Turn criterion).
fn turned(rho: &[f64], start: &[f64], end: &[f64]) -> bool {
    dot(rho, start) <= 0.0 || dot(rho, end) <= 0.0
}

/// One leapfrog step of `step` (signed) from `from`, or `None` when the target leaves its
/// support or returns a non-finite gradient.
fn leapfrog(
    from: &Phase,
    step: f64,
    target: &GradientTarget<'_>,
) -> Result<Option<Phase>, MetropolisError> {
    let mut p: Vec<f64> =
        from.p.iter().zip(&from.gradient).map(|(p, g)| p + 0.5 * step * g).collect();
    let q: Vec<f64> = from.q.iter().zip(&p).map(|(q, p)| q + step * p).collect();
    let Some((logp, gradient)) = target(&q) else {
        return Ok(None);
    };
    if logp.is_nan() || logp == f64::INFINITY || gradient.len() != q.len() {
        return Err(MetropolisError::Invalid("nonfinite target"));
    }
    if !logp.is_finite() || gradient.iter().any(|g| !g.is_finite()) {
        return Ok(None);
    }
    for (p, g) in p.iter_mut().zip(&gradient) {
        *p += 0.5 * step * g;
    }
    Ok(Some(Phase { q, p, logp, gradient }))
}

/// One failed leapfrog step that stopped the trajectory.
const fn invalid_leaf() -> Subtree {
    Subtree {
        inner_p: Vec::new(),
        outer: Phase::empty(),
        proposal: None,
        proposal_energy: f64::NAN,
        log_weight: f64::NEG_INFINITY,
        momentum: Vec::new(),
        stop: Some(StopReason::Divergence),
        accept_sum: 0.0,
        steps: 1,
    }
}

fn hamiltonian(phase: &Phase) -> f64 {
    -phase.logp + 0.5 * dot(&phase.p, &phase.p)
}

/// Build a subtree of `2^depth` leapfrog steps from `from` in the direction of `step`'s sign,
/// with multinomial proposals relative to the initial energy `h0`. An invalid subtree (a
/// divergence or an inner U-turn) stops the trajectory.
fn build(
    from: &Phase,
    step: f64,
    depth: u32,
    h0: f64,
    target: &GradientTarget<'_>,
    rng: &mut CausalRng,
) -> Result<Subtree, MetropolisError> {
    if depth == 0 {
        let Some(next) = leapfrog(from, step, target)? else {
            return Ok(invalid_leaf());
        };
        let energy = hamiltonian(&next);
        let error = energy - h0;
        if !error.is_finite() || error > DIVERGENCE {
            return Ok(invalid_leaf());
        }
        return Ok(Subtree {
            momentum: next.p.clone(),
            inner_p: next.p.clone(),
            outer: next,
            proposal: None,
            proposal_energy: energy,
            log_weight: -error,
            stop: None,
            accept_sum: (-error).exp().min(1.0),
            steps: 1,
        });
    }
    let mut first = build(from, step, depth - 1, h0, target, rng)?;
    if first.stop.is_some() {
        return Ok(first);
    }
    let second = build(&first.outer, step, depth - 1, h0, target, rng)?;
    let accept_sum = first.accept_sum + second.accept_sum;
    let steps = first.steps + second.steps;
    if second.stop.is_some() {
        return Ok(Subtree { accept_sum, steps, ..second });
    }
    let log_weight = log_add(first.log_weight, second.log_weight);
    let (proposal, proposal_energy) = if rng.next_f64().ln() < second.log_weight - log_weight {
        (second.proposal, second.proposal_energy)
    } else {
        // The left endpoint is no longer needed for extension.
        (
            Some(first.proposal.unwrap_or_else(|| Phase {
                q: first.outer.q,
                p: Vec::new(),
                logp: first.outer.logp,
                gradient: first.outer.gradient,
            })),
            first.proposal_energy,
        )
    };
    for (left, right) in first.momentum.iter_mut().zip(&second.momentum) {
        *left += right;
    }
    let stop =
        turned(&first.momentum, &first.inner_p, &second.outer.p).then_some(StopReason::UTurn);
    Ok(Subtree {
        inner_p: first.inner_p,
        outer: second.outer,
        proposal,
        proposal_energy,
        log_weight,
        momentum: first.momentum,
        stop,
        accept_sum,
        steps,
    })
}

/// One No-U-Turn transition (multinomial sampling, Betancourt 2017) from `current`, returning
/// the next state, mean acceptance statistic and trajectory diagnostics.
fn nuts_transition(
    position: &[f64],
    logp: f64,
    gradient: &[f64],
    step: f64,
    max_depth: u32,
    target: &GradientTarget<'_>,
    rng: &mut CausalRng,
) -> Result<(Phase, f64, TrajectoryDiagnostics), MetropolisError> {
    let start = Phase {
        q: position.to_vec(),
        p: (0..position.len()).map(|_| standard_normal(rng)).collect(),
        logp,
        gradient: gradient.to_vec(),
    };
    let h0 = hamiltonian(&start);
    let mut sample =
        Phase { q: position.to_vec(), p: Vec::new(), logp, gradient: gradient.to_vec() };
    let mut momentum = start.p.clone();
    let (mut backward, mut forward) = (start.clone(), start);
    let mut energy = h0;
    let mut completed_depth = 0;
    let mut reason = StopReason::DepthLimit;
    let mut log_weight = 0.0_f64;
    let (mut accept_sum, mut steps) = (0.0, 0_usize);
    for depth in 0..max_depth {
        let forwards = rng.next_f64() < 0.5;
        let edge = if forwards { &forward } else { &backward };
        let subtree = build(edge, if forwards { step } else { -step }, depth, h0, target, rng)?;
        accept_sum += subtree.accept_sum;
        steps += subtree.steps;
        if let Some(stop) = subtree.stop {
            reason = stop;
            break;
        }
        completed_depth += 1;
        if rng.next_f64().ln() < subtree.log_weight - log_weight {
            sample = subtree.proposal.unwrap_or_else(|| Phase {
                q: subtree.outer.q.clone(),
                p: Vec::new(),
                logp: subtree.outer.logp,
                gradient: subtree.outer.gradient.clone(),
            });
            energy = subtree.proposal_energy;
        }
        log_weight = log_add(log_weight, subtree.log_weight);
        for (m, s) in momentum.iter_mut().zip(&subtree.momentum) {
            *m += s;
        }
        if forwards {
            forward = subtree.outer;
        } else {
            backward = subtree.outer;
        }
        if turned(&momentum, &backward.p, &forward.p) {
            reason = StopReason::UTurn;
            break;
        }
    }
    let accept = if steps == 0 { 0.0 } else { accept_sum / steps as f64 };
    let diagnostic =
        TrajectoryDiagnostics { reason, depth: completed_depth, steps, step_size: step, energy };
    Ok((Phase { p: Vec::new(), ..sample }, accept, diagnostic))
}

/// One No-U-Turn transition from `position` (log density `logp`, gradient `gradient`),
/// updating all three in place, with the step jittered by a uniform factor in `[0.8, 1.2]`
/// and at most `max_depth` trajectory doublings. `accept_prob` is the trajectory's mean
/// acceptance statistic, the quantity the step adaptation folds in.
///
/// # Errors
/// A non-finite target.
pub fn nuts_step(
    position: &mut Vec<f64>,
    logp: &mut f64,
    gradient: &mut Vec<f64>,
    step: f64,
    max_depth: u32,
    target: &GradientTarget<'_>,
    rng: &mut CausalRng,
) -> Result<Transition, MetropolisError> {
    nuts_step_diagnostic(position, logp, gradient, step, max_depth, target, rng)
        .map(|(transition, _)| transition)
}

fn nuts_step_diagnostic(
    position: &mut Vec<f64>,
    logp: &mut f64,
    gradient: &mut Vec<f64>,
    step: f64,
    max_depth: u32,
    target: &GradientTarget<'_>,
    rng: &mut CausalRng,
) -> Result<(Transition, TrajectoryDiagnostics), MetropolisError> {
    let jittered = step * (0.8 + 0.4 * rng.next_f64());
    let (next, accept_prob, diagnostics) =
        nuts_transition(position, *logp, gradient, jittered, max_depth, target, rng)?;
    let accepted = next.q != *position;
    *position = next.q;
    *logp = next.logp;
    *gradient = next.gradient;
    Ok((Transition { accepted, accept_prob }, diagnostics))
}

/// Sample a target with the No-U-Turn sampler under the identity metric, each chain starting
/// at `center` plus an independent Gaussian offset of standard deviation `spread`, the step
/// adapted by dual averaging toward `target_accept` during warmup and fixed afterwards.
/// Chains run under `ctx.parallelism` on streams keyed by their index, so the draws do not
/// depend on the thread count. The sampler does not certify mixing: the caller gates the
/// draws on R-hat and ESS. If the context has a progress sink, the first divergence and
/// first maximum-depth event in each chain and phase are reported as they occur.
///
/// # Errors
/// An invalid shape, a start outside the support after 64 redraws, a non-finite target,
/// cancellation, or work or memory above the limits of the execution context.
pub fn sample_nuts_dispersed_parallel(
    center: &[f64],
    spread: f64,
    options: NutsOptions,
    ctx: &ExecutionContext,
    target: &GradientTarget<'_>,
) -> Result<MetropolisDraws, MetropolisError> {
    sample_nuts::<false>(center, spread, options, ctx, target).map(|(draws, _)| draws)
}

/// Sample plain No-U-Turn chains and return bounded, per-chain diagnostics for that run.
///
/// The execution progress sink, if present, receives the first divergence and first maximum
/// depth hit in each phase of each chain. These alerts include the chain and the fraction
/// of its current phase completed. Alerts from different chains can be interleaved.
///
/// # Errors
/// As in [`sample_nuts_dispersed_parallel`], plus refusal of the diagnostic storage quote.
pub fn sample_nuts_with_diagnostics(
    center: &[f64],
    spread: f64,
    options: NutsOptions,
    ctx: &ExecutionContext,
    target: &GradientTarget<'_>,
) -> Result<(MetropolisDraws, NutsDiagnostics), MetropolisError> {
    let (draws, chains) = sample_nuts::<true>(center, spread, options, ctx, target)?;
    Ok((draws, NutsDiagnostics { max_depth: options.max_depth, chains }))
}

fn sample_nuts<const TRACK: bool>(
    center: &[f64],
    spread: f64,
    options: NutsOptions,
    ctx: &ExecutionContext,
    target: &GradientTarget<'_>,
) -> Result<(MetropolisDraws, Vec<NutsChainDiagnostics>), MetropolisError> {
    let p = center.len();
    if p == 0
        || options.chains < 2
        || options.draws < 8
        || options.max_depth == 0
        || options.max_depth > MAX_REPRESENTABLE_DEPTH
        || !(options.initial_step.is_finite() && options.initial_step > 0.0)
        || !(options.target_accept > 0.0 && options.target_accept < 1.0)
        || !(spread.is_finite() && spread > 0.0)
        || center.iter().any(|v| !v.is_finite())
    {
        return Err(MetropolisError::Invalid("shape"));
    }
    let bytes = retained_bytes(p, options.chains, options.draws, p.saturating_mul(8))?;
    let diagnostics_bytes = if TRACK {
        // The per-worker report and the indexed and packed copies can coexist at merge.
        (options.chains as u128) * 3 * size_of::<NutsChainDiagnostics>() as u128
    } else {
        0
    };
    let quote = SamplerQuote::new(
        options.chains,
        options.warmup,
        options.draws,
        0,
        nuts_transition_work(p, options.max_depth, 1),
        u128::from(bytes) + diagnostics_bytes,
    );
    let _lease = admit(ctx, "No-U-Turn sampling", quote)?;
    let chains = ctx.map_indexed(options.chains, |chain, _inner| {
        run_nuts_chain::<TRACK>(chain, center, spread, options, ctx, target)
    })?;
    let mut samples = Vec::with_capacity(p * options.chains * options.draws);
    let mut accepted = Vec::with_capacity(options.chains);
    let mut diagnostics = Vec::with_capacity(if TRACK { options.chains } else { 0 });
    for (chain_samples, count, report) in chains {
        samples.extend_from_slice(&chain_samples);
        accepted.push(count);
        diagnostics.extend(report.map(|report| *report));
    }
    Ok((MetropolisDraws { samples, accepted }, diagnostics))
}

type NutsChainOutput = (Vec<f64>, usize, Option<Box<NutsChainDiagnostics>>);

fn run_nuts_chain<const TRACK: bool>(
    chain: usize,
    center: &[f64],
    spread: f64,
    options: NutsOptions,
    ctx: &ExecutionContext,
    target: &GradientTarget<'_>,
) -> Result<NutsChainOutput, MetropolisError> {
    let p = center.len();
    let mut rng =
        ctx.rng.stream(antecedent_core::derive_stream(0x4e55_5453_4348_4e53, chain as u64));
    let mut start_rng =
        ctx.rng.stream(antecedent_core::derive_stream(0x4e55_5453_5354_5254, chain as u64));
    let mut start = None;
    for _ in 0..64 {
        let q: Vec<f64> =
            center.iter().map(|x| x + spread * standard_normal(&mut start_rng)).collect();
        if let Some((logp, gradient)) = target(&q)
            && logp.is_finite()
            && gradient.len() == p
            && gradient.iter().all(|g| g.is_finite())
        {
            start = Some(Phase { q, p: Vec::new(), logp, gradient });
            break;
        }
    }
    let Phase { q: mut position, mut logp, mut gradient, .. } =
        start.ok_or(MetropolisError::Invalid("dispersed start density"))?;
    let mut adaptation = StepAdaptation::new(options.initial_step, options.target_accept);
    let mut step = options.initial_step;
    let mut samples = Vec::with_capacity(p * options.draws);
    let mut moved = 0_usize;
    let mut diagnostics = ChainAccumulator::default();
    let observe = TRACK || ctx.progress.is_some();
    for iteration in 0..options.warmup + options.draws {
        if ctx.cancellation.is_cancelled() {
            return Err(MetropolisError::Cancelled);
        }
        if iteration == options.warmup && options.warmup > 0 {
            step = adaptation.finalize();
        } else if iteration < options.warmup {
            step = adaptation.step;
        }
        let (outcome, trajectory) = nuts_step_diagnostic(
            &mut position,
            &mut logp,
            &mut gradient,
            step,
            options.max_depth,
            target,
            &mut rng,
        )?;
        let warmup = iteration < options.warmup;
        if observe {
            diagnostics.record(
                chain,
                warmup,
                options.max_depth,
                if warmup { options.warmup } else { options.draws },
                outcome.accept_prob,
                trajectory,
                ctx,
            );
        }
        if warmup {
            adaptation.update(outcome.accept_prob);
        } else {
            moved += usize::from(outcome.accepted);
            samples.extend_from_slice(&position);
        }
    }
    Ok((samples, moved, TRACK.then(|| Box::new(diagnostics.finish(chain)))))
}

/// Replica exchange of No-U-Turn chains: each of `options.chains` chains runs one replica per
/// inverse temperature in `ladder` (descending from 1), each targeting the density raised to
/// its inverse temperature with its own adapted step, and after every iteration proposes to
/// swap the states of adjacent replicas (even and odd pairs alternately). Only the states of
/// the untempered replica are retained, so the draws target the density itself; the hotter
/// replicas carry states between modes the untempered replica alone would not cross.
///
/// # Errors
/// As [`sample_nuts_dispersed_parallel`], or a ladder that is empty, does not start at 1 or
/// does not decrease strictly within `(0, 1]`. Every rung is charged to the work quote.
pub fn sample_tempered_nuts_dispersed_parallel(
    center: &[f64],
    spread: f64,
    options: NutsOptions,
    ladder: &[f64],
    ctx: &ExecutionContext,
    target: &GradientTarget<'_>,
) -> Result<MetropolisDraws, MetropolisError> {
    let untempered = ladder.first().is_some_and(|&beta| beta.to_bits() == 1.0_f64.to_bits());
    if ladder.is_empty()
        || !untempered
        || ladder.windows(2).any(|pair| !(pair[1] < pair[0] && pair[1] > 0.0))
    {
        return Err(MetropolisError::Invalid("inverse temperature ladder"));
    }
    let p = center.len();
    if p == 0
        || options.chains < 2
        || options.draws < 8
        || options.max_depth == 0
        || options.max_depth > MAX_REPRESENTABLE_DEPTH
        || !(options.initial_step.is_finite() && options.initial_step > 0.0)
        || !(options.target_accept > 0.0 && options.target_accept < 1.0)
        || !(spread.is_finite() && spread > 0.0)
        || center.iter().any(|v| !v.is_finite())
    {
        return Err(MetropolisError::Invalid("shape"));
    }
    let bytes = retained_bytes(
        p,
        options.chains,
        options.draws,
        p.saturating_mul(8).saturating_mul(ladder.len()),
    )?;
    let quote = SamplerQuote::new(
        options.chains,
        options.warmup,
        options.draws,
        0,
        nuts_transition_work(p, options.max_depth, ladder.len()),
        u128::from(bytes),
    );
    let _lease = admit(ctx, "tempered No-U-Turn sampling", quote)?;
    let chains = ctx.map_indexed(options.chains, |chain, _inner| {
        run_tempered_chain(chain, center, spread, options, ladder, ctx, target)
    })?;
    let mut samples = Vec::with_capacity(p * options.chains * options.draws);
    let mut accepted = Vec::with_capacity(options.chains);
    for (chain_samples, count) in chains {
        samples.extend_from_slice(&chain_samples);
        accepted.push(count);
    }
    Ok(MetropolisDraws { samples, accepted })
}

/// One replica: position, untempered log density and gradient.
struct Replica {
    q: Vec<f64>,
    logp: f64,
    gradient: Vec<f64>,
}

fn run_tempered_chain(
    chain: usize,
    center: &[f64],
    spread: f64,
    options: NutsOptions,
    ladder: &[f64],
    ctx: &ExecutionContext,
    target: &GradientTarget<'_>,
) -> Result<(Vec<f64>, usize), MetropolisError> {
    let p = center.len();
    let mut rng =
        ctx.rng.stream(antecedent_core::derive_stream(0x5054_4e55_4348_4e53, chain as u64));
    let mut start_rng =
        ctx.rng.stream(antecedent_core::derive_stream(0x5054_4e55_5354_5254, chain as u64));
    let mut replicas = Vec::with_capacity(ladder.len());
    for _ in ladder {
        let mut start = None;
        for _ in 0..64 {
            let q: Vec<f64> =
                center.iter().map(|x| x + spread * standard_normal(&mut start_rng)).collect();
            if let Some((logp, gradient)) = target(&q)
                && logp.is_finite()
                && gradient.len() == p
                && gradient.iter().all(|g| g.is_finite())
            {
                start = Some(Replica { q, logp, gradient });
                break;
            }
        }
        replicas.push(start.ok_or(MetropolisError::Invalid("dispersed start density"))?);
    }
    let mut adaptations: Vec<StepAdaptation> = ladder
        .iter()
        .map(|_| StepAdaptation::new(options.initial_step, options.target_accept))
        .collect();
    let mut steps = vec![options.initial_step; ladder.len()];
    let mut samples = Vec::with_capacity(p * options.draws);
    let mut moved = 0_usize;
    for iteration in 0..options.warmup + options.draws {
        if ctx.cancellation.is_cancelled() {
            return Err(MetropolisError::Cancelled);
        }
        let before = replicas[0].q.clone();
        for (rung, &beta) in ladder.iter().enumerate() {
            if iteration == options.warmup && options.warmup > 0 {
                steps[rung] = adaptations[rung].finalize();
            } else if iteration < options.warmup {
                steps[rung] = adaptations[rung].step;
            }
            let tempered = |q: &[f64]| {
                target(q).map(|(value, gradient)| {
                    (beta * value, gradient.into_iter().map(|g| beta * g).collect())
                })
            };
            let replica = &mut replicas[rung];
            let mut logp = beta * replica.logp;
            let mut gradient: Vec<f64> = replica.gradient.iter().map(|g| beta * g).collect();
            let outcome = nuts_step(
                &mut replica.q,
                &mut logp,
                &mut gradient,
                steps[rung],
                options.max_depth,
                &tempered,
                &mut rng,
            )?;
            if outcome.accepted {
                // The untempered values at the new state, recomputed rather than divided out.
                let Some((value, raw)) = target(&replica.q) else {
                    return Err(MetropolisError::Invalid("nonfinite target"));
                };
                replica.logp = value;
                replica.gradient = raw;
            }
            if iteration < options.warmup {
                adaptations[rung].update(outcome.accept_prob);
            }
        }
        // Even pairs on even iterations, odd pairs on odd ones.
        let mut rung = iteration % 2;
        while rung + 1 < ladder.len() {
            let log_ratio =
                (ladder[rung] - ladder[rung + 1]) * (replicas[rung + 1].logp - replicas[rung].logp);
            if rng.next_f64().ln() < log_ratio {
                replicas.swap(rung, rung + 1);
            }
            rung += 2;
        }
        if iteration >= options.warmup {
            moved += usize::from(replicas[0].q != before);
            samples.extend_from_slice(&replicas[0].q);
        }
    }
    Ok((samples, moved))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_hmc_trajectories_match_dynamic_width_bit_for_bit() {
        fn check<const N: usize>() {
            let ctx = ExecutionContext::for_tests(37);
            let mut rng = ctx.rng.stream(1);
            let mut reference_rng = ctx.rng.stream(1);
            let mut q = vec![0.25; N];
            let (mut logp, mut grad) = unit_normal(&q).unwrap();
            let (mut expected_q, mut expected_logp, mut expected_grad) =
                (q.clone(), logp, grad.clone());
            let mut scratch = vec![f64::NAN; 2 * N];
            for step in [0.2, 1.8, 100.0, 0.1] {
                for leaps in [1, 2, 5] {
                    let actual = transition_with_scratch::<N, _>(
                        &mut q,
                        &mut logp,
                        &mut grad,
                        step,
                        leaps,
                        &unit_normal,
                        &mut rng,
                        &mut scratch,
                    )
                    .unwrap();
                    let expected = transition(
                        &mut expected_q,
                        &mut expected_logp,
                        &mut expected_grad,
                        step,
                        leaps,
                        &unit_normal,
                        &mut reference_rng,
                    )
                    .unwrap();
                    assert_eq!(actual.accepted, expected.accepted);
                    assert_eq!(actual.accept_prob.to_bits(), expected.accept_prob.to_bits());
                    assert_eq!(logp.to_bits(), expected_logp.to_bits());
                    for (a, b) in q.iter().chain(&grad).zip(expected_q.iter().chain(&expected_grad))
                    {
                        assert_eq!(a.to_bits(), b.to_bits());
                    }
                }
            }
            assert_eq!(rng.next_f64().to_bits(), reference_rng.next_f64().to_bits());
        }
        check::<1>();
        check::<2>();
        check::<3>();
        check::<4>();
    }

    /// A strongly correlated Gaussian is sampled with the right mean and variance.
    #[test]
    fn gradient_hmc_recovers_a_correlated_gaussian() {
        let ctx = ExecutionContext::for_tests(7);
        // Precision of a bivariate Gaussian with unit variances and correlation 0.9.
        let rho = 0.9_f64;
        let det = 1.0 - rho * rho;
        let target = |x: &[f64]| {
            let (a, b) = (x[0] - 1.0, x[1] + 2.0);
            let quad = (a * a - 2.0 * rho * a * b + b * b) / det;
            let gradient = vec![-(a - rho * b) / det, -(b - rho * a) / det];
            Some((-0.5 * quad, gradient))
        };
        let options =
            GradientHmcOptions { warmup: 500, draws: 2000, ..GradientHmcOptions::default() };
        let draws =
            sample_gradient_hmc_dispersed_parallel(&[0.0, 0.0], 1.0, options, &ctx, &target)
                .unwrap();
        let n = draws.samples.len() / 2;
        let mean0 = draws.samples.chunks_exact(2).map(|x| x[0]).sum::<f64>() / n as f64;
        let mean1 = draws.samples.chunks_exact(2).map(|x| x[1]).sum::<f64>() / n as f64;
        let var0 =
            draws.samples.chunks_exact(2).map(|x| (x[0] - mean0).powi(2)).sum::<f64>() / n as f64;
        assert!((mean0 - 1.0).abs() < 0.1, "mean {mean0}");
        assert!((mean1 + 2.0).abs() < 0.1, "mean {mean1}");
        assert!((var0 - 1.0).abs() < 0.15, "variance {var0}");
        assert!(draws.accepted.iter().all(|&a| a > 1000));
    }

    /// The draws do not depend on the thread count.
    #[test]
    fn gradient_hmc_draws_do_not_depend_on_threads() {
        let target = |x: &[f64]| Some((-0.5 * x[0] * x[0], vec![-x[0]]));
        let options = GradientHmcOptions { warmup: 50, draws: 50, ..GradientHmcOptions::default() };
        let run = |threads: u32| {
            let mut ctx = ExecutionContext::for_tests(3).with_admission(
                antecedent_core::execution::AdmissionPool::fixed(threads, u64::MAX),
            );
            ctx.parallelism = antecedent_core::Parallelism::bounded(
                antecedent_core::NonZeroThreadCount::new(threads).unwrap(),
            );
            sample_gradient_hmc_dispersed_parallel(&[0.0], 1.0, options, &ctx, &target).unwrap()
        };
        assert_eq!(run(1).samples, run(4).samples);
    }

    /// The No-U-Turn sampler recovers a strongly correlated Gaussian and a curved banana's
    /// first coordinate, and its draws do not depend on the thread count.
    #[test]
    fn nuts_recovers_a_correlated_gaussian() {
        let ctx = ExecutionContext::for_tests(11);
        let rho = 0.95_f64;
        let det = 1.0 - rho * rho;
        let target = |x: &[f64]| {
            let (a, b) = (x[0] - 1.0, x[1] + 2.0);
            let quad = (a * a - 2.0 * rho * a * b + b * b) / det;
            Some((-0.5 * quad, vec![-(a - rho * b) / det, -(b - rho * a) / det]))
        };
        let options = NutsOptions {
            chains: 4,
            warmup: 500,
            draws: 1000,
            max_depth: 8,
            initial_step: 0.3,
            target_accept: 0.8,
        };
        let draws =
            sample_nuts_dispersed_parallel(&[0.0, 0.0], 1.0, options, &ctx, &target).unwrap();
        let n = draws.samples.len() / 2;
        let mean0 = draws.samples.chunks_exact(2).map(|x| x[0]).sum::<f64>() / n as f64;
        let mean1 = draws.samples.chunks_exact(2).map(|x| x[1]).sum::<f64>() / n as f64;
        let var1 =
            draws.samples.chunks_exact(2).map(|x| (x[1] - mean1).powi(2)).sum::<f64>() / n as f64;
        assert!((mean0 - 1.0).abs() < 0.1, "mean {mean0}");
        assert!((mean1 + 2.0).abs() < 0.1, "mean {mean1}");
        assert!((var1 - 1.0).abs() < 0.15, "variance {var1}");
        let single = {
            let mut ctx = ExecutionContext::for_tests(11)
                .with_admission(antecedent_core::execution::AdmissionPool::fixed(1, u64::MAX));
            ctx.parallelism = antecedent_core::Parallelism::bounded(
                antecedent_core::NonZeroThreadCount::new(1).unwrap(),
            );
            sample_nuts_dispersed_parallel(&[0.0, 0.0], 1.0, options, &ctx, &target).unwrap()
        };
        assert_eq!(single.samples, draws.samples);
    }

    /// Replica exchange samples both modes of a well-separated two-component mixture in their
    /// proportions, which untempered chains started in one mode do not.
    #[test]
    fn tempered_nuts_crosses_between_separated_modes() {
        let ctx = ExecutionContext::for_tests(5);
        // 0.3 N(-4, 0.5^2) + 0.7 N(4, 0.5^2).
        let target = |x: &[f64]| {
            let a = (0.3_f64).ln() - 0.5 * ((x[0] + 4.0) / 0.5).powi(2);
            let b = (0.7_f64).ln() - 0.5 * ((x[0] - 4.0) / 0.5).powi(2);
            let high = a.max(b);
            let (wa, wb) = ((a - high).exp(), (b - high).exp());
            let value = high + (wa + wb).ln();
            let gradient = (wa * (-(x[0] + 4.0) / 0.25) + wb * (-(x[0] - 4.0) / 0.25)) / (wa + wb);
            Some((value, vec![gradient]))
        };
        let options = NutsOptions {
            chains: 4,
            warmup: 500,
            draws: 2000,
            max_depth: 6,
            initial_step: 0.3,
            target_accept: 0.8,
        };
        let ladder = [1.0, 0.5, 0.25, 0.12, 0.06];
        let draws =
            sample_tempered_nuts_dispersed_parallel(&[-4.0], 0.1, options, &ladder, &ctx, &target)
                .unwrap();
        let right =
            draws.samples.iter().filter(|&&x| x > 0.0).count() as f64 / draws.samples.len() as f64;
        assert!((right - 0.7).abs() < 0.08, "share in the right mode {right}");
    }

    #[allow(
        clippy::unnecessary_wraps,
        reason = "the sampler callback reports a failed density as None"
    )]
    fn unit_normal(x: &[f64]) -> Option<(f64, Vec<f64>)> {
        Some((-0.5 * x.iter().map(|v| v * v).sum::<f64>(), x.iter().map(|v| -v).collect()))
    }

    fn nuts(chains: usize, warmup: usize, draws: usize, max_depth: u32) -> NutsOptions {
        NutsOptions { chains, warmup, draws, max_depth, initial_step: 0.5, target_accept: 0.8 }
    }

    /// No count has a ceiling: a request above each former fixed bound is admitted by the
    /// default context and samples.
    #[test]
    fn requests_above_the_former_ceilings_are_admitted() {
        let ctx = ExecutionContext::for_tests(4);
        let hmc = |chains, warmup, draws, leapfrog_steps| GradientHmcOptions {
            chains,
            warmup,
            draws,
            leapfrog_steps,
            ..GradientHmcOptions::default()
        };
        let wide = vec![0.0; 1025];
        assert!(
            sample_gradient_hmc_dispersed_parallel(&wide, 1.0, hmc(2, 0, 8, 2), &ctx, &unit_normal)
                .is_ok()
        );
        assert!(
            sample_gradient_hmc_dispersed_parallel(
                &[0.0],
                1.0,
                hmc(17, 0, 8, 2),
                &ctx,
                &unit_normal
            )
            .is_ok()
        );
        let draws = sample_gradient_hmc_dispersed_parallel(
            &[0.0],
            1.0,
            hmc(2, 100_001, 100_001, 1),
            &ctx,
            &unit_normal,
        )
        .unwrap();
        assert_eq!(draws.samples.len(), 2 * 100_001);
        assert!(
            sample_gradient_hmc_dispersed_parallel(
                &[0.0],
                1.0,
                hmc(2, 0, 8, 1025),
                &ctx,
                &unit_normal
            )
            .is_ok()
        );
        assert!(
            sample_nuts_dispersed_parallel(&wide, 1.0, nuts(2, 0, 8, 2), &ctx, &unit_normal)
                .is_ok()
        );
        assert!(
            sample_nuts_dispersed_parallel(&[0.0], 1.0, nuts(17, 0, 8, 13), &ctx, &unit_normal)
                .is_ok()
        );
        let ladder: Vec<f64> = (0..17).map(|rung| 0.9_f64.powi(rung)).collect();
        assert!(
            sample_tempered_nuts_dispersed_parallel(
                &[0.0],
                1.0,
                nuts(2, 0, 8, 2),
                &ladder,
                &ctx,
                &unit_normal
            )
            .is_ok()
        );
    }

    /// Work above the HMC work limit is refused before the target is evaluated even once.
    #[test]
    fn work_above_the_context_limit_is_refused_before_sampling() {
        let untouched =
            |_: &[f64]| -> Option<(f64, Vec<f64>)> { unreachable!("sampled before admission") };
        // HMC: 2 chains * 18 transitions * 4 steps * 2 parameters = 288 operations.
        let hmc = GradientHmcOptions {
            chains: 2,
            warmup: 10,
            draws: 8,
            leapfrog_steps: 4,
            ..GradientHmcOptions::default()
        };
        let limited = ExecutionContext::for_tests(1).with_hmc_work_limit(287);
        let refused =
            sample_gradient_hmc_dispersed_parallel(&[0.0, 0.0], 1.0, hmc, &limited, &untouched);
        assert!(matches!(refused, Err(MetropolisError::Resource(_))), "{refused:?}");
        let funded = ExecutionContext::for_tests(1).with_hmc_work_limit(288);
        assert!(
            sample_gradient_hmc_dispersed_parallel(&[0.0, 0.0], 1.0, hmc, &funded, &unit_normal)
                .is_ok()
        );
        // NUTS at depth 3: 2 chains * 18 transitions * 7 steps * 2 parameters = 504 operations.
        let limited = ExecutionContext::for_tests(1).with_hmc_work_limit(503);
        let refused = sample_nuts_dispersed_parallel(
            &[0.0, 0.0],
            1.0,
            nuts(2, 10, 8, 3),
            &limited,
            &untouched,
        );
        assert!(matches!(refused, Err(MetropolisError::Resource(_))), "{refused:?}");
        // Replica exchange charges every rung: 504 * 3 operations.
        let limited = ExecutionContext::for_tests(1).with_hmc_work_limit(1511);
        let refused = sample_tempered_nuts_dispersed_parallel(
            &[0.0, 0.0],
            1.0,
            nuts(2, 10, 8, 3),
            &[1.0, 0.5, 0.25],
            &limited,
            &untouched,
        );
        assert!(matches!(refused, Err(MetropolisError::Resource(_))), "{refused:?}");
    }

    /// Retained draws the memory limit cannot hold are refused before the target is evaluated.
    #[test]
    fn draws_above_the_memory_limit_are_refused_before_sampling() {
        let untouched =
            |_: &[f64]| -> Option<(f64, Vec<f64>)> { unreachable!("sampled before admission") };
        let small = ExecutionContext::for_tests(1).with_memory_limit(Some(4096));
        let refused =
            sample_nuts_dispersed_parallel(&[0.0], 1.0, nuts(2, 0, 1000, 2), &small, &untouched);
        assert!(matches!(refused, Err(MetropolisError::Resource(_))), "{refused:?}");
        let hmc = GradientHmcOptions { chains: 2, warmup: 0, draws: 1000, ..Default::default() };
        let refused = sample_gradient_hmc_dispersed_parallel(&[0.0], 1.0, hmc, &small, &untouched);
        assert!(matches!(refused, Err(MetropolisError::Resource(_))), "{refused:?}");
    }

    /// A cancelled context is reported as cancelled, not as a refusal of the request.
    #[test]
    fn cancellation_is_reported_before_admission() {
        let ctx = ExecutionContext::for_tests(1).with_hmc_work_limit(0);
        ctx.cancellation.cancel();
        let refused =
            sample_nuts_dispersed_parallel(&[0.0], 1.0, nuts(2, 0, 8, 2), &ctx, &unit_normal);
        assert!(matches!(refused, Err(MetropolisError::Cancelled)), "{refused:?}");
    }

    /// The only fixed trajectory bound left is the one a 64-bit state count can represent.
    #[test]
    fn a_trajectory_depth_beyond_the_representable_count_is_invalid() {
        let ctx = ExecutionContext::for_tests(1);
        let refused =
            sample_nuts_dispersed_parallel(&[0.0], 1.0, nuts(2, 0, 8, 63), &ctx, &unit_normal);
        assert!(matches!(refused, Err(MetropolisError::Invalid(_))), "{refused:?}");
    }
}
