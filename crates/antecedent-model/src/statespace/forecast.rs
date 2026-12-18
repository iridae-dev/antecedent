//! The predictive law of linear functionals of the state path: forecasts and nowcasts.
//!
//! The functionals are the rows of an [`AggregateOperator`] evaluated on the latent series
//! over the design's clock (column `series * horizon + period`), for instance a quarterly sum
//! of a monthly latent series. Each functional is carried through the filter as one extra
//! accumulator state, so the joint mean and covariance of any set of functionals given the
//! data is the filtered law of the final period read through the functionals' read vectors:
//! exact, with the cross-period dependence of the state path included. A window that extends
//! beyond the last observation (the current incomplete period) is simply a functional whose
//! later periods are unobserved; the clock must cover the window.
//!
//! The result is a [`ResultLaw`]: a Gaussian law whose normality is the declared model law,
//! and joint draws of it under a draw-index alignment key. Both carry a declaration built
//! from the identities of the model, the design and the data, so a law is never taken for
//! another fitted on different inputs.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::identity::{CanonicalWriter, SemanticDigest};
use antecedent_core::{CausalRng, ExecutionContext, mix64};
use antecedent_kernels::standard_normal;
use antecedent_stats::result_law::{
    AlignmentKey, Basis, ColumnCoordinate, Coordinates, DeclarationError, DrawsLaw, GaussianLaw,
    LawDeclaration, LawEvidence, LawParts, NormalityBasis, ObligationRef, ProviderSource,
    QuantityCoordinates, Reading, Regime, ResultLaw, Subject,
};

use super::budget::{admit, check_cancelled, f64_bytes, forward_work, quote, tape_bytes};
use super::dense::{numerical, psd_factor, shape, symmetrize};
use super::design::{LatentLoading, ObservationDesign, Observations};
use super::filter::{FilterOptions, Forward, ScalarConflict, run_forward};
use super::model::StateSpaceModel;
use super::system::{Scratch, System};
use crate::aggregate::AggregateOperator;
use crate::compose::gaussian_linear::law_error;
use crate::error::ModelError;

const TAG_DECLARATION: &str = "antecedent.model.statespace.predictive.declaration.v1";
const TAG_HORIZON: &str = "antecedent.model.statespace.predictive.horizon.v1";
const TAG_FUNCTIONAL: &str = "antecedent.model.statespace.predictive.functional.v1";
const TAG_RUN: &str = "antecedent.model.statespace.predictive.run.v1";
const TAG_LAYOUT: &str = "antecedent.model.statespace.predictive.layout.v1";

/// What the caller declares about the quantity a predictive law is a law of: the coordinates
/// the evidence assessment keys on (the regime carries the intervention schedule the law is
/// computed under) and the evidence it was assessed with. The model, the design, the data and
/// the functionals are taken from the arguments of the call, not declared here.
#[derive(Clone, Debug, PartialEq)]
pub struct PredictiveScope {
    /// Identity of the population the quantity is about.
    population: SemanticDigest,
    /// The regime the quantity is evaluated in: the observed regime when no intervention is
    /// applied, and a regime with the intervention's schedule otherwise. The law's reading
    /// follows: observational for the observed regime, interventional for a scheduled one.
    regime: Regime,
    /// Identity of the units the functionals are measured in.
    units: SemanticDigest,
    /// Identity of the version of this mechanism (the native provider of the law).
    mechanism_version: SemanticDigest,
    /// Identities of the evidence records the law is assessed with.
    evidence: Vec<SemanticDigest>,
}

impl PredictiveScope {
    /// The scope of a quantity already named by declared-law coordinates: its population,
    /// regime and units are taken as they are; the horizon and the functional of the quantity
    /// are fixed by the call that declares the law, not by the scope.
    #[must_use]
    pub fn from_coordinates(
        coordinates: &QuantityCoordinates,
        mechanism_version: SemanticDigest,
        evidence: Vec<SemanticDigest>,
    ) -> Self {
        Self {
            population: coordinates.population,
            regime: coordinates.regime,
            units: coordinates.units,
            mechanism_version,
            evidence,
        }
    }

    /// Writes the scope into a canonical identity: the population, the regime, the units, the
    /// mechanism version and the evidence set, in that order.
    pub fn write_identity(&self, writer: &mut CanonicalWriter) {
        writer
            .bytes(self.population.as_bytes())
            .bytes(self.regime.identity().as_bytes())
            .bytes(self.units.as_bytes())
            .bytes(self.mechanism_version.as_bytes())
            .digest_set(self.evidence.iter().map(|digest| *digest.as_bytes()).collect());
    }

    /// The declared-law coordinates of the quantity this scope names, at the horizon and
    /// functional the call fixes.
    fn quantity(&self, horizon: SemanticDigest, functional: SemanticDigest) -> QuantityCoordinates {
        QuantityCoordinates {
            population: self.population,
            regime: self.regime,
            horizon,
            functional,
            units: self.units,
        }
    }
}

/// What the forward pass behind a predictive law met in the data.
#[derive(Clone, Debug, Default, PartialEq)]
struct PassSummary {
    log_likelihood: f64,
    n_used: usize,
    n_zero_information: usize,
    n_missing: usize,
    conflicts: Vec<ScalarConflict>,
    filtered_means: Vec<f64>,
}

/// The joint Gaussian predictive law of a set of functionals given the data.
#[derive(Clone, Debug, PartialEq)]
pub struct PredictiveLaw {
    law: GaussianLaw,
    names: Vec<String>,
    declaration: LawDeclaration,
    law_identity: SemanticDigest,
    pass: PassSummary,
}

impl PredictiveLaw {
    /// The log-likelihood of the data by prediction-error decomposition over the scalars
    /// used, as [`super::filter::FilterOutput::log_likelihood`] reports it for the same
    /// model, design and data.
    #[must_use]
    pub fn log_likelihood(&self) -> f64 {
        self.pass.log_likelihood
    }

    /// Observed scalars that entered the likelihood.
    #[must_use]
    pub fn n_used(&self) -> usize {
        self.pass.n_used
    }

    /// Observed scalars skipped because the model already determines them and the observed
    /// value agrees.
    #[must_use]
    pub fn n_zero_information(&self) -> usize {
        self.pass.n_zero_information
    }

    /// Design rows not observed.
    #[must_use]
    pub fn n_missing(&self) -> usize {
        self.pass.n_missing
    }

    /// Observed scalars the model determines and the observed value contradicts.
    #[must_use]
    pub fn n_inconsistent(&self) -> usize {
        self.pass.conflicts.len()
    }

    /// The contradicted scalars with their residuals, in processing order.
    #[must_use]
    pub fn inconsistent_scalars(&self) -> &[ScalarConflict] {
        &self.pass.conflicts
    }

    /// Filtered base-state means `E[alpha_t | y_{<=t}]`, `horizon x state_dim` row-major;
    /// empty when the options passed to [`predictive_law`] kept no moments.
    #[must_use]
    pub fn filtered_means(&self) -> &[f64] {
        &self.pass.filtered_means
    }

    /// Number of functionals.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.law.dimension()
    }

    /// The predictive means.
    #[must_use]
    pub fn mean(&self) -> &[f64] {
        self.law.mean()
    }

    /// The predictive covariance, `dim x dim` row-major.
    #[must_use]
    pub fn covariance(&self) -> &[f64] {
        self.law.covariance()
    }

    /// The names of the functionals (the operator row names), in order.
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// The law as a result law: Gaussian, with the declared model law as the basis of its
    /// normality. Its moments and its distribution are the model's, exactly.
    #[must_use]
    pub fn law(&self) -> ResultLaw {
        ResultLaw::Gaussian(self.law.clone())
    }

    /// The Gaussian law itself.
    #[must_use]
    pub const fn gaussian(&self) -> &GaussianLaw {
        &self.law
    }

    /// The declaration of the law: the digests of the model, the design and the data that
    /// produced it, the quantity coordinates (with the regime and its schedule), the reading and
    /// the provider.
    #[must_use]
    pub const fn declaration(&self) -> &LawDeclaration {
        &self.declaration
    }

    /// The identity of the law under its declaration. No draw enters it.
    #[must_use]
    pub const fn law_identity(&self) -> SemanticDigest {
        self.law_identity
    }

    /// Record obligations on the declaration and refresh the law identity.
    ///
    /// The fit digest is unchanged. The publishing operation calls this beside the filter.
    #[must_use]
    pub fn with_obligations(
        mut self,
        obligations: impl IntoIterator<Item = ObligationRef>,
    ) -> Self {
        let mut declaration = self.declaration.clone();
        for obligation in obligations {
            declaration = declaration.with_obligation(obligation);
        }
        self.law_identity = ResultLaw::Gaussian(self.law.clone()).law_identity(&declaration);
        self.declaration = declaration;
        self
    }

    /// `n_draws` joint draws of the functionals, row-major `n_draws x dim`; draw `i` depends
    /// only on `(seed, i)`, so a shorter run is a prefix of a longer one. The draws carry a
    /// draw-index alignment key naming this law and the seed: draws of one law under one seed
    /// are rows of one joint realization, and draws under another seed or law are not.
    ///
    /// # Errors
    /// [`ModelError::Numerical`] when the covariance cannot be factored; admission refusals
    /// when the draws exceed the context's work or memory limits.
    pub fn draws(
        &self,
        n_draws: usize,
        seed: u64,
        ctx: &ExecutionContext,
    ) -> Result<DrawsLaw, ModelError> {
        const LANES: usize = 8;
        let m = self.dim();
        let cells = (n_draws as u128).saturating_mul(m as u128);
        let work = cells.saturating_mul(m as u128).saturating_add(cells);
        let _lease = admit(ctx, work, f64_bytes(cells))?;
        let l = psd_factor(self.covariance(), m)
            .ok_or_else(|| numerical("predictive covariance cannot be factored".into()))?;
        let mean = self.mean();
        // Each lane owns its original stream. Vectorize across independent
        // draws, never across the ordered terms of a single triangular dot.
        let mixed = mix64(seed);
        let stream =
            |draw: usize| CausalRng::from_seed(mix64(mixed ^ (draw as u64).wrapping_add(1)));
        let mut values = Vec::with_capacity(n_draws * m);
        let batches = n_draws / LANES;
        if batches != 0 {
            values.resize(batches * LANES * m, 0.0);
            let generate = |first: usize, z: &mut [[f64; LANES]]| {
                for lane in 0..LANES {
                    let mut rng = stream(first + lane);
                    for row in &mut *z {
                        row[lane] = standard_normal(&mut rng);
                    }
                }
            };
            let common = common_normals(ctx, mixed, m, values.len(), generate)?;
            let fill = |cell_offset: usize, output: &mut [f64]| {
                let mut scratch = if common.is_none() { vec![[0.0; LANES]; m] } else { Vec::new() };
                for (batch, block) in output.chunks_exact_mut(LANES * m).enumerate() {
                    let offset = cell_offset + batch * LANES * m;
                    let z = if let Some(normals) = &common {
                        normals[offset..offset + LANES * m].as_chunks::<LANES>().0
                    } else {
                        generate(offset / m, &mut scratch);
                        scratch.as_slice()
                    };
                    for (i, (&mu, row)) in mean.iter().zip(l.chunks_exact(m)).enumerate() {
                        let mut sums = [mu; LANES];
                        for (&weight, normals) in row[..=i].iter().zip(z) {
                            for lane in 0..LANES {
                                sums[lane] += weight * normals[lane];
                            }
                        }
                        for (lane, sum) in sums.into_iter().enumerate() {
                            block[lane * m + i] = sum;
                        }
                    }
                }
            };
            fill_draw_blocks(ctx, &mut values, LANES * m, fill)?;
        }
        if !n_draws.is_multiple_of(LANES) {
            let mut z = vec![0.0; m];
            for draw in batches * LANES..n_draws {
                let mut rng = stream(draw);
                for slot in &mut z {
                    *slot = standard_normal(&mut rng);
                }
                for i in 0..m {
                    let mut value = mean[i];
                    for j in 0..=i {
                        value += l[i * m + j] * z[j];
                    }
                    values.push(value);
                }
            }
        }
        let mut run = CanonicalWriter::new(TAG_RUN);
        run.bytes(self.law_identity.as_bytes()).word(seed);
        let layout = CanonicalWriter::new(TAG_LAYOUT).finish();
        let alignment = AlignmentKey::DrawIndex {
            run: SemanticDigest::from_bytes(run.finish()),
            chain_layout: SemanticDigest::from_bytes(layout),
        };
        DrawsLaw::new(values, m, None, alignment).map_err(law_error)
    }
}

// Common random numbers are independent of means, covariance and the
// reconciliation declaration. Keep at most one bounded prefix per execution
// context, including its detached workers. Never retain observations, transformed samples or fitted laws.
struct StandardNormals {
    mixed: u64,
    dimension: usize,
    values: std::sync::Arc<Vec<f64>>,
}

#[derive(Default)]
struct StreamCache {
    last: Option<(u64, usize)>,
    normals: Option<StandardNormals>,
}

fn common_normals<const LANES: usize>(
    ctx: &ExecutionContext,
    mixed: u64,
    m: usize,
    cells: usize,
    generate: impl Fn(usize, &mut [[f64; LANES]]) + Sync,
) -> Result<Option<std::sync::Arc<Vec<f64>>>, ModelError> {
    const LIMIT: u64 = 1024 * 1024;
    let cap = ctx.cache_policy.max_bytes.unwrap_or(LIMIT).min(LIMIT);
    if !ctx.cache_policy.enabled
        || cells < 256
        || f64_bytes(cells as u128) > u128::from(cap)
        || ctx.memory_limit_bytes().is_some()
    {
        return Ok(None);
    }
    let Some(cache) = ctx.forecast_workspace::<std::sync::Mutex<StreamCache>>() else {
        return Ok(None);
    };
    let key = (mixed, m);
    {
        let mut state = cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(hit) = state.normals.as_ref().filter(|v| {
            v.mixed == mixed
                && v.dimension == m
                && v.values.len() >= cells
                && f64_bytes(v.values.len() as u128) <= u128::from(cap)
        }) {
            return Ok(Some(hit.values.clone()));
        }
        // A one-off seed does not allocate another sample or evict a reusable stream.
        if state.last.replace(key) != Some(key) {
            return Ok(None);
        }
    }
    // Never hold the cache lock while borrowing workers or observing cancellation.
    let mut values = vec![0.0; cells];
    fill_draw_blocks(ctx, &mut values, LANES * m, |offset, slice| {
        for (i, block) in slice.chunks_exact_mut(LANES * m).enumerate() {
            generate(offset / m + i * LANES, block.as_chunks_mut::<LANES>().0);
        }
    })?;
    let values = std::sync::Arc::new(values);
    let mut state = cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if state.last == Some(key)
        && !state
            .normals
            .as_ref()
            .is_some_and(|v| v.mixed == mixed && v.dimension == m && v.values.len() >= cells)
    {
        state.normals = Some(StandardNormals { mixed, dimension: m, values: values.clone() });
    }
    Ok(Some(values))
}

// Keep at least 4096 scalar normals per task to amortize worker startup.
// The map lends each task a disjoint output range without a second output buffer.
fn fill_draw_blocks(
    ctx: &ExecutionContext,
    values: &mut [f64],
    block_len: usize,
    fill: impl Fn(usize, &mut [f64]) + Sync,
) -> Result<(), ModelError> {
    let blocks = values.len() / block_len;
    let workers = (ctx.parallelism.max_threads.get() as usize).min(blocks).min(values.len() / 4096);
    if workers > 1 {
        let stride = blocks.div_ceil(workers) * block_len;
        // A failed optional scratch reservation leaves the serial path available.
        let extra = (values.len().div_ceil(stride) - 1) * block_len;
        if let Ok(_scratch) = admit(ctx, 0, f64_bytes(extra as u128)) {
            let chunks: Vec<_> = values.chunks_mut(stride).map(std::sync::Mutex::new).collect();
            let result = ctx.map_indexed_with_scratch_if_free(
                chunks.len(),
                || (),
                |i, _, ()| {
                    let mut out =
                        chunks[i].lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    fill(i * stride, &mut out);
                    Ok::<_, std::convert::Infallible>(())
                },
            );
            if result.is_ok() {
                return Ok(());
            }
        }
        if ctx.cancellation.is_cancelled() {
            return Err(ModelError::Cancelled);
        }
    }
    fill(0, values);
    Ok(())
}

/// Terms `(period, state coordinate, weight)` of row `row` of `aggregate` evaluated on the
/// latent series `loading` over a clock of `horizon` periods.
fn functional_terms(
    loading: &LatentLoading,
    aggregate: &AggregateOperator,
    row: usize,
    horizon: usize,
) -> Vec<(usize, usize, f64)> {
    let mut terms = Vec::new();
    for (column, weight) in aggregate.row(row) {
        let (series, period) = (column / horizon, column % horizon);
        for (k, &l) in loading.row(series).iter().enumerate() {
            if l.abs() > 0.0 {
                terms.push((period, k, weight * l));
            }
        }
    }
    terms
}

/// The joint predictive law of the rows of `functionals` given the data, declared under
/// `scope`.
///
/// # Errors
/// [`ModelError::Shape`] for no functionals, an operator whose input count is not
/// `n_series * horizon`, an incomplete row (a window that runs past the clock is not a
/// quantity; extend the clock so the window is complete) or a term outside the states; the
/// resource, cancellation and numerical errors of [`super::filter::filter`].
#[allow(clippy::too_many_lines, reason = "the predictive law is assembled in one pass")]
pub fn predictive_law(
    model: &StateSpaceModel,
    design: &ObservationDesign,
    obs: &Observations,
    loading: &LatentLoading,
    functionals: &AggregateOperator,
    scope: &PredictiveScope,
    options: &FilterOptions,
    ctx: &ExecutionContext,
) -> Result<PredictiveLaw, ModelError> {
    let tol = options.checked_tolerance()?;
    obs.check_against(design)?;
    let horizon = design.horizon();
    let m = functionals.n_rows();
    if m == 0 {
        return Err(shape("predictive law: no functionals declared".into()));
    }
    if horizon == 0 || loading.n_series().checked_mul(horizon) != Some(functionals.n_inputs()) {
        return Err(shape(format!(
            "predictive law: the functionals have {} inputs, not {} latent series over {horizon} \
             periods",
            functionals.n_inputs(),
            loading.n_series()
        )));
    }
    if let Some(name) = functionals.first_incomplete() {
        return Err(shape(format!(
            "predictive law: functional {name} is incomplete (its window runs past the clock)"
        )));
    }
    if !options.stores_moments()
        && is_terminal_state_selection(design, loading, functionals)
        && let Some((mean, cov)) = terminal_state(model, design, ctx)?
    {
        return finish_predictive_law(
            model,
            design,
            obs,
            loading,
            functionals,
            scope,
            mean,
            &cov,
            PassSummary::default(),
        );
    }
    let nb = design.base_dim();
    // The per-functional drive tables (`keep` over the horizon, a `drive` list per period and
    // the terms of the row) are quoted before any is allocated.
    let (m128, horizon128) = (m as u128, horizon as u128);
    let terms128 = (functionals.nnz() as u128).saturating_mul(nb as u128);
    quote(
        ctx,
        terms128.saturating_add(m128.saturating_mul(horizon128)),
        m128.saturating_mul(horizon128)
            .saturating_mul(8 + 24)
            .saturating_add(terms128.saturating_mul(24 + 16)),
    )?;
    let mut extra = Vec::with_capacity(m);
    let mut last_drive: Vec<Vec<(usize, f64)>> = Vec::with_capacity(m);
    for index in 0..m {
        let mut drive: Vec<Vec<(usize, f64)>> = vec![Vec::new(); horizon];
        for (period, coordinate, weight) in functional_terms(loading, functionals, index, horizon) {
            if coordinate >= nb {
                return Err(shape(format!(
                    "functional {index}: term (period {period}, state {coordinate}) is outside \
                     {horizon} periods and {nb} states"
                )));
            }
            match drive[period].iter_mut().find(|entry| entry.0 == coordinate) {
                Some(entry) => entry.1 += weight,
                None => drive[period].push((coordinate, weight)),
            }
        }
        last_drive.push(drive[horizon - 1].clone());
        extra.push((vec![1.0; horizon], drive));
    }
    let (extended, states) = design.with_accumulators(extra);
    let sys = System::new(model, &extended, ctx)?;
    let n = sys.n;
    let work = forward_work(n, sys.r, horizon, extended.n_rows(), extended.loading_nnz());
    let moment_cells = if options.stores_moments() {
        horizon128.saturating_mul(2 * (nb as u128) * (nb as u128 + 1))
    } else {
        0
    };
    let bytes = tape_bytes(n, extended.n_rows())
        .saturating_add(f64_bytes(8 * (n as u128) * (n as u128)))
        .saturating_add(f64_bytes(moment_cells));
    let _lease = admit(ctx, work, bytes)?;

    let mut forward = Forward::new(0, 0, options.stores_moments());
    let mut a = sys.a0.clone();
    let mut p = sys.p0.clone();
    run_forward(&sys, obs, tol, ctx, 0..horizon, &mut a, &mut p, &mut forward)?;

    let reads: Vec<Vec<(usize, f64)>> = (0..m)
        .map(|i| {
            let mut read = vec![(states[i], 1.0)];
            read.extend_from_slice(&last_drive[i]);
            read
        })
        .collect();
    let mean: Vec<f64> =
        (0..m).map(|i| reads[i].iter().map(|&(k, w)| w * a[k]).sum::<f64>()).collect();
    let mut cov = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            let mut sum = 0.0;
            for &(k, wk) in &reads[i] {
                for &(l, wl) in &reads[j] {
                    sum += wk * p[k * n + l] * wl;
                }
            }
            cov[i * m + j] = sum;
        }
    }
    for i in 0..m {
        for j in 0..i {
            let mean_value = 0.5 * (cov[i * m + j] + cov[j * m + i]);
            cov[i * m + j] = mean_value;
            cov[j * m + i] = mean_value;
        }
    }
    let pass = PassSummary {
        log_likelihood: forward.loglik,
        n_used: forward.n_used,
        n_zero_information: forward.n_skipped,
        n_missing: forward.n_missing,
        conflicts: std::mem::take(&mut forward.conflicts),
        filtered_means: forward.moments.take().map(|moments| moments.filt_mean).unwrap_or_default(),
    };
    finish_predictive_law(model, design, obs, loading, functionals, scope, mean, &cov, pass)
}

/// An all-missing forecast of the terminal base state needs no running accumulators.
fn is_terminal_state_selection(
    design: &ObservationDesign,
    loading: &LatentLoading,
    functionals: &AggregateOperator,
) -> bool {
    let n = design.base_dim();
    let horizon = design.horizon();
    design.n_rows() == 0
        && design.augmented_dim() == n
        && loading.n_series() == n
        && loading.n_states() == n
        && functionals.n_rows() == n
        && (0..n).all(|i| {
            loading
                .row(i)
                .iter()
                .enumerate()
                .all(|(j, &weight)| weight.to_bits() == f64::from(i == j).to_bits())
                && functionals
                    .row(i)
                    .map(|(column, value)| (column, value.to_bits()))
                    .eq(std::iter::once((i * horizon + horizon - 1, 1.0_f64.to_bits())))
        })
}

type TerminalState = (Vec<f64>, Vec<f64>);

fn terminal_state(
    model: &StateSpaceModel,
    design: &ObservationDesign,
    ctx: &ExecutionContext,
) -> Result<Option<TerminalState>, ModelError> {
    let sys = System::new(model, design, ctx)?;
    let n = sys.n as u128;
    let bytes = f64_bytes(4 * n * n + 4 * n);
    let work = forward_work(sys.n, sys.r, sys.horizon, 0, 0);
    let _lease = admit(ctx, work, bytes)?;
    let mut scratch = Scratch::new(sys.n);
    let mut mean = sys.a0.clone();
    let mut cov = sys.p0.clone();
    if sys.rqr.iter().any(|value| !value.is_finite()) {
        return Ok(None);
    }
    for t in 0..sys.horizon {
        check_cancelled(ctx)?;
        if t + 1 == sys.horizon {
            break;
        }
        sys.time_update(t, &mut mean, &mut cov, &mut scratch);
        if mean.iter().chain(&cov).any(|value| !value.is_finite()) {
            // The augmented calculation can propagate non-finite arithmetic through
            // zero coefficients. Let it produce its original result or refusal.
            return Ok(None);
        }
        for value in &mut mean {
            *value += 0.0;
        }
    }
    // Preserve the projection from the last read by adding its zero accumulator
    // and symmetrizing the extracted covariance before Gaussian validation.
    for value in mean.iter_mut().chain(&mut cov) {
        *value += 0.0;
    }
    symmetrize(&mut cov, sys.n);
    Ok(Some((mean, cov)))
}

fn finish_predictive_law(
    model: &StateSpaceModel,
    design: &ObservationDesign,
    obs: &Observations,
    loading: &LatentLoading,
    functionals: &AggregateOperator,
    scope: &PredictiveScope,
    mean: Vec<f64>,
    cov: &[f64],
    pass: PassSummary,
) -> Result<PredictiveLaw, ModelError> {
    let law = GaussianLaw::new(mean, cov, NormalityBasis::DeclaredModelLaw).map_err(law_error)?;
    let declaration = declare(model, design, obs, loading, functionals, design.horizon(), scope)
        .map_err(declaration_error)?;
    let law_identity = ResultLaw::Gaussian(law.clone()).law_identity(&declaration);
    Ok(PredictiveLaw { law, names: functionals.names().to_vec(), declaration, law_identity, pass })
}

/// The declaration of a predictive law: the model, the design and the data fix the law, the
/// loading and the operator fix the functional, and the clock fixes the horizon. Premises of
/// the publishing operation are not decided here.
fn declare(
    model: &StateSpaceModel,
    design: &ObservationDesign,
    obs: &Observations,
    loading: &LatentLoading,
    functionals: &AggregateOperator,
    horizon: usize,
    scope: &PredictiveScope,
) -> Result<LawDeclaration, DeclarationError> {
    let mut fit = CanonicalWriter::new(TAG_DECLARATION);
    fit.bytes(model.identity().as_bytes())
        .bytes(design.identity().as_bytes())
        .bytes(obs.identity().as_bytes());
    let mut clock = CanonicalWriter::new(TAG_HORIZON);
    clock.word(horizon as u64);
    let mut functional = CanonicalWriter::new(TAG_FUNCTIONAL);
    functional.bytes(functionals.identity().as_bytes()).bytes(loading.identity().as_bytes());
    let quantity = scope.quantity(
        SemanticDigest::from_bytes(clock.finish()),
        SemanticDigest::from_bytes(functional.finish()),
    );
    let reading =
        if scope.regime.is_observed() { Reading::Observational } else { Reading::Interventional };
    LawDeclaration::new(LawParts {
        declaration: SemanticDigest::from_bytes(fit.finish()),
        coordinates: Coordinates::uniform(ColumnCoordinate::new(quantity)),
        provider: model.identity(),
        source: ProviderSource::Native { mechanism_version: scope.mechanism_version },
        reading,
        subject: Subject::Outcome,
        basis: Basis::Predictive,
        evidence: LawEvidence::declared(scope.evidence.clone()),
    })
}

#[allow(clippy::needless_pass_by_value, reason = "map_err passes the declaration refusal by value")]
fn declaration_error(error: DeclarationError) -> ModelError {
    ModelError::Shape { message: error.to_string() }
}

#[cfg(test)]
mod stream_tests {
    use super::*;
    use antecedent_core::CachePolicy;

    #[test]
    fn retained_stream_follows_its_owner_across_workers_only() {
        let owner = ExecutionContext::production(7, 1);
        let sample = |ctx: &ExecutionContext, seed, cells| {
            common_normals::<8>(ctx, seed, 2, cells, |first, out| {
                out[0].fill(first as f64);
            })
            .unwrap()
        };
        assert!(sample(&owner, 7, 512).is_none());
        let retained = sample(&owner, 7, 512).unwrap();
        let mut worker = ExecutionContext::production(9, 1);
        assert!(sample(&worker, 7, 256).is_none());
        worker.inherit_cache(&owner);
        let prefix = std::thread::spawn(move || {
            common_normals::<8>(&worker, 7, 2, 256, |_, _| panic!("regenerated")).unwrap().unwrap()
        })
        .join()
        .unwrap();
        assert!(std::sync::Arc::ptr_eq(&retained, &prefix));
        assert!(sample(&owner, 8, 512).is_none());
        let mut limited = owner.clone();
        limited.cache_policy = CachePolicy::disabled();
        assert!(sample(&limited, 7, 512).is_none());
        limited.cache_policy = CachePolicy::enabled(Some(128));
        assert!(sample(&limited, 7, 512).is_none());
        assert!(sample(&owner.clone().with_memory_limit(Some(65536)), 7, 512).is_none());
    }
}
