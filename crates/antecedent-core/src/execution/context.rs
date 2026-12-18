//! Execution context: the context type and its policy-carrying constructors.
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::admission::{
    AdmissionError, AdmissionLease, AdmissionPool, AdmissionRequest, AdmissionWait, admit,
};
use super::budget::{
    AdaptiveBootstrapBudget, AdaptiveDrawBudget, CachePolicy, Determinism, DeviceAccess,
    KernelPolicy, NonZeroThreadCount, Parallelism, default_user_threads,
};
use super::cancel::{CancellationToken, ProgressSink};
use super::rng::RngFactory;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Finite logical-work ceiling for a complete-design Fisher randomization test.
///
/// Row visits include the observed allocation and every exhaustive or sampled
/// allocation. Exceeding this limit refuses the test without reducing its draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RandomizationTestLimits {
    /// Maximum number of outcome-row visits for one randomization test.
    pub max_row_visits: u64,
}

impl Default for RandomizationTestLimits {
    fn default() -> Self {
        Self { max_row_visits: 1_000_000_000 }
    }
}

type ForecastWorkspace =
    dyn std::any::Any + Send + Sync + std::panic::RefUnwindSafe + std::panic::UnwindSafe;

/// Full execution context passed into algorithms.
#[derive(Clone)]
pub struct ExecutionContext {
    /// Parallelism budget.
    pub parallelism: Parallelism,
    /// Outer parallelism retained only for work that explicitly borrows spare map workers.
    pub(super) map_parallelism: Option<Parallelism>,
    /// Determinism policy.
    pub determinism: Determinism,
    /// RNG factory (no global RNG).
    pub rng: RngFactory,
    /// Cancellation token.
    pub cancellation: CancellationToken,
    /// Admission pool later acquires decrement. Clones share this handle until
    /// [`Self::with_admission`] replaces it on that one context.
    pub admission: AdmissionPool,
    /// Optional progress sink.
    pub progress: Option<Arc<dyn ProgressSink>>,
    /// Kernel selection policy.
    pub kernel_policy: KernelPolicy,
    /// Cache policy.
    pub cache_policy: CachePolicy,
    // The generator lives downstream of core. Its private type prevents a
    // different generator or an application from supplying its cached draws.
    forecast_stream: Arc<std::sync::OnceLock<Box<ForecastWorkspace>>>,
    /// Opt-in bootstrap early-stop (estimate SE path); disabled by every constructor.
    pub adaptive_bootstrap: AdaptiveBootstrapBudget,
    /// Opt-in Bayesian draw early-stop (Laplace redraws); disabled by every constructor.
    pub adaptive_draws: AdaptiveDrawBudget,
    /// Identity of the lowered program whose dispatch this context runs inside.
    /// Clones carry it into workers. Private, so a context cannot be rebuilt field
    /// by field outside this crate and silently lose it.
    pub(super) lowered_scope: Option<crate::identity::SemanticDigest>,
    /// Bootstrap replicates a multiple-imputation run asks of an estimator that publishes no
    /// analytic variance, inside each completed table. Private, set by
    /// [`Self::with_imputation_bootstrap`]; every constructor leaves it unset.
    pub(super) imputation_bootstrap: Option<u32>,
    /// Whether the consumer of this run reads only its point estimate (a refuter's refit): a
    /// Frequentist resampling interval is then skipped. Private, set by
    /// [`Self::with_point_only`]; every constructor leaves it unset.
    pub(super) point_only: bool,
    /// Whether fits on this context may use an accelerator device; see
    /// [`Self::with_device_access`]. Every constructor leaves it at `Auto`.
    pub(super) device_access: DeviceAccess,
    /// Most observed treatment ranges a pulse's active level may lie beyond the observed
    /// treatment interval. Private, set by [`Self::with_pulse_extrapolation_ranges`]; every
    /// constructor leaves it unset, which reads as [`Self::DEFAULT_PULSE_EXTRAPOLATION_RANGES`].
    pub(super) pulse_extrapolation_ranges: Option<f64>,
    /// Explicit logical-operation ceiling for an exposure-probability procedure.
    pub(super) exposure_probability_work_limit: Option<u64>,
    pub(super) hmc_work_limit: Option<u64>,
    /// Explicit logical-operation ceiling for a composition route.
    pub(super) composition_work_limit: Option<u64>,
    /// Explicit rows a composed model's Monte Carlo interval draws under each arm.
    pub(super) composition_interval_draws: Option<usize>,
    pub(super) fit_work_limit: Option<u64>,
    /// Explicit ceiling on the logical operations of an exact cubic-cost solve that has an
    /// approximate counterpart.
    pub(super) exact_fit_work_limit: Option<u64>,
    /// Explicit ceiling on the recursive calls of one general-ID identification.
    pub(super) id_work_limit: Option<u64>,
    /// Explicit most event slots (paths times events per path) one event-process draw retains.
    pub(super) event_draw_limit: Option<u64>,
    /// Explicit largest outcome space the exact value-of-information enumeration covers.
    pub(super) evsi_exact_compositions: Option<u64>,
    /// Explicit Monte Carlo draws of a value-of-information estimate beyond that enumeration.
    pub(super) evsi_monte_carlo_draws: Option<usize>,
    pub(super) temporal_materialization_limits: Option<crate::TemporalMaterializationLimits>,
    pub(super) randomization_test_limits: Option<RandomizationTestLimits>,
    /// What a development build ran although a route was `not_supported`. Shared by every
    /// clone of this context; always empty in a release build.
    pub(super) would_refuse: Arc<Mutex<Vec<crate::support_gate::WouldRefuse>>>,
}

impl ExecutionContext {
    /// Carry the cache owner and its policy together into a detached execution.
    /// Admission, cancellation, progress and RNG state stay with the receiving context.
    #[doc(hidden)]
    pub fn inherit_cache(&mut self, owner: &Self) {
        self.cache_policy = owner.cache_policy;
        self.forecast_stream = Arc::clone(&owner.forecast_stream);
    }

    /// One lazily initialized forecast workspace per execution family. A
    /// different workspace type must fall back to uncached generation.
    #[doc(hidden)]
    #[must_use]
    pub fn forecast_workspace<
        T: Default + Send + Sync + std::panic::RefUnwindSafe + std::panic::UnwindSafe + 'static,
    >(
        &self,
    ) -> Option<&T> {
        let workspace: &dyn std::any::Any =
            self.forecast_stream.get_or_init(|| Box::<T>::default()).as_ref();
        workspace.downcast_ref()
    }

    /// Entries a development build recorded for `not_supported` routes it ran anyway, in
    /// order. Shared by every clone of this context. Always empty in a release build.
    #[must_use]
    pub fn would_refuse(&self) -> Vec<crate::support_gate::WouldRefuse> {
        self.would_refuse
            .lock()
            .map_or_else(|poisoned| poisoned.into_inner().clone(), |g| g.clone())
    }

    /// Append `entry` to the shared log (development builds only call this).
    #[doc(hidden)]
    pub fn record_would_refuse(&self, entry: crate::support_gate::WouldRefuse) {
        let mut log = self.would_refuse.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if !log.contains(&entry) {
            log.push(entry);
        }
    }

    /// Set the finite row-visit ceiling for a Fisher randomization test.
    #[must_use]
    pub fn with_randomization_test_limits(&self, limits: RandomizationTestLimits) -> Self {
        let mut scoped = self.clone();
        scoped.randomization_test_limits = Some(limits);
        scoped
    }

    /// Caller-selected Fisher work ceiling, or its finite default.
    #[must_use]
    pub fn randomization_test_limits(&self) -> RandomizationTestLimits {
        self.randomization_test_limits.unwrap_or_default()
    }

    /// Set finite logical ceilings for temporal materialization.
    #[must_use]
    pub fn with_temporal_materialization_limits(
        &self,
        limits: crate::TemporalMaterializationLimits,
    ) -> Self {
        let mut scoped = self.clone();
        scoped.temporal_materialization_limits = Some(limits);
        scoped
    }

    /// Caller-selected temporal limits, or finite defaults.
    #[must_use]
    pub fn temporal_materialization_limits(&self) -> crate::TemporalMaterializationLimits {
        self.temporal_materialization_limits.unwrap_or_default()
    }

    /// This context inside the dispatch of the lowered program `program`.
    ///
    /// Compile, prepare and one-shot run refuse a context that carries this scope:
    /// work inside a lowered dispatch must execute its retained program and must not
    /// build and run another public study.
    #[doc(hidden)]
    #[must_use]
    pub fn enter_lowered_dispatch(&self, program: crate::identity::SemanticDigest) -> Self {
        let mut scoped = self.clone();
        scoped.lowered_scope = Some(program);
        scoped
    }

    /// This context asking an estimator with no analytic variance for `replicates` bootstrap
    /// replicates inside each completed table of a multiple-imputation run; `0` clears it.
    #[must_use]
    pub fn with_imputation_bootstrap(&self, replicates: u32) -> Self {
        let mut scoped = self.clone();
        scoped.imputation_bootstrap = (replicates > 0).then_some(replicates);
        scoped
    }

    /// This context with accelerator use set. [`DeviceAccess::CpuOnly`] keeps every fit on
    /// the host CPU.
    #[must_use]
    pub fn with_device_access(&self, access: DeviceAccess) -> Self {
        let mut scoped = self.clone();
        scoped.device_access = access;
        scoped
    }

    /// Whether fits on this context may use an accelerator device.
    #[must_use]
    pub const fn device_access(&self) -> DeviceAccess {
        self.device_access
    }

    /// This context running a refit whose consumer reads only the point estimate.
    ///
    /// Frequentist resampling intervals (bootstraps of the estimate's own uncertainty) are
    /// skipped under it; the point, which never reads the interval's random draws, is
    /// bit-identical to the point of the same run with the interval. Posterior draws are not an
    /// interval in this sense: a Bayesian point is the posterior mean and keeps its draws.
    #[must_use]
    pub fn with_point_only(&self) -> Self {
        let mut scoped = self.clone();
        scoped.point_only = true;
        scoped
    }

    /// Whether this context runs a refit that reads only the point estimate (see
    /// [`Self::with_point_only`]).
    #[must_use]
    pub const fn point_only(&self) -> bool {
        self.point_only
    }

    /// Default exposure-probability logical-operation ceiling, shared with bounded
    /// procedure simulation. It bounds total work, not the requested draw count.
    pub const DEFAULT_EXPOSURE_PROBABILITY_WORK_LIMIT: u64 = 4_000_000_000;

    /// Set the total exposure-probability work ceiling for an execution.
    /// A larger value explicitly authorizes more work without changing draws.
    #[must_use]
    pub fn with_exposure_probability_work_limit(&self, limit: u64) -> Self {
        let mut scoped = self.clone();
        scoped.exposure_probability_work_limit = Some(limit);
        scoped
    }

    /// The caller's ceiling, or the default when unspecified.
    #[must_use]
    pub fn exposure_probability_work_limit(&self) -> u64 {
        self.exposure_probability_work_limit
            .unwrap_or(Self::DEFAULT_EXPOSURE_PROBABILITY_WORK_LIMIT)
    }

    /// Default HMC logical-operation ceiling.
    pub const DEFAULT_HMC_WORK_LIMIT: u64 = 4_000_000_000;

    /// Set the total HMC work ceiling without changing the sampling schedule.
    #[must_use]
    pub fn with_hmc_work_limit(&self, limit: u64) -> Self {
        let mut scoped = self.clone();
        scoped.hmc_work_limit = Some(limit);
        scoped
    }

    /// HMC work ceiling for this execution.
    #[must_use]
    pub fn hmc_work_limit(&self) -> u64 {
        self.hmc_work_limit.unwrap_or(Self::DEFAULT_HMC_WORK_LIMIT)
    }

    /// Default ceiling on the logical operations one composition route (an exact enumeration,
    /// resampling or reweighting over caller-declared rows, cells, draws or neighbours) may
    /// charge before it refuses. It bounds total work, not any one declared count.
    pub const DEFAULT_COMPOSITION_WORK_LIMIT: u64 = 4_000_000_000;

    /// Set the total composition-route work ceiling for an execution. A larger value
    /// explicitly authorizes more work without changing any declared count.
    #[must_use]
    pub fn with_composition_work_limit(&self, limit: u64) -> Self {
        let mut scoped = self.clone();
        scoped.composition_work_limit = Some(limit);
        scoped
    }

    /// Composition-route work ceiling for this execution.
    #[must_use]
    pub fn composition_work_limit(&self) -> u64 {
        self.composition_work_limit.unwrap_or(Self::DEFAULT_COMPOSITION_WORK_LIMIT)
    }

    /// Default number of rows a Monte Carlo interval of a composed model draws under each arm of
    /// its contrast.
    pub const DEFAULT_COMPOSITION_INTERVAL_DRAWS: usize = 20_000;

    /// This context with `draws` rows drawn under each arm of a composed model's Monte Carlo
    /// interval. The interval reports the standard error of its estimate, which falls with the
    /// square root of the draws. At least two draws are used; the work the draws cost is still
    /// admitted against [`Self::composition_work_limit`].
    #[must_use]
    pub fn with_composition_interval_draws(&self, draws: usize) -> Self {
        let mut scoped = self.clone();
        scoped.composition_interval_draws = Some(draws.max(2));
        scoped
    }

    /// Rows a composed model's Monte Carlo interval draws under each arm in this execution.
    #[must_use]
    pub fn composition_interval_draws(&self) -> usize {
        self.composition_interval_draws.unwrap_or(Self::DEFAULT_COMPOSITION_INTERVAL_DRAWS)
    }

    /// Default ceiling on the logical operations of one model fit or design solve over
    /// caller-supplied rows, observations and parameters (measurement-error corrections,
    /// trajectory likelihood fits). Sized to cover the largest designs the former fixed
    /// row, observation, parameter and dimension caps admitted.
    pub const DEFAULT_FIT_WORK_LIMIT: u64 = 1 << 48;

    /// Set the fit and design-solve work ceiling for an execution. A larger value
    /// explicitly authorizes more work without changing any declared count. It does not by
    /// itself keep a Gaussian-process fit exact above about 1 000 rows: the exact route also
    /// has its own ceiling, [`Self::with_exact_fit_work_limit`], below which the exact solve
    /// runs and above which the inducing-point route is used.
    #[must_use]
    pub fn with_fit_work_limit(&self, limit: u64) -> Self {
        let mut scoped = self.clone();
        scoped.fit_work_limit = Some(limit);
        scoped
    }

    /// Fit and design-solve work ceiling for this execution.
    #[must_use]
    pub fn fit_work_limit(&self) -> u64 {
        self.fit_work_limit.unwrap_or(Self::DEFAULT_FIT_WORK_LIMIT)
    }

    /// Default ceiling on the logical operations of an exact cubic-cost solve that has an
    /// approximate counterpart (the exact Gaussian-process grid search against its
    /// inducing-point fit). The exact route is refit on every scoring fold, so the default keeps
    /// it to the cost of a 1 000-row fit (`25 * 1000^3 / 3`); raise it to fit larger samples
    /// exactly.
    pub const DEFAULT_EXACT_FIT_WORK_LIMIT: u64 = 8_333_333_334;

    /// Set the exact-solve work ceiling for an execution. A fit above it uses its approximate
    /// route and says so (the statement names `exact_fit_work_limit`); a larger value keeps
    /// larger fits exact, within the fit work limit. This is a separate knob from
    /// [`Self::with_fit_work_limit`] because the inducing-point route is preferred above it:
    /// raise both to fit a larger sample exactly.
    #[must_use]
    pub fn with_exact_fit_work_limit(&self, limit: u64) -> Self {
        let mut scoped = self.clone();
        scoped.exact_fit_work_limit = Some(limit);
        scoped
    }

    /// Exact-solve work ceiling for this execution.
    #[must_use]
    pub fn exact_fit_work_limit(&self) -> u64 {
        self.exact_fit_work_limit.unwrap_or(Self::DEFAULT_EXACT_FIT_WORK_LIMIT)
    }

    /// Default ceiling on the recursive calls (memo hits included) of one general-ID
    /// identification call.
    pub const DEFAULT_ID_WORK_LIMIT: u64 = 1 << 20;

    /// This context with the general-ID recursion ceiling set to `limit` calls. A larger
    /// value explicitly authorizes more recursion than the default.
    #[must_use]
    pub fn with_id_work_limit(&self, limit: u64) -> Self {
        let mut scoped = self.clone();
        scoped.id_work_limit = Some(limit);
        scoped
    }

    /// General-ID recursion ceiling for this execution.
    #[must_use]
    pub fn id_work_limit(&self) -> u64 {
        self.id_work_limit.unwrap_or(Self::DEFAULT_ID_WORK_LIMIT)
    }

    /// Default most event slots one event-process draw retains: the paths it draws times the
    /// most events each path may hold. Sized to cover every draw the former fixed path and
    /// per-path event maxima admitted at their joint ceiling.
    pub const DEFAULT_EVENT_DRAW_LIMIT: u64 = 2_000_000;

    /// This context with the event-process draw ceiling set to `slots` event slots. A larger
    /// value authorizes a larger draw, within the memory limit, which still leases the paths
    /// the draw retains.
    #[must_use]
    pub fn with_event_draw_limit(&self, slots: u64) -> Self {
        let mut scoped = self.clone();
        scoped.event_draw_limit = Some(slots);
        scoped
    }

    /// Event slots (paths times events per path) one event-process draw may retain in this
    /// execution.
    #[must_use]
    pub fn event_draw_limit(&self) -> u64 {
        self.event_draw_limit.unwrap_or(Self::DEFAULT_EVENT_DRAW_LIMIT)
    }

    /// Default largest outcome space (multinomial compositions of a study) the exact
    /// value-of-information enumeration covers before it estimates by Monte Carlo.
    pub const DEFAULT_EVSI_EXACT_COMPOSITIONS: u64 = 250_000;

    /// This context with the exact value-of-information enumeration extended or shortened to
    /// `compositions` outcomes. A study with more compositions is estimated by Monte Carlo and
    /// reports its standard error; raising it keeps larger studies exact at the cost of
    /// enumerating them.
    #[must_use]
    pub fn with_evsi_exact_compositions(&self, compositions: u64) -> Self {
        let mut scoped = self.clone();
        scoped.evsi_exact_compositions = Some(compositions);
        scoped
    }

    /// Largest outcome space the exact value-of-information enumeration covers in this execution.
    #[must_use]
    pub fn evsi_exact_compositions(&self) -> u64 {
        self.evsi_exact_compositions.unwrap_or(Self::DEFAULT_EVSI_EXACT_COMPOSITIONS)
    }

    /// Default Monte Carlo draws of a value-of-information estimate.
    pub const DEFAULT_EVSI_MONTE_CARLO_DRAWS: usize = 20_000;

    /// This context with `draws` Monte Carlo draws for a value-of-information estimate whose
    /// study exceeds the exact enumeration. The estimate reports its standard error, which
    /// falls with the square root of the draws. At least two draws are used.
    #[must_use]
    pub fn with_evsi_monte_carlo_draws(&self, draws: usize) -> Self {
        let mut scoped = self.clone();
        scoped.evsi_monte_carlo_draws = Some(draws.max(2));
        scoped
    }

    /// Monte Carlo draws of a value-of-information estimate in this execution.
    #[must_use]
    pub fn evsi_monte_carlo_draws(&self) -> usize {
        self.evsi_monte_carlo_draws.unwrap_or(Self::DEFAULT_EVSI_MONTE_CARLO_DRAWS)
    }

    /// The pulse extrapolation bound a context carries unless one is set: the active level of a
    /// pulse may lie at most this many observed treatment ranges beyond the observed interval.
    pub const DEFAULT_PULSE_EXTRAPOLATION_RANGES: f64 = 10.0;

    /// This context bounding how far beyond the observed treatment interval a pulse's active
    /// level may lie, in observed treatment ranges (`max - min`); a level further out is refused
    /// rather than reached by linear extrapolation of the fitted dose response.
    ///
    /// `None` when `ranges` is negative or not finite.
    #[must_use]
    pub fn with_pulse_extrapolation_ranges(&self, ranges: f64) -> Option<Self> {
        if !(ranges.is_finite() && ranges >= 0.0) {
            return None;
        }
        let mut scoped = self.clone();
        scoped.pulse_extrapolation_ranges = Some(ranges);
        Some(scoped)
    }

    /// The pulse extrapolation bound in observed treatment ranges: the declared one, else
    /// [`Self::DEFAULT_PULSE_EXTRAPOLATION_RANGES`].
    #[must_use]
    pub fn pulse_extrapolation_ranges(&self) -> f64 {
        self.pulse_extrapolation_ranges.unwrap_or(Self::DEFAULT_PULSE_EXTRAPOLATION_RANGES)
    }

    /// The bootstrap replicates a multiple-imputation run asked for, if it did.
    #[must_use]
    pub const fn imputation_bootstrap(&self) -> Option<u32> {
        self.imputation_bootstrap
    }

    /// The lowered program whose dispatch this context runs inside, if any.
    #[must_use]
    pub const fn lowered_dispatch(&self) -> Option<crate::identity::SemanticDigest> {
        self.lowered_scope
    }

    /// Construct a serial, strict, scalar-friendly context for tests.
    ///
    /// # Examples
    ///
    /// ```
    /// use antecedent_core::ExecutionContext;
    ///
    /// let ctx = ExecutionContext::for_tests(42);
    /// assert!(!ctx.cancellation.is_cancelled());
    /// ```
    #[must_use]
    pub fn for_tests(seed: u64) -> Self {
        Self {
            parallelism: Parallelism::serial(),
            map_parallelism: None,
            determinism: Determinism::Strict,
            rng: RngFactory::from_seed(seed),
            admission: AdmissionPool::fixed(1, u64::MAX),
            cancellation: CancellationToken::new(),
            progress: None,
            kernel_policy: KernelPolicy::scalar_only(),
            cache_policy: CachePolicy::disabled(),
            // Exact-N pins in unit tests; enable explicitly for adaptive MC tests.
            adaptive_bootstrap: AdaptiveBootstrapBudget::disabled(),
            adaptive_draws: AdaptiveDrawBudget::disabled(),
            lowered_scope: None,
            imputation_bootstrap: None,
            point_only: false,
            device_access: DeviceAccess::Auto,
            pulse_extrapolation_ranges: None,
            exposure_probability_work_limit: None,
            hmc_work_limit: None,
            composition_work_limit: None,
            composition_interval_draws: None,
            fit_work_limit: None,
            exact_fit_work_limit: None,
            id_work_limit: None,
            event_draw_limit: None,
            evsi_exact_compositions: None,
            evsi_monte_carlo_draws: None,
            temporal_materialization_limits: None,
            randomization_test_limits: None,
            forecast_stream: Arc::default(),
            would_refuse: Arc::default(),
        }
    }

    /// Production context at [`default_user_threads`].
    #[must_use]
    pub fn production_default(seed: u64) -> Self {
        Self::production(seed, default_user_threads())
    }

    /// Clone with [`Parallelism::serial`]. Use for inner work when an outer
    /// map already saturates [`Self::parallelism`].
    #[must_use]
    pub fn serial_inner(&self) -> Self {
        let mut inner = self.clone();
        inner.parallelism = Parallelism::serial();
        inner.map_parallelism = None;
        inner
    }

    pub(super) fn map_inner(&self) -> Self {
        let mut inner = self.serial_inner();
        inner.map_parallelism = Some(self.map_parallelism.unwrap_or(self.parallelism));
        inner
    }

    /// Production context: optimized kernels allowed, cache enabled, bounded threads.
    ///
    /// The memory pool is unbounded and there is no wall clock: the host owns the
    /// machine's budget and sets it with [`Self::with_admission`]. Every kernel's work
    /// cap still applies, so this context is never unbounded in work (see the admission
    /// contract in `docs/guides/build/embedding.md`).
    ///
    /// Monte Carlo effort is evaluated in full: the requested bootstrap replicates and
    /// posterior draws are the procedure whose calibration is measured, so no early-stop
    /// budget is enabled. Opt in by setting [`Self::adaptive_bootstrap`] /
    /// [`Self::adaptive_draws`] explicitly.
    #[must_use]
    pub fn production(seed: u64, max_threads: u32) -> Self {
        let threads =
            NonZeroThreadCount::new(max_threads.max(1)).unwrap_or(NonZeroThreadCount::MIN);
        Self {
            parallelism: Parallelism::bounded(threads),
            map_parallelism: None,
            determinism: Determinism::Strict,
            rng: RngFactory::from_seed(seed),
            admission: AdmissionPool::fixed(threads.get(), u64::MAX),
            cancellation: CancellationToken::new(),
            progress: None,
            kernel_policy: KernelPolicy::production_policy(),
            cache_policy: CachePolicy::enabled(None),
            adaptive_bootstrap: AdaptiveBootstrapBudget::disabled(),
            adaptive_draws: AdaptiveDrawBudget::disabled(),
            lowered_scope: None,
            imputation_bootstrap: None,
            point_only: false,
            device_access: DeviceAccess::Auto,
            pulse_extrapolation_ranges: None,
            exposure_probability_work_limit: None,
            hmc_work_limit: None,
            composition_work_limit: None,
            composition_interval_draws: None,
            fit_work_limit: None,
            exact_fit_work_limit: None,
            id_work_limit: None,
            event_draw_limit: None,
            evsi_exact_compositions: None,
            evsi_monte_carlo_draws: None,
            temporal_materialization_limits: None,
            randomization_test_limits: None,
            forecast_stream: Arc::default(),
            would_refuse: Arc::default(),
        }
    }

    /// Install `pool` on this context.
    ///
    /// Later acquires, including [`Self::map_indexed`], decrement `pool`. A clone taken
    /// before this call keeps the pool it already held. The pool's byte capacity becomes
    /// this context's planner limit ([`Self::memory_limit_bytes`]).
    #[must_use]
    pub fn with_admission(mut self, pool: AdmissionPool) -> Self {
        self.admission = pool;
        self
    }

    /// Planner byte limit: the byte capacity of [`Self::admission`], or `None` when that
    /// capacity is `u64::MAX` (unlimited).
    ///
    /// This is the pool's capacity, not what is free. Planners refuse or stream work
    /// whose bytes exceed it, and the same pool refuses a lease that would exceed it.
    #[must_use]
    pub fn memory_limit_bytes(&self) -> Option<u64> {
        let capacity = self.admission.byte_budget();
        (capacity != u64::MAX).then_some(capacity)
    }

    /// Replace this context's pool with a fresh one of the same thread budget and a byte
    /// capacity of `limit` (`None` is unlimited). The limit is per context: N concurrent
    /// contexts each get `limit` (see [`Self::with_shared_memory_limit`] for one process-wide
    /// budget). Clones taken earlier keep their pool. A
    /// limit the pool already has leaves the pool, and everything sharing it, in place.
    #[must_use]
    pub fn with_memory_limit(mut self, limit: Option<u64>) -> Self {
        self.set_memory_limit(limit);
        self
    }

    /// In-place form of [`Self::with_memory_limit`].
    pub fn set_memory_limit(&mut self, limit: Option<u64>) {
        if self.memory_limit_bytes() == limit {
            // Already the capacity: keep the pool, and the leases and clones sharing it.
            return;
        }
        self.admission =
            AdmissionPool::fixed(self.admission.thread_budget(), limit.unwrap_or(u64::MAX));
    }

    /// Like [`Self::with_memory_limit`], but the pool is the process-wide one for this thread
    /// budget and `limit`: every context built with the same limit shares one byte budget, so
    /// the limit bounds the process, not each request. `None` is unlimited and behaves as
    /// [`Self::with_memory_limit`].
    #[must_use]
    pub fn with_shared_memory_limit(mut self, limit: Option<u64>) -> Self {
        self.set_shared_memory_limit(limit);
        self
    }

    /// In-place form of [`Self::with_shared_memory_limit`].
    pub fn set_shared_memory_limit(&mut self, limit: Option<u64>) {
        match limit {
            Some(bytes) => {
                self.admission =
                    AdmissionPool::process_shared(self.admission.thread_budget(), bytes);
            }
            None => self.set_memory_limit(None),
        }
    }

    /// The pool later acquires decrement.
    #[must_use]
    pub fn admission(&self) -> AdmissionPool {
        self.admission.clone()
    }

    /// Take a root lease from [`Self::admission`], decrementing that pool.
    ///
    /// # Errors
    ///
    /// [`AdmissionError::ExceedsRemainder`] when the pool's remainder is short.
    /// That refusal charges nothing.
    /// [`AdmissionError::Cancelled`] when this context is already cancelled.
    /// [`AdmissionError::Overflow`] when the lease id does not fit in `u64`.
    ///
    /// # Examples
    ///
    /// ```
    /// use antecedent_core::execution::AdmissionPool;
    /// use antecedent_core::ExecutionContext;
    ///
    /// let shared = AdmissionPool::fixed(4, 1_000);
    /// let study = ExecutionContext::for_tests(1).with_admission(shared.clone());
    /// let lease = study.acquire_admission(3, 250).unwrap();
    /// assert_eq!(shared.available().threads(), 1);
    /// assert_eq!(shared.available().bytes(), 750);
    /// assert_eq!(lease.release().threads(), 3);
    /// assert_eq!(shared.available().threads(), 4);
    /// ```
    pub fn acquire_admission(
        &self,
        threads: u32,
        bytes: u64,
    ) -> Result<AdmissionLease, AdmissionError> {
        self.acquire_request(AdmissionRequest::new(threads, bytes), None)
    }

    /// Admit a synchronous numerical kernel that runs entirely on the calling thread.
    ///
    /// Inside an admitted map worker from this pool, the kernel uses that worker's
    /// CPU slot; otherwise it reserves one CPU slot. In either case, `bytes` are
    /// separately admitted and cancellation is checked. The returned lease must be
    /// held for the kernel's duration. It does not authorize spawning another thread;
    /// code that starts workers must admit those workers explicitly.
    ///
    /// # Errors
    ///
    /// Returns the same admission and cancellation errors as [`Self::acquire_admission`].
    pub fn acquire_serial_numerical_admission(
        &self,
        bytes: u64,
    ) -> Result<AdmissionLease, AdmissionError> {
        let has_worker = crate::numerical_admission::worker()
            .is_some_and(|worker| worker.belongs_to(&self.admission));
        self.acquire_admission(u32::from(!has_worker), bytes)
    }

    /// Wait up to `bound` for a root lease. Cancellation ends the wait with no hold.
    ///
    /// # Errors
    ///
    /// [`AdmissionError::WaitBoundExceeded`] when `bound` elapses first.
    /// [`AdmissionError::Cancelled`] when this context is cancelled. The other
    /// errors match [`Self::acquire_admission`].
    pub fn acquire_admission_bounded(
        &self,
        threads: u32,
        bytes: u64,
        bound: Duration,
    ) -> Result<AdmissionLease, AdmissionError> {
        self.acquire_request(AdmissionRequest::new(threads, bytes), Some(bound))
    }

    /// Root lease of `count * width` bytes.
    ///
    /// # Errors
    ///
    /// [`AdmissionError::Overflow`] when `count * width` does not fit in `u64`.
    /// The product is not wrapped, and the pool is not decremented. Otherwise
    /// the errors of [`Self::acquire_admission`].
    pub fn acquire_admission_product(
        &self,
        threads: u32,
        count: u64,
        width: u64,
    ) -> Result<AdmissionLease, AdmissionError> {
        self.acquire_request(AdmissionRequest::try_product(threads, count, width)?, None)
    }

    /// The one admission entry point: `request` against this context's pool and
    /// cancellation token under `wait`.
    pub(super) fn admit_request(
        &self,
        request: AdmissionRequest,
        wait: AdmissionWait,
    ) -> Result<AdmissionLease, AdmissionError> {
        admit(
            &self.admission.shared,
            request,
            &self.cancellation.cancel_flag(),
            &self.cancellation.flag,
            wait,
        )
    }

    pub(super) fn acquire_request(
        &self,
        request: AdmissionRequest,
        bound: Option<Duration>,
    ) -> Result<AdmissionLease, AdmissionError> {
        let wait = match bound {
            Some(bound) => AdmissionWait::Bounded(bound),
            None => AdmissionWait::Immediate,
        };
        self.admit_request(request, wait)
    }
}

impl core::fmt::Debug for ExecutionContext {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ExecutionContext")
            .field("parallelism", &self.parallelism)
            .field("map_parallelism", &self.map_parallelism)
            .field("determinism", &self.determinism)
            .field("rng", &self.rng)
            .field("memory_limit_bytes", &self.memory_limit_bytes())
            .field("cancellation_cancelled", &self.cancellation.is_cancelled())
            .field("progress_is_some", &self.progress.is_some())
            .field("forecast_stream_initialized", &self.forecast_stream.get().is_some())
            .field("kernel_policy", &self.kernel_policy)
            .field("cache_policy", &self.cache_policy)
            .field("adaptive_bootstrap", &self.adaptive_bootstrap)
            .field("adaptive_draws", &self.adaptive_draws)
            .field("lowered_scope", &self.lowered_scope)
            .field("imputation_bootstrap", &self.imputation_bootstrap)
            .field("point_only", &self.point_only)
            .field("device_access", &self.device_access)
            .field("pulse_extrapolation_ranges", &self.pulse_extrapolation_ranges)
            .field("exposure_probability_work_limit", &self.exposure_probability_work_limit)
            .field("hmc_work_limit", &self.hmc_work_limit)
            .field("composition_work_limit", &self.composition_work_limit)
            .field("composition_interval_draws", &self.composition_interval_draws)
            .field("fit_work_limit", &self.fit_work_limit)
            .field("exact_fit_work_limit", &self.exact_fit_work_limit)
            .field("id_work_limit", &self.id_work_limit)
            .field("event_draw_limit", &self.event_draw_limit)
            .field("evsi_exact_compositions", &self.evsi_exact_compositions)
            .field("evsi_monte_carlo_draws", &self.evsi_monte_carlo_draws)
            .field("temporal_materialization_limits", &self.temporal_materialization_limits)
            .field("randomization_test_limits", &self.randomization_test_limits)
            .field("admission", &self.admission())
            .field("would_refuse", &self.would_refuse())
            .finish()
    }
}
