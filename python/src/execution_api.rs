//! Explicit per-operation Python execution policy and scoped worker propagation.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;
use std::sync::Arc;

use antecedent::execution::{CachePolicy, DeviceAccess, KernelPolicy, RandomizationTestLimits};
use antecedent::prelude::ExecutionContext;
use antecedent::query::TemporalMaterializationLimits;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

#[derive(Clone)]
pub(crate) struct Policy {
    context: ExecutionContext,
    progress: Option<Arc<dyn antecedent::execution::ProgressSink>>,
    cancel: Option<antecedent::execution::CancellationToken>,
    /// Most Python callback failures one run retains for attribution.
    callback_failure_capacity: usize,
    /// Observed treatment ranges a pulse's active level may lie beyond the observed treatment
    /// interval; `None` keeps the engine default.
    pulse_extrapolation_ranges: Option<f64>,
}

thread_local! {
    static POLICY: RefCell<Option<Arc<Policy>>> = const { RefCell::new(None) };
}

pub(crate) fn capture() -> Option<Arc<Policy>> {
    POLICY.with(|policy| policy.borrow().clone())
}

/// The callback-failure capacity of the run being started on this thread: the explicit
/// execution's, else the default.
pub(crate) fn callback_failure_capacity() -> usize {
    capture().map_or(crate::interrupt::DEFAULT_CALLBACK_FAILURE_CAPACITY, |policy| {
        policy.callback_failure_capacity
    })
}

pub(crate) struct Guard(Option<Arc<Policy>>);

impl Drop for Guard {
    fn drop(&mut self) {
        POLICY.with(|policy| *policy.borrow_mut() = self.0.take());
    }
}

pub(crate) fn enter(policy: Option<Arc<Policy>>) -> Guard {
    Guard(POLICY.with(|current| current.replace(policy)))
}

/// A production context for `seed` under the caller's explicit execution policy, if any.
/// Build it on the calling thread, before detaching: the policy is thread-local.
pub(crate) fn context(seed: u64) -> ExecutionContext {
    let mut ctx = ExecutionContext::production_default(seed);
    apply(&mut ctx);
    ctx
}

/// A production context for `seed` under the caller's explicit execution policy, where an
/// explicit per-call `threads` keeps its parallelism over the policy's. Build it on the calling
/// thread, before detaching: the policy is thread-local.
pub(crate) fn context_with_threads(seed: u64, threads: Option<u32>) -> ExecutionContext {
    let mut ctx = ExecutionContext::production(seed, crate::resolve_user_threads(threads));
    let explicit = ctx.parallelism;
    apply(&mut ctx);
    if threads.is_some() {
        ctx.parallelism = explicit;
    }
    ctx
}

/// Apply the exact caller policy captured at this explicit operation's boundary.
/// The scientific request's RNG and lowered-dispatch identity remain on ctx.
pub(crate) fn apply(ctx: &mut ExecutionContext) {
    let Some(policy) = capture() else { return };
    ctx.parallelism = policy.context.parallelism;
    ctx.admission = policy.context.admission.clone();
    ctx.inherit_cache(&policy.context);
    *ctx =
        ctx.with_exposure_probability_work_limit(policy.context.exposure_probability_work_limit());
    *ctx = ctx.with_hmc_work_limit(policy.context.hmc_work_limit());
    *ctx = ctx.with_composition_work_limit(policy.context.composition_work_limit());
    *ctx = ctx.with_fit_work_limit(policy.context.fit_work_limit());
    *ctx = ctx.with_exact_fit_work_limit(policy.context.exact_fit_work_limit());
    *ctx = ctx.with_id_work_limit(policy.context.id_work_limit());
    *ctx = ctx.with_event_draw_limit(policy.context.event_draw_limit());
    *ctx = ctx.with_evsi_exact_compositions(policy.context.evsi_exact_compositions());
    *ctx = ctx.with_evsi_monte_carlo_draws(policy.context.evsi_monte_carlo_draws());
    *ctx =
        ctx.with_temporal_materialization_limits(policy.context.temporal_materialization_limits());
    *ctx = ctx.with_randomization_test_limits(policy.context.randomization_test_limits());
    ctx.kernel_policy = policy.context.kernel_policy;
    *ctx = ctx.with_device_access(policy.context.device_access());
    if let Some(ranges) = policy.pulse_extrapolation_ranges
        && let Some(scoped) = ctx.with_pulse_extrapolation_ranges(ranges)
    {
        *ctx = scoped;
    }
    if let Some(progress) = &policy.progress {
        ctx.progress = crate::interrupt::bind_progress(Some(Arc::clone(progress)));
    }
    // Link every run to the explicit token, but do not let a run's cancellation
    // replace a caller-owned pool or be inferred from unrelated active runs.
    if let Some(cancel) = &policy.cancel {
        crate::install_cancellation(ctx, Some(cancel.clone()));
    }
}

#[pyclass(name = "_Execution", frozen)]
pub(crate) struct PythonExecution {
    policy: Arc<Policy>,
}

#[pymethods]
impl PythonExecution {
    #[new]
    #[pyo3(signature = (*, seed=1, threads=None, memory_bytes=None, cache="bounded", cache_bytes=Some(crate::PY_DEFAULT_CACHE_MAX_BYTES), kernel="auto", cancel=None, on_progress=None, callback_failure_capacity=crate::interrupt::DEFAULT_CALLBACK_FAILURE_CAPACITY, pulse_extrapolation_ranges=None, exposure_probability_work_limit=None, hmc_work_limit=None, composition_work_limit=None, fit_work_limit=None, exact_fit_work_limit=None, temporal_materialization_limits=None, randomization_test_max_row_visits=None, id_work_limit=None, evsi_exact_compositions=None, evsi_monte_carlo_draws=None, device=None, event_draw_limit=None))]
    fn new(
        seed: u64,
        threads: Option<u32>,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
        cache: &str,
        cache_bytes: Option<u64>,
        kernel: &str,
        cancel: Option<crate::PyCancellationToken>,
        on_progress: Option<Bound<'_, PyAny>>,
        callback_failure_capacity: usize,
        pulse_extrapolation_ranges: Option<f64>,
        exposure_probability_work_limit: Option<crate::bridge::Limit<u64>>,
        hmc_work_limit: Option<crate::bridge::Limit<u64>>,
        composition_work_limit: Option<crate::bridge::Limit<u64>>,
        fit_work_limit: Option<crate::bridge::Limit<u64>>,
        exact_fit_work_limit: Option<crate::bridge::Limit<u64>>,
        temporal_materialization_limits: Option<(u64, u64, u64, u64, u64)>,
        randomization_test_max_row_visits: Option<crate::bridge::Limit<u64>>,
        id_work_limit: Option<crate::bridge::Limit<u64>>,
        evsi_exact_compositions: Option<crate::bridge::Limit<u64>>,
        evsi_monte_carlo_draws: Option<crate::bridge::Limit<usize>>,
        device: Option<&str>,
        event_draw_limit: Option<crate::bridge::Limit<u64>>,
    ) -> PyResult<Self> {
        let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
        let exposure_probability_work_limit =
            exposure_probability_work_limit.map(crate::bridge::Limit::get);
        let hmc_work_limit = hmc_work_limit.map(crate::bridge::Limit::get);
        let composition_work_limit = composition_work_limit.map(crate::bridge::Limit::get);
        let fit_work_limit = fit_work_limit.map(crate::bridge::Limit::get);
        let exact_fit_work_limit = exact_fit_work_limit.map(crate::bridge::Limit::get);
        let randomization_test_max_row_visits =
            randomization_test_max_row_visits.map(crate::bridge::Limit::get);
        let id_work_limit = id_work_limit.map(crate::bridge::Limit::get);
        let evsi_exact_compositions = evsi_exact_compositions.map(crate::bridge::Limit::get);
        let evsi_monte_carlo_draws = evsi_monte_carlo_draws.map(crate::bridge::Limit::get);
        let event_draw_limit = event_draw_limit.map(crate::bridge::Limit::get);
        crate::catch_ffi(|| {
            if let Some(ranges) = pulse_extrapolation_ranges
                && !(ranges.is_finite() && ranges >= 0.0)
            {
                return Err(crate::value_err(
                    "pulse_extrapolation_ranges must be finite and nonnegative",
                ));
            }
            if threads == Some(0) {
                return Err(crate::value_err("threads must be positive"));
            }
            let mut context =
                ExecutionContext::production(seed, crate::resolve_user_threads(threads))
                    .with_shared_memory_limit(memory_bytes);
            if let Some(limit) = exposure_probability_work_limit {
                context = context.with_exposure_probability_work_limit(limit);
            }
            if let Some(limit) = hmc_work_limit {
                context = context.with_hmc_work_limit(limit);
            }
            if let Some(limit) = composition_work_limit {
                context = context.with_composition_work_limit(limit);
            }
            if let Some(limit) = fit_work_limit {
                context = context.with_fit_work_limit(limit);
            }
            if let Some(limit) = exact_fit_work_limit {
                context = context.with_exact_fit_work_limit(limit);
            }
            if let Some(limit) = id_work_limit {
                context = context.with_id_work_limit(limit);
            }
            if let Some(limit) = evsi_exact_compositions {
                context = context.with_evsi_exact_compositions(limit);
            }
            if let Some(draws) = evsi_monte_carlo_draws {
                context = context.with_evsi_monte_carlo_draws(draws);
            }
            if let Some(slots) = event_draw_limit {
                context = context.with_event_draw_limit(slots);
            }
            if let Some((max_offsets, max_work, max_bytes, max_graph_nodes, max_graph_edges)) =
                temporal_materialization_limits
            {
                context =
                    context.with_temporal_materialization_limits(TemporalMaterializationLimits {
                        max_offsets,
                        max_work,
                        max_bytes,
                        max_graph_nodes,
                        max_graph_edges,
                    });
            }
            if let Some(max_row_visits) = randomization_test_max_row_visits {
                context = context
                    .with_randomization_test_limits(RandomizationTestLimits { max_row_visits });
            }
            context.cache_policy = match cache {
                "disabled" => CachePolicy::disabled(),
                "unbounded" => CachePolicy::enabled(None),
                "bounded" => CachePolicy::enabled(Some(
                    cache_bytes
                        .ok_or_else(|| crate::value_err("bounded cache requires cache_bytes"))?,
                )),
                _ => return Err(crate::value_err("cache must be disabled, bounded or unbounded")),
            };
            context.kernel_policy = match kernel {
                "auto" => KernelPolicy::production_policy(),
                "scalar" => KernelPolicy::scalar_only(),
                "portable" => KernelPolicy {
                    allow_portable_optimized: true,
                    allow_arch_simd: false,
                    force_scalar: false,
                },
                _ => return Err(crate::value_err("kernel must be auto, scalar or portable")),
            };
            context = context.with_device_access(match device {
                None | Some("auto") => DeviceAccess::Auto,
                Some("cpu") => DeviceAccess::CpuOnly,
                Some(_) => return Err(crate::value_err("device must be auto or cpu")),
            });
            let cancel = cancel.map(|cancel| cancel.inner);
            if let Some(cancel) = &cancel {
                context.cancellation = cancel.clone();
            }
            let progress = crate::callbacks::progress_sink_from_py(on_progress.as_ref())?;
            Ok(Self {
                policy: Arc::new(Policy {
                    context,
                    progress,
                    cancel,
                    callback_failure_capacity,
                    pulse_extrapolation_ranges,
                }),
            })
        })
    }

    #[getter]
    fn available_memory_bytes(&self) -> u64 {
        self.policy.context.admission().available().bytes()
    }

    /// Derive worker controls while keeping the original admission pool.
    #[pyo3(signature = (cancel, on_progress))]
    fn _with_async_controls(
        &self,
        cancel: crate::PyCancellationToken,
        on_progress: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut policy = (*self.policy).clone();
        policy.context.cancellation = cancel.inner.clone();
        policy.cancel = Some(cancel.inner);
        policy.progress = crate::callbacks::progress_sink_from_py(on_progress.as_ref())?;
        Ok(Self { policy: Arc::new(policy) })
    }

    /// Invoke one explicitly configured operation. Nested calls restore the
    /// previous profile even when a Python callback or native operation fails.
    #[pyo3(signature = (callable, /, *args, **kwargs))]
    fn call<'py>(
        &self,
        callable: Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _restore = enter(Some(Arc::clone(&self.policy)));
        callable.call(args, kwargs)
    }
}

pub(crate) fn register(module: &Bound<'_, pyo3::types::PyModule>) -> PyResult<()> {
    module.add_class::<PythonExecution>()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy(bytes: u64) -> Arc<Policy> {
        let context = ExecutionContext::for_tests(9).with_memory_limit(Some(bytes));
        Arc::new(Policy {
            context,
            progress: None,
            cancel: None,
            callback_failure_capacity: crate::interrupt::DEFAULT_CALLBACK_FAILURE_CAPACITY,
            pulse_extrapolation_ranges: None,
        })
    }

    #[test]
    fn an_explicit_memory_limit_replaces_the_policy_admission_and_none_keeps_it() {
        let _scope = enter(Some(policy(128)));
        let kept = crate::transport_common::execution_context(1, None, None);
        assert_eq!(kept.memory_limit_bytes(), Some(128));
        let explicit = crate::transport_common::execution_context(1, Some(4096), None);
        assert_eq!(explicit.memory_limit_bytes(), Some(4096));
    }

    #[test]
    fn caller_sized_work_is_charged_to_the_execution_work_and_memory_limits() {
        use crate::bridge::{check_mcmc_schedule, check_paths, check_work};
        let mut scoped = policy(1024);
        let inner = Arc::get_mut(&mut scoped).unwrap();
        inner.context = inner.context.with_fit_work_limit(1_000);
        let _scope = enter(Some(scoped));
        pyo3::Python::initialize();
        assert!(check_work("replicates", 100, 8).is_ok());
        // 200 replicates of 8 bytes exceed the 1024-byte memory limit.
        assert!(check_work("replicates", 200, 8).is_err());
        // 2000 operations exceed the 1000-operation fit limit.
        assert!(check_work("replicates", 2_000, 0).is_err());
        assert!(check_paths(100, 4).is_ok());
        assert!(check_paths(2_000, 4).is_err());
        assert!(check_mcmc_schedule(1, 100, 50, 1).is_ok());
        assert!(check_mcmc_schedule(100, 100, 100, 1).is_err());
    }

    #[test]
    fn the_policy_identification_limit_reaches_every_applied_context() {
        let mut outer = policy(128);
        let scoped = Arc::get_mut(&mut outer).unwrap();
        scoped.context = scoped.context.with_id_work_limit(5);
        let _scope = enter(Some(outer));
        assert_eq!(context(3).id_work_limit(), 5);
    }

    #[test]
    fn nested_policies_restore_and_keep_the_same_admission_pool() {
        assert!(capture().is_none());
        let mut outer = policy(128);
        let limits = TemporalMaterializationLimits {
            max_offsets: 3,
            max_work: 7,
            max_bytes: 11,
            max_graph_nodes: 13,
            max_graph_edges: 17,
        };
        let outer_policy = Arc::get_mut(&mut outer).unwrap();
        outer_policy.context = outer_policy.context.with_temporal_materialization_limits(limits);
        outer_policy.context = outer_policy
            .context
            .with_randomization_test_limits(RandomizationTestLimits { max_row_visits: 27 });
        {
            let _outer = enter(Some(Arc::clone(&outer)));
            let mut first = ExecutionContext::for_tests(21);
            apply(&mut first);
            assert_eq!(first.memory_limit_bytes(), Some(128));
            assert_eq!(first.temporal_materialization_limits(), limits);
            assert_eq!(first.randomization_test_limits().max_row_visits, 27);
            assert_eq!(first.cache_policy, CachePolicy::disabled());
            let lease = first.acquire_admission(0, 96).unwrap();
            let mut second = ExecutionContext::for_tests(22);
            apply(&mut second);
            assert!(second.acquire_admission_bounded(0, 64, std::time::Duration::ZERO).is_err());
            {
                let _inner = enter(Some(policy(8)));
                let mut inner = ExecutionContext::for_tests(23);
                apply(&mut inner);
                assert_eq!(inner.memory_limit_bytes(), Some(8));
                assert_eq!(inner.randomization_test_limits(), RandomizationTestLimits::default());
                assert_eq!(
                    inner.temporal_materialization_limits(),
                    TemporalMaterializationLimits::default()
                );
            }
            assert!(Arc::ptr_eq(&capture().unwrap(), &outer));
            drop(lease);
            assert!(second.acquire_admission(0, 64).is_ok());
        }
        assert!(capture().is_none());
    }
}
