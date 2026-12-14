//! Base fits a prepared handle serves to its own refutes.
//!
//! A validation suite selects the refuters a study runs after its estimate. The base fit of a
//! route reads the data, the resolved structure, the query, the inference settings and the
//! numerical settings of the execution context; it never reads the suite. A [`BaseFits`] store,
//! owned by one prepared handle (and shared by its clones), keeps the fits its executions
//! computed, keyed by a digest of the inputs the fit is handed. A refute of the same estimate
//! under another suite re-runs the route and is served the fit instead of refitting it, so its
//! result is the result a fresh run under that suite returns.
//!
//! A fit site keys itself, through [`reuse`], over every input its fit is handed: a refuter that
//! refits on perturbed rows or under a derived seed hands the site other inputs and is computed.
//! The store is active only on the thread running the handle's estimate or refute
//! ([`within`]); everywhere else a site computes exactly as before and nothing is kept. A
//! failed fit is never kept.
//!
//! The same store also keeps the per-fit values a cell-count refit computes
//! ([`reuse_values`]): small vectors, keyed by the identity of the fits the cell law was built
//! from ([`identity`]), the law's kind, the drawn counts, and the numerical settings. They live
//! under the same scope as the fits and are bounded by the context's byte limit, not by a count.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::any::Any;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};

use antecedent_core::ExecutionContext;

/// Fits one handle keeps. This is a retention policy, not a limit on work or a refusal: a fit
/// not kept is recomputed to the same value, so no result depends on it. It is a count because a
/// kept fit is a type-erased estimator result whose size the store cannot measure (the
/// byte-sized per-fit value vectors below are bounded by the context's memory limit). The base
/// fits of an execution come before its refuters' refits, so a full store still holds them;
/// later inputs are computed and not kept.
const CAPACITY: usize = 16;

/// One kept fit: the site that computed it, the digest of its inputs, and its value.
struct Entry {
    site: &'static str,
    key: [u8; 32],
    value: Arc<dyn Any + Send + Sync>,
}

/// The per-fit value vectors of a handle's cell-count refits, with the bytes they hold.
#[derive(Default)]
struct Values {
    entries: HashMap<[u8; 32], Vec<f64>>,
    bytes: u64,
}

/// The base fits of one prepared handle.
#[derive(Default)]
pub(crate) struct BaseFits {
    entries: Mutex<Vec<Entry>>,
    values: Mutex<Values>,
}

impl std::fmt::Debug for BaseFits {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kept = self.entries.lock().map_or(0, |entries| entries.len());
        f.debug_struct("BaseFits").field("kept", &kept).finish_non_exhaustive()
    }
}

impl BaseFits {
    fn get<T: Clone + 'static>(&self, site: &'static str, key: &[u8; 32]) -> Option<T> {
        let entries = self.entries.lock().ok()?;
        entries
            .iter()
            .find(|entry| entry.site == site && entry.key == *key)
            .and_then(|entry| entry.value.downcast_ref::<T>().cloned())
    }

    fn insert<T: Send + Sync + 'static>(&self, site: &'static str, key: [u8; 32], value: T) {
        let Ok(mut entries) = self.entries.lock() else {
            return;
        };
        if entries.len() < CAPACITY
            && !entries.iter().any(|entry| entry.site == site && entry.key == key)
        {
            entries.push(Entry { site, key, value: Arc::new(value) });
        }
    }

    /// Number of kept fits.
    #[cfg(test)]
    pub(crate) fn kept(&self) -> usize {
        self.entries.lock().map_or(0, |entries| entries.len())
    }

    fn get_values(&self, key: &[u8; 32]) -> Option<Vec<f64>> {
        self.values.lock().ok()?.entries.get(key).cloned()
    }

    /// Keep `values` under `key` unless the context's byte limit would be exceeded.
    fn insert_values(&self, key: [u8; 32], values: &[f64], limit: Option<u64>) {
        let Ok(mut kept) = self.values.lock() else {
            return;
        };
        let width = size_of::<[u8; 32]>() + size_of::<Vec<f64>>() + std::mem::size_of_val(values);
        let width = u64::try_from(width).unwrap_or(u64::MAX);
        let held = kept.bytes.saturating_add(width);
        if limit.is_some_and(|limit| held > limit) || kept.entries.contains_key(&key) {
            return;
        }
        kept.entries.insert(key, values.to_vec());
        kept.bytes = held;
    }

    /// Number of kept value vectors.
    #[cfg(test)]
    pub(crate) fn kept_values(&self) -> usize {
        self.values.lock().map_or(0, |kept| kept.entries.len())
    }
}

thread_local! {
    static ACTIVE: RefCell<Option<Arc<BaseFits>>> = const { RefCell::new(None) };
}

/// Clears the thread's store when the scope that installed it ends, on unwind too.
struct Installed(bool);

impl Drop for Installed {
    fn drop(&mut self) {
        if self.0 {
            ACTIVE.with(|active| active.borrow_mut().take());
        }
    }
}

/// Run `body` with `fits` as the thread's store. A scope already open on this thread is kept,
/// so a handle prepared inside a refute (a target-native suite's base handle) is served the
/// fits of the handle whose refute opened it.
pub(crate) fn within<T>(fits: &Arc<BaseFits>, body: impl FnOnce() -> T) -> T {
    let installed = ACTIVE.with(|active| {
        let mut active = active.borrow_mut();
        if active.is_none() {
            *active = Some(Arc::clone(fits));
            true
        } else {
            false
        }
    });
    let _scope = Installed(installed);
    body()
}

/// The inputs of one fit, hashed.
pub(crate) struct FitKey(blake3::Hasher, Option<antecedent_core::CancellationToken>);

impl FitKey {
    /// One input, through its `Debug` rendering (a structural rendering of the value).
    pub(crate) fn debug(&mut self, label: &str, value: &impl std::fmt::Debug) -> &mut Self {
        self.0.update(label.as_bytes());
        self.0.update(&[0]);
        let mut sink = HashSink(&mut self.0);
        // Writing into a hasher cannot fail.
        let _ = write!(sink, "{value:?}");
        self.0.update(&[0xff]);
        self
    }

    /// One input given as machine words (a vector of counts).
    pub(crate) fn words(&mut self, label: &str, value: &[u64]) -> &mut Self {
        self.0.update(label.as_bytes());
        self.0.update(&[0]);
        self.0.update(&u64::try_from(value.len()).unwrap_or(u64::MAX).to_le_bytes());
        for word in value {
            self.0.update(&word.to_le_bytes());
        }
        self
    }

    /// One input given as raw bytes (a content digest).
    pub(crate) fn bytes(&mut self, label: &str, value: &[u8]) -> &mut Self {
        self.0.update(label.as_bytes());
        self.0.update(&[0]);
        self.0.update(&u64::try_from(value.len()).unwrap_or(u64::MAX).to_le_bytes());
        self.0.update(value);
        self
    }

    /// An expression arena, through the tables its semantic equality compares (the
    /// `PartialEq` of [`antecedent_expr::CausalExprArena`]): the nodes, variable sets,
    /// interventions, expression lists and population keys, each in id order. Its hash-cons
    /// indexes and derivation notes are left out, as that equality leaves them out; its `Debug`
    /// rendering walks the indexes in hash order, so equal arenas would key apart.
    pub(crate) fn arena(
        &mut self,
        label: &str,
        arena: &antecedent_expr::CausalExprArena,
    ) -> &mut Self {
        use antecedent_expr::{ExprId, ExprListId, InterventionSetId, PopulationKeyId, VarSetId};
        let ids = |count: usize| (0..count).filter_map(|raw| u32::try_from(raw).ok());
        let counts = (
            arena.len(),
            arena.var_set_count(),
            arena.intervention_set_count(),
            arena.list_count(),
            arena.population_count(),
        );
        self.debug(label, &counts);
        for raw in ids(arena.len()) {
            self.debug("node", arena.node(ExprId::from_raw(raw)));
        }
        for raw in ids(arena.var_set_count()) {
            self.debug("var_set", &arena.var_set(VarSetId::from_raw(raw)));
        }
        for raw in ids(arena.intervention_set_count()) {
            self.debug(
                "intervention",
                &arena.intervention_assignments(InterventionSetId::from_raw(raw)),
            );
        }
        for raw in ids(arena.list_count()) {
            self.debug("list", &arena.list(ExprListId::from_raw(raw)));
        }
        for raw in ids(arena.population_count()) {
            self.debug("population", &arena.population(PopulationKeyId::from_raw(raw)));
        }
        self
    }

    /// The numerical settings of `ctx`: every setting a fit reads. Cancellation, progress, the
    /// shared admission pool and the refusal log steer whether work runs and are left out.
    pub(crate) fn context(&mut self, ctx: &ExecutionContext) -> &mut Self {
        self.1 = Some(ctx.cancellation.clone());
        self.debug("parallelism", &ctx.parallelism)
            .debug("determinism", &ctx.determinism)
            .debug("rng", &ctx.rng)
            .debug("kernel_policy", &ctx.kernel_policy)
            .debug("cache_policy", &ctx.cache_policy)
            .debug("adaptive_bootstrap", &ctx.adaptive_bootstrap)
            .debug("adaptive_draws", &ctx.adaptive_draws)
            .debug("lowered_dispatch", &ctx.lowered_dispatch().is_some())
            .debug("imputation_bootstrap", &ctx.imputation_bootstrap())
            .debug("pulse_extrapolation_ranges", &ctx.pulse_extrapolation_ranges().to_bits())
            .debug("exposure_probability_work_limit", &ctx.exposure_probability_work_limit())
            .debug("hmc_work_limit", &ctx.hmc_work_limit())
            .debug("composition_work_limit", &ctx.composition_work_limit())
            .debug("fit_work_limit", &ctx.fit_work_limit())
            .debug("exact_fit_work_limit", &ctx.exact_fit_work_limit())
            .debug("id_work_limit", &ctx.id_work_limit())
            .debug("evsi_exact_compositions", &ctx.evsi_exact_compositions())
            .debug("evsi_monte_carlo_draws", &ctx.evsi_monte_carlo_draws())
            .debug("temporal_materialization_limits", &ctx.temporal_materialization_limits())
            .debug("randomization_test_limits", &ctx.randomization_test_limits())
            .debug("memory_limit_bytes", &ctx.memory_limit_bytes())
            // A point-only refit skips the Frequentist interval a full fit publishes.
            .debug("point_only", &ctx.point_only())
    }
}

struct HashSink<'a>(&'a mut blake3::Hasher);

impl std::fmt::Write for HashSink<'_> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.0.update(s.as_bytes());
        Ok(())
    }
}

/// The fit `compute` returns, served from the thread's store when a fit of `site` with the
/// same inputs (`key`) was kept, and kept for a later execution otherwise. Outside a store's
/// scope, `compute()` and nothing else.
///
/// # Errors
///
/// `compute`'s error; a failed fit is not kept.
pub(crate) fn reuse<T, E>(
    site: &'static str,
    key: impl FnOnce(&mut FitKey),
    compute: impl FnOnce() -> Result<T, E>,
) -> Result<T, E>
where
    T: Clone + Send + Sync + 'static,
{
    let Some(fits) = ACTIVE.with(|active| active.borrow().clone()) else {
        return compute();
    };
    let inputs = fit_inputs(site, key);
    let key = *inputs.0.finalize().as_bytes();
    let cancelled =
        || inputs.1.as_ref().is_some_and(antecedent_core::CancellationToken::is_cancelled);
    if !cancelled()
        && let Some(value) = fits.get::<T>(site, &key)
    {
        #[cfg(test)]
        SERVED.with(|served| served.set(served.get() + 1));
        return Ok(value);
    }
    let value = compute()?;
    if !cancelled() {
        fits.insert(site, key, value.clone());
    }
    Ok(value)
}

/// The digest of `site`'s inputs, hashed as [`reuse`] hashes them.
fn digest(site: &'static str, key: impl FnOnce(&mut FitKey)) -> [u8; 32] {
    *fit_inputs(site, key).0.finalize().as_bytes()
}

fn fit_inputs(site: &'static str, key: impl FnOnce(&mut FitKey)) -> FitKey {
    let mut inputs = FitKey(blake3::Hasher::new(), None);
    inputs.bytes("site", site.as_bytes());
    key(&mut inputs);
    inputs
}

/// The identity of the fit `site` runs on `key`'s inputs: the digest [`reuse`] keys it by, or
/// `None` outside a store's scope (nothing is hashed there, and nothing is kept either).
pub(crate) fn identity(site: &'static str, key: impl FnOnce(&mut FitKey)) -> Option<[u8; 32]> {
    ACTIVE.with(|active| active.borrow().is_some()).then(|| digest(site, key))
}

/// The value vector `compute` returns, served from the thread's store when a vector with the
/// same inputs (`key`) was kept, and kept for a later execution otherwise (while it fits the
/// byte limit of `ctx`). Outside a store's scope, `compute()` and nothing else. A failed
/// computation is not kept.
///
/// # Errors
///
/// `compute`'s error.
pub(crate) fn reuse_values<E>(
    key: impl FnOnce(&mut FitKey),
    ctx: &ExecutionContext,
    compute: impl FnOnce() -> Result<Vec<f64>, E>,
) -> Result<Vec<f64>, E> {
    let Some(fits) = ACTIVE.with(|active| active.borrow().clone()) else {
        return compute();
    };
    let key = digest("cell_refit.values", key);
    if !ctx.cancellation.is_cancelled()
        && let Some(values) = fits.get_values(&key)
    {
        #[cfg(test)]
        SERVED_VALUES.with(|served| served.set(served.get() + 1));
        return Ok(values);
    }
    let values = compute()?;
    if !ctx.cancellation.is_cancelled() {
        fits.insert_values(key, &values, ctx.memory_limit_bytes());
    }
    Ok(values)
}

#[cfg(test)]
thread_local! {
    static SERVED_VALUES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Value vectors this thread was served from a store.
#[cfg(test)]
pub(crate) fn served_values() -> usize {
    SERVED_VALUES.with(std::cell::Cell::get)
}

#[cfg(test)]
thread_local! {
    static SERVED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Fits this thread was served from a store.
#[cfg(test)]
pub(crate) fn served() -> usize {
    SERVED.with(std::cell::Cell::get)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fit(calls: &std::cell::Cell<u32>, input: u32) -> Result<u32, ()> {
        reuse(
            "test.fit",
            |key| {
                key.debug("input", &input);
            },
            || {
                calls.set(calls.get() + 1);
                Ok(input * 2)
            },
        )
    }

    #[test]
    fn cancellation_keeps_existing_fits_and_never_retains_partial_work() {
        let fits = Arc::new(BaseFits::default());
        let stable = ExecutionContext::for_tests(1);
        let cancelled = ExecutionContext::for_tests(2);
        within(&fits, || {
            let first = reuse(
                "test.execution",
                |key| {
                    key.context(&stable);
                },
                || Ok::<u32, ()>(10),
            );
            assert_eq!(first, Ok(10));
            let partial = reuse(
                "test.execution",
                |key| {
                    key.context(&cancelled);
                },
                || {
                    cancelled.cancellation.cancel();
                    Ok::<_, ()>(2)
                },
            );
            assert_eq!(partial, Ok(2));
            assert_eq!(fits.kept(), 1);
            assert_eq!(
                reuse(
                    "test.execution",
                    |key| {
                        key.context(&stable);
                    },
                    || Err::<u32, _>(())
                ),
                Ok(10)
            );
            let retry = ExecutionContext::for_tests(2);
            assert_eq!(
                reuse(
                    "test.execution",
                    |key| {
                        key.context(&retry);
                    },
                    || Ok::<_, ()>(20)
                ),
                Ok(20)
            );
            assert_eq!(fits.kept(), 2);
        });
    }

    #[test]
    fn a_fit_is_kept_only_inside_a_scope_and_served_for_the_same_inputs() {
        let calls = std::cell::Cell::new(0);
        assert_eq!(fit(&calls, 3), Ok(6));
        assert_eq!(fit(&calls, 3), Ok(6));
        assert_eq!(calls.get(), 2, "outside a scope every fit computes");
        let fits = Arc::new(BaseFits::default());
        within(&fits, || {
            assert_eq!(fit(&calls, 3), Ok(6));
            assert_eq!(fit(&calls, 3), Ok(6));
            assert_eq!(fit(&calls, 4), Ok(8));
        });
        assert_eq!(calls.get(), 4, "the repeated input was served");
        assert_eq!(fits.kept(), 2);
        within(&fits, || assert_eq!(fit(&calls, 4), Ok(8)));
        assert_eq!(calls.get(), 4, "a later scope of the same store is served");
        assert_eq!(fit(&calls, 4), Ok(8));
        assert_eq!(calls.get(), 5, "the scope closed with its body");
    }

    #[test]
    fn an_inner_scope_keeps_the_open_store() {
        let outer = Arc::new(BaseFits::default());
        let inner = Arc::new(BaseFits::default());
        let calls = std::cell::Cell::new(0);
        within(&outer, || {
            within(&inner, || fit(&calls, 1)).unwrap();
            fit(&calls, 1).unwrap();
        });
        assert_eq!(calls.get(), 1);
        assert_eq!((outer.kept(), inner.kept()), (1, 0));
    }

    #[test]
    fn a_failed_fit_is_not_kept() {
        let fits = Arc::new(BaseFits::default());
        let failed: Result<u32, &str> = within(&fits, || reuse("test.fail", |_| {}, || Err("no")));
        assert_eq!(failed, Err("no"));
        assert_eq!(fits.kept(), 0);
    }

    #[test]
    fn values_are_kept_inside_a_scope_by_key_and_never_on_failure() {
        let ctx = ExecutionContext::for_tests(1);
        let calls = std::cell::Cell::new(0);
        let values = |input: u32| {
            reuse_values(
                |key| {
                    key.debug("input", &input);
                },
                &ctx,
                || {
                    calls.set(calls.get() + 1);
                    if input == 0 { Err("no") } else { Ok(vec![f64::from(input), -0.0]) }
                },
            )
        };
        assert_eq!(values(2), Ok(vec![2.0, -0.0]));
        assert_eq!(values(2), Ok(vec![2.0, -0.0]));
        assert_eq!(calls.get(), 2, "outside a scope every computation runs");
        let fits = Arc::new(BaseFits::default());
        within(&fits, || {
            assert_eq!(values(2).map(|v| v[1].to_bits()), Ok((-0.0_f64).to_bits()));
            assert_eq!(values(2), Ok(vec![2.0, -0.0]));
            assert_eq!(values(0), Err("no"));
            assert_eq!(values(0), Err("no"));
        });
        assert_eq!(calls.get(), 5, "the repeat was served and the failure computed twice");
        assert_eq!(fits.kept_values(), 1);
        let limited = ExecutionContext::for_tests(1).with_memory_limit(Some(1));
        let fits = Arc::new(BaseFits::default());
        within(&fits, || {
            reuse_values::<()>(|_| {}, &limited, || Ok(vec![1.0])).unwrap();
        });
        assert_eq!(fits.kept_values(), 0, "a value past the context's byte limit is not kept");
    }

    #[test]
    fn arenas_key_by_their_semantic_tables() {
        use antecedent_core::{Value, VariableId};
        use antecedent_expr::CausalExprArena;
        let (t, y, z) = (VariableId::from_raw(0), VariableId::from_raw(1), VariableId::from_raw(2));
        let build = |adjustment: &[VariableId]| {
            let mut arena = CausalExprArena::new();
            arena.backdoor_ate(t, y, adjustment, Value::f64(1.0), Value::f64(0.0));
            arena
        };
        let digest = |arena: &CausalExprArena| {
            let mut key = FitKey(blake3::Hasher::new(), None);
            key.arena("arena", arena);
            *key.0.finalize().as_bytes()
        };
        // Each arena's hash-cons indexes carry their own hash state, so equal arenas need not
        // render alike; the key reads only the tables their equality compares.
        let (first, second) = (build(&[z]), build(&[z]));
        assert_eq!(first, second);
        assert_eq!(digest(&first), digest(&second));
        assert_ne!(digest(&first), digest(&build(&[])));
    }

    /// A Bayesian average derivative on an ADMG under a second suite of the same handle is served
    /// its base posterior, and the result is the result a fresh run under that suite returns.
    #[test]
    fn a_derivative_under_a_second_suite_is_served_its_base_posterior() {
        use antecedent_core::{
            CausalQuery, DerivativeWeighting, ExecutionContext, ResponseFunctional, ResponseQuery,
            VariableId,
        };
        use antecedent_graph::{Admg, DenseNodeId};
        let n = 400;
        let mut state = 23_u64;
        let mut normal = || {
            let mut uniform = || {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                ((state >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
            };
            let (u, v) = (uniform(), uniform());
            (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
        };
        let z: Vec<f64> = (0..n).map(|_| normal()).collect();
        let t: Vec<f64> = z.iter().map(|z| 0.5 * z + normal()).collect();
        let y: Vec<f64> =
            t.iter().zip(&z).map(|(t, z)| t + 0.3 * t * t + z + 0.5 * normal()).collect();
        let data = antecedent_data::TabularData::from_f64_columns([
            ("z", z.as_slice()),
            ("t", t.as_slice()),
            ("y", y.as_slice()),
        ])
        .unwrap();
        let node = DenseNodeId::from_raw;
        let mut graph = Admg::with_variables(3);
        for (from, to) in [(0, 1), (0, 2), (1, 2)] {
            graph.insert_directed(node(from), node(to)).unwrap();
        }
        let study = |suite: crate::RefuteSuite| {
            crate::Study::tabular(data.clone())
                .graph(graph.clone())
                .query(CausalQuery::Response(ResponseQuery::new(
                    ResponseFunctional::AverageDerivative {
                        outcome: VariableId::from_raw(2),
                        treatment: VariableId::from_raw(1),
                        weighting: DerivativeWeighting::Observed,
                    },
                )))
                .inference(crate::InferenceMode::Bayesian(
                    crate::BayesianConfig::laplace().n_draws(16),
                ))
                .bootstrap_replicates(0)
                .refute(suite)
                .build()
                .unwrap()
        };
        let ctx = ExecutionContext::for_tests(31);
        let (none, cheap) = (study(crate::RefuteSuite::None), study(crate::RefuteSuite::Cheap));
        let prepared = none.prepare_deferred(&ctx).unwrap();
        let response = |result: &crate::StudyResult| {
            let response = result.response().expect("a response payload");
            format!("{:?} {:?}", response.estimate, response.uncertainty)
        };
        let first = prepared.run_sharing_base(&none, &ctx).unwrap();
        let before = served();
        let second = prepared.run_sharing_base(&cheap, &ctx).unwrap();
        assert!(served() > before, "the second suite is served the base posterior");
        let fresh = cheap.run(&ctx).unwrap();
        assert_eq!(response(&second), response(&fresh));
        assert_eq!(response(&first), response(&fresh));
    }
}
