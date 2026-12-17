// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bind the native search and its result conversion without running the engine.
use super::{
    DiscoverInput, PcmciDiscoveryResult, RouteRecord, RpcmciDiscoverySummary, discovery_err,
};
use crate::compiled_route_api::{discovery_record, discovery_study};
use antecedent::prelude::{ExecutionContext, VariableId};
use antecedent::{CompiledExecution, DiscoveredStructure, DiscoverySpec, PreparedStudy};
use pyo3::prelude::*;
use std::sync::Arc;

#[derive(IntoPyObject)]
#[allow(
    clippy::large_enum_variant,
    reason = "the selected result is immediately converted to Python without an extra allocation"
)]
pub(crate) enum SearchOutput {
    Standard(PcmciDiscoveryResult),
    Stability(crate::structure_stability_api::StructureStabilityResult),
    RegimeStability(crate::structure_stability_api::RegimeStabilityResult),
    Posterior(crate::bayesian::PyGraphPosterior),
    Marginals((Vec<f64>, f64)),
    Screened((Vec<String>, Vec<f64>, f64, String)),
    Regimes(RpcmciDiscoverySummary),
    Prepared(PreparedDiscovery),
    Pooled(PreparedPool),
}

/// Repeat binding-level admission under the run's current policy. The Rust
/// solver also performs its own data-dependent admission on each execution.
#[derive(Default)]
pub(crate) struct SearchChecks {
    pub(crate) conditioning: Option<usize>,
    pub(crate) schedule: Option<antecedent::discovery::GraphMcmcSchedule>,
    pub(crate) replicates: Option<u32>,
}

impl SearchChecks {
    fn check(&self) -> PyResult<()> {
        if let Some(size) = self.conditioning {
            crate::bridge::check_work("max_cond_size", size as u64, 0)?;
        }
        if let Some(count) = self.replicates {
            crate::bridge::check_work("replicates", u64::from(count), 8)?;
        }
        if let Some(s) = &self.schedule {
            crate::bridge::check_mcmc_schedule(s.n_chains, s.n_warmup, s.n_draws, s.thin)?;
        }
        Ok(())
    }
}

type Render = dyn Fn(DiscoveredStructure, RouteRecord) -> PyResult<SearchOutput> + Send + Sync;

#[pyclass(frozen, module = "antecedent._native")]
pub(crate) struct PreparedDiscovery {
    checks: SearchChecks,
    study: Arc<PreparedStudy>,
    render: Box<Render>,
}

#[pymethods]
impl PreparedDiscovery {
    #[pyo3(signature = (*, seed=1, threads=None, cancel=None))]
    fn run(
        &self,
        py: Python<'_>,
        seed: u64,
        threads: Option<u32>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<SearchOutput> {
        self.checks.check()?;
        crate::detach_catch(py, || {
            let ctx = crate::py_execution_context_cancel(
                seed,
                crate::resolve_user_threads(threads),
                cancel,
            );
            let execution = CompiledExecution::run_prepared(Arc::clone(&self.study), &ctx)
                .map_err(discovery_err)?;
            let (structure, record) = discovery_record(execution, &ctx).map_err(discovery_err)?;
            (self.render)(structure, record)
        })
    }
}

/// Both entry points use the same structure check and review-bearing result conversion.
pub(crate) fn dispatch_search<T>(
    preparation: Option<SearchChecks>,
    spec: DiscoverySpec,
    input: DiscoverInput,
    variables: &[VariableId],
    ctx: &ExecutionContext,
    pick: fn(DiscoveredStructure) -> Option<T>,
    render: impl Fn(T, RouteRecord) -> PyResult<SearchOutput> + Send + Sync + 'static,
) -> PyResult<SearchOutput>
where
    T: 'static,
{
    let Some(checks) = preparation else {
        let (result, route) = super::compiled_search(spec, input, variables, ctx, pick)?;
        return render(result, route);
    };
    let study = discovery_study(spec, input, variables).map_err(discovery_err)?;
    let study = Arc::new(study.prepare(ctx).map_err(discovery_err)?);
    let render = Box::new(move |structure, record| {
        let result = pick(structure).ok_or_else(|| {
            crate::value_err(
                "the compiled search returned a structure class its method does not state",
            )
        })?;
        render(result, record)
    });
    Ok(SearchOutput::Prepared(PreparedDiscovery { checks, study, render }))
}

type PoolRunner = dyn Fn(&ExecutionContext) -> PyResult<SearchOutput> + Send + Sync;

#[pyclass(frozen, module = "antecedent._native")]
pub(crate) struct PreparedPool {
    checks: SearchChecks,
    execute: Box<PoolRunner>,
}

#[pymethods]
impl PreparedPool {
    #[pyo3(signature = (*, seed=1, threads=None, cancel=None))]
    fn run(
        &self,
        py: Python<'_>,
        seed: u64,
        threads: Option<u32>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<SearchOutput> {
        self.checks.check()?;
        crate::detach_catch(py, || {
            let ctx = crate::py_execution_context_cancel(
                seed,
                crate::resolve_user_threads(threads),
                cancel,
            );
            (self.execute)(&ctx)
        })
    }
}

/// Keep native structures through pooling. A round trip through Python loses
/// per-chain diagnostics and the binding to the completed observations.
pub(crate) struct Pool<T> {
    studies: Vec<Arc<PreparedStudy>>,
    results: Vec<T>,
}

impl<T: 'static> Pool<T> {
    pub(crate) fn new() -> Self {
        Self { studies: Vec::new(), results: Vec::new() }
    }

    pub(crate) fn push(
        &mut self,
        prepare_only: bool,
        spec: DiscoverySpec,
        input: DiscoverInput,
        variables: &[VariableId],
        ctx: &ExecutionContext,
        pick: fn(DiscoveredStructure) -> Option<T>,
    ) -> PyResult<()> {
        if prepare_only {
            let study = discovery_study(spec, input, variables).map_err(discovery_err)?;
            self.studies.push(Arc::new(study.prepare(ctx).map_err(discovery_err)?));
        } else {
            self.results.push(super::compiled_search(spec, input, variables, ctx, pick)?.0);
        }
        Ok(())
    }

    pub(crate) fn finish(
        self,
        checks: SearchChecks,
        pick: fn(DiscoveredStructure) -> Option<T>,
        combine: impl Fn(&[T]) -> PyResult<SearchOutput> + Send + Sync + 'static,
    ) -> PyResult<SearchOutput> {
        if self.studies.is_empty() {
            return combine(&self.results);
        }
        let studies = self.studies;
        let execute = Box::new(move |ctx: &ExecutionContext| {
            let mut results = Vec::with_capacity(studies.len());
            for study in &studies {
                let execution = CompiledExecution::run_prepared(Arc::clone(study), ctx)
                    .map_err(discovery_err)?;
                let (structure, _route) =
                    discovery_record(execution, ctx).map_err(discovery_err)?;
                results.push(pick(structure).ok_or_else(|| {
                    crate::value_err(
                        "the compiled search returned a structure class its method does not state",
                    )
                })?);
            }
            combine(&results)
        });
        Ok(SearchOutput::Pooled(PreparedPool { checks, execute }))
    }
}
