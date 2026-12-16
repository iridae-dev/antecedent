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
pub(crate) enum SearchOutput {
    Standard(PcmciDiscoveryResult),
    Posterior(crate::bayesian::PyGraphPosterior),
    Marginals((Vec<f64>, f64)),
    Screened((Vec<String>, Vec<f64>, f64, String)),
    Regimes(RpcmciDiscoverySummary),
    Prepared(PreparedDiscovery),
}

type Render = dyn Fn(DiscoveredStructure, RouteRecord) -> PyResult<SearchOutput> + Send + Sync;

#[pyclass(frozen, module = "antecedent._native")]
pub(crate) struct PreparedDiscovery {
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
    prepare_only: bool,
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
    if !prepare_only {
        let (result, route) = super::compiled_search(spec, input, variables, ctx, pick)?;
        return render(result, route);
    }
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
    Ok(SearchOutput::Prepared(PreparedDiscovery { study, render }))
}
