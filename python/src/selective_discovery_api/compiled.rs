//! Selective discovery resumed through the compiled structure-discovery route.
//!
//! The study searches with the contract's selective search, resumed from the artifact's portable
//! state (`DiscoverySpec::selective_static` / `selective_temporal`, then `resuming`), and runs as
//! the DiscoverStatic or DiscoverTemporal program of its algorithm. The adapter it runs is the
//! one the direct resume runs, so the outcome and the run report are the same.
//
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::{CompiledExecution, DiscoverySpec, Study};
use pyo3::prelude::*;

use super::{
    NumericColumn, SelectiveDiscoveryArtifact, SelectiveDiscoveryHandle, SelectiveDiscoverySession,
    artifact_refusal, contract_map, get_u64, kind_of, outcome_json, parse_json, report_json,
    static_contract, temporal_contract,
};
use crate::{py_err, value_err};

/// `(outcome_json, report_json, program, refusal, session)` of a compiled resume. The session is
/// the live adapter holding the resumed state, so the search can continue where it was exported.
type CompiledResume = (
    Option<String>,
    Option<String>,
    Option<String>,
    Option<String>,
    Option<SelectiveDiscoveryHandle>,
);

/// Resume a selective search from artifact bytes through the compiler.
///
/// An unusable artifact is returned as a refusal, as the direct resume returns it; a refusal of
/// the search itself (another contract, other data, a diverging replay) is raised as the
/// compiler's error. The returned handle is the same live adapter the direct resume returns.
#[pyfunction]
#[pyo3(signature = (kind, contract_json, names, columns, artifact, expected_identity=None, *, threads=None, cancel=None))]
#[allow(clippy::too_many_arguments, reason = "one resume request")]
fn selective_discovery_compiled_resume(
    py: Python<'_>,
    kind: &str,
    contract_json: &str,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    artifact: &[u8],
    expected_identity: Option<&str>,
    threads: Option<u32>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<CompiledResume> {
    let kind = kind_of(kind)?;
    let parsed = parse_json(contract_json)?;
    let map = contract_map(&parsed, kind)?;
    let seed = get_u64(map, "seed")?;
    let artifact = match super::family_artifact(artifact) {
        Ok(artifact) => artifact,
        Err(refusal) => return Ok((None, None, None, Some(refusal), None)),
    };
    let state = match SelectiveDiscoveryArtifact::from_bytes(&artifact, expected_identity) {
        Ok(a) => a.state().clone(),
        Err(error) => return Ok((None, None, None, Some(artifact_refusal(&error)), None)),
    };
    let n = names.len();
    let tabular = kind == "static";
    let static_resume = if tabular { Some(static_contract(map, n)?) } else { None };
    let temporal_resume = if tabular { None } else { Some(temporal_contract(map, n)?) };
    let spec = if tabular {
        DiscoverySpec::selective_static(static_contract(map, n)?)
    } else {
        DiscoverySpec::selective_temporal(temporal_contract(map, n)?)
    };
    let spec = spec.and_then(|spec| spec.resuming(state.clone())).map_err(py_err)?;
    let batch = crate::numeric_columns_to_batch(&names, &columns)?;
    drop(columns);
    let ctx =
        crate::py_execution_context_cancel(seed, crate::resolve_user_threads(threads), cancel);
    let (found, program, session) = crate::detach_catch(py, move || {
        let study = if tabular {
            let (table, variables) = crate::discovery_api::tabular_from_batch(&batch)?;
            Study::tabular(table).discovery(spec, variables).build().map_err(py_err)?
        } else {
            let (series, variables) = crate::discovery_api::series_from_batch(&batch)?;
            Study::series(series).discovery(spec, variables).build().map_err(py_err)?
        };
        let execution = CompiledExecution::run(&study, &ctx).map_err(py_err)?;
        let program = execution.lowered_identity().map(|identity| identity.to_hex());
        let found = match execution.result().discovery().map(|payload| payload.structure.clone()) {
            Some(antecedent::DiscoveredStructure::Selective(found)) => *found,
            _ => return Err(value_err("the compiled search returned no selective outcome")),
        };
        // The live adapter replays the same receipts the compiled search resumed from.
        let resumed = if let Some(contract) = &static_resume {
            let (table, _) = crate::discovery_api::tabular_from_batch(&batch)?;
            SelectiveDiscoverySession::resume_static(contract, Some(table), &state, &ctx)
        } else if let Some(contract) = &temporal_resume {
            let (series, _) = crate::discovery_api::series_from_batch(&batch)?;
            SelectiveDiscoverySession::resume_temporal(contract, Some(series), &state, &ctx)
        } else {
            return Err(value_err("a compiled resume names one contract kind"));
        };
        let (session, _) = resumed.map_err(py_err)?;
        Ok((found, program, session))
    })?;
    Ok((
        Some(outcome_json(&found.outcome)),
        Some(report_json(&found.report)),
        program,
        None,
        Some(SelectiveDiscoveryHandle { inner: Some(session), kind }),
    ))
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(selective_discovery_compiled_resume, module)?)?;
    Ok(())
}
