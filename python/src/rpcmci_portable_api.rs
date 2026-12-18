//! Native retained-source bridge for learned RPCMCI.

use antecedent::analysis::rpcmci_portable::{
    LearnedRpcmciArtifact, LearnedRpcmciRequest, PreparedPortableRpcmci, RpcmciReplayError,
    consume_learned_rpcmci,
};
use antecedent::reason::reason_code;
use antecedent::{CausalError, GraphRef};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::PyCancellationToken;
use crate::bridge::RefusalJson;
use crate::chain_decision_api::context;

type Returned<T> = (Option<T>, Option<String>);

/// The saved-study kinds a learned RPCMCI artifact is written under: its magic names the
/// encoding, `learned_rpcmci_v1` without the source schema and `learned_rpcmci_v2` with it.
const FAMILY_KINDS: [&str; 2] = ["learned_rpcmci_v2", "learned_rpcmci_v1"];
/// The encoding magic of an artifact with the source schema (`learned_rpcmci_v2`).
const SCHEMA_MAGIC: &[u8] = b"ANTE-RPCMCI-LEARNED-2\0";

/// The artifact a study container holds, under the kind the container names.
fn open_learned_rpcmci(container: &[u8]) -> Result<Vec<u8>, antecedent::io::IoError> {
    let kind = antecedent::io::compiled_study::family_artifact_kind(container)
        .and_then(|held| FAMILY_KINDS.into_iter().find(|kind| *kind == held))
        .unwrap_or(FAMILY_KINDS[0]);
    crate::bridge::family_input_io(container, kind)
}

/// The admission the replay applies to its bytes, applied to the container that holds them.
fn admit_container(
    container: &[u8],
    ctx: &antecedent::prelude::ExecutionContext,
) -> Result<(), RpcmciReplayError> {
    antecedent::io::artifact_admission::admit_artifact(ctx, container).map(drop).map_err(|error| {
        if ctx.cancellation.is_cancelled() {
            RpcmciReplayError::Cancelled
        } else {
            RpcmciReplayError::Resource(error.to_string())
        }
    })
}

fn refused(error: &RpcmciReplayError) -> String {
    let reason = match error {
        RpcmciReplayError::Cancelled | RpcmciReplayError::Causal(CausalError::Cancelled { .. }) => {
            reason_code!("cancelled_no_claim")
        }
        RpcmciReplayError::Resource(_)
        | RpcmciReplayError::Causal(CausalError::Resource { .. }) => {
            reason_code!("execution_resource_limit")
        }
        _ => reason_code!("invalid_argument"),
    };
    RefusalJson::new(
        reason,
        "rpcmci_learned",
        antecedent::reason::reason_details::rpcmci_learned::PORTABLE_REFUSAL,
        &error.to_string(),
    )
    .json()
}

#[pyclass(name = "LearnedRpcmciHandle", skip_from_py_object)]
struct PyLearnedRpcmci(LearnedRpcmciArtifact);

#[pymethods]
impl PyLearnedRpcmci {
    #[getter]
    fn identity(&self) -> &str {
        self.0.identity()
    }

    fn plan_view_json(&self) -> String {
        self.0.plan_view().to_json().to_string()
    }

    fn report_json(&self) -> PyResult<String> {
        serde_json::to_string(self.0.report()).map_err(crate::value_err_display)
    }

    /// The saved-study container of the artifact and the kind it is held under: the encoding's
    /// magic names it.
    fn export<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyBytes>, &'static str)> {
        let bytes = self.0.to_bytes().map_err(crate::value_err_display)?;
        let kind = if bytes.starts_with(SCHEMA_MAGIC) { FAMILY_KINDS[0] } else { FAMILY_KINDS[1] };
        let container =
            crate::bridge::family_output(kind, &serde_json::json!(self.0.identity()), &bytes)?;
        Ok((PyBytes::new(py, &container), kind))
    }

    fn regime_scope_json(&self, regime: u32) -> PyResult<Returned<String>> {
        match self.0.regime_scope(regime) {
            Ok(scope) => serde_json::to_string(&scope)
                .map(|value| (Some(value), None))
                .map_err(crate::value_err_display),
            Err(error) => Ok((None, Some(refused(&error)))),
        }
    }

    fn accept_regime(&self, regime: u32) -> Returned<crate::graphs::TemporalCpdag> {
        match self.0.accept_regime(regime) {
            Ok(accepted) => {
                let GraphRef::TemporalCpdag(graph) = accepted.graph_ref() else {
                    return (
                        None,
                        Some(refused(&RpcmciReplayError::Invalid(
                            "review yielded no temporal CPDAG",
                        ))),
                    );
                };
                (
                    Some(crate::graphs::TemporalCpdag {
                        cpdag: graph.clone(),
                        names: self.0.names().to_vec(),
                    }),
                    None,
                )
            }
            Err(error) => (None, Some(refused(&error))),
        }
    }
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedPortableSearch {
    search: PreparedPortableRpcmci,
    encoded_bytes: usize,
}

#[pymethods]
impl PreparedPortableSearch {
    #[pyo3(signature=(*,seed=1,threads=None,cancel=None,memory_bytes=None))]
    fn run(
        &self,
        py: Python<'_>,
        seed: u64,
        threads: Option<u32>,
        cancel: Option<PyCancellationToken>,
        memory_bytes: Option<crate::bridge::Limit<u64>>,
    ) -> PyResult<Returned<PyLearnedRpcmci>> {
        let ctx = context(seed, threads, cancel, memory_bytes.map(crate::bridge::Limit::get));
        with_source(py, &ctx, self.encoded_bytes, || Ok(self.search.run(&ctx).map(PyLearnedRpcmci)))
    }
}

#[pyfunction]
#[pyo3(signature = (request, *, seed=1, threads=None, cancel=None, memory_bytes=None))]
fn learned_rpcmci_prepare(
    py: Python<'_>,
    request: &str,
    seed: u64,
    threads: Option<u32>,
    cancel: Option<PyCancellationToken>,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
) -> PyResult<Returned<PreparedPortableSearch>> {
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    let ctx = context(seed, threads, cancel, memory_bytes);
    with_source(py, &ctx, request.len(), || {
        let decoded: LearnedRpcmciRequest =
            crate::bridge::from_str_bounded(crate::bridge::admit_text(request)?)
                .map_err(crate::value_err_display)?;
        Ok(decoded
            .prepare(&ctx)
            .map(|search| PreparedPortableSearch { search, encoded_bytes: request.len() }))
    })
}

#[pyfunction]
#[pyo3(signature = (request, *, seed=1, threads=None, cancel=None, memory_bytes=None))]
fn learned_rpcmci_run(
    py: Python<'_>,
    request: &str,
    seed: u64,
    threads: Option<u32>,
    cancel: Option<PyCancellationToken>,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
) -> PyResult<Returned<PyLearnedRpcmci>> {
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    let ctx = context(seed, threads, cancel, memory_bytes);
    with_source(py, &ctx, request.len(), || {
        let decoded: LearnedRpcmciRequest =
            crate::bridge::from_str_bounded(crate::bridge::admit_text(request)?)
                .map_err(crate::value_err_display)?;
        Ok(decoded.run(&ctx).map(PyLearnedRpcmci))
    })
}

// Reapply the same source-size limits on each run even when the source was decoded earlier.
fn with_source<T: Send>(
    py: Python<'_>,
    ctx: &antecedent::prelude::ExecutionContext,
    bytes: usize,
    run: impl FnOnce() -> PyResult<Result<T, RpcmciReplayError>> + Send,
) -> PyResult<Returned<T>> {
    let ceiling = antecedent::io::artifact_admission::artifact_byte_ceiling(ctx);
    if bytes > ceiling {
        return Ok((
            None,
            Some(refused(&RpcmciReplayError::Resource(format!(
                "source declaration is {bytes} bytes; the execution admits at most {ceiling} bytes"
            )))),
        ));
    }
    crate::detach_catch(py, || {
        let _decode = match ctx.acquire_admission(0, bytes as u64) {
            Ok(lease) => lease,
            Err(error) => {
                return Ok((
                    None,
                    Some(refused(&if ctx.cancellation.is_cancelled() {
                        RpcmciReplayError::Cancelled
                    } else {
                        RpcmciReplayError::Resource(error.to_string())
                    })),
                ));
            }
        };
        Ok(match run()? {
            Ok(result) => (Some(result), None),
            Err(error) => (None, Some(refused(&error))),
        })
    })
}

#[pyfunction]
#[pyo3(signature = (data, expected_identity, *, threads=None, cancel=None, memory_bytes=None))]
fn learned_rpcmci_consume(
    py: Python<'_>,
    data: &[u8],
    expected_identity: &str,
    threads: Option<u32>,
    cancel: Option<PyCancellationToken>,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
) -> PyResult<Returned<PyLearnedRpcmci>> {
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    let ctx = context(0, threads, cancel, memory_bytes);
    // The execution's admission of the bytes comes before the container is read: bytes beyond the
    // memory limit and a cancelled execution are refused as the replay refuses them.
    if let Err(error) = admit_container(data, &ctx) {
        return Ok((None, Some(refused(&error))));
    }
    let data = match open_learned_rpcmci(data) {
        Ok(family) => family,
        Err(error) => return Ok((None, Some(refused(&RpcmciReplayError::Io(error))))),
    };
    crate::detach_catch(py, || {
        Ok(match consume_learned_rpcmci(&data, expected_identity, &ctx) {
            Ok(result) => (Some(PyLearnedRpcmci(result)), None),
            Err(error) => (None, Some(refused(&error))),
        })
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PreparedPortableSearch>()?;
    module.add_function(wrap_pyfunction!(learned_rpcmci_prepare, module)?)?;
    module.add_class::<PyLearnedRpcmci>()?;
    module.add_function(wrap_pyfunction!(learned_rpcmci_run, module)?)?;
    module.add_function(wrap_pyfunction!(learned_rpcmci_consume, module)?)
}
