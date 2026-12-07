//! Source-bound measured eleven-dimensional Bayesian lifecycle and unchanged internal candidates.
use antecedent::analysis::kernel_programs::nested_markov::MeasuredPosteriorStep;
use antecedent::estimate::nested_markov_bayesian::{Options, Prior};
use antecedent::estimate::nested_markov_binary::{
    AdmgDeclaration, FitOptions, NestedMarkovInput, Regime, RegimeCounts,
};
use antecedent::io::IoError;
use antecedent::io::nested_markov_bayesian_artifact::{Artifact, Expectation, Limits};
use antecedent::reason::reason_code;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

type RegimeTuple = (Option<Vec<usize>>, Vec<usize>, Vec<f64>);
fn declared_input(
    variables: Vec<String>,
    directed: Vec<(usize, usize)>,
    bidirected: Vec<(usize, usize)>,
    regimes: Vec<RegimeTuple>,
) -> NestedMarkovInput {
    NestedMarkovInput {
        graph: AdmgDeclaration { variables, directed, bidirected },
        regimes: regimes
            .into_iter()
            .map(|(fixed, levels, cells)| RegimeCounts {
                regime: fixed.map_or(Regime::Observational, Regime::Interventional),
                levels,
                cells,
            })
            .collect(),
    }
}
fn declared_prior(alpha: Vec<f64>, beta: Vec<f64>) -> PyResult<Prior> {
    let invalid = |name: &str| {
        crate::with_reason_code(
            crate::value_err(format!(
                "nested_markov.bayesian_invalid_prior: eleven {name} shapes required"
            )),
            reason_code!("invalid_argument"),
        )
    };
    Ok(Prior {
        alpha: alpha.try_into().map_err(|_| invalid("alpha"))?,
        beta: beta.try_into().map_err(|_| invalid("beta"))?,
    })
}
fn python_sampler(seed: u64) -> Options {
    Options {
        chains: 4,
        warmup: 2048,
        draws: 4096,
        max_proposals: 5_000_000,
        seed,
        credible_mass: 0.95,
    }
}
fn error(e: IoError) -> PyErr {
    match e {
        IoError::Refused { code, message } if code == reason_code!("invalid_argument") => {
            crate::value_err_code(code, message)
        }
        IoError::Refused { code, message } => crate::refusal(code, message),
        other => crate::with_reason_code(
            crate::value_err(other.to_string()),
            reason_code!("invalid_argument"),
        ),
    }
}
#[pyclass(name = "NativeNestedMarkovPosteriorCandidate", frozen)]
struct Candidate {
    artifact: Artifact,
    bytes: Vec<u8>,
    identity: String,
}
impl Candidate {
    fn from_artifact(artifact: Artifact) -> PyResult<Self> {
        let o = &artifact.options;
        if o.chains != 4
            || o.warmup != 2048
            || o.draws != 4096
            || o.max_proposals != 5_000_000
            || o.credible_mass.to_bits() != 0.95_f64.to_bits()
        {
            return Err(crate::refusal(
                reason_code!("route_not_supported"),
                "nested_markov.bayesian_sampler_scope: artifact is not the fixed Python sampler",
            ));
        }
        let bytes = artifact.export().map_err(error)?;
        let identity = antecedent::identity::blake3_hex(&bytes);
        Ok(Self { artifact, bytes, identity })
    }
}
#[pymethods]
impl Candidate {
    #[getter]
    fn identity(&self) -> &str {
        &self.identity
    }
    fn payload(&self) -> PyResult<String> {
        serde_json::to_string(&self.artifact).map_err(|e| crate::value_err(e.to_string()))
    }
    fn export<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.bytes)
    }
}
#[pyfunction]
#[allow(
    clippy::too_many_arguments,
    reason = "typed graph/regime and named prior converted at the binding boundary"
)]
fn nested_markov_posterior_candidate(
    py: Python<'_>,
    variables: Vec<String>,
    directed: Vec<(usize, usize)>,
    bidirected: Vec<(usize, usize)>,
    regimes: Vec<RegimeTuple>,
    max_iterations: usize,
    tolerance: f64,
    alpha: Vec<f64>,
    beta: Vec<f64>,
    seed: u64,
) -> PyResult<Candidate> {
    let input = declared_input(variables, directed, bidirected, regimes);
    let options = FitOptions { max_iterations, tolerance, ..FitOptions::default() };
    let prior = declared_prior(alpha, beta)?;
    let sampler = python_sampler(seed);
    let ctx = crate::execution_api::context(0);
    crate::detach_catch(py, move || {
        let compiled = antecedent::Study::compile_nested_markov_posterior(
            input, options, prior, sampler, &ctx,
        )
        .map_err(crate::py_err)?;
        Candidate::from_artifact(compiled.fit(&ctx).map_err(error)?)
    })
}
#[pyfunction]
fn consume_nested_markov_posterior_candidate(
    py: Python<'_>,
    bytes: &[u8],
    expected_identity: &str,
) -> PyResult<Candidate> {
    if bytes.len() > crate::bridge::MAX_DECLARED_ARTIFACT_BYTES {
        return Err(crate::with_reason_code(
            crate::value_err("nested_markov.bayesian_artifact_limits: candidate byte bound"),
            reason_code!("invalid_argument"),
        ));
    }
    if antecedent::identity::blake3_hex(bytes) != expected_identity {
        return Err(crate::with_reason_code(
            crate::value_err(
                "nested_markov.bayesian_identity_mismatch: candidate identity differs from expected",
            ),
            reason_code!("invalid_argument"),
        ));
    }
    let ctx = crate::execution_api::context(0);
    crate::detach_catch(py, move || {
        Candidate::from_artifact(
            Artifact::consume(bytes, &Expectation::default(), Limits::default(), &ctx)
                .map_err(error)?,
        )
    })
}
#[pyfunction]
#[pyo3(signature=(variables,directed,bidirected,regimes,max_iterations,tolerance,alpha,beta,seed,*,memory_limit_bytes=None,cancel=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "typed graph/regime and named prior converted at the binding boundary"
)]
fn nested_markov_posterior_measured(
    py: Python<'_>,
    variables: Vec<String>,
    directed: Vec<(usize, usize)>,
    bidirected: Vec<(usize, usize)>,
    regimes: Vec<RegimeTuple>,
    max_iterations: usize,
    tolerance: f64,
    alpha: Vec<f64>,
    beta: Vec<f64>,
    seed: u64,
    memory_limit_bytes: Option<u64>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<crate::measured_inference_api::NativeMeasuredInference> {
    crate::measured_inference_api::before_work(
        0,
        crate::bridge::MAX_DECLARED_ARTIFACT_BYTES,
        memory_limit_bytes,
        cancel.as_ref(),
    )?;
    let ctx = crate::measured_inference_api::context(0, memory_limit_bytes, cancel);
    let input = declared_input(variables, directed, bidirected, regimes);
    let options = FitOptions { max_iterations, tolerance, ..FitOptions::default() };
    let prior = declared_prior(alpha, beta)?;
    let sampler = python_sampler(seed);
    crate::detach_catch(py, move || {
        let compiled = antecedent::Study::compile_nested_markov_posterior(
            input, options, prior, sampler, &ctx,
        )
        .map_err(crate::py_err)?;
        let (_, measured) = compiled.measure(&ctx).map_err(error)?;
        crate::measured_inference_api::NativeMeasuredInference::from_io(measured)
    })
}
type PosteriorStepWire = (
    Option<String>,
    Option<Py<PyBytes>>,
    Option<crate::measured_inference_api::NativeMeasuredInference>,
    Option<String>,
);
/// Run at most `work` chains of the declared posterior not yet held by the retained
/// `deliveries` (`(bytes, identity)` pairs). Returns the pending state and its report, or the
/// measured posterior, or the refusal.
#[pyfunction]
#[pyo3(signature=(variables,directed,bidirected,regimes,max_iterations,tolerance,alpha,beta,seed,work,implementation,*,deliveries=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "typed graph/regime and named prior converted at the binding boundary"
)]
fn nested_markov_posterior_step(
    py: Python<'_>,
    variables: Vec<String>,
    directed: Vec<(usize, usize)>,
    bidirected: Vec<(usize, usize)>,
    regimes: Vec<RegimeTuple>,
    max_iterations: usize,
    tolerance: f64,
    alpha: Vec<f64>,
    beta: Vec<f64>,
    seed: u64,
    work: u64,
    implementation: [u8; 32],
    deliveries: Option<Vec<(Bound<'_, PyBytes>, String)>>,
) -> PyResult<PosteriorStepWire> {
    let input = declared_input(variables, directed, bidirected, regimes);
    let options = FitOptions { max_iterations, tolerance, ..FitOptions::default() };
    let prior = declared_prior(alpha, beta)?;
    let sampler = python_sampler(seed);
    let held: Vec<(Vec<u8>, String)> = deliveries
        .unwrap_or_default()
        .into_iter()
        .map(|(bytes, identity)| (bytes.as_bytes().to_vec(), identity))
        .collect();
    let ctx = crate::execution_api::context(0);
    let outcome = crate::detach_catch(py, move || {
        let compiled = antecedent::Study::compile_nested_markov_posterior(
            input, options, prior, sampler, &ctx,
        )
        .map_err(crate::py_err)?;
        let retained: Vec<(&[u8], &str)> =
            held.iter().map(|(bytes, identity)| (bytes.as_slice(), identity.as_str())).collect();
        let eligibility = compiled.checkpoint_eligibility();
        match compiled.advance_measured(work, &implementation, &retained, &ctx) {
            Ok(step) => Ok(Ok((eligibility, step))),
            Err(e) => crate::cpdag_scenario_api::unit_refusal(e).map(Err),
        }
    })?;
    Ok(match outcome {
        Ok((eligibility, MeasuredPosteriorStep::Pending(pending))) => {
            let mut report = crate::cpdag_scenario_api::eligibility_json(&eligibility);
            report["identity"] = pending.identity.into();
            report["completed"] = pending.completed.into();
            report["total"] = pending.total.into();
            (Some(report.to_string()), Some(PyBytes::new(py, &pending.bytes).unbind()), None, None)
        }
        Ok((eligibility, MeasuredPosteriorStep::Complete(artifact, measured))) => {
            let mut report = crate::cpdag_scenario_api::eligibility_json(&eligibility);
            report["completed"] = artifact.options.chains.into();
            report["total"] = artifact.options.chains.into();
            let measured = crate::measured_inference_api::NativeMeasuredInference::from_io(measured)?;
            (Some(report.to_string()), None, Some(measured), None)
        }
        Err(refusal) => (None, None, None, Some(refusal)),
    })
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Candidate>()?;
    module.add_function(wrap_pyfunction!(nested_markov_posterior_candidate, module)?)?;
    module.add_function(wrap_pyfunction!(consume_nested_markov_posterior_candidate, module)?)?;
    module.add_function(wrap_pyfunction!(nested_markov_posterior_measured, module)?)?;
    module.add_function(wrap_pyfunction!(nested_markov_posterior_step, module)?)?;
    Ok(())
}
