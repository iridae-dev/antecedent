//! Python bridge for verifying a conditional law a provider supplies.
//!
//! Python declares the law (identity, operations, parents, domains, output support, coupling)
//! as JSON and passes the provider object in. The declaration check, the probe plan, the probes
//! and the receipt are the library's: this module only wraps the provider object as a
//! [`LawExecutor`] that calls the declared operations through the GIL, and returns the verified
//! law's identity.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::analysis::interface_contract::SupportDomain;
use antecedent::contract::{
    ExternalCapability, ExternalRefusal, ExternalTrustState, LawProviderContract,
    ObservationOrigin, ProviderObjectIdentity, ProviderTrust, capability_from_name,
};
use antecedent::io::quantity_wire::DistributionMeaningWire;
use antecedent::{
    DisturbanceCoupling, LawExecutor, ProbePlan, ProviderClosedForm, ProviderFailure,
    ProviderLawDeclaration, VerifiedProviderLaw, closed_form_digest, verify_provider_law,
    verify_provider_law_with_closed_form,
};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyList;
use serde_json::Value as Json;

use crate::interrupt::callback_failure;
use crate::measurement_model_api::{
    flag, index, list, member, object, opt_text, parse, present, real, reals, text, texts, unsigned,
};
use crate::mechanism_composition_api::{parse_admission, parse_quantity};
use crate::transport_common::execution_context;

type Refused<T> = (Option<T>, Option<String>);

/// What an operation takes besides the parent columns.
#[derive(Clone, Copy)]
enum Argument<'a> {
    None,
    Reals(&'a [f64]),
    Seeds(&'a [u64]),
}

/// The provider object, called through the GIL for each operation the declaration lists. An
/// operation the declaration does not list is never looked up on the object.
struct PyExecutor {
    object: Py<PyAny>,
    declared: Vec<ExternalCapability>,
}

impl PyExecutor {
    fn call(
        &self,
        operation: ExternalCapability,
        name: &str,
        parents: &[&[f64]],
        argument: Argument<'_>,
        output: &mut [f64],
    ) -> Result<(), ProviderFailure> {
        if !self.declared.contains(&operation) {
            return Err(ProviderFailure::new(format!(
                "`{name}` is not an operation this provider declares"
            )));
        }
        Python::attach(|py| {
            let failed = |what: &str, error: PyErr| {
                let failure = callback_failure(&format!("the provider's `{name}` {what}"), error);
                ProviderFailure::new(failure.description().to_owned())
            };
            let shape =
                |detail: String| ProviderFailure::new(format!("the provider's `{name}` {detail}"));
            let columns = PyList::empty(py);
            for column in parents {
                columns
                    .append(PyArray1::from_slice(py, column))
                    .map_err(|error| failed("could not receive its parents", error))?;
            }
            let method = self
                .object
                .bind(py)
                .getattr(name)
                .map_err(|error| failed("is not available", error))?;
            let result = match argument {
                Argument::None => method.call1((columns,)),
                Argument::Reals(values) => {
                    method.call1((columns, PyArray1::from_slice(py, values)))
                }
                Argument::Seeds(seeds) => method.call1((columns, PyArray1::from_slice(py, seeds))),
            }
            .map_err(|error| failed("raised", error))?;
            let array: PyReadonlyArray1<'_, f64> = result
                .extract()
                .map_err(|error| shape(format!("must return a float64 array: {error}")))?;
            let values =
                array.as_slice().map_err(|_| shape("must return a contiguous array".to_owned()))?;
            if values.len() != output.len() {
                return Err(shape(format!(
                    "returned {} values for {} rows",
                    values.len(),
                    output.len()
                )));
            }
            output.copy_from_slice(values);
            Ok(())
        })
    }
}

impl LawExecutor for PyExecutor {
    fn mean(&self, parents: &[&[f64]], output: &mut [f64]) -> Result<(), ProviderFailure> {
        self.call(ExternalCapability::Mean, "mean", parents, Argument::None, output)
    }

    fn sample(
        &self,
        parents: &[&[f64]],
        seeds: &[u64],
        output: &mut [f64],
    ) -> Result<(), ProviderFailure> {
        self.call(ExternalCapability::Sample, "sample", parents, Argument::Seeds(seeds), output)
    }

    fn cdf(
        &self,
        parents: &[&[f64]],
        values: &[f64],
        output: &mut [f64],
    ) -> Result<(), ProviderFailure> {
        self.call(ExternalCapability::Cdf, "cdf", parents, Argument::Reals(values), output)
    }

    fn quantile(
        &self,
        parents: &[&[f64]],
        probabilities: &[f64],
        output: &mut [f64],
    ) -> Result<(), ProviderFailure> {
        self.call(
            ExternalCapability::Quantile,
            "quantile",
            parents,
            Argument::Reals(probabilities),
            output,
        )
    }

    fn log_probability(
        &self,
        parents: &[&[f64]],
        values: &[f64],
        output: &mut [f64],
    ) -> Result<(), ProviderFailure> {
        self.call(
            ExternalCapability::LogProbability,
            "log_probability",
            parents,
            Argument::Reals(values),
            output,
        )
    }
}

// ---------------------------------------------------------------------------
// Declarations, plans and closed forms as JSON.
// ---------------------------------------------------------------------------

fn parse_support(value: &Json) -> PyResult<SupportDomain> {
    let map = object(value, "support")?;
    match text(map, "kind")?.as_str() {
        "real" => Ok(SupportDomain::Real),
        "non_negative" => Ok(SupportDomain::NonNegative),
        "binary" => Ok(SupportDomain::Binary),
        "interval" => Ok(SupportDomain::interval(real(map, "lower")?, real(map, "upper")?)),
        "categorical" => Ok(SupportDomain::Categorical { levels: texts(map, "levels")? }),
        other => Err(crate::value_err(format!("unknown support kind `{other}`"))),
    }
}

fn parse_declaration(text_json: &str) -> PyResult<ProviderLawDeclaration> {
    let value = parse(text_json, "provider law declaration")?;
    let map = object(&value, "provider law declaration")?;
    let identity = object(member(map, "identity")?, "provider identity")?;
    let meaning: DistributionMeaningWire =
        serde_json::from_value(Json::String(text(map, "meaning")?))
            .map_err(|error| crate::value_err(format!("invalid distribution meaning: {error}")))?;
    let mut capabilities = Vec::new();
    for name in texts(map, "operations")? {
        capabilities.push(
            capability_from_name(&name)
                .ok_or_else(|| crate::value_err(format!("unknown provider operation `{name}`")))?,
        );
    }
    let coupling = DisturbanceCoupling::from_name(&text(map, "coupling")?)
        .ok_or_else(|| crate::value_err("unknown disturbance coupling"))?;
    let residual_reference = match present(map, "residual_reference") {
        None => None,
        Some(_) => Some(reals(map, "residual_reference")?),
    };
    Ok(ProviderLawDeclaration {
        contract: LawProviderContract {
            identity: ProviderObjectIdentity {
                provider_id: text(identity, "provider_id")?,
                object_id: text(identity, "object_id")?,
                version_id: text(identity, "version_id")?,
                snapshot_id: text(identity, "snapshot_id")?,
                request_id: text(identity, "request_id")?,
            },
            quantities: list(map, "quantities")?
                .iter()
                .map(parse_quantity)
                .collect::<PyResult<Vec<_>>>()?,
            meaning: meaning.into(),
            capabilities,
        },
        parents: texts(map, "parents")?,
        parent_domains: list(map, "parent_domains")?
            .iter()
            .map(parse_support)
            .collect::<PyResult<Vec<_>>>()?,
        output_support: parse_support(member(map, "output_support")?)?,
        integer_valued: flag(map, "integer_valued")?,
        atoms: reals(map, "atoms")?,
        coupling,
        residual_reference,
        closed_form_digest: opt_text(map, "closed_form_digest")?,
        invariance: list(map, "invariance")?
            .iter()
            .map(parse_admission)
            .collect::<PyResult<Vec<_>>>()?,
    })
}

fn parse_plan(text_json: &str) -> PyResult<ProbePlan> {
    let value = parse(text_json, "probe plan")?;
    let map = object(&value, "probe plan")?;
    let range = reals(map, "probe_range")?;
    let &[lower, upper] = range.as_slice() else {
        return Err(crate::value_err("the probe range is a (lower, upper) pair"));
    };
    Ok(ProbePlan::new(
        index(map, "points_per_parent")?,
        index(map, "draws")?,
        unsigned(map, "seed")?,
    )
    .with_corners(index(map, "corners")?)
    .with_levels(index(map, "levels")?)
    .with_standard_errors(real(map, "standard_errors")?)
    .with_tolerance(real(map, "tolerance")?)
    .with_probe_range(lower, upper))
}

/// The closed form from its JSON text. A form that describes no law is a refusal, not an
/// error of the argument's shape.
fn parse_form(text_json: &str) -> PyResult<Result<ProviderClosedForm, ExternalRefusal>> {
    let value = parse(text_json, "closed form")?;
    let map = object(&value, "closed form")?;
    match text(map, "kind")?.as_str() {
        "linear_gaussian" => Ok(ProviderClosedForm::linear_gaussian(
            real(map, "intercept")?,
            &reals(map, "coefficients")?,
            real(map, "residual_variance")?,
        )),
        "finite_table" => {
            let mut rows = Vec::new();
            for row in list(map, "rows")? {
                let row = object(row, "table row")?;
                rows.push((texts(row, "parents")?, reals(row, "probabilities")?));
            }
            Ok(ProviderClosedForm::finite_table(&texts(map, "levels")?, &rows))
        }
        other => Err(crate::value_err(format!("unknown closed form kind `{other}`"))),
    }
}

fn refusal_json(refusal: &ExternalRefusal) -> String {
    crate::bridge::external_refusal_json(refusal)
}

// ---------------------------------------------------------------------------
// The verified law.
// ---------------------------------------------------------------------------

/// A provider's law and the receipt the library produced by running it.
#[pyclass(name = "VerifiedProviderLaw", skip_from_py_object)]
pub(crate) struct PyVerifiedProviderLaw {
    pub(crate) inner: VerifiedProviderLaw,
}

#[pymethods]
impl PyVerifiedProviderLaw {
    /// The canonical digest of the declaration the receipt covers.
    #[getter]
    fn declaration_digest(&self) -> String {
        self.inner.declaration_digest().to_owned()
    }

    /// The canonical digest of the receipt.
    #[getter]
    fn receipt_digest(&self) -> String {
        self.inner.receipt_digest().to_owned()
    }

    /// `(provider_id, object_id, version_id, snapshot_id, request_id)`.
    #[getter]
    fn provider_identity(&self) -> (String, String, String, String, String) {
        let identity = self.inner.provider_identity();
        (
            identity.provider_id.clone(),
            identity.object_id.clone(),
            identity.version_id.clone(),
            identity.snapshot_id.clone(),
            identity.request_id.clone(),
        )
    }

    /// The trust the receipt grants this declaration, in its canonical spelling.
    #[getter]
    fn trust(&self) -> &'static str {
        if self.inner.trust().verifies_conditional_law(self.inner.declaration()) {
            ProviderTrust::ExactRequestVerified.as_wire()
        } else {
            ProviderTrust::Unverified.as_wire()
        }
    }

    /// Who produced the observations the receipt records: `library_run` when the library ran
    /// the provider, `caller_reported` when the caller reported them, `none` when the receipt
    /// covers no observation of this declaration.
    #[getter]
    fn observation_origin(&self) -> &'static str {
        let origin = match self.inner.trust() {
            ExternalTrustState::ExactRequestVerified(receipt) => {
                receipt.observation_origin_of(self.inner.declaration())
            }
            _ => None,
        };
        if origin == Some(ObservationOrigin::LibraryRun) {
            "library_run"
        } else if origin == Some(ObservationOrigin::CallerReported) {
            "caller_reported"
        } else {
            "none"
        }
    }

    /// Run the probes again for a re-presented provider: the declaration must be this law's
    /// own (a changed declared field is refused), and the provider is verified afresh under the
    /// plan. Returns the new verified law, or the refusal as JSON.
    #[pyo3(signature = (declaration_json, provider, plan_json, *, seed=1, memory_bytes=None, cancel=None))]
    #[allow(clippy::too_many_arguments)]
    fn reverify(
        &self,
        py: Python<'_>,
        declaration_json: &str,
        provider: Py<PyAny>,
        plan_json: &str,
        seed: u64,
        memory_bytes: Option<u64>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<PyVerifiedProviderLaw>> {
        let declaration = parse_declaration(declaration_json)?;
        let plan = parse_plan(plan_json)?;
        let executor: Arc<dyn LawExecutor> = Arc::new(PyExecutor {
            object: provider,
            declared: declaration.contract.capabilities.clone(),
        });
        let law = self.inner.clone();
        let outcome = crate::detach_catch(py, move || {
            let ctx = execution_context(seed, memory_bytes, cancel);
            Ok(law.reverify(&declaration, executor, &plan, &ctx))
        })?;
        Ok(match outcome {
            Ok(inner) => (Some(PyVerifiedProviderLaw { inner }), None),
            Err(refusal) => (None, Some(refusal_json(&refusal))),
        })
    }
}

/// The declaration's digest, or the refusal of an invalid declaration as JSON.
#[pyfunction]
fn provider_law_declaration_digest(declaration_json: &str) -> PyResult<Refused<String>> {
    let declaration = parse_declaration(declaration_json)?;
    Ok(match declaration.validate() {
        Ok(()) => (Some(declaration.digest()), None),
        Err(error) => (None, Some(refusal_json(&error.to_refusal()))),
    })
}

/// The digest of a closed form, or the refusal of a form that describes no law as JSON.
#[pyfunction]
fn provider_law_closed_form_digest(form_json: &str) -> PyResult<Refused<String>> {
    Ok(match parse_form(form_json)? {
        Ok(form) => (Some(closed_form_digest(&form)), None),
        Err(refusal) => (None, Some(refusal_json(&refusal))),
    })
}

/// Verify a provider's conditional law by running the provider object under the probe plan.
/// Returns the verified law, or the refusal as JSON.
#[pyfunction]
#[pyo3(signature = (declaration_json, provider, plan_json, closed_form_json=None, *, seed=1, memory_bytes=None, cancel=None))]
#[allow(clippy::too_many_arguments)]
fn provider_law_verify(
    py: Python<'_>,
    declaration_json: &str,
    provider: Py<PyAny>,
    plan_json: &str,
    closed_form_json: Option<&str>,
    seed: u64,
    memory_bytes: Option<u64>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<Refused<PyVerifiedProviderLaw>> {
    let declaration = parse_declaration(declaration_json)?;
    let plan = parse_plan(plan_json)?;
    let form = match closed_form_json {
        None => None,
        Some(text_json) => match parse_form(text_json)? {
            Ok(form) => Some(form),
            Err(refusal) => return Ok((None, Some(refusal_json(&refusal)))),
        },
    };
    let executor: Arc<dyn LawExecutor> = Arc::new(PyExecutor {
        object: provider,
        declared: declaration.contract.capabilities.clone(),
    });
    let outcome = crate::detach_catch(py, move || {
        let ctx = execution_context(seed, memory_bytes, cancel);
        Ok(match &form {
            Some(form) => {
                verify_provider_law_with_closed_form(&declaration, executor, form, &plan, &ctx)
            }
            None => verify_provider_law(&declaration, executor, &plan, &ctx),
        })
    })?;
    Ok(match outcome {
        Ok(inner) => (Some(PyVerifiedProviderLaw { inner }), None),
        Err(refusal) => (None, Some(refusal_json(&refusal))),
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyVerifiedProviderLaw>()?;
    module.add_function(wrap_pyfunction!(provider_law_declaration_digest, module)?)?;
    module.add_function(wrap_pyfunction!(provider_law_closed_form_digest, module)?)?;
    module.add_function(wrap_pyfunction!(provider_law_verify, module)?)?;
    Ok(())
}
