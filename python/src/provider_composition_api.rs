//! A verified provider law placed in a composed model.
//!
//! Python declares the linear-Gaussian mechanisms, the graph, and for every provider law the
//! mechanism it is placed as (the quantity produced and the quantities consumed) with the
//! verified law itself. The checks that the law is exact-request verified for this provider
//! object, the declared-operation rule, the region checks, the plan identity and every
//! refusal are Rust's; a refusal comes back as structured JSON for the Python layer to raise.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::mechanism_composition::{
    PreparedProviderComposition, ProviderCompositionRequest, ProviderLawInput,
    ProviderLawOperation, ProviderLawOrigin,
};
use antecedent::contract::{ExternalTrustState, ProviderObjectIdentity};
use antecedent::scientific::MechanismForm;
use antecedent::{MechanismCompositionRefusal, StudyBuilder};
use pyo3::prelude::*;
use serde_json::{Map, Value as Json, json};

use crate::measurement_model_api::{flag, list, member, object, parse, text};
use crate::mechanism_composition_api::{
    PreparedCompositionHandle, parse_admission, parse_contrast, parse_declaration,
    parse_dependence, parse_interventions, parse_mechanism, refusal_json,
};
use crate::provider_law_api::PyVerifiedProviderLaw;
use crate::transport_common::execution_context;

type Refused<T> = (Option<T>, Option<String>);
type SampleTable = (Vec<String>, Vec<Vec<f64>>, String);

fn refused<T>(refusal: &MechanismCompositionRefusal) -> Refused<T> {
    (None, Some(refusal_json(refusal)))
}

fn identity_of(map: &Map<String, Json>) -> PyResult<ProviderObjectIdentity> {
    Ok(ProviderObjectIdentity {
        provider_id: text(map, "provider_id")?,
        object_id: text(map, "object_id")?,
        version_id: text(map, "version_id")?,
        snapshot_id: text(map, "snapshot_id")?,
        request_id: text(map, "request_id")?,
    })
}

fn identity_json(identity: &ProviderObjectIdentity) -> Json {
    json!({
        "provider_id": identity.provider_id,
        "object_id": identity.object_id,
        "version_id": identity.version_id,
        "snapshot_id": identity.snapshot_id,
        "request_id": identity.request_id,
    })
}

fn form_json(form: &MechanismForm) -> String {
    match form {
        MechanismForm::LinearGaussian { intercept, sigma, coefficients } => json!({
            "kind": "linear_gaussian",
            "intercept": intercept,
            "sigma": sigma,
            "coefficients": coefficients,
        })
        .to_string(),
        MechanismForm::Tabular { levels, rows } => json!({
            "kind": "tabular",
            "levels": levels,
            "rows": rows.iter().map(|row| json!({
                "parent_levels": &row.parent_levels,
                "probabilities": &row.probabilities,
            })).collect::<Vec<_>>(),
        })
        .to_string(),
    }
}

fn origin_json(origin: &ProviderLawOrigin) -> Json {
    json!({
        "variable": origin.variable,
        "identity": identity_json(&origin.identity),
        "declaration_digest": origin.declaration_digest,
        "receipt_digest": origin.receipt_digest,
        "trust": match origin.trust {
            ExternalTrustState::ExactRequestVerified(_) => "exact_request_verified",
            _ => "other",
        },
        "meaning": format!("{:?}", origin.meaning),
        "operations": origin.operations,
    })
}

fn operation(name: &str) -> PyResult<ProviderLawOperation> {
    Ok(match name {
        "mean" => ProviderLawOperation::Mean,
        "cdf" => ProviderLawOperation::Cdf,
        "quantile" => ProviderLawOperation::Quantile,
        "log_probability" => ProviderLawOperation::LogProbability,
        other => {
            return Err(crate::value_err(format!(
                "unknown operation `{other}`; use mean, cdf, quantile or log_probability"
            )));
        }
    })
}

fn borrowed(pairs: &[(String, f64)]) -> Vec<(&str, f64)> {
    pairs.iter().map(|(name, value)| (name.as_str(), *value)).collect()
}

fn parse_request(
    value: &Json,
    laws: &[PyRef<'_, PyVerifiedProviderLaw>],
) -> PyResult<ProviderCompositionRequest> {
    let map = object(value, "provider composition")?;
    let mechanisms =
        list(map, "mechanisms")?.iter().map(parse_mechanism).collect::<PyResult<Vec<_>>>()?;
    let mut provider_laws = Vec::new();
    for entry in list(map, "provider_laws")? {
        let item = object(entry, "provider law")?;
        let position = usize::try_from(crate::measurement_model_api::unsigned(item, "law")?)
            .ok()
            .filter(|position| *position < laws.len())
            .ok_or_else(|| crate::value_err("a provider law names a law that was not supplied"))?;
        let law = laws[position].inner.clone();
        let declaration = parse_declaration(member(item, "declaration")?)?;
        let mut input = ProviderLawInput::for_law(declaration, law);
        if let Some(expected) = crate::measurement_model_api::present(item, "expected_identity") {
            input.expected_identity = identity_of(object(expected, "expected identity")?)?;
        }
        provider_laws.push(input);
    }
    let mut edges = Vec::new();
    for entry in list(map, "edges")? {
        let pair = entry
            .as_array()
            .filter(|pair| pair.len() == 2)
            .and_then(|pair| Some((pair[0].as_str()?, pair[1].as_str()?)))
            .ok_or_else(|| crate::value_err("`edges` holds an entry that is not a name pair"))?;
        edges.push((pair.0.to_owned(), pair.1.to_owned()));
    }
    Ok(ProviderCompositionRequest {
        target_population_id: text(map, "target_population_id")?,
        target_regime_id: text(map, "target_regime_id")?,
        mechanisms,
        provider_laws,
        edges,
        admissions: list(map, "admissions")?
            .iter()
            .map(parse_admission)
            .collect::<PyResult<Vec<_>>>()?,
        dependence: parse_dependence(member(map, "dependence")?)?,
        admit_declared_mechanisms: flag(map, "admit_declared_mechanisms")?,
    })
}

/// A prepared composition of linear-Gaussian mechanisms and verified provider laws.
#[pyclass(name = "PreparedProviderCompositionHandle", skip_from_py_object)]
pub(crate) struct PreparedProviderCompositionHandle {
    inner: PreparedProviderComposition,
}

#[pymethods]
impl PreparedProviderCompositionHandle {
    /// Canonical identity of the plan (declaration and receipt digests included).
    fn plan_identity(&self) -> String {
        self.inner.plan_identity_hex()
    }

    /// Identity of the whole composition, the numbers of every linear mechanism included.
    fn identity(&self) -> String {
        self.inner.identity_hex().to_owned()
    }

    /// Variables in canonical order.
    fn variables(&self) -> Vec<String> {
        self.inner.variables().to_vec()
    }

    /// The variables produced by a provider law.
    fn provider_variables(&self) -> Vec<String> {
        self.inner.provider_variables().into_iter().map(str::to_owned).collect()
    }

    /// What a result says about each provider law, as JSON.
    fn provider_origins(&self) -> String {
        Json::Array(self.inner.provider_origins().iter().map(origin_json).collect()).to_string()
    }

    /// Draws under hard interventions (`[]` for observation): variables and columns, with the
    /// provider origins and the plan identity.
    #[pyo3(signature = (interventions_json, n_rows, seed, *, cancel=None, memory_limit_bytes=None))]
    fn sample(
        &self,
        interventions_json: &str,
        n_rows: usize,
        seed: u64,
        cancel: Option<crate::PyCancellationToken>,
        memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
    ) -> PyResult<Refused<SampleTable>> {
        let interventions = parse_interventions(&parse(interventions_json, "interventions")?)?;
        let ctx =
            execution_context(seed, memory_limit_bytes.map(crate::bridge::Limit::get), cancel);
        crate::catch_ffi(|| {
            Ok(match self.inner.sample_in(&borrowed(&interventions), n_rows, &ctx) {
                Ok(sample) => (
                    Some((
                        sample.table.variables,
                        sample.table.columns,
                        Json::Array(sample.providers.iter().map(origin_json).collect()).to_string(),
                    )),
                    None,
                ),
                Err(refusal) => refused(&refusal),
            })
        })
    }

    /// The Monte Carlo mean of `outcome` under interventions, as JSON.
    #[pyo3(signature = (outcome, interventions_json, n_rows, seed, *, cancel=None, memory_limit_bytes=None))]
    fn interventional_mean(
        &self,
        outcome: &str,
        interventions_json: &str,
        n_rows: usize,
        seed: u64,
        cancel: Option<crate::PyCancellationToken>,
        memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
    ) -> PyResult<Refused<String>> {
        let interventions = parse_interventions(&parse(interventions_json, "interventions")?)?;
        let ctx =
            execution_context(seed, memory_limit_bytes.map(crate::bridge::Limit::get), cancel);
        crate::catch_ffi(|| {
            Ok(
                match self.inner.interventional_mean_in(
                    outcome,
                    &borrowed(&interventions),
                    n_rows,
                    &ctx,
                ) {
                    Ok(done) => (
                        Some(
                            json!({
                                "mean": done.mean,
                                "standard_error": done.standard_error,
                                "draws": done.draws,
                                "providers": done.providers.iter().map(origin_json).collect::<Vec<_>>(),
                                "plan_identity": done.plan_identity,
                            })
                            .to_string(),
                        ),
                        None,
                    ),
                    Err(refusal) => refused(&refusal),
                },
            )
        })
    }

    /// One declared operation of one law at stated parent values and arguments.
    #[pyo3(signature = (variable, operation_name, parents_json, arguments, *, cancel=None))]
    fn conditional(
        &self,
        variable: &str,
        operation_name: &str,
        parents_json: &str,
        arguments: Vec<f64>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<Vec<f64>>> {
        let op = operation(operation_name)?;
        let parents = parse_interventions(&parse(parents_json, "parents")?)?;
        let ctx = execution_context(0, None, cancel);
        crate::catch_ffi(|| {
            Ok(
                match self.inner.conditional_in(variable, op, &borrowed(&parents), &arguments, &ctx)
                {
                    Ok(values) => (Some(values), None),
                    Err(refusal) => refused(&refusal),
                },
            )
        })
    }

    /// The counterfactual row of a factual row under interventions.
    #[pyo3(signature = (factual_json, interventions_json, *, cancel=None))]
    fn counterfactual(
        &self,
        factual_json: &str,
        interventions_json: &str,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<Vec<(String, f64)>>> {
        let factual = parse_interventions(&parse(factual_json, "factual")?)?;
        let interventions = parse_interventions(&parse(interventions_json, "interventions")?)?;
        let ctx = execution_context(0, None, cancel);
        crate::catch_ffi(|| {
            Ok(
                match self.inner.counterfactual_in(
                    &borrowed(&factual),
                    &borrowed(&interventions),
                    &ctx,
                ) {
                    Ok(row) => (Some(row), None),
                    Err(refusal) => refused(&refusal),
                },
            )
        })
    }

    /// The Monte Carlo interval of a contrast, as the interval wire.
    #[pyo3(signature = (contrast_json, level, *, draws=None, cancel=None))]
    fn interval(
        &self,
        contrast_json: &str,
        level: f64,
        draws: Option<usize>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<String>> {
        let contrast = parse_contrast(&parse(contrast_json, "contrast")?)?;
        let mut ctx = execution_context(0, None, cancel);
        if let Some(draws) = draws {
            ctx = ctx.with_composition_interval_draws(draws);
        }
        crate::catch_ffi(|| {
            Ok(match self.inner.interval_in(&contrast, level, &ctx) {
                Ok(interval) => {
                    let mut wire: Json = serde_json::from_str(
                        &crate::mechanism_composition_api::interval_json(&interval),
                    )
                    .unwrap_or_else(|_| json!({}));
                    if let Json::Object(fields) = &mut wire {
                        fields.insert("method".into(), json!(interval.method.as_str()));
                        fields.insert("premise".into(), json!(interval.premise.kind()));
                    }
                    (Some(wire.to_string()), None)
                }
                Err(refusal) => refused(&refusal),
            })
        })
    }

    /// The closed form the law of `variable` was verified against, as JSON.
    fn closed_form(&self, variable: &str) -> PyResult<Refused<String>> {
        crate::catch_ffi(|| {
            Ok(match self.inner.closed_form(variable) {
                Ok(form) => (Some(form_json(&form)), None),
                Err(refusal) => refused(&refusal),
            })
        })
    }

    /// The composition rebuilt from closed forms alone. Refused when a law has no verified
    /// form, and refused when every law has one because the result would carry no provider
    /// identity.
    #[pyo3(name = "into_closed_form_composition")]
    fn closed_form_composition(&self) -> PyResult<Refused<PreparedCompositionHandle>> {
        crate::catch_ffi(|| {
            Ok(match self.inner.into_closed_form_composition() {
                Ok(inner) => (Some(PreparedCompositionHandle { inner }), None),
                Err(refusal) => refused(&refusal),
            })
        })
    }
}

/// Prepare a composition of linear-Gaussian mechanisms and verified provider laws.
#[pyfunction]
#[pyo3(signature = (request_json, laws, *, cancel=None, memory_limit_bytes=None))]
fn provider_composition_prepare(
    request_json: &str,
    laws: Vec<PyRef<'_, PyVerifiedProviderLaw>>,
    cancel: Option<crate::PyCancellationToken>,
    memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
) -> PyResult<Refused<PreparedProviderCompositionHandle>> {
    let request = parse_request(&parse(request_json, "provider composition")?, &laws)?;
    let ctx = execution_context(0, memory_limit_bytes.map(crate::bridge::Limit::get), cancel);
    crate::catch_ffi(|| {
        Ok(match StudyBuilder::provider_composition(&request, &ctx) {
            Ok(inner) => (Some(PreparedProviderCompositionHandle { inner }), None),
            Err(refusal) => refused(&refusal),
        })
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PreparedProviderCompositionHandle>()?;
    module.add_function(wrap_pyfunction!(provider_composition_prepare, module)?)?;
    Ok(())
}
