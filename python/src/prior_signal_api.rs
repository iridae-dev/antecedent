//! Original posterior artifacts through the checked prior/future-signal adapter.
use crate::bridge::{RefusalJson, check_declared_len, check_declared_size, external_refusal_json};
use crate::value_err;
use antecedent::analysis::design_ranking::{
    DesignRankingRequestWire, PriorDeclWire, ProviderDeclWire,
};
use antecedent::analysis::input_decision_programs::{
    TerminalError, compile_prior_signal_adaptation,
};
use antecedent::design::DecisionPrior;
use antecedent::design::prior_signal::{
    CandidateSignalPrior, CandidateSignalSource, NativeSignalFamily, PriorSignalRequest,
    PriorSourceInput, SourceToTarget, TransportPolicyDecl,
};
use antecedent::io::{
    EncodedArtifact, EstimandFingerprint, PosteriorQuantityWire, PriorCatalog, PriorSourceRef,
    TargetDesign, decode_posterior_artifact,
};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SourceWire {
    artifact_id: String,
    quantity: String,
    source_population: String,
    lineage: Vec<String>,
    observation_ids: Vec<String>,
    weight: f64,
    prior_strength: f64,
    conflict_shrinkage: f64,
    intercept: f64,
    slope: f64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RequestWire {
    prior_id: String,
    target_population: String,
    transport_policy_id: Option<String>,
    sources: Vec<SourceWire>,
    resolution: usize,
    candidate_observation_ids: Vec<String>,
    query_kind: String,
    treatment: String,
    outcome: String,
    variables: Vec<String>,
    signal: ProviderDeclWire,
    state: antecedent::io::quantity_wire::ScientificQuantityWire,
}

/// Immutable adapter result: the posterior rows are never supplied back from Python.
#[pyclass(frozen, skip_from_py_object)]
pub(crate) struct CheckedPriorSignal {
    adapted: CandidateSignalPrior,
    family: NativeSignalFamily,
    state: antecedent::io::quantity_wire::ScientificQuantityWire,
    observations: Vec<String>,
    source_digests: Vec<String>,
    #[pyo3(get)]
    diagnostics_json: String,
}

impl CheckedPriorSignal {
    pub(crate) fn bind(&self, request: &mut DesignRankingRequestWire) -> Result<(), String> {
        if !matches!(&request.decision.prior, PriorDeclWire::Draws { states } if states.is_empty())
        {
            return Err(refusal(
                antecedent::reason::reason_details::prior_signal::PRIOR_PROJECTION_MISMATCH,
                "invalid_argument",
            ));
        }
        for candidate in &request.candidates {
            if candidate.signal.state_quantity != self.state {
                return Err(refusal(
                    antecedent::reason::reason_details::prior_signal::STATE_QUANTITY_MISMATCH,
                    "invalid_argument",
                ));
            }
            if candidate.signal.prior_id != self.adapted.prior_id {
                return Err(refusal(
                    antecedent::reason::reason_details::prior_signal::PRIOR_IDENTITY_MISMATCH,
                    "invalid_argument",
                ));
            }
            let matches = match (&candidate.provider, self.family) {
                (ProviderDeclWire::Binomial, NativeSignalFamily::Binomial) => true,
                (
                    ProviderDeclWire::GaussianMean { noise_variance: actual },
                    NativeSignalFamily::GaussianMean { noise_variance },
                ) => actual.to_bits() == noise_variance.to_bits(),
                _ => false,
            };
            if !matches {
                return Err(refusal(
                    antecedent::reason::reason_details::prior_signal::SIGNAL_FAMILY_MISMATCH,
                    "design_signal_invalid",
                ));
            }
        }
        let DecisionPrior::Draws(draws) = &self.adapted.prior else {
            return Err(refusal(
                antecedent::reason::reason_details::prior_signal::ADAPTED_PRIOR_NOT_DRAWS,
                "invalid_argument",
            ));
        };
        request.decision.prior = PriorDeclWire::Draws { states: draws.clone() };
        request.prior_observation_ids.extend(self.observations.iter().cloned());
        request.source_digests.extend(self.source_digests.iter().cloned());
        for candidate in &mut request.candidates {
            candidate
                .signal
                .evidence_lineage
                .extend(self.adapted.diagnostics.lineage.iter().cloned());
            candidate.signal.evidence_lineage.sort();
            candidate.signal.evidence_lineage.dedup();
        }
        request.prior_observation_ids.sort();
        request.prior_observation_ids.dedup();
        request.source_digests.sort();
        request.source_digests.dedup();
        Ok(())
    }
}
fn refusal(detail: &str, code: &str) -> String {
    RefusalJson::bare(code, "declare", detail).json()
}

struct LoadedSources {
    total_bytes: usize,
    refs: Vec<PriorSourceRef>,
    inputs: Vec<PriorSourceInput>,
    posterior_diagnostics: Vec<serde_json::Value>,
    observations: Vec<String>,
    digests: Vec<String>,
}

/// The family kind the Python exporter wraps a posterior under (`_posterior_artifact.py`).
const POSTERIOR_KIND: &str = "causal_posterior";

fn load_sources(
    sources: &Bound<'_, PyList>,
    declared_sources: &[SourceWire],
) -> PyResult<Result<LoadedSources, String>> {
    let mut refs = Vec::new();
    let mut inputs = Vec::new();
    let mut posterior_diagnostics = Vec::new();
    let mut observations = Vec::new();
    let mut digests = Vec::new();
    let mut total_bytes = 0usize;
    for item in sources.iter() {
        let entry = item.cast::<PyDict>()?;
        let meta = crate::prior_bank::meta_from_dict(
            entry
                .get_item("meta")?
                .ok_or_else(|| value_err("source requires meta"))?
                .cast::<PyDict>()?,
        )?;
        let bytes_object = entry.get_item("artifact")?.filter(|a| !a.is_none());
        let bytes = if let Some(object) = bytes_object {
            let object = object.cast::<PyBytes>()?;
            total_bytes = total_bytes.saturating_add(object.as_bytes().len());
            check_declared_len(total_bytes, "prior signal artifacts")?;
            Some(object.as_bytes().to_vec())
        } else {
            None
        };
        if let Some(input) = declared_sources.iter().find(|s| s.artifact_id == meta.artifact_id) {
            let Some(bytes) = &bytes else {
                return Ok(Err(refusal(
                    antecedent::reason::reason_details::prior_signal::POSTERIOR_DRAWS_REQUIRED,
                    "design_signal_invalid",
                )));
            };
            let family = crate::bridge::family_input(bytes, POSTERIOR_KIND)?;
            let artifact = EncodedArtifact::read_from(family.as_slice()).map_err(crate::py_err)?;
            if meta.tags.get("population").is_some_and(|p| p != &input.source_population) {
                return Ok(Err(refusal(
                    antecedent::reason::reason_details::prior_signal::SOURCE_POPULATION_MISMATCH,
                    "invalid_argument",
                )));
            }
            let (posterior, draws) = decode_posterior_artifact(&artifact).map_err(crate::py_err)?;
            if !matches!(
                posterior.identification.as_str(),
                "NonparametricallyIdentified"
                    | "nonparametrically_identified"
                    | "IdentifiedUnderParametricRestrictions"
                    | "identified_under_parametric_restrictions"
            ) {
                return Ok(Err(refusal(
                        antecedent::reason::reason_details::prior_signal::ORIGINAL_POSTERIOR_UNIDENTIFIED,
                        "design_signal_invalid",
                    )));
            }
            let indices: Vec<_> = posterior
                .quantities
                .iter()
                .enumerate()
                .filter_map(|(i, q)| match q {
                    PosteriorQuantityWire::Effect { name }
                    | PosteriorQuantityWire::Scalar { name }
                        if name == &input.quantity =>
                    {
                        Some(i)
                    }
                    _ => None,
                })
                .collect();
            if indices.len() != 1 || draws.is_empty() {
                return Ok(Err(refusal(
                    antecedent::reason::reason_details::prior_signal::NAMED_STATE_DRAWS_REQUIRED,
                    "design_signal_invalid",
                )));
            }
            if !posterior.has_complete_mass() || !posterior.converged {
                return Ok(Err(refusal(
                    antecedent::reason::reason_details::prior_signal::INCOMPLETE_POSTERIOR,
                    "design_signal_invalid",
                )));
            }
            posterior_diagnostics.push(
                serde_json::json!({"artifact_id": input.artifact_id, "posterior": posterior}),
            );
            let n = posterior.n_draws as usize;
            let index = indices[0];
            inputs.push(PriorSourceInput {
                artifact_id: input.artifact_id.clone(),
                source_population: input.source_population.clone(),
                draws: draws[index * n..(index + 1) * n].to_vec(),
                weight: input.weight,
                prior_strength: input.prior_strength,
                conflict_shrinkage: input.conflict_shrinkage,
                lineage: input.lineage.clone(),
                observation_ids: input.observation_ids.clone(),
                source_to_target: SourceToTarget::Affine {
                    intercept: input.intercept,
                    slope: input.slope,
                },
            });
            observations.extend(input.observation_ids.iter().cloned());
            digests.push(antecedent::identity::blake3_hex(bytes));
        }
        refs.push(match bytes {
            Some(bytes) => PriorSourceRef::with_bytes(
                meta,
                crate::bridge::family_input(&bytes, POSTERIOR_KIND)?,
            ),
            None => PriorSourceRef::from_meta(meta),
        });
    }
    Ok(Ok(LoadedSources {
        total_bytes,
        refs,
        inputs,
        posterior_diagnostics,
        observations,
        digests,
    }))
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedPriorSignal {
    program: antecedent::analysis::input_decision_programs::CompiledPriorSignalAdaptation,
    family: NativeSignalFamily,
    state: antecedent::io::quantity_wire::ScientificQuantityWire,
    observations: Vec<String>,
    posterior_diagnostics: Vec<serde_json::Value>,
    digests: Vec<String>,
    request_digest: String,
    declared_bytes: usize,
    artifact_bytes: usize,
}

#[pymethods]
impl PreparedPriorSignal {
    fn run(&self) -> PyResult<(Option<CheckedPriorSignal>, Option<String>)> {
        crate::catch_ffi(|| {
            check_declared_len(self.declared_bytes, "prior signal declaration")?;
            check_declared_len(self.artifact_bytes, "prior signal artifacts")?;
            let ctx = crate::execution_api::context(0);
            let adapted = match self.program.execute(&ctx) {
                Ok(adapted) => adapted,
                Err(TerminalError::Kernel(error)) => {
                    return Ok((None, Some(external_refusal_json(&error.to_refusal()))));
                }
                Err(TerminalError::Refused(error)) => return Err(crate::py_err(error)),
            };
            let DecisionPrior::Draws(rows) = &adapted.prior else {
                return Ok((
                    None,
                    Some(refusal(
                        antecedent::reason::reason_details::prior_signal::ADAPTED_PRIOR_NOT_DRAWS,
                        "invalid_argument",
                    )),
                ));
            };
            if !rows.iter().all(|v| v.is_finite()) || !adapted.diagnostics.pooled_mean.is_finite() {
                return Ok((
                    None,
                    Some(refusal(
                        antecedent::reason::reason_details::prior_signal::NONFINITE_MAPPED_PRIOR,
                        "invalid_argument",
                    )),
                ));
            }
            let d = &adapted.diagnostics;
            let diagnostics_json = serde_json::json!({"source_posteriors":self.posterior_diagnostics,"prior_approximation":"deterministic_resampled_original_posterior_draws","calibration":"not_measured","source_ids":d.source_ids,"effective_weights":d.effective_weights,"draws_allocated":d.draws_allocated,"pooled_mean":d.pooled_mean,"lineage":d.lineage,"observations_checked":d.observations_checked,"overlapping_observations":d.overlapping_observations,"transport_policy_id":d.transport_policy_id,"source_digest":d.source_digest}).to_string();
            let mut digests = self.digests.clone();
            digests.push(d.source_digest.clone());
            // Bind population/maps/declared observation lineage, not only numerical adapter rows.
            digests.push(self.request_digest.clone());
            Ok((
                Some(CheckedPriorSignal {
                    adapted,
                    family: self.family,
                    state: self.state.clone(),
                    observations: self.observations.clone(),
                    source_digests: digests,
                    diagnostics_json,
                }),
                None,
            ))
        })
    }
}

#[pyfunction]
pub(crate) fn adapt_prior_signal(
    sources: &Bound<'_, PyList>,
    request_json: &str,
) -> PyResult<(Option<CheckedPriorSignal>, Option<String>)> {
    match prepare_prior_signal(sources, request_json)? {
        (Some(program), _) => program.run(),
        (None, reason) => Ok((None, reason)),
    }
}

#[pyfunction]
fn prepare_prior_signal(
    sources: &Bound<'_, PyList>,
    request_json: &str,
) -> PyResult<(Option<PreparedPriorSignal>, Option<String>)> {
    crate::catch_ffi(|| {
        check_declared_size(request_json, "prior signal")?;
        let wire: RequestWire =
            crate::bridge::from_str_bounded(crate::bridge::admit_text(request_json)?)
                .map_err(|e| value_err(format!("prior_signal.invalid_request: {e}")))?;
        if wire.state.population_id != wire.target_population {
            return Ok((
                None,
                Some(refusal(
                    antecedent::reason::reason_details::prior_signal::TARGET_POPULATION_MISMATCH,
                    "invalid_argument",
                )),
            ));
        }
        let _: antecedent::scientific::ScientificQuantity =
            wire.state.clone().try_into().map_err(|e| value_err(format!("{e:?}")))?;
        let family = match wire.signal {
            ProviderDeclWire::Binomial => NativeSignalFamily::Binomial,
            ProviderDeclWire::GaussianMean { noise_variance } => {
                NativeSignalFamily::GaussianMean { noise_variance }
            }
            ProviderDeclWire::External(_) => {
                return Ok((
                    None,
                    Some(refusal(
                        antecedent::reason::reason_details::prior_signal::UNSUPPORTED_SIGNAL_PROVIDER,
                        "route_not_supported",
                    )),
                ));
            }
        };
        let LoadedSources {
            total_bytes,
            refs,
            inputs,
            posterior_diagnostics,
            observations,
            digests,
        } = match load_sources(sources, &wire.sources)? {
            Ok(loaded) => loaded,
            Err(reason) => return Ok((None, Some(reason))),
        };
        // Preserve declared duplicate/missing inputs so the checked adapter issues its own refusal.
        if inputs.len() != wire.sources.len() {
            return Ok((
                None,
                Some(refusal(
                    antecedent::reason::reason_details::prior_signal::SOURCE_NOT_IN_CATALOG_OR_DUPLICATE,
                    "design_signal_invalid",
                )),
            ));
        }
        let target = TargetDesign::new(
            EstimandFingerprint::new(wire.query_kind, wire.treatment, wire.outcome),
            wire.variables,
        );
        let request = PriorSignalRequest {
            prior_id: wire.prior_id,
            sources: inputs,
            signal: CandidateSignalSource::Native(family),
            target_population: wire.target_population,
            transport: wire.transport_policy_id.map(|policy_id| TransportPolicyDecl { policy_id }),
            candidate_observation_ids: wire.candidate_observation_ids,
            resolution: wire.resolution,
        };
        let ctx = crate::execution_api::context(0);
        let program = compile_prior_signal_adaptation(
            PriorCatalog::from_sources(refs),
            target,
            request,
            &ctx,
        )
        .map_err(crate::py_err)?;
        Ok((
            Some(PreparedPriorSignal {
                program,
                family,
                state: wire.state,
                observations,
                posterior_diagnostics,
                digests,
                request_digest: antecedent::identity::blake3_hex(request_json.as_bytes()),
                declared_bytes: request_json.len(),
                artifact_bytes: total_bytes,
            }),
            None,
        ))
    })
}
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PreparedPriorSignal>()?;
    m.add_function(wrap_pyfunction!(prepare_prior_signal, m)?)?;
    m.add_class::<CheckedPriorSignal>()?;
    m.add_function(wrap_pyfunction!(adapt_prior_signal, m)?)
}
