//! Prior-bank catalog bindings (P4A).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use antecedent::inference::{
    ExternalPriorSource, ExternalPriorWeight, GaussianCoefficientPrior, MappedTransferSpec,
    PriorSet, PriorSpec, mapped_posterior_transfer_with,
};
use antecedent::io::distribution_artifact::DistributionIdentity;
use antecedent::io::quantity_wire::ScientificQuantityWire;
use antecedent::io::{
    CompatibilityReport, DesignVariableRole, DesignVariableSummary, EstimandFingerprint,
    PriorCatalog, PriorMapping, PriorSourceMeta, PriorSourceRef, TargetDesign,
};
use antecedent::validate::{ConflictPolicy, ConflictSignals, ValidationError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyModule};

use crate::py_err;

/// The `kind` of the Python `ExportedArtifact` of a causal posterior (`antecedent.inference`).
const POSTERIOR_KIND: &str = "causal_posterior";
/// The `kind` of the Python `ExportedArtifact` of a joint distribution
/// (`antecedent.joint_distribution`).
const DISTRIBUTION_KIND: &str = "joint_distribution_v1";

/// Convert any `Display`-able error into the registered value error.
///
/// These types (`antecedent_prob`, `antecedent_validate`, `serde_json`, ...) do not
/// implement `IntoCausalPyErr`. They are invalid input, so they go through
/// [`crate::value_err`] (the registered `CausalValueError`) rather than the root
/// `CausalError`.
pub(crate) fn pyvalue<E: std::fmt::Display>(e: E) -> PyErr {
    crate::value_err(e.to_string())
}

/// A compiled prior-composition run's error: a support-gate refusal (`not_supported`) is the
/// Python refusal class with its reason code and detail; every other error is invalid input,
/// as [`pyvalue`].
fn composition_err(e: antecedent::inference::ProbError) -> PyErr {
    match &e {
        antecedent::inference::ProbError::Refused { code, message }
            if antecedent::execution::support_gate::NotSupported::from_code(code).is_some() =>
        {
            crate::refusal(code, message)
        }
        _ => pyvalue(e),
    }
}

/// A compiled conflict-shrunk composition's error: a support-gate refusal is the Python
/// refusal class (as [`composition_err`]), every other error is invalid input.
fn conflict_err(e: ValidationError) -> PyErr {
    match e {
        ValidationError::Prob(prob) => composition_err(prob),
        other => pyvalue(other),
    }
}

/// A compiled prior-transport run's error, as [`composition_err`].
fn transport_err(e: antecedent::inference::TransportError) -> PyErr {
    match &e {
        antecedent::inference::TransportError::Refused { code, message } => {
            crate::refusal(code, message)
        }
        _ => pyvalue(e),
    }
}

fn role_from_str(s: &str) -> PyResult<DesignVariableRole> {
    match s {
        "treatment" => Ok(DesignVariableRole::Treatment),
        "outcome" => Ok(DesignVariableRole::Outcome),
        "covariate" => Ok(DesignVariableRole::Covariate),
        "other" => Ok(DesignVariableRole::Other),
        other => Err(crate::value_err(format!("unknown design role `{other}`"))),
    }
}

fn role_to_str(r: DesignVariableRole) -> &'static str {
    match r {
        DesignVariableRole::Treatment => "treatment",
        DesignVariableRole::Outcome => "outcome",
        DesignVariableRole::Covariate => "covariate",
        DesignVariableRole::Other => "other",
    }
}

pub(crate) fn mapping_from_dict(d: &Bound<'_, PyDict>) -> PyResult<PriorMapping> {
    let kind: String =
        d.get_item("kind")?.ok_or_else(|| crate::value_err("mapping requires kind"))?.extract()?;
    match kind.as_str() {
        "identical_coefficient_subspace" | "IdenticalCoefficientSubspace" => {
            Ok(PriorMapping::IdenticalCoefficientSubspace)
        }
        "effect_functional" | "EffectFunctional" => {
            let q: String = d
                .get_item("source_quantity")?
                .ok_or_else(|| crate::value_err("EffectFunctional requires source_quantity"))?
                .extract()?;
            Ok(PriorMapping::EffectFunctional { source_quantity: q })
        }
        "named_parameters" | "NamedParameters" => {
            let pairs_obj = d
                .get_item("pairs")?
                .ok_or_else(|| crate::value_err("NamedParameters requires pairs"))?;
            let pairs: Vec<(String, String)> = pairs_obj.extract()?;
            Ok(PriorMapping::NamedParameters { pairs })
        }
        other => Err(crate::value_err(format!("unknown PriorMapping kind `{other}`"))),
    }
}

pub(crate) fn meta_from_dict(d: &Bound<'_, PyDict>) -> PyResult<PriorSourceMeta> {
    let artifact_id: String = d
        .get_item("artifact_id")?
        .ok_or_else(|| crate::value_err("meta.artifact_id required"))?
        .extract()?;
    let estimand_obj =
        d.get_item("estimand")?.ok_or_else(|| crate::value_err("meta.estimand required"))?;
    let estimand_d = estimand_obj.cast::<PyDict>()?;
    let estimand = EstimandFingerprint::new(
        estimand_d
            .get_item("query_kind")?
            .ok_or_else(|| crate::value_err("estimand.query_kind required"))?
            .extract::<String>()?,
        estimand_d
            .get_item("treatment")?
            .ok_or_else(|| crate::value_err("estimand.treatment required"))?
            .extract::<String>()?,
        estimand_d
            .get_item("outcome")?
            .ok_or_else(|| crate::value_err("estimand.outcome required"))?
            .extract::<String>()?,
    );
    let identification: String = d
        .get_item("identification")?
        .ok_or_else(|| crate::value_err("meta.identification required"))?
        .extract()?;
    let mut meta = PriorSourceMeta::new(artifact_id, estimand, identification);

    if let Some(tags_obj) = d.get_item("tags")? {
        let tags: BTreeMap<String, String> = tags_obj.extract()?;
        meta = meta.with_tags(tags);
    }
    if let Some(design_obj) = d.get_item("design")? {
        let rows: Vec<Bound<'_, PyAny>> = design_obj.extract()?;
        let mut design = Vec::with_capacity(rows.len());
        for row in rows {
            let rd = row.cast::<PyDict>()?;
            let name: String = rd
                .get_item("name")?
                .ok_or_else(|| crate::value_err("design entry needs name"))?
                .extract()?;
            let role_s: String = rd
                .get_item("role")?
                .ok_or_else(|| crate::value_err("design entry needs role"))?
                .extract()?;
            design.push(DesignVariableSummary::new(name, role_from_str(&role_s)?));
        }
        meta = meta.with_design(design);
    }
    if let Some(c) = d.get_item("contrast")?
        && !c.is_none()
    {
        meta.contrast = Some(c.extract()?);
    }
    if let Some(p) = d.get_item("provenance")? {
        meta.provenance = p.extract()?;
    }
    if let Some(m) = d.get_item("declared_mapping")?
        && !m.is_none()
    {
        meta = meta.with_mapping(mapping_from_dict(m.cast::<PyDict>()?)?);
    }
    Ok(meta)
}

fn report_to_dict<'py>(
    py: Python<'py>,
    report: &CompatibilityReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match report {
        CompatibilityReport::Compatible { artifact_id } => {
            d.set_item("status", "compatible")?;
            d.set_item("artifact_id", artifact_id.clone())?;
        }
        CompatibilityReport::Partial { artifact_id, missing, mappable } => {
            d.set_item("status", "partial")?;
            d.set_item("artifact_id", artifact_id.clone())?;
            d.set_item("missing", missing.clone())?;
            d.set_item("mappable", mappable.clone())?;
        }
        CompatibilityReport::Rejected { artifact_id, reason } => {
            d.set_item("status", "rejected")?;
            d.set_item("artifact_id", artifact_id.clone())?;
            let reason_s = serde_json::to_string(reason).map_err(pyvalue)?;
            let json = py.import("json")?;
            let reason_d = json.call_method1("loads", (reason_s,))?;
            d.set_item("reason", reason_d)?;
        }
    }
    Ok(d)
}

/// Filter prior-bank sources for compatibility with a target design.
///
/// `sources` is a list of dicts `{meta: {...}, artifact: optional bytes}`.
/// `target` is a dict with estimand / variables / tags / allow_unidentified.
#[pyfunction]
fn prior_catalog_filter<'py>(
    py: Python<'py>,
    sources: &Bound<'_, PyList>,
    target: &Bound<'_, PyDict>,
) -> PyResult<Bound<'py, PyList>> {
    crate::catch_ffi(|| {
        let mut refs = Vec::with_capacity(sources.len());
        for item in sources.iter() {
            let d = item.cast::<PyDict>()?;
            let meta_obj =
                d.get_item("meta")?.ok_or_else(|| crate::value_err("source requires meta dict"))?;
            let meta = meta_from_dict(meta_obj.cast::<PyDict>()?)?;
            let artifact = match d.get_item("artifact")? {
                Some(a) if !a.is_none() => {
                    let bytes: Vec<u8> = a.extract()?;
                    Some(crate::bridge::family_input(&bytes, POSTERIOR_KIND)?)
                }
                _ => None,
            };
            refs.push(match artifact {
                Some(b) => PriorSourceRef::with_bytes(meta, b),
                None => PriorSourceRef::from_meta(meta),
            });
        }

        let estimand_obj = target
            .get_item("estimand")?
            .ok_or_else(|| crate::value_err("target.estimand required"))?;
        let ed = estimand_obj.cast::<PyDict>()?;
        let estimand = EstimandFingerprint::new(
            ed.get_item("query_kind")?
                .ok_or_else(|| crate::value_err("estimand.query_kind"))?
                .extract::<String>()?,
            ed.get_item("treatment")?
                .ok_or_else(|| crate::value_err("estimand.treatment"))?
                .extract::<String>()?,
            ed.get_item("outcome")?
                .ok_or_else(|| crate::value_err("estimand.outcome"))?
                .extract::<String>()?,
        );
        let variables: Vec<String> = match target.get_item("variables")? {
            Some(v) => v.extract()?,
            None => Vec::new(),
        };
        let mut td = TargetDesign::new(estimand, variables);
        if let Some(tags) = target.get_item("tags")? {
            td = td.with_tags(tags.extract()?);
        }
        if let Some(allow) = target.get_item("allow_unidentified")?
            && allow.extract::<bool>()?
        {
            td = td.allow_unidentified();
        }

        let catalog = PriorCatalog::from_sources(refs);
        let reports = catalog.filter_compatible(&td);
        let out = PyList::empty(py);
        for r in &reports {
            out.append(report_to_dict(py, r)?)?;
        }
        Ok(out)
    })
}

/// Rank usable compatibility reports by similarity scores `{id: score}`.
#[pyfunction]
fn prior_catalog_rank<'py>(
    py: Python<'py>,
    reports: &Bound<'_, PyList>,
    scores: &Bound<'_, PyDict>,
) -> PyResult<Bound<'py, PyList>> {
    crate::catch_ffi(|| {
        let mut parsed = Vec::with_capacity(reports.len());
        for item in reports.iter() {
            let d = item.cast::<PyDict>()?;
            let status: String = d
                .get_item("status")?
                .ok_or_else(|| crate::value_err("report.status required"))?
                .extract()?;
            let artifact_id: String = d
                .get_item("artifact_id")?
                .ok_or_else(|| crate::value_err("report.artifact_id required"))?
                .extract()?;
            let report = match status.as_str() {
                "compatible" => CompatibilityReport::Compatible { artifact_id },
                "partial" => CompatibilityReport::Partial {
                    artifact_id,
                    missing: d
                        .get_item("missing")?
                        .map(|v| v.extract())
                        .transpose()?
                        .unwrap_or_default(),
                    mappable: d
                        .get_item("mappable")?
                        .map(|v| v.extract())
                        .transpose()?
                        .unwrap_or_default(),
                },
                "rejected" => CompatibilityReport::Rejected {
                    artifact_id,
                    reason: antecedent::io::CompatibilityRejectReason::ArtifactUnreadable {
                        message: "rank ignores rejected detail".into(),
                    },
                },
                other => {
                    return Err(crate::value_err(format!("unknown report status `{other}`")));
                }
            };
            parsed.push(report);
        }
        let score_map: BTreeMap<String, f64> = scores.extract()?;
        let score_vec: Vec<(String, f64)> = score_map.into_iter().collect();
        let catalog = PriorCatalog::new();
        let ranked = catalog.rank(&parsed, &score_vec);
        let out = PyList::empty(py);
        for r in &ranked {
            out.append(report_to_dict(py, r)?)?;
        }
        Ok(out)
    })
}

/// Encode prior-source meta dict → CBOR bytes.
#[pyfunction]
fn encode_prior_source_meta(meta: &Bound<'_, PyDict>) -> PyResult<Vec<u8>> {
    let m = meta_from_dict(meta)?;
    antecedent::io::encode_prior_source_meta(&m).map_err(py_err)
}

/// Decode prior-source meta CBOR → dict.
#[pyfunction]
#[pyo3(signature = (bytes, retained_identity=None))]
fn decode_prior_source_meta<'py>(
    py: Python<'py>,
    bytes: Vec<u8>,
    retained_identity: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let retained = crate::retained_artifact_api::retained(retained_identity)?;
    crate::catch_ffi(|| {
        let meta = match &retained {
            Some(retained) => antecedent::io::decode_prior_source_meta_expecting(&bytes, retained),
            #[allow(
                deprecated,
                reason = "the unbound Python loader warns and stays reachable until 4.0"
            )]
            None => antecedent::io::decode_prior_source_meta(&bytes),
        }
        .map_err(py_err)?;
        let d = PyDict::new(py);
        d.set_item("artifact_id", meta.artifact_id)?;
        let est = PyDict::new(py);
        est.set_item("query_kind", meta.estimand.query_kind)?;
        est.set_item("treatment", meta.estimand.treatment)?;
        est.set_item("outcome", meta.estimand.outcome)?;
        d.set_item("estimand", est)?;
        d.set_item("identification", meta.identification)?;
        d.set_item("tags", meta.tags)?;
        let design = PyList::empty(py);
        for row in meta.design {
            let rd = PyDict::new(py);
            rd.set_item("name", row.name)?;
            rd.set_item("role", role_to_str(row.role))?;
            design.append(rd)?;
        }
        d.set_item("design", design)?;
        if let Some(c) = meta.contrast {
            d.set_item("contrast", c)?;
        }
        if !meta.provenance.is_empty() {
            d.set_item("provenance", meta.provenance)?;
        }
        if let Some(m) = meta.declared_mapping {
            let md = PyDict::new(py);
            match m {
                PriorMapping::IdenticalCoefficientSubspace => {
                    md.set_item("kind", "identical_coefficient_subspace")?;
                }
                PriorMapping::EffectFunctional { source_quantity } => {
                    md.set_item("kind", "effect_functional")?;
                    md.set_item("source_quantity", source_quantity)?;
                }
                PriorMapping::NamedParameters { pairs } => {
                    md.set_item("kind", "named_parameters")?;
                    md.set_item("pairs", pairs)?;
                }
            }
            d.set_item("declared_mapping", md)?;
        }
        Ok(d)
    })
}

fn prior_set_from_moments(mean: &[f64], variance: &[f64]) -> PyResult<PriorSet> {
    if mean.len() != variance.len() || mean.is_empty() {
        return Err(crate::value_err("prior mean/variance must be non-empty and equal length"));
    }
    let coef = GaussianCoefficientPrior {
        mean: std::sync::Arc::from(mean.to_vec()),
        variance: std::sync::Arc::from(variance.to_vec()),
    };
    coef.validate().map_err(pyvalue)?;
    let mut prior = PriorSet::new();
    prior.push(PriorSpec::GaussianCoefficients(coef));
    Ok(prior)
}

/// The prior of a conjugate count posterior from its declared dict.
///
/// `family` is `beta` (`alpha`, `beta`) or `gamma` (`shape`, `rate`). `assumption_ids` carry the
/// provenance of a composed or alpha-selected count prior (the sources, the selection criterion,
/// the selected discount and the interval semantics) into the prior's identity.
pub(crate) fn count_prior_from_dict(d: &Bound<'_, PyDict>) -> PyResult<PriorSet> {
    use antecedent::schema::PriorAssumption;
    let real = |key: &str| -> PyResult<f64> {
        d.get_item(key)?
            .ok_or_else(|| crate::value_err(format!("count prior needs `{key}`")))?
            .extract()
    };
    let family: String = d
        .get_item("family")?
        .ok_or_else(|| crate::value_err("count prior needs `family`"))?
        .extract()?;
    let mut prior = PriorSet::new();
    match family.as_str() {
        "beta" => prior.push(PriorSpec::Beta(antecedent::inference::BetaHyperparameters {
            alpha: real("alpha")?,
            beta: real("beta")?,
        })),
        "gamma" => prior.push(PriorSpec::Gamma(antecedent::inference::GammaHyperparameters {
            shape: real("shape")?,
            rate: real("rate")?,
        })),
        other => {
            return Err(crate::value_err(format!(
                "unknown count prior family `{other}`; use beta or gamma"
            )));
        }
    }
    let ids: Vec<String> = match d.get_item("assumption_ids")? {
        None => Vec::new(),
        Some(v) if v.is_none() => Vec::new(),
        Some(v) => v.extract()?,
    };
    let sources: Vec<(String, f64)> = match d.get_item("sources")? {
        None => Vec::new(),
        Some(v) if v.is_none() => Vec::new(),
        Some(v) => v.extract()?,
    };
    let mut ids = ids;
    if !sources.is_empty() {
        let parts: Vec<String> =
            sources.iter().map(|(id, alpha)| format!("{id}@{alpha:?}")).collect();
        ids.push(format!("count_power_prior:{family}:sources={}", parts.join(",")));
    }
    for id in ids {
        prior.restrictions.push(PriorAssumption {
            description: std::sync::Arc::from(format!("Preserved count-prior provenance `{id}`")),
            id: std::sync::Arc::from(id),
        });
    }
    prior.validate().map_err(pyvalue)?;
    Ok(prior)
}

fn source_from_dict(d: &Bound<'_, PyDict>) -> PyResult<ExternalPriorSource> {
    let id: String =
        d.get_item("id")?.ok_or_else(|| crate::value_err("source.id required"))?.extract()?;
    let mean: Vec<f64> =
        d.get_item("mean")?.ok_or_else(|| crate::value_err("source.mean required"))?.extract()?;
    let variance: Vec<f64> = d
        .get_item("variance")?
        .ok_or_else(|| crate::value_err("source.variance required"))?
        .extract()?;
    let alpha: f64 =
        d.get_item("alpha")?.ok_or_else(|| crate::value_err("source.alpha required"))?.extract()?;
    let mixture_weight: Option<f64> = match d.get_item("mixture_weight")? {
        None => None,
        Some(v) if v.is_none() => None,
        Some(v) => Some(v.extract()?),
    };
    let ess: Option<f64> = match d.get_item("ess")? {
        None => None,
        Some(v) if v.is_none() => None,
        Some(v) => Some(v.extract()?),
    };
    let weight = ExternalPriorWeight::new(alpha, mixture_weight).map_err(pyvalue)?;
    let source = ExternalPriorSource {
        id: std::sync::Arc::from(id),
        prior: prior_set_from_moments(&mean, &variance)?,
        weight,
        ess,
    };
    source.validate().map_err(pyvalue)?;
    Ok(source)
}

/// Parse external prior sources from a Python list of dicts (shared with analyze).
pub(crate) fn sources_from_list(list: &Bound<'_, PyList>) -> PyResult<Vec<ExternalPriorSource>> {
    let mut out = Vec::with_capacity(list.len());
    for item in list.iter() {
        let d = item.cast::<PyDict>()?;
        out.push(source_from_dict(d)?);
    }
    Ok(out)
}

/// Optional conflict policy from a dict `{p_min, kl_scale}`.
pub(crate) fn conflict_policy_from_dict(
    d: Option<&Bound<'_, PyDict>>,
) -> PyResult<Option<ConflictPolicy>> {
    let Some(d) = d else {
        return Ok(None);
    };
    let p_min: f64 = d.get_item("p_min")?.map(|v| v.extract()).transpose()?.unwrap_or(0.05);
    let kl_scale: f64 = d.get_item("kl_scale")?.map(|v| v.extract()).transpose()?.unwrap_or(1.0);
    Ok(Some(ConflictPolicy::try_new(p_min, kl_scale).map_err(pyvalue)?))
}

fn composed_to_dict<'py>(
    py: Python<'py>,
    composed: &antecedent::inference::ComposedPrior,
) -> PyResult<Bound<'py, PyDict>> {
    let coef = composed
        .prior
        .gaussian_coefficients()
        .ok_or_else(|| crate::value_err("composed prior missing coefficients"))?;
    let d = PyDict::new(py);
    d.set_item("mean", coef.mean.as_ref())?;
    d.set_item("variance", coef.variance.as_ref())?;
    d.set_item(
        "source_ids",
        composed.source_ids.iter().map(|s| s.as_ref().to_string()).collect::<Vec<_>>(),
    )?;
    d.set_item("alphas_requested", composed.alphas_requested.as_ref())?;
    d.set_item("alphas_applied", composed.alphas_applied.as_ref())?;
    let weights: Vec<Option<f64>> = composed.mixture_weights.iter().copied().collect();
    d.set_item("mixture_weights", weights)?;
    let effective_ess: Vec<Option<f64>> = composed.effective_ess.iter().copied().collect();
    d.set_item("effective_ess", effective_ess)?;
    d.set_item("composed_ess", composed.composed_ess)?;
    d.set_item("kish_ess", composed.kish_ess)?;
    let assumption_ids: Vec<String> =
        composed.prior.restrictions.iter().map(|r| r.id.as_ref().to_string()).collect();
    d.set_item("assumption_ids", assumption_ids)?;
    Ok(d)
}

fn transport_policy_from_str(s: &str) -> PyResult<antecedent::inference::TransportPolicy> {
    antecedent::inference::TransportPolicy::parse(s).map_err(pyvalue)
}

fn conflict_signals_from_list(
    list: Option<&Bound<'_, PyList>>,
    n: usize,
) -> PyResult<Vec<ConflictSignals>> {
    let Some(list) = list else {
        return Ok(vec![ConflictSignals::default(); n]);
    };
    if list.len() != n {
        return Err(crate::value_err(format!(
            "conflict_signals has {} entries for {n} sources; give one entry per source",
            list.len()
        )));
    }
    let mut out = Vec::with_capacity(list.len());
    for item in list.iter() {
        let d = item.cast::<PyDict>()?;
        let p_value: Option<f64> = match d.get_item("p_value")? {
            None => None,
            Some(v) if v.is_none() => None,
            Some(v) => Some(v.extract()?),
        };
        let kl: Option<f64> = match d.get_item("kl")? {
            None => None,
            Some(v) if v.is_none() => None,
            Some(v) => Some(v.extract()?),
        };
        out.push(ConflictSignals { p_value, kl });
    }
    Ok(out)
}

fn sources_to_py_list<'py>(
    py: Python<'py>,
    sources: &[ExternalPriorSource],
) -> PyResult<Bound<'py, PyList>> {
    let src_list = PyList::empty(py);
    for s in sources {
        let sd = PyDict::new(py);
        sd.set_item("id", s.id.as_ref())?;
        let coef = s
            .prior
            .gaussian_coefficients()
            .ok_or_else(|| crate::value_err("source missing coefficients"))?;
        sd.set_item("mean", coef.mean.as_ref())?;
        sd.set_item("variance", coef.variance.as_ref())?;
        sd.set_item("alpha", s.weight.alpha)?;
        sd.set_item("mixture_weight", s.weight.mixture_weight)?;
        sd.set_item("ess", s.ess)?;
        src_list.append(sd)?;
    }
    Ok(src_list)
}

fn with_conflict_fields(
    d: &Bound<'_, PyDict>,
    summary: &antecedent::inference::ConflictSummary,
) -> PyResult<()> {
    d.set_item("alphas_applied", summary.alphas_applied.as_ref())?;
    d.set_item(
        "conflict_p_values",
        summary.p_values.iter().copied().collect::<Vec<Option<f64>>>(),
    )?;
    d.set_item(
        "conflict_kl_values",
        summary.kl_values.iter().copied().collect::<Vec<Option<f64>>>(),
    )?;
    Ok(())
}

fn compose_transport_path<'py>(
    py: Python<'py>,
    srcs: &[ExternalPriorSource],
    baseline: &PriorSet,
    conflict: Option<&Bound<'py, PyDict>>,
    conflict_signals: Option<&Bound<'py, PyList>>,
    transport: Option<&str>,
    target_population: Option<&str>,
    source_populations: Option<Vec<Option<String>>>,
    unit_effects: Option<Vec<f64>>,
    transport_weights: Option<Vec<f64>>,
    coef_index: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    use antecedent::inference::{TransportAdjustment, TransportContext, TransportPolicy};

    let pop_owned: Vec<Option<String>> = match source_populations {
        Some(v) => {
            if v.len() != srcs.len() {
                return Err(crate::value_err("source_populations length must match sources"));
            }
            v
        }
        None => vec![None; srcs.len()],
    };
    let pop_refs: Vec<Option<&str>> = pop_owned.iter().map(|o| o.as_deref()).collect();
    let policy: Option<TransportPolicy> = match transport {
        Some(s) => Some(transport_policy_from_str(s)?),
        None => None,
    };
    let adjustment = match (unit_effects, transport_weights) {
        (None, None) => None,
        (Some(e), Some(w)) => Some(TransportAdjustment::new(e, w).map_err(pyvalue)?),
        _ => {
            return Err(crate::value_err(
                "unit_effects and transport_weights must be provided together",
            ));
        }
    };
    let context = TransportContext {
        source_populations: &pop_refs,
        target_population,
        policy,
        adjustment: adjustment.as_ref(),
        coef_index,
    };
    // The compiled `ExternalPriorTransport` route: the same transport and composition behind
    // its unit's support gate. Neither reads the context's seed.
    let ctx = crate::py_execution_context(0, 1);
    let compiled = antecedent::Study::compile_prior_tag_transport(
        srcs.to_vec(),
        baseline.clone(),
        &context,
        &ctx,
    )
    .map_err(py_err)?;
    let (composed, _) = compiled.compose_with_transport(&ctx).map_err(composition_err)?;
    let (prepared, _) = compiled.apply_transport(&ctx).map_err(transport_err)?;
    let prepared: Vec<ExternalPriorSource> = prepared
        .into_iter()
        .zip(composed.alphas_applied.iter())
        .map(|(mut s, &a)| {
            s.weight.alpha = a;
            s
        })
        .collect();
    let src_list = sources_to_py_list(py, &prepared)?;

    if let Some(c) = conflict {
        let policy_c = conflict_policy_from_dict(Some(c))?
            .ok_or_else(|| crate::value_err("conflict dict invalid"))?;
        let signals = conflict_signals_from_list(conflict_signals, prepared.len())?;
        // The compiled `ExternalPriorComposition` route: the shrink and recomposition behind
        // its unit's support gate.
        let (composed2, summary) = antecedent::Study::compile_conflict_prior_composition(
            prepared,
            baseline.clone(),
            policy_c,
            signals,
            &ctx,
        )
        .map_err(py_err)?
        .compose(&ctx)
        .map_err(conflict_err)?;
        let d2 = composed_to_dict(py, &composed2)?;
        with_conflict_fields(&d2, &summary)?;
        d2.set_item("sources", src_list)?;
        d2.set_item("conflict", c)?;
        return Ok(d2);
    }
    let d = composed_to_dict(py, &composed)?;
    d.set_item("sources", src_list)?;
    Ok(d)
}

#[pyfunction(name = "compose_external_priors")]
#[pyo3(signature = (
    sources,
    baseline_mean,
    baseline_variance,
    *,
    conflict=None,
    conflict_signals=None,
    transport=None,
    target_population=None,
    source_populations=None,
    unit_effects=None,
    transport_weights=None,
    coef_index=None,
))]
#[allow(clippy::too_many_arguments)]
fn compose_external_priors_py<'py>(
    py: Python<'py>,
    sources: &Bound<'py, PyList>,
    baseline_mean: Vec<f64>,
    baseline_variance: Vec<f64>,
    conflict: Option<&Bound<'py, PyDict>>,
    conflict_signals: Option<&Bound<'py, PyList>>,
    transport: Option<&str>,
    target_population: Option<&str>,
    source_populations: Option<Vec<Option<String>>>,
    unit_effects: Option<Vec<f64>>,
    transport_weights: Option<Vec<f64>>,
    coef_index: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let srcs = sources_from_list(sources)?;
    let baseline = prior_set_from_moments(&baseline_mean, &baseline_variance)?;

    if conflict_signals.is_some() && conflict.is_none() {
        return Err(crate::value_err(
            "conflict_signals needs a conflict policy; pass conflict or drop the signals",
        ));
    }
    let needs_transport = transport.is_some()
        || target_population.is_some()
        || source_populations.is_some()
        || unit_effects.is_some()
        || transport_weights.is_some();
    if coef_index.is_some() && !needs_transport {
        return Err(crate::value_err(
            "coef_index selects a coefficient for transport; pass a transport argument or drop it",
        ));
    }
    if needs_transport {
        return compose_transport_path(
            py,
            &srcs,
            &baseline,
            conflict,
            conflict_signals,
            transport,
            target_population,
            source_populations,
            unit_effects,
            transport_weights,
            coef_index,
        );
    }

    let policy = conflict_policy_from_dict(conflict)?;
    if let Some(policy) = policy {
        let signals = conflict_signals_from_list(conflict_signals, srcs.len())?;
        // The compiled `ExternalPriorComposition` route: the shrink and recomposition behind
        // its unit's support gate. It does not read the context's seed.
        let ctx = crate::py_execution_context(0, 1);
        let (composed, summary) = antecedent::Study::compile_conflict_prior_composition(
            srcs, baseline, policy, signals, &ctx,
        )
        .map_err(py_err)?
        .compose(&ctx)
        .map_err(conflict_err)?;
        let d = composed_to_dict(py, &composed)?;
        with_conflict_fields(&d, &summary)?;
        d.set_item("sources", sources)?;
        if let Some(c) = conflict {
            d.set_item("conflict", c)?;
        }
        return Ok(d);
    }
    // The compiled `ExternalPriorComposition` route: the same composition behind its unit's
    // support gate. It does not read the context's seed.
    let ctx = crate::py_execution_context(0, 1);
    let composed = antecedent::Study::compile_external_prior_composition(srcs, baseline, &ctx)
        .map_err(py_err)?
        .compose(&ctx)
        .map_err(composition_err)?;
    let d = composed_to_dict(py, &composed)?;
    d.set_item("sources", sources)?;
    Ok(d)
}

fn overlap_to_py<'py>(
    py: Python<'py>,
    overlap: &antecedent::inference::TargetOverlap,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("n_rows", overlap.n_rows)?;
    d.set_item("n_support", overlap.n_support)?;
    d.set_item("support_fraction", overlap.support_fraction)?;
    d.set_item("kish_ess", overlap.kish_ess)?;
    d.set_item("ess_fraction", overlap.ess_fraction)?;
    d.set_item("max_weight_share", overlap.max_weight_share)?;
    Ok(d)
}

/// Compose priors transported toward a target declared as a weighting over the
/// source rows (row weights, or a kernel over unit distances). The target's
/// support and overlap with the source are checked in place of tag equality.
#[pyfunction(name = "compose_external_priors_for_target")]
#[pyo3(signature = (
    sources,
    baseline_mean,
    baseline_variance,
    *,
    transport,
    unit_effects,
    target_weights=None,
    kernel_family=None,
    bandwidth=None,
    unit_distances=None,
    min_ess_fraction=None,
    coef_index=None,
    conflict=None,
    conflict_signals=None,
))]
#[allow(clippy::too_many_arguments)]
fn compose_external_priors_for_target_py<'py>(
    py: Python<'py>,
    sources: &Bound<'py, PyList>,
    baseline_mean: Vec<f64>,
    baseline_variance: Vec<f64>,
    transport: &str,
    unit_effects: Vec<f64>,
    target_weights: Option<Vec<f64>>,
    kernel_family: Option<&str>,
    bandwidth: Option<f64>,
    unit_distances: Option<Vec<f64>>,
    min_ess_fraction: Option<f64>,
    coef_index: Option<usize>,
    conflict: Option<&Bound<'py, PyDict>>,
    conflict_signals: Option<&Bound<'py, PyList>>,
) -> PyResult<Bound<'py, PyDict>> {
    use antecedent::inference::{KernelFamily, TransportKernel, WeightedTarget};

    let srcs = sources_from_list(sources)?;
    let baseline = prior_set_from_moments(&baseline_mean, &baseline_variance)?;
    if conflict_signals.is_some() && conflict.is_none() {
        return Err(crate::value_err(
            "conflict_signals needs a conflict policy; pass conflict or drop the signals",
        ));
    }
    let policy = transport_policy_from_str(transport)?;
    let mut target = match (target_weights, kernel_family, bandwidth, unit_distances) {
        (Some(w), None, None, None) => {
            WeightedTarget::from_row_weights(unit_effects, w).map_err(pyvalue)?
        }
        (None, Some(f), Some(b), Some(d)) => {
            let family = KernelFamily::parse(f).map_err(pyvalue)?;
            let kernel = TransportKernel::new(family, b).map_err(pyvalue)?;
            WeightedTarget::from_kernel(unit_effects, &d, kernel).map_err(pyvalue)?
        }
        _ => {
            return Err(crate::value_err(
                "declare the target as target_weights, or as kernel_family with bandwidth and \
                 unit_distances",
            ));
        }
    };
    if let Some(f) = min_ess_fraction {
        target = target.with_min_ess_fraction(f).map_err(pyvalue)?;
    }
    // The compiled `ExternalPriorTransport` route: the same overlap check, transport and
    // composition behind its unit's support gate. Neither reads the context's seed.
    let ctx = crate::py_execution_context(0, 1);
    let compiled = antecedent::Study::compile_prior_weighted_target_transport(
        srcs,
        baseline.clone(),
        policy,
        target,
        coef_index,
        &ctx,
    )
    .map_err(py_err)?;
    let (prepared, overlap) =
        compiled.apply_weighted_target_transport(&ctx).map_err(composition_err)?;
    let src_list = sources_to_py_list(py, &prepared)?;
    let out = if let Some(c) = conflict {
        let policy_c = conflict_policy_from_dict(Some(c))?
            .ok_or_else(|| crate::value_err("conflict dict invalid"))?;
        let signals = conflict_signals_from_list(conflict_signals, prepared.len())?;
        let (composed, summary) = antecedent::Study::compile_conflict_prior_composition(
            prepared, baseline, policy_c, signals, &ctx,
        )
        .map_err(py_err)?
        .compose(&ctx)
        .map_err(conflict_err)?;
        let d = composed_to_dict(py, &composed)?;
        with_conflict_fields(&d, &summary)?;
        d.set_item("conflict", c)?;
        d
    } else {
        let (composed, _) =
            compiled.compose_with_weighted_target_transport(&ctx).map_err(composition_err)?;
        composed_to_dict(py, &composed)?
    };
    out.set_item("sources", src_list)?;
    out.set_item("target_overlap", overlap_to_py(py, &overlap)?)?;
    if let Some(k) = compiled.target().kernel() {
        out.set_item("kernel_family", k.family().id())?;
        out.set_item("kernel_bandwidth", k.bandwidth())?;
    }
    Ok(out)
}

/// Kernel weights for caller-supplied unit distances.
#[pyfunction(name = "transport_kernel_weights")]
fn transport_kernel_weights_py(
    kernel_family: &str,
    bandwidth: f64,
    unit_distances: Vec<f64>,
) -> PyResult<Vec<f64>> {
    use antecedent::inference::{KernelFamily, TransportKernel};
    let family = KernelFamily::parse(kernel_family).map_err(pyvalue)?;
    let kernel = TransportKernel::new(family, bandwidth).map_err(pyvalue)?;
    kernel.weights(&unit_distances).map_err(pyvalue)
}

/// Transported-mean sensitivity across a set of declared bandwidths.
#[pyfunction(name = "transport_bandwidth_sensitivity")]
#[pyo3(signature = (kernel_family, bandwidths, unit_distances, unit_effects, *, min_ess_fraction=None))]
fn transport_bandwidth_sensitivity_py<'py>(
    py: Python<'py>,
    kernel_family: &str,
    bandwidths: Vec<f64>,
    unit_distances: Vec<f64>,
    unit_effects: Vec<f64>,
    min_ess_fraction: Option<f64>,
) -> PyResult<Bound<'py, PyList>> {
    use antecedent::inference::KernelFamily;
    let family = KernelFamily::parse(kernel_family).map_err(pyvalue)?;
    let floor = min_ess_fraction.unwrap_or(antecedent::inference::TARGET_MIN_ESS_FRACTION);
    // The compiled `ExternalPriorTransport` route: the same sensitivity rows behind its unit's
    // support gate. It does not read the context's seed.
    let ctx = crate::py_execution_context(0, 1);
    let rows = antecedent::Study::compile_kernel_bandwidth_sensitivity(
        family,
        bandwidths,
        unit_distances,
        unit_effects,
        floor,
        &ctx,
    )
    .map_err(py_err)?
    .sensitivity(&ctx)
    .map_err(transport_err)?;
    let out = PyList::empty(py);
    for row in &rows {
        let d = PyDict::new(py);
        d.set_item("bandwidth", row.bandwidth)?;
        d.set_item("weighted_mean", row.weighted_mean)?;
        d.set_item("mean_variance", row.mean_variance)?;
        d.set_item("overlap_ok", row.overlap_ok)?;
        d.set_item("refusal", row.refusal.as_deref())?;
        if let Some(o) = &row.overlap {
            d.set_item("overlap", overlap_to_py(py, o)?)?;
        }
        out.append(d)?;
    }
    Ok(out)
}

#[pyfunction(name = "conflict_shrink_alpha")]
#[pyo3(signature = (alpha, *, p_value=None, kl=None, p_min=0.05, kl_scale=1.0))]
fn shrink_alpha_py(
    alpha: f64,
    p_value: Option<f64>,
    kl: Option<f64>,
    p_min: f64,
    kl_scale: f64,
) -> PyResult<f64> {
    let policy = ConflictPolicy::try_new(p_min, kl_scale).map_err(pyvalue)?;
    Ok(policy.shrink_alpha(alpha, p_value, kl))
}

/// Moment-match a Beta prior to `(mean, variance)` exactly (`alpha + beta -
/// 2` convention for the resulting `.ess()`). See
/// `antecedent::inference::BetaHyperparameters::from_moments` for the full
/// contract; errors on out-of-support input rather than clamping it.
#[pyfunction(name = "beta_from_moments")]
fn beta_from_moments_py(mean: f64, variance: f64) -> PyResult<(f64, f64)> {
    let h = antecedent::inference::BetaHyperparameters::from_moments(mean, variance)
        .map_err(pyvalue)?;
    Ok((h.alpha, h.beta))
}

/// Build a Beta prior from `mean` and a caller-declared prior-strength
/// `ess` exactly (`alpha + beta - 2` convention); no `variance` parameter.
/// See `antecedent::inference::BetaHyperparameters::from_mean_and_ess` for the
/// full contract.
#[pyfunction(name = "beta_from_mean_and_ess")]
fn beta_from_mean_and_ess_py(mean: f64, ess: f64) -> PyResult<(f64, f64)> {
    let h = antecedent::inference::BetaHyperparameters::from_mean_and_ess(mean, ess)
        .map_err(pyvalue)?;
    Ok((h.alpha, h.beta))
}

/// Moment-match a Gamma prior to `(mean, variance)` exactly (`shape - 1`
/// convention for the resulting `.ess()`). See
/// `antecedent::inference::GammaHyperparameters::from_moments` for the full
/// contract; errors on out-of-support input rather than clamping it.
#[pyfunction(name = "gamma_from_moments")]
fn gamma_from_moments_py(mean: f64, variance: f64) -> PyResult<(f64, f64)> {
    let h = antecedent::inference::GammaHyperparameters::from_moments(mean, variance)
        .map_err(pyvalue)?;
    Ok((h.shape, h.rate))
}

/// Build a Gamma prior from `mean` and a caller-declared prior-strength
/// `ess` exactly (`shape - 1` convention); no `variance` parameter. See
/// `antecedent::inference::GammaHyperparameters::from_mean_and_ess` for the full
/// contract.
#[pyfunction(name = "gamma_from_mean_and_ess")]
fn gamma_from_mean_and_ess_py(mean: f64, ess: f64) -> PyResult<(f64, f64)> {
    let h = antecedent::inference::GammaHyperparameters::from_mean_and_ess(mean, ess)
        .map_err(pyvalue)?;
    Ok((h.shape, h.rate))
}

/// Owned payload for applying a composed external prior after GIL release.
pub(crate) struct OwnedComposedPrior {
    /// Hydrated external sources.
    pub sources: Vec<ExternalPriorSource>,
    /// Requested alphas.
    pub alphas_requested: Vec<f64>,
    /// Applied alphas (after optional offline conflict shrink).
    pub alphas_applied: Vec<f64>,
    /// Optional conflict policy for data-bound re-shrink.
    pub conflict: Option<ConflictPolicy>,
    /// Restriction ids to preserve (e.g. transport assumptions).
    pub assumption_ids: Vec<String>,
    /// Original baseline and declared composed coefficient moments.
    pub baseline_mean: Vec<f64>,
    pub baseline_variance: Vec<f64>,
    pub declared_mean: Vec<f64>,
    pub declared_variance: Vec<f64>,
    /// Names of the coefficient coordinates, when the sources declared them.
    pub coefficient_names: Option<Vec<String>>,
}

/// Parse a composed-prior dict into an owned payload.
pub(crate) fn owned_composed_prior_from_dict(
    composed: &Bound<'_, PyDict>,
) -> PyResult<OwnedComposedPrior> {
    let sources_obj = composed
        .get_item("sources")?
        .ok_or_else(|| crate::value_err("composed_prior.sources required"))?;
    let sources_list = sources_obj.cast::<PyList>()?;
    let sources = sources_from_list(sources_list)?;
    let alphas_requested: Vec<f64> = match composed.get_item("alphas_requested")? {
        Some(v) => v.extract()?,
        None => sources.iter().map(|s| s.weight.alpha).collect(),
    };
    let alphas_applied: Vec<f64> = match composed.get_item("alphas_applied")? {
        Some(v) => v.extract()?,
        None => alphas_requested.clone(),
    };
    let conflict = match composed.get_item("conflict")? {
        None => None,
        Some(v) if v.is_none() => None,
        Some(v) => conflict_policy_from_dict(Some(v.cast::<PyDict>()?))?,
    };
    let assumption_ids: Vec<String> = match composed.get_item("assumption_ids")? {
        None => Vec::new(),
        Some(v) if v.is_none() => Vec::new(),
        Some(v) => v.extract()?,
    };
    let baseline_mean: Vec<f64> = composed
        .get_item("baseline_mean")?
        .ok_or_else(|| crate::value_err("composed prior lacks its baseline; recompose it"))?
        .extract()?;
    let baseline_variance: Vec<f64> = composed
        .get_item("baseline_variance")?
        .ok_or_else(|| crate::value_err("composed prior lacks its baseline; recompose it"))?
        .extract()?;
    let declared_mean: Vec<f64> = composed
        .get_item("mean")?
        .ok_or_else(|| crate::value_err("composed prior mean required"))?
        .extract()?;
    let declared_variance: Vec<f64> = composed
        .get_item("variance")?
        .ok_or_else(|| crate::value_err("composed prior variance required"))?
        .extract()?;
    let coefficient_names: Option<Vec<String>> = match composed.get_item("coefficient_names")? {
        None => None,
        Some(v) if v.is_none() => None,
        Some(v) => Some(v.extract()?),
    };
    Ok(OwnedComposedPrior {
        sources,
        alphas_requested,
        alphas_applied,
        conflict,
        assumption_ids,
        baseline_mean,
        baseline_variance,
        declared_mean,
        declared_variance,
        coefficient_names,
    })
}

/// Build [`BayesianConfig`] external compose from owned composed-prior data.
pub(crate) fn apply_owned_composed_prior(
    cfg: antecedent::BayesianConfig,
    owned: OwnedComposedPrior,
) -> PyResult<antecedent::BayesianConfig> {
    use antecedent::schema::PriorAssumption;
    use std::sync::Arc;

    let baseline_n = owned
        .sources
        .first()
        .and_then(|s| s.prior.gaussian_coefficients().map(GaussianCoefficientPrior::len))
        .ok_or_else(|| crate::value_err("composed prior sources empty"))?;
    if owned.baseline_mean.len() != baseline_n || owned.baseline_variance.len() != baseline_n {
        return Err(crate::value_err(
            "composed prior baseline dimension differs from its sources; recompose it",
        ));
    }
    let supplied = prior_set_from_moments(&owned.baseline_mean, &owned.baseline_variance)?;
    let mut baseline = PriorSet::weakly_informative(baseline_n);
    baseline.specs[0] = supplied.specs[0].clone();
    let ctx = crate::py_execution_context(0, 1);
    let mut prior_composed = antecedent::Study::compile_external_prior_composition_with_alphas(
        owned.sources.clone(),
        owned.alphas_requested.clone(),
        owned.alphas_applied.clone(),
        baseline.clone(),
        &ctx,
    )
    .map_err(py_err)?
    .compose(&ctx)
    .map_err(composition_err)?;
    let coefficients = prior_composed
        .prior
        .gaussian_coefficients()
        .ok_or_else(|| crate::value_err("composed prior has no Gaussian coefficients"))?;
    if coefficients.mean.as_ref() != owned.declared_mean.as_slice()
        || coefficients.variance.as_ref() != owned.declared_variance.as_slice()
    {
        return Err(crate::value_err(
            "composed prior moments disagree with its baseline and sources; recompose it",
        ));
    }
    for id in &owned.assumption_ids {
        if prior_composed.prior.restrictions.iter().any(|r| r.id.as_ref() == id.as_str()) {
            continue;
        }
        prior_composed.prior.restrictions.push(PriorAssumption {
            id: Arc::from(id.as_str()),
            description: Arc::from(format!("Preserved prior-bank assumption `{id}`")),
        });
    }
    if let Some(names) = &owned.coefficient_names {
        prior_composed.prior.restrictions.push(PriorAssumption {
            id: Arc::from(format!("external_prior_coordinates:{}", names.join(","))),
            description: Arc::from(
                "the composed prior's coefficient coordinates are named and map by name onto the \
                 target's coefficient columns",
            ),
        });
        prior_composed = prior_composed
            .with_coefficient_names(names.iter().map(|n| Arc::from(n.as_str())).collect())
            .map_err(pyvalue)?;
    }
    Ok(cfg.prior_from_composed_with_baseline(
        owned.sources,
        prior_composed,
        owned.conflict,
        baseline,
    ))
}

/// The outcome-nuisance prior of a cross-fitted AIPW estimate from a composed external prior.
///
/// The composition is re-run from its sources, baseline and applied alphas (the transport
/// weighting and the selected power-prior discount are already in those), checked against the
/// declared moments, and handed to the outcome regression with its coordinate names. A
/// conflict policy re-shrinks alpha against a Bayesian design, which the outcome regression
/// does not have, so it is refused.
pub(crate) fn outcome_prior_from_composed(
    composed: &Bound<'_, PyDict>,
) -> PyResult<antecedent::estimate::OutcomePriorSource> {
    let owned = owned_composed_prior_from_dict(composed)?;
    if owned.conflict.is_some() {
        return Err(crate::value_err(
            "a conflict policy re-shrinks alpha against a Bayesian design, which the outcome \
             regression of DML / Aipw does not have; compose with conflict_signals to shrink \
             alpha offline, or drop the policy",
        ));
    }
    let cfg = apply_owned_composed_prior(antecedent::BayesianConfig::conjugate(), owned)?;
    let external = cfg
        .external_compose
        .as_deref()
        .ok_or_else(|| crate::value_err("the composed prior was not retained"))?;
    antecedent::inference::outcome_prior_source_from_composed(&external.composed).map_err(py_err)
}

/// The outcome-nuisance prior of a cross-fitted AIPW estimate whose power-prior discount is
/// selected from the table the study analyses: the declaration is kept on the estimator and
/// the study resolves it against its own table (every completed table of an imputation selects
/// its own discount).
pub(crate) fn outcome_prior_from_alpha_selection(
    declaration: &Bound<'_, PyDict>,
) -> PyResult<antecedent::estimate::OutcomePriorSource> {
    let item = |key: &str| {
        declaration.get_item(key)?.ok_or_else(|| {
            crate::value_err(format!("estimator_config['alpha_selection'] is missing `{key}`"))
        })
    };
    let sources = sources_from_list(item("sources")?.cast::<PyList>()?)?;
    let baseline_mean: Vec<f64> = item("baseline_mean")?.extract()?;
    let baseline_variance: Vec<f64> = item("baseline_variance")?.extract()?;
    let baseline = prior_set_from_moments(&baseline_mean, &baseline_variance)?;
    let names: Vec<String> = item("coefficient_names")?.extract()?;
    let criterion: String = item("criterion")?.extract()?;
    let folds: usize = item("folds")?.extract()?;
    let grid: Option<Vec<f64>> = declaration
        .get_item("grid")?
        .filter(|value| !value.is_none())
        .map(|value| value.extract())
        .transpose()?;
    let level: f64 = item("level")?.extract()?;
    let discrepancy_bound: Option<f64> = declaration
        .get_item("discrepancy_bound")?
        .filter(|value| !value.is_none())
        .map(|value| value.extract())
        .transpose()?;
    let seed: u64 = item("seed")?.extract()?;
    let options = alpha_options(&criterion, folds, grid, level, discrepancy_bound, seed)?;
    Ok(antecedent::estimate::OutcomePriorSource::from_alpha_selection(
        antecedent::estimate::AlphaSelectionRequest {
            sources,
            baseline,
            coefficient_names: names.into_iter().map(std::sync::Arc::from).collect(),
            options,
        },
    ))
}

/// Transfer an aligned parameter-posterior artifact into a known-variance Gaussian prior.
///
/// The source identity is supplied independently of the artifact bytes; `source_to_target` is
/// one stable source-to-target variable-id pair per coefficient and `target_quantities_json` the
/// target's coefficient quantities in design-column order. Returns the prior's coefficient
/// moments (conjugate scale `V0`, correlation and the known residual variance) and the
/// assumptions it records. Refusals (identity, meaning, map, scale, alignment) raise.
#[pyfunction(name = "mapped_posterior_transfer")]
#[pyo3(signature = (
    artifact,
    expected_source_json,
    source_to_target,
    target_quantities_json,
    target_snapshot_id,
    target_contract_id,
    baseline_variance,
    known_residual_variance,
    memory_bytes=None,
    cancel=None,
))]
#[allow(clippy::too_many_arguments)]
fn mapped_posterior_transfer_py<'py>(
    py: Python<'py>,
    artifact: &[u8],
    expected_source_json: &str,
    source_to_target: Vec<(String, String)>,
    target_quantities_json: &str,
    target_snapshot_id: &str,
    target_contract_id: &str,
    baseline_variance: f64,
    known_residual_variance: f64,
    memory_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<Bound<'py, PyDict>> {
    let memory_bytes = memory_bytes.map(crate::bridge::Limit::get);
    let ctx = crate::transport_common::execution_context(0, memory_bytes, cancel);
    let artifact = crate::bridge::family_input(artifact, DISTRIBUTION_KIND)?;
    let artifact = artifact.as_slice();
    let expected: DistributionIdentity =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(expected_source_json)?)
            .map_err(pyvalue)?;
    let targets: Vec<ScientificQuantityWire> =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(target_quantities_json)?)
            .map_err(pyvalue)?;
    let n = targets.len();
    let mut baseline = prior_set_from_moments(&vec![0.0; n], &vec![baseline_variance; n])?;
    baseline.push(PriorSpec::KnownResidualVariance(known_residual_variance));
    let prior = mapped_posterior_transfer_with(
        artifact,
        &MappedTransferSpec {
            expected_source: &expected,
            source_to_target: &source_to_target,
            target_quantities: &targets,
            target_snapshot_id,
            target_contract_id,
            baseline: &baseline,
        },
        &ctx,
    )
    .map_err(py_err)?;
    let coefficients = prior
        .gaussian_coefficients()
        .ok_or_else(|| crate::value_err("the transferred prior has no coefficient prior"))?;
    let out = PyDict::new(py);
    out.set_item("mean", coefficients.mean.to_vec())?;
    out.set_item("scale_variance", coefficients.variance.to_vec())?;
    out.set_item(
        "correlation",
        prior.coefficient_correlation().map(|correlation| {
            correlation.matrix().chunks(correlation.dim()).map(<[f64]>::to_vec).collect::<Vec<_>>()
        }),
    )?;
    out.set_item("known_residual_variance", prior.known_residual_variance())?;
    let restrictions = PyList::empty(py);
    for restriction in &prior.restrictions {
        let item = PyDict::new(py);
        item.set_item("id", restriction.id.as_ref())?;
        item.set_item("description", restriction.description.as_ref())?;
        restrictions.append(item)?;
    }
    out.set_item("restrictions", restrictions)?;
    Ok(out)
}

fn interval_dict(
    py: Python<'_>,
    mean: f64,
    variance: f64,
    interval: (f64, f64),
    level: f64,
) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("mean", mean)?;
    d.set_item("variance", variance)?;
    d.set_item("lower", interval.0)?;
    d.set_item("upper", interval.1)?;
    d.set_item("level", level)?;
    Ok(d)
}

fn beta_posterior_dict<'py>(
    py: Python<'py>,
    posterior: &antecedent::inference::BetaBinomialPosterior,
    level: f64,
    predictive_trials: Option<u64>,
) -> PyResult<Bound<'py, PyDict>> {
    let interval = posterior.credible_interval(level).map_err(pyvalue)?;
    let d = interval_dict(py, posterior.mean(), posterior.variance(), interval, level)?;
    let post = antecedent::inference::beta_binomial_posterior_hyperparameters(posterior);
    d.set_item("alpha", post.alpha)?;
    d.set_item("beta", post.beta)?;
    d.set_item("successes", posterior.successes())?;
    d.set_item("trials", posterior.trials())?;
    d.set_item("log_marginal_likelihood", posterior.log_marginal_likelihood())?;
    if let Some(m) = predictive_trials {
        let pmf = (0..=m)
            .map(|j| posterior.predictive_pmf(m, j))
            .collect::<Result<Vec<_>, _>>()
            .map_err(pyvalue)?;
        let predictive = PyDict::new(py);
        predictive.set_item("trials", m)?;
        predictive.set_item("mean", posterior.predictive_mean(m))?;
        predictive.set_item("variance", posterior.predictive_variance(m))?;
        predictive.set_item("pmf", pmf)?;
        d.set_item("predictive", predictive)?;
    }
    Ok(d)
}

/// Beta-Binomial posterior of a proportion: closed-form `Beta(alpha + k, beta + n - k)`,
/// equal-tailed credible interval, log marginal likelihood and optional posterior predictive.
#[pyfunction(name = "beta_binomial_posterior")]
#[pyo3(signature = (successes, trials, alpha, beta, *, level=0.95, predictive_trials=None))]
fn beta_binomial_posterior_py(
    py: Python<'_>,
    successes: u64,
    trials: u64,
    alpha: f64,
    beta: f64,
    level: f64,
    predictive_trials: Option<u64>,
) -> PyResult<Bound<'_, PyDict>> {
    let prior = antecedent::inference::BetaHyperparameters { alpha, beta };
    let posterior = antecedent::inference::BetaBinomialPosterior::new(prior, successes, trials)
        .map_err(pyvalue)?;
    beta_posterior_dict(py, &posterior, level, predictive_trials)
}

/// Exceedance posterior `P(Y > threshold)` within one cell under a Beta prior.
#[pyfunction(name = "exceedance_posterior")]
#[pyo3(signature = (outcomes, threshold, alpha, beta, *, level=0.95, predictive_trials=None))]
fn exceedance_posterior_py(
    py: Python<'_>,
    outcomes: Vec<f64>,
    threshold: f64,
    alpha: f64,
    beta: f64,
    level: f64,
    predictive_trials: Option<u64>,
) -> PyResult<Bound<'_, PyDict>> {
    let mut set = PriorSet::new();
    set.push(PriorSpec::Beta(antecedent::inference::BetaHyperparameters { alpha, beta }));
    let posterior =
        antecedent::inference::BetaBinomialPosterior::from_exceedance(&set, &outcomes, threshold)
            .map_err(pyvalue)?;
    beta_posterior_dict(py, &posterior, level, predictive_trials)
}

/// Gamma-Poisson posterior of a rate: closed-form `Gamma(shape + sum(y), rate + sum(t))`,
/// equal-tailed credible interval, log marginal likelihood and optional posterior predictive.
#[pyfunction(name = "gamma_poisson_posterior")]
#[pyo3(signature = (
    counts, shape, rate, *, exposures=None, level=0.95, predictive_exposure=None,
    predictive_max=None,
))]
#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a plain argument list over the Python signature; the predictive bound is a small non-negative count"
)]
fn gamma_poisson_posterior_py(
    py: Python<'_>,
    counts: Vec<u64>,
    shape: f64,
    rate: f64,
    exposures: Option<Vec<f64>>,
    level: f64,
    predictive_exposure: Option<f64>,
    predictive_max: Option<u64>,
) -> PyResult<Bound<'_, PyDict>> {
    let prior = antecedent::inference::GammaHyperparameters { shape, rate };
    let posterior = antecedent::inference::GammaPoissonPosterior::from_counts(
        prior,
        &counts,
        exposures.as_deref(),
    )
    .map_err(pyvalue)?;
    let interval = posterior.credible_interval(level).map_err(pyvalue)?;
    let d = interval_dict(py, posterior.mean(), posterior.variance(), interval, level)?;
    let post = antecedent::inference::gamma_poisson_posterior_hyperparameters(&posterior);
    d.set_item("shape", post.shape)?;
    d.set_item("rate", post.rate)?;
    d.set_item("total_count", posterior.total_count())?;
    d.set_item("exposure", posterior.exposure())?;
    d.set_item("log_marginal_likelihood", posterior.log_marginal_likelihood())?;
    if let Some(t) = predictive_exposure {
        let top = predictive_max.unwrap_or_else(|| posterior.predictive_table_bound(t));
        let pmf = (0..=top)
            .map(|y| posterior.predictive_pmf(y, t))
            .collect::<Result<Vec<_>, _>>()
            .map_err(pyvalue)?;
        let predictive = PyDict::new(py);
        predictive.set_item("exposure", t)?;
        predictive.set_item("mean", posterior.predictive_mean(t))?;
        predictive.set_item("variance", posterior.predictive_variance(t))?;
        predictive.set_item("pmf", pmf)?;
        d.set_item("predictive", predictive)?;
    }
    Ok(d)
}

fn alpha_options(
    criterion: &str,
    folds: usize,
    grid: Option<Vec<f64>>,
    level: f64,
    discrepancy_bound: Option<f64>,
    seed: u64,
) -> PyResult<antecedent::inference::AlphaSelectionOptions> {
    let criterion = match criterion {
        "empirical_bayes" => antecedent::inference::AlphaCriterion::EmpiricalBayes,
        "cross_validated" => antecedent::inference::AlphaCriterion::CrossValidated { folds },
        other => {
            return Err(crate::value_err(format!(
                "criterion must be `empirical_bayes` or `cross_validated`, got `{other}`"
            )));
        }
    };
    let mut options = antecedent::inference::AlphaSelectionOptions::new(criterion);
    if let Some(grid) = grid {
        options.grid = grid;
    }
    options.level = level;
    options.discrepancy_bound = discrepancy_bound;
    options.seed = seed;
    Ok(options)
}

fn report_dict<'py>(
    py: Python<'py>,
    report: &antecedent::inference::SelectedAlphaReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("criterion", report.criterion.name())?;
    d.set_item("selected_alpha", report.selected_alpha)?;
    d.set_item("estimate", report.estimate)?;
    d.set_item("level", report.level)?;
    d.set_item("interval", report.interval)?;
    d.set_item("conditional_interval", report.conditional_interval)?;
    d.set_item("uniform_interval", report.uniform_interval)?;
    d.set_item("discrepancy_bound", report.discrepancy_bound)?;
    d.set_item("provenance_id", report.provenance_id())?;
    let rows = PyList::empty(py);
    for row in &report.sensitivity {
        let r = PyDict::new(py);
        r.set_item("alpha", row.alpha)?;
        r.set_item("score", row.score)?;
        r.set_item("estimate", row.estimate)?;
        r.set_item("lower", row.lower)?;
        r.set_item("upper", row.upper)?;
        rows.append(r)?;
    }
    d.set_item("sensitivity", rows)?;
    Ok(d)
}

/// Choose the power-prior discount of source counts for a Beta-Binomial target.
#[pyfunction(name = "select_beta_power_prior_alpha")]
#[pyo3(signature = (
    source_successes, source_trials, outcomes, base_alpha, base_beta, *,
    criterion="empirical_bayes", folds=5, grid=None, level=0.95, discrepancy_bound=None, seed=0,
))]
#[allow(clippy::too_many_arguments)]
fn select_beta_power_prior_alpha_py<'py>(
    py: Python<'py>,
    source_successes: u64,
    source_trials: u64,
    outcomes: Vec<bool>,
    base_alpha: f64,
    base_beta: f64,
    criterion: &str,
    folds: usize,
    grid: Option<Vec<f64>>,
    level: f64,
    discrepancy_bound: Option<f64>,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let options = alpha_options(criterion, folds, grid, level, discrepancy_bound, seed)?;
    let source = antecedent::inference::BetaSource {
        base: antecedent::inference::BetaHyperparameters { alpha: base_alpha, beta: base_beta },
        successes: source_successes,
        trials: source_trials,
    };
    // The compiled `PowerPriorBetaSelection` route: the same kernel selection behind its
    // unit's support gate. The selection reads the options' seed, never the context's.
    let ctx = crate::py_execution_context(seed, 1);
    let (prior, report) =
        antecedent::Study::compile_beta_power_prior_selection(source, outcomes, options, &ctx)
            .map_err(py_err)?
            .select_prior(&ctx)
            .map_err(pyvalue)?;
    let d = report_dict(py, &report)?;
    d.set_item("prior", (prior.alpha, prior.beta))?;
    Ok(d)
}

/// Choose the power-prior discount of a source rate for a Gamma-Poisson target.
#[pyfunction(name = "select_gamma_power_prior_alpha")]
#[pyo3(signature = (
    source_total_count, source_exposure, counts, base_shape, base_rate, *,
    criterion="empirical_bayes", folds=5, grid=None, level=0.95, discrepancy_bound=None, seed=0,
))]
#[allow(clippy::too_many_arguments)]
fn select_gamma_power_prior_alpha_py<'py>(
    py: Python<'py>,
    source_total_count: u64,
    source_exposure: f64,
    counts: Vec<u64>,
    base_shape: f64,
    base_rate: f64,
    criterion: &str,
    folds: usize,
    grid: Option<Vec<f64>>,
    level: f64,
    discrepancy_bound: Option<f64>,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let options = alpha_options(criterion, folds, grid, level, discrepancy_bound, seed)?;
    let source = antecedent::inference::GammaSource {
        base: antecedent::inference::GammaHyperparameters { shape: base_shape, rate: base_rate },
        total_count: source_total_count,
        exposure: source_exposure,
    };
    // The compiled `PowerPriorGammaSelection` route, as for the Beta selection.
    let ctx = crate::py_execution_context(seed, 1);
    let (prior, report) =
        antecedent::Study::compile_gamma_power_prior_selection(source, counts, options, &ctx)
            .map_err(py_err)?
            .select_prior(&ctx)
            .map_err(pyvalue)?;
    let d = report_dict(py, &report)?;
    d.set_item("prior", (prior.shape, prior.rate))?;
    Ok(d)
}

/// Choose the power-prior discount of external Gaussian sources for a linear target.
#[pyfunction(name = "select_linear_power_prior_alpha")]
#[pyo3(signature = (
    sources, baseline_mean, baseline_variance, x, y, functional, *,
    known_residual_variance=None, criterion="empirical_bayes", folds=5, grid=None,
    level=0.95, discrepancy_bound=None, seed=0,
))]
#[allow(clippy::too_many_arguments)]
fn select_linear_power_prior_alpha_py<'py>(
    py: Python<'py>,
    sources: &Bound<'py, PyList>,
    baseline_mean: Vec<f64>,
    baseline_variance: Vec<f64>,
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    functional: Vec<f64>,
    known_residual_variance: Option<f64>,
    criterion: &str,
    folds: usize,
    grid: Option<Vec<f64>>,
    level: f64,
    discrepancy_bound: Option<f64>,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let srcs = sources_from_list(sources)?;
    let mut baseline = prior_set_from_moments(&baseline_mean, &baseline_variance)?;
    if let Some(v) = known_residual_variance {
        baseline.push(PriorSpec::KnownResidualVariance(v));
    }
    let n_rows = x.len();
    let n_cols = x.first().map_or(0, Vec::len);
    if x.iter().any(|row| row.len() != n_cols) {
        return Err(crate::value_err("design rows must all have the same length"));
    }
    let flat: Vec<f64> = x.into_iter().flatten().collect();
    let options = alpha_options(criterion, folds, grid, level, discrepancy_bound, seed)?;
    let target = antecedent::inference::LinearTarget {
        x: &flat,
        y: &y,
        n_rows,
        n_cols,
        functional: &functional,
    };
    // The compiled `PowerPriorLinearSelection` route, as for the Beta selection.
    let ctx = crate::py_execution_context(seed, 1);
    let (composed, report) = antecedent::Study::compile_linear_power_prior_selection(
        srcs, baseline, target, options, &ctx,
    )
    .map_err(py_err)?
    .select_prior(&ctx)
    .map_err(pyvalue)?;
    let d = report_dict(py, &report)?;
    let coefficients = composed
        .prior
        .gaussian_coefficients()
        .ok_or_else(|| crate::value_err("composed prior has no Gaussian coefficients"))?;
    d.set_item("composed_mean", coefficients.mean.to_vec())?;
    d.set_item("composed_variance", coefficients.variance.to_vec())?;
    // The Rust `select_linear_prior` result, in the shape of a composition: Python wraps it.
    d.set_item("composed", composed_to_dict(py, &composed)?)?;
    Ok(d)
}

/// Compose count sources into one Beta (`family="beta"`, sources `(successes, trials, alpha)`)
/// or Gamma (`family="gamma"`, sources `(total count, exposure, alpha)`) power prior.
#[pyfunction(name = "compose_count_power_priors")]
fn compose_count_power_priors_py(
    family: &str,
    base: (f64, f64),
    sources: Vec<(f64, f64, f64)>,
) -> PyResult<(f64, f64)> {
    // The compiled `ExternalPriorComposition` route: the same count composition behind its
    // unit's support gate. It does not read the context's seed.
    let ctx = crate::py_execution_context(0, 1);
    match family {
        "beta" => {
            let counts = sources
                .iter()
                .map(|&(k, n, a)| Ok((whole(k)?, whole(n)?, a)))
                .collect::<PyResult<Vec<_>>>()?;
            let h = antecedent::Study::compile_beta_power_prior_composition(
                antecedent::inference::BetaHyperparameters { alpha: base.0, beta: base.1 },
                counts,
                &ctx,
            )
            .map_err(py_err)?
            .compose(&ctx)
            .map_err(composition_err)?;
            Ok((h.alpha, h.beta))
        }
        "gamma" => {
            let counts = sources
                .iter()
                .map(|&(s, e, a)| Ok((whole(s)?, e, a)))
                .collect::<PyResult<Vec<_>>>()?;
            let h = antecedent::Study::compile_gamma_power_prior_composition(
                antecedent::inference::GammaHyperparameters { shape: base.0, rate: base.1 },
                counts,
                &ctx,
            )
            .map_err(py_err)?
            .compose(&ctx)
            .map_err(composition_err)?;
            Ok((h.shape, h.rate))
        }
        other => Err(crate::value_err(format!("unknown count prior family `{other}`"))),
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a count validated as a non-negative whole number"
)]
fn whole(value: f64) -> PyResult<u64> {
    if value.is_finite() && value >= 0.0 && value.fract() == 0.0 {
        Ok(value as u64)
    } else {
        Err(crate::value_err("source counts are non-negative whole numbers"))
    }
}

/// Apply a declared coordinate mapping (`identical_coefficient_subspace`, `named_parameters` with
/// `pairs`, or `effect_functional`) to the names of a composed prior.
#[pyfunction(name = "rename_composed_coordinates")]
#[pyo3(signature = (names, kind, pairs=None))]
fn rename_composed_coordinates_py(
    names: Vec<String>,
    kind: &str,
    pairs: Option<Vec<(String, String)>>,
) -> PyResult<Vec<String>> {
    use antecedent::inference::CoordinateMapping;
    let names: Vec<std::sync::Arc<str>> =
        names.iter().map(|n| std::sync::Arc::from(n.as_str())).collect();
    let pairs = pairs.unwrap_or_default();
    let mapping = match kind {
        "identical_coefficient_subspace" => CoordinateMapping::Identical,
        "named_parameters" => CoordinateMapping::Named(&pairs),
        "effect_functional" => CoordinateMapping::EffectFunctional,
        other => return Err(crate::value_err(format!("unknown prior mapping `{other}`"))),
    };
    antecedent::inference::rename_coordinates(&names, mapping)
        .map(|renamed| renamed.iter().map(std::string::ToString::to_string).collect())
        .map_err(pyvalue)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(beta_binomial_posterior_py, m)?)?;
    m.add_function(wrap_pyfunction!(exceedance_posterior_py, m)?)?;
    m.add_function(wrap_pyfunction!(gamma_poisson_posterior_py, m)?)?;
    m.add_function(wrap_pyfunction!(select_beta_power_prior_alpha_py, m)?)?;
    m.add_function(wrap_pyfunction!(select_gamma_power_prior_alpha_py, m)?)?;
    m.add_function(wrap_pyfunction!(select_linear_power_prior_alpha_py, m)?)?;
    m.add_function(wrap_pyfunction!(compose_count_power_priors_py, m)?)?;
    m.add_function(wrap_pyfunction!(rename_composed_coordinates_py, m)?)?;
    m.add_function(wrap_pyfunction!(prior_catalog_filter, m)?)?;
    m.add_function(wrap_pyfunction!(prior_catalog_rank, m)?)?;
    m.add_function(wrap_pyfunction!(encode_prior_source_meta, m)?)?;
    m.add_function(wrap_pyfunction!(decode_prior_source_meta, m)?)?;
    m.add_function(wrap_pyfunction!(compose_external_priors_py, m)?)?;
    m.add_function(wrap_pyfunction!(compose_external_priors_for_target_py, m)?)?;
    m.add_function(wrap_pyfunction!(transport_kernel_weights_py, m)?)?;
    m.add_function(wrap_pyfunction!(transport_bandwidth_sensitivity_py, m)?)?;
    m.add_function(wrap_pyfunction!(mapped_posterior_transfer_py, m)?)?;
    m.add_function(wrap_pyfunction!(shrink_alpha_py, m)?)?;
    m.add_function(wrap_pyfunction!(beta_from_moments_py, m)?)?;
    m.add_function(wrap_pyfunction!(beta_from_mean_and_ess_py, m)?)?;
    m.add_function(wrap_pyfunction!(gamma_from_moments_py, m)?)?;
    m.add_function(wrap_pyfunction!(gamma_from_mean_and_ess_py, m)?)?;
    Ok(())
}

#[cfg(test)]
mod compiled_refusal_tests {
    use super::{composition_err, transport_err};
    use antecedent::inference::{ProbError, TransportError};
    use pyo3::prelude::*;

    fn reason_code(py: Python<'_>, error: &PyErr) -> Option<String> {
        error.value(py).getattr("reason_code").ok().and_then(|code| code.extract().ok())
    }

    #[test]
    fn a_unit_refusal_of_a_compiled_prior_route_is_the_refusal_class_with_its_code() {
        Python::initialize();
        Python::attach(|py| {
            let not_supported = antecedent::reason::reason_code!("not_supported");
            let detail = antecedent::reason::reason_details::prior_composition::UNIT_NOT_SUPPORTED;
            let message = format!("{detail}: the unit is not supported");
            let transport = transport_err(TransportError::Refused {
                code: not_supported,
                message: message.clone(),
            });
            let composition = composition_err(ProbError::Refused {
                code: not_supported,
                message: message.clone(),
            });
            for error in [transport, composition] {
                assert!(error.is_instance_of::<crate::CausalUnsupportedError>(py));
                assert_eq!(reason_code(py, &error).as_deref(), Some(not_supported));
                let text = error.value(py).to_string();
                assert!(text.contains(detail), "{text}");
            }
        });
    }

    #[test]
    fn other_transport_and_composition_errors_stay_invalid_input() {
        Python::initialize();
        Python::attach(|py| {
            let invalid = transport_err(TransportError::InvalidWeights { message: "empty" });
            let policy = composition_err(ProbError::from(TransportError::InvalidWeights {
                message: "empty",
            }));
            for error in [invalid, policy] {
                assert!(!error.is_instance_of::<crate::CausalUnsupportedError>(py));
            }
        });
    }
}
