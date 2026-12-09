//! Python bridge for the mechanism revision lifecycle.
//!
//! A session holds the versions of a composition's mechanisms. Python declares a revision (a
//! refit, a specialization, an alternative, a merge, a supersession or a retirement), the
//! evidence roles it rests on and the claims that depend on it; the classification, the
//! identification-reuse decision, the ledger's overlap and standing checks, the stacking weights,
//! the partial pooling, the artifact and every refusal are Rust's. A refusal comes back as
//! structured JSON (every defect found, in checker order) for the Python layer to raise as a
//! typed exception, and a refused revision leaves the session as it was.
//!
//! Every handle method that changes a session works on a copy and replaces the session only on
//! success.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::PreparedMechanismComposition;
use antecedent::analysis::evidence_ledger::SourceId;
use antecedent::analysis::inverse_query::{AtomEvidence, DecisionContract};
use antecedent::analysis::mechanism_revision::{
    CandidateDependence, ClassVerdict, ConsumedRevisionPayload, ContinuityHandling, DecisionArm,
    DiscoveredEdge, DiscoveredEndpoint, DiscoveredMark, DiscoveredStructureView,
    EvidenceMembership, EvidenceRole, FiniteValidationRows, JointBetweenSpec, JointMemberSpec,
    JointPoolingSpec, JointWithinSpec, MechanismPoolingRequest, MechanismRevisionReport,
    MechanismRevisionSession, MechanismVersionId, ModelExchangeability, PooledMechanismSet,
    PoolingMemberSpec, PoolingTarget, ProposalReport, RetainedDerivation, RevisionContext,
    RevisionOptions, RevisionVerification, SampleTable, StackCandidate, StackValidation,
    StackedDecisionPrior, StackedDecisionState, StackedMechanismComposition, StackedPriorConfig,
    StackedQueryWire, StackedWeightBasis, StackingConfig, StateUncertainty, TauTreatment,
    consume_mechanism_revision_artifact,
};
use antecedent::contract::ExternalRefusal;
use antecedent::design::decision_artifact::contract_from_json_refusal_within;
use antecedent::gcm::compose::{Domain, MechanismUncertainty, UncertaintyMeaning};
use antecedent::identify::CompiledIdentificationProduct;
use antecedent::io::compiled_identification_wire::CompiledIdentificationWire;
use antecedent::io::quantity_wire::ScientificQuantityWire;
use antecedent::io::scientific_target_wire::ScientificTargetWire;
use antecedent::scientific::SemanticDigest;
use antecedent::scientific::{ScientificQuantity, ScientificTarget};
use antecedent::{EvidenceLedgerSession, MechanismCompositionRefusal, MechanismInput};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use serde_json::{Map, Value as Json, json};

use crate::bridge::external_refusal_json;
use crate::distribution_api::PyJointDistributionArtifact;
use crate::evidence_ledger_api::EvidenceLedgerHandle;
use crate::measurement_model_api::{
    flag, list, member, object, opt_flag, opt_text, parse, present, text, texts,
};
use crate::mechanism_composition_api::{
    PreparedCompositionHandle, borrowed, parse_contrast, parse_dependence,
    parse_finite_interventions, parse_interventions, parse_mechanism, parse_parameter_id,
    parse_refit, parse_terms, refusal_json, source_json, term_json,
};
use crate::transport_common::execution_context;

/// One structure's evidence on the wire: id, status, joint law and unevaluated reason.
type ScenarioWire = (String, String, Option<PyJointDistributionArtifact>, Option<String>);

type Refused<T> = (Option<T>, Option<String>);

fn refused<T>(refusal: &MechanismCompositionRefusal) -> Refused<T> {
    (None, Some(refusal_json(refusal)))
}

fn refused_external<T>(refusal: &ExternalRefusal) -> Refused<T> {
    (None, Some(external_refusal_json(refusal)))
}

// ---------------------------------------------------------------------------
// Declarations.
// ---------------------------------------------------------------------------

fn version_id(hex: &str) -> PyResult<MechanismVersionId> {
    MechanismVersionId::from_hex(hex)
        .ok_or_else(|| crate::value_err(format!("`{hex}` is not a mechanism version identity")))
}

fn source_id(hex: &str) -> PyResult<SourceId> {
    SourceId::from_hex(hex)
        .ok_or_else(|| crate::value_err(format!("`{hex}` is not an evidence source identity")))
}

fn digest_of(hex: &str, what: &str) -> PyResult<SemanticDigest> {
    let trimmed = hex.trim();
    if trimmed.len() != 64 || !trimmed.is_ascii() {
        return Err(crate::value_err(format!("{what} must be 64 hexadecimal characters")));
    }
    let mut bytes = [0_u8; 32];
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&trimmed[2 * index..2 * index + 2], 16)
            .map_err(|_| crate::value_err(format!("{what} must be hexadecimal")))?;
    }
    Ok(SemanticDigest::from_bytes(bytes))
}

fn role_of(name: &str) -> PyResult<EvidenceRole> {
    match name {
        "proposal" => Ok(EvidenceRole::Proposal),
        "fit" => Ok(EvidenceRole::Fit),
        "selection" => Ok(EvidenceRole::Selection),
        "validation" => Ok(EvidenceRole::Validation),
        other => Err(crate::value_err(format!("unknown evidence role `{other}`"))),
    }
}

fn parse_memberships(value: &Json) -> PyResult<Vec<EvidenceMembership>> {
    let entries =
        value.as_array().ok_or_else(|| crate::value_err("evidence memberships must be a list"))?;
    let mut out = Vec::with_capacity(entries.len());
    for entry in entries {
        let map = object(entry, "evidence membership")?;
        let sources = texts(map, "sources")?
            .iter()
            .map(|hex| source_id(hex))
            .collect::<PyResult<Vec<_>>>()?;
        let mut membership = EvidenceMembership::new(role_of(&text(map, "role")?)?, sources);
        if opt_flag(map, "declared_reuse")?.unwrap_or(false) {
            membership = membership.with_declared_reuse();
        }
        out.push(membership);
    }
    Ok(out)
}

/// What a revision is checked against, as Python declares it.
struct OptionsWire {
    memberships: Vec<EvidenceMembership>,
    require_derivation_reuse: bool,
    /// The identification derivation retained for the session's current composition, with the
    /// target it was derived for.
    derivation: Option<(ScientificTarget, CompiledIdentificationProduct, String)>,
}

impl OptionsWire {
    fn parse(text_json: &str) -> PyResult<Self> {
        let value = parse(text_json, "revision options")?;
        let map = object(&value, "revision options")?;
        Ok(Self {
            memberships: match present(map, "memberships") {
                None => Vec::new(),
                Some(memberships) => parse_memberships(memberships)?,
            },
            require_derivation_reuse: flag(map, "require_derivation_reuse")?,
            derivation: match present(map, "derivation") {
                None => None,
                Some(value) => Some(parse_derivation(value)?),
            },
        })
    }

    /// `derived_for` is the composition the retained derivation was made for: the session's
    /// composition before the revision.
    fn options<'a>(
        &'a self,
        ledger: Option<&'a EvidenceLedgerSession>,
        derived_for: Option<&'a PreparedMechanismComposition>,
    ) -> RevisionOptions<'a> {
        RevisionOptions {
            memberships: self.memberships.clone(),
            ledger,
            derivation: self.derivation.as_ref().zip(derived_for).map(
                |((target, product, _), derived_for)| RetainedDerivation {
                    product,
                    target,
                    derived_for,
                },
            ),
            require_derivation_reuse: self.require_derivation_reuse,
        }
    }
}

/// A retained derivation: `{"target": <scientific target wire>, "product": <compiled
/// identification wire>}`, both as the library writes them.
fn parse_derivation(
    value: &Json,
) -> PyResult<(ScientificTarget, CompiledIdentificationProduct, String)> {
    let map = object(value, "derivation")?;
    let target: ScientificTargetWire = serde_json::from_value(member(map, "target")?.clone())
        .map_err(|e| crate::value_err(format!("derivation target: {e}")))?;
    let target =
        target.to_domain().map_err(|e| crate::value_err(format!("derivation target: {e}")))?;
    let product: CompiledIdentificationWire =
        serde_json::from_value(member(map, "product")?.clone())
            .map_err(|e| crate::value_err(format!("derivation product: {e}")))?;
    let product = product
        .to_domain(&target)
        .map_err(|e| crate::value_err(format!("derivation product: {e}")))?;
    let premises = text(map, "premises")?;
    Ok((target, product, premises))
}

fn parse_context(text_json: &str) -> PyResult<RevisionContext> {
    let value = parse(text_json, "revision context")?;
    let map = object(&value, "revision context")?;
    Ok(RevisionContext {
        population_id: text(map, "population_id")?,
        regime_id: text(map, "regime_id")?,
    })
}

/// One claim a scene holds, as Python declares it.
#[derive(Clone)]
struct ClaimSpec {
    key: String,
    graph_identified: bool,
    identity: SemanticDigest,
    quantity: SemanticDigest,
    versions: Vec<MechanismVersionId>,
    derivation: Option<SemanticDigest>,
}

fn parse_claims(text_json: &str) -> PyResult<Vec<ClaimSpec>> {
    let value = parse(text_json, "claims")?;
    let entries = value.as_array().ok_or_else(|| crate::value_err("claims must be a list"))?;
    let mut out = Vec::with_capacity(entries.len());
    for entry in entries {
        let map = object(entry, "claim")?;
        let route = text(map, "route")?;
        let graph_identified = match route.as_str() {
            "graph_identified" => true,
            "model_conditional" => false,
            other => return Err(crate::value_err(format!("unknown claim route `{other}`"))),
        };
        out.push(ClaimSpec {
            key: text(map, "key")?,
            graph_identified,
            identity: digest_of(&text(map, "identity")?, "a claim identity")?,
            quantity: digest_of(&text(map, "quantity")?, "a claim quantity")?,
            versions: texts(map, "versions")?
                .iter()
                .map(|hex| version_id(hex))
                .collect::<PyResult<Vec<_>>>()?,
            derivation: opt_text(map, "derivation")?
                .map(|hex| digest_of(&hex, "a claim derivation"))
                .transpose()?,
        });
    }
    Ok(out)
}

/// A claim as the wire `scene` and `revalidate` read, on the named route (the type is the
/// contract's).
macro_rules! claim_wire {
    ($claim:expr, $route:expr) => {{
        let claim = $claim;
        json!({
            "key": claim.key,
            "route": $route,
            "identity": claim.identity.to_hex(),
            "derivation": claim.derivation.map(|derivation| derivation.to_hex()),
            "quantity": claim.quantity.to_hex(),
            "versions": claim.versions.iter().map(MechanismVersionId::to_hex).collect::<Vec<_>>(),
        })
        .to_string()
    }};
}

/// The claims of `specs` as the session builds them (the type is the contract's).
macro_rules! claims_of {
    ($session:expr, $specs:expr) => {
        $specs
            .iter()
            .map(|spec| {
                let mut claim = if spec.graph_identified {
                    $session.graph_identified_claim(&spec.key, spec.identity, spec.quantity)
                } else {
                    $session.model_conditional_claim(
                        &spec.key,
                        spec.identity,
                        spec.quantity,
                        spec.versions.clone(),
                    )
                };
                claim.derivation = spec.derivation;
                claim
            })
            .collect::<Vec<_>>()
    };
}

/// What a membership check found, as data (the report type is the contract's).
macro_rules! membership_wire {
    ($report:expr) => {{
        let report = $report;
        json!({
            "declared_reuse": report.declared_reuse().iter().map(|record| json!({
                "first": record.first.as_str(),
                "second": record.second.as_str(),
                "first_source": record.first_source.to_hex(),
                "second_source": record.second_source.to_hex(),
                "shared": record.shared,
            })).collect::<Vec<_>>(),
            "retired_sources": report.retired_sources().iter().map(|record| json!({
                "role": record.role.as_str(),
                "source": record.source.to_hex(),
                "standing": record.standing,
            })).collect::<Vec<_>>(),
            "unresolved": report.unresolved().iter().map(|issue| json!({
                "kind": issue.as_str(),
                "refusal": crate::mechanism_composition_api::one_refusal(
                    &issue.refusal().to_external()
                ),
            })).collect::<Vec<_>>(),
        })
    }};
}

/// A lineage as data (the lineage type is the contract's).
macro_rules! lineage_wire {
    ($lineage:expr) => {{
        let lineage = $lineage;
        let versions: Vec<Json> = lineage
            .versions()
            .map(|version| {
                let context = version.context();
                json!({
                    "id": version.id.to_hex(),
                    "variable": version.declaration.output.variable_id,
                    "population_id": context.population_id,
                    "regime_id": context.regime_id,
                    "operation": version.operation.as_str(),
                    "status": version.status.as_str(),
                    "parents": version
                        .parents
                        .iter()
                        .map(MechanismVersionId::to_hex)
                        .collect::<Vec<_>>(),
                    "artifact_id": version.declaration.artifact_id,
                    "evidence_id": version.declaration.evidence_id,
                })
            })
            .collect();
        json!({"identity": lineage.identity().to_hex(), "versions": versions})
    }};
}

// ---------------------------------------------------------------------------
// Results as data.
// ---------------------------------------------------------------------------

fn refusals_json(refusals: &[ExternalRefusal]) -> Vec<Json> {
    refusals.iter().map(crate::mechanism_composition_api::one_refusal).collect()
}

fn report_json(report: &MechanismRevisionReport) -> Json {
    let outcomes: Vec<Json> = report
        .outcomes()
        .iter()
        .map(|outcome| {
            let memberships = outcome.memberships.as_ref().map(|found| membership_wire!(found));
            json!({
                "version": outcome.version.map(|v| v.to_hex()),
                "classes": outcome
                    .classification
                    .classes()
                    .iter()
                    .map(|class| class.as_str())
                    .collect::<Vec<_>>(),
                "statistical_realization_only":
                    outcome.classification.is_statistical_realization_only(),
                "requires_reidentification": outcome.classification.requires_reidentification(),
                "reusable": outcome.reuse.is_reusable(),
                "obligations": outcome.reuse.obligations().iter().map(|obligation| json!({
                    "kind": obligation.as_str(),
                    "variable": obligation.variable_id(),
                })).collect::<Vec<_>>(),
                "unresolved": outcome.unresolved.iter().map(|issue| json!({
                    "kind": issue.as_str(),
                    "refusal": crate::mechanism_composition_api::one_refusal(
                        &issue.refusal().to_external()
                    ),
                })).collect::<Vec<_>>(),
                "memberships": memberships,
                "settled": outcome.is_settled(),
            })
        })
        .collect();
    json!({
        "outcomes": outcomes,
        "versions": report.versions().iter().map(MechanismVersionId::to_hex).collect::<Vec<_>>(),
        "derivation_reusable": report.derivation_reusable(),
        "settled": report.is_settled(),
        "refusals": refusals_json(&report.refusals()),
    })
}

/// The variable names and the sampled rows of one draw.
type SampledRows = (Vec<String>, Vec<Vec<f64>>);

fn quantity_json(quantity: &antecedent::scientific::ScientificQuantity) -> Json {
    serde_json::to_value(ScientificQuantityWire::from(quantity)).unwrap_or(Json::Null)
}

fn domain_json(domain: &Domain) -> Json {
    match domain {
        Domain::Real => json!({"kind": "real"}),
        Domain::Interval { lo, hi } => json!({"kind": "interval", "lo": lo, "hi": hi}),
        Domain::Levels(levels) => json!({"kind": "levels", "levels": levels}),
    }
}

fn uncertainty_json(uncertainty: &MechanismUncertainty) -> Json {
    json!({
        "meaning": match uncertainty.meaning {
            UncertaintyMeaning::Posterior => "posterior",
            UncertaintyMeaning::SamplingDistribution => "sampling_distribution",
        },
        "parameters": uncertainty.parameters.iter().map(term_json).collect::<Vec<_>>(),
        "covariance": uncertainty.covariance,
    })
}

/// A mechanism as the wire `parse_mechanism` reads: the numbers of one version.
fn mechanism_wire(input: &MechanismInput) -> Json {
    let declaration = &input.declaration;
    json!({
        "declaration": {
            "output": quantity_json(&declaration.output),
            "parents": declaration.parents.iter().map(quantity_json).collect::<Vec<_>>(),
            "conditioning_variable_ids": declaration.conditioning_variable_ids,
            "artifact_id": declaration.artifact_id,
            "evidence_id": declaration.evidence_id,
            "latent_causes": declaration.latent_causes.iter().map(|latent| json!({
                "latent_id": latent.latent_id,
                "shared_with_variable_ids": latent.shared_with_variable_ids,
            })).collect::<Vec<_>>(),
        },
        "source": source_json(&input.source),
        "output_support": domain_json(&input.output_support),
        "parent_domains": input
            .parent_domains
            .iter()
            .map(|(name, domain)| json!([name, domain_json(domain)]))
            .collect::<Vec<_>>(),
        "uncertainty": input.uncertainty.as_ref().map(uncertainty_json),
        "latent_loadings": input
            .latent_loadings
            .iter()
            .map(|(latent, loading)| json!([latent, loading]))
            .collect::<Vec<_>>(),
    })
}

/// A stored result with its IEEE bit patterns read as numbers.
///
/// A key ending `_bits` holds bit patterns (a number, a list or a list of `[name, bits]`
/// pairs); a `rows` entry is `[parent configuration, [[level, bits]]]`.
fn decode_bits(value: &Json) -> Json {
    fn number(value: &Json) -> Json {
        match value {
            Json::Number(n) => {
                n.as_u64().map_or_else(|| value.clone(), |bits| json!(f64::from_bits(bits)))
            }
            Json::Array(items) => Json::Array(items.iter().map(number).collect()),
            other => other.clone(),
        }
    }
    match value {
        Json::Object(map) => {
            let mut out = Map::new();
            for (key, item) in map {
                if let Some(stem) = key.strip_suffix("_bits") {
                    out.insert(stem.to_owned(), number(item));
                } else if key == "rows" {
                    let rows = item.as_array().map(|rows| {
                        rows.iter()
                            .map(|row| match row.as_array() {
                                Some(pair) if pair.len() == 2 => {
                                    Json::Array(vec![pair[0].clone(), number(&pair[1])])
                                }
                                _ => row.clone(),
                            })
                            .collect::<Vec<_>>()
                    });
                    out.insert(key.clone(), rows.map_or_else(|| item.clone(), Json::Array));
                } else {
                    out.insert(key.clone(), decode_bits(item));
                }
            }
            Json::Object(out)
        }
        Json::Array(items) => Json::Array(items.iter().map(decode_bits).collect()),
        other => other.clone(),
    }
}

// ---------------------------------------------------------------------------
// Scenes and verification.
// ---------------------------------------------------------------------------

/// A lineage and the claims resting on it, kept to be compared with a later one.
#[pyclass(name = "RevisionSceneHandle", skip_from_py_object)]
pub(crate) struct RevisionSceneHandle {
    session: MechanismRevisionSession,
    claims: Vec<ClaimSpec>,
}

#[pymethods]
impl RevisionSceneHandle {
    /// The keys of the claims of the scene.
    fn keys(&self) -> Vec<String> {
        self.claims.iter().map(|claim| claim.key.clone()).collect()
    }
}

/// The classification of every claim of a scene against an earlier one.
#[pyclass(name = "RevisionVerificationHandle", skip_from_py_object)]
pub(crate) struct RevisionVerificationHandle {
    inner: RevisionVerification,
}

#[pymethods]
impl RevisionVerificationHandle {
    /// Identity of the classification.
    fn identity(&self) -> String {
        self.inner.identity()
    }

    /// Every claim's class (`still_valid`, `recompute` or `withdrawn`) and its reasons.
    fn claims_json(&self) -> String {
        let revalidation = self.inner.revalidation();
        json!({
            "identity": self.inner.identity(),
            "claims": revalidation.claims().map(|claim| json!({
                "key": claim.key,
                "class": claim.class.as_str(),
                "reasons": claim.reasons.iter().map(|reason| json!({
                    "reason": reason.as_str(),
                    "withdrawal": reason.is_withdrawal(),
                })).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
            "removed": revalidation.removed(),
        })
        .to_string()
    }

    /// The refusal naming why claim `key` is not valid, or `None` when it still is.
    fn require_valid(&self, key: &str) -> Option<String> {
        self.inner.require_valid(key).err().map(|refusal| refusal_json(&refusal))
    }
}

// ---------------------------------------------------------------------------
// The session.
// ---------------------------------------------------------------------------

/// The versions of a composition's mechanisms and what produced each.
#[pyclass(name = "MechanismRevisionSessionHandle", skip_from_py_object)]
pub(crate) struct MechanismRevisionSessionHandle {
    inner: MechanismRevisionSession,
}

impl MechanismRevisionSessionHandle {
    /// The session the handle holds.
    pub(crate) const fn session(&self) -> &MechanismRevisionSession {
        &self.inner
    }

    /// Run one revision on a copy of the session; the session is replaced only on success.
    fn revise(
        &mut self,
        py: Python<'_>,
        ledger: Option<&EvidenceLedgerHandle>,
        options: OptionsWire,
        cancel: Option<crate::PyCancellationToken>,
        revision: impl FnOnce(
            &mut MechanismRevisionSession,
            &RevisionOptions<'_>,
            &antecedent::prelude::ExecutionContext,
        ) -> Result<MechanismRevisionReport, MechanismCompositionRefusal>
        + Send,
    ) -> PyResult<Refused<String>> {
        let mut working = self.inner.clone();
        let ledger = ledger.map(|handle| handle.session().clone());
        let (working, outcome) = crate::detach_catch(py, move || {
            let ctx = execution_context(0, None, cancel);
            if let Some((_, _, premises)) = &options.derivation
                && let Err(refusal) = working.require_derivation_current(premises)
            {
                return Ok((working, Err(refusal)));
            }
            let derived_for = working.composition().ok().cloned();
            let options = options.options(ledger.as_ref(), derived_for.as_ref());
            let outcome = revision(&mut working, &options, &ctx);
            Ok((working, outcome))
        })?;
        Ok(match outcome {
            Ok(report) => {
                self.inner = working;
                (Some(report_json(&report).to_string()), None)
            }
            Err(refusal) => refused(&refusal),
        })
    }
}

#[pymethods]
impl MechanismRevisionSessionHandle {
    /// The versions of the lineage with their operation, standing and context.
    fn lineage_json(&self) -> String {
        lineage_wire!(self.inner.lineage()).to_string()
    }

    /// Identity of the lineage.
    fn lineage_identity(&self) -> String {
        self.inner.lineage().identity().to_hex()
    }

    /// The version that stands for `variable` in the target composition.
    fn version_of(&self, variable: &str) -> Option<String> {
        self.inner.version_of(variable).map(|id| id.to_hex())
    }

    /// The numbers of a version as a mechanism declaration.
    fn mechanism_json(&self, version: &str) -> PyResult<Option<String>> {
        let id = version_id(version)?;
        Ok(self.inner.input_of(id).map(|input| mechanism_wire(input).to_string()))
    }

    /// The composition of the live mechanisms of the target context, carrying the lineage.
    fn composition(&self) -> Refused<PreparedCompositionHandle> {
        match self.inner.composition() {
            Ok(done) => (Some(PreparedCompositionHandle { inner: done.clone() }), None),
            Err(refusal) => refused(&refusal),
        }
    }

    /// The identification of the effect of `treatment` on `outcome` under the declared graph of
    /// the current composition, as the wire forms a later revision is judged against.
    #[pyo3(signature = (treatment, outcome, *, cancel=None))]
    fn retained_derivation_json(
        &self,
        py: Python<'_>,
        treatment: String,
        outcome: String,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<String>> {
        let session = self.inner.clone();
        let outcome = crate::detach_catch(py, move || {
            let ctx = execution_context(0, None, cancel);
            Ok(session
                .retained_derivation(&treatment, &outcome, &ctx)
                .and_then(|derived| derived.to_wire_json()))
        })?;
        Ok(match outcome {
            Ok(text) => (Some(text), None),
            Err(refusal) => refused(&refusal),
        })
    }

    /// The composition with the mechanism of each listed version in place of the current one
    /// of its variable.
    #[pyo3(signature = (versions, *, cancel=None))]
    fn composition_with(
        &self,
        py: Python<'_>,
        versions: Vec<String>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<PreparedCompositionHandle>> {
        let ids = versions.iter().map(|hex| version_id(hex)).collect::<PyResult<Vec<_>>>()?;
        let session = self.inner.clone();
        let outcome = crate::detach_catch(py, move || {
            let ctx = execution_context(0, None, cancel);
            Ok(session.composition_with(&ids, &ctx))
        })?;
        Ok(match outcome {
            Ok(inner) => (Some(PreparedCompositionHandle { inner }), None),
            Err(refusal) => refused(&refusal),
        })
    }

    /// Refit mechanisms on new evidence: a new version of each, superseding the one refitted.
    #[pyo3(signature = (refits_json, dependence_json, options_json, ledger=None, *, cancel=None))]
    fn refit(
        &mut self,
        py: Python<'_>,
        refits_json: &str,
        dependence_json: Option<&str>,
        options_json: &str,
        ledger: Option<PyRef<'_, EvidenceLedgerHandle>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<String>> {
        let refits = match parse(refits_json, "refits")? {
            Json::Array(items) => items.iter().map(parse_refit).collect::<PyResult<Vec<_>>>()?,
            _ => return Err(crate::value_err("refits must be a list")),
        };
        let dependence = match dependence_json {
            Some(text_json) => Some(parse_dependence(&parse(text_json, "dependence")?)?),
            None => None,
        };
        let options = OptionsWire::parse(options_json)?;
        self.revise(py, ledger.as_deref(), options, cancel, move |session, options, ctx| {
            session.refit(refits, dependence, options, ctx)
        })
    }

    /// A version of the mechanism of `variable` for another population or regime.
    #[pyo3(signature = (variable, context_json, mechanism_json, options_json, ledger=None))]
    fn specialize(
        &mut self,
        py: Python<'_>,
        variable: &str,
        context_json: &str,
        mechanism_json: &str,
        options_json: &str,
        ledger: Option<PyRef<'_, EvidenceLedgerHandle>>,
    ) -> PyResult<Refused<String>> {
        let context = parse_context(context_json)?;
        let input = parse_mechanism(&parse(mechanism_json, "mechanism")?)?;
        let options = OptionsWire::parse(options_json)?;
        let variable = variable.to_owned();
        self.revise(py, ledger.as_deref(), options, None, move |session, options, _| {
            session.specialize(&variable, context, input, options)
        })
    }

    /// A second live version of the mechanism of `variable`, declared as an alternative.
    #[pyo3(signature = (variable, mechanism_json, options_json, ledger=None))]
    fn add_alternative(
        &mut self,
        py: Python<'_>,
        variable: &str,
        mechanism_json: &str,
        options_json: &str,
        ledger: Option<PyRef<'_, EvidenceLedgerHandle>>,
    ) -> PyResult<Refused<String>> {
        let input = parse_mechanism(&parse(mechanism_json, "mechanism")?)?;
        let options = OptionsWire::parse(options_json)?;
        let variable = variable.to_owned();
        self.revise(py, ledger.as_deref(), options, None, move |session, options, _| {
            session.add_alternative(&variable, input, options)
        })
    }

    /// Replace live versions of one output coordinate by one merged version.
    #[pyo3(signature = (parents, mechanism_json, options_json, ledger=None, *, cancel=None))]
    fn merge(
        &mut self,
        py: Python<'_>,
        parents: Vec<String>,
        mechanism_json: &str,
        options_json: &str,
        ledger: Option<PyRef<'_, EvidenceLedgerHandle>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<String>> {
        let parents = parents.iter().map(|hex| version_id(hex)).collect::<PyResult<Vec<_>>>()?;
        let input = parse_mechanism(&parse(mechanism_json, "mechanism")?)?;
        let options = OptionsWire::parse(options_json)?;
        self.revise(py, ledger.as_deref(), options, cancel, move |session, options, ctx| {
            session.merge(parents, input, options, ctx)
        })
    }

    /// Replace the live version `target` by the live version `by` of the same variable.
    #[pyo3(signature = (target, by, options_json, ledger=None, *, cancel=None))]
    fn supersede(
        &mut self,
        py: Python<'_>,
        target: &str,
        by: &str,
        options_json: &str,
        ledger: Option<PyRef<'_, EvidenceLedgerHandle>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<String>> {
        let (target, by) = (version_id(target)?, version_id(by)?);
        let options = OptionsWire::parse(options_json)?;
        self.revise(py, ledger.as_deref(), options, cancel, move |session, options, ctx| {
            session.supersede(target, by, options, ctx)
        })
    }

    /// Retire the live version `target`.
    #[pyo3(signature = (target, options_json, ledger=None))]
    fn retire(
        &mut self,
        py: Python<'_>,
        target: &str,
        options_json: &str,
        ledger: Option<PyRef<'_, EvidenceLedgerHandle>>,
    ) -> PyResult<Refused<String>> {
        let target = version_id(target)?;
        let options = OptionsWire::parse(options_json)?;
        self.revise(py, ledger.as_deref(), options, None, move |session, options, _| {
            session.retire(target, options)
        })
    }

    /// A claim whose route and derivation identity are read from the identification a
    /// retained derivation holds, as the wire `scene` and `revalidate` read.
    fn claim_from_derivation_json(
        &self,
        key: &str,
        derivation_json: &str,
        identity: &str,
        quantity: &str,
        versions: Vec<String>,
    ) -> PyResult<Refused<String>> {
        let (_, product, _) = parse_derivation(&parse(derivation_json, "derivation")?)?;
        let versions = versions.iter().map(|hex| version_id(hex)).collect::<PyResult<Vec<_>>>()?;
        let identity = digest_of(identity, "a claim identity")?;
        let quantity = digest_of(quantity, "a claim quantity")?;
        Ok(
            match self.inner.claim_from_identification(key, identity, quantity, &product, versions)
            {
                Ok(claim) => {
                    let graph = claim.route
                        == self
                            .inner
                            .graph_identified_claim("", claim.identity, claim.quantity)
                            .route;
                    let route = if graph { "graph_identified" } else { "model_conditional" };
                    (Some(claim_wire!(&claim, route)), None)
                }
                Err(refusal) => refused(&refusal),
            },
        )
    }

    /// The lineage and the claims as one scene, to compare with a later one.
    fn scene(&self, claims_json: &str) -> PyResult<RevisionSceneHandle> {
        let claims = parse_claims(claims_json)?;
        Ok(RevisionSceneHandle { session: self.inner.clone(), claims })
    }

    /// Classify `claims_json` of this session against the scene `previous`.
    fn revalidate(
        &self,
        previous: PyRef<'_, RevisionSceneHandle>,
        claims_json: &str,
        ledger: PyRef<'_, EvidenceLedgerHandle>,
    ) -> PyResult<Refused<RevisionVerificationHandle>> {
        let current = parse_claims(claims_json)?;
        let before = previous.session.scene(claims_of!(previous.session, previous.claims));
        let claims = claims_of!(self.inner, current);
        Ok(match self.inner.revalidate(&before, claims, ledger.session()) {
            Ok(inner) => (Some(RevisionVerificationHandle { inner }), None),
            Err(refusal) => refused(&refusal),
        })
    }

    /// Stack alternative compositions on retained validation evidence.
    #[pyo3(signature = (candidates, validation_json, memberships_json, ledger, replicates, seed, *, cancel=None))]
    fn stack(
        &mut self,
        py: Python<'_>,
        candidates: Vec<(String, PyRef<'_, PreparedCompositionHandle>, Option<String>)>,
        validation_json: &str,
        memberships_json: &str,
        ledger: PyRef<'_, EvidenceLedgerHandle>,
        replicates: usize,
        seed: u64,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<StackedHandle>> {
        let candidates = candidates
            .into_iter()
            .map(|(label, composition, version)| -> PyResult<StackCandidate> {
                Ok(StackCandidate {
                    label,
                    composition: composition.inner.clone(),
                    version: version.as_deref().map(version_id).transpose()?,
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let validation = parse_validation(validation_json)?;
        let memberships = parse_memberships(&parse(memberships_json, "evidence memberships")?)?;
        let session = self.inner.clone();
        let ledger = ledger.session().clone();
        let (session, outcome) = crate::detach_catch(py, move || {
            let ctx = execution_context(seed, None, cancel);
            let outcome = session.stack(
                candidates,
                validation,
                memberships,
                &ledger,
                StackingConfig::new(replicates, seed),
                &ctx,
            );
            Ok((session, outcome))
        })?;
        Ok(match outcome {
            Ok(inner) => {
                // The session keeps the roles the stack read, which later validation may not reuse.
                self.inner = session;
                (Some(StackedHandle { inner }), None)
            }
            Err(refusal) => refused(&refusal),
        })
    }

    /// Propose revisions of the live mechanisms from a discovered structure. The session
    /// records the discovery as a proposal role.
    #[pyo3(signature = (structure_json, sources, prior_passes, ledger, *, cancel=None))]
    fn propose_from_discovery(
        &mut self,
        py: Python<'_>,
        structure_json: &str,
        sources: Vec<String>,
        prior_passes: u32,
        ledger: PyRef<'_, EvidenceLedgerHandle>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<ProposalsHandle>> {
        let structure = parse_structure(structure_json)?;
        let sources = sources.iter().map(|hex| source_id(hex)).collect::<PyResult<Vec<_>>>()?;
        let session = self.inner.clone();
        let ledger = ledger.session().clone();
        let (session, outcome) = crate::detach_catch(py, move || {
            let ctx = execution_context(0, None, cancel);
            let outcome =
                session.propose_from_discovery(&structure, &sources, prior_passes, &ledger, &ctx);
            Ok((session, outcome))
        })?;
        Ok(match outcome {
            Ok(inner) => {
                self.inner = session;
                (Some(ProposalsHandle { inner }), None)
            }
            Err(refusal) => refused(&refusal),
        })
    }

    /// Accept proposal `index` of `proposals` with the fitted mechanisms it names.
    #[pyo3(signature = (proposals, index, mechanisms_json, options_json, ledger=None, *, cancel=None))]
    fn accept_proposal(
        &mut self,
        py: Python<'_>,
        proposals: PyRef<'_, ProposalsHandle>,
        index: usize,
        mechanisms_json: Vec<String>,
        options_json: &str,
        ledger: Option<PyRef<'_, EvidenceLedgerHandle>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<String>> {
        let proposal = proposals
            .inner
            .proposals()
            .get(index)
            .cloned()
            .ok_or_else(|| crate::value_err(format!("there is no proposal {index}")))?;
        let inputs = mechanisms_json
            .iter()
            .map(|text| parse_mechanism(&parse(text, "mechanism")?))
            .collect::<PyResult<Vec<_>>>()?;
        let options = OptionsWire::parse(options_json)?;
        self.revise(py, ledger.as_deref(), options, cancel, move |session, options, ctx| {
            session.accept_proposal(&proposal, inputs, options, ctx)
        })
    }

    /// Partially pool a parent mechanism and its contextual specializations.
    #[pyo3(signature = (request_json, ledger, *, cancel=None))]
    fn pool(
        &self,
        py: Python<'_>,
        request_json: &str,
        ledger: PyRef<'_, EvidenceLedgerHandle>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<PooledHandle>> {
        let request = parse_pooling(request_json)?;
        let session = self.inner.clone();
        let ledger = ledger.session().clone();
        let outcome = crate::detach_catch(py, move || {
            let ctx = execution_context(0, None, cancel);
            Ok(session.pool(&request, &ledger, &ctx))
        })?;
        Ok(match outcome {
            Ok(inner) => (Some(PooledHandle { inner }), None),
            Err(refusal) => refused(&refusal),
        })
    }
}

// ---------------------------------------------------------------------------
// Proposals.
// ---------------------------------------------------------------------------

fn parse_endpoint(value: &Json) -> PyResult<DiscoveredEndpoint> {
    let map = object(value, "discovered endpoint")?;
    let mark = text(map, "mark")?;
    Ok(DiscoveredEndpoint {
        variable_id: text(map, "variable_id")?,
        lag: u32::try_from(member(map, "lag")?.as_u64().unwrap_or(u64::MAX))
            .map_err(|_| crate::value_err("a lag must be a small non-negative integer"))?,
        mark: DiscoveredMark::parse(&mark)
            .ok_or_else(|| crate::value_err(format!("unknown edge mark `{mark}`")))?,
    })
}

fn parse_structure(text_json: &str) -> PyResult<DiscoveredStructureView> {
    let value = parse(text_json, "discovered structure")?;
    let map = object(&value, "discovered structure")?;
    let mut edges = Vec::new();
    for edge in list(map, "edges")? {
        let edge = object(edge, "discovered edge")?;
        edges.push(DiscoveredEdge {
            a: parse_endpoint(member(edge, "a")?)?,
            b: parse_endpoint(member(edge, "b")?)?,
            settled: flag(edge, "settled")?,
        });
    }
    Ok(DiscoveredStructureView {
        variables: texts(map, "variables")?,
        edges,
        search_incomplete: flag(map, "search_incomplete")?,
        orientation_conflict: flag(map, "orientation_conflict")?,
        population_id: present(map, "population_id").and_then(Json::as_str).map(str::to_owned),
    })
}

fn mechanism_shape_json(
    shape: &antecedent::analysis::mechanism_revision::ProposedMechanism,
) -> Json {
    json!({
        "output": quantity_json(&shape.output),
        "parents": shape.parents.iter().map(quantity_json).collect::<Vec<_>>(),
        "latent_causes": shape.latent_causes.iter().map(|l| json!({
            "latent_id": l.latent_id,
            "shared_with": l.shared_with_variable_ids,
        })).collect::<Vec<_>>(),
    })
}

fn proposals_json(report: &ProposalReport) -> Json {
    let proposals: Vec<Json> = report
        .proposals()
        .iter()
        .map(|proposal| {
            json!({
                "id": proposal.id().to_hex(),
                "kind": proposal.kind().as_str(),
                "context": proposal.context().map(|c| json!({
                    "population_id": c.population_id,
                    "regime_id": c.regime_id,
                })),
                "sources": proposal.sources().iter().map(SourceId::to_hex).collect::<Vec<_>>(),
                "prior_discovery_passes": proposal.prior_discovery_passes(),
                "equivalent": proposal.equivalent().iter().map(antecedent::RevisionProposalId::to_hex).collect::<Vec<_>>(),
                "class_verdict": proposal.class_verdict().map(ClassVerdict::as_str),
                "obligations": proposal.obligations().iter().map(|o| json!({
                    "kind": o.as_str(),
                    "variable": o.variable_id(),
                })).collect::<Vec<_>>(),
                "changes": proposal.changes().iter().map(|change| json!({
                    "variable_id": change.variable_id,
                    "from": change.from.to_hex(),
                    "proposed": mechanism_shape_json(&change.proposed),
                    "classes": change.classification.classes().iter().map(|c| c.as_str()).collect::<Vec<_>>(),
                    "requires_reidentification": change.classification.requires_reidentification(),
                    "obligations": change.obligations.iter().map(|o| json!({
                        "kind": o.as_str(),
                        "variable": o.variable_id(),
                    })).collect::<Vec<_>>(),
                })).collect::<Vec<_>>(),
            })
        })
        .collect();
    json!({
        "proposals": proposals,
        "unchanged": report.unchanged(),
        "not_searched": report.not_searched(),
        "unresolved": report.unresolved().iter().map(|issue| json!({
            "kind": issue.as_str(),
            "refusal": crate::mechanism_composition_api::one_refusal(&issue.refusal().to_external()),
        })).collect::<Vec<_>>(),
        "identity": report.identity().to_hex(),
    })
}

/// The proposals of one discovery, held so that one of them can be accepted by index.
#[pyclass(name = "RevisionProposalsHandle", skip_from_py_object)]
pub(crate) struct ProposalsHandle {
    inner: ProposalReport,
}

#[pymethods]
impl ProposalsHandle {
    /// The proposals and what the discovery left unsettled.
    fn json(&self) -> String {
        proposals_json(&self.inner).to_string()
    }
}

// ---------------------------------------------------------------------------
// Stacking.
// ---------------------------------------------------------------------------

/// One regime per validation row: the variables fixed in the row and the values fixed.
fn parse_regimes<T>(
    value: &Json,
    parse_value: impl Fn(&Json) -> PyResult<T>,
) -> PyResult<Vec<Vec<(String, T)>>> {
    let rows = value.as_array().ok_or_else(|| crate::value_err("regimes must be a list"))?;
    rows.iter()
        .map(|row| {
            row.as_array()
                .ok_or_else(|| crate::value_err("a regime must be a list of [variable, value]"))?
                .iter()
                .map(|pair| {
                    let pair = pair.as_array().filter(|p| p.len() == 2).ok_or_else(|| {
                        crate::value_err("a regime entry must be [variable, value]")
                    })?;
                    let variable = pair[0]
                        .as_str()
                        .ok_or_else(|| crate::value_err("a regime variable must be a string"))?;
                    Ok((variable.to_owned(), parse_value(&pair[1])?))
                })
                .collect()
        })
        .collect()
}

fn parse_validation(text_json: &str) -> PyResult<StackValidation> {
    let value = parse(text_json, "validation evidence")?;
    let map = object(&value, "validation evidence")?;
    let variables = texts(map, "variables")?;
    match text(map, "family")?.as_str() {
        "linear_gaussian" => {
            let mut columns = Vec::new();
            for column in list(map, "columns")? {
                let values = column
                    .as_array()
                    .ok_or_else(|| crate::value_err("a validation column must be a list"))?
                    .iter()
                    .map(|v| {
                        v.as_f64().ok_or_else(|| {
                            crate::value_err("a validation column holds a non-number")
                        })
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                columns.push(values);
            }
            let table = SampleTable { variables, columns };
            match present(map, "regimes") {
                None => Ok(StackValidation::Gaussian(table)),
                Some(regimes) => Ok(StackValidation::GaussianInterventional {
                    table,
                    regimes: parse_regimes(regimes, |value| {
                        value
                            .as_f64()
                            .ok_or_else(|| crate::value_err("a regime value must be a number"))
                    })?,
                }),
            }
        }
        "finite" => {
            let mut rows = Vec::new();
            for row in list(map, "rows")? {
                let levels = row
                    .as_array()
                    .ok_or_else(|| crate::value_err("a validation row must be a list"))?
                    .iter()
                    .map(|v| {
                        v.as_str()
                            .map(str::to_owned)
                            .ok_or_else(|| crate::value_err("a validation row holds a non-string"))
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                rows.push(levels);
            }
            let rows = FiniteValidationRows::new(variables, rows)
                .map_err(|error| crate::value_err(error.to_string()))?;
            match present(map, "regimes") {
                None => Ok(StackValidation::Finite(rows)),
                Some(regimes) => Ok(StackValidation::FiniteInterventional {
                    rows,
                    regimes: parse_regimes(regimes, |value| {
                        value
                            .as_str()
                            .map(str::to_owned)
                            .ok_or_else(|| crate::value_err("a regime level must be a string"))
                    })?,
                }),
            }
        }
        other => Err(crate::value_err(format!("unknown validation family `{other}`"))),
    }
}

fn dependence_of(name: &str) -> PyResult<CandidateDependence> {
    match name {
        "assumption_free_bound" => Ok(CandidateDependence::AssumptionFreeBound),
        "declared_independent" => Ok(CandidateDependence::DeclaredIndependent),
        other => Err(crate::value_err(format!("unknown candidate dependence `{other}`"))),
    }
}

fn parse_outcome(text_json: &str) -> PyResult<ScientificQuantity> {
    let wire: ScientificQuantityWire =
        serde_json::from_value(parse(text_json, "decision outcome")?)
            .map_err(|error| crate::value_err(format!("invalid outcome coordinate: {error}")))?;
    ScientificQuantity::try_from(wire).map_err(crate::value_err)
}

/// The actions of a decision over a stack: `[{"regime_id": str, "interventions": [[name,
/// value], ...]}, ...]`.
fn parse_arms(text_json: &str) -> PyResult<Vec<DecisionArm>> {
    let value = parse(text_json, "decision arms")?;
    let entries =
        value.as_array().ok_or_else(|| crate::value_err("decision arms must be a list"))?;
    let mut arms = Vec::with_capacity(entries.len());
    for entry in entries {
        let map = object(entry, "decision arm")?;
        let mut interventions = Vec::new();
        for pair in list(map, "interventions")? {
            let pair = pair
                .as_array()
                .filter(|pair| pair.len() == 2)
                .ok_or_else(|| crate::value_err("an intervention is a `(variable, value)` pair"))?;
            let name = pair[0]
                .as_str()
                .ok_or_else(|| crate::value_err("an intervention names its variable"))?;
            let value = pair[1]
                .as_f64()
                .ok_or_else(|| crate::value_err("an intervention value is a number"))?;
            interventions.push((name.to_owned(), value));
        }
        arms.push(DecisionArm { regime_id: text(map, "regime_id")?, interventions });
    }
    Ok(arms)
}

/// The evidence of each structure as the stack reads it.
fn atom_evidence(
    evidence: Vec<(String, Option<PyRef<'_, PyJointDistributionArtifact>>, Option<String>)>,
) -> PyResult<Vec<AtomEvidence>> {
    let mut atoms = Vec::with_capacity(evidence.len());
    for (kind, law, reason) in evidence {
        atoms.push(match (kind.as_str(), law, reason) {
            ("evaluated", Some(law), _) => AtomEvidence::Evaluated(Box::new(law.inner().clone())),
            ("unidentified", _, _) => AtomEvidence::Unidentified,
            ("unevaluated", _, Some(reason)) => AtomEvidence::Unevaluated(reason),
            _ => {
                return Err(crate::value_err(
                    "structure evidence is `evaluated` with a law, `unidentified`, or \
                     `unevaluated` with a reason",
                ));
            }
        });
    }
    Ok(atoms)
}

/// A decision over the structures of a stack as data. The weights of a stack are a fitted
/// predictive mixture; the payload says so beside the weights it carries, and names the
/// assumption of a declared class measure when one split the weight of indistinguishable
/// candidates.
fn decision_body(
    result: &antecedent::design::decision_structural::StructuralDecisionResult,
    measure: Option<&antecedent::ClassPrior>,
) -> Json {
    let mut body = crate::decision_api::structural_json(result);
    body["weight_basis"] = json!(antecedent::StructuralWeightBasis::PredictiveStacking.as_str());
    body["class_measure_assumption"] = json!(measure.and_then(antecedent::ClassPrior::assumption));
    body
}

/// The structures of a stack as the declared-structure carrier the structural routes read.
#[pyclass(name = "DeclaredStructureHandle", skip_from_py_object)]
pub(crate) struct DeclaredStructureHandle {
    pub(crate) inner: antecedent::analysis::structure_members::DeclaredStructure,
}

#[pymethods]
impl DeclaredStructureHandle {
    /// The identity of the structure: the graphs and the weights, never the labels.
    fn identity(&self) -> PyResult<String> {
        self.inner.identity().map(|digest| digest.to_hex()).map_err(crate::errors::py_err)
    }
}

/// The names of every structural weight basis a result can carry.
#[pyfunction]
fn structural_weight_bases() -> Vec<String> {
    antecedent::StructuralWeightBasis::ALL.iter().map(|basis| basis.as_str().to_owned()).collect()
}

/// A stacked predictive mixture of alternative compositions.
#[pyclass(name = "StackedMechanismHandle", skip_from_py_object)]
pub(crate) struct StackedHandle {
    inner: StackedMechanismComposition,
}

#[pymethods]
impl StackedHandle {
    /// Candidate labels, in weight order.
    fn labels(&self) -> Vec<String> {
        self.inner.labels().into_iter().map(str::to_owned).collect()
    }

    /// The point weights, the stacking fit and the bootstrap replicates.
    fn weights_json(&self) -> String {
        let weights = self.inner.weights();
        json!({
            "weights": weights.weights(),
            "fit": weights.fit().map(|fit| json!({
                "objective": fit.objective(),
                "iterations": fit.iterations(),
                "converged": fit.converged(),
                "candidate_scores": fit.candidate_scores(),
            })),
            "bootstrap": weights.bootstrap().map(|bootstrap| json!({
                "replicates": bootstrap.replicates(),
                "candidates": bootstrap.candidates(),
                "seed": bootstrap.seed(),
                "non_converged": bootstrap.non_converged(),
                "weights": bootstrap
                    .weights_matrix()
                    .chunks_exact(bootstrap.candidates().max(1))
                    .collect::<Vec<_>>(),
                "mean": bootstrap.mean(),
                "std_dev": bootstrap.std_dev(),
                "quantiles": ([0.05_f64, 0.5, 0.95].iter().filter_map(|p| {
                    bootstrap.quantile(*p).ok().map(|values| json!({"probability": p, "values": values}))
                }).collect::<Vec<_>>()),
            })),
        })
        .to_string()
    }

    /// What the membership check found: declared reuse, retired sources, open overlaps.
    fn membership_report_json(&self) -> String {
        membership_wire!(self.inner.membership_report()).to_string()
    }

    /// The stacked contrast `sum_k w_k c_k` of interventional means.
    fn mixture_mean_contrast(&self, contrast_json: &str) -> PyResult<Refused<f64>> {
        let contrast = parse_contrast(&parse(contrast_json, "contrast")?)?;
        Ok(match self.inner.mixture_mean_contrast(&contrast) {
            Ok(value) => (Some(value), None),
            Err(refusal) => refused(&refusal),
        })
    }

    /// The stacked contrast with its variance over parameter and weight uncertainty.
    fn mean_contrast_uncertainty(
        &self,
        contrast_json: &str,
        dependence: &str,
    ) -> PyResult<Refused<String>> {
        let contrast = parse_contrast(&parse(contrast_json, "contrast")?)?;
        let dependence = dependence_of(dependence)?;
        Ok(match self.inner.mean_contrast_uncertainty(&contrast, dependence) {
            Ok(u) => (
                Some(
                    json!({
                        "point": u.point(),
                        "within_variance": u.within_variance(),
                        "weight_variance": u.weight_variance(),
                        "variance": u.variance(),
                        "standard_error": u.standard_error(),
                        "replicates": u.replicates(),
                        "dependence": u.dependence().label(),
                        "candidate_points": u.candidate_points(),
                        "candidate_variances": u.candidate_variances(),
                        "method": u.method(),
                    })
                    .to_string(),
                ),
                None,
            ),
            Err(refusal) => refused(&refusal),
        })
    }

    /// The equal-tailed interval of the model-averaged contrast at `level`.
    fn contrast_interval(&self, contrast_json: &str, level: f64) -> PyResult<Refused<(f64, f64)>> {
        let contrast = parse_contrast(&parse(contrast_json, "contrast")?)?;
        Ok(match self.inner.contrast_interval(&contrast, level) {
            Ok(pair) => (Some(pair), None),
            Err(refusal) => refused(&refusal),
        })
    }

    /// The equal-tailed interval of the stacked outcome law at `level`.
    fn outcome_interval(
        &self,
        interventions_json: &str,
        outcome: &str,
        level: f64,
    ) -> PyResult<Refused<(f64, f64)>> {
        let interventions = parse_interventions(&parse(interventions_json, "interventions")?)?;
        Ok(match self.inner.outcome_interval(&borrowed(&interventions), outcome, level) {
            Ok(pair) => (Some(pair), None),
            Err(refusal) => refused(&refusal),
        })
    }

    /// The stacked law of `outcome` under `do(interventions)` as a mixture of normals.
    fn outcome_mixture(
        &self,
        interventions_json: &str,
        outcome: &str,
    ) -> PyResult<Refused<String>> {
        let interventions = parse_interventions(&parse(interventions_json, "interventions")?)?;
        Ok(match self.inner.outcome_mixture(&borrowed(&interventions), outcome) {
            Ok(mixture) => (
                Some(
                    json!({
                        "components": mixture.components().iter().map(|(w, m, s)| json!({
                            "weight": w,
                            "mean": m,
                            "standard_deviation": s,
                        })).collect::<Vec<_>>(),
                        "mean": mixture.mean(),
                        "variance": mixture.variance(),
                    })
                    .to_string(),
                ),
                None,
            ),
            Err(refusal) => refused(&refusal),
        })
    }

    /// Draw `n_rows` units from the stacked law under `do(interventions)`.
    #[pyo3(signature = (interventions_json, n_rows, seed, *, cancel=None))]
    fn sample(
        &self,
        py: Python<'_>,
        interventions_json: &str,
        n_rows: usize,
        seed: u64,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<SampledRows>> {
        let interventions = parse_interventions(&parse(interventions_json, "interventions")?)?;
        let inner = self.inner.clone();
        let outcome = crate::detach_catch(py, move || {
            let ctx = execution_context(seed, None, cancel);
            Ok(inner.sample(&borrowed(&interventions), n_rows, &ctx))
        })?;
        Ok(match outcome {
            Ok(table) => (Some((table.variables, table.columns)), None),
            Err(refusal) => refused(&refusal),
        })
    }

    /// The exact stacked distribution of a finite outcome under `do(interventions)`.
    #[pyo3(signature = (interventions_json, outcome, *, cancel=None))]
    fn outcome_distribution(
        &self,
        py: Python<'_>,
        interventions_json: &str,
        outcome: &str,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<String>> {
        let interventions =
            parse_finite_interventions(&parse(interventions_json, "interventions")?)?;
        let outcome = outcome.to_owned();
        let inner = self.inner.clone();
        let result = crate::detach_catch(py, move || {
            let ctx = execution_context(0, None, cancel);
            let named: Vec<(&str, &str)> =
                interventions.iter().map(|(v, l)| (v.as_str(), l.as_str())).collect();
            Ok(inner.outcome_distribution(&named, &outcome, &ctx).map(|d| {
                json!({
                    "levels": d.levels(),
                    "probabilities": d.probabilities(),
                    "weight_variance": d.weight_variance(),
                    "candidate_probabilities": d.candidate_probabilities(),
                })
                .to_string()
            }))
        })?;
        Ok(match result {
            Ok(done) => (Some(done), None),
            Err(refusal) => refused(&refusal),
        })
    }

    /// The exact stacked probability of a finite event under `do(interventions)`.
    #[pyo3(signature = (interventions_json, event_json, *, cancel=None))]
    fn event_probability(
        &self,
        py: Python<'_>,
        interventions_json: &str,
        event_json: &str,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<String>> {
        let interventions =
            parse_finite_interventions(&parse(interventions_json, "interventions")?)?;
        let event = parse_finite_interventions(&parse(event_json, "event")?)?;
        let inner = self.inner.clone();
        let result = crate::detach_catch(py, move || {
            let ctx = execution_context(0, None, cancel);
            let named: Vec<(&str, &str)> =
                interventions.iter().map(|(v, l)| (v.as_str(), l.as_str())).collect();
            let event: Vec<(&str, &str)> =
                event.iter().map(|(v, l)| (v.as_str(), l.as_str())).collect();
            Ok(inner.event_probability(&named, &event, &ctx).map(|p| {
                json!({
                    "point": p.point(),
                    "weight_variance": p.weight_variance(),
                    "weight_standard_error": p.weight_standard_error(),
                    "candidates": p.candidates(),
                })
                .to_string()
            }))
        })?;
        Ok(match result {
            Ok(done) => (Some(done), None),
            Err(refusal) => refused(&refusal),
        })
    }

    /// The identity of the composition each candidate was compiled to, in candidate order: the
    /// snapshot identity the evidence under that candidate carries.
    fn candidate_identities(&self) -> Vec<String> {
        (0..self.inner.labels().len()).filter_map(|i| self.inner.candidate_identity(i)).collect()
    }

    /// The key a declared class measure gives each candidate, in candidate order.
    fn class_keys(&self) -> Vec<u64> {
        self.inner
            .labels()
            .into_iter()
            .map(antecedent::analysis::mechanism_revision::candidate_class_key)
            .collect()
    }

    /// The structures of the stack as the declared-structure carrier the structural routes
    /// read: one graph per candidate with the stacking weights.
    fn declared_structure(&self) -> Refused<DeclaredStructureHandle> {
        match self.inner.declared_structure() {
            Ok(inner) => (Some(DeclaredStructureHandle { inner }), None),
            Err(refusal) => refused(&refusal),
        }
    }

    /// The evidence under each structure drawn from that structure's own composition: for each
    /// arm the outcome under the arm's hard interventions, one joint law per candidate.
    #[pyo3(signature = (outcome_json, arms_json, draws, seed, *, cancel=None))]
    fn arm_evidence(
        &self,
        py: Python<'_>,
        outcome_json: &str,
        arms_json: &str,
        draws: usize,
        seed: u64,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<Vec<PyJointDistributionArtifact>>> {
        let outcome = parse_outcome(outcome_json)?;
        let arms = parse_arms(arms_json)?;
        let inner = self.inner.clone();
        let result = crate::detach_catch(py, move || {
            let ctx = execution_context(seed, None, cancel);
            Ok(inner.arm_evidence(&outcome, &arms, draws, &ctx))
        })?;
        Ok(match result {
            Ok(evidence) => {
                let mut laws = Vec::with_capacity(evidence.len());
                for atom in evidence {
                    match atom {
                        AtomEvidence::Evaluated(artifact) => {
                            laws.push(PyJointDistributionArtifact {
                                artifact: *artifact,
                                source_claim: None,
                            });
                        }
                        _ => {
                            return Err(crate::value_err(
                                "the stack drew evidence that is not an evaluated law",
                            ));
                        }
                    }
                }
                (Some(laws), None)
            }
            Err(refusal) => refused(&refusal),
        })
    }

    /// Evaluate a decision contract over the structures of the stack, each weighted by its
    /// stacking weight. `evidence` is one `(kind, law, reason)` per candidate, in candidate
    /// order: `evaluated` with the structure's joint law, `unidentified`, or `unevaluated`
    /// with a reason. With `class_prior`, the split of weight inside a group of candidates the
    /// validation evidence cannot tell apart is the declared measure's.
    #[pyo3(signature = (contract_json, evidence, class_prior=None))]
    fn decide(
        &self,
        contract_json: &str,
        evidence: Vec<(String, Option<PyRef<'_, PyJointDistributionArtifact>>, Option<String>)>,
        class_prior: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Refused<String>> {
        let contract: DecisionContract = match contract_from_json_refusal_within(
            contract_json,
            &crate::transport_common::execution_context(0, None, None),
        ) {
            Ok(contract) => contract,
            Err(refusal) => return Ok(refused_external(&refusal)),
        };
        let atoms = atom_evidence(evidence)?;
        let measure = class_prior.map(crate::prepared_api::class_prior_from).transpose()?;
        let outcome = match &measure {
            Some(measure) => self.inner.decide_with_class_measure(&contract, atoms, measure),
            None => self.inner.decide(&contract, atoms),
        };
        Ok(match outcome {
            Ok(result) => (Some(decision_body(&result, measure.as_ref()).to_string()), None),
            Err(refusal) => refused(&refusal),
        })
    }

    /// Evaluate a decision contract over the structures with the evidence of each drawn from
    /// its own composition under each arm's interventions.
    #[pyo3(signature = (contract_json, outcome_json, arms_json, draws, seed, class_prior=None, *, cancel=None))]
    fn decide_over_arms(
        &self,
        py: Python<'_>,
        contract_json: &str,
        outcome_json: &str,
        arms_json: &str,
        draws: usize,
        seed: u64,
        class_prior: Option<&Bound<'_, PyDict>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<String>> {
        let contract: DecisionContract = match contract_from_json_refusal_within(
            contract_json,
            &crate::transport_common::execution_context(0, None, None),
        ) {
            Ok(contract) => contract,
            Err(refusal) => return Ok(refused_external(&refusal)),
        };
        let outcome = parse_outcome(outcome_json)?;
        let arms = parse_arms(arms_json)?;
        let measure = class_prior.map(crate::prepared_api::class_prior_from).transpose()?;
        let inner = self.inner.clone();
        let (decided, measure) = crate::detach_catch(py, move || {
            let ctx = execution_context(seed, None, cancel);
            let decided = match &measure {
                Some(measure) => {
                    inner.arm_evidence(&outcome, &arms, draws, &ctx).and_then(|evidence| {
                        inner.decide_with_class_measure(&contract, evidence, measure)
                    })
                }
                None => inner.decide_over_arms(&contract, &outcome, &arms, draws, &ctx),
            };
            Ok((decided, measure))
        })?;
        Ok(match decided {
            Ok(result) => (Some(decision_body(&result, measure.as_ref()).to_string()), None),
            Err(refusal) => refused(&refusal),
        })
    }

    /// The structures of the stack as weightless scenarios, one `(id, kind, law, reason)` per
    /// candidate in candidate order: the form in which the structures enter the inverse query
    /// and the robust adapters, which read no mass from a stacking weight.
    fn structural_scenarios(
        &self,
        evidence: Vec<(String, Option<PyRef<'_, PyJointDistributionArtifact>>, Option<String>)>,
    ) -> PyResult<Refused<Vec<ScenarioWire>>> {
        let atoms = atom_evidence(evidence)?;
        Ok(match self.inner.structural_scenarios(atoms) {
            Ok(scenarios) => {
                let wire = scenarios
                    .into_iter()
                    .map(|atom| match atom.evidence {
                        AtomEvidence::Evaluated(artifact) => (
                            atom.id,
                            "evaluated".to_owned(),
                            Some(PyJointDistributionArtifact {
                                artifact: *artifact,
                                source_claim: None,
                            }),
                            None,
                        ),
                        AtomEvidence::Unevaluated(reason) => {
                            (atom.id, "unevaluated".to_owned(), None, Some(reason))
                        }
                        AtomEvidence::Unidentified => {
                            (atom.id, "unidentified".to_owned(), None, None)
                        }
                    })
                    .collect();
                (Some(wire), None)
            }
            Err(refusal) => refused(&refusal),
        })
    }

    /// The structures of the stack as a belief over one scalar decision state. The value of
    /// information over it is the design ranking's, on the prior this belief becomes.
    #[pyo3(signature = (state_json, config_json, seed, class_prior=None, *, cancel=None))]
    fn decision_prior(
        &self,
        py: Python<'_>,
        state_json: &str,
        config_json: &str,
        seed: u64,
        class_prior: Option<&Bound<'_, PyDict>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<String>> {
        let state = parse_state(state_json)?;
        let config = parse_prior_config(config_json)?;
        let measure = class_prior.map(crate::prepared_api::class_prior_from).transpose()?;
        let inner = self.inner.clone();
        let outcome = crate::detach_catch(py, move || {
            let ctx = execution_context(seed, None, cancel);
            Ok(match &measure {
                Some(measure) => {
                    inner.decision_prior_with_class_measure(&state, config, measure, &ctx)
                }
                None => inner.decision_prior(&state, config, &ctx),
            })
        })?;
        Ok(match outcome {
            Ok(prior) => (Some(prior_json(&prior).to_string()), None),
            Err(refusal) => refused(&refusal),
        })
    }

    /// A claim resting on this stack, as the wire `revalidate` and `scene` read.
    fn claim_json(&self, key: &str, quantity: &str) -> PyResult<String> {
        let quantity_digest = digest_of(quantity, "a claim quantity")?;
        Ok(claim_wire!(&self.inner.claim(key, quantity_digest), "model_conditional"))
    }

    /// Seal the stack's premises and one query into a `mechanism_revision_v1` artifact.
    #[pyo3(signature = (query_json, *, cancel=None))]
    fn export(
        &self,
        py: Python<'_>,
        query_json: &str,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<(Py<PyBytes>, String)>> {
        let query: StackedQueryWire = serde_json::from_value(parse(query_json, "query")?)
            .map_err(|error| crate::value_err(format!("invalid stacked query: {error}")))?;
        let inner = self.inner.clone();
        let outcome = crate::detach_catch(py, move || {
            let ctx = execution_context(0, None, cancel);
            Ok(inner.export(query, &ctx))
        })?;
        Ok(match outcome {
            Ok(done) => {
                (Some((PyBytes::new(py, &done.bytes).unbind(), done.premises_digest)), None)
            }
            Err(refusal) => refused(&refusal),
        })
    }
}

// ---------------------------------------------------------------------------
// The structures as a belief over a decision state.
// ---------------------------------------------------------------------------

fn pairs_of(map: &Map<String, Json>, key: &str) -> PyResult<Vec<(String, String)>> {
    list(map, key)?
        .iter()
        .map(|pair| match pair.as_array().map(Vec::as_slice) {
            Some([Json::String(variable), Json::String(level)]) => {
                Ok((variable.clone(), level.clone()))
            }
            _ => Err(crate::value_err(format!("`{key}` is a list of [variable, level] pairs"))),
        })
        .collect()
}

fn parse_state(text_json: &str) -> PyResult<StackedDecisionState> {
    let value = parse(text_json, "decision state")?;
    let map = object(&value, "decision state")?;
    match text(map, "kind")?.as_str() {
        "mean_contrast" => Ok(StackedDecisionState::MeanContrast {
            contrast: parse_contrast(member(map, "contrast")?)?,
            uncertainty: match text(map, "uncertainty")?.as_str() {
                "point_only" => StateUncertainty::PointOnly,
                "declared_parameter_law" => StateUncertainty::DeclaredParameterLaw,
                other => {
                    return Err(crate::value_err(format!("unknown state uncertainty `{other}`")));
                }
            },
        }),
        "event_probability" => Ok(StackedDecisionState::EventProbability {
            interventions: pairs_of(map, "interventions")?,
            event: pairs_of(map, "event")?,
        }),
        other => Err(crate::value_err(format!("unknown decision state `{other}`"))),
    }
}

fn parse_prior_config(text_json: &str) -> PyResult<StackedPriorConfig> {
    let value = parse(text_json, "prior configuration")?;
    let map = object(&value, "prior configuration")?;
    let draws = member(map, "draws_per_structure")?
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| crate::value_err("`draws_per_structure` must be a nonnegative integer"))?;
    let weights = match member(map, "weights")? {
        Json::String(name) if name == "point" => StackedWeightBasis::Point,
        Json::String(name) if name == "replicate_mean" => StackedWeightBasis::ReplicateMean,
        Json::Number(index) => StackedWeightBasis::Replicate(
            index
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| crate::value_err("a replicate index is a nonnegative integer"))?,
        ),
        _ => {
            return Err(crate::value_err(
                "`weights` is `point`, `replicate_mean` or a replicate index",
            ));
        }
    };
    Ok(StackedPriorConfig::new(draws).with_weights(weights))
}

fn prior_json(prior: &StackedDecisionPrior) -> Json {
    json!({
        "labels": prior.labels(),
        "weights": prior.structure_weights(),
        "draws_per_structure": prior.draws_per_structure(),
        "states": (0..prior.labels().len())
            .map(|k| prior.states_of(k).map(<[f64]>::to_vec).unwrap_or_default())
            .collect::<Vec<_>>(),
        "identity": prior.identity(),
    })
}

// ---------------------------------------------------------------------------
// Partial pooling.
// ---------------------------------------------------------------------------

fn parse_member(value: &Json) -> PyResult<PoolingMemberSpec> {
    let map = object(value, "pooling member")?;
    Ok(PoolingMemberSpec {
        version: version_id(&text(map, "version")?)?,
        evidence: texts(map, "evidence")?
            .iter()
            .map(|hex| source_id(hex))
            .collect::<PyResult<Vec<_>>>()?,
        row_counts: match present(map, "row_counts") {
            None => Vec::new(),
            Some(_) => crate::measurement_model_api::reals(map, "row_counts")?,
        },
        log_sigma_standard_error: present(map, "log_sigma_standard_error")
            .map(|v| {
                v.as_f64()
                    .ok_or_else(|| crate::value_err("`log_sigma_standard_error` must be a number"))
            })
            .transpose()?,
    })
}

fn parse_tau(value: &Json) -> PyResult<TauTreatment> {
    let map = object(value, "tau treatment")?;
    match text(map, "kind")?.as_str() {
        "reml" => Ok(TauTreatment::Reml),
        "dersimonian_laird" => Ok(TauTreatment::DerSimonianLaird),
        "fixed" => Ok(TauTreatment::Fixed(crate::measurement_model_api::real(map, "value")?)),
        other => {
            Err(crate::value_err(format!("unknown between-context variance treatment `{other}`")))
        }
    }
}

fn parse_pooling(text_json: &str) -> PyResult<MechanismPoolingRequest> {
    let value = parse(text_json, "pooling request")?;
    let map = object(&value, "pooling request")?;
    let exchangeability = match text(map, "exchangeability")?.as_str() {
        "parent_and_children" => ModelExchangeability::ParentAndChildren,
        "children_around_parent" => ModelExchangeability::ChildrenAroundParent,
        other => return Err(crate::value_err(format!("unknown exchangeability `{other}`"))),
    };
    let continuity = match text(map, "continuity")?.as_str() {
        "refuse" => ContinuityHandling::Refuse,
        "half_count" => ContinuityHandling::HalfCount,
        other => return Err(crate::value_err(format!("unknown continuity handling `{other}`"))),
    };
    Ok(MechanismPoolingRequest {
        parent: parse_member(member(map, "parent")?)?,
        children: list(map, "children")?.iter().map(parse_member).collect::<PyResult<Vec<_>>>()?,
        exchangeability,
        assumption_id: crate::measurement_model_api::opt_text(map, "assumption_id")?,
        tau: parse_tau(member(map, "tau")?)?,
        continuity,
        joint: present(map, "joint").map(parse_joint).transpose()?,
    })
}

fn reals_of(map: &Map<String, Json>, key: &str) -> PyResult<Vec<f64>> {
    crate::measurement_model_api::reals(map, key)
}

fn parse_joint(value: &Json) -> PyResult<JointPoolingSpec> {
    let map = object(value, "joint pooling")?;
    let between = {
        let spec = object(member(map, "between")?, "between-context covariance")?;
        match text(spec, "kind")?.as_str() {
            "fixed" => JointBetweenSpec::Fixed(reals_of(spec, "values")?),
            "reml" => JointBetweenSpec::EstimatedReml,
            "dersimonian_laird" => JointBetweenSpec::EstimatedDersimonianLaird,
            other => {
                return Err(crate::value_err(format!(
                    "unknown between-context treatment `{other}`"
                )));
            }
        }
    };
    let coordinates = match present(map, "coordinates") {
        None => None,
        Some(_) => Some(
            list(map, "coordinates")?
                .iter()
                .map(parse_parameter_id)
                .collect::<PyResult<Vec<_>>>()?,
        ),
    };
    let mut members = Vec::new();
    for entry in list(map, "members")? {
        let spec = object(entry, "joint pooling member")?;
        let within = {
            let within = object(member(spec, "within")?, "within-context covariance")?;
            match text(within, "kind")?.as_str() {
                "supplied" => JointWithinSpec::Supplied(reals_of(within, "values")?),
                "derived" => {
                    let mut cross = Vec::new();
                    if present(within, "cross").is_some() {
                        for block in list(within, "cross")? {
                            let block = object(block, "cross-covariance block")?;
                            cross.push(antecedent::gcm::compose::CrossCovarianceBlock {
                                first: text(block, "first")?,
                                second: text(block, "second")?,
                                first_parameters: parse_terms(block, "first_parameters")?,
                                second_parameters: parse_terms(block, "second_parameters")?,
                                values: reals_of(block, "values")?,
                            });
                        }
                    }
                    JointWithinSpec::Derived {
                        cross,
                        independent_by_design: crate::measurement_model_api::opt_text(
                            within,
                            "independent_by_design",
                        )?,
                    }
                }
                other => {
                    return Err(crate::value_err(format!(
                        "unknown within-context covariance `{other}`"
                    )));
                }
            }
        };
        members.push(JointMemberSpec {
            more_versions: if present(spec, "more_versions").is_some() {
                texts(spec, "more_versions")?
                    .iter()
                    .map(|hex| version_id(hex))
                    .collect::<PyResult<Vec<_>>>()?
            } else {
                Vec::new()
            },
            within,
            evidence_dependence: crate::measurement_model_api::opt_text(
                spec,
                "evidence_dependence",
            )?,
        });
    }
    Ok(JointPoolingSpec {
        coordinates,
        between,
        covariance_id: text(map, "covariance_id")?,
        members,
    })
}

fn parameter_json(id: &antecedent::gcm::compose::ParameterId) -> Json {
    json!({"mechanism": id.mechanism, "term": term_json(&id.term)})
}

fn dependence_wire(dependence: &antecedent::DependenceInput) -> Json {
    match dependence {
        antecedent::DependenceInput::CrossCovariance { blocks } => json!({
            "kind": "cross_covariance",
            "blocks": blocks.iter().map(|b| json!({
                "first": b.first,
                "second": b.second,
                "first_parameters": b.first_parameters.iter().map(term_json).collect::<Vec<_>>(),
                "second_parameters": b.second_parameters.iter().map(term_json).collect::<Vec<_>>(),
                "values": b.values,
            })).collect::<Vec<_>>(),
        }),
        _ => json!({"kind": "unknown"}),
    }
}

fn target_json(target: &PoolingTarget) -> Json {
    match target {
        PoolingTarget::Intercept => json!({"kind": "intercept"}),
        PoolingTarget::Coefficient(parent) => json!({"kind": "coefficient", "parent": parent}),
        PoolingTarget::LogSigma => json!({"kind": "log_sigma"}),
        PoolingTarget::LogRatio { parent_levels, level } => json!({
            "kind": "log_ratio",
            "parent_levels": parent_levels.iter().map(|(p, l)| json!([p, l])).collect::<Vec<_>>(),
            "level": level,
        }),
    }
}

/// A partial pooling the gate admitted.
#[pyclass(name = "PooledMechanismHandle", skip_from_py_object)]
pub(crate) struct PooledHandle {
    inner: PooledMechanismSet,
}

#[pymethods]
impl PooledHandle {
    /// What the admission gate granted.
    fn admission_json(&self) -> String {
        let admission = self.inner.admission();
        json!({
            "identity": admission.identity().to_hex(),
            "parent": admission.parent.to_hex(),
            "children": admission.children.iter().map(MechanismVersionId::to_hex).collect::<Vec<_>>(),
            "evidence": admission.evidence.iter().map(SourceId::to_hex).collect::<Vec<_>>(),
            "assumption_id": admission.assumption_id,
        })
        .to_string()
    }

    /// The pooled summary of every scalar: the between-context variance used, the common
    /// mean and the weight each context keeps on its own estimate (parent first).
    fn terms_json(&self) -> String {
        let pooled = self.inner.pooled();
        json!({
            "exchangeability": match pooled.exchangeability() {
                ModelExchangeability::ParentAndChildren => "parent_and_children",
                ModelExchangeability::ChildrenAroundParent => "children_around_parent",
            },
            "terms": pooled.terms().iter().map(|term| json!({
                "target": target_json(term.target()),
                "tau_squared": term.tau_squared(),
                "common_mean": term.common_mean(),
                "common_mean_standard_error": term.common_mean_standard_error(),
                "own_weights": term.own_weights(),
                "posterior_standard_errors": term.posterior_standard_errors(),
            })).collect::<Vec<_>>(),
        })
        .to_string()
    }

    /// Whether the pooling is joint.
    fn is_joint(&self) -> bool {
        self.inner.joint().is_some()
    }

    /// The joint pooling's summaries: coordinates, admission, between-context covariance,
    /// common mean, and per-context posterior mean, covariance and own weights.
    fn joint_json(&self) -> PyResult<String> {
        let joint =
            self.inner.joint().ok_or_else(|| crate::value_err("the pooling is not joint"))?;
        let admission = joint.admission();
        let coordinates = joint.coordinates();
        let contexts = self.inner.member_count();
        let (mean, mean_covariance) = joint.common_mean();
        Ok(json!({
            "identity": admission.identity().to_hex(),
            "exchangeability": match joint.exchangeability() {
                ModelExchangeability::ChildrenAroundParent => "children_around_parent",
                ModelExchangeability::ParentAndChildren => "parent_and_children",
            },
            "coordinates": coordinates.iter().map(parameter_json).collect::<Vec<_>>(),
            "between_kind": format!("{:?}", admission.between).to_lowercase(),
            "covariance_id": admission.covariance_id,
            "between_covariance": joint.between_covariance(),
            "common_mean": mean,
            "common_mean_covariance": mean_covariance,
            "contexts": (0..contexts).map(|m| {
                let posterior = joint.posterior(m);
                json!({
                    "mean": posterior.as_ref().map(|p| p.0.clone()),
                    "covariance": posterior.as_ref().map(|p| p.1.clone()),
                    "own_weights": joint.own_weights(m),
                })
            }).collect::<Vec<_>>(),
        })
        .to_string())
    }

    /// The posterior covariance between the parameters of contexts `a` and `b`.
    fn joint_cross_covariance(&self, a: usize, b: usize) -> Option<Vec<f64>> {
        self.inner.joint()?.cross_covariance(a, b)
    }

    /// The mechanisms of context `member` of a joint pooling, as numbers of a composition.
    fn member_mechanisms_json(&self, member: usize) -> Refused<String> {
        match self.inner.member_mechanisms(member) {
            Ok(inputs) => (
                Some(
                    Json::Array(inputs.iter().map(mechanism_wire).collect::<Vec<_>>()).to_string(),
                ),
                None,
            ),
            Err(refusal) => refused(&refusal),
        }
    }

    /// The dependence a composition of `variables` in context `member` needs.
    #[pyo3(signature = (member, variables, independent_of_json=None))]
    fn dependence_json(
        &self,
        member: usize,
        variables: Vec<String>,
        independent_of_json: Option<&str>,
    ) -> PyResult<Refused<String>> {
        let mut independent = Vec::new();
        if let Some(text_json) = independent_of_json {
            let value = parse(text_json, "independent variables")?;
            for entry in value
                .as_array()
                .ok_or_else(|| crate::value_err("`independent_of` must be a list"))?
            {
                let map = object(entry, "independent variable")?;
                independent.push((text(map, "variable")?, parse_terms(map, "terms")?));
            }
        }
        Ok(match self.inner.dependence_for(member, &variables, &independent) {
            Ok(dependence) => (Some(dependence_wire(&dependence).to_string()), None),
            Err(refusal) => refused(&refusal),
        })
    }

    /// The joint posterior of the contexts `members` as aligned joint rows.
    #[pyo3(signature = (members, draws, *, cancel=None))]
    fn joint_law(
        &self,
        py: Python<'_>,
        members: Vec<usize>,
        draws: usize,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<PyJointDistributionArtifact>> {
        let inner = self.inner.clone();
        let outcome = crate::detach_catch(py, move || {
            let ctx = execution_context(0, None, cancel);
            Ok(inner.joint_law(&members, draws, &ctx))
        })?;
        Ok(match outcome {
            Ok(artifact) => {
                (Some(PyJointDistributionArtifact { artifact, source_claim: None }), None)
            }
            Err(refusal) => refused(&refusal),
        })
    }

    /// The pooled parent as the numbers of a mechanism of a composition.
    fn parent_json(&self) -> String {
        mechanism_wire(&self.inner.parent_input()).to_string()
    }

    /// The pooled specialization `index` (in the order of the request).
    fn child_json(&self, index: usize) -> Option<String> {
        self.inner.child_input(index).map(|input| mechanism_wire(&input).to_string())
    }

    /// The `fit` membership of a revision that declares the pooled mechanisms: every source of
    /// every member of the pooling.
    fn fit_evidence_json(&self) -> String {
        let membership = self.inner.fit_evidence();
        json!({
            "role": membership.role.as_str(),
            "sources": membership.sources.iter().map(SourceId::to_hex).collect::<Vec<_>>(),
            "declared_reuse": membership.declared_reuse,
        })
        .to_string()
    }

    /// A claim resting on the pooled versions, as the wire `revalidate` and `scene` read.
    fn claim_json(&self, key: &str, quantity: &str) -> PyResult<String> {
        Ok(claim_wire!(
            &self.inner.claim(key, digest_of(quantity, "a claim quantity")?),
            "model_conditional"
        ))
    }

    /// Seal the pooling's premises and its pooled mechanisms into a `mechanism_revision_v1`
    /// artifact.
    #[pyo3(signature = (*, cancel=None))]
    fn export(
        &self,
        py: Python<'_>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<Refused<(Py<PyBytes>, String)>> {
        let inner = self.inner.clone();
        let outcome = crate::detach_catch(py, move || {
            let ctx = execution_context(0, None, cancel);
            Ok(inner.export(&ctx))
        })?;
        Ok(match outcome {
            Ok(done) => {
                (Some((PyBytes::new(py, &done.bytes).unbind(), done.premises_digest)), None)
            }
            Err(refusal) => refused(&refusal),
        })
    }
}

// ---------------------------------------------------------------------------
// Entry points.
// ---------------------------------------------------------------------------

/// Introduce the mechanisms of a composition as the first versions of a lineage.
#[pyfunction]
fn mechanism_revision_introduce(
    composition: PyRef<'_, PreparedCompositionHandle>,
) -> Refused<MechanismRevisionSessionHandle> {
    match MechanismRevisionSession::introduce(composition.inner.clone()) {
        Ok(inner) => (Some(MechanismRevisionSessionHandle { inner }), None),
        Err(refusal) => refused(&refusal),
    }
}

/// Independently consume a `mechanism_revision_v1` artifact: recompute the premises digest,
/// rebuild the lineage and replay the weights or the pooling and the stored query.
#[pyfunction]
#[pyo3(signature = (artifact, expected_premises_digest=None, ledger=None, *, cancel=None))]
fn mechanism_revision_consume(
    py: Python<'_>,
    artifact: &[u8],
    expected_premises_digest: Option<&str>,
    ledger: Option<PyRef<'_, EvidenceLedgerHandle>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<Refused<String>> {
    let bytes = artifact.to_vec();
    let expected = expected_premises_digest.map(str::to_owned);
    let ledger = ledger.map(|handle| handle.session().clone());
    let outcome = crate::detach_catch(py, move || {
        let ctx = execution_context(0, None, cancel);
        Ok(consume_mechanism_revision_artifact(&bytes, expected.as_deref(), ledger.as_ref(), &ctx))
    })?;
    Ok(match outcome {
        Ok(consumed) => {
            let lineage = lineage_wire!(&consumed.lineage);
            let payload = match &consumed.payload {
                ConsumedRevisionPayload::Stacked { family, weights, result } => json!({
                    "kind": "stacked",
                    "family": family,
                    "weights": weights,
                    "result": decode_bits(&serde_json::to_value(result).unwrap_or(Json::Null)),
                }),
                ConsumedRevisionPayload::Pooling { result } => json!({
                    "kind": "pooling",
                    "result": decode_bits(&serde_json::to_value(result).unwrap_or(Json::Null)),
                }),
                ConsumedRevisionPayload::JointPooling { result } => json!({
                    "kind": "joint_pooling",
                    "result": decode_bits(&serde_json::to_value(result).unwrap_or(Json::Null)),
                }),
            };
            (
                Some(
                    json!({
                        "premises_digest": consumed.premises_digest,
                        "lineage": lineage,
                        "memberships": consumed.memberships.iter().map(|m| json!({
                            "role": m.role.as_str(),
                            "sources": m.sources.iter().map(SourceId::to_hex).collect::<Vec<_>>(),
                            "declared_reuse": m.declared_reuse,
                        })).collect::<Vec<_>>(),
                        "payload": payload,
                    })
                    .to_string(),
                ),
                None,
            )
        }
        Err(refusal) => refused(&refusal),
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<MechanismRevisionSessionHandle>()?;
    module.add_class::<RevisionSceneHandle>()?;
    module.add_class::<ProposalsHandle>()?;
    module.add_class::<RevisionVerificationHandle>()?;
    module.add_class::<StackedHandle>()?;
    module.add_class::<PooledHandle>()?;
    module.add_class::<DeclaredStructureHandle>()?;
    module.add_function(wrap_pyfunction!(structural_weight_bases, module)?)?;
    module.add_function(wrap_pyfunction!(mechanism_revision_introduce, module)?)?;
    module.add_function(wrap_pyfunction!(mechanism_revision_consume, module)?)?;
    Ok(())
}
