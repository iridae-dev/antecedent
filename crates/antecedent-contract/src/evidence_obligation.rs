//! Machine-readable evidence obligations.
//!
//! A failed causal contract (a transport derivation that cannot bind a factor,
//! a z-transport proof with an unsupplied joint law, a coordinate whose support
//! is missing, a front-door or back-door set that was never measured) owes
//! concrete evidence. An [`EvidenceObligation`] states that debt in a form a
//! planner can test against a proposed study: a stable id, a kind, the variables
//! and population, the regime (interventions, conditioning, joint versus
//! marginal), the reason, the contract slots it fills, and the source proof step
//! it came from.
//!
//! An obligation is a request, never a verdict. [`EvidenceObligation::addressed_by`]
//! is a necessary-condition screen on population, regime and joint law: a study
//! that matches only variable names never addresses it, and a study that passes
//! the screen still repairs identification only when the theorem-specific
//! checker that owns the contract accepts the hypothetical evidence. An
//! [`EvidenceObligationKind::EstablishAssumption`] obligation is never
//! addressed by a study: a proposed study does not prove an assumption.
//!
//! The vocabulary reuses [`crate::ObligationScope`] and the unresolved
//! [`crate::ObligationRecord`] of the existing assumption records; no existing
//! identifier changes.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write as _;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use crate::{ObligationRecord, ObligationScope, ScientificQuantity};
use antecedent_core::{EvidenceCatalog, FactorNeed, VariableId};
use antecedent_core::{canonical_order, named_variants};

/// Default bound on the variable coordinates of one obligation that a producer of obligations
/// from untrusted input applies. Validation is linear in the coordinates, so the obligation
/// itself carries no bound.
pub const MAX_OBLIGATION_COORDINATES: usize = 1024;

/// What kind of evidence an obligation asks for.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
#[non_exhaustive]
pub enum EvidenceObligationKind {
    /// Measure variables in a population/regime that already exists.
    Measure,
    /// Run an experiment (hard intervention set) in a population.
    Intervene,
    /// Observe a population that has no available law yet.
    ObservePopulation,
    /// Observe a named environment.
    ObserveEnvironment,
    /// Collect more rows of an existing design.
    IncreaseSample,
    /// Supply one joint law over several variables in one regime.
    ProvideJointLaw,
    /// Supply a conditional law (conditioning coordinates retained).
    ProvideConditionalLaw,
    /// Establish support (positivity / overlap / coverage) at coordinates.
    EstablishSupport,
    /// Establish an assumption. A proposed study never satisfies this.
    EstablishAssumption,
}

named_variants! {
    EvidenceObligationKind {
        Measure => "measure",
        Intervene => "intervene",
        ObservePopulation => "observe_population",
        ObserveEnvironment => "observe_environment",
        IncreaseSample => "increase_sample",
        ProvideJointLaw => "provide_joint_law",
        ProvideConditionalLaw => "provide_conditional_law",
        EstablishSupport => "establish_support",
        EstablishAssumption => "establish_assumption",
    }
}

impl EvidenceObligationKind {
    /// Whether a proposed study could ever address this kind. Only
    /// [`Self::EstablishAssumption`] cannot: a study produces evidence, it does
    /// not prove an assumption.
    #[must_use]
    pub const fn satisfiable_by_study(self) -> bool {
        !matches!(self, Self::EstablishAssumption)
    }
}

/// The regime an obligation asks evidence for.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ObligationRegime {
    /// Hard-intervention set; empty for an observational law.
    pub interventions: Arc<[VariableId]>,
    /// Conditioning coordinates the law retains.
    pub conditioned_on: Arc<[VariableId]>,
    /// Whether the variables must come from one joint law. A joint law over
    /// several variables is never implied by separate marginals or studies.
    pub joint: bool,
}

impl ObligationRegime {
    /// Observational, unconditional regime.
    #[must_use]
    pub fn observational(joint: bool) -> Self {
        Self { interventions: Arc::from([]), conditioned_on: Arc::from([]), joint }
    }
}

/// Where an obligation came from.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ObligationProvenance {
    /// Obligation family or theorem route (`transport`, `z_transport`,
    /// `support`, `backdoor`, `planner_delta`, `assumption_record`, ...).
    pub family: Arc<str>,
    /// The artifact, contract or failure the obligation was read from.
    pub source: Arc<str>,
    /// The source proof step (expression leaf, rule, coordinate), when known.
    pub proof_step: Option<Arc<str>>,
}

/// Everything an obligation is made of; the stable id is derived from it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EvidenceObligationSpec {
    /// Explicit scientific coordinates keyed by structural variable identity.
    /// Empty means no measurement semantics have been declared; never infer units.
    pub quantities: BTreeMap<VariableId, ScientificQuantity>,
    /// Kind of evidence requested.
    pub kind: EvidenceObligationKind,
    /// Scope reused from the existing obligation vocabulary.
    pub scope: ObligationScope,
    /// Variables of the requested law (empty only for sample and assumption
    /// obligations).
    pub variables: Arc<[VariableId]>,
    /// Population the evidence must be collected in.
    pub population: Option<Arc<str>>,
    /// Regime of the requested law.
    pub regime: ObligationRegime,
    /// Why the evidence is owed.
    pub reason: Arc<str>,
    /// Contract slots the evidence fills (`factor:<id>`, `coordinate:<i>`, ...).
    pub required_slots: Arc<[Arc<str>]>,
    /// Rows that must be added, for [`EvidenceObligationKind::IncreaseSample`].
    pub min_additional_samples: Option<u64>,
    /// Source of the obligation.
    pub provenance: ObligationProvenance,
}

/// A refused obligation: a registered reason code and a stable detail.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[error("{detail}: {message}")]
pub struct EvidenceObligationError {
    /// Registered runtime-refusal reason code.
    pub code: &'static str,
    /// Stable `evidence_obligations.*` detail.
    pub detail: &'static str,
    /// Human-readable explanation.
    pub message: String,
}

impl EvidenceObligationError {
    fn invalid(message: impl Into<String>) -> Self {
        Self {
            code: antecedent_core::reason_code!("invalid_argument"),
            detail: antecedent_core::reason_details::evidence_obligations::INVALID_OBLIGATION,
            message: message.into(),
        }
    }

    /// An obligation that a study, regime or contract cannot satisfy as stated,
    /// for example an assumption presented as satisfied by a study.
    #[must_use]
    pub fn wrong_contract(message: impl Into<String>) -> Self {
        Self {
            code: antecedent_core::reason_code!("transport_missing_evidence"),
            detail: antecedent_core::reason_details::evidence_obligations::WRONG_CONTRACT,
            message: message.into(),
        }
    }
}

/// What a candidate study could produce, as far as an obligation can screen it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EvidenceOffer {
    /// Explicit scientific coordinates keyed by structural variable identity.
    /// Empty means no measurement semantics have been declared; never infer units.
    pub quantities: BTreeMap<VariableId, ScientificQuantity>,
    /// Population the evidence would be collected in.
    pub population: Arc<str>,
    /// Hard-intervention set of the evidence.
    pub interventions: Arc<[VariableId]>,
    /// Conditioning coordinates already conditioned on.
    pub conditioned_on: Arc<[VariableId]>,
    /// Jointly or marginally measured variables.
    pub measured: Arc<[VariableId]>,
    /// Whether `measured` is one joint law (separate marginals are `false`).
    pub joint: bool,
    /// Rows the study would add, when it declares a sample size.
    pub additional_samples: Option<u64>,
}

/// One machine-readable evidence request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EvidenceObligation {
    /// Explicit scientific coordinates keyed by structural variable identity.
    /// Empty means no measurement semantics have been declared; never infer units.
    pub quantities: BTreeMap<VariableId, ScientificQuantity>,
    /// Stable id: a digest of the canonical (order-independent) content,
    /// truncated to 128 bits (32 hex digits). The field is public, so a
    /// hand-built value can disagree with its content; [`Self::validate`]
    /// refuses that, and decoders must call it.
    pub id: Arc<str>,
    /// Kind of evidence requested.
    pub kind: EvidenceObligationKind,
    /// Scope reused from the existing obligation vocabulary.
    pub scope: ObligationScope,
    /// Variables of the requested law.
    pub variables: Arc<[VariableId]>,
    /// Population the evidence must be collected in.
    pub population: Option<Arc<str>>,
    /// Regime of the requested law.
    pub regime: ObligationRegime,
    /// Why the evidence is owed.
    pub reason: Arc<str>,
    /// Contract slots the evidence fills.
    pub required_slots: Arc<[Arc<str>]>,
    /// Rows that must be added, for `IncreaseSample`.
    pub min_additional_samples: Option<u64>,
    /// Source proof step and route.
    pub provenance: ObligationProvenance,
}

fn sorted_ids(variables: &[VariableId]) -> Vec<u32> {
    canonical_order::multiset(variables.iter().map(|v| v.raw()).collect())
}

fn id_list(variables: &[VariableId]) -> String {
    sorted_ids(variables).iter().map(ToString::to_string).collect::<Vec<_>>().join(",")
}

fn distinct(variables: &[VariableId]) -> bool {
    canonical_order::is_set(&canonical_order::multiset(variables.to_vec()))
}

fn same_set(a: &[VariableId], b: &[VariableId]) -> bool {
    canonical_order::set(a.to_vec()) == canonical_order::set(b.to_vec())
}

/// Human-readable scope text for messages: a bound coordinate is shortened to
/// its first eight hex digits. Never an input to an identity; see [`scope_identity_text`].
pub(crate) fn scope_label(scope: ObligationScope) -> String {
    match scope {
        ObligationScope::Bound { coordinate } => format!("bound:{}", &coordinate.to_hex()[..8]),
        other => scope_identity_text(other),
    }
}

/// Scope text that enters derived obligation ids: the full coordinate of a
/// bound scope, so two distinct coordinates never give one id. Every other scope
/// reads as its stable name (with the horizon step for a horizon scope).
pub(crate) fn scope_identity_text(scope: ObligationScope) -> String {
    match scope {
        ObligationScope::Horizon { horizon } => format!("horizon:{horizon}"),
        ObligationScope::Bound { coordinate } => format!("bound:{}", coordinate.to_hex()),
        other => other.as_str().to_owned(),
    }
}

impl EvidenceObligation {
    /// Build and validate an obligation; its id is derived from the canonical
    /// content, so reordering variables or slots never changes it.
    ///
    /// # Errors
    /// `evidence_obligations.invalid_obligation` for a malformed obligation
    /// (empty reason or provenance, duplicate or too many variables, a missing
    /// population, or a regime that contradicts the kind) and
    /// `evidence_obligations.wrong_contract` for a joint-law obligation that
    /// does not ask for a joint law.
    pub fn try_new(spec: EvidenceObligationSpec) -> Result<Self, EvidenceObligationError> {
        validate_spec(&spec)?;
        let id = derive_id(&spec);
        Ok(Self {
            id,
            quantities: spec.quantities,
            kind: spec.kind,
            scope: spec.scope,
            variables: spec.variables,
            population: spec.population,
            regime: spec.regime,
            reason: spec.reason,
            required_slots: spec.required_slots,
            min_additional_samples: spec.min_additional_samples,
            provenance: spec.provenance,
        })
    }

    /// Bind explicitly declared measurement semantics to a structural obligation.
    /// Every requested variable must have a valid descriptor in the same population.
    /// The returned ID includes units, regime, horizon, functional, conditioning and transform.
    ///
    /// # Errors
    /// Refuses incomplete, invalid or incompatible coordinate declarations.
    pub fn with_quantities(
        self,
        quantities: BTreeMap<VariableId, ScientificQuantity>,
    ) -> Result<Self, EvidenceObligationError> {
        if quantities.len() != self.variables.len() {
            return Err(EvidenceObligationError::invalid(
                "declared scientific coordinates must cover every requested variable",
            ));
        }
        Self::try_new(EvidenceObligationSpec {
            quantities,
            kind: self.kind,
            scope: self.scope,
            variables: self.variables,
            population: self.population,
            regime: self.regime,
            reason: self.reason,
            required_slots: self.required_slots,
            min_additional_samples: self.min_additional_samples,
            provenance: self.provenance,
        })
    }

    /// Whether a proposed study could ever address this obligation.
    #[must_use]
    pub const fn satisfiable_by_study(&self) -> bool {
        self.kind.satisfiable_by_study()
    }

    /// Re-check a hand-built or decoded obligation: the content must pass the
    /// same validation as [`Self::try_new`] and the stored `id` must equal the
    /// id derived from that content.
    ///
    /// # Errors
    /// `evidence_obligations.invalid_obligation` for malformed content or a
    /// stored id that differs from the derived one.
    pub fn validate(&self) -> Result<(), EvidenceObligationError> {
        let spec = self.to_spec();
        validate_spec(&spec)?;
        if *derive_id(&spec) != *self.id {
            return Err(EvidenceObligationError::invalid(
                "a stored obligation id does not match its content",
            ));
        }
        Ok(())
    }

    fn to_spec(&self) -> EvidenceObligationSpec {
        EvidenceObligationSpec {
            quantities: self.quantities.clone(),
            kind: self.kind,
            scope: self.scope,
            variables: Arc::clone(&self.variables),
            population: self.population.clone(),
            regime: self.regime.clone(),
            reason: Arc::clone(&self.reason),
            required_slots: Arc::clone(&self.required_slots),
            min_additional_samples: self.min_additional_samples,
            provenance: self.provenance.clone(),
        }
    }

    /// Canonical, order-independent content string the id is a digest of.
    #[must_use]
    pub fn canonical(&self) -> String {
        canonical_content(&self.to_spec())
    }

    /// Necessary-condition screen: could evidence of this shape supply what the
    /// obligation asks for?
    ///
    /// The population, the exact intervention set, every needed variable, the
    /// conditioning coordinates and (when several variables are read) one
    /// joint law must all match; variable names alone never do. A match does
    /// not certify identification: the theorem-specific checker still decides.
    /// An [`EvidenceObligationKind::EstablishAssumption`] obligation is never
    /// addressed.
    #[must_use]
    pub fn addressed_by(&self, offer: &EvidenceOffer) -> bool {
        if !self.satisfiable_by_study() {
            return false;
        }
        let Some(population) = self.population.as_deref() else { return false };
        if offer.population.as_ref() != population
            || !same_set(&offer.interventions, &self.regime.interventions)
        {
            return false;
        }
        let needed: Vec<VariableId> = canonical_order::set(
            self.variables.iter().chain(self.regime.conditioned_on.iter()).copied().collect(),
        );
        let measured_or_set =
            |v: &VariableId| offer.measured.contains(v) || offer.interventions.contains(v);
        let conditioning_ok = offer
            .conditioned_on
            .iter()
            .all(|v| self.regime.conditioned_on.contains(v) && !self.variables.contains(v));
        let joint_ok = !(self.regime.joint || needed.len() > 1) || offer.joint;
        let samples_ok = match self.kind {
            EvidenceObligationKind::IncreaseSample => offer
                .additional_samples
                .zip(self.min_additional_samples)
                .is_some_and(|(have, need)| have >= need),
            _ => true,
        };
        let quantities_ok = self.quantities.iter().all(|(variable, quantity)| {
            offer
                .quantities
                .get(variable)
                .is_some_and(|supplied| quantity.require_same_coordinate(supplied).is_ok())
        });
        needed.iter().all(measured_or_set)
            && conditioning_ok
            && joint_ok
            && samples_ok
            && quantities_ok
    }

    /// The obligation of one executable factor that no available catalog regime
    /// satisfies. The kind is read structurally from the catalog and the need:
    ///
    /// * no available population law with exactly the needed intervention set:
    ///   `Intervene` when the need intervenes, else `ObservePopulation`;
    /// * such a regime exists but the need conditions: `ProvideConditionalLaw`;
    /// * otherwise a joint law when more than one variable is read:
    ///   `ProvideJointLaw`; else `Measure`.
    ///
    /// # Errors
    /// The need reads no variable, or too many.
    pub fn from_unmet_factor(
        catalog: &EvidenceCatalog,
        factor_id: &str,
        need: &FactorNeed<'_>,
        provenance: ObligationProvenance,
    ) -> Result<Self, EvidenceObligationError> {
        let needed = need.needed_variables();
        let has_regime = catalog.regimes.iter().any(|regime| {
            regime.supplies_population_law()
                && regime.population.as_ref() == need.population
                && same_set(&regime.interventions, need.interventions)
        });
        let kind = if !has_regime {
            if need.interventions.is_empty() {
                EvidenceObligationKind::ObservePopulation
            } else {
                EvidenceObligationKind::Intervene
            }
        } else if !need.conditioned_on.is_empty() {
            EvidenceObligationKind::ProvideConditionalLaw
        } else if needed.len() > 1 {
            EvidenceObligationKind::ProvideJointLaw
        } else {
            EvidenceObligationKind::Measure
        };
        Self::try_new(EvidenceObligationSpec {
            quantities: std::collections::BTreeMap::new(),
            kind,
            scope: ObligationScope::Factor,
            variables: Arc::from(need.variables),
            population: Some(Arc::from(need.population)),
            regime: ObligationRegime {
                interventions: Arc::from(need.interventions),
                conditioned_on: Arc::from(need.conditioned_on),
                joint: needed.len() > 1,
            },
            reason: Arc::from(format!(
                "transport.missing_evidence: no available regime satisfies factor {factor_id}"
            )),
            required_slots: Arc::from([Arc::from(format!("factor:{factor_id}"))]),
            min_additional_samples: None,
            provenance,
        })
    }

    /// The `EstablishAssumption` obligation of an unresolved assumption record,
    /// or `None` when the record no longer blocks a claim.
    ///
    /// # Errors
    /// An unresolved record whose id or check cannot form an obligation (for
    /// example an id containing a reserved identity separator) is refused,
    /// never dropped.
    #[must_use]
    pub fn from_unresolved_record(
        record: &ObligationRecord,
    ) -> Option<Result<Self, EvidenceObligationError>> {
        if !record.is_unresolved() {
            return None;
        }
        Some(Self::try_new(EvidenceObligationSpec {
            quantities: std::collections::BTreeMap::new(),
            kind: EvidenceObligationKind::EstablishAssumption,
            scope: record.scope,
            variables: Arc::from([]),
            population: None,
            regime: ObligationRegime::observational(false),
            reason: Arc::clone(&record.description),
            required_slots: Arc::from([Arc::clone(&record.id)]),
            min_additional_samples: None,
            provenance: ObligationProvenance {
                family: Arc::from("assumption_record"),
                source: Arc::clone(&record.id),
                proof_step: record.required_check.clone(),
            },
        }))
    }
}

fn validate_spec(spec: &EvidenceObligationSpec) -> Result<(), EvidenceObligationError> {
    use EvidenceObligationKind as K;
    let invalid = EvidenceObligationError::invalid;
    if spec.reason.trim().is_empty()
        || spec.provenance.family.trim().is_empty()
        || spec.provenance.source.trim().is_empty()
        || spec.provenance.proof_step.as_deref().is_some_and(|step| step.trim().is_empty())
    {
        return Err(invalid("an obligation needs a reason and a provenance family and source"));
    }
    if spec.required_slots.iter().any(|slot| slot.trim().is_empty()) {
        return Err(invalid("a required contract slot is empty"));
    }
    if !canonical_order::is_set(&canonical_order::multiset(
        spec.required_slots.iter().map(|slot| &**slot).collect::<Vec<&str>>(),
    )) {
        return Err(invalid("a required contract slot is listed twice"));
    }
    let slots_text = spec.required_slots.iter().map(AsRef::as_ref);
    let forges_later_field = |field: &str, field_index: usize| {
        FIELD_KEYS[field_index + 1..]
            .iter()
            .any(|key| field.contains(&format!("{FIELD_SEPARATOR}{key}")))
    };
    if spec.required_slots.iter().any(|slot| slot.contains(SLOT_JOIN))
        || spec.population.as_deref().is_some_and(|p| forges_later_field(p, KEY_POPULATION))
        || slots_text.clone().any(|slot| forges_later_field(slot, KEY_SLOTS))
        || forges_later_field(&spec.provenance.family, KEY_FAMILY)
        || forges_later_field(&spec.provenance.source, KEY_SOURCE)
        || spec.provenance.proof_step.as_deref().is_some_and(|t| forges_later_field(t, KEY_STEP))
    {
        return Err(invalid(
            "an obligation population, slot, family, source or proof step contains the \
             start of a later identity field (';' followed by its key), or a slot contains '|'",
        ));
    }
    if !distinct(&spec.variables)
        || !distinct(&spec.regime.interventions)
        || !distinct(&spec.regime.conditioned_on)
    {
        return Err(invalid("obligation variables must be distinct"));
    }
    if spec.quantities.values().map(|quantity| &quantity.variable_id).collect::<BTreeSet<_>>().len()
        != spec.quantities.len()
    {
        return Err(invalid("scientific coordinates need distinct stable variable identities"));
    }
    for (variable, quantity) in &spec.quantities {
        if !spec.variables.contains(variable)
            || quantity.validate().is_err()
            || spec.population.as_deref() != Some(quantity.population_id.as_str())
            || matches!(spec.scope, ObligationScope::Horizon { horizon } if horizon != quantity.horizon)
        {
            return Err(invalid(
                "scientific coordinates must be valid and match obligation variables, population and horizon",
            ));
        }
    }
    if !spec.quantities.is_empty() && spec.quantities.len() != spec.variables.len() {
        return Err(invalid("declared scientific coordinates must cover every requested variable"));
    }
    if spec.kind == K::EstablishAssumption {
        return if spec.population.is_none() && spec.min_additional_samples.is_none() {
            Ok(())
        } else {
            Err(invalid("an assumption obligation names no population or sample size"))
        };
    }
    if spec.population.as_deref().is_none_or(|p| p.trim().is_empty()) {
        return Err(invalid("a study obligation names the population it needs evidence in"));
    }
    let needs_variables = !matches!(spec.kind, K::IncreaseSample);
    if needs_variables && spec.variables.is_empty() {
        return Err(invalid("a law obligation names at least one variable"));
    }
    match spec.kind {
        K::Intervene if spec.regime.interventions.is_empty() => {
            Err(invalid("an intervene obligation names a non-empty intervention set"))
        }
        K::ObservePopulation | K::ObserveEnvironment if !spec.regime.interventions.is_empty() => {
            Err(invalid("an observation obligation carries no hard intervention"))
        }
        K::ProvideJointLaw if spec.variables.len() < 2 => {
            Err(invalid("a joint-law obligation names at least two variables"))
        }
        K::ProvideJointLaw if !spec.regime.joint => Err(EvidenceObligationError::wrong_contract(
            "a joint-law obligation must require one joint law",
        )),
        K::ProvideConditionalLaw if spec.regime.conditioned_on.is_empty() => {
            Err(invalid("a conditional-law obligation names its conditioning coordinates"))
        }
        K::IncreaseSample if spec.min_additional_samples.is_none_or(|n| n == 0) => {
            Err(invalid("an increase-sample obligation names a positive row count"))
        }
        _ => Ok(()),
    }
}

/// Separates the fields of the canonical content (`kind=..;scope=..;..`).
const FIELD_SEPARATOR: char = ';';
/// Joins the sorted required slots inside the `slots=[..]` field.
const SLOT_JOIN: char = '|';
/// Keys of the canonical content fields in order, each as it appears after
/// the separator; the last is the repeated `quantity:` entry. A free-text
/// field may not contain the separator followed by the key of a later field,
/// which is what makes the unframed text uniquely parseable.
const FIELD_KEYS: [&str; 13] = [
    "kind=",
    "scope=",
    "pop=",
    "vars=",
    "do=",
    "cond=",
    "joint=",
    "n=",
    "slots=",
    "family=",
    "source=",
    "step=",
    "quantity:",
];
const KEY_POPULATION: usize = 2;
const KEY_SLOTS: usize = 8;
const KEY_FAMILY: usize = 9;
const KEY_SOURCE: usize = 10;
const KEY_STEP: usize = 11;

fn canonical_content(spec: &EvidenceObligationSpec) -> String {
    let slots: Vec<&str> =
        canonical_order::multiset(spec.required_slots.iter().map(AsRef::as_ref).collect());
    let mut content = format!(
        "kind={};scope={};pop={};vars=[{}];do=[{}];cond=[{}];joint={};n={};slots=[{}];\
         family={};source={};step={}",
        spec.kind.as_str(),
        scope_identity_text(spec.scope),
        spec.population.as_deref().unwrap_or(""),
        id_list(&spec.variables),
        id_list(&spec.regime.interventions),
        id_list(&spec.regime.conditioned_on),
        spec.regime.joint,
        spec.min_additional_samples.map_or_else(String::new, |n| n.to_string()),
        slots.join(&SLOT_JOIN.to_string()),
        spec.provenance.family,
        spec.provenance.source,
        spec.provenance.proof_step.as_deref().unwrap_or(""),
    );
    // Preserve existing structural IDs, while binding every declared semantic dimension.
    for (variable, quantity) in &spec.quantities {
        let _ = write!(content, ";quantity:{}:{}", variable.raw(), quantity.canonical_identity());
    }
    content
}

/// The id is `eo1:<kind>:` plus the first 32 hex digits (128 bits) of the
/// BLAKE3 digest of the canonical content. The truncation is part of the stored
/// identity and is kept so existing ids never change; 128 bits is ample against
/// accidental collision but is not a collision bound against an adversary.
///
/// The canonical content is unframed text. It is injective on accepted inputs
/// because validation refuses a free-text field (population, slot, family,
/// source, proof step) containing `;` followed by the key of a later field, a
/// slot containing `|`, and a repeated slot; variable lists are numeric.
fn derive_id(spec: &EvidenceObligationSpec) -> Arc<str> {
    let digest = antecedent_core::identity::blake3_hex(canonical_content(spec).as_bytes());
    Arc::from(format!("eo1:{}:{}", spec.kind.as_str(), &digest[..32]))
}

/// The `EstablishAssumption` obligations of every unresolved assumption record.
///
/// An unresolved record that cannot form an obligation under its own id (an id with a
/// reserved identity separator, a blank description) is never dropped: it is owed as an
/// obligation keyed by the digest of its id ([`unrepresentable_assumption_obligation`]).
/// [`try_unresolved_assumption_obligations`] refuses such a record instead.
#[must_use]
pub fn unresolved_assumption_obligations(records: &[ObligationRecord]) -> Vec<EvidenceObligation> {
    records
        .iter()
        .filter_map(|record| {
            EvidenceObligation::from_unresolved_record(record).map(|built| {
                built.unwrap_or_else(|_| unrepresentable_assumption_obligation(record))
            })
        })
        .collect()
}

/// Provenance family of the obligation that stands for an unresolved assumption record
/// whose own id cannot name an obligation.
pub const UNREPRESENTABLE_ASSUMPTION_FAMILY: &str = "unrepresentable_assumption_record";

/// The obligation owed for an unresolved assumption record whose id cannot name one: an
/// `EstablishAssumption` obligation whose slot and provenance source are the BLAKE3 digest of
/// the record's id, so the assumption stays owed and two such records stay distinct.
///
/// # Panics
/// Never: the slot, source and reason are fixed hex and text that always validate.
#[must_use]
pub fn unrepresentable_assumption_obligation(record: &ObligationRecord) -> EvidenceObligation {
    let digest = antecedent_core::identity::blake3_hex(record.id.as_bytes());
    EvidenceObligation::try_new(EvidenceObligationSpec {
        quantities: std::collections::BTreeMap::new(),
        kind: EvidenceObligationKind::EstablishAssumption,
        scope: record.scope,
        variables: Arc::from([]),
        population: None,
        regime: ObligationRegime::observational(false),
        reason: Arc::from(
            "an unresolved assumption whose record id cannot name an obligation slot",
        ),
        required_slots: Arc::from([Arc::from(format!("assumption_record_{digest}"))]),
        min_additional_samples: None,
        provenance: ObligationProvenance {
            family: Arc::from(UNREPRESENTABLE_ASSUMPTION_FAMILY),
            source: Arc::from(format!("assumption_record_{digest}")),
            proof_step: None,
        },
    })
    .expect("a digest-keyed assumption obligation always validates")
}

/// The `EstablishAssumption` obligations of every unresolved assumption record,
/// refusing when any unresolved record cannot form an obligation, so an
/// unresolved assumption never disappears from the evidence owed.
///
/// # Errors
/// `evidence_obligations.invalid_obligation` for the first such record.
pub fn try_unresolved_assumption_obligations(
    records: &[ObligationRecord],
) -> Result<Vec<EvidenceObligation>, EvidenceObligationError> {
    records.iter().filter_map(EvidenceObligation::from_unresolved_record).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(kind: EvidenceObligationKind) -> EvidenceObligationSpec {
        EvidenceObligationSpec {
            quantities: std::collections::BTreeMap::new(),
            kind,
            scope: ObligationScope::Factor,
            variables: Arc::from([VariableId::from_raw(2), VariableId::from_raw(1)]),
            population: Some(Arc::from("target")),
            regime: ObligationRegime::observational(true),
            reason: Arc::from("owed"),
            required_slots: Arc::from([Arc::from("factor:f")]),
            min_additional_samples: None,
            provenance: ObligationProvenance {
                family: Arc::from("transport"),
                source: Arc::from("contract"),
                proof_step: Some(Arc::from("leaf:1")),
            },
        }
    }

    #[test]
    fn unresolved_record_conversion_covers_kind_status_and_invalid_ids() {
        use crate::ObligationKind;
        use antecedent_core::assumption::{AssumptionSource, AssumptionStatus};
        for kind in [
            ObligationKind::UserAssertion,
            ObligationKind::GraphicalImplication,
            ObligationKind::EmpiricalDiagnostic,
            ObligationKind::FailedCheck,
            ObligationKind::Uncheckable,
            ObligationKind::CheckNotRun,
        ] {
            for status in [
                AssumptionStatus::Declared,
                AssumptionStatus::Supported,
                AssumptionStatus::Contradicted,
                AssumptionStatus::Untestable,
            ] {
                for id in ["valid", "bad|id"] {
                    let record = ObligationRecord::new(
                        id,
                        ObligationScope::Program,
                        AssumptionSource::UserDeclared,
                        kind,
                        status,
                        "owed",
                    );
                    let unresolved =
                        matches!(kind, ObligationKind::FailedCheck | ObligationKind::CheckNotRun)
                            || matches!(
                                status,
                                AssumptionStatus::Declared | AssumptionStatus::Contradicted
                            );
                    let converted = EvidenceObligation::from_unresolved_record(&record);
                    assert_eq!(converted.is_some(), unresolved, "{kind:?} {status:?} {id}");
                    if let Some(result) = converted {
                        assert_eq!(result.is_err(), id == "bad|id");
                        if let Ok(obligation) = result {
                            assert_eq!(obligation.scope, record.scope);
                            assert_eq!(obligation.reason, record.description);
                            assert_eq!(
                                obligation.required_slots.as_ref(),
                                [Arc::clone(&record.id)]
                            );
                            assert_eq!(obligation.provenance.family.as_ref(), "assumption_record");
                            assert_eq!(obligation.provenance.source, record.id);
                            assert_eq!(obligation.provenance.proof_step, record.required_check);
                            assert!(obligation.validate().is_ok());
                        }
                    }
                    let strict =
                        try_unresolved_assumption_obligations(std::slice::from_ref(&record));
                    assert_eq!(strict.is_err(), unresolved && id == "bad|id");
                    let retained = unresolved_assumption_obligations(std::slice::from_ref(&record));
                    assert_eq!(retained.len(), usize::from(unresolved));
                    if unresolved {
                        assert_eq!(retained[0].kind, EvidenceObligationKind::EstablishAssumption);
                        assert_eq!(retained[0].scope, record.scope);
                        if id == "bad|id" {
                            let source = format!(
                                "assumption_record_{}",
                                antecedent_core::identity::blake3_hex(id.as_bytes())
                            );
                            assert_eq!(
                                retained[0].provenance.family.as_ref(),
                                UNREPRESENTABLE_ASSUMPTION_FAMILY
                            );
                            assert_eq!(retained[0].provenance.source.as_ref(), source);
                            assert_eq!(retained[0].required_slots.as_ref(), [Arc::from(source)]);
                            assert!(retained[0].validate().is_ok());
                        } else {
                            assert_eq!(
                                Some(&retained[0]),
                                strict.as_ref().ok().and_then(|v| v.first())
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn mixed_assumptions_are_all_owed_or_explicitly_refused() {
        use antecedent_core::assumption::{AssumptionSource, AssumptionStatus};
        let names = ["ordinary-a", "bad|a", "ordinary-b", "bad|b"];
        for mask in 0u8..16 {
            for reverse in [false, true] {
                let mut records: Vec<_> = names
                    .iter()
                    .enumerate()
                    .map(|(i, name)| {
                        ObligationRecord::new(
                            *name,
                            ObligationScope::Program,
                            AssumptionSource::UserDeclared,
                            crate::ObligationKind::UserAssertion,
                            if mask & (1 << i) != 0 {
                                AssumptionStatus::Declared
                            } else {
                                AssumptionStatus::Supported
                            },
                            "premise",
                        )
                    })
                    .collect();
                if reverse {
                    records.reverse();
                }
                let owed = unresolved_assumption_obligations(&records);
                let expected: Vec<_> =
                    records.iter().filter(|r| r.status == AssumptionStatus::Declared).collect();
                assert_eq!(owed.len(), expected.len(), "mixed_owed_count {mask} {reverse}");
                for (obligation, record) in owed.iter().zip(expected) {
                    let name = record.id.as_ref();
                    let slot = if name.contains('|') {
                        format!(
                            "assumption_record_{}",
                            antecedent_core::identity::blake3_hex(name.as_bytes())
                        )
                    } else {
                        name.to_owned()
                    };
                    assert_eq!(obligation.required_slots.len(), 1);
                    assert_eq!(
                        obligation.required_slots[0].as_ref(),
                        slot,
                        "mixed_owed_slot {mask} {reverse} {name}"
                    );
                    assert_eq!(obligation.scope, ObligationScope::Program);
                    assert_eq!(obligation.kind, EvidenceObligationKind::EstablishAssumption);
                    assert!(!obligation.satisfiable_by_study());
                    assert!(obligation.validate().is_ok());
                }
                let invalid_unresolved = (mask & 0b1010) != 0;
                let strict = try_unresolved_assumption_obligations(&records);
                assert_eq!(
                    strict.is_err(),
                    invalid_unresolved,
                    "mixed_strict_refusal {mask} {reverse}"
                );
                if let Ok(strict) = strict {
                    assert_eq!(strict, owed);
                }
            }
        }
    }

    #[test]
    fn names_round_trip() {
        for kind in EvidenceObligationKind::ALL {
            assert_eq!(EvidenceObligationKind::from_name(kind.as_str()), Some(kind));
        }
    }

    #[test]
    fn forged_fields_and_duplicate_slots_are_refused_so_encoding_is_injective() {
        type Mutate = fn(&mut EvidenceObligationSpec);
        let refused: [(&str, Mutate); 7] = [
            ("separator in a slot", |s| s.required_slots = Arc::from([Arc::from("a|b")])),
            ("forged step in the source", |s| s.provenance.source = Arc::from("x;step=y")),
            ("forged vars in the population", |s| {
                s.population = Some(Arc::from("t;vars=[1]"));
            }),
            ("forged family in a slot", |s| {
                s.required_slots = Arc::from([Arc::from("a;family=x")]);
            }),
            ("forged source in the family", |s| s.provenance.family = Arc::from("f;source=x")),
            ("forged quantity in the step", |s| {
                s.provenance.proof_step = Some(Arc::from("s;quantity:0:x"));
            }),
            ("duplicate slots", |s| s.required_slots = Arc::from([Arc::from("a"), Arc::from("a")])),
        ];
        for (case, mutate) in refused {
            let mut candidate = spec(EvidenceObligationKind::ProvideJointLaw);
            mutate(&mut candidate);
            assert!(EvidenceObligation::try_new(candidate).is_err(), "{case}");
        }
    }

    #[test]
    fn a_separator_that_forges_no_later_field_is_accepted() {
        let mut hedge = spec(EvidenceObligationKind::ProvideJointLaw);
        hedge.provenance.source = Arc::from("hedge:f=[1];f_prime=[2]");
        assert!(EvidenceObligation::try_new(hedge).is_ok());
    }

    #[test]
    fn field_keys_match_the_canonical_content() {
        let mut with_quantity = spec(EvidenceObligationKind::ProvideJointLaw);
        with_quantity.variables = Arc::from([]);
        let text = canonical_content(&with_quantity);
        let mut at = 0;
        for key in &FIELD_KEYS[..FIELD_KEYS.len() - 1] {
            let found = text[at..].find(key).expect("key present in order");
            at += found + key.len();
        }
    }

    #[test]
    fn unresolved_record_with_a_separator_is_refused_not_dropped() {
        let record = ObligationRecord::new(
            "a|b",
            ObligationScope::Program,
            antecedent_core::assumption::AssumptionSource::UserDeclared,
            crate::ObligationKind::CheckNotRun,
            antecedent_core::assumption::AssumptionStatus::Declared,
            "owed",
        );
        assert!(try_unresolved_assumption_obligations(std::slice::from_ref(&record)).is_err());
        // The infallible form keeps it owed, under the digest of its id.
        let owed = unresolved_assumption_obligations(std::slice::from_ref(&record));
        assert_eq!(owed.len(), 1);
        assert_eq!(owed[0].kind, EvidenceObligationKind::EstablishAssumption);
        assert_eq!(&*owed[0].provenance.family, UNREPRESENTABLE_ASSUMPTION_FAMILY);
        let direct = unrepresentable_assumption_obligation(&record);
        assert_eq!(direct.kind, EvidenceObligationKind::EstablishAssumption);
        assert_eq!(&*direct.provenance.family, UNREPRESENTABLE_ASSUMPTION_FAMILY);
        let digest = antecedent_core::identity::blake3_hex(record.id.as_bytes());
        assert_eq!(
            direct.required_slots.as_ref(),
            [Arc::from(format!("assumption_record_{digest}"))]
        );
        assert_eq!(&*direct.provenance.source, format!("assumption_record_{digest}").as_str());
        assert!(!direct.satisfiable_by_study());
        assert_ne!(&*direct.required_slots[0], &*record.id);
        let other = ObligationRecord::new(
            "a|c",
            ObligationScope::Program,
            antecedent_core::assumption::AssumptionSource::UserDeclared,
            crate::ObligationKind::CheckNotRun,
            antecedent_core::assumption::AssumptionStatus::Declared,
            "owed",
        );
        let both = unresolved_assumption_obligations(&[record, other]);
        assert_eq!(both.len(), 2);
        assert_ne!(both[0].id, both[1].id, "two unrepresentable records stay distinct");
    }

    #[test]
    fn validate_refuses_a_stored_id_that_disagrees() {
        let good =
            EvidenceObligation::try_new(spec(EvidenceObligationKind::ProvideJointLaw)).unwrap();
        assert!(good.validate().is_ok());
        let mut forged = good.clone();
        forged.id = Arc::from("eo1:provide_joint_law:00000000000000000000000000000000");
        assert!(forged.validate().is_err());
        let mut tampered = good;
        tampered.required_slots = Arc::from([Arc::from("a|b")]);
        assert!(tampered.validate().is_err());
    }

    // Identity site `contract.evidence_obligation.canonical_content`
    // (assurance/identity/identity_sites.toml): variables, interventions, conditioning and slots are sets
    // (validation refuses a repeat), and the unframed content is injective on every accepted
    // spec, including free text that contains the separators.

    fn obligation_id(spec: EvidenceObligationSpec) -> Option<Arc<str>> {
        EvidenceObligation::try_new(spec).ok().map(|obligation| obligation.id)
    }

    #[test]
    fn site_canonical_content_sets() {
        let variables = [VariableId::from_raw(1), VariableId::from_raw(2), VariableId::from_raw(5)];
        crate::identity_laws::assert_set(&variables, |listed| {
            let mut s = spec(EvidenceObligationKind::ProvideJointLaw);
            s.variables = Arc::from(listed);
            obligation_id(s)
        });
        let slots = ["factor:f", "factor:g", "support:h"];
        crate::identity_laws::assert_set(&slots, |listed| {
            let mut s = spec(EvidenceObligationKind::ProvideJointLaw);
            s.required_slots = listed.iter().map(|&slot| Arc::from(slot)).collect();
            obligation_id(s)
        });
        let conditioning = [VariableId::from_raw(7), VariableId::from_raw(8)];
        crate::identity_laws::assert_set(&conditioning, |listed| {
            let mut s = spec(EvidenceObligationKind::ProvideConditionalLaw);
            s.regime.conditioned_on = Arc::from(listed);
            obligation_id(s)
        });
    }

    #[test]
    fn a_derived_id_separates_bound_coordinates_that_share_a_short_label() {
        let mut bytes = [0xAB_u8; 32];
        let first = antecedent_core::SemanticDigest::from_bytes(bytes);
        bytes[31] ^= 1;
        let second = antecedent_core::SemanticDigest::from_bytes(bytes);
        let bound = |coordinate: antecedent_core::SemanticDigest| {
            let mut s = spec(EvidenceObligationKind::ProvideJointLaw);
            s.scope = ObligationScope::Bound { coordinate: coordinate.into() };
            s
        };
        assert_eq!(
            scope_label(ObligationScope::Bound { coordinate: first.into() }),
            scope_label(ObligationScope::Bound { coordinate: second.into() }),
            "the human-readable label is the short form"
        );
        let a = obligation_id(bound(first)).expect("valid");
        let b = obligation_id(bound(second)).expect("valid");
        assert_ne!(a, b);
        assert_eq!(a, obligation_id(bound(first)).expect("valid"));
    }

    #[test]
    fn site_canonical_content_is_injective_on_accepted_text() {
        let texts = ["t", "t;", ";pop=", "a|b", "x;step=y", "vars=[1]", "t;vars=[1]", "", "a,b"];
        let mut specs = Vec::new();
        for population in texts {
            for source in ["contract", "contract;", "c;family=x"] {
                let mut s = spec(EvidenceObligationKind::ProvideJointLaw);
                s.population = Some(Arc::from(population));
                s.provenance.source = Arc::from(source);
                specs.push(s);
            }
        }
        crate::identity_laws::assert_injective(
            &specs,
            |s| (s.population.clone(), s.provenance.source.clone()),
            |s| obligation_id(s.clone()),
        );
    }
}
