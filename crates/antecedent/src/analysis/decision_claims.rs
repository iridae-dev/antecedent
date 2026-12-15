//! Typed conversions from the estimate-crate claim types into decision atoms.
//!
//! The design crate cannot depend on the estimate crate, so the conversions live
//! here, beside [`super::BoundDecisionContract`]. Each reads a real estimate-crate result and
//! produces what the design adapters consume:
//!
//! - a [`ScenarioSetReport`] becomes one structural atom per scenario, keeping
//!   the scenario's status (`identified`, `structurally_unidentified`,
//!   `missing_evidence`, `unsupported_provider`, `support_failure`,
//!   `not_certified`, `unevaluated`), its declared weight and its support. A
//!   structurally unidentified scenario is an unidentified atom; every other
//!   scenario that produced no law is an unevaluated atom. Their mass is
//!   retained and never renormalized over the identified scenarios;
//! - declared weights are used only when the report is weighted
//!   ([`WeightedScenarioReport`]); an unweighted report yields unweighted atoms;
//! - a [`CpdagScenarioReport`] is graph dependent: one atom per completion, no
//!   weights, since completion counts are never probabilities. Completions a
//!   stop never enumerated become one unevaluated atom that carries the count,
//!   so invariance is never claimed over a class that was not fully read;
//! - an identified set (a [`StructuralEnvelope`], a [`WeightedScenarioReport`]
//!   range or an `IdentifiedSetInterval`) becomes one interval per action for
//!   `evaluate_identified_sets`, by interval arithmetic over the action's
//!   inputs.
//!
//! Every conversion records the source identity it read: the scenario ids, a
//! content digest of each scenario's status, weight and law, and the premises
//! and data digests the caller retained. A conversion given an expected
//! [`ClaimSource`] refuses when any of them changed.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::result_large_err,
    reason = "ExternalRefusal is the structured refusal of the external contract, returned by value on a cold once-per-claim refusal path; boxing it would change every claim-source signature"
)]

use std::collections::HashSet;

use antecedent_contract::{ExternalRefusal, ScientificQuantity};
use antecedent_core::{CanonicalEncode, CanonicalWriter, IdentifiedSet, SupportStatus, VariableId};
use antecedent_design::decision_adapters::{
    AdaptedClaims, AdaptedDecision, AdapterError, ClaimKind, ClaimProbability, IdentifiedUtility,
    SuppliedClaim, adapt_finite_scenarios, adapt_graph_dependent_claims, evaluate_adapted,
    utility_interval,
};
pub use antecedent_design::decision_contract::StructuralPolicy as DecisionStructuralPolicy;
use antecedent_design::decision_contract::{AdmissibleDecisionContract, StructuralPolicy};
use antecedent_design::decision_eval::Verdict;
use antecedent_design::decision_robustness::AtomSupport;
use antecedent_design::decision_structural::{AtomEvidence, AtomStatus};
use antecedent_estimate::IdentifiedSetInterval;
use antecedent_estimate::cpdag_scenarios::CpdagScenarioReport;
use antecedent_estimate::transport_scenarios::{
    SCENARIO_STATUSES, ScenarioResult, ScenarioSetReport, StatusMass, StructuralEnvelope,
    WeightedScenarioReport,
};
use antecedent_expr::ExactDistribution;
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;
use antecedent_stats::result_law::LawEvidence;

use super::decision_contract_facade::DecisionFacadeRefusal;

/// Atom identity of the completions a stop never enumerated.
pub const NOT_ENUMERATED_ATOM: &str = "cpdag.not_enumerated";

/// Domain tags of the three digests below. Each is a distinct stream, so a
/// scenario digest cannot be replayed as a source or not-enumerated digest.
// v2 binds typed atom values and frames every atom and probability list.
// Retained v1 scenario identities must be rebuilt from the original law.
const SCENARIO_DOMAIN: &str = "antecedent.decision_claims.scenario.v2";
const SOURCE_DOMAIN: &str = "antecedent.decision_claims.source.v1";
const NOT_ENUMERATED_DOMAIN: &str = "antecedent.decision_claims.not_enumerated.v1";

/// Why a conversion refused.
#[derive(Clone, Debug, PartialEq)]
pub enum ClaimError {
    /// The result cannot be read as the requested claim.
    UnsupportedClaimShape(&'static str),
    /// An action input has no bound outcome or range to read a utility from.
    MissingScenarioUtility {
        /// Action whose utility cannot be formed.
        action: String,
        /// Input position that has no bound value.
        input: usize,
    },
    /// `BayesOverStructures` needs genuine declared weights.
    ProbabilitiesNotDeclared {
        /// The structures are completions, whose counts are never probabilities.
        completion_counts: bool,
    },
    /// The source differs from the identity the caller retained.
    IdentityMismatch(String),
    /// A weighted report has no range (an unbounded outcome domain with
    /// unaccounted mass, or no identified scenario).
    RangeUnavailable,
    /// Structures that no identified set covers: unidentified or unevaluated
    /// scenarios, or a truncated completion enumeration.
    UnresolvedScenarios(usize),
    /// A design adapter refused.
    Adapter(AdapterError),
}

impl ClaimError {
    /// Structured refusal with a registered code and a namespaced detail.
    #[must_use]
    pub fn to_refusal(&self) -> ExternalRefusal {
        let invalid = antecedent_core::reason_code!("invalid_argument");
        let unsatisfied = antecedent_core::reason_code!("decision_contract_unsatisfied");
        let build = |code, detail: &str, offending: Option<String>, remedy| ExternalRefusal {
            code,
            stage: "adapt",
            detail: detail.to_owned(),
            offending,
            expected: None,
            supplied: None,
            capability: None,
            remedy,
        };
        match self {
            Self::UnsupportedClaimShape(why) => ExternalRefusal {
                expected: Some((*why).to_owned()),
                ..build(
                    invalid,
                    antecedent_core::reason_details::decision_claims::UNSUPPORTED_CLAIM_SHAPE,
                    None,
                    None,
                )
            },
            Self::MissingScenarioUtility { action, input } => build(
                unsatisfied,
                antecedent_core::reason_details::decision_claims::MISSING_SCENARIO_UTILITY,
                Some(format!("{action}.inputs[{input}]")),
                Some("bind every action input to an outcome the scenarios evaluate"),
            ),
            Self::ProbabilitiesNotDeclared { completion_counts } => ExternalRefusal {
                expected: Some("declared scenario weights".to_owned()),
                supplied: Some(
                    (if *completion_counts {
                        "completion counts (never probabilities)"
                    } else {
                        "none"
                    })
                    .to_owned(),
                ),
                ..build(
                    unsatisfied,
                    antecedent_core::reason_details::decision_claims::PROBABILITIES_NOT_DECLARED,
                    None,
                    Some(
                        "declare weights for the scenario set, or use a worst-case or invariance policy",
                    ),
                )
            },
            Self::IdentityMismatch(part) => build(
                invalid,
                antecedent_core::reason_details::decision_claims::IDENTITY_MISMATCH,
                Some(part.clone()),
                Some("convert the same scenario report the identity was recorded from"),
            ),
            Self::RangeUnavailable => build(
                unsatisfied,
                antecedent_core::reason_details::decision_claims::RANGE_UNAVAILABLE,
                None,
                Some("declare a finite outcome domain or weights that account for every scenario"),
            ),
            Self::UnresolvedScenarios(count) => build(
                unsatisfied,
                antecedent_core::reason_details::decision_claims::UNRESOLVED_SCENARIOS,
                Some(count.to_string()),
                Some(
                    "an identified set covers identified scenarios only; resolve the rest or use atoms",
                ),
            ),
            Self::Adapter(error) => error.to_refusal(),
        }
    }
}

/// An outcome the scenarios evaluate, bound to the action input it answers.
#[derive(Clone, Debug, PartialEq)]
pub struct OutcomeBinding {
    /// Outcome coordinate of the scenario law.
    pub outcome: VariableId,
    /// Scientific coordinate an action input reads it as.
    pub quantity: ScientificQuantity,
}

/// What the conversion needs beyond the report: the quantity each outcome
/// answers, the lineage of the laws, and the support of each scenario.
#[derive(Clone, Debug, PartialEq)]
pub struct ScenarioClaimBinding {
    /// Outcomes in artifact column order.
    pub outcomes: Vec<OutcomeBinding>,
    /// Meaning of the scenario laws.
    pub semantic: DistributionMeaningWire,
    /// Calibration of the laws: `Exact` for supplied exact laws, `NotMeasured`
    /// (or `PointOnly`) for an empirical plug-in.
    pub calibration: DistributionCalibration,
    /// Stable source or study identity.
    pub source_id: String,
    /// Provider identity (the scenario set's provider).
    pub provider_id: String,
    /// Identification identity of the causal contract the laws answer.
    pub causal_contract_id: String,
    /// Premises digest of the scenario set, as the caller retained it.
    pub premises_digest: String,
    /// Data digest of the scenario set, as the caller retained it.
    pub data_digest: String,
    /// Support of an identified scenario's evidence, by scenario id.
    pub support: Vec<(String, AtomSupport)>,
    /// Support of an identified scenario without its own entry.
    pub default_support: AtomSupport,
}

impl ScenarioClaimBinding {
    /// Bind `outcomes` with exact interventional laws and unassessed support.
    #[must_use]
    pub fn new(
        outcomes: Vec<OutcomeBinding>,
        source_id: &str,
        provider_id: &str,
        causal_contract_id: &str,
        premises_digest: &str,
        data_digest: &str,
    ) -> Self {
        Self {
            outcomes,
            semantic: DistributionMeaningWire::InterventionalPredictive,
            calibration: DistributionCalibration::Exact,
            source_id: source_id.to_owned(),
            provider_id: provider_id.to_owned(),
            causal_contract_id: causal_contract_id.to_owned(),
            premises_digest: premises_digest.to_owned(),
            data_digest: data_digest.to_owned(),
            support: Vec::new(),
            default_support: AtomSupport::unassessed(),
        }
    }

    /// Set the support of identified scenarios without their own entry.
    #[must_use]
    pub fn with_default_support(mut self, support: AtomSupport) -> Self {
        self.default_support = support;
        self
    }

    /// Set the support of one scenario's evidence.
    #[must_use]
    pub fn with_support(mut self, scenario: &str, support: AtomSupport) -> Self {
        self.support.push((scenario.to_owned(), support));
        self
    }

    fn support_of(&self, scenario: &str) -> AtomSupport {
        self.support
            .iter()
            .find(|(id, _)| id == scenario)
            .map_or_else(|| self.default_support.clone(), |(_, support)| support.clone())
    }

    fn validate(&self) -> Result<(), ClaimError> {
        let blank = [
            &self.source_id,
            &self.provider_id,
            &self.causal_contract_id,
            &self.premises_digest,
            &self.data_digest,
        ]
        .into_iter()
        .any(|s| s.trim().is_empty());
        let mut seen = HashSet::new();
        let repeated = self.outcomes.iter().any(|b| !seen.insert(b.outcome));
        if blank || self.outcomes.is_empty() || repeated {
            return Err(ClaimError::UnsupportedClaimShape(
                "a binding needs non-blank identities and distinct bound outcomes",
            ));
        }
        Ok(())
    }
}

/// Content digest of one scenario as the conversion read it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScenarioDigest {
    /// Scenario (or completion) identity.
    pub id: String,
    /// Status the scenario reported.
    pub status: String,
    /// Digest of its id, status, declared weight and law.
    pub digest: String,
}

/// The identity of what a conversion read.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClaimSource {
    /// `transport_scenarios` or `cpdag_completions`.
    pub kind: &'static str,
    /// Identity of the supplied CPDAG, for completions.
    pub cpdag_identity: Option<String>,
    /// Premises digest the caller retained.
    pub premises_digest: String,
    /// Data digest the caller retained.
    pub data_digest: String,
    /// Every scenario in report order.
    pub scenarios: Vec<ScenarioDigest>,
    /// Digest of everything above.
    pub identity: String,
}

fn scenario_digest(result: &ScenarioResult) -> String {
    let mut stream = CanonicalWriter::new(SCENARIO_DOMAIN);
    stream.text(&result.name).text(result.status).opt_real(result.weight);
    match &result.distribution {
        Some(law) => {
            stream.word(1).word(law.outcomes.len() as u64);
            for outcome in law.outcomes.iter() {
                stream.word(u64::from(outcome.raw()));
            }
            stream.word(law.atoms.len() as u64);
            for atom in law.atoms.iter() {
                stream.word(atom.len() as u64);
                for value in atom.iter() {
                    value.encode(&mut stream);
                }
            }
            stream.reals(&law.probabilities);
        }
        None => {
            stream.word(0);
        }
    }
    stream.finish_hex()
}

/// Digest of the scenarios that were not enumerated, bound to their count.
fn not_enumerated_digest(count: usize) -> String {
    CanonicalWriter::new(NOT_ENUMERATED_DOMAIN).word(count as u64).finish_hex()
}

/// Digest of a claim source: kind, CPDAG, bound digests and every scenario.
fn source_identity(
    kind: &str,
    cpdag_identity: Option<&str>,
    premises_digest: &str,
    data_digest: &str,
    scenarios: &[ScenarioDigest],
) -> String {
    let mut stream = CanonicalWriter::new(SOURCE_DOMAIN);
    stream
        .text(kind)
        .text(cpdag_identity.unwrap_or(""))
        .text(premises_digest)
        .text(data_digest)
        .word(scenarios.len() as u64);
    for scenario in scenarios {
        stream.text(&scenario.id).text(&scenario.status).text(&scenario.digest);
    }
    stream.finish_hex()
}

impl ClaimSource {
    fn new(
        kind: &'static str,
        cpdag_identity: Option<String>,
        binding: &ScenarioClaimBinding,
        scenarios: Vec<ScenarioDigest>,
    ) -> Self {
        let identity = source_identity(
            kind,
            cpdag_identity.as_deref(),
            &binding.premises_digest,
            &binding.data_digest,
            &scenarios,
        );
        Self {
            kind,
            cpdag_identity,
            premises_digest: binding.premises_digest.clone(),
            data_digest: binding.data_digest.clone(),
            scenarios,
            identity,
        }
    }

    /// Check this source against the identity the caller retained.
    ///
    /// # Errors
    /// The first part that differs: the kind, the CPDAG, the premises digest,
    /// the data digest, the scenario list, or one scenario's digest.
    pub fn verify(&self, expected: &Self) -> Result<(), ClaimError> {
        let mismatch = |part: &str| Err(ClaimError::IdentityMismatch(part.to_owned()));
        if self.kind != expected.kind {
            return mismatch("kind");
        }
        if self.cpdag_identity != expected.cpdag_identity {
            return mismatch("cpdag_identity");
        }
        if self.premises_digest != expected.premises_digest {
            return mismatch("premises_digest");
        }
        if self.data_digest != expected.data_digest {
            return mismatch("data_digest");
        }
        let ids = |s: &Self| s.scenarios.iter().map(|d| d.id.clone()).collect::<Vec<_>>();
        if ids(self) != ids(expected) {
            return mismatch("scenario_set");
        }
        for (read, wanted) in self.scenarios.iter().zip(&expected.scenarios) {
            if read.digest != wanted.digest || read.status != wanted.status {
                return mismatch(&read.id);
            }
        }
        if self.identity != expected.identity {
            return mismatch("identity");
        }
        Ok(())
    }
}

/// One scenario as an atom: what became of it and the support it carries.
#[derive(Clone, Debug, PartialEq)]
pub struct ScenarioAtomRecord {
    /// Scenario (or completion) identity; also the atom identity.
    pub id: String,
    /// One of `SCENARIO_STATUSES`, or `unevaluated` for the not-enumerated atom.
    pub status: &'static str,
    /// Declared weight, when the report is weighted.
    pub weight: Option<f64>,
    /// Overall empirical support of the atom's evidence.
    pub support: SupportStatus,
    /// Content digest of the scenario as read.
    pub digest: String,
    /// Why the scenario produced no law, when it did not.
    pub detail: Option<String>,
}

/// Converted scenario claims with their source identity and retained masses.
#[derive(Clone, Debug)]
pub struct ScenarioClaims {
    /// What was read.
    pub source: ClaimSource,
    /// Atoms for the contract's structural policy.
    pub adapted: AdaptedClaims,
    /// Per-atom status, weight, support and digest, in atom order.
    pub atoms: Vec<ScenarioAtomRecord>,
    /// Whether the report declared weights.
    pub declared_weights: bool,
    /// Count and declared mass per status, exactly as the report gives them.
    pub masses: Vec<StatusMass>,
    /// Declared mass assigned to no scenario; `None` for an unweighted report.
    pub residual_mass: Option<f64>,
}

/// An evaluated decision with the claims it read.
#[derive(Clone, Debug)]
pub struct ScenarioDecision {
    /// The converted claims.
    pub claims: ScenarioClaims,
    /// The decision over them.
    pub decision: AdaptedDecision,
    /// Each evaluated atom's leading actions (empty when no action is admissible).
    pub leaders: Vec<(String, Vec<String>)>,
}

/// Each evaluated atom (scenario or graph) with the actions that lead in it.
#[must_use]
pub fn atom_leaders(decision: &AdaptedDecision) -> Vec<(String, Vec<String>)> {
    decision
        .structural
        .atoms
        .iter()
        .filter_map(|atom| match &atom.status {
            AtomStatus::Evaluated(result) => Some((
                atom.id.clone(),
                match &result.verdict {
                    Verdict::UniquelyOptimal(id) => vec![id.clone()],
                    Verdict::Indistinguishable(ids) => ids.clone(),
                    Verdict::NoAdmissibleAction => Vec::new(),
                },
            )),
            _ => None,
        })
        .collect()
}

const SHAPE_LAW: &str =
    "an identified scenario law must be finite and numeric over the bound outcomes";

fn law_artifact(
    law: &ExactDistribution,
    binding: &ScenarioClaimBinding,
) -> Result<Box<DistributionArtifact>, ClaimError> {
    let shape = ClaimError::UnsupportedClaimShape(SHAPE_LAW);
    let axes = binding
        .outcomes
        .iter()
        .map(|b| law.outcomes.iter().position(|o| *o == b.outcome))
        .collect::<Option<Vec<usize>>>()
        .ok_or_else(|| shape.clone())?;
    if law.atoms.is_empty() || law.atoms.len() != law.probabilities.len() {
        return Err(shape);
    }
    let mut draws = Vec::with_capacity(law.atoms.len() * axes.len());
    for atom in law.atoms.iter() {
        for axis in &axes {
            let value = atom
                .get(*axis)
                .and_then(antecedent_core::Value::as_f64)
                .ok_or_else(|| shape.clone())?;
            draws.push(value);
        }
    }
    let quantities: Vec<ScientificQuantity> =
        binding.outcomes.iter().map(|b| b.quantity.clone()).collect();
    let identity = DistributionIdentity::new(
        binding.semantic,
        &quantities,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: binding.source_id.clone(),
            provider_id: binding.provider_id.clone(),
            rng_id: "deterministic_exact".to_owned(),
            snapshot_id: binding.data_digest.clone(),
            causal_contract_id: binding.causal_contract_id.clone(),
        },
    )
    .map_err(|_| shape.clone())?;
    let artifact = DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".to_owned(), "quantity".to_owned()],
            shape: [law.atoms.len(), axes.len()],
            weights: Some(law.probabilities.to_vec()),
            supported: None,
            calibration: binding.calibration,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .map_err(|_| shape)?;
    // The finite law arrives as atoms and probabilities. This conversion holds no ledger
    // observation identities. The data digest is a caller-retained content string, not that
    // set, and an empty declaration would claim the law rests on no observations.
    Ok(Box::new(artifact.with_evidence(LawEvidence::undeclared())))
}

fn evidence_of(
    result: &ScenarioResult,
    binding: &ScenarioClaimBinding,
) -> Result<AtomEvidence, ClaimError> {
    Ok(match result.status {
        "identified" => {
            let law = result.distribution.as_ref().ok_or(ClaimError::UnsupportedClaimShape(
                "an identified scenario carries its law",
            ))?;
            AtomEvidence::Evaluated(law_artifact(law, binding)?)
        }
        "structurally_unidentified" => AtomEvidence::Unidentified,
        _ => AtomEvidence::Unevaluated(match &result.detail {
            Some(detail) => format!("{}: {detail}", result.status),
            None => result.status.to_owned(),
        }),
    })
}

fn support_of(result: &ScenarioResult, binding: &ScenarioClaimBinding) -> AtomSupport {
    match result.status {
        "identified" => binding.support_of(&result.name),
        "support_failure" => AtomSupport::uniform(SupportStatus::OutsideEmpiricalSupport),
        _ => AtomSupport::uniform(SupportStatus::MissingEvidence),
    }
}

struct Input<'a> {
    kind: ClaimKind,
    cpdag_identity: Option<String>,
    results: &'a [ScenarioResult],
    weighted: Option<&'a WeightedScenarioReport>,
    masses: Vec<StatusMass>,
    residual_mass: Option<f64>,
    not_enumerated: usize,
}

/// The question of one scenario-claim build: the claim kind, the completion-set identity, the
/// count of completions not enumerated and the residual mass.
fn build_question(
    kind: ClaimKind,
    cpdag_identity: Option<&str>,
    not_enumerated: usize,
    residual_mass: Option<f64>,
) -> [u8; 32] {
    use crate::analysis::supplied_identity::Declaration;
    let kind = match kind {
        ClaimKind::Point => "point",
        ClaimKind::GraphDependent => "graph_dependent",
        ClaimKind::WeightedGraphPosterior => "weighted_graph_posterior",
        ClaimKind::FiniteScenarios => "finite_scenarios",
    };
    let mut declaration = Declaration::new("antecedent.decision_claims.build.v2");
    declaration
        .field("kind", kind)
        .field("cpdag_identity", &cpdag_identity)
        .field("not_enumerated", &not_enumerated)
        .field("residual_mass", &residual_mass);
    declaration.finish()
}

/// Declared weights: all scenarios or none, and only with a weighted report.
fn check_weights(input: &Input<'_>) -> Result<bool, ClaimError> {
    let Some(weighted) = input.weighted else {
        if input.results.iter().any(|r| r.weight.is_some()) {
            return Err(ClaimError::UnsupportedClaimShape(
                "scenario weights are declared only through a weighted report",
            ));
        }
        return Ok(false);
    };
    if input.results.iter().any(|r| r.weight.is_none()) {
        return Err(ClaimError::UnsupportedClaimShape(
            "a weighted report needs a declared weight for every scenario",
        ));
    }
    let identified: f64 =
        input.results.iter().filter(|r| r.status == "identified").filter_map(|r| r.weight).sum();
    if (identified - weighted.identified_mass).abs() > 1e-9 {
        return Err(ClaimError::IdentityMismatch("weighted_report".to_owned()));
    }
    Ok(true)
}

fn digests_of(input: &Input<'_>) -> Result<Vec<ScenarioDigest>, ClaimError> {
    let mut digests = Vec::with_capacity(input.results.len() + 1);
    for result in input.results {
        if !SCENARIO_STATUSES.contains(&result.status) {
            return Err(ClaimError::UnsupportedClaimShape("an unknown scenario status"));
        }
        digests.push(ScenarioDigest {
            id: result.name.to_string(),
            status: result.status.to_owned(),
            digest: scenario_digest(result),
        });
    }
    if input.not_enumerated > 0 {
        digests.push(ScenarioDigest {
            id: NOT_ENUMERATED_ATOM.to_owned(),
            status: "unevaluated".to_owned(),
            digest: not_enumerated_digest(input.not_enumerated),
        });
    }
    Ok(digests)
}

fn build(
    input: &Input<'_>,
    binding: &ScenarioClaimBinding,
    policy: StructuralPolicy,
    expected: Option<&ClaimSource>,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<(ScenarioClaims, crate::analysis::supplied_terminal::FamilyPublication), ClaimError> {
    let (_scoped, publication) = crate::analysis::supplied_terminal::enter_family(
        ctx,
        crate::planner::lowered::ProgramCell::DecisionScenarioClaims,
        if input.kind == ClaimKind::GraphDependent {
            "antecedent.claims.cpdag_completion_atoms"
        } else {
            "antecedent.claims.scenario_atoms"
        },
        build_question(
            input.kind,
            input.cpdag_identity.as_deref(),
            input.not_enumerated,
            input.residual_mass,
        ),
    )
    .map_err(|refusal| ClaimError::UnsupportedClaimShape(refusal.message()))?;
    binding.validate()?;
    let declared = check_weights(input)?;
    let completions = input.kind == ClaimKind::GraphDependent;
    if policy == StructuralPolicy::BayesOverStructures && !declared {
        return Err(ClaimError::ProbabilitiesNotDeclared { completion_counts: completions });
    }
    let digests = digests_of(input)?;
    let kind = if completions { "cpdag_completions" } else { "transport_scenarios" };
    let source = ClaimSource::new(kind, input.cpdag_identity.clone(), binding, digests);
    if let Some(expected) = expected {
        source.verify(expected)?;
    }
    let mut records = Vec::with_capacity(source.scenarios.len());
    let mut claims = Vec::with_capacity(source.scenarios.len());
    for (result, scenario) in input.results.iter().zip(&source.scenarios) {
        let support = support_of(result, binding);
        records.push(ScenarioAtomRecord {
            id: scenario.id.clone(),
            status: result.status,
            weight: result.weight,
            support: support.overall,
            digest: scenario.digest.clone(),
            detail: result.detail.clone(),
        });
        claims.push(SuppliedClaim {
            id: scenario.id.clone(),
            probability: result
                .weight
                .map_or(ClaimProbability::Unspecified, ClaimProbability::Genuine),
            evidence: evidence_of(result, binding)?,
            support,
        });
    }
    if input.not_enumerated > 0 {
        let count = u64::try_from(input.not_enumerated).unwrap_or(u64::MAX);
        let support = AtomSupport::uniform(SupportStatus::MissingEvidence);
        records.push(ScenarioAtomRecord {
            id: NOT_ENUMERATED_ATOM.to_owned(),
            status: "unevaluated",
            weight: None,
            support: support.overall,
            digest: source.scenarios.last().map(|d| d.digest.clone()).unwrap_or_default(),
            detail: Some(format!("up to {count} completions were never enumerated")),
        });
        claims.push(SuppliedClaim {
            id: NOT_ENUMERATED_ATOM.to_owned(),
            probability: ClaimProbability::CompletionCount(count),
            evidence: AtomEvidence::Unevaluated(format!(
                "not_enumerated: up to {count} completions were never enumerated"
            )),
            support,
        });
    }
    let adapted = if completions {
        adapt_graph_dependent_claims(claims, policy)
    } else {
        adapt_finite_scenarios(claims, policy)
    }
    .map_err(ClaimError::Adapter)?;
    let claims = ScenarioClaims {
        source,
        adapted,
        atoms: records,
        declared_weights: declared,
        masses: input.masses.clone(),
        residual_mass: input.residual_mass,
    };
    Ok((claims, publication))
}

/// Convert a scenario-set report into one atom per scenario.
///
/// Weights are the report's declared weights and nothing else; an unweighted
/// report gives unweighted atoms. `expected` is the source identity retained
/// when the claims were first read.
///
/// # Errors
/// An unreadable report or binding, `BayesOverStructures` without declared
/// weights (`decision_claims.probabilities_not_declared`), a source that
/// differs from `expected` (`decision_claims.identity_mismatch`), and any
/// refusal of the design adapter.
#[deprecated(since = "3.1.0", note = "use scenario_claims_in; removed in 4.0")]
pub fn scenario_claims(
    report: &ScenarioSetReport,
    binding: &ScenarioClaimBinding,
    policy: StructuralPolicy,
    expected: Option<&ClaimSource>,
) -> Result<ScenarioClaims, ClaimError> {
    scenario_claims_in(
        report,
        binding,
        policy,
        expected,
        &crate::analysis::supplied_terminal::ambient_context(),
    )
}

/// [`scenario_claims`] under the execution context `ctx`.
///
/// # Errors
/// As [`scenario_claims`].
pub fn scenario_claims_in(
    report: &ScenarioSetReport,
    binding: &ScenarioClaimBinding,
    policy: StructuralPolicy,
    expected: Option<&ClaimSource>,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<ScenarioClaims, ClaimError> {
    let (claims, publication) = prepare_scenario_claims(report, binding, policy, expected, ctx)?;
    publication.finish(Ok(claims))
}

fn prepare_scenario_claims(
    report: &ScenarioSetReport,
    binding: &ScenarioClaimBinding,
    policy: StructuralPolicy,
    expected: Option<&ClaimSource>,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<(ScenarioClaims, crate::analysis::supplied_terminal::FamilyPublication), ClaimError> {
    build(
        &Input {
            kind: ClaimKind::FiniteScenarios,
            cpdag_identity: None,
            results: &report.scenarios,
            weighted: report.weighted.as_ref(),
            masses: report.masses.clone(),
            residual_mass: report.residual_mass,
            not_enumerated: 0,
        },
        binding,
        policy,
        expected,
        ctx,
    )
}

/// Convert a CPDAG completion report into graph-dependent atoms: one per
/// completion, never weighted. Completion counts are retained and never become
/// probabilities, so `BayesOverStructures` refuses.
///
/// # Errors
/// As [`scenario_claims`], plus a completion receipt that disagrees with the
/// scenario results, and a report in which nothing was enumerated.
#[deprecated(since = "3.1.0", note = "use cpdag_claims_in; removed in 4.0")]
pub fn cpdag_claims(
    report: &CpdagScenarioReport,
    binding: &ScenarioClaimBinding,
    policy: StructuralPolicy,
    expected: Option<&ClaimSource>,
) -> Result<ScenarioClaims, ClaimError> {
    cpdag_claims_in(
        report,
        binding,
        policy,
        expected,
        &crate::analysis::supplied_terminal::ambient_context(),
    )
}

/// [`cpdag_claims`] under the execution context `ctx`.
///
/// # Errors
/// As [`cpdag_claims`].
pub fn cpdag_claims_in(
    report: &CpdagScenarioReport,
    binding: &ScenarioClaimBinding,
    policy: StructuralPolicy,
    expected: Option<&ClaimSource>,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<ScenarioClaims, ClaimError> {
    let (claims, publication) = prepare_cpdag_claims(report, binding, policy, expected, ctx)?;
    publication.finish(Ok(claims))
}

/// The CPDAG claims [`cpdag_claims_in`] publishes, before that publication is finished.
///
/// # Errors
/// As [`cpdag_claims_in`].
pub(crate) fn prepare_cpdag_claims(
    report: &CpdagScenarioReport,
    binding: &ScenarioClaimBinding,
    policy: StructuralPolicy,
    expected: Option<&ClaimSource>,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<(ScenarioClaims, crate::analysis::supplied_terminal::FamilyPublication), ClaimError> {
    let inner = report.report.as_ref();
    let results = inner.map_or(&[][..], |r| r.scenarios.as_slice());
    let aligned = results.len() == report.completions.len()
        && results
            .iter()
            .zip(&report.completions)
            .all(|(r, c)| r.name == c.id && r.status == c.status);
    if !aligned {
        return Err(ClaimError::IdentityMismatch("completions".to_owned()));
    }
    if results.is_empty() && report.not_enumerated == 0 {
        return Err(ClaimError::UnsupportedClaimShape("no completion was enumerated"));
    }
    build(
        &Input {
            kind: ClaimKind::GraphDependent,
            cpdag_identity: Some(report.cpdag_identity.to_string()),
            results,
            weighted: None,
            masses: inner.map_or_else(Vec::new, |r| r.masses.clone()),
            residual_mass: None,
            not_enumerated: report.not_enumerated,
        },
        binding,
        policy,
        expected,
        ctx,
    )
}

fn finish(
    contract: &AdmissibleDecisionContract,
    claims: ScenarioClaims,
) -> Result<ScenarioDecision, DecisionFacadeRefusal> {
    let decision = evaluate_adapted(contract, &claims.adapted).map_err(|e| e.to_refusal())?;
    let leaders = atom_leaders(&decision);
    Ok(ScenarioDecision { claims, decision, leaders })
}

fn check_causal(
    causal_identification: &str,
    binding: &ScenarioClaimBinding,
) -> Result<(), DecisionFacadeRefusal> {
    if binding.causal_contract_id == causal_identification {
        return Ok(());
    }
    Err(ClaimError::IdentityMismatch("causal_contract_id".to_owned()).to_refusal())
}

/// Read a scenario report under an admissible decision contract, end to end: convert
/// to atoms, then evaluate them under the contract's structural policy.
/// `causal_identification` is the identification identity the decision consumes (a bound
/// contract's [`super::BoundDecisionContract::causal_identification`]).
///
/// # Errors
/// A binding whose causal identity is not `causal_identification`, any refusal of
/// [`scenario_claims`], and any refusal of the structural evaluation or the
/// robustness assessment (including a `policy` different from the contract's).
#[deprecated(since = "3.1.0", note = "use evaluate_scenario_decision_in; removed in 4.0")]
pub fn evaluate_scenario_decision(
    contract: &AdmissibleDecisionContract,
    causal_identification: &str,
    report: &ScenarioSetReport,
    binding: &ScenarioClaimBinding,
    policy: StructuralPolicy,
    expected: Option<&ClaimSource>,
) -> Result<ScenarioDecision, DecisionFacadeRefusal> {
    evaluate_scenario_decision_in(
        contract,
        causal_identification,
        report,
        binding,
        policy,
        expected,
        &crate::analysis::supplied_terminal::ambient_context(),
    )
}

/// [`evaluate_scenario_decision`] under the execution context `ctx`.
///
/// # Errors
/// As [`evaluate_scenario_decision`].
pub fn evaluate_scenario_decision_in(
    contract: &AdmissibleDecisionContract,
    causal_identification: &str,
    report: &ScenarioSetReport,
    binding: &ScenarioClaimBinding,
    policy: StructuralPolicy,
    expected: Option<&ClaimSource>,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<ScenarioDecision, DecisionFacadeRefusal> {
    check_causal(causal_identification, binding)?;
    let (claims, publication) = prepare_scenario_claims(report, binding, policy, expected, ctx)
        .map_err(|error| error.to_refusal())?;
    publication.finish(finish(contract, claims))
}

/// As [`evaluate_scenario_decision`], over the completions of a CPDAG.
///
/// # Errors
/// As [`evaluate_scenario_decision`], with [`cpdag_claims`].
#[deprecated(since = "3.1.0", note = "use evaluate_cpdag_decision_in; removed in 4.0")]
pub fn evaluate_cpdag_decision(
    contract: &AdmissibleDecisionContract,
    causal_identification: &str,
    report: &CpdagScenarioReport,
    binding: &ScenarioClaimBinding,
    policy: StructuralPolicy,
    expected: Option<&ClaimSource>,
) -> Result<ScenarioDecision, DecisionFacadeRefusal> {
    evaluate_cpdag_decision_in(
        contract,
        causal_identification,
        report,
        binding,
        policy,
        expected,
        &crate::analysis::supplied_terminal::ambient_context(),
    )
}

/// [`evaluate_cpdag_decision`] under the execution context `ctx`.
///
/// # Errors
/// As [`evaluate_cpdag_decision`].
pub fn evaluate_cpdag_decision_in(
    contract: &AdmissibleDecisionContract,
    causal_identification: &str,
    report: &CpdagScenarioReport,
    binding: &ScenarioClaimBinding,
    policy: StructuralPolicy,
    expected: Option<&ClaimSource>,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<ScenarioDecision, DecisionFacadeRefusal> {
    check_causal(causal_identification, binding)?;
    let (claims, publication) = prepare_cpdag_claims(report, binding, policy, expected, ctx)
        .map_err(|error| error.to_refusal())?;
    publication.finish(finish(contract, claims))
}

/// One interval per action from a lookup of each input's range. Hard
/// constraints cannot be read from an interval, so a contract with any refuses.
fn utilities_with(
    contract: &AdmissibleDecisionContract,
    support: &AtomSupport,
    lookup: impl Fn(&ScientificQuantity) -> Option<(f64, f64)>,
) -> Result<Vec<IdentifiedUtility>, ClaimError> {
    if !contract.contract.constraints.is_empty() {
        return Err(ClaimError::UnsupportedClaimShape(
            "hard constraints need per-scenario evaluation, not an interval",
        ));
    }
    contract
        .contract
        .actions
        .iter()
        .map(|action| {
            let inputs = action
                .inputs
                .iter()
                .enumerate()
                .map(|(k, quantity)| {
                    let missing = || ClaimError::MissingScenarioUtility {
                        action: action.id.clone(),
                        input: k,
                    };
                    let (lower, upper) = lookup(quantity).ok_or_else(missing)?;
                    IdentifiedSet::try_new(lower, upper).map_err(|_| {
                        ClaimError::UnsupportedClaimShape(
                            "interval endpoints must be finite with lower at most upper",
                        )
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let utility = utility_interval(&contract.contract, &action.id, &inputs)
                .map_err(ClaimError::Adapter)?;
            Ok(IdentifiedUtility {
                action_id: action.id.clone(),
                utility,
                hard_exclusions: Vec::new(),
                support: support.clone(),
            })
        })
        .collect()
}

fn from_ranges(
    contract: &AdmissibleDecisionContract,
    binding: &ScenarioClaimBinding,
    ranges: &[(VariableId, f64, f64)],
    support: &AtomSupport,
) -> Result<Vec<IdentifiedUtility>, ClaimError> {
    utilities_with(contract, support, |quantity| {
        let bound = binding
            .outcomes
            .iter()
            .find(|b| b.quantity.require_same_coordinate(quantity).is_ok())?;
        ranges.iter().find(|(o, _, _)| *o == bound.outcome).map(|(_, lo, hi)| (*lo, *hi))
    })
}

/// Interval of each action's utility from a structural envelope. The envelope
/// ranges over the identified scenarios only; it says nothing about the rest.
///
/// # Errors
/// An action input with no bound outcome (`missing_scenario_utility`), a
/// contract with hard constraints, and any refusal of `utility_interval`.
pub fn envelope_identified_utilities(
    contract: &AdmissibleDecisionContract,
    envelope: &StructuralEnvelope,
    binding: &ScenarioClaimBinding,
    support: &AtomSupport,
) -> Result<Vec<IdentifiedUtility>, ClaimError> {
    let ranges: Vec<(VariableId, f64, f64)> =
        envelope.means.iter().map(|m| (m.outcome, m.lower, m.upper)).collect();
    from_ranges(contract, binding, &ranges, support)
}

/// Interval of each action's utility from a weighted report: the range the
/// mixture mean takes when unaccounted mass sits anywhere in the declared
/// outcome domain. Never renormalized over the identified scenarios.
///
/// # Errors
/// A report without a range (`range_unavailable`), plus the refusals of
/// [`envelope_identified_utilities`].
pub fn weighted_identified_utilities(
    contract: &AdmissibleDecisionContract,
    weighted: &WeightedScenarioReport,
    binding: &ScenarioClaimBinding,
    support: &AtomSupport,
) -> Result<Vec<IdentifiedUtility>, ClaimError> {
    let ranges = weighted.ranges.as_ref().ok_or(ClaimError::RangeUnavailable)?;
    from_ranges(contract, binding, ranges, support)
}

/// Interval of each action's utility from a scenario report. A weighted report
/// reads its weighted range; an unweighted one reads its envelope and refuses
/// while any scenario is unresolved, since an envelope says nothing about them.
///
/// # Errors
/// `unresolved_scenarios` for an unweighted report with a scenario that is not
/// identified, `range_unavailable` for a report with no identified scenario,
/// plus the refusals of [`envelope_identified_utilities`].
pub fn report_identified_utilities(
    contract: &AdmissibleDecisionContract,
    report: &ScenarioSetReport,
    binding: &ScenarioClaimBinding,
    support: &AtomSupport,
) -> Result<Vec<IdentifiedUtility>, ClaimError> {
    if let Some(weighted) = &report.weighted {
        return weighted_identified_utilities(contract, weighted, binding, support);
    }
    let unresolved = report.scenarios.iter().filter(|s| s.status != "identified").count();
    if unresolved > 0 {
        return Err(ClaimError::UnresolvedScenarios(unresolved));
    }
    let envelope = report.envelope.as_ref().ok_or(ClaimError::RangeUnavailable)?;
    envelope_identified_utilities(contract, envelope, binding, support)
}

/// Which endpoints of an `IdentifiedSetInterval` are read.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IntervalReading {
    /// The estimated identified set `[bound_lower, bound_upper]`.
    EstimatedBounds,
    /// Read supplied uncertainty endpoints for one shared scientific quantity.
    /// This consumer does not authenticate their source or calibration.
    CoverageInterval,
}

/// Interval of each action's utility from one identified-set interval per
/// input quantity.
///
/// # Errors
/// An interval over a truncated completion enumeration
/// (`unresolved_scenarios`), duplicate coordinates, uncertainty endpoints for
/// distinct input quantities without a joint coverage contract, an input with
/// no interval (`missing_scenario_utility`),
/// a contract with hard constraints, and any refusal of `utility_interval`.
pub fn interval_identified_utilities(
    contract: &AdmissibleDecisionContract,
    intervals: &[(ScientificQuantity, IdentifiedSetInterval)],
    reading: IntervalReading,
    support: &AtomSupport,
) -> Result<Vec<IdentifiedUtility>, ClaimError> {
    if reading == IntervalReading::CoverageInterval {
        let mut quantities = contract.contract.actions.iter().flat_map(|action| &action.inputs);
        if let Some(first) = quantities.next()
            && quantities.any(|quantity| first.require_same_coordinate(quantity).is_err())
        {
            return Err(ClaimError::UnsupportedClaimShape(
                "separate input intervals supply no joint coverage contract",
            ));
        }
    }
    for (index, (quantity, _)) in intervals.iter().enumerate() {
        if intervals[..index]
            .iter()
            .any(|(previous, _)| previous.require_same_coordinate(quantity).is_ok())
        {
            return Err(ClaimError::UnsupportedClaimShape("duplicate interval quantity"));
        }
    }
    let truncated = intervals.iter().filter(|(_, i)| i.truncated).count();
    if truncated > 0 {
        return Err(ClaimError::UnresolvedScenarios(truncated));
    }
    utilities_with(contract, support, |quantity| {
        let (_, interval) =
            intervals.iter().find(|(q, _)| q.require_same_coordinate(quantity).is_ok())?;
        Some(match reading {
            IntervalReading::EstimatedBounds => (interval.bound_lower, interval.bound_upper),
            IntervalReading::CoverageInterval => (interval.lower, interval.upper),
        })
    })
}

#[cfg(test)]
mod question_tests {
    use super::*;

    #[test]
    fn the_build_question_reads_every_input() {
        let base = build_question(ClaimKind::GraphDependent, Some("c1"), 2, Some(0.25));
        assert_eq!(base, build_question(ClaimKind::GraphDependent, Some("c1"), 2, Some(0.25)));
        assert_ne!(base, build_question(ClaimKind::FiniteScenarios, Some("c1"), 2, Some(0.25)));
        assert_ne!(base, build_question(ClaimKind::GraphDependent, Some("c2"), 2, Some(0.25)));
        assert_ne!(base, build_question(ClaimKind::GraphDependent, None, 2, Some(0.25)));
        assert_ne!(base, build_question(ClaimKind::GraphDependent, Some("c1"), 3, Some(0.25)));
        assert_ne!(base, build_question(ClaimKind::GraphDependent, Some("c1"), 2, Some(0.5)));
    }
}

#[cfg(test)]
mod digest_tests {
    use std::sync::Arc;

    use antecedent_core::Value;
    use antecedent_expr::ExactDistribution;

    use super::*;

    fn scenario(weight: Option<f64>, probabilities: [f64; 2]) -> ScenarioResult {
        let atoms: Vec<Arc<[Value]>> = vec![
            Arc::from(vec![Value::Float64(0.0)]),
            Arc::from(vec![Value::Label(Arc::from("tag"))]),
        ];
        ScenarioResult {
            name: Arc::from("s0"),
            weight,
            status: "identified",
            detail: None,
            distribution: Some(ExactDistribution {
                outcomes: Arc::from(vec![VariableId::from_raw(3)]),
                atoms: atoms.into(),
                probabilities: Arc::from(probabilities.to_vec()),
                support: Arc::from(Vec::new()),
            }),
        }
    }

    #[test]
    fn scenario_digest_migrates_v1_and_tracks_weight_and_probabilities() {
        let base = scenario(Some(0.5), [0.25, 0.75]);
        assert_eq!(
            scenario_digest(&base),
            "1eb5fbefa31876b8bcd427897b6137701f15206988edad5226730cae82f7edb0"
        );
        // The v1 identity omitted type and label contents; v2 intentionally migrates it.
        assert_ne!(
            scenario_digest(&base),
            "38435ffb163f7d369d46455dcb9d602891c606f600935287741e083dcf1efe98"
        );
        assert_ne!(scenario_digest(&scenario(None, [0.25, 0.75])), scenario_digest(&base));
        assert_ne!(scenario_digest(&scenario(Some(0.5), [0.75, 0.25])), scenario_digest(&base));
    }

    #[test]
    fn source_and_not_enumerated_digests_are_pinned_and_domain_separated() {
        let scenarios =
            [ScenarioDigest { id: "s0".into(), status: "identified".into(), digest: "d0".into() }];
        let source = source_identity("scenario_set", Some("cpdag"), "premises", "data", &scenarios);
        assert_eq!(source, "ff20502b94d199a74e8a473aecee3adc8de05d81f42d97d9d1fcd744783e5c57");
        assert_ne!(source, source_identity("scenario_set", None, "premises", "data", &scenarios));
        assert_eq!(
            not_enumerated_digest(3),
            "762397853b4cdf4b1cff8ad840ecbdfeb94a650e258e4292c7ca4bfb0a6d8f71"
        );
        assert_ne!(not_enumerated_digest(3), not_enumerated_digest(4));
    }

    #[test]
    fn fa7_scenario_law_rows_keep_atom_probability_associations() {
        let values = [
            vec![(0.0, 0.25), (1.0, 0.75)],
            vec![(1.0, 0.75), (0.0, 0.25)],
            vec![(0.0, 0.75), (1.0, 0.25)],
            vec![(0.0, 0.5), (0.0, 0.5)],
            vec![(0.0, 0.25)],
            vec![(0.0, 0.25), (0.0, 0.25)],
        ];
        let key = |rows: &[(f64, f64)]| {
            rows.iter().map(|&(v, p)| (v.to_bits(), p.to_bits())).collect::<Vec<_>>()
        };
        let digest = |rows: &[(f64, f64)]| {
            let mut item = scenario(Some(0.5), [0.25, 0.75]);
            let law = item.distribution.as_mut().unwrap();
            law.atoms = rows
                .iter()
                .map(|&(v, _)| Arc::<[Value]>::from(vec![Value::Float64(v)]))
                .collect::<Vec<_>>()
                .into();
            law.probabilities = rows.iter().map(|&(_, p)| p).collect::<Vec<_>>().into();
            scenario_digest(&item)
        };
        for a in &values {
            for b in &values {
                assert_eq!(key(a) == key(b), digest(a) == digest(b));
            }
        }
    }

    #[test]
    fn fa7_source_identity_keeps_scenario_records_and_upstream_roles() {
        let record = |id: &str, status: &str, digest: &str| ScenarioDigest {
            id: id.into(),
            status: status.into(),
            digest: digest.into(),
        };
        let cases = [
            vec![],
            vec![record("a", "identified", "d1")],
            vec![record("a", "identified", "d1"), record("b", "unidentified", "d2")],
            vec![record("b", "unidentified", "d2"), record("a", "identified", "d1")],
            vec![record("a", "identified", "d2"), record("b", "unidentified", "d1")],
            vec![record("a", "identified", "d1"), record("a", "identified", "d1")],
        ];
        let key = |rows: &[ScenarioDigest]| {
            rows.iter()
                .map(|s| (&s.id, &s.status, &s.digest))
                .map(|(a, b, c)| (a.clone(), b.clone(), c.clone()))
                .collect::<Vec<_>>()
        };
        let digest = |rows: &[ScenarioDigest]| {
            source_identity("scenario_set", Some("cpdag"), "premises", "data", rows)
        };
        for a in &cases {
            for b in &cases {
                assert_eq!(key(a) == key(b), digest(a) == digest(b));
            }
        }
        assert_ne!(
            digest(&cases[0]),
            source_identity("scenario_set", Some("cpdag"), "data", "premises", &[])
        );
        assert_ne!(
            digest(&cases[0]),
            source_identity("scenario_set", None, "premises", "data", &[])
        );
    }

    #[test]
    fn fa7_admitted_unbound_label_changes_retained_scenario_identity() {
        use antecedent_contract::QuantityRole;
        let quantity = ScientificQuantity {
            variable_id: "y".into(),
            variable_name: "y".into(),
            role: QuantityRole::Outcome,
            units: "units".into(),
            population_id: "target".into(),
            regime_id: "do(x=1)".into(),
            horizon: 0,
            functional_id: "outcome".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        };
        let binding = ScenarioClaimBinding::new(
            vec![OutcomeBinding { outcome: VariableId::from_raw(3), quantity }],
            "study",
            "provider",
            "contract",
            "premises",
            "data",
        );
        let make = |label: &str| {
            let mut item = scenario(Some(0.5), [0.25, 0.75]);
            let law = item.distribution.as_mut().unwrap();
            law.outcomes = Arc::from([VariableId::from_raw(3), VariableId::from_raw(4)]);
            law.atoms = vec![
                Arc::<[Value]>::from(vec![Value::Float64(0.0), Value::Label(Arc::from(label))]),
                Arc::<[Value]>::from(vec![Value::Float64(1.0), Value::Label(Arc::from("same"))]),
            ]
            .into();
            item
        };
        let left = make("a");
        let right = make("b");
        assert!(law_artifact(left.distribution.as_ref().unwrap(), &binding).is_ok());
        assert!(law_artifact(right.distribution.as_ref().unwrap(), &binding).is_ok());
        let entry = |item: &ScenarioResult| ScenarioDigest {
            id: item.name.to_string(),
            status: item.status.into(),
            digest: scenario_digest(item),
        };
        let retained = ClaimSource::new("transport_scenarios", None, &binding, vec![entry(&left)]);
        let changed = ClaimSource::new("transport_scenarios", None, &binding, vec![entry(&right)]);
        assert_ne!(retained.identity, changed.identity);
        assert!(changed.verify(&retained).is_err());
        let mut malformed = make("a");
        malformed.distribution.as_mut().unwrap().probabilities = Arc::from([0.25]);
        assert!(law_artifact(malformed.distribution.as_ref().unwrap(), &binding).is_err());
        assert_ne!(scenario_digest(&left), scenario_digest(&malformed));
    }
}

#[cfg(test)]
mod cpdag_standing_tests {
    use std::sync::Arc;

    use antecedent_contract::QuantityRole;
    use antecedent_core::ExecutionContext;
    use antecedent_estimate::cpdag_scenarios::CompletionReceiptEntry;

    use super::*;

    fn quantity() -> ScientificQuantity {
        ScientificQuantity {
            variable_id: "y".into(),
            variable_name: "y".into(),
            role: QuantityRole::Outcome,
            units: "1".into(),
            population_id: "pop".into(),
            regime_id: "observational".into(),
            horizon: 0,
            functional_id: "mean".into(),
            conditioning: Vec::new(),
            transform_id: "identity".into(),
        }
    }

    fn binding() -> ScenarioClaimBinding {
        ScenarioClaimBinding::new(
            vec![OutcomeBinding { outcome: VariableId::from_raw(1), quantity: quantity() }],
            "source",
            "provider",
            "contract",
            "premises",
            "data",
        )
    }

    fn report(
        not_enumerated: usize,
        completions: Vec<CompletionReceiptEntry>,
    ) -> CpdagScenarioReport {
        CpdagScenarioReport {
            cpdag_identity: Arc::from("cpdag-1"),
            completions,
            not_enumerated,
            report: None,
            identified: 0,
            unidentified: 0,
            unevaluated: not_enumerated,
            receipt: None,
        }
    }

    #[test]
    fn prepare_cpdag_claims_stays_graph_dependent_and_refuses_counts_as_probabilities() {
        let ctx = ExecutionContext::for_tests(0);
        let binding = binding();
        let empty = report(0, Vec::new());
        assert!(matches!(
            prepare_cpdag_claims(&empty, &binding, StructuralPolicy::Maximin, None, &ctx),
            Err(ClaimError::UnsupportedClaimShape(_))
        ));
        let shifted = report(
            0,
            vec![CompletionReceiptEntry {
                id: Arc::from("missing"),
                edges: Arc::from(Vec::new()),
                status: "identified",
                detail: None,
                evidence_identity: None,
            }],
        );
        assert!(matches!(
            prepare_cpdag_claims(&shifted, &binding, StructuralPolicy::Maximin, None, &ctx),
            Err(ClaimError::IdentityMismatch(_))
        ));
        let truncated = report(2, Vec::new());
        assert!(matches!(
            prepare_cpdag_claims(
                &truncated,
                &binding,
                StructuralPolicy::BayesOverStructures,
                None,
                &ctx
            ),
            Err(ClaimError::ProbabilitiesNotDeclared { completion_counts: true })
        ));
        let (claims, _) =
            prepare_cpdag_claims(&truncated, &binding, StructuralPolicy::Maximin, None, &ctx)
                .expect("an unevaluated remainder is a graph-dependent claim");
        assert_eq!(claims.adapted.kind, ClaimKind::GraphDependent);
        assert_ne!(claims.adapted.kind, ClaimKind::Point);
        assert_ne!(claims.adapted.kind, ClaimKind::WeightedGraphPosterior);
        assert!(!claims.declared_weights);
    }
}
