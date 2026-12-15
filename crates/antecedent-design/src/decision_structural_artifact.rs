//! Portable structural decision result artifact.
//!
//! The artifact stores a [`StructuralDecisionResult`] bound to the decision
//! contract's identity and, for every evaluated structure, the BLAKE3 digest of
//! its draws. It retains each atom's id, probability and status (evaluated,
//! unidentified, or unevaluated with its reason), the declared structural
//! policy, the per-action values across structures, the unidentified,
//! unevaluated and evaluated masses, and the verdict. It loads only under the
//! contract identity and atom digests the consumer retained independently of
//! the bytes. The identities it names (the contract's and, for every evaluated
//! atom, the per-structure contract's) are bound by a stored binding re-derived on
//! load, so a resealed edit of one is refused. It can be replayed: the structural
//! evaluation is recomputed and must reproduce the stored wire exactly, which
//! refuses an edited number or verdict.

use antecedent_core::CanonicalWriter;
use antecedent_io_core::convert::to_cbor;
use antecedent_io_core::error::IoError;
use serde::{Deserialize, Serialize};

use crate::decision_artifact::{refused, source_digest};
use crate::decision_contract::{DecisionContract, DecisionCriterion, StructuralPolicy};
use crate::decision_eval::{
    ActionOutcome, ConstraintExclusion, DecisionResult, SourceReceipt, Verdict,
};
use crate::decision_structural::{
    ActionStructure, AtomEvidence, AtomStatus, AtomSummary, StructuralAtom,
    StructuralDecisionResult, StructuralVerdict, evaluate_structural,
};

const RESULT_KIND: &str = "decision_structural_result_v1";
const BODY_SECTION: &str = "decision_structural_body";

/// One retained atom identity with the digest of its draws, when evaluated.
type AtomDigest = (String, Option<String>);

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum CriterionWire {
    PosteriorExpectedUtility,
    PosteriorExpectedLoss,
    ThresholdProbability { threshold: f64 },
    Quantile { p: f64 },
    MinimaxOverIdentifiedSet,
    MaximinOverStructures,
    Regret,
    ExpectedRegret,
}

impl From<DecisionCriterion> for CriterionWire {
    fn from(c: DecisionCriterion) -> Self {
        match c {
            DecisionCriterion::PosteriorExpectedUtility => Self::PosteriorExpectedUtility,
            DecisionCriterion::PosteriorExpectedLoss => Self::PosteriorExpectedLoss,
            DecisionCriterion::ThresholdProbability { threshold } => {
                Self::ThresholdProbability { threshold }
            }
            DecisionCriterion::Quantile { p } => Self::Quantile { p },
            DecisionCriterion::MinimaxOverIdentifiedSet => Self::MinimaxOverIdentifiedSet,
            DecisionCriterion::MaximinOverStructures => Self::MaximinOverStructures,
            DecisionCriterion::Regret => Self::Regret,
            DecisionCriterion::ExpectedRegret => Self::ExpectedRegret,
        }
    }
}

impl From<CriterionWire> for DecisionCriterion {
    fn from(c: CriterionWire) -> Self {
        match c {
            CriterionWire::PosteriorExpectedUtility => Self::PosteriorExpectedUtility,
            CriterionWire::PosteriorExpectedLoss => Self::PosteriorExpectedLoss,
            CriterionWire::ThresholdProbability { threshold } => {
                Self::ThresholdProbability { threshold }
            }
            CriterionWire::Quantile { p } => Self::Quantile { p },
            CriterionWire::MinimaxOverIdentifiedSet => Self::MinimaxOverIdentifiedSet,
            CriterionWire::MaximinOverStructures => Self::MaximinOverStructures,
            CriterionWire::Regret => Self::Regret,
            CriterionWire::ExpectedRegret => Self::ExpectedRegret,
        }
    }
}

fn policy_name(policy: StructuralPolicy) -> &'static str {
    match policy {
        StructuralPolicy::RequireInvariantBestAction => "require_invariant_best_action",
        StructuralPolicy::Maximin => "maximin",
        StructuralPolicy::BayesOverStructures => "bayes_over_structures",
        StructuralPolicy::ReportOnly => "report_only",
    }
}

fn policy_from(name: &str) -> Result<StructuralPolicy, IoError> {
    Ok(match name {
        "require_invariant_best_action" => StructuralPolicy::RequireInvariantBestAction,
        "maximin" => StructuralPolicy::Maximin,
        "bayes_over_structures" => StructuralPolicy::BayesOverStructures,
        "report_only" => StructuralPolicy::ReportOnly,
        _ => return Err(IoError::Convert(format!("unknown structural policy `{name}`"))),
    })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExclusionWire {
    constraint_id: String,
    probability: f64,
    required: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct OutcomeWire {
    id: String,
    admissible: bool,
    exclusions: Vec<ExclusionWire>,
    expected_utility: f64,
    value: f64,
    standard_error: Option<f64>,
    expected_regret: Option<f64>,
    max_regret: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum AtomVerdictWire {
    UniquelyOptimal(String),
    Indistinguishable(Vec<String>),
    NoAdmissibleAction,
}

/// The per-structure decision of an evaluated atom.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct InnerWire {
    contract_identity: String,
    criterion: CriterionWire,
    actions: Vec<OutcomeWire>,
    verdict: AtomVerdictWire,
    evpi: Option<f64>,
    n_draws: u64,
    effective_draws: f64,
    provider_id: String,
    snapshot_id: String,
    rng_id: String,
    causal_contract_id: String,
    assumptions: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum StatusWire {
    Evaluated(Box<InnerWire>),
    Unidentified,
    Unevaluated(String),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct AtomWire {
    id: String,
    probability: Option<f64>,
    status: StatusWire,
    source_digest: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ActionStructureWire {
    id: String,
    per_atom: Vec<Option<f64>>,
    range: Option<(f64, f64)>,
    weighted_value: Option<f64>,
    mass_where_best: Option<f64>,
    excluded_in: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum VerdictWire {
    InvariantBest(String),
    NoInvariantBest(Vec<(String, Vec<String>)>),
    WorstCaseChoice(String),
    Tied(Vec<String>),
    BayesChoice { action: String, evaluated_mass: f64 },
    ReportOnly,
    InsufficientScience(String),
    NoAdmissibleAction,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StructuralBody {
    version: u16,
    contract_identity: String,
    policy: String,
    atoms: Vec<AtomWire>,
    actions: Vec<ActionStructureWire>,
    unidentified_mass: Option<f64>,
    unevaluated_mass: Option<f64>,
    evaluated_mass: Option<f64>,
    verdict: VerdictWire,
    /// Binding of the contract identity to every evaluated atom's contract identity,
    /// written at serialization and re-derived on load.
    #[serde(default)]
    identities: String,
}

/// Digest binding the result's contract identity to each atom's id and, for an
/// evaluated atom, the identity of the contract it was evaluated under.
fn identity_binding(result: &StructuralDecisionResult) -> String {
    let mut out = CanonicalWriter::new("antecedent.decision_structural_result.identities");
    out.text(&result.contract_identity).word(result.atoms.len() as u64);
    for atom in &result.atoms {
        out.text(&atom.id);
        match &atom.status {
            AtomStatus::Evaluated(inner) => {
                out.presence(true).text(&inner.contract_identity);
            }
            AtomStatus::Unidentified | AtomStatus::Unevaluated(_) => {
                out.presence(false);
            }
        }
    }
    out.finish_hex()
}

fn inner_to_wire(result: &DecisionResult) -> InnerWire {
    InnerWire {
        contract_identity: result.contract_identity.clone(),
        criterion: result.criterion.into(),
        actions: result
            .actions
            .iter()
            .map(|a| OutcomeWire {
                id: a.id.clone(),
                admissible: a.admissible,
                exclusions: a
                    .exclusions
                    .iter()
                    .map(|e| ExclusionWire {
                        constraint_id: e.constraint_id.clone(),
                        probability: e.probability,
                        required: e.required,
                    })
                    .collect(),
                expected_utility: a.expected_utility,
                value: a.value,
                standard_error: a.standard_error,
                expected_regret: a.expected_regret,
                max_regret: a.max_regret,
            })
            .collect(),
        verdict: match &result.verdict {
            Verdict::UniquelyOptimal(id) => AtomVerdictWire::UniquelyOptimal(id.clone()),
            Verdict::Indistinguishable(ids) => AtomVerdictWire::Indistinguishable(ids.clone()),
            Verdict::NoAdmissibleAction => AtomVerdictWire::NoAdmissibleAction,
        },
        evpi: result.evpi,
        n_draws: u64::try_from(result.n_draws).unwrap_or(u64::MAX),
        effective_draws: result.effective_draws,
        provider_id: result.source.provider_id.clone(),
        snapshot_id: result.source.snapshot_id.clone(),
        rng_id: result.source.rng_id.clone(),
        causal_contract_id: result.source.causal_contract_id.clone(),
        assumptions: result.assumptions.clone(),
    }
}

fn inner_from_wire(wire: InnerWire) -> Result<DecisionResult, IoError> {
    let criterion = wire.criterion.into();
    let criterion_label = crate::decision_eval::criterion_label_of(criterion, &wire.assumptions);
    Ok(DecisionResult {
        method_provenance: None,
        measurement_unit: None,
        contract_identity: wire.contract_identity,
        criterion,
        criterion_label,
        actions: wire
            .actions
            .into_iter()
            .map(|a| ActionOutcome {
                id: a.id,
                admissible: a.admissible,
                exclusions: a
                    .exclusions
                    .into_iter()
                    .map(|e| ConstraintExclusion {
                        constraint_id: e.constraint_id,
                        probability: e.probability,
                        required: e.required,
                    })
                    .collect(),
                expected_utility: a.expected_utility,
                value: a.value,
                standard_error: a.standard_error,
                expected_regret: a.expected_regret,
                max_regret: a.max_regret,
            })
            .collect(),
        verdict: match wire.verdict {
            AtomVerdictWire::UniquelyOptimal(id) => Verdict::UniquelyOptimal(id),
            AtomVerdictWire::Indistinguishable(ids) => Verdict::Indistinguishable(ids),
            AtomVerdictWire::NoAdmissibleAction => Verdict::NoAdmissibleAction,
        },
        evpi: wire.evpi,
        n_draws: usize::try_from(wire.n_draws).map_err(|_| IoError::TooLarge)?,
        effective_draws: wire.effective_draws,
        source: SourceReceipt {
            provider_id: wire.provider_id,
            snapshot_id: wire.snapshot_id,
            rng_id: wire.rng_id,
            causal_contract_id: wire.causal_contract_id,
        },
        assumptions: wire.assumptions,
    })
}

fn atom_to_wire(summary: &AtomSummary, digest: Option<&String>) -> AtomWire {
    AtomWire {
        id: summary.id.clone(),
        probability: summary.probability,
        status: match &summary.status {
            AtomStatus::Evaluated(result) => StatusWire::Evaluated(Box::new(inner_to_wire(result))),
            AtomStatus::Unidentified => StatusWire::Unidentified,
            AtomStatus::Unevaluated(reason) => StatusWire::Unevaluated(reason.clone()),
        },
        source_digest: digest.cloned(),
    }
}

fn verdict_to_wire(verdict: &StructuralVerdict) -> VerdictWire {
    match verdict {
        StructuralVerdict::InvariantBest(id) => VerdictWire::InvariantBest(id.clone()),
        StructuralVerdict::NoInvariantBest(leaders) => {
            VerdictWire::NoInvariantBest(leaders.clone())
        }
        StructuralVerdict::WorstCaseChoice(id) => VerdictWire::WorstCaseChoice(id.clone()),
        StructuralVerdict::Tied(ids) => VerdictWire::Tied(ids.clone()),
        StructuralVerdict::BayesChoice { action, evaluated_mass } => {
            VerdictWire::BayesChoice { action: action.clone(), evaluated_mass: *evaluated_mass }
        }
        StructuralVerdict::ReportOnly => VerdictWire::ReportOnly,
        StructuralVerdict::InsufficientScience(reason) => {
            VerdictWire::InsufficientScience(reason.clone())
        }
        StructuralVerdict::NoAdmissibleAction => VerdictWire::NoAdmissibleAction,
    }
}

fn verdict_from_wire(verdict: VerdictWire) -> StructuralVerdict {
    match verdict {
        VerdictWire::InvariantBest(id) => StructuralVerdict::InvariantBest(id),
        VerdictWire::NoInvariantBest(leaders) => StructuralVerdict::NoInvariantBest(leaders),
        VerdictWire::WorstCaseChoice(id) => StructuralVerdict::WorstCaseChoice(id),
        VerdictWire::Tied(ids) => StructuralVerdict::Tied(ids),
        VerdictWire::BayesChoice { action, evaluated_mass } => {
            StructuralVerdict::BayesChoice { action, evaluated_mass }
        }
        VerdictWire::ReportOnly => StructuralVerdict::ReportOnly,
        VerdictWire::InsufficientScience(reason) => StructuralVerdict::InsufficientScience(reason),
        VerdictWire::NoAdmissibleAction => StructuralVerdict::NoAdmissibleAction,
    }
}

fn action_to_wire(action: &ActionStructure) -> ActionStructureWire {
    ActionStructureWire {
        id: action.id.clone(),
        per_atom: action.per_atom.clone(),
        range: action.range,
        weighted_value: action.weighted_value,
        mass_where_best: action.mass_where_best,
        excluded_in: action.excluded_in.clone(),
    }
}

fn action_from_wire(wire: ActionStructureWire) -> ActionStructure {
    ActionStructure {
        id: wire.id,
        per_atom: wire.per_atom,
        range: wire.range,
        weighted_value: wire.weighted_value,
        mass_where_best: wire.mass_where_best,
        excluded_in: wire.excluded_in,
    }
}

fn result_to_body(result: &StructuralDecisionResult, digests: &[AtomDigest]) -> StructuralBody {
    StructuralBody {
        version: 1,
        contract_identity: result.contract_identity.clone(),
        policy: policy_name(result.policy).to_owned(),
        atoms: result
            .atoms
            .iter()
            .enumerate()
            .map(|(k, s)| atom_to_wire(s, digests.get(k).and_then(|d| d.1.as_ref())))
            .collect(),
        actions: result.actions.iter().map(action_to_wire).collect(),
        unidentified_mass: result.unidentified_mass,
        unevaluated_mass: result.unevaluated_mass,
        evaluated_mass: result.evaluated_mass,
        verdict: verdict_to_wire(&result.verdict),
        identities: identity_binding(result),
    }
}

fn atoms_from_wire(atoms: Vec<AtomWire>) -> Result<(Vec<AtomSummary>, Vec<AtomDigest>), IoError> {
    let mut summaries = Vec::with_capacity(atoms.len());
    let mut digests = Vec::with_capacity(atoms.len());
    for atom in atoms {
        let status = match atom.status {
            StatusWire::Evaluated(inner) => {
                if atom.source_digest.is_none() {
                    return Err(refused("atom_digest", "an evaluated atom has no source digest"));
                }
                AtomStatus::Evaluated(Box::new(inner_from_wire(*inner)?))
            }
            StatusWire::Unidentified => AtomStatus::Unidentified,
            StatusWire::Unevaluated(reason) => AtomStatus::Unevaluated(reason),
        };
        digests.push((atom.id.clone(), atom.source_digest));
        summaries.push(AtomSummary { id: atom.id, probability: atom.probability, status });
    }
    Ok((summaries, digests))
}

fn body_to_result(
    body: StructuralBody,
) -> Result<(StructuralDecisionResult, Vec<AtomDigest>), IoError> {
    if body.version != 1 {
        return Err(IoError::UnsupportedVersion { version: u32::from(body.version) });
    }
    let (atoms, digests) = atoms_from_wire(body.atoms)?;
    let result = StructuralDecisionResult {
        contract_identity: body.contract_identity,
        policy: policy_from(&body.policy)?,
        atoms,
        actions: body.actions.into_iter().map(action_from_wire).collect(),
        unidentified_mass: body.unidentified_mass,
        unevaluated_mass: body.unevaluated_mass,
        evaluated_mass: body.evaluated_mass,
        verdict: verdict_from_wire(body.verdict),
    };
    Ok((result, digests))
}

fn encode(artifact_id: &str, body: &[u8]) -> Result<Vec<u8>, IoError> {
    crate::decision_artifact::encode_section(
        RESULT_KIND,
        BODY_SECTION,
        artifact_id,
        "decision_structural_result",
        body,
    )
}

fn decode(bytes: &[u8], max: usize) -> Result<StructuralBody, IoError> {
    crate::decision_artifact::decode_section_bounded(bytes, RESULT_KIND, BODY_SECTION, max)
}

/// Each atom's retained id and, for an evaluated atom, the digest of its draws.
fn digests_of(atoms: &[StructuralAtom]) -> Vec<AtomDigest> {
    atoms
        .iter()
        .map(|a| {
            let digest = match &a.evidence {
                AtomEvidence::Evaluated(source) => Some(source_digest(source)),
                AtomEvidence::Unidentified | AtomEvidence::Unevaluated(_) => None,
            };
            (a.id.clone(), digest)
        })
        .collect()
}

/// A structural decision result bound to its contract and atom evidence.
#[derive(Clone, Debug, PartialEq)]
pub struct StructuralResultArtifact {
    result: StructuralDecisionResult,
    atom_digests: Vec<AtomDigest>,
}

impl StructuralResultArtifact {
    /// Bind a result to the atoms it was computed from; the digest of each
    /// evaluated atom's draws is taken from its evidence.
    #[must_use]
    pub fn new(result: StructuralDecisionResult, atoms: &[StructuralAtom]) -> Self {
        Self { result, atom_digests: digests_of(atoms) }
    }

    /// The stored result.
    #[must_use]
    pub fn result(&self) -> &StructuralDecisionResult {
        &self.result
    }

    /// Atom ids with the digest of each evaluated atom's draws, in atom order.
    #[must_use]
    pub fn atom_digests(&self) -> &[(String, Option<String>)] {
        &self.atom_digests
    }

    /// Serialize through the checksummed container.
    ///
    /// # Errors
    /// An oversized payload or a blank artifact id refuses.
    pub fn to_bytes(&self, artifact_id: &str) -> Result<Vec<u8>, IoError> {
        let body = to_cbor(&result_to_body(&self.result, &self.atom_digests))?;
        encode(artifact_id, &body)
    }

    /// Load under the consumer's retained contract identity and atom digests.
    ///
    /// # Errors
    /// A corrupt or oversized artifact, one bound to a different contract,
    /// different atom ids or different atom draws, or one whose stored identity
    /// binding is missing or does not match the identities it names, refuses.
    pub fn from_bytes(
        bytes: &[u8],
        expected_contract_identity: &str,
        expected_atom_digests: &[(String, Option<String>)],
    ) -> Result<Self, IoError> {
        Self::from_bytes_bounded(
            bytes,
            expected_contract_identity,
            expected_atom_digests,
            crate::decision_artifact::MAX_DECISION_ARTIFACT_BYTES,
        )
    }

    /// [`Self::from_bytes`] admitting the sizes `ctx`'s memory limit allows instead of the
    /// untrusted-input default of
    /// [`MAX_DECISION_ARTIFACT_BYTES`](crate::decision_artifact::MAX_DECISION_ARTIFACT_BYTES).
    ///
    /// # Errors
    /// As [`Self::from_bytes`].
    pub fn from_bytes_within(
        bytes: &[u8],
        expected_contract_identity: &str,
        expected_atom_digests: &[(String, Option<String>)],
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, IoError> {
        Self::from_bytes_bounded(
            bytes,
            expected_contract_identity,
            expected_atom_digests,
            crate::decision_artifact::decision_read_limit(ctx),
        )
    }

    /// [`Self::from_bytes_within`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` before they are read.
    ///
    /// # Errors
    /// As [`Self::from_bytes_within`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn from_bytes_expecting_within(
        bytes: &[u8],
        expected_contract_identity: &str,
        expected_atom_digests: &[(String, Option<String>)],
        retained: &antecedent_io_core::RetainedArtifactIdentity,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, IoError> {
        antecedent_io_core::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes_within(bytes, expected_contract_identity, expected_atom_digests, ctx)
        })
    }

    fn from_bytes_bounded(
        bytes: &[u8],
        expected_contract_identity: &str,
        expected_atom_digests: &[(String, Option<String>)],
        max: usize,
    ) -> Result<Self, IoError> {
        let body = decode(bytes, max)?;
        if body.contract_identity != expected_contract_identity {
            return Err(refused(
                "contract_expected",
                "result was computed under a different decision contract",
            ));
        }
        let stored_binding = body.identities.clone();
        let (result, atom_digests) = body_to_result(body)?;
        if stored_binding.is_empty() {
            return Err(refused("identities_missing", "a structural result binds its identities"));
        }
        if stored_binding != identity_binding(&result) {
            return Err(refused(
                "identities_expected",
                "stored identity binding differs from the contract identities the result names",
            ));
        }
        if atom_digests.as_slice() != expected_atom_digests {
            return Err(refused(
                "atoms_expected",
                "result was computed from different structures or draws",
            ));
        }
        Ok(Self { result, atom_digests })
    }

    /// [`Self::from_bytes`], admitting only the artifact the consumer retained: the bytes bind
    /// to `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::from_bytes`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn from_bytes_expecting(
        bytes: &[u8],
        expected_contract_identity: &str,
        expected_atom_digests: &[(String, Option<String>)],
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<Self, IoError> {
        antecedent_io_core::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes(bytes, expected_contract_identity, expected_atom_digests)
        })
    }

    /// Recompute the structural evaluation from `contract` and `atoms` and
    /// require the stored result to match exactly.
    ///
    /// # Errors
    /// A different contract or atoms, a refused evaluation or any differing
    /// number or verdict refuses.
    pub fn replay(
        &self,
        contract: &DecisionContract,
        atoms: &[StructuralAtom],
    ) -> Result<(), IoError> {
        contract.identity().map_err(|e| IoError::Convert(format!("{e:?}")))?;
        if !contract.accepts_identity(&self.result.contract_identity) {
            return Err(refused("replay_contract", "contract differs from the stored result's"));
        }
        let digests = digests_of(atoms);
        if digests != self.atom_digests {
            return Err(refused("replay_atoms", "atoms differ from the stored result's"));
        }
        let recomputed = evaluate_structural(contract, atoms)
            .map_err(|e| refused("replay_evaluation", &format!("{e:?}")))?;
        let stored = to_cbor(&result_to_body(&self.result, &self.atom_digests))?;
        let fresh = to_cbor(&result_to_body(&recomputed, &digests))?;
        if stored != fresh {
            return Err(refused(
                "replay_mismatch",
                "recomputation does not reproduce the stored result",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod shared_decision_refusal_tests {
    use antecedent_io_core::error::IoError;

    use super::refused;

    #[test]
    fn structural_refusal_keeps_code_and_exact_message() {
        match refused("atom:\"id", "line\nbreak") {
            IoError::Refused { code, message } => {
                assert_eq!(code, "decision_contract_unsatisfied");
                assert_eq!(message, "decision_artifact.atom:\"id: line\nbreak");
            }
            other => panic!("unexpected error: {other}"),
        }
    }
}

#[cfg(test)]
mod retained_tests {
    use super::StructuralResultArtifact;
    use crate::retained_test_support::{other_artifact, refused_as_not_retained, same_outcome};
    use antecedent_io_core::RetainedArtifactIdentity;

    #[test]
    fn decision_structural_artifact_expecting_binds_the_retained_bytes() {
        let bytes = b"not an artifact".to_vec();
        let retained = RetainedArtifactIdentity::of_bytes(&bytes);
        let atoms: Vec<(String, Option<String>)> = Vec::new();
        same_outcome(
            &StructuralResultArtifact::from_bytes(&bytes, "contract", &atoms),
            &StructuralResultArtifact::from_bytes_expecting(&bytes, "contract", &atoms, &retained),
        );
        refused_as_not_retained(&StructuralResultArtifact::from_bytes_expecting(
            &bytes,
            "contract",
            &atoms,
            &other_artifact(),
        ));
    }

    #[test]
    fn decision_structural_artifact_expecting_binds_the_retained_bytes_with_a_context_refuses_other_bytes()
     {
        let bytes = b"not an artifact".to_vec();
        let _retained = RetainedArtifactIdentity::of_bytes(&bytes);
        let atoms: Vec<(String, Option<String>)> = Vec::new();
        let ctx = antecedent_core::ExecutionContext::production_default(0);
        refused_as_not_retained(&StructuralResultArtifact::from_bytes_expecting_within(
            &bytes,
            "contract",
            &atoms,
            &other_artifact(),
            &ctx,
        ));
    }
}

#[cfg(test)]
mod identity_collection_review {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn site_structural_atom_id_contract_and_status_associations() {
        let inner = |id: &str| DecisionResult {
            method_provenance: None,
            measurement_unit: None,
            contract_identity: id.into(),
            criterion: DecisionCriterion::PosteriorExpectedUtility,
            criterion_label: "mean".into(),
            actions: vec![],
            verdict: Verdict::NoAdmissibleAction,
            evpi: None,
            n_draws: 0,
            effective_draws: 0.0,
            source: SourceReceipt {
                provider_id: "p".into(),
                snapshot_id: "s".into(),
                rng_id: "r".into(),
                causal_contract_id: "c".into(),
            },
            assumptions: vec![],
        };
        let mut ids = BTreeSet::new();
        for order in 0..2 {
            for association in 0..2 {
                for status in 0..2 {
                    let mut atoms =
                        vec![
                            AtomSummary {
                                id: "a".into(),
                                probability: None,
                                status: AtomStatus::Evaluated(Box::new(inner(
                                    if association == 0 { "x" } else { "y" },
                                ))),
                            },
                            AtomSummary {
                                id: "b".into(),
                                probability: None,
                                status: if status == 0 {
                                    AtomStatus::Unidentified
                                } else {
                                    AtomStatus::Evaluated(Box::new(inner("x")))
                                },
                            },
                        ];
                    if order == 1 {
                        atoms.reverse();
                    }
                    let result = StructuralDecisionResult {
                        contract_identity: "base".into(),
                        policy: StructuralPolicy::ReportOnly,
                        atoms,
                        actions: vec![],
                        unidentified_mass: None,
                        unevaluated_mass: None,
                        evaluated_mass: None,
                        verdict: StructuralVerdict::ReportOnly,
                    };
                    assert!(ids.insert(identity_binding(&result)));
                }
            }
        }
        assert_eq!(ids.len(), 8);
    }
}
