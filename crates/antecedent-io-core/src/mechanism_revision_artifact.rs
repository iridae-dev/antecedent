//! Replayable artifact for a revised mechanism: its lineage, the evidence behind it, and
//! either a stacked composition or a partial pooling.
//!
//! Format version 1, kind `mechanism_revision_v1`. The artifact keeps every premise the
//! revised answer depends on:
//!
//! * the lineage: every mechanism version with its declaration (reusing the quantity
//!   wire), parents, operation and standing, rebuilt through
//!   [`MechanismLineage::from_versions`] so that each version identity is recomputed;
//! * the evidence memberships: role, ledger source identities and declared reuse;
//! * one payload, either
//!   * a **stacked composition**: the candidate compositions (each an embedded
//!     [`MechanismCompositionPremisesWire`]), the held-out log-density matrix, the
//!     stacking options, the point weights, the bootstrap seed and replicate weights, the
//!     query and the stored result; or
//!   * a **partial pooling**: the parent and specialization mechanism numbers with their
//!     reported uncertainty (and finite row counts), the exchangeability declaration and
//!     the pooling admission identity, the `tau^2` treatment, the continuity handling,
//!     and the stored pooled mechanisms with their per-term summaries.
//!
//! A consumer trusts none of it. It recomputes the identity over the lineage, the
//! memberships, the premises and the query (the stored result is excluded), rebuilds the
//! lineage, then replays: for a stack it fits the weights and the bootstrap replicates
//! again from the stored log densities and seed and requires bit-identical weights, then
//! evaluates the query and requires the identical result bits; for a pooling it pools the
//! stored units again and requires bit-identical pooled mechanisms and summaries.
//!
//! What replay protects against: corruption, edits that are not resealed, and resealed
//! edits that change the answer. What it does not protect against: a producer that seals
//! wrong but coherent premises (the consumer replays what it is given), evidence
//! independence (the ledger is not part of the artifact: the stored memberships and the
//! stored admission identity name sources, they do not re-run the ledger), or a bug shared
//! by producer and consumer (the same model code recomputes the result).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;

use antecedent_contract::evidence_ledger::SourceId;
use antecedent_contract::mechanism_revision::{
    EvidenceMembership, EvidenceRole, JointBetweenKind, JointPoolingAdmission,
    JointPoolingCoordinate, MECHANISM_REVISION_STAGE, MechanismLineage, MechanismRevisionRefusal,
    MechanismVersion, MechanismVersionId, PoolingAdmission, RevisionContext, RevisionOperation,
    VersionStatus,
};
use antecedent_contract::{
    ExternalRefusal, LatentCauseDeclaration, MechanismDeclaration, MechanismOriginKind,
    ScientificQuantity,
};
use antecedent_core::reason_details::mechanism_revision as detail;
use antecedent_core::{ExecutionContext, IdentityDomain};
use antecedent_model::compose::joint_pooling::{
    DiagonalEstimator, JointBetween, JointPooled, JointUnit, pool_joint,
};
use antecedent_model::compose::pooling::{
    ContinuityHandling, Exchangeability as ModelExchangeability, FiniteUnit, LinearGaussianUnit,
    PooledMechanism, PooledMechanisms, PoolingOptions, PoolingTarget, PoolingUnit, TauTreatment,
    pool_mechanism_parameters,
};
use antecedent_model::compose::stacked::{
    Candidate, CandidateDependence, StackedError, StackedFinite, StackedLinearGaussian,
    StackedWeights,
};
use antecedent_model::compose::{
    ComposedFinite, ComposedLinearGaussian, ComposedModelSpec, CompositionError, ContrastArm,
    MAX_LEVELS_PER_VARIABLE, MeanContrast, MechanismForm, MechanismUncertainty, TabularRow,
    max_finite_states,
};
use antecedent_stats::stacking::{
    StackingBootstrap, StackingError, StackingFit, StackingInput, StackingOptions,
    bootstrap_stacking_weights, stacking_weights,
};
use antecedent_stats::synthesis::TauPrior;
use serde::{Deserialize, Serialize};

use crate::IoError;
use crate::mechanism_composition_artifact::{
    MechanismCompositionArtifactError, MechanismCompositionPremisesWire, TabularRowWire, TermWire,
    UncertaintyWire, meaning_from, meaning_tag, refusals_for_findings, term_from_wire,
    term_to_wire,
};
use crate::quantity_wire::ScientificQuantityWire;

/// The artifact format this reader writes and accepts.
pub const MECHANISM_REVISION_ARTIFACT_VERSION: u32 = 1;
/// The feature marker (and artifact kind) of the accepted format.
pub const MECHANISM_REVISION_ARTIFACT_FEATURE: &str = "mechanism_revision_v1";

const FAMILY_LINEAR_GAUSSIAN: &str = "linear_gaussian";
const FAMILY_FINITE: &str = "finite";

/// Why a mechanism-revision artifact was refused.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum MechanismRevisionArtifactError {
    /// The bytes do not decode as this format.
    #[error("mechanism-revision artifact does not decode: {0}")]
    Decode(String),
    /// The feature marker is not this format's.
    #[error("unsupported semantics: {0}")]
    UnsupportedSemantics(&'static str),
    /// Another format version, refused before the payload is interpreted.
    #[error("unsupported artifact version {version}")]
    UnsupportedVersion {
        /// The stored version.
        version: u32,
    },
    /// A stored shape is inconsistent with its buffers or with the structural bounds of the
    /// composition format. Collection sizes carry no count cap: they are data of the artifact.
    #[error("consumer limit exceeded: {0}")]
    LimitsExceeded(&'static str),
    /// The identity does not match the stored lineage, memberships, premises and query,
    /// or the caller's expected identity.
    #[error("premises digest mismatch")]
    PremisesMismatch,
    /// The artifact could not be encoded.
    #[error("mechanism-revision artifact does not encode: {0}")]
    Encode(String),
    /// A stored field is not a well formed declaration.
    #[error("malformed premises: {0}")]
    Malformed(String),
    /// The stored lineage or memberships break a rule of the revision lifecycle.
    #[error("lineage or memberships refused: {} refusal(s)", .refusals.len())]
    Refused {
        /// Every defect, as structured refusals.
        refusals: Vec<ExternalRefusal>,
    },
    /// A stored candidate composition is not coherent.
    #[error("candidate mechanisms do not compose: {} refusal(s)", .refusals.len())]
    Incoherent {
        /// Every defect, as structured refusals.
        refusals: Vec<ExternalRefusal>,
    },
    /// The stacking weights or replicate weights fitted again are not the stored ones.
    #[error("stacking weights do not replay")]
    WeightsMismatch,
    /// The pooled mechanisms computed again are not the stored ones, or the stored
    /// admission identity does not match its parts.
    #[error("pooling does not replay")]
    PoolingMismatch,
    /// The replayed query result differs from the stored one.
    #[error("result does not replay")]
    ResultMismatch,
    /// The fit, pooling or query itself failed.
    #[error("replay failed: {0}")]
    Replay(String),
    /// The quoted replay does not fit the execution, or the execution was cancelled. Nothing
    /// was allocated for it.
    #[error("{summary}")]
    Search {
        /// Stop code (`search.operations`, `search.depth`, `search.memory`, `search.cancelled`).
        stop: &'static str,
        /// Receipt summary.
        summary: String,
    },
}

impl From<IoError> for MechanismRevisionArtifactError {
    fn from(error: IoError) -> Self {
        Self::Decode(error.to_string())
    }
}

impl MechanismRevisionArtifactError {
    /// The structured refusals of this error, each with a registered code and a
    /// `mechanism_revision.*` detail.
    #[must_use]
    pub fn refusals(&self) -> Vec<ExternalRefusal> {
        let single =
            |code: &'static str, slot: &'static str, subject: &str, remedy: &'static str| {
                vec![
                    ExternalRefusal::new(code, MECHANISM_REVISION_STAGE, slot)
                        .with_offending(subject.to_owned())
                        .with_remedy(remedy),
                ]
            };
        let binding = antecedent_core::reason_code!("external_binding_mismatch");
        match self {
            Self::Refused { refusals } | Self::Incoherent { refusals } => refusals.clone(),
            Self::PremisesMismatch => single(
                binding,
                detail::ARTIFACT_PREMISES_MISMATCH,
                "premises_digest",
                "re-export the artifact from its producer",
            ),
            Self::WeightsMismatch => single(
                binding,
                detail::ARTIFACT_WEIGHTS_MISMATCH,
                "stacking_weights",
                "re-export the artifact from its producer",
            ),
            Self::PoolingMismatch => single(
                binding,
                detail::ARTIFACT_POOLING_MISMATCH,
                "pooling",
                "re-export the artifact from its producer",
            ),
            Self::ResultMismatch => single(
                binding,
                detail::ARTIFACT_RESULT_MISMATCH,
                "result",
                "re-export the artifact from its producer",
            ),
            Self::Decode(m) | Self::Encode(m) | Self::Malformed(m) | Self::Replay(m) => single(
                antecedent_core::reason_code!("invalid_argument"),
                detail::ARTIFACT_UNREPLAYABLE,
                m,
                "supply a well formed artifact of the supported version",
            ),
            Self::UnsupportedSemantics(m) | Self::LimitsExceeded(m) => single(
                antecedent_core::reason_code!("invalid_argument"),
                detail::ARTIFACT_UNREPLAYABLE,
                m,
                "supply a well formed artifact of the supported version",
            ),
            Self::Search { stop, summary } => {
                if *stop == antecedent_core::SearchStop::Cancelled.code() {
                    single(
                        antecedent_core::reason_code!("cancelled_no_claim"),
                        detail::CANCELLED,
                        summary,
                        "rerun the consumption to completion",
                    )
                } else {
                    single(
                        antecedent_core::reason_code!("execution_resource_limit"),
                        stop,
                        summary,
                        "raise the execution's memory limit or supply a smaller artifact",
                    )
                }
            }
            Self::UnsupportedVersion { version } => single(
                antecedent_core::reason_code!("invalid_argument"),
                detail::ARTIFACT_UNREPLAYABLE,
                &version.to_string(),
                "supply a well formed artifact of the supported version",
            ),
        }
    }
}

type Failure = MechanismRevisionArtifactError;

fn malformed(message: impl Into<String>) -> Failure {
    Failure::Malformed(message.into())
}

fn bits_of(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn floats_of(bits: &[u64]) -> Vec<f64> {
    bits.iter().map(|b| f64::from_bits(*b)).collect()
}

fn composition_failure(error: CompositionError) -> Failure {
    match error {
        CompositionError::Incoherent { findings } => {
            Failure::Incoherent { refusals: refusals_for_findings(&findings) }
        }
        other => Failure::Replay(other.to_string()),
    }
}

fn stacking_failure(error: StackingError) -> Failure {
    match error {
        StackingError::Search { stop, summary, .. } => Failure::Search { stop, summary },
        StackingError::Cancelled => Failure::Search {
            stop: antecedent_core::SearchStop::Cancelled.code(),
            summary: error.to_string(),
        },
        other => Failure::Replay(other.to_string()),
    }
}

fn stacked_failure(error: StackedError) -> Failure {
    match error {
        StackedError::Composition(c) => composition_failure(c),
        StackedError::Stacking(s) => stacking_failure(s),
        other => Failure::Replay(other.to_string()),
    }
}

fn premises_failure(error: MechanismCompositionArtifactError) -> Failure {
    match error {
        MechanismCompositionArtifactError::Incoherent { refusals } => {
            Failure::Incoherent { refusals }
        }
        other => Failure::Malformed(other.to_string()),
    }
}

// ------------------------------------------------------------------- lineage

/// A quantity-bearing declaration of one mechanism version on the wire.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MechanismDeclarationWire {
    /// The quantity the mechanism produces.
    pub output: ScientificQuantityWire,
    /// The quantities it consumes.
    pub parents: Vec<ScientificQuantityWire>,
    /// Variables the fit conditioned on.
    pub conditioning_variable_ids: Vec<String>,
    /// `fitted`, `external_binding` or `declared`.
    pub origin: String,
    /// Owning fit or binding.
    pub artifact_id: String,
    /// Evidence identity.
    pub evidence_id: String,
    /// Declared shared latent causes: `(latent, variables sharing it)`.
    pub latent_causes: Vec<(String, Vec<String>)>,
}

/// A revision context on the wire.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RevisionContextWire {
    /// Population identity.
    pub population_id: String,
    /// Regime identity.
    pub regime_id: String,
}

/// The operation that created a version, on the wire.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum RevisionOperationWire {
    /// A first version.
    Introduce,
    /// A new fit of a live version.
    Refit,
    /// A version for another context.
    Specialize {
        /// The context the specialization is for.
        context: RevisionContextWire,
    },
    /// A second live version of one slot.
    AddAlternative,
    /// One version replacing several.
    Merge {
        /// Hex identities of the merged versions.
        parents: Vec<String>,
    },
    /// A version replaced by another.
    Supersede {
        /// Hex identity of the replacement.
        by: String,
    },
    /// A retired version.
    Retire,
}

/// Where a version stands, on the wire.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum VersionStatusWire {
    /// Available.
    Live,
    /// Replaced by a successor.
    Superseded {
        /// Hex identity of the successor.
        by: String,
    },
    /// Retired.
    Retired,
}

/// One mechanism version on the wire.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MechanismVersionWire {
    /// Hex identity; recomputed on decode and refused when it differs.
    pub id: String,
    /// The mechanism's declaration.
    pub declaration: MechanismDeclarationWire,
    /// Hex identities of the versions it descends from.
    pub parents: Vec<String>,
    /// The creating operation.
    pub operation: RevisionOperationWire,
    /// Its standing.
    pub status: VersionStatusWire,
}

fn origin_tag(origin: MechanismOriginKind) -> &'static str {
    match origin {
        MechanismOriginKind::Fitted => "fitted",
        MechanismOriginKind::ExternalBinding => "external_binding",
        MechanismOriginKind::Declared => "declared",
    }
}

fn origin_of(tag: &str) -> Result<MechanismOriginKind, Failure> {
    match tag {
        "fitted" => Ok(MechanismOriginKind::Fitted),
        "external_binding" => Ok(MechanismOriginKind::ExternalBinding),
        "declared" => Ok(MechanismOriginKind::Declared),
        _ => Err(malformed("mechanism origin")),
    }
}

fn declaration_to_wire(d: &MechanismDeclaration) -> MechanismDeclarationWire {
    MechanismDeclarationWire {
        output: ScientificQuantityWire::from(&d.output),
        parents: d.parents.iter().map(ScientificQuantityWire::from).collect(),
        conditioning_variable_ids: d.conditioning_variable_ids.clone(),
        origin: origin_tag(d.origin).to_owned(),
        artifact_id: d.artifact_id.clone(),
        evidence_id: d.evidence_id.clone(),
        latent_causes: d
            .latent_causes
            .iter()
            .map(|l| (l.latent_id.clone(), l.shared_with_variable_ids.clone()))
            .collect(),
    }
}

fn quantity_of(w: &ScientificQuantityWire) -> Result<ScientificQuantity, Failure> {
    ScientificQuantity::try_from(w.clone()).map_err(|e| malformed(format!("quantity: {e}")))
}

fn declaration_of(w: &MechanismDeclarationWire) -> Result<MechanismDeclaration, Failure> {
    Ok(MechanismDeclaration {
        output: quantity_of(&w.output)?,
        parents: w.parents.iter().map(quantity_of).collect::<Result<_, _>>()?,
        conditioning_variable_ids: w.conditioning_variable_ids.clone(),
        origin: origin_of(&w.origin)?,
        artifact_id: w.artifact_id.clone(),
        evidence_id: w.evidence_id.clone(),
        latent_causes: w
            .latent_causes
            .iter()
            .map(|(latent, peers)| LatentCauseDeclaration {
                latent_id: latent.clone(),
                shared_with_variable_ids: peers.clone(),
            })
            .collect(),
    })
}

fn version_id_of(hex: &str) -> Result<MechanismVersionId, Failure> {
    MechanismVersionId::from_hex(hex)
        .ok_or_else(|| malformed("version identity is not 64 hex digits"))
}

fn ids_of(hexes: &[String]) -> Result<Vec<MechanismVersionId>, Failure> {
    hexes.iter().map(|h| version_id_of(h)).collect()
}

fn operation_to_wire(op: &RevisionOperation) -> Result<RevisionOperationWire, Failure> {
    Ok(match op {
        RevisionOperation::Introduce => RevisionOperationWire::Introduce,
        RevisionOperation::Refit => RevisionOperationWire::Refit,
        RevisionOperation::Specialize { context } => RevisionOperationWire::Specialize {
            context: RevisionContextWire {
                population_id: context.population_id.clone(),
                regime_id: context.regime_id.clone(),
            },
        },
        RevisionOperation::AddAlternative => RevisionOperationWire::AddAlternative,
        RevisionOperation::Merge { parents } => RevisionOperationWire::Merge {
            parents: parents.iter().map(MechanismVersionId::to_hex).collect(),
        },
        RevisionOperation::Supersede { by } => RevisionOperationWire::Supersede { by: by.to_hex() },
        RevisionOperation::Retire => RevisionOperationWire::Retire,
        _ => return Err(malformed("revision operation has no wire form")),
    })
}

fn operation_of(w: &RevisionOperationWire) -> Result<RevisionOperation, Failure> {
    Ok(match w {
        RevisionOperationWire::Introduce => RevisionOperation::Introduce,
        RevisionOperationWire::Refit => RevisionOperation::Refit,
        RevisionOperationWire::Specialize { context } => RevisionOperation::Specialize {
            context: RevisionContext {
                population_id: context.population_id.clone(),
                regime_id: context.regime_id.clone(),
            },
        },
        RevisionOperationWire::AddAlternative => RevisionOperation::AddAlternative,
        RevisionOperationWire::Merge { parents } => {
            RevisionOperation::Merge { parents: ids_of(parents)? }
        }
        RevisionOperationWire::Supersede { by } => {
            RevisionOperation::Supersede { by: version_id_of(by)? }
        }
        RevisionOperationWire::Retire => RevisionOperation::Retire,
    })
}

fn status_to_wire(status: &VersionStatus) -> Result<VersionStatusWire, Failure> {
    Ok(match status {
        VersionStatus::Live => VersionStatusWire::Live,
        VersionStatus::Superseded { by } => VersionStatusWire::Superseded { by: by.to_hex() },
        VersionStatus::Retired => VersionStatusWire::Retired,
        _ => return Err(malformed("version status has no wire form")),
    })
}

fn status_of(w: &VersionStatusWire) -> Result<VersionStatus, Failure> {
    Ok(match w {
        VersionStatusWire::Live => VersionStatus::Live,
        VersionStatusWire::Superseded { by } => {
            VersionStatus::Superseded { by: version_id_of(by)? }
        }
        VersionStatusWire::Retired => VersionStatus::Retired,
    })
}

fn lineage_to_wire(lineage: &MechanismLineage) -> Result<Vec<MechanismVersionWire>, Failure> {
    lineage
        .versions()
        .map(|v| {
            Ok(MechanismVersionWire {
                id: v.id.to_hex(),
                declaration: declaration_to_wire(&v.declaration),
                parents: v.parents.iter().map(MechanismVersionId::to_hex).collect(),
                operation: operation_to_wire(&v.operation)?,
                status: status_to_wire(&v.status)?,
            })
        })
        .collect()
}

/// Rebuild the lineage from its wire form, recomputing every version identity.
fn lineage_of(wire: &[MechanismVersionWire]) -> Result<MechanismLineage, Failure> {
    let versions = wire
        .iter()
        .map(|v| {
            Ok(MechanismVersion {
                id: version_id_of(&v.id)?,
                declaration: declaration_of(&v.declaration)?,
                parents: ids_of(&v.parents)?,
                operation: operation_of(&v.operation)?,
                status: status_of(&v.status)?,
            })
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    let lineage =
        MechanismLineage::from_versions(versions).map_err(|refusals| Failure::Refused {
            refusals: refusals.iter().map(MechanismRevisionRefusal::to_external).collect(),
        })?;
    // One wire form per lineage: listing order and parent order are canonical.
    if lineage_to_wire(&lineage)? != wire {
        return Err(malformed("lineage is not in canonical form"));
    }
    Ok(lineage)
}

// --------------------------------------------------------------- memberships

/// The ledger sources behind one evidence role, on the wire.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvidenceMembershipWire {
    /// `proposal`, `fit`, `selection` or `validation`.
    pub role: String,
    /// Hex identities of the ledger sources, sorted.
    pub sources: Vec<String>,
    /// Whether the revision declares reuse of observations of another role.
    pub declared_reuse: bool,
}

fn role_of(tag: &str) -> Result<EvidenceRole, Failure> {
    match tag {
        "proposal" => Ok(EvidenceRole::Proposal),
        "fit" => Ok(EvidenceRole::Fit),
        "selection" => Ok(EvidenceRole::Selection),
        "validation" => Ok(EvidenceRole::Validation),
        _ => Err(malformed("evidence role")),
    }
}

fn memberships_to_wire(memberships: &[EvidenceMembership]) -> Vec<EvidenceMembershipWire> {
    // Ordered by the whole written membership (role, then sources, then reuse), so a role
    // listed twice cannot be ordered by its position.
    let written: Vec<(EvidenceRole, Vec<String>, bool)> = memberships
        .iter()
        .map(|m| {
            let sources = antecedent_core::canonical_order::set(m.sources.clone());
            (m.role, sources.iter().map(SourceId::to_hex).collect(), m.declared_reuse)
        })
        .collect();
    antecedent_core::canonical_order::multiset(written)
        .into_iter()
        .map(|(role, sources, declared_reuse)| EvidenceMembershipWire {
            role: role.as_str().to_owned(),
            sources,
            declared_reuse,
        })
        .collect()
}

fn membership_refusal(slot: &'static str, subject: &str, remedy: &'static str) -> ExternalRefusal {
    ExternalRefusal::new(
        antecedent_core::reason_code!("invalid_argument"),
        MECHANISM_REVISION_STAGE,
        slot,
    )
    .with_offending(subject.to_owned())
    .with_remedy(remedy)
}

fn memberships_of(wire: &[EvidenceMembershipWire]) -> Result<Vec<EvidenceMembership>, Failure> {
    let mut refusals = Vec::new();
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(wire.len());
    for w in wire {
        let role = role_of(&w.role)?;
        if !seen.insert(role) {
            refusals.push(membership_refusal(
                detail::MEMBERSHIP_ROLE_REPEATED,
                &w.role,
                "list each role once with all its sources",
            ));
        }
        if w.sources.is_empty() {
            refusals.push(membership_refusal(
                detail::MEMBERSHIP_SOURCES_EMPTY,
                &w.role,
                "name the ledger sources that served the role",
            ));
        }
        let sources = w
            .sources
            .iter()
            .map(|s| SourceId::from_hex(s).ok_or_else(|| malformed("source identity is not hex")))
            .collect::<Result<Vec<_>, _>>()?;
        out.push(EvidenceMembership { role, sources, declared_reuse: w.declared_reuse });
    }
    if !refusals.is_empty() {
        return Err(Failure::Refused { refusals });
    }
    if memberships_to_wire(&out) != wire {
        return Err(malformed("memberships are not in canonical form"));
    }
    Ok(out)
}

fn require_validation(memberships: &[EvidenceMembership]) -> Result<(), Failure> {
    if memberships.iter().any(|m| m.role == EvidenceRole::Validation && !m.sources.is_empty()) {
        Ok(())
    } else {
        Err(Failure::Refused {
            refusals: vec![membership_refusal(
                detail::MEMBERSHIP_VALIDATION_MISSING,
                "validation",
                "retain validation evidence disjoint from fit and selection and declare it",
            )],
        })
    }
}

// ----------------------------------------------------------- stacked payload

/// One candidate of a stack on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StackedCandidateWire {
    /// The candidate's label, unique in the stack.
    pub label: String,
    /// Hex identity of the lineage version the candidate realizes, when it has one.
    pub version: Option<String>,
    /// The candidate composition, as a mechanism-composition premises wire.
    pub premises: MechanismCompositionPremisesWire,
}

/// Stacking optimizer controls on the wire.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StackingOptionsWire {
    /// Bits of the objective tolerance.
    pub tolerance_bits: u64,
    /// Iteration cap.
    pub max_iterations: u64,
}

/// A candidate to stack when building [`StackedPremisesWire::fit`].
#[derive(Clone, Debug)]
pub struct StackedCandidateInput<'a> {
    /// The candidate's label.
    pub label: String,
    /// The lineage version it realizes, when it has one.
    pub version: Option<MechanismVersionId>,
    /// Its composition.
    pub spec: &'a ComposedModelSpec,
}

/// Everything a stacked answer is derived from, except the question.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StackedPremisesWire {
    /// `linear_gaussian` or `finite`.
    pub family: String,
    /// The candidates, in column order of the density matrix.
    pub candidates: Vec<StackedCandidateWire>,
    /// Validation units (rows of the matrix).
    pub units: u64,
    /// Row-major `units x candidates` held-out log densities, as IEEE bit patterns.
    pub log_density_bits: Vec<u64>,
    /// Optimizer controls.
    pub stacking: StackingOptionsWire,
    /// Point weights, one per candidate, as bit patterns.
    pub weight_bits: Vec<u64>,
    /// Bayesian-bootstrap replicates (zero for none).
    pub replicates: u64,
    /// Bootstrap seed.
    pub seed: u64,
    /// Row-major `replicates x candidates` replicate weights, as bit patterns.
    pub replicate_weight_bits: Vec<u64>,
}

fn compute_fit(
    input: &StackingInput,
    options: &StackingOptions,
    replicates: usize,
    seed: u64,
    ctx: &ExecutionContext,
) -> Result<(StackingFit, Option<StackingBootstrap>), Failure> {
    let fit = stacking_weights(input, options, ctx).map_err(stacking_failure)?;
    let bootstrap = if replicates == 0 {
        None
    } else {
        Some(
            bootstrap_stacking_weights(input, replicates, seed, options, ctx)
                .map_err(stacking_failure)?,
        )
    };
    Ok((fit, bootstrap))
}

fn to_usize(value: u64, what: &'static str) -> Result<usize, Failure> {
    usize::try_from(value).map_err(|_| Failure::LimitsExceeded(what))
}

impl StackedPremisesWire {
    /// Fit the stacking weights (and their bootstrap) from `input` and keep every
    /// premise: the compositions, the density matrix, the options, the seed and the
    /// fitted weights.
    ///
    /// # Errors
    /// A family other than the two, a density matrix over another number of
    /// candidates, a malformed shape, a fit the execution's memory cannot admit, or a failed
    /// fit.
    pub fn fit(
        family: &str,
        candidates: &[StackedCandidateInput<'_>],
        input: &StackingInput,
        options: StackingOptions,
        replicates: usize,
        seed: u64,
        ctx: &ExecutionContext,
    ) -> Result<Self, MechanismRevisionArtifactError> {
        if family != FAMILY_LINEAR_GAUSSIAN && family != FAMILY_FINITE {
            return Err(malformed("stack family"));
        }
        if input.candidates() != candidates.len() {
            return Err(malformed("density matrix and candidates disagree"));
        }
        let units = input.units();
        let mut log_density = Vec::with_capacity(units * input.candidates());
        for unit in 0..units {
            for candidate in 0..input.candidates() {
                log_density.push(
                    input
                        .log_density(unit, candidate)
                        .ok_or_else(|| malformed("density matrix cell"))?
                        .to_bits(),
                );
            }
        }
        let (fit, bootstrap) = compute_fit(input, &options, replicates, seed, ctx)?;
        let wire = Self {
            family: family.to_owned(),
            candidates: candidates
                .iter()
                .map(|c| StackedCandidateWire {
                    label: c.label.clone(),
                    version: c.version.map(|v| v.to_hex()),
                    premises: MechanismCompositionPremisesWire::from_spec(c.spec),
                })
                .collect(),
            units: units as u64,
            log_density_bits: log_density,
            stacking: StackingOptionsWire {
                tolerance_bits: options.tolerance().to_bits(),
                max_iterations: options.max_iterations() as u64,
            },
            weight_bits: bits_of(fit.weights()),
            replicates: replicates as u64,
            seed,
            replicate_weight_bits: bootstrap
                .as_ref()
                .map_or_else(Vec::new, |b| bits_of(b.weights_matrix())),
        };
        wire.bounds()?;
        Ok(wire)
    }

    /// Check the stored shapes against the consumer bounds before anything is allocated
    /// from them; returns `(units, candidates)`.
    fn bounds(&self) -> Result<(usize, usize), Failure> {
        let k = self.candidates.len();
        if k < 2 {
            return Err(Failure::LimitsExceeded("candidates"));
        }
        for c in &self.candidates {
            let m = c.premises.mechanisms.len();
            if m == 0 {
                return Err(Failure::LimitsExceeded("mechanisms"));
            }
            // At most `m * m` distinct edges exist; the composition work limit bounds `m`.
            if c.premises.edges.len() > m.saturating_mul(m) {
                return Err(Failure::LimitsExceeded("edges"));
            }
        }
        let n = to_usize(self.units, "units")?;
        let cells = n.checked_mul(k).ok_or(Failure::LimitsExceeded("density cells"))?;
        if n == 0 || self.log_density_bits.len() != cells {
            return Err(Failure::LimitsExceeded("density cells"));
        }
        let replicates = to_usize(self.replicates, "replicates")?;
        let replicate_cells =
            replicates.checked_mul(k).ok_or(Failure::LimitsExceeded("replicate cells"))?;
        if self.replicate_weight_bits.len() != replicate_cells {
            return Err(Failure::LimitsExceeded("replicate cells"));
        }
        if self.weight_bits.len() != k {
            return Err(Failure::LimitsExceeded("weights"));
        }
        Ok((n, k))
    }

    /// Fit the weights again from the stored matrix, options and seed and require them
    /// bit for bit.
    fn replay_weights(&self, ctx: &ExecutionContext) -> Result<StackedWeights, Failure> {
        let (n, k) = self.bounds()?;
        let input = StackingInput::new(floats_of(&self.log_density_bits), n, k)
            .map_err(|e| malformed(e.to_string()))?;
        let options = StackingOptions::new(
            f64::from_bits(self.stacking.tolerance_bits),
            to_usize(self.stacking.max_iterations, "iterations")?,
        )
        .map_err(|e| malformed(e.to_string()))?;
        let replicates = to_usize(self.replicates, "replicates")?;
        let (fit, bootstrap) = compute_fit(&input, &options, replicates, self.seed, ctx)?;
        if bits_of(fit.weights()) != self.weight_bits {
            return Err(Failure::WeightsMismatch);
        }
        match &bootstrap {
            Some(b) => {
                StackingBootstrap::from_weights(
                    floats_of(&self.replicate_weight_bits),
                    replicates,
                    k,
                    self.seed,
                )
                .map_err(|e| malformed(e.to_string()))?;
                if bits_of(b.weights_matrix()) != self.replicate_weight_bits {
                    return Err(Failure::WeightsMismatch);
                }
            }
            None => {
                if !self.replicate_weight_bits.is_empty() {
                    return Err(malformed("replicate weights without replicates"));
                }
            }
        }
        StackedWeights::from_fit(fit, bootstrap).map_err(stacked_failure)
    }
}

/// What is asked of a stack.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum StackedQueryWire {
    /// The stacked weighted contrast of interventional means (linear-Gaussian).
    MixtureMeanContrast {
        /// Outcome variable.
        outcome: String,
        /// `(weight, interventions)`.
        arms: Vec<(f64, Vec<(String, f64)>)>,
    },
    /// The stacked contrast with its total variance over candidate and weight
    /// uncertainty (linear-Gaussian).
    MeanContrastUncertainty {
        /// Outcome variable.
        outcome: String,
        /// `(weight, interventions)`.
        arms: Vec<(f64, Vec<(String, f64)>)>,
        /// `assumption_free_upper_bound` or `declared_independent_candidates`.
        dependence: String,
    },
    /// The equal-tailed interval of the stacked outcome law (linear-Gaussian).
    OutcomeInterval {
        /// `(variable, value)`.
        interventions: Vec<(String, f64)>,
        /// Outcome variable.
        outcome: String,
        /// Interval level in `(0, 1)`.
        level: f64,
    },
    /// The equal-tailed interval of the model-averaged contrast (linear-Gaussian).
    ContrastInterval {
        /// Outcome variable.
        outcome: String,
        /// `(weight, interventions)`.
        arms: Vec<(f64, Vec<(String, f64)>)>,
        /// Interval level in `(0, 1)`.
        level: f64,
    },
    /// The exact stacked distribution of a finite outcome.
    FiniteOutcomeDistribution {
        /// `(variable, level)`.
        interventions: Vec<(String, String)>,
        /// Outcome variable.
        outcome: String,
    },
    /// The exact stacked probability of a finite event.
    EventProbability {
        /// `(variable, level)`.
        interventions: Vec<(String, String)>,
        /// `(variable, level)` conjunction.
        event: Vec<(String, String)>,
    },
}

/// The stored answer to a [`StackedQueryWire`], as IEEE bit patterns.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum StackedResultWire {
    /// One number.
    Scalar {
        /// Bits of the value.
        point_bits: u64,
    },
    /// The stacked contrast with its variance decomposition.
    Functional {
        /// Bits of the stacked contrast.
        point_bits: u64,
        /// Bits of the within-candidate variance.
        within_variance_bits: u64,
        /// Bits of the weight variance.
        weight_variance_bits: u64,
        /// Bits of the total variance (not an interval).
        variance_bits: u64,
        /// Replicates used.
        replicates: u64,
        /// Label of the cross-candidate dependence assumption.
        dependence: String,
        /// Method label.
        method: String,
        /// Bits of each candidate's contrast.
        candidate_point_bits: Vec<u64>,
        /// Bits of each candidate's delta-method variance.
        candidate_variance_bits: Vec<u64>,
    },
    /// An interval.
    Interval {
        /// Bits of the lower end.
        lower_bits: u64,
        /// Bits of the upper end.
        upper_bits: u64,
    },
    /// A stacked finite distribution.
    FiniteDistribution {
        /// Levels in canonical order.
        levels: Vec<String>,
        /// Bits of the mixture probabilities.
        probability_bits: Vec<u64>,
        /// Bits of the weight variance of each level.
        weight_variance_bits: Vec<u64>,
        /// Bits of each candidate's level probabilities, candidate-major.
        candidate_probability_bits: Vec<Vec<u64>>,
    },
    /// A stacked event probability.
    Event {
        /// Bits of the mixture probability.
        point_bits: u64,
        /// Bits of the weight variance.
        weight_variance_bits: u64,
        /// Bits of each candidate's probability.
        candidate_bits: Vec<u64>,
    },
}

fn dependence_of(label: &str) -> Result<CandidateDependence, Failure> {
    [CandidateDependence::AssumptionFreeBound, CandidateDependence::DeclaredIndependent]
        .into_iter()
        .find(|d| d.label() == label)
        .ok_or_else(|| malformed("candidate dependence"))
}

fn contrast_of(outcome: &str, arms: &[(f64, Vec<(String, f64)>)]) -> Result<MeanContrast, Failure> {
    if arms.is_empty() {
        return Err(Failure::LimitsExceeded("arms"));
    }
    Ok(MeanContrast {
        outcome: outcome.to_owned(),
        arms: arms
            .iter()
            .map(|(w, i)| ContrastArm { weight: *w, interventions: i.clone() })
            .collect(),
    })
}

fn numeric_pairs(pairs: &[(String, f64)]) -> Vec<(&str, f64)> {
    pairs.iter().map(|(v, x)| (v.as_str(), *x)).collect()
}

fn level_pairs(pairs: &[(String, String)]) -> Vec<(&str, &str)> {
    pairs.iter().map(|(v, l)| (v.as_str(), l.as_str())).collect()
}

fn linear_gaussian_stack(
    premises: &StackedPremisesWire,
    weights: StackedWeights,
) -> Result<StackedLinearGaussian, Failure> {
    let candidates = premises
        .candidates
        .iter()
        .map(|c| {
            let spec = c.premises.to_spec().map_err(premises_failure)?;
            let model = ComposedLinearGaussian::compile(&spec).map_err(composition_failure)?;
            Ok(Candidate::new(c.label.clone(), model))
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    StackedLinearGaussian::new(candidates, weights).map_err(stacked_failure)
}

fn finite_stack(
    premises: &StackedPremisesWire,
    weights: StackedWeights,
) -> Result<StackedFinite, Failure> {
    let candidates = premises
        .candidates
        .iter()
        .map(|c| {
            let spec = c.premises.to_spec().map_err(premises_failure)?;
            let model = ComposedFinite::compile(&spec).map_err(composition_failure)?;
            Ok(Candidate::new(c.label.clone(), model))
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    StackedFinite::new(candidates, weights).map_err(stacked_failure)
}

fn functional_result(
    u: &antecedent_model::compose::stacked::StackedFunctionalUncertainty,
) -> StackedResultWire {
    StackedResultWire::Functional {
        point_bits: u.point().to_bits(),
        within_variance_bits: u.within_variance().to_bits(),
        weight_variance_bits: u.weight_variance().to_bits(),
        variance_bits: u.variance().to_bits(),
        replicates: u.replicates() as u64,
        dependence: u.dependence().label().to_owned(),
        method: u.method().to_owned(),
        candidate_point_bits: bits_of(u.candidate_points()),
        candidate_variance_bits: bits_of(u.candidate_variances()),
    }
}

fn interval_result((lower, upper): (f64, f64)) -> StackedResultWire {
    StackedResultWire::Interval { lower_bits: lower.to_bits(), upper_bits: upper.to_bits() }
}

fn family_mismatch() -> Failure {
    malformed("the query does not belong to the stack's family")
}

/// Refit the weights, require them bit for bit, and evaluate the query on the stack.
fn replay_stacked(
    premises: &StackedPremisesWire,
    query: &StackedQueryWire,
    ctx: &ExecutionContext,
) -> Result<StackedResultWire, Failure> {
    let weights = premises.replay_weights(ctx)?;
    match premises.family.as_str() {
        FAMILY_LINEAR_GAUSSIAN => {
            let stack = linear_gaussian_stack(premises, weights)?;
            match query {
                StackedQueryWire::MixtureMeanContrast { outcome, arms } => {
                    let value = stack
                        .mixture_mean_contrast(&contrast_of(outcome, arms)?)
                        .map_err(stacked_failure)?;
                    Ok(StackedResultWire::Scalar { point_bits: value.to_bits() })
                }
                StackedQueryWire::MeanContrastUncertainty { outcome, arms, dependence } => {
                    let u = stack
                        .mean_contrast_uncertainty(
                            &contrast_of(outcome, arms)?,
                            dependence_of(dependence)?,
                        )
                        .map_err(stacked_failure)?;
                    Ok(functional_result(&u))
                }
                StackedQueryWire::OutcomeInterval { interventions, outcome, level } => stack
                    .outcome_interval(&numeric_pairs(interventions), outcome, *level)
                    .map(interval_result)
                    .map_err(stacked_failure),
                StackedQueryWire::ContrastInterval { outcome, arms, level } => stack
                    .contrast_interval(&contrast_of(outcome, arms)?, *level)
                    .map(interval_result)
                    .map_err(stacked_failure),
                StackedQueryWire::FiniteOutcomeDistribution { .. }
                | StackedQueryWire::EventProbability { .. } => Err(family_mismatch()),
            }
        }
        FAMILY_FINITE => {
            let stack = finite_stack(premises, weights)?;
            match query {
                StackedQueryWire::FiniteOutcomeDistribution { interventions, outcome } => {
                    let d = stack
                        .outcome_distribution(&level_pairs(interventions), outcome, ctx)
                        .map_err(stacked_failure)?;
                    Ok(StackedResultWire::FiniteDistribution {
                        levels: d.levels().to_vec(),
                        probability_bits: bits_of(d.probabilities()),
                        weight_variance_bits: bits_of(d.weight_variance()),
                        candidate_probability_bits: d
                            .candidate_probabilities()
                            .iter()
                            .map(|p| bits_of(p))
                            .collect(),
                    })
                }
                StackedQueryWire::EventProbability { interventions, event } => {
                    let p = stack
                        .event_probability(&level_pairs(interventions), &level_pairs(event), ctx)
                        .map_err(stacked_failure)?;
                    Ok(StackedResultWire::Event {
                        point_bits: p.point().to_bits(),
                        weight_variance_bits: p.weight_variance().to_bits(),
                        candidate_bits: bits_of(p.candidates()),
                    })
                }
                _ => Err(family_mismatch()),
            }
        }
        _ => Err(malformed("stack family")),
    }
}

// ----------------------------------------------------------- pooling payload

/// One mechanism entering a pooling, on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum PoolingUnitWire {
    /// A linear-Gaussian mechanism with the reported variances of its parameters.
    LinearGaussian {
        /// Intercept.
        intercept: f64,
        /// Residual scale.
        sigma: f64,
        /// `(parent, coefficient)`.
        coefficients: Vec<(String, f64)>,
        /// Reported parameter covariance.
        uncertainty: UncertaintyWire,
        /// Standard error of `ln sigma`, when reported.
        log_sigma_standard_error: Option<f64>,
    },
    /// A finite conditional table with the observation count behind each row.
    Finite {
        /// Levels of the produced variable.
        levels: Vec<String>,
        /// Rows.
        rows: Vec<TabularRowWire>,
        /// Observations behind each row, in row order.
        row_counts: Vec<f64>,
    },
}

impl PoolingUnitWire {
    /// A linear-Gaussian unit from its numbers and reported uncertainty.
    ///
    /// # Errors
    /// A form that is not linear-Gaussian.
    pub fn linear_gaussian(
        form: &MechanismForm,
        uncertainty: &MechanismUncertainty,
        log_sigma_standard_error: Option<f64>,
    ) -> Result<Self, MechanismRevisionArtifactError> {
        let MechanismForm::LinearGaussian { intercept, sigma, coefficients } = form else {
            return Err(malformed("pooling unit form is not linear-Gaussian"));
        };
        Ok(Self::LinearGaussian {
            intercept: *intercept,
            sigma: *sigma,
            coefficients: coefficients.clone(),
            uncertainty: UncertaintyWire {
                meaning: meaning_tag(uncertainty.meaning).to_owned(),
                parameters: uncertainty.parameters.iter().map(term_to_wire).collect(),
                covariance: uncertainty.covariance.clone(),
            },
            log_sigma_standard_error,
        })
    }

    /// A finite unit from its table and the observation count behind each row.
    ///
    /// # Errors
    /// A form that is not tabular.
    pub fn finite(
        form: &MechanismForm,
        row_counts: &[f64],
    ) -> Result<Self, MechanismRevisionArtifactError> {
        let MechanismForm::Tabular { levels, rows } = form else {
            return Err(malformed("pooling unit form is not tabular"));
        };
        Ok(Self::Finite {
            levels: levels.clone(),
            rows: rows
                .iter()
                .map(|r| TabularRowWire {
                    parent_levels: r.parent_levels.clone(),
                    probabilities: r.probabilities.clone(),
                })
                .collect(),
            row_counts: row_counts.to_vec(),
        })
    }

    fn bounds(&self) -> Result<(), Failure> {
        match self {
            Self::LinearGaussian { coefficients, uncertainty, .. } => {
                let terms = coefficients.len() + 1;
                if uncertainty.parameters.len() > terms
                    || uncertainty.covariance.len() > terms * terms
                {
                    return Err(Failure::LimitsExceeded("pooling unit parameters"));
                }
            }
            Self::Finite { levels, rows, row_counts } => {
                if levels.len() > MAX_LEVELS_PER_VARIABLE
                    || rows.len() > max_finite_states()
                    || row_counts.len() > max_finite_states()
                {
                    return Err(Failure::LimitsExceeded("pooling unit table"));
                }
            }
        }
        Ok(())
    }

    fn unit(&self) -> Result<PoolingUnit, Failure> {
        let invalid =
            |e: antecedent_model::compose::pooling::PoolingError| malformed(e.to_string());
        match self {
            Self::LinearGaussian {
                intercept,
                sigma,
                coefficients,
                uncertainty,
                log_sigma_standard_error,
            } => {
                let form = MechanismForm::LinearGaussian {
                    intercept: *intercept,
                    sigma: *sigma,
                    coefficients: coefficients.clone(),
                };
                let reported = MechanismUncertainty {
                    meaning: meaning_from(&uncertainty.meaning)
                        .map_err(|e| malformed(e.to_string()))?,
                    parameters: uncertainty.parameters.iter().map(term_from_wire).collect(),
                    covariance: uncertainty.covariance.clone(),
                };
                LinearGaussianUnit::new(&form, &reported, *log_sigma_standard_error)
                    .map(PoolingUnit::LinearGaussian)
                    .map_err(invalid)
            }
            Self::Finite { levels, rows, row_counts } => {
                let form = MechanismForm::Tabular {
                    levels: levels.clone(),
                    rows: rows
                        .iter()
                        .map(|r| TabularRow {
                            parent_levels: r.parent_levels.clone(),
                            probabilities: r.probabilities.clone(),
                        })
                        .collect(),
                };
                FiniteUnit::new(&form, row_counts).map(PoolingUnit::Finite).map_err(invalid)
            }
        }
    }
}

/// How the between-context variance is obtained, on the wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum TauWire {
    /// Restricted maximum likelihood.
    Reml,
    /// `DerSimonian`-Laird.
    DerSimonianLaird,
    /// A declared `tau^2`.
    Fixed {
        /// The declared `tau^2`.
        tau_squared: f64,
    },
    /// A declared finite prior on `tau`.
    Prior {
        /// Support points.
        support: Vec<f64>,
        /// Prior probabilities.
        probabilities: Vec<f64>,
    },
}

fn tau_to_wire(tau: &TauTreatment) -> TauWire {
    match tau {
        TauTreatment::Reml => TauWire::Reml,
        TauTreatment::DerSimonianLaird => TauWire::DerSimonianLaird,
        TauTreatment::Fixed(t) => TauWire::Fixed { tau_squared: *t },
        TauTreatment::Prior(p) => {
            TauWire::Prior { support: p.support.clone(), probabilities: p.probabilities.clone() }
        }
    }
}

fn tau_of(w: &TauWire) -> TauTreatment {
    match w {
        TauWire::Reml => TauTreatment::Reml,
        TauWire::DerSimonianLaird => TauTreatment::DerSimonianLaird,
        TauWire::Fixed { tau_squared } => TauTreatment::Fixed(*tau_squared),
        TauWire::Prior { support, probabilities } => TauTreatment::Prior(TauPrior {
            support: support.clone(),
            probabilities: probabilities.clone(),
        }),
    }
}

fn exchangeability_tag(e: ModelExchangeability) -> &'static str {
    match e {
        ModelExchangeability::ParentAndChildren => "parent_and_children",
        ModelExchangeability::ChildrenAroundParent => "children_around_parent",
    }
}

fn exchangeability_of(tag: &str) -> Result<ModelExchangeability, Failure> {
    match tag {
        "parent_and_children" => Ok(ModelExchangeability::ParentAndChildren),
        "children_around_parent" => Ok(ModelExchangeability::ChildrenAroundParent),
        _ => Err(malformed("exchangeability")),
    }
}

fn continuity_tag(c: ContinuityHandling) -> &'static str {
    match c {
        ContinuityHandling::Refuse => "refuse",
        ContinuityHandling::HalfCount => "half_count",
    }
}

fn continuity_of(tag: &str) -> Result<ContinuityHandling, Failure> {
    match tag {
        "refuse" => Ok(ContinuityHandling::Refuse),
        "half_count" => Ok(ContinuityHandling::HalfCount),
        _ => Err(malformed("continuity handling")),
    }
}

/// Everything a partial pooling is derived from.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoolingPremisesWire {
    /// Hex identity of the parent version.
    pub parent_version: String,
    /// Hex identities of the specializations, aligned with `children`.
    pub child_versions: Vec<String>,
    /// Hex identities of the ledger sources the parent's fit rests on, sorted.
    pub parent_evidence: Vec<String>,
    /// Hex identities of the ledger sources each specialization's fit rests on, aligned with
    /// `child_versions`, each sorted. Who owns which source is a premise: a replay asks the
    /// ledger about the members, not about their union.
    pub child_evidence: Vec<Vec<String>>,
    /// The declared exchangeability assumption.
    pub assumption_id: String,
    /// Hex identity of the admission the gate granted.
    pub admission_identity: String,
    /// `parent_and_children` or `children_around_parent`.
    pub exchangeability: String,
    /// The `tau^2` treatment.
    pub tau: TauWire,
    /// `refuse` or `half_count`.
    pub continuity: String,
    /// The parent mechanism.
    pub parent: PoolingUnitWire,
    /// The specializations.
    pub children: Vec<PoolingUnitWire>,
}

impl PoolingPremisesWire {
    /// Keep the premises of a pooling the admission gate granted.
    ///
    /// `child_versions` are the specializations in the order of `children`, and
    /// `child_evidence` the sources of each, in the same order. The members' sources together
    /// are the admission's.
    ///
    /// # Errors
    /// Children and versions that disagree in number or in identity with the admission, or
    /// member sources whose union is not the admission's.
    #[allow(clippy::too_many_arguments)] // the premises are exactly these independent parts
    pub fn new(
        admission: &PoolingAdmission,
        child_versions: &[MechanismVersionId],
        parent_evidence: &[SourceId],
        child_evidence: &[Vec<SourceId>],
        parent: PoolingUnitWire,
        children: Vec<PoolingUnitWire>,
        exchangeability: ModelExchangeability,
        tau: &TauTreatment,
        continuity: ContinuityHandling,
    ) -> Result<Self, MechanismRevisionArtifactError> {
        let mut sorted = child_versions.to_vec();
        sorted.sort();
        if child_versions.len() != children.len() || sorted != admission.children {
            return Err(malformed("children and versions do not match the admission"));
        }
        if child_evidence.len() != children.len() {
            return Err(malformed("one evidence list per specialization is required"));
        }
        let mut union: Vec<SourceId> =
            parent_evidence.iter().chain(child_evidence.iter().flatten()).copied().collect();
        union.sort();
        let mut expected = admission.evidence.clone();
        expected.sort();
        if union != expected {
            return Err(malformed("member evidence does not make up the admission's evidence"));
        }
        let sorted_hex = |ids: &[SourceId]| {
            let mut ids = ids.to_vec();
            ids.sort();
            ids.iter().map(SourceId::to_hex).collect::<Vec<_>>()
        };
        Ok(Self {
            parent_version: admission.parent.to_hex(),
            child_versions: child_versions.iter().map(MechanismVersionId::to_hex).collect(),
            parent_evidence: sorted_hex(parent_evidence),
            child_evidence: child_evidence.iter().map(|ids| sorted_hex(ids)).collect(),
            assumption_id: admission.assumption_id.clone(),
            admission_identity: admission.identity().to_hex(),
            exchangeability: exchangeability_tag(exchangeability).to_owned(),
            tau: tau_to_wire(tau),
            continuity: continuity_tag(continuity).to_owned(),
            parent,
            children,
        })
    }

    fn bounds(&self) -> Result<(), Failure> {
        if self.child_versions.len() != self.children.len() {
            return Err(Failure::LimitsExceeded("pooled children"));
        }
        if self.child_evidence.len() != self.children.len() {
            return Err(Failure::LimitsExceeded("pooled children"));
        }
        self.parent.bounds()?;
        self.children.iter().try_for_each(PoolingUnitWire::bounds)
    }

    /// The ledger sources of the parent and of each specialization (in `child_versions`
    /// order), decoded.
    ///
    /// # Errors
    /// A source identity that is not hex.
    pub fn member_evidence(
        &self,
    ) -> Result<(Vec<SourceId>, Vec<Vec<SourceId>>), MechanismRevisionArtifactError> {
        let decode = |hexes: &[String]| {
            hexes
                .iter()
                .map(|s| {
                    SourceId::from_hex(s).ok_or_else(|| malformed("source identity is not hex"))
                })
                .collect::<Result<Vec<_>, _>>()
        };
        let parent = decode(&self.parent_evidence)?;
        let children =
            self.child_evidence.iter().map(|ids| decode(ids)).collect::<Result<Vec<_>, _>>()?;
        Ok((parent, children))
    }

    /// The admission this premises wire stands on, rebuilt from its parts.
    fn admission(&self) -> Result<PoolingAdmission, Failure> {
        let mut children = ids_of(&self.child_versions)?;
        children.sort();
        let (parent_evidence, child_evidence) = self.member_evidence()?;
        let mut evidence: Vec<SourceId> =
            parent_evidence.into_iter().chain(child_evidence.into_iter().flatten()).collect();
        evidence.sort();
        Ok(PoolingAdmission {
            parent: version_id_of(&self.parent_version)?,
            children,
            evidence,
            assumption_id: self.assumption_id.clone(),
        })
    }

    /// Pool the stored units again.
    fn replay(&self) -> Result<PoolingResultWire, Failure> {
        self.bounds()?;
        if self.assumption_id.trim().is_empty()
            || self.admission()?.identity().to_hex() != self.admission_identity
        {
            return Err(Failure::PoolingMismatch);
        }
        let parent = self.parent.unit()?;
        let children =
            self.children.iter().map(PoolingUnitWire::unit).collect::<Result<Vec<_>, _>>()?;
        let options = PoolingOptions::new(tau_of(&self.tau), continuity_of(&self.continuity)?);
        let pooled = pool_mechanism_parameters(
            &parent,
            &children,
            exchangeability_of(&self.exchangeability)?,
            &options,
        )
        .map_err(|e| Failure::Replay(e.to_string()))?;
        Ok(pooled_to_wire(&pooled))
    }
}

/// A pooled uncertainty on the wire.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PooledUncertaintyWire {
    /// `posterior` or `sampling_distribution`.
    pub meaning: String,
    /// Parameters the covariance is over.
    pub parameters: Vec<TermWire>,
    /// Bits of the row-major covariance.
    pub covariance_bits: Vec<u64>,
}

/// The shrunken numbers of one pooled mechanism, as IEEE bit patterns.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum PooledFormWire {
    /// A linear-Gaussian mechanism.
    LinearGaussian {
        /// Bits of the intercept.
        intercept_bits: u64,
        /// Bits of the residual scale.
        sigma_bits: u64,
        /// `(parent, coefficient bits)`.
        coefficient_bits: Vec<(String, u64)>,
    },
    /// A finite conditional table.
    Tabular {
        /// Levels.
        levels: Vec<String>,
        /// `(parent configuration, (level, probability bits))` per row.
        rows: Vec<PooledTabularRow>,
    },
}

/// One tabular row: the parent configuration and the `(level, probability bits)` pairs.
type PooledTabularRow = (Vec<(String, String)>, Vec<(String, u64)>);

/// One pooled mechanism on the wire.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PooledMechanismWire {
    /// The shrunken numbers.
    pub form: PooledFormWire,
    /// The posterior law of the parameters, for a linear-Gaussian mechanism.
    pub uncertainty: Option<PooledUncertaintyWire>,
    /// Bits of the posterior standard error of `ln sigma`, when the scale was pooled.
    pub log_sigma_standard_error_bits: Option<u64>,
    /// Bits of the cell probability standard errors, for a finite mechanism.
    pub probability_standard_error_bits: Vec<u64>,
}

/// The scalar a pooling summary describes, on the wire.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum PoolingTargetWire {
    /// The intercept.
    Intercept,
    /// The coefficient of a parent.
    Coefficient {
        /// Parent variable.
        parent: String,
    },
    /// The natural log of the residual scale.
    LogSigma,
    /// The log-ratio of a level against the last level in one conditional row.
    LogRatio {
        /// The parent configuration of the row.
        parent_levels: Vec<(String, String)>,
        /// The numerator level.
        level: String,
    },
}

/// The pooling summary of one scalar, as IEEE bit patterns.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoolingTermWire {
    /// The pooled scalar.
    pub target: PoolingTargetWire,
    /// Bits of the between-context variance used.
    pub tau_squared_bits: u64,
    /// Bits of the posterior mean of the common mean.
    pub common_mean_bits: u64,
    /// Bits of the posterior standard error of the common mean.
    pub common_mean_standard_error_bits: u64,
    /// Bits of the weight each unit keeps on its own estimate (parent first).
    pub own_weight_bits: Vec<u64>,
    /// Bits of the posterior standard error of each unit's pooled value.
    pub posterior_standard_error_bits: Vec<u64>,
}

/// The stored pooled mechanisms and summaries.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoolingResultWire {
    /// The parent after pooling.
    pub parent: PooledMechanismWire,
    /// The specializations after pooling, in input order.
    pub children: Vec<PooledMechanismWire>,
    /// One summary per pooled scalar.
    pub terms: Vec<PoolingTermWire>,
    /// The exchangeability the pooling assumed.
    pub exchangeability: String,
}

fn pooled_mechanism_to_wire(m: &PooledMechanism) -> PooledMechanismWire {
    let form = match m.form() {
        MechanismForm::LinearGaussian { intercept, sigma, coefficients } => {
            PooledFormWire::LinearGaussian {
                intercept_bits: intercept.to_bits(),
                sigma_bits: sigma.to_bits(),
                coefficient_bits: coefficients
                    .iter()
                    .map(|(p, c)| (p.clone(), c.to_bits()))
                    .collect(),
            }
        }
        MechanismForm::Tabular { levels, rows } => PooledFormWire::Tabular {
            levels: levels.clone(),
            rows: rows
                .iter()
                .map(|r| {
                    (
                        r.parent_levels.clone(),
                        r.probabilities.iter().map(|(l, p)| (l.clone(), p.to_bits())).collect(),
                    )
                })
                .collect(),
        },
    };
    PooledMechanismWire {
        form,
        uncertainty: m.uncertainty().map(|u| PooledUncertaintyWire {
            meaning: meaning_tag(u.meaning).to_owned(),
            parameters: u.parameters.iter().map(term_to_wire).collect(),
            covariance_bits: bits_of(&u.covariance),
        }),
        log_sigma_standard_error_bits: m.log_sigma_standard_error().map(f64::to_bits),
        probability_standard_error_bits: bits_of(m.probability_standard_errors()),
    }
}

fn pooled_to_wire(p: &PooledMechanisms) -> PoolingResultWire {
    PoolingResultWire {
        parent: pooled_mechanism_to_wire(p.parent()),
        children: p.children().iter().map(pooled_mechanism_to_wire).collect(),
        terms: p
            .terms()
            .iter()
            .map(|t| PoolingTermWire {
                target: match t.target() {
                    PoolingTarget::Intercept => PoolingTargetWire::Intercept,
                    PoolingTarget::Coefficient(parent) => {
                        PoolingTargetWire::Coefficient { parent: parent.clone() }
                    }
                    PoolingTarget::LogSigma => PoolingTargetWire::LogSigma,
                    PoolingTarget::LogRatio { parent_levels, level } => {
                        PoolingTargetWire::LogRatio {
                            parent_levels: parent_levels.clone(),
                            level: level.clone(),
                        }
                    }
                },
                tau_squared_bits: t.tau_squared().to_bits(),
                common_mean_bits: t.common_mean().to_bits(),
                common_mean_standard_error_bits: t.common_mean_standard_error().to_bits(),
                own_weight_bits: bits_of(t.own_weights()),
                posterior_standard_error_bits: bits_of(t.posterior_standard_errors()),
            })
            .collect(),
        exchangeability: exchangeability_tag(p.exchangeability()).to_owned(),
    }
}

// ------------------------------------------------------------ joint pooling payload

/// Everything a joint partial pooling is derived from.
///
/// Every number is stored as an IEEE bit pattern. The coordinates, their order, each context's
/// versions, evidence by member, estimates and within-context covariance, the between-context
/// treatment and covariance, the exchangeability, the covariance meaning and the numerical
/// configuration are premises of the digest, so a change to any of them is detected.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JointPoolingPremisesWire {
    /// The ordered coordinates, `(variable, term)`.
    pub coordinates: Vec<(String, String)>,
    /// Hex identities of every version of every context, parent first.
    pub member_versions: Vec<Vec<String>>,
    /// Hex identities of the ledger sources of every context, parent first, each sorted.
    pub member_evidence: Vec<Vec<String>>,
    /// The declared exchangeability assumption.
    pub assumption_id: String,
    /// Hex identity of the joint admission the gate granted.
    pub admission_identity: String,
    /// `parent_and_children` or `children_around_parent`.
    pub exchangeability: String,
    /// `fixed`, `estimated_reml` or `estimated_dersimonian_laird`.
    pub between_kind: String,
    /// Identity of the declared between-context covariance (blank when estimated).
    pub covariance_id: String,
    /// Bits of the declared between-context covariance (empty when estimated).
    pub between_bits: Vec<u64>,
    /// `posterior` or `sampling_distribution`.
    pub meaning: String,
    /// How each context's within-context covariance was declared, parent first.
    pub within_declaration: Vec<String>,
    /// Bits of each context's estimate vector, parent first.
    pub estimate_bits: Vec<Vec<u64>>,
    /// Bits of each context's within-context covariance, parent first.
    pub within_bits: Vec<Vec<u64>>,
    /// The numerical configuration the result was computed under.
    pub numerics: String,
}

/// The stored joint posterior, as IEEE bit patterns.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JointPoolingResultWire {
    /// Number of exchangeable contexts.
    pub units: usize,
    /// Bits of the between-context covariance used.
    pub between_bits: Vec<u64>,
    /// Bits of the posterior mean of the common mean.
    pub common_mean_bits: Vec<u64>,
    /// Bits of the posterior covariance of the common mean.
    pub common_mean_covariance_bits: Vec<u64>,
    /// Bits of each exchangeable context's own weight matrix.
    pub own_weight_bits: Vec<Vec<u64>>,
    /// Bits of the pooled means, context-major.
    pub mean_bits: Vec<u64>,
    /// Bits of the joint posterior covariance.
    pub joint_covariance_bits: Vec<u64>,
}

/// The numerical configuration recorded in the premises of a joint pooling.
pub const JOINT_POOLING_NUMERICS: &str =
    "cholesky_spd;symmetric_eigen;symmetry_rel=1e-12;psd_rel=1e-10;moment_matched_rows";

fn between_kind_tag(between: &JointBetween) -> &'static str {
    match between {
        JointBetween::Fixed(_) => "fixed",
        JointBetween::EstimatedDiagonal(DiagonalEstimator::Reml) => "estimated_reml",
        JointBetween::EstimatedDiagonal(DiagonalEstimator::DerSimonianLaird) => {
            "estimated_dersimonian_laird"
        }
    }
}

fn joint_to_wire(pooled: &JointPooled) -> JointPoolingResultWire {
    JointPoolingResultWire {
        units: pooled.units,
        between_bits: bits_of(&pooled.between),
        common_mean_bits: bits_of(&pooled.common_mean),
        common_mean_covariance_bits: bits_of(&pooled.common_mean_covariance),
        own_weight_bits: pooled.own_weights.iter().map(|w| bits_of(w)).collect(),
        mean_bits: bits_of(&pooled.means),
        joint_covariance_bits: bits_of(&pooled.joint_covariance),
    }
}

impl JointPoolingPremisesWire {
    /// Keep the premises of a joint pooling the gate granted.
    ///
    /// `member_evidence` and `units` are parent first, in the order of the admission's
    /// versions; `within_declaration` says how each context's within-context covariance was
    /// declared.
    ///
    /// # Errors
    /// Members that disagree in number with the admission, or an estimate whose length is not
    /// the number of coordinates.
    #[allow(clippy::too_many_arguments)] // the premises are exactly these independent parts
    pub fn new(
        admission: &JointPoolingAdmission,
        member_evidence: &[Vec<SourceId>],
        exchangeability: ModelExchangeability,
        between: &JointBetween,
        meaning: antecedent_model::compose::UncertaintyMeaning,
        within_declaration: Vec<String>,
        units: &[JointUnit],
    ) -> Result<Self, MechanismRevisionArtifactError> {
        let members = admission.versions.len();
        let d = admission.coordinates.len();
        if member_evidence.len() != members
            || within_declaration.len() != members
            || units.len() != members
            || units.iter().any(|u| u.estimate.len() != d || u.within.len() != d * d)
        {
            return Err(malformed(
                "one evidence list, declaration and unit per context is required",
            ));
        }
        let sorted_hex = |ids: &[SourceId]| {
            antecedent_core::canonical_order::set(ids.to_vec())
                .iter()
                .map(SourceId::to_hex)
                .collect::<Vec<_>>()
        };
        Ok(Self {
            coordinates: admission
                .coordinates
                .iter()
                .map(|c| (c.variable.clone(), c.term.clone()))
                .collect(),
            member_versions: admission
                .versions
                .iter()
                .map(|vs| vs.iter().map(MechanismVersionId::to_hex).collect())
                .collect(),
            member_evidence: member_evidence.iter().map(|ids| sorted_hex(ids)).collect(),
            assumption_id: admission.admission.assumption_id.clone(),
            admission_identity: admission.identity().to_hex(),
            exchangeability: exchangeability_tag(exchangeability).to_owned(),
            between_kind: between_kind_tag(between).to_owned(),
            covariance_id: admission.covariance_id.clone(),
            between_bits: match between {
                JointBetween::Fixed(t) => bits_of(t),
                JointBetween::EstimatedDiagonal(_) => Vec::new(),
            },
            meaning: meaning_tag(meaning).to_owned(),
            within_declaration,
            estimate_bits: units.iter().map(|u| bits_of(&u.estimate)).collect(),
            within_bits: units.iter().map(|u| bits_of(&u.within)).collect(),
            numerics: JOINT_POOLING_NUMERICS.to_owned(),
        })
    }

    fn bounds(&self) -> Result<(), Failure> {
        let members = self.member_versions.len();
        let d = self.coordinates.len();
        if members < 2
            || d == 0
            || self.member_evidence.len() != members
            || self.within_declaration.len() != members
            || self.estimate_bits.len() != members
            || self.within_bits.len() != members
            || self.estimate_bits.iter().any(|e| e.len() != d)
            || self.within_bits.iter().any(|w| Some(w.len()) != d.checked_mul(d))
        {
            return Err(Failure::LimitsExceeded("joint pooling members"));
        }
        Ok(())
    }

    /// The ledger sources of every context, parent first, decoded.
    ///
    /// # Errors
    /// A source identity that is not hex.
    pub fn member_evidence(&self) -> Result<Vec<Vec<SourceId>>, MechanismRevisionArtifactError> {
        self.member_evidence
            .iter()
            .map(|ids| {
                ids.iter()
                    .map(|s| {
                        SourceId::from_hex(s).ok_or_else(|| malformed("source identity is not hex"))
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect()
    }

    /// The versions of every context, parent first, decoded.
    ///
    /// # Errors
    /// A version identity that is not hex.
    pub fn versions(&self) -> Result<Vec<Vec<MechanismVersionId>>, MechanismRevisionArtifactError> {
        self.member_versions.iter().map(|vs| ids_of(vs)).collect()
    }

    /// The coordinates, decoded.
    #[must_use]
    pub fn coordinate_list(&self) -> Vec<JointPoolingCoordinate> {
        self.coordinates
            .iter()
            .map(|(variable, term)| JointPoolingCoordinate {
                variable: variable.clone(),
                term: term.clone(),
            })
            .collect()
    }

    fn between(&self) -> Result<JointBetween, Failure> {
        match self.between_kind.as_str() {
            "fixed" => Ok(JointBetween::Fixed(floats_of(&self.between_bits))),
            "estimated_reml" => Ok(JointBetween::EstimatedDiagonal(DiagonalEstimator::Reml)),
            "estimated_dersimonian_laird" => {
                Ok(JointBetween::EstimatedDiagonal(DiagonalEstimator::DerSimonianLaird))
            }
            _ => Err(Failure::UnsupportedSemantics("between-context treatment")),
        }
    }

    fn admission(&self) -> Result<JointPoolingAdmission, Failure> {
        let versions = self.versions()?;
        let first: Vec<MechanismVersionId> = versions
            .iter()
            .map(|vs| vs.first().copied())
            .collect::<Option<_>>()
            .ok_or_else(|| malformed("a context names no version"))?;
        let mut children = first[1..].to_vec();
        children.sort();
        let mut evidence: Vec<SourceId> = self.member_evidence()?.into_iter().flatten().collect();
        evidence.sort();
        evidence.dedup();
        let between = match self.between_kind.as_str() {
            "fixed" => JointBetweenKind::Fixed,
            _ => JointBetweenKind::EstimatedDiagonal,
        };
        Ok(JointPoolingAdmission {
            admission: PoolingAdmission {
                parent: first[0],
                children,
                evidence,
                assumption_id: self.assumption_id.clone(),
            },
            coordinates: self.coordinate_list(),
            between,
            covariance_id: self.covariance_id.clone(),
            versions,
        })
    }

    /// Pool the stored units again.
    fn replay(&self, ctx: &ExecutionContext) -> Result<JointPoolingResultWire, Failure> {
        self.bounds()?;
        if self.assumption_id.trim().is_empty()
            || self.admission()?.identity().to_hex() != self.admission_identity
        {
            return Err(Failure::PoolingMismatch);
        }
        let units: Vec<JointUnit> = self
            .estimate_bits
            .iter()
            .zip(&self.within_bits)
            .map(|(e, w)| JointUnit { estimate: floats_of(e), within: floats_of(w) })
            .collect();
        let pooled = pool_joint(
            &units[0],
            &units[1..],
            exchangeability_of(&self.exchangeability)?,
            &self.between()?,
            ctx,
        )
        .map_err(|e| Failure::Replay(e.to_string()))?;
        Ok(joint_to_wire(&pooled))
    }
}

// ------------------------------------------------------------------ artifact

/// The payload of a revision artifact.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
#[allow(clippy::large_enum_variant)] // a wire type: boxing would change every construction site
pub enum RevisionPayloadWire {
    /// A stacked composition of alternative mechanisms.
    Stacked {
        /// The premises: candidates, validation densities, options, weights.
        premises: StackedPremisesWire,
        /// The question.
        query: StackedQueryWire,
        /// The stored answer.
        result: StackedResultWire,
    },
    /// A partial pooling of a parent and its specializations.
    Pooling {
        /// The premises: units, exchangeability, admission, `tau^2` treatment.
        premises: PoolingPremisesWire,
        /// The stored pooled mechanisms and summaries.
        result: PoolingResultWire,
    },
    /// A joint partial pooling over an ordered coordinate vector.
    JointPooling {
        /// The premises: coordinates, contexts, covariances, treatment, admission.
        premises: JointPoolingPremisesWire,
        /// The stored joint posterior.
        result: JointPoolingResultWire,
    },
}

/// The versioned artifact.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MechanismRevisionArtifactWire {
    /// Format version.
    pub version: u32,
    /// Required feature marker.
    pub required_features: Vec<String>,
    /// Every version of the lineage, in identity order.
    pub lineage: Vec<MechanismVersionWire>,
    /// Hex identity of the lineage (every version identity and standing).
    pub lineage_identity: String,
    /// The evidence memberships, in role order.
    pub memberships: Vec<EvidenceMembershipWire>,
    /// The roles of every earlier step of the lineage when this one was made, oldest first.
    /// A consumer holding the ledger refuses the validation evidence of `memberships` when an
    /// earlier step used its observations in any role. Absent when the lineage had no earlier
    /// step with evidence.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub history: Vec<Vec<EvidenceMembershipWire>>,
    /// The premises, the question and the stored answer.
    pub payload: RevisionPayloadWire,
    /// Digest of the lineage, memberships, premises and question.
    pub premises_digest: String,
}

/// A consumed payload.
#[derive(Clone, Debug, PartialEq)]
pub enum ConsumedRevisionPayload {
    /// A stack whose weights and answer were replayed.
    Stacked {
        /// `linear_gaussian` or `finite`.
        family: String,
        /// The refitted point weights (bit-identical to the stored ones).
        weights: Vec<f64>,
        /// The replayed result (bit-identical to the stored one).
        result: StackedResultWire,
    },
    /// A pooling whose pooled mechanisms were replayed.
    Pooling {
        /// The replayed result (bit-identical to the stored one).
        result: PoolingResultWire,
    },
    /// A joint pooling whose posterior was replayed.
    JointPooling {
        /// The replayed result (bit-identical to the stored one).
        result: JointPoolingResultWire,
    },
}

/// A consumed artifact.
#[derive(Clone, Debug, PartialEq)]
pub struct ConsumedMechanismRevision {
    /// The identity that was recomputed and verified.
    pub premises_digest: String,
    /// The lineage, rebuilt with every version identity recomputed.
    pub lineage: MechanismLineage,
    /// The evidence memberships.
    pub memberships: Vec<EvidenceMembership>,
    /// The roles of every earlier step of the lineage, oldest first.
    pub history: Vec<Vec<EvidenceMembership>>,
    /// The replayed payload.
    pub payload: ConsumedRevisionPayload,
}

/// Identity of the lineage, the memberships, the premises and the query.
///
/// The digest is over the canonical wire encoding under a versioned tag, with the stored
/// result excluded: the result is an output replayed from the premises, not a premise.
///
/// # Errors
/// Encoding failure.
pub fn mechanism_revision_identity(
    lineage: &[MechanismVersionWire],
    lineage_identity: &str,
    memberships: &[EvidenceMembershipWire],
    payload: &RevisionPayloadWire,
) -> Result<String, IoError> {
    mechanism_revision_identity_with_history(lineage, lineage_identity, memberships, &[], payload)
}

/// [`mechanism_revision_identity`] for an artifact that carries the roles of the earlier steps
/// of its lineage. With no history the digest is the one without it.
///
/// # Errors
/// Encoding failure.
pub fn mechanism_revision_identity_with_history(
    lineage: &[MechanismVersionWire],
    lineage_identity: &str,
    memberships: &[EvidenceMembershipWire],
    history: &[Vec<EvidenceMembershipWire>],
    payload: &RevisionPayloadWire,
) -> Result<String, IoError> {
    if !history.is_empty() {
        let head = (
            MECHANISM_REVISION_ARTIFACT_FEATURE,
            MECHANISM_REVISION_ARTIFACT_VERSION,
            lineage,
            lineage_identity,
            memberships,
            "history",
            history,
        );
        return match payload {
            RevisionPayloadWire::Stacked { premises, query, .. } => {
                crate::digest_hex(IdentityDomain::Program, &(head, "stacked", premises, query))
            }
            RevisionPayloadWire::Pooling { premises, .. } => {
                crate::digest_hex(IdentityDomain::Program, &(head, "pooling", premises))
            }
            RevisionPayloadWire::JointPooling { premises, .. } => {
                crate::digest_hex(IdentityDomain::Program, &(head, "joint_pooling", premises))
            }
        };
    }
    let head = (
        MECHANISM_REVISION_ARTIFACT_FEATURE,
        MECHANISM_REVISION_ARTIFACT_VERSION,
        lineage,
        lineage_identity,
        memberships,
    );
    match payload {
        RevisionPayloadWire::Stacked { premises, query, .. } => {
            crate::digest_hex(IdentityDomain::Program, &(head, "stacked", premises, query))
        }
        RevisionPayloadWire::Pooling { premises, .. } => {
            crate::digest_hex(IdentityDomain::Program, &(head, "pooling", premises))
        }
        RevisionPayloadWire::JointPooling { premises, .. } => {
            crate::digest_hex(IdentityDomain::Program, &(head, "joint_pooling", premises))
        }
    }
}

impl MechanismRevisionArtifactWire {
    /// Replay and seal a stacked composition.
    ///
    /// `premises` come from [`StackedPremisesWire::fit`]. The weights are fitted again and
    /// the query evaluated before anything is sealed.
    ///
    /// # Errors
    /// A lineage or membership that breaks a rule, a version a candidate names that the
    /// lineage does not hold, an incoherent candidate, a failed fit or query, or an
    /// encoding failure.
    pub fn seal_stacked(
        lineage: &MechanismLineage,
        memberships: &[EvidenceMembership],
        premises: StackedPremisesWire,
        query: StackedQueryWire,
        ctx: &ExecutionContext,
    ) -> Result<Self, MechanismRevisionArtifactError> {
        Self::seal_stacked_after(lineage, memberships, &[], premises, query, ctx)
    }

    /// [`Self::seal_stacked`] for a stack made after earlier steps of the lineage: `history`
    /// holds the roles of each, oldest first, so that a consumer can refuse validation evidence
    /// an earlier step used.
    ///
    /// # Errors
    /// As [`Self::seal_stacked`].
    pub fn seal_stacked_after(
        lineage: &MechanismLineage,
        memberships: &[EvidenceMembership],
        history: &[Vec<EvidenceMembership>],
        premises: StackedPremisesWire,
        query: StackedQueryWire,
        ctx: &ExecutionContext,
    ) -> Result<Self, MechanismRevisionArtifactError> {
        let result = replay_stacked(&premises, &query, ctx)?;
        Self::assemble(
            lineage,
            memberships,
            history,
            RevisionPayloadWire::Stacked { premises, query, result },
        )
    }

    /// Replay and seal a partial pooling.
    ///
    /// `premises` come from [`PoolingPremisesWire::new`].
    ///
    /// # Errors
    /// A lineage or membership that breaks a rule, a version the lineage does not hold,
    /// an inadmissible or failed pooling, or an encoding failure.
    pub fn seal_pooling(
        lineage: &MechanismLineage,
        memberships: &[EvidenceMembership],
        premises: PoolingPremisesWire,
    ) -> Result<Self, MechanismRevisionArtifactError> {
        let result = premises.replay()?;
        Self::assemble(lineage, memberships, &[], RevisionPayloadWire::Pooling { premises, result })
    }

    /// Replay and seal a joint partial pooling.
    ///
    /// `premises` come from [`JointPoolingPremisesWire::new`].
    ///
    /// # Errors
    /// A lineage or membership that breaks a rule, a version the lineage does not hold, an
    /// inadmissible or failed pooling, or an encoding failure.
    pub fn seal_joint_pooling(
        lineage: &MechanismLineage,
        memberships: &[EvidenceMembership],
        premises: JointPoolingPremisesWire,
        ctx: &ExecutionContext,
    ) -> Result<Self, MechanismRevisionArtifactError> {
        let result = premises.replay(ctx)?;
        Self::assemble(
            lineage,
            memberships,
            &[],
            RevisionPayloadWire::JointPooling { premises, result },
        )
    }

    fn assemble(
        lineage: &MechanismLineage,
        memberships: &[EvidenceMembership],
        history: &[Vec<EvidenceMembership>],
        payload: RevisionPayloadWire,
    ) -> Result<Self, Failure> {
        let mut wire = Self {
            version: MECHANISM_REVISION_ARTIFACT_VERSION,
            required_features: vec![MECHANISM_REVISION_ARTIFACT_FEATURE.to_owned()],
            lineage: lineage_to_wire(lineage)?,
            lineage_identity: lineage.identity().to_hex(),
            memberships: memberships_to_wire(memberships),
            history: history.iter().map(|step| memberships_to_wire(step)).collect(),
            payload,
            premises_digest: String::new(),
        };
        wire.structure()?;
        wire.premises_digest = wire.identity()?;
        Ok(wire)
    }

    fn identity(&self) -> Result<String, Failure> {
        mechanism_revision_identity_with_history(
            &self.lineage,
            &self.lineage_identity,
            &self.memberships,
            &self.history,
            &self.payload,
        )
        .map_err(|e| Failure::Encode(e.to_string()))
    }

    fn check_header(&self) -> Result<(), Failure> {
        if self.version != MECHANISM_REVISION_ARTIFACT_VERSION {
            return Err(Failure::UnsupportedVersion { version: self.version });
        }
        if self.required_features != [MECHANISM_REVISION_ARTIFACT_FEATURE] {
            return Err(Failure::UnsupportedSemantics("required features"));
        }
        Ok(())
    }

    fn check_bounds(&self) -> Result<(), Failure> {
        match &self.payload {
            RevisionPayloadWire::Stacked { premises, .. } => premises.bounds().map(|_| ()),
            RevisionPayloadWire::Pooling { premises, .. } => premises.bounds(),
            RevisionPayloadWire::JointPooling { premises, .. } => premises.bounds(),
        }
    }

    /// Rebuild the lineage and memberships and check every version the payload names.
    fn structure(&self) -> Result<(MechanismLineage, Vec<EvidenceMembership>), Failure> {
        self.check_bounds()?;
        let lineage = lineage_of(&self.lineage)?;
        if lineage.identity().to_hex() != self.lineage_identity {
            return Err(Failure::PremisesMismatch);
        }
        let memberships = memberships_of(&self.memberships)?;
        let known = |hex: &str| -> Result<(), Failure> {
            if lineage.version(version_id_of(hex)?).is_some() {
                Ok(())
            } else {
                Err(malformed("the payload names a version the lineage does not hold"))
            }
        };
        match &self.payload {
            RevisionPayloadWire::Stacked { premises, .. } => {
                require_validation(&memberships)?;
                premises
                    .candidates
                    .iter()
                    .filter_map(|c| c.version.as_deref())
                    .try_for_each(known)?;
            }
            RevisionPayloadWire::Pooling { premises, .. } => {
                known(&premises.parent_version)?;
                premises.child_versions.iter().map(String::as_str).try_for_each(known)?;
            }
            RevisionPayloadWire::JointPooling { premises, .. } => {
                premises
                    .member_versions
                    .iter()
                    .flatten()
                    .map(String::as_str)
                    .try_for_each(known)?;
            }
        }
        Ok((lineage, memberships))
    }

    /// Encode as CBOR.
    ///
    /// # Errors
    /// A bound exceeded or an encoding failure.
    pub fn export(&self) -> Result<Vec<u8>, MechanismRevisionArtifactError> {
        self.check_bounds()?;
        let bytes = crate::to_cbor(self).map_err(|e| Failure::Encode(e.to_string()))?;
        crate::compiled_study::export_family_artifact(
            FAMILY_KIND,
            &[&self.lineage_identity, &self.premises_digest],
            &bytes,
        )
        .map_err(|e| Failure::Encode(e.to_string()))
    }

    /// Decode, refusing any other version or feature before the payload is interpreted.
    ///
    /// # Errors
    /// A decoding failure, another version or a foreign feature.
    pub fn decode(bytes: &[u8]) -> Result<Self, MechanismRevisionArtifactError> {
        let family = crate::compiled_study::open_family_artifact(bytes, FAMILY_KIND)?;
        let bytes = family.bytes.as_slice();
        let wire: Self = crate::decode_with_version(bytes, |version| {
            if version == MECHANISM_REVISION_ARTIFACT_VERSION {
                Ok(())
            } else {
                Err(Failure::UnsupportedVersion { version })
            }
        })?;
        if wire.required_features != [MECHANISM_REVISION_ARTIFACT_FEATURE] {
            return Err(Failure::UnsupportedSemantics("required features"));
        }
        Ok(wire)
    }

    /// As [`Self::decode`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    /// As [`Self::decode`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn decode_expecting(
        bytes: &[u8],
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, MechanismRevisionArtifactError> {
        crate::compiled_study::load_family_expecting(bytes, retained, Self::decode)
    }

    /// Verify and replay.
    ///
    /// `expected_identity`, when given, is the premises digest the caller holds
    /// independently of the artifact. The order is: version and features, bounds, the
    /// identity, the lineage (every version identity recomputed), the memberships, then
    /// the replay of the payload against its stored result.
    ///
    /// # Errors
    /// Any of the refusals of [`MechanismRevisionArtifactError`].
    pub fn consume(
        &self,
        expected_identity: Option<&str>,
        ctx: &ExecutionContext,
    ) -> Result<ConsumedMechanismRevision, MechanismRevisionArtifactError> {
        self.check_header()?;
        self.check_bounds()?;
        let recomputed = self.identity()?;
        if recomputed != self.premises_digest || expected_identity.is_some_and(|e| e != recomputed)
        {
            return Err(Failure::PremisesMismatch);
        }
        let (lineage, memberships) = self.structure()?;
        let history =
            self.history.iter().map(|step| memberships_of(step)).collect::<Result<Vec<_>, _>>()?;
        let payload = match &self.payload {
            RevisionPayloadWire::Stacked { premises, query, result } => {
                let replayed = replay_stacked(premises, query, ctx)?;
                if &replayed != result {
                    return Err(Failure::ResultMismatch);
                }
                ConsumedRevisionPayload::Stacked {
                    family: premises.family.clone(),
                    weights: floats_of(&premises.weight_bits),
                    result: replayed,
                }
            }
            RevisionPayloadWire::Pooling { premises, result } => {
                let replayed = premises.replay()?;
                if &replayed != result {
                    return Err(Failure::PoolingMismatch);
                }
                ConsumedRevisionPayload::Pooling { result: replayed }
            }
            RevisionPayloadWire::JointPooling { premises, result } => {
                let replayed = premises.replay(ctx)?;
                if &replayed != result {
                    return Err(Failure::PoolingMismatch);
                }
                ConsumedRevisionPayload::JointPooling { result: replayed }
            }
        };
        Ok(ConsumedMechanismRevision {
            premises_digest: recomputed,
            lineage,
            memberships,
            history,
            payload,
        })
    }
}

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "mechanism_revision";

#[cfg(test)]
mod tests {
    use antecedent_contract::mechanism_revision::MechanismRevision;
    use antecedent_contract::{MECHANISM_VALUE_FUNCTIONAL, QuantityRole};
    use antecedent_model::compose::{
        Domain, MechanismContext, MechanismDescriptor, MechanismOrigin, MechanismProvenance,
        ParameterTerm, ParentBinding, PosteriorDependence, UncertaintyMeaning,
    };

    use super::*;
    use crate::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};

    fn ctx() -> ExecutionContext {
        ExecutionContext::for_tests(3)
    }

    // ---- lineage fixtures

    fn quantity(variable: &str, population: &str) -> ScientificQuantity {
        ScientificQuantity {
            variable_id: variable.into(),
            variable_name: format!("label of {variable}"),
            role: QuantityRole::Outcome,
            units: "u".into(),
            population_id: population.into(),
            regime_id: "obs".into(),
            horizon: 0,
            functional_id: MECHANISM_VALUE_FUNCTIONAL.into(),
            conditioning: Vec::new(),
            transform_id: "identity".into(),
        }
    }

    fn declaration(population: &str, artifact: &str) -> MechanismDeclaration {
        MechanismDeclaration {
            output: quantity("X", population),
            parents: Vec::new(),
            conditioning_variable_ids: Vec::new(),
            origin: MechanismOriginKind::Fitted,
            artifact_id: artifact.into(),
            evidence_id: format!("data:{artifact}"),
            latent_causes: Vec::new(),
        }
    }

    fn source(byte: char) -> SourceId {
        SourceId::from_hex(&byte.to_string().repeat(64)).expect("hex source")
    }

    fn memberships() -> Vec<EvidenceMembership> {
        vec![
            EvidenceMembership::new(EvidenceRole::Fit, [source('1')]),
            EvidenceMembership::new(EvidenceRole::Validation, [source('2')]),
        ]
    }

    // ---- composition fixtures

    fn lg(intercept: f64, variance: f64) -> MechanismDescriptor {
        MechanismDescriptor {
            variable: "X".into(),
            form: MechanismForm::LinearGaussian { intercept, sigma: 1.0, coefficients: Vec::new() },
            parents: Vec::<ParentBinding>::new(),
            conditioning_set: Vec::new(),
            output_units: "u".into(),
            output_transform: "identity".into(),
            output_support: Domain::Real,
            context: MechanismContext { population: "pop".into(), regime: "obs".into() },
            provenance: MechanismProvenance {
                origin: MechanismOrigin::Fitted,
                artifact_id: "fit:X".into(),
                evidence_id: "data:X".into(),
            },
            latents: Vec::new(),
            uncertainty: Some(MechanismUncertainty {
                meaning: UncertaintyMeaning::SamplingDistribution,
                parameters: vec![ParameterTerm::Intercept],
                covariance: vec![variance],
            }),
        }
    }

    fn spec(intercept: f64) -> ComposedModelSpec {
        ComposedModelSpec {
            target: MechanismContext { population: "pop".into(), regime: "obs".into() },
            mechanisms: vec![lg(intercept, 0.04)],
            edges: Vec::new(),
            invariances: Vec::new(),
            selection_diagrams: Vec::new(),
            dependence: PosteriorDependence::IndependentByDesign {
                justification: "disjoint evidence".into(),
            },
            admit_declared_mechanisms: false,
        }
    }

    fn log_normal(x: f64, mean: f64) -> f64 {
        -0.5 * (2.0 * std::f64::consts::PI).ln() - 0.5 * (x - mean).powi(2)
    }

    fn stacked_fixture() -> MechanismRevisionArtifactWire {
        let mut lineage = MechanismLineage::new();
        let near = lineage.apply(MechanismRevision::introduce(declaration("pop", "a"))).unwrap();
        lineage.apply(MechanismRevision::add_alternative(near, declaration("pop", "b"))).unwrap();
        let rows: Vec<Vec<f64>> = [-0.5, 0.2, 0.1, -0.3, 0.6, 1.4]
            .iter()
            .map(|x| vec![log_normal(*x, 0.0), log_normal(*x, 1.0)])
            .collect();
        let input = StackingInput::from_rows(&rows).unwrap();
        let (near_spec, far_spec) = (spec(0.0), spec(1.0));
        let premises = StackedPremisesWire::fit(
            FAMILY_LINEAR_GAUSSIAN,
            &[
                StackedCandidateInput {
                    label: "near".into(),
                    version: Some(near),
                    spec: &near_spec,
                },
                StackedCandidateInput { label: "far".into(), version: None, spec: &far_spec },
            ],
            &input,
            StackingOptions::default(),
            6,
            17,
            &ctx(),
        )
        .unwrap();
        let query = StackedQueryWire::MeanContrastUncertainty {
            outcome: "X".into(),
            arms: vec![(1.0, Vec::new())],
            dependence: CandidateDependence::AssumptionFreeBound.label().into(),
        };
        MechanismRevisionArtifactWire::seal_stacked(
            &lineage,
            &memberships(),
            premises,
            query,
            &ctx(),
        )
        .unwrap()
    }

    fn reseal(wire: &mut MechanismRevisionArtifactWire) {
        wire.premises_digest = wire.identity().unwrap();
    }

    #[test]
    fn stacked_artifact_round_trips_and_replays() {
        let wire = stacked_fixture();
        let bytes = wire.export().unwrap();
        let decoded = MechanismRevisionArtifactWire::decode(&bytes).unwrap();
        assert_eq!(decoded, wire);
        let consumed = decoded.consume(Some(wire.premises_digest.as_str()), &ctx()).unwrap();
        let ConsumedRevisionPayload::Stacked { weights, result, .. } = &consumed.payload else {
            panic!("a stacked payload was sealed");
        };
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!(matches!(result, StackedResultWire::Functional { replicates: 6, .. }));
        assert_eq!(consumed.lineage.len(), 2);
    }

    #[test]
    fn stacked_edits_that_are_not_resealed_are_a_premises_mismatch() {
        let mut wire = stacked_fixture();
        let RevisionPayloadWire::Stacked { premises, .. } = &mut wire.payload else { panic!() };
        premises.weight_bits[0] ^= 1;
        assert_eq!(wire.consume(None, &ctx()), Err(Failure::PremisesMismatch));
    }

    #[test]
    fn stacked_resealed_weight_edit_does_not_replay() {
        let mut wire = stacked_fixture();
        let RevisionPayloadWire::Stacked { premises, .. } = &mut wire.payload else { panic!() };
        let moved = f64::from_bits(premises.weight_bits[0]) * 0.5;
        premises.weight_bits[0] = moved.to_bits();
        premises.weight_bits[1] = (1.0 - moved).to_bits();
        reseal(&mut wire);
        assert_eq!(wire.consume(None, &ctx()), Err(Failure::WeightsMismatch));
    }

    #[test]
    fn stacked_resealed_replicate_edit_does_not_replay() {
        let mut wire = stacked_fixture();
        let RevisionPayloadWire::Stacked { premises, .. } = &mut wire.payload else { panic!() };
        premises.seed ^= 1;
        reseal(&mut wire);
        assert_eq!(wire.consume(None, &ctx()), Err(Failure::WeightsMismatch));
    }

    #[test]
    fn stored_result_edit_is_a_result_mismatch() {
        let mut wire = stacked_fixture();
        let RevisionPayloadWire::Stacked { result, .. } = &mut wire.payload else { panic!() };
        let StackedResultWire::Functional { variance_bits, .. } = result else { panic!() };
        *variance_bits ^= 1;
        // The result is not a premise: the identity is unchanged and the replay refuses.
        assert_eq!(wire.consume(None, &ctx()), Err(Failure::ResultMismatch));
    }

    #[test]
    fn lineage_identity_edit_is_refused() {
        let mut wire = stacked_fixture();
        wire.lineage[0].id = "ab".repeat(32);
        reseal(&mut wire);
        let refused = wire.consume(None, &ctx()).unwrap_err();
        assert!(matches!(refused, Failure::Refused { .. }), "{refused:?}");
        assert!(!refused.refusals().is_empty());
    }

    #[test]
    fn lineage_declaration_edit_is_refused_even_when_resealed() {
        let mut wire = stacked_fixture();
        wire.lineage[0].declaration.artifact_id.push('x');
        reseal(&mut wire);
        assert!(matches!(wire.consume(None, &ctx()), Err(Failure::Refused { .. })));
    }

    #[test]
    fn membership_edit_changes_the_identity() {
        let mut wire = stacked_fixture();
        wire.memberships[0].declared_reuse = true;
        assert_eq!(wire.consume(None, &ctx()), Err(Failure::PremisesMismatch));
        let mut wire = stacked_fixture();
        wire.memberships.retain(|m| m.role != "validation");
        reseal(&mut wire);
        let refused = wire.consume(None, &ctx()).unwrap_err();
        assert!(matches!(refused, Failure::Refused { .. }), "{refused:?}");
    }

    #[test]
    fn expected_identity_must_match() {
        let wire = stacked_fixture();
        assert_eq!(
            wire.consume(Some("0".repeat(64).as_str()), &ctx()),
            Err(Failure::PremisesMismatch)
        );
    }

    #[test]
    fn version_and_feature_are_refused_before_the_payload() {
        let mut wire = stacked_fixture();
        wire.version = 2;
        assert_eq!(wire.consume(None, &ctx()), Err(Failure::UnsupportedVersion { version: 2 }));
        let bytes = crate::compiled_study::export_family_artifact(
            FAMILY_KIND,
            &[&wire.lineage_identity, &wire.premises_digest],
            crate::to_cbor(&wire).unwrap(),
        )
        .unwrap();
        assert_eq!(
            MechanismRevisionArtifactWire::decode(&bytes),
            Err(Failure::UnsupportedVersion { version: 2 })
        );
        let mut wire = stacked_fixture();
        wire.required_features = vec!["something_else".into()];
        assert_eq!(
            wire.consume(None, &ctx()),
            Err(Failure::UnsupportedSemantics("required features"))
        );
    }

    #[test]
    fn decode_expecting_binds_the_retained_bytes() {
        let (fixture, retained) = crate::compiled_study::retained_fixture();
        let bytes: &[u8] = &fixture;

        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        assert_eq!(
            format!(
                "{:?}",
                MechanismRevisionArtifactWire::decode_expecting(bytes, &retained).err()
            ),
            format!("{:?}", MechanismRevisionArtifactWire::decode(bytes).err()),
        );
        let refused =
            format!("{:?}", MechanismRevisionArtifactWire::decode_expecting(bytes, &other).err());
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }

    // ---- pooling fixtures

    fn unit(intercept: f64, variance: f64) -> PoolingUnitWire {
        PoolingUnitWire::linear_gaussian(
            &MechanismForm::LinearGaussian { intercept, sigma: 1.0, coefficients: Vec::new() },
            &MechanismUncertainty {
                meaning: UncertaintyMeaning::SamplingDistribution,
                parameters: vec![ParameterTerm::Intercept],
                covariance: vec![variance],
            },
            None,
        )
        .unwrap()
    }

    fn pooling_fixture() -> MechanismRevisionArtifactWire {
        let mut lineage = MechanismLineage::new();
        let parent = lineage.apply(MechanismRevision::introduce(declaration("pop", "a"))).unwrap();
        let ctx_of = |p: &str| RevisionContext { population_id: p.into(), regime_id: "obs".into() };
        let first = lineage
            .apply(MechanismRevision::specialize(
                parent,
                ctx_of("pop_a"),
                declaration("pop_a", "b"),
            ))
            .unwrap();
        let second = lineage
            .apply(MechanismRevision::specialize(
                parent,
                ctx_of("pop_b"),
                declaration("pop_b", "c"),
            ))
            .unwrap();
        let mut children = vec![first, second];
        children.sort();
        let admission = PoolingAdmission {
            parent,
            children: children.clone(),
            evidence: vec![source('1'), source('2'), source('3')],
            assumption_id: "exchangeable-sites".into(),
        };
        let premises = PoolingPremisesWire::new(
            &admission,
            &children,
            &[source('1')],
            &[vec![source('2')], vec![source('3')]],
            unit(1.0, 0.04),
            vec![unit(1.2, 0.05), unit(0.8, 0.05)],
            ModelExchangeability::ParentAndChildren,
            &TauTreatment::Fixed(0.1),
            ContinuityHandling::Refuse,
        )
        .unwrap();
        MechanismRevisionArtifactWire::seal_pooling(&lineage, &memberships(), premises).unwrap()
    }

    #[test]
    fn pooling_artifact_round_trips_and_replays() {
        let wire = pooling_fixture();
        let decoded = MechanismRevisionArtifactWire::decode(&wire.export().unwrap()).unwrap();
        assert_eq!(decoded, wire);
        let consumed = decoded.consume(Some(wire.premises_digest.as_str()), &ctx()).unwrap();
        let ConsumedRevisionPayload::Pooling { result } = &consumed.payload else { panic!() };
        assert_eq!(result.children.len(), 2);
        assert_eq!(result.terms.len(), 1);
        // Who owns which source survives the round trip.
        let RevisionPayloadWire::Pooling { premises, .. } = &decoded.payload else { panic!() };
        let (parent, children) = premises.member_evidence().unwrap();
        assert_eq!(parent, vec![source('1')]);
        assert_eq!(children, vec![vec![source('2')], vec![source('3')]]);
    }

    #[test]
    fn pooling_tampering_is_caught() {
        // A pooled output edit needs no reseal: the result is not a premise.
        let mut wire = pooling_fixture();
        let RevisionPayloadWire::Pooling { result, .. } = &mut wire.payload else { panic!() };
        result.terms[0].common_mean_bits ^= 1;
        assert_eq!(wire.consume(None, &ctx()), Err(Failure::PoolingMismatch));

        // An input edit that is resealed changes the pooled numbers.
        let mut wire = pooling_fixture();
        let RevisionPayloadWire::Pooling { premises, .. } = &mut wire.payload else { panic!() };
        premises.children[0] = unit(5.0, 0.05);
        assert_eq!(wire.consume(None, &ctx()), Err(Failure::PremisesMismatch));
        reseal(&mut wire);
        assert_eq!(wire.consume(None, &ctx()), Err(Failure::PoolingMismatch));

        // An edited exchangeability assumption no longer matches the admission identity.
        let mut wire = pooling_fixture();
        let RevisionPayloadWire::Pooling { premises, .. } = &mut wire.payload else { panic!() };
        premises.assumption_id = "other-assumption".into();
        reseal(&mut wire);
        assert_eq!(wire.consume(None, &ctx()), Err(Failure::PoolingMismatch));

        // Per-member evidence is a premise: moving a source between members changes the
        // digest, dropping one changes the admission's evidence and no longer replays.
        let mut wire = pooling_fixture();
        let RevisionPayloadWire::Pooling { premises, .. } = &mut wire.payload else { panic!() };
        let moved = premises.child_evidence[0].remove(0);
        premises.parent_evidence.push(moved);
        assert_eq!(wire.consume(None, &ctx()), Err(Failure::PremisesMismatch));
        let mut wire = pooling_fixture();
        let RevisionPayloadWire::Pooling { premises, .. } = &mut wire.payload else { panic!() };
        premises.child_evidence[1].clear();
        reseal(&mut wire);
        assert_eq!(wire.consume(None, &ctx()), Err(Failure::PoolingMismatch));

        // A version the lineage does not hold is malformed.
        let mut wire = pooling_fixture();
        let RevisionPayloadWire::Pooling { premises, .. } = &mut wire.payload else { panic!() };
        premises.parent_version = "cd".repeat(32);
        reseal(&mut wire);
        assert!(matches!(wire.consume(None, &ctx()), Err(Failure::Malformed(_))));
    }

    #[test]
    fn refusals_carry_registered_details() {
        for error in [
            Failure::PremisesMismatch,
            Failure::WeightsMismatch,
            Failure::PoolingMismatch,
            Failure::ResultMismatch,
            Failure::Malformed("x".into()),
        ] {
            let refusals = error.refusals();
            assert_eq!(refusals.len(), 1);
            assert!(refusals[0].detail.starts_with("mechanism_revision."));
        }
    }

    /// A role listed twice (decoding refuses it) is ordered by what is written, so no listing
    /// order of the tied memberships reaches the wire.
    #[test]
    fn tied_memberships_have_one_wire_order() {
        let membership = |sources: Vec<SourceId>, declared_reuse: bool| EvidenceMembership {
            role: EvidenceRole::Fit,
            sources,
            declared_reuse,
        };
        let tied = vec![
            membership(vec![source('1')], false),
            membership(vec![source('2')], false),
            membership(vec![source('1')], true),
        ];
        let reference = memberships_to_wire(&tied);
        for permuted in crate::identity_site_laws::permutations(&tied) {
            assert_eq!(memberships_to_wire(&permuted), reference);
        }
    }
}
