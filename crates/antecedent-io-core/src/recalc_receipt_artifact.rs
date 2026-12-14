//! Portable selective-recalculation receipt (`recalc_receipt_v1`).
//!
//! A bounded, checksummed container holding one receipt of a selective recalculation:
//!
//! * the previous and the requested per-stage own-input digests (the declarations the plan
//!   compared) and the capability and boundary declarations the plan was made under;
//! * per stage, the status (`reused`, `recomputed` or `refused`, with the dependency that
//!   determined it), the stage's effective identity in the requested workflow and the work
//!   counted for it (identifications, cross-fitted fold fits, score builds, reweights,
//!   decisions);
//! * the canonical plan identity, the canonical receipt identity and the work totals.
//!
//! A consumer trusts none of the stored table. It recomputes the plan from the stored previous
//! and requested digests and capabilities with the core planner, then requires the stored
//! per-stage status, determining dependency and identity, the per-stage counts (a reused or
//! refused stage did no work; a recomputed computation did its work), the totals and both
//! identities to match. A resealed edit of any of them is refused, and a consumer that
//! retained the receipt identity independently refuses a consistently resealed receipt of
//! another run as well.
//!
//! The plan is recomputed under the planner rule the receipt was sealed with, named by its
//! version word: version 1 replays under [`PlannerRule::FirstChange`], version 2 under
//! [`PlannerRule::RemovalFirst`]. The two rules agree unless a removed input sits beside an
//! earlier change, so a new receipt is written as version 1, byte for byte as before, whenever
//! they agree, and as version 2 only when the removal-first rule changes the table. Receipts
//! recorded before the removal-first rule keep their identity and still replay.
//!
//! A loaded receipt never claims reuse in a fresh process: a derived stage stored as `reused`
//! under a fresh-process boundary is refused before the plan is compared, because a loaded
//! result recreates no prepared study, score table or fit. The artifact decides and records;
//! it computes nothing and carries no estimate.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;
use std::sync::Arc;

use antecedent_core::recalc::{
    Boundary, PlannerRule, RecalcCapabilities, RecalcPlan, RequestSupport, ResumeContext,
    RetargetSupport, Stage, StageIdentities, StageIdentity, StageStatus,
};
use serde::{Deserialize, Serialize};

/// The artifact major version this reader writes and accepts for a receipt whose table is the
/// same under every planner rule; such a receipt replays under [`PlannerRule::FirstChange`],
/// as every receipt recorded before the removal-first rule does.
pub const RECALC_RECEIPT_ARTIFACT_VERSION: u16 = 1;
/// The version of a receipt whose table the removal-first rule changed: a removed input sat
/// beside an earlier change. It replays under [`PlannerRule::RemovalFirst`].
pub const RECALC_RECEIPT_REMOVAL_FIRST_VERSION: u16 = 2;

/// The planner rule a receipt of `version` was sealed with, when this reader knows it.
#[must_use]
pub const fn planner_rule_of_version(version: u16) -> Option<PlannerRule> {
    match version {
        RECALC_RECEIPT_ARTIFACT_VERSION => Some(PlannerRule::FirstChange),
        RECALC_RECEIPT_REMOVAL_FIRST_VERSION => Some(PlannerRule::RemovalFirst),
        _ => None,
    }
}
/// The feature marker of the accepted format.
pub const RECALC_RECEIPT_ARTIFACT_FEATURE: &str = "recalc_receipt_v1";
/// The default most bytes a receipt artifact may occupy when it is consumed without an
/// execution context; a caller with a context consumes through
/// [`RecalcReceiptArtifact::from_bytes_in`], which takes the ceiling from the context.
#[deprecated(
    since = "3.1.0",
    note = "the default readers are bounded by the ambient memory limit; removed in 4.0"
)]
pub const MAX_RECALC_RECEIPT_ARTIFACT_BYTES: usize = 256 * 1024;
/// Fixed count once bounding the stage declarations or entries of a receipt.
#[deprecated(
    since = "3.2.0",
    note = "no longer enforced; the stage count is bounded by the byte ceiling of the execution context"
)]
pub const MAX_RECALC_RECEIPT_STAGES: usize = 64;

/// Fewest bytes one stage declaration or entry occupies once encoded: its 64-character hex
/// digest. A reader divides its byte ceiling by this to bound the stage count a metadata
/// section can honestly hold, before any work sized by that count.
const MIN_ENCODED_STAGE_BYTES: usize = 64;

const ARTIFACT_KIND: &str = crate::artifact_kinds::RECALC_RECEIPT;
const META_SECTION: &str = "recalc_receipt_meta";
const MAX_ROUTE_BYTES: usize = 96;

crate::sectioned_artifact_enum! {
    /// Why a receipt artifact was refused or could not be produced.
    #[derive(Clone, Debug, PartialEq, Eq)]
    RecalcReceiptArtifactError {
        noun: "recalc receipt",
        identity: antecedent_core::reason_details::recalc_receipt::IDENTITY_MISMATCH,
        variants {
            /// A derived stage is stored as reused under a fresh-process boundary.
            FreshProcessReuse {
                /// The stage label.
                stage: String,
            },
            /// The stored table differs from the plan recomputed from the stored declarations.
            PlanMismatch {
                /// The stage label (`*` when the stage sets differ).
                stage: String,
                /// Which field differs.
                field: &'static str,
            },
            /// A stage's counts contradict its status.
            CountsInconsistent {
                /// The stage label.
                stage: String,
            },
            /// The stored totals differ from the sum of the per-stage counts.
            TotalsMismatch,
        }
        display(f) {
            Self::FreshProcessReuse { stage } => write!(
                f,
                "recalc_receipt.fresh_process_reuse: stage {stage} cannot be reused by a loaded receipt"
            ),
            Self::PlanMismatch { stage, field } => write!(
                f,
                "recalc_receipt.plan_mismatch: stage {stage} {field} differs from the recomputed plan"
            ),
            Self::CountsInconsistent { stage } => write!(
                f,
                "recalc_receipt.counts_inconsistent: stage {stage} counted work its status contradicts"
            ),
            Self::TotalsMismatch => write!(
                f,
                "{}: stored totals differ from the per-stage counts",
                antecedent_core::reason_details::recalc_receipt::TOTALS_MISMATCH,
            ),
        }
    }
}

impl RecalcReceiptArtifactError {
    /// The registered refusal this error carries: `(code, detail, explanation)`.
    ///
    /// Present for a changed table, counts or identity, for a fresh-process reuse claim and for
    /// a receipt over the byte ceiling it was read or written under (`execution_resource_limit`);
    /// absent for corruption, unsupported versions, malformed declarations and encoding
    /// failures.
    #[must_use]
    pub fn refusal(&self) -> Option<(&'static str, &'static str, String)> {
        let explanation = antecedent_core::refusal::explanation_of(&self.to_string());
        match self {
            Self::LimitsExceeded(_) => Some((
                antecedent_core::reason_code!("execution_resource_limit"),
                antecedent_core::reason_details::recalc_receipt::LIMITS_EXCEEDED,
                explanation,
            )),
            Self::FreshProcessReuse { .. } => Some((
                antecedent_core::reason_code!("score_table_unavailable"),
                antecedent_core::reason_details::recalc_receipt::FRESH_PROCESS_REUSE,
                explanation,
            )),
            Self::PlanMismatch { .. } => Some((
                antecedent_core::reason_code!("route_not_supported"),
                antecedent_core::reason_details::recalc_receipt::PLAN_MISMATCH,
                explanation,
            )),
            Self::CountsInconsistent { .. } => Some((
                antecedent_core::reason_code!("route_not_supported"),
                antecedent_core::reason_details::recalc_receipt::COUNTS_INCONSISTENT,
                explanation,
            )),
            Self::TotalsMismatch => Some((
                antecedent_core::reason_code!("route_not_supported"),
                antecedent_core::reason_details::recalc_receipt::TOTALS_MISMATCH,
                explanation,
            )),
            Self::IdentityMismatch { .. } => Some((
                antecedent_core::reason_code!("route_not_supported"),
                antecedent_core::reason_details::recalc_receipt::IDENTITY_MISMATCH,
                explanation,
            )),
            _ => None,
        }
    }

    /// The stage a refusal names, when it names one.
    #[must_use]
    pub fn stage(&self) -> Option<&str> {
        match self {
            Self::FreshProcessReuse { stage }
            | Self::PlanMismatch { stage, .. }
            | Self::CountsInconsistent { stage } => Some(stage),
            _ => None,
        }
    }
}

// -- wire types ---------------------------------------------------------------------------

/// Work counted for one stage (also the totals).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CountsWire {
    /// Identifications performed.
    pub identifications: u64,
    /// Cross-fitted nuisance fold fits performed.
    pub fold_fits: u64,
    /// Successfully completed retained regression model fits (not nuisance folds).
    #[serde(default, skip_serializing_if = "is_zero_count")]
    pub model_fits: u64,
    /// Score tables built.
    pub score_computations: u64,
    /// Reweights of frozen scores performed.
    pub reweights: u64,
    /// Decision evaluations performed.
    pub decisions: u64,
    /// Successful empirical factor table constructions.
    #[serde(default, skip_serializing_if = "is_zero_count")]
    pub factor_builds: u64,
    /// Successful functional program compilations.
    #[serde(default, skip_serializing_if = "is_zero_count")]
    pub program_compilations: u64,
    /// Successful provider constructions or rebindings.
    #[serde(default, skip_serializing_if = "is_zero_count")]
    pub provider_bindings: u64,
    /// Uncached factor evaluations.
    #[serde(default, skip_serializing_if = "is_zero_count")]
    pub factor_evaluations: u64,
    /// Successful full functional integrations.
    #[serde(default, skip_serializing_if = "is_zero_count")]
    pub integrations: u64,
    /// Provider invocations, including cache hits.
    #[serde(default, skip_serializing_if = "is_zero_count")]
    pub provider_calls: u64,
    /// Successful projection of a checked fitted result into its retained point law.
    #[serde(default, skip_serializing_if = "is_zero_count")]
    pub law_summaries: u64,
    /// Actual aligned posterior rows emitted by an executing numerical engine.
    #[serde(default, skip_serializing_if = "is_zero_count")]
    pub posterior_draws: u64,
    /// Actual declared external callback invocations.
    #[serde(default, skip_serializing_if = "is_zero_count")]
    pub external_invocations: u64,
}

#[allow(clippy::trivially_copy_pass_by_ref, reason = "serde skip predicate requires a reference")]
const fn is_zero_count(count: &u64) -> bool {
    *count == 0
}

impl CountsWire {
    /// The five counts in canonical order (identification, fold fit, score build, reweight,
    /// decision).
    #[must_use]
    pub const fn as_array(&self) -> [u64; 5] {
        [
            self.identifications,
            self.fold_fits,
            self.score_computations,
            self.reweights,
            self.decisions,
        ]
    }

    /// Sum over every kind of work.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.as_array()
            .into_iter()
            .chain([self.model_fits])
            .chain(self.extended_array())
            .fold(0_u64, u64::saturating_add)
    }

    /// Additive factor-work counts, in their stable tagged identity order.
    #[must_use]
    pub const fn extended_array(&self) -> [u64; 9] {
        [
            self.factor_builds,
            self.program_compilations,
            self.provider_bindings,
            self.factor_evaluations,
            self.integrations,
            self.provider_calls,
            self.law_summaries,
            self.posterior_draws,
            self.external_invocations,
        ]
    }

    fn merged(self, other: Self) -> Self {
        Self {
            identifications: self.identifications.saturating_add(other.identifications),
            fold_fits: self.fold_fits.saturating_add(other.fold_fits),
            model_fits: self.model_fits.saturating_add(other.model_fits),
            score_computations: self.score_computations.saturating_add(other.score_computations),
            reweights: self.reweights.saturating_add(other.reweights),
            decisions: self.decisions.saturating_add(other.decisions),
            factor_builds: self.factor_builds.saturating_add(other.factor_builds),
            program_compilations: self
                .program_compilations
                .saturating_add(other.program_compilations),
            provider_bindings: self.provider_bindings.saturating_add(other.provider_bindings),
            factor_evaluations: self.factor_evaluations.saturating_add(other.factor_evaluations),
            integrations: self.integrations.saturating_add(other.integrations),
            provider_calls: self.provider_calls.saturating_add(other.provider_calls),
            law_summaries: self.law_summaries.saturating_add(other.law_summaries),
            posterior_draws: self.posterior_draws.saturating_add(other.posterior_draws),
            external_invocations: self
                .external_invocations
                .saturating_add(other.external_invocations),
        }
    }
}

/// One declared stage: its label and the hex digest of its own inputs.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeclaredStageWire {
    /// Stage label, for example `external_study.1`.
    pub stage: String,
    /// 64-character lowercase hex own-input digest.
    pub own: String,
}

/// What a fresh process was handed to resume with.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
// Independent availability flags mirroring `ResumeContext`.
#[allow(
    clippy::struct_excessive_bools,
    reason = "each flag is an independent switch of the record; they do not form a state machine"
)]
pub struct ResumeWire {
    /// A portable fitted predictor is available.
    #[serde(default)]
    pub portable_fit: bool,
    /// Portable frozen scores are available.
    #[serde(default)]
    pub portable_scores: bool,
    /// The portable scores bind the unchanged snapshot identity without raw data.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub scores_snapshot_bound: bool,
    /// A compatible data snapshot was supplied.
    #[serde(default)]
    pub supplied_data: bool,
    /// A compatible provider (callback) was supplied.
    #[serde(default)]
    pub supplied_provider: bool,
}

/// The capability and boundary declarations a plan is made under.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapabilitiesWire {
    /// `supported`, `not_declared` or `incompatible`.
    pub retarget: String,
    /// `on_grid`, `off_grid` or `unsupported`.
    pub request: String,
    /// A separately supported route that serves an off-grid or unsupported request.
    #[serde(default)]
    pub supported_route: Option<String>,
    /// `in_process` or `fresh_process`.
    pub boundary: String,
    /// What the fresh process holds; present exactly under `fresh_process`.
    #[serde(default)]
    pub resume: Option<ResumeWire>,
}

/// One row of a plan on the wire.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanEntryWire {
    /// Stage label.
    pub stage: String,
    /// `reused`, `recomputed` or `refused`.
    pub tag: String,
    /// The determining dependency or reason inside the status parentheses.
    pub detail: String,
    /// The full canonical status, for example `recomputed(own:utility:modified)`.
    pub status: String,
    /// Effective identity of the stage in the requested workflow (hex).
    pub identity: String,
}

/// A plan on the wire.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanWire {
    /// Rows in topological order.
    pub entries: Vec<PlanEntryWire>,
    /// Canonical digest of the whole table (hex).
    pub identity: String,
    /// Whether the plan holds no refused stage.
    pub executable: bool,
}

/// One stage of a stored receipt.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReceiptEntryWire {
    /// Stage label.
    pub stage: String,
    /// `reused`, `recomputed` or `refused`.
    pub tag: String,
    /// The determining dependency or reason inside the status parentheses.
    pub detail: String,
    /// The full canonical status.
    pub status: String,
    /// Effective identity of the stage in the requested workflow (hex).
    pub identity: String,
    /// Work counted for the stage.
    pub counts: CountsWire,
}

/// Stored metadata of a receipt artifact.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecalcReceiptMeta {
    /// Metadata format version.
    pub version: u16,
    /// Feature marker.
    pub feature: String,
    /// Capability and boundary declarations.
    pub capabilities: CapabilitiesWire,
    /// Own-input digests of the previous workflow.
    pub previous: Vec<DeclaredStageWire>,
    /// Own-input digests of the requested workflow.
    pub requested: Vec<DeclaredStageWire>,
    /// Canonical plan identity (hex).
    pub plan_identity: String,
    /// Canonical receipt identity (hex).
    pub receipt_identity: String,
    /// Per-stage status, identity and counts, in topological order.
    pub entries: Vec<ReceiptEntryWire>,
    /// Sum of the per-stage counts.
    pub totals: CountsWire,
}

// -- conversions --------------------------------------------------------------------------

fn malformed(text: impl Into<String>) -> RecalcReceiptArtifactError {
    RecalcReceiptArtifactError::Malformed(text.into())
}

/// The stage named by `label`.
#[must_use]
pub fn stage_from_label(label: &str) -> Option<Stage> {
    Stage::from_label(label)
}

// Validate and own each route with its receipt; no process-global interning.
fn owned_route(route: &str) -> Result<Arc<str>, RecalcReceiptArtifactError> {
    let allowed = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-');
    if route.is_empty() || route.len() > MAX_ROUTE_BYTES || !route.bytes().all(allowed) {
        return Err(malformed("invalid supported route name"));
    }
    Ok(Arc::from(route))
}

impl CapabilitiesWire {
    /// The wire form of `capabilities`.
    #[must_use]
    pub fn from_capabilities(capabilities: &RecalcCapabilities) -> Self {
        let retarget = match capabilities.retarget {
            RetargetSupport::Supported => "supported",
            RetargetSupport::NotDeclared => "not_declared",
            RetargetSupport::Incompatible => "incompatible",
        };
        let (request, supported_route) = match &capabilities.request {
            RequestSupport::OnGrid => ("on_grid", None),
            RequestSupport::OffGrid { supported_route } => ("off_grid", supported_route.as_deref()),
            RequestSupport::Unsupported { supported_route } => {
                ("unsupported", supported_route.as_deref())
            }
        };
        let (boundary, resume) = match capabilities.boundary {
            Boundary::InProcess => ("in_process", None),
            Boundary::FreshProcess(resume) => (
                "fresh_process",
                Some(ResumeWire {
                    portable_fit: resume.portable_fit,
                    portable_scores: resume.portable_scores,
                    scores_snapshot_bound: resume.scores_snapshot_bound,
                    supplied_data: resume.supplied_data,
                    supplied_provider: resume.supplied_provider,
                }),
            ),
        };
        Self {
            retarget: retarget.to_owned(),
            request: request.to_owned(),
            supported_route: supported_route.map(str::to_owned),
            boundary: boundary.to_owned(),
            resume,
        }
    }

    /// The capabilities this wire form declares.
    ///
    /// # Errors
    /// An unknown name, a route on an on-grid request, a resume context without (or on) a
    /// fresh-process boundary, or an invalid route name.
    pub fn to_capabilities(&self) -> Result<RecalcCapabilities, RecalcReceiptArtifactError> {
        let retarget = match self.retarget.as_str() {
            "supported" => RetargetSupport::Supported,
            "not_declared" => RetargetSupport::NotDeclared,
            "incompatible" => RetargetSupport::Incompatible,
            other => return Err(malformed(format!("unknown retarget support `{other}`"))),
        };
        let route = self.supported_route.as_deref().map(owned_route).transpose()?;
        let request = match (self.request.as_str(), route) {
            ("on_grid", None) => RequestSupport::OnGrid,
            ("on_grid", Some(_)) => {
                return Err(malformed("an on-grid request names no supported route"));
            }
            ("off_grid", supported_route) => RequestSupport::OffGrid { supported_route },
            ("unsupported", supported_route) => RequestSupport::Unsupported { supported_route },
            (other, _) => return Err(malformed(format!("unknown request support `{other}`"))),
        };
        let boundary = match (self.boundary.as_str(), self.resume) {
            ("in_process", None) => Boundary::InProcess,
            ("fresh_process", Some(resume)) => Boundary::FreshProcess(ResumeContext {
                portable_fit: resume.portable_fit,
                portable_scores: resume.portable_scores,
                scores_snapshot_bound: resume.scores_snapshot_bound,
                supplied_data: resume.supplied_data,
                supplied_provider: resume.supplied_provider,
            }),
            ("in_process", Some(_)) => {
                return Err(malformed("an in-process boundary names no resume context"));
            }
            ("fresh_process", None) => {
                return Err(malformed("a fresh-process boundary needs a resume context"));
            }
            (other, _) => return Err(malformed(format!("unknown boundary `{other}`"))),
        };
        Ok(RecalcCapabilities { retarget, request, boundary })
    }
}

/// The wire form of every declared stage, in topological order.
#[must_use]
pub fn identities_to_wire(identities: &StageIdentities) -> Vec<DeclaredStageWire> {
    identities
        .stages()
        .map(|stage| DeclaredStageWire {
            stage: stage.label(),
            own: identities.own(stage).to_hex(),
        })
        .collect()
}

/// The workflow a wire declaration list names, in any order. The list is already in memory;
/// the reader bounds its length by the byte ceiling it was read under.
///
/// # Errors
/// An unknown stage, a duplicate stage or a digest that is not 64 lowercase hex characters.
pub fn identities_from_wire(
    wire: &[DeclaredStageWire],
) -> Result<StageIdentities, RecalcReceiptArtifactError> {
    let mut out = StageIdentities::new();
    for row in wire {
        let stage = stage_from_label(&row.stage)
            .ok_or_else(|| malformed(format!("unknown stage `{}`", row.stage)))?;
        if out.contains(stage) {
            return Err(malformed(format!("stage `{}` declared twice", row.stage)));
        }
        let own = StageIdentity::from_hex(&row.own).ok_or_else(|| {
            malformed(format!("stage `{}` digest is not 64 hex digits", row.stage))
        })?;
        out.set(stage, own);
    }
    Ok(out)
}

/// `(tag, detail)` of a status: `recomputed(own:utility:modified)` is
/// `("recomputed", "own:utility:modified")`.
fn status_parts(status: &StageStatus) -> (String, String) {
    let tag = status.tag();
    let text = status.to_string();
    let detail = text
        .strip_prefix(tag)
        .and_then(|rest| rest.strip_prefix('('))
        .and_then(|rest| rest.strip_suffix(')'))
        .unwrap_or_default()
        .to_owned();
    (tag.to_owned(), detail)
}

/// The wire form of a plan.
#[must_use]
pub fn plan_to_wire(plan: &RecalcPlan) -> PlanWire {
    PlanWire {
        entries: plan
            .entries()
            .iter()
            .map(|entry| {
                let (tag, detail) = status_parts(&entry.status);
                PlanEntryWire {
                    stage: entry.stage.label(),
                    tag,
                    detail,
                    status: entry.status.to_string(),
                    identity: entry.identity.to_hex(),
                }
            })
            .collect(),
        identity: plan.canonical_identity().to_hex(),
        executable: plan.is_executable(),
    }
}

/// Plan `requested` against `previous` under `capabilities`, from wire declarations.
///
/// # Errors
/// Malformed declarations or capabilities.
pub fn plan_from_wire(
    previous: &[DeclaredStageWire],
    requested: &[DeclaredStageWire],
    capabilities: &CapabilitiesWire,
) -> Result<RecalcPlan, RecalcReceiptArtifactError> {
    Ok(RecalcPlan::plan(
        &identities_from_wire(previous)?,
        &identities_from_wire(requested)?,
        &capabilities.to_capabilities()?,
    ))
}

// -- consistency --------------------------------------------------------------------------

/// Whether `counts` are what `stage` may have counted under its status: nothing unless it was
/// recomputed, only work it owns, and every kind of work a recomputed computation requires.
fn counts_consistent(stage: Stage, recomputed: bool, counts: &CountsWire) -> bool {
    let owned: [(u64, Stage); 14] = [
        (counts.identifications, Stage::Identification),
        (counts.fold_fits, Stage::ScoreArtifact),
        (counts.model_fits, Stage::ScoreArtifact),
        (counts.score_computations, Stage::ScoreArtifact),
        (counts.reweights, Stage::Law),
        (counts.decisions, Stage::Decision),
        (counts.factor_builds, Stage::ScoreArtifact),
        (counts.program_compilations, Stage::ScoreArtifact),
        (counts.provider_bindings, Stage::ScoreArtifact),
        (counts.factor_evaluations, Stage::Law),
        (counts.integrations, Stage::Law),
        (counts.provider_calls, Stage::Law),
        (counts.law_summaries, Stage::Law),
        (counts.posterior_draws, Stage::ScoreArtifact),
    ];
    if owned.iter().any(|(n, owner)| *n > 0 && !(recomputed && *owner == stage)) {
        return false;
    }
    if counts.external_invocations > 0
        && !(recomputed && matches!(stage, Stage::ProviderRequest(_)))
    {
        return false;
    }
    if !recomputed {
        return true;
    }
    if matches!(stage, Stage::ProviderRequest(_)) {
        return counts.external_invocations > 0;
    }
    if stage == Stage::ScoreArtifact && counts.posterior_draws > 0 {
        return counts.model_fits > 0
            && counts.fold_fits == 0
            && counts.score_computations == 0
            && counts.provider_bindings == 0
            && counts.factor_builds == 0
            && counts.program_compilations == 0;
    }
    if stage == Stage::ScoreArtifact && counts.extended_array()[..3].iter().any(|n| *n > 0) {
        return counts.provider_bindings > 0
            && counts.fold_fits == 0
            && counts.model_fits == 0
            && counts.score_computations == 0;
    }
    if stage == Stage::Law && counts.law_summaries > 0 {
        return counts.reweights == 0
            && counts.integrations == 0
            && counts.factor_evaluations == 0
            && counts.provider_calls == 0;
    }
    if stage == Stage::Law && counts.extended_array()[3..6].iter().any(|n| *n > 0) {
        return counts.integrations > 0 && counts.reweights == 0;
    }
    // Regression-only execution has a model solve and no nuisance folds or scores.
    // A DR CATE execution additionally fits a final model after nuisance folds and
    // score construction; a model count cannot excuse either missing score work.
    if stage == Stage::ScoreArtifact && counts.score_computations == 0 {
        return counts.model_fits > 0 && counts.fold_fits == 0;
    }
    let required: &[u64] = match stage {
        Stage::Identification => &[counts.identifications],
        Stage::ScoreArtifact => &[counts.fold_fits, counts.score_computations],
        Stage::Law => &[counts.reweights],
        Stage::Decision => &[counts.decisions],
        _ => &[],
    };
    required.iter().all(|n| *n > 0)
}

fn compute_receipt_identity(
    entries: &[ReceiptEntryWire],
) -> Result<StageIdentity, RecalcReceiptArtifactError> {
    let mut parts: Vec<Vec<u8>> = Vec::with_capacity(entries.len() * 4);
    for entry in entries {
        let identity = StageIdentity::from_hex(&entry.identity)
            .ok_or_else(|| malformed("stage identity is not 64 hex digits"))?;
        let mut counts = Vec::with_capacity(40);
        for n in entry.counts.as_array() {
            counts.extend_from_slice(&n.to_le_bytes());
        }
        // Historical zero-model receipts keep their original five-count digest.
        if entry.counts.model_fits > 0 {
            counts.extend_from_slice(&entry.counts.model_fits.to_le_bytes());
        }
        for (tag, n) in (1_u8..=9).zip(entry.counts.extended_array()) {
            if n > 0 {
                counts.push(tag);
                counts.extend_from_slice(&n.to_le_bytes());
            }
        }
        parts.push(entry.stage.clone().into_bytes());
        parts.push(entry.status.clone().into_bytes());
        parts.push(identity.as_bytes().to_vec());
        parts.push(counts);
    }
    let refs: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
    Ok(StageIdentity::of("recalc_receipt", &refs))
}

fn sorted_declared(identities: &StageIdentities) -> Vec<DeclaredStageWire> {
    identities_to_wire(identities)
}

fn refuse_fresh_reuse(
    meta: &RecalcReceiptMeta,
    capabilities: &RecalcCapabilities,
) -> Result<(), RecalcReceiptArtifactError> {
    if !matches!(capabilities.boundary, Boundary::FreshProcess(_)) {
        return Ok(());
    }
    for entry in &meta.entries {
        let stage = stage_from_label(&entry.stage)
            .ok_or_else(|| malformed(format!("unknown stage `{}`", entry.stage)))?;
        if !stage.is_input() && (entry.tag == "reused" || entry.status.starts_with("reused(")) {
            return Err(RecalcReceiptArtifactError::FreshProcessReuse {
                stage: entry.stage.clone(),
            });
        }
    }
    Ok(())
}

fn mismatch(stage: &str, field: &'static str) -> RecalcReceiptArtifactError {
    RecalcReceiptArtifactError::PlanMismatch { stage: stage.to_owned(), field }
}

/// Recompute everything from the stored declarations and require the stored table to match.
///
/// `max_bytes` is the byte ceiling the metadata was read under (`None` for a receipt sealed
/// in memory): no more stage rows than that many bytes can hold are admitted, before any
/// per-stage work.
fn check(
    mut meta: RecalcReceiptMeta,
    expected_identity: Option<&str>,
    max_bytes: Option<usize>,
) -> Result<RecalcReceiptArtifact, RecalcReceiptArtifactError> {
    let Some(rule) = planner_rule_of_version(meta.version) else {
        return Err(RecalcReceiptArtifactError::UnsupportedVersion { version: meta.version });
    };
    crate::artifact_codec::require_semantics::<RecalcReceiptArtifactError>(
        meta.feature == RECALC_RECEIPT_ARTIFACT_FEATURE,
        "feature marker",
    )?;
    if let Some(max_bytes) = max_bytes {
        let rows = max_bytes / MIN_ENCODED_STAGE_BYTES;
        if meta.previous.len() > rows || meta.requested.len() > rows {
            return Err(RecalcReceiptArtifactError::LimitsExceeded("stage declarations"));
        }
        if meta.entries.len() > rows {
            return Err(RecalcReceiptArtifactError::LimitsExceeded("receipt entries"));
        }
    }
    let capabilities = meta.capabilities.to_capabilities()?;
    let previous = identities_from_wire(&meta.previous)?;
    let requested = identities_from_wire(&meta.requested)?;
    // A loaded receipt recreates no prepared study, score table or fit: it never claims reuse
    // of a derived stage in a fresh process, whatever else it says.
    refuse_fresh_reuse(&meta, &capabilities)?;
    let plan = RecalcPlan::plan_with_rule(&previous, &requested, &capabilities, rule);

    let mut by_stage: BTreeMap<Stage, &ReceiptEntryWire> = BTreeMap::new();
    for entry in &meta.entries {
        let stage = stage_from_label(&entry.stage)
            .ok_or_else(|| malformed(format!("unknown stage `{}`", entry.stage)))?;
        if by_stage.insert(stage, entry).is_some() {
            return Err(malformed(format!("stage `{}` listed twice", entry.stage)));
        }
    }
    if by_stage.len() != plan.entries().len() {
        return Err(mismatch("*", "stage set"));
    }
    let mut ordered = Vec::with_capacity(by_stage.len());
    let mut totals = CountsWire::default();
    for planned in plan.entries() {
        let label = planned.stage.label();
        let stored = by_stage.get(&planned.stage).ok_or_else(|| mismatch(&label, "stage set"))?;
        let (tag, detail) = status_parts(&planned.status);
        if stored.status != planned.status.to_string()
            || stored.tag != tag
            || stored.detail != detail
        {
            return Err(mismatch(&label, "status"));
        }
        if stored.identity != planned.identity.to_hex() {
            return Err(mismatch(&label, "identity"));
        }
        if !counts_consistent(planned.stage, tag == "recomputed", &stored.counts) {
            return Err(RecalcReceiptArtifactError::CountsInconsistent { stage: label });
        }
        totals = totals.merged(stored.counts);
        ordered.push((**stored).clone());
    }
    if meta.totals != totals {
        return Err(RecalcReceiptArtifactError::TotalsMismatch);
    }
    if meta.plan_identity != plan.canonical_identity().to_hex() {
        return Err(RecalcReceiptArtifactError::IdentityMismatch { field: "plan_identity" });
    }
    let receipt_identity = compute_receipt_identity(&ordered)?.to_hex();
    if meta.receipt_identity != receipt_identity {
        return Err(RecalcReceiptArtifactError::IdentityMismatch { field: "receipt_identity" });
    }
    if expected_identity.is_some_and(|expected| expected != receipt_identity) {
        return Err(RecalcReceiptArtifactError::IdentityMismatch {
            field: "retained_receipt_identity",
        });
    }
    // Canonical form: topological entries, declarations in topological order.
    meta.entries = ordered;
    meta.previous = sorted_declared(&previous);
    meta.requested = sorted_declared(&requested);
    Ok(RecalcReceiptArtifact { meta, plan })
}

// -- container ----------------------------------------------------------------------------

/// Encode a metadata section as a checksummed container.
///
/// Hidden: the producer path is [`RecalcReceiptArtifact::to_bytes`]; tests use this to build
/// deliberately inconsistent or resealed artifacts.
///
/// # Errors
/// An empty id, an encoding failure or an oversized payload.
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub fn encode_parts(
    meta: &RecalcReceiptMeta,
    artifact_id: &str,
) -> Result<Vec<u8>, RecalcReceiptArtifactError> {
    encode_parts_impl(meta, artifact_id, None)
}

fn encode_parts_impl(
    meta: &RecalcReceiptMeta,
    artifact_id: &str,
    max_bytes: Option<usize>,
) -> Result<Vec<u8>, RecalcReceiptArtifactError> {
    crate::artifact_codec::encode_sectioned(
        &crate::ArtifactContainer {
            kind: ARTIFACT_KIND,
            note: "recalc_receipt",
            max_bytes,
            artifact_id,
            library_version: env!("CARGO_PKG_VERSION"),
        },
        META_SECTION,
        meta,
        &[],
    )
}

/// Decode the metadata section of a container, refusing another version before the metadata
/// is interpreted.
///
/// Hidden: see [`encode_parts`].
///
/// # Errors
/// Oversized, truncated, corrupt, differently laid out or other-version artifacts.
// doc(hidden): the facade reads the historical receipt metadata.
#[doc(hidden)]
pub fn decode_parts(bytes: &[u8]) -> Result<RecalcReceiptMeta, RecalcReceiptArtifactError> {
    decode_parts_within(bytes, crate::artifact_admission::artifact_byte_ceiling_ambient())
}

fn decode_parts_within(
    bytes: &[u8],
    max_bytes: usize,
) -> Result<RecalcReceiptMeta, RecalcReceiptArtifactError> {
    crate::artifact_codec::decode_sectioned_layouts(
        ARTIFACT_KIND,
        max_bytes,
        META_SECTION,
        &[&[]],
        |version| planner_rule_of_version(version).is_some(),
        bytes,
    )
    .map(|(meta, _, _)| meta)
}

/// A produced or consumed selective-recalculation receipt: the stored table and the plan
/// recomputed from its declarations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecalcReceiptArtifact {
    meta: RecalcReceiptMeta,
    plan: RecalcPlan,
}

impl RecalcReceiptArtifact {
    /// Seal the receipt of a run: plan `requested` against `previous` under `capabilities`
    /// and attach the work counted per stage (a stage missing from `counts` counted none).
    ///
    /// The result passes the same checks a consumer applies, so a table that contradicts its
    /// counts (a reused stage that did work, a recomputed computation that did none) or a
    /// fresh-process reuse claim cannot be sealed.
    ///
    /// # Errors
    /// The consumer's refusals for a contradictory table, and the format's bounds.
    pub fn seal(
        previous: &StageIdentities,
        requested: &StageIdentities,
        capabilities: &RecalcCapabilities,
        counts: &BTreeMap<Stage, CountsWire>,
    ) -> Result<Self, RecalcReceiptArtifactError> {
        let plan = RecalcPlan::plan(previous, requested, capabilities);
        // Version 1 whenever the legacy rule gives the same table, so such a receipt is
        // byte-identical to one sealed before the removal-first rule.
        let version = if plan
            == RecalcPlan::plan_with_rule(
                previous,
                requested,
                capabilities,
                PlannerRule::FirstChange,
            ) {
            RECALC_RECEIPT_ARTIFACT_VERSION
        } else {
            RECALC_RECEIPT_REMOVAL_FIRST_VERSION
        };
        let mut totals = CountsWire::default();
        let entries: Vec<ReceiptEntryWire> = plan
            .entries()
            .iter()
            .map(|entry| {
                let counts = counts.get(&entry.stage).copied().unwrap_or_default();
                totals = totals.merged(counts);
                let (tag, detail) = status_parts(&entry.status);
                ReceiptEntryWire {
                    stage: entry.stage.label(),
                    tag,
                    detail,
                    status: entry.status.to_string(),
                    identity: entry.identity.to_hex(),
                    counts,
                }
            })
            .collect();
        let receipt_identity = compute_receipt_identity(&entries)?.to_hex();
        let meta = RecalcReceiptMeta {
            version,
            feature: RECALC_RECEIPT_ARTIFACT_FEATURE.to_owned(),
            capabilities: CapabilitiesWire::from_capabilities(capabilities),
            previous: identities_to_wire(previous),
            requested: identities_to_wire(requested),
            plan_identity: plan.canonical_identity().to_hex(),
            receipt_identity,
            entries,
            totals,
        };
        check(meta, None, None)
    }

    /// The stored metadata, in canonical order.
    #[must_use]
    pub const fn meta(&self) -> &RecalcReceiptMeta {
        &self.meta
    }

    /// The plan recomputed from the stored declarations.
    #[must_use]
    pub const fn plan(&self) -> &RecalcPlan {
        &self.plan
    }

    /// Canonical receipt identity (hex), independent of the order entries were supplied in.
    #[must_use]
    pub fn receipt_identity(&self) -> &str {
        &self.meta.receipt_identity
    }

    /// Canonical plan identity (hex).
    #[must_use]
    pub fn plan_identity(&self) -> &str {
        &self.meta.plan_identity
    }

    /// The capabilities the plan was made under.
    ///
    /// # Errors
    /// Never for a sealed or consumed artifact; the declarations were validated.
    pub fn capabilities(&self) -> Result<RecalcCapabilities, RecalcReceiptArtifactError> {
        self.meta.capabilities.to_capabilities()
    }

    /// Serialize through the checksummed sectioned container.
    ///
    /// Writing applies no fixed ceiling; the reader's context bounds what it admits.
    ///
    /// # Errors
    /// An empty id or an encoding failure.
    pub fn to_bytes(&self, artifact_id: &str) -> Result<Vec<u8>, RecalcReceiptArtifactError> {
        encode_parts_impl(&self.meta, artifact_id, None)
    }

    /// [`Self::to_bytes`] under an explicit byte bound.
    ///
    /// # Errors
    /// As [`Self::to_bytes`]; a payload over `max_bytes` is `LimitsExceeded`.
    pub fn to_bytes_within(
        &self,
        artifact_id: &str,
        max_bytes: usize,
    ) -> Result<Vec<u8>, RecalcReceiptArtifactError> {
        encode_parts_impl(&self.meta, artifact_id, Some(max_bytes))
    }

    /// Consume an artifact by recomputation.
    ///
    /// `expected_identity` is a receipt identity (hex) the consumer retained independently;
    /// when given, a consistently resealed receipt of another run is refused.
    ///
    /// # Errors
    /// Corruption, another major version, a derived stage reused in a fresh process, a table,
    /// counts, totals or identity that do not match the recomputed plan, or malformed
    /// declarations.
    ///
    /// The byte ceiling is the ambient memory limit (the active workflow's, or the untrusted-bytes default outside one) for bytes read without an execution context;
    /// a caller with a context reads through [`Self::from_bytes_in`], which raises it to the
    /// context's memory limit.
    pub fn from_bytes(
        bytes: &[u8],
        expected_identity: Option<&str>,
    ) -> Result<Self, RecalcReceiptArtifactError> {
        Self::from_bytes_within(
            bytes,
            expected_identity,
            crate::artifact_admission::artifact_byte_ceiling_ambient(),
        )
    }

    /// [`Self::from_bytes`] under the execution context: the byte ceiling is the context's
    /// memory limit, and the bytes are admitted against it for the decode.
    ///
    /// # Errors
    /// As [`Self::from_bytes`]; a decode refusal when the context cannot admit the bytes.
    pub fn from_bytes_in(
        bytes: &[u8],
        expected_identity: Option<&str>,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, RecalcReceiptArtifactError> {
        let _lease = crate::artifact_admission::admit_artifact(ctx, bytes)?;
        Self::from_bytes_within(
            bytes,
            expected_identity,
            crate::artifact_admission::artifact_byte_ceiling(ctx),
        )
    }

    /// [`Self::from_bytes_in`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` before they are read.
    ///
    /// # Errors
    /// As [`Self::from_bytes_in`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn from_bytes_expecting_in(
        bytes: &[u8],
        expected_identity: Option<&str>,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, RecalcReceiptArtifactError> {
        crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes_in(bytes, expected_identity, ctx)
        })
    }

    /// As [`Self::from_bytes`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::from_bytes`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn from_bytes_expecting(
        bytes: &[u8],
        expected_identity: Option<&str>,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, RecalcReceiptArtifactError> {
        crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes(bytes, expected_identity)
        })
    }

    /// [`Self::from_bytes`] under the caller's byte bound instead of the ambient memory limit.
    ///
    /// # Errors
    /// As [`Self::from_bytes`]; a file over `max_bytes` is `LimitsExceeded`.
    pub fn from_bytes_within(
        bytes: &[u8],
        expected_identity: Option<&str>,
        max_bytes: usize,
    ) -> Result<Self, RecalcReceiptArtifactError> {
        check(decode_parts_within(bytes, max_bytes)?, expected_identity, Some(max_bytes))
    }

    /// As [`Self::from_bytes_within`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::from_bytes_within`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn from_bytes_within_expecting(
        bytes: &[u8],
        expected_identity: Option<&str>,
        max_bytes: usize,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, RecalcReceiptArtifactError> {
        crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
            Self::from_bytes_within(bytes, expected_identity, max_bytes)
        })
    }
}

#[cfg(test)]
mod memory_limit_tests {
    use super::*;

    #[test]
    fn a_small_memory_limit_refuses_an_oversized_artifact() {
        let ctx =
            antecedent_core::ExecutionContext::production_default(0).with_memory_limit(Some(1024));
        assert!(RecalcReceiptArtifact::from_bytes_in(&[0_u8; 4096], None, &ctx).is_err());
    }
}

#[cfg(test)]
mod tests {
    use super::RecalcReceiptArtifactError as Error;

    /// The texts the hand-written enum produced before it shared the generator.
    #[test]
    fn the_variants_keep_their_historical_texts() {
        assert_eq!(
            Error::Decode("x".into()).to_string(),
            "recalc receipt artifact does not decode: x"
        );
        assert_eq!(
            Error::IdentityMismatch { field: "plan_identity" }.to_string(),
            "recalc_receipt.identity_mismatch: plan_identity changed"
        );
        assert_eq!(
            Error::FreshProcessReuse { stage: "law".into() }.to_string(),
            "recalc_receipt.fresh_process_reuse: stage law cannot be reused by a loaded receipt"
        );
        assert_eq!(
            Error::PlanMismatch { stage: "*".into(), field: "status" }.to_string(),
            "recalc_receipt.plan_mismatch: stage * status differs from the recomputed plan"
        );
        assert_eq!(
            Error::CountsInconsistent { stage: "law".into() }.to_string(),
            "recalc_receipt.counts_inconsistent: stage law counted work its status contradicts"
        );
        assert_eq!(
            Error::TotalsMismatch.to_string(),
            "recalc_receipt.totals_mismatch: stored totals differ from the per-stage counts"
        );
    }
}

#[cfg(test)]
mod retained_tests {
    use super::*;
    use crate::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};

    #[test]
    fn recalc_receipt_artifact_expecting_binds_the_retained_bytes() {
        let bytes: &[u8] = b"not an artifact";
        let retained = RetainedArtifactIdentity::of_bytes(bytes);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        // RecalcReceiptArtifact::from_bytes_expecting
        assert_eq!(
            format!(
                "{:?}",
                RecalcReceiptArtifact::from_bytes_expecting(bytes, None, &retained).err()
            ),
            format!("{:?}", RecalcReceiptArtifact::from_bytes(bytes, None).err()),
        );
        let refused =
            format!("{:?}", RecalcReceiptArtifact::from_bytes_expecting(bytes, None, &other).err());
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
        // RecalcReceiptArtifact::from_bytes_within_expecting
        assert_eq!(
            format!(
                "{:?}",
                RecalcReceiptArtifact::from_bytes_within_expecting(bytes, None, 1 << 20, &retained)
                    .err()
            ),
            format!("{:?}", RecalcReceiptArtifact::from_bytes_within(bytes, None, 1 << 20).err()),
        );
        let refused = format!(
            "{:?}",
            RecalcReceiptArtifact::from_bytes_within_expecting(bytes, None, 1 << 20, &other).err()
        );
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }

    #[test]
    fn recalc_receipt_artifact_expecting_binds_the_retained_bytes_with_a_context_refuses_other_bytes()
     {
        let bytes: &[u8] = b"not an artifact";
        let _retained = RetainedArtifactIdentity::of_bytes(bytes);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        let ctx = antecedent_core::ExecutionContext::production_default(0);
        let refused = RecalcReceiptArtifact::from_bytes_expecting_in(bytes, None, &other, &ctx)
            .err()
            .map(|error| format!("{error:?}"));
        let refused = refused.expect("other bytes are refused");
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }
}
