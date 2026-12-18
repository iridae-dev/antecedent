//! Stage model for selective recalculation.
//!
//! A causal workflow is a small directed graph of stages: declared inputs (graph, query,
//! regime, evidence, populations, data snapshot, row design, treatment grid,
//! learner/folds/RNG, external studies, utility) and derived stages (identification,
//! provider request, prior, score or fit artifact, law, decision). Every stage carries one
//! [`StageIdentity`], the BLAKE3 digest of its declared inputs and of the identities of the
//! stages it depends on. [`RecalcPlan::plan`] compares the identities of a previous and a
//! requested workflow and says, per stage, whether it can be [`StageStatus::Reused`], must be
//! [`StageStatus::Recomputed`], or is [`StageStatus::Refused`], always naming the dependency
//! that determined the status.
//!
//! This module decides and explains; it computes nothing. It adds no route: identification
//! and estimation stay in the prepared-study and causal-contract architecture, and a stage is
//! only ever reused when an artifact for it exists on the declared side of the process
//! boundary (see [`Boundary`] and [`ResumeContext`]).
//!
//! Besides the declared inputs, a workflow may declare typed standing inputs: the calibration
//! record an uncertainty statement rests on, the representation (model family and version),
//! the coupling between sampled streams, and the standing of each external provider (see
//! [`CalibrationInput`], [`RepresentationInput`], [`CouplingInput`], [`ProviderStandingInput`]).
//! A standing input is part of an effective identity only when it is declared, so a workflow
//! that declares none keeps the identities it always had; once declared, a change in any of them
//! flows to the law and the decision as a recomputation (or, when the input was removed, as a
//! withdrawal under [`Revalidation`]).
//!
//! Scope notes that matter to readers of a plan:
//!
//! - "Reused" never means "persistently cached". Within one process it names an artifact the
//!   caller still holds; across a process boundary it needs a portable fit, score, data
//!   snapshot or provider named in [`ResumeContext`]. An ordinary loaded result supplies none
//!   of them, so every derived stage is then recomputed or refused, never reused.
//! - Retargeting reuses frozen scores only when the estimator's retarget route is declared
//!   supported ([`RetargetSupport::Supported`]); otherwise a target change recomputes the
//!   score artifact, and an incompatible target is refused.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use crate::identity::CanonicalWriter;
use crate::named_variants;

mod standing;

pub use standing::{
    CalibrationInput, CouplingInput, ProviderStandingInput, RepresentationInput,
    STANDING_INPUT_VERSION,
};

/// Number of branches covered by the decision's fixed dependency prelude. It is no longer a
/// limit: a workflow may declare any number of branches, bounded only by the execution
/// context; the decision's edges to branches beyond this count follow the prelude.
#[deprecated(
    since = "3.2.0",
    note = "no longer a limit; the number of external branches is bounded by the execution context"
)]
pub const MAX_EXTERNAL_BRANCHES: u8 = 8;

/// Branches in the decision's fixed dependency prelude (see [`MAX_EXTERNAL_BRANCHES`]).
const PRELUDE_BRANCHES: u32 = 8;

const STAGE_IDENTITY_KEY: &str = "antecedent.recalc.stage_identity.v1";

/// BLAKE3 digest of a stage's declared dependency inputs.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct StageIdentity([u8; 32]);

impl StageIdentity {
    /// Identity of a stage that is not part of the workflow.
    pub const ABSENT: Self = Self([0; 32]);

    /// Digest `parts` under `label`. Each part is length-prefixed, so `["ab", "c"]` and
    /// `["a", "bc"]` differ.
    #[must_use]
    pub fn of(label: &str, parts: &[&[u8]]) -> Self {
        let mut hasher = CanonicalWriter::new(STAGE_IDENTITY_KEY);
        hasher.text(label).word(parts.len() as u64);
        for part in parts {
            hasher.bytes(part);
        }
        Self(hasher.finish())
    }

    /// Digest the same framed inputs as [`Self::of`], checking the caller's
    /// budget or cancellation between bounded hash updates.
    ///
    /// # Errors
    /// Propagates the caller's check error without publishing a partial identity.
    pub fn try_of<E>(
        label: &str,
        parts: &[&[u8]],
        mut check: impl FnMut() -> Result<(), E>,
    ) -> Result<Self, E> {
        let mut hasher = CanonicalWriter::new(STAGE_IDENTITY_KEY);
        hasher.try_bytes(label.as_bytes(), &mut check)?.word(parts.len() as u64);
        for part in parts {
            hasher.try_bytes(part, &mut check)?;
        }
        check()?;
        Ok(Self(hasher.finish()))
    }

    /// Raw digest bytes.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// An identity from raw digest bytes, for a consumer that retained one.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Parse the 64-character lowercase hex encoding written by [`Self::to_hex`].
    #[must_use]
    pub fn from_hex(text: &str) -> Option<Self> {
        crate::identity::digest_from_lower_hex(text).map(Self)
    }

    /// The three-state class of this identity against the one retained for the same
    /// artifact: equal is `still_valid`; a different identity, or none retained, asks for
    /// recomputation. A planner that keeps its own stage identities (discovery, counterfactual
    /// execution, callback replay) adapts onto the one classification through this.
    #[must_use]
    pub fn revalidation_since(&self, retained: Option<Self>) -> Revalidation {
        match retained {
            Some(previous) if previous == *self => Revalidation::StillValid,
            _ => Revalidation::Recompute,
        }
    }

    /// Whether this is [`Self::ABSENT`].
    #[must_use]
    pub fn is_absent(&self) -> bool {
        self.0 == [0; 32]
    }

    /// Lowercase hex encoding (64 characters).
    #[must_use]
    pub fn to_hex(&self) -> String {
        crate::identity::to_hex(&self.0)
    }
}

impl fmt::Display for StageIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// Ordinal of one external-study branch.
///
/// Branches order by ordinal, so within a stage family the canonical order is ascending
/// ordinal.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct Branch(u32);

impl Branch {
    /// The first branch, which every layout admits.
    pub const ZERO: Self = Self(0);

    /// Branch `index`; every `u8` ordinal is admitted (see [`Self::at`] for larger ones).
    #[must_use]
    #[allow(
        clippy::unnecessary_wraps,
        clippy::cast_lossless,
        reason = "the signature predates branches beyond the first eight; the widening is lossless"
    )]
    pub const fn new(index: u8) -> Option<Self> {
        Some(Self(index as u32))
    }

    /// The branch with ordinal `index`.
    #[must_use]
    pub const fn at(index: u32) -> Self {
        Self(index)
    }

    /// The branch ordinal.
    #[must_use]
    pub const fn ordinal(self) -> u32 {
        self.0
    }

    /// The branch ordinal, saturating at 255.
    #[must_use]
    #[deprecated(since = "3.2.0", note = "saturates at 255; use `ordinal`")]
    #[allow(clippy::cast_possible_truncation, reason = "guarded by the comparison")]
    pub const fn index(self) -> u8 {
        if self.0 < 256 { self.0 as u8 } else { u8::MAX }
    }
}

/// One stage of the workflow. The declaration order is a topological order.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub enum Stage {
    /// Input: the accepted graph.
    Graph,
    /// Input: the causal query.
    Query,
    /// Input: the intervention regime.
    Regime,
    /// Input: the evidence and observation contract.
    Evidence,
    /// Input: the source population.
    SourcePopulation,
    /// Input: the target population and its row weights.
    TargetPopulation,
    /// Input: the data snapshot.
    DataSnapshot,
    /// Input: the row design (complete-case rows, weights, partitions).
    RowDesign,
    /// Input: the treatment grid or levels the answer is requested on.
    TreatmentGrid,
    /// Input: learner, folds, and RNG.
    LearnerFoldsRng,
    /// Input: the utility declaration.
    Utility,
    /// Standing input: the calibration record an uncertainty statement rests on.
    Calibration,
    /// Standing input: the representation (model family and version) the artifacts use.
    Representation,
    /// Standing input: the coupling between sampled streams (shared noise, aligned draws).
    Coupling,
    /// Input: one external study.
    ExternalStudy(Branch),
    /// Standing input: the verification standing of one external provider.
    ProviderStanding(Branch),
    /// Derived: the provider request and version for one external study.
    ProviderRequest(Branch),
    /// Derived: the prior built from one external study and the evidence.
    Prior(Branch),
    /// Derived: prepared identification and compilation.
    Identification,
    /// Derived: score or fit artifact (frozen cross-fitted scores, or a portable fit).
    ScoreArtifact,
    /// Derived: the law (retargeted estimate) of the requested quantity.
    Law,
    /// Derived: the decision.
    Decision,
}

impl Stage {
    /// The stages that precede the branch families, in canonical order.
    const HEAD: [Self; 14] = [
        Self::Graph,
        Self::Query,
        Self::Regime,
        Self::Evidence,
        Self::SourcePopulation,
        Self::TargetPopulation,
        Self::DataSnapshot,
        Self::RowDesign,
        Self::TreatmentGrid,
        Self::LearnerFoldsRng,
        Self::Utility,
        Self::Calibration,
        Self::Representation,
        Self::Coupling,
    ];

    /// The stages that follow the branch families, in canonical order.
    const TAIL: [Self; 4] = [Self::Identification, Self::ScoreArtifact, Self::Law, Self::Decision];

    /// Every possible stage in topological order for the first eight branches.
    #[must_use]
    #[deprecated(since = "3.2.0", note = "covers only eight branches; use `Stage::universe`")]
    pub fn all() -> Vec<Self> {
        Self::universe(PRELUDE_BRANCHES)
    }

    /// The stages of a workflow with `branches` external branches (ordinals `0..branches`),
    /// in topological order: the fixed input stages, the external-study, provider-standing,
    /// provider-request and prior families in that order, each by ascending ordinal, then the
    /// derived stages.
    #[must_use]
    pub fn universe(branches: u32) -> Vec<Self> {
        let count = usize::try_from(branches).unwrap_or(usize::MAX);
        let mut stages = Vec::with_capacity(
            Self::HEAD
                .len()
                .saturating_add(count.saturating_mul(4))
                .saturating_add(Self::TAIL.len()),
        );
        stages.extend(Self::HEAD);
        let ordinals = || (0..branches).map(Branch);
        stages.extend(ordinals().map(Self::ExternalStudy));
        stages.extend(ordinals().map(Self::ProviderStanding));
        stages.extend(ordinals().map(Self::ProviderRequest));
        stages.extend(ordinals().map(Self::Prior));
        stages.extend(Self::TAIL);
        stages
    }

    /// The stage a label names, or `None`. A branch stage is `family.N` with `N` a decimal
    /// ordinal without sign or leading zeros that fits in 32 bits.
    #[must_use]
    pub fn from_label(label: &str) -> Option<Self> {
        if let Some((family, ordinal)) = label.split_once('.') {
            let bytes = ordinal.as_bytes();
            if bytes.is_empty()
                || !bytes.iter().all(u8::is_ascii_digit)
                || (bytes.len() > 1 && bytes[0] == b'0')
            {
                return None;
            }
            let branch = Branch(ordinal.parse().ok()?);
            return match family {
                "external_study" => Some(Self::ExternalStudy(branch)),
                "provider_standing" => Some(Self::ProviderStanding(branch)),
                "provider_request" => Some(Self::ProviderRequest(branch)),
                "prior" => Some(Self::Prior(branch)),
                _ => None,
            };
        }
        Self::HEAD.into_iter().chain(Self::TAIL).find(|stage| stage.label() == label)
    }

    /// Stable label, for example `external_study.1`.
    #[must_use]
    pub fn label(self) -> String {
        match self {
            Self::Graph => "graph".to_string(),
            Self::Query => "query".to_string(),
            Self::Regime => "regime".to_string(),
            Self::Evidence => "evidence".to_string(),
            Self::SourcePopulation => "source_population".to_string(),
            Self::TargetPopulation => "target_population".to_string(),
            Self::DataSnapshot => "data_snapshot".to_string(),
            Self::RowDesign => "row_design".to_string(),
            Self::TreatmentGrid => "treatment_grid".to_string(),
            Self::LearnerFoldsRng => "learner_folds_rng".to_string(),
            Self::Utility => "utility".to_string(),
            Self::Calibration => "calibration".to_string(),
            Self::Representation => "representation".to_string(),
            Self::Coupling => "coupling".to_string(),
            Self::ExternalStudy(b) => format!("external_study.{}", b.0),
            Self::ProviderStanding(b) => format!("provider_standing.{}", b.0),
            Self::ProviderRequest(b) => format!("provider_request.{}", b.0),
            Self::Prior(b) => format!("prior.{}", b.0),
            Self::Identification => "identification".to_string(),
            Self::ScoreArtifact => "score_artifact".to_string(),
            Self::Law => "law".to_string(),
            Self::Decision => "decision".to_string(),
        }
    }

    /// Whether this stage is a declared input rather than a computation.
    #[must_use]
    pub const fn is_input(self) -> bool {
        !matches!(
            self,
            Self::ProviderRequest(_)
                | Self::Prior(_)
                | Self::Identification
                | Self::ScoreArtifact
                | Self::Law
                | Self::Decision
        )
    }

    /// Whether this stage is a standing input: an input that enters an effective identity only
    /// when it is declared, so that workflows predating it keep their identities.
    #[must_use]
    pub const fn is_standing(self) -> bool {
        matches!(
            self,
            Self::Calibration | Self::Representation | Self::Coupling | Self::ProviderStanding(_)
        )
    }

    /// Declared dependency edges, in order. The first edge is the stage's primary dependency.
    ///
    /// The score artifact depends on the target population only when the estimator's
    /// retarget route is not declared supported: with a supported retarget the frozen scores
    /// are target-independent and only the law reads the target.
    ///
    /// The decision's edges cover only the branches below [`MAX_EXTERNAL_BRANCHES`]; a
    /// workflow may declare more.
    #[must_use]
    #[deprecated(
        since = "3.2.0",
        note = "omits the decision's edges to branches beyond the first eight; use `dependencies_in`"
    )]
    pub fn dependencies(self, retarget: RetargetSupport) -> Vec<Self> {
        match self {
            Self::Identification => vec![Self::Graph, Self::Query, Self::Regime, Self::Evidence],
            Self::ScoreArtifact => {
                let mut deps = vec![
                    Self::Identification,
                    Self::DataSnapshot,
                    Self::RowDesign,
                    Self::TreatmentGrid,
                    Self::LearnerFoldsRng,
                    Self::SourcePopulation,
                ];
                if retarget == RetargetSupport::NotDeclared {
                    deps.push(Self::TargetPopulation);
                }
                deps.push(Self::Representation);
                deps
            }
            Self::Law => {
                vec![Self::ScoreArtifact, Self::TargetPopulation, Self::Calibration, Self::Coupling]
            }
            Self::ProviderRequest(b) => {
                vec![
                    Self::ExternalStudy(b),
                    Self::Graph,
                    Self::Query,
                    Self::Regime,
                    Self::Evidence,
                    Self::SourcePopulation,
                    Self::TargetPopulation,
                    Self::TreatmentGrid,
                    Self::ProviderStanding(b),
                ]
            }
            Self::Prior(b) => {
                vec![
                    Self::ExternalStudy(b),
                    Self::Evidence,
                    Self::Graph,
                    Self::Query,
                    Self::Regime,
                    Self::SourcePopulation,
                    Self::TargetPopulation,
                    Self::TreatmentGrid,
                    Self::ProviderStanding(b),
                ]
            }
            Self::Decision => {
                let mut deps = vec![Self::Law, Self::Utility, Self::Calibration, Self::Coupling];
                for i in 0..PRELUDE_BRANCHES {
                    deps.push(Self::Prior(Branch(i)));
                    deps.push(Self::ProviderRequest(Branch(i)));
                }
                deps
            }
            _ => Vec::new(),
        }
    }

    /// Declared dependency edges of this stage in the workflows `declared`.
    ///
    /// Every stage but the decision has the edges of the legacy form. The decision has
    /// that form's edges first (the law, the utility, the calibration and coupling standing
    /// inputs, then the prior and provider request of each branch below
    /// [`MAX_EXTERNAL_BRANCHES`], declared or not), followed by the prior and provider
    /// request of every branch of a higher ordinal for which either stage is declared in any
    /// of `declared`, in ascending ordinal. A workflow with no such branch therefore has
    /// exactly the legacy edges. This is the replacement for the deprecated
    /// [`Self::dependencies`], which omits the edges of branches beyond the first eight.
    #[must_use]
    pub fn dependencies_in(
        self,
        retarget: RetargetSupport,
        declared: &[&StageIdentities],
    ) -> Vec<Self> {
        #[allow(deprecated, reason = "the legacy form is the prefix of this one")]
        let mut deps = self.dependencies(retarget);
        if self == Self::Decision {
            let mut higher = std::collections::BTreeSet::new();
            for workflow in declared {
                for stage in workflow.stages() {
                    if let Self::Prior(b) | Self::ProviderRequest(b) = stage
                        && b.0 >= PRELUDE_BRANCHES
                    {
                        higher.insert(b.0);
                    }
                }
            }
            for i in higher {
                deps.push(Self::Prior(Branch(i)));
                deps.push(Self::ProviderRequest(Branch(i)));
            }
        }
        deps
    }
}

impl fmt::Display for Stage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.label())
    }
}

/// The declared own-input digest of every stage that is part of a workflow.
///
/// A stage is part of a workflow exactly when an own digest was set for it. A stage's
/// effective identity also covers the effective identities of its dependencies (see
/// [`Self::effective`]).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct StageIdentities {
    own: BTreeMap<Stage, StageIdentity>,
}

impl StageIdentities {
    /// An empty workflow.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Declare `stage` with the digest of its own inputs.
    #[must_use]
    pub fn with(mut self, stage: Stage, own: StageIdentity) -> Self {
        self.own.insert(stage, own);
        self
    }

    /// Declare `stage` in place.
    pub fn set(&mut self, stage: Stage, own: StageIdentity) {
        self.own.insert(stage, own);
    }

    /// Declare the calibration standing input.
    pub fn set_calibration(&mut self, input: &CalibrationInput) {
        self.set(Stage::Calibration, input.identity());
    }

    /// Declare the representation standing input.
    #[deprecated(since = "3.1.0", note = "no supported use; removed in 4.0")]
    pub fn set_representation(&mut self, input: &RepresentationInput) {
        self.set(Stage::Representation, input.identity());
    }

    /// Declare the coupling standing input.
    pub fn set_coupling(&mut self, input: &CouplingInput) {
        self.set(Stage::Coupling, input.identity());
    }

    /// Declare the standing of the provider behind `branch`.
    pub fn set_provider_standing(&mut self, branch: Branch, input: &ProviderStandingInput) {
        self.set(Stage::ProviderStanding(branch), input.identity(branch));
    }

    /// The declared stages, in canonical (topological) order.
    pub fn stages(&self) -> impl Iterator<Item = Stage> + '_ {
        self.own.keys().copied()
    }

    /// Remove `stage` from the workflow.
    pub fn remove(&mut self, stage: Stage) {
        self.own.remove(&stage);
    }

    /// Whether `stage` is part of the workflow.
    #[must_use]
    pub fn contains(&self, stage: Stage) -> bool {
        self.own.contains_key(&stage)
    }

    /// The own-input digest of `stage` ([`StageIdentity::ABSENT`] when it is not declared).
    #[must_use]
    pub fn own(&self, stage: Stage) -> StageIdentity {
        self.own.get(&stage).copied().unwrap_or(StageIdentity::ABSENT)
    }

    /// Effective identity of every declared stage under `retarget`: the digest of the stage's
    /// label, its own digest, and the label and effective identity of each dependency edge
    /// (an undeclared dependency contributes [`StageIdentity::ABSENT`]).
    #[must_use]
    pub fn effective(&self, retarget: RetargetSupport) -> BTreeMap<Stage, StageIdentity> {
        let mut out: BTreeMap<Stage, StageIdentity> = BTreeMap::new();
        // The map iterates in canonical stage order, which is a topological order: every
        // dependency of a stage (including a decision's branch stages of any ordinal) sorts
        // before it, so its effective identity is already in `out`.
        for (&stage, own) in &self.own {
            let mut parts: Vec<Vec<u8>> = vec![own.0.to_vec()];
            for dep in stage.dependencies_in(retarget, &[self]) {
                // An undeclared standing input contributes nothing, so a workflow that
                // never declared one keeps the effective identities it had before.
                if dep.is_standing() && !self.own.contains_key(&dep) {
                    continue;
                }
                let id = out.get(&dep).copied().unwrap_or(StageIdentity::ABSENT);
                parts.push(dep.label().into_bytes());
                parts.push(id.0.to_vec());
            }
            let refs: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
            out.insert(stage, StageIdentity::of(&stage.label(), &refs));
        }
        out
    }
}

/// Whether the estimator's frozen-score row-weight retarget route is supported.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RetargetSupport {
    /// Supported: a compatible target-weight change reweights frozen scores without a refit.
    Supported,
    /// Not declared supported: a target change recomputes the score artifact.
    NotDeclared,
    /// The requested weights are not a supported function of the adjustment set: a target
    /// change is refused.
    Incompatible,
}

/// Whether the requested treatment grid or operation is inside the declared route.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RequestSupport {
    /// On the declared grid and operation set.
    OnGrid,
    /// Off the declared grid.
    OffGrid {
        /// A separately supported route that serves the request, when one exists.
        supported_route: Option<Arc<str>>,
    },
    /// An operation the declared route does not support.
    Unsupported {
        /// A separately supported route that serves the request, when one exists.
        supported_route: Option<Arc<str>>,
    },
}

/// What a fresh process was handed to resume with.
///
/// An ordinary loaded result supplies none of these (all `false`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
// Independent availability flags; a state enum would not model their combinations.
#[allow(
    clippy::struct_excessive_bools,
    reason = "each flag is an independent switch of the record; they do not form a state machine"
)]
pub struct ResumeContext {
    /// A portable fitted predictor is available.
    pub portable_fit: bool,
    /// Portable frozen scores are available.
    pub portable_scores: bool,
    /// The portable scores bind the unchanged snapshot identity, without supplying its data.
    pub scores_snapshot_bound: bool,
    /// A compatible data snapshot was supplied.
    pub supplied_data: bool,
    /// A compatible provider (callback) was supplied.
    pub supplied_provider: bool,
}

/// Which side of a process boundary the plan is made on.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Boundary {
    /// The previous run's artifacts are still held in this process.
    InProcess,
    /// A fresh process holding only what [`ResumeContext`] names.
    FreshProcess(ResumeContext),
}

/// The declared capabilities a plan is made under.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecalcCapabilities {
    /// Retarget support of the estimator.
    pub retarget: RetargetSupport,
    /// Whether the request is inside the declared route.
    pub request: RequestSupport,
    /// Process boundary.
    pub boundary: Boundary,
}

impl RecalcCapabilities {
    /// In-process, on-grid, with the given retarget support.
    #[must_use]
    pub const fn in_process(retarget: RetargetSupport) -> Self {
        Self { retarget, request: RequestSupport::OnGrid, boundary: Boundary::InProcess }
    }

    /// Fresh process with `resume`, on-grid, with the given retarget support.
    #[must_use]
    pub const fn fresh_process(retarget: RetargetSupport, resume: ResumeContext) -> Self {
        Self { retarget, request: RequestSupport::OnGrid, boundary: Boundary::FreshProcess(resume) }
    }
}

/// How a stage's own input or a dependency changed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChangeKind {
    /// Present now, absent before.
    Added,
    /// Present before, absent now.
    Removed,
    /// Present in both with a different identity.
    Modified,
}

/// The one three-state classification of anything that rests on recalculation inputs: a
/// stage artifact, a claim, a ledger result, a cached query result.
///
/// Every other reuse vocabulary (planner statuses, ledger standings, claim freshness,
/// discovery and counterfactual stage receipts, callback replay plans) adapts onto this enum.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub enum Revalidation {
    /// Nothing it rests on changed.
    StillValid,
    /// An input changed but a successor exists: recompute it.
    Recompute,
    /// An input it cannot do without is gone: it must not be used.
    Withdrawn,
}

named_variants! {
    Revalidation {
        StillValid => "still_valid",
        Recompute => "recompute",
        Withdrawn => "withdrawn",
    }
}

impl Revalidation {
    /// The more severe of two classes (`withdrawn` over `recompute` over `still_valid`).
    #[must_use]
    pub fn worst(self, other: Self) -> Self {
        self.max(other)
    }
}

impl ChangeKind {
    /// The class an input change of this kind gives its dependents: an input that is gone is a
    /// withdrawal, any other change asks for recomputation.
    #[must_use]
    pub const fn revalidation(self) -> Revalidation {
        match self {
            Self::Removed => Revalidation::Withdrawn,
            Self::Added | Self::Modified => Revalidation::Recompute,
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Added => "added",
            Self::Removed => "removed",
            Self::Modified => "modified",
        }
    }
}

/// The dependency that forced a recomputation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChangedDependency {
    /// The stage's own declared input changed.
    Own {
        /// The stage (this stage).
        stage: Stage,
        /// How it changed.
        change: ChangeKind,
    },
    /// An upstream stage changed.
    Upstream {
        /// The direct dependency that carried the change (first changed edge).
        via: Stage,
        /// The stage whose own input actually changed.
        origin: Stage,
        /// How the origin changed.
        change: ChangeKind,
    },
    /// Nothing changed, but the artifact does not exist in this fresh process.
    FreshProcess,
}

/// A dependency a fresh process cannot supply.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MissingDependency {
    /// A portable fitted predictor (and no scores or data to rebuild one).
    Fit,
    /// A compatible data snapshot.
    Data,
    /// A compatible provider (the external callback).
    Provider,
}

/// Why a stage was refused.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RefusalReason {
    /// A dependency the fresh process was not given.
    Unavailable {
        /// What is missing.
        missing: MissingDependency,
    },
    /// The treatment request is off the declared grid.
    OffGrid {
        /// A separately supported route that serves the request, when one exists.
        supported_route: Option<Arc<str>>,
    },
    /// The requested operation is outside the declared route.
    Unsupported {
        /// A separately supported route that serves the request, when one exists.
        supported_route: Option<Arc<str>>,
    },
    /// The target weights are not a supported function of the adjustment set.
    RetargetIncompatible,
    /// A dependency was refused.
    Blocked {
        /// The first refused dependency.
        by: Stage,
    },
}

impl RefusalReason {
    /// Plain refusal detail literal, `<namespace>.<snake_case>`.
    #[must_use]
    pub const fn detail(&self) -> &'static str {
        match self {
            Self::Unavailable { missing: MissingDependency::Fit } => {
                crate::reason_details::recalc::UNAVAILABLE_FIT
            }
            Self::Unavailable { missing: MissingDependency::Data } => {
                crate::reason_details::recalc::UNAVAILABLE_DATA
            }
            Self::Unavailable { missing: MissingDependency::Provider } => {
                crate::reason_details::recalc::UNAVAILABLE_PROVIDER
            }
            Self::OffGrid { .. } => crate::reason_details::recalc::OFF_GRID_REQUEST,
            Self::Unsupported { .. } => crate::reason_details::recalc::UNSUPPORTED_REQUEST,
            Self::RetargetIncompatible => crate::reason_details::recalc::RETARGET_INCOMPATIBLE,
            Self::Blocked { .. } => crate::reason_details::recalc::BLOCKED_BY_REFUSED_DEPENDENCY,
        }
    }

    /// Registered reason code the refusal maps to.
    #[must_use]
    pub const fn reason_code(&self) -> &'static str {
        match self {
            Self::Unavailable { missing: MissingDependency::Provider } => {
                "external_capability_missing"
            }
            Self::Unavailable { .. } => "score_table_unavailable",
            Self::OffGrid { .. } | Self::Unsupported { .. } => "route_not_supported",
            Self::RetargetIncompatible => "construction_not_supported",
            Self::Blocked { .. } => "not_executed",
        }
    }
}

/// Per-stage outcome of a plan.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StageStatus {
    /// The stage's artifact is valid as it is.
    Reused {
        /// The dependency whose unchanged identity supported reuse: the stage itself for an
        /// input, otherwise its primary (first declared) dependency.
        dependency: Stage,
    },
    /// The stage must be recomputed.
    Recomputed {
        /// What forced it.
        because: ChangedDependency,
    },
    /// The stage cannot be served.
    Refused {
        /// Why.
        reason: RefusalReason,
    },
}

impl StageStatus {
    /// The three-state class of this status: reuse is `still_valid`; a recomputation is
    /// `recompute`, unless the change that forced it removed an input (`withdrawn`); a refused
    /// stage cannot be served and is `withdrawn`.
    #[must_use]
    pub const fn revalidation(&self) -> Revalidation {
        match self {
            Self::Reused { .. } => Revalidation::StillValid,
            Self::Recomputed { because } => match because {
                ChangedDependency::Own { change, .. }
                | ChangedDependency::Upstream { change, .. } => (*change).revalidation(),
                ChangedDependency::FreshProcess => Revalidation::Recompute,
            },
            Self::Refused { .. } => Revalidation::Withdrawn,
        }
    }

    /// `reused`, `recomputed`, or `refused`.
    #[must_use]
    pub const fn tag(&self) -> &'static str {
        match self {
            Self::Reused { .. } => "reused",
            Self::Recomputed { .. } => "recomputed",
            Self::Refused { .. } => "refused",
        }
    }
}

impl fmt::Display for ChangedDependency {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Own { stage, change } => write!(f, "own:{stage}:{}", change.as_str()),
            Self::Upstream { via, origin, change } => {
                write!(f, "upstream:{via}<-{origin}:{}", change.as_str())
            }
            Self::FreshProcess => f.write_str("fresh_process"),
        }
    }
}

impl fmt::Display for RefusalReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.detail())?;
        match self {
            Self::OffGrid { supported_route: Some(route) }
            | Self::Unsupported { supported_route: Some(route) } => write!(f, "[{route}]"),
            Self::Blocked { by } => write!(f, "[{by}]"),
            _ => Ok(()),
        }
    }
}

impl fmt::Display for StageStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Reused { dependency } => write!(f, "reused({dependency})"),
            Self::Recomputed { because } => write!(f, "recomputed({because})"),
            Self::Refused { reason } => write!(f, "refused({reason})"),
        }
    }
}

/// One row of a plan.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StageEntry {
    /// The stage.
    pub stage: Stage,
    /// Its status.
    pub status: StageStatus,
    /// Its effective identity in the requested workflow.
    pub identity: StageIdentity,
}

/// A named operation in a dependency-ordered recalculation graph.
#[doc(hidden)]
pub struct NodeStage<'a> {
    /// A stable ID for matching the retained operation.
    pub id: &'a str,
    /// The identity of its own declared inputs, including any external revision or content.
    pub own: StageIdentity,
    /// IDs of the operations it reads, in input order.
    pub dependencies: &'a [String],
}

/// The work performed for a named node of a recalculated graph.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum NodeRecalcStatus {
    /// The retained law was reused.
    Reused,
    /// The node was evaluated again.
    Recomputed {
        /// The node whose own declaration changed.
        origin: String,
        /// The direct input that carried the change, when the origin is upstream.
        via: Option<String>,
        /// How the origin changed.
        change: ChangeKind,
    },
}

/// One row of a graph's recalculation receipt.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NodeRecalcEntry {
    /// The requested node ID.
    pub id: String,
    /// Whether its retained value was used or the operation ran.
    pub status: NodeRecalcStatus,
    /// Identity of the requested node's own inputs and all upstream dependencies.
    pub identity: StageIdentity,
}

/// Which change decides a stage that rests on several changed inputs.
///
/// Every rule agrees on plans where no input was removed. A recorded plan replays under the
/// rule it was planned with: a receipt from before [`Self::RemovalFirst`] replays under
/// [`Self::FirstChange`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash, Ord, PartialOrd)]
#[non_exhaustive]
pub enum PlannerRule {
    /// The stage's own change, else its first changed dependency in declared order. A
    /// numerical change listed before a removed input hides the removal, so the stage reads
    /// as recomputed where it should be withdrawn. Kept only to replay plans recorded under it.
    FirstChange,
    /// As [`Self::FirstChange`], except that a removed input anywhere among the stage's own
    /// change and its dependencies decides it: a stage resting on an input that is gone is
    /// withdrawn, whatever else changed.
    #[default]
    RemovalFirst,
}

impl PlannerRule {
    /// Stable wire name (`first_change`, `removal_first`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FirstChange => "first_change",
            Self::RemovalFirst => "removal_first",
        }
    }

    /// The rule a wire name spells.
    #[must_use]
    pub fn from_wire(name: &str) -> Option<Self> {
        match name {
            "first_change" => Some(Self::FirstChange),
            "removal_first" => Some(Self::RemovalFirst),
            _ => None,
        }
    }
}

/// Per-stage reuse, recompute, or refuse table for a requested workflow.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecalcPlan {
    entries: Vec<StageEntry>,
}

impl RecalcPlan {
    /// Plan `requested` against `previous` under `capabilities`.
    ///
    /// Stages are visited in topological order; only stages declared in `requested` appear.
    /// See the module docs and [`StageStatus`] for the rules; in a fresh process
    /// ([`Boundary::FreshProcess`]) no derived stage is ever reused except a score artifact
    /// backed by portable scores, a stage whose artifact is missing is refused with
    /// [`RefusalReason::Unavailable`] when its inputs were not supplied, and recomputed
    /// otherwise.
    #[must_use]
    pub fn plan(
        previous: &StageIdentities,
        requested: &StageIdentities,
        capabilities: &RecalcCapabilities,
    ) -> Self {
        Self::plan_with_rule(previous, requested, capabilities, PlannerRule::RemovalFirst)
    }

    /// [`Self::plan`] under an explicit [`PlannerRule`]: the rule a recorded plan was made
    /// with, so a receipt replays exactly as it was planned. New plans use
    /// [`PlannerRule::RemovalFirst`].
    #[must_use]
    pub fn plan_with_rule(
        previous: &StageIdentities,
        requested: &StageIdentities,
        capabilities: &RecalcCapabilities,
        rule: PlannerRule,
    ) -> Self {
        let mut planner = Planner {
            previous,
            requested,
            caps: capabilities,
            statuses: BTreeMap::new(),
            walk: ChangeWalk::new(rule),
        };
        let identities = requested.effective(capabilities.retarget);
        let mut entries = Vec::new();
        for stage in requested.stages() {
            let status = planner.decide(stage);
            planner.record(stage, status.clone());
            let identity = identities.get(&stage).copied().unwrap_or(StageIdentity::ABSENT);
            entries.push(StageEntry { stage, status, identity });
        }
        Self { entries }
    }

    /// Plan a named graph in topological order against node values held by the caller.
    ///
    /// # Errors
    /// The ID of a repeated node or an input that does not precede its consumer.
    #[doc(hidden)]
    pub fn plan_nodes<'a>(
        previous: &BTreeMap<&str, StageIdentity>,
        requested: impl IntoIterator<Item = NodeStage<'a>>,
    ) -> Result<Vec<NodeRecalcEntry>, &'a str> {
        let mut entries = Vec::new();
        let mut identities: BTreeMap<&str, StageIdentity> = BTreeMap::new();
        let mut walk = ChangeWalk::new(PlannerRule::RemovalFirst);
        for node in requested {
            let mut parts = vec![node.own.as_bytes().as_slice()];
            for dep in node.dependencies.iter().map(String::as_str) {
                let identity = identities.get(dep).ok_or(dep)?;
                parts.push(dep.as_bytes());
                parts.push(identity.as_bytes());
            }
            let identity = StageIdentity::of(node.id, &parts);
            if identities.insert(node.id, identity).is_some() {
                return Err(node.id);
            }
            let own = own_change(previous.get(node.id).copied(), Some(node.own));
            let deps = node.dependencies.iter().map(String::as_str);
            let status = match walk.select(node.id, own, deps, |_| false) {
                Some(change) => {
                    walk.record(node.id, change.origin, change.kind);
                    NodeRecalcStatus::Recomputed {
                        origin: change.origin.to_owned(),
                        via: change.via.map(str::to_owned),
                        change: change.kind,
                    }
                }
                None => NodeRecalcStatus::Reused,
            };
            entries.push(NodeRecalcEntry { id: node.id.to_owned(), status, identity });
        }
        Ok(entries)
    }

    /// Rows in topological order.
    #[must_use]
    pub fn entries(&self) -> &[StageEntry] {
        &self.entries
    }

    /// Status of `stage`, when it is part of the requested workflow.
    #[must_use]
    pub fn status(&self, stage: Stage) -> Option<&StageStatus> {
        self.entry(stage).map(|e| &e.status)
    }

    /// The row of `stage`. Rows are kept in canonical stage order, so the lookup is a binary
    /// search rather than a scan.
    fn entry(&self, stage: Stage) -> Option<&StageEntry> {
        self.entries.binary_search_by(|e| e.stage.cmp(&stage)).ok().map(|i| &self.entries[i])
    }

    /// Three-state class of `stage`, when it is part of the requested workflow.
    #[must_use]
    pub fn revalidation(&self, stage: Stage) -> Option<Revalidation> {
        self.status(stage).map(StageStatus::revalidation)
    }

    /// Effective identity of `stage` in the requested workflow.
    #[must_use]
    pub fn identity(&self, stage: Stage) -> Option<StageIdentity> {
        self.entry(stage).map(|e| e.identity)
    }

    /// Stages with status `reused`.
    #[must_use]
    pub fn reused(&self) -> Vec<Stage> {
        self.with_tag("reused")
    }

    /// Stages with status `recomputed`.
    #[must_use]
    pub fn recomputed(&self) -> Vec<Stage> {
        self.with_tag("recomputed")
    }

    /// Stages with status `refused`.
    #[must_use]
    pub fn refused(&self) -> Vec<Stage> {
        self.with_tag("refused")
    }

    /// Recomputed stages that are computations, not declared inputs.
    #[must_use]
    pub fn recomputed_computations(&self) -> Vec<Stage> {
        self.recomputed().into_iter().filter(|s| !s.is_input()).collect()
    }

    /// The first refused stage and its reason.
    #[must_use]
    pub fn first_refusal(&self) -> Option<(Stage, RefusalReason)> {
        self.entries.iter().find_map(|e| match &e.status {
            StageStatus::Refused { reason } => Some((e.stage, reason.clone())),
            _ => None,
        })
    }

    /// Whether the plan holds no refused stage.
    #[must_use]
    pub fn is_executable(&self) -> bool {
        self.first_refusal().is_none()
    }

    /// Canonical digest of the whole table (stage, status, identity).
    #[must_use]
    pub fn canonical_identity(&self) -> StageIdentity {
        let parts: Vec<Vec<u8>> = self
            .entries
            .iter()
            .flat_map(|e| {
                [
                    e.stage.label().into_bytes(),
                    e.status.to_string().into_bytes(),
                    e.identity.0.to_vec(),
                ]
            })
            .collect();
        let refs: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
        StageIdentity::of("recalc_plan", &refs)
    }

    fn with_tag(&self, tag: &str) -> Vec<Stage> {
        self.entries.iter().filter(|e| e.status.tag() == tag).map(|e| e.stage).collect()
    }
}

fn own_change(
    previous: Option<StageIdentity>,
    requested: Option<StageIdentity>,
) -> Option<ChangeKind> {
    match (previous, requested) {
        (None, Some(_)) => Some(ChangeKind::Added),
        (Some(previous), Some(requested)) if previous != requested => Some(ChangeKind::Modified),
        _ => None,
    }
}

struct DependencyChange<K> {
    origin: K,
    via: Option<K>,
    kind: ChangeKind,
}

/// Propagate the deciding change from each input to its consumers in dependency order.
struct ChangeWalk<K> {
    rule: PlannerRule,
    changed: BTreeMap<K, (K, ChangeKind)>,
}

impl<K: Copy + Ord> ChangeWalk<K> {
    fn new(rule: PlannerRule) -> Self {
        Self { rule, changed: BTreeMap::new() }
    }

    fn record(&mut self, stage: K, origin: K, kind: ChangeKind) {
        self.changed.insert(stage, (origin, kind));
    }

    fn select(
        &self,
        stage: K,
        own: Option<ChangeKind>,
        deps: impl IntoIterator<Item = K>,
        removed: impl Fn(K) -> bool,
    ) -> Option<DependencyChange<K>> {
        let own = own.map(|kind| DependencyChange { origin: stage, via: None, kind });
        let upstream = deps.into_iter().filter_map(|dep| {
            let (origin, kind) = self
                .changed
                .get(&dep)
                .copied()
                .or_else(|| removed(dep).then_some((dep, ChangeKind::Removed)))?;
            Some(DependencyChange { origin, via: Some(dep), kind })
        });
        let mut first = None;
        for change in own.into_iter().chain(upstream) {
            if self.rule == PlannerRule::RemovalFirst && change.kind == ChangeKind::Removed {
                return Some(change);
            }
            first.get_or_insert(change);
        }
        first
    }
}

struct Planner<'a> {
    previous: &'a StageIdentities,
    requested: &'a StageIdentities,
    caps: &'a RecalcCapabilities,
    statuses: BTreeMap<Stage, StageStatus>,
    walk: ChangeWalk<Stage>,
}

impl Planner<'_> {
    fn record(&mut self, stage: Stage, status: StageStatus) {
        if let StageStatus::Recomputed { because } = status {
            match because {
                ChangedDependency::Own { stage: own, change } => {
                    self.walk.record(stage, own, change);
                }
                ChangedDependency::Upstream { origin, change, .. } => {
                    self.walk.record(stage, origin, change);
                }
                ChangedDependency::FreshProcess => {}
            }
        }
        self.statuses.insert(stage, status);
    }

    fn decide(&self, stage: Stage) -> StageStatus {
        let deps = stage.dependencies_in(self.caps.retarget, &[self.previous, self.requested]);
        if let Some(reason) = self.request_refusal(stage) {
            return StageStatus::Refused { reason };
        }
        let resume = match self.caps.boundary {
            Boundary::FreshProcess(resume) => Some(resume),
            Boundary::InProcess => None,
        };
        if let Some(resume) = resume
            && let Some(status) = self.fresh_status(stage, &deps, resume)
        {
            return status;
        }
        if let Some(by) = self.refused_dependency(&deps, None) {
            return StageStatus::Refused { reason: RefusalReason::Blocked { by } };
        }
        if stage == Stage::Law
            && self.caps.retarget == RetargetSupport::Incompatible
            && self.walk.changed.contains_key(&Stage::TargetPopulation)
        {
            return StageStatus::Refused { reason: RefusalReason::RetargetIncompatible };
        }
        let status = self.by_change(stage, &deps);
        if resume.is_some() && !stage.is_input() && matches!(status, StageStatus::Reused { .. }) {
            return StageStatus::Recomputed { because: ChangedDependency::FreshProcess };
        }
        status
    }

    fn request_refusal(&self, stage: Stage) -> Option<RefusalReason> {
        if stage != Stage::TreatmentGrid {
            return None;
        }
        match &self.caps.request {
            RequestSupport::OnGrid => None,
            RequestSupport::OffGrid { supported_route } => {
                Some(RefusalReason::OffGrid { supported_route: supported_route.clone() })
            }
            RequestSupport::Unsupported { supported_route } => {
                Some(RefusalReason::Unsupported { supported_route: supported_route.clone() })
            }
        }
    }

    fn own_change(&self, stage: Stage) -> Option<ChangeKind> {
        own_change(self.previous.own.get(&stage).copied(), self.requested.own.get(&stage).copied())
    }

    fn by_change(&self, stage: Stage, deps: &[Stage]) -> StageStatus {
        let change = self.walk.select(stage, self.own_change(stage), deps.iter().copied(), |dep| {
            self.previous.contains(dep) && !self.requested.contains(dep)
        });
        match change {
            Some(DependencyChange { origin, via: Some(via), kind }) => StageStatus::Recomputed {
                because: ChangedDependency::Upstream { via, origin, change: kind },
            },
            Some(DependencyChange { via: None, kind, .. }) => {
                StageStatus::Recomputed { because: ChangedDependency::Own { stage, change: kind } }
            }
            None => StageStatus::Reused { dependency: deps.first().copied().unwrap_or(stage) },
        }
    }

    fn refused_dependency(&self, deps: &[Stage], skip: Option<Stage>) -> Option<Stage> {
        deps.iter().copied().find(|dep| {
            Some(*dep) != skip
                && matches!(self.statuses.get(dep), Some(StageStatus::Refused { .. }))
        })
    }

    fn fresh_status(
        &self,
        stage: Stage,
        deps: &[Stage],
        resume: ResumeContext,
    ) -> Option<StageStatus> {
        let unavailable =
            |missing| StageStatus::Refused { reason: RefusalReason::Unavailable { missing } };
        match stage {
            Stage::DataSnapshot
                if !(resume.supplied_data
                    || resume.portable_scores
                        && resume.scores_snapshot_bound
                        && self.previous.contains(Stage::DataSnapshot)
                        && self.own_change(Stage::DataSnapshot).is_none()) =>
            {
                Some(unavailable(MissingDependency::Data))
            }
            Stage::ProviderRequest(_) if !resume.supplied_provider => {
                Some(unavailable(MissingDependency::Provider))
            }
            Stage::ScoreArtifact => Some(self.fresh_scores(deps, resume)),
            _ => None,
        }
    }

    /// Score artifact in a fresh process: reusable only as portable scores whose identity is
    /// unchanged; rebuilt from supplied data otherwise; refused when neither exists.
    fn fresh_scores(&self, deps: &[Stage], resume: ResumeContext) -> StageStatus {
        if let Some(by) = self.refused_dependency(deps, Some(Stage::DataSnapshot)) {
            return StageStatus::Refused { reason: RefusalReason::Blocked { by } };
        }
        // A data snapshot that differs from the one the scores were frozen on, or that the
        // scores were frozen without, is a change even when the snapshot stage itself is
        // refused (so it never entered the changed set): the frozen scores do not describe
        // that data and cannot be claimed reused.
        if !resume.supplied_data && self.own_change(Stage::DataSnapshot).is_some() {
            return StageStatus::Refused {
                reason: RefusalReason::Unavailable { missing: MissingDependency::Data },
            };
        }
        let by_change = self.by_change(Stage::ScoreArtifact, deps);
        let unchanged = matches!(by_change, StageStatus::Reused { .. });
        if unchanged && resume.portable_scores {
            return by_change;
        }
        if resume.supplied_data {
            return if unchanged {
                StageStatus::Recomputed { because: ChangedDependency::FreshProcess }
            } else {
                by_change
            };
        }
        let missing = if resume.portable_fit || resume.portable_scores {
            MissingDependency::Data
        } else {
            MissingDependency::Fit
        };
        StageStatus::Refused { reason: RefusalReason::Unavailable { missing } }
    }
}
