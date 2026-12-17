//! Mechanism versions, revisions and the lineage that holds them.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use antecedent_core::{CanonicalWriter, SemanticDigest};

use super::{MechanismRevisionRefusal, Refusals};
use crate::mechanism_composition::{
    LatentCauseDeclaration, MECHANISM_VALUE_FUNCTIONAL, MechanismDeclaration, MechanismOriginKind,
};
use crate::quantity::{QuantityRole, ScientificQuantity};

/// Version word written into the identity of a version and of a lineage.
pub const MECHANISM_REVISION_VERSION: u64 = 1;

macro_rules! refuse {
    ($code:literal, $detail:ident, $subject:expr, $remedy:literal) => {
        MechanismRevisionRefusal::new(
            antecedent_core::reason_code!($code),
            antecedent_core::reason_details::mechanism_revision::$detail,
            $subject,
            $remedy,
        )
    };
}
pub(super) use refuse;

/// Content identity of one mechanism version: a digest of its declaration's interface
/// (output and parent coordinates, origin, fit and evidence identities, conditioning and
/// shared latent causes), the identities of the versions it descends from and the
/// operation that produced it. The display label of a quantity is not part of it.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct MechanismVersionId(SemanticDigest);

impl MechanismVersionId {
    /// Wrap a digest.
    #[must_use]
    pub const fn from_digest(digest: SemanticDigest) -> Self {
        Self(digest)
    }

    /// The underlying digest.
    #[must_use]
    pub const fn digest(&self) -> SemanticDigest {
        self.0
    }

    /// The 32 canonical bytes.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        self.0.as_bytes()
    }

    /// Lowercase hex spelling (64 characters).
    #[must_use]
    pub fn to_hex(&self) -> String {
        self.0.to_hex()
    }

    /// Parse the hex spelling written by [`Self::to_hex`].
    #[must_use]
    pub fn from_hex(text: &str) -> Option<Self> {
        antecedent_core::digest_from_hex(text.trim())
            .map(|bytes| Self(SemanticDigest::from_bytes(bytes)))
    }
}

impl fmt::Display for MechanismVersionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0.to_hex())
    }
}

/// The context a mechanism is fitted in: its population and its regime.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct RevisionContext {
    /// Population identity.
    pub population_id: String,
    /// Regime (intervention) identity.
    pub regime_id: String,
}

impl RevisionContext {
    /// The context of a quantity.
    #[must_use]
    pub fn of(quantity: &ScientificQuantity) -> Self {
        Self {
            population_id: quantity.population_id.clone(),
            regime_id: quantity.regime_id.clone(),
        }
    }
}

/// Whether a result's identification rests on the mechanisms of a lineage.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum RevisionRoute {
    /// Identified from the graph alone: no mechanism enters the identification, so the
    /// lineage is not part of its identity.
    GraphIdentified,
    /// Identified conditional on fitted mechanisms: the lineage is part of its identity.
    ModelConditional,
}

/// What a revision does to a mechanism.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[non_exhaustive]
pub enum RevisionOperation {
    /// A first version of a mechanism, with no parent.
    Introduce,
    /// A new fit of a live version under the same variable and context. The refitted
    /// version is superseded by the result.
    Refit,
    /// A version for another context, derived from a live version. The parent stays
    /// live.
    Specialize {
        /// The context the specialization is for.
        context: RevisionContext,
    },
    /// A second live version of the same variable and context, declared as an
    /// alternative to a live version.
    AddAlternative,
    /// One version replacing several live versions of one quantity. The merged versions
    /// are superseded by the result.
    Merge {
        /// The versions merged (two or more, all live, one output coordinate).
        parents: Vec<MechanismVersionId>,
    },
    /// A live version is replaced by another live version of the same variable. No
    /// version is created.
    Supersede {
        /// The version that replaces it.
        by: MechanismVersionId,
    },
    /// A live version is retired. No version is created; dependent results are
    /// withdrawn.
    Retire,
}

impl RevisionOperation {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Introduce => "introduce",
            Self::Refit => "refit",
            Self::Specialize { .. } => "specialize",
            Self::AddAlternative => "add_alternative",
            Self::Merge { .. } => "merge",
            Self::Supersede { .. } => "supersede",
            Self::Retire => "retire",
        }
    }

    /// Whether the operation creates a version.
    #[must_use]
    #[deprecated(since = "3.1.0", note = "no supported use; removed in 4.0")]
    pub const fn creates_version(&self) -> bool {
        !matches!(self, Self::Supersede { .. } | Self::Retire)
    }

    fn write(&self, w: &mut CanonicalWriter) {
        w.text(self.as_str());
        match self {
            Self::Specialize { context } => {
                w.text(&context.population_id).text(&context.regime_id);
            }
            Self::Merge { parents } => {
                w.digest_set(parents.iter().map(|p| *p.as_bytes()).collect());
            }
            Self::Supersede { by } => {
                w.bytes(by.as_bytes());
            }
            Self::Introduce | Self::Refit | Self::AddAlternative | Self::Retire => {}
        }
    }
}

/// Where a version stands in its lineage.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[non_exhaustive]
pub enum VersionStatus {
    /// Available: dependent results may rest on it.
    Live,
    /// Replaced by a successor: results resting on it are recomputed.
    Superseded {
        /// The successor.
        by: MechanismVersionId,
    },
    /// Retired: results resting on it are withdrawn and it is never a parent of a new
    /// revision.
    Retired,
}

impl VersionStatus {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Live => "live",
            Self::Superseded { .. } => "superseded",
            Self::Retired => "retired",
        }
    }
}

/// One version of a mechanism.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MechanismVersion {
    /// Content identity (see [`mechanism_version_id`]).
    pub id: MechanismVersionId,
    /// The mechanism's declaration.
    pub declaration: MechanismDeclaration,
    /// Versions it descends from, sorted and distinct.
    pub parents: Vec<MechanismVersionId>,
    /// The operation that created it.
    pub operation: RevisionOperation,
    /// Where it stands now.
    pub status: VersionStatus,
}

impl MechanismVersion {
    /// The context its output is fitted in.
    #[must_use]
    pub fn context(&self) -> RevisionContext {
        RevisionContext::of(&self.declaration.output)
    }

    /// The variable and context it fills.
    #[must_use]
    pub fn slot(&self) -> (String, RevisionContext) {
        (self.declaration.output.variable_id.clone(), self.context())
    }
}

fn role_tag(role: QuantityRole) -> u64 {
    match role {
        QuantityRole::Treatment => 1,
        QuantityRole::Outcome => 2,
        QuantityRole::Covariate => 3,
        QuantityRole::Mediator => 4,
        QuantityRole::Selection => 5,
        QuantityRole::Utility => 6,
    }
}

/// Every semantic coordinate of a quantity, without its display label.
pub(super) fn write_quantity(w: &mut CanonicalWriter, q: &ScientificQuantity) {
    w.text(&q.variable_id)
        .word(role_tag(q.role))
        .text(&q.units)
        .text(&q.population_id)
        .text(&q.regime_id)
        .word(u64::from(q.horizon))
        .text(&q.functional_id)
        .text(&q.transform_id);
    let mut conditions: Vec<(&str, &str)> =
        q.conditioning.iter().map(|c| (c.variable_id.as_str(), c.value_id.as_str())).collect();
    conditions.sort_unstable();
    conditions.dedup();
    w.word(conditions.len() as u64);
    for (variable, value) in conditions {
        w.text(variable).text(value);
    }
}

fn quantity_digest(q: &ScientificQuantity) -> [u8; 32] {
    let mut w = CanonicalWriter::new("antecedent.mechanism_revision.quantity");
    write_quantity(&mut w, q);
    w.finish()
}

/// Digest of the output coordinate of a quantity, without its display label.
#[must_use]
pub(super) fn coordinate_digest(q: &ScientificQuantity) -> SemanticDigest {
    SemanticDigest::from_bytes(quantity_digest(q))
}

fn latent_digest(latent: &LatentCauseDeclaration) -> [u8; 32] {
    let mut peers = latent.shared_with_variable_ids.clone();
    peers.sort();
    peers.dedup();
    let mut w = CanonicalWriter::new("antecedent.mechanism_revision.latent");
    w.text(&latent.latent_id).texts(&peers);
    w.finish()
}

/// Identity of what a declaration says about structure alone: its output coordinate, the
/// coordinates of its parents, its conditioning set and its shared latent causes. Neither the
/// numbers, the fit, the evidence nor the origin enter it, so two fits of one structure share
/// it and a change of structure moves it.
#[must_use]
pub fn mechanism_structure_identity(declaration: &MechanismDeclaration) -> SemanticDigest {
    let mut w = CanonicalWriter::new("antecedent.mechanism_revision.structure");
    w.word(MECHANISM_REVISION_VERSION);
    write_quantity(&mut w, &declaration.output);
    w.digest_set(declaration.parents.iter().map(quantity_digest).collect());
    let mut conditioning = declaration.conditioning_variable_ids.clone();
    conditioning.sort();
    conditioning.dedup();
    w.texts(&conditioning);
    w.digest_set(declaration.latent_causes.iter().map(latent_digest).collect());
    SemanticDigest::from_bytes(w.finish())
}

/// Content identity of a version, from its declaration, its parent versions and the
/// operation that produced it.
///
/// Parents of the declaration, its conditioning variables, shared latent causes and the
/// parent versions are sets: their order and repeats never change the identity. The
/// display label of a quantity is not part of it.
#[must_use]
pub fn mechanism_version_id(
    declaration: &MechanismDeclaration,
    parents: &[MechanismVersionId],
    operation: &RevisionOperation,
) -> MechanismVersionId {
    let mut w = CanonicalWriter::new("antecedent.mechanism_revision.version");
    w.word(MECHANISM_REVISION_VERSION);
    write_quantity(&mut w, &declaration.output);
    w.digest_set(declaration.parents.iter().map(quantity_digest).collect());
    let mut conditioning = declaration.conditioning_variable_ids.clone();
    conditioning.sort();
    conditioning.dedup();
    w.texts(&conditioning);
    w.word(match declaration.origin {
        MechanismOriginKind::Fitted => 1,
        MechanismOriginKind::ExternalBinding => 2,
        MechanismOriginKind::Declared => 3,
    });
    w.text(&declaration.artifact_id).text(&declaration.evidence_id);
    w.digest_set(declaration.latent_causes.iter().map(latent_digest).collect());
    w.digest_set(parents.iter().map(|p| *p.as_bytes()).collect());
    operation.write(&mut w);
    MechanismVersionId(SemanticDigest::from_bytes(w.finish()))
}

/// Identity of a declaration alone: what it declares, with no history. Two live versions of one
/// slot with the same content are one mechanism declared twice.
fn declaration_content_id(declaration: &MechanismDeclaration) -> MechanismVersionId {
    mechanism_version_id(declaration, &[], &RevisionOperation::Introduce)
}

/// One requested change to a lineage.
///
/// Build it with the constructor of the operation; [`MechanismLineage::apply`] checks it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MechanismRevision {
    pub(super) operation: RevisionOperation,
    pub(super) subject: Option<MechanismVersionId>,
    pub(super) declaration: Option<MechanismDeclaration>,
}

impl MechanismRevision {
    /// Introduce a first version.
    #[must_use]
    pub fn introduce(declaration: MechanismDeclaration) -> Self {
        Self {
            operation: RevisionOperation::Introduce,
            subject: None,
            declaration: Some(declaration),
        }
    }

    /// Refit the live version `previous`.
    #[must_use]
    pub fn refit(previous: MechanismVersionId, declaration: MechanismDeclaration) -> Self {
        Self {
            operation: RevisionOperation::Refit,
            subject: Some(previous),
            declaration: Some(declaration),
        }
    }

    /// Specialize the live version `base` to `context`.
    #[must_use]
    pub fn specialize(
        base: MechanismVersionId,
        context: RevisionContext,
        declaration: MechanismDeclaration,
    ) -> Self {
        Self {
            operation: RevisionOperation::Specialize { context },
            subject: Some(base),
            declaration: Some(declaration),
        }
    }

    /// Add `declaration` as an alternative to the live version `base`.
    #[must_use]
    pub fn add_alternative(base: MechanismVersionId, declaration: MechanismDeclaration) -> Self {
        Self {
            operation: RevisionOperation::AddAlternative,
            subject: Some(base),
            declaration: Some(declaration),
        }
    }

    /// Merge live versions of one quantity into `declaration`.
    #[must_use]
    pub fn merge(parents: Vec<MechanismVersionId>, declaration: MechanismDeclaration) -> Self {
        Self {
            operation: RevisionOperation::Merge { parents },
            subject: None,
            declaration: Some(declaration),
        }
    }

    /// Supersede the live version `target` by the live version `by`.
    #[must_use]
    pub const fn supersede(target: MechanismVersionId, by: MechanismVersionId) -> Self {
        Self {
            operation: RevisionOperation::Supersede { by },
            subject: Some(target),
            declaration: None,
        }
    }

    /// Retire the live version `target`.
    #[must_use]
    pub const fn retire(target: MechanismVersionId) -> Self {
        Self { operation: RevisionOperation::Retire, subject: Some(target), declaration: None }
    }

    /// The operation.
    #[must_use]
    pub const fn operation(&self) -> &RevisionOperation {
        &self.operation
    }

    /// The version the operation acts on, when it has one.
    #[must_use]
    pub const fn subject(&self) -> Option<MechanismVersionId> {
        self.subject
    }

    /// The declaration of the version it creates, when it creates one.
    #[must_use]
    pub const fn declaration(&self) -> Option<&MechanismDeclaration> {
        self.declaration.as_ref()
    }
}

fn blank(text: &str) -> bool {
    text.trim().is_empty()
}

/// A version's declaration is a well-formed realization with provenance.
fn check_declaration(
    declaration: &MechanismDeclaration,
    subject: &str,
) -> Result<(), MechanismRevisionRefusal> {
    let invalid = || {
        refuse!(
            "quantity_semantics_mismatch",
            LINEAGE_DECLARATION_INVALID,
            subject,
            "give every coordinate a non-blank identity, make output and parents realized values with no conditioned event, and name the fit and its evidence"
        )
    };
    for quantity in std::iter::once(&declaration.output).chain(&declaration.parents) {
        if quantity.validate().is_err()
            || quantity.functional_id != MECHANISM_VALUE_FUNCTIONAL
            || !quantity.conditioning.is_empty()
        {
            return Err(invalid());
        }
    }
    if blank(&declaration.artifact_id) || blank(&declaration.evidence_id) {
        return Err(invalid());
    }
    Ok(())
}

/// A set of mechanism versions and how they descend from one another.
///
/// A lineage is a directed acyclic graph of versions. Its rules, checked on every
/// [`Self::apply`] and on [`Self::from_versions`]:
///
/// * a version descends only from versions that exist, and the descent has no cycle;
/// * a variable and context hold at most one live version, unless the others were added
///   as alternatives;
/// * the parents of a merge share one output coordinate with it;
/// * a version to supersede or retire exists and is live, and a retired version is never
///   the parent of a new revision.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct MechanismLineage {
    versions: BTreeMap<MechanismVersionId, MechanismVersion>,
}

impl MechanismLineage {
    /// An empty lineage.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Rebuild a lineage from stored versions, checking every rule.
    ///
    /// # Errors
    /// Every violated rule: a repeated version, an identity that is not the one the
    /// version's declaration, parents and operation give, an unknown parent, a cycle,
    /// a malformed operation, or a slot with several live versions that are not
    /// alternatives.
    pub fn from_versions(versions: Vec<MechanismVersion>) -> Result<Self, Refusals> {
        let mut map = BTreeMap::new();
        let mut refusals = Vec::new();
        for version in versions {
            let id = version.id;
            if map.insert(id, version).is_some() {
                refusals.push(refuse!(
                    "invalid_argument",
                    LINEAGE_DUPLICATE_VERSION,
                    id.to_hex(),
                    "list each version once"
                ));
            }
        }
        if !refusals.is_empty() {
            return Err(refusals);
        }
        let lineage = Self { versions: map };
        lineage.validate()?;
        Ok(lineage)
    }

    /// Number of versions, live or not.
    #[must_use]
    pub fn len(&self) -> usize {
        self.versions.len()
    }

    /// Whether the lineage holds no version.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.versions.is_empty()
    }

    /// The version `id`.
    #[must_use]
    pub fn version(&self, id: MechanismVersionId) -> Option<&MechanismVersion> {
        self.versions.get(&id)
    }

    /// Every version in identity order.
    pub fn versions(&self) -> impl Iterator<Item = &MechanismVersion> {
        self.versions.values()
    }

    /// Every live version in identity order.
    pub fn live(&self) -> impl Iterator<Item = &MechanismVersion> {
        self.versions.values().filter(|v| v.status == VersionStatus::Live)
    }

    /// The live versions of `variable_id` in `context`, in identity order.
    #[must_use]
    pub fn live_in_slot(
        &self,
        variable_id: &str,
        context: &RevisionContext,
    ) -> Vec<&MechanismVersion> {
        self.live()
            .filter(|v| v.declaration.output.variable_id == variable_id && &v.context() == context)
            .collect()
    }

    /// The identity of the lineage: every version's identity and status, in identity
    /// order. Two lineages that hold the same versions in the same standing have one
    /// identity whatever order they were built in.
    #[must_use]
    pub fn identity(&self) -> SemanticDigest {
        let mut w = CanonicalWriter::new("antecedent.mechanism_revision.lineage");
        w.word(MECHANISM_REVISION_VERSION).word(self.versions.len() as u64);
        for version in self.versions.values() {
            w.bytes(version.id.as_bytes()).text(version.status.as_str());
            if let VersionStatus::Superseded { by } = version.status {
                w.bytes(by.as_bytes());
            }
        }
        SemanticDigest::from_bytes(w.finish())
    }

    /// The digest a result of `route` mixes into its own identity: the lineage identity
    /// for a model-conditional route, nothing for a graph-identified one, so a revision
    /// never moves the digest of a result identified from the graph alone.
    #[must_use]
    pub fn lineage_binding(&self, route: RevisionRoute) -> Option<SemanticDigest> {
        match route {
            RevisionRoute::ModelConditional => Some(self.identity()),
            RevisionRoute::GraphIdentified => None,
        }
    }

    /// Apply one revision and return the version it created, or the version it acted on
    /// for a supersession or a retirement. The lineage is unchanged when it is refused.
    ///
    /// # Errors
    /// The first violated rule.
    pub fn apply(
        &mut self,
        revision: MechanismRevision,
    ) -> Result<MechanismVersionId, MechanismRevisionRefusal> {
        let mut next = self.clone();
        let id = next.apply_unchecked(revision)?;
        if let Err(mut refusals) = next.validate() {
            return Err(refusals.remove(0));
        }
        *self = next;
        Ok(id)
    }

    fn live_version(
        &self,
        id: MechanismVersionId,
    ) -> Result<&MechanismVersion, MechanismRevisionRefusal> {
        let version = self.versions.get(&id).ok_or_else(|| {
            refuse!(
                "invalid_argument",
                LINEAGE_UNKNOWN_VERSION,
                id.to_hex(),
                "name a version the lineage lists"
            )
        })?;
        match version.status {
            VersionStatus::Live => Ok(version),
            VersionStatus::Retired => Err(refuse!(
                "claim_support_withdrawn",
                LINEAGE_RETIRED_PARENT,
                id.to_hex(),
                "revise a live version; a retired mechanism is never a parent"
            )),
            VersionStatus::Superseded { .. } => Err(refuse!(
                "claim_support_withdrawn",
                LINEAGE_NOT_LIVE,
                id.to_hex(),
                "revise the live successor of a superseded version"
            )),
        }
    }

    fn shape_error(subject: &str) -> MechanismRevisionRefusal {
        refuse!(
            "invalid_argument",
            LINEAGE_OPERATION_SHAPE,
            subject,
            "give a declaration to every operation that creates a version, and a version to every operation that acts on one"
        )
    }

    fn create(
        &mut self,
        declaration: MechanismDeclaration,
        parents: Vec<MechanismVersionId>,
        operation: RevisionOperation,
    ) -> Result<MechanismVersionId, MechanismRevisionRefusal> {
        let mut parents = parents;
        parents.sort();
        parents.dedup();
        let id = mechanism_version_id(&declaration, &parents, &operation);
        check_declaration(&declaration, &id.to_hex())?;
        if self.versions.contains_key(&id) {
            return Err(refuse!(
                "invalid_argument",
                LINEAGE_DUPLICATE_VERSION,
                id.to_hex(),
                "a version is created once; revise from another declaration"
            ));
        }
        self.versions.insert(
            id,
            MechanismVersion { id, declaration, parents, operation, status: VersionStatus::Live },
        );
        Ok(id)
    }

    fn set_status(&mut self, id: MechanismVersionId, status: VersionStatus) {
        if let Some(version) = self.versions.get_mut(&id) {
            version.status = status;
        }
    }

    #[allow(clippy::too_many_lines)]
    fn apply_unchecked(
        &mut self,
        revision: MechanismRevision,
    ) -> Result<MechanismVersionId, MechanismRevisionRefusal> {
        let MechanismRevision { operation, subject, declaration } = revision;
        match (operation.clone(), subject, declaration) {
            (RevisionOperation::Introduce, None, Some(declaration)) => {
                self.create(declaration, Vec::new(), operation)
            }
            (
                RevisionOperation::Refit | RevisionOperation::AddAlternative,
                Some(base),
                Some(declaration),
            ) => {
                let base_version = self.live_version(base)?;
                if !same_slot(&base_version.declaration.output, &declaration.output) {
                    return Err(refuse!(
                        "quantity_semantics_mismatch",
                        LINEAGE_REFIT_SLOT_CHANGED,
                        base.to_hex(),
                        "keep the output variable and context, or specialize the mechanism to the new context"
                    ));
                }
                let refit = matches!(operation, RevisionOperation::Refit);
                if !refit {
                    let content = declaration_content_id(&declaration);
                    let slot = RevisionContext::of(&declaration.output);
                    if self
                        .live_in_slot(&declaration.output.variable_id, &slot)
                        .iter()
                        .any(|v| declaration_content_id(&v.declaration) == content)
                    {
                        return Err(refuse!(
                            "invalid_argument",
                            LINEAGE_ALTERNATIVE_IDENTICAL,
                            declaration.output.variable_id.clone(),
                            "an alternative is a different mechanism; declare other coordinates, another fit or other evidence"
                        ));
                    }
                }
                let id = self.create(declaration, vec![base], operation)?;
                if refit {
                    self.set_status(base, VersionStatus::Superseded { by: id });
                }
                Ok(id)
            }
            (RevisionOperation::Specialize { context }, Some(base), Some(declaration)) => {
                let base_version = self.live_version(base)?;
                let declared = RevisionContext::of(&declaration.output);
                if declared != context
                    || declared == base_version.context()
                    || base_version.declaration.output.variable_id != declaration.output.variable_id
                {
                    return Err(refuse!(
                        "quantity_semantics_mismatch",
                        LINEAGE_SPECIALIZE_CONTEXT_MISMATCH,
                        base.to_hex(),
                        "declare the specialization's output in the new context and keep its variable"
                    )
                    .with_expected(format!("{}/{}", context.population_id, context.regime_id))
                    .with_supplied(format!("{}/{}", declared.population_id, declared.regime_id)));
                }
                self.create(declaration, vec![base], operation)
            }
            (RevisionOperation::Merge { parents }, None, Some(declaration)) => {
                let mut parents = parents;
                parents.sort();
                parents.dedup();
                if parents.len() < 2 {
                    return Err(refuse!(
                        "invalid_argument",
                        LINEAGE_MERGE_ARITY,
                        declaration.output.variable_id.clone(),
                        "merge two or more distinct live versions"
                    ));
                }
                for parent in &parents {
                    let version = self.live_version(*parent)?;
                    if version
                        .declaration
                        .output
                        .require_same_coordinate(&declaration.output)
                        .is_err()
                    {
                        return Err(refuse!(
                            "quantity_semantics_mismatch",
                            LINEAGE_MERGE_COORDINATE_MISMATCH,
                            parent.to_hex(),
                            "merge only versions of one quantity into a version of that quantity"
                        ));
                    }
                }
                let id = self.create(
                    declaration,
                    parents.clone(),
                    RevisionOperation::Merge { parents: parents.clone() },
                )?;
                for parent in parents {
                    self.set_status(parent, VersionStatus::Superseded { by: id });
                }
                Ok(id)
            }
            (RevisionOperation::Supersede { by }, Some(target), None) => {
                let target_version = self.live_version(target)?;
                let successor = self.live_version(by)?;
                if target == by
                    || target_version.declaration.output.variable_id
                        != successor.declaration.output.variable_id
                {
                    return Err(refuse!(
                        "quantity_semantics_mismatch",
                        LINEAGE_SUPERSEDE_TARGET_MISMATCH,
                        target.to_hex(),
                        "supersede a version by a different live version of the same variable"
                    ));
                }
                self.set_status(target, VersionStatus::Superseded { by });
                Ok(target)
            }
            (RevisionOperation::Retire, Some(target), None) => {
                self.live_version(target)?;
                self.set_status(target, VersionStatus::Retired);
                Ok(target)
            }
            (_, subject, _) => Err(Self::shape_error(
                &subject.map_or_else(|| operation.as_str().to_owned(), |s| s.to_hex()),
            )),
        }
    }

    /// Check every rule of the lineage.
    ///
    /// # Errors
    /// Every violated rule, one refusal each.
    pub fn validate(&self) -> Result<(), Refusals> {
        let mut refusals = Vec::new();
        for version in self.versions.values() {
            self.validate_version(version, &mut refusals);
        }
        if self.has_cycle() {
            refusals.push(refuse!(
                "graph_invalid",
                LINEAGE_CYCLE,
                "lineage",
                "a version descends only from earlier versions"
            ));
        }
        let mut primary: BTreeMap<(String, RevisionContext), u64> = BTreeMap::new();
        for version in self.live() {
            if version.operation != RevisionOperation::AddAlternative {
                *primary.entry(version.slot()).or_insert(0) += 1;
            }
        }
        for ((variable, context), count) in primary {
            if count > 1 {
                refusals.push(refuse!(
                    "invalid_argument",
                    LINEAGE_LIVE_SLOT_CONFLICT,
                    format!("{variable}@{}/{}", context.population_id, context.regime_id),
                    "supersede or retire one version, or add the second as an alternative"
                ));
            }
        }
        let mut content: BTreeMap<((String, RevisionContext), MechanismVersionId), u64> =
            BTreeMap::new();
        for version in self.live() {
            *content
                .entry((version.slot(), declaration_content_id(&version.declaration)))
                .or_insert(0) += 1;
        }
        for (((variable, context), _), count) in content {
            if count > 1 {
                refusals.push(refuse!(
                    "invalid_argument",
                    LINEAGE_ALTERNATIVE_IDENTICAL,
                    format!("{variable}@{}/{}", context.population_id, context.regime_id),
                    "an alternative is a different mechanism; declare other coordinates, another fit or other evidence"
                ));
            }
        }
        if refusals.is_empty() { Ok(()) } else { Err(refusals) }
    }

    #[allow(clippy::too_many_lines)]
    fn validate_version(&self, version: &MechanismVersion, refusals: &mut Refusals) {
        let subject = version.id.to_hex();
        if let Err(refusal) = check_declaration(&version.declaration, &subject) {
            refusals.push(refusal);
            return;
        }
        let mut sorted = version.parents.clone();
        sorted.sort();
        sorted.dedup();
        if sorted != version.parents
            || mechanism_version_id(&version.declaration, &version.parents, &version.operation)
                != version.id
        {
            refusals.push(refuse!(
                "invalid_argument",
                LINEAGE_VERSION_ID_MISMATCH,
                subject.clone(),
                "rebuild the version from its declaration, parents and operation"
            ));
        }
        for parent in &version.parents {
            if !self.versions.contains_key(parent) {
                refusals.push(refuse!(
                    "invalid_argument",
                    LINEAGE_UNKNOWN_VERSION,
                    parent.to_hex(),
                    "name a version the lineage lists"
                ));
            }
        }
        let parents: Vec<&MechanismVersion> =
            version.parents.iter().filter_map(|p| self.versions.get(p)).collect();
        let shape_ok = match &version.operation {
            RevisionOperation::Introduce => version.parents.is_empty(),
            RevisionOperation::Refit
            | RevisionOperation::AddAlternative
            | RevisionOperation::Specialize { .. } => version.parents.len() == 1,
            RevisionOperation::Merge { parents } => {
                let declared: BTreeSet<_> = parents.iter().copied().collect();
                declared.len() >= 2 && declared.iter().copied().eq(version.parents.iter().copied())
            }
            RevisionOperation::Supersede { .. } | RevisionOperation::Retire => false,
        };
        if !shape_ok {
            refusals.push(Self::shape_error(&subject));
            return;
        }
        let output = &version.declaration.output;
        match &version.operation {
            RevisionOperation::Refit | RevisionOperation::AddAlternative => {
                if parents.iter().any(|p| !same_slot(&p.declaration.output, output)) {
                    refusals.push(refuse!(
                        "quantity_semantics_mismatch",
                        LINEAGE_REFIT_SLOT_CHANGED,
                        subject.clone(),
                        "keep the output variable and context, or specialize the mechanism"
                    ));
                }
            }
            RevisionOperation::Specialize { context } => {
                let declared = RevisionContext::of(output);
                if &declared != context
                    || parents.iter().any(|p| {
                        p.context() == declared
                            || p.declaration.output.variable_id != output.variable_id
                    })
                {
                    refusals.push(refuse!(
                        "quantity_semantics_mismatch",
                        LINEAGE_SPECIALIZE_CONTEXT_MISMATCH,
                        subject.clone(),
                        "declare the specialization's output in the new context and keep its variable"
                    ));
                }
            }
            RevisionOperation::Merge { .. } => {
                if parents
                    .iter()
                    .any(|p| p.declaration.output.require_same_coordinate(output).is_err())
                {
                    refusals.push(refuse!(
                        "quantity_semantics_mismatch",
                        LINEAGE_MERGE_COORDINATE_MISMATCH,
                        subject.clone(),
                        "merge only versions of one quantity into a version of that quantity"
                    ));
                }
            }
            RevisionOperation::Introduce
            | RevisionOperation::Supersede { .. }
            | RevisionOperation::Retire => {}
        }
        if let VersionStatus::Superseded { by } = version.status
            && (by == version.id
                || self
                    .versions
                    .get(&by)
                    .is_none_or(|b| b.declaration.output.variable_id != output.variable_id))
        {
            refusals.push(refuse!(
                "quantity_semantics_mismatch",
                LINEAGE_SUPERSEDE_TARGET_MISMATCH,
                subject,
                "supersede a version by a different version of the same variable"
            ));
        }
    }

    fn has_cycle(&self) -> bool {
        let mut indegree: BTreeMap<MechanismVersionId, usize> =
            self.versions.keys().map(|id| (*id, 0)).collect();
        for version in self.versions.values() {
            for parent in &version.parents {
                if self.versions.contains_key(parent) {
                    *indegree.entry(version.id).or_insert(0) += 1;
                }
            }
        }
        let mut ready: Vec<MechanismVersionId> =
            indegree.iter().filter(|(_, n)| **n == 0).map(|(id, _)| *id).collect();
        let mut removed = 0_usize;
        while let Some(id) = ready.pop() {
            removed += 1;
            for version in self.versions.values() {
                if version.parents.contains(&id)
                    && let Some(n) = indegree.get_mut(&version.id)
                {
                    *n -= 1;
                    if *n == 0 {
                        ready.push(version.id);
                    }
                }
            }
        }
        removed < self.versions.len()
    }
}

/// Whether two outputs fill one variable in one context.
fn same_slot(a: &ScientificQuantity, b: &ScientificQuantity) -> bool {
    a.variable_id == b.variable_id
        && a.role == b.role
        && a.population_id == b.population_id
        && a.regime_id == b.regime_id
}

#[cfg(test)]
mod identity_collection_review {
    use super::*;
    use crate::identity_laws::assert_injective;
    use crate::quantity::QuantityCondition;

    fn quantity(id: &str) -> ScientificQuantity {
        ScientificQuantity {
            variable_id: id.into(),
            variable_name: id.into(),
            role: QuantityRole::Outcome,
            units: "unit".into(),
            population_id: "pop".into(),
            regime_id: "obs".into(),
            horizon: 0,
            functional_id: MECHANISM_VALUE_FUNCTIONAL.into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        }
    }
    fn mechanism() -> MechanismDeclaration {
        MechanismDeclaration {
            output: quantity("y"),
            parents: vec![],
            conditioning_variable_ids: vec![],
            origin: MechanismOriginKind::Fitted,
            artifact_id: "fit".into(),
            evidence_id: "evidence".into(),
            latent_causes: vec![],
        }
    }
    fn version(n: u8) -> MechanismVersionId {
        MechanismVersionId::from_digest(SemanticDigest::from_bytes([n; 32]))
    }
    fn word(write: impl FnOnce(&mut CanonicalWriter)) -> [u8; 32] {
        let mut w = CanonicalWriter::new("revision_review");
        write(&mut w);
        w.finish()
    }

    #[test]
    fn merged_version_identity_preserves_parent_set_after_lineage_restore() {
        let mut lineage = MechanismLineage::new();
        let base = lineage.apply(MechanismRevision::introduce(mechanism())).unwrap();
        let mut alternative = mechanism();
        alternative.artifact_id = "second".into();
        let second = lineage.apply(MechanismRevision::add_alternative(base, alternative)).unwrap();
        let mut merged = mechanism();
        merged.artifact_id = "merged".into();
        let mut reverse = lineage.clone();
        let result =
            lineage.apply(MechanismRevision::merge(vec![base, second], merged.clone())).unwrap();
        assert_eq!(
            reverse.apply(MechanismRevision::merge(vec![second, base, second], merged)).unwrap(),
            result
        );
        let restored =
            MechanismLineage::from_versions(lineage.versions().cloned().collect()).unwrap();
        assert_eq!(restored.identity(), lineage.identity());
        assert_eq!(restored.identity(), reverse.identity());
    }

    // Writer-level set laws, including unvalidated repeated predecessor IDs.
    #[test]
    fn version_identity_keeps_conditioning_and_predecessor_sets() {
        let mut cases = Vec::new();
        for mask in 0u8..4 {
            for parent_mask in 0u8..4 {
                for reverse in [false, true] {
                    let mut conditions: Vec<_> = ["a", "b"]
                        .into_iter()
                        .enumerate()
                        .filter_map(|(i, s)| (mask & (1 << i) != 0).then_some(s))
                        .collect();
                    let mut parents: Vec<_> = [version(1), version(2)]
                        .into_iter()
                        .enumerate()
                        .filter_map(|(i, p)| (parent_mask & (1 << i) != 0).then_some(p))
                        .collect();
                    if reverse {
                        conditions.reverse();
                        parents.reverse();
                    }
                    if reverse && let Some(first) = conditions.first().copied() {
                        conditions.push(first);
                    }
                    if reverse && let Some(first) = parents.first().copied() {
                        parents.push(first);
                    }
                    cases.push((mask, parent_mask, conditions, parents));
                }
            }
        }
        assert_injective(
            &cases,
            |(mask, parent_mask, _, _)| (*mask, *parent_mask),
            |(_, _, conditions, parents)| {
                let mut declaration = mechanism();
                declaration.conditioning_variable_ids =
                    conditions.iter().map(|s| (*s).into()).collect();
                Some(mechanism_version_id(&declaration, parents, &RevisionOperation::Introduce))
            },
        );
    }

    #[test]
    fn site_latent_peer_set_and_id() {
        let mut cases = Vec::new();
        for id in ["u", "v"] {
            for mask in 0..4 {
                let mut peers: Vec<_> = ["a", "b"]
                    .into_iter()
                    .enumerate()
                    .filter_map(|(i, v)| (mask & (1 << i) != 0).then_some(v))
                    .collect();
                cases.push((id, peers.clone()));
                peers.reverse();
                if let Some(first) = peers.first().copied() {
                    peers.push(first);
                }
                cases.push((id, peers));
            }
        }
        assert_injective(
            &cases,
            |(id, peers)| {
                let mut peers = peers.clone();
                peers.sort_unstable();
                peers.dedup();
                (*id, peers)
            },
            |(id, peers)| {
                Some(latent_digest(&LatentCauseDeclaration {
                    latent_id: (*id).into(),
                    shared_with_variable_ids: peers.iter().map(|p| (*p).into()).collect(),
                }))
            },
        );
    }

    #[test]
    fn site_quantity_condition_pair_set() {
        let pairs = [("a", "1"), ("a", "2"), ("b", "1"), ("b", "2")];
        let mut cases = Vec::new();
        for i in 0..4 {
            for j in 0..4 {
                cases.push(vec![pairs[i], pairs[j]]);
                cases.push(vec![pairs[j], pairs[i], pairs[i]]);
            }
        }
        assert_injective(
            &cases,
            |pairs| {
                let mut pairs = pairs.clone();
                pairs.sort_unstable();
                pairs.dedup();
                pairs
            },
            |pairs| {
                let mut q = quantity("y");
                q.conditioning = pairs
                    .iter()
                    .map(|(variable, value)| QuantityCondition {
                        variable_id: (*variable).into(),
                        value_id: (*value).into(),
                    })
                    .collect();
                Some(word(|w| write_quantity(w, &q)))
            },
        );
    }

    #[test]
    fn site_revision_operation_parent_sets_and_roles() {
        let ids = [version(1), version(2), version(3)];
        crate::identity_laws::assert_set(&ids, |items| {
            Some(word(|w| RevisionOperation::Merge { parents: items.to_vec() }.write(w)))
        });
        let operations = [
            RevisionOperation::Introduce,
            RevisionOperation::Retire,
            RevisionOperation::Supersede { by: ids[0] },
            RevisionOperation::Supersede { by: ids[1] },
            RevisionOperation::Specialize {
                context: RevisionContext { population_id: "a".into(), regime_id: "b".into() },
            },
            RevisionOperation::Specialize {
                context: RevisionContext { population_id: "b".into(), regime_id: "a".into() },
            },
            RevisionOperation::Merge { parents: vec![ids[0]] },
        ];
        assert_injective(&operations, Clone::clone, |op| Some(word(|w| op.write(w))));
    }

    #[test]
    fn site_mechanism_structure_independent_collection_roles() {
        let mut cases = Vec::new();
        for parent in [false, true] {
            for conditioning in [false, true] {
                for latent in [false, true] {
                    for output in ["y", "z"] {
                        cases.push((parent, conditioning, latent, output));
                    }
                }
            }
        }
        assert_injective(
            &cases,
            |case| *case,
            |(parent, conditioning, latent, output)| {
                let mut m = mechanism();
                m.output = quantity(output);
                if *parent {
                    m.parents.push(quantity("x"));
                }
                if *conditioning {
                    m.conditioning_variable_ids.push("x".into());
                }
                if *latent {
                    m.latent_causes.push(LatentCauseDeclaration {
                        latent_id: "u".into(),
                        shared_with_variable_ids: vec!["x".into()],
                    });
                }
                Some(mechanism_structure_identity(&m))
            },
        );
        let mut base = mechanism();
        base.parents = vec![quantity("a"), quantity("b")];
        base.conditioning_variable_ids = vec!["a".into(), "b".into()];
        let mut repeated = base.clone();
        repeated.parents.reverse();
        repeated.parents.push(quantity("a"));
        repeated.conditioning_variable_ids.reverse();
        repeated.conditioning_variable_ids.push("a".into());
        assert_eq!(mechanism_structure_identity(&base), mechanism_structure_identity(&repeated));
    }

    #[test]
    fn site_lineage_key_status_and_supersession_associations() {
        let ids = [version(1), version(2)];
        let statuses = [
            VersionStatus::Live,
            VersionStatus::Retired,
            VersionStatus::Superseded { by: version(3) },
            VersionStatus::Superseded { by: version(4) },
        ];
        let mut cases = Vec::new();
        for a in &statuses {
            for b in &statuses {
                for reverse in [false, true] {
                    cases.push((*a, *b, reverse));
                }
            }
        }
        assert_injective(
            &cases,
            |(a, b, _)| (*a, *b),
            |(a, b, reverse)| {
                let mut values = vec![
                    MechanismVersion {
                        id: ids[0],
                        declaration: mechanism(),
                        parents: vec![],
                        operation: RevisionOperation::Introduce,
                        status: *a,
                    },
                    MechanismVersion {
                        id: ids[1],
                        declaration: mechanism(),
                        parents: vec![],
                        operation: RevisionOperation::Introduce,
                        status: *b,
                    },
                ];
                if *reverse {
                    values.reverse();
                }
                let versions = values.into_iter().map(|item| (item.id, item)).collect();
                Some(MechanismLineage { versions }.identity())
            },
        );
    }
}
