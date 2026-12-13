//! Evidence sources: what they are, which observations stand behind them and
//! how they were derived.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{CanonicalWriter, SemanticDigest};

use super::ids::{
    LEDGER_IDENTITY_VERSION, ObservationId, OperationId, SourceId, digest_word, finish,
};
use antecedent_core::named_variants;

/// What a ledger entry is.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
#[non_exhaustive]
pub enum SourceKind {
    /// A set of observations (a data snapshot, a cohort, a replicate set).
    ObservationSet,
    /// An experiment or trial summary.
    Experiment,
    /// A prior, including a power prior built from earlier data.
    Prior,
    /// A fitted model.
    FittedModel,
    /// A claim supplied by an external provider.
    ExternalClaim,
}

named_variants! {
    SourceKind {
        ObservationSet => "observation_set",
        Experiment => "experiment",
        Prior => "prior",
        FittedModel => "fitted_model",
        ExternalClaim => "external_claim",
    }
}

impl SourceKind {
    /// Whether a model or claim: the kinds a supersession may replace.
    #[must_use]
    pub const fn is_model_or_claim(self) -> bool {
        matches!(self, Self::FittedModel | Self::ExternalClaim)
    }
}

/// The observations that stand behind a source.
///
/// `Undeclared` is a statement that the producer did not say, not that there
/// are none: an empty `Declared` set is how a source with no data origin (an
/// elicited prior) is spelled.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ObservationBasis {
    /// Row-level identities, in canonical sorted order once in the ledger.
    Declared(Vec<ObservationId>),
    /// The producer did not declare the observations.
    Undeclared,
}

/// The ledger sources behind one rolling-origin error row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RollingErrorOrigin {
    /// Evidence used to fit the forecast at this origin.
    pub training: SourceId,
    /// Observations scored by the forecast at this origin.
    pub test: SourceId,
}

/// How a source was derived from earlier sources.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Lineage {
    /// First-hand evidence; no earlier source in the ledger.
    Original,
    /// An exact copy of one earlier source.
    Duplicate {
        /// The copied source.
        of: SourceId,
    },
    /// A transformation of the same observations (rescaling, aggregation,
    /// re-encoding). Carries the transform identity.
    Transform {
        /// The transformed source.
        of: SourceId,
        /// Identity of the transformation.
        transform: SemanticDigest,
    },
    /// A subset of the observations of one earlier source.
    Subset {
        /// The parent source.
        of: SourceId,
    },
    /// A posterior formed from a prior and a likelihood source.
    PriorPlusLikelihood {
        /// The prior source (kind `Prior`).
        prior: SourceId,
        /// The likelihood-bearing source.
        likelihood: SourceId,
    },
    /// A model or claim built from data (or results) already used elsewhere.
    DerivedFromUsedData {
        /// The sources it was built from. The identity sorts these but does
        /// not deduplicate: a hand-built list with a repeated input digests
        /// differently from the same list without it. The ledger refuses a
        /// repeated input at registration, so every registered source has a
        /// duplicate-free list and its identity is that of a set.
        inputs: Vec<SourceId>,
    },
    /// Rolling forecast errors, with each test source paired with its own training source.
    RollingErrors {
        /// The paired sources in error-row order.
        origins: Vec<RollingErrorOrigin>,
        /// The identity of the ordered error sample, including its values and series.
        content: SemanticDigest,
    },
}

impl Lineage {
    /// Earlier sources this lineage depends on, in declaration order.
    #[must_use]
    pub fn parents(&self) -> Vec<SourceId> {
        match self {
            Self::Original => Vec::new(),
            Self::Duplicate { of } | Self::Transform { of, .. } | Self::Subset { of } => vec![*of],
            Self::PriorPlusLikelihood { prior, likelihood } => vec![*prior, *likelihood],
            Self::DerivedFromUsedData { inputs } => inputs.clone(),
            Self::RollingErrors { origins, .. } => {
                let mut parents: Vec<_> =
                    origins.iter().flat_map(|o| [o.training, o.test]).collect();
                // A source can recur across origins, especially with expanding training windows.
                let mut seen = std::collections::BTreeSet::new();
                parents.retain(|id| seen.insert(*id));
                parents
            }
        }
    }

    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Original => "original",
            Self::Duplicate { .. } => "duplicate",
            Self::Transform { .. } => "transform",
            Self::Subset { .. } => "subset",
            Self::PriorPlusLikelihood { .. } => "prior_plus_likelihood",
            Self::DerivedFromUsedData { .. } => "derived_from_used_data",
            Self::RollingErrors { .. } => "rolling_errors",
        }
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.text(self.as_str());
        match self {
            Self::Original => {}
            Self::Duplicate { of } | Self::Subset { of } => digest_word(writer, of.digest()),
            Self::Transform { of, transform } => {
                digest_word(writer, of.digest());
                digest_word(writer, *transform);
            }
            Self::PriorPlusLikelihood { prior, likelihood } => {
                digest_word(writer, prior.digest());
                digest_word(writer, likelihood.digest());
            }
            Self::DerivedFromUsedData { inputs } => {
                let mut sorted: Vec<_> = inputs.iter().map(SourceId::digest).collect();
                sorted.sort_unstable();
                writer.word(sorted.len() as u64);
                for digest in sorted {
                    digest_word(writer, digest);
                }
            }
            Self::RollingErrors { origins, content } => {
                digest_word(writer, *content);
                writer.word(origins.len() as u64);
                for origin in origins {
                    digest_word(writer, origin.training.digest());
                    digest_word(writer, origin.test.digest());
                }
            }
        }
    }
}

/// Where a transported claim came from and under which assumptions it was
/// carried to its target. A source carrying this is never native target data.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TransportIdentity {
    /// Source populations or experiments the claim was learned in.
    pub source_populations: Vec<String>,
    /// Population the claim was carried to.
    pub target_population: String,
    /// Identity of the selection diagram.
    pub selection_diagram: SemanticDigest,
    /// Declared invariance and selection assumptions.
    pub assumptions: Vec<String>,
}

impl TransportIdentity {
    /// Canonical digest: populations and assumptions are order-insensitive.
    ///
    /// This is a multiset digest: the lists are sorted but not deduplicated, so
    /// `["p", "p"]` and `["p"]` digest differently on a hand-built value. The
    /// ledger registers sets (it sorts and deduplicates both lists before
    /// deriving a source identity), so registered sources never differ by
    /// repetition. The output is unchanged for every existing value.
    #[must_use]
    pub fn digest(&self) -> SemanticDigest {
        let mut writer = CanonicalWriter::new("antecedent.evidence_ledger.transport");
        writer.word(LEDGER_IDENTITY_VERSION);
        self.encode(&mut writer);
        finish(&writer)
    }

    /// The identity as the ledger reads it: source populations and assumptions are sets, so
    /// both are sorted and a repeated entry is kept once. [`Self::set_digest`] is the digest of
    /// this form; it equals [`Self::digest`] for every value without a repeated entry.
    #[must_use]
    pub fn as_sets(&self) -> Self {
        let mut out = self.clone();
        out.source_populations.sort_unstable();
        out.source_populations.dedup();
        out.assumptions.sort_unstable();
        out.assumptions.dedup();
        out
    }

    /// Digest of [`Self::as_sets`]: a repeated population or assumption is the same declaration.
    /// Identities that cite a transport (offers, handoffs) use this digest.
    #[must_use]
    pub fn set_digest(&self) -> SemanticDigest {
        self.as_sets().digest()
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        let mut populations = self.source_populations.clone();
        populations.sort_unstable();
        writer.texts(&populations);
        writer.text(&self.target_population);
        digest_word(writer, self.selection_diagram);
        let mut assumptions = self.assumptions.clone();
        assumptions.sort_unstable();
        writer.texts(&assumptions);
    }
}

/// A source as a producer declares it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceDeclaration {
    /// Human label; part of the identity.
    pub label: String,
    /// What the source is.
    pub kind: SourceKind,
    /// The observations behind it.
    pub observations: ObservationBasis,
    /// How it was derived.
    pub lineage: Lineage,
    /// Transport provenance, when it is a transported claim.
    pub transport: Option<TransportIdentity>,
}

impl SourceDeclaration {
    /// A first-hand source with undeclared observations. Chain the `with_*`
    /// methods to say more.
    #[must_use]
    pub fn new(label: impl Into<String>, kind: SourceKind) -> Self {
        Self {
            label: label.into(),
            kind,
            observations: ObservationBasis::Undeclared,
            lineage: Lineage::Original,
            transport: None,
        }
    }

    /// Declare a rolling error set whose observations are resolved from its paired sources.
    #[must_use]
    pub fn rolling_errors(
        label: impl Into<String>,
        origins: Vec<RollingErrorOrigin>,
        content: SemanticDigest,
    ) -> Self {
        Self::new(label, SourceKind::ObservationSet)
            .with_lineage(Lineage::RollingErrors { origins, content })
    }

    /// Declare the row-level observations behind the source.
    #[must_use]
    pub fn with_observations(mut self, rows: impl IntoIterator<Item = ObservationId>) -> Self {
        self.observations = ObservationBasis::Declared(rows.into_iter().collect());
        self
    }

    /// Declare how the source was derived.
    #[must_use]
    pub fn with_lineage(mut self, lineage: Lineage) -> Self {
        self.lineage = lineage;
        self
    }

    /// Declare transport provenance.
    #[must_use]
    pub fn with_transport(mut self, transport: TransportIdentity) -> Self {
        self.transport = Some(transport);
        self
    }

    /// Content identity of a canonical declaration (rows sorted).
    pub(crate) fn identity(&self) -> SourceId {
        let mut writer = CanonicalWriter::new("antecedent.evidence_ledger.source");
        writer.word(LEDGER_IDENTITY_VERSION);
        writer.text(self.kind.as_str());
        writer.text(&self.label);
        match &self.observations {
            ObservationBasis::Declared(rows) => {
                writer.word(1);
                let mut canonical = rows.clone();
                canonical.sort_unstable();
                canonical.dedup();
                writer.word(canonical.len() as u64);
                for row in &canonical {
                    digest_word(&mut writer, row.digest());
                }
            }
            ObservationBasis::Undeclared => {
                writer.word(0);
            }
        }
        self.lineage.encode(&mut writer);
        match &self.transport {
            Some(transport) => {
                writer.word(1);
                transport.encode(&mut writer);
            }
            None => {
                writer.word(0);
            }
        }
        SourceId::from_digest(finish(&writer))
    }
}

/// The observations a source is known to rest on after lineage is resolved.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EffectiveObservations {
    /// Sorted, distinct observation ids.
    Known(Arc<Vec<ObservationId>>),
    /// Not computable; stays unknown and is never promoted to independent.
    Unknown(&'static str),
}

impl EffectiveObservations {
    /// The known observations, when computable.
    #[must_use]
    pub fn known(&self) -> Option<&[ObservationId]> {
        match self {
            Self::Known(rows) => Some(rows.as_slice()),
            Self::Unknown(_) => None,
        }
    }
}

/// Where a source stands in the ledger.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SourceStatus {
    /// Available for new results.
    Active,
    /// Retracted. Original preserved; no new result may use it.
    Withdrawn {
        /// Why it was withdrawn.
        reason: String,
        /// Operation that withdrew it.
        by: OperationId,
    },
    /// A newer model or claim formally replaces it.
    Superseded {
        /// Successor source.
        by: SourceId,
        /// Operation that superseded it.
        operation: OperationId,
    },
    /// Its content was swapped for corrected content.
    Replaced {
        /// Successor source.
        by: SourceId,
        /// Operation that replaced it.
        operation: OperationId,
    },
    /// It grew: the successor holds every earlier observation and more.
    Updated {
        /// Successor source.
        by: SourceId,
        /// Operation that updated it.
        operation: OperationId,
    },
}

impl SourceStatus {
    /// Whether the source can enter new results.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        matches!(self, Self::Active)
    }

    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Withdrawn { .. } => "withdrawn",
            Self::Superseded { .. } => "superseded",
            Self::Replaced { .. } => "replaced",
            Self::Updated { .. } => "updated",
        }
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.text(self.as_str());
        match self {
            Self::Active => {}
            Self::Withdrawn { reason, by } => {
                writer.text(reason);
                digest_word(writer, by.digest());
            }
            Self::Superseded { by, operation }
            | Self::Replaced { by, operation }
            | Self::Updated { by, operation } => {
                digest_word(writer, by.digest());
                digest_word(writer, operation.digest());
            }
        }
    }
}

/// One entry of the ledger.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EvidenceSource {
    /// Content identity.
    pub id: SourceId,
    /// The canonical declaration.
    pub declaration: SourceDeclaration,
    /// Observations after lineage resolution.
    pub effective: EffectiveObservations,
    /// Current standing.
    pub status: SourceStatus,
    /// Operation that added it.
    pub added_by: OperationId,
}
