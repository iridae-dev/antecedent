//! The obligations and evidence a law rests on, as identities.
//!
//! The records themselves live above this crate; a declaration carries only their identities.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CanonicalEncode, CanonicalWriter, SemanticDigest};

/// The domain tag of one obligation reference inside a declaration.
const OBLIGATION_TAG: &str = "antecedent.result_law.obligation.v1";

/// An obligation a law rests on: the identity of its record and a short tag for its kind.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ObligationRef {
    digest: SemanticDigest,
    kind: String,
}

impl ObligationRef {
    /// An obligation reference. `kind` is a short stable tag (for example `positivity`).
    #[must_use]
    pub fn new(digest: SemanticDigest, kind: impl Into<String>) -> Self {
        Self { digest, kind: kind.into() }
    }

    /// The identity of the obligation record.
    #[must_use]
    pub const fn digest(&self) -> &SemanticDigest {
        &self.digest
    }

    /// The kind tag.
    #[must_use]
    pub fn kind(&self) -> &str {
        &self.kind
    }

    pub(super) fn part_digest(&self) -> [u8; 32] {
        let mut writer = CanonicalWriter::new(OBLIGATION_TAG);
        writer.bytes(self.digest.as_bytes()).text(&self.kind);
        writer.finish()
    }
}

/// The union of obligation lists as one sorted list without repeats.
pub(super) fn merge_obligations<'a>(
    lists: impl IntoIterator<Item = &'a [ObligationRef]>,
) -> Vec<ObligationRef> {
    let mut all: Vec<ObligationRef> = lists.into_iter().flatten().cloned().collect();
    all.sort();
    all.dedup();
    all
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum EvidenceState {
    Undeclared,
    Declared(Vec<SemanticDigest>),
}

/// The ledger identities a law was fitted, tuned or conditioned on.
///
/// "Undeclared" and "no evidence" are different statements: a law known to rest on no
/// observations declares an empty set, and a law whose producer did not say what it rests on has
/// undeclared evidence, against which no overlap check is decidable.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LawEvidence {
    state: EvidenceState,
}

impl LawEvidence {
    /// The producer did not say what the law rests on.
    #[must_use]
    pub const fn undeclared() -> Self {
        Self { state: EvidenceState::Undeclared }
    }

    /// The law rests on no observations.
    #[must_use]
    pub const fn none() -> Self {
        Self { state: EvidenceState::Declared(Vec::new()) }
    }

    /// The law rests on exactly these ledger identities; order and repeats do not matter.
    #[must_use]
    pub fn declared(mut identities: Vec<SemanticDigest>) -> Self {
        identities.sort();
        identities.dedup();
        Self { state: EvidenceState::Declared(identities) }
    }

    /// Whether the producer declared the evidence (possibly as the empty set).
    #[must_use]
    pub const fn is_declared(&self) -> bool {
        matches!(self.state, EvidenceState::Declared(_))
    }

    /// The declared identities, sorted and without repeats; empty when undeclared. Use
    /// [`Self::is_declared`] to tell the two empty cases apart.
    #[must_use]
    pub fn identities(&self) -> &[SemanticDigest] {
        match &self.state {
            EvidenceState::Undeclared => &[],
            EvidenceState::Declared(identities) => identities,
        }
    }

    /// The same evidence with one more identity. Undeclared evidence stays undeclared: knowing
    /// one thing the law rests on does not say what else it rests on.
    #[must_use]
    pub fn with(mut self, identity: SemanticDigest) -> Self {
        if let EvidenceState::Declared(identities) = &mut self.state {
            identities.push(identity);
            identities.sort();
            identities.dedup();
        }
        self
    }

    /// The evidence of a law built from this one and `other`: undeclared when either is,
    /// otherwise the union.
    #[must_use]
    pub fn union(&self, other: &Self) -> Self {
        match (&self.state, &other.state) {
            (EvidenceState::Declared(a), EvidenceState::Declared(b)) => {
                Self::declared(a.iter().chain(b).copied().collect())
            }
            _ => Self::undeclared(),
        }
    }
}

impl CanonicalEncode for LawEvidence {
    /// Tags are append-only: `1` undeclared, `2` a declared set.
    fn encode(&self, writer: &mut CanonicalWriter) {
        match &self.state {
            EvidenceState::Undeclared => {
                writer.word(1);
            }
            EvidenceState::Declared(identities) => {
                writer.word(2).digest_set(identities.iter().map(|d| *d.as_bytes()).collect());
            }
        }
    }
}
