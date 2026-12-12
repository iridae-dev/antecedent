//! What makes two draw sets rows of one joint law, and the token that carries an independence
//! assertion into an operation that assumes it.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CanonicalEncode, CanonicalWriter, SemanticDigest};

/// The declared reason that row `i` of one draw set and row `i` of another are one realisation.
///
/// Equal keys say the pairing was constructed by the same mechanism. A key never says that two
/// unrelated sets happen to share a draw count.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum AlignmentKey {
    /// Rows are the same observations, identified by a digest of their row keys.
    RowKeys(SemanticDigest),
    /// Rows are the same resamples of one scheme under one seed.
    ResampleIndex {
        /// Digest of the resampling scheme.
        scheme: SemanticDigest,
        /// The seed of the resampling stream.
        seed: u64,
        /// The number of replicates.
        replicates: u64,
    },
    /// Rows are the same iterations of one sampler run and chain layout.
    DrawIndex {
        /// Digest of the run.
        run: SemanticDigest,
        /// Digest of the chain layout (chains, warm-up, thinning).
        chain_layout: SemanticDigest,
    },
    /// Rows are paired by a block the caller declared.
    DeclaredBlock(SemanticDigest),
    /// No pairing is claimed: the rows of this set pair with nothing.
    Unaligned,
}

/// The domain tag of a derived key.
const DERIVED_TAG: &str = "antecedent.result_law.alignment.derived.v1";

impl AlignmentKey {
    /// The key of the rows of a set produced from this set by a step that is not a draw-by-draw
    /// transformation (a reweighting or a resampling), where `step` is the digest of that step
    /// and its inputs. The result is a declared block that names this key and the step: it is
    /// equal to no other set's key unless that set went through the same step from the same
    /// key, so the rows of the transformed set are never taken for the rows of the original.
    /// An unaligned set stays unaligned: it paired with nothing and still does.
    ///
    /// A transformation applied to every draw on its own (a linear map) keeps the key and does
    /// not call this.
    #[must_use]
    pub fn derived(&self, step: &SemanticDigest) -> Self {
        if matches!(self, Self::Unaligned) {
            return Self::Unaligned;
        }
        let mut writer = CanonicalWriter::new(DERIVED_TAG);
        self.encode(&mut writer);
        writer.bytes(step.as_bytes());
        Self::DeclaredBlock(SemanticDigest::from_bytes(writer.finish()))
    }
}

impl CanonicalEncode for AlignmentKey {
    /// Tags are append-only: `1` row keys, `2` resample index, `3` draw index, `4` declared
    /// block, `5` unaligned.
    fn encode(&self, writer: &mut CanonicalWriter) {
        match self {
            Self::RowKeys(digest) => {
                writer.word(1).bytes(digest.as_bytes());
            }
            Self::ResampleIndex { scheme, seed, replicates } => {
                writer.word(2).bytes(scheme.as_bytes()).word(*seed).word(*replicates);
            }
            Self::DrawIndex { run, chain_layout } => {
                writer.word(3).bytes(run.as_bytes()).bytes(chain_layout.as_bytes());
            }
            Self::DeclaredBlock(digest) => {
                writer.word(4).bytes(digest.as_bytes());
            }
            Self::Unaligned => {
                writer.word(5);
            }
        }
    }
}

/// Whether two draw sets with these keys are rows of one joint law: the keys are equal and
/// neither is [`AlignmentKey::Unaligned`]. Two unaligned sets are not jointly usable, even
/// though their keys are equal.
#[must_use]
pub fn jointly_usable(a: &AlignmentKey, b: &AlignmentKey) -> bool {
    a == b && !matches!(a, AlignmentKey::Unaligned)
}

/// An assertion that two laws are independent, carrying the digest of the evidence for it.
///
/// A token is constructed only by [`Independence::from_evidence`], which the evidence ledger's
/// independence check calls once it has established the independence. An operation that
/// assumes independence takes a token by reference, so the assumption cannot be made by
/// accident.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Independence {
    evidence: SemanticDigest,
}

impl Independence {
    /// A token naming the evidence of independence. Call only from the check that established
    /// it.
    #[doc(hidden)]
    #[must_use]
    pub const fn from_evidence(evidence: SemanticDigest) -> Self {
        Self { evidence }
    }

    /// The digest of the evidence the token was issued for.
    #[must_use]
    pub const fn evidence(&self) -> SemanticDigest {
        self.evidence
    }
}
