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
