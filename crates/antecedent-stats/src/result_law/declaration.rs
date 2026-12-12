//! The declaration a law's identity is built from.
//!
//! A law is named by what it is: its declaration, the coordinates of the quantity it describes,
//! the provider (or native mechanism) that produces it, the intervention it is evaluated under
//! and the evidence it rests on. None of these depends on a particular set of draws, so two draw
//! sets of one law agree on the identity and differ only in their content digest.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CanonicalEncode, CanonicalWriter, SemanticDigest};

/// The domain tag of a derived declaration.
const DERIVED_TAG: &str = "antecedent.result_law.declaration.derived.v1";

/// The coordinates of the quantity a law describes, each as the digest of its declaration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QuantityCoordinates {
    /// The population the quantity is about.
    pub population: SemanticDigest,
    /// The regime or intervention the quantity is defined under.
    pub regime: SemanticDigest,
    /// The horizon.
    pub horizon: SemanticDigest,
    /// The functional of the outcome.
    pub functional: SemanticDigest,
    /// The units.
    pub units: SemanticDigest,
}

/// Where a law comes from: an executed provider or a native mechanism.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ProviderSource {
    /// A law executed by a provider: the declaration and receipt digests that the provider
    /// protocol's identity rule fixes.
    Executed {
        /// The provider's declaration digest.
        declaration: SemanticDigest,
        /// The execution receipt digest.
        receipt: SemanticDigest,
    },
    /// A native law: the version of the mechanism that produces it.
    Native {
        /// The mechanism version digest.
        mechanism_version: SemanticDigest,
    },
}

/// What a law is, independent of any draws from it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LawDeclaration {
    declaration: SemanticDigest,
    coordinates: QuantityCoordinates,
    provider: SemanticDigest,
    source: ProviderSource,
    intervention: SemanticDigest,
    evidence: Vec<SemanticDigest>,
}

impl LawDeclaration {
    /// A declaration. `evidence` is the set of ledger identities the law was fitted on; its
    /// order and repeats do not matter.
    #[must_use]
    pub fn new(
        declaration: SemanticDigest,
        coordinates: QuantityCoordinates,
        provider: SemanticDigest,
        source: ProviderSource,
        intervention: SemanticDigest,
        mut evidence: Vec<SemanticDigest>,
    ) -> Self {
        evidence.sort();
        evidence.dedup();
        Self { declaration, coordinates, provider, source, intervention, evidence }
    }

    /// The digest of the declaration of the law.
    #[must_use]
    pub const fn declaration(&self) -> &SemanticDigest {
        &self.declaration
    }

    /// The coordinates of the quantity.
    #[must_use]
    pub const fn coordinates(&self) -> &QuantityCoordinates {
        &self.coordinates
    }

    /// The provider identity digest.
    #[must_use]
    pub const fn provider(&self) -> &SemanticDigest {
        &self.provider
    }

    /// The provider source: executed or native.
    #[must_use]
    pub const fn source(&self) -> &ProviderSource {
        &self.source
    }

    /// The intervention the law is evaluated under.
    #[must_use]
    pub const fn intervention(&self) -> &SemanticDigest {
        &self.intervention
    }

    /// The evidence ledger identities the law rests on, sorted and without repeats.
    #[must_use]
    pub fn evidence(&self) -> &[SemanticDigest] {
        &self.evidence
    }

    /// The same declaration with another declaration digest.
    #[must_use]
    pub fn with_declaration(mut self, declaration: SemanticDigest) -> Self {
        self.declaration = declaration;
        self
    }

    /// The same declaration with `evidence` added to the set.
    #[must_use]
    pub fn with_evidence(mut self, evidence: SemanticDigest) -> Self {
        self.evidence.push(evidence);
        self.evidence.sort();
        self.evidence.dedup();
        self
    }

    /// The declaration of a law derived from the law whose identity is `base_identity` by the
    /// step whose lineage digest is `lineage`: the coordinates, provider, intervention and
    /// evidence are kept, and the declaration digest records the base identity and the
    /// lineage. A derived law therefore has an identity of its own, and an assessment of the
    /// base law does not carry over to it.
    #[must_use]
    pub fn derived(&self, base_identity: &SemanticDigest, lineage: &SemanticDigest) -> Self {
        let digest = CanonicalWriter::new(DERIVED_TAG)
            .bytes(base_identity.as_bytes())
            .bytes(lineage.as_bytes())
            .finish();
        let mut derived = self.clone();
        derived.declaration = SemanticDigest::from_bytes(digest);
        derived
    }
}

impl CanonicalEncode for LawDeclaration {
    fn encode(&self, writer: &mut CanonicalWriter) {
        let c = &self.coordinates;
        writer
            .bytes(self.declaration.as_bytes())
            .bytes(c.population.as_bytes())
            .bytes(c.regime.as_bytes())
            .bytes(c.horizon.as_bytes())
            .bytes(c.functional.as_bytes())
            .bytes(c.units.as_bytes())
            .bytes(self.provider.as_bytes());
        match &self.source {
            ProviderSource::Executed { declaration, receipt } => {
                writer.word(1).bytes(declaration.as_bytes()).bytes(receipt.as_bytes());
            }
            ProviderSource::Native { mechanism_version } => {
                writer.word(2).bytes(mechanism_version.as_bytes());
            }
        }
        writer.bytes(self.intervention.as_bytes());
        writer.digest_set(self.evidence.iter().map(|d| *d.as_bytes()).collect());
    }
}
