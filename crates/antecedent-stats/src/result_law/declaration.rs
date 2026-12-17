//! The declaration a law's identity is built from.
//!
//! A law is named by what it is: its declaration, the coordinates of the quantity each column
//! describes, the reading, subject and basis, the provider (or native mechanism) that produces
//! it, the evidence it rests on and the obligations it carries. None of these depends on a
//! particular set of draws, so two draw sets of one law agree on the identity and differ only in
//! their content digest. Two laws that differ in any one of them are two laws.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CanonicalEncode, CanonicalWriter, SemanticDigest};

use super::coordinates::Coordinates;
use super::error::DeclarationError;
use super::obligation::{LawEvidence, ObligationRef, merge_obligations};
use super::premise::{Premise, ReadingRequirement, Supply, Unmet};
use super::reading::{Basis, Reading, ReadingKind, Subject, TransportRecord};

/// The domain tag of a derived declaration.
const DERIVED_TAG: &str = "antecedent.result_law.declaration.derived.v1";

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

/// Everything a declaration states about a law, as the argument of [`LawDeclaration::new`].
#[derive(Clone, Debug)]
pub struct LawParts {
    /// The digest of the declaration of the law (what produced it and from what).
    pub declaration: SemanticDigest,
    /// The coordinates of every column.
    pub coordinates: Coordinates,
    /// The provider identity digest.
    pub provider: SemanticDigest,
    /// Whether the law was executed by a provider or by a native mechanism.
    pub source: ProviderSource,
    /// The world the quantity lives in.
    pub reading: Reading,
    /// What the law is about.
    pub subject: Subject,
    /// What its randomness is a law of.
    pub basis: Basis,
    /// What the law rests on.
    pub evidence: LawEvidence,
}

/// What a law is, independent of any draws from it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LawDeclaration {
    declaration: SemanticDigest,
    coordinates: Coordinates,
    provider: SemanticDigest,
    source: ProviderSource,
    reading: Reading,
    transport: Option<TransportRecord>,
    subject: Subject,
    basis: Basis,
    evidence: LawEvidence,
    obligations: Vec<ObligationRef>,
}

/// Refuse a reading that disagrees with the regimes of the columns.
fn check_reading(reading: &Reading, coordinates: &Coordinates) -> Result<(), DeclarationError> {
    let kind = reading.kind();
    let columns = coordinates.columns();
    match reading {
        Reading::Observational => {
            for (column, coordinate) in columns.iter().enumerate() {
                if !coordinate.regime().is_observed() {
                    return Err(DeclarationError::ReadingRegime {
                        reading: kind,
                        column,
                        regime_observed: false,
                    });
                }
            }
        }
        Reading::Interventional => {
            for (column, coordinate) in columns.iter().enumerate() {
                if coordinate.regime().is_observed() {
                    return Err(DeclarationError::ReadingRegime {
                        reading: kind,
                        column,
                        regime_observed: true,
                    });
                }
            }
        }
        Reading::Counterfactual { .. } => {
            if columns.iter().all(|coordinate| coordinate.regime().is_observed()) {
                return Err(DeclarationError::ReadingRegime {
                    reading: kind,
                    column: 0,
                    regime_observed: true,
                });
            }
        }
    }
    Ok(())
}

impl LawDeclaration {
    /// A declaration with no obligations and no transport record.
    ///
    /// # Errors
    /// [`DeclarationError::ReadingRegime`] when the reading disagrees with a column's regime:
    /// an observational reading takes only the observed regime, an interventional reading only
    /// regimes with an intervention schedule, and a counterfactual reading at least one regime
    /// with a schedule.
    pub fn new(parts: LawParts) -> Result<Self, DeclarationError> {
        check_reading(&parts.reading, &parts.coordinates)?;
        Ok(Self {
            declaration: parts.declaration,
            coordinates: parts.coordinates,
            provider: parts.provider,
            source: parts.source,
            reading: parts.reading,
            transport: None,
            subject: parts.subject,
            basis: parts.basis,
            evidence: parts.evidence,
            obligations: Vec::new(),
        })
    }

    /// The digest of the declaration of the law.
    #[must_use]
    pub const fn declaration(&self) -> &SemanticDigest {
        &self.declaration
    }

    /// The coordinates of every column.
    #[must_use]
    pub const fn coordinates(&self) -> &Coordinates {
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

    /// The world the quantity lives in.
    #[must_use]
    pub const fn reading(&self) -> &Reading {
        &self.reading
    }

    /// The transport record, when the law has been carried to another population.
    #[must_use]
    pub const fn transport(&self) -> Option<&TransportRecord> {
        self.transport.as_ref()
    }

    /// What the law is about.
    #[must_use]
    pub const fn subject(&self) -> Subject {
        self.subject
    }

    /// What the randomness of the law is a law of.
    #[must_use]
    pub const fn basis(&self) -> Basis {
        self.basis
    }

    /// The evidence the law rests on.
    #[must_use]
    pub const fn evidence(&self) -> &LawEvidence {
        &self.evidence
    }

    /// The obligations the law rests on, sorted and without repeats.
    #[must_use]
    pub fn obligations(&self) -> &[ObligationRef] {
        &self.obligations
    }

    /// The same declaration with another declaration digest.
    #[must_use]
    pub fn with_declaration(mut self, declaration: SemanticDigest) -> Self {
        self.declaration = declaration;
        self
    }

    /// The same declaration with one more evidence identity (see [`LawEvidence::with`]).
    #[must_use]
    pub fn with_evidence(mut self, evidence: SemanticDigest) -> Self {
        self.evidence = self.evidence.with(evidence);
        self
    }

    /// The same declaration with one more obligation.
    #[must_use]
    pub fn with_obligation(mut self, obligation: ObligationRef) -> Self {
        self.obligations.push(obligation);
        self.obligations = antecedent_core::canonical_order::set(self.obligations);
        self
    }

    /// The same declaration carried to another population by a selection diagram.
    #[must_use]
    pub fn with_transport(mut self, transport: TransportRecord) -> Self {
        self.transport = Some(transport);
        self
    }

    /// The same declaration with another basis.
    #[must_use]
    pub fn with_basis(mut self, basis: Basis) -> Self {
        self.basis = basis;
        self
    }

    /// The same declaration with another subject.
    #[must_use]
    pub fn with_subject(mut self, subject: Subject) -> Self {
        self.subject = subject;
        self
    }

    /// The same declaration with another provider identity.
    #[must_use]
    pub fn with_provider(mut self, provider: SemanticDigest) -> Self {
        self.provider = provider;
        self
    }

    /// The same declaration with another provider source.
    #[must_use]
    pub fn with_source(mut self, source: ProviderSource) -> Self {
        self.source = source;
        self
    }

    /// The same declaration with no transport record.
    #[must_use]
    pub fn without_transport(mut self) -> Self {
        self.transport = None;
        self
    }

    /// The same declaration under other coordinates and another reading, checked together.
    ///
    /// # Errors
    /// As [`Self::new`]: the reading must agree with the regimes.
    pub fn with_coordinates_and_reading(
        mut self,
        coordinates: Coordinates,
        reading: Reading,
    ) -> Result<Self, DeclarationError> {
        check_reading(&reading, &coordinates)?;
        self.coordinates = coordinates;
        self.reading = reading;
        Ok(self)
    }

    /// The same declaration under other coordinates.
    ///
    /// # Errors
    /// As [`Self::new`]: the reading must agree with the regimes.
    pub fn with_coordinates(mut self, coordinates: Coordinates) -> Result<Self, DeclarationError> {
        check_reading(&self.reading, &coordinates)?;
        self.coordinates = coordinates;
        Ok(self)
    }

    /// The same declaration under another reading.
    ///
    /// # Errors
    /// As [`Self::new`]: the reading must agree with the regimes.
    pub fn with_reading(mut self, reading: Reading) -> Result<Self, DeclarationError> {
        check_reading(&reading, &self.coordinates)?;
        self.reading = reading;
        Ok(self)
    }

    /// Check the reading, subject and basis of the declaration against what a consumer requires.
    /// A declaration answers this without the law it describes: admission reads declarations.
    ///
    /// # Errors
    /// The first unmet premise with its supply: a reading that a declared model could supply is
    /// an assumption, a subject never substitutes, a parameter law offered where a predictive
    /// law is required is an assumption (an observation model), and a law carried to another
    /// population where the requirement does not admit one needs evidence from the target.
    pub fn reading_admits(&self, requirement: &ReadingRequirement) -> Result<(), Unmet> {
        let found = self.reading.kind();
        let required = requirement.kind();
        if found != required {
            let supply = match (found, required) {
                (
                    ReadingKind::Observational,
                    ReadingKind::Interventional | ReadingKind::Counterfactual,
                )
                | (ReadingKind::Interventional, ReadingKind::Counterfactual) => Supply::Assume,
                _ => Supply::None,
            };
            return Err(Unmet { premise: Premise::Reading { required, found }, supply });
        }
        if let Some(regime) = requirement.regime() {
            let columns = self.coordinates.columns();
            let matches = if found == ReadingKind::Counterfactual {
                columns.iter().any(|column| column.regime() == regime)
            } else {
                columns.iter().all(|column| column.regime() == regime)
            };
            if !matches {
                return Err(Unmet { premise: Premise::Regime, supply: Supply::Assume });
            }
        }
        if let (Some(coupling), Some(declared)) = (requirement.coupling(), self.reading.coupling())
            && coupling != declared
        {
            return Err(Unmet { premise: Premise::Coupling, supply: Supply::Assume });
        }
        if let Some(subject) = requirement.subject()
            && subject != self.subject
        {
            return Err(Unmet {
                premise: Premise::Subject { required: subject, found: self.subject },
                supply: Supply::None,
            });
        }
        let basis = self.basis;
        if !requirement.bases().is_empty() && !requirement.bases().contains(&basis) {
            let supply = if basis.is_parameter_law() { Supply::Assume } else { Supply::None };
            return Err(Unmet { premise: Premise::Basis { found: basis }, supply });
        }
        if self.transport.is_some() && !requirement.allows_transport() {
            return Err(Unmet { premise: Premise::Transported, supply: Supply::Evidence });
        }
        Ok(())
    }

    /// The declaration of a law derived by an operation from `primary` and the `others` (each a
    /// parent declaration with its law identity).
    ///
    /// The coordinates, provider, reading, transport record, subject and basis are the primary
    /// parent's; the operation changes them through the `with_*` methods when it changes them.
    /// The evidence is the union of the parents' (undeclared when any parent's is), the
    /// obligations are the union of the parents' and `added`, and the declaration digest records
    /// every parent identity and the `lineage` of the operation. A premise the operation raises
    /// is an [`ObligationRef`] in `added`: the kind tag, and the digest of a record the operation
    /// already has. A derived law therefore has an identity of its own, and an assessment of a
    /// parent does not carry over to it. The digest does not read the obligations, so the same
    /// parents and lineage keep it.
    #[must_use]
    pub fn derived(
        primary: (&Self, &SemanticDigest),
        others: &[(&Self, &SemanticDigest)],
        lineage: &SemanticDigest,
        added: &[ObligationRef],
    ) -> Self {
        let mut writer = CanonicalWriter::new(DERIVED_TAG);
        writer.word(1 + u64::try_from(others.len()).unwrap_or(u64::MAX));
        writer.bytes(primary.1.as_bytes());
        for (_, identity) in others {
            writer.bytes(identity.as_bytes());
        }
        writer.bytes(lineage.as_bytes());
        let mut derived = primary.0.clone();
        derived.declaration = SemanticDigest::from_bytes(writer.finish());
        for (parent, _) in others {
            derived.evidence = derived.evidence.union(&parent.evidence);
        }
        derived.obligations = merge_obligations(
            std::iter::once(primary.0.obligations.as_slice())
                .chain(others.iter().map(|(parent, _)| parent.obligations.as_slice()))
                .chain(std::iter::once(added)),
        );
        derived
    }
}

impl CanonicalEncode for LawDeclaration {
    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.bytes(self.declaration.as_bytes());
        self.coordinates.encode(writer);
        writer.bytes(self.provider.as_bytes());
        match &self.source {
            ProviderSource::Executed { declaration, receipt } => {
                writer.word(1).bytes(declaration.as_bytes()).bytes(receipt.as_bytes());
            }
            ProviderSource::Native { mechanism_version } => {
                writer.word(2).bytes(mechanism_version.as_bytes());
            }
        }
        self.reading.encode(writer);
        match &self.transport {
            Some(transport) => {
                writer.presence(true);
                transport.encode(writer);
            }
            None => {
                writer.presence(false);
            }
        }
        self.subject.encode(writer);
        self.basis.encode(writer);
        self.evidence.encode(writer);
        writer.digest_set(self.obligations.iter().map(ObligationRef::part_digest).collect());
    }
}
