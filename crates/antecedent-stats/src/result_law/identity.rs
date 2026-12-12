//! The two digests of a result law.
//!
//! The law identity ([`ResultLaw::law_identity`]) names what the law is: its form, basis and
//! coordinate count together with its [`LawDeclaration`]. It does not read a parameter value or
//! a draw, so redrawing from one law leaves it unchanged. The content digest
//! ([`ResultLaw::content_digest`]) covers the form tag, every parameter as its bit pattern, the
//! basis and, for draws, the values, weights and alignment key. A mixture is a multiset of
//! weighted components and a product a multiset of factors, so the order the caller listed
//! them in does not change the content digest; a draw set is ordered, because its row order is
//! what its alignment key refers to.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CanonicalEncode, CanonicalWriter, SemanticDigest};

use super::ResultLaw;
use super::declaration::LawDeclaration;
use super::draws::DrawsLaw;
use super::error::LawForm;
use super::gaussian::GaussianLaw;
use super::product::ProductFactor;

/// The domain tag of a law identity.
const LAW_IDENTITY_TAG: &str = "antecedent.result_law.law_identity.v1";
/// The domain tag of the identity of one draw set.
const DRAWS_IDENTITY_TAG: &str = "antecedent.result_law.draws_identity.v1";
/// The domain tag of a content digest.
const IDENTITY_TAG: &str = "antecedent.result_law.content.v1";
/// The domain tag of one mixture component or product factor inside an identity.
const PART_TAG: &str = "antecedent.result_law.part.v1";

fn word_of(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

fn encode_gaussian(law: &GaussianLaw, writer: &mut CanonicalWriter) {
    writer
        .word(word_of(law.dimension()))
        .reals(law.mean())
        .reals(law.covariance())
        .word(law.basis().tag());
}

fn factor_digest(factor: &ProductFactor) -> [u8; 32] {
    let mut writer = CanonicalWriter::new(PART_TAG);
    match factor {
        ProductFactor::Beta(beta) => {
            writer.word(1).real(beta.a()).real(beta.b());
        }
        ProductFactor::Table(table) => {
            writer.word(2).reals(table.support()).reals(table.probabilities());
        }
        ProductFactor::Gaussian(gaussian) => {
            writer.word(3);
            encode_gaussian(gaussian, &mut writer);
        }
    }
    writer.finish()
}

impl CanonicalEncode for ResultLaw {
    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.word(self.form().tag());
        match self {
            Self::Moments(law) => {
                writer.word(word_of(law.dimension())).reals(law.mean()).reals(law.covariance());
            }
            Self::Gaussian(law) => encode_gaussian(law, writer),
            Self::Mixture(law) => {
                writer.word(law.basis().tag()).word(word_of(law.dimension()));
                let parts = law
                    .weights()
                    .iter()
                    .zip(law.components())
                    .map(|(weight, component)| {
                        let mut part = CanonicalWriter::new(PART_TAG);
                        part.real(*weight);
                        encode_gaussian(component, &mut part);
                        part.finish()
                    })
                    .collect();
                writer.digest_multiset(parts);
            }
            Self::Table(law) => {
                writer.reals(law.support()).reals(law.probabilities());
            }
            Self::LocationScale(law) => {
                writer.real(law.location()).real(law.scale()).real(law.degrees_of_freedom());
            }
            Self::Product(law) => {
                writer.digest_multiset(law.factors().iter().map(factor_digest).collect());
            }
            Self::Draws(law) => {
                writer.word(word_of(law.len())).word(word_of(law.dimension())).reals(law.values());
                writer.presence(law.weights().is_some());
                if let Some(weights) = law.weights() {
                    writer.reals(weights);
                }
                law.alignment().encode(writer);
            }
        }
    }
}

impl ResultLaw {
    /// The content digest: a digest of the form, parameters, basis and, for draws, their values,
    /// weights and alignment key. Equal laws have equal digests and any changed parameter,
    /// basis or key changes it. It is not the identity of the law: two draw sets of one law
    /// have different content digests.
    #[must_use]
    pub fn content_digest(&self) -> SemanticDigest {
        let mut writer = CanonicalWriter::new(IDENTITY_TAG);
        self.encode(&mut writer);
        SemanticDigest::from_bytes(writer.finish())
    }

    /// The identity of the law under `declaration`: a digest of the declaration, the form, the
    /// basis of the form (the normality basis of a Gaussian law, the weight basis of a mixture)
    /// and the number of coordinates. No parameter and no draw enters it, so it is the same for
    /// every draw set of the law and for a law re-estimated under the same declaration.
    #[must_use]
    pub fn law_identity(&self, declaration: &LawDeclaration) -> SemanticDigest {
        let basis = match self {
            Self::Gaussian(law) => Some((1, law.basis().tag())),
            Self::Mixture(law) => Some((2, law.basis().tag())),
            _ => None,
        };
        law_identity_of(self.form(), basis, self.dimension(), declaration)
    }
}

impl DrawsLaw {
    /// The identity of the law this draw set is drawn from, under `declaration`: the same
    /// digest [`ResultLaw::law_identity`] gives the set wrapped as a result law, without
    /// copying the draws. No value, weight or alignment key enters it.
    #[must_use]
    pub fn law_identity(&self, declaration: &LawDeclaration) -> SemanticDigest {
        law_identity_of(LawForm::Draws, None, self.dimension(), declaration)
    }
}

fn law_identity_of(
    form: LawForm,
    basis: Option<(u64, u64)>,
    dimension: usize,
    declaration: &LawDeclaration,
) -> SemanticDigest {
    let mut writer = CanonicalWriter::new(LAW_IDENTITY_TAG);
    writer.word(form.tag());
    match basis {
        Some((kind, tag)) => {
            writer.word(kind).word(tag);
        }
        None => {
            writer.word(0);
        }
    }
    writer.word(word_of(dimension));
    declaration.encode(&mut writer);
    SemanticDigest::from_bytes(writer.finish())
}

/// The identity of one draw set of a law: derived from the law identity, the random stream
/// (a digest of its seed and layout) and the draw count. Two draw sets of one law differ in
/// stream or count and agree in the law identity they derive from.
#[must_use]
pub fn draws_identity(
    law_identity: &SemanticDigest,
    stream: &SemanticDigest,
    count: usize,
) -> SemanticDigest {
    let mut writer = CanonicalWriter::new(DRAWS_IDENTITY_TAG);
    writer.bytes(law_identity.as_bytes()).bytes(stream.as_bytes()).word(word_of(count));
    SemanticDigest::from_bytes(writer.finish())
}
