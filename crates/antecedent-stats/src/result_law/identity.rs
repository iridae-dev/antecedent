//! The identity digest of a result law.
//!
//! The digest covers the form tag, every parameter as its bit pattern, the basis and, for
//! draws, the values, weights and alignment key. A mixture is a multiset of weighted
//! components and a product a multiset of factors, so the order the caller listed them in does
//! not change the identity; a draw set is ordered, because its row order is what its alignment
//! key refers to.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CanonicalEncode, CanonicalWriter, SemanticDigest};

use super::ResultLaw;
use super::gaussian::GaussianLaw;
use super::product::ProductFactor;

/// The domain tag of a result-law identity.
const IDENTITY_TAG: &str = "antecedent.result_law.identity.v1";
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
    /// The identity of the law: a digest of its form, parameters, basis and, for draws, their
    /// content and alignment key. Equal laws have equal identities and any changed parameter,
    /// basis or key changes it.
    #[must_use]
    pub fn identity(&self) -> SemanticDigest {
        let mut writer = CanonicalWriter::new(IDENTITY_TAG);
        self.encode(&mut writer);
        SemanticDigest::from_bytes(writer.finish())
    }
}
