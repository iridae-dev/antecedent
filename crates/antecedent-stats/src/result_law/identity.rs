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

#[cfg(test)]
mod association_tests {
    use super::super::{
        AlignmentKey, BetaFactor, DrawsLaw, GaussianLaw, Independence, LinearFunctional,
        MixtureBasis, MixtureLaw, NormalityBasis, ProductFactor, ProductLaw, ResultLaw, TableLaw,
    };
    use std::collections::BTreeMap;

    #[test]
    fn admitted_gaussian_and_product_bind_coordinate_axes_and_basis() {
        let token =
            Independence::from_evidence(antecedent_core::SemanticDigest::from_bytes([1; 32]));
        let contrast = LinearFunctional::new(vec![1.0, -1.0], 0.0).unwrap();
        let mut cases = Vec::new();
        for reverse_mean in [false, true] {
            for reverse_variance in [false, true] {
                for correlation_sign in [false, true] {
                    for asymptotic in [false, true] {
                        let mean = if reverse_mean { vec![3.0, 1.0] } else { vec![1.0, 3.0] };
                        let (a, b) = if reverse_variance { (4.0, 1.0) } else { (1.0, 4.0) };
                        let c = if correlation_sign { 0.5 } else { -0.5 };
                        let basis = if asymptotic {
                            NormalityBasis::AsymptoticSamplingDistribution
                        } else {
                            NormalityBasis::DeclaredModelLaw
                        };
                        // Both covariance matrices have determinant 3.75 > 0.
                        let law = GaussianLaw::new(mean.clone(), &[a, c, c, b], basis).unwrap();
                        let (contrast_mean, variance) = law.functional_moments(&contrast).unwrap();
                        assert!((contrast_mean - (mean[0] - mean[1])).abs() < 1e-12);
                        assert!((variance - (5.0 - 2.0 * c)).abs() < 1e-12);
                        assert_eq!(law.mean(), mean.as_slice());
                        assert_eq!(law.covariance(), &[a, c, c, b]);
                        assert!(
                            ProductLaw::new(vec![ProductFactor::Gaussian(law.clone())], &token)
                                .is_err()
                        );
                        let standalone = ResultLaw::Gaussian(law).content_digest();
                        // A scalar marginal retains its own variance but loses correlation.
                        let marginal = GaussianLaw::new(vec![mean[0]], &[a], basis).unwrap();
                        let factors = vec![
                            ProductFactor::Gaussian(marginal),
                            ProductFactor::Beta(BetaFactor::new(1.0, 2.0).unwrap()),
                        ];
                        let product =
                            ResultLaw::Product(ProductLaw::new(factors.clone(), &token).unwrap())
                                .content_digest();
                        let reversed = ResultLaw::Product(
                            ProductLaw::new(factors.into_iter().rev().collect(), &token).unwrap(),
                        )
                        .content_digest();
                        assert_eq!(product, reversed);
                        cases.push((
                            (reverse_mean, reverse_variance, correlation_sign, asymptotic),
                            standalone,
                            product,
                        ));
                    }
                }
            }
        }
        for (key, standalone, product) in &cases {
            for (other_key, other_standalone, other_product) in &cases {
                assert_eq!(key == other_key, standalone == other_standalone);
                assert_eq!(
                    (key.0, key.1, key.3) == (other_key.0, other_key.1, other_key.3),
                    product == other_product
                );
            }
        }
        assert!(
            GaussianLaw::new(
                vec![1.0, 3.0],
                &[1.0, 3.0, 3.0, 4.0],
                NormalityBasis::DeclaredModelLaw
            )
            .is_err()
        );
    }

    #[test]
    fn mixture_normalization_and_identity_preserve_weight_component_pairs() {
        let weights = [0.1_f64, 0.2, 0.7];
        let means = [0.0_f64, 1.0, 2.0];
        let component =
            |mean| GaussianLaw::new(vec![mean], &[1.0], NormalityBasis::DeclaredModelLaw).unwrap();
        let build = |order: [usize; 3], swapped: bool| {
            let mut w = order.iter().map(|&i| weights[i]).collect::<Vec<_>>();
            if swapped {
                w.swap(0, 1);
            }
            let expected = w
                .iter()
                .zip(order)
                .map(|(&weight, i)| ((weight.to_bits(), means[i].to_bits()), 1_u32))
                .collect::<BTreeMap<_, _>>();
            let law = MixtureLaw::new(
                w,
                order.iter().map(|&i| component(means[i])).collect(),
                MixtureBasis::DeclaredPrior,
            )
            .unwrap();
            (law, expected)
        };
        let mut cases = Vec::new();
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    if a != b && a != c && b != c {
                        cases.push(build([a, b, c], false));
                    }
                }
            }
        }
        cases.push(build([0, 1, 2], true));
        let key = |law: &MixtureLaw| {
            let mut map = BTreeMap::new();
            for (&weight, component) in law.weights().iter().zip(law.components()) {
                *map.entry((weight.to_bits(), component.mean()[0].to_bits())).or_insert(0_u32) += 1;
            }
            map
        };
        let expected = [
            (0.1_f64.to_bits(), 0.0_f64.to_bits()),
            (0.2_f64.to_bits(), 1.0_f64.to_bits()),
            (0.7_f64.to_bits(), 2.0_f64.to_bits()),
        ]
        .into_iter()
        .map(|pair| (pair, 1))
        .collect::<BTreeMap<_, _>>();
        for (law, reference) in &cases {
            assert_eq!(key(law), *reference);
        }
        for (law, reference) in &cases[..6] {
            assert_eq!(*reference, expected);
            let reversed = &cases[0].0;
            assert!((law.mean()[0] - 1.6).abs() < 1e-14);
            assert!((law.mean()[0] - reversed.mean()[0]).abs() < 1e-14);
            let f = LinearFunctional::coordinate(1, 0).unwrap();
            let cdf = law.cdf(&f, 0.5).unwrap();
            let expected_cdf = 0.1 * 0.691_462_461_274_013_1
                + 0.2 * 0.308_537_538_725_986_9
                + 0.7 * 0.066_807_201_268_858_07;
            assert!((cdf - expected_cdf).abs() < 1e-7);
            assert!((cdf - reversed.cdf(&f, 0.5).unwrap()).abs() < 1e-14);
        }
        for (left, left_key) in &cases {
            for (right, right_key) in &cases {
                assert_eq!(
                    ResultLaw::Mixture(left.clone()).content_digest()
                        == ResultLaw::Mixture(right.clone()).content_digest(),
                    left_key == right_key
                );
            }
        }
        // Repeated components remain separate occurrences, even when their total
        // mass agrees with one combined component.
        let split = MixtureLaw::new(
            vec![0.2, 0.3, 0.5],
            vec![component(0.0), component(0.0), component(1.0)],
            MixtureBasis::DeclaredPrior,
        )
        .unwrap();
        let combined = MixtureLaw::new(
            vec![0.5, 0.5],
            vec![component(0.0), component(1.0)],
            MixtureBasis::DeclaredPrior,
        )
        .unwrap();
        assert_ne!(
            ResultLaw::Mixture(split).content_digest(),
            ResultLaw::Mixture(combined).content_digest()
        );
        assert_legacy_normalization_and_limits(&component, &build);
    }

    fn assert_legacy_normalization_and_limits(
        component: &impl Fn(f64) -> GaussianLaw,
        build: &impl Fn([usize; 3], bool) -> (MixtureLaw, BTreeMap<(u64, u64), u32>),
    ) {
        // The legacy left-to-right normalizer for this valid order differs from the
        // new normalizer; retained historical bytes must not be reconstructed from it.
        let legacy_total = [0.7_f64, 0.2, 0.1].iter().sum::<f64>();
        assert_ne!(legacy_total.to_bits(), 1.0_f64.to_bits());
        let (reversed, _) = build([2, 1, 0], false);
        assert_ne!(reversed.weights()[0].to_bits(), (0.7 / legacy_total).to_bits());
        // Existing exact half weights keep their bits; tolerance still admits a close sum
        // and refuses a clearly out-of-bound sum.
        let old = MixtureLaw::new(
            vec![0.5, 0.5],
            vec![component(0.0), component(1.0)],
            MixtureBasis::DeclaredPrior,
        )
        .unwrap();
        assert_eq!(old.weights(), &[0.5, 0.5]);
        assert!(
            MixtureLaw::new(
                vec![0.5, 0.5 + 5e-10],
                vec![component(0.0), component(1.0)],
                MixtureBasis::DeclaredPrior
            )
            .is_ok()
        );
        assert!(
            MixtureLaw::new(
                vec![0.5, 0.5 + 2e-9],
                vec![component(0.0), component(1.0)],
                MixtureBasis::DeclaredPrior
            )
            .is_err()
        );
        assert!(
            MixtureLaw::new(
                vec![0.5, -0.5],
                vec![component(0.0), component(1.0)],
                MixtureBasis::DeclaredPrior
            )
            .is_err()
        );
    }

    #[test]
    fn table_support_and_draw_rows_keep_coordinate_order() {
        let table = |support, probabilities| {
            ResultLaw::Table(TableLaw::new(support, probabilities).unwrap()).content_digest()
        };
        assert_ne!(
            table(vec![0.0, 1.0], vec![0.25, 0.75]),
            table(vec![0.0, 1.0], vec![0.75, 0.25])
        );
        assert!(TableLaw::new(vec![1.0, 0.0], vec![0.75, 0.25]).is_err());
        assert!(TableLaw::new(vec![0.0, 0.0], vec![0.25, 0.75]).is_err());
        let draws = |values, weights| {
            ResultLaw::Draws(
                DrawsLaw::new(values, 1, Some(weights), AlignmentKey::Unaligned).unwrap(),
            )
            .content_digest()
        };
        assert_ne!(
            draws(vec![1.0, 2.0], vec![0.25, 0.75]),
            draws(vec![2.0, 1.0], vec![0.75, 0.25])
        );
        assert_ne!(
            draws(vec![1.0, 2.0], vec![0.25, 0.75]),
            draws(vec![1.0, 2.0], vec![0.75, 0.25])
        );
    }

    #[test]
    fn product_identity_tracks_factor_multiset_including_repeats() {
        let token =
            Independence::from_evidence(antecedent_core::SemanticDigest::from_bytes([1; 32]));
        let factor = |i| match i {
            0 => ProductFactor::Beta(BetaFactor::new(1.0, 2.0).unwrap()),
            1 => ProductFactor::Beta(BetaFactor::new(2.0, 1.0).unwrap()),
            _ => ProductFactor::Table(TableLaw::new(vec![0.0, 1.0], vec![0.25, 0.75]).unwrap()),
        };
        let mut cases = Vec::new();
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    let ids = [a, b, c];
                    let key = ids.iter().fold(BTreeMap::new(), |mut counts, id| {
                        *counts.entry(*id).or_insert(0_u32) += 1;
                        counts
                    });
                    let law = ProductLaw::new(ids.iter().map(|&id| factor(id)).collect(), &token)
                        .unwrap();
                    cases.push((ResultLaw::Product(law).content_digest(), key));
                }
            }
        }
        for (left, left_key) in &cases {
            for (right, right_key) in &cases {
                assert_eq!(left == right, left_key == right_key);
            }
        }
        assert!(ProductLaw::new(vec![], &token).is_err());
    }
}
