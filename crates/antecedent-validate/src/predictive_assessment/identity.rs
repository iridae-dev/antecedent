//! Canonical identities of an assessment's inputs.
//!
//! Every digest is a typed, length-delimited canonical encoding (BLAKE3 under a
//! domain tag); no Debug, JSON or repr text is hashed. Floats enter as their
//! IEEE-754 bit pattern under the format version [`IDENTITY_VERSION`]. Cases are
//! encoded in the canonical case order, and a sample's draws sorted, so listing
//! the cases or the draws in another order leaves every digest unchanged.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::ProviderObjectIdentity;
use antecedent_core::CanonicalWriter;
use antecedent_core::canonical_order::TotalReal;

use super::design::{DependenceDeclaration, ResolvedDesign, ValidationDesign};
use super::law::{ForecastLaw, Horizon, LawSource, Outcome, PredictiveTarget, PredictorLaws};
use super::overlap::{FitDeclaration, OverlapPolicy};
use super::score::{EnsembleCrpsForm, ScoreKind};

/// Base version word written into every assessment identity. Caller-minted
/// provenance is an appended domain-tagged extension; all-ledger identities
/// retain their original base encoding.
pub const IDENTITY_VERSION: u64 = 1;

/// The identities of one assessment: what a consumer holding only the bytes and
/// an independently retained identity compares.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AssessmentIdentity {
    /// Digest of the observation target, identities and outcomes.
    pub observations: String,
    /// Digest of each predictor (name, source, target, fit declaration, laws), by name.
    pub predictors: Vec<(String, String)>,
    /// Digest of the validation design and the declared dependence.
    pub design: String,
    /// Digest of the scoring and diagnostic configuration.
    pub configuration: String,
    /// Digest over all of the above.
    pub digest: String,
}

impl AssessmentIdentity {
    /// The first field that differs from `other`, in a fixed order.
    #[must_use]
    pub fn first_difference(&self, other: &Self) -> Option<&'static str> {
        if self.observations != other.observations {
            Some("observations")
        } else if self.predictors != other.predictors {
            Some("predictor_laws")
        } else if self.design != other.design {
            Some("validation_design")
        } else if self.configuration != other.configuration {
            Some("configuration")
        } else if self.digest != other.digest {
            Some("identity")
        } else {
            None
        }
    }
}

fn target(writer: &mut CanonicalWriter, value: &PredictiveTarget) {
    writer.text(&value.quantity).text(&value.population).text(&value.units);
    match value.horizon {
        Horizon::Contemporaneous => writer.word(0),
        Horizon::Steps(steps) => writer.word(1).word(u64::from(steps)),
    };
}

fn provider(writer: &mut CanonicalWriter, identity: &ProviderObjectIdentity) {
    writer
        .text(&identity.provider_id)
        .text(&identity.object_id)
        .text(&identity.version_id)
        .text(&identity.snapshot_id)
        .text(&identity.request_id);
}

fn law(writer: &mut CanonicalWriter, value: &ForecastLaw) {
    writer.text(value.kind().name());
    match value {
        ForecastLaw::Gaussian { mean, sd } => {
            writer.real(*mean).real(*sd);
        }
        ForecastLaw::Bernoulli { probability } => {
            writer.real(*probability);
        }
        ForecastLaw::Categorical { probabilities } => {
            writer.reals(probabilities);
        }
        ForecastLaw::FiniteReal { support, probabilities } => {
            writer.reals(support).reals(probabilities);
        }
        ForecastLaw::EmpiricalSample { draws } => {
            writer.real_multiset(draws);
        }
        ForecastLaw::PointEvaluated { log_density, cdf_below, cdf_at } => {
            writer.opt_real(*log_density).real(*cdf_below).real(*cdf_at);
        }
        ForecastLaw::JointFinite { dimension, atoms, probabilities } => {
            writer.word(*dimension as u64).reals(atoms).reals(probabilities);
        }
        ForecastLaw::JointSample { dimension, draws } => {
            // Rows are ordered lexicographically so the draw order is immaterial.
            let rows: Vec<Vec<TotalReal>> = draws
                .chunks_exact(*dimension)
                .map(|row| row.iter().copied().map(TotalReal).collect())
                .collect();
            writer.word(*dimension as u64);
            // Each row has the framed dimension, so a row carries no count.
            writer.sorted_multiset(rows, |writer, row| {
                writer.ordered_items_uncounted(row, |writer, value| {
                    writer.real(value.0);
                });
            });
        }
    }
}

/// Digest of the observations in canonical order.
pub(crate) fn observations_digest(
    observed: &PredictiveTarget,
    keys: &[super::law::ObservationKey],
    outcomes: &[Outcome],
    order: &[usize],
    bind_provenance: bool,
) -> String {
    let mut writer = CanonicalWriter::new("antecedent.predictive_assessment.observations");
    writer.word(IDENTITY_VERSION);
    target(&mut writer, observed);
    writer.ordered_items(order, |writer, &i| {
        let (Some(key), Some(outcome)) = (keys.get(i), outcomes.get(i)) else {
            // A case without its identity or outcome is not a valid assessment; the marker
            // keeps the encoding total and distinct from every valid one.
            writer.word(u64::MAX);
            return;
        };
        writer.bytes(key.as_bytes());
        match outcome {
            Outcome::Real(y) => {
                writer.word(0).real(*y);
            }
            Outcome::Category(c) => {
                writer.word(1).word(u64::from(*c));
            }
            Outcome::Vector(values) => {
                writer.word(2).reals(values);
            }
        }
    });
    if bind_provenance && keys.iter().any(super::law::ObservationKey::is_caller_minted) {
        writer.text("caller_minted_provenance_v2");
        writer.ordered_items(order, |writer, &i| {
            writer.word(keys.get(i).map_or(u64::MAX, |key| u64::from(key.is_caller_minted())));
        });
    }
    writer.finish_hex()
}

/// Digest of one predictor with its cases in canonical order.
pub(crate) fn predictor_digest(
    predictor: &PredictorLaws,
    order: &[usize],
    bind_provenance: bool,
) -> String {
    let mut writer = CanonicalWriter::new("antecedent.predictive_assessment.predictor");
    writer.word(IDENTITY_VERSION).text(&predictor.name).text(predictor.source.class());
    match &predictor.source {
        LawSource::Native { model } => {
            writer.text(model);
        }
        LawSource::Provider { identity, trust } => {
            provider(&mut writer, identity);
            writer.text(trust.name());
        }
        LawSource::Callback { description } => {
            writer.text(description);
        }
    }
    target(&mut writer, &predictor.target);
    match &predictor.fit {
        FitDeclaration::FittedOn(keys) => {
            writer.word(1).digest_set(keys.iter().map(|key| *key.as_bytes()).collect());
        }
        FitDeclaration::NotFitted => {
            writer.word(2);
        }
        FitDeclaration::Undeclared { reason } => {
            writer.word(3).text(reason);
        }
        FitDeclaration::PerCase(fits) => {
            writer.word(4);
            writer.ordered_items(order, |writer, &index| match fits.get(index) {
                Some(FitDeclaration::FittedOn(keys)) => {
                    let sorted = super::overlap::sorted_distinct(keys);
                    writer.word(1);
                    writer.ordered_items(&sorted, |writer, key| {
                        writer.bytes(key.as_bytes());
                        if bind_provenance {
                            writer.word(u64::from(key.is_caller_minted()));
                        }
                    });
                }
                Some(FitDeclaration::NotFitted) => {
                    writer.word(2);
                }
                Some(FitDeclaration::Undeclared { reason }) => {
                    writer.word(3).text(reason);
                }
                Some(FitDeclaration::PerCase(_)) | None => {
                    writer.word(0);
                }
            });
        }
    }
    writer.ordered_items(order, |writer, &i| {
        match predictor.laws.get(i) {
            Some(value) => law(writer, value),
            // A missing law is not a valid assessment; the marker keeps the encoding total.
            None => {
                writer.word(u64::MAX);
            }
        }
    });
    if bind_provenance && let FitDeclaration::FittedOn(keys) = &predictor.fit {
        let sorted = super::overlap::sorted_distinct(keys);
        if sorted.iter().any(super::law::ObservationKey::is_caller_minted) {
            writer.text("caller_minted_fit_provenance_v2");
            writer.ordered_items(&sorted, |writer, key| {
                writer.word(u64::from(key.is_caller_minted()));
            });
        }
    }
    writer.finish_hex()
}

/// Digest of the design and the declared dependence in canonical order.
pub(crate) fn design_digest(
    design: &ValidationDesign,
    dependence: Option<&DependenceDeclaration>,
    resolved: &ResolvedDesign,
) -> String {
    let mut writer = CanonicalWriter::new("antecedent.predictive_assessment.design");
    writer.word(IDENTITY_VERSION).text(design.name());
    match design {
        ValidationDesign::HeldOutSplit | ValidationDesign::Blocked { .. } => {}
        ValidationDesign::RollingOrigin { horizon_steps, .. } => {
            writer.word(u64::from(*horizon_steps));
        }
        ValidationDesign::SimulationStream { stream } => {
            writer.text(stream);
        }
    }
    writer.ordered_items(&resolved.fold_of, |writer, fold| {
        writer.opt_word(*fold);
    });
    match dependence {
        None => {
            writer.text("undeclared");
        }
        Some(declared) => {
            writer.text(declared.name());
            match declared {
                DependenceDeclaration::Iid => {}
                DependenceDeclaration::Serial { truncation_lag, .. } => {
                    writer.word(u64::from(*truncation_lag));
                    let time: Vec<u64> = resolved.time.iter().flatten().copied().collect();
                    writer.words(&time);
                }
                DependenceDeclaration::Cluster { .. } => {
                    let labels: Vec<u32> = resolved.cluster.iter().flatten().copied().collect();
                    writer.u32s(&labels);
                }
            }
        }
    }
    writer.finish_hex()
}

/// The scoring and diagnostic configuration of an assessment.
pub(crate) struct ConfigurationRef<'a> {
    pub scores: &'a [ScoreKind],
    pub ensemble_crps: EnsembleCrpsForm,
    pub pit_bins: usize,
    pub reliability_bins: usize,
    pub interval_levels: &'a [f64],
    pub comparisons: &'a [(String, String)],
    pub overlap_policy: OverlapPolicy,
}

/// Digest of the configuration.
pub(crate) fn configuration_digest(configuration: &ConfigurationRef<'_>) -> String {
    let mut writer = CanonicalWriter::new("antecedent.predictive_assessment.configuration");
    writer.word(IDENTITY_VERSION);
    writer.ordered_items(configuration.scores, |writer, score| {
        writer.text(score.name());
    });
    writer.text(configuration.ensemble_crps.name());
    writer.word(configuration.pit_bins as u64);
    writer.word(configuration.reliability_bins as u64);
    writer.reals(configuration.interval_levels);
    writer.ordered_items(configuration.comparisons, |writer, (candidate, reference)| {
        writer.text(candidate).text(reference);
    });
    writer.text(match configuration.overlap_policy {
        OverlapPolicy::LabelOnly => "label_only",
        OverlapPolicy::RequireHeldOut => "require_held_out",
    });
    writer.finish_hex()
}

/// The whole-assessment digest over the component digests.
pub(crate) fn whole_digest(
    observations: &str,
    predictors: &[(String, String)],
    design: &str,
    configuration: &str,
) -> String {
    let mut writer = CanonicalWriter::new("antecedent.predictive_assessment.identity");
    writer.word(IDENTITY_VERSION).text(observations);
    writer.ordered_items(predictors, |writer, (name, digest)| {
        writer.text(name).text(digest);
    });
    writer.text(design).text(configuration);
    writer.finish_hex()
}

#[cfg(test)]
mod fa7_law_tests {
    use super::*;

    fn make<'a>(
        scores: &'a [ScoreKind],
        levels: &'a [f64],
        comparisons: &'a [(String, String)],
    ) -> ConfigurationRef<'a> {
        ConfigurationRef {
            scores,
            ensemble_crps: EnsembleCrpsForm::EmpiricalLaw,
            pit_bins: 10,
            reliability_bins: 10,
            interval_levels: levels,
            comparisons,
            overlap_policy: OverlapPolicy::LabelOnly,
        }
    }

    #[test]
    fn generated_observation_associations_and_real_bits() {
        use super::super::law::ObservationKey;
        let target = PredictiveTarget::new("y", Horizon::Contemporaneous, "cohort", "units");
        let keys = [
            ObservationKey::from_key("case", &[0]),
            ObservationKey::from_key("case", &[1]),
            ObservationKey::from_key("case", &[2]),
        ];
        let values = [0.0, -0.0, f64::from_bits(0x7ff8_0000_0000_0001)];
        let mut cases = Vec::new();
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    let key = [a, b, c];
                    let outcomes = key.map(|i| Outcome::Real(values[i]));
                    let id = observations_digest(&target, &keys, &outcomes, &[0, 1, 2], false);
                    let reordered_keys = [keys[2], keys[0], keys[1]];
                    let reordered_outcomes =
                        [outcomes[2].clone(), outcomes[0].clone(), outcomes[1].clone()];
                    assert_eq!(
                        id,
                        observations_digest(
                            &target,
                            &reordered_keys,
                            &reordered_outcomes,
                            &[1, 2, 0],
                            false
                        )
                    );
                    cases.push((key, id));
                }
            }
        }
        for (key, id) in &cases {
            for (other_key, other_id) in &cases {
                assert_eq!(key == other_key, id == other_id);
            }
        }
    }

    #[test]
    fn fa7_observation_digest_preserves_case_key_and_outcome_associations() {
        use super::super::law::ObservationKey;
        let target = PredictiveTarget::new("y", Horizon::Contemporaneous, "cohort", "units");
        let keys = [ObservationKey::from_key("case", &[0]), ObservationKey::from_key("case", &[1])];
        let outcomes = [Outcome::Real(1.0), Outcome::Real(2.0)];
        let base = observations_digest(&target, &keys, &outcomes, &[0, 1], false);
        assert_ne!(base, observations_digest(&target, &keys, &outcomes, &[1, 0], false));
        let reversed_keys = [keys[1], keys[0]];
        let reversed_outcomes = [outcomes[1].clone(), outcomes[0].clone()];
        assert_eq!(
            base,
            observations_digest(&target, &reversed_keys, &reversed_outcomes, &[1, 0], false)
        );
        assert_ne!(base, observations_digest(&target, &reversed_keys, &outcomes, &[0, 1], false));
        assert_ne!(base, observations_digest(&target, &keys, &reversed_outcomes, &[0, 1], false));
    }

    #[test]
    fn fa7_whole_and_configuration_identities_preserve_sequence_and_roles() {
        let pairs = vec![("a".to_owned(), "one".to_owned()), ("b".to_owned(), "two".to_owned())];
        let mut reversed = pairs.clone();
        reversed.reverse();
        let reassociated =
            vec![("a".to_owned(), "two".to_owned()), ("b".to_owned(), "one".to_owned())];
        let mut repeated = pairs.clone();
        repeated.push(pairs[0].clone());
        let cases = [pairs.clone(), reversed, reassociated, repeated];
        for (i, a) in cases.iter().enumerate() {
            for (j, b) in cases.iter().enumerate() {
                assert_eq!(
                    whole_digest("obs", a, "design", "configuration")
                        == whole_digest("obs", b, "design", "configuration"),
                    i == j
                );
            }
        }
        assert_ne!(
            whole_digest("obs", &pairs, "design", "configuration"),
            whole_digest("design", &pairs, "obs", "configuration")
        );
        let scores = [ScoreKind::Log, ScoreKind::Crps];
        let reversed_scores = [ScoreKind::Crps, ScoreKind::Log];
        let levels = [0.8, 0.9];
        let reversed_levels = [0.9, 0.8];

        let reverse_comparison =
            vec![("one".to_owned(), "a".to_owned()), ("b".to_owned(), "two".to_owned())];
        let baseline = configuration_digest(&make(&scores, &levels, &pairs));
        assert_ne!(baseline, configuration_digest(&make(&reversed_scores, &levels, &pairs)));
        assert_ne!(baseline, configuration_digest(&make(&scores, &reversed_levels, &pairs)));
        assert_ne!(baseline, configuration_digest(&make(&scores, &levels, &reverse_comparison)));
    }

    #[test]
    fn fa7_forecast_law_binds_joint_rows_and_support_probability_roles() {
        let encode = |value: &ForecastLaw| {
            let mut writer = CanonicalWriter::new("fa7.forecast");
            law(&mut writer, value);
            writer.finish()
        };
        let samples: [Vec<f64>; 4] = [
            vec![0.0, -0.0, 1.0],
            vec![1.0, -0.0, 0.0],
            vec![0.0, 0.0, 1.0],
            vec![0.0, -0.0, 1.0, 1.0],
        ];
        for a in &samples {
            for b in &samples {
                let mut x = a.clone();
                let mut y = b.clone();
                x.sort_by(f64::total_cmp);
                y.sort_by(f64::total_cmp);
                let expected = x.iter().map(|v| v.to_bits()).eq(y.iter().map(|v| v.to_bits()));
                assert_eq!(
                    encode(&ForecastLaw::EmpiricalSample { draws: a.clone() })
                        == encode(&ForecastLaw::EmpiricalSample { draws: b.clone() }),
                    expected
                );
            }
        }
        let joint = |draws| ForecastLaw::JointSample { dimension: 2, draws };
        assert_eq!(
            encode(&joint(vec![1.0, 2.0, 3.0, 4.0])),
            encode(&joint(vec![3.0, 4.0, 1.0, 2.0]))
        );
        assert_ne!(
            encode(&joint(vec![1.0, 2.0, 3.0, 4.0])),
            encode(&joint(vec![1.0, 4.0, 3.0, 2.0]))
        );
        let finite = |support, probabilities| ForecastLaw::FiniteReal { support, probabilities };
        assert_ne!(
            encode(&finite(vec![1.0, 2.0], vec![0.25, 0.75])),
            encode(&finite(vec![1.0, 2.0], vec![0.75, 0.25]))
        );
        assert_ne!(
            encode(&finite(vec![1.0, 2.0], vec![0.25, 0.75])),
            encode(&finite(vec![2.0, 1.0], vec![0.75, 0.25]))
        );
    }
}

#[cfg(test)]
mod fa7_design_predictor_tests {
    use super::super::design::resolve_design;
    use super::super::law::ObservationKey;
    use super::*;

    #[test]
    fn generated_design_tracks_fold_and_cluster_associations() {
        let keys = [
            ObservationKey::from_key("case", &[0]),
            ObservationKey::from_key("case", &[1]),
            ObservationKey::from_key("case", &[2]),
        ];
        let mut cases = Vec::new();
        for bits in 0..64_u32 {
            let blocks: Vec<_> = (0..3).map(|i| (bits >> i) & 1).collect();
            let labels: Vec<_> = (0..3).map(|i| (bits >> (i + 3)) & 1).collect();
            let design = ValidationDesign::Blocked { blocks: blocks.clone() };
            let cluster = DependenceDeclaration::Cluster { labels: labels.clone() };
            let resolved = resolve_design(&design, Some(&cluster), &keys).unwrap();
            let id = design_digest(&design, Some(&cluster), &resolved);
            let order = [2, 0, 1];
            let reordered_keys = order.map(|i| keys[i]);
            let other_design =
                ValidationDesign::Blocked { blocks: order.map(|i| blocks[i]).to_vec() };
            let other_cluster =
                DependenceDeclaration::Cluster { labels: order.map(|i| labels[i]).to_vec() };
            let other =
                resolve_design(&other_design, Some(&other_cluster), &reordered_keys).unwrap();
            assert_eq!(id, design_digest(&other_design, Some(&other_cluster), &other));
            cases.push((bits, id));
        }
        for (key, id) in &cases {
            for (other_key, other_id) in &cases {
                assert_eq!(key == other_key, id == other_id, "{key} vs {other_key}");
            }
        }
        let bad = ValidationDesign::Blocked { blocks: vec![1, 2] };
        assert!(resolve_design(&bad, None, &keys).is_err());
    }

    #[test]
    fn design_digest_counts_folds_times_and_cluster_labels() {
        let design = ValidationDesign::HeldOutSplit;
        let expected = |dependence: &DependenceDeclaration, tail: &dyn Fn(&mut CanonicalWriter)| {
            let mut writer = CanonicalWriter::new("antecedent.predictive_assessment.design");
            writer.word(IDENTITY_VERSION).text(design.name());
            writer.word(2).presence(true).word(3).presence(false);
            writer.text(dependence.name());
            tail(&mut writer);
            writer.finish_hex()
        };
        let serial = DependenceDeclaration::Serial { time_index: vec![], truncation_lag: 2 };
        let resolved = ResolvedDesign {
            order: vec![0, 1],
            fold_of: vec![Some(3), None],
            time: Some(vec![5, 6]),
            cluster: None,
        };
        assert_eq!(
            design_digest(&design, Some(&serial), &resolved),
            expected(&serial, &|writer| {
                writer.word(2).word(2).word(5).word(6);
            })
        );
        let cluster = DependenceDeclaration::Cluster { labels: vec![] };
        let resolved = ResolvedDesign {
            order: vec![0, 1],
            fold_of: vec![Some(3), None],
            time: None,
            cluster: Some(vec![7, 8]),
        };
        assert_eq!(
            design_digest(&design, Some(&cluster), &resolved),
            expected(&cluster, &|writer| {
                writer.word(2).word(7).word(8);
            })
        );
    }

    #[test]
    fn fa7_design_digest_tracks_resolved_time_and_cluster_roles() {
        let keys = [
            ObservationKey::from_key("case", &[0]),
            ObservationKey::from_key("case", &[1]),
            ObservationKey::from_key("case", &[2]),
        ];
        let design = ValidationDesign::Blocked { blocks: vec![1, 2, 1] };
        let cluster = DependenceDeclaration::Cluster { labels: vec![4, 5, 4] };
        let resolved = resolve_design(&design, Some(&cluster), &keys).unwrap();
        let base = design_digest(&design, Some(&cluster), &resolved);
        let reverse_keys = [keys[2], keys[1], keys[0]];
        let reverse_design = ValidationDesign::Blocked { blocks: vec![1, 2, 1] };
        let reverse_cluster = DependenceDeclaration::Cluster { labels: vec![4, 5, 4] };
        let reverse =
            resolve_design(&reverse_design, Some(&reverse_cluster), &reverse_keys).unwrap();
        assert_eq!(base, design_digest(&reverse_design, Some(&reverse_cluster), &reverse));
        let different = DependenceDeclaration::Cluster { labels: vec![5, 4, 4] };
        let changed = resolve_design(&design, Some(&different), &keys).unwrap();
        assert_ne!(base, design_digest(&design, Some(&different), &changed));
        let serial =
            DependenceDeclaration::Serial { time_index: vec![10, 11, 12], truncation_lag: 1 };
        let temporal =
            ValidationDesign::RollingOrigin { origins: vec![10, 11, 12], horizon_steps: 1 };
        let resolved_time = resolve_design(&temporal, Some(&serial), &keys).unwrap();
        assert_ne!(base, design_digest(&temporal, Some(&serial), &resolved_time));
    }

    #[test]
    fn fa7_predictor_digest_tracks_case_law_and_fit_set_associations() {
        let keys = [ObservationKey::from_key("fit", &[0]), ObservationKey::from_key("fit", &[1])];
        let target = PredictiveTarget::new("y", Horizon::Contemporaneous, "cohort", "units");
        let mut predictor = PredictorLaws {
            name: "p".into(),
            source: LawSource::Native { model: "model".into() },
            target,
            laws: vec![ForecastLaw::gaussian(0.0, 1.0), ForecastLaw::gaussian(1.0, 1.0)],
            fit: FitDeclaration::FittedOn(vec![keys[0], keys[1]]),
        };
        let base = predictor_digest(&predictor, &[0, 1], false);
        predictor.fit = FitDeclaration::FittedOn(vec![keys[1], keys[0], keys[1]]);
        assert_eq!(base, predictor_digest(&predictor, &[0, 1], false));
        predictor.laws.reverse();
        assert_ne!(base, predictor_digest(&predictor, &[0, 1], false));
        assert_eq!(base, predictor_digest(&predictor, &[1, 0], false));
        predictor.fit = FitDeclaration::PerCase(vec![
            FitDeclaration::FittedOn(vec![keys[0]]),
            FitDeclaration::FittedOn(vec![keys[1]]),
        ]);
        let per_case = predictor_digest(&predictor, &[0, 1], false);
        if let FitDeclaration::PerCase(ref mut fits) = predictor.fit {
            fits.reverse();
        }
        assert_ne!(per_case, predictor_digest(&predictor, &[0, 1], false));
    }
}
