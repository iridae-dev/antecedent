//! Exact incremental update of a hierarchical normal (partial pooling) posterior.
//!
//! The model is `y_gi | θ_g ~ N(θ_g, σ²)` with a declared within-group variance `σ²`,
//! `θ_g | μ, τ ~ N(μ, τ²)`, a declared prior on the grand mean `μ`, and a finite declared
//! prior on the between-group standard deviation `τ`. The posterior depends on the data only
//! through the per-group sufficient statistics `(n_g, Σ y_gi)`: the group mean `ȳ_g` is a
//! normal observation of `θ_g` with variance `σ²/n_g`. A state keeps those statistics, so new
//! observations are added to them and the posterior of every group effect, of the grand mean
//! and of `τ` is recomputed in closed form, through the same normal-normal borrowing the
//! evidence ledger uses ([`antecedent_stats::synthesis::hierarchical_normal_borrowing`]). The
//! result equals the posterior built from the retained observations of every batch.
//!
//! An update is a checked transformation:
//!
//! * the new observation identities must be disjoint from every identity already absorbed, and
//!   from each other;
//! * the specification (within-group variance, grand-mean prior, `τ` prior) must be the one
//!   the state was built under;
//! * the evidence lineage must be the one the state was built under.
//!
//! Each premise has a typed refusal ([`UpdateRefusal`]) and a refused update leaves the state
//! unchanged. Evicting, reweighting or replacing observations is not an update: build a new
//! state from the retained observations.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use antecedent_core::CanonicalWriter;
use antecedent_stats::synthesis::{MeanPrior, TauPrior, hierarchical_normal_borrowing};

use crate::error::{StateError, UpdateRefusal};
use crate::suff_stats::merge_within_tolerance;

const SPEC_TAG: &str = "antecedent.state.hierarchical_update.specification";

fn refused(refusal: UpdateRefusal) -> StateError {
    StateError::UpdateRefused(refusal)
}

/// Declared model assumptions of a hierarchical normal posterior.
#[derive(Clone, Debug, PartialEq)]
pub struct HierarchicalNormalSpec {
    within_variance: f64,
    grand_mean_prior: Option<(f64, f64)>,
    tau_support: Vec<f64>,
    tau_probabilities: Vec<f64>,
}

impl HierarchicalNormalSpec {
    /// A specification with known within-group variance, a normal prior `(mean, variance)` on
    /// the grand mean (`None` is flat), and a finite prior on `τ`.
    ///
    /// # Errors
    /// A non-finite or non-positive variance, or a `τ` prior whose support and probabilities
    /// disagree, are negative, or do not sum to one.
    pub fn new(
        within_variance: f64,
        grand_mean_prior: Option<(f64, f64)>,
        tau_support: Vec<f64>,
        tau_probabilities: Vec<f64>,
    ) -> Result<Self, StateError> {
        let invalid = |message: &str| StateError::InvalidEvent(message.to_owned());
        if !within_variance.is_finite() || within_variance <= 0.0 {
            return Err(invalid("within-group variance must be finite and positive"));
        }
        if let Some((mean, variance)) = grand_mean_prior
            && (!mean.is_finite() || !variance.is_finite() || variance <= 0.0)
        {
            return Err(invalid("grand-mean prior needs a finite mean and positive variance"));
        }
        if tau_support.is_empty() || tau_support.len() != tau_probabilities.len() {
            return Err(invalid(
                "tau support and probabilities must be non-empty and equal in length",
            ));
        }
        if tau_support.iter().any(|tau| !tau.is_finite() || *tau < 0.0)
            || tau_probabilities.iter().any(|p| !p.is_finite() || *p <= 0.0)
        {
            return Err(invalid("tau support must be nonnegative and probabilities positive"));
        }
        let total: f64 = tau_probabilities.iter().sum();
        if (total - 1.0).abs() > 1e-9 {
            return Err(invalid("tau probabilities must sum to one"));
        }
        Ok(Self { within_variance, grand_mean_prior, tau_support, tau_probabilities })
    }

    /// Known within-group variance `σ²`.
    #[must_use]
    pub const fn within_variance(&self) -> f64 {
        self.within_variance
    }

    /// Content digest of the specification.
    #[must_use]
    pub fn digest(&self) -> String {
        let mut writer = CanonicalWriter::new(SPEC_TAG);
        writer.real(self.within_variance);
        match self.grand_mean_prior {
            Some((mean, variance)) => {
                writer.word(1).real(mean).real(variance);
            }
            None => {
                writer.word(0);
            }
        }
        writer.reals(&self.tau_support).reals(&self.tau_probabilities);
        writer.finish_hex()
    }

    fn mean_prior(&self) -> MeanPrior {
        match self.grand_mean_prior {
            Some((mean, variance)) => MeanPrior::Normal { mean, variance },
            None => MeanPrior::Flat,
        }
    }
}

/// One observation of a group, with the identity it enters the likelihood under.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupObservation {
    /// Identity of the observation; each identity enters the state once.
    pub id: u64,
    /// Group the observation belongs to.
    pub group: Arc<str>,
    /// Observed value.
    pub y: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct GroupStats {
    n: u64,
    sum: f64,
}

/// Posterior of one group effect.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupPosterior {
    /// Group label.
    pub label: Arc<str>,
    /// Observations of the group.
    pub observations: u64,
    /// Posterior mean of the group effect.
    pub mean: f64,
    /// Posterior variance of the group effect.
    pub variance: f64,
}

/// Posterior of the group effects, the grand mean and the between-group scale.
#[derive(Clone, Debug, PartialEq)]
pub struct HierarchicalSummary {
    /// Groups in label order.
    pub groups: Vec<GroupPosterior>,
    /// Posterior mean of the grand mean.
    pub grand_mean: f64,
    /// Posterior variance of the grand mean.
    pub grand_mean_variance: f64,
    /// Support of the between-group standard deviation.
    pub tau_support: Vec<f64>,
    /// Posterior probability of each support point.
    pub tau_posterior: Vec<f64>,
    /// Observations absorbed.
    pub observations: usize,
}

impl HierarchicalSummary {
    /// The posterior of the group `label`.
    #[must_use]
    pub fn group(&self, label: &str) -> Option<&GroupPosterior> {
        self.groups.iter().find(|group| group.label.as_ref() == label)
    }
}

/// A hierarchical normal posterior kept as per-group sufficient statistics, with the
/// observations that built it.
#[derive(Clone, Debug)]
pub struct HierarchicalNormalState {
    spec: HierarchicalNormalSpec,
    spec_digest: String,
    lineage: Arc<str>,
    rows: Vec<GroupObservation>,
    ids: BTreeSet<u64>,
    groups: BTreeMap<Arc<str>, GroupStats>,
}

fn check_batch(ids: &BTreeSet<u64>, rows: &[GroupObservation]) -> Result<(), StateError> {
    if rows.is_empty() {
        return Err(refused(UpdateRefusal::InvalidObservations {
            reason: "the batch holds no observations",
        }));
    }
    if rows.iter().any(|row| !row.y.is_finite()) {
        return Err(refused(UpdateRefusal::InvalidObservations {
            reason: "an observed value is not finite",
        }));
    }
    if rows.iter().any(|row| row.group.is_empty()) {
        return Err(refused(UpdateRefusal::InvalidObservations {
            reason: "a group label is empty",
        }));
    }
    let mut batch = BTreeSet::new();
    let reused = rows.iter().filter(|row| ids.contains(&row.id) || !batch.insert(row.id)).count();
    if reused > 0 {
        return Err(refused(UpdateRefusal::ObservationsReused { count: reused }));
    }
    Ok(())
}

fn accumulate(groups: &mut BTreeMap<Arc<str>, GroupStats>, rows: &[GroupObservation]) {
    for row in rows {
        let stats = groups.entry(Arc::clone(&row.group)).or_insert(GroupStats { n: 0, sum: 0.0 });
        stats.n += 1;
        stats.sum += row.y;
    }
}

impl HierarchicalNormalState {
    /// A state over `rows` under `spec` and `lineage`.
    ///
    /// # Errors
    /// Malformed rows or repeated identities (the refusals of [`Self::update`]). The group
    /// count is bounded by the row count the caller has already charged to its execution budget.
    pub fn start(
        spec: HierarchicalNormalSpec,
        lineage: &str,
        rows: &[GroupObservation],
    ) -> Result<Self, StateError> {
        check_batch(&BTreeSet::new(), rows)?;
        let mut groups = BTreeMap::new();
        accumulate(&mut groups, rows);
        let spec_digest = spec.digest();
        Ok(Self {
            spec,
            spec_digest,
            lineage: Arc::from(lineage),
            rows: rows.to_vec(),
            ids: rows.iter().map(|row| row.id).collect(),
            groups,
        })
    }

    /// The specification the state was built under.
    #[must_use]
    pub const fn spec(&self) -> &HierarchicalNormalSpec {
        &self.spec
    }

    /// The evidence lineage the state was built under.
    #[must_use]
    pub fn lineage(&self) -> &str {
        &self.lineage
    }

    /// Observations absorbed.
    #[must_use]
    pub fn observations(&self) -> usize {
        self.rows.len()
    }

    /// Groups with at least one observation.
    #[must_use]
    pub fn group_count(&self) -> usize {
        self.groups.len()
    }

    /// Identities of the absorbed observations, in absorption order.
    pub fn observation_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.rows.iter().map(|row| row.id)
    }

    /// Add new observations to the group statistics. The state is unchanged on an error.
    ///
    /// # Errors
    /// [`UpdateRefusal::LineageChanged`], [`UpdateRefusal::SpecificationChanged`],
    /// [`UpdateRefusal::InvalidObservations`] or [`UpdateRefusal::ObservationsReused`].
    pub fn update(
        &mut self,
        lineage: &str,
        spec: &HierarchicalNormalSpec,
        rows: &[GroupObservation],
    ) -> Result<(), StateError> {
        if lineage != self.lineage.as_ref() {
            return Err(refused(UpdateRefusal::LineageChanged));
        }
        if spec.digest() != self.spec_digest {
            return Err(refused(UpdateRefusal::SpecificationChanged));
        }
        check_batch(&self.ids, rows)?;
        let mut groups = self.groups.clone();
        accumulate(&mut groups, rows);
        self.groups = groups;
        self.ids.extend(rows.iter().map(|row| row.id));
        self.rows.extend_from_slice(rows);
        Ok(())
    }

    fn summarize(
        &self,
        groups: &BTreeMap<Arc<str>, GroupStats>,
    ) -> Result<HierarchicalSummary, StateError> {
        if groups.len() < 2 {
            return Err(refused(UpdateRefusal::TooFewGroups { groups: groups.len() }));
        }
        let mut labels = Vec::with_capacity(groups.len());
        let mut estimates = Vec::with_capacity(groups.len());
        let mut variances = Vec::with_capacity(groups.len());
        for (label, stats) in groups {
            #[allow(clippy::cast_precision_loss, reason = "group counts are far below 2^53")]
            let n = stats.n as f64;
            labels.push(Arc::clone(label));
            estimates.push(stats.sum / n);
            variances.push(self.spec.within_variance / n);
        }
        let tau = TauPrior {
            support: self.spec.tau_support.clone(),
            probabilities: self.spec.tau_probabilities.clone(),
        };
        let posterior =
            hierarchical_normal_borrowing(&estimates, &variances, self.spec.mean_prior(), &tau)
                .map_err(|error| StateError::Numerical(error.to_string()))?;
        let summaries = labels
            .into_iter()
            .zip(posterior.study_means.iter().zip(&posterior.study_variances))
            .map(|(label, (mean, variance))| {
                let observations = groups.get(&label).map_or(0, |stats| stats.n);
                GroupPosterior { label, observations, mean: *mean, variance: *variance }
            })
            .collect();
        Ok(HierarchicalSummary {
            groups: summaries,
            grand_mean: posterior.mean,
            grand_mean_variance: posterior.variance,
            tau_support: self.spec.tau_support.clone(),
            tau_posterior: posterior.tau_posterior,
            observations: groups
                .values()
                .map(|stats| usize::try_from(stats.n).unwrap_or(usize::MAX))
                .sum(),
        })
    }

    /// The posterior from the retained group statistics.
    ///
    /// # Errors
    /// [`UpdateRefusal::TooFewGroups`] below two groups, or a non-finite marginal likelihood.
    pub fn summary(&self) -> Result<HierarchicalSummary, StateError> {
        self.summarize(&self.groups)
    }

    /// The posterior rebuilt from the retained observations alone, as batch recomputation
    /// over every batch absorbed so far.
    ///
    /// # Errors
    /// As [`Self::summary`].
    pub fn fresh_summary(&self) -> Result<HierarchicalSummary, StateError> {
        let mut groups = BTreeMap::new();
        accumulate(&mut groups, &self.rows);
        self.summarize(&groups)
    }

    /// Compare the cached posterior with the batch recomputation.
    ///
    /// # Errors
    /// The first field that disagrees, or the errors of [`Self::summary`].
    pub fn check_against_fresh(&self) -> Result<(), StateError> {
        let cached = self.summary()?;
        let fresh = self.fresh_summary()?;
        let same = |left: f64, right: f64| merge_within_tolerance(left, right);
        let agree = cached.observations == fresh.observations
            && same(cached.grand_mean, fresh.grand_mean)
            && same(cached.grand_mean_variance, fresh.grand_mean_variance)
            && cached.tau_posterior.len() == fresh.tau_posterior.len()
            && cached.tau_posterior.iter().zip(&fresh.tau_posterior).all(|(a, b)| same(*a, *b))
            && cached.groups.len() == fresh.groups.len()
            && cached.groups.iter().zip(&fresh.groups).all(|(a, b)| {
                a.label == b.label
                    && a.observations == b.observations
                    && same(a.mean, b.mean)
                    && same(a.variance, b.variance)
            });
        if agree {
            Ok(())
        } else {
            Err(StateError::Numerical(
                "the retained group statistics disagree with the batch recomputation".into(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tau_prior_identity_retains_support_weight_positions() {
        use antecedent_core::identity_collection_laws::compare_admission_cases;
        let mut cases = Vec::new();
        for support_reverse in [false, true] {
            for weight_reverse in [false, true] {
                for prior in [None, Some((0.0, 2.0))] {
                    let mut support = vec![0.5, 1.5];
                    let mut weights = vec![0.25, 0.75];
                    if support_reverse {
                        support.reverse();
                    }
                    if weight_reverse {
                        weights.reverse();
                    }
                    let key = (
                        support.iter().map(|x: &f64| x.to_bits()).collect::<Vec<_>>(),
                        weights.iter().map(|x: &f64| x.to_bits()).collect::<Vec<_>>(),
                        prior.is_some(),
                    );
                    cases.push(((1.0, prior, support, weights), Ok(key)));
                }
            }
        }
        cases.push(cases[0].clone());
        cases.push((
            (1.0, None, vec![0.5, 0.5], vec![0.25, 0.75]),
            Ok((
                vec![0.5_f64.to_bits(), 0.5_f64.to_bits()],
                vec![0.25_f64.to_bits(), 0.75_f64.to_bits()],
                false,
            )),
        ));
        for (input, message) in [
            (
                (1.0, None, vec![0.5, 1.5], vec![1.0]),
                "tau support and probabilities must be non-empty and equal in length",
            ),
            (
                (0.0, None, vec![0.5], vec![1.0]),
                "within-group variance must be finite and positive",
            ),
            (
                (f64::NAN, None, vec![0.5], vec![1.0]),
                "within-group variance must be finite and positive",
            ),
            (
                (1.0, None, vec![0.5, 1.5], vec![0.0, 1.0]),
                "tau support must be nonnegative and probabilities positive",
            ),
        ] {
            cases.push((input, Err(message.to_owned())));
        }
        compare_admission_cases(&cases, |(variance, prior, support, weights)| {
            HierarchicalNormalSpec::new(*variance, *prior, support.clone(), weights.clone())
                .map(|spec| spec.digest())
                .map_err(|error| match error {
                    StateError::InvalidEvent(message) => message,
                    other => panic!("unexpected state refusal: {other:?}"),
                })
        });
    }

    fn rows(start: u64, groups: &[(&str, f64)]) -> Vec<GroupObservation> {
        groups
            .iter()
            .enumerate()
            .map(|(i, (group, y))| GroupObservation {
                id: start + i as u64,
                group: Arc::from(*group),
                y: *y,
            })
            .collect()
    }

    fn spec() -> HierarchicalNormalSpec {
        HierarchicalNormalSpec::new(
            1.0,
            Some((0.0, 25.0)),
            vec![0.0, 0.5, 1.0, 2.0],
            vec![0.25, 0.25, 0.25, 0.25],
        )
        .unwrap()
    }

    #[test]
    fn an_update_equals_the_batch_over_both_sets_of_observations() {
        let old = rows(0, &[("a", 1.0), ("a", 1.4), ("b", -0.5), ("b", 0.1), ("c", 2.0)]);
        let new = rows(100, &[("a", 0.7), ("c", 2.6), ("d", 0.3), ("b", -0.2)]);
        let mut state = HierarchicalNormalState::start(spec(), "cohort", &old).unwrap();
        state.update("cohort", &spec(), &new).unwrap();
        let all: Vec<_> = old.iter().chain(&new).cloned().collect();
        let batch = HierarchicalNormalState::start(spec(), "cohort", &all).unwrap();
        assert_eq!(state.summary().unwrap(), batch.summary().unwrap());
        state.check_against_fresh().unwrap();
    }

    #[test]
    fn a_single_group_starts_and_the_posterior_waits_for_a_second_group() {
        let mut state =
            HierarchicalNormalState::start(spec(), "cohort", &rows(0, &[("a", 1.0), ("a", 1.2)]))
                .unwrap();
        assert!(matches!(
            state.summary(),
            Err(StateError::UpdateRefused(UpdateRefusal::TooFewGroups { groups: 1 }))
        ));
        state.update("cohort", &spec(), &rows(10, &[("b", -0.3)])).unwrap();
        assert_eq!(state.group_count(), 2);
        state.summary().unwrap();
        state.check_against_fresh().unwrap();
    }

    #[test]
    fn premise_breaks_are_typed_and_leave_the_state_unchanged() {
        let old = rows(0, &[("a", 1.0), ("b", 2.0), ("a", 1.1)]);
        let mut state = HierarchicalNormalState::start(spec(), "cohort", &old).unwrap();
        let before = state.summary().unwrap();
        let reused = rows(2, &[("a", 5.0)]);
        assert!(matches!(
            state.update("cohort", &spec(), &reused),
            Err(StateError::UpdateRefused(UpdateRefusal::ObservationsReused { count: 1 }))
        ));
        assert!(matches!(
            state.update("other", &spec(), &rows(50, &[("a", 1.0)])),
            Err(StateError::UpdateRefused(UpdateRefusal::LineageChanged))
        ));
        let other = HierarchicalNormalSpec::new(2.0, None, vec![1.0], vec![1.0]).unwrap();
        assert!(matches!(
            state.update("cohort", &other, &rows(50, &[("a", 1.0)])),
            Err(StateError::UpdateRefused(UpdateRefusal::SpecificationChanged))
        ));
        assert_eq!(state.summary().unwrap(), before);
    }
}
