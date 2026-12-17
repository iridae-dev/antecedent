//! Observed histories and caller-supplied contingent policies.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;
use std::fmt;

use antecedent_core::CanonicalWriter;

use super::{
    MAX_LABEL_BYTES, PROBABILITY_TOLERANCE, SEQUENTIAL_EVALUATION_IDENTITY_VERSION,
    SequentialResult,
};

/// One completed decision cycle: the action taken and the observation it
/// produced (the symbol index within the action's observation channel; `0` for
/// an action with no channel).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct HistoryStep {
    /// Action index.
    pub action: usize,
    /// Observation symbol index.
    pub observation: usize,
}

/// An observed history: the information set a decision may depend on.
#[derive(Clone, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct HistoryKey(Vec<HistoryStep>);

impl HistoryKey {
    /// The empty history, at the first decision time.
    #[must_use]
    pub const fn root() -> Self {
        Self(Vec::new())
    }

    /// A history from its completed cycles.
    #[must_use]
    pub fn from_steps(steps: impl IntoIterator<Item = HistoryStep>) -> Self {
        Self(steps.into_iter().collect())
    }

    /// The completed cycles, oldest first.
    #[must_use]
    pub fn steps(&self) -> &[HistoryStep] {
        &self.0
    }

    /// Number of completed cycles, which is also the decision time.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether this is the empty history.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// This history followed by one more completed cycle.
    #[must_use]
    pub fn extended(&self, action: usize, observation: usize) -> Self {
        let mut steps = self.0.clone();
        steps.push(HistoryStep { action, observation });
        Self(steps)
    }

    pub(crate) fn write(&self, writer: &mut CanonicalWriter) {
        writer.ordered_items(&self.0, |writer, step| {
            writer.word(step.action as u64).word(step.observation as u64);
        });
    }
}

impl fmt::Display for HistoryKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.is_empty() {
            return f.write_str("<root>");
        }
        for (index, step) in self.0.iter().enumerate() {
            if index > 0 {
                f.write_str("/")?;
            }
            write!(f, "a{}:o{}", step.action, step.observation)?;
        }
        Ok(())
    }
}

/// A caller-supplied contingent policy: a table from observed histories to a
/// distribution over actions. It is data, versioned by a caller label, and
/// never changes during an evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct ContingentPolicy {
    version: String,
    decisions: BTreeMap<HistoryKey, Vec<(usize, f64)>>,
}

impl ContingentPolicy {
    /// An empty policy with a version label.
    #[must_use]
    pub fn new(version: impl Into<String>) -> Self {
        Self { version: version.into(), decisions: BTreeMap::new() }
    }

    /// The policy version label.
    #[must_use]
    pub fn version(&self) -> &str {
        &self.version
    }

    /// Take `action` for certain in `history`.
    #[must_use]
    pub fn decide(mut self, history: HistoryKey, action: usize) -> Self {
        self.decisions.insert(history, vec![(action, 1.0)]);
        self
    }

    /// Take actions at random in `history` with the given probabilities.
    ///
    /// # Errors
    /// An empty, non-finite, negative or non-normalized distribution, or an
    /// action named twice.
    pub fn decide_stochastic(
        mut self,
        history: HistoryKey,
        distribution: Vec<(usize, f64)>,
    ) -> SequentialResult<Self> {
        let entries: Vec<(usize, f64)> =
            distribution.into_iter().filter(|(_, p)| *p != 0.0).collect();
        if entries.is_empty() {
            return Err(refusal!(
                "invalid_argument",
                "sequential_evaluation.policy_distribution",
                format!(
                    "the decision for history {history} has no action with positive probability"
                ),
                "give the history at least one action with positive probability",
            ));
        }
        let entries =
            antecedent_core::canonical_order::by_unique_key(entries, |&(action, _)| action)
                .map_err(|_| {
                    refusal!(
                        "invalid_argument",
                        "sequential_evaluation.policy_distribution",
                        format!("the decision for history {history} names an action twice"),
                        "list each action once",
                    )
                })?;
        if entries.iter().any(|(_, p)| !(p.is_finite() && *p > 0.0 && *p <= 1.0)) {
            return Err(refusal!(
                "invalid_argument",
                "sequential_evaluation.policy_distribution",
                format!("the decision for history {history} has a probability outside (0, 1]"),
                "use probabilities in (0, 1] that sum to one",
            ));
        }
        let total: f64 = entries.iter().map(|(_, p)| *p).sum();
        if (total - 1.0).abs() > PROBABILITY_TOLERANCE {
            return Err(refusal!(
                "invalid_argument",
                "sequential_evaluation.policy_distribution",
                format!("the decision for history {history} sums to {total}, not 1"),
                "normalize the action probabilities",
            ));
        }
        self.decisions.insert(history, entries);
        Ok(self)
    }

    /// The action distribution declared for `history`, sorted by action.
    #[must_use]
    pub fn distribution(&self, history: &HistoryKey) -> Option<&[(usize, f64)]> {
        self.decisions.get(history).map(Vec::as_slice)
    }

    /// Probability the policy takes `action` in `history`; `None` when the
    /// history has no entry.
    #[must_use]
    pub fn probability(&self, history: &HistoryKey, action: usize) -> Option<f64> {
        self.distribution(history)
            .map(|entries| entries.iter().find(|(a, _)| *a == action).map_or(0.0, |(_, p)| *p))
    }

    /// Every declared decision, in canonical history order.
    pub fn entries(&self) -> impl Iterator<Item = (&HistoryKey, &[(usize, f64)])> {
        self.decisions.iter().map(|(key, dist)| (key, dist.as_slice()))
    }

    /// Number of declared histories.
    #[must_use]
    pub fn len(&self) -> usize {
        self.decisions.len()
    }

    /// Whether the policy declares no history.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.decisions.is_empty()
    }

    /// Check the table's own bounds. Whether it covers every reachable
    /// history is decided against a model, during evaluation.
    ///
    /// # Errors
    /// A blank or oversized version, or a table above the active work limit.
    pub fn validate(&self) -> SequentialResult<()> {
        if self.version.trim().is_empty() || self.version.len() > MAX_LABEL_BYTES {
            return Err(refusal!(
                "invalid_argument",
                "sequential_evaluation.policy_version",
                "a policy needs a non-blank version label of bounded length",
                "label the policy so its receipts name the version evaluated",
            ));
        }
        super::charge_work(
            "the policy table",
            self.decisions.len() as u128,
            antecedent_core::numerical_admission::composition_work_limit(),
        )
    }

    /// Number of history entries the policy table holds.
    pub(crate) fn entry_count(&self) -> usize {
        self.decisions.len()
    }

    /// Canonical identity: version, then every decision in history order with
    /// action probabilities as bit patterns.
    #[must_use]
    pub fn identity_hex(&self) -> String {
        let mut writer = CanonicalWriter::new("antecedent.sequential_evaluation.policy");
        writer.word(SEQUENTIAL_EVALUATION_IDENTITY_VERSION).text(&self.version);
        // Histories are unique keys, so the history alone orders the set; the action
        // probabilities are the value that history maps to.
        writer.sorted_set(self.decisions.keys().collect::<Vec<_>>(), |writer, history| {
            history.write(writer);
            let decision = self.decisions.get(*history).map(Vec::as_slice).unwrap_or_default();
            writer.ordered_items(decision, |writer, (action, probability)| {
                writer.word(*action as u64).real(*probability);
            });
        });
        writer.finish_hex()
    }
}

/// What a caller offers as the policy of an evaluation.
///
/// Only a fixed [`ContingentPolicy`] is evaluated. The other variants exist so
/// the unsupported routes are reachable, executed refusals rather than absences.
#[derive(Clone, Debug, PartialEq)]
pub enum PolicySpec {
    /// A fixed contingent policy: evaluated.
    Contingent(ContingentPolicy),
    /// A static table of per-option scores with weights. It has no
    /// information sets, histories or observations, so it is not a sequential
    /// policy; reweighting scores is not sequential evaluation.
    ReweightedStaticScores {
        /// Per-option scores.
        scores: Vec<f64>,
        /// Per-option weights.
        weights: Vec<f64>,
    },
    /// A policy that is learned or changed from the data being evaluated.
    /// Learning is not evaluation.
    LearnedFromEvaluationData {
        /// Label of the learning rule.
        rule: String,
    },
}

impl PolicySpec {
    /// The fixed policy to evaluate.
    ///
    /// # Errors
    /// A static score table or a learning rule: the typed route refusal.
    pub fn into_contingent(self) -> SequentialResult<ContingentPolicy> {
        match self {
            Self::Contingent(policy) => Ok(policy),
            Self::ReweightedStaticScores { scores, weights } => Err(refusal!(
                "route_not_supported",
                "sequential_evaluation.static_score_table",
                format!(
                    "a table of {} scores with {} weights has no information sets, observation histories or decision times, so reweighting it is not sequential evaluation",
                    scores.len(),
                    weights.len()
                ),
                "supply a ContingentPolicy: a table from observed histories to actions over the declared horizon",
            )),
            Self::LearnedFromEvaluationData { rule } => Err(refusal!(
                "route_not_supported",
                "sequential_evaluation.policy_change_refused",
                format!(
                    "the policy is produced by the learning rule `{rule}` from the data under evaluation; changing a policy inside an evaluation is policy learning, not re-evaluation of a fixed policy"
                ),
                "fix the policy as a new version and evaluate it, against fresh or held-out observations when its value is to be estimated from data",
            )),
        }
    }
}

#[cfg(test)]
mod identity_collection_review {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn site_history_step_order_and_pairing() {
        let atoms = [
            HistoryStep { action: 0, observation: 0 },
            HistoryStep { action: 0, observation: 1 },
            HistoryStep { action: 1, observation: 0 },
            HistoryStep { action: 1, observation: 1 },
        ];
        let mut identities = BTreeMap::new();
        for a in atoms {
            for b in atoms {
                let history = HistoryKey::from_steps([a, b]);
                let mut writer = CanonicalWriter::new("history-test");
                history.write(&mut writer);
                let key = ((a.action, a.observation), (b.action, b.observation));
                assert!(identities.insert(writer.finish(), key).is_none());
            }
        }
        let empty = HistoryKey::root();
        let mut w = CanonicalWriter::new("history-test");
        empty.write(&mut w);
        assert!(!identities.contains_key(&w.finish()));
    }

    #[test]
    fn site_policy_history_action_probability_associations() {
        let histories = [
            HistoryKey::root(),
            HistoryKey::from_steps([HistoryStep { action: 0, observation: 1 }]),
        ];
        let mut identities = BTreeMap::new();
        for first in 0..2 {
            for second in 0..2 {
                for version in 0..2 {
                    let build = |reverse: bool| {
                        let mut policy =
                            ContingentPolicy::new(if version == 0 { "v1" } else { "v2" });
                        let mut values = [(0, first), (1, second)];
                        if reverse {
                            values.reverse();
                        }
                        for (i, pick) in values {
                            let weights = if pick == 0 {
                                vec![(0, 0.25), (1, 0.75)]
                            } else {
                                vec![(1, 0.25), (0, 0.75)]
                            };
                            policy =
                                policy.decide_stochastic(histories[i].clone(), weights).unwrap();
                        }
                        policy.identity_hex()
                    };
                    let id = build(false);
                    assert_eq!(id, build(true));
                    assert!(identities.insert(id, (first, second, version)).is_none());
                }
            }
        }
        assert!(
            ContingentPolicy::new("v")
                .decide_stochastic(HistoryKey::root(), vec![(0, 0.5), (0, 0.5)])
                .is_err()
        );
    }
}
