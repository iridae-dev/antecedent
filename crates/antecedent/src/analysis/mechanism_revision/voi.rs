//! Value of information over the structures of a stacked mechanism composition.
//!
//! A [`StackedMechanismComposition`] carries structural uncertainty as stacking weights over
//! alternative compositions. The expected value of sample information of
//! [`antecedent_design::evsi`] takes a decision problem and a belief over a scalar decision
//! state. This module expresses the stacked structures as that belief and runs the existing
//! evaluation; it is not a second EVSI.
//!
//! # The belief
//!
//! The decision state `theta` is one scalar functional of a structure: a mean contrast of
//! the Gaussian family ([`StackedDecisionState::MeanContrast`]) or the probability of an
//! event of the finite family ([`StackedDecisionState::EventProbability`]). Structure `k`
//! contributes `m` draws of `theta`: the contrast's point value plus, when asked, normal
//! draws from the first-order parameter law the candidate declares; or the exact event
//! probability. The joint belief is the finite mixture
//!
//! ```text
//! P(k, theta) = w_k * (1/m) * sum_j 1[theta = theta_kj]
//! ```
//!
//! handed to the engine as [`DecisionPrior::WeightedDraws`], one row per `(k, j)` with mass
//! `w_k / m`; the structure of every row is retained. Drawing a Bayesian-bootstrap
//! replicate and then a structure from it has the replicate mean as its marginal structure
//! probability, so [`StackedWeightBasis::ReplicateMean`] is that law evaluated without
//! the sampling noise of the structure label, and [`StackedWeightBasis::Replicate`] is the law
//! at one replicate, for a sensitivity of the value to the weights. Draws of `theta` are keyed
//! by the structure label and the draw ordinal under the context's seed, so they do not
//! depend on the weights, the other structures, or the order of the candidates.
//!
//! # What the value measures
//!
//! The engine's value is the expected reduction in decision regret from data about `theta`
//! (a signal `y | theta` the caller's provider defines). A structure matters to the value only
//! through the law of `theta` it implies, so evidence discriminates structures exactly when
//! the structures imply different laws of the quantity the study observes, and it is worth
//! something exactly when learning which law holds can change the preferred action. When
//! every structure prefers the same action in every draw the value is zero. The weights
//! enter through their mixture: the value of the marginal belief depends on a replicate
//! spread only through its mean, and the spread itself is exposed by evaluating at replicates.
//!
//! The per-structure predictive log-likelihood of a proposed observation
//! ([`StackedDecisionPrior::model_loglik`], [`StackedDecisionPrior::predictive_log_likelihood`])
//! feeds the design ranker's model-distinction objective.
//!
//! # Assumptions
//!
//! The value is conditional on the stack: the weights are a predictive mixture fitted on
//! validation evidence, not posterior model probabilities, and the draws are first-order
//! parameter draws, not a sampling distribution. Nothing here is a coverage claim, and the
//! value is only as good as the signal law of the caller's provider.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::execution::AdmissionLease;
use antecedent_core::{CanonicalWriter, ExecutionContext, ModelId, derive_stream, mix64};
use antecedent_design::evsi::{EvsiError, EvsiReport, EvsiRequest, evaluate_evsi_with_context};
use antecedent_design::{DecisionPrior, DecisionProblem, DecisionSignal, ModelLoglikDraws};
use antecedent_kernels::standard_normal;
use antecedent_model::compose::{COMPOSITION_STREAM_DOMAIN, MeanContrast, noise_stream_index};

use super::{
    Refusal, STACKED_CELL, Stack, StackedMechanismComposition, check_cancelled, model_refusal,
    publish_revision, search_refusal, unsupported,
};

/// Admit `words` eight-byte values per belief row (`rows` is the structure count times the draws
/// per structure) from the execution's pool, before anything is allocated. The size of a belief
/// is limited by the memory the execution has, not by a constant. Hold the lease while the
/// values are alive.
fn admit_belief(
    ctx: &ExecutionContext,
    rows: Option<usize>,
    words: u64,
    unevaluated: &'static str,
) -> Result<AdmissionLease, Refusal> {
    let bytes = rows
        .and_then(|rows| u64::try_from(rows).ok())
        .and_then(|rows| rows.checked_mul(8))
        .and_then(|bytes| bytes.checked_mul(words));
    let operations = bytes.map(|bytes| bytes / 8);
    let (Some(bytes), Some(operations)) = (bytes, operations) else {
        let receipt = antecedent_stats::execution_quote::unrepresentable_quote(unevaluated);
        return Err(search_refusal(receipt.stop.code(), "decide", receipt.summary()));
    };
    antecedent_stats::execution_quote::admit_execution_quote(
        ctx,
        operations.max(1),
        operations,
        bytes,
        unevaluated,
    )
    .map_err(|receipt| search_refusal(receipt.stop.code(), "decide", receipt.summary()))
}

/// Stream role of the draws of a decision state.
const STATE_ROLE: u64 = 4;

/// Which structure probabilities the belief uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StackedWeightBasis {
    /// The point stacking weights.
    Point,
    /// The mean of the Bayesian-bootstrap replicates: the marginal structure probability of
    /// drawing a replicate and then a structure from it.
    ReplicateMean,
    /// The weights of one bootstrap replicate, for a sensitivity of the value to the weights.
    Replicate(usize),
}

/// How the draws of a Gaussian decision state vary within a structure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StateUncertainty {
    /// The contrast at the fitted parameters: one value per structure.
    PointOnly,
    /// Normal draws around the contrast with the first-order variance of each candidate's
    /// declared parameter law; a candidate without a declared law refuses.
    DeclaredParameterLaw,
}

/// The scalar decision state read from each structure.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum StackedDecisionState {
    /// A mean contrast of a linear-Gaussian stack.
    MeanContrast {
        /// The contrast.
        contrast: MeanContrast,
        /// How the state varies within a structure.
        uncertainty: StateUncertainty,
    },
    /// The probability of an event of a finite stack under `do(interventions)`; it takes values
    /// in `[0, 1]`, as a binomial signal requires.
    EventProbability {
        /// `(variable, level)` interventions.
        interventions: Vec<(String, String)>,
        /// `(variable, level)` pairs that define the event.
        event: Vec<(String, String)>,
    },
}

/// Controls of the stacked belief.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StackedPriorConfig {
    /// Which structure probabilities the belief uses.
    pub weights: StackedWeightBasis,
    /// Draws of the state per structure when the state varies within a structure.
    pub draws_per_structure: usize,
}

impl StackedPriorConfig {
    /// The point weights with `draws_per_structure` draws per structure.
    #[must_use]
    pub const fn new(draws_per_structure: usize) -> Self {
        Self { weights: StackedWeightBasis::Point, draws_per_structure }
    }

    /// The same configuration with another weight basis.
    #[must_use]
    pub const fn with_weights(mut self, weights: StackedWeightBasis) -> Self {
        self.weights = weights;
        self
    }
}

/// The stacked structures as a belief over a scalar decision state, with the structure of every
/// row retained.
///
/// Rows are structure-major: structure `k` owns rows `k * m .. (k + 1) * m` for `m`
/// [`Self::draws_per_structure`], each with mass `w_k / m`.
#[derive(Clone, Debug, PartialEq)]
pub struct StackedDecisionPrior {
    labels: Vec<String>,
    weights: Vec<f64>,
    draws_per_structure: usize,
    states: Vec<f64>,
}

impl StackedDecisionPrior {
    /// A belief from explicit structure probabilities and draws of the state, one list of the
    /// same non-zero length per structure.
    ///
    /// # Errors
    /// Fewer than two structures, repeated or blank labels, probabilities that are not finite,
    /// nonnegative and summing to one, lists of unequal or zero length, a non-finite state, or
    /// a belief the execution's memory cannot admit.
    pub fn from_structures(
        labels: Vec<String>,
        weights: Vec<f64>,
        states: Vec<Vec<f64>>,
        ctx: &ExecutionContext,
    ) -> Result<Self, Refusal> {
        let k = labels.len();
        if k < 2 || weights.len() != k || states.len() != k {
            return Err(unsupported(
                "a stacked belief needs one probability and one draw list per structure, and at least two structures",
            ));
        }
        let mut sorted: Vec<&String> = labels.iter().collect();
        sorted.sort();
        if sorted.windows(2).any(|w| w[0] == w[1]) || labels.iter().any(|l| l.trim().is_empty()) {
            return Err(unsupported("structure labels must be unique and non-blank"));
        }
        if weights.iter().any(|w| !w.is_finite() || *w < 0.0)
            || (weights.iter().sum::<f64>() - 1.0).abs() > 1e-9
        {
            return Err(unsupported("structure probabilities must be nonnegative and sum to one"));
        }
        let m = states[0].len();
        if m == 0
            || states.iter().any(|s| s.len() != m)
            || states.iter().flatten().any(|s| !s.is_finite())
        {
            return Err(unsupported(
                "every structure needs the same non-zero number of finite state draws",
            ));
        }
        // The one flat copy of the draws the belief keeps.
        let _flat = admit_belief(ctx, k.checked_mul(m), 1, "stacked belief")?;
        Ok(Self { labels, weights, draws_per_structure: m, states: states.concat() })
    }

    /// The structure labels in candidate order.
    #[must_use]
    pub fn labels(&self) -> Vec<&str> {
        self.labels.iter().map(String::as_str).collect()
    }

    /// The structure probabilities in candidate order.
    #[must_use]
    pub fn structure_weights(&self) -> &[f64] {
        &self.weights
    }

    /// Draws of the state per structure.
    #[must_use]
    pub const fn draws_per_structure(&self) -> usize {
        self.draws_per_structure
    }

    /// The draws of structure `k`.
    #[must_use]
    pub fn states_of(&self, k: usize) -> Option<&[f64]> {
        let m = self.draws_per_structure;
        (k < self.labels.len()).then(|| &self.states[k * m..(k + 1) * m])
    }

    /// The label of the structure that owns belief row `row`.
    #[must_use]
    pub fn structure_of_row(&self, row: usize) -> Option<&str> {
        (row < self.states.len()).then(|| self.labels[row / self.draws_per_structure].as_str())
    }

    /// The belief the existing expected-value-of-information engine takes: one weighted row per
    /// structure draw.
    #[must_use]
    pub fn prior(&self) -> DecisionPrior<f64> {
        let m = self.draws_per_structure;
        let weights = self.weights.iter().flat_map(|w| std::iter::repeat_n(w / m as f64, m));
        DecisionPrior::WeightedDraws { states: self.states.clone(), weights: weights.collect() }
    }

    /// Digest of the labels, probabilities and draws.
    #[must_use]
    pub fn identity(&self) -> String {
        let mut writer =
            CanonicalWriter::new("antecedent.mechanism_revision.stacked_decision_prior");
        writer.word(self.labels.len() as u64).word(self.draws_per_structure as u64);
        for label in &self.labels {
            writer.text(label);
        }
        writer.reals(&self.weights).reals(&self.states);
        writer.finish_hex()
    }

    /// Rows of the belief: one per structure draw.
    fn rows(&self) -> Option<usize> {
        Some(self.states.len())
    }

    fn log_likelihoods(
        &self,
        signal: &dyn DecisionSignal<f64>,
        statistic: f64,
        n: u64,
    ) -> Result<Vec<f64>, Refusal> {
        let mut out = vec![0.0; self.states.len()];
        let m = self.draws_per_structure;
        for (k, chunk) in out.chunks_mut(m).enumerate() {
            signal
                .log_likelihood(statistic, n, &self.states[k * m..(k + 1) * m], chunk)
                .map_err(|e| unsupported(e.to_string()))?;
        }
        Ok(out)
    }

    /// The log-likelihood of one proposed observation `statistic` of `n` units under every
    /// structure at every draw, in the layout the design ranker's model-distinction objective
    /// reads: model `k` is `ModelId::from_raw(k)` and draw `j` is the `j`-th draw of each
    /// structure.
    ///
    /// # Errors
    /// A statistic or sample size the signal refuses, or a table the execution's memory cannot
    /// admit (the table and the shared copy of it that is returned).
    pub fn model_loglik(
        &self,
        signal: &dyn DecisionSignal<f64>,
        statistic: f64,
        n: u64,
        ctx: &ExecutionContext,
    ) -> Result<ModelLoglikDraws, Refusal> {
        let _table = admit_belief(ctx, self.rows(), 2, "stacked belief log-likelihoods")?;
        let flat = self.log_likelihoods(signal, statistic, n)?;
        let models: Vec<ModelId> = (0..self.labels.len() as u32).map(ModelId::from_raw).collect();
        Ok(ModelLoglikDraws {
            models: Arc::from(models),
            loglik: Arc::from(flat),
            n_draws: self.draws_per_structure,
        })
    }

    /// The predictive log-likelihood of the observation under each structure: the log of the
    /// mean over that structure's draws of the signal's likelihood.
    ///
    /// # Errors
    /// As [`Self::model_loglik`].
    pub fn predictive_log_likelihood(
        &self,
        signal: &dyn DecisionSignal<f64>,
        statistic: f64,
        n: u64,
        ctx: &ExecutionContext,
    ) -> Result<Vec<f64>, Refusal> {
        let _table = admit_belief(ctx, self.rows(), 1, "stacked belief log-likelihoods")?;
        let flat = self.log_likelihoods(signal, statistic, n)?;
        Ok(flat.chunks(self.draws_per_structure).map(log_mean_exp).collect())
    }

    /// The probability of each structure after the observation: the structure probabilities
    /// updated by the predictive likelihood. A mixture-weight update, not a posterior model
    /// probability of the original models.
    ///
    /// # Errors
    /// As [`Self::model_loglik`], or an observation every structure rules out.
    pub fn structure_probabilities_after(
        &self,
        signal: &dyn DecisionSignal<f64>,
        statistic: f64,
        n: u64,
        ctx: &ExecutionContext,
    ) -> Result<Vec<f64>, Refusal> {
        let predictive = self.predictive_log_likelihood(signal, statistic, n, ctx)?;
        let joint: Vec<f64> = predictive
            .iter()
            .zip(&self.weights)
            .map(|(ll, w)| if *w > 0.0 { ll + w.ln() } else { f64::NEG_INFINITY })
            .collect();
        let max = joint.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !max.is_finite() {
            return Err(unsupported("every structure rules the observation out"));
        }
        let total: f64 = joint.iter().map(|j| (j - max).exp()).sum();
        Ok(joint.iter().map(|j| (j - max).exp() / total).collect())
    }
}

fn log_mean_exp(values: &[f64]) -> f64 {
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return max;
    }
    max + (values.iter().map(|v| (v - max).exp()).sum::<f64>() / values.len() as f64).ln()
}

/// The value of information of a proposed study over the stacked structures.
#[derive(Clone, Debug)]
pub struct StackedValueOfInformation {
    prior: StackedDecisionPrior,
    report: EvsiReport,
}

impl StackedValueOfInformation {
    /// The belief the engine evaluated.
    #[must_use]
    pub const fn prior(&self) -> &StackedDecisionPrior {
        &self.prior
    }

    /// The report of the existing engine: value, perfect-information bound, integration and
    /// assumptions per candidate study.
    #[must_use]
    pub const fn report(&self) -> &EvsiReport {
        &self.report
    }

    /// The value of the candidate study named `semantic_id`.
    #[must_use]
    pub fn evsi(&self, semantic_id: &str) -> Option<f64> {
        self.report.candidates.iter().find(|c| c.semantic_id == semantic_id).map(|c| c.evsi)
    }
}

fn evsi_refusal(error: &EvsiError) -> Refusal {
    Refusal { refusals: vec![error.to_refusal()] }
}

impl StackedMechanismComposition {
    fn belief_weights(&self, basis: StackedWeightBasis) -> Result<Vec<f64>, Refusal> {
        let weights = self.weights_of();
        match basis {
            StackedWeightBasis::Point => Ok(weights.weights().to_vec()),
            StackedWeightBasis::ReplicateMean => weights
                .bootstrap()
                .map(antecedent_stats::stacking::StackingBootstrap::mean)
                .ok_or_else(|| unsupported("the stack carries no bootstrap replicates")),
            StackedWeightBasis::Replicate(index) => weights
                .bootstrap()
                .and_then(|b| b.replicate(index))
                .map(<[f64]>::to_vec)
                .ok_or_else(|| unsupported(format!("the stack has no replicate {index}"))),
        }
    }

    /// The structures of the stack as a belief over the decision state `state`, in the form the
    /// expected-value-of-information engine takes.
    ///
    /// The state is read from each candidate; the draws are keyed by the candidate label and
    /// the draw ordinal under the context's seed. See the module documentation for the
    /// estimator and its assumptions. It carries no coverage claim.
    ///
    /// # Errors
    /// A state of the other family than the stack, a candidate without the declared parameter
    /// law a [`StateUncertainty::DeclaredParameterLaw`] asks for, a replicate the stack does not
    /// hold, an invalid configuration, or cancellation.
    pub fn decision_prior(
        &self,
        state: &StackedDecisionState,
        config: StackedPriorConfig,
        ctx: &ExecutionContext,
    ) -> Result<StackedDecisionPrior, Refusal> {
        check_cancelled(ctx)?;
        publish_revision(
            Some(ctx),
            STACKED_CELL,
            "antecedent.mechanism_revision.StackedMechanismComposition.decision_prior",
            || self.build_prior(state, config, ctx),
        )
    }

    fn build_prior(
        &self,
        state: &StackedDecisionState,
        config: StackedPriorConfig,
        ctx: &ExecutionContext,
    ) -> Result<StackedDecisionPrior, Refusal> {
        if config.draws_per_structure == 0 {
            return Err(unsupported("draws_per_structure must be positive"));
        }
        let weights = self.belief_weights(config.weights)?;
        let labels: Vec<String> = self.candidates.iter().map(|c| c.label.clone()).collect();
        // The draws of every structure, at most `draws_per_structure` each, before any is drawn.
        let _draws = admit_belief(
            ctx,
            labels.len().checked_mul(config.draws_per_structure),
            1,
            "stacked decision state draws",
        )?;
        let mut states: Vec<Vec<f64>> = Vec::with_capacity(labels.len());
        match (state, &self.stack) {
            (
                StackedDecisionState::MeanContrast { contrast, uncertainty },
                Stack::Gaussian(stack),
            ) => {
                for (candidate, label) in stack.candidates().iter().zip(&labels) {
                    check_cancelled(ctx)?;
                    let point = candidate.model().mean_contrast(contrast).map_err(model_refusal)?;
                    let variance = match uncertainty {
                        StateUncertainty::PointOnly => 0.0,
                        StateUncertainty::DeclaredParameterLaw => candidate
                            .model()
                            .mean_contrast_uncertainty(contrast)
                            .map_err(model_refusal)?
                            .variance
                            .max(0.0),
                    };
                    states.push(draws_of(point, variance.sqrt(), label, config, ctx));
                }
            }
            (
                StackedDecisionState::EventProbability { interventions, event },
                Stack::Finite(stack),
            ) => {
                let interventions: Vec<(&str, &str)> =
                    interventions.iter().map(|(v, l)| (v.as_str(), l.as_str())).collect();
                let event: Vec<(&str, &str)> =
                    event.iter().map(|(v, l)| (v.as_str(), l.as_str())).collect();
                for candidate in stack.candidates() {
                    let law = candidate.model().law(&interventions, ctx).map_err(model_refusal)?;
                    states.push(vec![law.probability(&event).map_err(model_refusal)?]);
                }
            }
            (StackedDecisionState::MeanContrast { .. }, Stack::Finite(_)) => {
                return Err(unsupported("a mean contrast state was asked of a finite stack"));
            }
            (StackedDecisionState::EventProbability { .. }, Stack::Gaussian(_)) => {
                return Err(unsupported(
                    "an event probability state was asked of a Gaussian stack",
                ));
            }
        }
        // Structures that vary alike share one draw count; a point-valued family has one draw.
        let m = states.iter().map(Vec::len).max().unwrap_or(1);
        for list in &mut states {
            if list.len() < m {
                let value = list[0];
                list.resize(m, value);
            }
        }
        StackedDecisionPrior::from_structures(labels, weights, states, ctx)
    }

    /// The expected value of sample information of the candidate studies of `request` over the
    /// structures of the stack: the belief of [`Self::decision_prior`] evaluated by
    /// [`evaluate_evsi_with_context`], unchanged, and published by the stacked composition's
    /// unit.
    ///
    /// The value is conditional on the stack, which is a predictive mixture and not a
    /// posterior over structures, and carries no coverage claim.
    ///
    /// `state_quantity`, when given, is the scientific quantity the decision state is; every
    /// study's signal must measure that same quantity, as the design ranking requires.
    ///
    /// # Errors
    /// A study whose signal state is not the decision state quantity, the refusals of
    /// [`Self::decision_prior`] and of the engine (an invalid request, a signal that
    /// refuses, source overlap, cancellation).
    pub fn value_of_information<A: Clone + Sync>(
        &self,
        state: &StackedDecisionState,
        config: StackedPriorConfig,
        problem: &DecisionProblem<A, f64>,
        request: &EvsiRequest,
        state_quantity: Option<&antecedent_contract::ScientificQuantity>,
        ctx: &ExecutionContext,
    ) -> Result<StackedValueOfInformation, Refusal> {
        publish_revision(
            Some(ctx),
            STACKED_CELL,
            "antecedent.mechanism_revision.StackedMechanismComposition.value_of_information",
            || {
                if let Some(state_quantity) = state_quantity {
                    super::super::design_ranking::require_signal_states_match(
                        state_quantity,
                        &request.candidates,
                    )
                    .map_err(|e| unsupported(e.to_string()))?;
                }
                let prior = self.build_prior(state, config, ctx)?;
                // The engine's belief: the draws and one mass per row, copied out of the prior.
                let _belief = admit_belief(ctx, prior.rows(), 2, "stacked belief for the engine")?;
                let report = evaluate_evsi_with_context(problem, &prior.prior(), request, ctx)
                    .map_err(|e| evsi_refusal(&e))?
                    .into_report();
                Ok(StackedValueOfInformation { prior, report })
            },
        )
    }
}

/// `m` draws of `point + sd * z`, or one draw when the structure carries no spread.
fn draws_of(
    point: f64,
    sd: f64,
    label: &str,
    config: StackedPriorConfig,
    ctx: &ExecutionContext,
) -> Vec<f64> {
    if sd == 0.0 {
        return vec![point];
    }
    let mut rng = ctx.rng.stream_for(
        COMPOSITION_STREAM_DOMAIN,
        mix64(derive_stream(noise_stream_index(STATE_ROLE, label), 0)),
    );
    (0..config.draws_per_structure).map(|_| point + sd * standard_normal(&mut rng)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_mean_exp_is_the_log_of_the_mean() {
        let value = log_mean_exp(&[0.5_f64.ln(), 1.5_f64.ln()]);
        assert!((value - 1.0_f64.ln()).abs() < 1e-12);
        assert_eq!(log_mean_exp(&[f64::NEG_INFINITY]), f64::NEG_INFINITY);
    }

    #[test]
    fn a_belief_refuses_malformed_structures() {
        let ctx = ExecutionContext::for_tests(1);
        let labels = || vec!["a".to_owned(), "b".to_owned()];
        let ok = StackedDecisionPrior::from_structures(
            labels(),
            vec![0.25, 0.75],
            vec![vec![1.0, 2.0], vec![3.0, 4.0]],
            &ctx,
        )
        .unwrap();
        assert_eq!(ok.structure_of_row(3), Some("b"));
        assert_eq!(ok.states_of(0), Some(&[1.0, 2.0][..]));
        let DecisionPrior::WeightedDraws { weights, .. } = ok.prior() else { panic!() };
        assert_eq!(weights, vec![0.125, 0.125, 0.375, 0.375]);
        for (weights, states) in [
            (vec![0.5, 0.6], vec![vec![1.0], vec![2.0]]),
            (vec![0.5, 0.5], vec![vec![1.0], vec![2.0, 3.0]]),
            (vec![0.5, 0.5], vec![vec![f64::NAN], vec![2.0]]),
            (vec![1.0], vec![vec![1.0]]),
        ] {
            assert!(
                StackedDecisionPrior::from_structures(labels(), weights, states, &ctx).is_err()
            );
        }
        assert!(
            StackedDecisionPrior::from_structures(
                vec!["a".into(), "a".into()],
                vec![0.5, 0.5],
                vec![vec![1.0], vec![2.0]],
                &ctx
            )
            .is_err()
        );
    }

    #[test]
    fn belief_size_is_bounded_by_the_execution_memory_budget_not_a_constant() {
        use antecedent_core::execution::AdmissionPool;

        let labels = || vec!["a".to_owned(), "b".to_owned()];
        let states = || vec![vec![1.0; 1_000], vec![2.0; 1_000]];
        let tight = ExecutionContext::for_tests(1).with_admission(AdmissionPool::fixed(1, 1_000));
        let refused =
            StackedDecisionPrior::from_structures(labels(), vec![0.5, 0.5], states(), &tight)
                .unwrap_err();
        assert_eq!(refused.code(), "execution_resource_limit");
        assert_eq!(refused.details(), vec!["search.memory"]);
        assert_eq!(tight.admission().available().bytes(), 1_000, "a refusal holds nothing");

        let roomy =
            ExecutionContext::for_tests(1).with_admission(AdmissionPool::fixed(1, 1_000_000));
        let belief =
            StackedDecisionPrior::from_structures(labels(), vec![0.5, 0.5], states(), &roomy)
                .unwrap();
        assert_eq!(belief.draws_per_structure(), 1_000);
        assert_eq!(roomy.admission().available().bytes(), 1_000_000, "the lease is released");
    }
}
