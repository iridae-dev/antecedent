//! The stacked structures as a belief over a scalar decision state.
//!
//! A [`StackedMechanismComposition`] carries structural uncertainty as stacking weights over
//! alternative compositions. The expected value of sample information is evaluated by the one
//! design-ranking route ([`crate::analysis::design_ranking::evaluate`]), which takes a decision
//! problem and a belief over a scalar decision state. This module expresses the stacked
//! structures as that belief ([`StackedDecisionPrior::state_prior`], weighted draws of the
//! state); the value itself is the ranking's, with its source-overlap, cost-unit, prior and
//! candidate checks. Nothing here values information.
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
//! one row per `(k, j)` with mass `w_k / m`; the structure of every row is retained. Drawing a
//! Bayesian-bootstrap replicate and then a structure from it has the replicate mean as its
//! marginal mixture mass, so [`StackedWeightBasis::ReplicateMean`] is that law
//! evaluated without the sampling noise of the structure label, and
//! [`StackedWeightBasis::Replicate`] is the law at one replicate, for a sensitivity of the
//! value to the weights. Draws of `theta` are keyed by the structure label and the draw
//! ordinal under the context's seed, so they do not depend on the weights, the other
//! structures, or the order of the candidates.
//!
//! # What the value measures
//!
//! The value of a study is the expected reduction in decision regret from data about `theta`
//! (a signal `y | theta` the caller's provider defines). A structure matters to the value only
//! through the law of `theta` it implies, so evidence discriminates structures exactly when
//! the structures imply different laws of the quantity the study observes, and it is worth
//! something exactly when learning which law holds can change the preferred action. When
//! every structure prefers the same action in every draw the value is zero. The weights
//! enter through their mixture: the value of the marginal belief depends on a replicate
//! spread only through its mean, and the spread itself is exposed by evaluating at replicates.
//!
//! # Assumptions
//!
//! The value is conditional on the stack: the weights are a predictive mixture fitted on
//! validation evidence, not posterior model probabilities, and the draws are first-order
//! parameter draws, not a sampling distribution. Nothing here is a coverage claim, and the
//! value is only as good as the signal law of the caller's provider.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::execution::AdmissionLease;
use antecedent_core::{CanonicalWriter, ExecutionContext, derive_stream, mix64};
use antecedent_kernels::standard_normal;
use antecedent_model::compose::{COMPOSITION_STREAM_DOMAIN, MeanContrast, noise_stream_index};

use antecedent_design::DecisionContract;
use antecedent_design::decision_structural::{
    AtomEvidence, AtomStatus, StructuralAtom, StructuralDecisionResult, evaluate_structural,
};
use antecedent_stats::stacking::StackingFit;

use super::{
    Refusal, STACKED_CELL, Stack, StackedMechanismComposition, check_cancelled, model_refusal,
    publish_revision, refusal_of, search_refusal, structural_refusal, unsupported,
};
use crate::ClassPrior;
use crate::analysis::design_ranking::PriorDeclWire;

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

/// Which stacking weights the belief uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StackedWeightBasis {
    /// The point stacking weights.
    Point,
    /// The mean of the Bayesian-bootstrap replicates: the marginal mixture mass of drawing a
    /// replicate and then a structure from it.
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
    /// Which stacking weights the belief uses.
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
    /// A belief from explicit stacking weights and draws of the state, one list of the same
    /// non-zero length per structure.
    ///
    /// # Errors
    /// Fewer than two structures, repeated or blank labels, weights that are not finite,
    /// nonnegative and summing to one, lists of unequal or zero length, a non-finite state, or
    /// a belief the execution's memory cannot admit.
    #[doc(hidden)]
    pub fn from_structures(
        labels: Vec<String>,
        weights: Vec<f64>,
        states: Vec<Vec<f64>>,
        ctx: &ExecutionContext,
    ) -> Result<Self, Refusal> {
        let m = states.first().map_or(0, Vec::len);
        // The one flat copy of the draws the belief keeps.
        let _flat = admit_belief(ctx, labels.len().checked_mul(m), 1, "stacked belief")?;
        Self::validated(labels, weights, states)
    }

    /// The belief of a declaration that already holds its draws: the checks of
    /// [`Self::from_structures`] without the admission of a copy the caller's own wire paid for.
    pub(crate) fn validated(
        labels: Vec<String>,
        weights: Vec<f64>,
        states: Vec<Vec<f64>>,
    ) -> Result<Self, Refusal> {
        let k = labels.len();
        if k < 2 || weights.len() != k || states.len() != k {
            return Err(unsupported(
                "a stacked belief needs one stacking weight and one draw list per structure, and at least two structures",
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
            return Err(unsupported("stacking weights must be nonnegative and sum to one"));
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
        Ok(Self {
            labels,
            weights,
            draws_per_structure: m,
            states: states.into_iter().flatten().collect(),
        })
    }

    /// The structure labels in candidate order.
    #[must_use]
    pub fn labels(&self) -> Vec<&str> {
        self.labels.iter().map(String::as_str).collect()
    }

    /// The stacking weights in candidate order.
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

    /// The belief as the prior of a design-ranking request: a stack of structures, one weight
    /// per structure and its draws of the state in the structure-major order of
    /// [`Self::structure_of_row`]. The ranking rebuilds the belief from these parts and
    /// recomputes its identity; a belief is never declared by a claimed identity.
    #[must_use]
    pub fn state_prior(&self) -> PriorDeclWire {
        PriorDeclWire::StackedStructures {
            labels: self.labels.clone(),
            weights: self.weights.clone(),
            draws_per_structure: self.draws_per_structure,
            states: self.states.clone(),
        }
    }

    /// The draws of the state and the mass of every draw, `w_k / m`, in structure-major order.
    #[doc(hidden)]
    #[must_use]
    pub fn weighted_rows(&self) -> (Vec<f64>, Vec<f64>) {
        let m = self.draws_per_structure;
        let masses = self.weights.iter().flat_map(|w| std::iter::repeat_n(w / m as f64, m));
        (self.states.clone(), masses.collect())
    }

    /// Digest of the labels, stacking weights and draws.
    #[must_use]
    pub fn identity(&self) -> String {
        antecedent_design::design_ranking_artifact::stacked_structures_identity(
            &self.labels,
            &self.weights,
            self.draws_per_structure as u64,
            &self.states,
        )
    }
}

const NO_GROUPS: &[Vec<usize>] = &[];

/// Relative tolerance under which two quantities of indistinguishable candidates agree.
const GROUP_AGREEMENT_TOLERANCE: f64 = 1e-9;

fn agree(a: f64, b: f64) -> bool {
    (a - b).abs() <= GROUP_AGREEMENT_TOLERANCE * (1.0 + a.abs().max(b.abs()))
}

/// The key of a candidate in a declared class measure: the first eight bytes of the digest of
/// its label, so a measure keyed by candidate names it the way a measure over graph-class members
/// names a member by fingerprint.
#[doc(hidden)]
#[must_use]
pub fn candidate_class_key(label: &str) -> u64 {
    let mut writer = CanonicalWriter::new("antecedent.mechanism_revision.stack_candidate_key");
    writer.text(label);
    let digest = writer.finish();
    let mut key = [0_u8; 8];
    key.copy_from_slice(&digest[..8]);
    u64::from_le_bytes(key)
}

impl StackedMechanismComposition {
    /// The groups of candidates the validation evidence cannot tell apart, as candidate
    /// indices. Empty for a stack whose weights were retained without their fit.
    fn indistinguishable_groups(&self) -> &[Vec<usize>] {
        self.weights_of().fit().map_or(NO_GROUPS, StackingFit::indistinguishable_groups)
    }

    /// Refuse when two members of one indistinguishable group differ in `disagree`, the
    /// decision-relevant quantity the caller compares. The split of weight inside such a group
    /// is the limit of an iteration from the uniform start, not something the evidence
    /// determined: it would act as a within-class measure nobody declared.
    fn refuse_disagreeing_groups(
        &self,
        stage: &'static str,
        disagree: impl Fn(usize, usize) -> bool,
    ) -> Result<(), Refusal> {
        for group in self.indistinguishable_groups() {
            let first = group[0];
            if let Some(&other) = group[1..].iter().find(|&&member| disagree(first, member)) {
                return Err(refusal_of(
                    antecedent_core::reason_code!("invalid_argument"),
                    stage,
                    antecedent_core::reason_details::mechanism_revision::STACKING_CANDIDATES_INVALID,
                    format!(
                        "candidates `{}` and `{}` cannot be told apart on the validation evidence \
                         but imply different values of the decision quantity, so the split of \
                         weight between them would be an undeclared measure; declare the measure \
                         over them (a class prior under a named assumption) or validate on \
                         interventional rows that separate them",
                        self.candidates[first].label, self.candidates[other].label
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Refuse a decision whose per-structure results differ inside an indistinguishable group.
    pub(super) fn refuse_disagreeing_decisions(
        &self,
        result: &StructuralDecisionResult,
    ) -> Result<(), Refusal> {
        let same_status = |a: usize, b: usize| {
            matches!(
                (&result.atoms[a].status, &result.atoms[b].status),
                (AtomStatus::Evaluated(_), AtomStatus::Evaluated(_))
                    | (AtomStatus::Unidentified, AtomStatus::Unidentified)
                    | (AtomStatus::Unevaluated(_), AtomStatus::Unevaluated(_))
            )
        };
        let same_values = |a: usize, b: usize| {
            result.actions.iter().all(|action| match (action.per_atom[a], action.per_atom[b]) {
                (Some(x), Some(y)) => agree(x, y),
                (None, None) => true,
                _ => false,
            })
        };
        self.refuse_disagreeing_groups("decide", |a, b| !(same_status(a, b) && same_values(a, b)))
    }

    /// The stacking weights with the split inside every indistinguishable group replaced by the
    /// conditional masses of the declared `measure`, each group keeping its total weight.
    fn declared_split(
        &self,
        mut weights: Vec<f64>,
        measure: &ClassPrior,
    ) -> Result<Vec<f64>, Refusal> {
        if measure.assumption().is_none() {
            return Err(unsupported(
                "a measure over indistinguishable candidates is declared under a named assumption",
            ));
        }
        for group in self.indistinguishable_groups() {
            let keys: Vec<u64> =
                group.iter().map(|&k| candidate_class_key(&self.candidates[k].label)).collect();
            let masses = measure.conditional_masses(&keys).map_err(|_| {
                unsupported(
                    "the declared measure gives no mass to every candidate of an indistinguishable group",
                )
            })?;
            let total: f64 = group.iter().map(|&k| weights[k]).sum();
            for (&k, mass) in group.iter().zip(masses) {
                weights[k] = total * mass;
            }
        }
        Ok(weights)
    }

    /// The structures of the stack as a belief over the decision state `state`, with the split
    /// of weight inside every group of indistinguishable candidates taken from the declared
    /// class `measure` instead of refused. The measure names its assumption; the belief's
    /// identity covers the weights it produced.
    ///
    /// # Errors
    /// As [`Self::decision_prior`], a measure that names no assumption, or one that gives no
    /// mass to every candidate of a group.
    pub fn decision_prior_with_class_measure(
        &self,
        state: &StackedDecisionState,
        config: StackedPriorConfig,
        measure: &ClassPrior,
        ctx: &ExecutionContext,
    ) -> Result<StackedDecisionPrior, Refusal> {
        check_cancelled(ctx)?;
        publish_revision(
            Some(ctx),
            STACKED_CELL,
            "antecedent.mechanism_revision.StackedMechanismComposition.decision_prior",
            super::identity::question(
                "antecedent.mechanism_revision.StackedMechanismComposition.decision_prior",
                |d| {
                    d.field("stack", self);
                    d.field("state", state);
                    d.field("config", &config);
                    d.field("measure", measure);
                },
            ),
            |scoped| self.build_prior(state, config, Some(measure), scoped.unwrap_or(ctx)),
        )
    }

    /// Evaluate `contract` over the structures of the stack with the split of weight inside every
    /// group of indistinguishable candidates taken from the declared class `measure`. The
    /// contract is evaluated under the policy it declares.
    ///
    /// # Errors
    /// As [`Self::decide`], a measure that names no assumption, or one that gives no mass to
    /// every candidate of a group.
    pub fn decide_with_class_measure(
        &self,
        contract: &DecisionContract,
        evidence: Vec<AtomEvidence>,
        measure: &ClassPrior,
    ) -> Result<StructuralDecisionResult, Refusal> {
        let mut atoms = self.structural_atoms(evidence)?;
        let weights = self.declared_split(
            atoms.iter().map(|a| a.probability.unwrap_or(0.0)).collect(),
            measure,
        )?;
        for (atom, weight) in atoms.iter_mut().zip(weights) {
            atom.probability = Some(weight);
        }
        publish_revision(
            None,
            STACKED_CELL,
            "antecedent.mechanism_revision.StackedMechanismComposition.decide",
            super::identity::question(
                "antecedent.mechanism_revision.StackedMechanismComposition.decide",
                |d| {
                    d.field("stack", self);
                    d.field("contract", contract);
                    d.field("atoms", atoms.as_slice());
                    d.field("measure", measure);
                },
            ),
            |_| evaluate_structural(contract, &atoms).map_err(|e| structural_refusal(&e)),
        )
    }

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

    /// The structures of the stack as weightless scenarios: one atom per candidate with no
    /// probability, `evidence` being the evidence under each structure in candidate order. This
    /// is the form in which the structures enter the inverse query and the robust adapters,
    /// which answer for every structure and read no mass from a stacking weight.
    ///
    /// # Errors
    /// An evidence list of another length than the candidates.
    pub fn structural_scenarios(
        &self,
        evidence: Vec<AtomEvidence>,
    ) -> Result<Vec<StructuralAtom>, Refusal> {
        let mut atoms = self.structural_atoms(evidence)?;
        for atom in &mut atoms {
            atom.probability = None;
        }
        Ok(atoms)
    }

    /// The structures of the stack as a belief over the decision state `state`; its
    /// [`StackedDecisionPrior::state_prior`] is the prior of a design-ranking request.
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
            super::identity::question(
                "antecedent.mechanism_revision.StackedMechanismComposition.decision_prior",
                |d| {
                    d.field("stack", self);
                    d.field("state", state);
                    d.field("config", &config);
                },
            ),
            |scoped| self.build_prior(state, config, None, scoped.unwrap_or(ctx)),
        )
    }

    fn build_prior(
        &self,
        state: &StackedDecisionState,
        config: StackedPriorConfig,
        measure: Option<&ClassPrior>,
        ctx: &ExecutionContext,
    ) -> Result<StackedDecisionPrior, Refusal> {
        if config.draws_per_structure == 0 {
            return Err(unsupported("draws_per_structure must be positive"));
        }
        let mut weights = self.belief_weights(config.weights)?;
        if let Some(measure) = measure {
            weights = self.declared_split(weights, measure)?;
        }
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
        if measure.is_none() {
            self.refuse_disagreeing_groups("decide", |a, b| {
                states[a].iter().zip(&states[b]).any(|(x, y)| !agree(*x, *y))
            })?;
        }
        StackedDecisionPrior::from_structures(labels, weights, states, ctx)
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
        let PriorDeclWire::StackedStructures { weights, .. } = ok.state_prior() else { panic!() };
        assert_eq!(weights, vec![0.25, 0.75]);
        assert_eq!(ok.weighted_rows().1, vec![0.125, 0.125, 0.375, 0.375]);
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
