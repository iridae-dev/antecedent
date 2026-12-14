//! The admission kernel.
//!
//! These functions decide a declaration check and nothing else. They allocate nothing and
//! read nothing but the facts the caller gathered from a declaration. The production
//! admission path calls them, and the translated copies are proved equal to the composition
//! rule.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

/// One operation of the composition table, in the order of the Lean rule.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum KernelOp {
    /// Transport.
    Transport,
    /// Condition.
    Condition,
    /// Roll forward.
    RollForward,
    /// Nowcast.
    Nowcast,
    /// Aggregate.
    Aggregate,
    /// Reconcile.
    Reconcile,
    /// Stack.
    Stack,
    /// Intervene.
    Intervene,
    /// Counterfactual.
    Counterfactual,
    /// Interval, the conformal group.
    Interval,
    /// Assess.
    Assess,
    /// Decide.
    Decide,
    /// Attribute.
    Attribute,
}

/// A declaration check the kernel can decide.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum KernelCheck {
    /// The law declares the conditional law.
    ConditionalLaw,
    /// The law declares the intervention law.
    InterventionLaw,
    /// The law declares a linear map.
    LinearMap,
    /// The law declares a mean or a quantile.
    MeanOrQuantile,
    /// The law declares a quantile or a CDF.
    QuantileOrCdf,
    /// The law is model-backed.
    ModelBacked,
    /// The reading is interventional.
    ReadingInterventional,
    /// The subject is an outcome.
    SubjectOutcome,
    /// The basis is predictive.
    BasisPredictive,
}

/// The facts of one declaration the kernel reads.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[allow(clippy::struct_excessive_bools, reason = "these kernel premises are independent facts")]
pub struct KernelFacts {
    /// The conditional law is declared.
    pub conditional_law: bool,
    /// The intervention law is declared.
    pub intervention_law: bool,
    /// A linear map is declared.
    pub linear_map: bool,
    /// A mean is declared.
    pub mean: bool,
    /// A quantile is declared.
    pub quantile: bool,
    /// A CDF is declared.
    pub cdf: bool,
    /// The origin is a model.
    pub model_backed: bool,
    /// The reading is interventional.
    pub reading_interventional: bool,
    /// The subject is an outcome.
    pub subject_outcome: bool,
    /// The basis is predictive.
    pub basis_predictive: bool,
}

/// Whether `check` fails on `facts`.
#[must_use]
pub const fn check_fails(check: KernelCheck, facts: KernelFacts) -> bool {
    match check {
        KernelCheck::ConditionalLaw => !facts.conditional_law,
        KernelCheck::InterventionLaw => !facts.intervention_law,
        KernelCheck::LinearMap => !facts.linear_map,
        KernelCheck::MeanOrQuantile => !(facts.mean || facts.quantile),
        KernelCheck::QuantileOrCdf => !(facts.quantile || facts.cdf),
        KernelCheck::ModelBacked => !facts.model_backed,
        KernelCheck::ReadingInterventional => !facts.reading_interventional,
        KernelCheck::SubjectOutcome => !facts.subject_outcome,
        KernelCheck::BasisPredictive => !facts.basis_predictive,
    }
}

/// Whether `op` admits a declaration with `facts`. This is the predicate of the composition rule.
#[must_use]
pub const fn admits(op: KernelOp, facts: KernelFacts) -> bool {
    match op {
        KernelOp::Condition => !check_fails(KernelCheck::ConditionalLaw, facts),
        KernelOp::RollForward | KernelOp::Nowcast | KernelOp::Counterfactual => {
            !check_fails(KernelCheck::ModelBacked, facts)
        }
        KernelOp::Aggregate | KernelOp::Reconcile => !check_fails(KernelCheck::LinearMap, facts),
        KernelOp::Intervene => !check_fails(KernelCheck::InterventionLaw, facts),
        KernelOp::Interval => !check_fails(KernelCheck::MeanOrQuantile, facts),
        KernelOp::Decide => {
            !check_fails(KernelCheck::ReadingInterventional, facts)
                && !check_fails(KernelCheck::SubjectOutcome, facts)
                && !check_fails(KernelCheck::BasisPredictive, facts)
        }
        KernelOp::Transport | KernelOp::Stack | KernelOp::Assess | KernelOp::Attribute => true,
    }
}
