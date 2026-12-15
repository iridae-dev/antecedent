//! Coherence checks and comparison helpers of a compiled product.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    AssumptionSet, AssumptionStatus, CompiledProductParts, Diagnostic, IdentificationClaimClass,
    IdentificationOutcome, IdentifiedEstimand, ProductRefusal, RdDesignParams,
    UnresolvedObligation, check_claim_class, is_failure_outcome,
};

pub(super) fn check_coherence(
    estimands: &[IdentifiedEstimand],
    assumptions: &AssumptionSet,
    parts: &CompiledProductParts,
) -> Result<(), ProductRefusal> {
    check_claim_class(parts.outcome, parts.claim_class)?;
    for world in &parts.world_obligations {
        check_claim_class(world.outcome, world.claim_class)?;
    }
    if let Some(assembled) = &parts.assembled {
        check_claim_class(assembled.outcome, assembled.claim_class)?;
    }
    if is_failure_outcome(parts.outcome) && !estimands.is_empty() {
        return Err(ProductRefusal::EstimandBesideNonIdentification { outcome: parts.outcome });
    }
    check_obligation_scope(parts)?;
    if parts.outcome == IdentificationOutcome::Identified {
        if estimands.is_empty() {
            return Err(ProductRefusal::IdentifiedWithoutEstimand);
        }
        if let Some(index) = assumptions
            .entries
            .iter()
            .position(|record| matches!(record.status, AssumptionStatus::Contradicted))
        {
            return Err(ProductRefusal::IdentifiedWithContradictedAssumption { index });
        }
        if let Some(index) = first_unresolved(&parts.unresolved_obligations) {
            return Err(ProductRefusal::IdentifiedWithUnresolvedObligation { index });
        }
    }
    for world in &parts.world_obligations {
        if world.outcome == IdentificationOutcome::Identified
            && let Some(index) = first_unresolved(&world.unresolved)
        {
            return Err(ProductRefusal::IdentifiedWithUnresolvedObligation { index });
        }
    }
    if let Some(assembled) = &parts.assembled
        && assembled.outcome == IdentificationOutcome::Identified
        && let Some(index) = first_unresolved(&assembled.unresolved)
    {
        return Err(ProductRefusal::IdentifiedWithUnresolvedObligation { index });
    }
    Ok(())
}

pub(super) fn first_unresolved(obligations: &[UnresolvedObligation]) -> Option<usize> {
    if obligations.is_empty() { None } else { Some(0) }
}

pub(super) fn check_obligation_scope(parts: &CompiledProductParts) -> Result<(), ProductRefusal> {
    for obligation in &parts.world_obligations {
        if obligation.world.is_none() {
            return Err(ProductRefusal::WorldObligationMissingWorld);
        }
    }
    if let Some(assembled) = &parts.assembled
        && let Some(world) = assembled.world
    {
        return Err(ProductRefusal::AssembledObligationNamesWorld { world });
    }
    Ok(())
}

pub(super) const fn states_identified_claim(
    outcome: IdentificationOutcome,
    class: IdentificationClaimClass,
) -> bool {
    matches!(outcome, IdentificationOutcome::Identified)
        && matches!(class, IdentificationClaimClass::IdentifiedClaim)
}

/// Verdict of [`consumption_decision`].
///
/// `MissingPremises` is reported as `premise`, `Functional` as `expression`, and
/// `Estimator` as `method`, the words the linear admission messages already use.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Consumption {
    /// The sealed estimator consumes the retained product for the requested target.
    Accepted,
    /// The consumed product has no scientific-target digest.
    Binding,
    /// The digest names a different scientific target.
    Target,
    /// The target form is outside the generic world and contrast check.
    Form,
    /// World obligations do not cover the target.
    World,
    /// A contrast has no assembled obligation.
    Assembled,
    /// The retained product is not the product the estimator was sealed with.
    Handoff,
    /// The search stopped before it could decide, or the outcome is a timeout.
    SearchExhausted,
    /// The search finished and did not identify the target.
    NotIdentified,
    /// Identified only inside a model, or the assembled functional is not an identified claim.
    Status,
    /// A licensed premise is missing or replaced.
    MissingPremises,
    /// The outcome or the estimator cannot carry this consumption.
    Unsupported,
    /// A required factor is missing or replaced.
    Factor,
    /// The identifying functional does not match the licensed estimand.
    Functional,
    /// The resolved estimator does not match the sealed method.
    Estimator,
}

impl Consumption {
    /// Stable word used in the admission message, when the verdict has one.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::Binding => "binding",
            Self::Target => "target",
            Self::Form => "unsupported",
            Self::World => "world",
            Self::Assembled => "assembled",
            Self::Handoff => "handoff",
            Self::SearchExhausted => "search_exhaustion",
            Self::NotIdentified => "non_identification",
            Self::Status => "status",
            Self::MissingPremises => "premise",
            Self::Unsupported => "unsupported",
            Self::Factor => "factor",
            Self::Functional => "expression",
            Self::Estimator => "method",
        }
    }
}

/// Facts the consumption decision reads. Callers gather them from the retained
/// product, the requested target, and the sealed estimator. This function does not.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[allow(clippy::struct_excessive_bools, reason = "each fact is an independent admission premise")]
pub struct ConsumptionFacts {
    /// The consumed product stores a target digest.
    pub bound: bool,
    /// That digest is the requested scientific target.
    pub target: bool,
    /// The target form is a world or a contrast this check covers.
    pub form_supported: bool,
    /// World obligations cover the target exactly once.
    pub worlds: bool,
    /// The contrast has its assembled obligation.
    pub assembled: bool,
    /// The retained product is the consumed product.
    pub handoff: bool,
    /// Outcome of the consumed product.
    pub outcome: IdentificationOutcome,
    /// Claim class of the consumed product.
    pub class: IdentificationClaimClass,
    /// Outcome of the assembled obligation, ignored when none was recorded.
    pub assembled_outcome: IdentificationOutcome,
    /// Claim class of the assembled obligation, ignored when none was recorded.
    pub assembled_class: IdentificationClaimClass,
    /// An assembled obligation was recorded.
    pub assembled_present: bool,
    /// A bounded-search diagnostic was retained.
    pub bounded_search: bool,
    /// The licensed identification is nonparametric.
    pub licensed_nonparametric: bool,
    /// Licensed premises are the consumed premises.
    pub premises: bool,
    /// Licensed factors are the consumed factors.
    pub factors: bool,
    /// The licensed estimand is among the consumed functionals.
    pub functional: bool,
    /// Identifier and estimator names match the resolved method.
    pub estimator_matches: bool,
    /// The estimator is the linear adjustment that can consume this functional.
    pub estimator_eligible: bool,
}

/// Whether a sealed estimator consumes the retained product for the requested target.
///
/// The first failing fact is the verdict. Search exhaustion is decided before a
/// finished non-identification, and a missing premise is decided only after the
/// product is an identified claim. Callers in lowering install, prepared rebind,
/// and replay pass the facts; they do not repeat this match.
#[must_use]
pub const fn consumption_decision(facts: ConsumptionFacts) -> Consumption {
    if !facts.bound {
        return Consumption::Binding;
    }
    if !facts.target {
        return Consumption::Target;
    }
    if !facts.form_supported {
        return Consumption::Form;
    }
    if !facts.worlds {
        return Consumption::World;
    }
    if !facts.assembled {
        return Consumption::Assembled;
    }
    if !facts.handoff {
        return Consumption::Handoff;
    }
    if facts.bounded_search || matches!(facts.outcome, IdentificationOutcome::TimedOut) {
        return Consumption::SearchExhausted;
    }
    if matches!(facts.outcome, IdentificationOutcome::Unidentified) {
        return Consumption::NotIdentified;
    }
    if matches!(
        facts.outcome,
        IdentificationOutcome::Unsupported
            | IdentificationOutcome::NumericallyInfeasible
            | IdentificationOutcome::Uncalibrated
    ) || matches!(facts.class, IdentificationClaimClass::UnsupportedExtrapolation)
    {
        return Consumption::Unsupported;
    }
    let identified = states_identified_claim(facts.outcome, facts.class);
    let assembled_identified = facts.assembled_present
        && states_identified_claim(facts.assembled_outcome, facts.assembled_class);
    if !facts.licensed_nonparametric || !identified || !assembled_identified {
        return Consumption::Status;
    }
    if !facts.premises {
        return Consumption::MissingPremises;
    }
    if !facts.factors {
        return Consumption::Factor;
    }
    if !facts.functional {
        return Consumption::Functional;
    }
    if !facts.estimator_matches {
        return Consumption::Estimator;
    }
    if !facts.estimator_eligible {
        return Consumption::Unsupported;
    }
    Consumption::Accepted
}

pub(super) const fn numerically_feasible(
    outcome: IdentificationOutcome,
    value: Option<f64>,
) -> bool {
    if matches!(outcome, IdentificationOutcome::NumericallyInfeasible) {
        return false;
    }
    match value {
        Some(number) => number.is_finite(),
        None => false,
    }
}

pub(super) const fn outcome_code(outcome: IdentificationOutcome) -> u64 {
    match outcome {
        IdentificationOutcome::Identified => 1,
        IdentificationOutcome::Unidentified => 2,
        IdentificationOutcome::Unsupported => 3,
        IdentificationOutcome::TimedOut => 4,
        IdentificationOutcome::NumericallyInfeasible => 5,
        IdentificationOutcome::Uncalibrated => 6,
    }
}

pub(super) const fn claim_code(class: IdentificationClaimClass) -> u64 {
    match class {
        IdentificationClaimClass::IdentifiedClaim => 1,
        IdentificationClaimClass::ModelConditional => 2,
        IdentificationClaimClass::UnsupportedExtrapolation => 3,
    }
}

pub(super) fn is_bounded_search(diagnostic: &Diagnostic) -> bool {
    let code = diagnostic.code.as_ref();
    code == crate::generalized::CAPPED_COMPLETION_DIAGNOSTIC_CODE
        || code.ends_with(".search_bounded")
        || code == crate::temporal_mag::HISTORY_CAPPED
}

pub(super) fn count(len: usize) -> u64 {
    u64::try_from(len).unwrap_or(u64::MAX)
}

pub(super) fn nth_raw(index: usize) -> u32 {
    u32::try_from(index).unwrap_or(u32::MAX)
}

pub(super) fn same_estimands(left: &[IdentifiedEstimand], right: &[IdentifiedEstimand]) -> bool {
    left.len() == right.len() && left.iter().zip(right).all(|(a, b)| same_estimand(a, b))
}

pub(super) fn same_estimand(left: &IdentifiedEstimand, right: &IdentifiedEstimand) -> bool {
    left.method == right.method
        && left.adjustment_set == right.adjustment_set
        && left.instruments == right.instruments
        && left.mediators == right.mediators
        && left.functional == right.functional
        && same_rd(left.rd_design, right.rd_design)
}

pub(super) const fn same_rd(left: Option<RdDesignParams>, right: Option<RdDesignParams>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.running_variable.raw() == b.running_variable.raw()
                && a.cutoff.to_bits() == b.cutoff.to_bits()
                && a.bandwidth.to_bits() == b.bandwidth.to_bits()
        }
        (None, Some(_)) | (Some(_), None) => false,
    }
}
