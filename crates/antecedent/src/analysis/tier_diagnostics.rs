//! Tier-aware overlap and E-value diagnostics of an executed tiered result.
//!
//! A tiered study (`.tiered_background(..)`) runs one of two supported average-effect cells:
//!
//! * **`CoDetermined`**: same-tier nodes are bidirected, the tier closure is the
//!   generalized-adjustment set, and the AIPW estimator fits a propensity on it. The
//!   executed design is that closure set and its row identity; the overlap report is the
//!   one the estimator itself computed on that design.
//! * **`Unknown`**: within-tier orientation is not known, so the cell reports two declared
//!   orientation scenarios (treatment precedes every same-tier peer, or follows every
//!   peer) from a linear adjustment. There is no single effect, no single adjustment set
//!   and no propensity score.
//!
//! [`tier_diagnostics`] reads **only what the executed result carries** and states which
//! diagnostic is available for it. Nothing is refit, and no graph is built: in particular
//! no DAG with an assumed (or assumed absent) within-tier edge is constructed to run a
//! graph-based check on, because the tier background deliberately does not assert one.
//!
//! * **Overlap.** Available for `CoDetermined` when the estimator carried an overlap
//!   report (a propensity-based estimator). Typed unavailable for `Unknown`, and for a
//!   `CoDetermined` result whose estimator fits no propensity.
//! * **E-value, point.** The `CoDetermined` cell attaches a point E-value from the
//!   effect and the outcome SD (`RR ~ exp(0.91 d)`, `VanderWeele` and Ding). It is reported
//!   with its method. When the E-value on the result instead came from the E-value
//!   refuter (which reports the smaller of a point and a converted interval-limit
//!   E-value, one number), it embeds a converted endpoint and is not reported as a point
//!   E-value. Typed unavailable for `Unknown`.
//! * **E-value, interval.** Never reported: the converted effect-interval endpoint is an
//!   approximation whose own uncertainty is excluded and no coverage record measures it.
//!   It is a typed unavailable field on every result, not an omitted one.
//!
//! The E-value is a sensitivity summary of the stated no-latent-path premise, never a
//! test of it and never a tier-identification certificate.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{ExecutionContext, VariableId, reason_code};
use antecedent_estimate::{Availability, OverlapReport, Unavailable};

use crate::result::StudyResult;

/// Derivation rule of a single-treatment `CoDetermined` closure identification.
const CLOSURE_RULE: &str = "tiered.closure";

/// Derivation rule of the `Unknown` two-scenario identification.
const UNKNOWN_RULE: &str = "tiered.unknown.envelope";

/// Diagnostic code under which the `CoDetermined` cell attaches its point E-value.
const POINT_EVALUE_DIAGNOSTIC: &str = "tiered.evalue.vanderweele_approx";

/// A refusal to read tier diagnostics off a result, with its registered reason code.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{detail}: {message}")]
pub struct TierDiagnosticsError {
    /// Registered runtime-refusal reason code.
    pub code: &'static str,
    /// Stable `tier_diagnostics.*` detail.
    pub detail: &'static str,
    /// Human-readable explanation.
    pub message: String,
}

/// One declared orientation scenario of an `Unknown` tiered result.
#[derive(Clone, Debug, PartialEq)]
pub struct TierScenario {
    /// Scenario estimand method (`tiered.unknown.pretreatment` or `tiered.unknown.closure`).
    pub method: Arc<str>,
    /// The adjustment set of that scenario.
    pub adjustment: Vec<VariableId>,
    /// The scenario effect as reported.
    pub effect: f64,
}

/// The design the tiered result actually executed.
#[derive(Clone, Debug, PartialEq)]
pub enum TierDesign {
    /// `CoDetermined`: one tier-closure adjustment set.
    CoDeterminedClosure {
        /// The closure adjustment set the estimand used.
        adjustment: Vec<VariableId>,
        /// Complete rows that informed the fit, when the estimator recorded them.
        rows: Option<u64>,
        /// Whether the estimator fitted a propensity score (and so has an overlap report).
        propensity_scored: bool,
    },
    /// `Unknown`: two declared orientation scenarios, never one set and never one DAG.
    UnknownScenarios {
        /// The scenarios in estimand order. They are not exhaustive completions of the
        /// unknown within-tier orientation and not bounds over it.
        scenarios: Vec<TierScenario>,
    },
}

/// A point E-value with the method that produced it.
#[derive(Clone, Debug, PartialEq)]
pub struct TierPointEvalue {
    /// The E-value: the confounding strength, on the risk-ratio scale, needed to explain
    /// away the point effect. Always at least 1.
    pub value: f64,
    /// The conversion used to put the effect on the risk-ratio scale.
    pub method: Arc<str>,
}

/// E-value diagnostics: the point value where supported, the interval value never.
#[derive(Clone, Debug, PartialEq)]
pub struct TierEvalue {
    /// The point E-value, or the typed reason it is not carried.
    pub point: Availability<TierPointEvalue>,
    /// Why no E-value for the effect-interval limit is reported (always present).
    pub interval: Unavailable,
}

/// Which diagnostics a tiered result carries.
#[derive(Clone, Debug, PartialEq)]
pub struct TierDiagnostics {
    /// The executed design.
    pub design: TierDesign,
    /// The estimator's own overlap report, or the typed reason there is none.
    pub overlap: Availability<OverlapReport>,
    /// E-value diagnostics.
    pub evalue: TierEvalue,
}

fn refusal(code: &'static str, detail: &'static str, message: &str) -> TierDiagnosticsError {
    TierDiagnosticsError { code, detail, message: message.to_owned() }
}

fn not_tiered() -> TierDiagnosticsError {
    refusal(
        reason_code!("invalid_argument"),
        antecedent_core::reason_details::tier_diagnostics::NOT_A_TIERED_AVERAGE_RESULT,
        "the result is not a single-treatment tiered average-effect result: it records neither a \
         CoDetermined tier-closure identification nor the Unknown two-scenario identification \
         with scenario effects (a joint-cell or non-tiered result has no tier diagnostics)",
    )
}

/// Observe cancellation: a cancelled read reports no diagnostics, never a partial set.
fn observe(ctx: &ExecutionContext) -> Result<(), TierDiagnosticsError> {
    if ctx.cancellation.is_cancelled() {
        return Err(refusal(
            reason_code!("cancelled_no_claim"),
            antecedent_core::reason_details::tier_diagnostics::CANCELLED,
            "reading the tier diagnostics was cancelled; none is reported and the stop is not a \
             verdict on the result",
        ));
    }
    Ok(())
}

fn unavailable(detail: &'static str, reason: &'static str) -> Unavailable {
    Unavailable { code: reason_code!("diagnostic_not_available"), detail, reason }
}

/// Read the tier diagnostics a supported tiered average-effect result carries.
///
/// # Errors
/// `invalid_argument` (`tier_diagnostics.not_a_tiered_average_result`)
/// when it is not a single-treatment `CoDetermined` closure or `Unknown` two-scenario
/// average-effect result; `cancelled_no_claim` (`tier_diagnostics.cancelled`) when `ctx` is
/// cancelled (observed on entry, before each of the two tier reads and once per scenario),
/// with no diagnostics reported.
pub fn tier_diagnostics(
    result: &StudyResult,
    ctx: &ExecutionContext,
) -> Result<TierDiagnostics, TierDiagnosticsError> {
    let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
        ctx,
        crate::planner::lowered::ProgramCell::TierDiagnosticsReading,
        "antecedent.tier_diagnostics",
        tier_question(&tier_reads(result)),
    )
    .map_err(|refusal| TierDiagnosticsError {
        code: refusal.code(),
        detail: refusal.detail,
        message: refusal.message().to_owned(),
    })?;
    publication.finish(read_tier_diagnostics(result, &scoped))
}

/// Everything the tier reading reads of a result: the identities of the program and execution
/// that produced it, the adjustment it names, the effect and scenario effects, the row count,
/// whether an overlap report is carried, the E-value fields and the derivation rules.
struct TierReads<'a> {
    lowered: Option<antecedent_core::SemanticDigest>,
    execution: Option<antecedent_core::SemanticDigest>,
    method: &'a str,
    adjustment: &'a [VariableId],
    effect: Option<f64>,
    scenario_effects: Option<&'a [f64]>,
    rows: Option<u64>,
    overlap_carried: bool,
    evalue: Option<f64>,
    evalue_threshold: Option<f64>,
    evalue_method: Option<&'a str>,
    rules: Vec<&'a str>,
    scenarios: Vec<(&'a str, Vec<VariableId>)>,
}

fn tier_reads(result: &StudyResult) -> TierReads<'_> {
    let effect = result.estimate.as_effect();
    TierReads {
        lowered: result.lowered_identity,
        execution: result.execution_identity,
        method: &result.estimand.method,
        adjustment: &result.estimand.adjustment_set,
        effect: effect.map(|effect| effect.ate),
        scenario_effects: effect.and_then(|effect| effect.scenarios.effects.as_deref()),
        rows: effect.and_then(|effect| effect.provenance.n_obs),
        overlap_carried: effect.is_some_and(|effect| effect.diagnostics.overlap_report.is_some()),
        evalue: effect.and_then(|effect| effect.diagnostics.evalue),
        evalue_threshold: effect.and_then(|effect| effect.diagnostics.evalue_threshold),
        evalue_method: result
            .diagnostics
            .iter()
            .find(|d| d.code.as_ref() == POINT_EVALUE_DIAGNOSTIC)
            .and_then(|d| d.fields.iter().find(|(key, _)| key.as_ref() == "method"))
            .map(|(_, method)| method.as_ref()),
        rules: result
            .identification
            .derivation
            .steps
            .iter()
            .map(|step| step.rule.as_ref())
            .collect(),
        scenarios: result
            .identification
            .estimands
            .iter()
            .map(|estimand| (estimand.method.as_ref(), estimand.adjustment_set.to_vec()))
            .collect(),
    }
}

/// The question of one tier reading: every value of the result the reading reads.
fn tier_question(reads: &TierReads<'_>) -> [u8; 32] {
    use crate::analysis::supplied_identity::Declaration;
    let mut declaration = Declaration::new("antecedent.estimate.tier_diagnostics.v2");
    declaration
        .field("lowered", &reads.lowered)
        .field("execution", &reads.execution)
        .field("method", reads.method)
        .field("adjustment", reads.adjustment)
        .field("effect", &reads.effect)
        .field("scenario_effects", &reads.scenario_effects)
        .field("rows", &reads.rows)
        .field("overlap_carried", &reads.overlap_carried)
        .field("evalue", &reads.evalue)
        .field("evalue_threshold", &reads.evalue_threshold)
        .field("evalue_method", &reads.evalue_method)
        .field("rules", &reads.rules)
        .field("scenarios", &reads.scenarios);
    declaration.finish()
}

fn read_tier_diagnostics(
    result: &StudyResult,
    ctx: &ExecutionContext,
) -> Result<TierDiagnostics, TierDiagnosticsError> {
    observe(ctx)?;
    let derived = |rule: &str| {
        result.identification.derivation.steps.iter().any(|step| step.rule.as_ref() == rule)
    };
    let effect = result.estimate.as_effect().ok_or_else(not_tiered)?;
    if derived(CLOSURE_RULE) && effect.scenarios.effects.is_none() && effect.ate.is_finite() {
        observe(ctx)?;
        let design = TierDesign::CoDeterminedClosure {
            adjustment: result.estimand.adjustment_set.to_vec(),
            rows: effect.provenance.n_obs,
            propensity_scored: effect.diagnostics.overlap_report.is_some(),
        };
        let overlap = effect.diagnostics.overlap_report.clone().map_or_else(
            || {
                Availability::Unavailable(unavailable(
                    antecedent_core::reason_details::tier_diagnostics::OVERLAP_NOT_CARRIED,
                    "the executed estimator fitted no propensity score, so the result carries no \
                     overlap report; none is refit here because a refit would be a design the \
                     estimate did not use",
                ))
            },
            Availability::Available,
        );
        let evalue = TierEvalue { point: point_evalue(result), interval: interval_withheld() };
        return Ok(TierDiagnostics { design, overlap, evalue });
    }
    if derived(UNKNOWN_RULE) {
        observe(ctx)?;
        let effects = effect.scenarios.effects.as_deref().ok_or_else(not_tiered)?;
        let estimands = &result.identification.estimands;
        if effects.len() != estimands.len() || effects.is_empty() {
            return Err(not_tiered());
        }
        let mut scenarios = Vec::with_capacity(effects.len());
        for (estimand, &value) in estimands.iter().zip(effects) {
            observe(ctx)?;
            scenarios.push(TierScenario {
                method: Arc::clone(&estimand.method),
                adjustment: estimand.adjustment_set.to_vec(),
                effect: value,
            });
        }
        return Ok(TierDiagnostics {
            design: TierDesign::UnknownScenarios { scenarios },
            overlap: Availability::Unavailable(unavailable(
                antecedent_core::reason_details::tier_diagnostics::UNKNOWN_SCENARIOS_NO_OVERLAP,
                "the Unknown-tier cell is a linear adjustment under two declared orientation \
                 scenarios: it fits no propensity score, so no overlap is carried; none is refit \
                 here and no within-tier edge is assumed to build one",
            )),
            evalue: TierEvalue {
                point: Availability::Unavailable(unavailable(
                    antecedent_core::reason_details::tier_diagnostics::UNKNOWN_SCENARIOS_NO_EVALUE,
                    "the Unknown-tier headline effect is NaN by design and the two scenario \
                     effects rest on different orientation assumptions over the same data; one \
                     E-value would be a statement across structural scenarios, so none is formed",
                )),
                interval: interval_withheld(),
            },
        });
    }
    Err(not_tiered())
}

/// The `CoDetermined` point E-value, only when it is the tier cell's own point value.
fn point_evalue(result: &StudyResult) -> Availability<TierPointEvalue> {
    let Some(effect) = result.estimate.as_effect() else {
        return Availability::Unavailable(unavailable(
            antecedent_core::reason_details::tier_diagnostics::EVALUE_NOT_COMPUTED,
            "the result carries no effect estimate to put an E-value on",
        ));
    };
    let attached = result.diagnostics.iter().find(|d| d.code.as_ref() == POINT_EVALUE_DIAGNOSTIC);
    match (effect.diagnostics.evalue, effect.diagnostics.evalue_threshold, attached) {
        (Some(value), None, Some(diagnostic)) if value.is_finite() && value >= 1.0 => {
            let method =
                diagnostic.fields.iter().find(|(key, _)| key.as_ref() == "method").map_or_else(
                    || Arc::from("vanderweele_outcome_sd"),
                    |(_, method)| Arc::clone(method),
                );
            Availability::Available(TierPointEvalue { value, method })
        }
        (Some(_), Some(_), _) => Availability::Unavailable(unavailable(
            antecedent_core::reason_details::tier_diagnostics::EVALUE_EMBEDS_INTERVAL_LIMIT,
            "the E-value on this result came from the E-value refuter, which reports the smaller \
             of a point and a converted effect-interval-limit E-value as one number; it embeds a \
             converted endpoint and is not reported as a point E-value (run without the E-value \
             refuter to have the tier cell attach its point value)",
        )),
        _ => Availability::Unavailable(unavailable(
            antecedent_core::reason_details::tier_diagnostics::EVALUE_NOT_COMPUTED,
            "the tier cell attached no point E-value to this result (a non-finite effect, an \
             outcome with no usable spread, or a quantile functional, which carries no E-value)",
        )),
    }
}

/// The always-present reason no interval-limit E-value is reported.
fn interval_withheld() -> Unavailable {
    unavailable(
        antecedent_core::reason_details::tier_diagnostics::NO_EVALUE_INTERVAL_METHOD,
        "an E-value for the effect-interval limit needs that endpoint converted to a risk \
         ratio; the conversion (outcome-SD plug-in, RR ~ exp(0.91 d)) is an approximation \
         whose own uncertainty is excluded and no coverage record measures the converted \
         endpoint, so only the point E-value is reported",
    )
}

#[cfg(test)]
mod question_tests {
    use super::*;

    fn reads<'a>(adjustment: &'a [VariableId], effect: Option<f64>) -> TierReads<'a> {
        TierReads {
            lowered: None,
            execution: None,
            method: "backdoor",
            adjustment,
            effect,
            scenario_effects: None,
            rows: Some(100),
            overlap_carried: false,
            evalue: None,
            evalue_threshold: None,
            evalue_method: None,
            rules: vec!["closure"],
            scenarios: Vec::new(),
        }
    }

    #[test]
    fn the_tier_question_reads_every_value_the_reading_reads() {
        let adjustment = [VariableId::from_raw(1)];
        let base = tier_question(&reads(&adjustment, Some(0.5)));
        assert_eq!(base, tier_question(&reads(&adjustment, Some(0.5))));
        assert_ne!(base, tier_question(&reads(&adjustment, Some(0.5000001))));
        assert_ne!(base, tier_question(&reads(&adjustment, None)));
        assert_ne!(base, tier_question(&reads(&[VariableId::from_raw(2)], Some(0.5))));
        let mut other = reads(&adjustment, Some(0.5));
        other.rows = Some(101);
        assert_ne!(base, tier_question(&other));
        let mut other = reads(&adjustment, Some(0.5));
        other.rules = vec!["unknown"];
        assert_ne!(base, tier_question(&other));
        let mut other = reads(&adjustment, Some(0.5));
        other.scenarios = vec![("linear", vec![VariableId::from_raw(1)])];
        assert_ne!(base, tier_question(&other));
    }
}
