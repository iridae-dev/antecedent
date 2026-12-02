//! Sealer of the estimator families that execute from the shared route executors.
//!
//! A study the route-cell sealers decline (a double-machine-learning or doubly
//! robust learner, matching, a causal forest, the temporal and design estimators
//! whose configuration a cell sealer does not admit, and the rest) is sealed here to
//! the lowered program of its plan, by the estimator it resolves to. The table lists
//! the estimators no specialised sealer serves and those whose specialised sealer
//! declines some shapes (marked in the list); the retained-route gate checks that every
//! other `EstimatorId` is served by a specialised sealer, so an estimator added without a
//! sealer cannot prepare.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{SealContext, SealOutcome};
use crate::analysis::execute::CheckedRouteOperation;
use crate::analysis::prepared::PreparedExecution;
use crate::error::CausalError;
use crate::strategy_table::EstimatorId;

/// An estimator the family sealer admits, with the reason no cell sealer does.
#[allow(
    dead_code,
    reason = "the retained-route gate and the table test read the fields the sealer does not"
)]
struct FamilyEstimator {
    id: EstimatorId,
    /// A specialised sealer also names this estimator and declines the shapes the reason
    /// lists, which fall to the family sealer.
    served_for_other_shapes: bool,
    reason: &'static str,
}

const LEARNER_OR_MATCHING: &str = "a learner or matching estimator no cell sealer names: the adjustment sealers admit only the checked linear, GLM, propensity and AIPW estimators, and this one runs from the shared static executor";
const NO_CELL_SEALER: &str = "no cell sealer names this estimator; it runs from the shared static executor under the lowered program of its plan";
const SPECIALIST_BY_SHAPE: &str = "the specialist sealer admits these by study shape and the Bayesian prior, not by estimator id; the id is not named in any sealer";
const NO_TEMPORAL_SEALER: &str = "no temporal sealer names this estimator: the temporal sealers admit the pulse and sustained DAG configurations they check, and this one runs from the shared temporal executor";
const TRANSPORT_DECLINED: &str = "the transport sealer admits an explicit or accepted Dag or Admg transport study with a retained sID proof, the supplied trial columns and no graph posterior; a transport study over a graph posterior runs from the shared posterior executor under the lowered program of its plan";
const INTERFERENCE_DECLINED: &str = "the interference sealer admits an explicit or accepted Dag interference study over a fixed network with no graph posterior, tiers or custom validators; an interference study over a graph posterior runs from the shared posterior executor under the lowered program of its plan";

/// Every estimator this sealer admits: the residual no specialised sealer serves, and the
/// estimators a specialised sealer admits only for some shapes. The retained-route gate
/// reads this table: every other `EstimatorId` must be served by a specialised sealer.
const FAMILY_ESTIMATORS: &[FamilyEstimator] = &[
    FamilyEstimator {
        id: EstimatorId::PropensityStratification,
        served_for_other_shapes: false,
        reason: LEARNER_OR_MATCHING,
    },
    FamilyEstimator {
        id: EstimatorId::DistanceMatching,
        served_for_other_shapes: false,
        reason: LEARNER_OR_MATCHING,
    },
    FamilyEstimator {
        id: EstimatorId::FrontDoorFunctional,
        served_for_other_shapes: false,
        reason: NO_CELL_SEALER,
    },
    FamilyEstimator {
        id: EstimatorId::RandomizedQuantile,
        served_for_other_shapes: true,
        reason: "the randomized-effect sealer admits a randomized-trial study (structure source RandomizedTrial) with no graph posterior, tiered background or split; the quantile contrast on a declared or accepted DAG, Frequentist or Bayesian, is no randomized-trial study and falls here, running from the shared static executor under the lowered program of its plan",
    },
    FamilyEstimator {
        id: EstimatorId::BayesianIvJointLinear,
        served_for_other_shapes: false,
        reason: SPECIALIST_BY_SHAPE,
    },
    FamilyEstimator {
        id: EstimatorId::BayesianRdLocalLinear,
        served_for_other_shapes: false,
        reason: SPECIALIST_BY_SHAPE,
    },
    FamilyEstimator {
        id: EstimatorId::TemporalLinearAdjustment,
        served_for_other_shapes: false,
        reason: NO_TEMPORAL_SEALER,
    },
    FamilyEstimator {
        id: EstimatorId::BayesianTemporalGcomp,
        served_for_other_shapes: false,
        reason: NO_TEMPORAL_SEALER,
    },
    FamilyEstimator {
        id: EstimatorId::BayesianTemporalWhiteInnovation,
        served_for_other_shapes: false,
        reason: NO_TEMPORAL_SEALER,
    },
    FamilyEstimator {
        id: EstimatorId::TemporalGlmLinkContrast,
        served_for_other_shapes: false,
        reason: NO_TEMPORAL_SEALER,
    },
    FamilyEstimator {
        id: EstimatorId::BayesianTemporalGlmLinkContrast,
        served_for_other_shapes: false,
        reason: NO_TEMPORAL_SEALER,
    },
    FamilyEstimator {
        id: EstimatorId::TemporalLaggedInstrument,
        served_for_other_shapes: false,
        reason: NO_TEMPORAL_SEALER,
    },
    FamilyEstimator {
        id: EstimatorId::BayesianTemporalLaggedInstrument,
        served_for_other_shapes: false,
        reason: NO_TEMPORAL_SEALER,
    },
    FamilyEstimator {
        id: EstimatorId::TemporalSequentialGcomp,
        served_for_other_shapes: false,
        reason: NO_TEMPORAL_SEALER,
    },
    FamilyEstimator {
        id: EstimatorId::FunctionalDistribution,
        served_for_other_shapes: false,
        reason: NO_CELL_SEALER,
    },
    FamilyEstimator {
        id: EstimatorId::StaticMediationLinear,
        served_for_other_shapes: false,
        reason: NO_CELL_SEALER,
    },
    FamilyEstimator {
        id: EstimatorId::TemporalMediation,
        served_for_other_shapes: false,
        reason: NO_TEMPORAL_SEALER,
    },
    FamilyEstimator {
        id: EstimatorId::TemporalResponseBayesian,
        served_for_other_shapes: false,
        reason: NO_TEMPORAL_SEALER,
    },
    FamilyEstimator {
        id: EstimatorId::BayesianTemporalMediation,
        served_for_other_shapes: false,
        reason: NO_TEMPORAL_SEALER,
    },
    FamilyEstimator {
        id: EstimatorId::ResponseRieszAde,
        served_for_other_shapes: false,
        reason: NO_CELL_SEALER,
    },
    FamilyEstimator {
        id: EstimatorId::ResponseGamDerivative,
        served_for_other_shapes: false,
        reason: NO_CELL_SEALER,
    },
    FamilyEstimator {
        id: EstimatorId::TemporalResponseGcomp,
        served_for_other_shapes: false,
        reason: NO_TEMPORAL_SEALER,
    },
    FamilyEstimator {
        id: EstimatorId::Dml,
        served_for_other_shapes: false,
        reason: LEARNER_OR_MATCHING,
    },
    FamilyEstimator {
        id: EstimatorId::DrLearner,
        served_for_other_shapes: false,
        reason: LEARNER_OR_MATCHING,
    },
    FamilyEstimator {
        id: EstimatorId::CausalForest,
        served_for_other_shapes: false,
        reason: LEARNER_OR_MATCHING,
    },
    FamilyEstimator {
        id: EstimatorId::IvBoundsSharp,
        served_for_other_shapes: false,
        reason: NO_CELL_SEALER,
    },
    FamilyEstimator {
        id: EstimatorId::BayesianIvBounds,
        served_for_other_shapes: false,
        reason: NO_CELL_SEALER,
    },
    FamilyEstimator {
        id: EstimatorId::Aipw,
        served_for_other_shapes: true,
        reason: "the AIPW sealer admits a mean ATE on a DAG, or on a co-determined tiered ADMG, with a Mean functional over all observed units, distinct numeric arms, no spec excluding undeclared levels, Frequentist inference and an overlap policy requiring diagnostics; a Bayesian study, a CPDAG, PAG or mixed cell, another target population or functional, and a trimmed-overlap fit fall here",
    },
    FamilyEstimator {
        id: EstimatorId::CellAipw,
        served_for_other_shapes: true,
        reason: "the cell-AIPW sealer admits a Frequentist DAG response or co-determined joint cell with no custom validators, no shared batch design and no continuous cell; a Bayesian study, a study with custom validators, a shared batch design or a continuous cell, and a non-explicit, non-accepted structure fall here",
    },
    FamilyEstimator {
        id: EstimatorId::ConditionalLinearAdjustment,
        served_for_other_shapes: true,
        reason: "the conditional sealer admits a Frequentist conditional effect with exactly one effect modifier, no custom validators, explicit or accepted structure, a None, Cheap or Full refuter suite and its class proof; a multi-modifier query, custom validators, another refuter suite and a cell whose class proof is missing fall here",
    },
    FamilyEstimator {
        id: EstimatorId::LinearAdjustmentAte,
        served_for_other_shapes: true,
        reason: "the linear sealer admits a Frequentist DAG ATE with an identification cache and a retainable plain linear query (compiled_linear::can_retain); a CPDAG, PAG or mixed cell, a tiered or graph-posterior study, a query the compiled linear product cannot retain and a Bayesian study fall here",
    },
    FamilyEstimator {
        id: EstimatorId::RdSharp,
        served_for_other_shapes: true,
        reason: "the sharp-RD sealer admits a Frequentist DAG ATE with an RD configuration, no custom validators, explicit or accepted structure and a None, Cheap, PlaceboAndRcc or Full suite; a study without the configuration, with custom validators or tiers and any Bayesian study fall here",
    },
    FamilyEstimator {
        id: EstimatorId::BayesianConditional,
        served_for_other_shapes: true,
        reason: "the Bayesian conditional sealer admits a Bayesian DAG conditional effect with an identification cache, no custom validators, explicit or accepted structure and a None, Cheap or Full suite; a CPDAG, PAG or mixed conditional cell, custom validators and tiered studies fall here",
    },
    FamilyEstimator {
        id: EstimatorId::BayesianGcomp,
        served_for_other_shapes: true,
        reason: "the Bayesian g-computation sealer admits a Bayesian DAG ATE with an identification cache, a Mean functional and an all, treated or untreated population; another functional or population, and a cell that is not a DAG ATE, fall here",
    },
    FamilyEstimator {
        id: EstimatorId::ResponseKennedyDr,
        served_for_other_shapes: true,
        reason: "the static DAG response sealer admits this estimator only for a Frequentist mean curve with no refuter suite, no custom validators, a complete observation, an all-observed Mean query and a DAG; an intervention response, a refuter suite, custom validators, tiers and a CPDAG or PAG response cell fall here",
    },
    FamilyEstimator {
        id: EstimatorId::BayesianBasisGcomp,
        served_for_other_shapes: true,
        reason: "the Bayesian basis sealer admits a Bayesian explicit-DAG ATE with no refuter suite, no custom validators, no tiers and no graph posterior; an accepted structure, a refuter suite, custom validators and any Frequentist study fall here",
    },
    FamilyEstimator {
        id: EstimatorId::BayesianRobustAte,
        served_for_other_shapes: true,
        reason: "the Bayesian robust-ATE sealer admits a Bayesian explicit-DAG ATE with no refuter suite, no custom validators, no tiers and no graph posterior; an accepted structure, a refuter suite and custom validators fall here",
    },
    FamilyEstimator {
        id: EstimatorId::FrontDoorTwoStage,
        served_for_other_shapes: true,
        reason: "the front-door sealer admits a Frequentist DAG ATE with a Mean functional over all observed units; another target population or functional, a Bayesian study and a non-DAG cell fall here",
    },
    FamilyEstimator {
        id: EstimatorId::FunctionalEffect,
        served_for_other_shapes: true,
        reason: "the functional-effect sealer admits a Mean ATE or conditional effect over all observed units on a mixed ADMG whose estimand is general-ID with no graph posterior and no tiers; another functional or population, a DAG cell and a study whose estimand is not general-ID fall here",
    },
    FamilyEstimator {
        id: EstimatorId::GlmAdjustment,
        served_for_other_shapes: true,
        reason: "the GLM sealer admits a Frequentist DAG ATE with a Mean functional, a treatment-only intervention, no custom validators, no tiers and explicit or accepted structure; another functional, a non-treatment intervention, custom validators and a Bayesian study fall here",
    },
    FamilyEstimator {
        id: EstimatorId::Iv2Sls,
        served_for_other_shapes: true,
        reason: "the IV sealer admits two-stage least squares only for a Frequentist DAG ATE whose instrument is a binary 0/1 column matching the checked Wald functional; a continuous or multi-valued instrument (the preparation refuses it as unsupported) and a Bayesian study fall here",
    },
    FamilyEstimator {
        id: EstimatorId::IvWald,
        served_for_other_shapes: true,
        reason: "the IV sealer admits Wald only for a Frequentist DAG ATE; a Bayesian study and a non-DAG cell fall here",
    },
    FamilyEstimator {
        id: EstimatorId::PropensityMatching,
        served_for_other_shapes: true,
        reason: "the propensity sealer admits a Frequentist DAG ATE with a Mean functional, no custom validators, no tiers, explicit or accepted structure, a None, Cheap, PlaceboAndRcc or Full suite and no spec excluding undeclared levels; the others fall here",
    },
    FamilyEstimator {
        id: EstimatorId::PropensityWeighting,
        served_for_other_shapes: true,
        reason: "the propensity sealer admits a Frequentist DAG ATE with a Mean functional, no custom validators, no tiers, explicit or accepted structure, a None, Cheap, PlaceboAndRcc or Full suite and no spec excluding undeclared levels; a declared level exclusion, another refuter suite, custom validators, a tiered study, another functional and a Bayesian study fall here",
    },
    FamilyEstimator {
        id: EstimatorId::ResponseBayesian,
        served_for_other_shapes: true,
        reason: "the static DAG response sealer admits this estimator for a Bayesian complete-observation all-observed Mean query with no custom validators and, for a mean curve, no refuter suite; an intervention response under another suite, tiers, a temporal query and a CPDAG or PAG response cell fall here",
    },
    FamilyEstimator {
        id: EstimatorId::ResponseInterventionGcomp,
        served_for_other_shapes: true,
        reason: "the static DAG response sealer admits this estimator only for a Frequentist intervention response with a complete observation, an all-observed Mean query and no custom validators; a mean curve, tiers and a CPDAG or PAG response cell fall here",
    },
    FamilyEstimator {
        id: EstimatorId::GcmFit,
        served_for_other_shapes: true,
        reason: "the counterfactual, attribution and simulation sealers admit a supplied or accepted DAG; a counterfactual on a CPDAG runs the per-unit route on every DAG completion from the shared static executor, under the lowered program of its plan",
    },
    FamilyEstimator {
        id: EstimatorId::TransportTrialIpw,
        served_for_other_shapes: true,
        reason: TRANSPORT_DECLINED,
    },
    FamilyEstimator {
        id: EstimatorId::TransportTrialBayesianBootstrap,
        served_for_other_shapes: true,
        reason: TRANSPORT_DECLINED,
    },
    FamilyEstimator {
        id: EstimatorId::InterferenceHtHajek,
        served_for_other_shapes: true,
        reason: INTERFERENCE_DECLINED,
    },
    FamilyEstimator {
        id: EstimatorId::InterferenceClusterNeyman,
        served_for_other_shapes: true,
        reason: INTERFERENCE_DECLINED,
    },
    FamilyEstimator {
        id: EstimatorId::InterferenceSaturationExact,
        served_for_other_shapes: true,
        reason: INTERFERENCE_DECLINED,
    },
    FamilyEstimator {
        id: EstimatorId::InterferenceObservationalIpw,
        served_for_other_shapes: true,
        reason: INTERFERENCE_DECLINED,
    },
    FamilyEstimator {
        id: EstimatorId::InterferenceBayesianGaussian,
        served_for_other_shapes: true,
        reason: INTERFERENCE_DECLINED,
    },
    FamilyEstimator {
        id: EstimatorId::InterferenceClusterBayesianBootstrap,
        served_for_other_shapes: true,
        reason: INTERFERENCE_DECLINED,
    },
];

/// Seal a study no route-cell sealer admits, by the estimator it resolves to; a study naming none runs its route's
/// default estimator, which a compiled cell always has.
pub(super) fn estimator_route(cx: &SealContext<'_>) -> SealOutcome {
    let SealContext { source, analysis, binding, .. } = *cx;
    // Only a study no route-cell sealer admits: the table's last two entries are the
    // program-only sealers, this one and the fresh run.
    let specialised = &super::SEALERS[..super::SEALERS.len() - 2];
    for sealer in specialised {
        if (sealer.seal)(cx)?.is_some() {
            return Ok(None);
        }
    }
    let estimator = source
        .declared
        .estimator
        .or_else(|| source.declared.estimator_spec.as_deref().map(crate::EstimatorSpec::id))
        .or_else(|| binding.estimator.named());
    // A graph posterior no specialised sealer claims is answered atom by atom by the compiled
    // route of its cell, whichever estimator its atoms' explicit cells name.
    let admitted = match estimator {
        Some(id) => {
            FAMILY_ESTIMATORS.iter().any(|row| row.id == id) || analysis.graph_posterior.is_some()
        }
        None => cx.route.is_some() || analysis.graph_posterior.is_some(),
    };
    if !admitted {
        return Ok(None);
    }
    estimator_route_operation(cx).map(Some)
}

/// The sealed operation of a study that runs its plan's lowered program through the shared
/// route executors. The only place an estimator-route operation is built: the sealer above
/// and the deferred sealing of a declaration-only operation both come here.
pub(super) fn estimator_route_operation(
    cx: &SealContext<'_>,
) -> Result<PreparedExecution, CausalError> {
    let operation = CheckedRouteOperation::lowered(cx.analysis, cx.plan)?;
    Ok(PreparedExecution::EstimatorRoute(operation))
}

/// A fresh run (`Study::execute`, one-shot `run`) holds no prepared handle, so no
/// preparation seals it; its operation is built where the run dispatches.
#[allow(
    clippy::unnecessary_wraps,
    reason = "every sealer shares the table's fallible `SealOutcome` signature"
)]
pub(super) fn fresh_run(_cx: &SealContext<'_>) -> SealOutcome {
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::FAMILY_ESTIMATORS;
    use std::collections::BTreeSet;

    /// One row per estimator id, each with a reason.
    #[test]
    fn the_family_table_lists_each_estimator_once_with_a_reason() {
        let ids: BTreeSet<String> =
            FAMILY_ESTIMATORS.iter().map(|row| format!("{:?}", row.id)).collect();
        assert_eq!(ids.len(), FAMILY_ESTIMATORS.len(), "an estimator is listed twice");
        for row in FAMILY_ESTIMATORS {
            assert!(!row.reason.trim().is_empty(), "{:?} needs a reason", row.id);
        }
    }
}
