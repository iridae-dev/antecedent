//! Sealer of the estimator families that execute from the shared route executors.
//!
//! A study the route-cell sealers decline (a double-machine-learning or doubly
//! robust learner, matching, a causal forest, the temporal and design estimators
//! whose configuration a cell sealer does not admit, and the rest) is sealed here to
//! the lowered program of its plan, by the estimator it resolves to. Each estimator
//! declares whether this sealer serves it, and why (`FamilySealing`, beside the
//! estimator's id data): no specialised sealer names it, or its specialised sealer
//! declines some shapes. The retained-route gate checks that every estimator declared
//! specialised is served by a specialised sealer, so an estimator added without a sealer
//! cannot prepare.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{SealContext, SealOutcome};
use crate::analysis::execute::CheckedRouteOperation;
use crate::analysis::prepared::PreparedExecution;
use crate::error::CausalError;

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
        Some(id) => id.family_sealing().family_admits() || analysis.graph_posterior.is_some(),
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
    use crate::strategy_table::EstimatorId;

    /// Every estimator the family sealer admits states why.
    #[test]
    fn every_admitted_estimator_states_a_reason() {
        for id in EstimatorId::ALL {
            let sealing = id.family_sealing();
            assert_eq!(sealing.family_admits(), sealing.reason().is_some(), "{id:?}");
            if let Some(reason) = sealing.reason() {
                assert!(!reason.trim().is_empty(), "{id:?} needs a reason");
            }
        }
    }

    /// The declared property admits exactly the estimators the deleted family table listed.
    #[test]
    fn the_declared_sealing_admits_the_listed_family_estimators() {
        let listed = [
            EstimatorId::Aipw,
            EstimatorId::BayesianBasisGcomp,
            EstimatorId::BayesianConditional,
            EstimatorId::BayesianGcomp,
            EstimatorId::BayesianIvBounds,
            EstimatorId::BayesianIvJointLinear,
            EstimatorId::BayesianRdLocalLinear,
            EstimatorId::BayesianRobustAte,
            EstimatorId::BayesianTemporalGcomp,
            EstimatorId::BayesianTemporalGlmLinkContrast,
            EstimatorId::BayesianTemporalLaggedInstrument,
            EstimatorId::BayesianTemporalMediation,
            EstimatorId::BayesianTemporalWhiteInnovation,
            EstimatorId::CausalForest,
            EstimatorId::CellAipw,
            EstimatorId::ConditionalLinearAdjustment,
            EstimatorId::DistanceMatching,
            EstimatorId::Dml,
            EstimatorId::DrLearner,
            EstimatorId::FrontDoorFunctional,
            EstimatorId::FrontDoorTwoStage,
            EstimatorId::FunctionalDistribution,
            EstimatorId::FunctionalEffect,
            EstimatorId::GcmFit,
            EstimatorId::GlmAdjustment,
            EstimatorId::InterferenceBayesianGaussian,
            EstimatorId::InterferenceClusterBayesianBootstrap,
            EstimatorId::InterferenceClusterNeyman,
            EstimatorId::InterferenceHtHajek,
            EstimatorId::InterferenceObservationalIpw,
            EstimatorId::InterferenceSaturationExact,
            EstimatorId::Iv2Sls,
            EstimatorId::IvBoundsSharp,
            EstimatorId::IvWald,
            EstimatorId::LinearAdjustmentAte,
            EstimatorId::PropensityMatching,
            EstimatorId::PropensityStratification,
            EstimatorId::PropensityWeighting,
            EstimatorId::RandomizedQuantile,
            EstimatorId::RdSharp,
            EstimatorId::ResponseBayesian,
            EstimatorId::ResponseGamDerivative,
            EstimatorId::ResponseInterventionGcomp,
            EstimatorId::ResponseKennedyDr,
            EstimatorId::ResponseRieszAde,
            EstimatorId::StaticMediationLinear,
            EstimatorId::TemporalGlmLinkContrast,
            EstimatorId::TemporalLaggedInstrument,
            EstimatorId::TemporalLinearAdjustment,
            EstimatorId::TemporalMediation,
            EstimatorId::TemporalResponseBayesian,
            EstimatorId::TemporalResponseGcomp,
            EstimatorId::TemporalSequentialGcomp,
            EstimatorId::TransportTrialBayesianBootstrap,
            EstimatorId::TransportTrialIpw,
        ];
        let declared: Vec<EstimatorId> = EstimatorId::ALL
            .iter()
            .copied()
            .filter(|id| id.family_sealing().family_admits())
            .collect();
        for id in EstimatorId::ALL {
            assert_eq!(declared.contains(id), listed.contains(id), "{id:?}");
        }
    }
}
