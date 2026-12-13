//! One vocabulary for a provider capability and a result-law operation.
//!
//! [`ExternalCapability`] is what a provider declares. [`Operation`] is what a result law
//! declares. They name one set where they name the same thing: sample, a distribution
//! function, a quantile, a log probability (the density), a mean, a covariance, a conditional
//! law and an intervention law (ADR 0049). Each of those maps to one operation and back.
//!
//! A posterior predictive, an update, a factor and a utility are capabilities and not
//! operations of a result law. A probability mass, a variance, a linear map, a marginal, an
//! independent sum, a comparison and a shortfall are operations of a native law and not
//! capabilities a provider declares. Those map to nothing, which is the other half of "at
//! most one".
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::ExternalCapability;
use antecedent_stats::result_law::Operation;

/// The result-law operation `capability` is, when the two name one operation.
#[must_use]
pub const fn operation_of(capability: ExternalCapability) -> Option<Operation> {
    match capability {
        ExternalCapability::Sample => Some(Operation::Sample),
        ExternalCapability::Cdf => Some(Operation::Cdf),
        ExternalCapability::Quantile => Some(Operation::Quantile),
        ExternalCapability::LogProbability => Some(Operation::Density),
        ExternalCapability::Mean => Some(Operation::Mean),
        ExternalCapability::Covariance => Some(Operation::Covariance),
        ExternalCapability::Conditional => Some(Operation::ConditionalLaw),
        ExternalCapability::Intervention => Some(Operation::InterventionLaw),
        ExternalCapability::PosteriorPredictive
        | ExternalCapability::Update
        | ExternalCapability::Factor
        | ExternalCapability::EvaluateUtility => None,
    }
}

/// The provider capability `operation` is, when the two name one operation.
#[must_use]
pub const fn capability_of(operation: Operation) -> Option<ExternalCapability> {
    match operation {
        Operation::Sample => Some(ExternalCapability::Sample),
        Operation::Cdf => Some(ExternalCapability::Cdf),
        Operation::Quantile => Some(ExternalCapability::Quantile),
        Operation::Density => Some(ExternalCapability::LogProbability),
        Operation::Mean => Some(ExternalCapability::Mean),
        Operation::Covariance => Some(ExternalCapability::Covariance),
        Operation::ConditionalLaw => Some(ExternalCapability::Conditional),
        Operation::InterventionLaw => Some(ExternalCapability::Intervention),
        Operation::Pmf
        | Operation::Variance
        | Operation::LinearMap
        | Operation::Marginalise
        | Operation::IndependentSum
        | Operation::ProbabilityGreater
        | Operation::ExpectedShortfall => None,
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CAPABILITIES: [ExternalCapability; 12] = [
        ExternalCapability::Sample,
        ExternalCapability::Cdf,
        ExternalCapability::Quantile,
        ExternalCapability::LogProbability,
        ExternalCapability::Mean,
        ExternalCapability::Covariance,
        ExternalCapability::Conditional,
        ExternalCapability::Intervention,
        ExternalCapability::PosteriorPredictive,
        ExternalCapability::Update,
        ExternalCapability::Factor,
        ExternalCapability::EvaluateUtility,
    ];

    const OPERATIONS: [Operation; 15] = [
        Operation::Sample,
        Operation::Cdf,
        Operation::Quantile,
        Operation::Density,
        Operation::Pmf,
        Operation::Mean,
        Operation::Variance,
        Operation::Covariance,
        Operation::LinearMap,
        Operation::Marginalise,
        Operation::IndependentSum,
        Operation::ProbabilityGreater,
        Operation::ExpectedShortfall,
        Operation::ConditionalLaw,
        Operation::InterventionLaw,
    ];

    #[test]
    fn every_capability_maps_to_at_most_one_operation_and_back() {
        let mut images = Vec::new();
        for capability in CAPABILITIES {
            let Some(operation) = operation_of(capability) else { continue };
            assert_eq!(capability_of(operation), Some(capability));
            assert!(
                !images.contains(&operation),
                "{capability:?} and another capability both map to {operation}"
            );
            images.push(operation);
        }
        for operation in OPERATIONS {
            let Some(capability) = capability_of(operation) else { continue };
            assert_eq!(operation_of(capability), Some(operation));
        }
        assert_eq!(
            images,
            vec![
                Operation::Sample,
                Operation::Cdf,
                Operation::Quantile,
                Operation::Density,
                Operation::Mean,
                Operation::Covariance,
                Operation::ConditionalLaw,
                Operation::InterventionLaw,
            ]
        );
    }
}
