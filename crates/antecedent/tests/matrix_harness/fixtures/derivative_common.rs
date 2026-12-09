//! What the derivative fixtures share: the functional a query names, the published values of a
//! response result and the reading of a refuter report.
//!
//! The six derivative queries are one functional family read at one design: the point
//! derivative (identity scale), the elasticity (log-log), the semi-elasticity (log treatment),
//! the observed-weight average derivative, the Jacobian and the directional derivative. Each
//! design module builds the functional of its own variables and evaluation point.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::support::SupportQuery as Q;
use antecedent::{EstimatorId, RefuteSuite, StudyResult};
use antecedent_core::{ResponseIdentification, ResponseValue};
use antecedent_validate::RefutationReport;

use crate::matrix_harness::Case;

/// The derivative functional of a query.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Key {
    Point,
    Elasticity,
    SemiTreatment,
    Average,
    Jacobian,
    Directional,
}

impl Key {
    /// The functional a query names; the semi-elasticity is read on the log-treatment scale.
    #[must_use]
    pub fn of(query: Q) -> Option<Self> {
        Some(match query {
            Q::PointDerivative => Self::Point,
            Q::Elasticity => Self::Elasticity,
            Q::SemiElasticity => Self::SemiTreatment,
            Q::AverageDerivative => Self::Average,
            Q::ResponseJacobian => Self::Jacobian,
            Q::DirectionalDerivative => Self::Directional,
            _ => return None,
        })
    }

    /// The key of the fixture's expected values.
    #[must_use]
    pub const fn pin(self) -> &'static str {
        match self {
            Self::Point => "point",
            Self::Elasticity => "elasticity",
            Self::SemiTreatment => "semi_treatment",
            Self::Average => "average",
            Self::Jacobian => "jacobian",
            Self::Directional => "directional",
        }
    }

    /// The static response estimator the functional runs on.
    #[must_use]
    pub const fn static_estimator(self) -> EstimatorId {
        match self {
            Self::Average => EstimatorId::ResponseRieszAde,
            Self::Jacobian | Self::Directional => EstimatorId::ResponseGamDerivative,
            _ => EstimatorId::ResponseKennedyDr,
        }
    }
}

/// The estimator of a static response coordinate, or the producer gap when the recipe admits
/// another one.
///
/// # Errors
///
/// The case's estimator is not the functional's static response estimator.
pub fn require_static(case: &Case, key: Key) -> Result<(), String> {
    if case.estimator == key.static_estimator() { Ok(()) } else { Err(case.no_design()) }
}

/// The estimator of a temporal response coordinate on a fixed structure or a posterior of
/// temporal atoms: the g-computation under frequentist inference, the Bayesian response under
/// Bayesian inference.
///
/// # Errors
///
/// The case's estimator is not the one the inference mode selects.
pub fn require_temporal(case: &Case) -> Result<(), String> {
    let expected = if case.bayesian() {
        EstimatorId::TemporalResponseBayesian
    } else {
        EstimatorId::TemporalResponseGcomp
    };
    if case.estimator == expected { Ok(()) } else { Err(case.no_design()) }
}

/// The published values of a point-identified response; a graph-dependent response (lost
/// posterior mass) carries its mixture over the identified atoms in the structural response.
#[must_use]
pub fn published(result: &StudyResult, label: &str) -> Vec<f64> {
    match &result.response().expect("response payload").estimate {
        ResponseIdentification::PointIdentified(ResponseValue::Scalar(x)) => vec![*x],
        ResponseIdentification::PointIdentified(
            ResponseValue::Vector(values) | ResponseValue::Jacobian { values, .. },
        ) => values.to_vec(),
        ResponseIdentification::GraphDependent(_) => {
            match result
                .structural_response
                .as_ref()
                .and_then(|mixture| mixture.conditional_on_identified.clone())
            {
                Some(ResponseValue::Scalar(x)) => vec![x],
                Some(ResponseValue::Vector(values) | ResponseValue::Jacobian { values, .. }) => {
                    values.to_vec()
                }
                other => panic!("{label}: no conditional mixture, got {other:?}"),
            }
        }
        other => panic!("{label}: unexpected response {other:?}"),
    }
}

/// The expected values of a pin key: a scalar or an array.
#[must_use]
pub fn numbers(document: &serde_json::Value, key: &str) -> Vec<f64> {
    document[key].as_array().map_or_else(
        || vec![number(document, key)],
        |items| items.iter().map(|item| item.as_f64().unwrap()).collect(),
    )
}

/// A scalar of a pin.
#[must_use]
pub fn number(document: &serde_json::Value, key: &str) -> f64 {
    document[key].as_f64().unwrap_or_else(|| panic!("fixture lacks number `{key}`"))
}

/// The report of a refuter, when it ran.
#[must_use]
pub fn report<'a>(result: &'a StudyResult, name: &str) -> Option<&'a RefutationReport> {
    result.refutations.iter().find(|report| report.refuter.as_ref() == name)
}

/// The predictive checks of a Bayesian coordinate: the posterior predictive check passes; the
/// prior predictive check passes, or (when `lenient_prior`) fails only on dispersion, the prior
/// predictive spread exceeding the observed spread (the weakly informative default prior is
/// diffuse relative to the data). Prior sensitivity runs under the full suite when `sensitivity`.
pub fn assert_predictive_checks(
    result: &StudyResult,
    label: &str,
    suite: RefuteSuite,
    lenient_prior: bool,
    sensitivity: bool,
) {
    let posterior = report(result, "posterior_predictive")
        .unwrap_or_else(|| panic!("{label}: no posterior predictive check"));
    assert!(posterior.passed, "{label}: {:?}", posterior.failure_condition);
    let prior = report(result, "prior_predictive")
        .unwrap_or_else(|| panic!("{label}: no prior predictive check"));
    assert!(
        prior.passed
            || (lenient_prior
                && result.predictive_checks.iter().any(|check| {
                    check.kind == antecedent_validate::PredictiveCheckKind::Prior
                        && check.dispersion_tails[0] <= check.dispersion_tails[1]
                })),
        "{label}: {:?}",
        prior.failure_condition
    );
    if sensitivity {
        assert_eq!(
            report(result, "prior_sensitivity").is_some(),
            suite == RefuteSuite::Full,
            "{label}"
        );
    }
}

/// The support report passes, and the finite-difference report is present exactly when
/// `has_difference`, passes and lies within `band` (relative) of `truth`.
pub fn assert_support_and_difference(
    result: &StudyResult,
    label: &str,
    has_difference: bool,
    truth: f64,
    band: f64,
) {
    assert!(report(result, "derivative.support").is_some_and(|r| r.passed), "{label}");
    let difference = report(result, "derivative.finite_difference");
    assert_eq!(difference.is_some(), has_difference, "{label}");
    if let Some(difference) = difference {
        assert!(difference.passed, "{label}: {:?}", difference.failure_condition);
        assert!(
            (difference.refuted_ate - truth).abs() <= band * truth.abs(),
            "{label}: finite difference {} vs fixture {truth}",
            difference.refuted_ate
        );
    }
}
