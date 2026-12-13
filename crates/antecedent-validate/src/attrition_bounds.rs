//! Sharp extreme-value bounds for the ATE of an independent-unit randomized experiment.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{
    IdentifiedSet, RandomizationDesign, RandomizedEffectQuery, RandomizedEstimand,
};
use antecedent_kernels::numeric::CompensatedSum;

use crate::ValidationError;

/// Confidence interval for the entire population identified set, by Hoeffding and a union bound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttritionConfidenceInterval {
    /// Lower confidence limit.
    pub lower: f64,
    /// Upper confidence limit.
    pub upper: f64,
    /// Requested minimum coverage of both population endpoints.
    pub level: f64,
}

/// Sample estimates of the extreme-value endpoints, separately from any sampling interval.
#[derive(Clone, Debug, PartialEq)]
pub struct AttritionBounds {
    /// Plug-in estimate of the sharp population ATE identified set.
    pub identified_set: IdentifiedSet<f64>,
    /// Assignment denominators [control, treatment].
    pub arm_sizes: [usize; 2],
    /// Units whose outcomes were observed, [control, treatment].
    pub arm_observed: [usize; 2],
    /// Declared support of both potential outcomes.
    pub outcome_support: [f64; 2],
    /// Optional confidence interval for the population identified set.
    pub sampling_interval: Option<AttritionConfidenceInterval>,
}

#[derive(Default)]
struct Arm {
    assigned: usize,
    observed: usize,
    scaled_total: CompensatedSum,
}

impl Arm {
    #[allow(clippy::cast_precision_loss, reason = "an input slice cannot contain 2^53 units")]
    fn mean_bounds(&self, scaled_support: [f64; 2]) -> (f64, f64) {
        let n = self.assigned as f64;
        let total = self.scaled_total.total();
        let missing = (self.assigned - self.observed) as f64;
        let [lower, upper] = scaled_support;
        ((total + missing * lower) / n, (total + missing * upper) / n)
    }
}

/// Estimate worst-case ATE bounds with unspecified attrition in a randomized experiment.
///
/// Use one row per independently sampled unit and binary randomized assignment independent of the
/// units' potential outcomes and observation indicators. The caller declares finite support
/// `[L, U]` for both potential outcomes and provides `None` for missing outcomes. The lower
/// endpoint fills missing treated outcomes with `L` and missing controls with `U`. The upper
/// endpoint reverses these assignments. Both population endpoint completions are attainable under
/// these assumptions, which makes the set sharp.
///
/// When requested, the sampling interval expands the two estimated endpoints outwards. On the
/// rescaled [0, 1] outcome scale and conditional on assignment, Hoeffding's inequality bounds
/// each outward tail with radius `sqrt((1/n_0 + 1/n_1) * log(2/(1-level)) / 2)`. By the union bound,
/// both population endpoints are contained with probability at least `level`. This construction
/// assumes independent superpopulation units and can be conservative, especially in small arms.
///
/// # Errors
///
/// An empty arm, unequal array lengths, nonbinary assignment, invalid outcome support, an
/// observed outcome outside the declared support, or an invalid confidence level.
#[allow(clippy::cast_precision_loss, reason = "an input slice cannot contain 2^53 units")]
pub fn randomized_attrition_bounds(
    assignment: &[u8],
    outcome: &[Option<f64>],
    outcome_support: [f64; 2],
    level: Option<f64>,
) -> Result<AttritionBounds, ValidationError> {
    let [minimum, maximum] = outcome_support;
    let width = maximum - minimum;
    if !(width.is_finite() && width >= 0.0) {
        return Err(ValidationError::NotApplicable {
            message: "outcome support must be finite and ordered with finite width",
        });
    }
    if level.is_some_and(|level| !(level > 0.0 && level < 1.0)) {
        return Err(ValidationError::NotApplicable {
            message: "the confidence level must lie in (0, 1)",
        });
    }
    if assignment.len() != outcome.len() {
        return Err(ValidationError::NotApplicable {
            message: "assignment and outcome must have equal length",
        });
    }
    // Center at a representable observed value. When there is no attrition, scale only
    // by the observed spread so an extremely wide support cannot erase the point contrast.
    let support = minimum..=maximum;
    let observed = || outcome.iter().flatten().copied().filter(|v| support.contains(v));
    let anchor = observed().next().unwrap_or(minimum);
    let complete = outcome.iter().all(Option::is_some);
    let scale = if complete {
        observed().fold(0.0_f64, |spread, value| spread.max((value - anchor).abs()))
    } else {
        width
    };
    let scaled_support = if !complete && scale > 0.0 {
        [(minimum - anchor) / scale, (maximum - anchor) / scale]
    } else {
        [0.0; 2]
    };
    let mut arms = [Arm::default(), Arm::default()];
    for (&assigned, &value) in assignment.iter().zip(outcome) {
        let arm = arms.get_mut(usize::from(assigned)).ok_or(ValidationError::NotApplicable {
            message: "the randomized assignment must be 0 or 1",
        })?;
        arm.assigned += 1;
        if let Some(value) = value {
            if !support.contains(&value) {
                return Err(ValidationError::NotApplicable {
                    message: "observed outcomes must be inside the declared support",
                });
            }
            arm.observed += 1;
            if scale > 0.0 {
                arm.scaled_total.add((value - anchor) / scale);
            }
        }
    }
    let [control, treated] = &arms;
    if control.assigned == 0 || treated.assigned == 0 {
        return Err(ValidationError::NotApplicable {
            message: "both randomized arms must contain at least one unit",
        });
    }
    let (control_lower, control_upper) = control.mean_bounds(scaled_support);
    let (treated_lower, treated_upper) = treated.mean_bounds(scaled_support);
    let lower = ((treated_lower - control_upper) * scale).clamp(-width, width) + 0.0;
    let upper = ((treated_upper - control_lower) * scale).clamp(-width, width) + 0.0;
    let sampling_interval = level.map(|level| {
        let arm_scale = (control.assigned as f64).recip() + (treated.assigned as f64).recip();
        let log_tails = std::f64::consts::LN_2 - (-level).ln_1p();
        let radius = width * (arm_scale * log_tails / 2.0).sqrt();
        AttritionConfidenceInterval {
            lower: (lower - radius).max(-width) + 0.0,
            upper: (upper + radius).min(width) + 0.0,
            level,
        }
    });
    let identified_set = IdentifiedSet { lower, upper };
    Ok(AttritionBounds {
        identified_set,
        arm_sizes: [control.assigned, treated.assigned],
        arm_observed: [control.observed, treated.observed],
        outcome_support,
        sampling_interval,
    })
}

/// Sampling premise for inference beyond the realized randomized cohort.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AttritionSampling {
    /// Independently sampled units from a superpopulation.
    IndependentSuperpopulationUnits,
}

/// Apply the attrition bounds to a checked two-arm randomized intention-to-treat declaration.
///
/// The caller supplies one outcome slot per unit in the original assignment order, including
/// missing outcomes. The declared support applies to both assignment potential outcomes.
/// An optional sampling interval requires an explicit declaration of independently sampled
/// superpopulation units.
///
/// # Errors
///
/// An invalid randomized declaration, noncommon assignment probabilities, a design other
/// than unadjusted Bernoulli or complete two-arm assignment, or invalid outcomes or support.
pub fn randomized_attrition_bounds_for_query(
    query: &RandomizedEffectQuery,
    outcome: &[Option<f64>],
    outcome_support: [f64; 2],
    level: Option<f64>,
    sampling: Option<AttritionSampling>,
) -> Result<AttritionBounds, ValidationError> {
    if level.is_some() && sampling != Some(AttritionSampling::IndependentSuperpopulationUnits) {
        return Err(ValidationError::NotApplicable {
            message: "an attrition confidence interval requires explicitly declared independent superpopulation units",
        });
    }
    query.validate().map_err(|_| ValidationError::NotApplicable {
        message: "the randomized assignment, outcome units and probabilities must form a valid declaration",
    })?;
    if query.estimand != RandomizedEstimand::IntentionToTreat
        || !matches!(
            query.design,
            RandomizationDesign::Bernoulli | RandomizationDesign::Complete { .. }
        )
        || query.fixed_cuped.is_some()
        || query.received_treatment.is_some()
        || !query.ancova_covariates.is_empty()
        || query.exact_randomization_test
    {
        return Err(ValidationError::NotApplicable {
            message: "attrition bounds require an unadjusted, two-arm Bernoulli or complete randomized intention-to-treat declaration",
        });
    }
    if matches!(query.design, RandomizationDesign::Bernoulli)
        && query.assignment_probabilities.windows(2).any(|p| p[0].to_bits() != p[1].to_bits())
    {
        return Err(ValidationError::NotApplicable {
            message: "attrition bounds require a common Bernoulli assignment probability",
        });
    }
    let assignment: Vec<_> = query.realized_assignment.iter().copied().map(u8::from).collect();
    randomized_attrition_bounds(&assignment, outcome, outcome_support, level)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extreme_completions_are_sharp_and_include_all_assigned_units() {
        let assignment = [0, 0, 0, 0, 1, 1, 1, 1];
        let outcome = [Some(0.0), Some(1.0), None, None, Some(1.0), Some(1.0), Some(1.0), None];
        let bounds = randomized_attrition_bounds(&assignment, &outcome, [0.0, 1.0], None).unwrap();
        assert_eq!(bounds.identified_set, IdentifiedSet { lower: 0.0, upper: 0.75 });
        assert_eq!(bounds.arm_sizes, [4, 4]);
        assert_eq!(bounds.arm_observed, [2, 3]);
        assert!(bounds.sampling_interval.is_none());

        let wide = randomized_attrition_bounds(&assignment, &outcome, [-1.0, 2.0], None).unwrap();
        assert!(wide.identified_set.lower < bounds.identified_set.lower);
        assert!(wide.identified_set.upper > bounds.identified_set.upper);
    }

    #[test]
    fn full_observation_and_empty_response_arms_have_well_defined_endpoints() {
        let full = randomized_attrition_bounds(&[0, 1], &[Some(2.0), Some(4.0)], [2.0, 4.0], None)
            .unwrap();
        assert_eq!(full.identified_set, IdentifiedSet { lower: 2.0, upper: 2.0 });

        let none = randomized_attrition_bounds(&[0, 1], &[None, Some(4.0)], [2.0, 4.0], Some(0.95))
            .unwrap();
        assert_eq!(none.identified_set, IdentifiedSet { lower: 0.0, upper: 2.0 });
        let band = none.sampling_interval.unwrap();
        assert_eq!((band.lower, band.upper), (-2.0, 2.0));

        let all_missing =
            randomized_attrition_bounds(&[0, 1], &[None, None], [4.0, 4.0], None).unwrap();
        assert_eq!(all_missing.identified_set, IdentifiedSet { lower: 0.0, upper: 0.0 });
    }

    #[test]
    fn sampling_expansion_matches_hoeffding_bound_in_outcome_units() {
        let assignment = [vec![0; 50], vec![1; 200]].concat();
        let result = randomized_attrition_bounds(
            &assignment,
            &vec![Some(20.0); 250],
            [10.0, 30.0],
            Some(0.95),
        )
        .unwrap();
        let expected = 20.0 * (0.025 * 40.0_f64.ln() / 2.0).sqrt();
        let band = result.sampling_interval.unwrap();
        assert!((band.lower + expected).abs() < 1e-12);
        assert!((band.upper - expected).abs() < 1e-12);
        assert_eq!(result.identified_set, IdentifiedSet { lower: 0.0, upper: 0.0 });
    }

    #[test]
    fn wide_support_does_not_erase_a_completely_observed_contrast() {
        let result =
            randomized_attrition_bounds(&[0, 1], &[Some(0.0), Some(1e-80)], [-1e300, 1e300], None)
                .unwrap();
        assert_eq!(result.identified_set, IdentifiedSet { lower: 1e-80, upper: 1e-80 });
    }

    #[test]
    fn checked_assignment_alone_does_not_declare_superpopulation_sampling() {
        let units: Vec<std::sync::Arc<str>> =
            ["a", "b", "c", "d"].map(std::sync::Arc::from).to_vec();
        let query = RandomizedEffectQuery::bernoulli_itt(
            antecedent_core::VariableId::from_raw(1),
            vec![false, false, true, true],
            vec![0.5; 4],
            units.clone(),
            units,
            ("control", "treatment"),
        );
        let outcomes = [Some(0.0), None, Some(1.0), None];
        let support = [0.0, 1.0];
        assert!(
            randomized_attrition_bounds_for_query(&query, &outcomes, support, Some(0.95), None)
                .is_err()
        );
        let result = randomized_attrition_bounds_for_query(
            &query,
            &outcomes,
            support,
            Some(0.95),
            Some(AttritionSampling::IndependentSuperpopulationUnits),
        )
        .unwrap();
        assert!(result.sampling_interval.is_some());
    }

    #[test]
    fn rejects_lost_assignments_and_invalid_support() {
        assert!(randomized_attrition_bounds(&[0], &[None], [0.0, 1.0], None).is_err());
        assert!(randomized_attrition_bounds(&[0, 1], &[None], [0.0, 1.0], None).is_err());
        assert!(randomized_attrition_bounds(&[0, 2], &[None, None], [0.0, 1.0], None).is_err());
        assert!(
            randomized_attrition_bounds(&[0, 1], &[None, Some(1.1)], [0.0, 1.0], None).is_err()
        );
        assert!(
            randomized_attrition_bounds(&[0, 1], &[None, None], [0.0, 1.0], Some(1.0)).is_err()
        );
    }
}
