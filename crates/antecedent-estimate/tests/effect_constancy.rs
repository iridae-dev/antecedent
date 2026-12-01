//! `EffectConstancy`: hand-computed heterogeneity statistics and p-values against closed-form
//! chi-square survival functions (df 1: `erfc(sqrt(x / 2))`, df 2: `exp(-x / 2)`), Holm values
//! checked by hand, refusals, and permutation invariance. Calibration (null Type I error and
//! power) is deliberately NOT measured here.

use antecedent_estimate::EstimationError;
use antecedent_estimate::effect_constancy::{
    ConstancyConclusion, ContrastFamily,
    EffectEstimandIdentity, PartitionDependence, PartitionEstimate,
    PartitionSupport, test_effect_constancy,
};

#[path = "common/checks.rs"]
mod checks;

fn estimand() -> EffectEstimandIdentity {
    EffectEstimandIdentity {
        estimand: "ate_difference".into(),
        units: "outcome_units".into(),
        regime: "treat_vs_control".into(),
        population: "all_observed_h2".into(),
    }
}

fn part(label: &str, effect: f64, se: f64) -> PartitionEstimate {
    PartitionEstimate {
        label: label.into(),
        coordinate: format!("period:{label}"),
        support: PartitionSupport::Supported,
        estimand: estimand(),
        effect,
        standard_error: se,
    }
}

fn close(actual: f64, expected: f64, what: &str) {
    checks::close_abs_1e9(actual, expected, what);
}

fn run_independent(
    parts: &[PartitionEstimate],
) -> Result<antecedent_estimate::effect_constancy::EffectConstancyResult, EstimationError> {
    test_effect_constancy(parts, &PartitionDependence::Independent, &ContrastFamily::AllPairs, 0.05)
}

#[test]
fn constancy_oracle_one_versus_two_has_statistic_two() {
    // Q = (2 - 1)^2 / (1/4 + 1/4) = 2; df 1: sf = erfc(sqrt(1)) = erfc(1).
    let result = run_independent(&[part("p1", 1.0, 0.5), part("p2", 2.0, 0.5)]).unwrap();
    close(result.test.statistic, 2.0, "Q");
    close(result.test.p_value, 0.157_299_207_050_285_13, "p = erfc(1)");
    assert_eq!(result.conclusion, ConstancyConclusion::NotRejected);
    close(result.pooled_effect.unwrap(), 1.5, "pooled");
    assert_eq!(result.contrasts.len(), 1);
    // Single contrast: z = (1 - 2) / sqrt(1/2) = -sqrt(2), p = erfc(1), Holm m = 1 leaves it.
    close(result.contrasts[0].p_value, 0.157_299_207_050_285_13, "contrast p");
    close(result.contrasts[0].p_holm, 0.157_299_207_050_285_13, "contrast holm");
    close(result.contrasts[0].difference, -1.0, "difference");
}

