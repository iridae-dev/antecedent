//! Cheap per-type invariants shared by the fuzz targets. Each holds for every `Ok` result by
//! contract, so a target can assert it on arbitrary input; a refusal (`Err`/`None`) carries no
//! invariant here and is accepted as a typed outcome. Include with
//! `#[path = "../common/invariants.rs"] mod invariants;` and call [`checked`].

use antecedent::analysis::SimultaneousBand;
use antecedent::analysis::events::PublishedCountInterval;
use antecedent::analysis::horizon_composition::HorizonCompositionInterval;
use antecedent::analysis::mechanism_composition::FirstOrderInterval;
use antecedent::analysis::sampling_assumption_union::SamplingAssumptionUnionResult;
use antecedent::counterfactual_id::CounterfactualIdEffect;
use antecedent_core::response::IdentifiedSet;
use antecedent_design::choice_evsi::StudyRank;
use antecedent_design::sequential_evaluation::RolloutEstimate;
use antecedent_estimate::ConditionalOddsRatio;
use antecedent_estimate::ancova::AncovaFit;
use antecedent_estimate::factorial_bernoulli::BernoulliFactorial2x2;
use antecedent_estimate::measurement::MeasuredEffect;
use antecedent_estimate::policy_value::{BinaryIpwPolicy, ScoreBinUplift};
use antecedent_estimate::randomized_neyman::StratifiedNeymanEffect;
use antecedent_estimate::randomized_scores::BernoulliExactTest;
use antecedent_estimate::temporal_dependent_interval::DependentInterval;
use antecedent_identify::envelope::IdentificationEnvelope;
use antecedent_io::measured_inference::MeasuredInference;
use antecedent_io_core::bridge_trial_interval::TrialBridgeConfidenceInterval;
use antecedent_io_core::compact_export::PointWithSe;
use antecedent_model::discretized_scm::DiscretizedContrast;
use antecedent_model::typed_mechanism_transport::TypedFunctionalUncertainty;
use antecedent_prob::{BetaHyperparameters, GammaHyperparameters};
use antecedent_stats::longitudinal_regime::RegimeValueSummary;
use antecedent_validate::MsmPoint;
use antecedent_validate::predictive_assessment::DistributionDrift;
use antecedent_validate::{MatchedSetBound, PredictiveCheckReport};

/// A value whose contract fixes a property every produced instance has.
pub trait Invariants {
    /// Panics when a contractual property of the value fails.
    fn check(&self);
}

/// Assert the invariants of the value of an accepted result; a refusal passes unchecked.
pub fn checked(value: impl Invariants) {
    value.check();
}

/// Assert that a score is a probability-scale loss, `[0, 1]`, when the call accepted.
pub fn checked_unit_score<E>(result: &Result<f64, E>) {
    if let Ok(score) = result {
        assert!((0.0..=1.0).contains(score), "unit-scale score {score} outside [0, 1]");
    }
}

/// Assert that a score is a number (not NaN) when the call accepted.
pub fn checked_score_is_number<E>(result: &Result<f64, E>) {
    if let Ok(score) = result {
        assert!(!score.is_nan(), "score is NaN");
    }
}

/// An interval's endpoints are ordered; NaN endpoints are not compared.
fn assert_ordered(lower: f64, upper: f64, what: &str) {
    assert!(
        lower.is_nan() || upper.is_nan() || lower <= upper,
        "{what}: lower {lower} exceeds upper {upper}"
    );
}

/// A probability: NaN is not compared, and rounding of one part in a billion is allowed.
fn assert_probability(value: f64, what: &str) {
    assert!(
        value.is_nan() || (-1e-9..=1.0 + 1e-9).contains(&value),
        "{what} {value} outside [0, 1]"
    );
}

/// A level strictly between 0 and 1; NaN is not compared.
fn assert_level(value: f64) {
    assert!(value.is_nan() || (value > 0.0 && value < 1.0), "level {value} outside (0, 1)");
}

/// Assert a digest rendered as hex: 64 hexadecimal digits.
pub fn checked_hex(hex: &str) {
    assert!(
        hex.len() == 64 && hex.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "digest hex {hex:?} is not 64 hexadecimal digits"
    );
}

/// A magnitude that must not be negative; NaN is not compared.
fn assert_non_negative(value: f64, what: &str) {
    assert!(value.is_nan() || value >= 0.0, "negative {what} {value}");
}

impl<T: Invariants, E> Invariants for Result<T, E> {
    fn check(&self) {
        if let Ok(value) = self {
            value.check();
        }
    }
}

impl<T: Invariants> Invariants for Option<T> {
    fn check(&self) {
        if let Some(value) = self {
            value.check();
        }
    }
}

impl<T: Invariants> Invariants for Vec<T> {
    fn check(&self) {
        for value in self {
            value.check();
        }
    }
}

impl Invariants for (f64, f64) {
    fn check(&self) {
        assert_ordered(self.0, self.1, "interval");
    }
}

impl Invariants for IdentifiedSet<f64> {
    fn check(&self) {
        assert_ordered(self.lower, self.upper, "identified set");
    }
}

impl Invariants for MsmPoint {
    fn check(&self) {
        assert_ordered(self.lower, self.upper, "sharp bounds");
    }
}

impl Invariants for StudyRank {
    fn check(&self) {
        assert_non_negative(self.standard_error, "standard error");
    }
}

impl Invariants for HorizonCompositionInterval {
    fn check(&self) {
        assert_ordered(self.lower, self.upper, "horizon composition interval");
        assert_non_negative(self.standard_error, "standard error");
    }
}

impl Invariants for FirstOrderInterval {
    fn check(&self) {
        assert_ordered(self.lower, self.upper, "first-order interval");
        assert_non_negative(self.standard_error, "standard error");
    }
}

impl Invariants for PublishedCountInterval {
    fn check(&self) {
        assert!(self.bounds[0] <= self.bounds[1], "count bounds {:?} are reversed", self.bounds);
    }
}

impl Invariants for BetaHyperparameters {
    fn check(&self) {
        assert!(self.alpha > 0.0 && self.beta > 0.0, "beta shapes must be positive");
    }
}

impl Invariants for GammaHyperparameters {
    fn check(&self) {
        assert!(self.shape > 0.0 && self.rate > 0.0, "gamma shape and rate must be positive");
    }
}

impl Invariants for DiscretizedContrast {
    fn check(&self) {
        assert_non_negative(self.absolute_error, "absolute error");
        assert_non_negative(self.error_bound, "error bound");
    }
}

impl Invariants for SimultaneousBand {
    fn check(&self) {
        assert_non_negative(self.critical_value, "critical value");
        for member in &self.members {
            assert_ordered(member.lower, member.upper, "band member");
        }
    }
}

impl Invariants for DistributionDrift {
    fn check(&self) {
        assert!(
            self.ks_distance.is_nan() || (0.0..=1.0 + 1e-9).contains(&self.ks_distance),
            "KS distance {} outside [0, 1]",
            self.ks_distance
        );
    }
}

impl Invariants for MeasuredInference {
    fn check(&self) {
        let report = self.report();
        let names: Vec<&str> = report.scalars.iter().map(|scalar| scalar.name.as_str()).collect();
        let declared: Vec<&str> = self.expectation().scalars.iter().map(String::as_str).collect();
        assert_eq!(names, declared, "reported scalars differ from the declared scalar names");
        assert_eq!(self.expectation(), &report.identity);
        for scalar in &report.scalars {
            assert_ordered(scalar.lower, scalar.upper, "measured scalar interval");
        }
        assert!(!self.export().is_empty(), "a measured envelope has bytes");
    }
}

impl<G> Invariants for IdentificationEnvelope<G> {
    fn check(&self) {
        assert_non_negative(self.identified_weight.0, "identified weight");
        assert_non_negative(self.unidentified_weight.0, "unidentified weight");
    }
}

impl Invariants for SamplingAssumptionUnionResult {
    fn check(&self) {
        assert_ordered(self.original_lower, self.original_upper, "original interval");
        assert_ordered(self.union_lower, self.union_upper, "union interval");
        assert_level(self.level);
    }
}

impl Invariants for PredictiveCheckReport {
    fn check(&self) {
        assert_probability(self.p_value, "p-value");
        assert_probability(self.dispersion_p_value, "dispersion p-value");
        assert_non_negative(self.predictive_sd, "predictive sd");
    }
}

impl Invariants for PointWithSe {
    fn check(&self) {
        assert_non_negative(self.model_based_se, "standard error");
    }
}

impl Invariants for DependentInterval {
    fn check(&self) {
        assert_ordered(self.lower, self.upper, "dependent interval");
        assert_level(self.level);
    }
}

impl Invariants for TrialBridgeConfidenceInterval {
    fn check(&self) {
        let [lower, upper] = self.interval.endpoints;
        assert_ordered(lower, upper, "trial bridge interval");
    }
}

impl Invariants for RolloutEstimate {
    fn check(&self) {
        assert_non_negative(self.monte_carlo_standard_error, "Monte Carlo standard error");
    }
}

impl Invariants for CounterfactualIdEffect {
    fn check(&self) {
        assert_probability(self.probability, "counterfactual probability");
        assert_probability(self.conditioning_probability, "conditioning probability");
    }
}

impl Invariants for TypedFunctionalUncertainty {
    fn check(&self) {
        assert_non_negative(self.variance, "variance");
        assert_non_negative(self.standard_error, "standard error");
        assert_non_negative(self.estimate.monte_carlo_se, "Monte Carlo standard error");
    }
}

impl Invariants for RegimeValueSummary {
    fn check(&self) {
        assert_non_negative(self.effective_sample_size, "effective sample size");
        assert_probability(self.matched_observed_fraction, "matched observed fraction");
        self.score_standard_error.iter().for_each(|se| assert_non_negative(*se, "standard error"));
    }
}

impl Invariants for MatchedSetBound {
    fn check(&self) {
        assert_probability(self.p_value, "upper p-value");
        assert_non_negative(self.variance, "variance");
    }
}

impl Invariants for AncovaFit {
    fn check(&self) {
        assert_non_negative(self.hc0_variance, "HC0 variance");
    }
}

impl Invariants for BernoulliFactorial2x2 {
    fn check(&self) {
        assert_eq!(self.cell_means.len(), self.cell_support.len());
        assert_non_negative(self.factor_a_variance_bound, "factor A variance bound");
        assert_non_negative(self.factor_b_variance_bound, "factor B variance bound");
        assert_non_negative(self.interaction_variance_bound, "interaction variance bound");
    }
}

impl Invariants for StratifiedNeymanEffect {
    fn check(&self) {
        assert_non_negative(self.variance, "variance");
        assert_probability(self.minimum_probability, "minimum probability");
    }
}

impl Invariants for BernoulliExactTest {
    fn check(&self) {
        assert_probability(self.p_value, "exact p-value");
    }
}

impl Invariants for ConditionalOddsRatio {
    fn check(&self) {
        assert_non_negative(self.odds_ratio, "odds ratio");
        assert_non_negative(self.information, "information");
    }
}

impl Invariants for MeasuredEffect {
    fn check(&self) {
        assert_eq!(self.points.len(), self.variances.len());
        for variance in &self.variances {
            assert_non_negative(*variance, "imputation variance");
        }
    }
}

impl Invariants for ScoreBinUplift {
    fn check(&self) {
        assert_non_negative(self.standard_error, "standard error");
    }
}

impl Invariants for BinaryIpwPolicy {
    fn check(&self) {
        assert_probability(self.treatment_rate, "treatment rate");
    }
}
