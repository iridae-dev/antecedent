//! Predictive assessment: closed-form and hand-calculated scores, calibrated and
//! miscalibrated generators, the proper-score property on exact finite laws, and
//! the refusals of the contract.
//!
//! Oracles:
//!
//! * Gaussian CRPS `sigma (z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi))`:
//!   `N(0,1)` at `0` gives `(sqrt 2 - 1) / sqrt(pi) = 0.233694977...`, at `1` gives
//!   `0.602441357...`; the expected CRPS of the true `N(0,1)` is `1/sqrt(pi)`.
//! * Bernoulli `p = 0.7`: Brier `0.09` (hit) and `0.49` (miss); log score `-ln 0.7`
//!   and `-ln 0.3`; the CRPS of a binary law equals the Brier score.
//! * Finite law `{0: 1/2, 1: 1/2}` at `0.5`: CRPS `1/4` by integrating
//!   `(F - 1{t >= y})^2` and by the energy form `1/2 - 1/4`.
//! * Sample `{0, 1, 2}` at `1.5`: energy form `5/6 - 4/9 = 7/18`; fair `5/6 - 2/3 = 1/6`.

use antecedent_core::{CausalRng, ExecutionContext};
use antecedent_kernels::standard_normal;
use antecedent_validate::predictive_assessment::{
    DependenceDeclaration, EnsembleCrpsForm, FiniteTruth, FitDeclaration, ForecastLaw, Horizon,
    LawSource, ObservationKey, Outcome, OverlapPolicy, OverlapStatus, PredictiveAssessmentError,
    PredictiveAssessmentReport, PredictiveAssessmentSpec, PredictiveTarget, PredictorLaws,
    RealizedObservations, ScoreKind, ValidationDesign, assess_predictive_laws, brier_binary,
    crps_weighted_atoms, detail, distribution_drift, energy_score_weighted, exact_expected_score,
    score_case, variance_of_mean,
};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(7)
}

/// A key standing for a ledger-mapped observation identity.
fn key(i: u64) -> ObservationKey {
    let minted = ObservationKey::from_key("predictive-assessment-test", &i.to_le_bytes());
    ObservationKey::from_bytes(*minted.as_bytes())
}

fn target(horizon: Horizon) -> PredictiveTarget {
    PredictiveTarget::new("outcome", horizon, "cohort", "mmHg")
}

fn observations(outcomes: Vec<Outcome>, horizon: Horizon) -> RealizedObservations {
    RealizedObservations {
        target: target(horizon),
        ids: (0..outcomes.len() as u64).map(key).collect(),
        outcomes,
    }
}

fn predictor(name: &str, laws: Vec<ForecastLaw>, horizon: Horizon) -> PredictorLaws {
    PredictorLaws {
        name: name.to_owned(),
        source: LawSource::Native { model: name.to_owned() },
        target: target(horizon),
        laws,
        fit: FitDeclaration::NotFitted,
    }
}

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance
}

fn refusal(
    result: Result<PredictiveAssessmentReport, PredictiveAssessmentError>,
) -> (String, String) {
    let error = result.expect_err("the request must be refused");
    (error.reason_code().to_owned(), error.detail().to_owned())
}

fn mean_score(report: &PredictiveAssessmentReport, predictor: usize, kind: ScoreKind) -> f64 {
    report.predictors[predictor]
        .scores
        .iter()
        .find(|s| s.kind == kind)
        .expect("score requested")
        .mean
}

// -- closed forms -----------------------------------------------------------------------

#[test]
fn gaussian_crps_equals_the_integral_of_the_squared_distribution_difference() {
    // Midpoint quantile atoms of N(0, 1) approximate the law; CRPS is the integral form.
    let atoms: Vec<(f64, f64)> = {
        let m = 4000_usize;
        (0..m)
            .map(|i| {
                let p = (i as f64 + 0.5) / m as f64;
                (antecedent_kernels::norm_inv(p), 1.0 / m as f64)
            })
            .collect()
    };
    let approximate = crps_weighted_atoms(&atoms, 1.0);
    assert!(close(approximate, 0.602_441_357_627_616_3, 2e-3));
}

#[test]
fn bernoulli_brier_log_and_crps_match_hand_values() {
    let law = ForecastLaw::bernoulli(0.7);
    let form = EnsembleCrpsForm::EmpiricalLaw;
    let hit = Outcome::Category(1);
    let miss = Outcome::Category(0);
    assert!(close(score_case(ScoreKind::Brier, form, &law, &hit).unwrap(), 0.09, 1e-12));
    assert!(close(score_case(ScoreKind::Brier, form, &law, &miss).unwrap(), 0.49, 1e-12));
    assert!(close(brier_binary(0.7, true), 0.09, 1e-12));
    assert!(close(
        score_case(ScoreKind::Log, form, &law, &hit).unwrap(),
        0.356_674_943_938_732_4,
        1e-12
    ));
    assert!(close(
        score_case(ScoreKind::Log, form, &law, &miss).unwrap(),
        1.203_972_804_325_936,
        1e-12
    ));
    // The CRPS of a binary law is its Brier score.
    assert!(close(score_case(ScoreKind::Crps, form, &law, &hit).unwrap(), 0.09, 1e-12));
    assert!(close(score_case(ScoreKind::Crps, form, &law, &miss).unwrap(), 0.49, 1e-12));
}

#[test]
fn finite_law_and_ensemble_crps_agree_with_the_energy_form() {
    let form = EnsembleCrpsForm::EmpiricalLaw;
    let law = ForecastLaw::FiniteReal { support: vec![0.0, 1.0], probabilities: vec![0.5, 0.5] };
    let crps = score_case(ScoreKind::Crps, form, &law, &Outcome::Real(0.5)).unwrap();
    assert!(close(crps, 0.25, 1e-12));
    // Energy form of the same law as a two-draw sample: E|X - y| - E|X - X'| / 2 = 1/2 - 1/4.
    let sample = ForecastLaw::EmpiricalSample { draws: vec![1.0, 0.0] };
    let crps_sample = score_case(ScoreKind::Crps, form, &sample, &Outcome::Real(0.5)).unwrap();
    assert!(close(crps_sample, 0.25, 1e-12));

    let ensemble = ForecastLaw::EmpiricalSample { draws: vec![2.0, 0.0, 1.0] };
    let proper = score_case(ScoreKind::Crps, form, &ensemble, &Outcome::Real(1.5)).unwrap();
    assert!(close(proper, 7.0 / 18.0, 1e-12));
    let fair = score_case(ScoreKind::Crps, EnsembleCrpsForm::Fair, &ensemble, &Outcome::Real(1.5))
        .unwrap();
    assert!(close(fair, 1.0 / 6.0, 1e-12));
}

#[test]
fn energy_score_matches_hand_values_and_reduces_to_the_crps_in_one_dimension() {
    // Atoms (0,0) and (1,0) with mass 1/2 each, y = (0,0): 1/2 * 1 - (1/2)(1/2)(1) = 1/4.
    let atoms = [0.0, 0.0, 1.0, 0.0];
    let weights = [0.5, 0.5];
    assert!(close(energy_score_weighted(&atoms, &weights, 2, &[0.0, 0.0]), 0.25, 1e-12));
    // One dimension: the energy score is the CRPS.
    let line = [0.0, 1.0];
    assert!(close(energy_score_weighted(&line, &weights, 1, &[0.5]), 0.25, 1e-12));
    // A joint sample is scored as the law it is.
    let joint = ForecastLaw::JointSample { dimension: 2, draws: atoms.to_vec() };
    let value = score_case(
        ScoreKind::Energy,
        EnsembleCrpsForm::EmpiricalLaw,
        &joint,
        &Outcome::Vector(vec![0.0, 0.0]),
    )
    .unwrap();
    assert!(close(value, 0.25, 1e-12));
}

// -- the proper-score property on exact finite laws -------------------------------------

#[test]
fn the_true_finite_law_has_the_smallest_expected_score() {
    let support = vec![-1.0, 0.0, 2.0];
    let truth_probabilities = vec![0.2, 0.5, 0.3];
    let truth =
        FiniteTruth::Real { support: support.clone(), probabilities: truth_probabilities.clone() };
    let honest = ForecastLaw::FiniteReal {
        support: support.clone(),
        probabilities: truth_probabilities.clone(),
    };
    let perturbations = [
        vec![0.3, 0.4, 0.3],
        vec![0.2, 0.4, 0.4],
        vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        vec![0.1, 0.7, 0.2],
    ];
    for kind in [ScoreKind::Log, ScoreKind::Crps] {
        let best = exact_expected_score(kind, &honest, &truth).unwrap();
        for probabilities in &perturbations {
            let other = ForecastLaw::FiniteReal {
                support: support.clone(),
                probabilities: probabilities.clone(),
            };
            let value = exact_expected_score(kind, &other, &truth).unwrap();
            assert!(value > best + 1e-6, "{kind:?}: {value} must exceed the true law's {best}");
        }
    }
    // Entropy of the true law is the log-score minimum (Gibbs): -sum p ln p.
    let entropy: f64 = truth_probabilities.iter().map(|p| -p * p.ln()).sum();
    let log_best = exact_expected_score(ScoreKind::Log, &honest, &truth).unwrap();
    assert!(close(log_best, entropy, 1e-12));
}

// -- variance under the declared dependence ---------------------------------------------

#[test]
fn the_variance_of_a_mean_difference_follows_the_declared_dependence() {
    // iid: s^2 / n = 2.5 / 5.
    let d = [1.0, 2.0, 3.0, 4.0, 5.0];
    let iid = variance_of_mean(&d, &DependenceDeclaration::Iid, None).unwrap();
    assert!(close(iid, 0.5, 1e-12));

    // Serial with lag 1 on (1, 2, 3, 4): gamma_0 = 1.25, gamma_1 = 0.3125, weight 1/2,
    // long-run 1.25 + 2 * 0.5 * 0.3125 = 1.5625, divided by n = 4.
    let serial = DependenceDeclaration::Serial { time_index: vec![0, 1, 2, 3], truncation_lag: 1 };
    let value = variance_of_mean(&[1.0, 2.0, 3.0, 4.0], &serial, None).unwrap();
    assert!(close(value, 0.390_625, 1e-12));

    // Cluster: d = (1, 3 | 2, 4), mean 5/2; centred cluster sums -1 and +1; G/(G-1) = 2;
    // 2 * (1 + 1) / 16 = 1/4.
    let cluster = DependenceDeclaration::Cluster { labels: vec![0, 0, 1, 1] };
    let value = variance_of_mean(&[1.0, 3.0, 2.0, 4.0], &cluster, Some(&[0, 0, 1, 1])).unwrap();
    assert!(close(value, 0.25, 1e-12));

    // One cluster has no cluster-robust variance.
    let error = variance_of_mean(&[1.0, 3.0], &cluster, Some(&[5, 5])).unwrap_err();
    assert_eq!(error.detail(), detail::TOO_FEW_CLUSTERS);
}

// -- calibrated and miscalibrated generators --------------------------------------------

fn gaussian_outcomes(n: usize, seed: u64) -> Vec<Outcome> {
    let mut rng = CausalRng::from_seed(seed);
    (0..n).map(|_| Outcome::Real(standard_normal(&mut rng))).collect()
}

fn gaussian_laws(n: usize, mean: f64, sd: f64) -> Vec<ForecastLaw> {
    vec![ForecastLaw::gaussian(mean, sd); n]
}

fn generator_spec(n: usize) -> PredictiveAssessmentSpec {
    let outcomes = gaussian_outcomes(n, 20_240_611);
    let mut spec = PredictiveAssessmentSpec::new(
        observations(outcomes, Horizon::Contemporaneous),
        vec![
            predictor("calibrated", gaussian_laws(n, 0.0, 1.0), Horizon::Contemporaneous),
            predictor("overconfident", gaussian_laws(n, 0.0, 0.5), Horizon::Contemporaneous),
            predictor("biased", gaussian_laws(n, 1.0, 1.0), Horizon::Contemporaneous),
        ],
        ValidationDesign::SimulationStream { stream: "standard-normal seed 20240611".into() },
        vec![ScoreKind::Log, ScoreKind::Crps],
    );
    spec.dependence = Some(DependenceDeclaration::Iid);
    spec.pit_bins = 10;
    spec.interval_levels = vec![0.5, 0.9];
    spec
}

#[test]
fn miscalibrated_generators_are_flagged_by_the_diagnostics() {
    let n = 2000;
    let report = assess_predictive_laws(&generator_spec(n), &ctx()).unwrap();
    let calibrated = report.predictors[0].diagnostics.pit.as_ref().unwrap();
    let overconfident = report.predictors[1].diagnostics.pit.as_ref().unwrap();
    let biased = report.predictors[2].diagnostics.pit.as_ref().unwrap();
    // Population KS distances are 0.161 (sd 0.5 forecast of unit-sd outcomes) and 0.383 (mean 1).
    assert!(overconfident.ks_distance > 0.10, "ks {}", overconfident.ks_distance);
    assert!(biased.ks_distance > 0.25, "ks {}", biased.ks_distance);
    assert!(overconfident.chi_square > 10.0 * calibrated.chi_square);
    // The 90% interval of an overconfident law covers about 59% of the outcomes.
    let coverage = report.predictors[1].diagnostics.coverage.as_ref().unwrap();
    assert!(coverage[1].empirical_coverage < 0.70, "coverage {}", coverage[1].empirical_coverage);
    // Sharpness is reported separately: the overconfident law is sharper and worse.
    let sharp = report.predictors[1].diagnostics.mean_predictive_sd.unwrap();
    let honest = report.predictors[0].diagnostics.mean_predictive_sd.unwrap();
    assert!(close(sharp, 0.5, 1e-12) && close(honest, 1.0, 1e-12));
    // Both miscalibrated laws score worse than the calibrated one, on both scores.
    for kind in [ScoreKind::Log, ScoreKind::Crps] {
        assert!(mean_score(&report, 0, kind) < mean_score(&report, 1, kind));
        assert!(mean_score(&report, 0, kind) < mean_score(&report, 2, kind));
    }
}

// -- the shape of the report ------------------------------------------------------------

// -- target, horizon and law-source refusals --------------------------------------------

// -- designs, dependence and folds ------------------------------------------------------

// -- overlap with the data a law was fitted on ------------------------------------------

fn overlap_spec(fit: FitDeclaration, policy: OverlapPolicy) -> PredictiveAssessmentSpec {
    let n = 6;
    let mut p = predictor("model", gaussian_laws(n, 0.0, 1.0), Horizon::Contemporaneous);
    p.fit = fit;
    let mut spec = PredictiveAssessmentSpec::new(
        observations(gaussian_outcomes(n, 4), Horizon::Contemporaneous),
        vec![p],
        ValidationDesign::HeldOutSplit,
        vec![ScoreKind::Crps],
    );
    spec.overlap_policy = policy;
    spec
}

#[test]
fn overlap_is_detected_from_row_identities_and_labelled() {
    // Fitted on rows 100..110: disjoint from the assessed rows 0..6.
    let disjoint = FitDeclaration::FittedOn((100..110).map(key).collect());
    let report =
        assess_predictive_laws(&overlap_spec(disjoint, OverlapPolicy::RequireHeldOut), &ctx())
            .unwrap();
    assert_eq!(report.predictors[0].overlap, OverlapStatus::HeldOutVerified { fitted_on: 10 });
    assert_eq!(report.predictors[0].overlap.label(), "held_out_verified");

    // Fitted on rows 4..10: rows 4 and 5 are assessed too.
    let shared = FitDeclaration::FittedOn((4..10).map(key).collect());
    let labelled =
        assess_predictive_laws(&overlap_spec(shared.clone(), OverlapPolicy::LabelOnly), &ctx())
            .unwrap();
    assert_eq!(labelled.predictors[0].overlap, OverlapStatus::InSample { shared: 2, assessed: 6 });
    let (code, slot) = refusal(assess_predictive_laws(
        &overlap_spec(shared, OverlapPolicy::RequireHeldOut),
        &ctx(),
    ));
    assert_eq!((code.as_str(), slot.as_str()), ("evidence_double_counted", detail::IN_SAMPLE));
}

// -- reliability, PIT of discrete laws, drift, replicates, invariances -------------------

#[test]
fn reliability_and_the_discrete_pit_match_hand_values() {
    // Five forecasts of 0.2 with one event: one bin holds all five, observed frequency 1/5.
    let outcomes = vec![
        Outcome::Category(1),
        Outcome::Category(0),
        Outcome::Category(0),
        Outcome::Category(0),
        Outcome::Category(0),
    ];
    let mut spec = PredictiveAssessmentSpec::new(
        observations(outcomes, Horizon::Contemporaneous),
        vec![predictor("event", vec![ForecastLaw::bernoulli(0.2); 5], Horizon::Contemporaneous)],
        ValidationDesign::HeldOutSplit,
        vec![ScoreKind::Brier, ScoreKind::Log],
    );
    spec.dependence = Some(DependenceDeclaration::Iid);
    spec.reliability_bins = 10;
    spec.pit_bins = 2;
    let report = assess_predictive_laws(&spec, &ctx()).unwrap();
    let reliability = report.predictors[0].diagnostics.reliability.as_ref().unwrap();
    let bin = &reliability.bins[2];
    assert_eq!(bin.count, 5);
    assert!(close(bin.mean_forecast, 0.2, 1e-12) && close(bin.observed_frequency, 0.2, 1e-12));
    assert!(close(reliability.weighted_gap, 0.0, 1e-12));
    // Brier: (0.8)^2 + 4 (0.2)^2 = 0.64 + 0.16 = 0.8, mean 0.16.
    assert!(close(mean_score(&report, 0, ScoreKind::Brier), 0.16, 1e-12));
    // PIT with two bins: the event outcome has interval (0.8, 1) -> bin 1; each non-event has
    // (0, 0.8) spread over both bins in proportion 0.5/0.8 and 0.3/0.8.
    let pit = report.predictors[0].diagnostics.pit.as_ref().unwrap();
    let expected_bin0 = 4.0 * 0.5 / 0.8;
    assert!(close(pit.counts[0], expected_bin0, 1e-12));
    assert!(close(pit.counts[0] + pit.counts[1], 5.0, 1e-12));
}

#[test]
fn drift_compares_the_pit_of_two_windows() {
    let same = distribution_drift(&[0.1, 0.4, 0.6, 0.9], &[0.1, 0.4, 0.6, 0.9], 4).unwrap();
    assert!(close(same.ks_distance, 0.0, 1e-12));
    assert!(close(same.population_stability_index, 0.0, 1e-12));
    assert_eq!(same.label, "diagnostic");
    assert_eq!(same.route, "distribution_drift");
    let moved = distribution_drift(&[0.1, 0.2, 0.3], &[0.7, 0.8, 0.9], 4).unwrap();
    assert!(close(moved.ks_distance, 1.0, 1e-12));
    assert!(moved.population_stability_index > 1.0);
}

// -- score intervals at large iid case counts -------------------------------------------
