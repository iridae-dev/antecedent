//! Noisy-choice estimates of preference parameters: recovery of a known consistency and rates
//! from simulated logit choices, a hand-derived one-column fit, learnability and the measure,
//! clustered and model covariance, per-decider outcomes, determinism, records whose unavailable
//! options leave fewer than two alternatives, stated comparisons kept apart from recorded
//! choices, and every refusal.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_design::choice_record::{
    BeliefSource, ChoiceOption, ChoiceRecord, ChoiceRecordSet, OptionBelief,
    Pooling,
};
use antecedent_design::preference_choice_model::{
    ASSUMPTION_LOGIT_CHOICE, ChoiceModelEstimate, ChoiceModelOptions,
    ChoiceModelResult, CovarianceKind, estimate_choice_model,
};
use antecedent_design::preference_decision::MeasureOrigin;
use antecedent_design::preference_model::{
    Attribute, PreferenceExpr as E, PreferenceParameter, PreferenceSet, ValueModel,
};
use antecedent_io_core::distribution_artifact::DistributionCalibration;

/// Small fixed-seed xorshift64* generator for simulating choices.
struct Xorshift(u64);

impl Xorshift {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in the open interval `(0, 1)`.
    #[allow(clippy::cast_precision_loss, reason = "53-bit integers are exact in f64")]
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / 9_007_199_254_740_992.0
    }

    fn gumbel(&mut self) -> f64 {
        -(-self.uniform().ln()).ln()
    }
}

#[allow(clippy::cast_precision_loss, reason = "test counts are far below 2^53")]
fn as_f64(n: usize) -> f64 {
    n as f64
}

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance * a.abs().max(b.abs()).max(1.0)
}

fn attribute(id: &str, units: &str) -> Attribute {
    Attribute { id: id.to_owned(), units: units.to_owned() }
}

fn parameter(id: &str, lower: f64, upper: f64) -> PreferenceParameter {
    PreferenceParameter {
        id: id.to_owned(),
        units: "utility/unit".to_owned(),
        lower,
        upper,
        assumption_id: format!("declared_{id}"),
    }
}

#[allow(clippy::unnecessary_box_returns, reason = "expression variants hold boxed operands")]
fn b(e: E) -> Box<E> {
    Box::new(e)
}

fn mul(a: E, c: E) -> E {
    E::Mul(b(a), b(c))
}

fn add(a: E, c: E) -> E {
    E::Add(b(a), b(c))
}

fn model(attributes: Vec<Attribute>, parameters: Vec<PreferenceParameter>, value: E) -> ValueModel {
    ValueModel {
        attributes,
        preferences: PreferenceSet::new(parameters, Vec::new()),
        value,
        utility_units: "usd".to_owned(),
    }
}

/// `per_benefit * benefit - cost`: the cost carries the unit of account.
fn one_rate_model(lower: f64, upper: f64) -> ValueModel {
    model(
        vec![attribute("benefit", "events"), attribute("cost", "usd")],
        vec![parameter("per_benefit", lower, upper)],
        E::Sub(b(mul(E::Parameter(0), E::Attribute(0))), b(E::Attribute(1))),
    )
}

/// `per_benefit * benefit + per_harm * harm - cost`.
fn two_rate_model() -> ValueModel {
    model(
        three_attributes(),
        vec![parameter("per_benefit", 0.0, 50.0), parameter("per_harm", -50.0, 0.0)],
        E::Sub(
            b(add(mul(E::Parameter(0), E::Attribute(0)), mul(E::Parameter(1), E::Attribute(1)))),
            b(E::Attribute(2)),
        ),
    )
}

fn three_attributes() -> Vec<Attribute> {
    vec![attribute("benefit", "events"), attribute("harm", "events"), attribute("cost", "usd")]
}

fn record(id: String, decider: String, options: Vec<Vec<f64>>, chosen: usize) -> ChoiceRecord {
    ChoiceRecord {
        observation_rows: vec![format!("row-{id}")],
        options: options
            .into_iter()
            .enumerate()
            .map(|(i, means)| ChoiceOption {
                id: format!("o{i}"),
                belief: OptionBelief::Means(means),
            })
            .collect(),
        chosen: format!("o{chosen}"),
        belief_source: BeliefSource::RecordedForecast { source_id: format!("forecast-{id}") },
        id,
        decider,
    }
}

fn record_set(model: &ValueModel, records: Vec<ChoiceRecord>, pooling: Pooling) -> ChoiceRecordSet {
    ChoiceRecordSet {
        attributes: model.attributes.clone(),
        population: "clinic patients".to_owned(),
        records,
        pooling,
    }
}

fn pooled() -> Pooling {
    Pooling::Pooled { assumption_id: "assumption.shared_preferences".to_owned() }
}

/// How simulated options are drawn and valued.
struct Simulation<'a> {
    /// Attribute `k` of each option is uniform on `(0, scales[k])`.
    scales: &'a [f64],
    /// The true value of an option from its attributes.
    value: &'a dyn Fn(&[f64]) -> f64,
    /// True choice consistency.
    lambda: f64,
    /// Options per record.
    n_options: usize,
    /// Attributes that take one common value across the options of a record.
    shared: &'a [usize],
}

/// Records whose choices follow the logit model: the chosen option maximises
/// `lambda * V + Gumbel noise`.
fn simulate(
    simulation: &Simulation<'_>,
    rng: &mut Xorshift,
    n: usize,
    prefix: &str,
    decider: &dyn Fn(usize) -> String,
) -> Vec<ChoiceRecord> {
    (0..n)
        .map(|r| {
            let common: Vec<f64> = simulation.scales.iter().map(|s| s * rng.uniform()).collect();
            let options: Vec<Vec<f64>> = (0..simulation.n_options)
                .map(|_| {
                    simulation
                        .scales
                        .iter()
                        .enumerate()
                        .map(|(k, s)| {
                            if simulation.shared.contains(&k) {
                                common[k]
                            } else {
                                s * rng.uniform()
                            }
                        })
                        .collect()
                })
                .collect();
            let chosen = options
                .iter()
                .map(|o| simulation.lambda * (simulation.value)(o.as_slice()) + rng.gumbel())
                .enumerate()
                .max_by(|a, c| a.1.total_cmp(&c.1))
                .map_or(0, |(i, _)| i);
            record(format!("{prefix}{r}"), decider(r), options, chosen)
        })
        .collect()
}

fn single(_: usize) -> String {
    "clinician".to_owned()
}

fn pooled_estimate(result: ChoiceModelResult) -> ChoiceModelEstimate {
    assert!(result.per_decider.is_empty());
    *result.pooled.expect("pooled estimate")
}

fn quick() -> ChoiceModelOptions {
    ChoiceModelOptions { n_draws: 200, ..ChoiceModelOptions::default() }
}

#[test]
fn two_rates_and_consistency_are_recovered_from_simulated_choices() {
    let truth = [4.0, -2.0];
    let value = |x: &[f64]| truth[0] * x[0] + truth[1] * x[1] - x[2];
    let simulation = Simulation {
        scales: &[2.0, 2.0, 8.0],
        value: &value,
        lambda: 1.0,
        n_options: 3,
        shared: &[],
    };
    let model = two_rate_model();
    let records = record_set(
        &model,
        simulate(&simulation, &mut Xorshift::new(11), 2000, "r", &single),
        pooled(),
    );
    let estimate = pooled_estimate(estimate_choice_model(&model, &records, quick()).unwrap());
    assert!((estimate.consistency - 1.0).abs() < 4.0 * estimate.consistency_standard_error);
    assert_eq!(estimate.parameters.len(), 2);
    for (found, want) in estimate.parameters.iter().zip(truth) {
        assert!((found.estimate - want).abs() < 4.0 * found.standard_error, "{found:?}");
        assert!(found.standard_error > 0.0 && found.standard_error < 0.5);
        assert!(found.inside_declared);
        assert!(found.interval.0 < found.estimate && found.estimate < found.interval.1);
    }
    assert_eq!(estimate.parameters[0].parameter_id, "per_benefit");
    assert_eq!(estimate.parameters[1].parameter_id, "per_harm");
    assert!(estimate.not_learnable.is_empty());
    assert_eq!(estimate.covariance_kind, CovarianceKind::Model);
    assert_eq!(estimate.interval_calibration, DistributionCalibration::NotMeasured);
    assert_eq!((estimate.n_records, estimate.n_deciders), (2000, 1));
    assert!(estimate.log_likelihood > estimate.null_log_likelihood);
    assert_eq!(estimate.model_identity, model.identity().unwrap());
    assert_eq!(estimate.records_digest, records.digest().unwrap());
    assert_eq!(estimate.decider, None);
    assert_eq!(
        estimate.measure.origin,
        MeasureOrigin::ChoiceEstimate { estimate_identity: estimate.identity.clone() }
    );
    assert!(estimate.measure.weights.is_none() && estimate.measure.unresolved.is_empty());
    assert!(estimate.measure.points.iter().all(|p| model.preferences.contains(p, 1e-9)));
    let kept = as_f64(estimate.measure.points.len()) / 200.0;
    assert!(close(kept + estimate.share_outside_declared, 1.0, 1e-12));
    let mut sorted = estimate.assumptions.clone();
    sorted.sort();
    sorted.dedup();
    assert_eq!(estimate.assumptions, sorted);
    for id in [ASSUMPTION_LOGIT_CHOICE, "assumption.shared_preferences", "declared_per_harm"] {
        assert!(estimate.assumptions.iter().any(|a| a == id), "{id}");
    }
}

/// Four records of one cost difference, the cheaper option chosen three times: the consistency
/// is `ln 3` and its information is `4 * (3/4) * (1/4) = 3/4`.
fn cost_only_records(model: &ValueModel, cheaper_chosen: usize) -> ChoiceRecordSet {
    let records = (0..4)
        .map(|r| {
            let benefit = f64::from(u8::try_from(r).unwrap());
            let chosen = usize::from(r >= cheaper_chosen);
            record(
                format!("r{r}"),
                "clinician".to_owned(),
                vec![vec![benefit, 0.0], vec![benefit, 1.0]],
                chosen,
            )
        })
        .collect();
    record_set(model, records, pooled())
}

#[test]
fn consistency_from_one_cost_column_matches_the_hand_derivation() {
    let model = one_rate_model(0.0, 50.0);
    let records = cost_only_records(&model, 3);
    let options = ChoiceModelOptions { n_draws: 4000, ..ChoiceModelOptions::default() };
    let estimate = pooled_estimate(estimate_choice_model(&model, &records, options).unwrap());
    assert!(close(estimate.consistency, 3.0_f64.ln(), 1e-9));
    assert!(close(estimate.consistency_standard_error, (4.0_f64 / 3.0).sqrt(), 1e-9));
    assert!(estimate.parameters.is_empty());
    assert_eq!(estimate.not_learnable, vec!["per_benefit".to_owned()]);
    assert_eq!(estimate.measure.unresolved, vec![0]);
    assert!(estimate.measure.points.iter().all(|p| p.len() == 1 && close(p[0], 25.0, 0.0)));
    // A draw is dropped only for a non-positive consistency: P(N(ln 3, 4/3) <= 0) ~ 0.171.
    assert!((0.14..0.20).contains(&estimate.share_outside_declared));
}

