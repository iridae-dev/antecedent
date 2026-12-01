//! Compatible preference sets from recorded choices: hand-derived ranges, binding choices,
//! conflicts and the tolerance they need, per-decider, pooled and overlapping sets, shape-rule
//! relations, recovery of a known parameter vector from simulated choices, invariance under
//! record order, unavailable options that teach nothing, stated comparisons, and every refusal.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_design::choice_record::{
    BeliefSource, ChoiceOption, ChoiceRecord, ChoiceRecordSet, OptionBelief, Pooling,
};
use antecedent_design::preference_model::{
    Attribute, PreferenceExpr as E, PreferenceParameter, PreferenceSet, RelationOrigin,
    RelationSense, ValueModel,
};
use antecedent_design::preference_set_learning::{
    ASSUMPTION_CHOICES_OPTIMAL, BindingChoice, ConflictKind, LearnedPreferenceSet,
    SetLearningOptions, SetLearningResult, SetOutcome, learn_compatible_set,
};

fn attributes(n: usize) -> Vec<Attribute> {
    (0..n).map(|k| Attribute { id: format!("x{k}"), units: format!("unit_{k}") }).collect()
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

/// `x0 + sum_k t_k * x_{k+1}` with `t_k` in the given ranges.
fn rate_model(ranges: &[(f64, f64)]) -> ValueModel {
    let parameters: Vec<PreferenceParameter> = ranges
        .iter()
        .enumerate()
        .map(|(k, (lo, hi))| parameter(&format!("t{k}"), *lo, *hi))
        .collect();
    let value = (0..parameters.len()).fold(E::Attribute(0), |sum, k| {
        E::sum(sum, E::product(E::Parameter(k), E::Attribute(k + 1)))
    });
    ValueModel {
        attributes: attributes(parameters.len() + 1),
        preferences: PreferenceSet::new(parameters, Vec::new()),
        value,
        utility_units: "utility".to_owned(),
    }
}

fn one_parameter() -> ValueModel {
    rate_model(&[(-4.0, 4.0)])
}

fn record(id: &str, decider: &str, options: &[(&str, &[f64])], chosen: &str) -> ChoiceRecord {
    ChoiceRecord {
        id: id.to_owned(),
        decider: decider.to_owned(),
        options: options
            .iter()
            .map(|(o, means)| ChoiceOption {
                id: (*o).to_owned(),
                belief: OptionBelief::Means(means.to_vec()),
            })
            .collect(),
        chosen: chosen.to_owned(),
        belief_source: BeliefSource::RecordedForecast { source_id: "forecast".to_owned() },
        observation_rows: vec![format!("{id}#row")],
    }
}

/// `t >= 1`.
fn at_least_one(decider: &str) -> ChoiceRecord {
    record("r1", decider, &[("a", &[0.0, 1.0]), ("b", &[1.0, 0.0])], "a")
}

/// `t <= 3`.
fn at_most_three(decider: &str) -> ChoiceRecord {
    record("r2", decider, &[("a", &[0.0, 1.0]), ("b", &[3.0, 0.0])], "b")
}

/// `t <= 1/2`.
fn at_most_half(decider: &str) -> ChoiceRecord {
    record("r3", decider, &[("a", &[0.0, 1.0]), ("b", &[0.5, 0.0])], "b")
}

fn record_set(model: &ValueModel, records: Vec<ChoiceRecord>, pooling: Pooling) -> ChoiceRecordSet {
    ChoiceRecordSet {
        attributes: model.attributes.clone(),
        population: "decision makers".to_owned(),
        records,
        pooling,
    }
}

fn learn(model: &ValueModel, records: &ChoiceRecordSet, tolerance: f64) -> SetLearningResult {
    let options = SetLearningOptions { tolerance, ..Default::default() };
    learn_compatible_set(model, records, options).expect("learned")
}

fn learned(outcome: &SetOutcome) -> &LearnedPreferenceSet {
    match outcome {
        SetOutcome::Learned(set) => set,
        SetOutcome::Contradictory(conflict) => panic!("contradictory: {conflict:?}"),
        SetOutcome::Undetermined(undetermined) => panic!("undetermined: {undetermined:?}"),
    }
}

fn only(result: &SetLearningResult) -> &SetOutcome {
    assert_eq!(result.per_decider.len(), 1);
    &result.per_decider[0].outcome
}

fn close(got: f64, want: f64) {
    assert!((got - want).abs() <= 1e-9 * (1.0 + want.abs()), "got {got}, want {want}");
}

fn range_is(set: &LearnedPreferenceSet, k: usize, lower: f64, upper: f64) {
    close(set.ranges[k].learned.0, lower);
    close(set.ranges[k].learned.1, upper);
}

fn binding(pairs: &[(&str, &str)]) -> Vec<BindingChoice> {
    pairs
        .iter()
        .map(|(r, o)| BindingChoice {
            record_id: (*r).to_owned(),
            rejected_option: (*o).to_owned(),
        })
        .collect()
}

#[test]
fn records_on_both_sides_bracket_one_parameter() {
    let model = one_parameter();
    let records =
        record_set(&model, vec![at_least_one("d"), at_most_three("d")], Pooling::PerDecider);
    let result = learn(&model, &records, 0.0);
    assert!(result.pooled.is_none() && result.overlap.is_none());
    let set = learned(only(&result));
    range_is(set, 0, 1.0, 3.0);
    let range = &set.ranges[0];
    assert_eq!(range.parameter_id, "t0");
    assert_eq!(range.declared, (-4.0, 4.0));
    assert!(range.varied_in_records && range.narrowed);
    assert_eq!(set.binding, binding(&[("r1", "b"), ("r2", "a")]));
    assert_eq!(set.decider.as_deref(), Some("d"));
    assert_eq!(set.n_records, 2);
    assert!(set.tolerance.abs() <= 0.0);
    assert_eq!(set.model_identity, model.identity().expect("identity"));
    assert_eq!(set.records_digest, records.digest().expect("digest"));
    assert_eq!(set.assumptions, [ASSUMPTION_CHOICES_OPTIMAL, "declared_t0"]);
    set.set.validate().expect("learned set validates");
    assert_eq!(set.set.parameters, model.preferences.parameters);
    let ids: Vec<&str> = set.set.relations.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(ids, ["choice.r1.b", "choice.r2.a"]);
    let first = &set.set.relations[0];
    assert_eq!(first.sense, RelationSense::AtLeast);
    assert_eq!(first.terms, [(0, 1.0)]);
    close(first.bound, 1.0);
    assert_eq!(
        first.origin,
        RelationOrigin::Choice { record_id: "r1".to_owned(), rejected_option: "b".to_owned() }
    );
    assert!(set.set.contains(&[2.0], 0.0));
    assert!(!set.set.contains(&[0.5], 1e-9));
}

#[test]
fn a_contradictory_pair_is_the_smallest_conflict_with_its_needed_tolerance() {
    let model = one_parameter();
    let records = record_set(
        &model,
        vec![at_least_one("d"), at_most_three("d"), at_most_half("d")],
        Pooling::PerDecider,
    );
    let SetOutcome::Contradictory(conflict) = only(&learn(&model, &records, 0.0)).clone() else {
        panic!("expected a conflict");
    };
    assert_eq!(conflict.records, ["r1", "r3"]);
    assert_eq!(conflict.kind, ConflictKind::Smallest);
    // t >= 1 - s and t <= 1/2 + s need s >= 1/4.
    close(conflict.tolerance_needed, 0.25);

    // The needed tolerance is a total: the same with part of it already declared.
    let SetOutcome::Contradictory(partial) = only(&learn(&model, &records, 0.125)).clone() else {
        panic!("expected a conflict");
    };
    close(partial.tolerance_needed, 0.25);
    assert!(partial.tolerance_needed > 0.125);

    // At the needed tolerance the records are compatible, at one point.
    let at_needed = learn(&model, &records, 0.25);
    range_is(learned(only(&at_needed)), 0, 0.75, 0.75);

    // A search limited to single records falls back to the deletion filter.
    let options = SetLearningOptions { conflict_search_size: 1, ..Default::default() };
    let result = learn_compatible_set(&model, &records, options).expect("learned");
    let SetOutcome::Contradictory(irreducible) = only(&result) else {
        panic!("expected a conflict");
    };
    assert_eq!(irreducible.kind, ConflictKind::Irreducible);
    assert_eq!(irreducible.records, ["r1", "r3"]);
}

/// Fixed-seed linear congruential generator.
struct Lcg(u64);

impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 =
            self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    #[allow(clippy::cast_precision_loss, reason = "a 53-bit integer is exact in f64")]
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / 9_007_199_254_740_992.0
    }

    fn between(&mut self, lower: f64, upper: f64) -> f64 {
        lower + (upper - lower) * self.unit()
    }
}

/// Records with 2 to 4 options of random attribute means, each choosing the option of highest
/// value under `truth` for the value `x0 + t0 * x1 + t1 * x2`.
fn simulated(rng: &mut Lcg, truth: &[f64], n: usize) -> Vec<ChoiceRecord> {
    (0..n)
        .map(|i| {
            let n_options = 2 + usize::try_from(rng.next_u64() % 3).expect("small");
            let options: Vec<ChoiceOption> = (0..n_options)
                .map(|o| ChoiceOption {
                    id: format!("o{o}"),
                    belief: OptionBelief::Means(vec![
                        rng.between(-1.0, 1.0),
                        rng.between(-1.0, 1.0),
                        rng.between(-1.0, 1.0),
                    ]),
                })
                .collect();
            let value = |o: &ChoiceOption| match &o.belief {
                OptionBelief::Means(m) => m[0] + truth[0] * m[1] + truth[1] * m[2],
                OptionBelief::Draws { .. } | OptionBelief::Unavailable { .. } => f64::NAN,
            };
            let chosen = options
                .iter()
                .max_by(|a, b| value(a).total_cmp(&value(b)))
                .map(|o| o.id.clone())
                .expect("options");
            ChoiceRecord {
                id: format!("s{i:03}"),
                decider: "d".to_owned(),
                options,
                chosen,
                belief_source: BeliefSource::RecordedForecast { source_id: "forecast".to_owned() },
                observation_rows: vec![format!("s{i:03}#row")],
            }
        })
        .collect()
}

#[test]
fn simulated_choices_recover_a_set_holding_the_truth_that_shrinks_with_records() {
    let model = rate_model(&[(-2.0, 2.0), (-2.0, 2.0)]);
    let mut rng = Lcg(20_251_123);
    let truth = [rng.between(-2.0, 2.0), rng.between(-2.0, 2.0)];
    let all = simulated(&mut rng, &truth, 320);
    let mut previous: Option<Vec<(f64, f64)>> = None;
    let mut widths = Vec::new();
    for n in [20, 80, 320] {
        let records = record_set(&model, all[..n].to_vec(), Pooling::PerDecider);
        let result = learn(&model, &records, 0.0);
        let set = learned(only(&result));
        assert!(set.set.contains(&truth, 1e-9), "truth outside the set at {n} records");
        let ranges: Vec<(f64, f64)> = set.ranges.iter().map(|r| r.learned).collect();
        for (k, (lo, hi)) in ranges.iter().enumerate() {
            assert!(*lo <= truth[k] + 1e-9 && truth[k] <= *hi + 1e-9);
        }
        if let Some(wider) = &previous {
            for ((lo, hi), (wlo, whi)) in ranges.iter().zip(wider) {
                assert!(*lo >= wlo - 1e-9 && *hi <= whi + 1e-9, "ranges not nested at {n}");
            }
        }
        widths.push(ranges.iter().map(|(lo, hi)| hi - lo).sum::<f64>());
        previous = Some(ranges);
    }
    assert!(widths[2] < widths[0], "no shrinkage: {widths:?}");
    assert!(widths[2] < 0.5, "320 records leave a wide set: {widths:?}");
}
