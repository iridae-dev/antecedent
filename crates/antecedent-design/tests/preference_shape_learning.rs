//! Learning preferences under a value with shape parameters: compatible sets with an analytic
//! interval, proven conflicts, undetermined outcomes, decisions on the learned set against a
//! dense grid, value relations, and the noisy-choice estimate with its identification refusals.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::ScientificQuantity;
use antecedent_design::accepted_preferences::{
    estimate_accepted, learn_compatible_set_accepted,
};
use antecedent_design::choice_record::{
    BeliefSource, ChoiceOption, ChoiceRecord, ChoiceRecordSet, OptionBelief,
    Pooling,
};
use antecedent_design::decision_contract::{ActionKind, DecisionCriterion, StructuralPolicy};
use antecedent_design::preference_artifact::AcceptedPreferencesArtifact;
use antecedent_design::preference_certified::{
    CertifiedOptions, CertifiedVerdict, evaluate_preference_certified,
};
use antecedent_design::preference_choice_model::{
    ChoiceModelOptions, ParameterIntervalMethod, estimate_choice_model,
};
use antecedent_design::preference_contract::{
    ActionInput, PreferenceAction, PreferenceContract, PreferencePolicy,
};
use antecedent_design::preference_evaluation::{
    PreferenceEvaluationOptions, PreferenceRoute, decide_preferences,
};
use antecedent_design::preference_model::{
    Attribute, PreferenceExpr as P,
    PreferenceParameter, PreferenceSet, ValueModel,
};
use antecedent_design::preference_set_learning::{
    CellStatus, RangeBasis, SetLearningOptions, SetOutcome,
    learn_compatible_set,
};
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;

mod common;

const UNITS: &str = "u";

/// `r* = -ln((sqrt(5) - 1) / 2)`: choosing a sure 1 over an even lottery on 0 and 3 under
/// `v = -exp(-r x)` holds exactly when `exp(-r) <= (1 + exp(-3 r)) / 2`, that is, with
/// `u = exp(-r)`, when `(u - 1)(u^2 + u - 1) >= 0`, so for `r >= r*`.
fn risk_threshold() -> f64 {
    -((5.0_f64.sqrt() - 1.0) / 2.0).ln()
}

fn attribute(id: &str) -> Attribute {
    Attribute { id: id.into(), units: UNITS.into() }
}

fn parameter(id: &str, lower: f64, upper: f64) -> PreferenceParameter {
    PreferenceParameter {
        id: id.into(),
        units: "u/u".into(),
        lower,
        upper,
        assumption_id: format!("{id}-judgment"),
    }
}

/// `-exp(-r x)`.
fn exponential(r: usize, x: usize) -> P {
    P::negate(P::exp(P::negate(P::product(P::Parameter(r), P::Attribute(x)))))
}

/// `v(x) = -exp(-r x)` with the risk attitude `r` in `[lower, upper]`.
fn risk_model(lower: f64, upper: f64) -> ValueModel {
    ValueModel {
        attributes: vec![attribute("x")],
        preferences: PreferenceSet::new(vec![parameter("r", lower, upper)], vec![]),
        value: exponential(0, 0),
        utility_units: UNITS.into(),
    }
}

fn draws(rows: &[f64], weights: Option<Vec<f64>>) -> OptionBelief {
    OptionBelief::Draws { rows: rows.to_vec(), weights }
}

fn record(
    id: &str,
    decider: &str,
    options: Vec<(&str, OptionBelief)>,
    chosen: &str,
) -> ChoiceRecord {
    ChoiceRecord {
        id: id.into(),
        decider: decider.into(),
        options: options
            .into_iter()
            .map(|(id, belief)| ChoiceOption { id: id.into(), belief })
            .collect(),
        chosen: chosen.into(),
        belief_source: BeliefSource::RecordedForecast { source_id: format!("forecast-{id}") },
        observation_rows: vec![format!("ledger:{id}")],
    }
}

fn pooled(attributes: Vec<Attribute>, records: Vec<ChoiceRecord>) -> ChoiceRecordSet {
    ChoiceRecordSet {
        attributes,
        population: "target".into(),
        records,
        pooling: Pooling::Pooled { assumption_id: "one_set_of_preferences".into() },
    }
}

/// A sure 1 chosen over an even lottery on 0 and 3: `r >= r*`.
fn prudent(id: &str) -> ChoiceRecord {
    record(
        id,
        "panel",
        vec![("sure", draws(&[1.0], None)), ("lottery", draws(&[0.0, 3.0], Some(vec![0.5, 0.5])))],
        "sure",
    )
}

fn only_pooled(
    model: &ValueModel,
    records: &ChoiceRecordSet,
    options: SetLearningOptions,
) -> SetOutcome {
    learn_compatible_set(model, records, options).expect("learned").pooled.expect("pooled")
}

#[test]
fn a_risk_attitude_interval_is_enclosed_from_one_recorded_choice() {
    let model = risk_model(0.1, 3.0);
    let records = pooled(vec![attribute("x")], vec![prudent("r1")]);
    let SetOutcome::Learned(learned) = only_pooled(&model, &records, SetLearningOptions::default())
    else {
        panic!("learned");
    };
    let threshold = risk_threshold();
    let range = &learned.ranges[0];
    assert_eq!(range.basis, RangeBasis::Enclosure);
    // An outer range: it holds the exact interval [r*, 3] and is at most one box wider.
    assert!(range.learned.0 <= threshold && range.learned.0 >= threshold - 1e-2, "{range:?}");
    assert!(range.learned.1.total_cmp(&3.0).is_eq());
    assert!(range.narrowed && range.varied_in_records);
    let region = learned.region.as_ref().expect("region");
    assert_eq!(
        (region.shape_parameters.clone(), region.linear_parameters.clone()),
        (vec![0], vec![])
    );
    assert!(!region.budget_exhausted);
    // Inside boxes lie inside the exact interval.
    let inside: Vec<_> = region.cells.iter().filter(|c| c.status == CellStatus::Inside).collect();
    assert!(!inside.is_empty());
    for cell in &inside {
        assert!(cell.shape_lower[0] >= threshold - 1e-9, "{cell:?}");
    }
    // The learned set holds the choice as a value relation and decides membership exactly.
    assert!(learned.binding.is_empty());
    assert_eq!(learned.set.value_relations.len(), 1);
    assert_eq!(learned.set.value_relations[0].id, "choice.r1.lottery");
    let set_model = ValueModel { preferences: learned.set.clone(), ..model.clone() };
    set_model.validate().expect("learned model validates");
    for i in 0..=290 {
        let r = 0.1 + 0.01 * f64::from(i);
        if (r - threshold).abs() > 1e-6 {
            assert_eq!(set_model.contains(&[r], 0.0), r > threshold, "r = {r}");
        }
    }
    // The declared model's identity is unchanged by learning; the learned model's differs.
    assert_ne!(set_model.identity().unwrap(), model.identity().unwrap());
}

fn quantity(name: &str) -> ScientificQuantity {
    ScientificQuantity {
        regime_id: format!("do({name}=1)"),
        units: UNITS.into(),
        ..common::quantity(name)
    }
}

/// An exact joint law of the sure payoff `s` (1 on every draw) and the lottery `x` (`values`,
/// equally weighted): every action reads a quantity of the law.
fn lottery_law(values: &[f64]) -> DistributionArtifact {
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &[quantity("s"), quantity("x")],
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "enumerated".into(),
            provider_id: "exact-law".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "enumeration-1".into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .unwrap();
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [values.len(), 2],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::Exact,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        values.iter().flat_map(|&x| [1.0, x]).collect(),
    )
    .unwrap()
}

/// `safe` pays 1 for sure (the column `s`); `risky` pays 0 or 2.5 evenly. Under `v = -exp(-r x)`, `safe` is
/// better exactly when `exp(-r) < (1 + exp(-2.5 r)) / 2`, which holds for every `r` above about
/// 0.32 and so on all of `[r*, 3]`.
fn lottery_contract(model: ValueModel) -> PreferenceContract {
    PreferenceContract {
        model,
        actions: vec![
            PreferenceAction {
                id: "safe".into(),
                kind: ActionKind::Intervention,
                inputs: vec![ActionInput::Quantity(quantity("s"))],
            },
            PreferenceAction {
                id: "risky".into(),
                kind: ActionKind::Intervention,
                inputs: vec![ActionInput::Quantity(quantity("x"))],
            },
        ],
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
        preference_policy: PreferencePolicy::RequireInvariantBestAction,
    }
}

#[test]
fn a_learned_risk_attitude_decides_on_the_certified_route_as_a_dense_grid_does() {
    let model = risk_model(0.1, 3.0);
    let records = pooled(vec![attribute("x")], vec![prudent("r1")]);
    let accepted =
        learn_compatible_set_accepted(&model, &records, None, SetLearningOptions::default())
            .expect("accepted");
    let source = lottery_law(&[0.0, 2.5]);
    let learned = lottery_contract(accepted.model().clone());
    let evaluation =
        decide_preferences(&learned, &source, None, PreferenceEvaluationOptions::default())
            .expect("decided");
    assert_eq!(evaluation.route(), PreferenceRoute::Certified);
    let result =
        evaluate_preference_certified(&learned, &source, None, CertifiedOptions::default())
            .expect("certified");
    assert_eq!(result.verdict, CertifiedVerdict::NecessarilyBest("safe".into()));
    // Dense-grid ground truth over the learned set: safe leads at every admissible point.
    let mut admitted = 0;
    for i in 0..=2900 {
        let r = 0.1 + 0.001 * f64::from(i);
        if !learned.model.contains(&[r], 0.0) {
            continue;
        }
        admitted += 1;
        let safe = -(-r).exp();
        let risky = -0.5 * (1.0 + (-2.5 * r).exp());
        assert!(safe > risky, "risky leads at r = {r}");
    }
    assert!(admitted > 2000);
    // Over the declared range the choice depends on the risk attitude.
    let declared = lottery_contract(model);
    let result =
        evaluate_preference_certified(&declared, &source, None, CertifiedOptions::default())
            .expect("certified");
    assert!(
        matches!(result.verdict, CertifiedVerdict::PreferenceDependent { .. }),
        "{:?}",
        result.verdict
    );
}

// ---------------------------------------------------------------------------------------------
// Noisy choices.
// ---------------------------------------------------------------------------------------------

/// A deterministic uniform generator.
struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f64 {
        self.0 =
            self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        f64::from(u32::try_from(self.0 >> 40).unwrap()) / f64::from(1_u32 << 24)
    }

    fn between(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }
}

/// `n` two-option records, each option a sure bundle of attribute values from `draw`, the first
/// chosen with logit probability `lambda * (value(first) - value(second))`.
fn simulated(
    attributes: &[&str],
    n: usize,
    seed: u64,
    lambda: f64,
    value: impl Fn(&[f64]) -> f64,
    draw: impl Fn(&mut Lcg) -> Vec<f64>,
    as_means: bool,
) -> ChoiceRecordSet {
    let mut rng = Lcg(seed);
    let records = (0..n)
        .map(|i| {
            let (first, second) = (draw(&mut rng), draw(&mut rng));
            let gap = lambda * (value(&first) - value(&second));
            let chosen = if rng.unit() < 1.0 / (1.0 + (-gap).exp()) { "a" } else { "b" };
            let belief = |values: Vec<f64>| {
                if as_means { OptionBelief::Means(values) } else { draws(&values, None) }
            };
            record(
                &format!("n{i}"),
                "panel",
                vec![("a", belief(first)), ("b", belief(second))],
                chosen,
            )
        })
        .collect();
    pooled(attributes.iter().map(|a| attribute(a)).collect(), records)
}

/// `v = -exp(-r x) - w h`: a risk attitude `r` and a harm weight `w`.
fn risk_and_harm() -> ValueModel {
    ValueModel {
        attributes: vec![attribute("x"), attribute("h")],
        preferences: PreferenceSet::new(
            vec![parameter("r", 0.05, 3.0), parameter("w", 0.0, 3.0)],
            vec![],
        ),
        value: P::difference(exponential(0, 0), P::product(P::Parameter(1), P::Attribute(1))),
        utility_units: UNITS.into(),
    }
}

fn quick() -> ChoiceModelOptions {
    ChoiceModelOptions { n_draws: 300, ..ChoiceModelOptions::default() }
}

#[test]
fn a_risk_attitude_and_a_harm_weight_are_recovered_from_noisy_choices() {
    let records = simulated(
        &["x", "h"],
        500,
        13,
        5.0,
        |v| -(-0.8 * v[0]).exp() - 0.6 * v[1],
        |rng| vec![rng.between(0.0, 4.0), rng.between(0.0, 2.0)],
        false,
    );
    let model = risk_and_harm();
    let estimate = estimate_choice_model(&model, &records, quick()).unwrap().pooled.unwrap();
    assert_eq!(estimate.shape_parameters, vec!["r".to_owned()]);
    let by_id = |id: &str| estimate.parameters.iter().find(|p| p.parameter_id == id).unwrap();
    let (r, w) = (by_id("r"), by_id("w"));
    assert!((r.estimate - 0.8).abs() < 0.3, "{r:?}");
    assert!((w.estimate - 0.6).abs() < 0.25, "{w:?}");
    assert_eq!(r.interval_method, ParameterIntervalMethod::ProfileLikelihood);
    assert_eq!(w.interval_method, ParameterIntervalMethod::Wald);
    assert!(r.interval.0 < r.estimate && r.estimate < r.interval.1);
    assert!(w.interval.0 < w.estimate && w.estimate < w.interval.1);
    assert_eq!(estimate.coefficient_covariance.len(), 9);
    assert_eq!(estimate.interval_calibration, DistributionCalibration::NotMeasured);
    assert!(estimate.not_learnable.is_empty());
    assert!(!estimate.measure.points.is_empty() && estimate.measure.unresolved.is_empty());
    for point in &estimate.measure.points {
        assert!(model.contains(point, 1e-9));
    }
    // A seed reproduces the measure; another seed draws another one.
    let again = estimate_choice_model(&model, &records, quick()).unwrap().pooled.unwrap();
    assert_eq!(again.measure, estimate.measure);
    assert_eq!(again.identity, estimate.identity);
    let other = ChoiceModelOptions { seed: 9, ..quick() };
    let reseeded = estimate_choice_model(&model, &records, other).unwrap().pooled.unwrap();
    assert_ne!(reseeded.measure.points, estimate.measure.points);
    // The accepted estimate survives its artifact and replays from the records.
    let accepted = estimate_accepted(&model, &records, None, quick()).unwrap();
    let bytes = AcceptedPreferencesArtifact::new(accepted.clone()).to_bytes("estimate").unwrap();
    let loaded = AcceptedPreferencesArtifact::from_bytes(&bytes, accepted.identity()).unwrap();
    assert_eq!(loaded.accepted(), &accepted);
    loaded.replay(&records).expect("replayed");
}

