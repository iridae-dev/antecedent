//! Certified verdicts across a preference set: switch points known in closed form, rigor
//! against dense parameter grids, relations, structures, measures and every refusal.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::ScientificQuantity;
use antecedent_design::decision_contract::{ActionKind, DecisionCriterion, StructuralPolicy};
use antecedent_design::decision_eval::evaluate_contract;
use antecedent_design::preference_certified::{
    CertifiedActionOutcome, CertifiedOptions, CertifiedPreferenceResult, CertifiedVerdict,
    RegionStatus, evaluate_preference_certified,
};
use antecedent_design::preference_contract::{
    ActionInput, PreferenceAction, PreferenceContract, PreferencePolicy,
};
use antecedent_design::preference_model::{
    Attribute, LinearRelation, PreferenceExpr as P, PreferenceParameter, PreferenceSet, ValueModel,
};
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;

mod common;

const UNITS: &str = "u";

fn quantity(name: &str) -> ScientificQuantity {
    ScientificQuantity {
        regime_id: format!("do({name}=1)"),
        units: UNITS.into(),
        ..common::quantity(name)
    }
}

/// An exact finite law over the named columns; `rows[i]` is draw `i`.
fn law(names: &[&str], rows: &[&[f64]], weights: Option<Vec<f64>>) -> DistributionArtifact {
    let columns: Vec<ScientificQuantity> = names.iter().map(|name| quantity(name)).collect();
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &columns,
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
    let draws: Vec<f64> = rows.iter().flat_map(|row| row.iter().copied()).collect();
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [rows.len(), names.len()],
            weights,
            supported: None,
            calibration: DistributionCalibration::Exact,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .unwrap()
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

fn model(
    attributes: usize,
    parameters: Vec<PreferenceParameter>,
    relations: Vec<LinearRelation>,
    value: P,
) -> ValueModel {
    ValueModel {
        attributes: (0..attributes)
            .map(|k| Attribute { id: format!("x{k}"), units: UNITS.into() })
            .collect(),
        preferences: PreferenceSet::new(parameters, relations),
        value,
        utility_units: UNITS.into(),
    }
}

fn q(name: &str) -> ActionInput {
    ActionInput::Quantity(quantity(name))
}

fn fixed(value: f64) -> ActionInput {
    ActionInput::Fixed { value, units: UNITS.into() }
}

fn action(id: &str, inputs: Vec<ActionInput>) -> PreferenceAction {
    PreferenceAction { id: id.into(), kind: ActionKind::Intervention, inputs }
}

fn contract(
    model: ValueModel,
    actions: Vec<PreferenceAction>,
    criterion: DecisionCriterion,
    policy: PreferencePolicy,
) -> PreferenceContract {
    PreferenceContract {
        model,
        actions,
        criterion,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
        preference_policy: policy,
    }
}

fn budget(max_boxes: usize) -> CertifiedOptions {
    CertifiedOptions { max_boxes: Some(max_boxes), min_width_fraction: 0.0, tie_tolerance: 1e-9 }
}

fn orientation(criterion: DecisionCriterion) -> f64 {
    match criterion {
        DecisionCriterion::PosteriorExpectedLoss
        | DecisionCriterion::ExpectedRegret
        | DecisionCriterion::Regret => -1.0,
        _ => 1.0,
    }
}

fn inside(lower: &[f64], upper: &[f64], point: &[f64]) -> bool {
    point.iter().zip(lower.iter().zip(upper)).all(|(p, (l, u))| l <= p && p <= u)
}

fn grid(lower: f64, upper: f64, steps: u32) -> Vec<Vec<f64>> {
    (0..=steps).map(|i| vec![lower + (upper - lower) * f64::from(i) / f64::from(steps)]).collect()
}

/// Rigor: no certified region contains a grid point of the set at which a rival is strictly
/// better under the decision layer's own evaluation of the bound contract. Returns how many
/// grid points fell in certified regions.
fn assert_sound(
    contract: &PreferenceContract,
    source: &DistributionArtifact,
    result: &CertifiedPreferenceResult,
    points: &[Vec<f64>],
) -> usize {
    let sign = orientation(contract.criterion);
    let mut covered = 0;
    for point in points.iter().filter(|p| contract.model.preferences.contains(p, 0.0)) {
        let decision = evaluate_contract(&contract.bind(point).unwrap(), source).unwrap();
        let value = |id: &str| {
            let outcome = decision.actions.iter().find(|o| o.id == id).unwrap();
            outcome.admissible.then_some(sign * outcome.value)
        };
        for region in &result.regions {
            let RegionStatus::Best(best) = &region.status else { continue };
            if !inside(&region.lower, &region.upper, point) {
                continue;
            }
            covered += 1;
            let leader = value(best.as_str()).unwrap();
            for rival in &contract.actions {
                if let Some(other) = value(rival.id.as_str()) {
                    assert!(
                        other <= leader + 1e-12,
                        "{} beats certified {best} at {point:?}",
                        rival.id
                    );
                }
            }
        }
    }
    covered
}

fn certified(result: &CertifiedPreferenceResult, id: &str) -> Vec<(f64, f64)> {
    result
        .regions
        .iter()
        .filter(|r| matches!(&r.status, RegionStatus::Best(a) if a == id))
        .map(|r| (r.lower[0], r.upper[0]))
        .collect()
}

fn outcome<'r>(result: &'r CertifiedPreferenceResult, id: &str) -> &'r CertifiedActionOutcome {
    result.actions.iter().find(|a| a.id == id).unwrap()
}

/// Contains `value`.
fn encloses(bounds: Option<(f64, f64)>, value: f64) -> bool {
    bounds.is_some_and(|(l, h)| l <= value && value <= h)
}

/// Encloses `[lo, hi]` and is within `slack` of it.
fn tight(bounds: Option<(f64, f64)>, lo: f64, hi: f64, slack: f64) -> bool {
    bounds.is_some_and(|(l, h)| l <= lo && h >= hi && lo - l <= slack && h - hi <= slack)
}

// -------------------------------------------------------------------------------------------
// Discount factor: value = x0 + d x1 + d^2 x2. `soon` pays E[x1] = 10 next period, `late`
// pays E[x2] = 14 the period after, so soon leads iff 10 d > 14 d^2, i.e. d < 5/7.
// -------------------------------------------------------------------------------------------

fn discount_contract(policy: PreferencePolicy, swapped: bool) -> PreferenceContract {
    let value = P::sum(
        P::sum(P::Attribute(0), P::product(P::Parameter(0), P::Attribute(1))),
        P::product(P::product(P::Parameter(0), P::Parameter(0)), P::Attribute(2)),
    );
    let mut actions = vec![
        action("soon", vec![fixed(0.0), q("soon_next"), fixed(0.0)]),
        action("late", vec![fixed(0.0), fixed(0.0), q("late_later")]),
    ];
    if swapped {
        actions.reverse();
    }
    contract(
        model(3, vec![parameter("d", 0.5, 1.0)], vec![], value),
        actions,
        DecisionCriterion::PosteriorExpectedUtility,
        policy,
    )
}

fn discount_law() -> DistributionArtifact {
    law(&["soon_next", "late_later"], &[&[8.0, 12.0], &[12.0, 16.0]], None)
}

#[test]
fn discount_factor_switch_is_certified_on_each_side_and_shrinks_with_the_budget() {
    let contract = discount_contract(PreferencePolicy::RequireInvariantBestAction, false);
    let source = discount_law();
    let switch = 5.0 / 7.0;
    let mut previous = f64::INFINITY;
    let mut fractions = Vec::new();
    for max_boxes in [1, 9, 33, 129, 513] {
        let result =
            evaluate_preference_certified(&contract, &source, None, budget(max_boxes)).unwrap();
        assert!(result.boxes_examined <= max_boxes);
        for (_, upper) in certified(&result, "soon") {
            assert!(upper <= switch + 1e-12, "soon certified past the switch: {upper}");
        }
        for (lower, _) in certified(&result, "late") {
            assert!(lower >= switch - 1e-12, "late certified before the switch: {lower}");
        }
        assert!(result.undecided_fraction <= previous + 1e-15);
        previous = result.undecided_fraction;
        fractions.push(result.undecided_fraction);
        let total: f64 =
            result.actions.iter().map(|a| a.best_fraction).sum::<f64>() + result.undecided_fraction;
        assert!((total - 1.0).abs() < 1e-12);
        // Hand value: soon is best on (0.5, 5/7), a fraction 3/7 of the range.
        let soon = outcome(&result, "soon").best_fraction;
        assert!(soon <= 3.0 / 7.0 + 1e-12 && soon >= 3.0 / 7.0 - result.undecided_fraction);
        assert_sound(&contract, &source, &result, &grid(0.5, 1.0, 400));
    }
    assert!((fractions[0] - 1.0).abs() < 1e-15, "one box cannot be decided");
    assert!(fractions[4] < fractions[1] && fractions[4] < 0.02, "{fractions:?}");
    let result = evaluate_preference_certified(&contract, &source, None, budget(513)).unwrap();
    assert_eq!(
        result.verdict,
        CertifiedVerdict::PreferenceDependent {
            certified_somewhere: vec!["soon".into(), "late".into()]
        }
    );
    let coarse = evaluate_preference_certified(&contract, &source, None, budget(1)).unwrap();
    assert_eq!(
        coarse.verdict,
        CertifiedVerdict::Undetermined {
            candidates: vec!["soon".into(), "late".into()],
            undecided_fraction: 1.0
        }
    );
    assert_eq!(result.parameter_ids, vec!["d".to_owned()]);
    assert_eq!(result.assumptions, vec!["d-judgment".to_owned()]);
    assert_eq!(result.n_draws, 2);
}

// -------------------------------------------------------------------------------------------
// Breakpoint location: value = max(x0 - k, 0). `steady` pays 6 surely, `spread` pays 0 or 10.
// steady leads iff 6 - k > 5 - k / 2, i.e. k < 2; spread leads on (2, 9].
// -------------------------------------------------------------------------------------------

#[test]
fn breakpoint_location_switch_is_certified_on_each_side() {
    let value = P::maximum(P::difference(P::Attribute(0), P::Parameter(0)), P::Const(0.0));
    let contract = contract(
        model(1, vec![parameter("k", 0.0, 9.0)], vec![], value),
        vec![action("steady", vec![q("steady")]), action("spread", vec![q("spread")])],
        DecisionCriterion::PosteriorExpectedUtility,
        PreferencePolicy::RequireInvariantBestAction,
    );
    let source = law(&["steady", "spread"], &[&[6.0, 0.0], &[6.0, 10.0]], None);
    let result = evaluate_preference_certified(&contract, &source, None, budget(257)).unwrap();
    for (_, upper) in certified(&result, "steady") {
        assert!(upper <= 2.0 + 1e-12);
    }
    for (lower, _) in certified(&result, "spread") {
        assert!(lower >= 2.0 - 1e-12);
    }
    assert!(outcome(&result, "spread").best_fraction > 0.75);
    assert!(outcome(&result, "steady").best_fraction > 0.2);
    assert!(result.undecided_fraction < 0.01);
    assert!(assert_sound(&contract, &source, &result, &grid(0.0, 9.0, 450)) > 400);
    assert!(matches!(result.verdict, CertifiedVerdict::PreferenceDependent { .. }));
}

// -------------------------------------------------------------------------------------------
// Risk attitude: value = -exp(-r x0). `sure` pays 4, `gamble` pays 0 or 10 with equal weight.
// sure leads iff exp(-4 r) < (1 + exp(-10 r)) / 2; the indifference point lies in
// (0.08, 0.085) (by hand: g(0.08) < 0 < g(0.085) for g = (1 + e^{-10r})/2 - e^{-4r}).
// -------------------------------------------------------------------------------------------

fn risk_contract(policy: PreferencePolicy) -> PreferenceContract {
    let value = P::negate(P::exp(P::negate(P::product(P::Parameter(0), P::Attribute(0)))));
    contract(
        model(1, vec![parameter("r", 0.01, 1.0)], vec![], value),
        vec![action("sure", vec![q("sure")]), action("gamble", vec![q("gamble")])],
        DecisionCriterion::PosteriorExpectedUtility,
        policy,
    )
}

fn risk_law() -> DistributionArtifact {
    law(&["sure", "gamble"], &[&[4.0, 0.0], &[4.0, 10.0]], None)
}

fn sure_minus_gamble(r: f64) -> f64 {
    0.5 * (1.0 + (-10.0 * r).exp()) - (-4.0 * r).exp()
}

#[test]
fn exponential_risk_attitude_brackets_the_indifference_point() {
    assert!(sure_minus_gamble(0.08) < 0.0 && sure_minus_gamble(0.085) > 0.0);
    let contract = risk_contract(PreferencePolicy::RequireInvariantBestAction);
    let source = risk_law();
    let result = evaluate_preference_certified(&contract, &source, None, budget(257)).unwrap();
    for (_, upper) in certified(&result, "gamble") {
        assert!(upper <= 0.085, "gamble certified at r = {upper}");
    }
    for (lower, _) in certified(&result, "sure") {
        assert!(lower >= 0.08, "sure certified at r = {lower}");
    }
    // Closed-form rigor on a dense grid: the certified action is never strictly worse.
    for i in 0..=2000 {
        let r = 0.01 + 0.99 * f64::from(i) / 2000.0;
        for region in &result.regions {
            if inside(&region.lower, &region.upper, &[r]) {
                match &region.status {
                    RegionStatus::Best(a) if a == "sure" => assert!(sure_minus_gamble(r) >= 0.0),
                    RegionStatus::Best(_) => assert!(sure_minus_gamble(r) <= 0.0),
                    RegionStatus::Undecided { .. } => {}
                }
            }
        }
    }
    assert_eq!(
        result.verdict,
        CertifiedVerdict::PreferenceDependent {
            certified_somewhere: vec!["sure".into(), "gamble".into()]
        }
    );
    assert!(result.undecided_fraction < 0.01);
}

// -------------------------------------------------------------------------------------------
// Affine model: value = x0 - w x1. E[A] = 10 - 4 w, E[B] = 6 - w; A - B = 4 - 3 w.
// -------------------------------------------------------------------------------------------

fn affine_contract(
    upper: f64,
    criterion: DecisionCriterion,
    policy: PreferencePolicy,
) -> PreferenceContract {
    let value = P::difference(P::Attribute(0), P::product(P::Parameter(0), P::Attribute(1)));
    contract(
        model(2, vec![parameter("w", 0.0, upper)], vec![], value),
        vec![
            action("A", vec![q("a_gain"), q("a_cost")]),
            action("B", vec![q("b_gain"), q("b_cost")]),
        ],
        criterion,
        policy,
    )
}

fn affine_law() -> DistributionArtifact {
    law(
        &["a_gain", "a_cost", "b_gain", "b_cost"],
        &[&[9.0, 3.0, 6.0, 0.0], &[11.0, 5.0, 6.0, 2.0]],
        None,
    )
}

#[test]
fn affine_model_agrees_with_hand_computed_margins() {
    let source = affine_law();
    let utility = DecisionCriterion::PosteriorExpectedUtility;
    let invariant = affine_contract(1.0, utility, PreferencePolicy::RequireInvariantBestAction);
    let result = evaluate_preference_certified(&invariant, &source, None, budget(64)).unwrap();
    assert_eq!(result.verdict, CertifiedVerdict::NecessarilyBest("A".into()));
    assert_eq!(result.boxes_examined, 1, "an exact affine margin decides the declared box");
    assert!((outcome(&result, "A").best_fraction - 1.0).abs() < 1e-15);
    assert!(tight(outcome(&result, "A").value_bounds, 6.0, 10.0, 1e-9));
    assert!(tight(outcome(&result, "B").value_bounds, 5.0, 6.0, 1e-9));
    // One box: the worst value is bounded below over the box and above at its centre.
    let (low, high) = outcome(&result, "A").worst_case_bounds.unwrap();
    assert!(low <= 6.0 && low > 6.0 - 1e-9 && (high - 8.0).abs() < 1e-9);
    let (low, high) = outcome(&result, "B").worst_case_bounds.unwrap();
    assert!(low <= 5.0 && low > 5.0 - 1e-9 && (high - 5.5).abs() < 1e-9);
    assert!(tight(outcome(&result, "A").worst_case_regret_bounds, 0.0, 0.0, 1e-9));
    // B's worst-case regret `4 - 3 w` is 4 at `w = 0`, a corner of the decided box: the margin
    // there bounds it below, so both ends meet the hand value.
    assert!(tight(outcome(&result, "B").worst_case_regret_bounds, 4.0, 4.0, 1e-9));

    let maximin = affine_contract(1.0, utility, PreferencePolicy::Maximin);
    let result = evaluate_preference_certified(&maximin, &source, None, budget(64)).unwrap();
    assert_eq!(result.verdict, CertifiedVerdict::WorstCaseChoice("A".into()));
    let regret = affine_contract(1.0, utility, PreferencePolicy::MinimaxRegret);
    let result = evaluate_preference_certified(&regret, &source, None, budget(64)).unwrap();
    assert_eq!(result.verdict, CertifiedVerdict::MinimaxRegretChoice("A".into()));

    // A loss criterion reverses the order: B has the smaller expected loss on [0, 1].
    let loss = affine_contract(
        1.0,
        DecisionCriterion::PosteriorExpectedLoss,
        PreferencePolicy::RequireInvariantBestAction,
    );
    let result = evaluate_preference_certified(&loss, &source, None, budget(64)).unwrap();
    assert_eq!(result.verdict, CertifiedVerdict::NecessarilyBest("B".into()));
    assert!(tight(outcome(&result, "B").value_bounds, 5.0, 6.0, 1e-9));
    // The worst loss of B is its largest, 6, at w = 0.
    let (low, high) = outcome(&result, "B").worst_case_bounds.unwrap();
    assert!(encloses(Some((low, high)), 6.0) && high < 6.0 + 1e-9 && (low - 5.5).abs() < 1e-9);

    // Expected regret ranks like expected utility; per-draw regret of A is zero on [0, 1].
    let expected_regret = affine_contract(
        1.0,
        DecisionCriterion::ExpectedRegret,
        PreferencePolicy::RequireInvariantBestAction,
    );
    let result =
        evaluate_preference_certified(&expected_regret, &source, None, budget(64)).unwrap();
    assert_eq!(result.verdict, CertifiedVerdict::NecessarilyBest("A".into()));
    assert!(tight(outcome(&result, "A").value_bounds, 0.0, 0.0, 1e-9));
    assert!(tight(outcome(&result, "B").value_bounds, 1.0, 4.0, 1e-9));
}

// -------------------------------------------------------------------------------------------
// Non-expectation criteria on a two-draw law. U_A = (5 - 2w, 2), U_B = (3.2 - w/2, 1).
// -------------------------------------------------------------------------------------------

fn small_law_contract(
    criterion: DecisionCriterion,
    policy: PreferencePolicy,
) -> PreferenceContract {
    affine_contract(2.0, criterion, policy)
}

fn small_law() -> DistributionArtifact {
    law(
        &["a_gain", "a_cost", "b_gain", "b_cost"],
        &[&[5.0, 2.0, 3.2, 0.5], &[2.0, 0.0, 1.0, 0.0]],
        None,
    )
}

#[test]
fn threshold_probability_certificates_hold_on_a_dense_grid() {
    // P(U_A >= 3) = 0.5 on w <= 1, else 0; P(U_B >= 3) = 0.5 on w <= 0.4, else 0.
    let contract = small_law_contract(
        DecisionCriterion::ThresholdProbability { threshold: 3.0 },
        PreferencePolicy::RequireInvariantBestAction,
    );
    let source = small_law();
    let result = evaluate_preference_certified(&contract, &source, None, budget(257)).unwrap();
    assert!(certified(&result, "B").is_empty());
    let a = certified(&result, "A");
    assert!(!a.is_empty());
    for (lower, upper) in a {
        assert!(lower >= 0.4 - 1e-12 && upper <= 1.0 + 1e-12);
    }
    assert!(assert_sound(&contract, &source, &result, &grid(0.0, 2.0, 800)) > 200);
    assert!(matches!(result.verdict, CertifiedVerdict::Undetermined { .. }));
}

#[test]
fn quantile_certificates_hold_on_a_dense_grid() {
    // Q_0.75 is the larger draw: A = max(5 - 2w, 2), B = 3.2 - w/2; A leads iff w < 1.2.
    let contract = small_law_contract(
        DecisionCriterion::Quantile { p: 0.75 },
        PreferencePolicy::RequireInvariantBestAction,
    );
    let source = small_law();
    let result = evaluate_preference_certified(&contract, &source, None, budget(257)).unwrap();
    for (_, upper) in certified(&result, "A") {
        assert!(upper <= 1.2 + 1e-12);
    }
    for (lower, _) in certified(&result, "B") {
        assert!(lower >= 1.2 - 1e-12);
    }
    assert!(assert_sound(&contract, &source, &result, &grid(0.0, 2.0, 800)) > 700);
    assert_eq!(
        result.verdict,
        CertifiedVerdict::PreferenceDependent { certified_somewhere: vec!["A".into(), "B".into()] }
    );
}

#[test]
fn largest_regret_certificates_hold_on_a_dense_grid() {
    // Regret_A = max(0, 1.5w - 1.8), Regret_B = max(1, 1.8 - 1.5w); A leads iff w < 28/15.
    let contract =
        small_law_contract(DecisionCriterion::Regret, PreferencePolicy::RequireInvariantBestAction);
    let source = small_law();
    let result = evaluate_preference_certified(&contract, &source, None, budget(257)).unwrap();
    let switch = 28.0 / 15.0;
    for (_, upper) in certified(&result, "A") {
        assert!(upper <= switch + 1e-12);
    }
    for (lower, _) in certified(&result, "B") {
        assert!(lower >= switch - 1e-12);
    }
    assert!(assert_sound(&contract, &source, &result, &grid(0.0, 2.0, 800)) > 700);
    // Regret of B never falls below 1; its value enclosure says so.
    let (low, _) = outcome(&result, "B").value_bounds.unwrap();
    assert!(low <= 1.0 && low > 1.0 - 1e-9);
    assert_eq!(
        result.verdict,
        CertifiedVerdict::PreferenceDependent { certified_somewhere: vec!["A".into(), "B".into()] }
    );
}

// -------------------------------------------------------------------------------------------
// Relations
// -------------------------------------------------------------------------------------------

// -------------------------------------------------------------------------------------------
// Hard constraints
// -------------------------------------------------------------------------------------------

// -------------------------------------------------------------------------------------------
// Structures
// -------------------------------------------------------------------------------------------

// -------------------------------------------------------------------------------------------
// Refusals
// -------------------------------------------------------------------------------------------

// -------------------------------------------------------------------------------------------
// The set must hold a point before anything is chosen over it
// -------------------------------------------------------------------------------------------

// -------------------------------------------------------------------------------------------
// Equality relations
// -------------------------------------------------------------------------------------------

// -------------------------------------------------------------------------------------------
// Ties at a large utility scale
// -------------------------------------------------------------------------------------------

// -------------------------------------------------------------------------------------------
// Measure choices across structures
// -------------------------------------------------------------------------------------------

// -------------------------------------------------------------------------------------------
// Witnessed membership
// -------------------------------------------------------------------------------------------

// -------------------------------------------------------------------------------------------
// Measure points with cancellation
// -------------------------------------------------------------------------------------------
