//! Adapters from claim types to decision inputs under a declared policy.
//! Expected values are enumerated by hand in each test.

use antecedent_contract::ScientificQuantity;
use antecedent_core::IdentifiedSet;
use antecedent_design::decision_adapters::{
    IdentifiedUtility, IdentifiedVerdict, evaluate_identified_sets,
};
use antecedent_design::decision_contract::{
    ActionKind, AdmissibilityRules, AdmissibleDecisionContract, DecisionAction, DecisionContract,
    DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_robustness::AtomSupport;
use antecedent_test_support::within;

const NEAR_TOLERANCE: f64 = 1e-12;

fn near(a: f64, b: f64) -> bool {
    within(a, b, NEAR_TOLERANCE)
}

mod common;

fn quantity(variable: &str, regime: &str) -> ScientificQuantity {
    ScientificQuantity { regime_id: regime.into(), ..common::quantity(variable) }
}

fn base(criterion: DecisionCriterion, policy: StructuralPolicy) -> DecisionContract {
    let action = |id: &str, variable: &str, regime: &str| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![quantity(variable, regime)],
        utility: UtilityExpr::Input(0),
    };
    DecisionContract {
        actions: vec![action("A", "a", "do(a=1)"), action("B", "b", "do(a=0)")],
        utility_units: "units".into(),
        criterion,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: policy,
    }
}

fn contract(
    criterion: DecisionCriterion,
    policy: StructuralPolicy,
    rules: AdmissibilityRules,
) -> AdmissibleDecisionContract {
    AdmissibleDecisionContract { contract: base(criterion, policy), rules }
}

fn plain(policy: StructuralPolicy) -> AdmissibleDecisionContract {
    contract(DecisionCriterion::PosteriorExpectedUtility, policy, AdmissibilityRules::default())
}

fn interval(id: &str, lower: f64, upper: f64) -> IdentifiedUtility {
    IdentifiedUtility {
        action_id: id.into(),
        utility: IdentifiedSet::try_new(lower, upper).unwrap(),
        hard_exclusions: vec![],
        support: AtomSupport::supported(),
    }
}

#[test]
fn adapter_partial_identification_gives_an_interval_per_action_with_conflicting_leaders() {
    // A in [2, 8], B in [4, 6]. The lower bound favors B (4 > 2), the upper bound
    // favors A (8 > 6); neither interval lies wholly above the other.
    let sets = [interval("A", 2.0, 8.0), interval("B", 4.0, 6.0)];
    let invariant = plain(StructuralPolicy::RequireInvariantBestAction);
    let result = evaluate_identified_sets(&invariant, &sets).unwrap();
    assert_eq!(result.actions[0].utility, (2.0, 8.0));
    assert_eq!(result.actions[1].utility, (4.0, 6.0));
    assert_eq!(result.lower_leader.as_deref(), Some("B"));
    assert_eq!(result.upper_leader.as_deref(), Some("A"));
    assert!(result.conflicting_leaders);
    assert!(result.actions.iter().all(|a| a.possibly_optimal && !a.necessarily_optimal));
    assert!(result.actions.iter().all(|a| a.dominated_by.is_empty()));
    assert_eq!(
        result.verdict,
        IdentifiedVerdict::NoNecessarilyBest { possibly_optimal: vec!["A".into(), "B".into()] }
    );
    // Regret over the sets: A loses at most 6 - 2 = 4 to B, B at most 8 - 4 = 4 to A.
    assert!(near(result.actions[0].max_regret.unwrap(), 4.0));
    assert!(near(result.actions[1].max_regret.unwrap(), 4.0));

    // Maximin: worst cases are 2 and 4, so B.
    let maximin = plain(StructuralPolicy::Maximin);
    let result = evaluate_identified_sets(&maximin, &sets).unwrap();
    assert_eq!(result.verdict, IdentifiedVerdict::WorstCaseChoice("B".into()));

    // Minimax regret ties at 4 and 4, so no action is named.
    let regret = contract(
        DecisionCriterion::Regret,
        StructuralPolicy::Maximin,
        AdmissibilityRules::default(),
    );
    let result = evaluate_identified_sets(&regret, &sets).unwrap();
    assert_eq!(result.verdict, IdentifiedVerdict::Tied(vec!["A".into(), "B".into()]));

    // Widen B to [3, 6]: B's regret is 8 - 3 = 5 and A's is 6 - 2 = 4, so A.
    let wider = [interval("A", 2.0, 8.0), interval("B", 3.0, 6.0)];
    let result = evaluate_identified_sets(&regret, &wider).unwrap();
    assert_eq!(result.verdict, IdentifiedVerdict::MinimaxRegretChoice("A".into()));
    assert!(near(result.actions[1].max_regret.unwrap(), 5.0));

    // Report only returns the intervals.
    let report = plain(StructuralPolicy::ReportOnly);
    let result = evaluate_identified_sets(&report, &sets).unwrap();
    assert_eq!(result.verdict, IdentifiedVerdict::ReportOnly);
}

