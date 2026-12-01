//! Acceptance evidence for the decision contract, decision functionals and
//! structural decision policy.
//!
//! Every expected number below is enumerated by hand from the frozen text of
//! `assurance/support/capability_records.toml`, never read back from the code under test.

use antecedent_contract::ScientificQuantity;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion,
    DecisionFunctional, HardConstraint, SourceRepresentation, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_eval::{
    Verdict, evaluate_contract, evaluate_functional,
};
use antecedent_design::decision_structural::{
    AtomEvidence, StructuralAtom, StructuralVerdict,
    evaluate_structural,
};
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;
use antecedent_test_support::within;

const NEAR_TOLERANCE: f64 = 1e-12;

fn near(a: f64, b: f64) -> bool {
    within(a, b, NEAR_TOLERANCE)
}

// ---------------------------------------------------------------------------
// Shared builders
// ---------------------------------------------------------------------------

mod common;

fn quantity(variable: &str, regime: &str, functional: &str) -> ScientificQuantity {
    ScientificQuantity {
        regime_id: regime.into(),
        functional_id: functional.into(),
        ..common::quantity(variable)
    }
}

fn identity(columns: &[ScientificQuantity], alignment: DrawAlignment) -> DistributionIdentity {
    DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        columns,
        alignment,
        DistributionProvenance {
            source_id: "enumerated".into(),
            provider_id: "exact-law".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "enumeration-1".into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .unwrap()
}

/// An exact finite law: each row is one realization of every column.
fn law(
    columns: &[ScientificQuantity],
    alignment: DrawAlignment,
    weights: Option<Vec<f64>>,
    rows: &[&[f64]],
) -> DistributionArtifact {
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity: identity(columns, alignment),
            axes: ["draw".into(), "quantity".into()],
            shape: [rows.len(), columns.len()],
            weights,
            supported: None,
            calibration: DistributionCalibration::Exact,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        rows.concat(),
    )
    .unwrap()
}

fn action(id: &str, inputs: Vec<ScientificQuantity>, utility: UtilityExpr) -> DecisionAction {
    DecisionAction { id: id.into(), kind: ActionKind::Intervention, inputs, utility }
}

fn contract_of(
    actions: Vec<DecisionAction>,
    criterion: DecisionCriterion,
    constraints: Vec<HardConstraint>,
    structural_policy: StructuralPolicy,
) -> DecisionContract {
    DecisionContract {
        actions,
        utility_units: "units".into(),
        criterion,
        constraints,
        target_population: "target".into(),
        horizon: 0,
        structural_policy,
    }
}

// ---------------------------------------------------------------------------
// Fresh-process consumer plumbing
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Decision contract: actions A and B, joint states (0,2) and (2,0), utility x*y for A, 1 for B
// ---------------------------------------------------------------------------

fn admissibility_columns() -> Vec<ScientificQuantity> {
    vec![
        quantity("x", "do(a=A)", "outcome"),
        quantity("y", "do(a=A)", "outcome"),
        quantity("k", "do(a=B)", "outcome"),
    ]
}

/// Rows `(x, y)` = `(0, 2)` and `(2, 0)`, equally weighted; `k` is an arbitrary
/// 5 that B's constant utility ignores.
fn admissibility_source() -> DistributionArtifact {
    law(&admissibility_columns(), DrawAlignment::Joint, None, &[&[0.0, 2.0, 5.0], &[2.0, 0.0, 5.0]])
}

fn admissibility_contract(constraints: Vec<HardConstraint>) -> DecisionContract {
    let c = admissibility_columns();
    contract_of(
        vec![
            action(
                "A",
                vec![c[0].clone(), c[1].clone()],
                UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(1)),
            ),
            // The constant 1: `1 + 0 * k` is 1 whatever k is.
            action(
                "B",
                vec![c[2].clone()],
                UtilityExpr::sum(
                    UtilityExpr::Const(1.0),
                    UtilityExpr::product(UtilityExpr::Const(0.0), UtilityExpr::Input(0)),
                ),
            ),
        ],
        DecisionCriterion::PosteriorExpectedUtility,
        constraints,
        StructuralPolicy::ReportOnly,
    )
}

#[test]
fn two_actions_nonlinear_utility_joint_rows_choose_b() {
    let result =
        evaluate_contract(&admissibility_contract(vec![]), &admissibility_source()).unwrap();
    // A: x*y = 0*2 = 0 and 2*0 = 0, so E[U_A] = 0. B: the constant 1.
    assert!(near(result.actions[0].expected_utility, 0.0));
    assert!(near(result.actions[1].expected_utility, 1.0));
    assert!(result.actions.iter().all(|a| a.admissible && a.exclusions.is_empty()));
    assert_eq!(result.verdict, Verdict::UniquelyOptimal("B".into()));
    // B is best in every row, so perfect information adds nothing: 1 - 1 = 0.
    assert!(near(result.evpi.unwrap(), 0.0));
    // A loses 1 in each row; B never loses.
    assert!(near(result.actions[0].expected_regret.unwrap(), 1.0));
    assert!(near(result.actions[1].expected_regret.unwrap(), 0.0));

    // The same marginals paired by independent means would give E[x]E[y] = 1 and
    // a tie; only the joint rows give 0.
    let marginal_mean_product = f64::midpoint(0.0, 2.0) * f64::midpoint(2.0, 0.0);
    assert!(near(marginal_mean_product, 1.0));
    assert!(!near(result.actions[0].expected_utility, marginal_mean_product));
}

// ---------------------------------------------------------------------------
// Decision functionals: finite law, mass 1/4 at 0 and 3/4 at 2
// ---------------------------------------------------------------------------

fn functional_columns(functional: &str) -> Vec<ScientificQuantity> {
    vec![quantity("y", "do(a=A)", functional), quantity("k", "do(a=B)", functional)]
}

/// `P(Y = 0) = 1/4` and `P(Y = 2) = 3/4`, as raw weights 1 and 3.
fn functional_source() -> DistributionArtifact {
    law(
        &functional_columns("outcome"),
        DrawAlignment::Joint,
        Some(vec![1.0, 3.0]),
        &[&[0.0, 1.0], &[2.0, 1.0]],
    )
}

/// `Y`, `Y * Y` (for the variance identity) and a reference action.
fn actions(functional: &str) -> Vec<DecisionAction> {
    let c = functional_columns(functional);
    vec![
        action("Y", vec![c[0].clone()], UtilityExpr::Input(0)),
        action(
            "Y2",
            vec![c[0].clone()],
            UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(0)),
        ),
        action("ref", vec![c[1].clone()], UtilityExpr::Input(0)),
    ]
}

fn functional_contract(criterion: DecisionCriterion) -> DecisionContract {
    contract_of(actions("outcome"), criterion, vec![], StructuralPolicy::ReportOnly)
}

#[test]
fn positive_expectation_and_variance_identity_on_the_finite_law() {
    let result = evaluate_contract(
        &functional_contract(DecisionCriterion::PosteriorExpectedUtility),
        &functional_source(),
    )
    .unwrap();
    // E[Y] = 0 * 1/4 + 2 * 3/4 = 3/2 and E[Y^2] = 0 * 1/4 + 4 * 3/4 = 3.
    let mean = result.actions[0].expected_utility;
    let second_moment = result.actions[1].expected_utility;
    assert!(near(mean, 1.5));
    assert!(near(second_moment, 3.0));
    // The identity route: Var(Y) = E[Y^2] - E[Y]^2 = 3 - 9/4 = 3/4.
    let identity_variance = second_moment - mean * mean;
    assert!(near(identity_variance, 0.75));
    // An exact law carries no sampling error.
    assert!(near(result.actions[0].standard_error.unwrap(), 0.0));

    // The direct evaluators agree with the hand enumeration and the identity.
    let contract = functional_contract(DecisionCriterion::PosteriorExpectedUtility);
    let expectation =
        evaluate_functional(&contract, "Y", DecisionFunctional::Expectation, &functional_source())
            .unwrap();
    assert!(near(expectation.value, 1.5));
    assert!(near(expectation.standard_error.unwrap(), 0.0));
    assert_eq!(expectation.source_mode.representation, SourceRepresentation::JointDraws);
    let utility = evaluate_functional(
        &contract,
        "Y",
        DecisionFunctional::ExpectedUtility,
        &functional_source(),
    )
    .unwrap();
    assert!(near(utility.value, 1.5));
    let variance =
        evaluate_functional(&contract, "Y", DecisionFunctional::Variance, &functional_source())
            .unwrap();
    assert!(near(variance.value, 0.75));
    assert!(near(variance.value, identity_variance));
    // E[Y^2] = 3 through the direct route as well.
    let squared =
        evaluate_functional(&contract, "Y2", DecisionFunctional::Expectation, &functional_source())
            .unwrap();
    assert!(near(squared.value, 3.0));
}

// ---------------------------------------------------------------------------
// Structural decision policy: two structural atoms, utilities A = (2, -1) and B = (0, 1), no probabilities
// ---------------------------------------------------------------------------

fn structural_columns() -> Vec<ScientificQuantity> {
    vec![quantity("a", "do(a=1)", "outcome"), quantity("b", "do(a=0)", "outcome")]
}

/// One structure's exact law: A's and B's payoffs in two equal rows.
fn structural_law(a: f64, b: f64) -> Box<DistributionArtifact> {
    Box::new(law(&structural_columns(), DrawAlignment::Joint, None, &[&[a, b], &[a, b]]))
}

fn atom(id: &str, probability: Option<f64>, evidence: AtomEvidence) -> StructuralAtom {
    StructuralAtom { id: id.into(), probability, evidence }
}

fn evaluated(id: &str, probability: Option<f64>, a: f64, b: f64) -> StructuralAtom {
    atom(id, probability, AtomEvidence::Evaluated(structural_law(a, b)))
}

/// Atom `s1` has utilities `(A, B) = (2, 0)`, atom `s2` has `(-1, 1)`.
fn atoms() -> [StructuralAtom; 2] {
    [evaluated("s1", None, 2.0, 0.0), evaluated("s2", None, -1.0, 1.0)]
}

fn structural_contract(criterion: DecisionCriterion, policy: StructuralPolicy) -> DecisionContract {
    let c = structural_columns();
    contract_of(
        vec![
            action("A", vec![c[0].clone()], UtilityExpr::Input(0)),
            action("B", vec![c[1].clone()], UtilityExpr::Input(0)),
        ],
        criterion,
        vec![],
        policy,
    )
}

#[test]
fn positive_maximin_chooses_b_with_worst_cases_zero_against_minus_one() {
    let policies = [
        (DecisionCriterion::PosteriorExpectedUtility, StructuralPolicy::Maximin),
        (DecisionCriterion::MaximinOverStructures, StructuralPolicy::ReportOnly),
    ];
    for (criterion, policy) in policies {
        let result =
            evaluate_structural(&structural_contract(criterion, policy), &atoms()).unwrap();
        assert_eq!(result.verdict, StructuralVerdict::WorstCaseChoice("B".into()));
        // A: (2, -1) has minimum -1; B: (0, 1) has minimum 0.
        assert_eq!(result.actions[0].per_atom, vec![Some(2.0), Some(-1.0)]);
        assert_eq!(result.actions[1].per_atom, vec![Some(0.0), Some(1.0)]);
        assert_eq!(result.actions[0].range, Some((-1.0, 2.0)));
        assert_eq!(result.actions[1].range, Some((0.0, 1.0)));
        // No genuine probabilities: no weighted value and no masses.
        assert!(result.actions.iter().all(|a| a.weighted_value.is_none()));
        assert!(result.evaluated_mass.is_none() && result.unevaluated_mass.is_none());
    }
}

