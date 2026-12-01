//! Known-truth inverse decision queries on hand-enumerated finite laws.
//!
//! Ordered actions `a0, a1, a2` have outcome laws Bernoulli(1/4, 1/2, 3/4),
//! realized as four equiprobable aligned rows:
//!
//! ```text
//! row   y(a0)  y(a1)  y(a2)
//!  0      1      1      1
//!  1      0      1      1
//!  2      0      0      1
//!  3      0      0      0
//! ```
//!
//! `E[Y]` and `P(Y >= 1)` are `1/4, 1/2, 3/4`. Under the engine's left-inverse
//! quantile the median `inf { x : F(x) >= 1/2 }` is `0, 0, 1`: `F_a1(0) = 1/2`
//! reaches the level exactly, so a1's median is 0, not 1/2 or 1.

use antecedent_contract::ScientificQuantity;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion,
    StructuralPolicy, UtilityExpr,
};
use antecedent_design::inverse_query::{
    Comparison, FeasibilityStatus, ForwardClaim,
    ForwardEvidence, GridScope, InverseConstraint, InverseQuery, SelectionRule, evaluate_inverse_query,
};
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;

use FeasibilityStatus::{
    Feasible, Infeasible,
};
use antecedent_test_support::within;

const NEAR_TOLERANCE: f64 = 1e-9;

fn near(a: f64, b: f64) -> bool {
    within(a, b, NEAR_TOLERANCE)
}

const REGIMES: [&str; 3] = ["do(a=0)", "do(a=1)", "do(a=2)"];
const IDS: [&str; 3] = ["a0", "a1", "a2"];
const A0: [f64; 4] = [1.0, 0.0, 0.0, 0.0];
const A1: [f64; 4] = [1.0, 1.0, 0.0, 0.0];
const A2: [f64; 4] = [1.0, 1.0, 1.0, 0.0];

mod common;

fn quantity(variable: &str, regime: &str, functional: &str) -> ScientificQuantity {
    ScientificQuantity {
        regime_id: regime.into(),
        functional_id: functional.into(),
        ..common::quantity(variable)
    }
}

fn artifact(
    columns: &[(ScientificQuantity, Vec<f64>)],
    alignment: DrawAlignment,
    supported: Option<Vec<bool>>,
) -> DistributionArtifact {
    let quantities: Vec<ScientificQuantity> = columns.iter().map(|(q, _)| q.clone()).collect();
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &quantities,
        alignment,
        DistributionProvenance {
            source_id: "enumerated".into(),
            provider_id: "exact-law".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "enumeration-1".into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .unwrap();
    let rows = columns[0].1.len();
    let mut draws = Vec::with_capacity(rows * columns.len());
    for row in 0..rows {
        for (_, values) in columns {
            draws.push(values[row]);
        }
    }
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [rows, columns.len()],
            weights: None,
            supported,
            calibration: DistributionCalibration::Exact,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .unwrap()
}

fn law_with(a1: &[f64]) -> DistributionArtifact {
    let columns = [
        (quantity("y", REGIMES[0], "outcome"), A0.to_vec()),
        (quantity("y", REGIMES[1], "outcome"), a1.to_vec()),
        (quantity("y", REGIMES[2], "outcome"), A2.to_vec()),
    ];
    artifact(&columns, DrawAlignment::Joint, None)
}

fn bernoulli_law() -> DistributionArtifact {
    law_with(&A1)
}

fn contract_with(functional: &str) -> DecisionContract {
    DecisionContract {
        actions: IDS
            .iter()
            .zip(REGIMES)
            .map(|(id, regime)| DecisionAction {
                id: (*id).into(),
                kind: ActionKind::Intervention,
                inputs: vec![quantity("y", regime, functional)],
                utility: UtilityExpr::Input(0),
            })
            .collect(),
        utility_units: "units".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

fn query_on(
    contract: DecisionContract,
    grid: &[&str],
    constraints: Vec<InverseConstraint>,
) -> InverseQuery {
    InverseQuery {
        contract,
        grid_order: grid.iter().map(|id| (*id).to_owned()).collect(),
        grid_scope: GridScope::FiniteEnumeration,
        constraints,
        selection: SelectionRule::FirstInGridOrder,
        tolerance: 1e-12,
        max_evaluations: None,
    }
}

fn query(grid: &[&str], constraints: Vec<InverseConstraint>) -> InverseQuery {
    query_on(contract_with("outcome"), grid, constraints)
}

fn point(law: DistributionArtifact) -> ForwardEvidence {
    ForwardEvidence { point: Some(ForwardClaim::Law(Box::new(law))), ..ForwardEvidence::default() }
}

fn mean_at_least(target: f64) -> InverseConstraint {
    InverseConstraint::TargetMean { target, comparison: Comparison::AtLeast }
}

fn points(result: &antecedent_design::inverse_query::InverseResult) -> Vec<FeasibilityStatus> {
    result.actions.iter().map(|a| a.point.unwrap()).collect()
}

#[test]
fn target_mean_constraint_on_a_finite_law() {
    let result =
        evaluate_inverse_query(&query(&IDS, vec![mean_at_least(0.5)]), &point(bernoulli_law()))
            .unwrap();
    // Means by hand: 1/4, 2/4, 3/4.
    for (action, expected) in result.actions.iter().zip([0.25, 0.5, 0.75]) {
        assert!(near(action.point_values[0].value.unwrap(), expected));
    }
    assert_eq!(points(&result), vec![Infeasible, Feasible, Feasible]);
    assert_eq!(result.selected.as_deref(), Some("a1"), "least action reaching the mean");
    assert!(result.selection_certified);
}

