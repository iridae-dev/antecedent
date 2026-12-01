//! Engineering tests of the surface `dirichlet_update_exact.rs` covers. `dirichlet_update_exact.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion,
    StructuralPolicy, UtilityExpr,
};
use antecedent_design::inverse_query::{
    Comparison, FeasibilityStatus, ForwardClaim, ForwardEvidence, GridScope, InverseConstraint,
    InverseQuery, SelectionRule, evaluate_inverse_query,
};
use antecedent_estimate::posterior_mean::{
    DirichletNamespace, PosteriorRequest, dirichlet_posterior_mean,
};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;

/// f64 rounding of a handful of operations on numbers of order one.
const TOLERANCE: f64 = 1e-12;

fn close(actual: f64, expected: f64, what: &str) {
    assert!((actual - expected).abs() <= TOLERANCE, "{what}: {actual} vs {expected}");
}

fn quantity(regime: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "y".into(),
        variable_name: "y".into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: "target".into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

/// Two weighted draws: action `Y` takes the values 0 and 2, action `ref` is the constant 1.
fn law(weights: &[f64]) -> DistributionArtifact {
    let columns = [quantity("do(a=A)"), quantity("do(a=B)")];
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
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [2, 2],
            weights: Some(weights.to_vec()),
            supported: None,
            calibration: DistributionCalibration::Exact,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        vec![0.0, 1.0, 2.0, 1.0],
    )
    .unwrap()
}

fn contract() -> DecisionContract {
    DecisionContract {
        actions: vec![
            DecisionAction {
                id: "Y".into(),
                kind: ActionKind::Intervention,
                inputs: vec![quantity("do(a=A)")],
                utility: UtilityExpr::Input(0),
            },
            DecisionAction {
                id: "ref".into(),
                kind: ActionKind::Intervention,
                inputs: vec![quantity("do(a=B)")],
                utility: UtilityExpr::Input(0),
            },
        ],
        utility_units: "units".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

fn posterior(weights: &[f64], concentration: f64, namespace: DirichletNamespace) -> Vec<f64> {
    dirichlet_posterior_mean(
        weights,
        PosteriorRequest::IndependentNormal { scale: concentration },
        namespace,
    )
    .unwrap()
}

fn inverse_report(
    namespace: DirichletNamespace,
    counts: &[f64],
    concentration: f64,
    target: f64,
    comparison: Comparison,
) -> (f64, FeasibilityStatus, Option<String>) {
    let mean = posterior(counts, concentration, namespace);
    let evidence = ForwardEvidence {
        point: Some(ForwardClaim::Law(Box::new(law(&mean)))),
        ..ForwardEvidence::default()
    };
    let query = InverseQuery {
        contract: contract(),
        grid_order: vec!["Y".into(), "ref".into()],
        grid_scope: GridScope::FiniteEnumeration,
        constraints: vec![InverseConstraint::TargetMean { target, comparison }],
        selection: SelectionRule::FirstInGridOrder,
        tolerance: 1e-12,
        max_evaluations: None,
    };
    let result = evaluate_inverse_query(&query, &evidence).unwrap();
    let report = &result.actions[0];
    assert_eq!(report.id, "Y");
    (report.point_values[0].value.unwrap(), report.point.unwrap(), result.selected)
}

#[test]
fn functional_inverse_selection_flips_where_the_update_flips_it() {
    // E[Y] = 2 (3 + c) / (4 + 2 c): 1.5 plug-in, 1.4 at c = 1/2, 4/3 at c = 1. Against the
    // target E[Y] >= 1.35 (the constant action `ref` has mean 1) the plug-in and c = 1/2
    // select Y while c = 1 selects nothing.
    let target = 1.35;
    let plug_in = inverse_report(
        DirichletNamespace::FunctionalInverse,
        &[1.0, 3.0],
        1e-12,
        target,
        Comparison::AtLeast,
    );
    assert_eq!(plug_in.2.as_deref(), Some("Y"));
    let half = inverse_report(
        DirichletNamespace::FunctionalInverse,
        &[1.0, 3.0],
        0.5,
        target,
        Comparison::AtLeast,
    );
    close(half.0, 1.4, "E at c = 1/2");
    assert_eq!(half.2.as_deref(), Some("Y"));
    let one = inverse_report(
        DirichletNamespace::FunctionalInverse,
        &[1.0, 3.0],
        1.0,
        target,
        Comparison::AtLeast,
    );
    close(one.0, 4.0 / 3.0, "E at c = 1");
    assert_eq!(one.2, None);
}

#[test]
fn finite_action_inverse_selection_flips_where_the_update_flips_it() {
    // Counts [3, 1]: plug-in E = 1/2, c = 1 gives 2 (1 + 1) / 6 = 2/3, c = 2 gives 3/4. Against
    // the target E[Y] >= 0.7 only c = 2 reaches the target, and the constant action `ref` (mean
    // 1) is then not selected because Y comes first in grid order.
    let target = 0.7;
    for (concentration, selected, mean) in
        [(1e-12, "ref", 0.5), (1.0, "ref", 2.0 / 3.0), (2.0, "Y", 0.75)]
    {
        let (value, _, picked) = inverse_report(
            DirichletNamespace::FiniteActionInverse,
            &[3.0, 1.0],
            concentration,
            target,
            Comparison::AtLeast,
        );
        close(value, mean, "forward value");
        // `ref` has mean 1 >= 0.7, so it is the selection whenever Y misses the target.
        assert_eq!(picked.as_deref(), Some(selected), "c = {concentration}");
    }
}

