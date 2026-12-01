//! An assumption-sensitivity surface consumed by a `DecisionContract`.
//!
//! Every expected value is derived by hand from the declared surfaces:
//!
//! * frozen surface: `gamma` in
//!   `{0, 1, 2}`, action A has utility `2 - gamma` (2, 1, 0) and action B has utility 1,
//!   so A leads at 0, they tie at 1 and B leads at 2;
//! * invariant surface: A is `5 - gamma` (5, 4, 3) against B = 1, so A leads everywhere;
//! * closed-form tipping: grid `{0, 0.5, 1.5, 2}`, A = `2 - gamma`, B = 1, so the
//!   difference `1 - gamma` is zero at `gamma = 1`, between the grid points 0.5 and 1.5;
//! * no robust action: an effect whose range is `[-1, 2]` at every `gamma` against a status
//!   quo of 0 (the best action depends on where the range sits), and three actions that
//!   each lead at one of three points.

use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_design::decision_contract::StructuralPolicy;
use antecedent_design::sensitivity_decision::{
    ActionUtility, AssumptionCoordinate, AssumptionRangeStatement,
    PointSupport,
    SamplingStatus, SensitivityArtifact, SensitivityDecisionSpec,
    SensitivityOutcome, SensitivityParts, SensitivityProvenance, SurfaceQuantity,
    UncertaintyRelationship, UtilityTerm, contract_from_artifact, evaluate_sensitivity_decision,
};
use antecedent_io_core::quantity_wire::ScientificQuantityWire;

fn scientific(name: &str, units: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: name.into(),
        variable_name: name.into(),
        role: QuantityRole::Outcome,
        units: units.into(),
        population_id: "target".into(),
        regime_id: "do(a=1)".into(),
        horizon: 0,
        functional_id: "sensitivity_surface".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn surface(name: &str, units: &str, lower: &[f64], upper: &[f64]) -> SurfaceQuantity {
    SurfaceQuantity {
        quantity: ScientificQuantityWire::from(&scientific(name, units)),
        lower: lower.to_vec(),
        upper: upper.to_vec(),
    }
}

fn point(name: &str, values: &[f64]) -> SurfaceQuantity {
    surface(name, "utils", values, values)
}

fn act(id: &str, quantity: &str) -> ActionUtility {
    ActionUtility { id: id.into(), utility: UtilityTerm::quantity(quantity) }
}

fn withheld() -> UncertaintyRelationship {
    UncertaintyRelationship {
        assumption_range: AssumptionRangeStatement {
            kind: "assumption_range".into(),
            interpretation: "assumption range; not a probability".into(),
        },
        identified_bound: None,
        sampling: SamplingStatus::Withheld {
            reason_code: "uncertainty_representation_insufficient".into(),
            detail: antecedent_core::reason_details::joint_sensitivity::NO_INTERVAL_METHOD.into(),
        },
    }
}

fn parts(
    grid: &[f64],
    quantities: Vec<SurfaceQuantity>,
    actions: Vec<ActionUtility>,
) -> SensitivityParts {
    let maximum = grid.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    SensitivityParts {
        coordinate: AssumptionCoordinate {
            id: "gamma".into(),
            scale: "sensitivity_parameter".into(),
            units: "dimensionless".into(),
            minimum: 0.0,
            maximum,
        },
        grid: grid.to_vec(),
        support: vec![PointSupport::Supported; grid.len()],
        quantities,
        actions,
        uncertainty: withheld(),
        provenance: SensitivityProvenance {
            source_kind: "supplied_surface".into(),
            query_binding: "sensitivity-test".into(),
            provider_snapshot: "snapshot-1".into(),
            source_regime: "regime:1".into(),
            method: "hand-derived surface".into(),
            causal_contract_id: "checked-contract".into(),
            decision_threshold: None,
            source_tipping: vec![],
        },
    }
}

fn invariant_policy() -> StructuralPolicy {
    StructuralPolicy::RequireInvariantBestAction
}

/// Evaluate the artifact's declared actions under the invariance policy.
fn evaluate(
    artifact: &SensitivityArtifact,
) -> antecedent_design::sensitivity_decision::SensitivityDecisionResult {
    let contract = contract_from_artifact(artifact, invariant_policy()).unwrap();
    evaluate_sensitivity_decision(&contract, artifact, &SensitivityDecisionSpec::default()).unwrap()
}

fn assert_close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 1e-12, "{actual} vs {expected}");
}

#[test]
fn tipping_coordinate_is_the_closed_form_crossing() {
    // 1 - gamma changes sign between 0.5 (+0.5) and 1.5 (-0.5); linear, so gamma* = 1.
    let artifact = SensitivityArtifact::new(parts(
        &[0.0, 0.5, 1.5, 2.0],
        vec![point("ua", &[2.0, 1.5, 0.5, 0.0]), point("ub", &[1.0, 1.0, 1.0, 1.0])],
        vec![act("A", "ua"), act("B", "ub")],
    ))
    .unwrap();
    let result = evaluate(&artifact);
    let SensitivityOutcome::AssumptionDependent { switch } = &result.outcome else {
        panic!("expected a switch, got {:?}", result.outcome);
    };
    assert_eq!(switch.from, vec!["A".to_owned()]);
    assert_eq!(switch.to, vec!["B".to_owned()]);
    assert_eq!((switch.lower, switch.upper, switch.exact), (0.5, 1.5, false));
    assert_close(switch.interpolated.unwrap(), 1.0);
    assert_eq!(artifact.decision_outcome(None).unwrap(), result.outcome);
}

