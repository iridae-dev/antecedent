//! Composition facade: a composed native-plus-external decision is built from real
//! artifacts, exported, and consumed independently. Hand-enumerated oracles:
//!
//! * joint decision over four equally likely rows: `risky = E[p * q] = 2`,
//!   `safe = max(3, 0) = 3`;
//! * point-only decision over `E[Y | do(a)] = 1 + 2a`: `wait` (reads `a = 0`) is
//!   `2 * 1 - 1 = 1`, `treat` (reads `a = 2`) is `2 * 5 - 1 = 9`.

use antecedent::analysis::composition::BundleBuilder;
use antecedent::analysis::composition_decision_terminal::{
    compile_decision_bundle_recomputation, consume_portable_decision_bundle_recomputation,
};
use antecedent_contract::{
    QuantityRole,
    ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_design::decision_artifact::{DecisionContractArtifact, DecisionResultArtifact};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, HardConstraint,
    StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_eval::evaluate_contract;
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;

fn outcome(variable: &str, regime: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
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

fn columns() -> Vec<ScientificQuantity> {
    vec![outcome("p", "do(a=1)"), outcome("q", "do(a=1)"), outcome("safe", "do(a=0)")]
}

fn source() -> DistributionArtifact {
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &columns(),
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
    let p = [1.0, 3.0, 2.0, 0.0];
    let q = [4.0, 0.0, 2.0, 6.0];
    let mut draws = Vec::new();
    for i in 0..4 {
        draws.extend([p[i], q[i], 3.0]);
    }
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [4, 3],
            weights: None,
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

fn contract() -> DecisionContract {
    let cols = columns();
    DecisionContract {
        actions: vec![
            DecisionAction {
                id: "risky".into(),
                kind: ActionKind::Intervention,
                inputs: vec![cols[0].clone(), cols[1].clone()],
                utility: UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(1)),
            },
            DecisionAction {
                id: "safe".into(),
                kind: ActionKind::Policy,
                inputs: vec![cols[2].clone()],
                utility: UtilityExpr::maximum(UtilityExpr::Input(0), UtilityExpr::Const(0.0)),
            },
        ],
        utility_units: "units".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![HardConstraint {
            id: "q-cap".into(),
            expr: UtilityExpr::Input(1),
            bound: 5.0,
            min_probability: 0.75,
            units: "units".into(),
            applies_to: vec!["risky".into()],
        }],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

struct Native {
    contract: Vec<u8>,
    distribution: Vec<u8>,
    result: Vec<u8>,
}

fn native() -> Native {
    let c = contract();
    let s = source();
    let result = evaluate_contract(&c, &s).unwrap();
    Native {
        contract: DecisionContractArtifact::new(c).unwrap().to_bytes("contract").unwrap(),
        distribution: s.to_bytes("distribution").unwrap(),
        result: DecisionResultArtifact::new(result, &s).to_bytes("result").unwrap(),
    }
}

fn native_builder(n: &Native, reverse: bool) -> BundleBuilder {
    let mut builder = BundleBuilder::new();
    let mut parts: Vec<(&str, &[u8])> =
        vec![("contract", &n.contract), ("distribution", &n.distribution), ("result", &n.result)];
    if reverse {
        parts.reverse();
    }
    for (id, bytes) in parts {
        builder.add_detected_artifact(Some(id), bytes).unwrap();
    }
    builder.connect("distribution", "result").unwrap();
    builder.connect("contract", "result").unwrap();
    builder
}

#[test]
fn live_decision_terminal_replays_from_an_embedded_bundle() {
    let native = native();
    let bundle = native_builder(&native, false).build().unwrap();
    let ctx = ExecutionContext::for_tests(77);
    let plan =
        compile_decision_bundle_recomputation(bundle.clone(), "result", contract(), source())
            .unwrap();
    let receipt = plan.execute(&ctx).unwrap();
    assert_eq!(receipt.dependencies.len(), 3);
    assert!(!receipt.decision_fingerprint.is_empty());
    let bytes = plan.export_portable(&receipt, &ctx).unwrap();
    let replay = consume_portable_decision_bundle_recomputation(
        &bytes,
        bundle.identity(),
        plan.lowered().identity(),
        &ctx,
    )
    .unwrap();
    assert_eq!(replay, receipt);
}

