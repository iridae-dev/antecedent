//! C3 node verifiers: every artifact kind a composition bundle embeds is decoded
//! through its own consumer, publishes binding facts read from the decoded
//! artifact, and is cross-checked against the nodes upstream of it.
//!
//! Hand-enumerated oracles:
//!
//! * joint decision: four equally likely rows, `risky = E[p * q] = (4 + 0 + 4 + 0) / 4
//!   = 2` and `safe = max(3, 0) = 3`;
//! * point-only decision: `E[Y | do(a)] = 1 + 2a`, so `wait` reads `a = 0` and has
//!   utility `2 * 1 - 1 = 1`, `treat` reads `a = 2` and has utility `2 * 5 - 1 = 9`;
//! * robust decision: structures `s1 = (a: 5, b: 3)` and `s2 = (a: 6, b: 2)`;
//! * ranking: the frozen guess decision, net values `3/20` and `1/40`.

use antecedent_contract::{
    QuantityRole,
    ScientificQuantity,
};
use antecedent_design::composition_bundle::{
    BundleLimits, BundleNode, ClaimLabel, CompositionBundle, ConsumedBundle, FACT_LAW, FACT_REQUIRES_LAW, FACT_SNAPSHOT, FACT_TRUST, LAW_JOINT, SuppliedSources,
};
use antecedent_design::composition_verifiers::{
    FACT_COORDINATES, FACT_REQUIRES_DISTRIBUTION,
    describe_artifact, detect_node_kind, standard_consumer,
};
use antecedent_design::decision_artifact::{
    DecisionContractArtifact, DecisionResultArtifact,
};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract,
    DecisionCriterion, HardConstraint, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_eval::evaluate_contract;
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9, "{a} != {b}");
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

fn embed(id: &str, bytes: &[u8]) -> BundleNode {
    let kind = detect_node_kind(bytes).expect("a bundle artifact kind");
    let identity = describe_artifact(kind, bytes).expect("the artifact decodes").identity;
    BundleNode::embedded(id, kind, &identity, bytes.to_vec())
}

fn edges(items: &[(&str, &str)]) -> Vec<(String, String)> {
    items.iter().map(|(a, b)| ((*a).to_owned(), (*b).to_owned())).collect()
}

fn run(
    nodes: Vec<BundleNode>,
    dependencies: &[(&str, &str)],
    supplied: &SuppliedSources,
) -> ConsumedBundle {
    let bundle =
        CompositionBundle::new(nodes, &edges(dependencies), &BundleLimits::default()).unwrap();
    let bytes = bundle.to_bytes("bundle", &BundleLimits::default()).unwrap();
    let consumed = standard_consumer()
        .consume(&bytes, &BundleLimits::default(), bundle.identity(), supplied)
        .unwrap();
    assert_eq!(consumed.identity(), bundle.identity());
    consumed
}

fn fact<'a>(consumed: &'a ConsumedBundle, id: &str, key: &str) -> Option<&'a str> {
    consumed.node(id).unwrap().facts.get(key).map(String::as_str)
}

// ---------------------------------------------------------------------------
// A joint law, a decision contract and its result
// ---------------------------------------------------------------------------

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

fn joint_columns() -> Vec<ScientificQuantity> {
    vec![outcome("p", "do(a=1)"), outcome("q", "do(a=1)"), outcome("safe", "do(a=0)")]
}

fn joint_source() -> DistributionArtifact {
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &joint_columns(),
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

fn joint_contract() -> DecisionContract {
    let cols = joint_columns();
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

struct Joint {
    contract: Vec<u8>,
    distribution: Vec<u8>,
    result: Vec<u8>,
}

fn joint() -> Joint {
    let contract = joint_contract();
    let source = joint_source();
    let result = evaluate_contract(&contract, &source).unwrap();
    Joint {
        contract: DecisionContractArtifact::new(contract).unwrap().to_bytes("contract").unwrap(),
        distribution: source.to_bytes("distribution").unwrap(),
        result: DecisionResultArtifact::new(result, &source).to_bytes("result").unwrap(),
    }
}

fn joint_nodes(j: &Joint) -> Vec<BundleNode> {
    vec![
        embed("contract", &j.contract),
        embed("distribution", &j.distribution),
        embed("result", &j.result),
    ]
}

const JOINT_EDGES: [(&str, &str); 2] = [("distribution", "result"), ("contract", "result")];

// ---------------------------------------------------------------------------
// An external response claim and a point-only decision over it
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn verifiers_joint_decision_verifies_every_node_and_reads_the_hand_computed_values() {
    let j = joint();
    let consumed = run(joint_nodes(&j), &JOINT_EDGES, &SuppliedSources::default());
    consumed.require_verified().unwrap();
    close(consumed.value("result", "risky.expected_utility").unwrap(), 2.0);
    close(consumed.value("result", "safe.expected_utility").unwrap(), 3.0);
    close(consumed.value("distribution", "n_draws").unwrap(), 4.0);
    // The mean of p over the four rows: (1 + 3 + 2 + 0) / 4.
    close(consumed.value("distribution", "mean.0").unwrap_or(f64::NAN), 1.5);
    assert_eq!(consumed.node("result").unwrap().claim_label, Some(ClaimLabel::JointDraw));

    // Facts come from the decoded artifacts.
    assert_eq!(fact(&consumed, "distribution", FACT_LAW), Some(LAW_JOINT));
    assert_eq!(fact(&consumed, "distribution", FACT_TRUST), Some("unverified"));
    assert_eq!(
        fact(&consumed, "distribution", FACT_SNAPSHOT),
        Some("enumeration-1|checked-contract")
    );
    assert_eq!(fact(&consumed, "result", FACT_SNAPSHOT), Some("enumeration-1|checked-contract"));
    // The product utility needs an aligned joint law, and the result inherits it.
    assert_eq!(fact(&consumed, "contract", FACT_REQUIRES_LAW), Some(LAW_JOINT));
    assert_eq!(fact(&consumed, "result", FACT_REQUIRES_LAW), Some(LAW_JOINT));
    assert_eq!(fact(&consumed, "result", FACT_REQUIRES_DISTRIBUTION), Some("true"));
    assert!(fact(&consumed, "contract", FACT_COORDINATES).is_some());

    // The identity of an embedded artifact is recomputed, and order does not matter.
    let mut reversed = joint_nodes(&j);
    reversed.reverse();
    let again = run(reversed, &JOINT_EDGES, &SuppliedSources::default());
    assert_eq!(again.identity(), consumed.identity());
}

// -- the robust decision ----------------------------------------------------------------

// -- sensitivity ------------------------------------------------------------------------

// -- the ranking ------------------------------------------------------------------------

