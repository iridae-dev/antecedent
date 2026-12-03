//! An affine image of an identified set, and an ordered-response chain law.
//!
//! The map `1 - 2x` sends `[-2, 3]` to `[-5, 5]`. The chain law is the marginal of the
//! enumerated binary structural model.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use std::collections::BTreeMap;

use antecedent::Study;
use antecedent::analysis::kernel_programs::bridge_images::{BridgeImageRequest, BridgeImageResult};
use antecedent_contract::bridge::{
    AssumptionKind, BridgeAssumption, BridgeContract, BridgeEndpoint, BridgeKind, BridgeMapping,
    BridgeScope, FixedBridgeDomain, IdentifiedSetSource, QuantityClass, ValueInterval, ValueKind,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{ExecutionContext, IdentifiedSet, SemanticDigest, VariableId};
use antecedent_estimate::ChainPatternLaw;
use antecedent_graph::{Admg, NodeRef};
use antecedent_identify::{
    ChainPartial, ChainRecoveryDecision, ChainRecoveryPlan, ChainRecoveryQuery,
    decide_chain_recovery,
};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn score(unit: &str, test: &'static str, product_name: &'static str, query: &str, values: &[f64]) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product_name);
    tally.bind_validation(
        &Construction {
            query: query.into(),
            graph_class: "NotApplicable".into(),
            structure: "fixed".into(),
            modality: "tabular".into(),
            inference: "Frequentist".into(),
            estimator: String::new(),
            interval_method: "none".into(),
            se_kind: String::new(),
            dependence: "iid".into(),
            posterior: String::new(),
            functional: String::new(),
            identification: "point".into(),
            reported_level: LEVEL,
            unit: Some(format!("capability\t{unit}")),
        },
        ScopeFacts {
            row_count: values.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values.to_vec(), true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

fn quantity(variable: &str, units: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: units.into(),
        population_id: "adults".into(),
        regime_id: "do(t=1)".into(),
        horizon: 0,
        functional_id: "average_effect".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

#[doc = "antecedent-measurement-group 2118 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.identified_set_bridge scientific_bridge.typed_bridges.point.1 cov.identified_set_image.not_applicable.frequentist.none.l95.identified_set_matches_the_affine_image.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn identified_set_matches_the_affine_image() {
    let bridge = BridgeContract {
        kind: BridgeKind::SurrogateTerminalOutcome,
        source: BridgeEndpoint {
            quantity: quantity("trial:biomarker", "mmol_per_l"),
            class: QuantityClass::SurrogateEndpoint,
        },
        target: BridgeEndpoint {
            quantity: quantity("trial:survival", "log_hazard"),
            class: QuantityClass::TerminalOutcome,
        },
        source_value: ValueKind::IdentifiedSet,
        target_value: ValueKind::IdentifiedSet,
        evidence_scope: BridgeScope { population_id: "adults".into(), regime_id: "do(t=1)".into() },
        mapping: BridgeMapping::Affine { intercept: 1.0, slope: -2.0 },
        assumptions: vec![BridgeAssumption {
            id: "validation".into(),
            kind: AssumptionKind::SurrogateValidation,
            statement: "the surrogate is validated at the trial level".into(),
            evidence: Some("meta-analysis:ckd-2024".into()),
        }],
        transport: None,
        mapping_uncertainty: None,
        source_dependence: None,
        estimand_bridge: None,
    };
    let source = IdentifiedSetSource {
        quantity: bridge.source.quantity.clone(),
        set: IdentifiedSet::try_new(-2.0, 3.0).unwrap(),
        claim_identity: SemanticDigest::from_bytes([91; 32]),
    };
    let ctx = ExecutionContext::for_tests(9);
    let result = Study::compile_bridge_image(
        BridgeImageRequest::IdentifiedSet {
            bridge: Box::new(bridge),
            source,
            domain: FixedBridgeDomain(ValueInterval { low: -3.0, high: 4.0 }),
        },
        &ctx,
    )
    .unwrap()
    .execute(&ctx)
    .unwrap();
    let BridgeImageResult::IdentifiedSet(bounds) = result else {
        panic!("the request is an identified-set image");
    };
    let got = [bounds.set.lower, bounds.set.upper];
    let want = [-5.0, 5.0];
    assert!((got[0] - want[0]).abs() < 1e-12 && (got[1] - want[1]).abs() < 1e-12, "{got:?}");
    score(
        "propagation_chain.identified_set_bridge",
        "identified_set_matches_the_affine_image",
        "scientific_bridge.typed_bridges.point.1",
        "IdentifiedSetImage",
        &got,
    );
}

/// Pattern law and target joint of the enumerated binary chain, head on axis 0, dependent tail.
fn enumerated_chain() -> (ChainPatternLaw, [[f64; 2]; 2]) {
    let head = 0;
    let mut both = [[0.0; 2]; 2];
    let mut only = [[0.0; 2]; 2];
    let mut neither = 0.0;
    let mut truth = [[0.0; 2]; 2];
    for cell in 0..16usize {
        let x = [(cell >> 3) & 1, (cell >> 2) & 1];
        let r = [(cell >> 1) & 1, cell & 1];
        let p_x1 = if x[0] == 1 { 0.37 } else { 0.63 };
        let p_x2_one = if x[0] == 1 { 0.7 } else { 0.2 };
        let p_x2 = if x[1] == 1 { p_x2_one } else { 1.0 - p_x2_one };
        let p_head = if r[head] == 1 { 0.65 } else { 0.35 };
        let tail_one = [[0.4, 0.55], [0.3, 0.8]][r[head]][x[head]];
        let p_tail = if r[1] == 1 { tail_one } else { 1.0 - tail_one };
        let mass = p_x1 * p_x2 * p_head * p_tail;
        truth[x[0]][x[1]] += mass;
        match (r[0], r[1]) {
            (1, 1) => both[x[0]][x[1]] += mass,
            (1, 0) => only[0][x[0]] += mass,
            (0, 1) => only[1][x[1]] += mass,
            _ => neither += mass,
        }
    }
    (ChainPatternLaw::new(both, only[0], only[1], neither).unwrap(), truth)
}

fn recovery_plan() -> ChainRecoveryPlan {
    let ids = [0, 1, 2, 3, 4, 5];
    let [x1, x2, r1, r2, p1, p2] = ids;
    let edges = [(x1, x2), (x1, p1), (r1, p1), (x2, p2), (r2, p2), (r1, r2), (x1, r2)];
    let mut graph = Admg::empty();
    let mut dense = BTreeMap::new();
    for raw in ids {
        let id = graph.add_node(NodeRef::Static(VariableId::from_raw(raw))).unwrap();
        dense.insert(raw, id);
    }
    for (a, b) in edges {
        graph.insert_directed(dense[&a], dense[&b]).unwrap();
    }
    let v = VariableId::from_raw;
    let query = ChainRecoveryQuery {
        first: ChainPartial { variable: v(x1), response: v(r1), proxy: v(p1) },
        second: ChainPartial { variable: v(x2), response: v(r2), proxy: v(p2) },
    };
    match decide_chain_recovery(&graph, &query, &ExecutionContext::for_tests(1)).unwrap() {
        ChainRecoveryDecision::Recovered(plan) => *plan,
        ChainRecoveryDecision::NonRecoverable(_) => panic!("the dependent chain is recoverable"),
    }
}

#[doc = "antecedent-measurement-group 2119 once"]
#[doc = "antecedent-measurement-assay capability:structural.chain_observation_recovery chain_observation_recovery.1 cov.chain_observation.not_applicable.frequentist.none.l95.chain_recovery_matches_the_enumerated_joint.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn chain_recovery_matches_the_enumerated_joint() {
    let (observed, truth) = enumerated_chain();
    let ctx = ExecutionContext::for_tests(1);
    let recovered = Study::compile_chain_observation_recovery(recovery_plan(), observed, &ctx)
        .unwrap()
        .evaluate(&ctx)
        .unwrap();
    let got = [
        recovered.cells()[0][0],
        recovered.cells()[0][1],
        recovered.cells()[1][0],
        recovered.cells()[1][1],
    ];
    let want = [truth[0][0], truth[0][1], truth[1][0], truth[1][1]];
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-12), "{got:?} vs {want:?}");
    score(
        "structural.chain_observation_recovery",
        "chain_recovery_matches_the_enumerated_joint",
        "chain_observation_recovery.1",
        "ChainObservation",
        &got,
    );
}
