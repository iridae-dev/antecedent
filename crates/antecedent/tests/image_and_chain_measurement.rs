//! An affine image of an identified set, and an ordered-response chain law.
//!
//! The map `1 - 2x` sends `[-2, 3]` to `[-5, 5]`. The chain law is the marginal of the
//! enumerated binary structural model.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::collections::BTreeMap;

use antecedent::Study;
use antecedent::analysis::kernel_programs::bridge_images::{
    BridgeImageRequest, BridgeImageResult, JointOutcomeMap, JointOutcomeTerm, PosteriorAffineBridge,
};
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
use antecedent_io::bridge_interval_decision::ThresholdVerdict;
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;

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

// ---------------------------------------------------------------------------------------------
// Joint outcome image, posterior affine bridge and interval threshold
// ---------------------------------------------------------------------------------------------

/// A weighted joint table over `quantities`, one row per entry of `rows`.
fn weighted_table(
    semantic: DistributionMeaningWire,
    quantities: &[ScientificQuantity],
    rows: &[&[f64]],
    weights: Vec<f64>,
) -> DistributionArtifact {
    let identity = DistributionIdentity::new(
        semantic,
        quantities,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "study-1".into(),
            provider_id: "posterior.provider".into(),
            rng_id: "seed:11".into(),
            snapshot_id: "snapshot-1".into(),
            causal_contract_id: "contract-1".into(),
        },
    )
    .unwrap();
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [rows.len(), quantities.len()],
            weights: Some(weights),
            supported: None,
            calibration: DistributionCalibration::NotMeasured,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        rows.concat(),
    )
    .unwrap()
}

/// A surrogate-to-terminal bridge of `value` through `mapping`, with no transport and no
/// declared mapping uncertainty.
fn affine_bridge(mapping: BridgeMapping, value: ValueKind) -> BridgeContract {
    BridgeContract {
        kind: BridgeKind::SurrogateTerminalOutcome,
        source: BridgeEndpoint {
            quantity: quantity("trial:biomarker", "mmol_per_l"),
            class: QuantityClass::SurrogateEndpoint,
        },
        target: BridgeEndpoint {
            quantity: quantity("trial:survival", "log_hazard"),
            class: QuantityClass::TerminalOutcome,
        },
        source_value: value,
        target_value: value,
        evidence_scope: BridgeScope { population_id: "adults".into(), regime_id: "do(t=1)".into() },
        mapping,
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
    }
}

#[doc = "antecedent-measurement-group 2539 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.joint_outcome_bridge chain_measurement.joint_outcome_bridge.1 cov.joint_outcome_bridge.not_applicable.frequentist.none.l95.joint_outcome_bridge_maps_each_weighted_row.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_outcome_bridge_maps_each_weighted_row() {
    antecedent::evidence_unit!("capability", "propagation_chain.joint_outcome_bridge");
    // Rows (x0, x1) at weights 2, 1, 3; `total = (1 + x0) + 2 x1` and `difference = x0 - x1`.
    let rows: [[f64; 2]; 3] = [[1.0, 3.0], [2.0, 2.0], [4.0, 1.0]];
    let weights = [2.0, 1.0, 3.0];
    let inputs = [quantity("trial:biomarker", "mmol_per_l"), quantity("trial:cost", "usd")];
    let source = weighted_table(
        DistributionMeaningWire::EmpiricalOutcome,
        &inputs,
        &[&rows[0], &rows[1], &rows[2]],
        weights.to_vec(),
    );
    let term = |input: usize, output: &str, intercept: f64, slope: f64| {
        let mut declaration =
            affine_bridge(BridgeMapping::Affine { intercept, slope }, ValueKind::JointOutcomeLaw);
        declaration.source.quantity = inputs[input].clone();
        declaration.target.quantity = quantity(output, "log_hazard");
        JointOutcomeTerm {
            contract: declaration,
            domain: FixedBridgeDomain(ValueInterval { low: 0.0, high: 5.0 }),
        }
    };
    let map = JointOutcomeMap {
        outputs: vec![
            vec![term(1, "total", 0.0, 2.0), term(0, "total", 1.0, 1.0)],
            vec![term(0, "difference", 0.0, 1.0), term(1, "difference", 0.0, -1.0)],
        ],
    };
    let ctx = ExecutionContext::for_tests(91);
    let result =
        Study::compile_bridge_image(BridgeImageRequest::JointOutcomes { map, source }, &ctx)
            .unwrap()
            .execute(&ctx)
            .unwrap();
    let BridgeImageResult::JointOutcomes(image) = result else {
        panic!("the request is a joint outcome image");
    };
    let mut want = Vec::new();
    for [x0, x1] in rows {
        want.extend([(1.0 + x0) + 2.0 * x1, x0 - x1]);
    }
    let weight_total: f64 = weights.iter().sum();
    let mean_difference: f64 =
        rows.iter().zip(weights).map(|([x0, x1], w)| w * (x0 - x1)).sum::<f64>() / weight_total;
    let mut got = image.distribution.draws().to_vec();
    let published_mean = image.distribution.mean(1).unwrap();
    let passed = got.len() == want.len()
        && got.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-12)
        && image.distribution.metadata().weights.as_deref().is_some_and(|published| {
            published.len() == weights.len()
                && published
                    .iter()
                    .zip(&weights)
                    .all(|(a, b)| antecedent_test_support::bits_eq(*a, *b))
        })
        && (published_mean - mean_difference).abs() < 1e-12
        && (mean_difference - 5.0 / 6.0).abs() < 1e-12;
    assert!(passed, "{got:?} against {want:?}, mean {published_mean}");
    got.push(published_mean);
    score(
        "propagation_chain.joint_outcome_bridge",
        "joint_outcome_bridge_maps_each_weighted_row",
        "chain_measurement.joint_outcome_bridge.1",
        "JointOutcomeBridge",
        &got,
    );
}

#[allow(
    clippy::manual_midpoint,
    reason = "Keep the independent oracle in the algebraic form of the reference calculation."
)]
/// Posterior rows `(x, a, b)` of the line `y = x` shifted by `(a, b)`: the atom of a row is
/// `a + (1 + b) x`, and the equal-tailed interval at mass `level` is the pair of weighted
/// quantiles that first reach `(1 - level) / 2` and `(1 + level) / 2` of the atom masses.
fn hand_posterior_interval(rows: &[[f64; 3]], weights: &[f64], level: f64) -> ([f64; 2], f64) {
    let mut atoms: Vec<(f64, f64)> =
        rows.iter().zip(weights).map(|([x, a, b], w)| (a + (1.0 + b) * x, *w)).collect();
    atoms.sort_by(|p, q| p.0.total_cmp(&q.0));
    let total: f64 = weights.iter().sum();
    let quantile = |p: f64| {
        let mut cumulative = 0.0;
        for (atom, weight) in &atoms {
            cumulative += weight / total;
            if cumulative >= p {
                return *atom;
            }
        }
        atoms[atoms.len() - 1].0
    };
    let endpoints = [quantile((1.0 - level) / 2.0), quantile((1.0 + level) / 2.0)];
    let mass: f64 = atoms
        .iter()
        .filter(|(atom, _)| *atom >= endpoints[0] && *atom <= endpoints[1])
        .map(|(_, weight)| weight / total)
        .sum();
    (endpoints, mass)
}

/// The compiled request of the joint posterior image of `rows` at `level`.
fn posterior_request(rows: &[[f64; 3]], weights: &[f64], level: f64) -> BridgeImageRequest {
    let bridge =
        affine_bridge(BridgeMapping::Affine { intercept: 0.0, slope: 1.0 }, ValueKind::Posterior);
    let intercept_shift = quantity("intercept-shift", "log_hazard");
    let slope_shift = quantity("slope-shift", "log_hazard/mmol_per_l");
    let columns = [bridge.source.quantity.clone(), intercept_shift.clone(), slope_shift.clone()];
    let map = PosteriorAffineBridge {
        contract: bridge,
        intercept_shift,
        slope_shift,
        domain: FixedBridgeDomain(ValueInterval { low: 0.0, high: 3.0 }),
    };
    let flat: Vec<&[f64]> = rows.iter().map(|row| &row[..]).collect();
    let source = weighted_table(
        DistributionMeaningWire::CausalFunctionalPosterior,
        &columns,
        &flat,
        weights.to_vec(),
    );
    BridgeImageRequest::JointPosterior { map: Box::new(map), source, level }
}

const PAIRED_ROWS: [[f64; 3]; 4] =
    [[0.0, 0.0, 0.0], [1.0, 1.0, 2.0], [2.0, 0.0, -1.0], [3.0, 0.0, 3.0]];
const RECOUPLED_ROWS: [[f64; 3]; 4] =
    [[0.0, 0.0, 0.0], [1.0, 1.0, 3.0], [2.0, 0.0, -1.0], [3.0, 0.0, 2.0]];
const POSTERIOR_WEIGHTS: [f64; 4] = [1.0, 2.0, 3.0, 2.0];

#[doc = "antecedent-measurement-group 2545 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.posterior_affine_bridge chain_measurement.posterior_affine_bridge.1 cov.posterior_affine_bridge.not_applicable.frequentist.none.l95.posterior_affine_bridge_takes_the_joint_weighted_quantiles.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn posterior_affine_bridge_takes_the_joint_weighted_quantiles() {
    antecedent::evidence_unit!("capability", "propagation_chain.posterior_affine_bridge");
    let ctx = ExecutionContext::for_tests(87);
    let mut values = Vec::new();
    for rows in [&PAIRED_ROWS, &RECOUPLED_ROWS] {
        let request = posterior_request(rows, &POSTERIOR_WEIGHTS, 0.5);
        let result = Study::compile_bridge_image(request, &ctx).unwrap().execute(&ctx).unwrap();
        let BridgeImageResult::JointPosterior(value) = result else {
            panic!("the request is a joint posterior image");
        };
        let (endpoints, mass) = hand_posterior_interval(rows, &POSTERIOR_WEIGHTS, 0.5);
        assert!(
            (value.endpoints[0] - endpoints[0]).abs() < 1e-12
                && (value.endpoints[1] - endpoints[1]).abs() < 1e-12
                && (value.attained_mass - mass).abs() < 1e-12,
            "{:?} and mass {} against {endpoints:?} and mass {mass}",
            value.endpoints,
            value.attained_mass
        );
        values.extend([value.endpoints[0], value.endpoints[1], value.attained_mass]);
    }
    // The hand atoms: the paired rows give [0, 4] holding mass 3/4, the recoupled rows [0, 5].
    let want = [0.0, 4.0, 0.75, 0.0, 5.0, 0.75];
    assert!(values.iter().zip(want).all(|(got, want)| (got - want).abs() < 1e-12), "{values:?}");
    score(
        "propagation_chain.posterior_affine_bridge",
        "posterior_affine_bridge_takes_the_joint_weighted_quantiles",
        "chain_measurement.posterior_affine_bridge.1",
        "PosteriorAffineBridge",
        &values,
    );
}

#[doc = "antecedent-measurement-group 2533 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.bridge_interval_threshold chain_measurement.bridge_interval_threshold.1 cov.bridge_interval_threshold.not_applicable.frequentist.none.l95.bridge_interval_threshold_reads_the_endpoints_strictly.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn bridge_interval_threshold_reads_the_endpoints_strictly() {
    antecedent::evidence_unit!("capability", "propagation_chain.bridge_interval_threshold");
    let ctx = ExecutionContext::for_tests(89);
    let (endpoints, mass) = hand_posterior_interval(&PAIRED_ROWS, &POSTERIOR_WEIGHTS, 0.5);
    let target = quantity("trial:survival", "log_hazard");
    let mut values = vec![endpoints[0], endpoints[1], mass];
    // Strictly below the lower endpoint is `Above`, strictly above the upper endpoint is
    // `Below`, and a cutoff on an endpoint or inside is unresolved.
    // On the hand interval [0, 4] the cutoffs -1, 0, 2, 4 and 5 read Above, Unresolved,
    // Unresolved, Unresolved and Below.
    let hand =
        [(-1.0, 1.0, 0.0), (0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (4.0, 0.0, 0.0), (5.0, 0.0, 1.0)];
    for (threshold, want_above, want_below) in hand {
        let request = BridgeImageRequest::IntervalThreshold {
            interval: Box::new(posterior_request(&PAIRED_ROWS, &POSTERIOR_WEIGHTS, 0.5)),
            quantity: target.clone(),
            threshold,
        };
        let result = Study::compile_bridge_image(request, &ctx).unwrap().execute(&ctx).unwrap();
        let BridgeImageResult::IntervalThreshold(decision) = result else {
            panic!("the request is a threshold decision");
        };
        let (above, below) = (endpoints[0] > threshold, endpoints[1] < threshold);
        let agrees = match decision.verdict {
            ThresholdVerdict::Above => above,
            ThresholdVerdict::Below => below,
            ThresholdVerdict::Unresolved => !above && !below,
        };
        assert!(
            agrees
                && decision
                    .endpoints
                    .iter()
                    .zip(&endpoints)
                    .all(|(a, b)| antecedent_test_support::within(*a, *b, 0.0))
                && (decision.attained_mass.unwrap() - mass).abs() < 1e-12,
            "cutoff {threshold}: {:?} on {:?}",
            decision.verdict,
            decision.endpoints
        );
        let above_flag = f64::from(u8::from(matches!(decision.verdict, ThresholdVerdict::Above)));
        let below_flag = f64::from(u8::from(matches!(decision.verdict, ThresholdVerdict::Below)));
        assert!(
            antecedent_test_support::bits_eq(above_flag, want_above)
                && antecedent_test_support::bits_eq(below_flag, want_below),
            "cutoff {threshold}: {:?}",
            decision.verdict
        );
        values.push(above_flag);
        values.push(below_flag);
    }
    score(
        "propagation_chain.bridge_interval_threshold",
        "bridge_interval_threshold_reads_the_endpoints_strictly",
        "chain_measurement.bridge_interval_threshold.1",
        "BridgeIntervalThreshold",
        &values,
    );
}
