//! The assessed bridge discrepancy is the planted intercept shift.
//!
//! Both trial lines share the slope `0.62`. The target intercept is the source
//! intercept plus `0.20`, and the balanced residuals leave that shift as the
//! ordinary-least-squares difference at every grid point. The fixed action's
//! utility is the declared constant `0.38`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::bridge_transport_premise_assessment::BridgeTransportPremiseAssessmentRequest;
use antecedent_contract::bridge::{
    AssumptionKind, BridgeAssumption, BridgeContract, BridgeEndpoint, BridgeKind, BridgeMapping,
    BridgeScope, QuantityClass, SourceMappingDependence, TransportabilityPremise, TrialEffectPair,
    TrialLevelValidation, ValueKind,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const ROWS: usize = 1024;
const SOURCE_TRIALS: usize = 64;
const TARGET_TRIALS: usize = 32;
const SOURCE_INTERCEPT: f64 = 0.44;
const SOURCE_NOISE: f64 = 0.30;
const TARGET_NOISE: f64 = 0.20;
const SHIFT: f64 = 0.20;
const SLOPE: f64 = 0.62;
const FIXED_UTILITY: f64 = 0.38;
const GRID: [f64; 3] = [-0.8, 0.0, 0.8];

fn quantity(variable: &str, units: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: units.into(),
        population_id: "target-adults".into(),
        regime_id: "do(t=1)".into(),
        horizon: 0,
        functional_id: "average_effect".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn equally_spaced(index: usize, len: usize, radius: f64) -> f64 {
    radius * (2.0 * index as f64 / (len - 1) as f64 - 1.0)
}

fn fixed_noise(index: usize, len: usize, magnitude: f64) -> f64 {
    if index.min(len - 1 - index).is_multiple_of(2) { magnitude } else { -magnitude }
}

fn pairs(len: usize, intercept: f64, noise: f64) -> Vec<(f64, f64)> {
    (0..len)
        .map(|i| {
            let x = equally_spaced(i, len, 1.0);
            (x, intercept + SLOPE * x + fixed_noise(i, len, noise))
        })
        .collect()
}

fn validation(len: usize, intercept: f64, noise: f64) -> TrialLevelValidation {
    TrialLevelValidation {
        trials: pairs(len, intercept, noise)
            .into_iter()
            .map(|(surrogate_effect, terminal_effect)| TrialEffectPair {
                surrogate_effect,
                terminal_effect,
            })
            .collect(),
        min_trials: 5,
        min_r_squared: 0.0,
    }
}

fn ols(pairs: &[(f64, f64)]) -> (f64, f64) {
    let n = pairs.len() as f64;
    let mx = pairs.iter().map(|pair| pair.0).sum::<f64>() / n;
    let my = pairs.iter().map(|pair| pair.1).sum::<f64>() / n;
    let sxx = pairs.iter().map(|pair| (pair.0 - mx).powi(2)).sum::<f64>();
    let sxy = pairs.iter().map(|pair| (pair.0 - mx) * (pair.1 - my)).sum::<f64>();
    let slope = sxy / sxx;
    (my - slope * mx, slope)
}

fn premise() -> TransportabilityPremise {
    TransportabilityPremise {
        id: "trial-surrogate-to-target".into(),
        statement: "source predictive innovation transfers to target adults".into(),
        established_in: BridgeScope {
            population_id: "source-trial-adults".into(),
            regime_id: "do(t=1)".into(),
        },
        applies_to: BridgeScope {
            population_id: "target-adults".into(),
            regime_id: "do(t=1)".into(),
        },
        evidence: Some("separate-source-and-target-validation".into()),
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
#[doc = "antecedent-measurement-group 2143 once"]
#[doc = "antecedent-measurement-assay capability:structural.assessed_bridge_transport_decision transport.bridge_decision.assessed.values.1 cov.assessed_shift.not_applicable.frequentist.none.l95.assessed_shift_matches_the_planted_intercept.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn assessed_shift_matches_the_planted_intercept() {
    let premise = premise();
    let source_pairs = pairs(SOURCE_TRIALS, SOURCE_INTERCEPT, SOURCE_NOISE);
    let target_pairs = pairs(TARGET_TRIALS, SOURCE_INTERCEPT + SHIFT, TARGET_NOISE);
    let source = validation(SOURCE_TRIALS, SOURCE_INTERCEPT, SOURCE_NOISE);
    let target = validation(TARGET_TRIALS, SOURCE_INTERCEPT + SHIFT, TARGET_NOISE);
    let assessment =
        antecedent::analysis::bridge_transport_premise_assessment::CompiledBridgeTransportPremiseAssessment::compile(BridgeTransportPremiseAssessmentRequest {
            premise: premise.clone(),
            source: source.clone(),
            target,
            source_trial_ids: (0..SOURCE_TRIALS).map(|i| format!("source-{i}")).collect(),
            target_trial_ids: (0..TARGET_TRIALS).map(|i| format!("target-{i}")).collect(),
            surrogate_grid: GRID.to_vec(),
            equivalence_margin: 0.55,
        })
        .unwrap();
    let surrogate = quantity("trial:surrogate", "mmol/l");
    let terminal = quantity("trial:terminal", "log_hazard");
    let law = DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity: DistributionIdentity::new(
                DistributionMeaningWire::PosteriorPredictive,
                std::slice::from_ref(&surrogate),
                DrawAlignment::Joint,
                DistributionProvenance {
                    source_id: "independent-source-predictive-law".into(),
                    provider_id: "synthetic-surrogate-provider".into(),
                    rng_id: "fixed-symmetric-grid".into(),
                    snapshot_id: "bridge-decision-source".into(),
                    causal_contract_id: "trial-surrogate-effect".into(),
                },
            )
            .unwrap(),
            axes: ["draw".into(), "quantity".into()],
            shape: [ROWS, 1],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::NotMeasured,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        (0..ROWS).map(|i| equally_spaced(i, ROWS, 0.55)).collect(),
    )
    .unwrap();
    let bridge =
        antecedent::analysis::bridge_transport_decision::CompiledBridgeTransportDecision::compile(
            BridgeContract {
                kind: BridgeKind::SurrogateTerminalOutcome,
                source: BridgeEndpoint {
                    quantity: surrogate,
                    class: QuantityClass::SurrogateEndpoint,
                },
                target: BridgeEndpoint {
                    quantity: terminal.clone(),
                    class: QuantityClass::TerminalOutcome,
                },
                source_value: ValueKind::PredictiveLaw,
                target_value: ValueKind::PredictiveLaw,
                evidence_scope: premise.established_in.clone(),
                mapping: BridgeMapping::TrialLevelLinear(source),
                assumptions: vec![BridgeAssumption {
                    id: "source-trial-relation".into(),
                    kind: AssumptionKind::SurrogateValidation,
                    statement:
                        "the surrogate and terminal effects share a trial-level linear relation"
                            .into(),
                    evidence: Some("source-trial-validation".into()),
                }],
                transport: Some(premise),
                mapping_uncertainty: None,
                source_dependence: Some(SourceMappingDependence::Independent {
                    evidence: "the predictive schedule and validation pairs are independent".into(),
                }),
                estimand_bridge: None,
            },
            law,
            7182,
            DecisionContract {
                actions: vec![
                    DecisionAction {
                        id: "terminal-square".into(),
                        kind: ActionKind::External,
                        inputs: vec![terminal.clone()],
                        utility: UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(0)),
                    },
                    DecisionAction {
                        id: "fixed".into(),
                        kind: ActionKind::External,
                        inputs: vec![terminal],
                        utility: UtilityExpr::sum(
                            UtilityExpr::Const(FIXED_UTILITY),
                            UtilityExpr::product(UtilityExpr::Const(0.0), UtilityExpr::Input(0)),
                        ),
                    },
                ],
                utility_units: "score".into(),
                criterion: DecisionCriterion::PosteriorExpectedUtility,
                constraints: Vec::new(),
                target_population: "target-adults".into(),
                horizon: 0,
                structural_policy: StructuralPolicy::RequireInvariantBestAction,
            },
        )
        .unwrap();
    let ctx = ExecutionContext::for_tests(570);
    let result = antecedent::analysis::bridge_transport_decision::CompiledAssessedBridgeTransportDecision::compile(assessment, bridge)
        .unwrap()
        .execute(&ctx)
        .unwrap();
    let (source_intercept, source_slope) = ols(&source_pairs);
    let (target_intercept, target_slope) = ols(&target_pairs);
    let mut want: Vec<f64> = GRID
        .into_iter()
        .map(|x| (target_intercept + target_slope * x) - (source_intercept + source_slope * x))
        .collect();
    want.push(FIXED_UTILITY);
    let mut got: Vec<f64> = result.assessment.grid.iter().map(|point| point.difference).collect();
    let fixed = result
        .bridge
        .decision
        .decision
        .actions
        .iter()
        .find(|action| action.id == "fixed")
        .unwrap()
        .expected_utility;
    got.push(fixed);
    assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() <= 1e-12), "{got:?} vs {want:?}");
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "assessed_shift_matches_the_planted_intercept",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", "structural.assessed_bridge_transport_decision")
    .for_product("transport.bridge_decision.assessed.values.1");
    tally.bind_validation(
        &Construction {
            query: "AssessedShift".into(),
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
            unit: Some("capability\tstructural.assessed_bridge_transport_decision".into()),
        },
        ScopeFacts {
            row_count: got.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&got, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}
