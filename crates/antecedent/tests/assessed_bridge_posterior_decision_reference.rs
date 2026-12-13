//! Known-truth decisions and prospective performance assays for predictive surrogate bridges.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

use antecedent::analysis::bridge_transport_decision::{
    BridgeTargetPosteriorPremises, CompiledAssessedBridgePosteriorDecision,
    CompiledAssessedBridgeTransportDecision, CompiledBridgeTransportDecision,
};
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
use antecedent_design::decision_eval::Verdict;
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;

const ROWS: usize = 1024;
const SOURCE_TRIALS: usize = 64;
const TARGET_TRIALS: usize = 32;
const SOURCE_INTERCEPT: f64 = 0.44;
const SOURCE_NOISE: f64 = 0.30;
const TARGET_NOISE: f64 = 0.20;
const TARGET_SHIFT: f64 = 0.20;
const SLOPE: f64 = 0.62;
const FIXED_UTILITY: f64 = 0.38;
const MARGIN: f64 = 0.55;
const VALIDATION_DESIGN: &str = "independent_fixed_grid_gaussian_trials";
const ASSESSED_UNIT: &str = "structural.assessed_bridge_transport_decision";
const POSTERIOR_UNIT: &str = "structural.assessed_bridge_posterior_decision";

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

fn source_grid() -> impl Iterator<Item = f64> {
    (0..ROWS).map(|i| equally_spaced(i, ROWS, 0.55))
}

fn source_law(surrogate: &ScientificQuantity) -> DistributionArtifact {
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::PosteriorPredictive,
        std::slice::from_ref(surrogate),
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "independent-source-predictive-law".into(),
            provider_id: "synthetic-surrogate-provider".into(),
            rng_id: "fixed-symmetric-grid".into(),
            snapshot_id: "bridge-decision-source".into(),
            causal_contract_id: "trial-surrogate-effect".into(),
        },
    )
    .unwrap();
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [ROWS, 1],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::NotMeasured,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        source_grid().collect(),
    )
    .unwrap()
}

fn fixed_noise(index: usize, len: usize, magnitude: f64) -> f64 {
    // Pair each x with -x at the same residual sign, then balance the residual signs.
    // The planted intercept and slope are exactly the least-squares solution.
    if index.min(len - 1 - index).is_multiple_of(2) { magnitude } else { -magnitude }
}

fn validation(
    len: usize,
    intercept: f64,
    mut residual: impl FnMut(usize) -> f64,
) -> TrialLevelValidation {
    TrialLevelValidation {
        trials: (0..len)
            .map(|i| {
                let x = equally_spaced(i, len, 1.0);
                TrialEffectPair {
                    surrogate_effect: x,
                    terminal_effect: intercept + SLOPE * x + residual(i),
                }
            })
            .collect(),
        min_trials: 5,
        min_r_squared: 0.0,
    }
}

fn assessed(
    target: TrialLevelValidation,
    bridge_seed: u64,
    criterion: DecisionCriterion,
) -> CompiledAssessedBridgeTransportDecision {
    let source = validation(SOURCE_TRIALS, SOURCE_INTERCEPT, |i| {
        fixed_noise(i, SOURCE_TRIALS, SOURCE_NOISE)
    });
    let target_len = target.trials.len();
    let assessment =
        antecedent::analysis::bridge_transport_premise_assessment::CompiledBridgeTransportPremiseAssessment::compile(BridgeTransportPremiseAssessmentRequest {
            premise: premise(),
            source: source.clone(),
            target,
            source_trial_ids: (0..SOURCE_TRIALS).map(|i| format!("source-{i}")).collect(),
            target_trial_ids: (0..target_len).map(|i| format!("target-{i}")).collect(),
            surrogate_grid: vec![-0.8, 0.0, 0.8],
            equivalence_margin: MARGIN,
        })
        .unwrap();
    let bridge = bridge(
        BridgeMapping::TrialLevelLinear(source),
        Some(SourceMappingDependence::Independent {
            evidence: "the predictive schedule and validation pairs are independent".into(),
        }),
        bridge_seed,
        criterion,
    );
    antecedent::analysis::bridge_transport_decision::CompiledAssessedBridgeTransportDecision::compile(assessment, bridge).unwrap()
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

fn bridge(
    mapping: BridgeMapping,
    source_dependence: Option<SourceMappingDependence>,
    bridge_seed: u64,
    criterion: DecisionCriterion,
) -> CompiledBridgeTransportDecision {
    let premise = premise();
    let surrogate = quantity("trial:surrogate", "mmol/l");
    let terminal = quantity("trial:terminal", "log_hazard");
    let decision = DecisionContract {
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
                inputs: vec![terminal.clone()],
                utility: UtilityExpr::sum(
                    UtilityExpr::Const(FIXED_UTILITY),
                    UtilityExpr::product(UtilityExpr::Const(0.0), UtilityExpr::Input(0)),
                ),
            },
        ],
        utility_units: "score".into(),
        criterion,
        constraints: Vec::new(),
        target_population: "target-adults".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::RequireInvariantBestAction,
    };
    let law = source_law(&surrogate);
    antecedent::analysis::bridge_transport_decision::CompiledBridgeTransportDecision::compile(
        BridgeContract {
            kind: BridgeKind::SurrogateTerminalOutcome,
            source: BridgeEndpoint { quantity: surrogate, class: QuantityClass::SurrogateEndpoint },
            target: BridgeEndpoint { quantity: terminal, class: QuantityClass::TerminalOutcome },
            source_value: ValueKind::PredictiveLaw,
            target_value: ValueKind::PredictiveLaw,
            evidence_scope: premise.established_in.clone(),
            mapping,
            assumptions: vec![BridgeAssumption {
                id: "source-trial-relation".into(),
                kind: AssumptionKind::SurrogateValidation,
                statement: "the surrogate and terminal effects share a trial-level linear relation"
                    .into(),
                evidence: Some("source-trial-validation".into()),
            }],
            transport: Some(premise),
            mapping_uncertainty: None,
            source_dependence,
            estimand_bridge: None,
        },
        law,
        bridge_seed,
        decision,
    )
    .unwrap()
}

fn posterior(
    target: TrialLevelValidation,
    bridge_seed: u64,
    ctx: &ExecutionContext,
) -> CompiledAssessedBridgePosteriorDecision {
    antecedent::analysis::bridge_transport_decision::CompiledAssessedBridgePosteriorDecision::compile(
        assessed(target, bridge_seed, DecisionCriterion::ExpectedRegret),
        BridgeTargetPosteriorPremises {
            validation_design: VALIDATION_DESIGN.into(),
            target_validation_independent: true,
            source_innovation_transfers: true,
        },
        ctx,
    )
    .unwrap()
}

fn fixed_target() -> TrialLevelValidation {
    validation(TARGET_TRIALS, SOURCE_INTERCEPT + TARGET_SHIFT, |i| {
        fixed_noise(i, TARGET_TRIALS, TARGET_NOISE)
    })
}

fn sum_squares(len: usize) -> f64 {
    (0..len).map(|i| equally_spaced(i, len, 1.0).powi(2)).sum()
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!((actual - expected).abs() <= tolerance, "{actual} vs {expected} (±{tolerance})");
}

#[test]
fn matched_bridge_decision_preserves_the_known_source_mapping() {
    antecedent::evidence_unit!("capability", "structural.assessed_bridge_transport_decision");
    let ctx = ExecutionContext::for_tests(570);
    let plan = assessed(fixed_target(), 7182, DecisionCriterion::PosteriorExpectedUtility);
    let result = plan.execute(&ctx).unwrap();
    assert_eq!(result.lowered_program_identity, plan.lowered().identity());
    assert_eq!(plan.plan_view().unit_support().unwrap().unit(), ASSESSED_UNIT);
    assert!(result.assessment.equivalence_screen_passed);
    for point in &result.assessment.grid {
        close(point.difference, TARGET_SHIFT, 1e-12);
        assert!(point.lower > -MARGIN && point.upper < MARGIN);
    }

    // Source coefficients and innovation share the Student-t scale. Their second
    // moments therefore use RSS/(n-4), with a leverage term for the fitted line.
    let n = SOURCE_TRIALS as f64;
    let variance = n * SOURCE_NOISE.powi(2) / (n - 4.0);
    let grid_ss = sum_squares(SOURCE_TRIALS);
    let expected_square = source_grid()
        .map(|x| {
            (SOURCE_INTERCEPT + SLOPE * x).powi(2)
                + variance * (1.0 + 1.0 / n + x.powi(2) / grid_ss)
        })
        .sum::<f64>()
        / ROWS as f64;
    let decision = &result.bridge.decision.decision;
    close(result.bridge.bridge.inspect().mean, SOURCE_INTERCEPT, 0.025);
    close(decision.actions[0].expected_utility, expected_square, 0.025);
    close(decision.actions[1].expected_utility, FIXED_UTILITY, 1e-12);
    assert!(expected_square < FIXED_UTILITY - 0.04);
    assert_eq!(decision.verdict, Verdict::UniquelyOptimal("fixed".into()));
}

#[test]
fn posterior_predictive_bridge_chooses_the_independent_known_optimum() {
    antecedent::evidence_unit!("capability", "structural.assessed_bridge_posterior_decision");
    let ctx = ExecutionContext::for_tests(570);
    let plan = posterior(fixed_target(), 7182, &ctx);
    let result = plan.execute(&ctx).unwrap();
    assert_eq!(result.lowered_program_identity, plan.lowered().identity());
    assert_eq!(plan.plan_view().unit_support().unwrap().unit(), POSTERIOR_UNIT);
    let bridged = result.assessed.bridge.bridge.bridged();
    let innovations = bridged.affine_columns().unwrap().residuals.as_ref().unwrap();
    assert_eq!(innovations.len(), ROWS);

    // Independent conditional moment under p(beta, sigma^2) proportional to 1/sigma^2.
    // The target fit is exactly the planted line and E[sigma^2 | trials] is RSS/(n-4).
    // The source innovation is retained rowwise and there is no new independent target noise.
    let n = TARGET_TRIALS as f64;
    let variance = n * TARGET_NOISE.powi(2) / (n - 4.0);
    let grid_ss = sum_squares(TARGET_TRIALS);
    let expected_square = source_grid()
        .zip(innovations.iter())
        .map(|(x, innovation)| {
            (SOURCE_INTERCEPT + TARGET_SHIFT + SLOPE * x + innovation).powi(2)
                + variance * (1.0 / n + x.powi(2) / grid_ss)
        })
        .sum::<f64>()
        / ROWS as f64;
    let decision = &result.decision.decision;
    assert_eq!(decision.n_draws, ROWS);
    close(decision.actions[0].expected_utility, expected_square, 0.013);
    close(decision.actions[1].expected_utility, FIXED_UTILITY, 1e-12);
    // The rowwise best utility cancels from the difference of expected regrets.
    let gap =
        decision.actions[1].expected_regret.unwrap() - decision.actions[0].expected_regret.unwrap();
    close(gap, expected_square - FIXED_UTILITY, 0.013);
    assert!(expected_square > FIXED_UTILITY + 0.10);
    assert_eq!(decision.verdict, Verdict::UniquelyOptimal("terminal-square".into()));
}

mod common;

const ASSAY: &str = "posterior_bridge_decision_known_optimum_performance";
const POSTERIOR_FUNCTIONAL: &str = "predictive_expected_regret:construction=f3e49852bf2eb16acc1128229480c5c79a2b7a95c34489fdfc4ae561f1db8506:design=independent_fixed_grid_gaussian_trials:source_draws=1024:active_draws=1024";

#[doc = "antecedent-measurement-group 1848 once"]
#[doc = "antecedent-measurement-assay capability:structural.assessed_bridge_posterior_decision predictive_expected_regret:construction=f3e49852bf2eb16acc1128229480c5c79a2b7a95c34489fdfc4ae561f1db8506:design=independent_fixed_grid_gaussian_trials:source_draws=1024:active_draws=1024 cov.policy_value.independent_target_validation.bayesian.none.l95.posterior_bridge_decision_known_optimum_performance.v2_validation_none"]
#[test]
#[ignore = "performance: measure with assurance/measurement.sh"]
fn posterior_bridge_decision_known_optimum_performance() {
    use common::measurement::{
        Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates, n_sim, stream_seed,
    };

    let mut tally = CoverageTally::for_record(
        RecordKey { test: ASSAY, dgp: "independent_fixed_grid_gaussian_trials", interval: "none" },
        0.95,
    );
    for observation in map_replicates(n_sim(), |replicate| {
        let ctx = ExecutionContext::for_tests(stream_seed(replicate, 0xb12d_9eca));
        let mut rng = ctx.rng.stream(12);
        let target_intercept = if replicate % 2 == 0 { 0.24 } else { 0.67 };
        let target = validation(TARGET_TRIALS, target_intercept, |_| {
            let radius = (-2.0 * (1.0 - rng.next_f64()).ln()).sqrt();
            TARGET_NOISE * radius * (std::f64::consts::TAU * rng.next_f64()).cos()
        });

        // The true target line plus independent, transferred source innovation.
        // The balanced source residuals give RSS exactly and the Student-t
        // innovation has variance RSS/(n-4).
        let n = SOURCE_TRIALS as f64;
        let innovation_variance = n * SOURCE_NOISE.powi(2) / (n - 4.0);
        let true_square =
            source_grid().map(|x| (target_intercept + SLOPE * x).powi(2)).sum::<f64>()
                / ROWS as f64
                + innovation_variance;
        let truth_gap = true_square - FIXED_UTILITY;
        assert!(truth_gap.abs() > 0.10);

        let plan = posterior(target, stream_seed(replicate, 0x407f_ce92), &ctx);
        let candidate = plan.calibration_candidate(&ctx).ok()?;
        assert_eq!(candidate.result.lowered_program_identity, plan.lowered().identity());
        let unit = plan.plan_view().unit_support().unwrap().unit().to_owned();
        assert_eq!(unit, POSTERIOR_UNIT);
        let decision = &candidate.result.decision.decision;
        let gap = decision.actions[1].expected_regret? - decision.actions[0].expected_regret?;
        let optimum = if truth_gap > 0.0 { "terminal-square" } else { "fixed" };
        let success = gap.is_finite()
            && gap * truth_gap > 0.0
            && decision.verdict == Verdict::UniquelyOptimal(optimum.into());
        Some((candidate.basis, unit, [truth_gap, gap], success))
    }) {
        let Some((basis, unit, output, success)) = observation else {
            tally.skip();
            continue;
        };
        assert_eq!(basis.functional.as_ref(), POSTERIOR_FUNCTIONAL);
        tally.bind_validation(
            &Construction {
                query: basis.query.to_string(),
                graph_class: basis.graph_class.to_string(),
                structure: basis.structure.to_string(),
                modality: basis.modality.to_string(),
                inference: basis.inference.to_string(),
                estimator: basis.estimator.to_string(),
                interval_method: basis.interval_method.to_string(),
                se_kind: basis.se_kind.to_string(),
                dependence: basis.dependence.to_string(),
                posterior: basis.posterior.to_string(),
                functional: basis.functional.to_string(),
                identification: basis.identification.to_string(),
                reported_level: basis.level,
                unit: Some(format!("capability\t{unit}")),
            },
            ScopeFacts {
                row_count: basis.row_count,
                replicates_ok: basis.replicates_ok,
                posterior_draws: basis.posterior_draws,
                unidentified_mass: basis.unidentified_mass,
            },
            &basis.validation,
        );
        tally.record_performance(&output[..], success);
    }
    tally.assert_performance("minimum_expected_regret_action_matches_planted_target_optimum");
}

const AFFINE_ASSAY: &str = "affine_bridge_decision_known_optimum_performance";
const AFFINE_PRODUCT: &str = "affine_transported_predictive_expected_utility";
const BASE_UNIT: &str = "structural.bridge_transport_decision";

#[doc = "antecedent-measurement-group 1849 once"]
#[doc = "antecedent-measurement-assay capability:structural.bridge_transport_decision affine_transported_predictive_expected_utility cov.policy_value.declared_affine_transport.exact.none.l99.affine_bridge_decision_known_optimum_performance.v2_validation_none"]
#[test]
#[ignore = "performance: measure with assurance/measurement.sh"]
fn affine_bridge_decision_known_optimum_performance() {
    use common::measurement::{
        Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates, n_sim, stream_seed,
    };

    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: AFFINE_ASSAY,
            dgp: "symmetric_source_law_affine_target",
            interval: "none",
        },
        0.99,
    );
    for observed in map_replicates(n_sim(), |replicate| {
        let ctx = ExecutionContext::for_tests(stream_seed(replicate, 0xaff1_6e05));
        let mut rng = ctx.rng.stream(31);
        let intercept = if replicate % 2 == 0 { 0.15 } else { 0.82 } + 0.13 * rng.next_f64();
        let slope = 0.55 + 0.25 * rng.next_f64();
        // Exact variance of the equally weighted arithmetic progression on [-0.55, 0.55].
        let n = ROWS as f64;
        let source_variance = 0.55f64.powi(2) * (n + 1.0) / (3.0 * (n - 1.0));
        let expected_square = intercept.powi(2) + slope.powi(2) * source_variance;
        let optimum = if expected_square > FIXED_UTILITY { "terminal-square" } else { "fixed" };
        let plan = bridge(
            BridgeMapping::Affine { intercept, slope },
            None,
            stream_seed(replicate, 0xd53d_b72e),
            DecisionCriterion::PosteriorExpectedUtility,
        );
        let result = plan.execute(&ctx).ok()?;
        assert_eq!(result.lowered_program_identity, plan.lowered().identity());
        let unit = plan.plan_view().unit_support().unwrap().unit().to_owned();
        assert_eq!(unit, BASE_UNIT);
        let decision = &result.decision.decision;
        let square = decision.actions[0].expected_utility;
        let fixed = decision.actions[1].expected_utility;
        let success = (expected_square - square).abs() <= 1e-12
            && (FIXED_UTILITY - fixed).abs() <= 1e-12
            && decision.verdict == Verdict::UniquelyOptimal(optimum.into());
        Some((unit, [expected_square, square, fixed], success))
    }) {
        let Some((unit, output, success)) = observed else {
            tally.skip();
            continue;
        };
        tally.bind_validation(
            &Construction {
                query: "PolicyValue".into(),
                graph_class: "declared_affine_transport".into(),
                structure: "fixed".into(),
                modality: "tabular".into(),
                inference: "Exact".into(),
                estimator: "bridge_affine_predictive_decision_v1".into(),
                interval_method: "none".into(),
                se_kind: String::new(),
                dependence: "retained_source_rows".into(),
                posterior: String::new(),
                functional: AFFINE_PRODUCT.into(),
                identification: "point".into(),
                reported_level: 0.99,
                unit: Some(format!("capability\t{unit}")),
            },
            ScopeFacts {
                row_count: ROWS as u64,
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
            "none",
        );
        tally.record_performance(&output[..], success);
    }
    tally.assert_performance("affine_bridge_utility_matches_known_moments_and_optimum");
}
