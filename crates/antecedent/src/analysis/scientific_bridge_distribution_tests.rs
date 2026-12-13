//! The facade of a bridge of draws: prepare, derive, inspect, export and
//! independently consume, the interval gate, and the bridge as a stage of a
//! propagation chain that continues into a transport and a utility.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::bridge::{
    AssumptionKind, BridgeAssumption, BridgeEndpoint, BridgeMapping, BridgeScope,
    MappingUncertainty, QuantityClass, SourceMappingDependence, TransportabilityPremise,
    TrialEffectPair, TrialLevelValidation,
};
use antecedent_contract::propagation_chain::{ChainReading, StageKind, TableConstruction};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_io::distribution_artifact::{
    DistributionCalibration, DistributionIdentity, DistributionMetadata, DistributionProvenance,
    DistributionTrust, DrawAlignment,
};
use antecedent_io::propagation_chain_record::{
    ChainCoefficientWire, ChainOpWire, ChainStageWire, ChainUnaryWire,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;
use antecedent_stats::normal_ppf;

use super::*;
use crate::analysis::bridge_transport_decision::{
    consume_assessed_bridge_robust_decision, consume_assessed_bridge_transport_decision,
    consume_bridge_transport_decision,
};
use crate::analysis::bridge_transport_premise_assessment::BridgeTransportPremiseAssessmentRequest;
use crate::analysis::composition::{
    BundleBuilder, NodeKind, compile_bridge_bundle_recomputation,
    consume_portable_bridge_bundle_recomputation,
};
use crate::analysis::propagation_chain::PropagationChain;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};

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

fn draws_table(
    rows: usize,
    mean: f64,
    sd: f64,
    semantic: DistributionMeaningWire,
) -> DistributionArtifact {
    let quantities = [quantity("trial:biomarker", "mmol_per_l"), quantity("trial:cost", "usd")];
    let identity = DistributionIdentity::new(
        semantic,
        &quantities,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "study-1".into(),
            provider_id: "posterior.provider".into(),
            rng_id: "seed:11".into(),
            snapshot_id: "snapshot-1".into(),
            causal_contract_id: "contract-1".into(),
        },
    )
    .expect("identity");
    let mut draws = Vec::with_capacity(rows * 2);
    for i in 0..rows {
        draws.push(mean + sd * normal_ppf((i as f64 + 0.5) / rows as f64));
        draws.push(
            0.2 + 0.3 * normal_ppf(((i * 487) % rows) as f64 / rows as f64 + 0.5 / rows as f64),
        );
    }
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [rows, 2],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::NotMeasured,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .expect("table")
}

fn contract(
    mapping: BridgeMapping,
    uncertainty: Option<MappingUncertainty>,
    dependence: Option<SourceMappingDependence>,
) -> BridgeContract {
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
        source_value: ValueKind::Posterior,
        target_value: ValueKind::Posterior,
        evidence_scope: BridgeScope { population_id: "adults".into(), regime_id: "do(t=1)".into() },
        mapping,
        assumptions: vec![BridgeAssumption {
            id: "validation".into(),
            kind: AssumptionKind::SurrogateValidation,
            statement: "the surrogate is validated at the trial level".into(),
            evidence: Some("meta-analysis:ckd-2024".into()),
        }],
        transport: None,
        mapping_uncertainty: uncertainty,
        source_dependence: dependence,
        estimand_bridge: None,
    }
}

/// The predictive source law (`study-1`) and the trial-level validation trials that fit the
/// line are separate studies, declared independent: a fitted line refuses an undeclared one.
fn disjoint_validation_trials() -> SourceMappingDependence {
    SourceMappingDependence::Independent {
        evidence: "study-1 is not among the source validation trials".into(),
    }
}

/// The predictive bridge declaration, target-scope transport premise and nonlinear decision share
/// one compiler identity and a portable replay artifact. This source assertion is unearned.
#[test]
fn predictive_transport_bridge_and_nonlinear_utility_compile_together() {
    crate::evidence_unit!("capability", "structural.bridge_transport_decision");
    let mut declaration =
        contract(BridgeMapping::Affine { intercept: 0.5, slope: 2.0 }, None, None);
    declaration.source_value = ValueKind::PredictiveLaw;
    declaration.target_value = ValueKind::PredictiveLaw;
    let established =
        BridgeScope { population_id: "validation-adults".into(), regime_id: "do(t=1)".into() };
    let target = BridgeScope { population_id: "adults".into(), regime_id: "do(t=1)".into() };
    declaration.evidence_scope = established.clone();
    declaration.transport = Some(TransportabilityPremise {
        id: "validation-to-target".into(),
        statement: "the trial-level surrogate relation holds in the target population".into(),
        established_in: established,
        applies_to: target,
        evidence: Some("selection-diagram-review".into()),
    });
    let outcome = declaration.target.quantity.clone();
    let decision = DecisionContract {
        actions: vec![
            DecisionAction {
                id: "risk-sensitive".into(),
                kind: ActionKind::External,
                inputs: vec![outcome.clone()],
                utility: UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(0)),
            },
            DecisionAction {
                id: "linear".into(),
                kind: ActionKind::External,
                inputs: vec![outcome],
                utility: UtilityExpr::Input(0),
            },
        ],
        utility_units: "score".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: Vec::new(),
        target_population: "adults".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::RequireInvariantBestAction,
    };
    let ctx = ExecutionContext::for_tests(31);
    let plan =
        crate::analysis::bridge_transport_decision::CompiledBridgeTransportDecision::compile(
            declaration,
            draws_table(64, 1.0, 0.3, DistributionMeaningWire::PosteriorPredictive),
            9,
            decision,
        )
        .expect("bridge, transport and utility compiler");
    assert_eq!(plan.plan_view().route().as_str(), "BridgeTransportDecision");
    let result = plan.execute(&ctx).expect("transported bridge utility");
    assert!(result.bridge.inspect().transported);
    assert_eq!(result.decision.decision.n_draws, 64);
    // Known truth from the declared map alone: the linear action scores the mean of
    // 0.5 + 2 x over the source draws and the squared action their second moment.
    let mapped: Vec<f64> = (0..64)
        .map(|i| 0.5 + 2.0 * (1.0 + 0.3 * normal_ppf((f64::from(i) + 0.5) / 64.0)))
        .collect();
    let first = mapped.iter().sum::<f64>() / 64.0;
    let second = mapped.iter().map(|m| m * m).sum::<f64>() / 64.0;
    let actions = &result.decision.decision.actions;
    let utility = |id: &str| actions.iter().find(|a| a.id == id).unwrap().expected_utility;
    assert!((utility("linear") - first).abs() < 1e-9);
    assert!((utility("risk-sensitive") - second).abs() < 1e-9);
    assert!((result.bridge.inspect().mean - first).abs() < 1e-9);
    let bytes = plan
        .export(&result, "bridge-transport-utility", &ctx)
        .expect("complete composite artifact");
    let replay = consume_bridge_transport_decision(&bytes, plan.lowered().identity(), &ctx)
        .expect("independent bridge and decision replay");
    assert_eq!(replay.decision.decision, result.decision.decision);
}

/// Matched source and target validation trials (planted target shift 0.05 inside a 0.2 margin) pass
/// the premise screen, and the assessed bridge decision and its maximin robust decision replay
/// independently together with their assessment. This source assertion is unearned.
#[test]
#[allow(clippy::too_many_lines, reason = "the steps read in order in one place")]
fn matched_trial_validation_and_bridge_decision_replay_together() {
    crate::evidence_unit!("capability", "structural.assessed_bridge_transport_decision");
    crate::evidence_unit!("capability", "structural.assessed_bridge_robust_decision");
    let trials = |offset: f64| TrialLevelValidation {
        trials: (0..20)
            .map(|index| {
                let x = -1.0 + 2.0 * f64::from(index) / 19.0;
                TrialEffectPair {
                    surrogate_effect: x,
                    terminal_effect: 0.5
                        + 2.0 * x
                        + offset
                        + (if index % 2 == 0 { 0.01 } else { -0.01 }),
                }
            })
            .collect(),
        min_trials: 3,
        min_r_squared: 0.0,
    };
    let source = trials(0.0);
    let premise = TransportabilityPremise {
        id: "validation-to-target".into(),
        statement: "trial surrogate relation transfers".into(),
        established_in: BridgeScope {
            population_id: "validation-adults".into(),
            regime_id: "do(t=1)".into(),
        },
        applies_to: BridgeScope { population_id: "adults".into(), regime_id: "do(t=1)".into() },
        evidence: Some("independent-target-validation".into()),
    };
    let mut declaration = contract(
        BridgeMapping::TrialLevelLinear(source.clone()),
        None,
        Some(disjoint_validation_trials()),
    );
    declaration.source_value = ValueKind::PredictiveLaw;
    declaration.target_value = ValueKind::PredictiveLaw;
    declaration.evidence_scope = premise.established_in.clone();
    declaration.transport = Some(premise.clone());
    let outcome = declaration.target.quantity.clone();
    let decision = DecisionContract {
        actions: vec![
            DecisionAction {
                id: "use-bridge".into(),
                kind: ActionKind::External,
                inputs: vec![outcome.clone()],
                utility: UtilityExpr::Input(0),
            },
            DecisionAction {
                id: "risk-sensitive".into(),
                kind: ActionKind::External,
                inputs: vec![outcome],
                utility: UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(0)),
            },
        ],
        utility_units: "score".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: Vec::new(),
        target_population: "adults".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::RequireInvariantBestAction,
    };
    let ctx = ExecutionContext::for_tests(43);
    let assessment =
        crate::analysis::bridge_transport_premise_assessment::CompiledBridgeTransportPremiseAssessment::compile(BridgeTransportPremiseAssessmentRequest {
            premise,
            source,
            target: trials(0.05),
            source_trial_ids: (0..20).map(|i| format!("source-trial-{i}")).collect(),
            target_trial_ids: (0..20).map(|i| format!("target-trial-{i}")).collect(),
            surrogate_grid: vec![-0.8, 0.0, 0.8],
            equivalence_margin: 0.2,
        })
        .unwrap();
    let robust_bridge =
        crate::analysis::bridge_transport_decision::CompiledBridgeTransportDecision::compile(
            declaration.clone(),
            draws_table(64, 0.0, 0.1, DistributionMeaningWire::PosteriorPredictive),
            11,
            decision.clone(),
        )
        .unwrap();
    let robust_assessed =
        crate::analysis::bridge_transport_decision::CompiledAssessedBridgeTransportDecision::compile(assessment.clone(), robust_bridge).unwrap();
    let robust_contract = DecisionContract {
        criterion: DecisionCriterion::MaximinOverStructures,
        ..decision.clone()
    };
    let bridge =
        crate::analysis::bridge_transport_decision::CompiledBridgeTransportDecision::compile(
            declaration,
            draws_table(64, 0.4, 0.2, DistributionMeaningWire::PosteriorPredictive),
            11,
            decision,
        )
        .unwrap();
    let plan = crate::analysis::bridge_transport_decision::CompiledAssessedBridgeTransportDecision::compile(assessment, bridge).unwrap();
    assert_eq!(plan.plan_view().route().as_str(), "AssessedBridgeTransportDecision");
    let result = plan.execute(&ctx).unwrap();
    assert!(result.assessment.equivalence_screen_passed);
    // Known truth: the target trials are the source trials shifted by 0.05 with the same
    // residuals, and the trial-level line (intercept 0.5, slope 2 up to 0.002) maps symmetric
    // source draws of mean 0.4 to a bridged mean of 1.3.
    assert!(result.assessment.grid.iter().all(|point| (point.difference - 0.05).abs() < 1e-9));
    let bridged = result.bridge.bridge.inspect().mean;
    assert!((bridged - 1.3).abs() < 0.05, "bridged mean {bridged}");
    assert_eq!(result.assessment.calibration, "not_measured");
    let bytes = plan.export(&result, "assessed-bridge-decision", &ctx).unwrap();
    let replay =
        consume_assessed_bridge_transport_decision(&bytes, result.lowered_program_identity, &ctx)
            .unwrap();
    assert_eq!(replay.assessment, result.assessment);
    assert_eq!(replay.bridge.decision.decision, result.bridge.decision.decision);
    let robust =
        crate::analysis::bridge_transport_decision::CompiledAssessedBridgeRobustDecision::compile(
            robust_assessed,
            robust_contract,
        )
        .unwrap();
    let bounds = robust.execute(&ctx).unwrap();
    assert_eq!(bounds.calibration, "not_measured");
    assert_eq!(bounds.robust.actions.len(), 2);
    let portable = robust.export(&bounds, "assessed-bridge-robust", &ctx).unwrap();
    let replayed =
        consume_assessed_bridge_robust_decision(&portable, robust.lowered().identity(), &ctx)
            .unwrap();
    assert_eq!(replayed.assessed.assessment, bounds.assessed.assessment);
    assert_eq!(replayed.robust, bounds.robust);
}

/// A bundle holding a 64-draw posterior-predictive source and its affine predictive bridge
/// recomputes the bridge as a live terminal whose identity equals the independently derived bridge
/// artifact, and the portable receipt replays under independently retained bundle and program
/// identities. This source assertion is unearned.
#[test]
fn predictive_bridge_bundle_recomputes_a_live_terminal() {
    assert_bridge_bundle_replay(
        ValueKind::PredictiveLaw,
        DistributionMeaningWire::PosteriorPredictive,
    );
}

/// The compiled bundle recomputes the affine terminal from retained sampling or bootstrap draws and
/// reproduces the live receipt under independent bundle and program expectations.
#[test]
fn sampling_bridge_bundle_recomputes_a_live_terminal() {
    assert_bridge_bundle_replay(ValueKind::Bootstrap, DistributionMeaningWire::Bootstrap);
    assert_bridge_bundle_replay(
        ValueKind::EstimatorSampling,
        DistributionMeaningWire::EstimatorSampling,
    );
}

fn assert_bridge_bundle_replay(kind: ValueKind, semantic: DistributionMeaningWire) {
    crate::evidence_unit!("capability", "propagation_chain.bridge_bundle_recomputation");
    let mut declaration =
        contract(BridgeMapping::Affine { intercept: 0.5, slope: 2.0 }, None, None);
    declaration.source_value = kind;
    declaration.target_value = kind;
    let source = draws_table(64, 1.0, 0.3, semantic);
    let prepared = PreparedScientificBridgeDistribution::prepare(declaration.clone()).unwrap();
    let result = prepared
        .derive_in(&source, None, 41, &antecedent_core::ExecutionContext::for_tests(0))
        .unwrap();
    let bridge_artifact = result.export("bridge-bundle-terminal").unwrap();
    let mut builder = BundleBuilder::new();
    let source_bytes = source.to_bytes("bridge-bundle-source-node").unwrap();
    builder.add_artifact(Some("source"), NodeKind::Distribution, &source_bytes).unwrap();
    builder
        .add_artifact(Some("terminal"), NodeKind::ScientificBridge, &bridge_artifact.bytes)
        .unwrap();
    builder.connect("source", "terminal").unwrap();
    let bundle = builder.build().unwrap();
    let expected_bundle = bundle.identity().to_owned();
    let ctx = ExecutionContext::for_tests(41);
    let plan =
        compile_bridge_bundle_recomputation(bundle, "terminal", declaration, source, 41).unwrap();
    assert_eq!(plan.plan_view().route().as_str(), "BridgeBundleRecomputation");
    if kind.is_sampling() {
        let limited = ExecutionContext::for_tests(41).with_memory_limit(Some(1));
        assert!(matches!(
            plan.execute(&limited),
            Err(crate::analysis::composition::BridgeBundleRecomputeError::Io(
                antecedent_io::IoError::Admission(_)
            ))
        ));
    }
    let receipt = plan.execute(&ctx).unwrap();
    assert_eq!(receipt.terminal_identity, bridge_artifact.identity);
    let bytes = plan.export_portable(&receipt, &ctx).unwrap();
    let replay = consume_portable_bridge_bundle_recomputation(
        &bytes,
        &expected_bundle,
        plan.lowered().identity(),
        &ctx,
    )
    .unwrap();
    assert_eq!(replay, receipt);
}

fn uncertain() -> BridgeContract {
    contract(
        BridgeMapping::Affine { intercept: 0.5, slope: 2.0 },
        Some(MappingUncertainty {
            id: "calibration-fit".into(),
            intercept_variance: 0.01,
            slope_variance: 0.04,
            intercept_slope_covariance: -0.005,
        }),
        Some(SourceMappingDependence::SlopeCovariance {
            covariance: 0.01,
            evidence: "shared-sample".into(),
        }),
    )
}

fn code(refusal: &ScientificBridgeRefusal) -> (&'static str, &str) {
    (refusal.code, refusal.detail.as_str())
}

#[test]
fn a_bridge_of_draws_is_prepared_derived_exported_and_consumed_independently() {
    let prepared = PreparedScientificBridgeDistribution::prepare(uncertain()).expect("prepare");
    assert!(!prepared.transported());
    let table = draws_table(3_000, 1.0, 0.3, DistributionMeaningWire::CausalFunctionalPosterior);
    let result = prepared
        .derive_in(&table, None, 7, &antecedent_core::ExecutionContext::for_tests(0))
        .expect("derive");
    let inspection = result.inspect();
    assert_eq!(inspection.n_draws, 3_000);
    assert_eq!(inspection.reading, "uncalibrated_spread");
    assert_eq!(inspection.value_kind, ValueKind::Posterior);
    assert_eq!(inspection.contract_identity, prepared.contract_identity().to_hex());
    assert!(inspection.unavailable.iter().any(|item| item == "calibrated_interval"));
    // The covariance of the slope and the source moves the mean by the covariance: 0.5 + 2 + 0.01.
    assert!((inspection.mean - 2.51).abs() < 0.05, "{}", inspection.mean);
    // The band above cannot see the 0.01 covariance (Monte Carlo error is about 0.012), so
    // the declared dependence is checked by a symmetric pair on the same seed: the mean is
    // linear in the covariance with slope one, so +0.01 and -0.01 differ by exactly 0.02.
    let with_covariance = |covariance: f64| {
        let declared = contract(
            BridgeMapping::Affine { intercept: 0.5, slope: 2.0 },
            Some(MappingUncertainty {
                id: "calibration-fit".into(),
                intercept_variance: 0.01,
                slope_variance: 0.04,
                intercept_slope_covariance: -0.005,
            }),
            Some(SourceMappingDependence::SlopeCovariance {
                covariance,
                evidence: "shared-sample".into(),
            }),
        );
        PreparedScientificBridgeDistribution::prepare(declared)
            .unwrap()
            .derive_in(&table, None, 7, &antecedent_core::ExecutionContext::for_tests(0))
            .unwrap()
            .inspect()
            .mean
    };
    let (plus, minus) = (with_covariance(0.01), with_covariance(-0.01));
    assert!((plus - minus - 0.02).abs() < 1e-6, "{plus} {minus}");
    assert!((plus - inspection.mean).abs() < 1e-12, "the declared covariance is the one used");
    // The bridged table is the source with the bridged column replaced, under the same alignment.
    assert_eq!(
        result.distribution().alignment_identity().unwrap(),
        table.alignment_identity().unwrap()
    );
    assert_eq!(result.source().draws(), table.draws());

    // A bridged distribution is a posterior and never a mean.
    let refusal = result.require_value_kind(ValueKind::Mean).unwrap_err();
    assert_eq!(
        code(&refusal),
        (
            "bridge_substitution_refused",
            antecedent_core::reason_details::scientific_bridge::VALUE_KIND_SUBSTITUTION
        )
    );
    assert!(result.require_value_kind(ValueKind::Posterior).is_ok());
    // No interval without a level, and none outside a measured design.
    let refusal = result.interval().unwrap_err();
    assert_eq!(
        code(&refusal),
        (
            "route_not_supported",
            antecedent_core::reason_details::scientific_bridge::INTERVAL_NOT_SUPPORTED
        )
    );
    let refusal = result
        .bridged_interval_in(0.95, &antecedent_core::ExecutionContext::for_tests(0))
        .unwrap_err();
    assert_eq!(
        code(&refusal),
        (
            "route_not_supported",
            antecedent_core::reason_details::scientific_bridge::INTERVAL_SCOPE_OUTSIDE_MEASURED
        )
    );

    // Export, then consume as a fresh consumer that retained the identity.
    let export = result.export("draws-bridge").expect("export");
    assert_eq!(scientific_bridge_artifact_shape(&export.bytes).unwrap(), "draws");
    let consumed =
        consume_scientific_bridge_distribution_artifact(&export.bytes, Some(&export.identity))
            .expect("consume");
    assert_eq!(consumed.identity, export.identity);
    assert_eq!(consumed.bridged.claim().draws_digest, result.bridged().claim().draws_digest);
    for (a, b) in consumed.bridged.mapped_column().iter().zip(result.bridged().mapped_column()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    // The consumer of a bridged mean does not read a bridge of draws, and a flipped byte or
    // another retained identity is refused.
    assert!(consume_scientific_bridge_artifact(&export.bytes, None).is_err());
    let mut flipped = export.bytes.clone();
    let middle = flipped.len() / 2;
    flipped[middle] ^= 0xff;
    assert!(consume_scientific_bridge_distribution_artifact(&flipped, None).is_err());
    assert!(
        consume_scientific_bridge_distribution_artifact(&export.bytes, Some(&"0".repeat(64)))
            .is_err()
    );
}

#[test]
fn only_a_posterior_or_predictive_law_is_prepared_and_an_associational_claim_is_never_a_source() {
    // A mean-valued contract is the point route's.
    let mut mean = uncertain();
    mean.source_value = ValueKind::Mean;
    mean.target_value = ValueKind::Mean;
    let table = draws_table(500, 1.0, 0.3, DistributionMeaningWire::CausalFunctionalPosterior);
    // A mean names no draws: the table's kind is refused as a substitution.
    let prepared = PreparedScientificBridgeDistribution::prepare(mean).unwrap();
    let refusal = prepared
        .derive_in(&table, None, 1, &antecedent_core::ExecutionContext::for_tests(0))
        .unwrap_err();
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::scientific_bridge::VALUE_KIND_SUBSTITUTION
    );
    // A set or a joint law is carried by no route.
    let mut set = uncertain();
    set.source_value = ValueKind::IdentifiedSet;
    set.target_value = ValueKind::IdentifiedSet;
    let refusal = PreparedScientificBridgeDistribution::prepare(set).unwrap_err();
    assert_eq!(
        code(&refusal),
        (
            "bridge_mapping_not_supported",
            antecedent_core::reason_details::scientific_bridge::VALUE_KIND_NOT_CARRIED
        )
    );
    // An uncertain map without a declared dependence is refused before any draw.
    let mut undeclared = uncertain();
    undeclared.source_dependence = None;
    let refusal = PreparedScientificBridgeDistribution::prepare(undeclared).unwrap_err();
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::scientific_bridge::SOURCE_DEPENDENCE_MISSING
    );
    // An associational source claim is never a bridge source.
    let prepared = PreparedScientificBridgeDistribution::prepare(uncertain()).unwrap();
    let refusal = prepared
        .derive_in(
            &table,
            Some(ClaimKind::Associational),
            1,
            &antecedent_core::ExecutionContext::for_tests(0),
        )
        .unwrap_err();
    assert_eq!(
        code(&refusal),
        (
            "bridge_mapping_not_supported",
            antecedent_core::reason_details::scientific_bridge::SOURCE_NOT_DRAWS
        )
    );
}

#[test]
fn an_exact_map_publishes_its_interval_as_an_exact_transform_and_a_line_of_few_trials_does_not() {
    crate::evidence_unit!("capability", "propagation_chain.sampling_distribution_bridge");
    let table = draws_table(4_000, 1.0, 0.3, DistributionMeaningWire::CausalFunctionalPosterior);
    let exact = contract(BridgeMapping::Affine { intercept: 0.5, slope: 2.0 }, None, None);
    let result = PreparedScientificBridgeDistribution::prepare(exact)
        .unwrap()
        .derive_in(&table, None, 3, &antecedent_core::ExecutionContext::for_tests(0))
        .unwrap();
    let interval = result
        .bridged_interval_in(0.95, &antecedent_core::ExecutionContext::for_tests(0))
        .expect("an exact transform of the source interval");
    assert_eq!(interval.supported_by, "exact_transform_of_declared_source_interval");
    let sd = result.bridged().source_variance().sqrt();
    let half = antecedent_stats::normal_ppf(0.975) * 2.0 * sd;
    assert!((interval.upper - interval.lower - 2.0 * half).abs() < 1e-9);
    assert!((interval.source_standard_error - sd).abs() < 1e-12);

    // Five validation trials are outside a record that measured twenty: reported, annotated
    // not calibrated, while the same supplied record calibrates the twenty-trial line.
    // The five-trial line keeps its original trials; the twenty-trial line is a denser set on
    // the same relation, spanning 0.5 to 2.5 so that every draw near two lies inside the
    // validated surrogate range. Both are validated with the same requirements (five trials,
    // R^2 0.9).
    let pairs = |count: usize| -> Vec<TrialEffectPair> {
        if count == 5 {
            return [(0.0, 0.1), (1.0, 1.1), (2.0, 1.9), (3.0, 3.2), (4.0, 3.9)]
                .iter()
                .map(|(s, t)| TrialEffectPair { surrogate_effect: *s, terminal_effect: *t })
                .collect();
        }
        (0..count)
            .map(|i| {
                let x = 0.5 + 2.0 * f64::from(u32::try_from(i).unwrap()) / (count as f64 - 1.0);
                TrialEffectPair {
                    surrogate_effect: x,
                    terminal_effect: 0.1 + 0.9 * x + 0.1 * (i as f64).sin(),
                }
            })
            .collect()
    };
    let near_two =
        draws_table(20_000, 2.0, 0.05, DistributionMeaningWire::CausalFunctionalPosterior);
    let bridged_line = |count: usize| {
        let line = contract(
            BridgeMapping::TrialLevelLinear(TrialLevelValidation {
                trials: pairs(count),
                min_trials: 5,
                min_r_squared: 0.9,
            }),
            None,
            Some(SourceMappingDependence::Independent { evidence: "disjoint".into() }),
        );
        PreparedScientificBridgeDistribution::prepare(line)
            .unwrap()
            .derive_in(&near_two, None, 3, &antecedent_core::ExecutionContext::for_tests(0))
            .unwrap()
    };
    let few = bridged_line(5);
    let many = bridged_line(20);
    antecedent_io_core::calibration_test_support::assert_status_follows_records(
        || {
            many.bridged_interval_in(0.95, &antecedent_core::ExecutionContext::for_tests(0))
                .expect("reported whatever its calibration")
                .calibration
        },
        || {
            few.bridged_interval_in(0.95, &antecedent_core::ExecutionContext::for_tests(0))
                .expect("reported whatever its calibration")
                .calibration
        },
    );
}

#[test]
fn a_chain_of_bridge_transport_and_utility_propagates_the_mapping_and_the_source_jointly() {
    let rows = 4_001;
    let table = draws_table(rows, 1.0, 0.3, DistributionMeaningWire::CausalFunctionalPosterior);
    let result = PreparedScientificBridgeDistribution::prepare(uncertain())
        .unwrap()
        .derive_in(&table, None, 9, &antecedent_core::ExecutionContext::for_tests(0))
        .unwrap();
    let parts = result.chain_stage("terminal").expect("an affine bridge is a stage of a chain");
    let stages = vec![
        parts.stage.clone(),
        ChainStageWire::new(
            "transported",
            StageKind::Transport,
            &["terminal"],
            ChainOpWire::affine(ChainCoefficientWire::fixed(0.9), ChainCoefficientWire::fixed(0.0)),
        ),
        ChainStageWire::new(
            "utility",
            StageKind::DecisionUtility,
            &["transported"],
            ChainOpWire::unary(ChainUnaryWire::exponential_utility(0.5)),
        ),
    ];
    let draft = PropagationChain::draft(
        TableConstruction::JointDraws,
        ChainReading::Spread,
        "utility",
        parts.sources.clone(),
        stages,
    );
    let ctx = ExecutionContext::for_tests(31);
    let chain = PropagationChain::seal(draft, &ctx).expect("a supported chain");
    let mapped = chain.stage("terminal").expect("bridged stage");
    assert!((mapped.value("mean").unwrap() - result.mean()).abs() < 1e-9);
    // The utility is the expectation of the utility of each joint draw of the bridged and
    // transported value, not the utility of its mean.
    let expectation: f64 = result
        .bridged()
        .mapped_column()
        .iter()
        .map(|y| 1.0 - (-0.5 * (0.9 * y)).exp())
        .sum::<f64>()
        / rows as f64;
    let utility = chain.answer().expect("answer");
    assert!((utility.value("mean").unwrap() - expectation).abs() < 1e-9);
    let of_the_mean = 1.0 - (-0.5 * 0.9 * result.mean()).exp();
    assert!((expectation - of_the_mean).abs() > 1e-4);
    // The chain is exported and consumed independently, replaying every stage.
    let bytes = chain.export().expect("export");
    let consumed = crate::analysis::propagation_chain::consume_propagation_chain(
        &bytes,
        Some(chain.identity()),
        &ctx,
    )
    .expect("consume");
    assert_eq!(consumed.output, "utility");
}

#[test]
fn a_predictive_bridge_handoff_compiles_as_a_predictive_law() {
    let mut declaration = uncertain();
    declaration.source_value = ValueKind::PredictiveLaw;
    declaration.target_value = ValueKind::PredictiveLaw;
    let table = draws_table(1_001, 1.0, 0.3, DistributionMeaningWire::PosteriorPredictive);
    let result = PreparedScientificBridgeDistribution::prepare(declaration)
        .expect("predictive bridge")
        .derive_in(&table, None, 9, &antecedent_core::ExecutionContext::for_tests(0))
        .expect("predictive mapped draws");
    let parts = result.chain_stage("terminal").expect("aligned bridge stage");
    assert_eq!(parts.reading, ChainReading::Predictive);
    assert_eq!(parts.sources[0].meaning.as_deref(), Some("predictive"));
    let ctx = ExecutionContext::for_tests(31);
    let plan = result
        .compile_chain_stage("terminal", &ctx)
        .expect("compiler accepts checked predictive handoff");
    let chain = plan.execute(&ctx).expect("retained bridge program executes");
    assert_eq!(chain.label(), "predictive_propagation");
    let output = chain.stage("terminal").expect("mapped output");
    assert!((output.value("mean").unwrap() - result.mean()).abs() < 1e-9);
}

/// An assessed bridge target posterior from independent target validation trials and a transferred
/// source innovation yields a 63-weight predictive law whose chain and decision replay
/// independently; the fit, chain and decision bundle nodes are refitted by the predictive
/// node-decision compiler and replay through its portable consumer, and unconnected nodes and a
/// changed identity are refused. This source assertion is unearned.
#[test]
#[allow(clippy::too_many_lines, reason = "the steps read in order in one place")]
fn independent_target_posterior_and_source_innovation_replay_together() {
    use crate::analysis::bridge_transport_decision::{
        BridgeTargetPosteriorPremises, consume_assessed_bridge_posterior_decision,
    };
    use crate::analysis::composition::{
        BundleBuilder, NodeKind, compile_assessed_bridge_posterior_node_decision_bundle,
        consume_portable_predictive_fit_decision_bundle,
    };
    crate::evidence_unit!("capability", "structural.assessed_bridge_posterior_decision");
    crate::evidence_unit!("capability", "propagation_chain.bundle_recomputation");
    crate::evidence_unit!(
        "capability",
        "propagation_chain.assessed_bridge_posterior_node_decision_bundle_recomputation"
    );
    let trials = |offset: f64| TrialLevelValidation {
        trials: (0..20)
            .map(|index| {
                let x = -1.0 + 2.0 * f64::from(index) / 19.0;
                TrialEffectPair {
                    surrogate_effect: x,
                    terminal_effect: 0.5
                        + 2.0 * x
                        + offset
                        + (if index % 2 == 0 { 0.01 } else { -0.01 }),
                }
            })
            .collect(),
        min_trials: 3,
        min_r_squared: 0.0,
    };
    let source = trials(0.0);
    let premise = TransportabilityPremise {
        id: "validation-to-target".into(),
        statement: "trial surrogate relation transfers".into(),
        established_in: BridgeScope {
            population_id: "validation-adults".into(),
            regime_id: "do(t=1)".into(),
        },
        applies_to: BridgeScope { population_id: "adults".into(), regime_id: "do(t=1)".into() },
        evidence: Some("independent-target-validation".into()),
    };
    let mut declaration = contract(
        BridgeMapping::TrialLevelLinear(source.clone()),
        None,
        Some(disjoint_validation_trials()),
    );
    declaration.source_value = ValueKind::PredictiveLaw;
    declaration.target_value = ValueKind::PredictiveLaw;
    declaration.evidence_scope = premise.established_in.clone();
    declaration.transport = Some(premise.clone());
    let outcome = declaration.target.quantity.clone();
    let decision = DecisionContract {
        actions: vec![
            DecisionAction {
                id: "use-bridge".into(),
                kind: ActionKind::External,
                inputs: vec![outcome.clone()],
                utility: UtilityExpr::Input(0),
            },
            DecisionAction {
                id: "risk-sensitive".into(),
                kind: ActionKind::External,
                inputs: vec![outcome],
                utility: UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(0)),
            },
        ],
        utility_units: "score".into(),
        criterion: DecisionCriterion::ExpectedRegret,
        constraints: Vec::new(),
        target_population: "adults".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::RequireInvariantBestAction,
    };
    let ctx = ExecutionContext::for_tests(43);
    let assessment =
        crate::analysis::bridge_transport_premise_assessment::CompiledBridgeTransportPremiseAssessment::compile(BridgeTransportPremiseAssessmentRequest {
            premise,
            source,
            target: trials(0.05),
            source_trial_ids: (0..20).map(|i| format!("source-trial-{i}")).collect(),
            target_trial_ids: (0..20).map(|i| format!("target-trial-{i}")).collect(),
            surrogate_grid: vec![-0.8, 0.0, 0.8],
            equivalence_margin: 0.2,
        })
        .unwrap();
    let source_draws = draws_table(64, 0.0, 0.1, DistributionMeaningWire::PosteriorPredictive);
    let mut metadata = source_draws.metadata().clone();
    metadata.weights = Some((0..64).map(f64::from).collect());
    let weighted_source =
        DistributionArtifact::new(metadata, source_draws.draws().to_vec()).unwrap();
    let bridge =
        crate::analysis::bridge_transport_decision::CompiledBridgeTransportDecision::compile(
            declaration,
            weighted_source,
            11,
            decision.clone(),
        )
        .unwrap();
    let assessed = crate::analysis::bridge_transport_decision::CompiledAssessedBridgeTransportDecision::compile(assessment, bridge).unwrap();
    let plan = crate::analysis::bridge_transport_decision::CompiledAssessedBridgePosteriorDecision::compile(
        assessed,
        BridgeTargetPosteriorPremises {
            validation_design: "independent-target-trials".into(),
            target_validation_independent: true,
            source_innovation_transfers: true,
        },
        &ctx,
    )
    .unwrap();
    let result = plan.execute(&ctx).unwrap();
    assert_eq!(result.calibration, "not_measured");
    let weights = result.decision.chain.output_law().unwrap().1.unwrap();
    assert_eq!(weights.len(), 63);
    assert!(f64::from_bits(weights[0]) < f64::from_bits(weights[62]));
    let artifact = plan.export(&result, "target-posterior-bridge", &ctx).unwrap();
    let replay =
        consume_assessed_bridge_posterior_decision(&artifact, plan.lowered().identity(), &ctx)
            .unwrap();
    assert_eq!(result.decision.chain.identity(), replay.decision.chain.identity());
    assert_eq!(result.decision.decision, replay.decision.decision);
    let terminal = crate::analysis::propagation_chain_decision::compile_chain_decision(
        result.decision.chain.record().clone(),
        decision,
        &ctx,
    )
    .unwrap();
    let terminal_bytes = terminal.export(&result.decision, "bridge-terminal").unwrap();
    let mut builder = BundleBuilder::new();
    builder
        .add_assessed_bridge_posterior_fit("producer", &artifact, plan.lowered().identity(), &ctx)
        .unwrap();
    builder
        .add_artifact(
            Some("law"),
            NodeKind::PropagationChain,
            &result.decision.chain.export().unwrap(),
        )
        .unwrap();
    builder.add_predictive_chain_decision("decision", &terminal_bytes, &ctx).unwrap();
    assert!(
        compile_assessed_bridge_posterior_node_decision_bundle(
            builder.build().unwrap(),
            "producer",
            "law",
            "decision",
            &ctx
        )
        .is_err()
    );
    builder.connect("producer", "law").unwrap();
    builder.connect("law", "decision").unwrap();
    let bundle = builder.build().unwrap();
    let outer = compile_assessed_bridge_posterior_node_decision_bundle(
        bundle.clone(),
        "producer",
        "law",
        "decision",
        &ctx,
    )
    .unwrap();
    let receipt = outer.execute(&ctx).unwrap();
    let portable = outer.export_portable(&receipt, &ctx).unwrap();
    assert_eq!(
        consume_portable_predictive_fit_decision_bundle(
            &portable,
            bundle.identity(),
            outer.lowered().identity(),
            &ctx
        )
        .unwrap(),
        receipt
    );
    assert!(
        consume_portable_predictive_fit_decision_bundle(
            &portable,
            "wrong",
            outer.lowered().identity(),
            &ctx
        )
        .is_err()
    );
    let mut corrupt = artifact.clone();
    corrupt[0] ^= 1;
    assert!(
        BundleBuilder::new()
            .add_assessed_bridge_posterior_fit(
                "producer",
                &corrupt,
                plan.lowered().identity(),
                &ctx
            )
            .is_err()
    );
}

#[test]
fn compiled_sampling_bridge_maps_every_replicate_and_obeys_resource_controls() {
    let ctx = ExecutionContext::for_tests(5);
    let mut declaration = contract(BridgeMapping::Affine { intercept: 3., slope: -2. }, None, None);
    declaration.source_value = ValueKind::Bootstrap;
    declaration.target_value = ValueKind::Bootstrap;
    let target =
        antecedent_io::quantity_wire::ScientificQuantityWire::from(&declaration.target.quantity);
    let source = draws_table(64, 2., 0.5, DistributionMeaningWire::Bootstrap);
    let weights: Vec<f64> = (1..=64).map(f64::from).collect();
    let mut metadata = source.metadata().clone();
    metadata.weights = Some(weights.clone());
    let source = DistributionArtifact::new(metadata, source.draws().to_vec()).unwrap();
    let bridge = PreparedScientificBridgeDistribution::prepare(declaration).unwrap();
    let plan = bridge.compile_sampling(source.clone(), None, 13, &ctx).unwrap();
    assert_eq!(plan.plan_view().route().as_str(), "SamplingDistributionBridge");
    assert!(plan.plan_view().unit_support().is_some());
    let live = plan.execute(&ctx).unwrap();
    for (before, after) in
        source.draws().chunks_exact(2).zip(live.distribution().draws().chunks_exact(2))
    {
        assert_eq!(after, &[3. - 2. * before[0], before[1]]);
    }
    let expected = source
        .draws()
        .chunks_exact(2)
        .zip(&weights)
        .map(|(before, weight)| weight * (3. - 2. * before[0]))
        .sum::<f64>()
        / weights.iter().sum::<f64>();
    assert!((live.mean() - expected).abs() < 1e-12);
    let mapped = live.distribution();
    assert_eq!(mapped.semantic(), DistributionMeaningWire::Bootstrap);
    assert_eq!(mapped.metadata().identity.quantities[0], target);
    assert_eq!(mapped.metadata().weights, source.metadata().weights);
    assert_eq!(mapped.metadata().calibration, DistributionCalibration::NotMeasured);
    assert_eq!(live.claim().alignment_identity, source.alignment_identity().unwrap());

    let artifact = live.export("compiled-sampling-bridge").unwrap();
    let replay =
        consume_scientific_bridge_distribution_artifact(&artifact.bytes, Some(&artifact.identity))
            .unwrap();
    assert_eq!(replay.identity, artifact.identity);
    assert_eq!(replay.bridged.claim().value_kind, ValueKind::Bootstrap);
    assert_eq!(replay.bridged.claim().draws_digest, live.claim().draws_digest);
    assert_eq!(replay.bridged.claim().source_claim_id, live.claim().source_claim_id);
    assert_eq!(replay.bridged.distribution().metadata(), mapped.metadata());
    assert_eq!(replay.bridged.distribution().draws(), mapped.draws());
    assert!(plan.execute(&ctx.clone().with_memory_limit(Some(1))).is_err());
    let mut stop = ctx.clone();
    stop.cancellation = antecedent_core::CancellationToken::cancel_after_checks(9);
    assert!(plan.execute(&stop).is_err());
    assert!(stop.cancellation.is_requested());
    assert_eq!(plan.execute(&ctx).unwrap().distribution().draws(), live.distribution().draws());
}

#[test]
fn compiled_identified_set_bridge_reopens_the_sharp_target_interval() {
    use crate::analysis::kernel_programs::bridge_images::{
        BridgeImageRequest, BridgeImageResult, consume_bridge_image,
    };
    use antecedent_contract::bridge::{FixedBridgeDomain, IdentifiedSetSource, ValueInterval};
    crate::evidence_unit!("capability", "propagation_chain.identified_set_bridge");
    let ctx = ExecutionContext::for_tests(9);
    let mut bridge = contract(BridgeMapping::Affine { intercept: 1., slope: -2. }, None, None);
    bridge.source_value = ValueKind::IdentifiedSet;
    bridge.target_value = ValueKind::IdentifiedSet;
    let source = IdentifiedSetSource {
        quantity: bridge.source.quantity.clone(),
        set: antecedent_core::IdentifiedSet::try_new(-2., 3.).unwrap(),
        claim_identity: SemanticDigest::from_bytes([91; 32]),
    };
    let plan = crate::Study::compile_bridge_image(
        BridgeImageRequest::IdentifiedSet {
            bridge: Box::new(bridge),
            source,
            domain: FixedBridgeDomain(ValueInterval { low: -3., high: 4. }),
        },
        &ctx,
    )
    .unwrap();
    let direct = plan.execute(&ctx).unwrap();
    let program = plan.lowered().identity();
    let bytes = plan.export("decreasing-set", &ctx).unwrap();
    let replay = consume_bridge_image(&bytes, program, direct.identity(), &ctx).unwrap();
    let BridgeImageResult::IdentifiedSet(bounds) = replay else {
        panic!("expected sharp interval")
    };
    assert_eq!(bounds.set, antecedent_core::IdentifiedSet::try_new(-5., 5.).unwrap());
    let independent_bound = antecedent_core::IdentifiedSet::try_new(2., 9.).unwrap();
    assert_eq!(
        bounds.set.intersect(&independent_bound).unwrap(),
        antecedent_core::IdentifiedSet::try_new(2., 5.).unwrap()
    );
    assert!(
        consume_bridge_image(&bytes, program, SemanticDigest::from_bytes([0; 32]), &ctx).is_err()
    );
}

/// A weighted joint table over `quantities`, one row per entry of `rows`.
fn weighted_joint_table(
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
    .expect("identity");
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
    .expect("table")
}

/// The compiled vector image of a weighted outcome table maps every row by its declared affine
/// terms: with rows `(x0, x1)` of `(1, 3)`, `(2, 2)` and `(4, 1)` at weights `2, 1, 3`,
/// `total = (1 + x0) + 2 x1` is `8, 7, 7` and `difference = x0 - x1` is `-2, 0, 3`, whose
/// weighted mean is `(-4 + 0 + 9) / 6 = 5/6`. The rows keep their weights, and the stored image
/// replays to the same identity.
#[test]
fn compiled_joint_outcome_bridge_maps_each_weighted_row_by_its_affine_terms() {
    use crate::analysis::kernel_programs::bridge_images::{
        BridgeImageRequest, BridgeImageResult, JointOutcomeMap, JointOutcomeTerm,
        consume_bridge_image,
    };
    use antecedent_contract::bridge::{FixedBridgeDomain, ValueInterval};
    crate::evidence_unit!("capability", "propagation_chain.joint_outcome_bridge");
    let inputs = [quantity("trial:biomarker", "mmol_per_l"), quantity("trial:cost", "usd")];
    let source = weighted_joint_table(
        DistributionMeaningWire::EmpiricalOutcome,
        &inputs,
        &[&[1., 3.], &[2., 2.], &[4., 1.]],
        vec![2., 1., 3.],
    );
    let term = |input: usize, output: &str, intercept: f64, slope: f64| {
        let mut declaration = contract(BridgeMapping::Affine { intercept, slope }, None, None);
        declaration.source_value = ValueKind::JointOutcomeLaw;
        declaration.target_value = ValueKind::JointOutcomeLaw;
        declaration.source.quantity = inputs[input].clone();
        declaration.target.quantity = quantity(output, "log_hazard");
        JointOutcomeTerm {
            contract: declaration,
            domain: FixedBridgeDomain(ValueInterval { low: 0., high: 5. }),
        }
    };
    let map = JointOutcomeMap {
        outputs: vec![
            vec![term(1, "total", 0., 2.), term(0, "total", 1., 1.)],
            vec![term(0, "difference", 0., 1.), term(1, "difference", 0., -1.)],
        ],
    };
    let ctx = ExecutionContext::for_tests(91);
    let plan = crate::Study::compile_bridge_image(
        BridgeImageRequest::JointOutcomes { map, source: source.clone() },
        &ctx,
    )
    .unwrap();
    assert_eq!(plan.plan_view().route().as_str(), "JointOutcomeBridge");
    let direct = plan.execute(&ctx).unwrap();
    let BridgeImageResult::JointOutcomes(image) = &direct else {
        panic!("expected the joint outcome image")
    };
    assert_eq!(image.distribution.draws(), &[8., -2., 7., 0., 7., 3.]);
    assert_eq!(image.distribution.metadata().weights, Some(vec![2., 1., 3.]));
    assert!((image.distribution.mean(1).unwrap() - 5. / 6.).abs() < 1e-12);
    let program = plan.lowered().identity();
    let bytes = plan.export("joint-outcomes", &ctx).unwrap();
    let replay = consume_bridge_image(&bytes, program, direct.identity(), &ctx).unwrap();
    assert_eq!(replay.identity(), direct.identity());
}

/// The compiled joint posterior image evaluates the source and both coefficient shifts on the
/// same row: the reference line `y = x` shifted by `(a, b)` maps rows `(x, a, b)` of `(0, 0, 0)`,
/// `(1, 1, 2)`, `(2, 0, -1)` and `(3, 0, 3)` at weights `1, 2, 3, 2` to `a + (1 + b) x`, that is
/// atoms `0` (mass 4/8), `4` (2/8) and `12` (2/8). The equal-tailed half-mass interval is the
/// 1/4 and 3/4 quantiles `[0, 4]`, which hold mass 3/4. Recoupling the slope shifts of the second
/// and fourth rows moves the atoms to `5` and `9`, so the interval becomes `[0, 5]`.
#[test]
fn compiled_posterior_affine_bridge_takes_the_joint_weighted_quantiles() {
    use crate::analysis::kernel_programs::bridge_images::{
        BridgeImageRequest, BridgeImageResult, PosteriorAffineBridge, consume_bridge_image,
    };
    use antecedent_contract::bridge::{FixedBridgeDomain, ValueInterval};
    crate::evidence_unit!("capability", "propagation_chain.posterior_affine_bridge");
    let bridge = contract(BridgeMapping::Affine { intercept: 0., slope: 1. }, None, None);
    let intercept_shift = quantity("intercept-shift", "log_hazard");
    let slope_shift = quantity("slope-shift", "log_hazard/mmol_per_l");
    let columns = [bridge.source.quantity.clone(), intercept_shift.clone(), slope_shift.clone()];
    let map = PosteriorAffineBridge {
        contract: bridge,
        intercept_shift,
        slope_shift,
        domain: FixedBridgeDomain(ValueInterval { low: 0., high: 3. }),
    };
    let ctx = ExecutionContext::for_tests(87);
    let interval = |rows: &[&[f64]]| {
        let source = weighted_joint_table(
            DistributionMeaningWire::CausalFunctionalPosterior,
            &columns,
            rows,
            vec![1., 2., 3., 2.],
        );
        let plan = crate::Study::compile_bridge_image(
            BridgeImageRequest::JointPosterior { map: Box::new(map.clone()), source, level: 0.5 },
            &ctx,
        )
        .unwrap();
        assert_eq!(plan.plan_view().route().as_str(), "PosteriorAffineBridge");
        let direct = plan.execute(&ctx).unwrap();
        let program = plan.lowered().identity();
        let bytes = plan.export("joint-posterior", &ctx).unwrap();
        let replay = consume_bridge_image(&bytes, program, direct.identity(), &ctx).unwrap();
        assert_eq!(replay.identity(), direct.identity());
        let BridgeImageResult::JointPosterior(value) = direct else {
            panic!("expected the posterior interval")
        };
        value
    };
    let paired = interval(&[&[0., 0., 0.], &[1., 1., 2.], &[2., 0., -1.], &[3., 0., 3.]]);
    assert_eq!(paired.endpoints.map(f64::to_bits), [0., 4.].map(f64::to_bits));
    assert_eq!(paired.attained_mass.to_bits(), 0.75_f64.to_bits());
    let recoupled = interval(&[&[0., 0., 0.], &[1., 1., 3.], &[2., 0., -1.], &[3., 0., 2.]]);
    assert_eq!(recoupled.endpoints.map(f64::to_bits), [0., 5.].map(f64::to_bits));
    assert_ne!(recoupled.identity, paired.identity);
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "The same sealed fixture checks numeric replay and resource cancellation."
)]
fn stored_trial_images_replay_numerically_without_current_coverage_and_preserve_resource_stops() {
    use crate::Study;
    use crate::analysis::composition::{
        BundleLimits, BundleStage, NodeStatus, SuppliedSources, export_bundle,
        standard_consumer_with_context,
    };
    use crate::analysis::kernel_programs::bridge_images::{
        BridgeImageRequest, BridgeImageResult, TrialBridgeExperiment, TrialBridgeReleaseDesign,
        TrialMeanStudy, consume_bridge_image,
    };
    use antecedent_io::bridge_interval_decision::BridgeIntervalReading;
    crate::evidence_unit!("capability", "propagation_chain.trial_bridge_percentile_interval");
    crate::evidence_unit!("capability", "propagation_chain.bridge_interval_threshold");

    let mut bridge = contract(
        BridgeMapping::TrialLevelLinear(TrialLevelValidation {
            trials: (0..24)
                .map(|i| {
                    let x = (f64::from(i) - 11.5) / 12.0;
                    TrialEffectPair {
                        surrogate_effect: x,
                        terminal_effect: 0.1 + 0.9 * x + 0.1 * x * x,
                    }
                })
                .collect(),
            min_trials: 3,
            min_r_squared: 0.0,
        }),
        None,
        Some(SourceMappingDependence::SharedTrialMean {
            evidence: "meta-analysis:ckd-2024".into(),
        }),
    );
    bridge.source_value = ValueKind::Bootstrap;
    bridge.target_value = ValueKind::Bootstrap;
    let quantity = bridge.target.quantity.clone();
    let interval = BridgeImageRequest::TrialConfidence(Box::new(TrialBridgeExperiment {
        contract: bridge,
        study: TrialMeanStudy::Shared,
        level: 0.95,
        seed: 323,
        replicates: 399,
        release_design: Some(TrialBridgeReleaseDesign::SharedUniformGaussianV1),
    }));
    let threshold = BridgeImageRequest::IntervalThreshold {
        interval: Box::new(interval.clone()),
        quantity,
        threshold: 0.0,
    };
    let ctx = ExecutionContext::for_tests(31);
    let mut builder = BundleBuilder::new();
    for (id, request) in [("interval", interval), ("threshold", threshold)] {
        let plan = Study::compile_bridge_image(request.clone(), &ctx).unwrap();
        let program = plan.lowered().identity();
        // This size is outside the registered release grid. The interval is still published;
        // only its calibration slot says no record measured it (calibration annotates).
        assert!(plan.execute(&ctx).is_ok());
        let numerical = request.replay_image(&ctx).unwrap();
        let expected = numerical.identity();
        let bytes = request.export(&numerical, program, id).unwrap();
        let live = consume_bridge_image(&bytes, program, expected, &ctx).unwrap();
        assert_eq!(live.identity(), expected);
        match live {
            BridgeImageResult::TrialConfidence(value) => assert!(!value.is_calibrated()),
            BridgeImageResult::IntervalThreshold(value) => {
                assert!(matches!(value.reading, BridgeIntervalReading::SamplingNominal));
                assert!(value.interval_coverage_record.is_none());
            }
            _ => panic!("unexpected historical result"),
        }
        let limited = ExecutionContext::for_tests(31).with_memory_limit(Some(1));
        let err = consume_bridge_image(&bytes, program, expected, &limited).unwrap_err();
        assert!(err.is_resource_refusal());
        builder.add_detected_artifact(Some(id), &bytes).unwrap();
    }
    builder.connect("interval", "threshold").unwrap();
    let bundle = builder.build().unwrap();
    let bytes = export_bundle(&bundle, "historical-trial-bridge").unwrap();
    let consume = |ctx: &ExecutionContext| {
        standard_consumer_with_context(ctx)
            .consume(
                &bytes,
                &BundleLimits::default(),
                bundle.identity(),
                &SuppliedSources::default(),
            )
            .unwrap()
    };
    let replayed = consume(&ctx);
    assert!(replayed.all_replayed());
    for id in ["interval", "threshold"] {
        assert_eq!(replayed.node(id).unwrap().facts["interval_reading"], "sampling_nominal");
    }
    let cancelled = ExecutionContext::for_tests(31);
    cancelled.cancellation.cancel();
    let limited = ExecutionContext::for_tests(31).with_memory_limit(Some(1));
    for (controls, wanted) in
        [(cancelled, BundleStage::ExecutionCancelled), (limited, BundleStage::ResourceRefused)]
    {
        let refused = consume(&controls);
        assert!(matches!(
            refused.node("interval").unwrap().status,
            NodeStatus::Failed { stage, .. } if stage == wanted
        ));
    }
}
