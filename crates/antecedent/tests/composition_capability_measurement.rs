//! Exact points for composition products that a source assay does not yet name.
//!
//! Each law is finite and enumerated in the test. The scored vector is the
//! product the capability record already declares, read from the public
//! composition API. The posterior draw intervals are scored against the
//! analytic quantiles of a known Gaussian posterior.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use std::sync::Arc;

use antecedent::analysis::PreparedStudy;
use antecedent::analysis::checked_claim_composition::{
    PreparedClaimParent, compose_checked_study_claims,
};
use antecedent::analysis::composition::{
    BundleBuilder, SuppliedSources, consume, export_bundle, mean_decision_bytes,
};
use antecedent::analysis::design_ranking::{DesignRankingRequestWire, evaluate};
use antecedent::analysis::input_decision_programs::compile_supported_input_decision;
use antecedent::analysis::joint_law_propagation::{
    published_aligned_draw_moments, published_interventional_probability_above,
    published_loaded_joint_moments, published_posterior_interval,
};
use antecedent::analysis::native_claims::{
    NativeDecisionSource, NativeResponseClaim, NativeResponseContext,
};
use antecedent::inference::{MappedTransferSpec, mapped_posterior_transfer_with};
use antecedent::planner::lowered::ProblemTarget;
use antecedent::{Dag, DenseNodeId, RefuteSuite, Study};
use antecedent_contract::{
    CheckedCausalContract, CheckedWorldPointLimits, ClaimEnvelope, ClaimOperation,
    DistributionMeaning, ExternalCapability, ExternalResponse, ExternalResult,
    ExternalResultHeader, ExternalScientificObject, ExternalTrustState, ExternalUncertaintyMeaning,
    LawProviderContract, ProgramBinding, ProviderObjectIdentity, QuantityRole, ScientificQuantity,
    bind_external_result,
};
use antecedent_core::{
    AssumptionSet, AverageEffectQuery, CausalQuery, CausalResponse, CausalSchemaBuilder,
    ContinuousDomain, CredibleDraws, ExecutionContext, GridSpec, IdentificationStatus,
    IntervalInterpretation, Intervention, InterventionContrast, InterventionWorld,
    ResponseFunctional, ResponseIdentification, ResponseUncertainty, ResponseValue,
    ScientificTarget, ScientificWorldId, SupportRegion, SupportReport, SupportStatus, TargetForm,
    Value, VariableId, WorldCollection,
};
use antecedent_data::TabularData;
use antecedent_design::composition_boundary::{
    DecisionInput, SupportPolicy, TrustEvidence, TrustRequirement,
};
use antecedent_design::decision_artifact::{
    DecisionContractArtifact, DecisionResultArtifact, source_digest,
};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, DecisionFunctional,
    HardConstraint, StructuralPolicy, Tail, UtilityExpr,
};
use antecedent_design::decision_eval::{evaluate_contract, evaluate_functional};
use antecedent_design::design_ranking_artifact::{ConsumeExpectation, DesignRankingArtifactWire};
use antecedent_design::rollout_artifact::{
    RolloutArtifact, RolloutExpectation, RolloutSource, StateInterpretation,
};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::{DistributionMeaningWire, ScientificQuantityWire};
use antecedent_io_core::external_claim_artifact::ExternalClaimArtifact;
use antecedent_prob::{GaussianCoefficientPrior, PriorSet, PriorSpec};
use antecedent_test_support::{conformance_dir, read_fixture_bytes};
use serde_json::json;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts, gaussian};

const LEVEL: f64 = 0.95;

fn score(
    unit: &'static str,
    product: &'static str,
    test: &'static str,
    query: &'static str,
    rows: u64,
    got: &[f64],
    want: &[f64],
) {
    let passed = got.len() == want.len()
        && got.iter().zip(want).all(|(left, right)| (left - right).abs() <= 1e-12);
    assert!(passed, "{test}: {got:?} vs {want:?}");
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product);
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
            row_count: rows,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(got, passed);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

fn outcome(variable: &str, regime: &str, functional: &str, units: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: units.into(),
        population_id: "target".into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: functional.into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn joint_law(
    columns: &[ScientificQuantity],
    rows: &[&[f64]],
    supported: Vec<bool>,
) -> DistributionArtifact {
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        columns,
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
    let mut draws = Vec::new();
    for row in rows {
        draws.extend_from_slice(row);
    }
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [rows.len(), columns.len()],
            weights: None,
            supported: Some(supported),
            calibration: DistributionCalibration::Exact,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .unwrap()
}

/// Four aligned draws. `pair` is the row-wise product and `sure` is four times dose 1.
///
/// ```text
/// draw   dose 1   dose 2   dose 3
///   0       2        8       10
///   1       4        2        0
///   2       6        6       10
///   3       8        4        0
/// ```
///
/// `pair` is 16, 8, 36, 32 so its mean is 23, not the product of the marginal
/// means 25. `sure` is 8, 16, 24, 32 so its mean is 20. Only draw 1 is at most
/// 10, so `P(pair <= 10) = 1/4`. Dose 3 is outside support and is withheld.
#[allow(
    clippy::too_many_lines,
    reason = "one enumerated law, then the claim, the contract, and the scored decision"
)]
fn native_decision() -> Vec<f64> {
    let schema = CausalSchemaBuilder::new()
        .continuous("dose")
        .treatment()
        .continuous("y")
        .unit("mmHg")
        .outcome()
        .build()
        .unwrap();
    let grid = vec![1.0, 2.0, 3.0];
    let columns = [vec![2.0, 4.0, 6.0, 8.0], vec![8.0, 2.0, 6.0, 4.0], vec![10.0, 0.0, 10.0, 0.0]];
    let response = CausalResponse {
        estimand: ResponseFunctional::MeanCurve {
            outcome: schema.id_of("y").unwrap(),
            treatment: ContinuousDomain::new(
                schema.id_of("dose").unwrap(),
                GridSpec::Values(Arc::from(grid.clone())),
            ),
        },
        identification_status: IdentificationStatus::NonparametricallyIdentified,
        estimate: ResponseIdentification::PointIdentified(ResponseValue::Surface {
            grid: Arc::from(grid),
            dimension: 1,
            mean: Arc::from(vec![5.0, 5.0, 5.0]),
        }),
        uncertainty: ResponseUncertainty::PointwiseBand {
            level: 0.9,
            lower: Arc::from(vec![2.0, 2.0, 0.0]),
            upper: Arc::from(vec![8.0, 8.0, 10.0]),
            interpretation: IntervalInterpretation::Credible,
            draws: Some(CredibleDraws::columns(4, &columns)),
        },
        support: SupportReport {
            status: SupportStatus::OutsideEmpiricalSupport,
            query_region: SupportRegion {
                minima: Arc::from(vec![1.0]),
                maxima: Arc::from(vec![3.0]),
            },
            diagnostics: vec![],
            warnings: vec![],
            point_status: Some(Arc::from(vec![
                SupportStatus::Supported,
                SupportStatus::Supported,
                SupportStatus::OutsideEmpiricalSupport,
            ])),
        },
        assumptions: AssumptionSet::new(),
        provenance_id: "op-1".into(),
        horizon_identification: None,
        interaction_structurally_zero: false,
    };
    let context = NativeResponseContext {
        program: ProgramBinding {
            graph_id: "graph:g".into(),
            contract_id: "contract:c".into(),
            treatment_id: "dose".into(),
            outcome_id: "y".into(),
            population_id: "target".into(),
            intervention_kind: "do".into(),
            horizon: 0,
            dose_grid: vec![1.0, 2.0, 3.0],
            dose_units: "mg".into(),
            outcome_units: "mmHg".into(),
            functional_id: "mean".into(),
            transform_id: "identity".into(),
        },
        snapshot_id: "snap-1".into(),
        rng_id: "pcg:seed=7".into(),
        calibration: DistributionCalibration::NotMeasured,
    };
    let quantity = |dose: &str| outcome("y", &format!("do(dose={dose})"), "mean", "mmHg");
    let action = |id: &str, doses: &[&str], utility: UtilityExpr| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: doses.iter().map(|dose| quantity(dose)).collect(),
        utility,
    };
    let contract = DecisionContract {
        actions: vec![
            action(
                "pair",
                &["1", "2"],
                UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(1)),
            ),
            action(
                "sure",
                &["1"],
                UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(4.0)),
            ),
        ],
        utility_units: "util".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    };
    let claim = NativeResponseClaim::from_response(&response, &schema, &context).unwrap();
    let requirement = contract.source_requirement().unwrap().unwrap();
    let input = claim.decision_source(&requirement).unwrap();
    let NativeDecisionSource::JointLaw(artifact) = &input.source else {
        panic!("the product of two coordinates needs the aligned law");
    };
    let result = evaluate_contract(&contract, artifact).unwrap();
    let probability = evaluate_functional(
        &contract,
        "pair",
        DecisionFunctional::Probability { threshold: 10.0, tail: Tail::Lower },
        artifact,
    )
    .unwrap();
    vec![result.actions[0].expected_utility, result.actions[1].expected_utility, probability.value]
}

/// Two equally likely rows `(2, 6, 3, 0.25)` and `(2, 1, 7, 0.75)`.
///
/// `wait` reads the first column, `treat` subtracts 1 from the second, and
/// `extend` subtracts 3 from the third. The utilities are `(2, 5, 0)` and
/// `(2, 0, 4)`, so the means are `(2, 2.5, 2)`. The row-wise maxima are 5 and
/// 4, so perfect information is `4.5 - 2.5 = 2`.
fn multi_source_decision() -> Vec<f64> {
    let columns = vec![
        outcome("y", "do(a=0)", "outcome", "mmHg"),
        outcome("y", "do(a=1)", "outcome", "mmHg"),
        outcome("y", "do(a=2)", "outcome", "mmHg"),
        outcome("response_rate", "observational", "state", "dimensionless"),
    ];
    let law = joint_law(&columns, &[&[2.0, 6.0, 3.0, 0.25], &[2.0, 1.0, 7.0, 0.75]], vec![true; 4]);
    let minus = |constant: f64| {
        UtilityExpr::difference(UtilityExpr::Input(0), UtilityExpr::Const(constant))
    };
    let action = |id: &str, column: &ScientificQuantity, utility: UtilityExpr| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![column.clone()],
        utility,
    };
    let contract = DecisionContract {
        actions: vec![
            action("wait", &columns[0], UtilityExpr::Input(0)),
            action("treat", &columns[1], minus(1.0)),
            action("extend", &columns[2], minus(3.0)),
        ],
        utility_units: "util".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    };
    let input = DecisionInput::from_distribution_artifact(
        "joint",
        &law,
        &TrustEvidence::External(ExternalTrustState::ExternallyAttested { attestor: "lab".into() }),
        TrustRequirement::Unrestricted,
    )
    .unwrap();
    let ctx = ExecutionContext::for_tests(22_050);
    let decided = compile_supported_input_decision(
        contract,
        vec![input],
        SupportPolicy::compare_supported(),
        &ctx,
    )
    .unwrap()
    .execute(&ctx)
    .unwrap();
    vec![
        decided.outcomes[0].expected_utility,
        decided.outcomes[1].expected_utility,
        decided.outcomes[2].expected_utility,
        decided.evpi.unwrap(),
    ]
}

/// Four equally likely rows of `(p, q, safe)`.
///
/// `risky = E[p q] = (4 + 0 + 4 + 0) / 4 = 2` and `safe = max(3, 0) = 3`.
/// Three of the four `q` values are at most 5, so the 0.75 chance constraint holds.
fn bundle_decision() -> Vec<f64> {
    let columns = vec![
        outcome("p", "do(a=1)", "outcome", "units"),
        outcome("q", "do(a=1)", "outcome", "units"),
        outcome("safe", "do(a=0)", "outcome", "units"),
    ];
    let law = joint_law(
        &columns,
        &[&[1.0, 4.0, 3.0], &[3.0, 0.0, 3.0], &[2.0, 2.0, 3.0], &[0.0, 6.0, 3.0]],
        vec![true; 3],
    );
    let contract = DecisionContract {
        actions: vec![
            DecisionAction {
                id: "risky".into(),
                kind: ActionKind::Intervention,
                inputs: vec![columns[0].clone(), columns[1].clone()],
                utility: UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(1)),
            },
            DecisionAction {
                id: "safe".into(),
                kind: ActionKind::Policy,
                inputs: vec![columns[2].clone()],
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
    };
    let result = evaluate_contract(&contract, &law).unwrap();
    let distribution = law.to_bytes("distribution").unwrap();
    let contract_bytes =
        DecisionContractArtifact::new(contract).unwrap().to_bytes("contract").unwrap();
    let result_bytes = DecisionResultArtifact::new(result, &law).to_bytes("result").unwrap();
    let mut builder = BundleBuilder::new();
    builder.add_detected_artifact(Some("distribution"), &distribution).unwrap();
    builder.add_detected_artifact(Some("contract"), &contract_bytes).unwrap();
    builder.add_detected_artifact(Some("result"), &result_bytes).unwrap();
    builder.connect("distribution", "result").unwrap();
    builder.connect("contract", "result").unwrap();
    let bundle = builder.build().unwrap();
    let bytes = export_bundle(&bundle, "composed").unwrap();
    let consumed = consume(&bytes, bundle.identity(), &SuppliedSources::default()).unwrap();
    consumed.require_verified().unwrap();
    vec![
        consumed.value("result", "risky.expected_utility").unwrap(),
        consumed.value("result", "safe.expected_utility").unwrap(),
    ]
}

#[doc = "antecedent-measurement-group 2204 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.native_response_claim_source native_response_claims.1 cov.native_response.not_applicable.frequentist.none.l95.native_response_matches_the_aligned_law.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn native_response_matches_the_aligned_law() {
    score(
        "propagation_chain.native_response_claim_source",
        "native_response_claims.1",
        "native_response_matches_the_aligned_law",
        "NativeResponse",
        4,
        &native_decision(),
        &[23.0, 20.0, 0.25],
    );
}

#[doc = "antecedent-measurement-group 2205 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.composition_multi_source multi_source_acceptance.1 cov.multi_source.not_applicable.frequentist.none.l95.multi_source_matches_the_two_row_law.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn multi_source_matches_the_two_row_law() {
    score(
        "propagation_chain.composition_multi_source",
        "multi_source_acceptance.1",
        "multi_source_matches_the_two_row_law",
        "MultiSource",
        2,
        &multi_source_decision(),
        &[2.0, 2.5, 2.0, 2.0],
    );
}

#[doc = "antecedent-measurement-group 2206 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.bundle_recomputation composition_bundle.1 cov.composition_bundle.not_applicable.frequentist.none.l95.bundle_reports_the_enumerated_decision.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn bundle_reports_the_enumerated_decision() {
    score(
        "propagation_chain.bundle_recomputation",
        "composition_bundle.1",
        "bundle_reports_the_enumerated_decision",
        "CompositionBundle",
        4,
        &bundle_decision(),
        &[2.0, 3.0],
    );
}

/// One scored comparison with its own criterion, for products whose truth is
/// not a single vector compared at `1e-12`.
#[allow(clippy::too_many_arguments, reason = "the record coordinates of one scored product")]
fn fixture(
    unit: &'static str,
    product: &'static str,
    test: &'static str,
    query: &'static str,
    label: &'static str,
    rows: u64,
    values: &[f64],
    passed: bool,
    criterion: &str,
) {
    assert!(passed, "{test}: {values:?}");
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: label, interval: "none" }, LEVEL)
            .labelled(label)
            .measures("capability", unit)
            .for_product(product);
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
            row_count: rows,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values.to_vec(), passed);
    tally.assert_exact_fixture(criterion);
}

fn near(got: f64, want: f64, tolerance: f64) -> bool {
    (got - want).abs() <= tolerance
}

fn law_identity(
    meaning: DistributionMeaningWire,
    columns: &[ScientificQuantity],
) -> DistributionIdentity {
    DistributionIdentity::new(
        meaning,
        columns,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "enumerated".into(),
            provider_id: "exact-law".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "enumeration-1".into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .unwrap()
}

fn law(
    identity: DistributionIdentity,
    width: usize,
    draws: Vec<f64>,
    weights: Option<Vec<f64>>,
) -> DistributionArtifact {
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [draws.len() / width, width],
            weights,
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

/// The consumer reads the exported bytes under an identity it built itself.
fn reread(artifact: &DistributionArtifact) -> DistributionArtifact {
    let identity = artifact.metadata().identity.clone();
    DistributionArtifact::from_bytes(&artifact.to_bytes("law").unwrap(), &identity).unwrap()
}

fn coefficient(name: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: name.into(),
        variable_name: name.into(),
        role: QuantityRole::Covariate,
        units: "dimensionless".into(),
        population_id: "population-1".into(),
        regime_id: "observed".into(),
        horizon: 0,
        functional_id: "coefficient".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn posterior_quantity(meaning: DistributionMeaningWire) -> ScientificQuantity {
    if meaning == DistributionMeaningWire::ParameterPosterior {
        coefficient("beta")
    } else {
        outcome("theta", "do(t=1)", "state", "dimensionless")
    }
}

/// Standardized type-7 tail errors of the equal-tailed posterior draw interval.
///
/// The posterior is `N(0, 1)`, so the lower and upper bounds of mass `m` estimate
/// `-z` and `z` with `z = Phi^-1((1 + m) / 2)`. The sample quantile's standard
/// error at tail `p` with `n` draws is `sqrt(p (1 - p) / n) / phi(z)`. Over 200
/// independent draw sets per cell, each tail's mean standardized error must be
/// below 0.3 in absolute value and its root mean square below 1.4.
#[allow(clippy::cast_precision_loss, reason = "draw and repetition counts are small")]
fn gaussian_tail_errors(meaning: DistributionMeaningWire, seed: u64) -> (Vec<f64>, bool) {
    const REPETITIONS: u64 = 200;
    let quantity = posterior_quantity(meaning);
    let ctx = ExecutionContext::for_tests(seed);
    let mut values = Vec::new();
    let mut passed = true;
    for mass in [0.5, 0.9] {
        let tail = (1.0 - mass) / 2.0;
        let z = -antecedent_stats::normal_ppf(tail);
        let density = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
        for n in [500_usize, 2000] {
            let se = (tail * (1.0 - tail) / n as f64).sqrt() / density;
            let (mut lower, mut upper) = ((0.0, 0.0), (0.0, 0.0));
            for rep in 0..REPETITIONS {
                let mut draw = gaussian(seed ^ (rep << 20) ^ (n as u64) ^ mass.to_bits());
                let draws: Vec<f64> = (0..n).map(|_| draw()).collect();
                let identity = law_identity(meaning, std::slice::from_ref(&quantity));
                let artifact = reread(&law(identity, 1, draws, None));
                let Ok((low, high)) = published_posterior_interval(&artifact, 0, mass, &ctx) else {
                    return (values, false);
                };
                let (a, b) = ((low + z) / se, (high - z) / se);
                lower = (lower.0 + a, lower.1 + a * a);
                upper = (upper.0 + b, upper.1 + b * b);
            }
            let count = REPETITIONS as f64;
            for (sum, squares) in [lower, upper] {
                let (bias, rms) = (sum / count, (squares / count).sqrt());
                passed &= bias.abs() < 0.3 && rms < 1.4;
                values.extend([bias, rms]);
            }
        }
    }
    (values, passed)
}

fn claim_limits() -> CheckedWorldPointLimits {
    CheckedWorldPointLimits {
        max_target_work: 200_000,
        max_target_payload_bytes: 2_000_000,
        max_target_depth: 64,
        max_memory_bytes: 64_000_000,
        max_terms: 16,
        max_comparisons: 128,
        max_world_actions: 32,
        max_assumption_records: 128,
        max_evidence_references: 32,
        max_evidence_bytes: 4096,
    }
}

fn dose_data() -> TabularData {
    let treatment: Vec<f64> = (0..240).map(|i| (f64::from(i) - 120.0) / 40.0).collect();
    let outcome: Vec<f64> = treatment
        .iter()
        .zip(0..240_u32)
        .map(|(t, i)| 3.0 * t + 0.1 * (f64::from(i % 5) - 2.0))
        .collect();
    TabularData::from_f64_columns([("t", treatment.as_slice()), ("y", outcome.as_slice())]).unwrap()
}

fn prepared_dose(data: &TabularData, level: f64, ctx: &ExecutionContext) -> PreparedStudy {
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let mut query =
        AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    query.active = Intervention::set(VariableId::from_raw(0), Value::f64(level));
    Study::tabular(data.clone())
        .graph(graph)
        .query(CausalQuery::AverageEffect(query))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .prepare(ctx)
        .unwrap()
}

fn scientific_target(study: &PreparedStudy) -> &ScientificTarget {
    let ProblemTarget::Target(target) = study.plan().lowered().unwrap().scientific().target()
    else {
        panic!("scalar scientific target")
    };
    target
}

/// The linear combination `w0 (do(t=1) - do(t=0)) + w1 (do(t=2) - do(t=0))` over
/// the worlds of the two prepared contrasts.
#[allow(clippy::float_cmp, reason = "world coefficients are declared constants")]
fn combined_target(
    first: &ScientificTarget,
    second: &ScientificTarget,
    weights: [f64; 2],
) -> ScientificTarget {
    let TargetForm::Contrast(a) = first.form() else { panic!("first ATE") };
    let TargetForm::Contrast(b) = second.form() else { panic!("second ATE") };
    let world = |c: &InterventionContrast, coefficient: f64| {
        let term = c.terms().into_iter().find(|t| t.coefficient == coefficient).unwrap();
        c.worlds().get(term.world).unwrap().clone()
    };
    let raw = [
        (world(a, -1.0), -(weights[0] + weights[1])),
        (world(a, 1.0), weights[0]),
        (world(b, 1.0), weights[1]),
    ];
    let raw: Vec<_> = raw.into_iter().filter(|(_, coefficient)| *coefficient != 0.0).collect();
    let mut terms = Vec::new();
    let worlds: Vec<_> = raw
        .into_iter()
        .enumerate()
        .map(|(i, (w, coefficient))| {
            let id = ScientificWorldId::from_raw(u32::try_from(i).unwrap());
            terms.push((id, coefficient));
            InterventionWorld::new(
                id,
                w.action().clone(),
                i == 0,
                w.binding().clone(),
                w.time().clone(),
            )
            .unwrap()
        })
        .collect();
    let contrast = InterventionContrast::linear(
        WorldCollection::new(worlds).unwrap(),
        terms,
        ScientificWorldId::from_raw(0),
    )
    .unwrap();
    ScientificTarget::new(
        TargetForm::Contrast(contrast),
        first.assumptions().clone(),
        first.inference(),
    )
}

fn prepared_claim(
    study: &PreparedStudy,
    data: &TabularData,
    ctx: &ExecutionContext,
) -> ClaimEnvelope {
    let result = study.estimate(data, ctx).unwrap();
    result.claim(&study.contract_for_result(&result).unwrap(), ctx).unwrap()
}

/// A contrast `(1, -1)` and an aggregate `(1/4, 3/4)` of two prepared claims.
/// The composed point must be the declared linear combination of the parents.
fn checked_study_claim() -> (Vec<f64>, Vec<f64>) {
    let execution = ExecutionContext::for_tests(17);
    let data = dose_data();
    let first = prepared_dose(&data, 1.0, &execution);
    let second = prepared_dose(&data, 2.0, &execution);
    let c1 = prepared_claim(&first, &data, &execution);
    let c2 = prepared_claim(&second, &data, &execution);
    let composition = ExecutionContext::for_tests(99);
    let (mut got, mut want) = (Vec::new(), Vec::new());
    for (weights, operation) in
        [([1.0, -1.0], ClaimOperation::Contrast), ([0.25, 0.75], ClaimOperation::Aggregate)]
    {
        let output =
            combined_target(scientific_target(&first), scientific_target(&second), weights);
        let parents = [
            PreparedClaimParent { prepared: &first, claim: &c1, coefficient: weights[0] },
            PreparedClaimParent { prepared: &second, claim: &c2, coefficient: weights[1] },
        ];
        let derived = compose_checked_study_claims(
            &output,
            &parents,
            operation,
            &claim_limits(),
            &composition,
        )
        .unwrap();
        got.push(derived.claim().value.unwrap());
        want.push(weights[0] * c1.value.unwrap() + weights[1] * c2.value.unwrap());
    }
    (got, want)
}

#[doc = "antecedent-measurement-group 2282 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.checked_study_claim_composition composition.checked_study_claim.point.1 cov.checked_study_claim.not_applicable.frequentist.none.l95.checked_study_claim_combines_the_parent_points.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn checked_study_claim_combines_the_parent_points() {
    let (got, want) = checked_study_claim();
    score(
        "propagation_chain.checked_study_claim_composition",
        "composition.checked_study_claim.point.1",
        "checked_study_claim_combines_the_parent_points",
        "CheckedStudyClaim",
        240,
        &got,
        &want,
    );
}

fn parity_quantities() -> Vec<ScientificQuantity> {
    ["x", "y"]
        .iter()
        .map(|name| ScientificQuantity {
            variable_id: (*name).into(),
            variable_name: (*name).into(),
            role: QuantityRole::Outcome,
            units: "units".into(),
            population_id: "target".into(),
            regime_id: "do(a=1)".into(),
            horizon: 0,
            functional_id: "outcome".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        })
        .collect()
}

/// The Python-built law of two equally weighted aligned draws `(0, 0)` and
/// `(1, 2)`, read here under an identity written from constants: means `1/2`
/// and `1`, covariance `1/2` and `E[XY] = 1`.
fn python_built_law_values() -> Vec<f64> {
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &parity_quantities(),
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "enumerated-law".into(),
            provider_id: "exact-law".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "law-snapshot".into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .unwrap();
    let bytes = read_fixture_bytes(
        &conformance_dir("cross_surface"),
        "py_joint_law.bin",
        "run `python python/tests/generate_cross_surface_fixtures.py` from the repo root",
    );
    published_loaded_joint_moments(&bytes, &identity, &ExecutionContext::for_tests(22_830))
        .unwrap()
        .to_vec()
}

#[doc = "antecedent-measurement-group 2283 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.loaded_joint_moments composition_parity.1 cov.language_parity.not_applicable.frequentist.none.l95.python_built_law_reports_the_enumerated_moments.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn python_built_law_reports_the_enumerated_moments() {
    score(
        "propagation_chain.loaded_joint_moments",
        "composition_parity.1",
        "python_built_law_reports_the_enumerated_moments",
        "LanguageParity",
        2,
        &python_built_law_values(),
        &[0.5, 1.0, 0.5, 1.0],
    );
}

/// Two equally likely states `theta = 1/4, 3/4`, actions `wait = 0` and
/// `bet = theta - 1/2`, and a study of two Bernoulli(theta) observations.
///
/// Both actions have prior utility 0. Perfect information is worth
/// `(0 + 1/4) / 2 = 1/8`. Zero successes (probability 5/16) give posterior
/// mean 0.3, one success (3/8) gives 0.5 and two successes (5/16) give 0.7, so
/// only two successes change the action and the study is worth
/// `5/16 * 0.2 = 1/16`.
fn rollout_values() -> Vec<f64> {
    let state = outcome("theta", "do(t=1)", "state", "dimensionless");
    let other = outcome("other", "do(t=1)", "state", "dimensionless");
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &[state.clone(), other],
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "finite-known-law".into(),
            provider_id: "declared-model".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "law-1".into(),
            causal_contract_id: "checked-source".into(),
        },
    )
    .unwrap();
    let source = DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [2, 2],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::NotMeasured,
            trust: DistributionTrust::ExternalAttested,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        vec![0.25, 1.0, 0.75, 2.0],
    )
    .unwrap();
    let digest = source_digest(&source);
    let q = source.quantities()[0].clone();
    let request: DesignRankingRequestWire = serde_json::from_value(json!({
        "decision": {"contract_identity": "bet-terminal", "utility_unit": "utility",
            "action_ids": ["wait", "bet"], "intercepts": [0.0, -0.5], "slopes": [0.0, 1.0],
            "prior": {"kind": "draws", "states": [0.25, 0.75]}},
        "candidates": [{"semantic_id": "sample", "sample_size": 2,
            "cost": {"amount": 0.0, "unit": "utility"},
            "signal": {"prior_id": "law-1", "state_quantity": q, "observation_quantity": q,
                "rng_seed": 3, "evidence_lineage": ["law-1"],
                "conditional_independence": "iid_given_state"},
            "provider": {"kind": "binomial"}}],
        "rng_seed": 3, "source_digests": [digest]
    }))
    .unwrap();
    let ranked = evaluate(request, &ExecutionContext::production_default(0)).unwrap();
    let wire = ranked.artifact();
    let expected = RolloutExpectation {
        source: RolloutSource {
            identity: source.metadata().identity.clone(),
            trust: source.metadata().trust,
            calibration: source.metadata().calibration,
        },
        state: q,
        interpretation: StateInterpretation::InterventionalState,
        source_digest: digest,
        decision: wire.decision.clone(),
        ranking_identity: wire.digest.clone(),
    };
    let artifact = RolloutArtifact::new(
        source.to_bytes("law").unwrap(),
        ranked.export("rank").unwrap(),
        expected,
    )
    .unwrap();
    let bytes = artifact.to_bytes("rollout").unwrap();
    let decoded = antecedent::design::rollout_artifact::consume(&bytes, &artifact.binding).unwrap();
    let ranking = antecedent_design::design_ranking_artifact::consume(
        &decoded.ranking_artifact,
        &ConsumeExpectation::default(),
    )
    .unwrap();
    let prior = DesignRankingArtifactWire::from_bytes(&decoded.ranking_artifact)
        .unwrap()
        .prior_expected_utility;
    vec![prior, ranking.ranking.entries[0].evsi, ranking.ranking.entries[0].evpi]
}

#[doc = "antecedent-measurement-group 2284 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.rollout_state_consumption rollout_state_binding.1 cov.rollout_state.not_applicable.frequentist.none.l95.rollout_replays_the_enumerated_bet_values.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn rollout_replays_the_enumerated_bet_values() {
    let got = rollout_values();
    let want = [0.0, 0.0625, 0.125];
    fixture(
        "propagation_chain.rollout_state_consumption",
        "rollout_state_binding.1",
        "rollout_replays_the_enumerated_bet_values",
        "RolloutState",
        "hand_value",
        2,
        &got,
        got.len() == 3 && got.iter().zip(want).all(|(g, w)| near(*g, w, 1e-7)),
        "prior_utility_evsi_and_evpi_within_1e-7",
    );
}

fn mean_quantity(dose: u32) -> ScientificQuantity {
    outcome("schema:y", &format!("do(a={dose})"), "mean", "mmHg")
}

/// A bound external mean grid `E[Y | do(a)] = 1 + 2a` at `a = 0, 1, 2`.
fn external_mean_claim() -> ExternalClaimArtifact {
    let quantities: Vec<ScientificQuantity> = (0..3).map(mean_quantity).collect();
    let identity = ProviderObjectIdentity {
        provider_id: "lab".into(),
        object_id: "curve".into(),
        version_id: "v3".into(),
        snapshot_id: "snap-9".into(),
        request_id: "req-1".into(),
    };
    let contract = CheckedCausalContract {
        graph_id: "graph-1".into(),
        identification: IdentificationStatus::NonparametricallyIdentified,
        estimand: quantities.clone(),
        accepted_meanings: vec![DistributionMeaning::InterventionalPredictive],
        required_evidence_ids: vec!["factor:z".into()],
        required_assumption_ids: vec!["ignorability".into()],
        equivalences: vec![],
    };
    let response = ExternalResponse {
        header: ExternalResultHeader {
            object: ExternalScientificObject::Law(LawProviderContract {
                identity,
                quantities: quantities.clone(),
                meaning: DistributionMeaning::InterventionalPredictive,
                capabilities: vec![ExternalCapability::Mean],
            }),
            graph_id: "graph-1".into(),
            quantities,
            evidence_ids: vec!["factor:z".into()],
            assumption_ids: vec!["ignorability".into()],
            trust: ExternalTrustState::ExternallyAttested { attestor: "lab".into() },
        },
        values: vec![1.0, 3.0, 5.0],
        uncertainty: ExternalUncertaintyMeaning::None,
        point_support: Some(vec![SupportStatus::Supported; 3]),
    };
    let bound = bind_external_result(&contract, &ExternalResult::Response(response)).unwrap();
    ExternalClaimArtifact::from_bound_claim(&bound, "checked-contract").unwrap()
}

/// `wait` reads `a = 0` and `treat` reads `a = 2`, each with utility `2 y - 1`:
/// `2 * 1 - 1 = 1` and `2 * 5 - 1 = 9`.
fn mean_decision_values() -> Vec<f64> {
    let action = |id: &str, dose: u32| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![mean_quantity(dose)],
        utility: UtilityExpr::difference(
            UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(2.0)),
            UtilityExpr::Const(1.0),
        ),
    };
    let contract = DecisionContract {
        actions: vec![action("wait", 0), action("treat", 2)],
        utility_units: "utility".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    };
    let claim = external_mean_claim().to_bytes("claim").unwrap();
    let result = mean_decision_bytes(&contract, &claim, "mean-result").unwrap();
    let contract_bytes =
        DecisionContractArtifact::new(contract).unwrap().to_bytes("contract").unwrap();
    let mut builder = BundleBuilder::new();
    builder.add_detected_artifact(Some("claim"), &claim).unwrap();
    builder.add_detected_artifact(Some("contract"), &contract_bytes).unwrap();
    builder.add_detected_artifact(Some("result"), &result).unwrap();
    builder.connect("claim", "result").unwrap();
    builder.connect("contract", "result").unwrap();
    let bundle = builder.build().unwrap();
    let bytes = export_bundle(&bundle, "mean-decision").unwrap();
    let consumed = consume(&bytes, bundle.identity(), &SuppliedSources::default()).unwrap();
    consumed.require_verified().unwrap();
    vec![
        consumed.value("result", "wait.expected_utility").unwrap(),
        consumed.value("result", "treat.expected_utility").unwrap(),
    ]
}

#[doc = "antecedent-measurement-group 2285 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.composition_verifiers composition_verifiers.1 cov.mean_decision.not_applicable.frequentist.none.l95.mean_decision_reads_the_bound_mean_grid.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn mean_decision_reads_the_bound_mean_grid() {
    score(
        "propagation_chain.composition_verifiers",
        "composition_verifiers.1",
        "mean_decision_reads_the_bound_mean_grid",
        "MeanDecision",
        3,
        &mean_decision_values(),
        &[1.0, 9.0],
    );
}

/// Draws `(0, 0)`, `(1, 2)` and `(3, 1)` with weights `2 : 1 : 1`.
///
/// The means are `0.25 + 0.75 = 1` and `0.5 + 0.25 = 0.75`. The covariance is
/// `0.5 (-1)(-0.75) + 0.25 (0)(1.25) + 0.25 (2)(0.25) = 0.5`, `E[XY] =
/// 0.25 * 2 + 0.25 * 3 = 1.25` and `P(Y > 0.5) = 0.5`.
fn weighted_joint_values() -> Vec<f64> {
    let columns =
        [outcome("x", "do(a=1)", "outcome", "units"), outcome("y", "do(a=1)", "outcome", "units")];
    let identity = law_identity(DistributionMeaningWire::InterventionalPredictive, &columns);
    let artifact =
        reread(&law(identity, 2, vec![0.0, 0.0, 1.0, 2.0, 3.0, 1.0], Some(vec![2.0, 1.0, 1.0])));
    published_aligned_draw_moments(&artifact, (1, 0.5), &ExecutionContext::for_tests(22_860))
        .unwrap()
        .to_vec()
}

#[doc = "antecedent-measurement-group 2286 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.aligned_draw_moments aligned_joint_draws.1 cov.aligned_joint_draws.not_applicable.frequentist.none.l95.weighted_joint_draws_report_the_enumerated_moments.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn weighted_joint_draws_report_the_enumerated_moments() {
    score(
        "propagation_chain.aligned_draw_moments",
        "aligned_joint_draws.1",
        "weighted_joint_draws_report_the_enumerated_moments",
        "AlignedJointDraws",
        3,
        &weighted_joint_values(),
        &[1.0, 0.75, 0.5, 1.25, 0.5],
    );
}

#[doc = "antecedent-measurement-group 2287 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.aligned_draw_moments aligned_joint_draws.2 cov.aligned_joint_draws_interval.not_applicable.frequentist.none.l95.functional_posterior_draw_interval_tracks_the_gaussian_quantiles.v2_validation_not_applicable.gaussian_posterior"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn functional_posterior_draw_interval_tracks_the_gaussian_quantiles() {
    let (values, passed) =
        gaussian_tail_errors(DistributionMeaningWire::CausalFunctionalPosterior, 0x3305_0000);
    fixture(
        "propagation_chain.aligned_draw_moments",
        "aligned_joint_draws.2",
        "functional_posterior_draw_interval_tracks_the_gaussian_quantiles",
        "AlignedJointDrawsInterval",
        "gaussian_posterior",
        2000,
        &values,
        passed,
        "tail_bias_below_0.3_and_rms_below_1.4_quantile_standard_errors",
    );
}

fn transfer_identity() -> DistributionIdentity {
    DistributionIdentity::new(
        DistributionMeaningWire::ParameterPosterior,
        &[coefficient("source:x"), coefficient("source:y"), {
            let mut sigma = coefficient("source:sigma2");
            sigma.functional_id = "residual_variance".into();
            sigma
        }],
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "batch-a".into(),
            provider_id: "conjugate-gaussian".into(),
            rng_id: "deterministic-exact-quadrature".into(),
            snapshot_id: "batch-a-snapshot".into(),
            causal_contract_id: "fixed-gaussian-contract".into(),
        },
    )
    .unwrap()
}

/// Batch A: `x = (1, 1)`, `y = 1`, prior `N(0, I)` and `sigma^2 = 1` give the
/// posterior mean `(1/3, 1/3)` and covariance `[[2, -1], [-1, 2]] / 3`. Four
/// symmetric draws have exactly those moments. Mapped to the target names in
/// the order `(y, x)`, the transferred prior has the same mean and the same
/// dense covariance `(2/3, -1/3, -1/3, 2/3)`.
fn mapped_transfer_values() -> Vec<f64> {
    let (mx, my) = (1.0 / 3.0, 1.0 / 3.0);
    let a = (4.0_f64 / 3.0).sqrt();
    let b = -(1.0_f64 / 3.0).sqrt();
    let draws =
        vec![mx + a, my + b, 1.0, mx - a, my - b, 1.0, mx, my + 1.0, 1.0, mx, my - 1.0, 1.0];
    let source = DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity: transfer_identity(),
            axes: ["draw".into(), "quantity".into()],
            shape: [4, 3],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::PointOnly,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .unwrap();
    let bytes = source.to_bytes("batch-a-posterior").unwrap();
    let targets: Vec<ScientificQuantityWire> = [coefficient("target:y"), coefficient("target:x")]
        .iter()
        .map(ScientificQuantityWire::from)
        .collect();
    let mut baseline = PriorSet::new();
    baseline.push(PriorSpec::GaussianCoefficients(GaussianCoefficientPrior::isotropic(2, 1.0)));
    baseline.push(PriorSpec::KnownResidualVariance(1.0));
    let prior = mapped_posterior_transfer_with(
        &bytes,
        &MappedTransferSpec {
            expected_source: &transfer_identity(),
            source_to_target: &[
                ("source:x".into(), "target:x".into()),
                ("source:y".into(), "target:y".into()),
            ],
            target_quantities: &targets,
            target_snapshot_id: "batch-b-snapshot",
            target_contract_id: "fixed-gaussian-contract",
            baseline: &baseline,
        },
    )
    .unwrap();
    let coefficients = prior.gaussian_coefficients().unwrap();
    let covariance =
        prior.coefficient_correlation().unwrap().scale_matrix(&coefficients.variance).unwrap();
    let mut values = coefficients.mean.to_vec();
    values.extend(covariance);
    values
}

#[doc = "antecedent-measurement-group 2288 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.mapped_posterior_transfer mapped_posterior_transfer.1 cov.mapped_posterior_transfer.not_applicable.frequentist.none.l95.mapped_transfer_carries_the_exact_batch_posterior.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn mapped_transfer_carries_the_exact_batch_posterior() {
    let got = mapped_transfer_values();
    let want = [1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0];
    fixture(
        "propagation_chain.mapped_posterior_transfer",
        "mapped_posterior_transfer.1",
        "mapped_transfer_carries_the_exact_batch_posterior",
        "MappedPosteriorTransfer",
        "hand_value",
        4,
        &got,
        got.len() == want.len() && got.iter().zip(want).all(|(g, w)| near(*g, w, 1e-11)),
        "mean_and_dense_covariance_within_1e-11",
    );
}

/// Two equally likely draws `(x, y) = (0, 0)` and `(1, 2)` of an interventional
/// predictive law: `P(Y > 1) = 1/2`, `P(X > 0.5) = 1/2`, `P(X > 1) = 0`,
/// `P(X > -1) = 1` and covariance `1/2`.
fn interventional_meaning_values() -> Vec<f64> {
    let columns = [
        outcome("schema:x", "do(a=1)", "outcome", "dimensionless"),
        outcome("schema:y", "do(a=1)", "outcome", "dimensionless"),
    ];
    let identity = law_identity(DistributionMeaningWire::InterventionalPredictive, &columns);
    let artifact = reread(&law(identity, 2, vec![0.0, 0.0, 1.0, 2.0], None));
    let ctx = ExecutionContext::for_tests(22_890);
    let above = |column, threshold| {
        published_interventional_probability_above(&artifact, column, threshold, &ctx).unwrap()
    };
    vec![
        above(1, 1.0),
        above(0, 0.5),
        above(0, 1.0),
        above(0, -1.0),
        artifact.covariance(0, 1).unwrap(),
    ]
}

#[doc = "antecedent-measurement-group 2289 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.interventional_probability_above distribution_meanings.1 cov.distribution_meanings.not_applicable.frequentist.none.l95.interventional_law_answers_its_own_thresholds.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn interventional_law_answers_its_own_thresholds() {
    score(
        "propagation_chain.interventional_probability_above",
        "distribution_meanings.1",
        "interventional_law_answers_its_own_thresholds",
        "DistributionMeanings",
        2,
        &interventional_meaning_values(),
        &[0.5, 0.5, 0.0, 1.0, 0.5],
    );
}

#[doc = "antecedent-measurement-group 2290 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.interventional_probability_above distribution_meanings.2 cov.distribution_meanings_interval.not_applicable.frequentist.none.l95.parameter_posterior_draw_interval_tracks_the_gaussian_quantiles.v2_validation_not_applicable.gaussian_posterior"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn parameter_posterior_draw_interval_tracks_the_gaussian_quantiles() {
    let (values, passed) =
        gaussian_tail_errors(DistributionMeaningWire::ParameterPosterior, 0x3308_0000);
    fixture(
        "propagation_chain.interventional_probability_above",
        "distribution_meanings.2",
        "parameter_posterior_draw_interval_tracks_the_gaussian_quantiles",
        "DistributionMeaningsInterval",
        "gaussian_posterior",
        2000,
        &values,
        passed,
        "tail_bias_below_0.3_and_rms_below_1.4_quantile_standard_errors",
    );
}
