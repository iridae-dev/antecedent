//! Exact points for composition products that a source assay does not yet name.
//!
//! Each law is finite and enumerated in the test. The scored vector is the
//! product the capability record already declares, read from the public
//! composition API.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use std::sync::Arc;

use antecedent::analysis::composition::{BundleBuilder, SuppliedSources, consume, export_bundle};
use antecedent::analysis::native_claims::{
    NativeDecisionSource, NativeResponseClaim, NativeResponseContext,
};
use antecedent_contract::{ExternalTrustState, ProgramBinding, QuantityRole, ScientificQuantity};
use antecedent_core::{
    AssumptionSet, CausalResponse, CausalSchema, CausalSchemaBuilder, ContinuousDomain,
    CredibleDraws, GridSpec, IdentificationStatus, IntervalInterpretation, ResponseFunctional,
    ResponseIdentification, ResponseUncertainty, ResponseValue, SupportRegion, SupportReport,
    SupportStatus,
};
use antecedent_design::composition_boundary::{
    DecisionInput, SupportPolicy, TrustEvidence, TrustRequirement, evaluate_with_support,
};
use antecedent_design::decision_artifact::{DecisionContractArtifact, DecisionResultArtifact};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, DecisionFunctional,
    HardConstraint, StructuralPolicy, Tail, UtilityExpr,
};
use antecedent_design::decision_eval::{evaluate_contract, evaluate_functional};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;

use common::calibration::{Construction, CoverageTally, RecordKey, ScopeFacts};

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
    let decided =
        evaluate_with_support(&contract, &[input], &SupportPolicy::compare_supported()).unwrap();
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

#[doc = "antecedent-calibration-group 2204 once"]
#[doc = "antecedent-calibration-assay capability:composition.native_response_claims native_response_claims.1 cov.native_response.not_applicable.frequentist.none.l95.native_response_matches_the_aligned_law.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn native_response_matches_the_aligned_law() {
    score(
        "composition.native_response_claims",
        "native_response_claims.1",
        "native_response_matches_the_aligned_law",
        "NativeResponse",
        4,
        &native_decision(),
        &[23.0, 20.0, 0.25],
    );
}

#[doc = "antecedent-calibration-group 2205 once"]
#[doc = "antecedent-calibration-assay capability:composition.multi_source multi_source_acceptance.1 cov.multi_source.not_applicable.frequentist.none.l95.multi_source_matches_the_two_row_law.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn multi_source_matches_the_two_row_law() {
    score(
        "composition.multi_source",
        "multi_source_acceptance.1",
        "multi_source_matches_the_two_row_law",
        "MultiSource",
        2,
        &multi_source_decision(),
        &[2.0, 2.5, 2.0, 2.0],
    );
}

#[doc = "antecedent-calibration-group 2206 once"]
#[doc = "antecedent-calibration-assay capability:composition.bundle composition_bundle.1 cov.composition_bundle.not_applicable.frequentist.none.l95.bundle_reports_the_enumerated_decision.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn bundle_reports_the_enumerated_decision() {
    score(
        "composition.bundle",
        "composition_bundle.1",
        "bundle_reports_the_enumerated_decision",
        "CompositionBundle",
        4,
        &bundle_decision(),
        &[2.0, 3.0],
    );
}
