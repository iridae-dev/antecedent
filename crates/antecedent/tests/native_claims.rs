//! A native response feeds decision flows through a typed claim.
//!
//! Hand example. Program: outcome `y` (mmHg) under `do(dose = d)` for the grid
//! `d in {1, 2}` in the target population. Native means: `E[y | do(1)] = 3`,
//! `E[y | do(2)] = 5`. Action A reads the dose-1 mean (utility `m1`), action B
//! reads the dose-2 mean (utility `m2 - 1.5`). Expected utility is A = 3.0 and
//! B = 3.5, so B is uniquely optimal. The joint-draw response retains two
//! aligned draws per coordinate, dose 1 `[2, 4]` and dose 2 `[4, 6]`, whose means
//! are the same 3 and 5; B's per-draw utility is `[2.5, 4.5]`, so
//! `P(utility_B <= 3) = 1/2`.

use std::sync::Arc;

use antecedent::analysis::native_claims::{
    NativeDecisionSource, NativeResponseClaim, NativeResponseContext,
};
use antecedent_contract::{ProgramBinding, QuantityRole, ScientificQuantity};
use antecedent_core::{
    AssumptionSet, CausalResponse, CausalSchema, CausalSchemaBuilder, ContinuousDomain,
    CredibleDraws, GridSpec, IdentificationStatus, IntervalInterpretation, ResponseFunctional,
    ResponseIdentification, ResponseUncertainty, ResponseValue, SupportRegion, SupportReport,
    SupportStatus,
};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, DecisionFunctional,
    StructuralPolicy, Tail, UtilityExpr,
};
use antecedent_design::decision_eval::evaluate_functional;
use antecedent_io::distribution_artifact::DistributionCalibration;

fn schema() -> CausalSchema {
    CausalSchemaBuilder::new()
        .continuous("dose")
        .treatment()
        .continuous("y")
        .unit("mmHg")
        .outcome()
        .build()
        .unwrap()
}

fn program() -> ProgramBinding {
    ProgramBinding {
        graph_id: "graph:g".into(),
        contract_id: "contract:c".into(),
        treatment_id: "dose".into(),
        outcome_id: "y".into(),
        population_id: "target".into(),
        intervention_kind: "do".into(),
        horizon: 0,
        dose_grid: vec![1.0, 2.0],
        dose_units: "mg".into(),
        outcome_units: "mmHg".into(),
        functional_id: "mean".into(),
        transform_id: "identity".into(),
    }
}

fn context() -> NativeResponseContext {
    NativeResponseContext {
        program: program(),
        snapshot_id: "snap-1".into(),
        rng_id: "pcg:seed=7".into(),
        calibration: DistributionCalibration::NotMeasured,
    }
}

/// The coordinate written out by hand, independent of the production derivation.
fn quantity(dose: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "y".into(),
        variable_name: "y".into(),
        role: QuantityRole::Outcome,
        units: "mmHg".into(),
        population_id: "target".into(),
        regime_id: format!("do(dose={dose})"),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn response_on(
    grid: &[f64],
    means: &[f64],
    labels: Option<Vec<SupportStatus>>,
    status: SupportStatus,
    uncertainty: ResponseUncertainty,
) -> CausalResponse {
    let schema = schema();
    CausalResponse {
        estimand: ResponseFunctional::MeanCurve {
            outcome: schema.id_of("y").unwrap(),
            treatment: ContinuousDomain::new(
                schema.id_of("dose").unwrap(),
                GridSpec::Values(Arc::from(grid.to_vec())),
            ),
        },
        identification_status: IdentificationStatus::NonparametricallyIdentified,
        estimate: ResponseIdentification::PointIdentified(ResponseValue::Surface {
            grid: Arc::from(grid.to_vec()),
            dimension: 1,
            mean: Arc::from(means.to_vec()),
        }),
        uncertainty,
        support: SupportReport {
            status,
            query_region: SupportRegion {
                minima: Arc::from(vec![grid[0]]),
                maxima: Arc::from(vec![grid[grid.len() - 1]]),
            },
            diagnostics: vec![],
            warnings: vec![],
            point_status: labels.map(Arc::from),
        },
        assumptions: AssumptionSet::new(),
        provenance_id: "op-1".into(),
        horizon_identification: None,
        interaction_structurally_zero: false,
    }
}

fn supported() -> Vec<SupportStatus> {
    vec![SupportStatus::Supported, SupportStatus::Supported]
}

fn joint_response() -> CausalResponse {
    let draws = CredibleDraws::columns(2, &[vec![2.0, 4.0], vec![4.0, 6.0]]);
    response_on(
        &[1.0, 2.0],
        &[3.0, 5.0],
        Some(supported()),
        SupportStatus::Supported,
        ResponseUncertainty::PointwiseBand {
            level: 0.9,
            lower: Arc::from(vec![2.0, 4.0]),
            upper: Arc::from(vec![4.0, 6.0]),
            interpretation: IntervalInterpretation::Credible,
            draws: Some(draws),
        },
    )
}

fn contract(criterion: DecisionCriterion) -> DecisionContract {
    let action = |id: &str, dose: &str, utility: UtilityExpr| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![quantity(dose)],
        utility,
    };
    DecisionContract {
        actions: vec![
            action("A", "1", UtilityExpr::Input(0)),
            action(
                "B",
                "2",
                UtilityExpr::difference(UtilityExpr::Input(0), UtilityExpr::Const(1.5)),
            ),
        ],
        utility_units: "util".into(),
        criterion,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

fn close(left: f64, right: f64) -> bool {
    (left - right).abs() < 1e-12
}

/// Functionals of the issued native aligned law against finite arithmetic over its rows.
///
/// Hand values. The two aligned draws are (2, 4) and (4, 6), each of weight 1/2. A single
/// action with utility `dose1 * dose2` has per-draw utilities 8 and 24, so
/// `E = 16`, `Var = ((8 - 16)^2 + (24 - 16)^2) / 2 = 64`, `P(u <= 16) = 1/2`, and the
/// 0.75 quantile is the left inverse of the weighted CDF: `F(8) = 1/2 < 0.75`, so 24.
/// The population covariance of the two coordinates is
/// `((2 - 3)(4 - 5) + (4 - 3)(6 - 5)) / 2 = 1`.
#[test]
fn native_aligned_law_functionals_match_finite_arithmetic() {
    let claim =
        NativeResponseClaim::from_response(&joint_response(), &schema(), &context()).unwrap();
    let mut contract = contract(DecisionCriterion::Quantile { p: 0.5 });
    contract.actions = vec![
        DecisionAction {
            id: "P".into(),
            kind: ActionKind::Intervention,
            inputs: vec![quantity("1"), quantity("2")],
            utility: UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(1)),
        },
        DecisionAction {
            id: "Q".into(),
            kind: ActionKind::Intervention,
            inputs: vec![quantity("1")],
            utility: UtilityExpr::Input(0),
        },
    ];
    let requirement = contract.source_requirement().unwrap().unwrap();
    let input = claim.into_decision_source(&requirement).unwrap();
    let NativeDecisionSource::JointLaw(artifact) = &input.source else {
        panic!("a quantile requirement is answered by an aligned joint law");
    };
    assert_eq!(artifact.draws(), &[2.0, 4.0, 4.0, 6.0][..]);
    let value =
        |functional| evaluate_functional(&contract, "P", functional, artifact).unwrap().value;
    assert!(close(value(DecisionFunctional::Expectation), 16.0));
    assert!(close(value(DecisionFunctional::Variance), 64.0));
    assert!(close(
        value(DecisionFunctional::Probability { threshold: 16.0, tail: Tail::Lower }),
        0.5
    ));
    assert!(close(value(DecisionFunctional::Quantile { p: 0.75 }), 24.0));
    assert!(close(artifact.covariance(0, 1).unwrap(), 1.0));
}
