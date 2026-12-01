//! Actual original-source execution and affine utility, with independent SCM truth.
use antecedent::analysis::source_evidence::SourceEvidence;
use antecedent::{PreparedStudy, RefuteSuite, Study};
use antecedent_contract::ResponseCoordinateLabels;
use antecedent_core::{
    CausalQuery, ContinuousDomain, ExecutionContext, GridSpec, ResponseFunctional, ResponseQuery,
    VariableId,
};
use antecedent_data::TabularData;
use antecedent_design::decision_artifact::contract_to_json;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::source_projection_artifact::{
    ProjectionSource, SourceProjection, SourceProjectionArtifact,
};
use antecedent_graph::{Dag, DenseNodeId};

fn pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/composition/source_projection/expected.json"
    ))
    .unwrap()
}
fn prepared(shift: f64, seed: u64) -> (PreparedStudy, ExecutionContext, TabularData) {
    let mut a = Vec::new();
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0_u32..80 {
        for dose in 0_u32..4 {
            let covariate = -1. + 2. * f64::from(i) / 79.;
            a.push(f64::from(dose));
            x.push(covariate);
            y.push(1. + shift + 2. * f64::from(dose) + 0.2 * covariate);
        }
    }
    let data = TabularData::from_f64_columns([
        ("x", x.as_slice()),
        ("a", a.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(3);
    for (from, to) in [(0, 1), (0, 2), (1, 2)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    let ctx = ExecutionContext::for_tests(seed);
    let query = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(2),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(1),
            GridSpec::Values(vec![1., 2.].into()),
        ),
    });
    let prepared = Study::tabular(data.clone())
        .graph(graph)
        .query(CausalQuery::Response(query))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap();
    (prepared, ctx, data)
}
fn source() -> (SourceEvidence, PreparedStudy, ExecutionContext) {
    let (prepared, ctx, data) = prepared(0., 51);
    let result = prepared.estimate(&data, &ctx).unwrap();
    let bytes = prepared
        .encode_contracted_result_with_quantity_labels(
            &result,
            "native-source-evidence",
            &ctx,
            Some(&ResponseCoordinateLabels {
                outcome_units: "mmHg",
                population_id: "target",
                transform_id: "identity",
            }),
        )
        .unwrap();
    (SourceEvidence::from_result(&bytes).unwrap(), prepared, ctx)
}
fn contract(evidence: &SourceEvidence) -> DecisionContract {
    DecisionContract {
        actions: vec![
            DecisionAction {
                id: "A".into(),
                kind: ActionKind::Intervention,
                inputs: vec![evidence.coordinates()[0].clone()],
                utility: UtilityExpr::difference(
                    UtilityExpr::product(UtilityExpr::Const(2.), UtilityExpr::Input(0)),
                    UtilityExpr::Const(1.),
                ),
            },
            DecisionAction {
                id: "B".into(),
                kind: ActionKind::Intervention,
                inputs: vec![evidence.coordinates()[1].clone()],
                utility: UtilityExpr::product(UtilityExpr::Const(0.5), UtilityExpr::Input(0)),
            },
        ],
        utility_units: pin()["utility_units"].as_str().unwrap().into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}
fn project(evidence: &SourceEvidence, projection: SourceProjection) -> SourceProjectionArtifact {
    SourceProjectionArtifact::produce(
        ProjectionSource::NativeResponse(evidence.original_bytes().to_vec()),
        projection,
    )
    .unwrap()
}
#[test]
fn source_projection_original_native_mean_and_affine_utility_match_independent_truth() {
    let (evidence, _, _) = source();
    let artifact = project(
        &evidence,
        SourceProjection::AffineDecision {
            contract: contract_to_json(&contract(&evidence)).unwrap(),
        },
    );
    let truth = pin();
    for (i, id) in ["A", "B"].iter().enumerate() {
        let got = artifact.report().output["actions"][i]["expected_utility"].as_f64().unwrap();
        assert!(
            (got - truth["utilities"][id].as_f64().unwrap()).abs()
                < truth["native_tolerance"].as_f64().unwrap() * 2.
        );
        assert!(artifact.report().output["actions"][i]["standard_error"].is_null());
    }
    assert_eq!(artifact.report().output["calibration"], truth["calibration"]);
    assert_eq!(
        artifact.report().unresolved,
        // The second names an identification the consumer cannot re-derive.
        vec![
            "dependencies.checked_response_grid_operation",
            "dependencies.identification_estimand_criterion",
        ]
    );
    let bytes = artifact.export().unwrap();
    let (replayed, fits) = antecedent_learn::fit_counts::observe_resolved_fits(|| {
        SourceProjectionArtifact::consume(&bytes, artifact.identity()).unwrap()
    });
    assert_eq!(fits, 0);
    assert_eq!(replayed.report(), artifact.report());
}

