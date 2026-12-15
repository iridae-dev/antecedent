//! Engineering tests of the surface `composition_cohort_decision.rs` covers. `composition_cohort_decision.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

use antecedent::analysis::cohort_decision::{
    CohortBinding, CohortDecisionSource, CohortExpectation, CohortOptions,
    evaluate_cohort_decision_in,
};
use antecedent::analysis::composition::{
    BundleBuilder, BundleLimits, BundleNode, BundleStage, CompositionBundle, NodeKind, NodeStatus,
    SuppliedSources, consume, export_bundle,
};
use antecedent::analysis::composition_cohort_decision::{
    cohort_decision_bytes, compile_cohort_decision_bundle_recomputation,
};
use antecedent::analysis::composition_decision_terminal::DecisionBundleRecomputeError;
use antecedent_core::ExecutionContext;
use antecedent_core::execution::AdmissionPool;
use antecedent_design::cohort_decision_input::cohort_mean_binding;
use antecedent_design::composition_boundary::SupportPolicy;
use antecedent_design::decision_artifact::{DecisionContractArtifact, bound_mean_result_to_bytes};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};

const SOURCE_BYTES: &[u8] =
    include_bytes!("../../antecedent-io-core/tests/fixtures/cohort_decision_source_v1.bin");
const SOURCE_IDENTITY: &str = "6fd024b0c15c6416187582f952b3c6c0cdb1ed8ebca01b8851209a50eb82140d";

fn fixture() -> CohortDecisionSource {
    CohortDecisionSource::consume(SOURCE_BYTES, &CohortExpectation::for_identity(SOURCE_IDENTITY))
        .unwrap()
}

fn contract(source: &CohortDecisionSource) -> DecisionContract {
    let action = |id: &str, utility| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![source.quantity().clone()],
        utility,
    };
    DecisionContract {
        actions: vec![
            action(
                "treat",
                UtilityExpr::difference(
                    UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(4.0)),
                    UtilityExpr::Const(8.0),
                ),
            ),
            action("wait", UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(0.0))),
        ],
        utility_units: "utility".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

fn bundle(source: &CohortDecisionSource, source_bytes: &[u8]) -> CompositionBundle {
    let mut builder = BundleBuilder::new();
    let contract = contract(source);
    let terminal = cohort_decision_bytes(&contract, source, "decision").unwrap();
    let declaration = DecisionContractArtifact::new(contract).unwrap();
    builder.add_cohort_decision_source(Some("cohort"), source_bytes).unwrap();
    builder
        .add_artifact(
            Some("contract"),
            NodeKind::DecisionContract,
            &declaration.to_bytes("contract").unwrap(),
        )
        .unwrap();
    builder.add_artifact(Some("decision"), NodeKind::DecisionResult, &terminal).unwrap();
    builder.connect("cohort", "decision").unwrap();
    builder.connect("contract", "decision").unwrap();
    builder.build().unwrap()
}

fn revised(source: &CohortDecisionSource, ctx: &ExecutionContext) -> CohortDecisionSource {
    let old = source.cohort();
    let cohort = CohortBinding::new(
        old.snapshot_id(),
        old.population_id(),
        old.row_ids().to_vec(),
        old.features().to_vec(),
        old.columns().to_vec(),
        vec![0.8, 0.1, 0.1],
    )
    .unwrap();
    CohortDecisionSource::build_kernel(
        source.model(),
        &cohort,
        source.outcome_units(),
        &CohortOptions::default(),
        ctx,
    )
    .unwrap()
}

#[test]
fn cohort_bundle_refuses_swapped_source_or_law_demand() {
    let original = fixture();
    let ctx = ExecutionContext::for_tests(3);
    let graph = bundle(&original, SOURCE_BYTES);
    let replacement = revised(&original, &ctx);
    let replacement_bytes = replacement.to_bytes("changed").unwrap();
    let edges = [("cohort".into(), "decision".into()), ("contract".into(), "decision".into())];
    let mut nodes = graph.nodes().to_vec();
    let cohort = nodes.iter_mut().find(|node| node.id == "cohort").unwrap();
    *cohort = BundleNode::embedded(
        "cohort",
        NodeKind::CohortDecisionSource,
        SOURCE_IDENTITY,
        replacement_bytes,
    );
    // Reseal the graph while retaining the original source-node identity.
    let changed = CompositionBundle::new(nodes, &edges, &BundleLimits::default()).unwrap();
    let bytes = export_bundle(&changed, "changed").unwrap();
    assert_eq!(
        consume(&bytes, graph.identity(), &SuppliedSources::default()).unwrap_err().stage(),
        Some(BundleStage::ExpectedIdentityMismatch),
    );
    let consumed = consume(&bytes, changed.identity(), &SuppliedSources::default()).unwrap();
    assert!(matches!(
        consumed.node("cohort").unwrap().status,
        NodeStatus::Failed { stage: BundleStage::SwappedEvidence, .. }
    ));
    assert!(
        compile_cohort_decision_bundle_recomputation(changed, "decision")
            .unwrap()
            .execute(&ctx)
            .is_err()
    );
    let no_edges =
        CompositionBundle::new(graph.nodes().to_vec(), &[], &BundleLimits::default()).unwrap();
    assert!(compile_cohort_decision_bundle_recomputation(no_edges, "decision").is_err());
    let mut nonlinear = contract(&original);
    nonlinear.actions[0].utility =
        UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(0));
    assert_eq!(
        failure_stage(cohort_decision_bytes(&nonlinear, &original, "nonlinear").unwrap_err()),
        Some(BundleStage::UnsupportedLaw),
    );
}

fn failure_stage(error: DecisionBundleRecomputeError) -> Option<BundleStage> {
    match error {
        DecisionBundleRecomputeError::Bundle(error) => error.stage(),
        _ => None,
    }
}

#[test]
fn cohort_bundle_recomputes_an_edited_terminal_and_obeys_execution_limits() {
    let source = fixture();
    let graph = bundle(&source, SOURCE_BYTES);
    let plan = compile_cohort_decision_bundle_recomputation(graph.clone(), "decision").unwrap();
    let limited = ExecutionContext::for_tests(3).with_admission(AdmissionPool::fixed(1, 1));
    assert_eq!(
        failure_stage(plan.execute(&limited).unwrap_err()),
        Some(BundleStage::ResourceRefused)
    );
    let cancelled = ExecutionContext::for_tests(3);
    cancelled.cancellation.cancel();
    assert_eq!(
        failure_stage(plan.execute(&cancelled).unwrap_err()),
        Some(BundleStage::ExecutionCancelled)
    );

    let mut direct = evaluate_cohort_decision_in(
        &contract(&source),
        &source,
        &SupportPolicy::require_all(),
        &ExecutionContext::for_tests(0),
    )
    .unwrap();
    let mut edited = direct.results.pop().unwrap();
    edited.actions[0].expected_utility += 1.0;
    let result =
        bound_mean_result_to_bytes(&edited, &cohort_mean_binding(&source), "edited").unwrap();
    let mut builder = BundleBuilder::new();
    let source_node = graph.nodes().iter().find(|node| node.id == "cohort").unwrap();
    let contract_node = graph.nodes().iter().find(|node| node.id == "contract").unwrap();
    for node in [source_node, contract_node] {
        let antecedent::analysis::composition::NodeSource::Embedded { bytes } = &node.source else {
            panic!("test graph embeds each parent");
        };
        builder.add_artifact(Some(&node.id), node.kind, bytes).unwrap();
    }
    builder.add_artifact(Some("decision"), NodeKind::DecisionResult, &result).unwrap();
    builder.connect("cohort", "decision").unwrap();
    builder.connect("contract", "decision").unwrap();
    let changed =
        compile_cohort_decision_bundle_recomputation(builder.build().unwrap(), "decision").unwrap();
    assert_eq!(
        failure_stage(changed.execute(&ExecutionContext::for_tests(3)).unwrap_err()),
        Some(BundleStage::TamperedQuantity),
    );
}

#[test]
fn native_cohort_fit_program_digest_matches_the_shared_python_fixture() {
    use antecedent::Study;
    use antecedent::analysis::cohort_decision::ContrastDeclaration;
    use antecedent_io::quantity_wire::ScientificQuantityWire;

    #[derive(serde::Deserialize)]
    struct Inputs {
        outcome: Vec<f64>,
        treatment: Vec<f64>,
        features: std::collections::BTreeMap<String, Vec<f64>>,
        outcome_name: String,
        treatment_name: String,
        outcome_units: String,
        population: String,
    }
    #[derive(serde::Deserialize)]
    struct Fixture {
        program_identity: String,
        input: Inputs,
    }

    let fixture: Fixture =
        serde_json::from_str(include_str!("fixtures/native_cohort_fit_program.json")).unwrap();
    let input = fixture.input;
    let response = ScientificQuantityWire {
        version: 1,
        variable_id: input.outcome_name.clone(),
        variable_name: input.outcome_name,
        role: "outcome".into(),
        units: input.outcome_units,
        population_id: input.population,
        regime_id: ContrastDeclaration::regime_of(&input.treatment_name, 1.0, 0.0),
        horizon: 0,
        functional_id: "conditional_mean_difference".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    };
    let modifiers: Vec<ScientificQuantityWire> = input
        .features
        .keys()
        .map(|name| ScientificQuantityWire {
            variable_id: name.clone(),
            variable_name: name.clone(),
            role: "covariate".into(),
            units: "1".into(),
            regime_id: "observed".into(),
            functional_id: "mean".into(),
            ..response.clone()
        })
        .collect();
    let columns: Vec<&[f64]> = input.features.values().map(Vec::as_slice).collect();
    let borrowed = Study::compile_native_cohort_fit(
        &input.outcome,
        &input.treatment,
        &columns,
        &response,
        &modifiers,
    )
    .unwrap();
    assert_eq!(borrowed.lowered().identity().to_hex(), fixture.program_identity);
    let owned = Study::compile_owned_native_cohort_fit(
        input.outcome,
        input.treatment,
        input.features.into_values().collect(),
        response,
        modifiers,
    )
    .unwrap();
    assert_eq!(owned.lowered().identity().to_hex(), fixture.program_identity);
}

#[test]
fn native_cohort_fit_binds_row_bits_and_modifier_order() {
    use antecedent::Study;
    use antecedent_io::quantity_wire::ScientificQuantityWire;
    let wire = |id: &str, role: &str, functional: &str| ScientificQuantityWire {
        version: 1,
        variable_id: id.into(),
        variable_name: id.into(),
        role: role.into(),
        units: "unit".into(),
        population_id: "target".into(),
        regime_id: "observed".into(),
        horizon: 0,
        functional_id: functional.into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    };
    let response_wire = wire("y", "outcome", "conditional_mean_difference");
    let digest = |outcome: &[f64], ids: &[&str], columns: &[&[f64]]| {
        let modifiers: Vec<_> =
            ids.iter().copied().map(|id| wire(id, "covariate", "mean")).collect();
        Study::compile_native_cohort_fit(
            outcome,
            &[0.0, 0.0, 1.0],
            columns,
            &response_wire,
            &modifiers,
        )
        .ok()
        .map(|plan| plan.lowered().identity())
    };
    let outcome = [0.0, 1.0, 2.0];
    let column = [1.0, 0.0, 0.0];
    let base = digest(&outcome, &["m"], &[&column]).expect("the base fit compiles");
    assert_eq!(base, digest(&outcome, &["m"], &[&column]).unwrap());
    let mut swapped = outcome;
    swapped.swap(0, 2);
    assert_ne!(base, digest(&swapped, &["m"], &[&column]).unwrap());
    let mut negative_zero = outcome;
    negative_zero[0] = -0.0;
    assert_ne!(base, digest(&negative_zero, &["m"], &[&column]).unwrap());
    let left = [1.0, 0.0, 0.0];
    let right = [0.0, 1.0, 0.0];
    let ordered = digest(&[1.0, 2.0, 3.0], &["m1", "m2"], &[&left, &right]).unwrap();
    assert_ne!(ordered, digest(&[1.0, 2.0, 3.0], &["m2", "m1"], &[&left, &right]).unwrap());
    assert_ne!(ordered, digest(&[1.0, 2.0, 3.0], &["m1"], &[&left]).unwrap());
    assert_ne!(
        digest(&[1.0, 2.0, 3.0], &["ab", "c"], &[&left, &right]).unwrap(),
        digest(&[1.0, 2.0, 3.0], &["a", "bc"], &[&left, &right]).unwrap()
    );
}
