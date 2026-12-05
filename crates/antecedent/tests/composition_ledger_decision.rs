//! Selected pooled results expire with their own study evidence.

use antecedent::analysis::composition::{
    BundleBuilder, BundleStage, CompositionBundle, NodeKind, SuppliedSources, consume,
    export_bundle,
};
use antecedent::analysis::composition_ledger_decision::{
    LedgerPoolSelection, compile_ledger_pooled_decision_bundle_recomputation,
    consume_portable_ledger_pooled_decision_bundle_recomputation, ledger_pooled_decision_bytes,
    select_ledger_pooled_result,
};
use antecedent_contract::evidence_ledger::ResultId;
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_design::decision_artifact::DecisionContractArtifact;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};

const LEDGER_BYTES: &[u8] =
    include_bytes!("../../../spec/conformance/evidence_ledger__pooled.artifact");
const LEDGER_ID: &str = "b36d763a3eb209258f2c4fe925b31cbbf0dc65f028aa0a58b75cf2173e19c3c2";
const POINT: &str = "8f93fa7182ab27a50a9b0988634e7289d3c0a778ab67288ef681a207929060ca";
const RANGE: &str = "b3ea42845c01939f6437498e593b572288ffd6177e6832566a52b3478ea6dde5";

fn quantity() -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "pooled_effect".into(),
        variable_name: "pooled_effect".into(),
        role: QuantityRole::Outcome,
        units: "unit".into(),
        population_id: "target".into(),
        regime_id: "contrast:treated-control".into(),
        horizon: 0,
        functional_id: "mean_difference".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn contract() -> DecisionContract {
    let action = |id: &str, utility| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![quantity()],
        utility,
    };
    DecisionContract {
        actions: vec![
            action(
                "treat",
                UtilityExpr::difference(UtilityExpr::Input(0), UtilityExpr::Const(1.25)),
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

fn graph(
    ledger: &[u8],
    first: &LedgerPoolSelection,
    other: Option<&LedgerPoolSelection>,
) -> CompositionBundle {
    let mut builder = BundleBuilder::new();
    builder.add_artifact(Some("ledger"), NodeKind::EvidenceLedger, ledger).unwrap();
    let contract = contract();
    let artifact = DecisionContractArtifact::new(contract.clone()).unwrap();
    builder
        .add_artifact(
            Some("contract"),
            NodeKind::DecisionContract,
            &artifact.to_bytes("contract").unwrap(),
        )
        .unwrap();
    for (selection, selected, terminal) in
        [(Some(first), "selection", "decision"), (other, "other-selection", "other-decision")]
    {
        let Some(selection) = selection else { continue };
        builder
            .add_artifact(
                Some(selected),
                NodeKind::LedgerPooledResult,
                &selection.to_bytes().unwrap(),
            )
            .unwrap();
        let bytes = ledger_pooled_decision_bytes(&contract, selection, "decision").unwrap();
        builder.add_artifact(Some(terminal), NodeKind::DecisionResult, &bytes).unwrap();
        builder.connect("ledger", selected).unwrap();
        builder.connect(selected, terminal).unwrap();
        builder.connect("contract", terminal).unwrap();
    }
    builder.build().unwrap()
}

#[test]
fn inherited_ledger_replays_a_selected_point_and_refuses_an_assumption_range() {
    antecedent::evidence_unit!(
        "capability",
        "propagation_chain.ledger_pooled_decision_bundle_recomputation"
    );
    let ctx = ExecutionContext::for_tests(12);
    let result = ResultId::from_hex(POINT).unwrap();
    let selection =
        select_ledger_pooled_result(LEDGER_BYTES, LEDGER_ID, result, quantity(), &ctx).unwrap();
    // Inverse-variance weights are 4/7, 2/7 and 1/7 for estimates 0, 2 and 6.
    assert!((selection.estimate() - 10.0 / 7.0).abs() < 1e-12);
    let bundle = graph(LEDGER_BYTES, &selection, None);
    let raw = consume(
        &export_bundle(&bundle, "ledger-point").unwrap(),
        bundle.identity(),
        &SuppliedSources::default(),
    )
    .unwrap();
    assert!(raw.all_replayed());
    assert!((raw.value("decision", "treat.expected_utility").unwrap() - 5.0 / 28.0).abs() < 1e-12);
    let plan = compile_ledger_pooled_decision_bundle_recomputation(bundle, "decision").unwrap();
    assert_eq!(plan.plan_view().route().as_str(), "LedgerPooledDecisionBundleRecomputation");
    let receipt = plan.execute(&ctx).unwrap();
    let portable = plan.export_portable(&receipt, &ctx).unwrap();
    assert_eq!(
        consume_portable_ledger_pooled_decision_bundle_recomputation(
            &portable,
            &receipt.bundle_identity,
            plan.lowered().identity(),
            &ExecutionContext::for_tests(13),
        )
        .unwrap(),
        receipt
    );
    let range = select_ledger_pooled_result(
        LEDGER_BYTES,
        LEDGER_ID,
        ResultId::from_hex(RANGE).unwrap(),
        quantity(),
        &ctx,
    )
    .unwrap_err();
    assert!(matches!(
        range,
        antecedent::analysis::composition_decision_terminal::DecisionBundleRecomputeError::Bundle(
            antecedent::analysis::composition::BundleError::Refused {
                stage: BundleStage::UnsupportedLaw,
                ..
            }
        )
    ));

    let mut reference = BundleBuilder::new();
    reference.add_producer_reference("ledger", "ledger", LEDGER_BYTES).unwrap();
    reference
        .add_artifact(
            Some("selection"),
            NodeKind::LedgerPooledResult,
            &selection.to_bytes().unwrap(),
        )
        .unwrap();
    reference.connect("ledger", "selection").unwrap();
    let graph = reference.build().unwrap();
    let wire = export_bundle(&graph, "ledger-provider-reference").unwrap();
    let missing = consume(&wire, graph.identity(), &SuppliedSources::default()).unwrap();
    assert!(!missing.node_replayed("selection"));
    let supplied = SuppliedSources::default().with_producer("ledger", LEDGER_BYTES.to_vec());
    let resolved = consume(&wire, graph.identity(), &supplied).unwrap();
    resolved.require_verified().unwrap();
    assert!(resolved.node_replayed("selection"));
    assert!(!resolved.node_replayed("ledger"));
}
