//! Original checked transport arrival estimation and independently replayed raw counts.
// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent::analysis::design_ranking::{DesignRankingRequestWire, evaluate};
use antecedent::analysis::proposal_arrival::{
    ArrivalArtifact, ArrivalLimits, ArrivalPoint, ArrivalRequest, execute_with_limits,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{
    DependenceGroup, Environment, EvidenceCatalog, EvidenceKind, ExecutionContext, RegimeBinding,
    SamplingDesign, VariableCoordinate, VariableDomain, VariableId,
};
use antecedent_design::{
    DurableStudyCandidate, ExpectedEvidence, RepairFamily, RepairFamilyRef, RepairLimits,
    RepairObjective, RepairReportArtifact, StudyCostDeclaration, StudyKind, TransportRepairFamily,
    UnitRules, repair,
};
use antecedent_expr::execution_counts::count_static_work;
use antecedent_expr::{DiscreteAxis, ExactDiscreteLaw, LawTolerance};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_identify::{ClassicalTransportQuery, SidLimits};
use antecedent_io::query_wire::ValueWire;
use antecedent_io::{
    IoError, exact_law_wire::ExactLawWire, transport_catalog_wire::EvidenceCatalogWire,
};
use serde_json::json;
use std::sync::Arc;
fn execute(r: &ArrivalRequest, ctx: &ExecutionContext) -> Result<ArrivalPoint, IoError> {
    execute_with_limits(r, ctx, ArrivalLimits::default())
}
fn pin(key: &str) -> serde_json::Value {
    let expected: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/proposals/arrival/expected.json"
    ))
    .unwrap();
    expected[key].clone()
}
fn v(i: u32) -> VariableId {
    VariableId::from_raw(i)
}
fn candidate() -> DurableStudyCandidate {
    DurableStudyCandidate {
        label: "arrive-experiment".into(),
        kind: StudyKind::Experiment,
        population: "source".into(),
        interventions: Arc::from([v(0)]),
        measured: Arc::from([v(1)]),
        joint_measurement: true,
        sample_size: 200,
        recruitment: "independent patients".into(),
        timing: "baseline".into(),
        unit_rules: UnitRules {
            unit: "patient".into(),
            cluster: None,
            whole_cluster_sampling: false,
        },
        cost: StudyCostDeclaration { units: 1, unit_label: "utility".into(), sample_budget: 200 },
        feasible: true,
        feasibility_notes: Arc::from([]),
        expected_evidence: Arc::from([ExpectedEvidence {
            population: "source".into(),
            interventions: Arc::from([v(0)]),
            intervention_values: Arc::from([]),
            conditioned_on: Arc::from([]),
            measured: Arc::from([v(1)]),
            distribution: antecedent_core::DistributionAvailability::Joint,
        }]),
        external_provider: None,
    }
}
fn ranking(id: &str) -> antecedent::analysis::design_ranking::DesignRankingEvaluation {
    let q = ScientificQuantity {
        variable_id: "theta".into(),
        variable_name: "theta".into(),
        role: QuantityRole::Outcome,
        units: "dimensionless".into(),
        population_id: "target".into(),
        regime_id: "decision-state".into(),
        horizon: 0,
        functional_id: "state".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    };
    let q = antecedent_io::quantity_wire::ScientificQuantityWire::from(&q);
    let rank:DesignRankingRequestWire=serde_json::from_value(json!({
        "decision":{"contract_identity":"arrival-ranking","utility_unit":"utility","action_ids":["wait","act"],"intercepts":[0.,-0.5],"slopes":[0.,1.],"prior":{"kind":"draws","states":[0.25,0.75]}},
        "candidates":[{"semantic_id":id,"sample_size":200,"cost":{"amount":1.,"unit":"utility"},"signal":{"prior_id":"decision-prior","state_quantity":q,"observation_quantity":q,"rng_seed":3,"evidence_lineage":["original-study-proposal"],"conditional_independence":"iid_given_state"},"provider":{"kind":"binomial"}}],"rng_seed":3,"source_digests":["original-prior"]
    })).unwrap();
    evaluate(rank, &antecedent::prelude::ExecutionContext::production_default(0)).unwrap()
}
fn law(rid: antecedent_core::RegimeId, active: bool) -> ExactLawWire {
    let counts = if active { vec![20, 80] } else { vec![80, 20] };
    ExactLawWire::from_law(
        &ExactDiscreteLaw::try_empirical(
            "source",
            rid,
            vec![antecedent_expr::InterventionAssignment {
                variable: v(0),
                value: antecedent_core::Value::Int64(i64::from(active)),
            }],
            vec![DiscreteAxis {
                variable: v(1),
                values: Arc::from([
                    antecedent_core::Value::Int64(0),
                    antecedent_core::Value::Int64(1),
                ]),
            }],
            counts.iter().map(|x| *x as f64 / 100.).collect::<Vec<_>>(),
            "arrived-1",
            LawTolerance::default(),
        )
        .unwrap()
        .with_empirical_counts(counts)
        .unwrap(),
    )
}
fn fixture() -> ArrivalRequest {
    fixture_family(false)
}
fn fixture_family(z: bool) -> ArrivalRequest {
    let coord =
        |i| VariableCoordinate { variable: v(i), domain: VariableDomain::Binary, unit: None };
    let source = Environment::try_new("source", [coord(0), coord(1)], [v(0)]).unwrap();
    let target = Environment::try_new("target", [coord(0), coord(1)], []).unwrap();
    let base = EvidenceCatalog::try_new([source, target], [], [], None).unwrap();
    let mut graph = Admg::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    if z {
        graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    }
    let diagram = SelectionDiagram::try_new(graph, [v(0)]).unwrap();
    let query = ClassicalTransportQuery {
        outcomes: Arc::from([v(1)]),
        treatments: Arc::from([v(0)]),
        source: "source".into(),
        target: "target".into(),
    };
    let ctx = ExecutionContext::for_tests(3);
    let family =
        TransportRepairFamily::try_new(diagram, query, base.clone(), SidLimits::default(), &ctx)
            .unwrap();
    let study = candidate();
    let z_query = antecedent_identify::ZTransportQuery {
        outcomes: Arc::from([v(1)]),
        treatments: Arc::from([v(0)]),
        controllable: Arc::from([v(0)]),
        experiment_assignment: Arc::from([]),
        source: "source".into(),
        target: "target".into(),
    };
    let z_family = if z {
        let snapshot = antecedent_design::snapshot_z_transport_failure(
            family.diagram(),
            &z_query,
            &base,
            SidLimits::default(),
            &ctx,
        )
        .unwrap();
        Some(
            antecedent_design::ZTransportRepairFamily::try_new(snapshot, SidLimits::default())
                .unwrap(),
        )
    } else {
        None
    };
    let actual: &dyn antecedent_design::RepairFamily =
        z_family.as_ref().map_or(&family as &dyn antecedent_design::RepairFamily, |f| f);
    let reference =
        z_family.as_ref().map_or(RepairFamilyRef::Transport(&family), RepairFamilyRef::ZTransport);
    let report = repair(
        actual,
        &[study.clone()],
        RepairObjective::MinimizeCost,
        RepairLimits::default(),
        &ctx,
    )
    .unwrap();
    let artifact = RepairReportArtifact::build(reference, &[study.clone()], &report).unwrap();
    let id = study.semantic_id().to_string();
    let ranked = ranking(&id);
    let mut regimes = family.hypothetical_regimes(&[&study]).unwrap();
    regimes[0].evidence_kind = EvidenceKind::Available;
    let rid = regimes[0].id;
    let catalog = EvidenceCatalog::try_new(
        base.environments.clone(),
        regimes,
        [RegimeBinding {
            dataset_identity: Some("arrived-dataset".into()),
            regime: rid,
            snapshot_identity: "arrived-1".into(),
            schema_names: Arc::from(["y".into()]),
            sampling: SamplingDesign::Independent,
            weights: None,
            dependence: DependenceGroup::IndependentStudies,
        }],
        None,
    )
    .unwrap();
    ArrivalRequest {
        repair_artifact: artifact.to_bytes("repair").unwrap(),
        ranking_artifact: ranked.export("rank").unwrap(),
        candidate_id: id,
        catalog: EvidenceCatalogWire::from_catalog(&catalog),
        base_laws: vec![],
        arrived_laws: vec![law(rid, false), law(rid, true)],
        assignment: vec![(0, ValueWire::Int64(1))],
        operations: 100_000,
        depth: 128,
        independent_fixed_assignment: false,
        support_rows: 1024,
    }
}
fn detail(e: IoError) -> String {
    match e {
        IoError::Refused { message, .. } => message,
        _ => panic!("not a typed refusal: {e}"),
    }
}
#[test]
fn arrival_checked_transport_evaluates_actual_counts_and_full_atom_truth() {
    let request = fixture();
    let (point, actual) =
        count_static_work(|| execute(&request, &ExecutionContext::for_tests(3)).unwrap());
    assert_eq!(point.sample_size, pin("rust_sample_size").as_u64().unwrap());
    assert!((point.mean.unwrap() - pin("active_mean").as_f64().unwrap()).abs() < 1e-12);
    assert_eq!(point.point.probabilities, vec![0.2, 0.8]);
    assert_eq!(point.inference, "empirical_point_only");
    assert_eq!(point.calibration, "not_measured");
    assert_eq!(point.work.program_compilations, actual.program_compilations);
    assert_eq!(point.work.provider_calls, actual.provider_calls);
    assert!(actual.program_compilations > 0 && actual.provider_calls > 0);
    let mut control = request;
    control.assignment[0].1 = ValueWire::Int64(0);
    let old = execute(&control, &ExecutionContext::for_tests(3)).unwrap();
    assert!((old.mean.unwrap() - pin("control_mean").as_f64().unwrap()).abs() < 1e-12);
    assert!(
        (point.mean.unwrap() - old.mean.unwrap() - pin("contrast").as_f64().unwrap()).abs() < 1e-12
    );
}
#[test]
fn arrival_original_artifact_and_raw_provider_replay_refuses_resealed_changes() {
    let artifact = ArrivalArtifact::produce(fixture(), &ExecutionContext::for_tests(3)).unwrap();
    let bytes = artifact.to_bytes().unwrap();
    let replay = ArrivalArtifact::consume(
        &bytes,
        &artifact.result.proposal_identity,
        &ExecutionContext::for_tests(99),
    )
    .unwrap();
    assert_eq!(artifact.result, replay.result);
    assert!(
        ArrivalArtifact::consume(&bytes, "wrong-proposal", &ExecutionContext::for_tests(3))
            .is_err()
    );
    for change in 0..4 {
        let mut forged = artifact.clone();
        match change {
            0 => forged.result.mean = Some(999.),
            1 => forged.result.point.probabilities = vec![0.9, 0.1],
            2 => {
                forged.request.arrived_laws[1].probabilities = vec![0.5, 0.5];
                forged.request.arrived_laws[1].empirical_counts = Some(vec![50, 50]);
            }
            _ => forged.request.assignment[0].1 = ValueWire::Int64(0),
        }
        // A producer can reseal bytes, but must reproduce the changed scientific result.
        let sealed =
            antecedent_io::convert::to_cbor(&(forged.version, &forged.request, &forged.result))
                .unwrap();
        forged.identity = antecedent_core::blake3_hex(&sealed);
        assert!(
            detail(
                ArrivalArtifact::consume(
                    &forged.to_bytes().unwrap(),
                    &artifact.result.proposal_identity,
                    &ExecutionContext::for_tests(3)
                )
                .unwrap_err()
            )
            .contains(antecedent_core::reason_details::proposal_arrival::REPLAY_MISMATCH)
        );
    }
    assert!(
        ArrivalArtifact::consume(
            &bytes[..bytes.len() - 1],
            &artifact.result.proposal_identity,
            &ExecutionContext::for_tests(3)
        )
        .is_err()
    );
}
#[test]
fn arrival_count_snapshot_population_assignment_and_sampling_refusals() {
    let original = fixture();
    for change in 0..8 {
        let mut r = original.clone();
        match change {
            0 => r.arrived_laws[0].empirical_counts = None,
            1 => {
                r.arrived_laws[0].probabilities = vec![0.5, 0.5];
                r.arrived_laws[0].empirical_counts = Some(vec![25, 25]);
            }
            2 => r.arrived_laws[0].snapshot = "wrong-snapshot".into(),
            3 => r.arrived_laws[0].population = "target".into(),
            4 => r.assignment[0].0 = 1,
            5 => r.catalog.bindings[0].sampling = "clustered".into(),
            6 => r.arrived_laws[0].origin = "supplied_exact".into(),
            _ => r.operations = 0,
        }
        assert!(execute(&r, &ExecutionContext::for_tests(3)).is_err(), "change {change}");
    }
    let ctx = ExecutionContext::for_tests(3);
    ctx.cancellation.cancel();
    assert!(
        detail(execute(&original, &ctx).unwrap_err())
            .contains(antecedent_core::reason_details::proposal_arrival::CANCELLED)
    );
}

#[test]
fn arrival_checked_z_transport_replays_original_proof_and_actual_count_worlds() {
    let artifact =
        ArrivalArtifact::produce(fixture_family(true), &ExecutionContext::for_tests(3)).unwrap();
    assert!((artifact.result.mean.unwrap() - 0.8).abs() < 1e-12);
    assert_eq!(artifact.result.point.probabilities, vec![0.2, 0.8]);
    let replay = ArrivalArtifact::consume(
        &artifact.to_bytes().unwrap(),
        &artifact.result.proposal_identity,
        &ExecutionContext::for_tests(21),
    )
    .unwrap();
    assert_eq!(replay.result, artifact.result);
}

/// The evaluation operation and depth bounds refuse one below the work the request needs and
/// admit exactly that work; the recursion ceiling refuses one past it.
///
/// Reference: the exact evaluator charges a fixed number of operations and a fixed recursion
/// depth for this request, so there is a unique smallest `operations` (and smallest `depth`)
/// that evaluates. The oracle is that threshold, found by bisection over the same entry point:
/// at the threshold the evaluation succeeds with the pinned mean, one below it the original
/// evaluator refuses, and the published defaults (100000 operations, depth 128) admit it. The
/// structural ceiling is `depth <= 256`: 256 passes the structural check, 257 refuses with
/// `proposal_arrival.bounds_exceeded`. Tolerance is zero on the thresholds and 1e-12 on the mean.
#[test]
fn arrival_evaluation_operation_and_depth_bounds_refuse_one_past_and_admit_the_bound() {
    use antecedent_core::reason_details::proposal_arrival as reason;
    let request = fixture();
    assert_eq!((request.operations, request.depth), (100_000, 128));
    let run = |operations: usize, depth: usize| {
        let mut r = request.clone();
        r.operations = operations;
        r.depth = depth;
        execute(&r, &ExecutionContext::for_tests(3))
    };
    let smallest = |ok: &dyn Fn(usize) -> bool, high: usize| {
        assert!(ok(high), "the largest probed bound must admit the request");
        let (mut lo, mut hi) = (1_usize, high);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if ok(mid) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo
    };

    let operations = smallest(&|n| run(n, 128).is_ok(), 100_000);
    let admitted = run(operations, 128).unwrap();
    assert!((admitted.mean.unwrap() - pin("active_mean").as_f64().unwrap()).abs() < 1e-12);
    assert!(run(operations - 1, 128).is_err());
    let message = detail(run(operations - 1, 128).unwrap_err());
    let expected =
        if operations == 1 { reason::BOUNDS_EXCEEDED } else { reason::ORIGINAL_CONSUMER_REFUSED };
    assert!(message.contains(expected), "{message}");

    let depth = smallest(&|n| run(100_000, n).is_ok(), 128);
    let admitted = run(100_000, depth).unwrap();
    assert!((admitted.mean.unwrap() - pin("active_mean").as_f64().unwrap()).abs() < 1e-12);
    let message = detail(run(100_000, depth - 1).unwrap_err());
    let expected =
        if depth == 1 { reason::BOUNDS_EXCEEDED } else { reason::ORIGINAL_CONSUMER_REFUSED };
    assert!(message.contains(expected), "{message}");

    run(100_000, 256).unwrap();
    assert!(detail(run(100_000, 257).unwrap_err()).contains(reason::BOUNDS_EXCEEDED));
}

fn checked_trial_contract(
    criterion: antecedent_design::decision_contract::DecisionCriterion,
) -> antecedent_design::decision_contract::DecisionContract {
    use antecedent_design::decision_contract::{
        ActionKind, DecisionAction, DecisionContract, StructuralPolicy, UtilityExpr,
    };
    let state = ScientificQuantity {
        variable_id: "y".into(),
        variable_name: "y".into(),
        role: QuantityRole::Outcome,
        units: "rate".into(),
        population_id: "source".into(),
        regime_id: "contrast:do(x=1)-do(x=0)".into(),
        horizon: 0,
        functional_id: "mean_difference".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    };
    DecisionContract {
        actions: vec![
            DecisionAction {
                id: "wait".into(),
                kind: ActionKind::Intervention,
                inputs: vec![state.clone()],
                utility: UtilityExpr::product(UtilityExpr::Const(0.0), UtilityExpr::Input(0)),
            },
            DecisionAction {
                id: "act".into(),
                kind: ActionKind::Intervention,
                inputs: vec![state],
                utility: UtilityExpr::Input(0),
            },
        ],
        utility_units: "utility".into(),
        criterion,
        constraints: vec![],
        target_population: "source".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

fn checked_trial_fixture(
    contract: &antecedent_design::decision_contract::DecisionContract,
    ctx: &ExecutionContext,
) -> (Vec<u8>, Vec<u8>, String) {
    let mut graph = Admg::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let family =
        antecedent_design::HedgeRepairFamily::try_new(graph, v(0), v(1), "source", [v(0), v(1)])
            .unwrap();
    let mut study = candidate();
    study.feasibility_notes =
        Arc::from([Arc::from("antecedent.experiment_assignment.v1:independent_fixed")]);
    let report = repair(
        &family,
        std::slice::from_ref(&study),
        RepairObjective::MinimizeCost,
        RepairLimits::default(),
        ctx,
    )
    .unwrap();
    let repair_artifact = RepairReportArtifact::build(
        RepairFamilyRef::Hedge(&family),
        std::slice::from_ref(&study),
        &report,
    )
    .unwrap()
    .with_variable_names(vec!["x".into(), "y".into()])
    .unwrap();
    let id = study.semantic_id().to_string();
    let state =
        antecedent_io::quantity_wire::ScientificQuantityWire::from(&contract.actions[0].inputs[0]);
    let declaration: DesignRankingRequestWire = serde_json::from_value(json!({
        "decision":{"contract_identity":contract.identity().unwrap(),"state_quantity":state,
          "utility_unit":"utility","action_ids":["wait","act"],"intercepts":[0.,0.],
          "slopes":[0.,1.],"prior":{"kind":"draws","states":[0.25,0.75]}},
        "candidates":[{"semantic_id":id,"sample_size":200,"cost":{"amount":1.,"unit":"utility"},
          "signal":{"prior_id":"decision-prior","state_quantity":state,"observation_quantity":state,
            "rng_seed":3,"evidence_lineage":["prior-study"],"conditional_independence":"iid_given_state"},
          "provider":{"kind":"binomial"}}],"rng_seed":3
    })).unwrap();
    let ranking = evaluate(declaration, ctx).unwrap().export("rank").unwrap();
    let mut regimes = family.hypothetical_regimes(&[&study]).unwrap();
    regimes[0].evidence_kind = EvidenceKind::Available;
    let rid = regimes[0].id;
    let coord = |i| VariableCoordinate {
        variable: v(i),
        domain: VariableDomain::Binary,
        unit: Some("rate".into()),
    };
    let catalog = EvidenceCatalog::try_new(
        [Environment::try_new("source", [coord(0), coord(1)], []).unwrap()],
        regimes,
        [RegimeBinding {
            dataset_identity: Some("arrived-data".into()),
            regime: rid,
            snapshot_identity: "arrived-1".into(),
            schema_names: Arc::from(["y".into()]),
            sampling: SamplingDesign::Independent,
            weights: None,
            dependence: DependenceGroup::IndependentStudies,
        }],
        None,
    )
    .unwrap();
    let mut request = ArrivalRequest {
        repair_artifact: repair_artifact.to_bytes("repair").unwrap(),
        ranking_artifact: ranking,
        candidate_id: id,
        catalog: EvidenceCatalogWire::from_catalog(&catalog),
        base_laws: vec![],
        arrived_laws: vec![law(rid, false), law(rid, true)],
        assignment: vec![(0, ValueWire::Int64(1))],
        operations: 100_000,
        depth: 128,
        support_rows: 1024,
        independent_fixed_assignment: true,
    };
    let active = ArrivalArtifact::produce(request.clone(), ctx).unwrap();
    request.assignment[0].1 = ValueWire::Int64(0);
    let control = ArrivalArtifact::produce(request, ctx).unwrap();
    (active.to_bytes().unwrap(), control.to_bytes().unwrap(), active.result.proposal_identity)
}

#[test]
fn checked_arrival_join_replays_original_decision_and_refuses_point_for_law() {
    use antecedent::analysis::checked_arrival_decision::{
        ArrivalCurrentness, CheckedArrivalDecisionReceipt, checked_fixed_trial_arrival_expecting,
    };
    use antecedent_design::decision_contract::DecisionCriterion;
    use antecedent_design::decision_eval::Verdict;
    use antecedent_io::RetainedArtifactIdentity;
    let ctx = ExecutionContext::for_tests(3);
    let contract = checked_trial_contract(DecisionCriterion::PosteriorExpectedUtility);
    let (active, control, proposal) = checked_trial_fixture(&contract, &ctx);
    let active_id = RetainedArtifactIdentity::of_bytes(&active);
    let control_id = RetainedArtifactIdentity::of_bytes(&control);
    let carrier = checked_fixed_trial_arrival_expecting(
        &active,
        &control,
        &active_id,
        &control_id,
        &proposal,
        &ctx,
    )
    .unwrap();
    let compiled = carrier.compile(contract.clone(), &ctx).unwrap();
    assert_eq!(compiled.currentness(), ArrivalCurrentness::NotChecked);
    let direct = compiled.program().execute(&ctx).unwrap();
    assert!(matches!(direct.verdict, Verdict::UniquelyOptimal(ref action) if action == "act"));
    let (receipt, result, _) = CheckedArrivalDecisionReceipt::produce_fixed_trial_expecting(
        &active,
        &control,
        &active_id,
        &control_id,
        &proposal,
        contract,
        &ctx,
    )
    .unwrap();
    assert_eq!(result.contract_identity, direct.contract_identity);
    let bytes = receipt.to_bytes().unwrap();
    let retained = RetainedArtifactIdentity::of_bytes(&bytes);
    let (_, replay, _) =
        CheckedArrivalDecisionReceipt::consume_expecting(&bytes, &retained, &proposal, &ctx)
            .unwrap();
    assert!(matches!(replay.verdict, Verdict::UniquelyOptimal(ref action) if action == "act"));
    let mut altered = bytes.clone();
    *altered.last_mut().unwrap() ^= 1;
    assert!(
        CheckedArrivalDecisionReceipt::consume_expecting(&altered, &retained, &proposal, &ctx)
            .is_err()
    );
    assert!(
        checked_fixed_trial_arrival_expecting(
            &control,
            &active,
            &active_id,
            &control_id,
            &proposal,
            &ctx
        )
        .is_err()
    );
    assert!(
        CheckedArrivalDecisionReceipt::consume_expecting(&bytes, &retained, "other-proposal", &ctx)
            .is_err()
    );

    let nonlinear =
        checked_trial_contract(DecisionCriterion::ThresholdProbability { threshold: 0.1 });
    let (active, control, proposal) = checked_trial_fixture(&nonlinear, &ctx);
    let carrier = checked_fixed_trial_arrival_expecting(
        &active,
        &control,
        &RetainedArtifactIdentity::of_bytes(&active),
        &RetainedArtifactIdentity::of_bytes(&control),
        &proposal,
        &ctx,
    )
    .unwrap();
    assert!(
        carrier.compile(nonlinear, &ctx).is_err(),
        "point-only source cannot satisfy a law demand"
    );
}
