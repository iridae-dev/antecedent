//! Engineering tests of the surface `compiled_robust_decisions.rs` covers. `compiled_robust_decisions.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
use antecedent::{BoundDecisionContract, JointScenarioCarrier, PreparedStudy, RefuteSuite, Study};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::execution_attempt::{Operation, observe_execution};
use antecedent_core::{AverageEffectQuery, ExecutionContext, SearchStop, VariableId};
use antecedent_data::TabularData;
use antecedent_design::decision_adapters::{
    ClaimProbability, SuppliedClaim, adapt_finite_scenarios, evaluate_adapted,
};
use antecedent_design::decision_contract::{
    ActionKind, AdmissibilityRules, AdmissibleDecisionContract, DecisionAction, DecisionContract,
    DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_robustness::{AtomSupport, RobustVerdict};
use antecedent_design::decision_structural::{AtomEvidence, AtomStatus, StructuralVerdict};
use antecedent_estimate::LinearAdjustmentAte;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;

fn prepared(ctx: &ExecutionContext) -> PreparedStudy {
    let t = [0., 1., 0., 1., 0., 1., 0., 1.];
    let z = [0., 0., 1., 1., 0., 0., 1., 1.];
    let y = [0., 2., 1., 3., 1., 3., 2., 4.];
    let data = TabularData::from_f64_columns(vec![
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(3);
    for (a, b) in [(2, 0), (2, 1), (0, 1)] {
        graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    Study::tabular(data)
        .graph(graph)
        .query(AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1)))
        .estimator(LinearAdjustmentAte::new().with_bootstrap_replicates(0))
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
        .prepare(ctx)
        .unwrap()
}
fn q(name: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: name.into(),
        variable_name: name.into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: "target".into(),
        regime_id: "do(joint)".into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}
fn law(positive: bool, alignment: DrawAlignment) -> Box<DistributionArtifact> {
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &[q("a"), q("b")],
        alignment,
        DistributionProvenance {
            source_id: "declared".into(),
            provider_id: "enumeration".into(),
            rng_id: "none".into(),
            snapshot_id: "fixture".into(),
            causal_contract_id: "conditional".into(),
        },
    )
    .unwrap();
    Box::new(
        DistributionArtifact::new(
            DistributionMetadata {
                version: 1,
                identity,
                axes: ["draw".into(), "quantity".into()],
                shape: [2, 2],
                weights: None,
                supported: None,
                calibration: DistributionCalibration::Exact,
                trust: DistributionTrust::Unverified,
                legacy_posterior: None,
                legacy_bindings: None,
            },
            if positive { vec![0., 0., 1., 1.] } else { vec![0., 1., 1., 0.] },
        )
        .unwrap(),
    )
}
fn contract(policy: StructuralPolicy) -> AdmissibleDecisionContract {
    AdmissibleDecisionContract {
        contract: DecisionContract {
            actions: vec![
                DecisionAction {
                    id: "pair".into(),
                    kind: ActionKind::Intervention,
                    inputs: vec![q("a"), q("b")],
                    utility: UtilityExpr::Mul(
                        Box::new(UtilityExpr::Input(0)),
                        Box::new(UtilityExpr::Input(1)),
                    ),
                },
                DecisionAction {
                    id: "safe".into(),
                    kind: ActionKind::Intervention,
                    inputs: vec![q("a")],
                    utility: UtilityExpr::sum(
                        UtilityExpr::product(UtilityExpr::Const(0.), UtilityExpr::Input(0)),
                        UtilityExpr::Const(0.3),
                    ),
                },
            ],
            utility_units: "units".into(),
            criterion: DecisionCriterion::PosteriorExpectedUtility,
            constraints: vec![],
            target_population: "target".into(),
            horizon: 0,
            structural_policy: policy,
        },
        rules: AdmissibilityRules::default(),
    }
}
fn evaluated(id: &str, positive: bool, p: ClaimProbability) -> SuppliedClaim {
    SuppliedClaim {
        id: id.into(),
        probability: p,
        evidence: AtomEvidence::Evaluated(law(positive, DrawAlignment::Joint)),
        support: AtomSupport::supported(),
    }
}
fn source(
    p: &PreparedStudy,
    claims: Vec<SuppliedClaim>,
    exhaustive: bool,
    stop: Option<SearchStop>,
    ctx: &ExecutionContext,
) -> JointScenarioCarrier {
    let c = p.contract().unwrap();
    JointScenarioCarrier::checked(
        &c.identities.target.to_hex(),
        &c.identities.identification.to_hex(),
        "common paired states across actions",
        exhaustive,
        stop,
        adapt_finite_scenarios(claims, StructuralPolicy::ReportOnly).unwrap(),
        ctx,
    )
    .unwrap()
}
fn compile(
    p: &PreparedStudy,
    s: JointScenarioCarrier,
    policy: StructuralPolicy,
    ctx: &ExecutionContext,
) -> antecedent::CompiledRobustDecision {
    let c = p.contract().unwrap();
    p.compile_for_robust_decision(
        BoundDecisionContract::bind(&c, contract(policy)).unwrap(),
        s,
        ctx,
    )
    .unwrap()
}
#[test]
fn compiler_binds_joint_source_without_scalar_fit_and_replays_under_independent_owner() {
    let ctx = ExecutionContext::for_tests(41);
    let p = prepared(&ctx);
    let s = source(
        &p,
        vec![
            evaluated("positive", true, ClaimProbability::CompletionCount(17)),
            evaluated("negative", false, ClaimProbability::CompletionCount(9)),
        ],
        true,
        None,
        &ctx,
    );
    let observed = observe_execution(|| {
        Ok::<_, antecedent::CausalError>(compile(&p, s.clone(), StructuralPolicy::Maximin, &ctx))
    });
    assert_eq!(observed.report.counts(Operation::LeastSquaresSolve).attempted, 0);
    assert_eq!(observed.report.counts(Operation::GlmFit).attempted, 0);
    let compiled = observed.result.unwrap();
    let metadata = compiled.plan().plan_view().unwrap().to_json();
    assert!(metadata.to_string().contains("identified_set"));
    assert!(metadata.to_string().contains("scenario_set"));
    assert!(metadata.to_string().contains(s.identity()));
    let readout = observe_execution(|| compiled.execute(&ctx));
    assert_eq!(readout.report.counts(Operation::LeastSquaresSolve).attempted, 0);
    let readout = readout.result.unwrap();
    assert!(readout.complete());
    assert_eq!(
        readout.decision().completion_counts,
        vec![("positive".into(), 17), ("negative".into(), 9)]
    );
    let bytes = s.export(&ctx).unwrap();
    assert!(JointScenarioCarrier::consume(&bytes, &"0".repeat(64), &ctx).is_err());
    let loaded = JointScenarioCarrier::consume(&bytes, s.identity(), &ctx).unwrap();
    let independent = compile(&prepared(&ctx), loaded, StructuralPolicy::Maximin, &ctx);
    assert_eq!(independent.program_identity(), compiled.program_identity());
    let sealed = compiled.export(&ctx).unwrap();
    assert_eq!(independent.consume(&sealed, &ctx).unwrap().decision(), readout.decision());
    let other = compile(&p, s, StructuralPolicy::ReportOnly, &ctx);
    assert!(other.consume(&sealed, &ctx).is_err());
    let mut corrupt = sealed.clone();
    let last = corrupt.len() - 1;
    corrupt[last] ^= 1;
    assert!(compiled.consume(&corrupt, &ctx).is_err());
    let inner = antecedent_io::compiled_study::open_family_artifact(&sealed, "scenario_decision")
        .unwrap()
        .bytes;
    let mut wire: serde_json::Value =
        antecedent_io::from_cbor(&inner[b"ANTE-COMPILED-ROBUST-1".len()..]).unwrap();
    wire["result"]["actions"][0]["range"] = serde_json::json!([91.0, 92.0]);
    let mut forged_inner = b"ANTE-COMPILED-ROBUST-1".to_vec();
    forged_inner.extend(antecedent_io::to_cbor(&wire).unwrap());
    let forged = antecedent_io::compiled_study::export_family_artifact(
        "scenario_decision",
        &[compiled.program_identity()],
        forged_inner,
    )
    .unwrap();
    assert!(compiled.consume(&forged, &ctx).is_err());
}
#[test]
fn replay_decision_expecting_binds_the_retained_result_bytes() {
    use antecedent_io::RetainedArtifactIdentity;
    let ctx = ExecutionContext::for_tests(41);
    let p = prepared(&ctx);
    let s = source(
        &p,
        vec![
            evaluated("positive", true, ClaimProbability::CompletionCount(17)),
            evaluated("negative", false, ClaimProbability::CompletionCount(9)),
        ],
        true,
        None,
        &ctx,
    );
    let compiled = compile(&p, s, StructuralPolicy::Maximin, &ctx);
    let sealed = compiled.export(&ctx).unwrap();
    let contract = compiled.decision_contract().decision();
    // The consumer retains the container's identity, held apart from the bytes it reads.
    let retained = antecedent_io::compiled_study::unbound_invariant_identity(&sealed).unwrap();
    let plain = compiled
        .source()
        .replay_decision(contract, compiled.program_identity(), &sealed, &ctx)
        .unwrap();
    let bound = compiled
        .source()
        .replay_decision_expecting(contract, compiled.program_identity(), &sealed, &ctx, &retained)
        .unwrap();
    assert_eq!(bound.decision(), plain.decision());
    let other = RetainedArtifactIdentity::of_bytes(b"another result");
    let refused = compiled
        .source()
        .replay_decision_expecting(contract, compiled.program_identity(), &sealed, &ctx, &other)
        .unwrap_err();
    assert_eq!(refused.reason_code(), Some("external_binding_mismatch"), "{refused}");
    // A well-formed container that is not the retained one is a binding mismatch.
    let substitute = antecedent_io::compiled_study::export_family_artifact(
        "scenario_decision",
        &["another program"],
        b"another result",
    )
    .unwrap();
    let refused = compiled
        .source()
        .replay_decision_expecting(
            contract,
            compiled.program_identity(),
            &substitute,
            &ctx,
            &retained,
        )
        .unwrap_err();
    assert_eq!(refused.reason_code(), Some("external_binding_mismatch"), "{refused}");
    // A container with an edited byte fails its own checks before any reading, and is
    // refused as damaged, never mistaken for an earlier format.
    let mut corrupt = sealed.clone();
    let last = corrupt.len() - 1;
    corrupt[last] ^= 1;
    let refused = compiled
        .source()
        .replay_decision_expecting(contract, compiled.program_identity(), &corrupt, &ctx, &retained)
        .unwrap_err();
    assert!(!refused.to_string().contains("retired_format"), "{refused}");
}
#[test]
fn incomplete_search_and_unidentified_mass_never_become_a_complete_choice() {
    let ctx = ExecutionContext::for_tests(41);
    let p = prepared(&ctx);
    let missing = SuppliedClaim {
        id: "unknown".into(),
        probability: ClaimProbability::Genuine(0.2),
        evidence: AtomEvidence::Unidentified,
        support: AtomSupport::supported(),
    };
    let s = source(
        &p,
        vec![
            evaluated("s1", true, ClaimProbability::Genuine(0.6)),
            evaluated("s2", false, ClaimProbability::Genuine(0.2)),
            missing,
        ],
        true,
        Some(SearchStop::Operations),
        &ctx,
    );
    let c = compile(&p, s, StructuralPolicy::Maximin, &ctx);
    let r = c.execute(&ctx).unwrap();
    assert!(!r.complete());
    assert_eq!(r.search_stop(), Some("search.operations"));
    assert_eq!(r.decision().robust.unidentified_mass, Some(0.2));
    assert_eq!(r.decision().robust.evaluated_mass, Some(0.8));
    assert!(matches!(r.decision().robust.verdict, RobustVerdict::InsufficientClaims(_)));
    assert!(matches!(r.decision().structural.verdict, StructuralVerdict::InsufficientScience(_)));
    let s =
        source(&p, vec![evaluated("s1", true, ClaimProbability::Unspecified)], false, None, &ctx);
    let r =
        compile(&p, s, StructuralPolicy::RequireInvariantBestAction, &ctx).execute(&ctx).unwrap();
    assert!(!r.complete());
    assert!(r.decision().robust.verdict.selected_action().is_none());
}
#[test]
fn joint_policy_identity_admission_and_cancellation_refusals_preserve_the_owner() {
    let ctx = ExecutionContext::for_tests(41);
    let p = prepared(&ctx);
    let causal = p.contract().unwrap();
    // A cross-action declaration is required.
    assert!(
        JointScenarioCarrier::checked(
            &causal.identities.target.to_hex(),
            &causal.identities.identification.to_hex(),
            "",
            true,
            None,
            adapt_finite_scenarios(
                vec![evaluated("s", true, ClaimProbability::Unspecified)],
                StructuralPolicy::ReportOnly
            )
            .unwrap(),
            &ctx
        )
        .is_err()
    );
    let s = source(&p, vec![evaluated("s", true, ClaimProbability::Unspecified)], true, None, &ctx);
    let bound =
        BoundDecisionContract::bind(&causal, contract(StructuralPolicy::BayesOverStructures))
            .unwrap();
    assert!(p.compile_for_robust_decision(bound, s.clone(), &ctx).is_err());
    let c = compile(&p, s, StructuralPolicy::Maximin, &ctx);
    let tiny = ctx.clone().with_memory_limit(Some(1));
    assert!(c.execute(&tiny).is_err());
    assert!(c.export(&tiny).is_err());
    let cancelled = ExecutionContext::for_tests(41);
    cancelled.cancellation.cancel();
    assert!(c.execute(&cancelled).is_err());
    assert!(c.consume(&c.export(&ctx).unwrap(), &cancelled).is_err());
    assert!(c.execute(&ctx).is_ok());
}
fn single_input_contract(policy: StructuralPolicy) -> AdmissibleDecisionContract {
    let mut declared = contract(policy);
    declared.contract.actions[0] = DecisionAction {
        id: "direct".into(),
        kind: ActionKind::Intervention,
        inputs: vec![q("a")],
        utility: UtilityExpr::Input(0),
    };
    declared
}
#[test]
fn marginal_scenario_laws_are_admitted_and_read_as_the_direct_evaluation_reads_them() {
    let ctx = ExecutionContext::for_tests(41);
    let p = prepared(&ctx);
    let causal = p.contract().unwrap();
    for (label, declared) in [
        ("an action pairing two inputs", contract(StructuralPolicy::Maximin)),
        ("single-input actions", single_input_contract(StructuralPolicy::Maximin)),
    ] {
        let mut claim = evaluated("s", true, ClaimProbability::Unspecified);
        claim.evidence = AtomEvidence::Evaluated(law(true, DrawAlignment::IndependentMarginals));
        let adapted = adapt_finite_scenarios(vec![claim], StructuralPolicy::Maximin).unwrap();
        let direct = evaluate_adapted(&declared, &adapted).unwrap();
        let carrier = JointScenarioCarrier::checked(
            &causal.identities.target.to_hex(),
            &causal.identities.identification.to_hex(),
            "common paired states across actions",
            true,
            None,
            adapted,
            &ctx,
        )
        .unwrap_or_else(|error| panic!("{label}: the carrier keeps a marginal law: {error:?}"));
        let compiled = p
            .compile_for_robust_decision(
                BoundDecisionContract::bind(&causal, declared).unwrap(),
                carrier,
                &ctx,
            )
            .unwrap();
        let result = compiled.execute(&ctx).unwrap();
        // The evaluation that reads every scenario is the direct one: rows that cannot answer
        // the contract leave their scenario unevaluated under the typed reason.
        let reasons = |decision: &antecedent_design::decision_adapters::AdaptedDecision| {
            decision
                .structural
                .atoms
                .iter()
                .map(|atom| match &atom.status {
                    AtomStatus::Unevaluated(reason) => Some(reason.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(reasons(result.decision()), reasons(&direct), "{label}");
        assert_eq!(
            reasons(&direct),
            vec![Some("joint_law_required".to_owned())],
            "{label}: the typed reason"
        );
        assert_eq!(result.decision().robust.unevaluated_mass, direct.robust.unevaluated_mass);
        assert!(
            !result.complete(),
            "{label}: an unevaluated scenario leaves the decision incomplete"
        );
        assert!(matches!(result.decision().robust.verdict, RobustVerdict::InsufficientClaims(_)));
    }
}
#[test]
fn retained_cache_and_result_release_their_distinct_memory_leases() {
    let ctx = ExecutionContext::for_tests(41).with_memory_limit(Some(64 * 1024 * 1024));
    let p = prepared(&ctx);
    p.contract().unwrap();
    let baseline = ctx.admission().available().bytes();
    let s = source(&p, vec![evaluated("s", true, ClaimProbability::Unspecified)], true, None, &ctx);
    let c = compile(&p, s, StructuralPolicy::Maximin, &ctx);
    let r = c.execute(&ctx).unwrap();
    assert!(ctx.admission().available().bytes() < baseline);
    let clone = r.clone();
    drop(c);
    drop(r);
    assert!(ctx.admission().available().bytes() < baseline);
    drop(clone);
    assert_eq!(ctx.admission().available().bytes(), baseline);
}

#[test]
fn bounded_requests_and_wrong_binding_refuse_and_failed_evaluation_stays_incomplete() {
    let ctx = ExecutionContext::for_tests(41);
    let p = prepared(&ctx);
    let causal = p.contract().unwrap();
    let too_many = (0..257)
        .map(|i| SuppliedClaim {
            id: format!("unknown-{i}"),
            probability: ClaimProbability::Unspecified,
            evidence: AtomEvidence::Unidentified,
            support: AtomSupport::supported(),
        })
        .collect();
    // The scenario count is paid for by the execution's composition work limit, not a fixed cap.
    let tight = ctx.with_composition_work_limit(256);
    let many = JointScenarioCarrier::checked(
        &causal.identities.target.to_hex(),
        &causal.identities.identification.to_hex(),
        "declared",
        true,
        None,
        adapt_finite_scenarios(too_many, StructuralPolicy::ReportOnly).unwrap(),
        &ctx,
    )
    .unwrap();
    assert!(many.evaluate_kernel(&contract(StructuralPolicy::Maximin), &tight).is_err());
    let wrong = JointScenarioCarrier::checked(
        &"0".repeat(64),
        &causal.identities.identification.to_hex(),
        "declared",
        true,
        None,
        adapt_finite_scenarios(
            vec![evaluated("s", true, ClaimProbability::Unspecified)],
            StructuralPolicy::ReportOnly,
        )
        .unwrap(),
        &ctx,
    )
    .unwrap();
    let bound = BoundDecisionContract::bind(&causal, contract(StructuralPolicy::Maximin)).unwrap();
    assert!(p.compile_for_robust_decision(bound, wrong, &ctx).is_err());
    let s = source(&p, vec![evaluated("s", true, ClaimProbability::Unspecified)], true, None, &ctx);
    for constraints in [false, true] {
        let mut c = contract(StructuralPolicy::Maximin);
        if constraints {
            c.contract.constraints = (0..257)
                .map(|i| antecedent_design::decision_contract::HardConstraint {
                    id: format!("c-{i}"),
                    expr: UtilityExpr::Input(0),
                    bound: 2.,
                    min_probability: 1.,
                    units: "units".into(),
                    applies_to: vec!["safe".into()],
                })
                .collect();
        } else {
            let action = c.contract.actions[0].clone();
            c.contract.actions = (0..257)
                .map(|i| DecisionAction { id: format!("a-{i}"), ..action.clone() })
                .collect();
        }
        assert!(s.evaluate_kernel(&c, &tight).is_err());
    }
    let oversized = vec![0; 1024];
    assert!(
        JointScenarioCarrier::consume(
            &oversized,
            s.identity(),
            &ctx.clone().with_memory_limit(Some(1))
        )
        .is_err()
    );
    let mut c = contract(StructuralPolicy::Maximin);
    c.contract.actions[0].utility = UtilityExpr::product(
        UtilityExpr::Input(0),
        UtilityExpr::product(UtilityExpr::Const(f64::MAX), UtilityExpr::Const(f64::MAX)),
    );
    let failed = s.evaluate_kernel(&c, &ctx).unwrap();
    assert!(!failed.complete());
    assert!(failed.decision().robust.verdict.selected_action().is_none());
    assert!(matches!(
        failed.decision().structural.atoms[0].status,
        antecedent_design::decision_structural::AtomStatus::Unevaluated(_)
    ));
    let inner = antecedent_io::compiled_study::open_family_artifact(
        &s.export(&ctx).unwrap(),
        "scenario_carrier",
    )
    .unwrap()
    .bytes;
    let mut wire: serde_json::Value =
        antecedent_io::from_cbor(&inner[b"ANTE-JOINT-SCENARIOS-1".len()..]).unwrap();
    wire["version"] = serde_json::json!(2);
    let mut edited = b"ANTE-JOINT-SCENARIOS-1".to_vec();
    edited.extend(antecedent_io::to_cbor(&wire).unwrap());
    let bytes = antecedent_io::compiled_study::export_family_artifact(
        "scenario_carrier",
        &[s.identity()],
        edited,
    )
    .unwrap();
    assert!(JointScenarioCarrier::consume(&bytes, s.identity(), &ctx).is_err());
}
#[test]
fn the_robust_decision_is_a_parent_program_gated_on_its_own_unit() {
    let ctx = ExecutionContext::for_tests(43);
    let p = prepared(&ctx);
    let s = source(
        &p,
        vec![
            evaluated("positive", true, ClaimProbability::CompletionCount(17)),
            evaluated("negative", false, ClaimProbability::CompletionCount(9)),
        ],
        true,
        None,
        &ctx,
    );
    let compiled = compile(&p, s.clone(), StructuralPolicy::Maximin, &ctx);
    let parent = compiled.decision_plan_view();
    assert_eq!(parent.program().route(), "JointScenarioAttachedDecision");
    let unit = parent.unit_support().expect("the decision's route is bound to its unit");
    assert_eq!(unit.unit(), "propagation_chain.joint_scenario_attached_decision");
    // The one child is the anchor study's program, which keeps its own support cell.
    let anchor = compiled.plan().lowered_program_identity().expect("a lowered anchor");
    let children: Vec<Option<[u8; 32]>> = parent
        .evidence()
        .sources()
        .iter()
        .map(antecedent::planner::lowered::EvidenceSourceRef::digest)
        .collect();
    assert_eq!(children, [Some(*anchor.as_bytes())]);
    assert_eq!(compiled.program_identity(), anchor.to_hex(), "the anchor identity is unchanged");
    assert_ne!(compiled.decision_program_identity(), anchor);
    // Stable across compiles; another declaration is another parent.
    let again = compile(&p, s.clone(), StructuralPolicy::Maximin, &ctx);
    assert_eq!(again.decision_program_identity(), compiled.decision_program_identity());
    let other = compile(&p, s, StructuralPolicy::ReportOnly, &ctx);
    assert_ne!(other.decision_program_identity(), compiled.decision_program_identity());
    // A supported unit runs as before.
    if unit.supported() {
        assert!(compiled.execute(&ctx).unwrap().complete());
    }
}
