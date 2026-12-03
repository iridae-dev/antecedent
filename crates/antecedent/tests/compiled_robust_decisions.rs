//! Engineering lifecycle contracts. The independent numerical oracle is separately owed.
use antecedent::{BoundDecisionContract, JointScenarioCarrier, PreparedStudy, RefuteSuite, Study};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{AverageEffectQuery, ExecutionContext, SearchStop, VariableId};
use antecedent_data::TabularData;
use antecedent_design::decision_adapters::{
    ClaimProbability, SuppliedClaim, adapt_finite_scenarios,
};
use antecedent_design::decision_contract::{
    ActionKind, AdmissibilityRules, AdmissibleDecisionContract, DecisionAction, DecisionContract,
    DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_robustness::AtomSupport;
use antecedent_design::decision_structural::AtomEvidence;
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
/// Independent finite enumeration; deliberately owed and excluded from engineering.
#[test]
fn joint_dependence_and_maximin_match_independent_finite_enumeration() {
    antecedent::evidence_unit!("capability", "propagation_chain.joint_scenario_attached_decision");
    let ctx = ExecutionContext::for_tests(41);
    let p = prepared(&ctx);
    // Identical Bernoulli(1/2) marginals: E[AB] is 1/2 under equal states,
    // zero under opposite states. Neither product is recoverable from marginals.
    for (positive, expected) in [(true, "pair"), (false, "safe")] {
        let s = source(
            &p,
            vec![evaluated("s", positive, ClaimProbability::Unspecified)],
            true,
            None,
            &ctx,
        );
        let r = compile(&p, s, StructuralPolicy::Maximin, &ctx).execute(&ctx).unwrap();
        assert_eq!(r.decision().robust.verdict.selected_action(), Some(expected));
        let pair = r.decision().structural.actions.iter().find(|a| a.id == "pair").unwrap();
        assert_eq!(pair.range, Some(if positive { (0.5, 0.5) } else { (0., 0.) }));
    }
    let s = source(
        &p,
        vec![
            evaluated("positive", true, ClaimProbability::Unspecified),
            evaluated("negative", false, ClaimProbability::Unspecified),
        ],
        true,
        None,
        &ctx,
    );
    assert_eq!(
        compile(&p, s.clone(), StructuralPolicy::Maximin, &ctx)
            .execute(&ctx)
            .unwrap()
            .decision()
            .robust
            .verdict
            .selected_action(),
        Some("safe")
    );
    assert!(
        compile(&p, s, StructuralPolicy::RequireInvariantBestAction, &ctx)
            .execute(&ctx)
            .unwrap()
            .decision()
            .robust
            .verdict
            .selected_action()
            .is_none()
    );
}
