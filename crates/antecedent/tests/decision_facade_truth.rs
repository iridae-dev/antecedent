//! Decision capabilities through their compiled facade programs, against the hand-enumerated
//! truths their kernel checks use, on the same declarations.
//!
//! * `decision.contract` (`ContractLawDecision`): actions A (utility `x * y`) and B (the constant
//!   1) on the joint rows `(x, y) = (0, 2), (2, 0)`: E[U_A] = 0, E[U_B] = 1, EVPI 0, regrets 1
//!   and 0, B uniquely optimal (independent marginals would wrongly give E[x]E[y] = 1).
//! * `decision.functionals` (`DecisionFunctionalValue`): the finite law P(Y = 0) = 1/4,
//!   P(Y = 2) = 3/4: E[Y] = 3/2, E[Y^2] = 3, Var(Y) = 3 - 9/4 = 3/4, standard error 0.
//! * `decision.functional_inverse` (`InverseQueryDecision`): Bernoulli(1/4, 1/2, 3/4) actions on
//!   four aligned rows; the target mean 1/2 is first reached by a1.
//! * `decision.sensitivity_composition` (`SensitivityDecision`): A = 2 - gamma against B = 1 on
//!   the grid {0, 0.5, 1.5, 2}: the switch from A to B lies between 0.5 and 1.5, at gamma* = 1.
//! * `decision.structural_robustness` (`IdentifiedSetDecision`): A in [2, 8], B in [4, 6]:
//!   conflicting leaders, maximin B, tied minimax regret 4 and 4, and A once B widens to [3, 6].
//!
//! * `decision.structural_policy` and `decision.robust_verdicts` (`SuppliedClaimDecision`):
//!   structures s1 and s2 with utilities A = (2, 0) and B = (-1, 1) under maximin (worst cases -1
//!   and 0, so B), report-only and unevaluated mass kept unnormalized (A 3/4, B 1/4); and A, B
//!   payoffs (5, 3), (6, 2), (1, 4) giving the structurally robust, graph dependent, support
//!   robust, support dependent and unsupported-extrapolation verdicts. The decision publishes
//!   both units beside the route's own, so each test declares the unit it asserts.
//!
//! Each program is checked to run under its route and to be bound to the unit it publishes.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::claim_decision_programs::{
    ContractSource, IdentifiedSetCarrier, SuppliedClaimReadout, SuppliedClaimSet,
    compile_contract_decision, compile_decision_functional, compile_identified_set_decision,
    compile_supplied_claim_decision,
};
use antecedent::analysis::input_decision_programs::{
    compile_inverse_query, compile_sensitivity_decision,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{ExecutionContext, IdentifiedSet, SupportStatus};
use antecedent_design::decision_adapters::{
    ClaimProbability, IdentifiedUtility, IdentifiedVerdict, SuppliedClaim,
};
use antecedent_design::decision_contract::{
    ActionKind, AdmissibilityRules, AdmissibleDecisionContract, DecisionAction, DecisionContract,
    DecisionCriterion, DecisionFunctional, SourceRepresentation, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_eval::Verdict;
use antecedent_design::decision_robustness::{AtomSupport, RobustVerdict};
use antecedent_design::decision_structural::{AtomEvidence, StructuralVerdict};
use antecedent_design::inverse_query::{
    Comparison, FeasibilityStatus, ForwardClaim, ForwardEvidence, GridScope, InverseConstraint,
    InverseQuery, SelectionRule,
};
use antecedent_design::sensitivity_decision::{
    ActionUtility, AssumptionCoordinate, AssumptionRangeStatement, PointSupport, SamplingStatus,
    SensitivityArtifact, SensitivityDecisionSpec, SensitivityOutcome, SensitivityParts,
    SensitivityProvenance, SurfaceQuantity, UncertaintyRelationship, UtilityTerm,
    contract_from_artifact,
};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::{DistributionMeaningWire, ScientificQuantityWire};

const NEAR_TOLERANCE: f64 = 1e-12;

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() <= NEAR_TOLERANCE * a.abs().max(b.abs()).max(1.0)
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(7)
}

/// The program runs under `route` and its support is read from the unit `unit`.
fn routed(route: &str, unit: &str, lowered_route: &str, view: &antecedent::planner::PlanView) {
    assert_eq!(lowered_route, route);
    let support = view.unit_support().expect("the route is bound to a unit");
    assert_eq!(support.unit(), unit);
}

fn quantity(variable: &str, regime: &str, functional: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: "target".into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: functional.into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

/// An exact finite law: each row is one realization of every column, weighted by `weights`.
fn law(
    columns: &[ScientificQuantity],
    weights: Option<Vec<f64>>,
    rows: &[&[f64]],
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
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [rows.len(), columns.len()],
            weights,
            supported: None,
            calibration: DistributionCalibration::Exact,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        rows.concat(),
    )
    .unwrap()
}

fn action(id: &str, inputs: Vec<ScientificQuantity>, utility: UtilityExpr) -> DecisionAction {
    DecisionAction { id: id.into(), kind: ActionKind::Intervention, inputs, utility }
}

fn contract_of(
    actions: Vec<DecisionAction>,
    criterion: DecisionCriterion,
    structural_policy: StructuralPolicy,
) -> DecisionContract {
    DecisionContract {
        actions,
        utility_units: "units".into(),
        criterion,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy,
    }
}

// ----------------------------------------------------------------------- decision.contract

#[test]
fn compiled_contract_on_joint_rows_chooses_b_with_the_hand_utilities_regrets_and_evpi() {
    let columns = [
        quantity("x", "do(a=A)", "outcome"),
        quantity("y", "do(a=A)", "outcome"),
        quantity("k", "do(a=B)", "outcome"),
    ];
    // Rows (x, y) = (0, 2) and (2, 0), equally weighted; k = 5 is ignored by B's constant.
    let source = law(&columns, None, &[&[0.0, 2.0, 5.0], &[2.0, 0.0, 5.0]]);
    let contract = contract_of(
        vec![
            action(
                "A",
                vec![columns[0].clone(), columns[1].clone()],
                UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(1)),
            ),
            action(
                "B",
                vec![columns[2].clone()],
                UtilityExpr::sum(
                    UtilityExpr::Const(1.0),
                    UtilityExpr::product(UtilityExpr::Const(0.0), UtilityExpr::Input(0)),
                ),
            ),
        ],
        DecisionCriterion::PosteriorExpectedUtility,
        StructuralPolicy::ReportOnly,
    );
    let ctx = ctx();
    let program = compile_contract_decision(contract, ContractSource::Law(source), &ctx).unwrap();
    routed(
        "ContractLawDecision",
        "decision.contract",
        program.lowered().route(),
        &program.plan_view(),
    );
    let result = program.execute(&ctx).unwrap();
    let provenance = result.method_provenance().expect("the compiled run cites its unit");
    assert!(provenance.records.iter().any(|record| record.id == "decision.contract"));

    // A: x*y = 0*2 = 0 and 2*0 = 0, so E[U_A] = 0. B: the constant 1.
    assert!(near(result.actions[0].expected_utility, 0.0));
    assert!(near(result.actions[1].expected_utility, 1.0));
    assert!(result.actions.iter().all(|a| a.admissible && a.exclusions.is_empty()));
    assert_eq!(result.verdict, Verdict::UniquelyOptimal("B".into()));
    // B is best in every row, so perfect information adds nothing: 1 - 1 = 0.
    assert!(near(result.evpi.unwrap(), 0.0));
    // A loses 1 in each row; B never loses.
    assert!(near(result.actions[0].expected_regret.unwrap(), 1.0));
    assert!(near(result.actions[1].expected_regret.unwrap(), 0.0));
    // Independent marginals would give E[x]E[y] = 1; only the joint rows give 0.
    let marginal_mean_product = f64::midpoint(0.0, 2.0) * f64::midpoint(2.0, 0.0);
    assert!(!near(result.actions[0].expected_utility, marginal_mean_product));
}

// -------------------------------------------------------------------- decision.functionals

#[test]
fn compiled_functionals_reach_the_finite_law_expectation_and_variance_identity() {
    let columns = [quantity("y", "do(a=A)", "outcome"), quantity("k", "do(a=B)", "outcome")];
    // P(Y = 0) = 1/4 and P(Y = 2) = 3/4, as raw weights 1 and 3.
    let source = || law(&columns, Some(vec![1.0, 3.0]), &[&[0.0, 1.0], &[2.0, 1.0]]);
    let contract = contract_of(
        vec![
            action("Y", vec![columns[0].clone()], UtilityExpr::Input(0)),
            action(
                "Y2",
                vec![columns[0].clone()],
                UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(0)),
            ),
            action("ref", vec![columns[1].clone()], UtilityExpr::Input(0)),
        ],
        DecisionCriterion::PosteriorExpectedUtility,
        StructuralPolicy::ReportOnly,
    );
    let ctx = ctx();
    let value = |action: &str, functional: DecisionFunctional| {
        let program =
            compile_decision_functional(contract.clone(), action, functional, source(), &ctx)
                .unwrap();
        routed(
            "DecisionFunctionalValue",
            "decision.functionals",
            program.lowered().route(),
            &program.plan_view(),
        );
        program.execute(&ctx).unwrap()
    };
    // E[Y] = 0 * 1/4 + 2 * 3/4 = 3/2; an exact law carries no sampling error.
    let expectation = value("Y", DecisionFunctional::Expectation);
    assert!(near(expectation.value, 1.5));
    assert!(near(expectation.standard_error.unwrap(), 0.0));
    assert_eq!(expectation.source_mode.representation, SourceRepresentation::JointDraws);
    assert!(near(value("Y", DecisionFunctional::ExpectedUtility).value, 1.5));
    // E[Y^2] = 0 * 1/4 + 4 * 3/4 = 3, so Var(Y) = 3 - 9/4 = 3/4 by the identity route.
    let second_moment = value("Y2", DecisionFunctional::Expectation).value;
    assert!(near(second_moment, 3.0));
    let identity_variance = second_moment - expectation.value * expectation.value;
    assert!(near(identity_variance, 0.75));
    let variance = value("Y", DecisionFunctional::Variance).value;
    assert!(near(variance, 0.75));
    assert!(near(variance, identity_variance));
}

// -------------------------------------------------------------- decision.functional_inverse

#[test]
fn compiled_inverse_query_selects_the_least_action_reaching_the_target_mean() {
    const REGIMES: [&str; 3] = ["do(a=0)", "do(a=1)", "do(a=2)"];
    const IDS: [&str; 3] = ["a0", "a1", "a2"];
    let columns: Vec<ScientificQuantity> =
        REGIMES.iter().map(|regime| quantity("y", regime, "outcome")).collect();
    // Bernoulli(1/4, 1/2, 3/4) as four equiprobable aligned rows.
    let bernoulli = law(
        &columns,
        None,
        &[&[1.0, 1.0, 1.0], &[0.0, 1.0, 1.0], &[0.0, 0.0, 1.0], &[0.0, 0.0, 0.0]],
    );
    let query = InverseQuery {
        contract: contract_of(
            IDS.iter()
                .zip(&columns)
                .map(|(id, column)| action(id, vec![column.clone()], UtilityExpr::Input(0)))
                .collect(),
            DecisionCriterion::PosteriorExpectedUtility,
            StructuralPolicy::ReportOnly,
        ),
        grid_order: IDS.iter().map(|id| (*id).to_owned()).collect(),
        grid_scope: GridScope::FiniteEnumeration,
        constraints: vec![InverseConstraint::TargetMean {
            target: 0.5,
            comparison: Comparison::AtLeast,
        }],
        selection: SelectionRule::FirstInGridOrder,
        tolerance: 1e-12,
        max_evaluations: None,
    };
    let evidence = ForwardEvidence {
        point: Some(ForwardClaim::Law(Box::new(bernoulli))),
        ..ForwardEvidence::default()
    };
    let ctx = ctx();
    let program = compile_inverse_query(query, evidence, &ctx).unwrap();
    routed(
        "InverseQueryDecision",
        "decision.functional_inverse",
        program.lowered().route(),
        &program.plan_view(),
    );
    let result = program.execute(&ctx).unwrap();
    // Means by hand: 1/4, 2/4, 3/4.
    for (action, expected) in result.actions.iter().zip([0.25, 0.5, 0.75]) {
        assert!((action.point_values[0].value.unwrap() - expected).abs() <= 1e-9);
    }
    let statuses: Vec<FeasibilityStatus> =
        result.actions.iter().map(|action| action.point.unwrap()).collect();
    assert_eq!(
        statuses,
        vec![
            FeasibilityStatus::Infeasible,
            FeasibilityStatus::Feasible,
            FeasibilityStatus::Feasible
        ]
    );
    assert_eq!(result.selected.as_deref(), Some("a1"), "least action reaching the mean");
    assert!(result.selection_certified);
}

// --------------------------------------------------------- decision.sensitivity_composition

fn surface(name: &str, values: &[f64]) -> SurfaceQuantity {
    let scientific = ScientificQuantity {
        variable_id: name.into(),
        variable_name: name.into(),
        role: QuantityRole::Outcome,
        units: "utils".into(),
        population_id: "target".into(),
        regime_id: "do(a=1)".into(),
        horizon: 0,
        functional_id: "sensitivity_surface".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    };
    SurfaceQuantity {
        quantity: ScientificQuantityWire::from(&scientific),
        lower: values.to_vec(),
        upper: values.to_vec(),
    }
}

/// A = 2 - gamma = (2, 1.5, 0.5, 0) against B = 1 on gamma in {0, 0.5, 1.5, 2}.
fn tipping_artifact() -> SensitivityArtifact {
    let grid = vec![0.0, 0.5, 1.5, 2.0];
    SensitivityArtifact::new(SensitivityParts {
        coordinate: AssumptionCoordinate {
            id: "gamma".into(),
            scale: "sensitivity_parameter".into(),
            units: "dimensionless".into(),
            minimum: 0.0,
            maximum: 2.0,
        },
        support: vec![PointSupport::Supported; grid.len()],
        grid,
        quantities: vec![surface("ua", &[2.0, 1.5, 0.5, 0.0]), surface("ub", &[1.0; 4])],
        actions: vec![
            ActionUtility { id: "A".into(), utility: UtilityTerm::quantity("ua") },
            ActionUtility { id: "B".into(), utility: UtilityTerm::quantity("ub") },
        ],
        uncertainty: UncertaintyRelationship {
            assumption_range: AssumptionRangeStatement {
                kind: "assumption_range".into(),
                interpretation: "assumption range; not a probability".into(),
            },
            identified_bound: None,
            sampling: SamplingStatus::Withheld {
                reason_code: "uncertainty_representation_insufficient".into(),
                detail: antecedent_core::reason_details::joint_sensitivity::NO_INTERVAL_METHOD
                    .into(),
            },
        },
        provenance: SensitivityProvenance {
            source_kind: "supplied_surface".into(),
            query_binding: "sensitivity-test".into(),
            provider_snapshot: "snapshot-1".into(),
            source_regime: "regime:1".into(),
            method: "hand-derived surface".into(),
            causal_contract_id: "checked-contract".into(),
            decision_threshold: None,
            source_tipping: vec![],
        },
    })
    .unwrap()
}

#[test]
fn compiled_sensitivity_decision_tips_at_the_closed_form_crossing() {
    let ctx = ctx();
    let artifact = tipping_artifact();
    let contract =
        contract_from_artifact(&artifact, StructuralPolicy::RequireInvariantBestAction).unwrap();
    let program =
        compile_sensitivity_decision(contract, artifact, SensitivityDecisionSpec::default(), &ctx)
            .unwrap();
    routed(
        "SensitivityDecision",
        "decision.sensitivity_composition",
        program.lowered().route(),
        &program.plan_view(),
    );
    let result = program.execute(&ctx).unwrap();
    // 1 - gamma changes sign between 0.5 (+0.5) and 1.5 (-0.5); linear, so gamma* = 1.
    let SensitivityOutcome::AssumptionDependent { switch } = &result.outcome else {
        panic!("expected a switch, got {:?}", result.outcome);
    };
    assert_eq!(switch.from, vec!["A".to_owned()]);
    assert_eq!(switch.to, vec!["B".to_owned()]);
    assert_eq!((switch.lower, switch.upper, switch.exact), (0.5, 1.5, false));
    assert!((switch.interpolated.unwrap() - 1.0).abs() <= 1e-12);
    assert_eq!(tipping_artifact().decision_outcome(None).unwrap(), result.outcome);
}

// ---------------------------------------------------------- decision.structural_robustness

fn ab_contract(
    criterion: DecisionCriterion,
    policy: StructuralPolicy,
) -> AdmissibleDecisionContract {
    AdmissibleDecisionContract {
        contract: contract_of(
            vec![
                action("A", vec![quantity("a", "do(a=1)", "outcome")], UtilityExpr::Input(0)),
                action("B", vec![quantity("b", "do(a=0)", "outcome")], UtilityExpr::Input(0)),
            ],
            criterion,
            policy,
        ),
        rules: AdmissibilityRules::default(),
    }
}

fn interval(id: &str, lower: f64, upper: f64) -> IdentifiedUtility {
    IdentifiedUtility {
        action_id: id.into(),
        utility: IdentifiedSet::try_new(lower, upper).unwrap(),
        hard_exclusions: vec![],
        support: AtomSupport::supported(),
    }
}

#[test]
fn compiled_identified_sets_give_conflicting_leaders_and_the_hand_regrets() {
    let ctx = ctx();
    let decide = |criterion, policy, sets: Vec<IdentifiedUtility>| {
        let program = compile_identified_set_decision(
            ab_contract(criterion, policy),
            IdentifiedSetCarrier::from_utilities(sets),
            &ctx,
        )
        .unwrap();
        routed(
            "IdentifiedSetDecision",
            "decision.structural_robustness",
            program.lowered().route(),
            &program.plan_view(),
        );
        program.execute(&ctx).unwrap()
    };
    let sets = || vec![interval("A", 2.0, 8.0), interval("B", 4.0, 6.0)];
    let expected_utility = DecisionCriterion::PosteriorExpectedUtility;

    // A in [2, 8], B in [4, 6]: the lower bound favours B, the upper bound A.
    let result = decide(expected_utility, StructuralPolicy::RequireInvariantBestAction, sets());
    assert_eq!(result.actions[0].utility, (2.0, 8.0));
    assert_eq!(result.actions[1].utility, (4.0, 6.0));
    assert_eq!(result.lower_leader.as_deref(), Some("B"));
    assert_eq!(result.upper_leader.as_deref(), Some("A"));
    assert!(result.conflicting_leaders);
    assert!(result.actions.iter().all(|a| a.possibly_optimal && !a.necessarily_optimal));
    assert!(result.actions.iter().all(|a| a.dominated_by.is_empty()));
    assert_eq!(
        result.verdict,
        IdentifiedVerdict::NoNecessarilyBest { possibly_optimal: vec!["A".into(), "B".into()] }
    );
    // Regret over the sets: A loses at most 6 - 2 = 4 to B, B at most 8 - 4 = 4 to A.
    assert!(near(result.actions[0].max_regret.unwrap(), 4.0));
    assert!(near(result.actions[1].max_regret.unwrap(), 4.0));

    // Maximin: worst cases 2 and 4, so B.
    let result = decide(expected_utility, StructuralPolicy::Maximin, sets());
    assert_eq!(result.verdict, IdentifiedVerdict::WorstCaseChoice("B".into()));

    // Minimax regret ties at 4 and 4, so no action is named.
    let result = decide(DecisionCriterion::Regret, StructuralPolicy::Maximin, sets());
    assert_eq!(result.verdict, IdentifiedVerdict::Tied(vec!["A".into(), "B".into()]));

    // Widen B to [3, 6]: B's regret is 8 - 3 = 5 and A's is 6 - 2 = 4, so A.
    let wider = vec![interval("A", 2.0, 8.0), interval("B", 3.0, 6.0)];
    let result = decide(DecisionCriterion::Regret, StructuralPolicy::Maximin, wider);
    assert_eq!(result.verdict, IdentifiedVerdict::MinimaxRegretChoice("A".into()));
    assert!(near(result.actions[1].max_regret.unwrap(), 5.0));

    // Report only returns the intervals.
    let result = decide(expected_utility, StructuralPolicy::ReportOnly, sets());
    assert_eq!(result.verdict, IdentifiedVerdict::ReportOnly);
}

// ------------------------------------- decision.structural_policy, decision.robust_verdicts

fn structure_law(a: f64, b: f64) -> Box<DistributionArtifact> {
    let columns = [quantity("a", "do(a=1)", "outcome"), quantity("b", "do(a=0)", "outcome")];
    Box::new(law(&columns, None, &[&[a, b], &[a, b]]))
}

fn claim(
    id: &str,
    probability: ClaimProbability,
    payoffs: (f64, f64),
    support: AtomSupport,
) -> SuppliedClaim {
    SuppliedClaim {
        id: id.into(),
        probability,
        evidence: AtomEvidence::Evaluated(structure_law(payoffs.0, payoffs.1)),
        support,
    }
}

fn unprobed(id: &str, payoffs: (f64, f64), support: AtomSupport) -> SuppliedClaim {
    claim(id, ClaimProbability::Unspecified, payoffs, support)
}

fn with_rules(
    criterion: DecisionCriterion,
    policy: StructuralPolicy,
    rules: AdmissibilityRules,
) -> AdmissibleDecisionContract {
    AdmissibleDecisionContract { rules, ..ab_contract(criterion, policy) }
}

fn require_supported() -> AdmissibilityRules {
    AdmissibilityRules {
        default_weakest_support: Some(SupportStatus::Supported),
        ..AdmissibilityRules::default()
    }
}

fn decide_claims(
    contract: AdmissibleDecisionContract,
    claims: SuppliedClaimSet,
) -> SuppliedClaimReadout {
    let ctx = ctx();
    let program = compile_supplied_claim_decision(contract, claims, &ctx).unwrap();
    routed(
        "SuppliedClaimDecision",
        "decision.structural_robustness",
        program.lowered().route(),
        &program.plan_view(),
    );
    program.execute(&ctx).unwrap()
}

fn leaders(pairs: &[(&str, &[&str])]) -> Vec<(String, Vec<String>)> {
    pairs
        .iter()
        .map(|(id, ids)| ((*id).to_owned(), ids.iter().map(|s| (*s).to_owned()).collect()))
        .collect()
}

#[test]
fn compiled_supplied_claims_under_maximin_choose_b_with_the_hand_worst_cases() {
    antecedent::evidence_unit!("capability", "decision.structural_policy");
    // s1 has (A, B) = (2, 0) and s2 has (-1, 1), with no probabilities.
    let claims = || {
        SuppliedClaimSet::GraphDependent(vec![
            unprobed("s1", (2.0, 0.0), AtomSupport::supported()),
            unprobed("s2", (-1.0, 1.0), AtomSupport::supported()),
        ])
    };
    let cases = [
        (DecisionCriterion::PosteriorExpectedUtility, StructuralPolicy::Maximin),
        (DecisionCriterion::MaximinOverStructures, StructuralPolicy::ReportOnly),
    ];
    for (criterion, policy) in cases {
        let readout = decide_claims(ab_contract(criterion, policy), claims());
        let structural = &readout.decision.structural;
        // A: (2, -1) has worst case -1; B: (0, 1) has worst case 0.
        assert_eq!(structural.verdict, StructuralVerdict::WorstCaseChoice("B".into()));
        assert_eq!(structural.actions[0].per_atom, vec![Some(2.0), Some(-1.0)]);
        assert_eq!(structural.actions[1].per_atom, vec![Some(0.0), Some(1.0)]);
        assert_eq!(structural.actions[0].range, Some((-1.0, 2.0)));
        assert_eq!(structural.actions[1].range, Some((0.0, 1.0)));
        // No genuine probabilities: no weighted value and no masses.
        assert!(structural.actions.iter().all(|a| a.weighted_value.is_none()));
        assert!(structural.evaluated_mass.is_none() && structural.unevaluated_mass.is_none());
    }
}

#[test]
fn compiled_supplied_claims_report_only_shows_graph_dependence_and_no_weighted_winner() {
    antecedent::evidence_unit!("capability", "decision.structural_policy");
    let claims = || {
        SuppliedClaimSet::GraphDependent(vec![
            unprobed("s1", (2.0, 0.0), AtomSupport::supported()),
            unprobed("s2", (-1.0, 1.0), AtomSupport::supported()),
        ])
    };
    let report = decide_claims(
        ab_contract(DecisionCriterion::PosteriorExpectedUtility, StructuralPolicy::ReportOnly),
        claims(),
    );
    assert_eq!(report.decision.structural.verdict, StructuralVerdict::ReportOnly);
    assert!(report.decision.structural.actions.iter().all(|a| a.weighted_value.is_none()));
    assert!(report.decision.structural.actions.iter().all(|a| a.mass_where_best.is_none()));

    // Requiring an invariant best action finds none: each structure prefers the other's action.
    let invariant = decide_claims(
        ab_contract(
            DecisionCriterion::PosteriorExpectedUtility,
            StructuralPolicy::RequireInvariantBestAction,
        ),
        claims(),
    );
    assert_eq!(
        invariant.decision.structural.verdict,
        StructuralVerdict::NoInvariantBest(vec![
            ("s1".into(), vec!["A".into()]),
            ("s2".into(), vec!["B".into()]),
        ])
    );
}

#[test]
fn compiled_supplied_claims_keep_unevaluated_mass_unnormalized_under_bayes() {
    antecedent::evidence_unit!("capability", "decision.structural_policy");
    let claims = SuppliedClaimSet::WeightedGraphAtoms(vec![
        claim("s1", ClaimProbability::Genuine(0.5), (2.0, 0.0), AtomSupport::supported()),
        claim("s2", ClaimProbability::Genuine(0.25), (-1.0, 1.0), AtomSupport::supported()),
        SuppliedClaim {
            id: "s3".into(),
            probability: ClaimProbability::Genuine(0.25),
            evidence: AtomEvidence::Unevaluated("budget".into()),
            support: AtomSupport::supported(),
        },
    ]);
    let readout = decide_claims(
        ab_contract(
            DecisionCriterion::PosteriorExpectedUtility,
            StructuralPolicy::BayesOverStructures,
        ),
        claims,
    );
    let structural = &readout.decision.structural;
    assert!(near(structural.evaluated_mass.unwrap(), 0.75));
    assert!(near(structural.unevaluated_mass.unwrap(), 0.25));
    assert!(near(structural.unidentified_mass.unwrap(), 0.0));
    // A: 0.5 * 2 + 0.25 * (-1) = 3/4; B: 0.5 * 0 + 0.25 * 1 = 1/4. Dividing by the evaluated
    // mass would give 1 and 1/3; the values stay unnormalized.
    assert!(near(structural.actions[0].weighted_value.unwrap(), 0.75));
    assert!(near(structural.actions[1].weighted_value.unwrap(), 0.25));
    assert!(near(structural.actions[0].mass_where_best.unwrap(), 0.5));
    assert!(near(structural.actions[1].mass_where_best.unwrap(), 0.25));
    assert!(matches!(structural.verdict, StructuralVerdict::InsufficientScience(_)));
    // The robustness record reports the same masses.
    assert!(near(readout.decision.robust.unevaluated_mass.unwrap(), 0.25));
}

#[test]
fn compiled_supplied_claims_refuse_bayes_without_genuine_probabilities() {
    antecedent::evidence_unit!("capability", "decision.structural_policy");
    let claims = SuppliedClaimSet::GraphDependent(vec![
        unprobed("s1", (2.0, 0.0), AtomSupport::supported()),
        unprobed("s2", (-1.0, 1.0), AtomSupport::supported()),
    ]);
    let ctx = ctx();
    let program = compile_supplied_claim_decision(
        ab_contract(
            DecisionCriterion::PosteriorExpectedUtility,
            StructuralPolicy::BayesOverStructures,
        ),
        claims,
        &ctx,
    )
    .unwrap();
    assert!(program.execute(&ctx).is_err());
}

#[test]
fn compiled_supplied_claims_with_an_invariant_leader_are_structurally_robust_with_the_hand_ranges()
{
    antecedent::evidence_unit!("capability", "decision.robust_verdicts");
    let contract = with_rules(
        DecisionCriterion::PosteriorExpectedUtility,
        StructuralPolicy::RequireInvariantBestAction,
        require_supported(),
    );
    let identity = contract.identity().unwrap();
    let base_identity = contract.contract.identity().unwrap();
    let claims = SuppliedClaimSet::GraphDependent(vec![
        unprobed("s1", (5.0, 3.0), AtomSupport::supported()),
        unprobed("s2", (6.0, 2.0), AtomSupport::supported()),
    ]);
    let robust = decide_claims(contract, claims).decision.robust;
    assert_eq!(robust.verdict, RobustVerdict::StructurallyRobust("A".into()));
    assert!(robust.shortfalls.is_empty() && robust.unsupported_atoms.is_empty());
    // The ranges are the hand-set payoffs: A in {5, 6}, B in {2, 3}.
    assert_eq!(robust.actions[0].range, Some((5.0, 6.0)));
    assert_eq!(robust.actions[1].range, Some((2.0, 3.0)));
    assert_eq!(robust.contract_identity, identity);
    assert_eq!(robust.base_contract_identity, base_identity);
}

#[test]
fn compiled_supplied_claims_with_opposite_leaders_are_graph_dependent_and_list_each_leader() {
    antecedent::evidence_unit!("capability", "decision.robust_verdicts");
    let contract = with_rules(
        DecisionCriterion::PosteriorExpectedUtility,
        StructuralPolicy::RequireInvariantBestAction,
        AdmissibilityRules::default(),
    );
    let claims = SuppliedClaimSet::GraphDependent(vec![
        unprobed("s1", (5.0, 3.0), AtomSupport::supported()),
        unprobed("s2", (1.0, 4.0), AtomSupport::supported()),
    ]);
    let robust = decide_claims(contract, claims).decision.robust;
    assert_eq!(
        robust.verdict,
        RobustVerdict::GraphDependentChoice(leaders(&[("s1", &["A"]), ("s2", &["B"])]))
    );
    assert_eq!(robust.verdict.selected_action(), None);
}

#[test]
fn compiled_supplied_claims_set_aside_an_unsupported_structure_that_agrees_as_support_robust() {
    antecedent::evidence_unit!("capability", "decision.robust_verdicts");
    let contract = with_rules(
        DecisionCriterion::PosteriorExpectedUtility,
        StructuralPolicy::RequireInvariantBestAction,
        require_supported(),
    );
    let claims = SuppliedClaimSet::GraphDependent(vec![
        unprobed("s1", (5.0, 3.0), AtomSupport::supported()),
        unprobed("s2", (6.0, 2.0), AtomSupport::uniform(SupportStatus::Extrapolative)),
    ]);
    let robust = decide_claims(contract, claims).decision.robust;
    // s2 fails the rule for both actions, so it is set aside, and A still wins with and without
    // it; A's supported range is s1's 5 alone.
    assert_eq!(robust.verdict, RobustVerdict::SupportRobust("A".into()));
    assert_eq!(robust.unsupported_atoms, vec!["s2".to_owned()]);
    assert_eq!(robust.shortfalls.len(), 2);
    assert_eq!(robust.actions[0].supported_range, Some((5.0, 5.0)));
    assert_eq!(robust.actions[0].unsupported_in, vec!["s2".to_owned()]);
}

#[test]
fn compiled_supplied_claims_are_support_dependent_when_ignoring_support_changes_the_choice() {
    antecedent::evidence_unit!("capability", "decision.robust_verdicts");
    let contract = with_rules(
        DecisionCriterion::PosteriorExpectedUtility,
        StructuralPolicy::RequireInvariantBestAction,
        require_supported(),
    );
    let claims = SuppliedClaimSet::GraphDependent(vec![
        unprobed("s1", (5.0, 3.0), AtomSupport::supported()),
        unprobed("s2", (1.0, 4.0), AtomSupport::uniform(SupportStatus::OutsideEmpiricalSupport)),
    ]);
    let robust = decide_claims(contract, claims).decision.robust;
    // Without s2 only s1 votes, for A; with s2 the structures disagree, so no unrestricted choice.
    assert_eq!(
        robust.verdict,
        RobustVerdict::SupportDependent { supported_choice: "A".into(), unrestricted_choice: None }
    );
    assert_eq!(robust.unsupported_atoms, vec!["s2".to_owned()]);
}

#[test]
fn compiled_supplied_claims_with_no_supported_structure_are_unsupported_extrapolation() {
    antecedent::evidence_unit!("capability", "decision.robust_verdicts");
    let contract = with_rules(
        DecisionCriterion::PosteriorExpectedUtility,
        StructuralPolicy::RequireInvariantBestAction,
        require_supported(),
    );
    let claims = SuppliedClaimSet::GraphDependent(vec![
        unprobed("s1", (5.0, 3.0), AtomSupport::uniform(SupportStatus::Extrapolative)),
        unprobed("s2", (6.0, 2.0), AtomSupport::uniform(SupportStatus::OutsideEmpiricalSupport)),
    ]);
    let robust = decide_claims(contract, claims).decision.robust;
    assert_eq!(robust.verdict, RobustVerdict::UnsupportedExtrapolation);
    assert_eq!(robust.unsupported_atoms, vec!["s1".to_owned(), "s2".to_owned()]);
}
