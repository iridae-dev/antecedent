//! Engineering tests of the surface `decision_facade_truth.rs` covers. `decision_facade_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::claim_decision_programs::{
    SuppliedClaimReadout, SuppliedClaimSet, compile_supplied_claim_decision,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{ExecutionContext, SupportStatus};
use antecedent_design::decision_adapters::{ClaimProbability, SuppliedClaim};
use antecedent_design::decision_contract::{
    ActionKind, AdmissibilityRules, AdmissibleDecisionContract, DecisionAction, DecisionContract,
    DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_robustness::{AtomSupport, RobustVerdict};
use antecedent_design::decision_structural::{AtomEvidence, StructuralVerdict};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;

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

// ----------------------------------------------------------------------- propagation_chain.contract_law_decision

// -------------------------------------------------------------------- propagation_chain.decision_functional_value

// -------------------------------------------------------------- propagation_chain.inverse_query_decision

// --------------------------------------------------------- propagation_chain.sensitivity_decision

// ---------------------------------------------------------- propagation_chain.supplied_claim_decision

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

// ------------------------------------- propagation_chain.decision_structural_policy, propagation_chain.decision_robust_verdicts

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
        "propagation_chain.supplied_claim_decision",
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
fn compiled_supplied_claims_report_only_shows_graph_dependence_and_no_weighted_winner() {
    antecedent::evidence_unit!("capability", "propagation_chain.decision_structural_policy");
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
    antecedent::evidence_unit!("capability", "propagation_chain.decision_structural_policy");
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
    antecedent::evidence_unit!("capability", "propagation_chain.decision_structural_policy");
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
fn compiled_supplied_claims_with_opposite_leaders_are_graph_dependent_and_list_each_leader() {
    antecedent::evidence_unit!("capability", "propagation_chain.decision_robust_verdicts");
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
    antecedent::evidence_unit!("capability", "propagation_chain.decision_robust_verdicts");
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
    antecedent::evidence_unit!("capability", "propagation_chain.decision_robust_verdicts");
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
    antecedent::evidence_unit!("capability", "propagation_chain.decision_robust_verdicts");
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
