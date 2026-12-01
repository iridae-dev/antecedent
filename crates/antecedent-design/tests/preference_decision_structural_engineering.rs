//! Engineering tests of the surface `preference_decision_structural.rs` covers. `preference_decision_structural.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::ScientificQuantity;
use antecedent_design::decision_contract::{
    ActionKind, DecisionCriterion, HardConstraint, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_structural::{AtomEvidence, StructuralAtom};
use antecedent_design::preference_contract::{
    ActionInput, PreferenceAction, PreferenceContract, PreferencePolicy,
};
use antecedent_design::preference_decision::{
    AtomChoice, CertifiedRouteReason, PreferenceAtomStatus,
    PreferenceDecisionError as E, PreferenceDecisionOptions, PreferenceVerdict, StructuralPreferenceResult,
    StructuralPreferenceVerdict, evaluate_preference_structural,
};
use antecedent_design::preference_model::{
    Attribute, PreferenceExpr as P, PreferenceParameter, PreferenceSet, ValueModel, shape,
};
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;

mod common;

const INVARIANCE_UNCHECKED: &str =
    "an unidentified or unevaluated structure leaves invariance unchecked";
const WORST_CASE_NEEDS_EVERY_STRUCTURE: &str =
    "a worst case over structures needs every structure evaluated";
const UNRESOLVED_MASS_CAN_CHANGE_BAYES: &str =
    "positive unresolved probability mass can change the Bayes action";

fn quantity(variable: &str, regime: &str, units: &str) -> ScientificQuantity {
    ScientificQuantity {
        units: units.into(),
        regime_id: regime.into(),
        ..common::quantity(variable)
    }
}

fn regime(action: usize) -> String {
    format!("do(a={action})")
}

fn parameter(id: &str, lower: f64, upper: f64) -> PreferenceParameter {
    PreferenceParameter {
        id: id.into(),
        units: "utility/unit".into(),
        lower,
        upper,
        assumption_id: format!("{id}-judgment"),
    }
}

/// `benefit - w * cost`, `w` in `[lower, upper]`.
fn model(lower: f64, upper: f64) -> ValueModel {
    ValueModel {
        attributes: vec![
            Attribute { id: "benefit".into(), units: "events".into() },
            Attribute { id: "cost".into(), units: "usd".into() },
        ],
        preferences: PreferenceSet::new(vec![parameter("w", lower, upper)], vec![]),
        value: P::difference(shape::rate(0), P::product(P::Parameter(0), shape::rate(1))),
        utility_units: "events".into(),
    }
}

fn contract_for(
    model: ValueModel,
    n_actions: usize,
    structural: StructuralPolicy,
    preference: PreferencePolicy,
) -> PreferenceContract {
    let actions: Vec<PreferenceAction> = (0..n_actions)
        .map(|a| PreferenceAction {
            id: ["A", "B", "C", "D"][a].into(),
            kind: ActionKind::Intervention,
            inputs: model
                .attributes
                .iter()
                .map(|attribute| {
                    ActionInput::Quantity(quantity(&attribute.id, &regime(a), &attribute.units))
                })
                .collect(),
        })
        .collect();
    PreferenceContract {
        model,
        actions,
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: structural,
        preference_policy: preference,
    }
}

/// Joint equally weighted draws: `arms[a][k]` holds the draws of attribute `k` under action `a`.
fn law(model: &ValueModel, arms: &[Vec<Vec<f64>>]) -> Box<DistributionArtifact> {
    let mut columns = Vec::new();
    for a in 0..arms.len() {
        for attribute in &model.attributes {
            columns.push(quantity(&attribute.id, &regime(a), &attribute.units));
        }
    }
    let n = arms[0][0].len();
    let mut draws = Vec::new();
    for i in 0..n {
        for arm in arms {
            for attribute in arm {
                draws.push(attribute[i]);
            }
        }
    }
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &columns,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "structure".into(),
            provider_id: "exact-law".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "enumeration".into(),
            causal_contract_id: "checked".into(),
        },
    )
    .unwrap();
    Box::new(
        DistributionArtifact::new(
            DistributionMetadata {
                version: 1,
                identity,
                axes: ["draw".into(), "quantity".into()],
                shape: [n, columns.len()],
                weights: None,
                supported: None,
                calibration: DistributionCalibration::Exact,
                trust: DistributionTrust::Unverified,
                legacy_posterior: None,
                legacy_bindings: None,
            },
            draws,
        )
        .unwrap(),
    )
}

/// One structure in which action `a` has `(benefit, cost) = values[a]` on two equal draws.
fn evaluated(id: &str, probability: Option<f64>, values: &[(f64, f64)]) -> StructuralAtom {
    let m = model(0.0, 1.0);
    let arms: Vec<Vec<Vec<f64>>> =
        values.iter().map(|(b, c)| vec![vec![*b, *b], vec![*c, *c]]).collect();
    atom(id, probability, AtomEvidence::Evaluated(law(&m, &arms)))
}

fn atom(id: &str, probability: Option<f64>, evidence: AtomEvidence) -> StructuralAtom {
    StructuralAtom { id: id.into(), probability, evidence }
}

/// A necessarily best on [0, 1]: margin 4.5 - 3w.
const S1: [(f64, f64); 2] = [(10.0, 4.0), (5.5, 1.0)];
/// A necessarily best on [0, 1]: margin 4 - w.
const S2: [(f64, f64); 2] = [(9.0, 2.0), (5.0, 1.0)];
/// A switch on [0, 1] at w = 1/6: margin 0.5 - 3w.
const S3: [(f64, f64); 2] = [(6.0, 4.0), (5.5, 1.0)];
/// With `S1` on `[0, 2]`, the worst case of A crosses: `min(10 - 4w, 7 - w)`.
const S4: [(f64, f64); 2] = [(7.0, 1.0), (6.0, 1.0)];

fn options() -> PreferenceDecisionOptions {
    PreferenceDecisionOptions::default()
}

fn run(
    lower: f64,
    upper: f64,
    structural: StructuralPolicy,
    preference: PreferencePolicy,
    atoms: &[StructuralAtom],
) -> StructuralPreferenceResult {
    let c = contract_for(model(lower, upper), 2, structural, preference);
    evaluate_preference_structural(&c, atoms, None, options()).unwrap()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs()))
}

fn close_pair(got: Option<(f64, f64)>, want: (f64, f64)) -> bool {
    got.is_some_and(|(lo, hi)| close(lo, want.0) && close(hi, want.1))
}

fn atom_verdict(result: &StructuralPreferenceResult, index: usize) -> PreferenceVerdict {
    match &result.atoms[index].status {
        PreferenceAtomStatus::Evaluated(inner) => inner.verdict.clone(),
        other => panic!("structure {index} was not evaluated: {other:?}"),
    }
}

fn both() -> Vec<String> {
    vec!["A".into(), "B".into()]
}

#[test]
fn invariance_needs_every_structure_to_agree() {
    let invariant = StructuralPolicy::RequireInvariantBestAction;
    let policy = PreferencePolicy::RequireInvariantBestAction;
    let agree = [evaluated("s1", None, &S1), evaluated("s2", None, &S2)];
    let result = run(0.0, 1.0, invariant, policy, &agree);
    assert_eq!(
        result.verdict,
        StructuralPreferenceVerdict::Combined(PreferenceVerdict::NecessarilyBest("A".into()))
    );
    let combined = result.combined.as_ref().unwrap();
    // Ranges over structures: A in [6, 10] and [7, 9]; B in [4.5, 5.5] and [4, 5].
    assert!(close_pair(combined.actions[0].value_range, (6.0, 10.0)));
    assert!(close_pair(combined.actions[1].value_range, (4.0, 5.5)));
    assert!(combined.actions.iter().all(|o| o.coefficients.is_none()));
    assert!(close(combined.actions[1].worst_case_regret.unwrap(), 4.5));
    assert_eq!(combined.n_draws, 4);
    assert_eq!(combined.source.provider_id, "exact-law");
    assert_eq!((result.evaluated_mass, result.unidentified_mass), (None, None));

    let disagree = [evaluated("s1", None, &S1), evaluated("s3", None, &S3)];
    let result = run(0.0, 1.0, invariant, policy, &disagree);
    assert_eq!(
        result.verdict,
        StructuralPreferenceVerdict::StructuresDisagree(vec![
            AtomChoice {
                atom: "s1".into(),
                verdict: PreferenceVerdict::NecessarilyBest("A".into())
            },
            AtomChoice {
                atom: "s3".into(),
                verdict: PreferenceVerdict::PreferenceDependent { possibly_best: both() },
            },
        ])
    );
    let combined = result.combined.as_ref().unwrap();
    assert_eq!(combined.verdict, PreferenceVerdict::PreferenceDependent { possibly_best: both() });
    // The combined margin spans s3's low end and s1's high end.
    let switch = &combined.switches[0];
    assert!(close(switch.margin_range.0, -2.5) && close(switch.margin_range.1, 4.5));
    assert!(switch.margin_coefficients.is_empty());

    let unresolved = [evaluated("s1", None, &S1), atom("s2", None, AtomEvidence::Unidentified)];
    let result = run(0.0, 1.0, invariant, policy, &unresolved);
    assert_eq!(
        result.verdict,
        StructuralPreferenceVerdict::InsufficientScience(INVARIANCE_UNCHECKED.into())
    );
    assert_eq!(result.atoms[1].status, PreferenceAtomStatus::Unidentified);
    // A report-only preference policy claims nothing, so nothing is missing.
    let result = run(0.0, 1.0, invariant, PreferencePolicy::ReportOnly, &unresolved);
    assert_eq!(
        result.verdict,
        StructuralPreferenceVerdict::Combined(PreferenceVerdict::ReportOnly)
    );
}

/// A never beaten on [0, 1] but tied with B at w = 1: margin 3 - 3w.
const S6: [(f64, f64); 2] = [(10.0, 4.0), (7.0, 1.0)];

#[test]
fn an_action_unbeaten_in_every_structure_but_tied_in_one_is_never_beaten() {
    let invariant = StructuralPolicy::RequireInvariantBestAction;
    let policy = PreferencePolicy::RequireInvariantBestAction;
    let result = run(0.0, 1.0, invariant, policy, &[evaluated("s6", None, &S6)]);
    let tied = PreferenceVerdict::NeverBeaten { action: "A".into(), ties_with: vec!["B".into()] };
    assert_eq!(atom_verdict(&result, 0), tied);

    // Unique in s1, tied at an edge in s6: never beaten across structures, not unique.
    let result =
        run(0.0, 1.0, invariant, policy, &[evaluated("s1", None, &S1), evaluated("s6", None, &S6)]);
    assert_eq!(result.verdict, StructuralPreferenceVerdict::Combined(tied.clone()));
    let combined = result.combined.as_ref().unwrap();
    assert_eq!(combined.verdict, tied);
    let (a, b) = (&combined.actions[0], &combined.actions[1]);
    assert!(a.necessarily_best && !a.uniquely_best);
    assert!(!b.necessarily_best && b.dominated_by.is_empty());
    assert_eq!(
        result.statement(),
        "Action A is never beaten for any admissible value of the declared trade-offs and every \
         evaluated structure, and ties with B at some admissible values."
    );

    // Two structures where A is unique keep the unique winner across structures.
    let result =
        run(0.0, 1.0, invariant, policy, &[evaluated("s1", None, &S1), evaluated("s2", None, &S2)]);
    let combined = result.combined.as_ref().unwrap();
    assert!(combined.actions[0].uniquely_best);
    assert_eq!(combined.actions[1].dominated_by, vec!["A".to_string()]);
    assert_eq!(
        result.statement(),
        "Action A is preferred for every admissible value of the declared trade-offs and every \
         evaluated structure."
    );

    // Weighting the structures mixes the coefficients: A - B = 3.75 - 3w on [0, 1], unique.
    let bayes = run(
        0.0,
        1.0,
        StructuralPolicy::BayesOverStructures,
        policy,
        &[evaluated("s1", Some(0.5), &S1), evaluated("s6", Some(0.5), &S6)],
    );
    assert_eq!(
        bayes.verdict,
        StructuralPreferenceVerdict::Combined(PreferenceVerdict::NecessarilyBest("A".into()))
    );
    assert_eq!(
        bayes.statement(),
        "Action A is preferred for every admissible value of the declared trade-offs, with the \
         evaluated structures weighted by their probabilities."
    );
    // Disagreeing structures are named.
    let disagree =
        run(0.0, 1.0, invariant, policy, &[evaluated("s1", None, &S1), evaluated("s3", None, &S3)]);
    assert_eq!(
        disagree.statement(),
        "The evaluated structures s1 and s3 give different verdicts, so no action is preferred \
         across structures."
    );
}

#[test]
fn the_worst_case_over_structures_is_answered_by_linear_programs() {
    // On [0, 2]: g_A = min(10 - 4w, 7 - w) (7 - w up to w = 1, then 10 - 4w), g_B = 5.5 - w.
    // g_A - g_B is 1.5 on [0, 1] and 4.5 - 3w beyond, so it spans [-1.5, 1.5].
    let atoms = [evaluated("s1", None, &S1), evaluated("s4", None, &S4)];
    let worst = StructuralPolicy::Maximin;
    let result = run(0.0, 2.0, worst, PreferencePolicy::RequireInvariantBestAction, &atoms);
    assert_eq!(
        result.verdict,
        StructuralPreferenceVerdict::Combined(PreferenceVerdict::PreferenceDependent {
            possibly_best: both()
        })
    );
    let combined = result.combined.as_ref().unwrap();
    assert!(close_pair(combined.actions[0].value_range, (2.0, 7.0)));
    assert!(close_pair(combined.actions[1].value_range, (3.5, 5.5)));
    let switch = &combined.switches[0];
    assert!(close(switch.margin_range.0, -1.5) && close(switch.margin_range.1, 1.5));
    assert!(switch.margin_coefficients.is_empty());
    assert!(close(switch.favours_second_at[0], 2.0));
    assert!(switch.favours_first_at[0] <= 1.0 + 1e-9);
    assert_eq!(combined.draw_share_best_everywhere, None);

    let result = run(0.0, 2.0, worst, PreferencePolicy::Maximin, &atoms);
    assert_eq!(
        result.verdict,
        StructuralPreferenceVerdict::Combined(PreferenceVerdict::WorstCaseChoice("B".into()))
    );
    // Both worst-case regrets are 1.5.
    let result = run(0.0, 2.0, worst, PreferencePolicy::MinimaxRegret, &atoms);
    assert_eq!(
        result.verdict,
        StructuralPreferenceVerdict::Combined(PreferenceVerdict::Tied(both()))
    );
    let combined = result.combined.as_ref().unwrap();
    assert!(close(combined.actions[0].worst_case_regret.unwrap(), 1.5));
    assert!(close(combined.actions[1].worst_case_regret.unwrap(), 1.5));

    let partial = [
        evaluated("s1", None, &S1),
        evaluated("s4", None, &S4),
        atom("s5", None, AtomEvidence::Unevaluated("budget".into())),
    ];
    let result = run(0.0, 2.0, worst, PreferencePolicy::Maximin, &partial);
    assert_eq!(
        result.verdict,
        StructuralPreferenceVerdict::InsufficientScience(WORST_CASE_NEEDS_EVERY_STRUCTURE.into())
    );
    assert!(result.combined.is_some());
    assert_eq!(result.atoms[2].status, PreferenceAtomStatus::Unevaluated("budget".into()));
}

#[test]
fn weighting_over_structures_mixes_coefficients_without_renormalizing() {
    let bayes = StructuralPolicy::BayesOverStructures;
    let policy = PreferencePolicy::RequireInvariantBestAction;
    let result = run(
        0.0,
        1.0,
        bayes,
        policy,
        &[evaluated("s1", Some(0.5), &S1), evaluated("s3", Some(0.5), &S3)],
    );
    let combined = result.combined.as_ref().unwrap();
    let a = combined.actions[0].coefficients.as_ref().unwrap();
    assert!(close(a[0], 8.0) && close(a[1], -4.0), "{a:?}");
    assert_eq!(
        result.verdict,
        StructuralPreferenceVerdict::Combined(PreferenceVerdict::PreferenceDependent {
            possibly_best: both()
        })
    );
    assert_eq!(result.evaluated_mass, Some(1.0));
    assert_eq!(result.unidentified_mass, Some(0.0));
    assert_eq!(result.unevaluated_mass, Some(0.0));

    let result = run(
        0.0,
        1.0,
        bayes,
        policy,
        &[evaluated("s1", Some(0.5), &S1), evaluated("s2", Some(0.5), &S2)],
    );
    assert_eq!(
        result.verdict,
        StructuralPreferenceVerdict::Combined(PreferenceVerdict::NecessarilyBest("A".into()))
    );

    let unresolved =
        [evaluated("s1", Some(0.6), &S1), atom("s2", Some(0.4), AtomEvidence::Unidentified)];
    let result = run(0.0, 1.0, bayes, policy, &unresolved);
    assert_eq!(
        result.verdict,
        StructuralPreferenceVerdict::InsufficientScience(UNRESOLVED_MASS_CAN_CHANGE_BAYES.into())
    );
    assert!(result.unidentified_mass.is_some_and(|m| close(m, 0.4)));
    let a = result.combined.as_ref().unwrap().actions[0].coefficients.clone().unwrap();
    assert!(close(a[0], 6.0) && close(a[1], -2.4), "{a:?}");

    // Undeclared mass counts as unevaluated.
    let result = run(0.0, 1.0, bayes, policy, &[evaluated("s1", Some(0.5), &S1)]);
    assert!(result.unevaluated_mass.is_some_and(|m| close(m, 0.5)));
    assert!(matches!(result.verdict, StructuralPreferenceVerdict::InsufficientScience(_)));
}

#[test]
fn report_only_returns_each_structure_alone() {
    let result = run(
        0.0,
        1.0,
        StructuralPolicy::ReportOnly,
        PreferencePolicy::RequireInvariantBestAction,
        &[evaluated("s1", None, &S1), evaluated("s3", None, &S3)],
    );
    assert_eq!(result.verdict, StructuralPreferenceVerdict::ReportOnly);
    assert!(result.combined.is_none());
    assert_eq!(atom_verdict(&result, 0), PreferenceVerdict::NecessarilyBest("A".into()));
    assert_eq!(
        atom_verdict(&result, 1),
        PreferenceVerdict::PreferenceDependent { possibly_best: both() }
    );
}

#[test]
fn an_action_excluded_in_one_structure_is_excluded_in_all() {
    let mut c = contract_for(
        model(0.0, 1.0),
        2,
        StructuralPolicy::RequireInvariantBestAction,
        PreferencePolicy::RequireInvariantBestAction,
    );
    // A costs 4 in s1 and 2 in s2; B costs 1 in both.
    c.constraints = vec![HardConstraint {
        id: "budget".into(),
        expr: UtilityExpr::Input(1),
        bound: 3.0,
        min_probability: 1.0,
        units: "usd".into(),
        applies_to: vec![],
    }];
    let atoms = [evaluated("s1", None, &S1), evaluated("s2", None, &S2)];
    let result = evaluate_preference_structural(&c, &atoms, None, options()).unwrap();
    assert_eq!(
        result.verdict,
        StructuralPreferenceVerdict::Combined(PreferenceVerdict::NecessarilyBest("B".into()))
    );
    let PreferenceAtomStatus::Evaluated(second) = &result.atoms[1].status else {
        panic!("s2 was evaluated");
    };
    assert!(!second.actions[0].admissible);
    assert!(second.actions[0].exclusions.is_empty());
    let combined = result.combined.as_ref().unwrap();
    assert!(!combined.actions[0].admissible);
    assert_eq!(combined.actions[0].exclusions[0].constraint_id, "budget");
}

#[test]
fn evidence_that_cannot_answer_keeps_its_structure_unevaluated() {
    let m = model(0.0, 1.0);
    // Only A's coordinates: B's quantities are not found.
    let partial = law(&m, &[vec![vec![1.0, 1.0], vec![1.0, 1.0]]]);
    let atoms = [evaluated("s1", None, &S1), atom("s2", None, AtomEvidence::Evaluated(partial))];
    let result = run(
        0.0,
        1.0,
        StructuralPolicy::RequireInvariantBestAction,
        PreferencePolicy::RequireInvariantBestAction,
        &atoms,
    );
    assert!(matches!(result.atoms[1].status, PreferenceAtomStatus::Unevaluated(_)));
    assert_eq!(
        result.verdict,
        StructuralPreferenceVerdict::InsufficientScience(INVARIANCE_UNCHECKED.into())
    );
}

#[test]
fn every_structure_refusal_names_its_cause() {
    let c = |structural| {
        contract_for(model(0.0, 1.0), 2, structural, PreferencePolicy::RequireInvariantBestAction)
    };
    let invariant = c(StructuralPolicy::RequireInvariantBestAction);
    let refuse = |contract: &PreferenceContract, atoms: &[StructuralAtom]| {
        evaluate_preference_structural(contract, atoms, None, options()).unwrap_err()
    };
    let cases: Vec<(PreferenceContract, Vec<StructuralAtom>, E)> = vec![
        (invariant.clone(), vec![], E::NoStructures),
        (
            invariant.clone(),
            vec![evaluated("s1", None, &S1), evaluated(" ", None, &S2)],
            E::StructureIdBlank { position: 1 },
        ),
        (
            invariant.clone(),
            vec![evaluated("s1", None, &S1), evaluated("s1", None, &S2)],
            E::StructureDuplicate { id: "s1".into() },
        ),
        (
            invariant.clone(),
            vec![evaluated("s1", Some(0.5), &S1), evaluated("s2", None, &S2)],
            E::StructureProbabilitiesPartial,
        ),
        (
            invariant.clone(),
            vec![evaluated("s1", Some(-0.1), &S1), evaluated("s2", Some(0.5), &S2)],
            E::StructureProbabilityInvalid { structure: "s1".into() },
        ),
        (
            invariant,
            vec![evaluated("s1", Some(0.7), &S1), evaluated("s2", Some(0.6), &S2)],
            E::StructureProbabilitiesExceedOne,
        ),
        (
            c(StructuralPolicy::BayesOverStructures),
            vec![evaluated("s1", None, &S1), evaluated("s2", None, &S2)],
            E::StructureProbabilitiesRequired,
        ),
    ];
    let mut details = std::collections::BTreeSet::new();
    for (contract, atoms, expected) in cases {
        let refused = refuse(&contract, &atoms);
        assert_eq!(refused, expected);
        details.insert(refused.detail());
    }
    assert_eq!(details.len(), 7);
    assert!(details.iter().all(|d| d.starts_with("preference_decision.structure")));

    let mut regret = c(StructuralPolicy::Maximin);
    regret.criterion = DecisionCriterion::ExpectedRegret;
    let refused = refuse(&regret, &[evaluated("s1", None, &S1)]);
    assert_eq!(
        refused,
        E::CertifiedRouteRequired { reason: CertifiedRouteReason::WorstCaseOfExpectedRegret }
    );
}

// ---------------------------------------------------------------------------------------------
// Brute-force grid cross-check
// ---------------------------------------------------------------------------------------------

