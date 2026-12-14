//! A declared law reaches a decision through the facade, and the outcome input guards a
//! predicate on what the law declares.
//!
//! Every expected value is hand-derived from the law's moments; a Monte Carlo value is held to
//! five standard errors of its sample mean at the draw count used.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::claim_decision_programs::{TerminalError, compile_declared_law_decision};
use antecedent_contract::{DistributionMeaning, QuantityRole, ScientificQuantity};
use antecedent_core::{CanonicalWriter, ExecutionContext, SemanticDigest};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_eval::{DecisionResult, Verdict};
use antecedent_design::law_carriage::{
    CarriageRefusal, DrawPlan, LawArtifact, OfferedLaw, artifact_of_law, law_of_artifact,
};
use antecedent_design::law_demand::{
    IGNORABILITY_KIND, LawDemandRefusal, NamedLaw, OfferedLawInput, POSITIVITY_KIND,
    RequiredAssumption, decide_over_offered_laws, declare_ignorability,
    meaning_answers_outcome_input,
};
use antecedent_design::law_vocabulary::declare_law;
use antecedent_stats::result_law::{
    AlignmentKey, Basis, DeclaredLaw, DrawsLaw, GaussianLaw, LawDeclaration, LawEvidence, LawParts,
    LawSet, NormalityBasis, Operation, OperationOrigin, Premise, ProviderSource, Reading,
    ReadingKind, ResultLaw, Subject, Supply, Unmet,
};

/// Decide through the compiled twin: the program the declaration lowers to, run under the
/// context, with the kernel's own refusal returned as the kernel gave it.
fn evaluate_declared_law_decision(
    contract: &DecisionContract,
    laws: Vec<NamedLaw>,
    plan: DrawPlan,
    ctx: &ExecutionContext,
) -> Result<DecisionResult, LawDemandRefusal> {
    let compiled = compile_declared_law_decision(contract.clone(), laws, plan, ctx)
        .unwrap_or_else(|refusal| panic!("the declaration did not compile: {refusal}"));
    compiled.execute(ctx).map_err(|error| match error {
        TerminalError::Kernel(refusal) => refusal,
        TerminalError::Refused(refusal) => panic!("the compiler refused the program: {refusal}"),
    })
}

fn digest(tag: &str, text: &str) -> SemanticDigest {
    let mut writer = CanonicalWriter::new(tag);
    writer.text(text);
    SemanticDigest::from_bytes(writer.finish())
}

fn quantity(variable: &str, regime: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: "target".into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn gaussian(mean: Vec<f64>, covariance: &[f64]) -> ResultLaw {
    ResultLaw::Gaussian(
        GaussianLaw::new(mean, covariance, NormalityBasis::DeclaredModelLaw).unwrap(),
    )
}

fn named(
    law: ResultLaw,
    names: Vec<ScientificQuantity>,
    reading: Reading,
    subject: Subject,
    basis: Basis,
) -> NamedLaw {
    let declared =
        declare_law(law, &names, reading, subject, basis, LawEvidence::undeclared()).unwrap();
    NamedLaw { law: declared, names }
}

fn square() -> UtilityExpr {
    UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(0))
}

fn action(id: &str, input: ScientificQuantity) -> DecisionAction {
    DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![input],
        utility: square(),
    }
}

fn contract(actions: Vec<DecisionAction>) -> DecisionContract {
    DecisionContract {
        actions,
        utility_units: "units".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

/// Five standard errors of a mean of `n` draws of variance `variance`.
fn bound(variance: f64, n: usize) -> f64 {
    5.0 * (variance / n as f64).sqrt()
}

#[test]
fn a_gaussian_law_reaches_a_two_action_expected_utility_decision() {
    // Y0 ~ N(1, 1), Y1 ~ N(0, 4), independent; utility y^2. E[Y0^2] = 2, Var(Y0^2) = 6;
    // E[Y1^2] = 4, Var(Y1^2) = 32.
    let names = vec![quantity("y0", "do(a=0)"), quantity("y1", "do(a=1)")];
    let law = named(
        gaussian(vec![1.0, 0.0], &[1.0, 0.0, 0.0, 4.0]),
        names.clone(),
        Reading::Interventional,
        Subject::Outcome,
        Basis::Predictive,
    );
    let problem = contract(vec![action("A", names[0].clone()), action("B", names[1].clone())]);
    let n = 40_000;
    let ctx = ExecutionContext::for_tests(21);
    let result =
        evaluate_declared_law_decision(&problem, vec![law], DrawPlan { draws: n, seed: 8 }, &ctx)
            .unwrap();
    assert!((result.actions[0].expected_utility - 2.0).abs() < bound(6.0, n));
    assert!((result.actions[1].expected_utility - 4.0).abs() < bound(32.0, n));
    assert_eq!(result.verdict, Verdict::UniquelyOptimal("B".into()));
}

fn observational_law() -> (NamedLaw, DecisionContract) {
    let held = vec![quantity("y0", "observational"), quantity("y1", "observational")];
    let law = named(
        gaussian(vec![0.0, 2.0], &[1.0, 0.0, 0.0, 1.0]),
        held,
        Reading::Observational,
        Subject::Outcome,
        Basis::Predictive,
    );
    let problem = contract(vec![
        action("A", quantity("y1", "do(a=1)")),
        action("B", quantity("y0", "do(a=0)")),
    ]);
    (law, problem)
}

#[test]
fn an_observational_law_is_refused_with_its_assumption_and_accepted_once_declared() {
    let (law, problem) = observational_law();
    let ctx = ExecutionContext::for_tests(22);
    let plan = DrawPlan { draws: 30_000, seed: 3 };
    let refused = evaluate_declared_law_decision(&problem, vec![law.clone()], plan, &ctx);
    let Err(LawDemandRefusal::OutcomeInput(refusal)) = refused else {
        panic!("an observational law must not answer an interventional outcome input");
    };
    assert_eq!(
        refusal.unmet,
        Unmet {
            premise: Premise::Reading {
                required: ReadingKind::Interventional,
                found: ReadingKind::Observational
            },
            supply: Supply::Assume
        }
    );
    assert!(matches!(
        refusal.assumption,
        Some(RequiredAssumption::IgnorabilityGivenConditioning { .. })
    ));
    let structured = LawDemandRefusal::OutcomeInput(refusal).to_refusal();
    assert_eq!(structured.code, "bridge_assumption_missing");
    assert_eq!(structured.detail, antecedent_core::reason_details::law_demand::ASSUMPTION_REQUIRED);

    let declared = declare_ignorability(&law, &["do(a=0)", "do(a=1)"]).unwrap();
    let result = evaluate_declared_law_decision(&problem, vec![declared], plan, &ctx).unwrap();
    // Y1 ~ N(2, 1): E[Y1^2] = 5, Var = 18. Y0 ~ N(0, 1): E[Y0^2] = 1, Var = 2.
    assert!((result.actions[0].expected_utility - 5.0).abs() < bound(18.0, plan.draws));
    assert!((result.actions[1].expected_utility - 1.0).abs() < bound(2.0, plan.draws));
    for kind in [IGNORABILITY_KIND, POSITIVITY_KIND] {
        assert!(
            result.assumptions.iter().any(|note| note.contains(kind)),
            "{kind} missing from {:?}",
            result.assumptions
        );
    }
}

#[test]
fn a_parameter_posterior_is_refused_with_the_supply_that_derives_an_outcome_law() {
    let names = vec![quantity("y0", "do(a=0)"), quantity("y1", "do(a=1)")];
    let law = named(
        gaussian(vec![0.0, 0.0], &[1.0, 0.0, 0.0, 1.0]),
        names.clone(),
        Reading::Interventional,
        Subject::Parameter,
        Basis::Posterior,
    );
    let problem = contract(vec![action("A", names[0].clone()), action("B", names[1].clone())]);
    let ctx = ExecutionContext::for_tests(23);
    let refused =
        evaluate_declared_law_decision(&problem, vec![law], DrawPlan { draws: 100, seed: 1 }, &ctx);
    let Err(LawDemandRefusal::OutcomeInput(refusal)) = refused else {
        panic!("a parameter posterior is not an outcome law");
    };
    assert_eq!(refusal.unmet.supply, Supply::Derive);
    assert_eq!(
        LawDemandRefusal::OutcomeInput(refusal).to_refusal().detail,
        antecedent_core::reason_details::law_demand::OUTCOME_INPUT_SUBSTITUTION
    );
}

#[test]
fn marginals_are_refused_where_a_utility_reads_two_columns() {
    let names = vec![quantity("y", "do(a=1)"), quantity("w", "do(a=1)")];
    let stored = ResultLaw::Draws(
        DrawsLaw::new(vec![1.0, 2.0, 3.0, 4.0], 2, None, AlignmentKey::Unaligned).unwrap(),
    );
    let law =
        named(stored, names.clone(), Reading::Interventional, Subject::Outcome, Basis::Predictive);
    let both = DecisionAction {
        id: "A".into(),
        kind: ActionKind::Intervention,
        inputs: names.clone(),
        utility: UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(1)),
    };
    let problem = contract(vec![both, action("B", names[0].clone())]);
    let ctx = ExecutionContext::for_tests(24);
    let refused =
        evaluate_declared_law_decision(&problem, vec![law], DrawPlan { draws: 2, seed: 1 }, &ctx);
    let Err(error) = refused else {
        panic!("marginals must not answer a two-column utility");
    };
    assert_eq!(error.to_refusal().code, "joint_law_required");
}

#[test]
fn a_set_of_differing_laws_is_refused_with_its_supply() {
    let names = vec![quantity("y", "observational")];
    let member = |mean: f64| {
        named(
            gaussian(vec![mean], &[1.0]),
            names.clone(),
            Reading::Observational,
            Subject::Outcome,
            Basis::Predictive,
        )
        .law
    };
    let set = LawSet::new(
        digest("test.set", "class"),
        vec![(digest("test.set", "a"), member(0.0)), (digest("test.set", "b"), member(1.0))],
    )
    .unwrap();
    let problem = contract(vec![
        action("A", quantity("y", "do(a=1)")),
        action("B", quantity("y", "do(a=0)")),
    ]);
    let ctx = ExecutionContext::for_tests(25);
    let refused = decide_over_offered_laws(
        &problem,
        vec![OfferedLawInput { law: OfferedLaw::Set(set), names }],
        DrawPlan { draws: 10, seed: 1 },
        &ctx,
    );
    assert!(matches!(
        refused,
        Err(LawDemandRefusal::Carriage(CarriageRefusal::SetIsNotALaw {
            members: 2,
            supply: Supply::Assume
        }))
    ));
}

#[test]
fn a_tiny_memory_limit_refuses_the_decision_as_a_resource_limit() {
    let names = vec![quantity("y0", "do(a=0)"), quantity("y1", "do(a=1)")];
    let law = named(
        gaussian(vec![0.0, 0.0], &[1.0, 0.0, 0.0, 1.0]),
        names.clone(),
        Reading::Interventional,
        Subject::Outcome,
        Basis::Predictive,
    );
    let problem = contract(vec![action("A", names[0].clone()), action("B", names[1].clone())]);
    let tight = ExecutionContext::for_tests(26).with_memory_limit(Some(64));
    let refused = evaluate_declared_law_decision(
        &problem,
        vec![law],
        DrawPlan { draws: 1_000, seed: 1 },
        &tight,
    );
    let Err(error) = refused else {
        panic!("a decision must not be scored past the memory limit");
    };
    assert_eq!(error.to_refusal().code, "execution_resource_limit");
}

#[test]
fn a_law_round_trips_through_its_artifact_and_the_stored_guard_agrees_with_the_meaning() {
    let names = vec![quantity("y0", "do(a=0)"), quantity("y1", "do(a=1)")];
    let values = vec![1.0, 10.0, 2.0, 20.0, 3.0, 30.0];
    let key = AlignmentKey::DeclaredBlock(digest("test.rows", "rows"));
    let law = named(
        ResultLaw::Draws(DrawsLaw::new(values.clone(), 2, None, key).unwrap()),
        names.clone(),
        Reading::Interventional,
        Subject::Outcome,
        Basis::Predictive,
    );
    let ctx = ExecutionContext::for_tests(27);
    let LawArtifact { artifact, source } =
        artifact_of_law(&law.law, &names, DrawPlan { draws: 0, seed: 0 }, &ctx).unwrap();
    assert_eq!(artifact.draws(), values.as_slice());
    assert_eq!(source.law_identity, law.law.identity());
    let back = law_of_artifact(&artifact).unwrap();
    assert_eq!(back.declaration().coordinates(), law.law.declaration().coordinates());
    assert_eq!(back.law().as_draws().unwrap().values(), values.as_slice());
    // The one guard: the interventional predictive meaning answers an outcome input, and it is
    // the only one that does.
    assert!(meaning_answers_outcome_input(DistributionMeaning::InterventionalPredictive));
    assert!(!meaning_answers_outcome_input(DistributionMeaning::ParameterPosterior));
    assert!(!meaning_answers_outcome_input(DistributionMeaning::PosteriorPredictive));
}

#[test]
fn an_unregistered_producer_reaches_the_decision_by_its_declaration() {
    let names = vec![quantity("y0", "do(a=0)"), quantity("y1", "do(a=1)")];
    let producer = digest("test.synthetic_producer", "fixture only");
    let draws =
        DrawsLaw::new(vec![1.0, 2.0, 3.0, 4.0], 2, None, AlignmentKey::DeclaredBlock(producer))
            .unwrap();
    let input = named(
        ResultLaw::Draws(draws),
        names.clone(),
        Reading::Interventional,
        Subject::Outcome,
        Basis::Predictive,
    );
    let (form, coordinates) = input.law.into_parts();
    let declaration = LawDeclaration::new(LawParts {
        declaration: producer,
        coordinates: coordinates.coordinates().clone(),
        provider: producer,
        source: ProviderSource::Executed { declaration: producer, receipt: producer },
        reading: Reading::Interventional,
        subject: Subject::Outcome,
        basis: Basis::Predictive,
        evidence: LawEvidence::undeclared(),
    })
    .unwrap();
    let law = DeclaredLaw::new(
        form,
        declaration,
        OperationOrigin::Provider { capabilities: vec![Operation::Sample] },
    )
    .unwrap();
    let problem = contract(vec![action("A", names[0].clone()), action("B", names[1].clone())]);
    let result = evaluate_declared_law_decision(
        &problem,
        vec![NamedLaw { law, names }],
        DrawPlan { draws: 2, seed: 8 },
        &ExecutionContext::for_tests(28),
    )
    .unwrap();
    // The aligned rows give mean squares (1 + 9)/2 and (4 + 16)/2.
    assert_eq!(result.actions[0].expected_utility.to_bits(), 5.0_f64.to_bits());
    assert_eq!(result.actions[1].expected_utility.to_bits(), 10.0_f64.to_bits());
    assert_eq!(result.verdict, Verdict::UniquelyOptimal("B".into()));
}

/// The same two-action contract the first test decides: Y0 ~ N(1, 1), Y1 ~ N(0, 4),
/// independent, utility y^2, so the expected utilities are E[Y0^2] = 2 and E[Y1^2] = 4.
fn two_action_problem() -> (NamedLaw, DecisionContract) {
    let names = vec![quantity("y0", "do(a=0)"), quantity("y1", "do(a=1)")];
    let law = named(
        gaussian(vec![1.0, 0.0], &[1.0, 0.0, 0.0, 4.0]),
        names.clone(),
        Reading::Interventional,
        Subject::Outcome,
        Basis::Predictive,
    );
    (law, contract(vec![action("A", names[0].clone()), action("B", names[1].clone())]))
}

#[test]
#[allow(clippy::float_cmp, reason = "the compiled program and the direct call run one kernel")]
fn the_compiled_twin_publishes_under_its_unit_and_its_program_identity_is_stable() {
    let (law, problem) = two_action_problem();
    let ctx = ExecutionContext::for_tests(31);
    let plan = DrawPlan { draws: 40_000, seed: 8 };
    let first =
        compile_declared_law_decision(problem.clone(), vec![law.clone()], plan, &ctx).unwrap();
    let second =
        compile_declared_law_decision(problem.clone(), vec![law.clone()], plan, &ctx).unwrap();
    // The program is a function of the declared inputs alone.
    assert_eq!(first.identity(), second.identity());
    let reseeded = compile_declared_law_decision(
        problem.clone(),
        vec![law.clone()],
        DrawPlan { draws: 40_000, seed: 9 },
        &ctx,
    )
    .unwrap();
    assert_ne!(first.identity(), reseeded.identity(), "the seed is a declared input");

    // The result carries the unit the program ran under and the values of the direct decision.
    let result = first.execute(&ctx).unwrap_or_else(|_| panic!("the program ran"));
    assert_eq!(
        result.measurement().unit(),
        Some("capability:propagation_chain.declared_law_decision")
    );
    let direct =
        antecedent_design::law_demand::decide_over_laws(&problem, vec![law], plan, &ctx).unwrap();
    for (compiled, direct) in result.actions.iter().zip(&direct.actions) {
        assert_eq!(compiled.expected_utility, direct.expected_utility, "same kernel, same draws");
    }
    // E[Y0^2] = 2 with Var(Y0^2) = 6, and E[Y1^2] = 4 with Var(Y1^2) = 32.
    assert!((result.actions[0].expected_utility - 2.0).abs() < bound(6.0, 40_000));
    assert!((result.actions[1].expected_utility - 4.0).abs() < bound(32.0, 40_000));
}
