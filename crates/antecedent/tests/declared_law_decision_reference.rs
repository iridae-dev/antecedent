//! Verification of a decision by expected utility over a declared outcome law.
//!
//! The method is the Bayes decision rule of expected-utility theory (von Neumann and
//! Morgenstern 1944; Savage 1954; Raiffa and Schlaifer 1961; Berger 1985): each action `a` has
//! a utility `U_a` of the outcome, its value is `E[U_a]` under the declared law of the outcome,
//! and the chosen action is the maximiser. The route also publishes the expected regret and the
//! largest regret of each action against the best action draw by draw, and the expected value
//! of perfect information `EVPI = E[max_a U_a] - max_a E[U_a]`.
//!
//! The claims checked are the published numbers and the choice:
//!
//! * for a stored finite law of paired rows with unequal weights, every figure is an exact
//!   weighted sum, held to floating-point rounding and derived by hand below;
//! * for Gaussian laws, which are scored by draws, each figure is held to five standard errors
//!   of its Monte Carlo estimate at the draw count, with the standard error computed from the
//!   closed-form variance of the per-draw quantity (the reference script derives them and
//!   checks them against quadrature and simulation).
//!
//! What this does not check: the calibration of the law, the choice of utility, or any claim
//! about the Monte Carlo error beyond the bound used here; the route itself publishes no
//! standard error for a law it draws from.
//!
//! # The admission of an outcome input by declaration
//!
//! That a law may answer an action's outcome input only when its declaration says it is a
//! predictive law of the outcome under the regime the action names (an observational law is
//! refused until ignorability is declared, and a parameter posterior is not an outcome law) is
//! this project's rule, not a cited result. `an_outcome_input_is_admitted_only_by_declaration`
//! checks that the route follows that rule as stated and no more.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::claim_decision_programs::{TerminalError, compile_declared_law_decision};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{CanonicalWriter, ExecutionContext, SemanticDigest};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_eval::{DecisionResult, Verdict};
use antecedent_design::law_carriage::DrawPlan;
use antecedent_design::law_demand::{
    IGNORABILITY_KIND, LawDemandRefusal, NamedLaw, POSITIVITY_KIND, declare_ignorability,
};
use antecedent_design::law_vocabulary::declare_law;
use antecedent_stats::result_law::{
    AlignmentKey, Basis, DrawsLaw, GaussianLaw, LawEvidence, NormalityBasis, Premise, Reading,
    ReadingKind, ResultLaw, Subject, Supply, Unmet,
};
use serde_json::Value;

/// The multiple of the standard error that bounds a Monte Carlo figure.
///
/// Five standard errors of a mean of independent draws leave a probability of about 6e-7 that
/// the estimate leaves the bound; the seed is fixed, so the test is deterministic, and a wrong
/// rule (a wrong utility, weight or regret convention) moves a figure by more than the bound.
const SIGMAS: f64 = 5.0;

/// Tolerance for the exact finite law: weights are normalised by their sum and averaged in
/// double precision, so a relative 1e-12 covers a few dozen roundings.
const EXACT: f64 = 1e-12;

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

fn named(law: ResultLaw, names: Vec<ScientificQuantity>, reading: Reading) -> NamedLaw {
    let declared = declare_law(
        law,
        &names,
        reading,
        Subject::Outcome,
        Basis::Predictive,
        LawEvidence::undeclared(),
    )
    .unwrap();
    NamedLaw { law: declared, names }
}

fn gaussian(mean: Vec<f64>, covariance: &[f64]) -> ResultLaw {
    ResultLaw::Gaussian(
        GaussianLaw::new(mean, covariance, NormalityBasis::DeclaredModelLaw).unwrap(),
    )
}

fn action(id: &str, inputs: Vec<ScientificQuantity>, utility: UtilityExpr) -> DecisionAction {
    DecisionAction { id: id.into(), kind: ActionKind::Intervention, inputs, utility }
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

/// Decide through the compiled program, returning the kernel's own refusal as it gave it.
fn decide(
    problem: &DecisionContract,
    laws: Vec<NamedLaw>,
    plan: DrawPlan,
) -> Result<DecisionResult, LawDemandRefusal> {
    let ctx = ExecutionContext::for_tests(71);
    let compiled = compile_declared_law_decision(problem.clone(), laws, plan, &ctx)
        .unwrap_or_else(|refusal| panic!("the declaration did not compile: {refusal}"));
    compiled.execute(&ctx).map_err(|error| match error {
        TerminalError::Kernel(refusal) => refusal,
        TerminalError::Refused(refusal) => panic!("the compiler refused the program: {refusal}"),
    })
}

fn reals(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|entry| entry.as_f64().unwrap()).collect()
}

fn expect_close(got: f64, want: f64, bound: f64, what: &str) {
    assert!((got - want).abs() <= bound, "{what}: got {got}, reference {want}, bound {bound}");
}

fn reference() -> Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/design/declared_law_decision/expected.json"
    ))
    .unwrap()
}

/// A stored finite law, worked by hand.
///
/// Four paired rows `(y0, y1)` = `(1, 0)`, `(2, 3)`, `(4, 1)`, `(0, 5)` with weights
/// `0.1, 0.2, 0.3, 0.4` (they sum to one). Action `A` has utility `y0` (outcome under
/// `do(a=0)`), action `B` has utility `y1` (outcome under `do(a=1)`).
///
/// * `E[U_A] = 0.1 * 1 + 0.2 * 2 + 0.3 * 4 + 0.4 * 0 = 0.1 + 0.4 + 1.2 = 1.7`.
/// * `E[U_B] = 0.2 * 3 + 0.3 * 1 + 0.4 * 5 = 0.6 + 0.3 + 2.0 = 2.9`. The Bayes action is `B`.
/// * The best utility per row is `max(y0, y1) = 1, 3, 4, 5`, so `E[max] = 0.1 + 0.6 + 1.2 + 2.0
///   = 3.9` and `EVPI = 3.9 - 2.9 = 1.0`.
/// * Regret against the best per row: `A`: `0, 1, 0, 5`, so the expected regret is
///   `0.2 * 1 + 0.4 * 5 = 2.2` and the largest is 5; `B`: `1, 0, 3, 0`, so the expected regret is
///   `0.1 + 0.9 = 1.0` (which is the `EVPI`: the regret of the Bayes action is the value of
///   perfect information) and the largest is 3.
/// * Kish effective size of the weights: `1 / (0.01 + 0.04 + 0.09 + 0.16) = 1 / 0.3`.
#[test]
fn a_finite_declared_law_decides_by_its_exact_weighted_expected_utilities() {
    antecedent::evidence_unit!("capability", "propagation_chain.declared_law_decision");

    let names = vec![quantity("y0", "do(a=0)"), quantity("y1", "do(a=1)")];
    let key = AlignmentKey::DeclaredBlock(digest("test.declared_law_decision.rows", "paired"));
    let rows = vec![1.0, 0.0, 2.0, 3.0, 4.0, 1.0, 0.0, 5.0];
    let weights = vec![0.1, 0.2, 0.3, 0.4];
    let law = named(
        ResultLaw::Draws(DrawsLaw::new(rows, 2, Some(weights), key).unwrap()),
        names.clone(),
        Reading::Interventional,
    );
    let problem = contract(vec![
        action("A", vec![names[0].clone()], UtilityExpr::Input(0)),
        action("B", vec![names[1].clone()], UtilityExpr::Input(0)),
    ]);
    let result = decide(&problem, vec![law], DrawPlan { draws: 1, seed: 1 }).unwrap();

    let finite = &reference()["cases"]["finite"];
    let expected = reals(&finite["expected_utility"]);
    let regret = reals(&finite["expected_regret"]);
    let largest = reals(&finite["max_regret"]);
    // The reference values agree with the hand derivation above.
    assert_eq!(expected, [1.7, 2.9]);
    assert_eq!(regret, [2.2, 1.0]);
    assert_eq!(largest, [5.0, 3.0]);
    for (index, outcome) in result.actions.iter().enumerate() {
        assert!(outcome.admissible);
        expect_close(outcome.expected_utility, expected[index], EXACT, "expected utility");
        expect_close(outcome.value, expected[index], EXACT, "criterion value");
        expect_close(outcome.expected_regret.unwrap(), regret[index], EXACT, "expected regret");
        expect_close(outcome.max_regret.unwrap(), largest[index], EXACT, "largest regret");
    }
    expect_close(result.evpi.unwrap(), 1.0, EXACT, "expected value of perfect information");
    expect_close(result.evpi.unwrap(), finite["evpi"].as_f64().unwrap(), EXACT, "evpi reference");
    assert_eq!(result.verdict, Verdict::UniquelyOptimal("B".into()));
    assert_eq!(result.n_draws, 4);
    expect_close(result.effective_draws, 1.0 / 0.3, 1e-9, "effective size");
}

/// The published figures of an exact Gaussian law scored by `draws` draws against the reference:
/// the expected utility and the expected regret of each action, the expected value of perfect
/// information and the choice, each within five standard errors.
fn assert_gaussian_figures(result: &DecisionResult, case: &Value, draws: usize) {
    let n = draws as f64;
    let mean = reals(&case["mean"]);
    let variance = reals(&case["variance"]);
    let regret = reals(&case["expected_regret"]);
    let regret_variance = reals(&case["regret_variance"]);
    assert_eq!(result.n_draws, draws);
    for (index, outcome) in result.actions.iter().enumerate() {
        expect_close(
            outcome.expected_utility,
            mean[index],
            SIGMAS * (variance[index] / n).sqrt(),
            &format!("expected utility of {}", outcome.id),
        );
        expect_close(
            outcome.expected_regret.unwrap(),
            regret[index],
            SIGMAS * (regret_variance[index] / n).sqrt(),
            &format!("expected regret of {}", outcome.id),
        );
    }
    let chosen = case["chosen"].as_str().unwrap();
    let leader = usize::from(chosen == "B");
    // `EVPI` estimates `E[max] - max E`; with the leader fixed, its error is the sample mean of
    // the leader's per-draw regret about its expectation.
    expect_close(
        result.evpi.unwrap(),
        case["evpi"].as_f64().unwrap(),
        SIGMAS * (regret_variance[leader] / n).sqrt(),
        "expected value of perfect information",
    );
    assert_eq!(result.verdict, Verdict::UniquelyOptimal(chosen.into()));
}

/// Two independent Gaussian outcomes, `Y0 ~ N(1, 1)` and `Y1 ~ N(0, 4)`, with a linear and a
/// quadratic utility.
///
/// `U_A = 3 Y0 - 1`: `E = 3 * 1 - 1 = 2`, `Var = 9 * 1 = 9`.
/// `U_B = 5 - 0.5 Y1^2`: `E[Y1^2] = Var Y1 = 4`, so `E = 5 - 2 = 3`; `Var(Y1^2) = 2 * 4^2 = 32`
/// for a centred Gaussian, so `Var U_B = 0.25 * 32 = 8`. The Bayes action is `B` (3 against 2).
/// `E[max(U_A, U_B)]` is not closed form; conditional on `Y1 = y`, `U_A - U_B` is Gaussian with
/// mean `2 - (5 - 0.5 y^2)` and standard deviation 3, whose positive part has the closed-form
/// mean `m Phi(m / s) + s phi(m / s)`; the reference integrates that over `Y1`.
#[test]
fn a_gaussian_law_decides_by_the_closed_form_expected_utilities_of_a_linear_and_a_quadratic_utility()
 {
    antecedent::evidence_unit!("capability", "propagation_chain.declared_law_decision");

    let names = vec![quantity("y0", "do(a=0)"), quantity("y1", "do(a=1)")];
    let law = named(
        gaussian(vec![1.0, 0.0], &[1.0, 0.0, 0.0, 4.0]),
        names.clone(),
        Reading::Interventional,
    );
    let linear = UtilityExpr::difference(
        UtilityExpr::product(UtilityExpr::Const(3.0), UtilityExpr::Input(0)),
        UtilityExpr::Const(1.0),
    );
    let quadratic = UtilityExpr::difference(
        UtilityExpr::Const(5.0),
        UtilityExpr::product(
            UtilityExpr::Const(0.5),
            UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(0)),
        ),
    );
    let problem = contract(vec![
        action("A", vec![names[0].clone()], linear),
        action("B", vec![names[1].clone()], quadratic),
    ]);
    let draws = 400_000;
    let result = decide(&problem, vec![law], DrawPlan { draws, seed: 5 }).unwrap();
    let case = &reference()["cases"]["independent_quadratic"];
    // The closed forms of the derivation above are the reference's means and variances.
    assert_eq!(reals(&case["mean"]), [2.0, 3.0]);
    assert_eq!(reals(&case["variance"]), [9.0, 8.0]);
    assert_gaussian_figures(&result, case, draws);
}

/// Two correlated Gaussian outcomes of one regime, `(Y, W) ~ N((1, 2), [[1, 0.5], [0.5, 2]])`,
/// read jointly by a sum and a product utility.
///
/// `U_A = Y + W`: `E = 1 + 2 = 3`, `Var = 1 + 2 + 2 * 0.5 = 4`.
/// `U_B = Y W`: `E = mu_y mu_w + cov = 2 + 0.5 = 2.5`; by Isserlis' theorem
/// `Var = mu_y^2 s_w^2 + mu_w^2 s_y^2 + 2 mu_y mu_w cov + s_y^2 s_w^2 + cov^2
///      = 2 + 4 + 2 + 2 + 0.25 = 10.25`. The Bayes action is `A` (3 against 2.5). The dependence
/// between the columns enters both: it adds `2 cov` to the first variance and `cov` to the
/// mean of the second, so a law read by independent marginals would give `E[U_B] = 2`.
/// Conditional on `Y = y`, `W` is Gaussian, and `U_A - U_B = y + (1 - y) W` is Gaussian with a
/// closed-form positive part, which the reference integrates over `Y` for `E[max]`.
#[test]
fn a_correlated_gaussian_law_is_read_jointly_by_a_sum_and_a_product_utility() {
    antecedent::evidence_unit!("capability", "propagation_chain.declared_law_decision");

    let names = vec![quantity("y", "do(a=1)"), quantity("w", "do(a=1)")];
    let law = named(
        gaussian(vec![1.0, 2.0], &[1.0, 0.5, 0.5, 2.0]),
        names.clone(),
        Reading::Interventional,
    );
    let sum = UtilityExpr::sum(UtilityExpr::Input(0), UtilityExpr::Input(1));
    let product = UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(1));
    let problem =
        contract(vec![action("A", names.clone(), sum), action("B", names.clone(), product)]);
    let draws = 400_000;
    let result = decide(&problem, vec![law], DrawPlan { draws, seed: 6 }).unwrap();
    let case = &reference()["cases"]["correlated_sum_and_product"];
    assert_eq!(reals(&case["mean"]), [3.0, 2.5]);
    assert_eq!(reals(&case["variance"]), [4.0, 10.25]);
    assert_gaussian_figures(&result, case, draws);
}

/// The route's rule for admitting an outcome input, as stated.
///
/// An observational law of the outcome does not answer an action that reads the outcome under
/// an intervention: the decision is refused with the premise it lacks (an interventional
/// reading, found observational) and the assumption that would supply it (ignorability given
/// the conditioning set). After that assumption is declared the same law is admitted, the
/// decision is made over it, and the assumption and the positivity it needs are listed with the
/// result. A law of a parameter (a posterior) is refused outright, since it is not a law of the
/// outcome. The expected utilities of the admitted law are the closed forms: `Y1 ~ N(2, 1)` with
/// utility `y^2` has `E = 2^2 + 1 = 5` and `Y0 ~ N(0, 1)` has `E = 1`.
#[test]
fn an_outcome_input_is_admitted_only_by_declaration() {
    antecedent::evidence_unit!("capability", "propagation_chain.declared_law_decision");

    let held = vec![quantity("y0", "observational"), quantity("y1", "observational")];
    let observational =
        named(gaussian(vec![0.0, 2.0], &[1.0, 0.0, 0.0, 1.0]), held, Reading::Observational);
    let square = || UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(0));
    let problem = contract(vec![
        action("A", vec![quantity("y1", "do(a=1)")], square()),
        action("B", vec![quantity("y0", "do(a=0)")], square()),
    ]);
    let draws = 400_000;
    let plan = DrawPlan { draws, seed: 7 };

    let Err(LawDemandRefusal::OutcomeInput(refusal)) =
        decide(&problem, vec![observational.clone()], plan)
    else {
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
    assert!(refusal.assumption.is_some());

    let declared = declare_ignorability(&observational, &["do(a=0)", "do(a=1)"]).unwrap();
    let result = decide(&problem, vec![declared], plan).unwrap();
    // Var(Y^2) is 2 sigma^4 + 4 mu^2 sigma^2 = 2 for Y0 ~ N(0, 1) and 2 + 16 = 18 for Y1 ~ N(2, 1).
    let n = draws as f64;
    expect_close(
        result.actions[0].expected_utility,
        5.0,
        SIGMAS * (18.0_f64 / n).sqrt(),
        "expected utility of A",
    );
    expect_close(
        result.actions[1].expected_utility,
        1.0,
        SIGMAS * (2.0_f64 / n).sqrt(),
        "expected utility of B",
    );
    assert_eq!(result.verdict, Verdict::UniquelyOptimal("A".into()));
    for kind in [IGNORABILITY_KIND, POSITIVITY_KIND] {
        assert!(
            result.assumptions.iter().any(|note| note.contains(kind)),
            "{kind} missing from {:?}",
            result.assumptions
        );
    }

    // A posterior over a parameter is not a law of the outcome.
    let names = vec![quantity("y0", "do(a=0)"), quantity("y1", "do(a=1)")];
    let parameter = {
        let declared = declare_law(
            gaussian(vec![0.0, 0.0], &[1.0, 0.0, 0.0, 1.0]),
            &names,
            Reading::Interventional,
            Subject::Parameter,
            Basis::Posterior,
            LawEvidence::undeclared(),
        )
        .unwrap();
        NamedLaw { law: declared, names: names.clone() }
    };
    let problem = contract(vec![
        action("A", vec![names[0].clone()], square()),
        action("B", vec![names[1].clone()], square()),
    ]);
    let refused = decide(&problem, vec![parameter], DrawPlan { draws: 100, seed: 1 });
    let Err(LawDemandRefusal::OutcomeInput(refusal)) = refused else {
        panic!("a parameter posterior is not an outcome law");
    };
    assert_eq!(refusal.unmet.supply, Supply::Derive);
}
