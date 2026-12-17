//! Conditioning a continuous joint law on aggregate values and intervals, against hand-derived
//! closed forms.
//!
//! Model: independent `x1..x4` with means (0, 1, 2, 3) and variances (1, 1, 4, 4), and
//! `y = 0.5 x1 + 0.5 x4 + e`, `e ~ N(0, 1)`. The variables sort as x1, x2, x3, x4, y.
//!
//! Evidence `S = x1 + x2 + x3 + x4`: `E S = 6`, `Var S = 1 + 1 + 4 + 4 = 10`.
//! Conditional on `S = 10`, a variable `v` has mean `E v + Cov(v, S) / 10 * (10 - 6)` and
//! covariance `Cov(v, w) - Cov(v, S) Cov(w, S) / 10`:
//!   `Cov(x_j, S) = Var x_j = (1, 1, 4, 4)`; `Cov(y, S) = 0.5 * 1 + 0.5 * 4 = 2.5`
//!   means  x = (0.4, 1.4, 3.6, 4.6), y = 1.5 + 2.5 / 10 * 4 = 2.5
//!   `Var(x_j | S) = Var x_j - Var x_j^2 / 10 = (0.9, 0.9, 2.4, 2.4)`
//!   `Cov(x1, x2 | S) = -1 / 10 = -0.1`, `Cov(x1, x3 | S) = -4 / 10 = -0.4`
//!   `Cov(x2, x4 | S) = -4 / 10 = -0.4`, `Cov(x3, x4 | S) = -16 / 10 = -1.6`
//!   `Var(y) = 0.25 + 1 + 1 = 2.25`, so `Var(y | S) = 2.25 - 2.5^2 / 10 = 1.625`
//!   `Cov(y, x1) = 0.5`, so `Cov(y, x1 | S) = 0.5 - 2.5 * 1 / 10 = 0.25`

use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_model::compose::{
    ComposedLinearGaussian, ComposedModelSpec, Domain, MechanismContext, MechanismDescriptor,
    MechanismForm, MechanismOrigin, MechanismProvenance, ParentBinding, PosteriorDependence,
};
use antecedent_model::observation_query::{
    AggregateConditioningError, AggregateConstraint, AggregateRow, ConditionalJointLaw,
    ConditioningDraws, condition_joint_on_aggregates,
};
use antecedent_stats::result_law::{
    Basis, ColumnCoordinate, Coordinates, LawDeclaration, LawEvidence, LawParts, ProviderSource,
    QuantityCoordinates, Reading, Regime, ResultLaw, Subject,
};

const TOL: f64 = 1e-12;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

fn binding(var: &str) -> ParentBinding {
    ParentBinding {
        variable: var.into(),
        units: "u".into(),
        transform: "identity".into(),
        domain: Domain::Real,
    }
}

fn lg(var: &str, intercept: f64, sigma: f64, parents: &[(&str, f64)]) -> MechanismDescriptor {
    MechanismDescriptor {
        variable: var.into(),
        form: MechanismForm::LinearGaussian {
            intercept,
            sigma,
            coefficients: parents.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
        },
        parents: parents.iter().map(|(p, _)| binding(p)).collect(),
        conditioning_set: parents.iter().map(|(p, _)| (*p).to_owned()).collect(),
        output_units: "u".into(),
        output_transform: "identity".into(),
        output_support: Domain::Real,
        context: MechanismContext { population: "pop".into(), regime: "observational".into() },
        provenance: MechanismProvenance {
            origin: MechanismOrigin::Fitted,
            artifact_id: format!("fit:{var}"),
            evidence_id: format!("data:{var}"),
        },
        latents: Vec::new(),
        uncertainty: None,
    }
}

fn spec() -> ComposedModelSpec {
    let mechanisms = vec![
        lg("x1", 0.0, 1.0, &[]),
        lg("x2", 1.0, 1.0, &[]),
        lg("x3", 2.0, 2.0, &[]),
        lg("x4", 3.0, 2.0, &[]),
        lg("y", 0.0, 1.0, &[("x1", 0.5), ("x4", 0.5)]),
    ];
    let mut edges = Vec::new();
    for m in &mechanisms {
        for p in &m.parents {
            edges.push((p.variable.clone(), m.variable.clone()));
        }
    }
    ComposedModelSpec {
        target: MechanismContext { population: "pop".into(), regime: "observational".into() },
        mechanisms,
        edges,
        invariances: Vec::new(),
        selection_diagrams: Vec::new(),
        dependence: PosteriorDependence::Unknown,
        admit_declared_mechanisms: true,
    }
}

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

fn declaration(seed: u8) -> LawDeclaration {
    let quantity = QuantityCoordinates {
        population: digest(1),
        regime: Regime::observed().labelled(digest(2)),
        horizon: digest(3),
        functional: digest(4),
        units: digest(5),
    };
    LawDeclaration::new(LawParts {
        declaration: digest(seed),
        coordinates: Coordinates::uniform(ColumnCoordinate::new(quantity)),
        provider: digest(6),
        source: ProviderSource::Native { mechanism_version: digest(7) },
        reading: Reading::Observational,
        subject: Subject::Outcome,
        basis: Basis::Predictive,
        evidence: LawEvidence::none(),
    })
    .expect("an observational declaration")
}

fn sum_row() -> AggregateRow {
    AggregateRow {
        name: "S".into(),
        terms: ["x1", "x2", "x3", "x4"].iter().map(|v| ((*v).to_owned(), 1.0)).collect(),
    }
}

fn sum_value(value: f64) -> AggregateConstraint {
    AggregateConstraint::Value { row: sum_row(), value, noise_variance: None }
}

fn sum_at_least(lower: f64) -> AggregateConstraint {
    AggregateConstraint::Interval { row: sum_row(), lower, upper: 100.0 }
}

fn condition(
    declaration: &LawDeclaration,
    aggregates: &[AggregateConstraint],
    sampling: Option<ConditioningDraws>,
) -> Result<ConditionalJointLaw, AggregateConditioningError> {
    let model = ComposedLinearGaussian::compile(&spec()).expect("compiles");
    let joint = model.law(&[]).expect("joint law");
    condition_joint_on_aggregates(&joint, declaration, &[], aggregates, sampling, &ctx())
}

fn near(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= TOL, "{actual} vs {expected}");
}

#[test]
fn a_sum_over_four_periods_conditions_to_the_closed_form_gaussian() {
    let law = condition(&declaration(9), &[sum_value(10.0)], None).expect("conditions");
    assert_eq!(law.variables(), ["x1", "x2", "x3", "x4", "y"]);
    let ResultLaw::Gaussian(gaussian) = law.law() else { panic!("a Gaussian law") };
    let expected_mean = [0.4, 1.4, 3.6, 4.6, 2.5];
    for (actual, expected) in gaussian.mean().iter().zip(expected_mean) {
        near(*actual, expected);
    }
    let covariance = gaussian.covariance();
    let at = |row: usize, column: usize| covariance[row * 5 + column];
    for (index, expected) in [0.9, 0.9, 2.4, 2.4, 1.625].into_iter().enumerate() {
        near(at(index, index), expected);
    }
    near(at(0, 1), -0.1);
    near(at(0, 2), -0.4);
    near(at(1, 3), -0.4);
    near(at(2, 3), -1.6);
    near(at(4, 0), 0.25);
    // The exact step reports one independent functional.
    assert_eq!(law.exact().expect("exact step").rank, 1);
    assert!(law.sampled().is_none());
}

#[test]
fn an_interval_returns_weighted_draws_whose_empirical_mean_brackets_the_truncated_gaussian() {
    // S >= 6 is the upper half of N(6, 10): E[S - 6 | S >= 6] = sqrt(10) * phi(0) / 0.5
    // = 2.52313252. Then E[x4 | S >= 6] = 3 + Cov(x4, S) / Var S * 2.52313252
    // = 3 + 0.4 * 2.52313252 = 4.009253008.
    let law = condition(
        &declaration(9),
        &[sum_at_least(6.0)],
        Some(ConditioningDraws { draws: 20_000, seed: 11 }),
    )
    .expect("conditions");
    let ResultLaw::Draws(draws) = law.law() else { panic!("a weighted draw set") };
    let sampled = law.sampled().expect("sampled step");
    // About half the draws satisfy the evidence.
    assert!(sampled.effective_sample_size > 8_000.0 && sampled.effective_sample_size < 12_000.0);
    // The weighted mean of x4 (index 3) is within five Monte Carlo standard errors of the truth.
    let truth = 3.0 + 0.4 * 2.523_132_52;
    let (estimate, standard_error) = (sampled.means[3], sampled.standard_errors[3]);
    assert!(standard_error > 0.0);
    assert!(
        (estimate - truth).abs() <= 5.0 * standard_error,
        "estimate {estimate} truth {truth} se {standard_error}"
    );
    // The set declares no CDF, quantile or density: only empirical statements.
    assert!(draws.weights().is_some());
    assert_eq!(draws.dimension(), 5);
}

#[test]
fn value_only_evidence_on_one_variable_matches_the_single_outcome_route() {
    // x1 = 1: x1 is observed exactly, so the others are unchanged (independent) and y shifts by
    // Cov(y, x1) / Var x1 * (1 - 0) = 0.5: E[y | x1 = 1] = 1.5 + 0.5 = 2.0, Var = 2.25 - 0.25.
    let model = ComposedLinearGaussian::compile(&spec()).expect("compiles");
    let joint = model.law(&[]).expect("joint law");
    let law = condition_joint_on_aggregates(
        &joint,
        &declaration(9),
        &[("x1".to_owned(), 1.0)],
        &[],
        None,
        &ctx(),
    )
    .expect("conditions");
    let ResultLaw::Gaussian(gaussian) = law.law() else { panic!("a Gaussian law") };
    near(gaussian.mean()[4], 2.0);
    near(gaussian.covariance()[4 * 5 + 4], 2.0);
    near(gaussian.mean()[1], 1.0);
}

#[test]
fn evidence_row_order_is_canonical_but_names_keep_values() {
    let row = |name: &str, variable: &str, value: f64| AggregateConstraint::Value {
        row: AggregateRow { name: name.into(), terms: vec![(variable.into(), 1.0)] },
        value,
        noise_variance: Some(1.0),
    };
    let a = row("a", "x1", 2.0);
    let b = row("b", "x2", 3.0);
    let forward = condition(&declaration(9), &[a.clone(), b.clone()], None).unwrap();
    let reverse = condition(&declaration(9), &[b, a], None).unwrap();
    assert_eq!(forward.identity(), reverse.identity());
    let changed =
        condition(&declaration(9), &[row("a", "x1", 3.0), row("b", "x2", 2.0)], None).unwrap();
    assert_ne!(forward.identity(), changed.identity());
    let ResultLaw::Gaussian(law) = forward.law() else { panic!("Gaussian conditioning") };
    near(law.mean()[0], 1.0);
    near(law.mean()[1], 2.0);
    assert!(condition(&declaration(9), &[row("a", "x1", 2.0), row("a", "x2", 3.0)], None).is_err());
}

#[test]
fn identity_changes_with_the_evidence_and_the_base_law_but_not_with_the_draw_count() {
    let a = condition(&declaration(9), &[sum_value(10.0)], None).unwrap();
    let b = condition(&declaration(9), &[sum_value(11.0)], None).unwrap();
    let other_base = condition(&declaration(10), &[sum_value(10.0)], None).unwrap();
    assert_ne!(a.identity(), b.identity());
    assert_ne!(a.identity(), other_base.identity());
    assert_eq!(
        a.identity(),
        condition(&declaration(9), &[sum_value(10.0)], None).unwrap().identity()
    );

    let draws = |count: usize, seed: u64, lower: f64| {
        condition(
            &declaration(9),
            &[sum_at_least(lower)],
            Some(ConditioningDraws { draws: count, seed }),
        )
        .unwrap()
    };
    let small = draws(500, 1, 6.0);
    let large = draws(900, 2, 6.0);
    // Neither the count nor the seed enters the identity of the law.
    assert_eq!(small.identity(), large.identity());
    assert_ne!(small.identity(), draws(500, 1, 7.0).identity());
    // The identity differs from the base law's.
    assert_ne!(small.identity(), small.base_identity());
}

#[test]
fn refusals_are_typed_and_nothing_is_approximated() {
    // Interval evidence needs draws.
    assert!(matches!(
        condition(&declaration(9), &[sum_at_least(6.0)], None),
        Err(AggregateConditioningError::DrawsRequired)
    ));
    // An unknown variable.
    let unknown = AggregateConstraint::Value {
        row: AggregateRow { name: "Q".into(), terms: vec![("nope".into(), 1.0)] },
        value: 1.0,
        noise_variance: None,
    };
    assert!(matches!(
        condition(&declaration(9), &[unknown], None),
        Err(AggregateConditioningError::UnknownVariable(name)) if name == "nope"
    ));
    // Two pieces of evidence with one name.
    assert!(matches!(
        condition(&declaration(9), &[sum_value(1.0), sum_value(2.0)], None),
        Err(AggregateConditioningError::RepeatedEvidence(_))
    ));
    // An empty aggregate.
    let empty = AggregateConstraint::Value {
        row: AggregateRow { name: "E".into(), terms: Vec::new() },
        value: 1.0,
        noise_variance: None,
    };
    assert!(matches!(
        condition(&declaration(9), &[empty], None),
        Err(AggregateConditioningError::InvalidAggregate { .. })
    ));
    // An interval no draw satisfies is evidence of probability zero, not a guess.
    assert!(matches!(
        condition(
            &declaration(9),
            &[AggregateConstraint::Interval { row: sum_row(), lower: 1.0e6, upper: 2.0e6 }],
            Some(ConditioningDraws { draws: 200, seed: 3 }),
        ),
        Err(AggregateConditioningError::Conditioning(_))
    ));
}

#[test]
fn cancellation_is_observed_before_any_work() {
    let model = ComposedLinearGaussian::compile(&spec()).expect("compiles");
    let joint = model.law(&[]).expect("joint law");
    let ctx = ctx();
    ctx.cancellation.cancel();
    assert!(matches!(
        condition_joint_on_aggregates(&joint, &declaration(9), &[], &[sum_value(10.0)], None, &ctx),
        Err(AggregateConditioningError::Cancelled)
    ));
}
