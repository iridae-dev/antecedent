//! The aggregate and interval observation query through the compiled facade route.
//!
//! Model: independent `x1..x4` with means (0, 1, 2, 3) and variances (1, 1, 4, 4), and
//! `y = 0.5 x1 + 0.5 x4 + e`, `e ~ N(0, 1)`. Evidence `S = x1 + x2 + x3 + x4` has `E S = 6` and
//! `Var S = 10`.
//!   `S = 10`: `E[y | S] = 1.5 + Cov(y, S) / 10 * 4 = 1.5 + 2.5 / 10 * 4 = 2.5`,
//!             `Var(y | S) = 2.25 - 2.5^2 / 10 = 1.625`, `E[x4 | S] = 3 + 4 / 10 * 4 = 4.6`.
//!   `S >= 6`: `E[x4 | S >= 6] = 3 + 0.4 * sqrt(10) * phi(0) / 0.5 = 4.009253008`.

use antecedent::analysis::observation_query::{
    AggregateEvidence, AggregateObservationRequest, AggregateSampling, ContinuousAggregate,
    ObservationClaim, ObservationQueryWire, ObservationResultWire,
    consume_observation_query_artifact,
};
use antecedent::{
    DependenceInput, MechanismCompositionRequest, MechanismInput, MechanismSource,
    PreparedMechanismComposition, StudyBuilder,
};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_model::compose::Domain;
use antecedent_stats::result_law::ResultLaw;

const TOL: f64 = 1e-12;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn quantity(variable: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: format!("label of {variable}"),
        role: if variable == "y" { QuantityRole::Outcome } else { QuantityRole::Covariate },
        units: "u".into(),
        population_id: "pop".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn linear(variable: &str, intercept: f64, sigma: f64, parents: &[(&str, f64)]) -> MechanismInput {
    MechanismInput {
        declaration: MechanismDeclaration {
            output: quantity(variable),
            parents: parents.iter().map(|(p, _)| quantity(p)).collect(),
            conditioning_variable_ids: parents.iter().map(|(p, _)| (*p).to_owned()).collect(),
            origin: MechanismOriginKind::Declared,
            artifact_id: format!("declared:{variable}"),
            evidence_id: format!("assumed:{variable}"),
            latent_causes: Vec::new(),
        },
        source: MechanismSource::DeclaredLinear {
            intercept,
            sigma,
            coefficients: parents.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
        },
        output_support: Domain::Real,
        parent_domains: parents.iter().map(|(p, _)| ((*p).to_owned(), Domain::Real)).collect(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

fn model() -> PreparedMechanismComposition {
    let mechanisms = vec![
        linear("x1", 0.0, 1.0, &[]),
        linear("x2", 1.0, 1.0, &[]),
        linear("x3", 2.0, 2.0, &[]),
        linear("x4", 3.0, 2.0, &[]),
        linear("y", 0.0, 1.0, &[("x1", 0.5), ("x4", 0.5)]),
    ];
    let mut edges = Vec::new();
    for m in &mechanisms {
        for p in &m.declaration.parents {
            edges.push((p.variable_id.clone(), m.declaration.output.variable_id.clone()));
        }
    }
    StudyBuilder::mechanism_composition(
        MechanismCompositionRequest {
            target_population_id: "pop".into(),
            target_regime_id: "observational".into(),
            mechanisms,
            edges,
            admissions: Vec::new(),
            dependence: DependenceInput::Unknown,
            admit_declared_mechanisms: true,
        },
        &ctx(),
    )
    .unwrap()
}

fn sum() -> ContinuousAggregate {
    ContinuousAggregate::sum("S", &["x1", "x2", "x3", "x4"])
}

fn request(
    evidence: AggregateEvidence,
    sampling: Option<AggregateSampling>,
) -> AggregateObservationRequest {
    AggregateObservationRequest {
        outcome: "y".into(),
        interventions: Vec::new(),
        observed: Vec::new(),
        aggregates: vec![evidence],
        sampling,
    }
}

fn exact(value: f64) -> AggregateEvidence {
    AggregateEvidence::Value { aggregate: sum(), value, noise_variance: None }
}

fn at_least(lower: f64) -> AggregateEvidence {
    AggregateEvidence::Interval { aggregate: sum(), lower, upper: 100.0 }
}

fn claim(request: &AggregateObservationRequest) -> ObservationClaim {
    model().observe_aggregates(request, &ctx()).unwrap()
}

#[test]
fn a_sum_over_four_periods_returns_the_conditional_law_and_its_moments() {
    let claim = claim(&request(exact(10.0), None));
    let law = claim.conditional_law().expect("a conditional law");
    let ResultLaw::Gaussian(gaussian) = law.law() else { panic!("Gaussian") };
    assert!((gaussian.mean()[3] - 4.6).abs() < TOL);
    // The mean and variance accessors derive from the law.
    let (mean, variance, _) = claim.gaussian_conditional().expect("moments");
    assert!((mean - 2.5).abs() < TOL);
    assert!((variance - 1.625).abs() < TOL);
    // Exact Gaussian laws declare a CDF: y | S is N(2.5, 1.625), so its median is 2.5.
    assert!((law.cdf("y", 2.5).unwrap() - 0.5).abs() < 1e-9);
    assert_eq!(claim.operation(), "conditioning");
}

#[test]
fn an_interval_returns_draws_and_only_empirical_statements() {
    let sampling = Some(AggregateSampling { draws: 20_000, seed: 11 });
    let claim = claim(&request(at_least(6.0), sampling));
    let law = claim.conditional_law().expect("a conditional law");
    assert!(matches!(law.law(), ResultLaw::Draws(_)));
    // A draw set declares no CDF.
    assert!(law.cdf("x4", 4.0).is_err());
    let truth = 3.0 + 0.4 * 2.523_132_52;
    let mean = law.empirical_mean("x4", 0.95, &ctx()).unwrap();
    assert!(
        (mean.estimate() - truth).abs() <= 5.0 * mean.standard_error(),
        "{} vs {truth} (se {})",
        mean.estimate(),
        mean.standard_error()
    );
}

#[test]
fn the_claim_is_a_replayable_artifact_and_the_law_identity_ignores_the_draw_count() {
    let a = claim(&request(at_least(6.0), Some(AggregateSampling { draws: 500, seed: 1 })));
    let b = claim(&request(at_least(6.0), Some(AggregateSampling { draws: 800, seed: 2 })));
    assert_ne!(a.identity(), b.identity());
    assert_eq!(a.conditional_law().unwrap().identity(), b.conditional_law().unwrap().identity());
    let c = claim(&request(at_least(7.0), Some(AggregateSampling { draws: 500, seed: 1 })));
    assert_ne!(a.conditional_law().unwrap().identity(), c.conditional_law().unwrap().identity());

    let bytes = a.export().unwrap();
    let consumed = consume_observation_query_artifact(&bytes, Some(a.identity()), &ctx()).unwrap();
    assert_eq!(&consumed.result, a.result());
    let reopened = ObservationClaim::from_artifact(&bytes, None, &ctx()).unwrap();
    assert_eq!(reopened.conditional_law(), a.conditional_law());
    assert!(matches!(a.query(), ObservationQueryWire::GaussianAggregateOutcome { .. }));
    assert!(matches!(a.result(), ObservationResultWire::ConditionalLaw { .. }));
}

#[test]
fn value_only_evidence_matches_the_single_variable_route() {
    // x1 = 1 through the aggregate route and through the single-outcome route agree.
    let prepared = model();
    let via_aggregate = prepared
        .observe_aggregates(
            &AggregateObservationRequest {
                outcome: "y".into(),
                interventions: Vec::new(),
                observed: vec![("x1".into(), 1.0)],
                aggregates: Vec::new(),
                sampling: None,
            },
            &ctx(),
        )
        .unwrap();
    let direct = prepared.observe_continuous("y", &[], &[("x1".into(), 1.0)], &ctx()).unwrap();
    let (m1, v1, _) = via_aggregate.gaussian_conditional().unwrap();
    let (m2, v2, _) = direct.gaussian_conditional().unwrap();
    assert!((m1 - m2).abs() < 1e-9 && (v1 - v2).abs() < 1e-9);
    // E[y | x1 = 1] = 1.5 + 0.5 = 2.0 and Var = 2.25 - 0.25 = 2.0.
    assert!((m1 - 2.0).abs() < 1e-9 && (v1 - 2.0).abs() < 1e-9);
}

#[test]
fn refusals_are_typed() {
    let prepared = model();
    // Interval evidence needs draws.
    assert!(prepared.observe_aggregates(&request(at_least(6.0), None), &ctx()).is_err());
    // An empty interval.
    let empty = AggregateEvidence::Interval { aggregate: sum(), lower: 5.0, upper: 5.0 };
    assert!(prepared.observe_aggregates(&request(empty, None), &ctx()).is_err());
    // An unknown variable.
    let unknown = AggregateEvidence::Value {
        aggregate: ContinuousAggregate::sum("Q", &["nope"]),
        value: 1.0,
        noise_variance: None,
    };
    assert!(prepared.observe_aggregates(&request(unknown, None), &ctx()).is_err());
    // Cancellation is not a verdict.
    let cancelled = ctx();
    cancelled.cancellation.cancel();
    assert!(prepared.observe_aggregates(&request(exact(10.0), None), &cancelled).is_err());
}
