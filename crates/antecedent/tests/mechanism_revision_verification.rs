//! Hand-computed oracles for the mechanism revision lifecycle: the stacking weights of two
//! linear-Gaussian alternatives on held-out rows, and the hierarchical partial pooling of a
//! mechanism's coefficients, each against closed forms, with the refusals that guard them.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::{
    DependenceInput, EvidenceLedgerSession, MechanismCompositionRequest, MechanismInput,
    MechanismPoolingRequest, MechanismRevisionSession, MechanismSource, PoolingMemberSpec,
    RevisionOptions, StackCandidate, StackValidation, StackingConfig, StudyBuilder,
};
use antecedent_contract::evidence_ledger::{
    ObservationId, SourceDeclaration, SourceId, SourceKind,
};
use antecedent_contract::mechanism_revision::{EvidenceMembership, EvidenceRole, RevisionContext};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_model::compose::pooling::{ContinuityHandling, Exchangeability, TauTreatment};
use antecedent_model::compose::{
    ContrastArm, Domain, MeanContrast, MechanismForm, MechanismUncertainty, ParameterTerm,
    SampleTable, UncertaintyMeaning,
};

const TOL: f64 = 1e-9;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

fn near(a: f64, b: f64) {
    assert!((a - b).abs() <= TOL, "{a} vs {b}");
}

fn quantity(variable: &str, population: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: if variable == "X" { QuantityRole::Treatment } else { QuantityRole::Outcome },
        units: "u".into(),
        population_id: population.into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn diagonal(parameters: &[(ParameterTerm, f64)]) -> MechanismUncertainty {
    let k = parameters.len();
    let mut covariance = vec![0.0; k * k];
    for (i, (_, variance)) in parameters.iter().enumerate() {
        covariance[i * k + i] = *variance;
    }
    MechanismUncertainty {
        meaning: UncertaintyMeaning::SamplingDistribution,
        parameters: parameters.iter().map(|(term, _)| term.clone()).collect(),
        covariance,
    }
}

/// A fitted linear-Gaussian mechanism.
fn linear(
    variable: &str,
    population: &str,
    intercept: f64,
    sigma: f64,
    parents: &[(&str, f64)],
    artifact: &str,
    evidence: SourceId,
    uncertainty: Option<MechanismUncertainty>,
) -> MechanismInput {
    MechanismInput {
        declaration: MechanismDeclaration {
            output: quantity(variable, population),
            parents: parents.iter().map(|(p, _)| quantity(p, population)).collect(),
            conditioning_variable_ids: parents.iter().map(|(p, _)| (*p).to_owned()).collect(),
            origin: MechanismOriginKind::Fitted,
            artifact_id: artifact.into(),
            evidence_id: evidence.to_hex(),
            latent_causes: Vec::new(),
        },
        source: MechanismSource::FittedLinear {
            intercept,
            sigma,
            coefficients: parents.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
        },
        output_support: Domain::Real,
        parent_domains: parents.iter().map(|(p, _)| ((*p).to_owned(), Domain::Real)).collect(),
        uncertainty,
        latent_loadings: Vec::new(),
    }
}

fn request(mechanisms: Vec<MechanismInput>, population: &str) -> MechanismCompositionRequest {
    let mut edges = Vec::new();
    for mechanism in &mechanisms {
        for parent in &mechanism.declaration.parents {
            edges.push((
                parent.variable_id.clone(),
                mechanism.declaration.output.variable_id.clone(),
            ));
        }
    }
    MechanismCompositionRequest {
        target_population_id: population.into(),
        target_regime_id: "observational".into(),
        mechanisms,
        edges,
        admissions: Vec::new(),
        dependence: DependenceInput::IndependentByDesign {
            justification: "estimated from disjoint evidence".into(),
        },
        admit_declared_mechanisms: false,
    }
}

fn at_one() -> MeanContrast {
    MeanContrast {
        outcome: "Y".into(),
        arms: vec![ContrastArm { weight: 1.0, interventions: vec![("X".into(), 1.0)] }],
    }
}

struct Fixture {
    ledger: EvidenceLedgerSession,
    fit0: SourceId,
    fit1: SourceId,
    valid: SourceId,
    overlap_fit: SourceId,
}

fn add(ledger: &mut EvidenceLedgerSession, label: &str, rows: std::ops::Range<u64>) -> SourceId {
    ledger
        .add_source(
            SourceDeclaration::new(label, SourceKind::ObservationSet)
                .with_observations(rows.map(|i| ObservationId::from_key("unit", &i.to_le_bytes()))),
        )
        .unwrap()
}

fn fixture() -> Fixture {
    let mut ledger = StudyBuilder::evidence_ledger();
    let fit0 = add(&mut ledger, "fit rows", 0..100);
    let fit1 = add(&mut ledger, "second population rows", 100..200);
    let valid = add(&mut ledger, "held-out rows", 200..300);
    let overlap_fit = add(&mut ledger, "rows overlapping both fits", 50..150);
    Fixture { ledger, fit0, fit1, valid, overlap_fit }
}

/// `X ~ N(0, 1)`, `Y = slope * X + N(0, 1)` in population `pop`.
fn model(slope: f64, evidence: SourceId, artifact: &str) -> Vec<MechanismInput> {
    vec![
        linear("X", "pop", 0.0, 1.0, &[], "fit:X", evidence, None),
        linear("Y", "pop", 0.0, 1.0, &[("X", slope)], artifact, evidence, None),
    ]
}

fn prepared(slope: f64, evidence: SourceId) -> antecedent::PreparedMechanismComposition {
    StudyBuilder::mechanism_composition(request(model(slope, evidence, "fit:Y"), "pop"), &ctx())
        .unwrap()
}

fn details(refusal: &antecedent::MechanismCompositionRefusal) -> Vec<&str> {
    refusal.details()
}

fn phi(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

fn stack_two(
    fx: &Fixture,
    ys: Vec<f64>,
    validation: SourceId,
) -> Result<antecedent::StackedMechanismComposition, antecedent::MechanismCompositionRefusal> {
    let mut session = MechanismRevisionSession::introduce(prepared(1.0, fx.fit0)).unwrap();
    let alternative = linear("Y", "pop", 0.0, 1.0, &[("X", -1.0)], "fit:Y:negative", fx.fit1, None);
    let alt =
        session.add_alternative("Y", alternative, &RevisionOptions::default()).unwrap().versions()
            [0];
    let current = session.version_of("Y").unwrap();
    let positive = session.composition().unwrap().clone();
    let negative = session.composition_with(&[alt], &ctx()).unwrap();
    let n = ys.len();
    session.stack(
        vec![
            StackCandidate {
                label: "positive".into(),
                composition: positive,
                version: Some(current),
            },
            StackCandidate { label: "negative".into(), composition: negative, version: Some(alt) },
        ],
        StackValidation::Gaussian(SampleTable {
            variables: vec!["X".into(), "Y".into()],
            columns: vec![vec![1.0; n], ys],
        }),
        vec![
            EvidenceMembership::new(EvidenceRole::Fit, [fx.fit0, fx.fit1]),
            EvidenceMembership::new(EvidenceRole::Validation, [validation]),
        ],
        &fx.ledger,
        StackingConfig::new(100, 3),
        &ctx(),
    )
}

#[test]
fn symmetric_validation_rows_stack_to_equal_weights_and_a_zero_contrast() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_stacked_composition");
    let fx = fixture();
    // Rows (x=1, y=1) and (x=1, y=-1): each alternative explains one row as well as the other
    // explains the other, so the optimum is w = 1/2 and the mixture slope at x = 1 is 0.
    let stacked = stack_two(&fx, vec![1.0, -1.0], fx.valid).unwrap();
    let weights = stacked.weights().weights().to_vec();
    near(weights[0], 0.5);
    near(weights[1], 0.5);
    near(stacked.mixture_mean_contrast(&at_one()).unwrap(), 0.0);
}

#[test]
fn asymmetric_validation_rows_stack_to_the_closed_form_weight() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_stacked_composition");
    let fx = fixture();
    // Rows y = (1, -1, 1) at x = 1: maximizing 2 ln(w u + (1-w) v) + ln(w v + (1-w) u) with
    // u = phi(0), v = phi(2) gives w = (2u - v) / (3 (u - v)).
    let (u, v) = (phi(0.0), phi(2.0));
    let expected = (2.0 * u - v) / (3.0 * (u - v));
    let stacked = stack_two(&fx, vec![1.0, -1.0, 1.0], fx.valid).unwrap();
    let w = stacked.weights().weights()[0];
    assert!((w - expected).abs() < 1e-5, "{w} vs {expected}");
    assert!((stacked.mixture_mean_contrast(&at_one()).unwrap() - (2.0 * w - 1.0)).abs() < 1e-9);
}

#[test]
fn stacking_refuses_validation_that_overlaps_the_fit() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_stacked_composition");
    let fx = fixture();
    let refusal = stack_two(&fx, vec![1.0, -1.0], fx.overlap_fit)
        .err()
        .expect("validation rows inside the fit are refused");
    assert!(details(&refusal).contains(
        &antecedent_core::reason_details::mechanism_revision::MEMBERSHIP_VALIDATION_OVERLAPS_FIT
    ));
}

#[test]
fn a_fixed_tau_pools_the_coefficients_to_the_hand_computed_posterior() {
    antecedent::evidence_unit!("capability", "structural.mechanism_partial_pooling");
    let fx = fixture();
    let unc = |slope, intercept, variance| {
        Some(diagonal(&[
            (ParameterTerm::Intercept, variance),
            (ParameterTerm::Coefficient("X".into()), variance),
        ]))
        .map(|u| (slope, intercept, u))
    };
    let (_, _, parent_u) = unc(0.5, 0.2, 0.01).unwrap();
    let (_, _, child_u) = unc(0.9, 0.6, 0.04).unwrap();
    let composition = StudyBuilder::mechanism_composition(
        request(
            vec![
                linear("X", "pop", 0.0, 1.0, &[], "fit:X", fx.fit0, None),
                linear("Y", "pop", 0.2, 1.0, &[("X", 0.5)], "fit:Y", fx.fit0, Some(parent_u)),
            ],
            "pop",
        ),
        &ctx(),
    )
    .unwrap();
    let mut session = MechanismRevisionSession::introduce(composition).unwrap();
    let parent = session.version_of("Y").unwrap();
    let pop_b =
        RevisionContext { population_id: "pop_b".into(), regime_id: "observational".into() };
    let child = session
        .specialize(
            "Y",
            pop_b,
            linear("Y", "pop_b", 0.6, 1.0, &[("X", 0.9)], "fit:Y:b", fx.fit1, Some(child_u)),
            &RevisionOptions::default(),
        )
        .unwrap()
        .versions()[0];
    let member = |version, evidence| PoolingMemberSpec {
        version,
        evidence: vec![evidence],
        row_counts: Vec::new(),
        log_sigma_standard_error: None,
    };
    let request = |assumption: Option<&str>| MechanismPoolingRequest {
        parent: member(parent, fx.fit0),
        children: vec![member(child, fx.fit1)],
        exchangeability: Exchangeability::ParentAndChildren,
        assumption_id: assumption.map(str::to_owned),
        tau: TauTreatment::Fixed(0.04),
        continuity: ContinuityHandling::Refuse,
    };

    let refusal = session.pool(&request(None), &fx.ledger, &ctx()).err().expect("undeclared");
    assert!(details(&refusal).contains(
        &antecedent_core::reason_details::mechanism_revision::POOLING_EXCHANGEABILITY_UNDECLARED
    ));

    let pooled = session.pool(&request(Some("exchangeable")), &fx.ledger, &ctx()).unwrap();
    // Coefficient: y = (0.5, 0.9), v = (0.01, 0.04), tau^2 = 0.04: B = tau^2 / (tau^2 + v) =
    // (0.8, 0.5); mu = (20 * 0.5 + 12.5 * 0.9) / 32.5; posterior mean B y + (1 - B) mu.
    let mu = (20.0 * 0.5 + 12.5 * 0.9) / 32.5;
    let MechanismForm::LinearGaussian { coefficients, .. } = pooled.pooled().parent().form() else {
        panic!("linear-Gaussian");
    };
    near(coefficients[0].1, 0.8 * 0.5 + 0.2 * mu);
    let MechanismForm::LinearGaussian { coefficients, .. } = pooled.pooled().children()[0].form()
    else {
        panic!("linear-Gaussian");
    };
    near(coefficients[0].1, 0.5 * 0.9 + 0.5 * mu);
}
