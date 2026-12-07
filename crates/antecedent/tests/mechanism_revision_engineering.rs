//! The mechanism revision lifecycle end to end: a shared linear-Gaussian mechanism, a
//! contextual specialization fitted on separate evidence, the classification of each revision,
//! a stacked composition on held-out validation rows, a decision over the stacked structures,
//! partial pooling, and the standing of dependent claims after a ledger withdrawal and a
//! supersession.
//!
//! The model: `X ~ N(0, 1)` and `Y = b X + N(0, 1)`; the alternatives differ in the sign of `b`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::mechanism_revision::{
    ConsumedRevisionPayload, StackedQueryWire, consume_mechanism_revision_artifact,
};
use antecedent::{
    DependenceInput, EvidenceLedgerSession, MechanismCompositionRequest, MechanismInput,
    MechanismPoolingRequest, MechanismRefit, MechanismRevisionSession, MechanismSource,
    PoolingMemberSpec, RevisionOptions, RevisionVerification, SourceRevision, StackCandidate,
    StackValidation, StackingConfig, StudyBuilder,
};
use antecedent_contract::evidence_ledger::{
    ObservationId, SourceDeclaration, SourceId, SourceKind,
};
use antecedent_contract::mechanism_revision::{
    EvidenceMembership, EvidenceRole, RevisionClass, RevisionContext,
};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
};
use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_design::decision_structural::{AtomEvidence, StructuralVerdict};
use antecedent_design::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;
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

fn slope() -> MeanContrast {
    MeanContrast {
        outcome: "Y".into(),
        arms: vec![
            ContrastArm { weight: 1.0, interventions: vec![("X".into(), 1.0)] },
            ContrastArm { weight: -1.0, interventions: vec![("X".into(), 0.0)] },
        ],
    }
}

fn at_one() -> MeanContrast {
    MeanContrast {
        outcome: "Y".into(),
        arms: vec![ContrastArm { weight: 1.0, interventions: vec![("X".into(), 1.0)] }],
    }
}

struct Fixture {
    fit_x: SourceId,
    ledger: EvidenceLedgerSession,
    fit0: SourceId,
    fit1: SourceId,
    valid: SourceId,
    overlap_valid: SourceId,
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
    let fit_x = add(&mut ledger, "rows the root mechanism was fitted on", 400..500);
    let overlap_valid = add(&mut ledger, "rows overlapping the held-out rows", 250..350);
    let overlap_fit = add(&mut ledger, "rows overlapping both fits", 50..150);
    Fixture { ledger, fit_x, fit0, fit1, valid, overlap_valid, overlap_fit }
}

/// `X ~ N(0, 1)`, `Y = slope * X + N(0, 1)` in population `pop`.
fn model(
    slope: f64,
    x_evidence: SourceId,
    evidence: SourceId,
    artifact: &str,
) -> Vec<MechanismInput> {
    vec![
        linear("X", "pop", 0.0, 1.0, &[], "fit:X", x_evidence, None),
        linear("Y", "pop", 0.0, 1.0, &[("X", slope)], artifact, evidence, None),
    ]
}

fn prepared(
    slope: f64,
    x_evidence: SourceId,
    evidence: SourceId,
) -> antecedent::PreparedMechanismComposition {
    StudyBuilder::mechanism_composition(
        request(model(slope, x_evidence, evidence, "fit:Y"), "pop"),
        &ctx(),
    )
    .unwrap()
}

fn details(refusal: &antecedent::MechanismCompositionRefusal) -> Vec<&str> {
    refusal.details()
}

#[test]
fn a_refit_keeps_the_derivation_and_a_change_of_population_requires_reidentification() {
    let fx = fixture();
    let composition = prepared(1.0, fx.fit_x, fx.fit0);
    let refit = MechanismRefit {
        variable_id: "Y".into(),
        source: MechanismSource::FittedLinear {
            intercept: 0.2,
            sigma: 1.0,
            coefficients: vec![("X".into(), 1.5)],
        },
        artifact_id: "fit:Y:2".into(),
        evidence_id: fx.fit1.to_hex(),
        uncertainty: None,
    };
    let direct = composition.refresh_mechanisms(vec![refit.clone()], None, &ctx()).unwrap();
    let mut session = MechanismRevisionSession::introduce(composition).unwrap();
    assert_eq!(session.lineage().len(), 2);

    // A statistical refit: the same coordinates, new numbers on new evidence.
    let report = session
        .refit(vec![refit], None, &RevisionOptions::default(), &ctx())
        .expect("a refit under the same coordinates");
    let outcome = &report.outcomes()[0];
    assert!(outcome.classification.is_statistical_realization_only());
    assert!(report.derivation_reusable());
    assert!(report.is_settled());
    // The numbers are those of the existing refresh path.
    near(
        session.composition().unwrap().mean_contrast(&slope()).unwrap(),
        direct.mean_contrast(&slope()).unwrap(),
    );
    near(session.composition().unwrap().mean_contrast(&slope()).unwrap(), 1.5);
    assert_eq!(session.lineage().len(), 3);

    // Another population: the derivation is not reused, and asking to reuse it is refused
    // with the obligation named; the session is unchanged by the refusal.
    let pop_b =
        RevisionContext { population_id: "pop_b".into(), regime_id: "observational".into() };
    let specialized = linear("Y", "pop_b", 0.0, 1.0, &[("X", 0.5)], "fit:Y:pop_b", fx.fit1, None);
    let before = session.lineage().identity();
    let strict = RevisionOptions { require_derivation_reuse: true, ..RevisionOptions::default() };
    let refusal = session
        .specialize("Y", pop_b.clone(), specialized.clone(), &strict)
        .expect_err("reuse across populations is refused");
    assert!(details(&refusal).contains(
        &antecedent_core::reason_details::mechanism_revision::REUSE_MECHANISM_CONTEXT_CHANGED
    ));
    assert_eq!(session.lineage().identity(), before);

    let report = session
        .specialize("Y", pop_b, specialized, &RevisionOptions::default())
        .expect("the specialization is recorded with its open identification");
    let outcome = &report.outcomes()[0];
    assert!(outcome.classification.has(RevisionClass::Population));
    assert!(!outcome.reuse.is_reusable());
    assert!(outcome.unresolved.iter().any(|issue| issue.as_str() == "open_identification"));
    assert!(!report.refusals().is_empty());
}

fn phi(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

fn law(a: f64, b: f64) -> Box<DistributionArtifact> {
    let q = |variable: &str, regime: &str| ScientificQuantity {
        regime_id: regime.into(),
        ..quantity(variable, "target")
    };
    let columns = [q("a", "do(a=1)"), q("b", "do(a=0)")];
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
                shape: [2, 2],
                weights: None,
                supported: None,
                calibration: DistributionCalibration::Exact,
                trust: DistributionTrust::Unverified,
                legacy_posterior: None,
                legacy_bindings: None,
            },
            vec![a, b, a, b],
        )
        .unwrap(),
    )
}

fn contract() -> DecisionContract {
    let action = |id: &str, variable: &str, regime: &str| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![ScientificQuantity {
            regime_id: regime.into(),
            ..quantity(variable, "target")
        }],
        utility: UtilityExpr::Input(0),
    };
    DecisionContract {
        actions: vec![action("A", "a", "do(a=1)"), action("B", "b", "do(a=0)")],
        utility_units: "u".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::BayesOverStructures,
    }
}

#[test]
fn a_stack_on_held_out_rows_weights_the_alternatives_and_decides_over_the_structures() {
    let fx = fixture();
    let mut session =
        MechanismRevisionSession::introduce(prepared(1.0, fx.fit_x, fx.fit0)).unwrap();
    let alternative = linear("Y", "pop", 0.0, 1.0, &[("X", -1.0)], "fit:Y:negative", fx.fit1, None);
    let report = session.add_alternative("Y", alternative, &RevisionOptions::default()).unwrap();
    let alt = report.versions()[0];
    let current = session.version_of("Y").unwrap();
    let positive = session.composition().unwrap().clone();
    let negative = session.composition_with(&[alt], &ctx()).unwrap();
    let candidates = vec![
        StackCandidate { label: "positive".into(), composition: positive, version: Some(current) },
        StackCandidate { label: "negative".into(), composition: negative, version: Some(alt) },
    ];
    // Three held-out units at X = 1: the positive slope explains two (y = 1), the negative one.
    let rows = SampleTable {
        variables: vec!["X".into(), "Y".into()],
        columns: vec![vec![1.0, 1.0, 1.0], vec![1.0, -1.0, 1.0]],
    };
    let memberships = vec![
        EvidenceMembership::new(EvidenceRole::Fit, [fx.fit0, fx.fit1]),
        EvidenceMembership::new(EvidenceRole::Validation, [fx.valid]),
    ];
    let stacked = session
        .stack(
            candidates.clone(),
            StackValidation::Gaussian(rows.clone()),
            memberships.clone(),
            &fx.ledger,
            StackingConfig::new(200, 7),
            &ctx(),
        )
        .expect("independent validation rows stack");

    // Hand-computed optimum: maximize 2 ln(w u + (1-w) v) + ln(w v + (1-w) u) with
    // u = phi(0), v = phi(2): w = (2u - v) / (3 (u - v)).
    let (u, v) = (phi(0.0), phi(2.0));
    let expected = (2.0 * u - v) / (3.0 * (u - v));
    let weights = stacked.weights().weights().to_vec();
    assert!((weights[0] - expected).abs() < 1e-5, "{weights:?} vs {expected}");
    near(weights.iter().sum::<f64>(), 1.0);
    assert!(stacked.weights().bootstrap().is_some());
    near(stacked.mixture_mean_contrast(&at_one()).unwrap(), weights[0] * 1.0 + weights[1] * -1.0);

    // Validation evidence that overlaps the fit is refused before any weight is formed.
    let overlapping = vec![
        EvidenceMembership::new(EvidenceRole::Fit, [fx.overlap_valid]),
        EvidenceMembership::new(EvidenceRole::Validation, [fx.valid]),
    ];
    let refusal = session
        .stack(
            candidates.clone(),
            StackValidation::Gaussian(rows.clone()),
            overlapping,
            &fx.ledger,
            StackingConfig::new(0, 7),
            &ctx(),
        )
        .expect_err("overlap is refused");
    assert!(details(&refusal).contains(
        &antecedent_core::reason_details::mechanism_revision::MEMBERSHIP_VALIDATION_OVERLAPS_FIT
    ));
    let refusal = session
        .stack(
            candidates,
            StackValidation::Gaussian(rows),
            vec![EvidenceMembership::new(EvidenceRole::Fit, [fx.fit0])],
            &fx.ledger,
            StackingConfig::new(0, 7),
            &ctx(),
        )
        .expect_err("no validation evidence is refused");
    assert!(details(&refusal).contains(
        &antecedent_core::reason_details::mechanism_revision::MEMBERSHIP_VALIDATION_MISSING
    ));

    // The weights are the probabilities of the structures of a Bayes decision.
    let result = stacked
        .decide(
            &contract(),
            vec![AtomEvidence::Evaluated(law(5.0, 3.0)), AtomEvidence::Evaluated(law(1.0, 4.0))],
        )
        .unwrap();
    let w = weights[0];
    near(result.actions[0].weighted_value.unwrap(), 5.0 * w + 1.0 * (1.0 - w));
    near(result.actions[1].weighted_value.unwrap(), 3.0 * w + 4.0 * (1.0 - w));
    assert!(
        matches!(&result.verdict, StructuralVerdict::BayesChoice { action, .. } if action == "A")
    );

    // The stack seals into an artifact that replays to the same weights.
    let export = stacked
        .export(
            StackedQueryWire::MixtureMeanContrast {
                outcome: "Y".into(),
                arms: vec![(1.0, vec![("X".into(), 1.0)])],
            },
            &ctx(),
        )
        .unwrap();
    let consumed = consume_mechanism_revision_artifact(
        &export.bytes,
        Some(&export.premises_digest),
        Some(&fx.ledger),
        &ctx(),
    )
    .unwrap();
    let ConsumedRevisionPayload::Stacked { weights: replayed, .. } = consumed.payload else {
        panic!("a stacked payload");
    };
    assert_eq!(
        replayed.iter().map(|w| w.to_bits()).collect::<Vec<_>>(),
        weights.iter().map(|w| w.to_bits()).collect::<Vec<_>>()
    );
}

fn with_uncertainty(
    slope: f64,
    intercept: f64,
    variance: f64,
    population: &str,
    artifact: &str,
    evidence: SourceId,
) -> MechanismInput {
    linear(
        "Y",
        population,
        intercept,
        1.0,
        &[("X", slope)],
        artifact,
        evidence,
        Some(diagonal(&[
            (ParameterTerm::Intercept, variance),
            (ParameterTerm::Coefficient("X".into()), variance),
        ])),
    )
}

#[test]
fn partial_pooling_shrinks_a_specialization_and_composes_again() {
    let fx = fixture();
    let parent_input = with_uncertainty(0.5, 0.2, 0.01, "pop", "fit:Y", fx.fit0);
    let mut mechanisms = vec![linear("X", "pop", 0.0, 1.0, &[], "fit:X", fx.fit_x, None)];
    mechanisms.push(parent_input);
    let composition =
        StudyBuilder::mechanism_composition(request(mechanisms, "pop"), &ctx()).unwrap();
    let mut session = MechanismRevisionSession::introduce(composition).unwrap();
    let parent = session.version_of("Y").unwrap();
    let pop_b =
        RevisionContext { population_id: "pop_b".into(), regime_id: "observational".into() };
    let child_input = with_uncertainty(0.9, 0.6, 0.04, "pop_b", "fit:Y:pop_b", fx.fit1);
    let child = session
        .specialize("Y", pop_b, child_input, &RevisionOptions::default())
        .unwrap()
        .versions()[0];

    let member = |version, evidence| PoolingMemberSpec {
        version,
        evidence: vec![evidence],
        row_counts: Vec::new(),
        log_sigma_standard_error: None,
    };
    let pooling = |assumption: Option<&str>, child_evidence| MechanismPoolingRequest {
        parent: member(parent, fx.fit0),
        children: vec![member(child, child_evidence)],
        exchangeability: Exchangeability::ParentAndChildren,
        assumption_id: assumption.map(str::to_owned),
        tau: TauTreatment::Fixed(0.04),
        continuity: ContinuityHandling::Refuse,
    };

    // No declared exchangeability, and overlapping evidence, are each refused.
    let refusal = session
        .pool(&pooling(None, fx.fit1), &fx.ledger, &ctx())
        .expect_err("undeclared exchangeability");
    assert!(details(&refusal).contains(
        &antecedent_core::reason_details::mechanism_revision::POOLING_EXCHANGEABILITY_UNDECLARED
    ));
    let refusal = session
        .pool(&pooling(Some("regions_are_exchangeable"), fx.overlap_fit), &fx.ledger, &ctx())
        .expect_err("overlapping evidence");
    assert!(details(&refusal).contains(
        &antecedent_core::reason_details::mechanism_revision::POOLING_EVIDENCE_DOUBLE_COUNTED
    ));

    let pooled = session
        .pool(&pooling(Some("regions_are_exchangeable"), fx.fit1), &fx.ledger, &ctx())
        .unwrap();
    // Hand computation for the coefficient: estimates (0.5, 0.9), variances (0.01, 0.04),
    // tau^2 = 0.04, so own weights (0.8, 0.5) and a precision-weighted common mean.
    let mu = (20.0 * 0.5 + 12.5 * 0.9) / 32.5;
    let expected_parent = 0.8 * 0.5 + 0.2 * mu;
    let expected_child = 0.5 * 0.9 + 0.5 * mu;
    let MechanismForm::LinearGaussian { coefficients, intercept, .. } =
        pooled.pooled().parent().form()
    else {
        panic!("a linear-Gaussian mechanism");
    };
    near(coefficients[0].1, expected_parent);
    let mu0 = (20.0 * 0.2 + 12.5 * 0.6) / 32.5;
    near(*intercept, 0.8 * 0.2 + 0.2 * mu0);
    let MechanismForm::LinearGaussian { coefficients, .. } = pooled.pooled().children()[0].form()
    else {
        panic!("a linear-Gaussian mechanism");
    };
    near(coefficients[0].1, expected_child);

    // The pooled parent is the numbers of a mechanism of a new composition.
    let recomposed = StudyBuilder::mechanism_composition(
        request(
            vec![linear("X", "pop", 0.0, 1.0, &[], "fit:X", fx.fit_x, None), pooled.parent_input()],
            "pop",
        ),
        &ctx(),
    )
    .unwrap();
    near(recomposed.mean_contrast(&slope()).unwrap(), expected_parent);

    let export = pooled.export(&ctx()).unwrap();
    let consumed = consume_mechanism_revision_artifact(
        &export.bytes,
        Some(&export.premises_digest),
        Some(&fx.ledger),
        &ctx(),
    )
    .unwrap();
    assert!(matches!(consumed.payload, ConsumedRevisionPayload::Pooling { .. }));
}

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

#[test]
fn a_withdrawn_source_withdraws_dependent_claims_and_a_supersession_asks_for_recomputation() {
    let fx = fixture();
    let mut session =
        MechanismRevisionSession::introduce(prepared(1.0, fx.fit_x, fx.fit0)).unwrap();
    let version = session.version_of("Y").unwrap();
    let claims = |session: &MechanismRevisionSession| {
        vec![
            session.model_conditional_claim("effect", digest(1), digest(2), vec![version]),
            session.graph_identified_claim("graph_effect", digest(3), digest(4)),
        ]
    };
    let previous = session.scene(claims(&session));

    // Nothing changed: both claims stand.
    let same =
        RevisionVerification::verify(&previous, &session.scene(claims(&session)), &fx.ledger)
            .unwrap();
    assert_eq!(same.classify("effect").unwrap().class.as_str(), "still_valid");
    assert_eq!(same.classify("graph_effect").unwrap().class.as_str(), "still_valid");

    // The evidence the mechanism was fitted on is withdrawn from the ledger.
    let mut withdrawn_ledger = fx.ledger.clone();
    withdrawn_ledger
        .revise_source(SourceRevision::Withdraw { target: fx.fit0, reason: "retracted".into() })
        .unwrap();
    let after = session.revalidate(&previous, claims(&session), &withdrawn_ledger).unwrap();
    assert_eq!(after.classify("effect").unwrap().class.as_str(), "withdrawn");
    assert_eq!(after.classify("graph_effect").unwrap().class.as_str(), "still_valid");
    assert!(after.require_valid("effect").is_err_and(|r| {
        details(&r).contains(&antecedent_core::reason_details::mechanism_revision::CLAIM_NOT_VALID)
    }));
    after.require_valid("graph_effect").unwrap();

    // A refit supersedes the version the claim rests on: it must be recomputed.
    let refit = MechanismRefit {
        variable_id: "Y".into(),
        source: MechanismSource::FittedLinear {
            intercept: 0.0,
            sigma: 1.0,
            coefficients: vec![("X".into(), 2.0)],
        },
        artifact_id: "fit:Y:2".into(),
        evidence_id: fx.fit1.to_hex(),
        uncertainty: None,
    };
    session.refit(vec![refit], None, &RevisionOptions::default(), &ctx()).unwrap();
    let after = session.revalidate(&previous, claims(&session), &fx.ledger).unwrap();
    assert_eq!(after.classify("effect").unwrap().class.as_str(), "recompute");
    assert_eq!(after.classify("graph_effect").unwrap().class.as_str(), "still_valid");

    // Retiring the version withdraws what rests on it.
    let current = session.version_of("Y").unwrap();
    session.retire(current, &RevisionOptions::default()).unwrap();
    assert!(session.composition().is_err());
}

#[test]
fn only_a_model_conditional_identity_carries_the_lineage() {
    let fx = fixture();
    let plain = prepared(1.0, fx.fit_x, fx.fit0);
    // No lineage: the identity is the plan identity, byte for byte.
    assert_eq!(plain.bound_identity_hex(), plain.plan_identity_hex());

    let mut session = MechanismRevisionSession::introduce(plain.clone()).unwrap();
    let first = session.composition().unwrap().bound_identity_hex();
    assert_ne!(first, plain.plan_identity_hex());
    // A refit moves the lineage and the bound identity; it also names a new artifact and new
    // evidence, which the plan identity covers, so the plan identity moves with it.
    let refit = MechanismRefit {
        variable_id: "Y".into(),
        source: MechanismSource::FittedLinear {
            intercept: 0.0,
            sigma: 1.0,
            coefficients: vec![("X".into(), 1.0)],
        },
        artifact_id: "fit:Y:again".into(),
        evidence_id: fx.fit1.to_hex(),
        uncertainty: None,
    };
    session.refit(vec![refit], None, &RevisionOptions::default(), &ctx()).unwrap();
    let second = session.composition().unwrap();
    assert_ne!(second.bound_identity_hex(), first);
    assert_ne!(second.plan_identity_hex(), plain.plan_identity_hex());
    assert_ne!(second.bound_identity_hex(), second.plan_identity_hex());
}
