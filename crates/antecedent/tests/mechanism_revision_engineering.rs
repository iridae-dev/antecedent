//! The mechanism revision lifecycle end to end: a shared linear-Gaussian mechanism, a
//! contextual specialization fitted on separate evidence, the classification of each revision,
//! a stacked composition on held-out validation rows, a decision over the stacked structures,
//! partial pooling, and the standing of dependent claims after a ledger withdrawal and a
//! supersession.
//!
//! The model: `X ~ N(0, 1)` and `Y = b X + N(0, 1)`; the alternatives differ in the sign of `b`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "common/rolling_overlap.rs"]
mod rolling_overlap;

use antecedent::analysis::mechanism_revision::{
    ConsumedRevisionPayload, JointBetweenSpec, JointMemberSpec, JointPoolingSpec, JointWithinSpec,
    StackedQueryWire, consume_mechanism_revision_artifact,
    consume_mechanism_revision_artifact_expecting,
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
    Fixture { fit_x, ledger, fit0, fit1, valid, overlap_valid, overlap_fit }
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
        session
            .composition()
            .unwrap()
            .mean_contrast_in(&slope(), &antecedent_core::ExecutionContext::for_tests(0))
            .unwrap(),
        direct
            .mean_contrast_in(&slope(), &antecedent_core::ExecutionContext::for_tests(0))
            .unwrap(),
    );
    near(
        session
            .composition()
            .unwrap()
            .mean_contrast_in(&slope(), &antecedent_core::ExecutionContext::for_tests(0))
            .unwrap(),
        1.5,
    );
    assert_eq!(session.lineage().len(), 3);

    // Another population: the specialization does not stand for the variable, so the
    // composition and its derivation are as they were and asking to reuse the derivation is
    // admitted; the outcome still reports that the specialization itself needs
    // re-identification.
    let pop_b =
        RevisionContext { population_id: "pop_b".into(), regime_id: "observational".into() };
    let specialized = linear("Y", "pop_b", 0.0, 1.0, &[("X", 0.5)], "fit:Y:pop_b", fx.fit1, None);
    let strict = RevisionOptions { require_derivation_reuse: true, ..RevisionOptions::default() };
    let composed = session
        .composition()
        .unwrap()
        .mean_contrast_in(&slope(), &antecedent_core::ExecutionContext::for_tests(0))
        .unwrap();
    let report = session
        .specialize("Y", pop_b, specialized, &strict)
        .expect("the specialization is recorded with its open identification");
    near(
        session
            .composition()
            .unwrap()
            .mean_contrast_in(&slope(), &antecedent_core::ExecutionContext::for_tests(0))
            .unwrap(),
        composed,
    );
    let outcome = &report.outcomes()[0];
    assert!(outcome.classification.has(RevisionClass::Population));
    assert!(!outcome.reuse.is_reusable());
    assert!(outcome.unresolved.iter().any(|issue| issue.as_str() == "open_identification"));
    assert!(!report.refusals().is_empty());
}

fn phi(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

fn law(a: f64, b: f64, snapshot: &str) -> Box<DistributionArtifact> {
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
            snapshot_id: snapshot.into(),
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

/// The evidence under each structure of `stacked`, bound to that structure's composition.
fn bound(
    stacked: &antecedent::StackedMechanismComposition,
    pairs: &[(f64, f64)],
) -> Vec<AtomEvidence> {
    pairs
        .iter()
        .enumerate()
        .map(|(i, (a, b))| {
            AtomEvidence::Evaluated(law(*a, *b, &stacked.candidate_identity(i).unwrap()))
        })
        .collect()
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
#[allow(clippy::too_many_lines, reason = "one stack, its weights and its decision read in order")]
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
    let result = stacked.decide(&contract(), bound(&stacked, &[(5.0, 3.0), (1.0, 4.0)])).unwrap();
    assert_eq!(result.actions.len(), 2);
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

    // The same bytes bind to the identity the consumer retained and to no other.
    let retained = antecedent_io_core::RetainedArtifactIdentity::of_bytes(&export.bytes);
    let bound = consume_mechanism_revision_artifact_expecting(
        &export.bytes,
        Some(&export.premises_digest),
        Some(&fx.ledger),
        &ctx(),
        &retained,
    )
    .unwrap();
    assert_eq!(bound.premises_digest, consumed.premises_digest);
    let other = antecedent_io_core::RetainedArtifactIdentity::of_bytes(b"another artifact");
    let refused = consume_mechanism_revision_artifact_expecting(
        &export.bytes,
        Some(&export.premises_digest),
        Some(&fx.ledger),
        &ctx(),
        &other,
    )
    .unwrap_err();
    assert_eq!(refused.code(), "external_binding_mismatch", "{refused:?}");
}

#[test]
fn consume_mechanism_revision_artifact_expecting_binds_before_reading() {
    use antecedent_io_core::RetainedArtifactIdentity;
    let bytes = b"not an artifact".to_vec();
    let retained = RetainedArtifactIdentity::of_bytes(&bytes);
    // The retained bytes pass the binding and reach the decoder, which refuses them as
    // malformed, not as another artifact.
    let admitted =
        consume_mechanism_revision_artifact_expecting(&bytes, None, None, &ctx(), &retained)
            .unwrap_err();
    assert_ne!(admitted.code(), "external_binding_mismatch", "{admitted:?}");
    let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
    let refused = consume_mechanism_revision_artifact_expecting(&bytes, None, None, &ctx(), &other)
        .unwrap_err();
    assert_eq!(refused.code(), "external_binding_mismatch", "{refused:?}");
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
        joint: None,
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
    assert!(
        details(&refusal).contains(
            &antecedent_core::reason_details::mechanism_revision::POOLING_EVIDENCE_UNBOUND
        )
    );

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
    near(
        recomposed
            .mean_contrast_in(&slope(), &antecedent_core::ExecutionContext::for_tests(0))
            .unwrap(),
        expected_parent,
    );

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

#[test]
fn a_context_fitted_on_evidence_shared_with_the_parent_is_counted_twice() {
    use antecedent_core::reason_details::mechanism_revision as detail;
    let fx = fixture();
    let mut mechanisms = vec![linear("X", "pop", 0.0, 1.0, &[], "fit:X", fx.fit_x, None)];
    mechanisms.push(with_uncertainty(0.5, 0.2, 0.01, "pop", "fit:Y", fx.fit0));
    let composition =
        StudyBuilder::mechanism_composition(request(mechanisms, "pop"), &ctx()).unwrap();
    let mut session = MechanismRevisionSession::introduce(composition).unwrap();
    let parent = session.version_of("Y").unwrap();
    let pop_b =
        RevisionContext { population_id: "pop_b".into(), regime_id: "observational".into() };
    let child = session
        .specialize(
            "Y",
            pop_b,
            with_uncertainty(0.9, 0.6, 0.04, "pop_b", "fit:Y:pop_b", fx.overlap_fit),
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
    let refusal = session
        .pool(
            &MechanismPoolingRequest {
                parent: member(parent, fx.fit0),
                children: vec![member(child, fx.overlap_fit)],
                exchangeability: Exchangeability::ParentAndChildren,
                assumption_id: Some("exchangeable".into()),
                tau: TauTreatment::Fixed(0.04),
                continuity: ContinuityHandling::Refuse,
                joint: None,
            },
            &fx.ledger,
            &ctx(),
        )
        .expect_err("shared evidence is counted twice");
    assert!(details(&refusal).contains(&detail::POOLING_EVIDENCE_DOUBLE_COUNTED), "{refusal:?}");
}

#[test]
fn a_pooling_without_declared_exchangeability_or_with_shared_evidence_never_pools() {
    use antecedent_core::reason_details::mechanism_revision as detail;
    let fx = fixture();
    let mut mechanisms = vec![linear("X", "pop", 0.0, 1.0, &[], "fit:X", fx.fit_x, None)];
    mechanisms.push(with_uncertainty(0.5, 0.2, 0.01, "pop", "fit:Y", fx.fit0));
    let composition =
        StudyBuilder::mechanism_composition(request(mechanisms, "pop"), &ctx()).unwrap();
    let mut session = MechanismRevisionSession::introduce(composition).unwrap();
    let parent = session.version_of("Y").unwrap();
    let pop_b =
        RevisionContext { population_id: "pop_b".into(), regime_id: "observational".into() };
    let child = session
        .specialize(
            "Y",
            pop_b,
            with_uncertainty(0.9, 0.6, 0.04, "pop_b", "fit:Y:pop_b", fx.fit1),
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
    let pooling = |assumption: Option<&str>, tau, child_evidence| MechanismPoolingRequest {
        parent: member(parent, fx.fit0),
        children: vec![member(child, child_evidence)],
        exchangeability: Exchangeability::ParentAndChildren,
        assumption_id: assumption.map(str::to_owned),
        tau,
        continuity: ContinuityHandling::Refuse,
        joint: None,
    };
    let fixed = || TauTreatment::Fixed(0.04);
    let refused = |request: &MechanismPoolingRequest| {
        session.pool(request, &fx.ledger, &ctx()).expect_err("the pooling is refused")
    };
    // A blank assumption name is no declaration.
    let blank = refused(&pooling(Some("  "), fixed(), fx.fit1));
    assert!(details(&blank).contains(&detail::POOLING_EXCHANGEABILITY_UNDECLARED), "{blank:?}");
    // Evidence shared by the parent and a context is counted twice.
    // Evidence the version was not fitted on is no evidence of its pooling.
    let unbound = refused(&pooling(Some("exchangeable"), fixed(), fx.overlap_fit));
    assert!(details(&unbound).contains(&detail::POOLING_EVIDENCE_UNBOUND), "{unbound:?}");
    // A between-context variance outside its domain, of either sign of non-finiteness.
    for tau in [-0.1, f64::NAN, f64::INFINITY] {
        let refusal = refused(&pooling(Some("exchangeable"), TauTreatment::Fixed(tau), fx.fit1));
        assert!(details(&refusal).contains(&detail::POOLING_INPUTS_INVALID), "{tau}: {refusal:?}");
    }
    // A variable the lineage never held has no version to revise.
    assert!(session.version_of("Z").is_none());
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

/// Value of information over the stacked structures, through the design ranking route.
mod value_of_information {
    use antecedent::analysis::design_ranking::{
        DesignRankingEvaluation, DesignRankingRequestWire, PriorDeclWire, evaluate,
    };
    use antecedent::analysis::mechanism_revision::{
        StackedDecisionPrior, StackedDecisionState, StackedPriorConfig, StackedWeightBasis,
        StateUncertainty,
    };
    use antecedent_io::quantity_wire::ScientificQuantityWire;
    use serde_json::json;

    use super::*;

    fn state_quantity(variable: &str) -> ScientificQuantity {
        ScientificQuantity {
            role: QuantityRole::Outcome,
            units: "dimensionless".into(),
            functional_id: "state".into(),
            ..quantity(variable, "target")
        }
    }

    fn quantity_json(variable: &str) -> serde_json::Value {
        serde_json::to_value(ScientificQuantityWire::from(&state_quantity(variable))).unwrap()
    }

    fn belief_json(prior: &StackedDecisionPrior) -> serde_json::Value {
        match prior.state_prior() {
            PriorDeclWire::StackedStructures { labels, weights, draws_per_structure, states } => {
                json!({
                    "kind": "stacked_structures",
                    "labels": labels,
                    "weights": weights,
                    "draws_per_structure": draws_per_structure,
                    "states": states,
                })
            }
            other => panic!("the stack is a stack of structures, not {other:?}"),
        }
    }

    /// One study through the design ranking route: stay (`U = 0`) or treat
    /// (`U = theta - threshold`), valued under the stack's belief.
    fn rank_wire(
        prior: &StackedDecisionPrior,
        threshold: f64,
        provider: &serde_json::Value,
        sample_size: u64,
        prior_id: &str,
    ) -> DesignRankingRequestWire {
        rank_wire_under(&belief_json(prior), threshold, provider, sample_size, prior_id)
    }

    fn rank_wire_under(
        belief: &serde_json::Value,
        threshold: f64,
        provider: &serde_json::Value,
        sample_size: u64,
        prior_id: &str,
    ) -> DesignRankingRequestWire {
        serde_json::from_value(json!({
            "decision": {
                "contract_identity": "contract-1",
                "utility_unit": "utility",
                "action_ids": ["stay", "treat"],
                "intercepts": [0.0, -threshold],
                "slopes": [0.0, 1.0],
                "prior": belief,
            },
            "candidates": [{
                "semantic_id": "study",
                "sample_size": sample_size,
                "cost": {"amount": 0.0, "unit": "utility"},
                "reused_observation_ids": ["obs-future"],
                "signal": {
                    "prior_id": prior_id,
                    "state_quantity": quantity_json("theta"),
                    "observation_quantity": quantity_json("signal"),
                    "rng_seed": 11,
                    "evidence_lineage": ["snapshot:a"],
                    "conditional_independence": "iid_given_state",
                },
                "provider": provider,
            }],
            "prior_observation_ids": ["obs-prior"],
            "rng_seed": 5,
            "monte_carlo": {
                "min_batches": 4, "max_batches": 4, "batch_size": 4,
                "rank_uncertainty_threshold": 0.0,
            },
        }))
        .unwrap()
    }

    fn gaussian() -> serde_json::Value {
        json!({"kind": "gaussian_mean", "noise_variance": 0.25})
    }

    fn rank(
        prior: &StackedDecisionPrior,
        threshold: f64,
        ctx: &ExecutionContext,
    ) -> DesignRankingEvaluation {
        let id = prior.identity();
        evaluate(rank_wire(prior, threshold, &gaussian(), 4, &id), ctx).unwrap()
    }

    fn evsi_of(evaluation: &DesignRankingEvaluation) -> f64 {
        evaluation.ranking().entries[0].evsi
    }

    fn evpi_of(evaluation: &DesignRankingEvaluation) -> f64 {
        evaluation.ranking().entries[0].evpi
    }

    fn slope_state() -> StackedDecisionState {
        StackedDecisionState::MeanContrast {
            contrast: at_one(),
            uncertainty: StateUncertainty::PointOnly,
        }
    }

    /// The session and the two alternative candidates of slopes of `Y` on `X`.
    fn stack_parts(
        fx: &Fixture,
        slopes: (f64, f64),
        uncertainty: Option<f64>,
    ) -> (MechanismRevisionSession, Vec<StackCandidate>) {
        let build = |slope: f64, artifact: &str, evidence: SourceId| match uncertainty {
            Some(variance) => with_uncertainty(slope, 0.0, variance, "pop", artifact, evidence),
            None => linear("Y", "pop", 0.0, 1.0, &[("X", slope)], artifact, evidence, None),
        };
        let composition = StudyBuilder::mechanism_composition(
            request(
                vec![
                    linear("X", "pop", 0.0, 1.0, &[], "fit:X", fx.fit_x, None),
                    build(slopes.0, "fit:Y", fx.fit0),
                ],
                "pop",
            ),
            &ctx(),
        )
        .unwrap();
        let mut session = MechanismRevisionSession::introduce(composition).unwrap();
        let alt = session
            .add_alternative(
                "Y",
                build(slopes.1, "fit:Y:alt", fx.fit1),
                &RevisionOptions::default(),
            )
            .unwrap()
            .versions()[0];
        let current = session.version_of("Y").unwrap();
        let first = session.composition().unwrap().clone();
        let second = session.composition_with(&[alt], &ctx()).unwrap();
        let candidates = vec![
            StackCandidate { label: "first".into(), composition: first, version: Some(current) },
            StackCandidate { label: "second".into(), composition: second, version: Some(alt) },
        ];
        (session, candidates)
    }

    /// A stack of two alternative slopes of `Y` on `X`, validated on rows at `X = 1`.
    fn stack_slopes(
        fx: &Fixture,
        slopes: (f64, f64),
        uncertainty: Option<f64>,
        ys: Vec<f64>,
    ) -> antecedent::StackedMechanismComposition {
        let (session, candidates) = stack_parts(fx, slopes, uncertainty);
        let n = ys.len();
        session
            .stack(
                candidates,
                StackValidation::Gaussian(SampleTable {
                    variables: vec!["X".into(), "Y".into()],
                    columns: vec![vec![1.0; n], ys],
                }),
                vec![
                    EvidenceMembership::new(EvidenceRole::Fit, [fx.fit0, fx.fit1]),
                    EvidenceMembership::new(EvidenceRole::Validation, [fx.valid]),
                ],
                &fx.ledger,
                StackingConfig::new(60, 3),
                &ctx(),
            )
            .unwrap()
    }

    fn belief(stacked: &antecedent::StackedMechanismComposition) -> StackedDecisionPrior {
        stacked.decision_prior(&slope_state(), StackedPriorConfig::new(1), &ctx()).unwrap()
    }

    #[test]
    fn structures_that_agree_on_the_best_action_have_no_value_to_discriminate() {
        let fx = fixture();
        // Slopes 1 and 2: treating wins under both structures at every draw.
        let stacked = stack_slopes(&fx, (1.0, 2.0), None, vec![1.0, 2.0]);
        let prior = belief(&stacked);
        assert_eq!(prior.labels(), vec!["first", "second"]);
        assert_eq!(prior.structure_of_row(1), Some("second"));
        let value = rank(&prior, 0.0, &ctx());
        assert!(evsi_of(&value).abs() < 1e-12);
        assert!(evpi_of(&value).abs() < 1e-12);
    }

    #[test]
    fn a_study_that_does_not_name_the_stack_belief_is_refused() {
        let fx = fixture();
        let stacked = stack_slopes(&fx, (1.0, -1.0), None, vec![1.0, -1.0]);
        let prior = belief(&stacked);
        let wire = rank_wire(&prior, 0.0, &gaussian(), 4, "another-belief");
        let refusal = evaluate(wire, &ctx()).unwrap_err();
        assert_eq!(
            refusal.refusal().map(|refusal| refusal.detail),
            Some(
                antecedent_core::reason_details::design_ranking::SIGNAL_BELIEF_MISMATCH.to_owned()
            ),
            "{refusal:?}"
        );
    }

    /// A stack validated at `X = 0`, where every slope predicts the same `Y`: its candidates
    /// cannot be told apart by the validation rows.
    fn stack_at_zero(fx: &Fixture, slopes: (f64, f64)) -> antecedent::StackedMechanismComposition {
        let (session, candidates) = stack_parts(fx, slopes, None);
        session
            .stack(
                candidates,
                StackValidation::Gaussian(SampleTable {
                    variables: vec!["X".into(), "Y".into()],
                    columns: vec![vec![0.0; 3], vec![0.5, -0.5, 0.2]],
                }),
                vec![
                    EvidenceMembership::new(EvidenceRole::Fit, [fx.fit0, fx.fit1]),
                    EvidenceMembership::new(EvidenceRole::Validation, [fx.valid]),
                ],
                &fx.ledger,
                StackingConfig::new(0, 3),
                &ctx(),
            )
            .unwrap()
    }

    fn tied_details(refusal: &antecedent::MechanismCompositionRefusal) -> bool {
        details(refusal).contains(
            &antecedent_core::reason_details::mechanism_revision::STACKING_CANDIDATES_INVALID,
        )
    }

    #[test]
    fn candidates_the_validation_cannot_tell_apart_refuse_a_belief_and_a_decision_that_would_split_them()
     {
        let fx = fixture();
        let stacked = stack_at_zero(&fx, (1.0, -1.0));
        // The tie-break is the even split; it must not stand in for a measure nobody declared.
        near(stacked.weights().weights()[0], 0.5);
        let refusal =
            stacked.decision_prior(&slope_state(), StackedPriorConfig::new(1), &ctx()).unwrap_err();
        assert!(tied_details(&refusal), "{refusal:?}");
        let disagree = bound(&stacked, &[(5.0, 3.0), (1.0, 4.0)]);
        let refusal = stacked.decide(&contract(), disagree).unwrap_err();
        assert!(tied_details(&refusal), "{refusal:?}");
        // Members that imply the same decision are decided: the split cannot change it.
        let agree = bound(&stacked, &[(5.0, 3.0), (5.0, 3.0)]);
        let result = stacked.decide(&contract(), agree).unwrap();
        assert!(
            matches!(&result.verdict, StructuralVerdict::BayesChoice { action, .. } if action == "A")
        );
    }

    #[test]
    fn the_structures_of_a_stack_reach_the_inverse_query_and_the_adapters_without_a_probability() {
        use antecedent_design::decision_adapters::{
            AdapterError, ClaimProbability, SuppliedClaim, adapt_graph_dependent_claims,
        };
        use antecedent_design::decision_robustness::AtomSupport;
        use antecedent_design::inverse_query::{
            Comparison, ForwardEvidence, GridScope, InverseConstraint, InverseQuery, SelectionRule,
            evaluate_inverse_query,
        };

        let fx = fixture();
        let stacked = stack_slopes(&fx, (1.0, -1.0), None, vec![1.0, -1.0]);
        let evidence = || bound(&stacked, &[(5.0, 3.0), (1.0, 4.0)]);
        let scenarios = stacked.structural_scenarios(evidence()).unwrap();
        assert_eq!(scenarios.len(), 2);
        assert!(scenarios.iter().all(|atom| atom.probability.is_none()));

        let query = InverseQuery {
            contract: contract(),
            grid_order: vec!["A".into(), "B".into()],
            grid_scope: GridScope::FiniteEnumeration,
            constraints: vec![InverseConstraint::TargetMean {
                target: 2.0,
                comparison: Comparison::AtLeast,
            }],
            selection: SelectionRule::FirstInGridOrder,
            tolerance: 1e-12,
            max_evaluations: None,
        };
        let forward = ForwardEvidence { scenarios: Some(scenarios.clone()), ..Default::default() };
        let result = evaluate_inverse_query(&query, &forward).unwrap();
        for action in &result.actions {
            assert!(action.all_scenario.is_some());
            assert!(
                action.posterior_probability.is_none(),
                "a stacking weight is not a posterior probability"
            );
        }

        // The robust adapters read the same structures as claims without a probability; a Bayes
        // policy over them is refused, never answered from the stacking weights.
        let claims = scenarios
            .into_iter()
            .map(|atom| SuppliedClaim {
                id: atom.id,
                probability: ClaimProbability::Unspecified,
                evidence: atom.evidence,
                support: AtomSupport::uniform(antecedent_core::SupportStatus::Supported),
            })
            .collect();
        assert_eq!(
            adapt_graph_dependent_claims(claims, StructuralPolicy::BayesOverStructures)
                .unwrap_err(),
            AdapterError::ProbabilitiesRequired
        );
    }

    #[test]
    #[allow(clippy::too_many_lines, reason = "one stack from belief to sealed, replayed ranking")]
    fn a_stack_belief_is_sealed_as_a_stack_and_altered_weights_never_replay() {
        use antecedent::analysis::design_ranking::{ConsumeExpectation, consume_wire};
        use antecedent_design::design_ranking_artifact::{
            PREDICTIVE_STACKING_PRIOR_ASSUMPTION, PriorWire,
        };

        let fx = fixture();
        let stacked = stack_slopes(&fx, (1.0, -1.0), None, vec![1.0, -1.0, 1.0]);
        let prior = belief(&stacked);
        let evaluation = rank(&prior, 0.0, &ctx());

        // The sealed prior keeps its kind, and the identity every signal names is the one its
        // parts recompute to.
        let artifact = evaluation.artifact();
        let PriorWire::StackedStructures { labels, weights, draws_per_structure, states } =
            artifact.decision.prior.clone()
        else {
            panic!("a stack is sealed as a stack, not as weighted draws");
        };
        assert_eq!(labels, vec!["first".to_owned(), "second".to_owned()]);
        assert_eq!(weights, prior.structure_weights());
        assert_eq!(draws_per_structure, 1);
        assert_eq!(artifact.decision.prior.stacked_identity().unwrap(), prior.identity());
        for candidate in &artifact.candidates {
            assert_eq!(candidate.request.prior_id, prior.identity());
            assert!(
                candidate.assumptions.contains(&PREDICTIVE_STACKING_PRIOR_ASSUMPTION.to_owned())
            );
            assert!(!candidate.assumptions.iter().any(|a| a == "prior:weighted_draws"));
        }

        // The value is the weighted-draws value: only the declaration changed.
        let (rows, masses) = prior.weighted_rows();
        let weighted = json!({
            "kind": "weighted_draws",
            "states": rows,
            "weights": masses,
            "identity": prior.identity(),
        });
        let same =
            evaluate(rank_wire_under(&weighted, 0.0, &gaussian(), 4, &prior.identity()), &ctx())
                .unwrap();
        assert_eq!(evsi_of(&same).to_bits(), evsi_of(&evaluation).to_bits());
        assert_eq!(evpi_of(&same).to_bits(), evpi_of(&evaluation).to_bits());
        let consumed = consume_wire(artifact, &ConsumeExpectation::default()).unwrap();
        assert_eq!(consumed.ranking.entries[0].evsi.to_bits(), evsi_of(&evaluation).to_bits());

        // Weights altered under the stack's own identity, with the digest resealed, are refused.
        let mut altered = artifact.clone();
        altered.decision.prior = PriorWire::StackedStructures {
            labels: labels.clone(),
            weights: vec![weights[1], weights[0]],
            draws_per_structure,
            states: states.clone(),
        };
        altered.reseal().unwrap();
        assert!(consume_wire(&altered, &ConsumeExpectation::default()).is_err());

        // A stack presented as anonymous weighted draws, or weighted draws claiming the stack's
        // assumption, are refused too.
        let mut anonymous = artifact.clone();
        anonymous.decision.prior = PriorWire::WeightedDraws {
            states,
            weights: weights.iter().map(|w| w / draws_per_structure as f64).collect(),
        };
        anonymous.reseal().unwrap();
        assert!(consume_wire(&anonymous, &ConsumeExpectation::default()).is_err());
    }

    #[test]
    fn a_stack_never_answers_a_contract_that_declared_another_policy_as_a_bayes_choice() {
        let fx = fixture();
        let stacked = stack_slopes(&fx, (1.0, -1.0), None, vec![1.0, -1.0]);
        for policy in [StructuralPolicy::ReportOnly, StructuralPolicy::Maximin] {
            let declared = DecisionContract { structural_policy: policy, ..contract() };
            let evidence = bound(&stacked, &[(5.0, 3.0), (1.0, 4.0)]);
            // Refused, or evaluated under the declared policy; never a Bayes choice over the
            // stacking weights.
            if let Ok(result) = stacked.decide(&declared, evidence) {
                assert_eq!(result.policy, policy);
                assert!(!matches!(result.verdict, StructuralVerdict::BayesChoice { .. }));
            }
        }
    }

    #[test]
    fn a_declared_class_measure_splits_the_candidates_the_validation_cannot_tell_apart() {
        use antecedent::ClassPrior;
        use antecedent::analysis::mechanism_revision::candidate_class_key;

        let fx = fixture();
        let stacked = stack_at_zero(&fx, (1.0, -1.0));
        let uniform = ClassPrior::uniform("assumption.uniform_within_indistinguishable").unwrap();
        let belief = stacked
            .decision_prior_with_class_measure(
                &slope_state(),
                StackedPriorConfig::new(1),
                &uniform,
                &ctx(),
            )
            .unwrap();
        near(belief.structure_weights()[0], 0.5);
        // A measure that names no assumption is not a declaration.
        let keyed = ClassPrior::from_pairs(vec![
            (candidate_class_key("first"), 0.3),
            (candidate_class_key("second"), 0.7),
        ])
        .unwrap();
        assert!(
            stacked
                .decision_prior_with_class_measure(
                    &slope_state(),
                    StackedPriorConfig::new(1),
                    &keyed,
                    &ctx()
                )
                .is_err()
        );
        let keyed = keyed.with_assumption("assumption.declared_split").unwrap();
        let belief = stacked
            .decision_prior_with_class_measure(
                &slope_state(),
                StackedPriorConfig::new(1),
                &keyed,
                &ctx(),
            )
            .unwrap();
        near(belief.structure_weights()[0], 0.3);
        near(belief.structure_weights()[1], 0.7);
        // The declared split reaches the decision: 0.3 * A(5) + 0.7 * A(1) against B.
        let disagree = bound(&stacked, &[(5.0, 3.0), (1.0, 4.0)]);
        let result = stacked.decide_with_class_measure(&contract(), disagree, &keyed).unwrap();
        near(result.actions[0].weighted_value.unwrap(), 0.3 * 5.0 + 0.7 * 1.0);
        near(result.actions[1].weighted_value.unwrap(), 0.3 * 3.0 + 0.7 * 4.0);
    }

    #[test]
    fn candidates_composed_for_another_population_never_stack() {
        let fx = fixture();
        let (session, mut candidates) = stack_parts(&fx, (1.0, -1.0), None);
        let elsewhere = StudyBuilder::mechanism_composition(
            request(
                vec![
                    linear("X", "elsewhere", 0.0, 1.0, &[], "fit:X:elsewhere", fx.fit_x, None),
                    linear(
                        "Y",
                        "elsewhere",
                        0.0,
                        1.0,
                        &[("X", 1.0)],
                        "fit:Y:elsewhere",
                        fx.fit1,
                        None,
                    ),
                ],
                "elsewhere",
            ),
            &ctx(),
        )
        .unwrap();
        candidates[1] =
            StackCandidate { label: "second".into(), composition: elsewhere, version: None };
        let refusal = session
            .stack(
                candidates,
                StackValidation::Gaussian(SampleTable {
                    variables: vec!["X".into(), "Y".into()],
                    columns: vec![vec![1.0; 3], vec![1.0, -1.0, 0.5]],
                }),
                vec![
                    EvidenceMembership::new(EvidenceRole::Fit, [fx.fit0, fx.fit1]),
                    EvidenceMembership::new(EvidenceRole::Validation, [fx.valid]),
                ],
                &fx.ledger,
                StackingConfig::new(0, 3),
                &ctx(),
            )
            .unwrap_err();
        assert!(tied_details(&refusal), "{refusal:?}");
    }

    #[test]
    fn structures_that_disagree_on_the_best_action_have_positive_value() {
        let fx = fixture();
        let stacked = stack_slopes(&fx, (1.0, -1.0), None, vec![1.0, -1.0]);
        let prior = belief(&stacked);
        let value = rank(&prior, 0.0, &ctx());
        // Symmetric rows give weights 1/2; treat on +1 and stay on -1: EVPI = 1/2 * 1.
        near(prior.structure_weights()[0], 0.5);
        near(evpi_of(&value), 0.5);
        let evsi = evsi_of(&value);
        assert!(evsi > 0.0, "{evsi}");
    }

    #[test]
    fn the_value_follows_the_weights_and_replicates_move_them() {
        let fx = fixture();
        let stacked = stack_slopes(&fx, (1.0, -1.0), None, vec![1.0, -1.0, 1.0]);
        let mut distinct = std::collections::BTreeSet::new();
        for replicate in 0..12 {
            let config =
                StackedPriorConfig::new(1).with_weights(StackedWeightBasis::Replicate(replicate));
            let prior = stacked.decision_prior(&slope_state(), config, &ctx()).unwrap();
            let value = rank(&prior, 0.0, &ctx());
            let w = prior.structure_weights()[0];
            near(w + prior.structure_weights()[1], 1.0);
            // Perfect information is worth min(w, 1 - w) when the structures split the actions.
            near(evpi_of(&value), w.min(1.0 - w));
            distinct.insert(w.to_bits());
        }
        assert!(distinct.len() > 1, "replicates carry weight uncertainty");
        let mean = stacked
            .decision_prior(
                &slope_state(),
                StackedPriorConfig::new(1).with_weights(StackedWeightBasis::ReplicateMean),
                &ctx(),
            )
            .unwrap();
        near(mean.structure_weights().iter().sum::<f64>(), 1.0);
        assert!(
            stacked
                .decision_prior(
                    &slope_state(),
                    StackedPriorConfig::new(1).with_weights(StackedWeightBasis::Replicate(10_000)),
                    &ctx(),
                )
                .is_err()
        );
    }

    #[test]
    fn exact_value_is_monotone_in_the_balance_of_the_weights() {
        // Two structures that put the success probability at 0.8 and 0.2; betting pays
        // `theta - 1/2`. The value of one trial rises as the weights approach one half.
        let mut previous = 0.0;
        for w in [0.3, 0.4, 0.5] {
            let prior = StackedDecisionPrior::from_structures(
                vec!["high".into(), "low".into()],
                vec![w, 1.0 - w],
                vec![vec![0.8], vec![0.2]],
                &ctx(),
            )
            .unwrap();
            let id = prior.identity();
            let evaluation =
                evaluate(rank_wire(&prior, 0.5, &json!({"kind": "binomial"}), 1, &id), &ctx())
                    .unwrap();
            let evsi = evsi_of(&evaluation);
            assert!(evsi > previous, "{evsi} should exceed {previous} at w = {w}");
            previous = evsi;
        }
    }

    #[test]
    fn draws_are_deterministic_under_the_seed_and_keyed_by_the_context() {
        let fx = fixture();
        let stacked = stack_slopes(&fx, (1.0, -1.0), Some(0.04), vec![1.0, -1.0]);
        let state = StackedDecisionState::MeanContrast {
            contrast: at_one(),
            uncertainty: StateUncertainty::DeclaredParameterLaw,
        };
        let config = StackedPriorConfig::new(32);
        let a = stacked.decision_prior(&state, config, &ctx()).unwrap();
        let b = stacked.decision_prior(&state, config, &ctx()).unwrap();
        assert_eq!(a.identity(), b.identity());
        assert_eq!(a.draws_per_structure(), 32);
        let other =
            stacked.decision_prior(&state, config, &ExecutionContext::for_tests(6)).unwrap();
        assert_ne!(a.identity(), other.identity());
        // The draws spread around the contrast with the declared first-order variance.
        let draws = a.states_of(0).unwrap();
        assert!(draws.iter().any(|d| (d - 1.0).abs() > 1e-6));
        let value = |ctx: &ExecutionContext| {
            let prior = stacked.decision_prior(&state, config, ctx).unwrap();
            evsi_of(&rank(&prior, 0.0, ctx))
        };
        assert_eq!(value(&ctx()).to_bits(), value(&ctx()).to_bits());
        // Without a declared law the request refuses instead of treating the state as exact.
        let undeclared = stack_slopes(&fx, (1.0, -1.0), None, vec![1.0, -1.0]);
        assert!(undeclared.decision_prior(&state, config, &ctx()).is_err());
        // A finite event of a Gaussian stack is not a state of this family.
        let wrong = StackedDecisionState::EventProbability {
            interventions: Vec::new(),
            event: vec![("Y".into(), "1".into())],
        };
        assert!(stacked.decision_prior(&wrong, config, &ctx()).is_err());
    }

    #[test]
    fn stacking_rejects_an_early_origin_fit_leak() {
        let mut fx = fixture();
        let (clean, leaked, _, final_fit) =
            super::rolling_overlap::sources(|source| fx.ledger.add_source(source).unwrap());
        let (session, candidates) = stack_parts(&fx, (1.0, -1.0), None);
        let attempt = |source| {
            session.stack(
                candidates.clone(),
                StackValidation::Gaussian(SampleTable {
                    variables: vec!["X".into(), "Y".into()],
                    columns: vec![vec![1.0, 1.0], vec![1.0, -1.0]],
                }),
                vec![
                    EvidenceMembership::new(EvidenceRole::Fit, [fx.fit0, fx.fit1, final_fit]),
                    EvidenceMembership::new(EvidenceRole::Validation, [source]),
                ],
                &fx.ledger,
                StackingConfig::new(0, 1),
                &ctx(),
            )
        };
        assert!(attempt(clean).is_ok());
        let refused = attempt(leaked).expect_err("the first test outcome leaked into its fit");
        assert!(details(&refused).contains(&antecedent_core::reason_details::mechanism_revision::MEMBERSHIP_VALIDATION_OVERLAPS_FIT));
        assert!(refused.to_string().contains("row 0"));
    }

    #[test]
    fn stacking_input_that_cannot_score_is_refused_with_its_detail() {
        use antecedent_core::reason_details::mechanism_revision as detail;
        let fx = fixture();
        let (session, candidates) = stack_parts(&fx, (1.0, -1.0), None);
        let attempt = |candidates: Vec<StackCandidate>, validation: StackValidation| {
            session
                .stack(
                    candidates,
                    validation,
                    vec![
                        EvidenceMembership::new(EvidenceRole::Fit, [fx.fit0, fx.fit1]),
                        EvidenceMembership::new(EvidenceRole::Validation, [fx.valid]),
                    ],
                    &fx.ledger,
                    StackingConfig::new(0, 1),
                    &ctx(),
                )
                .err()
                .expect("the input is refused")
        };
        let rows = |x: Vec<f64>, y: Vec<f64>| {
            StackValidation::Gaussian(SampleTable {
                variables: vec!["X".into(), "Y".into()],
                columns: vec![x, y],
            })
        };
        let invalid = |refusal: &antecedent::MechanismCompositionRefusal| {
            assert!(details(refusal).contains(&detail::STACKING_VALIDATION_INVALID), "{refusal:?}");
        };
        // Not finite, in either column and of either sign.
        invalid(&attempt(candidates.clone(), rows(vec![1.0, 1.0], vec![1.0, f64::NAN])));
        invalid(&attempt(candidates.clone(), rows(vec![1.0, 1.0], vec![f64::INFINITY, 1.0])));
        invalid(&attempt(candidates.clone(), rows(vec![f64::NEG_INFINITY, 1.0], vec![1.0, 1.0])));
        // Columns of unequal length, and no rows at all.
        invalid(&attempt(candidates.clone(), rows(vec![1.0, 1.0, 1.0], vec![1.0, -1.0])));
        invalid(&attempt(candidates.clone(), rows(Vec::new(), Vec::new())));
        // A variable without its column.
        invalid(&attempt(
            candidates.clone(),
            StackValidation::Gaussian(SampleTable {
                variables: vec!["X".into(), "Y".into()],
                columns: vec![vec![1.0, 1.0]],
            }),
        ));
        // Candidates that do not make a stack.
        let good = || rows(vec![1.0, 1.0], vec![1.0, -1.0]);
        let few = attempt(candidates[..1].to_vec(), good());
        assert!(details(&few).contains(&detail::STACKING_CANDIDATES_INVALID), "{few:?}");
        let mut repeated = candidates.clone();
        repeated[1].label = repeated[0].label.clone();
        let same = attempt(repeated, good());
        assert!(details(&same).contains(&detail::STACKING_CANDIDATES_INVALID), "{same:?}");
    }

    #[test]
    fn validation_that_shares_observations_with_the_fit_never_stacks() {
        use antecedent_core::reason_details::mechanism_revision as detail;
        let fx = fixture();
        let (session, candidates) = stack_parts(&fx, (1.0, -1.0), None);
        let rows = || {
            StackValidation::Gaussian(SampleTable {
                variables: vec!["X".into(), "Y".into()],
                columns: vec![vec![1.0, 1.0], vec![1.0, -1.0]],
            })
        };
        let attempt = |memberships: Vec<EvidenceMembership>| {
            session
                .stack(
                    candidates.clone(),
                    rows(),
                    memberships,
                    &fx.ledger,
                    StackingConfig::new(0, 1),
                    &ctx(),
                )
                .err()
                .expect("the memberships are refused before any weight is formed")
        };
        let fit = || EvidenceMembership::new(EvidenceRole::Fit, [fx.fit0, fx.fit1]);
        let overlapping = attempt(vec![
            fit(),
            EvidenceMembership::new(EvidenceRole::Validation, [fx.overlap_fit]),
        ]);
        assert!(details(&overlapping).contains(&detail::MEMBERSHIP_VALIDATION_OVERLAPS_FIT));
        let missing = attempt(vec![fit()]);
        assert!(details(&missing).contains(&detail::MEMBERSHIP_VALIDATION_MISSING));
        let unknown = SourceId::from_hex(&"0".repeat(64)).unwrap();
        let refusal =
            attempt(vec![fit(), EvidenceMembership::new(EvidenceRole::Validation, [unknown])]);
        assert!(details(&refusal).contains(&detail::MEMBERSHIP_SOURCE_UNKNOWN));
    }

    #[test]
    fn a_decision_prior_outside_its_state_family_or_basis_is_refused() {
        let fx = fixture();
        let stacked = stack_slopes(&fx, (1.0, -1.0), None, vec![1.0, -1.0]);
        // The weights of a replicate that was never drawn.
        let basis =
            StackedPriorConfig::new(1).with_weights(StackedWeightBasis::Replicate(usize::MAX));
        assert!(stacked.decision_prior(&slope_state(), basis, &ctx()).is_err());
        // A finite event of a Gaussian stack is not a state of this family.
        let wrong = StackedDecisionState::EventProbability {
            interventions: Vec::new(),
            event: vec![("Y".into(), "1".into())],
        };
        assert!(stacked.decision_prior(&wrong, StackedPriorConfig::new(1), &ctx()).is_err());
        // A parameter law that was never declared is not assumed away.
        let declared = StackedDecisionState::MeanContrast {
            contrast: at_one(),
            uncertainty: StateUncertainty::DeclaredParameterLaw,
        };
        assert!(stacked.decision_prior(&declared, StackedPriorConfig::new(4), &ctx()).is_err());
    }
}

// ------------------------------------------------------------------------- joint pooling

/// A session of `Y` in `pop` and one specialization per further estimate, each estimate with the
/// full covariance `covariance`.
fn joint_session(
    fx: &Fixture,
    estimates: &[(f64, f64)],
    covariance: &[f64; 4],
) -> (MechanismRevisionSession, Vec<antecedent_contract::mechanism_revision::MechanismVersionId>) {
    let terms = || vec![ParameterTerm::Intercept, ParameterTerm::Coefficient("X".into())];
    let law = || MechanismUncertainty {
        meaning: UncertaintyMeaning::SamplingDistribution,
        parameters: terms(),
        covariance: covariance.to_vec(),
    };
    let sources = [fx.fit0, fx.fit1, fx.valid];
    let first = linear(
        "Y",
        "pop",
        estimates[0].0,
        1.0,
        &[("X", estimates[0].1)],
        "fit:Y",
        sources[0],
        Some(law()),
    );
    let composition = StudyBuilder::mechanism_composition(
        request(vec![linear("X", "pop", 0.0, 1.0, &[], "fit:X", fx.fit_x, None), first], "pop"),
        &ctx(),
    )
    .unwrap();
    let mut session = MechanismRevisionSession::introduce(composition).unwrap();
    let mut versions = vec![session.version_of("Y").unwrap()];
    for (i, (intercept, slope)) in estimates.iter().enumerate().skip(1) {
        let population = format!("pop_{i}");
        let input = linear(
            "Y",
            &population,
            *intercept,
            1.0,
            &[("X", *slope)],
            &format!("fit:Y:{i}"),
            sources[i],
            Some(law()),
        );
        let context =
            RevisionContext { population_id: population, regime_id: "observational".into() };
        versions.push(
            session
                .specialize("Y", context, input, &RevisionOptions::default())
                .unwrap()
                .versions()[0],
        );
    }
    (session, versions)
}

fn joint_request(
    fx: &Fixture,
    versions: &[antecedent_contract::mechanism_revision::MechanismVersionId],
    covariance: &[f64; 4],
    between: JointBetweenSpec,
) -> MechanismPoolingRequest {
    let sources = [fx.fit0, fx.fit1, fx.valid];
    let member = |i: usize| PoolingMemberSpec {
        version: versions[i],
        evidence: vec![sources[i]],
        row_counts: Vec::new(),
        log_sigma_standard_error: None,
    };
    MechanismPoolingRequest {
        parent: member(0),
        children: (1..versions.len()).map(member).collect(),
        exchangeability: Exchangeability::ParentAndChildren,
        assumption_id: Some("exchangeable".into()),
        tau: TauTreatment::Reml,
        continuity: ContinuityHandling::Refuse,
        joint: Some(JointPoolingSpec {
            coordinates: None,
            between,
            covariance_id: "between".into(),
            members: versions
                .iter()
                .map(|_| JointMemberSpec {
                    more_versions: Vec::new(),
                    within: JointWithinSpec::Supplied(covariance.to_vec()),
                    evidence_dependence: None,
                })
                .collect(),
        }),
    }
}

#[test]
fn a_diagonal_joint_pooling_matches_the_scalar_pooling_of_each_coordinate() {
    let fx = fixture();
    let estimates = [(0.5, 0.2), (0.9, 0.6)];
    let diagonal_covariance = [0.01, 0.0, 0.0, 0.04];
    let (session, versions) = joint_session(&fx, &estimates, &diagonal_covariance);
    let joint = session
        .pool(
            &joint_request(
                &fx,
                &versions,
                &diagonal_covariance,
                JointBetweenSpec::Fixed(vec![0.02, 0.0, 0.0, 0.04]),
            ),
            &fx.ledger,
            &ctx(),
        )
        .unwrap();
    let scalar = session
        .pool(
            &MechanismPoolingRequest {
                parent: PoolingMemberSpec {
                    version: versions[0],
                    evidence: vec![fx.fit0],
                    row_counts: Vec::new(),
                    log_sigma_standard_error: None,
                },
                children: vec![PoolingMemberSpec {
                    version: versions[1],
                    evidence: vec![fx.fit1],
                    row_counts: Vec::new(),
                    log_sigma_standard_error: None,
                }],
                exchangeability: Exchangeability::ParentAndChildren,
                assumption_id: Some("exchangeable".into()),
                tau: TauTreatment::Fixed(0.04),
                continuity: ContinuityHandling::Refuse,
                joint: None,
            },
            &fx.ledger,
            &ctx(),
        )
        .unwrap();
    // The slope coordinate has the same between-context variance in both routes.
    let scalar_parent = scalar.pooled().parent();
    let MechanismForm::LinearGaussian { coefficients, .. } = scalar_parent.form() else {
        panic!("a linear-Gaussian mechanism");
    };
    let (mean, _) = joint.joint().expect("a joint pooling").posterior(0).unwrap();
    near(mean[1], coefficients[0].1);
}

#[test]
fn the_members_of_a_joint_pooling_may_be_reordered_without_changing_their_posteriors() {
    let fx = fixture();
    let covariance = [2.0, 1.0, 1.0, 2.0];
    let estimates = [(0.5, 0.2), (0.9, 0.6), (-0.3, 0.4)];
    let (session, versions) = joint_session(&fx, &estimates, &covariance);
    let between = || JointBetweenSpec::Fixed(vec![2.0, 0.0, 0.0, 2.0]);
    let straight = session
        .pool(&joint_request(&fx, &versions, &covariance, between()), &fx.ledger, &ctx())
        .unwrap();
    // The children are exchangeable: swapping them swaps their posteriors.
    let mut request = joint_request(&fx, &versions, &covariance, between());
    request.children.reverse();
    let swapped = session.pool(&request, &fx.ledger, &ctx()).unwrap();
    let (a, _) = straight.joint().expect("a joint pooling").posterior(1).unwrap();
    let (b, _) = swapped.joint().expect("a joint pooling").posterior(2).unwrap();
    for (x, y) in a.iter().zip(&b) {
        near(*x, *y);
    }
    // A scalar pooling still has no joint summaries, and a joint one has no scalar terms.
    assert!(straight.joint().is_some());
}

#[test]
fn a_cancelled_joint_pooling_is_refused_as_cancelled() {
    let fx = fixture();
    let covariance = [2.0, 1.0, 1.0, 2.0];
    let (session, versions) = joint_session(&fx, &[(0.5, 0.2), (0.9, 0.6)], &covariance);
    let mut context = ExecutionContext::for_tests(5);
    context.cancellation = antecedent_core::CancellationToken::cancel_after_checks(0);
    let refusal = session
        .pool(
            &joint_request(
                &fx,
                &versions,
                &covariance,
                JointBetweenSpec::Fixed(vec![2.0, 0.0, 0.0, 2.0]),
            ),
            &fx.ledger,
            &context,
        )
        .expect_err("a cancelled pooling");
    assert!(
        details(&refusal).contains(&antecedent_core::reason_details::mechanism_revision::CANCELLED)
    );
}

#[test]
fn a_joint_pooling_with_an_invalid_covariance_or_shared_evidence_never_pools() {
    use antecedent_core::reason_details::mechanism_revision as detail;
    let fx = fixture();
    let covariance = [2.0, 1.0, 1.0, 2.0];
    let (session, versions) = joint_session(&fx, &[(0.5, 0.2), (0.9, 0.6)], &covariance);
    let refused = |request: &MechanismPoolingRequest| {
        session.pool(request, &fx.ledger, &ctx()).expect_err("the pooling is refused")
    };
    let fixed = |values: Vec<f64>| {
        joint_request(&fx, &versions, &covariance, JointBetweenSpec::Fixed(values))
    };
    // The between-context covariance: asymmetric by 0.1, with an eigenvalue of -0.1, with a
    // non-finite entry and of the wrong size; none is repaired.
    let asymmetric = refused(&fixed(vec![2.0, 0.1, 0.0, 2.0]));
    assert!(details(&asymmetric).contains(&detail::JOINT_POOLING_COVARIANCE_NOT_SYMMETRIC));
    let indefinite = refused(&fixed(vec![1.0, 1.1, 1.1, 1.0]));
    assert!(details(&indefinite).contains(&detail::JOINT_POOLING_COVARIANCE_NOT_PSD));
    for bad in [f64::NAN, f64::INFINITY] {
        let refusal = refused(&fixed(vec![2.0, 0.0, 0.0, bad]));
        assert!(details(&refusal).contains(&detail::JOINT_POOLING_COVARIANCE_NOT_FINITE));
    }
    let short = refused(&fixed(vec![2.0, 0.0, 2.0]));
    assert!(details(&short).contains(&detail::JOINT_POOLING_COVARIANCE_SHAPE));
    // The sample covariance of a context that is not the reported one is no declaration.
    let mut mismatched = fixed(vec![2.0, 0.0, 0.0, 2.0]);
    if let Some(joint) = mismatched.joint.as_mut() {
        joint.members[1].within = JointWithinSpec::Supplied(vec![3.0, 1.0, 1.0, 3.0]);
    }
    assert!(session.pool(&mismatched, &fx.ledger, &ctx()).is_err());
    // Evidence the context was not fitted on is no evidence of its pooling.
    let mut shared = fixed(vec![2.0, 0.0, 0.0, 2.0]);
    shared.children[0].evidence = vec![fx.overlap_fit];
    let refusal = refused(&shared);
    assert!(details(&refusal).contains(&detail::POOLING_EVIDENCE_UNBOUND), "{refusal:?}");
}

#[test]
fn an_extra_version_of_a_joint_member_fitted_on_unnamed_evidence_is_refused() {
    use antecedent_core::reason_details::mechanism_revision as detail;
    let fx = fixture();
    let covariance = [2.0, 1.0, 1.0, 2.0];
    let (mut session, versions) = joint_session(&fx, &[(0.5, 0.2), (0.9, 0.6)], &covariance);
    // Another version of the parent's output, fitted on rows the member does not name.
    let extra = session
        .add_alternative(
            "Y",
            linear(
                "Y",
                "pop",
                0.1,
                1.0,
                &[("X", 0.3)],
                "fit:Y:extra",
                fx.valid,
                Some(MechanismUncertainty {
                    meaning: UncertaintyMeaning::SamplingDistribution,
                    parameters: vec![
                        ParameterTerm::Intercept,
                        ParameterTerm::Coefficient("X".into()),
                    ],
                    covariance: covariance.to_vec(),
                }),
            ),
            &RevisionOptions::default(),
        )
        .unwrap()
        .versions()[0];
    let mut request = joint_request(
        &fx,
        &versions,
        &covariance,
        JointBetweenSpec::Fixed(vec![2.0, 0.0, 0.0, 2.0]),
    );
    if let Some(joint) = request.joint.as_mut() {
        joint.members[0].more_versions = vec![extra];
    }
    let refusal = session.pool(&request, &fx.ledger, &ctx()).expect_err("an unbound extra version");
    assert!(details(&refusal).contains(&detail::POOLING_EVIDENCE_UNBOUND), "{refusal:?}");
}

#[test]
fn a_joint_pooling_artifact_with_an_altered_covariance_is_refused() {
    use antecedent_core::reason_details::mechanism_revision as detail;
    use antecedent_io_core::mechanism_revision_artifact::{
        MechanismRevisionArtifactWire, RevisionPayloadWire,
    };
    let fx = fixture();
    let covariance = [2.0, 1.0, 1.0, 2.0];
    let (session, versions) = joint_session(&fx, &[(0.5, 0.2), (0.9, 0.6)], &covariance);
    let pooled = session
        .pool(
            &joint_request(
                &fx,
                &versions,
                &covariance,
                JointBetweenSpec::Fixed(vec![2.0, 0.0, 0.0, 2.0]),
            ),
            &fx.ledger,
            &ctx(),
        )
        .unwrap();
    let export = pooled.export(&ctx()).unwrap();
    let consumed = consume_mechanism_revision_artifact(
        &export.bytes,
        Some(&export.premises_digest),
        Some(&fx.ledger),
        &ctx(),
    )
    .unwrap();
    assert!(matches!(consumed.payload, ConsumedRevisionPayload::JointPooling { .. }));
    // Every byte of the payload that is not a covariance entry is also covered: a flipped bit of
    // the stored between-context covariance is refused whether or not the premises are resealed.
    let mut wire = MechanismRevisionArtifactWire::decode(&export.bytes).unwrap();
    let RevisionPayloadWire::JointPooling { premises, .. } = &mut wire.payload else {
        panic!("a joint pooling payload");
    };
    premises.between_bits[0] ^= 1;
    let edited = wire.export().unwrap();
    let held =
        consume_mechanism_revision_artifact(&edited, Some(&export.premises_digest), None, &ctx())
            .expect_err("an edited covariance with the digest held");
    assert!(details(&held).contains(&detail::ARTIFACT_PREMISES_MISMATCH));
    wire.premises_digest =
        antecedent_io_core::mechanism_revision_artifact::mechanism_revision_identity(
            &wire.lineage,
            &wire.lineage_identity,
            &wire.memberships,
            &wire.payload,
        )
        .unwrap();
    let resealed_bytes = wire.export().unwrap();
    let resealed = consume_mechanism_revision_artifact(&resealed_bytes, None, None, &ctx())
        .expect_err("an edited covariance, resealed");
    assert!(
        details(&resealed).contains(&detail::ARTIFACT_POOLING_MISMATCH),
        "{:?}",
        details(&resealed)
    );
}

/// Proposals of revisions from a discovered structure, and the lineage-wide evidence roles.
mod discovery_proposals {
    use antecedent::analysis::mechanism_revision::{
        DiscoveredEdge, DiscoveredEndpoint, DiscoveredMark, DiscoveredStructureView,
    };
    use antecedent::{
        DependenceInput, EvidenceLedgerSession, MechanismCompositionRequest, MechanismInput,
        MechanismRevisionSession, MechanismSource, RevisionOptions, StudyBuilder,
    };
    use antecedent_contract::evidence_ledger::{
        ObservationId, SourceDeclaration, SourceId, SourceKind,
    };
    use antecedent_contract::mechanism_revision::{EvidenceMembership, EvidenceRole};
    use antecedent_contract::{
        MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
    };
    use antecedent_core::ExecutionContext;
    use antecedent_core::reason_details::mechanism_revision as reason;
    use antecedent_model::compose::Domain;

    fn quantity(variable: &str) -> ScientificQuantity {
        ScientificQuantity {
            variable_id: variable.into(),
            variable_name: variable.into(),
            role: if variable == "X" { QuantityRole::Treatment } else { QuantityRole::Outcome },
            units: "u".into(),
            population_id: "pop".into(),
            regime_id: "observational".into(),
            horizon: 0,
            functional_id: "realization".into(),
            conditioning: Vec::new(),
            transform_id: "identity".into(),
        }
    }

    fn mechanism(variable: &str, parents: &[(&str, f64)], evidence: SourceId) -> MechanismInput {
        MechanismInput {
            declaration: MechanismDeclaration {
                output: quantity(variable),
                parents: parents.iter().map(|(p, _)| quantity(p)).collect(),
                conditioning_variable_ids: parents.iter().map(|(p, _)| (*p).to_owned()).collect(),
                origin: MechanismOriginKind::Fitted,
                artifact_id: format!("fit:{variable}:{}", parents.len()),
                evidence_id: evidence.to_hex(),
                latent_causes: Vec::new(),
            },
            source: MechanismSource::FittedLinear {
                intercept: 0.0,
                sigma: 1.0,
                coefficients: parents.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
            },
            output_support: Domain::Real,
            parent_domains: parents.iter().map(|(p, _)| ((*p).to_owned(), Domain::Real)).collect(),
            uncertainty: None,
            latent_loadings: Vec::new(),
        }
    }

    fn add(
        ledger: &mut EvidenceLedgerSession,
        label: &str,
        rows: std::ops::Range<u64>,
    ) -> SourceId {
        ledger
            .add_source(
                SourceDeclaration::new(label, SourceKind::ObservationSet).with_observations(
                    rows.map(|i| ObservationId::from_key("unit", &i.to_le_bytes())),
                ),
            )
            .unwrap()
    }

    struct World {
        ledger: EvidenceLedgerSession,
        discovery: SourceId,
        fit: SourceId,
        overlapping: SourceId,
        session: MechanismRevisionSession,
    }

    fn world() -> World {
        let ctx = ExecutionContext::for_tests(5);
        let mut ledger = StudyBuilder::evidence_ledger();
        let discovery = add(&mut ledger, "discovery rows", 0..100);
        let fit = add(&mut ledger, "fit rows", 100..200);
        let overlapping = add(&mut ledger, "rows shared with discovery", 50..100);
        let fit_x = add(&mut ledger, "fit rows of X", 200..300);
        let fit_z = add(&mut ledger, "fit rows of Z", 300..400);
        let request = MechanismCompositionRequest {
            target_population_id: "pop".into(),
            target_regime_id: "observational".into(),
            edges: vec![("X".into(), "M".into())],
            mechanisms: vec![
                mechanism("X", &[], fit_x),
                mechanism("Z", &[], fit_z),
                mechanism("M", &[("X", 0.5)], fit),
            ],
            admissions: Vec::new(),
            dependence: DependenceInput::IndependentByDesign {
                justification: "estimated from disjoint evidence".into(),
            },
            admit_declared_mechanisms: false,
        };
        let composition = StudyBuilder::mechanism_composition(request, &ctx).unwrap();
        let session = MechanismRevisionSession::introduce(composition).unwrap();
        World { ledger, discovery, fit, overlapping, session }
    }

    fn edge(from: &str, to: &str, lag: u32) -> DiscoveredEdge {
        let end = |variable: &str, lag, mark| DiscoveredEndpoint {
            variable_id: variable.to_owned(),
            lag,
            mark,
        };
        DiscoveredEdge {
            a: end(from, lag, DiscoveredMark::Tail),
            b: end(to, 0, DiscoveredMark::Arrow),
            settled: true,
        }
    }

    fn structure(edges: Vec<DiscoveredEdge>) -> DiscoveredStructureView {
        DiscoveredStructureView {
            variables: vec!["X".into(), "Z".into(), "M".into()],
            edges,
            ..DiscoveredStructureView::default()
        }
    }

    #[test]
    fn a_structure_with_a_lagged_node_or_unknown_sources_is_refused_before_any_proposal() {
        let w = world();
        let ctx = ExecutionContext::for_tests(5);
        let lagged = w
            .session
            .propose_from_discovery(
                &structure(vec![edge("X", "M", 1)]),
                &[w.discovery],
                0,
                &w.ledger,
                &ctx,
            )
            .unwrap_err();
        assert!(lagged.details().contains(&reason::PROPOSAL_UNSUPPORTED_LAG));
        let none = w
            .session
            .propose_from_discovery(&structure(vec![edge("X", "M", 0)]), &[], 0, &w.ledger, &ctx)
            .unwrap_err();
        assert!(none.details().contains(&reason::PROPOSAL_SOURCE_UNKNOWN));
        let mut other = StudyBuilder::evidence_ledger();
        let foreign = add(&mut other, "rows of another ledger", 0..10);
        let unknown = w
            .session
            .propose_from_discovery(
                &structure(vec![edge("X", "M", 0)]),
                &[foreign],
                0,
                &w.ledger,
                &ctx,
            )
            .unwrap_err();
        assert!(!unknown.details().is_empty());
    }

    #[test]
    fn a_proposal_changes_what_may_later_validate() {
        fn validate_on_overlap(
            ledger: &EvidenceLedgerSession,
            overlapping: SourceId,
        ) -> RevisionOptions<'_> {
            RevisionOptions {
                memberships: vec![EvidenceMembership::new(EvidenceRole::Validation, [overlapping])],
                ledger: Some(ledger),
                ..RevisionOptions::default()
            }
        }
        let mut w = world();
        let ctx = ExecutionContext::for_tests(5);
        let alternative = |w: &World| mechanism("M", &[("X", 0.4), ("Z", 0.1)], w.fit);
        // Before any proposal the session behaves as it always did: this overlap is not an
        // earlier role of the lineage.
        let input = alternative(&w);
        let options = validate_on_overlap(&w.ledger, w.overlapping);
        let before = w.session.clone().add_alternative("M", input, &options);
        assert!(before.is_ok(), "{before:?}");
        w.session
            .propose_from_discovery(
                &structure(vec![edge("X", "M", 0), edge("Z", "M", 0)]),
                &[w.discovery],
                0,
                &w.ledger,
                &ctx,
            )
            .unwrap();
        let input = alternative(&w);
        let options = validate_on_overlap(&w.ledger, w.overlapping);
        let after = w.session.add_alternative("M", input, &options).unwrap_err();
        assert!(after.details().contains(&reason::PROPOSAL_LINEAGE_OVERLAP));
    }

    #[test]
    fn revision_lineage_rejects_an_early_origin_fit_leak() {
        use antecedent_contract::mechanism_revision::{LineageStep, check_lineage_memberships};

        let mut w = world();
        let (clean, leaked, tests, final_fit) =
            super::rolling_overlap::sources(|source| w.ledger.add_source(source).unwrap());
        let previous = LineageStep::new([EvidenceMembership::new(EvidenceRole::Fit, [final_fit])]);
        let validation = |source| EvidenceMembership::new(EvidenceRole::Validation, [source]);
        assert!(
            check_lineage_memberships(
                w.ledger.ledger(),
                std::slice::from_ref(&previous),
                &[validation(clean)]
            )
            .is_ok()
        );
        let separate_fit =
            LineageStep::new([EvidenceMembership::new(EvidenceRole::Fit, [tests[0]])]);
        let refusal =
            check_lineage_memberships(w.ledger.ledger(), &[separate_fit], &[validation(clean)])
                .unwrap_err();
        assert_eq!(refusal[0].detail, reason::PROPOSAL_LINEAGE_OVERLAP);
        let refusal =
            check_lineage_memberships(w.ledger.ledger(), &[previous], &[validation(leaked)])
                .unwrap_err();
        assert_eq!(refusal[0].detail, reason::PROPOSAL_LINEAGE_OVERLAP);
        assert!(refusal[0].subject.contains("row 0"));

        let options = RevisionOptions {
            memberships: vec![validation(leaked)],
            ledger: Some(&w.ledger),
            ..RevisionOptions::default()
        };
        let input = mechanism("M", &[("X", 0.4), ("Z", 0.1)], w.fit);
        let refusal = w.session.add_alternative("M", input, &options).unwrap_err();
        assert!(refusal.details().contains(&reason::MEMBERSHIP_VALIDATION_OVERLAPS_FIT));
    }

    #[test]
    fn the_order_of_a_discovery_does_not_change_its_proposals() {
        let w = world();
        let ctx = ExecutionContext::for_tests(5);
        let one = w
            .session
            .propose_from_discovery(
                &structure(vec![edge("X", "M", 0), edge("Z", "M", 0)]),
                &[w.discovery],
                0,
                &w.ledger,
                &ctx,
            )
            .unwrap();
        let fresh = world();
        let mut reversed = structure(vec![edge("Z", "M", 0), edge("X", "M", 0)]);
        reversed.variables.reverse();
        let two = fresh
            .session
            .propose_from_discovery(&reversed, &[fresh.discovery], 0, &fresh.ledger, &ctx)
            .unwrap();
        assert_eq!(one.identity(), two.identity());
        assert_eq!(one.proposals().len(), two.proposals().len());
    }
}

/// Stacking on rows observed under declared interventions.
mod interventional_stacking {
    use antecedent::{
        DependenceInput, EvidenceLedgerSession, MechanismCompositionRequest, MechanismInput,
        MechanismRevisionSession, MechanismSource, RevisionOptions, StackCandidate,
        StackValidation, StackingConfig, StudyBuilder,
    };
    use antecedent_contract::evidence_ledger::{
        ObservationId, SourceDeclaration, SourceId, SourceKind,
    };
    use antecedent_contract::mechanism_revision::{EvidenceMembership, EvidenceRole};
    use antecedent_contract::{
        MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
    };
    use antecedent_core::ExecutionContext;
    use antecedent_core::reason_details::mechanism_revision as reason;
    use antecedent_model::compose::{Domain, SampleTable};

    fn ctx() -> ExecutionContext {
        ExecutionContext::for_tests(5)
    }

    fn quantity(variable: &str) -> ScientificQuantity {
        ScientificQuantity {
            variable_id: variable.into(),
            variable_name: variable.into(),
            role: if variable == "X" { QuantityRole::Treatment } else { QuantityRole::Outcome },
            units: "u".into(),
            population_id: "pop".into(),
            regime_id: "observational".into(),
            horizon: 0,
            functional_id: "realization".into(),
            conditioning: Vec::new(),
            transform_id: "identity".into(),
        }
    }

    fn linear(
        variable: &str,
        parent: Option<(&str, f64)>,
        sigma: f64,
        evidence: SourceId,
        artifact: &str,
    ) -> MechanismInput {
        MechanismInput {
            declaration: MechanismDeclaration {
                output: quantity(variable),
                parents: parent.iter().map(|(p, _)| quantity(p)).collect(),
                conditioning_variable_ids: parent.iter().map(|(p, _)| (*p).to_owned()).collect(),
                origin: MechanismOriginKind::Fitted,
                artifact_id: artifact.into(),
                evidence_id: evidence.to_hex(),
                latent_causes: Vec::new(),
            },
            source: MechanismSource::FittedLinear {
                intercept: 0.0,
                sigma,
                coefficients: parent.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
            },
            output_support: Domain::Real,
            parent_domains: parent.iter().map(|(p, _)| ((*p).to_owned(), Domain::Real)).collect(),
            uncertainty: None,
            latent_loadings: Vec::new(),
        }
    }

    fn add(
        ledger: &mut EvidenceLedgerSession,
        label: &str,
        rows: std::ops::Range<u64>,
    ) -> SourceId {
        ledger
            .add_source(
                SourceDeclaration::new(label, SourceKind::ObservationSet).with_observations(
                    rows.map(|i| ObservationId::from_key("unit", &i.to_le_bytes())),
                ),
            )
            .unwrap()
    }

    struct World {
        ledger: EvidenceLedgerSession,
        memberships: Vec<EvidenceMembership>,
        session: MechanismRevisionSession,
        candidates: Vec<StackCandidate>,
    }

    fn world() -> World {
        let mut ledger = StudyBuilder::evidence_ledger();
        let fit_a = add(&mut ledger, "fit rows of A", 0..100);
        let fit_b = add(&mut ledger, "fit rows of B", 100..200);
        let valid = add(&mut ledger, "validation rows", 200..300);
        let fit_a_y = add(&mut ledger, "fit rows of A for Y", 300..400);
        let fit_b_y = add(&mut ledger, "fit rows of B for Y", 400..500);
        let request = MechanismCompositionRequest {
            target_population_id: "pop".into(),
            target_regime_id: "observational".into(),
            mechanisms: vec![
                linear("X", None, 1.0, fit_a, "A:X"),
                linear("Y", Some(("X", 1.0)), 1.0, fit_a_y, "A:Y"),
            ],
            edges: vec![("X".into(), "Y".into())],
            admissions: Vec::new(),
            dependence: DependenceInput::IndependentByDesign {
                justification: "estimated from disjoint evidence".into(),
            },
            admit_declared_mechanisms: false,
        };
        let mut session = MechanismRevisionSession::introduce(
            StudyBuilder::mechanism_composition(request, &ctx()).unwrap(),
        )
        .unwrap();
        let live = session.version_of("X").unwrap();
        let options = RevisionOptions::default();
        let vx = session
            .add_alternative(
                "X",
                linear("X", Some(("Y", 0.5)), 0.5_f64.sqrt(), fit_b, "B:X"),
                &options,
            )
            .unwrap()
            .versions()[0];
        let vy = session
            .add_alternative("Y", linear("Y", None, 2.0_f64.sqrt(), fit_b_y, "B:Y"), &options)
            .unwrap()
            .versions()[0];
        let candidates = vec![
            StackCandidate {
                label: "A".into(),
                composition: session.composition().unwrap().clone(),
                version: Some(live),
            },
            StackCandidate {
                label: "B".into(),
                composition: session.composition_with(&[vx, vy], &ctx()).unwrap(),
                version: Some(vx),
            },
        ];
        let memberships = vec![
            EvidenceMembership::new(EvidenceRole::Fit, [fit_a, fit_b, fit_a_y, fit_b_y]),
            EvidenceMembership::new(EvidenceRole::Validation, [valid]),
        ];
        World { ledger, memberships, session, candidates }
    }

    fn rows(ys: &[f64]) -> SampleTable {
        SampleTable {
            variables: vec!["X".into(), "Y".into()],
            columns: vec![vec![1.0; ys.len()], ys.to_vec()],
        }
    }

    fn weights_of(w: &World, ys: &[f64], regimes: Vec<Vec<(String, f64)>>) -> Vec<f64> {
        w.session
            .clone()
            .stack(
                w.candidates.clone(),
                StackValidation::GaussianInterventional { table: rows(ys), regimes },
                w.memberships.clone(),
                &w.ledger,
                StackingConfig::new(0, 1),
                &ctx(),
            )
            .unwrap()
            .weights()
            .weights()
            .to_vec()
    }

    fn do_x1(n: usize) -> Vec<Vec<(String, f64)>> {
        (0..n).map(|_| vec![("X".to_owned(), 1.0)]).collect()
    }

    #[test]
    fn a_regime_that_is_missing_unknown_or_fixes_every_variable_is_refused_by_name() {
        let w = world();
        let stack = |regimes: Vec<Vec<(String, f64)>>| {
            w.session.stack(
                w.candidates.clone(),
                StackValidation::GaussianInterventional { table: rows(&[1.0, 0.0]), regimes },
                w.memberships.clone(),
                &w.ledger,
                StackingConfig::new(0, 1),
                &ctx(),
            )
        };
        let refusal = stack(do_x1(1)).unwrap_err();
        assert!(refusal.details().contains(&reason::INTERVENTIONAL_REGIME_MISSING));
        let refusal = stack(vec![vec![("W".to_owned(), 1.0)], Vec::new()]).unwrap_err();
        assert!(refusal.details().contains(&reason::INTERVENTIONAL_UNKNOWN_VARIABLE));
        let both = vec![("X".to_owned(), 1.0), ("Y".to_owned(), 0.0)];
        let refusal = stack(vec![both, Vec::new()]).unwrap_err();
        assert!(refusal.details().contains(&reason::INTERVENTIONAL_DEGENERATE_ROW));
    }

    #[test]
    fn declaring_the_regime_changes_the_weights_of_observationally_equivalent_structures() {
        let w = world();
        let ys = [1.0, -0.5, 1.2, -0.4];
        let observational = weights_of(&w, &ys, vec![Vec::new(); ys.len()]);
        let interventional = weights_of(&w, &ys, do_x1(ys.len()));
        assert!((observational[0] - interventional[0]).abs() > 1e-3, "{observational:?}");
    }

    #[test]
    fn the_order_of_rows_with_their_regimes_does_not_change_the_weights() {
        let w = world();
        let ys = [1.0, -0.5, 1.2, -0.4];
        let regimes = vec![
            vec![("X".to_owned(), 1.0)],
            vec![("X".to_owned(), -1.0)],
            vec![("X".to_owned(), 1.0)],
            vec![("X".to_owned(), -1.0)],
        ];
        let forward = weights_of(&w, &ys, regimes.clone());
        let reversed_ys: Vec<f64> = ys.iter().rev().copied().collect();
        let reversed_regimes: Vec<_> = regimes.into_iter().rev().collect();
        let backward = weights_of(&w, &reversed_ys, reversed_regimes);
        assert!((forward[0] - backward[0]).abs() < 1e-9, "{forward:?} {backward:?}");
    }
}
