// SPDX-License-Identifier: MIT OR Apache-2.0
use super::facade;
use antecedent_contract::evidence_ledger::{
    ObservationId, SourceDeclaration, SourceId, SourceKind,
};
use antecedent_contract::mechanism_revision::{EvidenceMembership, EvidenceRole};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_model::compose::{
    Domain, MechanismUncertainty, ParameterTerm, SampleTable, UncertaintyMeaning,
};
use facade::{
    DependenceInput, EvidenceLedgerSession, MechanismCompositionRequest, MechanismInput,
    MechanismRevisionSession, MechanismSource, RevisionOptions, StackCandidate, StackValidation,
    StackingConfig, StudyBuilder,
};
pub(super) fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

pub(super) fn quantity(variable: &str, population: &str) -> ScientificQuantity {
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

pub(super) fn diagonal(parameters: &[(ParameterTerm, f64)]) -> MechanismUncertainty {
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

/// A fitted linear-Gaussian mechanism with unit residual scale.
pub(super) fn linear(
    variable: &str,
    population: &str,
    intercept: f64,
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
            sigma: 1.0,
            coefficients: parents.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
        },
        output_support: Domain::Real,
        parent_domains: parents.iter().map(|(p, _)| ((*p).to_owned(), Domain::Real)).collect(),
        uncertainty,
        latent_loadings: Vec::new(),
    }
}

pub(super) fn request(
    mechanisms: Vec<MechanismInput>,
    population: &str,
) -> MechanismCompositionRequest {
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

pub(super) struct Fixture {
    pub(super) fit_x: SourceId,
    pub(super) ledger: EvidenceLedgerSession,
    pub(super) fit0: SourceId,
    pub(super) fit1: SourceId,
    pub(super) valid: SourceId,
    pub(super) overlap_valid: SourceId,
    pub(super) overlap_fit: SourceId,
}

pub(super) fn add(
    ledger: &mut EvidenceLedgerSession,
    label: &str,
    rows: std::ops::Range<u64>,
) -> SourceId {
    ledger
        .add_source(
            SourceDeclaration::new(label, SourceKind::ObservationSet)
                .with_observations(rows.map(|i| ObservationId::from_key("unit", &i.to_le_bytes()))),
        )
        .unwrap()
}

pub(super) fn fixture() -> Fixture {
    let mut ledger = StudyBuilder::evidence_ledger();
    let fit0 = add(&mut ledger, "fit rows", 0..100);
    let fit1 = add(&mut ledger, "second population rows", 100..200);
    let valid = add(&mut ledger, "held-out rows", 200..300);
    let fit_x = add(&mut ledger, "rows the root mechanism was fitted on", 400..500);
    let overlap_valid = add(&mut ledger, "rows overlapping the held-out rows", 250..350);
    let overlap_fit = add(&mut ledger, "rows overlapping both fits", 50..150);
    Fixture { fit_x, ledger, fit0, fit1, valid, overlap_valid, overlap_fit }
}

/// Linear Y mechanism with diagonal uncertainty on the intercept and slope.
pub(super) fn with_uncertainty(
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
        &[("X", slope)],
        artifact,
        evidence,
        Some(diagonal(&[
            (ParameterTerm::Intercept, variance),
            (ParameterTerm::Coefficient("X".into()), variance),
        ])),
    )
}

/// The session and the two alternative candidates of slopes of `Y` on `X`.
pub(super) fn stack_parts(
    fx: &Fixture,
    slopes: (f64, f64),
    uncertainty: Option<f64>,
) -> (MechanismRevisionSession, Vec<StackCandidate>) {
    let build = |slope: f64, artifact: &str, evidence: SourceId| match uncertainty {
        Some(variance) => with_uncertainty(slope, 0.0, variance, "pop", artifact, evidence),
        None => linear("Y", "pop", 0.0, &[("X", slope)], artifact, evidence, None),
    };
    let composition = StudyBuilder::mechanism_composition(
        request(
            vec![
                linear("X", "pop", 0.0, &[], "fit:X", fx.fit_x, None),
                build(slopes.0, "fit:Y", fx.fit0),
            ],
            "pop",
        ),
        &ctx(),
    )
    .unwrap();
    let mut session = MechanismRevisionSession::introduce(composition).unwrap();
    let alt = session
        .add_alternative("Y", build(slopes.1, "fit:Y:alt", fx.fit1), &RevisionOptions::default())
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
pub(super) fn stack_slopes(
    fx: &Fixture,
    slopes: (f64, f64),
    uncertainty: Option<f64>,
    ys: Vec<f64>,
) -> facade::StackedMechanismComposition {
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
