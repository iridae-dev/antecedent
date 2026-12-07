//! Hand-computed oracles for the stacked mechanism composition: the stacking weights of
//! alternative compositions on held-out rows, the law of total variance of the stacked contrast,
//! the mixture-of-normals intervals, the exact finite distributions, the structural decision over
//! the stack, the value of information over its structures, the sealed artifact and its replay
//! refusals, and the refusals that guard the stack. Each expectation is arithmetic or a closed
//! form written in the test.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::mechanism_composition::CompositionQueryWire;
use antecedent::analysis::mechanism_revision::{
    CandidateDependence, ConsumedRevisionPayload, FiniteValidationRows, StackedQueryWire,
    consume_mechanism_revision_artifact,
};
use antecedent::{
    DependenceInput, EvidenceLedgerSession, MechanismCompositionRequest, MechanismInput,
    MechanismRevisionSession, MechanismSource, RevisionOptions, StackCandidate, StackValidation,
    StackingConfig, StudyBuilder,
};
use antecedent_contract::evidence_ledger::{
    ObservationId, SourceDeclaration, SourceId, SourceKind,
};
use antecedent_contract::mechanism_revision::{EvidenceMembership, EvidenceRole};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_design::decision_structural::{AtomEvidence, StructuralVerdict};
use antecedent_design::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::mechanism_revision_artifact::{
    MechanismRevisionArtifactWire, RevisionPayloadWire, StackedResultWire,
    mechanism_revision_identity,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;
use antecedent_model::compose::{
    ContrastArm, Domain, MeanContrast, MechanismUncertainty, ParameterTerm, SampleTable,
    TabularRow, UncertaintyMeaning,
};

const TOL: f64 = 1e-9;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

fn near(a: f64, b: f64) {
    assert!((a - b).abs() <= TOL, "{a} vs {b}");
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!((a - b).abs() <= tolerance, "{a} vs {b} (tolerance {tolerance})");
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

/// A declared two-level table mechanism.
fn table(
    variable: &str,
    parents: &[&str],
    configurations: &[(&[&str], [f64; 2])],
    artifact: &str,
    evidence: SourceId,
) -> MechanismInput {
    let levels = vec!["0".to_owned(), "1".to_owned()];
    let categorical =
        |name: &str| ScientificQuantity { units: "category".into(), ..quantity(name, "pop") };
    MechanismInput {
        declaration: MechanismDeclaration {
            output: categorical(variable),
            parents: parents.iter().map(|p| categorical(p)).collect(),
            conditioning_variable_ids: parents.iter().map(|p| (*p).to_owned()).collect(),
            origin: MechanismOriginKind::Fitted,
            artifact_id: artifact.into(),
            evidence_id: evidence.to_hex(),
            latent_causes: Vec::new(),
        },
        source: MechanismSource::DeclaredTable {
            levels: levels.clone(),
            rows: configurations
                .iter()
                .map(|(config, p)| TabularRow {
                    parent_levels: parents
                        .iter()
                        .zip(config.iter())
                        .map(|(parent, level)| ((*parent).to_owned(), (*level).to_owned()))
                        .collect(),
                    probabilities: vec![("0".to_owned(), p[0]), ("1".to_owned(), p[1])],
                })
                .collect(),
        },
        output_support: Domain::Levels(levels.clone()),
        parent_domains: parents
            .iter()
            .map(|p| ((*p).to_owned(), Domain::Levels(levels.clone())))
            .collect(),
        uncertainty: None,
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
    fit2: SourceId,
    valid: SourceId,
    overlap_fit: SourceId,
    overlap_valid: SourceId,
    opaque: SourceId,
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
    let fit2 = add(&mut ledger, "third population rows", 400..500);
    let overlap_valid = add(&mut ledger, "rows overlapping the held-out rows", 250..350);
    // A source whose rows were never declared: its overlap with anything cannot be decided.
    let opaque = ledger
        .add_source(SourceDeclaration::new("rows never listed", SourceKind::ObservationSet))
        .unwrap();
    Fixture { ledger, fit0, fit1, fit2, valid, overlap_fit, overlap_valid, opaque }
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

/// The standard normal distribution function by Simpson's rule on its density.
fn norm_cdf(x: f64) -> f64 {
    let n = 2000;
    let a = x.abs();
    let h = a / f64::from(n);
    let mut sum = phi(0.0) + phi(a);
    for i in 1..n {
        sum += phi(f64::from(i) * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
    }
    0.5 + x.signum() * sum * h / 3.0
}

/// The distribution function of a mixture of `(weight, mean, sd)` normals.
fn mixture_cdf(components: &[(f64, f64, f64)], x: f64) -> f64 {
    components.iter().map(|&(w, m, s)| w * norm_cdf((x - m) / s)).sum()
}

/// The quantile of the mixture by bisection on its distribution function.
fn mixture_quantile(components: &[(f64, f64, f64)], p: f64) -> f64 {
    let (mut lo, mut hi) = (-30.0, 30.0);
    for _ in 0..70 {
        let mid = 0.5 * (lo + hi);
        if mixture_cdf(components, mid) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn rows_of(ys: &[f64]) -> SampleTable {
    SampleTable {
        variables: vec!["X".into(), "Y".into()],
        columns: vec![vec![1.0; ys.len()], ys.to_vec()],
    }
}

fn replicate_rows(stacked: &antecedent::StackedMechanismComposition) -> Vec<Vec<f64>> {
    let bootstrap = stacked.weights().bootstrap().expect("the stack carries replicates");
    (0..bootstrap.replicates()).map(|i| bootstrap.replicate(i).unwrap().to_vec()).collect()
}

fn sample_variance(values: &[f64]) -> f64 {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (values.len() - 1) as f64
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

/// A stack and what it was built from.
struct Built {
    session: MechanismRevisionSession,
    candidates: Vec<StackCandidate>,
    stacked: antecedent::StackedMechanismComposition,
}

/// A stack of linear-Gaussian candidates `Y = slope * X + N(0, 1)`, labelled `c0`, `c1`, ...,
/// on validation rows at `x = 1`. With `uncertain`, candidate `k` reports the parameter
/// variances `(var intercept, var coefficient)` of `VARIANCES[k]` (and the root one of 0.02), so
/// its contrast `E[Y | do(X = 1)]` has delta-method variance `var intercept + var coefficient`.
fn gaussian_stack(
    fx: &Fixture,
    slopes: &[f64],
    uncertain: bool,
    ys: &[f64],
    replicates: usize,
    seed: u64,
) -> Built {
    const VARIANCES: [(f64, f64); 3] = [(0.01, 0.03), (0.02, 0.14), (0.03, 0.05)];
    let evidence = [fx.fit0, fx.fit1, fx.fit2];
    let mechanism = |index: usize, artifact: &str| {
        let (intercept_variance, coefficient_variance) = VARIANCES[index];
        let law = uncertain.then(|| {
            diagonal(&[
                (ParameterTerm::Intercept, intercept_variance),
                (ParameterTerm::Coefficient("X".into()), coefficient_variance),
            ])
        });
        linear("Y", "pop", 0.0, 1.0, &[("X", slopes[index])], artifact, evidence[index], law)
    };
    let root = linear(
        "X",
        "pop",
        0.0,
        1.0,
        &[],
        "fit:X",
        fx.fit0,
        uncertain.then(|| diagonal(&[(ParameterTerm::Intercept, 0.02)])),
    );
    let composition = StudyBuilder::mechanism_composition(
        request(vec![root, mechanism(0, "fit:Y")], "pop"),
        &ctx(),
    )
    .unwrap();
    let mut session = MechanismRevisionSession::introduce(composition).unwrap();
    let current = session.version_of("Y").unwrap();
    let mut alternatives = Vec::new();
    for index in 1..slopes.len() {
        let report = session
            .add_alternative(
                "Y",
                mechanism(index, &format!("fit:Y:alternative{index}")),
                &RevisionOptions::default(),
            )
            .unwrap();
        alternatives.push(report.versions()[0]);
    }
    let mut candidates = vec![StackCandidate {
        label: "c0".into(),
        composition: session.composition().unwrap().clone(),
        version: Some(current),
    }];
    for (offset, version) in alternatives.iter().enumerate() {
        candidates.push(StackCandidate {
            label: format!("c{}", offset + 1),
            composition: session.composition_with(&[*version], &ctx()).unwrap(),
            version: Some(*version),
        });
    }
    let stacked = session
        .stack(
            candidates.clone(),
            StackValidation::Gaussian(rows_of(ys)),
            vec![
                EvidenceMembership::new(
                    EvidenceRole::Fit,
                    evidence[..slopes.len()].iter().copied(),
                ),
                EvidenceMembership::new(EvidenceRole::Validation, [fx.valid]),
            ],
            &fx.ledger,
            StackingConfig::new(replicates, seed),
            &ctx(),
        )
        .unwrap();
    Built { session, candidates, stacked }
}

/// A stack of two finite candidates over `X` (fair) and `Y | X`: candidate `A` copies `X` into
/// `Y` with probability 0.8 and candidate `B` flips it with probability 0.8. `rows` are the
/// held-out `(x, y)` levels.
fn finite_stack(fx: &Fixture, rows: &[(&str, &str)], replicates: usize, seed: u64) -> Built {
    let fair = || table("X", &[], &[(&[], [0.5, 0.5])], "fit:X", fx.fit0);
    let copies = |artifact: &str, evidence| {
        table("Y", &["X"], &[(&["0"], [0.8, 0.2]), (&["1"], [0.2, 0.8])], artifact, evidence)
    };
    let flips = |artifact: &str, evidence| {
        table("Y", &["X"], &[(&["0"], [0.2, 0.8]), (&["1"], [0.8, 0.2])], artifact, evidence)
    };
    let mut composition_request = request(vec![fair(), copies("fit:Y", fx.fit0)], "pop");
    composition_request.admit_declared_mechanisms = true;
    let composition = StudyBuilder::mechanism_composition(composition_request, &ctx()).unwrap();
    let mut session = MechanismRevisionSession::introduce(composition).unwrap();
    let current = session.version_of("Y").unwrap();
    let alt = session
        .add_alternative("Y", flips("fit:Y:flipped", fx.fit1), &RevisionOptions::default())
        .unwrap()
        .versions()[0];
    let candidates = vec![
        StackCandidate {
            label: "A".into(),
            composition: session.composition().unwrap().clone(),
            version: Some(current),
        },
        StackCandidate {
            label: "B".into(),
            composition: session.composition_with(&[alt], &ctx()).unwrap(),
            version: Some(alt),
        },
    ];
    let validation = FiniteValidationRows::new(
        vec!["X".into(), "Y".into()],
        rows.iter().map(|(x, y)| vec![(*x).to_owned(), (*y).to_owned()]).collect(),
    )
    .unwrap();
    let stacked = session
        .stack(
            candidates.clone(),
            StackValidation::Finite(validation),
            vec![
                EvidenceMembership::new(EvidenceRole::Fit, [fx.fit0, fx.fit1]),
                EvidenceMembership::new(EvidenceRole::Validation, [fx.valid]),
            ],
            &fx.ledger,
            StackingConfig::new(replicates, seed),
            &ctx(),
        )
        .unwrap();
    Built { session, candidates, stacked }
}

// ------------------------------------------------------------------------------ weights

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
fn three_candidates_stack_to_the_weights_that_satisfy_the_optimality_conditions() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_stacked_composition");
    let fx = fixture();
    let slopes = [1.0, 0.0, -1.0];
    let ys = [1.0, 0.2, -0.6, 0.9, 0.0];
    let built = gaussian_stack(&fx, &slopes, false, &ys, 0, 1);
    let stacked = &built.stacked;
    assert_eq!(stacked.labels(), vec!["c0", "c1", "c2"]);
    let weights = stacked.weights().weights().to_vec();
    assert_eq!(weights.len(), 3);
    near(weights.iter().sum::<f64>(), 1.0);
    // The objective sum_i ln(sum_k w_k p_ik) is concave on the simplex, so w maximizes it
    // exactly when g_k = mean_i p_ik / sum_j w_j p_ij equals 1 where w_k > 0 and is at most 1
    // elsewhere. At x = 1 the held-out density of row i under candidate k is phi(y_i - s_k)
    // times a factor shared by every candidate, which cancels.
    for k in 0..3 {
        let g: f64 = ys
            .iter()
            .map(|y| {
                let p = |j: usize| phi(y - slopes[j]);
                p(k) / (0..3).map(|j| weights[j] * p(j)).sum::<f64>()
            })
            .sum::<f64>()
            / ys.len() as f64;
        if weights[k] > 1e-6 {
            close(g, 1.0, 1e-4);
        } else {
            assert!(g <= 1.0 + 1e-4, "{g}");
        }
    }
    // The stacked contrast and law carry every candidate.
    near(
        stacked.mixture_mean_contrast(&at_one()).unwrap(),
        weights[0] * 1.0 + weights[1] * 0.0 + weights[2] * -1.0,
    );
    let mixture = stacked.outcome_mixture(&[("X", 1.0)], "Y").unwrap();
    assert_eq!(mixture.components().len(), 3);
    for (k, component) in mixture.components().iter().enumerate() {
        near(component.0, weights[k]);
        near(component.1, slopes[k]);
        near(component.2, 1.0);
    }
    // Three structures are three atoms with the stacking weights as probabilities.
    let evidence = || {
        vec![
            AtomEvidence::Evaluated(law(5.0, 3.0)),
            AtomEvidence::Evaluated(law(1.0, 4.0)),
            AtomEvidence::Evaluated(law(2.0, 2.0)),
        ]
    };
    let atoms = stacked.structural_atoms(evidence()).unwrap();
    assert_eq!(atoms.iter().map(|a| a.id.as_str()).collect::<Vec<_>>(), ["c0", "c1", "c2"]);
    for (atom, w) in atoms.iter().zip(&weights) {
        near(atom.probability.unwrap(), *w);
    }
    let result = stacked.decide(&contract(), evidence()).unwrap();
    let a_value = 5.0 * weights[0] + 1.0 * weights[1] + 2.0 * weights[2];
    let b_value = 3.0 * weights[0] + 4.0 * weights[1] + 2.0 * weights[2];
    near(result.actions[0].weighted_value.unwrap(), a_value);
    near(result.actions[1].weighted_value.unwrap(), b_value);
    let best = if a_value > b_value { "A" } else { "B" };
    assert!(
        matches!(&result.verdict, StructuralVerdict::BayesChoice { action, .. } if action == best)
    );
}

// ------------------------------------------------------------------- bootstrap of the weights

#[test]
fn a_bootstrap_of_rows_that_all_favour_one_candidate_has_no_weight_variance() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_stacked_composition");
    let fx = fixture();
    // Every held-out row (x = 1, y = 1) is explained better by the positive slope, so every
    // reweighting of the rows has the same optimum at the boundary: w = (1, 0). The weight
    // variance of the stacked contrast is then zero and the within term is the positive
    // candidate's own variance 0.01 + 0.03, under either dependence assumption.
    let built = gaussian_stack(&fx, &[1.0, -1.0], true, &[1.0; 4], 40, 7);
    let stacked = &built.stacked;
    assert!(stacked.weights().weights()[0] > 1.0 - 1e-6);
    let replicates = replicate_rows(stacked);
    assert_eq!(replicates.len(), 40);
    for weights in &replicates {
        assert_eq!(weights.len(), 2);
        near(weights.iter().sum::<f64>(), 1.0);
        assert!(weights[0] > 1.0 - 1e-6, "{weights:?}");
    }
    for dependence in
        [CandidateDependence::DeclaredIndependent, CandidateDependence::AssumptionFreeBound]
    {
        let u = stacked.mean_contrast_uncertainty(&at_one(), dependence).unwrap();
        close(u.point(), 1.0, 1e-5);
        close(u.within_variance(), 0.04, 1e-5);
        assert!(u.weight_variance() < 1e-9, "{}", u.weight_variance());
        close(u.variance(), 0.04, 1e-5);
        assert_eq!(u.replicates(), 40);
    }
}

#[test]
fn bootstrap_weights_follow_the_dirichlet_reweighting_of_two_rows() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_stacked_composition");
    let fx = fixture();
    // Rows y = (1, -1) at x = 1 under unit weights (a, 1 - a), a ~ Uniform(0, 1) (the Dirichlet
    // (1, 1) draw): maximizing a ln(w u + (1-w) v) + (1-a) ln(w v + (1-w) u) gives
    // w = (a u - (1-a) v) / (u - v) clipped to [0, 1], u = phi(0), v = phi(2). With
    // m = v / (u + v), w is 0 with probability m, 1 with probability m and otherwise uniform on
    // (0, 1), so E w = 1/2 and Var w = (1 - 2m) / 3 + m - 1/4.
    let (u, v) = (phi(0.0), phi(2.0));
    let m = v / (u + v);
    let expected_variance = (1.0 - 2.0 * m) / 3.0 + m - 0.25;
    let replicates_asked = 4000;
    let built = gaussian_stack(&fx, &[1.0, -1.0], false, &[1.0, -1.0], replicates_asked, 17);
    let first: Vec<f64> = replicate_rows(&built.stacked).iter().map(|w| w[0]).collect();
    assert_eq!(first.len(), replicates_asked);
    let mean = first.iter().sum::<f64>() / first.len() as f64;
    close(mean, 0.5, 0.03);
    close(sample_variance(&first), expected_variance, 0.02);
    let at_zero = first.iter().filter(|w| **w < 1e-3).count() as f64 / first.len() as f64;
    let at_top = first.iter().filter(|w| **w > 1.0 - 1e-3).count() as f64 / first.len() as f64;
    close(at_zero, m, 0.03);
    close(at_top, m, 0.03);

    // The draws are a function of the seed alone.
    let again = gaussian_stack(&fx, &[1.0, -1.0], false, &[1.0, -1.0], replicates_asked, 17);
    assert_eq!(
        replicate_rows(&built.stacked).iter().flatten().map(|w| w.to_bits()).collect::<Vec<_>>(),
        replicate_rows(&again.stacked).iter().flatten().map(|w| w.to_bits()).collect::<Vec<_>>()
    );
    let other = gaussian_stack(&fx, &[1.0, -1.0], false, &[1.0, -1.0], replicates_asked, 18);
    assert_ne!(replicate_rows(&built.stacked), replicate_rows(&other.stacked));
}

// -------------------------------------------------------------- uncertainty of the contrast

#[test]
fn the_contrast_uncertainty_is_the_law_of_total_variance_over_the_weight_replicates() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_stacked_composition");
    let fx = fixture();
    // c = (1, -1) at do(X = 1); the candidates' delta-method variances are the sums of the
    // reported parameter variances, V = (0.01 + 0.03, 0.02 + 0.14) = (0.04, 0.16).
    let built = gaussian_stack(&fx, &[1.0, -1.0], true, &[1.0, -1.0, 1.0], 50, 3);
    let stacked = &built.stacked;
    let replicates = replicate_rows(stacked);
    let r = replicates.len() as f64;
    assert_eq!(replicates.len(), 50);
    let (c, v) = ([1.0, -1.0], [0.04, 0.16]);
    let weights = stacked.weights().weights().to_vec();

    // Within term: mean over replicates of the variance given the weights; the weight term is
    // the sample variance over replicates of sum_k w_bk c_k.
    let draws: Vec<f64> = replicates.iter().map(|w| w[0] * c[0] + w[1] * c[1]).collect();
    let weight_variance = sample_variance(&draws);
    let point = weights[0] * c[0] + weights[1] * c[1];

    let independent = stacked
        .mean_contrast_uncertainty(&at_one(), CandidateDependence::DeclaredIndependent)
        .unwrap();
    // sum_k w_k^2 V_k per replicate.
    let within_independent =
        replicates.iter().map(|w| w[0] * w[0] * v[0] + w[1] * w[1] * v[1]).sum::<f64>() / r;
    close(independent.point(), point, 1e-12);
    close(independent.within_variance(), within_independent, 1e-10);
    close(independent.weight_variance(), weight_variance, 1e-10);
    close(independent.variance(), within_independent + weight_variance, 1e-10);
    close(independent.standard_error(), (within_independent + weight_variance).sqrt(), 1e-10);
    assert_eq!(independent.replicates(), 50);
    assert_eq!(independent.dependence(), CandidateDependence::DeclaredIndependent);
    close(independent.candidate_points()[0], 1.0, 1e-12);
    close(independent.candidate_points()[1], -1.0, 1e-12);
    close(independent.candidate_variances()[0], 0.04, 1e-12);
    close(independent.candidate_variances()[1], 0.16, 1e-12);

    let bound = stacked
        .mean_contrast_uncertainty(&at_one(), CandidateDependence::AssumptionFreeBound)
        .unwrap();
    // (sum_k w_k sd_k)^2 per replicate, with sd = (0.2, 0.4).
    let within_bound = replicates
        .iter()
        .map(|w| {
            let s = w[0] * 0.2 + w[1] * 0.4;
            s * s
        })
        .sum::<f64>()
        / r;
    close(bound.within_variance(), within_bound, 1e-10);
    close(bound.weight_variance(), weight_variance, 1e-10);
    close(bound.variance(), within_bound + weight_variance, 1e-10);
    assert!(bound.variance() >= independent.variance());
    assert_eq!(bound.dependence(), CandidateDependence::AssumptionFreeBound);
}

#[test]
fn without_replicates_the_contrast_variance_is_the_point_weight_combination() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_stacked_composition");
    let fx = fixture();
    let (u, v) = (phi(0.0), phi(2.0));
    let w0 = (2.0 * u - v) / (3.0 * (u - v));
    let w1 = 1.0 - w0;
    let built = gaussian_stack(&fx, &[1.0, -1.0], true, &[1.0, -1.0, 1.0], 0, 3);
    let independent = built
        .stacked
        .mean_contrast_uncertainty(&at_one(), CandidateDependence::DeclaredIndependent)
        .unwrap();
    // w0^2 * 0.04 + w1^2 * 0.16, with no weight term and no replicates.
    close(independent.variance(), w0 * w0 * 0.04 + w1 * w1 * 0.16, 1e-5);
    assert!(independent.weight_variance().abs() < 1e-15);
    assert_eq!(independent.replicates(), 0);
    let bound = built
        .stacked
        .mean_contrast_uncertainty(&at_one(), CandidateDependence::AssumptionFreeBound)
        .unwrap();
    let s = w0 * 0.2 + w1 * 0.4;
    close(bound.variance(), s * s, 1e-5);

    // A candidate that reports no parameter law leaves the claim unmade.
    let plain = gaussian_stack(&fx, &[1.0, -1.0], false, &[1.0, -1.0, 1.0], 0, 3);
    assert!(
        plain
            .stacked
            .mean_contrast_uncertainty(&at_one(), CandidateDependence::AssumptionFreeBound)
            .is_err()
    );
}

// ------------------------------------------------------------------- intervals and sampling

#[test]
fn the_outcome_and_contrast_intervals_are_the_quantiles_of_the_stacked_mixtures() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_stacked_composition");
    let fx = fixture();
    let built = gaussian_stack(&fx, &[1.0, -1.0], true, &[1.0, -1.0, 1.0], 20, 3);
    let stacked = &built.stacked;
    let (u, v) = (phi(0.0), phi(2.0));
    let expected_w0 = (2.0 * u - v) / (3.0 * (u - v));
    let weights = stacked.weights().weights().to_vec();
    close(weights[0], expected_w0, 1e-5);

    // The law of Y under do(X = 1): N(1, 1) with weight w0 and N(-1, 1) with weight w1.
    let outcome = [(weights[0], 1.0, 1.0), (weights[1], -1.0, 1.0)];
    let mixture = stacked.outcome_mixture(&[("X", 1.0)], "Y").unwrap();
    assert_eq!(mixture.components().len(), 2);
    for (found, expected) in mixture.components().iter().zip(&outcome) {
        near(found.0, expected.0);
        near(found.1, expected.1);
        near(found.2, expected.2);
    }
    near(mixture.mean(), weights[0] - weights[1]);
    // Within plus between: 1 + 4 w0 w1.
    near(mixture.variance(), 1.0 + 4.0 * weights[0] * weights[1]);
    for level in [0.5, 0.9] {
        let tail = 0.5 * (1.0 - level);
        let (lo, hi) = stacked.outcome_interval(&[("X", 1.0)], "Y", level).unwrap();
        close(lo, mixture_quantile(&outcome, tail), 1e-8);
        close(hi, mixture_quantile(&outcome, 1.0 - tail), 1e-8);
        close(mixture_cdf(&outcome, lo), tail, 1e-8);
        close(mixture_cdf(&outcome, hi), 1.0 - tail, 1e-8);
    }

    // The model-averaged contrast: N(1, 0.04) and N(-1, 0.16) with the same weights.
    let contrast = [(weights[0], 1.0, 0.2), (weights[1], -1.0, 0.4)];
    for level in [0.5, 0.9] {
        let tail = 0.5 * (1.0 - level);
        let (lo, hi) = stacked.contrast_interval(&at_one(), level).unwrap();
        close(lo, mixture_quantile(&contrast, tail), 1e-8);
        close(hi, mixture_quantile(&contrast, 1.0 - tail), 1e-8);
    }

    // A level outside (0, 1) and an unknown outcome are refused.
    let refusal = stacked.outcome_interval(&[("X", 1.0)], "Y", 1.0).unwrap_err();
    assert!(
        details(&refusal)
            .contains(&antecedent_core::reason_details::mechanism_revision::REQUEST_UNSUPPORTED)
    );
    assert!(stacked.outcome_interval(&[("X", 1.0)], "missing", 0.9).is_err());
    assert!(stacked.contrast_interval(&at_one(), 0.0).is_err());
}

#[test]
fn sampling_the_stack_draws_from_the_mixture_and_degenerate_weights_reproduce_a_candidate() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_stacked_composition");
    let fx = fixture();
    let column = |table: &SampleTable, name: &str| -> Vec<f64> {
        let at = table.variables.iter().position(|v| v == name).unwrap();
        table.columns[at].clone()
    };

    // Rows that all favour the positive slope put the whole weight on it: the draws are that
    // candidate's own draws, N(1, 1) for Y at x = 1.
    let degenerate = gaussian_stack(&fx, &[1.0, -1.0], false, &[1.0; 8], 0, 1);
    assert!(degenerate.stacked.weights().weights()[0] > 1.0 - 1e-6);
    let drawn = degenerate.stacked.sample(&[("X", 1.0)], 64, &ctx()).unwrap();
    let candidate = degenerate.candidates[0].composition.sample(&[("X", 1.0)], 64, &ctx()).unwrap();
    assert_eq!(drawn, candidate);
    let many = degenerate.stacked.sample(&[("X", 1.0)], 4000, &ctx()).unwrap();
    assert!(column(&many, "X").iter().all(|x| (*x - 1.0).abs() < 1e-15));
    let y = column(&many, "Y");
    close(y.iter().sum::<f64>() / y.len() as f64, 1.0, 0.1);
    close(sample_variance(&y), 1.0, 0.15);
    let again = degenerate.stacked.sample(&[("X", 1.0)], 4000, &ctx()).unwrap();
    assert_eq!(many, again);
    assert!(degenerate.stacked.sample(&[("X", 1.0)], 0, &ctx()).is_err());

    // Equal weights draw from the equal mixture of N(1, 1) and N(-1, 1): mean 0, variance 2.
    let balanced = gaussian_stack(&fx, &[1.0, -1.0], false, &[1.0, -1.0], 0, 1);
    let y = column(&balanced.stacked.sample(&[("X", 1.0)], 4000, &ctx()).unwrap(), "Y");
    close(y.iter().sum::<f64>() / y.len() as f64, 0.0, 0.12);
    close(sample_variance(&y), 2.0, 0.25);
}

// ---------------------------------------------------------------------------- finite stacks

#[test]
fn a_finite_stack_has_the_exact_mixture_distribution_and_event_probability() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_stacked_composition");
    let fx = fixture();
    // The density of row (x, y) is 0.5 * P(y | x): candidate A gives 0.8 to a copy and 0.2 to a
    // flip, candidate B the reverse. Rows (1,1), (0,0), (1,0) are two copies and one flip, so
    // with u = 0.8, v = 0.2 the optimum of 2 ln(w u + (1-w) v) + ln(w v + (1-w) u) is
    // w = (2u - v) / (3 (u - v)) = 7/9.
    let rows = [("1", "1"), ("0", "0"), ("1", "0")];
    let built = finite_stack(&fx, &rows, 30, 4);
    let stacked = &built.stacked;
    let weights = stacked.weights().weights().to_vec();
    close(weights[0], 7.0 / 9.0, 1e-5);
    near(weights[1], 1.0 - weights[0]);

    // do(X = 1): P(Y = 1) is 0.8 under A and 0.2 under B.
    let candidate_levels = [[0.2, 0.8], [0.8, 0.2]];
    let distribution = stacked.outcome_distribution(&[("X", "1")], "Y", &ctx()).unwrap();
    assert_eq!(distribution.levels(), ["0".to_owned(), "1".to_owned()]);
    let p1 = weights[0] * 0.8 + weights[1] * 0.2;
    near(distribution.probabilities()[1], p1);
    near(distribution.probabilities()[0], 1.0 - p1);
    close(p1, 2.0 / 3.0, 1e-5);
    for (k, expected) in candidate_levels.iter().enumerate() {
        near(distribution.candidate_probabilities()[k][0], expected[0]);
        near(distribution.candidate_probabilities()[k][1], expected[1]);
    }
    // The weight variance of level 1 is the sample variance over replicates of
    // w_b0 * 0.8 + w_b1 * 0.2, and that of level 0 is the same by complement.
    let replicates = replicate_rows(stacked);
    let level_one: Vec<f64> = replicates.iter().map(|w| w[0] * 0.8 + w[1] * 0.2).collect();
    close(distribution.weight_variance()[1], sample_variance(&level_one), 1e-12);
    close(distribution.weight_variance()[0], sample_variance(&level_one), 1e-12);

    let event = stacked.event_probability(&[("X", "1")], &[("Y", "1")], &ctx()).unwrap();
    near(event.point(), p1);
    near(event.candidates()[0], 0.8);
    near(event.candidates()[1], 0.2);
    close(event.weight_variance(), sample_variance(&level_one), 1e-12);
    close(event.weight_standard_error(), sample_variance(&level_one).sqrt(), 1e-12);
    // A conjunction of two levels: P(X = 1, Y = 1) with nothing intervened is 0.5 * P(Y = 1 | X = 1)
    // under each candidate, so 0.5 * p1 for the mixture.
    let joint = stacked.event_probability(&[], &[("X", "1"), ("Y", "1")], &ctx()).unwrap();
    near(joint.point(), 0.5 * p1);

    // A query of the other family is refused with the request detail.
    for refusal in [
        stacked.mixture_mean_contrast(&at_one()).unwrap_err(),
        stacked.outcome_interval(&[("X", 1.0)], "Y", 0.9).unwrap_err(),
        stacked.sample(&[("X", 1.0)], 4, &ctx()).unwrap_err(),
    ] {
        assert!(
            details(&refusal).contains(
                &antecedent_core::reason_details::mechanism_revision::REQUEST_UNSUPPORTED
            )
        );
    }
    let gaussian = gaussian_stack(&fx, &[1.0, -1.0], false, &[1.0, -1.0], 0, 1);
    let refusal = gaussian.stacked.outcome_distribution(&[("X", "1")], "Y", &ctx()).unwrap_err();
    assert!(
        details(&refusal)
            .contains(&antecedent_core::reason_details::mechanism_revision::REQUEST_UNSUPPORTED)
    );
}

// ------------------------------------------------------------------------------- decisions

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
fn the_stack_decides_over_its_structures_with_the_weights_as_probabilities() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_stacked_composition");
    let fx = fixture();
    let (u, v) = (phi(0.0), phi(2.0));
    let w = (2.0 * u - v) / (3.0 * (u - v));
    let stacked = stack_two(&fx, vec![1.0, -1.0, 1.0], fx.valid).unwrap();
    let weights = stacked.weights().weights().to_vec();

    // Atoms are the candidates, in order, each with its stacking weight as its probability;
    // an evidence list of another length than the candidates is refused.
    let atoms = stacked
        .structural_atoms(vec![
            AtomEvidence::Evaluated(law(5.0, 3.0)),
            AtomEvidence::Evaluated(law(1.0, 4.0)),
        ])
        .unwrap();
    assert_eq!(atoms.len(), 2);
    assert_eq!(atoms[0].id, "positive");
    assert_eq!(atoms[1].id, "negative");
    near(atoms[0].probability.unwrap(), weights[0]);
    near(atoms[1].probability.unwrap(), weights[1]);
    let refusal =
        stacked.structural_atoms(vec![AtomEvidence::Evaluated(law(5.0, 3.0))]).unwrap_err();
    assert!(
        details(&refusal)
            .contains(&antecedent_core::reason_details::mechanism_revision::REQUEST_UNSUPPORTED)
    );

    // The weighted value of an action is the weight-weighted mean of its value under each
    // structure: A pays (5, 1) and B pays (3, 4).
    let result = stacked
        .decide(
            &contract(),
            vec![AtomEvidence::Evaluated(law(5.0, 3.0)), AtomEvidence::Evaluated(law(1.0, 4.0))],
        )
        .unwrap();
    near(result.actions[0].weighted_value.unwrap(), 5.0 * weights[0] + 1.0 * (1.0 - weights[0]));
    near(result.actions[1].weighted_value.unwrap(), 3.0 * weights[0] + 4.0 * (1.0 - weights[0]));
    close(result.actions[0].weighted_value.unwrap(), 5.0 * w + 1.0 * (1.0 - w), 1e-4);
    close(result.actions[1].weighted_value.unwrap(), 3.0 * w + 4.0 * (1.0 - w), 1e-4);
    // A beats B exactly when 5w + 1 - w > 3w + 4 - 4w, that is for w > 3/5; w is about 0.72.
    assert!(w > 0.6);
    assert!(
        matches!(&result.verdict, StructuralVerdict::BayesChoice { action, .. } if action == "A")
    );
}

// --------------------------------------------------------------------------- the artifact

fn mixture_query() -> StackedQueryWire {
    StackedQueryWire::MixtureMeanContrast {
        outcome: "Y".into(),
        arms: vec![(1.0, vec![("X".into(), 1.0)])],
    }
}

#[test]
fn a_gaussian_stack_seals_into_an_artifact_that_replays_bit_for_bit() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_stacked_composition");
    let fx = fixture();
    let built = gaussian_stack(&fx, &[1.0, -1.0], true, &[1.0, -1.0, 1.0], 30, 9);
    let stacked = &built.stacked;
    let weights = stacked.weights().weights().to_vec();
    let bits = |values: &[f64]| values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let consume = |query: StackedQueryWire| {
        let export = stacked.export(query, &ctx()).unwrap();
        let consumed = consume_mechanism_revision_artifact(
            &export.bytes,
            Some(&export.premises_digest),
            Some(&fx.ledger),
            &ctx(),
        )
        .unwrap();
        assert_eq!(consumed.premises_digest, export.premises_digest);
        let ConsumedRevisionPayload::Stacked { family, weights: replayed, result } =
            consumed.payload
        else {
            panic!("a stacked payload");
        };
        assert_eq!(family, "linear_gaussian");
        assert_eq!(bits(&replayed), bits(&weights));
        result
    };

    let StackedResultWire::Scalar { point_bits } = consume(mixture_query()) else {
        panic!("a scalar")
    };
    assert_eq!(point_bits, stacked.mixture_mean_contrast(&at_one()).unwrap().to_bits());
    near(f64::from_bits(point_bits), weights[0] - weights[1]);

    for dependence in
        [CandidateDependence::DeclaredIndependent, CandidateDependence::AssumptionFreeBound]
    {
        let result = consume(StackedQueryWire::MeanContrastUncertainty {
            outcome: "Y".into(),
            arms: vec![(1.0, vec![("X".into(), 1.0)])],
            dependence: dependence.label().to_owned(),
        });
        let StackedResultWire::Functional {
            point_bits,
            within_variance_bits,
            weight_variance_bits,
            variance_bits,
            replicates,
            dependence: label,
            candidate_point_bits,
            candidate_variance_bits,
            ..
        } = result
        else {
            panic!("a functional");
        };
        let expected = stacked.mean_contrast_uncertainty(&at_one(), dependence).unwrap();
        assert_eq!(point_bits, expected.point().to_bits());
        assert_eq!(within_variance_bits, expected.within_variance().to_bits());
        assert_eq!(weight_variance_bits, expected.weight_variance().to_bits());
        assert_eq!(variance_bits, expected.variance().to_bits());
        assert_eq!(replicates, 30);
        assert_eq!(label, dependence.label());
        assert_eq!(candidate_point_bits, bits(expected.candidate_points()));
        assert_eq!(candidate_variance_bits, bits(expected.candidate_variances()));
    }

    let outcome = [(weights[0], 1.0, 1.0), (weights[1], -1.0, 1.0)];
    let StackedResultWire::Interval { lower_bits, upper_bits } =
        consume(StackedQueryWire::OutcomeInterval {
            interventions: vec![("X".into(), 1.0)],
            outcome: "Y".into(),
            level: 0.9,
        })
    else {
        panic!("an interval")
    };
    let (lo, hi) = stacked.outcome_interval(&[("X", 1.0)], "Y", 0.9).unwrap();
    assert_eq!((lower_bits, upper_bits), (lo.to_bits(), hi.to_bits()));
    close(f64::from_bits(lower_bits), mixture_quantile(&outcome, 0.05), 1e-8);
    close(f64::from_bits(upper_bits), mixture_quantile(&outcome, 0.95), 1e-8);

    let StackedResultWire::Interval { lower_bits, upper_bits } =
        consume(StackedQueryWire::ContrastInterval {
            outcome: "Y".into(),
            arms: vec![(1.0, vec![("X".into(), 1.0)])],
            level: 0.8,
        })
    else {
        panic!("an interval")
    };
    let (lo, hi) = stacked.contrast_interval(&at_one(), 0.8).unwrap();
    assert_eq!((lower_bits, upper_bits), (lo.to_bits(), hi.to_bits()));
    let contrast = [(weights[0], 1.0, 0.2), (weights[1], -1.0, 0.4)];
    close(f64::from_bits(lower_bits), mixture_quantile(&contrast, 0.1), 1e-8);
    close(f64::from_bits(upper_bits), mixture_quantile(&contrast, 0.9), 1e-8);
}

#[test]
fn a_finite_stack_seals_into_an_artifact_that_replays_bit_for_bit() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_stacked_composition");
    let fx = fixture();
    let built = finite_stack(&fx, &[("1", "1"), ("0", "0"), ("1", "0")], 25, 4);
    let stacked = &built.stacked;
    let bits = |values: &[f64]| values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let consume = |query: StackedQueryWire| {
        let export = stacked.export(query, &ctx()).unwrap();
        let consumed = consume_mechanism_revision_artifact(
            &export.bytes,
            Some(&export.premises_digest),
            Some(&fx.ledger),
            &ctx(),
        )
        .unwrap();
        let ConsumedRevisionPayload::Stacked { family, weights, result } = consumed.payload else {
            panic!("a stacked payload");
        };
        assert_eq!(family, "finite");
        assert_eq!(bits(&weights), bits(stacked.weights().weights()));
        result
    };

    let StackedResultWire::FiniteDistribution {
        levels,
        probability_bits,
        weight_variance_bits,
        candidate_probability_bits,
    } = consume(StackedQueryWire::FiniteOutcomeDistribution {
        interventions: vec![("X".into(), "1".into())],
        outcome: "Y".into(),
    })
    else {
        panic!("a distribution")
    };
    let expected = stacked.outcome_distribution(&[("X", "1")], "Y", &ctx()).unwrap();
    assert_eq!(levels, expected.levels());
    assert_eq!(probability_bits, bits(expected.probabilities()));
    assert_eq!(weight_variance_bits, bits(expected.weight_variance()));
    assert_eq!(
        candidate_probability_bits,
        expected.candidate_probabilities().iter().map(|p| bits(p)).collect::<Vec<_>>()
    );

    let StackedResultWire::Event { point_bits, weight_variance_bits, candidate_bits } =
        consume(StackedQueryWire::EventProbability {
            interventions: vec![("X".into(), "1".into())],
            event: vec![("Y".into(), "1".into())],
        })
    else {
        panic!("an event")
    };
    let expected = stacked.event_probability(&[("X", "1")], &[("Y", "1")], &ctx()).unwrap();
    assert_eq!(point_bits, expected.point().to_bits());
    assert_eq!(weight_variance_bits, expected.weight_variance().to_bits());
    assert_eq!(candidate_bits, bits(expected.candidates()));
    close(f64::from_bits(candidate_bits[0]), 0.8, 1e-12);
    close(f64::from_bits(candidate_bits[1]), 0.2, 1e-12);
}

#[test]
fn a_tampered_or_mismatched_stacked_artifact_is_refused_by_name() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_stacked_composition");
    use antecedent_core::reason_details::mechanism_revision as detail;
    let fx = fixture();
    let built = gaussian_stack(&fx, &[1.0, -1.0], false, &[1.0, -1.0, 1.0], 10, 9);
    let export = built.stacked.export(mixture_query(), &ctx()).unwrap();
    let consume = |bytes: &[u8], digest: Option<&str>| {
        consume_mechanism_revision_artifact(bytes, digest, Some(&fx.ledger), &ctx())
    };
    consume(&export.bytes, Some(&export.premises_digest)).expect("the sealed artifact replays");

    // A retained digest that is not the artifact's is a premises mismatch.
    let refusal = consume(&export.bytes, Some(&"0".repeat(64))).unwrap_err();
    assert_eq!(details(&refusal), vec![detail::ARTIFACT_PREMISES_MISMATCH]);

    // The digest of another query's artifact is not this artifact's either.
    let other = built
        .stacked
        .export(
            StackedQueryWire::OutcomeInterval {
                interventions: vec![("X".into(), 1.0)],
                outcome: "Y".into(),
                level: 0.9,
            },
            &ctx(),
        )
        .unwrap();
    assert_ne!(other.premises_digest, export.premises_digest);
    let refusal = consume(&export.bytes, Some(&other.premises_digest)).unwrap_err();
    assert_eq!(details(&refusal), vec![detail::ARTIFACT_PREMISES_MISMATCH]);

    // An edited premise that is not resealed fails the digest.
    let mut wire = MechanismRevisionArtifactWire::decode(&export.bytes).unwrap();
    let RevisionPayloadWire::Stacked { premises, .. } = &mut wire.payload else {
        panic!("a stacked payload");
    };
    premises.weight_bits[0] ^= 1;
    let edited = wire.export().unwrap();
    let refusal = consume(&edited, None).unwrap_err();
    assert_eq!(details(&refusal), vec![detail::ARTIFACT_PREMISES_MISMATCH]);

    // Resealed, the weights no longer replay from the validation densities.
    wire.premises_digest = mechanism_revision_identity(
        &wire.lineage,
        &wire.lineage_identity,
        &wire.memberships,
        &wire.payload,
    )
    .unwrap();
    let resealed = wire.export().unwrap();
    let refusal = consume(&resealed, None).unwrap_err();
    assert_eq!(details(&refusal), vec![detail::ARTIFACT_WEIGHTS_MISMATCH]);

    // A stored answer that is not the replayed one is a result mismatch: the answer is not a
    // premise, so the digest still holds.
    let mut wire = MechanismRevisionArtifactWire::decode(&export.bytes).unwrap();
    let RevisionPayloadWire::Stacked { result, .. } = &mut wire.payload else {
        panic!("a stacked payload");
    };
    let StackedResultWire::Scalar { point_bits } = result else { panic!("a scalar") };
    *point_bits ^= 1;
    let refusal = consume(&wire.export().unwrap(), Some(&export.premises_digest)).unwrap_err();
    assert_eq!(details(&refusal), vec![detail::ARTIFACT_RESULT_MISMATCH]);

    // Damaged bytes do not decode or do not match their digest.
    let mut damaged = export.bytes.clone();
    let at = damaged.len() / 2;
    damaged[at] ^= 0xFF;
    let refusal = consume(&damaged, None).unwrap_err();
    assert!(
        details(&refusal).iter().all(|d| {
            [detail::ARTIFACT_UNREPLAYABLE, detail::ARTIFACT_PREMISES_MISMATCH].contains(d)
        }),
        "{:?}",
        details(&refusal)
    );

    // An artifact of another kind is named as such.
    let composition = prepared(1.0, fx.fit0)
        .export(
            CompositionQueryWire::GaussianInterventionLaw {
                interventions: vec![("X".into(), 1.0)],
                outcome: "Y".into(),
            },
            &ctx(),
        )
        .unwrap();
    let refusal = consume(&composition.bytes, None).unwrap_err();
    assert_eq!(details(&refusal), vec![detail::ARTIFACT_KIND_MISMATCH]);

    // The ledger is asked again: one that does not hold the sources refuses the memberships.
    let refusal = consume_mechanism_revision_artifact(
        &export.bytes,
        Some(&export.premises_digest),
        Some(&StudyBuilder::evidence_ledger()),
        &ctx(),
    )
    .unwrap_err();
    assert!(details(&refusal).contains(&detail::MEMBERSHIP_SOURCE_UNKNOWN));
}

// -------------------------------------------------------------------------------- refusals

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
fn stacking_refuses_unindependent_missing_or_undecidable_validation_evidence() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_stacked_composition");
    use antecedent_core::reason_details::mechanism_revision as detail;
    let fx = fixture();
    let built = gaussian_stack(&fx, &[1.0, -1.0], false, &[1.0, -1.0], 0, 1);
    let attempt = |memberships: Vec<EvidenceMembership>| {
        built
            .session
            .stack(
                built.candidates.clone(),
                StackValidation::Gaussian(rows_of(&[1.0, -1.0])),
                memberships,
                &fx.ledger,
                StackingConfig::new(0, 1),
                &ctx(),
            )
            .err()
            .expect("the memberships are refused before any weight is formed")
    };
    let fit = || EvidenceMembership::new(EvidenceRole::Fit, [fx.fit0, fx.fit1]);
    let validation = |source| EvidenceMembership::new(EvidenceRole::Validation, [source]);

    // No validation evidence declared.
    assert!(details(&attempt(vec![fit()])).contains(&detail::MEMBERSHIP_VALIDATION_MISSING));
    // Validation sharing rows with the selection evidence.
    let refusal = attempt(vec![
        fit(),
        EvidenceMembership::new(EvidenceRole::Selection, [fx.overlap_valid]),
        validation(fx.valid),
    ]);
    assert!(details(&refusal).contains(&detail::MEMBERSHIP_VALIDATION_OVERLAPS_SELECTION));
    // Validation sharing rows with the proposal evidence.
    let refusal = attempt(vec![
        fit(),
        EvidenceMembership::new(EvidenceRole::Proposal, [fx.overlap_valid]),
        validation(fx.valid),
    ]);
    assert!(details(&refusal).contains(&detail::MEMBERSHIP_VALIDATION_OVERLAPS_PROPOSAL));
    // Validation whose rows were never listed: independence cannot be decided and is not
    // assumed.
    let refusal = attempt(vec![fit(), validation(fx.opaque)]);
    assert!(details(&refusal).contains(&detail::MEMBERSHIP_VALIDATION_OVERLAP_UNKNOWN));
    // A source the ledger does not hold.
    let unknown = SourceId::from_hex(&"0".repeat(64)).unwrap();
    let refusal = attempt(vec![fit(), validation(unknown)]);
    assert!(details(&refusal).contains(&detail::MEMBERSHIP_SOURCE_UNKNOWN));
}

#[test]
fn stacking_refuses_invalid_candidates_and_invalid_validation_rows() {
    antecedent::evidence_unit!("capability", "structural.mechanism_revision_stacked_composition");
    use antecedent_core::reason_details::mechanism_revision as detail;
    let fx = fixture();
    let built = gaussian_stack(&fx, &[1.0, -1.0], false, &[1.0, -1.0], 0, 1);
    let memberships = || {
        vec![
            EvidenceMembership::new(EvidenceRole::Fit, [fx.fit0, fx.fit1]),
            EvidenceMembership::new(EvidenceRole::Validation, [fx.valid]),
        ]
    };
    let attempt = |candidates: Vec<StackCandidate>, validation: StackValidation| {
        built
            .session
            .stack(
                candidates,
                validation,
                memberships(),
                &fx.ledger,
                StackingConfig::new(0, 1),
                &ctx(),
            )
            .err()
            .expect("the stack is refused")
    };
    let good = || StackValidation::Gaussian(rows_of(&[1.0, -1.0]));

    // One candidate is not a stack.
    let refusal = attempt(built.candidates[..1].to_vec(), good());
    assert!(details(&refusal).contains(&detail::STACKING_CANDIDATES_INVALID));
    // Two candidates under one label.
    let mut repeated = built.candidates.clone();
    repeated[1].label = repeated[0].label.clone();
    let refusal = attempt(repeated, good());
    assert!(details(&refusal).contains(&detail::STACKING_CANDIDATES_INVALID));

    // Rows without the outcome column.
    let missing = SampleTable { variables: vec!["X".into()], columns: vec![vec![1.0, 1.0]] };
    let refusal = attempt(built.candidates.clone(), StackValidation::Gaussian(missing));
    assert!(details(&refusal).contains(&detail::STACKING_VALIDATION_INVALID));
    // A row that is not a finite number.
    let refusal =
        attempt(built.candidates.clone(), StackValidation::Gaussian(rows_of(&[1.0, f64::NAN])));
    assert!(details(&refusal).contains(&detail::STACKING_VALIDATION_INVALID));

    // A finite stack whose rows name a level the tables do not have.
    let finite = finite_stack(&fx, &[("1", "1"), ("0", "0")], 0, 1);
    let unknown_level =
        FiniteValidationRows::new(vec!["X".into(), "Y".into()], vec![vec!["1".into(), "2".into()]])
            .unwrap();
    let refusal = finite
        .session
        .stack(
            finite.candidates.clone(),
            StackValidation::Finite(unknown_level),
            memberships(),
            &fx.ledger,
            StackingConfig::new(0, 1),
            &ctx(),
        )
        .err()
        .expect("an unknown level is refused");
    assert!(details(&refusal).contains(&detail::STACKING_VALIDATION_INVALID));
}

// ------------------------------------------------------------------------------------- VOI

/// Value of information over the stacked structures against closed forms.
mod value_of_information {
    use std::sync::Arc;

    use antecedent::analysis::mechanism_revision::{
        StackedDecisionState, StackedPriorConfig, StackedWeightBasis, StateUncertainty,
    };
    use antecedent_design::evsi::{EvsiCandidate, EvsiRequest, StudyCostSpec};
    use antecedent_design::signal::{
        NativeBinomialSignal, NativeGaussianMeanSignal, SignalLimits, SignalProvider, SignalRequest,
    };
    use antecedent_design::{
        AffineUtility, CandidateDesign, DecisionPrior, DecisionProblem, DesignCost,
        DesignRankConfig, SamplingPlan,
    };

    use super::*;

    fn state_quantity(variable: &str) -> ScientificQuantity {
        ScientificQuantity {
            role: QuantityRole::Outcome,
            units: "dimensionless".into(),
            functional_id: "state".into(),
            ..quantity(variable, "target")
        }
    }

    fn study_request(provider: Arc<dyn SignalProvider>, n: u64) -> EvsiRequest {
        let signal_request = SignalRequest {
            candidate_id: "study".into(),
            prior_id: "stack".into(),
            state_quantity: state_quantity("theta"),
            observation_quantity: state_quantity("signal"),
            sample_size: n,
            rng_seed: 11,
            evidence_lineage: vec!["snapshot:a".into()],
            conditional_independence: "iid_given_state".into(),
            limits: SignalLimits::default(),
        };
        EvsiRequest {
            decision_contract_identity: "contract-1".into(),
            utility_unit: "utility".into(),
            action_ids: vec!["stay".into(), "treat".into()],
            candidates: vec![EvsiCandidate {
                semantic_id: "study".into(),
                design: CandidateDesign::IncreaseSamplingRate(SamplingPlan {
                    additional_samples: n,
                    cost: DesignCost::zero(),
                    tag: 0,
                }),
                signal_request,
                provider,
                cost: StudyCostSpec { amount: 0.0, unit: "utility".into() },
                reused_observation_ids: vec!["obs-future".into()],
            }],
            cost_map: None,
            require_net_value: false,
            prior_observation_ids: vec!["obs-prior".into()],
            rank_config: DesignRankConfig {
                min_batches: 4,
                max_batches: 4,
                batch_size: 4,
                rank_uncertainty_threshold: 0.0,
            },
            rng_seed: 5,
            mc_error_tolerance: 1e-3,
            tie_tolerance: 1e-12,
            max_candidates: 4,
        }
    }

    fn treat_problem(threshold: f64) -> DecisionProblem<usize, f64> {
        let utility = AffineUtility::new(vec![0.0, -threshold], vec![0.0, 1.0]).unwrap();
        DecisionProblem::new(vec![0, 1], Arc::new(utility), vec![])
    }

    fn event_state() -> StackedDecisionState {
        StackedDecisionState::EventProbability {
            interventions: vec![("X".into(), "1".into())],
            event: vec![("Y".into(), "1".into())],
        }
    }

    #[test]
    fn one_binomial_trial_over_a_finite_stack_has_the_closed_form_value() {
        antecedent::evidence_unit!(
            "capability",
            "structural.mechanism_revision_stacked_composition"
        );
        // The structures put P(Y = 1 | do(X = 1)) at p = (0.8, 0.2) with the stacking weights
        // (w, 1 - w) of the held-out rows; treating pays p - 1/2 and staying pays 0. With one
        // trial y: V_y(treat) = sum_k w_k P(y | p_k) (p_k - 1/2), and EVSI =
        // sum_y max(V_y, 0) - max(sum_k w_k (p_k - 1/2), 0); EVPI is
        // sum_k w_k max(p_k - 1/2, 0) - max(sum_k w_k (p_k - 1/2), 0).
        // Rows (1,1), (0,0), (1,0) fit w = 7/9; rows (1,1), (1,0) are symmetric and fit w = 1/2.
        let fx = fixture();
        let cases: [(&[(&str, &str)], f64); 2] =
            [(&[("1", "1"), ("0", "0"), ("1", "0")], 7.0 / 9.0), (&[("1", "1"), ("1", "0")], 0.5)];
        let p = [0.8, 0.2];
        for (rows, w) in cases {
            let built = finite_stack(&fx, rows, 0, 1);
            close(built.stacked.weights().weights()[0], w, 1e-5);
            let weights = [w, 1.0 - w];
            let value = |y: usize| -> f64 {
                (0..2)
                    .map(|k| {
                        let like = if y == 1 { p[k] } else { 1.0 - p[k] };
                        weights[k] * like * (p[k] - 0.5)
                    })
                    .sum()
            };
            let prior_value: f64 = (0..2).map(|k| weights[k] * (p[k] - 0.5)).sum();
            let expected = value(0).max(0.0) + value(1).max(0.0) - prior_value.max(0.0);
            let evpi = (0..2).map(|k| weights[k] * (p[k] - 0.5).max(0.0)).sum::<f64>()
                - prior_value.max(0.0);

            let result = built
                .stacked
                .value_of_information(
                    &event_state(),
                    StackedPriorConfig::new(1),
                    &treat_problem(0.5),
                    &study_request(Arc::new(NativeBinomialSignal), 1),
                    None,
                    &ctx(),
                )
                .unwrap();
            close(result.evsi("study").unwrap(), expected, 1e-5);
            close(result.report().candidates[0].evsi, expected, 1e-5);
            close(result.report().evpi, evpi, 1e-5);
            assert!(result.evsi("another study").is_none());

            // The belief the engine evaluated: one draw per structure, the structure's event
            // probability, with the stacking weights as masses.
            let prior = result.prior();
            assert_eq!(prior.labels(), vec!["A", "B"]);
            assert_eq!(prior.draws_per_structure(), 1);
            close(prior.structure_weights()[0], w, 1e-5);
            near(prior.states_of(0).unwrap()[0], 0.8);
            near(prior.states_of(1).unwrap()[0], 0.2);
            assert_eq!(prior.structure_of_row(1), Some("B"));
            let DecisionPrior::WeightedDraws { states, weights: masses } = prior.prior() else {
                panic!("weighted draws");
            };
            close(states[0], 0.8, 1e-12);
            close(states[1], 0.2, 1e-12);
            near(masses[0], prior.structure_weights()[0]);
            near(masses[1], prior.structure_weights()[1]);
        }
    }

    #[test]
    fn perfect_information_over_the_stack_is_the_closed_form_of_the_fitted_weights() {
        antecedent::evidence_unit!(
            "capability",
            "structural.mechanism_revision_stacked_composition"
        );
        let fx = fixture();
        let built = gaussian_stack(&fx, &[1.0, -1.0], false, &[1.0, -1.0, 1.0], 0, 3);
        // The fitted weight, as in the stacking oracle, and the structures' contrasts +1 / -1
        // with a payoff equal to the contrast (stay pays 0): perfect information is worth
        // E[max(theta, 0)] - max(E[theta], 0) = w - max(2w - 1, 0).
        let (u, v) = (phi(0.0), phi(2.0));
        let w = (2.0 * u - v) / (3.0 * (u - v));
        let expected = w - (2.0 * w - 1.0).max(0.0);
        let state = StackedDecisionState::MeanContrast {
            contrast: at_one(),
            uncertainty: StateUncertainty::PointOnly,
        };
        let value = built
            .stacked
            .value_of_information(
                &state,
                StackedPriorConfig::new(1),
                &treat_problem(0.0),
                &study_request(Arc::new(NativeGaussianMeanSignal::new(0.01).unwrap()), 1),
                None,
                &ctx(),
            )
            .unwrap();
        assert!(
            (value.report().evpi - expected).abs() < 1e-5,
            "{} vs {expected}",
            value.report().evpi
        );
        let evsi = value.evsi("study").unwrap();
        assert!(evsi >= 0.0 && evsi <= value.report().evpi + 1e-6, "{evsi}");
        assert_eq!(value.prior().labels(), vec!["c0", "c1"]);
        near(value.prior().states_of(0).unwrap()[0], 1.0);
        near(value.prior().states_of(1).unwrap()[0], -1.0);
    }

    #[test]
    fn the_decision_prior_takes_its_weights_and_draws_from_the_requested_basis() {
        antecedent::evidence_unit!(
            "capability",
            "structural.mechanism_revision_stacked_composition"
        );
        use antecedent_core::reason_details::mechanism_revision as detail;
        let fx = fixture();
        let built = gaussian_stack(&fx, &[1.0, -1.0], true, &[1.0, -1.0, 1.0], 12, 3);
        let stacked = &built.stacked;
        let point_state = StackedDecisionState::MeanContrast {
            contrast: at_one(),
            uncertainty: StateUncertainty::PointOnly,
        };
        let law_state = StackedDecisionState::MeanContrast {
            contrast: at_one(),
            uncertainty: StateUncertainty::DeclaredParameterLaw,
        };

        // The point weights, the mean of the replicates and one replicate.
        let replicates = replicate_rows(stacked);
        let point =
            stacked.decision_prior(&point_state, StackedPriorConfig::new(1), &ctx()).unwrap();
        for (found, expected) in point.structure_weights().iter().zip(stacked.weights().weights()) {
            near(*found, *expected);
        }
        let mean = stacked
            .decision_prior(
                &point_state,
                StackedPriorConfig::new(1).with_weights(StackedWeightBasis::ReplicateMean),
                &ctx(),
            )
            .unwrap();
        for k in 0..2 {
            near(
                mean.structure_weights()[k],
                replicates.iter().map(|w| w[k]).sum::<f64>() / replicates.len() as f64,
            );
        }
        let one = stacked
            .decision_prior(
                &point_state,
                StackedPriorConfig::new(1).with_weights(StackedWeightBasis::Replicate(2)),
                &ctx(),
            )
            .unwrap();
        near(one.structure_weights()[0], replicates[2][0]);
        near(one.structure_weights()[1], replicates[2][1]);
        let refusal = stacked
            .decision_prior(
                &point_state,
                StackedPriorConfig::new(1).with_weights(StackedWeightBasis::Replicate(12)),
                &ctx(),
            )
            .unwrap_err();
        assert!(details(&refusal).contains(&detail::REQUEST_UNSUPPORTED));
        let unreplicated = gaussian_stack(&fx, &[1.0, -1.0], true, &[1.0, -1.0], 0, 3);
        let refusal = unreplicated
            .stacked
            .decision_prior(
                &point_state,
                StackedPriorConfig::new(1).with_weights(StackedWeightBasis::ReplicateMean),
                &ctx(),
            )
            .unwrap_err();
        assert!(details(&refusal).contains(&detail::REQUEST_UNSUPPORTED));

        // A state at the fitted parameters is one draw per structure at the contrast of the
        // candidate: +1 and -1 at do(X = 1).
        assert_eq!(point.draws_per_structure(), 1);
        near(point.states_of(0).unwrap()[0], 1.0);
        near(point.states_of(1).unwrap()[0], -1.0);

        // A state with the declared parameter law is normal around the contrast with the
        // candidate's delta-method variance: sd 0.2 for c0 and 0.4 for c1.
        let draws = 4000;
        let prior =
            stacked.decision_prior(&law_state, StackedPriorConfig::new(draws), &ctx()).unwrap();
        assert_eq!(prior.draws_per_structure(), draws);
        for (k, (center, sd)) in [(1.0, 0.2), (-1.0, 0.4)].into_iter().enumerate() {
            let states = prior.states_of(k).unwrap();
            close(states.iter().sum::<f64>() / draws as f64, center, 0.04);
            close(sample_variance(states).sqrt(), sd, 0.03);
        }
        let again =
            stacked.decision_prior(&law_state, StackedPriorConfig::new(draws), &ctx()).unwrap();
        assert_eq!(prior, again);
        let elsewhere = stacked
            .decision_prior(
                &law_state,
                StackedPriorConfig::new(draws),
                &ExecutionContext::for_tests(6),
            )
            .unwrap();
        assert_ne!(prior, elsewhere);

        // Refusals: no draws, a candidate without a declared law, a state of the other family.
        let refusal =
            stacked.decision_prior(&point_state, StackedPriorConfig::new(0), &ctx()).unwrap_err();
        assert!(details(&refusal).contains(&detail::REQUEST_UNSUPPORTED));
        let plain = gaussian_stack(&fx, &[1.0, -1.0], false, &[1.0, -1.0], 0, 3);
        assert!(
            plain.stacked.decision_prior(&law_state, StackedPriorConfig::new(10), &ctx()).is_err()
        );
        let refusal =
            stacked.decision_prior(&event_state(), StackedPriorConfig::new(1), &ctx()).unwrap_err();
        assert!(details(&refusal).contains(&detail::REQUEST_UNSUPPORTED));
        let finite = finite_stack(&fx, &[("1", "1"), ("0", "0")], 0, 1);
        let refusal = finite
            .stacked
            .decision_prior(&point_state, StackedPriorConfig::new(1), &ctx())
            .unwrap_err();
        assert!(details(&refusal).contains(&detail::REQUEST_UNSUPPORTED));
    }
}
