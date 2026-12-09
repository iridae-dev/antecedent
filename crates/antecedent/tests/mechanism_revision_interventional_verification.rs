//! Hand-derived oracles for stacking on rows observed under interventions.
//!
//! Two structures of `(X, Y)` with the same observational law:
//!
//! * `A`: `X ~ N(0, 1)`, `Y = X + N(0, 1)`. Under `do(X = x0)`, `Y ~ N(x0, 1)`.
//! * `B`: `Y ~ N(0, 2)`, `X = Y / 2 + N(0, 1/2)`. Under `do(X = x0)`, `Y ~ N(0, 2)`.
//!
//! The rows observed without an intervention score the two alike; rows observed under
//! `do(X = x0)` score them by the density of `Y` alone, `phi(y - x0)` against `N(y; 0, 2)`. With
//! two such rows the stacking weight of `A` solves `d1 / (w d1 + b1) + d3 / (w d3 + b3) = 0`
//! with `d = a - b`, that is `w = -(d1 b3 + d3 b1) / (2 d1 d3)`; the finite pair below gives a
//! weight of `1/3` from the counts of two cells. Every expected number is written from these
//! formulas.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::mechanism_revision::FiniteValidationRows;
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
use antecedent_core::reason_details::mechanism_revision as reason;
use antecedent_model::compose::{Domain, SampleTable, TabularRow};

const REASON: &str = "verification: earn through assurance/verification/verification_records.py";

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

/// A binary table of `variable` given at most one binary parent: `p_one[i]` is `P(variable = 1)`
/// at parent level `i` (a single entry without a parent).
fn table(
    variable: &str,
    parent: Option<&str>,
    p_one: &[f64],
    evidence: SourceId,
    artifact: &str,
) -> MechanismInput {
    let levels = vec!["0".to_owned(), "1".to_owned()];
    let rows = match parent {
        None => vec![TabularRow {
            parent_levels: Vec::new(),
            probabilities: vec![("0".into(), 1.0 - p_one[0]), ("1".into(), p_one[0])],
        }],
        Some(parent_name) => levels
            .iter()
            .zip(p_one)
            .map(|(level, p)| TabularRow {
                parent_levels: vec![(parent_name.to_owned(), level.clone())],
                probabilities: vec![("0".into(), 1.0 - p), ("1".into(), *p)],
            })
            .collect(),
    };
    let mut declaration = MechanismDeclaration {
        output: quantity(variable),
        parents: parent.iter().map(|p| quantity(p)).collect(),
        conditioning_variable_ids: parent.iter().map(|p| (*p).to_owned()).collect(),
        origin: MechanismOriginKind::Declared,
        artifact_id: artifact.into(),
        evidence_id: evidence.to_hex(),
        latent_causes: Vec::new(),
    };
    declaration.output.units = "category".into();
    for p in &mut declaration.parents {
        p.units = "category".into();
    }
    MechanismInput {
        declaration,
        source: MechanismSource::DeclaredTable { levels: levels.clone(), rows },
        output_support: Domain::Levels(levels.clone()),
        parent_domains: parent
            .iter()
            .map(|p| ((*p).to_owned(), Domain::Levels(levels.clone())))
            .collect(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

struct Fixture {
    ledger: EvidenceLedgerSession,
    fit_a: SourceId,
    fit_b: SourceId,
    /// The rows `Y` of `A` was fitted on, apart from those of `X`.
    fit_a_y: SourceId,
    /// The rows `Y` of `B` was fitted on, apart from those of `X`.
    fit_b_y: SourceId,
    valid: SourceId,
}

fn fixture() -> Fixture {
    let mut ledger = StudyBuilder::evidence_ledger();
    let mut add = |label: &str, rows: std::ops::Range<u64>| {
        ledger
            .add_source(
                SourceDeclaration::new(label, SourceKind::ObservationSet).with_observations(
                    rows.map(|i| ObservationId::from_key("unit", &i.to_le_bytes())),
                ),
            )
            .unwrap()
    };
    let fit_a = add("fit rows of A", 0..100);
    let fit_b = add("fit rows of B", 100..200);
    let valid = add("interventional validation rows", 200..300);
    let fit_a_y = add("fit rows of A for Y", 300..400);
    let fit_b_y = add("fit rows of B for Y", 400..500);
    Fixture { ledger, fit_a, fit_b, fit_a_y, fit_b_y, valid }
}

fn request(
    mechanisms: Vec<MechanismInput>,
    edges: Vec<(&str, &str)>,
) -> MechanismCompositionRequest {
    MechanismCompositionRequest {
        target_population_id: "pop".into(),
        target_regime_id: "observational".into(),
        mechanisms,
        edges: edges.into_iter().map(|(a, b)| (a.into(), b.into())).collect(),
        admissions: Vec::new(),
        dependence: DependenceInput::IndependentByDesign {
            justification: "estimated from disjoint evidence".into(),
        },
        admit_declared_mechanisms: true,
    }
}

/// The session whose live structure is `A` and the two candidates, `A` and `B`.
fn candidates_of(
    session: &mut MechanismRevisionSession,
    fx: &Fixture,
    b_mechanisms: [MechanismInput; 2],
) -> Vec<StackCandidate> {
    let live_x = session.version_of("X").unwrap();
    let live_y = session.version_of("Y").unwrap();
    let [b_x, b_y] = b_mechanisms;
    let options = RevisionOptions::default();
    let vx = session.add_alternative("X", b_x, &options).unwrap().versions()[0];
    let vy = session.add_alternative("Y", b_y, &options).unwrap().versions()[0];
    let _ = (fx, live_y);
    vec![
        StackCandidate {
            label: "A".into(),
            composition: session.composition().unwrap().clone(),
            version: Some(live_x),
        },
        StackCandidate {
            label: "B".into(),
            composition: session.composition_with(&[vx, vy], &ctx()).unwrap(),
            version: Some(vx),
        },
    ]
}

fn memberships(fx: &Fixture) -> Vec<EvidenceMembership> {
    vec![
        EvidenceMembership::new(EvidenceRole::Fit, [fx.fit_a, fx.fit_b, fx.fit_a_y, fx.fit_b_y]),
        EvidenceMembership::new(EvidenceRole::Validation, [fx.valid]),
    ]
}

fn gaussian_session(fx: &Fixture) -> (MechanismRevisionSession, Vec<StackCandidate>) {
    let a = request(
        vec![
            linear("X", None, 1.0, fx.fit_a, "A:X"),
            linear("Y", Some(("X", 1.0)), 1.0, fx.fit_a_y, "A:Y"),
        ],
        vec![("X", "Y")],
    );
    let mut session = MechanismRevisionSession::introduce(
        StudyBuilder::mechanism_composition(a, &ctx()).unwrap(),
    )
    .unwrap();
    let candidates = candidates_of(
        &mut session,
        fx,
        [
            linear("X", Some(("Y", 0.5)), 0.5_f64.sqrt(), fx.fit_b, "B:X"),
            linear("Y", None, 2.0_f64.sqrt(), fx.fit_b_y, "B:Y"),
        ],
    );
    (session, candidates)
}

fn pdf(y: f64, mean: f64, variance: f64) -> f64 {
    (-(y - mean).powi(2) / (2.0 * variance)).exp() / (2.0 * std::f64::consts::PI * variance).sqrt()
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn interventional_rows_separate_observationally_equivalent_structures_by_the_closed_form_weight() {
    antecedent::evidence_unit!(
        "capability",
        "structural.mechanism_revision_interventional_stacking"
    );
    let _ = REASON;
    let fx = fixture();
    let (session, candidates) = gaussian_session(&fx);
    // Two rows, both under do(X = 1): y = 1 (a row A explains) and y = -0.5 (a row B explains).
    let rows = SampleTable {
        variables: vec!["X".into(), "Y".into()],
        columns: vec![vec![1.0, 1.0], vec![1.0, -0.5]],
    };
    let regimes = vec![vec![("X".to_owned(), 1.0)], vec![("X".to_owned(), 1.0)]];
    // A stack uses its validation rows for the session that made it; stack from a copy so the
    // second stack below validates on rows no earlier step used.
    let stacked = session
        .clone()
        .stack(
            candidates.clone(),
            StackValidation::GaussianInterventional { table: rows.clone(), regimes },
            memberships(&fx),
            &fx.ledger,
            StackingConfig::new(0, 1),
            &ctx(),
        )
        .expect("rows with declared regimes stack");
    let (a1, b1) = (pdf(1.0, 1.0, 1.0), pdf(1.0, 0.0, 2.0));
    let (a3, b3) = (pdf(-0.5, 1.0, 1.0), pdf(-0.5, 0.0, 2.0));
    let (d1, d3) = (a1 - b1, a3 - b3);
    let w = -(d1 * b3 + d3 * b1) / (2.0 * d1 * d3);
    assert!(w > 0.0 && w < 1.0);
    let weights = stacked.weights().weights();
    assert!((weights[0] - w).abs() < 1e-5, "{weights:?} vs {w}");
    assert!((weights[1] - (1.0 - w)).abs() < 1e-5);
    // With empty regimes the rows are observational and the two structures, which share one
    // observational law, score every row alike; the stack forms and separates nothing.
    let observational = session.stack(
        candidates,
        StackValidation::GaussianInterventional {
            table: rows,
            regimes: vec![Vec::new(), Vec::new()],
        },
        memberships(&fx),
        &fx.ledger,
        StackingConfig::new(0, 1),
        &ctx(),
    );
    assert!(observational.is_ok());
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn finite_interventional_rows_follow_the_truncated_factorization_weights() {
    antecedent::evidence_unit!(
        "capability",
        "structural.mechanism_revision_interventional_stacking"
    );
    let fx = fixture();
    // A: X ~ Bernoulli(1/2), P(Y = 1 | X) = (0.2, 0.8). B: Y ~ Bernoulli(1/2),
    // P(X = 1 | Y) = (0.2, 0.8). Same joint; under do(X = 1) A gives P(Y = 1) = 0.8 and B 0.5.
    let a = request(
        vec![
            table("X", None, &[0.5], fx.fit_a, "A:X"),
            table("Y", Some("X"), &[0.2, 0.8], fx.fit_a_y, "A:Y"),
        ],
        vec![("X", "Y")],
    );
    let mut session = MechanismRevisionSession::introduce(
        StudyBuilder::mechanism_composition(a, &ctx()).unwrap(),
    )
    .unwrap();
    let candidates = candidates_of(
        &mut session,
        &fx,
        [
            table("X", Some("Y"), &[0.2, 0.8], fx.fit_b, "B:X"),
            table("Y", None, &[0.5], fx.fit_b_y, "B:Y"),
        ],
    );
    // Three rows with Y = 1 and two with Y = 0, all under do(X = 1): with n1 = 3 and n0 = 2 the
    // score n1 ln(0.5 + 0.3 w) + n0 ln(0.5 - 0.3 w) peaks at w = 0.5 (n1 - n0) / (0.3 (n1 + n0)).
    let rows = FiniteValidationRows::new(
        vec!["X".into(), "Y".into()],
        ["1", "1", "1", "0", "0"].iter().map(|y| vec!["1".to_owned(), (*y).to_owned()]).collect(),
    )
    .unwrap();
    let regimes: Vec<Vec<(String, String)>> =
        (0..5).map(|_| vec![("X".to_owned(), "1".to_owned())]).collect();
    let stacked = session
        .stack(
            candidates,
            StackValidation::FiniteInterventional { rows, regimes },
            memberships(&fx),
            &fx.ledger,
            StackingConfig::new(0, 1),
            &ctx(),
        )
        .expect("finite rows with declared regimes stack");
    let expected = 0.5 * (3.0 - 2.0) / (0.3 * 5.0);
    let weights = stacked.weights().weights();
    assert!((weights[0] - expected).abs() < 1e-5, "{weights:?} vs {expected}");
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn degenerate_unknown_and_missing_regimes_are_refused_by_name() {
    antecedent::evidence_unit!(
        "capability",
        "structural.mechanism_revision_interventional_stacking"
    );
    let fx = fixture();
    let (session, candidates) = gaussian_session(&fx);
    let rows = SampleTable {
        variables: vec!["X".into(), "Y".into()],
        columns: vec![vec![1.0, 1.0], vec![0.3, -0.5]],
    };
    let stack = |regimes: Vec<Vec<(String, f64)>>| {
        session.stack(
            candidates.clone(),
            StackValidation::GaussianInterventional { table: rows.clone(), regimes },
            memberships(&fx),
            &fx.ledger,
            StackingConfig::new(0, 1),
            &ctx(),
        )
    };
    let detail = |result: Result<_, antecedent::MechanismCompositionRefusal>| -> Vec<String> {
        match result {
            Ok(_) => Vec::new(),
            Err(refusal) => refusal.details().iter().map(|d| (*d).to_owned()).collect(),
        }
    };
    let x1 = || vec![("X".to_owned(), 1.0)];
    assert_eq!(
        detail(stack(vec![x1()])),
        [reason::INTERVENTIONAL_REGIME_MISSING],
        "one regime for two rows"
    );
    assert_eq!(
        detail(stack(vec![x1(), vec![("W".to_owned(), 0.0)]])),
        [reason::INTERVENTIONAL_UNKNOWN_VARIABLE]
    );
    assert_eq!(
        detail(stack(vec![x1(), vec![("X".to_owned(), 1.0), ("Y".to_owned(), 0.0)]])),
        [reason::INTERVENTIONAL_DEGENERATE_ROW]
    );
}
