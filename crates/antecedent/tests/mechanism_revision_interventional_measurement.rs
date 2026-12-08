//! Repeated-sampling measurement of stacking on interventional rows against simulated truth.
//!
//! Two structures of `(X, Y)` that share one observational law: `A` (`Y = slope X + N(0, 1)`,
//! the generating one) and `B` (the reverse factorization, fitted on a sample of its own). Each
//! structure is fitted by least squares on its own observational sample of `n` rows; the
//! validation rows are `n` further rows observed under `do(X = x0)` with `x0` alternating
//! between `-1` and `1`, `Y` drawn from the generating model under that intervention. The three
//! samples are disjoint, which is the independent-by-design dependence the composition declares
//! and the disjoint evidence the ledger is told. The truth of the contrast
//! `E[Y | do(X = 1)] - E[Y | do(X = 0)]` is the generating slope, 1.
//!
//! * the equal-tailed interval of the stacked contrast at 0.95 against the true contrast;
//! * the decision over the structures, scored against the action the generating structure makes
//!   optimal.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    clippy::too_many_arguments,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::mechanism_revision::StackedMechanismComposition;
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
use antecedent_design::decision_structural::AtomEvidence;
use antecedent_design::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;
use antecedent_model::compose::{
    ContrastArm, Domain, MeanContrast, MechanismUncertainty, ParameterTerm, SampleTable,
    UncertaintyMeaning,
};
use common::measurement::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, gaussian, grid_n,
    grid_seed, map_replicates, n_sim,
};

const BASE_ROWS: usize = 200;
const SEED: u64 = 0x4D52_0011;
const TRUE_SLOPE: f64 = 1.0;
const STACK_REPLICATES: usize = 100;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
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

fn add(ledger: &mut EvidenceLedgerSession, label: &str, rows: std::ops::Range<u64>) -> SourceId {
    ledger
        .add_source(
            SourceDeclaration::new(label, SourceKind::ObservationSet)
                .with_observations(rows.map(|i| ObservationId::from_key("unit", &i.to_le_bytes()))),
        )
        .unwrap()
}

fn fitted(
    variable: &str,
    parent: Option<(&str, f64)>,
    intercept: f64,
    sigma: f64,
    covariance: Vec<f64>,
    evidence: SourceId,
    artifact: &str,
) -> MechanismInput {
    let mut terms = vec![ParameterTerm::Intercept];
    terms.extend(parent.iter().map(|(p, _)| ParameterTerm::Coefficient((*p).to_owned())));
    MechanismInput {
        declaration: MechanismDeclaration {
            output: quantity(variable, "pop"),
            parents: parent.iter().map(|(p, _)| quantity(p, "pop")).collect(),
            conditioning_variable_ids: parent.iter().map(|(p, _)| (*p).to_owned()).collect(),
            origin: MechanismOriginKind::Fitted,
            artifact_id: artifact.into(),
            evidence_id: evidence.to_hex(),
            latent_causes: Vec::new(),
        },
        source: MechanismSource::FittedLinear {
            intercept,
            sigma,
            coefficients: parent.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
        },
        output_support: Domain::Real,
        parent_domains: parent.iter().map(|(p, _)| ((*p).to_owned(), Domain::Real)).collect(),
        uncertainty: Some(MechanismUncertainty {
            meaning: UncertaintyMeaning::SamplingDistribution,
            parameters: terms,
            covariance,
        }),
        latent_loadings: Vec::new(),
    }
}

/// Least squares of `y` on an intercept and `x`: the intercept, the slope, the residual
/// standard deviation and the row-major 2 by 2 covariance `s^2 (Z'Z)^{-1}`.
fn simple_ols(x: &[f64], y: &[f64]) -> Option<(f64, f64, f64, [f64; 4])> {
    let n = x.len() as f64;
    let (sx, sy) = (x.iter().sum::<f64>(), y.iter().sum::<f64>());
    let sxx: f64 = x.iter().map(|v| v * v).sum();
    let sxy: f64 = x.iter().zip(y).map(|(a, b)| a * b).sum();
    let det = n * sxx - sx * sx;
    if det.abs() < 1e-12 || x.len() < 3 {
        return None;
    }
    let slope = (n * sxy - sx * sy) / det;
    let intercept = (sy - slope * sx) / n;
    let rss: f64 = x.iter().zip(y).map(|(a, b)| (b - intercept - slope * a).powi(2)).sum();
    let variance = rss / (n - 2.0);
    let inverse = [sxx / det, -sx / det, -sx / det, n / det];
    Some((intercept, slope, variance.sqrt(), inverse.map(|v| v * variance)))
}

fn mean_and_spread(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let spread = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    (mean, spread)
}

fn draw(n: usize, rng: &mut impl FnMut() -> f64) -> (Vec<f64>, Vec<f64>) {
    let x: Vec<f64> = (0..n).map(|_| rng()).collect();
    let y: Vec<f64> = x.iter().map(|v| TRUE_SLOPE * v + rng()).collect();
    (x, y)
}

fn slope_contrast() -> MeanContrast {
    MeanContrast {
        outcome: "Y".into(),
        arms: vec![
            ContrastArm { weight: 1.0, interventions: vec![("X".into(), 1.0)] },
            ContrastArm { weight: -1.0, interventions: vec![("X".into(), 0.0)] },
        ],
    }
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
        admit_declared_mechanisms: false,
    }
}

/// One replicate's stack of `A` and `B` on interventional validation rows.
#[allow(clippy::too_many_lines)] // one replicate: simulate, fit every candidate, stack
fn stacked_replicate(n: usize, seed: u64) -> Option<StackedMechanismComposition> {
    let mut rng = gaussian(seed);
    let (a_x, a_y) = draw(n, &mut rng);
    let (b_x, b_y) = draw(n, &mut rng);
    let (cause_x, _) = draw(n, &mut rng);
    // The validation rows: do(X = x0) with x0 alternating, Y from the generating model.
    let valid_x: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { -1.0 } else { 1.0 }).collect();
    let valid_y: Vec<f64> = valid_x.iter().map(|x0| TRUE_SLOPE * x0 + rng()).collect();
    let regimes: Vec<Vec<(String, f64)>> =
        valid_x.iter().map(|x0| vec![("X".to_owned(), *x0)]).collect();

    let (a_intercept, a_slope, a_sigma, a_cov) = simple_ols(&a_x, &a_y)?;
    let (b_x_intercept, b_x_slope, b_x_sigma, b_x_cov) = simple_ols(&b_y, &b_x)?;
    let (b_y_mean, b_y_spread) = mean_and_spread(&b_y);
    let (cause_mean, cause_spread) = mean_and_spread(&cause_x);
    let nf = n as f64;

    let mut ledger = StudyBuilder::evidence_ledger();
    let rows = n as u64;
    let fit_a = add(&mut ledger, "fit rows of A", 0..rows);
    let fit_b = add(&mut ledger, "fit rows of B", rows..2 * rows);
    let fit_cause = add(&mut ledger, "rows of the cause", 2 * rows..3 * rows);
    let valid = add(&mut ledger, "interventional rows", 3 * rows..4 * rows);

    let composition = StudyBuilder::mechanism_composition(
        request(
            vec![
                fitted(
                    "X",
                    None,
                    cause_mean,
                    cause_spread,
                    vec![cause_spread * cause_spread / nf],
                    fit_cause,
                    "A:X",
                ),
                fitted(
                    "Y",
                    Some(("X", a_slope)),
                    a_intercept,
                    a_sigma,
                    a_cov.to_vec(),
                    fit_a,
                    "A:Y",
                ),
            ],
            vec![("X", "Y")],
        ),
        &ctx(),
    )
    .ok()?;
    let mut session = MechanismRevisionSession::introduce(composition).ok()?;
    let current = session.version_of("X")?;
    let options = RevisionOptions::default();
    let vx = session
        .add_alternative(
            "X",
            fitted(
                "X",
                Some(("Y", b_x_slope)),
                b_x_intercept,
                b_x_sigma,
                b_x_cov.to_vec(),
                fit_b,
                "B:X",
            ),
            &options,
        )
        .ok()?
        .versions()[0];
    let vy = session
        .add_alternative(
            "Y",
            fitted(
                "Y",
                None,
                b_y_mean,
                b_y_spread,
                vec![b_y_spread * b_y_spread / nf],
                fit_b,
                "B:Y",
            ),
            &options,
        )
        .ok()?
        .versions()[0];
    let first = session.composition().ok()?.clone();
    let second = session.composition_with(&[vx, vy], &ctx()).ok()?;
    session
        .stack(
            vec![
                StackCandidate { label: "A".into(), composition: first, version: Some(current) },
                StackCandidate { label: "B".into(), composition: second, version: Some(vx) },
            ],
            StackValidation::GaussianInterventional {
                table: SampleTable {
                    variables: vec!["X".into(), "Y".into()],
                    columns: vec![valid_x, valid_y],
                },
                regimes,
            },
            vec![
                EvidenceMembership::new(EvidenceRole::Fit, [fit_a, fit_b, fit_cause]),
                EvidenceMembership::new(EvidenceRole::Validation, [valid]),
            ],
            &ledger,
            StackingConfig::new(STACK_REPLICATES, seed),
            &ctx(),
        )
        .ok()
}

fn contrast_band(n: usize, seed: u64) -> Option<(f64, f64, f64)> {
    let stacked = stacked_replicate(n, seed)?;
    let (low, high) = stacked.contrast_interval(&slope_contrast(), REPORTED_LEVEL).ok()?;
    Some((low, high, TRUE_SLOPE))
}

#[doc = "antecedent-measurement-group 2721 grid"]
#[doc = "antecedent-measurement-assay capability:structural.mechanism_revision_interventional_stacking mechanism_revision.interventional_stack.interval.1 cov.mechanism_interventional_stacked_contrast.dag.frequentist.stacked_mixture_central_interval.l95.interventional_stacked_contrast_interval_covers_the_true_contrast.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn interventional_stacked_contrast_interval_covers_the_true_contrast() {
    let n = grid_n(BASE_ROWS);
    let test = "interventional_stacked_contrast_interval_covers_the_true_contrast";
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test,
            dgp: "two_equivalent_structures_gaussian_slope_interventional_validation_rows",
            interval: "stacked_mixture_central_interval",
        },
        REPORTED_LEVEL,
    )
    .measures("capability", "structural.mechanism_revision_interventional_stacking")
    .for_product("MechanismInterventionalStackedContrast");
    let construction = Construction {
        query: "mechanism_revision.interventional_stack.interval.1".into(),
        graph_class: "Dag".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: "stacking".into(),
        interval_method: "stacked_mixture_central_interval".into(),
        se_kind: String::new(),
        dependence: "declared_independent".into(),
        posterior: String::new(),
        functional: "contrast".into(),
        identification: "point".into(),
        reported_level: REPORTED_LEVEL,
        unit: Some("capability\tstructural.mechanism_revision_interventional_stacking".into()),
    };
    let runs = map_replicates(n_sim(), |rep| contrast_band(n, grid_seed(SEED + rep)));
    for run in runs {
        let Some((low, high, realized)) = run else {
            tally.skip();
            continue;
        };
        tally.bind_validation(
            &construction,
            ScopeFacts {
                row_count: n as u64,
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
            "not_applicable",
        );
        tally.record(Some((low, high)), realized);
    }
    tally.assert();
}

/// A two-action contract over `a` and `b`, each read from one column of a structure's law.
fn two_action_contract() -> DecisionContract {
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

fn exact_law(a: f64, b: f64, snapshot: &str) -> Box<DistributionArtifact> {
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
            AtomEvidence::Evaluated(exact_law(*a, *b, &stacked.candidate_identity(i).unwrap()))
        })
        .collect()
}

#[doc = "antecedent-measurement-group 2720 once"]
#[doc = "antecedent-measurement-assay capability:structural.mechanism_revision_interventional_stacking mechanism_revision.interventional_stack.decision.1 cov.mechanism_interventional_stacked_decision.not_applicable.frequentist.none.l95.interventional_stack_attains_the_planted_optimal_action.v2_validation_not_applicable.point"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn interventional_stack_attains_the_planted_optimal_action() {
    // Structure A pays 5 to action A and 3 to action B; structure B pays 1 and 4. Action A is
    // the better one exactly when the weight on A exceeds 3/5 (4 w + 1 > 4 - w). A is the
    // generating structure, so action A is the planted optimum.
    let truth = [(1.0, 0.0)];
    let test = "interventional_stack_attains_the_planted_optimal_action";
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test,
            dgp: "two_equivalent_structures_planted_generating_structure_decision",
            interval: "none",
        },
        REPORTED_LEVEL,
    )
    .labelled("point")
    .measures("capability", "structural.mechanism_revision_interventional_stacking")
    .for_product("MechanismInterventionalStackedDecision");
    let construction = Construction {
        query: "mechanism_revision.interventional_stack.decision.1".into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: String::new(),
        interval_method: "none".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: REPORTED_LEVEL,
        unit: Some("capability\tstructural.mechanism_revision_interventional_stacking".into()),
    };
    let scope = ScopeFacts {
        row_count: BASE_ROWS as u64,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let stacked = stacked_replicate(BASE_ROWS, SEED).expect("the planted design stacks");
    let result = stacked
        .decide(&two_action_contract(), bound(&stacked, &[(5.0, 3.0), (1.0, 4.0)]))
        .expect("the decision is formed");
    let a = result.actions[0].weighted_value.expect("a weighted value");
    let b = result.actions[1].weighted_value.expect("a weighted value");
    let returned: Vec<f64> = vec![if a > b { 1.0 } else { 0.0 }];
    let matched = returned.len() == truth.len()
        && returned.iter().zip(&truth).all(|(got, (want, tol))| (got - want).abs() <= *tol);
    assert!(matched, "{returned:?} vs {truth:?}");
    tally.bind_validation(&construction, scope, "not_applicable");
    tally.record_exact_fixture(&returned, matched);
    tally.assert_exact_fixture("every_component_within_the_fixture_tolerance");
}
