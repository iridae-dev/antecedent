//! Repeated-sampling measurement of the mechanism revision units against simulated truth.
//!
//! Each assay runs the facade end to end on rows simulated inside the replicate and scores
//! the interval the unit publishes against a truth the test holds independently of the
//! library: the generating model of the simulation, never a value read back from the product.
//!
//! * Stacked composition. Two alternative structures of `Y` given `X`, one true. The data are
//!   `X ~ N(0, 1)` and `Y = X + N(0, 1)`. The `slope` candidate is fitted by least squares on
//!   its own fit sample of `n` rows, the `null` candidate (no effect of `X`; its intercept is
//!   the fitted mean) on a second, separate sample of `n` rows, the root `X` on a third, and
//!   the stack is validated on a fourth independent sample of `n` rows: the four samples are
//!   disjoint, which is the independent-by-design dependence the composition declares and the
//!   disjoint evidence the ledger is told. The truth of the contrast
//!   `E[Y | do(X = 1)] - E[Y | do(X = 0)]` is 1; the truth of the outcome interval is a new
//!   unit's outcome drawn under `do(X = 1)` from the generating model.
//!   - the equal-tailed interval of the stacked contrast at 0.95 against the true contrast;
//!   - the Wald band the published contrast uncertainty gives (the point plus or minus the
//!     normal quantile times the square root of the total variance) against the true contrast,
//!     under the assumption-free candidate bound and under declared-independent candidates;
//!   - the equal-tailed interval of the stacked outcome law at 0.95 against a new outcome.
//! * Partial pooling. Three contexts whose coefficients are drawn around a common mean with a
//!   known between-context variance (`theta_j ~ N(0.5, tau^2)`). Each context simulates `n`
//!   rows `Y = theta_j X + N(0, 1)` with `X ~ N(0, 1)` and the estimate and its variance are
//!   fitted from those rows, so `n` sets the shrinkage and the interval width. The parent and
//!   two specializations are pooled at the declared between-context variance, which is the
//!   true one, and the interval is the pooled coefficient of the first specialization plus or
//!   minus the normal quantile times its reported posterior standard error. The truth is that
//!   context's realized coefficient. With a flat prior on the common mean and the variances
//!   taken as known the posterior interval is exact under this hierarchy; the fitted variances
//!   are estimates, which is the plug-in approximation the unit documents. An estimated
//!   between-context variance is not scored: its interval is plug-in and no coverage is
//!   claimed for it.
//!
//! * Joint partial pooling. Three contexts whose parameter vectors `(intercept, slope)` are
//!   drawn around a common mean with a known between-context covariance
//!   (`theta_j ~ N((0, 0.5), T)`, `T = [[0.04, 0.02], [0.02, 0.04]]`). Each context simulates `n`
//!   rows `Y = theta_j0 + theta_j1 X + N(0, 1)` with `X ~ N(0, 1)` and the estimate and its full
//!   covariance are fitted from them. The parent and two specializations are pooled at the true
//!   `T` and the 95% ellipsoid of the first specialization's pooled posterior is scored against
//!   that context's realized parameter vector, and its slope marginal interval is scored beside
//!   it. A decision assay plants two contexts with the same coefficient vector `(0.8, 0.4)`
//!   whose product is positive, pools their simulated estimates at a declared covariance and
//!   scores whether the nonlinear contract `act: x_a x_b` over the pooled joint law chooses the
//!   planted optimum (act). An exact fixture scores the pooled mean and covariance of a
//!   correlated example against its hand values. An estimated diagonal between-context
//!   covariance is not scored: it is plug-in and no coverage is claimed for it.
//!
//! Sample sizes are on the three-point grid around the base rows. Ignored tests run via
//! `assurance/measurement.sh` (release build).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    clippy::too_many_arguments,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim; the \
              mechanism constructor mirrors the fitted-slot shape."
)]

mod common;

use antecedent::analysis::design_ranking::{self, DesignRankingRequestWire};
use antecedent::analysis::mechanism_revision::{
    FiniteValidationRows, JointBetweenSpec, JointMemberSpec, JointPoolingSpec, JointWithinSpec,
    StackedDecisionState, StackedPriorConfig,
};
use antecedent::{
    DependenceInput, EvidenceLedgerSession, MechanismCompositionRequest, MechanismInput,
    MechanismPoolingRequest, MechanismRevisionSession, MechanismSource, PoolingMemberSpec,
    RevisionOptions, StackCandidate, StackValidation, StackedMechanismComposition, StackingConfig,
    StudyBuilder,
};
use antecedent_contract::evidence_ledger::{
    ObservationId, SourceDeclaration, SourceId, SourceKind,
};
use antecedent_contract::mechanism_revision::{EvidenceMembership, EvidenceRole, RevisionContext};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_design::decision_artifact::contract_to_json;
use antecedent_design::decision_structural::AtomEvidence;
use antecedent_design::design_ranking_artifact::AlignedDecisionPriorWire;
use antecedent_design::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_io::quantity_wire::ScientificQuantityWire;
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;
use antecedent_io_core::retained_artifact::RetainedArtifactIdentity;
use antecedent_model::compose::pooling::{ContinuityHandling, Exchangeability, TauTreatment};
use antecedent_model::compose::stacked::CandidateDependence;
use antecedent_model::compose::{
    ContrastArm, Domain, MeanContrast, MechanismForm, MechanismUncertainty, ParameterTerm,
    SampleTable, TabularRow, UncertaintyMeaning,
};
use common::measurement::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, gaussian, grid_n,
    grid_seed, map_replicates, n_sim,
};
use serde_json::json;

const BASE_ROWS: usize = 200;
const SEED_STACKED: u64 = 0x4D52_0001;
const SEED_POOLED: u64 = 0x4D52_0002;
const SEED_JOINT: u64 = 0x4D52_0003;
/// The generating slope of `Y` on `X`: the true contrast of `do(X = 1)` against `do(X = 0)`.
const TRUE_SLOPE: f64 = 1.0;
/// The 0.975 normal quantile.
const Z975: f64 = 1.959_963_984_540_054;
const STACK_REPLICATES: usize = 100;
/// The between-context variance of the pooled design, known to the pooling.
const TAU_SQUARED: f64 = 0.04;
const COMMON_MEAN: f64 = 0.5;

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

fn uncertainty(parameters: Vec<ParameterTerm>, covariance: Vec<f64>) -> MechanismUncertainty {
    MechanismUncertainty {
        meaning: UncertaintyMeaning::SamplingDistribution,
        parameters,
        covariance,
    }
}

/// A fitted linear-Gaussian mechanism with its reported parameter law.
fn linear(
    variable: &str,
    population: &str,
    intercept: f64,
    sigma: f64,
    parents: &[(&str, f64)],
    artifact: &str,
    evidence: SourceId,
    law: Option<MechanismUncertainty>,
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
        uncertainty: law,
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

fn add(ledger: &mut EvidenceLedgerSession, label: &str, rows: std::ops::Range<u64>) -> SourceId {
    ledger
        .add_source(
            SourceDeclaration::new(label, SourceKind::ObservationSet)
                .with_observations(rows.map(|i| ObservationId::from_key("unit", &i.to_le_bytes()))),
        )
        .unwrap()
}

fn construction(
    query: &str,
    inference: &str,
    interval_method: &str,
    estimator: &str,
    se_kind: &str,
    dependence: &str,
    posterior: &str,
    functional: &str,
) -> Construction {
    Construction {
        query: query.into(),
        graph_class: "Dag".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: inference.into(),
        estimator: estimator.into(),
        interval_method: interval_method.into(),
        se_kind: se_kind.into(),
        dependence: dependence.into(),
        posterior: posterior.into(),
        functional: functional.into(),
        identification: "point".into(),
        reported_level: REPORTED_LEVEL,
        unit: None,
    }
}

/// One replicate's scored interval: the low and high end and the truth it is scored against.
type Band = (f64, f64, f64);

fn measure(
    test: &'static str,
    dgp: &'static str,
    interval: &'static str,
    capability: &str,
    product: &'static str,
    construction: &Construction,
    seed_base: u64,
    band: fn(usize, u64) -> Option<Band>,
) {
    let n = grid_n(BASE_ROWS);
    let mut tally = CoverageTally::for_record(RecordKey { test, dgp, interval }, REPORTED_LEVEL)
        .measures("capability", capability)
        .for_product(product);
    let construction =
        Construction { unit: Some(format!("capability\t{capability}")), ..construction.clone() };
    let runs = map_replicates(n_sim(), |rep| band(n, grid_seed(seed_base + rep)));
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
    Some((
        intercept,
        slope,
        variance.sqrt(),
        [
            inverse[0] * variance,
            inverse[1] * variance,
            inverse[2] * variance,
            inverse[3] * variance,
        ],
    ))
}

/// `n` rows of the generating model `X ~ N(0, 1)`, `Y = slope X + N(0, 1)`.
fn draw(n: usize, rng: &mut impl FnMut() -> f64, slope: f64) -> (Vec<f64>, Vec<f64>) {
    let x: Vec<f64> = (0..n).map(|_| rng()).collect();
    let y: Vec<f64> = x.iter().map(|v| slope * v + rng()).collect();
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

fn root(source: SourceId, intercept: f64, sigma: f64, n: usize) -> MechanismInput {
    linear(
        "X",
        "pop",
        intercept,
        sigma,
        &[],
        "fit:X",
        source,
        Some(uncertainty(vec![ParameterTerm::Intercept], vec![sigma * sigma / n as f64])),
    )
}

fn mean_and_spread(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let spread = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    (mean, spread)
}

// -------------------------------------------------------------------------- stacking

/// One replicate's stack, fitted and validated on four disjoint simulated samples of `n` rows,
/// and the generator the truth of the replicate is drawn from.
fn stacked_replicate(
    n: usize,
    seed: u64,
) -> Option<(StackedMechanismComposition, impl FnMut() -> f64)> {
    let mut rng = gaussian(seed);
    // One sample per role: the slope candidate's fit, the null candidate's fit, the root's fit
    // and the validation rows. Nothing is shared between them.
    let (slope_x, slope_y_rows) = draw(n, &mut rng, TRUE_SLOPE);
    let (_, null_y_rows) = draw(n, &mut rng, TRUE_SLOPE);
    let (cause_x, _) = draw(n, &mut rng, TRUE_SLOPE);
    let (valid_x, valid_y) = draw(n, &mut rng, TRUE_SLOPE);
    let (intercept, slope, sigma, covariance) = simple_ols(&slope_x, &slope_y_rows)?;
    let (null_mean, null_spread) = mean_and_spread(&null_y_rows);
    let (cause_mean, cause_spread) = mean_and_spread(&cause_x);

    let mut ledger = StudyBuilder::evidence_ledger();
    let rows = n as u64;
    let fit_slope = add(&mut ledger, "fit rows of the slope structure", 0..rows);
    let fit_null = add(&mut ledger, "fit rows of the null structure", rows..2 * rows);
    let fit_x_source = add(&mut ledger, "rows of the cause", 2 * rows..3 * rows);
    let valid = add(&mut ledger, "held-out rows", 3 * rows..4 * rows);

    let slope_y = linear(
        "Y",
        "pop",
        intercept,
        sigma,
        &[("X", slope)],
        "fit:Y:slope",
        fit_slope,
        Some(uncertainty(
            vec![ParameterTerm::Intercept, ParameterTerm::Coefficient("X".into())],
            covariance.to_vec(),
        )),
    );
    let null_y = linear(
        "Y",
        "pop",
        null_mean,
        null_spread,
        &[("X", 0.0)],
        "fit:Y:null",
        fit_null,
        Some(uncertainty(
            vec![ParameterTerm::Intercept, ParameterTerm::Coefficient("X".into())],
            vec![null_spread * null_spread / n as f64, 0.0, 0.0, 0.0],
        )),
    );
    let composition = StudyBuilder::mechanism_composition(
        request(vec![root(fit_x_source, cause_mean, cause_spread, n), slope_y], "pop"),
        &ctx(),
    )
    .ok()?;
    let mut session = MechanismRevisionSession::introduce(composition).ok()?;
    let current = session.version_of("Y")?;
    let alternative =
        session.add_alternative("Y", null_y, &RevisionOptions::default()).ok()?.versions()[0];
    let first = session.composition().ok()?.clone();
    let second = session.composition_with(&[alternative], &ctx()).ok()?;
    let stacked = session
        .stack(
            vec![
                StackCandidate {
                    label: "slope".into(),
                    composition: first,
                    version: Some(current),
                },
                StackCandidate {
                    label: "null".into(),
                    composition: second,
                    version: Some(alternative),
                },
            ],
            StackValidation::Gaussian(SampleTable {
                variables: vec!["X".into(), "Y".into()],
                columns: vec![valid_x, valid_y],
            }),
            vec![
                EvidenceMembership::new(EvidenceRole::Fit, [fit_slope, fit_null, fit_x_source]),
                EvidenceMembership::new(EvidenceRole::Validation, [valid]),
            ],
            &ledger,
            StackingConfig::new(STACK_REPLICATES, seed),
            &ctx(),
        )
        .ok()?;
    Some((stacked, rng))
}

/// The interval of the stacked contrast and the true contrast `TRUE_SLOPE`.
fn stacked_contrast_interval(n: usize, seed: u64) -> Option<Band> {
    let (stacked, _) = stacked_replicate(n, seed)?;
    let (low, high) = stacked.contrast_interval(&slope_contrast(), REPORTED_LEVEL).ok()?;
    Some((low, high, TRUE_SLOPE))
}

/// The Wald band of the published contrast uncertainty and the true contrast.
fn stacked_wald_band(n: usize, seed: u64, dependence: CandidateDependence) -> Option<Band> {
    let (stacked, _) = stacked_replicate(n, seed)?;
    let reported = stacked.mean_contrast_uncertainty(&slope_contrast(), dependence).ok()?;
    let half = Z975 * reported.variance().sqrt();
    Some((reported.point() - half, reported.point() + half, TRUE_SLOPE))
}

fn stacked_bound_band(n: usize, seed: u64) -> Option<Band> {
    stacked_wald_band(n, seed, CandidateDependence::AssumptionFreeBound)
}

fn stacked_independent_band(n: usize, seed: u64) -> Option<Band> {
    stacked_wald_band(n, seed, CandidateDependence::DeclaredIndependent)
}

/// The interval of the stacked outcome law under `do(X = 1)` and a new unit's outcome drawn
/// from the generating model under the same intervention.
fn stacked_outcome_band(n: usize, seed: u64) -> Option<Band> {
    let (stacked, mut rng) = stacked_replicate(n, seed)?;
    let (low, high) = stacked.outcome_interval(&[("X", 1.0)], "Y", REPORTED_LEVEL).ok()?;
    let new_outcome = TRUE_SLOPE * 1.0 + rng();
    Some((low, high, new_outcome))
}

fn stacked_construction(
    query: &str,
    interval_method: &str,
    estimator: &str,
    se_kind: &str,
    dependence: &str,
    functional: &str,
) -> Construction {
    construction(
        query,
        "Frequentist",
        interval_method,
        estimator,
        se_kind,
        dependence,
        "",
        functional,
    )
}

#[doc = "antecedent-measurement-group 2705 grid"]
#[doc = "antecedent-measurement-assay capability:structural.mechanism_revision_stacked_composition mechanism_revision.stacked_composition.contrast_interval.1 cov.mechanism_stacked_contrast.dag.frequentist.stacked_mixture_central_interval.l95.stacked_contrast_interval_covers_the_true_contrast.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn stacked_contrast_interval_covers_the_true_contrast() {
    measure(
        "stacked_contrast_interval_covers_the_true_contrast",
        "two_structures_one_true_gaussian_slope_disjoint_fit_and_validation_samples",
        "stacked_mixture_central_interval",
        "structural.mechanism_revision_stacked_composition",
        "mechanism_revision.stacked_composition.contrast_interval.1",
        &stacked_construction(
            "MechanismStackedContrast",
            "stacked_mixture_central_interval",
            "mechanism_revision.stacked_contrast_interval",
            "candidate_delta_method_variance",
            "independent_by_design_disjoint_evidence",
            "mean_contrast_do_x_1_minus_0",
        ),
        SEED_STACKED,
        stacked_contrast_interval,
    );
}

#[doc = "antecedent-measurement-group 2706 grid"]
#[doc = "antecedent-measurement-assay capability:structural.mechanism_revision_stacked_composition mechanism_revision.stacked_composition.contrast_uncertainty.1 cov.mechanism_stacked_contrast.dag.frequentist.delta_method_wald.l95.stacked_contrast_assumption_free_band_covers_the_true_contrast.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn stacked_contrast_assumption_free_band_covers_the_true_contrast() {
    measure(
        "stacked_contrast_assumption_free_band_covers_the_true_contrast",
        "two_structures_one_true_gaussian_slope_disjoint_fit_and_validation_samples",
        "delta_method_wald",
        "structural.mechanism_revision_stacked_composition",
        "mechanism_revision.stacked_composition.contrast_uncertainty.1",
        &stacked_construction(
            "MechanismStackedContrast",
            "delta_method_wald",
            "mechanism_revision.stacked_contrast",
            "assumption_free_candidate_variance_bound",
            "assumption_free_upper_bound",
            "mean_contrast_do_x_1_minus_0",
        ),
        SEED_STACKED + 0x1_0000,
        stacked_bound_band,
    );
}

#[doc = "antecedent-measurement-group 2707 grid"]
#[doc = "antecedent-measurement-assay capability:structural.mechanism_revision_stacked_composition mechanism_revision.stacked_composition.contrast_uncertainty.1 cov.mechanism_stacked_contrast.dag.frequentist.delta_method_wald.l95.stacked_contrast_declared_independent_band_covers_the_true_contrast.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn stacked_contrast_declared_independent_band_covers_the_true_contrast() {
    measure(
        "stacked_contrast_declared_independent_band_covers_the_true_contrast",
        "two_structures_one_true_gaussian_slope_disjoint_fit_and_validation_samples",
        "delta_method_wald",
        "structural.mechanism_revision_stacked_composition",
        "mechanism_revision.stacked_composition.contrast_uncertainty.1",
        &stacked_construction(
            "MechanismStackedContrast",
            "delta_method_wald",
            "mechanism_revision.stacked_contrast",
            "declared_independent_candidate_variance",
            "declared_independent_candidates",
            "mean_contrast_do_x_1_minus_0",
        ),
        SEED_STACKED + 0x2_0000,
        stacked_independent_band,
    );
}

#[doc = "antecedent-measurement-group 2708 grid"]
#[doc = "antecedent-measurement-assay capability:structural.mechanism_revision_stacked_composition mechanism_revision.stacked_composition.outcome_interval.1 cov.mechanism_stacked_outcome.dag.frequentist.stacked_predictive_central_interval.l95.stacked_outcome_interval_covers_a_new_unit.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn stacked_outcome_interval_covers_a_new_unit() {
    measure(
        "stacked_outcome_interval_covers_a_new_unit",
        "two_structures_one_true_gaussian_slope_disjoint_fit_and_validation_samples",
        "stacked_predictive_central_interval",
        "structural.mechanism_revision_stacked_composition",
        "mechanism_revision.stacked_composition.outcome_interval.1",
        &stacked_construction(
            "MechanismStackedOutcome",
            "stacked_predictive_central_interval",
            "mechanism_revision.stacked_outcome_interval",
            "candidate_mechanisms_taken_as_exact",
            "independent_by_design_disjoint_evidence",
            "outcome_of_a_new_unit_under_do_x_1",
        ),
        SEED_STACKED + 0x3_0000,
        stacked_outcome_band,
    );
}

// -------------------------------------------------------------------------- pooling

/// One replicate: the interval of the first specialization's pooled coefficient and its
/// realized true coefficient. Every context simulates `n` rows and the estimate and its
/// variance are fitted from them, so `n` sets both the shrinkage and the interval's width.
fn pooled_band(n: usize, seed: u64) -> Option<Band> {
    let mut rng = gaussian(seed);
    let tau = TAU_SQUARED.sqrt();
    let truth: Vec<f64> = (0..3).map(|_| COMMON_MEAN + tau * rng()).collect();
    let mut fits = Vec::with_capacity(3);
    for theta in &truth {
        let (x, y) = draw(n, &mut rng, *theta);
        fits.push(simple_ols(&x, &y)?);
    }
    let law = |covariance: &[f64; 4]| {
        uncertainty(
            vec![ParameterTerm::Intercept, ParameterTerm::Coefficient("X".into())],
            vec![covariance[0], 0.0, 0.0, covariance[3]],
        )
    };

    let mut ledger = StudyBuilder::evidence_ledger();
    let rows = n as u64;
    let sources: Vec<SourceId> = (0..3)
        .map(|j| add(&mut ledger, &format!("context {j}"), j * rows..(j + 1) * rows))
        .collect();
    let cause = add(&mut ledger, "rows of the cause", 3 * rows..4 * rows);
    let populations = ["pop", "pop_b", "pop_c"];
    let (intercept, slope, sigma, covariance) = &fits[0];
    let parent = linear(
        "Y",
        populations[0],
        *intercept,
        *sigma,
        &[("X", *slope)],
        "fit:Y",
        sources[0],
        Some(law(covariance)),
    );
    let composition = StudyBuilder::mechanism_composition(
        request(vec![linear("X", "pop", 0.0, 1.0, &[], "fit:X", cause, None), parent], "pop"),
        &ctx(),
    )
    .ok()?;
    let mut session = MechanismRevisionSession::introduce(composition).ok()?;
    let parent_version = session.version_of("Y")?;
    let mut children = Vec::new();
    for j in 1..3 {
        let context = RevisionContext {
            population_id: populations[j].into(),
            regime_id: "observational".into(),
        };
        let (intercept, slope, sigma, covariance) = &fits[j];
        let input = linear(
            "Y",
            populations[j],
            *intercept,
            *sigma,
            &[("X", *slope)],
            &format!("fit:Y:{}", populations[j]),
            sources[j],
            Some(law(covariance)),
        );
        let version =
            session.specialize("Y", context, input, &RevisionOptions::default()).ok()?.versions()
                [0];
        children.push((version, sources[j]));
    }
    let member = |version, evidence| PoolingMemberSpec {
        version,
        evidence: vec![evidence],
        row_counts: Vec::new(),
        log_sigma_standard_error: None,
    };
    let pooled = session
        .pool(
            &MechanismPoolingRequest {
                parent: member(parent_version, sources[0]),
                children: children.iter().map(|(v, s)| member(*v, *s)).collect(),
                exchangeability: Exchangeability::ParentAndChildren,
                assumption_id: Some("contexts_are_exchangeable_draws_around_a_common_mean".into()),
                tau: TauTreatment::Fixed(TAU_SQUARED),
                continuity: ContinuityHandling::Refuse,
                joint: None,
            },
            &ledger,
            &ctx(),
        )
        .ok()?;
    let first = pooled.pooled().children().first()?;
    let MechanismForm::LinearGaussian { coefficients, .. } = first.form() else {
        return None;
    };
    let value = coefficients.iter().find(|(name, _)| name == "X")?.1;
    let law = first.uncertainty()?;
    let k = law.parameters.len();
    let position =
        law.parameters.iter().position(|t| *t == ParameterTerm::Coefficient("X".into()))?;
    let half = Z975 * law.covariance[position * k + position].sqrt();
    Some((value - half, value + half, truth[1]))
}

#[doc = "antecedent-measurement-group 2709 grid"]
#[doc = "antecedent-measurement-assay capability:structural.mechanism_partial_pooling mechanism_revision.partial_pooling.interval.1 cov.mechanism_pooled_coefficient.dag.bayesian.posterior_normal_wald.l95.pooled_interval_covers_the_context_coefficient_at_fixed_tau.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn pooled_interval_covers_the_context_coefficient_at_fixed_tau() {
    let design = construction(
        "MechanismPooledCoefficient",
        "Bayesian",
        "posterior_normal_wald",
        "mechanism_revision.partial_pooling",
        "posterior_standard_error_at_fixed_between_context_variance",
        "diagonal_parameter_covariance",
        "hierarchical_normal_flat_common_mean_fixed_tau",
        "pooled_coefficient_of_the_first_specialization",
    );
    measure(
        "pooled_interval_covers_the_context_coefficient_at_fixed_tau",
        "hierarchical_normal_coefficients_fitted_from_rows_known_between_context_variance",
        "posterior_normal_wald",
        "structural.mechanism_partial_pooling",
        "mechanism_revision.partial_pooling.interval.1",
        &design,
        SEED_POOLED,
        pooled_band,
    );
}

// ----------------------------------------------------------------------- finite stack, decision

/// One exact fixture scored against its hand values. Each component of `truth` is a value and
/// the tolerance it is held to.
fn score(
    test: &'static str,
    label: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    unit: &'static str,
    rows: u64,
    compute: impl Fn() -> Vec<f64>,
    truth: &[(f64, f64)],
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp, interval: "none" }, REPORTED_LEVEL)
            .labelled(label)
            .measures("capability", unit)
            .for_product(product);
    let construction = Construction {
        query: query.into(),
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
        unit: Some(format!("capability\t{unit}")),
    };
    let scope = ScopeFacts {
        row_count: rows,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let returned = compute();
    let matched = returned.len() == truth.len()
        && returned
            .iter()
            .zip(truth)
            .all(|(got, (want, tolerance))| (got - want).abs() <= *tolerance);
    assert!(matched, "{label}: {returned:?} vs {truth:?}");
    tally.bind_validation(&construction, scope, "not_applicable");
    tally.record_exact_fixture(&returned, matched);
    tally.assert_exact_fixture("every_component_within_the_fixture_tolerance");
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

/// A stack of two finite candidates over a fair `X` and `Y | X`: candidate `A` copies `X` into
/// `Y` with probability 0.8 and candidate `B` flips it with probability 0.8, validated on the
/// rows `(1, 1)`, `(0, 0)` and `(1, 0)`. The density of a row is `0.5 P(y | x)`: two copies
/// and one flip, so with `u = 0.8` and `v = 0.2` the optimum of
/// `2 ln(w u + (1 - w) v) + ln(w v + (1 - w) u)` is `w = (2u - v) / (3 (u - v)) = 7/9`.
fn finite_stack() -> StackedMechanismComposition {
    let mut ledger = StudyBuilder::evidence_ledger();
    let fit0 = add(&mut ledger, "fit rows", 0..100);
    let fit1 = add(&mut ledger, "second fit rows", 100..200);
    let valid = add(&mut ledger, "held-out rows", 200..300);
    let fair = table("X", &[], &[(&[], [0.5, 0.5])], "fit:X", fit0);
    let copies = table("Y", &["X"], &[(&["0"], [0.8, 0.2]), (&["1"], [0.2, 0.8])], "fit:Y", fit0);
    let flips =
        table("Y", &["X"], &[(&["0"], [0.2, 0.8]), (&["1"], [0.8, 0.2])], "fit:Y:flipped", fit1);
    let mut composition_request = request(vec![fair, copies], "pop");
    composition_request.admit_declared_mechanisms = true;
    let composition = StudyBuilder::mechanism_composition(composition_request, &ctx()).unwrap();
    let mut session = MechanismRevisionSession::introduce(composition).unwrap();
    let current = session.version_of("Y").unwrap();
    let alt =
        session.add_alternative("Y", flips, &RevisionOptions::default()).unwrap().versions()[0];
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
    let rows = [("1", "1"), ("0", "0"), ("1", "0")];
    let validation = FiniteValidationRows::new(
        vec!["X".into(), "Y".into()],
        rows.iter().map(|(x, y)| vec![(*x).to_owned(), (*y).to_owned()]).collect(),
    )
    .unwrap();
    session
        .stack(
            candidates,
            StackValidation::Finite(validation),
            vec![
                EvidenceMembership::new(EvidenceRole::Fit, [fit0, fit1]),
                EvidenceMembership::new(EvidenceRole::Validation, [valid]),
            ],
            &ledger,
            StackingConfig::new(30, 4),
            &ctx(),
        )
        .unwrap()
}

#[doc = "antecedent-measurement-group 2710 once"]
#[doc = "antecedent-measurement-assay capability:structural.mechanism_revision_stacked_composition mechanism_revision.stacked_composition.finite_distribution.1 cov.mechanism_stacked_finite.not_applicable.frequentist.none.l95.finite_stack_distribution_and_event_probability_match_the_enumeration.v2_validation_not_applicable.point"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn finite_stack_distribution_and_event_probability_match_the_enumeration() {
    // Weight 7/9 on `A`. Under `do(X = 1)`, `P(Y = 1)` is 0.8 under `A` and 0.2 under `B`, so
    // the mixture is 7/9 * 0.8 + 2/9 * 0.2 = 2/3. The conjunction `X = 1, Y = 1` with nothing
    // intervened is a fair `X` times that: 1/3.
    let truth = [(7.0 / 9.0, 1e-5), (2.0 / 3.0, 1e-5), (1.0 / 3.0, 1e-5), (2.0 / 3.0, 1e-5)];
    score(
        "finite_stack_distribution_and_event_probability_match_the_enumeration",
        "point",
        "mechanism_revision.stacked_composition.finite_distribution.1",
        "two_finite_structures_copy_and_flip",
        "MechanismStackedFinite",
        "structural.mechanism_revision_stacked_composition",
        3,
        || {
            let stacked = finite_stack();
            let distribution = stacked.outcome_distribution(&[("X", "1")], "Y", &ctx()).unwrap();
            let event = stacked.event_probability(&[("X", "1")], &[("Y", "1")], &ctx()).unwrap();
            let joint = stacked.event_probability(&[], &[("X", "1"), ("Y", "1")], &ctx()).unwrap();
            vec![
                stacked.weights().weights()[0],
                distribution.probabilities()[1],
                joint.point(),
                event.point(),
            ]
        },
        &truth,
    );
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

#[doc = "antecedent-measurement-group 2711 once"]
#[doc = "antecedent-measurement-assay capability:structural.mechanism_revision_stacked_composition mechanism_revision.stacked_composition.decision.1 cov.mechanism_stacked_decision.not_applicable.frequentist.none.l95.stacked_decision_values_are_the_weighted_structure_values.v2_validation_not_applicable.point"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn stacked_decision_values_are_the_weighted_structure_values() {
    // Structure `A` pays 5 to action A and 3 to action B; structure `B` pays 1 and 4. With the
    // weight 7/9 on the first structure the weighted values are 5 * 7/9 + 1 * 2/9 = 37/9 and
    // 3 * 7/9 + 4 * 2/9 = 29/9, and action A is the better one.
    let truth = [(37.0 / 9.0, 1e-4), (29.0 / 9.0, 1e-4), (1.0, 0.0)];
    score(
        "stacked_decision_values_are_the_weighted_structure_values",
        "point",
        "mechanism_revision.stacked_composition.decision.1",
        "two_finite_structures_two_actions",
        "MechanismStackedDecision",
        "structural.mechanism_revision_stacked_composition",
        3,
        || {
            let stacked = finite_stack();
            let result = stacked
                .decide(&two_action_contract(), bound(&stacked, &[(5.0, 3.0), (1.0, 4.0)]))
                .unwrap();
            let a = result.actions[0].weighted_value.unwrap();
            let b = result.actions[1].weighted_value.unwrap();
            vec![a, b, if a > b { 1.0 } else { 0.0 }]
        },
        &truth,
    );
}

#[doc = "antecedent-measurement-group 2712 once"]
#[doc = "antecedent-measurement-assay capability:structural.mechanism_revision_stacked_composition mechanism_revision.stacked_composition.decision_prior.1 cov.mechanism_stacked_belief.not_applicable.frequentist.none.l95.stacked_decision_prior_is_the_weighted_structure_states.v2_validation_not_applicable.point"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn stacked_decision_prior_is_the_weighted_structure_states() {
    // The state is the probability of `Y = 1` under `do(X = 1)`: 0.8 under the first structure
    // and 0.2 under the second, with the stacking weights 7/9 and 2/9. The belief has one draw
    // per structure, so its mean is 7/9 * 0.8 + 2/9 * 0.2 = 2/3.
    let truth =
        [(7.0 / 9.0, 1e-5), (2.0 / 9.0, 1e-5), (0.8, 1e-12), (0.2, 1e-12), (2.0 / 3.0, 1e-5)];
    score(
        "stacked_decision_prior_is_the_weighted_structure_states",
        "point",
        "mechanism_revision.stacked_composition.decision_prior.1",
        "two_finite_structures_event_probability_state",
        "MechanismStackedBelief",
        "structural.mechanism_revision_stacked_composition",
        3,
        || {
            let stacked = finite_stack();
            let state = StackedDecisionState::EventProbability {
                interventions: vec![("X".into(), "1".into())],
                event: vec![("Y".into(), "1".into())],
            };
            let prior = stacked.decision_prior(&state, StackedPriorConfig::new(1), &ctx()).unwrap();
            let weights = prior.structure_weights();
            let first = prior.states_of(0).unwrap()[0];
            let second = prior.states_of(1).unwrap()[0];
            vec![weights[0], weights[1], first, second, weights[0] * first + weights[1] * second]
        },
        &truth,
    );
}

// ------------------------------------------------------------------------- joint pooling

/// The 0.95 quantile of a chi-square with two degrees of freedom, `-2 ln 0.05`.
const CHI_SQUARED_2: f64 = 5.991_464_547_107_979;

/// The joint pooling of `estimates` at the between-context covariance `between`.
fn joint_pool(
    n: usize,
    estimates: &[(f64, f64, f64, [f64; 4])],
    between: [f64; 4],
) -> Option<antecedent::PooledMechanismSet> {
    let mut ledger = StudyBuilder::evidence_ledger();
    let rows = n as u64;
    let contexts = estimates.len() as u64;
    let sources: Vec<SourceId> = (0..contexts)
        .map(|j| add(&mut ledger, &format!("context {j}"), j * rows..(j + 1) * rows))
        .collect();
    let cause = add(&mut ledger, "rows of the cause", contexts * rows..(contexts + 1) * rows);
    let terms = vec![ParameterTerm::Intercept, ParameterTerm::Coefficient("X".into())];
    let populations: Vec<String> = (0..estimates.len())
        .map(|j| if j == 0 { "pop".into() } else { format!("pop_{j}") })
        .collect();
    let mechanism = |j: usize| {
        let (intercept, slope, sigma, covariance) = &estimates[j];
        linear(
            "Y",
            &populations[j],
            *intercept,
            *sigma,
            &[("X", *slope)],
            &format!("fit:Y:{j}"),
            sources[j],
            Some(uncertainty(terms.clone(), covariance.to_vec())),
        )
    };
    let composition = StudyBuilder::mechanism_composition(
        request(vec![linear("X", "pop", 0.0, 1.0, &[], "fit:X", cause, None), mechanism(0)], "pop"),
        &ctx(),
    )
    .ok()?;
    let mut session = MechanismRevisionSession::introduce(composition).ok()?;
    let parent_version = session.version_of("Y")?;
    let mut children = Vec::new();
    for j in 1..estimates.len() {
        let context = RevisionContext {
            population_id: populations[j].clone(),
            regime_id: "observational".into(),
        };
        let version = session
            .specialize("Y", context, mechanism(j), &RevisionOptions::default())
            .ok()?
            .versions()[0];
        children.push((version, sources[j]));
    }
    let member_spec = |version, evidence| PoolingMemberSpec {
        version,
        evidence: vec![evidence],
        row_counts: Vec::new(),
        log_sigma_standard_error: None,
    };
    let pooled = session
        .pool(
            &MechanismPoolingRequest {
                parent: member_spec(parent_version, sources[0]),
                children: children.iter().map(|(v, s)| member_spec(*v, *s)).collect(),
                exchangeability: Exchangeability::ParentAndChildren,
                assumption_id: Some("contexts_are_exchangeable_draws_around_a_common_mean".into()),
                tau: TauTreatment::Fixed(TAU_SQUARED),
                continuity: ContinuityHandling::Refuse,
                joint: Some(JointPoolingSpec {
                    coordinates: None,
                    between: JointBetweenSpec::Fixed(between.to_vec()),
                    covariance_id: "declared_between_context_covariance".into(),
                    members: estimates
                        .iter()
                        .map(|(_, _, _, covariance)| JointMemberSpec {
                            more_versions: Vec::new(),
                            within: JointWithinSpec::Supplied(covariance.to_vec()),
                            evidence_dependence: None,
                        })
                        .collect(),
                }),
            },
            &ledger,
            &ctx(),
        )
        .ok()?;
    Some(pooled)
}

/// The mean vector and row-major covariance of context `member` of a joint pooling.
fn joint_posterior_of(
    n: usize,
    estimates: &[(f64, f64, f64, [f64; 4])],
    between: [f64; 4],
    member: usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    joint_pool(n, estimates, between)?.joint()?.posterior(member)
}

/// The declared between-context covariance of the joint design.
const JOINT_BETWEEN: [f64; 4] = [0.04, 0.02, 0.02, 0.04];

/// One replicate of the joint design: the first specialization's pooled posterior and its
/// realized parameter vector.
fn joint_replicate(n: usize, seed: u64) -> Option<(Vec<f64>, Vec<f64>, [f64; 2])> {
    let mut rng = gaussian(seed);
    // The Cholesky factor of `JOINT_BETWEEN`: [[0.2, 0], [0.1, sqrt(0.03)]].
    let (l00, l10, l11) = (0.2, 0.1, 0.03_f64.sqrt());
    let mut truth = Vec::with_capacity(3);
    let mut fits = Vec::with_capacity(3);
    for _ in 0..3 {
        let (z0, z1) = (rng(), rng());
        let theta = [l00 * z0, COMMON_MEAN + l10 * z0 + l11 * z1];
        let (x, y) = draw_with_intercept(n, &mut rng, theta);
        fits.push(simple_ols(&x, &y)?);
        truth.push(theta);
    }
    let (mean, covariance) = joint_posterior_of(n, &fits, JOINT_BETWEEN, 1)?;
    Some((mean, covariance, truth[1]))
}

/// `n` rows of `X ~ N(0, 1)`, `Y = theta0 + theta1 X + N(0, 1)`.
fn draw_with_intercept(
    n: usize,
    rng: &mut impl FnMut() -> f64,
    theta: [f64; 2],
) -> (Vec<f64>, Vec<f64>) {
    let x: Vec<f64> = (0..n).map(|_| rng()).collect();
    let y: Vec<f64> = x.iter().map(|v| theta[0] + theta[1] * v + rng()).collect();
    (x, y)
}

/// The scored ellipsoid: the squared Mahalanobis distance of the realized vector from the pooled
/// mean must not exceed the chi-square quantile; the interval is `[0, q]` on that distance.
fn joint_region_band(n: usize, seed: u64) -> Option<Band> {
    let (mean, covariance, truth) = joint_replicate(n, seed)?;
    let det = covariance[0] * covariance[3] - covariance[1] * covariance[2];
    if det.is_nan() || det <= 0.0 {
        return None;
    }
    let (d0, d1) = (truth[0] - mean[0], truth[1] - mean[1]);
    let distance = (covariance[3] * d0 * d0 - (covariance[1] + covariance[2]) * d0 * d1
        + covariance[0] * d1 * d1)
        / det;
    Some((0.0, CHI_SQUARED_2, distance))
}

fn joint_marginal_band(n: usize, seed: u64) -> Option<Band> {
    let (mean, covariance, truth) = joint_replicate(n, seed)?;
    let half = Z975 * covariance[3].sqrt();
    Some((mean[1] - half, mean[1] + half, truth[1]))
}

fn joint_construction(query: &str, interval_method: &str, functional: &str) -> Construction {
    construction(
        query,
        "Bayesian",
        interval_method,
        "mechanism_revision.joint_partial_pooling",
        "posterior_covariance_at_fixed_between_context_covariance",
        "full_parameter_covariance",
        "multivariate_normal_hierarchy_flat_common_mean_fixed_covariance",
        functional,
    )
}

#[doc = "antecedent-measurement-group 2715 grid"]
#[doc = "antecedent-measurement-assay capability:structural.mechanism_joint_partial_pooling mechanism_revision.joint_partial_pooling.joint_region.1 cov.mechanism_joint_pooled_vector.dag.bayesian.posterior_normal_ellipsoid.l95.joint_pooled_region_covers_the_context_coefficient_vector.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn joint_pooled_region_covers_the_context_coefficient_vector() {
    measure(
        "joint_pooled_region_covers_the_context_coefficient_vector",
        "hierarchical_multivariate_normal_vectors_fitted_from_rows_known_between_context_covariance",
        "posterior_normal_ellipsoid",
        "structural.mechanism_joint_partial_pooling",
        "mechanism_revision.joint_partial_pooling.joint_region.1",
        &joint_construction(
            "MechanismJointPooledVector",
            "posterior_normal_ellipsoid",
            "pooled_parameter_vector_of_the_first_specialization",
        ),
        SEED_JOINT,
        joint_region_band,
    );
}

#[doc = "antecedent-measurement-group 2716 grid"]
#[doc = "antecedent-measurement-assay capability:structural.mechanism_joint_partial_pooling mechanism_revision.joint_partial_pooling.joint_region.1 cov.mechanism_joint_pooled_slope.dag.bayesian.posterior_normal_wald.l95.joint_pooled_slope_interval_covers_the_context_slope.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn joint_pooled_slope_interval_covers_the_context_slope() {
    measure(
        "joint_pooled_slope_interval_covers_the_context_slope",
        "hierarchical_multivariate_normal_vectors_fitted_from_rows_known_between_context_covariance",
        "posterior_normal_wald",
        "structural.mechanism_joint_partial_pooling",
        "mechanism_revision.joint_partial_pooling.joint_region.1",
        &joint_construction(
            "MechanismJointPooledSlope",
            "posterior_normal_wald",
            "pooled_slope_of_the_first_specialization",
        ),
        SEED_JOINT + 0x1_0000,
        joint_marginal_band,
    );
}

/// The decision contract (hold: 0, act: x_a x_b) over the first member's two pooled parameters,
/// the pooled joint law as its retained belief, and the ranking request that names them.
struct JointDecisionOver {
    decision: serde_json::Value,
    state: serde_json::Value,
    prior_id: String,
}

fn joint_decision_over(law: &DistributionArtifact) -> JointDecisionOver {
    let columns: Vec<ScientificQuantity> = law
        .quantities()
        .iter()
        .cloned()
        .map(|q| ScientificQuantity::try_from(q).unwrap())
        .collect();
    let action = |id: &str, inputs: Vec<ScientificQuantity>, utility: UtilityExpr| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs,
        utility,
    };
    let product =
        UtilityExpr::Mul(Box::new(UtilityExpr::Input(0)), Box::new(UtilityExpr::Input(1)));
    let contract = DecisionContract {
        actions: vec![
            action(
                "hold",
                vec![columns[0].clone()],
                UtilityExpr::Mul(
                    Box::new(UtilityExpr::Input(0)),
                    Box::new(UtilityExpr::Const(0.0)),
                ),
            ),
            action("act", columns.clone(), product),
        ],
        utility_units: "utility".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: columns[0].population_id.clone(),
        horizon: columns[0].horizon,
        structural_policy: StructuralPolicy::ReportOnly,
    };
    let bytes = law.to_bytes("design-ranking-prior").unwrap();
    let retained = RetainedArtifactIdentity::of_bytes(&bytes).to_hex();
    let aligned = AlignedDecisionPriorWire {
        contract: contract_to_json(&contract).unwrap(),
        retained_identity: retained.clone(),
        artifact: bytes,
        identity: law.metadata().identity.clone(),
    };
    let state = serde_json::to_value(ScientificQuantityWire::from(&columns[0])).unwrap();
    let rows: Vec<[f64; 2]> = law.draws().chunks_exact(2).map(|r| [r[0], r[1]]).collect();
    let states: Vec<f64> = rows.iter().map(|r| r[0]).collect();
    JointDecisionOver {
        decision: json!({
            "contract_identity": contract.identity().unwrap(),
            "state_quantity": state,
            "utility_unit": "utility",
            "action_ids": ["hold", "act"],
            "aligned_prior": serde_json::to_value(&aligned).unwrap(),
            "prior": {"kind": "draws", "states": states},
        }),
        state,
        prior_id: retained,
    }
}

fn joint_ranking_request(over: &JointDecisionOver) -> DesignRankingRequestWire {
    serde_json::from_value(json!({
        "decision": over.decision,
        "candidates": [{
            "semantic_id": "study",
            "sample_size": 4,
            "cost": {"amount": 0.0, "unit": "utility"},
            "signal": {
                "prior_id": over.prior_id,
                "state_quantity": over.state,
                "observation_quantity": over.state,
                "rng_seed": 7,
                "evidence_lineage": ["follow-up"],
                "conditional_independence": "iid_given_state",
            },
            "provider": {"kind": "gaussian_mean", "noise_variance": 1.0},
        }],
        "cost_map": {"cost_unit": "utility", "utility_unit": "utility", "utility_per_cost": 1.0},
        "prior_observation_ids": ["obs-prior"],
        "source_digests": ["digest-a"],
        "rng_seed": 5,
        "monte_carlo": {
            "min_batches": 4,
            "max_batches": 4,
            "batch_size": 8,
            "rank_uncertainty_threshold": 0.0,
        },
    }))
    .unwrap()
}

#[doc = "antecedent-measurement-group 2717 once"]
#[doc = "antecedent-measurement-assay capability:structural.mechanism_joint_partial_pooling mechanism_revision.joint_partial_pooling.decision.1 cov.mechanism_joint_pooled_decision.not_applicable.frequentist.none.l95.joint_pooled_belief_decision_attains_the_planted_optimum.v2_validation_not_applicable.point"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn joint_pooled_belief_decision_attains_the_planted_optimum() {
    // Two planted hierarchies: contexts with estimates (1, -0.1), within-context covariance
    // [[2, s], [s, 2]] and between-context covariance 2 I pool to a belief with mean (1, -0.1) and
    // covariance [[22/15, s 19/30], [s 19/30, 22/15]]. The contract (hold: 0, act: x_a x_b) is
    // ranked through the design ranking entry over the retained rows: acting is worth
    // E[a b] = -1/10 + s 19/30, which is 8/15 for s = 1 (the planted optimum is to act) and
    // -11/15 for s = -1 (the planted optimum is to hold, worth 0).
    let truth = [(8.0 / 15.0, 1e-6), (1.0, 0.0), (0.0, 1e-9), (0.0, 0.0)];
    score(
        "joint_pooled_belief_decision_attains_the_planted_optimum",
        "point",
        "mechanism_revision.joint_partial_pooling.decision.1",
        "two_planted_correlations_fixed_between_context_covariance",
        "MechanismJointPooledDecision",
        "structural.mechanism_joint_partial_pooling",
        200,
        || {
            let mut out = Vec::with_capacity(4);
            for sign in [1.0, -1.0] {
                let covariance = [2.0, sign, sign, 2.0];
                let fits = [(1.0, -0.1, 1.0, covariance), (1.0, -0.1, 1.0, covariance)];
                let pooled = joint_pool(100, &fits, [2.0, 0.0, 0.0, 2.0])
                    .expect("the planted hierarchy pools");
                let law = pooled.joint_law(&[0], 4000, &ctx()).expect("the joint law");
                let over = joint_decision_over(&law);
                let evaluated = design_ranking::evaluate(joint_ranking_request(&over), &ctx())
                    .expect("the decision is ranked");
                let value = evaluated.report().prior_expected_utility;
                out.push(value);
                out.push(if value > 0.0 { 1.0 } else { 0.0 });
            }
            out
        },
        &truth,
    );
}

#[doc = "antecedent-measurement-group 2718 once"]
#[doc = "antecedent-measurement-assay capability:structural.mechanism_joint_partial_pooling mechanism_revision.joint_partial_pooling.point.1 cov.mechanism_joint_pooled_point.not_applicable.frequentist.none.l95.joint_pooled_point_matches_the_hand_posterior.v2_validation_not_applicable.point"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn joint_pooled_point_matches_the_hand_posterior() {
    // Two contexts with estimates (1, 0) and (0, 1), covariance [[2, 1], [1, 2]] each and a
    // between-context covariance 2 I: the first context pools to (5/6, 1/6) with covariance
    // [[22/15, 19/30], [19/30, 22/15]].
    let covariance = [2.0, 1.0, 1.0, 2.0];
    let truth = [
        (5.0 / 6.0, 1e-9),
        (1.0 / 6.0, 1e-9),
        (22.0 / 15.0, 1e-9),
        (19.0 / 30.0, 1e-9),
        (19.0 / 30.0, 1e-9),
        (22.0 / 15.0, 1e-9),
    ];
    score(
        "joint_pooled_point_matches_the_hand_posterior",
        "point",
        "mechanism_revision.joint_partial_pooling.point.1",
        "two_correlated_contexts_fixed_between_context_covariance",
        "MechanismJointPooledPoint",
        "structural.mechanism_joint_partial_pooling",
        200,
        || {
            let fits = [(1.0, 0.0, 1.0, covariance), (0.0, 1.0, 1.0, covariance)];
            let (mean, cov) = joint_posterior_of(100, &fits, [2.0, 0.0, 0.0, 2.0], 0)
                .expect("the hand example pools");
            let mut out = mean;
            out.extend(cov);
            out
        },
        &truth,
    );
}

// ------------------------------------------------------------------- stacked and pooled points

/// The standard normal density.
fn normal_density(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

/// A stack of two Gaussian candidates of `Y` given a standard normal `X`, `Y = X + N(0, 1)` and
/// `Y = -X + N(0, 1)`, fitted on disjoint evidence and validated on the rows `x = 1`,
/// `y = (1, -1, 1)`. Returns the stack.
fn gaussian_two_stack() -> StackedMechanismComposition {
    let mut ledger = StudyBuilder::evidence_ledger();
    let fit_positive = add(&mut ledger, "fit rows of the positive slope", 0..100);
    let fit_negative = add(&mut ledger, "fit rows of the negative slope", 100..200);
    let valid = add(&mut ledger, "held-out rows", 200..300);
    let cause = add(&mut ledger, "rows of the cause", 600..700);
    let composition = StudyBuilder::mechanism_composition(
        request(
            vec![
                linear("X", "pop", 0.0, 1.0, &[], "fit:X", cause, None),
                linear("Y", "pop", 0.0, 1.0, &[("X", 1.0)], "fit:Y", fit_positive, None),
            ],
            "pop",
        ),
        &ctx(),
    )
    .unwrap();
    let mut session = MechanismRevisionSession::introduce(composition).unwrap();
    let current = session.version_of("Y").unwrap();
    let negative =
        linear("Y", "pop", 0.0, 1.0, &[("X", -1.0)], "fit:Y:negative", fit_negative, None);
    let alternative =
        session.add_alternative("Y", negative, &RevisionOptions::default()).unwrap().versions()[0];
    let candidates = vec![
        StackCandidate {
            label: "positive".into(),
            composition: session.composition().unwrap().clone(),
            version: Some(current),
        },
        StackCandidate {
            label: "negative".into(),
            composition: session.composition_with(&[alternative], &ctx()).unwrap(),
            version: Some(alternative),
        },
    ];
    session
        .stack(
            candidates,
            StackValidation::Gaussian(SampleTable {
                variables: vec!["X".into(), "Y".into()],
                columns: vec![vec![1.0; 3], vec![1.0, -1.0, 1.0]],
            }),
            vec![
                EvidenceMembership::new(EvidenceRole::Fit, [fit_positive, fit_negative]),
                EvidenceMembership::new(EvidenceRole::Validation, [valid]),
            ],
            &ledger,
            StackingConfig::new(30, 4),
            &ctx(),
        )
        .unwrap()
}

#[doc = "antecedent-measurement-group 2724 once"]
#[doc = "antecedent-measurement-assay capability:structural.mechanism_revision_stacked_composition mechanism_revision.stacked_composition.point.1 cov.mechanism_stacked_point.not_applicable.frequentist.none.l95.stacked_point_matches_the_closed_form_weight.v2_validation_not_applicable.point"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn stacked_point_matches_the_closed_form_weight() {
    // On the rows y = (1, -1, 1) at x = 1 the log score of the mixture is
    // 2 ln(w u + (1 - w) v) + ln(w v + (1 - w) u) with u the standard normal density at 0 and
    // v at 2, which is maximal at w = (2u - v) / (3 (u - v)). The mixture contrast of
    // E[Y | do(X = 1)] is w * 1 + (1 - w) * (-1) = 2 w - 1, and the stacked outcome law is the
    // mixture of N(1, 1) and N(-1, 1) at the weights.
    let (u, v) = (normal_density(0.0), normal_density(2.0));
    let weight = (2.0 * u - v) / (3.0 * (u - v));
    let truth = [
        (weight, 1e-5),
        (1.0 - weight, 1e-5),
        (2.0 * weight - 1.0, 1e-4),
        (1.0, 1e-9),
        (1.0, 1e-9),
        (-1.0, 1e-9),
        (1.0, 1e-9),
    ];
    score(
        "stacked_point_matches_the_closed_form_weight",
        "point",
        "mechanism_revision.stacked_composition.point.1",
        "two_gaussian_structures_opposite_slopes",
        "MechanismStackedPoint",
        "structural.mechanism_revision_stacked_composition",
        3,
        || {
            let stacked = gaussian_two_stack();
            let weights = stacked.weights().weights().to_vec();
            let contrast = stacked
                .mixture_mean_contrast(&MeanContrast {
                    outcome: "Y".into(),
                    arms: vec![ContrastArm { weight: 1.0, interventions: vec![("X".into(), 1.0)] }],
                })
                .unwrap();
            let mixture = stacked.outcome_mixture(&[("X", 1.0)], "Y").unwrap();
            let components = mixture.components();
            assert_eq!(components.len(), 2);
            vec![
                weights[0],
                weights[1],
                contrast,
                components[0].1,
                components[0].2,
                components[1].1,
                components[1].2,
            ]
        },
        &truth,
    );
}

/// The pooling of two scalar contexts, the parent and one specialization, with the estimates
/// `(intercept, coefficient, variance)` reported for each and the between-context variance
/// declared.
fn scalar_pool(
    estimates: [(f64, f64, f64); 2],
    tau_squared: f64,
) -> antecedent::PooledMechanismSet {
    let mut ledger = StudyBuilder::evidence_ledger();
    let parent_rows = add(&mut ledger, "context 0", 0..100);
    let child_rows = add(&mut ledger, "context 1", 100..200);
    let cause = add(&mut ledger, "rows of the cause", 200..300);
    let terms = vec![ParameterTerm::Intercept, ParameterTerm::Coefficient("X".into())];
    let mechanism =
        |population: &str, (intercept, slope, variance): (f64, f64, f64), artifact, rows| {
            linear(
                "Y",
                population,
                intercept,
                1.0,
                &[("X", slope)],
                artifact,
                rows,
                Some(uncertainty(terms.clone(), vec![variance, 0.0, 0.0, variance])),
            )
        };
    let composition = StudyBuilder::mechanism_composition(
        request(
            vec![
                linear("X", "pop", 0.0, 1.0, &[], "fit:X", cause, None),
                mechanism("pop", estimates[0], "fit:Y", parent_rows),
            ],
            "pop",
        ),
        &ctx(),
    )
    .unwrap();
    let mut session = MechanismRevisionSession::introduce(composition).unwrap();
    let parent_version = session.version_of("Y").unwrap();
    let child_version = session
        .specialize(
            "Y",
            RevisionContext { population_id: "pop_b".into(), regime_id: "observational".into() },
            mechanism("pop_b", estimates[1], "fit:Y:pop_b", child_rows),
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
    session
        .pool(
            &MechanismPoolingRequest {
                parent: member(parent_version, parent_rows),
                children: vec![member(child_version, child_rows)],
                exchangeability: Exchangeability::ParentAndChildren,
                assumption_id: Some("contexts_are_exchangeable_draws_around_a_common_mean".into()),
                tau: TauTreatment::Fixed(tau_squared),
                continuity: ContinuityHandling::Refuse,
                joint: None,
            },
            &ledger,
            &ctx(),
        )
        .unwrap()
}

#[doc = "antecedent-measurement-group 2725 once"]
#[doc = "antecedent-measurement-assay capability:structural.mechanism_partial_pooling mechanism_revision.partial_pooling.point.1 cov.mechanism_pooled_point.not_applicable.frequentist.none.l95.pooled_point_matches_the_hand_shrinkage.v2_validation_not_applicable.point"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn pooled_point_matches_the_hand_shrinkage() {
    // Coefficient estimates (0.5, 0.9) and intercept estimates (0.2, 0.6), both with variances
    // (0.01, 0.04), pooled at the declared tau^2 = 0.04. The precisions 1 / (v + tau^2) are 20
    // and 12.5, so the common means are (20 * 0.5 + 12.5 * 0.9) / 32.5 and
    // (20 * 0.2 + 12.5 * 0.6) / 32.5, the own weights tau^2 / (tau^2 + v) are 0.8 and 0.5, and
    // each pooled value is B y + (1 - B) mu.
    let common_coefficient = (20.0 * 0.5 + 12.5 * 0.9) / 32.5;
    let common_intercept = (20.0 * 0.2 + 12.5 * 0.6) / 32.5;
    let truth = [
        (0.8 * 0.2 + 0.2 * common_intercept, 1e-9),
        (0.8 * 0.5 + 0.2 * common_coefficient, 1e-9),
        (0.5 * 0.6 + 0.5 * common_intercept, 1e-9),
        (0.5 * 0.9 + 0.5 * common_coefficient, 1e-9),
        (0.04, 1e-12),
        (0.8, 1e-9),
        (0.5, 1e-9),
    ];
    score(
        "pooled_point_matches_the_hand_shrinkage",
        "point",
        "mechanism_revision.partial_pooling.point.1",
        "two_contexts_fixed_between_context_variance",
        "MechanismPooledPoint",
        "structural.mechanism_partial_pooling",
        200,
        || {
            let pooled = scalar_pool([(0.2, 0.5, 0.01), (0.6, 0.9, 0.04)], 0.04);
            let linear_parts = |form: &MechanismForm| {
                let MechanismForm::LinearGaussian { intercept, coefficients, .. } = form else {
                    panic!("a pooled linear-Gaussian mechanism");
                };
                (*intercept, coefficients[0].1)
            };
            let (parent_intercept, parent_coefficient) =
                linear_parts(pooled.pooled().parent().form());
            let (child_intercept, child_coefficient) =
                linear_parts(pooled.pooled().children()[0].form());
            let coefficient_term = &pooled.pooled().terms()[1];
            vec![
                parent_intercept,
                parent_coefficient,
                child_intercept,
                child_coefficient,
                coefficient_term.tau_squared(),
                coefficient_term.own_weights()[0],
                coefficient_term.own_weights()[1],
            ]
        },
        &truth,
    );
}
