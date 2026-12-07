//! Repeated-sampling measurement of the mechanism revision units against simulated truth.
//!
//! Both assays run the facade end to end on simulated rows and score a first-order Wald band
//! the test builds from the standard error the route reports, against the true value of the
//! simulated model. The routes publish points; the band is the construction scored, not a
//! claim the product makes.
//!
//! * `stacked_contrast`: two alternative structures of `Y` given `X`, one true. The data are
//!   `X ~ N(0, 1)` and `Y = X + N(0, 1)`. Alternative `slope` is fitted by least squares on a
//!   fit sample, alternative `null` has no effect of `X` (its intercept is the fitted mean).
//!   Both are stacked on an independent held-out sample, and the band is the stacked contrast
//!   `E[Y | do(X = 1)] - E[Y | do(X = 0)]` plus or minus the normal quantile times the square
//!   root of the reported variance under the assumption-free bound across candidates. The
//!   truth is the contrast 1.
//! * `pooled_coefficient`: three contexts whose coefficients are drawn around a common mean
//!   with a known between-context variance (`theta_j ~ N(0.5, tau^2)`), each estimated with
//!   a known variance. The parent and two specializations are pooled at the true between-context
//!   variance, and the band is the pooled coefficient of the first specialization plus or minus
//!   the normal quantile times its reported posterior standard error. The truth is that
//!   context's realized coefficient. With a flat prior on the common mean and known between-context
//!   variance the posterior band is exact under this hierarchy.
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
use antecedent_model::compose::stacked::CandidateDependence;
use antecedent_model::compose::{
    ContrastArm, Domain, MeanContrast, MechanismForm, MechanismUncertainty, ParameterTerm,
    SampleTable, UncertaintyMeaning,
};
use common::measurement::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, gaussian, grid_n,
    grid_seed, map_replicates, n_sim,
};

const BASE_ROWS: usize = 200;
const SEED_STACKED: u64 = 0x4D52_0001;
const SEED_POOLED: u64 = 0x4D52_0002;
/// The 0.975 normal quantile.
const Z975: f64 = 1.959_963_984_540_054;
const STACK_REPLICATES: usize = 100;
/// The between-context variance of the pooled design, known to the pooling.
const TAU_SQUARED: f64 = 0.04;
/// The reported variance of each context's coefficient estimate.
const ESTIMATE_VARIANCE: f64 = 0.04;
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

fn construction(query: &str, estimator: &str, se_kind: &str, dependence: &str) -> Construction {
    Construction {
        query: query.into(),
        graph_class: "Dag".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: estimator.into(),
        interval_method: "delta_method_wald".into(),
        se_kind: se_kind.into(),
        dependence: dependence.into(),
        posterior: String::new(),
        functional: "mean_contrast_do_x_1_minus_0".into(),
        identification: "point".into(),
        reported_level: REPORTED_LEVEL,
        unit: None,
    }
}

fn measure(
    test: &'static str,
    dgp: &'static str,
    capability: &str,
    product: &'static str,
    construction: &Construction,
    seed_base: u64,
    band: fn(usize, u64) -> Option<(f64, f64, f64)>,
) {
    let n = grid_n(BASE_ROWS);
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp, interval: "delta_method_wald" },
        REPORTED_LEVEL,
    )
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

// -------------------------------------------------------------------------- stacking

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

fn root(source: SourceId, n: usize) -> MechanismInput {
    linear(
        "X",
        "pop",
        0.0,
        1.0,
        &[],
        "fit:X",
        source,
        Some(uncertainty(vec![ParameterTerm::Intercept], vec![1.0 / n as f64])),
    )
}

/// One replicate: the band of the stacked contrast and the true contrast, or `None` when the
/// route refuses the simulated data. The tuple is the low and high end and the truth.
fn stacked_band(n: usize, seed: u64) -> Option<(f64, f64, f64)> {
    const TRUE_SLOPE: f64 = 1.0;
    // E[Y | do(X = 1)] - E[Y | do(X = 0)] under `Y = TRUE_SLOPE * X + e`.
    const TRUE_CONTRAST: f64 = TRUE_SLOPE;
    let mut rng = gaussian(seed);
    let (fit_x, fit_y) = draw(n, &mut rng, TRUE_SLOPE);
    let (valid_x, valid_y) = draw(n, &mut rng, TRUE_SLOPE);
    let (intercept, slope, sigma, covariance) = simple_ols(&fit_x, &fit_y)?;
    let mean = fit_y.iter().sum::<f64>() / n as f64;
    let spread = (fit_y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n as f64 - 1.0)).sqrt();

    let mut ledger = StudyBuilder::evidence_ledger();
    let rows = n as u64;
    let fit_slope = add(&mut ledger, "fit rows of the slope structure", 0..rows);
    let fit_null = add(&mut ledger, "fit rows of the null structure", rows..2 * rows);
    let valid = add(&mut ledger, "held-out rows", 2 * rows..3 * rows);
    let fit_x_source = add(&mut ledger, "rows of the cause", 3 * rows..4 * rows);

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
        mean,
        spread,
        &[("X", 0.0)],
        "fit:Y:null",
        fit_null,
        Some(uncertainty(
            vec![ParameterTerm::Intercept, ParameterTerm::Coefficient("X".into())],
            vec![spread * spread / n as f64, 0.0, 0.0, 0.0],
        )),
    );
    let composition = StudyBuilder::mechanism_composition(
        request(vec![root(fit_x_source, n), slope_y], "pop"),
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
                StackCandidate { label: "slope".into(), composition: first, version: Some(current) },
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
    let reported = stacked
        .mean_contrast_uncertainty(&slope_contrast(), CandidateDependence::AssumptionFreeBound)
        .ok()?;
    let half = Z975 * reported.variance().sqrt();
    Some((reported.point() - half, reported.point() + half, TRUE_CONTRAST))
}

#[doc = "antecedent-measurement-group 2694 grid"]
#[doc = "antecedent-measurement-assay capability:structural.mechanism_revision_stacked_composition mechanism_revision.stacked_composition.point.1 cov.mechanism_stacked_contrast.dag.frequentist.delta_method_wald.l95.stacked_contrast_band_covers_the_true_contrast.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn stacked_contrast_band_covers_the_true_contrast() {
    measure(
        "stacked_contrast_band_covers_the_true_contrast",
        "two_structures_one_true_gaussian_slope_closed_form_contrast",
        "structural.mechanism_revision_stacked_composition",
        "mechanism_revision.stacked_composition.point.1",
        &construction(
            "MechanismStackedContrast",
            "mechanism_revision.stacked_contrast",
            "assumption_free_candidate_variance_bound",
            "assumption_free_upper_bound",
        ),
        SEED_STACKED,
        stacked_band,
    );
}

// -------------------------------------------------------------------------- pooling

/// One replicate: the band of the first specialization's pooled coefficient and its realized
/// true coefficient. The row count sets the evidence sources only: the pooling takes the
/// reported estimate variances as known.
fn pooled_band(n: usize, seed: u64) -> Option<(f64, f64, f64)> {
    let mut rng = gaussian(seed);
    let tau = TAU_SQUARED.sqrt();
    let noise = ESTIMATE_VARIANCE.sqrt();
    let truth: Vec<f64> = (0..3).map(|_| COMMON_MEAN + tau * rng()).collect();
    let estimates: Vec<f64> = truth.iter().map(|t| t + noise * rng()).collect();
    let law = |variance: f64| {
        uncertainty(
            vec![ParameterTerm::Intercept, ParameterTerm::Coefficient("X".into())],
            vec![variance, 0.0, 0.0, variance],
        )
    };

    let mut ledger = StudyBuilder::evidence_ledger();
    let rows = n as u64;
    let sources: Vec<SourceId> = (0..3)
        .map(|j| add(&mut ledger, &format!("context {j}"), j * rows..(j + 1) * rows))
        .collect();
    let cause = add(&mut ledger, "rows of the cause", 3 * rows..4 * rows);
    let populations = ["pop", "pop_b", "pop_c"];
    let parent = linear(
        "Y",
        populations[0],
        0.0,
        1.0,
        &[("X", estimates[0])],
        "fit:Y",
        sources[0],
        Some(law(ESTIMATE_VARIANCE)),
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
        let input = linear(
            "Y",
            populations[j],
            0.0,
            1.0,
            &[("X", estimates[j])],
            &format!("fit:Y:{}", populations[j]),
            sources[j],
            Some(law(ESTIMATE_VARIANCE)),
        );
        let version =
            session.specialize("Y", context, input, &RevisionOptions::default()).ok()?.versions()[0];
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
    let position = law.parameters.iter().position(|t| *t == ParameterTerm::Coefficient("X".into()))?;
    let half = Z975 * law.covariance[position * k + position].sqrt();
    Some((value - half, value + half, truth[1]))
}

#[doc = "antecedent-measurement-group 2695 grid"]
#[doc = "antecedent-measurement-assay capability:structural.mechanism_partial_pooling mechanism_revision.partial_pooling.point.1 cov.mechanism_pooled_coefficient.dag.frequentist.delta_method_wald.l95.pooled_coefficient_band_covers_the_realized_coefficient.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn pooled_coefficient_band_covers_the_realized_coefficient() {
    let design = Construction {
        functional: "pooled_coefficient_of_the_first_specialization".into(),
        ..construction(
            "MechanismPooledCoefficient",
            "mechanism_revision.partial_pooling",
            "posterior_standard_error_at_fixed_between_context_variance",
            "diagonal_parameter_covariance",
        )
    };
    measure(
        "pooled_coefficient_band_covers_the_realized_coefficient",
        "hierarchical_normal_coefficients_known_between_context_variance",
        "structural.mechanism_partial_pooling",
        "mechanism_revision.partial_pooling.point.1",
        &design,
        SEED_POOLED,
        pooled_band,
    );
}
