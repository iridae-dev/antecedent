//! Measurement assays for decision-evidence, graph-imputation decision and event-forecast
//! capabilities that publish a product and had no source assay.
//!
//! * A retained panel posterior conditioned on a compiled excursion (one component, and two
//!   components with the experiment's own covariance) has the posterior weights and response
//!   means of the declared Gaussian likelihood written out independently: prior mass times the
//!   likelihood ratio of each retained draw, normalized.
//! * A whole-subject static-regime bootstrap of two outcomes, the second exactly twice the first,
//!   keeps that identity in every replicate, and its covariance is the sample covariance of the
//!   replicates.
//! * A graph-imputation effect decision on an outcome `1 + 2 t + x + 1.5 t x` reads the effect
//!   `2 + 1.5 * mean(x)` and the threshold decides it.
//! * The Hawkes parameter bridge carries `intercept + slope` times the direct mass
//!   `alpha (1 - exp(-beta h))` of the kernel the challenge fitted.
//! * The recursive-refit count interval covers an exchangeable future count of an independent
//!   cluster-process simulator at 0.90.
//!
//! Ignored tests run via `assurance/measurement.sh`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]
#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "small deterministic fixtures keep their exact calculations in one place"
)]

mod common;

#[path = "../../../examples/rust/joint_panel_fixture.rs"]
mod fixture;

#[allow(dead_code, reason = "the count assay reads the branching simulator only")]
#[path = "events_support/cluster_oracle.rs"]
mod cluster_truth;

use std::sync::Arc;

use antecedent::Study;
use antecedent::analysis::joint_panel::*;
use antecedent_contract::bridge::*;
use antecedent_contract::evidence_ledger::*;
use antecedent_core::{ExecutionContext, TargetForm};
use antecedent_estimate::joint_panel::{PanelInference, PanelPrior};

use common::measurement::{
    Construction, CoverageTally, RecordKey, SampleGrid, ScopeFacts, grid_seed, map_replicates,
    n_sim,
};

const LEVEL: f64 = 0.95;

fn construction(query: &str, inference: &str, unit: &str) -> Construction {
    Construction {
        query: query.into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: inference.into(),
        estimator: String::new(),
        interval_method: "none".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    }
}

#[allow(clippy::too_many_arguments, reason = "one exact fixture names its whole record")]
fn exact(
    unit: &'static str,
    product: &'static str,
    test: &'static str,
    label: &'static str,
    query: &str,
    inference: &str,
    rows: u64,
    values: &[f64],
    passed: bool,
) {
    assert!(passed, "{test}: {values:?}");
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: label, interval: "none" }, LEVEL)
            .labelled(label)
            .measures("capability", unit)
            .for_product(product);
    tally.bind_validation(
        &construction(query, inference, unit),
        ScopeFacts {
            row_count: rows,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values.to_vec(), passed);
    tally.assert_exact_fixture("within_the_reference_tolerance");
}

// ================================================================ panel excursion bridges

fn cached_context(seed: u64) -> ExecutionContext {
    let mut ctx = ExecutionContext::for_tests(seed)
        .with_admission(antecedent_core::execution::AdmissionPool::fixed(4, u64::MAX));
    ctx.parallelism =
        antecedent_core::Parallelism::bounded(antecedent_core::NonZeroThreadCount::new(4).unwrap());
    ctx.cache_policy = antecedent_core::execution::CachePolicy::enabled(None);
    ctx
}

/// The workflow fixture's lag-zero panel, fitted once under Bayesian inference.
fn panel_for_excursion_bridge(ctx: &ExecutionContext) -> JointPanelResult {
    let data = fixture::source_lag_zero();
    let sampler = antecedent_estimate::joint_panel::PanelSamplingOptions {
        chains: 2,
        warmup: 20,
        draws: 128,
        max_rhat: 1.0e6,
        min_ess: 1.0,
        ..antecedent_estimate::joint_panel::PanelSamplingOptions::default()
    };
    let request = fixture::request_lag_zero(
        &data,
        PanelInference::Bayesian { prior: PanelPrior::default(), sampler },
    );
    Study::prepare_joint_panel(data, request, ctx).unwrap().estimate(ctx).unwrap()
}

struct ExperimentFixture {
    update: PanelExperimentUpdate,
    ledger: EvidenceLedger,
    coefficients: Vec<f64>,
}

/// A small panel posterior keeps uncertainty for the update: the standard error of the sample
/// mean is a sixth of the spread of the predicted observations.
fn likelihood_variance(predicted: &[f64], sample_size: u64, sharp: f64) -> f64 {
    if predicted.len() >= 1_000 {
        return sharp;
    }
    let high = predicted.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let low = predicted.iter().copied().fold(f64::INFINITY, f64::min);
    sample_size as f64 * ((high - low) / 6.0).powi(2)
}

fn declared_bridge(
    target: &antecedent_contract::ScientificQuantity,
    slope_mean: f64,
    slope_variance: f64,
    covariance: f64,
) -> BridgeContract {
    let mut experiment_quantity = target.clone();
    experiment_quantity.functional_id = "experimental_sample_mean".into();
    let setting = ExposureSetting {
        population_id: target.population_id.clone(),
        time_start: "program_period:23".into(),
        time_end: "program_period:23".into(),
        dose: 1.0,
        dose_units: "declared_joint_program".into(),
        duration: 1.0,
        duration_units: "panel_period".into(),
        exposure_regime: target.regime_id.clone(),
    };
    let bridge = BridgeContract {
        kind: BridgeKind::ParameterInterventionResponse,
        source: BridgeEndpoint {
            quantity: experiment_quantity,
            class: QuantityClass::ModelParameter,
        },
        target: BridgeEndpoint {
            quantity: target.clone(),
            class: QuantityClass::InterventionResponse,
        },
        source_value: ValueKind::Mean,
        target_value: ValueKind::Mean,
        evidence_scope: BridgeScope {
            population_id: target.population_id.clone(),
            regime_id: target.regime_id.clone(),
        },
        mapping: BridgeMapping::Affine { intercept: 0.0, slope: slope_mean },
        assumptions: vec![BridgeAssumption {
            id: "declared_experiment_likelihood".into(),
            kind: AssumptionKind::ParameterInterpretation,
            statement: "The experimental Gaussian mean maps to this exact future joint-response \
                        contrast under frozen modular conditioning"
                .into(),
            evidence: Some("geo_experiment".into()),
        }],
        transport: None,
        mapping_uncertainty: Some(MappingUncertainty {
            id: "paired_mapping".into(),
            intercept_variance: 0.0,
            slope_variance,
            intercept_slope_covariance: 0.0,
        }),
        source_dependence: Some(SourceMappingDependence::SlopeCovariance {
            covariance,
            evidence: "retained_joint_slots".into(),
        }),
        estimand_bridge: Some(EstimandBridge {
            id: "exact_program_translation".into(),
            experiment_id: "geo_experiment".into(),
            experiment: setting.clone(),
            target: setting,
            recency_delta: 0.0,
            recency_units: "panel_period".into(),
            spend_delta: 0.0,
            spend_units: "declared_joint_program".into(),
        }),
    };
    bridge.check_support().unwrap();
    bridge
}

fn fixture_ledger(original: &JointPanelResult) -> (EvidenceLedger, SourceId, SourceId, SourceId) {
    let mut ledger = EvidenceLedger::new();
    let model = ledger
        .add_source(
            SourceDeclaration::new(
                original.dependency_identity().to_hex(),
                SourceKind::FittedModel,
            )
            .with_observations([ObservationId::from_key("panel", b"source")]),
        )
        .unwrap();
    let mapping = ledger
        .add_source(
            SourceDeclaration::new("mapping", SourceKind::FittedModel)
                .with_observations([ObservationId::from_key("mapping", b"source")]),
        )
        .unwrap();
    let experiment = ledger
        .add_source(
            SourceDeclaration::new("geo_experiment", SourceKind::Experiment)
                .with_observations([ObservationId::from_key("geo", b"observed")]),
        )
        .unwrap();
    (ledger, model, mapping, experiment)
}

fn experiment_fixture(original: &JointPanelResult) -> ExperimentFixture {
    let functional = JointPanelResponseFunctional::TerminalMean;
    let prior = original.numerical_project_law_source(&functional).unwrap();
    let width = prior.shape()[1];
    let TargetForm::Contrast(contrast) = original.request().target.form() else {
        panic!("assembled target")
    };
    let mut coefficients = vec![0.0; width];
    for term in contrast.terms() {
        let index =
            original.request().worlds.iter().position(|world| world.world == term.world).unwrap();
        coefficients[index] = term.coefficient;
    }
    let states = prior
        .draws()
        .chunks_exact(width)
        .map(|row| row.iter().zip(&coefficients).map(|(value, weight)| value * weight).sum::<f64>())
        .collect::<Vec<_>>();
    let n = states.len();
    let center = states.iter().sum::<f64>() / n as f64;
    let slopes = (0..n).map(|slot| if slot % 2 == 0 { 0.95 } else { 1.05 }).collect::<Vec<_>>();
    let slope_mean = slopes.iter().sum::<f64>() / n as f64;
    let slope_variance =
        slopes.iter().map(|value| (value - slope_mean).powi(2)).sum::<f64>() / n as f64;
    let covariance = slopes
        .iter()
        .zip(&states)
        .map(|(slope, value)| (slope - slope_mean) * (value - center))
        .sum::<f64>()
        / n as f64;
    let target = original.experiment_quantity(&functional).unwrap();
    let bridge = declared_bridge(&target, slope_mean, slope_variance, covariance);
    let (ledger, model, mapping, experiment) = fixture_ledger(original);
    let predicted =
        states.iter().zip(&slopes).map(|(value, slope)| value / slope).collect::<Vec<_>>();
    let observed = predicted.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let observation_variance = likelihood_variance(&predicted, 100, 1e-5);
    let update = PanelExperimentUpdate {
        bridge,
        functional,
        observed_mean: observed,
        observation_variance,
        sample_size: 100,
        modular_policy: PanelExperimentModularPolicy::FrozenJointImportance,
        mapping: PanelExperimentMapping {
            dependency: original.dependency_identity(),
            intercepts: vec![0.0; n],
            slopes,
        },
        evidence: PanelExperimentEvidence { model, prior_origins: vec![], experiment, mapping },
    };
    ExperimentFixture { update, ledger, coefficients }
}

/// The declared modular finite-law update written from its definition, independently of the
/// production conditioning: each retained draw's prior mass times its Gaussian likelihood ratio,
/// normalized, and the response means under those weights. Returns the published weights and
/// means and whether they match.
fn single_component_reference(
    original: &JointPanelResult,
    updated: &PanelExperimentResult,
    fixture: &ExperimentFixture,
) -> (Vec<f64>, bool) {
    let prior = original.numerical_project_law_source(&fixture.update.functional).unwrap();
    let posterior = updated.numerical_law_source(&fixture.ledger).unwrap();
    let width = fixture.coefficients.len();
    let experiment = &fixture.update;
    let variance = experiment.observation_variance / experiment.sample_size as f64;
    let means = prior
        .draws()
        .chunks_exact(width)
        .enumerate()
        .map(|(slot, row)| {
            let target = row.iter().zip(&fixture.coefficients).map(|(v, c)| v * c).sum::<f64>();
            (target - experiment.mapping.intercepts[slot]) / experiment.mapping.slopes[slot]
        })
        .collect::<Vec<_>>();
    let anchor = *means
        .iter()
        .min_by(|a, b| {
            (experiment.observed_mean - **a)
                .abs()
                .total_cmp(&(experiment.observed_mean - **b).abs())
        })
        .unwrap();
    let default_mass = 1.0 / means.len() as f64;
    let unnormalized = means
        .iter()
        .enumerate()
        .map(|(slot, m)| {
            let prior_mass = prior.metadata().weights.as_ref().map_or(default_mass, |w| w[slot]);
            let exponent =
                (m - anchor) * (2.0 * experiment.observed_mean - m - anchor) / (2.0 * variance);
            prior_mass * exponent.exp()
        })
        .collect::<Vec<_>>();
    let normalizer = unnormalized.iter().sum::<f64>();
    let weights = posterior.metadata().weights.clone().unwrap_or_default();
    let mut passed = weights.len() == unnormalized.len();
    for (reference, actual) in unnormalized.iter().zip(&weights) {
        passed &= (reference / normalizer - actual).abs() < 1e-10;
    }
    let (_, updated_means) = updated.response_means(&fixture.ledger).unwrap();
    for (coordinate, actual) in updated_means.iter().enumerate() {
        let reference = prior
            .draws()
            .chunks_exact(width)
            .zip(&unnormalized)
            .map(|(row, weight)| row[coordinate] * weight / normalizer)
            .sum::<f64>();
        passed &= (reference - actual).abs() < 1e-9;
    }
    let mut values = weights;
    values.extend(updated_means.iter().copied());
    (values, passed)
}

#[doc = "antecedent-measurement-group 2312 once"]
#[doc = "antecedent-measurement-assay capability:design_based.excursion_panel_bridge decision_evidence.excursion_panel_bridge.posterior cov.panel_excursion_update.not_applicable.bayesian.none.l95.compiled_excursion_update_matches_the_gaussian_likelihood.v2_validation_not_applicable.independent_likelihood"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn compiled_excursion_update_matches_the_gaussian_likelihood() {
    use antecedent::decision_evidence::{
        Exposure, JointExcursionDesign, OutcomeComponent,
        compile_and_evidence_from_joint_excursion, compile_joint_excursion,
        compiled_excursion_quantity, condition_panel_on_compiled_excursion,
    };
    let test = "compiled_excursion_update_matches_the_gaussian_likelihood";
    let ctx = cached_context(20_261_029);
    let original = panel_for_excursion_bridge(&ctx);
    let units = 40usize;
    let periods = 3usize;
    let n = units * periods;
    let assignment: Vec<_> = (0..n).map(|i| (i * 7 + i / periods) % 11 < 5).collect();
    let y: Vec<_> = (0..n)
        .map(|i| {
            1.0 + (i / periods) as f64 * 0.01
                + if !i.is_multiple_of(periods) && assignment[i - 1] { 0.2 } else { 0.0 }
        })
        .collect();
    let design = compile_joint_excursion(JointExcursionDesign {
        unit_ids: (0..units).flat_map(|u| (0..periods).map(move |_| format!("geo-{u}"))).collect(),
        periods: (0..units).flat_map(|_| 0..i64::try_from(periods).unwrap()).collect(),
        treatment_probabilities: vec![0.5; n],
        lag: 1,
        min_probability: 0.1,
        assignment_law_id: "weekly-law".into(),
        independent_units_assumption_id: "independent-geos".into(),
        administrative_followup_assumption_id: "administrative".into(),
        consistency_assumption_id: "consistency".into(),
    })
    .unwrap();
    let target = original.experiment_quantity(&JointPanelResponseFunctional::TerminalMean).unwrap();
    let source = compile_and_evidence_from_joint_excursion(
        &design,
        &[&y],
        &assignment,
        "excursion",
        &target.population_id,
        ("on", "off"),
        target.horizon,
        vec![OutcomeComponent {
            name: "y".into(),
            variable_id: target.variable_id.clone(),
            units: target.units.clone(),
        }],
        Exposure::NoBetweenUnitInterference { assumption_id: "isolation".into() },
        &ctx,
    )
    .unwrap();
    let mut fixture = experiment_fixture(&original);
    let experiment = fixture
        .ledger
        .add_source(
            SourceDeclaration::new(
                source.source().dependency_identity().to_hex(),
                SourceKind::Experiment,
            )
            .with_observations([ObservationId::from_key("excursion", b"original")]),
        )
        .unwrap();
    fixture.update.evidence.experiment = experiment;
    fixture.update.observed_mean =
        source.numerical_evidence().treated_means[0] - source.numerical_evidence().control_means[0];
    fixture.update.sample_size = units as u64;
    fixture.update.bridge.source.quantity = compiled_excursion_quantity(&source, "y").unwrap();
    fixture.update.bridge.evidence_scope = BridgeScope {
        population_id: target.population_id.clone(),
        regime_id: fixture.update.bridge.source.quantity.regime_id.clone(),
    };
    let translation = fixture.update.bridge.estimand_bridge.as_mut().unwrap();
    translation.experiment_id = source.source().dependency_identity().to_hex();
    translation.experiment.population_id = target.population_id.clone();
    translation.experiment.exposure_regime =
        fixture.update.bridge.source.quantity.regime_id.clone();
    fixture.update.bridge.assumptions.push(BridgeAssumption {
        id: "gaussian-excursion".into(),
        kind: AssumptionKind::Additional,
        statement: "The excursion estimate has the explicitly declared Gaussian sampling model \
                    and known variance"
            .into(),
        evidence: None,
    });
    let updated = condition_panel_on_compiled_excursion(
        &original,
        source,
        "y",
        fixture.update.clone(),
        "gaussian-excursion",
        &fixture.ledger,
        &ctx,
    )
    .unwrap_or_else(|error| panic!("{test}: {error:?}"));
    let (panel_update, _) = updated.into_parts();
    let (values, passed) = single_component_reference(&original, &panel_update, &fixture);
    exact(
        "design_based.excursion_panel_bridge",
        "decision_evidence.excursion_panel_bridge.posterior",
        test,
        "independent_likelihood",
        "PanelExcursionUpdate",
        "Bayesian",
        n as u64,
        &values,
        passed,
    );
}

/// The workflow's translated fixture (case 0, uncertain paired mapping) of one functional.
fn translated_fixture(
    original: &JointPanelResult,
    functional: JointPanelResponseFunctional,
) -> ExperimentFixture {
    let mut fixture = experiment_fixture(original);
    let law = original.numerical_project_law_source(&functional).unwrap();
    let width = fixture.coefficients.len();
    let states = law
        .draws()
        .chunks_exact(width)
        .map(|row| row.iter().zip(&fixture.coefficients).map(|(v, c)| v * c).sum::<f64>())
        .collect::<Vec<_>>();
    let n = states.len() as f64;
    let mean = |x: &[f64]| x.iter().sum::<f64>() / n;
    let cov = |x: &[f64], y: &[f64]| {
        let (mx, my) = (mean(x), mean(y));
        x.iter().zip(y).map(|(a, b)| (a - mx) * (b - my)).sum::<f64>() / n
    };
    let state_mean = mean(&states);
    let slopes = states.iter().map(|v| 1.2 + 0.04 * (v - state_mean).tanh()).collect::<Vec<_>>();
    let intercepts =
        states.iter().map(|v| 0.15 + 0.02 * (v - state_mean).tanh()).collect::<Vec<_>>();
    let target = original.experiment_quantity(&functional).unwrap();
    let mut bridge =
        declared_bridge(&target, mean(&slopes), cov(&slopes, &slopes), cov(&slopes, &states));
    bridge.mapping = BridgeMapping::Affine { intercept: mean(&intercepts), slope: mean(&slopes) };
    let uncertainty = bridge.mapping_uncertainty.as_mut().unwrap();
    uncertainty.intercept_variance = cov(&intercepts, &intercepts);
    let bound = (uncertainty.intercept_variance * uncertainty.slope_variance).sqrt();
    uncertainty.intercept_slope_covariance =
        cov(&intercepts, &slopes).clamp(-bound, bound) * (1.0 - 1e-9);
    let horizon = original.request().worlds[0].program.horizon();
    let (from, until) = match &functional {
        JointPanelResponseFunctional::TerminalMean => (horizon - 1, horizon - 1),
        JointPanelResponseFunctional::WindowAverage { from, until } => (*from, *until),
        _ => unreachable!("the assay reads two functionals"),
    };
    let translation = bridge.estimand_bridge.as_mut().unwrap();
    translation.target.time_start = format!("program_period:{from}");
    translation.target.time_end = format!("program_period:{until}");
    translation.target.duration = (until - from + 1) as f64;
    translation.experiment = translation.target.clone();
    bridge.check_support().unwrap();
    let mapped =
        states.iter().enumerate().map(|(i, v)| (v - intercepts[i]) / slopes[i]).collect::<Vec<_>>();
    fixture.update.observed_mean = mapped.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    fixture.update.observation_variance = likelihood_variance(&mapped, 20, 0.01);
    fixture.update.sample_size = 20;
    fixture.update.functional = functional;
    fixture.update.bridge = bridge;
    fixture.update.mapping.intercepts = intercepts;
    fixture.update.mapping.slopes = slopes;
    fixture
}

/// Posterior weights of the bivariate Gaussian likelihood with covariance `covariance`
/// (row-major 2 x 2), written from its density.
fn bivariate_update_reference(
    predictions: &[Vec<f64>],
    observed: &[f64],
    prior_weights: &[f64],
    covariance: &[f64],
) -> Vec<f64> {
    let (v1, c, v2) = (covariance[0], covariance[1], covariance[3]);
    let determinant = v1 * v2 - c * c;
    let log_weights: Vec<_> = prior_weights
        .iter()
        .enumerate()
        .map(|(slot, mass)| {
            let (r1, r2) = (observed[0] - predictions[0][slot], observed[1] - predictions[1][slot]);
            mass.ln() - 0.5 * (v2 * r1 * r1 - 2.0 * c * r1 * r2 + v1 * r2 * r2) / determinant
        })
        .collect();
    let maximum = log_weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mass = log_weights.iter().map(|w| (w - maximum).exp()).sum::<f64>();
    log_weights.iter().map(|w| (w - maximum).exp() / mass).collect()
}

#[doc = "antecedent-measurement-group 2313 once"]
#[doc = "antecedent-measurement-assay capability:design_based.joint_excursion_panel_bridge decision_evidence.joint_excursion_panel_bridge.posterior cov.panel_joint_excursion_update.not_applicable.bayesian.none.l95.joint_excursion_update_matches_the_bivariate_likelihood.v2_validation_not_applicable.independent_likelihood"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_excursion_update_matches_the_bivariate_likelihood() {
    use antecedent::decision_evidence::{
        Exposure, JointEvidenceComponent, JointExcursionDesign, OutcomeComponent,
        RetainedExperiment, compile_and_evidence_from_joint_excursion, compile_joint_excursion,
        condition_panel_jointly_on_retained_evidence,
    };
    use antecedent_design::decision_evidence::Dependence;
    let test = "joint_excursion_update_matches_the_bivariate_likelihood";
    let ctx = cached_context(20_261_029);
    let original = panel_for_excursion_bridge(&ctx);
    let units = 40usize;
    let periods = 3usize;
    let n = units * periods;
    let assignment: Vec<_> = (0..n).map(|i| (i * 7 + i / periods) % 11 < 5).collect();
    let treated_before = |i: usize| !i.is_multiple_of(periods) && assignment[i - 1];
    let first: Vec<_> = (0..n)
        .map(|i| {
            1.0 + (i / periods) as f64 * 0.01
                + if treated_before(i) { 0.2 } else { 0.0 }
                + 0.03 * ((i * 13) % 7) as f64
        })
        .collect();
    let second: Vec<_> = (0..n)
        .map(|i| {
            2.0 - (i / periods) as f64 * 0.005
                + if treated_before(i) { 0.1 } else { 0.0 }
                + 0.04 * ((i * 29 + 3) % 11) as f64
                + 0.02 * ((i / periods * 5) % 3) as f64
                + 0.5 * 0.03 * ((i * 13) % 7) as f64
        })
        .collect();
    let design = compile_joint_excursion(JointExcursionDesign {
        unit_ids: (0..units).flat_map(|u| (0..periods).map(move |_| format!("geo-{u}"))).collect(),
        periods: (0..units).flat_map(|_| 0..i64::try_from(periods).unwrap()).collect(),
        treatment_probabilities: vec![0.5; n],
        lag: 1,
        min_probability: 0.1,
        assignment_law_id: "weekly-law".into(),
        independent_units_assumption_id: "independent-geos".into(),
        administrative_followup_assumption_id: "administrative".into(),
        consistency_assumption_id: "consistency".into(),
    })
    .unwrap();
    let target = original.experiment_quantity(&JointPanelResponseFunctional::TerminalMean).unwrap();
    let components: Vec<OutcomeComponent> = ["first", "second"]
        .iter()
        .map(|name| OutcomeComponent {
            name: (*name).into(),
            variable_id: target.variable_id.clone(),
            units: target.units.clone(),
        })
        .collect();
    let retained: RetainedExperiment = compile_and_evidence_from_joint_excursion(
        &design,
        &[&first, &second],
        &assignment,
        "excursion",
        &target.population_id,
        ("on", "off"),
        target.horizon,
        components,
        Exposure::NoBetweenUnitInterference { assumption_id: "isolation".into() },
        &ctx,
    )
    .unwrap()
    .into();
    let horizon = original.request().worlds[0].program.horizon();
    let fixtures: Vec<_> = [
        JointPanelResponseFunctional::TerminalMean,
        JointPanelResponseFunctional::WindowAverage { from: horizon - 3, until: horizon - 1 },
    ]
    .into_iter()
    .map(|functional| translated_fixture(&original, functional))
    .collect();
    let mut ledger = fixtures[0].ledger.clone();
    let mut evidence = fixtures[0].update.evidence.clone();
    let experiment = ledger
        .add_source(
            SourceDeclaration::new(retained.dependency_identity().to_hex(), SourceKind::Experiment)
                .with_observations([ObservationId::from_key("retained", b"excursion")]),
        )
        .unwrap();
    evidence.experiment = experiment;
    let parts: Vec<JointEvidenceComponent> = ["first", "second"]
        .iter()
        .zip(&fixtures)
        .map(|(name, f)| {
            let mut bridge = f.update.bridge.clone();
            bridge.source.quantity = retained.component_quantity(name).unwrap();
            bridge.evidence_scope = BridgeScope {
                population_id: target.population_id.clone(),
                regime_id: bridge.source.quantity.regime_id.clone(),
            };
            let translation = bridge.estimand_bridge.as_mut().unwrap();
            translation.experiment_id = retained.dependency_identity().to_hex();
            translation.experiment.population_id = target.population_id.clone();
            translation.experiment.exposure_regime = bridge.source.quantity.regime_id.clone();
            bridge.assumptions.push(BridgeAssumption {
                id: "joint-gaussian".into(),
                kind: AssumptionKind::Additional,
                statement: "The experimental estimates have the explicitly declared joint \
                            Gaussian sampling model"
                    .into(),
                evidence: None,
            });
            JointEvidenceComponent {
                component: (*name).into(),
                bridge,
                functional: f.update.functional.clone(),
                mapping: f.update.mapping.clone(),
            }
        })
        .collect();
    let updated = condition_panel_jointly_on_retained_evidence(
        &original,
        retained.clone(),
        parts,
        evidence,
        "joint-gaussian",
        &ledger,
        &ctx,
    )
    .unwrap_or_else(|error| panic!("{test}: {error:?}"));
    // Independent reference: the contrast rows applied on either side of the retained 4 x 4 arm
    // covariance, and the bivariate Gaussian likelihood of each retained draw's predictions.
    let experiment = retained.evidence();
    let observed = [
        experiment.treated_means[0] - experiment.control_means[0],
        experiment.treated_means[1] - experiment.control_means[1],
    ];
    let Dependence::JointArms { covariance } = &experiment.dependence else {
        panic!("{test}: the excursion supplies a joint covariance of its retained arms");
    };
    let rows = [[1.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, -1.0]];
    let contrast_covariance: Vec<_> = (0..2)
        .flat_map(|i| {
            (0..2).map(move |j| {
                covariance
                    .iter()
                    .enumerate()
                    .map(|(k, cov)| rows[i][k / 4] * cov * rows[j][k % 4])
                    .sum::<f64>()
            })
        })
        .collect();
    let prior = original.numerical_project_law_source(&fixtures[0].update.functional).unwrap();
    let count = prior.n_draws();
    let prior_weights =
        prior.metadata().weights.clone().unwrap_or_else(|| vec![1.0 / count as f64; count]);
    let predictions: Vec<Vec<f64>> = fixtures
        .iter()
        .map(|fixture| {
            let law = original.numerical_project_law_source(&fixture.update.functional).unwrap();
            let width = fixture.coefficients.len();
            law.draws()
                .chunks_exact(width)
                .enumerate()
                .map(|(slot, row)| {
                    let state =
                        row.iter().zip(&fixture.coefficients).map(|(v, c)| v * c).sum::<f64>();
                    (state - fixture.update.mapping.intercepts[slot])
                        / fixture.update.mapping.slopes[slot]
                })
                .collect()
        })
        .collect();
    let reference =
        bivariate_update_reference(&predictions, &observed, &prior_weights, &contrast_covariance);
    let actual = updated.result().posterior_weights(&ledger).unwrap().to_vec();
    let passed = actual.len() == reference.len()
        && contrast_covariance[1].abs() > 1e-8
        && reference.iter().zip(&actual).all(|(a, b)| (a - b).abs() < 1e-9);
    exact(
        "design_based.joint_excursion_panel_bridge",
        "decision_evidence.joint_excursion_panel_bridge.posterior",
        test,
        "independent_likelihood",
        "PanelJointExcursionUpdate",
        "Bayesian",
        n as u64,
        &actual,
        passed,
    );
}

// ================================================================ static-regime bootstrap

#[doc = "antecedent-measurement-group 2314 once"]
#[doc = "antecedent-measurement-assay capability:design_based.joint_static_regime_bootstrap_evidence decision_evidence.static_regime_bootstrap.replicates cov.static_regime_bootstrap.not_applicable.frequentist.none.l95.static_regime_bootstrap_keeps_the_exact_outcome_identity.v2_validation_not_applicable.doubled_outcome"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn static_regime_bootstrap_keeps_the_exact_outcome_identity() {
    // The second outcome is exactly twice the first, so every whole-subject replicate of a
    // g-formula refit (the same subject weights for both outcomes) reports z = 2 y in each
    // regime, and the published covariance is the sample covariance of the replicates, with
    // cov(y, z) = 2 var(y) and var(z) = 4 var(y).
    use antecedent::decision_evidence::{
        Exposure, JointStaticRegimeDesign, OutcomeComponent,
        compile_and_evidence_from_joint_static_regime_bootstrap, compile_joint_static_regime,
    };
    use antecedent_estimate::joint_design::compiled::JointNativeDesignLaw;
    let test = "static_regime_bootstrap_keeps_the_exact_outcome_identity";
    let n = 120;
    let assigned: Vec<bool> = (0..n).map(|i| i % 2 == 0).collect();
    let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.29).sin()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 2.0 + x[i] + if assigned[i] { 0.7 } else { 0.0 } + 0.1 * ((i * 7 % 13) as f64))
        .collect();
    let z: Vec<f64> = y.iter().map(|v| 2.0 * v).collect();
    let design = compile_joint_static_regime(JointStaticRegimeDesign {
        unit_ids: (0..n).map(|i| format!("u{i}")).collect(),
        periods: vec![0; n],
        realized_assignment: assigned,
        confounder_ids: vec!["x".into()],
        active_path: vec![true],
        reference_path: vec![false],
        method: "g_formula".into(),
        min_probability: 0.05,
        positivity_assumption_id: "positivity".into(),
        exchangeability_assumption_id: "exchangeability".into(),
        consistency_assumption_id: "consistency".into(),
        followup_assumption_id: "followup".into(),
        model_assumption_id: "specified-model".into(),
    })
    .unwrap();
    let components = ["y", "z"]
        .into_iter()
        .map(|id| OutcomeComponent { name: id.into(), variable_id: id.into(), units: "u".into() })
        .collect();
    let ctx = ExecutionContext::for_tests(7);
    let bound = compile_and_evidence_from_joint_static_regime_bootstrap(
        &design,
        &[&y, &z],
        std::slice::from_ref(&x),
        "study",
        "pop",
        ("on", "off"),
        components,
        Exposure::NoBetweenUnitInterference { assumption_id: "isolation".into() },
        99,
        123,
        &ctx,
    )
    .unwrap_or_else(|error| panic!("{test}: {error:?}"));
    let JointNativeDesignLaw::StaticRegimeBootstrap(law) = bound.source().law() else {
        panic!("{test}: bootstrap law required")
    };
    let mut passed = law.realizations.len() == 99 && law.failures.iter().all(Option::is_none);
    let rows: Vec<&Vec<f64>> = law.realizations.iter().flatten().collect();
    for row in &rows {
        passed &= (row[1] - 2.0 * row[0]).abs() < 1e-9 && (row[3] - 2.0 * row[2]).abs() < 1e-9;
    }
    let covariance = law.covariance.as_ref().unwrap();
    let means: Vec<f64> =
        (0..4).map(|i| rows.iter().map(|row| row[i]).sum::<f64>() / rows.len() as f64).collect();
    for i in 0..4 {
        for j in 0..4 {
            let reference =
                rows.iter().map(|row| (row[i] - means[i]) * (row[j] - means[j])).sum::<f64>()
                    / (rows.len() - 1) as f64;
            passed &= (covariance[4 * i + j] - reference).abs() < 1e-12;
        }
    }
    passed &= (covariance[1] - 2.0 * covariance[0]).abs() < 1e-10;
    passed &= (covariance[5] - 4.0 * covariance[0]).abs() < 1e-10;
    let mut values = means;
    values.extend(covariance.iter().copied());
    exact(
        "design_based.joint_static_regime_bootstrap_evidence",
        "decision_evidence.static_regime_bootstrap.replicates",
        test,
        "doubled_outcome",
        "StaticRegimeBootstrap",
        "Frequentist",
        n as u64,
        &values,
        passed,
    );
}

// ================================================================ graph-imputation decision

#[doc = "antecedent-measurement-group 2315 once"]
#[doc = "antecedent-measurement-assay capability:graph_imputation.graph_imputation_effect_decision graph_imputation.compiled_decision.expected_utility cov.graph_imputation_decision.not_applicable.bayesian.none.l95.imputation_effect_decision_reads_the_generating_effect.v2_validation_not_applicable.source_effect"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn imputation_effect_decision_reads_the_generating_effect() {
    // Every (t, x) cell of a 160-row factorial holds 40 rows whose residuals sum to zero, with
    // y = 1 + 2 t + x + 1.5 t x, so the source effect is 2 + 1.5 * 0.5 = 2.75. A treat action
    // paying the effect less a cost reads 2.75 - cost: a cost of 2 treats, a cost of 3 holds.
    use antecedent::analysis::graph_imputation::{
        CompiledGraphImputation, GraphImputationSpec, GraphImputationSupport,
    };
    use antecedent::analysis::graph_imputation_effect_decision::compile_graph_imputation_effect_decision;
    use antecedent_contract::{QuantityRole, ScientificQuantity};
    use antecedent_core::VariableId;
    use antecedent_data::{ImputationSpec, TabularData};
    use antecedent_design::decision_contract::{
        ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy,
        UtilityExpr,
    };
    use antecedent_design::decision_eval::Verdict;

    const NOISE: [f64; 10] = [0.1, -0.1, 0.05, -0.05, 0.2, -0.2, 0.15, -0.15, 0.0, 0.0];
    let test = "imputation_effect_decision_reads_the_generating_effect";
    let rows = 160;
    let modifier: Vec<f64> = (0..rows).map(|row| f64::from(u8::from(row % 2 == 1))).collect();
    let treated: Vec<f64> = (0..rows).map(|row| f64::from(u8::from((row / 2) % 2 == 1))).collect();
    let y: Vec<f64> = (0..rows)
        .map(|row| {
            1.0 + 2.0 * treated[row]
                + modifier[row]
                + 1.5 * treated[row] * modifier[row]
                + NOISE[(row / 4) % NOISE.len()]
        })
        .collect();
    let truth = 2.0 + 1.5 * 0.5;
    let ctx = ExecutionContext::for_tests(23);
    let producer = || {
        let table = TabularData::from_f64_columns([
            ("t", treated.as_slice()),
            ("y", y.as_slice()),
            ("x", modifier.as_slice()),
        ])
        .unwrap();
        CompiledGraphImputation::compile(
            table,
            &GraphImputationSpec {
                treatment: VariableId::from_raw(0),
                outcome: VariableId::from_raw(1),
                support: GraphImputationSupport::TreatmentRootPreTreatmentCovariates,
                imputation: ImputationSpec::new()
                    .with_imputations(2)
                    .with_iterations(2)
                    .with_seed(17),
                domains: Arc::from([1_u8, 0, 1].as_slice()),
                posterior_draws: 400,
                prior_scale: 10.0,
                execution_seed: 23,
            },
            &ctx,
        )
        .unwrap()
    };
    let effect = ScientificQuantity {
        variable_id: "y".into(),
        variable_name: "outcome".into(),
        role: QuantityRole::Outcome,
        units: "score".into(),
        population_id: "source".into(),
        regime_id: "do(t=1)-do(t=0)".into(),
        horizon: 0,
        functional_id: "average_effect".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    };
    let contract = |cost: f64| DecisionContract {
        actions: vec![
            DecisionAction {
                id: "treat".into(),
                kind: ActionKind::External,
                inputs: vec![effect.clone()],
                utility: UtilityExpr::difference(UtilityExpr::Input(0), UtilityExpr::Const(cost)),
            },
            DecisionAction {
                id: "hold".into(),
                kind: ActionKind::External,
                inputs: vec![effect.clone()],
                utility: UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(0.0)),
            },
        ],
        utility_units: "score".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: Vec::new(),
        target_population: "source".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::RequireInvariantBestAction,
    };
    let mut values = Vec::new();
    let mut passed = true;
    for (cost, best) in [(2.0, "treat"), (3.0, "hold")] {
        let result =
            compile_graph_imputation_effect_decision(producer(), effect.clone(), contract(cost))
                .unwrap()
                .execute(&ctx)
                .unwrap_or_else(|error| panic!("{test}: {error:?}"));
        let decision = &result.decision.decision;
        let utility = |id: &str| {
            decision.actions.iter().find(|outcome| outcome.id == id).unwrap().expected_utility
        };
        passed &= (result.producer.mean - truth).abs() < 0.05;
        passed &= (utility("treat") - (truth - cost)).abs() < 0.05;
        passed &= utility("hold").abs() < 1e-9;
        passed &= matches!(&decision.verdict, Verdict::UniquelyOptimal(id) if id == best);
        values.extend([result.producer.mean, utility("treat"), utility("hold")]);
    }
    exact(
        "graph_imputation.graph_imputation_effect_decision",
        "graph_imputation.compiled_decision.expected_utility",
        test,
        "source_effect",
        "GraphImputationDecision",
        "Bayesian",
        rows as u64,
        &values,
        passed,
    );
}

// ================================================================ Hawkes parameter bridge

#[doc = "antecedent-measurement-group 2316 once"]
#[doc = "antecedent-measurement-assay capability:structural.hawkes_parameter_bridge forecast.hawkes_parameter_bridge.bridged_mass cov.hawkes_parameter_bridge.not_applicable.frequentist.none.l95.bridge_carries_the_affine_map_of_the_kernel_direct_mass.v2_validation_not_applicable.affine_map"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn bridge_carries_the_affine_map_of_the_kernel_direct_mass() {
    // A two-type catalog drawn as a branching process: releases (type 0) arrive at rate 0.4,
    // background activity (type 1) at rate 0.3, and each release spawns a Poisson(0.5) number
    // of activity events after Exp(1) delays. The irregular arrivals keep both fits identified
    // and the release column below its stability cap. The challenge fits a fixed-decay kernel;
    // its direct mass of activity from one release over horizon h is alpha (1 - exp(-beta h))
    // with alpha and beta the fitted 1 <- 0 entries. Under a declared affine map with
    // intercept 0 and slope 2, a structure that orients release -> activity reads the bridged
    // mean 2 alpha (1 - exp(-beta h)).
    use antecedent::analysis::events::{
        Arrival, BaselineFeature, DeclaredQuantity, EventHistory, EventWindow, ExcitationChallenge,
        ExcitationSubject, HawkesFitSpec, parameter_bridge,
    };
    use antecedent::{AcceptedGraph, StructureProvenance};
    use antecedent_core::CausalSchemaBuilder;
    use antecedent_graph::Dag;

    let test = "bridge_carries_the_affine_map_of_the_kernel_direct_mass";
    let ctx = ExecutionContext::for_tests(0);
    let end = 200.0_f64;
    let mut unit = common::measurement::uniform(0x4841_574b_4252_4447, 0);
    let mut exponential = move |rate: f64| -(1.0 - unit()).ln() / rate;
    let mut events = Vec::new();
    let mut release = exponential(0.4);
    while release < end {
        events.push(Arrival { time: release, kind: 0 });
        // Poisson(0.5) children: unit-rate exponential gaps that fit inside 0.5.
        let mut clock = exponential(1.0);
        while clock < 0.5 {
            let child = release + exponential(1.0);
            if child < end {
                events.push(Arrival { time: child, kind: 1 });
            }
            clock += exponential(1.0);
        }
        release += exponential(0.4);
    }
    let mut background = exponential(0.3);
    while background < end {
        events.push(Arrival { time: background, kind: 1 });
        background += exponential(0.3);
    }
    events.sort_by(|a, b| a.time.total_cmp(&b.time));
    let rows = events.len();
    let history = EventHistory {
        catalog: vec!["release".into(), "activity".into()],
        time_unit: "hour".into(),
        origin: "origin".into(),
        source: "log".into(),
        empty_origin: 0.0,
        window: EventWindow { start: 0.0, end },
        left: vec![],
        events,
        gaps: vec![],
    };
    let horizon = 1.0_f64;
    let prepared = Study::prepare_excitation_challenge(
        ExcitationChallenge {
            history,
            // One fixed decay per row-major `target * types + source` entry of the 2x2 kernel.
            fit: HawkesFitSpec { decay: vec![1.0; 4], column_cap: 0.9, iterations: 2000 },
            alternative: BaselineFeature { knots: vec![0.0, 100.0], values: vec![0.0, 1.0] },
            source: 0,
            target: 1,
            horizon,
            tolerance: 1.0,
        },
        &ctx,
    )
    .unwrap_or_else(|error| panic!("{test}: {error}"));
    let reading = prepared.execute(&ctx).unwrap_or_else(|error| panic!("{test}: {error}"));
    let subject = prepared.kernel(&ctx).unwrap_or_else(|error| panic!("{test}: {error}"));
    let ExcitationSubject::Catalog { parameters, .. } = &subject else {
        panic!("{test}: a catalog challenge offers a catalog kernel");
    };
    // Entry `[target * types + source]` of the row-major kernel.
    let (alpha, beta) = (parameters.branching[2], parameters.decay[2]);
    let direct = alpha * (1.0 - (-beta * horizon).exp());
    let declared = |regime: &str| DeclaredQuantity {
        variable_id: "edge.release_to_activity".into(),
        variable_name: "direct offspring".into(),
        units: "count".into(),
        population_id: "observed_stream".into(),
        regime_id: regime.into(),
        horizon: 1,
        functional_id: "direct_offspring".into(),
    };
    let bridge = parameter_bridge(
        declared("observational"),
        declared("do_one_release"),
        Some(0.0),
        Some(2.0),
        "one added release yields this direct mass under the declared kernel",
    )
    .unwrap();
    let schema = CausalSchemaBuilder::new()
        .continuous("release")
        .treatment()
        .continuous("activity")
        .outcome()
        .build()
        .unwrap();
    let dag = Dag::from_named_edges(&schema, &[("release", "activity")]).unwrap();
    let graph = AcceptedGraph::dag(dag).with_schema(&schema).with_provenance(Arc::new(
        StructureProvenance {
            method: "pc".into(),
            inference: "frequentist".into(),
            discovered_class: "dag".into(),
            query: [1; 32],
            search_bounds: "alpha=0.05;max_cond_size=1;max_lag=1;schedule=none".into(),
            data_snapshot: [2; 32],
            program: [3; 32],
            claim: [4; 32],
            review: "accepted".into(),
            resolved_marks: 0,
            structure_prior: None,
            pooling: None,
        },
    ));
    let accepted =
        Study::prepare_excitation_question(reading.clone(), subject, bridge, &graph, &ctx)
            .unwrap_or_else(|error| panic!("{test}: {error}"))
            .execute(&ctx)
            .unwrap_or_else(|error| panic!("{test}: {error}"));
    let passed = alpha > 0.0
        && (reading.conditional_direct - direct).abs() < 1e-12
        && (accepted.conditional_direct - direct).abs() < 1e-12
        && (accepted.bridged_direct - 2.0 * direct).abs() < 1e-12;
    exact(
        "structural.hawkes_parameter_bridge",
        "forecast.hawkes_parameter_bridge.bridged_mass",
        test,
        "affine_map",
        "HawkesParameterBridge",
        "Frequentist",
        rows as u64,
        &[alpha, beta, direct, accepted.conditional_direct, accepted.bridged_direct],
        passed,
    );
}

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
/// The parameter-bridge route reads the fitted kernel's direct mass of activity from one release
/// over horizon `h` as `alpha (1 - exp(-beta h))`, written out here from the kernel's own `1 <- 0`
/// entries, and under the declared affine map with intercept 0 and slope 2 publishes twice it.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_bridged_mass_is_twice_the_hand_direct_mass_of_the_fitted_kernel() {
    antecedent::evidence_unit!("capability", "structural.hawkes_parameter_bridge");
    // A two-type catalog drawn as a branching process: releases (type 0) arrive at rate 0.4,
    // background activity (type 1) at rate 0.3, and each release spawns a Poisson(0.5) number
    // of activity events after Exp(1) delays. The irregular arrivals keep both fits identified
    // and the release column below its stability cap. The challenge fits a fixed-decay kernel;
    // its direct mass of activity from one release over horizon h is alpha (1 - exp(-beta h))
    // with alpha and beta the fitted 1 <- 0 entries. Under a declared affine map with
    // intercept 0 and slope 2, a structure that orients release -> activity reads the bridged
    // mean 2 alpha (1 - exp(-beta h)).
    use antecedent::analysis::events::{
        Arrival, BaselineFeature, DeclaredQuantity, EventHistory, EventWindow, ExcitationChallenge,
        ExcitationSubject, HawkesFitSpec, parameter_bridge,
    };
    use antecedent::{AcceptedGraph, StructureProvenance};
    use antecedent_core::CausalSchemaBuilder;
    use antecedent_graph::Dag;

    let test = "the_bridged_mass_is_twice_the_hand_direct_mass_of_the_fitted_kernel";
    let ctx = ExecutionContext::for_tests(0);
    let end = 200.0_f64;
    let mut unit = common::measurement::uniform(0x4841_574b_4252_4447, 0);
    let mut exponential = move |rate: f64| -(1.0 - unit()).ln() / rate;
    let mut events = Vec::new();
    let mut release = exponential(0.4);
    while release < end {
        events.push(Arrival { time: release, kind: 0 });
        // Poisson(0.5) children: unit-rate exponential gaps that fit inside 0.5.
        let mut clock = exponential(1.0);
        while clock < 0.5 {
            let child = release + exponential(1.0);
            if child < end {
                events.push(Arrival { time: child, kind: 1 });
            }
            clock += exponential(1.0);
        }
        release += exponential(0.4);
    }
    let mut background = exponential(0.3);
    while background < end {
        events.push(Arrival { time: background, kind: 1 });
        background += exponential(0.3);
    }
    events.sort_by(|a, b| a.time.total_cmp(&b.time));
    let history = EventHistory {
        catalog: vec!["release".into(), "activity".into()],
        time_unit: "hour".into(),
        origin: "origin".into(),
        source: "log".into(),
        empty_origin: 0.0,
        window: EventWindow { start: 0.0, end },
        left: vec![],
        events,
        gaps: vec![],
    };
    let horizon = 1.0_f64;
    let prepared = Study::prepare_excitation_challenge(
        ExcitationChallenge {
            history,
            // One fixed decay per row-major `target * types + source` entry of the 2x2 kernel.
            fit: HawkesFitSpec { decay: vec![1.0; 4], column_cap: 0.9, iterations: 2000 },
            alternative: BaselineFeature { knots: vec![0.0, 100.0], values: vec![0.0, 1.0] },
            source: 0,
            target: 1,
            horizon,
            tolerance: 1.0,
        },
        &ctx,
    )
    .unwrap_or_else(|error| panic!("{test}: {error}"));
    let reading = prepared.execute(&ctx).unwrap_or_else(|error| panic!("{test}: {error}"));
    let subject = prepared.kernel(&ctx).unwrap_or_else(|error| panic!("{test}: {error}"));
    let ExcitationSubject::Catalog { parameters, .. } = &subject else {
        panic!("{test}: a catalog challenge offers a catalog kernel");
    };
    // Entry `[target * types + source]` of the row-major kernel.
    let (alpha, beta) = (parameters.branching[2], parameters.decay[2]);
    let direct = alpha * (1.0 - (-beta * horizon).exp());
    let declared = |regime: &str| DeclaredQuantity {
        variable_id: "edge.release_to_activity".into(),
        variable_name: "direct offspring".into(),
        units: "count".into(),
        population_id: "observed_stream".into(),
        regime_id: regime.into(),
        horizon: 1,
        functional_id: "direct_offspring".into(),
    };
    let bridge = parameter_bridge(
        declared("observational"),
        declared("do_one_release"),
        Some(0.0),
        Some(2.0),
        "one added release yields this direct mass under the declared kernel",
    )
    .unwrap();
    let schema = CausalSchemaBuilder::new()
        .continuous("release")
        .treatment()
        .continuous("activity")
        .outcome()
        .build()
        .unwrap();
    let dag = Dag::from_named_edges(&schema, &[("release", "activity")]).unwrap();
    let graph = AcceptedGraph::dag(dag).with_schema(&schema).with_provenance(Arc::new(
        StructureProvenance {
            method: "pc".into(),
            inference: "frequentist".into(),
            discovered_class: "dag".into(),
            query: [1; 32],
            search_bounds: "alpha=0.05;max_cond_size=1;max_lag=1;schedule=none".into(),
            data_snapshot: [2; 32],
            program: [3; 32],
            claim: [4; 32],
            review: "accepted".into(),
            resolved_marks: 0,
            structure_prior: None,
            pooling: None,
        },
    ));
    let accepted =
        Study::prepare_excitation_question(reading.clone(), subject, bridge, &graph, &ctx)
            .unwrap_or_else(|error| panic!("{test}: {error}"))
            .execute(&ctx)
            .unwrap_or_else(|error| panic!("{test}: {error}"));
    assert!(alpha > 0.0, "{test}: the release column is excited ({alpha})");
    assert!(
        (reading.conditional_direct - direct).abs() < 1e-12,
        "{test}: {} vs {direct}",
        reading.conditional_direct
    );
    assert!(
        (accepted.conditional_direct - direct).abs() < 1e-12,
        "{test}: {} vs {direct}",
        accepted.conditional_direct
    );
    assert!(
        (accepted.bridged_direct - 2.0 * direct).abs() < 1e-12,
        "{test}: {} vs {}",
        accepted.bridged_direct,
        2.0 * direct
    );
}

// ================================================================ event count interval

#[doc = "antecedent-measurement-group 2317 grid whole"]
#[doc = "antecedent-measurement-assay capability:temporal.event_count_interval forecast.event_count_interval.interval cov.outcome_prediction.event.frequentist.smoothed_rank_90.l90.recursive_refit_count_interval_covers_the_future_count.v2_validation_none"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn recursive_refit_count_interval_covers_the_future_count() {
    // An independent branching simulator draws the training history and the count of the next
    // two time units. The smoothed-rank interval of the recursive refit forecast covers an
    // exchangeable future count with probability 0.90 (not at least 0.90).
    use antecedent::analysis::events::{
        EventForecastRequest, EventSource, EventWindow, HawkesFitSpec,
    };
    let test = "recursive_refit_count_interval_covers_the_future_count";
    let cutoff = SampleGrid::STANDARD.n(256) as f64;
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test,
            dgp: "hawkes_exponential_cluster_interior",
            interval: "smoothed_rank_90",
        },
        0.90,
    )
    .measures("capability", "temporal.event_count_interval")
    .for_product("forecast.event_count_interval.interval");
    let replicates = map_replicates(n_sim(), |rep| {
        let seed = grid_seed(0x4556_4e54_4341_4c10 ^ rep);
        let (history, future) = cluster_truth::branching_history(seed, cutoff, cutoff + 2.0);
        let context = ExecutionContext::for_tests(seed);
        let request = EventForecastRequest {
            history,
            forecast: EventWindow { start: cutoff, end: cutoff + 2.0 },
            source: EventSource::Fitted {
                fit: HawkesFitSpec { decay: vec![1.0], column_cap: 0.90, iterations: 1400 },
                refits: 16,
            },
            paths: 256,
            max_events: 2048,
            seed: seed ^ 0x89f2_4be7,
        };
        let candidate = Study::prepare_event_forecast(request, None, &context)
            .ok()?
            .count_coverage_candidate(0, &context)
            .ok()?;
        Some((candidate, future))
    });
    for entry in replicates {
        let Some((candidate, future)) = entry else {
            tally.skip();
            continue;
        };
        let owner = candidate.unit();
        let basis = candidate.basis;
        let construction = Construction {
            query: basis.query.to_string(),
            graph_class: basis.graph_class.to_string(),
            structure: basis.structure.to_string(),
            modality: basis.modality.to_string(),
            inference: basis.inference.to_string(),
            estimator: basis.estimator.to_string(),
            interval_method: basis.interval_method.to_string(),
            se_kind: basis.se_kind.to_string(),
            dependence: basis.dependence.to_string(),
            posterior: basis.posterior.to_string(),
            functional: basis.functional.to_string(),
            identification: basis.identification.to_string(),
            reported_level: basis.level,
            unit: Some(format!("{}\t{}", owner.kind(), owner.record_id())),
        };
        tally.bind_validation(
            &construction,
            ScopeFacts {
                row_count: basis.row_count,
                replicates_ok: basis.replicates_ok,
                posterior_draws: basis.posterior_draws,
                unidentified_mass: basis.unidentified_mass,
            },
            &basis.validation,
        );
        tally.record(Some((candidate.bounds[0] as f64, candidate.bounds[1] as f64)), future as f64);
    }
    tally.assert();
}
