//! Repeated-sampling coverage of the intervals published by the measurement-correction routes
//! and by the posterior composition route, each scored against an analytically known truth.
//!
//! Every test scores the interval the route reports at 0.95 and binds the construction it
//! reports. A replicate whose correction refuses, or whose route reports no interval, is a skip
//! and counts as a miss.
//!
//! Static measurement correction (`PreparedMeasurementModel::estimate` then
//! `MeasurementEstimate::interval`, the equal-tailed Wald interval `point -/+ z * se` of the
//! delta-method standard error that includes the measurement-parameter uncertainty):
//!
//! * binary prevalence (Rogan-Gladen): sensitivity 0.9 and specificity 0.8 estimated from
//!   validation samples, a recorded prevalence from a separate sample, truth the latent
//!   prevalence 0.3;
//! * binary risk difference: the same shared validation rates applied to two arms with latent
//!   risks 0.4 and 0.2, truth 0.2;
//! * classical error, linear outcome: `X ~ N(0,1)`, `Z = 0.5 X + N(0,1)`,
//!   `W = X + N(0, 0.6)`, `Y = 1 + 2 X + 0.5 Z + N(0,1)`, truth the coefficient 2, with the
//!   error variance declared exactly and with the error variance estimated from replicate pairs;
//! * repeated measurements: two or three replicates per unit of `X + N(0, 0.5)`,
//!   `Y = 1 + 1.5 X + N(0,1)`, truth 1.5.
//!
//! Latent posterior route (`PreparedMeasurementModel::estimate`): `X ~ N(0,1)`,
//! `W = X + N(0,1)`, `Y = 1 + 2 X + N(0,1)`. The provider's posterior is the conditional law of
//! `X` given `W` alone (posterior-mean substitution), or joint draws of `X` given `(W, Y)` that
//! first draw the outcome model's parameters from their posterior (proper imputations, combined
//! under Rubin's rules). Truth is the coefficient 2.
//!
//! Pooled differential transport (`transport_pooled_differential_prevalence`): sensitivity and
//! specificity of every population, the target included, are drawn on the logit scale around
//! 0.9 and 0.85; six validated sources; the scored interval is the equal-tailed simulation
//! interval of the target prevalence 0.3, without and with a validation sample in the target and
//! with homogeneous error. With homogeneous error the between-population variance is at its
//! boundary zero, where every variance the route draws is at least the truth, so that record is
//! a one-sided (at least nominal) target.
//!
//! Temporal misclassification: a sequentially randomized unit-period panel with a binary
//! outcome `P(Y = 1) = 0.3 + 0.25 A` recorded with sensitivity 0.9 and specificity 0.85 and an
//! independent validation sample, through `TemporalDesignQuery::outcome_misclassification`.
//! The frequentist cluster-robust interval and the Bayesian-bootstrap credible interval are
//! scored on the excursion contrast (truth 0.25) and on the control arm mean (truth 0.3). The
//! frequentist route appends the replicate's estimated Youden index to its functional label;
//! the key drops that value.
//!
//! Posterior composition: aligned Bayesian-bootstrap posterior draws of two sample means
//! composed into their contrast through `propagate_aligned_linear_spread`, with the normal
//! interval built on the composed spread, keyed as the claim keys itself.
//!
//! The measurement and temporal routes publish no runtime calibration key for the interval, so
//! their constructions are declared here in the form the other facade-level harnesses without a
//! runtime key use; the estimator and functional of the temporal routes are read from the result.
//!
//! Ignored tests run via `assurance/measurement.sh`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]
#![allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "bounded replicate indices in a calibration fixture"
)]
#![allow(clippy::cast_precision_loss, reason = "bounded simulation sizes and small indices")]
#![allow(
    clippy::needless_range_loop,
    reason = "simulation fixtures index parallel columns by row and draw"
)]

mod common;

use antecedent::analysis::compiled_measurement_transport::PooledDifferentialTransportRequest;
use antecedent::analysis::joint_law_propagation::{
    PropagationClaim, PropagationDraws, propagate_aligned_linear_spread,
};
use antecedent::{
    BayesianConfig, InferenceMode, MeasurementAnalysisBinding, MeasurementInput, Study,
    StudyBuilder,
};
use antecedent_contract::{
    ExternalCapability, ExternalPosteriorKind, ExternalScientificObject, ExternalTrustState,
    PosteriorProviderContract, PropagationOperation, ProviderObjectIdentity, QuantityRole,
    ScientificQuantity,
};
use antecedent_core::measurement_model::{
    ArmBinding, BinaryArmRates, ErrorStructure, MeasurementBinding, MeasurementKind,
    MeasurementModel, MeasurementParameters, MeasurementRoute, MeasurementVariable,
    ParameterEvidence, PosteriorReference, RepresentationVersion,
};
use antecedent_core::{
    CalibrationBasis, CausalQuery, ExecutionContext, OutcomeMisclassification, TemporalAssignment,
    TemporalDesignFunctional, TemporalDesignQuery, VariableId,
};
use antecedent_data::TabularData;
use antecedent_estimate::measurement_transport_pooled::PopulationValidation;
use antecedent_stats::NORMAL_APPROXIMATION_CONSTRUCTION;
use antecedent_stats::measurement_error::TwoByTwoCounts;
use common::measurement::{
    Construction, CoverageSide, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, gaussian,
    grid_n, grid_seed, map_replicates, n_sim, uniform,
};

// ---------------------------------------------------------------------------
// Shared scoring
// ---------------------------------------------------------------------------

/// One replicate's reported interval, the construction it was reported under and its row count.
struct Reading {
    interval: (f64, f64),
    construction: Construction,
    rows: u64,
}

/// Score `replicate` over `n_sim()` datasets against `truth` and assert nominal coverage;
/// `None` is a skip.
fn measure(
    test: &'static str,
    dgp: &'static str,
    capability: Option<&str>,
    interval: &'static str,
    truth: f64,
    seed_base: u64,
    replicate: impl Fn(u64) -> Option<Reading> + Sync,
) {
    tally_of(test, dgp, capability, interval, truth, seed_base, replicate).assert();
}

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture names each input of its independent reference calculation."
)]
/// Score a declared assay of `capability` under `product` and assert nominal coverage.
fn measure_assay(
    test: &'static str,
    dgp: &'static str,
    capability: &str,
    product: &'static str,
    interval: &'static str,
    truth: f64,
    seed_base: u64,
    replicate: impl Fn(u64) -> Option<Reading> + Sync,
) {
    let mut tally = CoverageTally::for_record(RecordKey { test, dgp, interval }, REPORTED_LEVEL)
        .measures("capability", capability)
        .for_product(product);
    score_into(&mut tally, Some(capability), truth, seed_base, replicate);
    tally.assert();
}

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture names each input of its independent reference calculation."
)]
/// One product of `measurement_correction_wald_products`: the record is keyed on that test, the
/// selector the runner checks every returned record against, and labelled by `label`.
fn measure_product(
    label: &'static str,
    dgp: &'static str,
    capability: &str,
    product: &'static str,
    interval: &'static str,
    truth: f64,
    seed_base: u64,
    replicate: impl Fn(u64) -> Option<Reading> + Sync,
) {
    let mut tally = CoverageTally::for_record(
        RecordKey { test: "measurement_correction_wald_products", dgp, interval },
        REPORTED_LEVEL,
    )
    .labelled(label)
    .measures("capability", capability)
    .for_product(product);
    score_into(&mut tally, Some(capability), truth, seed_base, replicate);
    tally.assert();
}

/// The tally of `replicate` over `n_sim()` datasets scored against `truth`; `None` is a skip.
fn tally_of(
    test: &'static str,
    dgp: &'static str,
    capability: Option<&str>,
    interval: &'static str,
    truth: f64,
    seed_base: u64,
    replicate: impl Fn(u64) -> Option<Reading> + Sync,
) -> CoverageTally {
    let mut tally = CoverageTally::for_record(RecordKey { test, dgp, interval }, REPORTED_LEVEL);
    if let Some(capability) = capability {
        tally = tally.measures("capability", capability);
    }
    score_into(&mut tally, capability, truth, seed_base, replicate);
    tally
}

/// Score `replicate` over `n_sim()` datasets into `tally` against `truth`; `None` is a skip.
/// A declared `capability` owns every bound replicate: these routes report no unit.
fn score_into(
    tally: &mut CoverageTally,
    capability: Option<&str>,
    truth: f64,
    seed_base: u64,
    replicate: impl Fn(u64) -> Option<Reading> + Sync,
) {
    let readings = map_replicates(n_sim(), |rep| replicate(grid_seed(seed_base + rep)));
    for reading in readings {
        let Some(mut reading) = reading else {
            tally.skip();
            continue;
        };
        if let Some(unit) = capability {
            reading.construction.unit = Some(format!("capability\t{unit}"));
        }
        tally.bind_validation(
            &reading.construction,
            ScopeFacts {
                row_count: reading.rows,
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
            "not_applicable",
        );
        tally.record(Some(reading.interval), truth);
    }
}

/// The declared construction of a measurement-route interval.
#[allow(
    clippy::too_many_arguments,
    reason = "one value per axis of the calibration key, all of them required"
)]
fn construction(
    query: &str,
    graph_class: &str,
    estimator: &str,
    interval_method: &str,
    se_kind: &str,
    dependence: &str,
    inference: &str,
    functional: &str,
) -> Construction {
    Construction {
        query: query.into(),
        graph_class: graph_class.into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: inference.into(),
        estimator: estimator.into(),
        interval_method: interval_method.into(),
        se_kind: se_kind.into(),
        dependence: dependence.into(),
        posterior: String::new(),
        functional: functional.into(),
        identification: "point".into(),
        reported_level: REPORTED_LEVEL,
        unit: None,
    }
}

fn binomial(next: &mut impl FnMut() -> f64, n: u64, p: f64) -> u64 {
    (0..n).filter(|_| next() < p).count() as u64
}

fn ctx(seed: u64) -> ExecutionContext {
    ExecutionContext::for_tests(seed)
}

// ---------------------------------------------------------------------------
// Static measurement correction
// ---------------------------------------------------------------------------

const WALD: &str = "delta_method_wald";

fn scalar() -> RepresentationVersion {
    RepresentationVersion { coordinate_system_id: "scalar".into(), version: 1 }
}

fn analysis_binding() -> MeasurementAnalysisBinding {
    MeasurementAnalysisBinding {
        construct_id: "construct:latent".into(),
        population_id: "cohort".into(),
        regime_id: "observational".into(),
        arm_id: None,
        representation: scalar(),
        representation_mapping: None,
        assumed_structure: ErrorStructure::NonDifferential,
    }
}

fn variable(id: &str, kind: MeasurementKind) -> MeasurementVariable {
    MeasurementVariable { id: id.into(), kind, units: "unit".into() }
}

fn model(
    route: MeasurementRoute,
    indicator_kind: MeasurementKind,
    parameters: MeasurementParameters,
    evidence: ParameterEvidence,
) -> MeasurementModel {
    MeasurementModel {
        model_id: "calibration-model".into(),
        route,
        indicator: variable("schema:indicator", indicator_kind),
        construct: variable("construct:latent", MeasurementKind::LatentScientific),
        binding: MeasurementBinding {
            population_id: "cohort".into(),
            regime_id: "observational".into(),
            arm: ArmBinding::AllArms,
        },
        structure: ErrorStructure::NonDifferential,
        parameters,
        representation: scalar(),
        evidence,
    }
}

fn validation_evidence(units: u64) -> ParameterEvidence {
    ParameterEvidence::ValidationSample { sample_id: "validation".into(), units }
}

/// A binary model whose shared rates were estimated from `m` true positives and `m` true
/// negatives, with the binomial variances of the estimates.
fn estimated_binary_model(
    next: &mut impl FnMut() -> f64,
    m: u64,
    sensitivity: f64,
    specificity: f64,
) -> MeasurementModel {
    let se_hat = binomial(next, m, sensitivity) as f64 / m as f64;
    let sp_hat = binomial(next, m, specificity) as f64 / m as f64;
    let rates = BinaryArmRates {
        arm_id: None,
        sensitivity: se_hat,
        specificity: sp_hat,
        sensitivity_variance: se_hat * (1.0 - se_hat) / m as f64,
        specificity_variance: sp_hat * (1.0 - sp_hat) / m as f64,
    };
    model(
        MeasurementRoute::BinaryMisclassification,
        MeasurementKind::NoisyMisclassified,
        MeasurementParameters::Binary { rates: vec![rates], min_youden: 0.1 },
        validation_evidence(2 * m),
    )
}

fn binary_prevalence_replicate(seed: u64) -> Option<Reading> {
    let (sensitivity, specificity, prevalence) = (0.9, 0.8, 0.3);
    let m = grid_n(200) as u64;
    let total = grid_n(500) as u64;
    let mut next = uniform(seed, 1);
    let model = estimated_binary_model(&mut next, m, sensitivity, specificity);
    let recorded = sensitivity * prevalence + (1.0 - specificity) * (1.0 - prevalence);
    let events = binomial(&mut next, total, recorded);
    let estimate = StudyBuilder::measurement_model(
        model,
        analysis_binding(),
        MeasurementInput::BinaryPrevalence { events, total },
        None,
        &ctx(seed),
    )
    .ok()?
    .estimate(&ctx(seed))
    .ok()?;
    Some(Reading {
        interval: estimate.interval(REPORTED_LEVEL).ok()?,
        construction: construction(
            "MeasurementCorrectedFunctional",
            "Dag",
            "measurement.binary_misclassification.rogan_gladen",
            WALD,
            "delta_method_with_validation_variance",
            "declared_non_differential",
            "Frequentist",
            "latent_prevalence",
        ),
        rows: total,
    })
}

fn binary_risk_difference_replicate(seed: u64) -> Option<Reading> {
    let (sensitivity, specificity) = (0.9, 0.8);
    let (exposed_risk, unexposed_risk) = (0.4, 0.2);
    let m = grid_n(200) as u64;
    let per_arm = grid_n(500) as u64;
    let mut next = uniform(seed, 1);
    let model = estimated_binary_model(&mut next, m, sensitivity, specificity);
    let recorded = |risk: f64| sensitivity * risk + (1.0 - specificity) * (1.0 - risk);
    let table = TwoByTwoCounts {
        exposed_events: binomial(&mut next, per_arm, recorded(exposed_risk)),
        exposed_total: per_arm,
        unexposed_events: binomial(&mut next, per_arm, recorded(unexposed_risk)),
        unexposed_total: per_arm,
    };
    let estimate = StudyBuilder::measurement_model(
        model,
        analysis_binding(),
        MeasurementInput::BinaryRiskDifference {
            exposed_arm_id: "treated".into(),
            unexposed_arm_id: "control".into(),
            table,
        },
        None,
        &ctx(seed),
    )
    .ok()?
    .estimate(&ctx(seed))
    .ok()?;
    Some(Reading {
        interval: estimate.interval(REPORTED_LEVEL).ok()?,
        construction: construction(
            "MeasurementCorrectedFunctional",
            "Dag",
            "measurement.binary_misclassification.risk_difference",
            WALD,
            "delta_method_with_validation_variance",
            "declared_non_differential",
            "Frequentist",
            "latent_risk_difference",
        ),
        rows: 2 * per_arm,
    })
}

/// `X ~ N(0,1)`, `Z = 0.5 X + N(0,1)`, `W = X + N(0, 0.6)`, `Y = 1 + 2 X + 0.5 Z + N(0,1)`.
fn classical_world(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut normal = gaussian(seed);
    let (mut y, mut w, mut z) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::new());
    for _ in 0..n {
        let x = normal();
        let zi = 0.5 * x + normal();
        w.push(x + 0.6_f64.sqrt() * normal());
        y.push(1.0 + 2.0 * x + 0.5 * zi + normal());
        z.push(zi);
    }
    (y, w, z)
}

fn classical_model(
    error_variance: f64,
    standard_error: f64,
    evidence: ParameterEvidence,
) -> MeasurementModel {
    model(
        MeasurementRoute::ClassicalContinuousError,
        MeasurementKind::NoisyMisclassified,
        MeasurementParameters::ClassicalError {
            error_variance,
            error_variance_standard_error: standard_error,
            min_reliability: 0.1,
        },
        evidence,
    )
}

fn classical_replicate(seed: u64, estimate_error_variance: bool) -> Option<Reading> {
    let n = grid_n(500);
    let (y, w, z) = classical_world(n, seed);
    let model = if estimate_error_variance {
        // The error variance from `m` replicate pairs: `d = e1 - e2 ~ N(0, 2 sigma^2)`.
        let m = grid_n(200);
        let mut normal = gaussian(seed ^ 0x5eed_0001);
        let mean_square =
            (0..m).map(|_| (0.6_f64.sqrt() * (normal() - normal())).powi(2)).sum::<f64>()
                / m as f64;
        let variance = 0.5 * mean_square;
        classical_model(variance, variance * (2.0 / m as f64).sqrt(), validation_evidence(m as u64))
    } else {
        classical_model(0.6, 0.0, ParameterEvidence::Declared { declarer: "calibration".into() })
    };
    let estimate = StudyBuilder::measurement_model(
        model,
        analysis_binding(),
        MeasurementInput::ClassicalLinear {
            outcome: y,
            regressor: w,
            covariates: z,
            covariate_count: 1,
            replicate_counts: None,
        },
        None,
        &ctx(seed),
    )
    .ok()?
    .estimate(&ctx(seed))
    .ok()?;
    Some(Reading {
        interval: estimate.interval(REPORTED_LEVEL).ok()?,
        construction: construction(
            "MeasurementCorrectedFunctional",
            "Dag",
            "measurement.classical_continuous_error.linear",
            WALD,
            if estimate_error_variance {
                "delta_method_with_estimated_error_variance"
            } else {
                "delta_method_with_declared_error_variance"
            },
            "declared_non_differential",
            "Frequentist",
            "linear_coefficient",
        ),
        rows: n as u64,
    })
}

fn repeated_replicate(seed: u64) -> Option<Reading> {
    let units = grid_n(500);
    let mut normal = gaussian(seed);
    let (mut y, mut counts, mut values) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..units {
        let x = normal();
        y.push(1.0 + 1.5 * x + normal());
        let k = 2 + u32::from(i % 2 == 1);
        counts.push(k);
        for _ in 0..k {
            values.push(x + 0.5_f64.sqrt() * normal());
        }
    }
    let model = model(
        MeasurementRoute::RepeatedMeasurements,
        MeasurementKind::NoisyMisclassified,
        MeasurementParameters::Repeated { min_replicated_units: 50, min_reliability: 0.1 },
        ParameterEvidence::ReplicateSample { sample_id: "analysis-replicates".into() },
    );
    let estimate = StudyBuilder::measurement_model(
        model,
        analysis_binding(),
        MeasurementInput::RepeatedLinear {
            outcome: y,
            replicate_values: values,
            replicate_counts: counts,
            covariates: vec![],
            covariate_count: 0,
        },
        None,
        &ctx(seed),
    )
    .ok()?
    .estimate(&ctx(seed))
    .ok()?;
    Some(Reading {
        interval: estimate.interval(REPORTED_LEVEL).ok()?,
        construction: construction(
            "MeasurementCorrectedFunctional",
            "Dag",
            "measurement.repeated_measurements.linear",
            WALD,
            "delta_method_with_replicate_error_variance",
            "declared_non_differential",
            "Frequentist",
            "linear_coefficient",
        ),
        rows: units as u64,
    })
}

#[doc = "antecedent-measurement-group 1340 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.binary_misclassification measurement.binary_misclassification.wald_interval cov.measurement_corrected_functional.dag.frequentist.delta_method_wald.l95.measurement_binary_prevalence_wald_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn measurement_binary_prevalence_wald_l95() {
    measure_assay(
        "measurement_binary_prevalence_wald_l95",
        "latent_prevalence_0_3_sensitivity_0_9_specificity_0_8_estimated_validation_rates",
        "propagation_chain.binary_misclassification",
        "measurement.binary_misclassification.wald_interval",
        WALD,
        0.3,
        0x4D01_0000,
        binary_prevalence_replicate,
    );
}

#[doc = "antecedent-measurement-group 1341 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.binary_misclassification measurement.binary_misclassification.wald_interval cov.measurement_corrected_functional.dag.frequentist.delta_method_wald.l95.measurement_binary_risk_difference_wald_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn measurement_binary_risk_difference_wald_l95() {
    measure_assay(
        "measurement_binary_risk_difference_wald_l95",
        "latent_risks_0_4_and_0_2_shared_estimated_validation_rates",
        "propagation_chain.binary_misclassification",
        "measurement.binary_misclassification.wald_interval",
        WALD,
        0.2,
        0x4D02_0000,
        binary_risk_difference_replicate,
    );
}

#[doc = "antecedent-measurement-group 1342 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.classical_measurement_error measurement.classical_continuous_error.wald_interval cov.measurement_corrected_functional.dag.frequentist.delta_method_wald.l95.measurement_classical_error_declared_variance_wald_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn measurement_classical_error_declared_variance_wald_l95() {
    measure_assay(
        "measurement_classical_error_declared_variance_wald_l95",
        "linear_outcome_classical_error_variance_0_6_declared_exactly_coefficient_2",
        "propagation_chain.classical_measurement_error",
        "measurement.classical_continuous_error.wald_interval",
        WALD,
        2.0,
        0x4D03_0000,
        |seed| classical_replicate(seed, false),
    );
}

#[doc = "antecedent-measurement-group 1343 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.classical_measurement_error measurement.classical_continuous_error.wald_interval cov.measurement_corrected_functional.dag.frequentist.delta_method_wald.l95.measurement_classical_error_estimated_variance_wald_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn measurement_classical_error_estimated_variance_wald_l95() {
    measure_assay(
        "measurement_classical_error_estimated_variance_wald_l95",
        "linear_outcome_classical_error_variance_estimated_from_replicate_pairs_coefficient_2",
        "propagation_chain.classical_measurement_error",
        "measurement.classical_continuous_error.wald_interval",
        WALD,
        2.0,
        0x4D04_0000,
        |seed| classical_replicate(seed, true),
    );
}

#[doc = "antecedent-measurement-group 1344 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.repeated_measurement_error measurement.repeated_measurements.wald_interval cov.measurement_corrected_functional.dag.frequentist.delta_method_wald.l95.measurement_repeated_measurements_wald_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn measurement_repeated_measurements_wald_l95() {
    measure_assay(
        "measurement_repeated_measurements_wald_l95",
        "linear_outcome_two_or_three_replicates_per_unit_coefficient_1_5",
        "propagation_chain.repeated_measurement_error",
        "measurement.repeated_measurements.wald_interval",
        WALD,
        1.5,
        0x4D05_0000,
        repeated_replicate,
    );
}

// ---------------------------------------------------------------------------
// Latent posterior route
// ---------------------------------------------------------------------------

fn posterior_model(conditioned: bool) -> MeasurementModel {
    model(
        MeasurementRoute::ExternalLatentPosterior,
        MeasurementKind::LearnedVectorRepresentation,
        MeasurementParameters::ExternalPosterior {
            reference: PosteriorReference {
                provider_id: "vendor".into(),
                object_id: "latent-1".into(),
                version_id: "v3".into(),
                snapshot_id: "snap".into(),
                request_id: "req-1".into(),
            },
            conditioned_on_outcome: conditioned,
            min_draws: 20,
        },
        ParameterEvidence::ExternalProvider { provider_id: "vendor".into() },
    )
}

fn posterior_object() -> ExternalScientificObject {
    ExternalScientificObject::Posterior(PosteriorProviderContract {
        identity: ProviderObjectIdentity {
            provider_id: "vendor".into(),
            object_id: "latent-1".into(),
            version_id: "v3".into(),
            snapshot_id: "snap".into(),
            request_id: "req-1".into(),
        },
        kind: ExternalPosteriorKind::Parameter,
        quantities: vec![ScientificQuantity {
            variable_id: "construct:latent".into(),
            variable_name: "latent".into(),
            role: QuantityRole::Covariate,
            units: "unit".into(),
            population_id: "cohort".into(),
            regime_id: "observational".into(),
            horizon: 0,
            functional_id: "value".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        }],
        capabilities: vec![ExternalCapability::Sample, ExternalCapability::Mean],
    })
}

/// `X ~ N(0,1)`, `W = X + N(0,1)`, `Y = 1 + 2 X + N(0,1)`.
///
/// Outcome-free posterior: the provider knows the measurement law, so `X` given `W` has mean
/// `W / 2` and variance 1/2.
///
/// Outcome-conditioned posterior: the provider knows the measurement law but not the outcome
/// model `Y = alpha + beta X + N(0, sigma^2)`, so a joint draw is a proper imputation: first
/// `(alpha, beta, sigma^2)` from their posterior given `(W, Y)`, then `X` given `(W, Y)` and that
/// draw. Marginally `Y | W ~ N(alpha + gamma W, tau^2)` with `gamma = beta / 2` and
/// `tau^2 = sigma^2 + beta^2 / 2`; under the prior `1 / tau^2` on `(alpha, gamma, tau^2)`
/// restricted to `sigma^2 > 0` the posterior is `tau^2 = RSS / chi^2(n - 2)`,
/// `gamma ~ N(slope, tau^2 / Sww)`, `alpha ~ N(ybar - gamma wbar, tau^2 / n)`, draws with
/// `sigma^2 <= 0` rejected. Given the parameters `X` has precision `2 + beta^2 / sigma^2` and mean
/// `(W + beta (Y - alpha) / sigma^2) / precision`. Imputing at the true coefficient instead
/// would leave out the between-imputation variance Rubin's rules count.
fn posterior_replicate(seed: u64, conditioned: bool) -> Option<Reading> {
    const DRAWS: usize = 40;
    let n = grid_n(300);
    let mut normal = gaussian(seed);
    let (mut y, mut w) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for _ in 0..n {
        let x = normal();
        w.push(x + normal());
        y.push(1.0 + 2.0 * x + normal());
    }
    let mut draws = vec![0.0; n * DRAWS];
    if conditioned {
        let rows = n as f64;
        let w_mean = w.iter().sum::<f64>() / rows;
        let y_mean = y.iter().sum::<f64>() / rows;
        let sww: f64 = w.iter().map(|v| (v - w_mean).powi(2)).sum();
        let slope = w.iter().zip(&y).map(|(wi, yi)| (wi - w_mean) * yi).sum::<f64>() / sww;
        let rss: f64 =
            w.iter().zip(&y).map(|(wi, yi)| (yi - y_mean - slope * (wi - w_mean)).powi(2)).sum();
        let (mut s, mut attempts) = (0, 0);
        while s < DRAWS {
            attempts += 1;
            if attempts > 100 * DRAWS {
                return None;
            }
            let chi_square: f64 = (0..n - 2).map(|_| normal().powi(2)).sum();
            let tau2 = rss / chi_square;
            let gamma = slope + (tau2 / sww).sqrt() * normal();
            let alpha = y_mean - gamma * w_mean + (tau2 / rows).sqrt() * normal();
            let beta = 2.0 * gamma;
            let sigma2 = tau2 - 2.0 * gamma * gamma;
            if sigma2 <= 0.0 {
                continue;
            }
            let precision = 2.0 + beta * beta / sigma2;
            for i in 0..n {
                draws[s * n + i] = (w[i] + beta * (y[i] - alpha) / sigma2) / precision
                    + normal() / precision.sqrt();
            }
            s += 1;
        }
    } else {
        for s in 0..DRAWS {
            for i in 0..n {
                draws[s * n + i] = w[i] / 2.0 + 0.5_f64.sqrt() * normal();
            }
        }
    }
    let object = posterior_object();
    let attested = ExternalTrustState::attest(&object, "vendor").ok()?;
    let ctx = ctx(seed);
    let estimate = StudyBuilder::measurement_model(
        posterior_model(conditioned),
        analysis_binding(),
        MeasurementInput::LatentPosterior {
            outcome: y,
            draws,
            draw_count: DRAWS,
            covariates: Vec::new(),
            covariate_count: 0,
        },
        Some((&object, &attested)),
        &ctx,
    )
    .ok()?
    .estimate(&ctx)
    .ok()?;
    Some(Reading {
        interval: estimate.interval(REPORTED_LEVEL).ok()?,
        construction: construction(
            "MeasurementCorrectedFunctional",
            "Dag",
            if conditioned {
                "measurement.external_latent_posterior.multiple_imputation"
            } else {
                "measurement.external_latent_posterior.posterior_mean_substitution"
            },
            WALD,
            if conditioned {
                "rubin_total_variance"
            } else {
                "ordinary_least_squares_given_posterior_means"
            },
            "declared_non_differential",
            "Bayesian",
            "linear_coefficient",
        ),
        rows: n as u64,
    })
}

#[doc = "antecedent-measurement-group 1345 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.external_latent_posterior_measurement measurement.external_latent_posterior.wald_interval cov.measurement_corrected_functional.dag.bayesian.delta_method_wald.l95.measurement_latent_posterior_mean_substitution_wald_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn measurement_latent_posterior_mean_substitution_wald_l95() {
    measure_assay(
        "measurement_latent_posterior_mean_substitution_wald_l95",
        "gaussian_latent_exact_posterior_given_indicator_coefficient_2",
        "propagation_chain.external_latent_posterior_measurement",
        "measurement.external_latent_posterior.wald_interval",
        WALD,
        2.0,
        0x4D06_0000,
        |seed| posterior_replicate(seed, false),
    );
}

#[doc = "antecedent-measurement-group 1346 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.external_latent_posterior_measurement measurement.external_latent_posterior.wald_interval cov.measurement_corrected_functional.dag.bayesian.delta_method_wald.l95.measurement_latent_posterior_multiple_imputation_wald_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn measurement_latent_posterior_multiple_imputation_wald_l95() {
    measure_assay(
        "measurement_latent_posterior_multiple_imputation_wald_l95",
        "gaussian_latent_proper_posterior_given_indicator_and_outcome_coefficient_2",
        "propagation_chain.external_latent_posterior_measurement",
        "measurement.external_latent_posterior.wald_interval",
        WALD,
        2.0,
        0x4D07_0000,
        |seed| posterior_replicate(seed, true),
    );
}

#[doc = "antecedent-measurement-group 1994 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.binary_misclassification measurement.binary_misclassification.wald_interval cov.measurement_corrected_functional.dag.frequentist.delta_method_wald.l95.measurement_correction_wald_products.v2_validation_not_applicable.binary_prevalence_wald_interval"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.classical_measurement_error measurement.classical_continuous_error.wald_interval cov.measurement_corrected_functional.dag.frequentist.delta_method_wald.l95.measurement_correction_wald_products.v2_validation_not_applicable.classical_error_wald_interval"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.repeated_measurement_error measurement.repeated_measurements.wald_interval cov.measurement_corrected_functional.dag.frequentist.delta_method_wald.l95.measurement_correction_wald_products.v2_validation_not_applicable.repeated_measurements_wald_interval"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.external_latent_posterior_measurement measurement.external_latent_posterior.wald_interval cov.measurement_corrected_functional.dag.bayesian.delta_method_wald.l95.measurement_correction_wald_products.v2_validation_not_applicable.latent_posterior_wald_interval"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn measurement_correction_wald_products() {
    measure_product(
        "binary_prevalence_wald_interval",
        "latent_prevalence_0_3_sensitivity_0_9_specificity_0_8_estimated_validation_rates",
        "propagation_chain.binary_misclassification",
        "measurement.binary_misclassification.wald_interval",
        WALD,
        0.3,
        0x4D01_0000,
        binary_prevalence_replicate,
    );
    measure_product(
        "classical_error_wald_interval",
        "linear_outcome_classical_error_variance_0_6_declared_exactly_coefficient_2",
        "propagation_chain.classical_measurement_error",
        "measurement.classical_continuous_error.wald_interval",
        WALD,
        2.0,
        0x4D03_0000,
        |seed| classical_replicate(seed, false),
    );
    measure_product(
        "repeated_measurements_wald_interval",
        "linear_outcome_two_or_three_replicates_per_unit_coefficient_1_5",
        "propagation_chain.repeated_measurement_error",
        "measurement.repeated_measurements.wald_interval",
        WALD,
        1.5,
        0x4D05_0000,
        repeated_replicate,
    );
    measure_product(
        "latent_posterior_wald_interval",
        "gaussian_latent_exact_posterior_given_indicator_coefficient_2",
        "propagation_chain.external_latent_posterior_measurement",
        "measurement.external_latent_posterior.wald_interval",
        WALD,
        2.0,
        0x4D06_0000,
        |seed| posterior_replicate(seed, false),
    );
}

// ---------------------------------------------------------------------------
// Pooled differential transport
// ---------------------------------------------------------------------------

const SIMULATION: &str = "equal_tailed_simulation_interval";
const POOLED_PRODUCT: &str = "measurement.model_contract.pooled_differential_interval";

fn expit(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn logit(p: f64) -> f64 {
    (p / (1.0 - p)).ln()
}

/// A validation sample of `m` true positives and `m` true negatives of a population whose
/// error rates are `sensitivity` and `specificity`.
fn validation_of(
    next: &mut impl FnMut() -> f64,
    population: &str,
    m: u64,
    sensitivity: f64,
    specificity: f64,
) -> PopulationValidation {
    let true_positive = binomial(next, m, sensitivity);
    let true_negative = binomial(next, m, specificity);
    PopulationValidation {
        population: population.to_owned(),
        true_positive,
        false_negative: m - true_positive,
        true_negative,
        false_positive: m - true_negative,
    }
}

fn pooled_replicate(seed: u64, tau: f64, target_validated: bool) -> Option<Reading> {
    const SOURCES: usize = 6;
    const DRAWS: usize = 2000;
    let prevalence = 0.3;
    let (mu_sensitivity, mu_specificity) = (logit(0.9), logit(0.85));
    let m = grid_n(200) as u64;
    let total = grid_n(1000) as u64;
    let mut normal = gaussian(seed);
    let mut next = uniform(seed, 7);
    let mut sources = Vec::with_capacity(SOURCES);
    for k in 0..SOURCES {
        let sensitivity = expit(mu_sensitivity + tau * normal());
        let specificity = expit(mu_specificity + tau * normal());
        sources.push(validation_of(&mut next, &format!("source-{k}"), m, sensitivity, specificity));
    }
    let target_sensitivity = expit(mu_sensitivity + tau * normal());
    let target_specificity = expit(mu_specificity + tau * normal());
    let recorded =
        target_sensitivity * prevalence + (1.0 - target_specificity) * (1.0 - prevalence);
    let observed_positive = binomial(&mut next, total, recorded);
    let own = target_validated
        .then(|| validation_of(&mut next, "target", m, target_sensitivity, target_specificity));
    let mut request =
        PooledDifferentialTransportRequest::new(sources, "target", observed_positive, total, DRAWS);
    if let Some(validation) = own {
        request = request.with_target_validation(validation);
    }
    let run =
        antecedent::analysis::compiled_measurement_transport::CompiledPooledDifferentialTransport::compile(request).ok()?.execute(&ctx(seed)).ok()?;
    let correction = run.correction;
    Some(Reading {
        interval: correction.interval,
        construction: construction(
            "MeasurementCorrectedFunctional",
            "Dag",
            "measurement_transport.pooled_differential",
            SIMULATION,
            "",
            if target_validated {
                "random_effects_logit_pool_with_target_validation"
            } else {
                "random_effects_logit_pool"
            },
            "Frequentist",
            "latent_prevalence_target",
        ),
        rows: total,
    })
}

#[doc = "antecedent-measurement-group 1347 grid"]
#[doc = "antecedent-measurement-assay capability:structural.pooled_differential_transport measurement.model_contract.pooled_differential_interval cov.measurement_corrected_functional.dag.frequentist.equal_tailed_simulation_interval.l95.measurement_pooled_differential_heterogeneous_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn measurement_pooled_differential_heterogeneous_l95() {
    measure_assay(
        "measurement_pooled_differential_heterogeneous_l95",
        "six_sources_logit_error_rates_between_population_sd_0_3_target_unvalidated",
        "structural.pooled_differential_transport",
        POOLED_PRODUCT,
        SIMULATION,
        0.3,
        0x4D08_0000,
        |seed| pooled_replicate(seed, 0.3, false),
    );
}

#[doc = "antecedent-measurement-group 1348 grid"]
#[doc = "antecedent-measurement-assay capability:structural.pooled_differential_transport measurement.model_contract.pooled_differential_interval cov.measurement_corrected_functional.dag.frequentist.equal_tailed_simulation_interval.l95.measurement_pooled_differential_target_validated_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn measurement_pooled_differential_target_validated_l95() {
    measure_assay(
        "measurement_pooled_differential_target_validated_l95",
        "six_sources_logit_error_rates_between_population_sd_0_3_target_validated",
        "structural.pooled_differential_transport",
        POOLED_PRODUCT,
        SIMULATION,
        0.3,
        0x4D09_0000,
        |seed| pooled_replicate(seed, 0.3, true),
    );
}

#[doc = "antecedent-measurement-group 1349 grid"]
#[doc = "antecedent-measurement-assay capability:structural.pooled_differential_transport measurement.model_contract.pooled_differential_interval cov.measurement_corrected_functional.dag.frequentist.equal_tailed_simulation_interval.l95.measurement_pooled_differential_homogeneous_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn measurement_pooled_differential_homogeneous_l95() {
    // Conservative by construction: the between-population variance is at its boundary zero and
    // every drawn variance is at least zero, so no draw's predictive law is narrower than the
    // true one.
    tally_of(
        "measurement_pooled_differential_homogeneous_l95",
        "six_sources_identical_error_rates_target_unvalidated",
        Some("structural.pooled_differential_transport"),
        SIMULATION,
        0.3,
        0x4D0A_0000,
        |seed| pooled_replicate(seed, 0.0, false),
    )
    .for_product(POOLED_PRODUCT)
    .assert_one_sided(
        CoverageSide::Upper,
        "the target prevalence covered at least nominally when the error rates do not differ by population",
    );
}

// ---------------------------------------------------------------------------
// Temporal misclassification
// ---------------------------------------------------------------------------

const PERIODS: usize = 6;

/// Which published interval of the temporal design a replicate scores.
#[derive(Clone, Copy)]
struct Coordinate {
    /// Index of the coordinate in the published section.
    index: usize,
    /// The coordinate's value under the data law.
    truth: f64,
}

/// The excursion contrast `0.25`.
const CONTRAST: Coordinate = Coordinate { index: 0, truth: 0.25 };
/// The control arm mean `0.3`.
const CONTROL_MEAN: Coordinate = Coordinate { index: 2, truth: 0.3 };

/// The functional label without the estimated Youden index the frequentist route appends to it:
/// the index is a value of the replicate, not part of the construction.
fn functional_label(functional: &str) -> String {
    const MARK: &str = " (Youden index ";
    let Some(start) = functional.find(MARK) else {
        return functional.to_owned();
    };
    let end = functional[start..].find(')').map_or(functional.len(), |close| start + close + 1);
    format!("{}{}", &functional[..start], &functional[end..])
}

fn temporal_replicate(
    seed: u64,
    inference: InferenceMode,
    coordinate: Coordinate,
    method: &'static str,
) -> Option<Reading> {
    let (sensitivity, specificity) = (0.9, 0.85);
    let units = grid_n(200);
    let m = grid_n(200) as u64;
    let mut next = uniform(seed, 3);
    let (mut labels, mut periods, mut assignment, mut recorded) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for i in 0..units {
        let label: std::sync::Arc<str> = format!("u{i}").into();
        for t in 0..PERIODS {
            let treated = next() < 0.5;
            let truth = next() < 0.3 + if treated { 0.25 } else { 0.0 };
            let observed = if truth { next() < sensitivity } else { next() >= specificity };
            labels.push(label.clone());
            periods.push(i64::try_from(t).expect("the index fits in i64"));
            assignment.push(treated);
            recorded.push(f64::from(u8::from(observed)));
        }
    }
    let rows = labels.len();
    let true_positive = binomial(&mut next, m, sensitivity);
    let true_negative = binomial(&mut next, m, specificity);
    let counts = OutcomeMisclassification {
        true_positive,
        false_negative: m - true_positive,
        true_negative,
        false_positive: m - true_negative,
    };
    let query = TemporalDesignQuery {
        outcome: VariableId::from_raw(0),
        units: labels.into(),
        periods: periods.as_slice().into(),
        lag: 0,
        assignment: TemporalAssignment::TwoArm {
            assignment: assignment.as_slice().into(),
            probability: vec![0.5; rows].into(),
        },
        functional: TemporalDesignFunctional::Mean,
        min_probability: 0.05,
        outcome_misclassification: Some(counts),
    };
    let data = TabularData::from_f64_columns([("y", recorded.as_slice())]).ok()?;
    let result = Study::tabular(data)
        .query(CausalQuery::TemporalDesign(query))
        .inference(inference)
        .build()
        .ok()?
        .run(&ctx(seed))
        .ok()?;
    let fit = result.temporal_design()?;
    let (lower, upper) = (*fit.lower.get(coordinate.index)?, *fit.upper.get(coordinate.index)?);
    let name = fit.coordinates.get(coordinate.index)?;
    let bayesian = method == TEMPORAL_CREDIBLE;
    // The temporal section's admitted row is carried on the result even though
    // the primary effect status is empty. A declined row is a skipped replicate.
    let unit = result.unit()?;
    Some(Reading {
        interval: (lower, upper),
        construction: Construction {
            query: "TemporalDesign".into(),
            graph_class: "RandomizedTrial".into(),
            structure: "design".into(),
            modality: "tabular".into(),
            inference: if bayesian { "Bayesian" } else { "Frequentist" }.into(),
            estimator: result.logical_plan.estimator.as_deref().unwrap_or("").to_owned(),
            interval_method: method.into(),
            se_kind: fit.uncertainty.to_string(),
            dependence: "cluster".into(),
            posterior: String::new(),
            functional: format!("{}|{name}", functional_label(fit.functional.as_ref())),
            identification: "point".into(),
            reported_level: REPORTED_LEVEL,
            unit: Some(format!("{}\t{}", unit.kind(), unit.record_id())),
        },
        rows: fit.pairs,
    })
}

const TEMPORAL_NORMAL: &str = "temporal_design_cluster_robust_normal";
const TEMPORAL_CREDIBLE: &str = "temporal_design_posterior_quantile";

fn bayesian() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(1000))
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
#[doc = "antecedent-measurement-group 1350 grid"]
#[doc = "antecedent-measurement-assay graphless:temporal_design:two_arm:cluster_robust_ratio_normal_with_validation_delta:pointwise_95_normal_interval ~mean%3B%20outcome%20misclassification%20corrected%7Cexcursion_effect cov.temporal_design.randomized_trial.frequentist.temporal_design_cluster_robust_normal.l95.temporal_misclassification_frequentist_contrast_l95.v2_validation_not_applicable"]
fn temporal_misclassification_frequentist_contrast_l95() {
    measure(
        "temporal_misclassification_frequentist_contrast_l95",
        "randomized_panel_binary_outcome_recorded_with_sensitivity_0_9_specificity_0_85_contrast_0_25",
        None,
        TEMPORAL_NORMAL,
        CONTRAST.truth,
        0x4D0B_0000,
        |seed| temporal_replicate(seed, InferenceMode::Frequentist, CONTRAST, TEMPORAL_NORMAL),
    );
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
#[doc = "antecedent-measurement-group 1351 grid"]
#[doc = "antecedent-measurement-assay graphless:temporal_design:two_arm:cluster_robust_ratio_normal_with_validation_delta:pointwise_95_normal_interval ~mean%3B%20outcome%20misclassification%20corrected%7Ccontrol_mean cov.temporal_design.randomized_trial.frequentist.temporal_design_cluster_robust_normal.l95.temporal_misclassification_frequentist_control_mean_l95.v2_validation_not_applicable"]
fn temporal_misclassification_frequentist_control_mean_l95() {
    measure(
        "temporal_misclassification_frequentist_control_mean_l95",
        "randomized_panel_binary_outcome_recorded_with_sensitivity_0_9_specificity_0_85_control_mean_0_3",
        None,
        TEMPORAL_NORMAL,
        CONTROL_MEAN.truth,
        0x4D0C_0000,
        |seed| temporal_replicate(seed, InferenceMode::Frequentist, CONTROL_MEAN, TEMPORAL_NORMAL),
    );
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
#[doc = "antecedent-measurement-group 1352 grid"]
#[doc = "antecedent-measurement-assay graphless:temporal_design:two_arm:bayesian_bootstrap_with_beta_validation_draws:pointwise_95_posterior_quantiles ~mean%3B%20outcome%20misclassification%20corrected%7Cexcursion_effect cov.temporal_design.randomized_trial.bayesian.temporal_design_posterior_quantile.l95.temporal_misclassification_bayesian_contrast_l95.v2_validation_not_applicable"]
fn temporal_misclassification_bayesian_contrast_l95() {
    measure(
        "temporal_misclassification_bayesian_contrast_l95",
        "randomized_panel_binary_outcome_recorded_with_sensitivity_0_9_specificity_0_85_contrast_0_25_bayesian_bootstrap",
        None,
        TEMPORAL_CREDIBLE,
        CONTRAST.truth,
        0x4D0D_0000,
        |seed| temporal_replicate(seed, bayesian(), CONTRAST, TEMPORAL_CREDIBLE),
    );
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
#[doc = "antecedent-measurement-group 1353 grid"]
#[doc = "antecedent-measurement-assay graphless:temporal_design:two_arm:bayesian_bootstrap_with_beta_validation_draws:pointwise_95_posterior_quantiles ~mean%3B%20outcome%20misclassification%20corrected%7Ccontrol_mean cov.temporal_design.randomized_trial.bayesian.temporal_design_posterior_quantile.l95.temporal_misclassification_bayesian_control_mean_l95.v2_validation_not_applicable"]
fn temporal_misclassification_bayesian_control_mean_l95() {
    measure(
        "temporal_misclassification_bayesian_control_mean_l95",
        "randomized_panel_binary_outcome_recorded_with_sensitivity_0_9_specificity_0_85_control_mean_0_3_bayesian_bootstrap",
        None,
        TEMPORAL_CREDIBLE,
        CONTROL_MEAN.truth,
        0x4D0E_0000,
        |seed| temporal_replicate(seed, bayesian(), CONTROL_MEAN, TEMPORAL_CREDIBLE),
    );
}

// ---------------------------------------------------------------------------
// Posterior composition
// ---------------------------------------------------------------------------

const COMPOSED_LEVEL: f64 = 0.95;
const POSTERIOR_DRAWS: usize = 200;

#[derive(Clone, Copy)]
enum Law {
    /// Bivariate normal, means 1.0 and 0.4, unit variances, correlation 0.6; contrast truth 0.6.
    Gaussian,
    /// Shared-evidence skewed pair `x = E1`, `y = 0.5 E1 + 0.5 E2`, exponential `E`; truth 0.
    Skewed,
}

impl Law {
    fn truth(self) -> f64 {
        match self {
            Self::Gaussian => 0.6,
            Self::Skewed => 0.0,
        }
    }
}

fn rows_of(law: Law, n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let (mut x, mut y) = (Vec::with_capacity(n), Vec::with_capacity(n));
    match law {
        Law::Gaussian => {
            let mut normal = gaussian(seed);
            let rho = 0.6_f64;
            for _ in 0..n {
                let (z1, z2) = (normal(), normal());
                x.push(1.0 + z1);
                y.push(0.4 + rho * z1 + (1.0 - rho * rho).sqrt() * z2);
            }
        }
        Law::Skewed => {
            let mut next = uniform(seed, 1);
            for _ in 0..n {
                let (e1, e2) = (-next().ln(), -next().ln());
                x.push(e1);
                y.push(0.5 * e1 + 0.5 * e2);
            }
        }
    }
    (x, y)
}

/// Bind a composed claim's key, owned by the composed-interval capability the claim publishes.
fn bind_basis(tally: &mut CoverageTally, basis: &CalibrationBasis) {
    tally.bind_validation(
        &Construction {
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
            unit: Some("capability\tpropagation_chain.joint_law_composed_interval_check".into()),
        },
        ScopeFacts {
            row_count: basis.row_count,
            replicates_ok: basis.replicates_ok,
            posterior_draws: basis.posterior_draws,
            unidentified_mass: basis.unidentified_mass,
        },
        &basis.validation,
    );
}

/// The normal interval a claim reports and the key it is measured under.
fn reading_of(claim: &PropagationClaim, rows: usize) -> (Option<(f64, f64)>, CalibrationBasis) {
    let basis = claim
        .composed_interval_basis(NORMAL_APPROXIMATION_CONSTRUCTION, rows as u64)
        .expect("composed key");
    let interval = claim
        .check_composed_interval_in(
            NORMAL_APPROXIMATION_CONSTRUCTION,
            rows as u64,
            &antecedent_core::ExecutionContext::for_tests(0),
        )
        .expect("the compiled composition publishes its normal approximation")
        .bounds();
    (interval, basis)
}

/// Aligned Bayesian-bootstrap posterior draws of two sample means: one set of Exp(1) row weights
/// per draw, shared by both means.
fn posterior_composition(test: &'static str, dgp: &'static str, law: Law) {
    let n = grid_n(400);
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp, interval: NORMAL_APPROXIMATION_CONSTRUCTION },
        COMPOSED_LEVEL,
    )
    .measures("capability", "propagation_chain.joint_law_composed_interval_check");
    let results = map_replicates(n_sim(), |replicate| {
        let seed = grid_seed(0x4D10_0000 + replicate);
        let (x, y) = rows_of(law, n, seed);
        let mut next = uniform(seed, 3);
        let (mut px, mut py) =
            (Vec::with_capacity(POSTERIOR_DRAWS), Vec::with_capacity(POSTERIOR_DRAWS));
        for _ in 0..POSTERIOR_DRAWS {
            let (mut total, mut sx, mut sy) = (0.0, 0.0, 0.0);
            for i in 0..n {
                let weight = -next().ln();
                total += weight;
                sx += weight * x[i];
                sy += weight * y[i];
            }
            px.push(sx / total);
            py.push(sy / total);
        }
        let alignment = format!("posterior-{seed}");
        let dx = PropagationDraws::aligned("x", "shared_rows", alignment.clone(), px);
        let dy = PropagationDraws::aligned("y", "shared_rows", alignment, py);
        let claim = propagate_aligned_linear_spread(
            PropagationOperation::Contrast,
            (1.0, -1.0),
            &dx,
            &dy,
            &ctx(seed),
        )
        .expect("claim");
        reading_of(&claim, n)
    });
    for (interval, basis) in results {
        bind_basis(&mut tally, &basis);
        tally.record(interval, law.truth());
    }
    tally.assert();
}

#[doc = "antecedent-measurement-group 1354 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.joint_law_composed_interval_check ~contrast%7Caligned_joint_law%7Cestimate%2Cestimate cov.composed_quantity.not_applicable.frequentist.normal_approximation.l95.composed_contrast_aligned_posterior_gaussian_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn composed_contrast_aligned_posterior_gaussian_l95() {
    posterior_composition(
        "composed_contrast_aligned_posterior_gaussian_l95",
        "bivariate_normal_rho_0.6_aligned_bayesian_bootstrap_posterior_of_the_sample_means",
        Law::Gaussian,
    );
}

#[doc = "antecedent-measurement-group 1355 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.joint_law_composed_interval_check ~contrast%7Caligned_joint_law%7Cestimate%2Cestimate cov.composed_quantity.not_applicable.frequentist.normal_approximation.l95.composed_contrast_aligned_posterior_skewed_pair_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn composed_contrast_aligned_posterior_skewed_pair_l95() {
    posterior_composition(
        "composed_contrast_aligned_posterior_skewed_pair_l95",
        "exponential_pair_shared_evidence_aligned_bayesian_bootstrap_posterior_of_the_sample_means",
        Law::Skewed,
    );
}
