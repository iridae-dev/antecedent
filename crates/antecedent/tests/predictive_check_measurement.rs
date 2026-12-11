//! False rejection and power of the prior and posterior predictive checks a Bayesian
//! g-computation publishes, scored at the design each check states.
//!
//! Each check publishes a tail fraction of the observed outcome mean against a replicate law:
//! `(1 + count) / (n + 1)` of the replicates at or beyond the observed value, doubled and
//! capped at 1 for the two-sided p-value. The check rejects at `alpha = 0.05` when that
//! p-value is below `alpha`.
//!
//! * Prior predictive check. When the data are generated from the stated prior law and the
//!   stated model (coefficients drawn from the Gaussian prior, Gaussian errors at the stated
//!   known variance), the observed mean and every replicate mean have one law, so the tail
//!   fraction is discretely uniform and the rejection rate is at most `alpha`. Against data
//!   drawn from a prior shifted by `PRIOR_SHIFT_SDS` prior standard deviations the check
//!   should reject; that detection rate is reported.
//! * Posterior predictive check. When the data come from the fitted model class at fixed true
//!   coefficients, the replicates are drawn from the same posterior predictive law that
//!   generated the fit, and the tail of a statistic the fit adapts to is conservative: the
//!   rejection rate is at most `alpha`. Against data with curvature the straight-line model
//!   cannot express, the realized-residual axis of the same check should reject; that
//!   detection rate is reported.
//!
//! Each false-rejection test scores a Boolean per replicate (the check did not reject) at level
//! `1 - alpha` against the one-sided performance floor, so a rejection rate below `alpha`
//! passes and one above it does not. A replicate whose check is not published is a skip, which
//! counts as a miss. The power tests report the detection rate; no power requirement is
//! stated for these checks and none is invented here. Replicate counts, sample sizes and seeds
//! come from the shared measurement harness.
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
    clippy::cast_possible_truncation,
    reason = "row indices and draw counts convert exactly at these sizes"
)]

mod common;

use antecedent::validate::PredictiveCheckKind;
use antecedent::{BayesianConfig, InferenceMode, RefuteSuite, Study};
use antecedent_core::{AverageEffectQuery, CausalRng, ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_kernels::standard_normal;
use antecedent_prob::{GaussianCoefficientPrior, PriorSet, PriorSpec};

use common::measurement::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, grid_n, grid_seed,
    map_replicates, n_sim,
};

/// Tolerance the checks are scored at: a check rejects when its published p-value is below this.
/// The records are at level `1 - ALPHA`.
const ALPHA: f64 = 0.05;

/// Base row count of the designs (scaled by the measurement grid).
const ROWS: usize = 100;

/// Posterior draws of every study.
const DRAWS: u32 = 400;

/// Residual standard deviation of the data and the known residual variance of the stated prior.
const SIGMA: f64 = 1.0;

/// Prior standard deviation of both coefficients (mean zero) in the prior-check design.
const PRIOR_SD: f64 = 1.0;

/// Shift of the generating prior from the stated one, in prior standard deviations.
const PRIOR_SHIFT_SDS: f64 = 4.0;

/// True coefficients of the posterior-check design.
const INTERCEPT: f64 = 1.0;
const SLOPE: f64 = 0.5;

/// Weight of the standardised squared regressor the straight-line model cannot express.
const CURVATURE: f64 = 1.0;

const PRIOR_UNIT: &str = "design_based.prior_predictive_check";
const POSTERIOR_UNIT: &str = "design_based.posterior_predictive_check";

const NULL_TARGET: &str =
    "predictive check rejects at most alpha = 0.05 of the time when its stated model is correct";

/// The two published p-values a design scores.
#[derive(Clone, Copy)]
struct Published {
    location: f64,
    residual: f64,
}

/// A regressor with mean zero and unit mean square, equally spaced over the rows.
fn regressor(n: usize) -> Vec<f64> {
    let centre = (n as f64 - 1.0) / 2.0;
    let raw: Vec<f64> = (0..n).map(|i| i as f64 - centre).collect();
    let scale = (raw.iter().map(|v| v * v).sum::<f64>() / n as f64).sqrt();
    raw.iter().map(|v| v / scale).collect()
}

/// Run the study on `(t, y)` and read the check of `kind` it publishes.
fn published(
    t: &[f64],
    y: &[f64],
    prior: Option<PriorSet>,
    kind: PredictiveCheckKind,
    seed: u64,
) -> Option<Published> {
    let data = TabularData::from_f64_columns([("t", t), ("y", y)]).ok()?;
    let mut dag = Dag::with_variables(2);
    dag.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).ok()?;
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    let mut config = BayesianConfig::conjugate().n_draws(DRAWS as usize);
    if let Some(prior) = prior {
        config = config.prior(prior);
    }
    let result = Study::tabular(data)
        .graph(dag)
        .query(query)
        .inference(InferenceMode::Bayesian(config))
        .refute(RefuteSuite::Cheap)
        .build()
        .ok()?
        .run(&ExecutionContext::for_tests(seed))
        .ok()?;
    let check = result.predictive_checks.iter().find(|check| check.kind == kind)?;
    Some(Published { location: check.p_value, residual: check.residual_p_value })
}

/// The prior stated to the study: independent `N(0, PRIOR_SD^2)` coefficients and the known
/// residual variance.
fn stated_prior() -> PriorSet {
    PriorSet {
        specs: vec![
            PriorSpec::GaussianCoefficients(GaussianCoefficientPrior {
                mean: [0.0, 0.0].into(),
                variance: [PRIOR_SD * PRIOR_SD, PRIOR_SD * PRIOR_SD].into(),
            }),
            PriorSpec::KnownResidualVariance(SIGMA * SIGMA),
        ],
        contrast: None,
        categorical: Vec::new(),
        restrictions: Vec::new(),
    }
}

/// One prior-check replicate: coefficients drawn from the generating prior (the stated one
/// shifted by `shift_sds` prior standard deviations), data from the stated model.
fn prior_published(n: usize, seed: u64, shift_sds: f64) -> Option<Published> {
    let mut rng = CausalRng::from_seed(seed);
    let t = regressor(n);
    let beta = [
        PRIOR_SD * (shift_sds + standard_normal(&mut rng)),
        PRIOR_SD * (shift_sds + standard_normal(&mut rng)),
    ];
    let y: Vec<f64> =
        t.iter().map(|ti| beta[0] + beta[1] * ti + SIGMA * standard_normal(&mut rng)).collect();
    published(&t, &y, Some(stated_prior()), PredictiveCheckKind::Prior, seed ^ 0x5EED_0010)
}

/// One posterior-check replicate: data from the straight-line model at the true coefficients,
/// plus `curvature` times the standardised squared regressor.
fn posterior_published(n: usize, seed: u64, curvature: f64) -> Option<Published> {
    let mut rng = CausalRng::from_seed(seed);
    let t = regressor(n);
    let y: Vec<f64> = t
        .iter()
        .map(|ti| {
            INTERCEPT
                + SLOPE * ti
                + curvature * (ti * ti - 1.0)
                + SIGMA * standard_normal(&mut rng)
        })
        .collect();
    published(&t, &y, None, PredictiveCheckKind::Posterior, seed ^ 0x5EED_0011)
}

fn measure(
    seed_base: u64,
    replicate: impl Fn(usize, u64) -> Option<Published> + Sync,
) -> (usize, Vec<Option<Published>>) {
    let n = grid_n(ROWS);
    (n, map_replicates(n_sim(), |rep| replicate(n, grid_seed(seed_base + rep))))
}

fn construction(unit: &str, prior_check: bool) -> Construction {
    Construction {
        query: "PredictiveCheck".into(),
        graph_class: "DesignBased".into(),
        structure: "design".into(),
        modality: "tabular".into(),
        inference: "Bayesian".into(),
        estimator: "gaussian_conjugate".into(),
        interval_method: "none".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: if prior_check { "gaussian_known_error_law" } else { "normal_inverse_gamma" }
            .into(),
        functional: if prior_check {
            "prior_predictive_location_tail"
        } else {
            "posterior_predictive_location_tail"
        }
        .into(),
        identification: "point".into(),
        reported_level: REPORTED_LEVEL,
        unit: Some(format!("capability\t{unit}")),
    }
}

/// Score "the location tail did not reject" at level `1 - ALPHA` against the performance floor.
fn false_rejection(
    mut tally: CoverageTally,
    unit: &str,
    prior_check: bool,
    rows: usize,
    runs: &[Option<Published>],
) {
    assert!((REPORTED_LEVEL - (1.0 - ALPHA)).abs() < 1e-12, "records are at level 1 - alpha");
    for run in runs {
        match run {
            None => tally.skip(),
            Some(published) => {
                let passed = published.location >= ALPHA;
                tally.bind_validation(
                    &construction(unit, prior_check),
                    ScopeFacts {
                        row_count: rows as u64,
                        replicates_ok: None,
                        posterior_draws: Some(DRAWS),
                        unidentified_mass: 0.0,
                    },
                    "not_applicable",
                );
                tally.record_performance(&passed, passed);
            }
        }
    }
    tally.assert_performance(NULL_TARGET);
}

/// Report the rate at which `rejects` fires; nothing is asserted. A replicate that published no
/// check is not a detection. The tally keeps no record; it persists its state so an extended
/// run counts every replicate.
fn power(
    test: &str,
    axis: &str,
    violation: &str,
    rows: usize,
    runs: &[Option<Published>],
    rejects: impl Fn(&Published) -> bool,
) {
    let mut tally = CoverageTally::new(format!("{test} [{axis}]"), REPORTED_LEVEL);
    for run in runs {
        match run {
            None => tally.skip(),
            Some(published) => {
                let detected = rejects(published);
                tally.record_performance(&detected, detected);
            }
        }
    }
    tally.persist();
    eprintln!(
        "calibration-power test={test} axis={axis} violation=\"{violation}\" rows={rows} \
         detected={}/{} power={:.3}",
        tally.covered(),
        tally.attempts(),
        tally.rate()
    );
}

// ------------------------------------------------------------- prior predictive check

#[doc = "antecedent-measurement-group 2726 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.prior_predictive_check predictive_check.prior.location_tail.1 cov.predictive_check.design_based.bayesian.none.l95.prior_check_false_rejection_under_data_from_the_stated_prior.v2_validation_not_applicable.location_tail"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn prior_check_false_rejection_under_data_from_the_stated_prior() {
    const TEST: &str = "prior_check_false_rejection_under_data_from_the_stated_prior";
    antecedent::evidence_unit!("capability", PRIOR_UNIT);
    let (n, runs) = measure(0x7F50_0000, |n, seed| prior_published(n, seed, 0.0));
    let tally = CoverageTally::for_record(
        RecordKey { test: TEST, dgp: "stated_prior", interval: "none" },
        REPORTED_LEVEL,
    )
    .labelled("location_tail")
    .measures("capability", PRIOR_UNIT)
    .for_product("predictive_check.prior.location_tail.1");
    false_rejection(tally, PRIOR_UNIT, true, n, &runs);
}

#[doc = "antecedent-measurement-group 2727 grid"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn prior_check_power_against_a_misstated_prior() {
    antecedent::evidence_unit!("capability", PRIOR_UNIT);
    let (n, runs) = measure(0x7F51_0000, |n, seed| prior_published(n, seed, PRIOR_SHIFT_SDS));
    power(
        "prior_check_power_against_a_misstated_prior",
        "location_tail",
        "data from a prior shifted 4 prior standard deviations",
        n,
        &runs,
        |published| published.location < ALPHA,
    );
}

// ---------------------------------------------------------- posterior predictive check

#[doc = "antecedent-measurement-group 2728 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.posterior_predictive_check predictive_check.posterior.location_tail.1 cov.predictive_check.design_based.bayesian.none.l95.posterior_check_false_rejection_under_a_correct_model.v2_validation_not_applicable.location_tail"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn posterior_check_false_rejection_under_a_correct_model() {
    const TEST: &str = "posterior_check_false_rejection_under_a_correct_model";
    antecedent::evidence_unit!("capability", POSTERIOR_UNIT);
    let (n, runs) = measure(0x7F52_0000, |n, seed| posterior_published(n, seed, 0.0));
    let tally = CoverageTally::for_record(
        RecordKey { test: TEST, dgp: "correct_model", interval: "none" },
        REPORTED_LEVEL,
    )
    .labelled("location_tail")
    .measures("capability", POSTERIOR_UNIT)
    .for_product("predictive_check.posterior.location_tail.1");
    false_rejection(tally, POSTERIOR_UNIT, false, n, &runs);
}

#[doc = "antecedent-measurement-group 2729 grid"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn posterior_check_power_against_neglected_curvature() {
    antecedent::evidence_unit!("capability", POSTERIOR_UNIT);
    let (n, runs) = measure(0x7F53_0000, |n, seed| posterior_published(n, seed, CURVATURE));
    power(
        "posterior_check_power_against_neglected_curvature",
        "residual_omnibus",
        "curvature of one outcome standard deviation in the standardised squared regressor",
        n,
        &runs,
        |published| published.residual < ALPHA,
    );
}
