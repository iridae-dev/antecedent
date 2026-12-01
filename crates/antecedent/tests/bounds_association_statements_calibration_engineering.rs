//! Engineering tests of the surface `bounds_association_statements_calibration.rs` covers. `bounds_association_statements_calibration.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    reason = "row indices and counts convert exactly at these sizes"
)]

mod common;

use antecedent::analysis::StudyBuilder;
use antecedent::{
    AssociationFunctional, AssociationOutcome, AssociationQuery,
    BayesianConfig, CausalQuery, InferenceMode, PreparedStudy, RefuteSuite, Study, StudyResult,
};
use antecedent_core::{DeclaredSamplingDesign, ExecutionContext, VariableId};
use antecedent_data::{TabularData, TimeSeriesData};
use common::calibration::{
    Construction, REPORTED_LEVEL, ScopeFacts, Z95, gaussian, normal_interval, stream_seed, uniform,
};
use common::calibration_bind::{constructions, keep_exact_publisher};

/// One replicate's construction, scope facts and validation mode as the bind helpers take them.
type Reported = (Construction, ScopeFacts, &'static str);

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

/// What a design states about the interval it scores.
struct Scored<'a> {
    published_bounds: bool,
    interval_method: &'a str,
    level: f64,
    se_kind: &'a str,
    dependence: &'a str,
    functional: &'a str,
    /// Bootstrap replicates that fitted, when the interval is a resampling one.
    replicates: Option<u32>,
    /// Posterior draws behind the interval, when it is drawn.
    draws: Option<u32>,
    /// The posterior a drawn interval comes from, when the runtime key names another.
    posterior: Option<&'a str>,
}

/// The construction the runtime keys the result under, on the design axes, with the interval
/// fields set to the interval scored.
fn reported_as(prepared: &PreparedStudy, result: &StudyResult, scored: &Scored<'_>) -> Reported {
    let contract = prepared.contract_for_result(result).expect("execution contract");
    let reported = constructions(&contract, result);
    let (base, scope, _) =
        reported.first().cloned().expect("the runtime reports a calibration basis");
    let posterior = scored.posterior.map_or(base.posterior.clone(), Into::into);
    let construction = Construction {
        structure: "design".into(),
        posterior,
        interval_method: scored.interval_method.into(),
        se_kind: scored.se_kind.into(),
        dependence: scored.dependence.into(),
        functional: scored.functional.into(),
        reported_level: scored.level,
        unit: None,
        ..base
    };
    let scope =
        ScopeFacts { replicates_ok: scored.replicates, posterior_draws: scored.draws, ..scope };
    keep_exact_publisher(
        &reported,
        (construction, scope, "not_applicable"),
        scored.published_bounds,
    )
}
// ------------------------------------------------------------------ bounds

// ------------------------------------------------------------- association

const TABLE_ROWS: usize = 200;

const REPLICATES: u32 = 399;

const DRAWS: usize = 400;

/// Which interval of the slope term a design scores.
#[derive(Clone, Copy)]
enum Source {
    /// `estimate +- z * standard_error`, at the level the facade reports.
    StandardError,
    /// The resampling spread the estimator publishes.
    Spread,
    /// The equal-tailed posterior interval.
    Posterior,
}
// ---------------------------------------------- association: other analyses

const STRATUM_SHARE: f64 = 0.4;

const LOGISTIC_SLOPE: f64 = 1.0;

const CORRELATION: f64 = 0.5;

/// Rows with a 0/1 group `g` (share 0.4 in group 1) and `y = 1 + 2 g + (1 + g) e`,
/// `e ~ N(0, 1)`: the mean of `y` in group 1 is 3.
fn two_group_known_mean(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut next = uniform(seed, 0x1B11);
    let mut draw_e = gaussian(stream_seed(seed, 7));
    let g: Vec<f64> = (0..n).map(|_| f64::from(next() < STRATUM_SHARE)).collect();
    let y = g.iter().map(|g| 1.0 + 2.0 * g + (1.0 + g) * draw_e()).collect();
    (g, y)
}

/// Rows `x ~ N(0, 1)` and a 0/1 outcome with log odds `-0.5 + x`: the model is the law, so
/// the population slope is 1.
fn logistic_line_known_slope(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut draw_x = gaussian(stream_seed(seed, 8));
    let mut next = uniform(seed, 0x1B13);
    let x: Vec<f64> = (0..n).map(|_| draw_x()).collect();
    let y = x
        .iter()
        .map(|x| f64::from(next() < 1.0 / (1.0 + (0.5 - LOGISTIC_SLOPE * x).exp())))
        .collect();
    (x, y)
}

/// Distance correlation of a bivariate normal law of correlation `rho` (Szekely, Rizzo and
/// Bakirov 2007, theorem 7): the root of
/// `(rho asin rho + sqrt(1 - rho^2) - rho asin(rho / 2) - sqrt(4 - rho^2) + 1) / (1 + pi / 3 - sqrt 3)`.
fn bivariate_normal_distance_correlation(rho: f64) -> f64 {
    let numerator = rho * rho.asin() + (1.0 - rho * rho).sqrt()
        - rho * (rho / 2.0).asin()
        - (4.0 - rho * rho).sqrt()
        + 1.0;
    (numerator / (1.0 + std::f64::consts::PI / 3.0 - 3.0_f64.sqrt())).sqrt()
}

/// One analysis of the selection rule and the term of it a design scores.
#[derive(Clone, Copy)]
struct Analysis {
    temporal: bool,
    bayesian: bool,
    replicates: u32,
    /// Predictor and outcome columns of `n` rows.
    sample: fn(usize, u64) -> (Vec<f64>, Vec<f64>),
    requested: AssociationFunctional,
    scale: AssociationOutcome,
    /// The analysis the selection rule must pick.
    picked: &'static str,
    /// Index of the scored term among `terms` published ones.
    term: usize,
    terms: usize,
    source: Source,
    interval: &'static str,
    dependence: &'static str,
    functional: &'static str,
}

/// The interval one simulated study publishes for the scored term, with its construction;
/// `None` when the route refuses the sample or the term states no such interval.
fn analysis_interval(n: usize, seed: u64, design: Analysis) -> Option<([f64; 2], Reported)> {
    let ctx = ExecutionContext::for_tests(seed);
    let (x, y) = (design.sample)(n, seed);
    let columns = [("x", x.as_slice()), ("y", y.as_slice())];
    let query = AssociationQuery::new(v(1), [v(0)])
        .with_functional(design.requested)
        .with_outcome_scale(design.scale);
    let configure = |builder: StudyBuilder| {
        let builder = builder.query(CausalQuery::Association(query)).refute(RefuteSuite::None);
        let builder = if design.bayesian {
            builder.inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(DRAWS)))
        } else if design.replicates > 0 {
            builder.bootstrap_replicates(design.replicates)
        } else {
            builder
        };
        let builder = if design.temporal && !design.bayesian && design.replicates > 0 {
            builder.sampling_design(DeclaredSamplingDesign::DependentTimeSeries)
        } else {
            builder
        };
        builder.build().expect("the association study is valid")
    };
    let (prepared, result) = if design.temporal {
        let data = TimeSeriesData::from_f64_columns(columns, 1_000_000_000)
            .expect("the simulated series is finite and aligned");
        let prepared = configure(Study::series(data.clone()))
            .prepare(&ctx)
            .expect("the association study prepares");
        let result = prepared.estimate_series(&data, &ctx).ok()?;
        (prepared, result)
    } else {
        let data = TabularData::from_f64_columns(columns)
            .expect("the simulated rows are finite and aligned");
        let prepared = configure(Study::tabular(data.clone()))
            .prepare(&ctx)
            .expect("the association study prepares");
        let result = prepared.estimate(&data, &ctx).ok()?;
        (prepared, result)
    };
    let payload = result.association()?;
    assert_eq!(payload.estimate.selection.analysis.as_str(), design.picked);
    assert_eq!(payload.estimate.terms.len(), design.terms, "the published terms");
    let term = &payload.estimate.terms[design.term];
    let band = match design.source {
        Source::StandardError => normal_interval(term.estimate, term.standard_error, Z95),
        Source::Spread => term.spread,
        Source::Posterior => term.posterior.map(|summary| (summary.lower, summary.upper)),
    }?;
    let reported = reported_as(
        &prepared,
        &result,
        &Scored {
            published_bounds: !matches!(design.source, Source::StandardError),
            interval_method: design.interval,
            level: REPORTED_LEVEL,
            se_kind: match design.source {
                Source::Posterior => "",
                _ => term.standard_error_method.unwrap_or(""),
            },
            dependence: design.dependence,
            functional: design.functional,
            replicates: payload.estimate.resampling.map(|record| record.replicates_ok),
            draws: payload
                .estimate
                .posterior
                .filter(|record| record.draws > 0)
                .and_then(|record| u32::try_from(record.draws).ok()),
            // No conjugate form: Dirichlet weights on rows, or on blocks of a series.
            posterior: design.bayesian.then_some(if design.temporal {
                "bayesian_bootstrap.contiguous_block_weights"
            } else {
                "bayesian_bootstrap.row_weights"
            }),
        },
    );
    Some(([band.0, band.1], reported))
}

/// The mean of the second of two strata on a table, by its analytic error.
const STRATUM: Analysis = Analysis {
    temporal: false,
    bayesian: false,
    replicates: 0,
    sample: two_group_known_mean,
    requested: AssociationFunctional::Conditional,
    scale: AssociationOutcome::Continuous,
    picked: "stratified_mean",
    term: 1,
    terms: 2,
    source: Source::StandardError,
    interval: "analytic_se",
    dependence: "iid",
    functional: "stratum_mean",
};

/// The slope of a logistic regression on a table, by its analytic error.
const LOGISTIC: Analysis = Analysis {
    sample: logistic_line_known_slope,
    requested: AssociationFunctional::Coefficients,
    scale: AssociationOutcome::Binary,
    picked: "logistic_regression",
    functional: "logistic_regression_slope",
    ..STRATUM
};

#[test]
fn the_distance_correlation_of_the_normal_law_matches_its_closed_form() {
    // Independence gives 0 and a perfect line 1; at correlation 0.5 the value is 0.4541...
    assert!(bivariate_normal_distance_correlation(0.0).abs() < 1e-12);
    assert!((bivariate_normal_distance_correlation(1.0) - 1.0).abs() < 1e-12);
    let value = bivariate_normal_distance_correlation(CORRELATION);
    assert!((value - 0.454_126_504_440_247_7).abs() < 1e-12, "{value}");
}

#[test]
fn descriptive_logistic_bounds_do_not_borrow_the_linear_slope_owner() {
    for design in [
        Analysis {
            replicates: REPLICATES,
            source: Source::Spread,
            interval: "studentized_spread",
            ..LOGISTIC
        },
        Analysis {
            bayesian: true,
            source: Source::Posterior,
            interval: "posterior_equal_tailed",
            ..LOGISTIC
        },
    ] {
        let ([lower, upper], (scored, _, _)) = analysis_interval(TABLE_ROWS, 325_000, design)
            .expect("the descriptive logistic output");
        assert!(lower.is_finite() && upper.is_finite() && lower < upper);
        assert_eq!(scored.interval_method, design.interval);
        assert_eq!(scored.unit, None);
    }
}

