//! Source-declared repeated-sampling coverage of the graphless association slope intervals and
//! the binary-instrument identified-set intervals.
//!
//! Each test runs the public facade on a simulated dataset with a known truth and scores the
//! 95% interval the route publishes:
//!
//! * association on independent rows: the leverage-adjusted sandwich normal-reference interval,
//!   the studentized row-bootstrap spread and the conjugate Normal-Inverse-Gamma posterior
//!   interval of the slope, against the population slope of a line;
//! * association on one regular series with autoregressive predictor and errors: the
//!   Newey-West normal-reference interval, the fixed-b circular-block bootstrap spread and the
//!   block Bayesian bootstrap posterior interval, against the population slope;
//! * binary-instrument bounds: the Imbens-Manski row-bootstrap interval and the Bayesian
//!   bootstrap endpoint posterior quantiles, against the true sharp lower bound of the average
//!   effect of a response-type mixture, whose observed law is known exactly. The claim is
//!   one-sided at each endpoint, so the record is one-sided at the lower edge.
//!
//! The runtime reports no interval method for either query, so the fields of a record's
//! construction it does report are read from its own calibration key and the interval method,
//! standard-error kind, dependence and functional are set from what the result states. A
//! replicate counts only when its result states the graphless support row; a refusal or a
//! withheld interval is a skip, never a free pass.
//!
//! The designs are `#[ignore]`d measurement designs, run by `assurance/measurement.sh`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]
#![allow(
    clippy::cast_precision_loss,
    reason = "row indices and counts convert exactly at these sizes"
)]

mod common;

use antecedent::analysis::StudyBuilder;
use antecedent::{
    AssociationFunctional, AssociationQuery, BayesianConfig, CausalQuery, InferenceMode,
    IvBoundsQuery, PreparedStudy, RefuteSuite, Study, StudyResult,
};
use antecedent_core::{DeclaredSamplingDesign, ExecutionContext, VariableId};
use antecedent_data::{TabularData, TimeSeriesData};
use common::measurement::{
    Construction, CoverageSide, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, Z95,
    ar1_noise, gaussian, grid_n, grid_seed, map_replicates, n_sim, normal_interval, stream_seed,
    uniform,
};
use common::measurement_bind::{bind_reported, constructions, keep_exact_publisher};

/// One replicate's construction, scope facts and validation mode as the bind helpers take them.
type Reported = (Construction, ScopeFacts, &'static str);

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

/// What a design states about the interval it scores.
struct Scored<'a> {
    published_bounds: bool,
    interval_method: &'a str,
    se_kind: &'a str,
    dependence: &'a str,
    functional: &'a str,
    replicates: Option<u32>,
    draws: Option<u32>,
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
        reported_level: REPORTED_LEVEL,
        unit: None,
        ..base
    };
    let scope =
        ScopeFacts { replicates_ok: scored.replicates, posterior_draws: scored.draws, ..scope };
    // These graphless results identify the actual output through the executed
    // unit rather than the generic calibration contract. Match that unit's
    // complete route to the exact returned interval, or to the explicitly
    // declared normal-reference interval of its returned standard error.
    let route = match (
        construction.query.as_str(),
        construction.modality.as_str(),
        scored.interval_method,
        scored.se_kind,
    ) {
        ("Association", "tabular", "analytic_se", "sandwich_leverage_student") => Some(
            "association:cross_section_linear_slope:sandwich_leverage_student:slope_standard_error_95_normal_reference_interval",
        ),
        ("Association", "tabular", "studentized_spread", "bootstrap_row") => {
            Some("association:cross_section_linear_slope:bootstrap_row:slope_95_studentized_spread")
        }
        ("Association", "tabular", "posterior_equal_tailed", "") => Some(
            "association:cross_section_linear_slope:conjugate_normal_inverse_gamma:slope_95_posterior_equal_tailed_interval",
        ),
        ("Association", "series", "analytic_se", "sandwich_newey_west") => Some(
            "association:series_linear_slope:sandwich_newey_west:slope_standard_error_95_normal_reference_interval",
        ),
        ("Association", "series", "fixed_b_percentile_spread", "bootstrap_circular_block") => Some(
            "association:series_linear_slope:bootstrap_circular_block:slope_95_fixed_b_percentile_spread",
        ),
        ("Association", "series", "posterior_equal_tailed", "") => Some(
            "association:series_linear_slope:bayesian_bootstrap:slope_95_posterior_equal_tailed_interval",
        ),
        ("IvBounds", "tabular", "imbens_manski_row_bootstrap", "") => Some(
            "iv_bounds:binary_instrument:imbens_manski_row_bootstrap:identified_set_endpoints_95_imbens_manski_interval",
        ),
        ("IvBounds", "tabular", "posterior_endpoint_quantiles", "") => Some(
            "iv_bounds:binary_instrument:posterior_endpoint_quantiles:identified_set_endpoints_95_posterior_quantiles",
        ),
        _ => None,
    };
    let publisher = common::measurement_bind::graphless_publisher(result);
    if route.is_some_and(|route| {
        publisher.as_deref() == Some(format!("graphless\t{route}").as_str())
            && (scored.published_bounds
                || route.ends_with("slope_standard_error_95_normal_reference_interval"))
    }) {
        return (Construction { unit: publisher, ..construction }, scope, "not_applicable");
    }
    keep_exact_publisher(
        &reported,
        (construction, scope, "not_applicable"),
        scored.published_bounds,
    )
}

// ------------------------------------------------------------------ association

const TABLE_ROWS: usize = 200;
const SERIES_ROWS: usize = 200;
const REPLICATES: u32 = 399;
const DRAWS: usize = 400;
const SLOPE: f64 = 2.0;
const SERIES_SLOPE: f64 = 0.5;
const SERIES_PERSISTENCE: f64 = 0.5;
const ASSOCIATION_FUNCTIONAL: &str = "linear_regression_slope";

/// Rows `y = 1 + 2 x + e`, `x ~ N(0, 1)`, with error standard deviation `0.5 + 0.5 |x|`.
fn heteroskedastic_line(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut draw_x = gaussian(stream_seed(seed, 3));
    let mut draw_e = gaussian(stream_seed(seed, 4));
    let x: Vec<f64> = (0..n).map(|_| draw_x()).collect();
    let y = x.iter().map(|x| 1.0 + SLOPE * x + (0.5 + 0.5 * x.abs()) * draw_e()).collect();
    (x, y)
}

/// Rows `y = 1 + 2 x + e`, `x ~ N(0, 1)`, `e ~ N(0, 1)`.
fn homoskedastic_line(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut draw_x = gaussian(stream_seed(seed, 5));
    let mut draw_e = gaussian(stream_seed(seed, 6));
    let x: Vec<f64> = (0..n).map(|_| draw_x()).collect();
    let y = x.iter().map(|x| 1.0 + SLOPE * x + draw_e()).collect();
    (x, y)
}

/// A series `y_t = 1 + 0.5 x_t + u_t` with the predictor and the error independent stationary
/// AR(1) processes of persistence 0.5.
fn autoregressive_line(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let x = ar1_noise(n, SERIES_PERSISTENCE, 1.0, stream_seed(seed, 1));
    let u = ar1_noise(n, SERIES_PERSISTENCE, 1.0, stream_seed(seed, 2));
    let y = x.iter().zip(&u).map(|(x, u)| 1.0 + SERIES_SLOPE * x + u).collect();
    (x, y)
}

/// Which interval of the slope term a design scores.
#[derive(Clone, Copy)]
enum Source {
    /// `estimate +- z * standard_error`.
    StandardError,
    /// The resampling spread the estimator publishes.
    Spread,
    /// The equal-tailed posterior interval.
    Posterior,
}

#[derive(Clone, Copy)]
struct Design {
    temporal: bool,
    bayesian: bool,
    homoskedastic: bool,
    replicates: u32,
    source: Source,
    interval: &'static str,
    dependence: &'static str,
}

fn association_study(builder: StudyBuilder, design: Design) -> Study {
    let query =
        AssociationQuery::new(v(1), [v(0)]).with_functional(AssociationFunctional::Coefficients);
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
}

/// The interval one simulated study publishes for the slope, with its construction; `None` when
/// the result states none or does not state its support row.
fn association_interval(n: usize, seed: u64, design: Design) -> Option<([f64; 2], Reported)> {
    let ctx = ExecutionContext::for_tests(seed);
    let (prepared, result) = if design.temporal {
        let (x, y) = autoregressive_line(n, seed);
        let data = TimeSeriesData::from_f64_columns(
            [("x", x.as_slice()), ("y", y.as_slice())],
            1_000_000_000,
        )
        .expect("the simulated series is finite and aligned");
        let prepared = association_study(Study::series(data.clone()), design)
            .prepare(&ctx)
            .expect("the association study prepares");
        let result = prepared.estimate_series(&data, &ctx).ok()?;
        (prepared, result)
    } else {
        let (x, y) = if design.homoskedastic {
            homoskedastic_line(n, seed)
        } else {
            heteroskedastic_line(n, seed)
        };
        let data = TabularData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())])
            .expect("the simulated rows are finite and aligned");
        let prepared = association_study(Study::tabular(data.clone()), design)
            .prepare(&ctx)
            .expect("the association study prepares");
        let result = prepared.estimate(&data, &ctx).ok()?;
        (prepared, result)
    };
    let payload = result.association().filter(|_| result.states_section_row())?;
    assert_eq!(payload.estimate.terms.len(), 2, "an intercept and one slope");
    let term = &payload.estimate.terms[1];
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
            // A posterior interval has no standard-error construction of its own.
            se_kind: match design.source {
                Source::Posterior => "",
                _ => term.standard_error_method.unwrap_or(""),
            },
            dependence: design.dependence,
            functional: ASSOCIATION_FUNCTIONAL,
            replicates: payload.estimate.resampling.map(|record| record.replicates_ok),
            draws: payload
                .estimate
                .posterior
                .filter(|record| record.draws > 0)
                .and_then(|record| u32::try_from(record.draws).ok()),
            // The series posterior is the block Bayesian bootstrap, not the conjugate model.
            posterior: (design.bayesian && design.temporal)
                .then_some("bayesian_bootstrap.contiguous_block_weights"),
        },
    );
    Some(([band.0, band.1], reported))
}

fn measure_association(
    test: &'static str,
    dgp: &'static str,
    design: Design,
    base_rows: usize,
    truth: f64,
    seed_base: u64,
) {
    let n = grid_n(base_rows);
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp, interval: design.interval },
        REPORTED_LEVEL,
    );
    let runs =
        map_replicates(n_sim(), |rep| association_interval(n, grid_seed(seed_base + rep), design));
    for run in runs {
        let Some((band, reported)) = run else {
            tally.skip();
            continue;
        };
        bind_reported(&mut tally, &[reported]);
        tally.record(Some((band[0], band[1])), truth);
    }
    tally.assert();
}

const STATIC: Design = Design {
    temporal: false,
    bayesian: false,
    homoskedastic: false,
    replicates: 0,
    source: Source::StandardError,
    interval: "analytic_se",
    dependence: "iid",
};

const TEMPORAL: Design = Design { temporal: true, dependence: "serial_hac", ..STATIC };

/// The leverage-adjusted sandwich normal-reference interval of rows with heteroskedastic errors.
#[doc = "antecedent-measurement-group 2444 grid"]
#[doc = "antecedent-measurement-assay graphless:association:cross_section_linear_slope:sandwich_leverage_student:slope_standard_error_95_normal_reference_interval ~linear_regression_slope cov.association.randomized_trial.frequentist.analytic_se.l95.cross_section_sandwich_leverage_student_interval_covers_the_slope.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn cross_section_sandwich_leverage_student_interval_covers_the_slope() {
    measure_association(
        "cross_section_sandwich_leverage_student_interval_covers_the_slope",
        "heteroskedastic_line",
        STATIC,
        TABLE_ROWS,
        SLOPE,
        411_000,
    );
}

/// The studentized row-bootstrap spread of rows with heteroskedastic errors.
#[doc = "antecedent-measurement-group 2445 grid"]
#[doc = "antecedent-measurement-assay graphless:association:cross_section_linear_slope:bootstrap_row:slope_95_studentized_spread ~linear_regression_slope cov.association.randomized_trial.frequentist.studentized_spread.l95.cross_section_row_bootstrap_studentized_spread_covers_the_slope.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn cross_section_row_bootstrap_studentized_spread_covers_the_slope() {
    measure_association(
        "cross_section_row_bootstrap_studentized_spread_covers_the_slope",
        "heteroskedastic_line",
        Design {
            replicates: REPLICATES,
            source: Source::Spread,
            interval: "studentized_spread",
            ..STATIC
        },
        TABLE_ROWS,
        SLOPE,
        412_000,
    );
}

/// The conjugate Normal-Inverse-Gamma posterior interval of homoskedastic Gaussian rows.
#[doc = "antecedent-measurement-group 2446 grid"]
#[doc = "antecedent-measurement-assay graphless:association:cross_section_linear_slope:conjugate_normal_inverse_gamma:slope_95_posterior_equal_tailed_interval ~linear_regression_slope cov.association.randomized_trial.bayesian.posterior_equal_tailed.l95.cross_section_conjugate_posterior_interval_covers_the_slope.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn cross_section_conjugate_posterior_interval_covers_the_slope() {
    measure_association(
        "cross_section_conjugate_posterior_interval_covers_the_slope",
        "homoskedastic_line",
        Design {
            bayesian: true,
            homoskedastic: true,
            source: Source::Posterior,
            interval: "posterior_equal_tailed",
            ..STATIC
        },
        TABLE_ROWS,
        SLOPE,
        413_000,
    );
}

/// The Newey-West normal-reference interval of a series with autoregressive predictor and errors.
#[doc = "antecedent-measurement-group 2447 grid"]
#[doc = "antecedent-measurement-assay graphless:association:series_linear_slope:sandwich_newey_west:slope_standard_error_95_normal_reference_interval ~linear_regression_slope cov.association.randomized_trial.frequentist.analytic_se.l95.series_newey_west_interval_covers_the_slope.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn series_newey_west_interval_covers_the_slope() {
    measure_association(
        "series_newey_west_interval_covers_the_slope",
        "autoregressive_line",
        TEMPORAL,
        SERIES_ROWS,
        SERIES_SLOPE,
        414_000,
    );
}

/// The fixed-b circular-block bootstrap spread of the same series.
#[doc = "antecedent-measurement-group 2448 grid"]
#[doc = "antecedent-measurement-assay graphless:association:series_linear_slope:bootstrap_circular_block:slope_95_fixed_b_percentile_spread ~linear_regression_slope cov.association.randomized_trial.frequentist.fixed_b_percentile_spread.l95.series_circular_block_fixed_b_spread_covers_the_slope.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn series_circular_block_fixed_b_spread_covers_the_slope() {
    measure_association(
        "series_circular_block_fixed_b_spread_covers_the_slope",
        "autoregressive_line",
        Design {
            replicates: REPLICATES,
            source: Source::Spread,
            interval: "fixed_b_percentile_spread",
            dependence: "circular_block:row_block",
            ..TEMPORAL
        },
        SERIES_ROWS,
        SERIES_SLOPE,
        415_000,
    );
}

/// The block Bayesian bootstrap posterior interval of the same series.
#[doc = "antecedent-measurement-group 2449 grid"]
#[doc = "antecedent-measurement-assay graphless:association:series_linear_slope:bayesian_bootstrap:slope_95_posterior_equal_tailed_interval ~linear_regression_slope cov.association.randomized_trial.bayesian.posterior_equal_tailed.l95.series_block_bayesian_bootstrap_interval_covers_the_slope.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn series_block_bayesian_bootstrap_interval_covers_the_slope() {
    measure_association(
        "series_block_bayesian_bootstrap_interval_covers_the_slope",
        "autoregressive_line",
        Design {
            bayesian: true,
            source: Source::Posterior,
            interval: "posterior_equal_tailed",
            dependence: "contiguous_block:row_block",
            ..TEMPORAL
        },
        SERIES_ROWS,
        SERIES_SLOPE,
        416_000,
    );
}

// ------------------------------------------------------------------ bounds

const IV_ROWS: usize = 1000;
const IV_REPLICATES: u32 = 399;
const IV_DRAWS: usize = 400;
const IV_FUNCTIONAL: &str = "ate_identified_set";
const IV_FREQUENTIST_INTERVAL: &str = "imbens_manski_row_bootstrap";
const IV_BAYESIAN_INTERVAL: &str = "posterior_endpoint_quantiles";

/// Population shares of the always-takers, never-takers and compliers.
const TYPE_SHARE: [f64; 3] = [0.2, 0.3, 0.5];
/// `P(Y(1) = 1)` within each type.
const OUTCOME_UNDER_TREATMENT: [f64; 3] = [0.7, 0.4, 0.8];
/// `P(Y(0) = 1)` within each type.
const OUTCOME_UNDER_CONTROL: [f64; 3] = [0.5, 0.3, 0.4];

/// Treatment taken by a type (0 always, 1 never, 2 complier) under instrument value `z`.
fn treatment_of(kind: usize, z: usize) -> usize {
    match kind {
        0 => 1,
        1 => 0,
        _ => z,
    }
}

/// The exact observed law `P(Y=y, D=d | Z=z)` of the mixture; cells within an arm are ordered
/// `(0,0), (1,0), (0,1), (1,1)` as `(y, d)`.
fn mixture_population_law() -> [[f64; 4]; 2] {
    let mut cells = [[0.0; 4]; 2];
    for z in 0..2 {
        for kind in 0..3 {
            let d = treatment_of(kind, z);
            let p1 =
                if d == 1 { OUTCOME_UNDER_TREATMENT[kind] } else { OUTCOME_UNDER_CONTROL[kind] };
            cells[z][1 + 2 * d] += TYPE_SHARE[kind] * p1;
            cells[z][2 * d] += TYPE_SHARE[kind] * (1.0 - p1);
        }
    }
    cells
}

/// Lower Balke-Pearl bound of `E[Y(1) - Y(0)]` from the observed law, in closed form.
fn balke_pearl_lower(cells: &[[f64; 4]; 2]) -> f64 {
    let p = |y: usize, d: usize, z: usize| cells[z][y + 2 * d];
    [
        p(1, 1, 1) + p(0, 0, 0) - 1.0,
        p(1, 1, 0) + p(0, 0, 1) - 1.0,
        p(1, 1, 0) - p(1, 1, 1) - p(1, 0, 1) - p(0, 1, 0) - p(1, 0, 0),
        p(1, 1, 1) - p(1, 1, 0) - p(1, 0, 0) - p(0, 1, 1) - p(1, 0, 1),
        -p(0, 1, 1) - p(1, 0, 1),
        -p(0, 1, 0) - p(1, 0, 0),
        p(0, 0, 1) - p(0, 1, 1) - p(1, 0, 1) - p(0, 1, 0) - p(0, 0, 0),
        p(0, 0, 0) - p(0, 1, 0) - p(1, 0, 0) - p(0, 1, 1) - p(0, 0, 1),
    ]
    .into_iter()
    .fold(f64::NEG_INFINITY, f64::max)
}

/// Upper Balke-Pearl bound: relabelling the outcome `y -> 1 - y` negates the average effect, so
/// the upper bound is the negated lower bound of the relabelled law.
fn balke_pearl_upper(cells: &[[f64; 4]; 2]) -> f64 {
    let flip = |row: &[f64; 4]| [row[1], row[0], row[3], row[2]];
    -balke_pearl_lower(&[flip(&cells[0]), flip(&cells[1])])
}

/// Instrument, treatment and outcome columns of `n` units drawn from the mixture.
fn mixture_sample(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut next = uniform(seed, 0x1B01);
    let (mut z, mut d, mut y) =
        (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    for _ in 0..n {
        let instrument = usize::from(next() >= 0.5);
        let draw = next();
        let kind = if draw < TYPE_SHARE[0] {
            0
        } else if draw < TYPE_SHARE[0] + TYPE_SHARE[1] {
            1
        } else {
            2
        };
        let treated = treatment_of(kind, instrument);
        let p1 =
            if treated == 1 { OUTCOME_UNDER_TREATMENT[kind] } else { OUTCOME_UNDER_CONTROL[kind] };
        z.push(instrument as f64);
        d.push(treated as f64);
        y.push(f64::from(next() < p1));
    }
    (z, d, y)
}

/// The interval one simulated study publishes for the identified set, with its construction;
/// `None` when the route refuses the sample's law, publishes no interval, or does not state its
/// support row.
fn iv_interval(n: usize, seed: u64, bayesian: bool) -> Option<([f64; 2], Reported)> {
    let (z, d, y) = mixture_sample(n, seed);
    let data = TabularData::from_f64_columns([
        ("y", y.as_slice()),
        ("d", d.as_slice()),
        ("z", z.as_slice()),
    ])
    .expect("the simulated columns are finite and aligned");
    let query = CausalQuery::IvBounds(IvBoundsQuery::new(v(0), v(1), v(2)));
    let builder = Study::tabular(data.clone()).query(query).refute(RefuteSuite::None);
    let builder = if bayesian {
        builder.inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(IV_DRAWS)))
    } else {
        builder.bootstrap_replicates(IV_REPLICATES)
    };
    let study = builder.build().expect("the bounds study is valid");
    let ctx = ExecutionContext::for_tests(seed);
    let prepared = study.prepare(&ctx).expect("the bounds study prepares");
    let result = prepared.estimate(&data, &ctx).ok()?;
    let interval = result.iv_bounds().filter(|_| result.states_section_row())?.interval?;
    let wanted = if bayesian { IV_BAYESIAN_INTERVAL } else { IV_FREQUENTIST_INTERVAL };
    assert_eq!(interval.method.as_str(), wanted, "the route formed another interval");
    assert!((interval.level - REPORTED_LEVEL).abs() < 1e-12, "the route reports another level");
    let resamples = u32::try_from(interval.replicates).ok();
    let reported = reported_as(
        &prepared,
        &result,
        &Scored {
            published_bounds: true,
            interval_method: wanted,
            se_kind: "",
            dependence: "iid",
            functional: IV_FUNCTIONAL,
            replicates: if bayesian { None } else { resamples },
            draws: if bayesian { resamples } else { None },
            posterior: bayesian.then_some("bayesian_bootstrap.row_weights"),
        },
    );
    Some(([interval.lower, interval.upper], reported))
}

#[allow(
    clippy::match_wildcard_for_single_variants,
    reason = "Unexpected identification variants must report the full observed verdict."
)]
fn measure_iv(test: &'static str, bayesian: bool, side: CoverageSide, seed_base: u64) {
    let n = grid_n(IV_ROWS);
    let law = mixture_population_law();
    let (truth, what) = match &side {
        CoverageSide::Lower => {
            (balke_pearl_lower(&law), "true sharp lower bound of the average effect")
        }
        _ => (balke_pearl_upper(&law), "true sharp upper bound of the average effect"),
    };
    let interval = if bayesian { IV_BAYESIAN_INTERVAL } else { IV_FREQUENTIST_INTERVAL };
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "response_type_mixture_population_law", interval },
        REPORTED_LEVEL,
    );
    let runs = map_replicates(n_sim(), |rep| iv_interval(n, grid_seed(seed_base + rep), bayesian));
    for run in runs {
        let Some((band, reported)) = run else {
            tally.skip();
            continue;
        };
        bind_reported(&mut tally, &[reported]);
        tally.record(Some((band[0], band[1])), truth);
    }
    tally.assert_one_sided(side, what);
}

/// The Imbens-Manski row-bootstrap interval against the true sharp lower bound.
#[doc = "antecedent-measurement-group 2450 grid"]
#[doc = "antecedent-measurement-assay graphless:iv_bounds:binary_instrument:imbens_manski_row_bootstrap:identified_set_endpoints_95_imbens_manski_interval ~ate_identified_set cov.iv_bounds.randomized_trial.frequentist.imbens_manski_row_bootstrap.l95.binary_instrument_imbens_manski_interval_covers_the_sharp_lower_bound.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn binary_instrument_imbens_manski_interval_covers_the_sharp_lower_bound() {
    measure_iv(
        "binary_instrument_imbens_manski_interval_covers_the_sharp_lower_bound",
        false,
        CoverageSide::Lower,
        421_000,
    );
}

/// The Bayesian bootstrap endpoint posterior quantiles against the true sharp lower bound.
#[doc = "antecedent-measurement-group 2451 grid"]
#[doc = "antecedent-measurement-assay graphless:iv_bounds:binary_instrument:posterior_endpoint_quantiles:identified_set_endpoints_95_posterior_quantiles ~ate_identified_set cov.iv_bounds.randomized_trial.bayesian.posterior_endpoint_quantiles.l95.binary_instrument_posterior_endpoint_quantiles_cover_the_sharp_lower_bound.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn binary_instrument_posterior_endpoint_quantiles_cover_the_sharp_lower_bound() {
    measure_iv(
        "binary_instrument_posterior_endpoint_quantiles_cover_the_sharp_lower_bound",
        true,
        CoverageSide::Lower,
        422_000,
    );
}

/// The Imbens-Manski row-bootstrap interval against the true sharp upper bound.
#[doc = "antecedent-measurement-group 2456 grid"]
#[doc = "antecedent-measurement-assay graphless:iv_bounds:binary_instrument:imbens_manski_row_bootstrap:identified_set_endpoints_95_imbens_manski_interval ~ate_identified_set cov.iv_bounds.randomized_trial.frequentist.imbens_manski_row_bootstrap.l95.binary_instrument_imbens_manski_interval_covers_the_sharp_upper_bound.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn binary_instrument_imbens_manski_interval_covers_the_sharp_upper_bound() {
    measure_iv(
        "binary_instrument_imbens_manski_interval_covers_the_sharp_upper_bound",
        false,
        CoverageSide::Upper,
        423_000,
    );
}

/// The Bayesian bootstrap endpoint posterior quantiles against the true sharp upper bound.
#[doc = "antecedent-measurement-group 2457 grid"]
#[doc = "antecedent-measurement-assay graphless:iv_bounds:binary_instrument:posterior_endpoint_quantiles:identified_set_endpoints_95_posterior_quantiles ~ate_identified_set cov.iv_bounds.randomized_trial.bayesian.posterior_endpoint_quantiles.l95.binary_instrument_posterior_endpoint_quantiles_cover_the_sharp_upper_bound.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn binary_instrument_posterior_endpoint_quantiles_cover_the_sharp_upper_bound() {
    measure_iv(
        "binary_instrument_posterior_endpoint_quantiles_cover_the_sharp_upper_bound",
        true,
        CoverageSide::Upper,
        424_000,
    );
}
