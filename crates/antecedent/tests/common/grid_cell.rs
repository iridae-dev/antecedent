//! Coverage of each reported matrix coordinate under its exact Rust publisher.
//!
//! Validation, accepted structures and other graph routes can share a synthetic law
//! and a test selector. Each coordinate still runs and scores its own complete
//! replicate sequence. Only an interval reported at the scored level can own that
//! tally and emit its record. A level re-formed from the published interval (the gate
//! reading at 0.90 of a 0.95 publication) is still gated as a check of the construction
//! rule, but records nothing: no unit publishes it.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    dead_code,
    reason = "each integration test binary includes this module and uses a subset of it"
)]

use std::cell::RefCell;

use antecedent::{CausalError, PreparedStudy, Study, StudyResult};
use antecedent_core::ExecutionContext;

use crate::common::measurement::{
    Construction, CoverageTally, GRID_POINTS, RecordKey, ScopeFacts, map_replicates, n_sim,
};
use crate::common::measurement_bind::constructions;
use crate::common::reported::{GATE_LEVEL, REPORTED_LEVEL, ResponseCoordinate, gate_at};

/// `[reported level, gate level]` intervals of one scored target.
pub type IntervalPair = [Option<(f64, f64)>; 2];

/// One scored functional of an execution and the truth its interval must cover.
#[derive(Debug, Clone)]
pub struct Target {
    /// Distinguishes the targets of one execution (a dose, a horizon, a contrast);
    /// `None` for an execution with a single target.
    pub label: Option<String>,
    pub truth: f64,
    /// Independent product identities when the interval match key names a design.
    pub products: Option<(&'static str, &'static str)>,
}

impl Target {
    #[must_use]
    pub const fn new(truth: f64) -> Self {
        Self { label: None, truth, products: None }
    }

    #[must_use]
    pub fn scalar(truth: f64) -> Vec<Self> {
        vec![Self::new(truth)]
    }

    #[must_use]
    pub fn labelled(label: impl Into<String>, truth: f64) -> Self {
        Self { label: Some(label.into()), ..Self::new(truth) }
    }

    #[must_use]
    pub const fn with_products(mut self, interval: &'static str, accuracy: &'static str) -> Self {
        self.products = Some((interval, accuracy));
        self
    }
}

/// The coordinate a test measures.
#[derive(Debug, Clone, Copy)]
pub struct Cell {
    /// The test's own name: the record's identity.
    pub test: &'static str,
    /// The generator's name.
    pub dgp: &'static str,
    /// `IntervalMethod::as_str()` of the scored interval.
    pub interval: &'static str,
    /// The estimator the execution must report.
    pub estimator: &'static str,
    /// The number of independently scored execution variants.
    pub variants: usize,
}

type Reported = Vec<(Construction, ScopeFacts, &'static str)>;

/// The point-accuracy tolerance of one target, fixed before the study is run.
///
/// Rule: a replicate's published point `p` is accurate when
/// `|p - truth| <= max(relative * |truth|, 3 * unit_sd / sqrt(n))`, where `n` is the
/// replicate's row count (its grid sample size) and `unit_sd` is the design's large-sample
/// standard deviation of `sqrt(n) * (estimate - truth)` for a correct estimator, derived from
/// the synthetic law and stated where the tolerance is built. A correct estimator then
/// passes with probability about 0.997 at every grid point, well above the 0.95 success
/// rate the record gates, while an estimator returning zero (or another contrast) fails
/// whenever its error exceeds three design standard errors. `relative` (below 1, usually 0)
/// only loosens a target whose scale makes a relative statement the meaningful one; it
/// can never pass the zero estimator of a nonzero truth.
#[derive(Clone, Copy, Debug)]
pub struct PointTolerance {
    pub unit_sd: f64,
    pub relative: f64,
}

impl PointTolerance {
    /// Three design standard errors, from the design's `sqrt(n)`-scale standard deviation.
    #[must_use]
    pub const fn design_se(unit_sd: f64) -> Self {
        Self { unit_sd, relative: 0.0 }
    }

    /// The absolute error a replicate of `n` rows may make on `truth`.
    ///
    /// # Panics
    ///
    /// When the tolerance is not a finite positive design scale or `relative` is not in
    /// `[0, 1)`.
    #[must_use]
    pub fn at(&self, truth: f64, n: u64) -> f64 {
        assert!(self.unit_sd.is_finite() && self.unit_sd > 0.0, "a design standard deviation");
        assert!((0.0..1.0).contains(&self.relative), "a relative tolerance below one");
        #[allow(clippy::cast_precision_loss, reason = "row counts are far below 2^52")]
        let se = self.unit_sd / (n.max(1) as f64).sqrt();
        (self.relative * truth.abs()).max(3.0 * se)
    }
}

/// A scalar accuracy criterion fixed before the study is run.
#[derive(Clone, Copy)]
pub struct ScalarAccuracy {
    pub level: f64,
    pub tolerance: PointTolerance,
    pub criterion: &'static str,
    pub point: fn(&StudyResult) -> f64,
}

struct PointAccuracy<'a> {
    level: f64,
    tolerance: PointTolerance,
    criterion: &'static str,
    coordinates: &'a (dyn Fn(&StudyResult) -> Vec<ResponseCoordinate> + Sync),
}

fn reported(study: &Study, result: &StudyResult) -> Reported {
    let mut readings = constructions(&study.inspect().expect("inspect"), result);
    if let Some(inference) = result.interference_inference()
        && inference.interval.is_some()
        && matches!(
            inference.method,
            "cluster_total_neyman_welch" | "observational_known_exposure_cluster_t"
        )
        && let Some((mut construction, scope, validation)) = readings
            .iter()
            .find(|(construction, _, _)| construction.interval_method == "analytic_se")
            .cloned()
    {
        // The graph-conditioned effect summary describes a normal interval. The
        // graphless route returned a separate Student interval in the inference payload.
        construction.interval_method = "student_analytic".into();
        construction.se_kind = inference.method.into();
        construction.dependence = "cluster".into();
        construction.unit = result
            .unit()
            .filter(|unit| {
                unit.kind() == "graphless"
                    && inference.graphless_support_status
                        == Some(antecedent::support::CellStatus::Supported)
            })
            .map(|unit| format!("{}\t{}", unit.kind(), unit.record_id()));
        readings.push((construction, scope, validation));
    }
    readings
}

// Coordinates already recorded by the current test's label-numbering scope.
thread_local! {
    static VARIANT_OFFSET: RefCell<Option<usize>> = const { RefCell::new(None) };
}

/// Preserve the record numbering across coordinates sharing a test and synthetic law.
///
/// # Panics
///
/// When scopes nest, or when the scope does not measure any coordinates.
pub fn sharing_base(coordinates: impl FnOnce()) {
    let outer = VARIANT_OFFSET.with(|offset| offset.replace(Some(0)));
    assert!(outer.is_none(), "coverage coordinate scopes do not nest");
    coordinates();
    let variants = VARIANT_OFFSET.with(RefCell::take).expect("the coverage scope is open");
    assert!(variants > 0, "the coverage scope measures at least one coordinate");
}

// Prepared handle of the replicate this worker thread is measuring. Every variant of a replicate
// runs against it, so variants whose fits are handed identical inputs (the same rows, resolved
// structure, query and inference settings: the suites of one structure, and structures that
// resolve to the same one) fit their base estimate once. `None` outside a replicate.
thread_local! {
    static REPLICATE: RefCell<Option<SharedReplicate>> = const { RefCell::new(None) };
}

/// The handle a replicate's first variant prepared, or why none is shared.
enum SharedReplicate {
    /// No variant of the replicate has run yet.
    Open,
    /// The handle prepared from the first variant's study.
    Prepared(Box<PreparedStudy>),
    /// The first variant's study does not prepare; each variant runs on its own.
    Unprepared,
}

/// Run `body` as one replicate: the variants it runs through [`run_variant`] share one
/// prepared handle.
fn within_replicate<T>(body: impl FnOnce() -> T) -> T {
    struct Close;
    impl Drop for Close {
        fn drop(&mut self) {
            REPLICATE.with(|slot| slot.borrow_mut().take());
        }
    }
    REPLICATE.with(|slot| *slot.borrow_mut() = Some(SharedReplicate::Open));
    let _close = Close;
    body()
}

/// Share one prepared fit scope per replicate and return each variant's rows in seed order.
pub fn runs_by_variant<T: Send>(
    variants: usize,
    run: impl Fn(u64, usize) -> T + Sync,
) -> Vec<Vec<T>> {
    let rows = map_replicates(n_sim(), |rep| {
        within_replicate(|| (0..variants).map(|variant| run(rep, variant)).collect::<Vec<_>>())
    });
    let mut by_variant: Vec<_> = (0..variants).map(|_| Vec::with_capacity(rows.len())).collect();
    for row in rows {
        for (runs, value) in by_variant.iter_mut().zip(row) {
            runs.push(value);
        }
    }
    by_variant
}

/// Execute `study` as `study.run(ctx)` does. Inside a replicate of the grid driver, the study
/// runs against the replicate's prepared handle ([`PreparedStudy::run_sharing_base`]), so its
/// base fit is served when another variant of the replicate already fitted the same inputs;
/// the result is the result of `study.run(ctx)`.
///
/// # Errors
///
/// As [`Study::run`].
pub fn run_variant(study: &Study, ctx: &ExecutionContext) -> Result<StudyResult, CausalError> {
    REPLICATE.with(|slot| {
        if let Some(shared @ SharedReplicate::Open) = slot.borrow_mut().as_mut() {
            // Compile and identify only: the handle carries the replicate's fits, and every
            // variant, the first included, runs its own study against it.
            *shared = match study.prepare_deferred(ctx) {
                Ok(prepared) => SharedReplicate::Prepared(Box::new(prepared)),
                Err(_) => SharedReplicate::Unprepared,
            };
        }
        match slot.borrow().as_ref() {
            Some(SharedReplicate::Prepared(prepared)) => prepared.run_sharing_base(study, ctx),
            _ => study.run(ctx),
        }
    })
}

/// Measure `cell` over `n_sim()` replicates and gate every record at nominal.
///
/// `run(replicate, variant)` executes one variant on the replicate's dataset (the
/// dataset depends on the replicate only); `score` reads one interval pair per target,
/// in `targets` order.
///
/// # Panics
///
/// When an execution reports another estimator, the scored interval has no reported
/// construction, or a record fails its gate.
#[track_caller]
pub fn measure(
    cell: Cell,
    targets: &[Target],
    run: impl Fn(u64, usize) -> (Study, StudyResult) + Sync,
    score: impl Fn(&StudyResult) -> Vec<IntervalPair> + Sync,
) {
    measure_at(cell, targets, run, score, &vec![[[None; GRID_POINTS]; 2]; targets.len()]);
}

/// [`measure`] for an estimator that may decline a replicate's data with a documented
/// refusal: `run` returns `None` for such a replicate, which every record counts as a
/// skipped replicate (a miss, under the skip cap of the gate).
#[track_caller]
pub fn measure_refusable(
    cell: Cell,
    targets: &[Target],
    run: impl Fn(u64, usize) -> Option<(Study, StudyResult)> + Sync,
    score: impl Fn(&StudyResult) -> Vec<IntervalPair> + Sync,
) {
    let fixed: Vec<f64> = targets.iter().map(|target| target.truth).collect();
    let measured = vec![[[None; GRID_POINTS]; 2]; targets.len()];
    measure_inner(cell, targets, run, score, &measured, |_| fixed.clone(), 0, None, false);
}

/// [`measure`] with named boundaries: `measured[target][level][grid point]` is
/// `Some(m)` where that record is a boundary held to its measured coverage `m`.
#[track_caller]
pub fn measure_at(
    cell: Cell,
    targets: &[Target],
    run: impl Fn(u64, usize) -> (Study, StudyResult) + Sync,
    score: impl Fn(&StudyResult) -> Vec<IntervalPair> + Sync,
    measured: &[[[Option<f64>; GRID_POINTS]; 2]],
) {
    let fixed: Vec<f64> = targets.iter().map(|target| target.truth).collect();
    measure_inner(
        cell,
        targets,
        |rep, variant| Some(run(rep, variant)),
        score,
        measured,
        |_| fixed.clone(),
        0,
        None,
        false,
    );
}

/// [`measure`] for coordinates whose variant zero already has a record in another test.
/// Variant numbering retains the original offset, and only variants `1..variants` run.
///
/// # Panics
///
/// As [`measure`], and when `cell.variants < 2` (nothing would be recorded).
#[track_caller]
pub fn measure_from_unrecorded_base(
    cell: Cell,
    targets: &[Target],
    run: impl Fn(u64, usize) -> (Study, StudyResult) + Sync,
    score: impl Fn(&StudyResult) -> Vec<IntervalPair> + Sync,
) {
    assert!(cell.variants >= 2, "{}: an unrecorded base needs a recorded sibling", cell.test);
    let fixed: Vec<f64> = targets.iter().map(|target| target.truth).collect();
    let measured = vec![[[None; GRID_POINTS]; 2]; targets.len()];
    measure_inner(
        cell,
        targets,
        |rep, variant| Some(run(rep, variant)),
        score,
        &measured,
        |_| fixed.clone(),
        1,
        None,
        false,
    );
}

/// [`measure`] for a functional whose true value depends on the replicate's sample (a
/// level averaged over the observed covariates): `truths(replicate)` gives one truth per
/// target, in `targets` order, and each target's own `truth` is not read.
#[track_caller]
pub fn measure_sample_truths(
    cell: Cell,
    targets: &[Target],
    truths: impl Fn(u64) -> Vec<f64> + Sync,
    run: impl Fn(u64, usize) -> (Study, StudyResult) + Sync,
    score: impl Fn(&StudyResult) -> Vec<IntervalPair> + Sync,
) {
    let measured = vec![[[None; GRID_POINTS]; 2]; targets.len()];
    measure_inner(
        cell,
        targets,
        |rep, variant| Some(run(rep, variant)),
        score,
        &measured,
        truths,
        0,
        None,
        false,
    );
}

/// Score the result's own scalar point and reported interval independently.
#[track_caller]
pub fn measure_published_scalar(
    cell: Cell,
    target: &Target,
    run: impl Fn(u64, usize) -> (Study, StudyResult) + Sync,
    score: impl Fn(&StudyResult) -> Vec<IntervalPair> + Sync,
    accuracy: ScalarAccuracy,
) {
    measure_published_scalar_at(cell, target, |_| target.truth, run, score, accuracy);
}

/// Score a point and its interval against a truth averaged over the replicate's sample.
#[track_caller]
pub fn measure_published_scalar_at(
    cell: Cell,
    target: &Target,
    truth: impl Fn(u64) -> f64 + Sync,
    run: impl Fn(u64, usize) -> (Study, StudyResult) + Sync,
    score: impl Fn(&StudyResult) -> Vec<IntervalPair> + Sync,
    accuracy: ScalarAccuracy,
) {
    measure_inner(
        cell,
        std::slice::from_ref(target),
        |rep, variant| Some(run(rep, variant)),
        score,
        &[[[None; GRID_POINTS]; 2]],
        |rep| vec![truth(rep)],
        0,
        Some(PointAccuracy {
            level: accuracy.level,
            tolerance: accuracy.tolerance,
            criterion: accuracy.criterion,
            coordinates: &|result| vec![ResponseCoordinate::Point((accuracy.point)(result))],
        }),
        true,
    );
}

/// Score the published point and interval at every declared coordinate of a response.
///
/// `tolerance` is the coordinates' point-accuracy rule ([`PointTolerance`]).
#[track_caller]
pub fn measure_published_response(
    cell: Cell,
    targets: &[Target],
    truths: impl Fn(u64) -> Vec<f64> + Sync,
    run: impl Fn(u64, usize) -> Option<(Study, StudyResult)> + Sync,
    coordinates: &[usize],
    tolerance: PointTolerance,
) {
    measure_published_response_from(cell, targets, truths, run, coordinates, 0, tolerance);
}

/// Score a response while retaining record slots owned by a separate test.
#[track_caller]
pub fn measure_published_response_from(
    cell: Cell,
    targets: &[Target],
    truths: impl Fn(u64) -> Vec<f64> + Sync,
    run: impl Fn(u64, usize) -> Option<(Study, StudyResult)> + Sync,
    coordinates: &[usize],
    first_recorded: usize,
    tolerance: PointTolerance,
) {
    use crate::common::reported::{published_response_bounds, response_coordinates};

    let points = |result: &StudyResult| {
        let values = response_coordinates(result);
        coordinates.iter().map(|&i| values[i]).collect()
    };
    let score = |result: &StudyResult| {
        let bounds = published_response_bounds(result);
        coordinates.iter().map(|&i| [Some(bounds[i]), None]).collect()
    };
    measure_inner(
        cell,
        targets,
        run,
        score,
        &vec![[[None; GRID_POINTS]; 2]; targets.len()],
        truths,
        first_recorded,
        Some(PointAccuracy {
            level: 0.95,
            tolerance,
            criterion: "absolute_response_error_within_three_design_standard_errors",
            coordinates: &points,
        }),
        true,
    );
}

/// Score reported intervals only, retaining the existing variant numbering.
#[track_caller]
pub fn measure_reported_from(
    cell: Cell,
    targets: &[Target],
    run: impl Fn(u64, usize) -> (Study, StudyResult) + Sync,
    score: impl Fn(&StudyResult) -> Vec<IntervalPair> + Sync,
    first_recorded: usize,
) {
    let fixed: Vec<_> = targets.iter().map(|target| target.truth).collect();
    measure_inner(
        cell,
        targets,
        |rep, variant| Some(run(rep, variant)),
        score,
        &vec![[[None; GRID_POINTS]; 2]; targets.len()],
        |_| fixed.clone(),
        first_recorded,
        None,
        true,
    );
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "The fixture owns its inputs and forwards their values to the checked entry point."
)]
#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
#[track_caller]
#[allow(
    clippy::too_many_arguments,
    reason = "the shared grid driver keeps its scoring inputs explicit"
)]
fn measure_inner(
    cell: Cell,
    targets: &[Target],
    run: impl Fn(u64, usize) -> Option<(Study, StudyResult)> + Sync,
    score: impl Fn(&StudyResult) -> Vec<IntervalPair> + Sync,
    measured: &[[[Option<f64>; GRID_POINTS]; 2]],
    truths: impl Fn(u64) -> Vec<f64> + Sync,
    first_recorded: usize,
    accuracy: Option<PointAccuracy<'_>>,
    reported_only: bool,
) {
    assert!(first_recorded < cell.variants, "{}: some variant is recorded", cell.test);
    assert!(
        cell.interval != "none" || accuracy.is_some(),
        "{}: a point-only cell requires an accuracy criterion",
        cell.test
    );
    assert_eq!(targets.len(), measured.len(), "{}: one boundary entry per target", cell.test);
    let offset = VARIANT_OFFSET.with(|shared| {
        shared.borrow_mut().as_mut().map_or(0, |offset| {
            let start = *offset;
            *offset += cell.variants;
            start
        })
    });
    let key = RecordKey { test: cell.test, dgp: cell.dgp, interval: cell.interval };
    let mut tallies = Vec::new();
    let mut boundaries = Vec::new();
    let scored_run = |rep: u64, variant: usize, truth: &[f64]| {
        let truth = truth.to_vec();
        let (study, result) = run(rep, variant)?;
        assert_eq!(
            result.logical_plan.estimator.as_deref(),
            Some(cell.estimator),
            "{}: variant {variant} estimator target",
            cell.test
        );
        let intervals = score(&result);
        assert_eq!(intervals.len(), targets.len(), "{}: one interval pair per target", cell.test);
        let (construction, scope, validation) = reported(&study, &result)
            .into_iter()
            .find(|(construction, _, _)| construction.interval_method == cell.interval)
            .unwrap_or_else(|| panic!("{}: no {} interval was reported", cell.test, cell.interval));
        let points = accuracy.as_ref().map(|a| {
            let points = (a.coordinates)(&result);
            assert_eq!(points.len(), targets.len(), "{}: one point per declared target", cell.test);
            points
        });
        Some((construction, scope, validation, intervals, truth, points))
    };
    let mut point_tallies = Vec::new();
    // Each replicate runs every variant on one worker, against one prepared handle
    // (`within_replicate`), so variants handed identical fit inputs fit once; the tallies then
    // read each variant's runs in replicate order, as a variant-by-variant sweep would.
    let recorded: Vec<usize> = (first_recorded..cell.variants).collect();
    let by_replicate = map_replicates(n_sim(), |rep| {
        let truth = truths(rep);
        assert_eq!(truth.len(), targets.len(), "{}: one truth per target", cell.test);
        within_replicate(|| {
            recorded.iter().map(|&variant| scored_run(rep, variant, &truth)).collect::<Vec<_>>()
        })
    });
    let mut by_variant: Vec<Vec<_>> = recorded.iter().map(|_| Vec::new()).collect();
    for row in by_replicate {
        for (runs, run) in by_variant.iter_mut().zip(row) {
            runs.push(run);
        }
    }
    for (variant, runs) in recorded.iter().copied().zip(by_variant) {
        for (index, (target, measured)) in targets.iter().zip(measured).enumerate() {
            for (reading, (level, boundary)) in
                [REPORTED_LEVEL, GATE_LEVEL].into_iter().zip(measured).enumerate()
            {
                if cell.interval == "none" || (reported_only && reading != 0) {
                    continue;
                }
                let mut tally = CoverageTally::for_record(key, level);
                if offset + variant > 0 {
                    tally = tally.named(format!("{}#v{}", cell.test, offset + variant));
                }
                if let Some(label) = &target.label {
                    tally = tally.labelled(label.clone());
                }
                if let Some((product, _)) = target.products {
                    tally = tally.for_product(product);
                }
                for run in &runs {
                    let Some((construction, scope, validation, intervals, truth, _)) = run else {
                        tally.skip();
                        continue;
                    };
                    // The tally owns the publisher only at the level the interval was
                    // published at; the other reading is re-formed by `score` and stays an
                    // unrecorded construction check (`CoverageTally::reconstructed_level`).
                    tally.bind_validation(construction, *scope, validation);
                    tally.record(intervals[index][reading], truth[index]);
                }
                tallies.push(tally);
                boundaries.push(*boundary);
            }
        }
        if let Some(accuracy) = &accuracy {
            for (index, target) in targets.iter().enumerate() {
                let mut tally = CoverageTally::for_record(
                    RecordKey { interval: "none", ..key },
                    accuracy.level,
                )
                .named(format!(
                    "{}#v{} [estimation accuracy]",
                    cell.test,
                    offset + variant
                ));
                if let Some(label) = &target.label {
                    tally = tally.labelled(label.clone());
                }
                if let Some((_, product)) = target.products {
                    tally = tally.for_product(product);
                }
                let mut criterion = accuracy.criterion;
                for run in &runs {
                    let Some((construction, scope, validation, _, truth, Some(points))) = run
                    else {
                        tally.skip();
                        continue;
                    };
                    let mut construction = construction.clone();
                    construction.interval_method = "none".into();
                    construction.se_kind.clear();
                    construction.reported_level = accuracy.level;
                    match points[index] {
                        ResponseCoordinate::Point(point) => {
                            construction.functional.push_str(".point_accuracy");
                            tally.bind_validation(&construction, *scope, validation);
                            let tolerance = accuracy.tolerance.at(truth[index], scope.row_count);
                            tally.record_performance(
                                &point,
                                (point - truth[index]).abs() <= tolerance,
                            );
                        }
                        ResponseCoordinate::Envelope(lower, upper) => {
                            criterion = "both_response_envelope_endpoint_errors_within_three_design_standard_errors";
                            construction.functional.push_str(".identified_envelope_accuracy");
                            tally.bind_validation(&construction, *scope, validation);
                            let tolerance = accuracy.tolerance.at(truth[index], scope.row_count);
                            tally.record_performance(
                                &(lower, upper),
                                lower <= upper
                                    && (lower - truth[index]).abs() <= tolerance
                                    && (upper - truth[index]).abs() <= tolerance,
                            );
                        }
                    }
                }
                point_tallies.push((tally, criterion));
            }
        }
    }
    gate_at(&tallies, &boundaries);
    for (tally, criterion) in point_tallies {
        tally.assert_performance(criterion);
    }
}

/// Score one fixed table's published point as an exact fixture: each variant executes once
/// on the same inputs, binds the matrix construction it reported (interval method `none`,
/// functional `<functional>.point_accuracy`), and compares its point to `expected` within
/// `tolerance` (the numerical agreement of the fixture, not a sampling tolerance). Declare the
/// group `once`: a fixed table is one comparison, not a rate over replicates.
///
/// # Panics
///
/// When an execution reports another estimator, or a comparison fails.
/// The nominal field an exact fixture records; a fixture is one comparison, so it states no
/// success rate, and this keeps the `l95` point-accuracy record identity.
const FIXTURE_LEVEL: f64 = 0.95;

#[track_caller]
pub fn measure_exact_fixture(
    cell: Cell,
    expected: f64,
    tolerance: f64,
    criterion: &'static str,
    run: impl Fn(usize) -> (Study, StudyResult),
    point: fn(&StudyResult) -> f64,
) {
    assert_eq!(cell.interval, "none", "{}: an exact fixture scores a point", cell.test);
    assert!(tolerance.is_finite() && tolerance >= 0.0, "{}: a numerical tolerance", cell.test);
    let key = RecordKey { test: cell.test, dgp: cell.dgp, interval: "none" };
    let mut tallies = Vec::new();
    for variant in 0..cell.variants {
        let (study, result) = run(variant);
        assert_eq!(
            result.logical_plan.estimator.as_deref(),
            Some(cell.estimator),
            "{}: variant {variant} estimator target",
            cell.test
        );
        let (mut construction, scope, validation) = reported(&study, &result)
            .into_iter()
            .find(|(construction, _, _)| construction.interval_method == "none")
            .unwrap_or_else(|| {
                panic!("{}: the execution reported no point construction", cell.test)
            });
        construction.se_kind.clear();
        // The record keeps the point-accuracy key of the replicated design it replaces.
        construction.reported_level = FIXTURE_LEVEL;
        construction.functional.push_str(".point_accuracy");
        let mut tally = CoverageTally::for_record(key, FIXTURE_LEVEL);
        if variant > 0 {
            tally = tally.named(format!("{}#v{variant}", cell.test));
        }
        tally.bind_validation(&construction, scope, validation);
        let value = point(&result);
        tally.record_exact_fixture(&value, (value - expected).abs() <= tolerance);
        tallies.push(tally);
    }
    for tally in tallies {
        tally.assert_exact_fixture(criterion);
    }
}
