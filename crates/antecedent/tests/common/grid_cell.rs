//! Coverage of each reported matrix coordinate under its exact Rust publisher.
//!
//! Validation, accepted structures and other graph routes can share a synthetic law
//! and a test selector. Each coordinate still runs and scores its own complete
//! replicate sequence. Only an interval reported at the scored level can own that
//! tally. Reconstructed levels remain available for the existing statistical checks.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    dead_code,
    reason = "each integration test binary includes this module and uses a subset of it"
)]

use std::cell::RefCell;

use antecedent::{Study, StudyResult};

use crate::common::calibration::{
    Construction, CoverageTally, GRID_POINTS, RecordKey, ScopeFacts, map_replicates, n_sim,
};
use crate::common::calibration_bind::constructions;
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

/// A scalar accuracy criterion fixed before the study is run.
#[derive(Clone, Copy)]
pub struct ScalarAccuracy {
    pub level: f64,
    pub tolerance: f64,
    pub criterion: &'static str,
    pub point: fn(&StudyResult) -> f64,
}

struct PointAccuracy<'a> {
    level: f64,
    tolerance: f64,
    criterion: &'static str,
    coordinates: &'a (dyn Fn(&StudyResult) -> Vec<ResponseCoordinate> + Sync),
}

fn reported(study: &Study, result: &StudyResult) -> Reported {
    constructions(&study.inspect().expect("inspect"), result)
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
#[track_caller]
pub fn measure_published_response(
    cell: Cell,
    targets: &[Target],
    truths: impl Fn(u64) -> Vec<f64> + Sync,
    run: impl Fn(u64, usize) -> Option<(Study, StudyResult)> + Sync,
    coordinates: &[usize],
) {
    measure_published_response_from(cell, targets, truths, run, coordinates, 0);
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
            tolerance: 0.5,
            criterion: "absolute_response_error_at_most_0.5",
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
    let mut point_tallies = Vec::new();
    for variant in first_recorded..cell.variants {
        let runs = map_replicates(n_sim(), |rep| {
            let truth = truths(rep);
            assert_eq!(truth.len(), targets.len(), "{}: one truth per target", cell.test);
            let (study, result) = run(rep, variant)?;
            assert_eq!(
                result.logical_plan.estimator.as_deref(),
                Some(cell.estimator),
                "{}: variant {variant} estimator target",
                cell.test
            );
            let intervals = score(&result);
            assert_eq!(
                intervals.len(),
                targets.len(),
                "{}: one interval pair per target",
                cell.test
            );
            let (construction, scope, validation) = reported(&study, &result)
                .into_iter()
                .find(|(construction, _, _)| construction.interval_method == cell.interval)
                .unwrap_or_else(|| {
                    panic!("{}: no {} interval was reported", cell.test, cell.interval)
                });
            let points = accuracy.as_ref().map(|a| {
                let points = (a.coordinates)(&result);
                assert_eq!(
                    points.len(),
                    targets.len(),
                    "{}: one point per declared target",
                    cell.test
                );
                points
            });
            Some((construction, scope, validation, intervals, truth, points))
        });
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
                    let mut construction = construction.clone();
                    if reading != 0 || level.to_bits() != construction.reported_level.to_bits() {
                        construction.unit = None;
                    }
                    tally.bind_validation(&construction, *scope, validation);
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
                            tally.record_performance(
                                &point,
                                (point - truth[index]).abs() <= accuracy.tolerance,
                            );
                        }
                        ResponseCoordinate::Envelope(lower, upper) => {
                            criterion = "both_response_envelope_endpoint_errors_at_most_0.5";
                            construction.functional.push_str(".identified_envelope_accuracy");
                            tally.bind_validation(&construction, *scope, validation);
                            tally.record_performance(
                                &(lower, upper),
                                lower <= upper
                                    && (lower - truth[index]).abs() <= accuracy.tolerance
                                    && (upper - truth[index]).abs() <= accuracy.tolerance,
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
