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
use crate::common::reported::{GATE_LEVEL, REPORTED_LEVEL, gate_at};

/// `[reported level, gate level]` intervals of one scored target.
pub type IntervalPair = [Option<(f64, f64)>; 2];

/// One scored functional of an execution and the truth its interval must cover.
#[derive(Debug, Clone)]
pub struct Target {
    /// Distinguishes the targets of one execution (a dose, a horizon, a contrast);
    /// `None` for an execution with a single target.
    pub label: Option<String>,
    pub truth: f64,
}

impl Target {
    #[must_use]
    pub fn scalar(truth: f64) -> Vec<Self> {
        vec![Self { label: None, truth }]
    }

    #[must_use]
    pub fn labelled(label: impl Into<String>, truth: f64) -> Self {
        Self { label: Some(label.into()), truth }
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
    measure_inner(cell, targets, run, score, &measured, |_| fixed.clone(), 0);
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
    );
}

#[track_caller]
fn measure_inner(
    cell: Cell,
    targets: &[Target],
    run: impl Fn(u64, usize) -> Option<(Study, StudyResult)> + Sync,
    score: impl Fn(&StudyResult) -> Vec<IntervalPair> + Sync,
    measured: &[[[Option<f64>; GRID_POINTS]; 2]],
    truths: impl Fn(u64) -> Vec<f64> + Sync,
    first_recorded: usize,
) {
    assert!(first_recorded < cell.variants, "{}: some variant is recorded", cell.test);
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
            Some((construction, scope, validation, intervals, truth))
        });
        for (index, (target, measured)) in targets.iter().zip(measured).enumerate() {
            for (reading, (level, boundary)) in
                [REPORTED_LEVEL, GATE_LEVEL].into_iter().zip(measured).enumerate()
            {
                let mut tally = CoverageTally::for_record(key, level);
                if offset + variant > 0 {
                    tally = tally.named(format!("{}#v{}", cell.test, offset + variant));
                }
                if let Some(label) = &target.label {
                    tally = tally.labelled(label.clone());
                }
                for run in &runs {
                    let Some((construction, scope, validation, intervals, truth)) = run else {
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
    }
    gate_at(&tallies, &boundaries);
}
