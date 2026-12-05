//! Coverage of the smoothed dose-response transport interval against the
//! closed-form smoothed target.
//!
//! The public interval route measures the whole composed estimator: cross-fitted outcome
//! and membership nuisances, the quadrature, support and quadrature checks, the augmented
//! score and the pointwise joint outer refit percentile bootstrap, grouped per design.
//!
//! * `smoothed_dose_transport_nested_cohort_psi_h` and
//!   `smoothed_dose_transport_independent_samples_psi_h` are the two coverage records:
//!   pointwise coverage of `psi_h(2)` (h = 0.5) with both nuisance families correctly
//!   specified, sample-size grid `n/2, n, 2n` ([`grid_n`]), [`REPLICATES`] bootstrap
//!   replicates (the replicate floor), `n_sim()` datasets. The truth is `psi_h`, never
//!   `psi_0`: smoothing bias is excluded from the claim.
//! * `smoothed_dose_transport_grid_points` prints the coverage at the other grid doses
//!   (1 and 3) at the base point; it emits no record.
//! * `smoothed_dose_transport_weak_overlap_boundary` asserts the far-target boundary
//!   refuses in at least 90% of datasets; it emits no record.
//!
//! Ignored tests run via `assurance/measurement.sh` (release build).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;
#[path = "smoothed_dose_dgp/mod.rs"]
mod dgp;

use antecedent::{StudyBuilder, support::UnitId};
use antecedent_core::ExecutionContext;
use antecedent_estimate::{SmoothedDoseInput, SmoothedDoseOptions};
use common::measurement::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, grid_n, map_replicates,
    n_sim, stream_seed,
};
use dgp::{Design, Scenario, diagram, draw, query};

const INTERVAL: &str = "percentile_bootstrap";
/// Bootstrap replicates per execution: the frozen replicate floor of the cell.
const REPLICATES: u32 = 199;
const H: f64 = 0.5;

fn smoothed_dose_nested_cohort_quadratic_curve(
    n_trial: usize,
    n_target: usize,
    seed: u64,
) -> SmoothedDoseInput {
    draw(Design::NestedCohort, Scenario::Good, n_trial, n_target, seed)
}

fn smoothed_dose_independent_samples_quadratic_curve(
    n_trial: usize,
    n_target: usize,
    seed: u64,
) -> SmoothedDoseInput {
    draw(Design::IndependentSamples, Scenario::Good, n_trial, n_target, seed)
}

fn construction(unit: UnitId) -> Construction {
    Construction {
        query: "ClassicalTransport".into(),
        graph_class: "Admg".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: "transport.smoothed_dose_transport_aipw".into(),
        interval_method: INTERVAL.into(),
        se_kind: "percentile".into(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: "smoothed_dose_response".into(),
        identification: "point".into(),
        reported_level: REPORTED_LEVEL,
        unit: Some(format!("capability\t{}", unit.as_str())),
    }
}

fn options() -> SmoothedDoseOptions {
    SmoothedDoseOptions {
        folds: 3,
        bootstrap: REPLICATES,
        coverage_level: REPORTED_LEVEL,
        ..SmoothedDoseOptions::default()
    }
}

/// One execution of the whole estimator at `grid`: the pointwise intervals, or `None`
/// when it refuses or withholds.
struct Run {
    bands: Vec<(f64, f64)>,
    replicates_ok: u32,
    unit: UnitId,
}

fn execute(
    design: Design,
    scenario: Scenario,
    grid: &[f64],
    sizes: (usize, usize),
    rep: u64,
) -> Option<Run> {
    let (diagram, names) = diagram();
    let q = query(grid, H);
    let seed = stream_seed(rep, 0x5D05);
    let input = match (design, scenario) {
        (Design::NestedCohort, Scenario::Good) => {
            smoothed_dose_nested_cohort_quadratic_curve(sizes.0, sizes.1, seed)
        }
        (Design::IndependentSamples, Scenario::Good) => {
            smoothed_dose_independent_samples_quadratic_curve(sizes.0, sizes.1, seed)
        }
        _ => draw(design, scenario, sizes.0, sizes.1, seed),
    };
    let ctx = ExecutionContext::for_tests(rep);
    let run = StudyBuilder::smoothed_dose_transport(diagram, q, input, options(), names, &ctx)
        .and_then(|prepared| prepared.interval(&ctx))
        .map_err(|err| {
            if std::env::var_os("ANTECEDENT_MEASUREMENT_DIAGNOSTIC").is_some() {
                eprintln!("smoothed dose {design:?} rep={rep}: {err}");
            }
        })
        .ok()?;
    let ok = u32::try_from(run.replicates().len()).unwrap_or(u32::MAX);
    if run.intervals().iter().any(Option::is_none)
        && std::env::var_os("ANTECEDENT_MEASUREMENT_DIAGNOSTIC").is_some()
    {
        eprintln!(
            "smoothed dose {design:?} rep={rep}: interval withheld after {} bootstrap failures: {:?}",
            REPLICATES.saturating_sub(ok),
            run.uncertainty_reason()
        );
    }
    let bands: Option<Vec<_>> = run.intervals().iter().copied().collect();
    Some(Run { bands: bands?, replicates_ok: ok, unit: run.unit() })
}

fn sizes() -> (usize, usize) {
    (grid_n(1200), grid_n(900))
}

fn record(design: Design, test: &'static str, dgp_name: &'static str) {
    let n = sizes();
    let truth = Scenario::Good.truth(2.0, H);
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: dgp_name, interval: INTERVAL },
        REPORTED_LEVEL,
    );
    let rows = map_replicates(n_sim(), |rep| execute(design, Scenario::Good, &[2.0], n, rep));
    for row in rows {
        match row {
            Some(run) => {
                tally.bind_validation(
                    &construction(run.unit),
                    ScopeFacts {
                        row_count: (n.0 + n.1) as u64,
                        replicates_ok: Some(run.replicates_ok),
                        posterior_draws: None,
                        unidentified_mass: 0.0,
                    },
                    "not_applicable",
                );
                tally.record(Some(run.bands[0]), truth);
            }
            None => tally.skip(),
        }
    }
    tally.assert();
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
#[doc = "antecedent-measurement-group 706 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.smoothed_dose_response smoothed_dose_response cov.classical_transport.admg.frequentist.percentile_bootstrap.l95.smoothed_dose_transport_nested_cohort_psi_h.v2_validation_not_applicable"]
fn smoothed_dose_transport_nested_cohort_psi_h() {
    record(
        Design::NestedCohort,
        "smoothed_dose_transport_nested_cohort_psi_h",
        "smoothed_dose_nested_cohort_quadratic_curve",
    );
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
#[doc = "antecedent-measurement-group 707 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.smoothed_dose_response smoothed_dose_response cov.classical_transport.admg.frequentist.percentile_bootstrap.l95.smoothed_dose_transport_independent_samples_psi_h.v2_validation_not_applicable"]
fn smoothed_dose_transport_independent_samples_psi_h() {
    record(
        Design::IndependentSamples,
        "smoothed_dose_transport_independent_samples_psi_h",
        "smoothed_dose_independent_samples_quadratic_curve",
    );
}

/// Coverage of `psi_h(2)` by the smoothed dose transport interval when the rows carry sampling
/// weights unrelated to the outcome.
///
/// Design: the nested-cohort quadratic curve at the base sizes, with weights `0.6 + 0.3 (i mod 5)`
/// (and weight zero on every 97th row, which the route deletes and counts) assigned by row
/// position, hence independent of the outcome and the dose. Such weights leave the smoothed
/// target `psi_h` unchanged, so the percentile interval of the weighted route is scored against the
/// same truth as the unweighted record, at level 0.95.
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
#[doc = "antecedent-measurement-group 2592 grid"]
fn smoothed_dose_transport_weighted_rows_cover_psi_h() {
    let n = sizes();
    let truth = Scenario::Good.truth(2.0, H);
    let mut tally = CoverageTally::new("smoothed_dose_transport_weighted_rows_cover_psi_h", 0.95);
    let rows = map_replicates(n_sim(), |rep| {
        let (diagram, names) = diagram();
        let mut input =
            draw(Design::NestedCohort, Scenario::Good, n.0, n.1, stream_seed(rep, 0x5D06));
        let len = input.source.len();
        input.sampling_weights = Some(
            (0..len)
                .map(|i| {
                    if i % 97 == 5 {
                        0.0
                    } else {
                        0.6 + f64::from(u8::try_from(i % 5).unwrap()) * 0.3
                    }
                })
                .collect(),
        );
        let ctx = ExecutionContext::for_tests(rep);
        let run = StudyBuilder::smoothed_dose_transport(
            diagram,
            query(&[2.0], H),
            input,
            options(),
            names,
            &ctx,
        )
        .and_then(|prepared| prepared.interval(&ctx))
        .ok()?;
        run.intervals().first().copied().flatten()
    });
    for band in rows {
        match band {
            Some(band) => tally.record(Some(band), truth),
            None => tally.skip(),
        }
    }
    tally.assert();
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
#[expect(clippy::cast_possible_truncation, reason = "counts are at most n_sim(), a u32")]
fn smoothed_dose_transport_grid_points() {
    let grid = [1.0, 3.0];
    for design in [Design::NestedCohort, Design::IndependentSamples] {
        let rows =
            map_replicates(n_sim(), |rep| execute(design, Scenario::Good, &grid, sizes(), rep));
        let refused = rows.iter().filter(|r| r.is_none()).count() as u32;
        for (g, a) in grid.iter().enumerate() {
            let truth = Scenario::Good.truth(*a, H);
            let covered = rows
                .iter()
                .flatten()
                .filter(|run| run.bands[g].0 <= truth && truth <= run.bands[g].1)
                .count() as u32;
            let accepted = n_sim() - refused;
            println!(
                "calibration-measurement smoothed_dose_grid design={design:?} a={a} n_sim={} \
                 refused={refused} covered={covered} coverage_of_accepted={:.4}",
                n_sim(),
                f64::from(covered) / f64::from(accepted.max(1))
            );
        }
    }
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
#[expect(clippy::cast_possible_truncation, reason = "counts are at most n_sim(), a u32")]
fn smoothed_dose_transport_weak_overlap_boundary() {
    for design in [Design::NestedCohort, Design::IndependentSamples] {
        let rows = map_replicates(n_sim(), |rep| {
            execute(design, Scenario::WeakOverlap, &[2.0], sizes(), rep)
        });
        let refused = rows.iter().filter(|r| r.is_none()).count() as u32;
        println!(
            "calibration-measurement smoothed_dose_weak_overlap design={design:?} n_sim={} refused={refused}",
            n_sim()
        );
        assert!(
            f64::from(refused) >= 0.9 * f64::from(n_sim()),
            "{design:?}: only {refused} of {} weak-overlap datasets refused",
            n_sim()
        );
    }
}
