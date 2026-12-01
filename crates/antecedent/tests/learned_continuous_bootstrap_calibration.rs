//! Coverage of the joint outer percentile-bootstrap interval of the learned continuous-outcome
//! trial transport estimate (`joint_outer_bootstrap`) against known truth.
//!
//! The analytic influence interval of the same estimator is measured in
//! `learned_continuous_calibration.rs`; this file measures the other interval the estimator
//! reports when a bootstrap is requested. The procedure scored is the live publisher
//! (`PreparedLearnedContinuous::bootstrap_interval`, unit
//! `transport.learned_continuous_trial.bootstrap_interval`): cross-fitted outcome and
//! membership nuisances, the overlap gate, the augmented inverse-odds score, and the
//! percentile interval of the `REPLICATES` outer refits that resample whole units under the
//! declared design (trial and target rows jointly for a nested cohort, each sample for
//! independent samples) and refit every nuisance in each replicate.
//!
//! Design and truth: the `Good` scenario of `learned_continuous_dgp` (both nuisance families
//! correctly specified, good overlap) under both sampling designs, with the exactly known
//! target mean contrast `2.5` derived in that module's documentation. Sizes are on the
//! three-point grid around 300 trial and 200 target rows (`grid_n`), `n_sim()` datasets per
//! design, 199 bootstrap replicates (the replicate floor of the cell). A dataset whose
//! bootstrap withholds the interval is a scored miss; one the estimator refuses is a skip and
//! also counts as a miss, never a free pass.
//!
//! Assertion: `CoverageTally::assert`, the harness band around the nominal 0.95 for the first
//! `n_sim()` replicates, rechecked at 2000 near the edge. Nothing here is tuned to the
//! measured outcome: the percentile construction is the one the estimator ships, and a
//! below-band result is recorded as a named boundary rather than adjusted.
//!
//! Ignored tests run via `assurance/measurement.sh` (release build).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;
#[path = "learned_continuous_dgp/mod.rs"]
mod dgp;

use antecedent::StudyBuilder;
use antecedent_core::ExecutionContext;
use antecedent_estimate::{LearnedContinuousOptions, LearnerSpec, LinearSpec};
use common::calibration::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, grid_n, map_replicates,
    n_sim, stream_seed,
};
use dgp::{Design, Scenario, draw, graph};

const INTERVAL: &str = "percentile_bootstrap";
/// Bootstrap replicates per execution: the replicate floor of the cell.
const REPLICATES: u32 = 199;
/// The live publisher of the bootstrap interval.
const UNIT: &str = "transport.learned_continuous_trial.bootstrap_interval";
/// The record's declared interval output.
const PRODUCT: &str = "transport.learned_continuous_trial.bootstrap_interval.percentile_interval";

fn construction() -> Construction {
    Construction {
        query: "ClassicalTransport".into(),
        graph_class: "Admg".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: "transport.learned_trial_aipw".into(),
        interval_method: INTERVAL.into(),
        se_kind: "percentile".into(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: "target_mean_contrast".into(),
        identification: "point".into(),
        reported_level: REPORTED_LEVEL,
        unit: Some(format!("capability\t{UNIT}")),
    }
}

fn options() -> LearnedContinuousOptions {
    LearnedContinuousOptions {
        outcome: LearnerSpec::Linear(LinearSpec::default()),
        folds: 3,
        bootstrap: REPLICATES,
        coverage_level: REPORTED_LEVEL,
        ..LearnedContinuousOptions::default()
    }
}

/// One execution of the live bootstrap publisher: the bootstrap interval (`None` when the
/// publisher returns but withholds it) and the replicates that completed, or `None` when it
/// refuses.
fn execute(design: Design, sizes: (usize, usize), rep: u64) -> Option<(Option<(f64, f64)>, u32)> {
    let (diagram, query, names) = graph();
    let input = draw(design, Scenario::Good, sizes.0, sizes.1, stream_seed(rep, 0x4C42));
    let ctx = ExecutionContext::for_tests(rep);
    let run =
        StudyBuilder::learned_continuous_transport(diagram, query, input, options(), names, &ctx)
            .and_then(|prepared| prepared.bootstrap_interval(&ctx))
            .ok()?;
    let ok = u32::try_from(run.replicates().len()).unwrap_or(u32::MAX);
    Some((run.interval(), ok))
}

fn record(design: Design, test: &'static str, dgp_name: &'static str) {
    let sizes = (grid_n(300), grid_n(200));
    let truth = Scenario::Good.truth();
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: dgp_name, interval: INTERVAL },
        REPORTED_LEVEL,
    )
    .for_product(PRODUCT);
    let rows = map_replicates(n_sim(), |rep| execute(design, sizes, rep));
    for row in rows {
        match row {
            Some((band, replicates_ok)) => {
                tally.bind_validation(
                    &construction(),
                    ScopeFacts {
                        row_count: (sizes.0 + sizes.1) as u64,
                        replicates_ok: Some(replicates_ok),
                        posterior_draws: None,
                        unidentified_mass: 0.0,
                    },
                    "not_applicable",
                );
                // A withheld interval is a returned publication scored as a miss.
                tally.record(band, truth);
            }
            None => tally.skip(),
        }
    }
    tally.assert();
}

#[doc = "antecedent-calibration-group 787 grid"]
#[doc = "antecedent-calibration-assay capability:transport.learned_continuous_trial.bootstrap_interval transport.learned_continuous_trial.bootstrap_interval.percentile_interval cov.classical_transport.admg.frequentist.percentile_bootstrap.l95.learned_trial_aipw_nested_cohort_joint_bootstrap_mean_contrast.v2_validation_not_applicable"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn learned_trial_aipw_nested_cohort_joint_bootstrap_mean_contrast() {
    record(
        Design::NestedCohort,
        "learned_trial_aipw_nested_cohort_joint_bootstrap_mean_contrast",
        "learned_continuous_nested_cohort_good_overlap_bootstrap",
    );
}

#[doc = "antecedent-calibration-group 788 grid"]
#[doc = "antecedent-calibration-assay capability:transport.learned_continuous_trial.bootstrap_interval transport.learned_continuous_trial.bootstrap_interval.percentile_interval cov.classical_transport.admg.frequentist.percentile_bootstrap.l95.learned_trial_aipw_independent_samples_joint_bootstrap_mean_contrast.v2_validation_not_applicable"]
#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn learned_trial_aipw_independent_samples_joint_bootstrap_mean_contrast() {
    record(
        Design::IndependentSamples,
        "learned_trial_aipw_independent_samples_joint_bootstrap_mean_contrast",
        "learned_continuous_independent_samples_good_overlap_bootstrap",
    );
}

/// One replicate per design, quickly: the percentile band is ordered and finite, and its
/// centre sits within a few half-widths of the known target contrast.
#[test]
fn one_replicate_reports_a_valid_band_near_the_known_contrast() {
    let sizes = (300, 200);
    let truth = Scenario::Good.truth();
    for design in [Design::NestedCohort, Design::IndependentSamples] {
        let (band, ok) = execute(design, sizes, 1).expect("the estimator runs");
        let (lower, upper) = band.expect("the bootstrap reports its interval");
        assert!(lower.is_finite() && upper.is_finite() && lower < upper, "[{lower}, {upper}]");
        assert!(ok > 0, "some bootstrap replicates completed");
        let (centre, half) = (0.5 * (lower + upper), 0.5 * (upper - lower));
        assert!((centre - truth).abs() < 5.0 * half, "centre {centre} vs {truth}, half {half}");
    }
}
