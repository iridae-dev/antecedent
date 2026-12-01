//! Engineering tests of the surface `learned_continuous_bootstrap_calibration.rs` covers. `learned_continuous_bootstrap_calibration.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;
#[path = "learned_continuous_dgp/mod.rs"]
mod dgp;

use antecedent::StudyBuilder;
use antecedent_core::ExecutionContext;
use antecedent_estimate::{LearnedContinuousOptions, LearnerSpec, LinearSpec};
use common::calibration::{
    REPORTED_LEVEL, stream_seed,
};
use dgp::{Design, Scenario, draw, graph};

/// Bootstrap replicates per execution: the replicate floor of the cell.
const REPLICATES: u32 = 199;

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
