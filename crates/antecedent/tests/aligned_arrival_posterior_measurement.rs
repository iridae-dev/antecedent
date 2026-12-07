//! Aligned adaptive-trial arm-rate posterior.
//!
//! Arm rates are drawn from the uniform prior the route updates, so the equal-tail 0.95 interval
//! of the published active-arm draws is scored for coverage of the rate that generated the data.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::adaptive_arrival_adapter::{AlignedArms, aligned_arrival_posterior};
use antecedent_core::{ExecutionContext, StreamDomain};
use antecedent_stats::adaptive_inference::{
    AnytimeSettings, BetaPrior, BorrowingPlan, DecisionRules, ParticipantDeclaration,
    ParticipantSpec,
};

use common::measurement::{
    Construction, CoverageTally, RecordKey, ScopeFacts, grid_seed, map_replicates, n_sim,
};

const LEVEL: f64 = 0.95;
const INTERVAL: &str = "posterior_equal_tail";

fn spec() -> ParticipantSpec {
    ParticipantSpec::new(ParticipantDeclaration {
        arms: 2,
        responses: Some(2),
        correlation: Some(0.0),
        correlation_prior: None,
        borrowing: Some(BorrowingPlan::uniform(2, BetaPrior::UNIFORM)),
        enrolment: Some(vec![4, 4]),
        lag_looks: 0,
        min_exploration: Some(0.1),
        decisions: Some(DecisionRules {
            loss_threshold: 1e-12,
            futility: None,
            participant_cap: None,
        }),
        anytime: Some(AnytimeSettings { alpha: 0.05, tuning_samples: 100.0 }),
    })
    .unwrap()
}

/// Row-major posterior draws (active rate, control rate, contrast) for the declared outcomes.
fn draws(outcomes: &[(usize, u32)], seed: u64) -> Option<Vec<f64>> {
    let posterior = aligned_arrival_posterior(
        &spec(),
        outcomes,
        AlignedArms {
            active: 1,
            control: 0,
            coordinates: 3,
            with_arm_rates: true,
            with_contrast: true,
        },
        &ExecutionContext::for_tests(seed),
    )
    .ok()?;
    Some(posterior.draws)
}

/// One replicate: arm rates drawn from the uniform prior the route updates, four participants
/// per arm with two binary responses each, and the equal-tail 0.95 interval of the active
/// arm's published draws for the rate that generated the data.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a quantile or grid index is a non-negative value below the length it indexes"
)]
fn replicate(seed: u64) -> Option<((f64, f64), f64)> {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0xA1);
    let rates = [rng.next_f64(), rng.next_f64()];
    let mut outcomes = Vec::new();
    for (arm, rate) in rates.iter().enumerate() {
        for _ in 0..4 {
            let successes = u32::from(rng.next_f64() < *rate) + u32::from(rng.next_f64() < *rate);
            outcomes.push((arm, successes));
        }
    }
    let mut active: Vec<f64> = draws(&outcomes, seed)?.chunks(3).map(|row| row[0]).collect();
    active.sort_by(f64::total_cmp);
    let last = active.len().checked_sub(1)?;
    let at = |q: f64| active[((q * last as f64).round() as usize).min(last)];
    Some(((at(0.025), at(0.975)), rates[1]))
}

#[doc = "antecedent-measurement-group 2700 once"]
#[doc = "antecedent-measurement-assay capability:design_based.aligned_arrival_posterior aligned_arrival_posterior.1 cov.aligned_arrival_posterior.not_applicable.bayesian.posterior_equal_tail.l95.arm_rate_interval_covers_the_generating_rate.v2_validation_not_applicable.arm_rate_means"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn arm_rate_interval_covers_the_generating_rate() {
    let test = "arm_rate_interval_covers_the_generating_rate";
    let unit = "design_based.aligned_arrival_posterior";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "independent_beta_arms_from_the_uniform_prior", interval: INTERVAL },
        LEVEL,
    )
    .labelled("arm_rate_means")
    .measures("capability", unit)
    .for_product("aligned_arrival_posterior.1");
    let construction = Construction {
        query: "AlignedArrivalPosterior".into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Bayesian".into(),
        estimator: String::new(),
        interval_method: INTERVAL.into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: "beta_midpoint_quadrature_v1".into(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let scope = ScopeFacts {
        row_count: 8,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    for run in map_replicates(n_sim(), |rep| replicate(grid_seed(95_000 + rep))) {
        let Some((interval, truth)) = run else {
            tally.skip();
            continue;
        };
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record(Some(interval), truth);
    }
    tally.assert();
}
