//! Aligned adaptive-trial arm-rate posterior.
//!
//! The control arm's posterior is Beta(5, 5) and the active arm's is Beta(8, 2), so the finite
//! support has mean arm rates near 0.5 and 0.8 and contrast near 0.3.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::adaptive_arrival_adapter::{AlignedArms, aligned_arrival_posterior};
use antecedent_core::ExecutionContext;
use antecedent_stats::adaptive_inference::{
    AnytimeSettings, BetaPrior, BorrowingPlan, DecisionRules, ParticipantDeclaration,
    ParticipantSpec,
};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates};

const LEVEL: f64 = 0.95;
const OUTCOMES: [(usize, u32); 8] =
    [(0, 0), (0, 1), (0, 1), (0, 2), (1, 2), (1, 2), (1, 1), (1, 2)];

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

fn returned() -> Vec<f64> {
    let posterior = aligned_arrival_posterior(
        &spec(),
        &OUTCOMES,
        AlignedArms {
            active: 1,
            control: 0,
            coordinates: 3,
            with_arm_rates: true,
            with_contrast: true,
        },
        &ExecutionContext::for_tests(3),
    )
    .ok()
    .unwrap();
    let rows = posterior.draws.chunks(3);
    let n = rows.len() as f64;
    let mut means = vec![0.0; 3];
    for row in rows {
        for (mean, value) in means.iter_mut().zip(row) {
            *mean += value / n;
        }
    }
    means
}

#[doc = "antecedent-measurement-group 2692 once"]
#[doc = "antecedent-measurement-assay capability:design_based.aligned_arrival_posterior aligned_arrival_posterior.1 cov.aligned_arrival_posterior.not_applicable.bayesian.none.l95.arm_rates_match_beta_moments.v2_validation_not_applicable.arm_rate_means"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn arm_rates_match_beta_moments() {
    let test = "arm_rates_match_beta_moments";
    let unit = "design_based.aligned_arrival_posterior";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "independent_beta_arms", interval: "none" },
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
        interval_method: "none".into(),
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
    for values in map_replicates(1, |_| returned()) {
        let expected = [0.8, 0.5, 0.3];
        let matched = values.len() == expected.len()
            && values.iter().zip(expected).all(|(got, want)| (got - want).abs() <= 3e-3);
        assert!(matched, "arm rate means: {values:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&values, matched);
    }
    tally.assert_exact_fixture("within_3e-3_of_the_beta_moments");
}
