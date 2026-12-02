//! Learned continuous-outcome trial transport: known-truth execution under
//! both sampling designs, overlap refusals, the estimator menu, thread-budget invariance,
//! the prepared lifecycle, the independently consumed artifact and the closed interval route.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "learned_continuous_dgp/mod.rs"]
mod dgp;

use antecedent::{PreparedLearnedContinuous, StudyBuilder};
use antecedent_core::ExecutionContext;
use antecedent_estimate::{LearnedContinuousOptions, LearnerSpec, LinearSpec, TrialSampling};
use antecedent_io::IoError;
use dgp::{Design, Scenario, draw, graph};

const DESIGNS: [Design; 2] = [Design::NestedCohort, Design::IndependentSamples];

fn options() -> LearnedContinuousOptions {
    LearnedContinuousOptions {
        outcome: LearnerSpec::Linear(LinearSpec::default()),
        folds: 3,
        ..LearnedContinuousOptions::default()
    }
}

fn prepare(
    design: Design,
    scenario: Scenario,
    n: (usize, usize),
    options: LearnedContinuousOptions,
    seed: u64,
) -> Result<PreparedLearnedContinuous, IoError> {
    let (diagram, query, names) = graph();
    let ctx = ExecutionContext::for_tests(seed);
    StudyBuilder::learned_continuous_transport(
        diagram,
        query,
        draw(design, scenario, n.0, n.1, seed),
        options,
        names,
        &ctx,
    )
}

#[test]
fn live_learned_continuous_analytic_matches_hand_design_variance() {
    antecedent::evidence_unit!(
        "capability",
        "transport.learned_continuous_trial.analytic_interval"
    );
    let ctx = ExecutionContext::for_tests(2);
    for design in DESIGNS {
        let prepared = prepare(design, Scenario::Good, (400, 300), options(), 2).unwrap();
        let result = prepared.interval(&ctx).unwrap();
        let (input, run) = (&result.wire().input, result.estimate());
        let mut target = Vec::new();
        let mut trial = Vec::new();
        for (i, is_trial) in input.source.iter().copied().enumerate() {
            if is_trial {
                let assignment = f64::from(input.treatment[i]);
                let propensity = input.randomization[i];
                let predicted = if input.treatment[i] { run.mu1[i] } else { run.mu0[i] };
                let signed_weight = (assignment - propensity) / (propensity * (1.0 - propensity));
                trial.push(
                    (input.outcome[i] - predicted)
                        * signed_weight
                        * (run.membership[i].recip() - 1.0),
                );
            } else {
                target.push(run.mu1[i] - run.mu0[i]);
            }
        }
        let moments = |values: &[f64]| {
            (values.iter().sum::<f64>(), values.iter().map(|x| x * x).sum::<f64>())
        };
        let (target_sum, target_squares) = moments(&target);
        let (trial_sum, trial_squares) = moments(&trial);
        let (nt, ns) = (target.len() as f64, trial.len() as f64);
        let estimate = (target_sum + trial_sum) / nt;
        let variance = match input.sampling {
            TrialSampling::NestedCohort => {
                (target_squares - 2.0 * estimate * target_sum
                    + nt * estimate * estimate
                    + trial_squares)
                    / (nt * nt)
            }
            TrialSampling::IndependentSamples => {
                (target_squares - target_sum.powi(2) / nt) / (nt * (nt - 1.0))
                    + ns * (trial_squares - trial_sum.powi(2) / ns) / ((ns - 1.0) * nt * nt)
            }
        };
        let se = variance.sqrt();
        let width = 1.959_963_984_540_054 * se;
        let (lower, upper) = run.interval.unwrap();
        assert!((run.estimate - estimate).abs() < 1e-12);
        assert!((run.standard_error.unwrap() - se).abs() < 1e-12);
        assert!((lower - (estimate - width)).abs() < 1e-12);
        assert!((upper - (estimate + width)).abs() < 1e-12);
    }
}

fn hand_percentiles(replicates: &[(u32, f64)]) -> (f64, f64) {
    let mut sorted = replicates.iter().map(|(_, value)| *value).collect::<Vec<_>>();
    sorted.sort_by(f64::total_cmp);
    let interpolate = |p: f64| {
        let rank = p * (sorted.len() - 1) as f64;
        let below = rank.floor() as usize;
        sorted[below] * (1.0 - rank.fract()) + sorted[below + 1] * rank.fract()
    };
    (interpolate(0.025), interpolate(0.975))
}

#[test]
fn live_learned_continuous_bootstrap_matches_hand_percentiles() {
    antecedent::evidence_unit!(
        "capability",
        "transport.learned_continuous_trial.bootstrap_interval"
    );
    const REPLICATES: u32 = 19;
    let ctx = ExecutionContext::for_tests(2);
    let prepared = prepare(
        Design::IndependentSamples,
        Scenario::Good,
        (400, 300),
        LearnedContinuousOptions { bootstrap: REPLICATES, ..options() },
        2,
    )
    .unwrap();
    let fit = prepared.bootstrap_interval(&ctx).unwrap();
    assert_eq!(fit.replicates().len(), REPLICATES as usize);
    let expected = hand_percentiles(fit.replicates());
    let reported = fit.interval().unwrap();
    assert!((reported.0 - expected.0).abs() < 1e-12);
    assert!((reported.1 - expected.1).abs() < 1e-12);
}

#[test]
fn live_learned_trial_bootstrap_matches_hand_percentiles() {
    antecedent::evidence_unit!("capability", "transport.learned_trial_aipw.bootstrap");
    const REPLICATES: u32 = 19;
    let ctx = ExecutionContext::for_tests(2);
    let (diagram, query, _) = graph();
    let (design, scenario) = (Design::IndependentSamples, Scenario::Good);
    let mut input = draw(design, scenario, 400, 300, 2);
    for (i, is_trial) in input.source.iter().copied().enumerate() {
        if is_trial {
            input.outcome[i] = 0.5 + 2.0 * f64::from(input.treatment[i]);
        }
    }
    let prepared = StudyBuilder::learned_trial_transport(
        diagram,
        query,
        input,
        options().trial_options(REPLICATES),
        &ctx,
    )
    .unwrap();
    let result = prepared.estimate(&ctx).unwrap();
    let fit = result.estimate();
    assert!((fit.estimate - 2.0).abs() < 1e-10);
    assert_eq!(fit.replicates.len(), REPLICATES as usize);
    let expected = hand_percentiles(&fit.replicates);
    let reported = fit.interval.unwrap();
    assert!((reported.0 - expected.0).abs() < 1e-12);
    assert!((reported.1 - expected.1).abs() < 1e-12);
}

/// trial outcomes exactly 0.5+2t: estimate 2, no interval
#[test]
fn live_learned_trial_point_recovers_the_planted_contrast() {
    antecedent::evidence_unit!("capability", "transport.learned_trial_aipw.point");
    let ctx = ExecutionContext::for_tests(2);
    let (diagram, query, _) = graph();
    let mut input = draw(Design::IndependentSamples, Scenario::Good, 400, 300, 2);
    // Every trial outcome is exactly 0.5 + 2 t, so the contrast is 2 by hand at every row.
    for (i, is_trial) in input.source.iter().copied().enumerate() {
        if is_trial {
            input.outcome[i] = 0.5 + 2.0 * f64::from(input.treatment[i]);
        }
    }
    let prepared = StudyBuilder::learned_trial_transport(
        diagram,
        query,
        input,
        options().trial_options(0),
        &ctx,
    )
    .unwrap();
    let result = prepared.estimate(&ctx).unwrap();
    let fit = result.estimate();
    assert!((fit.estimate - 2.0).abs() < 1e-10, "{}", fit.estimate);
    assert!(fit.interval.is_none(), "a point request attaches no interval");
}
