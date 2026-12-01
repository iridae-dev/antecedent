//! Acceptance cases of the participant-level adaptive family through the facade.
//!
//! Each case is a practitioner's use of `ParticipantProcedure` at the size the case states:
//! 600, 1,200 and 2,400 participants with three or four arms and three or six binary responses
//! each, participant-level randomization, historical informative priors, Thompson allocation with
//! a minimum exploration probability, and decisions at completed-participant batch boundaries.
//! The simulated truth is a base rate of 0.4 plus the effects 0, 0.05, 0.1, 0.15 over the
//! control, with an intra-participant correlation of 0.3.
//!
//! Oracles are independent of the code under test: the confidence-sequence readings are compared
//! with a hand-rolled running intersection of the predictable plug-in empirical Bernstein
//! intervals written out from the paper's formulas, the posterior
//! spread with the conjugate Beta that ignores the participant structure, the stopping rules with
//! the expected losses and exceedances the readings themselves report, and coverage with the
//! simulated truth.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "bounded trial sizes and small indices; the oracles compare exact floats on purpose"
)]

use antecedent::analysis::adaptive_participant_procedure::ParticipantProcedure;
use antecedent_core::ExecutionContext;
use antecedent_stats::adaptive_inference::{
    AnytimeSettings, BetaPrior, BorrowingPlan, DecisionRules, LookReading, ParticipantDeclaration,
};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(3)
}

const BASE: f64 = 0.4;
const EFFECTS: [f64; 4] = [0.0, 0.05, 0.1, 0.15];
const CORRELATION: f64 = 0.3;
const FLOOR: f64 = 0.1;
const LOSS_THRESHOLD: f64 = 0.005;
const ALPHA: f64 = 0.05;

fn truth(arms: usize) -> Vec<f64> {
    EFFECTS[..arms].iter().map(|effect| BASE + effect).collect()
}

fn rules(loss_threshold: f64) -> DecisionRules {
    DecisionRules { loss_threshold, futility: None, participant_cap: None }
}

fn uniform(arms: usize) -> BorrowingPlan {
    BorrowingPlan::uniform(arms, BetaPrior::UNIFORM)
}

struct Shape {
    participants: u32,
    batch: u32,
    arms: usize,
    responses: u32,
    lag: usize,
}

impl Shape {
    fn looks(&self) -> usize {
        (self.participants / self.batch) as usize
    }
}

fn declaration(
    shape: &Shape,
    decisions: DecisionRules,
    borrowing: BorrowingPlan,
) -> ParticipantDeclaration {
    ParticipantDeclaration {
        arms: shape.arms,
        responses: Some(shape.responses),
        correlation: Some(CORRELATION),
        correlation_prior: None,
        borrowing: Some(borrowing),
        enrolment: Some(vec![shape.batch; shape.looks()]),
        lag_looks: shape.lag,
        min_exploration: Some(FLOOR),
        decisions: Some(decisions),
        anytime: Some(AnytimeSettings {
            alpha: ALPHA,
            tuning_samples: f64::from(shape.participants) / (shape.arms as f64 * 4.0),
        }),
    }
}

fn procedure(
    shape: &Shape,
    decisions: DecisionRules,
    borrowing: BorrowingPlan,
) -> ParticipantProcedure {
    ParticipantProcedure::declare(declaration(shape, decisions, borrowing))
        .expect("a complete declaration")
}

// -- Planned procedures execute with checked counters -----------------------------------------------

// -- Cancellation between batches ---------------------------------------------------------------------

// -- The artifact limit is its own refusal ------------------------------------------------------------

// -- All four capabilities in one procedure ------------------------------------------------------------

// -- Borrowing is frozen before recruitment ------------------------------------------------------------

// -- The minimum exploration probability ---------------------------------------------------------------

// -- Decisions at completed-participant batch boundaries -----------------------------------------------

// -- Confidence sequences at every look ------------------------------------------------------------------

// -- Simultaneous inference and the data-selected alternative ---------------------------------------------

const COVERAGE_REPLICATES: u64 = 120;
const COVERAGE_FLOOR: f64 = 0.93;

/// Run `COVERAGE_REPLICATES` retained histories of the 1,200-participant, four-arm trial under
/// `truth`, read each look by look, and hand every replicate's readings to `score`.
fn replicate_readings(truth: &[f64], seed: u64, mut score: impl FnMut(&[LookReading])) {
    let shape = Shape { participants: 1_200, batch: 100, arms: 4, responses: 3, lag: 1 };
    let p = procedure(&shape, rules(LOSS_THRESHOLD), uniform(4));
    for replicate in 0..COVERAGE_REPLICATES {
        let context = ctx();
        let history = p
            .simulate_history(truth, Some(CORRELATION), seed + replicate, &context)
            .expect("a history");
        let report = p.read_history(&history, &context).expect("the history replays");
        score(&report.readings);
    }
}

#[test]
fn adaptive_simultaneous_comparisons_against_control() {
    let truth = truth(4);
    let mut covered = 0_u64;
    let mut checked_looks = 0_usize;
    replicate_readings(&truth, 7_574_789, |readings| {
        // Every contrast with the control, at every look to the stop, at once.
        let all = readings.iter().all(|reading| {
            let f = &reading.frequentist;
            assert_eq!(f.comparisons.len(), 3, "one contrast per arm versus the control");
            assert!((f.alpha_per_comparison - ALPHA / 2.0).abs() < 1e-15);
            f.comparisons.iter().enumerate().all(|(index, c)| {
                assert_eq!(c.arm, index + 1);
                c.lower <= truth[c.arm] - truth[0] && truth[c.arm] - truth[0] <= c.upper
            })
        });
        covered += u64::from(all);
        checked_looks += readings.len();
    });
    let coverage = covered as f64 / COVERAGE_REPLICATES as f64;
    assert!(checked_looks >= COVERAGE_REPLICATES as usize);
    assert!(
        coverage >= COVERAGE_FLOOR,
        "simultaneous coverage of the three contrasts at every look: {coverage}"
    );
}

#[test]
fn adaptive_selected_alternative_data_chosen() {
    // Equal arms: the "best" alternative is picked from noise, which is where a naive interval
    // for the picked arm under-covers. The family covers whichever arm the data pick.
    let truth = [BASE; 4];
    let (mut at_stop, mut every_look) = (0_u64, 0_u64);
    let mut picked = [0_u32; 4];
    replicate_readings(&truth, 9_173_130, |readings| {
        let covers = |reading: &LookReading| {
            let f = &reading.frequentist;
            let chosen = f.best_treatment;
            // The picked alternative is the treatment of highest posterior mean, and its
            // interval is the contrast the family reports for it.
            let means = &reading.posterior.mean;
            assert!((1..4).all(|arm| means[chosen] >= means[arm]));
            assert_eq!(f.best_treatment_comparison.arm, chosen);
            f.best_treatment_comparison.lower <= 0.0 && 0.0 <= f.best_treatment_comparison.upper
        };
        let last = readings.last().unwrap();
        picked[last.frequentist.best_treatment] += 1;
        at_stop += u64::from(covers(last));
        every_look += u64::from(readings.iter().all(covers));
    });
    let n = COVERAGE_REPLICATES as f64;
    assert!(at_stop as f64 / n >= COVERAGE_FLOOR, "at the stop: {}", at_stop as f64 / n);
    assert!(every_look as f64 / n >= COVERAGE_FLOOR, "at every look: {}", every_look as f64 / n);
    assert_eq!(picked[0], 0, "the control is never the picked alternative");
    assert!(picked.iter().filter(|&&count| count > 0).count() >= 2, "{picked:?}: picked by data");
}

// -- Replay and separate claims -----------------------------------------------------------------------------

