//! Exact execution of one finite two-step temporal transport sequence.
//!
//! The fixture is the known temporal SCM of `common::temporal_fixture`: a
//! baseline `b`, step covariates `l1` and `l2` (the latter a time-varying
//! confounder affected by the first action), two actions and an outcome, with
//! source/target mechanism differences at the initial state and at step 2 and
//! two latent confounders. Every expected value is enumerated from the
//! structural model, never from the formula under test.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent_core::{ExecutionContext, SearchLimits, Value};
use antecedent_estimate::EstimationError;
use antecedent_estimate::temporal_transport::{
    PreparedTemporalSequence, prepare_temporal_sequence,
};
use antecedent_expr::ExactEvaluationLimits;
use antecedent_identify::sid::temporal_sequence::{
    TemporalSequenceDecision, decide_temporal_transport_sequence,
};
use common::temporal_fixture::{
    A1, A2, B, L1, L2, Y,
    catalog, laws, sequence,
    source_scm, spec, target_scm, truth,
};

const BUDGET: SearchLimits = SearchLimits { operations: 100_000, depth: 256 };

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn decide(seq: &[Value], budget: SearchLimits) -> TemporalSequenceDecision {
    decide_temporal_transport_sequence(&spec(), seq, "source", "target", &catalog(), budget, &ctx())
        .unwrap()
}

fn prepare(
    seq: &[Value],
    skip: &[(u8, u8, u8)],
) -> Result<PreparedTemporalSequence, EstimationError> {
    prepare_temporal_sequence(
        decide(seq, BUDGET),
        laws(&source_scm(), &target_scm(), skip),
        ExactEvaluationLimits::default(),
        &ctx(),
    )
}

#[test]
fn the_sequence_is_one_intervention_and_never_per_step_products() {
    // Two comparators that treat the steps separately, both far from the truth:
    // (1) transport each step alone and combine: the target's own `P*(l2 | a1)`
    //     times the source's response to `do(a2)` given `l2` in its natural
    //     course, ignoring that `l2` follows the first action and confounds the
    //     second; (2) the sequential g-formula read straight off the target's
    //     observational law, which ignores the latent confounding of each action.
    let (source, target) = (source_scm(), target_scm());
    let joint = target.law(&[], &[B, L1, A1, L2, A2, Y]);
    // Mass of the cells whose coordinates `b, l1, a1, l2, a2, y` satisfy `keep`.
    let mass = |keep: &dyn Fn([usize; 6]) -> bool| -> f64 {
        (0..64usize)
            .filter(|i| {
                keep([(i >> 5) & 1, (i >> 4) & 1, (i >> 3) & 1, (i >> 2) & 1, (i >> 1) & 1, i & 1])
            })
            .map(|i| joint[i])
            .sum()
    };
    let (mut narrowest_step, mut widest_g) = (f64::MAX, 0.0f64);
    for (a1, a2) in [(0u8, 0u8), (0, 1), (1, 0), (1, 1)] {
        let expected = truth(&target, [a1, a2]);
        let l2_given_a1 = target.law(&[(A1, a1)], &[L2]);
        let by_step = source.law(&[(A2, a2)], &[L2, Y]);
        let per_step: f64 = (0..2usize)
            .map(|l2| {
                let mass = by_step[l2 * 2] + by_step[l2 * 2 + 1];
                l2_given_a1[l2] * by_step[l2 * 2 + 1] / mass
            })
            .sum();
        // Sequential g-formula in the target: sum P(b, l1) P(l2 | b, l1, a1) P(y | history).
        let (a1u, a2u) = (usize::from(a1), usize::from(a2));
        let mut g = 0.0;
        for b in 0..2 {
            for l1 in 0..2 {
                let start = mass(&|c| c[0] == b && c[1] == l1);
                let first = mass(&|c| c[0] == b && c[1] == l1 && c[2] == a1u);
                for l2 in 0..2 {
                    let at_l2 = mass(&|c| c[..4] == [b, l1, a1u, l2]);
                    let at_a2 = mass(&|c| c[..5] == [b, l1, a1u, l2, a2u]);
                    let at_y = mass(&|c| c == [b, l1, a1u, l2, a2u, 1]);
                    g += start * (at_l2 / first) * (at_y / at_a2);
                }
            }
        }
        narrowest_step = narrowest_step.min((per_step - expected).abs());
        widest_g = widest_g.max((g - expected).abs());
        let report = prepare(&sequence(f64::from(a1), f64::from(a2)), &[])
            .unwrap()
            .evaluate(&ctx())
            .unwrap();
        assert!((report.mean - expected).abs() < 1e-12);
    }
    // The per-step product is off by a wide margin at every one of the four
    // sequences; the target-only g-formula, which ignores the latent confounding,
    // is off by a wide margin at its worst sequence.
    assert!(narrowest_step > 0.05, "per-step product gap {narrowest_step}");
    assert!(widest_g > 0.05, "target-only g-formula gap {widest_g}");
}

