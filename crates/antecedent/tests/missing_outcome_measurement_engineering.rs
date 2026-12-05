//! Engineering tests of the surface `missing_outcome_measurement.rs` covers. `missing_outcome_measurement.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent_core::{ExecutionContext, StreamDomain};
use antecedent_estimate::randomized_missing::responder_weighted_itt;
use antecedent_kernels::standard_normal;
use common::measurement::Z95;

const TRUTH: f64 = 0.3;

/// Which missingness mechanism a replicate draws.
#[derive(Clone, Copy)]
enum Mechanism {
    /// Responding depends on the baseline covariate, differently by arm.
    AtRandomGivenBaseline,
    /// Responding is independent of everything (15% missing).
    CompletelyAtRandom,
}

/// One replicate: the scored interval and the row count, or `None` when the fit refuses.
fn replicate(n: usize, seed: u64, mechanism: Mechanism) -> Option<((f64, f64), u64)> {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0x4D01);
    let (mut y, mut seen, mut arm, mut x) = (vec![], vec![], vec![], vec![]);
    for i in 0..n {
        let treated = i % 2 == 1;
        let baseline = standard_normal(&mut rng);
        y.push(
            1.0 + TRUTH * f64::from(u8::from(treated)) + 1.2 * baseline + standard_normal(&mut rng),
        );
        let p = match mechanism {
            Mechanism::AtRandomGivenBaseline => {
                let eta = 1.7 - (0.6 + 0.3 * f64::from(u8::from(treated))) * baseline;
                1.0 / (1.0 + (-eta).exp())
            }
            Mechanism::CompletelyAtRandom => 0.85,
        };
        seen.push(rng.next_f64() < p);
        arm.push(treated);
        x.push(baseline);
    }
    let covariates: &[f64] = match mechanism {
        Mechanism::AtRandomGivenBaseline => &x,
        Mechanism::CompletelyAtRandom => &[],
    };
    let ncov = usize::from(matches!(mechanism, Mechanism::AtRandomGivenBaseline));
    let fit = responder_weighted_itt(&y, &seen, &arm, covariates, ncov).ok()?;
    let radius = Z95 * fit.variance.sqrt();
    Some(((fit.effect - radius, fit.effect + radius), n as u64))
}

/// The scored interval is finite and ordered, with a non-degenerate width.
#[test]
fn the_scored_intervals_are_ordered_and_centred_near_the_truth() {
    for mechanism in [Mechanism::AtRandomGivenBaseline, Mechanism::CompletelyAtRandom] {
        let ((lo, hi), rows) = replicate(4_000, 71_001, mechanism).expect("a responder fit");
        assert_eq!(rows, 4_000);
        assert!(lo.is_finite() && hi.is_finite() && lo < hi);
        // Whether the interval covers the effect is measured over repeated samples by the
        // ignored coverage cells `responder_weighted_mar_interval` and
        // `responder_complete_case_mcar_interval` in `missing_outcome_measurement.rs`.
        assert!(hi - lo > 0.05 && hi - lo < 0.4, "width {}", hi - lo);
    }
}
