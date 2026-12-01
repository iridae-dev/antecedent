//! Release-boundary composition fixture, through public Rust APIs only.
//!
//! One scenario whose numbers are checked by hand (see
//! `assurance/verification/conformance/composition/release_boundary/README.md`):
//!
//! * a binary exposure with a declared confusion model (Se 0.9, Sp 0.8) is
//!   recorded as exposed for 410 of 1000, so the corrected prevalence is
//!   `(0.41 + 0.8 - 1) / 0.7 = 0.3`;
//! * two disjoint studies report a risk difference of 0.10 and 0.20 (variance
//!   0.0004 each); the pool is 0.15 with variance 0.0002;
//! * with baseline risk 0.10 the composed finite model has
//!   `P(Y=1 | do(X=1)) = 0.25`, `P(Y=1) = 0.145`, so the excess risk is
//!   `0.145 - 0.10 = 0.3 * 0.15 = 0.045`;
//! * the affine utility `1000 * excess - 30` is 15 for `act` and 0 for `hold`;
//! * a larger second study (0.07, variance 0.0002) makes the pool
//!   `600 / 7500 = 0.08`, the excess risk 0.024 and `act` worth -6.
//!
//! Every stage stays point-only. No interval, posterior decision or ranking
//! guarantee is produced here; each request for one is refused with
//! `not_supported`. Nothing below reaches into an internal constructor,
//! a test-only hook or a `calibration-internal` item.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::too_many_lines, reason = "each test is one scenario read top to bottom")]

#[path = "composition_release_fixture/scenario.rs"]
mod scenario;

use antecedent_design::decision_eval::Verdict;
use scenario::{
    DecisionDeclaration, World,
    decide, fixture, num, selected, text, value_of,
};
use serde_json::Value;

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!((actual - expected).abs() <= tolerance, "{what}: expected {expected}, got {actual}");
}

fn loose(fx: &Value) -> f64 {
    num(&fx["tolerance"]["decision"])
}

// ---------------------------------------------------------------------------
// 1 and 2: a measured quantity enters a causal model; components contribute
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 3: shared evidence and dependence are preserved
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 4: a downstream decision depends on the resulting causal claim
// ---------------------------------------------------------------------------

#[test]
fn the_decision_reads_the_supported_mean_and_matches_the_hand_computed_utilities() {
    let fx = fixture();
    let (sc, v) = (&fx["scenario"], &fx["values"]);
    let world = World::build(sc);
    let d = &world.result;

    // 1000 * 0.045 - 30 = 15 for act; the hold action is worth 0.
    close(value_of(d, "act"), num(&v["act"]), loose(&fx), "act");
    close(value_of(d, "hold"), num(&v["hold"]), loose(&fx), "hold");
    assert_eq!(d.verdict, Verdict::UniquelyOptimal(text(&v["selected"])));
    assert_eq!(selected(d), "act");
    // A mean source carries no sampling error and no regret or EVPI.
    assert!(d.evpi.is_none());
    assert!(d.actions.iter().all(|a| a.standard_error.is_none() && a.expected_regret.is_none()));
    assert!(d.assumptions.iter().any(|a| a.contains("means only")));
    // The result names the evidence state it was computed at.
    assert_eq!(d.source.snapshot_id, world.session.state_digest_hex());
    assert_eq!(d.source.causal_contract_id, world.plan_identity);

    // The decision follows the declaration, not the library: a programme
    // costing 50 is worth 1000 * 0.045 - 50 = -5, so hold.
    let dearer = DecisionDeclaration { cost: 50.0, ..world.declaration.clone() };
    let result = decide(&dearer, world.excess_risk, "snapshot", "plan").unwrap();
    close(value_of(&result, "act"), -5.0, loose(&fx), "dearer act");
    assert_eq!(selected(&result), "hold");
}

// ---------------------------------------------------------------------------
// 5: new observations revise the evidence state; claims are revalidated
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 6: duplicated evidence cannot be counted twice
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 7: unsupported semantic conversions fail closed
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 8: a fresh consumer checks the decision against an independent oracle
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 10: variants in which the downstream decision refuses
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Point-only
// ---------------------------------------------------------------------------

