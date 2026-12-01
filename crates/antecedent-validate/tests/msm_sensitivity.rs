//! Marginal sensitivity model bounds and tipping point (hand-derived oracles).
//!
//! Two-stratum example, binary outcome, exact inputs:
//!
//! | stratum | mass | e(x) | treated rate r1 | control rate r0 |
//! |---------|------|------|-----------------|-----------------|
//! | A       | 0.5  | 0.50 | 0.8             | 0.4             |
//! | B       | 0.5  | 0.25 | 0.5             | 0.3             |
//!
//! Identified (`Lambda = 1`): `ATE_A = 0.8 - 0.4 = 0.4`, `ATE_B = 0.5 - 0.3 = 0.2`, so
//! `ATE = 0.5 * 0.4 + 0.5 * 0.2 = 0.3`.
//!
//! For a binary outcome with rate r, the sharp shifts of E[Y | x] at Lambda are
//! (hidden = unobserved fraction of the arm: 1 - e for the treated arm, e for control)
//!
//! * up   S(r) = (1 - 1/L)(1 - r) if r >= 1/(L + 1), else (L - 1) r;
//! * down D(r) = (1 - 1/L) r      if r <= L/(L + 1), else (L - 1)(1 - r);
//!
//! and `ATE lower = identified - sum_x p [(1 - e) D(r1) + e S(r0)]`,
//! `ATE upper = identified + sum_x p [(1 - e) S(r1) + e D(r0)]`.
//!
//! At `Lambda = 2` (`tau = 1/3`, threshold `L/(L+1) = 2/3`):
//!
//! * A, treated `r1 = 0.8 > 2/3`: `D = (2 - 1)(0.2) = 0.2`; `S`: 0.8 >= 1/3 so `S = 0.5 * 0.2 = 0.1`.
//!   Control `r0 = 0.4`: `S`: 0.4 >= 1/3 so `S = 0.5 * 0.6 = 0.3`; `D`: 0.4 <= 2/3 so `D = 0.5 * 0.4 = 0.2`.
//!   `lower_A = 0.4 - [0.5 * 0.2 + 0.5 * 0.3] = 0.15`; `upper_A = 0.4 + [0.5 * 0.1 + 0.5 * 0.2] = 0.55`.
//! * B, treated `r1 = 0.5`: `D = 0.5 * 0.5 = 0.25` (0.5 <= 2/3); `S = 0.5 * 0.5 = 0.25`.
//!   Control `r0 = 0.3`: `S`: 0.3 < 1/3 so `S = (2 - 1) 0.3 = 0.3`; `D = 0.5 * 0.3 = 0.15`.
//!   `lower_B = 0.2 - [0.75 * 0.25 + 0.25 * 0.3] = 0.2 - 0.2625 = -0.0625`;
//!   `upper_B = 0.2 + [0.75 * 0.25 + 0.25 * 0.15] = 0.2 + 0.225 = 0.425`.
//! * `ATE lower = 0.5 * 0.15 + 0.5 * (-0.0625) = 0.04375`; `upper = 0.5 * 0.55 + 0.5 * 0.425 = 0.4875`.
//!
//! Tipping against 0 (lower bound): for 1.5 <= L < 7/3 (A: D(0.8) = L - 1 since L < 4,
//! S(0.4) = 1 - 1/L since L >= 1.5; B: D(0.5) = (1 - 1/L)/2, S(0.3) = L - 1 since L < 7/3)
//!
//! loss(L) = 0.5 [0.5 (0.2)(L - 1) + 0.5 (0.6)(1 - 1/L)] + 0.5 [0.75 (0.5)(1 - 1/L) + 0.25 (0.3)(L - 1)]
//!         = 0.0875 (L - 1) + 0.3375 (1 - 1/L).
//!
//! loss = 0.3 with u = L - 1 gives 0.0875 u (1 + u) + 0.3375 u = 0.3 (1 + u), i.e.
//! 7 u^2 + 10 u - 24 = 0, u = (-5 + sqrt(193)) / 7, so L* = (2 + sqrt(193)) / 7 = 2.27035...
//! which lies in [1.5, 7/3), consistent with the regime used.
//!
//! Three-atom example (one stratum, e = 1/2, both laws on {0, 1, 2} with probabilities
//! {1/4, 1/2, 1/4}, mean 1): identified ATE 0; at Lambda = 2 (tau = 1/3) the top third
//! is 1/4 of y = 2 plus 1/12 of y = 1, T = 7/12, T - tau m = 1/4, spread 3/2, so
//! U = 1 + (1/2)(3/2)(1/4) = 1.1875 and L = 0.8125 for both arms, giving ATE bounds
//! [-0.375, 0.375]. At Lambda = 3 (tau = 1/4, spread 8/3): U = 4/3, L = 2/3, ATE [-2/3, 2/3].

#![allow(clippy::float_cmp, reason = "exact grid endpoints and identical computations")]

use antecedent_validate::msm_sensitivity::{
    MsmOutcomeLaw, MsmStratum, msm_ate_bounds_at,
};

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!((actual - expected).abs() <= tolerance, "{actual} vs {expected}");
}

fn binary(rate: f64) -> MsmOutcomeLaw {
    MsmOutcomeLaw { values: vec![0.0, 1.0], probabilities: vec![1.0 - rate, rate] }
}

fn stratum(mass: f64, propensity: f64, r1: f64, r0: f64) -> MsmStratum {
    MsmStratum { mass, propensity, treated: binary(r1), control: binary(r0) }
}

fn two_strata() -> Vec<MsmStratum> {
    vec![stratum(0.5, 0.5, 0.8, 0.4), stratum(0.5, 0.25, 0.5, 0.3)]
}

#[test]
fn msm_sharp_bounds_at_lambda_two_match_the_hand_derivation() {
    let point = msm_ate_bounds_at(&two_strata(), 2.0).unwrap();
    close(point.lower, 0.04375, 1e-12);
    close(point.upper, 0.4875, 1e-12);
}

