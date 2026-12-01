//! Independent finite-SCM evidence for negative restricted-experiment claims.
//!
//! These tests enumerate exogenous states directly. They do not use the
//! identifier or expression evaluator to calculate any probability.

#[derive(Clone, Copy, Debug)]
enum OutcomeMechanism {
    CopiesObservedTreatment,
    CopiesTreatmentLatent,
}

#[derive(Clone, Copy, Debug)]
struct Regime {
    /// `None` means observational; otherwise the intervention is applied.
    x: Option<u8>,
    z: Option<u8>,
    w: Option<u8>,
}

type Law = [f64; 16];

fn assert_law_different(left: Law, right: Law) {
    assert_ne!(left.map(f64::to_bits), right.map(f64::to_bits));
}

fn assert_risk_equal(left: f64, right: f64) {
    assert_eq!(left.to_bits(), right.to_bits());
}

fn enumerate_law(mechanism: OutcomeMechanism, regime: Regime) -> Law {
    let mut law = [0.0; 16];
    // U, Vz, and Vw are mutually independent fair binary exogenous variables.
    for u in 0..=1_u8 {
        for vz in 0..=1_u8 {
            for vw in 0..=1_u8 {
                let x = regime.x.unwrap_or(u);
                let y = match mechanism {
                    OutcomeMechanism::CopiesObservedTreatment => x,
                    OutcomeMechanism::CopiesTreatmentLatent => u,
                };
                let z = regime.z.unwrap_or(vz);
                let w = regime.w.unwrap_or(vw);
                let cell = (x as usize) * 8 + (y as usize) * 4 + (z as usize) * 2 + w as usize;
                law[cell] += 1.0 / 8.0;
            }
        }
    }
    law
}

fn target_y_risk(mechanism: OutcomeMechanism, x: u8) -> f64 {
    (0..=1_u8)
        .map(|u| {
            let y = match mechanism {
                OutcomeMechanism::CopiesObservedTreatment => x,
                OutcomeMechanism::CopiesTreatmentLatent => u,
            };
            f64::from(y) * 0.5
        })
        .sum()
}

#[test]
fn a_source_experiment_that_controls_x_separates_the_two_models() {
    let first = OutcomeMechanism::CopiesObservedTreatment;
    let second = OutcomeMechanism::CopiesTreatmentLatent;
    for x in 0..=1 {
        let regime = Regime { x: Some(x), z: None, w: None };
        assert_law_different(enumerate_law(first, regime), enumerate_law(second, regime));
        assert_risk_equal(target_y_risk(first, x), f64::from(x));
        assert_risk_equal(target_y_risk(second, x), 0.5);
    }
}

